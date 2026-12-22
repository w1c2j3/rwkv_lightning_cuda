#pragma once

#include <iostream>
#include <limits.h>
#include <math.h>
#include <assert.h>
#include <cfloat>
#ifndef RWKV_SAMPLING_NO_TORCH
#include <ATen/ATen.h>
#ifdef RWKV_USE_HIP
#include <ATen/hip/HIPContext.h>
#else
#include <ATen/cuda/CUDAContext.h>
#endif
#endif
#ifdef RWKV_USE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hiprand/hiprand_kernel.h>
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#endif
#include <stdexcept>
#include <string>

#include "sampling.h"
#include "score_rows.cuh"

#ifdef RWKV_USE_HIP
typedef hiprandStatePhilox4_32_10_t RAND;
#define RWKV_RAND_INIT(seed, seq, off, st) hiprand_init((seed), (seq), (off), (st))
#define RWKV_RAND_UNIFORM4(st) hiprand_uniform4(st)
#else
typedef curandStatePhilox4_32_10_t RAND;
#define RWKV_RAND_INIT(seed, seq, off, st) curand_init((seed), (seq), (off), (st))
#define RWKV_RAND_UNIFORM4(st) curand_uniform4(st)
#endif

#ifndef RWKV_SAMPLING_NO_TORCH
#ifdef RWKV_USE_HIP
#define RWKV_SAMPLING_AT_DEVICE at::kHIP
#define RWKV_SAMPLING_CURRENT_STREAM() at::hip::getCurrentHIPStream()
#else
#define RWKV_SAMPLING_AT_DEVICE at::kCUDA
#define RWKV_SAMPLING_CURRENT_STREAM() at::cuda::getCurrentCUDAStream()
#endif
#endif

constexpr double kLog2E = 1.44269504088896340736;

// 32-lane sub-warp shuffles work identically on CUDA, RDNA Wave32, and CDNA Wave64.
template <typename T>
__device__ __forceinline__ T sampling_shfl_xor32(T val, int offset) {
#ifdef RWKV_USE_HIP
    return __shfl_xor(val, offset, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, val, offset);
#endif
}

template <typename T>
__device__ __forceinline__ T sampling_shfl_up32(T val, int offset) {
#ifdef RWKV_USE_HIP
    return __shfl_up(val, offset, 32);
#else
    return __shfl_up_sync(0xFFFFFFFFu, val, offset);
#endif
}

template <typename T, typename ReduceOp>
__device__ __forceinline__ void warpReduceAll(T& val, ReduceOp op) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val = op(val, sampling_shfl_xor32(val, offset));
    }
}

template <typename T, typename ReduceOp, int BLOCK_SIZE = 1024, bool monotone_sum = false>
__device__ __forceinline__ void blockReduceAll(T& val, ReduceOp op, T identity, void* buf) {
    T* warpResults = reinterpret_cast<T*>(buf);
    const int lane = threadIdx.x % 32;
    const int warpId = threadIdx.x / 32;
    const int numWarps = (BLOCK_SIZE + 31) / 32;
    warpReduceAll(val, op);
    if (lane == 31) warpResults[warpId] = val;
    __syncthreads();
    T warpVal;
    if constexpr (!monotone_sum) {
        warpVal = (threadIdx.x < numWarps) ? warpResults[threadIdx.x] : identity;
        if (threadIdx.x < 32) warpReduceAll(warpVal, op);
        if (threadIdx.x == 0) warpResults[0] = warpVal;
    } else {
        if (threadIdx.x == 0) {
            warpVal = warpResults[0];
            #pragma unroll
            for (int i = 1; i < numWarps; i++) {
                warpVal += warpResults[i];
            }
            warpResults[0] = warpVal;
        }
    }
    __syncthreads();
    val = warpResults[0];
}

__device__ __forceinline__ void warpReduceArgMax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_val = sampling_shfl_xor32(val, offset);
        const int o_idx = sampling_shfl_xor32(idx, offset);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
}

// Single-pass block ArgMax with deterministic lowest-token-ID tie breaking.
// Uses 256 bytes of buf: [0..127] = 32 float warp vals, [128..255] = 32 int warp idxs.
template <int BLOCK_SIZE = 1024>
__device__ __forceinline__ void blockReduceArgMax(float& val, int& idx, void* buf) {
    float* warpVals = reinterpret_cast<float*>(buf);
    int* warpIdxs = reinterpret_cast<int*>(reinterpret_cast<char*>(buf) + 128);
    const int lane = threadIdx.x & 31;
    const int warpId = threadIdx.x >> 5;
    constexpr int numWarps = (BLOCK_SIZE + 31) / 32;
    warpReduceArgMax(val, idx);
    if (lane == 31) {
        warpVals[warpId] = val;
        warpIdxs[warpId] = idx;
    }
    __syncthreads();
    if (warpId == 0) {
        float wv = (lane < numWarps) ? warpVals[lane] : -INFINITY;
        int wi = (lane < numWarps) ? warpIdxs[lane] : INT_MAX;
        warpReduceArgMax(wv, wi);
#ifndef RWKV_USE_HIP
        __syncwarp();
#endif
        if (lane == 0) {
            warpVals[0] = wv;
            warpIdxs[0] = wi;
        }
    }
    __syncthreads();
    val = warpVals[0];
    idx = warpIdxs[0];
}

template <typename T>
__device__ __forceinline__ T warpInclusiveScan(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        T n = sampling_shfl_up32(val, offset);
        if (threadIdx.x % 32 >= offset) {
            val += n;
        }
    }
    return val;
}

// Block-level inclusive scan - each thread gets sum of itself and all preceding threads
template <typename T, int BLOCK_SIZE = 1024>
__device__ __forceinline__ T blockInclusiveScan(T val, void* buf /* shared */, void* total = nullptr) {
    T* warpSums = reinterpret_cast<T*>(buf);

    const int lane = threadIdx.x % 32;
    const int warpId = threadIdx.x / 32;
    constexpr int numWarps = (BLOCK_SIZE + 31) / 32;

    T val1 = warpInclusiveScan(val);

    if (lane == 31) {
        warpSums[warpId] = val1;
    }
    __syncthreads();

    // MUST sum sequentially to ensure numerical MONOTONICITY.
    if (threadIdx.x == 0) {
        T s = warpSums[0];
        #pragma unroll
        for (int i = 1; i < numWarps; i++) {
            s += warpSums[i];
            warpSums[i] = s;
        }
    }
    __syncthreads();

    if (warpId > 0) {
        val1 += warpSums[warpId - 1];
    }
    if (threadIdx.x == BLOCK_SIZE - 1 && total != nullptr) {
        *reinterpret_cast<T*>(total) = val1;
    }
    __syncthreads();
    return val1;
}

template <typename T>
struct SumOp {
    __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
    static __host__ __device__ constexpr T identity() { return T(0); }
};

template <typename T>
struct MaxOp {
    __device__ __forceinline__ T operator()(T a, T b) const { return max(a, b); }
    static __host__ __device__ constexpr T identity() { return -INFINITY; }
};

template <typename T>
struct MinOp {
    __device__ __forceinline__ T operator()(T a, T b) const { return min(a, b); }
    static __host__ __device__ constexpr T identity() { return INFINITY; }
};

__device__ __forceinline__ float sf(float x) {
    float y = isnan(x) ? 0.0f : x;
    return (isinf(y) ? copysignf(FLT_MAX, y) : y);
}

__global__ void setup_rand_kernel(RAND* states, unsigned long long seed) {
    RWKV_RAND_INIT(seed, blockIdx.x, 0, &states[blockIdx.x]);
}

#ifndef RWKV_SAMPLING_NO_TORCH
at::Tensor setup_rand(int64_t seed, int64_t B) {
    at::Tensor state = at::zeros({(long)(B * sizeof(RAND))}, at::TensorOptions().dtype(at::kChar).device(RWKV_SAMPLING_AT_DEVICE));
    setup_rand_kernel<<<((int)B), 1>>>((RAND*)(state.data_ptr()), (unsigned long long)seed);
    return state;
}
#endif

namespace rwkv_sampling {

std::size_t rand_state_bytes(int batch_size) {
    return batch_size > 0 ? static_cast<std::size_t>(batch_size) * sizeof(RAND) : 0;
}

cudaError_t setup_rand_raw(
    void* states,
    std::uint64_t seed,
    int batch_size,
    cudaStream_t stream
) {
    if (batch_size <= 0) {
        return cudaSuccess;
    }
    setup_rand_kernel<<<batch_size, 1, 0, stream>>>(
        reinterpret_cast<RAND*>(states),
        static_cast<unsigned long long>(seed));
    return cudaGetLastError();
}

}  // namespace rwkv_sampling

#define BLOCKDIM_X_SAMPLE 1024

// Unified sampling kernel covering repetition/frequency penalties, per-row options,
// temperature scaling, top-k, and top-p with 256-bin histogram narrowing and a
// zero-probs-traffic single-pass register argmax fast path for greedy (top_k == 1).
template <bool HasPenalties, bool HasTopK>
__global__ void __launch_bounds__(BLOCKDIM_X_SAMPLE, 1) batch_sampling_kernel(
    const int B,
    const int T,
    const int V,
    const float *__restrict__ logits,
          float *__restrict__ penalties,
          std::uint8_t *__restrict__ presence,
          int   *__restrict__ outputs,
          RAND  *__restrict__ states,
          float *__restrict__ probs,
    const float uniform_presence_penalty,
    const float uniform_repetition_penalty,
    const float uniform_penalty_decay,
    const float uniform_log2_inv_temp,
    const int   uniform_top_k,
    const float uniform_top_p,
    const rwkv_sampling::RowSamplingOptions* row_options = nullptr
) {
    const int b = blockIdx.x;
    const bool has_row_opts = HasPenalties && (row_options != nullptr);
    const int slot = (has_row_opts && row_options[b].slot_index >= 0) ? row_options[b].slot_index : b;
    const bool skip_penalties = !HasPenalties || (has_row_opts && row_options[b].skip_penalties != 0);
    const float presence_penalty = has_row_opts ? row_options[b].presence : uniform_presence_penalty;
    const float repetition_penalty = has_row_opts ? row_options[b].frequency : uniform_repetition_penalty;
    const float penalty_decay = has_row_opts ? row_options[b].decay : uniform_penalty_decay;
    const float log2_inv_temp = has_row_opts ? row_options[b].log2_inv_temperature : uniform_log2_inv_temp;
    const int top_k = has_row_opts ? row_options[b].top_k : uniform_top_k;
    const float top_p = has_row_opts ? row_options[b].top_p : uniform_top_p;
    const bool mask_reasoning = has_row_opts && row_options[b].force_reasoning_mask;

    const int d = blockDim.x;
    const int t = threadIdx.x;
    const int w = t / 32;
    const int l = t % 32;
    __shared__ __align__(256) char reduce_buf[256];
    __shared__ unsigned hist_cnt[256];
    __shared__ float hist_sum[256];
    __builtin_assume(BLOCKDIM_X_SAMPLE == d);
    __builtin_assume(V % 4 == 0);
    __builtin_assume(V <= 1048576);
    __builtin_assume(log2_inv_temp > 0.f);
    const int V4 = V / 4;
    float4 l4, p4;

    logits  += (static_cast<int64_t>(slot) * T + (T - 1)) * V;
    if constexpr (HasPenalties) {
        penalties += static_cast<int64_t>(slot) * V;
        if (presence != nullptr) {
            presence += static_cast<int64_t>(slot) * V;
        }
    }
    outputs += b;
    states  += slot;
    probs   += static_cast<int64_t>(b) * V;

    // Single-pass register argmax for greedy rows (top_k == 1): zero probs[V] writes/reads,
    // deterministic lowest-token-ID tie break, and float4 vectorized penalty update.
    if constexpr (HasTopK) {
        if (top_k == 1) {
            float best_val = -INFINITY;
            int best_idx = V;
            for (int i = t; i < V4; i += d) {
                l4 = ((float4*)logits)[i];
                if (mask_reasoning) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (i * 4 + j == 111 || i * 4 + j == 754)
                            ((float*)&l4)[j] = -1.0e30f;
                }
                if (skip_penalties) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float fl = sf(sf(((float*)&l4)[j]) * log2_inv_temp);
                        const int idx = i * 4 + j;
                        if (fl > best_val || (fl == best_val && idx < best_idx)) {
                            best_val = fl;
                            best_idx = idx;
                        }
                    }
                } else {
                    p4 = ((float4*)penalties)[i];
                    const uchar4 m4 = (presence != nullptr)
                        ? reinterpret_cast<const uchar4*>(presence)[i]
                        : make_uchar4(0, 0, 0, 0);
                    const std::uint8_t* m = reinterpret_cast<const std::uint8_t*>(&m4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float pres = m[j] ? presence_penalty : 0.0f;
                        const float fl = sf((sf(((float*)&l4)[j]) - ((float*)&p4)[j] - pres) * log2_inv_temp);
                        const int idx = i * 4 + j;
                        if (fl > best_val || (fl == best_val && idx < best_idx)) {
                            best_val = fl;
                            best_idx = idx;
                        }
                    }
                }
            }
            blockReduceArgMax<BLOCKDIM_X_SAMPLE>(best_val, best_idx, reduce_buf);
            if (t == 0) outputs[0] = best_idx;
            if constexpr (HasPenalties) {
                if (!skip_penalties) {
                    const int winner = best_idx;
                    if (presence != nullptr) {
                        for (int i = t; i < V4; i += d) {
                            p4 = ((float4*)penalties)[i];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float& p = ((float*)&p4)[j];
                                const int idp = i * 4 + j;
                                p = fmaf(p, penalty_decay, (winner == idp) ? repetition_penalty : 0.0f);
                            }
                            ((float4*)penalties)[i] = p4;
                        }
                        if (t == 0) presence[winner] = 1;
                    } else {
                        for (int i = t; i < V4; i += d) {
                            p4 = ((float4*)penalties)[i];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float& p = ((float*)&p4)[j];
                                const int idp = i * 4 + j;
                                p = fmaf(p, penalty_decay,
                                         (winner != idp) ? 0.0f
                                                         : (p == 0.0f ? (presence_penalty + repetition_penalty)
                                                                      : repetition_penalty));
                            }
                            ((float4*)penalties)[i] = p4;
                        }
                    }
                }
            }
            return;
        }
    }

    float maxu = -INFINITY;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)logits)[i];
        if (mask_reasoning) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (i * 4 + j == 111 || i * 4 + j == 754)
                    ((float*)&l4)[j] = -1.0e30f;
        }
        if (skip_penalties) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float& fl = ((float*)&l4)[j];
                fl = sf(sf(fl) * log2_inv_temp);
                maxu = max(maxu, fl);
            }
        } else {
            p4 = ((float4*)penalties)[i];
            const uchar4 m4 = (presence != nullptr)
                ? reinterpret_cast<const uchar4*>(presence)[i]
                : make_uchar4(0, 0, 0, 0);
            const std::uint8_t* m = reinterpret_cast<const std::uint8_t*>(&m4);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float& fl = ((float*)&l4)[j];
                const float fp = ((float*)&p4)[j];
                const float pres = m[j] ? presence_penalty : 0.0f;
                fl = sf((sf(fl) - fp - pres) * log2_inv_temp);
                maxu = max(maxu, fl);
            }
        }
        ((float4*)probs)[i] = l4;
    }
    blockReduceAll(maxu, MaxOp<float>{}, MaxOp<float>::identity(), reduce_buf);
    __syncthreads();

    float exp_denom = 0.0f;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)probs)[i];
        float em = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float& fr = ((float*)&l4)[j];
            em += exp2f(fr - maxu);
        }
        exp_denom += em;
    }
    blockReduceAll(exp_denom, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
    __syncthreads();

    float pmax = -INFINITY;
    float pmin = +INFINITY;
    for (int i = t; i < V4; i += d) {
        l4 = ((float4*)probs)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float& fr = ((float*)&l4)[j];
            fr = exp2f(fr - maxu) / exp_denom;
            pmax = max(pmax, fr);
            pmin = min(pmin, fr);
        }
        ((float4*)probs)[i] = l4;
    }
    blockReduceAll(pmax, MaxOp<float>{}, MaxOp<float>::identity(), reduce_buf);
    __syncthreads();
    blockReduceAll(pmin, MinOp<float>{}, MinOp<float>::identity(), reduce_buf);
    __syncthreads();

    unsigned left = __float_as_uint(pmin);
    unsigned right = __float_as_uint(pmax) + 1;

    uint4 cnt = {static_cast<unsigned>(V), 0, 0, 0};
    l4 = {1.0f, 0.0f, 0.0f, 0.0f};

    auto need_filter = [&]() -> bool {
        if constexpr (HasTopK) {
            return cnt.x > static_cast<unsigned>(top_k) || l4.x > top_p;
        } else {
            return l4.x > top_p;
        }
    };

    // Fast 256-bin histogram narrowing cuts ~15 global passes over probs[V]
    // down to 2-3 passes while preserving a conservative bracket around the
    // exact monotone-sum threshold refined by the 4-way loop below.
    if (need_filter() && right > left) {
        __shared__ unsigned coarse_bounds[2];
        for (int hpass = 0; hpass < 3; ++hpass) {
            const unsigned span = right - left;
            if (span < 512u) break;
            const unsigned step = (span + 255u) >> 8;
            if (t < 256) {
                hist_cnt[t] = 0u;
                hist_sum[t] = 0.0f;
            }
            __syncthreads();
            unsigned above_cnt = 0u, bin0_cnt = 0u;
            float above_sum = 0.0f, bin0_sum = 0.0f;
            for (int i = t; i < V4; i += d) {
                p4 = ((float4*)probs)[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p = ((float*)&p4)[j];
                    const unsigned u = __float_as_uint(p);
                    if (u >= right) {
                        if constexpr (HasTopK) ++above_cnt;
                        above_sum += p;
                    } else if (u >= left) {
                        const unsigned bin = min(255u, (u - left) / step);
                        if (bin == 0u) {
                            if constexpr (HasTopK) ++bin0_cnt;
                            bin0_sum += p;
                        } else {
                            if constexpr (HasTopK) atomicAdd(&hist_cnt[bin], 1u);
                            atomicAdd(&hist_sum[bin], p);
                        }
                    }
                }
            }
            if constexpr (HasTopK) {
                blockReduceAll(above_cnt, SumOp<unsigned>{}, 0u, reduce_buf);
                __syncthreads();
            }
            blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(above_sum, SumOp<float>{}, 0.0f, reduce_buf);
            __syncthreads();
            if constexpr (HasTopK) {
                blockReduceAll(bin0_cnt, SumOp<unsigned>{}, 0u, reduce_buf);
                __syncthreads();
            }
            blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(bin0_sum, SumOp<float>{}, 0.0f, reduce_buf);
            __syncthreads();
            if (t == 0) {
                if constexpr (HasTopK) hist_cnt[0] = bin0_cnt;
                hist_sum[0] = bin0_sum;
                constexpr float kHistEps = 2.0e-3f;
                unsigned suf_cnt = above_cnt;
                float suf_sum = above_sum;
                int k_hi = -1;
                int k_lo = 0;
                for (int k = 255; k >= 0; --k) {
                    if constexpr (HasTopK) suf_cnt += hist_cnt[k];
                    suf_sum += hist_sum[k];
                    const bool reach_hi = HasTopK
                        ? (suf_cnt >= static_cast<unsigned>(top_k) || suf_sum >= top_p - kHistEps)
                        : (suf_sum >= top_p - kHistEps);
                    const bool reach_lo = HasTopK
                        ? (suf_cnt >= static_cast<unsigned>(top_k) || suf_sum >= top_p + kHistEps)
                        : (suf_sum >= top_p + kHistEps);
                    if (k_hi < 0 && reach_hi) k_hi = k;
                    if (reach_lo) {
                        k_lo = k;
                        break;
                    }
                }
                if (k_hi < 0) k_hi = 0;
                const uint64_t nl = static_cast<uint64_t>(left) + static_cast<uint64_t>(k_lo) * step;
                uint64_t nr = static_cast<uint64_t>(left) + static_cast<uint64_t>(k_hi + 1) * step;
                if (nr > static_cast<uint64_t>(right)) nr = static_cast<uint64_t>(right);
                if (nr > nl && (nr - nl) <= static_cast<uint64_t>(span) / 2u) {
                    coarse_bounds[0] = static_cast<unsigned>(nl);
                    coarse_bounds[1] = static_cast<unsigned>(nr);
                } else {
                    coarse_bounds[0] = left;
                    coarse_bounds[1] = right;
                }
            }
            __syncthreads();
            if (coarse_bounds[0] == left && coarse_bounds[1] == right) break;
            left = coarse_bounds[0];
            right = coarse_bounds[1];
        }
    }

    uint4 pivot;
    while (need_filter() && left < right - 1) {
        pivot.x = left;
        pivot.z = (left + right) / 2;
        pivot.y = (left + pivot.z) / 2;
        pivot.w = (pivot.z + right) / 2;
        l4.y = l4.z = l4.w = 0.0f;
        if constexpr (HasTopK) cnt.y = cnt.z = cnt.w = 0u;
        for (int i = t; i < V4; i += d) {
            p4 = ((float4*)probs)[i];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float p = ((float*)&p4)[j];
                if (p >= __uint_as_float(pivot.y)) { if constexpr (HasTopK) cnt.y++; l4.y += p; }
                if (p >= __uint_as_float(pivot.z)) { if constexpr (HasTopK) cnt.z++; l4.z += p; }
                if (p >= __uint_as_float(pivot.w)) { if constexpr (HasTopK) cnt.w++; l4.w += p; }
            }
        }
        if constexpr (HasTopK) {
            blockReduceAll(cnt.y, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
            __syncthreads();
        }
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.y, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if ((HasTopK ? (cnt.y < static_cast<unsigned>(top_k)) : true) && l4.y < top_p) {
            left = pivot.x;
            right = pivot.y;
            continue;
        }
        if constexpr (HasTopK) {
            blockReduceAll(cnt.z, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
            __syncthreads();
        }
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.z, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if ((HasTopK ? (cnt.z < static_cast<unsigned>(top_k)) : true) && l4.z < top_p) {
            left = pivot.y;
            right = pivot.z;
            if constexpr (HasTopK) cnt.x = cnt.y;
            l4.x = l4.y;
            continue;
        }
        if constexpr (HasTopK) {
            blockReduceAll(cnt.w, SumOp<unsigned>{}, SumOp<unsigned>::identity(), reduce_buf);
            __syncthreads();
        }
        blockReduceAll<float, SumOp<float>, BLOCKDIM_X_SAMPLE, true>(l4.w, SumOp<float>{}, SumOp<float>::identity(), reduce_buf);
        __syncthreads();
        if ((HasTopK ? (cnt.w < static_cast<unsigned>(top_k)) : true) && l4.w < top_p) {
            left = pivot.z;
            right = pivot.w;
            if constexpr (HasTopK) cnt.x = cnt.z;
            l4.x = l4.z;
            continue;
        }
        left = pivot.w;
        if constexpr (HasTopK) cnt.x = cnt.w;
        l4.x = l4.w;
    }

    const float threshold = __uint_as_float(left);

    // 5. Recompute above/equal threshold counts and probability mass
    float gtp = 0.0f;
    unsigned eqk = 0u, gtk = 0u;
    __shared__ float sgtp;
    __shared__ unsigned seqk, sgtk;

    for (int i = t; i < V4; i += d) {
        p4 = ((float4*)probs)[i];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float p = ((float*)&p4)[j];
            if (p == threshold) eqk++;
            if (p > threshold) {
                if constexpr (HasTopK) gtk++;
                gtp += p;
            }
        }
    }
    (void)blockInclusiveScan(gtp, reduce_buf, &sgtp);
    __syncthreads();
    (void)blockInclusiveScan(eqk, reduce_buf, &seqk);
    __syncthreads();
    if constexpr (HasTopK) {
        (void)blockInclusiveScan(gtk, reduce_buf, &sgtk);
        __syncthreads();
    }

    const unsigned neqk = seqk;
    float comp = 1.0f;
    if (neqk > 0u) {
        comp = min(sf((top_p - sgtp) / (threshold * neqk)), comp);
        if constexpr (HasTopK) {
            comp = min(sf(float(top_k - sgtk) / neqk), comp);
        }
        comp = max(comp, 0.0f);
    }

    // 6. Yield sampled token
    __shared__ float randp, sum_p;
    __shared__ float4 rand4;
    __shared__ int idxt;
    const float actual_p = gtp + (threshold * eqk) * comp;
    __syncthreads();
    const float cumu_p = blockInclusiveScan(actual_p, reduce_buf, &sum_p);
    __syncthreads();
    if (t == 0) {
        idxt = 0;
        rand4 = RWKV_RAND_UNIFORM4(states);
        randp = sum_p * rand4.x;
    }
    __syncthreads();

    bool u = (randp <= cumu_p);
    if (l == 31) ((unsigned*)reduce_buf)[w] = u;
    __syncthreads();
    bool u_ = sampling_shfl_up32(static_cast<int>(u), 1) != 0;
    if (t == 0) u_ = false;
    else if (l == 0) u_ = ((unsigned*)reduce_buf)[w - 1];
    __syncthreads();

    if (u != u_) idxt = t;
    __syncthreads();

    int idn = idxt * 4 + (t / 4) * 4 * d + (t % 4);
    const float o0 = (idn < V) ? probs[idn] : 0.0f;
    const float o = (o0 < threshold) ? 0.0f : (o0 == threshold) ? (o0 * comp) : o0;

    __shared__ float sum_o;
    const float cumu_o = blockInclusiveScan(o, reduce_buf, &sum_o);
    __syncthreads();
    const float rand_2 = sum_o * rand4.y;
    u = (rand_2 <= cumu_o);
    if (l == 31) ((unsigned*)reduce_buf)[w] = u;
    __syncthreads();
    u_ = sampling_shfl_up32(static_cast<int>(u), 1) != 0;
    if (t == 0) u_ = false;
    else if (l == 0) u_ = ((unsigned*)reduce_buf)[w - 1];
    __syncthreads();

    __shared__ int out_id;
    if (u != u_) out_id = (idn < V) ? idn : 0;
    __syncthreads();
    idn = out_id;
    if (t == 0) *outputs = idn;

    // 7. Update penalties (Albatross semantics: decaying frequency + non-decaying binary presence)
    if constexpr (HasPenalties) {
        if (!skip_penalties) {
            if (presence != nullptr) {
                for (int i = t; i < V4; i += d) {
                    p4 = ((float4*)penalties)[i];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float& p = ((float*)&p4)[j];
                        const int idp = i * 4 + j;
                        p = fmaf(p, penalty_decay, (idn == idp) ? repetition_penalty : 0.0f);
                    }
                    ((float4*)penalties)[i] = p4;
                }
                if (t == 0) presence[idn] = 1;
            } else {
                for (int i = t; i < V4; i += d) {
                    p4 = ((float4*)penalties)[i];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float& p = ((float*)&p4)[j];
                        const int idp = i * 4 + j;
                        p = fmaf(p, penalty_decay,
                                 (idn != idp) ? 0.0f
                                              : (p == 0.0f ? (presence_penalty + repetition_penalty)
                                                           : repetition_penalty));
                    }
                    ((float4*)penalties)[i] = p4;
                }
            }
        }
    }
}

namespace {

void validate_and_normalize_sampling_args(
    int batch_size,
    int time_steps,
    int vocab_size,
    double& temperature,
    int& top_k,
    double& top_p
) {
    if (!(vocab_size > 0 && vocab_size <= 1048576 && vocab_size % 4 == 0)) {
        throw std::invalid_argument(
            "Vocabulary size must be multiple of 4, and no larger than 1048576, got " +
            std::to_string(vocab_size) + " !\n");
    }
    if (!(batch_size > 0 && time_steps > 0)) {
        throw std::invalid_argument(
            "B and T must be positive, got B=" + std::to_string(batch_size) +
            ", T=" + std::to_string(time_steps) + " !\n");
    }
    if (!(temperature == 0.0 || (temperature >= 0.001 && temperature <= 1000.0))) {
        throw std::invalid_argument(
            "Temperature outside range, got " + std::to_string(temperature) +
            ", expect 0 or [0.001, 1000]!\n");
    }
    if (temperature == 0.0) {
        temperature = 1.0;
        top_k = 1;
        top_p = 1.0;
        return;
    }
    if (top_k <= 0 || top_k > vocab_size) top_k = vocab_size;
    if (top_p < 0 || top_p > 1) top_p = 1;
    if (top_p == 0) {
        top_k = 1;
        top_p = 1;
    }
}

}  // namespace

namespace rwkv_sampling {

cudaError_t batch_sampling_repetition_temperature_topk_topp_raw(
    const float* logits,
    float* penalties,
    int* outputs,
    void* states,
    float* probs,
    int batch_size,
    int time_steps,
    int vocab_size,
    double presence_penalty,
    double repetition_penalty,
    double penalty_decay,
    double temperature,
    int top_k,
    double top_p,
    cudaStream_t stream,
    std::uint8_t* presence
) {
    validate_and_normalize_sampling_args(batch_size, time_steps, vocab_size, temperature, top_k, top_p);
    batch_sampling_kernel<true, true><<<batch_size, BLOCKDIM_X_SAMPLE, 0, stream>>>(
        batch_size,
        time_steps,
        vocab_size,
        logits,
        penalties,
        presence,
        outputs,
        reinterpret_cast<RAND*>(states),
        probs,
        static_cast<float>(presence_penalty),
        static_cast<float>(repetition_penalty),
        static_cast<float>(penalty_decay),
        static_cast<float>(kLog2E / temperature),
        top_k,
        static_cast<float>(top_p),
        nullptr);
    return cudaGetLastError();
}

cudaError_t sample_rows_raw(
    const float* logits, float* penalties, int* outputs, void* states,
    float* probs, int batch_size, int vocab_size,
    const RowSamplingOptions* options, cudaStream_t stream,
    std::uint8_t* presence) {
    if (batch_size <= 0 || vocab_size <= 0 || vocab_size % 4 || vocab_size > 1048576)
        throw std::invalid_argument("invalid row sampler shape");
    batch_sampling_kernel<true, true><<<batch_size, BLOCKDIM_X_SAMPLE, 0, stream>>>(
        batch_size, 1, vocab_size, logits, penalties, presence, outputs,
        reinterpret_cast<RAND*>(states), probs, 0.0f, 0.0f, 1.0f, 1.0f, vocab_size, 1.0f, options);
    return cudaGetLastError();
}

cudaError_t batch_sampling_temperature_topk_topp_raw(
    const float* logits,
    int* outputs,
    void* states,
    float* probs,
    int batch_size,
    int time_steps,
    int vocab_size,
    double temperature,
    int top_k,
    double top_p,
    cudaStream_t stream
) {
    validate_and_normalize_sampling_args(batch_size, time_steps, vocab_size, temperature, top_k, top_p);
    if (temperature == 1.0 && top_k == vocab_size) {
        batch_sampling_kernel<false, false><<<batch_size, BLOCKDIM_X_SAMPLE, 0, stream>>>(
            batch_size,
            time_steps,
            vocab_size,
            logits,
            nullptr,
            nullptr,
            outputs,
            reinterpret_cast<RAND*>(states),
            probs,
            0.0f, 0.0f, 1.0f,
            static_cast<float>(kLog2E),
            vocab_size,
            static_cast<float>(top_p),
            nullptr);
    } else {
        batch_sampling_kernel<false, true><<<batch_size, BLOCKDIM_X_SAMPLE, 0, stream>>>(
            batch_size,
            time_steps,
            vocab_size,
            logits,
            nullptr,
            nullptr,
            outputs,
            reinterpret_cast<RAND*>(states),
            probs,
            0.0f, 0.0f, 1.0f,
            static_cast<float>(kLog2E / temperature),
            top_k,
            static_cast<float>(top_p),
            nullptr);
    }
    return cudaGetLastError();
}

}  // namespace rwkv_sampling

#ifndef RWKV_SAMPLING_NO_TORCH
at::Tensor batch_sampling_repetition_temperature_topk_topp(
    at::Tensor& logits,
    at::Tensor& penalties,
    at::Tensor& states,
    double      presence_penalty,
    double      repetition_penalty,
    double      penalty_decay,
    double      temperature,
    int64_t     top_k,
    double      top_p
) {
    if (logits.dtype() != at::kFloat) {
        throw std::invalid_argument(
            "Logits tensor must be of type float32 (FP32), got " +
            std::string(logits.dtype().name()) + " !\n");
    }
    const int V = logits.size(-1);
    const int B = (penalties.dim() == 2) ? penalties.size(0) : 1;
    const int T = (logits.dim() == 3) ? logits.size(1) : 1;
    int top_k_i = static_cast<int>(top_k);
    validate_and_normalize_sampling_args(B, T, V, temperature, top_k_i, top_p);

    auto stream = RWKV_SAMPLING_CURRENT_STREAM();
    auto probs = at::empty({B, V}, at::TensorOptions().dtype(at::kFloat).device(RWKV_SAMPLING_AT_DEVICE));
#ifndef RWKV_USE_HIP
    if (top_k_i != 1 && static_cast<std::int64_t>(B) * V * 4 <= 4194304) {
        cudaStreamAttrValue stream_attribute;
        stream_attribute.accessPolicyWindow.base_ptr  = probs.data_ptr();
        stream_attribute.accessPolicyWindow.num_bytes = B * V * 4;
        stream_attribute.accessPolicyWindow.hitRatio  = 1;
        stream_attribute.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        stream_attribute.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
    }
#endif
    auto out = at::empty({B}, at::TensorOptions().dtype(at::kInt).device(RWKV_SAMPLING_AT_DEVICE));
    rwkv_sampling::batch_sampling_repetition_temperature_topk_topp_raw(
        reinterpret_cast<const float*>(logits.data_ptr()),
        reinterpret_cast<float*>(penalties.data_ptr()),
        reinterpret_cast<int*>(out.data_ptr()),
        states.data_ptr(),
        reinterpret_cast<float*>(probs.data_ptr()),
        B, T, V, presence_penalty, repetition_penalty, penalty_decay,
        temperature, top_k_i, top_p, stream);
    return out;
}

at::Tensor batch_sampling_temperature_topk_topp(
    at::Tensor& logits,
    at::Tensor& states,
    double      temperature,
    int64_t     top_k,
    double      top_p
) {
    if (logits.dtype() != at::kFloat) {
        throw std::invalid_argument(
            "Logits tensor must be of type float32 (FP32), got " +
            std::string(logits.dtype().name()) + " !\n");
    }
    const int V = logits.size(-1);
    const int B = (logits.dim() >= 2) ? logits.size(0) : 1;
    const int T = (logits.dim() == 3) ? logits.size(1) : 1;
    int top_k_i = static_cast<int>(top_k);
    validate_and_normalize_sampling_args(B, T, V, temperature, top_k_i, top_p);

    auto stream = RWKV_SAMPLING_CURRENT_STREAM();
    auto probs = at::empty({B, V}, at::TensorOptions().dtype(at::kFloat).device(RWKV_SAMPLING_AT_DEVICE));
#ifndef RWKV_USE_HIP
    if (top_k_i != 1 && static_cast<std::int64_t>(B) * V * 4 <= 4194304) {
        cudaStreamAttrValue stream_attribute;
        stream_attribute.accessPolicyWindow.base_ptr  = probs.data_ptr();
        stream_attribute.accessPolicyWindow.num_bytes = B * V * 4;
        stream_attribute.accessPolicyWindow.hitRatio  = 1;
        stream_attribute.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        stream_attribute.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
    }
#endif
    auto out = at::empty({B}, at::TensorOptions().dtype(at::kInt).device(RWKV_SAMPLING_AT_DEVICE));
    rwkv_sampling::batch_sampling_temperature_topk_topp_raw(
        reinterpret_cast<const float*>(logits.data_ptr()),
        reinterpret_cast<int*>(out.data_ptr()),
        states.data_ptr(),
        reinterpret_cast<float*>(probs.data_ptr()),
        B, T, V, temperature, top_k_i, top_p, stream);
    return out;
}
#endif
