#include "projection.cuh"
#include <assert.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <map>
#include <stdexcept>
#include "tensor_kernel_utils.hpp"
#include "rwkv/kernels/projection_kernels_impl.cuh"

namespace {

using dtype = half;
using namespace rwkv7_tensor;
using rwkv7_proj::linear_wagv_rank_in_fallback_kernel;
using rwkv7_proj::linear_wagv_rank_out_fallback_kernel;

inline void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "%s failed with cublas status %d\n", what, static_cast<int>(status));
    abort();
  }
}

struct LtPlanKey {
  int M;
  int K;
  int N;
  std::size_t workspace_bytes;
  int algo_index;
  bool operator<(const LtPlanKey& o) const {
    if (M != o.M) return M < o.M;
    if (K != o.K) return K < o.K;
    if (N != o.N) return N < o.N;
    if (workspace_bytes != o.workspace_bytes) return workspace_bytes < o.workspace_bytes;
    return algo_index < o.algo_index;
  }
};

struct LtBestKey {
  int M;
  int K;
  int N;
  std::size_t workspace_bytes;
  bool trans_a;
  bool operator<(const LtBestKey& o) const {
    if (M != o.M) return M < o.M;
    if (K != o.K) return K < o.K;
    if (N != o.N) return N < o.N;
    if (workspace_bytes != o.workspace_bytes) return workspace_bytes < o.workspace_bytes;
    return trans_a < o.trans_a;
  }
};

struct LtPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  std::size_t required_workspace = 0;
  bool use_gemm_ex = false;
};

// BLAS stream selection is mutable state: one handle per host thread/device.
struct ThreadBlasHandles {
  cublasHandle_t blas = nullptr;
  cublasLtHandle_t lt = nullptr;
  cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(~std::uintptr_t(0));
  std::map<LtPlanKey, LtPlan> lt_plans;
  std::map<LtBestKey, LtPlan> lt_best_plans;
  ThreadBlasHandles() {
    check_cublas(cublasCreate(&blas), "cublasCreate");
    check_cublas(cublasLtCreate(&lt), "cublasLtCreate");
  }
  static void destroy_plan(LtPlan& p) {
    if (p.c_desc) cublasLtMatrixLayoutDestroy(p.c_desc);
    if (p.b_desc) cublasLtMatrixLayoutDestroy(p.b_desc);
    if (p.a_desc) cublasLtMatrixLayoutDestroy(p.a_desc);
    if (p.op_desc) cublasLtMatmulDescDestroy(p.op_desc);
  }
  ~ThreadBlasHandles() {
    for (auto& kv : lt_plans) destroy_plan(kv.second);
    for (auto& kv : lt_best_plans) destroy_plan(kv.second);
    cublasLtDestroy(lt);
    cublasDestroy(blas);
  }
  ThreadBlasHandles(const ThreadBlasHandles&) = delete;
  ThreadBlasHandles& operator=(const ThreadBlasHandles&) = delete;
};

inline ThreadBlasHandles& thread_blas_handles() {
  int device;
  const auto status = cudaGetDevice(&device);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  thread_local std::map<int, ThreadBlasHandles> handles;
  return handles.try_emplace(device).first->second;
}

inline cublasHandle_t blas_handle(cudaStream_t stream, const char* what) {
  ThreadBlasHandles& h = thread_blas_handles();
  if (h.last_stream != stream) {
    check_cublas(cublasSetStream(h.blas, stream), what);
    h.last_stream = stream;
  }
  return h.blas;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void lr_cp_async_16_z(
    void* shared_ptr, const void* global_ptr, int src_bytes) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;"
      :: "r"(shared_address), "l"(global_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void lr_cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Wait>
__device__ __forceinline__ void lr_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(Wait) : "memory");
}

__device__ __forceinline__ void lr_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* shared_ptr) {
  const unsigned shared_address = __cvta_generic_to_shared(shared_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(shared_address));
}

__device__ __forceinline__ void lr_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

template <int BK>
__device__ __forceinline__ __half* lr_smem_addr(__half* stage, int row, int chunk) {
  if constexpr (BK == 64) {
    return stage + row * 64 + (chunk ^ (row & 7)) * 8;
  } else {
    return stage + row * 32 + (chunk ^ ((row >> 1) & 3)) * 8;
  }
}
#endif

// Fused multi-group Tensor Core low-rank input projection:
//   Y_g[M, R_g] = X_g[M, K] @ W_g_t^T[R_g, K],  g in [0, Groups)
// Zero wasted CTAs: active N-tiles across all groups are packed contiguously into blockIdx.x.
// WARP_K > 1 splits K across warps within each CTA to saturate DRAM bandwidth when grid.x is small.
template <int Groups, int BM, int BN, int BK, int WARP_M, int WARP_N, int WARP_K, int STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__(WARP_M * WARP_N * WARP_K * 32, MIN_BLOCKS)
void linear_wagv_rank_in_mma_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    const dtype* __restrict__ v1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1,
    dtype* __restrict__ v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_N * WARP_K * 32;
  constexpr int M_SUBS = BM / (WARP_M * 16);
  constexpr int N_SUBS = BN / (WARP_N * 8);  // always 2 -> 1 ldmatrix.x4 loads both B frags
  static_assert(N_SUBS == 2, "N_SUBS must be 2");
  constexpr int K_PARTS = BK / 16;
  constexpr int CHUNKS = BK / 8;

  const int nw = (Rw + BN - 1) / BN;
  const int na = (Ra + BN - 1) / BN;
  const int ng = (Rg + BN - 1) / BN;
  const int bid = static_cast<int>(blockIdx.x);

  int R = Rw;
  int tile_n = bid;
  const dtype* x_ptr = xw;
  const dtype* wt_ptr = w1_t;
  dtype* y_ptr = w1;
  if (bid < nw) {
    // group 0
  } else if (bid < nw + na) {
    tile_n = bid - nw;
    R = Ra;
    x_ptr = xa;
    wt_ptr = a1_t;
    y_ptr = a1;
  } else if (Groups == 3 || bid < nw + na + ng) {
    tile_n = bid - nw - na;
    R = Rg;
    x_ptr = xg;
    wt_ptr = g1_t;
    y_ptr = g1;
  } else {
    tile_n = bid - nw - na - ng;
    R = Rv;
    x_ptr = xv;
    wt_ptr = v1_t;
    y_ptr = v1;
  }

  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = tile_n * BN;
  if (block_m >= M || block_n >= R) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_k = (WARP_K == 1) ? 0 : (warp / (WARP_M * WARP_N));
  const int warp_mn = (WARP_K == 1) ? warp : (warp - warp_k * (WARP_M * WARP_N));
  const int warp_m = (WARP_N == 1) ? warp_mn : (warp_mn >> 1);
  const int warp_n = (WARP_N == 1) ? 0 : (warp_mn & 1);

  union Smem {
    struct {
      __align__(128) __half x[STAGES][WARP_K][BM * BK];
      __align__(128) __half w[STAGES][WARP_K][BN * BK];
    } pipes;
    __align__(128) float red[WARP_K][BM][BN];
  };
  __shared__ Smem smem;

  float acc[M_SUBS][2][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  const int k_tiles = K / BK;
  const int k_steps = (k_tiles + WARP_K - 1) / WARP_K;
  auto fetch_stage = [&](int stage, int step, bool pred) {
    if (pred) {
      constexpr int x_per_wk = BM * CHUNKS;
      constexpr int x_segs = WARP_K * x_per_wk;
#pragma unroll
      for (int idx = tid; idx < x_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / x_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * x_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int tile = step * WARP_K + wk;
        const bool valid_tile = (WARP_K == 1) || (tile < k_tiles);
        const int gr = block_m + row;
        const int safe_r = (gr < M) ? gr : (M - 1);
        const int safe_k_base = valid_tile ? (tile * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.x[stage][wk], row, ch),
            x_ptr + static_cast<int64_t>(safe_r) * K + safe_k_base + ch * 8,
            (valid_tile && gr < M) ? 16 : 0);
      }
      constexpr int w_per_wk = BN * CHUNKS;
      constexpr int w_segs = WARP_K * w_per_wk;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int wk = (WARP_K == 1) ? 0 : (idx / w_per_wk);
        const int rem = (WARP_K == 1) ? idx : (idx - wk * w_per_wk);
        const int row = rem / CHUNKS;
        const int ch = rem & (CHUNKS - 1);
        const int tile = step * WARP_K + wk;
        const bool valid_tile = (WARP_K == 1) || (tile < k_tiles);
        const int gn = block_n + row;
        const int safe_n = (gn < R) ? gn : (R - 1);
        const int safe_k_base = valid_tile ? (tile * BK) : 0;
        lr_cp_async_16_z(
            lr_smem_addr<BK>(smem.pipes.w[stage][wk], row, ch),
            wt_ptr + static_cast<int64_t>(safe_n) * K + safe_k_base + ch * 8,
            (valid_tile && gn < R) ? 16 : 0);
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[4]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(smem.pipes.x[stage][warp_k], row, ch));
    }
    const int n_row = warp_n * 16 + ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
    lr_ldmatrix_x4(b[0], b[1], b[2], b[3],
                   lr_smem_addr<BK>(smem.pipes.w[stage][warp_k], n_row, k_ch));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_steps);
  }

  if (k_steps > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][4];

    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);

    for (int step = 0; step < k_steps; ++step) {
      const int stage = step % STAGES;
      const int write_stage = (step + STAGES - 1) % STAGES;
      const int next_step = step + STAGES - 1;

#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_step, next_step < k_steps);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][0], b_buf[cur][1]);
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (step + 1 < k_steps) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((step + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int m = 0; m < M_SUBS; ++m) {
          lr_mma_m16n8k16(acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3],
                          a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                          b_buf[cur][2], b_buf[cur][3]);
        }
      }
    }
  }
  lr_cp_async_wait<0>();

  const int g = lane >> 2;
  const int r = lane & 3;
  if constexpr (WARP_K == 1) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
      const int row1 = row0 + 8;
#pragma unroll
      for (int ns = 0; ns < 2; ++ns) {
        const int col = block_n + (warp_n * 2 + ns) * 8 + 2 * r;
        if (col < R) {
          if (row0 < M) {
            *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row0) * R + col) =
                __floats2half2_rn(acc[m][ns][0], acc[m][ns][1]);
          }
          if (row1 < M) {
            *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row1) * R + col) =
                __floats2half2_rn(acc[m][ns][2], acc[m][ns][3]);
          }
        }
      }
    }
  } else {
    __syncthreads();
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int lr0 = (warp_m * M_SUBS + m) * 16 + g;
      const int lr1 = lr0 + 8;
#pragma unroll
      for (int ns = 0; ns < 2; ++ns) {
        const int lc = (warp_n * 2 + ns) * 8 + 2 * r;
        smem.red[warp_k][lr0][lc] = acc[m][ns][0];
        smem.red[warp_k][lr0][lc + 1] = acc[m][ns][1];
        smem.red[warp_k][lr1][lc] = acc[m][ns][2];
        smem.red[warp_k][lr1][lc + 1] = acc[m][ns][3];
      }
    }
    __syncthreads();
    constexpr int out_pairs = BM * (BN / 2);
    for (int idx = tid; idx < out_pairs; idx += THREADS) {
      const int rm = idx / (BN / 2);
      const int lc = (idx - rm * (BN / 2)) * 2;
      const int row = block_m + rm;
      const int col = block_n + lc;
      if (row < M && col < R) {
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int wk = 0; wk < WARP_K; ++wk) {
          s0 += smem.red[wk][rm][lc];
          s1 += smem.red[wk][rm][lc + 1];
        }
        *reinterpret_cast<__half2*>(y_ptr + static_cast<int64_t>(row) * R + col) =
            __floats2half2_rn(s0, s1);
      }
    }
  }
#else
  (void)M; (void)K; (void)Rw; (void)Ra; (void)Rg; (void)Rv;
  (void)xw; (void)xa; (void)xg; (void)xv;
  (void)w1_t; (void)a1_t; (void)g1_t; (void)v1_t;
  (void)w1; (void)a1; (void)g1; (void)v1;
#endif
}

// Fused multi-group Tensor Core low-rank output projection:
//   group 0: w12   = tanh(w1) @ w2_t^T
//   group 1: a12   = a1       @ a2_t^T
//   group 2: g     = sigmoid(g1) @ g2_t^T
//   group 3: v_out = lerp(v_base, v_first, sigmoid(v0 + v1 @ v2_t^T))
template <int Groups, int BM, int BN, int BK, int WARP_M, int WARP_N, int STAGES, int MIN_BLOCKS>
__global__ __launch_bounds__(WARP_M * WARP_N * 32, MIN_BLOCKS)
void linear_wagv_rank_out_mma_kernel(
    int M,
    int C,
    int Kw,
    int Ka,
    int Kg,
    int Kv,
    const dtype* __restrict__ w1,
    const dtype* __restrict__ a1,
    const dtype* __restrict__ g1,
    const dtype* __restrict__ v1,
    const dtype* __restrict__ w2_t,
    const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t,
    const dtype* __restrict__ v2_t,
    const dtype* __restrict__ v_base,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ w_out,
    dtype* __restrict__ a_out,
    dtype* __restrict__ g_out,
    dtype* __restrict__ v_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int THREADS = WARP_M * WARP_N * 32;
  constexpr int M_SUBS = BM / (WARP_M * 16);
  constexpr int N_SUBS = BN / (WARP_N * 8);
  static_assert(N_SUBS == 4 && (BK == 32 || BK == 64), "expected 32 cols/warp (N_SUBS=4), BK in {32,64}");
  constexpr int K_PARTS = BK / 16;  // 2 or 4
  constexpr int CHUNKS = BK / 8;    // 4 or 8

  const int block_n = static_cast<int>(blockIdx.x) * BN;
  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int group = static_cast<int>(blockIdx.z);
  if (block_m >= M || block_n >= C) return;

  int K = Kw;
  const dtype* x_ptr = w1;
  const dtype* wt_ptr = w2_t;
  dtype* y_ptr = w_out;
  if (group == 1) {
    K = Ka;
    x_ptr = a1;
    wt_ptr = a2_t;
    y_ptr = a_out;
  } else if (group == 2) {
    K = Kg;
    x_ptr = g1;
    wt_ptr = g2_t;
    y_ptr = g_out;
  } else if (Groups == 4 && group == 3) {
    K = Kv;
    x_ptr = v1;
    wt_ptr = v2_t;
    y_ptr = v_out;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (WARP_M == 1) ? 0 : (warp / WARP_N);
  const int warp_n = (WARP_M == 1) ? warp : (warp % WARP_N);

  __shared__ __align__(128) __half x_shared[STAGES][BM * BK];
  __shared__ __align__(128) __half w_shared[STAGES][BN * BK];

  float acc[M_SUBS][N_SUBS][4];
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
#pragma unroll
    for (int n = 0; n < N_SUBS; ++n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    }
  }

  const int k_tiles = K / BK;
  auto fetch_stage = [&](int stage, int tile, bool pred) {
    if (pred) {
      const int k_base = tile * BK;
      // Load W_t[block_n..block_n+63, k_base..k_base+31] via cp.async.16
      constexpr int w_segs = BN * CHUNKS;
#pragma unroll
      for (int idx = tid; idx < w_segs; idx += THREADS) {
        const int row = idx / CHUNKS;
        const int ch = idx & (CHUNKS - 1);
        lr_cp_async_16_z(
            lr_smem_addr<BK>(w_shared[stage], row, ch),
            wt_ptr + static_cast<int64_t>(block_n + row) * K + k_base + ch * 8,
            16);
      }
      // Load X[block_m..block_m+BM-1, k_base..k_base+31] with fused tanh/sigmoid for groups 0/2
      constexpr int x_segs = BM * CHUNKS;
      if (group == 0 || group == 2) {
#pragma unroll
        for (int idx = tid; idx < x_segs; idx += THREADS) {
          const int row = idx / CHUNKS;
          const int ch = idx & (CHUNKS - 1);
          const int gr = block_m + row;
          uint4 out_v = make_uint4(0, 0, 0, 0);
          if (gr < M) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                x_ptr + static_cast<int64_t>(gr) * K + k_base + ch * 8);
            const __half2* in_h2 = reinterpret_cast<const __half2*>(&raw);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const float2 f = __half22float2(in_h2[p]);
              if (group == 0) {
                dst_h2[p] = __floats2half2_rn(tanhf(f.x), tanhf(f.y));
              } else {
                dst_h2[p] = __floats2half2_rn(1.0f / (1.0f + expf(-f.x)),
                                              1.0f / (1.0f + expf(-f.y)));
              }
            }
          }
          *reinterpret_cast<uint4*>(lr_smem_addr<BK>(x_shared[stage], row, ch)) = out_v;
        }
      } else {
#pragma unroll
        for (int idx = tid; idx < x_segs; idx += THREADS) {
          const int row = idx / CHUNKS;
          const int ch = idx & (CHUNKS - 1);
          const int gr = block_m + row;
          const int safe_r = (gr < M) ? gr : (M - 1);
          lr_cp_async_16_z(
              lr_smem_addr<BK>(x_shared[stage], row, ch),
              x_ptr + static_cast<int64_t>(safe_r) * K + k_base + ch * 8,
              (gr < M) ? 16 : 0);
        }
      }
    }
    lr_cp_async_commit();
  };

  auto load_ab = [&](int stage, int kp, uint32_t (&a)[M_SUBS][4], uint32_t (&b)[8]) {
#pragma unroll
    for (int m = 0; m < M_SUBS; ++m) {
      const int row = (warp_m * M_SUBS + m) * 16 + (lane & 15);
      const int ch = kp * 2 + (lane >> 4);
      lr_ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                     lr_smem_addr<BK>(x_shared[stage], row, ch));
    }
    const int n_off = ((lane >> 4) << 3) + (lane & 7);
    const int k_ch = kp * 2 + ((lane >> 3) & 1);
    lr_ldmatrix_x4(b[0], b[1], b[2], b[3],
                   lr_smem_addr<BK>(w_shared[stage], warp_n * 32 + n_off, k_ch));
    lr_ldmatrix_x4(b[4], b[5], b[6], b[7],
                   lr_smem_addr<BK>(w_shared[stage], warp_n * 32 + 16 + n_off, k_ch));
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    fetch_stage(s, s, s < k_tiles);
  }

  if (k_tiles > 0) {
    uint32_t a_buf[2][M_SUBS][4];
    uint32_t b_buf[2][8];

    lr_cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_ab(0, 0, a_buf[0], b_buf[0]);

    for (int tile = 0; tile < k_tiles; ++tile) {
      const int stage = tile % STAGES;
      const int write_stage = (tile + STAGES - 1) % STAGES;
      const int next_tile = tile + STAGES - 1;

#pragma unroll
      for (int kp = 0; kp < K_PARTS; ++kp) {
        const int cur = kp & 1;
        const int nxt = cur ^ 1;
        if (kp == 0) {
          fetch_stage(write_stage, next_tile, next_tile < k_tiles);
        }
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
        if (kp + 1 < K_PARTS) {
          load_ab(stage, kp + 1, a_buf[nxt], b_buf[nxt]);
        } else if (tile + 1 < k_tiles) {
          lr_cp_async_wait<STAGES - 2>();
          __syncthreads();
          load_ab((tile + 1) % STAGES, 0, a_buf[0], b_buf[0]);
        }
#pragma unroll
        for (int ns = 2; ns < 4; ++ns) {
#pragma unroll
          for (int m = 0; m < M_SUBS; ++m) {
            lr_mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                            a_buf[cur][m][0], a_buf[cur][m][1], a_buf[cur][m][2], a_buf[cur][m][3],
                            b_buf[cur][ns * 2], b_buf[cur][ns * 2 + 1]);
          }
        }
      }
    }
  }
  lr_cp_async_wait<0>();

  const int g = lane >> 2;
  const int r = lane & 3;
  float2 v0_reg[4];
  if (Groups == 4 && group == 3) {
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int col = block_n + (warp_n * 4 + ns) * 8 + 2 * r;
      v0_reg[ns] = __half22float2(__ldg(reinterpret_cast<const __half2*>(v0 + col)));
    }
  }
#pragma unroll
  for (int m = 0; m < M_SUBS; ++m) {
    const int row0 = block_m + (warp_m * M_SUBS + m) * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int col = block_n + (warp_n * 4 + ns) * 8 + 2 * r;
      if (row0 < M) {
        const int64_t off0 = static_cast<int64_t>(row0) * C + col;
        if (Groups == 4 && group == 3) {
          const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(v_base + off0));
          const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_first + off0));
          const float g0 = 1.0f / (1.0f + expf(-(v0_reg[ns].x + acc[m][ns][0])));
          const float g1 = 1.0f / (1.0f + expf(-(v0_reg[ns].y + acc[m][ns][1])));
          *reinterpret_cast<__half2*>(y_ptr + off0) =
              __floats2half2_rn(vb.x + (vf.x - vb.x) * g0, vb.y + (vf.y - vb.y) * g1);
        } else {
          *reinterpret_cast<__half2*>(y_ptr + off0) =
              __floats2half2_rn(acc[m][ns][0], acc[m][ns][1]);
        }
      }
      if (row1 < M) {
        const int64_t off1 = static_cast<int64_t>(row1) * C + col;
        if (Groups == 4 && group == 3) {
          const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(v_base + off1));
          const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_first + off1));
          const float g0 = 1.0f / (1.0f + expf(-(v0_reg[ns].x + acc[m][ns][2])));
          const float g1 = 1.0f / (1.0f + expf(-(v0_reg[ns].y + acc[m][ns][3])));
          *reinterpret_cast<__half2*>(y_ptr + off1) =
              __floats2half2_rn(vb.x + (vf.x - vb.x) * g0, vb.y + (vf.y - vb.y) * g1);
        } else {
          *reinterpret_cast<__half2*>(y_ptr + off1) =
              __floats2half2_rn(acc[m][ns][2], acc[m][ns][3]);
        }
      }
    }
  }
#else
  (void)M; (void)C; (void)Kw; (void)Ka; (void)Kg; (void)Kv;
  (void)w1; (void)a1; (void)g1; (void)v1;
  (void)w2_t; (void)a2_t; (void)g2_t; (void)v2_t;
  (void)v_base; (void)v_first; (void)v0;
  (void)w_out; (void)a_out; (void)g_out; (void)v_out;
#endif
}

// Vectorized 16B uint4 compact Warp-GEMV for small-batch (M = 1..8) low-rank input
// projection: zero wasted CTAs (active channels packed contiguously across groups),
// zero shared memory, zero __syncthreads(), 100% coalesced 512B/warp loads.
template <int Groups, int Rows>
__global__ __launch_bounds__(128, 6) void linear_wagv_rank_in_vec_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    const dtype* __restrict__ xw,
    const dtype* __restrict__ xa,
    const dtype* __restrict__ xg,
    const dtype* __restrict__ xv,
    const dtype* __restrict__ w1_t,
    const dtype* __restrict__ a1_t,
    const dtype* __restrict__ g1_t,
    const dtype* __restrict__ v1_t,
    dtype* __restrict__ w1,
    dtype* __restrict__ a1,
    dtype* __restrict__ g1,
    dtype* __restrict__ v1) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gw = static_cast<int>(blockIdx.x) * 4 + warp;
  const int total_r = Rw + Ra + Rg + (Groups == 4 ? Rv : 0);
  if (gw >= total_r) return;

  int r = gw;
  int R = Rw;
  const dtype* x_ptr = xw;
  const dtype* wt_ptr = w1_t;
  dtype* y_ptr = w1;
  if (gw < Rw) {
    // group 0
  } else if (gw < Rw + Ra) {
    r = gw - Rw;
    R = Ra;
    x_ptr = xa;
    wt_ptr = a1_t;
    y_ptr = a1;
  } else if (Groups == 3 || gw < Rw + Ra + Rg) {
    r = gw - Rw - Ra;
    R = Rg;
    x_ptr = xg;
    wt_ptr = g1_t;
    y_ptr = g1;
  } else {
    r = gw - Rw - Ra - Rg;
    R = Rv;
    x_ptr = xv;
    wt_ptr = v1_t;
    y_ptr = v1;
  }

  float acc[Rows];
#pragma unroll
  for (int m = 0; m < Rows; ++m) acc[m] = 0.0f;

  const int K8 = K >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(r) * K);
  for (int k8 = lane; k8 < K8; k8 += 32) {
    const uint4 wv = __ldcs(w_u4 + k8);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    float2 wf[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) wf[p] = __half22float2(wh[p]);
#pragma unroll
    for (int m = 0; m < Rows; ++m) {
      if (Rows == 1 || m < M) {
        const uint4 xv4 = __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + k8);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 xf = __half22float2(xh[p]);
          acc[m] = fmaf(xf.x, wf[p].x, acc[m]);
          acc[m] = fmaf(xf.y, wf[p].y, acc[m]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
    if (Rows == 1 || m < M) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) {
        *reinterpret_cast<__half*>(y_ptr + static_cast<int64_t>(m) * R + r) = __float2half_rn(s);
      }
    }
  }
}

// Vectorized 16B uint4 8-lane sub-warp GEMV for small-batch (M = 1..8) low-rank output
// projection with fused tanh (group 0), sigmoid (group 2), and vres_gate (group 3).
// Cooperatively stages activated FP32 x into SMEM once per CTA (16x fewer tanh/sigmoid
// SFU ops and L1 loads across the 16 sub-warps) and converts weights once across Rows.
template <int Groups, int Rows>
__global__ __launch_bounds__(128, 6) void linear_wagv_rank_out_vec_kernel(
    int M,
    int C,
    int Kw,
    int Ka,
    int Kg,
    int Kv,
    const dtype* __restrict__ w1,
    const dtype* __restrict__ a1,
    const dtype* __restrict__ g1,
    const dtype* __restrict__ v1,
    const dtype* __restrict__ w2_t,
    const dtype* __restrict__ a2_t,
    const dtype* __restrict__ g2_t,
    const dtype* __restrict__ v2_t,
    const dtype* __restrict__ v_base,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ w_out,
    dtype* __restrict__ a_out,
    dtype* __restrict__ g_out,
    dtype* __restrict__ v_out) {
  const int sub = threadIdx.x >> 3;  // 0..15
  const int sl = threadIdx.x & 7;    // 0..7
  const int n0 = static_cast<int>(blockIdx.x) * 32 + sub * 2;
  const int group = static_cast<int>(blockIdx.z);
  const bool active = (n0 + 1 < C);

  int K = Kw;
  const dtype* x_ptr = w1;
  const dtype* wt_ptr = w2_t;
  dtype* y_ptr = w_out;
  if (group == 1) {
    K = Ka;
    x_ptr = a1;
    wt_ptr = a2_t;
    y_ptr = a_out;
  } else if (group == 2) {
    K = Kg;
    x_ptr = g1;
    wt_ptr = g2_t;
    y_ptr = g_out;
  } else if (Groups == 4 && group == 3) {
    K = Kv;
    x_ptr = v1;
    wt_ptr = v2_t;
    y_ptr = v_out;
  }

  float acc0[Rows];
  float acc1[Rows];
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  if constexpr (Rows <= 2) {
    // M = 1..2: zero-SMEM, zero-barrier direct streaming so DRAM weight loads start immediately.
    if (!active) return;
    const int K8 = K >> 3;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0) * K);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0 + 1) * K);
    for (int k8 = sl; k8 < K8; k8 += 8) {
      const uint4 wv0 = __ldcs(w0_u4 + k8);
      const uint4 wv1 = __ldcs(w1_u4 + k8);
      const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
      const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
      float2 w0f[4], w1f[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        w0f[p] = __half22float2(wh0[p]);
        w1f[p] = __half22float2(wh1[p]);
      }
#pragma unroll
      for (int m = 0; m < Rows; ++m) {
        if (Rows == 1 || m < M) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + k8);
          const __half2* xh = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            float2 xf = __half22float2(xh[p]);
            if (group == 0) {
              xf.x = tanhf(xf.x);
              xf.y = tanhf(xf.y);
            } else if (group == 2) {
              xf.x = 1.0f / (1.0f + expf(-xf.x));
              xf.y = 1.0f / (1.0f + expf(-xf.y));
            }
            acc0[m] = fmaf(xf.x, w0f[p].x, acc0[m]);
            acc0[m] = fmaf(xf.y, w0f[p].y, acc0[m]);
            acc1[m] = fmaf(xf.x, w1f[p].x, acc1[m]);
            acc1[m] = fmaf(xf.y, w1f[p].y, acc1[m]);
          }
        }
      }
    }
  } else {
    constexpr int kChunk = (Rows <= 4) ? 512 : 256;
    __shared__ __align__(16) float xs[Rows][kChunk];

    for (int k0 = 0; k0 < K; k0 += kChunk) {
      const int k_len = min(kChunk, K - k0);
      const int half_pairs = k_len >> 1;
      const int total_pairs = Rows * half_pairs;
      for (int idx = threadIdx.x; idx < total_pairs; idx += 128) {
        const int m = idx / half_pairs;
        if (m < M) {
          const int kp = (idx - m * half_pairs) << 1;
          float2 xf = __half22float2(__ldg(
              reinterpret_cast<const __half2*>(x_ptr + static_cast<int64_t>(m) * K + k0 + kp)));
          if (group == 0) {
            xf.x = tanhf(xf.x);
            xf.y = tanhf(xf.y);
          } else if (group == 2) {
            xf.x = 1.0f / (1.0f + expf(-xf.x));
            xf.y = 1.0f / (1.0f + expf(-xf.y));
          }
          *reinterpret_cast<float2*>(&xs[m][kp]) = xf;
        }
      }
      __syncthreads();

      if (active) {
        const int k8_end = k_len >> 3;
        const uint4* w0_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0) * K + k0);
        const uint4* w1_u4 = reinterpret_cast<const uint4*>(wt_ptr + static_cast<int64_t>(n0 + 1) * K + k0);
        for (int k8 = sl; k8 < k8_end; k8 += 8) {
          const uint4 wv0 = __ldcs(w0_u4 + k8);
          const uint4 wv1 = __ldcs(w1_u4 + k8);
          const __half2* wh0 = reinterpret_cast<const __half2*>(&wv0);
          const __half2* wh1 = reinterpret_cast<const __half2*>(&wv1);
          float2 w0f[4], w1f[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            w0f[p] = __half22float2(wh0[p]);
            w1f[p] = __half22float2(wh1[p]);
          }
#pragma unroll
          for (int m = 0; m < Rows; ++m) {
            if (m < M) {
              const float4 xlo = *reinterpret_cast<const float4*>(&xs[m][k8 * 8]);
              const float4 xhi = *reinterpret_cast<const float4*>(&xs[m][k8 * 8 + 4]);
              acc0[m] = fmaf(xlo.x, w0f[0].x, acc0[m]);
              acc0[m] = fmaf(xlo.y, w0f[0].y, acc0[m]);
              acc0[m] = fmaf(xlo.z, w0f[1].x, acc0[m]);
              acc0[m] = fmaf(xlo.w, w0f[1].y, acc0[m]);
              acc0[m] = fmaf(xhi.x, w0f[2].x, acc0[m]);
              acc0[m] = fmaf(xhi.y, w0f[2].y, acc0[m]);
              acc0[m] = fmaf(xhi.z, w0f[3].x, acc0[m]);
              acc0[m] = fmaf(xhi.w, w0f[3].y, acc0[m]);
              acc1[m] = fmaf(xlo.x, w1f[0].x, acc1[m]);
              acc1[m] = fmaf(xlo.y, w1f[0].y, acc1[m]);
              acc1[m] = fmaf(xlo.z, w1f[1].x, acc1[m]);
              acc1[m] = fmaf(xlo.w, w1f[1].y, acc1[m]);
              acc1[m] = fmaf(xhi.x, w1f[2].x, acc1[m]);
              acc1[m] = fmaf(xhi.y, w1f[2].y, acc1[m]);
              acc1[m] = fmaf(xhi.z, w1f[3].x, acc1[m]);
              acc1[m] = fmaf(xhi.w, w1f[3].y, acc1[m]);
            }
          }
        }
      }
      if (k0 + kChunk < K) __syncthreads();
    }
    if (!active) return;
  }

  float2 v0v = make_float2(0.0f, 0.0f);
  if (Groups == 4 && group == 3 && sl == 0) {
    v0v = __half22float2(__ldg(reinterpret_cast<const __half2*>(v0 + n0)));
  }
#pragma unroll
  for (int m = 0; m < Rows; ++m) {
    if (Rows == 1 || m < M) {
      float s0 = acc0[m];
      float s1 = acc1[m];
      s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
      if (sl == 0) {
        const int64_t off = static_cast<int64_t>(m) * C + n0;
        if (Groups == 4 && group == 3) {
          const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(v_base + off));
          const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(v_first + off));
          const float g0 = 1.0f / (1.0f + expf(-(v0v.x + s0)));
          const float g1 = 1.0f / (1.0f + expf(-(v0v.y + s1)));
          *reinterpret_cast<__half2*>(y_ptr + off) =
              __floats2half2_rn(vb.x + (vf.x - vb.x) * g0, vb.y + (vf.y - vb.y) * g1);
        } else {
          *reinterpret_cast<__half2*>(y_ptr + off) = __floats2half2_rn(s0, s1);
        }
      }
    }
  }
}

}  // namespace

void rwkv7_v3a_linear_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasHandle_t handle = blas_handle(stream, "linear_f16 cublasSetStream");
  // Row-major y[M,N] = x[M,K] @ weight[K,N] is column-major
  // y^T[N,M] = weight^T[N,K] @ x^T[K,M].
  check_cublas(cublasGemmEx(
      handle,
      CUBLAS_OP_N,
      CUBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight,
      CUDA_R_16F,
      N,
      x,
      CUDA_R_16F,
      K,
      &beta,
      y,
      CUDA_R_16F,
      N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "linear_f16 cublasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasHandle_t handle = blas_handle(stream, "linear_f16_orig cublasSetStream");
  // weight_orig is row-major [N,K], i.e. column-major [K,N].
  // y[M,N] = x[M,K] @ weight_orig[N,K]^T.
  check_cublas(cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight_orig,
      CUDA_R_16F,
      K,
      x,
      CUDA_R_16F,
      K,
      &beta,
      y,
      CUDA_R_16F,
      N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "linear_f16_orig cublasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_lt_cfg_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, int algo_index, half* y) {
  if (M == 0 || N == 0 || K == 0) {
    return;
  }

  ThreadBlasHandles& handles = thread_blas_handles();
  cublasLtHandle_t handle = handles.lt;
  const LtPlanKey key{M, K, N, workspace_bytes, algo_index};
  auto it = handles.lt_plans.find(key);
  if (it == handles.lt_plans.end()) {
    LtPlan plan{};
    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "linear_f16_orig_lt desc");
    const cublasOperation_t transa = CUBLAS_OP_T;
    const cublasOperation_t transb = CUBLAS_OP_N;
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)), "linear_f16_orig_lt transa");
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)), "linear_f16_orig_lt transb");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16F, K, N, K), "linear_f16_orig_lt a layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16F, K, M, K), "linear_f16_orig_lt b layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16F, N, M, N), "linear_f16_orig_lt c layout");
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "linear_f16_orig_lt preference");
    check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)),
                 "linear_f16_orig_lt workspace");

    cublasLtMatmulHeuristicResult_t heuristics[64];
    int returned = 0;
    check_cublas(cublasLtMatmulAlgoGetHeuristic(
        handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc, pref,
        64, heuristics, &returned), "linear_f16_orig_lt heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (returned <= 0) {
      fprintf(stderr, "linear_f16_orig_lt found no algorithm\n");
      abort();
    }
    const int selected_algo = (algo_index >= 0 && algo_index < returned) ? algo_index : 0;
    plan.algo = heuristics[selected_algo].algo;
    it = handles.lt_plans.emplace(key, plan).first;
  }

  const LtPlan& plan = it->second;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(cublasLtMatmul(
      handle,
      plan.op_desc,
      &alpha,
      weight_orig,
      plan.a_desc,
      x,
      plan.b_desc,
      &beta,
      y,
      plan.c_desc,
      y,
      plan.c_desc,
      &plan.algo,
      workspace,
      workspace_bytes,
      stream),
      "linear_f16_orig_lt matmul");
}

bool rwkv7_v3a_lt_autotune_enabled() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("RWKV_LT_AUTOTUNE")) {
      if (env[0] == '0' && env[1] == '\0') return false;
      if (std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) return false;
    }
    return true;
  }();
  return enabled;
}

namespace {

inline bool is_lt_autotune_bucket(int M) {
  switch (M) {
    case 12:
    case 16:
    case 24:
    case 32:
    case 48:
    case 64:
    case 96:
    case 128:
    case 192:
    case 256:
    case 512:
    case 1024:
    case 2048:
    case 4096:
    case 8192:
      return true;
    default:
      return false;
  }
}

void linear_f16_lt_best_impl(
    cudaStream_t stream, int M, int K, int N, bool trans_a,
    const half* x, const half* weight,
    void* workspace, std::size_t workspace_bytes, half* y) {
  if (M == 0 || N == 0 || K == 0) return;

  const std::size_t cap_ws = std::min<std::size_t>(workspace_bytes, static_cast<std::size_t>(128) << 20);
  ThreadBlasHandles& handles = thread_blas_handles();
  const LtBestKey key{M, K, N, cap_ws, trans_a};
  auto it = handles.lt_best_plans.find(key);

  if (it == handles.lt_best_plans.end()) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    // Only run the one-time micro-benchmark on fixed decode/prefill bucket sizes;
    // arbitrary variable-length hybrid token counts must NEVER synchronize the GPU!
    const bool allow_bench = !capturing && is_lt_autotune_bucket(M);

    LtPlan plan{};
    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "lt_best desc");
    const cublasOperation_t transa = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t transb = CUBLAS_OP_N;
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)), "lt_best transa");
    check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)), "lt_best transb");
    if (trans_a) {
      check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16F, K, N, K), "lt_best a layout");
    } else {
      check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16F, N, K, N), "lt_best a layout");
    }
    check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16F, K, M, K), "lt_best b layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16F, N, M, N), "lt_best c layout");
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "lt_best pref");
    check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap_ws, sizeof(cap_ws)), "lt_best ws");

    constexpr int kMaxHeuristics = 16;
    cublasLtMatmulHeuristicResult_t heuristics[kMaxHeuristics];
    int returned = 0;
    const cublasStatus_t hstat = cublasLtMatmulAlgoGetHeuristic(
        handles.lt, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
        pref, kMaxHeuristics, heuristics, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    if (hstat != CUBLAS_STATUS_SUCCESS || returned <= 0) {
      ThreadBlasHandles::destroy_plan(plan);
      plan = LtPlan{};
      plan.use_gemm_ex = true;
      it = handles.lt_best_plans.emplace(key, plan).first;
    } else if (!allow_bench) {
      // Never synchronize during CUDA Graph capture or arbitrary varlen M; pick top heuristic directly.
      plan.algo = heuristics[0].algo;
      plan.required_workspace = heuristics[0].workspaceSize;
      it = handles.lt_best_plans.emplace(key, plan).first;
    } else {
      // One-time micro-benchmark across top cuBLASLt heuristics and cublasGemmEx.
      // Safe because beta=0 overwrites y unconditionally and happens once per (M,K,N).
      const float alpha = 1.0f;
      const float beta = 0.0f;
      cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
      cudaEventCreate(&ev_start);
      cudaEventCreate(&ev_stop);
      auto time_gemm_ex = [&]() -> float {
        auto run_once = [&]() {
          if (trans_a) {
            rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight, y);
          } else {
            rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight, y);
          }
        };
        run_once();
        cudaEventRecord(ev_start, stream);
        run_once();
        run_once();
        run_once();
        cudaEventRecord(ev_stop, stream);
        if (cudaEventSynchronize(ev_stop) != cudaSuccess) return 1e30f;
        float ms = 1e30f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        return ms;
      };

      float best_ms = time_gemm_ex();
      int best_idx = -1;  // -1 => cublasGemmEx
      const int n_eval = std::min(returned, 12);
      for (int i = 0; i < n_eval; ++i) {
        if (heuristics[i].state != CUBLAS_STATUS_SUCCESS) continue;
        if (heuristics[i].workspaceSize > cap_ws) continue;
        auto run_lt = [&]() -> cublasStatus_t {
          return cublasLtMatmul(
              handles.lt, plan.op_desc, &alpha, weight, plan.a_desc,
              x, plan.b_desc, &beta, y, plan.c_desc, y, plan.c_desc,
              &heuristics[i].algo, workspace, cap_ws, stream);
        };
        if (run_lt() != CUBLAS_STATUS_SUCCESS) continue;
        cudaEventRecord(ev_start, stream);
        cublasStatus_t st = run_lt();
        if (st == CUBLAS_STATUS_SUCCESS) st = run_lt();
        if (st == CUBLAS_STATUS_SUCCESS) st = run_lt();
        cudaEventRecord(ev_stop, stream);
        if (st != CUBLAS_STATUS_SUCCESS || cudaEventSynchronize(ev_stop) != cudaSuccess) {
          (void)cudaGetLastError();
          continue;
        }
        float ms = 1e30f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        if (ms < best_ms) {
          best_ms = ms;
          best_idx = i;
        }
      }
      cudaEventDestroy(ev_start);
      cudaEventDestroy(ev_stop);

      if (best_idx < 0) {
        ThreadBlasHandles::destroy_plan(plan);
        plan = LtPlan{};
        plan.use_gemm_ex = true;
      } else {
        plan.algo = heuristics[best_idx].algo;
        plan.required_workspace = heuristics[best_idx].workspaceSize;
        plan.use_gemm_ex = false;
      }
      it = handles.lt_best_plans.emplace(key, plan).first;
    }
  }

  const LtPlan& plan = it->second;
  if (plan.use_gemm_ex) {
    if (trans_a) {
      rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight, y);
    } else {
      rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight, y);
    }
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(cublasLtMatmul(
      handles.lt,
      plan.op_desc,
      &alpha,
      weight,
      plan.a_desc,
      x,
      plan.b_desc,
      &beta,
      y,
      plan.c_desc,
      y,
      plan.c_desc,
      &plan.algo,
      workspace,
      cap_ws,
      stream),
      "linear_f16_lt_best matmul");
}

}  // namespace

void rwkv7_v3a_linear_f16_orig_lt_best_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y) {
  linear_f16_lt_best_impl(stream, M, K, N, true, x, weight_orig, workspace, workspace_bytes, y);
}

void rwkv7_v3a_linear_f16_lt_best_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight,
    void* workspace, std::size_t workspace_bytes, half* y) {
  linear_f16_lt_best_impl(stream, M, K, N, false, x, weight, workspace, workspace_bytes, y);
}

bool rwkv7_v3a_lowrank_mma_supported() {
  static const bool supported = []() {
    if (const char* env = std::getenv("RWKV_LOWRANK_MMA")) {
      if (env[0] == '0' && env[1] == '\0') return false;
    }
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 8;
  }();
  return supported;
}

namespace {

template <int Groups>
void linear_wagv_rank_in_launch_impl(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1) {
  const bool ranks_mma_ok = (Rw % 16 == 0) && (Ra % 16 == 0) && (Rg % 16 == 0) &&
                            (Groups < 4 || (Rv % 16 == 0));
  if (M >= 3 && rwkv7_v3a_lowrank_mma_supported() && (K % 64 == 0) && ranks_mma_ok) {
    const int n_tiles_16 = ceil_div(Rw, 16) + ceil_div(Ra, 16) + ceil_div(Rg, 16) +
                           (Groups == 4 ? ceil_div(Rv, 16) : 0);
    if (M <= 16) {
      linear_wagv_rank_in_mma_kernel<Groups, 16, 16, 64, 1, 1, 4, 2, 3>
          <<<dim3(n_tiles_16, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 32) {
      linear_wagv_rank_in_mma_kernel<Groups, 32, 16, 64, 2, 1, 2, 3, 2>
          <<<dim3(n_tiles_16, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 64) {
      linear_wagv_rank_in_mma_kernel<Groups, 64, 16, 64, 4, 1, 1, 3, 3>
          <<<dim3(n_tiles_16, 1, 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else {
      const int n_tiles_32 = ceil_div(Rw, 32) + ceil_div(Ra, 32) + ceil_div(Rg, 32) +
                             (Groups == 4 ? ceil_div(Rv, 32) : 0);
      linear_wagv_rank_in_mma_kernel<Groups, 64, 32, 64, 2, 2, 1, 3, 2>
          <<<dim3(n_tiles_32, ceil_div(M, 64), 1), 128, 0, stream>>>(
              M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    }
    return;
  }
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(xw) | reinterpret_cast<std::uintptr_t>(xa) |
      reinterpret_cast<std::uintptr_t>(xg) | reinterpret_cast<std::uintptr_t>(w1_t) |
      reinterpret_cast<std::uintptr_t>(a1_t) | reinterpret_cast<std::uintptr_t>(g1_t) |
      (Groups == 4 ? (reinterpret_cast<std::uintptr_t>(xv) | reinterpret_cast<std::uintptr_t>(v1_t)) : 0u);
  if (M >= 1 && M <= 8 && (K % 8 == 0) && (align_mask & 15u) == 0) {
    const int blocks = static_cast<int>(ceil_div(Rw + Ra + Rg + (Groups == 4 ? Rv : 0), 4));
    if (M == 1) {
      linear_wagv_rank_in_vec_kernel<Groups, 1><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 2) {
      linear_wagv_rank_in_vec_kernel<Groups, 2><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else if (M <= 4) {
      linear_wagv_rank_in_vec_kernel<Groups, 4><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    } else {
      linear_wagv_rank_in_vec_kernel<Groups, 8><<<blocks, 128, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
    }
    return;
  }
  const int Rmax = Groups == 4 ? std::max(std::max(Rw, Ra), std::max(Rg, Rv))
                               : std::max(Rw, std::max(Ra, Rg));
  if (M <= 1) {
    linear_wagv_rank_in_fallback_kernel<Groups, 256, 1><<<dim3(Rmax, M, Groups), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  } else if (M <= 4) {
    linear_wagv_rank_in_fallback_kernel<Groups, 256, 4><<<dim3(Rmax, ceil_div(M, 4), Groups), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  } else {
    linear_wagv_rank_in_fallback_kernel<Groups, 256, 8><<<dim3(Rmax, ceil_div(M, 8), Groups), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
  }
}

template <int Groups>
void linear_wagv_rank_out_launch_impl(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  const bool k_mma_ok = (Kw % 32 == 0) && (Ka % 32 == 0) && (Kg % 32 == 0) &&
                        (Groups < 4 || (Kv % 32 == 0));
  const bool k_mma64_ok = (Kw % 64 == 0) && (Ka % 64 == 0) && (Kg % 64 == 0) &&
                          (Groups < 4 || (Kv % 64 == 0));
  if (M >= 3 && rwkv7_v3a_lowrank_mma_supported() && (C % 64 == 0) && k_mma_ok) {
    if (k_mma64_ok) {
      // BK=64 reads full 128B L2/DRAM cache lines per row of W_t[C, K].
      if (M <= 16) {
        linear_wagv_rank_out_mma_kernel<Groups, 16, 64, 64, 1, 2, 2, 4>
            <<<dim3(C / 64, 1, Groups), 64, 0, stream>>>(
                M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
                v, v_first, v0, w, a, g, v_out);
      } else {
        linear_wagv_rank_out_mma_kernel<Groups, 32, 64, 64, 2, 2, 2, 3>
            <<<dim3(C / 64, ceil_div(M, 32), Groups), 128, 0, stream>>>(
                M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
                v, v_first, v0, w, a, g, v_out);
      }
    } else if (M <= 16) {
      linear_wagv_rank_out_mma_kernel<Groups, 16, 64, 32, 1, 2, 3, 8>
          <<<dim3(C / 64, 1, Groups), 64, 0, stream>>>(
              M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
              v, v_first, v0, w, a, g, v_out);
    } else {
      linear_wagv_rank_out_mma_kernel<Groups, 32, 64, 32, 2, 2, 3, 5>
          <<<dim3(C / 64, ceil_div(M, 32), Groups), 128, 0, stream>>>(
              M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
              v, v_first, v0, w, a, g, v_out);
    }
    return;
  }
  const bool k_vec_ok = (Kw % 8 == 0) && (Ka % 8 == 0) && (Kg % 8 == 0) &&
                        (Groups < 4 || (Kv % 8 == 0));
  const std::uintptr_t align_mask =
      reinterpret_cast<std::uintptr_t>(w1) | reinterpret_cast<std::uintptr_t>(a1) |
      reinterpret_cast<std::uintptr_t>(g1) | reinterpret_cast<std::uintptr_t>(w2_t) |
      reinterpret_cast<std::uintptr_t>(a2_t) | reinterpret_cast<std::uintptr_t>(g2_t) |
      (Groups == 4 ? (reinterpret_cast<std::uintptr_t>(v1) | reinterpret_cast<std::uintptr_t>(v2_t)) : 0u);
  if (M >= 1 && M <= 8 && (C % 32 == 0) && k_vec_ok && (align_mask & 15u) == 0) {
    const dim3 grid(static_cast<unsigned>(C / 32), 1, Groups);
    if (M == 1) {
      linear_wagv_rank_out_vec_kernel<Groups, 1><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else if (M <= 2) {
      linear_wagv_rank_out_vec_kernel<Groups, 2><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else if (M <= 4) {
      linear_wagv_rank_out_vec_kernel<Groups, 4><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    } else {
      linear_wagv_rank_out_vec_kernel<Groups, 8><<<grid, 128, 0, stream>>>(
          M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
          v, v_first, v0, w, a, g, v_out);
    }
    return;
  }
  if (M <= 1) {
    linear_wagv_rank_out_fallback_kernel<Groups, 128, 1, 4, 2><<<dim3(ceil_div(C, 4), M, Groups), 128, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  } else if (M <= 4) {
    linear_wagv_rank_out_fallback_kernel<Groups, 64, 4, 4, 4><<<dim3(ceil_div(C, 4), ceil_div(M, 4), Groups), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  } else {
    linear_wagv_rank_out_fallback_kernel<Groups, 64, 8, 4, 4><<<dim3(ceil_div(C, 4), ceil_div(M, 8), Groups), 64, 0, stream>>>(
        M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
  }
}

}  // namespace

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1) {
  linear_wagv_rank_in_launch_impl<3>(
      stream, M, K, Rw, Ra, Rg, 0, xw, xa, xg, nullptr, w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr);
}

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    cudaStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1) {
  linear_wagv_rank_in_launch_impl<4>(
      stream, M, K, Rw, Ra, Rg, Rv, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
}

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g) {
  linear_wagv_rank_out_launch_impl<3>(
      stream, M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
      nullptr, nullptr, nullptr, w, a, g, nullptr);
}

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    cudaStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  linear_wagv_rank_out_launch_impl<4>(
      stream, M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t,
      v, v_first, v0, w, a, g, v_out);
}

void rwkv7_batched_linear_f16_launch(cudaStream_t stream, int batches, int M, int K, int N,
                                    const half* x, const half* weight, bool transpose, half* y) {
  const float alpha = 1.f, beta = 0.f;
  auto handle = blas_handle(stream, "batched linear stream");
  check_cublas(cublasGemmStridedBatchedEx(
      handle, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
      &alpha, weight, CUDA_R_16F, transpose ? K : N, int64_t(K) * N,
      x, CUDA_R_16F, K, int64_t(M) * K,
      &beta, y, CUDA_R_16F, N, int64_t(M) * N, batches,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "batched linear");
}
