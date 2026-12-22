#include "adapter_producer.hip.hpp"
#include "sparse_ffn.hip.hpp"
#include "mixing_kernel_utils.hpp"
#include "rwkv/kernels/sparse_ffn_fp16_impl.cuh"
#include <stdexcept>

namespace {

using namespace rwkv7_mixing;
using rwkv7_sparse_ffn::FFN_SPMV_THREADS;
using rwkv7_sparse_ffn::FFN_TILE;
using rwkv7_sparse_ffn::cmix_sparse_spmv_rows_kernel;
using rwkv7_sparse_ffn::validate_sparse_cmix_dims;
using rwkv7_sparse_ffn::zero_vec4_kernel;

template <int THREADS, bool MultiRow>
__global__ void cmix_sparse_up_kernel(
    int T,
    int C,
    int F,
    const dtype* __restrict__ x,
    dtype* __restrict__ shift_state,
    const dtype* __restrict__ x_k,
    const dtype* __restrict__ key_fc,
    dtype* __restrict__ act) {
  const int f = blockIdx.x;
  const int row = MultiRow ? static_cast<int>(blockIdx.y) : 0;
  const int b = MultiRow ? (row / T) : 0;
  const int t = MultiRow ? (row - b * T) : 0;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float acc = 0.0f;

  const auto x2 = reinterpret_cast<const __half2*>(MultiRow ? (x + static_cast<int64_t>(row) * C) : x);
  const auto p2 = (!MultiRow || t == 0)
      ? reinterpret_cast<const __half2*>(MultiRow ? (shift_state + static_cast<int64_t>(b) * C) : shift_state)
      : reinterpret_cast<const __half2*>(x + static_cast<int64_t>(row - 1) * C);
  const auto k2 = reinterpret_cast<const __half2*>(x_k);
  const auto w2 = reinterpret_cast<const __half2*>(key_fc + static_cast<int64_t>(f) * C);
  const int n = C / 2;
  for (int j = tid; j < n; j += THREADS) {
    const float2 xv = __half22float2(x2[j]);
    const float2 pv = __half22float2(p2[j]);
    const float2 kv = __half22float2(k2[j]);
    const float2 wv = __half22float2(w2[j]);
    acc = fmaf(xv.x + (pv.x - xv.x) * kv.x, wv.x, acc);
    acc = fmaf(xv.y + (pv.y - xv.y) * kv.y, wv.y, acc);
  }

  acc = warp_sum(acc);
  __shared__ float warp_sums[THREADS / 32];
  if (lane == 0) {
    warp_sums[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    float total = lane < (THREADS / 32) ? warp_sums[lane] : 0.0f;
    total = warp_sum(total);
    if (lane == 0) {
      const float relu = fmaxf(total, 0.0f);
      store_h1(act + (MultiRow ? static_cast<int64_t>(row) * F : 0) + f, relu * relu);
    }
  }
}

__global__ void cmix_sparse_copy_zero_one_kernel(
    const dtype* __restrict__ x,
    dtype* __restrict__ shift_state,
    dtype* __restrict__ out,
    int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = C / 8;
  if (i < n4) {
    reinterpret_cast<int4*>(shift_state)[i] = reinterpret_cast<const int4*>(x)[i];
    reinterpret_cast<int4*>(out)[i] = make_int4(0, 0, 0, 0);
  }
}

__global__ void cmix_sparse_copy_zero_rows_kernel(
    int B,
    int T,
    int C,
    const dtype* __restrict__ x,
    dtype* __restrict__ shift_state,
    dtype* __restrict__ out,
    int64_t out_vec4) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < out_vec4) {
    reinterpret_cast<int4*>(out)[i] = make_int4(0, 0, 0, 0);
  }
  const int64_t state_vec4 = static_cast<int64_t>(B) * (C / 8);
  if (i < state_vec4) {
    const int b = static_cast<int>(i / (C / 8));
    const int c4 = static_cast<int>(i - static_cast<int64_t>(b) * (C / 8));
    reinterpret_cast<int4*>(shift_state)[i] =
        reinterpret_cast<const int4*>(x + (static_cast<int64_t>(b) * T + (T - 1)) * C)[c4];
  }
}

// A gfx90a wave owns 128 adjacent output channels. All lanes traverse the
// same positive activations, reading contiguous pairs from each weight row.
constexpr int kWaveFfnTile = 256;
constexpr int kWaveFfnThreads = 256;

// Assign one side block to the adapter reduction for each sparse FFN tile.
template <bool WithAdapter = false, bool Ordered = false, bool MultiRow = false>
__global__ void cmix_sparse_adapter_kernel(int channels, const half* __restrict__ preact,
                                           const half* __restrict__ weight, half* __restrict__ out,
                                           rwkv7_server::modeling::ProjectionAdapter cell = {}) {
  if constexpr (WithAdapter) {
    if (blockIdx.y == channels / (2 * kWaveFfnThreads)) {
      const int slot = cell.row_slot ? cell.row_slot[0] : 0;
      if (slot < 0) return;
      auto w = cell.table[slot];
      if (!w.d || !w.scale) return;
      int lane = threadIdx.x % 64, wave = threadIdx.x / 64, base = blockIdx.x * 256 + wave * 64;
      float x = fmaxf(0.f, __half2float(preact[base + lane]));
      unsigned long long active = __ballot(x > 0);
      float sum = 0;
      while (active) {
        int src = __builtin_ctzll(active), k = base + src;
        float v = __shfl(x, src, 64);
        if (lane < w.rank) {
          float a = w.at  ? __half2float(w.at[size_t(k) * w.rank + lane])
                    : w.a ? __half2float(w.a[size_t(lane) * 16384 + k])
                          : float(k % w.rank == lane);
          sum = fmaf(v * v, a, sum);
        }
        active &= active - 1;
      }
      __shared__ float partial[4][64];
      partial[wave][lane] = sum;
      __syncthreads();
      if (!wave)
        cell.latent[blockIdx.x * 64 + lane] =
            (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
      return;
    }
  }
  // Use 16-byte weight loads when parallelizing over multiple rows.
  // Keep the original channel pair per lane for single-row decode.
  static_assert(!MultiRow || (Ordered && !WithAdapter));
  constexpr int pairs = MultiRow ? 4 : 1;
  struct alignas(4 * pairs) Pack { half2 v[pairs]; };
  if constexpr (MultiRow) {
    preact += blockIdx.z * 16384;
    out += blockIdx.z * 64 * 4096;
  }
  const int lane = threadIdx.x % 64;
  const int channel = 2 * pairs * (blockIdx.y * blockDim.x + threadIdx.x);
  const int first = blockIdx.x * kWaveFfnTile;
  Pack sum{};
#pragma unroll
  for (int offset = 0; offset < kWaveFfnTile; offset += 64) {
    const float value = fmaxf(0.0f, __half2float(preact[first + offset + lane]));
    const int bits = __half_as_ushort(__float2half_rn(value * value));
    unsigned long long active = __ballot(bits != 0);
    while (active) {
      const int source = __builtin_ctzll(active);
      const half activation = __ushort_as_half(__shfl(bits, source, 64));
      const int row = first + offset + source;
      const half* w = weight + static_cast<std::size_t>(row) * channels + channel;
      Pack values;
      if constexpr (MultiRow)
        values = *reinterpret_cast<const Pack*>(w);
      else
        values.v[0] = load_h2(w);
#pragma unroll
      for (int i = 0; i < pairs; ++i)
        sum.v[i] = __hfma2(__half2half2(activation), values.v[i], sum.v[i]);
      active &= active - 1;
    }
  }
  if constexpr (MultiRow)
    *reinterpret_cast<Pack*>(out + size_t(blockIdx.x) * channels + channel) = sum;
  else if constexpr (Ordered)
    *reinterpret_cast<__half2*>(out + size_t(blockIdx.x) * channels + channel) = sum.v[0];
  else
    unsafeAtomicAdd(reinterpret_cast<__half2*>(out + channel), sum.v[0]);
}

// Fold tile partials in ascending order, retaining the FP16 addition used by the sparse kernel.
__global__ void ordered_sparse_sum(const half* partial, half* out) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  __half2 sum = __float2half2_rn(0);
  for (int k = 0; k < 64; ++k)
    sum = __hadd2(sum, reinterpret_cast<const __half2*>(partial)[size_t(k) * 2048 + c]);
  reinterpret_cast<__half2*>(out)[c] = sum;
}

__global__ void ordered_sparse_correct(const half* partial, half* out,
                                       rwkv7_server::modeling::ProjectionAdapter cell) {
  int tile = blockIdx.x * 4 + threadIdx.x / 64, c = tile * 16 + threadIdx.x % 16;
  int slot = cell.row_slot ? cell.row_slot[0] : 0;
  float dot = 0.f, scale = 0.f;
  if (slot >= 0) {
    const auto w = cell.table[slot];
    if (w.d && w.scale) {
      __shared__ float latent[64];
      if (threadIdx.x < 64) {
        float x = 0;
        for (int k = 0; k < 64; ++k)
          x += cell.latent[k * 64 + threadIdx.x];
        latent[threadIdx.x] = x;
      }
      __syncthreads();
      dot = rwkv7_server::modeling::compact_delta(w, latent, tile);
      scale = w.scale;
    }
  }
  if (threadIdx.x % 64 >= 16) return;
  half sum = __float2half(0);
  for (int k = 0; k < 64; ++k)
    sum = __hadd(sum, partial[size_t(k) * 4096 + c]);
  out[c] = __float2half_rn(fmaf(scale, dot, __half2float(sum)));
}

// 64 partial tiles per row. Each wave reduces
// eight pairs of channels with a fixed FP32 reduction tree.
__global__ void sum_sparse_tiles(const half* partial, half* out) {
  const int lane = threadIdx.x % 64;
  const int pair = (blockIdx.x * blockDim.x + threadIdx.x) / 64 * 8 + lane % 8;
  const auto* tiles = reinterpret_cast<const half2*>(partial) + blockIdx.y * 64 * 2048 + pair;
  float2 sum = {0, 0};
#pragma unroll
  for (int tile = 0; tile < 64; tile += 8) {
    const float2 v = __half22float2(tiles[(tile + lane / 8) * 2048]);
    sum.x += v.x;
    sum.y += v.y;
  }
#pragma unroll
  for (int delta = 32; delta >= 8; delta >>= 1) {
    sum.x += __shfl_down(sum.x, delta, 64);
    sum.y += __shfl_down(sum.y, delta, 64);
  }
  if (lane < 8)
    reinterpret_cast<half2*>(out)[blockIdx.y * 2048 + pair] = __floats2half2_rn(sum.x, sum.y);
}

}  // namespace

void rwkv7_cmix_sparse_one_launch(
    hipStream_t stream,
    int C,
    int F,
    const half* x,
    half* shift_state,
    const half* x_k,
    const half* key_fc,
    const half* value_fc,
    half* act_scratch,
    half* out) {
  validate_sparse_cmix_dims(1, 1, C, F);
  cmix_sparse_up_kernel<64, false><<<F, 64, 0, stream>>>(
      1, C, F, x, shift_state, x_k, key_fc, act_scratch);
  cmix_sparse_copy_zero_one_kernel<<<(C / 8 + 127) / 128, 128, 0, stream>>>(
      x, shift_state, out, C);
  cmix_sparse_spmv_rows_kernel<false><<<dim3(F / FFN_TILE, C / (2 * FFN_SPMV_THREADS), 1), FFN_SPMV_THREADS, 0, stream>>>(
      C, F, act_scratch, value_fc, out);
}

void rwkv7_cmix_sparse_rows_launch(
    hipStream_t stream,
    int B,
    int T,
    int C,
    int F,
    const half* x,
    half* shift_state,
    const half* x_k,
    const half* key_fc,
    const half* value_fc,
    half* act_scratch,
    half* out) {
  validate_sparse_cmix_dims(B, T, C, F);
  const int rows = B * T;
  cmix_sparse_up_kernel<64, true><<<dim3(F, rows, 1), 64, 0, stream>>>(
      T, C, F, x, shift_state, x_k, key_fc, act_scratch);
  const int64_t out_vec4 = static_cast<int64_t>(rows) * (C / 8);
  cmix_sparse_copy_zero_rows_kernel<<<static_cast<int>(ceil_div(out_vec4, 128)), 128, 0, stream>>>(
      B, T, C, x, shift_state, out, out_vec4);
  cmix_sparse_spmv_rows_kernel<false><<<dim3(F / FFN_TILE, C / (2 * FFN_SPMV_THREADS), rows), FFN_SPMV_THREADS, 0, stream>>>(
      C, F, act_scratch, value_fc, out);
}

void rwkv7_cmix_sparse_multi_launch(hipStream_t stream, int rows, int C, int F,
                                    const half* preact, const half* weight, half* out, half* partials) {
  if (!partials) {
    auto launch = rows >= 8 ? rwkv7_cmix_sparse_down_relu_rows_t512_launch
                            : rwkv7_cmix_sparse_down_relu_rows_launch;
    launch(stream, rows, 1, C, F, preact, weight, out);
    return;
  }
  if (C != 4096 || F != 16384 || rows <= 0 || rows > 65535)
    throw std::invalid_argument("invalid wave64 sparse FFN shape");
  cmix_sparse_adapter_kernel<false, true, true>
      <<<dim3(64, 4, rows), 128, 0, stream>>>(C, preact, weight, partials);
  sum_sparse_tiles<<<dim3(64, rows), 256, 0, stream>>>(partials, out);
}

void rwkv7_cmix_sparse_down_relu_one_launch(
    hipStream_t stream,
    int C,
    int F,
    const half* preact,
    const half* value_fc,
    half* out, bool gfx90a, const rwkv7_server::modeling::ProjectionAdapter* producer, half* partials) {
  validate_sparse_cmix_dims(1, 1, C, F);
  if (partials) {
    if (producer)
      cmix_sparse_adapter_kernel<true, true>
          <<<dim3(64, 9), 256, 0, stream>>>(C, preact, value_fc, partials, *producer);
    else
      cmix_sparse_adapter_kernel<false, true>
          <<<dim3(64, 8), 256, 0, stream>>>(C, preact, value_fc, partials);
    if (producer)
      ordered_sparse_correct<<<64, 256, 0, stream>>>(partials, out, *producer);
    else
      ordered_sparse_sum<<<32, 64, 0, stream>>>(partials, out);
    return;
  }
  zero_vec4_kernel<<<(C / 8 + 127) / 128, 128, 0, stream>>>(out, C / 8);
  if (producer && gfx90a && C == 4096 && F == 16384) {
    cmix_sparse_adapter_kernel<true>
        <<<dim3(F / 256, C / (2 * kWaveFfnThreads) + 1), kWaveFfnThreads, 0, stream>>>(
            C, preact, value_fc, out, *producer);
    return;
  }
  if (gfx90a && C == 4096 && F == 16384) {
    cmix_sparse_adapter_kernel<false, false, false>
        <<<dim3(F / kWaveFfnTile, C / (2 * kWaveFfnThreads)), kWaveFfnThreads, 0, stream>>>(
            C, preact, value_fc, out);
    return;
  }
  cmix_sparse_spmv_rows_kernel<true><<<dim3(F / FFN_TILE, C / (2 * FFN_SPMV_THREADS), 1), FFN_SPMV_THREADS, 0, stream>>>(
      C, F, preact, value_fc, out);
}
