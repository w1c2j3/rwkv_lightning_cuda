#pragma once

// Shared FP16 projection kernels and launch dispatchers for CUDA and HIP.
// Backends include their local projection header and "tensor_kernel_utils.hpp" before this file.

#include "rwkv/runtime/gpu_primitives.hpp"
#include <assert.h>
#include <cstdint>
#include <stdexcept>

namespace rwkv7_proj {

using dtype = half;
using namespace rwkv7_tensor;

template <int Threads>
#ifdef RWKV_USE_HIP
constexpr int kExactLaunchMinBlocks = 1;
#else
constexpr int kExactLaunchMinBlocks = kExactMinBlocks<Threads>;
#endif

__device__ __forceinline__ half2 load_pair(const half* p) {
  if ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0)
    return *reinterpret_cast<const half2*>(p);
  return __halves2half2(p[0], p[1]);
}

template <int Act>
__device__ __forceinline__ float apply_act(float x) {
  if constexpr (Act == 1) {
    return tanhf(x);
  } else {
    return 1.0f / (1.0f + expf(-x));
  }
}

__device__ __forceinline__ float fma_u4_h2(uint4 xv, uint4 wv, float acc) {
  const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
  const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
  const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
  const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
  acc = fmaf(x0.x, w0.x, acc);
  acc = fmaf(x0.y, w0.y, acc);
  acc = fmaf(x1.x, w1.x, acc);
  acc = fmaf(x1.y, w1.y, acc);
  acc = fmaf(x2.x, w2.x, acc);
  acc = fmaf(x2.y, w2.y, acc);
  acc = fmaf(x3.x, w3.x, acc);
  acc = fmaf(x3.y, w3.y, acc);
  return acc;
}

template <int Threads>
__global__ __launch_bounds__(Threads, 2) void linear_t_f16_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
    dtype* __restrict__ y) {
  const int n = blockIdx.x;
  const int m = blockIdx.y;
  if (m >= M || n >= N) {
    return;
  }
  float acc = 0.0f;
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  const dtype* w_row = weight_t + static_cast<int64_t>(n) * K;
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const float2 xv = __half22float2(load_pair(x_row + (k2 << 1)));
    const float2 wv = __half22float2(load_pair(w_row + (k2 << 1)));
    acc = fmaf(xv.x, wv.x, acc);
    acc = fmaf(xv.y, wv.y, acc);
  }
  if ((K & 1) && threadIdx.x == 0) {
    acc = fmaf(__half2float(*reinterpret_cast<const __half*>(x_row + K - 1)),
               __half2float(*reinterpret_cast<const __half*>(w_row + K - 1)),
               acc);
  }
  acc = block_sum_t<Threads>(acc);
  if (threadIdx.x == 0) {
    *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(acc);
  }
}

// Mode: 0 = plain linear, 1 = tanh(x), 2 = sigmoid(x), 3 = fused vres epilogue.
template <int Threads, int OutTile, int Mode, bool ScalarX>
__global__ __launch_bounds__(Threads, 2) void linear_t_ntile_f16_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_t,
    const dtype* __restrict__ v,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  const int m = blockIdx.y;
  if (m >= M) {
    return;
  }
  float acc[OutTile];
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = 0.0f;
  }
  const dtype* x_row = x + static_cast<int64_t>(m) * K;
  auto act_x = [](float val) -> float {
    if constexpr (Mode == 1 || Mode == 2) {
      return apply_act<Mode>(val);
    } else {
      return val;
    }
  };
  if constexpr (ScalarX) {
    for (int k = threadIdx.x; k < K; k += Threads) {
      const float xv = act_x(__half2float(*reinterpret_cast<const __half*>(x_row + k)));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        if (n < N) {
          acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + k)), acc[j]);
        }
      }
    }
  } else {
    const int K2 = K >> 1;
    for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
      const int k = k2 << 1;
      float2 xv = __half22float2(load_pair(x_row + k));
      xv.x = act_x(xv.x);
      xv.y = act_x(xv.y);
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        if (n < N) {
          const float2 wv = __half22float2(load_pair(weight_t + static_cast<int64_t>(n) * K + k));
          acc[j] = fmaf(xv.x, wv.x, acc[j]);
          acc[j] = fmaf(xv.y, wv.y, acc[j]);
        }
      }
    }
    if ((K & 1) && threadIdx.x == 0) {
      const float xv = act_x(__half2float(*reinterpret_cast<const __half*>(x_row + K - 1)));
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const int n = n0 + j;
        if (n < N) {
          acc[j] = fmaf(xv, __half2float(*reinterpret_cast<const __half*>(weight_t + static_cast<int64_t>(n) * K + K - 1)), acc[j]);
        }
      }
    }
  }
  __shared__ float partial[Threads / 32][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
    acc[j] = warp_sum(acc[j]);
    if (lane == 0) {
      partial[warp][j] = acc[j];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Threads / 32; ++w) {
        sum += partial[w][j];
      }
      const int n = n0 + j;
      if (n < N) {
        const int64_t idx = static_cast<int64_t>(m) * N + n;
        if constexpr (Mode == 3) {
          const float vv = __half2float(*reinterpret_cast<const __half*>(v + idx));
          const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + idx));
          const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
          *reinterpret_cast<__half*>(y + idx) = __float2half_rn(vv + (vf - vv) * gate);
        } else {
          *reinterpret_cast<__half*>(y + idx) = __float2half_rn(sum);
        }
      }
    }
  }
}

template <int Threads, int RowTile, int OutTile>
__global__ __launch_bounds__(Threads, 1) void linear_orig_rows_f16_kernel(
    int M,
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  const int m0 = blockIdx.y * RowTile;
  float acc[RowTile][OutTile];
#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      acc[r][j] = 0.0f;
    }
  }
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    float2 wv[OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      wv[j] = (n < N)
          ? __half22float2(load_pair(weight_orig + static_cast<int64_t>(n) * K + k))
          : make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      const int m = m0 + r;
      if (m < M) {
        const float2 xv = __half22float2(load_pair(x + static_cast<int64_t>(m) * K + k));
#pragma unroll
        for (int j = 0; j < OutTile; ++j) {
          acc[r][j] = fmaf(xv.x, wv[j].x, acc[r][j]);
          acc[r][j] = fmaf(xv.y, wv[j].y, acc[r][j]);
        }
      }
    }
  }
  if ((K & 1) && threadIdx.x == 0) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < N) {
        const float wv = __half2float(*reinterpret_cast<const __half*>(weight_orig + static_cast<int64_t>(n) * K + K - 1));
#pragma unroll
        for (int r = 0; r < RowTile; ++r) {
          const int m = m0 + r;
          if (m < M) {
            const float xv = __half2float(*reinterpret_cast<const __half*>(x + static_cast<int64_t>(m) * K + K - 1));
            acc[r][j] = fmaf(xv, wv, acc[r][j]);
          }
        }
      }
    }
  }
  __shared__ float partial[Threads / 32][RowTile][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int r = 0; r < RowTile; ++r) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const float v = warp_sum(acc[r][j]);
      if (lane == 0) {
        partial[warp][r][j] = v;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < RowTile; ++r) {
      const int m = m0 + r;
      if (m < M) {
#pragma unroll
        for (int j = 0; j < OutTile; ++j) {
          const int n = n0 + j;
          if (n < N) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < Threads / 32; ++w) {
              sum += partial[w][r][j];
            }
            *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * N + n) = __float2half_rn(sum);
          }
        }
      }
    }
  }
}

template <int Threads, int RowTile, int OutTile, bool Use4>
__global__ __launch_bounds__(Threads, kExactLaunchMinBlocks<Threads>) void linear_orig_exact_f16_kernel(
    int K,
    int N,
    const dtype* __restrict__ x,
    const dtype* __restrict__ weight_orig,
    dtype* __restrict__ y) {
  const int n0 = blockIdx.x * OutTile;
  float acc[RowTile][OutTile];
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      acc[rt][j] = 0.0f;
    }
  }
  const bool aligned16 =
      ((K & 7) == 0) &&
      (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(weight_orig)) & 15u) == 0);
  if (aligned16) {
    // Coalesced 16B streaming loads eliminate sector waste of strided half2 loads.
    for (int k = threadIdx.x << 3; k < K; k += Threads << 3) {
      uint4 xv[RowTile];
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        xv[rt] = rwkv_gpu::ldg_ro(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(rt) * K + k));
      }
      uint4 wv[OutTile];
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        wv[j] = rwkv_gpu::ld_streaming(reinterpret_cast<const uint4*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) {
          acc[rt][j] = fma_u4_h2(xv[rt], wv[j], acc[rt][j]);
        }
      }
    }
  } else if constexpr (Use4) {
    // Coalesced 8B loads when K is a multiple of 4 but not 8.
    for (int k = threadIdx.x << 2; k < K; k += Threads << 2) {
      float2 x0[RowTile], x1[RowTile];
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        const uint2 xv = rwkv_gpu::ldg_ro(reinterpret_cast<const uint2*>(x + static_cast<int64_t>(rt) * K + k));
        x0[rt] = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        x1[rt] = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const uint2 wv = rwkv_gpu::ld_streaming(reinterpret_cast<const uint2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) {
          acc[rt][j] = fmaf(x0[rt].x, w0.x, acc[rt][j]);
          acc[rt][j] = fmaf(x0[rt].y, w0.y, acc[rt][j]);
          acc[rt][j] = fmaf(x1[rt].x, w1.x, acc[rt][j]);
          acc[rt][j] = fmaf(x1[rt].y, w1.y, acc[rt][j]);
        }
      }
    }
  } else {
    for (int k2 = threadIdx.x; k2 < (K >> 1); k2 += Threads) {
      const int k = k2 << 1;
      float2 xv[RowTile];
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        xv[rt] = __half22float2(*reinterpret_cast<const __half2*>(x + static_cast<int64_t>(rt) * K + k));
      }
#pragma unroll
      for (int j = 0; j < OutTile; ++j) {
        const float2 wv = __half22float2(*reinterpret_cast<const __half2*>(weight_orig + static_cast<int64_t>(n0 + j) * K + k));
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) {
          acc[rt][j] = fmaf(xv[rt].x, wv.x, acc[rt][j]);
          acc[rt][j] = fmaf(xv[rt].y, wv.y, acc[rt][j]);
        }
      }
    }
  }
  __shared__ float partial[Threads / 32][RowTile][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < OutTile; ++j) {
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const float v = warp_sum(acc[rt][j]);
      if (lane == 0) {
        partial[warp][rt][j] = v;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sums[RowTile][OutTile];
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
#pragma unroll
      for (int rt = 0; rt < RowTile; ++rt) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) {
          sum += partial[w][rt][j];
        }
        sums[rt][j] = sum;
      }
    }
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      dtype* y_row = y + static_cast<int64_t>(rt) * N + n0;
      if constexpr (OutTile == 2) {
        *reinterpret_cast<__half2*>(y_row) = __floats2half2_rn(sums[rt][0], sums[rt][1]);
      } else {
#pragma unroll
        for (int j = 0; j < OutTile; ++j) {
          y_row[j] = __float2half_rn(sums[rt][j]);
        }
      }
    }
  }
}

// Unified low-rank input projection core for Groups=3 (WAG) and Groups=4 (WAGV),
// covering both single-row (RowTile=1) and multi-row register-tiled paths.
template <int Groups, int Threads, int RowTile>
__device__ __forceinline__ void linear_wagv_rank_in_core(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    int Rmax,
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
  const int r = blockIdx.x;
  const int m0 = static_cast<int>(blockIdx.y) * RowTile;
  const int group = blockIdx.z;
  int R = Rw;
  const dtype* x = xw;
  const dtype* wt = w1_t;
  dtype* y = w1;
  if (group == 1) {
    R = Ra;
    x = xa;
    wt = a1_t;
    y = a1;
  } else if (group == 2) {
    R = Rg;
    x = xg;
    wt = g1_t;
    y = g1;
  } else if constexpr (Groups == 4) {
    if (group == 3) {
      R = Rv;
      x = xv;
      wt = v1_t;
      y = v1;
    }
  }
  if (m0 >= M || r >= R || r >= Rmax) {
    return;
  }
  float acc[RowTile];
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt) acc[rt] = 0.0f;
  const dtype* w_row = wt + static_cast<int64_t>(r) * K;
  const int K2 = K >> 1;
  for (int k2 = threadIdx.x; k2 < K2; k2 += Threads) {
    const int k = k2 << 1;
    const float2 wv = __half22float2(load_pair(w_row + k));
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const int m = m0 + rt;
      if (m < M) {
        const float2 xv2 = __half22float2(load_pair(x + static_cast<int64_t>(m) * K + k));
        acc[rt] = fmaf(xv2.x, wv.x, acc[rt]);
        acc[rt] = fmaf(xv2.y, wv.y, acc[rt]);
      }
    }
  }
  if ((K & 1) && threadIdx.x == 0) {
    const float wv = __half2float(*reinterpret_cast<const __half*>(w_row + K - 1));
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const int m = m0 + rt;
      if (m < M) {
        acc[rt] = fmaf(__half2float(*reinterpret_cast<const __half*>(x + static_cast<int64_t>(m) * K + K - 1)),
                       wv, acc[rt]);
      }
    }
  }
  if constexpr (RowTile == 1) {
    const float sum = block_sum_t<Threads>(acc[0]);
    if (threadIdx.x == 0) {
      *reinterpret_cast<__half*>(y + static_cast<int64_t>(m0) * R + r) = __float2half_rn(sum);
    }
  } else {
    __shared__ float partial[Threads / 32][RowTile];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const float s = warp_sum(acc[rt]);
      if (lane == 0) partial[warp][rt] = s;
    }
    __syncthreads();
    if (warp == 0 && lane < RowTile) {
      const int m = m0 + lane;
      if (m < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) sum += partial[w][lane];
        *reinterpret_cast<__half*>(y + static_cast<int64_t>(m) * R + r) = __float2half_rn(sum);
      }
    }
  }
}

template <int Groups, int Threads, int RowTile>
__global__ __launch_bounds__(Threads, 2) void linear_wagv_rank_in_fallback_kernel(
    int M,
    int K,
    int Rw,
    int Ra,
    int Rg,
    int Rv,
    int Rmax,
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
  linear_wagv_rank_in_core<Groups, Threads, RowTile>(
      M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
}

// Unified fallback low-rank output projection for Groups=3 (WAG) and Groups=4 (WAGV),
// covering both single-row (RowTile=1) and multi-row register-tiled paths.
template <int Groups, int Threads, int RowTile, int OutTile, int MinBlocks>
__global__ __launch_bounds__(Threads, MinBlocks) void linear_wagv_rank_out_fallback_kernel(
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
    const dtype* __restrict__ v,
    const dtype* __restrict__ v_first,
    const dtype* __restrict__ v0,
    dtype* __restrict__ w,
    dtype* __restrict__ a,
    dtype* __restrict__ g,
    dtype* __restrict__ v_out) {
  const int n0 = blockIdx.x * OutTile;
  const int m0 = static_cast<int>(blockIdx.y) * RowTile;
  const int group = blockIdx.z;
  int K = Kw;
  const dtype* x = w1;
  const dtype* wt = w2_t;
  dtype* y = w;
  if (group == 1) {
    K = Ka;
    x = a1;
    wt = a2_t;
    y = a;
  } else if (group == 2) {
    K = Kg;
    x = g1;
    wt = g2_t;
    y = g;
  } else if constexpr (Groups == 4) {
    if (group == 3) {
      K = Kv;
      x = v1;
      wt = v2_t;
      y = v_out;
    }
  }
  if (m0 >= M) return;
  float acc[RowTile][OutTile];
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt)
#pragma unroll
    for (int j = 0; j < OutTile; ++j) acc[rt][j] = 0.0f;
  for (int k = threadIdx.x; k < K; k += Threads) {
    float xv[RowTile];
#pragma unroll
    for (int rt = 0; rt < RowTile; ++rt) {
      const int m = m0 + rt;
      float val = 0.0f;
      if (m < M) {
        val = __half2float(*reinterpret_cast<const __half*>(x + static_cast<int64_t>(m) * K + k));
        if (group == 0) val = tanhf(val);
        else if (group == 2) val = 1.0f / (1.0f + expf(-val));
      }
      xv[rt] = val;
    }
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const int n = n0 + j;
      if (n < C) {
        const float wv = __half2float(*reinterpret_cast<const __half*>(wt + static_cast<int64_t>(n) * K + k));
#pragma unroll
        for (int rt = 0; rt < RowTile; ++rt) acc[rt][j] = fmaf(xv[rt], wv, acc[rt][j]);
      }
    }
  }
  __shared__ float partial[Threads / 32][RowTile][OutTile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int rt = 0; rt < RowTile; ++rt) {
#pragma unroll
    for (int j = 0; j < OutTile; ++j) {
      const float s = warp_sum(acc[rt][j]);
      if (lane == 0) partial[warp][rt][j] = s;
    }
  }
  __syncthreads();
  const int total_out = RowTile * OutTile;
  for (int idx = threadIdx.x; idx < total_out; idx += Threads) {
    const int rt = idx / OutTile;
    const int j = idx - rt * OutTile;
    const int m = m0 + rt;
    const int n = n0 + j;
    if (m < M && n < C) {
      float sum = 0.0f;
#pragma unroll
      for (int u = 0; u < Threads / 32; ++u) sum += partial[u][rt][j];
      const int64_t out_idx = static_cast<int64_t>(m) * C + n;
      if constexpr (Groups == 4) {
        if (group == 3) {
          const float vv = __half2float(*reinterpret_cast<const __half*>(v + out_idx));
          const float vf = __half2float(*reinterpret_cast<const __half*>(v_first + out_idx));
          const float gate = 1.0f / (1.0f + expf(-(__half2float(*reinterpret_cast<const __half*>(v0 + n)) + sum)));
          *reinterpret_cast<__half*>(y + out_idx) = __float2half_rn(vv + (vf - vv) * gate);
          continue;
        }
      }
      *reinterpret_cast<__half*>(y + out_idx) = __float2half_rn(sum);
    }
  }
}

template <int RowTile, int OutTile>
inline void linear_orig_rows_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  linear_orig_rows_f16_kernel<128, RowTile, OutTile><<<dim3(ceil_div(N, OutTile), ceil_div(M, RowTile), 1), 128, 0, stream>>>(
      M, K, N, x, weight_orig, y);
}

template <int Threads, int RowTile, int OutTile>
inline void linear_orig_rows_cfg_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  linear_orig_rows_f16_kernel<Threads, RowTile, OutTile><<<dim3(ceil_div(N, OutTile), ceil_div(M, RowTile), 1), Threads, 0, stream>>>(
      M, K, N, x, weight_orig, y);
}

template <int Threads, int RowTile, int OutTile, bool Use4>
inline void linear_orig_exact_launch_impl(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  assert(M == RowTile);
  if (N <= 0 || K <= 0 || (N % OutTile) || (K % (Use4 ? 4 : 2)))
    throw std::invalid_argument("exact linear dimensions do not match the selected tile");
  // A sliced output may only be half-aligned; the tiled kernel stores scalars.
  if (OutTile == 2 && (reinterpret_cast<std::uintptr_t>(y) & 3u)) {
    return linear_orig_rows_cfg_launch_impl<Threads, RowTile, OutTile>(stream, M, K, N, x, weight_orig, y);
  }
  linear_orig_exact_f16_kernel<Threads, RowTile, OutTile, Use4><<<N / OutTile, Threads, 0, stream>>>(
      K, N, x, weight_orig, y);
}

}  // namespace rwkv7_proj

void rwkv7_v3a_linear_t_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, half* y) {
  using namespace rwkv7_proj;
  if (K <= 512 && N >= 1024 && M <= 4) {
    if (M == 1) {
      linear_t_ntile_f16_kernel<128, 2, 0, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    } else {
      linear_t_ntile_f16_kernel<128, 4, 0, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    }
  } else if (K >= 1024) {
    linear_t_f16_kernel<256><<<dim3(N, M, 1), 256, 0, stream>>>(M, K, N, x, weight_t, y);
  } else {
    linear_t_f16_kernel<128><<<dim3(N, M, 1), 128, 0, stream>>>(M, K, N, x, weight_t, y);
  }
}

void rwkv7_v3a_linear_t_act_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t, int act, half* y) {
  using namespace rwkv7_proj;
  if (act == 1) {
    if (M == 1) {
      linear_t_ntile_f16_kernel<128, 2, 1, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    } else {
      linear_t_ntile_f16_kernel<128, 4, 1, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    }
  } else {
    if (M == 1) {
      linear_t_ntile_f16_kernel<128, 2, 2, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    } else {
      linear_t_ntile_f16_kernel<128, 4, 2, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
          M, K, N, x, weight_t, nullptr, nullptr, nullptr, y);
    }
  }
}

void rwkv7_v3a_linear_t_vres_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_t,
    const half* v, const half* v_first, const half* v0, half* y) {
  using namespace rwkv7_proj;
  if (M == 1) {
    linear_t_ntile_f16_kernel<128, 2, 3, true><<<dim3(ceil_div(N, 2), M, 1), 128, 0, stream>>>(
        M, K, N, x, weight_t, v, v_first, v0, y);
  } else {
    linear_t_ntile_f16_kernel<128, 4, 3, false><<<dim3(ceil_div(N, 4), M, 1), 128, 0, stream>>>(
        M, K, N, x, weight_t, v, v_first, v0, y);
  }
}

void rwkv7_v3a_linear_orig_rows_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int row_tile, int out_tile, half* y) {
  using namespace rwkv7_proj;
  if (row_tile == 1 && out_tile == 2) return linear_orig_rows_launch_impl<1, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 1 && out_tile == 4) return linear_orig_rows_launch_impl<1, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 1 && out_tile == 8) return linear_orig_rows_launch_impl<1, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 1 && out_tile == 16) return linear_orig_rows_launch_impl<1, 16>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 2 && out_tile == 2) return linear_orig_rows_launch_impl<2, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 2 && out_tile == 4) return linear_orig_rows_launch_impl<2, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 2 && out_tile == 8) return linear_orig_rows_launch_impl<2, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 3 && out_tile == 2) return linear_orig_rows_launch_impl<3, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 3 && out_tile == 4) return linear_orig_rows_launch_impl<3, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 3 && out_tile == 8) return linear_orig_rows_launch_impl<3, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 4 && out_tile == 2) return linear_orig_rows_launch_impl<4, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 4 && out_tile == 4) return linear_orig_rows_launch_impl<4, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 4 && out_tile == 8) return linear_orig_rows_launch_impl<4, 8>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 8 && out_tile == 2) return linear_orig_rows_launch_impl<8, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 8 && out_tile == 4) return linear_orig_rows_launch_impl<8, 4>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 16 && out_tile == 1) return linear_orig_rows_launch_impl<16, 1>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 16 && out_tile == 2) return linear_orig_rows_launch_impl<16, 2>(stream, M, K, N, x, weight_orig, y);
  if (row_tile == 16 && out_tile == 4) return linear_orig_rows_launch_impl<16, 4>(stream, M, K, N, x, weight_orig, y);
  throw std::invalid_argument("unsupported linear_orig_rows_f16 row_tile/out_tile");
}

void rwkv7_v3a_linear_orig_rows_cfg_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int threads, int row_tile, int out_tile, half* y) {
  using namespace rwkv7_proj;
  if (threads == 64 && row_tile == 1 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 1, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 1 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<64, 1, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 128 && row_tile == 1 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<128, 1, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 256 && row_tile == 1 && out_tile == 1) return linear_orig_rows_cfg_launch_impl<256, 1, 1>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 4 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 4, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 4 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 4, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 96 && row_tile == 4 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<96, 4, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 4 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<32, 4, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 4 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<64, 4, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 8 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 8, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 8 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 8, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 2 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 2, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 2 && out_tile == 2) return linear_orig_rows_cfg_launch_impl<64, 2, 2>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 2 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 2, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 3 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<32, 3, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 3 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<64, 3, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 96 && row_tile == 3 && out_tile == 4) return linear_orig_rows_cfg_launch_impl<96, 3, 4>(stream, M, K, N, x, weight_orig, y);
  if (threads == 32 && row_tile == 3 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<32, 3, 8>(stream, M, K, N, x, weight_orig, y);
  if (threads == 64 && row_tile == 3 && out_tile == 8) return linear_orig_rows_cfg_launch_impl<64, 3, 8>(stream, M, K, N, x, weight_orig, y);
  throw std::invalid_argument("unsupported linear_orig_rows_cfg_f16 threads/row_tile/out_tile");
}

void rwkv7_v3a_linear_orig_rows_exact_f16_launch(
    cudaStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    int threads, int out_tile, bool use4, half* y) {
  using namespace rwkv7_proj;
  if (M == 1) {
    if (!use4 && threads == 128 && out_tile == 2) return linear_orig_exact_launch_impl<128, 1, 2, false>(stream, M, K, N, x, weight_orig, y);
    if (use4 && threads == 128 && out_tile == 2) return linear_orig_exact_launch_impl<128, 1, 2, true>(stream, M, K, N, x, weight_orig, y);
  }
  if (M == 2) {
    if (use4 && threads == 64 && out_tile == 2) return linear_orig_exact_launch_impl<64, 2, 2, true>(stream, M, K, N, x, weight_orig, y);
    if (use4 && threads == 256 && out_tile == 1) return linear_orig_exact_launch_impl<256, 2, 1, true>(stream, M, K, N, x, weight_orig, y);
    if (!use4 && threads == 128 && out_tile == 2) return linear_orig_exact_launch_impl<128, 2, 2, false>(stream, M, K, N, x, weight_orig, y);
  }
  throw std::invalid_argument("unsupported linear_orig_rows_exact_f16 rows/threads/out_tile/use4");
}
