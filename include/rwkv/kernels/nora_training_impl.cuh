#pragma once

// Shared CUDA/HIP NoRA BF16 training kernels & orchestration.
// Included by src/nora/training_kernels.cu and hip/bf16/nora/training_kernels.hip
// after defining the backend-local `Blas`, `blas(stream)`, and `product(...)`
// inside `namespace rwkv_bf16_nora { namespace { ... } }`.

#include "rwkv/bf16_training/bf16_vec.hpp"
#include "rwkv/runtime/gpu_primitives.hpp"

namespace rwkv_bf16_nora {
namespace {

using rwkv_bf16_training::Bf16x8;
using rwkv_bf16_training::ld8;
using rwkv_bf16_training::st8;
using rwkv_gpu::is_aligned16;

struct alignas(8) Bf16x4Nora {
  bf16 v[4];
};

__device__ __forceinline__ void st4_nora(bf16 *p, Bf16x4Nora val) {
  union {
    uint2 u;
    Bf16x4Nora b;
  } r;
  r.b = val;
  *reinterpret_cast<uint2 *>(p) = r.u;
}

void validate(int rows, const rwkv_bf16_miss::Linear &w) {
  if (!w.a || !w.d || rows < 1 || rows > 65535 || w.in < 1 || w.out < 1 ||
      w.rank < 1 || w.rank > 1024 || !std::isfinite(w.scale))
    throw std::invalid_argument("invalid NoRA shape/weights");
}

void checked() {
  rwkv_bf16_training::gpu_check(cudaGetLastError(), "NoRA kernel");
}

__global__ __launch_bounds__(256) void split_latent_vec4(
    size_t n4, int rank4, const float4 *__restrict__ x4,
    bf16 *__restrict__ y) {
  const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i4 >= n4)
    return;
  const size_t row = i4 / rank4;
  const size_t j4 = i4 % rank4;
  const float4 xv = x4[i4];
  Bf16x4Nora hi, lo;
  hi.v[0] = to_bf16(xv.x);
  hi.v[1] = to_bf16(xv.y);
  hi.v[2] = to_bf16(xv.z);
  hi.v[3] = to_bf16(xv.w);
  lo.v[0] = to_bf16(xv.x - to_float(hi.v[0]));
  lo.v[1] = to_bf16(xv.y - to_float(hi.v[1]));
  lo.v[2] = to_bf16(xv.z - to_float(hi.v[2]));
  lo.v[3] = to_bf16(xv.w - to_float(hi.v[3]));
  const size_t base = (row * 2 * size_t(rank4) + j4) << 2;
  st4_nora(y + base, hi);
  st4_nora(y + base + (size_t(rank4) << 2), lo);
}

__global__ void split_latent(size_t n, int rank, const float *x, bf16 *y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const size_t row = i / rank, j = i % rank;
  const bf16 hi = to_bf16(x[i]);
  y[row * 2 * rank + j] = hi;
  y[row * 2 * rank + rank + j] = to_bf16(x[i] - to_float(hi));
}

__global__ __launch_bounds__(256) void repeat_weight_kernel_v8(
    size_t total8, int r, int c8, bool side, const bf16 *__restrict__ w,
    bf16 *__restrict__ y) {
  const size_t i8 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i8 >= total8)
    return;
  if (side) {
    const size_t row = i8 / (2 * size_t(c8));
    const size_t col8 = i8 % size_t(c8);
    st8(y + (i8 << 3), ld8(w + ((row * size_t(c8) + col8) << 3)));
  } else {
    const size_t src8 = i8 % (size_t(r) * c8);
    st8(y + (i8 << 3), ld8(w + (src8 << 3)));
  }
}

__global__ void repeat_weight_kernel(size_t total, int r, int c, bool side,
                                     const bf16 *__restrict__ w,
                                     bf16 *__restrict__ y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  if (side) {
    const size_t row = i / (2 * size_t(c));
    const size_t col = i % size_t(c);
    y[i] = w[row * size_t(c) + col];
  } else {
    y[i] = w[i % (size_t(r) * c)];
  }
}

__global__ __launch_bounds__(256) void accum_grad_b_pair_vec4(
    size_t total4, int rank4, const float4 *__restrict__ gp4,
    float4 *__restrict__ dst4) {
  const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i4 >= total4)
    return;
  const size_t row = i4 / rank4;
  const size_t j4 = i4 % rank4;
  const size_t base = row * 2 * size_t(rank4) + j4;
  const float4 a = gp4[base];
  const float4 b = gp4[base + size_t(rank4)];
  float4 d = dst4[i4];
  d.x += a.x + b.x;
  d.y += a.y + b.y;
  d.z += a.z + b.z;
  d.w += a.w + b.w;
  dst4[i4] = d;
}

__global__ void accum_grad_b_pair(int out, int rank,
                                  const float *__restrict__ gp,
                                  float *__restrict__ dst) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = size_t(out) * rank;
  if (i >= total)
    return;
  const size_t row = i / rank, j = i % rank;
  dst[i] += gp[row * 2 * rank + j] + gp[row * 2 * rank + rank + j];
}

__global__ void accum_grad_a_pair(int rank, int in,
                                  const float *__restrict__ gp,
                                  float *__restrict__ dst) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = size_t(rank) * in;
  if (i >= total)
    return;
  dst[i] += gp[i] + gp[total + i];
}

__global__ void accum_grad_a_pair_vec4(size_t total4,
                                       const float4 *__restrict__ gp4,
                                       float4 *__restrict__ dst4) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total4)
    return;
  const float4 a = gp4[idx];
  const float4 b = gp4[total4 + idx];
  float4 d = dst4[idx];
  d.x += a.x + b.x;
  d.y += a.y + b.y;
  d.z += a.z + b.z;
  d.w += a.w + b.w;
  dst4[idx] = d;
}

bool tensor_cores(const rwkv_bf16_miss::Linear &w) {
  return !rwkv_bf16_training::consistent_forward_enabled() && w.in >= 64 &&
         (w.in & 63) == 0 && w.out >= 64 && (w.out & 63) == 0 &&
         (w.rank & 7) == 0;
}

// [hi|lo] rows x 2*rank.
const bf16 *pair(cudaStream_t stream, Blas &b, const float *x, int rows,
                 int rank) {
  const size_t n = size_t(rows) * rank;
  bf16 *y = b.grow(b.pair, 2 * n);
  if ((rank & 3) == 0 && is_aligned16(x) && is_aligned16(y)) {
    const size_t n4 = n >> 2;
    split_latent_vec4<<<(n4 + 255) / 256, 256, 0, stream>>>(
        n4, rank >> 2, reinterpret_cast<const float4 *>(x), y);
    return y;
  }
  split_latent<<<(n + 255) / 256, 256, 0, stream>>>(n, rank, x, y);
  return y;
}

// Row-major w[r, c] copied as [w|w] (r x 2c) when side, else [w;w] (2r x c).
const bf16 *twice(cudaStream_t stream, Blas &b, const bf16 *w, int r, int c,
                  bool side) {
  const size_t total = 2 * size_t(r) * c;
  bf16 *y = b.grow(b.twice, total);
  if ((c & 7) == 0 && is_aligned16(w) && is_aligned16(y)) {
    const size_t total8 = total >> 3;
    repeat_weight_kernel_v8<<<(total8 + 255) / 256, 256, 0, stream>>>(
        total8, r, c >> 3, side, w, y);
    return y;
  }
  repeat_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(total, r, c,
                                                                side, w, y);
  return y;
}

// s = x A^T (FP32; the tape when s is given); y += scale s B^T.
void forward_tensor(cudaStream_t stream, int rows,
                    const rwkv_bf16_miss::Linear &w, const bf16 *x, bf16 *y,
                    float *s) {
  auto &b = blas(stream);
  const int r = w.rank;
  if (fast_bf16_mode) {
    const size_t n = size_t(rows) * r;
    if (!s) {
      if (!y)
        return;
      bf16 *s_bf16 = b.grow(b.pair, n);
      product(stream, b, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in,
              0.f, s_bf16);
      product(stream, b, false, true, rows, w.out, r, w.scale, s_bf16, r, w.d,
              r, 1.f, y);
      return;
    }
    product(stream, b, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in, 0.f,
            s);
    if (!y)
      return;
    bf16 *s_bf16 = b.grow(b.pair, n);
    rwkv_bf16_training::cast_f32_to_bf16(stream, s, s_bf16, n);
    product(stream, b, false, true, rows, w.out, r, w.scale, s_bf16, r, w.d, r,
            1.f, y);
    return;
  }
  if (!s)
    s = b.grow(b.latent, size_t(rows) * r);
  product(stream, b, false, true, rows, r, w.in, 1.f, x, w.in, w.a, w.in, 0.f,
          s);
  if (!y)
    return;
  const bf16 *d_rep =
      w.d_twice ? w.d_twice : twice(stream, b, w.d, w.out, r, true);
  product(stream, b, false, true, rows, w.out, 2 * r, w.scale,
          pair(stream, b, s, rows, r), 2 * r, d_rep, 2 * r, 1.f, y);
}

// dB += scale g^T s; ds = scale g B; dA += ds^T x; dx += ds A.
void backward_tensor(cudaStream_t stream, int rows,
                     const rwkv_bf16_miss::Linear &w, const bf16 *x,
                     const float *s, const bf16 *g, bf16 *dx, float *ds) {
  auto &b = blas(stream);
  const int r = w.rank;
  if (fast_bf16_mode) {
    const size_t n = size_t(rows) * r;
    bf16 *buf = b.grow(b.pair, n);
    if (w.gradient) {
      rwkv_bf16_training::cast_f32_to_bf16(stream, s, buf, n);
      product(stream, b, true, false, w.out, r, rows, w.scale, g, w.out, buf, r,
              1.f, w.gradient);
    }
    product(stream, b, false, false, rows, r, w.out, w.scale, g, w.out, w.d, r,
            0.f, buf);
    if (w.gradient_a) {
      product(stream, b, true, false, r, w.in, rows, 1.f, buf, r, x, w.in, 1.f,
              w.gradient_a);
    }
    if (dx) {
      product(stream, b, false, false, rows, w.in, r, 1.f, buf, r, w.a, w.in,
              1.f, dx);
    }
    return;
  }
  if (w.gradient) {
    const bf16 *sp = pair(stream, b, s, rows, r);
    float *gp = b.grow(b.grad_pair, size_t(w.out) * 2 * r);
    product(stream, b, true, false, w.out, 2 * r, rows, w.scale, g, w.out, sp,
            2 * r, 0.f, gp);
    const size_t total_b = size_t(w.out) * r;
    if ((r & 3) == 0 && is_aligned16(gp) && is_aligned16(w.gradient)) {
      const size_t total_b4 = total_b >> 2;
      accum_grad_b_pair_vec4<<<(total_b4 + 255) / 256, 256, 0, stream>>>(
          total_b4, r >> 2, reinterpret_cast<const float4 *>(gp),
          reinterpret_cast<float4 *>(w.gradient));
    } else {
      accum_grad_b_pair<<<(total_b + 255) / 256, 256, 0, stream>>>(
          w.out, r, gp, w.gradient);
    }
  }
  product(stream, b, false, false, rows, r, w.out, w.scale, g, w.out, w.d, r,
          0.f, ds);
  const bf16 *dp = pair(stream, b, ds, rows, r);
  if (w.gradient_a) {
    float *gp = b.grow(b.grad_pair, 2 * size_t(r) * w.in);
    product(stream, b, true, false, 2 * r, w.in, rows, 1.f, dp, 2 * r, x, w.in,
            0.f, gp);
    const size_t total_a = size_t(r) * w.in;
    if ((total_a & 3) == 0 && is_aligned16(gp) && is_aligned16(w.gradient_a)) {
      const size_t total_a4 = total_a >> 2;
      accum_grad_a_pair_vec4<<<(total_a4 + 255) / 256, 256, 0, stream>>>(
          total_a4, reinterpret_cast<const float4 *>(gp),
          reinterpret_cast<float4 *>(w.gradient_a));
    } else {
      accum_grad_a_pair<<<(total_a + 255) / 256, 256, 0, stream>>>(
          r, w.in, gp, w.gradient_a);
    }
  }
  if (dx) {
    const bf16 *a_rep =
        w.a_twice ? w.a_twice : twice(stream, b, w.a, r, w.in, false);
    product(stream, b, false, false, rows, w.in, 2 * r, 1.f, dp, 2 * r, a_rep,
            w.in, 1.f, dx);
  }
}

__global__ __launch_bounds__(256) void replay_mix_v8(
    int lanes, int time, int C, int rows, const int *__restrict__ offsets,
    const std::uint8_t *__restrict__ doc_start, const bf16 *__restrict__ x,
    const bf16 *__restrict__ shift, const bf16 *__restrict__ mix,
    bf16 *__restrict__ y) {
  const int C8 = C >> 3;
  const size_t i8 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i8 >= size_t(rows) * C8)
    return;
  const int c8 = static_cast<int>(i8 % C8);
  const long long row = static_cast<long long>(i8 / C8);
  const auto at = rwkv_bf16_training::lane_row(offsets, lanes, time, row);
  const bool reset = (doc_start && doc_start[row]);
  const Bf16x8 xv = ld8(x + (i8 << 3));
  const Bf16x8 mv = ld8(mix + (static_cast<size_t>(c8) << 3));
  Bf16x8 pv;
  if (!reset) {
    pv = !at.first
             ? ld8(x + ((i8 - C8) << 3))
             : ld8(shift + ((static_cast<size_t>(at.lane) * C8 + c8) << 3));
  }
  Bf16x8 yv;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float v = to_float(xv.v[k]);
    const float p = reset ? 0.0f : to_float(pv.v[k]);
    yv.v[k] = to_bf16(v + (p - v) * to_float(mv.v[k]));
  }
  st8(y + (i8 << 3), yv);
}

__global__ void replay_mix(int lanes, int time, int C, int rows,
                           const int *offsets, const std::uint8_t *doc_start,
                           const bf16 *x, const bf16 *shift, const bf16 *mix,
                           bf16 *y) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * C)
    return;
  int c = i % C;
  long long row = static_cast<long long>(i / C);
  auto at = rwkv_bf16_training::lane_row(offsets, lanes, time, row);
  float v = to_float(x[i]),
        p = (doc_start && doc_start[row])
                ? 0.0f
                : to_float(!at.first ? x[i - C] : shift[at.lane * C + c]);
  y[i] = to_bf16(v + (p - v) * to_float(mix[c]));
}

} // namespace

void set_fast_bf16(bool enabled) { fast_bf16_mode = enabled; }
bool fast_bf16_enabled() { return fast_bf16_mode; }
std::uint64_t scratch_generation() { return g_scratch_generation; }

void forward(cudaStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
             const bf16 *x, bf16 *y, float *s) {
  validate(rows, w);
  if (!x || (!y && !s))
    throw std::invalid_argument("null NoRA forward input");
  using namespace rwkv_nora_detail;
  if (tensor_cores(w)) {
    forward_tensor(stream, rows, w, x, y, s);
    checked();
    return;
  }
  if (s) {
    detail::projection<true>(stream, rows, w.rank, w.in, x, w.a, s);
    if (y)
      detail::expansion<true>(stream, rows, w.out, w.rank, s, w.d, y, w.scale);
  } else if (rows >= 512 && w.rank == 16 && w.out >= 2048) {
    constexpr int threads = 256, tiles = 8;
    fused<bf16, tiles><<<dim3((w.out + threads * tiles - 1) / (threads * tiles),
                              rows),
                         threads, w.rank * sizeof(float), stream>>>(
        w.in, w.out, w.rank, w.scale, w.a, w.d, x, y);
  } else {
    fused<<<dim3((w.out + 255) / 256, rows), 256, w.rank * sizeof(float),
            stream>>>(w.in, w.out, w.rank, w.scale, w.a, w.d, x, y);
  }
  checked();
}

void backward(cudaStream_t stream, int rows, const rwkv_bf16_miss::Linear &w,
              const bf16 *x, const float *s, const bf16 *g, bf16 *dx,
              float *ds) {
  validate(rows, w);
  if (!g || !ds || (w.gradient && !s) || (w.gradient_a && !x))
    throw std::invalid_argument("null NoRA backward input/tape");
  using namespace rwkv_nora_detail;
  if (tensor_cores(w)) {
    backward_tensor(stream, rows, w, x, s, g, dx, ds);
    checked();
    return;
  }
  if (w.gradient)
    detail::grad_weight(stream, w.out, w.rank, rows, g, s, w.gradient, w.scale);
  detail::projection<false>(stream, rows, w.rank, w.out, g, w.d, ds, w.scale);
  if (w.gradient_a)
    detail::grad_weight(stream, w.rank, w.in, rows, ds, x, w.gradient_a);
  if (dx)
    detail::expansion<false>(stream, rows, w.in, w.rank, ds, w.a, dx);
  checked();
}

void refresh_weight_twice(cudaStream_t stream, int rows, int cols, bool side,
                          const bf16 *src, bf16 *dst) {
  if (!src || !dst || rows < 1 || cols < 1)
    throw std::invalid_argument("invalid NoRA repeated weight buffer");
  const size_t total = 2 * size_t(rows) * cols;
  if ((cols & 7) == 0 && is_aligned16(src) && is_aligned16(dst)) {
    const size_t total8 = total >> 3;
    repeat_weight_kernel_v8<<<(total8 + 255) / 256, 256, 0, stream>>>(
        total8, rows, cols >> 3, side, src, dst);
  } else {
    repeat_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        total, rows, cols, side, src, dst);
  }
  checked();
}

void backward_target(cudaStream_t stream,
                     const rwkv_bf16_training::FrozenBlockWeights &w,
                     const rwkv_bf16_training::BlockTapeView &t, int target,
                     const bf16 *g, bf16 *dx) {
  const auto &a = w.miss[target];
  if (!a.a) {
    rwkv_bf16_miss::backward(stream, rwkv_bf16_training::tape_rows(t), a,
                             t.miss_reduced[target], g, dx);
    return;
  }
  int rows = rwkv_bf16_training::tape_rows(t), C = w.channels;
  const bf16 *cached_in = target == 0   ? t.xr
                          : target == 1 ? t.xk
                          : target == 2 ? t.xv
                          : target == 3 ? t.att_post
                          : target == 4 ? t.ffn_mixed
                          : target == 5 ? t.ffn_act
                                        : nullptr;
  const bf16 *x_in = cached_in;
  if (!t.nora_ds || (a.gradient_a && !x_in && !t.nora_input))
    throw std::invalid_argument("missing NoRA replay scratch");
  if (a.gradient_a && !x_in) {
    bf16 *x = t.nora_input;
    using namespace rwkv_bf16_training;
    if (target == 5)
      rwkv7_relu_square_launch(stream, t.ffn_hid, x, size_t(rows) * w.ffn);
    else if (target == 3)
      rwkv7_tmix_lnx_rkvres_xg_launch(
          stream, 1, rows, C, w.heads, t.wkv_y, t.r, t.wkv_k, t.v, w.r_k,
          w.att_group_norm_weight, w.att_group_norm_bias, t.att_gate, x);
    else {
      const bf16 *mix = target == 0   ? w.mix_r
                        : target == 1 ? w.mix_k
                        : target == 2 ? w.mix_v
                                      : w.ffn_mix;
      const bf16 *shift = target == 4 ? t.nora_ffn_shift : t.nora_att_shift;
      if (!shift)
        throw std::invalid_argument("missing NoRA incoming shift");
      const bf16 *src_x = target == 4 ? t.ln2 : t.ln1;
      if ((C & 7) == 0 && is_aligned16(src_x) && is_aligned16(shift) &&
          is_aligned16(mix) && is_aligned16(x)) {
        const size_t n8 = (size_t(rows) * C) >> 3;
        replay_mix_v8<<<(n8 + 255) / 256, 256, 0, stream>>>(
            t.batch, t.time, C, rows, t.offsets, t.doc_start, src_x, shift, mix,
            x);
      } else {
        replay_mix<<<(size_t(rows) * C + 255) / 256, 256, 0, stream>>>(
            t.batch, t.time, C, rows, t.offsets, t.doc_start, src_x, shift, mix,
            x);
      }
    }
    x_in = x;
  }
  backward(stream, rows, a, x_in, t.miss_reduced[target], g, dx, t.nora_ds);
}

} // namespace rwkv_bf16_nora
