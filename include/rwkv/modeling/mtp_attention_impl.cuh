#pragma once

#ifdef RWKV_USE_HIP
#include "mtp_attention.hip.hpp"
#include "projection.hip.hpp"
#else
#include "mtp_attention.cuh"
#include "projection.cuh"
#endif
#include "mixing_kernel_utils.hpp"
#include "rwkv/runtime/gpu_primitives.hpp"

namespace rwkv7_server::modeling::mtp {
namespace {

// One block per head. Pack Q by KV group, and write K/V straight to the
// ring in the layout consumed by the two strided batched GEMMs.
__global__ void pack_qkv(int n, int pos, const half* q, const half* k, const half* v, const half* qw,
                         const half* kw, half* queries, half* keys, half* values, const int* positions) {
  const int b = blockIdx.z;
  if (positions) pos += positions[b];
  q += b * n * H * D;
  k += b * n * KV * D;
  v += b * n * KV * D;
  queries += b * n * H * D;
  keys += b * CacheSize;
  values += b * CacheSize;
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int i = threadIdx.x;
  const bool query = h < H;
  const int row = query ? t * H + h : t * KV + h - H;
  float x = __half2float((query ? q : k)[row * D + i]);
  const float sum = rwkv_gpu::block_sum_t<D>(x * x);
  x *= rsqrtf(sum / D + 1.e-6f) * __half2float((query ? qw : kw)[i]);
  if (i < 32) {
    const float other = rwkv_gpu::shfl_xor(x, 16, 32);
    float sn, cs;
    sincosf((pos + t) * powf(1.e6f, -(i % 16) / 16.f), &sn, &cs);
    x = x * cs + (i < 16 ? -other : other) * sn;
  }
  if (query) {
    queries[((h / Group * n + t) * Group + h % Group) * D + i] = __float2half(x);
  } else {
    const int offset = ((h - H) * Ring + (pos + t) % Ring) * D + i;
    keys[offset] = __float2half(x);
    values[offset] = v[row * D + i];
  }
}

__global__ void window_softmax(half* scores, int n, int pos, const int* positions) {
  if (positions) pos += positions[blockIdx.x / (n * H)];
  const int p = pos + blockIdx.x / Group % n;
  half* row = scores + blockIdx.x * Ring;
  float x[3];
  float local = -INFINITY;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = threadIdx.x + j * 256;
    const int age = (p % Ring + Ring - i) % Ring;
    x[j] = i < Ring && age < Window && age <= p ? __half2float(row[i]) * rsqrtf(float(D)) : -INFINITY;
    local = fmaxf(local, x[j]);
  }
  const float maximum = rwkv_gpu::block_max_t<256>(local);
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    x[j] = __expf(x[j] - maximum);
    sum += x[j];
  }
  const float inv = 1.0f / rwkv_gpu::block_sum_t<256>(sum);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = threadIdx.x + j * 256;
    if (i < Ring) row[i] = __float2half(x[j] * inv);
  }
}

__global__ void gated_output(int n, const half* grouped, const half* gate, half* y) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int i = threadIdx.x;
  const int dst = ((blockIdx.z * n + t) * H + h) * D + i;
  const int src = (((blockIdx.z * KV + h / Group) * n + t) * Group + h % Group) * D + i;
  y[dst] = __float2half(__half2float(grouped[src]) * rwkv7_mixing::sigmoid_fast(__half2float(gate[dst])));
}

}  // namespace

void attention(cudaStream_t stream, int n, int pos, const half* q, const half* k, const half* v,
               const half* qw, const half* kw, const half* gate, half* keys, half* values, half* y,
               rwkv7_fast_v4::HalfArena& scratch, int batch, const int* positions) {
  auto rows = [&](int channels) { return scratch.take(batch * n * channels, "MTP attention"); };
  half *queries = rows(H * D), *scores = rows(H * Ring), *grouped = rows(H * D);
  pack_qkv<<<dim3(H + KV, n, batch), D, 0, stream>>>(n, pos, q, k, v, qw, kw, queries, keys, values, positions);
  rwkv7_batched_linear_f16_launch(stream, batch * KV, n * Group, D, Ring, queries, keys, true, scores);
  window_softmax<<<batch * n * H, 256, 0, stream>>>(scores, n, pos, positions);
  rwkv7_batched_linear_f16_launch(stream, batch * KV, n * Group, Ring, D, scores, values, false, grouped);
  gated_output<<<dim3(H, n, batch), D, 0, stream>>>(n, grouped, gate, y);
  rwkv7_fast_v4::check_cuda(cudaGetLastError(), "MTP attention");
}

}  // namespace rwkv7_server::modeling::mtp
