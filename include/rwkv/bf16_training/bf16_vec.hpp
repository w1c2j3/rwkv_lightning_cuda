#pragma once

#include "rwkv/bf16_training/runtime.hpp"
#include "rwkv/runtime/gpu_primitives.hpp"

namespace rwkv_bf16_training {

struct alignas(16) Bf16x8 {
  bf16 v[8];
};

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ Bf16x8 ld8(const bf16 *p) {
  union {
    uint4 u;
    Bf16x8 b;
  } r;
  r.u = *reinterpret_cast<const uint4 *>(p);
  return r.b;
}

__device__ __forceinline__ void st8(bf16 *p, Bf16x8 val) {
  union {
    uint4 u;
    Bf16x8 b;
  } r;
  r.b = val;
  *reinterpret_cast<uint4 *>(p) = r.u;
}

__device__ __forceinline__ float2 bf16x2_to_float2(unsigned int raw) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  union {
    unsigned int u;
    bf16 v[2];
  } p;
  p.u = raw;
  return make_float2(to_float(p.v[0]), to_float(p.v[1]));
#else
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw));
#endif
}

__device__ __forceinline__ unsigned int float2_to_bf16x2(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  union {
    unsigned int u;
    bf16 v[2];
  } p;
  p.v[0] = to_bf16(a);
  p.v[1] = to_bf16(b);
  return p.u;
#else
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned int *>(&h);
#endif
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace rwkv_bf16_training
