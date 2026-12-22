// Training-only BF16 linear GEMM (hipBLAS/hipBLASLt + tune cache) + shared BF16 ops kernels.
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/hip/hipblaslt_gemm_helper.hpp"
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>

namespace rwkv_bf16_training {
namespace {
thread_local bool consistent_forward = false;
thread_local bool tensor_forward = false;
thread_local int pin_rows = 64;

// Deterministic MI250 fast-path for low-rank backbone GEMMs (w1/w2, a1/a2,
// g1/g2, v1/v2) where rocBLAS beats hipBLASLt #0 (MT32x32x64) by 1.2x-1.7x.
inline bool prefer_rocblas_lowrank(bool autotune, bool orig, int M, int K,
                                   int N) {
  return !autotune &&
         ((!orig && N <= 256 && K >= 2048 && M >= 128 && M <= 384) ||
          (N >= 2048 && ((K <= 256 && M >= 256) || (K <= 512 && M >= 384))));
}

void gemm_raw_single(hipStream_t st, int M, int K, int N, const bf16* x,
                     const bf16* w, bf16* y, bool orig,
                     bool accumulate = false) {
  float a = 1, b = accumulate ? 1.0f : 0.0f;
  struct Handle {
    hipblasHandle_t blas = nullptr;
    hipblasLtHandle_t lt = nullptr;
    DeviceBuffer<uint8_t> ws;
    std::map<std::tuple<int, int, int, bool, bool>, rwkv_hip_lt::Plan> cache;
    hipStream_t last_stream = reinterpret_cast<hipStream_t>(~uintptr_t(0));
    Handle() {
      if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipblasCreate");
      if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipblasLtCreate");
      ws.resize(64 * 1024 * 1024, "BF16 hipBLASLt workspace");
    }
    ~Handle() {
      cache.clear();
      if (lt) hipblasLtDestroy(lt);
      if (blas) hipblasDestroy(blas);
    }
  };
  static thread_local Handle h;
  const bool autotune = rwkv_hip_lt::autotune_enabled();
  const bool prefer_rocblas = prefer_rocblas_lowrank(autotune, orig, M, K, N);
  // Use cached hipBLASLt with Top-8 heuristic auto-tuning for large
  // MFMA-friendly shapes (covers backbone projections and FFN GEMMs on MI250).
  // Require M % 8 == 0 so unaligned packed tail chunks fall back to rocBLAS
  // instead of hitting vectorized Tensile GRVWB8 aperture faults on gfx90a.
  if (!prefer_rocblas && M >= 64 && (M % 8 == 0) && (K % 8 == 0) &&
      (N % 8 == 0) &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
        reinterpret_cast<uintptr_t>(y)) &
       15u) == 0) {
    rwkv_hip_lt::evict_untuned_if_full(h.cache);
    auto key = std::make_tuple(M, K, N, orig, accumulate);
    auto [it, fresh] = h.cache.try_emplace(key);
    rwkv_hip_lt::Plan& plan = it->second;
    const bool want_tune = autotune && !accumulate &&
                           (K >= 2048 || N >= 2048) && M >= 512 &&
                           (M % 256 == 0);
    if (fresh || (plan.valid && !plan.tuned && want_tune)) {
      rwkv_hip_lt::PrepareConfig cfg;
      cfg.lt = h.lt;
      cfg.stream = st;
      cfg.cache_key = {0u, M, N, K, K, orig ? K : N,
                       (orig ? 1u : 0u) | (accumulate ? 8u : 0u)};
      cfg.op_a = orig ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      cfg.op_b = HIPBLAS_OP_N;
      cfg.a_type = HIP_R_16BF;
      cfg.a_rows = orig ? K : N;
      cfg.a_cols = orig ? N : K;
      cfg.lda = orig ? K : N;
      cfg.b_type = HIP_R_16BF;
      cfg.b_rows = K;
      cfg.b_cols = M;
      cfg.ldb = K;
      cfg.c_type = HIP_R_16BF;
      cfg.c_rows = N;
      cfg.c_cols = M;
      cfg.ldc = N;
      cfg.alpha = a;
      cfg.beta = b;
      cfg.a_ptr = w;
      cfg.b_ptr = x;
      cfg.c_ptr = y;
      cfg.ws_ptr = h.ws.p;
      cfg.ws_bytes = h.ws.n;
      cfg.fresh = fresh;
      cfg.want_tune = want_tune;
      cfg.allow_rocblas = false;
      rwkv_hip_lt::prepare_plan(plan, cfg, [](float, void*) {
        return HIPBLAS_STATUS_NOT_SUPPORTED;
      });
    }
    if (plan.valid) {
      auto e = hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x, plan.lb, &b,
                               y, plan.lc, y, plan.lc, &plan.algo, h.ws.p,
                               h.ws.n, st);
      if (e == HIPBLAS_STATUS_SUCCESS) return;
    }
  }
  if (h.last_stream != st) {
    hipblasSetStream(h.blas, st);
    h.last_stream = st;
  }
  auto e = hipblasGemmEx(h.blas, orig ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                         HIPBLAS_OP_N, N, M, K, &a, w, HIPBLAS_R_16B,
                         orig ? K : N, x, HIPBLAS_R_16B, K, &b, y,
                         HIPBLAS_R_16B, N, HIPBLAS_COMPUTE_32F,
                         HIPBLAS_GEMM_DEFAULT);
  if (e != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("BF16 hipblasGemmEx");
}

void gemm_raw(hipStream_t st, int M, int K, int N, const bf16* x,
              const bf16* w, bf16* y, bool orig, bool accumulate = false) {
  // On gfx90a, hipBLASLt requires M % 8 == 0 to avoid vectorized Tensile
  // GRVWB8 aperture faults. For unaligned packed varlen chunks or sparse
  // LM-head active_rows (M > 64, M % 8 != 0), split zero-copy into an
  // 8-row-aligned hipBLASLt prefix and a 1..7-row rocBLAS tail. Output rows
  // are completely disjoint, preserving exact accumulation and rounding.
  const bool prefer_rocblas = prefer_rocblas_lowrank(
      rwkv_hip_lt::autotune_enabled(), orig, M, K, N);
  const int m_tail = M & 7;
  if (!prefer_rocblas && M > 64 && m_tail != 0 && (K & 7) == 0 &&
      (N & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
        reinterpret_cast<uintptr_t>(y)) &
       15u) == 0) {
    const int m_main = M - m_tail;
    gemm_raw_single(st, m_main, K, N, x, w, y, orig, accumulate);
    gemm_raw_single(st, m_tail, K, N, x + size_t(m_main) * K, w,
                    y + size_t(m_main) * N, orig, accumulate);
    return;
  }
  gemm_raw_single(st, M, K, N, x, w, y, orig, accumulate);
}

// Online BF16 and strict policies make each row independent of the GEMM row
// count (CUDA: pinned cuBLASLt algorithm; HIP: fixed 32-row tiles) to keep
// prefill, decode and teacher forcing consistent. WKV always sees the true
// sequence length. The default policy lets cuBLAS choose per call.
void gemm(hipStream_t st, int M, int K, int N, const bf16* x, const bf16* w,
          bf16* y, bool orig, bool accumulate = false) {
  if (!consistent_forward) {
    gemm_raw(st, M, K, N, x, w, y, orig, accumulate);
    return;
  }
  constexpr int tile = 32;
  thread_local DeviceBuffer<bf16> padded_x, padded_y;
  for (int row = 0; row < M; row += tile) {
    const int count = std::min(tile, M - row);
    if (count == tile) {
      // Full 32-row slice is already contiguous: execute directly with zero D2D copies.
      gemm_raw(st, tile, K, N, x + size_t(row) * K, w, y + size_t(row) * N,
               orig, accumulate);
      continue;
    }
    // Partial tail slice (< 32 rows): pad once into reusable staging buffers.
    if (padded_x.n < size_t(tile) * K)
      padded_x.resize(size_t(tile) * K, "BF16 fixed-tile input");
    if (padded_y.n < size_t(tile) * N)
      padded_y.resize(size_t(tile) * N, "BF16 fixed-tile output");
    gpu_check(hipMemcpyAsync(padded_x.p, x + size_t(row) * K,
                             size_t(count) * K * 2, hipMemcpyDeviceToDevice,
                             st),
              "pad GEMM input");
    gpu_check(hipMemsetAsync(padded_x.p + size_t(count) * K, 0,
                             size_t(tile - count) * K * 2, st),
              "zero GEMM padding");
    if (accumulate) {
      gpu_check(hipMemcpyAsync(padded_y.p, y + size_t(row) * N,
                               size_t(count) * N * 2, hipMemcpyDeviceToDevice,
                               st),
                "load GEMM accum");
      gpu_check(hipMemsetAsync(padded_y.p + size_t(count) * N, 0,
                               size_t(tile - count) * N * 2, st),
                "zero GEMM accum padding");
    }
    gemm_raw(st, tile, K, N, padded_x.p, w, padded_y.p, orig, accumulate);
    gpu_check(hipMemcpyAsync(y + size_t(row) * N, padded_y.p,
                             size_t(count) * N * 2, hipMemcpyDeviceToDevice,
                             st),
              "copy GEMM output");
  }
}
}  // namespace

void set_consistent_forward(bool enabled, bool tensor_cores, int rows) {
  if (rows < 1)
    throw std::invalid_argument("pinned GEMM rows must be positive");
  consistent_forward = enabled;
  tensor_forward = tensor_cores;
  pin_rows = rows;
}
bool consistent_forward_enabled() { return consistent_forward; }
void rwkv7_v3a_linear_bf16_launch(hipStream_t s, int M, int K, int N,
                                  const bf16* x, const bf16* w, bf16* y) {
  gemm(s, M, K, N, x, w, y, false, false);
}
void rwkv7_v3a_linear_bf16_accumulate_launch(hipStream_t s, int M, int K,
                                             int N, const bf16* x,
                                             const bf16* w, bf16* y) {
  gemm(s, M, K, N, x, w, y, false, true);
}
void rwkv7_v3a_linear_bf16_orig_launch(hipStream_t s, int M, int K, int N,
                                       const bf16* x, const bf16* w, bf16* y) {
  gemm(s, M, K, N, x, w, y, true, false);
}
void rwkv7_v3a_linear_bf16_orig_accumulate_launch(hipStream_t s, int M, int K,
                                                  int N, const bf16* x,
                                                  const bf16* w, bf16* y) {
  gemm(s, M, K, N, x, w, y, true, true);
}
}  // namespace rwkv_bf16_training

#include "rwkv/kernels/bf16_ops_kernels_impl.cuh"
