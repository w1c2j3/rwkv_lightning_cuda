// Training-only BF16 linear GEMM (hipBLAS/hipBLASLt + tune cache) + shared BF16 ops kernels.
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/hip/gemm_tune_cache.hpp"
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>

namespace rwkv_bf16_training {
namespace {
thread_local bool consistent_forward = false;
thread_local bool tensor_forward = false;
thread_local int pin_rows = 64;
void gemm_raw_single(hipStream_t st, int M, int K, int N, const bf16 *x,
                     const bf16 *w, bf16 *y, bool orig,
                     bool accumulate = false) {
  float a = 1, b = accumulate ? 1.0f : 0.0f;
  struct HipLtPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    bool valid = false;
    bool tuned = false;
  };
  struct Handle {
    hipblasHandle_t blas = nullptr;
    hipblasLtHandle_t lt = nullptr;
    DeviceBuffer<uint8_t> ws;
    std::map<std::tuple<int, int, int, bool, bool>, HipLtPlan> cache;
    hipStream_t last_stream = reinterpret_cast<hipStream_t>(~uintptr_t(0));
    Handle() {
      if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipblasCreate");
      if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipblasLtCreate");
      ws.resize(64 * 1024 * 1024, "BF16 hipBLASLt workspace");
    }
    ~Handle() {
      for (auto &kv : cache) {
        if (kv.second.lc)
          hipblasLtMatrixLayoutDestroy(kv.second.lc);
        if (kv.second.lb)
          hipblasLtMatrixLayoutDestroy(kv.second.lb);
        if (kv.second.la)
          hipblasLtMatrixLayoutDestroy(kv.second.la);
        if (kv.second.desc)
          hipblasLtMatmulDescDestroy(kv.second.desc);
      }
      if (lt)
        hipblasLtDestroy(lt);
      if (blas)
        hipblasDestroy(blas);
    }
  };
  static thread_local Handle h;
  // Use cached hipBLASLt with Top-8 heuristic auto-tuning for large
  // MFMA-friendly shapes (covers backbone projections and FFN GEMMs on MI250).
  // Require M % 8 == 0 so unaligned packed tail chunks fall back to rocBLAS
  // instead of hitting vectorized Tensile GRVWB8 aperture faults on gfx90a.
  if (M >= 64 && (M % 8 == 0) && (K % 8 == 0) && (N % 8 == 0) &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
        reinterpret_cast<uintptr_t>(y)) &
       15u) == 0) {
    if (h.cache.size() >= 8192) {
      for (auto it_c = h.cache.begin(); it_c != h.cache.end();) {
        if (!it_c->second.tuned) {
          if (it_c->second.lc)
            hipblasLtMatrixLayoutDestroy(it_c->second.lc);
          if (it_c->second.lb)
            hipblasLtMatrixLayoutDestroy(it_c->second.lb);
          if (it_c->second.la)
            hipblasLtMatrixLayoutDestroy(it_c->second.la);
          if (it_c->second.desc)
            hipblasLtMatmulDescDestroy(it_c->second.desc);
          it_c = h.cache.erase(it_c);
        } else {
          ++it_c;
        }
      }
    }
    auto key = std::make_tuple(M, K, N, orig, accumulate);
    auto [it, fresh] = h.cache.try_emplace(key);
    HipLtPlan &plan = it->second;
    // Training-only BF16 GEMM (rwkv_bf16_training; inference backend is separate).
    // Avoid timing-dependent hipBLASLt kernel selection unless RWKV_HIP_AUTOTUNE=1
    // is set at process startup.
    static const bool allow_autotune = []() {
      const char *v = std::getenv("RWKV_HIP_AUTOTUNE");
      return v && v[0] == '1' && v[1] == '\0';
    }();
    const bool want_tune = allow_autotune && !accumulate &&
                           (K >= 2048 || N >= 2048) && M >= 512 &&
                           (M % 256 == 0);
    if (fresh || (plan.valid && !plan.tuned && want_tune)) {
      hipblasLtMatmulPreference_t pref = nullptr;
      const hipblasOperation_t ta = orig ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipblasOperation_t tb = HIPBLAS_OP_N;
      const size_t ws_bytes = h.ws.n;
      hipblasLtMatmulHeuristicResult_t res[16]{};
      int found = 0;
      const bool do_tune = want_tune;
      const int req = do_tune ? 8 : 1;
      bool desc_ok = !fresh;
      if (fresh) {
        desc_ok =
            hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.la, HIP_R_16BF, orig ? K : N,
                                        orig ? N : K, orig ? K : N) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lb, HIP_R_16BF, K, M, K) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lc, HIP_R_16BF, N, M, N) ==
                HIPBLAS_STATUS_SUCCESS;
      }
      bool loaded_from_cache = false;
      const rwkv_hip_gemm_cache::Key cache_key{
          0u, M, N, K, K, orig ? K : N,
          (orig ? 1u : 0u) | (accumulate ? 8u : 0u)};
      if (desc_ok && do_tune) {
        bool cached_rb = false;
        if (rwkv_hip_gemm_cache::lookup_and_restore(
                h.lt, cache_key, plan.desc, &a, plan.la, plan.lb, &b, plan.lc,
                ws_bytes, plan.algo, cached_rb) &&
            !cached_rb) {
          plan.valid = true;
          plan.tuned = true;
          loaded_from_cache = true;
        }
      }
      if (!loaded_from_cache && desc_ok &&
          hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulPreferenceSetAttribute(
              pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
              sizeof(ws_bytes)) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulAlgoGetHeuristic(h.lt, plan.desc, plan.la, plan.lb,
                                          plan.lc, plan.lc, pref, req, res,
                                          &found) == HIPBLAS_STATUS_SUCCESS &&
          found > 0) {
        int best = 0;
        bool tuned_ok = true;
        bool ran_tune = false;
        float best_ms_saved = 0.0f;
        if (do_tune && found > 1) {
          float best_ms = 1e30f;
          int best_cand = -1;
          hipEvent_t e0 = nullptr, e1 = nullptr;
          if (hipEventCreate(&e0) == hipSuccess &&
              hipEventCreate(&e1) == hipSuccess) {
            for (int cand = 0; cand < found; ++cand) {
              if (hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x, plan.lb,
                                  &b, y, plan.lc, y, plan.lc, &res[cand].algo,
                                  h.ws.p, h.ws.n, st) != HIPBLAS_STATUS_SUCCESS)
                continue;
              (void)hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x, plan.lb,
                                    &b, y, plan.lc, y, plan.lc, &res[cand].algo,
                                    h.ws.p, h.ws.n, st);
              (void)hipStreamSynchronize(st);
              (void)hipEventRecord(e0, st);
              for (int it_t = 0; it_t < 5; ++it_t)
                (void)hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x,
                                      plan.lb, &b, y, plan.lc, y, plan.lc,
                                      &res[cand].algo, h.ws.p, h.ws.n, st);
              (void)hipEventRecord(e1, st);
              (void)hipEventSynchronize(e1);
              float ms = 1e30f;
              if (hipEventElapsedTime(&ms, e0, e1) == hipSuccess &&
                  ms < best_ms) {
                best_ms = ms;
                best_cand = cand;
              }
            }
          }
          if (e0)
            (void)hipEventDestroy(e0);
          if (e1)
            (void)hipEventDestroy(e1);
          if (best_cand >= 0) {
            best = best_cand;
            best_ms_saved = best_ms / 5.0f;
            ran_tune = true;
          } else {
            tuned_ok = false;
          }
        } else if (do_tune && found == 1) {
          ran_tune = true;
        }
        if (tuned_ok) {
          plan.algo = res[best].algo;
          plan.valid = true;
          if (ran_tune) {
            plan.tuned = true;
            rwkv_hip_gemm_cache::insert(h.lt, cache_key, plan.algo, false,
                                        best_ms_saved);
          }
        }
      }
      if (pref)
        hipblasLtMatmulPreferenceDestroy(pref);
    }
    if (plan.valid) {
      auto e = hipblasLtMatmul(h.lt, plan.desc, &a, w, plan.la, x, plan.lb, &b,
                               y, plan.lc, y, plan.lc, &plan.algo, h.ws.p,
                               h.ws.n, st);
      if (e == HIPBLAS_STATUS_SUCCESS)
        return;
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
void gemm_raw(hipStream_t st, int M, int K, int N, const bf16 *x,
              const bf16 *w, bf16 *y, bool orig, bool accumulate = false) {
  // On gfx90a, hipBLASLt requires M % 8 == 0 to avoid vectorized Tensile
  // GRVWB8 aperture faults. For unaligned packed varlen chunks or sparse
  // LM-head active_rows (M > 64, M % 8 != 0), split zero-copy into an
  // 8-row-aligned hipBLASLt prefix and a 1..7-row rocBLAS tail. Output rows
  // are completely disjoint, preserving exact accumulation and rounding.
  const int m_tail = M & 7;
  if (M > 64 && m_tail != 0 && (K & 7) == 0 && (N & 7) == 0 &&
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
void gemm(hipStream_t st, int M, int K, int N, const bf16 *x, const bf16 *w,
          bf16 *y, bool orig, bool accumulate = false) {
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
} // namespace
void set_consistent_forward(bool enabled, bool tensor_cores, int rows) {
  if (rows < 1)
    throw std::invalid_argument("pinned GEMM rows must be positive");
  consistent_forward = enabled;
  tensor_forward = tensor_cores;
  pin_rows = rows;
}
bool consistent_forward_enabled() { return consistent_forward; }
void rwkv7_v3a_linear_bf16_launch(hipStream_t s, int M, int K, int N,
                                  const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, false);
}
void rwkv7_v3a_linear_bf16_accumulate_launch(hipStream_t s, int M, int K,
                                             int N, const bf16 *x,
                                             const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, true);
}
void rwkv7_v3a_linear_bf16_orig_launch(hipStream_t s, int M, int K, int N,
                                       const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, false);
}
void rwkv7_v3a_linear_bf16_orig_accumulate_launch(hipStream_t s, int M, int K,
                                                  int N, const bf16 *x,
                                                  const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, true);
}
} // namespace rwkv_bf16_training

#include "rwkv/kernels/bf16_ops_kernels_impl.cuh"
