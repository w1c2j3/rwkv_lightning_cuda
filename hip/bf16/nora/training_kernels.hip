#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/hip/gemm_tune_cache.hpp"
#include "rwkv/hip/nora_gemm.hpp"
#include "training_gemm.hpp"
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace rwkv_bf16_nora {
namespace {

thread_local bool fast_bf16_mode = false;
thread_local std::uint64_t g_scratch_generation = 0;

struct NoraHipLtPlan {
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  bool valid = false;
  bool tuned = false;
  bool tune_skipped = false;
  bool use_rocblas = false;
};
struct Blas {
  hipblasHandle_t h = nullptr;
  hipblasLtHandle_t lt = nullptr;
  std::map<std::tuple<int, int, int, int, int, bool, bool, bool, bool>,
           NoraHipLtPlan>
      lt_cache;
  rwkv_bf16_training::DeviceBuffer<uint8_t> ws;
  rwkv_bf16_training::DeviceBuffer<float> latent, grad_pair;
  rwkv_bf16_training::DeviceBuffer<bf16> pair, twice;
  Blas() {
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasCreate");
    if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasLtCreate");
    ws.resize(32 * 1024 * 1024, "NoRA hipBLASLt workspace");
  }
  ~Blas() {
    for (auto &kv : lt_cache) {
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
    if (h)
      hipblasDestroy(h);
  }
  hipStream_t last_stream = reinterpret_cast<hipStream_t>(~uintptr_t(0));
  template <class T>
  T *grow(rwkv_bf16_training::DeviceBuffer<T> &b, size_t n) {
    if (b.n < n) {
      b.resize(n, "NoRA tensor-core scratch");
      ++g_scratch_generation;
    }
    return b.p;
  }
};
Blas &blas(hipStream_t stream) {
  static thread_local Blas b;
  if (b.last_stream != stream) {
    if (hipblasSetStream(b.h, stream) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasSetStream");
    b.last_stream = stream;
  }
  return b;
}
// Row-major C[M,N] = alpha op(A)[M,K] op(B)[K,N] + beta C (leading dimensions
// lda, ldb in elements), on column-major BLAS as C^T = op(B)^T op(A)^T.
template <class C>
void product_single(hipStream_t stream, Blas &bl, bool ta, bool tb, int M,
                    int N, int K, float alpha, const bf16 *a, int lda,
                    const bf16 *b, int ldb, float beta, C *c) {
  constexpr bool out_f32 = std::is_same_v<C, float>;
  if (M >= 16 && N >= 16 && K >= 16 && (M & 7) == 0 && (N & 7) == 0 &&
      (K & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
        reinterpret_cast<uintptr_t>(c)) &
       15u) == 0) {
    if (bl.lt_cache.size() >= 8192) {
      for (auto it_c = bl.lt_cache.begin(); it_c != bl.lt_cache.end();) {
        if (!it_c->second.tuned) {
          if (it_c->second.lc)
            hipblasLtMatrixLayoutDestroy(it_c->second.lc);
          if (it_c->second.lb)
            hipblasLtMatrixLayoutDestroy(it_c->second.lb);
          if (it_c->second.la)
            hipblasLtMatrixLayoutDestroy(it_c->second.la);
          if (it_c->second.desc)
            hipblasLtMatmulDescDestroy(it_c->second.desc);
          it_c = bl.lt_cache.erase(it_c);
        } else {
          ++it_c;
        }
      }
    }
    const bool beta_nz = (beta != 0.0f);
    auto key = std::make_tuple(M, N, K, lda, ldb, ta, tb, out_f32, beta_nz);
    auto [it, fresh] = bl.lt_cache.try_emplace(key);
    NoraHipLtPlan &plan = it->second;
    const size_t out_elems = size_t(M) * size_t(N);
    const size_t out_bytes = out_elems * (out_f32 ? sizeof(float) : sizeof(bf16));
    const bool can_scratch_tune =
        out_f32 && (beta != 0.0f) && out_bytes <= (128ULL << 20);
    // Only auto-tune when the variable batch-row dimension (K for ta=true
    // dA/dB GEMMs, M for ta=false forward/ds/dx GEMMs) is a multiple of 256,
    // avoiding inline tuning stalls on arbitrary packed tail chunk row counts.
    const int var_dim = ta ? K : M;
    // Avoid timing-dependent hipBLASLt kernel selection during BF16 training
    // unless RWKV_HIP_AUTOTUNE=1 is set at process startup.
    static const bool allow_autotune = []() {
      const char *v = std::getenv("RWKV_HIP_AUTOTUNE");
      return v && v[0] == '1' && v[1] == '\0';
    }();
    const bool want_tune =
        allow_autotune && ((beta == 0.0f) || can_scratch_tune) &&
        (var_dim >= 512 && (var_dim % 256 == 0)) &&
        (M >= 256 || N >= 256 || K >= 256);
    if (fresh || (plan.valid && !plan.tuned && !plan.tune_skipped && want_tune)) {
      hipblasLtMatmulPreference_t pref = nullptr;
      const hipblasOperation_t op_b = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipblasOperation_t op_a = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipDataType c_type = out_f32 ? HIP_R_32F : HIP_R_16BF;
      const size_t ws_bytes = bl.ws.n;
      hipblasLtMatmulHeuristicResult_t res[16]{};
      int found = 0;
      const bool do_tune = want_tune;
      // Top-8 heuristic cap matches ops.hip stability on gfx90a Tensile kernels.
      const int req = do_tune ? 8 : 1;
      const uint64_t b_rows = tb ? K : N, b_cols = tb ? N : K;
      const uint64_t a_rows = ta ? M : K, a_cols = ta ? K : M;
      bool desc_ok = !fresh;
      if (fresh) {
        desc_ok =
            hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(
                plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)) ==
                HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.la, HIP_R_16BF, b_rows, b_cols,
                                        ldb) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lb, HIP_R_16BF, a_rows, a_cols,
                                        lda) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.lc, c_type, N, M, N) ==
                HIPBLAS_STATUS_SUCCESS;
      }
      bool loaded_from_cache = false;
      const rwkv_hip_gemm_cache::Key cache_key{
          1u, M, N, K, lda, ldb,
          (ta ? 1u : 0u) | (tb ? 2u : 0u) | (out_f32 ? 4u : 0u) |
              (beta_nz ? 8u : 0u)};
      if (desc_ok && do_tune) {
        if (rwkv_hip_gemm_cache::lookup_and_restore(
                bl.lt, cache_key, plan.desc, &alpha, plan.la, plan.lb, &beta,
                plan.lc, ws_bytes, plan.algo, plan.use_rocblas)) {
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
          hipblasLtMatmulAlgoGetHeuristic(bl.lt, plan.desc, plan.la, plan.lb,
                                          plan.lc, plan.lc, pref, req, res,
                                          &found) == HIPBLAS_STATUS_SUCCESS &&
          found > 0) {
        int best = 0;
        bool tuned_ok = true;
        bool ran_tune = false;
        bool pick_rocblas = false;
        float best_ms_saved = 0.0f;
        if (do_tune && found >= 1) {
          // When beta != 0 (e.g. y += s*B^T, dx += ds*A, or FP32 grad accum),
          // benchmark into a temporary scratch buffer so `c` is untouched.
          rwkv_bf16_training::DeviceBuffer<uint8_t> temp_c;
          void *c_tune = nullptr;
          if (!beta_nz) {
            c_tune = static_cast<void *>(c);
          } else {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                free_b > out_bytes + (256ULL << 20)) {
              // Free memory can change between the query and allocation.
              const auto status = hipMalloc(&temp_c.p, out_bytes);
              if (status == hipErrorOutOfMemory) {
                (void)hipGetLastError();
              } else {
                rwkv_bf16_training::gpu_check(status, "NoRA auto-tune scratch");
                temp_c.n = out_bytes;
                rwkv_bf16_training::gpu_check(
                    hipMemsetAsync(temp_c.p, 0, out_bytes, stream),
                    "zero NoRA auto-tune scratch");
                c_tune = temp_c.p;
              }
            }
          }
          if (c_tune) {
            const float tune_beta = beta_nz ? beta : 0.0f;
            float best_ms = 1e30f;
            int best_cand = -1;
            const auto rb_type = out_f32 ? HIPBLAS_R_32F : HIPBLAS_R_16B;
            hipEvent_t e0 = nullptr, e1 = nullptr;
            if (hipEventCreate(&e0) == hipSuccess &&
                hipEventCreate(&e1) == hipSuccess) {
              // Benchmark rocBLAS (hipblasGemmEx) alongside hipBLASLt for FP32
              // outputs only: on gfx90a, rocBLAS is 1.5x-2.1x faster on FP32
              // dA/dB/ds GEMMs, while hipBLASLt wins on BF16 outputs.
              if constexpr (out_f32) {
                if (hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b,
                                  HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B, lda,
                                  &tune_beta, c_tune, rb_type, N,
                                  HIPBLAS_COMPUTE_32F,
                                  HIPBLAS_GEMM_DEFAULT) ==
                    HIPBLAS_STATUS_SUCCESS) {
                  (void)hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b,
                                      HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B, lda,
                                      &tune_beta, c_tune, rb_type, N,
                                      HIPBLAS_COMPUTE_32F,
                                      HIPBLAS_GEMM_DEFAULT);
                  (void)hipStreamSynchronize(stream);
                  (void)hipEventRecord(e0, stream);
                  for (int it_t = 0; it_t < 5; ++it_t)
                    (void)hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b,
                                        HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B,
                                        lda, &tune_beta, c_tune, rb_type, N,
                                        HIPBLAS_COMPUTE_32F,
                                        HIPBLAS_GEMM_DEFAULT);
                  (void)hipEventRecord(e1, stream);
                  (void)hipEventSynchronize(e1);
                  float rb_ms = 1e30f;
                  if (hipEventElapsedTime(&rb_ms, e0, e1) == hipSuccess &&
                      rb_ms < best_ms) {
                    best_ms = rb_ms;
                    pick_rocblas = true;
                  }
                }
              }
              for (int cand = 0; cand < found; ++cand) {
                if (hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a,
                                    plan.lb, &tune_beta, c_tune, plan.lc,
                                    c_tune, plan.lc, &res[cand].algo, bl.ws.p,
                                    bl.ws.n, stream) != HIPBLAS_STATUS_SUCCESS)
                  continue;
                (void)hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a,
                                      plan.lb, &tune_beta, c_tune, plan.lc,
                                      c_tune, plan.lc, &res[cand].algo, bl.ws.p,
                                      bl.ws.n, stream);
                (void)hipStreamSynchronize(stream);
                (void)hipEventRecord(e0, stream);
                for (int it_t = 0; it_t < 5; ++it_t)
                  (void)hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a,
                                        plan.lb, &tune_beta, c_tune, plan.lc,
                                        c_tune, plan.lc, &res[cand].algo,
                                        bl.ws.p, bl.ws.n, stream);
                (void)hipEventRecord(e1, stream);
                (void)hipEventSynchronize(e1);
                float ms = 1e30f;
                if (hipEventElapsedTime(&ms, e0, e1) == hipSuccess &&
                    ms < best_ms) {
                  best_ms = ms;
                  best_cand = cand;
                  pick_rocblas = false;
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
            } else if (pick_rocblas) {
              best_ms_saved = best_ms / 5.0f;
              ran_tune = true;
            } else {
              tuned_ok = false;
            }
          } else {
            // Insufficient free VRAM for temporary scratch: fall back cleanly
            // without marking the plan as tuned so future caches know, and
            // avoid re-querying heuristics on every call.
            tuned_ok = true;
            plan.tune_skipped = true;
          }
        }
        if (tuned_ok) {
          plan.algo = res[best].algo;
          plan.use_rocblas = pick_rocblas;
          plan.valid = true;
          if (ran_tune) {
            plan.tuned = true;
            rwkv_hip_gemm_cache::insert(bl.lt, cache_key, plan.algo,
                                        plan.use_rocblas, best_ms_saved);
          }
        }
      }
      if (pref)
        hipblasLtMatmulPreferenceDestroy(pref);
    }
    if (plan.valid && !plan.use_rocblas &&
        hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a, plan.lb, &beta,
                        c, plan.lc, c, plan.lc, &plan.algo, bl.ws.p, bl.ws.n,
                        stream) == HIPBLAS_STATUS_SUCCESS) {
      return;
    }
  }
  const auto type = out_f32 ? HIPBLAS_R_32F : HIPBLAS_R_16B;
  if (hipblasGemmEx(bl.h, tb ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                    ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, N, M, K, &alpha, b,
                    HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B, lda, &beta, c, type,
                    N, HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("NoRA hipblasGemmEx");
}
template <class C>
void product(hipStream_t stream, Blas &bl, bool ta, bool tb, int M, int N,
             int K, float alpha, const bf16 *a, int lda, const bf16 *b, int ldb,
             float beta, C *c) {
  constexpr bool out_f32 = std::is_same_v<C, float>;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
        reinterpret_cast<uintptr_t>(c)) &
       15u) == 0;
  // Zero-copy 8-aligned split for unaligned packed varlen row counts (> 64)
  // so the bulk of forward/dx/ds (M = rows) and FP32 dA/dB (K = rows) stays
  // on hipBLASLt instead of falling back to rocBLAS.
  if (!ta && M > 64 && (M & 7) != 0 && N >= 16 && K >= 16 && (N & 7) == 0 &&
      (K & 7) == 0 && aligned16) {
    const int m_main = M & ~7;
    const int m_tail = M - m_main;
    product_single(stream, bl, false, tb, m_main, N, K, alpha, a, lda, b, ldb,
                   beta, c);
    product_single(stream, bl, false, tb, m_tail, N, K, alpha,
                   a + size_t(m_main) * lda, lda, b, ldb, beta,
                   c + size_t(m_main) * N);
    return;
  }
  if (ta && !tb && out_f32 && K > 64 && (K & 7) != 0 && M >= 16 && N >= 16 &&
      (M & 7) == 0 && (N & 7) == 0 && aligned16) {
    const int k_main = K & ~7;
    const int k_tail = K - k_main;
    product_single(stream, bl, true, false, M, N, k_main, alpha, a, lda, b, ldb,
                   beta, c);
    product_single(stream, bl, true, false, M, N, k_tail, alpha,
                   a + size_t(k_main) * lda, lda, b + size_t(k_main) * ldb, ldb,
                   1.0f, c);
    return;
  }
  product_single(stream, bl, ta, tb, M, N, K, alpha, a, lda, b, ldb, beta, c);
}

} // namespace
} // namespace rwkv_bf16_nora

#include "rwkv/kernels/nora_training_impl.cuh"
