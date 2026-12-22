#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/hip/hipblaslt_gemm_helper.hpp"
#include "rwkv/hip/mfma_splitk_bf16.hpp"
#include "rwkv/hip/nora_gemm.hpp"
#include "training_gemm.hpp"
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace rwkv_bf16_nora {
namespace {

thread_local bool fast_bf16_mode = false;
thread_local std::uint64_t g_scratch_generation = 0;

struct Blas {
  hipblasHandle_t h = nullptr;
  hipblasLtHandle_t lt = nullptr;
  std::map<std::tuple<int, int, int, int, int, bool, bool, bool, bool>,
           rwkv_hip_lt::Plan>
      lt_cache;
  rwkv_bf16_training::DeviceBuffer<uint8_t> ws;
  rwkv_bf16_training::DeviceBuffer<float> latent, grad_pair;
  rwkv_bf16_training::DeviceBuffer<bf16> pair, twice;
  hipStream_t last_stream = reinterpret_cast<hipStream_t>(~uintptr_t(0));

  Blas() {
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasCreate");
    if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasLtCreate");
    ws.resize(32 * 1024 * 1024, "NoRA hipBLASLt workspace");
  }
  ~Blas() {
    lt_cache.clear();
    if (lt) hipblasLtDestroy(lt);
    if (h) hipblasDestroy(h);
  }
  template <class T>
  T* grow(rwkv_bf16_training::DeviceBuffer<T>& b, size_t n) {
    if (b.n < n) {
      b.resize(n, "NoRA tensor-core scratch");
      ++g_scratch_generation;
    }
    return b.p;
  }
};

Blas& blas(hipStream_t stream) {
  static thread_local Blas b;
  if (b.last_stream != stream) {
    if (hipblasSetStream(b.h, stream) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasSetStream");
    b.last_stream = stream;
  }
  return b;
}

inline bool use_rocblas_nt(bool autotune, bool out_f32, bool ta, bool tb,
                           int M, int K) {
  return !autotune && out_f32 && ta && !tb && !(M == 64 && K >= 256);
}

inline bool use_rocblas_exp(bool autotune, bool out_f32, bool ta, int M, int N,
                            int K) {
  return !autotune && !out_f32 && !ta && (M >= 256 || K <= 64) && K <= 512 &&
         N >= 1024;
}

inline bool use_mfma_proj(bool autotune, bool out_f32, bool ta, float beta,
                          int M, int N, int K) {
  return !autotune && out_f32 && !ta && beta == 0.0f && K >= 2048 &&
         (M <= 256 || N <= 64) && N >= 16 && N <= 512 &&
         rwkv_hip::is_cdna_device();
}

// Row-major C[M,N] = alpha op(A)[M,K] op(B)[K,N] + beta C (leading dimensions
// lda, ldb in elements), on column-major BLAS as C^T = op(B)^T op(A)^T.
template <class C>
void product_single(hipStream_t stream, Blas& bl, bool ta, bool tb, int M,
                    int N, int K, float alpha, const bf16* a, int lda,
                    const bf16* b, int ldb, float beta, C* c) {
  constexpr bool out_f32 = std::is_same_v<C, float>;
  const auto rb_type = out_f32 ? HIPBLAS_R_32F : HIPBLAS_R_16B;
  const hipblasOperation_t op_b = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const hipblasOperation_t op_a = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const bool autotune = rwkv_hip_lt::autotune_enabled();
  auto run_rocblas = [&]() {
    if (hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b, HIPBLAS_R_16B, ldb,
                      a, HIPBLAS_R_16B, lda, &beta, c, rb_type, N,
                      HIPBLAS_COMPUTE_32F,
                      HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA hipblasGemmEx");
  };

  // Deterministic CDNA fast paths when inline hipBLASLt autotune is disabled:
  // avoids hipBLASLt heuristic #0's tiny N=16 BSS macro-tiles (MT64x16x128 /
  // MT256x16x32) with zero runtime timing.
  if (use_rocblas_nt(autotune, out_f32, ta, tb, M, K) ||
      use_rocblas_exp(autotune, out_f32, ta, M, N, K)) {
    run_rocblas();
    return;
  }
  if constexpr (out_f32) {
    if (!autotune && !ta && beta == 0.0f && K >= 2048) {
      // NN ds = alpha * g @ B: transpose tiny B[K, N] -> B^T[N, K] to use TN.
      if (!tb && N >= 16 && N <= 512 && ldb == N && b != bl.twice.p &&
          a != bl.twice.p) {
        bf16* b_t = bl.grow(bl.twice, size_t(N) * size_t(K));
        rwkv_hip_mfma::launch_transpose_bf16(stream, K, N, b, b_t);
        product_single(stream, bl, false, true, M, N, K, alpha, a, lda, b_t, K,
                       0.0f, c);
        return;
      }
      // TN s / transposed ds: Split-K MFMA saturates all CUs for small M or N.
      if (tb && (M <= 256 || N <= 64) &&
          rwkv_hip_mfma::try_bf16_tn_splitk_f32(stream, M, N, K, alpha, a, lda,
                                                b, ldb, bl.ws.p, bl.ws.n, c)) {
        return;
      }
    }
  }

  if (M >= 16 && N >= 16 && K >= 16 && (M & 7) == 0 && (N & 7) == 0 &&
      (K & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
        reinterpret_cast<uintptr_t>(c)) &
       15u) == 0) {
    rwkv_hip_lt::evict_untuned_if_full(bl.lt_cache);
    const bool beta_nz = (beta != 0.0f);
    auto key = std::make_tuple(M, N, K, lda, ldb, ta, tb, out_f32, beta_nz);
    auto [it, fresh] = bl.lt_cache.try_emplace(key);
    rwkv_hip_lt::Plan& plan = it->second;
    const size_t out_bytes =
        size_t(M) * size_t(N) * (out_f32 ? sizeof(float) : sizeof(bf16));
    const bool can_scratch_tune =
        out_f32 && beta_nz && out_bytes <= (128ULL << 20);
    // Only auto-tune when the variable batch-row dimension (K for ta=true
    // dA/dB GEMMs, M for ta=false forward/ds/dx GEMMs) is a multiple of 256,
    // avoiding inline tuning stalls on arbitrary packed tail chunk row counts.
    const int var_dim = ta ? K : M;
    const bool want_tune =
        autotune && (!beta_nz || can_scratch_tune) &&
        (var_dim >= 512 && (var_dim % 256 == 0)) &&
        (M >= 256 || N >= 256 || K >= 256);
    if (fresh || (plan.valid && !plan.tuned && !plan.tune_skipped && want_tune)) {
      rwkv_hip_lt::PrepareConfig cfg;
      cfg.lt = bl.lt;
      cfg.stream = stream;
      cfg.cache_key = {1u, M, N, K, lda, ldb,
                       (ta ? 1u : 0u) | (tb ? 2u : 0u) |
                           (out_f32 ? 4u : 0u) | (beta_nz ? 8u : 0u)};
      cfg.op_a = op_b;
      cfg.op_b = op_a;
      cfg.a_type = HIP_R_16BF;
      cfg.a_rows = tb ? K : N;
      cfg.a_cols = tb ? N : K;
      cfg.lda = ldb;
      cfg.b_type = HIP_R_16BF;
      cfg.b_rows = ta ? M : K;
      cfg.b_cols = ta ? K : M;
      cfg.ldb = lda;
      cfg.c_type = out_f32 ? HIP_R_32F : HIP_R_16BF;
      cfg.c_rows = N;
      cfg.c_cols = M;
      cfg.ldc = N;
      cfg.alpha = alpha;
      cfg.beta = beta;
      cfg.a_ptr = b;
      cfg.b_ptr = a;
      cfg.c_ptr = c;
      cfg.ws_ptr = bl.ws.p;
      cfg.ws_bytes = bl.ws.n;
      cfg.fresh = fresh;
      cfg.want_tune = want_tune;
      // Benchmark rocBLAS alongside hipBLASLt for FP32 outputs only: on gfx90a,
      // rocBLAS is 1.5x-2.1x faster on FP32 dA/dB/ds GEMMs, while hipBLASLt
      // wins on BF16 outputs.
      cfg.allow_rocblas = out_f32;
      cfg.tune_with_scratch = beta_nz;
      cfg.scratch_bytes = out_bytes;
      rwkv_hip_lt::prepare_plan(plan, cfg, [&](float tune_beta, void* c_tune) {
        return hipblasGemmEx(bl.h, op_b, op_a, N, M, K, &alpha, b,
                             HIPBLAS_R_16B, ldb, a, HIPBLAS_R_16B, lda,
                             &tune_beta, c_tune, rb_type, N,
                             HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
      });
    }
    if (plan.valid && !plan.use_rocblas &&
        hipblasLtMatmul(bl.lt, plan.desc, &alpha, b, plan.la, a, plan.lb, &beta,
                        c, plan.lc, c, plan.lc, &plan.algo, bl.ws.p, bl.ws.n,
                        stream) == HIPBLAS_STATUS_SUCCESS) {
      return;
    }
  }
  run_rocblas();
}

template <class C>
void product(hipStream_t stream, Blas& bl, bool ta, bool tb, int M, int N,
             int K, float alpha, const bf16* a, int lda, const bf16* b, int ldb,
             float beta, C* c) {
  constexpr bool out_f32 = std::is_same_v<C, float>;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
        reinterpret_cast<uintptr_t>(c)) &
       15u) == 0;
  // Zero-copy 8-aligned split for unaligned packed varlen row counts (> 64)
  // so the bulk of forward/dx/ds (M = rows) and FP32 dA/dB (K = rows) stays
  // on hipBLASLt instead of falling back to rocBLAS.
  const bool autotune = rwkv_hip_lt::autotune_enabled();
  const bool direct_rocblas_nt = use_rocblas_nt(autotune, out_f32, ta, tb, M, K);
  const bool direct_rocblas_exp =
      use_rocblas_exp(autotune, out_f32, ta, M, N, K);
  const bool direct_mfma_proj =
      use_mfma_proj(autotune, out_f32, ta, beta, M, N, K);
  if (!direct_rocblas_exp && !direct_mfma_proj && !ta && M > 64 &&
      (M & 7) != 0 && N >= 16 && K >= 16 && (N & 7) == 0 && (K & 7) == 0 &&
      aligned16) {
    const int m_main = M & ~7;
    const int m_tail = M - m_main;
    product_single(stream, bl, false, tb, m_main, N, K, alpha, a, lda, b, ldb,
                   beta, c);
    product_single(stream, bl, false, tb, m_tail, N, K, alpha,
                   a + size_t(m_main) * lda, lda, b, ldb, beta,
                   c + size_t(m_main) * N);
    return;
  }
  if (!direct_rocblas_nt && ta && !tb && out_f32 && K > 64 && (K & 7) != 0 &&
      M >= 16 && N >= 16 && (M & 7) == 0 && (N & 7) == 0 && aligned16) {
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

}  // namespace
}  // namespace rwkv_bf16_nora

#include "rwkv/kernels/nora_training_impl.cuh"
