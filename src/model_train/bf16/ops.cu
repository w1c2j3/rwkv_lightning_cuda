// Training-only BF16 linear GEMM (cuBLAS/cuBLASLt) + shared BF16 ops kernels.
#include "rwkv/bf16_training/ops.hpp"
#include <cublasLt.h>
#include <cublas_v2.h>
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
void gemm_raw(cudaStream_t st, int M, int K, int N, const bf16 *x,
              const bf16 *w, bf16 *y, bool orig, bool accumulate = false) {
  float a = 1, b = accumulate ? 1.0f : 0.0f;
  struct Handle {
    cublasHandle_t h = nullptr;
    DeviceBuffer<uint8_t> ws;
    cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(~uintptr_t(0));
    bool has_last_mode = false;
    bool last_tensor_forward = false;
    Handle() {
      if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasCreate");
      ws.resize(32 * 1024 * 1024, "BF16 cuBLAS workspace");
    }
    ~Handle() {
      if (h)
        cublasDestroy(h);
    }
  };
  static thread_local Handle h;
  if (h.last_stream != st) {
    if (cublasSetStream(h.h, st) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(h.h, h.ws.p, h.ws.n) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("BF16 cublasSetStream/Workspace");
    h.last_stream = st;
  }
  // Keep FP32 reductions while allowing BF16 Tensor Cores in online mode.
  if (!h.has_last_mode || h.last_tensor_forward != tensor_forward) {
    if (cublasSetMathMode(
            h.h, tensor_forward
                     ? CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
                     : CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("BF16 cublasSetMathMode");
    h.has_last_mode = true;
    h.last_tensor_forward = tensor_forward;
  }
  auto e = cublasGemmEx(
      h.h, orig ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &a, w,
      CUDA_R_16BF, orig ? K : N, x, CUDA_R_16BF, K, &b, y, CUDA_R_16BF, N,
      consistent_forward && !tensor_forward ? CUBLAS_COMPUTE_32F_PEDANTIC
                                             : CUBLAS_COMPUTE_32F,
      consistent_forward && !tensor_forward ? CUBLAS_GEMM_DEFAULT
                                             : CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (e != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("BF16 cublasGemmEx");
}
// Consistent policies pin one cuBLASLt algorithm per (K, N, layout, compute):
// chosen once at pin_rows rows, without split-K reductions. A fixed algorithm
// alone doesn't ensure that moving a row to a different lane preserves its sum.
// An algorithm that cannot run is an error, never a silent fallback.
struct LtCheck {
  void operator()(cublasStatus_t status, const char *what) const {
    if (status != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error(std::string("cuBLASLt ") + what + ": " +
                               std::to_string(int(status)));
  }
} lt_check;
struct LtLayouts {
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  // Row-major y[M,N] = x[M,K] W as column-major y^T = W^T x^T.
  LtLayouts(int M, int K, int N, bool orig, cudaDataType_t output) {
    lt_check(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, orig ? K : N,
                                        orig ? N : K, orig ? K : N),
             "weight layout");
    lt_check(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, K, M, K),
             "input layout");
    lt_check(cublasLtMatrixLayoutCreate(&c, output, N, M, N),
             "output layout");
  }
  LtLayouts(const LtLayouts &) = delete;
  LtLayouts &operator=(const LtLayouts &) = delete;
  ~LtLayouts() {
    for (auto layout : {a, b, c})
      if (layout)
        cublasLtMatrixLayoutDestroy(layout);
  }
};
struct LtGemm {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
};
void gemm_pinned(cudaStream_t st, int M, int K, int N, const bf16 *x,
                 const bf16 *w, void *y, bool orig, bool accumulate,
                 cudaDataType_t output = CUDA_R_16BF) {
  // Pinned algorithms assume 16-byte aligned rows (every model width is a
  // multiple of 8 BF16 values).
  if (K % 8 || N % 8 ||
      (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
       reinterpret_cast<std::uintptr_t>(y)) % 16)
    throw std::invalid_argument("consistent GEMM needs 16-byte aligned rows");
  struct Handle {
    cublasLtHandle_t h = nullptr;
    DeviceBuffer<unsigned char> ws;
    std::map<std::tuple<int, int, bool, bool, int, cudaDataType_t>, LtGemm>
        pinned;
    std::map<std::tuple<int, int, int, bool, cudaDataType_t>, LtLayouts>
        layouts;
    Handle() {
      lt_check(cublasLtCreate(&h), "create");
      ws.resize(32ULL << 20, "cuBLASLt pinned workspace");
    }
    const LtLayouts &get_layouts(int m, int k, int n, bool is_orig,
                                 cudaDataType_t out_type) {
      const auto key = std::make_tuple(m, k, n, is_orig, out_type);
      auto it = layouts.find(key);
      if (it == layouts.end()) {
        if (layouts.size() >= 256)
          layouts.clear();
        it = layouts.try_emplace(key, m, k, n, is_orig, out_type).first;
      }
      return it->second;
    }
    ~Handle() {
      layouts.clear();
      for (auto &item : pinned)
        cublasLtMatmulDescDestroy(item.second.desc);
      cublasLtDestroy(h);
    }
  };
  static thread_local Handle h;
  auto [it, fresh] = h.pinned.try_emplace(
      std::make_tuple(K, N, orig, tensor_forward, pin_rows, output));
  LtGemm &g = it->second;
  if (fresh) {
    try {
      lt_check(cublasLtMatmulDescCreate(&g.desc,
                                        tensor_forward
                                            ? CUBLAS_COMPUTE_32F
                                            : CUBLAS_COMPUTE_32F_PEDANTIC,
                                        CUDA_R_32F),
               "matmul descriptor");
      const cublasOperation_t ta = orig ? CUBLAS_OP_T : CUBLAS_OP_N,
                              tb = CUBLAS_OP_N;
      lt_check(cublasLtMatmulDescSetAttribute(
                   g.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta),
               "transpose A");
      lt_check(cublasLtMatmulDescSetAttribute(
                   g.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb),
               "transpose B");
      cublasLtMatmulPreference_t pref = nullptr;
      lt_check(cublasLtMatmulPreferenceCreate(&pref), "preference");
      const size_t workspace = h.ws.n;
      const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE,
                     alignment = 16;
      cublasLtMatmulHeuristicResult_t result{};
      int found = 0;
      cublasStatus_t status =
          cublasLtMatmulPreferenceSetAttribute(
              pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
              sizeof workspace);
      for (auto attribute : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
        if (status == CUBLAS_STATUS_SUCCESS)
          status = cublasLtMatmulPreferenceSetAttribute(
              pref, attribute, &alignment, sizeof alignment);
      if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction,
            sizeof reduction);
      if (status == CUBLAS_STATUS_SUCCESS && tensor_forward) {
        // On SM120 some kernels advertising both FP16 and BF16 inputs round
        // identical rows differently within a tile (even with split-K off).
        // Exclude that family without hard-coding toolkit-specific algo IDs.
        const uint64_t impl = ~CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F;
        status = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_IMPL_MASK, &impl, sizeof impl);
      }
      if (status == CUBLAS_STATUS_SUCCESS) {
        const LtLayouts &l = h.get_layouts(pin_rows, K, N, orig, output);
        status = cublasLtMatmulAlgoGetHeuristic(h.h, g.desc, l.a, l.b, l.c,
                                                l.c, pref, 1, &result, &found);
      }
      cublasLtMatmulPreferenceDestroy(pref);
      lt_check(status, "algorithm heuristic");
      if (!found)
        throw std::runtime_error("cuBLASLt found no pinned BF16 algorithm");
      g.algo = result.algo;
    } catch (...) {
      if (g.desc)
        cublasLtMatmulDescDestroy(g.desc);
      h.pinned.erase(it);
      throw;
    }
  }
  const float one = 1, beta = accumulate ? 1.0f : 0.0f;
  const LtLayouts &l = h.get_layouts(M, K, N, orig, output);
  lt_check(cublasLtMatmul(h.h, g.desc, &one, w, l.a, x, l.b, &beta, y, l.c, y,
                          l.c, &g.algo, h.ws.p, h.ws.n, st),
           "pinned BF16 matmul");
}
// Online BF16 and strict policies make each row independent of the GEMM row
// count (CUDA: pinned cuBLASLt algorithm; HIP: fixed 32-row tiles) to keep
// prefill, decode and teacher forcing consistent. WKV always sees the true
// sequence length. The default policy lets cuBLAS choose per call.
void gemm(cudaStream_t st, int M, int K, int N, const bf16 *x, const bf16 *w,
          bf16 *y, bool orig, bool accumulate = false) {
  if (!consistent_forward) {
    gemm_raw(st, M, K, N, x, w, y, orig, accumulate);
    return;
  }
  gemm_pinned(st, M, K, N, x, w, y, orig, accumulate);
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
void linear_backward_input_accumulate_pinned(cudaStream_t st, int rows, int in,
                                             int out, const bf16 *dy,
                                             const bf16 *weight, float *dx) {
  gemm_pinned(st, rows, out, in, dy, weight, dx, false, true, CUDA_R_32F);
}
void rwkv7_v3a_linear_bf16_launch(cudaStream_t s, int M, int K, int N,
                                  const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, false);
}
void rwkv7_v3a_linear_bf16_accumulate_launch(cudaStream_t s, int M, int K,
                                             int N, const bf16 *x,
                                             const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, false, true);
}
void rwkv7_v3a_linear_bf16_orig_launch(cudaStream_t s, int M, int K, int N,
                                       const bf16 *x, const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, false);
}
void rwkv7_v3a_linear_bf16_orig_accumulate_launch(cudaStream_t s, int M, int K,
                                                  int N, const bf16 *x,
                                                  const bf16 *w, bf16 *y) {
  gemm(s, M, K, N, x, w, y, true, true);
}
} // namespace rwkv_bf16_training

#include "rwkv/kernels/bf16_ops_kernels_impl.cuh"
