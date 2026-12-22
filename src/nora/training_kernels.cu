#include "rwkv/bf16_training/nora.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/runtime/nora_gemm.cuh"
#include "training_gemm.cuh"
#include <cmath>
#include <cstdint>
#include <cublas_v2.h>
#include <stdexcept>
#include <type_traits>

namespace rwkv_bf16_nora {
namespace {

thread_local bool fast_bf16_mode = false;
thread_local std::uint64_t g_scratch_generation = 0;

struct Blas {
  cublasHandle_t h = nullptr;
  rwkv_bf16_training::DeviceBuffer<uint8_t> ws;
  rwkv_bf16_training::DeviceBuffer<float> latent, grad_pair;
  rwkv_bf16_training::DeviceBuffer<bf16> pair, twice;
  Blas() {
    ws.resize(32 * 1024 * 1024, "NoRA cuBLAS workspace");
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA cublasCreate");
    // Keep split-K partial sums in FP32 before rounding the latent adjoint.
    // A reduced-precision reduction here also perturbs dA = ds^T x.
    if (cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) !=
        CUBLAS_STATUS_SUCCESS) {
      cublasDestroy(h);
      throw std::runtime_error("NoRA cublasSetMathMode");
    }
  }
  ~Blas() { cublasDestroy(h); }
  cudaStream_t last_stream = reinterpret_cast<cudaStream_t>(~uintptr_t(0));
  template <class T>
  T *grow(rwkv_bf16_training::DeviceBuffer<T> &b, size_t n) {
    if (b.n < n) {
      b.resize(n, "NoRA tensor-core scratch");
      ++g_scratch_generation;
    }
    return b.p;
  }
};

Blas &blas(cudaStream_t stream) {
  static thread_local Blas b;
  if (b.last_stream != stream) {
    if (cublasSetStream(b.h, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(b.h, b.ws.p, b.ws.n) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("NoRA cublasSetStream/Workspace");
    b.last_stream = stream;
  }
  return b;
}

// Row-major C[M,N] = alpha op(A)[M,K] op(B)[K,N] + beta C (leading dimensions
// lda, ldb in elements), on column-major cuBLAS as C^T = op(B)^T op(A)^T.
template <class C>
void product(cudaStream_t /*stream*/, Blas &bl, bool ta, bool tb, int M, int N,
             int K, float alpha, const bf16 *a, int lda, const bf16 *b, int ldb,
             float beta, C *c) {
  const auto type = std::is_same_v<C, float> ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasGemmEx(bl.h, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                   ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, b,
                   CUDA_R_16BF, ldb, a, CUDA_R_16BF, lda, &beta, c, type, N,
                   CUBLAS_COMPUTE_32F,
                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("NoRA cublasGemmEx");
}

} // namespace
} // namespace rwkv_bf16_nora

#include "rwkv/kernels/nora_training_impl.cuh"
