#include "adapter_producer.hip.hpp"
#include "projection.hip.hpp"
#include "rwkv/hip/gemm_tune_cache.hpp"
#include <assert.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <stdexcept>
#include <string>
#include "tensor_kernel_utils.hpp"
#include "rwkv/kernels/projection_kernels_impl.cuh"

namespace {

using dtype = half;
using namespace rwkv7_tensor;
using rwkv7_proj::linear_wagv_rank_in_core;
using rwkv7_proj::linear_wagv_rank_out_fallback_kernel;
using rwkv7_proj::load_pair;

struct BlasError : std::runtime_error {
  BlasError(const char* operation, hipblasStatus_t status)
      : std::runtime_error(std::string(operation) + " failed with hipblas status " +
                           std::to_string(static_cast<int>(status))) {}
};

inline void check_hipblas(hipblasStatus_t status, const char* what) {
  if (status != HIPBLAS_STATUS_SUCCESS) throw BlasError(what, status);
}

struct LtDescriptors {
  hipblasLtMatmulDesc_t op = nullptr;
  hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  ~LtDescriptors() {
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    if (c) hipblasLtMatrixLayoutDestroy(c);
    if (b) hipblasLtMatrixLayoutDestroy(b);
    if (a) hipblasLtMatrixLayoutDestroy(a);
    if (op) hipblasLtMatmulDescDestroy(op);
  }
};

struct TunedFp16Plan : LtDescriptors {
  bool valid = false;
  bool use_rocblas = false;
};

// Create each handle on first use so the ordinary GEMM also works if Lt initialization fails.
struct ThreadBlasHandles {
  hipblasHandle_t blas = nullptr;
  hipblasLtHandle_t lt = nullptr;
  hipStream_t last_stream = reinterpret_cast<hipStream_t>(~std::uintptr_t(0));
  using PlanKey = std::tuple<int, int, int, std::size_t, int, bool>;
  std::map<PlanKey, std::unique_ptr<LtDescriptors>> plans;
  using F32OutPlanKey = std::tuple<int, int, int, std::size_t>;
  std::map<F32OutPlanKey, std::unique_ptr<LtDescriptors>> f32out_plans;
  using TunedKey = std::tuple<int, int, int, std::size_t>;
  std::map<TunedKey, std::unique_ptr<TunedFp16Plan>> tuned;
  ~ThreadBlasHandles() {
    tuned.clear();
    f32out_plans.clear();
    plans.clear();
    if (lt) hipblasLtDestroy(lt);
    if (blas) hipblasDestroy(blas);
  }
  ThreadBlasHandles() = default;
  ThreadBlasHandles(const ThreadBlasHandles&) = delete;
  ThreadBlasHandles& operator=(const ThreadBlasHandles&) = delete;
};

inline ThreadBlasHandles& thread_blas_handles() {
  int device;
  const auto status = hipGetDevice(&device);
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
  thread_local std::map<int, ThreadBlasHandles> handles;
  return handles.try_emplace(device).first->second;
}

inline hipblasHandle_t blas_handle(hipStream_t stream, const char* what) {
  auto& handles = thread_blas_handles();
  if (!handles.blas) check_hipblas(hipblasCreate(&handles.blas), "hipblasCreate");
  if (handles.last_stream != stream) {
    check_hipblas(hipblasSetStream(handles.blas, stream), what);
    handles.last_stream = stream;
  }
  return handles.blas;
}

template <int Rows, bool Produce = false>
__global__ void linear_wave64_f16_kernel(int K, const half* x, const half* w, int N, half* y,
                                         rwkv7_server::modeling::ProjectionAdapter adapter) {
  if constexpr (Produce) {
    if (blockIdx.x < adapter.max_rank) {
      rwkv7_server::modeling::write_adapter_rank<false>(adapter, blockIdx.x, K, x);
      return;
    }
  }
  using Half8 = _Float16 __attribute__((ext_vector_type(8)));
  const int lane = threadIdx.x % 64;
  const int n = ((blockIdx.x - (Produce ? adapter.max_rank : 0)) * blockDim.x + threadIdx.x) / 64;
  if (n >= N) return;
  float sum[Rows]{};
  for (int k = lane * 8; k < K; k += 64 * 8) {
    const Half8 weights = *reinterpret_cast<const Half8*>(w + static_cast<std::size_t>(n) * K + k);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const Half8 inputs = *reinterpret_cast<const Half8*>(x + r * K + k);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        sum[r] = fmaf(float(weights[j]), float(inputs[j]), sum[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int offset = 32; offset; offset >>= 1)
      sum[r] += __shfl_down(sum[r], offset, 64);
    if (lane == 0) y[r * N + n] = __float2half_rn(sum[r]);
  }
}

// Independent CTAs for the three corrections share the rank-in dispatch.
__device__ void apply_point_tile(const PointCorrections& point, int target, int channels) {
  const auto cell = point.cells[target];
  const int tile = blockIdx.x * 4 + threadIdx.x / 64;
  if (!cell.table || tile * 16 >= channels) return;
  const int slot = cell.row_slot ? cell.row_slot[0] : 0;
  if (slot < 0) return;
  auto w = cell.table[slot];
  if (!w.d || !w.scale) return;
  rwkv7_server::modeling::add_compact_output(w, cell.latent, tile, point.output[target]);
}

template <int Groups, int Threads, bool Verify = false>
__global__ __launch_bounds__(Threads, 2) void linear_wagv_rank_in_hip_kernel(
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
    dtype* __restrict__ v1,
    PointCorrections point) {
  if (blockIdx.z >= Groups) {
    apply_point_tile(point, blockIdx.z - Groups, K);
    return;
  }
  if constexpr (Verify) {
    // One wave per input token, four waves per rank. Each wave reads
    // one aligned 4096-wide FP16 row with eight coalesced vector loads.
    const int r = blockIdx.x;
    const int m = threadIdx.x / 64;
    const int group = blockIdx.z;
    int R = Rw;
    const dtype* x = xw;
    const dtype* wt = w1_t;
    dtype* y = w1;
    if (group == 1) { R = Ra; x = xa; wt = a1_t; y = a1; }
    else if (group == 2) { R = Rg; x = xg; wt = g1_t; y = g1; }
    else if constexpr (Groups == 4) {
      if (group == 3) { R = Rv; x = xv; wt = v1_t; y = v1; }
    }
    if (m >= M || r >= R || r >= Rmax) return;
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    const int lane = threadIdx.x % 64;
    float sum = 0.f;
#pragma unroll
    for (int k = lane * 8; k < 4096; k += 512) {
      const auto a = *reinterpret_cast<const Half8*>(x + m * 4096 + k);
      const auto b = *reinterpret_cast<const Half8*>(wt + r * 4096 + k);
#pragma unroll
      for (int j = 0; j < 8; ++j) sum = fmaf(float(a[j]), float(b[j]), sum);
    }
#pragma unroll
    for (int offset = 32; offset; offset >>= 1) sum += __shfl_down(sum, offset, 64);
    if (!lane) y[m * R + r] = __float2half_rn(sum);
    return;
  }
  linear_wagv_rank_in_core<Groups, Threads, 1>(
      M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv, w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1);
}

// A block computes 32 channels of one low-rank projection for all four
// verification tokens. Cache the activated inputs once per block in LDS.
__global__ void verify_rank_out(
    int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2, const half* a2, const half* g2, const half* v2,
    const half* v, const half* first, const half* v0,
    half* w, half* a, half* g, half* v_out) {
  constexpr int C = 4096;
  const int group = blockIdx.z;
  const int K = group == 0 ? Kw : group == 1 ? Ka : group == 2 ? Kg : Kv;
  const half* x = group == 0 ? w1 : group == 1 ? a1 : group == 2 ? g1 : v1;
  const half* weight = group == 0 ? w2 : group == 1 ? a2 : group == 2 ? g2 : v2;
  half* out = group == 0 ? w : group == 1 ? a : group == 2 ? g : v_out;
  const int lane = threadIdx.x % 16;
  const int n = (blockIdx.x * blockDim.x + threadIdx.x) / 16 * 2;
  __shared__ float inputs[4][512];
  for (int i = threadIdx.x; i < 4 * K; i += blockDim.x) {
    float z = __half2float(x[i]);
    if (group == 0) z = tanhf(z);
    if (group == 2) z = 1.f / (1.f + expf(-z));
    inputs[i / K][i % K] = z;
  }
  __syncthreads();
  float acc[4][2]{};
  for (int k = lane * 2; k < K; k += 32) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 pair = __half22float2(load_pair(weight + (n + j) * K + k));
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[r][j] = fmaf(inputs[r][k], pair.x, acc[r][j]);
        acc[r][j] = fmaf(inputs[r][k + 1], pair.y, acc[r][j]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float sum = acc[r][j];
#pragma unroll
      for (int delta = 8; delta; delta >>= 1) sum += __shfl_down(sum, delta, 16);
      if (lane == 0) {
        const int idx = r * C + n + j;
        if (group == 3) {
          const float value = __half2float(v[idx]);
          const float gate = 1.f / (1.f + expf(-(__half2float(v0[n + j]) + sum)));
          sum = value + (__half2float(first[idx]) - value) * gate;
        }
        out[idx] = __float2half_rn(sum);
      }
    }
  }
}

}  // namespace

void rwkv7_v3a_linear_f16_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight, half* y) {
  if (M == 0 || N == 0 || K == 0) return;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  hipblasHandle_t handle = blas_handle(stream, "linear_f16 hipblasSetStream");
  // Row-major y[M,N] = x[M,K] @ weight[K,N] is column-major
  // y^T[N,M] = weight^T[N,K] @ x^T[K,M].
  check_hipblas(hipblasGemmEx(
      handle,
      HIPBLAS_OP_N,
      HIPBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight,
      HIP_R_16F,
      N,
      x,
      HIP_R_16F,
      K,
      &beta,
      y,
      HIP_R_16F,
      N,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT),
      "linear_f16 hipblasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig, half* y) {
  if (M == 0 || N == 0 || K == 0) return;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  hipblasHandle_t handle = blas_handle(stream, "linear_f16_orig hipblasSetStream");
  // weight_orig is row-major [N,K], i.e. column-major [K,N].
  // y[M,N] = x[M,K] @ weight_orig[N,K]^T.
  check_hipblas(hipblasGemmEx(
      handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight_orig,
      HIP_R_16F,
      K,
      x,
      HIP_R_16F,
      K,
      &beta,
      y,
      HIP_R_16F,
      N,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT),
      "linear_f16_orig hipblasGemmEx");
}

void rwkv7_v3a_linear_f16_orig_f32out_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, float* y_f32) {
  if (M == 0 || N == 0 || K == 0) return;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto& handles = thread_blas_handles();
  const ThreadBlasHandles::F32OutPlanKey key(M, K, N, workspace_bytes);
  auto it = handles.f32out_plans.find(key);
  if (it == handles.f32out_plans.end()) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    const bool capturing =
        hipStreamIsCapturing(stream, &capture) == hipSuccess &&
        capture != hipStreamCaptureStatusNone;
    if (!capturing) {
      if (!handles.lt) {
        (void)hipblasLtCreate(&handles.lt);
      }
      if (handles.lt) {
        auto desc = std::make_unique<LtDescriptors>();
        const hipblasOperation_t transa = HIPBLAS_OP_T;
        const hipblasOperation_t transb = HIPBLAS_OP_N;
        bool ok =
            hipblasLtMatmulDescCreate(&desc->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(desc->op, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(desc->op, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&desc->a, HIP_R_16F, K, N, K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&desc->b, HIP_R_16F, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&desc->c, HIP_R_32F, N, M, N) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceCreate(&desc->pref) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceSetAttribute(
                desc->pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &workspace_bytes, sizeof(workspace_bytes)) == HIPBLAS_STATUS_SUCCESS;
        if (ok) {
          hipblasLtMatmulHeuristicResult_t heuristics[16]{};
          int returned = 0;
          if (hipblasLtMatmulAlgoGetHeuristic(
                  handles.lt, desc->op, desc->a, desc->b, desc->c, desc->c,
                  desc->pref, 16, heuristics, &returned) == HIPBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < returned; ++i) {
              if (heuristics[i].state == HIPBLAS_STATUS_SUCCESS &&
                  heuristics[i].workspaceSize <= workspace_bytes) {
                desc->algo = heuristics[i].algo;
                it = handles.f32out_plans.emplace(key, std::move(desc)).first;
                break;
              }
            }
          }
        }
      }
    }
  }
  if (it != handles.f32out_plans.end() && it->second && handles.lt) {
    const auto& desc = *it->second;
    if (hipblasLtMatmul(
            handles.lt, desc.op, &alpha, weight_orig, desc.a, x, desc.b,
            &beta, y_f32, desc.c, y_f32, desc.c, &desc.algo,
            workspace, workspace_bytes, stream) == HIPBLAS_STATUS_SUCCESS) {
      return;
    }
  }
  hipblasHandle_t handle = blas_handle(stream, "linear_f16_orig_f32out hipblasSetStream");
  check_hipblas(hipblasGemmEx(
      handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      weight_orig,
      HIP_R_16F,
      K,
      x,
      HIP_R_16F,
      K,
      &beta,
      y_f32,
      HIP_R_32F,
      N,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT),
      "linear_f16_orig_f32out hipblasGemmEx");
}

void rwkv7_v3a_linear_wave64_f16_launch(
    hipStream_t stream, int M, int K, int N, const half* x, const half* weight, half* y,
    const rwkv7_server::modeling::ProjectionAdapter* adapter) {
  if ((M != 1 && M != 2) || K % 8 != 0)
    throw std::invalid_argument("wave64 linear requires one or two rows and K divisible by eight");
  const rwkv7_server::modeling::ProjectionAdapter e =
      adapter ? *adapter : rwkv7_server::modeling::ProjectionAdapter{};
  const int blocks = (N + 3) / 4;
  if (e.latent) {
    linear_wave64_f16_kernel<1, true><<<blocks + e.max_rank, 256, 0, stream>>>(K, x, weight, N, y, e);
    return;
  }
  if (M == 1)
    linear_wave64_f16_kernel<1><<<blocks, 256, 0, stream>>>(K, x, weight, N, y, e);
  else
    linear_wave64_f16_kernel<2><<<blocks, 256, 0, stream>>>(K, x, weight, N, y, e);
}

void rwkv7_v3a_linear_f16_orig_lt_cfg_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, int algo_index, half* y, bool transpose_weight) {
  if (M == 0 || N == 0 || K == 0) return;

  try {
    auto& handles = thread_blas_handles();
    const auto key = std::make_tuple(M, K, N, workspace_bytes, algo_index, transpose_weight);
    auto plan = handles.plans.find(key);
    if (plan == handles.plans.end()) {
      // Lt initialization can allocate GPU memory. A cold capture, including
      // the autotune-disabled path, must use the ordinary BLAS fallback.
      hipStreamCaptureStatus status;
      if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
          status != hipStreamCaptureStatusNone) {
        if (transpose_weight)
          return rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
        return rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight_orig, y);
      }
      if (!handles.lt) check_hipblas(hipblasLtCreate(&handles.lt), "hipblasLtCreate");
      auto descriptor = std::make_unique<LtDescriptors>();
      auto& desc = *descriptor;
      check_hipblas(hipblasLtMatmulDescCreate(&desc.op, HIPBLAS_COMPUTE_32F, HIP_R_32F), "linear_f16_orig_lt desc");
      const hipblasOperation_t transa = transpose_weight ? HIPBLAS_OP_T : HIPBLAS_OP_N;
      const hipblasOperation_t transb = HIPBLAS_OP_N;
      check_hipblas(hipblasLtMatmulDescSetAttribute(desc.op, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)), "linear_f16_orig_lt transa");
      check_hipblas(hipblasLtMatmulDescSetAttribute(desc.op, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)), "linear_f16_orig_lt transb");
      check_hipblas(hipblasLtMatrixLayoutCreate(&desc.a, HIP_R_16F, transpose_weight ? K : N,
                                                  transpose_weight ? N : K, transpose_weight ? K : N), "linear_f16_orig_lt a layout");
      check_hipblas(hipblasLtMatrixLayoutCreate(&desc.b, HIP_R_16F, K, M, K), "linear_f16_orig_lt b layout");
      check_hipblas(hipblasLtMatrixLayoutCreate(&desc.c, HIP_R_16F, N, M, N), "linear_f16_orig_lt c layout");
      check_hipblas(hipblasLtMatmulPreferenceCreate(&desc.pref), "linear_f16_orig_lt preference");
      check_hipblas(hipblasLtMatmulPreferenceSetAttribute(desc.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)),
                   "linear_f16_orig_lt workspace");

      hipblasLtMatmulHeuristicResult_t heuristics[64];
      int returned = 0;
      check_hipblas(hipblasLtMatmulAlgoGetHeuristic(
          handles.lt, desc.op, desc.a, desc.b, desc.c, desc.c, desc.pref,
          64, heuristics, &returned), "linear_f16_orig_lt heuristic");
      if (returned <= 0) {
        throw BlasError("linear_f16_orig_lt found no algorithm", HIPBLAS_STATUS_NOT_SUPPORTED);
      }
      const int selected_algo = (algo_index >= 0 && algo_index < returned) ? algo_index : 0;

      const auto& candidate = heuristics[selected_algo];
      check_hipblas(candidate.state, "linear_f16_orig_lt candidate");
      if (candidate.workspaceSize > workspace_bytes || (candidate.workspaceSize && !workspace))
        throw BlasError("linear_f16_orig_lt workspace", HIPBLAS_STATUS_NOT_SUPPORTED);

      desc.algo = candidate.algo;
      if (handles.plans.size() >= 128) handles.plans.clear();
      plan = handles.plans.emplace(key, std::move(descriptor)).first;
    }
    const auto& desc = *plan->second;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_hipblas(hipblasLtMatmul(
        handles.lt,
        desc.op,
        &alpha,
        weight_orig,
        desc.a,
        x,
        desc.b,
        &beta,
        y,
        desc.c,
        y,
        desc.c,
        &desc.algo,
        workspace,
        workspace_bytes,
        stream),
        "linear_f16_orig_lt matmul");
  } catch (const BlasError& lt_error) {
    // Both implementations overwrite y (beta=0) on the caller's stream.
    static thread_local bool reported = false;
    if (!reported) {
      std::fprintf(stderr, "%s; retrying GEMM M=%d K=%d N=%d algo_index=%d workspace=%zu\n",
                   lt_error.what(), M, K, N, algo_index, workspace_bytes);
      reported = true;
    }
    try {
      if (transpose_weight)
        rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
      else
        rwkv7_v3a_linear_f16_launch(stream, M, K, N, x, weight_orig, y);
    } catch (const BlasError& gemm_error) {
      throw std::runtime_error(std::string(lt_error.what()) + "; fallback " + gemm_error.what() +
                               " (M=" + std::to_string(M) + " K=" + std::to_string(K) +
                               " N=" + std::to_string(N) + ")");
    }
  }
}

void rwkv7_v3a_linear_f16_orig_tuned_launch(
    hipStream_t stream, int M, int K, int N,
    const half* x, const half* weight_orig,
    void* workspace, std::size_t workspace_bytes, half* y) {
  if (M == 0 || N == 0 || K == 0) return;
  auto& handles = thread_blas_handles();
  const std::size_t ws_cap = workspace ? workspace_bytes : 0;
  const auto key = std::make_tuple(M, K, N, ws_cap);
  auto it = handles.tuned.find(key);
  if (it == handles.tuned.end()) {
    // Capture can replay an existing plan, but a cold miss must not time
    // kernels, initialize Lt or read the disk cache on the capturing stream.
    hipStreamCaptureStatus status;
    if ((M > 64 && M % 64 != 0) ||
        hipStreamIsCapturing(stream, &status) != hipSuccess ||
        status != hipStreamCaptureStatusNone ||
        (!handles.lt && hipblasLtCreate(&handles.lt) != HIPBLAS_STATUS_SUCCESS)) {
      rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
      return;
    }
    const auto lt = handles.lt;
    auto plan_ptr = std::make_unique<TunedFp16Plan>();
    auto& plan = *plan_ptr;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const hipblasOperation_t transa = HIPBLAS_OP_T;
    const hipblasOperation_t transb = HIPBLAS_OP_N;

    bool desc_ok =
        hipblasLtMatmulDescCreate(&plan.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&plan.a, HIP_R_16F, K, N, K) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&plan.b, HIP_R_16F, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&plan.c, HIP_R_16F, N, M, N) == HIPBLAS_STATUS_SUCCESS;

    const rwkv_hip_gemm_cache::Key cache_key{2u, M, N, K, K, K, 1u};
    bool restored = false;
    if (desc_ok) {
      restored = rwkv_hip_gemm_cache::lookup_and_restore(
          lt, cache_key, plan.op, &alpha, plan.a, plan.b, &beta, plan.c,
          ws_cap, plan.algo, plan.use_rocblas);
      if (restored) {
        plan.valid = true;
      }
    }

    if (desc_ok && !restored) {
      hipblasLtMatmulPreference_t pref = nullptr;
      hipblasLtMatmulHeuristicResult_t res[16]{};
      int found = 0;
      if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulPreferenceSetAttribute(
              pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap)) == HIPBLAS_STATUS_SUCCESS &&
          hipblasLtMatmulAlgoGetHeuristic(
              lt, plan.op, plan.a, plan.b, plan.c, plan.c, pref, 16, res, &found) == HIPBLAS_STATUS_SUCCESS &&
          found > 0) {
        float best_ms = 1e30f;
        int best_cand = -1;
        bool pick_rocblas = false;
        hipEvent_t e0 = nullptr, e1 = nullptr;
        if (hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess) {
          // Never persist a candidate if a launch or timing operation failed.
          auto measure = [&](auto launch, int index) {
            if (launch() != HIPBLAS_STATUS_SUCCESS ||
                hipEventRecord(e0, stream) != hipSuccess) return;
            for (int repeat = 0; repeat < 5; ++repeat) {
              if (launch() != HIPBLAS_STATUS_SUCCESS) return;
            }
            float ms = 0;
            if (hipEventRecord(e1, stream) == hipSuccess &&
                hipEventSynchronize(e1) == hipSuccess &&
                hipEventElapsedTime(&ms, e0, e1) == hipSuccess && ms < best_ms) {
              best_ms = ms;
              best_cand = index;
              pick_rocblas = index < 0;
            }
          };
          hipblasHandle_t bh = blas_handle(stream, "linear_f16_orig_tuned hipblasSetStream");
          measure([&] {
            return hipblasGemmEx(bh, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, &alpha,
                                 weight_orig, HIP_R_16F, K, x, HIP_R_16F, K, &beta,
                                 y, HIP_R_16F, N, HIPBLAS_COMPUTE_32F,
                                 HIPBLAS_GEMM_DEFAULT);
          }, -1);
          for (int cand = 0; cand < found; ++cand) {
            if (res[cand].state != HIPBLAS_STATUS_SUCCESS ||
                res[cand].workspaceSize > ws_cap) continue;
            measure([&] {
              return hipblasLtMatmul(lt, plan.op, &alpha, weight_orig, plan.a, x,
                                     plan.b, &beta, y, plan.c, y, plan.c,
                                     &res[cand].algo, workspace, ws_cap, stream);
            }, cand);
          }
        }
        if (e0) (void)hipEventDestroy(e0);
        if (e1) (void)hipEventDestroy(e1);
        if (best_cand >= 0 || pick_rocblas) {
          if (best_cand >= 0) plan.algo = res[best_cand].algo;
          plan.use_rocblas = pick_rocblas;
          plan.valid = true;
          rwkv_hip_gemm_cache::insert(
              lt, cache_key, plan.algo, plan.use_rocblas, best_ms / 5.0f);
        }
      }
      if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
    }

    if (handles.tuned.size() >= 512) handles.tuned.clear();
    it = handles.tuned.emplace(key, std::move(plan_ptr)).first;
  }

  const auto& plan = *it->second;
  if (plan.valid && !plan.use_rocblas) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (hipblasLtMatmul(handles.lt, plan.op, &alpha, weight_orig, plan.a, x, plan.b,
                        &beta, y, plan.c, y, plan.c, &plan.algo,
                        workspace, ws_cap, stream) == HIPBLAS_STATUS_SUCCESS) {
      return;
    }
  }
  rwkv7_v3a_linear_f16_orig_launch(stream, M, K, N, x, weight_orig, y);
}

void rwkv7_v3a_linear_wag_rank_in_f16_launch(
    hipStream_t stream, int M, int K, int Rw, int Ra, int Rg,
    const half* xw, const half* xa, const half* xg,
    const half* w1_t, const half* a1_t, const half* g1_t,
    half* w1, half* a1, half* g1, const PointCorrections* point) {
  const int Rmax = std::max(Rw, std::max(Ra, Rg));
  linear_wagv_rank_in_hip_kernel<3, 256, false>
      <<<dim3(point ? std::max(Rmax, int(ceil_div(K, 64))) : Rmax, M, point ? 6 : 3), 256, 0, stream>>>(
          M, K, Rw, Ra, Rg, 0, Rmax, xw, xa, xg, nullptr,
          w1_t, a1_t, g1_t, nullptr, w1, a1, g1, nullptr, point ? *point : PointCorrections{});
}

void rwkv7_v3a_linear_wagv_rank_in_f16_launch(
    hipStream_t stream, int M, int K, int Rw, int Ra, int Rg, int Rv,
    const half* xw, const half* xa, const half* xg, const half* xv,
    const half* w1_t, const half* a1_t, const half* g1_t, const half* v1_t,
    half* w1, half* a1, half* g1, half* v1, const PointCorrections* point, bool verify4) {
  const int Rmax = std::max(std::max(Rw, Ra), std::max(Rg, Rv));
  if (verify4 && M == 4 && K == 4096 && !point) {
    linear_wagv_rank_in_hip_kernel<4, 256, true><<<dim3(Rmax, 1, 4), 256, 0, stream>>>(
        M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv,
        w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1, {});
    return;
  }
  linear_wagv_rank_in_hip_kernel<4, 256, false>
      <<<dim3(point ? std::max(Rmax, int(ceil_div(K, 64))) : Rmax, M, point ? 7 : 4), 256, 0, stream>>>(
          M, K, Rw, Ra, Rg, Rv, Rmax, xw, xa, xg, xv,
          w1_t, a1_t, g1_t, v1_t, w1, a1, g1, v1, point ? *point : PointCorrections{});
}

void rwkv7_v3a_linear_wag_rank_out_f16_launch(
    hipStream_t stream, int M, int C, int Kw, int Ka, int Kg,
    const half* w1, const half* a1, const half* g1,
    const half* w2_t, const half* a2_t, const half* g2_t,
    half* w, half* a, half* g) {
  linear_wagv_rank_out_fallback_kernel<3, 128, 1, 4, 2><<<dim3(ceil_div(C, 4), M, 3), 128, 0, stream>>>(
      M, C, Kw, Ka, Kg, 0, w1, a1, g1, nullptr, w2_t, a2_t, g2_t, nullptr,
      nullptr, nullptr, nullptr, w, a, g, nullptr);
}

void rwkv7_v3a_linear_wagv_rank_out_f16_launch(
    hipStream_t stream, int M, int C, int Kw, int Ka, int Kg, int Kv,
    const half* w1, const half* a1, const half* g1, const half* v1,
    const half* w2_t, const half* a2_t, const half* g2_t, const half* v2_t,
    const half* v, const half* v_first, const half* v0,
    half* w, half* a, half* g, half* v_out, bool wave64) {
  if (wave64 && M == 4 && C == 4096 && (Kw | Ka | Kg | Kv) % 32 == 0 &&
      std::max({Kw, Ka, Kg, Kv}) <= 512) {
    verify_rank_out<<<dim3(128, 1, 4), 256, 0, stream>>>(
        Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
    return;
  }
  linear_wagv_rank_out_fallback_kernel<4, 128, 1, 4, 2><<<dim3(ceil_div(C, 4), M, 4), 128, 0, stream>>>(
      M, C, Kw, Ka, Kg, Kv, w1, a1, g1, v1, w2_t, a2_t, g2_t, v2_t, v, v_first, v0, w, a, g, v_out);
}

void rwkv7_batched_linear_f16_launch(hipStream_t stream, int batches, int M, int K, int N,
                                     const half* x, const half* weight, bool transpose, half* y) {
  const float alpha = 1.f, beta = 0.f;
  auto handle = blas_handle(stream, "batched linear stream");
  check_hipblas(hipblasGemmStridedBatchedEx(
      handle, transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K,
      &alpha, weight, HIP_R_16F, transpose ? K : N, int64_t(K) * N,
      x, HIP_R_16F, K, int64_t(M) * K,
      &beta, y, HIP_R_16F, N, int64_t(M) * N, batches,
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "batched linear");
}

// Split a four-token NK projection into independent column groups.
// All groups read the same X and write disjoint slices of each output row.
void rwkv7_mtp_linear4_launch(hipStream_t stream, int N, const half* x, const half* weight, half* y) {
  constexpr int K = 4096;
  const int groups = N == 16384 ? 8 : 16;
  const int width = N / groups;
  const float alpha = 1.f, beta = 0.f;
  auto handle = blas_handle(stream, "MTP linear stream");
  check_hipblas(hipblasGemmStridedBatchedEx(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, width, 4, K,
      &alpha, weight, HIP_R_16F, K, int64_t(K) * width,
      x, HIP_R_16F, K, 0,
      &beta, y, HIP_R_16F, N, width, groups,
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "MTP four-row projection");
}
