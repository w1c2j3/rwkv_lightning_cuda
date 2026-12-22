#include "adapter_table.hpp"
#include "rwkv/modeling/forward_common.hpp"
#include "rwkv_asym_a16.cuh"
#include "forward.hpp"
#include "mtp_config.hpp"
#include "linear.hpp"
#include "rwkv7_fast_v4_kernels.cuh"
#include <array>

namespace rwkv7_server::modeling {

namespace {

struct BackendProfile {
  struct Event {
    std::string name;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
  };

  explicit BackendProfile(bool enabled_) : enabled(enabled_) {}

  int begin(cudaStream_t stream, const char* name) {
    if (!enabled) return -1;
    Event event;
    event.name = name;
    check_cuda(cudaEventCreate(&event.start), "create profile start event");
    check_cuda(cudaEventCreate(&event.stop), "create profile stop event");
    check_cuda(cudaEventRecord(event.start, stream), "record profile start event");
    events.push_back(std::move(event));
    return static_cast<int>(events.size() - 1);
  }

  void end(cudaStream_t stream, int index) {
    if (index < 0) return;
    check_cuda(cudaEventRecord(events[static_cast<std::size_t>(index)].stop, stream), "record profile stop event");
  }

  void report() {
    if (!enabled) return;
    std::unordered_map<std::string, double> totals;
    for (auto& event : events) {
      float elapsed = 0.0f;
      check_cuda(cudaEventElapsedTime(&elapsed, event.start, event.stop), "profile event elapsed");
      totals[event.name] += elapsed;
      cudaEventDestroy(event.start);
      cudaEventDestroy(event.stop);
    }
    for (const auto& item : totals) {
      std::cout << "profile kernel=" << item.first << " ms=" << item.second << "\n";
    }
    events.clear();
  }

  bool enabled = false;
  std::vector<Event> events;
};

struct DecodeGraphKey {
  std::uint64_t generation = 0;
  const void* head_data_ptr = nullptr;
  int B = 0;
  int T = 0;
  int S = 0;
  bool use_wkv32 = false;
  std::string cmix_sparse;
  const void* x0_p = nullptr;
  const void* shift_p = nullptr;
  const void* wkv_p = nullptr;
  const void* elapsed_p = nullptr;
  const void* lt_ws_p = nullptr;
  const void* out_p = nullptr;
  const void* tokens_p = nullptr;
  const void* slots_p = nullptr;
  const void* gpu_emb_p = nullptr;
  // Graph replay writes directly into these buffers, including on rejected drafts.
  VerifyOutputs verify{};

  bool operator==(const DecodeGraphKey& o) const {
    return generation == o.generation &&
           head_data_ptr == o.head_data_ptr &&
           B == o.B && T == o.T && S == o.S && use_wkv32 == o.use_wkv32 &&
           x0_p == o.x0_p && shift_p == o.shift_p && wkv_p == o.wkv_p &&
           elapsed_p == o.elapsed_p && lt_ws_p == o.lt_ws_p &&
           out_p == o.out_p && tokens_p == o.tokens_p &&
           slots_p == o.slots_p && gpu_emb_p == o.gpu_emb_p &&
           verify.features == o.verify.features && verify.shifts == o.verify.shifts &&
           verify.wkv == o.verify.wkv && cmix_sparse == o.cmix_sparse;
  }
};

struct DecodeGraphKeyHash {
  std::size_t operator()(const DecodeGraphKey& k) const {
    std::size_t h = std::hash<std::uint64_t>{}(k.generation);
    auto mix = [&](std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(reinterpret_cast<std::size_t>(k.head_data_ptr));
    mix(static_cast<std::size_t>(k.B));
    mix(static_cast<std::size_t>(k.T));
    mix(static_cast<std::size_t>(k.S));
    mix(static_cast<std::size_t>(k.use_wkv32));
    mix(std::hash<std::string>{}(k.cmix_sparse));
    mix(reinterpret_cast<std::size_t>(k.x0_p));
    mix(reinterpret_cast<std::size_t>(k.shift_p));
    mix(reinterpret_cast<std::size_t>(k.wkv_p));
    mix(reinterpret_cast<std::size_t>(k.elapsed_p));
    mix(reinterpret_cast<std::size_t>(k.lt_ws_p));
    mix(reinterpret_cast<std::size_t>(k.out_p));
    mix(reinterpret_cast<std::size_t>(k.tokens_p));
    mix(reinterpret_cast<std::size_t>(k.slots_p));
    mix(reinterpret_cast<std::size_t>(k.gpu_emb_p));
    if (k.verify.features) {
      mix(reinterpret_cast<std::size_t>(k.verify.features));
      mix(reinterpret_cast<std::size_t>(k.verify.shifts));
      mix(reinterpret_cast<std::size_t>(k.verify.wkv));
    }
    return h;
  }
};

bool cuda_graphs_enabled() {
  return env_flag_default_on("RWKV_CUDA_GRAPH");
}

bool prefill_graphs_enabled() {
  return env_flag_default_on("RWKV_PREFILL_GRAPH");
}

bool allow_3way_rkv() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_W8A16_3WAY_M1");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    const char* env2 = std::getenv("RWKV_W8A16_3WAY");
    if (env2 && env2[0] == '0' && env2[1] == '\0') return false;
    return true;
  }();
  return enabled;
}

bool allow_wkv_fused_one() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_WKV_FUSED_ONE");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool allow_wkv_fused_seq() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_WKV_FUSED_SEQ");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool allow_sparse_2560() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_CMIX_SPARSE_2560");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool allow_fuse_relu2() {
  static const bool enabled = []() {
    const char* env = std::getenv("RWKV_W8A16_FUSE_RELU2");
    return !(env && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

W8BLayout tensor_w8_layout(const GpuTensor* tensor) {
  if (tensor->i8_packed) return W8BLayout::PackedNK;
  return tensor->i8_transposed ? W8BLayout::KN : W8BLayout::NK;
}

using CudaGraphCache = GraphCache<DecodeGraphKey, DecodeGraphKeyHash>;

struct ForwardResources {
  // Dedicated arenas + metadata buffers isolate T=1 decode (dense & indexed),
  // T>1 prefill/verify, and hybrid varlen so prefill/varlen high-water growth
  // never relocates decode pointers or invalidates captured decode CUDA Graphs.
  HalfArena decode_arena;
  HalfArena prefill_arena;
  HalfArena varlen_arena;
  PinnedHostBuffer host_x;
  DeviceBuffer<float> adapter_latent;
  DeviceBuffer<rwkv7_miss::Linear> uniform_table;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  const rwkv7_miss::GpuLease* uniform_lease = nullptr;
  const half* uniform_data = nullptr;
  float uniform_scale = 0.0f;
  std::string uniform_version;
  DeviceBuffer<unsigned char> lt_workspace;
  DeviceBuffer<int32_t> d_decode_meta;    // [tokens(B), slots(B)] contiguous
  DeviceBuffer<int32_t> d_prefill_tokens; // [tokens(rows)] for T>1 prefill
  DeviceBuffer<int32_t> d_varlen_meta;    // single contiguous varlen int32 staging buffer
  PinnedHostBuffer host_meta[2];
  int meta_slot = 0;
  cudaStream_t stream = nullptr;
  CudaGraphCache decode_graphs;
  CudaGraphCache prefill_graphs;
  CudaGraphCache indexed_decode_graphs;

  ~ForwardResources() {
    decode_graphs.clear();
    prefill_graphs.clear();
    indexed_decode_graphs.clear();
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
  }

  void ensure_stream() {
    if (stream == nullptr) {
      check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create backend stream");
    }
  }
};

// Single-adapter forwards (prefill) use the same kernels with every row on
// slot 0. The device table is cached in the workspace and keyed by the lease
// identity, never by an owning pointer, so it does not pin GPU residency.
void refresh_uniform_table(ForwardResources& res, const rwkv7_miss::GpuLease& lease, float scale,
                           const ModelDims& dims, cudaStream_t stream) {
  if (res.uniform_lease == &lease && res.uniform_data == lease.data.p &&
      res.uniform_scale == scale && res.uniform_version == lease.version)
    return;
  std::vector<rwkv7_miss::Linear> table;
  build_adapter_table({{&lease, scale}}, dims, table, res.uniform_present, res.uniform_max_rank);
  res.uniform_table.resize(table.size(), "uniform adapter table");
  check_cuda(cudaMemcpyAsync(res.uniform_table.p, table.data(), table.size() * sizeof(rwkv7_miss::Linear),
                             cudaMemcpyHostToDevice, stream), "upload uniform adapter table");
  check_cuda(cudaStreamSynchronize(stream), "sync uniform adapter table");
  res.uniform_lease = &lease;
  res.uniform_data = lease.data.p;
  res.uniform_scale = scale;
  res.uniform_version = lease.version;
}

std::shared_ptr<ForwardResources> ensure_workspace(DeviceLogits& out) {
  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardResources>();
  }
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  resources->lt_workspace.resize(static_cast<std::size_t>(128) << 20, "alloc backend cublasLt workspace");
  return resources;
}

struct ForwardBodyContext {
  ForwardMode mode = ForwardMode::Dense;
  const CudaWeights* weights = nullptr;
  const PathConfig* path = nullptr;
  ForwardResources* resources = nullptr;
  GenerationState* state = nullptr;
  DeviceLogits* out = nullptr;
  BackendProfile* profiler = nullptr;
  const ArenaBuffers* buf = nullptr;
  cudaStream_t stream = nullptr;
  int B = 0;
  int T = 0;
  int rows = 0;
  int output_rows = 0;
  int S = 0;
  bool use_wkv32 = false;
  const std::string* cmix_sparse = nullptr;
  bool use_gpu_emb = false;
  const int32_t* d_tokens = nullptr;
  const int32_t* d_slots = nullptr;
  const RowAdapters* row_adapters = nullptr;
  bool packed_adapters = false;
  const rwkv7_miss::GpuLease* uniform_adapter = nullptr;
  const ForwardEmbedInput* embed_in = nullptr;
  const VerifyOutputs* verify = nullptr;
  // Varlen metadata (only read when mode == ForwardMode::Varlen)
  int total_tokens = 0;
  int num_seqs = 0;
  int num_decode_seqs = 0;
  int max_prefill_len = 0;
  int num_outputs = 0;
  const int32_t* d_cu_seqlens = nullptr;
  const int32_t* d_token_prev_slot = nullptr;
  const int32_t* d_seq_last_tok = nullptr;
  const int32_t* d_output_tok_indices = nullptr;
  const int32_t* d_output_slots = nullptr;
};

void enqueue_forward_body_shared(const ForwardBodyContext& ctx, bool capturing) {
  const CudaWeights& weights = *ctx.weights;
  const auto& dims = weights.dims;
  const PathConfig& path = *ctx.path;
  ForwardResources& resources = *ctx.resources;
  GenerationState& state = *ctx.state;
  DeviceLogits& out = *ctx.out;
  BackendProfile& profiler = *ctx.profiler;
  const ArenaBuffers& buf = *ctx.buf;
  cudaStream_t stream = ctx.stream;
  DeviceBuffer<unsigned char>& lt_workspace = resources.lt_workspace;

  const int B = ctx.B;
  const int T = ctx.T;
  const int rows = ctx.rows;
  const int output_rows = ctx.output_rows;
  const int S = ctx.S;
  const int C = dims.channels;
  const int H = dims.heads;
  const int N = dims.head_size;
  const int V = dims.vocab;
  const int F = dims.ffn;
  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;

  auto check_launch = [&](const char* what) {
    if (!capturing) check_cuda(cudaGetLastError(), what);
  };

  if (ctx.use_gpu_emb) {
    const int profile_emb = profiler.begin(stream, "emb_gather");
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, ctx.d_tokens,
        reinterpret_cast<const half*>(weights.gpu_emb_ln0_f16.p), buf.x0);
    profiler.end(stream, profile_emb);
    check_launch("launch backend emb gather");
  }

  const int profile_ln1 = profiler.begin(stream, "layer_norm_ln1");
  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, buf.x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), buf.xx0, kLnEps);
  profiler.end(stream, profile_ln1);

  half* x_cur = buf.x0;
  half* xx_cur = buf.xx0;
  half* x_next = buf.x1;
  half* xx_next = buf.xx1;
  bool pre_mix_ready = false;

  // Preserve the pre-refactor reduction order for indexed and varlen batches.
  // The fused single-token WKV path remains available by explicit opt-in.
  const bool dense = ctx.mode == ForwardMode::Dense;
  const bool use_3way_allowed = dense && allow_3way_rkv();
  const bool use_wkv_fused_one = allow_wkv_fused_one() &&
      (dense || std::getenv("RWKV_WKV_FUSED_ONE") != nullptr);
  const bool use_wkv_fused_seq = allow_wkv_fused_seq();
  const int sparse_min_c = allow_sparse_2560() ? 2560 : 4096;
  const bool use_fuse_relu2 = dense && allow_fuse_relu2();
  const int lr_limit = lowrank_rows_limit(C);

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    // relu2_input: `input` is the FFN pre-activation (sparse value kernels
    // square it internally), so the adapter must apply relu(x)^2 itself.
    const auto miss_add = [&](int target, const half* input, half* output, bool relu2_input = false) {
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      const int* row_slot = nullptr;
      const rwkv7_miss::Linear* table = nullptr;
      int max_rank = 0;
      if (ctx.packed_adapters) {
        if (!ctx.row_adapters->present[index]) return;
        row_slot = ctx.row_adapters->row_slot.p;
        table = ctx.row_adapters->table.p + index * ctx.row_adapters->slots;
        max_rank = ctx.row_adapters->max_rank;
      } else if (ctx.uniform_adapter) {
        if (!resources.uniform_present[index]) return;
        table = resources.uniform_table.p + index;  // one slot, all rows
        max_rank = resources.uniform_max_rank;
      } else {
        return;
      }
      const int in_features = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      resources.adapter_latent.resize(rwkv7_miss::forward_rows_scratch(rows, in_features, max_rank),
                                      "adapter latent");
      rwkv7_miss::forward_rows(stream, rows, in_features, out_features, max_rank, row_slot, table,
                               input, output, resources.adapter_latent.p, relu2_input);
    };

    const int Rw = static_cast<int>(w.att_w1_t->shape[0]);
    const int Ra = static_cast<int>(w.att_a1_t->shape[0]);
    const int Rg = static_cast<int>(w.att_g1_t->shape[0]);
    const int Rv = (layer == 0) ? 0 : static_cast<int>(w.att_v1_t->shape[0]);
    if (Rw > kLowrankMax || Ra > kLowrankMax || Rg > kLowrankMax || Rv > kLowrankMax) {
      throw std::runtime_error("lowrank exceeds arena max");
    }

    half* shift0 = state.shift.p + static_cast<std::size_t>(layer) * 2 * S * C;
    half* shift1 = shift0 + static_cast<std::size_t>(S) * C;
    half* layer_state16 = ctx.use_wkv32
        ? nullptr
        : (state.wkv_state.p + static_cast<std::size_t>(layer) * S * H * N * N);
    float* layer_state32 = ctx.use_wkv32
        ? (state.wkv_state32.p + static_cast<std::size_t>(layer) * S * H * N * N)
        : nullptr;

    if (ctx.verify && T > 1) {
      check_cuda(cudaMemcpyAsync(
                     ctx.verify->shifts + static_cast<std::size_t>(layer) * 2 * rows * C,
                     xx_cur, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                 "save MTP shift0");
    }

    if (!pre_mix_ready) {
      const int profile_tmix = profiler.begin(stream, "tmix_mix6");
      if (ctx.mode == ForwardMode::Dense) {
        rwkv7_tmix_mix6_launch(
            stream, B, T, C, xx_cur, shift0,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg);
      } else if (ctx.mode == ForwardMode::IndexedDecode) {
        rwkv7_tmix_mix6_indexed_launch(
            stream, B, C, xx_cur, shift0, ctx.d_slots,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg);
      } else {
        rwkv7_tmix_mix6_varlen_launch(
            stream, rows, ctx.num_seqs, C, xx_cur, shift0,
            ctx.d_token_prev_slot, ctx.d_seq_last_tok, ctx.d_slots,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg);
      }
      profiler.end(stream, profile_tmix);
    } else {
      pre_mix_ready = false;
    }

    const bool use_3way_rkv =
        use_3way_allowed && !ctx.packed_adapters && !ctx.uniform_adapter &&
        w.att_receptance_w->is_int8() && w.att_receptance_w->i8_packed &&
        w.att_key_w->is_int8() && w.att_key_w->i8_packed &&
        w.att_value_w->is_int8() && w.att_value_w->i8_packed;
    if (use_3way_rkv) {
      const int profile_att_rkv = profiler.begin(stream, "att_rkv_3way");
      rwkv7_w8a16_linear_3way_launch(
          stream, rows, C, C,
          buf.xr, buf.xk, buf.xv,
          w.att_receptance_w->i8.p, w.att_key_w->i8.p, w.att_value_w->i8.p,
          reinterpret_cast<const half*>(w.att_receptance_w->scale.p),
          reinterpret_cast<const half*>(w.att_key_w->scale.p),
          reinterpret_cast<const half*>(w.att_value_w->scale.p),
          buf.r, buf.k, buf.v_base, lt_workspace.p, lt_workspace.n);
      profiler.end(stream, profile_att_rkv);
    } else {
      const int profile_att_receptance = profiler.begin(stream, "att_receptance");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.xr, w.att_receptance_w, lt_workspace.p, lt_workspace.n, buf.r);
      miss_add(0, buf.xr, buf.r);
      profiler.end(stream, profile_att_receptance);
      const int profile_att_key = profiler.begin(stream, "att_key");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.xk, w.att_key_w, lt_workspace.p, lt_workspace.n, buf.k);
      miss_add(1, buf.xk, buf.k);
      profiler.end(stream, profile_att_key);
      const int profile_att_value = profiler.begin(stream, "att_value");
      linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.xv, w.att_value_w, lt_workspace.p, lt_workspace.n, buf.v_base);
      miss_add(2, buf.xv, buf.v_base);
      profiler.end(stream, profile_att_value);
    }
    half* v_use = buf.v_base;
    bool v_done = false;

    const bool use_lr_mma =
        rows >= (dense ? 5 : 9) && C >= kLowrankFusedMinC && (C % 64 == 0) &&
        (Rw % 32 == 0) && (Ra % 32 == 0) && (Rg % 32 == 0) &&
        (layer == 0 || (Rv % 32 == 0)) &&
        rwkv7_v3a_lowrank_mma_supported();
    const bool use_lr_fused = use_lr_mma || (C >= kLowrankFusedMinC && rows <= lr_limit);
    const bool use_lr_lt =
        rows > 8 && rows <= 96 && rwkv7_v3a_lt_autotune_enabled() &&
        (use_lr_mma || (C >= kLowrankFusedMinC && rows > lr_limit));

    const int profile_att_lowrank = profiler.begin(stream, "att_lowrank");
    if (use_lr_lt) {
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rw, buf.xw, hp(w.att_w1_t), lt_workspace.p, lt_workspace.n, buf.w1);
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Ra, buf.xa, hp(w.att_a1_t), lt_workspace.p, lt_workspace.n, buf.a1);
      rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rg, buf.xg, hp(w.att_g1_t), lt_workspace.p, lt_workspace.n, buf.g1);
      if (layer != 0) {
        rwkv7_v3a_linear_f16_orig_lt_best_launch(stream, rows, C, Rv, buf.xv, hp(w.att_v1_t), lt_workspace.p, lt_workspace.n, buf.v1);
      }
    } else if (use_lr_fused && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.xw, buf.xa, buf.xg, buf.xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t),
          buf.w1, buf.a1, buf.g1, buf.v1);
    } else if (use_lr_fused) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.xw, buf.xa, buf.xg,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t),
          buf.w1, buf.a1, buf.g1);
    } else {
      linear_rank_in_launch(stream, rows, C, Rw, buf.xw, hp(w.att_w1), hp(w.att_w1_t), buf.w1);
      linear_rank_in_launch(stream, rows, C, Ra, buf.xa, hp(w.att_a1), hp(w.att_a1_t), buf.a1);
      linear_rank_in_launch(stream, rows, C, Rg, buf.xg, hp(w.att_g1), hp(w.att_g1_t), buf.g1);
    }
    profiler.end(stream, profile_att_lowrank);

    const int profile_att_lowrank_out = profiler.begin(stream, "att_lowrank_out");
    if (use_lr_fused && layer != 0) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.w1, buf.a1, buf.g1, buf.v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          buf.v_base, buf.v_first, hp(w.att_v0), buf.w12, buf.a12, buf.g, buf.v_out);
      v_use = buf.v_out;
      v_done = true;
    } else if (use_lr_fused) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.w1, buf.a1, buf.g1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), buf.w12, buf.a12, buf.g);
    } else {
      linear_rank_out_act_launch(stream, rows, Rw, C, buf.w1, hp(w.att_w2), hp(w.att_w2_t), 1, buf.w_raw, buf.w12);
      linear_rank_out_launch(stream, rows, Ra, C, buf.a1, hp(w.att_a2), hp(w.att_a2_t), buf.a12);
      linear_rank_out_act_launch(stream, rows, Rg, C, buf.g1, hp(w.att_g2), hp(w.att_g2_t), 2, buf.w_raw, buf.g);
    }

    if (layer == 0) {
      check_cuda(cudaMemcpyAsync(buf.v_first, buf.v_base, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                 "copy v_first");
    } else if (!v_done) {
      if (!use_lr_lt) {
        linear_rank_in_launch(stream, rows, C, Rv, buf.xv, hp(w.att_v1), hp(w.att_v1_t), buf.v1);
      }
      linear_rank_out_launch(stream, rows, Rv, C, buf.v1, hp(w.att_v2), hp(w.att_v2_t), buf.w_raw);
      rwkv7_tmix_vres_gate_launch(stream, B, T, C, buf.v_base, buf.v_first, hp(w.att_v0), buf.w_raw, buf.v_out);
      v_use = buf.v_out;
    }
    profiler.end(stream, profile_att_lowrank_out);

    const bool varlen_pure_decode_fused =
        ctx.mode == ForwardMode::Varlen &&
        use_wkv_fused_one && !ctx.use_wkv32 &&
        ctx.num_decode_seqs == ctx.num_seqs && rows == ctx.total_tokens;
    if (ctx.mode == ForwardMode::Dense && use_wkv_fused_one && T == 1 && !ctx.use_wkv32) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused");
      rwkv7_wkv_fp16_one_fused_launch(
          stream, B, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p, nullptr);
      profiler.end(stream, profile_wkv_fused);
    } else if (ctx.mode == ForwardMode::IndexedDecode && use_wkv_fused_one && !ctx.use_wkv32) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused");
      rwkv7_wkv_fp16_one_fused_launch(
          stream, B, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p, ctx.d_slots);
      profiler.end(stream, profile_wkv_fused);
    } else if (varlen_pure_decode_fused) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused");
      rwkv7_wkv_fp16_one_fused_launch(
          stream, ctx.num_decode_seqs, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p, ctx.d_slots);
      profiler.end(stream, profile_wkv_fused);
    } else if (ctx.mode == ForwardMode::Dense && T > 1 &&
               (ctx.verify || (use_wkv_fused_seq && !ctx.use_wkv32 && !rwkv7_wkv_fp16_uses_chunk_dplr(B, T, H)))) {
      const int profile_wkv_fused = profiler.begin(stream, "wkv_fused_seq");
      rwkv7_wkv_fp16_seq_fused_launch(
          stream, B, T, C, H, layer_state16,
          buf.r, buf.w12, hp(w.att_w0),
          buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          v_use, hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g,
          buf.y2, state.elapsed.p,
          ctx.verify ? ctx.verify->wkv + static_cast<std::size_t>(layer) * rows * C * N : nullptr);
      profiler.end(stream, profile_wkv_fused);
    } else {
      const int profile_kk_gate = profiler.begin(stream, "tmix_kk_a_gate");
      rwkv7_tmix_kk_a_gate_launch(
          stream, B, T, C, H, buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12, hp(w.att_k_a),
          buf.k2, buf.neg_kk, buf.kka);
      profiler.end(stream, profile_kk_gate);

      const int profile_wkv = profiler.begin(stream, "wkv");
      if (ctx.mode == ForwardMode::Dense) {
        if (ctx.use_wkv32) {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp32io16_launch(
              stream, B, T, C, H, 0, layer_state32, buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y);
        } else if (T <= 16 || use_wkv_fused_seq) {
          rwkv7_wkv_fp16_seq_w0_launch(
              stream, B, T, C, H, layer_state16, buf.r, buf.w12, hp(w.att_w0), buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        } else {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp16_seq_launch(
              stream, B, T, C, H, layer_state16, buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        }
      } else if (ctx.mode == ForwardMode::IndexedDecode) {
        if (ctx.use_wkv32) {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp32io16_indexed_launch(
              stream, B, C, H, layer_state32, ctx.d_slots,
              buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y);
        } else {
          rwkv7_wkv_fp16_one_w0_indexed_launch(
              stream, B, C, H, layer_state16, ctx.d_slots,
              buf.r, buf.w12, hp(w.att_w0), buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        }
      } else {
        if (ctx.use_wkv32) {
          rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
          rwkv7_wkv_fp32io16_varlen_launch(
              stream, ctx.num_seqs, ctx.num_decode_seqs, C, H, layer_state32,
              ctx.d_cu_seqlens, ctx.d_slots,
              buf.r, buf.w_raw, buf.k2, v_use, buf.neg_kk, buf.kka, buf.y);
        } else {
          rwkv7_wkv_fp16_varlen_w0_launch(
              stream, ctx.num_seqs, ctx.num_decode_seqs, ctx.max_prefill_len, C, H, layer_state16,
              ctx.d_cu_seqlens, ctx.d_slots,
              buf.r, buf.w12, hp(w.att_w0), buf.k2, v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
        }
      }
      profiler.end(stream, profile_wkv);

      const int profile_att_post = profiler.begin(stream, "tmix_lnx_rkvres_xg");
      rwkv7_tmix_lnx_rkvres_xg_launch(
          stream, B, T, C, H, buf.y, buf.r, buf.k2, v_use,
          hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g, buf.y2);
      profiler.end(stream, profile_att_post);
    }

    const int profile_att_output = profiler.begin(stream, "att_output");
    linear_orig_layout_launch(stream, path, LinearGroup::AttC2C, rows, C, C, buf.y2, w.att_output_w, lt_workspace.p, lt_workspace.n, buf.att_out);
    miss_add(3, buf.y2, buf.att_out);
    profiler.end(stream, profile_att_output);

    const int profile_ffn_mix = profiler.begin(stream, "ffn_mix");
    if (ctx.mode == ForwardMode::Dense && T == 1) {
      rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
          stream, rows, C, x_cur, buf.att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k),
          buf.x_after_att, buf.mixed, kLnEps);
    } else if (ctx.mode == ForwardMode::IndexedDecode) {
      rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
          stream, rows, C, x_cur, buf.att_out, shift1, ctx.d_slots,
          hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), buf.x_after_att, buf.mixed, kLnEps);
    } else if (ctx.mode == ForwardMode::Dense) {
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_cur, buf.att_out, hp(w.ln2_w), hp(w.ln2_b), buf.x_after_att, buf.ln2_out, kLnEps);
      if (ctx.verify) {
        check_cuda(cudaMemcpyAsync(
                       ctx.verify->shifts + (static_cast<std::size_t>(layer) * 2 + 1) * rows * C,
                       buf.ln2_out, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                   "save MTP shift1");
      }
      rwkv7_cmix_mix_launch(stream, B, T, C, buf.ln2_out, shift1, hp(w.ffn_x_k), buf.mixed);
    } else {
      rwkv7_v3a_add_layer_norm_f16_launch(
          stream, rows, C, x_cur, buf.att_out, hp(w.ln2_w), hp(w.ln2_b), buf.x_after_att, buf.ln2_out, kLnEps);
      rwkv7_cmix_mix_varlen_launch(
          stream, rows, ctx.num_seqs, C, buf.ln2_out, shift1,
          ctx.d_token_prev_slot, ctx.d_seq_last_tok, ctx.d_slots, hp(w.ffn_x_k), buf.mixed);
    }
    profiler.end(stream, profile_ffn_mix);

    const int layer_sparse_max_rows =
        layer < static_cast<int>(weights.cmix_sparse_max_rows_by_layer.size())
            ? weights.cmix_sparse_max_rows_by_layer[static_cast<std::size_t>(layer)]
            : weights.cmix_sparse_max_rows;
    CmixMode cmix_mode = w.ffn_value_w->is_asym() ? CmixMode::Dense : path.cmix;
    if (*ctx.cmix_sparse != "off" && cmix_mode == CmixMode::Dense &&
        w.ffn_value_w->is_int8() && C >= sparse_min_c && rows <= layer_sparse_max_rows) {
      cmix_mode = CmixMode::NoFcRows2;
    }

    const bool fuse_ffn_key_relu2 =
        use_fuse_relu2 && cmix_mode == CmixMode::Dense &&
        !weights.cmix_stats.enabled && !ctx.packed_adapters && !ctx.uniform_adapter &&
        w.ffn_key_w->is_int8();
    const int profile_ffn_key = profiler.begin(stream, "ffn_key");
    if (fuse_ffn_key_relu2) {
      rwkv7_w8a16_linear_relu2_launch(
          stream, rows, C, F, buf.mixed, w.ffn_key_w->i8.p,
          reinterpret_cast<const half*>(w.ffn_key_w->scale.p),
          tensor_w8_layout(w.ffn_key_w),
          buf.hid, lt_workspace.p, lt_workspace.n);
    } else {
      linear_orig_layout_launch(stream, path, LinearGroup::FfnKey, rows, C, F, buf.mixed, w.ffn_key_w, lt_workspace.p, lt_workspace.n, buf.hid);
      miss_add(4, buf.mixed, buf.hid);
    }
    profiler.end(stream, profile_ffn_key);

    if (ctx.mode == ForwardMode::Dense && weights.cmix_stats.enabled && T == 1) {
      rwkv7_cmix_stats_relu2_launch(
          stream, rows, F, buf.hid, weights.cmix_stats.nonzero.p + layer,
          weights.cmix_stats.total.p + layer, weights.cmix_stats.max_bits.p + layer);
    }

    const int profile_ffn_value = profiler.begin(stream, "ffn_value");
    if (cmix_mode == CmixMode::NoFcOne) {
      if (w.ffn_value_w->is_int8()) {
        rwkv7_cmix_sparse_down_relu_one_i8_launch(
            stream, C, F, buf.hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p), buf.cmix_out);
      } else {
        rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
      }
    } else if (cmix_mode == CmixMode::NoFcRows2) {
      if (rows >= 8) {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_t512_i8_launch(
              stream, B, T, C, F, buf.hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), buf.cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_t512_launch(stream, B, T, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
        }
      } else {
        if (w.ffn_value_w->is_int8()) {
          rwkv7_cmix_sparse_down_relu_rows_i8_launch(
              stream, B, T, C, F, buf.hid, w.ffn_value_w->i8.p,
              reinterpret_cast<const half*>(w.ffn_value_w->scale.p), buf.cmix_out);
        } else {
          rwkv7_cmix_sparse_down_relu_rows_launch(stream, B, T, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
        }
      }
    } else {
      if (!fuse_ffn_key_relu2) {
        rwkv7_relu_square_launch(stream, buf.hid, buf.hid, static_cast<long long>(rows) * F);
      }
      if (w.ffn_value_w->is_int8()) {
        rwkv7_w8a16_linear_launch(
            stream, rows, F, C, buf.hid, w.ffn_value_w->i8.p,
            reinterpret_cast<const half*>(w.ffn_value_w->scale.p),
            tensor_w8_layout(w.ffn_value_w),
            buf.cmix_out, lt_workspace.p, lt_workspace.n);
      } else if (w.ffn_value_w->is_asym()) {
        rwkv7_asym_linear_launch(
            stream, rows, F, C, buf.hid, w.ffn_value_w->planes.p,
            reinterpret_cast<const half2*>(w.ffn_value_w->scale.p), buf.cmix_out,
            w.ffn_value_w->quant_bits, lt_workspace.p, lt_workspace.n);
      } else if (rows >= 48 && rwkv7_v3a_lt_autotune_enabled()) {
        rwkv7_v3a_linear_f16_lt_best_launch(
            stream, rows, F, C, buf.hid, hp(w.ffn_value_w), lt_workspace.p, lt_workspace.n, buf.cmix_out);
      } else {
        rwkv7_v3a_linear_f16_launch(stream, rows, F, C, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
      }
    }
    // Dense mode squared `hid` in place above; sparse modes left it raw.
    miss_add(5, buf.hid, buf.cmix_out, cmix_mode != CmixMode::Dense);
    profiler.end(stream, profile_ffn_value);

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      if (ctx.mode == ForwardMode::Dense && T == 1 && (C != 4096 || B < 512)) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        const int profile_next_mix = profiler.begin(stream, "layer_norm_tmix_mix6");
        rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k), hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg, kLnEps);
        profiler.end(stream, profile_next_mix);
        xx_next = x_next;
        pre_mix_ready = true;
      } else if (ctx.mode == ForwardMode::IndexedDecode && (C != 4096 || B < 512)) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        const int profile_next_mix = profiler.begin(stream, "layer_norm_tmix_mix6");
        rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, next_shift0, ctx.d_slots,
            hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k),
            hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg, kLnEps);
        profiler.end(stream, profile_next_mix);
        xx_next = x_next;
        pre_mix_ready = true;
      } else {
        const int profile_next_ln = profiler.begin(stream, "layer_norm_next");
        rwkv7_v3a_add_layer_norm_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
        profiler.end(stream, profile_next_ln);
      }
      if (ctx.verify && (layer == mtp::FirstTap || layer == mtp::SecondTap)) {
        check_cuda(cudaMemcpyAsync(
                       ctx.verify->features + static_cast<std::size_t>(layer == mtp::FirstTap ? 1 : 2) * rows * C,
                       x_next, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
                   "save MTP tap");
      }
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else {
      const int profile_last_ln = profiler.begin(stream, "layer_norm_last");
      if (ctx.mode == ForwardMode::Varlen) {
        if (ctx.num_outputs > 0) {
          rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
              stream, ctx.num_outputs, C, buf.x_after_att, buf.cmix_out, ctx.d_output_tok_indices,
              hp(weights.ln_out_w), hp(weights.ln_out_b), buf.final_x, kLnEps);
        }
      } else if (ctx.verify) {
        rwkv7_v3a_add_layer_norm_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out,
            hp(weights.ln_out_w), hp(weights.ln_out_b), x_next, buf.final_x, kLnEps);
        check_cuda(cudaMemcpyAsync(ctx.verify->features, buf.final_x, row_elems * sizeof(half),
                                   cudaMemcpyDeviceToDevice, stream),
                   "save MTP hidden");
      } else {
        rwkv7_v3a_add_last_layer_norm_f16_launch(
            stream, B, T, C, buf.x_after_att, buf.cmix_out,
            hp(weights.ln_out_w), hp(weights.ln_out_b), buf.final_x, kLnEps);
      }
      profiler.end(stream, profile_last_ln);
    }
    check_launch("launch backend layer");
  }

  const int profile_advance = profiler.begin(stream, "advance_elapsed");
  if (ctx.mode == ForwardMode::Dense) {
    rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
  } else if (ctx.mode == ForwardMode::IndexedDecode) {
    rwkv7_v3a_advance_i32_indexed_launch(stream, state.elapsed.p, ctx.d_slots, 1, B);
  } else {
    rwkv7_v3a_advance_i32_varlen_launch(stream, state.elapsed.p, ctx.d_slots, ctx.d_cu_seqlens, ctx.num_seqs);
  }
  profiler.end(stream, profile_advance);

  if (ctx.embed_in != nullptr && ctx.embed_in->d_hidden_out != nullptr) {
    check_cuda(
        cudaMemcpyAsync(
            ctx.embed_in->d_hidden_out,
            buf.final_x,
            static_cast<std::size_t>(output_rows) * C * sizeof(half),
            cudaMemcpyDeviceToDevice,
            stream),
        "copy backend hidden out");
  }

  const int head_rows = (ctx.mode == ForwardMode::Varlen) ? ctx.num_outputs : output_rows;
  if (head_rows > 0) {
    PathConfig head_path;
    head_path.rows = head_rows;
    head_path.use_batched_rkv = false;
    head_path.cmix = CmixMode::Dense;
    const int profile_head = profiler.begin(stream, "head");
    linear_orig_layout_launch(
        stream, head_path, LinearGroup::Head, head_rows, C, V, buf.final_x,
        weights.head_w, lt_workspace.p, lt_workspace.n, buf.logits_f16);
    profiler.end(stream, profile_head);
    check_launch("launch backend head");

    const int profile_logits = profiler.begin(stream, "f16_to_f32_logits");
    if (ctx.mode == ForwardMode::Dense) {
      rwkv7_v4_f16_to_f32_launch(
          stream, buf.logits_f16, out.values.p, static_cast<std::size_t>(head_rows) * V);
    } else {
      const int32_t* out_slots =
          (ctx.mode == ForwardMode::IndexedDecode) ? ctx.d_slots : ctx.d_output_slots;
      rwkv7_v4_f16_to_f32_indexed_launch(stream, head_rows, V, buf.logits_f16, out.values.p, out_slots);
    }
    profiler.end(stream, profile_logits);
    check_launch("launch backend logits f16->f32");
  }
}

}  // namespace

void run_backend_forward(
    const CudaWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream,
    const ForwardEmbedInput* embed_in,
    const VerifyOutputs* verify) {
  const auto& dims = weights.dims;
  ensure_adapter_lease(state, dims);

  const DenseForwardShape shape =
      validate_dense_forward_shape(token_batches, embed_in, state, use_wkv32, verify);
  const int B = shape.B;
  const int T = shape.T;
  const int S = shape.S;
  const int rows = shape.rows;
  const int output_rows = shape.output_rows;

  Case run;
  run.B = B;
  run.T = T;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  const int C = dims.channels;
  const int V = dims.vocab;
  PathConfig path = select_path(run, C);

  auto resources = ensure_workspace(out);
  HalfArena& active_arena = (T == 1) ? resources->decode_arena : resources->prefill_arena;
  const ArenaBuffers buf = allocate_arena_buffers(active_arena, rows, output_rows, dims);

  cudaStream_t stream = (embed_in != nullptr && embed_in->stream != nullptr) ? embed_in->stream : nullptr;
  if (stream == nullptr) {
    resources->ensure_stream();
    stream = resources->stream;
  }
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  const bool use_gpu_emb =
      embed_in == nullptr && weights.gpu_emb_ln0_f16.p != nullptr;
  if (embed_in == nullptr && !use_gpu_emb &&
      weights.cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
    throw std::runtime_error("cpu emb+ln0 table is not ready");
  }

  int32_t* d_tokens_ptr = nullptr;
  std::uint16_t* host_x_ptr = nullptr;
  std::size_t host_x_bytes = 0;
  if (use_gpu_emb) {
    DeviceBuffer<int32_t>& tok_buf = (T == 1) ? resources->d_decode_meta : resources->d_prefill_tokens;
    const std::size_t tok_cap = (T == 1)
        ? std::max<std::size_t>(static_cast<std::size_t>(rows) * 2, 512)
        : std::max<std::size_t>(static_cast<std::size_t>(rows), 256);
    tok_buf.resize(tok_cap, "alloc backend d_tokens");
    d_tokens_ptr = tok_buf.p;
    auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
    hmeta.resize(static_cast<std::size_t>(rows) * sizeof(int32_t));
    auto* h_tok = reinterpret_cast<int32_t*>(hmeta.p);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
        if (token_id < 0 || token_id >= V) {
          throw std::runtime_error("token id out of range");
        }
        h_tok[static_cast<std::size_t>(b) * T + t] = token_id;
      }
    }
    check_cuda(
        cudaMemcpyAsync(d_tokens_ptr, h_tok, static_cast<std::size_t>(rows) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream),
        "copy backend token ids");
  } else if (embed_in == nullptr) {
    host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
    resources->host_x.resize(host_x_bytes);
    host_x_ptr = reinterpret_cast<std::uint16_t*>(resources->host_x.p);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
        if (token_id < 0 || token_id >= V) {
          throw std::runtime_error("token id out of range");
        }
        const std::size_t row = static_cast<std::size_t>(b) * T + t;
        const std::uint16_t* src = weights.cpu_emb_ln0_f16.data() + static_cast<std::size_t>(token_id) * C;
        std::copy(src, src + C, host_x_ptr + row * C);
      }
    }
  }

  // Packed decode batches carry per-row adapters; single requests (prefill,
  // direct decode) carry one adapter for every row.
  RowAdapters* row_adapters =
      T == 1 && state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter)
    refresh_uniform_table(*resources, *uniform_adapter, state.adapter->scale, dims, stream);

  out.rows = output_rows;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(output_rows) * V, "alloc backend logits f32");

  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  if (embed_in != nullptr) {
    if (embed_in->apply_ln0) {
      if (!weights.layers[0].ln0_w || !weights.layers[0].ln0_b) {
        throw std::runtime_error("blocks.0.ln0 weights are required for apply_ln0=true");
      }
      rwkv7_v3a_layer_norm_f16_launch(
          stream, rows, C, embed_in->d_embeds,
          hp(weights.layers[0].ln0_w), hp(weights.layers[0].ln0_b), buf.x0, kLnEps);
    } else {
      check_cuda(
          cudaMemcpyAsync(buf.x0, embed_in->d_embeds, row_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream),
          "copy backend input embeds");
    }
  } else if (!use_gpu_emb) {
    check_cuda(cudaMemcpyAsync(buf.x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
               "copy backend emb rows");
  }

  ForwardBodyContext ctx{};
  ctx.mode = ForwardMode::Dense;
  ctx.weights = &weights;
  ctx.path = &path;
  ctx.resources = resources.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.profiler = &profiler;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = B;
  ctx.T = T;
  ctx.rows = rows;
  ctx.output_rows = output_rows;
  ctx.S = S;
  ctx.use_wkv32 = use_wkv32;
  ctx.cmix_sparse = &cmix_sparse;
  ctx.use_gpu_emb = use_gpu_emb;
  ctx.d_tokens = d_tokens_ptr;
  ctx.row_adapters = row_adapters;
  ctx.packed_adapters = packed_adapters;
  ctx.uniform_adapter = uniform_adapter;
  ctx.embed_in = embed_in;
  ctx.verify = verify;

  CudaGraphCache& graph_cache = (T == 1) ? resources->decode_graphs : resources->prefill_graphs;
  const bool graph_eligible =
      embed_in == nullptr &&
      (verify || T == 1 || (prefill_graphs_enabled() && T <= 512)) &&
      !profiler.enabled && !weights.cmix_stats.enabled &&
      !packed_adapters && !uniform_adapter &&
      !graph_cache.capture_failed && cuda_graphs_enabled();
  if (graph_eligible) {
    const DecodeGraphKey key{
        weights.generation,
        head_weight_data_ptr(weights.head_w),
        B,
        T,
        S,
        use_wkv32,
        cmix_sparse,
        buf.x0,
        state.shift.p,
        use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                  : static_cast<const void*>(state.wkv_state.p),
        state.elapsed.p,
        resources->lt_workspace.p,
        out.values.p,
        use_gpu_emb ? static_cast<const void*>(d_tokens_ptr) : nullptr,
        nullptr,
        use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr,
        verify ? *verify : VerifyOutputs{}};
    if (try_run_cached_graph(graph_cache, key, (T == 1) ? 256 : 128, stream,
                             [&](bool capturing) { enqueue_forward_body_shared(ctx, capturing); })) {
      if (sync_stream) check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
      return;
    }
  }

  enqueue_forward_body_shared(ctx, false);
  if (sync_stream || profiler.enabled)
    check_cuda(cudaStreamSynchronize(stream), "sync backend stream");
  profiler.report();
}

void run_backend_forward_indexed_decode(
    const CudaWeights& weights,
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream) {
  const auto& dims = weights.dims;
  ensure_adapter_lease(state, dims);

  const int C = dims.channels;
  const int V = dims.vocab;
  const int active_B = static_cast<int>(token_batch.size());
  const int S = validate_indexed_decode_inputs(token_batch, slot_indices, state, use_wkv32, V);

  auto resources = ensure_workspace(out);
  resources->ensure_stream();
  cudaStream_t stream = resources->stream;
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  RowAdapters* row_adapters = state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, active_B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter)
    refresh_uniform_table(*resources, *uniform_adapter, state.adapter->scale, dims, stream);

  const bool graph_eligible =
      !profiler.enabled && !weights.cmix_stats.enabled &&
      !packed_adapters && !uniform_adapter &&
      !resources->indexed_decode_graphs.capture_failed && cuda_graphs_enabled();
  const int B = graph_eligible ? select_decode_bucket(active_B) : active_B;

  Case run;
  run.B = B;
  run.T = 1;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  PathConfig path = select_path(run, C);
  const int rows = B;
  const int output_rows = B;

  const ArenaBuffers buf = allocate_arena_buffers(resources->decode_arena, rows, output_rows, dims);

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
  const IndexedDecodeMetaPointers meta = stage_indexed_decode_metadata(
      token_batch, slot_indices, B, hmeta, resources->d_decode_meta, stream);

  out.rows = S;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(S) * V, "alloc indexed decode logits pool");

  if (!use_gpu_emb) {
    stage_cpu_emb_rows(weights.cpu_emb_ln0_f16, V, C, meta.h_tokens, B,
                       resources->host_x, buf.x0, stream, "copy indexed decode emb rows");
  }

  ForwardBodyContext ctx{};
  ctx.mode = ForwardMode::IndexedDecode;
  ctx.weights = &weights;
  ctx.path = &path;
  ctx.resources = resources.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.profiler = &profiler;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = B;
  ctx.T = 1;
  ctx.rows = rows;
  ctx.output_rows = output_rows;
  ctx.S = S;
  ctx.use_wkv32 = use_wkv32;
  ctx.cmix_sparse = &cmix_sparse;
  ctx.use_gpu_emb = use_gpu_emb;
  ctx.d_tokens = meta.d_tokens;
  ctx.d_slots = meta.d_slots;
  ctx.row_adapters = row_adapters;
  ctx.packed_adapters = packed_adapters;
  ctx.uniform_adapter = uniform_adapter;

  if (graph_eligible) {
    const DecodeGraphKey key{
        weights.generation,
        head_weight_data_ptr(weights.head_w),
        B,
        1,
        S,
        use_wkv32,
        cmix_sparse,
        buf.x0,
        state.shift.p,
        use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                  : static_cast<const void*>(state.wkv_state.p),
        state.elapsed.p,
        resources->lt_workspace.p,
        out.values.p,
        meta.d_tokens,
        meta.d_slots,
        use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr,
        VerifyOutputs{}};
    if (try_run_cached_graph(resources->indexed_decode_graphs, key, 64, stream,
                             [&](bool capturing) { enqueue_forward_body_shared(ctx, capturing); })) {
      if (sync_stream) check_cuda(cudaStreamSynchronize(stream), "sync indexed decode stream");
      return;
    }
  }

  enqueue_forward_body_shared(ctx, false);
  if (sync_stream || profiler.enabled)
    check_cuda(cudaStreamSynchronize(stream), "sync indexed decode stream");
  profiler.report();
}

void run_backend_forward_varlen(
    const CudaWeights& weights,
    const VarlenForwardBatch& batch,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    bool sync_stream) {
  const auto& dims = weights.dims;
  ensure_adapter_lease(state, dims);

  const int C = dims.channels;
  const int V = dims.vocab;
  const VarlenForwardShape vshape = validate_varlen_batch(batch, state, use_wkv32, V);

  auto resources = ensure_workspace(out);
  resources->ensure_stream();
  cudaStream_t stream = resources->stream;
  BackendProfile profiler(std::getenv("RWKV_PROFILE") != nullptr);

  const rwkv7_miss::GpuLease* uniform_adapter =
      state.row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  if (uniform_adapter)
    refresh_uniform_table(*resources, *uniform_adapter, state.adapter->scale, dims, stream);

  Case run;
  run.B = 1;
  run.T = vshape.rows;
  run.wkv32 = use_wkv32;
  run.cmix_sparse = cmix_sparse;
  PathConfig path = select_path(run, C);

  const ArenaBuffers buf =
      allocate_arena_buffers(resources->varlen_arena, vshape.rows, vshape.output_rows, dims);

  auto& hmeta = resources->host_meta[resources->meta_slot++ & 1];
  const VarlenMetaPointers meta = stage_varlen_metadata(
      batch, vshape, hmeta, resources->d_varlen_meta, stream);

  out.vocab_size = V;
  if (vshape.scattered_outputs) {
    out.rows = vshape.S;
    out.values.resize(static_cast<std::size_t>(vshape.S) * V, "alloc varlen scattered logits pool");
  } else if (vshape.num_outputs > 0) {
    out.rows = vshape.num_outputs;
    out.values.resize(static_cast<std::size_t>(vshape.num_outputs) * V, "alloc varlen dense logits");
  } else {
    out.rows = 0;
  }

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  if (!use_gpu_emb) {
    stage_cpu_emb_rows(weights.cpu_emb_ln0_f16, V, C, meta.h_tokens, vshape.rows,
                       resources->host_x, buf.x0, stream, "copy varlen emb rows");
  }

  ForwardBodyContext ctx{};
  ctx.mode = ForwardMode::Varlen;
  ctx.weights = &weights;
  ctx.path = &path;
  ctx.resources = resources.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.profiler = &profiler;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = 1;
  ctx.T = vshape.rows;
  ctx.rows = vshape.rows;
  ctx.output_rows = vshape.output_rows;
  ctx.S = vshape.S;
  ctx.use_wkv32 = use_wkv32;
  ctx.cmix_sparse = &cmix_sparse;
  ctx.use_gpu_emb = use_gpu_emb;
  ctx.d_tokens = meta.d_tokens;
  ctx.d_slots = meta.d_slots;
  ctx.uniform_adapter = uniform_adapter;
  ctx.total_tokens = vshape.total_tokens;
  ctx.num_seqs = vshape.num_seqs;
  ctx.num_decode_seqs = batch.num_decode_seqs;
  ctx.max_prefill_len = vshape.max_prefill_len;
  ctx.num_outputs = vshape.num_outputs;
  ctx.d_cu_seqlens = meta.d_cu_seqlens;
  ctx.d_token_prev_slot = meta.d_token_prev_slot;
  ctx.d_seq_last_tok = meta.d_seq_last_tok;
  ctx.d_output_tok_indices = meta.d_output_tok_indices;
  ctx.d_output_slots = meta.d_output_slots;

  enqueue_forward_body_shared(ctx, false);

  if (sync_stream || profiler.enabled)
    check_cuda(cudaStreamSynchronize(stream), "sync varlen stream");
  profiler.report();
}

void sync_backend_workspace(const DeviceLogits& out) {
  if (!out.backend_workspace) return;
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  if (resources && resources->stream != nullptr) {
    check_cuda(cudaStreamSynchronize(resources->stream), "sync backend stream");
  }
}

cudaStream_t backend_workspace_stream(const DeviceLogits& out) {
  if (!out.backend_workspace) return nullptr;
  auto resources = std::static_pointer_cast<ForwardResources>(out.backend_workspace);
  return resources ? resources->stream : nullptr;
}

WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace) {
  if (!workspace) return {};
  auto resources = std::static_pointer_cast<ForwardResources>(workspace);
  const std::size_t arena_elems =
      resources->decode_arena.storage.n +
      resources->prefill_arena.storage.n +
      resources->varlen_arena.storage.n;
  return {arena_elems * sizeof(half), resources->lt_workspace.n};
}

}  // namespace rwkv7_server::modeling
