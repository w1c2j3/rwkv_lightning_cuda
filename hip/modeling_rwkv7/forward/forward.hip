#include "rwkv/runtime/adapter_options.hpp"
#include <cstdio>

#include "adapter_merge.hpp"
#include "adapter_table.hpp"
#include "forward.hpp"
#include "mtp_config.hpp"
#include "linear.hpp"
#include "rwkv/runtime/graph_capture_guard.hpp"
#include "rwkv7_fast_v4_kernels.hip.hpp"
#include <algorithm>
#include <cstdlib>

namespace rwkv7_server::modeling {

namespace {

// Preserve eager decoding unless graph capture is explicitly enabled.
bool hip_decode_graphs_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_DECODE_GRAPH");
  return enabled;
}

// Indexed decode uses bucketed HIPGraph by default (matching CUDA); set
// RWKV_HIP_DECODE_GRAPH=0 to force eager execution.
bool hip_indexed_decode_graphs_enabled() {
  return env_flag_default_on("RWKV_HIP_DECODE_GRAPH");
}

// Successful captures are logged only on request: production changes batch
// sizes often and would otherwise print one line per (B, S) graph.
bool hip_graph_log_enabled() {
  return env_flag_default_off("RWKV_HIP_GRAPH_LOG");
}

bool adapter_fused_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_ADAPTER_FUSED");
  return enabled;
}

bool hip_adapter_graphs_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_ADAPTER_GRAPH");
  return enabled;
}

// Use the shared FP16 row limits on physical rows, including graph padding.
// Keep the adapter-specific multi-row path dense (it may already square hid).
bool use_sparse_ffn(const std::string& mode, int rows, int C, int F, bool adapter) {
  return mode != "off" && (rows == 1 || (!adapter && rows <= default_cmix_nofc_max_rows(C) &&
                                         C % 256 == 0 && F % 128 == 0));
}

half* sparse_scratch(ForwardWorkspace& workspace, const HipWeights& weights, int rows, bool enabled) {
  if (!enabled || !weights.gfx90a || weights.dims.channels != 4096 || weights.dims.ffn != 16384)
    return nullptr;
  workspace.sparse_partials.resize(64 * rows * 4096, "allocate sparse reduction partials");
  return workspace.sparse_partials.p;
}

// A captured graph references the adapter table buffers it was recorded with.
// Rebuilding any device table bumps the global epoch, and a workspace drops its
// graphs before the first step that could replay one against a replaced mirror.
void evict_stale_adapter_graphs(ForwardWorkspace& workspace) {
  const std::uint64_t epoch = adapter_graph_epoch();
  if (workspace.adapter_epoch == epoch) return;
  // The previous step may still be executing asynchronously; wait before the
  // executables that launched it are destroyed.
  if (!workspace.decode_graphs.graphs.empty() || !workspace.indexed_decode_graphs.graphs.empty())
    check_hip(hipStreamSynchronize(workspace.stream), "sync before adapter graph eviction");
  workspace.decode_graphs.clear();
  workspace.indexed_decode_graphs.clear();
  workspace.decode_graphs.has_last_eager = false;
  workspace.indexed_decode_graphs.has_last_eager = false;
  workspace.adapter_epoch = epoch;
}

// Single-adapter forward (prefill, or decode without row tables): every row uses
// slot 0. The table lives in the workspace so a captured launch keeps a valid
// pointer; re-upload only when its contents change so one graph can serve
// several adapters/scales of the same shape.
void refresh_hip_uniform_table(
    ForwardWorkspace& workspace,
    const rwkv7_miss::GpuLease& lease,
    float scale,
    const ModelDims& dims,
    hipStream_t stream,
    std::vector<std::uint8_t>& uniform_present,
    int& uniform_max_rank) {
  std::vector<rwkv7_miss::Linear> table;
  build_adapter_table({{&lease, scale}}, dims, table, uniform_present, uniform_max_rank);
  const std::uint64_t table_hash = adapter_table_content_signature(table);
  if (!workspace.uniform_adapter_valid || workspace.uniform_adapter_hash != table_hash ||
      workspace.uniform_adapter_table.n < table.size()) {
    const void* previous = workspace.uniform_adapter_table.p;
    workspace.uniform_adapter_table.resize(table.size(), "uniform adapter table");
    check_hip(hipMemcpyAsync(workspace.uniform_adapter_table.p, table.data(),
                             table.size() * sizeof(rwkv7_miss::Linear),
                             hipMemcpyHostToDevice, stream),
              "upload uniform adapter table");
    check_hip(hipStreamSynchronize(stream), "sync uniform adapter table");
    // A moved buffer retires the graphs that still point at the old one.
    if (previous != static_cast<const void*>(workspace.uniform_adapter_table.p)) {
      (void)bump_adapter_graph_epoch();
    }
    workspace.uniform_adapter_hash = table_hash;
    workspace.uniform_adapter_valid = true;
  }
}

struct HipForwardBodyContext {
  ForwardMode mode = ForwardMode::Dense;
  const HipWeights* weights = nullptr;
  ForwardWorkspace* workspace = nullptr;
  GenerationState* state = nullptr;
  DeviceLogits* out = nullptr;
  const ArenaBuffers* buf = nullptr;
  hipStream_t stream = nullptr;
  int B = 0;
  int T = 0;
  int rows = 0;
  int output_rows = 0;
  int S = 0;
  bool use_wkv32 = false;
  bool sparse_ffn = false;
  bool ordered = false;
  bool verify4 = false;
  half* partials = nullptr;
  bool gather_emb_in_body = false;
  const int32_t* d_tokens = nullptr;
  const int32_t* d_slots = nullptr;
  const RowAdapters* row_adapters = nullptr;
  bool packed_adapters = false;
  const rwkv7_miss::GpuLease* uniform_adapter = nullptr;
  const std::vector<std::uint8_t>* uniform_present = nullptr;
  int uniform_max_rank = 0;
  bool adapter_fused = false;
  int adapter_max_rank = 0;
  const ForwardEmbedInput* embed_in = nullptr;
  const VerifyOutputs* verify = nullptr;
  // Varlen metadata (only read when mode == ForwardMode::Varlen)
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

// One unified RWKV-7 forward body shared by Dense (eager + graph + verify),
// IndexedDecode (eager + graph), and hybrid Varlen on HIP.
void enqueue_hip_forward_body(const HipForwardBodyContext& ctx, bool capturing) {
  const HipWeights& weights = *ctx.weights;
  const auto& dims = weights.dims;
  ForwardWorkspace& workspace = *ctx.workspace;
  GenerationState& state = *ctx.state;
  DeviceLogits& out = *ctx.out;
  const ArenaBuffers& buf = *ctx.buf;
  const hipStream_t stream = ctx.stream;
  auto& lt_workspace = workspace.lt;
  auto& adapter_latent = workspace.adapter_latent;
  auto& uniform_table = workspace.uniform_adapter_table;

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

  const bool adapter_fused = ctx.adapter_fused;
  const int adapter_max_rank = ctx.adapter_max_rank;
  const int* adapter_row_slot = ctx.packed_adapters ? ctx.row_adapters->row_slot.p : nullptr;
  const bool save_prefixes = (ctx.mode == ForwardMode::Dense) && ctx.verify && T > 1;

  rwkv7_miss::MergeJob pending_jobs[rwkv7_miss::kMergeJobMax];
  int pending_count = 0;
  int pending_max_rank = 0;
  bool pending_relu2 = false;

  hipGraphNode_t before_base = nullptr;
  auto mark_input_ready = [&] {
    static const bool overlap = rwkv_adapter::enabled("RWKV_HIP_FORK_LATENT");
    if (!capturing || !adapter_fused || rows < 8 || rows > 64 || !overlap)
      return;
    hipStreamCaptureStatus status;
    const hipGraphNode_t* deps = nullptr;
    size_t count = 0;
    const auto rc = hipStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &deps, &count);
    before_base = (rc == hipSuccess && count == 1) ? deps[0] : nullptr;
  };
  auto check_launch = [&](const char* what) {
    if (!capturing) check_hip(hipGetLastError(), what);
  };
  auto copy_d2d = [&](void* dst, const void* src, std::size_t bytes, const char* label) {
    if (capturing) {
      (void)hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
    } else {
      check_hip(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream), label);
    }
  };
  // Eager calls grow the adapter scratch on demand; a capture only starts after
  // the bound pre-sized it, so the recorded pointer can never move.
  auto adapter_latent_for = [&](std::size_t elems) -> float* {
    if (elems > adapter_latent.n) {
      if (capturing) {
        throw std::runtime_error("adapter latent scratch not pre-sized for capture");
      }
      adapter_latent.resize(elems, "adapter latent");
    }
    return adapter_latent.p;
  };

  if (ctx.gather_emb_in_body) {
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, ctx.d_tokens, weights.gpu_emb_ln0_f16.p, buf.x0);
    check_launch("launch backend emb gather");
  }

  ProjectionAdapter cells[rwkv7_miss::TargetCount]{};
  // Multi-token verification publishes prefix rows, never the temporary
  // work state. Write both normalized shifts straight into their final slots.
  half* xx_cur = save_prefixes ? ctx.verify->shifts : buf.xx0;
  rwkv7_v3a_layer_norm_f16_launch(
      stream, rows, C, buf.x0, hp(weights.layers[0].ln1_w), hp(weights.layers[0].ln1_b), xx_cur, kLnEps);
  half* x_cur = buf.x0;
  half* x_next = buf.x1;
  half* xx_next = buf.xx1;
  bool pre_mix_ready = false;

  for (int layer = 0; layer < dims.layers; ++layer) {
    const LayerWeights& w = weights.layers[layer];
    // relu2_input: `input` is the raw FFN pre-activation (sparse kernels).
    const auto adapter_legacy_add = [&](int target, const half* input, half* output,
                                        bool relu2_input) {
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
        if (!(*ctx.uniform_present)[index]) return;
        table = uniform_table.p + index;
        max_rank = ctx.uniform_max_rank;
      } else {
        return;
      }
      const int in = target == rwkv7_miss::FfnValue ? F : C;
      const int out_features = target == rwkv7_miss::FfnKey ? F : C;
      rwkv7_miss::forward_rows(
          stream, rows, in, out_features, max_rank, row_slot, table, input, output,
          adapter_latent_for(rwkv7_miss::forward_rows_scratch(rows, in, max_rank)), relu2_input);
    };

    int produced = 0;
    int compact_chunks = 1;
    const auto producer = [&](int target, const GpuTensor* weight) -> const ProjectionAdapter* {
      static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_PRODUCER");
      if (!enabled || !adapter_fused || !weights.gfx90a || rows != 1 || C != 4096 ||
          F != 16384 || adapter_max_rank != 64 || weight->is_quantized())
        return nullptr;
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      if (ctx.packed_adapters ? !ctx.row_adapters->present[index] : !(*ctx.uniform_present)[index])
        return nullptr;
      auto& cell = cells[target];
      cell.table = ctx.packed_adapters ? ctx.row_adapters->table.p + index * ctx.row_adapters->slots
                                       : uniform_table.p + index;
      cell.row_slot = adapter_row_slot;
      cell.max_rank = adapter_max_rank;
      cell.latent = adapter_latent_for(rwkv7_miss::adapter_latent_scratch_bound(
                        rows, adapter_max_rank, std::max(C, F))) +
                    pending_count * 64;
      ++produced;
      return &cell;
    };
    const auto flush_adapter = [&]() {
      if (!adapter_fused || pending_count == 0) return;
      rwkv7_miss::forward_rows_merged(stream, rows, pending_jobs, pending_count, pending_max_rank,
                                      adapter_row_slot,
                                      adapter_latent_for(rwkv7_miss::forward_rows_merged_scratch(
                                          rows, pending_jobs, pending_count, pending_max_rank)),
                                      pending_relu2, produced == pending_count ? compact_chunks : 0,
                                      before_base, weights.gfx90a);
      produced = 0;
      compact_chunks = 1;
      pending_count = 0;
      pending_max_rank = 0;
      pending_relu2 = false;
    };
    bool key_squared = false;
    const auto adapter_queue = [&](int target, const half* input, half* output, bool relu2_input) {
      if (pending_count && pending_relu2 != relu2_input) flush_adapter();
      const std::size_t index = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + target;
      rwkv7_miss::MergeJob job;
      job.x = input;
      job.y = output;
      int max_rank = 0;
      if (ctx.packed_adapters) {
        if (!ctx.row_adapters->present[index]) return;
        job.table = ctx.row_adapters->table.p + index * ctx.row_adapters->slots;
        if (!ctx.row_adapters->direct_table.empty())
          job.direct = &ctx.row_adapters->direct_table[index];
        max_rank = ctx.row_adapters->max_rank;
      } else if (ctx.uniform_adapter) {
        if (!(*ctx.uniform_present)[index]) return;
        job.table = uniform_table.p + index;
        max_rank = ctx.uniform_max_rank;
      } else {
        return;
      }
      if (target == rwkv7_miss::FfnKey && rwkv_adapter::enabled("RWKV_KEY_SQUARE") &&
          rwkv_adapter::enabled("RWKV_HIP_PACK64") && adapter_max_rank == 64 && rows == 32 &&
          C == 4096 && F == 16384 && job.direct && job.direct->rank == 64 && job.direct->packed_a &&
          job.direct->packed_d) {
        job.relu_out = true;
        key_squared = true;
      }
      job.in = target == rwkv7_miss::FfnValue ? F : C;
      job.out = target == rwkv7_miss::FfnKey ? F : C;
      pending_relu2 = relu2_input;
      if (max_rank > pending_max_rank) pending_max_rank = max_rank;
      pending_jobs[pending_count++] = job;
    };
    const auto miss_add = [&](int target, const half* input, half* output,
                              bool relu2_input = false) {
      if (adapter_fused)
        adapter_queue(target, input, output, relu2_input);
      else
        adapter_legacy_add(target, input, output, relu2_input);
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

    if (!pre_mix_ready) {
      if (ctx.mode == ForwardMode::Dense) {
        rwkv7_tmix_mix6_launch(
            stream, B, T, C, xx_cur, shift0,
            hp(w.att_x_r), hp(w.att_x_w), hp(w.att_x_k),
            hp(w.att_x_v), hp(w.att_x_a), hp(w.att_x_g),
            buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg, !save_prefixes);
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
    } else {
      pre_mix_ready = false;
    }

    mark_input_ready();
    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, buf.xr,
                         w.att_receptance_w, lt_workspace, buf.r, producer(0, w.att_receptance_w));
    miss_add(0, buf.xr, buf.r);
    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, buf.xk,
                         w.att_key_w, lt_workspace, buf.k, producer(1, w.att_key_w));
    miss_add(1, buf.xk, buf.k);
    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, buf.xv,
                         w.att_value_w, lt_workspace, buf.v_base, producer(2, w.att_value_w));
    miss_add(2, buf.xv, buf.v_base);

    // Point 1: flush att R/K/V adapter corrections before consumers run.
    auto capture_tail = [&]() -> hipGraphNode_t {
      hipStreamCaptureStatus status;
      const hipGraphNode_t* deps = nullptr;
      size_t count = 0;
      if (hipStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &deps, &count) ==
              hipSuccess &&
          count == 1)
        return deps[0];
      return nullptr;
    };
    const bool fork_wag = capturing && pending_count && rows > kLowrankOutRowsT &&
                          rwkv_adapter::enabled("RWKV_WAG_FORK");
    hipGraphNode_t wag_start = fork_wag ? capture_tail() : nullptr;
    hipGraphNode_t correction_end = nullptr;
    PointCorrections corrections{};
    const bool fuse_first = produced && produced == pending_count && C >= kLowrankFusedMinC;
    if (fuse_first) {
      for (int t = 0; t < 3; ++t) {
        const std::size_t idx = static_cast<std::size_t>(layer) * rwkv7_miss::TargetCount + t;
        if (ctx.packed_adapters ? !ctx.row_adapters->present[idx] : !(*ctx.uniform_present)[idx])
          continue;
        corrections.cells[t] = cells[t];
      }
      corrections.output[0] = buf.r;
      corrections.output[1] = buf.k;
      corrections.output[2] = buf.v_base;
      pending_count = 0;
      pending_max_rank = 0;
      pending_relu2 = false;
      produced = 0;
    } else {
      flush_adapter();
    }
    if (wag_start) {
      correction_end = capture_tail();
      if (correction_end &&
          hipStreamUpdateCaptureDependencies(stream, &wag_start, 1,
                                             hipStreamSetCaptureDependencies) != hipSuccess)
        throw std::runtime_error("failed to start WAG branch");
    }

    half* v_use = buf.v_base;
    bool v_done = false;
    const bool fused_wagv =
        C >= kLowrankFusedMinC && rows <= kLowrankInRowsT && rows <= kLowrankOutRowsT && layer != 0;

    if (fused_wagv) {
      rwkv7_v3a_linear_wagv_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.xw, buf.xa, buf.xg, buf.xv,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), hp(w.att_v1_t),
          buf.w1, buf.a1, buf.g1, buf.v1, fuse_first ? &corrections : nullptr, ctx.verify4);
    } else if (C >= kLowrankFusedMinC && rows <= kLowrankInRowsT) {
      rwkv7_v3a_linear_wag_rank_in_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.xw, buf.xa, buf.xg,
          hp(w.att_w1_t), hp(w.att_a1_t), hp(w.att_g1_t), buf.w1, buf.a1, buf.g1,
          fuse_first ? &corrections : nullptr);
    } else {
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rw, buf.xw, hp(w.att_w1), hp(w.att_w1_t), buf.w1);
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Ra, buf.xa, hp(w.att_a1), hp(w.att_a1_t), buf.a1);
      linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rg, buf.xg, hp(w.att_g1), hp(w.att_g1_t), buf.g1);
    }

    if (fused_wagv) {
      rwkv7_v3a_linear_wagv_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, Rv, buf.w1, buf.a1, buf.g1, buf.v1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), hp(w.att_v2_t),
          buf.v_base, buf.v_first, hp(w.att_v0), buf.w12, buf.a12, buf.g, buf.v_out, ctx.verify4);
      v_use = buf.v_out;
      v_done = true;
    } else if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
      rwkv7_v3a_linear_wag_rank_out_f16_launch(
          stream, rows, C, Rw, Ra, Rg, buf.w1, buf.a1, buf.g1,
          hp(w.att_w2_t), hp(w.att_a2_t), hp(w.att_g2_t), buf.w12, buf.a12, buf.g);
    } else {
      linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rw, C, buf.w1, hp(w.att_w2),
                                 hp(w.att_w2_t), 1, buf.w_raw, buf.w12);
      linear_rank_out_launch(stream, weights.gfx90a, rows, Ra, C, buf.a1, hp(w.att_a2),
                             hp(w.att_a2_t), buf.a12);
      linear_rank_out_act_launch(stream, weights.gfx90a, rows, Rg, C, buf.g1, hp(w.att_g2),
                                 hp(w.att_g2_t), 2, buf.w_raw, buf.g);
    }

    if (correction_end &&
        hipStreamUpdateCaptureDependencies(stream, &correction_end, 1,
                                           hipStreamAddCaptureDependencies) != hipSuccess)
      throw std::runtime_error("failed to join WAG branch");

    if (layer == 0) {
      copy_d2d(buf.v_first, buf.v_base, row_elems * sizeof(half), "copy v_first");
    } else if (!v_done) {
      if (C >= kLowrankFusedMinC && rows <= kLowrankOutRowsT) {
        if (rows > kLowrankInRowsT) {
          linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, buf.xv, hp(w.att_v1),
                                hp(w.att_v1_t), buf.v1);
        }
        rwkv7_v3a_linear_t_vres_f16_launch(stream, rows, Rv, C, buf.v1, hp(w.att_v2_t), buf.v_base,
                                           buf.v_first, hp(w.att_v0), buf.v_out);
      } else {
        linear_rank_in_launch(stream, weights.gfx90a, rows, C, Rv, buf.xv, hp(w.att_v1),
                              hp(w.att_v1_t), buf.v1);
        linear_rank_out_launch(stream, weights.gfx90a, rows, Rv, C, buf.v1, hp(w.att_v2),
                               hp(w.att_v2_t), buf.w_raw);
        rwkv7_tmix_vres_gate_launch(stream, B, T, C, buf.v_base, buf.v_first, hp(w.att_v0),
                                    buf.w_raw, buf.v_out);
      }
      v_use = buf.v_out;
    }

    rwkv7_tmix_kk_a_gate_launch(stream, B, T, C, H, buf.k, hp(w.att_k_k), hp(w.att_a0), buf.a12,
                                hp(w.att_k_a), buf.k2, buf.neg_kk, buf.kka);
    if (ctx.mode == ForwardMode::Dense) {
      if (ctx.use_wkv32) {
        rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
        rwkv7_wkv_fp32io16_launch(stream, B, T, C, H, 0, layer_state32, buf.r, buf.w_raw, buf.k2,
                                  v_use, buf.neg_kk, buf.kka, buf.y);
      } else if (T <= 16) {
        rwkv7_wkv_fp16_seq_w0_launch(
            stream, B, T, C, H, layer_state16, buf.r, buf.w12, hp(w.att_w0), buf.k2,
            v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p,
            save_prefixes ? ctx.verify->wkv + static_cast<std::size_t>(layer) * rows * C * N : nullptr);
      } else {
        rwkv7_add_vec_launch(stream, C, buf.w12, hp(w.att_w0), buf.w_raw, row_elems);
        rwkv7_wkv_fp16_seq_launch(stream, B, T, C, H, layer_state16, buf.r, buf.w_raw, buf.k2,
                                  v_use, buf.neg_kk, buf.kka, buf.y, state.elapsed.p);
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

    rwkv7_tmix_lnx_rkvres_xg_launch(stream, B, T, C, H, buf.y, buf.r, buf.k2, v_use,
                                    hp(w.att_r_k), hp(w.att_ln_x_w), hp(w.att_ln_x_b), buf.g, buf.y2);
    mark_input_ready();
    linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, C, C, buf.y2,
                         w.att_output_w, lt_workspace, buf.att_out, producer(3, w.att_output_w));
    miss_add(3, buf.y2, buf.att_out);
    // Point 2: att output correction, consumed by the following LN2/cmix.
    flush_adapter();

    if (ctx.mode == ForwardMode::Dense && T == 1) {
      rwkv7_v3a_add_layer_norm_cmix_mix_f16_launch(
          stream, rows, C, x_cur, buf.att_out, shift1, hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k),
          buf.x_after_att, buf.mixed, kLnEps);
    } else if (ctx.mode == ForwardMode::IndexedDecode) {
      rwkv7_v3a_add_layer_norm_cmix_mix_indexed_f16_launch(
          stream, rows, C, x_cur, buf.att_out, shift1, ctx.d_slots,
          hp(w.ln2_w), hp(w.ln2_b), hp(w.ffn_x_k), buf.x_after_att, buf.mixed, kLnEps);
    } else if (ctx.mode == ForwardMode::Dense) {
      half* norm = save_prefixes ? ctx.verify->shifts + (layer * 2 + 1) * row_elems : buf.ln2_out;
      rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_cur, buf.att_out, hp(w.ln2_w),
                                          hp(w.ln2_b), buf.x_after_att, norm, kLnEps);
      rwkv7_cmix_mix_launch(stream, B, T, C, norm, shift1, hp(w.ffn_x_k), buf.mixed, !save_prefixes);
    } else {
      rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, x_cur, buf.att_out, hp(w.ln2_w),
                                          hp(w.ln2_b), buf.x_after_att, buf.ln2_out, kLnEps);
      rwkv7_cmix_mix_varlen_launch(
          stream, rows, ctx.num_seqs, C, buf.ln2_out, shift1,
          ctx.d_token_prev_slot, ctx.d_seq_last_tok, ctx.d_slots, hp(w.ffn_x_k), buf.mixed);
    }

    mark_input_ready();
    if (ctx.verify4 && !w.ffn_key_w->is_quantized()) {
      rwkv7_mtp_linear4_launch(stream, F, buf.mixed, hp(w.ffn_key_w), buf.hid);
    } else {
      linear_weight_launch(stream, weights.gfx90a, LinearGroup::FfnKey, rows, C, F, buf.mixed,
                           w.ffn_key_w, lt_workspace, buf.hid, producer(4, w.ffn_key_w));
    }
    miss_add(4, buf.mixed, buf.hid);
    // Point 3: ffn key correction, consumed by relu^2 + ffn value GEMV.
    flush_adapter();

    bool value_applied = false;
    if (w.ffn_value_w->is_quantized()) {
      if (!key_squared)
        rwkv7_relu_square_launch(stream, buf.hid, buf.hid, static_cast<long long>(rows) * F);
      mark_input_ready();
      linear_weight_launch(stream, weights.gfx90a, LinearGroup::AttC2C, rows, F, C, buf.hid,
                           w.ffn_value_w, lt_workspace, buf.cmix_out);
    } else if (ctx.sparse_ffn && rows > 1) {
      rwkv7_cmix_sparse_multi_launch(stream, rows, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out,
                                     ctx.partials);
    } else if (ctx.sparse_ffn) {
      mark_input_ready();
      compact_chunks = F / 256;
      const auto* value_cell = producer(5, w.ffn_value_w);
      value_applied = ctx.ordered && value_cell && value_cell->latent;
      rwkv7_cmix_sparse_down_relu_one_launch(stream, C, F, buf.hid, hp(w.ffn_value_w), buf.cmix_out,
                                             weights.gfx90a, value_cell, ctx.partials);
    } else {
      if (!key_squared)
        rwkv7_relu_square_launch(stream, buf.hid, buf.hid, static_cast<long long>(rows) * F);
      mark_input_ready();
      if (weights.gfx90a && F == 16384 && C == 4096 &&
          (rows == 2 || rows == 4 || rows == 8 || rows == 16 || rows == 32)) {
        // Measured with the 64-candidate production heuristic and zero workspace.
        const int algo = rows == 32 ? 5 : 0;
        rwkv7_v3a_linear_f16_orig_lt_cfg_launch(stream, rows, F, C, buf.hid, hp(w.ffn_value_w),
                                                nullptr, 0, algo, buf.cmix_out, false);
      } else {
        rwkv7_v3a_linear_f16_launch(stream, rows, F, C, buf.hid, hp(w.ffn_value_w), buf.cmix_out);
      }
    }

    // Quantized/dense branches squared `hid` in place; sparse ones did not.
    if (!value_applied)
      miss_add(5, buf.hid, buf.cmix_out, !w.ffn_value_w->is_quantized() && ctx.sparse_ffn);
    // Point 4: ffn value correction, consumed by the next layer's LN/mix.
    flush_adapter();

    if (layer + 1 < dims.layers) {
      const LayerWeights& next = weights.layers[layer + 1];
      if (ctx.mode == ForwardMode::Dense && B == 1 && T == 1) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        rwkv7_v3a_add_layer_norm_tmix_mix6_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, next_shift0, hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k), hp(next.att_x_v), hp(next.att_x_a),
            hp(next.att_x_g), x_next, buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg, kLnEps);
        xx_next = x_next;
        pre_mix_ready = true;
      } else if (ctx.mode == ForwardMode::IndexedDecode && (C != 4096 || B < 512)) {
        half* next_shift0 = state.shift.p + static_cast<std::size_t>(layer + 1) * 2 * S * C;
        rwkv7_v3a_add_layer_norm_tmix_mix6_indexed_f16_launch(
            stream, rows, C, buf.x_after_att, buf.cmix_out, next_shift0, ctx.d_slots,
            hp(next.ln1_w), hp(next.ln1_b),
            hp(next.att_x_r), hp(next.att_x_w), hp(next.att_x_k),
            hp(next.att_x_v), hp(next.att_x_a), hp(next.att_x_g),
            x_next, buf.xr, buf.xw, buf.xk, buf.xv, buf.xa, buf.xg, kLnEps);
        xx_next = x_next;
        pre_mix_ready = true;
      } else {
        if (save_prefixes) xx_next = ctx.verify->shifts + (layer + 1) * 2 * row_elems;
        rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, buf.x_after_att, buf.cmix_out,
                                            hp(next.ln1_w), hp(next.ln1_b), x_next, xx_next, kLnEps);
      }
      if (ctx.verify && (layer == mtp::FirstTap || layer == mtp::SecondTap)) {
        copy_d2d(ctx.verify->features + static_cast<std::size_t>(layer == mtp::FirstTap ? 1 : 2) * rows * C,
                 x_next, row_elems * sizeof(half), "save MTP tap");
      }
      std::swap(x_cur, x_next);
      std::swap(xx_cur, xx_next);
    } else if (ctx.mode == ForwardMode::Varlen) {
      if (ctx.num_outputs > 0) {
        rwkv7_v3a_add_last_layer_norm_varlen_f16_launch(
            stream, ctx.num_outputs, C, buf.x_after_att, buf.cmix_out, ctx.d_output_tok_indices,
            hp(weights.ln_out_w), hp(weights.ln_out_b), buf.final_x, kLnEps);
      }
    } else if (ctx.verify) {
      rwkv7_v3a_add_layer_norm_f16_launch(stream, rows, C, buf.x_after_att, buf.cmix_out,
                                          hp(weights.ln_out_w), hp(weights.ln_out_b), x_next,
                                          buf.final_x, kLnEps);
      copy_d2d(ctx.verify->features, buf.final_x, row_elems * sizeof(half), "save MTP hidden");
    } else {
      rwkv7_v3a_add_last_layer_norm_f16_launch(stream, B, T, C, buf.x_after_att, buf.cmix_out,
                                               hp(weights.ln_out_w), hp(weights.ln_out_b),
                                               buf.final_x, kLnEps);
    }
    check_launch("launch backend layer");
  }

  if (ctx.mode == ForwardMode::Dense) {
    rwkv7_v3a_advance_i32_launch(stream, state.elapsed.p, T, B);
  } else if (ctx.mode == ForwardMode::IndexedDecode) {
    rwkv7_v3a_advance_i32_indexed_launch(stream, state.elapsed.p, ctx.d_slots, 1, B);
  } else {
    rwkv7_v3a_advance_i32_varlen_launch(stream, state.elapsed.p, ctx.d_slots, ctx.d_cu_seqlens,
                                        ctx.num_seqs);
  }

  if (ctx.embed_in != nullptr && ctx.embed_in->d_hidden_out != nullptr) {
    copy_d2d(ctx.embed_in->d_hidden_out, buf.final_x,
             static_cast<std::size_t>(output_rows) * C * sizeof(half), "copy backend hidden out");
  }

  const int head_rows = (ctx.mode == ForwardMode::Varlen) ? ctx.num_outputs : output_rows;
  if (head_rows > 0) {
    if (ctx.verify4) {
      rwkv7_mtp_linear4_launch(stream, V, buf.final_x, hp(weights.head_w), buf.logits_f16);
    } else {
      linear_weight_launch(stream, weights.gfx90a, LinearGroup::Head, head_rows, C, V, buf.final_x,
                           weights.head_w, lt_workspace, buf.logits_f16);
    }
    check_launch("launch backend head");
    if (ctx.mode == ForwardMode::Dense) {
      rwkv7_v4_f16_to_f32_launch(stream, buf.logits_f16, out.values.p,
                                 static_cast<std::size_t>(head_rows) * V);
    } else {
      const int32_t* out_slots =
          (ctx.mode == ForwardMode::IndexedDecode) ? ctx.d_slots : ctx.d_output_slots;
      rwkv7_v4_f16_to_f32_indexed_launch(stream, head_rows, V, buf.logits_f16, out.values.p, out_slots);
    }
    check_launch("launch backend logits f16->f32");
  }
}

}  // namespace

bool backend_async_decode_enabled() {
  static const bool enabled = rwkv_adapter::enabled("RWKV_HIP_ASYNC_DECODE");
  return enabled;
}

bool backend_adapter_graphs_enabled() { return hip_adapter_graphs_enabled(); }

void run_backend_forward(
    DecodeWorkspaceCache& cache,
    const HipWeights& weights,
    const std::vector<std::vector<int64_t>>& token_batches,
    bool use_wkv32,
    const std::string& cmix_sparse,
    GenerationState& state,
    DeviceLogits& out,
    const ForwardEmbedInput* embed_in, bool sync_stream,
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
  const int C = dims.channels;
  const int V = dims.vocab;
  const int F = dims.ffn;

  const bool graph_verify = verify && weights.gfx90a && T == 4 && C == mtp::C &&
                            dims.ffn == 4 * mtp::C && dims.vocab == mtp::V &&
                            !weights.head_w->is_quantized();
  const bool verify4 = graph_verify && B == 1;

  // Decode keeps its workspace across steps so an asynchronous decode still
  // owns the buffers when forward_decode_async returns. The caller carries the
  // shared_ptr in DeviceLogits::backend_workspace and hands it back on the next
  // step; only fully synchronous calls give the workspace back to the cache.
  std::shared_ptr<ForwardWorkspace> prefill_ws;
  std::shared_ptr<ForwardWorkspace> decode_ws;
  bool decode_ws_cached = false;
  ForwardWorkspace* workspace = nullptr;
  if (T == 1) {
    if (out.backend_workspace) {
      decode_ws = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
    } else {
      decode_ws = cache.acquire();
      if (!decode_ws) decode_ws = std::make_shared<ForwardWorkspace>();
      decode_ws_cached = true;
    }
    workspace = decode_ws.get();
    if (!sync_stream) out.backend_workspace = decode_ws;
  } else {
    prefill_ws = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
    if (!prefill_ws) {
      prefill_ws = std::make_shared<ForwardWorkspace>();
      out.backend_workspace = prefill_ws;
    }
    workspace = prefill_ws.get();
  }

  // Keep dense scratch disjoint (compact_aliases=false) so forked HIP adapter
  // graph branches never overlap reads with writes.
  const ArenaBuffers buf =
      allocate_arena_buffers(workspace->arena, rows, output_rows, dims, /*compact_aliases=*/false);
  const hipStream_t stream = (embed_in != nullptr && embed_in->stream != nullptr)
                                 ? embed_in->stream
                                 : workspace->stream;

  const bool use_gpu_emb = (embed_in == nullptr) &&
                           (weights.gpu_emb_ln0_f16.p != nullptr) &&
                           (weights.gpu_emb_ln0_f16.n == static_cast<std::size_t>(V) * C);
  std::int32_t* host_ids_ptr = nullptr;
  if (embed_in == nullptr) {
    const std::size_t id_bytes = static_cast<std::size_t>(rows) * sizeof(std::int32_t);
    workspace->host_token_ids.resize(id_bytes);
    host_ids_ptr = reinterpret_cast<std::int32_t*>(workspace->host_token_ids.p);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int token_id = static_cast<int>(token_batches[static_cast<size_t>(b)][static_cast<size_t>(t)]);
        if (token_id < 0 || token_id >= V) {
          throw std::runtime_error("token id out of range");
        }
        host_ids_ptr[static_cast<std::size_t>(b) * T + t] = token_id;
      }
    }
    if (use_gpu_emb) {
      workspace->dev_token_ids.resize(static_cast<std::size_t>(rows), "alloc backend token ids");
    }
  }

  RowAdapters* row_adapters =
      T == 1 && state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  if (uniform_adapter) {
    refresh_hip_uniform_table(*workspace, *uniform_adapter, state.adapter->scale, dims, stream,
                              uniform_present, uniform_max_rank);
  }
  const bool adapter_fused =
      weights.gfx90a && adapter_fused_enabled() && T == 1 && (packed_adapters || uniform_adapter);
  const bool adapter_present = packed_adapters || uniform_adapter != nullptr;
  const int adapter_max_rank = packed_adapters
      ? row_adapters->max_rank
      : (uniform_adapter != nullptr ? uniform_max_rank : 0);
  // Pre-size adapter latent scratch before capture so recorded pointers never move.
  if (T == 1 && adapter_present && adapter_max_rank > 0 &&
      !workspace->decode_graphs.capture_failed && hip_decode_graphs_enabled() &&
      hip_adapter_graphs_enabled()) {
    workspace->adapter_latent.resize(rwkv7_miss::adapter_latent_scratch_bound(
                                         rows, adapter_max_rank, std::max(C, F)),
                                     "adapter latent");
  }

  // The logits buffer is persistent per decode group, so it must not be
  // reallocated inside a capture.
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
      check_hip(
          hipMemcpyAsync(buf.x0, embed_in->d_embeds, row_elems * sizeof(half), hipMemcpyDeviceToDevice, stream),
          "copy backend input embeds");
    }
  } else if (use_gpu_emb) {
    check_hip(hipMemcpyAsync(workspace->dev_token_ids.p, host_ids_ptr,
                             static_cast<std::size_t>(rows) * sizeof(std::int32_t),
                             hipMemcpyHostToDevice, stream),
              "copy backend token ids");
    rwkv7_v4_gather_emb_f16_launch(
        stream, rows, C, workspace->dev_token_ids.p, weights.gpu_emb_ln0_f16.p, buf.x0);
    check_hip(hipGetLastError(), "gather backend emb rows");
  } else {
    stage_cpu_emb_rows(weights.cpu_emb_ln0_f16, V, C, host_ids_ptr, rows,
                       workspace->host_x, buf.x0, stream, "copy backend emb rows");
  }

  const bool sparse_ffn = use_sparse_ffn(cmix_sparse, rows, C, F, adapter_present);
  static const bool ordered_enabled = rwkv_adapter::enabled("RWKV_HIP_ORDERED_FFN");
  const bool ordered = ordered_enabled && adapter_present && weights.gfx90a && rows == 1 &&
                       sparse_ffn && C == 4096 && F == 16384;
  half* partials = sparse_scratch(*workspace, weights, rows, ordered || (sparse_ffn && rows > 1));

  HipForwardBodyContext ctx{};
  ctx.mode = ForwardMode::Dense;
  ctx.weights = &weights;
  ctx.workspace = workspace;
  ctx.state = &state;
  ctx.out = &out;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = B;
  ctx.T = T;
  ctx.rows = rows;
  ctx.output_rows = output_rows;
  ctx.S = S;
  ctx.use_wkv32 = use_wkv32;
  ctx.sparse_ffn = sparse_ffn;
  ctx.ordered = ordered;
  ctx.verify4 = verify4;
  ctx.partials = partials;
  ctx.row_adapters = row_adapters;
  ctx.packed_adapters = packed_adapters;
  ctx.uniform_adapter = uniform_adapter;
  ctx.uniform_present = &uniform_present;
  ctx.uniform_max_rank = uniform_max_rank;
  ctx.adapter_fused = adapter_fused;
  ctx.adapter_max_rank = adapter_max_rank;
  ctx.embed_in = embed_in;
  ctx.verify = verify;

  const bool graph_eligible =
      embed_in == nullptr && ((!verify && T == 1) || graph_verify) &&
      (!adapter_present || hip_adapter_graphs_enabled()) &&
      !workspace->decode_graphs.capture_failed &&
      (graph_verify ? hip_indexed_decode_graphs_enabled() : hip_decode_graphs_enabled());
  bool graph_launched = false;
  if (graph_eligible) {
    evict_stale_adapter_graphs(*workspace);
    int adapter_mode = 0;
    const void* adapter_table_p = nullptr;
    const void* adapter_row_slot_p = nullptr;
    std::uint64_t adapter_signature = 0;
    if (adapter_present) {
      adapter_mode = packed_adapters ? (adapter_fused ? 1 : 2)
                                     : (adapter_fused ? 3 : 4);
      if (packed_adapters) {
        adapter_table_p = row_adapters->table.p;
        adapter_row_slot_p = row_adapters->row_slot.p;
        adapter_signature = adapter_mix(packed_adapter_signature(*row_adapters), row_adapters->direct_signature);
      } else {
        adapter_table_p = workspace->uniform_adapter_table.p;
        adapter_signature = uniform_adapter_signature(uniform_present, uniform_max_rank);
      }
    }
    DecodeGraphKey key{
        head_weight_data_ptr(weights.head_w),
        B,
        S,
        use_wkv32,
        cmix_sparse,
        buf.x0,
        state.shift.p,
        use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                  : static_cast<const void*>(state.wkv_state.p),
        state.elapsed.p,
        workspace->lt.p,
        out.values.p,
        adapter_mode,
        adapter_table_p,
        adapter_row_slot_p,
        workspace->adapter_latent.p,
        adapter_signature};
    if (verify) {
      key.verify_rows = T;
      key.features = verify->features;
      key.shifts = verify->shifts;
      key.prefixes = verify->wkv;
    }
    key.partials = partials;

    const bool log_graph = hip_graph_log_enabled();
    graph_launched = try_run_cached_graph(
        workspace->decode_graphs, key, 256, stream,
        [&](bool capturing) { enqueue_hip_forward_body(ctx, capturing); },
        /*query_nodes=*/log_graph,
        [&](std::size_t graph_nodes) {
          if (log_graph) {
            std::fprintf(stderr, "[hip] captured decode graph B=%d S=%d adapter=%d nodes=%zu verify_rows=%d\n",
                         B, S, adapter_mode, graph_nodes, key.verify_rows);
          }
        },
        [&](const char* reason) {
          if (!workspace->decode_graphs.capture_failed) {
            std::fprintf(stderr, "[hip] decode graph disabled on this workspace: %s\n", reason);
          }
        });
  }

  if (!graph_launched) {
    enqueue_hip_forward_body(ctx, false);
  }
  if (sync_stream) {
    check_hip(hipStreamSynchronize(stream), "sync backend stream");
    if (T == 1 && decode_ws_cached) cache.release(std::move(decode_ws));
  }
}

void run_backend_forward_indexed_decode(
    const HipWeights& weights,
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
  const int F = dims.ffn;
  const int active_B = static_cast<int>(token_batch.size());
  const int S = validate_indexed_decode_inputs(token_batch, slot_indices, state, use_wkv32, V);

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardWorkspace>();
  }
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  const hipStream_t stream = workspace->stream;

  RowAdapters* row_adapters = state.row_adapters ? state.row_adapters.get() : nullptr;
  if (row_adapters) refresh_row_adapters(*row_adapters, active_B, dims, stream);
  const bool packed_adapters = row_adapters && row_adapters->slots > 0;
  const rwkv7_miss::GpuLease* uniform_adapter =
      row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  if (uniform_adapter) {
    refresh_hip_uniform_table(*workspace, *uniform_adapter, state.adapter->scale, dims, stream,
                              uniform_present, uniform_max_rank);
  }

  const bool graph_eligible =
      !packed_adapters && !uniform_adapter &&
      !workspace->indexed_decode_graphs.capture_failed && hip_indexed_decode_graphs_enabled();
  const int B = graph_eligible ? select_decode_bucket(active_B) : active_B;
  const bool sparse_ffn = use_sparse_ffn(cmix_sparse, B, C, F, packed_adapters || uniform_adapter);
  half* partials = sparse_scratch(*workspace, weights, B, sparse_ffn && B > 1);

  const ArenaBuffers buf = allocate_arena_buffers(workspace->arena, B, B, dims);

  const bool use_gpu_emb = (weights.gpu_emb_ln0_f16.p != nullptr);
  auto& hmeta = workspace->host_meta[workspace->meta_slot++ & 1];
  const IndexedDecodeMetaPointers meta = stage_indexed_decode_metadata(
      token_batch, slot_indices, B, hmeta, workspace->d_decode_meta, stream);

  out.rows = S;
  out.vocab_size = V;
  out.values.resize(static_cast<std::size_t>(S) * V, "alloc indexed decode logits pool");

  if (!use_gpu_emb) {
    stage_cpu_emb_rows(weights.cpu_emb_ln0_f16, V, C, meta.h_tokens, B,
                       workspace->host_x, buf.x0, stream, "copy indexed decode emb rows");
  }

  HipForwardBodyContext ctx{};
  ctx.mode = ForwardMode::IndexedDecode;
  ctx.weights = &weights;
  ctx.workspace = workspace.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = B;
  ctx.T = 1;
  ctx.rows = B;
  ctx.output_rows = B;
  ctx.S = S;
  ctx.use_wkv32 = use_wkv32;
  ctx.sparse_ffn = sparse_ffn;
  ctx.partials = partials;
  ctx.gather_emb_in_body = use_gpu_emb;
  ctx.d_tokens = meta.d_tokens;
  ctx.d_slots = meta.d_slots;
  ctx.row_adapters = row_adapters;
  ctx.packed_adapters = packed_adapters;
  ctx.uniform_adapter = uniform_adapter;
  ctx.uniform_present = &uniform_present;
  ctx.uniform_max_rank = uniform_max_rank;

  bool graph_launched = false;
  if (graph_eligible) {
    evict_stale_adapter_graphs(*workspace);
    DecodeGraphKey key{};
    key.head_data_ptr = head_weight_data_ptr(weights.head_w);
    key.B = B;
    key.S = S;
    key.use_wkv32 = use_wkv32;
    key.cmix_sparse = cmix_sparse;
    key.x0_p = buf.x0;
    key.shift_p = state.shift.p;
    key.wkv_p = use_wkv32 ? static_cast<const void*>(state.wkv_state32.p)
                          : static_cast<const void*>(state.wkv_state.p);
    key.elapsed_p = state.elapsed.p;
    key.lt_ws_p = workspace->lt.p;
    key.out_p = out.values.p;
    key.partials = partials;
    key.d_tokens_p = meta.d_tokens;
    key.d_slot_indices_p = meta.d_slots;
    key.gpu_emb_p = use_gpu_emb ? static_cast<const void*>(weights.gpu_emb_ln0_f16.p) : nullptr;

    const bool log_graph = hip_graph_log_enabled();
    graph_launched = try_run_cached_graph(
        workspace->indexed_decode_graphs, key, 64, stream,
        [&](bool capturing) { enqueue_hip_forward_body(ctx, capturing); },
        /*query_nodes=*/log_graph,
        [&](std::size_t graph_nodes) {
          if (log_graph) {
            std::fprintf(stderr, "[hip] captured indexed decode graph B=%d S=%d nodes=%zu\n",
                         B, S, graph_nodes);
          }
        },
        [&](const char* reason) {
          if (!workspace->indexed_decode_graphs.capture_failed) {
            std::fprintf(stderr, "[hip] indexed decode graph disabled on this workspace: %s\n", reason);
          }
        });
  }

  if (!graph_launched) {
    enqueue_hip_forward_body(ctx, false);
  }
  if (sync_stream) {
    check_hip(hipStreamSynchronize(stream), "sync indexed decode stream");
  }
}

void run_backend_forward_varlen(
    const HipWeights& weights,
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
  const int F = dims.ffn;
  const VarlenForwardShape vshape = validate_varlen_batch(batch, state, use_wkv32, V);

  if (!out.backend_workspace) {
    out.backend_workspace = std::make_shared<ForwardWorkspace>();
  }
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  const hipStream_t stream = workspace->stream;

  const rwkv7_miss::GpuLease* uniform_adapter =
      state.row_adapters || !state.adapter ? nullptr : state.adapter_gpu.get();
  if (uniform_adapter && state.adapter->scale == 0.0f) uniform_adapter = nullptr;
  std::vector<std::uint8_t> uniform_present;
  int uniform_max_rank = 0;
  if (uniform_adapter) {
    refresh_hip_uniform_table(*workspace, *uniform_adapter, state.adapter->scale, dims, stream,
                              uniform_present, uniform_max_rank);
  }

  const bool sparse_ffn = use_sparse_ffn(cmix_sparse, vshape.rows, C, F, uniform_adapter != nullptr);
  half* partials = sparse_scratch(*workspace, weights, vshape.rows, sparse_ffn && vshape.rows > 1);

  const ArenaBuffers buf =
      allocate_arena_buffers(workspace->varlen_arena, vshape.rows, vshape.output_rows, dims);

  auto& hmeta = workspace->host_meta[workspace->meta_slot++ & 1];
  const VarlenMetaPointers meta = stage_varlen_metadata(
      batch, vshape, hmeta, workspace->d_varlen_meta, stream);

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
                       workspace->host_x, buf.x0, stream, "copy varlen emb rows");
  }

  HipForwardBodyContext ctx{};
  ctx.mode = ForwardMode::Varlen;
  ctx.weights = &weights;
  ctx.workspace = workspace.get();
  ctx.state = &state;
  ctx.out = &out;
  ctx.buf = &buf;
  ctx.stream = stream;
  ctx.B = 1;
  ctx.T = vshape.rows;
  ctx.rows = vshape.rows;
  ctx.output_rows = vshape.output_rows;
  ctx.S = vshape.S;
  ctx.use_wkv32 = use_wkv32;
  ctx.sparse_ffn = sparse_ffn;
  ctx.partials = partials;
  ctx.gather_emb_in_body = use_gpu_emb;
  ctx.d_tokens = meta.d_tokens;
  ctx.d_slots = meta.d_slots;
  ctx.uniform_adapter = uniform_adapter;
  ctx.uniform_present = &uniform_present;
  ctx.uniform_max_rank = uniform_max_rank;
  ctx.num_seqs = vshape.num_seqs;
  ctx.num_decode_seqs = batch.num_decode_seqs;
  ctx.max_prefill_len = vshape.max_prefill_len;
  ctx.num_outputs = vshape.num_outputs;
  ctx.d_cu_seqlens = meta.d_cu_seqlens;
  ctx.d_token_prev_slot = meta.d_token_prev_slot;
  ctx.d_seq_last_tok = meta.d_seq_last_tok;
  ctx.d_output_tok_indices = meta.d_output_tok_indices;
  ctx.d_output_slots = meta.d_output_slots;

  enqueue_hip_forward_body(ctx, false);

  if (sync_stream) {
    check_hip(hipStreamSynchronize(stream), "sync varlen stream");
  }
}

void sync_backend_workspace(const DeviceLogits& out) {
  if (!out.backend_workspace) return;
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  if (workspace && workspace->stream != nullptr) {
    check_hip(hipStreamSynchronize(workspace->stream), "sync backend stream");
  }
}

cudaStream_t backend_workspace_stream(const DeviceLogits& out) {
  if (!out.backend_workspace) return nullptr;
  auto workspace = std::static_pointer_cast<ForwardWorkspace>(out.backend_workspace);
  return workspace ? workspace->stream : nullptr;
}

WorkspaceFootprint backend_workspace_footprint(const std::shared_ptr<void>& workspace) {
  if (!workspace) return {};
  auto resources = std::static_pointer_cast<ForwardWorkspace>(workspace);
  const auto scratch = resources->adapter_latent.n * sizeof(float) +
                       resources->sparse_partials.n * sizeof(half) +
                       resources->uniform_adapter_table.n * sizeof(rwkv7_miss::Linear);
  const auto metadata = resources->dev_token_ids.n + resources->d_decode_meta.n +
                        resources->d_varlen_meta.n;
  return {(resources->arena.storage.n + resources->varlen_arena.storage.n) * sizeof(half) +
              metadata * sizeof(int32_t) + scratch,
          resources->lt.n};
}

}  // namespace rwkv7_server::modeling
