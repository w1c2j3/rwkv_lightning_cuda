#pragma once

#include "adapter_table.hpp"
#include "mtp_config.hpp"
#include "rwkv/runtime/graph_capture_guard.hpp"
#include "rwkv/runtime/pinned_host_buffer.hpp"
#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"
#include "rwkv/runtime/rwkv_server_backend.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rwkv7_server::modeling {

using namespace rwkv7_fast_v4;

enum class ForwardMode {
  Dense,
  IndexedDecode,
  Varlen,
};

inline int select_decode_bucket(int active_B) {
  static constexpr int kBuckets[] = {
      1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
  for (int b : kBuckets) {
    if (b >= active_B) return b;
  }
  return ((active_B + 63) / 64) * 64;
}

inline bool env_flag_default_on(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr) return true;
  return !(v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

inline bool env_flag_default_off(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr) return false;
  return !(v[0] == '0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
}

inline const void* head_weight_data_ptr(const GpuTensor* head_w) {
  if (head_w->is_int8()) return static_cast<const void*>(head_w->i8.p);
  if (head_w->is_asym()) return static_cast<const void*>(head_w->planes.p);
  return static_cast<const void*>(head_w->f16.p);
}

// Two writers to one physical row would race in the shift, WKV or logits kernels.
inline void validate_slots(const std::vector<int32_t>& slots, int capacity) {
  std::vector<bool> used(static_cast<std::size_t>(capacity), false);
  for (int slot : slots) {
    if (slot < 0 || slot >= capacity) throw std::runtime_error("slot out of range");
    if (used[static_cast<std::size_t>(slot)]) throw std::runtime_error("duplicate destination slot");
    used[static_cast<std::size_t>(slot)] = true;
  }
}

inline void ensure_adapter_lease(GenerationState& state, const ModelDims& dims) {
  if (state.adapter && !state.adapter_gpu) {
    validate_adapter_dims(*state.adapter, dims);
    state.adapter_gpu = rwkv7_miss::adapter_cache().acquire(
        *state.adapter, &state.adapter_cold);
    if (state.adapter_cold)
      state.adapter_h2d_ms = state.adapter_gpu->h2d_ms;
  }
}

struct ArenaBuffers {
  half* x0 = nullptr;
  half* x1 = nullptr;
  half* xx0 = nullptr;
  half* xx1 = nullptr;
  half* xr = nullptr;
  half* xw = nullptr;
  half* xk = nullptr;
  half* xv = nullptr;
  half* xa = nullptr;
  half* xg = nullptr;
  half* r = nullptr;
  half* k = nullptr;
  half* v_base = nullptr;
  half* v_first = nullptr;
  half* v_out = nullptr;
  half* w1 = nullptr;
  half* a1 = nullptr;
  half* g1 = nullptr;
  half* v1 = nullptr;
  half* w12 = nullptr;
  half* a12 = nullptr;
  half* g = nullptr;
  half* w_raw = nullptr;
  half* k2 = nullptr;
  half* neg_kk = nullptr;
  half* kka = nullptr;
  half* y = nullptr;
  half* y2 = nullptr;
  half* att_out = nullptr;
  half* x_after_att = nullptr;
  half* ln2_out = nullptr;
  half* mixed = nullptr;
  half* hid = nullptr;
  half* cmix_out = nullptr;
  half* final_x = nullptr;
  half* logits_f16 = nullptr;
};

// compact_aliases=true reuses non-overlapping scratch lifetimes (21*C per row);
// compact_aliases=false keeps all scratch disjoint (31*C per row) for paths
// that fork concurrent adapter branches inside a captured graph.
inline ArenaBuffers allocate_arena_buffers(
    HalfArena& arena, int rows, int output_rows, const ModelDims& dims,
    bool compact_aliases = true) {
  const int C = dims.channels;
  const int V = dims.vocab;
  const int F = dims.ffn;
  const std::size_t row_elems = static_cast<std::size_t>(rows) * C;
  const std::size_t channel_slots = compact_aliases ? 21 : 31;
  arena.allocate(row_elems * channel_slots +
                 static_cast<std::size_t>(output_rows) * C +
                 static_cast<std::size_t>(rows) * F +
                 static_cast<std::size_t>(rows) * kLowrankMax * 4 +
                 static_cast<std::size_t>(output_rows) * V);
  ArenaBuffers b{};
  b.x0 = arena.take(row_elems, "x0");
  b.x1 = arena.take(row_elems, "x1");
  b.xx0 = arena.take(row_elems, "xx0");
  b.xx1 = arena.take(row_elems, "xx1");
  b.xr = arena.take(row_elems, "xr");
  b.xw = arena.take(row_elems, "xw");
  b.xk = arena.take(row_elems, "xk");
  b.xv = arena.take(row_elems, "xv");
  b.xa = arena.take(row_elems, "xa");
  b.xg = arena.take(row_elems, "xg");
  b.r = arena.take(row_elems, "r");
  b.k = arena.take(row_elems, "k");
  b.v_base = arena.take(row_elems, "v_base");
  b.v_first = arena.take(row_elems, "v_first");
  b.v_out = arena.take(row_elems, "v_out");
  b.w1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "w1");
  b.a1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "a1");
  b.g1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "g1");
  b.v1 = arena.take(static_cast<std::size_t>(rows) * kLowrankMax, "v1");
  b.w12 = arena.take(row_elems, "w12");
  b.a12 = arena.take(row_elems, "a12");
  b.g = arena.take(row_elems, "g");
  if (compact_aliases) {
    b.w_raw = arena.take(row_elems, "w_raw");
    b.k2 = b.xr;
    b.neg_kk = b.xw;
    b.kka = b.xk;
    b.y = b.xv;
    b.y2 = b.xa;
    b.att_out = b.xg;
    b.x_after_att = b.w12;
    b.ln2_out = b.r;
    b.mixed = b.k;
    b.hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
    b.cmix_out = b.v_base;
  } else {
    b.k2 = arena.take(row_elems, "k2");
    b.neg_kk = arena.take(row_elems, "neg_kk");
    b.kka = arena.take(row_elems, "kka");
    b.w_raw = arena.take(row_elems, "w_raw");
    b.y = arena.take(row_elems, "wkv_y");
    b.y2 = arena.take(row_elems, "tmix_out");
    b.att_out = arena.take(row_elems, "att_out");
    b.x_after_att = arena.take(row_elems, "x_after_att");
    b.ln2_out = arena.take(row_elems, "ln2_out");
    b.mixed = arena.take(row_elems, "cmix_mixed");
    b.hid = arena.take(static_cast<std::size_t>(rows) * F, "ffn_hid");
    b.cmix_out = arena.take(row_elems, "cmix_out");
  }
  b.final_x = arena.take(static_cast<std::size_t>(output_rows) * C, "final_x");
  b.logits_f16 = arena.take(static_cast<std::size_t>(output_rows) * V, "logits_f16");
  return b;
}

struct DenseForwardShape {
  int B = 0;
  int T = 0;
  int S = 0;
  int rows = 0;
  int output_rows = 0;
};

template <class EmbedIn, class VerifyOut>
inline DenseForwardShape validate_dense_forward_shape(
    const std::vector<std::vector<int64_t>>& token_batches,
    const EmbedIn* embed_in,
    const GenerationState& state,
    bool use_wkv32,
    const VerifyOut* verify) {
  DenseForwardShape s{};
  if (embed_in != nullptr) {
    if (embed_in->d_embeds == nullptr) {
      throw std::runtime_error("d_embeds must not be null");
    }
    if (embed_in->B <= 0 || embed_in->T <= 0) {
      throw std::runtime_error("embedding batch_size and seq_len must be positive");
    }
    s.B = embed_in->B;
    s.T = embed_in->T;
  } else {
    s.B = static_cast<int>(token_batches.size());
    if (s.B <= 0) {
      throw std::runtime_error("token_batches must not be empty");
    }
    s.T = static_cast<int>(token_batches.front().size());
    if (s.T <= 0) {
      throw std::runtime_error("token batch length must be positive");
    }
    for (const auto& batch : token_batches) {
      if (static_cast<int>(batch.size()) != s.T) {
        throw std::runtime_error("all token batches must share the same length");
      }
    }
  }
  if (state.batch_size != s.B) {
    throw std::runtime_error("state batch size mismatch");
  }
  // Rows per layer block: a packed decode group keeps spare slot capacity.
  s.S = state_row_stride(state);
  if (s.S < s.B) {
    throw std::runtime_error("state row capacity is smaller than the batch");
  }
  if (state.wkv32 != use_wkv32) {
    throw std::runtime_error("state wkv precision mismatch");
  }
  s.rows = s.B * s.T;
  if (verify && (s.B > mtp::MaxBatch || s.S != s.B || s.T > mtp::MaxVerifyRows ||
                 use_wkv32 || embed_in != nullptr)) {
    throw std::invalid_argument("invalid MTP verification shape");
  }
  s.output_rows = verify ? s.rows : s.B;
  return s;
}

inline int validate_indexed_decode_inputs(
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
    const GenerationState& state,
    bool use_wkv32,
    int vocab) {
  const int active_B = static_cast<int>(token_batch.size());
  if (active_B <= 0 || static_cast<int>(slot_indices.size()) != active_B) {
    throw std::runtime_error("indexed decode batch/slot size mismatch");
  }
  const int S = state_row_stride(state);
  if (S <= 0 || state.wkv32 != use_wkv32) {
    throw std::runtime_error("indexed decode state invalid or precision mismatch");
  }
  for (int i = 0; i < active_B; ++i) {
    if (token_batch[static_cast<std::size_t>(i)] < 0 ||
        token_batch[static_cast<std::size_t>(i)] >= vocab) {
      throw std::runtime_error("token id out of range");
    }
  }
  validate_slots(slot_indices, S);
  return S;
}

struct VarlenForwardShape {
  int total_tokens = 0;
  int num_seqs = 0;
  int num_outputs = 0;
  bool scattered_outputs = false;
  int S = 0;
  int max_prefill_len = 0;
  int rows = 0;
  int output_rows = 0;
};

inline VarlenForwardShape validate_varlen_batch(
    const VarlenForwardBatch& batch,
    const GenerationState& state,
    bool use_wkv32,
    int vocab) {
  VarlenForwardShape v{};
  v.total_tokens = static_cast<int>(batch.tokens.size());
  v.num_seqs = static_cast<int>(batch.slot_indices.size());
  if (v.total_tokens <= 0 || v.num_seqs <= 0 ||
      static_cast<int>(batch.cu_seqlens.size()) != v.num_seqs + 1 ||
      batch.cu_seqlens.front() != 0 || batch.cu_seqlens.back() != v.total_tokens) {
    throw std::runtime_error("invalid varlen batch metadata");
  }
  if (batch.num_decode_seqs < 0 || batch.num_decode_seqs > v.num_seqs) {
    throw std::runtime_error("invalid varlen num_decode_seqs");
  }
  v.num_outputs = static_cast<int>(batch.output_seqs.size());
  v.scattered_outputs = !batch.output_slots.empty();
  if (v.scattered_outputs && static_cast<int>(batch.output_slots.size()) != v.num_outputs) {
    throw std::runtime_error("varlen output_seqs/output_slots mismatch");
  }
  v.S = state_row_stride(state);
  if (v.S <= 0 || state.wkv32 != use_wkv32) {
    throw std::runtime_error("varlen state invalid or precision mismatch");
  }
  for (int i = 0; i < v.total_tokens; ++i) {
    if (batch.tokens[static_cast<std::size_t>(i)] < 0 ||
        batch.tokens[static_cast<std::size_t>(i)] >= vocab) {
      throw std::runtime_error("varlen token id out of range");
    }
  }
  validate_slots(batch.slot_indices, v.S);
  if (v.scattered_outputs) validate_slots(batch.output_slots, v.S);
  for (int s = 0; s < v.num_seqs; ++s) {
    const int start = batch.cu_seqlens[static_cast<std::size_t>(s)];
    const int end = batch.cu_seqlens[static_cast<std::size_t>(s + 1)];
    if (end <= start || end > v.total_tokens) {
      throw std::runtime_error("invalid varlen sequence boundary");
    }
    const int len = end - start;
    if (s < batch.num_decode_seqs) {
      if (len != 1 || start != s) throw std::runtime_error("varlen decode prefix must have length 1");
    } else if (len > v.max_prefill_len) {
      v.max_prefill_len = len;
    }
  }
  constexpr int kAlign = 16;
  v.rows = (v.total_tokens <= 8) ? v.total_tokens : ((v.total_tokens + kAlign - 1) & ~(kAlign - 1));
  v.output_rows = std::max(1, v.num_outputs);
  return v;
}

struct IndexedDecodeMetaPointers {
  const int32_t* h_tokens = nullptr;
  int32_t* d_tokens = nullptr;
  int32_t* d_slots = nullptr;
};

// Coalesce [tokens(B), slots(B)] into one pinned H2D upload (2 -> 1 DMA).
inline IndexedDecodeMetaPointers stage_indexed_decode_metadata(
    const std::vector<int64_t>& token_batch,
    const std::vector<int32_t>& slot_indices,
    int B,
    PinnedHostBuffer& host_meta,
    DeviceBuffer<int32_t>& dev_meta,
    cudaStream_t stream) {
  const int active_B = static_cast<int>(token_batch.size());
  const std::size_t meta_ints = static_cast<std::size_t>(B) * 2;
  dev_meta.resize(std::max<std::size_t>(meta_ints, 512), "alloc indexed decode meta");
  host_meta.resize(meta_ints * sizeof(int32_t));
  auto* h_tokens = reinterpret_cast<int32_t*>(host_meta.p);
  auto* h_slots = h_tokens + B;
  for (int i = 0; i < active_B; ++i) {
    h_tokens[i] = static_cast<int32_t>(token_batch[static_cast<std::size_t>(i)]);
    h_slots[i] = slot_indices[static_cast<std::size_t>(i)];
  }
  for (int i = active_B; i < B; ++i) {
    h_tokens[i] = 0;
    h_slots[i] = -1;
  }
  check_cuda(
      cudaMemcpyAsync(dev_meta.p, host_meta.p, meta_ints * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream),
      "upload indexed decode metadata");
  return {h_tokens, dev_meta.p, dev_meta.p + B};
}

struct VarlenMetaPointers {
  const int32_t* h_tokens = nullptr;
  const int32_t* d_tokens = nullptr;
  const int32_t* d_cu_seqlens = nullptr;
  const int32_t* d_slots = nullptr;
  const int32_t* d_token_prev_slot = nullptr;
  const int32_t* d_seq_last_tok = nullptr;
  const int32_t* d_output_tok_indices = nullptr;
  const int32_t* d_output_slots = nullptr;
};

// Stage all 7 varlen int32 arrays into one pinned host buffer and upload in a
// single H2D DMA (7 -> 1). Pad [total_tokens, rows) with dummy token 0 and
// prev_slot = -1 so all GEMMs run on 16-aligned M without touching real state.
inline VarlenMetaPointers stage_varlen_metadata(
    const VarlenForwardBatch& batch,
    const VarlenForwardShape& shape,
    PinnedHostBuffer& host_meta,
    DeviceBuffer<int32_t>& dev_meta,
    cudaStream_t stream) {
  const std::size_t n_tok = static_cast<std::size_t>(shape.rows);
  const std::size_t n_cu = static_cast<std::size_t>(shape.num_seqs + 1);
  const std::size_t n_seq = static_cast<std::size_t>(shape.num_seqs);
  const std::size_t n_out = static_cast<std::size_t>(shape.output_rows);
  const std::size_t off_tok = 0;
  const std::size_t off_cu = off_tok + n_tok;
  const std::size_t off_slots = off_cu + n_cu;
  const std::size_t off_prev_slot = off_slots + n_seq;
  const std::size_t off_last_tok = off_prev_slot + n_tok;
  const std::size_t off_out_tok = off_last_tok + n_seq;
  const std::size_t off_out_slots = off_out_tok + n_out;
  const std::size_t total_meta_ints = off_out_slots + n_out;

  dev_meta.resize(std::max<std::size_t>(total_meta_ints, 2048), "alloc varlen metadata");
  host_meta.resize(total_meta_ints * sizeof(int32_t));
  auto* h_base = reinterpret_cast<int32_t*>(host_meta.p);
  int32_t* h_tokens = h_base + off_tok;
  int32_t* h_cu = h_base + off_cu;
  int32_t* h_slots = h_base + off_slots;
  int32_t* h_prev_slot = h_base + off_prev_slot;
  int32_t* h_last_tok = h_base + off_last_tok;
  int32_t* h_out_tok = h_base + off_out_tok;
  int32_t* h_out_slots = h_base + off_out_slots;

  for (int i = 0; i < shape.total_tokens; ++i) {
    h_tokens[i] = static_cast<int32_t>(batch.tokens[static_cast<std::size_t>(i)]);
  }
  for (int i = shape.total_tokens; i < shape.rows; ++i) {
    h_tokens[i] = 0;
    h_prev_slot[i] = -1;
  }
  for (int s = 0; s <= shape.num_seqs; ++s) {
    h_cu[s] = batch.cu_seqlens[static_cast<std::size_t>(s)];
  }
  for (int s = 0; s < shape.num_seqs; ++s) {
    const int start = batch.cu_seqlens[static_cast<std::size_t>(s)];
    const int end = batch.cu_seqlens[static_cast<std::size_t>(s + 1)];
    const int slot = batch.slot_indices[static_cast<std::size_t>(s)];
    h_slots[s] = slot;
    h_last_tok[s] = end - 1;
    h_prev_slot[start] = slot;
    for (int t = start + 1; t < end; ++t) {
      h_prev_slot[t] = -1;
    }
  }
  if (shape.num_outputs > 0) {
    for (int i = 0; i < shape.num_outputs; ++i) {
      const int seq = batch.output_seqs[static_cast<std::size_t>(i)];
      if (seq < 0 || seq >= shape.num_seqs) throw std::runtime_error("varlen output_seq out of range");
      h_out_tok[i] = batch.cu_seqlens[static_cast<std::size_t>(seq + 1)] - 1;
      h_out_slots[i] = shape.scattered_outputs ? batch.output_slots[static_cast<std::size_t>(i)] : i;
    }
  } else {
    h_out_tok[0] = 0;
    h_out_slots[0] = -1;
  }

  check_cuda(
      cudaMemcpyAsync(dev_meta.p, host_meta.p, total_meta_ints * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream),
      "upload varlen metadata");

  const int32_t* d_base = dev_meta.p;
  return {h_tokens,
          d_base + off_tok,
          d_base + off_cu,
          d_base + off_slots,
          d_base + off_prev_slot,
          d_base + off_last_tok,
          d_base + off_out_tok,
          d_base + off_out_slots};
}

inline void stage_cpu_emb_rows(
    const std::vector<std::uint16_t>& cpu_emb_ln0_f16,
    int V,
    int C,
    const int32_t* token_ids,
    int rows,
    PinnedHostBuffer& host_x,
    half* d_x0,
    cudaStream_t stream,
    const char* copy_label) {
  if (cpu_emb_ln0_f16.size() != static_cast<std::size_t>(V) * C) {
    throw std::runtime_error("cpu emb+ln0 table is not ready");
  }
  const std::size_t host_x_bytes = static_cast<std::size_t>(rows) * C * sizeof(std::uint16_t);
  host_x.resize(host_x_bytes);
  auto* host_x_ptr = reinterpret_cast<std::uint16_t*>(host_x.p);
  for (int i = 0; i < rows; ++i) {
    const std::uint16_t* src =
        cpu_emb_ln0_f16.data() + static_cast<std::size_t>(token_ids[i]) * C;
    std::copy(src, src + C, host_x_ptr + static_cast<std::size_t>(i) * C);
  }
  check_cuda(cudaMemcpyAsync(d_x0, host_x_ptr, host_x_bytes, cudaMemcpyHostToDevice, stream),
             copy_label);
}

template <class Key, class KeyHash>
struct GraphCache {
  std::unordered_map<Key, cudaGraphExec_t, KeyHash> graphs;
  Key last_eager_key{};
  std::thread::id last_eager_thread{};
  bool has_last_eager = false;
  bool capture_failed = false;

  ~GraphCache() { clear(); }

  void clear() {
    for (auto& kv : graphs) {
      if (kv.second != nullptr) (void)cudaGraphExecDestroy(kv.second);
    }
    graphs.clear();
  }
};

struct NoopGraphCaptured {
  void operator()(std::size_t) const {}
};

struct NoopGraphFailed {
  void operator()(const char*) const {}
};

template <class Key, class KeyHash, class EnqueueFn,
          class OnCapturedFn = NoopGraphCaptured,
          class OnFailedFn = NoopGraphFailed>
inline bool try_run_cached_graph(
    GraphCache<Key, KeyHash>& cache,
    const Key& key,
    std::size_t max_entries,
    cudaStream_t stream,
    EnqueueFn&& enqueue_body,
    bool query_nodes = false,
    OnCapturedFn&& on_captured = {},
    OnFailedFn&& on_failed = {}) {
  auto git = cache.graphs.find(key);
  if (git != cache.graphs.end() && git->second != nullptr) {
    check_cuda(cudaGraphLaunch(git->second, stream), "launch cached forward graph");
    return true;
  }

  const std::thread::id cur_tid = std::this_thread::get_id();
  if (cache.has_last_eager &&
      cache.last_eager_thread == cur_tid &&
      cache.last_eager_key == key) {
    // Legacy-stream state creation must not overlap an active capture window.
    [[maybe_unused]] rwkv7_server::HipCaptureWriteGuard capture_guard;
    check_cuda(cudaStreamSynchronize(stream), "pre-capture forward sync");
    const cudaError_t cap_err =
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (cap_err == cudaSuccess) {
      cudaGraph_t graph = nullptr;
      try {
        enqueue_body(true);
      } catch (...) {
        (void)cudaStreamEndCapture(stream, &graph);
        if (graph != nullptr) (void)cudaGraphDestroy(graph);
        throw;
      }
      const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
      if (end_err == cudaSuccess && graph != nullptr) {
        std::size_t graph_nodes = 0;
        if (query_nodes) {
          (void)cudaGraphGetNodes(graph, nullptr, &graph_nodes);
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        (void)cudaGraphDestroy(graph);
        graph = nullptr;
        if (inst_err == cudaSuccess && exec != nullptr) {
          if (cache.graphs.size() >= max_entries) {
            cache.clear();
          }
          cache.graphs.emplace(key, exec);
          on_captured(graph_nodes);
          check_cuda(cudaGraphLaunch(exec, stream), "launch captured forward graph");
          return true;
        }
      }
      if (graph != nullptr) (void)cudaGraphDestroy(graph);
      (void)cudaGetLastError();
      on_failed("capture or instantiate failed");
    } else {
      (void)cudaGetLastError();
      on_failed("stream capture rejected");
    }
    cache.capture_failed = true;
  } else {
    cache.last_eager_key = key;
    cache.last_eager_thread = cur_tid;
    cache.has_last_eager = true;
  }
  return false;
}

}  // namespace rwkv7_server::modeling
