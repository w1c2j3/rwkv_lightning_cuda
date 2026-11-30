#include "server.hpp"
#include "rwkv/bf16_training/executor.hpp"
#include "rwkv/bf16_training/model.hpp"
#include "rwkv/bf16_training/ops.hpp"
#include "rwkv/bf16_training/trainer.hpp"
#include "rwkv/inference/prefix_cache_pool.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "rwkv/inference/text_stop_matcher.hpp"
#include "rwkv/inference/utf8.hpp"
#include "rwkv/io/pth_tensor.hpp"
#include "rwkv/io/pth_writer.hpp"
#include "rwkv/runtime/rwkv_adapter.hpp"
#include "rwkv/version.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#ifdef RWKV_NCCL_DP
#include "../training/nccl_dp.hpp"
#endif
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <json/json.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#else
#include <drogon/drogon.h>
#endif
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>

namespace rwkv_online_rl {
namespace {
using namespace rwkv_bf16_training;
using Clock = std::chrono::steady_clock;
struct HttpError : std::runtime_error {
  int status;
  HttpError(int code, const std::string &s)
      : std::runtime_error(s), status(code) {}
};
void require(bool value, const std::string &s) {
  if (!value)
    throw HttpError(400, s);
}
int number(const Json::Value &v, const char *key, int fallback, int low,
           int high) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isInt(), std::string(key) + " must be an integer");
  int n = v[key].asInt();
  require(n >= low && n <= high, std::string(key) + " out of range");
  return n;
}
float real(const Json::Value &v, const char *key, float fallback, float low,
           float high) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isNumeric(), std::string(key) + " must be numeric");
  float f = v[key].asFloat();
  require(std::isfinite(f) && f >= low && f <= high,
          std::string(key) + " out of range");
  return f;
}
bool flag(const Json::Value &v, const char *key, bool fallback) {
  if (!v.isMember(key))
    return fallback;
  require(v[key].isBool(), std::string(key) + " must be boolean");
  return v[key].asBool();
}
std::vector<std::string> text_stops(const Json::Value &value) {
  Json::Value list = value;
  if (value.isString()) {
    list = Json::Value(Json::arrayValue);
    list.append(value);
  }
  require(list.isArray() && list.size() <= 16,
          "stop must be a string or an array of at most 16 strings");
  std::vector<std::string> result;
  for (const auto &s : list) {
    require(s.isString() && !s.asString().empty() &&
                s.asString().size() <= 256,
            "each stop string must be 1..256 bytes");
    result.push_back(s.asString());
  }
  return result;
}
struct Options {
  std::string model, adapter, state, resume, host = "127.0.0.1",
                                             output = "online-rl-output";
#ifdef RWKV_NCCL_DP
  std::string devices;
#endif
  std::string vocab = RWKV_STATE_TUNE_DEFAULT_VOCAB, targets = "all";
  std::string gemm_mode = "bf16", cache_device = "cpu";
  std::vector<std::string> stop = {"</tool_call>", "</answer>", "\n\nUser:"};
  int port = 8848, chunk = 64, ctx = 4096, batch = 32, cache = 16, versions = 2,
      rank = 16, max_tokens = 1024, cache_memory_mb = 4096, micro_bsz = 1;
  float alpha = 16;
  bool rank_set = false, alpha_set = false, targets_set = false,
       continuous_batching = false;
};
Options parse(int argc, char **argv, bool miss, bool nora) {
  Options o;
  if (!miss)
    o.port = 8849;
  if (nora)
    o.port = 8850;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--help" || key == "-h") {
      std::cout
          << "Usage: " << argv[0]
          << " --model MODEL.pth [--adapter ADAPTER.pth] [--state STATE.pth]\n"
#ifdef RWKV_NCCL_DP
             "  [--devices 0,1,... (per-rank HTTP port = port + rank)]\n"
#endif
             "  --host 127.0.0.1 --port "
          << o.port
          << " --chunk 64 --ctx 4096 --max-batch 32\n"
             "  --micro-bsz 1 (train samples packed per pass without padding;\n"
             "    learner activation memory scales with micro-bsz * chunk)\n"
             "  --cache-capacity 16 --keep-versions 2 --output online-rl-output\n"
             "  learning_rate is required in every POST /v1/train request\n"
             "  --cache-memory-mb 4096 (global snapshot pool MiB; 0 disables)\n"
             "  --cache-device cpu|gpu (prefix cache storage; default: cpu)\n"
             "  --continuous-batching (slot-level decode scheduling for /v1/completions)\n"
             "  --cache-capacity is a GLOBAL entry limit shared by all versions\n"
             "  --gemm-mode bf16|strict (default: bf16 Tensor Cores)\n"
             "  --max-tokens 1024 (generation safety cap, not a target length)\n"
             "  --stop JSON (default: [\"</tool_call>\",\"</answer>\",\"\\n\\nUser:\"])\n"
             "  --vocab PATH --rank 16 --alpha 16 --targets all (inferred from "
             "cold adapter)\n"
             "  --version, -v prints the version and exits\n";
      if (nora)
        std::cout << "  NoRA-init: random column-normalized A, zero B; trains "
                     "both. alpha must equal rank.\n";
      std::exit(0);
    }
    if (rwkv::is_version_flag(key))
      std::exit(rwkv::print_version(
#ifdef RWKV_NCCL_DP
          nora   ? "rwkv_nora_tune_server_dp"
          : miss ? "rwkv_miss_tune_server_dp"
                 : "rwkv_state_tune_server_dp"
#else
          nora   ? "rwkv_nora_tune_server"
          : miss ? "rwkv_miss_tune_server"
                 : "rwkv_state_tune_server"
#endif
          ));
    if (key == "--lr")
      throw std::invalid_argument(
          "--lr was removed; send learning_rate in every POST /v1/train request");
    if (key == "--continuous-batching") {
      o.continuous_batching = true;
      continue;
    }
    if (++i >= argc)
      throw std::invalid_argument("missing value for " + key);
    std::string v = argv[i];
    auto integer = [&] {
      size_t used = 0;
      int n = std::stoi(v, &used);
      if (used != v.size())
        throw std::invalid_argument(key);
      return n;
    };
    auto floating = [&] {
      size_t used = 0;
      float n = std::stof(v, &used);
      if (used != v.size() || !std::isfinite(n))
        throw std::invalid_argument(key);
      return n;
    };
    if (key == "--model")
      o.model = v;
    else if (key == "--adapter")
      o.adapter = v;
    else if (key == "--state")
      o.state = v;
    else if (key == "--resume")
      o.resume = v;
    else if (key == "--vocab")
      o.vocab = v;
#ifdef RWKV_NCCL_DP
    else if (key == "--devices")
      o.devices = v;
#endif
    else if (key == "--host")
      o.host = v;
    else if (key == "--output")
      o.output = v;
    else if (key == "--gemm-mode")
      o.gemm_mode = v;
    else if (key == "--max-tokens")
      o.max_tokens = integer();
    else if (key == "--stop") {
      Json::Value stops;
      std::istringstream input(v);
      if (!(input >> stops))
        throw std::invalid_argument("--stop requires JSON strings");
      o.stop = text_stops(stops);
    }
    else if (key == "--port")
      o.port = integer();
    else if (key == "--chunk")
      o.chunk = integer();
    else if (key == "--ctx")
      o.ctx = integer();
    else if (key == "--max-batch")
      o.batch = integer();
    else if (key == "--micro-bsz")
      o.micro_bsz = integer();
    else if (key == "--cache-capacity")
      o.cache = integer();
    else if (key == "--cache-memory-mb")
      o.cache_memory_mb = integer();
    else if (key == "--cache-device")
      o.cache_device = v;
    else if (key == "--keep-versions")
      o.versions = integer();
    else if (key == "--rank") {
      o.rank = integer();
      o.rank_set = true;
    } else if (key == "--alpha") {
      o.alpha = floating();
      o.alpha_set = true;
    } else if (key == "--targets") {
      o.targets = v;
      o.targets_set = true;
    } else
      throw std::invalid_argument("unknown option: " + key);
  }
  if (o.model.empty() || o.port < 1 || o.port > 65535 || o.chunk < 1 ||
      o.ctx < 2 || o.chunk > o.ctx || o.chunk > 65535 || o.ctx > 1048576 ||
      o.batch < 1 || o.batch > 1024 || o.micro_bsz < 1 ||
      int64_t(o.chunk) * o.micro_bsz > 65535 || o.cache < 0 || o.versions < 1 ||
      o.cache_memory_mb < 0 || o.cache_memory_mb > 1048576 ||
      o.versions > 32 || o.rank < 1 || o.rank > 1024 ||
      (o.gemm_mode != "bf16" && o.gemm_mode != "strict" &&
       o.gemm_mode != "auto") ||
      (o.cache_device != "cpu" && o.cache_device != "gpu") ||
      o.max_tokens < 1 || o.max_tokens > 1048576)
    throw std::invalid_argument(
        "invalid model/port/chunk/ctx/batch/micro-bsz/cache/cache-memory-mb/versions/rank/gemm-mode/max-tokens");
  if (!o.alpha_set)
    o.alpha = float(o.rank);
  if (nora && o.alpha_set &&
      (o.rank_set || (o.adapter.empty() && o.resume.empty())) &&
      o.alpha != o.rank)
    throw std::invalid_argument("NoRA requires alpha/rank = 1");
  return o;
}
struct Stream {
  cudaStream_t value = nullptr;
  Stream() {
    gpu_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
              "RL stream");
  }
  ~Stream() { rwkv_gpu::check_cleanup(cudaStreamDestroy(value), "cudaStreamDestroy"); }
};
template <class T>
std::vector<T> download(const DeviceBuffer<T> &d, cudaStream_t s) {
  std::vector<T> h(d.n);
  gpu_check(cudaMemcpyAsync(h.data(), d.p, d.n * sizeof(T),
                            cudaMemcpyDeviceToHost, s),
            "download snapshot");
  gpu_check(cudaStreamSynchronize(s), "snapshot ready");
  return h;
}
template <class T>
void upload(DeviceBuffer<T> &d, const std::vector<T> &h, cudaStream_t s) {
  d.resize(h.size(), "upload snapshot");
  gpu_check(cudaMemcpyAsync(d.p, h.data(), h.size() * sizeof(T),
                            cudaMemcpyHostToDevice, s),
            "upload snapshot");
  gpu_check(cudaStreamSynchronize(s), "snapshot uploaded");
}
struct CachedState {
  bool on_gpu = false;
  std::vector<float> state, logits;
  std::vector<bf16> shifts;
  DeviceBuffer<float> d_state;
  DeviceBuffer<bf16> d_shifts;
  CachedState(size_t states, size_t shift_count, size_t vocab, bool gpu = false)
      : on_gpu(gpu), logits(vocab) {
    if (on_gpu) {
      d_state.resize(states, "gpu prefix cache state");
      d_shifts.resize(shift_count, "gpu prefix cache shifts");
    } else {
      state.resize(states);
      shifts.resize(shift_count);
    }
  }
};
struct Policy {
  std::string version, directory;
  uint64_t step = 0;
  FrozenModelView view;
  DeviceBuffer<float> initial;
  DeviceBuffer<bf16> adapter;
  bool cache_enabled = true;
};
struct Sample {
  std::vector<int> tokens;
  std::vector<float> weights;
  float temperature;
};
// Stop conditions of one completions request. A row stops on the token that
// completes a match; that token stays in tokens/logprobs and the cache.
struct StopRules {
  std::set<int> ids;
  std::vector<std::vector<int>> sequences;
  std::vector<std::string> strings;
};
// One prompt of a completions request, decoded in its own BatchDecoder row.
struct SamplingParams {
  float temperature = 1.0f;
  float top_p = 1.0f;
  int top_k = 0;
  float presence_penalty = 0.0f;
  float repetition_penalty = 0.0f;
  float penalty_decay = 0.996f;
};
struct Rollout {
  std::vector<int> prompt, generated;
  std::vector<int64_t> prefix;
  std::vector<float> logprobs;
  std::unordered_map<int, float> penalties; // sparse RWKV presence/repetition state
  std::string stop_tail; // same bounded byte suffix as the inference engine
  std::mt19937_64 rng;
  size_t cached = 0;
  int limit = 0;
  bool active = true;
  std::string finish = "length";
  Json::Value matched;
  int next = 0;
  float next_logprob = 0;
};
std::pair<int, float> sample(const float *logits, int vocab,
                             const SamplingParams &sp,
                             std::unordered_map<int, float> &penalties,
                             std::mt19937_64 &rng) {
  // Exact unmodified base-policy log_softmax(logits / temperature) for KL / train alignment.
  const float maximum = *std::max_element(logits, logits + vocab);
  double raw_sum = 0;
  for (int i = 0; i < vocab; ++i) {
    if (!std::isfinite(logits[i]))
      throw std::runtime_error("nonfinite rollout logits");
    raw_sum += std::exp((double(logits[i]) - maximum) / sp.temperature);
  }
  const double raw_log_z = std::log(raw_sum);
  const bool use_pen =
      (sp.presence_penalty > 0.0f || sp.repetition_penalty > 0.0f);
  const bool use_filter =
      sp.top_p < 1.0f || (sp.top_k > 0 && sp.top_k < vocab);

  int id = 0;
  if (!use_pen && !use_filter) {
    std::vector<float> weights(vocab);
    for (int i = 0; i < vocab; ++i)
      weights[i] = std::exp((logits[i] - maximum) / sp.temperature);
    std::discrete_distribution<int> distribution(weights.begin(), weights.end());
    id = distribution(rng);
  } else {
    // Apply sparse RWKV penalties (never penalize token 0 / <EOD>).
    std::vector<float> adj(logits, logits + vocab);
    if (use_pen && !penalties.empty()) {
      for (const auto &kv : penalties) {
        if (kv.first > 0 && kv.first < vocab)
          adj[kv.first] -= kv.second;
      }
    }
    const float adj_max = *std::max_element(adj.begin(), adj.end());
    const int k_keep =
        (sp.top_k > 0 && sp.top_k < vocab) ? sp.top_k : vocab;
    std::vector<int> idx(vocab);
    for (int i = 0; i < vocab; ++i)
      idx[i] = i;
    if (k_keep < vocab) {
      std::nth_element(idx.begin(), idx.begin() + k_keep, idx.end(),
                       [&](int a, int b) { return adj[a] > adj[b]; });
      idx.resize(k_keep);
    }
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b) { return adj[a] > adj[b]; });
    std::vector<double> probs;
    probs.reserve(idx.size());
    double sum_k = 0;
    for (int tok : idx) {
      double w = std::exp((double(adj[tok]) - adj_max) / sp.temperature);
      probs.push_back(w);
      sum_k += w;
    }
    if (sp.top_p < 1.0f && sum_k > 0.0) {
      double cum = 0.0;
      size_t keep = 0;
      for (; keep < probs.size(); ++keep) {
        cum += probs[keep] / sum_k;
        if (cum >= sp.top_p) {
          ++keep;
          break;
        }
      }
      if (keep < 1)
        keep = 1;
      idx.resize(keep);
      probs.resize(keep);
    }
    std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
    id = idx[dist(rng)];
  }
  if (use_pen) {
    if (sp.penalty_decay < 1.0f) {
      for (auto it = penalties.begin(); it != penalties.end();) {
        it->second *= sp.penalty_decay;
        if (it->second < 1e-5f)
          it = penalties.erase(it);
        else
          ++it;
      }
    }
    if (id > 0) {
      auto &p = penalties[id];
      p += (p == 0.0f ? sp.presence_penalty : sp.repetition_penalty);
    }
  }
  float logprob =
      float((double(logits[id]) - maximum) / sp.temperature - raw_log_z);
  return {id, logprob};
}
// Runs f(0..n-1) on up to hardware_concurrency threads; rethrows the first
// exception after all threads finish. f must only touch its own index.
template <class F> void parallel_for(size_t n, const F &f) {
  const size_t workers =
      std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency()));
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  auto work = [&] {
    for (size_t i; (i = next++) < n;) {
      try {
        f(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error)
          error = std::current_exception();
      }
    }
  };
  std::vector<std::thread> pool;
  for (size_t w = 1; w < workers; ++w)
    pool.emplace_back(work);
  work();
  for (auto &t : pool)
    t.join();
  if (error)
    std::rethrow_exception(error);
}

class Runtime {
  Options o_;
  bool miss_, nora_;
#ifdef RWKV_NCCL_DP
  rwkv_dp::Group *dp_ = nullptr;
#endif
  // Exactly one Model owns all backbone allocations. Views only borrow them.
  Model model_;
  Stream stream_;
  FrozenModelView learner_;
  DeviceBuffer<float> initial_, gradient_, adam_m_, adam_v_;
  DeviceBuffer<bf16> fixed_adapter_;
  std::shared_ptr<const rwkv7_miss::Package> fixed_package_;
  std::unique_ptr<rwkv_bf16_miss::Trainer> trainer_;
  std::unique_ptr<Executor> actor_exec_, learner_exec_;
  // Batched decode rows of the current completions request size; rebuilt only
  // when a request has a different number of prompts.
  FrozenModelView actor_view_;
  std::unique_ptr<BatchDecoder> decoder_;
  mutable std::mutex tok_mu_;
  rwkv7_server::TrieTokenizer tokenizer_;
  std::unique_ptr<rwkv7_server::PrefixCachePool<CachedState>> cache_;
  std::deque<std::shared_ptr<Policy>> policies_;
  // Startup policy; never retired, so clients can score against it (KL).
  std::shared_ptr<Policy> reference_;
  std::string run_id_ = rwkv7_miss::new_runtime_identity();
  uint64_t step_ = 0, version_ = 0;

  void copy(void *to, const void *from, size_t n) {
    gpu_check(
        cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, stream_.value),
        "copy policy");
  }
  void sync() {
    gpu_check(cudaStreamSynchronize(stream_.value), "RL synchronize");
  }
  std::vector<int> tokens(const Json::Value &v, size_t max) const {
    require(v.isArray() && !v.empty() && v.size() <= max,
            "tokens must be a nonempty bounded array");
    std::vector<int> result;
    result.reserve(v.size());
    for (const auto &t : v) {
      require(t.isInt() && t.asInt() >= 0 && t.asInt() < learner_.vocab,
              "token out of vocabulary");
      result.push_back(t.asInt());
    }
    return result;
  }
  std::shared_ptr<Policy> policy(const Json::Value &r) const {
    if (!r.isMember("policy_version"))
      return policies_.back();
    require(r["policy_version"].isString(), "policy_version must be a string");
    for (const auto &p : policies_)
      if (p->version == r["policy_version"].asString())
        return p;
    if (reference_->version == r["policy_version"].asString())
      return reference_;
    throw HttpError(409, "policy version is unknown or retired");
  }
  std::shared_ptr<Policy> snapshot() {
    auto p = std::make_shared<Policy>();
    p->version = run_id_ + ":" + std::to_string(version_);
    p->step = step_;
    p->view = learner_;
    p->initial.resize(initial_.n, "actor initial state");
    copy(p->initial.p, initial_.p, initial_.n * 4);
    if (trainer_)
      p->adapter = trainer_->snapshot(p->view);
    sync();
    return p;
  }
  // row < 0 caches the actor executor's state, otherwise that decoder row.
  void cache_put(Policy &p, const std::vector<int64_t> &prefix,
                 const float *logits, int row = -1) {
    if (!p.cache_enabled)
      return;
    cache_->put(p.version, prefix, [&](CachedState &c) {
      if (c.on_gpu) {
        if (row < 0) {
          gpu_check(cudaMemcpyAsync(c.d_state.p, actor_exec_->state().p,
                                    c.d_state.n * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream_.value),
                    "cache gpu state");
          gpu_check(cudaMemcpyAsync(c.d_shifts.p, actor_exec_->shifts().p,
                                    c.d_shifts.n * sizeof(bf16),
                                    cudaMemcpyDeviceToDevice, stream_.value),
                    "cache gpu shifts");
          sync();
        } else
          decoder_->copy_out(row, c.d_state.p, c.d_shifts.p);
      } else {
        if (row < 0) {
          gpu_check(cudaMemcpyAsync(c.state.data(), actor_exec_->state().p,
                                    c.state.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_.value),
                    "cache state");
          gpu_check(cudaMemcpyAsync(c.shifts.data(), actor_exec_->shifts().p,
                                    c.shifts.size() * sizeof(bf16),
                                    cudaMemcpyDeviceToHost, stream_.value),
                    "cache shifts");
          sync();
        } else
          decoder_->download(row, c.state, c.shifts);
      }
      std::copy_n(logits, c.logits.size(), c.logits.data());
    });
  }
  StopRules stop_rules(const Json::Value &r) const {
    StopRules rules;
    const bool numeric = r.isMember("stop_token_ids") ||
                         r.isMember("stop_token_sequences");
    require(!r.isMember("stop") || !numeric,
            "stop and token stop rules are mutually exclusive");
    if (r.isMember("stop_token_ids")) {
      require(r["stop_token_ids"].isArray(), "stop_token_ids must be an array");
      for (const auto &id : r["stop_token_ids"]) {
        require(id.isInt() && id.asInt() >= 0 && id.asInt() < learner_.vocab,
                "invalid stop token");
        rules.ids.insert(id.asInt());
      }
    }
    if (r.isMember("stop_token_sequences")) {
      const auto &list = r["stop_token_sequences"];
      require(list.isArray() && list.size() <= 16,
              "stop_token_sequences must be an array of at most 16 sequences");
      for (const auto &sequence : list) {
        require(sequence.isArray() && !sequence.empty() && sequence.size() <= 64,
                "each stop token sequence must hold 1..64 tokens");
        rules.sequences.push_back(tokens(sequence, 64));
      }
    }
    if (r.isMember("stop"))
      rules.strings = text_stops(r["stop"]);
    else if (!numeric)
      rules.strings = o_.stop;
    return rules;
  }
  // Checks the newest generated token; matches only generated tokens/text.
  bool stopped(const StopRules &rules,
               const rwkv7_server::TextStopMatcher &matcher, Rollout &row) const {
    const int id = row.generated.back();
    if (rules.ids.count(id)) {
      row.matched = id;
      return true;
    }
    for (const auto &sequence : rules.sequences)
      if (row.generated.size() >= sequence.size() &&
          std::equal(sequence.rbegin(), sequence.rend(),
                     row.generated.rbegin())) {
        row.matched = Json::Value(Json::arrayValue);
        for (int t : sequence)
          row.matched.append(t);
        return true;
      }
    // Reuse inference semantics exactly: match only the generated suffix at
    // a token boundary, preserving raw UTF-8 bytes and request order.
    std::string piece;
    {
      std::lock_guard<std::mutex> lock(tok_mu_);
      piece = tokenizer_.decode(id);
    }
    auto matched = matcher.append(row.stop_tail, piece);
    if (!matched.empty()) {
      row.matched = std::move(matched);
      row.stop_tail.clear();
      return true;
    }
    return false;
  }

  // State-mode optimizer checkpoint: the FP32 trainable state, both Adam
  // moments and the step. MiSS mode uses Trainer::checkpoint() instead.
  std::vector<std::pair<const char *, DeviceBuffer<float> *>>
  state_training_tensors() {
    return {{"initial_state", &initial_}, {"adam_m", &adam_m_},
            {"adam_v", &adam_v_}};
  }
  void save_state_training(const std::string &dir) {
    const auto temp = dir + ".tmp";
    if (std::filesystem::exists(dir) || std::filesystem::exists(temp))
      throw HttpError(409, "checkpoint destination exists");
    std::filesystem::create_directories(temp);
    try {
      std::vector<llm_infer::WriteTensor> ts;
      for (auto [name, buffer] : state_training_tensors()) {
        llm_infer::WriteTensor t{name, {int(buffer->n)}, false, {}};
        t.data.resize(buffer->n * 4);
        gpu_check(cudaMemcpyAsync(t.data.data(), buffer->p, buffer->n * 4,
                                  cudaMemcpyDeviceToHost, stream_.value),
                  "download checkpoint");
        sync();
        ts.push_back(std::move(t));
      }
      llm_infer::write_pth(temp + "/training.pth", ts);
      Json::Value m;
      m["kind"] = "online_rl_state_checkpoint";
      m["format_version"] = 1;
      m["step"] = Json::UInt64(step_);
      m["base_fingerprint"] = model_.base_fingerprint();
      m["tensor_digest"] =
          rwkv_bf16_miss::fingerprint_file(temp + "/training.pth");
      std::ofstream f(temp + "/checkpoint.json");
      f << m;
      f.close();
      if (!f)
        throw std::runtime_error("failed to write checkpoint metadata");
      std::filesystem::rename(temp, dir);
    } catch (...) {
      std::filesystem::remove_all(temp);
      throw;
    }
  }
  uint64_t load_state_training(const std::string &dir) {
    Json::Value m;
    std::ifstream f(dir + "/checkpoint.json");
    if (!f || !(f >> m) || m["kind"] != "online_rl_state_checkpoint" ||
        m["format_version"] != 1 || !m["step"].isUInt64())
      throw std::runtime_error("--resume needs a state-mode online RL checkpoint");
    if (m["base_fingerprint"].asString() != model_.base_fingerprint())
      throw std::runtime_error("checkpoint backbone fingerprint mismatch");
    if (m["tensor_digest"].asString() !=
        rwkv_bf16_miss::fingerprint_file(dir + "/training.pth"))
      throw std::runtime_error("checkpoint digest mismatch");
    auto a = llm_infer::PthArchive::open(dir + "/training.pth", true);
    if (!a.ok())
      throw std::runtime_error(a.status().message());
    auto records = llm_infer::parse_pth_tensor_records(a.value());
    if (!records.ok())
      throw std::runtime_error(records.status().message());
    for (auto [name, buffer] : state_training_tensors()) {
      const llm_infer::TensorRecord *record = nullptr;
      for (const auto &t : records.value())
        if (t.name == name)
          record = &t;
      if (!record || record->shape != std::vector<int64_t>{int64_t(buffer->n)} ||
          record->dtype != llm_infer::TensorDType::kFloat32)
        throw std::runtime_error(std::string("checkpoint tensor mismatch: ") +
                                 name);
      auto d = llm_infer::load_tensor_select(a.value(), *record, false, false,
                                             true);
      if (!d.ok())
        throw std::runtime_error(d.status().message());
      for (float x : d.value().values)
        if (!std::isfinite(x))
          throw std::runtime_error("nonfinite checkpoint");
      upload(*buffer, d.value().values, stream_.value);
    }
    return m["step"].asUInt64();
  }

public:
#ifdef RWKV_NCCL_DP
  Runtime(Options o, bool miss, bool nora, rwkv_dp::Group *dp = nullptr)
      : o_(std::move(o)), miss_(miss), nora_(nora), dp_(dp), model_(o_.model),
        learner_(model_.state_tuning_model_view()) {
#else
  Runtime(Options o, bool miss, bool nora)
      : o_(std::move(o)), miss_(miss), nora_(nora), model_(o_.model),
        learner_(model_.state_tuning_model_view()) {
#endif
    if (tokenizer_.load(o_.vocab) != rwkv7_server::kTokenizerSuccess)
      throw std::runtime_error("failed to load vocabulary");
    const size_t states = size_t(learner_.layers) * learner_.heads * 4096;
    const size_t shifts = size_t(learner_.layers) * 2 * learner_.channels;
    const size_t vocab = learner_.vocab;
    const size_t entry_bytes = (states + vocab) * sizeof(float) +
                               shifts * sizeof(bf16);
    const bool gpu_cache = (o_.cache_device == "gpu");
    cache_ = std::make_unique<rwkv7_server::PrefixCachePool<CachedState>>(
        size_t(o_.cache), size_t(o_.cache_memory_mb) * 1024 * 1024,
        entry_bytes, [states, shifts, vocab, gpu_cache] {
          return std::make_shared<CachedState>(states, shifts, vocab, gpu_cache);
        });
    if (!o_.resume.empty()) {
      const auto dir = std::filesystem::path(o_.resume);
      if (!std::filesystem::is_directory(dir / "training"))
        throw std::invalid_argument(
            "--resume needs a publish directory saved with checkpoint:true");
      if (o_.adapter.empty() && std::filesystem::exists(dir / "adapter.pth"))
        o_.adapter = (dir / "adapter.pth").string();
      if (o_.state.empty() && std::filesystem::exists(dir / "state.pth"))
        o_.state = (dir / "state.pth").string();
    }
    initial_.resize(size_t(learner_.layers) * learner_.heads * 4096,
                    "learner initial state");
    initial_.zero("zero initial state");
    if (!o_.state.empty())
      initial_ = model_.load_state(o_.state);
    std::shared_ptr<const rwkv7_miss::Package> package;
    if (!o_.adapter.empty()) {
      package = rwkv7_miss::load_package(o_.adapter);
      if (package->base != model_.base_fingerprint())
        throw std::invalid_argument("adapter backbone fingerprint mismatch");
      if (!o_.rank_set)
        o_.rank = package->manifest["rank"].asInt();
      if (!o_.alpha_set)
        o_.alpha = package->manifest["alpha"].asFloat();
      if (!o_.targets_set) {
        std::set<int> selected;
        for (const auto &t : package->tensors)
          selected.insert(t.target);
        o_.targets.clear();
        for (int t : selected) {
          if (!o_.targets.empty())
            o_.targets += ",";
          o_.targets += rwkv_bf16_miss::target_names[t];
        }
      }
    }
    if (miss_ && !o_.resume.empty() && !o_.targets_set) {
      // A fresh run may save "all" (or a user-ordered list), whereas an
      // exported package enumerates targets in canonical order. Restore the
      // original spelling before the trainer's exact config comparison.
      // load_adapter below still checks every selected tensor and dimension.
      std::ifstream file(std::filesystem::path(o_.resume) / "training" /
                          "checkpoint.json");
      Json::Value checkpoint;
      if (!file || !(file >> checkpoint) ||
          !checkpoint["config"]["targets"].isString())
        throw std::invalid_argument("invalid adapter resume target metadata");
      o_.targets = checkpoint["config"]["targets"].asString();
    }
    if (miss_) {
      Json::Value config;
      config["base_fingerprint"] = model_.base_fingerprint();
      // Trainer::resume() compares this whole object with the checkpoint's.
      config["training_dtype"] = "bfloat16";
      config["kind"] = "online_rl";
      if (nora_) {
        config["method"] = "nora";
        config["initialization"] = "nora_init";
      }
      config["rank"] = o_.rank;
      config["alpha"] = o_.alpha;
      config["targets"] = o_.targets;
      trainer_ = std::make_unique<rwkv_bf16_miss::Trainer>(
          learner_, o_.rank, o_.alpha, o_.targets, o_.chunk * o_.micro_bsz,
          config,
          stream_.value);
      if (package)
        trainer_->load_adapter(*package);
    } else {
      for (auto *d : {&gradient_, &adam_m_, &adam_v_}) {
        d->resize(initial_.n, "state Adam");
        d->zero("zero state Adam");
      }
      if (package) {
        fixed_package_ = package;
        std::vector<bf16> values(package->data.size());
        for (size_t i = 0; i < values.size(); ++i)
          values[i] =
              to_bf16(package->manifest["dtype"] == "bfloat16"
                          ? llm_infer::bf16_bits_to_float(package->data[i])
                          : llm_infer::f16_bits_to_float(package->data[i]));
        upload(fixed_adapter_, values, stream_.value);
        for (const auto &t : package->tensors) {
          if (t.layer >= learner_.layers)
            throw std::invalid_argument("adapter layer mismatch");
          auto &b = learner_.blocks[t.layer];
          if (t.in !=
                  (t.target == rwkv_bf16_miss::FfnValue ? b.ffn : b.channels) ||
              t.out !=
                  (t.target == rwkv_bf16_miss::FfnKey ? b.ffn : b.channels))
            throw std::invalid_argument("adapter dimensions mismatch");
          b.miss[t.target] = {t.in,
                              t.out,
                              t.rank,
                              package->scale,
                              fixed_adapter_.p + t.offset,
                              nullptr,
                              package->manifest["method"] == "nora"
                                  ? fixed_adapter_.p + t.a_offset
                                  : nullptr,
                              nullptr};
        }
      }
    }
    learner_exec_ = std::make_unique<Executor>(learner_, o_.chunk,
                                               stream_.value, o_.micro_bsz);
    auto actor_view = learner_;
    for (auto &b : actor_view.blocks)
      for (auto &linear : b.miss) {
        linear.gradient = nullptr;
        linear.gradient_a = nullptr;
      }
    actor_exec_ =
        std::make_unique<Executor>(actor_view, o_.chunk, stream_.value);
    actor_view_ = actor_view;
    if (trainer_)
      trainer_->bind_tapes(learner_exec_->tapes());
    if (!o_.resume.empty()) {
      const auto dir = (std::filesystem::path(o_.resume) / "training").string();
      if (trainer_) {
        int epoch = 0;
        uint64_t row = 0;
        trainer_->resume(dir, step_, epoch, row, initial_.p, initial_.n);
      } else
        step_ = load_state_training(dir);
      std::cout << "Resumed optimizer state at step " << step_ << std::endl;
    }
    policies_.push_back(snapshot());
    reference_ = policies_.back();
  }
  Json::Value health() const {
    Json::Value r;
    r["status"] = "ok";
    r["mode"] = nora_ ? "nora" : miss_ ? "miss" : "state";
    r["dtype"] = "bfloat16";
    r["wkv_kernel"] = "rwkv7_statepassing_clampw";
    r["wkv_io_dtype"] = "bfloat16";
    r["wkv_state_dtype"] = "float32";
    r["gemm_mode"] = o_.gemm_mode;
#ifdef RWKV_USE_HIP
    if (o_.gemm_mode == "strict")
      r["gemm_tile_rows"] = 32;
    else if (o_.gemm_mode == "bf16")
      r["gemm_pinned_rows"] = 64;
#else
    // One pinned cuBLASLt kernel per shape, chosen for 64-row GEMMs.
    if (o_.gemm_mode != "auto")
      r["gemm_pinned_rows"] = 64;
#endif
    r["backbone_loads"] = 1;
    r["step"] = Json::UInt64(step_);
    r["policy_version"] = policies_.back()->version;
    r["published_step"] = Json::UInt64(policies_.back()->step);
    r["reference_version"] = reference_->version;
    r["reference_step"] = Json::UInt64(reference_->step);
    r["reference_cache_enabled"] =
        reference_->cache_enabled && cache_->capacity() > 0;
    r["reference_cached_prefixes"] =
        Json::UInt64(cache_->size(reference_->version));
    r["reference_cache_bytes"] =
        Json::UInt64(cache_->size(reference_->version) * cache_->entry_bytes());
    auto &cache = r["cache"];
    cache["scope"] = "global";
    cache["device"] = o_.cache_device;
    cache["eviction_policy"] = "lru";
    cache["capacity"] = o_.cache;
    cache["effective_capacity"] = Json::UInt64(cache_->capacity());
    cache["memory_limit_bytes"] = Json::UInt64(cache_->memory_limit());
    cache["entry_bytes"] = Json::UInt64(cache_->entry_bytes());
    cache["cached_prefixes"] = Json::UInt64(cache_->size());
    cache["used_bytes"] = Json::UInt64(cache_->used_bytes());
    cache["allocated_slots"] = Json::UInt64(cache_->allocated_slots());
    cache["allocated_bytes"] = Json::UInt64(cache_->allocated_bytes());
    cache["free_slots"] = Json::UInt64(cache_->allocated_slots() - cache_->size());
    cache["hits"] = Json::UInt64(cache_->hits());
    cache["misses"] = Json::UInt64(cache_->misses());
    cache["evictions"] = Json::UInt64(cache_->evictions());
    cache["retired_prefixes"] = Json::UInt64(cache_->retired());
    cache["skipped_inserts"] = Json::UInt64(cache_->skipped());
    r["chunk"] = o_.chunk;
    r["ctx"] = o_.ctx;
    r["vocab_size"] = learner_.vocab;
#ifdef RWKV_NCCL_DP
    r["dp_rank"] = dp_ ? rwkv_dp::rank() : 0;
    r["dp_world_size"] = dp_ ? rwkv_dp::size() : 1;
#else
    r["dp_rank"] = 0;
    r["dp_world_size"] = 1;
#endif
    r["max_batch"] = o_.batch;
    r["micro_bsz"] = o_.micro_bsz;
    r["continuous_batching"] = o_.continuous_batching;
    r["default_max_tokens"] = o_.max_tokens;
    r["default_stop"] = Json::Value(Json::arrayValue);
    for (const auto &stop : o_.stop)
      r["default_stop"].append(stop);
    r["policies"] = Json::Value(Json::arrayValue);
    for (const auto &p : policies_) {
      Json::Value v;
      v["version"] = p->version;
      v["step"] = Json::UInt64(p->step);
      v["cache_enabled"] = p->cache_enabled && cache_->capacity() > 0;
      v["cached_prefixes"] = Json::UInt64(cache_->size(p->version));
      v["cache_bytes"] =
          Json::UInt64(cache_->size(p->version) * cache_->entry_bytes());
      r["policies"].append(v);
    }
    return r;
  }
  Json::Value tokenize(const Json::Value &r) {
    require(r["text"].isString(), "text must be a string");
    std::vector<int> ids;
    {
      std::lock_guard<std::mutex> lock(tok_mu_);
      ids = tokenizer_.encode(r["text"].asString());
    }
    Json::Value out;
    out["tokens"] = Json::Value(Json::arrayValue);
    for (int t : ids)
      out["tokens"].append(t);
    return out;
  }
  Json::Value detokenize(const Json::Value &r) {
    auto ids = tokens(r["tokens"], o_.ctx);
    std::string text;
    {
      std::lock_guard<std::mutex> lock(tok_mu_);
      text = tokenizer_.decode(ids);
    }
    Json::Value out;
    out["text"] = rwkv7_server::take_complete_utf8(text, true);
    return out;
  }
  Json::Value completions(const Json::Value &r) {
    auto p = policy(r);
    const auto &prompts = r["prompts"];
    require(prompts.isArray() && !prompts.empty() &&
                prompts.size() <= unsigned(o_.batch),
            "invalid prompts batch");
    const int requested_max_new =
        number(r, "max_tokens", o_.max_tokens, 0, 1048576);
    int max_new = 0, active = 0;
    float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = real(r, "top_p", 1.0f, 0.01f, 1.0f);
    sp.top_k = number(r, "top_k", 0, 0, 1048576);
    sp.presence_penalty = real(r, "presence_penalty", 0.0f, 0.0f, 10.0f);
    sp.repetition_penalty = real(r, "repetition_penalty", 0.0f, 0.0f, 10.0f);
    sp.penalty_decay = real(r, "penalty_decay", 0.996f, 0.5f, 1.0f);
    bool use_cache = flag(r, "use_cache", true) && p->cache_enabled &&
                     cache_->capacity() > 0;
    const StopRules rules = stop_rules(r);
    const rwkv7_server::TextStopMatcher matcher(rules.strings);
    require(!r.isMember("seed") || r["seed"].isUInt64(),
            "seed must be a nonnegative integer");
    // Row i draws from its own stream seeded by (seed, i), so a prompt's
    // sample does not depend on the other prompts in the request.
    const uint64_t seed =
        r.isMember("seed")
            ? r["seed"].asUInt64()
            : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    std::vector<Rollout> rows(prompts.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      auto &row = rows[i];
      row.prompt = tokens(prompts[Json::ArrayIndex(i)], o_.ctx);
      // A safety cap need not fit in the remaining context. Stop each row
      // at its own capacity, without truncating any existing history.
      row.limit = std::min(requested_max_new, o_.ctx - int(row.prompt.size()));
      row.active = row.limit > 0;
      active += row.active;
      max_new = std::max(max_new, row.limit);
      std::seed_seq seq{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i)};
      row.rng.seed(seq);
    }
    auto started = Clock::now();
    const int V = learner_.vocab, B = int(rows.size());
    // Prefill each prompt with the batch=1 executor (and its prefix cache),
    // then move its state into decoder row i.
    if (max_new > 0 && (!decoder_ || decoder_->rows() != B)) {
      decoder_.reset();
      decoder_ = std::make_unique<BatchDecoder>(actor_view_, B, stream_.value);
    }
    std::vector<float> logits(size_t(B) * V);
    for (int i = 0; i < B; ++i) {
      auto &row = rows[i];
      row.prefix.assign(row.prompt.begin(), row.prompt.end());
      auto hit = use_cache ? cache_->find(p->version, row.prefix)
                           : rwkv7_server::PrefixCache<CachedState>::Match{};
      std::vector<float> last;
      if (hit.value) {
        if (hit.value->on_gpu) {
          copy(actor_exec_->state().p, hit.value->d_state.p,
               hit.value->d_state.n * sizeof(float));
          copy(actor_exec_->shifts().p, hit.value->d_shifts.p,
               hit.value->d_shifts.n * sizeof(bf16));
          sync();
        } else {
          upload(actor_exec_->state(), hit.value->state, stream_.value);
          upload(actor_exec_->shifts(), hit.value->shifts, stream_.value);
        }
        last = hit.value->logits;
      } else
        actor_exec_->reset(p->initial.p);
      // GPU uploads are synchronized; release the reader before the pool may
      // recycle this buffer for a longer prefix (also works with one slot).
      hit.value.reset();
      for (size_t off = hit.length; off < row.prompt.size(); off += o_.chunk)
        actor_exec_->prefill(
            p->view, row.prompt.data() + off,
            int(std::min(size_t(o_.chunk), row.prompt.size() - off)),
            off + o_.chunk >= row.prompt.size() ? LogitsMode::Last
                                                : LogitsMode::None);
      if (hit.length < row.prompt.size()) {
        last = actor_exec_->last_logits();
        if (use_cache)
          cache_put(*p, row.prefix, last.data());
      }
      row.cached = hit.length;
      std::copy(last.begin(), last.end(), logits.begin() + size_t(i) * V);
      if (max_new > 0)
        decoder_->load(i, actor_exec_->state().p, actor_exec_->shifts().p);
    }
    sync();
    std::vector<int> feed(B, 0);
    for (int j = 0; j < max_new && active; ++j) {
      parallel_for(rows.size(), [&](size_t i) {
        auto &row = rows[i];
        if (row.active)
          std::tie(row.next, row.next_logprob) =
              sample(logits.data() + i * V, V, sp, row.penalties, row.rng);
      });
      for (int i = 0; i < B; ++i) {
        auto &row = rows[i];
        if (!row.active)
          continue; // finished rows keep stepping on their last token
        row.generated.push_back(row.next);
        row.logprobs.push_back(row.next_logprob);
        row.prefix.push_back(row.next);
        feed[i] = row.next;
      }
      // Advance through the FINAL generated token too: the cached state and
      // next-token logits must describe the entire returned token history.
      decoder_->forward(p->view, feed.data());
      logits = decoder_->logits();
      for (int i = 0; i < B; ++i) {
        auto &row = rows[i];
        if (!row.active)
          continue;
        const bool stop = stopped(rules, matcher, row);
        if (stop)
          row.finish = "stop";
        if (stop || int(row.generated.size()) == row.limit) {
          row.active = false;
          --active;
          if (use_cache)
            cache_put(*p, row.prefix, logits.data() + size_t(i) * V, i);
        }
      }
    }
    Json::Value out;
    out["policy_version"] = p->version;
    out["step"] = Json::UInt64(p->step);
    out["temperature"] = temperature;
    out["max_tokens"] = requested_max_new;
    out["completions"] = Json::Value(Json::arrayValue);
    size_t cached = 0, prefilled = 0, generated = 0;
    for (const auto &row : rows) {
      Json::Value item;
      item["tokens"] = Json::Value(Json::arrayValue);
      item["logprobs"] = Json::Value(Json::arrayValue);
      for (size_t k = 0; k < row.generated.size(); ++k) {
        item["tokens"].append(row.generated[k]);
        item["logprobs"].append(row.logprobs[k]);
      }
      item["cached_prompt_tokens"] = Json::UInt64(row.cached);
      item["prefill_tokens"] = Json::UInt64(row.prompt.size() - row.cached);
      item["finish_reason"] = row.finish;
      item["max_tokens"] = row.limit;
      const bool truncated = requested_max_new > 0 && row.finish == "length";
      item["truncated"] = truncated;
      if (truncated)
        item["truncation_reason"] =
            row.limit < requested_max_new ? "context_length" : "max_tokens";
      if (!row.matched.isNull())
        item["matched_stop"] = row.matched;
      std::string text;
      {
        std::lock_guard<std::mutex> lock(tok_mu_);
        text = tokenizer_.decode(row.generated);
      }
      item["text"] = rwkv7_server::take_complete_utf8(text, true);
      out["completions"].append(item);
      cached += row.cached;
      prefilled += row.prompt.size() - row.cached;
      generated += row.generated.size();
    }
    out["cached_prompt_tokens"] = Json::UInt64(cached);
    out["prefill_tokens"] = Json::UInt64(prefilled);
    out["generated_tokens"] = Json::UInt64(generated);
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  // ---------------- Continuous Batching Engine (Worker thread only) ----------------
  struct CbBatch {
    std::shared_ptr<Policy> policy;
    float temperature = 1.0f;
    SamplingParams sp;
    StopRules rules;
    rwkv7_server::TextStopMatcher matcher;
    int requested_max_new = 0;
    bool use_cache = true;
    uint64_t seed = 0;
    Clock::time_point started;
    std::vector<Json::Value> items;
    std::vector<size_t> cached_vec, prefill_vec, gen_vec;
    size_t remaining = 0;
    std::function<void(int, const Json::Value &)> respond;
    explicit CbBatch(const std::vector<std::string> &stops) : matcher(stops) {}
  };
  struct CbPendingPrompt {
    std::shared_ptr<CbBatch> batch;
    size_t orig_idx = 0;
    std::vector<int> prompt;
    int limit = 0;
  };
  struct CbSlot {
    bool busy = false;
    std::shared_ptr<CbBatch> batch;
    size_t orig_idx = 0;
    Rollout row;
    std::vector<float> cur_logits;
  };
  std::deque<CbPendingPrompt> cb_pending_;
  std::vector<CbSlot> cb_slots_;
  std::shared_ptr<Policy> cb_policy_;
  int cb_active_ = 0;

  void cb_finish_batch_if_ready(const std::shared_ptr<CbBatch> &b) {
    if (--b->remaining != 0)
      return;
    Json::Value out;
    out["policy_version"] = b->policy->version;
    out["step"] = Json::UInt64(b->policy->step);
    out["temperature"] = b->temperature;
    out["max_tokens"] = b->requested_max_new;
    out["completions"] = Json::Value(Json::arrayValue);
    size_t cached = 0, prefilled = 0, generated = 0;
    for (size_t i = 0; i < b->items.size(); ++i) {
      out["completions"].append(std::move(b->items[i]));
      cached += b->cached_vec[i];
      prefilled += b->prefill_vec[i];
      generated += b->gen_vec[i];
    }
    out["cached_prompt_tokens"] = Json::UInt64(cached);
    out["prefill_tokens"] = Json::UInt64(prefilled);
    out["generated_tokens"] = Json::UInt64(generated);
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - b->started).count();
    b->respond(200, out);
  }

  Json::Value cb_build_item(const Rollout &row, int requested_max_new) const {
    Json::Value item;
    item["tokens"] = Json::Value(Json::arrayValue);
    item["logprobs"] = Json::Value(Json::arrayValue);
    for (size_t k = 0; k < row.generated.size(); ++k) {
      item["tokens"].append(row.generated[k]);
      item["logprobs"].append(row.logprobs[k]);
    }
    item["cached_prompt_tokens"] = Json::UInt64(row.cached);
    item["prefill_tokens"] = Json::UInt64(row.prompt.size() - row.cached);
    item["finish_reason"] = row.finish;
    item["max_tokens"] = row.limit;
    const bool truncated = requested_max_new > 0 && row.finish == "length";
    item["truncated"] = truncated;
    if (truncated)
      item["truncation_reason"] =
          row.limit < requested_max_new ? "context_length" : "max_tokens";
    if (!row.matched.isNull())
      item["matched_stop"] = row.matched;
    std::string text;
    {
      std::lock_guard<std::mutex> lock(tok_mu_);
      text = tokenizer_.decode(row.generated);
    }
    item["text"] = rwkv7_server::take_complete_utf8(text, true);
    return item;
  }

  int cb_active_slots() const { return cb_active_; }
  bool cb_has_pending() const { return !cb_pending_.empty(); }

  void cb_enqueue_request(const Json::Value &r,
                          std::function<void(int, const Json::Value &)> respond) {
    try {
      auto p = policy(r);
      const auto &prompts = r["prompts"];
      require(prompts.isArray() && !prompts.empty() &&
                  prompts.size() <= unsigned(o_.batch),
              "invalid prompts batch");
      const int requested_max_new =
          number(r, "max_tokens", o_.max_tokens, 0, 1048576);
      float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
      SamplingParams sp;
      sp.temperature = temperature;
      sp.top_p = real(r, "top_p", 1.0f, 0.01f, 1.0f);
      sp.top_k = number(r, "top_k", 0, 0, 1048576);
      sp.presence_penalty = real(r, "presence_penalty", 0.0f, 0.0f, 10.0f);
      sp.repetition_penalty = real(r, "repetition_penalty", 0.0f, 0.0f, 10.0f);
      sp.penalty_decay = real(r, "penalty_decay", 0.996f, 0.5f, 1.0f);
      bool use_cache = flag(r, "use_cache", true) && p->cache_enabled &&
                       cache_->capacity() > 0;
      StopRules rules = stop_rules(r);
      require(!r.isMember("seed") || r["seed"].isUInt64(),
              "seed must be a nonnegative integer");
      const uint64_t seed =
          r.isMember("seed")
              ? r["seed"].asUInt64()
              : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
      auto batch = std::make_shared<CbBatch>(rules.strings);
      batch->policy = std::move(p);
      batch->temperature = temperature;
      batch->sp = sp;
      batch->rules = std::move(rules);
      batch->requested_max_new = requested_max_new;
      batch->use_cache = use_cache;
      batch->seed = seed;
      batch->started = Clock::now();
      const size_t n = prompts.size();
      batch->items.resize(n);
      batch->cached_vec.assign(n, 0);
      batch->prefill_vec.assign(n, 0);
      batch->gen_vec.assign(n, 0);
      batch->remaining = n;
      batch->respond = std::move(respond);

      std::vector<CbPendingPrompt> items;
      items.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        CbPendingPrompt pp;
        pp.batch = batch;
        pp.orig_idx = i;
        pp.prompt = tokens(prompts[Json::ArrayIndex(i)], o_.ctx);
        pp.limit = std::min(requested_max_new, o_.ctx - int(pp.prompt.size()));
        items.push_back(std::move(pp));
      }
      for (auto &pp : items)
        cb_pending_.push_back(std::move(pp));
    } catch (const HttpError &e) {
      Json::Value err;
      err["error"] = e.what();
      respond(e.status, err);
    } catch (const std::exception &e) {
      Json::Value err;
      err["error"] = e.what();
      respond(500, err);
    }
  }

  void cb_admit_pending() {
    if (cb_slots_.empty())
      cb_slots_.resize(size_t(o_.batch));
    while (!cb_pending_.empty() && cb_active_ < o_.batch) {
      auto &front = cb_pending_.front();
      if (cb_active_ > 0 && cb_policy_ &&
          front.batch->policy->version != cb_policy_->version)
        break;
      CbPendingPrompt pp = std::move(front);
      cb_pending_.pop_front();
      if (cb_active_ == 0)
        cb_policy_ = pp.batch->policy;

      int slot_idx = -1;
      for (int s = 0; s < o_.batch; ++s) {
        if (!cb_slots_[size_t(s)].busy) {
          slot_idx = s;
          break;
        }
      }
      if (slot_idx < 0)
        break;

      auto &b = *pp.batch;
      auto &p = b.policy;
      Rollout row;
      row.prompt = std::move(pp.prompt);
      row.limit = pp.limit;
      row.active = row.limit > 0;
      std::seed_seq seq{uint32_t(b.seed), uint32_t(b.seed >> 32),
                        uint32_t(pp.orig_idx)};
      row.rng.seed(seq);
      row.prefix.assign(row.prompt.begin(), row.prompt.end());

      auto hit = b.use_cache ? cache_->find(p->version, row.prefix)
                             : rwkv7_server::PrefixCache<CachedState>::Match{};
      std::vector<float> last;
      if (hit.value) {
        if (hit.value->on_gpu) {
          copy(actor_exec_->state().p, hit.value->d_state.p,
               hit.value->d_state.n * sizeof(float));
          copy(actor_exec_->shifts().p, hit.value->d_shifts.p,
               hit.value->d_shifts.n * sizeof(bf16));
          sync();
        } else {
          upload(actor_exec_->state(), hit.value->state, stream_.value);
          upload(actor_exec_->shifts(), hit.value->shifts, stream_.value);
        }
        last = hit.value->logits;
      } else
        actor_exec_->reset(p->initial.p);
      hit.value.reset();

      for (size_t off = hit.length; off < row.prompt.size(); off += o_.chunk)
        actor_exec_->prefill(
            p->view, row.prompt.data() + off,
            int(std::min(size_t(o_.chunk), row.prompt.size() - off)),
            off + o_.chunk >= row.prompt.size() ? LogitsMode::Last
                                                : LogitsMode::None);
      if (hit.length < row.prompt.size()) {
        last = actor_exec_->last_logits();
        if (b.use_cache)
          cache_put(*p, row.prefix, last.data());
      }
      row.cached = hit.length;

      if (row.limit <= 0) {
        b.items[pp.orig_idx] = cb_build_item(row, b.requested_max_new);
        b.cached_vec[pp.orig_idx] = row.cached;
        b.prefill_vec[pp.orig_idx] = row.prompt.size() - row.cached;
        b.gen_vec[pp.orig_idx] = 0;
        cb_finish_batch_if_ready(pp.batch);
        continue;
      }

      if (!decoder_ || decoder_->rows() != o_.batch) {
        decoder_.reset();
        decoder_ =
            std::make_unique<BatchDecoder>(actor_view_, o_.batch, stream_.value);
      }
      decoder_->load(slot_idx, actor_exec_->state().p, actor_exec_->shifts().p);
      sync();

      auto &slot = cb_slots_[size_t(slot_idx)];
      slot.busy = true;
      slot.batch = pp.batch;
      slot.orig_idx = pp.orig_idx;
      slot.row = std::move(row);
      slot.cur_logits = std::move(last);
      ++cb_active_;
    }
  }

  void cb_step() {
    if (cb_active_ <= 0)
      return;
    const int V = learner_.vocab;
    const int B = o_.batch;
    std::vector<int> active_indices;
    active_indices.reserve(size_t(cb_active_));
    for (int s = 0; s < B; ++s) {
      if (cb_slots_[size_t(s)].busy)
        active_indices.push_back(s);
    }
    parallel_for(active_indices.size(), [&](size_t k) {
      auto &slot = cb_slots_[size_t(active_indices[k])];
      std::tie(slot.row.next, slot.row.next_logprob) = sample(
          slot.cur_logits.data(), V, slot.batch->sp, slot.row.penalties,
          slot.row.rng);
    });
    std::vector<int> feed(size_t(B), 0);
    for (int s : active_indices) {
      auto &slot = cb_slots_[size_t(s)];
      slot.row.generated.push_back(slot.row.next);
      slot.row.logprobs.push_back(slot.row.next_logprob);
      slot.row.prefix.push_back(slot.row.next);
      feed[size_t(s)] = slot.row.next;
    }
    decoder_->forward(cb_policy_->view, feed.data());
    std::vector<float> logits = decoder_->logits();
    for (int s : active_indices) {
      auto &slot = cb_slots_[size_t(s)];
      const float *row_logits = logits.data() + size_t(s) * V;
      const bool stop = stopped(slot.batch->rules, slot.batch->matcher, slot.row);
      if (stop)
        slot.row.finish = "stop";
      if (stop || int(slot.row.generated.size()) == slot.row.limit) {
        slot.row.active = false;
        if (slot.batch->use_cache)
          cache_put(*cb_policy_, slot.row.prefix, row_logits, s);
        auto b = std::move(slot.batch);
        const size_t oi = slot.orig_idx;
        b->items[oi] = cb_build_item(slot.row, b->requested_max_new);
        b->cached_vec[oi] = slot.row.cached;
        b->prefill_vec[oi] = slot.row.prompt.size() - slot.row.cached;
        b->gen_vec[oi] = slot.row.generated.size();
        slot.busy = false;
        slot.row = Rollout{};
        slot.cur_logits.clear();
        --cb_active_;
        cb_finish_batch_if_ready(b);
      } else {
        slot.cur_logits.assign(row_logits, row_logits + V);
      }
    }
    if (cb_active_ == 0)
      cb_policy_.reset();
  }

  // Teacher-forced log probabilities under one policy, e.g. the reference
  // policy for a client-side KL penalty.
  Json::Value logprobs(const Json::Value &r) {
    auto p = policy(r);
    const auto &sequences = r["sequences"];
    require(sequences.isArray() && !sequences.empty() &&
                sequences.size() <= unsigned(o_.batch),
            "invalid sequences batch");
    float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
    std::vector<std::vector<int>> batch;
    for (const auto &v : sequences) {
      batch.push_back(tokens(v, o_.ctx));
      require(batch.back().size() >= 2, "each sequence needs two tokens");
    }
    auto started = Clock::now();
    Json::Value out;
    out["policy_version"] = p->version;
    out["step"] = Json::UInt64(p->step);
    out["temperature"] = temperature;
    out["logprobs"] = Json::Value(Json::arrayValue);
    for (const auto &ids : batch) {
      Json::Value row(Json::arrayValue);
      for (float v : actor_exec_->score(p->view, ids, p->initial.p, temperature))
        row.append(v);
      out["logprobs"].append(row);
    }
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  float accumulate_gradients(const std::vector<Sample> &batch, size_t global_kept) {
    float loss = 0;
    if (trainer_)
      trainer_->zero_gradient();
    else
      gpu_check(cudaMemsetAsync(gradient_.p, 0, gradient_.n * sizeof(float),
                                stream_.value), "clear state gradient");
    // One CE temperature per packed pass: group equal temperatures, keeping
    // request order within each group.
    std::vector<size_t> order(batch.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return batch[a].temperature < batch[b].temperature;
    });
    const size_t lanes = size_t(learner_exec_->lanes());
    for (size_t first = 0; first < order.size();) {
      const float temperature = batch[order[first]].temperature;
      size_t last = first;
      while (last < order.size() && last - first < lanes &&
             batch[order[last]].temperature == temperature)
        ++last;
      if (lanes == 1) {
        const auto &s = batch[order[first]];
        loss += learner_exec_->backward(learner_, s.tokens, s.weights,
                                        initial_.p, global_kept, temperature);
      } else {
        std::vector<std::vector<int>> tokens;
        std::vector<std::vector<float>> weights;
        for (size_t i = first; i < last; ++i) {
          tokens.push_back(batch[order[i]].tokens);
          weights.push_back(batch[order[i]].weights);
        }
        loss += learner_exec_->backward_packed(
            learner_, tokens, weights, initial_.p, global_kept, temperature);
      }
      // Add samples in request order, one lane at a time, so packing
      // reproduces per-sample accumulation bit for bit.
      if (!miss_) {
        const size_t lane = size_t(learner_.heads) * 4096;
        for (size_t b = 0; b < last - first; ++b)
          for (int l = 0; l < learner_.layers; ++l)
            reduce_state_gradient_f32(
                stream_.value, 1, learner_.heads, 64,
                learner_exec_->lane_state_gradients() +
                    (size_t(l) * lanes + b) * lane,
                gradient_.p + size_t(l) * lane, true);
      }
      first = last;
    }
    return loss;
  }
  Json::Value train(const Json::Value &r) {
    require(r["policy_version"].isString(),
            "train requires policy_version from rollout");
    auto p = policy(r);
    if (p != policies_.back() || p->step != step_)
      throw HttpError(409, "stale rollout: publish the learner and collect a "
                           "new on-policy batch");
    const auto &rows = r["samples"];
#ifdef RWKV_NCCL_DP
    const bool dp_active = dp_ != nullptr;
#else
    const bool dp_active = false;
#endif
    require(rows.isArray() && (dp_active || !rows.empty()) &&
                rows.size() <= unsigned(o_.batch),
            "invalid training batch");
    require(r.isMember("learning_rate"),
            "train requires learning_rate for every step");
    const float lr = real(r, "learning_rate", 0.0f, 1e-12f, 10.0f);
    float temperature = real(r, "temperature", 1.0f, 0.01f, 100.0f);
    std::vector<Sample> batch;
    size_t kept = 0, positions = 0;
    bool any_weight = false;
    for (const auto &row : rows) {
      require(row.isObject(), "sample must be an object");
      Sample s;
      s.temperature = real(row, "temperature", temperature, 0.01f, 100.0f);
      auto append = [&](const Json::Value &turn, const Json::Value &fallback) {
        require(turn.isObject(), "turn must be an object");
        auto ids = tokens(turn["tokens"], o_.ctx);
        const auto &mask = turn["loss_mask"];
        require(mask.isArray() && mask.size() == ids.size(),
                "loss_mask must align with tokens");
        const auto &adv =
            turn.isMember("advantages") ? turn["advantages"] : fallback;
        require(adv.isNumeric() || (adv.isArray() && adv.size() == ids.size()),
                "advantages must be a signed scalar or token-aligned array");
        require(s.tokens.size() + ids.size() <= size_t(o_.ctx),
                "training history of " +
                    std::to_string(s.tokens.size() + ids.size()) +
                    " tokens exceeds ctx " + std::to_string(o_.ctx) +
                    "; no truncation is performed (raise --ctx)");
        for (size_t i = 0; i < ids.size(); ++i) {
          const auto &m = mask[Json::ArrayIndex(i)];
          require(m.isBool() ||
                      (m.isInt() && (m.asInt() == 0 || m.asInt() == 1)),
                  "loss_mask entries must be boolean or 0/1");
          const auto &a = adv.isArray() ? adv[Json::ArrayIndex(i)] : adv;
          require(a.isNumeric() && std::isfinite(a.asFloat()) &&
                      std::abs(a.asFloat()) <= 1e6f,
                  "invalid signed advantage");
          bool selected = m.asBool() && !s.tokens.empty();
          if (selected)
            ++kept;
          float weight = selected ? a.asFloat() : 0.0f;
          any_weight |= weight != 0;
          s.tokens.push_back(ids[i]);
          s.weights.push_back(weight);
        }
      };
      if (row.isMember("turns")) {
        require(!row.isMember("tokens") && row["turns"].isArray() &&
                    !row["turns"].empty(),
                "use tokens or nonempty turns");
        require(!row["advantages"].isArray(),
                "multi-turn sample-level advantages must be scalar; put arrays "
                "inside each turn");
        for (const auto &turn : row["turns"])
          append(turn, row["advantages"]);
      } else
        append(row, Json::Value());
      require(s.tokens.size() >= 2,
              "training sample needs at least two tokens");
      positions += s.tokens.size() - 1;
      batch.push_back(std::move(s));
    }
    size_t global_kept = kept;
#ifdef RWKV_NCCL_DP
    if (dp_) {
      require(r.isMember("global_trained_tokens") &&
                  r["global_trained_tokens"].isUInt64(),
              "DP train requires global_trained_tokens");
      global_kept = r["global_trained_tokens"].asUInt64();
      require(global_kept > 0, "global_trained_tokens must be > 0");
      any_weight = dp_->sum_loss(any_weight ? 1.0f : 0.0f, stream_.value) > 0;
    } else
#endif
    {
      require(kept > 0, "batch has no selected prediction targets");
    }
    Json::Value out;
    out["policy_version"] = p->version;
    out["trained_tokens"] = Json::UInt64(kept);
    out["total_tokens"] = Json::UInt64(positions);
    out["learning_rate"] = lr;
    auto started = Clock::now();
    float loss = 0;
    double grad_norm = 0;
    if (any_weight) {
#ifdef RWKV_NCCL_DP
      if (dp_) {
        std::exception_ptr failure;
        try {
          loss = accumulate_gradients(batch, global_kept);
          sync();
        } catch (...) {
          // Peers must reach the same collective even if a local window OOMs.
          failure = std::current_exception();
          loss = std::numeric_limits<float>::quiet_NaN();
        }
        loss = dp_->sum_loss(loss, stream_.value);
        if (failure)
          std::rethrow_exception(failure);
        if (!std::isfinite(loss))
          throw std::runtime_error("DP backward failed or produced nonfinite loss; optimizer not executed");
        if (trainer_)
          dp_->sum(trainer_->gradient_data(), trainer_->gradient_size(), stream_.value);
        else
          dp_->sum(gradient_.p, gradient_.n, stream_.value);
      } else
#endif
      {
        loss = accumulate_gradients(batch, global_kept);
        if (!std::isfinite(loss))
          throw std::runtime_error("nonfinite batch loss; optimizer not executed");
      }
      if (trainer_)
        grad_norm = trainer_->update(lr, step_ + 1);
      else {
        // Accumulate samples on GPU and transfer only once for validation.
        const auto accumulated = download(gradient_, stream_.value);
        for (float v : accumulated) {
          if (!std::isfinite(v) || std::abs(v) > 1e18f)
            throw std::runtime_error(
                "nonfinite/overflow state gradient; optimizer not executed");
          grad_norm += double(v) * v;
        }
        grad_norm = std::sqrt(grad_norm);
        AdamConfig adam;
        adam.learning_rate = lr;
        adam_update_state_f32(stream_.value, initial_.p, gradient_.p, adam_m_.p,
                              adam_v_.p, initial_.n, step_ + 1, adam, true);
      }
      sync();
      ++step_;
    }
    out["updated"] = any_weight;
    out["publish_required"] = any_weight;
    out["step"] = Json::UInt64(step_);
    out["loss"] = loss;
    out["grad_norm"] = grad_norm;
    out["seconds"] =
        std::chrono::duration<double>(Clock::now() - started).count();
    return out;
  }
  Json::Value publish(const Json::Value &r) {
    require(r["expected_step"].isUInt64(), "publish requires expected_step");
    if (r["expected_step"].asUInt64() != step_)
      throw HttpError(409, "learner step changed");
    // checkpoint:true implies save and adds the optimizer state.
    bool checkpoint = flag(r, "checkpoint", false);
    bool save = flag(r, "save", false) || checkpoint;
    const bool changed = policies_.back()->step != step_;
    std::shared_ptr<Policy> next;
    if (changed) {
      ++version_;
      next = snapshot();
    } else
      next = policies_.back();
    Json::Value out;
    if (!next->directory.empty())
      out["directory"] = next->directory;
#ifdef RWKV_NCCL_DP
    const bool primary = !dp_ || rwkv_dp::rank() == 0;
#else
    const bool primary = true;
#endif
    if (save && next->directory.empty() && primary) {
      auto file_id = run_id_;
      std::replace(file_id.begin(), file_id.end(), ':', '_');
      const auto dir = std::filesystem::path(o_.output) /
                       (file_id + "-step-" + std::to_string(step_));
      const auto temp = dir.string() + ".tmp";
      if (std::filesystem::exists(dir) || std::filesystem::exists(temp))
        throw HttpError(409, "policy export destination exists");
      std::filesystem::create_directories(temp);
      try {
        save_state_checkpoint_pth(temp + "/state.pth", stream_.value,
                                  learner_.layers, learner_.heads, 64,
                                  initial_.p);
        if (trainer_)
          trainer_->export_adapter(temp + "/adapter.pth");
        else if (fixed_package_) {
          rwkv7_miss::save_adapter_pth(
              temp + "/adapter.pth", fixed_package_->manifest,
              fixed_package_->tensors, fixed_package_->data);
        }
        Json::Value meta;
        meta["policy_version"] = next->version;
        meta["step"] = Json::UInt64(step_);
        meta["mode"] = nora_ ? "nora" : miss_ ? "miss" : "state";
        meta["gemm_mode"] = o_.gemm_mode;
        meta["base_fingerprint"] = model_.base_fingerprint();
        std::ofstream f(temp + "/policy.json");
        f << meta;
        f.close();
        if (!f)
          throw std::runtime_error("failed to write policy metadata");
        std::filesystem::rename(temp, dir);
        next->directory = dir.string();
        out["directory"] = next->directory;
      } catch (...) {
        std::filesystem::remove_all(temp);
        throw;
      }
    }
    if (checkpoint && primary) {
      const auto dir = std::filesystem::path(next->directory) / "training";
      if (!std::filesystem::exists(dir)) {
        if (trainer_)
          trainer_->checkpoint(dir.string(), step_, 0, 0, initial_.p,
                               initial_.n);
        else
          save_state_training(dir.string());
      }
      out["checkpoint"] = dir.string();
    }
    // The single worker finishes old requests before this atomic publication.
    // Retained versions share one bounded cache. Reference weights survive
    // retirement for KL scoring, but their rollout prefixes must not survive
    // or repopulate an otherwise retired namespace.
    if (changed)
      policies_.push_back(std::move(next));
    while (policies_.size() > size_t(o_.versions)) {
      auto &retired = policies_.front();
      retired->cache_enabled = false;
      cache_->erase_identity(retired->version);
      policies_.pop_front();
    }
    out["policy_version"] = policies_.back()->version;
    out["step"] = Json::UInt64(step_);
    return out;
  }
};

// Bounded single GPU worker: Drogon IO loops only enqueue/deliver JSON. This
// intentionally serializes rollout, train and publish without duplicate models
// or concurrent access to reusable CUDA workspaces.
class Worker {
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> queue_;
  std::deque<std::pair<Json::Value, std::function<void(int, const Json::Value &)>>> comp_queue_;
  bool stop_ = false;
  std::thread thread_;

public:
  Worker(const std::string &gemm_mode, Runtime *rt, bool continuous_batching) {
    int dev = 0;
    gpu_check(cudaGetDevice(&dev), "Worker query device");
    const bool consistent = gemm_mode != "auto";
    const bool tensor_cores = gemm_mode == "bf16";
    thread_ = std::thread([this, consistent, tensor_cores, dev, rt,
                           continuous_batching] {
      gpu_check(cudaSetDevice(dev), "Worker bind device");
      set_consistent_forward(consistent, tensor_cores);
      for (;;) {
        if (!continuous_batching) {
          std::function<void()> job;
          {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty())
              return;
            job = std::move(queue_.front());
            queue_.pop_front();
          }
          job();
          continue;
        }
        std::function<void()> ctrl_job;
        std::deque<std::pair<Json::Value, std::function<void(int, const Json::Value &)>>> new_comps;
        bool has_ctrl = false;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          if (rt->cb_active_slots() == 0 && !rt->cb_has_pending()) {
            cv_.wait(lock, [&] {
              return stop_ || !queue_.empty() || !comp_queue_.empty();
            });
          }
          if (stop_ && queue_.empty() && comp_queue_.empty() &&
              rt->cb_active_slots() == 0 && !rt->cb_has_pending())
            return;
          if (!queue_.empty() && rt->cb_active_slots() == 0 &&
              !rt->cb_has_pending()) {
            ctrl_job = std::move(queue_.front());
            queue_.pop_front();
          } else {
            has_ctrl = !queue_.empty();
            if (!has_ctrl && !comp_queue_.empty())
              new_comps.swap(comp_queue_);
          }
        }
        if (ctrl_job) {
          ctrl_job();
          continue;
        }
        while (!new_comps.empty()) {
          auto item = std::move(new_comps.front());
          new_comps.pop_front();
          rt->cb_enqueue_request(item.first, std::move(item.second));
        }
        if (!has_ctrl)
          rt->cb_admit_pending();
        if (rt->cb_active_slots() > 0)
          rt->cb_step();
      }
    });
  }
  ~Worker() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }
  bool enqueue(std::function<void()> job) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || queue_.size() >= 256)
      return false;
    queue_.push_back(std::move(job));
    cv_.notify_one();
    return true;
  }
  bool enqueue_completion(
      Json::Value req,
      std::function<void(int, const Json::Value &)> respond) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || comp_queue_.size() >= 256)
      return false;
    comp_queue_.emplace_back(std::move(req), std::move(respond));
    cv_.notify_one();
    return true;
  }
};
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
std::string status_text(int status) {
  switch (status) {
  case 200:
    return "OK";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 405:
    return "Method Not Allowed";
  case 409:
    return "Conflict";
  case 500:
    return "Internal Server Error";
  case 503:
    return "Service Unavailable";
  default:
    return "Error";
  }
}

bool write_all(int fd, const char *buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, buf + off, len - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

void send_json(int fd, const Json::Value &body, int status = 200) {
  Json::StreamWriterBuilder wb;
  wb["indentation"] = "";
  std::string payload = Json::writeString(wb, body);
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << ' ' << status_text(status) << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << payload.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  std::string h = hdr.str();
  if (write_all(fd, h.data(), h.size()))
    write_all(fd, payload.data(), payload.size());
  ::shutdown(fd, SHUT_WR);
  ::close(fd);
}

std::string to_lower_ascii(std::string s) {
  for (char &c : s)
    if (c >= 'A' && c <= 'Z')
      c = static_cast<char>(c - 'A' + 'a');
  return s;
}

bool read_exact(int fd, std::string &out, size_t needed) {
  while (out.size() < needed) {
    char tmp[65536];
    size_t want = std::min(sizeof(tmp), needed - out.size());
    ssize_t n = ::recv(fd, tmp, want, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR)
        continue;
      return false;
    }
    out.append(tmp, static_cast<size_t>(n));
  }
  return true;
}
#else
void respond(const std::function<void(const drogon::HttpResponsePtr &)> &cb,
             const Json::Value &body, int status = 200) {
  auto response = drogon::HttpResponse::newHttpJsonResponse(body);
  response->setStatusCode(static_cast<drogon::HttpStatusCode>(status));
  cb(response);
}
#endif
} // namespace
int run(int argc, char **argv, bool miss, bool nora) {
  try {
    Options o = parse(argc, argv, miss, nora);
#ifdef RWKV_ONLINE_RL_POSIX_HTTP
    std::signal(SIGPIPE, SIG_IGN);
#ifdef RWKV_NCCL_DP
    std::unique_ptr<rwkv_dp::Group> dp_group;
    if (!o.devices.empty()) {
      const int launch_status = rwkv_dp::launch(o.devices);
      if (launch_status >= 0)
        return launch_status;
      dp_group = std::make_unique<rwkv_dp::Group>();
      o.port += rwkv_dp::rank();
    }
    Runtime runtime(o, miss, nora, dp_group.get());
#else
    Runtime runtime(o, miss, nora);
#endif
    Worker worker(o.gemm_mode, &runtime, o.continuous_batching);

    int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0)
      throw std::runtime_error("socket() failed");
    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(o.port));
    if (o.host == "0.0.0.0" || o.host.empty())
      addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr) != 1) {
      ::close(server_fd);
      throw std::runtime_error("invalid IPv4 host: " + o.host);
    }
    if (::bind(server_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) <
        0) {
      ::close(server_fd);
      throw std::runtime_error("bind() failed on " + o.host + ":" +
                               std::to_string(o.port));
    }
    if (::listen(server_fd, 128) < 0) {
      ::close(server_fd);
      throw std::runtime_error("listen() failed");
    }

#ifdef RWKV_NCCL_DP
    if (dp_group) {
      std::cout << "Online RL " << (nora ? "NoRA" : miss ? "MiSS" : "state")
                << " DP rank=" << rwkv_dp::rank() << '/' << rwkv_dp::size()
                << " ready http://" << o.host << ':' << o.port << std::endl;
    } else
#endif
    {
      std::cout << "Online RL " << (nora ? "NoRA" : miss ? "MiSS" : "state")
                << " ready http://" << o.host << ':' << o.port << std::endl;
    }

    auto handle_client = [&](int cfd) {
      int nodelay = 1;
      ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
      std::string buf;
      buf.reserve(8192);
      size_t hdr_end = std::string::npos;
      while (buf.size() < 65536) {
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos)
          break;
        char tmp[4096];
        ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
          if (n < 0 && errno == EINTR)
            continue;
          ::close(cfd);
          return;
        }
        buf.append(tmp, static_cast<size_t>(n));
      }
      if (hdr_end == std::string::npos) {
        Json::Value err;
        err["error"] = "malformed HTTP header";
        send_json(cfd, err, 400);
        return;
      }
      std::string header_block = buf.substr(0, hdr_end);
      std::string body_str = buf.substr(hdr_end + 4);
      std::istringstream hs(header_block);
      std::string method, path, proto;
      hs >> method >> path >> proto;
      size_t qpos = path.find('?');
      if (qpos != std::string::npos)
        path = path.substr(0, qpos);

      size_t content_len = 0;
      bool expect_continue = false;
      std::string line;
      std::getline(hs, line);
      while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        auto colon = line.find(':');
        if (colon == std::string::npos)
          continue;
        std::string k = to_lower_ascii(line.substr(0, colon));
        std::string v = line.substr(colon + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
          v.erase(v.begin());
        if (k == "content-length") {
          try {
            content_len = std::stoull(v);
          } catch (...) {
            Json::Value err;
            err["error"] = "invalid Content-Length";
            send_json(cfd, err, 400);
            return;
          }
        } else if (k == "expect" &&
                   to_lower_ascii(v).find("100-continue") !=
                       std::string::npos) {
          expect_continue = true;
        }
      }
      if (content_len > 64ULL * 1024ULL * 1024ULL) {
        Json::Value err;
        err["error"] = "request body exceeds 64 MiB";
        send_json(cfd, err, 400);
        return;
      }
      if (expect_continue) {
        const char *cont = "HTTP/1.1 100 Continue\r\n\r\n";
        write_all(cfd, cont, 25);
      }
      if (!read_exact(cfd, body_str, content_len)) {
        ::close(cfd);
        return;
      }
      body_str.resize(content_len);

      Json::Value value(Json::objectValue);
      if (method == "POST") {
        Json::CharReaderBuilder rb;
        std::string errs;
        std::unique_ptr<Json::CharReader> reader(rb.newCharReader());
        if (body_str.empty() ||
            !reader->parse(body_str.data(), body_str.data() + body_str.size(),
                           &value, &errs) ||
            !value.isObject()) {
          Json::Value err;
          err["error"] = "expected a JSON object";
          send_json(cfd, err, 400);
          return;
        }
      } else if (method != "GET") {
        Json::Value err;
        err["error"] = "method not allowed";
        send_json(cfd, err, 405);
        return;
      }

      if (method == "POST" && (path == "/v1/tokenize" || path == "/v1/detokenize")) {
        try {
          send_json(cfd,
                    path == "/v1/tokenize" ? runtime.tokenize(value)
                                           : runtime.detokenize(value),
                    200);
        } catch (const HttpError &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, e.status);
        } catch (const std::exception &e) {
          Json::Value err;
          err["error"] = e.what();
          send_json(cfd, err, 500);
        }
        return;
      }
      if (o.continuous_batching && method == "POST" && path == "/v1/completions") {
        if (!worker.enqueue_completion(
                std::move(value),
                [cfd](int status, const Json::Value &body) {
                  send_json(cfd, body, status);
                })) {
          Json::Value err;
          err["error"] = "GPU completion queue is full";
          send_json(cfd, err, 503);
        }
        return;
      }
      std::function<Json::Value(const Json::Value &)> action;
      if (method == "GET" && path == "/health")
        action = [&](const Json::Value &) { return runtime.health(); };
      else if (method == "POST" && path == "/v1/completions")
        action = [&](const Json::Value &r) { return runtime.completions(r); };
      else if (method == "POST" && path == "/v1/logprobs")
        action = [&](const Json::Value &r) { return runtime.logprobs(r); };
      else if (method == "POST" && path == "/v1/train")
        action = [&](const Json::Value &r) { return runtime.train(r); };
      else if (method == "POST" && path == "/v1/publish")
        action = [&](const Json::Value &r) { return runtime.publish(r); };
      else {
        Json::Value err;
        err["error"] = "not found: " + path;
        send_json(cfd, err, 404);
        return;
      }

      if (!worker.enqueue([cfd, action = std::move(action),
                           value = std::move(value)] {
            try {
              send_json(cfd, action(value), 200);
            } catch (const HttpError &e) {
              Json::Value err;
              err["error"] = e.what();
              send_json(cfd, err, e.status);
            } catch (const std::exception &e) {
              Json::Value err;
              err["error"] = e.what();
              send_json(cfd, err, 500);
            }
          })) {
        Json::Value err;
        err["error"] = "GPU work queue is full";
        send_json(cfd, err, 503);
      }
    };

    for (;;) {
      int cfd = ::accept(server_fd, nullptr, nullptr);
      if (cfd < 0) {
        if (errno == EINTR)
          continue;
        break;
      }
      std::thread(handle_client, cfd).detach();
    }
    ::close(server_fd);
    return 0;
#else
    Runtime runtime(o, miss, nora);
    Worker worker(o.gemm_mode, &runtime, false);
    auto route = [&](const std::string &path, drogon::HttpMethod method,
                     auto action) {
      drogon::app().registerHandler(
          path,
          [&, action, method](
              const drogon::HttpRequestPtr &req,
              std::function<void(const drogon::HttpResponsePtr &)> &&callback) {
            auto body = req->getJsonObject();
            if (method == drogon::Post && (!body || !body->isObject())) {
              Json::Value error;
              error["error"] = "expected a JSON object";
              respond(callback, error, 400);
              return;
            }
            Json::Value value = body ? *body : Json::Value(Json::objectValue);
            auto cb = std::move(callback);
            if (!worker.enqueue([&, action, value = std::move(value), cb] {
                  try {
                    respond(cb, action(value));
                  } catch (const HttpError &e) {
                    Json::Value error;
                    error["error"] = e.what();
                    respond(cb, error, e.status);
                  } catch (const std::exception &e) {
                    Json::Value error;
                    error["error"] = e.what();
                    respond(cb, error, 500);
                  }
                })) {
              Json::Value error;
              error["error"] = "GPU work queue is full";
              respond(cb, error, 503);
            }
          },
          {method});
    };
    route("/health", drogon::Get,
          [&](const Json::Value &) { return runtime.health(); });
    route("/v1/tokenize", drogon::Post,
          [&](const Json::Value &r) { return runtime.tokenize(r); });
    route("/v1/detokenize", drogon::Post,
          [&](const Json::Value &r) { return runtime.detokenize(r); });
    route("/v1/completions", drogon::Post,
          [&](const Json::Value &r) { return runtime.completions(r); });
    route("/v1/logprobs", drogon::Post,
          [&](const Json::Value &r) { return runtime.logprobs(r); });
    route("/v1/train", drogon::Post,
          [&](const Json::Value &r) { return runtime.train(r); });
    route("/v1/publish", drogon::Post,
          [&](const Json::Value &r) { return runtime.publish(r); });
    std::cout << "Online RL "
              << (nora   ? "NoRA"
                  : miss ? "MiSS"
                         : "state")
              << " ready http://" << o.host << ':' << o.port << std::endl;
    drogon::app()
        // GPU jobs can run for minutes without socket traffic. Drogon's default
        // 60-second idle timeout otherwise closes a live training request.
        .setIdleConnectionTimeout(0)
        .setClientMaxBodySize(16 * 1024 * 1024)
        .setThreadNum(2)
        .addListener(o.host, o.port)
        .run();
    return 0;
#endif
  } catch (const std::exception &e) {
    std::cerr << "online RL server: " << e.what() << '\n';
    return 1;
  }
}
} // namespace rwkv_online_rl
