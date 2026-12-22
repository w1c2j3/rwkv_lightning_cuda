#include <iostream>
#include <vector>

#include "rwkv/inference/rwkv_sampler.hpp"
#include "test_common.hpp"

namespace {

rwkv7_server::DeviceLogits make_logits(const std::vector<float>& host_logits) {
  rwkv7_server::DeviceLogits logits;
  logits.rows = 1;
  logits.vocab_size = static_cast<int>(host_logits.size());
  rwkv_test::copy_host_to_device(host_logits, logits.values, "alloc sampler test logits", "copy sampler test logits");
  return logits;
}

std::vector<float> copy_penalties(const rwkv7_server::SamplerPenaltyState& state) {
  return rwkv_test::copy_device_buffer(state.penalties, "copy sampler penalties");
}

std::vector<std::uint8_t> copy_presence(const rwkv7_server::SamplerPenaltyState& state) {
  return rwkv_test::copy_device_buffer(state.presence, "copy sampler presence");
}

}  // namespace

int main() {
  try {
    if (!rwkv_test::cuda_device_available()) {
      std::cout << "rwkv_sampler_test skipped: no CUDA device available\n";
      return 0;
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({0.25f, 3.0f, 1.0f, -1.0f});
      rwkv7_server::GenerateOptions options;
      options.top_k = 0;
      options.top_p = 0.0;
      options.temperature = 1.0;
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 1);
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({0.25f, 3.0f, 1.0f, -1.0f});
      rwkv7_server::GenerateOptions options;
      options.top_k = 0;
      options.top_p = 0.0;
      options.temperature = 1.0;
      options.alpha_presence = 0.0;
      options.alpha_frequency = 0.0;

      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 1);
      auto penalties = copy_penalties(state);
      for (float penalty : penalties) {
        TEST_NEAR(penalty, 0.0, 1e-6);
      }
    }

    // Albatross two-state penalty semantics:
    //   - frequency decays by alpha_decay each step and adds alpha_frequency on hit
    //   - presence is a non-decaying binary flag adding alpha_presence whenever seen
    //   - effective logit adjustment is -(frequency + presence)
    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({100.0f, 0.0f, 0.0f, 0.0f});
      rwkv7_server::GenerateOptions options;
      options.top_k = 0;
      options.top_p = 0.0;
      options.temperature = 1.0;
      options.alpha_presence = 2.0;
      options.alpha_frequency = 5.0;
      options.alpha_decay = 0.5;

      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 0);
      auto freq = copy_penalties(state);
      auto pres = copy_presence(state);
      TEST_NEAR(freq.at(0), 5.0, 1e-4);
      TEST_NEAR(freq.at(1), 0.0, 1e-6);
      TEST_EQ(pres.at(0), std::uint8_t(1));
      TEST_EQ(pres.at(1), std::uint8_t(0));

      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 0);
      freq = copy_penalties(state);
      pres = copy_presence(state);
      TEST_NEAR(freq.at(0), 7.5, 1e-4);  // 5.0 * 0.5 + 5.0
      TEST_EQ(pres.at(0), std::uint8_t(1));

      // Sampling token 1 decays token 0's frequency but keeps its presence flag set.
      auto logits1 = make_logits({0.0f, 100.0f, 0.0f, 0.0f});
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits1, state, options), 1);
      freq = copy_penalties(state);
      pres = copy_presence(state);
      TEST_NEAR(freq.at(0), 3.75, 1e-4);
      TEST_EQ(pres.at(0), std::uint8_t(1));
      TEST_NEAR(freq.at(1), 5.0, 1e-4);
      TEST_EQ(pres.at(1), std::uint8_t(1));
    }

    // Frequency-only penalty (alpha_presence == 0) must still accumulate and penalize.
    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({10.0f, 7.0f, 0.0f, 0.0f});
      rwkv7_server::GenerateOptions options;
      options.top_k = 1;
      options.top_p = 1.0;
      options.temperature = 1.0;
      options.alpha_presence = 0.0;
      options.alpha_frequency = 4.0;
      options.alpha_decay = 0.5;

      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 0);
      // Effective logits on step 2: {10 - 4 = 6, 7, 0, 0} -> must pick token 1.
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 1);
    }

    // Presence-only penalty must never decay across steps even when alpha_decay < 1.
    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({10.0f, 8.0f, 7.0f, 0.0f});
      rwkv7_server::GenerateOptions options;
      options.top_k = 1;
      options.top_p = 1.0;
      options.temperature = 1.0;
      options.alpha_presence = 4.0;
      options.alpha_frequency = 0.0;
      options.alpha_decay = 0.25;

      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 0);
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 1);
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 2);
      // After 3 steps with decay=0.25, token 0's presence penalty is still 4.0 (10-4=6 > 8-4=4 > 7-4=3).
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, options), 0);
      auto pres = copy_presence(state);
      TEST_EQ(pres.at(0), std::uint8_t(1));
      TEST_EQ(pres.at(1), std::uint8_t(1));
      TEST_EQ(pres.at(2), std::uint8_t(1));
    }

    // Albatross greedy temperature == 0.0 works across single and row samplers; negative throws.
    {
      auto state = rwkv7_server::make_sampler_penalties(4, 2);
      auto logits1 = make_logits({0.5f, 4.0f, 1.0f, -2.0f});
      rwkv7_server::GenerateOptions opt;
      opt.temperature = 0.0;
      opt.top_k = 0;
      opt.top_p = 0.9;
      opt.alpha_presence = 0.0;
      opt.alpha_frequency = 0.0;
      auto single = rwkv7_server::make_sampler_penalties(4);
      TEST_EQ(rwkv7_server::sample_repetition_temperature_topk_topp(logits1, single, opt), 1);

      auto logits2 = make_logits({0.5f, 4.0f, 1.0f, -2.0f, -1.0f, 0.0f, 3.5f, 2.0f});
      logits2.rows = 2;
      logits2.vocab_size = 4;
      auto toks = rwkv7_server::sample_rows(logits2, state, {opt, opt}, {0, 0});
      TEST_EQ(toks.at(0), 1);
      TEST_EQ(toks.at(1), 2);

      rwkv7_server::GenerateOptions bad = opt;
      bad.temperature = -0.1;
      TEST_THROW(rwkv7_server::sample_repetition_temperature_topk_topp(logits1, single, bad));
      TEST_THROW(rwkv7_server::sample_rows(logits2, state, {bad, opt}, {0, 0}));
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4);
      auto logits = make_logits({1.0f, 2.0f, 3.0f, 4.0f});
      logits.rows = 2;
      TEST_THROW(rwkv7_server::sample_repetition_temperature_topk_topp(logits, state, rwkv7_server::GenerateOptions{}));
    }

    {
      auto state = rwkv7_server::make_sampler_penalties(4, 3);
      auto logits = make_logits({9, 0, 0, 0, 0, 9, 0, 0, 0, 0, 9, 0});
      logits.rows = 3;
      logits.vocab_size = 4;
      rwkv7_server::GenerateOptions opt;
      opt.top_k = 1;
      opt.alpha_presence = 2.0;
      auto tokens = rwkv7_server::sample_rows_indexed(logits, state, {2, 0}, {opt, opt}, {0, 0});
      TEST_EQ(tokens[0], 2);
      TEST_EQ(tokens[1], 0);
      auto penalties = copy_penalties(state);
      auto pres = copy_presence(state);
      TEST_NEAR(penalties.at(10), opt.alpha_frequency, 1e-6);
      TEST_NEAR(penalties.at(5), 0.0, 1e-6);
      TEST_EQ(pres.at(10), std::uint8_t(1));
      TEST_EQ(pres.at(0), std::uint8_t(1));
      TEST_EQ(pres.at(5), std::uint8_t(0));
    }

    // Independent parameters must agree with isolated samplers using identical
    // RNG histories, including after a slot moves during compaction.
    {
      rwkv7_server::DeviceLogits logits;
      logits.rows = 3; logits.vocab_size = 4;
      rwkv_test::copy_host_to_device(std::vector<float>{2, 1, 0, -1, 2, 1, 0, -1, 2, 1, 0, -1},
                                    logits.values, "rows", "rows");
      auto batch = rwkv7_server::make_sampler_penalties(4, 3);
      std::vector<rwkv7_server::GenerateOptions> options(3);
      std::vector<rwkv7_server::SamplerPenaltyState> isolated;
      for (int i = 0; i < 3; ++i) {
        options[i].temperature = 0.2 + i;
        options[i].top_k = i + 2;
        options[i].top_p = 0.3 + i * 0.3;
        options[i].alpha_presence = 0.5 + i;
        options[i].alpha_frequency = 0.1 * i;
        options[i].alpha_decay = 0.7 + i * 0.1;
        isolated.push_back(rwkv7_server::make_sampler_penalties(4));
        rwkv7_server::copy_sampler_row(batch, i, isolated.back(), 0);
      }
      auto single = make_logits({2, 1, 0, -1});
      for (int step = 0; step < 32; ++step) {
        auto tokens = rwkv7_server::sample_rows(logits, batch, options, {step, step, step});
        for (int i = 0; i < 3; ++i)
          TEST_EQ(tokens[i], rwkv7_server::sample_repetition_temperature_topk_topp(
              single, isolated[i], options[i]));
      }
      // A sparse, reordered subset must keep each slot's RNG and penalty history.
      for (int step = 32; step < 48; ++step) {
        auto tokens = rwkv7_server::sample_rows_indexed(
            logits, batch, {2, 0}, {options[2], options[0]}, {step, step});
        TEST_EQ(tokens[0], rwkv7_server::sample_repetition_temperature_topk_topp(
            single, isolated[2], options[2]));
        TEST_EQ(tokens[1], rwkv7_server::sample_repetition_temperature_topk_topp(
            single, isolated[0], options[0]));
      }
      auto moved = rwkv7_server::make_sampler_penalties(4, 1);
      rwkv7_server::copy_sampler_row(batch, 2, moved, 0);
      TEST_EQ(rwkv7_server::sample_rows(single, moved, {options[2]}, {48})[0],
              rwkv7_server::sample_repetition_temperature_topk_topp(single, isolated[2], options[2]));
      TEST_THROW(rwkv7_server::sample_rows(logits, batch, {options[0]}, {0}));
    }

    std::cout << "rwkv_sampler_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rwkv_sampler_test failed: " << e.what() << "\n";
    return 1;
  }
}
