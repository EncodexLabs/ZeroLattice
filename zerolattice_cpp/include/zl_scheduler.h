#pragma once

#include "zl_engine.h"
#include "zl_grammar.h"
#include "zl_speculative.h"
#include "zl_suffix_sam.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace zl {

struct DoneInfo {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int output_tokens = 0;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int spec_steps = 0;
    bool cancelled = false;
    bool hit_max_tokens = false;
    bool thinking_truncated = false;
    bool loop_breaker_triggered = false;
    int grace_tokens_used = 0;
    std::string error;
    bool has_gdp_health = false;
    GDPHealth gdp_health{};
};

struct GenerationRequest {
    std::string request_id;
    std::vector<int64_t> prompt_ids;
    int max_new_tokens = 256;
    std::string project_id = "default";
    std::string system_prompt;
    std::string available_tools_json;
    std::string reasoning_effort = "high";
    float temperature = 0.0f;
    float min_p = 0.005f;
    int64_t seed = 20261227;
    std::vector<int64_t> eos_token_ids = {TOK_EOS};
    int think_budget = -1; // -1 = unlimited
    int priority = 0;      // 1 = high (interactive/orchestrator), 0 = normal, -1 = low (idle warmup)
    int grace_tokens_max = 2048;
    int prefix_checkpoint_tokens = 0; // optional exact page-aligned Zone-2 boundary snapshot
    bool force_tier3_checkpoint = false;
    bool json_mode = false;
    std::vector<std::string> json_schema_keys;
    bool include_gdp_health = false;

    std::function<void(int64_t)> on_token;
    std::function<void(const DoneInfo&)> on_done;

    bool cancelled = false;
    std::string error;

    // Runtime state owned strictly by ContinuousScheduler
    SessionState* session = nullptr;
    std::size_t prefill_cursor = 0;
    bool prefill_done = false;
    std::vector<int64_t> generated;
    bool done = false;
    int cache_hit_tokens = 0;
    double start_s = 0.0;
    double prefill_start_s = 0.0;
    double decode_start_s = 0.0;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int spec_steps = 0;
    bool in_think = false;
    bool closed_think_forced = false;
    bool thinking_truncated = false;
    bool loop_breaker_triggered = false;
    bool in_tool_call = false;
    bool in_code_fence = false;
    int think_start_idx = -1;
    int grace_tokens_used = 0;
    bool has_last_h = false;
    const __nv_bfloat16* d_last_h = nullptr;
    bool prefix_peek_done = false;
    uint64_t prefix_peek_gen = 0;
    std::size_t prefix_peek_hit_len = 0;
    std::unique_ptr<SuffixNGramMatcher> suffix_matcher;
    std::unique_ptr<HotSAM> hot_sam;
    std::unique_ptr<JsonGrammarGuide> grammar;
    std::mt19937_64 rng;
};

struct SchedulerMetricsSnapshot {
    uint64_t requests_total = 0;
    uint64_t requests_completed = 0;
    uint64_t requests_cancelled = 0;
    uint64_t requests_failed = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t cached_tokens_total = 0;
    uint64_t output_tokens_total = 0;
    double last_ttft_ms = 0.0;
    uint64_t spec_steps_total = 0;
    uint64_t spec_accepted_tokens_total = 0;
    uint64_t spec_throttled_steps_total = 0;
    int active_requests = 0;
    int pending_requests = 0;
    int swapped_requests = 0;
};

// Exact C++20 port of engine_v3/scheduler.py (Sarathi chunk-interleaving continuous batcher).
class ContinuousScheduler {
public:
    ContinuousScheduler(
        Engine& engine,
        int interleave_chunk_tokens = 1024,
        int decode_steps_per_chunk = 4,
        int thermal_check_every_steps = 32,
        bool enable_speculation = false,
        int spec_max_batch = 2,
        std::string spec_mode = "hybrid_k4",
        int soft_max_active = 8,
        std::string profile = "solo");

    void submit(std::shared_ptr<GenerationRequest> req);
    bool cancel_request(const std::string& request_id, const GenerationRequest* target_ptr = nullptr);
    void fail_all_inflight(const std::string& msg);
    int step();
    bool has_work() const {
        return !pending_prefill_.empty() || !fast_tail_.empty() ||
               !active_decode_.empty() || !swapped_decode_.empty();
    }

    bool enable_speculation() const { return enable_speculation_; }
    int pending_count() const { return static_cast<int>(pending_prefill_.size() + fast_tail_.size()); }
    int active_count() const { return static_cast<int>(active_decode_.size()); }
    int swapped_count() const { return static_cast<int>(swapped_decode_.size()); }
    SchedulerMetricsSnapshot metrics_snapshot() const;

private:
    int eff_max_active() const;
    void sort_pending_prefill();
    bool try_reclaim_for_prefill(const GenerationRequest& req, int need_pages, bool need_slot);
    bool try_swap_in_one();
    bool maybe_apply_grace(GenerationRequest& req);
    void prepare_session_with_prefix_hit(
        GenerationRequest& req,
        const PrefixEntry* prematched_hit = nullptr,
        bool have_prematch = false);
    void finish_req(std::shared_ptr<GenerationRequest> req, std::vector<std::shared_ptr<GenerationRequest>>* from_list);
    bool is_eos(const GenerationRequest& req, int64_t tok) const;

    Engine& eng_;
    int interleave_chunk_tokens_ = 1024;
    int decode_steps_per_chunk_ = 4;
    int thermal_check_every_steps_ = 32;
    bool enable_speculation_ = false;
    int spec_max_batch_ = 2;
    std::string spec_mode_ = "hybrid_k4";
    int soft_max_active_ = 8;
    std::string profile_ = "solo";

    std::vector<std::shared_ptr<GenerationRequest>> pending_prefill_;
    std::vector<std::shared_ptr<GenerationRequest>> fast_tail_;
    std::vector<std::shared_ptr<GenerationRequest>> active_decode_;
    std::vector<std::shared_ptr<GenerationRequest>> swapped_decode_;
    uint64_t step_counter_ = 0;

    mutable std::mutex metrics_mu_;
    SchedulerMetricsSnapshot metrics_{};
};

} // namespace zl
