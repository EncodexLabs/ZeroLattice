#include "zl_scheduler.h"
#include "zl_tier3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

namespace zl {

namespace {

inline double now_mono_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Detect >=3 total occurrences of the trailing 64-token slice inside [THINK] (checked every 8 tokens).
bool check_think_loop_64(const std::vector<int64_t>& gen, int start_idx) {
    const int s = std::max(0, start_idx);
    const int n = static_cast<int>(gen.size());
    const int len = n - s;
    if (len < 192 || (len % 8) != 0) return false;
    const int64_t* needle = gen.data() + (n - 64);
    int hits = 0;
    for (int i = s; i <= n - 128; ++i) {
        if (gen[i] == needle[0] && std::memcmp(gen.data() + i, needle, 64 * sizeof(int64_t)) == 0) {
            hits += 1;
            if (hits >= 2) return true; // >=2 prior + trailing = >=3 total repeats!
            i += 63; // non-overlapping count
        }
    }
    return false;
}

} // namespace

ContinuousScheduler::ContinuousScheduler(
    Engine& engine,
    int interleave_chunk_tokens,
    int decode_steps_per_chunk,
    int thermal_check_every_steps,
    bool enable_speculation,
    int spec_max_batch,
    std::string spec_mode,
    int soft_max_active,
    std::string profile
)
    : eng_(engine),
      interleave_chunk_tokens_(std::max(64, std::min(interleave_chunk_tokens, engine.config().prefill_chunk_size))),
      decode_steps_per_chunk_(std::max(1, decode_steps_per_chunk)),
      thermal_check_every_steps_(std::max(1, thermal_check_every_steps)),
      enable_speculation_(enable_speculation && engine.speculative() != nullptr),
      spec_max_batch_(std::max(0, spec_max_batch)),
      spec_mode_(std::move(spec_mode)),
      soft_max_active_(std::max(1, std::min(soft_max_active, Engine::kMaxB))),
      profile_(std::move(profile)) {}

int ContinuousScheduler::eff_max_active() const {
    const int hard_cap = std::min(Engine::kMaxB, eng_.config().max_active_slots);
    if (profile_ != "solo" || soft_max_active_ >= hard_cap) return hard_cap;
    if (eng_.dsa_pool().free_pages_count() < 512) return std::min(soft_max_active_, hard_cap);
    for (const auto& r : active_decode_) {
        if (r && r->prompt_ids.size() > 8192) return std::min(soft_max_active_, hard_cap);
    }
    for (const auto& r : fast_tail_) {
        if (r && r->prompt_ids.size() > 8192) return std::min(soft_max_active_, hard_cap);
    }
    for (const auto& r : pending_prefill_) {
        if (r && r->prompt_ids.size() > 8192) return std::min(soft_max_active_, hard_cap);
    }
    return hard_cap;
}

void ContinuousScheduler::sort_pending_prefill() {
    if (pending_prefill_.size() <= 1) return;
    const double now = now_mono_s();
    std::stable_sort(pending_prefill_.begin(), pending_prefill_.end(),
        [now](const std::shared_ptr<GenerationRequest>& a, const std::shared_ptr<GenerationRequest>& b) {
            const bool sa = (now - a->start_s) > 10.0;
            const bool sb = (now - b->start_s) > 10.0;
            if (sa != sb) return sa > sb;
            if (a->priority != b->priority) return a->priority > b->priority;
            if (a->prompt_ids.size() != b->prompt_ids.size()) return a->prompt_ids.size() < b->prompt_ids.size();
            return a->start_s < b->start_s;
        });
}

bool ContinuousScheduler::try_reclaim_for_prefill(const GenerationRequest& req, int need_pages, bool need_slot) {
    if (need_pages > 0 && !eng_.dsa_pool().can_alloc(req.project_id, need_pages)) {
        eng_.prefix_cache().evict_lru_for_pages(req.project_id, need_pages);
    }
    while ((need_pages > 0 && !eng_.dsa_pool().can_alloc(req.project_id, need_pages)) ||
           (need_slot && eng_.gdp_pool().free_slots_count() == 0)) {
        int victim_idx = -1;
        for (int i = 0; i < static_cast<int>(active_decode_.size()); ++i) {
            auto& cand = active_decode_[i];
            if (!cand || cand->session == nullptr || cand->session->is_swapped) continue;
            if (cand->request_id == req.request_id) continue;
            if (cand->priority > req.priority) continue;
            if (victim_idx < 0 ||
                cand->priority < active_decode_[victim_idx]->priority ||
                (cand->priority == active_decode_[victim_idx]->priority &&
                 cand->start_s < active_decode_[victim_idx]->start_s)) {
                victim_idx = i;
            }
        }
        if (victim_idx < 0) return false;
        auto victim = active_decode_[victim_idx];
        eng_.swapper().swap_out_session(*victim->session, eng_.dsa_pool(), eng_.gdp_pool());
        victim->has_last_h = false;
        victim->d_last_h = nullptr;
        active_decode_.erase(active_decode_.begin() + victim_idx);
        swapped_decode_.push_back(std::move(victim));
    }
    return true;
}

bool ContinuousScheduler::try_swap_in_one() {
    if (swapped_decode_.empty()) return false;
    if (static_cast<int>(active_decode_.size() + fast_tail_.size()) >= eff_max_active()) return false;
    if (eng_.gdp_pool().free_slots_count() == 0) return false;
    int best_idx = 0;
    for (int i = 1; i < static_cast<int>(swapped_decode_.size()); ++i) {
        if (swapped_decode_[i]->priority > swapped_decode_[best_idx]->priority ||
            (swapped_decode_[i]->priority == swapped_decode_[best_idx]->priority &&
             swapped_decode_[i]->start_s < swapped_decode_[best_idx]->start_s)) {
            best_idx = i;
        }
    }
    auto req = swapped_decode_[best_idx];
    if (!pending_prefill_.empty() && pending_prefill_.front()->priority > req->priority) return false;
    int need_p = std::max(1, SessionState::n_pages_needed(req->session ? req->session->seq_len + 1 : 1));
    if (!eng_.dsa_pool().can_alloc(req->project_id, need_p)) {
        eng_.prefix_cache().evict_lru_for_pages(req->project_id, need_p);
        if (!eng_.dsa_pool().can_alloc(req->project_id, need_p)) return false;
    }
    eng_.swapper().swap_in_session(*req->session, eng_.dsa_pool(), eng_.gdp_pool());
    req->session->d_last_target_h = eng_.last_target_h_slot(req->session->gdp_slot);
    req->session->has_last_target_h = false;
    req->has_last_h = false;
    req->d_last_h = nullptr;
    if (eng_.mtp()) eng_.mtp()->reset_slot(req->session->gdp_slot);
    swapped_decode_.erase(swapped_decode_.begin() + best_idx);
    active_decode_.push_back(std::move(req));
    return true;
}

bool ContinuousScheduler::maybe_apply_grace(GenerationRequest& req) {
    if (static_cast<int>(req.generated.size()) < req.max_new_tokens) return false;
    if (!(req.in_tool_call || req.in_code_fence)) return false;
    if (req.grace_tokens_used >= req.grace_tokens_max) return false;
    if (eng_.dsa_pool().free_pages_count() < 64) return false;
    if (req.session == nullptr || req.session->seq_len + 1 >= eng_.config().max_ctx_tokens) return false;
    req.max_new_tokens += 1;
    req.grace_tokens_used += 1;
    return true;
}

void ContinuousScheduler::submit(std::shared_ptr<GenerationRequest> req) {
    if (!req) return;
    if (req->start_s <= 0.0) req->start_s = now_mono_s();
    req->rng.seed(static_cast<uint64_t>(req->seed));
    for (const auto& r : pending_prefill_) {
        if (r && r->request_id == req->request_id) {
            req->error = "Duplicate active request_id: " + req->request_id;
            finish_req(req, nullptr);
            return;
        }
    }
    for (const auto& r : fast_tail_) {
        if (r && r->request_id == req->request_id) {
            req->error = "Duplicate active request_id: " + req->request_id;
            finish_req(req, nullptr);
            return;
        }
    }
    for (const auto& r : active_decode_) {
        if (r && r->request_id == req->request_id) {
            req->error = "Duplicate active request_id: " + req->request_id;
            finish_req(req, nullptr);
            return;
        }
    }
    for (const auto& r : swapped_decode_) {
        if (r && r->request_id == req->request_id) {
            req->error = "Duplicate active request_id: " + req->request_id;
            finish_req(req, nullptr);
            return;
        }
    }
    {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        metrics_.requests_total += 1;
    }
    pending_prefill_.push_back(std::move(req));
    sort_pending_prefill();
}

bool ContinuousScheduler::is_eos(const GenerationRequest& req, int64_t tok) const {
    for (int64_t e : req.eos_token_ids) {
        if (tok == e) return true;
    }
    return false;
}

void ContinuousScheduler::finish_req(
    std::shared_ptr<GenerationRequest> req,
    std::vector<std::shared_ptr<GenerationRequest>>* from_list
) {
    if (!req || req->done) return;
    req->done = true;
    if (from_list != nullptr) {
        auto it = std::find(from_list->begin(), from_list->end(), req);
        if (it != from_list->end()) from_list->erase(it);
    }
    DoneInfo info;
    info.prompt_tokens = static_cast<int>(req->prompt_ids.size());
    info.cached_tokens = req->cache_hit_tokens;
    info.output_tokens = static_cast<int>(req->generated.size());
    info.ttft_ms = req->ttft_ms;
    info.prefill_ms = req->prefill_ms;
    info.decode_ms = (req->decode_start_s > 0.0) ? ((now_mono_s() - req->decode_start_s) * 1000.0) : req->decode_ms;
    info.spec_steps = req->spec_steps;
    info.cancelled = req->cancelled;
    info.hit_max_tokens = (static_cast<int>(req->generated.size()) >= req->max_new_tokens) && !req->cancelled && req->error.empty();
    info.thinking_truncated = req->thinking_truncated || (req->in_think && !req->cancelled && req->error.empty());
    info.loop_breaker_triggered = req->loop_breaker_triggered;
    info.grace_tokens_used = req->grace_tokens_used;
    info.error = req->error;
    if (req->include_gdp_health && req->session != nullptr && req->session->gdp_slot >= 0) {
        try {
            info.gdp_health = eng_.compute_gdp_health(req->session->gdp_slot);
            info.has_gdp_health = true;
        } catch (...) {
            info.has_gdp_health = false;
        }
    }
    if (req->session != nullptr) {
        eng_.destroy_session(req->request_id);
        req->session = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        if (!info.error.empty()) {
            metrics_.requests_failed += 1;
        } else if (!info.cancelled) {
            metrics_.requests_completed += 1;
            metrics_.prompt_tokens_total += static_cast<uint64_t>(info.prompt_tokens);
            metrics_.cached_tokens_total += static_cast<uint64_t>(info.cached_tokens);
            metrics_.output_tokens_total += static_cast<uint64_t>(info.output_tokens);
            if (info.ttft_ms > 0.0) metrics_.last_ttft_ms = info.ttft_ms;
        }
    }
    if (req->on_done) req->on_done(info);
}

bool ContinuousScheduler::cancel_request(const std::string& request_id, const GenerationRequest* target_ptr) {
    bool found = false;
    for (std::size_t i = 0; i < pending_prefill_.size();) {
        if (pending_prefill_[i]->request_id == request_id &&
            (target_ptr == nullptr || pending_prefill_[i].get() == target_ptr)) {
            auto req = pending_prefill_[i];
            req->cancelled = true;
            finish_req(req, &pending_prefill_);
            found = true;
        } else {
            ++i;
        }
    }
    for (std::size_t i = 0; i < fast_tail_.size();) {
        if (fast_tail_[i]->request_id == request_id &&
            (target_ptr == nullptr || fast_tail_[i].get() == target_ptr)) {
            auto req = fast_tail_[i];
            req->cancelled = true;
            finish_req(req, &fast_tail_);
            found = true;
        } else {
            ++i;
        }
    }
    for (std::size_t i = 0; i < active_decode_.size();) {
        if (active_decode_[i]->request_id == request_id &&
            (target_ptr == nullptr || active_decode_[i].get() == target_ptr)) {
            auto req = active_decode_[i];
            req->cancelled = true;
            finish_req(req, &active_decode_);
            found = true;
        } else {
            ++i;
        }
    }
    for (std::size_t i = 0; i < swapped_decode_.size();) {
        if (swapped_decode_[i]->request_id == request_id &&
            (target_ptr == nullptr || swapped_decode_[i].get() == target_ptr)) {
            auto req = swapped_decode_[i];
            req->cancelled = true;
            finish_req(req, &swapped_decode_);
            found = true;
        } else {
            ++i;
        }
    }
    if (found) {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        metrics_.requests_cancelled += 1;
    }
    return found;
}

void ContinuousScheduler::fail_all_inflight(const std::string& msg) {
    while (!pending_prefill_.empty()) {
        auto req = pending_prefill_.front();
        req->error = msg;
        finish_req(req, &pending_prefill_);
    }
    while (!fast_tail_.empty()) {
        auto req = fast_tail_.front();
        req->error = msg;
        finish_req(req, &fast_tail_);
    }
    while (!active_decode_.empty()) {
        auto req = active_decode_.front();
        req->error = msg;
        finish_req(req, &active_decode_);
    }
    while (!swapped_decode_.empty()) {
        auto req = swapped_decode_.front();
        req->error = msg;
        finish_req(req, &swapped_decode_);
    }
}

void ContinuousScheduler::prepare_session_with_prefix_hit(
    GenerationRequest& req,
    const PrefixEntry* prematched_hit,
    bool have_prematch
) {
    const int max_ctx = eng_.config().max_ctx_tokens;
    if (req.prompt_ids.empty()) {
        throw std::invalid_argument("Prompt must contain at least 1 token");
    }
    if (static_cast<int>(req.prompt_ids.size()) > max_ctx) {
        throw std::invalid_argument(
            "Prompt length " + std::to_string(req.prompt_ids.size()) +
            " exceeds max_ctx_tokens=" + std::to_string(max_ctx));
    }
    SessionState& sess = eng_.create_session(req.request_id, req.project_id);
    req.session = &sess;
    req.prefill_start_s = now_mono_s();

    const PrefixEntry* hit = prematched_hit;
    if (!have_prematch) {
        std::size_t max_match = (req.prompt_ids.size() > 1) ? (req.prompt_ids.size() - 1) : 0;
        if (max_match >= static_cast<std::size_t>(PAGE_TOKENS)) {
            std::vector<int32_t> p32(req.prompt_ids.size());
            for (std::size_t i = 0; i < req.prompt_ids.size(); ++i) p32[i] = static_cast<int32_t>(req.prompt_ids[i]);
            hit = eng_.prefix_cache().match_longest_prefix(
                p32.data(), p32.size(),
                req.system_prompt, req.available_tools_json, req.reasoning_effort, req.project_id,
                PAGE_TOKENS, max_match);
        }
    }
    if (hit != nullptr && static_cast<std::size_t>(hit->n_tokens) < req.prompt_ids.size()) {
        eng_.dsa_pool().retain_pages(hit->page_ids);
        sess.page_ids = hit->page_ids;
        sess.page_table_version += 1;
        sess.seq_len = hit->n_tokens;
        eng_.swapper().restore_gdp_to_gpu(hit->gdp_snapshot, eng_.gdp_pool(), sess.gdp_slot);
        if (hit->hot_snap.has_value() && eng_.dsa_pool().is_zl2()) {
            eng_.dsa_pool().restore_hot_slot_to_gpu(*hit->hot_snap, sess.gdp_slot, eng_.main_stream());
        }
        req.prefill_cursor = static_cast<std::size_t>(hit->n_tokens);
        req.cache_hit_tokens = hit->n_tokens;
    } else if (eng_.tier3() != nullptr && req.prompt_ids.size() > static_cast<std::size_t>(PAGE_TOKENS)) {
        std::size_t max_match = req.prompt_ids.size() - 1;
        std::vector<int32_t> p32(req.prompt_ids.size());
        for (std::size_t i = 0; i < req.prompt_ids.size(); ++i) p32[i] = static_cast<int32_t>(req.prompt_ids[i]);
        auto rr = eng_.tier3()->try_restore_longest_prefix(
            sess, p32.data(), p32.size(), max_match,
            eng_.dsa_pool(), eng_.gdp_pool(),
            req.project_id, req.reasoning_effort, req.system_prompt, req.available_tools_json,
            eng_.main_stream());
        if (rr.hit && rr.n_tokens > 0 && static_cast<std::size_t>(rr.n_tokens) < req.prompt_ids.size()) {
            req.prefill_cursor = static_cast<std::size_t>(rr.n_tokens);
            req.cache_hit_tokens = rr.n_tokens;
            // Promote restored Tier-3 state into Tier-1/2 PrefixCache for instant subsequent turns.
            try {
                eng_.prefix_cache().insert_prefix(
                    p32.data(), static_cast<std::size_t>(rr.n_tokens), sess.page_ids,
                    eng_.gdp_pool(), sess.gdp_slot, eng_.swapper(),
                    sess.seq_len, req.system_prompt, req.available_tools_json, req.reasoning_effort,
                    req.project_id, eng_.main_stream());
            } catch (const std::exception&) {}
        }
    }
}

SchedulerMetricsSnapshot ContinuousScheduler::metrics_snapshot() const {
    std::lock_guard<std::mutex> lk(metrics_mu_);
    SchedulerMetricsSnapshot snap = metrics_;
    snap.active_requests = static_cast<int>(active_decode_.size());
    snap.pending_requests = static_cast<int>(pending_prefill_.size() + fast_tail_.size());
    snap.swapped_requests = static_cast<int>(swapped_decode_.size());
    return snap;
}

int ContinuousScheduler::step() {
    step_counter_ += 1;
    if ((step_counter_ % static_cast<uint64_t>(thermal_check_every_steps_)) == 0) {
        eng_.guard().assert_safe();
    }

    for (std::size_t i = 0; i < active_decode_.size();) {
        if (active_decode_[i]->cancelled) finish_req(active_decode_[i], &active_decode_);
        else ++i;
    }
    for (std::size_t i = 0; i < fast_tail_.size();) {
        if (fast_tail_[i]->cancelled) finish_req(fast_tail_[i], &fast_tail_);
        else ++i;
    }
    for (std::size_t i = 0; i < swapped_decode_.size();) {
        if (swapped_decode_[i]->cancelled) finish_req(swapped_decode_[i], &swapped_decode_);
        else ++i;
    }

    sort_pending_prefill();
    const int max_act = eff_max_active();
    // If a high-priority request needs a slot/pages while saturated, auto-evict cache then swap lower-prio victim.
    if (!pending_prefill_.empty() &&
        pending_prefill_.front()->session == nullptr &&
        (eng_.gdp_pool().free_slots_count() == 0 ||
         static_cast<int>(active_decode_.size() + fast_tail_.size()) >= max_act) &&
        !active_decode_.empty()) {
        int top_prio = pending_prefill_.front()->priority;
        int min_active_prio = top_prio;
        for (const auto& r : active_decode_) {
            if (r && r->priority < min_active_prio) min_active_prio = r->priority;
        }
        if (top_prio > min_active_prio) {
            try {
                (void)try_reclaim_for_prefill(*pending_prefill_.front(), 0, true);
            } catch (const ThermalPowerAbortError&) {
                throw;
            } catch (const std::exception&) {}
        }
    }
    if (!swapped_decode_.empty()) {
        try { (void)try_swap_in_one(); } catch (const std::exception&) {}
    }

    // Zero-stall cached admission: promote ALL queued short-tail cache hits into fast_tail_
    // so they co-batch in ONE decode_step_batch() instead of staggering 1 per 5 steps!
    bool fast_admit_prefill = false;
    const PrefixEntry* front_prematched_hit = nullptr;
    bool front_have_prematch = false;
    while (!pending_prefill_.empty() &&
           static_cast<int>(active_decode_.size() + fast_tail_.size()) < max_act &&
           (pending_prefill_.front()->session != nullptr || eng_.gdp_pool().free_slots_count() > 0)) {
        auto req = pending_prefill_.front();
        if (req->cancelled) {
            finish_req(req, &pending_prefill_);
            continue;
        }
        const std::size_t p_len = req->prompt_ids.size();
        if (p_len == 0) break;
        const std::size_t aligned_tot = (p_len / PAGE_TOKENS) * PAGE_TOKENS;

        const PrefixEntry* hit = nullptr;
        bool have_pm = false;
        std::size_t hit_len = req->prefill_cursor;
        if (req->session == nullptr) {
            const uint64_t cur_gen = eng_.prefix_cache().generation();
            if (req->prefix_peek_done && req->prefix_peek_gen == cur_gen) {
                hit_len = req->prefix_peek_hit_len;
                const std::size_t rem_cached = (p_len > hit_len) ? (p_len - hit_len) : 0;
                if (rem_cached <= 256) fast_admit_prefill = true;
                // Avoid re-hashing a queued cold/long prompt on every active decode step!
                front_prematched_hit = nullptr;
                front_have_prematch = (hit_len == 0);
                break;
            }
            std::size_t max_match = (p_len > 1) ? (p_len - 1) : 0;
            if (max_match >= static_cast<std::size_t>(PAGE_TOKENS)) {
                std::vector<int32_t> p32(p_len);
                for (std::size_t i = 0; i < p_len; ++i) p32[i] = static_cast<int32_t>(req->prompt_ids[i]);
                hit = eng_.prefix_cache().match_longest_prefix(
                    p32.data(), p32.size(),
                    req->system_prompt, req->available_tools_json, req->reasoning_effort, req->project_id,
                    PAGE_TOKENS, max_match);
            }
            have_pm = true;
            hit_len = (hit != nullptr && static_cast<std::size_t>(hit->n_tokens) < p_len)
                          ? static_cast<std::size_t>(hit->n_tokens)
                          : 0;
            req->prefix_peek_done = true;
            req->prefix_peek_gen = cur_gen;
            req->prefix_peek_hit_len = hit_len;
        }
        const std::size_t rem = (p_len > hit_len) ? (p_len - hit_len) : 0;
        const std::size_t tot_queued = active_decode_.size() + fast_tail_.size() + pending_prefill_.size();
        const bool can_cobatch_tail =
            !req->json_mode &&
            (hit_len >= aligned_tot) && (rem >= 1 && rem <= 32) &&
            (!enable_speculation_ || tot_queued > static_cast<std::size_t>(spec_max_batch_));

        if (can_cobatch_tail) {
            try {
                if (req->session == nullptr) {
                    prepare_session_with_prefix_hit(*req, hit, have_pm);
                }
                pending_prefill_.erase(pending_prefill_.begin());
                fast_tail_.push_back(std::move(req));
                continue;
            } catch (const ThermalPowerAbortError&) {
                throw;
            } catch (const std::exception& e) {
                req->error = e.what();
                finish_req(req, &pending_prefill_);
                continue;
            }
        }
        front_prematched_hit = hit;
        front_have_prematch = have_pm;
        if (rem <= 256) fast_admit_prefill = true;
        break;
    }

    // Fast path: co-batch active_decode_ + fast_tail_ teacher-forced prompt tail in ONE GPU launch!
    if (!fast_tail_.empty()) {
        std::vector<std::shared_ptr<GenerationRequest>> batch;
        std::vector<bool> is_tail;
        batch.reserve(Engine::kMaxB);
        is_tail.reserve(Engine::kMaxB);
        for (auto& r : active_decode_) {
            if (batch.size() >= Engine::kMaxB) break;
            batch.push_back(r);
            is_tail.push_back(false);
        }
        for (auto& r : fast_tail_) {
            if (batch.size() >= Engine::kMaxB) break;
            batch.push_back(r);
            is_tail.push_back(true);
        }

        std::vector<SessionState*> sessions;
        std::vector<int64_t> in_toks;
        std::vector<float> temps;
        std::vector<float> min_ps;
        std::vector<int64_t> seeds;
        sessions.reserve(batch.size());
        in_toks.reserve(batch.size());
        temps.reserve(batch.size());
        min_ps.reserve(batch.size());
        seeds.reserve(batch.size());
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto& r = batch[i];
            sessions.push_back(r->session);
            if (is_tail[i]) {
                in_toks.push_back(r->prompt_ids[r->prefill_cursor]);
                seeds.push_back(r->seed); // exact match to sample_prefill_tok0!
            } else {
                in_toks.push_back(r->generated.back());
                seeds.push_back(r->seed + static_cast<int64_t>(r->generated.size()));
            }
            temps.push_back(r->temperature);
            min_ps.push_back(r->min_p);
        }

        std::vector<int64_t> new_toks;
        try {
            new_toks = eng_.decode_step_batch(sessions, in_toks, &temps, &min_ps, &seeds, nullptr);
        } catch (const ThermalPowerAbortError&) {
            throw;
        } catch (const std::exception& e) {
            for (std::size_t i = 0; i < batch.size(); ++i) {
                batch[i]->error = e.what();
                finish_req(batch[i], is_tail[i] ? &fast_tail_ : &active_decode_);
            }
            return 0;
        }

        int n_emitted = 0;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto& req = batch[i];
            if (req->cancelled) {
                finish_req(req, is_tail[i] ? &fast_tail_ : &active_decode_);
                continue;
            }
            int64_t nt = new_toks[i];
            if (is_tail[i]) {
                req->prefill_cursor += 1;
                if (req->prefill_cursor == req->prompt_ids.size()) {
                    req->generated.push_back(nt);
                    // Build SuffixNGramMatcher lazily inside can_spec so B>=3 swarms skip 7.8 ms/agent @ 100k!
                    req->has_last_h = false;
                    req->d_last_h = nullptr;
                    double t_now = now_mono_s();
                    req->ttft_ms = (t_now - req->start_s) * 1000.0;
                    req->prefill_ms = (t_now - req->prefill_start_s) * 1000.0;
                    req->decode_start_s = t_now;
                    if (req->on_token) req->on_token(nt);
                    n_emitted += 1;
                    req->prefill_done = true;
                    if (nt == TOK_THINK) req->in_think = true;
                    auto it = std::find(fast_tail_.begin(), fast_tail_.end(), req);
                    if (it != fast_tail_.end()) fast_tail_.erase(it);
                    if (req->cancelled || is_eos(*req, nt) ||
                        static_cast<int>(req->generated.size()) >= req->max_new_tokens) {
                        finish_req(req, nullptr);
                    } else {
                        active_decode_.push_back(req);
                    }
                }
            } else {
                if (req->think_budget >= 0 && req->in_think && !req->closed_think_forced &&
                    static_cast<int>(req->generated.size()) >= req->think_budget) {
                    nt = TOK_END_THINK;
                    req->in_think = false;
                    req->closed_think_forced = true;
                    req->thinking_truncated = true;
                } else if (req->in_think && !req->closed_think_forced &&
                           check_think_loop_64(req->generated, req->think_start_idx)) {
                    nt = TOK_END_THINK;
                    req->in_think = false;
                    req->closed_think_forced = true;
                    req->loop_breaker_triggered = true;
                    req->thinking_truncated = true;
                } else {
                    if (nt == TOK_THINK) {
                        req->in_think = true;
                        if (req->think_start_idx < 0) req->think_start_idx = static_cast<int>(req->generated.size());
                    } else if (nt == TOK_END_THINK) {
                        req->in_think = false;
                    } else if (nt == TOK_TOOL_CALLS) {
                        req->in_tool_call = true;
                    }
                }
                req->generated.push_back(nt);
                req->has_last_h = false;
                req->d_last_h = nullptr;
                if (req->suffix_matcher) {
                    int32_t t32 = static_cast<int32_t>(nt);
                    req->suffix_matcher->feed(&t32, 1);
                }
                if (req->on_token) req->on_token(nt);
                n_emitted += 1;
                if (req->cancelled || is_eos(*req, nt) ||
                    (static_cast<int>(req->generated.size()) >= req->max_new_tokens && !maybe_apply_grace(*req))) {
                    finish_req(req, &active_decode_);
                }
            }
        }
        return n_emitted;
    }

    const bool front_can_start = !pending_prefill_.empty() &&
        static_cast<int>(active_decode_.size() + fast_tail_.size()) < eff_max_active() &&
        (pending_prefill_.front()->session != nullptr || eng_.gdp_pool().free_slots_count() > 0);
    const bool do_prefill = front_can_start &&
        (active_decode_.empty() || fast_admit_prefill ||
         pending_prefill_.front()->priority > 0 ||
         (step_counter_ % static_cast<uint64_t>(decode_steps_per_chunk_ + 1) == 0));

    if (do_prefill) {
        auto req = pending_prefill_.front();
        if (req->cancelled) {
            finish_req(req, &pending_prefill_);
            return 0;
        }
        try {
            if (req->session == nullptr) {
                prepare_session_with_prefix_hit(*req, front_prematched_hit, front_have_prematch);
            }
            SessionState& sess = *req->session;
            const std::size_t p_len = req->prompt_ids.size();
            const std::size_t aligned_tot = (p_len / PAGE_TOKENS) * PAGE_TOKENS;
            const std::size_t ckpt_aligned =
                (req->prefix_checkpoint_tokens >= PAGE_TOKENS)
                    ? ((static_cast<std::size_t>(req->prefix_checkpoint_tokens) / PAGE_TOKENS) * PAGE_TOKENS)
                    : 0;
            const int eff_chunk = active_decode_.empty()
                ? eng_.config().prefill_chunk_size
                : std::min(interleave_chunk_tokens_, 1024);
            std::size_t raw_end = std::min(p_len, req->prefill_cursor + static_cast<std::size_t>(eff_chunk));
            std::size_t end = (aligned_tot > req->prefill_cursor && raw_end > aligned_tot) ? aligned_tot : raw_end;
            if (ckpt_aligned > req->prefill_cursor && ckpt_aligned < aligned_tot && end > ckpt_aligned) {
                end = ckpt_aligned;
            }
            bool is_last = (end == p_len);
            const bool is_ckpt_pt = (end == aligned_tot) || (ckpt_aligned > 0 && end == ckpt_aligned);
            int T_chunk = static_cast<int>(end - req->prefill_cursor);
            const bool sync_after = (is_last || is_ckpt_pt);

            eng_.prefill_chunk(sess, req->prompt_ids.data() + req->prefill_cursor, T_chunk, is_last, nullptr, nullptr, sync_after);
            req->prefill_cursor = end;

            // Snapshot exact aligned GDP state at Zone-2 boundary (if given) and aligned prompt end
            if (is_ckpt_pt && end >= static_cast<std::size_t>(PAGE_TOKENS) && sess.gdp_slot >= 0) {
                std::vector<int32_t> p32(end);
                for (std::size_t i = 0; i < end; ++i) p32[i] = static_cast<int32_t>(req->prompt_ids[i]);
                try {
                    eng_.prefix_cache().insert_prefix(
                        p32.data(), end, sess.page_ids, eng_.gdp_pool(), sess.gdp_slot, eng_.swapper(),
                        sess.seq_len, req->system_prompt, req->available_tools_json, req->reasoning_effort,
                        req->project_id, eng_.main_stream());
                } catch (const std::exception&) {
                    // Host GDP quota/RAM full: continue serving request cleanly without caching.
                }
                if (eng_.tier3() != nullptr &&
                    (req->force_tier3_checkpoint ||
                     end >= static_cast<std::size_t>(eng_.tier3()->min_checkpoint_tokens()))) {
                    try {
                        (void)eng_.tier3()->save_prefix(
                            p32.data(), end, sess.page_ids, eng_.dsa_pool(), eng_.gdp_pool(),
                            sess.gdp_slot, req->project_id, req->reasoning_effort,
                            req->system_prompt, req->available_tools_json, eng_.main_stream());
                    } catch (const std::exception&) {
                        // Non-fatal Tier-3 NVMe error: keep serving generation cleanly.
                    }
                }
            }

            if (is_last) {
                int64_t tok0 = eng_.sample_prefill_tok0(req->temperature, req->min_p, req->seed);
                if (req->json_mode && eng_.json_vocab() != nullptr && eng_.json_vocab()->loaded()) {
                    req->grammar = std::make_unique<JsonGrammarGuide>(
                        *eng_.json_vocab(), req->json_schema_keys,
                        req->eos_token_ids.empty() ? TOK_EOS : static_cast<int>(req->eos_token_ids[0]));
                    if (!req->grammar->is_allowed(tok0)) {
                        int32_t ob = eng_.json_vocab()->find_token("{");
                        if (ob >= 0) tok0 = ob;
                    }
                    (void)req->grammar->feed_token(tok0);
                }
                req->generated.push_back(tok0);
                if (enable_speculation_) {
                    if (active_decode_.size() + pending_prefill_.size() <= static_cast<std::size_t>(spec_max_batch_)) {
                        std::vector<int32_t> init_hist;
                        init_hist.reserve(p_len + 1);
                        for (int64_t id : req->prompt_ids) init_hist.push_back(static_cast<int32_t>(id));
                        init_hist.push_back(static_cast<int32_t>(tok0));
                        req->hot_sam = std::make_unique<HotSAM>(init_hist);
                        req->suffix_matcher = nullptr;
                    }
                    req->d_last_h = sess.has_last_target_h ? sess.d_last_target_h : nullptr;
                    req->has_last_h = sess.has_last_target_h;
                }
                double t_now = now_mono_s();
                req->ttft_ms = (t_now - req->start_s) * 1000.0;
                req->prefill_ms = (t_now - req->prefill_start_s) * 1000.0;
                req->decode_start_s = t_now;
                if (req->on_token) req->on_token(tok0);
                req->prefill_done = true;
                if (tok0 == TOK_THINK) req->in_think = true;
                pending_prefill_.erase(pending_prefill_.begin());
                if (req->cancelled || is_eos(*req, tok0) || static_cast<int>(req->generated.size()) >= req->max_new_tokens) {
                    finish_req(req, nullptr);
                } else {
                    active_decode_.push_back(req);
                }
            }
        } catch (const ThermalPowerAbortError&) {
            throw;
        } catch (const std::exception& e) {
            req->error = e.what();
            finish_req(req, &pending_prefill_);
        }
        return 0;
    }

    for (std::size_t i = 0; i < active_decode_.size();) {
        if (active_decode_[i]->cancelled) finish_req(active_decode_[i], &active_decode_);
        else ++i;
    }
    if (active_decode_.empty()) return 0;

    std::vector<std::shared_ptr<GenerationRequest>> batch;
    std::size_t n_batch = std::min<std::size_t>(active_decode_.size(), Engine::kMaxB);
    batch.assign(active_decode_.begin(), active_decode_.begin() + static_cast<std::ptrdiff_t>(n_batch));

    // W4 safety: never silently bypass json_mode grammar in non-spec multi-batch decode.
    std::shared_ptr<GenerationRequest> json_req;
    for (const auto& r : active_decode_) {
        if (r->json_mode) { json_req = r; break; }
    }
    if (json_req != nullptr) {
        if (eng_.json_vocab() == nullptr || !eng_.json_vocab()->loaded()) {
            json_req->error = "json_mode requested but grammar tables are not loaded";
            finish_req(json_req, &active_decode_);
            return 0;
        }
        if (eng_.speculative() != nullptr && json_req->has_last_h && json_req->d_last_h != nullptr &&
            !fast_admit_prefill && fast_tail_.empty()) {
            batch = {json_req};
        }
    }

    bool can_spec = ((enable_speculation_ && static_cast<int>(active_decode_.size()) <= spec_max_batch_) ||
                     (json_req != nullptr && batch.size() == 1 && batch[0] == json_req)) &&
                    eng_.speculative() != nullptr &&
                    !fast_admit_prefill && fast_tail_.empty();
    if (can_spec) {
        bool all_have_h = true;
        for (const auto& r : batch) {
            if (!r->has_last_h || r->d_last_h == nullptr) { all_have_h = false; break; }
        }
        if (all_have_h) {
            int n_emitted_tot = 0;
            for (auto& req : batch) {
                if (req->cancelled) {
                    finish_req(req, &active_decode_);
                    continue;
                }
                int rem = req->max_new_tokens - static_cast<int>(req->generated.size());
                if (rem <= 0) {
                    finish_req(req, &active_decode_);
                    continue;
                }
                SpecStepOpts opts;
                opts.temp = req->temperature;
                opts.min_p = req->min_p;
                opts.in_think = req->in_think;
                opts.mode = spec_mode_;
                opts.eos_token_ids = req->eos_token_ids;
                opts.max_emit = rem;
                if (req->think_budget >= 0 && req->in_think && !req->closed_think_forced) {
                    opts.think_budget_left = std::max(0, req->think_budget - static_cast<int>(req->generated.size()));
                }
                opts.rng = &req->rng;
                opts.hot_sam = req->hot_sam.get();
                opts.grammar = req->grammar.get();

                if (!eng_.dsa_pool().can_alloc(req->project_id, 2)) {
                    eng_.prefix_cache().evict_lru_for_pages(req->project_id, 2);
                }
                if (req->hot_sam == nullptr && req->suffix_matcher == nullptr) {
                    std::vector<int32_t> init_hist;
                    init_hist.reserve(req->prompt_ids.size() + req->generated.size());
                    for (int64_t id : req->prompt_ids) init_hist.push_back(static_cast<int32_t>(id));
                    for (int64_t id : req->generated) init_hist.push_back(static_cast<int32_t>(id));
                    req->hot_sam = std::make_unique<HotSAM>(init_hist);
                }
                if (req->json_mode && req->grammar == nullptr && eng_.json_vocab() != nullptr && eng_.json_vocab()->loaded()) {
                    req->grammar = std::make_unique<JsonGrammarGuide>(
                        *eng_.json_vocab(), req->json_schema_keys,
                        req->eos_token_ids.empty() ? TOK_EOS : static_cast<int>(req->eos_token_ids[0]));
                    for (int64_t id : req->generated) (void)req->grammar->feed_token(id);
                    opts.grammar = req->grammar.get();
                }
                SpecStepResult sr;
                try {
                    sr = eng_.speculative()->spec_step(
                        *req->session, req->generated.back(), req->d_last_h,
                        req->suffix_matcher.get(), opts);
                } catch (const ThermalPowerAbortError&) {
                    throw;
                } catch (const std::exception& e) {
                    req->error = e.what();
                    finish_req(req, &active_decode_);
                    continue;
                }
                req->d_last_h = req->session->has_last_target_h ? req->session->d_last_target_h : nullptr;
                req->has_last_h = req->session->has_last_target_h;
                req->spec_steps += 1;
                {
                    std::lock_guard<std::mutex> lk(metrics_mu_);
                    metrics_.spec_steps_total += 1;
                    metrics_.spec_accepted_tokens_total += static_cast<uint64_t>(sr.emitted_tokens.size());
                }
                for (int64_t nt : sr.emitted_tokens) {
                    if (req->cancelled) {
                        finish_req(req, &active_decode_);
                        break;
                    }
                    if (nt == TOK_THINK) {
                        req->in_think = true;
                        if (req->think_start_idx < 0) req->think_start_idx = static_cast<int>(req->generated.size());
                    } else if (nt == TOK_END_THINK) {
                        if (req->in_think && req->think_budget >= 0 && !req->closed_think_forced &&
                            static_cast<int>(req->generated.size()) >= req->think_budget) {
                            req->closed_think_forced = true;
                            req->thinking_truncated = true;
                        }
                        req->in_think = false;
                    } else if (nt == TOK_TOOL_CALLS) {
                        req->in_tool_call = true;
                    }
                    if (req->grammar != nullptr) {
                        (void)req->grammar->feed_token(nt);
                    }
                    req->generated.push_back(nt);
                    n_emitted_tot += 1;
                    if (req->on_token) req->on_token(nt);
                    if (req->cancelled || is_eos(*req, nt) ||
                        (static_cast<int>(req->generated.size()) >= req->max_new_tokens && !maybe_apply_grace(*req))) {
                        finish_req(req, &active_decode_);
                        break;
                    }
                    if (req->in_think && !req->closed_think_forced &&
                        check_think_loop_64(req->generated, req->think_start_idx)) {
                        req->in_think = false;
                        req->closed_think_forced = true;
                        req->loop_breaker_triggered = true;
                        req->thinking_truncated = true;
                        if (static_cast<int>(req->generated.size()) < req->max_new_tokens) {
                            if (req->on_token) req->on_token(TOK_END_THINK);
                            req->generated.push_back(TOK_END_THINK);
                            n_emitted_tot += 1;
                            if (req->suffix_matcher) {
                                int32_t e32 = static_cast<int32_t>(TOK_END_THINK);
                                req->suffix_matcher->feed(&e32, 1);
                            }
                            if (req->hot_sam) {
                                int32_t e32 = static_cast<int32_t>(TOK_END_THINK);
                                req->hot_sam->feed(&e32, 1);
                            }
                        }
                        req->has_last_h = false;
                        req->d_last_h = nullptr;
                        break;
                    }
                }
            }
            return n_emitted_tot;
        }
    }

    if (enable_speculation_ && static_cast<int>(active_decode_.size()) > spec_max_batch_) {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        metrics_.spec_throttled_steps_total += 1;
    }

    std::vector<SessionState*> sessions;
    std::vector<int64_t> last_toks;
    std::vector<float> temps;
    std::vector<float> min_ps;
    std::vector<int64_t> seeds;
    sessions.reserve(batch.size());
    last_toks.reserve(batch.size());
    temps.reserve(batch.size());
    min_ps.reserve(batch.size());
    seeds.reserve(batch.size());
    for (const auto& r : batch) {
        sessions.push_back(r->session);
        last_toks.push_back(r->generated.back());
        temps.push_back(r->temperature);
        min_ps.push_back(r->min_p);
        seeds.push_back(r->seed + static_cast<int64_t>(r->generated.size()));
    }

    std::vector<int64_t> new_toks;
    try {
        new_toks = eng_.decode_step_batch(sessions, last_toks, &temps, &min_ps, &seeds, nullptr);
    } catch (const ThermalPowerAbortError&) {
        throw;
    } catch (const std::exception& e) {
        for (auto& r : batch) {
            r->error = e.what();
            finish_req(r, &active_decode_);
        }
        return 0;
    }

    for (std::size_t i = 0; i < batch.size(); ++i) {
        auto& req = batch[i];
        if (req->cancelled) {
            finish_req(req, &active_decode_);
            continue;
        }
        int64_t nt = new_toks[i];
        if (req->think_budget >= 0 && req->in_think && !req->closed_think_forced &&
            static_cast<int>(req->generated.size()) >= req->think_budget) {
            nt = TOK_END_THINK;
            req->in_think = false;
            req->closed_think_forced = true;
            req->thinking_truncated = true;
        } else if (req->in_think && !req->closed_think_forced &&
                   check_think_loop_64(req->generated, req->think_start_idx)) {
            nt = TOK_END_THINK;
            req->in_think = false;
            req->closed_think_forced = true;
            req->loop_breaker_triggered = true;
            req->thinking_truncated = true;
        } else {
            if (nt == TOK_THINK) {
                req->in_think = true;
                if (req->think_start_idx < 0) req->think_start_idx = static_cast<int>(req->generated.size());
            } else if (nt == TOK_END_THINK) {
                req->in_think = false;
            } else if (nt == TOK_TOOL_CALLS) {
                req->in_tool_call = true;
            }
        }
        req->generated.push_back(nt);
        req->has_last_h = false;
        req->d_last_h = nullptr;
        if (req->suffix_matcher) {
            int32_t t32 = static_cast<int32_t>(nt);
            req->suffix_matcher->feed(&t32, 1);
        }
        if (req->on_token) req->on_token(nt);
        if (req->cancelled || is_eos(*req, nt) ||
            (static_cast<int>(req->generated.size()) >= req->max_new_tokens && !maybe_apply_grace(*req))) {
            finish_req(req, &active_decode_);
        }
    }
    return static_cast<int>(new_toks.size());
}

} // namespace zl
