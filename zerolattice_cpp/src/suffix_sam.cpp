#include "zl_suffix_sam.h"

#include <xxhash.h>

#include <algorithm>
#include <cstring>
#include <mutex>

namespace zl {

namespace {

inline uint64_t hash6(const int32_t* ptr) {
    return XXH3_64bits(ptr, 6 * sizeof(int32_t));
}

inline std::size_t next_pow2(std::size_t x) {
    std::size_t p = 1024;
    while (p < x) p <<= 1;
    return p;
}

} // namespace

// ---------------------------------------------------------------------------
// RepoSuffixStore (~12 B/tok: 4 B corpus + 8 B hash table budget)
// ---------------------------------------------------------------------------
RepoSuffixStore::RepoSuffixStore(std::size_t max_tokens) : max_tokens_(max_tokens) {}

void RepoSuffixStore::rebuild_table_locked(std::size_t new_cap_pow2) {
    table_.assign(new_cap_pow2, 0u);
    mask_ = new_cap_pow2 - 1;
    for (std::size_t end_pos = 6; end_pos < corpus_.size(); ++end_pos) {
        insert_pos_locked(end_pos);
    }
}

void RepoSuffixStore::insert_pos_locked(std::size_t end_pos) {
    if (mask_ == 0 || end_pos < 6) return;
    uint64_t h = hash6(corpus_.data() + (end_pos - 6));
    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    // Keep table probes short (<=4 slots); overwrite last slot to favor recent repo edits.
    for (std::size_t p = 0; p < 4; ++p) {
        std::size_t s = (idx + p) & mask_;
        uint32_t cur = table_[s];
        if (cur == 0) {
            table_[s] = static_cast<uint32_t>(end_pos + 1);
            return;
        }
        std::size_t cep = static_cast<std::size_t>(cur - 1);
        if (cep >= 6 && std::memcmp(corpus_.data() + (cep - 6),
                                    corpus_.data() + (end_pos - 6),
                                    6 * sizeof(int32_t)) == 0) {
            table_[s] = static_cast<uint32_t>(end_pos + 1);
            return;
        }
    }
    table_[(idx + 3) & mask_] = static_cast<uint32_t>(end_pos + 1);
}

void RepoSuffixStore::ingest(const int32_t* tokens, std::size_t n) {
    if (tokens == nullptr || n == 0) return;
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (corpus_.size() + n > max_tokens_) {
        if (n >= max_tokens_) {
            corpus_.assign(tokens + (n - max_tokens_), tokens + n);
            rebuild_table_locked(next_pow2(corpus_.size() * 2));
            return;
        }
        std::size_t drop = (corpus_.size() + n) - max_tokens_;
        corpus_.erase(corpus_.begin(), corpus_.begin() + static_cast<std::ptrdiff_t>(drop));
        corpus_.insert(corpus_.end(), tokens, tokens + n);
        rebuild_table_locked(next_pow2(corpus_.size() * 2));
        return;
    }
    const std::size_t old_sz = corpus_.size();
    corpus_.insert(corpus_.end(), tokens, tokens + n);
    if (table_.empty() || (corpus_.size() * 2 > table_.size())) {
        rebuild_table_locked(next_pow2(std::max<std::size_t>(corpus_.size() * 2, 1024)));
        return;
    }
    std::size_t start_ep = std::max<std::size_t>(6, old_sz);
    for (std::size_t ep = start_ep; ep < corpus_.size(); ++ep) {
        insert_pos_locked(ep);
    }
}

void RepoSuffixStore::clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    corpus_.clear();
    table_.clear();
    mask_ = 0;
}

bool RepoSuffixStore::lookup(
    const int32_t* ctx_tail, std::size_t ctx_len,
    int min_draft, int max_draft,
    std::vector<int32_t>& out_draft
) const {
    out_draft.clear();
    if (ctx_tail == nullptr || ctx_len < 6) return false;
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (table_.empty() || corpus_.size() <= 6) return false;
    const int32_t* key = ctx_tail + (ctx_len - 6);
    uint64_t h = hash6(key);
    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    for (std::size_t p = 0; p < 8; ++p) {
        uint32_t cur = table_[(idx + p) & mask_];
        if (cur == 0) break;
        std::size_t ep = static_cast<std::size_t>(cur - 1);
        if (ep < 6 || ep >= corpus_.size()) continue;
        if (std::memcmp(corpus_.data() + (ep - 6), key, 6 * sizeof(int32_t)) != 0) continue;
        std::size_t avail = std::min<std::size_t>(static_cast<std::size_t>(max_draft), corpus_.size() - ep);
        if (static_cast<int>(avail) < min_draft) continue;
        out_draft.assign(corpus_.begin() + static_cast<std::ptrdiff_t>(ep),
                         corpus_.begin() + static_cast<std::ptrdiff_t>(ep + avail));
        return true;
    }
    return false;
}

void RepoSuffixStore::lookup_branches(
    const int32_t* ctx_tail, std::size_t ctx_len,
    int min_draft, int max_draft, int max_branches,
    std::vector<std::vector<int32_t>>& out_branches
) const {
    out_branches.clear();
    if (ctx_tail == nullptr || ctx_len < 6 || max_branches <= 0) return;
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (table_.empty() || corpus_.size() <= 6) return;
    const int32_t* key = ctx_tail + (ctx_len - 6);
    uint64_t h = hash6(key);
    std::size_t idx = static_cast<std::size_t>(h) & mask_;
    for (std::size_t p = 0; p < 8 && static_cast<int>(out_branches.size()) < max_branches; ++p) {
        uint32_t cur = table_[(idx + p) & mask_];
        if (cur == 0) break;
        std::size_t ep = static_cast<std::size_t>(cur - 1);
        if (ep < 6 || ep >= corpus_.size()) continue;
        if (std::memcmp(corpus_.data() + (ep - 6), key, 6 * sizeof(int32_t)) != 0) continue;
        std::size_t avail = std::min<std::size_t>(static_cast<std::size_t>(max_draft), corpus_.size() - ep);
        if (static_cast<int>(avail) < min_draft) continue;
        int32_t first_t = corpus_[ep];
        bool dup = false;
        for (const auto& b : out_branches) {
            if (!b.empty() && b[0] == first_t) { dup = true; break; }
        }
        if (dup) continue;
        out_branches.emplace_back(
            corpus_.begin() + static_cast<std::ptrdiff_t>(ep),
            corpus_.begin() + static_cast<std::ptrdiff_t>(ep + avail));
    }
}

std::size_t RepoSuffixStore::token_count() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return corpus_.size();
}

std::size_t RepoSuffixStore::memory_bytes() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return corpus_.size() * sizeof(int32_t) + table_.size() * sizeof(uint32_t);
}

double RepoSuffixStore::bytes_per_token() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (corpus_.empty()) return 0.0;
    return static_cast<double>(corpus_.size() * sizeof(int32_t) + table_.size() * sizeof(uint32_t)) /
           static_cast<double>(corpus_.size());
}

// ---------------------------------------------------------------------------
// HotSAM (O(1) amortized linear-time Suffix Automaton inside CCD0 L3)
// ---------------------------------------------------------------------------
HotSAM::HotSAM(std::size_t max_tokens) : max_tokens_(max_tokens) {
    reset();
}

HotSAM::HotSAM(const std::vector<int32_t>& initial_tokens, std::size_t max_tokens)
    : max_tokens_(max_tokens) {
    reset();
    feed(initial_tokens);
}

void HotSAM::reset() {
    history_.clear();
    states_.clear();
    edges_.clear();
    states_.push_back(State{0, -1, 0, -1});
    last_ = 0;
    match_st_ = 0;
    match_len_ = 0;
    streak_ = 0;
    cooldown_ = 0;
    prefetched_.clear();
}

int32_t HotSAM::find_edge(int32_t st, int32_t tok) const {
    int32_t e = states_[st].edge_head;
    while (e >= 0) {
        if (edges_[e].tok == tok) return edges_[e].to;
        e = edges_[e].next;
    }
    return -1;
}

void HotSAM::set_edge(int32_t st, int32_t tok, int32_t to) {
    int32_t e = states_[st].edge_head;
    while (e >= 0) {
        if (edges_[e].tok == tok) {
            edges_[e].to = to;
            return;
        }
        e = edges_[e].next;
    }
    int32_t ne = static_cast<int32_t>(edges_.size());
    edges_.push_back(Edge{tok, to, states_[st].edge_head});
    states_[st].edge_head = ne;
}

void HotSAM::extend(int32_t tok, int32_t endpos_excl) {
    int32_t cur = static_cast<int32_t>(states_.size());
    states_.push_back(State{states_[last_].len + 1, 0, endpos_excl, -1});
    int32_t p = last_;
    while (p >= 0 && find_edge(p, tok) < 0) {
        set_edge(p, tok, cur);
        p = states_[p].link;
    }
    if (p == -1) {
        states_[cur].link = 0;
    } else {
        int32_t q = find_edge(p, tok);
        if (states_[p].len + 1 == states_[q].len) {
            states_[cur].link = q;
        } else {
            int32_t clone = static_cast<int32_t>(states_.size());
            states_.push_back(State{states_[p].len + 1, states_[q].link, states_[q].endpos, -1});
            // Copy outgoing edges of q into clone.
            int32_t qe = states_[q].edge_head;
            while (qe >= 0) {
                int32_t ne = static_cast<int32_t>(edges_.size());
                edges_.push_back(Edge{edges_[qe].tok, edges_[qe].to, states_[clone].edge_head});
                states_[clone].edge_head = ne;
                qe = edges_[qe].next;
            }
            while (p >= 0 && find_edge(p, tok) == q) {
                set_edge(p, tok, clone);
                p = states_[p].link;
            }
            states_[q].link = clone;
            states_[cur].link = clone;
        }
    }
    last_ = cur;
}

void HotSAM::feed(const int32_t* tokens, std::size_t n) {
    if (tokens == nullptr || n == 0) return;
    if (n > max_tokens_) {
        tokens += (n - max_tokens_);
        n = max_tokens_;
    }
    if (history_.size() + n > max_tokens_) {
        std::size_t keep = std::min(history_.size(), max_tokens_ - n);
        std::vector<int32_t> tail(history_.end() - static_cast<std::ptrdiff_t>(keep), history_.end());
        reset();
        feed(tail);
    }
    history_.reserve(history_.size() + n);
    for (std::size_t i = 0; i < n; ++i) {
        int32_t tok = tokens[i];
        int32_t cur_idx = static_cast<int32_t>(history_.size());
        // 1. Advance active suffix cursor against strictly earlier automaton states!
        while (match_st_ > 0 && find_edge(match_st_, tok) < 0) {
            match_st_ = states_[match_st_].link;
            match_len_ = states_[match_st_].len;
        }
        int32_t nxt = find_edge(match_st_, tok);
        if (nxt >= 0) {
            match_st_ = nxt;
            match_len_ += 1;
        } else {
            match_st_ = 0;
            match_len_ = 0;
        }
        // 2. Extend automaton with this token.
        history_.push_back(tok);
        extend(tok, cur_idx + 1);
    }
    update_prefetch();
}

void HotSAM::update_prefetch() {
    prefetched_.clear();
    if (cooldown_ > 0 || match_len_ < 4 || match_st_ <= 0) return;
    std::size_t ep = static_cast<std::size_t>(states_[match_st_].endpos);
    if (ep == 0 || ep >= history_.size()) return;
    std::size_t avail = std::min<std::size_t>(15, history_.size() - ep);
    prefetched_.assign(history_.begin() + static_cast<std::ptrdiff_t>(ep),
                       history_.begin() + static_cast<std::ptrdiff_t>(ep + avail));
}

void HotSAM::record_outcome(int accepted) {
    if (accepted >= 6) {
        streak_ += 1;
        cooldown_ = 0;
    } else if (accepted <= 2) {
        streak_ = 0;
        cooldown_ = 4;
    } else {
        streak_ = 0;
    }
}

void HotSAM::tick_non_suffix() {
    if (cooldown_ > 0) cooldown_ -= 1;
    streak_ = 0;
}

bool HotSAM::lookup(bool in_think, int min_draft, int max_draft, std::vector<int32_t>& out_draft) const {
    out_draft.clear();
    if (cooldown_ > 0 || match_st_ <= 0) return false;
    int min_match = in_think ? (streak_ == 0 ? 6 : 5) : (streak_ == 0 ? 5 : 4);
    if (match_len_ < min_match) return false;
    std::size_t ep = static_cast<std::size_t>(states_[match_st_].endpos);
    if (ep == 0 || ep >= history_.size()) return false;
    int eff_max = (streak_ >= 1) ? std::min(max_draft, 63)
                : ((!in_think && match_len_ >= 6) ? std::min(max_draft, 31) : std::min(max_draft, 15));
    int avail = std::min(eff_max, static_cast<int>(history_.size() - ep));
    if (avail < min_draft) return false;
    out_draft.assign(history_.begin() + static_cast<std::ptrdiff_t>(ep),
                     history_.begin() + static_cast<std::ptrdiff_t>(ep + avail));
    return true;
}

const int32_t* HotSAM::tail_ptr(std::size_t max_n, std::size_t& out_len) const {
    if (history_.empty()) { out_len = 0; return nullptr; }
    out_len = std::min(max_n, history_.size());
    return history_.data() + (history_.size() - out_len);
}

std::size_t HotSAM::memory_bytes() const {
    return history_.size() * sizeof(int32_t) +
           states_.size() * sizeof(State) +
           edges_.size() * sizeof(Edge);
}

} // namespace zl
