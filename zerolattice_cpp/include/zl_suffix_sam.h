#pragma once

#include <array>
#include <cstdint>
#include <shared_mutex>
#include <vector>

namespace zl {

// Compact flat-array repository-wide suffix store (~12 B/tok: 4 B corpus + 8 B/slot*1 -> 4 B/slot * 2 = 12 B/tok).
// Shared read-only across sessions; thread-safe via shared_mutex.
class RepoSuffixStore {
public:
    explicit RepoSuffixStore(std::size_t max_tokens = 268435456ULL); // up to ~3 GiB at 12 B/tok (configurable to 572M)

    void ingest(const int32_t* tokens, std::size_t n);
    void ingest(const std::vector<int32_t>& tokens) { ingest(tokens.data(), tokens.size()); }
    void clear();

    // Lookup longest verified 6-gram continuation in the repo corpus (<10 us).
    bool lookup(
        const int32_t* ctx_tail, std::size_t ctx_len,
        int min_draft, int max_draft,
        std::vector<int32_t>& out_draft) const;

    // Collect up to max_branches distinct continuations for Prune-then-Graft tree fusion.
    void lookup_branches(
        const int32_t* ctx_tail, std::size_t ctx_len,
        int min_draft, int max_draft, int max_branches,
        std::vector<std::vector<int32_t>>& out_branches) const;

    std::size_t token_count() const;
    std::size_t memory_bytes() const;
    double bytes_per_token() const;

private:
    void rebuild_table_locked(std::size_t new_cap_pow2);
    void insert_pos_locked(std::size_t end_pos);

    std::size_t max_tokens_ = 0;
    std::vector<int32_t> corpus_;
    // Open-addressed hash table storing (end_pos + 1); 0 = empty sentinel.
    std::vector<uint32_t> table_;
    std::size_t mask_ = 0;
    mutable std::shared_mutex mu_;
};

// O(1) amortized incremental Suffix Automaton fitting inside CCD0 32 MiB L3 cache.
// Unbounded match length (not limited to 6-grams!) with pre-speculative prefetch buffer.
class HotSAM {
public:
    explicit HotSAM(std::size_t max_tokens = 131072);
    explicit HotSAM(const std::vector<int32_t>& initial_tokens, std::size_t max_tokens = 131072);

    void reset();
    void feed(const int32_t* tokens, std::size_t n);
    void feed(const std::vector<int32_t>& tokens) { feed(tokens.data(), tokens.size()); }
    void record_outcome(int accepted);
    void tick_non_suffix();

    bool lookup(bool in_think, int min_draft, int max_draft, std::vector<int32_t>& out_draft) const;
    const std::vector<int32_t>& prefetched_draft() const { return prefetched_; }
    int active_match_len() const { return match_len_; }
    std::size_t history_size() const { return history_.size(); }
    std::size_t memory_bytes() const;
    const int32_t* tail_ptr(std::size_t max_n, std::size_t& out_len) const;

private:
    struct State {
        int32_t len = 0;
        int32_t link = -1;
        int32_t endpos = 0;     // earliest end offset in history_ (exclusive)
        int32_t edge_head = -1; // linked list into edges_
    };
    struct Edge {
        int32_t tok = 0;
        int32_t to = -1;
        int32_t next = -1;
    };

    int32_t find_edge(int32_t st, int32_t tok) const;
    void set_edge(int32_t st, int32_t tok, int32_t to);
    void extend(int32_t tok, int32_t endpos_excl);
    void update_prefetch();

    std::size_t max_tokens_ = 131072;
    std::vector<int32_t> history_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    int32_t last_ = 0;
    int32_t match_st_ = 0;
    int32_t match_len_ = 0;
    int streak_ = 0;
    int cooldown_ = 0;
    std::vector<int32_t> prefetched_;
};

} // namespace zl
