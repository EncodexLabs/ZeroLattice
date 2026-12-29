#pragma once

#include "zl_arena.h"
#include "zl_config.h"
#include "zl_engine.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace zl {

class HotSAM;
class JsonGrammarGuide;

inline constexpr int W_MTP_DEFAULT = 2048;
inline constexpr int MAX_DRAFT_NODES = 16;
inline constexpr int MAX_VERIFY_K = 64;
inline constexpr int MAX_TREE_K = 16;
inline constexpr std::array<int, 7> SUPPORTED_VERIFY_K = {2, 4, 8, 16, 24, 32, 64};
inline constexpr std::array<int, 8> TREE8_PARENT = {-1, 0, 0, 1, 1, 2, 3, 6};

int pick_suffix_bucket(int match_len);
int clamp_spec_k_for_ctx(int desired_k, int seq_len, int max_ctx_tokens, int max_k);
int64_t sample_categorical_unnorm(const std::vector<float>& probs, std::mt19937_64& rng);
void build_chain_spec(int K, std::vector<int32_t>& parent, std::vector<int32_t>& anc, uint32_t& store_mask);
void build_tree_masks(const std::vector<int32_t>& parent, std::vector<int32_t>& anc, uint32_t& store_mask);

// Exact C++20 port of engine_v3/speculative/suffix.py (O(1) incremental think-aware matcher)
class SuffixNGramMatcher {
public:
    SuffixNGramMatcher() = default;
    explicit SuffixNGramMatcher(const std::vector<int32_t>& initial_tokens);

    void feed(const int32_t* tokens, std::size_t n);
    void feed(const std::vector<int32_t>& tokens) { feed(tokens.data(), tokens.size()); }
    void record_outcome(int accepted);
    void tick_non_suffix();
    bool lookup(bool in_think, int min_draft, int max_draft, std::vector<int32_t>& out_draft) const;
    std::size_t history_size() const { return history_.size(); }

private:
    static uint64_t hash_ngram(const int32_t* ptr, int n);

    std::vector<int32_t> history_;
    // Map (n-3) -> hash -> most recent end_excl position (verified exact against history_!)
    std::array<std::unordered_map<uint64_t, std::size_t>, 4> tables_;
    int streak_ = 0;
    int cooldown_ = 0;
};

// Zero-offload bare-metal sm_120a 1-bit RHT-128 MTP drafter with rolling KV ring & DSpark tree.
class MTPDrafter {
public:
    MTPDrafter(Engine& engine, int max_slots, int w_mtp = W_MTP_DEFAULT, int default_vocab_limit = 98304);
    ~MTPDrafter();

    MTPDrafter(const MTPDrafter&) = delete;
    MTPDrafter& operator=(const MTPDrafter&) = delete;

    int w_mtp() const { return w_mtp_; }
    std::size_t slab_bytes() const { return slab_.size_bytes(); }
    void reset_slot(int slot);
    void clear_graphs();

    void prefill_kv_tail(int slot, const int64_t* d_tok_ids, const __nv_bfloat16* d_h_tail, int n);
    void sync_kv_accepted(int slot, const int64_t* d_tok_ids, const __nv_bfloat16* d_h_states, int M);
    void sync_kv_accepted_host(int slot, const std::vector<int64_t>& toks, const __nv_bfloat16* d_h_states);

    // Zero-sync 1-graph drafters returning GPU int64 tensor pointers
    const int64_t* draft_chain_graph(
        int slot, int64_t last_tok, const __nv_bfloat16* d_last_h, int depth = 3, int vocab_limit = 0);
    const int64_t* draft_chain_step1(
        int slot, int64_t last_tok, const __nv_bfloat16* d_last_h, int vocab_limit, float& p1_out);
    const int64_t* draft_chain_continue(
        int from_d, int to_d, int vocab_limit);
    const int64_t* draft_tree_k8_graph(
        int slot, int64_t last_tok, const __nv_bfloat16* d_last_h, int vocab_limit = 0);

    // Stochastic full-vocab chain drafter (collects target-matched min_p probs on host/GPU)
    struct StochDraft {
        std::vector<int64_t> cands;
        std::vector<int32_t> parents;
        std::vector<std::vector<float>> draft_probs; // length depth, each VOCAB_SIZE
        float p1 = 0.0f;
    };
    StochDraft draft_chain_stoch(
        int slot, int64_t last_tok, const __nv_bfloat16* d_last_h,
        int depth, int vocab_limit, float temp, float min_p, std::mt19937_64& rng,
        float skip_thresh = 0.0f);

    __nv_bfloat16* sync_h_buf() const { return d_sync_h_; }

private:
    void sync_kv_chunk(int slot, const int64_t* d_tok_ids, const __nv_bfloat16* d_h_states, int M);
    void sync_kv_body_small(int M);
    void forward_b(int B, int vocab_limit, const int32_t* widx_use, const int32_t* anc_use);

    Engine& eng_;
    int max_slots_ = 0;
    int scratch_slot_ = 0;
    int w_mtp_ = W_MTP_DEFAULT;
    int default_vocab_limit_ = 98304;
    float sm_scale_log2_ = 0.0f;

    CudaSlab slab_;
    __nv_bfloat16* d_k_ring_ = nullptr;
    __nv_bfloat16* d_v_ring_ = nullptr;
    int32_t* d_kv_len_ = nullptr;

    int32_t* d_slot_ = nullptr;
    int32_t* d_kv_len_buf_ = nullptr;
    int64_t* d_toks_ = nullptr;
    __nv_bfloat16* d_h_in_ = nullptr;
    int32_t* d_widx_ = nullptr;
    int32_t* d_anc_ = nullptr;
    __nv_bfloat16* d_draft_k_ = nullptr;
    __nv_bfloat16* d_draft_v_ = nullptr;

    __nv_bfloat16* d_cat_ = nullptr;
    __nv_bfloat16* d_x_ = nullptr;
    __nv_bfloat16* d_sc_ = nullptr;
    float* d_dummy_rl_ = nullptr;
    int32_t* d_ids_ = nullptr;
    float* d_wts_ = nullptr;
    __nv_bfloat16* d_xlat_ = nullptr;
    __nv_bfloat16* d_xlat_rht_ = nullptr;
    __nv_bfloat16* d_h_rht_ = nullptr;
    float* d_y_ = nullptr;
    __nv_bfloat16* d_rnorm_ = nullptr;
    __nv_bfloat16* d_routed_ = nullptr;
    __nv_bfloat16* d_an_ = nullptr;
    __nv_bfloat16* d_q_ = nullptr;
    __nv_bfloat16* d_k_ = nullptr;
    __nv_bfloat16* d_v_ = nullptr;
    __nv_bfloat16* d_ao_ = nullptr;
    __nv_bfloat16* d_wo_ = nullptr;
    __nv_bfloat16* d_sh_h_ = nullptr;
    __nv_bfloat16* d_sh_out_ = nullptr;
    __nv_bfloat16* d_ho_ = nullptr;
    __nv_bfloat16* d_ho_norm_ = nullptr;
    int32_t* d_top4_ids_ = nullptr;
    float* d_top4_probs_ = nullptr;
    float* d_full_logits_ = nullptr; // allocated lazily only for stochastic drafting

    __nv_bfloat16* d_sync_cat_ = nullptr;
    __nv_bfloat16* d_sync_x_ = nullptr;
    __nv_bfloat16* d_sync_an_ = nullptr;
    __nv_bfloat16* d_sync_k_ = nullptr;
    __nv_bfloat16* d_sync_v_ = nullptr;
    __nv_bfloat16* d_sync_h_ = nullptr;
    int64_t* d_sync_toks_ = nullptr;

    std::array<int32_t*, 8> d_chain_widx_{};
    std::array<int32_t*, 8> d_chain_anc_{};
    std::array<int32_t*, 4> d_tree8_widx_{};
    std::array<int32_t*, 4> d_tree8_anc_{};
    int64_t* d_chain_toks_out_ = nullptr;
    float* d_chain_p1_out_ = nullptr;
    int64_t* d_tree8_toks_out_ = nullptr;
    float* d_tree8_p1_out_ = nullptr;

    std::map<int, std::pair<cudaGraph_t, cudaGraphExec_t>> sync_graphs_;
    std::map<std::pair<int, int>, std::pair<cudaGraph_t, cudaGraphExec_t>> chain_graphs_;
    std::map<int, std::pair<cudaGraph_t, cudaGraphExec_t>> step1_graphs_;
    std::map<std::tuple<int, int, int>, std::pair<cudaGraph_t, cudaGraphExec_t>> chain_cont_graphs_;
    std::map<int, std::pair<cudaGraph_t, cudaGraphExec_t>> tree8_graphs_;
    std::map<std::pair<int, int>, std::pair<cudaGraph_t, cudaGraphExec_t>> step_graphs_;
    PinnedBytes h_tok1_;
    PinnedBytes h_p1_;
    PinnedBytes h_sync_toks_;
};

// Zero-extra-weight CUDA-Graphed Chain/Tree Verifier & Exact FP32 GDP Rollback Engine
class SpecVerifyEngine {
public:
    SpecVerifyEngine(Engine& engine, int max_k = MAX_VERIFY_K, int max_tree_k = MAX_TREE_K, bool use_lm_shortlist = false);
    ~SpecVerifyEngine();

    SpecVerifyEngine(const SpecVerifyEngine&) = delete;
    SpecVerifyEngine& operator=(const SpecVerifyEngine&) = delete;

    int max_k() const { return max_k_; }
    int max_tree_k() const { return max_tree_k_; }
    bool use_lm_shortlist() const { return use_lm_shortlist_; }
    std::size_t slab_bytes() const { return slab_.size_bytes(); }
    void clear_graphs();

    struct VerifyOut {
        const void* logits_dev = nullptr; // float* if is_f32 else __nv_bfloat16*
        bool is_f32 = false;
        const __nv_bfloat16* final_h_dev = nullptr; // [K, DIM]
    };

    VerifyOut verify_candidates_gpu(
        SessionState& session,
        const int64_t* d_cand_tokens,
        int K,
        const int32_t* d_parent_opt = nullptr,
        const int32_t* d_anc_opt = nullptr,
        uint32_t store_mask = 0,
        bool is_chain = true,
        bool use_graph = true,
        float temp_val = 0.0f,
        float min_p_val = 0.005f,
        int use_shortlist_override = -1);

    VerifyOut verify_candidates(
        SessionState& session,
        const std::vector<int64_t>& cand_tokens,
        const std::vector<int32_t>* parent_idx = nullptr,
        bool is_chain = true,
        bool use_graph = true,
        float temp_val = 0.0f,
        float min_p_val = 0.005f,
        int use_shortlist_override = -1);

    void commit_accepted(SessionState& session, const std::vector<int32_t>& accept_idx, int src_slot = -1);

    const int64_t* toks_buf() const { return d_toks_; }
    const int32_t* tree8_par_gpu() const { return d_tree8_par_; }
    const int32_t* tree8_anc_gpu() const { return d_tree8_anc_; }
    uint32_t tree8_store_mask() const { return tree8_store_mask_; }

private:
    void evict_sparse_graphs();
    void ensure_idx_scratch(int page_cap);
    void upload_pt(const SessionState& session);
    void forward_k(int K, int page_cap, bool is_chain, bool sl_active);
    cudaGraphExec_t ensure_verify_graph(int K, int page_cap, bool is_chain, bool sl_active, uint32_t store_mask);

    Engine& eng_;
    int max_k_ = MAX_VERIFY_K;
    int max_tree_k_ = MAX_TREE_K;
    bool use_lm_shortlist_ = false;
    uint32_t tree8_store_mask_ = 0;

    CudaSlab slab_;
    __nv_bfloat16* d_trace_qkv_ = nullptr;
    __nv_bfloat16* d_trace_db_ = nullptr;
    __nv_bfloat16* d_tree_conv_ = nullptr;
    float* d_tree_ssm_ = nullptr;
    __nv_bfloat16* d_cand_k_ = nullptr;
    __nv_bfloat16* d_cand_v_ = nullptr;
    __nv_bfloat16* d_cand_ki_ = nullptr;
    uint8_t* d_ck_f8_ = nullptr;
    float* d_ck_s_ = nullptr;
    uint8_t* d_cv_f8_ = nullptr;
    float* d_cv_s_ = nullptr;

    int64_t* d_toks_ = nullptr;
    int32_t* d_parent_ = nullptr;
    int32_t* d_anc_ = nullptr;
    int32_t* d_slot_ = nullptr;
    int32_t* d_base_seq_len_ = nullptr;
    int32_t* d_store_mask_ = nullptr;
    int32_t* d_accept_ = nullptr;
    int32_t* d_commit_pt_ = nullptr;
    int32_t* d_commit_pt_k_ = nullptr;

    __nv_bfloat16* d_streams_ = nullptr;
    __nv_bfloat16* d_x_norm_ = nullptr;
    __nv_bfloat16* d_sc_norm_ = nullptr;
    __nv_bfloat16* d_x_lat_ = nullptr;
    __nv_bfloat16* d_x_lat_rht_ = nullptr;
    __nv_bfloat16* d_r_normed_ = nullptr;
    __nv_bfloat16* d_routed_ = nullptr;
    int32_t* d_ids_ = nullptr;
    float* d_wts_ = nullptr;

    __nv_bfloat16* d_gdp_q_ = nullptr;
    __nv_bfloat16* d_gdp_k_ = nullptr;
    __nv_bfloat16* d_gdp_v_ = nullptr;
    __nv_bfloat16* d_gdp_g_ = nullptr;
    __nv_bfloat16* d_gdp_d_ = nullptr;
    __nv_bfloat16* d_gdp_b_ = nullptr;
    __nv_bfloat16* d_gdp_o_ = nullptr;

    __nv_bfloat16* d_dsa_q_ = nullptr;
    __nv_bfloat16* d_dsa_ao_ = nullptr;
    __nv_bfloat16* d_dsa_qn_ = nullptr;
    __nv_bfloat16* d_dsa_qi_ = nullptr;
    float* d_dsa_wi_raw_ = nullptr;
    uint8_t* d_dsa_qif8_ = nullptr;
    float* d_dsa_wi_ = nullptr;
    __nv_bfloat16* d_dsa_q_rot_ = nullptr;
    __nv_bfloat16* d_dsa_qi_rot_ = nullptr;
    float* d_dsa_o_fp8c_ = nullptr;
    float* d_dsa_m_fp8c_ = nullptr;
    float* d_dsa_l_fp8c_ = nullptr;
    float* d_dsa_o_rot_ = nullptr;
    float* d_dsa_m_rot_ = nullptr;
    float* d_dsa_l_rot_ = nullptr;
    int32_t* d_dsa_topk_ = nullptr;
    int32_t* d_dsa_seq_len_ = nullptr;
    int32_t* d_all_pages_pcoarse_ = nullptr;
    std::map<int, int32_t*> d_idx_range_contig_;

    // Lazy sparse indexer scratch (> 2048 ctx)
    float* d_fp8_scores_ = nullptr;
    std::size_t fp8_scores_cap_ = 0;
    float* d_zl2_coarse_ = nullptr;
    std::size_t zl2_coarse_cap_ = 0;
    int32_t* d_zl2_cp_ = nullptr;
    float* d_zl2_fine_ = nullptr;

    __nv_bfloat16* d_sh_h_ = nullptr;
    __nv_bfloat16* d_dense_h_ = nullptr;
    __nv_bfloat16* d_logits_bf16_ = nullptr;
    float* d_logits_f32_sl_ = nullptr;
    float* d_sl_temp_ = nullptr;
    float* d_sl_min_p_ = nullptr;
    __nv_bfloat16* d_final_h_ = nullptr;

    std::map<int, int32_t*> d_chain_par_;
    std::map<int, int32_t*> d_chain_anc_;
    int32_t* d_tree8_par_ = nullptr;
    int32_t* d_tree8_anc_ = nullptr;

    PinnedBytes h_pt_1d_;
    PinnedBytes h_toks_;
    PinnedBytes h_par_;
    PinnedBytes h_anc_;
    PinnedBytes h_accept_;
    PinnedBytes h_sl_temp_;
    PinnedBytes h_sl_minp_;
    bool has_last_pt_sig_ = false;
    std::tuple<uint64_t, uint64_t, std::size_t> last_pt_sig_{};

    using GraphKey = std::tuple<int, int, bool, bool>;
    std::map<GraphKey, std::pair<cudaGraph_t, cudaGraphExec_t>> graphs_;
};

struct SpecStepOpts {
    float temp = 0.0f;
    float min_p = 0.005f;
    bool in_think = false;
    std::string mode = "hybrid_k4";
    std::vector<int64_t> eos_token_ids;
    int max_emit = 64;
    int think_budget_left = -1; // -1 = unlimited
    int vocab_limit = 0;        // 0 = default
    std::mt19937_64* rng = nullptr;
    HotSAM* hot_sam = nullptr;
    JsonGrammarGuide* grammar = nullptr;
};

struct SpecStepResult {
    std::vector<int64_t> emitted_tokens; // strictly accepted drafts + 1 bonus (0 rejected drafts!)
    std::string src;
    int K = 0;
    int drafted = 0;
    int accepted = 0;
    bool trimmed = false;
    bool forced_close_think = false;
};

class SpeculativeDecoder {
public:
    SpeculativeDecoder(
        Engine& engine, MTPDrafter* mtp,
        int max_k = MAX_VERIFY_K, int max_tree_k = MAX_TREE_K,
        int vocab_limit = 98304, bool use_lm_shortlist = false);
    ~SpeculativeDecoder();

    SpecVerifyEngine& verifier() { return verifier_; }
    MTPDrafter* mtp() { return mtp_; }
    void clear_graphs() { verifier_.clear_graphs(); }
    bool should_speculate(int active_batch_size) const { return active_batch_size <= 2; }

    SpecStepResult spec_step(
        SessionState& session,
        int64_t last_tok,
        const __nv_bfloat16* d_last_h,
        SuffixNGramMatcher* suffix_matcher,
        const SpecStepOpts& opts);

private:
    Engine& eng_;
    MTPDrafter* mtp_ = nullptr;
    int vocab_limit_ = 98304;
    SpecVerifyEngine verifier_;
    int64_t* d_top1_ids_ = nullptr;
    uint32_t* d_grammar_masks_ = nullptr;
    PinnedBytes h_pair_ids_;
    PinnedBytes h_grammar_masks_;
};

} // namespace zl
