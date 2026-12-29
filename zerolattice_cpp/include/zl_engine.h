#pragma once

#include "zl_arena.h"
#include "zl_config.h"
#include "zl_kernels.h"
#include "zl_pools.h"
#include "zl_telemetry.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace zl {

class MTPDrafter;
class SpecVerifyEngine;
class SpeculativeDecoder;
class Tier3SlabStore;
class RepoSuffixStore;
class JsonVocabTables;

struct EngineConfig {
    std::string zlbin_path = "results/zerolattice_m5.zlbin";
    KVMode kv_mode = KVMode::FP8;
    int max_ctx_tokens = 131072;
    int max_active_slots = 8;
    int max_pages = 0; // 0 = auto-size from remaining VRAM budget
    int p_coarse = P_COARSE_DEFAULT;
    int prefill_chunk_size = 2048;
    double target_vram_mib = 29900.0;
    double max_host_gdp_gib = 8.0;
    double min_host_avail_gib = 12.0;
    double idle_vram_abort_mib = 2000.0;

    bool load_shortlist = true;
    bool load_mtp = true;
    bool enable_speculative = true;
    int max_verify_k = 64;
    int max_tree_k = 16;
    int mtp_vocab_limit = 98304;

    // Runtime tunable flags (A07.4 IMPROVE winner: 2s_vauto_nopdl)
    bool use_l2_pin = true;
    bool use_stream_l2 = true;
    bool use_lm_shortlist = true;
    bool use_lm_stream_l2 = true;
    bool use_2stream_decode = true;
    bool use_pdl = false;
    int gdp_1tok_vsplits = 0;
    bool use_2stream_prefill = true;
    int prefill_moe_ntile = 4;

    // W2 Tier-3 persistent NVMe slab store (disabled when tier3_dir is empty)
    std::string tier3_dir;
    int tier3_slab_gb = 10;
    int tier3_min_tokens = 16384;
    std::string tokenizer_sha256;

    // W4 C++20 JSON grammar piece table (optional)
    std::string vocab_pieces_path;
};

struct GDPHealth {
    bool ssm_finite = true;
    double ssm_rms = 0.0;
    double ssm_max_abs = 0.0;
};

struct CompactMoeBuffers {
    static constexpr int kMaxK = 64;
    static constexpr int kMaxPairs = kMaxK * MOE_TOP_K; // 640

    int32_t* uniq_e = nullptr;
    int32_t* pair_start = nullptr;
    int32_t* pair_count = nullptr;
    int32_t* pair_tok = nullptr;
    float* pair_wt = nullptr;
    int32_t* tok_pairs = nullptr;
    int32_t* n_uniq = nullptr;
    __nv_bfloat16* h_pair = nullptr;
};

class Engine {
public:
    static constexpr int kMaxB = 8;
    static constexpr std::array<int, 4> kSupportedBatchSizes = {1, 2, 4, 8};

    explicit Engine(const EngineConfig& cfg);
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Session lifecycle
    SessionState& create_session(const std::string& session_id, const std::string& project_id = "default");
    SessionState* get_session(const std::string& session_id);
    void destroy_session(const std::string& session_id);

    // Prefill (writes directly into paged DSA & GDP slot; updates MTP KV tail if enabled)
    void prefill_chunk(
        SessionState& session,
        const int64_t* token_ids, int T_tot,
        bool keep_last_logits = true,
        float* host_logits_out = nullptr,
        k::PrefillTimings* timings_opt = nullptr,
        bool sync_after = true);

    // Batched CUDA-Graphed decode (auto-pads non-pow2 onto dedicated scratch slot/page!)
    std::vector<int64_t> decode_step_batch(
        const std::vector<SessionState*>& sessions,
        const std::vector<int64_t>& last_tokens,
        const std::vector<float>* temps = nullptr,
        const std::vector<float>* min_ps = nullptr,
        const std::vector<int64_t>* seeds = nullptr,
        float* host_logits_out = nullptr);

    std::vector<std::vector<int64_t>> decode_batch_steps(
        const std::vector<SessionState*>& sessions,
        const std::vector<int64_t>& first_tokens,
        int n_steps,
        const std::vector<float>* temps = nullptr,
        const std::vector<float>* min_ps = nullptr,
        int64_t seed_base = 0);

    // Pure back-to-back CUDA-Graph replay timing (no per-step D2H sync; matches M06 g1.replay)
    double bench_decode_graph_ms(
        const std::vector<SessionState*>& sessions,
        const std::vector<int64_t>& first_tokens,
        int warmup_steps,
        int bench_steps);

    // Zero-sync graph replay helpers for benchmarking & parity inspection
    int64_t sample_prefill_tok0(float temp, float min_p, int64_t seed);
    GDPHealth compute_gdp_health(int slot) const;
    void copy_last_logits(int row, float* host_out) const;
    void copy_last_x_norm(int row, __nv_bfloat16* d_dst) const;
    void copy_last_x_norm_host(int row, __nv_bfloat16* host_out) const;
    void clear_graphs();
    const char* kv_mode_str() const { return (cfg_.kv_mode == KVMode::ZL2) ? "zl2" : "fp8"; }
    bool has_mtp() const { return mtp_ != nullptr; }
    bool has_shortlist() const { return model_ && model_->has_shortlist(); }
    void set_spec_max_batch(int n) { (void)n; }

    // Runtime mutators for single-process A07.4 IMPROVE racing
    void set_use_pdl(bool on);
    void set_use_2stream_decode(bool on);
    void set_use_stream_l2(bool on);
    void set_gdp_1tok_vsplits(int vs);
    void set_use_l2_pin(bool on);
    void set_use_lm_shortlist(bool on);

    // Accessors
    const EngineConfig& config() const { return cfg_; }
    const ModelWeights& weights() const { return model_->weights(); }
    const ZLBinModel& model() const { return *model_; }
    ThermalPowerGuard& guard() { return *guard_; }
    GDPSlotPool& gdp_pool() { return *gdp_pool_; }
    PagedDSAPool& dsa_pool() { return *dsa_pool_; }
    PrefixCache& prefix_cache() { return *prefix_cache_; }
    SerializedDDR4Swapper& swapper() { return *swapper_; }
    Tier3SlabStore* tier3() { return tier3_.get(); }
    RepoSuffixStore* repo_suffix() { return repo_suffix_.get(); }
    JsonVocabTables* json_vocab() { return json_vocab_.get(); }
    k::PrefillWorkspace& workspace() { return *ws_; }
    MTPDrafter* mtp() { return mtp_.get(); }
    SpeculativeDecoder* speculative() { return spec_.get(); }
    const CompactMoeBuffers& compact_moe() const { return cmoe_; }

    int scratch_gdp_slot() const { return scratch_gdp_slot_; }
    int32_t scratch_dsa_page() const { return scratch_dsa_page_; }
    int max_pages_seq() const { return max_pages_seq_; }
    int64_t l2_pinned_bytes() const { return l2_pinned_bytes_; }
    double dsa_sm_scale_log2() const { return dsa_sm_scale_log2_; }
    cudaStream_t main_stream() const { return s_main_; }
    cudaStream_t moe_stream() const { return s_moe_; }
    cudaEvent_t ev_fork() const { return ev_fork_; }
    cudaEvent_t ev_join() const { return ev_join_; }
    const int32_t* scratch_pt_device_row() const { return d_scratch_pt_row_; }
    const int32_t* idx_range_contig_ptr(int cap_len) const;
    int pick_page_cap(int max_tokens_needed) const;
    void sync_main() const;

    // Debug/parity helpers
    void reset_cfg_cache() { has_last_cfg_sig_ = false; has_last_pt_sig_ = false; }
    std::size_t decode_slab_bytes() const { return decode_slab_.size_bytes(); }
    std::size_t num_cached_graphs() const { return graphs_.size(); }

    // Last-token hidden state slot pool (used by SpeculativeDecoder & MTPDrafter)
    __nv_bfloat16* last_target_h_slot(int slot) const {
        return d_last_target_h_pool_ + (std::size_t)slot * DIM;
    }

private:
    void step_fn_batched(int B, int page_cap);
    void dsa_step_paged(int bi, const BlockWeights& bw, const __nv_bfloat16* hn, int B, int page_cap);
    void dsa_step_zl2_paged(int bi, const BlockWeights& bw, const __nv_bfloat16* hn, int B, int page_cap);
    void run_moe_batched(const BlockWeights& bw, const __nv_bfloat16* x_lat, int B);
    cudaGraphExec_t ensure_graph(int B, int page_cap);
    void upload_batch_state(
        const std::vector<SessionState*>& sessions,
        const std::vector<int64_t>& last_tokens,
        int B,
        const std::vector<float>* temps,
        const std::vector<float>* min_ps,
        const std::vector<int64_t>* seeds);

    struct GraphKey {
        int B = 1;
        int page_cap = 8;
        bool operator<(const GraphKey& o) const {
            return (B != o.B) ? (B < o.B) : (page_cap < o.page_cap);
        }
    };

    struct PtSig {
        std::vector<std::tuple<uint64_t, uint64_t, std::size_t>> items;
        int B = 0;
        bool operator==(const PtSig& o) const { return B == o.B && items == o.items; }
    };

    struct CfgSig {
        std::vector<int32_t> slots;
        std::vector<float> temps;
        std::vector<float> min_ps;
        bool operator==(const CfgSig& o) const {
            return slots == o.slots && temps == o.temps && min_ps == o.min_ps;
        }
    };

    EngineConfig cfg_;
    int max_pages_seq_ = 0;
    double dsa_sm_scale_log2_ = 0.0;
    int scratch_gdp_slot_ = 0;
    int32_t scratch_dsa_page_ = 0;
    int64_t l2_pinned_bytes_ = 0;
    uint64_t next_session_uid_ = 1;

    std::unique_ptr<ThermalPowerGuard> guard_;
    std::unique_ptr<ZLBinModel> model_;
    std::unique_ptr<k::PrefillWorkspace> ws_;
    std::unique_ptr<GDPSlotPool> gdp_pool_;
    std::unique_ptr<PagedDSAPool> dsa_pool_;
    std::unique_ptr<SerializedDDR4Swapper> swapper_;
    std::unique_ptr<PrefixCache> prefix_cache_;
    std::unique_ptr<Tier3SlabStore> tier3_;
    std::unique_ptr<RepoSuffixStore> repo_suffix_;
    std::unique_ptr<JsonVocabTables> json_vocab_;
    std::unique_ptr<MTPDrafter> mtp_;
    std::unique_ptr<SpeculativeDecoder> spec_;

    cudaStream_t s_main_ = nullptr;
    cudaStream_t s_moe_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;
    cudaEvent_t ev_pf_h2d_ = nullptr;
    bool pf_h2d_pending_ = false;

    CudaSlab decode_slab_;
    CompactMoeBuffers cmoe_{};

    // Static decode IO & scratch (Bmax = 8)
    __nv_bfloat16* d_streams_ = nullptr;
    __nv_bfloat16* d_x_norm_ = nullptr;
    __nv_bfloat16* d_sc_norm_ = nullptr;
    __nv_bfloat16* d_x_lat_ = nullptr;
    __nv_bfloat16* d_x_lat_rht_ = nullptr;
    __nv_bfloat16* d_r_normed_ = nullptr;
    __nv_bfloat16* d_routed_ = nullptr;
    __nv_bfloat16* d_gdp_q_ = nullptr;
    __nv_bfloat16* d_gdp_k_ = nullptr;
    __nv_bfloat16* d_gdp_v_ = nullptr;
    __nv_bfloat16* d_gdp_g_ = nullptr;
    __nv_bfloat16* d_gdp_d_ = nullptr;
    __nv_bfloat16* d_gdp_b_ = nullptr;
    __nv_bfloat16* d_gdp_o_ = nullptr;
    __nv_bfloat16* d_dsa_q_ = nullptr;
    __nv_bfloat16* d_dsa_k_ = nullptr;
    __nv_bfloat16* d_dsa_v_ = nullptr;
    __nv_bfloat16* d_dsa_qn_ = nullptr;
    __nv_bfloat16* d_dsa_qi_ = nullptr;
    __nv_bfloat16* d_dsa_ki_ = nullptr;
    float* d_dsa_wi_raw_ = nullptr;
    uint8_t* d_dsa_qif8_ = nullptr;
    float* d_dsa_wi_ = nullptr;
    __nv_bfloat16* d_dsa_q_rot_ = nullptr;
    __nv_bfloat16* d_dsa_qi_rot_ = nullptr;
    __nv_bfloat16* d_dsa_ao_ = nullptr;
    __nv_bfloat16* d_sh_h_ = nullptr;
    __nv_bfloat16* d_dense_h_ = nullptr;
    __nv_bfloat16* d_lm_out_bf16_ = nullptr;
    float* d_logits_ = nullptr;

    // B=1 MoE scratch
    __nv_bfloat16* d_moe_h1_ = nullptr;
    __nv_bfloat16* d_moe_hrht1_ = nullptr;
    float* d_moe_y1_ = nullptr;
    int32_t* d_ids_b10_ = nullptr;
    float* d_wts_b10_ = nullptr;

    // Paged DSA buffers
    int32_t* d_page_tables_ = nullptr;
    int32_t* d_scratch_pt_row_ = nullptr;
    int32_t* d_slot_ids_ = nullptr;
    int64_t* d_tok_ = nullptr;
    int32_t* d_pos_ = nullptr;
    int32_t* d_seq_len_ = nullptr;
    float* d_dsa_scores_ = nullptr;         // FP8 mode: [Bmax * max_ctx_tokens]
    float* d_dsa_coarse_scores_ = nullptr;  // ZL2 mode: [Bmax * max_pages_seq]
    int32_t* d_dsa_coarse_pages_ = nullptr; // ZL2 mode: [Bmax * p_coarse]
    float* d_dsa_fine_scores_ = nullptr;    // ZL2 mode: [Bmax * p_coarse * 64]
    int32_t* d_all_pages_pcoarse_ = nullptr;// ZL2 mode: [Bmax * p_coarse]
    float* d_dsa_o_fp8_ = nullptr;
    float* d_dsa_m_fp8_ = nullptr;
    float* d_dsa_l_fp8_ = nullptr;
    float* d_dsa_o_rot_ = nullptr;
    float* d_dsa_m_zl2_ = nullptr;
    float* d_dsa_l_zl2_ = nullptr;
    int32_t* d_dsa_topk_ = nullptr;
    std::map<int, int32_t*> d_idx_range_contig_; // cap_len -> [Bmax * cap_len]

    // Sampler buffers
    float* d_temp_ = nullptr;
    float* d_min_p_ = nullptr;
    int64_t* d_seed_ = nullptr;
    int64_t* d_next_tok_ = nullptr;

    // Prefill & slot hidden-state buffers
    int64_t* d_pf_toks_ = nullptr;
    float* d_pf_logits_ = nullptr;
    __nv_bfloat16* d_last_target_h_pool_ = nullptr;

    // Pinned host staging buffers
    PinnedBytes h_pt_buf_;
    PinnedBytes h_scratch_pt_row_;
    PinnedBytes h_slots_;
    PinnedBytes h_toks_;
    PinnedBytes h_pos_;
    PinnedBytes h_temp_;
    PinnedBytes h_minp_;
    PinnedBytes h_seed_;
    PinnedBytes h_next_tok_;
    PinnedBytes h_pf_toks_;

    bool has_last_pt_sig_ = false;
    PtSig last_pt_sig_{};
    bool has_last_cfg_sig_ = false;
    CfgSig last_cfg_sig_{};

    std::map<GraphKey, std::pair<cudaGraph_t, cudaGraphExec_t>> graphs_;
    std::unordered_map<std::string, SessionState> sessions_;
};

} // namespace zl
