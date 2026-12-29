#include "zl_speculative.h"
#include "zl_grammar.h"
#include "zl_suffix_sam.h"
#include "../kernels/zl_cuda_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace zl {

namespace {

inline int next_pad_small(int m) {
    for (int b : {1, 2, 4, 8, 16, 24, 32}) {
        if (b >= m) return b;
    }
    return 32;
}

inline int32_t u32_to_i32(uint32_t u) {
    return static_cast<int32_t>(u);
}

inline std::vector<float> min_p_probs_host(const float* logits, int V, float temp, float min_p) {
    std::vector<float> p(V, 0.0f);
    if (temp <= 0.0f) {
        int bi = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; bi = i; }
        }
        p[bi] = 1.0f;
        return p;
    }
    double inv_t = 1.0 / static_cast<double>(temp);
    double smax = -1e300;
    for (int i = 0; i < V; ++i) {
        double v = static_cast<double>(logits[i]) * inv_t;
        if (v > smax) smax = v;
    }
    double thr = (min_p > 0.0f) ? (smax + std::log(std::max(static_cast<double>(min_p), 1e-30))) : -1e300;
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        double v = static_cast<double>(logits[i]) * inv_t;
        if (v >= thr) {
            double e = std::exp(v - smax);
            p[i] = static_cast<float>(e);
            sum += e;
        }
    }
    if (sum > 0.0) {
        double inv = 1.0 / sum;
        for (int i = 0; i < V; ++i) p[i] = static_cast<float>(static_cast<double>(p[i]) * inv);
    }
    return p;
}

} // namespace

int64_t sample_categorical_unnorm(const std::vector<float>& probs, std::mt19937_64& rng) {
    double total = 0.0;
    int64_t last_nz = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            total += static_cast<double>(probs[i]);
            last_nz = static_cast<int64_t>(i);
        }
    }
    if (total <= 0.0) return 0;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(rng) * total;
    double acc = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            acc += static_cast<double>(probs[i]);
            if (u <= acc) return static_cast<int64_t>(i);
        }
    }
    return last_nz;
}

int clamp_spec_k_for_ctx(int desired_k, int seq_len, int max_ctx_tokens, int max_k) {
    int ctx_rem = max_ctx_tokens - seq_len;
    if (ctx_rem < 2) return 0;
    int cap = std::min({desired_k, max_k, ctx_rem});
    for (auto it = SUPPORTED_VERIFY_K.rbegin(); it != SUPPORTED_VERIFY_K.rend(); ++it) {
        if (*it <= cap) return *it;
    }
    return 0;
}

int pick_suffix_bucket(int match_len) {
    int need = 1 + match_len;
    if (need <= 4) return 4;
    if (need <= 8) return 8;
    if (need <= 16) return 16;
    if (need <= 24) return 24;
    if (need <= 44) return 32;
    return 64;
}

void build_chain_spec(int K, std::vector<int32_t>& parent, std::vector<int32_t>& anc, uint32_t& store_mask) {
    parent.resize(K);
    anc.resize(K);
    for (int j = 0; j < K; ++j) {
        parent[j] = j - 1;
        uint32_t m = (j < 31) ? ((1u << (j + 1)) - 1u) : 0xFFFFFFFFu;
        anc[j] = u32_to_i32(m);
    }
    store_mask = 0u;
}

void build_tree_masks(const std::vector<int32_t>& parent, std::vector<int32_t>& anc, uint32_t& store_mask) {
    int K = static_cast<int>(parent.size());
    ZL_CHECK(K >= 1 && K <= MAX_VERIFY_K, "build_tree_masks invalid K");
    anc.assign(K, 0);
    store_mask = 0u;
    for (int j = 0; j < K; ++j) {
        int p = parent[j];
        ZL_CHECK(p < j, "parent_idx must be topological (p < j)");
        if (p < 0) {
            anc[j] = u32_to_i32(1u << j);
        } else {
            anc[j] = u32_to_i32(static_cast<uint32_t>(anc[p]) | (1u << j));
            if (p != j - 1) store_mask |= (1u << p);
        }
    }
}

// ---------------------------------------------------------------------------
// SuffixNGramMatcher
// ---------------------------------------------------------------------------
SuffixNGramMatcher::SuffixNGramMatcher(const std::vector<int32_t>& initial_tokens) {
    feed(initial_tokens);
}

uint64_t SuffixNGramMatcher::hash_ngram(const int32_t* ptr, int n) {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
    for (int i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

void SuffixNGramMatcher::record_outcome(int accepted) {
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

void SuffixNGramMatcher::tick_non_suffix() {
    if (cooldown_ > 0) cooldown_ -= 1;
    streak_ = 0;
}

void SuffixNGramMatcher::feed(const int32_t* tokens, std::size_t n) {
    if (n == 0) return;
    history_.reserve(history_.size() + n);
    for (std::size_t i = 0; i < n; ++i) {
        history_.push_back(tokens[i]);
        std::size_t prev_end = history_.size() - 1;
        for (int ng = 3; ng <= 6; ++ng) {
            if (prev_end >= static_cast<std::size_t>(ng)) {
                uint64_t key = hash_ngram(history_.data() + (prev_end - ng), ng);
                tables_[ng - 3][key] = prev_end;
            }
        }
    }
}

bool SuffixNGramMatcher::lookup(bool in_think, int min_draft, int max_draft, std::vector<int32_t>& out_draft) const {
    out_draft.clear();
    if (cooldown_ > 0) return false;
    std::size_t cur_end = history_.size();

    std::vector<int> n_order;
    if (in_think) {
        if (streak_ == 0) n_order = {6};
        else n_order = {6, 5};
    } else {
        if (streak_ == 0) n_order = {6, 5};
        else n_order = {6, 5, 4};
    }

    for (int ng : n_order) {
        if (cur_end < static_cast<std::size_t>(ng)) continue;
        uint64_t key = hash_ngram(history_.data() + (cur_end - ng), ng);
        auto it = tables_[ng - 3].find(key);
        if (it == tables_[ng - 3].end()) continue;
        std::size_t prev_end = it->second;
        if (prev_end >= cur_end || prev_end < static_cast<std::size_t>(ng)) continue;
        // Exact token-by-token check prevents any hash-collision false positive!
        if (std::memcmp(history_.data() + (prev_end - ng),
                        history_.data() + (cur_end - ng),
                        static_cast<std::size_t>(ng) * sizeof(int32_t)) != 0) {
            continue;
        }
        int eff_max = (streak_ >= 1) ? std::min(max_draft, 63)
                    : ((!in_think && ng == 6) ? std::min(max_draft, 31) : std::min(max_draft, 15));
        int avail = std::min(eff_max, static_cast<int>(cur_end - prev_end));
        if (avail < min_draft) continue;
        out_draft.assign(history_.begin() + prev_end, history_.begin() + prev_end + avail);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// MTPDrafter
// ---------------------------------------------------------------------------
MTPDrafter::MTPDrafter(Engine& engine, int max_slots, int w_mtp, int default_vocab_limit)
    : eng_(engine),
      max_slots_(max_slots),
      scratch_slot_(engine.scratch_gdp_slot()),
      w_mtp_(w_mtp),
      default_vocab_limit_(default_vocab_limit) {
    ZL_CHECK(eng_.model().has_mtp() && eng_.model().has_shortlist(),
             "MTPDrafter requires MTP and shortlist weights");
    sm_scale_log2_ = static_cast<float>(std::pow(static_cast<double>(DSA_HEAD_DIM), -0.5) * 1.4426950408889634);

    auto add = [](std::size_t& off, std::size_t b) { off += align_up_256(b); };
    std::size_t tot = 0;
    const int Bmax = 4;
    add(tot, (std::size_t)max_slots_ * w_mtp_ * DSA_HEAD_DIM * 2); // k_ring
    add(tot, (std::size_t)max_slots_ * w_mtp_ * DSA_HEAD_DIM * 2); // v_ring
    add(tot, (std::size_t)max_slots_ * sizeof(int32_t));           // kv_len
    add(tot, 256); // slot_buf
    add(tot, 256); // kv_len_buf
    add(tot, (std::size_t)Bmax * sizeof(int64_t));
    add(tot, (std::size_t)Bmax * DIM * 2);
    add(tot, (std::size_t)Bmax * sizeof(int32_t));
    add(tot, (std::size_t)Bmax * sizeof(int32_t));
    add(tot, (std::size_t)MAX_DRAFT_NODES * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)MAX_DRAFT_NODES * DSA_HEAD_DIM * 2);

    add(tot, (std::size_t)Bmax * DIM * 2 * 2); // cat
    add(tot, (std::size_t)Bmax * DIM * 2); // x
    add(tot, (std::size_t)Bmax * DIM * 2); // sc
    add(tot, 256); // dummy_rl
    add(tot, (std::size_t)Bmax * MOE_TOP_K * sizeof(int32_t));
    add(tot, (std::size_t)Bmax * MOE_TOP_K * sizeof(float));
    add(tot, (std::size_t)Bmax * MOE_LATENT_DIM * 2);
    add(tot, (std::size_t)Bmax * MOE_LATENT_DIM * 2);
    add(tot, (std::size_t)Bmax * MOE_TOP_K * MOE_HIDDEN_DIM * 2);
    add(tot, (std::size_t)Bmax * MOE_TOP_K * MOE_LATENT_DIM * sizeof(float));
    add(tot, (std::size_t)Bmax * MOE_LATENT_DIM * 2);
    add(tot, (std::size_t)Bmax * DIM * 2); // routed
    add(tot, (std::size_t)Bmax * DIM * 2); // an
    add(tot, (std::size_t)Bmax * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)Bmax * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)Bmax * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)Bmax * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)Bmax * DIM * 2); // wo
    add(tot, (std::size_t)Bmax * MOE_HIDDEN_DIM * 2); // sh_h
    add(tot, (std::size_t)Bmax * DIM * 2); // sh_out
    add(tot, (std::size_t)Bmax * DIM * 2); // ho
    add(tot, (std::size_t)Bmax * DIM * 2); // ho_norm
    add(tot, (std::size_t)Bmax * 4 * sizeof(int32_t));
    add(tot, (std::size_t)Bmax * 4 * sizeof(float));

    // Sync buffers (M <= 64)
    add(tot, (std::size_t)64 * DIM * 2 * 2);
    add(tot, (std::size_t)64 * DIM * 2);
    add(tot, (std::size_t)64 * DIM * 2);
    add(tot, (std::size_t)64 * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)64 * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)64 * DIM * 2);
    add(tot, (std::size_t)64 * sizeof(int64_t));

    // Chain & tree8 static topology + outputs
    add(tot, (std::size_t)(8 + 8 + 4 + 4) * 256);
    add(tot, 8 * sizeof(int64_t));
    add(tot, 8 * sizeof(float));
    add(tot, 8 * sizeof(int64_t));
    add(tot, 256);

    slab_ = CudaSlab(tot);
    cudaStream_t st = eng_.main_stream();
    ZL_CUDA_CHECK(cudaMemsetAsync(slab_.data(), 0, slab_.size_bytes(), st));

    d_k_ring_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)max_slots_ * w_mtp_ * DSA_HEAD_DIM * 2));
    d_v_ring_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)max_slots_ * w_mtp_ * DSA_HEAD_DIM * 2));
    d_kv_len_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)max_slots_ * sizeof(int32_t)));
    d_slot_ = static_cast<int32_t*>(slab_.alloc_aligned(256));
    d_kv_len_buf_ = static_cast<int32_t*>(slab_.alloc_aligned(256));
    d_toks_ = static_cast<int64_t*>(slab_.alloc_aligned((std::size_t)Bmax * sizeof(int64_t)));
    d_h_in_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_widx_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)Bmax * sizeof(int32_t)));
    d_anc_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)Bmax * sizeof(int32_t)));
    d_draft_k_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)MAX_DRAFT_NODES * DSA_HEAD_DIM * 2));
    d_draft_v_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)MAX_DRAFT_NODES * DSA_HEAD_DIM * 2));

    d_cat_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2 * 2));
    d_x_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_sc_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_dummy_rl_ = static_cast<float*>(slab_.alloc_aligned(256));
    d_ids_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_TOP_K * sizeof(int32_t)));
    d_wts_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_TOP_K * sizeof(float)));
    d_xlat_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_LATENT_DIM * 2));
    d_xlat_rht_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_LATENT_DIM * 2));
    d_h_rht_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_TOP_K * MOE_HIDDEN_DIM * 2));
    d_y_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_TOP_K * MOE_LATENT_DIM * sizeof(float)));
    d_rnorm_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_LATENT_DIM * 2));
    d_routed_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_an_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_q_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_k_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DSA_HEAD_DIM * 2));
    d_v_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DSA_HEAD_DIM * 2));
    d_ao_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_wo_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_sh_h_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * MOE_HIDDEN_DIM * 2));
    d_sh_out_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_ho_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_ho_norm_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)Bmax * DIM * 2));
    d_top4_ids_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)Bmax * 4 * sizeof(int32_t)));
    d_top4_probs_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)Bmax * 4 * sizeof(float)));

    d_sync_cat_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)64 * DIM * 2 * 2));
    d_sync_x_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)64 * DIM * 2));
    d_sync_an_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)64 * DIM * 2));
    d_sync_k_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)64 * DSA_HEAD_DIM * 2));
    d_sync_v_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)64 * DSA_HEAD_DIM * 2));
    d_sync_h_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)64 * DIM * 2));
    d_sync_toks_ = static_cast<int64_t*>(slab_.alloc_aligned((std::size_t)64 * sizeof(int64_t)));

    for (int d = 0; d < 8; ++d) {
        d_chain_widx_[d] = static_cast<int32_t*>(slab_.alloc_aligned(256));
        d_chain_anc_[d] = static_cast<int32_t*>(slab_.alloc_aligned(256));
        int32_t w = d;
        int32_t a = (1 << (d + 1)) - 1;
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_chain_widx_[d], &w, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_chain_anc_[d], &a, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    const int32_t tw[4][2] = {{0, 0}, {1, 2}, {3, 0}, {6, 0}};
    const int32_t ta[4][2] = {{0b1, 0}, {0b11, 0b101}, {0b1011, 0}, {0b1001011, 0}};
    for (int s = 0; s < 4; ++s) {
        d_tree8_widx_[s] = static_cast<int32_t*>(slab_.alloc_aligned(256));
        d_tree8_anc_[s] = static_cast<int32_t*>(slab_.alloc_aligned(256));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_tree8_widx_[s], tw[s], 8, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_tree8_anc_[s], ta[s], 8, cudaMemcpyHostToDevice, st));
    }
    d_chain_toks_out_ = static_cast<int64_t*>(slab_.alloc_aligned(8 * sizeof(int64_t)));
    d_chain_p1_out_ = static_cast<float*>(slab_.alloc_aligned(8 * sizeof(float)));
    d_tree8_toks_out_ = static_cast<int64_t*>(slab_.alloc_aligned(8 * sizeof(int64_t)));
    d_tree8_p1_out_ = static_cast<float*>(slab_.alloc_aligned(256));
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));
    h_tok1_ = PinnedBytes(sizeof(int64_t));
    h_p1_ = PinnedBytes(32);
    h_sync_toks_ = PinnedBytes(64 * sizeof(int64_t));
}

MTPDrafter::~MTPDrafter() {
    clear_graphs();
    if (d_full_logits_) {
        cudaFree(d_full_logits_);
        d_full_logits_ = nullptr;
    }
}

void MTPDrafter::clear_graphs() {
    auto free_map = [](auto& mp) {
        for (auto& kv : mp) {
            cudaGraphExecDestroy(kv.second.second);
            cudaGraphDestroy(kv.second.first);
        }
        mp.clear();
    };
    cudaStreamSynchronize(eng_.main_stream());
    free_map(sync_graphs_);
    free_map(chain_graphs_);
    free_map(step1_graphs_);
    free_map(chain_cont_graphs_);
    free_map(tree8_graphs_);
    free_map(step_graphs_);
}

void MTPDrafter::reset_slot(int slot) {
    cudaStream_t st = eng_.main_stream();
    ZL_CUDA_CHECK(cudaMemsetAsync(d_kv_len_ + slot, 0, sizeof(int32_t), st));
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));
}

void MTPDrafter::sync_kv_body_small(int M) {
    cudaStream_t st = eng_.main_stream();
    const auto& mw = eng_.weights();
    const auto& mtp = mw.mtp;
    int b_pad = next_pad_small(M);

    k::embed_fp8_lookup(d_sync_toks_, mw.embed_fp8, static_cast<const __half*>(mw.embed_row_scale),
                        d_sync_x_, M, false, st);
    k::mtp_embed_concat_norm(d_sync_x_, d_sync_h_,
                             static_cast<const __nv_bfloat16*>(mtp.norm_e),
                             static_cast<const __nv_bfloat16*>(mtp.norm_h),
                             d_sync_cat_, M, st);
    k::fp8_gemv(d_sync_cat_, mtp.linear.weight_fp8, mtp.linear.row_scale, d_sync_x_,
                b_pad, DIM, DIM * 2, 0, false, nullptr, false, nullptr, nullptr, false, st);
    k::rms_norm_bf16(d_sync_x_, static_cast<const __nv_bfloat16*>(mtp.attn_norm), d_sync_an_, M, DIM, NORM_EPS, st);
    k::fp8_gemv(d_sync_an_, mtp.wk.weight_fp8, mtp.wk.row_scale, d_sync_k_,
                b_pad, DSA_HEAD_DIM, DIM, 0, false, nullptr, false, nullptr, nullptr, false, st);
    k::fp8_gemv(d_sync_an_, mtp.wv.weight_fp8, mtp.wv.row_scale, d_sync_v_,
                b_pad, DSA_HEAD_DIM, DIM, 0, false, nullptr, false, nullptr, nullptr, false, st);
    k::mtp_kv_append(d_sync_k_, d_sync_v_, d_k_ring_, d_v_ring_, d_slot_, d_kv_len_buf_, w_mtp_, M, st);
}

void MTPDrafter::sync_kv_chunk(int slot, const int64_t* d_tok_ids, const __nv_bfloat16* d_h_states, int M) {
    if (M <= 0) return;
    cudaStream_t st = eng_.main_stream();
    if (M <= 8) {
        if (d_tok_ids != d_sync_toks_) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(d_sync_toks_, d_tok_ids, (std::size_t)M * sizeof(int64_t), cudaMemcpyDeviceToDevice, st));
        }
        if (d_h_states != d_sync_h_) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(d_sync_h_, d_h_states, (std::size_t)M * DIM * 2, cudaMemcpyDeviceToDevice, st));
        }
        k::fill_i32(d_slot_, slot, 1, st);
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, d_kv_len_ + slot, 4, cudaMemcpyDeviceToDevice, st));

        auto it = sync_graphs_.find(M);
        if (it == sync_graphs_.end()) {
            int32_t s_slot = 0, s_kvlen = 0;
            std::vector<int64_t> s_toks(M);
            std::vector<uint16_t> s_hin((std::size_t)M * DIM);
            ZL_CUDA_CHECK(cudaMemcpyAsync(&s_slot, d_slot_, 4, cudaMemcpyDeviceToHost, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(&s_kvlen, d_kv_len_buf_, 4, cudaMemcpyDeviceToHost, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(s_toks.data(), d_sync_toks_, M * 8, cudaMemcpyDeviceToHost, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(s_hin.data(), d_sync_h_, (std::size_t)M * DIM * 2, cudaMemcpyDeviceToHost, st));
            ZL_CUDA_CHECK(cudaStreamSynchronize(st));

            k::fill_i32(d_slot_, scratch_slot_, 1, st);
            ZL_CUDA_CHECK(cudaMemsetAsync(d_kv_len_buf_, 0, 4, st));
            ZL_CUDA_CHECK(cudaMemsetAsync(d_sync_toks_, 0, M * 8, st));
            ZL_CUDA_CHECK(cudaMemsetAsync(d_sync_h_, 0, (std::size_t)M * DIM * 2, st));
            for (int w = 0; w < 2; ++w) sync_kv_body_small(M);
            ZL_CUDA_CHECK(cudaStreamSynchronize(st));

            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            ZL_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            sync_kv_body_small(M);
            ZL_CUDA_CHECK(cudaStreamEndCapture(st, &g));
            ZL_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

            ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_, &s_slot, 4, cudaMemcpyHostToDevice, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, &s_kvlen, 4, cudaMemcpyHostToDevice, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(d_sync_toks_, s_toks.data(), M * 8, cudaMemcpyHostToDevice, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(d_sync_h_, s_hin.data(), (std::size_t)M * DIM * 2, cudaMemcpyHostToDevice, st));
            ZL_CUDA_CHECK(cudaStreamSynchronize(st));
            it = sync_graphs_.emplace(M, std::make_pair(g, ge)).first;
        }
        ZL_CUDA_CHECK(cudaGraphLaunch(it->second.second, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_ + slot, d_kv_len_buf_, 4, cudaMemcpyDeviceToDevice, st));
        return;
    }

    // M in 9..64 (or loop chunks <= 64): zero dynamic allocs!
    const auto& mw = eng_.weights();
    const auto& mtp = mw.mtp;
    for (int off = 0; off < M; off += 64) {
        int c = std::min(64, M - off);
        k::embed_fp8_lookup(d_tok_ids + off, mw.embed_fp8, static_cast<const __half*>(mw.embed_row_scale),
                            d_sync_x_, c, false, st);
        k::mtp_embed_concat_norm(d_sync_x_, d_h_states + (std::size_t)off * DIM,
                                 static_cast<const __nv_bfloat16*>(mtp.norm_e),
                                 static_cast<const __nv_bfloat16*>(mtp.norm_h),
                                 d_sync_cat_, c, st);
        for (int s0 = 0; s0 < c; s0 += 32) {
            int sub = std::min(32, c - s0);
            int b_pad = next_pad_small(sub);
            k::fp8_gemv(d_sync_cat_ + (std::size_t)s0 * DIM * 2, mtp.linear.weight_fp8, mtp.linear.row_scale,
                        d_sync_x_ + (std::size_t)s0 * DIM, b_pad, DIM, DIM * 2, 0, false, nullptr, false, nullptr, nullptr, false, st);
        }
        k::rms_norm_bf16(d_sync_x_, static_cast<const __nv_bfloat16*>(mtp.attn_norm), d_sync_an_, c, DIM, NORM_EPS, st);
        for (int s0 = 0; s0 < c; s0 += 32) {
            int sub = std::min(32, c - s0);
            int b_pad = next_pad_small(sub);
            k::fp8_gemv(d_sync_an_ + (std::size_t)s0 * DIM, mtp.wk.weight_fp8, mtp.wk.row_scale,
                        d_sync_k_ + (std::size_t)s0 * DSA_HEAD_DIM, b_pad, DSA_HEAD_DIM, DIM, 0, false, nullptr, false, nullptr, nullptr, false, st);
            k::fp8_gemv(d_sync_an_ + (std::size_t)s0 * DIM, mtp.wv.weight_fp8, mtp.wv.row_scale,
                        d_sync_v_ + (std::size_t)s0 * DSA_HEAD_DIM, b_pad, DSA_HEAD_DIM, DIM, 0, false, nullptr, false, nullptr, nullptr, false, st);
        }
        k::fill_i32(d_slot_, slot, 1, st);
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, d_kv_len_ + slot, 4, cudaMemcpyDeviceToDevice, st));
        k::mtp_kv_append(d_sync_k_, d_sync_v_, d_k_ring_, d_v_ring_, d_slot_, d_kv_len_buf_, w_mtp_, c, st);
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_ + slot, d_kv_len_buf_, 4, cudaMemcpyDeviceToDevice, st));
    }
}

void MTPDrafter::prefill_kv_tail(int slot, const int64_t* d_tok_ids, const __nv_bfloat16* d_h_tail, int n) {
    if (n <= 0) return;
    if (n > w_mtp_) {
        int skip = n - w_mtp_;
        d_tok_ids += skip;
        d_h_tail += (std::size_t)skip * DIM;
        n = w_mtp_;
    }
    sync_kv_chunk(slot, d_tok_ids, d_h_tail, n);
}

void MTPDrafter::sync_kv_accepted(int slot, const int64_t* d_tok_ids, const __nv_bfloat16* d_h_states, int M) {
    sync_kv_chunk(slot, d_tok_ids, d_h_states, M);
}

void MTPDrafter::sync_kv_accepted_host(int slot, const std::vector<int64_t>& toks, const __nv_bfloat16* d_h_states) {
    if (toks.empty()) return;
    cudaStream_t st = eng_.main_stream();
    int M = static_cast<int>(toks.size());
    ZL_CHECK(M <= 64, "sync_kv_accepted_host M<=64");
    std::memcpy(h_sync_toks_.data(), toks.data(), (std::size_t)M * sizeof(int64_t));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_sync_toks_, h_sync_toks_.data(), (std::size_t)M * sizeof(int64_t), cudaMemcpyHostToDevice, st));
    sync_kv_chunk(slot, d_sync_toks_, d_h_states, M);
}

void MTPDrafter::forward_b(int B, int vocab_limit, const int32_t* widx_use, const int32_t* anc_use) {
    cudaStream_t st = eng_.main_stream();
    cudaStream_t s_moe = eng_.moe_stream();
    cudaEvent_t ef = eng_.ev_fork();
    cudaEvent_t ej = eng_.ev_join();
    const auto& mw = eng_.weights();
    const auto& mtp = mw.mtp;
    const auto& sl = mw.shortlist;
    const bool sl2 = eng_.config().use_stream_l2;
    const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);

    k::embed_fp8_lookup(d_toks_, mw.embed_fp8, static_cast<const __half*>(mw.embed_row_scale),
                        d_x_, B, false, st);
    k::mtp_embed_concat_norm(d_x_, d_h_in_,
                             static_cast<const __nv_bfloat16*>(mtp.norm_e),
                             static_cast<const __nv_bfloat16*>(mtp.norm_h),
                             d_cat_, B, st);
    k::fp8_gemv(d_cat_, mtp.linear.weight_fp8, mtp.linear.row_scale, d_x_,
                B, DIM, DIM * 2, 0, sl2, nullptr, false, nullptr, nullptr, false, st);

    k::rms_norm_bf16(d_x_, static_cast<const __nv_bfloat16*>(mtp.sc_norm), d_sc_, B, DIM, NORM_EPS, st);
    ZL_CUDA_CHECK(cudaEventRecord(ef, st));
    ZL_CUDA_CHECK(cudaStreamWaitEvent(s_moe, ef, 0));
    k::router_down_fwht(
        d_sc_, d_dummy_rl_, static_cast<const __nv_bfloat16*>(mtp.sc_norm),
        static_cast<const __nv_bfloat16*>(mtp.gate), mtp.rbias,
        mtp.r_down.weight_fp8, mtp.r_down.row_scale, rht_t,
        d_sc_, d_ids_, d_wts_, d_xlat_, d_xlat_rht_,
        B, true, sl2, true, s_moe);
    k::mtp_moe_1bit(
        d_xlat_rht_, d_ids_, d_wts_,
        mtp.w1_bits, static_cast<const __half*>(mtp.w1_sc),
        mtp.w2_bits, static_cast<const __half*>(mtp.w2_sc),
        rht_t, static_cast<const __nv_bfloat16*>(mtp.r_norm),
        d_h_rht_, d_y_, d_rnorm_, B, s_moe);
    k::fp8_gemv(d_rnorm_, mtp.r_up.weight_fp8, mtp.r_up.row_scale, d_routed_,
                B, DIM, MOE_LATENT_DIM, 0, sl2, nullptr, false, nullptr, nullptr, true, s_moe);
    ZL_CUDA_CHECK(cudaEventRecord(ej, s_moe));

    k::rms_norm_bf16(d_x_, static_cast<const __nv_bfloat16*>(mtp.attn_norm), d_an_, B, DIM, NORM_EPS, st);
    k::dsa_qkv_fp8(
        d_an_, mtp.wq.weight_fp8, mtp.wq.row_scale,
        mtp.wk.weight_fp8, mtp.wk.row_scale,
        mtp.wv.weight_fp8, mtp.wv.row_scale,
        d_q_, d_k_, d_v_, B, st);
    k::mtp_attn_tree(
        d_q_, d_k_, d_v_, d_k_ring_, d_v_ring_, d_draft_k_, d_draft_v_,
        widx_use, reinterpret_cast<const uint32_t*>(anc_use),
        d_slot_, d_kv_len_buf_, B, w_mtp_, sm_scale_log2_, d_ao_, st);
    k::fp8_gemv(d_ao_, mtp.wo.weight_fp8, mtp.wo.row_scale, d_wo_,
                B, DIM, DSA_Q_HEADS * DSA_HEAD_DIM, 0, sl2, nullptr, false, nullptr, nullptr, false, st);
    k::residual_add_bf16(d_x_, d_wo_, nullptr, d_x_, (int64_t)B * DIM, st);

    k::rms_norm_bf16(d_x_, static_cast<const __nv_bfloat16*>(mtp.ffn_norm), d_an_, B, DIM, NORM_EPS, st);
    k::fp8_gemv(d_an_, mtp.sh_w1.weight_fp8, mtp.sh_w1.row_scale, d_sh_h_,
                B, MOE_HIDDEN_DIM, DIM, 1, sl2, nullptr, false, nullptr, nullptr, false, st);
    k::fp8_gemv(d_sh_h_, mtp.sh_w2.weight_fp8, mtp.sh_w2.row_scale, d_sh_out_,
                B, DIM, MOE_HIDDEN_DIM, 0, sl2, nullptr, false, nullptr, nullptr, false, st);
    ZL_CUDA_CHECK(cudaStreamWaitEvent(st, ej, 0));
    k::residual_add_bf16(d_x_, d_sh_out_, d_routed_, d_ho_, (int64_t)B * DIM, st);
    k::rms_norm_bf16(d_ho_, static_cast<const __nv_bfloat16*>(mtp.norm_out), d_ho_norm_, B, DIM, NORM_EPS, st);

    k::mtp_lm_topk_nvfp4(
        d_ho_norm_, sl.nv_pay, sl.nv_sc, sl.nv_gs,
        B, VOCAB_SIZE, vocab_limit, d_top4_ids_, d_top4_probs_, true, st);
}

const int64_t* MTPDrafter::draft_chain_graph(
    int slot, int64_t last_tok, const __nv_bfloat16* d_last_h, int depth, int vocab_limit
) {
    ZL_CHECK(depth >= 1 && depth <= 7, "draft_chain_graph invalid depth");
    int vlim = (vocab_limit > 0) ? vocab_limit : default_vocab_limit_;
    cudaStream_t st = eng_.main_stream();

    k::fill_i32(d_slot_, slot, 1, st);
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, d_kv_len_ + slot, 4, cudaMemcpyDeviceToDevice, st));
    *h_tok1_.as<int64_t>() = last_tok;
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, h_tok1_.data(), sizeof(int64_t), cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, d_last_h, (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));

    std::pair<int, int> key{depth, vlim};
    auto it = chain_graphs_.find(key);
    if (it == chain_graphs_.end()) {
        int32_t s_slot = 0, s_kvlen = 0;
        int64_t s_tok = 0;
        std::vector<uint16_t> s_hin(DIM);
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_slot, d_slot_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_kvlen, d_kv_len_buf_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_tok, d_toks_, 8, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_hin.data(), d_h_in_, (std::size_t)DIM * 2, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        k::fill_i32(d_slot_, scratch_slot_, 1, st);
        ZL_CUDA_CHECK(cudaMemsetAsync(d_kv_len_buf_, 0, 4, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_toks_, 0, 8, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_h_in_, 0, (std::size_t)DIM * 2, st));

        auto body = [&]() {
            for (int d = 0; d < depth; ++d) {
                forward_b(1, vlim, d_chain_widx_[d], d_chain_anc_[d]);
                k::mtp_chain_advance(
                    d_toks_, d_top4_ids_, d_top4_probs_,
                    d_ho_norm_, d_h_in_,
                    d_chain_toks_out_, d_chain_p1_out_, d, 8, 8, (d + 1 < depth), st);
            }
        };
        for (int w = 0; w < 2; ++w) body();
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ZL_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        body();
        ZL_CUDA_CHECK(cudaStreamEndCapture(st, &g));
        ZL_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_, &s_slot, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, &s_kvlen, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, &s_tok, 8, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, s_hin.data(), (std::size_t)DIM * 2, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
        it = chain_graphs_.emplace(key, std::make_pair(g, ge)).first;
    }
    ZL_CUDA_CHECK(cudaGraphLaunch(it->second.second, st));
    return d_chain_toks_out_;
}

const int64_t* MTPDrafter::draft_chain_step1(
    int slot, int64_t last_tok, const __nv_bfloat16* d_last_h, int vocab_limit, float& p1_out
) {
    int vlim = (vocab_limit > 0) ? vocab_limit : default_vocab_limit_;
    cudaStream_t st = eng_.main_stream();

    k::fill_i32(d_slot_, slot, 1, st);
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, d_kv_len_ + slot, 4, cudaMemcpyDeviceToDevice, st));
    *h_tok1_.as<int64_t>() = last_tok;
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, h_tok1_.data(), sizeof(int64_t), cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, d_last_h, (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));

    auto it = step1_graphs_.find(vlim);
    if (it == step1_graphs_.end()) {
        int32_t s_slot = 0, s_kvlen = 0;
        int64_t s_tok = 0;
        std::vector<uint16_t> s_hin(DIM);
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_slot, d_slot_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_kvlen, d_kv_len_buf_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_tok, d_toks_, 8, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_hin.data(), d_h_in_, (std::size_t)DIM * 2, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        k::fill_i32(d_slot_, scratch_slot_, 1, st);
        ZL_CUDA_CHECK(cudaMemsetAsync(d_kv_len_buf_, 0, 4, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_toks_, 0, 8, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_h_in_, 0, (std::size_t)DIM * 2, st));

        auto body = [&]() {
            forward_b(1, vlim, d_chain_widx_[0], d_chain_anc_[0]);
            k::mtp_chain_advance(
                d_toks_, d_top4_ids_, d_top4_probs_,
                d_ho_norm_, d_h_in_,
                d_chain_toks_out_, d_chain_p1_out_, 0, 8, 8, true, st);
        };
        for (int w = 0; w < 2; ++w) body();
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ZL_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        body();
        ZL_CUDA_CHECK(cudaStreamEndCapture(st, &g));
        ZL_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_, &s_slot, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, &s_kvlen, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, &s_tok, 8, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, s_hin.data(), (std::size_t)DIM * 2, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
        it = step1_graphs_.emplace(vlim, std::make_pair(g, ge)).first;
    }
    ZL_CUDA_CHECK(cudaGraphLaunch(it->second.second, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(h_p1_.data(), d_chain_p1_out_, sizeof(float), cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));
    p1_out = *h_p1_.as<float>();
    return d_chain_toks_out_;
}

const int64_t* MTPDrafter::draft_chain_continue(
    int from_d, int to_d, int vocab_limit
) {
    ZL_CHECK(from_d >= 1 && from_d < to_d && to_d <= 7, "draft_chain_continue invalid depth range");
    int vlim = (vocab_limit > 0) ? vocab_limit : default_vocab_limit_;
    cudaStream_t st = eng_.main_stream();

    std::tuple<int, int, int> key{from_d, to_d, vlim};
    auto it = chain_cont_graphs_.find(key);
    if (it == chain_cont_graphs_.end()) {
        // Trap #56: preserve ALL live state left by draft_chain_step1 across scratch warmup & capture!
        constexpr std::size_t kDraftKVBytes = (std::size_t)MAX_DRAFT_NODES * DSA_HEAD_DIM * 2;
        int32_t s_slot = 0, s_kvlen = 0;
        int64_t s_tok = 0;
        std::vector<uint16_t> s_hin(DIM);
        std::vector<int64_t> s_out_toks(8);
        std::vector<float> s_out_p1(8);
        std::vector<uint8_t> s_dk(kDraftKVBytes);
        std::vector<uint8_t> s_dv(kDraftKVBytes);

        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_slot, d_slot_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_kvlen, d_kv_len_buf_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_tok, d_toks_, 8, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_hin.data(), d_h_in_, (std::size_t)DIM * 2, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_out_toks.data(), d_chain_toks_out_, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_out_p1.data(), d_chain_p1_out_, 8 * sizeof(float), cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_dk.data(), d_draft_k_, kDraftKVBytes, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_dv.data(), d_draft_v_, kDraftKVBytes, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        k::fill_i32(d_slot_, scratch_slot_, 1, st);
        ZL_CUDA_CHECK(cudaMemsetAsync(d_kv_len_buf_, 0, 4, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_toks_, 0, 8, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_h_in_, 0, (std::size_t)DIM * 2, st));

        auto body = [&]() {
            for (int d = from_d; d < to_d; ++d) {
                forward_b(1, vlim, d_chain_widx_[d], d_chain_anc_[d]);
                k::mtp_chain_advance(
                    d_toks_, d_top4_ids_, d_top4_probs_,
                    d_ho_norm_, d_h_in_,
                    d_chain_toks_out_, d_chain_p1_out_, d, 8, 8, (d + 1 < to_d), st);
            }
        };
        for (int w = 0; w < 2; ++w) body();
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ZL_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        body();
        ZL_CUDA_CHECK(cudaStreamEndCapture(st, &g));
        ZL_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_, &s_slot, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, &s_kvlen, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, &s_tok, 8, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, s_hin.data(), (std::size_t)DIM * 2, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_chain_toks_out_, s_out_toks.data(), 8 * sizeof(int64_t), cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_chain_p1_out_, s_out_p1.data(), 8 * sizeof(float), cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_draft_k_, s_dk.data(), kDraftKVBytes, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_draft_v_, s_dv.data(), kDraftKVBytes, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
        it = chain_cont_graphs_.emplace(key, std::make_pair(g, ge)).first;
    }
    ZL_CUDA_CHECK(cudaGraphLaunch(it->second.second, st));
    return d_chain_toks_out_;
}

const int64_t* MTPDrafter::draft_tree_k8_graph(
    int slot, int64_t last_tok, const __nv_bfloat16* d_last_h, int vocab_limit
) {
    int vlim = (vocab_limit > 0) ? vocab_limit : default_vocab_limit_;
    cudaStream_t st = eng_.main_stream();

    k::fill_i32(d_slot_, slot, 1, st);
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, d_kv_len_ + slot, 4, cudaMemcpyDeviceToDevice, st));
    *h_tok1_.as<int64_t>() = last_tok;
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, h_tok1_.data(), sizeof(int64_t), cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, d_last_h, (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));

    auto it = tree8_graphs_.find(vlim);
    if (it == tree8_graphs_.end()) {
        int32_t s_slot = 0, s_kvlen = 0;
        std::vector<int64_t> s_toks(2);
        std::vector<uint16_t> s_hin(2 * DIM);
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_slot, d_slot_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(&s_kvlen, d_kv_len_buf_, 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_toks.data(), d_toks_, 16, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_hin.data(), d_h_in_, (std::size_t)2 * DIM * 2, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        k::fill_i32(d_slot_, scratch_slot_, 1, st);
        ZL_CUDA_CHECK(cudaMemsetAsync(d_kv_len_buf_, 0, 4, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_toks_, 0, 16, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_h_in_, 0, (std::size_t)2 * DIM * 2, st));

        auto body = [&]() {
            forward_b(1, vlim, d_tree8_widx_[0], d_tree8_anc_[0]);
            k::mtp_tree8_scatter(d_toks_, d_top4_ids_, d_top4_probs_, d_ho_norm_, d_h_in_, d_tree8_toks_out_, d_tree8_p1_out_, 0, st);
            forward_b(2, vlim, d_tree8_widx_[1], d_tree8_anc_[1]);
            k::mtp_tree8_scatter(d_toks_, d_top4_ids_, d_top4_probs_, d_ho_norm_, d_h_in_, d_tree8_toks_out_, d_tree8_p1_out_, 1, st);
            forward_b(1, vlim, d_tree8_widx_[2], d_tree8_anc_[2]);
            k::mtp_tree8_scatter(d_toks_, d_top4_ids_, d_top4_probs_, d_ho_norm_, d_h_in_, d_tree8_toks_out_, d_tree8_p1_out_, 2, st);
            forward_b(1, vlim, d_tree8_widx_[3], d_tree8_anc_[3]);
            k::mtp_tree8_scatter(d_toks_, d_top4_ids_, d_top4_probs_, d_ho_norm_, d_h_in_, d_tree8_toks_out_, d_tree8_p1_out_, 3, st);
        };
        for (int w = 0; w < 2; ++w) body();
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ZL_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        body();
        ZL_CUDA_CHECK(cudaStreamEndCapture(st, &g));
        ZL_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_, &s_slot, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, &s_kvlen, 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, s_toks.data(), 16, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, s_hin.data(), (std::size_t)2 * DIM * 2, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
        it = tree8_graphs_.emplace(vlim, std::make_pair(g, ge)).first;
    }
    ZL_CUDA_CHECK(cudaGraphLaunch(it->second.second, st));
    return d_tree8_toks_out_;
}

MTPDrafter::StochDraft MTPDrafter::draft_chain_stoch(
    int slot, int64_t last_tok, const __nv_bfloat16* d_last_h,
    int depth, int vocab_limit, float temp, float min_p, std::mt19937_64& rng,
    float skip_thresh
) {
    cudaStream_t st = eng_.main_stream();
    if (!d_full_logits_) {
        ZL_CUDA_CHECK(cudaMalloc(&d_full_logits_, (std::size_t)VOCAB_SIZE * sizeof(float)));
    }
    int vlim = (vocab_limit > 0) ? vocab_limit : default_vocab_limit_;
    const auto& sl = eng_.weights().shortlist;

    StochDraft out;
    out.cands.push_back(last_tok);
    out.parents.push_back(-1);
    int64_t cur_tok = last_tok;
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, d_last_h, (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));
    std::vector<float> h_logits(VOCAB_SIZE);

    for (int d = 0; d < depth; ++d) {
        k::fill_i32(d_slot_, slot, 1, st);
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_kv_len_buf_, d_kv_len_ + slot, 4, cudaMemcpyDeviceToDevice, st));
        *h_tok1_.as<int64_t>() = cur_tok;
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, h_tok1_.data(), 8, cudaMemcpyHostToDevice, st));
        forward_b(1, vlim, d_chain_widx_[d], d_chain_anc_[d]);
        k::mtp_lm_full_nvfp4(d_ho_norm_, sl.nv_pay, sl.nv_sc, sl.nv_gs, d_full_logits_, 1, VOCAB_SIZE, true, st);
        ZL_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_full_logits_, (std::size_t)VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
        auto q = min_p_probs_host(h_logits.data(), VOCAB_SIZE, temp, min_p);
        int64_t nxt = sample_categorical_unnorm(q, rng);
        if (d == 0) {
            out.p1 = q[nxt];
            if (skip_thresh > 0.0f && out.p1 < skip_thresh) return out;
        }
        out.cands.push_back(nxt);
        out.parents.push_back(d);
        out.draft_probs.push_back(std::move(q));
        cur_tok = nxt;
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, d_ho_norm_, (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));
    }
    return out;
}

// ---------------------------------------------------------------------------
// SpecVerifyEngine
// ---------------------------------------------------------------------------
SpecVerifyEngine::SpecVerifyEngine(Engine& engine, int max_k, int max_tree_k, bool use_lm_shortlist)
    : eng_(engine),
      max_k_(max_k),
      max_tree_k_(max_tree_k),
      use_lm_shortlist_(use_lm_shortlist && engine.model().has_shortlist()) {
    ZL_CHECK(max_k_ <= MAX_VERIFY_K && max_tree_k_ <= max_k_, "SpecVerifyEngine invalid K limits");

    auto add = [](std::size_t& off, std::size_t b) { off += align_up_256(b); };
    std::size_t tot = 0;
    const int K = max_k_;
    const int mps = eng_.max_pages_seq();
    const int pc = eng_.config().p_coarse;

    add(tot, (std::size_t)NUM_GDP_LAYERS * K * GDP_CONV_DIM * 2); // trace_qkv
    add(tot, (std::size_t)NUM_GDP_LAYERS * K * GDP_DB_DIM * 2);   // trace_db
    add(tot, (std::size_t)max_tree_k_ * GDP_CONV_DIM * 3 * 2);    // tree_conv
    add(tot, (std::size_t)max_tree_k_ * GDP_V_HEADS * GDP_V_DIM * GDP_QK_DIM * sizeof(float)); // tree_ssm

    add(tot, (std::size_t)NUM_DSA_LAYERS * K * DSA_HEAD_DIM * 2); // cand_k
    add(tot, (std::size_t)NUM_DSA_LAYERS * K * DSA_HEAD_DIM * 2); // cand_v
    add(tot, (std::size_t)NUM_DSA_LAYERS * K * DSA_IDX_DIM * 2);  // cand_ki
    add(tot, (std::size_t)K * DSA_HEAD_DIM);
    add(tot, (std::size_t)K * 2 * sizeof(float));
    add(tot, (std::size_t)K * DSA_HEAD_DIM);
    add(tot, (std::size_t)K * 2 * sizeof(float));

    add(tot, (std::size_t)K * sizeof(int64_t));
    add(tot, (std::size_t)K * sizeof(int32_t));
    add(tot, (std::size_t)K * sizeof(int32_t));
    add(tot, 256); add(tot, 256); add(tot, 256);
    add(tot, (std::size_t)K * sizeof(int32_t));
    add(tot, (std::size_t)mps * sizeof(int32_t));
    add(tot, (std::size_t)K * mps * sizeof(int32_t));

    add(tot, (std::size_t)K * WIDE_NUM_STREAMS * DIM * 2);
    add(tot, (std::size_t)K * DIM * 2);
    add(tot, (std::size_t)K * DIM * 2);
    add(tot, (std::size_t)K * MOE_LATENT_DIM * 2);
    add(tot, (std::size_t)K * MOE_LATENT_DIM * 2);
    add(tot, (std::size_t)K * MOE_LATENT_DIM * 2);
    add(tot, (std::size_t)K * DIM * 2);
    add(tot, (std::size_t)K * MOE_TOP_K * sizeof(int32_t));
    add(tot, (std::size_t)K * MOE_TOP_K * sizeof(float));

    add(tot, (std::size_t)K * GDP_Q_DIM * 2);
    add(tot, (std::size_t)K * GDP_K_DIM * 2);
    add(tot, (std::size_t)K * GDP_V_DIM_TOT * 2);
    add(tot, (std::size_t)K * GDP_O_DIM * 2);
    add(tot, (std::size_t)K * GDP_V_HEADS * 2);
    add(tot, (std::size_t)K * GDP_V_HEADS * GDP_HOUSEHOLDER * 2);
    add(tot, (std::size_t)K * GDP_O_DIM * 2);

    add(tot, (std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)K * DIM * 2);
    add(tot, (std::size_t)K * DSA_IDX_HEADS * DSA_IDX_DIM * 2);
    add(tot, (std::size_t)K * DSA_IDX_HEADS * sizeof(float));
    add(tot, (std::size_t)K * DSA_IDX_HEADS * DSA_IDX_DIM);
    add(tot, (std::size_t)K * DSA_IDX_HEADS * sizeof(float));
    add(tot, (std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * 2);
    add(tot, (std::size_t)K * DSA_IDX_HEADS * DSA_IDX_DIM * 2);
    add(tot, (std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float));
    add(tot, (std::size_t)K * DSA_Q_HEADS * sizeof(float));
    add(tot, (std::size_t)K * DSA_Q_HEADS * sizeof(float));
    add(tot, (std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float));
    add(tot, (std::size_t)K * DSA_Q_HEADS * sizeof(float));
    add(tot, (std::size_t)K * DSA_Q_HEADS * sizeof(float));
    add(tot, (std::size_t)K * DSA_TOPK * sizeof(int32_t));
    add(tot, (std::size_t)K * sizeof(int32_t));
    add(tot, (std::size_t)K * pc * sizeof(int32_t));
    for (int cap : PAGE_CAP_BUCKETS) {
        if (cap * PAGE_TOKENS <= DSA_TOPK) add(tot, (std::size_t)K * cap * PAGE_TOKENS * sizeof(int32_t));
    }

    add(tot, (std::size_t)K * MOE_HIDDEN_DIM * 2);
    add(tot, (std::size_t)K * DENSE_FFN_DIM * 2);
    add(tot, (std::size_t)K * VOCAB_SIZE * 2);
    if (use_lm_shortlist_) {
        int sl_k = std::min(K, 32);
        add(tot, (std::size_t)sl_k * VOCAB_SIZE * sizeof(float));
        add(tot, (std::size_t)sl_k * sizeof(float));
        add(tot, (std::size_t)sl_k * sizeof(float));
    }
    add(tot, (std::size_t)K * DIM * 2);
    for (int kc : SUPPORTED_VERIFY_K) {
        if (kc <= K) { add(tot, 256); add(tot, 256); }
    }
    add(tot, 256); add(tot, 256); // tree8 par/anc

    slab_ = CudaSlab(tot);
    cudaStream_t st = eng_.main_stream();
    ZL_CUDA_CHECK(cudaMemsetAsync(slab_.data(), 0, slab_.size_bytes(), st));

    d_trace_qkv_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)NUM_GDP_LAYERS * K * GDP_CONV_DIM * 2));
    d_trace_db_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)NUM_GDP_LAYERS * K * GDP_DB_DIM * 2));
    d_tree_conv_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)max_tree_k_ * GDP_CONV_DIM * 3 * 2));
    d_tree_ssm_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)max_tree_k_ * GDP_V_HEADS * GDP_V_DIM * GDP_QK_DIM * sizeof(float)));

    d_cand_k_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * K * DSA_HEAD_DIM * 2));
    d_cand_v_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * K * DSA_HEAD_DIM * 2));
    d_cand_ki_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * K * DSA_IDX_DIM * 2));
    d_ck_f8_ = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)K * DSA_HEAD_DIM));
    d_ck_s_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * 2 * sizeof(float)));
    d_cv_f8_ = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)K * DSA_HEAD_DIM));
    d_cv_s_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * 2 * sizeof(float)));

    d_toks_ = static_cast<int64_t*>(slab_.alloc_aligned((std::size_t)K * sizeof(int64_t)));
    d_parent_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * sizeof(int32_t)));
    d_anc_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * sizeof(int32_t)));
    d_slot_ = static_cast<int32_t*>(slab_.alloc_aligned(256));
    d_base_seq_len_ = static_cast<int32_t*>(slab_.alloc_aligned(256));
    d_store_mask_ = static_cast<int32_t*>(slab_.alloc_aligned(256));
    d_accept_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * sizeof(int32_t)));
    d_commit_pt_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)mps * sizeof(int32_t)));
    d_commit_pt_k_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * mps * sizeof(int32_t)));

    d_streams_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * WIDE_NUM_STREAMS * DIM * 2));
    d_x_norm_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DIM * 2));
    d_sc_norm_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DIM * 2));
    d_x_lat_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * MOE_LATENT_DIM * 2));
    d_x_lat_rht_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * MOE_LATENT_DIM * 2));
    d_r_normed_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * MOE_LATENT_DIM * 2));
    d_routed_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DIM * 2));
    d_ids_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * MOE_TOP_K * sizeof(int32_t)));
    d_wts_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * MOE_TOP_K * sizeof(float)));

    d_gdp_q_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * GDP_Q_DIM * 2));
    d_gdp_k_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * GDP_K_DIM * 2));
    d_gdp_v_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * GDP_V_DIM_TOT * 2));
    d_gdp_g_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * GDP_O_DIM * 2));
    d_gdp_d_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * GDP_V_HEADS * 2));
    d_gdp_b_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * GDP_V_HEADS * GDP_HOUSEHOLDER * 2));
    d_gdp_o_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * GDP_O_DIM * 2));

    d_dsa_q_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_dsa_ao_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_dsa_qn_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DIM * 2));
    d_dsa_qi_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DSA_IDX_HEADS * DSA_IDX_DIM * 2));
    d_dsa_wi_raw_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_IDX_HEADS * sizeof(float)));
    d_dsa_qif8_ = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)K * DSA_IDX_HEADS * DSA_IDX_DIM));
    d_dsa_wi_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_IDX_HEADS * sizeof(float)));
    d_dsa_q_rot_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_dsa_qi_rot_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DSA_IDX_HEADS * DSA_IDX_DIM * 2));
    d_dsa_o_fp8c_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float)));
    d_dsa_m_fp8c_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * sizeof(float)));
    d_dsa_l_fp8c_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * sizeof(float)));
    d_dsa_o_rot_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float)));
    d_dsa_m_rot_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * sizeof(float)));
    d_dsa_l_rot_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)K * DSA_Q_HEADS * sizeof(float)));
    d_dsa_topk_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * DSA_TOPK * sizeof(int32_t)));
    d_dsa_seq_len_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * sizeof(int32_t)));
    d_all_pages_pcoarse_ = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * pc * sizeof(int32_t)));
    {
        std::vector<int32_t> hp((std::size_t)K * pc);
        for (int b = 0; b < K; ++b)
            for (int p = 0; p < pc; ++p) hp[(std::size_t)b * pc + p] = p;
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_all_pages_pcoarse_, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    for (int cap : PAGE_CAP_BUCKETS) {
        int cl = cap * PAGE_TOKENS;
        if (cl <= DSA_TOPK) {
            int32_t* ptr = static_cast<int32_t*>(slab_.alloc_aligned((std::size_t)K * cl * sizeof(int32_t)));
            std::vector<int32_t> hr((std::size_t)K * cl);
            for (int b = 0; b < K; ++b)
                for (int i = 0; i < cl; ++i) hr[(std::size_t)b * cl + i] = i;
            ZL_CUDA_CHECK(cudaMemcpyAsync(ptr, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice, st));
            ZL_CUDA_CHECK(cudaStreamSynchronize(st));
            d_idx_range_contig_[cl] = ptr;
        }
    }

    d_sh_h_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * MOE_HIDDEN_DIM * 2));
    d_dense_h_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DENSE_FFN_DIM * 2));
    d_logits_bf16_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * VOCAB_SIZE * 2));
    if (use_lm_shortlist_) {
        int sl_k = std::min(K, 32);
        d_logits_f32_sl_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)sl_k * VOCAB_SIZE * sizeof(float)));
        d_sl_temp_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)sl_k * sizeof(float)));
        d_sl_min_p_ = static_cast<float*>(slab_.alloc_aligned((std::size_t)sl_k * sizeof(float)));
        h_sl_temp_ = PinnedBytes((std::size_t)sl_k * sizeof(float));
        h_sl_minp_ = PinnedBytes((std::size_t)sl_k * sizeof(float));
    }
    d_final_h_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned((std::size_t)K * DIM * 2));

    for (int kc : SUPPORTED_VERIFY_K) {
        if (kc <= K) {
            std::vector<int32_t> cp, ca; uint32_t sm = 0;
            build_chain_spec(kc, cp, ca, sm);
            int32_t* pp = static_cast<int32_t*>(slab_.alloc_aligned(256));
            int32_t* ap = static_cast<int32_t*>(slab_.alloc_aligned(256));
            ZL_CUDA_CHECK(cudaMemcpyAsync(pp, cp.data(), kc * 4, cudaMemcpyHostToDevice, st));
            ZL_CUDA_CHECK(cudaMemcpyAsync(ap, ca.data(), kc * 4, cudaMemcpyHostToDevice, st));
            ZL_CUDA_CHECK(cudaStreamSynchronize(st));
            d_chain_par_[kc] = pp;
            d_chain_anc_[kc] = ap;
        }
    }
    {
        std::vector<int32_t> t8p(TREE8_PARENT.begin(), TREE8_PARENT.end());
        std::vector<int32_t> t8a; uint32_t sm = 0;
        build_tree_masks(t8p, t8a, sm);
        tree8_store_mask_ = sm;
        d_tree8_par_ = static_cast<int32_t*>(slab_.alloc_aligned(256));
        d_tree8_anc_ = static_cast<int32_t*>(slab_.alloc_aligned(256));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_tree8_par_, t8p.data(), t8p.size() * 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_tree8_anc_, t8a.data(), t8a.size() * 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    k::fill_i32(d_commit_pt_k_, eng_.scratch_dsa_page(), K * mps, st);
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));

    h_pt_1d_ = PinnedBytes((std::size_t)mps * sizeof(int32_t));
    h_toks_ = PinnedBytes((std::size_t)K * sizeof(int64_t));
    h_par_ = PinnedBytes((std::size_t)K * sizeof(int32_t));
    h_anc_ = PinnedBytes((std::size_t)K * sizeof(int32_t));
    h_accept_ = PinnedBytes((std::size_t)K * sizeof(int32_t));
}

SpecVerifyEngine::~SpecVerifyEngine() {
    clear_graphs();
    if (d_fp8_scores_) cudaFree(d_fp8_scores_);
    if (d_zl2_coarse_) cudaFree(d_zl2_coarse_);
    if (d_zl2_cp_) cudaFree(d_zl2_cp_);
    if (d_zl2_fine_) cudaFree(d_zl2_fine_);
}

void SpecVerifyEngine::clear_graphs() {
    cudaStreamSynchronize(eng_.main_stream());
    for (auto& kv : graphs_) {
        cudaGraphExecDestroy(kv.second.second);
        cudaGraphDestroy(kv.second.first);
    }
    graphs_.clear();
}

void SpecVerifyEngine::evict_sparse_graphs() {
    cudaStreamSynchronize(eng_.main_stream());
    for (auto it = graphs_.begin(); it != graphs_.end(); ) {
        if (std::get<1>(it->first) * PAGE_TOKENS > DSA_TOPK) {
            cudaGraphExecDestroy(it->second.second);
            cudaGraphDestroy(it->second.first);
            it = graphs_.erase(it);
        } else {
            ++it;
        }
    }
}

void SpecVerifyEngine::ensure_idx_scratch(int page_cap) {
    if (eng_.dsa_pool().is_zl2()) {
        std::size_t need = (std::size_t)max_k_ * page_cap;
        if (zl2_coarse_cap_ < need) {
            if (d_zl2_coarse_) { evict_sparse_graphs(); cudaFree(d_zl2_coarse_); }
            ZL_CUDA_CHECK(cudaMalloc(&d_zl2_coarse_, need * sizeof(float)));
            zl2_coarse_cap_ = need;
        }
        if (!d_zl2_cp_) {
            int pc = eng_.config().p_coarse;
            ZL_CUDA_CHECK(cudaMalloc(&d_zl2_cp_, (std::size_t)max_k_ * pc * sizeof(int32_t)));
            ZL_CUDA_CHECK(cudaMalloc(&d_zl2_fine_, (std::size_t)max_k_ * pc * PAGE_TOKENS * sizeof(float)));
        }
    } else {
        std::size_t need = (std::size_t)max_k_ * page_cap * PAGE_TOKENS;
        if (fp8_scores_cap_ < need) {
            if (d_fp8_scores_) { evict_sparse_graphs(); cudaFree(d_fp8_scores_); }
            ZL_CUDA_CHECK(cudaMalloc(&d_fp8_scores_, need * sizeof(float)));
            fp8_scores_cap_ = need;
        }
    }
}

void SpecVerifyEngine::upload_pt(const SessionState& session) {
    auto sig = std::make_tuple(session.session_uid, session.page_table_version, session.page_ids.size());
    if (has_last_pt_sig_ && sig == last_pt_sig_) return;
    cudaStream_t st = eng_.main_stream();
    int mps = eng_.max_pages_seq();
    int n_p = static_cast<int>(session.page_ids.size());
    if (n_p > 0) std::memcpy(h_pt_1d_.as<int32_t>(), session.page_ids.data(), n_p * sizeof(int32_t));
    if (n_p < mps) std::fill_n(h_pt_1d_.as<int32_t>() + n_p, mps - n_p, eng_.scratch_dsa_page());
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_commit_pt_, h_pt_1d_.data(), (std::size_t)mps * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    k::broadcast_row_i32(d_commit_pt_, d_commit_pt_k_, max_k_, mps, st);
    last_pt_sig_ = sig;
    has_last_pt_sig_ = true;
}

void SpecVerifyEngine::forward_k(int K, int page_cap, bool is_chain, bool sl_active) {
    cudaStream_t st = eng_.main_stream();
    cudaStream_t s_moe = eng_.moe_stream();
    cudaEvent_t ef = eng_.ev_fork();
    cudaEvent_t ej = eng_.ev_join();
    const auto& mw = eng_.weights();
    const bool sl2 = eng_.config().use_stream_l2;
    const int cap_len = page_cap * PAGE_TOKENS;
    const int mps = eng_.max_pages_seq();
    const int pc = eng_.config().p_coarse;
    const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);
    const auto& cmoe = eng_.compact_moe();
    const bool is_zl2 = eng_.dsa_pool().is_zl2();

    // Slice into sub-batches <= 32 for dense_gemv / router_down kernels (K <= 64 -> 1 or 2 slices)
    std::vector<std::pair<int, int>> slices;
    if (K <= 32) slices.emplace_back(0, K);
    else { slices.emplace_back(0, 32); slices.emplace_back(32, K); }

    k::embed_fp8_lookup(d_toks_, mw.embed_fp8, static_cast<const __half*>(mw.embed_row_scale),
                        d_streams_, K, true, st);

    for (int bi = 0; bi < NUM_BLOCKS; ++bi) {
        const BlockWeights& bw = mw.blocks[bi];
        const BlockSpec& sp = bw.spec;
        if (sp.is_moe()) {
            const bool need_rht = (bw.expert_mode != ExpertMode::MXFP4_FULL);
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::wide_read_norm(d_streams_ + (std::size_t)s0 * 3 * DIM, bw.shortcut_read_logit,
                                  static_cast<const __nv_bfloat16*>(bw.shortcut_norm), d_sc_norm_ + (std::size_t)s0 * DIM, ns, DIM, st);
                k::wide_read_norm(d_streams_ + (std::size_t)s0 * 3 * DIM, bw.attn_read_logit,
                                  static_cast<const __nv_bfloat16*>(bw.attn_norm), d_x_norm_ + (std::size_t)s0 * DIM, ns, DIM, st);
            }
            ZL_CUDA_CHECK(cudaEventRecord(ef, st));
            ZL_CUDA_CHECK(cudaStreamWaitEvent(s_moe, ef, 0));
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::router_down_fwht(
                    d_streams_ + (std::size_t)s0 * 3 * DIM, bw.shortcut_read_logit,
                    static_cast<const __nv_bfloat16*>(bw.shortcut_norm),
                    static_cast<const __nv_bfloat16*>(bw.gate), bw.router_biases,
                    bw.r_down.weight_fp8, bw.r_down.row_scale, rht_t,
                    d_sc_norm_ + (std::size_t)s0 * DIM,
                    d_ids_ + (std::size_t)s0 * MOE_TOP_K,
                    d_wts_ + (std::size_t)s0 * MOE_TOP_K,
                    d_x_lat_ + (std::size_t)s0 * MOE_LATENT_DIM,
                    d_x_lat_rht_ + (std::size_t)s0 * MOE_LATENT_DIM,
                    ns, need_rht, sl2, true, s_moe);
            }
            k::moe_compact_unified(
                d_x_lat_, d_x_lat_rht_, d_ids_, d_wts_,
                cmoe.uniq_e, cmoe.pair_start, cmoe.pair_count,
                cmoe.pair_tok, cmoe.pair_wt, cmoe.tok_pairs, cmoe.n_uniq,
                bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
                mw.gvq256_i8, mw.gvq256_sc,
                bw.mx_w1.weight, bw.mx_w1.scales,
                bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
                bw.mx_w2.weight, bw.mx_w2.scales,
                bw.is_vip, bw.local_id, rht_t,
                static_cast<const __nv_bfloat16*>(bw.routed_expert_norm),
                cmoe.h_pair, d_r_normed_, K, static_cast<int>(bw.expert_mode), std::min(K * MOE_TOP_K, 512), s_moe);
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::fp8_gemv(d_r_normed_ + (std::size_t)s0 * MOE_LATENT_DIM, bw.r_up.weight_fp8, bw.r_up.row_scale,
                            d_routed_ + (std::size_t)s0 * DIM, ns, DIM, MOE_LATENT_DIM, 0, sl2, nullptr, false, nullptr, nullptr, true, s_moe);
            }
            ZL_CUDA_CHECK(cudaEventRecord(ej, s_moe));
        } else {
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::wide_read_norm(d_streams_ + (std::size_t)s0 * 3 * DIM, bw.attn_read_logit,
                                  static_cast<const __nv_bfloat16*>(bw.attn_norm), d_x_norm_ + (std::size_t)s0 * DIM, ns, DIM, st);
            }
        }

        if (sp.is_gdp()) {
            int li_g = sp.mixer_li;
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::gdp_qkvg_db_fused(
                    d_x_norm_ + (std::size_t)s0 * DIM,
                    bw.gdp_wq.payload, bw.gdp_wq.scales, bw.gdp_wq.global_scales,
                    bw.gdp_wk.payload, bw.gdp_wk.scales, bw.gdp_wk.global_scales,
                    bw.gdp_wv.payload, bw.gdp_wv.scales, bw.gdp_wv.global_scales,
                    bw.gdp_wo_gate.payload, bw.gdp_wo_gate.scales, bw.gdp_wo_gate.global_scales,
                    static_cast<const __nv_bfloat16*>(bw.gdp_w_decay),
                    static_cast<const __nv_bfloat16*>(bw.gdp_w_beta),
                    d_gdp_q_ + (std::size_t)s0 * GDP_Q_DIM,
                    d_gdp_k_ + (std::size_t)s0 * GDP_K_DIM,
                    d_gdp_v_ + (std::size_t)s0 * GDP_V_DIM_TOT,
                    d_gdp_g_ + (std::size_t)s0 * GDP_O_DIM,
                    d_gdp_d_ + (std::size_t)s0 * GDP_V_HEADS,
                    d_gdp_b_ + (std::size_t)s0 * GDP_V_HEADS * GDP_HOUSEHOLDER, ns, st);
            }
            k::gdp_tree_step(
                d_gdp_q_, d_gdp_k_, d_gdp_v_, d_gdp_d_, d_gdp_b_, d_gdp_g_,
                eng_.gdp_pool().conv_ptr(), eng_.gdp_pool().ssm_ptr(), d_slot_,
                static_cast<const __nv_bfloat16*>(bw.gdp_conv_w),
                bw.gdp_a_log, bw.gdp_dt_bias,
                static_cast<const __nv_bfloat16*>(bw.gdp_o_norm),
                d_parent_, d_store_mask_,
                is_chain ? nullptr : d_tree_conv_,
                is_chain ? nullptr : d_tree_ssm_,
                d_trace_qkv_, d_trace_db_,
                d_gdp_o_, K, max_k_, li_g, NUM_GDP_LAYERS, is_chain, st);
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::nvfp4_gemv(
                    d_gdp_o_ + (std::size_t)s0 * GDP_O_DIM,
                    bw.gdp_wo.payload, bw.gdp_wo.scales, bw.gdp_wo.global_scales,
                    d_streams_ + (std::size_t)s0 * 3 * DIM, ns, bw.gdp_wo.out_features, bw.gdp_wo.in_features,
                    sl2, true, bw.attn_write_logit, bw.attn_ret_logit, 0, nullptr, bw.gdp_wo.ch_scale, st);
            }
        } else {
            int li_d = sp.mixer_li;
            __nv_bfloat16* kc = d_cand_k_ + (std::size_t)li_d * max_k_ * DSA_HEAD_DIM;
            __nv_bfloat16* vc = d_cand_v_ + (std::size_t)li_d * max_k_ * DSA_HEAD_DIM;
            __nv_bfloat16* ki = d_cand_ki_ + (std::size_t)li_d * max_k_ * DSA_IDX_DIM;
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::dsa_qkv_fp8(
                    d_x_norm_ + (std::size_t)s0 * DIM,
                    bw.dsa_wq.weight_fp8, bw.dsa_wq.row_scale,
                    bw.dsa_wk.weight_fp8, bw.dsa_wk.row_scale,
                    bw.dsa_wv.weight_fp8, bw.dsa_wv.row_scale,
                    d_dsa_q_ + (std::size_t)s0 * DSA_Q_HEADS * DSA_HEAD_DIM,
                    kc + (std::size_t)s0 * DSA_HEAD_DIM,
                    vc + (std::size_t)s0 * DSA_HEAD_DIM, ns, st);
            }
            if (cap_len <= DSA_TOPK) {
                for (auto [s0, s1] : slices) {
                    k::dsa_idx_k_only(
                        d_x_norm_ + (std::size_t)s0 * DIM,
                        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wk),
                        static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_w),
                        static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_b),
                        DSA_IDX_NORM_EPS, ki + (std::size_t)s0 * DSA_IDX_DIM, s1 - s0, st);
                }
            } else {
                for (auto [s0, s1] : slices) {
                    k::dsa_idx_proj(
                        d_x_norm_ + (std::size_t)s0 * DIM,
                        static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_w),
                        static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_b),
                        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wq_b),
                        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wk),
                        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wproj),
                        static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_w),
                        static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_b),
                        bw.dsa_idx_scale, DSA_IDX_NORM_EPS,
                        d_dsa_qn_ + (std::size_t)s0 * DIM,
                        d_dsa_qi_ + (std::size_t)s0 * DSA_IDX_HEADS * DSA_IDX_DIM,
                        ki + (std::size_t)s0 * DSA_IDX_DIM,
                        d_dsa_wi_raw_ + (std::size_t)s0 * DSA_IDX_HEADS, s1 - s0, st);
                }
            }
            if (is_zl2) {
                if (cap_len > DSA_TOPK) {
                    for (auto [s0, s1] : slices) {
                        k::dsa_kv_idx_quant_append(
                            nullptr, nullptr,
                            d_dsa_qi_ + (std::size_t)s0 * DSA_IDX_HEADS * DSA_IDX_DIM,
                            ki + (std::size_t)s0 * DSA_IDX_DIM,
                            d_dsa_wi_raw_ + (std::size_t)s0 * DSA_IDX_HEADS,
                            d_dsa_qif8_ + (std::size_t)s0 * DSA_IDX_HEADS * DSA_IDX_DIM,
                            d_dsa_wi_ + (std::size_t)s0 * DSA_IDX_HEADS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, s1 - s0, mps, false, st);
                    }
                }
                for (auto [s0, s1] : slices) {
                    k::zl2_fwht_q(
                        d_dsa_q_ + (std::size_t)s0 * DSA_Q_HEADS * DSA_HEAD_DIM,
                        (cap_len <= DSA_TOPK) ? nullptr : (d_dsa_qif8_ + (std::size_t)s0 * DSA_IDX_HEADS * DSA_IDX_DIM),
                        rht_t,
                        d_dsa_q_rot_ + (std::size_t)s0 * DSA_Q_HEADS * DSA_HEAD_DIM,
                        (cap_len <= DSA_TOPK) ? nullptr : (d_dsa_qi_rot_ + (std::size_t)s0 * DSA_IDX_HEADS * DSA_IDX_DIM),
                        s1 - s0, st);
                }
                const int32_t* tk = nullptr;
                int k_sel = cap_len;
                if (cap_len <= DSA_TOPK) {
                    tk = d_idx_range_contig_.at(cap_len);
                } else {
                    const int32_t* cp_use = nullptr;
                    if (page_cap <= pc) {
                        cp_use = d_all_pages_pcoarse_;
                    } else {
                        k::zl2_box_coarse_batched(
                            d_dsa_qi_rot_, d_dsa_wi_,
                            eng_.dsa_pool().box_kmin(li_d), eng_.dsa_pool().box_kmax(li_d),
                            d_commit_pt_k_, d_dsa_seq_len_, d_zl2_coarse_,
                            K, mps, page_cap, false, st);
                        k::fast_topk(d_zl2_coarse_, d_zl2_cp_, K, page_cap, pc, nullptr, 0, st);
                        cp_use = d_zl2_cp_;
                    }
                    k::zl2_fine_score_batched(
                        d_dsa_qi_rot_, d_dsa_wi_,
                        eng_.dsa_pool().ik_code(li_d), eng_.dsa_pool().ik_sc(li_d),
                        mw.gvq256_i8, mw.gvq256_sc,
                        d_commit_pt_k_, cp_use, d_dsa_seq_len_, d_zl2_fine_,
                        K, mps, pc, false, st);
                    k::fast_topk(d_zl2_fine_, d_dsa_topk_, K, pc * PAGE_TOKENS, DSA_TOPK, cp_use, pc, st);
                    tk = d_dsa_topk_;
                    k_sel = DSA_TOPK;
                }
                k::dsa_tree_verify_zl2(
                    d_dsa_q_, d_dsa_q_rot_, kc, vc,
                    d_ck_f8_, d_ck_s_, d_cv_f8_, d_cv_s_,
                    eng_.dsa_pool().hot_kf8(), eng_.dsa_pool().hot_ks(),
                    eng_.dsa_pool().hot_vf8(), eng_.dsa_pool().hot_vs(), eng_.dsa_pool().hot_lp(),
                    eng_.dsa_pool().k_code(li_d), eng_.dsa_pool().k_sc(li_d),
                    eng_.dsa_pool().v_code(li_d), eng_.dsa_pool().v_sc(li_d),
                    mw.gvq256_i8, mw.gvq256_sc,
                    d_commit_pt_, tk, reinterpret_cast<const uint32_t*>(d_anc_), rht_t,
                    d_dsa_o_fp8c_, d_dsa_m_fp8c_, d_dsa_l_fp8c_,
                    d_dsa_o_rot_, d_dsa_m_rot_, d_dsa_l_rot_,
                    d_slot_, d_base_seq_len_, li_d, NUM_DSA_LAYERS, K, k_sel,
                    static_cast<float>(eng_.dsa_sm_scale_log2()), d_dsa_ao_, is_chain, st);
            } else {
                const int32_t* tk = nullptr;
                int k_sel = cap_len;
                if (cap_len <= DSA_TOPK) {
                    tk = d_idx_range_contig_.at(cap_len);
                } else {
                    for (auto [s0, s1] : slices) {
                        k::dsa_kv_idx_quant_append(
                            nullptr, nullptr,
                            d_dsa_qi_ + (std::size_t)s0 * DSA_IDX_HEADS * DSA_IDX_DIM,
                            ki + (std::size_t)s0 * DSA_IDX_DIM,
                            d_dsa_wi_raw_ + (std::size_t)s0 * DSA_IDX_HEADS,
                            d_dsa_qif8_ + (std::size_t)s0 * DSA_IDX_HEADS * DSA_IDX_DIM,
                            d_dsa_wi_ + (std::size_t)s0 * DSA_IDX_HEADS,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, s1 - s0, mps, false, st);
                    }
                    k::dsa_fp8_indexer_score_batched(
                        d_dsa_qif8_, d_dsa_wi_,
                        eng_.dsa_pool().idx_kf8(li_d), eng_.dsa_pool().idx_ks(li_d),
                        d_commit_pt_k_, d_dsa_seq_len_, d_fp8_scores_,
                        K, mps, cap_len, false, st);
                    k::fast_topk(d_fp8_scores_, d_dsa_topk_, K, cap_len, DSA_TOPK, nullptr, 0, st);
                    tk = d_dsa_topk_;
                    k_sel = DSA_TOPK;
                }
                k::dsa_tree_verify_fp8(
                    d_dsa_q_, kc, vc,
                    d_ck_f8_, d_ck_s_, d_cv_f8_, d_cv_s_,
                    eng_.dsa_pool().kf8(li_d), eng_.dsa_pool().ks(li_d),
                    eng_.dsa_pool().vf8(li_d), eng_.dsa_pool().vs(li_d),
                    d_commit_pt_, tk, reinterpret_cast<const uint32_t*>(d_anc_),
                    d_base_seq_len_, K, k_sel, static_cast<float>(eng_.dsa_sm_scale_log2()),
                    d_dsa_ao_, is_chain, st);
            }
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::fp8_gemv(
                    d_dsa_ao_ + (std::size_t)s0 * DSA_Q_HEADS * DSA_HEAD_DIM,
                    bw.dsa_wo.weight_fp8, bw.dsa_wo.row_scale,
                    d_streams_ + (std::size_t)s0 * 3 * DIM, ns, bw.dsa_wo.out_features, bw.dsa_wo.in_features,
                    0, sl2, nullptr, true, bw.attn_write_logit, bw.attn_ret_logit, false, st);
            }
        }

        if (sp.is_moe() || sp.is_dense()) {
            for (auto [s0, s1] : slices) {
                int ns = s1 - s0;
                k::wide_read_norm(d_streams_ + (std::size_t)s0 * 3 * DIM, bw.ffn_read_logit,
                                  static_cast<const __nv_bfloat16*>(bw.ffn_norm), d_x_norm_ + (std::size_t)s0 * DIM, ns, DIM, st);
            }
            if (sp.is_moe()) {
                for (auto [s0, s1] : slices) {
                    int ns = s1 - s0;
                    k::nvfp4_gemv(
                        d_x_norm_ + (std::size_t)s0 * DIM,
                        bw.shared_w1.payload, bw.shared_w1.scales, bw.shared_w1.global_scales,
                        d_sh_h_ + (std::size_t)s0 * MOE_HIDDEN_DIM, ns, bw.shared_w1.out_features, bw.shared_w1.in_features,
                        sl2, false, nullptr, nullptr, 1, nullptr, bw.shared_w1.ch_scale, st);
                }
                ZL_CUDA_CHECK(cudaStreamWaitEvent(st, ej, 0));
                for (auto [s0, s1] : slices) {
                    int ns = s1 - s0;
                    k::fp8_gemv(
                        d_sh_h_ + (std::size_t)s0 * MOE_HIDDEN_DIM,
                        bw.shared_w2.weight_fp8, bw.shared_w2.row_scale,
                        d_streams_ + (std::size_t)s0 * 3 * DIM, ns, bw.shared_w2.out_features, bw.shared_w2.in_features,
                        0, sl2, d_routed_ + (std::size_t)s0 * DIM, true, bw.ffn_write_logit, bw.ffn_ret_logit, false, st);
                }
            } else {
                for (auto [s0, s1] : slices) {
                    int ns = s1 - s0;
                    k::nvfp4_gemv(
                        d_x_norm_ + (std::size_t)s0 * DIM,
                        bw.dense_w1.payload, bw.dense_w1.scales, bw.dense_w1.global_scales,
                        d_dense_h_ + (std::size_t)s0 * DENSE_FFN_DIM, ns, bw.dense_w1.out_features, bw.dense_w1.in_features,
                        sl2, false, nullptr, nullptr, 1, nullptr, bw.dense_w1.ch_scale, st);
                }
                for (auto [s0, s1] : slices) {
                    int ns = s1 - s0;
                    k::nvfp4_gemv(
                        d_dense_h_ + (std::size_t)s0 * DENSE_FFN_DIM,
                        bw.dense_w2.payload, bw.dense_w2.scales, bw.dense_w2.global_scales,
                        d_streams_ + (std::size_t)s0 * 3 * DIM, ns, bw.dense_w2.out_features, bw.dense_w2.in_features,
                        sl2, true, bw.ffn_write_logit, bw.ffn_ret_logit, 0, nullptr, bw.dense_w2.ch_scale, st);
                }
            }
        }
    }

    for (auto [s0, s1] : slices) {
        int ns = s1 - s0;
        k::wide_read_norm(d_streams_ + (std::size_t)s0 * 3 * DIM, mw.final_read_logit,
                          static_cast<const __nv_bfloat16*>(mw.final_norm), d_final_h_ + (std::size_t)s0 * DIM, ns, DIM, st);
    }
    if (sl_active && K <= 32 && d_logits_f32_sl_ != nullptr) {
        const auto& sl = mw.shortlist;
        k::lm_head_shortlist_exact(
            d_final_h_, sl.nv_pay, sl.nv_sc, sl.nv_gs,
            static_cast<const __half*>(sl.err_norm),
            mw.lm_head.weight_fp8, mw.lm_head.row_scale,
            d_sl_temp_, d_sl_min_p_, d_logits_f32_sl_, K, VOCAB_SIZE,
            eng_.config().use_lm_stream_l2, nullptr, false, false, st);
    } else {
        for (auto [s0, s1] : slices) {
            int ns = s1 - s0;
            k::fp8_gemv(
                d_final_h_ + (std::size_t)s0 * DIM, mw.lm_head.weight_fp8, mw.lm_head.row_scale,
                d_logits_bf16_ + (std::size_t)s0 * VOCAB_SIZE, ns, VOCAB_SIZE, DIM,
                0, eng_.config().use_lm_stream_l2, nullptr, false, nullptr, nullptr, false, st);
        }
    }
}

cudaGraphExec_t SpecVerifyEngine::ensure_verify_graph(
    int K, int page_cap, bool is_chain, bool sl_active, uint32_t store_mask
) {
    GraphKey key{K, page_cap, is_chain, sl_active};
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.second;

    cudaStream_t st = eng_.main_stream();
    int mps = eng_.max_pages_seq();
    std::vector<int32_t> s_pt(mps), s_par(K), s_anc(K), s_dsl(K);
    std::vector<int64_t> s_tok(K);
    std::vector<float> s_slt, s_slm;
    int32_t s_slot = 0, s_bsl = 0, s_sm = 0;

    ZL_CUDA_CHECK(cudaMemcpyAsync(s_pt.data(), d_commit_pt_, mps * 4, cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(s_tok.data(), d_toks_, K * 8, cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(s_par.data(), d_parent_, K * 4, cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(s_anc.data(), d_anc_, K * 4, cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(&s_slot, d_slot_, 4, cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(&s_bsl, d_base_seq_len_, 4, cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(&s_sm, d_store_mask_, 4, cudaMemcpyDeviceToHost, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(s_dsl.data(), d_dsa_seq_len_, K * 4, cudaMemcpyDeviceToHost, st));
    if (sl_active && d_sl_temp_ && d_sl_min_p_) {
        s_slt.resize(K);
        s_slm.resize(K);
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_slt.data(), d_sl_temp_, K * 4, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(s_slm.data(), d_sl_min_p_, K * 4, cudaMemcpyDeviceToHost, st));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));

    ZL_CUDA_CHECK(cudaMemcpyAsync(d_commit_pt_, eng_.scratch_pt_device_row(), mps * 4, cudaMemcpyDeviceToDevice, st));
    k::broadcast_row_i32(d_commit_pt_, d_commit_pt_k_, max_k_, mps, st);
    k::fill_i32(d_slot_, eng_.scratch_gdp_slot(), 1, st);
    ZL_CUDA_CHECK(cudaMemsetAsync(d_base_seq_len_, 0, 4, st));
    k::fill_i32(d_store_mask_, u32_to_i32(store_mask), 1, st);
    ZL_CUDA_CHECK(cudaMemsetAsync(d_dsa_seq_len_, 0, K * 4, st));
    ZL_CUDA_CHECK(cudaMemsetAsync(d_toks_, 0, K * 8, st));
    if (sl_active && d_sl_temp_ && d_sl_min_p_) {
        ZL_CUDA_CHECK(cudaMemsetAsync(d_sl_temp_, 0, K * 4, st));
        ZL_CUDA_CHECK(cudaMemsetAsync(d_sl_min_p_, 0, K * 4, st));
    }
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_parent_, d_chain_par_.at(K), K * 4, cudaMemcpyDeviceToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_anc_, d_chain_anc_.at(K), K * 4, cudaMemcpyDeviceToDevice, st));

    for (int w = 0; w < 2; ++w) forward_k(K, page_cap, is_chain, sl_active);
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));

    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    ZL_CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    forward_k(K, page_cap, is_chain, sl_active);
    ZL_CUDA_CHECK(cudaStreamEndCapture(st, &g));
    ZL_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    ZL_CUDA_CHECK(cudaMemcpyAsync(d_commit_pt_, s_pt.data(), mps * 4, cudaMemcpyHostToDevice, st));
    k::broadcast_row_i32(d_commit_pt_, d_commit_pt_k_, max_k_, mps, st);
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, s_tok.data(), K * 8, cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_parent_, s_par.data(), K * 4, cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_anc_, s_anc.data(), K * 4, cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_, &s_slot, 4, cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_base_seq_len_, &s_bsl, 4, cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_store_mask_, &s_sm, 4, cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_dsa_seq_len_, s_dsl.data(), K * 4, cudaMemcpyHostToDevice, st));
    if (sl_active && d_sl_temp_ && d_sl_min_p_) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_sl_temp_, s_slt.data(), K * 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_sl_min_p_, s_slm.data(), K * 4, cudaMemcpyHostToDevice, st));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(st));

    graphs_[key] = {g, ge};
    return ge;
}

SpecVerifyEngine::VerifyOut SpecVerifyEngine::verify_candidates_gpu(
    SessionState& session,
    const int64_t* d_cand_tokens,
    int K,
    const int32_t* d_parent_opt,
    const int32_t* d_anc_opt,
    uint32_t store_mask,
    bool is_chain,
    bool use_graph,
    float temp_val,
    float min_p_val,
    int use_shortlist_override
) {
    ZL_CHECK(session.gdp_slot >= 0, "verify_candidates_gpu session has no GDP slot");
    ZL_CHECK(is_chain || K <= max_tree_k_, "branching tree K > max_tree_k");
    if (session.seq_len + K > eng_.config().max_ctx_tokens) {
        throw std::invalid_argument("verify_candidates_gpu exceeds max_ctx_tokens");
    }
    int page_cap = eng_.pick_page_cap(session.seq_len + 2);
    if (page_cap * PAGE_TOKENS > DSA_TOPK) ensure_idx_scratch(page_cap);
    upload_pt(session);

    cudaStream_t st = eng_.main_stream();
    if (d_cand_tokens != d_toks_) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, d_cand_tokens, (std::size_t)K * sizeof(int64_t), cudaMemcpyDeviceToDevice, st));
    }
    if (!d_parent_opt || !d_anc_opt) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_parent_, d_chain_par_.at(K), K * 4, cudaMemcpyDeviceToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_anc_, d_chain_anc_.at(K), K * 4, cudaMemcpyDeviceToDevice, st));
    } else {
        if (d_parent_opt != d_parent_) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(d_parent_, d_parent_opt, K * 4, cudaMemcpyDeviceToDevice, st));
        }
        if (d_anc_opt != d_anc_) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(d_anc_, d_anc_opt, K * 4, cudaMemcpyDeviceToDevice, st));
        }
    }

    bool sl_active = ((use_shortlist_override >= 0) ? (use_shortlist_override != 0) : use_lm_shortlist_)
                     && eng_.model().has_shortlist() && d_logits_f32_sl_ != nullptr && (K <= 32);
    if (sl_active) {
        float* tv = h_sl_temp_.as<float>();
        float* mv = h_sl_minp_.as<float>();
        std::fill_n(tv, K, temp_val);
        std::fill_n(mv, K, min_p_val);
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_sl_temp_, tv, K * 4, cudaMemcpyHostToDevice, st));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_sl_min_p_, mv, K * 4, cudaMemcpyHostToDevice, st));
    }

    k::fill_i32(d_slot_, session.gdp_slot, 1, st);
    k::fill_i32(d_base_seq_len_, session.seq_len, 1, st);
    k::fill_i32(d_store_mask_, u32_to_i32(store_mask), 1, st);
    k::fill_i32(d_dsa_seq_len_, session.seq_len, K, st);

    if (!use_graph) {
        forward_k(K, page_cap, is_chain, sl_active);
    } else {
        cudaGraphExec_t ge = ensure_verify_graph(K, page_cap, is_chain, sl_active, store_mask);
        ZL_CUDA_CHECK(cudaGraphLaunch(ge, st));
    }
    VerifyOut out;
    out.logits_dev = sl_active ? static_cast<const void*>(d_logits_f32_sl_) : static_cast<const void*>(d_logits_bf16_);
    out.is_f32 = sl_active;
    out.final_h_dev = d_final_h_;
    return out;
}

SpecVerifyEngine::VerifyOut SpecVerifyEngine::verify_candidates(
    SessionState& session,
    const std::vector<int64_t>& cand_tokens,
    const std::vector<int32_t>* parent_idx,
    bool is_chain,
    bool use_graph,
    float temp_val,
    float min_p_val,
    int use_shortlist_override
) {
    int K = static_cast<int>(cand_tokens.size());
    cudaStream_t st = eng_.main_stream();
    std::memcpy(h_toks_.data(), cand_tokens.data(), (std::size_t)K * sizeof(int64_t));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_toks_, h_toks_.data(), (std::size_t)K * 8, cudaMemcpyHostToDevice, st));
    if (!parent_idx || is_chain) {
        return verify_candidates_gpu(
            session, d_toks_, K, nullptr, nullptr, 0u, true, use_graph,
            temp_val, min_p_val, use_shortlist_override);
    }
    std::vector<int32_t> par = *parent_idx, anc;
    uint32_t sm = 0;
    build_tree_masks(par, anc, sm);
    std::memcpy(h_par_.data(), par.data(), (std::size_t)K * 4);
    std::memcpy(h_anc_.data(), anc.data(), (std::size_t)K * 4);
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_parent_, h_par_.data(), K * 4, cudaMemcpyHostToDevice, st));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_anc_, h_anc_.data(), K * 4, cudaMemcpyHostToDevice, st));
    return verify_candidates_gpu(
        session, d_toks_, K, d_parent_, d_anc_, sm, false, use_graph,
        temp_val, min_p_val, use_shortlist_override);
}

void SpecVerifyEngine::commit_accepted(SessionState& session, const std::vector<int32_t>& accept_idx, int src_slot) {
    int m = static_cast<int>(accept_idx.size());
    if (m <= 0) return;
    cudaStream_t st = eng_.main_stream();
    const auto& mw = eng_.weights();
    int dst_slot = session.gdp_slot;
    int ss = (src_slot >= 0) ? src_slot : dst_slot;

    std::memcpy(h_accept_.data(), accept_idx.data(), (std::size_t)m * sizeof(int32_t));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_accept_, h_accept_.data(), m * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    k::gdp_commit_replay(
        d_trace_qkv_, d_trace_db_,
        static_cast<const __nv_bfloat16*>(mw.gdp_all_conv_w),
        mw.gdp_all_a_log, mw.gdp_all_dt_bias,
        d_accept_, m,
        eng_.gdp_pool().conv_ptr(), eng_.gdp_pool().ssm_ptr(),
        ss, dst_slot, NUM_GDP_LAYERS, max_k_, st);

    if (session.seq_len > 0 && (session.seq_len % PAGE_TOKENS != 0)) {
        if (!eng_.dsa_pool().can_alloc(session.project_id, 1)) {
            eng_.prefix_cache().evict_lru_for_pages(session.project_id, 1);
        }
        eng_.dsa_pool().copy_on_write_tail(session, st);
    }
    {
        int need_p = std::max(0, SessionState::n_pages_needed(session.seq_len + m) -
                                     static_cast<int>(session.page_ids.size()));
        if (need_p > 0 && !eng_.dsa_pool().can_alloc(session.project_id, need_p)) {
            eng_.prefix_cache().evict_lru_for_pages(session.project_id, need_p);
        }
    }
    eng_.dsa_pool().ensure_session_pages(session, session.seq_len + m);
    upload_pt(session);

    auto& pool = eng_.dsa_pool();
    if (pool.is_zl2()) {
        k::dsa_commit_accepted_zl2(
            d_cand_k_, d_cand_v_, d_cand_ki_,
            d_accept_, m,
            static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16), mw.gvq256_f32, mw.gvq256_n2,
            pool.k_code(0), pool.k_sc(0), pool.v_code(0), pool.v_sc(0),
            pool.ik_code(0), pool.ik_sc(0), pool.box_kmin(0), pool.box_kmax(0),
            pool.hot_kf8(), pool.hot_ks(), pool.hot_vf8(), pool.hot_vs(), pool.hot_lp(),
            d_commit_pt_, NUM_DSA_LAYERS, max_k_, pool.max_pages(), dst_slot, session.seq_len, st);
    } else {
        k::dsa_commit_accepted_fp8(
            d_cand_k_, d_cand_v_, d_cand_ki_,
            d_accept_, m,
            pool.kf8(0), pool.ks(0), pool.vf8(0), pool.vs(0),
            pool.idx_kf8(0), pool.idx_ks(0),
            d_commit_pt_, NUM_DSA_LAYERS, max_k_, pool.max_pages(), session.seq_len, st);
    }
    session.seq_len += m;
}

// ---------------------------------------------------------------------------
// SpeculativeDecoder
// ---------------------------------------------------------------------------
SpeculativeDecoder::SpeculativeDecoder(
    Engine& engine, MTPDrafter* mtp,
    int max_k, int max_tree_k, int vocab_limit, bool use_lm_shortlist
)
    : eng_(engine),
      mtp_(mtp),
      vocab_limit_(vocab_limit),
      verifier_(engine, max_k, max_tree_k, use_lm_shortlist) {
    ZL_CUDA_CHECK(cudaMalloc(&d_top1_ids_, (std::size_t)max_k * sizeof(int64_t)));
    ZL_CUDA_CHECK(cudaMalloc(&d_grammar_masks_, (std::size_t)max_k * JsonVocabTables::kMaskWords * sizeof(uint32_t)));
    h_pair_ids_ = PinnedBytes((std::size_t)2 * max_k * sizeof(int64_t));
    h_grammar_masks_ = PinnedBytes((std::size_t)max_k * JsonVocabTables::kMaskWords * sizeof(uint32_t));
}

SpeculativeDecoder::~SpeculativeDecoder() {
    if (d_grammar_masks_) {
        cudaFree(d_grammar_masks_);
        d_grammar_masks_ = nullptr;
    }
    if (d_top1_ids_) {
        cudaFree(d_top1_ids_);
        d_top1_ids_ = nullptr;
    }
}

SpecStepResult SpeculativeDecoder::spec_step(
    SessionState& session,
    int64_t last_tok,
    const __nv_bfloat16* d_last_h,
    SuffixNGramMatcher* suffix_matcher,
    const SpecStepOpts& opts
) {
    cudaStream_t st = eng_.main_stream();
    int slot = session.gdp_slot;
    int vlim = (opts.vocab_limit > 0) ? opts.vocab_limit : vocab_limit_;
    const int ctx_rem = eng_.config().max_ctx_tokens - session.seq_len;
    const bool is_dspark = (opts.mode == "dspark");
    const bool is_graft = (opts.mode == "hybrid_graft");
    bool use_suffix = (opts.mode == "hybrid" || opts.mode == "hybrid_k4" || opts.mode == "hybrid_graft" ||
                       opts.mode == "dspark" || opts.mode == "suffix") &&
                      (suffix_matcher != nullptr || opts.hot_sam != nullptr || eng_.repo_suffix() != nullptr) &&
                      (ctx_rem >= 2);
    bool use_mtp = (opts.mode == "hybrid" || opts.mode == "hybrid_k4" || opts.mode == "hybrid_graft" ||
                    opts.mode == "dspark" || opts.mode == "adaptive_mtp" ||
                    opts.mode == "mtp_chain_k2" || opts.mode == "mtp_chain_k4" || opts.mode == "mtp_chain_k8" ||
                    opts.mode == "mtp_tree_k8" || opts.mode == "mtp_tree" || opts.mode == "mtp_chain")
                   && (mtp_ != nullptr) && (d_last_h != nullptr) && (ctx_rem >= 2);

    static const float kDsparkSkip = []() {
        const char* s = std::getenv("ZL_DSPARK_SKIP");
        return (s && *s) ? std::strtof(s, nullptr) : 0.35f;
    }();
    static const float kDsparkK4 = []() {
        const char* s = std::getenv("ZL_DSPARK_K4");
        return (s && *s) ? std::strtof(s, nullptr) : 0.60f;
    }();
    static const float kDsparkK8 = []() {
        const char* s = std::getenv("ZL_DSPARK_K8");
        return (s && *s) ? std::strtof(s, nullptr) : 0.90f;
    }();
    static const bool kDsparkLog = []() {
        const char* s = std::getenv("ZL_DSPARK_LOG");
        return s && std::atoi(s) != 0;
    }();
    float dspark_p1 = -1.0f;

    std::string draft_src = "fallback_b1";
    std::vector<int64_t> cand_tokens;
    std::vector<int32_t> parent_idx;
    const int64_t* d_cand_gpu = nullptr;
    bool is_chain = true;
    bool used_suffix = false;
    bool have_logits = false;
    SpecVerifyEngine::VerifyOut vout{};
    int K = 0;
    std::vector<std::vector<float>> stoch_probs;

    // W4: Deterministic JSON Jump-Forward (skips 5-20 JSON punctuation/key tokens per field!).
    if (!have_logits && opts.grammar != nullptr && ctx_rem >= 2) {
        std::vector<int64_t> ff_toks;
        int max_ff = std::min({24, std::max(1, ctx_rem - 1), std::max(1, opts.max_emit - 1)});
        if (opts.grammar->compute_jump_forward(ff_toks, max_ff) && !ff_toks.empty()) {
            int k_clamped = clamp_spec_k_for_ctx(
                pick_suffix_bucket(static_cast<int>(ff_toks.size())),
                session.seq_len, eng_.config().max_ctx_tokens, verifier_.max_k());
            if (k_clamped >= 2) {
                K = k_clamped;
                cand_tokens.reserve(K);
                cand_tokens.push_back(last_tok);
                for (int i = 0; i < K - 1; ++i) {
                    cand_tokens.push_back(i < static_cast<int>(ff_toks.size()) ? ff_toks[i] : ff_toks.back());
                }
                parent_idx.resize(K);
                for (int j = 0; j < K; ++j) parent_idx[j] = j - 1;
                is_chain = true;
                used_suffix = true;
                draft_src = "w4_jumpfwd_k" + std::to_string(K);
                // Always full FP8 head under grammar mask to guarantee exact masked parity.
                vout = verifier_.verify_candidates(session, cand_tokens, nullptr, true, true, opts.temp, opts.min_p, 0);
                have_logits = true;
            }
        }
    }

    if (!have_logits && use_suffix) {
        std::vector<int32_t> hit;
        int max_d = std::min(63, std::max(3, opts.max_emit - 1));
        bool got_hit = false;
        const char* hit_tag = "suffix_k";
        if (opts.hot_sam != nullptr && opts.hot_sam->lookup(opts.in_think, 3, max_d, hit)) {
            got_hit = true;
            hit_tag = "sam_k";
        }
        if (!got_hit && eng_.repo_suffix() != nullptr && eng_.repo_suffix()->token_count() > 0 && opts.hot_sam != nullptr) {
            std::size_t tl = 0;
            const int32_t* tp = opts.hot_sam->tail_ptr(16, tl);
            if (tp && eng_.repo_suffix()->lookup(tp, tl, 4, max_d, hit)) {
                got_hit = true;
                hit_tag = "repo_k";
            }
        }
        if (!got_hit && suffix_matcher != nullptr && suffix_matcher->lookup(opts.in_think, 3, max_d, hit)) {
            got_hit = true;
            hit_tag = "suffix_k";
        }
        if (got_hit) {
            int k_clamped = clamp_spec_k_for_ctx(
                pick_suffix_bucket(static_cast<int>(hit.size())),
                session.seq_len, eng_.config().max_ctx_tokens, verifier_.max_k());
            if (k_clamped >= 2) {
                K = k_clamped;
                cand_tokens.reserve(K);
                cand_tokens.push_back(last_tok);
                for (int i = 0; i < K - 1; ++i) {
                    cand_tokens.push_back(i < static_cast<int>(hit.size()) ? hit[i] : hit.back());
                }
                parent_idx.resize(K);
                for (int j = 0; j < K; ++j) parent_idx[j] = j - 1;
                is_chain = true;
                used_suffix = true;
                draft_src = std::string(hit_tag) + std::to_string(K);
                int sl_ov = (opts.grammar == nullptr && verifier_.use_lm_shortlist() && opts.temp <= 0.0f && K <= 32) ? 1 : 0;
                vout = verifier_.verify_candidates(session, cand_tokens, nullptr, true, true, opts.temp, opts.min_p, sl_ov);
                have_logits = true;
            }
        }
    }

    // W3 Prune-then-Graft: fuse MTP-3 chain [0->1->2->3] with top RepoSuffix/SAM branch [0->4->5->6->7].
    if (!have_logits && is_graft && use_mtp && opts.temp <= 0.0f && ctx_rem >= 8) {
        std::vector<std::vector<int32_t>> branches;
        if (eng_.repo_suffix() != nullptr && eng_.repo_suffix()->token_count() > 0 && opts.hot_sam != nullptr) {
            std::size_t tl = 0;
            const int32_t* tp = opts.hot_sam->tail_ptr(16, tl);
            if (tp) eng_.repo_suffix()->lookup_branches(tp, tl, 2, 4, 2, branches);
        }
        if (!branches.empty()) {
            const int64_t* dm = mtp_->draft_chain_graph(slot, last_tok, d_last_h, 3, vlim);
            std::vector<int64_t> mtp_c(4);
            ZL_CUDA_CHECK(cudaMemcpyAsync(mtp_c.data(), dm, 4 * sizeof(int64_t), cudaMemcpyDeviceToHost, st));
            ZL_CUDA_CHECK(cudaStreamSynchronize(st));
            const auto& br = branches[0];
            cand_tokens = mtp_c;
            parent_idx = {-1, 0, 1, 2};
            // Deduplicate node 4 against MTP node 1.
            int32_t par = 0;
            std::size_t bi = 0;
            if (!br.empty() && static_cast<int64_t>(br[0]) == mtp_c[1]) {
                par = 1;
                bi = 1;
            }
            while (cand_tokens.size() < 8 && bi < br.size()) {
                int32_t cur = static_cast<int32_t>(cand_tokens.size());
                cand_tokens.push_back(static_cast<int64_t>(br[bi++]));
                parent_idx.push_back(par);
                par = cur;
            }
            while (cand_tokens.size() < 8) {
                int32_t cur = static_cast<int32_t>(cand_tokens.size());
                cand_tokens.push_back(cand_tokens.back());
                parent_idx.push_back(cur - 1);
            }
            K = 8;
            is_chain = false;
            draft_src = "w3_graft_k8";
            int sl_ov = (opts.grammar == nullptr && verifier_.use_lm_shortlist()) ? 1 : 0;
            vout = verifier_.verify_candidates(session, cand_tokens, &parent_idx, false, true, 0.0f, opts.min_p, sl_ov);
            have_logits = true;
        }
    }

    if (!have_logits && use_mtp) {
        if (opts.temp <= 0.0f) {
            if (is_dspark) {
                d_cand_gpu = mtp_->draft_chain_step1(slot, last_tok, d_last_h, vlim, dspark_p1);
                if (dspark_p1 < kDsparkSkip) {
                    session.spec_full4_streak = 0;
                    session.spec_miss_streak += 1;
                    if (kDsparkLog) {
                        std::fprintf(stderr, "[DSPARK] p1=%.4f K=1(skip) acc=1\n", dspark_p1);
                    }
                    // Fall straight through to fallback_b1 below (zero verify overhead!).
                } else {
                    is_chain = true;
                    if (dspark_p1 < kDsparkK4 || ctx_rem < 4) {
                        K = 2;
                        parent_idx = {-1, 0};
                        draft_src = "dspark_k2";
                    } else if (session.spec_full4_streak >= 2 && dspark_p1 >= kDsparkK8 && ctx_rem >= 8) {
                        K = 8;
                        parent_idx = {-1, 0, 1, 2, 3, 4, 5, 6};
                        draft_src = "dspark_k8";
                        d_cand_gpu = mtp_->draft_chain_continue(1, 7, vlim);
                    } else {
                        K = 4;
                        parent_idx = {-1, 0, 1, 2};
                        draft_src = "dspark_k4";
                        d_cand_gpu = mtp_->draft_chain_continue(1, 3, vlim);
                    }
                    vout = verifier_.verify_candidates_gpu(
                        session, d_cand_gpu, K, nullptr, nullptr, 0u, true, true, 0.0f, opts.min_p,
                        (opts.grammar == nullptr && verifier_.use_lm_shortlist()) ? 1 : 0);
                    have_logits = true;
                }
            } else {
            const int32_t* p_gpu = nullptr;
            const int32_t* a_gpu = nullptr;
            uint32_t s_mask = 0u;
            if (opts.mode == "mtp_chain_k2") {
                K = 2; is_chain = true; parent_idx = {-1, 0};
                draft_src = "mtp_chain_k2";
            } else if (opts.mode == "mtp_chain_k4" || opts.mode == "mtp_chain" || opts.mode == "hybrid_k4") {
                K = 4; is_chain = true; parent_idx = {-1, 0, 1, 2};
                draft_src = "mtp_chain_k4";
            } else if (opts.mode == "mtp_chain_k8") {
                K = 8; is_chain = true; parent_idx = {-1, 0, 1, 2, 3, 4, 5, 6};
                draft_src = "mtp_chain_k8";
            } else if (opts.mode == "mtp_tree_k8" || opts.mode == "mtp_tree") {
                K = 8; is_chain = false;
                parent_idx.assign(TREE8_PARENT.begin(), TREE8_PARENT.end());
                draft_src = "mtp_tree_k8";
                p_gpu = verifier_.tree8_par_gpu();
                a_gpu = verifier_.tree8_anc_gpu();
                s_mask = verifier_.tree8_store_mask();
            } else {
                if (session.spec_full4_streak >= 2) {
                    K = 8; is_chain = true; parent_idx = {-1, 0, 1, 2, 3, 4, 5, 6};
                    draft_src = "adapt_chain_k8";
                } else if (session.spec_miss_streak >= 2) {
                    K = 2; is_chain = true; parent_idx = {-1, 0};
                    draft_src = "adapt_chain_k2";
                } else {
                    K = 4; is_chain = true; parent_idx = {-1, 0, 1, 2};
                    draft_src = "adapt_chain_k4";
                }
            }
            if (K > ctx_rem) {
                K = 2;
                is_chain = true;
                parent_idx = {-1, 0};
                p_gpu = nullptr;
                a_gpu = nullptr;
                s_mask = 0u;
                draft_src = "mtp_chain_k2_ctxcap";
            }
            if (is_chain) {
                d_cand_gpu = mtp_->draft_chain_graph(slot, last_tok, d_last_h, K - 1, vlim);
            } else {
                d_cand_gpu = mtp_->draft_tree_k8_graph(slot, last_tok, d_last_h, vlim);
            }
            vout = verifier_.verify_candidates_gpu(
                session, d_cand_gpu, K, p_gpu, a_gpu, s_mask, is_chain, true, 0.0f, opts.min_p,
                (opts.grammar == nullptr && verifier_.use_lm_shortlist()) ? 1 : 0);
            have_logits = true;
            }
        } else {
            ZL_CHECK(opts.rng != nullptr, "stochastic spec_step requires rng");
            int s_k = clamp_spec_k_for_ctx(4, session.seq_len, eng_.config().max_ctx_tokens, verifier_.max_k());
            if (s_k >= 2) {
                auto sd = mtp_->draft_chain_stoch(
                    slot, last_tok, d_last_h, s_k - 1, vlim, opts.temp, opts.min_p, *opts.rng,
                    is_dspark ? kDsparkSkip : 0.0f);
                dspark_p1 = sd.p1;
                if (sd.cands.size() >= 2) {
                    cand_tokens = std::move(sd.cands);
                    parent_idx = std::move(sd.parents);
                    stoch_probs = std::move(sd.draft_probs);
                    is_chain = true;
                    K = static_cast<int>(cand_tokens.size());
                    draft_src = is_dspark ? "dspark_stoch" : "mtp_chain_stoch";
                    vout = verifier_.verify_candidates(session, cand_tokens, &parent_idx, true, true, opts.temp, opts.min_p, 0);
                    have_logits = true;
                } else {
                    session.spec_full4_streak = 0;
                    session.spec_miss_streak += 1;
                }
            }
        }
    }

    // W4 fallback safety: never run unconstrained decode when a grammar is active!
    if (!have_logits && opts.grammar != nullptr && ctx_rem >= 2) {
        K = 2;
        cand_tokens = {last_tok, last_tok};
        parent_idx = {-1, 0};
        is_chain = true;
        draft_src = "w4_fallback_k2";
        vout = verifier_.verify_candidates(session, cand_tokens, nullptr, true, true, opts.temp, opts.min_p, 0);
        have_logits = true;
    }

    if (!have_logits) {
        std::vector<float> tv = {opts.temp};
        std::vector<float> mv = {opts.min_p};
        std::vector<int64_t> sv = {opts.rng ? static_cast<int64_t>((*opts.rng)()) : 0};
        int64_t nt = eng_.decode_step_batch({&session}, {last_tok}, &tv, &mv, &sv)[0];
        bool forced_close = false;
        if (opts.think_budget_left == 0 && opts.in_think) {
            nt = TOK_END_THINK;
            forced_close = true;
        }
        if (mtp_ && d_last_h) {
            mtp_->sync_kv_accepted_host(slot, {last_tok}, d_last_h);
        }
        eng_.copy_last_x_norm(0, session.d_last_target_h);
        session.has_last_target_h = true;
        if (suffix_matcher) {
            suffix_matcher->tick_non_suffix();
            int32_t nt32 = static_cast<int32_t>(nt);
            suffix_matcher->feed(&nt32, 1);
        }
        SpecStepResult r;
        r.emitted_tokens = {nt};
        r.src = "fallback_b1";
        r.accepted = 1;
        r.forced_close_think = forced_close;
        return r;
    }

    // W4: Apply exact per-row grammar vocab bitmasks BEFORE argmax / rejection sampling!
    if (have_logits && opts.grammar != nullptr) {
        if (d_cand_gpu) {
            cand_tokens.resize(K);
            ZL_CUDA_CHECK(cudaMemcpyAsync(cand_tokens.data(), d_cand_gpu, (std::size_t)K * sizeof(int64_t), cudaMemcpyDeviceToHost, st));
            ZL_CUDA_CHECK(cudaStreamSynchronize(st));
        }
        auto snap0 = opts.grammar->save_state();
        using GramSnap = decltype(snap0);
        std::vector<GramSnap> snaps(static_cast<std::size_t>(K), snap0);
        std::vector<uint8_t> node_ok(static_cast<std::size_t>(K), 0);
        JsonGrammarGuide gtmp = *opts.grammar;
        uint32_t* h_m = h_grammar_masks_.as<uint32_t>();
        for (int r = 0; r < K; ++r) {
            uint32_t* row_m = h_m + (std::size_t)r * JsonVocabTables::kMaskWords;
            bool row_ok = true;
            if (r == 0) {
                gtmp.restore_state(snap0);
            } else {
                const int p = (!parent_idx.empty() && r < static_cast<int>(parent_idx.size())) ? parent_idx[r] : (r - 1);
                if (p >= 0 && p < r && node_ok[static_cast<std::size_t>(p)] && r < static_cast<int>(cand_tokens.size())) {
                    gtmp.restore_state(snaps[static_cast<std::size_t>(p)]);
                    row_ok = gtmp.feed_token(cand_tokens[r]);
                } else {
                    row_ok = false;
                }
            }
            node_ok[static_cast<std::size_t>(r)] = row_ok ? 1 : 0;
            if (row_ok) {
                snaps[static_cast<std::size_t>(r)] = gtmp.save_state();
                gtmp.compute_mask(row_m);
            } else {
                std::memset(row_m, 0xFF, JsonVocabTables::kMaskWords * sizeof(uint32_t));
            }
        }
        opts.grammar->restore_state(snap0);
        ZL_CUDA_CHECK(cudaMemcpyAsync(
            d_grammar_masks_, h_m,
            (std::size_t)K * JsonVocabTables::kMaskWords * sizeof(uint32_t),
            cudaMemcpyHostToDevice, st));
        k::apply_vocab_bitmask_rows(
            const_cast<void*>(vout.logits_dev), d_grammar_masks_, K, VOCAB_SIZE, !vout.is_f32, st);
    }

    // Acceptance loop
    std::vector<int64_t> emitted;
    std::vector<int32_t> accept_idx = {0};

    if (opts.temp <= 0.0f) {
        k::argmax_rows_f32_or_bf16(vout.logits_dev, d_top1_ids_, K, VOCAB_SIZE, !vout.is_f32, st);
        int64_t* pair_h = h_pair_ids_.as<int64_t>();
        if (d_cand_gpu) {
            ZL_CUDA_CHECK(cudaMemcpyAsync(pair_h, d_cand_gpu, K * 8, cudaMemcpyDeviceToHost, st));
        }
        ZL_CUDA_CHECK(cudaMemcpyAsync(pair_h + K, d_top1_ids_, K * 8, cudaMemcpyDeviceToHost, st));
        ZL_CUDA_CHECK(cudaStreamSynchronize(st));
        if (d_cand_gpu) cand_tokens.assign(pair_h, pair_h + K);
        const int64_t* top1 = pair_h + K;

        if (is_chain) {
            for (int u = 0; u < K; ++u) {
                int64_t t_star = top1[u];
                emitted.push_back(t_star);
                if (u + 1 < K && cand_tokens[u + 1] == t_star) accept_idx.push_back(u + 1);
                else break;
            }
        } else {
            std::vector<std::vector<int>> children(K);
            for (int j = 1; j < K; ++j) children[parent_idx[j]].push_back(j);
            int u = 0;
            while (true) {
                int64_t t_star = top1[u];
                emitted.push_back(t_star);
                int nxt_v = -1;
                for (int v : children[u]) {
                    if (cand_tokens[v] == t_star) { nxt_v = v; break; }
                }
                if (nxt_v < 0) break;
                accept_idx.push_back(nxt_v);
                u = nxt_v;
            }
        }
    } else {
        ZL_CHECK(opts.rng != nullptr, "stochastic spec_step requires rng");
        std::vector<float> h_row(VOCAB_SIZE);
        std::vector<uint16_t> h_bf(VOCAB_SIZE);
        auto get_row = [&](int r) -> const float* {
            if (vout.is_f32) {
                ZL_CUDA_CHECK(cudaMemcpyAsync(
                    h_row.data(), static_cast<const float*>(vout.logits_dev) + (std::size_t)r * VOCAB_SIZE,
                    VOCAB_SIZE * 4, cudaMemcpyDeviceToHost, st));
                ZL_CUDA_CHECK(cudaStreamSynchronize(st));
            } else {
                ZL_CUDA_CHECK(cudaMemcpyAsync(
                    h_bf.data(), static_cast<const __nv_bfloat16*>(vout.logits_dev) + (std::size_t)r * VOCAB_SIZE,
                    VOCAB_SIZE * 2, cudaMemcpyDeviceToHost, st));
                ZL_CUDA_CHECK(cudaStreamSynchronize(st));
                for (int i = 0; i < VOCAB_SIZE; ++i) {
                    uint32_t u = static_cast<uint32_t>(h_bf[i]) << 16;
                    std::memcpy(&h_row[i], &u, 4);
                }
            }
            return h_row.data();
        };
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        bool all_acc = true;
        for (int j = 0; j < K - 1; ++j) {
            auto p = min_p_probs_host(get_row(j), VOCAB_SIZE, opts.temp, opts.min_p);
            int64_t d_tok = cand_tokens[j + 1];
            double px = static_cast<double>(p[d_tok]);
            if (used_suffix) {
                if (uni(*opts.rng) < px) {
                    emitted.push_back(d_tok);
                    accept_idx.push_back(j + 1);
                } else {
                    p[d_tok] = 0.0f;
                    double s = 0.0;
                    for (float v : p) s += v;
                    emitted.push_back((s <= 1e-12) ? d_tok : sample_categorical_unnorm(p, *opts.rng));
                    all_acc = false;
                    break;
                }
            } else {
                const auto& q = stoch_probs[j];
                double qx = std::max(static_cast<double>(q[d_tok]), 1e-30);
                double ap = std::min(1.0, px / qx);
                if (uni(*opts.rng) < ap) {
                    emitted.push_back(d_tok);
                    accept_idx.push_back(j + 1);
                } else {
                    std::vector<float> diff(VOCAB_SIZE, 0.0f);
                    double s = 0.0;
                    for (int i = 0; i < VOCAB_SIZE; ++i) {
                        float dv = std::max(0.0f, p[i] - q[i]);
                        diff[i] = dv;
                        s += dv;
                    }
                    emitted.push_back((s <= 1e-12) ? sample_categorical_unnorm(p, *opts.rng) : sample_categorical_unnorm(diff, *opts.rng));
                    all_acc = false;
                    break;
                }
            }
        }
        if (all_acc) {
            auto p_last = min_p_probs_host(get_row(K - 1), VOCAB_SIZE, opts.temp, opts.min_p);
            emitted.push_back(sample_categorical_unnorm(p_last, *opts.rng));
        }
    }

    // Trim strictly BEFORE commit_accepted (EOS / max_emit / think_budget)
    std::size_t orig_len = emitted.size();
    std::vector<int64_t> out_em;
    bool cur_think = opts.in_think;
    bool forced_close = false;
    auto is_eos = [&](int64_t t) {
        return std::find(opts.eos_token_ids.begin(), opts.eos_token_ids.end(), t) != opts.eos_token_ids.end();
    };
    for (std::size_t i = 0; i < emitted.size(); ++i) {
        if (opts.think_budget_left >= 0 && cur_think && static_cast<int>(i) >= opts.think_budget_left) {
            out_em.push_back(TOK_END_THINK);
            cur_think = false;
            forced_close = true;
            break;
        }
        int64_t tok = emitted[i];
        out_em.push_back(tok);
        if (tok == TOK_THINK) cur_think = true;
        else if (tok == TOK_END_THINK) cur_think = false;
        if (is_eos(tok) || static_cast<int>(out_em.size()) >= opts.max_emit) break;
    }
    int n_commit = std::max(1, static_cast<int>(std::min(out_em.size(), accept_idx.size())));
    accept_idx.resize(n_commit);

    // Stage MTP KV sync FIRST (caller may pass d_last_h == session.d_last_target_h!)
    bool is_contig_chain = true;
    for (int i = 0; i < n_commit; ++i) {
        if (accept_idx[i] != i) { is_contig_chain = false; break; }
    }
    std::vector<int64_t> sync_toks_h;
    if (mtp_ && d_last_h) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(mtp_->sync_h_buf(), d_last_h, (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));
        if (is_contig_chain) {
            if (n_commit > 1) {
                ZL_CUDA_CHECK(cudaMemcpyAsync(
                    mtp_->sync_h_buf() + DIM, vout.final_h_dev,
                    (std::size_t)(n_commit - 1) * DIM * 2, cudaMemcpyDeviceToDevice, st));
            }
        } else {
            sync_toks_h.reserve(n_commit);
            for (int i = 0; i < n_commit; ++i) sync_toks_h.push_back(cand_tokens[accept_idx[i]]);
            for (int i = 0; i + 1 < n_commit; ++i) {
                ZL_CUDA_CHECK(cudaMemcpyAsync(
                    mtp_->sync_h_buf() + (std::size_t)(i + 1) * DIM,
                    vout.final_h_dev + (std::size_t)accept_idx[i] * DIM,
                    (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));
            }
        }
    }

    // Now safe to overwrite session.d_last_target_h with accepted final_h!
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        session.d_last_target_h,
        vout.final_h_dev + (std::size_t)accept_idx.back() * DIM,
        (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st));
    session.has_last_target_h = true;

    verifier_.commit_accepted(session, accept_idx);

    if (mtp_ && d_last_h) {
        if (is_contig_chain) {
            mtp_->sync_kv_accepted(slot, verifier_.toks_buf(), mtp_->sync_h_buf(), n_commit);
        } else {
            mtp_->sync_kv_accepted_host(slot, sync_toks_h, mtp_->sync_h_buf());
        }
    }

    if (!used_suffix) {
        session.spec_full4_streak = (out_em.size() >= 4) ? (session.spec_full4_streak + 1) : 0;
        session.spec_miss_streak = (out_em.size() <= 1) ? (session.spec_miss_streak + 1) : 0;
    }
    if (opts.hot_sam) {
        if (used_suffix) opts.hot_sam->record_outcome(static_cast<int>(out_em.size()));
        else opts.hot_sam->tick_non_suffix();
        std::vector<int32_t> em32(out_em.size());
        for (std::size_t i = 0; i < out_em.size(); ++i) em32[i] = static_cast<int32_t>(out_em[i]);
        opts.hot_sam->feed(em32);
    }
    if (suffix_matcher) {
        if (used_suffix) suffix_matcher->record_outcome(static_cast<int>(out_em.size()));
        else suffix_matcher->tick_non_suffix();
        std::vector<int32_t> em32(out_em.size());
        for (std::size_t i = 0; i < out_em.size(); ++i) em32[i] = static_cast<int32_t>(out_em[i]);
        suffix_matcher->feed(em32);
    }

    if (is_dspark && kDsparkLog && dspark_p1 >= 0.0f) {
        std::fprintf(stderr, "[DSPARK] p1=%.4f K=%d acc=%zu\n", dspark_p1, K, out_em.size());
    }
    SpecStepResult res;
    res.emitted_tokens = std::move(out_em);
    res.src = std::move(draft_src);
    res.K = K;
    res.drafted = K - 1;
    res.accepted = static_cast<int>(res.emitted_tokens.size());
    res.trimmed = (res.emitted_tokens.size() < orig_len);
    res.forced_close_think = forced_close;
    return res;
}

} // namespace zl
