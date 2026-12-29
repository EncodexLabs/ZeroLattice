#include "zl_engine.h"
#include "zl_grammar.h"
#include "zl_speculative.h"
#include "zl_suffix_sam.h"
#include "zl_tier3.h"
#include "../kernels/zl_cuda_common.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace zl {

namespace {

inline double now_monotonic_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

inline int next_pow2_batch(int n_real) {
    for (int b : Engine::kSupportedBatchSizes) {
        if (b >= n_real) return b;
    }
    throw std::invalid_argument("Unsupported batch size: " + std::to_string(n_real));
}

} // namespace

Engine::Engine(const EngineConfig& cfg) : cfg_(cfg) {
    ZL_CHECK(cfg_.max_active_slots >= 1 && cfg_.max_active_slots <= 64, "invalid max_active_slots");
    ZL_CHECK(cfg_.prefill_chunk_size >= 64 && cfg_.prefill_chunk_size <= 4096, "invalid prefill_chunk_size");

    max_pages_seq_ = (cfg_.max_ctx_tokens + PAGE_TOKENS - 1) / PAGE_TOKENS;
    dsa_sm_scale_log2_ = std::pow(static_cast<double>(DSA_HEAD_DIM), -0.5) * 1.4426950408889634;

    k::set_pdl_enabled(cfg_.use_pdl);
    k::set_gdp_1tok_vsplits(cfg_.gdp_1tok_vsplits == 0 ? 1 : cfg_.gdp_1tok_vsplits);

    guard_ = std::make_unique<ThermalPowerGuard>(0, MAX_POWER_LIMIT_W, MAX_CORE_TEMP_C, MAX_MEM_TEMP_C);
    GPUSample s0 = guard_->assert_safe();
    if (s0.vram_used_mib > cfg_.idle_vram_abort_mib) {
        throw std::runtime_error(
            "GPU VRAM not idle before load: " + std::to_string(s0.vram_used_mib) + " MiB used");
    }

    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&s_main_, cudaStreamNonBlocking));
    ZL_CUDA_CHECK(cudaStreamCreateWithFlags(&s_moe_, cudaStreamNonBlocking));
    ZL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    ZL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
    ZL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_h2d_, cudaEventDisableTiming));

    cudaMemPool_t mp = nullptr;
    if (cudaDeviceGetDefaultMemPool(&mp, 0) == cudaSuccess && mp != nullptr) {
        uint64_t thr = UINT64_MAX;
        (void)cudaMemPoolSetAttribute(mp, cudaMemPoolAttrReleaseThreshold, &thr);
    }

    bool want_mtp = cfg_.load_mtp && cfg_.load_shortlist;
    model_ = std::make_unique<ZLBinModel>(ZLBinModel::load(cfg_.zlbin_path, cfg_.load_shortlist, want_mtp));
    model_->assert_zero_offload();

    ws_ = std::make_unique<k::PrefillWorkspace>(cfg_.prefill_chunk_size);
    const int n_slots_tot = cfg_.max_active_slots + 1;
    gdp_pool_ = std::make_unique<GDPSlotPool>(n_slots_tot, s_main_);
    scratch_gdp_slot_ = gdp_pool_->alloc_slot(s_main_); // strictly slot 0!

    // Pin 1st real session SSM slot (24 MiB, NOT scratch slot 0!) in 32 MiB L2 window (Trap #52)
    if (cfg_.use_l2_pin) {
        int pin_slot = (gdp_pool_->max_slots() > 1) ? 1 : 0;
        int64_t got = k::configure_l2_pinning(
            gdp_pool_->ssm_slot(pin_slot), GDPSlotPool::ssm_slot_bytes(), 32, s_main_);
        l2_pinned_bytes_ = (got > 0) ? got : 0;
    }

    // Allocate unified decode static scratch slab (Bmax = 8 + CompactMoeBuffers for K <= 64)
    auto add = [](std::size_t& off, std::size_t b) { off += align_up_256(b); };
    std::size_t tot = 0;
    const int B = kMaxB;
    const int max_cp = CompactMoeBuffers::kMaxPairs;
    const int max_ck = CompactMoeBuffers::kMaxK;

    add(tot, (std::size_t)max_cp * sizeof(int32_t));               // uniq_e
    add(tot, (std::size_t)max_cp * sizeof(int32_t));               // pair_start
    add(tot, (std::size_t)max_cp * sizeof(int32_t));               // pair_count
    add(tot, (std::size_t)max_cp * sizeof(int32_t));               // pair_tok
    add(tot, (std::size_t)max_cp * sizeof(float));                 // pair_wt
    add(tot, (std::size_t)max_ck * MOE_TOP_K * sizeof(int32_t));   // tok_pairs
    add(tot, 256);                                                 // n_uniq
    add(tot, (std::size_t)max_cp * MOE_HIDDEN_DIM * 2);            // h_pair

    add(tot, (std::size_t)B * WIDE_NUM_STREAMS * DIM * 2);
    add(tot, (std::size_t)B * DIM * 2); // x_norm
    add(tot, (std::size_t)B * DIM * 2); // sc_norm
    add(tot, (std::size_t)B * MOE_LATENT_DIM * 2); // x_lat
    add(tot, (std::size_t)B * MOE_LATENT_DIM * 2); // x_lat_rht
    add(tot, (std::size_t)B * MOE_LATENT_DIM * 2); // r_normed
    add(tot, (std::size_t)B * DIM * 2);            // routed
    add(tot, (std::size_t)B * GDP_Q_DIM * 2);
    add(tot, (std::size_t)B * GDP_K_DIM * 2);
    add(tot, (std::size_t)B * GDP_V_DIM_TOT * 2);
    add(tot, (std::size_t)B * GDP_O_DIM * 2); // g
    add(tot, (std::size_t)B * GDP_V_HEADS * 2); // d
    add(tot, (std::size_t)B * GDP_V_HEADS * GDP_HOUSEHOLDER * 2); // b
    add(tot, (std::size_t)B * GDP_O_DIM * 2); // o
    add(tot, (std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * 2); // dsa_q
    add(tot, (std::size_t)B * DSA_HEAD_DIM * 2); // dsa_k
    add(tot, (std::size_t)B * DSA_HEAD_DIM * 2); // dsa_v
    add(tot, (std::size_t)B * DIM * 2); // dsa_qn
    add(tot, (std::size_t)B * DSA_IDX_HEADS * DSA_IDX_DIM * 2); // dsa_qi
    add(tot, (std::size_t)B * DSA_IDX_DIM * 2); // dsa_ki
    add(tot, (std::size_t)B * DSA_IDX_HEADS * sizeof(float)); // dsa_wi_raw
    add(tot, (std::size_t)B * DSA_IDX_HEADS * DSA_IDX_DIM); // dsa_qif8
    add(tot, (std::size_t)B * DSA_IDX_HEADS * sizeof(float)); // dsa_wi
    add(tot, (std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * 2); // dsa_q_rot
    add(tot, (std::size_t)B * DSA_IDX_HEADS * DSA_IDX_DIM * 2); // dsa_qi_rot
    add(tot, (std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * 2); // dsa_ao
    add(tot, (std::size_t)B * MOE_HIDDEN_DIM * 2); // sh_h
    add(tot, (std::size_t)B * DENSE_FFN_DIM * 2); // dense_h
    add(tot, (std::size_t)B * VOCAB_SIZE * 2); // lm_out_bf16
    add(tot, (std::size_t)B * VOCAB_SIZE * sizeof(float)); // logits

    add(tot, (std::size_t)MOE_TOP_K * MOE_HIDDEN_DIM * 2); // moe_h1
    add(tot, (std::size_t)MOE_TOP_K * MOE_HIDDEN_DIM * 2); // moe_hrht1
    add(tot, (std::size_t)MOE_TOP_K * MOE_LATENT_DIM * sizeof(float)); // moe_y1
    add(tot, (std::size_t)B * MOE_TOP_K * sizeof(int32_t)); // ids_b10
    add(tot, (std::size_t)B * MOE_TOP_K * sizeof(float)); // wts_b10

    add(tot, (std::size_t)B * max_pages_seq_ * sizeof(int32_t)); // page_tables
    add(tot, (std::size_t)max_pages_seq_ * sizeof(int32_t));     // scratch_pt_row
    add(tot, (std::size_t)B * sizeof(int32_t)); // slot_ids
    add(tot, (std::size_t)B * sizeof(int64_t)); // tok
    add(tot, (std::size_t)B * sizeof(int32_t)); // pos
    add(tot, (std::size_t)B * sizeof(int32_t)); // seq_len
    if (cfg_.kv_mode == KVMode::ZL2) {
        add(tot, (std::size_t)B * max_pages_seq_ * sizeof(float));
        add(tot, (std::size_t)B * cfg_.p_coarse * sizeof(int32_t));
        add(tot, (std::size_t)B * cfg_.p_coarse * PAGE_TOKENS * sizeof(float));
        add(tot, (std::size_t)B * cfg_.p_coarse * sizeof(int32_t));
        add(tot, (std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float));
        add(tot, (std::size_t)B * DSA_Q_HEADS * sizeof(float));
        add(tot, (std::size_t)B * DSA_Q_HEADS * sizeof(float));
        add(tot, (std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float));
        add(tot, (std::size_t)B * DSA_Q_HEADS * sizeof(float));
        add(tot, (std::size_t)B * DSA_Q_HEADS * sizeof(float));
    } else {
        add(tot, (std::size_t)B * cfg_.max_ctx_tokens * sizeof(float));
    }
    add(tot, (std::size_t)B * DSA_TOPK * sizeof(int32_t));
    for (int cap : PAGE_CAP_BUCKETS) {
        if (cap * PAGE_TOKENS <= DSA_TOPK) {
            add(tot, (std::size_t)B * (cap * PAGE_TOKENS) * sizeof(int32_t));
        }
    }
    add(tot, (std::size_t)B * sizeof(float)); // temp
    add(tot, (std::size_t)B * sizeof(float)); // min_p
    add(tot, (std::size_t)B * sizeof(int64_t)); // seed
    add(tot, (std::size_t)B * sizeof(int64_t)); // next_tok
    add(tot, (std::size_t)cfg_.prefill_chunk_size * sizeof(int64_t)); // pf_toks
    add(tot, (std::size_t)VOCAB_SIZE * sizeof(float)); // pf_logits
    add(tot, (std::size_t)n_slots_tot * DIM * 2); // last_target_h_pool

    decode_slab_ = CudaSlab(tot);
    ZL_CUDA_CHECK(cudaMemsetAsync(decode_slab_.data(), 0, decode_slab_.size_bytes(), s_main_));
    cmoe_.uniq_e = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)max_cp * sizeof(int32_t)));
    cmoe_.pair_start = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)max_cp * sizeof(int32_t)));
    cmoe_.pair_count = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)max_cp * sizeof(int32_t)));
    cmoe_.pair_tok = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)max_cp * sizeof(int32_t)));
    cmoe_.pair_wt = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)max_cp * sizeof(float)));
    cmoe_.tok_pairs = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)max_ck * MOE_TOP_K * sizeof(int32_t)));
    cmoe_.n_uniq = static_cast<int32_t*>(decode_slab_.alloc_aligned(256));
    cmoe_.h_pair = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)max_cp * MOE_HIDDEN_DIM * 2));

    d_streams_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * WIDE_NUM_STREAMS * DIM * 2));
    d_x_norm_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DIM * 2));
    d_sc_norm_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DIM * 2));
    d_x_lat_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * MOE_LATENT_DIM * 2));
    d_x_lat_rht_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * MOE_LATENT_DIM * 2));
    d_r_normed_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * MOE_LATENT_DIM * 2));
    d_routed_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DIM * 2));
    d_gdp_q_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * GDP_Q_DIM * 2));
    d_gdp_k_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * GDP_K_DIM * 2));
    d_gdp_v_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * GDP_V_DIM_TOT * 2));
    d_gdp_g_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * GDP_O_DIM * 2));
    d_gdp_d_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * GDP_V_HEADS * 2));
    d_gdp_b_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * GDP_V_HEADS * GDP_HOUSEHOLDER * 2));
    d_gdp_o_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * GDP_O_DIM * 2));
    d_dsa_q_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_dsa_k_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_HEAD_DIM * 2));
    d_dsa_v_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_HEAD_DIM * 2));
    d_dsa_qn_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DIM * 2));
    d_dsa_qi_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_IDX_HEADS * DSA_IDX_DIM * 2));
    d_dsa_ki_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_IDX_DIM * 2));
    d_dsa_wi_raw_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_IDX_HEADS * sizeof(float)));
    d_dsa_qif8_ = static_cast<uint8_t*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_IDX_HEADS * DSA_IDX_DIM));
    d_dsa_wi_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_IDX_HEADS * sizeof(float)));
    d_dsa_q_rot_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_dsa_qi_rot_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_IDX_HEADS * DSA_IDX_DIM * 2));
    d_dsa_ao_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * 2));
    d_sh_h_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * MOE_HIDDEN_DIM * 2));
    d_dense_h_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * DENSE_FFN_DIM * 2));
    d_lm_out_bf16_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)B * VOCAB_SIZE * 2));
    d_logits_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * VOCAB_SIZE * sizeof(float)));

    d_moe_h1_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)MOE_TOP_K * MOE_HIDDEN_DIM * 2));
    d_moe_hrht1_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)MOE_TOP_K * MOE_HIDDEN_DIM * 2));
    d_moe_y1_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)MOE_TOP_K * MOE_LATENT_DIM * sizeof(float)));
    d_ids_b10_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * MOE_TOP_K * sizeof(int32_t)));
    d_wts_b10_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * MOE_TOP_K * sizeof(float)));

    d_page_tables_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * max_pages_seq_ * sizeof(int32_t)));
    d_scratch_pt_row_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)max_pages_seq_ * sizeof(int32_t)));
    d_slot_ids_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(int32_t)));
    d_tok_ = static_cast<int64_t*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(int64_t)));
    d_pos_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(int32_t)));
    d_seq_len_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(int32_t)));
    if (cfg_.kv_mode == KVMode::ZL2) {
        d_dsa_coarse_scores_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * max_pages_seq_ * sizeof(float)));
        d_dsa_coarse_pages_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * cfg_.p_coarse * sizeof(int32_t)));
        d_dsa_fine_scores_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * cfg_.p_coarse * PAGE_TOKENS * sizeof(float)));
        d_all_pages_pcoarse_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * cfg_.p_coarse * sizeof(int32_t)));
        d_dsa_o_fp8_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float)));
        d_dsa_m_fp8_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * sizeof(float)));
        d_dsa_l_fp8_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * sizeof(float)));
        d_dsa_o_rot_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * DSA_HEAD_DIM * sizeof(float)));
        d_dsa_m_zl2_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * sizeof(float)));
        d_dsa_l_zl2_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_Q_HEADS * sizeof(float)));

        std::vector<int32_t> hp((std::size_t)B * cfg_.p_coarse);
        for (int b = 0; b < B; ++b)
            for (int p = 0; p < cfg_.p_coarse; ++p) hp[(std::size_t)b * cfg_.p_coarse + p] = p;
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_all_pages_pcoarse_, hp.data(), hp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s_main_));
        ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
    } else {
        d_dsa_scores_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * cfg_.max_ctx_tokens * sizeof(float)));
    }
    d_dsa_topk_ = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * DSA_TOPK * sizeof(int32_t)));
    for (int cap : PAGE_CAP_BUCKETS) {
        int cl = cap * PAGE_TOKENS;
        if (cl <= DSA_TOPK) {
            int32_t* ptr = static_cast<int32_t*>(decode_slab_.alloc_aligned((std::size_t)B * cl * sizeof(int32_t)));
            std::vector<int32_t> hr((std::size_t)B * cl);
            for (int b = 0; b < B; ++b)
                for (int i = 0; i < cl; ++i) hr[(std::size_t)b * cl + i] = i;
            ZL_CUDA_CHECK(cudaMemcpyAsync(ptr, hr.data(), hr.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s_main_));
            ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
            d_idx_range_contig_[cl] = ptr;
        }
    }
    d_temp_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(float)));
    d_min_p_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(float)));
    d_seed_ = static_cast<int64_t*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(int64_t)));
    d_next_tok_ = static_cast<int64_t*>(decode_slab_.alloc_aligned((std::size_t)B * sizeof(int64_t)));
    d_pf_toks_ = static_cast<int64_t*>(decode_slab_.alloc_aligned((std::size_t)cfg_.prefill_chunk_size * sizeof(int64_t)));
    d_pf_logits_ = static_cast<float*>(decode_slab_.alloc_aligned((std::size_t)VOCAB_SIZE * sizeof(float)));
    d_last_target_h_pool_ = static_cast<__nv_bfloat16*>(decode_slab_.alloc_aligned((std::size_t)n_slots_tot * DIM * 2));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));

    // Pinned host staging buffers
    h_pt_buf_ = PinnedBytes((std::size_t)B * max_pages_seq_ * sizeof(int32_t));
    h_scratch_pt_row_ = PinnedBytes((std::size_t)max_pages_seq_ * sizeof(int32_t));
    h_slots_ = PinnedBytes((std::size_t)B * sizeof(int32_t));
    h_toks_ = PinnedBytes((std::size_t)B * sizeof(int64_t));
    h_pos_ = PinnedBytes((std::size_t)B * sizeof(int32_t));
    h_temp_ = PinnedBytes((std::size_t)B * sizeof(float));
    h_minp_ = PinnedBytes((std::size_t)B * sizeof(float));
    h_seed_ = PinnedBytes((std::size_t)B * sizeof(int64_t));
    h_next_tok_ = PinnedBytes((std::size_t)B * sizeof(int64_t));
    h_pf_toks_ = PinnedBytes((std::size_t)cfg_.prefill_chunk_size * sizeof(int64_t));

    // Initialize optional MTPDrafter before auto-sizing PagedDSAPool
    if (model_->has_mtp() && model_->has_shortlist()) {
        mtp_ = std::make_unique<MTPDrafter>(*this, n_slots_tot, W_MTP_DEFAULT, cfg_.mtp_vocab_limit);
    }

    // Auto-size PagedDSAPool from free VRAM (or honor explicit max_pages)
    int max_pages = cfg_.max_pages;
    if (max_pages <= 0) {
        std::size_t free_b = 0, total_b = 0;
        ZL_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double free_mib = static_cast<double>(free_b) / 1048576.0;
        if (cfg_.kv_mode == KVMode::ZL2) {
            double budget_mib = std::max(400.0, free_mib - 900.0);
            int est = static_cast<int>((budget_mib * 1048576.0) / static_cast<double>(ZL2_PAGE_BYTES_8L));
            int cap_p = std::min(33024, ((max_pages_seq_ + 128 + 63) / 64) * 64);
            max_pages = std::max(2048, std::min(cap_p, (est / 64) * 64));
        } else {
            double budget_mib = std::max(700.0, free_mib - 950.0);
            int est = static_cast<int>((budget_mib * 1048576.0) / static_cast<double>(FP8_PAGE_BYTES_8L));
            int cap_p = std::min(3328, ((max_pages_seq_ + 128 + 63) / 64) * 64);
            max_pages = std::max(2048, std::min(cap_p, (est / 64) * 64));
        }
    }
    dsa_pool_ = std::make_unique<PagedDSAPool>(cfg_.kv_mode, max_pages, n_slots_tot, s_main_);
    scratch_dsa_page_ = dsa_pool_->alloc_pages("__engine_scratch__", 1)[0];
    std::fill_n(h_scratch_pt_row_.as<int32_t>(), max_pages_seq_, scratch_dsa_page_);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        d_scratch_pt_row_, h_scratch_pt_row_.data(),
        (std::size_t)max_pages_seq_ * sizeof(int32_t), cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));

    swapper_ = std::make_unique<SerializedDDR4Swapper>(cfg_.min_host_avail_gib);
    prefix_cache_ = std::make_unique<PrefixCache>(*dsa_pool_, cfg_.max_host_gdp_gib);
    repo_suffix_ = std::make_unique<RepoSuffixStore>();
    if (!cfg_.vocab_pieces_path.empty()) {
        auto jv = std::make_unique<JsonVocabTables>();
        if (jv->load_from_file(cfg_.vocab_pieces_path)) {
            std::fprintf(stderr, "[Engine] JsonVocabTables loaded from %s\n", cfg_.vocab_pieces_path.c_str());
            json_vocab_ = std::move(jv);
        } else {
            std::fprintf(stderr, "[Engine] JsonVocabTables failed to load %s\n", cfg_.vocab_pieces_path.c_str());
        }
    }

    if (!cfg_.tier3_dir.empty()) {
        Tier3Config tc;
        tc.dir = cfg_.tier3_dir;
        tc.slab_bytes = static_cast<std::size_t>(std::max(1, cfg_.tier3_slab_gb)) * 1024ULL * 1024ULL * 1024ULL;
        tc.min_checkpoint_tokens = std::max(PAGE_TOKENS, cfg_.tier3_min_tokens);
        Tier3Identity tid;
        tid.weights_blake3 = compute_model_weights_blake3(*model_);
        tid.quant_spec = "zerolattice_v2_2.177bpw";
        tid.kv_codec_ver = (cfg_.kv_mode == KVMode::ZL2) ? "zl2_gaussvq8z_v1" : "fp8_v1";
        tid.tokenizer_sha256 = cfg_.tokenizer_sha256;
        try {
            tier3_ = std::make_unique<Tier3SlabStore>(std::move(tc), std::move(tid));
            std::fprintf(stderr,
                "[Engine] Tier3SlabStore ready dir=%s slab=%d GiB hugetlb=%d lmdb_open=%.2f ms\n",
                tier3_->dir().c_str(), cfg_.tier3_slab_gb,
                tier3_->is_hugetlb() ? 1 : 0, tier3_->metrics().lmdb_open_ms);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Engine] Tier3SlabStore disabled: %s\n", e.what());
            tier3_.reset();
        }
    }

    if (cfg_.enable_speculative && model_->has_shortlist()) {
        spec_ = std::make_unique<SpeculativeDecoder>(
            *this, mtp_.get(), cfg_.max_verify_k, cfg_.max_tree_k, cfg_.mtp_vocab_limit, false);
    }
}

Engine::~Engine() {
    clear_graphs();
    spec_.reset();
    mtp_.reset();
    tier3_.reset();
    json_vocab_.reset();
    repo_suffix_.reset();
    if (l2_pinned_bytes_ > 0 && s_main_) {
        k::reset_l2_pinning(s_main_);
        l2_pinned_bytes_ = 0;
    }
    if (ev_pf_h2d_) cudaEventDestroy(ev_pf_h2d_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (s_moe_) cudaStreamDestroy(s_moe_);
    if (s_main_) cudaStreamDestroy(s_main_);
}

void Engine::clear_graphs() {
    if (s_main_) cudaStreamSynchronize(s_main_);
    if (s_moe_) cudaStreamSynchronize(s_moe_);
    for (auto& kv : graphs_) {
        cudaGraphExecDestroy(kv.second.second);
        cudaGraphDestroy(kv.second.first);
    }
    graphs_.clear();
    if (mtp_) mtp_->clear_graphs();
    if (spec_) spec_->clear_graphs();
}

void Engine::set_use_pdl(bool on) {
    clear_graphs();
    cfg_.use_pdl = on;
    k::set_pdl_enabled(on);
}

void Engine::set_use_2stream_decode(bool on) {
    clear_graphs();
    cfg_.use_2stream_decode = on;
}

void Engine::set_use_stream_l2(bool on) {
    clear_graphs();
    cfg_.use_stream_l2 = on;
}

void Engine::set_gdp_1tok_vsplits(int vs) {
    if (vs != 0 && vs != 1 && vs != 4 && vs != 8) {
        throw std::invalid_argument("Engine::set_gdp_1tok_vsplits requires 0 (auto), 1, 4, or 8");
    }
    clear_graphs();
    cfg_.gdp_1tok_vsplits = vs;
    k::set_gdp_1tok_vsplits(vs == 0 ? 1 : vs);
}

void Engine::set_use_l2_pin(bool on) {
    clear_graphs();
    cfg_.use_l2_pin = on;
    if (on) {
        int pin_slot = (gdp_pool_->max_slots() > 1) ? 1 : 0;
        int64_t got = k::configure_l2_pinning(
            gdp_pool_->ssm_slot(pin_slot), GDPSlotPool::ssm_slot_bytes(), 32, s_main_);
        l2_pinned_bytes_ = (got > 0) ? got : 0;
    } else {
        k::reset_l2_pinning(s_main_);
        l2_pinned_bytes_ = 0;
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
}

void Engine::set_use_lm_shortlist(bool on) {
    clear_graphs();
    cfg_.use_lm_shortlist = on;
}

const int32_t* Engine::idx_range_contig_ptr(int cap_len) const {
    auto it = d_idx_range_contig_.find(cap_len);
    return (it == d_idx_range_contig_.end()) ? nullptr : it->second;
}

int Engine::pick_page_cap(int max_tokens_needed) const {
    int need_p = (max_tokens_needed + PAGE_TOKENS - 1) / PAGE_TOKENS;
    for (int cap : PAGE_CAP_BUCKETS) {
        if (need_p <= cap) return std::min(cap, max_pages_seq_);
    }
    return max_pages_seq_;
}

void Engine::sync_main() const {
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
}

SessionState& Engine::create_session(const std::string& session_id, const std::string& project_id) {
    if (sessions_.find(session_id) != sessions_.end()) {
        throw std::invalid_argument("Duplicate session_id: " + session_id);
    }
    int slot = gdp_pool_->alloc_slot(s_main_);
    if (cfg_.kv_mode == KVMode::ZL2) dsa_pool_->reset_hot_slot(slot, s_main_);
    if (mtp_) mtp_->reset_slot(slot);
    SessionState sess;
    sess.session_id = session_id;
    sess.project_id = project_id;
    sess.session_uid = next_session_uid_++;
    sess.gdp_slot = slot;
    sess.d_last_target_h = last_target_h_slot(slot);
    sess.last_touch_s = now_monotonic_s();
    auto [it, _] = sessions_.insert_or_assign(session_id, std::move(sess));
    return it->second;
}

SessionState* Engine::get_session(const std::string& session_id) {
    auto it = sessions_.find(session_id);
    return (it == sessions_.end()) ? nullptr : &it->second;
}

void Engine::destroy_session(const std::string& session_id) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return;
    if (s_main_) ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
    SessionState& sess = it->second;
    if (!sess.page_ids.empty()) {
        dsa_pool_->release_pages(sess.page_ids);
        sess.page_ids.clear();
    }
    if (sess.gdp_slot >= 0) {
        if (cfg_.kv_mode == KVMode::ZL2) dsa_pool_->reset_hot_slot(sess.gdp_slot, s_main_);
        if (mtp_) mtp_->reset_slot(sess.gdp_slot);
        gdp_pool_->free_slot(sess.gdp_slot);
        sess.gdp_slot = -1;
    }
    sess.swapped_dsa.reset();
    sess.swapped_gdp.reset();
    sessions_.erase(it);
}

void Engine::prefill_chunk(
    SessionState& session,
    const int64_t* token_ids, int T_tot,
    bool keep_last_logits,
    float* host_logits_out,
    k::PrefillTimings* timings_opt,
    bool sync_after
) {
    if (T_tot <= 0) return;
    for (int i = 0; i < T_tot; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= VOCAB_SIZE) {
            throw std::invalid_argument("prefill_chunk token ID out of range [0, VOCAB_SIZE)");
        }
    }
    if (session.is_swapped) {
        swapper_->swap_in_session(session, *dsa_pool_, *gdp_pool_);
        session.d_last_target_h = last_target_h_slot(session.gdp_slot);
        session.has_last_target_h = false;
        if (mtp_) mtp_->reset_slot(session.gdp_slot);
    }
    ZL_CHECK(session.gdp_slot >= 0, "prefill_chunk session has no GDP slot");
    if (session.seq_len + T_tot > cfg_.max_ctx_tokens) {
        throw std::invalid_argument(
            "prefill_chunk exceeds max_ctx_tokens=" + std::to_string(cfg_.max_ctx_tokens));
    }
    if (session.seq_len > 0 && (session.seq_len % PAGE_TOKENS != 0)) {
        if (!dsa_pool_->can_alloc(session.project_id, 1)) {
            prefix_cache_->evict_lru_for_pages(session.project_id, 1);
        }
        dsa_pool_->copy_on_write_tail(session, s_main_);
    }
    {
        int need_p = std::max(0, SessionState::n_pages_needed(session.seq_len + T_tot) -
                                     static_cast<int>(session.page_ids.size()));
        if (need_p > 0 && !dsa_pool_->can_alloc(session.project_id, need_p)) {
            prefix_cache_->evict_lru_for_pages(session.project_id, need_p);
        }
    }
    dsa_pool_->ensure_session_pages(session, session.seq_len + T_tot);

    // Upload session page table into d_page_tables_[0]
    if (pf_h2d_pending_) {
        ZL_CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d_));
        pf_h2d_pending_ = false;
    }
    std::size_t n_p = session.page_ids.size();
    std::memcpy(h_pt_buf_.as<int32_t>(), session.page_ids.data(), n_p * sizeof(int32_t));
    if (n_p < (std::size_t)max_pages_seq_) {
        std::fill_n(h_pt_buf_.as<int32_t>() + n_p, max_pages_seq_ - n_p, scratch_dsa_page_);
    }
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        d_page_tables_, h_pt_buf_.data(),
        (std::size_t)max_pages_seq_ * sizeof(int32_t), cudaMemcpyHostToDevice, s_main_));
    has_last_pt_sig_ = false;

    const auto views = dsa_pool_->prefill_views();
    const int chunk = cfg_.prefill_chunk_size;
    const int slot = session.gdp_slot;

    for (int s0 = 0; s0 < T_tot; s0 += chunk) {
        int s1 = std::min(T_tot, s0 + chunk);
        int T = s1 - s0;
        int start_pos = session.seq_len;
        bool is_last = (s1 == T_tot);
        bool need_mtp_h = (mtp_ != nullptr) && ((T_tot - s1) < mtp_->w_mtp());

        if (pf_h2d_pending_) {
            ZL_CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d_));
            pf_h2d_pending_ = false;
        }
        std::memcpy(h_pf_toks_.data(), token_ids + s0, (std::size_t)T * sizeof(int64_t));
        ZL_CUDA_CHECK(cudaMemcpyAsync(
            d_pf_toks_, h_pf_toks_.data(), (std::size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, s_main_));
        ZL_CUDA_CHECK(cudaEventRecord(ev_pf_h2d_, s_main_));
        pf_h2d_pending_ = true;

        k::prefill_40blocks_run(
            model_->weights(), d_pf_toks_, T, slot, slot,
            gdp_pool_->conv_ptr(), gdp_pool_->ssm_ptr(),
            d_page_tables_, start_pos, views, *ws_,
            cfg_.use_2stream_prefill, cfg_.prefill_moe_ntile, true,
            (keep_last_logits && is_last), d_pf_logits_,
            s_main_, timings_opt,
            need_mtp_h ? ws_->mx_in : nullptr);

        session.seq_len += T;
        if (need_mtp_h) {
            if (session.has_last_target_h) {
                mtp_->prefill_kv_tail(slot, d_pf_toks_, session.d_last_target_h, 1);
            }
            if (T > 1) {
                mtp_->prefill_kv_tail(slot, d_pf_toks_ + 1, ws_->mx_in, T - 1);
            }
            ZL_CUDA_CHECK(cudaMemcpyAsync(
                session.d_last_target_h, ws_->mx_in + (std::size_t)(T - 1) * DIM,
                (std::size_t)DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s_main_));
            session.has_last_target_h = true;
        } else {
            session.has_last_target_h = false;
        }
    }
    if (keep_last_logits && host_logits_out != nullptr) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(
            host_logits_out, d_pf_logits_, (std::size_t)VOCAB_SIZE * sizeof(float),
            cudaMemcpyDeviceToHost, s_main_));
    }
    if (sync_after || (keep_last_logits && host_logits_out != nullptr)) {
        ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
        pf_h2d_pending_ = false;
    }
    session.last_touch_s = now_monotonic_s();
}

void Engine::run_moe_batched(const BlockWeights& bw, const __nv_bfloat16* x_lat, int B) {
    const auto& mw = model_->weights();
    const int mode = static_cast<int>(bw.expert_mode);
    const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);
    const auto* rn = static_cast<const __nv_bfloat16*>(bw.routed_expert_norm);
    if (B == 1) {
        k::moe_b1_unified(
            x_lat, d_x_lat_rht_, d_ids_b10_, d_wts_b10_,
            bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
            mw.gvq256_i8, mw.gvq256_sc,
            bw.mx_w1.weight, bw.mx_w1.scales,
            bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
            bw.mx_w2.weight, bw.mx_w2.scales,
            bw.is_vip, bw.local_id, rht_t, rn,
            d_moe_h1_, d_moe_hrht1_, d_moe_y1_, d_r_normed_, mode, s_moe_);
        return;
    }
    int max_u = std::min(B * MOE_TOP_K, 320);
    k::moe_compact_unified(
        x_lat, d_x_lat_rht_, d_ids_b10_, d_wts_b10_,
        cmoe_.uniq_e, cmoe_.pair_start, cmoe_.pair_count,
        cmoe_.pair_tok, cmoe_.pair_wt, cmoe_.tok_pairs, cmoe_.n_uniq,
        bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
        mw.gvq256_i8, mw.gvq256_sc,
        bw.mx_w1.weight, bw.mx_w1.scales,
        bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
        bw.mx_w2.weight, bw.mx_w2.scales,
        bw.is_vip, bw.local_id, rht_t, rn,
        cmoe_.h_pair, d_r_normed_, B, mode, max_u, s_moe_);
}

void Engine::dsa_step_zl2_paged(int bi, const BlockWeights& bw, const __nv_bfloat16* hn, int B, int page_cap) {
    const auto& mw = model_->weights();
    const int li_d = bw.spec.mixer_li;
    const int cap_len = page_cap * PAGE_TOKENS;
    const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);

    k::dsa_qkv_fp8(
        hn, bw.dsa_wq.weight_fp8, bw.dsa_wq.row_scale,
        bw.dsa_wk.weight_fp8, bw.dsa_wk.row_scale,
        bw.dsa_wv.weight_fp8, bw.dsa_wv.row_scale,
        d_dsa_q_, d_dsa_k_, d_dsa_v_, B, s_main_);
    k::dsa_idx_proj(
        hn, static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_w), static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_b),
        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wq_b), static_cast<const __nv_bfloat16*>(bw.dsa_idx_wk),
        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wproj),
        static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_w), static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_b),
        bw.dsa_idx_scale, DSA_IDX_NORM_EPS, d_dsa_qn_, d_dsa_qi_, d_dsa_ki_, d_dsa_wi_raw_, B, s_main_);
    k::dsa_kv_idx_quant_append(
        nullptr, nullptr, d_dsa_qi_, d_dsa_ki_, d_dsa_wi_raw_, d_dsa_qif8_, d_dsa_wi_,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, B, max_pages_seq_, false, s_main_);
    k::zl2_quant_append_1tok(
        d_dsa_k_, d_dsa_v_, d_dsa_ki_, rht_t, mw.gvq256_f32, mw.gvq256_n2,
        dsa_pool_->k_code(li_d), dsa_pool_->k_sc(li_d),
        dsa_pool_->v_code(li_d), dsa_pool_->v_sc(li_d),
        dsa_pool_->ik_code(li_d), dsa_pool_->ik_sc(li_d),
        dsa_pool_->box_kmin(li_d), dsa_pool_->box_kmax(li_d),
        dsa_pool_->hot_kf8(), dsa_pool_->hot_ks(),
        dsa_pool_->hot_vf8(), dsa_pool_->hot_vs(), dsa_pool_->hot_lp(),
        d_page_tables_, d_slot_ids_, d_pos_,
        B, max_pages_seq_, li_d, NUM_DSA_LAYERS, true, s_main_);

    k::zl2_fwht_q(
        d_dsa_q_, (cap_len <= DSA_TOPK) ? nullptr : d_dsa_qif8_,
        rht_t, d_dsa_q_rot_, (cap_len <= DSA_TOPK) ? nullptr : d_dsa_qi_rot_, B, s_main_);

    const int32_t* tk = nullptr;
    int k_sel = cap_len;
    if (cap_len <= DSA_TOPK) {
        tk = idx_range_contig_ptr(cap_len);
        ZL_CHECK(tk != nullptr, "missing contiguous idx_range for ZL2 cap_len");
    } else {
        const int32_t* cp_use = nullptr;
        if (page_cap <= cfg_.p_coarse) {
            cp_use = d_all_pages_pcoarse_;
        } else {
            k::zl2_box_coarse_batched(
                d_dsa_qi_rot_, d_dsa_wi_,
                dsa_pool_->box_kmin(li_d), dsa_pool_->box_kmax(li_d),
                d_page_tables_, d_seq_len_, d_dsa_coarse_scores_,
                B, max_pages_seq_, page_cap, false, s_main_);
            k::fast_topk(d_dsa_coarse_scores_, d_dsa_coarse_pages_, B, page_cap, cfg_.p_coarse, nullptr, 0, s_main_);
            cp_use = d_dsa_coarse_pages_;
        }
        k::zl2_fine_score_batched(
            d_dsa_qi_rot_, d_dsa_wi_,
            dsa_pool_->ik_code(li_d), dsa_pool_->ik_sc(li_d),
            mw.gvq256_i8, mw.gvq256_sc,
            d_page_tables_, cp_use, d_seq_len_, d_dsa_fine_scores_,
            B, max_pages_seq_, cfg_.p_coarse, false, s_main_);
        k::fast_topk(d_dsa_fine_scores_, d_dsa_topk_, B, cfg_.p_coarse * PAGE_TOKENS, DSA_TOPK, cp_use, cfg_.p_coarse, s_main_);
        tk = d_dsa_topk_;
        k_sel = DSA_TOPK;
    }

    k::zl2_decode_hot_fp8_lse(
        d_dsa_q_, dsa_pool_->hot_kf8(), dsa_pool_->hot_ks(),
        dsa_pool_->hot_vf8(), dsa_pool_->hot_vs(), dsa_pool_->hot_lp(),
        d_slot_ids_, d_seq_len_, d_dsa_o_fp8_, d_dsa_m_fp8_, d_dsa_l_fp8_,
        B, li_d, NUM_DSA_LAYERS, static_cast<float>(dsa_sm_scale_log2_), s_main_);
    k::zl2_decode_rotated_lse(
        d_dsa_q_rot_, dsa_pool_->k_code(li_d), dsa_pool_->k_sc(li_d),
        dsa_pool_->v_code(li_d), dsa_pool_->v_sc(li_d),
        mw.gvq256_i8, mw.gvq256_sc,
        d_page_tables_, tk, dsa_pool_->hot_lp(),
        d_slot_ids_, d_seq_len_, d_dsa_o_rot_, d_dsa_m_zl2_, d_dsa_l_zl2_,
        B, max_pages_seq_, k_sel, static_cast<float>(dsa_sm_scale_log2_), true, s_main_);
    k::zl2_fwht_merge(
        d_dsa_o_fp8_, d_dsa_m_fp8_, d_dsa_l_fp8_,
        d_dsa_o_rot_, d_dsa_m_zl2_, d_dsa_l_zl2_,
        rht_t, d_dsa_ao_, B, s_main_);
}

void Engine::dsa_step_paged(int bi, const BlockWeights& bw, const __nv_bfloat16* hn, int B, int page_cap) {
    if (cfg_.kv_mode == KVMode::ZL2) {
        dsa_step_zl2_paged(bi, bw, hn, B, page_cap);
        return;
    }
    const int li_d = bw.spec.mixer_li;
    const int cap_len = page_cap * PAGE_TOKENS;

    k::dsa_qkv_fp8(
        hn, bw.dsa_wq.weight_fp8, bw.dsa_wq.row_scale,
        bw.dsa_wk.weight_fp8, bw.dsa_wk.row_scale,
        bw.dsa_wv.weight_fp8, bw.dsa_wv.row_scale,
        d_dsa_q_, d_dsa_k_, d_dsa_v_, B, s_main_);
    k::dsa_idx_proj(
        hn, static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_w), static_cast<const __nv_bfloat16*>(bw.dsa_q_in_ln_b),
        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wq_b), static_cast<const __nv_bfloat16*>(bw.dsa_idx_wk),
        static_cast<const __nv_bfloat16*>(bw.dsa_idx_wproj),
        static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_w), static_cast<const __nv_bfloat16*>(bw.dsa_k_ln_b),
        bw.dsa_idx_scale, DSA_IDX_NORM_EPS, d_dsa_qn_, d_dsa_qi_, d_dsa_ki_, d_dsa_wi_raw_, B, s_main_);
    k::dsa_kv_idx_quant_append(
        d_dsa_k_, d_dsa_v_, d_dsa_qi_, d_dsa_ki_, d_dsa_wi_raw_, d_dsa_qif8_, d_dsa_wi_,
        dsa_pool_->kf8(li_d), dsa_pool_->ks(li_d),
        dsa_pool_->vf8(li_d), dsa_pool_->vs(li_d),
        dsa_pool_->idx_kf8(li_d), dsa_pool_->idx_ks(li_d),
        d_page_tables_, d_pos_, B, max_pages_seq_, true, s_main_);

    const int32_t* tk = nullptr;
    int k_sel = cap_len;
    if (cap_len <= DSA_TOPK) {
        tk = idx_range_contig_ptr(cap_len);
        ZL_CHECK(tk != nullptr, "missing contiguous idx_range for FP8 cap_len");
    } else {
        k::dsa_fp8_indexer_score_batched(
            d_dsa_qif8_, d_dsa_wi_, dsa_pool_->idx_kf8(li_d), dsa_pool_->idx_ks(li_d),
            d_page_tables_, d_seq_len_, d_dsa_scores_, B, max_pages_seq_, cap_len, false, s_main_);
        k::fast_topk(d_dsa_scores_, d_dsa_topk_, B, cap_len, DSA_TOPK, nullptr, 0, s_main_);
        tk = d_dsa_topk_;
        k_sel = DSA_TOPK;
    }
    k::dsa_sparse_mqa_fast(
        d_dsa_q_, dsa_pool_->kf8(li_d), dsa_pool_->ks(li_d),
        dsa_pool_->vf8(li_d), dsa_pool_->vs(li_d),
        d_page_tables_, tk, d_seq_len_, d_dsa_ao_,
        B, max_pages_seq_, k_sel, static_cast<float>(dsa_sm_scale_log2_), s_main_);
}

void Engine::step_fn_batched(int B, int page_cap) {
    const auto& mw = model_->weights();
    const bool sl2 = cfg_.use_stream_l2;
    const bool use_2s = cfg_.use_2stream_decode;
    const auto* rht_t = static_cast<const __nv_bfloat16*>(mw.rht_128_t_bf16);

    k::decode_pre_seqlen(d_pos_, d_seq_len_, B, s_main_);
    k::embed_fp8_lookup(d_tok_, mw.embed_fp8, static_cast<const __half*>(mw.embed_row_scale),
                        d_streams_, B, true, s_main_);

    for (int bi = 0; bi < NUM_BLOCKS; ++bi) {
        const BlockWeights& bw = mw.blocks[bi];
        const BlockSpec& sp = bw.spec;
        if (sp.is_moe()) {
            const bool need_rht = (bw.expert_mode != ExpertMode::MXFP4_FULL);
            if (use_2s) {
                k::wide_read_norm_pair(
                    d_streams_,
                    bw.shortcut_read_logit, static_cast<const __nv_bfloat16*>(bw.shortcut_norm), d_sc_norm_,
                    bw.attn_read_logit, static_cast<const __nv_bfloat16*>(bw.attn_norm), d_x_norm_,
                    B, s_main_);
                ZL_CUDA_CHECK(cudaEventRecord(ev_fork_, s_main_));
                ZL_CUDA_CHECK(cudaStreamWaitEvent(s_moe_, ev_fork_, 0));
                k::router_down_fwht(
                    d_streams_, bw.shortcut_read_logit, static_cast<const __nv_bfloat16*>(bw.shortcut_norm),
                    static_cast<const __nv_bfloat16*>(bw.gate), bw.router_biases,
                    bw.r_down.weight_fp8, bw.r_down.row_scale, rht_t,
                    d_sc_norm_, d_ids_b10_, d_wts_b10_, d_x_lat_, d_x_lat_rht_,
                    B, need_rht, sl2, true, s_moe_);
                run_moe_batched(bw, d_x_lat_, B);
                k::fp8_gemv(d_r_normed_, bw.r_up.weight_fp8, bw.r_up.row_scale, d_routed_,
                            B, DIM, MOE_LATENT_DIM, 0, sl2, nullptr, false, nullptr, nullptr, true, s_moe_);
                ZL_CUDA_CHECK(cudaEventRecord(ev_join_, s_moe_));
            } else {
                k::router_down_fwht(
                    d_streams_, bw.shortcut_read_logit, static_cast<const __nv_bfloat16*>(bw.shortcut_norm),
                    static_cast<const __nv_bfloat16*>(bw.gate), bw.router_biases,
                    bw.r_down.weight_fp8, bw.r_down.row_scale, rht_t,
                    d_sc_norm_, d_ids_b10_, d_wts_b10_, d_x_lat_, d_x_lat_rht_,
                    B, need_rht, sl2, false, s_main_);
                // Run MoE on s_main_ when 1-stream!
                const int mode = static_cast<int>(bw.expert_mode);
                const auto* rn = static_cast<const __nv_bfloat16*>(bw.routed_expert_norm);
                if (B == 1) {
                    k::moe_b1_unified(
                        d_x_lat_, d_x_lat_rht_, d_ids_b10_, d_wts_b10_,
                        bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
                        mw.gvq256_i8, mw.gvq256_sc,
                        bw.mx_w1.weight, bw.mx_w1.scales,
                        bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
                        bw.mx_w2.weight, bw.mx_w2.scales,
                        bw.is_vip, bw.local_id, rht_t, rn,
                        d_moe_h1_, d_moe_hrht1_, d_moe_y1_, d_r_normed_, mode, s_main_);
                } else {
                    k::moe_compact_unified(
                        d_x_lat_, d_x_lat_rht_, d_ids_b10_, d_wts_b10_,
                        cmoe_.uniq_e, cmoe_.pair_start, cmoe_.pair_count,
                        cmoe_.pair_tok, cmoe_.pair_wt, cmoe_.tok_pairs, cmoe_.n_uniq,
                        bw.w1_b.payload, bw.w1_b.scales, bw.w1_b.global_scales,
                        mw.gvq256_i8, mw.gvq256_sc,
                        bw.mx_w1.weight, bw.mx_w1.scales,
                        bw.w2_b.payload, bw.w2_b.scales, bw.w2_b.global_scales,
                        bw.mx_w2.weight, bw.mx_w2.scales,
                        bw.is_vip, bw.local_id, rht_t, rn,
                        cmoe_.h_pair, d_r_normed_, B, mode, std::min(B * MOE_TOP_K, 320), s_main_);
                }
                k::fp8_gemv(d_r_normed_, bw.r_up.weight_fp8, bw.r_up.row_scale, d_routed_,
                            B, DIM, MOE_LATENT_DIM, 0, sl2, nullptr, false, nullptr, nullptr, false, s_main_);
                k::wide_read_norm(d_streams_, bw.attn_read_logit,
                                  static_cast<const __nv_bfloat16*>(bw.attn_norm), d_x_norm_, B, DIM, s_main_);
            }
        } else {
            k::wide_read_norm(d_streams_, bw.attn_read_logit,
                              static_cast<const __nv_bfloat16*>(bw.attn_norm), d_x_norm_, B, DIM, s_main_);
        }

        if (sp.is_gdp()) {
            k::gdp_qkvg_db_fused(
                d_x_norm_,
                bw.gdp_wq.payload, bw.gdp_wq.scales, bw.gdp_wq.global_scales,
                bw.gdp_wk.payload, bw.gdp_wk.scales, bw.gdp_wk.global_scales,
                bw.gdp_wv.payload, bw.gdp_wv.scales, bw.gdp_wv.global_scales,
                bw.gdp_wo_gate.payload, bw.gdp_wo_gate.scales, bw.gdp_wo_gate.global_scales,
                static_cast<const __nv_bfloat16*>(bw.gdp_w_decay),
                static_cast<const __nv_bfloat16*>(bw.gdp_w_beta),
                d_gdp_q_, d_gdp_k_, d_gdp_v_, d_gdp_g_, d_gdp_d_, d_gdp_b_, B, s_main_);
            {
                int use_vs = (cfg_.gdp_1tok_vsplits == 0)
                                 ? ((!sp.is_moe() && B == 1) ? 8 : (B >= 4 ? 4 : 1))
                                 : cfg_.gdp_1tok_vsplits;
                k::set_gdp_1tok_vsplits(use_vs);
                k::gdp_1tok(
                    d_gdp_q_, d_gdp_k_, d_gdp_v_, d_gdp_d_, d_gdp_b_, d_gdp_g_,
                    gdp_pool_->conv_ptr(), gdp_pool_->ssm_ptr(), d_slot_ids_,
                    static_cast<const __nv_bfloat16*>(bw.gdp_conv_w),
                    bw.gdp_a_log, bw.gdp_dt_bias,
                    static_cast<const __nv_bfloat16*>(bw.gdp_o_norm),
                    d_gdp_o_, B, sp.mixer_li, NUM_GDP_LAYERS, s_main_);
            }
            k::nvfp4_gemv(
                d_gdp_o_, bw.gdp_wo.payload, bw.gdp_wo.scales, bw.gdp_wo.global_scales,
                d_streams_, B, bw.gdp_wo.out_features, bw.gdp_wo.in_features,
                sl2, true, bw.attn_write_logit, bw.attn_ret_logit,
                0, nullptr, bw.gdp_wo.ch_scale, s_main_);
        } else {
            dsa_step_paged(bi, bw, d_x_norm_, B, page_cap);
            k::fp8_gemv(
                d_dsa_ao_, bw.dsa_wo.weight_fp8, bw.dsa_wo.row_scale,
                d_streams_, B, bw.dsa_wo.out_features, bw.dsa_wo.in_features,
                0, sl2, nullptr, true, bw.attn_write_logit, bw.attn_ret_logit, false, s_main_);
        }

        if (sp.is_moe() || sp.is_dense()) {
            k::wide_read_norm(d_streams_, bw.ffn_read_logit,
                              static_cast<const __nv_bfloat16*>(bw.ffn_norm), d_x_norm_, B, DIM, s_main_);
            if (sp.is_moe()) {
                k::nvfp4_gemv(
                    d_x_norm_, bw.shared_w1.payload, bw.shared_w1.scales, bw.shared_w1.global_scales,
                    d_sh_h_, B, bw.shared_w1.out_features, bw.shared_w1.in_features,
                    sl2, false, nullptr, nullptr, 1, nullptr, bw.shared_w1.ch_scale, s_main_);
                if (use_2s) ZL_CUDA_CHECK(cudaStreamWaitEvent(s_main_, ev_join_, 0));
                k::fp8_gemv(
                    d_sh_h_, bw.shared_w2.weight_fp8, bw.shared_w2.row_scale,
                    d_streams_, B, bw.shared_w2.out_features, bw.shared_w2.in_features,
                    0, sl2, d_routed_, true, bw.ffn_write_logit, bw.ffn_ret_logit, false, s_main_);
            } else {
                k::nvfp4_gemv(
                    d_x_norm_, bw.dense_w1.payload, bw.dense_w1.scales, bw.dense_w1.global_scales,
                    d_dense_h_, B, bw.dense_w1.out_features, bw.dense_w1.in_features,
                    sl2, false, nullptr, nullptr, 1, nullptr, bw.dense_w1.ch_scale, s_main_);
                k::nvfp4_gemv(
                    d_dense_h_, bw.dense_w2.payload, bw.dense_w2.scales, bw.dense_w2.global_scales,
                    d_streams_, B, bw.dense_w2.out_features, bw.dense_w2.in_features,
                    sl2, true, bw.ffn_write_logit, bw.ffn_ret_logit, 0, nullptr, bw.dense_w2.ch_scale, s_main_);
            }
        }
    }

    k::wide_read_norm(d_streams_, mw.final_read_logit,
                      static_cast<const __nv_bfloat16*>(mw.final_norm), d_x_norm_, B, DIM, s_main_);
    if (cfg_.use_lm_shortlist && model_->has_shortlist() && B <= 8) {
        const auto& sl = mw.shortlist;
        k::lm_head_shortlist_exact(
            d_x_norm_, sl.nv_pay, sl.nv_sc, sl.nv_gs,
            static_cast<const __half*>(sl.err_norm),
            mw.lm_head.weight_fp8, mw.lm_head.row_scale,
            d_temp_, d_min_p_, d_logits_, B, VOCAB_SIZE,
            cfg_.use_lm_stream_l2, nullptr, false, false, s_main_);
    } else if (B >= 8) {
        k::fp8_tc_2w(
            d_x_norm_, mw.lm_head.weight_fp8, mw.lm_head.row_scale,
            nullptr, d_lm_out_bf16_, B, VOCAB_SIZE, DIM, 0, cfg_.use_lm_stream_l2, s_main_);
        k::bf16_to_f32_copy(d_lm_out_bf16_, d_logits_, (int64_t)B * VOCAB_SIZE, s_main_);
    } else {
        k::fp8_gemv(
            d_x_norm_, mw.lm_head.weight_fp8, mw.lm_head.row_scale,
            d_lm_out_bf16_, B, VOCAB_SIZE, DIM, 0, cfg_.use_lm_stream_l2, nullptr, false, nullptr, nullptr, false, s_main_);
        k::bf16_to_f32_copy(d_lm_out_bf16_, d_logits_, (int64_t)B * VOCAB_SIZE, s_main_);
    }
    k::min_p_gumbel_sample(d_logits_, d_temp_, d_min_p_, d_seed_, d_next_tok_, B, VOCAB_SIZE, true, s_main_);
    k::decode_post_advance(d_pos_, d_tok_, d_seed_, d_next_tok_, B, s_main_);
}

cudaGraphExec_t Engine::ensure_graph(int B, int page_cap) {
    GraphKey key{B, page_cap};
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.second;

    // Isolate warmup & capture strictly on scratch GDP slot 0 & scratch DSA page (Trap #56)
    std::vector<int32_t> saved_slots(B), saved_pos(B), saved_pt((std::size_t)B * max_pages_seq_);
    std::vector<int64_t> saved_tok(B), saved_seed(B);
    std::vector<float> saved_temp(B), saved_minp(B);
    ZL_CUDA_CHECK(cudaMemcpyAsync(saved_slots.data(), d_slot_ids_, B * 4, cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(saved_pos.data(), d_pos_, B * 4, cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(saved_tok.data(), d_tok_, B * 8, cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(saved_seed.data(), d_seed_, B * 8, cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(saved_temp.data(), d_temp_, B * 4, cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(saved_minp.data(), d_min_p_, B * 4, cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(saved_pt.data(), d_page_tables_, saved_pt.size() * 4, cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));

    k::fill_i32(d_slot_ids_, scratch_gdp_slot_, B, s_main_);
    k::broadcast_row_i32(d_scratch_pt_row_, d_page_tables_, B, max_pages_seq_, s_main_);
    ZL_CUDA_CHECK(cudaMemsetAsync(d_pos_, 0, B * 4, s_main_));
    ZL_CUDA_CHECK(cudaMemsetAsync(d_tok_, 0, B * 8, s_main_));
    ZL_CUDA_CHECK(cudaMemsetAsync(d_seed_, 0, B * 8, s_main_));
    ZL_CUDA_CHECK(cudaMemsetAsync(d_temp_, 0, B * 4, s_main_));
    ZL_CUDA_CHECK(cudaMemsetAsync(d_min_p_, 0, B * 4, s_main_));

    for (int w = 0; w < 3; ++w) step_fn_batched(B, page_cap);
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
    ZL_CUDA_CHECK(cudaMemsetAsync(d_pos_, 0, B * 4, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));

    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    ZL_CUDA_CHECK(cudaStreamBeginCapture(s_main_, cudaStreamCaptureModeThreadLocal));
    step_fn_batched(B, page_cap);
    ZL_CUDA_CHECK(cudaStreamEndCapture(s_main_, &g));
    ZL_CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, saved_slots.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_pos_, saved_pos.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_tok_, saved_tok.data(), B * 8, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_seed_, saved_seed.data(), B * 8, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_temp_, saved_temp.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_min_p_, saved_minp.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_page_tables_, saved_pt.data(), saved_pt.size() * 4, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));

    graphs_[key] = {g, ge};
    return ge;
}

void Engine::upload_batch_state(
    const std::vector<SessionState*>& sessions,
    const std::vector<int64_t>& last_tokens,
    int B,
    const std::vector<float>* temps,
    const std::vector<float>* min_ps,
    const std::vector<int64_t>* seeds
) {
    int n_real = static_cast<int>(sessions.size());
    PtSig pts;
    pts.B = B;
    pts.items.reserve(n_real);
    for (int i = 0; i < n_real; ++i) {
        pts.items.emplace_back(sessions[i]->session_uid, sessions[i]->page_table_version, sessions[i]->page_ids.size());
    }
    if (!has_last_pt_sig_ || !(pts == last_pt_sig_)) {
        if (pf_h2d_pending_) {
            ZL_CUDA_CHECK(cudaEventSynchronize(ev_pf_h2d_));
            pf_h2d_pending_ = false;
        }
        int32_t* pt_h = h_pt_buf_.as<int32_t>();
        for (int i = 0; i < B; ++i) {
            int32_t* row = pt_h + (std::size_t)i * max_pages_seq_;
            if (i < n_real) {
                const auto& pids = sessions[i]->page_ids;
                if (!pids.empty()) std::memcpy(row, pids.data(), pids.size() * sizeof(int32_t));
                if (pids.size() < (std::size_t)max_pages_seq_) {
                    std::fill_n(row + pids.size(), max_pages_seq_ - pids.size(), scratch_dsa_page_);
                }
            } else {
                std::fill_n(row, max_pages_seq_, scratch_dsa_page_);
            }
        }
        ZL_CUDA_CHECK(cudaMemcpyAsync(
            d_page_tables_, h_pt_buf_.data(),
            (std::size_t)B * max_pages_seq_ * sizeof(int32_t), cudaMemcpyHostToDevice, s_main_));
        last_pt_sig_ = std::move(pts);
        has_last_pt_sig_ = true;
    }

    CfgSig cs;
    cs.slots.resize(B); cs.temps.resize(B); cs.min_ps.resize(B);
    for (int i = 0; i < B; ++i) {
        cs.slots[i] = (i < n_real) ? sessions[i]->gdp_slot : scratch_gdp_slot_;
        cs.temps[i] = (temps && i < n_real) ? (*temps)[i] : 0.0f;
        cs.min_ps[i] = (min_ps && i < n_real) ? (*min_ps)[i] : 0.005f;
        h_toks_.as<int64_t>()[i] = (i < n_real) ? last_tokens[i] : 0;
        h_pos_.as<int32_t>()[i] = (i < n_real) ? sessions[i]->seq_len : 0;
        h_seed_.as<int64_t>()[i] = (seeds && i < n_real) ? (*seeds)[i] : 0;
    }
    if (!has_last_cfg_sig_ || !(cs == last_cfg_sig_)) {
        std::memcpy(h_slots_.data(), cs.slots.data(), B * sizeof(int32_t));
        std::memcpy(h_temp_.data(), cs.temps.data(), B * sizeof(float));
        std::memcpy(h_minp_.data(), cs.min_ps.data(), B * sizeof(float));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, h_slots_.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_temp_, h_temp_.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
        ZL_CUDA_CHECK(cudaMemcpyAsync(d_min_p_, h_minp_.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
        last_cfg_sig_ = std::move(cs);
        has_last_cfg_sig_ = true;
    }
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_tok_, h_toks_.data(), B * 8, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos_.data(), B * 4, cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_seed_, h_seed_.data(), B * 8, cudaMemcpyHostToDevice, s_main_));
}

std::vector<int64_t> Engine::decode_step_batch(
    const std::vector<SessionState*>& sessions,
    const std::vector<int64_t>& last_tokens,
    const std::vector<float>* temps,
    const std::vector<float>* min_ps,
    const std::vector<int64_t>* seeds,
    float* host_logits_out
) {
    int n_real = static_cast<int>(sessions.size());
    ZL_CHECK(n_real >= 1 && n_real <= kMaxB, "decode_step_batch invalid batch size");
    int B = next_pow2_batch(n_real);
    int max_len = 0;
    for (auto* s : sessions) {
        if (s->is_swapped) {
            swapper_->swap_in_session(*s, *dsa_pool_, *gdp_pool_);
            s->d_last_target_h = last_target_h_slot(s->gdp_slot);
            s->has_last_target_h = false;
            if (mtp_) mtp_->reset_slot(s->gdp_slot);
        }
        if (s->seq_len + 1 > cfg_.max_ctx_tokens) {
            throw std::invalid_argument("decode_step_batch exceeds max_ctx_tokens");
        }
        if (s->seq_len % PAGE_TOKENS != 0) {
            if (!dsa_pool_->can_alloc(s->project_id, 1)) prefix_cache_->evict_lru_for_pages(s->project_id, 1);
            dsa_pool_->copy_on_write_tail(*s, s_main_);
        }
        {
            int need_p = std::max(0, SessionState::n_pages_needed(s->seq_len + 1) - static_cast<int>(s->page_ids.size()));
            if (need_p > 0 && !dsa_pool_->can_alloc(s->project_id, need_p)) {
                prefix_cache_->evict_lru_for_pages(s->project_id, need_p);
            }
        }
        dsa_pool_->ensure_session_pages(*s, s->seq_len + 1);
        max_len = std::max(max_len, s->seq_len + 1);
    }
    int page_cap = pick_page_cap(max_len + 2);
    cudaGraphExec_t ge = ensure_graph(B, page_cap);
    upload_batch_state(sessions, last_tokens, B, temps, min_ps, seeds);
    ZL_CUDA_CHECK(cudaGraphLaunch(ge, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(h_next_tok_.data(), d_next_tok_, n_real * sizeof(int64_t), cudaMemcpyDeviceToHost, s_main_));
    if (host_logits_out != nullptr) {
        ZL_CUDA_CHECK(cudaMemcpyAsync(
            host_logits_out, d_logits_, (std::size_t)n_real * VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost, s_main_));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));

    std::vector<int64_t> out(n_real);
    double ts = now_monotonic_s();
    for (int i = 0; i < n_real; ++i) {
        out[i] = h_next_tok_.as<int64_t>()[i];
        sessions[i]->seq_len += 1;
        sessions[i]->last_touch_s = ts;
    }
    return out;
}

std::vector<std::vector<int64_t>> Engine::decode_batch_steps(
    const std::vector<SessionState*>& sessions,
    const std::vector<int64_t>& first_tokens,
    int n_steps,
    const std::vector<float>* temps,
    const std::vector<float>* min_ps,
    int64_t seed_base
) {
    int n_real = static_cast<int>(sessions.size());
    ZL_CHECK(n_real == 1 || n_real == 2 || n_real == 4 || n_real == 8, "decode_batch_steps requires pow2 batch");
    int B = n_real;
    int max_len = 0;
    for (auto* s : sessions) {
        if (s->is_swapped) {
            swapper_->swap_in_session(*s, *dsa_pool_, *gdp_pool_);
            s->d_last_target_h = last_target_h_slot(s->gdp_slot);
            s->has_last_target_h = false;
            if (mtp_) mtp_->reset_slot(s->gdp_slot);
        }
        if (s->seq_len + n_steps > cfg_.max_ctx_tokens) {
            throw std::invalid_argument("decode_batch_steps exceeds max_ctx_tokens");
        }
        if (s->seq_len % PAGE_TOKENS != 0) dsa_pool_->copy_on_write_tail(*s, s_main_);
        dsa_pool_->ensure_session_pages(*s, s->seq_len + n_steps);
        max_len = std::max(max_len, s->seq_len + n_steps);
    }
    int page_cap = pick_page_cap(max_len + 2);
    cudaGraphExec_t ge = ensure_graph(B, page_cap);
    std::vector<int64_t> seeds(B);
    for (int i = 0; i < B; ++i) seeds[i] = seed_base + i;
    upload_batch_state(sessions, first_tokens, B, temps, min_ps, &seeds);

    std::vector<std::vector<int64_t>> out(n_real);
    for (int i = 0; i < n_real; ++i) out[i].reserve(n_steps);
    for (int step = 0; step < n_steps; ++step) {
        ZL_CUDA_CHECK(cudaGraphLaunch(ge, s_main_));
        ZL_CUDA_CHECK(cudaMemcpyAsync(h_next_tok_.data(), d_next_tok_, n_real * sizeof(int64_t), cudaMemcpyDeviceToHost, s_main_));
        ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
        for (int i = 0; i < n_real; ++i) out[i].push_back(h_next_tok_.as<int64_t>()[i]);
    }
    double ts = now_monotonic_s();
    for (auto* s : sessions) {
        s->seq_len += n_steps;
        s->last_touch_s = ts;
    }
    return out;
}

double Engine::bench_decode_graph_ms(
    const std::vector<SessionState*>& sessions,
    const std::vector<int64_t>& first_tokens,
    int warmup_steps,
    int bench_steps
) {
    int n_real = static_cast<int>(sessions.size());
    ZL_CHECK(n_real == 1 || n_real == 2 || n_real == 4 || n_real == 8, "bench_decode_graph_ms requires pow2 batch");
    int B = n_real;
    int max_len = 0;
    for (auto* s : sessions) {
        if (s->is_swapped) {
            swapper_->swap_in_session(*s, *dsa_pool_, *gdp_pool_);
            s->d_last_target_h = last_target_h_slot(s->gdp_slot);
            s->has_last_target_h = false;
            if (mtp_) mtp_->reset_slot(s->gdp_slot);
        }
        int need = std::min(cfg_.max_ctx_tokens, s->seq_len + warmup_steps + bench_steps + 4);
        if (s->seq_len % PAGE_TOKENS != 0) dsa_pool_->copy_on_write_tail(*s, s_main_);
        dsa_pool_->ensure_session_pages(*s, need);
        max_len = std::max(max_len, need);
    }
    int page_cap = pick_page_cap(max_len + 2);
    cudaGraphExec_t ge = ensure_graph(B, page_cap);
    std::vector<int64_t> seeds(B, 0);
    std::vector<float> temps(B, 0.0f);
    upload_batch_state(sessions, first_tokens, B, &temps, nullptr, &seeds);
    for (int i = 0; i < warmup_steps; ++i) {
        ZL_CUDA_CHECK(cudaGraphLaunch(ge, s_main_));
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
    // Re-upload starting pos so bench_steps stays strictly inside allocated pages
    upload_batch_state(sessions, first_tokens, B, &temps, nullptr, &seeds);
    cudaEvent_t e0, e1;
    ZL_CUDA_CHECK(cudaEventCreate(&e0));
    ZL_CUDA_CHECK(cudaEventCreate(&e1));
    ZL_CUDA_CHECK(cudaEventRecord(e0, s_main_));
    for (int i = 0; i < bench_steps; ++i) {
        ZL_CUDA_CHECK(cudaGraphLaunch(ge, s_main_));
    }
    ZL_CUDA_CHECK(cudaEventRecord(e1, s_main_));
    ZL_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    ZL_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return static_cast<double>(ms) / std::max(bench_steps, 1);
}

int64_t Engine::sample_prefill_tok0(float temp, float min_p, int64_t seed) {
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        d_logits_, d_pf_logits_, (std::size_t)VOCAB_SIZE * sizeof(float),
        cudaMemcpyDeviceToDevice, s_main_));
    h_temp_.as<float>()[0] = temp;
    h_minp_.as<float>()[0] = min_p;
    h_seed_.as<int64_t>()[0] = seed;
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_temp_, h_temp_.data(), sizeof(float), cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_min_p_, h_minp_.data(), sizeof(float), cudaMemcpyHostToDevice, s_main_));
    ZL_CUDA_CHECK(cudaMemcpyAsync(d_seed_, h_seed_.data(), sizeof(int64_t), cudaMemcpyHostToDevice, s_main_));
    has_last_cfg_sig_ = false; // direct d_temp_/d_min_p_ mutation invalidates cfg cache (M01 WARN #1)
    k::min_p_gumbel_sample(d_logits_, d_temp_, d_min_p_, d_seed_, d_next_tok_, 1, VOCAB_SIZE, true, s_main_);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        h_next_tok_.data(), d_next_tok_, sizeof(int64_t), cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
    return h_next_tok_.as<int64_t>()[0];
}

GDPHealth Engine::compute_gdp_health(int slot) const {
    GDPHealth out;
    if (slot < 0 || slot >= gdp_pool_->max_slots()) {
        out.ssm_finite = false;
        return out;
    }
    const std::size_t n_elems = GDP_SSM_BYTES_SLOT / sizeof(float);
    std::vector<float> buf(n_elems);
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        buf.data(), gdp_pool_->ssm_slot(slot), GDP_SSM_BYTES_SLOT,
        cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
    double sum_sq = 0.0;
    double max_abs = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < n_elems; ++i) {
        float v = buf[i];
        if (!std::isfinite(v)) {
            finite = false;
            continue;
        }
        double dv = static_cast<double>(v);
        sum_sq += dv * dv;
        double av = std::fabs(dv);
        if (av > max_abs) max_abs = av;
    }
    out.ssm_finite = finite;
    out.ssm_rms = std::sqrt(sum_sq / static_cast<double>(n_elems));
    out.ssm_max_abs = max_abs;
    return out;
}

void Engine::copy_last_logits(int row, float* host_out) const {
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        host_out, d_logits_ + (std::size_t)row * VOCAB_SIZE,
        (std::size_t)VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
}

void Engine::copy_last_x_norm(int row, __nv_bfloat16* d_dst) const {
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        d_dst, d_x_norm_ + (std::size_t)row * DIM,
        (std::size_t)DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
}

void Engine::copy_last_x_norm_host(int row, __nv_bfloat16* host_out) const {
    ZL_CUDA_CHECK(cudaMemcpyAsync(
        host_out, d_x_norm_ + (std::size_t)row * DIM,
        (std::size_t)DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s_main_));
    ZL_CUDA_CHECK(cudaStreamSynchronize(s_main_));
}

} // namespace zl
