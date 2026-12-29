#include "zl_engine.h"
#include "zl_kernels.h"
#include "zl_pools.h"
#include "zl_speculative.h"
#include "zl_telemetry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace zl;

namespace {

int64_t argmax_f32(const float* a, std::size_t n) {
    int64_t bi = 0;
    float bv = a[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (a[i] > bv) { bv = a[i]; bi = static_cast<int64_t>(i); }
    }
    return bi;
}

std::vector<int64_t> make_synthetic_prompt(int n, int64_t seed_off = 0) {
    std::vector<int64_t> out(n);
    out[0] = TOK_BOS;
    for (int i = 1; i < n; ++i) {
        // Realistic varied Tekken IDs avoiding special control tokens (<1000)
        out[i] = 1000 + ((static_cast<int64_t>(i) * 131 + seed_off * 17 + (i / 17) * 29) % 18000);
    }
    return out;
}

std::vector<int64_t> load_ids_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open prompt file: " + path);
    std::string line, tok;
    std::vector<int64_t> out;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            out.push_back(std::stoll(tok));
        }
    }
    if (out.empty()) throw std::runtime_error("Empty prompt file: " + path);
    return out;
}

void print_gpu_state(Engine& eng, const char* tag) {
    GPUSample gs = eng.guard().sample();
    std::printf("  [GPU %s] power=%.1fW limit=%.1fW temp=%.1fC vram=%.1fMiB throttle=%d\n",
                tag, gs.power_w, gs.power_limit_w, gs.core_temp_c, gs.vram_used_mib,
                gs.thermal_throttle_active ? 1 : 0);
}

void run_b1_decode(Engine& eng, KVMode kv, int warmup, int steps, bool graph_only, const std::string& prompt_file = "", const char* tag_override = nullptr) {
    const char* name = tag_override ? tag_override : ((kv == KVMode::ZL2) ? "zl2" : "fp8");
    auto prompt = prompt_file.empty() ? make_synthetic_prompt(128, 1) : load_ids_csv(prompt_file);
    auto& s = eng.create_session("prof_b1", "prof");
    eng.prefill_chunk(s, prompt.data(), static_cast<int>(prompt.size()), false);
    std::vector<float> tv = {0.0f};
    std::vector<int64_t> tok0 = {prompt_file.empty() ? 1104 : prompt.back()};

    // Always warm to boost clocks unless running short ncu capture
    if (warmup > 0) {
        eng.decode_batch_steps({&s}, tok0, warmup, &tv);
        eng.sync_main();
    }
    int n_step = std::max(1, steps);
    double graph_ms = eng.bench_decode_graph_ms({&s}, tok0, 0, n_step);

    double stream_ms = graph_ms;
    if (!graph_only) {
        auto t0 = std::chrono::steady_clock::now();
        eng.decode_batch_steps({&s}, tok0, n_step, &tv);
        auto t1 = std::chrono::steady_clock::now();
        stream_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_step;
    }

    double roof = 1564.9;
    double full_gb = 3.8829;
    double sl_gb = 3.4605;
    double tps_g = 1000.0 / graph_ms;
    double tps_s = 1000.0 / stream_ms;
    std::printf("[MODE b1_%s] warmup=%d steps=%d graph_ms=%.4f (%.2f tok/s, full=%.1f GB/s %.1f%%, sl=%.1f GB/s %.1f%%) "
                "stream_ms=%.4f (%.2f tok/s, host_sync_delta=%.4f ms)\n",
                name, warmup, n_step, graph_ms, tps_g,
                tps_g * full_gb, 100.0 * tps_g * full_gb / roof,
                tps_g * sl_gb, 100.0 * tps_g * sl_gb / roof,
                stream_ms, tps_s, stream_ms - graph_ms);
    print_gpu_state(eng, name);
    eng.destroy_session("prof_b1");
}

void run_lm_shortlist_audit(Engine& eng, const std::string& prompt_file, const char* label, float temp, float min_p) {
    auto prompt = prompt_file.empty() ? make_synthetic_prompt(128, 1) : load_ids_csv(prompt_file);
    auto& s = eng.create_session("prof_lm", "prof");
    eng.prefill_chunk(s, prompt.data(), static_cast<int>(prompt.size()), false);
    const auto& mw = eng.weights();
    const auto& sl = mw.shortlist;
    cudaStream_t st = eng.main_stream();
    int32_t* d_sc = nullptr;
    float *d_t = nullptr, *d_mp = nullptr, *d_lg_sl = nullptr, *d_lg_fp8 = nullptr;
    __nv_bfloat16* d_bf = nullptr;
    __nv_bfloat16* d_x = nullptr;
    cudaMalloc(&d_sc, 8 * sizeof(int32_t));
    cudaMalloc(&d_t, 8 * sizeof(float));
    cudaMalloc(&d_mp, 8 * sizeof(float));
    cudaMalloc(&d_lg_sl, (std::size_t)8 * VOCAB_SIZE * sizeof(float));
    cudaMalloc(&d_lg_fp8, (std::size_t)8 * VOCAB_SIZE * sizeof(float));
    cudaMalloc(&d_bf, (std::size_t)8 * VOCAB_SIZE * sizeof(__nv_bfloat16));
    cudaMalloc(&d_x, (std::size_t)8 * DIM * sizeof(__nv_bfloat16));

    // Obtain realistic normalized hidden state x from 1 decode step
    std::vector<float> tv = {0.0f};
    eng.decode_step_batch({&s}, {1104}, &tv);
    eng.copy_last_x_norm(0, d_x);
    for (int b = 1; b < 8; ++b) {
        cudaMemcpyAsync(d_x + (std::size_t)b * DIM, d_x, (std::size_t)DIM * 2, cudaMemcpyDeviceToDevice, st);
    }
    std::vector<float> ht(8, temp), hm(8, min_p);
    cudaMemcpyAsync(d_t, ht.data(), 8 * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_mp, hm.data(), 8 * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);

    for (int B : {1, 4, 8}) {
        // Warmup
        for (int w = 0; w < 5; ++w) {
            k::lm_head_shortlist_exact(d_x, sl.nv_pay, sl.nv_sc, sl.nv_gs,
                static_cast<const __half*>(sl.err_norm), mw.lm_head.weight_fp8, mw.lm_head.row_scale,
                d_t, d_mp, d_lg_sl, B, VOCAB_SIZE, true, d_sc, false, false, st);
            if (B >= 8) {
                k::fp8_tc_2w(d_x, mw.lm_head.weight_fp8, mw.lm_head.row_scale, nullptr, d_bf, B, VOCAB_SIZE, DIM, 0, true, st);
            } else {
                k::fp8_gemv(d_x, mw.lm_head.weight_fp8, mw.lm_head.row_scale, d_bf, B, VOCAB_SIZE, DIM, 0, true, nullptr, false, nullptr, nullptr, false, st);
            }
            k::bf16_to_f32_copy(d_bf, d_lg_fp8, (int64_t)B * VOCAB_SIZE, st);
        }
        cudaStreamSynchronize(st);
        std::vector<int32_t> h_sc(B, 0);
        cudaMemcpy(h_sc.data(), d_sc, B * 4, cudaMemcpyDeviceToHost);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        int N = 40;
        cudaEventRecord(e0, st);
        for (int i = 0; i < N; ++i) {
            k::lm_head_shortlist_exact(d_x, sl.nv_pay, sl.nv_sc, sl.nv_gs,
                static_cast<const __half*>(sl.err_norm), mw.lm_head.weight_fp8, mw.lm_head.row_scale,
                d_t, d_mp, d_lg_sl, B, VOCAB_SIZE, true, d_sc, false, false, st);
        }
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_sl = 0.0f;
        cudaEventElapsedTime(&ms_sl, e0, e1);

        cudaEventRecord(e0, st);
        for (int i = 0; i < N; ++i) {
            if (B >= 8) {
                k::fp8_tc_2w(d_x, mw.lm_head.weight_fp8, mw.lm_head.row_scale, nullptr, d_bf, B, VOCAB_SIZE, DIM, 0, true, st);
            } else {
                k::fp8_gemv(d_x, mw.lm_head.weight_fp8, mw.lm_head.row_scale, d_bf, B, VOCAB_SIZE, DIM, 0, true, nullptr, false, nullptr, nullptr, false, st);
            }
            k::bf16_to_f32_copy(d_bf, d_lg_fp8, (int64_t)B * VOCAB_SIZE, st);
        }
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_fp8_c = 0.0f;
        cudaEventElapsedTime(&ms_fp8_c, e0, e1);

        cudaEventRecord(e0, st);
        for (int i = 0; i < N; ++i) {
            if (B >= 8) {
                k::fp8_tc_2w(d_x, mw.lm_head.weight_fp8, mw.lm_head.row_scale, nullptr, d_bf, B, VOCAB_SIZE, DIM, 0, true, st);
            } else {
                k::fp8_gemv(d_x, mw.lm_head.weight_fp8, mw.lm_head.row_scale, d_bf, B, VOCAB_SIZE, DIM, 0, true, nullptr, false, nullptr, nullptr, false, st);
            }
        }
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_fp8_noc = 0.0f;
        cudaEventElapsedTime(&ms_fp8_noc, e0, e1);

        std::vector<float> h_sl(VOCAB_SIZE), h_fp(VOCAB_SIZE);
        cudaMemcpy(h_sl.data(), d_lg_sl, VOCAB_SIZE * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_fp.data(), d_lg_fp8, VOCAB_SIZE * 4, cudaMemcpyDeviceToHost);
        int64_t g_sl = argmax_f32(h_sl.data(), VOCAB_SIZE);
        int64_t g_fp = argmax_f32(h_fp.data(), VOCAB_SIZE);
        float mx_fp = h_fp[g_fp];
        float max_top_diff = 0.0f;
        float thr = (temp <= 0.0f) ? (mx_fp - 0.1f) : (mx_fp + temp * std::log(std::max(min_p, 1e-6f)) - 0.1f);
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            if (h_fp[v] >= thr) max_top_diff = std::max(max_top_diff, std::fabs(h_sl[v] - h_fp[v]));
        }
        std::printf("[LM_AUDIT %s B=%d temp=%.2f] surv0=%d sl_ms=%.4f fp8_copy_ms=%.4f fp8_nocopy_ms=%.4f "
                    "greedy_eq=%d (%lld vs %lld) top_max_abs=%.6f\n",
                    label, B, temp, h_sc[0], ms_sl / N, ms_fp8_c / N, ms_fp8_noc / N,
                    (g_sl == g_fp) ? 1 : 0, (long long)g_sl, (long long)g_fp, max_top_diff);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    cudaFree(d_sc); cudaFree(d_t); cudaFree(d_mp); cudaFree(d_lg_sl); cudaFree(d_lg_fp8); cudaFree(d_bf); cudaFree(d_x);
    eng.destroy_session("prof_lm");
}

void run_b4_16k_fp8(Engine& eng, int warmup, int steps, int only_ctx) {
    auto do_ctx = [&](int ctx, const char* lbl) {
        auto prompt = make_synthetic_prompt(ctx, 2);
        std::vector<SessionState*> ss;
        // Share 1 prefill snapshot for speed in 16k setup so pages are valid & unique KV slot per session
        auto& s0 = eng.create_session(std::string("p4_") + lbl + "_0", "prof");
        eng.prefill_chunk(s0, prompt.data(), ctx, false);
        ss.push_back(&s0);
        for (int i = 1; i < 4; ++i) {
            auto& si = eng.create_session(std::string("p4_") + lbl + "_" + std::to_string(i), "prof");
            eng.dsa_pool().retain_pages(s0.page_ids);
            si.page_ids = s0.page_ids;
            si.page_table_version = 1;
            si.seq_len = s0.seq_len;
            eng.swapper().restore_gdp_to_gpu(
                eng.swapper().snapshot_gdp_to_host(eng.gdp_pool(), s0.gdp_slot, s0.seq_len),
                eng.gdp_pool(), si.gdp_slot);
            ss.push_back(&si);
        }
        std::vector<float> tv(4, 0.0f);
        std::vector<int64_t> toks(4, 1104);
        if (warmup > 0) {
            eng.decode_batch_steps(ss, toks, warmup, &tv);
            eng.sync_main();
        }
        int n_step = std::max(1, steps);
        double graph_ms = eng.bench_decode_graph_ms(ss, toks, 0, n_step);
        double tps_per = 1000.0 / graph_ms;
        double agg = tps_per * 4.0;
        std::printf("[MODE b4_%s_fp8] ctx=%d page_cap=%d warmup=%d steps=%d graph_ms=%.4f per=%.2f agg=%.2f tok/s free_pages=%d/%d\n",
                    lbl, ctx, eng.pick_page_cap(ctx + warmup + n_step + 6), warmup, n_step, graph_ms, tps_per, agg,
                    eng.dsa_pool().free_pages_count(), eng.dsa_pool().max_pages());
        print_gpu_state(eng, lbl);
        for (int i = 0; i < 4; ++i) eng.destroy_session(std::string("p4_") + lbl + "_" + std::to_string(i));
    };
    if (only_ctx == 0 || only_ctx == 128) do_ctx(128, "128");
    if (only_ctx == 0 || only_ctx == 4096) do_ctx(4096, "4k");
    if (only_ctx == 0 || only_ctx == 8192) do_ctx(8192, "8k");
    if (only_ctx == 0 || only_ctx == 16384) do_ctx(16384, "16k");
}

void run_b8_shared100k_zl2(Engine& eng, int warmup, int steps, int only_ctx) {
    auto do_ctx = [&](int ctx, const char* lbl) {
        int aligned = (ctx / PAGE_TOKENS) * PAGE_TOKENS;
        auto prompt = make_synthetic_prompt(aligned, 3);
        auto& s0 = eng.create_session(std::string("p8_") + lbl + "_0", "prof_sw");
        auto t_pf0 = std::chrono::steady_clock::now();
        eng.prefill_chunk(s0, prompt.data(), aligned, false);
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

        // Measure pure CPU SHA-256 page-chain hash cost on this prefix!
        std::vector<int32_t> p32(aligned);
        for (int i = 0; i < aligned; ++i) p32[i] = static_cast<int32_t>(prompt[i]);
        auto t_h0 = std::chrono::steady_clock::now();
        auto hashes = compute_page_chain_hashes(p32.data(), p32.size(), "", "", "low", "prof_sw", 0);
        double hash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();
        (void)hashes;

        // Snapshot GDP + HotFP8 once and restore into lanes 1..7 (all share exact page_ids!)
        auto gdp_snap = eng.swapper().snapshot_gdp_to_host(eng.gdp_pool(), s0.gdp_slot, aligned);
        auto hot_snap = eng.dsa_pool().snapshot_hot_slot_to_host(s0.gdp_slot, eng.main_stream());

        std::vector<SessionState*> ss = {&s0};
        auto t_r0 = std::chrono::steady_clock::now();
        for (int i = 1; i < 8; ++i) {
            auto& si = eng.create_session(std::string("p8_") + lbl + "_" + std::to_string(i), "prof_sw");
            eng.dsa_pool().retain_pages(s0.page_ids);
            si.page_ids = s0.page_ids;
            si.page_table_version = 1;
            si.seq_len = aligned;
            eng.swapper().restore_gdp_to_gpu(gdp_snap, eng.gdp_pool(), si.gdp_slot);
            eng.dsa_pool().restore_hot_slot_to_gpu(hot_snap, si.gdp_slot, eng.main_stream());
            ss.push_back(&si);
        }
        eng.sync_main();
        double restore7_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r0).count();

        std::vector<float> tv(8, 0.0f);
        std::vector<int64_t> toks(8, 1104);
        if (warmup > 0) {
            eng.decode_batch_steps(ss, toks, warmup, &tv);
            eng.sync_main();
        }
        int n_step = std::max(1, steps);
        double graph_ms = eng.bench_decode_graph_ms(ss, toks, 0, n_step);
        double tps_per = 1000.0 / graph_ms;
        double agg = tps_per * 8.0;
        std::printf("[MODE b8_%s_zl2] ctx=%d pf_ms=%.1f sha256_ms=%.2f restore7_gdp_hot_ms=%.2f "
                    "warmup=%d steps=%d graph_ms=%.4f per=%.2f agg=%.2f tok/s free_pages=%d/%d\n",
                    lbl, aligned, pf_ms, hash_ms, restore7_ms, warmup, n_step,
                    graph_ms, tps_per, agg, eng.dsa_pool().free_pages_count(), eng.dsa_pool().max_pages());
        print_gpu_state(eng, lbl);
        for (int i = 0; i < 8; ++i) eng.destroy_session(std::string("p8_") + lbl + "_" + std::to_string(i));
    };
    if (only_ctx == 0 || only_ctx == 128) do_ctx(128, "short128");
    if (only_ctx == 0 || only_ctx == 100032) do_ctx(100032, "shared100k");
}

void run_prefill_32k(Engine& eng, KVMode kv, int chunk_size) {
    const char* name = (kv == KVMode::ZL2) ? "zl2" : "fp8";
    auto prompt = make_synthetic_prompt(32768, 4);
    auto& s = eng.create_session("prof_pf", "prof");
    // Tiny warm pass (1 chunk) on scratch-like session first so cublasLt algos & clocks are warm
    auto& sw = eng.create_session("prof_pf_warm", "prof");
    eng.prefill_chunk(sw, prompt.data(), std::min(chunk_size, 2048), false, nullptr, nullptr);
    eng.destroy_session("prof_pf_warm");
    eng.sync_main();

    k::PrefillTimings pt{};
    auto t0 = std::chrono::steady_clock::now();
    eng.prefill_chunk(s, prompt.data(), static_cast<int>(prompt.size()), true, nullptr, &pt);
    eng.sync_main();
    double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double tok_s = 32768.0 / (wall_ms / 1000.0);
    double other_ms = pt.total_ms - (pt.moe_ms + pt.gdp_ms + pt.dsa_ms + pt.dense_ffn_ms);
    std::printf("[MODE prefill_32k_%s] chunk=%d wall_ms=%.2f (%.1f tok/s) "
                "timings: total=%.2f moe=%.2f gdp=%.2f dsa=%.2f dense_ffn=%.2f other=%.2f\n",
                name, chunk_size, wall_ms, tok_s,
                pt.total_ms, pt.moe_ms, pt.gdp_ms, pt.dsa_ms, pt.dense_ffn_ms, other_ms);
    print_gpu_state(eng, name);
    eng.destroy_session("prof_pf");
}

void run_spec_novel(Engine& eng, const std::string& prompt_file, const char* label, int max_new, const std::string& spec_mode = "hybrid_k4", bool check_nonspec = false) {
    auto prompt = prompt_file.empty() ? make_synthetic_prompt(96, std::strcmp(label, "novel0") == 0 ? 10 : 20)
                                      : load_ids_csv(prompt_file);
    std::vector<int64_t> ref_gen;
    if (check_nonspec) {
        auto& sr = eng.create_session(std::string("prof_ref_") + label, "prof");
        std::vector<float> lg(VOCAB_SIZE);
        eng.prefill_chunk(sr, prompt.data(), static_cast<int>(prompt.size()), true, lg.data());
        int64_t rtok = argmax_f32(lg.data(), VOCAB_SIZE);
        ref_gen.push_back(rtok);
        std::vector<float> tv = {0.0f};
        while (static_cast<int>(ref_gen.size()) < max_new && rtok != TOK_EOS) {
            rtok = eng.decode_step_batch({&sr}, {rtok}, &tv)[0];
            ref_gen.push_back(rtok);
        }
        eng.destroy_session(std::string("prof_ref_") + label);
    }
    auto& s = eng.create_session(std::string("prof_sp_") + label, "prof");
    std::vector<float> lg0(VOCAB_SIZE);
    eng.prefill_chunk(s, prompt.data(), static_cast<int>(prompt.size()), true, lg0.data());
    int64_t tok = argmax_f32(lg0.data(), VOCAB_SIZE);

    std::vector<int32_t> p32(prompt.size());
    for (std::size_t i = 0; i < prompt.size(); ++i) p32[i] = static_cast<int32_t>(prompt[i]);
    SuffixNGramMatcher sm(p32);
    int32_t t32 = static_cast<int32_t>(tok);
    sm.feed(&t32, 1);

    // Warm graphs quickly
    std::vector<int64_t> gen = {tok};
    bool in_think = (tok == TOK_THINK);
    std::array<int, 16> acc_hist{};
    int n_steps = 0;
    int n_mtp = 0, n_suf = 0, n_fb = 0;
    double tot_ms = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    while (static_cast<int>(gen.size()) < max_new && tok != TOK_EOS) {
        SpecStepOpts opts;
        opts.temp = 0.0f;
        opts.mode = spec_mode;
        opts.in_think = in_think;
        opts.eos_token_ids = {TOK_EOS};
        opts.max_emit = max_new - static_cast<int>(gen.size());
        auto ts0 = std::chrono::steady_clock::now();
        auto sr = eng.speculative()->spec_step(s, tok, s.d_last_target_h, &sm, opts);
        eng.sync_main();
        double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        tot_ms += sms;
        n_steps += 1;
        int em = static_cast<int>(sr.emitted_tokens.size());
        if (em >= 0 && em < 16) acc_hist[em] += 1;
        else acc_hist[15] += 1;
        if (sr.src.find("suf") != std::string::npos || sr.src.find("ngram") != std::string::npos) n_suf += 1;
        else if (sr.src.find("fallback") != std::string::npos) n_fb += 1;
        else n_mtp += 1;
        for (int64_t nt : sr.emitted_tokens) {
            gen.push_back(nt);
            tok = nt;
            if (nt == TOK_THINK) in_think = true;
            else if (nt == TOK_END_THINK) in_think = false;
            if (tok == TOK_EOS || static_cast<int>(gen.size()) >= max_new) break;
        }
    }
    double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int emitted = static_cast<int>(gen.size()) - 1;
    int eq_flag = -1;
    if (check_nonspec) {
        eq_flag = (gen == ref_gen) ? 1 : 0;
        if (!eq_flag) {
            std::size_t n_min = std::min(gen.size(), ref_gen.size());
            std::size_t first_diff = n_min;
            for (std::size_t i = 0; i < n_min; ++i) if (gen[i] != ref_gen[i]) { first_diff = i; break; }
            std::printf("  [PARITY MISMATCH] spec_len=%zu ref_len=%zu first_diff=%zu\n", gen.size(), ref_gen.size(), first_diff);
            if (first_diff > 0 && first_diff < n_min) {
                auto& sd = eng.create_session(std::string("prof_diag_b1_") + label, "prof");
                auto& sv = eng.create_session(std::string("prof_diag_vf_") + label, "prof");
                std::vector<float> tmp_lg(VOCAB_SIZE), b1_lg(VOCAB_SIZE), ver_lg(VOCAB_SIZE);
                std::vector<float> tv = {0.0f};
                eng.prefill_chunk(sd, prompt.data(), static_cast<int>(prompt.size()), false);
                eng.prefill_chunk(sv, prompt.data(), static_cast<int>(prompt.size()), false);
                for (std::size_t i = 0; i + 1 < first_diff; ++i) {
                    eng.decode_step_batch({&sd}, {ref_gen[i]}, &tv);
                    eng.decode_step_batch({&sv}, {ref_gen[i]}, &tv);
                }
                eng.decode_step_batch({&sd}, {ref_gen[first_diff - 1]}, &tv, nullptr, nullptr, b1_lg.data());
                std::vector<int64_t> vc = {ref_gen[first_diff - 1], 1, 2, 3};
                auto vout = eng.speculative()->verifier().verify_candidates(sv, vc, nullptr, true, true, 0.0f, 0.005f, 0);
                eng.sync_main();
                if (vout.is_f32) {
                    cudaMemcpy(ver_lg.data(), vout.logits_dev, (std::size_t)VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost);
                } else {
                    std::vector<uint16_t> hbf(VOCAB_SIZE);
                    cudaMemcpy(hbf.data(), vout.logits_dev, (std::size_t)VOCAB_SIZE * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    for (int i = 0; i < VOCAB_SIZE; ++i) {
                        uint32_t u = static_cast<uint32_t>(hbf[i]) << 16;
                        std::memcpy(&ver_lg[i], &u, 4);
                    }
                }
                int64_t ref_tok = ref_gen[first_diff];
                int64_t spec_tok = gen[first_diff];
                int64_t b1_t1 = 0, b1_t2 = 0, ver_t1 = 0;
                float b1_v1 = -1e30f, b1_v2 = -1e30f, ver_v1 = -1e30f;
                double dot = 0.0, na = 0.0, nb = 0.0;
                float max_abs = 0.0f;
                for (int i = 0; i < VOCAB_SIZE; ++i) {
                    float a = b1_lg[i], b = ver_lg[i];
                    if (a > b1_v1) { b1_v2 = b1_v1; b1_t2 = b1_t1; b1_v1 = a; b1_t1 = i; }
                    else if (a > b1_v2) { b1_v2 = a; b1_t2 = i; }
                    if (b > ver_v1) { ver_v1 = b; ver_t1 = i; }
                    dot += (double)a * b; na += (double)a * a; nb += (double)b * b;
                    float d = std::fabs(a - b);
                    if (d > max_abs) max_abs = d;
                }
                double cos_bv = dot / (std::sqrt(na * nb) + 1e-30);
                std::printf("  [DIAG step=%zu] ref_tok=%lld spec_tok=%lld b1_top1=%lld(%.5f) b1_top2=%lld(%.5f) "
                            "b1_margin=%.6f b1_gap_to_spec=%.6f ver_top1=%lld(%.5f) ver_gap_to_ref=%.6f "
                            "cos_b1_ver=%.6f max_abs_b1_ver=%.6f\n",
                            first_diff, (long long)ref_tok, (long long)spec_tok,
                            (long long)b1_t1, b1_v1, (long long)b1_t2, b1_v2,
                            b1_v1 - b1_v2, b1_lg[ref_tok] - b1_lg[spec_tok],
                            (long long)ver_t1, ver_v1, ver_lg[spec_tok] - ver_lg[ref_tok],
                            cos_bv, max_abs);
                eng.destroy_session(std::string("prof_diag_b1_") + label);
                eng.destroy_session(std::string("prof_diag_vf_") + label);
            }
        }
    }
    std::printf("[MODE spec_%s mode=%s] prompt_len=%zu emitted=%d steps=%d mean_acc=%.3f avg_step_ms=%.3f "
                "tok_s=%.2f mtp=%d suf=%d fb=%d eq_nonspec=%d hist[1..8]=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                label, spec_mode.c_str(), prompt.size(), emitted, n_steps,
                static_cast<double>(emitted) / std::max(n_steps, 1),
                tot_ms / std::max(n_steps, 1),
                static_cast<double>(emitted) / std::max(el_s, 1e-9),
                n_mtp, n_suf, n_fb, eq_flag,
                acc_hist[1], acc_hist[2], acc_hist[3], acc_hist[4],
                acc_hist[5], acc_hist[6], acc_hist[7], acc_hist[8]);
    print_gpu_state(eng, label);
    eng.destroy_session(std::string("prof_sp_") + label);
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "b1_fp8";
    std::string zlbin = "results/zerolattice_m5.zlbin";
    std::string prompt_file;
    std::string spec_mode = "hybrid_k4";
    std::string label = "novel0";
    int chunk_size = 2048;
    int warmup = 64;
    int steps = 32;
    int only_ctx = 0;
    int max_new = 192;
    bool graph_only = false;
    bool check_nonspec = false;
    float temp = 0.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + name);
            return argv[++i];
        };
        if (a == "--mode") mode = need("--mode");
        else if (a == "--zlbin") zlbin = need("--zlbin");
        else if (a == "--chunk-size") chunk_size = std::stoi(need("--chunk-size"));
        else if (a == "--warmup") warmup = std::stoi(need("--warmup"));
        else if (a == "--steps") steps = std::stoi(need("--steps"));
        else if (a == "--ctx") only_ctx = std::stoi(need("--ctx"));
        else if (a == "--max-new") max_new = std::stoi(need("--max-new"));
        else if (a == "--prompt-file") prompt_file = need("--prompt-file");
        else if (a == "--spec-mode") spec_mode = need("--spec-mode");
        else if (a == "--label") label = need("--label");
        else if (a == "--temp") temp = std::stof(need("--temp"));
        else if (a == "--check-nonspec") check_nonspec = true;
        else if (a == "--graph-only") graph_only = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    try {
        EngineConfig cfg;
        cfg.zlbin_path = zlbin;
        cfg.prefill_chunk_size = chunk_size;
        cfg.max_active_slots = 8;
        cfg.use_l2_pin = true;
        cfg.use_stream_l2 = true;
        cfg.use_lm_shortlist = true;
        cfg.use_lm_stream_l2 = true;
        cfg.use_2stream_decode = true;
        cfg.use_pdl = false;
        cfg.gdp_1tok_vsplits = 0;
        cfg.load_shortlist = true;
        cfg.load_mtp = true;
        cfg.enable_speculative = (mode == "spec_novel_fp8");

        if (mode == "b1_fp8") {
            cfg.kv_mode = KVMode::FP8;
            cfg.max_ctx_tokens = 131072;
            Engine eng(cfg);
            run_b1_decode(eng, KVMode::FP8, warmup, steps, graph_only, prompt_file, prompt_file.empty() ? nullptr : label.c_str());
        } else if (mode == "lm_audit") {
            cfg.kv_mode = KVMode::FP8;
            cfg.max_ctx_tokens = 32768;
            Engine eng(cfg);
            run_lm_shortlist_audit(eng, prompt_file, label.c_str(), temp, 0.005f);
        } else if (mode == "b1_zl2") {
            cfg.kv_mode = KVMode::ZL2;
            cfg.max_ctx_tokens = 131072;
            Engine eng(cfg);
            run_b1_decode(eng, KVMode::ZL2, warmup, steps, graph_only);
        } else if (mode == "b4_16k_fp8") {
            cfg.kv_mode = KVMode::FP8;
            cfg.max_ctx_tokens = 32768;
            cfg.max_pages = 2048;
            Engine eng(cfg);
            run_b4_16k_fp8(eng, warmup, steps, only_ctx);
        } else if (mode == "b8_shared100k_zl2") {
            cfg.kv_mode = KVMode::ZL2;
            cfg.max_ctx_tokens = 131072;
            Engine eng(cfg);
            run_b8_shared100k_zl2(eng, warmup, steps, only_ctx);
        } else if (mode == "prefill_32k_fp8") {
            cfg.kv_mode = KVMode::FP8;
            cfg.max_ctx_tokens = 65536;
            Engine eng(cfg);
            run_prefill_32k(eng, KVMode::FP8, chunk_size);
        } else if (mode == "prefill_32k_zl2") {
            cfg.kv_mode = KVMode::ZL2;
            cfg.max_ctx_tokens = 65536;
            Engine eng(cfg);
            run_prefill_32k(eng, KVMode::ZL2, chunk_size);
        } else if (mode == "spec_novel_fp8") {
            cfg.kv_mode = KVMode::FP8;
            cfg.max_ctx_tokens = 131072;
            Engine eng(cfg);
            // Warm once before timed runs
            if (warmup > 0) run_spec_novel(eng, prompt_file, "warm", std::min(max_new, 192), spec_mode, false);
            run_spec_novel(eng, prompt_file, label.c_str(), max_new, spec_mode, check_nonspec);
        } else {
            std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
            return 2;
        }
        release_kernel_scratches();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
