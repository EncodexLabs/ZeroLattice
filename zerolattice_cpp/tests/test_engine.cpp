#include "zl_engine.h"
#include "zl_kernels.h"
#include "zl_pools.h"
#include "zl_speculative.h"
#include "zl_telemetry.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace zl;

namespace {

// Minimal ZLER reference binary loader
struct RefBlob {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;

    const float* f32() const { return reinterpret_cast<const float*>(bytes.data()); }
    const int64_t* i64() const { return reinterpret_cast<const int64_t*>(bytes.data()); }
    std::size_t n_elems() const {
        if (dtype == "f32") return bytes.size() / 4;
        if (dtype == "i64") return bytes.size() / 8;
        return bytes.size();
    }
};

std::map<std::string, RefBlob> load_zler(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open ref file: " + path);
    char magic[4];
    uint32_t ver = 0, n_ent = 0;
    uint64_t meta_off = 0, meta_sz = 0, data_off = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&n_ent), 4);
    f.read(reinterpret_cast<char*>(&meta_off), 8);
    f.read(reinterpret_cast<char*>(&meta_sz), 8);
    f.read(reinterpret_cast<char*>(&data_off), 8);
    if (std::memcmp(magic, "ZLER", 4) != 0 || ver != 1) {
        throw std::runtime_error("Invalid ZLER header in " + path);
    }
    std::string meta(meta_sz, '\0');
    f.seekg(static_cast<std::streamoff>(meta_off));
    f.read(meta.data(), static_cast<std::streamsize>(meta_sz));

    // Tiny targeted JSON parser for {"entries":[{"name":"..","dtype":"..","shape":[..],"offset":N,"nbytes":N},...]}
    std::map<std::string, RefBlob> out;
    std::size_t pos = 0;
    auto find_str = [&](const std::string& key, std::size_t start, std::size_t end) -> std::string {
        std::string pat = "\"" + key + "\":\"";
        auto p = meta.find(pat, start);
        if (p == std::string::npos || p >= end) return "";
        p += pat.size();
        auto q = meta.find('"', p);
        return meta.substr(p, q - p);
    };
    auto find_u64 = [&](const std::string& key, std::size_t start, std::size_t end) -> uint64_t {
        std::string pat = "\"" + key + "\":";
        auto p = meta.find(pat, start);
        if (p == std::string::npos || p >= end) return 0;
        p += pat.size();
        return std::strtoull(meta.c_str() + p, nullptr, 10);
    };

    while (true) {
        auto obj_s = meta.find("{\"name\":", pos);
        if (obj_s == std::string::npos) break;
        auto obj_e = meta.find('}', obj_s);
        if (obj_e == std::string::npos) break;
        std::string name = find_str("name", obj_s, obj_e);
        RefBlob b;
        b.dtype = find_str("dtype", obj_s, obj_e);
        auto sh_s = meta.find("\"shape\":[", obj_s);
        if (sh_s != std::string::npos && sh_s < obj_e) {
            sh_s += 9;
            auto sh_e = meta.find(']', sh_s);
            std::string sh = meta.substr(sh_s, sh_e - sh_s);
            std::stringstream ss(sh);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) b.shape.push_back(std::stoll(item));
            }
        }
        uint64_t off = find_u64("offset", obj_s, obj_e);
        uint64_t nb = find_u64("nbytes", obj_s, obj_e);
        b.bytes.resize(nb);
        f.seekg(static_cast<std::streamoff>(data_off + off));
        f.read(reinterpret_cast<char*>(b.bytes.data()), static_cast<std::streamsize>(nb));
        out.emplace(std::move(name), std::move(b));
        pos = obj_e + 1;
    }
    if (out.size() != n_ent) {
        throw std::runtime_error("ZLER entry count mismatch: got " + std::to_string(out.size()) +
                                 " expected " + std::to_string(n_ent));
    }
    return out;
}

double cosine_f32(const float* a, const float* b, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i];
        dot += x * y; na += x * x; nb += y * y;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double rel_err_f32(const float* a, const float* b, std::size_t n) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

float max_abs_f32(const float* a, const float* b, std::size_t n) {
    float m = 0.0f;
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

int64_t argmax_f32(const float* a, std::size_t n) {
    int64_t bi = 0;
    float bv = a[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (a[i] > bv) { bv = a[i]; bi = static_cast<int64_t>(i); }
    }
    return bi;
}

double cos_bf16_host(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    std::vector<float> fa(a.size()), fb(b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        fa[i] = __bfloat162float(a[i]);
        fb[i] = __bfloat162float(b[i]);
    }
    return cosine_f32(fa.data(), fb.data(), fa.size());
}

double rel_bf16_host(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    std::vector<float> fa(a.size()), fb(b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        fa[i] = __bfloat162float(a[i]);
        fb[i] = __bfloat162float(b[i]);
    }
    return rel_err_f32(fa.data(), fb.data(), fa.size());
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

struct BenchRow {
    std::string label;
    int B = 1;
    int ctx = 128;
    double ms = 0.0;
    double per_stream_tok_s = 0.0;
    double agg_tok_s = 0.0;
    double graph_ms = 0.0;
    double graph_per_tok_s = 0.0;
    double graph_agg_tok_s = 0.0;
    double power_w = 0.0;
    double temp_c = 0.0;
    double nvsmi_mib = 0.0;
};

BenchRow bench_decode_batch(
    Engine& eng, const std::string& label, const std::vector<int64_t>& prompt,
    int B, int warmup_steps, int bench_steps
) {
    std::vector<SessionState*> ss;
    std::vector<int64_t> toks(B, 1104);
    for (int i = 0; i < B; ++i) {
        auto& s = eng.create_session("b_" + label + "_" + std::to_string(i), "bench");
        eng.prefill_chunk(s, prompt.data(), static_cast<int>(prompt.size()), false);
        ss.push_back(&s);
    }
    std::vector<float> temps(B, 0.0f);
    // Warmup >= 64 steps for steady GPU boost clocks (Trap #39)!
    eng.decode_batch_steps(ss, toks, warmup_steps, &temps);
    eng.sync_main();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, eng.main_stream());
    eng.decode_batch_steps(ss, toks, bench_steps, &temps);
    cudaEventRecord(e1, eng.main_stream());
    cudaEventSynchronize(e1);
    float tot_ms = 0.0f;
    cudaEventElapsedTime(&tot_ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    // Pure back-to-back CUDA-Graph replay timing (no per-step D2H sync; apples-to-apples vs M06 g1.replay!)
    double g_ms = eng.bench_decode_graph_ms(ss, toks, 32, bench_steps);

    GPUSample gs = eng.guard().assert_safe();
    for (int i = 0; i < B; ++i) eng.destroy_session("b_" + label + "_" + std::to_string(i));

    BenchRow r;
    r.label = label;
    r.B = B;
    r.ctx = static_cast<int>(prompt.size());
    r.ms = static_cast<double>(tot_ms) / bench_steps;
    r.per_stream_tok_s = 1000.0 / r.ms;
    r.agg_tok_s = r.per_stream_tok_s * B;
    r.graph_ms = g_ms;
    r.graph_per_tok_s = 1000.0 / g_ms;
    r.graph_agg_tok_s = r.graph_per_tok_s * B;
    r.power_w = gs.power_w;
    r.temp_c = gs.core_temp_c;
    r.nvsmi_mib = gs.vram_used_mib;
    return r;
}

struct SpecBenchOut {
    std::string mode;
    std::string name;
    int emitted = 0;
    double elapsed_s = 0.0;
    double tok_s = 0.0;
    double mean_acc = 0.0;
    bool eq_nonspec = false;
    std::vector<int64_t> gen;
};

std::vector<int64_t> run_nonspec_greedy(Engine& eng, const std::vector<int64_t>& prompt, int max_new, int64_t eos_id) {
    auto& s = eng.create_session("ns_ref", "spec");
    std::vector<float> lg0(VOCAB_SIZE);
    eng.prefill_chunk(s, prompt.data(), static_cast<int>(prompt.size()), true, lg0.data());
    int64_t tok = argmax_f32(lg0.data(), VOCAB_SIZE);
    std::vector<int64_t> gen = {tok};
    std::vector<float> tv = {0.0f};
    while (static_cast<int>(gen.size()) < max_new && tok != eos_id) {
        tok = eng.decode_step_batch({&s}, {tok}, &tv)[0];
        gen.push_back(tok);
    }
    eng.destroy_session("ns_ref");
    return gen;
}

SpecBenchOut run_spec_greedy(
    Engine& eng, const std::string& name, const std::string& mode,
    const std::vector<int64_t>& prompt, int max_new, int64_t eos_id,
    const std::vector<int64_t>* ref_gen, bool measure_post_think = false
) {
    auto& s = eng.create_session("sp_" + name, "spec");
    std::vector<float> lg0(VOCAB_SIZE);
    eng.prefill_chunk(s, prompt.data(), static_cast<int>(prompt.size()), true, lg0.data());
    int64_t tok = argmax_f32(lg0.data(), VOCAB_SIZE);

    std::vector<int32_t> p32(prompt.size());
    for (std::size_t i = 0; i < prompt.size(); ++i) p32[i] = static_cast<int32_t>(prompt[i]);
    SuffixNGramMatcher sm(p32);
    int32_t t32 = static_cast<int32_t>(tok);
    sm.feed(&t32, 1);

    std::vector<int64_t> gen = {tok};
    bool in_think = (tok == TOK_THINK);
    int n_steps = 0;
    int post_toks = in_think ? 0 : 1;
    bool timing_active = !measure_post_think || !in_think;
    auto t0 = std::chrono::steady_clock::now();
    auto t_post = t0;

    while (static_cast<int>(gen.size()) < max_new && tok != eos_id) {
        SpecStepOpts opts;
        opts.temp = 0.0f;
        opts.mode = mode;
        opts.in_think = in_think;
        opts.eos_token_ids = {eos_id};
        opts.max_emit = max_new - static_cast<int>(gen.size());
        auto sr = eng.speculative()->spec_step(s, tok, s.d_last_target_h, &sm, opts);
        n_steps += 1;
        for (int64_t nt : sr.emitted_tokens) {
            gen.push_back(nt);
            tok = nt;
            if (nt == TOK_THINK) in_think = true;
            else if (nt == TOK_END_THINK) {
                in_think = false;
                if (measure_post_think && !timing_active) {
                    timing_active = true;
                    t_post = std::chrono::steady_clock::now();
                    post_toks = 0;
                }
            } else if (!in_think && timing_active) {
                post_toks += 1;
            }
            if (tok == eos_id || static_cast<int>(gen.size()) >= max_new) break;
        }
    }
    eng.sync_main();
    auto t1 = std::chrono::steady_clock::now();
    double el_all = std::chrono::duration<double>(t1 - t0).count();
    double el_post = std::chrono::duration<double>(t1 - t_post).count();
    eng.destroy_session("sp_" + name);

    SpecBenchOut out;
    out.mode = mode;
    out.name = name;
    out.gen = std::move(gen);
    out.emitted = measure_post_think && post_toks > 0 ? post_toks : static_cast<int>(out.gen.size() - 1);
    out.elapsed_s = measure_post_think && post_toks > 0 ? el_post : el_all;
    out.tok_s = static_cast<double>(out.emitted) / std::max(out.elapsed_s, 1e-9);
    out.mean_acc = static_cast<double>(out.gen.size() - 1) / std::max(n_steps, 1);
    if (ref_gen) {
        std::size_t n_cmp = std::min(out.gen.size(), ref_gen->size());
        out.eq_nonspec = (out.gen.size() == ref_gen->size()) &&
                         std::equal(out.gen.begin(), out.gen.begin() + n_cmp, ref_gen->begin());
    }
    return out;
}

void warm_spec_graphs(Engine& eng, const std::vector<int64_t>& prompt, int64_t eos_id, bool print_micro) {
    if (!eng.speculative() || !eng.mtp()) return;
    auto& sw = eng.create_session("sw_warm", "warm");
    std::vector<float> lg0(VOCAB_SIZE);
    eng.prefill_chunk(sw, prompt.data(), std::min<int>(48, static_cast<int>(prompt.size())), true, lg0.data());
    int64_t t0 = argmax_f32(lg0.data(), VOCAB_SIZE);
    std::vector<int64_t> real_toks = {t0};
    std::vector<float> tv = {0.0f};
    for (int i = 0; i < 15; ++i) {
        t0 = eng.decode_step_batch({&sw}, {t0}, &tv)[0];
        real_toks.push_back(t0);
    }
    eng.mtp()->draft_chain_graph(sw.gdp_slot, real_toks.back(), sw.d_last_target_h, 3, 98304);
    for (int m : {1, 2, 3, 4, 8}) {
        std::vector<int64_t> mt(m, real_toks[0]);
        eng.mtp()->sync_kv_accepted_host(sw.gdp_slot, mt, eng.mtp()->sync_h_buf());
    }
    eng.sync_main();
    eng.dsa_pool().ensure_session_pages(sw, 768);
    int orig_sl = sw.seq_len;
    if (print_micro) std::printf("  [VERIFY MICRO (FP8, K=4..64)]");
    for (int sl_w : {48, 700}) {
        sw.seq_len = sl_w;
        for (int K : {4, 8, 16, 24, 32, 64}) {
            std::vector<int64_t> cands(K);
            for (int i = 0; i < K; ++i) cands[i] = real_toks[i % real_toks.size()];
            eng.speculative()->verifier().verify_candidates(sw, cands, nullptr, true, true, 0.0f, 0.005f, 0);
            if (print_micro && sl_w == 48) {
                for (int w = 0; w < 10; ++w)
                    eng.speculative()->verifier().verify_candidates(sw, cands, nullptr, true, true, 0.0f, 0.005f, 0);
                eng.sync_main();
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0, eng.main_stream());
                for (int it = 0; it < 20; ++it)
                    eng.speculative()->verifier().verify_candidates(sw, cands, nullptr, true, true, 0.0f, 0.005f, 0);
                cudaEventRecord(e1, eng.main_stream());
                cudaEventSynchronize(e1);
                float vms = 0.0f;
                cudaEventElapsedTime(&vms, e0, e1);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                std::printf(" K%d=%.3fms", K, vms / 20.0);
            }
        }
    }
    if (print_micro) std::printf("\n");
    sw.seq_len = orig_sl;
    eng.destroy_session("sw_warm");
    (void)run_spec_greedy(eng, "warm_hk4", "hybrid_k4", prompt, 16, eos_id, nullptr, false);
}

void test_gdp_splitv() {
    std::printf("\n=== [1] Split-V gdp_1tok Parity & Microbench (vsplits=1,4,8) ===\n");
    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    auto make_bf16 = [&](std::size_t n) {
        std::vector<__nv_bfloat16> h(n);
        for (auto& x : h) x = __float2bfloat16(nd(rng));
        __nv_bfloat16* d = nullptr;
        cudaMalloc(&d, n * 2);
        cudaMemcpyAsync(d, h.data(), n * 2, cudaMemcpyHostToDevice, st);
        return d;
    };
    auto make_f32 = [&](std::size_t n, float scale = 0.2f) {
        std::vector<float> h(n);
        for (auto& x : h) x = nd(rng) * scale;
        float* d = nullptr;
        cudaMalloc(&d, n * 4);
        cudaMemcpyAsync(d, h.data(), n * 4, cudaMemcpyHostToDevice, st);
        return d;
    };

    int B = 1;
    __nv_bfloat16* q = make_bf16(B * GDP_Q_DIM);
    __nv_bfloat16* k = make_bf16(B * GDP_K_DIM);
    __nv_bfloat16* v = make_bf16(B * GDP_V_DIM_TOT);
    __nv_bfloat16* dec = make_bf16(B * GDP_V_HEADS);
    __nv_bfloat16* beta = make_bf16(B * GDP_V_HEADS * GDP_HOUSEHOLDER);
    __nv_bfloat16* gate = make_bf16(B * GDP_O_DIM);
    __nv_bfloat16* cw = make_bf16(GDP_CONV_DIM * 4);
    float* alog = make_f32(GDP_V_HEADS, 0.5f);
    float* dtb = make_f32(GDP_V_HEADS, 0.2f);
    __nv_bfloat16* onorm = make_bf16(GDP_O_DIM);
    __nv_bfloat16* conv_init = make_bf16(GDP_CONV_DIM * 3);
    float* ssm_init = make_f32(GDP_V_HEADS * GDP_V_DIM * GDP_QK_DIM, 0.1f);

    int32_t slot0 = 0;
    int32_t* d_slot = nullptr; cudaMalloc(&d_slot, 4);
    cudaMemcpyAsync(d_slot, &slot0, 4, cudaMemcpyHostToDevice, st);
    __nv_bfloat16 *d_conv = nullptr, *d_out = nullptr;
    float* d_ssm = nullptr;
    cudaMalloc(&d_conv, GDP_CONV_DIM * 3 * 2);
    cudaMalloc(&d_ssm, GDP_V_HEADS * GDP_V_DIM * GDP_QK_DIM * 4);
    cudaMalloc(&d_out, B * GDP_O_DIM * 2);

    std::vector<__nv_bfloat16> ref_o(GDP_O_DIM), cur_o(GDP_O_DIM);
    std::vector<float> ref_ssm(GDP_V_HEADS * GDP_V_DIM * GDP_QK_DIM), cur_ssm(ref_ssm.size());

    for (int vs : {1, 4, 8}) {
        k::set_gdp_1tok_vsplits(vs);
        cudaMemcpyAsync(d_conv, conv_init, GDP_CONV_DIM * 3 * 2, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(d_ssm, ssm_init, ref_ssm.size() * 4, cudaMemcpyDeviceToDevice, st);
        k::gdp_1tok(q, k, v, dec, beta, gate, d_conv, d_ssm, d_slot, cw, alog, dtb, onorm, d_out, B, 0, 1, st);
        cudaMemcpyAsync(cur_o.data(), d_out, cur_o.size() * 2, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(cur_ssm.data(), d_ssm, cur_ssm.size() * 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 40; ++i)
            k::gdp_1tok(q, k, v, dec, beta, gate, d_conv, d_ssm, d_slot, cw, alog, dtb, onorm, d_out, B, 0, 1, st);
        cudaEventRecord(e0, st);
        for (int i = 0; i < 200; ++i)
            k::gdp_1tok(q, k, v, dec, beta, gate, d_conv, d_ssm, d_slot, cw, alog, dtb, onorm, d_out, B, 0, 1, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        if (vs == 1) {
            ref_o = cur_o; ref_ssm = cur_ssm;
            std::printf("  vsplits=%d: 1L=%.4f ms (32L=%.4f ms) [baseline]\n", vs, ms / 200.0, ms / 200.0 * 32.0);
        } else {
            double co = cos_bf16_host(cur_o, ref_o), ro = rel_bf16_host(cur_o, ref_o);
            double cs = cosine_f32(cur_ssm.data(), ref_ssm.data(), cur_ssm.size());
            double rs = rel_err_f32(cur_ssm.data(), ref_ssm.data(), cur_ssm.size());
            std::printf("  vsplits=%d: 1L=%.4f ms (32L=%.4f ms) out_cos=%.6f rel=%.6f ssm_cos=%.6f rel=%.6f\n",
                        vs, ms / 200.0, ms / 200.0 * 32.0, co, ro, cs, rs);
            require(co >= 0.99999 && ro < 1e-3 && cs >= 0.999999 && rs < 1e-4, "gdp_1tok split-V parity failed");
        }
    }
    k::set_gdp_1tok_vsplits(1);
    for (void* p : {(void*)q,(void*)k,(void*)v,(void*)dec,(void*)beta,(void*)gate,(void*)cw,(void*)alog,(void*)dtb,(void*)onorm,(void*)conv_init,(void*)ssm_init,(void*)d_slot,(void*)d_conv,(void*)d_ssm,(void*)d_out}) cudaFree(p);
    cudaStreamDestroy(st);
}

void test_pools_cache_swapper_negctrls(Engine& eng, const std::vector<int64_t>& prompt, const std::string& tag) {
    std::printf("\n=== [3-%s] Pools, Partitions, PrefixCache CoW & DDR4 Swapper ===\n", tag.c_str());
    auto& pool = eng.dsa_pool();
    int free_before = pool.free_pages_count();
    int slots_before = eng.gdp_pool().free_slots_count();

    // 1. Partition isolation NegCtrl
    pool.register_partition("dev_a", free_before - 10);
    require(!pool.can_alloc("dev_b", 11), "partition protection failed to block dev_b");
    bool threw_part = false;
    try { (void)pool.alloc_pages("dev_b", 11); } catch (...) { threw_part = true; }
    require(threw_part, "alloc_pages should throw on protected partition");
    pool.register_partition("dev_a", 0);

    // 2. PrefixCache unaligned NegCtrl + aligned hit + CoW tail
    std::vector<int32_t> p32(prompt.size());
    for (std::size_t i = 0; i < prompt.size(); ++i) p32[i] = static_cast<int32_t>(prompt[i]);
    auto& s1 = eng.create_session("pc1", "proj_x");
    std::vector<float> lg_snap(VOCAB_SIZE), lg_hit(VOCAB_SIZE), lg_swap(VOCAB_SIZE);
    eng.prefill_chunk(s1, prompt.data(), static_cast<int>(prompt.size()), true, lg_snap.data());
    bool threw_align = false;
    try {
        eng.prefix_cache().insert_prefix(p32.data(), 100, s1.page_ids, eng.gdp_pool(), s1.gdp_slot, eng.swapper(), 100, "", "", "high", "proj_x", eng.main_stream());
    } catch (...) { threw_align = true; }
    require(threw_align, "insert_prefix must reject unaligned boundary");

    std::string pkey = eng.prefix_cache().insert_prefix(
        p32.data(), 128, s1.page_ids, eng.gdp_pool(), s1.gdp_slot, eng.swapper(), 128, "", "", "high", "proj_x", eng.main_stream());
    require(!pkey.empty(), "insert_prefix returned empty key");
    const PrefixEntry* hit = eng.prefix_cache().match_longest_prefix(p32.data(), 128, "", "", "high", "proj_x");
    require(hit != nullptr && hit->n_tokens == 128, "PrefixCache hit failed");

    // Restore from PrefixCache into a fresh session & verify logits_max_abs == 0.0!
    auto& s2 = eng.create_session("pc2", "proj_x");
    pool.retain_pages(hit->page_ids);
    s2.page_ids = hit->page_ids;
    s2.seq_len = hit->n_tokens;
    s2.page_table_version += 1;
    eng.swapper().restore_gdp_to_gpu(hit->gdp_snapshot, eng.gdp_pool(), s2.gdp_slot);
    if (hit->hot_snap.has_value()) pool.restore_hot_slot_to_gpu(*hit->hot_snap, s2.gdp_slot, eng.main_stream());
    std::vector<float> tv = {0.0f};
    eng.decode_step_batch({&s1}, {1104}, &tv, nullptr, nullptr, lg_snap.data());
    eng.decode_step_batch({&s2}, {1104}, &tv, nullptr, nullptr, lg_hit.data());
    float pc_diff = max_abs_f32(lg_snap.data(), lg_hit.data(), VOCAB_SIZE);
    std::printf("  PrefixCache restore + CoW tail logits_max_abs=%.6f\n", pc_diff);
    require(pc_diff == 0.0f, "PrefixCache restore must be bit-exact (max_abs=0.0)");

    // 3. SerializedDDR4Swapper bit-exact round-trip
    auto so = eng.swapper().swap_out_session(s2, pool, eng.gdp_pool());
    auto si = eng.swapper().swap_in_session(s2, pool, eng.gdp_pool());
    require(eng.swapper().max_concurrent_seen() == 1, "swapper exceeded max_concurrent=1");
    eng.decode_step_batch({&s1}, {42}, &tv, nullptr, nullptr, lg_snap.data());
    eng.decode_step_batch({&s2}, {42}, &tv, nullptr, nullptr, lg_swap.data());
    float sw_diff = max_abs_f32(lg_snap.data(), lg_swap.data(), VOCAB_SIZE);
    std::printf("  Swapper %s out=%.2fms in=%.2fms (%.2f GB/s) logits_max_abs=%.6f max_conc=%d\n",
                tag.c_str(), so.ms, si.ms, si.gbps, sw_diff, eng.swapper().max_concurrent_seen());
    require(sw_diff == 0.0f, "DDR4 swap round-trip must be bit-exact (max_abs=0.0)");

    eng.destroy_session("pc1");
    eng.destroy_session("pc2");
    eng.prefix_cache().clear_project("proj_x");
    require(pool.free_pages_count() == free_before, "paged DSA leak detected");
    require(eng.gdp_pool().free_slots_count() == slots_before, "GDP slot leak detected");
}

bool verify_greedy_or_tiebreak(
    Engine& eng, const std::vector<int64_t>& prompt,
    const std::vector<int64_t>& ref, const SpecBenchOut& sp, const std::string& label
) {
    if (sp.eq_nonspec) return true;
    std::size_t n_min = std::min(ref.size(), sp.gen.size());
    std::size_t first_diff = n_min;
    for (std::size_t i = 0; i < n_min; ++i) {
        if (ref[i] != sp.gen[i]) { first_diff = i; break; }
    }
    if (first_diff < 32 || first_diff >= n_min) {
        std::printf("  [TIEBREAK FAIL %s] first_diff=%zu (ref_len=%zu spec_len=%zu)\n",
                    label.c_str(), first_diff, ref.size(), sp.gen.size());
        return false;
    }
    bool prev_sl = eng.config().use_lm_shortlist;
    std::vector<float> b1_sl_lg(VOCAB_SIZE), b1_lg(VOCAB_SIZE), ver_lg(VOCAB_SIZE), tv = {0.0f};
    if (prev_sl) {
        auto& ssl = eng.create_session("tb_sl_" + label, "spec");
        eng.prefill_chunk(ssl, prompt.data(), static_cast<int>(prompt.size()), false);
        for (std::size_t i = 0; i + 1 < first_diff; ++i) eng.decode_step_batch({&ssl}, {ref[i]}, &tv);
        eng.decode_step_batch({&ssl}, {ref[first_diff - 1]}, &tv, nullptr, nullptr, b1_sl_lg.data());
        eng.destroy_session("tb_sl_" + label);
    }
    eng.set_use_lm_shortlist(false);
    auto& sd = eng.create_session("tb_b1_" + label, "spec");
    auto& sv = eng.create_session("tb_vf_" + label, "spec");
    eng.prefill_chunk(sd, prompt.data(), static_cast<int>(prompt.size()), false);
    eng.prefill_chunk(sv, prompt.data(), static_cast<int>(prompt.size()), false);
    for (std::size_t i = 0; i + 1 < first_diff; ++i) {
        eng.decode_step_batch({&sd}, {ref[i]}, &tv);
        eng.decode_step_batch({&sv}, {ref[i]}, &tv);
    }
    eng.decode_step_batch({&sd}, {ref[first_diff - 1]}, &tv, nullptr, nullptr, b1_lg.data());
    std::vector<int64_t> vc = {ref[first_diff - 1], 1, 2, 3};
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
    eng.destroy_session("tb_b1_" + label);
    eng.destroy_session("tb_vf_" + label);
    eng.set_use_lm_shortlist(prev_sl);

    double cos_bv = cosine_f32(b1_lg.data(), ver_lg.data(), VOCAB_SIZE);
    float b1_nosl_gap = std::fabs(b1_lg[ref[first_diff]] - b1_lg[sp.gen[first_diff]]);
    float b1_sl_gap = prev_sl ? std::fabs(b1_sl_lg[ref[first_diff]] - b1_sl_lg[sp.gen[first_diff]]) : b1_nosl_gap;
    int exp_val = 0;
    std::frexp(std::max(1.0f, std::fabs(b1_lg[ref[first_diff]])), &exp_val);
    float ulp = std::ldexp(1.0f, exp_val - 8);
    std::printf("  [TIEBREAK %s] first_diff=%zu ref=%lld spec=%lld cos_fullfp8=%.6f b1_sl_gap=%.6f b1_bf16_gap=%.6f ulp=%.4f\n",
                label.c_str(), first_diff, (long long)ref[first_diff], (long long)sp.gen[first_diff],
                cos_bv, b1_sl_gap, b1_nosl_gap, ulp);
    return (cos_bv >= 0.9990 && b1_sl_gap <= 1.5f * ulp && b1_nosl_gap <= 2.0f * ulp);
}

void test_spec_and_rollback(
    Engine& eng, const std::vector<int64_t>& prompt, const std::vector<int64_t>& code_edit,
    int64_t eos_id, const std::string& tag
) {
    std::printf("\n=== [4-%s] SpeculativeDecoder Lossless Proof & GDP Rollback NegCtrl ===\n", tag.c_str());
    require(eng.speculative()->should_speculate(1), "should_speculate(1) must be true");
    require(eng.speculative()->should_speculate(2), "should_speculate(2) must be true");
    require(!eng.speculative()->should_speculate(3), "should_speculate(3) must be false");

    // Red-First NegCtrl: commit unaccepted nodes {0,1,2,3} and prove logits diverge > 1.0!
    auto& sn = eng.create_session("rb_neg", "neg");
    auto& sg = eng.create_session("rb_good", "neg");
    std::vector<float> lg_n0(VOCAB_SIZE), lg_g0(VOCAB_SIZE);
    eng.prefill_chunk(sn, prompt.data(), static_cast<int>(prompt.size()), true, lg_n0.data());
    eng.prefill_chunk(sg, prompt.data(), static_cast<int>(prompt.size()), true, lg_g0.data());
    std::vector<int64_t> bad_cands = {1104, 9999, 8888, 7777};
    eng.speculative()->verifier().verify_candidates(sn, bad_cands, nullptr, true, false);
    eng.speculative()->verifier().commit_accepted(sn, {0, 1, 2, 3});
    std::vector<float> tv = {0.0f}, lg_bad(VOCAB_SIZE), lg_good(VOCAB_SIZE);
    eng.decode_step_batch({&sn}, {1104}, &tv, nullptr, nullptr, lg_bad.data());
    eng.decode_step_batch({&sg}, {1104}, &tv, nullptr, nullptr, lg_good.data());
    float neg_diff = max_abs_f32(lg_bad.data(), lg_good.data(), VOCAB_SIZE);
    std::printf("  [NEGCTRL] Wrong GDP commit rollback diff=%.4f (>1.0 PASS)\n", neg_diff);
    require(neg_diff > 1.0f, "Rollback NegCtrl failed to diverge");
    eng.destroy_session("rb_neg");
    eng.destroy_session("rb_good");

    // Greedy 64-tok exact eq check: hybrid_k4, mtp_tree_k8, and dspark vs non-spec B=1
    auto ref64 = run_nonspec_greedy(eng, prompt, 64, eos_id);
    auto h64 = run_spec_greedy(eng, "eq_hk4", "hybrid_k4", prompt, 64, eos_id, &ref64);
    auto t64 = run_spec_greedy(eng, "eq_t8", "mtp_tree_k8", prompt, 64, eos_id, &ref64);
    auto d64 = run_spec_greedy(eng, "eq_dspark", "dspark", prompt, 64, eos_id, &ref64);
    std::printf("  Greedy64 %s hybrid_k4: eq=%d acc=%.3f tok/s=%.2f\n", tag.c_str(), (int)h64.eq_nonspec, h64.mean_acc, h64.tok_s);
    std::printf("  Greedy64 %s mtp_tree_k8: eq=%d acc=%.3f tok/s=%.2f\n", tag.c_str(), (int)t64.eq_nonspec, t64.mean_acc, t64.tok_s);
    std::printf("  Greedy64 %s dspark: eq=%d acc=%.3f tok/s=%.2f\n", tag.c_str(), (int)d64.eq_nonspec, d64.mean_acc, d64.tok_s);
    require(verify_greedy_or_tiebreak(eng, prompt, ref64, h64, tag + "_hk4"),
            "hybrid_k4 greedy 64-tok mismatch vs non-spec B=1");
    require(verify_greedy_or_tiebreak(eng, prompt, ref64, t64, tag + "_t8"),
            "mtp_tree_k8 greedy 64-tok mismatch vs non-spec B=1");
    require(verify_greedy_or_tiebreak(eng, prompt, ref64, d64, tag + "_ds"),
            "dspark greedy 64-tok mismatch vs non-spec B=1");

    // Code-edit trim/think_budget quick check
    auto& st = eng.create_session("tb_test", "spec");
    std::vector<float> lg_t(VOCAB_SIZE);
    eng.prefill_chunk(st, code_edit.data(), static_cast<int>(code_edit.size()), true, lg_t.data());
    SpecStepOpts opts;
    opts.temp = 0.0f; opts.mode = "hybrid_k4"; opts.in_think = true; opts.think_budget_left = 0;
    opts.eos_token_ids = {eos_id}; opts.max_emit = 16;
    auto sr = eng.speculative()->spec_step(st, argmax_f32(lg_t.data(), VOCAB_SIZE), st.d_last_target_h, nullptr, opts);
    require(!sr.emitted_tokens.empty() && sr.emitted_tokens.back() == TOK_END_THINK && sr.forced_close_think,
            "think_budget_left=0 failed to force [/THINK]");
    eng.destroy_session("tb_test");

    // B1 regression: unnormalized categorical rejection sampling must NOT collapse onto last_nz!
    {
        std::mt19937_64 rng(20261228ULL);
        std::vector<float> unnorm = {0.0f, 0.20f, 0.10f, 0.0f, 0.01f};
        std::array<int, 5> cnt{};
        constexpr int kDraws = 50000;
        for (int i = 0; i < kDraws; ++i) {
            int64_t idx = sample_categorical_unnorm(unnorm, rng);
            require(idx >= 0 && idx < 5, "sample_categorical_unnorm out of range");
            cnt[idx] += 1;
        }
        double f1 = static_cast<double>(cnt[1]) / kDraws;
        double f2 = static_cast<double>(cnt[2]) / kDraws;
        double f4 = static_cast<double>(cnt[4]) / kDraws;
        std::printf("  [B1 TEST] sample_categorical_unnorm f1=%.4f (exp 0.645) f2=%.4f (exp 0.323) f4=%.4f (exp 0.032)\n",
                    f1, f2, f4);
        require(cnt[0] == 0 && cnt[3] == 0, "sample_categorical_unnorm drew zero-prob index");
        require(f1 >= 0.61 && f1 <= 0.68 && f2 >= 0.29 && f2 <= 0.36 && f4 >= 0.015 && f4 <= 0.05,
                "sample_categorical_unnorm distribution skewed (collapse to last_nz?)");
    }

    // W1 regression: clamp_spec_k_for_ctx across all boundary remaining contexts
    {
        require(clamp_spec_k_for_ctx(4, 100, 100, 64) == 0, "clamp ctx_rem=0 failed");
        require(clamp_spec_k_for_ctx(4, 99, 100, 64) == 0, "clamp ctx_rem=1 failed");
        require(clamp_spec_k_for_ctx(4, 98, 100, 64) == 2, "clamp ctx_rem=2 failed");
        require(clamp_spec_k_for_ctx(4, 97, 100, 64) == 2, "clamp ctx_rem=3 failed");
        require(clamp_spec_k_for_ctx(4, 96, 100, 64) == 4, "clamp ctx_rem=4 failed");
        require(clamp_spec_k_for_ctx(8, 93, 100, 64) == 4, "clamp ctx_rem=7 failed");
        require(clamp_spec_k_for_ctx(64, 36, 100, 64) == 64, "clamp ctx_rem=64 failed");
        std::printf("  [W1 TEST] clamp_spec_k_for_ctx boundaries PASS\n");
    }

    // B1 live stochastic speculation check (suffix + mtp_chain_k4, temp=0.8, min_p=0.01)
    {
        const int free_pages_0 = eng.dsa_pool().free_pages_count();
        const int free_slots_0 = eng.gdp_pool().free_slots_count();
        std::mt19937_64 rng_s(424242ULL);

        auto run_stoch_check = [&](const std::string& sid, const std::vector<int64_t>& prm, const std::string& smode) {
            auto& ss = eng.create_session(sid, "stoch_t");
            std::vector<float> lg0(VOCAB_SIZE);
            eng.prefill_chunk(ss, prm.data(), static_cast<int>(prm.size()), true, lg0.data());
            int64_t cur = argmax_f32(lg0.data(), VOCAB_SIZE);
            std::vector<int32_t> h32;
            h32.reserve(prm.size() + 1);
            for (int64_t id : prm) h32.push_back(static_cast<int32_t>(id));
            h32.push_back(static_cast<int32_t>(cur));
            SuffixNGramMatcher matcher(h32);

            SpecStepOpts so;
            so.temp = 0.8f;
            so.min_p = 0.01f;
            so.mode = smode;
            so.eos_token_ids = {eos_id};
            so.max_emit = 16;
            so.rng = &rng_s;

            int tot_em = 0;
            for (int step = 0; step < 8; ++step) {
                auto r = eng.speculative()->spec_step(ss, cur, ss.d_last_target_h, &matcher, so);
                require(!r.emitted_tokens.empty(), "stochastic spec_step emitted empty");
                for (int64_t t : r.emitted_tokens) {
                    require(t >= 0 && t < VOCAB_SIZE, "stochastic spec_step emitted OOB token");
                }
                cur = r.emitted_tokens.back();
                tot_em += static_cast<int>(r.emitted_tokens.size());
                if (cur == eos_id) break;
            }
            eng.destroy_session(sid);
            require(tot_em > 0, "stochastic spec_step produced 0 tokens");
            return tot_em;
        };

        int em_suf = run_stoch_check("stoch_suf", code_edit, "suffix");
        int em_mtp = run_stoch_check("stoch_mtp", prompt, "mtp_chain_k4");
        require(eng.dsa_pool().free_pages_count() == free_pages_0, "stochastic spec leaked DSA pages");
        require(eng.gdp_pool().free_slots_count() == free_slots_0, "stochastic spec leaked GDP slots");
        std::printf("  [B1 LIVE] %s stochastic spec PASS (suffix=%d tok, mtp_k4=%d tok, 0 leak)\n",
                    tag.c_str(), em_suf, em_mtp);
    }

    // W8 regression: verify_candidates with is_chain=true and non-null parent_idx uses chain path cleanly
    {
        auto& sc = eng.create_session("vch_t", "spec");
        eng.prefill_chunk(sc, prompt.data(), static_cast<int>(prompt.size()), false);
        std::vector<int64_t> cands = {1104, 1104, 1104, 1104};
        std::vector<int32_t> pars = {-1, 0, 1, 2};
        auto vo = eng.speculative()->verifier().verify_candidates(sc, cands, &pars, true, false, 0.0f, 0.005f, 0);
        require(vo.logits_dev != nullptr, "verify_candidates chain-with-parents failed");
        eng.destroy_session("vch_t");
    }

    // B4 & B5 Engine unit tests (run once on FP8)
    if (tag == "FP8") {
        const int slots0 = eng.gdp_pool().free_slots_count();
        auto& sd = eng.create_session("dup_chk", "spec");
        const int slots_after_1 = eng.gdp_pool().free_slots_count();
        bool threw_dup = false;
        try { (void)eng.create_session("dup_chk", "spec"); } catch (const std::invalid_argument&) { threw_dup = true; }
        require(threw_dup && eng.gdp_pool().free_slots_count() == slots_after_1,
                "duplicate create_session must throw without leaking GDP slot");

        bool threw_neg = false, threw_hi = false;
        int64_t bad_neg = -1, bad_hi = VOCAB_SIZE;
        try { eng.prefill_chunk(sd, &bad_neg, 1, false); } catch (const std::invalid_argument&) { threw_neg = true; }
        try { eng.prefill_chunk(sd, &bad_hi, 1, false); } catch (const std::invalid_argument&) { threw_hi = true; }
        require(threw_neg && threw_hi, "prefill_chunk must reject OOB token IDs");
        eng.destroy_session("dup_chk");
        require(eng.gdp_pool().free_slots_count() == slots0, "GDP slot leak after dup/oob tests");
        std::printf("  [B4/B5 TEST] Engine duplicate session_id + OOB token rejection PASS (0 leak)\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = "all";
        std::string ref_path = "results/m07_engine_refs.bin";
        std::string json_out = "results/m07_a074_race.json";
        if (argc > 2 && std::string(argv[1]) == "--mode") {
            mode = argv[2];
            if (argc > 3) ref_path = argv[3];
            if (argc > 4) json_out = argv[4];
        } else {
            for (int i = 1; i < argc; ++i) {
                std::string a = argv[i];
                if (a.rfind("--", 0) == 0) {
                    throw std::runtime_error("Place --mode <mode> FIRST: zerolattice_test_engine --mode <mode> [refs.bin] [out.json]");
                }
            }
            if (argc > 1) ref_path = argv[1];
            if (argc > 2) json_out = argv[2];
        }
        auto ends_with = [](const std::string& s, const std::string& suf) {
            return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
        };
        if (ends_with(json_out, ".zlbin") || ends_with(json_out, ".bin") || ends_with(json_out, ".safetensors")) {
            throw std::runtime_error("Refusing to overwrite binary model/ref file as json_out: " + json_out);
        }

        if (mode == "zl2-rss") {
            EngineConfig cfg;
            cfg.kv_mode = KVMode::ZL2;
            cfg.max_ctx_tokens = 131072;
            cfg.max_active_slots = 8;
            cfg.use_l2_pin = true;
            cfg.use_stream_l2 = true;
            cfg.use_lm_shortlist = true;
            cfg.use_lm_stream_l2 = true;
            cfg.use_2stream_decode = true;
            cfg.use_pdl = false;
            cfg.gdp_1tok_vsplits = 1;
            Engine eng(cfg);
            GPUSample g = eng.guard().assert_safe();
            HostMemoryInfo hm = read_linux_host_memory();
            std::printf("[ZL2 FRESH LOAD] nvsmi=%.1f MiB rss_total=%.2f MiB engine_rss=%.2f MiB pages=%d (%.1f MiB) l2_pin=%.1f MiB\n",
                        g.vram_used_mib, hm.process_rss_mib, hm.process_rss_mib,
                        eng.dsa_pool().max_pages(), eng.dsa_pool().nbytes() / 1048576.0,
                        eng.l2_pinned_bytes() / 1048576.0);
            require(hm.process_rss_mib < 512.0, "Fresh ZL2 host RSS exceeded 512 MiB");
            std::printf("ZL2_RSS_CHECK_PASSED\n");
            return 0;
        }
        require(mode == "all", "Unknown --mode value: " + mode);

        auto refs = load_zler(ref_path);
        auto calc_refs_mib = [&]() {
            std::size_t rb = 0;
            for (const auto& kv : refs) rb += kv.second.bytes.size();
            return static_cast<double>(rb) / 1048576.0;
        };
        const double refs_mib_initial = calc_refs_mib();
        const int64_t eos_id = refs.at("meta_eos").i64()[0];
        auto to_vec = [](const RefBlob& b) { return std::vector<int64_t>(b.i64(), b.i64() + b.n_elems()); };
        auto prompt_128 = to_vec(refs.at("prompt_128"));
        auto forced_16 = to_vec(refs.at("forced_16"));
        auto novel_0 = to_vec(refs.at("novel_0"));
        auto novel_1 = to_vec(refs.at("novel_1"));
        auto code_edit = to_vec(refs.at("code_edit"));
        std::printf("Loaded %s (eos=%lld, novel0=%zu, novel1=%zu, edit=%zu)\n",
                    ref_path.c_str(), (long long)eos_id, novel_0.size(), novel_1.size(), code_edit.size());

        // 1. Standalone Split-V gdp_1tok parity & microbench
        test_gdp_splitv();
        release_kernel_scratches();

        // Synthetic 128k prompt for ctx=128k decode benchmark
        std::vector<int64_t> prompt_128k(110187);
        prompt_128k[0] = 1;
        for (std::size_t i = 1; i < prompt_128k.size(); ++i) prompt_128k[i] = 100 + ((i * 131 + 17) % 12000);

        struct RaceWinner {
            std::string name;
            bool use_2s = true;
            int vsplits = 1;
            bool use_pdl = false;
            bool use_l2_pin = true;
            bool use_sl2 = true;
            double b1_stream_tok_s = 0.0;
            double b1_graph_tok_s = 0.0;
            double b8_stream_agg_tok_s = 0.0;
            double b8_graph_agg_tok_s = 0.0;
        } winner;

        std::vector<BenchRow> all_rows;
        std::vector<SpecBenchOut> all_specs;

        // ================================================================
        // FP8 ENGINE: Parity + Pools + Spec + IMPROVE Race + 128k
        // ================================================================
        {
            EngineConfig cfg;
            cfg.kv_mode = KVMode::FP8;
            cfg.max_ctx_tokens = 131072;
            cfg.max_active_slots = 8;
            cfg.use_l2_pin = true;
            cfg.use_stream_l2 = true;
            cfg.use_lm_shortlist = true;
            cfg.use_lm_stream_l2 = true;
            cfg.use_2stream_decode = true;
            cfg.use_pdl = false;
            cfg.gdp_1tok_vsplits = 1;

            Engine eng(cfg);
            GPUSample g_load = eng.guard().assert_safe();
            HostMemoryInfo hm = read_linux_host_memory();
            double refs_mib = calc_refs_mib();
            double engine_rss = hm.process_rss_mib - refs_mib;
            std::printf("\n[FP8 LOAD] nvsmi=%.1f MiB rss_total=%.2f MiB refs=%.2f MiB engine_rss=%.2f MiB pages=%d (%.1f MiB) l2_pin=%.1f MiB\n",
                        g_load.vram_used_mib, hm.process_rss_mib, refs_mib, engine_rss, eng.dsa_pool().max_pages(),
                        eng.dsa_pool().nbytes() / 1048576.0, eng.l2_pinned_bytes() / 1048576.0);
            require(engine_rss < 512.0 && hm.process_rss_mib < 670.0, "host RSS exceeded budget");

            // 2a. Full-model parity vs Python EngineV3 on un-chopped novel_0 (FP8 B=1, 1t isolation, no_sl, B=4, B=3)
            std::printf("\n=== [2-FP8] Full-Model Parity vs Python engine_v3 (novel_0=%zu tok) ===\n", novel_0.size());
            {
                auto& s1 = eng.create_session("par1", "par");
                std::vector<float> lg_pf(VOCAB_SIZE), lg_step(VOCAB_SIZE);
                std::vector<float> cpp_pf_steps((std::size_t)16 * VOCAB_SIZE);
                eng.prefill_chunk(s1, novel_0.data(), static_cast<int>(novel_0.size()), true, lg_pf.data());
                const float* pf_ref = refs.at("fp8_b1_pf_logits").f32();
                double pf_cos = cosine_f32(lg_pf.data(), pf_ref, VOCAB_SIZE);
                double pf_rel = rel_err_f32(lg_pf.data(), pf_ref, VOCAB_SIZE);
                float pf_max = max_abs_f32(lg_pf.data(), pf_ref, VOCAB_SIZE);
                std::printf("  [C++ pf vs Py rowfp8_pf] pf_cos=%.6f rel=%.6f max_abs=%.6f top1=%lld==%lld\n",
                            pf_cos, pf_rel, pf_max,
                            (long long)argmax_f32(lg_pf.data(), VOCAB_SIZE),
                            (long long)argmax_f32(pf_ref, VOCAB_SIZE));
                std::vector<float> tv = {0.0f};
                double sum_cos = 0.0, min_cos = 1.0, sum_rel = 0.0;
                double sl_step0_cos = 0.0;
                int top1_ok = 0;
                const float* step_ref = refs.at("fp8_b1_step_logits").f32();
                const int64_t* t1_ref = refs.at("fp8_b1_step_top1").i64();
                for (int t = 0; t < 16; ++t) {
                    eng.decode_step_batch({&s1}, {forced_16[t]}, &tv, nullptr, nullptr, lg_step.data());
                    std::memcpy(cpp_pf_steps.data() + (std::size_t)t * VOCAB_SIZE, lg_step.data(), VOCAB_SIZE * sizeof(float));
                    const float* ref_t = step_ref + (std::size_t)t * VOCAB_SIZE;
                    double c = cosine_f32(lg_step.data(), ref_t, VOCAB_SIZE);
                    double r = rel_err_f32(lg_step.data(), ref_t, VOCAB_SIZE);
                    if (t == 0) sl_step0_cos = c;
                    sum_cos += c; min_cos = std::min(min_cos, c); sum_rel += r;
                    int64_t got_t1 = argmax_f32(lg_step.data(), VOCAB_SIZE);
                    if (got_t1 == t1_ref[t]) ++top1_ok;
                    else std::printf("    [pf vs rowfp8] step %d MISMATCH got=%lld ref=%lld cos=%.6f\n",
                                     t, (long long)got_t1, (long long)t1_ref[t], c);
                }
                std::printf("  [C++ pf vs Py rowfp8_pf] 16-step mean_cos=%.6f min_cos=%.6f mean_rel=%.6f top1=%d/16\n",
                            sum_cos / 16.0, min_cos, sum_rel / 16.0, top1_ok);
                eng.destroy_session("par1");

                // 3-way isolation: C++ 1t vs Py 1t AND C++ pf vs Py 1t
                const float* py1t_pf = refs.at("fp8_1t_pf_logits").f32();
                const float* py1t_steps = refs.at("fp8_1t_step_logits").f32();
                auto& s1t = eng.create_session("par1_1t", "par");
                eng.prefill_chunk(s1t, &novel_0[0], 1, false);
                std::vector<float> lg_1t_pf(VOCAB_SIZE);
                for (std::size_t i = 1; i < novel_0.size(); ++i) {
                    float* dst = (i + 1 == novel_0.size()) ? lg_1t_pf.data() : nullptr;
                    eng.decode_step_batch({&s1t}, {novel_0[i]}, &tv, nullptr, nullptr, dst);
                }
                double c1t_pf = cosine_f32(lg_1t_pf.data(), py1t_pf, VOCAB_SIZE);
                double r1t_pf = rel_err_f32(lg_1t_pf.data(), py1t_pf, VOCAB_SIZE);
                std::printf("  [C++ 1t vs Py 1t]        pf_cos=%.6f rel=%.6f top1=%lld==%lld\n",
                            c1t_pf, r1t_pf,
                            (long long)argmax_f32(lg_1t_pf.data(), VOCAB_SIZE),
                            (long long)argmax_f32(py1t_pf, VOCAB_SIZE));
                double s1t_cos = 0.0, m1t_cos = 1.0, s1t_rel = 0.0; int ok1t = 0;
                double sp1_cos = 0.0, mp1_cos = 1.0, sp1_rel = 0.0; int okp1 = 0;
                for (int t = 0; t < 16; ++t) {
                    eng.decode_step_batch({&s1t}, {forced_16[t]}, &tv, nullptr, nullptr, lg_step.data());
                    const float* r1t = py1t_steps + (std::size_t)t * VOCAB_SIZE;
                    double c1 = cosine_f32(lg_step.data(), r1t, VOCAB_SIZE);
                    double rl1 = rel_err_f32(lg_step.data(), r1t, VOCAB_SIZE);
                    s1t_cos += c1; m1t_cos = std::min(m1t_cos, c1); s1t_rel += rl1;
                    int64_t gt1 = argmax_f32(lg_step.data(), VOCAB_SIZE);
                    int64_t rt1 = argmax_f32(r1t, VOCAB_SIZE);
                    if (gt1 == rt1) ++ok1t;
                    else std::printf("    [1t vs 1t] step %d MISMATCH got=%lld ref=%lld cos=%.6f\n",
                                     t, (long long)gt1, (long long)rt1, c1);

                    const float* pf_t = cpp_pf_steps.data() + (std::size_t)t * VOCAB_SIZE;
                    double cp = cosine_f32(pf_t, r1t, VOCAB_SIZE);
                    double rlp = rel_err_f32(pf_t, r1t, VOCAB_SIZE);
                    sp1_cos += cp; mp1_cos = std::min(mp1_cos, cp); sp1_rel += rlp;
                    if (argmax_f32(pf_t, VOCAB_SIZE) == rt1) ++okp1;
                }
                eng.destroy_session("par1_1t");
                std::printf("  [C++ 1t vs Py 1t]        16-step mean_cos=%.6f min_cos=%.6f mean_rel=%.6f top1=%d/16\n",
                            s1t_cos / 16.0, m1t_cos, s1t_rel / 16.0, ok1t);
                std::printf("  [C++ pf vs Py 1t]        16-step mean_cos=%.6f min_cos=%.6f mean_rel=%.6f top1=%d/16\n",
                            sp1_cos / 16.0, mp1_cos, sp1_rel / 16.0, okp1);

                // Quick 1-step use_lm_shortlist=false check (exact top-1 survivor equivalence)
                eng.set_use_lm_shortlist(false);
                auto& snosl = eng.create_session("par1_nosl", "par");
                eng.prefill_chunk(snosl, novel_0.data(), static_cast<int>(novel_0.size()), false);
                eng.decode_step_batch({&snosl}, {forced_16[0]}, &tv, nullptr, nullptr, lg_step.data());
                double nosl_c0 = cosine_f32(lg_step.data(), step_ref, VOCAB_SIZE);
                int64_t sl_t0 = argmax_f32(cpp_pf_steps.data(), VOCAB_SIZE);
                int64_t nosl_t0 = argmax_f32(lg_step.data(), VOCAB_SIZE);
                float sl_bf16_t0 = __bfloat162float(__float2bfloat16(cpp_pf_steps[sl_t0]));
                float top1_diff = std::fabs(sl_bf16_t0 - lg_step[nosl_t0]);
                std::printf("  [C++ pf sl vs no_sl step0] top1=%lld==%lld bf16_top1_diff=%.6f (nosl_vs_py=%.6f sl_vs_py=%.6f)\n",
                            (long long)sl_t0, (long long)nosl_t0, top1_diff, nosl_c0, sl_step0_cos);
                eng.destroy_session("par1_nosl");
                eng.set_use_lm_shortlist(true);

                require(sl_t0 == nosl_t0 && top1_diff <= 1e-4f, "lm_shortlist top1 mismatch vs exact FP8 (bf16-rounded)");
                require(s1t_cos / 16.0 >= 0.9995 && ok1t == 16, "C++ 1t vs Py 1t decode parity failed");
                require(sp1_cos / 16.0 >= 0.9988 && okp1 == 16, "C++ pf vs Py 1t prefill-state parity failed");
                require(pf_cos >= 0.994, "FP8 B=1 prefill cos too low");
                require(sum_cos / 16.0 >= 0.9990 && top1_ok == 16, "FP8 B=1 16-step parity failed");

                // B=4 full-FP8 parity vs b4_ref, then B=4 shortlist exact top-1 + bf16 diff vs full-FP8
                eng.set_use_lm_shortlist(false);
                std::vector<SessionState*> s4;
                for (int i = 0; i < 4; ++i) {
                    auto& s = eng.create_session("par4_" + std::to_string(i), "par");
                    eng.prefill_chunk(s, novel_0.data(), static_cast<int>(novel_0.size()), false);
                    s4.push_back(&s);
                }
                std::vector<float> lg4((std::size_t)4 * VOCAB_SIZE), tv4(4, 0.0f);
                std::vector<float> nosl_t1_val(64, 0.0f);
                const float* b4_ref = refs.at("fp8_b4_step_logits").f32();
                const int64_t* b4_t1 = refs.at("fp8_b4_step_top1").i64();
                double s4_cos = 0.0, m4_cos = 1.0; int ok4 = 0;
                for (int t = 0; t < 16; ++t) {
                    eng.decode_step_batch(s4, std::vector<int64_t>(4, forced_16[t]), &tv4, nullptr, nullptr, lg4.data());
                    for (int b = 0; b < 4; ++b) {
                        const float* row = lg4.data() + (std::size_t)b * VOCAB_SIZE;
                        const float* r = b4_ref + ((std::size_t)t * 4 + b) * VOCAB_SIZE;
                        double c = cosine_f32(row, r, VOCAB_SIZE);
                        s4_cos += c; m4_cos = std::min(m4_cos, c);
                        int64_t am = argmax_f32(row, VOCAB_SIZE);
                        nosl_t1_val[t * 4 + b] = row[am];
                        if (am == b4_t1[t * 4 + b]) ++ok4;
                    }
                }
                std::printf("  FP8 B=4 16-step full-FP8 mean_cos=%.6f min_cos=%.6f top1=%d/64\n", s4_cos / 64.0, m4_cos, ok4);
                require(s4_cos / 64.0 >= 0.9990 && ok4 == 64, "FP8 B=4 16-step full-FP8 parity failed");
                for (int i = 0; i < 4; ++i) eng.destroy_session("par4_" + std::to_string(i));

                eng.set_use_lm_shortlist(true);
                std::vector<SessionState*> s4sl;
                for (int i = 0; i < 4; ++i) {
                    auto& s = eng.create_session("par4sl_" + std::to_string(i), "par");
                    eng.prefill_chunk(s, novel_0.data(), static_cast<int>(novel_0.size()), false);
                    s4sl.push_back(&s);
                }
                int ok4_sl = 0;
                float max_diff4 = 0.0f;
                for (int t = 0; t < 16; ++t) {
                    eng.decode_step_batch(s4sl, std::vector<int64_t>(4, forced_16[t]), &tv4, nullptr, nullptr, lg4.data());
                    for (int b = 0; b < 4; ++b) {
                        const float* row = lg4.data() + (std::size_t)b * VOCAB_SIZE;
                        int64_t am = argmax_f32(row, VOCAB_SIZE);
                        if (am == b4_t1[t * 4 + b]) ++ok4_sl;
                        float sl_bf16 = __bfloat162float(__float2bfloat16(row[am]));
                        float diff = std::fabs(sl_bf16 - nosl_t1_val[t * 4 + b]);
                        if (diff > max_diff4) max_diff4 = diff;
                    }
                }
                std::printf("  FP8 B=4 16-step shortlist top1=%d/64 max_top1_bf16_diff=%.6f\n", ok4_sl, max_diff4);
                require(ok4_sl == 64 && max_diff4 <= 1e-4f, "FP8 B=4 16-step shortlist parity failed");
                for (int i = 0; i < 4; ++i) eng.destroy_session("par4sl_" + std::to_string(i));

                // B=3 non-pow2 vs B=1 ref
                std::vector<SessionState*> s3;
                for (int i = 0; i < 3; ++i) {
                    auto& s = eng.create_session("par3_" + std::to_string(i), "par");
                    eng.prefill_chunk(s, novel_0.data(), static_cast<int>(novel_0.size()), false);
                    s3.push_back(&s);
                }
                std::vector<float> lg3((std::size_t)3 * VOCAB_SIZE), tv3(3, 0.0f);
                int ok3 = 0;
                for (int t = 0; t < 16; ++t) {
                    eng.decode_step_batch(s3, std::vector<int64_t>(3, forced_16[t]), &tv3, nullptr, nullptr, lg3.data());
                    for (int b = 0; b < 3; ++b) {
                        if (argmax_f32(lg3.data() + (std::size_t)b * VOCAB_SIZE, VOCAB_SIZE) == t1_ref[t]) ++ok3;
                    }
                }
                std::printf("  FP8 B=3 non-pow2 16-step top1_vs_b1=%d/48\n", ok3);
                require(ok3 == 48, "FP8 B=3 non-pow2 parity failed");
                for (int i = 0; i < 3; ++i) eng.destroy_session("par3_" + std::to_string(i));
            }
            refs.erase("fp8_b1_pf_logits");
            refs.erase("fp8_b1_step_logits");
            refs.erase("fp8_b1_step_top1");
            refs.erase("fp8_1t_pf_logits");
            refs.erase("fp8_1t_step_logits");
            refs.erase("fp8_b4_step_logits");
            refs.erase("fp8_b4_step_top1");

            // 3. Pools / PrefixCache / Swapper
            test_pools_cache_swapper_negctrls(eng, prompt_128, "FP8");

            // 4. SpeculativeDecoder parity & rollback NegCtrl
            test_spec_and_rollback(eng, prompt_128, code_edit, eos_id, "FP8");

            // 5. IMPROVE Race on FP8 (PDL parity check + Split-V + 2-stream + L2-pin)
            std::printf("\n=== [5-FP8] IMPROVE Race (64 warmup steps, 128 bench steps) ===\n");
            // First verify exact PDL parity (PDL=on vs PDL=off)
            std::vector<float> lg_nopdl(VOCAB_SIZE), lg_pdl(VOCAB_SIZE);
            bool pdl_ok = false;
            {
                auto& s = eng.create_session("pdl_chk", "race");
                eng.prefill_chunk(s, prompt_128.data(), 128, false);
                std::vector<float> tv = {0.0f};
                eng.set_use_pdl(false);
                eng.decode_step_batch({&s}, {1104}, &tv, nullptr, nullptr, lg_nopdl.data());
                eng.destroy_session("pdl_chk");

                auto& s2 = eng.create_session("pdl_chk2", "race");
                eng.prefill_chunk(s2, prompt_128.data(), 128, false);
                try {
                    eng.set_use_pdl(true);
                    eng.decode_step_batch({&s2}, {1104}, &tv, nullptr, nullptr, lg_pdl.data());
                    float pd = max_abs_f32(lg_nopdl.data(), lg_pdl.data(), VOCAB_SIZE);
                    std::printf("  [PDL PARITY] max_abs=%.6f top1=%lld==%lld\n",
                                pd, (long long)argmax_f32(lg_nopdl.data(), VOCAB_SIZE),
                                (long long)argmax_f32(lg_pdl.data(), VOCAB_SIZE));
                    pdl_ok = (pd <= 1e-3f);
                } catch (const std::exception& e) {
                    std::printf("  [PDL DISABLED] exception: %s\n", e.what());
                    pdl_ok = false;
                }
                eng.destroy_session("pdl_chk2");
            }

            struct Cand { const char* name; bool use_2s; int vs; bool pdl; bool l2; bool sl2; };
            std::vector<Cand> cands = {
                {"2s_v1_nopdl",        true,  1, false, true,  true},
                {"2s_vauto_nopdl",     true,  0, false, true,  true},
                {"2s_v4_nopdl",        true,  4, false, true,  true},
                {"2s_v8_nopdl",        true,  8, false, true,  true},
                {"2s_v1_pdl",          true,  1, true,  true,  true},
                {"2s_vauto_pdl",       true,  0, true,  true,  true},
                {"1s_vauto_nopdl",     false, 0, false, true,  true},
                {"2s_vauto_nol2_nosl", true,  0, false, false, false},
            };
            // Untimed thermal/clock prime so candidate 1 does not get a cold 434 W burst advantage
            eng.set_use_2stream_decode(true);
            eng.set_gdp_1tok_vsplits(1);
            eng.set_use_pdl(false);
            eng.set_use_l2_pin(true);
            eng.set_use_stream_l2(true);
            (void)bench_decode_batch(eng, "prime", prompt_128, 1, 64, 16);
            for (const auto& c : cands) {
                if (c.pdl && !pdl_ok) continue;
                eng.set_use_2stream_decode(c.use_2s);
                eng.set_gdp_1tok_vsplits(c.vs);
                eng.set_use_pdl(c.pdl);
                eng.set_use_l2_pin(c.l2);
                eng.set_use_stream_l2(c.sl2);
                auto r1 = bench_decode_batch(eng, std::string("fp8_") + c.name + "_B1", prompt_128, 1, 64, 128);
                auto r8 = bench_decode_batch(eng, std::string("fp8_") + c.name + "_B8", prompt_128, 8, 64, 64);
                all_rows.push_back(r1); all_rows.push_back(r8);
                std::printf("  %-18s B1=%.2f/s (graph=%.2f/s, %.3f/%.3f ms, %.1f W, %.1f C) | B8=%.2f agg (graph=%.2f, %.3f ms, %.1f MiB)\n",
                            c.name, r1.per_stream_tok_s, r1.graph_per_tok_s, r1.ms, r1.graph_ms, r1.power_w, r1.temp_c,
                            r8.agg_tok_s, r8.graph_agg_tok_s, r8.ms, r8.nvsmi_mib);
                if (r1.graph_per_tok_s > winner.b1_graph_tok_s) {
                    winner = {
                        c.name, c.use_2s, c.vs, c.pdl, c.l2, c.sl2,
                        r1.per_stream_tok_s, r1.graph_per_tok_s,
                        r8.agg_tok_s, r8.graph_agg_tok_s,
                    };
                }
            }
            std::printf("  >>> WINNER: %s (B1_stream=%.2f B1_graph=%.2f tok/s, B8_stream=%.2f B8_graph=%.2f agg)\n",
                        winner.name.c_str(), winner.b1_stream_tok_s, winner.b1_graph_tok_s,
                        winner.b8_stream_agg_tok_s, winner.b8_graph_agg_tok_s);

            // Apply winner & run full FP8 curve (B=1,2,4,8 + ctx_128k B=1)
            eng.set_use_2stream_decode(winner.use_2s);
            eng.set_gdp_1tok_vsplits(winner.vsplits);
            eng.set_use_pdl(winner.use_pdl);
            eng.set_use_l2_pin(winner.use_l2_pin);
            eng.set_use_stream_l2(winner.use_sl2);
            for (int B : {2, 4}) {
                auto rb = bench_decode_batch(eng, "fp8_win_B" + std::to_string(B), prompt_128, B, 64, 64);
                all_rows.push_back(rb);
                std::printf("  fp8_win_B%d: %.2f/s per, %.2f agg (graph=%.2f agg, %.3f ms, %.1f MiB)\n",
                            B, rb.per_stream_tok_s, rb.agg_tok_s, rb.graph_agg_tok_s, rb.ms, rb.nvsmi_mib);
            }
            auto r128k = bench_decode_batch(eng, "fp8_win_128k_B1", prompt_128k, 1, 64, 64);
            all_rows.push_back(r128k);
            std::printf("  fp8_win_128k_B1: %.2f tok/s (graph=%.2f, %.3f ms, %.1f W, %.1f C, %.1f MiB)\n",
                        r128k.per_stream_tok_s, r128k.graph_per_tok_s, r128k.ms, r128k.power_w, r128k.temp_c, r128k.nvsmi_mib);

            // SpeculativeDecoder FP8 accepted-only benchmarks (pre-warmed graphs matching bench_m06_spec_race.py!)
            std::printf("\n=== [5-FP8-SPEC] Accepted-Only Speculative Benchmarks ===\n");
            warm_spec_graphs(eng, prompt_128, eos_id, true);
            auto n0 = run_spec_greedy(eng, "fp8_novel0", "hybrid_k4", novel_0, 192, eos_id, nullptr, false);
            auto n1 = run_spec_greedy(eng, "fp8_novel1", "hybrid_k4", novel_1, 192, eos_id, nullptr, false);
            auto ce_ref = run_nonspec_greedy(eng, code_edit, 512, eos_id);
            auto ce = run_spec_greedy(eng, "fp8_edit", "hybrid_k4", code_edit, 512, eos_id, &ce_ref, true);
            auto ce_ds = run_spec_greedy(eng, "fp8_edit_dspark", "dspark", code_edit, 512, eos_id, &ce_ref, true);
            all_specs.push_back(n0); all_specs.push_back(n1); all_specs.push_back(ce);
            std::printf("  FP8 novel0 (hybrid_k4): %.2f tok/s (acc=%.3f, n=%zu, el=%.3fs)\n", n0.tok_s, n0.mean_acc, n0.gen.size(), n0.elapsed_s);
            std::printf("  FP8 novel1 (hybrid_k4): %.2f tok/s (acc=%.3f, n=%zu, el=%.3fs)\n", n1.tok_s, n1.mean_acc, n1.gen.size(), n1.elapsed_s);
            std::printf("  FP8 code_edit (hybrid_k4, post-think): %.2f tok/s (acc=%.3f, eq=%d, n=%zu, el=%.3fs)\n",
                        ce.tok_s, ce.mean_acc, (int)ce.eq_nonspec, ce.gen.size(), ce.elapsed_s);
            std::printf("  FP8 code_edit (dspark, post-think): %.2f tok/s (acc=%.3f, eq=%d, n=%zu, el=%.3fs)\n",
                        ce_ds.tok_s, ce_ds.mean_acc, (int)ce_ds.eq_nonspec, ce_ds.gen.size(), ce_ds.elapsed_s);
            require(ce.eq_nonspec, "FP8 code_edit greedy mismatch vs non-spec");
            require(ce_ds.eq_nonspec, "FP8 code_edit dspark greedy mismatch vs non-spec");
            require(eng.dsa_pool().free_pages_count() == eng.dsa_pool().max_pages() - 1, "FP8 page leak at close");
        }
        release_kernel_scratches();
        malloc_trim(0);

        // ================================================================
        // ZL2 ENGINE: Parity + Pools + Spec + Winner Curve + 128k
        // ================================================================
        {
            EngineConfig cfg;
            cfg.kv_mode = KVMode::ZL2;
            cfg.max_ctx_tokens = 131072;
            cfg.max_active_slots = 8;
            cfg.use_l2_pin = winner.use_l2_pin;
            cfg.use_stream_l2 = winner.use_sl2;
            cfg.use_lm_shortlist = true;
            cfg.use_lm_stream_l2 = true;
            cfg.use_2stream_decode = winner.use_2s;
            cfg.use_pdl = winner.use_pdl;
            cfg.gdp_1tok_vsplits = winner.vsplits;

            Engine eng(cfg);
            GPUSample g_load = eng.guard().assert_safe();
            HostMemoryInfo hm = read_linux_host_memory();
            double zrefs_mib = calc_refs_mib();
            double zengine_rss = hm.process_rss_mib - zrefs_mib;
            std::printf("\n[ZL2 LOAD] nvsmi=%.1f MiB rss_total=%.2f MiB refs=%.2f MiB engine_rss=%.2f MiB (init_refs=%.2f MiB) pages=%d (%.1f MiB) l2_pin=%.1f MiB\n",
                        g_load.vram_used_mib, hm.process_rss_mib, zrefs_mib, zengine_rss, refs_mib_initial, eng.dsa_pool().max_pages(),
                        eng.dsa_pool().nbytes() / 1048576.0, eng.l2_pinned_bytes() / 1048576.0);
            require(hm.process_rss_mib < 1024.0, "ZL2 multi-engine host RSS exceeded 1024 MiB");

            std::printf("\n=== [2-ZL2] Full-Model Parity vs Python engine_v3 (novel_0=%zu tok) ===\n", novel_0.size());
            {
                auto& s1 = eng.create_session("zpar1", "par");
                std::vector<float> lg_pf(VOCAB_SIZE), lg_step(VOCAB_SIZE);
                eng.prefill_chunk(s1, novel_0.data(), static_cast<int>(novel_0.size()), true, lg_pf.data());
                const float* pf_ref = refs.at("zl2_b1_pf_logits").f32();
                double pf_cos = cosine_f32(lg_pf.data(), pf_ref, VOCAB_SIZE);
                std::printf("  ZL2 B=1 prefill cos=%.6f top1=%lld==%lld\n",
                            pf_cos, (long long)argmax_f32(lg_pf.data(), VOCAB_SIZE),
                            (long long)argmax_f32(pf_ref, VOCAB_SIZE));
                require(pf_cos >= 0.992 && argmax_f32(lg_pf.data(), VOCAB_SIZE) == argmax_f32(pf_ref, VOCAB_SIZE),
                        "ZL2 B=1 prefill parity failed");

                std::vector<float> tv = {0.0f};
                double sum_cos = 0.0, min_cos = 1.0; int top1_ok = 0;
                const float* step_ref = refs.at("zl2_b1_step_logits").f32();
                const int64_t* t1_ref = refs.at("zl2_b1_step_top1").i64();
                for (int t = 0; t < 16; ++t) {
                    eng.decode_step_batch({&s1}, {forced_16[t]}, &tv, nullptr, nullptr, lg_step.data());
                    double c = cosine_f32(lg_step.data(), step_ref + (std::size_t)t * VOCAB_SIZE, VOCAB_SIZE);
                    sum_cos += c; min_cos = std::min(min_cos, c);
                    if (argmax_f32(lg_step.data(), VOCAB_SIZE) == t1_ref[t]) ++top1_ok;
                }
                std::printf("  ZL2 B=1 16-step mean_cos=%.6f min_cos=%.6f top1=%d/16\n", sum_cos / 16.0, min_cos, top1_ok);
                require(sum_cos / 16.0 >= 0.998 && top1_ok >= 15, "ZL2 B=1 16-step parity failed");
                eng.destroy_session("zpar1");
            }
            refs.erase("zl2_b1_pf_logits");
            refs.erase("zl2_b1_step_logits");
            refs.erase("zl2_b1_step_top1");

            test_pools_cache_swapper_negctrls(eng, prompt_128, "ZL2");
            test_spec_and_rollback(eng, prompt_128, code_edit, eos_id, "ZL2");

            std::printf("\n=== [5-ZL2] Winner Curve & Spec Benchmarks ===\n");
            for (int B : {1, 2, 4, 8}) {
                auto rb = bench_decode_batch(eng, "zl2_win_B" + std::to_string(B), prompt_128, B, 64, B == 1 ? 128 : 64);
                all_rows.push_back(rb);
                std::printf("  zl2_win_B%d: %.2f/s per, %.2f agg (graph=%.2f agg, %.3f ms, %.1f W, %.1f C, %.1f MiB)\n",
                            B, rb.per_stream_tok_s, rb.agg_tok_s, rb.graph_agg_tok_s, rb.ms, rb.power_w, rb.temp_c, rb.nvsmi_mib);
            }
            auto zr128k = bench_decode_batch(eng, "zl2_win_128k_B1", prompt_128k, 1, 64, 64);
            all_rows.push_back(zr128k);
            std::printf("  zl2_win_128k_B1: %.2f tok/s (graph=%.2f, %.3f ms, %.1f W, %.1f C, %.1f MiB)\n",
                        zr128k.per_stream_tok_s, zr128k.graph_per_tok_s, zr128k.ms, zr128k.power_w, zr128k.temp_c, zr128k.nvsmi_mib);

            warm_spec_graphs(eng, prompt_128, eos_id, false);
            auto zn0 = run_spec_greedy(eng, "zl2_novel0", "hybrid_k4", novel_0, 192, eos_id, nullptr, false);
            auto zn1 = run_spec_greedy(eng, "zl2_novel1", "hybrid_k4", novel_1, 192, eos_id, nullptr, false);
            auto zce_ref = run_nonspec_greedy(eng, code_edit, 512, eos_id);
            auto zce = run_spec_greedy(eng, "zl2_edit", "hybrid_k4", code_edit, 512, eos_id, &zce_ref, true);
            all_specs.push_back(zn0); all_specs.push_back(zn1); all_specs.push_back(zce);
            std::printf("  ZL2 novel0 (hybrid_k4): %.2f tok/s (acc=%.3f)\n", zn0.tok_s, zn0.mean_acc);
            std::printf("  ZL2 novel1 (hybrid_k4): %.2f tok/s (acc=%.3f)\n", zn1.tok_s, zn1.mean_acc);
            std::printf("  ZL2 code_edit (hybrid_k4, post-think): %.2f tok/s (acc=%.3f, eq=%d)\n",
                        zce.tok_s, zce.mean_acc, (int)zce.eq_nonspec);
            require(zce.eq_nonspec, "ZL2 code_edit greedy mismatch vs non-spec");
            require(eng.dsa_pool().free_pages_count() == eng.dsa_pool().max_pages() - 1, "ZL2 page leak at close");
        }
        release_kernel_scratches();

        // Write JSON telemetry summary
        {
            std::ofstream jf(json_out);
            jf << "{\n  \"winner\": {\"name\": \"" << winner.name
               << "\", \"use_2stream_decode\": " << (winner.use_2s ? "true" : "false")
               << ", \"gdp_1tok_vsplits\": " << winner.vsplits
               << ", \"use_pdl\": " << (winner.use_pdl ? "true" : "false")
               << ", \"use_l2_pin\": " << (winner.use_l2_pin ? "true" : "false")
               << ", \"use_stream_l2\": " << (winner.use_sl2 ? "true" : "false")
               << ", \"fp8_b1_tok_s\": " << winner.b1_graph_tok_s
               << ", \"fp8_b1_stream_tok_s\": " << winner.b1_stream_tok_s
               << ", \"fp8_b1_graph_tok_s\": " << winner.b1_graph_tok_s
               << ", \"fp8_b8_agg_tok_s\": " << winner.b8_graph_agg_tok_s
               << ", \"fp8_b8_stream_agg_tok_s\": " << winner.b8_stream_agg_tok_s
               << ", \"fp8_b8_graph_agg_tok_s\": " << winner.b8_graph_agg_tok_s << "},\n";
            jf << "  \"rows\": [\n";
            for (std::size_t i = 0; i < all_rows.size(); ++i) {
                const auto& r = all_rows[i];
                jf << "    {\"label\": \"" << r.label << "\", \"B\": " << r.B << ", \"ctx\": " << r.ctx
                   << ", \"ms\": " << r.ms << ", \"per_stream_tok_s\": " << r.per_stream_tok_s
                   << ", \"agg_tok_s\": " << r.agg_tok_s
                   << ", \"graph_ms\": " << r.graph_ms << ", \"graph_per_tok_s\": " << r.graph_per_tok_s
                   << ", \"graph_agg_tok_s\": " << r.graph_agg_tok_s
                   << ", \"power_w\": " << r.power_w
                   << ", \"temp_c\": " << r.temp_c << ", \"nvsmi_mib\": " << r.nvsmi_mib << "}"
                   << (i + 1 < all_rows.size() ? "," : "") << "\n";
            }
            jf << "  ],\n  \"spec\": [\n";
            for (std::size_t i = 0; i < all_specs.size(); ++i) {
                const auto& s = all_specs[i];
                jf << "    {\"name\": \"" << s.name << "\", \"mode\": \"" << s.mode
                   << "\", \"emitted\": " << s.emitted << ", \"elapsed_s\": " << s.elapsed_s
                   << ", \"tok_s\": " << s.tok_s << ", \"mean_acc\": " << s.mean_acc
                   << ", \"eq_nonspec\": " << (s.eq_nonspec ? "true" : "false") << "}"
                   << (i + 1 < all_specs.size() ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
        }

        // Enforce WALL speed gates strictly
        std::printf("\n=== [6] A07.4 WALL Gate Summary ===\n");
        std::printf("  FP8 B1_stream=%.2f B1_graph=%.2f (gate max>=305)  FP8 B8_stream=%.2f B8_graph=%.2f (gate both>=1600)\n",
                    winner.b1_stream_tok_s, winner.b1_graph_tok_s,
                    winner.b8_stream_agg_tok_s, winner.b8_graph_agg_tok_s);
        std::printf("  Saved JSON: %s\n", json_out.c_str());
        require(std::max(winner.b1_stream_tok_s, winner.b1_graph_tok_s) >= 305.0,
                "FP8 B1 WALL speed gate failed (<305 tok/s)");
        require(winner.b8_stream_agg_tok_s >= 1600.0 && winner.b8_graph_agg_tok_s >= 1600.0,
                "FP8 B8_agg WALL speed gate failed (<1600 tok/s)");
        std::printf("ALL_M07_ENGINE_TESTS_PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
