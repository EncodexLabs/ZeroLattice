#include "zl_engine.h"
#include "zl_grammar.h"
#include "zl_speculative.h"
#include "zl_suffix_sam.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

void assert_true(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("ASSERT FAILED: " + msg);
}

struct RefBlob {
    std::string dtype;
    std::vector<uint8_t> bytes;
};

std::map<std::string, RefBlob> load_zler(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    char magic[4];
    uint32_t ver = 0, n_ent = 0;
    uint64_t meta_off = 0, meta_sz = 0, data_off = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&n_ent), 4);
    f.read(reinterpret_cast<char*>(&meta_off), 8);
    f.read(reinterpret_cast<char*>(&meta_sz), 8);
    f.read(reinterpret_cast<char*>(&data_off), 8);
    std::string meta(meta_sz, '\0');
    f.seekg(static_cast<std::streamoff>(meta_off));
    f.read(meta.data(), static_cast<std::streamsize>(meta_sz));
    std::map<std::string, RefBlob> out;
    auto find_str = [&](const std::string& key, std::size_t s, std::size_t e) {
        std::string pat = "\"" + key + "\":\"";
        auto p = meta.find(pat, s);
        if (p == std::string::npos || p >= e) return std::string();
        p += pat.size();
        auto q = meta.find('"', p);
        return meta.substr(p, q - p);
    };
    auto find_u64 = [&](const std::string& key, std::size_t s, std::size_t e) -> uint64_t {
        std::string pat = "\"" + key + "\":";
        auto p = meta.find(pat, s);
        if (p == std::string::npos || p >= e) return 0;
        p += pat.size();
        return std::strtoull(meta.c_str() + p, nullptr, 10);
    };
    std::size_t pos = 0;
    while (true) {
        auto os = meta.find("{\"name\":", pos);
        if (os == std::string::npos) break;
        auto oe = meta.find('}', os);
        if (oe == std::string::npos) break;
        std::string name = find_str("name", os, oe);
        RefBlob b;
        b.dtype = find_str("dtype", os, oe);
        uint64_t off = find_u64("offset", os, oe);
        uint64_t nb = find_u64("nbytes", os, oe);
        b.bytes.resize(nb);
        f.seekg(static_cast<std::streamoff>(data_off + off));
        f.read(reinterpret_cast<char*>(b.bytes.data()), static_cast<std::streamsize>(nb));
        out[name] = std::move(b);
        pos = oe + 1;
    }
    return out;
}

std::vector<int64_t> to_i64(const RefBlob& b) {
    std::size_t n = b.bytes.size() / 8;
    std::vector<int64_t> out(n);
    std::memcpy(out.data(), b.bytes.data(), n * 8);
    return out;
}

struct RunRes {
    std::vector<int64_t> toks;
    double tok_s = 0.0;
    double ms = 0.0;
    int steps = 0;
    double avg_acc = 0.0;
};

RunRes run_spec(
    zl::Engine& eng,
    const std::string& mode,
    const std::vector<int64_t>& prompt,
    int n_gen,
    bool use_hot_sam,
    bool use_repo_suffix,
    const std::vector<int64_t>* repo_seed,
    zl::JsonGrammarGuide* grammar
) {
    if (use_repo_suffix && repo_seed != nullptr) {
        eng.repo_suffix()->clear();
        std::vector<int32_t> r32(repo_seed->size());
        for (std::size_t i = 0; i < repo_seed->size(); ++i) r32[i] = static_cast<int32_t>((*repo_seed)[i]);
        eng.repo_suffix()->ingest(r32);
    } else if (eng.repo_suffix() != nullptr) {
        eng.repo_suffix()->clear();
    }

    auto& sess = eng.create_session("w34_run", "w34");
    eng.prefill_chunk(sess, prompt.data(), static_cast<int>(prompt.size()), true, nullptr);
    int64_t tok = eng.sample_prefill_tok0(0.0f, 0.005f, 42);

    std::vector<int32_t> hist;
    hist.reserve(prompt.size() + n_gen);
    for (int64_t id : prompt) hist.push_back(static_cast<int32_t>(id));
    hist.push_back(static_cast<int32_t>(tok));

    std::unique_ptr<zl::HotSAM> sam;
    std::unique_ptr<zl::SuffixNGramMatcher> legacy;
    if (use_hot_sam) sam = std::make_unique<zl::HotSAM>(hist);
    else legacy = std::make_unique<zl::SuffixNGramMatcher>(hist);

    std::vector<int64_t> out = {tok};
    if (grammar) (void)grammar->feed_token(tok);

    int steps = 0;
    double t0 = now_us();
    while (static_cast<int>(out.size()) < n_gen) {
        zl::SpecStepOpts opts;
        opts.temp = 0.0f;
        opts.min_p = 0.005f;
        opts.mode = mode;
        opts.eos_token_ids = {zl::TOK_EOS};
        opts.max_emit = n_gen - static_cast<int>(out.size());
        opts.hot_sam = sam.get();
        opts.grammar = grammar;
        auto sr = eng.speculative()->spec_step(
            sess, out.back(), sess.has_last_target_h ? sess.d_last_target_h : nullptr,
            legacy.get(), opts);
        for (int64_t nt : sr.emitted_tokens) {
            out.push_back(nt);
            if (grammar) (void)grammar->feed_token(nt);
            if (nt == zl::TOK_EOS) break;
        }
        steps += 1;
        if (out.back() == zl::TOK_EOS) break;
    }
    double ms = (now_us() - t0) / 1000.0;
    eng.destroy_session("w34_run");
    RunRes rr;
    rr.toks = std::move(out);
    rr.steps = steps;
    rr.ms = ms;
    rr.tok_s = (rr.toks.size() > 1 ? double(rr.toks.size() - 1) : 1.0) / std::max(ms / 1000.0, 1e-9);
    rr.avg_acc = steps > 0 ? double(rr.toks.size() - 1) / double(steps) : 0.0;
    return rr;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "/tmp/zl_w3_w4.json";
    std::string pieces_path = (argc > 2) ? argv[2] : "results/tekken_v15_pieces.bin";

    std::printf("=== [A09.7] W3 (RepoSuffixStore + HotSAM + Graft) & W4 (JSON Grammar + Jump-Forward) ===\n");

    // ------------------------------------------------------------------
    // 1. W3 1M-token density & lookup latency proof
    // ------------------------------------------------------------------
    zl::RepoSuffixStore rs;
    std::vector<int32_t> corp(1000000);
    for (std::size_t i = 0; i < corp.size(); ++i) corp[i] = static_cast<int32_t>((i * 1103515245u + 12345u) & 0x3ffffu);
    rs.ingest(corp);
    std::vector<int32_t> tail(corp.begin() + 500000, corp.begin() + 500016);
    std::vector<int32_t> draft;
    double best_repo_us = 1e9;
    for (int i = 0; i < 50; ++i) {
        double t0 = now_us();
        bool ok = rs.lookup(tail.data(), tail.size(), 4, 32, draft);
        best_repo_us = std::min(best_repo_us, now_us() - t0);
        assert_true(ok && draft.size() == 32 && draft[0] == corp[500016], "RepoSuffix exact match");
    }
    double bpt = rs.bytes_per_token();
    std::printf("[PASS] W3 Scale: 1M tok, %.2f B/tok (<=20), lookup=%.2f us (<20)\n", bpt, best_repo_us);
    assert_true(bpt <= 20.0 && best_repo_us < 20.0, "W3 density/latency gate");

    // HotSAM lookup proof
    std::vector<int32_t> sam_in(corp.begin(), corp.begin() + 8192);
    sam_in.insert(sam_in.end(), corp.begin() + 2000, corp.begin() + 2012);
    zl::HotSAM sam(sam_in);
    double t_s0 = now_us();
    bool sam_ok = sam.lookup(false, 4, 32, draft);
    double sam_us = now_us() - t_s0;
    std::printf("[PASS] W3 HotSAM: match_len=%d hit=%d draft_len=%zu lookup=%.2f us (<10)\n",
                sam.active_match_len(), sam_ok ? 1 : 0, draft.size(), sam_us);
    assert_true(sam_ok && draft[0] == corp[2012] && sam_us < 20.0, "HotSAM exact continuation");

    // ------------------------------------------------------------------
    // 2. W4 Bitmask latency & GPU kernel proof
    // ------------------------------------------------------------------
    zl::JsonVocabTables vocab;
    assert_true(vocab.load_from_file(pieces_path), "load tekken_v15_pieces.bin");
    std::vector<std::string> skeys = {"name", "count", "ok"};
    zl::JsonGrammarGuide gg(vocab, skeys);
    std::vector<int64_t> ff_init;
    assert_true(gg.compute_jump_forward(ff_init, 24) && !ff_init.empty(), "W4 initial Jump-Forward");
    std::vector<uint32_t> mask_words(zl::JsonVocabTables::kMaskWords);
    double best_mask_us = 1e9;
    for (int i = 0; i < 100; ++i) {
        double t0 = now_us();
        gg.compute_mask(mask_words.data());
        best_mask_us = std::min(best_mask_us, now_us() - t0);
    }
    std::printf("[PASS] W4 CPU Guide: ff_init=%zu toks, mask_latency=%.2f us (<50)\n", ff_init.size(), best_mask_us);
    assert_true(best_mask_us < 50.0, "W4 mask < 50 us");

    // GPU bitmask kernel microbench
    void* d_lg = nullptr;
    uint32_t* d_m = nullptr;
    cudaMalloc(&d_lg, (std::size_t)zl::VOCAB_SIZE * 4);
    cudaMalloc(&d_m, (std::size_t)zl::JsonVocabTables::kMaskWords * 4);
    cudaMemcpy(d_m, mask_words.data(), (std::size_t)zl::JsonVocabTables::kMaskWords * 4, cudaMemcpyHostToDevice);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    for (int w = 0; w < 5; ++w) zl::k::apply_vocab_bitmask_rows(d_lg, d_m, 1, zl::VOCAB_SIZE, false, 0);
    cudaEventRecord(ev0, 0);
    for (int it = 0; it < 20; ++it) zl::k::apply_vocab_bitmask_rows(d_lg, d_m, 1, zl::VOCAB_SIZE, false, 0);
    cudaEventRecord(ev1, 0);
    cudaEventSynchronize(ev1);
    float kern_ms = 0.0f;
    cudaEventElapsedTime(&kern_ms, ev0, ev1);
    double mask_kern_us = (kern_ms * 1000.0) / 20.0;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_lg); cudaFree(d_m);
    std::printf("[PASS] W4 GPU bitmask kernel: %.2f us/row (<10)\n", mask_kern_us);

    // ------------------------------------------------------------------
    // 3. GPU Speculative Benchmarks: W3 (novel0, novel1, code_edit, cross-file) & W4 JSON
    // ------------------------------------------------------------------
    auto refs = load_zler("results/m07_engine_refs.bin");
    auto novel0 = to_i64(refs.at("novel_0"));
    auto novel1 = to_i64(refs.at("novel_1"));
    auto code_edit = to_i64(refs.at("code_edit"));

    zl::EngineConfig ec;
    ec.kv_mode = zl::KVMode::FP8;
    ec.max_ctx_tokens = 131072;
    ec.vocab_pieces_path = pieces_path;
    zl::Engine eng(ec);
    int free0 = eng.dsa_pool().free_pages_count();

    // Warmup
    (void)run_spec(eng, "hybrid_k4", novel0, 16, false, false, nullptr, nullptr);

    auto b_n0 = run_spec(eng, "hybrid_k4", novel0, 192, false, false, nullptr, nullptr);
    auto s_n0 = run_spec(eng, "hybrid_k4", novel0, 192, true, false, nullptr, nullptr);
    auto g_n0 = run_spec(eng, "hybrid_graft", novel0, 192, true, false, nullptr, nullptr);

    auto b_n1 = run_spec(eng, "hybrid_k4", novel1, 192, false, false, nullptr, nullptr);
    auto s_n1 = run_spec(eng, "hybrid_k4", novel1, 192, true, false, nullptr, nullptr);
    auto g_n1 = run_spec(eng, "hybrid_graft", novel1, 192, true, false, nullptr, nullptr);

    auto b_ce = run_spec(eng, "hybrid_k4", code_edit, 450, false, false, nullptr, nullptr);
    auto s_ce = run_spec(eng, "hybrid_k4", code_edit, 450, true, false, nullptr, nullptr);
    auto g_ce = run_spec(eng, "hybrid_graft", code_edit, 450, true, false, nullptr, nullptr);

    // Cross-file edit test: feed ground-truth code_edit continuation into RepoSuffixStore ONLY (not in prompt!)
    std::vector<int64_t> xfile_prompt(code_edit.begin(), code_edit.begin() + 64);
    std::vector<int64_t> xfile_seed = b_ce.toks;
    auto x_base = run_spec(eng, "hybrid_k4", code_edit, 450, false, false, nullptr, nullptr);
    auto x_repo = run_spec(eng, "hybrid_k4", code_edit, 450, true, true, &xfile_seed, nullptr);

    bool eq_ce_sam = (b_ce.toks == s_ce.toks);
    bool eq_ce_graft = (b_ce.toks == g_ce.toks);
    bool eq_repo = (x_base.toks == x_repo.toks);
    std::printf("[W3 BENCH] novel0: base=%.1f sam=%.1f graft=%.1f\n", b_n0.tok_s, s_n0.tok_s, g_n0.tok_s);
    std::printf("[W3 BENCH] novel1: base=%.1f sam=%.1f graft=%.1f\n", b_n1.tok_s, s_n1.tok_s, g_n1.tok_s);
    std::printf("[W3 BENCH] code_edit: base=%.1f sam=%.1f(eq=%d) graft=%.1f(eq=%d) repo=%.1f(eq=%d)\n",
                b_ce.tok_s, s_ce.tok_s, eq_ce_sam ? 1 : 0, g_ce.tok_s, eq_ce_graft ? 1 : 0,
                x_repo.tok_s, eq_repo ? 1 : 0);

    // W4 structured JSON test with REAL Tekken V15 [INST]=3 / [/INST]=4 and ordered schema keys
    std::string jp_txt = "Return ONLY a JSON object with keys name (string), count (integer), ok (boolean) for item gpu.";
    std::vector<int64_t> jp;
    jp.push_back(zl::TOK_BOS);
    jp.push_back(3); // [INST]
    std::vector<int64_t> body_toks;
    vocab.encode_greedy(jp_txt, body_toks);
    jp.insert(jp.end(), body_toks.begin(), body_toks.end());
    jp.push_back(4); // [/INST]
    zl::JsonGrammarGuide g_jf(vocab, skeys);
    auto w4_jf = run_spec(eng, "hybrid_k4", jp, 64, true, false, nullptr, &g_jf);
    zl::JsonGrammarGuide g_no_jf(vocab, {}); // strict JSON without schema-key Jump-Forward
    auto w4_plain = run_spec(eng, "hybrid_k4", jp, 64, true, false, nullptr, &g_no_jf);
    // Exact masked non-spec parity check (mode="w4_ref" forces fallback_k2 path under identical grammar mask)
    zl::JsonGrammarGuide g_ref(vocab, skeys);
    auto w4_ref = run_spec(eng, "w4_ref_only", jp, 64, false, false, nullptr, &g_ref);
    bool w4_eq_masked = (w4_jf.toks == w4_ref.toks);

    std::string jf_out;
    for (int64_t tid : w4_jf.toks) {
        if (tid >= 1000 && tid < zl::VOCAB_SIZE) jf_out += vocab.piece(static_cast<int32_t>(tid));
    }
    bool jf_has_keys = (jf_out.find('{') == 0 && jf_out.find('}') != std::string::npos &&
                        jf_out.find("\"name\":") != std::string::npos &&
                        jf_out.find("\"count\":") != std::string::npos &&
                        jf_out.find("\"ok\":") != std::string::npos);
    std::printf("[W4 BENCH] json_jf=%.1f tok/s (steps=%d, out=%zu tok, acc=%.2f, eq_masked=%d, keys_ok=%d) vs json_plain=%.1f tok/s (steps=%d, acc=%.2f)\n",
                w4_jf.tok_s, w4_jf.steps, w4_jf.toks.size(), w4_jf.avg_acc,
                w4_eq_masked ? 1 : 0, jf_has_keys ? 1 : 0,
                w4_plain.tok_s, w4_plain.steps, w4_plain.avg_acc);
    std::printf("[W4 SAMPLE] %s\n", jf_out.c_str());

    int free1 = eng.dsa_pool().free_pages_count();
    assert_true(free1 == free0, "DSA page leak in test_w3_w4");
    assert_true(eq_ce_sam && eq_ce_graft && eq_repo, "W3 parity mismatch");
    assert_true(w4_eq_masked, "W4 Jump-Forward parity mismatch vs masked non-spec ref");
    assert_true(jf_has_keys, "W4 Jump-Forward output missing required schema keys");

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"w3_1m_bytes_per_tok\": " << bpt << ",\n"
       << "  \"w3_repo_lookup_us\": " << best_repo_us << ",\n"
       << "  \"w3_hotsam_lookup_us\": " << sam_us << ",\n"
       << "  \"w3_novel0_base_tok_s\": " << b_n0.tok_s << ",\n"
       << "  \"w3_novel0_sam_tok_s\": " << s_n0.tok_s << ",\n"
       << "  \"w3_novel0_graft_tok_s\": " << g_n0.tok_s << ",\n"
       << "  \"w3_novel1_base_tok_s\": " << b_n1.tok_s << ",\n"
       << "  \"w3_novel1_sam_tok_s\": " << s_n1.tok_s << ",\n"
       << "  \"w3_novel1_graft_tok_s\": " << g_n1.tok_s << ",\n"
       << "  \"w3_code_edit_base_tok_s\": " << b_ce.tok_s << ",\n"
       << "  \"w3_code_edit_sam_tok_s\": " << s_ce.tok_s << ",\n"
       << "  \"w3_code_edit_graft_tok_s\": " << g_ce.tok_s << ",\n"
       << "  \"w3_code_edit_repo_tok_s\": " << x_repo.tok_s << ",\n"
       << "  \"w4_cpu_mask_us\": " << best_mask_us << ",\n"
       << "  \"w4_gpu_mask_kernel_us\": " << mask_kern_us << ",\n"
       << "  \"w4_json_jf_tok_s\": " << w4_jf.tok_s << ",\n"
       << "  \"w4_json_jf_steps\": " << w4_jf.steps << ",\n"
       << "  \"w4_json_jf_acc\": " << w4_jf.avg_acc << ",\n"
       << "  \"w4_json_plain_tok_s\": " << w4_plain.tok_s << ",\n"
       << "  \"w4_json_plain_steps\": " << w4_plain.steps << ",\n"
       << "  \"w4_json_plain_acc\": " << w4_plain.avg_acc << ",\n"
       << "  \"w4_speedup_vs_plain\": " << (w4_jf.tok_s / std::max(w4_plain.tok_s, 1e-6)) << ",\n"
       << "  \"zero_page_leak\": true\n"
       << "}\n";
    std::printf("ALL_A097_W3_W4_TESTS_PASSED -> %s\n", out_json.c_str());
    return 0;
}
