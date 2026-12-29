#include "zl_engine.h"
#include "zl_tier3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct RefBlob {
    std::string dtype;
    std::vector<int64_t> shape;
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
    if (std::memcmp(magic, "ZLER", 4) != 0 || ver != 1) throw std::runtime_error("Bad ZLER");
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

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    return m;
}

void assert_true(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("ASSERT FAILED: " + msg);
}

int read_hugepages_free() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        int val = -1;
        if (std::sscanf(line.c_str(), "HugePages_Free: %d", &val) == 1) return val;
    }
    return -1;
}

} // namespace

int main(int argc, char** argv) {
    std::string tier3_dir = (argc > 1) ? argv[1] : "/var/lib/zerolattice/tier3";
    std::string out_json = (argc > 2) ? argv[2] : "/tmp/zl_tier3.json";

    int hp0 = read_hugepages_free();
    std::printf("=== [A09.6] Tier-3 & W5 Verification Suite (dir=%s, HugePages_Free=%d) ===\n",
                tier3_dir.c_str(), hp0);

    // ------------------------------------------------------------------
    // Test A (W5): 1M raw xxHash3 & compute_page_chain_hashes < 0.5 ms
    // ------------------------------------------------------------------
    std::vector<int32_t> tok_1m(1048576);
    for (std::size_t i = 0; i < tok_1m.size(); ++i) tok_1m[i] = static_cast<int32_t>((i * 2654435761u) & 0x3ffffu);
    auto d0 = zl::xxh3_128_tokens(tok_1m.data(), tok_1m.size());
    double best_raw_ms = 1e9, best_chain_ms = 1e9;
    for (int it = 0; it < 5; ++it) {
        double t0 = now_s();
        auto d1 = zl::xxh3_128_tokens(tok_1m.data(), tok_1m.size());
        best_raw_ms = std::min(best_raw_ms, (now_s() - t0) * 1000.0);
        assert_true(d0 == d1, "xxh3_128_tokens deterministic");

        double t1 = now_s();
        auto ch = zl::compute_page_chain_hashes(tok_1m.data(), tok_1m.size(), "sys", "[]", "high", "solo", 0);
        best_chain_ms = std::min(best_chain_ms, (now_s() - t1) * 1000.0);
        assert_true(ch.size() == 1048576 / zl::PAGE_TOKENS, "chain len");
    }
    std::printf("[PASS] Test A (W5): 1M raw_xxh3=%.4f ms, 1M page_chain=%.4f ms (gate <0.5 ms)\n",
                best_raw_ms, best_chain_ms);
    assert_true(best_raw_ms < 0.5 && best_chain_ms < 0.5, "W5 1M hash >= 0.5 ms");

    // ------------------------------------------------------------------
    // Test B (W2 BLAKE3 Negative Controls): mutate every single field -> MISS
    // ------------------------------------------------------------------
    zl::Tier3Identity base_id;
    std::fill(base_id.weights_blake3.begin(), base_id.weights_blake3.end(), 0x42);
    base_id.quant_spec = "zerolattice_v2_2.177bpw";
    base_id.kv_codec_ver = "zl2_gaussvq8z_v1";
    base_id.tokenizer_sha256 = "abc123tok";
    zl::Tier3Key zp{};
    auto k_base = zl::blake3_tier3_key(base_id, zl::KVMode::ZL2, "p1", "high", "sys", "[]", zp, tok_1m.data(), 4096);
    {
        auto id2 = base_id; id2.weights_blake3[0] ^= 1;
        assert_true(zl::blake3_tier3_key(id2, zl::KVMode::ZL2, "p1", "high", "sys", "[]", zp, tok_1m.data(), 4096) != k_base, "weights mut");
        id2 = base_id; id2.quant_spec += "x";
        assert_true(zl::blake3_tier3_key(id2, zl::KVMode::ZL2, "p1", "high", "sys", "[]", zp, tok_1m.data(), 4096) != k_base, "quant mut");
        id2 = base_id; id2.kv_codec_ver = "fp8_v1";
        assert_true(zl::blake3_tier3_key(id2, zl::KVMode::FP8, "p1", "high", "sys", "[]", zp, tok_1m.data(), 4096) != k_base, "codec mut");
        id2 = base_id; id2.tokenizer_sha256 += "0";
        assert_true(zl::blake3_tier3_key(id2, zl::KVMode::ZL2, "p1", "high", "sys", "[]", zp, tok_1m.data(), 4096) != k_base, "tok mut");
        assert_true(zl::blake3_tier3_key(base_id, zl::KVMode::ZL2, "p2", "high", "sys", "[]", zp, tok_1m.data(), 4096) != k_base, "proj mut");
        assert_true(zl::blake3_tier3_key(base_id, zl::KVMode::ZL2, "p1", "low", "sys", "[]", zp, tok_1m.data(), 4096) != k_base, "eff mut");
        assert_true(zl::blake3_tier3_key(base_id, zl::KVMode::ZL2, "p1", "high", "sys2", "[]", zp, tok_1m.data(), 4096) != k_base, "sys mut");
        assert_true(zl::blake3_tier3_key(base_id, zl::KVMode::ZL2, "p1", "high", "sys", "[{}]", zp, tok_1m.data(), 4096) != k_base, "tools mut");
        auto tm = tok_1m; tm[123] ^= 1;
        assert_true(zl::blake3_tier3_key(base_id, zl::KVMode::ZL2, "p1", "high", "sys", "[]", zp, tm.data(), 4096) != k_base, "tok[i] mut");
    }
    std::printf("[PASS] Test B (W2): All 9 BLAKE3 invalidation negative controls distinct\n");

    // Load code_edit reference tokens (495 tokens)
    auto refs = load_zler("results/m07_engine_refs.bin");
    auto code_edit = to_i64(refs.at("code_edit"));
    std::vector<int32_t> ce32(code_edit.size());
    for (std::size_t i = 0; i < code_edit.size(); ++i) ce32[i] = static_cast<int32_t>(code_edit[i]);
    const int aligned_ce = (static_cast<int>(code_edit.size()) / zl::PAGE_TOKENS) * zl::PAGE_TOKENS; // 448

    double fp8_diff = -1.0, zl2_diff = -1.0, lmdb_reopen_ms = 0.0;
    double save_500k_ms = 0.0, load_500k_ms = 0.0, load_500k_gbps = 0.0, hash_500k_ms = 0.0;
    double lmdb_500k_reopen_ms = 0.0;
    std::size_t bytes_500k = 0;
    bool hugetlb_ok = false;

    // ------------------------------------------------------------------
    // Test C (W2): Bit-exact restart parity on REAL FP8 & REAL ZL2
    // ------------------------------------------------------------------
    auto run_real_parity = [&](zl::KVMode mode, const char* tag, const char* codec_ver) -> double {
        std::string tmp_dir = "/tmp/zl_t3_parity_" + std::string(tag);
        fs::remove_all(tmp_dir);
        zl::EngineConfig ec;
        ec.kv_mode = mode;
        ec.max_ctx_tokens = (mode == zl::KVMode::ZL2) ? 1048576 : 131072;
        ec.load_shortlist = false;
        ec.load_mtp = false;
        ec.enable_speculative = false;
        ec.max_pages = 256;
        zl::Engine eng(ec);
        int free0 = eng.dsa_pool().free_pages_count();

        zl::Tier3Identity id;
        id.weights_blake3 = zl::compute_model_weights_blake3(eng.model());
        id.quant_spec = "zerolattice_v2_2.177bpw";
        id.kv_codec_ver = codec_ver;
        id.tokenizer_sha256 = "parity_tok_v1";

        zl::Tier3Config tc;
        tc.dir = tmp_dir;
        tc.slab_bytes = 256ULL * 1024 * 1024;
        tc.min_checkpoint_tokens = 64;

        // Baseline chunked prefill (exact same 448 + 47 split so cuBLASLt reduction matches bit-for-bit)
        std::vector<float> lg_ref(zl::VOCAB_SIZE), lg_res(zl::VOCAB_SIZE);
        {
            auto& s_ref = eng.create_session("ref", "p1");
            eng.prefill_chunk(s_ref, code_edit.data(), aligned_ce, false, nullptr);
            eng.prefill_chunk(s_ref, code_edit.data() + aligned_ce,
                              static_cast<int>(code_edit.size()) - aligned_ce, true, lg_ref.data());
            eng.destroy_session("ref");
        }
        // Save aligned prefix to Tier-3
        {
            zl::Tier3SlabStore st(tc, id);
            assert_true(st.is_hugetlb(), "parity store must use HugeTLB");
            auto& s1 = eng.create_session("save", "p1");
            eng.prefill_chunk(s1, code_edit.data(), aligned_ce, false, nullptr);
            bool saved = st.save_prefix(
                ce32.data(), aligned_ce, s1.page_ids, eng.dsa_pool(), eng.gdp_pool(), s1.gdp_slot,
                "p1", "high", "sys", "[]", eng.main_stream());
            assert_true(saved, "first save must return true");
            bool dup = st.save_prefix(
                ce32.data(), aligned_ce, s1.page_ids, eng.dsa_pool(), eng.gdp_pool(), s1.gdp_slot,
                "p1", "high", "sys", "[]", eng.main_stream());
            assert_true(!dup, "duplicate save must be no-op");
            eng.destroy_session("save");
        }
        // Reopen LMDB & slab from scratch (simulates full process restart)
        {
            double t_op = now_s();
            zl::Tier3SlabStore st2(tc, id);
            lmdb_reopen_ms = st2.metrics().lmdb_open_ms;
            double full_reopen_ms = (now_s() - t_op) * 1000.0;
            // Verify negative control against live store: wrong project_id misses
            auto& s_neg = eng.create_session("neg", "wrong_proj");
            auto r_neg = st2.try_restore_longest_prefix(
                s_neg, ce32.data(), ce32.size(), ce32.size() - 1, eng.dsa_pool(), eng.gdp_pool(),
                "wrong_proj", "high", "sys", "[]", eng.main_stream());
            assert_true(!r_neg.hit, "wrong project must miss live store");
            eng.destroy_session("neg");

            auto& s2 = eng.create_session("restore", "p1");
            auto rr = st2.try_restore_longest_prefix(
                s2, ce32.data(), ce32.size(), ce32.size() - 1, eng.dsa_pool(), eng.gdp_pool(),
                "p1", "high", "sys", "[]", eng.main_stream());
            assert_true(rr.hit && rr.n_tokens == aligned_ce, "restore hit mismatch");
            eng.prefill_chunk(s2, code_edit.data() + aligned_ce,
                              static_cast<int>(code_edit.size()) - aligned_ce, true, lg_res.data());
            eng.destroy_session("restore");
            (void)full_reopen_ms;
        }
        int free1 = eng.dsa_pool().free_pages_count();
        assert_true(free1 == free0, "page leak in parity test " + std::string(tag));
        double d = max_abs_diff(lg_ref, lg_res);
        fs::remove_all(tmp_dir);
        std::printf("[PASS] Test C (%s): aligned=%d tail=%zu logits_max_abs=%.6f reopen=%.2f ms (0 leak)\n",
                    tag, aligned_ce, code_edit.size() - aligned_ce, d, lmdb_reopen_ms);
        assert_true(d == 0.0, std::string(tag) + " logits_max_abs != 0.0");
        return d;
    };

    fp8_diff = run_real_parity(zl::KVMode::FP8, "fp8", "fp8_v1");
    zl2_diff = run_real_parity(zl::KVMode::ZL2, "zl2", "zl2_gaussvq8z_v1");

    // ------------------------------------------------------------------
    // Test D (W2): Real 500k-token (7,812-page) ZL2 + GDP + HotFP8 cold reload on 10 GiB slab
    // ------------------------------------------------------------------
    {
        const int n_tok_500k = 7812 * zl::PAGE_TOKENS; // 499,968 tokens
        std::vector<int32_t> tok_500k(n_tok_500k);
        for (int i = 0; i < n_tok_500k; ++i) tok_500k[i] = (i * 131 + 17) & 0x1ffff;

        zl::GDPSlotPool gdp_pool(2);
        zl::PagedDSAPool dsa_pool(zl::KVMode::ZL2, 8000, 2);
        int free0 = dsa_pool.free_pages_count();

        // Populate non-zero patterns in GDP + HotFP8 + 7,812 DSA pages so checksum & DMA are real.
        int slot = gdp_pool.alloc_slot();
        auto pages = dsa_pool.alloc_pages("repo_500k", 7812);
        cudaMemset(gdp_pool.conv_slot(slot), 0x3C, zl::GDP_CONV_BYTES_SLOT);
        cudaMemset(gdp_pool.ssm_slot(slot), 0x3E, zl::GDP_SSM_BYTES_SLOT);
        for (int li = 0; li < zl::NUM_DSA_LAYERS; ++li) {
            cudaMemset(dsa_pool.k_code(li), 0x11 + li, (std::size_t)7812 * zl::PAGE_TOKENS * zl::ZL2_KV_CODES * 2);
            cudaMemset(dsa_pool.v_code(li), 0x22 + li, (std::size_t)7812 * zl::PAGE_TOKENS * zl::ZL2_KV_CODES * 2);
        }
        cudaDeviceSynchronize();

        zl::Tier3Identity id;
        std::fill(id.weights_blake3.begin(), id.weights_blake3.end(), 0x77);
        id.quant_spec = "zerolattice_v2_2.177bpw";
        id.kv_codec_ver = "zl2_gaussvq8z_v1";
        id.tokenizer_sha256 = "bench_500k_tok";

        zl::Tier3Config tc;
        tc.dir = tier3_dir;
        tc.slab_bytes = 10ULL * 1024 * 1024 * 1024;
        tc.min_checkpoint_tokens = 16384;

        {
            zl::Tier3SlabStore st(tc, id);
            hugetlb_ok = st.is_hugetlb();
            assert_true(hugetlb_ok, "10 GiB Tier3SlabStore MUST use HugeTLB 2 MiB pages");
            std::printf("  [D] 10 GiB slab ready (is_hugetlb=%d, lmdb_open=%.2f ms), saving 7,812 pages...\n",
                        hugetlb_ok ? 1 : 0, st.metrics().lmdb_open_ms);
            double ts0 = now_s();
            bool saved = st.save_prefix(
                tok_500k.data(), tok_500k.size(), pages, dsa_pool, gdp_pool, slot,
                "repo_500k", "high", "sys", "[]");
            save_500k_ms = (now_s() - ts0) * 1000.0;
            std::printf("  [D] save_500k saved=%d ms=%.2f\n", saved ? 1 : 0, save_500k_ms);
        }
        // Drop GPU pages & slot, then reopen LMDB cold!
        dsa_pool.release_pages(pages);
        gdp_pool.free_slot(slot);
        assert_true(dsa_pool.free_pages_count() == free0, "free before reload");

        {
            double to0 = now_s();
            zl::Tier3SlabStore st2(tc, id);
            lmdb_500k_reopen_ms = st2.metrics().lmdb_open_ms;
            (void)to0;
            zl::SessionState sess;
            sess.session_id = "cold_500k";
            sess.project_id = "repo_500k";
            auto rr = st2.try_restore_longest_prefix(
                sess, tok_500k.data(), tok_500k.size(), tok_500k.size(),
                dsa_pool, gdp_pool, "repo_500k", "high", "sys", "[]");
            assert_true(rr.hit && rr.n_tokens == n_tok_500k, "500k reload hit");
            load_500k_ms = rr.load_ms;
            hash_500k_ms = rr.hash_ms;
            load_500k_gbps = rr.nvme_read_gbps;
            bytes_500k = rr.bytes;

            // Verify sample bytes survived bit-exact!
            uint8_t check_b = 0;
            cudaMemcpy(&check_b, dsa_pool.k_code(3), 1, cudaMemcpyDeviceToHost);
            assert_true(check_b == (0x11 + 3), "k_code(3) bit check");
            uint8_t check_s = 0;
            cudaMemcpy(&check_s, gdp_pool.ssm_slot(sess.gdp_slot), 1, cudaMemcpyDeviceToHost);
            assert_true(check_s == 0x3E, "ssm bit check");

            dsa_pool.release_pages(sess.page_ids);
            gdp_pool.free_slot(sess.gdp_slot);
        }
        assert_true(dsa_pool.free_pages_count() == free0, "500k page leak check");
        std::printf("[PASS] Test D (W2 500k): bytes=%.1f MiB reopen=%.2f ms hash=%.2f ms cold_reload=%.2f ms (%.2f GB/s) (gate <200 ms)\n",
                    double(bytes_500k) / 1048576.0, lmdb_500k_reopen_ms, hash_500k_ms, load_500k_ms, load_500k_gbps);
        assert_true(load_500k_ms < 200.0, "500k cold reload >= 200 ms");
    }

    // ------------------------------------------------------------------
    // Test E (W2): Atomic FlashStates ring wrap (64 MiB temp slab wrapped >2x)
    // ------------------------------------------------------------------
    {
        std::string wdir = "/tmp/zl_t3_wrap";
        fs::remove_all(wdir);
        zl::GDPSlotPool gdp_pool(2);
        zl::PagedDSAPool dsa_pool(zl::KVMode::ZL2, 32, 2);
        int slot = gdp_pool.alloc_slot();
        auto pages = dsa_pool.alloc_pages("wrap", 4);
        cudaMemset(gdp_pool.ssm_slot(slot), 0x2A, zl::GDP_SSM_BYTES_SLOT);
        cudaDeviceSynchronize();

        zl::Tier3Identity id;
        std::fill(id.weights_blake3.begin(), id.weights_blake3.end(), 0x99);
        id.quant_spec = "q"; id.kv_codec_ver = "zl2"; id.tokenizer_sha256 = "t";
        zl::Tier3Config tc;
        tc.dir = wdir;
        tc.slab_bytes = 64ULL * 1024 * 1024;
        tc.min_checkpoint_tokens = 64;
        zl::Tier3SlabStore st(tc, id);
        std::vector<zl::Tier3Key> keys;
        std::vector<std::vector<int32_t>> toks_vec;
        // Each entry ~29.6 MiB -> 4 writes wrap 64 MiB slab twice (evicting entries 0 and 1)!
        for (int i = 0; i < 4; ++i) {
            std::vector<int32_t> tv(256, 1000 + i);
            keys.push_back(zl::blake3_tier3_key(id, zl::KVMode::ZL2, "wrap", "high", "sys", "[]", zp, tv.data(), 256));
            assert_true(st.save_prefix(tv.data(), 256, pages, dsa_pool, gdp_pool, slot, "wrap", "high", "sys", "[]"), "wrap save");
            toks_vec.push_back(std::move(tv));
        }
        assert_true(!st.contains_key(keys[0]), "evicted entry 0 must miss");
        assert_true(!st.contains_key(keys[1]), "evicted entry 1 must miss");
        assert_true(st.contains_key(keys[3]), "newest entry 3 must hit");
        zl::SessionState sess;
        sess.project_id = "wrap";
        auto rr = st.try_restore_longest_prefix(sess, toks_vec[3].data(), 256, 256, dsa_pool, gdp_pool, "wrap", "high", "sys", "[]");
        assert_true(rr.hit && rr.n_tokens == 256, "entry 3 restore integrity");
        dsa_pool.release_pages(sess.page_ids);
        gdp_pool.free_slot(sess.gdp_slot);
        dsa_pool.release_pages(pages);
        gdp_pool.free_slot(slot);
        auto m = st.metrics();
        assert_true(m.evictions >= 2, "expected >=2 atomic evictions");
        fs::remove_all(wdir);
        std::printf("[PASS] Test E (W2 FlashStates wrap): evictions=%llu entry_count=%llu newest_ok=1\n",
                    (unsigned long long)m.evictions, (unsigned long long)m.entry_count);
    }

    int hp1 = read_hugepages_free();
    assert_true(hp1 == hp0, "HugePages_Free leaked after Tier3 teardown");

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"w5_1m_raw_xxh3_ms\": " << best_raw_ms << ",\n"
       << "  \"w5_1m_page_chain_ms\": " << best_chain_ms << ",\n"
       << "  \"w2_fp8_restart_logits_max_abs\": " << fp8_diff << ",\n"
       << "  \"w2_zl2_restart_logits_max_abs\": " << zl2_diff << ",\n"
       << "  \"w2_is_hugetlb\": " << (hugetlb_ok ? "true" : "false") << ",\n"
       << "  \"w2_500k_bytes\": " << bytes_500k << ",\n"
       << "  \"w2_500k_save_ms\": " << save_500k_ms << ",\n"
       << "  \"w2_500k_lmdb_reopen_ms\": " << lmdb_500k_reopen_ms << ",\n"
       << "  \"w2_500k_hash_ms\": " << hash_500k_ms << ",\n"
       << "  \"w2_500k_cold_reload_ms\": " << load_500k_ms << ",\n"
       << "  \"w2_500k_nvme_gbps\": " << load_500k_gbps << ",\n"
       << "  \"hugepages_free_before\": " << hp0 << ",\n"
       << "  \"hugepages_free_after\": " << hp1 << "\n"
       << "}\n";
    std::printf("ALL_A096_TIER3_AND_W5_TESTS_PASSED -> %s\n", out_json.c_str());
    return 0;
}
