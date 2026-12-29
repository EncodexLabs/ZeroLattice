#include "zl_arena.h"
#include "zl_config.h"
#include "zl_telemetry.h"

#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_config_spec() {
    int n_gdp = 0, n_dsa = 0, n_moe = 0, n_dense = 0, n_none = 0;
    for (int i = 0; i < zl::NUM_BLOCKS; ++i) {
        const auto& s = zl::BLOCK_SPECS[i];
        require(s.block_idx == i, "block_idx mismatch");
        if (s.is_gdp()) ++n_gdp;
        if (s.is_dsa()) ++n_dsa;
        if (s.is_moe()) ++n_moe;
        if (s.is_dense()) ++n_dense;
        if (s.ffn == zl::FFNType::NONE) ++n_none;
    }
    require(n_gdp == 32 && n_dsa == 8, "expected 32 GDP + 8 DSA");
    require(n_moe == 28 && n_dense == 4 && n_none == 8, "expected 28 MoE + 4 Dense + 8 None");
    std::printf("[PASS] Test 1: zl_config.h (40 blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense, 8 None)\n");
}

void test_telemetry_and_negctrl() {
    zl::ThermalPowerGuard guard;
    auto s = guard.assert_safe();
    auto hm = zl::read_linux_host_memory();
    std::printf("  live sample: core=%.1fC mem_status=%s power=%.1f/%.1fW vram=%.1f/%.1fMiB throttle=%d phys_avail=%.2fGiB rss=%.2fMiB\n",
                s.core_temp_c, s.mem_temp_status.c_str(), s.power_w, s.power_limit_w,
                s.vram_used_mib, s.vram_total_mib, (int)s.thermal_throttle_active,
                hm.phys_avail_gib, hm.process_rss_mib);
    require(s.power_limit_w > 0.0 && s.power_limit_w <= zl::MAX_POWER_LIMIT_W, "power_limit_w out of bounds");
    require(s.core_temp_c > 0.0 && s.core_temp_c <= zl::MAX_CORE_TEMP_C, "core_temp_c out of bounds");
    require(hm.phys_avail_gib > 5.0 && hm.process_rss_mib > 0.0, "/proc/meminfo or VmRSS invalid");

    // Negative controls: thermal, power, and fail-closed read failures MUST throw!
    bool threw_temp = false, threw_pwr = false, threw_mem = false;
    bool threw_core_missing = false, threw_pl_missing = false;
    try { auto bad = s; bad.core_temp_c = 85.0; guard.validate_sample(bad); } catch (const zl::ThermalPowerAbortError&) { threw_temp = true; }
    try { auto bad = s; bad.power_limit_w = 500.0; guard.validate_sample(bad); } catch (const zl::ThermalPowerAbortError&) { threw_pwr = true; }
    try { auto bad = s; bad.mem_temp_supported = true; bad.mem_temp_c = 95.0; guard.validate_sample(bad); } catch (const zl::ThermalPowerAbortError&) { threw_mem = true; }
    try { auto bad = s; bad.core_temp_ok = false; bad.core_temp_c = 0.0; guard.validate_sample(bad); } catch (const zl::ThermalPowerAbortError&) { threw_core_missing = true; }
    try { auto bad = s; bad.power_limit_ok = false; bad.power_limit_w = 0.0; guard.validate_sample(bad); } catch (const zl::ThermalPowerAbortError&) { threw_pl_missing = true; }
    require(threw_temp && threw_pwr && threw_mem && threw_core_missing && threw_pl_missing,
            "negative control failed: ThermalPowerGuard did not throw");
    std::printf("[PASS] Test 2: NVML + /proc/meminfo guard + 5 negative controls\n");
}

void test_corrupt_zlbin_negctrl(const std::string& zlbin_path) {
    // 1. Mutated magic
    const std::string bad1 = "/tmp/zl_bad_magic.zlbin";
    {
        std::ofstream f(bad1, std::ios::binary);
        zl::ZLBinHeader h{};
        std::memcpy(h.magic, "XXXX", 4);
        h.version = 1;
        f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    }
    bool threw1 = false;
    try { (void)zl::ZLBinModel::load(bad1, false, false); } catch (const std::runtime_error&) { threw1 = true; }
    std::remove(bad1.c_str());
    require(threw1, "corrupt magic was not rejected");

    // 2. Mutated metadata byte inside real header copy
    const std::string bad2 = "/tmp/zl_bad_meta.zlbin";
    {
        std::ifstream src(zlbin_path, std::ios::binary);
        require(src.good(), "failed to open real zlbin for negctrl");
        zl::ZLBinHeader h{};
        src.read(reinterpret_cast<char*>(&h), sizeof(h));
        std::string meta(std::min<uint64_t>(h.meta_json_size, 4096), '\0');
        // Copy exact meta size (tiny ~150 KB)
        meta.resize(h.meta_json_size);
        src.seekg(static_cast<std::streamoff>(h.meta_json_offset));
        src.read(meta.data(), static_cast<std::streamsize>(h.meta_json_size));
        meta[meta.size() / 2] ^= 0x01;
        std::ofstream dst(bad2, std::ios::binary);
        dst.write(reinterpret_cast<const char*>(&h), sizeof(h));
        dst.write(meta.data(), static_cast<std::streamsize>(meta.size()));
    }
    bool threw2 = false;
    try { (void)zl::ZLBinModel::load(bad2, false, false); } catch (const std::runtime_error&) { threw2 = true; }
    std::remove(bad2.c_str());
    require(threw2, "corrupt metadata checksum was not rejected");
    std::printf("[PASS] Test 3: corrupt ZLBN magic + checksum negative controls\n");
}

void test_zero_offload_negctrl() {
    uint64_t host_var = 0xDEADBEEFULL;
    require(!zl::verify_ptr_is_device(&host_var), "host stack ptr falsely reported as device");
    require(!zl::verify_ptr_is_device(nullptr), "nullptr falsely reported as device");
    std::printf("[PASS] Test 4: assert_zero_offload host-pointer negative control\n");
}

void spot_check_tensor(const zl::ZLBinModel& m, const char* name) {
    const auto* tv = m.find(name);
    require(tv != nullptr && tv->defined(), name);
    std::size_t n = std::min<std::size_t>(tv->nbytes, 4096);
    std::vector<uint8_t> buf(n);
    cudaError_t rc = cudaMemcpy(buf.data(), tv->ptr, n, cudaMemcpyDeviceToHost);
    require(rc == cudaSuccess, "D2H spot-check cudaMemcpy failed");
    bool nonzero = false;
    for (uint8_t b : buf) { if (b != 0) { nonzero = true; break; } }
    require(nonzero, "spot-check tensor is all zeros");
    if (tv->head_fnv1a64 != 0) {
        uint64_t got = zl::fnv1a64(buf.data(), n);
        if (got != tv->head_fnv1a64) {
            std::fprintf(stderr, "FAIL: head_fnv1a64 mismatch for %s (got=%llu exp=%llu)\n",
                         name, (unsigned long long)got, (unsigned long long)tv->head_fnv1a64);
            std::exit(1);
        }
    }
}

void test_live_zlbin_load(const std::string& zlbin_path) {
    zl::ThermalPowerGuard guard;

    // Mode A: Full load (base + shortlist + 1-bit MTP)
    {
        auto m = zl::ZLBinModel::load(zlbin_path, true, true);
        std::size_t dev_bytes = m.assert_zero_offload();
        auto s = guard.assert_safe();
        auto hm = zl::read_linux_host_memory();
        std::size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        std::printf("  [FULL] load=%.2fs logical=%.4f GiB slab=%.4f GiB base=%llu sl=%llu mtp=%llu\n",
                    m.load_elapsed_s(),
                    m.loaded_logical_bytes() / (1024.0 * 1024.0 * 1024.0),
                    m.slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                    (unsigned long long)m.header().base_bytes,
                    (unsigned long long)m.header().shortlist_bytes,
                    (unsigned long long)m.header().mtp_bytes);
        std::printf("  [FULL] nvsmi=%.1f MiB cudaFree=%.1f MiB rss=%.2f MiB core=%.1fC power=%.1f/%.1fW\n",
                    s.vram_used_mib, free_b / 1048576.0, hm.process_rss_mib,
                    s.core_temp_c, s.power_w, s.power_limit_w);
        require(dev_bytes == m.loaded_logical_bytes(), "dev_bytes != loaded_logical_bytes");
        require(m.header().shortlist_bytes == 453509124ULL, "shortlist_bytes mismatch vs expected v2 manifest");
        require(m.header().mtp_bytes == 531755520ULL, "mtp_bytes mismatch vs expected v2 manifest");
        require(m.has_shortlist() && m.has_mtp(), "shortlist/mtp not flagged loaded");
        require(s.vram_used_mib <= 29600.0, "VRAM reclaim gate failed: full load nvsmi > 29600 MiB");
        require(hm.process_rss_mib < 512.0, "Host RSS gate failed: >= 512 MiB");
        // Verify non-zero GPU readbacks on representative tensors across all sections
        spot_check_tensor(m, "tables.rht_128_t_bf16");
        spot_check_tensor(m, "embed.row_scale");
        spot_check_tensor(m, "final.norm");
        spot_check_tensor(m, "b00.mlp.w1.payload");
        spot_check_tensor(m, "b03.mixer.wq.weight_fp8");
        spot_check_tensor(m, "b05.mlp.experts.cold_w1_pay");
        spot_check_tensor(m, "sl.nv_gs");
        spot_check_tensor(m, "mtp.experts.w1_bits");
    }
    cudaDeviceSynchronize();

    // Mode B: Base-only max-context mode (unlocks 2.0M ZL2 tokens!)
    {
        auto m = zl::ZLBinModel::load(zlbin_path, false, false);
        std::size_t dev_bytes = m.assert_zero_offload();
        auto s = guard.assert_safe();
        auto hm = zl::read_linux_host_memory();
        std::size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        std::printf("  [BASE] load=%.2fs logical=%.4f GiB nvsmi=%.1f MiB cudaFree=%.1f MiB rss=%.2f MiB\n",
                    m.load_elapsed_s(),
                    m.loaded_logical_bytes() / (1024.0 * 1024.0 * 1024.0),
                    s.vram_used_mib, free_b / 1048576.0, hm.process_rss_mib);
        require(dev_bytes == m.header().base_bytes, "base-only dev_bytes mismatch");
        require(!m.has_shortlist() && !m.has_mtp(), "shortlist/mtp should not be loaded in base-only");
        require(free_b >= 4000ULL * 1024ULL * 1024ULL, "base-only free VRAM < 4000 MiB");
    }
    std::printf("[PASS] Test 5: live full + base-only .zlbin GPU load (0%% offload, >=+1.2 GiB reclaimed)\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <path/to/zerolattice_m5.zlbin>\n", argv[0]);
        return 2;
    }
    std::string zlbin_path = argv[1];
    test_config_spec();
    test_telemetry_and_negctrl();
    test_corrupt_zlbin_negctrl(zlbin_path);
    test_zero_offload_negctrl();
    test_live_zlbin_load(zlbin_path);
    std::printf("ALL_M07_FOUNDATION_TESTS_PASSED\n");
    return 0;
}
