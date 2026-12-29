#pragma once

#include "zl_pools.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct MDB_env;
struct io_uring;

namespace zl {

class ZLBinModel;

using Tier3Key = std::array<uint8_t, 32>;

struct Tier3Identity {
    Tier3Key weights_blake3{};
    std::string quant_spec = "zerolattice_v2_2.177bpw";
    std::string kv_codec_ver = "zl2_gaussvq8z_v1";
    std::string tokenizer_sha256;
};

struct Tier3Config {
    std::string dir;
    std::size_t slab_bytes = 10ULL * 1024 * 1024 * 1024; // 10 GiB fixed pre-allocated slab
    int min_checkpoint_tokens = 16384;
    int sparse_stride_tokens = 32768;
    bool allow_non_hugetlb_fallback = true;
    bool skip_zero_fill_if_small_test = false;
};

struct Tier3RestoreResult {
    bool hit = false;
    int n_tokens = 0;
    double load_ms = 0.0;
    double hash_ms = 0.0;
    double nvme_read_gbps = 0.0;
    std::size_t bytes = 0;
    Tier3Key key{};
};

struct Tier3Metrics {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t saves = 0;
    uint64_t evictions = 0;
    uint64_t entry_count = 0;
    double last_load_ms = 0.0;
    double last_save_ms = 0.0;
    double lmdb_open_ms = 0.0;
    bool is_hugetlb = false;
    std::size_t slab_bytes = 0;
    std::size_t write_head = 0;
};

// Compute deterministic BLAKE3 fingerprint of loaded ZLBinModel metadata & tensor checksums.
Tier3Key compute_model_weights_blake3(const ZLBinModel& model);

// Compute content-addressed BLAKE3 key binding model/quant/codec/tokenizer/meta/parent/tokens.
Tier3Key blake3_tier3_key(
    const Tier3Identity& id,
    KVMode kv_mode,
    const std::string& project_id,
    const std::string& reasoning_effort,
    const std::string& system_prompt,
    const std::string& tools_json,
    const Tier3Key& parent_key,
    const int32_t* token_ids,
    std::size_t n_tokens);

// Tier-3 Persistent NVMe Slab Store:
//   - Pre-allocated fixed ext4 slab overwritten in-place (zero extending O_DIRECT writes)
//   - HugeTLB 2 MiB 128 MiB staging ring (16 x 8 MiB stripes) dual-registered with
//     cudaHostRegister and IORING_REGISTER_BUFFERS (NEVER cudaHostAlloc!)
//   - Raw uncompressed extents with streaming XXH3_128 verification (NO LZ4/Zstd!)
//   - Atomic FlashStates ring eviction committed in LMDB before any slab overwrite
class Tier3SlabStore {
public:
    static constexpr std::size_t kAlign4K = 4096;
    static constexpr std::size_t kStripeBytes = 8ULL * 1024 * 1024;
    static constexpr int kNumStripes = 16; // 128 MiB total (<= 1 GiB registration limit)
    static constexpr std::size_t kRingBytes = kStripeBytes * kNumStripes;
    static constexpr int kReadQueueDepth = 8;

    Tier3SlabStore(Tier3Config cfg, Tier3Identity id);
    ~Tier3SlabStore();

    Tier3SlabStore(const Tier3SlabStore&) = delete;
    Tier3SlabStore& operator=(const Tier3SlabStore&) = delete;

    // Save page-aligned session state to NVMe Tier-3 slab (no-op if exact key already indexed).
    // Returns true if newly saved, false if skipped (duplicate or larger than slab).
    bool save_prefix(
        const int32_t* token_ids, std::size_t n_tokens,
        const std::vector<int32_t>& page_ids,
        const PagedDSAPool& dsa_pool,
        const GDPSlotPool& gdp_pool,
        int gdp_slot,
        const std::string& project_id,
        const std::string& reasoning_effort,
        const std::string& system_prompt,
        const std::string& tools_json,
        cudaStream_t sync_stream = nullptr);

    // Single-pass monotonic BLAKE3 longest-prefix lookup + pipelined io_uring READ_FIXED -> H2D restore.
    Tier3RestoreResult try_restore_longest_prefix(
        SessionState& session,
        const int32_t* token_ids, std::size_t n_tokens,
        std::size_t max_match_tokens,
        PagedDSAPool& dsa_pool,
        GDPSlotPool& gdp_pool,
        const std::string& project_id,
        const std::string& reasoning_effort,
        const std::string& system_prompt,
        const std::string& tools_json,
        cudaStream_t sync_stream = nullptr);

    // Lookup-only probe (used by negative-control tests).
    bool contains_key(const Tier3Key& key) const;

    // Explicit test helper to mutate identity copy is done by constructing another store instance.
    Tier3Metrics metrics() const;
    int min_checkpoint_tokens() const { return cfg_.min_checkpoint_tokens; }
    int sparse_stride_tokens() const { return cfg_.sparse_stride_tokens; }
    const std::string& dir() const { return cfg_.dir; }
    bool is_hugetlb() const { return is_hugetlb_; }
    const Tier3Identity& identity() const { return id_; }

private:
    struct LmdbEntry {
        uint64_t offset = 0;
        uint64_t total_aligned = 0;
        uint64_t payload_bytes = 0;
        uint32_t n_tokens = 0;
        uint32_t n_pages = 0;
        uint8_t kv_mode = 0;
        uint8_t pad[7]{};
        uint64_t lru_seq = 0;
        uint8_t payload_xxh3[16]{};
    };

    void init_lmdb();
    void init_slab_file();
    void init_staging_and_ring();
    void load_indexed_lengths();
    void cleanup() noexcept;

    bool lookup_entry_locked(const Tier3Key& key, LmdbEntry& out) const;
    void evict_overlapping_and_commit(uint64_t slot_off, uint64_t total_aligned);
    void commit_new_entry(const Tier3Key& key, const LmdbEntry& entry, uint64_t next_write_head);

    void write_aligned_stripe(int stripe_idx, uint64_t file_off, std::size_t nbytes);
    void read_exact_direct_unregistered_header_check();
    void materialize_slab_zeros();

    Tier3Config cfg_;
    Tier3Identity id_;
    int slab_fd_ = -1;
    MDB_env* env_ = nullptr;
    unsigned int dbi_entries_ = 0;
    unsigned int dbi_meta_ = 0;
    uint64_t write_head_ = 0;
    uint64_t next_lru_seq_ = 1;
    double lmdb_open_ms_ = 0.0;

    uint8_t* ring_buf_ = nullptr;
    std::size_t ring_mapped_bytes_ = 0;
    bool is_hugetlb_ = false;
    bool cuda_registered_ = false;
    bool ring_registered_ = false;
    bool ring_inited_ = false;
    std::unique_ptr<struct io_uring> ring_;
    cudaStream_t xfer_stream_ = nullptr;
    std::array<cudaEvent_t, kNumStripes> stripe_events_{};

    mutable std::mutex mu_;
    std::vector<int32_t> indexed_lengths_; // sorted ascending
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> saves_{0};
    std::atomic<uint64_t> evictions_{0};
    uint64_t entry_count_ = 0;
    double last_load_ms_ = 0.0;
    double last_save_ms_ = 0.0;
};

} // namespace zl
