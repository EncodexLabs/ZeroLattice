#pragma once

#include "zl_arena.h"
#include "zl_config.h"
#include "zl_kernels.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace zl {

enum class KVMode : uint8_t { FP8 = 0, ZL2 = 1 };

inline constexpr int ZL2_KV_CODES = DSA_HEAD_DIM / 8;   // 32 int16/tok
inline constexpr int ZL2_IDX_CODES = DSA_IDX_DIM / 8;   // 16 int16/tok
inline constexpr std::size_t GDP_CONV_BYTES_SLOT =
    (std::size_t)NUM_GDP_LAYERS * GDP_CONV_DIM * (GDP_CONV_K - 1) * sizeof(__nv_bfloat16);
inline constexpr std::size_t GDP_SSM_BYTES_SLOT =
    (std::size_t)NUM_GDP_LAYERS * GDP_V_HEADS * GDP_V_DIM * GDP_QK_DIM * sizeof(float);
inline constexpr std::size_t HOT_SLOT_BYTES_8L =
    (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * (2 * DSA_HEAD_DIM + 2 * 2 * sizeof(float));

// Move-only RAII pinned DDR4 buffer (HugeTLB mmap + cudaHostRegister <=1 GiB chunks when >=2 MiB, else cudaHostAlloc)
class PinnedBytes {
public:
    PinnedBytes() = default;
    explicit PinnedBytes(std::size_t nbytes);
    ~PinnedBytes();

    PinnedBytes(const PinnedBytes&) = delete;
    PinnedBytes& operator=(const PinnedBytes&) = delete;
    PinnedBytes(PinnedBytes&& o) noexcept;
    PinnedBytes& operator=(PinnedBytes&& o) noexcept;

    void* data() const { return ptr_; }
    template <typename T>
    T* as() const { return static_cast<T*>(ptr_); }
    std::size_t size() const { return size_; }
    bool empty() const { return ptr_ == nullptr || size_ == 0; }
    bool is_hugetlb() const { return is_hugetlb_; }

private:
    void release() noexcept;
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    std::size_t mapped_size_ = 0;
    bool is_hugetlb_ = false;
};

struct HostGDPSnapshot {
    PinnedBytes conv_cpu; // [32, 16896, 3] bf16
    PinnedBytes ssm_cpu;  // [32, 24, 64, 128] fp32
    int token_pos = 0;

    std::size_t nbytes() const { return conv_cpu.size() + ssm_cpu.size(); }
};

struct HostHotFP8Snapshot {
    PinnedBytes kf8; // [8, 4, 64, 256] u8
    PinnedBytes ks;  // [8, 4, 64, 2] f32
    PinnedBytes vf8; // [8, 4, 64, 256] u8
    PinnedBytes vs;  // [8, 4, 64, 2] f32
    PinnedBytes lp;  // [4] i32

    std::size_t nbytes() const { return kf8.size() + ks.size() + vf8.size() + vs.size() + lp.size(); }
};

struct HostDSAPageBundle {
    KVMode mode = KVMode::FP8;
    int n_pages = 0;

    // FP8 layout ([8, n_pages, 64, ...])
    PinnedBytes kf8, ks, vf8, vs, idx_kf8, idx_ks;

    // ZL2 layout ([8, n_pages, ...])
    PinnedBytes k_code, k_sc, v_code, v_sc, ik_code, ik_sc, box_kmin, box_kmax;
    std::optional<HostHotFP8Snapshot> hot_snap;

    std::size_t nbytes() const {
        if (mode == KVMode::ZL2) {
            return (std::size_t)n_pages * ZL2_PAGE_BYTES_8L +
                   (hot_snap.has_value() ? hot_snap->nbytes() : 0);
        }
        return (std::size_t)n_pages * FP8_PAGE_BYTES_8L;
    }
};

struct SessionState {
    std::string session_id;
    std::string project_id = "default";
    uint64_t session_uid = 0;
    uint64_t page_table_version = 0;
    int seq_len = 0;
    std::vector<int32_t> page_ids;
    int gdp_slot = -1;
    bool is_swapped = false;
    std::unique_ptr<HostGDPSnapshot> swapped_gdp;
    std::unique_ptr<HostDSAPageBundle> swapped_dsa;
    bool has_last_target_h = false;
    __nv_bfloat16* d_last_target_h = nullptr; // non-owning ptr into Engine's slot pool
    double last_touch_s = 0.0;
    int spec_full4_streak = 0;
    int spec_miss_streak = 0;

    static int n_pages_needed(int total_tokens) {
        return (total_tokens + PAGE_TOKENS - 1) / PAGE_TOKENS;
    }
};

// Active GPU pool of 32-layer GDP conv + FP32 recurrent states.
// Free stack pops 0 FIRST so Engine always reserves slot 0 as _scratch_gdp_slot (Trap #52/#56)!
class GDPSlotPool {
public:
    explicit GDPSlotPool(int max_slots = 9, cudaStream_t init_stream = nullptr);

    int max_slots() const { return max_slots_; }
    std::size_t nbytes() const { return slab_.size_bytes(); }

    __nv_bfloat16* conv_ptr() const { return conv_; }
    float* ssm_ptr() const { return ssm_; }
    __nv_bfloat16* conv_slot(int slot) const;
    float* ssm_slot(int slot) const;
    static std::size_t ssm_slot_bytes() { return GDP_SSM_BYTES_SLOT; }

    int alloc_slot(cudaStream_t stream = nullptr);
    void free_slot(int slot);
    int free_slots_count() const;

private:
    int max_slots_ = 0;
    CudaSlab slab_;
    __nv_bfloat16* conv_ = nullptr;
    float* ssm_ = nullptr;
    mutable std::mutex mu_;
    std::vector<int> free_;
};

// Unified 64-token paged DSA pool (FP8 or ZeroLattice ~2.15 bpw + 4-page HotFP8 sink/recency window).
class PagedDSAPool {
public:
    PagedDSAPool(KVMode mode, int max_pages, int max_slots = 9, cudaStream_t init_stream = nullptr);

    KVMode mode() const { return mode_; }
    bool is_zl2() const { return mode_ == KVMode::ZL2; }
    int max_pages() const { return max_pages_; }
    int max_slots() const { return max_slots_; }
    std::size_t nbytes() const { return slab_.size_bytes(); }
    std::size_t archived_nbytes() const;
    std::size_t hot_nbytes() const;

    k::PrefillDSAViews prefill_views() const;

    // FP8 per-layer base pointers ([max_pages, 64, ...])
    uint8_t* kf8(int li) const { return fp8_kf8_[li]; }
    float* ks(int li) const { return fp8_ks_[li]; }
    uint8_t* vf8(int li) const { return fp8_vf8_[li]; }
    float* vs(int li) const { return fp8_vs_[li]; }
    uint8_t* idx_kf8(int li) const { return fp8_ikf8_[li]; }
    float* idx_ks(int li) const { return fp8_iks_[li]; }

    // ZL2 per-layer base pointers ([max_pages, ...])
    int16_t* k_code(int li) const { return zl2_k_code_[li]; }
    __half* k_sc(int li) const { return zl2_k_sc_[li]; }
    int16_t* v_code(int li) const { return zl2_v_code_[li]; }
    __half* v_sc(int li) const { return zl2_v_sc_[li]; }
    int16_t* ik_code(int li) const { return zl2_ik_code_[li]; }
    __half* ik_sc(int li) const { return zl2_ik_sc_[li]; }
    __half* box_kmin(int li) const { return zl2_bmin_[li]; }
    __half* box_kmax(int li) const { return zl2_bmax_[li]; }

    // ZL2 HotFP8 window ([max_slots, 8, 4, 64, ...])
    uint8_t* hot_kf8() const { return hot_kf8_; }
    float* hot_ks() const { return hot_ks_; }
    uint8_t* hot_vf8() const { return hot_vf8_; }
    float* hot_vs() const { return hot_vs_; }
    int32_t* hot_lp() const { return hot_lp_; }

    int free_pages_count() const;
    int partition_used(const std::string& project_id) const;
    bool is_partition_protected(const std::string& project_id) const;
    void register_partition(const std::string& project_id, int reserved_pages);
    void set_reservation_decay_s(double decay_s);
    double reservation_decay_s() const;
    void touch_project(const std::string& project_id);
    bool can_alloc(const std::string& project_id, int count) const;
    std::vector<int32_t> alloc_pages(const std::string& project_id, int count);
    void ensure_session_pages(SessionState& session, int total_tokens);
    void retain_pages(const std::vector<int32_t>& page_ids);
    void release_pages(const std::vector<int32_t>& page_ids);
    int32_t copy_on_write_tail(SessionState& session, cudaStream_t stream);

    void reset_hot_slot(int slot, cudaStream_t stream);
    HostHotFP8Snapshot snapshot_hot_slot_to_host(int slot, cudaStream_t stream) const;
    void restore_hot_slot_to_gpu(const HostHotFP8Snapshot& snap, int slot, cudaStream_t stream);

private:
    bool can_alloc_unlocked(const std::string& project_id, int count) const;

    KVMode mode_ = KVMode::FP8;
    int max_pages_ = 0;
    int max_slots_ = 0;
    CudaSlab slab_;

    std::array<uint8_t*, NUM_DSA_LAYERS> fp8_kf8_{};
    std::array<float*, NUM_DSA_LAYERS> fp8_ks_{};
    std::array<uint8_t*, NUM_DSA_LAYERS> fp8_vf8_{};
    std::array<float*, NUM_DSA_LAYERS> fp8_vs_{};
    std::array<uint8_t*, NUM_DSA_LAYERS> fp8_ikf8_{};
    std::array<float*, NUM_DSA_LAYERS> fp8_iks_{};

    std::array<int16_t*, NUM_DSA_LAYERS> zl2_k_code_{};
    std::array<__half*, NUM_DSA_LAYERS> zl2_k_sc_{};
    std::array<int16_t*, NUM_DSA_LAYERS> zl2_v_code_{};
    std::array<__half*, NUM_DSA_LAYERS> zl2_v_sc_{};
    std::array<int16_t*, NUM_DSA_LAYERS> zl2_ik_code_{};
    std::array<__half*, NUM_DSA_LAYERS> zl2_ik_sc_{};
    std::array<__half*, NUM_DSA_LAYERS> zl2_bmin_{};
    std::array<__half*, NUM_DSA_LAYERS> zl2_bmax_{};

    uint8_t* hot_kf8_ = nullptr;
    float* hot_ks_ = nullptr;
    uint8_t* hot_vf8_ = nullptr;
    float* hot_vs_ = nullptr;
    int32_t* hot_lp_ = nullptr;

    mutable std::mutex mu_;
    std::vector<int32_t> free_;
    std::vector<int32_t> refcounts_;
    std::vector<std::string> owner_project_;
    std::unordered_map<std::string, int> partition_reserved_;
    std::unordered_map<std::string, int> partition_used_;
    std::unordered_map<std::string, double> partition_last_active_s_;
    double reservation_decay_s_ = 1800.0;
};

// Strictly serialized (max_concurrent_host_swaps=1) pinned DDR4 <-> GPU state swapper.
class SerializedDDR4Swapper {
public:
    static constexpr int kMaxConcurrentHostSwaps = 1;

    explicit SerializedDDR4Swapper(double min_host_avail_gib = 12.0);
    ~SerializedDDR4Swapper();

    SerializedDDR4Swapper(const SerializedDDR4Swapper&) = delete;
    SerializedDDR4Swapper& operator=(const SerializedDDR4Swapper&) = delete;

    struct SwapMetrics {
        double ms = 0.0;
        std::size_t bytes = 0;
        double gbps = 0.0;
    };

    HostGDPSnapshot snapshot_gdp_to_host(const GDPSlotPool& gdp_pool, int slot, int token_pos);
    double restore_gdp_to_gpu(const HostGDPSnapshot& snap, GDPSlotPool& gdp_pool, int slot);
    SwapMetrics swap_out_session(SessionState& session, PagedDSAPool& dsa_pool, GDPSlotPool& gdp_pool);
    SwapMetrics swap_in_session(SessionState& session, PagedDSAPool& dsa_pool, GDPSlotPool& gdp_pool);

    int max_concurrent_seen() const { return max_concurrent_seen_.load(); }
    int active_swaps() const { return active_swaps_.load(); }
    double total_swap_out_ms() const { return total_swap_out_ms_; }
    double total_swap_in_ms() const { return total_swap_in_ms_; }
    std::size_t total_bytes_out() const { return total_bytes_out_; }
    std::size_t total_bytes_in() const { return total_bytes_in_; }

private:
    void guard_host_ram(std::size_t need_bytes) const;
    void track_enter();
    void track_exit();

    double min_host_avail_gib_ = 12.0;
    cudaStream_t xfer_stream_ = nullptr;
    std::mutex swap_mu_;
    std::atomic<int> active_swaps_{0};
    std::atomic<int> max_concurrent_seen_{0};
    double total_swap_out_ms_ = 0.0;
    double total_swap_in_ms_ = 0.0;
    std::size_t total_bytes_out_ = 0;
    std::size_t total_bytes_in_ = 0;
};

using Sha256Digest = std::array<uint8_t, 32>;

// W5: Raw-buffer Zen 3 AVX2 XXH3_128 hash over contiguous int32 token IDs (<0.2 ms @ 1M tok).
Sha256Digest xxh3_128_tokens(const int32_t* token_ids, std::size_t n_tokens);

std::vector<Sha256Digest> compute_page_chain_hashes(
    const int32_t* token_ids, std::size_t n_tokens,
    const std::string& system_prompt = "",
    const std::string& available_tools_json = "",
    const std::string& reasoning_effort = "high",
    const std::string& project_id = "default",
    std::size_t max_pages = 0);

std::string sha256_hex(const Sha256Digest& d);

struct PrefixEntry {
    Sha256Digest chain_key{};
    std::string key_hex;
    std::string project_id;
    int n_tokens = 0;
    std::vector<int32_t> page_ids;
    HostGDPSnapshot gdp_snapshot;
    std::optional<HostHotFP8Snapshot> hot_snap;
    double last_access_s = 0.0;
    std::size_t host_bytes() const {
        return gdp_snapshot.nbytes() + (hot_snap.has_value() ? hot_snap->nbytes() : 0);
    }
};

// Page-aligned PrefixCache with O(N) chained SHA-256 and project-isolated host GDP quotas.
class PrefixCache {
public:
    explicit PrefixCache(PagedDSAPool& dsa_pool, double max_host_gdp_gib = 8.0);

    std::size_t host_bytes() const { return host_bytes_; }
    std::size_t max_host_bytes() const { return max_host_bytes_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t generation() const { return generation_; }

    void register_project_host_quota(const std::string& project_id, double max_host_gdp_gib);

    std::string insert_prefix(
        const int32_t* token_ids, std::size_t n_tokens,
        const std::vector<int32_t>& page_ids,
        GDPSlotPool& gdp_pool, int gdp_slot,
        SerializedDDR4Swapper& swapper,
        int session_seq_len = -1,
        const std::string& system_prompt = "",
        const std::string& available_tools_json = "",
        const std::string& reasoning_effort = "high",
        const std::string& project_id = "default",
        cudaStream_t stream = nullptr);

    const PrefixEntry* match_longest_prefix(
        const int32_t* token_ids, std::size_t n_tokens,
        const std::string& system_prompt = "",
        const std::string& available_tools_json = "",
        const std::string& reasoning_effort = "high",
        const std::string& project_id = "default",
        int step_tokens = PAGE_TOKENS,
        std::size_t max_tokens = 0);

    int clear_project(const std::string& project_id);
    int evict_lru_for_pages(const std::string& project_id, int need_pages);

private:
    struct DigestHash {
        std::size_t operator()(const Sha256Digest& d) const noexcept {
            std::size_t h = 0;
            std::memcpy(&h, d.data(), sizeof(h));
            return h;
        }
    };

    void evict_entry(const Sha256Digest& key);
    void evict_for_insert(const std::string& project_id, std::size_t need_bytes);

    PagedDSAPool& dsa_pool_;
    std::size_t max_host_bytes_ = 0;
    std::list<PrefixEntry> lru_; // front = LRU, back = MRU
    std::unordered_map<Sha256Digest, std::list<PrefixEntry>::iterator, DigestHash> map_;
    std::unordered_map<std::string, std::size_t> project_quotas_;
    std::unordered_map<std::string, std::size_t> project_bytes_;
    std::size_t host_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t generation_ = 0;
};

} // namespace zl
