#include "zl_tier3.h"
#include "zl_arena.h"

#include <blake3.h>
#include <liburing.h>
#include <lmdb.h>
#include <xxhash.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace zl {

namespace {

inline double now_mono_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

inline std::size_t align_up_4k(std::size_t n) {
    return (n + Tier3SlabStore::kAlign4K - 1) & ~(Tier3SlabStore::kAlign4K - 1);
}

inline void cuda_chk(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

struct alignas(4096) Tier3BlobHeader {
    char magic[4];              // "ZLT3"
    uint32_t version;           // 1
    uint32_t kv_mode;           // 0 = FP8, 1 = ZL2
    uint32_t n_tokens;
    uint32_t n_pages;
    uint32_t reserved0;
    uint64_t total_bytes_aligned;
    uint64_t payload_bytes;
    uint8_t key_blake3[32];
    uint8_t payload_xxh3[16];
    uint8_t pad[4096 - 88];
};
static_assert(sizeof(Tier3BlobHeader) == 4096, "Tier3BlobHeader must be exactly 4096 bytes");

struct DevSeg {
    void* ptr = nullptr;
    std::size_t nbytes = 0;
};

struct PageRun {
    int32_t start_page = 0;
    int32_t count = 0;
};

std::vector<PageRun> build_page_runs(const std::vector<int32_t>& page_ids) {
    std::vector<PageRun> runs;
    if (page_ids.empty()) return runs;
    runs.reserve(16);
    int32_t rs = page_ids[0];
    int32_t rc = 1;
    for (std::size_t i = 1; i < page_ids.size(); ++i) {
        if (page_ids[i] == rs + rc) {
            ++rc;
        } else {
            runs.push_back({rs, rc});
            rs = page_ids[i];
            rc = 1;
        }
    }
    runs.push_back({rs, rc});
    return runs;
}

std::size_t calc_payload_bytes(KVMode mode, int n_pages, bool has_hot_slot) {
    std::size_t tot = GDP_CONV_BYTES_SLOT + GDP_SSM_BYTES_SLOT;
    if (mode == KVMode::ZL2 && has_hot_slot) {
        constexpr std::size_t hkv_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * DSA_HEAD_DIM;
        constexpr std::size_t hkvs_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * 2 * sizeof(float);
        constexpr std::size_t hlp_s = (std::size_t)HOT_PAGES * sizeof(int32_t);
        tot += 2 * hkv_s + 2 * hkvs_s + hlp_s;
    }
    tot += (std::size_t)n_pages * (mode == KVMode::ZL2 ? ZL2_PAGE_BYTES_8L : FP8_PAGE_BYTES_8L);
    return tot;
}

std::vector<DevSeg> build_gpu_segments(
    const std::vector<int32_t>& page_ids,
    const PagedDSAPool& dsa_pool,
    const GDPSlotPool& gdp_pool,
    int gdp_slot
) {
    std::vector<DevSeg> segs;
    segs.reserve(128);
    segs.push_back({gdp_pool.conv_slot(gdp_slot), GDP_CONV_BYTES_SLOT});
    segs.push_back({gdp_pool.ssm_slot(gdp_slot), GDP_SSM_BYTES_SLOT});

    const bool is_zl2 = dsa_pool.is_zl2();
    if (is_zl2) {
        constexpr std::size_t hkv_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * DSA_HEAD_DIM;
        constexpr std::size_t hkvs_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * 2 * sizeof(float);
        constexpr std::size_t hlp_s = (std::size_t)HOT_PAGES * sizeof(int32_t);
        segs.push_back({dsa_pool.hot_kf8() + (std::size_t)gdp_slot * hkv_s, hkv_s});
        segs.push_back({dsa_pool.hot_ks() + (std::size_t)gdp_slot * (hkvs_s / sizeof(float)), hkvs_s});
        segs.push_back({dsa_pool.hot_vf8() + (std::size_t)gdp_slot * hkv_s, hkv_s});
        segs.push_back({dsa_pool.hot_vs() + (std::size_t)gdp_slot * (hkvs_s / sizeof(float)), hkvs_s});
        segs.push_back({dsa_pool.hot_lp() + (std::size_t)gdp_slot * HOT_PAGES, hlp_s});
    }

    auto runs = build_page_runs(page_ids);
    auto push_runs = [&](void* base_ptr, std::size_t page_bytes) {
        auto* base = static_cast<uint8_t*>(base_ptr);
        for (const auto& r : runs) {
            segs.push_back({base + (std::size_t)r.start_page * page_bytes, (std::size_t)r.count * page_bytes});
        }
    };

    if (!is_zl2) {
        constexpr std::size_t kv_p = (std::size_t)PAGE_TOKENS * DSA_HEAD_DIM;
        constexpr std::size_t kvs_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(float);
        constexpr std::size_t ik_p = (std::size_t)PAGE_TOKENS * DSA_IDX_DIM;
        constexpr std::size_t iks_p = (std::size_t)PAGE_TOKENS * sizeof(float);
        for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
            push_runs(dsa_pool.kf8(li), kv_p);
            push_runs(dsa_pool.ks(li), kvs_p);
            push_runs(dsa_pool.vf8(li), kv_p);
            push_runs(dsa_pool.vs(li), kvs_p);
            push_runs(dsa_pool.idx_kf8(li), ik_p);
            push_runs(dsa_pool.idx_ks(li), iks_p);
        }
    } else {
        constexpr std::size_t kc_p = (std::size_t)PAGE_TOKENS * ZL2_KV_CODES * sizeof(int16_t);
        constexpr std::size_t ksc_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(__half);
        constexpr std::size_t ikc_p = (std::size_t)PAGE_TOKENS * ZL2_IDX_CODES * sizeof(int16_t);
        constexpr std::size_t iksc_p = (std::size_t)PAGE_TOKENS * sizeof(__half);
        constexpr std::size_t box_p = (std::size_t)DSA_IDX_DIM * sizeof(__half);
        for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
            push_runs(dsa_pool.k_code(li), kc_p);
            push_runs(dsa_pool.k_sc(li), ksc_p);
            push_runs(dsa_pool.v_code(li), kc_p);
            push_runs(dsa_pool.v_sc(li), ksc_p);
            push_runs(dsa_pool.ik_code(li), ikc_p);
            push_runs(dsa_pool.ik_sc(li), iksc_p);
            push_runs(dsa_pool.box_kmin(li), box_p);
            push_runs(dsa_pool.box_kmax(li), box_p);
        }
    }
    return segs;
}

inline void blake3_add_str(blake3_hasher& h, const char* tag, std::size_t tlen, const std::string& v) {
    blake3_hasher_update(&h, tag, tlen);
    uint64_t l = static_cast<uint64_t>(v.size());
    blake3_hasher_update(&h, &l, sizeof(l));
    if (l > 0) blake3_hasher_update(&h, v.data(), l);
}

void init_blake3_prefix_header(
    blake3_hasher& h,
    const Tier3Identity& id,
    const std::string& project_id,
    const std::string& reasoning_effort,
    const std::string& system_prompt,
    const std::string& tools_json,
    const Tier3Key& parent_key
) {
    blake3_hasher_init(&h);
    static constexpr char kTag[] = "ZLT3KEY1";
    blake3_hasher_update(&h, kTag, 8);
    uint64_t wf_len = static_cast<uint64_t>(id.weights_blake3.size());
    blake3_hasher_update(&h, &wf_len, sizeof(wf_len));
    blake3_hasher_update(&h, id.weights_blake3.data(), id.weights_blake3.size());
    blake3_add_str(h, "quant", 5, id.quant_spec);
    blake3_add_str(h, "codec", 5, id.kv_codec_ver);
    blake3_add_str(h, "tok", 3, id.tokenizer_sha256);
    blake3_add_str(h, "proj", 4, project_id);
    blake3_add_str(h, "eff", 3, reasoning_effort);
    blake3_add_str(h, "sys", 3, system_prompt);
    blake3_add_str(h, "tools", 5, tools_json);
    blake3_hasher_update(&h, "parent", 6);
    blake3_hasher_update(&h, parent_key.data(), parent_key.size());
}

inline void finalize_with_token_count(const blake3_hasher& token_stream_base, uint64_t n_tokens, Tier3Key& out) {
    // Note: matches w5_fast_hash.py EXACTLY when built from header + "toks" + u64(n_tokens) + tokens.
    (void)token_stream_base;
    (void)n_tokens;
    (void)out;
}

inline void mdb_chk(int rc, const char* msg) {
    if (rc != MDB_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": " + mdb_strerror(rc));
    }
}

struct Xxh3StateGuard {
    XXH3_state_t* st = nullptr;
    Xxh3StateGuard() : st(XXH3_createState()) {
        if (!st) throw std::runtime_error("XXH3_createState failed");
        XXH3_128bits_reset(st);
    }
    ~Xxh3StateGuard() {
        if (st) XXH3_freeState(st);
    }
};

inline void pack_xxh128(const XXH128_hash_t& d, uint8_t out[16]) {
    std::memcpy(out, &d.low64, 8);
    std::memcpy(out + 8, &d.high64, 8);
}

// Segment cursor to stream arbitrarily aligned byte spans between GPU segments and 8 MiB stripes.
struct SegCursor {
    const std::vector<DevSeg>& segs;
    std::size_t idx = 0;
    std::size_t off = 0;

    void copy_to_host(uint8_t* dst, std::size_t nbytes, cudaStream_t st) {
        std::size_t done = 0;
        while (done < nbytes && idx < segs.size()) {
            std::size_t avail = segs[idx].nbytes - off;
            std::size_t take = std::min(avail, nbytes - done);
            if (take > 0) {
                cuda_chk(cudaMemcpyAsync(
                    dst + done,
                    static_cast<const uint8_t*>(segs[idx].ptr) + off,
                    take, cudaMemcpyDeviceToHost, st), "tier3 d2h");
                done += take;
                off += take;
            }
            if (off >= segs[idx].nbytes) {
                ++idx;
                off = 0;
            }
        }
        if (done != nbytes) throw std::runtime_error("tier3 copy_to_host underrun");
    }

    void copy_to_device(const uint8_t* src, std::size_t nbytes, cudaStream_t st) {
        std::size_t done = 0;
        while (done < nbytes && idx < segs.size()) {
            std::size_t avail = segs[idx].nbytes - off;
            std::size_t take = std::min(avail, nbytes - done);
            if (take > 0) {
                cuda_chk(cudaMemcpyAsync(
                    static_cast<uint8_t*>(segs[idx].ptr) + off,
                    src + done,
                    take, cudaMemcpyHostToDevice, st), "tier3 h2d");
                done += take;
                off += take;
            }
            if (off >= segs[idx].nbytes) {
                ++idx;
                off = 0;
            }
        }
        if (done != nbytes) throw std::runtime_error("tier3 copy_to_device underrun");
    }
};

} // namespace

Tier3Key compute_model_weights_blake3(const ZLBinModel& model) {
    blake3_hasher h;
    blake3_hasher_init(&h);
    const auto& hdr = model.header();
    blake3_hasher_update(&h, "ZLBNFP1", 7);
    blake3_hasher_update(&h, &hdr.version, sizeof(hdr.version));
    blake3_hasher_update(&h, &hdr.meta_fnv1a64, sizeof(hdr.meta_fnv1a64));
    blake3_hasher_update(&h, &hdr.base_bytes, sizeof(hdr.base_bytes));
    blake3_hasher_update(&h, &hdr.shortlist_bytes, sizeof(hdr.shortlist_bytes));
    blake3_hasher_update(&h, &hdr.mtp_bytes, sizeof(hdr.mtp_bytes));
    blake3_hasher_update(&h, &hdr.num_tensors, sizeof(hdr.num_tensors));
    Tier3Key out{};
    blake3_hasher_finalize(&h, out.data(), out.size());
    return out;
}

Tier3Key blake3_tier3_key(
    const Tier3Identity& id,
    KVMode kv_mode,
    const std::string& project_id,
    const std::string& reasoning_effort,
    const std::string& system_prompt,
    const std::string& tools_json,
    const Tier3Key& parent_key,
    const int32_t* token_ids,
    std::size_t n_tokens
) {
    (void)kv_mode;
    blake3_hasher h;
    init_blake3_prefix_header(h, id, project_id, reasoning_effort, system_prompt, tools_json, parent_key);
    blake3_hasher_update(&h, "toks", 4);
    uint64_t nt = static_cast<uint64_t>(n_tokens);
    blake3_hasher_update(&h, &nt, sizeof(nt));
    if (n_tokens > 0) {
        blake3_hasher_update(&h, token_ids, n_tokens * sizeof(int32_t));
    }
    Tier3Key out{};
    blake3_hasher_finalize(&h, out.data(), out.size());
    return out;
}

// ---------------------------------------------------------------------------
// Tier3SlabStore
// ---------------------------------------------------------------------------
Tier3SlabStore::Tier3SlabStore(Tier3Config cfg, Tier3Identity id)
    : cfg_(std::move(cfg)), id_(std::move(id)) {
    if (cfg_.dir.empty()) throw std::invalid_argument("Tier3SlabStore dir cannot be empty");
    cfg_.slab_bytes = align_up_4k(std::max<std::size_t>(cfg_.slab_bytes, 16ULL * 1024 * 1024));
    if (::mkdir(cfg_.dir.c_str(), 0755) != 0 && errno != EEXIST) {
        throw std::runtime_error("mkdir tier3 dir failed: " + cfg_.dir);
    }
    try {
        init_lmdb();
        init_staging_and_ring();
        init_slab_file();
        load_indexed_lengths();
    } catch (...) {
        cleanup();
        throw;
    }
}

Tier3SlabStore::~Tier3SlabStore() {
    cleanup();
}

void Tier3SlabStore::cleanup() noexcept {
    if (xfer_stream_) {
        (void)cudaStreamSynchronize(xfer_stream_);
    }
    for (auto& ev : stripe_events_) {
        if (ev) {
            cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    if (xfer_stream_) {
        cudaStreamDestroy(xfer_stream_);
        xfer_stream_ = nullptr;
    }
    if (ring_registered_ && ring_) {
        (void)io_uring_unregister_buffers(ring_.get());
        ring_registered_ = false;
    }
    if (ring_inited_ && ring_) {
        io_uring_queue_exit(ring_.get());
        ring_inited_ = false;
    }
    ring_.reset();
    if (cuda_registered_ && ring_buf_) {
        (void)cudaHostUnregister(ring_buf_);
        (void)cudaGetLastError();
        cuda_registered_ = false;
    }
    if (ring_buf_) {
        if (is_hugetlb_) {
            ::munmap(ring_buf_, ring_mapped_bytes_);
        } else {
            std::free(ring_buf_);
        }
        ring_buf_ = nullptr;
        ring_mapped_bytes_ = 0;
    }
    if (slab_fd_ >= 0) {
        ::close(slab_fd_);
        slab_fd_ = -1;
    }
    if (env_) {
        mdb_env_close(env_);
        env_ = nullptr;
    }
}

void Tier3SlabStore::init_lmdb() {
    double t0 = now_mono_s();
    std::string db_dir = cfg_.dir + "/index.lmdb";
    if (::mkdir(db_dir.c_str(), 0755) != 0 && errno != EEXIST) {
        throw std::runtime_error("mkdir index.lmdb failed: " + db_dir);
    }
    mdb_chk(mdb_env_create(&env_), "mdb_env_create");
    mdb_chk(mdb_env_set_maxdbs(env_, 4), "mdb_env_set_maxdbs");
    mdb_chk(mdb_env_set_mapsize(env_, 128ULL * 1024 * 1024), "mdb_env_set_mapsize");
    mdb_chk(mdb_env_open(env_, db_dir.c_str(), 0, 0644), "mdb_env_open");

    MDB_txn* txn = nullptr;
    mdb_chk(mdb_txn_begin(env_, nullptr, 0, &txn), "mdb_txn_begin init");
    mdb_chk(mdb_dbi_open(txn, "entries", MDB_CREATE, &dbi_entries_), "mdb_dbi_open entries");
    mdb_chk(mdb_dbi_open(txn, "meta", MDB_CREATE, &dbi_meta_), "mdb_dbi_open meta");

    MDB_val k{}, v{};
    const char* wh_key = "write_head";
    k.mv_size = std::strlen(wh_key);
    k.mv_data = const_cast<char*>(wh_key);
    if (mdb_get(txn, dbi_meta_, &k, &v) == MDB_SUCCESS && v.mv_size == sizeof(uint64_t)) {
        std::memcpy(&write_head_, v.mv_data, sizeof(uint64_t));
        if (write_head_ >= cfg_.slab_bytes || (write_head_ % kAlign4K) != 0) write_head_ = 0;
    }
    const char* lru_key = "next_lru_seq";
    k.mv_size = std::strlen(lru_key);
    k.mv_data = const_cast<char*>(lru_key);
    if (mdb_get(txn, dbi_meta_, &k, &v) == MDB_SUCCESS && v.mv_size == sizeof(uint64_t)) {
        std::memcpy(&next_lru_seq_, v.mv_data, sizeof(uint64_t));
    }
    mdb_chk(mdb_txn_commit(txn), "mdb_txn_commit init");
    lmdb_open_ms_ = (now_mono_s() - t0) * 1000.0;
}

void Tier3SlabStore::init_staging_and_ring() {
    // Landmine #9: NEVER cudaHostAlloc() with io_uring O_DIRECT!
    void* p = ::mmap(nullptr, kRingBytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (p != MAP_FAILED) {
        ring_buf_ = static_cast<uint8_t*>(p);
        ring_mapped_bytes_ = kRingBytes;
        is_hugetlb_ = true;
    } else if (cfg_.allow_non_hugetlb_fallback) {
        void* ap = nullptr;
        if (::posix_memalign(&ap, kAlign4K, kRingBytes) != 0 || ap == nullptr) {
            throw std::runtime_error("Tier3SlabStore staging posix_memalign failed");
        }
        ring_buf_ = static_cast<uint8_t*>(ap);
        ring_mapped_bytes_ = kRingBytes;
        is_hugetlb_ = false;
    } else {
        throw std::runtime_error("Tier3SlabStore MAP_HUGETLB mmap failed");
    }

    // Touch one byte per 2 MiB page so HugeTLB pages are materialized before DMA registration.
    for (std::size_t off = 0; off < kRingBytes; off += (2ULL * 1024 * 1024)) {
        ring_buf_[off] = 0;
    }
    cuda_chk(cudaHostRegister(ring_buf_, kRingBytes, cudaHostRegisterDefault), "tier3 cudaHostRegister");
    cuda_registered_ = true;

    ring_ = std::make_unique<struct io_uring>();
    int rrc = io_uring_queue_init(64, ring_.get(), 0);
    if (rrc < 0) {
        throw std::runtime_error("io_uring_queue_init failed: " + std::string(std::strerror(-rrc)));
    }
    ring_inited_ = true;

    struct iovec iovs[kNumStripes];
    for (int i = 0; i < kNumStripes; ++i) {
        iovs[i].iov_base = ring_buf_ + (std::size_t)i * kStripeBytes;
        iovs[i].iov_len = kStripeBytes;
    }
    rrc = io_uring_register_buffers(ring_.get(), iovs, kNumStripes);
    if (rrc < 0) {
        throw std::runtime_error("io_uring_register_buffers failed: " + std::string(std::strerror(-rrc)));
    }
    ring_registered_ = true;

    cuda_chk(cudaStreamCreateWithFlags(&xfer_stream_, cudaStreamNonBlocking), "tier3 stream");
    for (int i = 0; i < kNumStripes; ++i) {
        cuda_chk(cudaEventCreateWithFlags(&stripe_events_[i], cudaEventDisableTiming), "tier3 event");
    }
}

void Tier3SlabStore::materialize_slab_zeros() {
    for (int i = 0; i < kNumStripes; ++i) {
        std::memset(ring_buf_ + (std::size_t)i * kStripeBytes, 0, kStripeBytes);
    }
    uint64_t off = 0;
    int inflight = 0;
    uint64_t seq = 0;
    while (off < cfg_.slab_bytes || inflight > 0) {
        while (off < cfg_.slab_bytes && inflight < kReadQueueDepth) {
            int s = static_cast<int>(seq % kNumStripes);
            std::size_t take = std::min<std::size_t>(kStripeBytes, cfg_.slab_bytes - off);
            struct io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
            if (!sqe) break;
            io_uring_prep_write_fixed(sqe, slab_fd_, ring_buf_ + (std::size_t)s * kStripeBytes,
                                      static_cast<unsigned>(take), off, s);
            io_uring_sqe_set_data64(sqe, seq);
            off += take;
            ++seq;
            ++inflight;
        }
        if (inflight > 0) {
            int src = io_uring_submit(ring_.get());
            if (src < 0) throw std::runtime_error("tier3 init submit failed: " + std::string(std::strerror(-src)));
            struct io_uring_cqe* cqe = nullptr;
            int wrc = io_uring_wait_cqe(ring_.get(), &cqe);
            if (wrc < 0) throw std::runtime_error("tier3 init wait_cqe failed: " + std::string(std::strerror(-wrc)));
            if (cqe->res < 0) throw std::runtime_error("tier3 init write failed: " + std::string(std::strerror(-cqe->res)));
            io_uring_cqe_seen(ring_.get(), cqe);
            --inflight;
        }
    }
    if (::fdatasync(slab_fd_) != 0) {
        throw std::runtime_error("tier3 fdatasync failed");
    }
}

void Tier3SlabStore::init_slab_file() {
    std::string slab_path = cfg_.dir + "/slab_0.bin";
    slab_fd_ = ::open(slab_path.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0644);
    if (slab_fd_ < 0) {
        throw std::runtime_error("open O_DIRECT slab failed: " + slab_path + " (" + std::strerror(errno) + ")");
    }
    struct stat st{};
    if (::fstat(slab_fd_, &st) != 0) {
        throw std::runtime_error("fstat slab failed");
    }

    bool slab_inited = false;
    uint64_t stored_sz = 0;
    {
        MDB_txn* txn = nullptr;
        mdb_chk(mdb_txn_begin(env_, nullptr, MDB_RDONLY, &txn), "mdb_txn_begin meta ro");
        MDB_val k{}, v{};
        const char* ik = "slab_initialized";
        k.mv_size = std::strlen(ik);
        k.mv_data = const_cast<char*>(ik);
        if (mdb_get(txn, dbi_meta_, &k, &v) == MDB_SUCCESS && v.mv_size == sizeof(uint64_t)) {
            uint64_t flag = 0;
            std::memcpy(&flag, v.mv_data, sizeof(uint64_t));
            slab_inited = (flag == 1);
        }
        const char* sk = "slab_bytes";
        k.mv_size = std::strlen(sk);
        k.mv_data = const_cast<char*>(sk);
        if (mdb_get(txn, dbi_meta_, &k, &v) == MDB_SUCCESS && v.mv_size == sizeof(uint64_t)) {
            std::memcpy(&stored_sz, v.mv_data, sizeof(uint64_t));
        }
        mdb_txn_abort(txn);
    }

    if (!slab_inited || static_cast<std::size_t>(st.st_size) != cfg_.slab_bytes || stored_sz != cfg_.slab_bytes) {
        // Landmine #10: pre-allocate & materialize ext4 extents ONCE so all future O_DIRECT writes overwrite in-place.
        int frc = ::posix_fallocate(slab_fd_, 0, static_cast<off_t>(cfg_.slab_bytes));
        if (frc != 0) {
            throw std::runtime_error("posix_fallocate slab failed: " + std::string(std::strerror(frc)));
        }
        if (static_cast<std::size_t>(st.st_size) > cfg_.slab_bytes) {
            if (::ftruncate(slab_fd_, static_cast<off_t>(cfg_.slab_bytes)) != 0) {
                throw std::runtime_error("ftruncate slab failed");
            }
        }
        if (!cfg_.skip_zero_fill_if_small_test) {
            materialize_slab_zeros();
        }
        MDB_txn* txn = nullptr;
        mdb_chk(mdb_txn_begin(env_, nullptr, 0, &txn), "mdb_txn_begin mark init");
        // If slab size changed, wipe old entries atomically.
        if (stored_sz != 0 && stored_sz != cfg_.slab_bytes) {
            mdb_chk(mdb_drop(txn, dbi_entries_, 0), "mdb_drop entries");
            write_head_ = 0;
        }
        uint64_t one = 1, sb = cfg_.slab_bytes;
        MDB_val k{}, v{};
        const char* ik = "slab_initialized";
        k = {std::strlen(ik), const_cast<char*>(ik)};
        v = {sizeof(uint64_t), &one};
        mdb_chk(mdb_put(txn, dbi_meta_, &k, &v, 0), "put slab_initialized");
        const char* sk = "slab_bytes";
        k = {std::strlen(sk), const_cast<char*>(sk)};
        v = {sizeof(uint64_t), &sb};
        mdb_chk(mdb_put(txn, dbi_meta_, &k, &v, 0), "put slab_bytes");
        const char* wk = "write_head";
        k = {std::strlen(wk), const_cast<char*>(wk)};
        v = {sizeof(uint64_t), &write_head_};
        mdb_chk(mdb_put(txn, dbi_meta_, &k, &v, 0), "put write_head");
        mdb_chk(mdb_txn_commit(txn), "commit mark init");
    }
}

void Tier3SlabStore::load_indexed_lengths() {
    std::vector<int32_t> lens;
    uint64_t cnt = 0;
    MDB_txn* txn = nullptr;
    mdb_chk(mdb_txn_begin(env_, nullptr, MDB_RDONLY, &txn), "mdb_txn_begin scan");
    MDB_cursor* cur = nullptr;
    mdb_chk(mdb_cursor_open(txn, dbi_entries_, &cur), "mdb_cursor_open scan");
    MDB_val k{}, v{};
    int rc = mdb_cursor_get(cur, &k, &v, MDB_FIRST);
    while (rc == MDB_SUCCESS) {
        if (v.mv_size == sizeof(LmdbEntry)) {
            LmdbEntry e{};
            std::memcpy(&e, v.mv_data, sizeof(e));
            lens.push_back(static_cast<int32_t>(e.n_tokens));
            ++cnt;
        }
        rc = mdb_cursor_get(cur, &k, &v, MDB_NEXT);
    }
    mdb_cursor_close(cur);
    mdb_txn_abort(txn);
    std::sort(lens.begin(), lens.end());
    lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
    indexed_lengths_ = std::move(lens);
    entry_count_ = cnt;
}

bool Tier3SlabStore::lookup_entry_locked(const Tier3Key& key, LmdbEntry& out) const {
    MDB_txn* txn = nullptr;
    if (mdb_txn_begin(env_, nullptr, MDB_RDONLY, &txn) != MDB_SUCCESS) return false;
    MDB_val k{key.size(), const_cast<uint8_t*>(key.data())};
    MDB_val v{};
    int rc = mdb_get(txn, dbi_entries_, &k, &v);
    bool ok = (rc == MDB_SUCCESS && v.mv_size == sizeof(LmdbEntry));
    if (ok) std::memcpy(&out, v.mv_data, sizeof(LmdbEntry));
    mdb_txn_abort(txn);
    return ok;
}

bool Tier3SlabStore::contains_key(const Tier3Key& key) const {
    std::lock_guard<std::mutex> lk(mu_);
    LmdbEntry e{};
    return lookup_entry_locked(key, e);
}

void Tier3SlabStore::evict_overlapping_and_commit(uint64_t slot_off, uint64_t total_aligned) {
    // Atomic FlashStates rule: delete every overlapping index entry AND commit BEFORE writing slab bytes!
    const uint64_t slot_end = slot_off + total_aligned;
    MDB_txn* txn = nullptr;
    mdb_chk(mdb_txn_begin(env_, nullptr, 0, &txn), "mdb_txn_begin evict");
    MDB_cursor* cur = nullptr;
    mdb_chk(mdb_cursor_open(txn, dbi_entries_, &cur), "mdb_cursor_open evict");
    MDB_val k{}, v{};
    std::vector<Tier3Key> to_del;
    int rc = mdb_cursor_get(cur, &k, &v, MDB_FIRST);
    while (rc == MDB_SUCCESS) {
        if (k.mv_size == 32 && v.mv_size == sizeof(LmdbEntry)) {
            LmdbEntry e{};
            std::memcpy(&e, v.mv_data, sizeof(e));
            uint64_t e_end = e.offset + e.total_aligned;
            if (slot_off < e_end && e.offset < slot_end) {
                Tier3Key dk{};
                std::memcpy(dk.data(), k.mv_data, 32);
                to_del.push_back(dk);
            }
        }
        rc = mdb_cursor_get(cur, &k, &v, MDB_NEXT);
    }
    mdb_cursor_close(cur);
    for (const auto& dk : to_del) {
        MDB_val mk{32, const_cast<uint8_t*>(dk.data())};
        (void)mdb_del(txn, dbi_entries_, &mk, nullptr);
    }
    mdb_chk(mdb_txn_commit(txn), "mdb_txn_commit evict");
    if (!to_del.empty()) {
        evictions_.fetch_add(static_cast<uint64_t>(to_del.size()));
        load_indexed_lengths();
    }
}

void Tier3SlabStore::commit_new_entry(const Tier3Key& key, const LmdbEntry& entry, uint64_t next_write_head) {
    MDB_txn* txn = nullptr;
    mdb_chk(mdb_txn_begin(env_, nullptr, 0, &txn), "mdb_txn_begin insert");
    MDB_val k{32, const_cast<uint8_t*>(key.data())};
    MDB_val v{sizeof(LmdbEntry), const_cast<LmdbEntry*>(&entry)};
    mdb_chk(mdb_put(txn, dbi_entries_, &k, &v, 0), "mdb_put entry");
    const char* wk = "write_head";
    k = {std::strlen(wk), const_cast<char*>(wk)};
    v = {sizeof(uint64_t), &next_write_head};
    mdb_chk(mdb_put(txn, dbi_meta_, &k, &v, 0), "mdb_put write_head");
    uint64_t lru = next_lru_seq_;
    const char* lk = "next_lru_seq";
    k = {std::strlen(lk), const_cast<char*>(lk)};
    v = {sizeof(uint64_t), &lru};
    mdb_chk(mdb_put(txn, dbi_meta_, &k, &v, 0), "mdb_put next_lru_seq");
    mdb_chk(mdb_txn_commit(txn), "mdb_txn_commit insert");
    write_head_ = next_write_head;
    if (!std::binary_search(indexed_lengths_.begin(), indexed_lengths_.end(), static_cast<int32_t>(entry.n_tokens))) {
        indexed_lengths_.push_back(static_cast<int32_t>(entry.n_tokens));
        std::sort(indexed_lengths_.begin(), indexed_lengths_.end());
    }
    entry_count_ += 1;
}

void Tier3SlabStore::write_aligned_stripe(int stripe_idx, uint64_t file_off, std::size_t nbytes) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
    if (!sqe) throw std::runtime_error("io_uring_get_sqe exhausted");
    io_uring_prep_write_fixed(sqe, slab_fd_, ring_buf_ + (std::size_t)stripe_idx * kStripeBytes,
                              static_cast<unsigned>(nbytes), file_off, stripe_idx);
    int src = io_uring_submit(ring_.get());
    if (src < 0) throw std::runtime_error("io_uring_submit write failed: " + std::string(std::strerror(-src)));
    struct io_uring_cqe* cqe = nullptr;
    int wrc = io_uring_wait_cqe(ring_.get(), &cqe);
    if (wrc < 0) throw std::runtime_error("io_uring_wait_cqe write failed: " + std::string(std::strerror(-wrc)));
    int res = cqe->res;
    io_uring_cqe_seen(ring_.get(), cqe);
    if (res < 0 || static_cast<std::size_t>(res) != nbytes) {
        throw std::runtime_error("io_uring write_fixed short/err: " + std::to_string(res));
    }
}

bool Tier3SlabStore::save_prefix(
    const int32_t* token_ids, std::size_t n_tokens,
    const std::vector<int32_t>& page_ids,
    const PagedDSAPool& dsa_pool,
    const GDPSlotPool& gdp_pool,
    int gdp_slot,
    const std::string& project_id,
    const std::string& reasoning_effort,
    const std::string& system_prompt,
    const std::string& tools_json,
    cudaStream_t sync_stream
) {
    std::size_t aligned = (n_tokens / PAGE_TOKENS) * PAGE_TOKENS;
    if (aligned == 0 || gdp_slot < 0) return false;
    int n_pages = static_cast<int>(aligned / PAGE_TOKENS);
    if (static_cast<int>(page_ids.size()) < n_pages) {
        throw std::invalid_argument("Tier3SlabStore::save_prefix page_ids too short");
    }

    std::vector<int32_t> keep_pages(page_ids.begin(), page_ids.begin() + n_pages);
    Tier3Key zero_parent{};
    Tier3Key key = blake3_tier3_key(
        id_, dsa_pool.mode(), project_id, reasoning_effort, system_prompt, tools_json,
        zero_parent, token_ids, aligned);

    std::lock_guard<std::mutex> lk(mu_);
    LmdbEntry existing{};
    if (lookup_entry_locked(key, existing)) {
        // Zero SSD wear on duplicate key: bump lru_seq only.
        existing.lru_seq = next_lru_seq_++;
        MDB_txn* txn = nullptr;
        if (mdb_txn_begin(env_, nullptr, 0, &txn) == MDB_SUCCESS) {
            MDB_val k{32, key.data()};
            MDB_val v{sizeof(LmdbEntry), &existing};
            (void)mdb_put(txn, dbi_entries_, &k, &v, 0);
            uint64_t lru = next_lru_seq_;
            const char* lk_s = "next_lru_seq";
            MDB_val mk{std::strlen(lk_s), const_cast<char*>(lk_s)};
            MDB_val mv{sizeof(uint64_t), &lru};
            (void)mdb_put(txn, dbi_meta_, &mk, &mv, 0);
            (void)mdb_txn_commit(txn);
        }
        return false;
    }

    const std::size_t payload_bytes = calc_payload_bytes(dsa_pool.mode(), n_pages, dsa_pool.is_zl2());
    const std::size_t payload_aligned = align_up_4k(payload_bytes);
    const std::size_t total_aligned = kAlign4K + payload_aligned;
    if (total_aligned > cfg_.slab_bytes) return false;

    double t0 = now_mono_s();
    if (sync_stream) {
        cuda_chk(cudaStreamSynchronize(sync_stream), "tier3 pre-save sync");
    }

    uint64_t slot_off = write_head_;
    if (slot_off + total_aligned > cfg_.slab_bytes) {
        slot_off = 0;
    }
    uint64_t next_wh = slot_off + total_aligned;
    if (next_wh >= cfg_.slab_bytes) next_wh = 0;

    // Atomic FlashStates eviction committed BEFORE issuing any O_DIRECT write!
    evict_overlapping_and_commit(slot_off, total_aligned);

    auto segs = build_gpu_segments(keep_pages, dsa_pool, gdp_pool, gdp_slot);
    SegCursor cursor{segs};
    Xxh3StateGuard xxh;

    // Stream payload into [slot_off + 4096, slot_off + total_aligned) using 16 x 8 MiB stripes (QD<=8).
    std::size_t sent = 0;
    uint64_t seq = 0;
    int inflight = 0;
    std::array<bool, kNumStripes> stripe_busy{};
    auto drain_one = [&]() {
        struct io_uring_cqe* cqe = nullptr;
        int wrc = io_uring_wait_cqe(ring_.get(), &cqe);
        if (wrc < 0) throw std::runtime_error("tier3 save wait_cqe failed");
        uint64_t cseq = io_uring_cqe_get_data64(cqe);
        int res = cqe->res;
        io_uring_cqe_seen(ring_.get(), cqe);
        if (res < 0) throw std::runtime_error("tier3 save write_fixed failed: " + std::string(std::strerror(-res)));
        stripe_busy[cseq % kNumStripes] = false;
        --inflight;
    };

    while (sent < payload_aligned) {
        int s = static_cast<int>(seq % kNumStripes);
        while (stripe_busy[s] || inflight >= kReadQueueDepth) {
            drain_one();
        }
        std::size_t valid_take = (sent < payload_bytes)
            ? std::min<std::size_t>(kStripeBytes, payload_bytes - sent)
            : 0;
        std::size_t write_take = std::min<std::size_t>(kStripeBytes, payload_aligned - sent);
        uint8_t* sp = ring_buf_ + (std::size_t)s * kStripeBytes;
        if (valid_take > 0) {
            cursor.copy_to_host(sp, valid_take, xfer_stream_);
            cuda_chk(cudaEventRecord(stripe_events_[s], xfer_stream_), "tier3 d2h ev");
            cuda_chk(cudaEventSynchronize(stripe_events_[s]), "tier3 d2h sync");
            XXH3_128bits_update(xxh.st, sp, valid_take);
        }
        if (write_take > valid_take) {
            std::memset(sp + valid_take, 0, write_take - valid_take);
        }
        struct io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
        if (!sqe) throw std::runtime_error("tier3 sqe exhausted");
        io_uring_prep_write_fixed(sqe, slab_fd_, sp, static_cast<unsigned>(write_take),
                                  slot_off + kAlign4K + sent, s);
        io_uring_sqe_set_data64(sqe, seq);
        stripe_busy[s] = true;
        int src = io_uring_submit(ring_.get());
        if (src < 0) throw std::runtime_error("tier3 save submit failed");
        sent += write_take;
        ++seq;
        ++inflight;
    }
    while (inflight > 0) drain_one();

    uint8_t digest[16];
    pack_xxh128(XXH3_128bits_digest(xxh.st), digest);

    // Write 4096 B header LAST so header is only valid once all payload extents landed.
    auto* hdr = reinterpret_cast<Tier3BlobHeader*>(ring_buf_);
    std::memset(hdr, 0, sizeof(Tier3BlobHeader));
    std::memcpy(hdr->magic, "ZLT3", 4);
    hdr->version = 1;
    hdr->kv_mode = static_cast<uint32_t>(dsa_pool.mode());
    hdr->n_tokens = static_cast<uint32_t>(aligned);
    hdr->n_pages = static_cast<uint32_t>(n_pages);
    hdr->total_bytes_aligned = static_cast<uint64_t>(total_aligned);
    hdr->payload_bytes = static_cast<uint64_t>(payload_bytes);
    std::memcpy(hdr->key_blake3, key.data(), 32);
    std::memcpy(hdr->payload_xxh3, digest, 16);
    write_aligned_stripe(0, slot_off, kAlign4K);
    if (::fdatasync(slab_fd_) != 0) {
        throw std::runtime_error("tier3 save fdatasync failed");
    }

    LmdbEntry entry{};
    entry.offset = slot_off;
    entry.total_aligned = total_aligned;
    entry.payload_bytes = payload_bytes;
    entry.n_tokens = static_cast<uint32_t>(aligned);
    entry.n_pages = static_cast<uint32_t>(n_pages);
    entry.kv_mode = static_cast<uint8_t>(dsa_pool.mode());
    entry.lru_seq = next_lru_seq_++;
    std::memcpy(entry.payload_xxh3, digest, 16);
    commit_new_entry(key, entry, next_wh);

    last_save_ms_ = (now_mono_s() - t0) * 1000.0;
    saves_.fetch_add(1);
    return true;
}

Tier3RestoreResult Tier3SlabStore::try_restore_longest_prefix(
    SessionState& session,
    const int32_t* token_ids, std::size_t n_tokens,
    std::size_t max_match_tokens,
    PagedDSAPool& dsa_pool,
    GDPSlotPool& gdp_pool,
    const std::string& project_id,
    const std::string& reasoning_effort,
    const std::string& system_prompt,
    const std::string& tools_json,
    cudaStream_t sync_stream
) {
    Tier3RestoreResult res{};
    double th0 = now_mono_s();
    std::lock_guard<std::mutex> lk(mu_);
    if (indexed_lengths_.empty()) {
        res.hash_ms = (now_mono_s() - th0) * 1000.0;
        misses_.fetch_add(1);
        return res;
    }

    const std::size_t cap = std::min(n_tokens, max_match_tokens);
    // Single-pass candidate BLAKE3 check (indexed lengths sorted ascending, check longest hit).
    // Note: since BLAKE3 commits n_tokens inside the length header, hash only lengths <= cap
    // in descending order — wait: indexed_lengths_ typically has 1-16 distinct checkpoint lengths,
    // and we compute BLAKE3 monotonically over token_ids only ONCE? No, finalize takes u64(len)
    // before tokens so we check descending and short-circuit on the FIRST hit!
    Tier3Key zero_parent{};
    bool found = false;
    Tier3Key hit_key{};
    LmdbEntry hit_e{};
    for (int i = static_cast<int>(indexed_lengths_.size()) - 1; i >= 0; --i) {
        std::size_t cand_len = static_cast<std::size_t>(indexed_lengths_[i]);
        if (cand_len == 0 || cand_len > cap || (cand_len % PAGE_TOKENS) != 0) continue;
        Tier3Key ck = blake3_tier3_key(
            id_, dsa_pool.mode(), project_id, reasoning_effort, system_prompt, tools_json,
            zero_parent, token_ids, cand_len);
        LmdbEntry e{};
        if (lookup_entry_locked(ck, e) &&
            e.kv_mode == static_cast<uint8_t>(dsa_pool.mode()) &&
            e.n_tokens == cand_len &&
            e.offset + e.total_aligned <= cfg_.slab_bytes) {
            found = true;
            hit_key = ck;
            hit_e = e;
            break;
        }
    }
    res.hash_ms = (now_mono_s() - th0) * 1000.0;
    if (!found) {
        misses_.fetch_add(1);
        return res;
    }

    double t0 = now_mono_s();
    const int n_pages = static_cast<int>(hit_e.n_pages);
    const std::size_t expect_payload = calc_payload_bytes(dsa_pool.mode(), n_pages, dsa_pool.is_zl2());
    if (hit_e.payload_bytes != expect_payload ||
        hit_e.total_aligned != kAlign4K + align_up_4k(expect_payload)) {
        misses_.fetch_add(1);
        return res;
    }

    int alloc_slot = session.gdp_slot;
    bool owns_slot = false;
    std::vector<int32_t> alloc_pages;
    if (sync_stream) cuda_chk(cudaStreamSynchronize(sync_stream), "tier3 pre-load sync");
    try {
        if (alloc_slot < 0) {
            alloc_slot = gdp_pool.alloc_slot(xfer_stream_);
            owns_slot = true;
        }
        alloc_pages = dsa_pool.alloc_pages(session.project_id, n_pages);
        // Sort ascending so build_page_runs() coalesces freshly allocated LIFO pages into bulk DMAs!
        std::sort(alloc_pages.begin(), alloc_pages.end());
        auto segs = build_gpu_segments(alloc_pages, dsa_pool, gdp_pool, alloc_slot);
        SegCursor cursor{segs};
        Xxh3StateGuard xxh;

        const std::size_t total_aligned = static_cast<std::size_t>(hit_e.total_aligned);
        const std::size_t n_stripes_tot = (total_aligned + kStripeBytes - 1) / kStripeBytes;

        std::array<bool, kNumStripes> in_use{};
        std::array<bool, kNumStripes> has_cuda_ev{};
        std::vector<bool> cqe_ready(n_stripes_tot, false);
        std::vector<int> cqe_res(n_stripes_tot, 0);

        std::size_t next_issue = 0;
        std::size_t next_consume = 0;
        int inflight = 0;
        std::size_t payload_done = 0;

        auto issue_up_to_qd = [&]() {
            while (next_issue < n_stripes_tot && inflight < kReadQueueDepth) {
                int s = static_cast<int>(next_issue % kNumStripes);
                if (in_use[s]) break;
                if (has_cuda_ev[s]) {
                    cuda_chk(cudaEventSynchronize(stripe_events_[s]), "tier3 reuse ev sync");
                    has_cuda_ev[s] = false;
                }
                std::size_t file_rel = next_issue * kStripeBytes;
                std::size_t read_len = std::min<std::size_t>(kStripeBytes, total_aligned - file_rel);
                struct io_uring_sqe* sqe = io_uring_get_sqe(ring_.get());
                if (!sqe) break;
                io_uring_prep_read_fixed(sqe, slab_fd_, ring_buf_ + (std::size_t)s * kStripeBytes,
                                         static_cast<unsigned>(read_len), hit_e.offset + file_rel, s);
                io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(next_issue));
                in_use[s] = true;
                ++next_issue;
                ++inflight;
            }
            if (inflight > 0) {
                int src = io_uring_submit(ring_.get());
                if (src < 0) throw std::runtime_error("tier3 read submit failed");
            }
        };

        auto reap_nonblock_or_wait = [&](bool must_wait) {
            struct io_uring_cqe* cqe = nullptr;
            int rc = must_wait ? io_uring_wait_cqe(ring_.get(), &cqe)
                               : io_uring_peek_cqe(ring_.get(), &cqe);
            if (rc == 0 && cqe != nullptr) {
                uint64_t sq = io_uring_cqe_get_data64(cqe);
                int cres = cqe->res;
                io_uring_cqe_seen(ring_.get(), cqe);
                --inflight;
                if (sq >= n_stripes_tot) {
                    throw std::runtime_error("tier3 unexpected cqe user_data OOB: " + std::to_string(sq));
                }
                cqe_res[sq] = cres;
                cqe_ready[sq] = true;
            } else if (must_wait && rc < 0) {
                throw std::runtime_error("tier3 wait_cqe failed");
            }
        };

        auto drain_inflight_safe = [&]() {
            while (inflight > 0) {
                struct io_uring_cqe* cqe = nullptr;
                if (io_uring_wait_cqe(ring_.get(), &cqe) == 0 && cqe != nullptr) {
                    io_uring_cqe_seen(ring_.get(), cqe);
                    --inflight;
                } else {
                    break;
                }
            }
            (void)cudaStreamSynchronize(xfer_stream_);
        };

        try {
        while (next_consume < n_stripes_tot) {
            issue_up_to_qd();
            while (!cqe_ready[next_consume]) {
                reap_nonblock_or_wait(true);
            }
            // Also drain any additional ready CQEs opportunistically.
            while (inflight > 0) {
                struct io_uring_cqe* cqe = nullptr;
                if (io_uring_peek_cqe(ring_.get(), &cqe) == 0 && cqe != nullptr) {
                    uint64_t sq = io_uring_cqe_get_data64(cqe);
                    int cres = cqe->res;
                    io_uring_cqe_seen(ring_.get(), cqe);
                    --inflight;
                    if (sq >= n_stripes_tot) {
                        throw std::runtime_error("tier3 unexpected cqe user_data OOB: " + std::to_string(sq));
                    }
                    cqe_res[sq] = cres;
                    cqe_ready[sq] = true;
                } else {
                    break;
                }
            }
            int s = static_cast<int>(next_consume % kNumStripes);
            std::size_t file_rel = next_consume * kStripeBytes;
            std::size_t expect_len = std::min<std::size_t>(kStripeBytes, total_aligned - file_rel);
            if (cqe_res[next_consume] < 0 || static_cast<std::size_t>(cqe_res[next_consume]) != expect_len) {
                throw std::runtime_error("tier3 read_fixed short/err: " + std::to_string(cqe_res[next_consume]));
            }
            uint8_t* sp = ring_buf_ + (std::size_t)s * kStripeBytes;
            const uint8_t* pay_ptr = sp;
            std::size_t pay_avail = expect_len;
            if (next_consume == 0) {
                const auto* hdr = reinterpret_cast<const Tier3BlobHeader*>(sp);
                if (std::memcmp(hdr->magic, "ZLT3", 4) != 0 ||
                    hdr->version != 1 ||
                    hdr->kv_mode != static_cast<uint32_t>(dsa_pool.mode()) ||
                    hdr->n_tokens != hit_e.n_tokens ||
                    hdr->n_pages != hit_e.n_pages ||
                    hdr->payload_bytes != hit_e.payload_bytes ||
                    std::memcmp(hdr->key_blake3, hit_key.data(), 32) != 0 ||
                    std::memcmp(hdr->payload_xxh3, hit_e.payload_xxh3, 16) != 0) {
                    throw std::runtime_error("tier3 header validation mismatch");
                }
                pay_ptr = sp + kAlign4K;
                pay_avail = expect_len - kAlign4K;
            }
            std::size_t take = std::min<std::size_t>(pay_avail, expect_payload - payload_done);
            if (take > 0) {
                XXH3_128bits_update(xxh.st, pay_ptr, take);
                cursor.copy_to_device(pay_ptr, take, xfer_stream_);
                cuda_chk(cudaEventRecord(stripe_events_[s], xfer_stream_), "tier3 h2d ev");
                has_cuda_ev[s] = true;
                payload_done += take;
            }
            in_use[s] = false;
            ++next_consume;
        }
        } catch (...) {
            drain_inflight_safe();
            throw;
        }
        cuda_chk(cudaStreamSynchronize(xfer_stream_), "tier3 restore sync");

        uint8_t got_digest[16];
        pack_xxh128(XXH3_128bits_digest(xxh.st), got_digest);
        if (std::memcmp(got_digest, hit_e.payload_xxh3, 16) != 0) {
            throw std::runtime_error("tier3 XXH3 payload checksum mismatch");
        }

        if (owns_slot) {
            session.gdp_slot = alloc_slot;
        }
        if (!session.page_ids.empty()) {
            dsa_pool.release_pages(session.page_ids);
        }
        session.page_ids = std::move(alloc_pages);
        session.page_table_version += 1;
        session.seq_len = static_cast<int>(hit_e.n_tokens);
        session.has_last_target_h = false;

        double ms = (now_mono_s() - t0) * 1000.0;
        last_load_ms_ = ms;
        hits_.fetch_add(1);
        res.hit = true;
        res.n_tokens = static_cast<int>(hit_e.n_tokens);
        res.load_ms = ms;
        res.bytes = total_aligned;
        res.nvme_read_gbps = (double(total_aligned) / 1e9) / std::max(ms / 1e3, 1e-9);
        res.key = hit_key;
        return res;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[Tier3SlabStore] restore aborted cleanly: %s\n", e.what());
        if (xfer_stream_) (void)cudaStreamSynchronize(xfer_stream_);
        if (!alloc_pages.empty()) dsa_pool.release_pages(alloc_pages);
        if (owns_slot && alloc_slot >= 0) gdp_pool.free_slot(alloc_slot);
        misses_.fetch_add(1);
        return res;
    }
}

Tier3Metrics Tier3SlabStore::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    Tier3Metrics m;
    m.hits = hits_.load();
    m.misses = misses_.load();
    m.saves = saves_.load();
    m.evictions = evictions_.load();
    m.entry_count = entry_count_;
    m.last_load_ms = last_load_ms_;
    m.last_save_ms = last_save_ms_;
    m.lmdb_open_ms = lmdb_open_ms_;
    m.is_hugetlb = is_hugetlb_;
    m.slab_bytes = cfg_.slab_bytes;
    m.write_head = write_head_;
    return m;
}

} // namespace zl
