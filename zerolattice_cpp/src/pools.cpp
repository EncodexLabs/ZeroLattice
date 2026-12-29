#include "zl_pools.h"
#include "zl_telemetry.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <xxhash.h>

namespace zl {

namespace {

inline double now_monotonic_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Self-contained FIPS 180-4 SHA-256 (exact byte-for-byte match with Python hashlib.sha256)
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        bitlen_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, std::size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (std::size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = p[i];
            if (buf_len_ == 64) {
                compress(buf_);
                bitlen_ += 512;
                buf_len_ = 0;
            }
        }
    }

    Sha256Digest final() {
        std::size_t i = buf_len_;
        buf_[i++] = 0x80;
        if (i > 56) {
            while (i < 64) buf_[i++] = 0;
            compress(buf_);
            i = 0;
        }
        while (i < 56) buf_[i++] = 0;
        bitlen_ += (uint64_t)buf_len_ * 8ULL;
        for (int j = 7; j >= 0; --j) {
            buf_[56 + (7 - j)] = static_cast<uint8_t>((bitlen_ >> (j * 8)) & 0xFFu);
        }
        compress(buf_);
        Sha256Digest out{};
        for (int k = 0; k < 8; ++k) {
            out[k * 4 + 0] = static_cast<uint8_t>((h_[k] >> 24) & 0xFFu);
            out[k * 4 + 1] = static_cast<uint8_t>((h_[k] >> 16) & 0xFFu);
            out[k * 4 + 2] = static_cast<uint8_t>((h_[k] >> 8) & 0xFFu);
            out[k * 4 + 3] = static_cast<uint8_t>(h_[k] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
                   ((uint32_t)block[i * 4 + 2] << 8) | ((uint32_t)block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8]{};
    uint64_t bitlen_ = 0;
    uint8_t buf_[64]{};
    std::size_t buf_len_ = 0;
};

inline void cuda_check(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

inline cudaStream_t make_nonblocking_stream() {
    cudaStream_t s = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    return s;
}

} // namespace

// ---------------------------------------------------------------------------
// PinnedBytes (HugeTLB 2 MiB mmap + <=1 GiB cudaHostRegister, fallback cudaHostAlloc)
// ---------------------------------------------------------------------------
namespace {
constexpr std::size_t kHugePage2M = 2ULL * 1024 * 1024;
constexpr std::size_t kHostRegChunk1G = 1024ULL * 1024 * 1024;
inline std::size_t align_up_2m(std::size_t n) { return (n + kHugePage2M - 1) & ~(kHugePage2M - 1); }
} // namespace

PinnedBytes::PinnedBytes(std::size_t nbytes) : size_(nbytes) {
    if (nbytes == 0) return;
    if (nbytes >= kHugePage2M) {
        std::size_t msz = align_up_2m(nbytes);
        void* p = ::mmap(nullptr, msz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (p != MAP_FAILED) {
            std::size_t reg_done = 0;
            bool ok = true;
            while (reg_done < msz) {
                std::size_t csz = std::min(kHostRegChunk1G, msz - reg_done);
                if (cudaHostRegister(static_cast<uint8_t*>(p) + reg_done, csz, cudaHostRegisterDefault) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ok = false;
                    break;
                }
                reg_done += csz;
            }
            if (ok) {
                ptr_ = p;
                mapped_size_ = msz;
                is_hugetlb_ = true;
                return;
            }
            for (std::size_t off = 0; off < reg_done; off += kHostRegChunk1G) {
                (void)cudaHostUnregister(static_cast<uint8_t*>(p) + off);
            }
            ::munmap(p, msz);
        }
    }
    cuda_check(cudaHostAlloc(&ptr_, nbytes, cudaHostAllocDefault), "cudaHostAlloc");
    mapped_size_ = 0;
    is_hugetlb_ = false;
}

void PinnedBytes::release() noexcept {
    if (ptr_ == nullptr) return;
    if (is_hugetlb_) {
        for (std::size_t off = 0; off < mapped_size_; off += kHostRegChunk1G) {
            (void)cudaHostUnregister(static_cast<uint8_t*>(ptr_) + off);
        }
        ::munmap(ptr_, mapped_size_);
    } else {
        cudaFreeHost(ptr_);
    }
    ptr_ = nullptr;
    size_ = 0;
    mapped_size_ = 0;
    is_hugetlb_ = false;
}

PinnedBytes::~PinnedBytes() {
    release();
}

PinnedBytes::PinnedBytes(PinnedBytes&& o) noexcept
    : ptr_(o.ptr_), size_(o.size_), mapped_size_(o.mapped_size_), is_hugetlb_(o.is_hugetlb_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
    o.mapped_size_ = 0;
    o.is_hugetlb_ = false;
}

PinnedBytes& PinnedBytes::operator=(PinnedBytes&& o) noexcept {
    if (this != &o) {
        release();
        ptr_ = o.ptr_;
        size_ = o.size_;
        mapped_size_ = o.mapped_size_;
        is_hugetlb_ = o.is_hugetlb_;
        o.ptr_ = nullptr;
        o.size_ = 0;
        o.mapped_size_ = 0;
        o.is_hugetlb_ = false;
    }
    return *this;
}

// ---------------------------------------------------------------------------
// GDPSlotPool
// ---------------------------------------------------------------------------
GDPSlotPool::GDPSlotPool(int max_slots, cudaStream_t init_stream) : max_slots_(max_slots) {
    if (max_slots_ < 1) throw std::invalid_argument("GDPSlotPool max_slots must be >= 1");
    std::size_t conv_bytes = align_up_256((std::size_t)max_slots_ * GDP_CONV_BYTES_SLOT);
    std::size_t ssm_bytes = align_up_256((std::size_t)max_slots_ * GDP_SSM_BYTES_SLOT);
    slab_ = CudaSlab(conv_bytes + ssm_bytes);
    conv_ = static_cast<__nv_bfloat16*>(slab_.alloc_aligned(conv_bytes));
    ssm_ = static_cast<float*>(slab_.alloc_aligned(ssm_bytes));

    cudaStream_t st = init_stream ? init_stream : make_nonblocking_stream();
    cuda_check(cudaMemsetAsync(slab_.data(), 0, slab_.size_bytes(), st), "GDPSlotPool zero");
    cuda_check(cudaStreamSynchronize(st), "GDPSlotPool zero sync");
    if (!init_stream) cudaStreamDestroy(st);

    // Pop 0 FIRST so Engine always reserves slot 0 as _scratch_gdp_slot (Trap #52/#56)
    free_.reserve(max_slots_);
    for (int s = max_slots_ - 1; s >= 0; --s) free_.push_back(s);
}

__nv_bfloat16* GDPSlotPool::conv_slot(int slot) const {
    return conv_ + (std::size_t)slot * NUM_GDP_LAYERS * GDP_CONV_DIM * (GDP_CONV_K - 1);
}

float* GDPSlotPool::ssm_slot(int slot) const {
    return ssm_ + (std::size_t)slot * NUM_GDP_LAYERS * GDP_V_HEADS * GDP_V_DIM * GDP_QK_DIM;
}

int GDPSlotPool::alloc_slot(cudaStream_t stream) {
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (free_.empty()) throw std::runtime_error("No free GDP GPU slots");
        slot = free_.back();
        free_.pop_back();
    }
    cudaStream_t st = stream ? stream : make_nonblocking_stream();
    cuda_check(cudaMemsetAsync(conv_slot(slot), 0, GDP_CONV_BYTES_SLOT, st), "GDP conv zero");
    cuda_check(cudaMemsetAsync(ssm_slot(slot), 0, GDP_SSM_BYTES_SLOT, st), "GDP ssm zero");
    cuda_check(cudaStreamSynchronize(st), "GDP alloc sync");
    if (!stream) cudaStreamDestroy(st);
    return slot;
}

void GDPSlotPool::free_slot(int slot) {
    if (slot < 0 || slot >= max_slots_) {
        throw std::out_of_range("GDPSlotPool::free_slot invalid slot: " + std::to_string(slot));
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (std::find(free_.begin(), free_.end(), slot) == free_.end()) {
        free_.push_back(slot);
    }
}

int GDPSlotPool::free_slots_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int>(free_.size());
}

// ---------------------------------------------------------------------------
// PagedDSAPool
// ---------------------------------------------------------------------------
PagedDSAPool::PagedDSAPool(KVMode mode, int max_pages, int max_slots, cudaStream_t init_stream)
    : mode_(mode), max_pages_(max_pages), max_slots_(max_slots) {
    if (max_pages_ < 1) throw std::invalid_argument("PagedDSAPool max_pages must be >= 1");
    if (max_slots_ < 1) throw std::invalid_argument("PagedDSAPool max_slots must be >= 1");

    auto add = [](std::size_t& off, std::size_t b) { off += align_up_256(b); };
    std::size_t total = 0;

    if (mode_ == KVMode::FP8) {
        const std::size_t kv_l = (std::size_t)max_pages_ * PAGE_TOKENS * DSA_HEAD_DIM;
        const std::size_t kvs_l = (std::size_t)max_pages_ * PAGE_TOKENS * 2 * sizeof(float);
        const std::size_t ik_l = (std::size_t)max_pages_ * PAGE_TOKENS * DSA_IDX_DIM;
        const std::size_t iks_l = (std::size_t)max_pages_ * PAGE_TOKENS * sizeof(float);
        // Contiguous [8, max_pages, ...] per field so dsa_commit_accepted_fp8 indexes exact stride!
        add(total, (std::size_t)NUM_DSA_LAYERS * kv_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * kvs_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * kv_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * kvs_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * ik_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * iks_l);
        slab_ = CudaSlab(total);
        auto* kf8_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * kv_l));
        auto* ks_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * kvs_l));
        auto* vf8_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * kv_l));
        auto* vs_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * kvs_l));
        auto* ikf8_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * ik_l));
        auto* iks_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * iks_l));
        for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
            fp8_kf8_[li] = kf8_all + (std::size_t)li * kv_l;
            fp8_ks_[li] = reinterpret_cast<float*>(ks_all + (std::size_t)li * kvs_l);
            fp8_vf8_[li] = vf8_all + (std::size_t)li * kv_l;
            fp8_vs_[li] = reinterpret_cast<float*>(vs_all + (std::size_t)li * kvs_l);
            fp8_ikf8_[li] = ikf8_all + (std::size_t)li * ik_l;
            fp8_iks_[li] = reinterpret_cast<float*>(iks_all + (std::size_t)li * iks_l);
        }
    } else {
        const std::size_t kc_l = (std::size_t)max_pages_ * PAGE_TOKENS * ZL2_KV_CODES * sizeof(int16_t);
        const std::size_t ksc_l = (std::size_t)max_pages_ * PAGE_TOKENS * 2 * sizeof(__half);
        const std::size_t ikc_l = (std::size_t)max_pages_ * PAGE_TOKENS * ZL2_IDX_CODES * sizeof(int16_t);
        const std::size_t iksc_l = (std::size_t)max_pages_ * PAGE_TOKENS * sizeof(__half);
        const std::size_t box_l = (std::size_t)max_pages_ * DSA_IDX_DIM * sizeof(__half);
        const std::size_t hkv = (std::size_t)max_slots_ * NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * DSA_HEAD_DIM;
        const std::size_t hkvs = (std::size_t)max_slots_ * NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * 2 * sizeof(float);
        const std::size_t hlp = (std::size_t)max_slots_ * HOT_PAGES * sizeof(int32_t);
        // Contiguous [8, max_pages, ...] per field so dsa_commit_accepted_zl2 indexes exact stride!
        add(total, (std::size_t)NUM_DSA_LAYERS * kc_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * ksc_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * kc_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * ksc_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * ikc_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * iksc_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * box_l);
        add(total, (std::size_t)NUM_DSA_LAYERS * box_l);
        add(total, hkv); add(total, hkvs);
        add(total, hkv); add(total, hkvs);
        add(total, hlp);
        slab_ = CudaSlab(total);
        auto* kc_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * kc_l));
        auto* ksc_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * ksc_l));
        auto* vc_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * kc_l));
        auto* vsc_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * ksc_l));
        auto* ikc_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * ikc_l));
        auto* iksc_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * iksc_l));
        auto* bmin_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * box_l));
        auto* bmax_all = static_cast<uint8_t*>(slab_.alloc_aligned((std::size_t)NUM_DSA_LAYERS * box_l));
        for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
            zl2_k_code_[li] = reinterpret_cast<int16_t*>(kc_all + (std::size_t)li * kc_l);
            zl2_k_sc_[li] = reinterpret_cast<__half*>(ksc_all + (std::size_t)li * ksc_l);
            zl2_v_code_[li] = reinterpret_cast<int16_t*>(vc_all + (std::size_t)li * kc_l);
            zl2_v_sc_[li] = reinterpret_cast<__half*>(vsc_all + (std::size_t)li * ksc_l);
            zl2_ik_code_[li] = reinterpret_cast<int16_t*>(ikc_all + (std::size_t)li * ikc_l);
            zl2_ik_sc_[li] = reinterpret_cast<__half*>(iksc_all + (std::size_t)li * iksc_l);
            zl2_bmin_[li] = reinterpret_cast<__half*>(bmin_all + (std::size_t)li * box_l);
            zl2_bmax_[li] = reinterpret_cast<__half*>(bmax_all + (std::size_t)li * box_l);
        }
        hot_kf8_ = static_cast<uint8_t*>(slab_.alloc_aligned(hkv));
        hot_ks_ = static_cast<float*>(slab_.alloc_aligned(hkvs));
        hot_vf8_ = static_cast<uint8_t*>(slab_.alloc_aligned(hkv));
        hot_vs_ = static_cast<float*>(slab_.alloc_aligned(hkvs));
        hot_lp_ = static_cast<int32_t*>(slab_.alloc_aligned(hlp));
    }

    cudaStream_t st = init_stream ? init_stream : make_nonblocking_stream();
    cuda_check(cudaMemsetAsync(slab_.data(), 0, slab_.size_bytes(), st), "PagedDSAPool zero");
    if (mode_ == KVMode::ZL2) {
        k::fill_i32(hot_lp_, -1, max_slots_ * HOT_PAGES, st);
    }
    cuda_check(cudaStreamSynchronize(st), "PagedDSAPool init sync");
    if (!init_stream) cudaStreamDestroy(st);

    free_.reserve(max_pages_);
    for (int p = max_pages_ - 1; p >= 0; --p) free_.push_back(p);
    refcounts_.assign(max_pages_, 0);
    owner_project_.resize(max_pages_);
}

std::size_t PagedDSAPool::archived_nbytes() const {
    return (std::size_t)max_pages_ * (mode_ == KVMode::ZL2 ? ZL2_PAGE_BYTES_8L : FP8_PAGE_BYTES_8L);
}

std::size_t PagedDSAPool::hot_nbytes() const {
    return (mode_ == KVMode::ZL2) ? ((std::size_t)max_slots_ * (HOT_SLOT_BYTES_8L + HOT_PAGES * sizeof(int32_t))) : 0;
}

k::PrefillDSAViews PagedDSAPool::prefill_views() const {
    k::PrefillDSAViews v{};
    v.max_pages = max_pages_;
    v.is_zl2 = (mode_ == KVMode::ZL2);
    if (mode_ == KVMode::FP8) {
        v.fp8_kf8 = fp8_kf8_.data();
        v.fp8_ks = fp8_ks_.data();
        v.fp8_vf8 = fp8_vf8_.data();
        v.fp8_vs = fp8_vs_.data();
        v.fp8_ikf8 = fp8_ikf8_.data();
        v.fp8_iks = fp8_iks_.data();
    } else {
        v.zl2_k_code = zl2_k_code_.data();
        v.zl2_k_sc = zl2_k_sc_.data();
        v.zl2_v_code = zl2_v_code_.data();
        v.zl2_v_sc = zl2_v_sc_.data();
        v.zl2_ik_code = zl2_ik_code_.data();
        v.zl2_ik_sc = zl2_ik_sc_.data();
        v.zl2_bmin = zl2_bmin_.data();
        v.zl2_bmax = zl2_bmax_.data();
        v.hot_kf8 = hot_kf8_;
        v.hot_ks = hot_ks_;
        v.hot_vf8 = hot_vf8_;
        v.hot_vs = hot_vs_;
        v.hot_lp = hot_lp_;
    }
    return v;
}

int PagedDSAPool::free_pages_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int>(free_.size());
}

int PagedDSAPool::partition_used(const std::string& project_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = partition_used_.find(project_id);
    return (it == partition_used_.end()) ? 0 : it->second;
}

bool PagedDSAPool::is_partition_protected(const std::string& project_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = partition_reserved_.find(project_id);
    return it != partition_reserved_.end() && it->second > 0;
}

void PagedDSAPool::register_partition(const std::string& project_id, int reserved_pages) {
    std::lock_guard<std::mutex> lk(mu_);
    int other_res = 0;
    for (const auto& kv : partition_reserved_) {
        if (kv.first != project_id) other_res += kv.second;
    }
    if (other_res + reserved_pages > max_pages_) {
        throw std::invalid_argument(
            "Cannot reserve " + std::to_string(reserved_pages) + " pages for " + project_id +
            ": " + std::to_string(other_res) + " already reserved of " + std::to_string(max_pages_));
    }
    partition_reserved_[project_id] = reserved_pages;
    partition_used_.try_emplace(project_id, 0);
    partition_last_active_s_[project_id] = now_monotonic_s();
}

void PagedDSAPool::set_reservation_decay_s(double decay_s) {
    std::lock_guard<std::mutex> lk(mu_);
    reservation_decay_s_ = decay_s;
}

double PagedDSAPool::reservation_decay_s() const {
    std::lock_guard<std::mutex> lk(mu_);
    return reservation_decay_s_;
}

void PagedDSAPool::touch_project(const std::string& project_id) {
    std::lock_guard<std::mutex> lk(mu_);
    partition_last_active_s_[project_id] = now_monotonic_s();
}

bool PagedDSAPool::can_alloc_unlocked(const std::string& project_id, int count) const {
    if (static_cast<int>(free_.size()) < count) return false;
    const double now = now_monotonic_s();
    int protected_others = 0;
    for (const auto& kv : partition_reserved_) {
        if (kv.first == project_id || kv.second <= 0) continue;
        auto uit = partition_used_.find(kv.first);
        int used = (uit == partition_used_.end()) ? 0 : uit->second;
        if (kv.second <= used) continue;
        if (reservation_decay_s_ > 0.0 && used == 0) {
            auto ait = partition_last_active_s_.find(kv.first);
            double last_act = (ait == partition_last_active_s_.end()) ? 0.0 : ait->second;
            if ((now - last_act) >= reservation_decay_s_) continue;
        }
        protected_others += (kv.second - used);
    }
    return (static_cast<int>(free_.size()) - protected_others) >= count;
}

bool PagedDSAPool::can_alloc(const std::string& project_id, int count) const {
    std::lock_guard<std::mutex> lk(mu_);
    return can_alloc_unlocked(project_id, count);
}

std::vector<int32_t> PagedDSAPool::alloc_pages(const std::string& project_id, int count) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!can_alloc_unlocked(project_id, count)) {
        throw std::runtime_error(
            "PagedDSAPool OOM for project=" + project_id + " need=" + std::to_string(count) +
            " free=" + std::to_string(free_.size()));
    }
    std::vector<int32_t> out;
    out.reserve(count);
    for (int i = 0; i < count; ++i) {
        int32_t p = free_.back();
        free_.pop_back();
        refcounts_[p] = 1;
        owner_project_[p] = project_id;
        out.push_back(p);
    }
    partition_used_[project_id] += count;
    partition_last_active_s_[project_id] = now_monotonic_s();
    return out;
}

void PagedDSAPool::ensure_session_pages(SessionState& session, int total_tokens) {
    int need = SessionState::n_pages_needed(total_tokens);
    int have = static_cast<int>(session.page_ids.size());
    if (need > have) {
        auto extra = alloc_pages(session.project_id, need - have);
        session.page_ids.insert(session.page_ids.end(), extra.begin(), extra.end());
        session.page_table_version += 1;
    }
}

void PagedDSAPool::retain_pages(const std::vector<int32_t>& page_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    const double now = now_monotonic_s();
    for (int32_t p : page_ids) {
        if (p < 0 || p >= max_pages_ || refcounts_[p] < 1) {
            throw std::logic_error("Retaining unallocated page " + std::to_string(p));
        }
        refcounts_[p] += 1;
        if (!owner_project_[p].empty()) partition_last_active_s_[owner_project_[p]] = now;
    }
}

void PagedDSAPool::release_pages(const std::vector<int32_t>& page_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    for (int32_t p : page_ids) {
        if (p < 0 || p >= max_pages_ || refcounts_[p] <= 0) continue;
        refcounts_[p] -= 1;
        if (refcounts_[p] == 0) {
            const std::string& owner = owner_project_[p];
            if (!owner.empty()) {
                auto it = partition_used_.find(owner);
                if (it != partition_used_.end() && it->second > 0) it->second -= 1;
            }
            owner_project_[p].clear();
            free_.push_back(p);
        }
    }
}

int32_t PagedDSAPool::copy_on_write_tail(SessionState& session, cudaStream_t stream) {
    if (session.page_ids.empty()) return -1;
    int32_t last_p = session.page_ids.back();
    int32_t new_p = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (refcounts_[last_p] <= 1) return last_p;
        if (!can_alloc_unlocked(session.project_id, 1)) {
            throw std::runtime_error("CoW clone OOM for project=" + session.project_id);
        }
        new_p = free_.back();
        free_.pop_back();
        refcounts_[new_p] = 1;
        owner_project_[new_p] = session.project_id;
        partition_used_[session.project_id] += 1;
        partition_last_active_s_[session.project_id] = now_monotonic_s();
        refcounts_[last_p] -= 1;
    }
    if (mode_ == KVMode::FP8) {
        constexpr std::size_t kv_p = (std::size_t)PAGE_TOKENS * DSA_HEAD_DIM;
        constexpr std::size_t kvs_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(float);
        constexpr std::size_t ik_p = (std::size_t)PAGE_TOKENS * DSA_IDX_DIM;
        constexpr std::size_t iks_p = (std::size_t)PAGE_TOKENS * sizeof(float);
        for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
            cuda_check(cudaMemcpyAsync(fp8_kf8_[li] + (std::size_t)new_p * kv_p, fp8_kf8_[li] + (std::size_t)last_p * kv_p, kv_p, cudaMemcpyDeviceToDevice, stream), "CoW kf8");
            cuda_check(cudaMemcpyAsync(fp8_ks_[li] + (std::size_t)new_p * (PAGE_TOKENS * 2), fp8_ks_[li] + (std::size_t)last_p * (PAGE_TOKENS * 2), kvs_p, cudaMemcpyDeviceToDevice, stream), "CoW ks");
            cuda_check(cudaMemcpyAsync(fp8_vf8_[li] + (std::size_t)new_p * kv_p, fp8_vf8_[li] + (std::size_t)last_p * kv_p, kv_p, cudaMemcpyDeviceToDevice, stream), "CoW vf8");
            cuda_check(cudaMemcpyAsync(fp8_vs_[li] + (std::size_t)new_p * (PAGE_TOKENS * 2), fp8_vs_[li] + (std::size_t)last_p * (PAGE_TOKENS * 2), kvs_p, cudaMemcpyDeviceToDevice, stream), "CoW vs");
            cuda_check(cudaMemcpyAsync(fp8_ikf8_[li] + (std::size_t)new_p * ik_p, fp8_ikf8_[li] + (std::size_t)last_p * ik_p, ik_p, cudaMemcpyDeviceToDevice, stream), "CoW ikf8");
            cuda_check(cudaMemcpyAsync(fp8_iks_[li] + (std::size_t)new_p * PAGE_TOKENS, fp8_iks_[li] + (std::size_t)last_p * PAGE_TOKENS, iks_p, cudaMemcpyDeviceToDevice, stream), "CoW iks");
        }
    } else {
        constexpr std::size_t kc_p = (std::size_t)PAGE_TOKENS * ZL2_KV_CODES * sizeof(int16_t);
        constexpr std::size_t ksc_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(__half);
        constexpr std::size_t ikc_p = (std::size_t)PAGE_TOKENS * ZL2_IDX_CODES * sizeof(int16_t);
        constexpr std::size_t iksc_p = (std::size_t)PAGE_TOKENS * sizeof(__half);
        constexpr std::size_t box_p = (std::size_t)DSA_IDX_DIM * sizeof(__half);
        for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
            cuda_check(cudaMemcpyAsync(zl2_k_code_[li] + (std::size_t)new_p * PAGE_TOKENS * ZL2_KV_CODES, zl2_k_code_[li] + (std::size_t)last_p * PAGE_TOKENS * ZL2_KV_CODES, kc_p, cudaMemcpyDeviceToDevice, stream), "CoW kc");
            cuda_check(cudaMemcpyAsync(zl2_k_sc_[li] + (std::size_t)new_p * PAGE_TOKENS * 2, zl2_k_sc_[li] + (std::size_t)last_p * PAGE_TOKENS * 2, ksc_p, cudaMemcpyDeviceToDevice, stream), "CoW ksc");
            cuda_check(cudaMemcpyAsync(zl2_v_code_[li] + (std::size_t)new_p * PAGE_TOKENS * ZL2_KV_CODES, zl2_v_code_[li] + (std::size_t)last_p * PAGE_TOKENS * ZL2_KV_CODES, kc_p, cudaMemcpyDeviceToDevice, stream), "CoW vc");
            cuda_check(cudaMemcpyAsync(zl2_v_sc_[li] + (std::size_t)new_p * PAGE_TOKENS * 2, zl2_v_sc_[li] + (std::size_t)last_p * PAGE_TOKENS * 2, ksc_p, cudaMemcpyDeviceToDevice, stream), "CoW vsc");
            cuda_check(cudaMemcpyAsync(zl2_ik_code_[li] + (std::size_t)new_p * PAGE_TOKENS * ZL2_IDX_CODES, zl2_ik_code_[li] + (std::size_t)last_p * PAGE_TOKENS * ZL2_IDX_CODES, ikc_p, cudaMemcpyDeviceToDevice, stream), "CoW ikc");
            cuda_check(cudaMemcpyAsync(zl2_ik_sc_[li] + (std::size_t)new_p * PAGE_TOKENS, zl2_ik_sc_[li] + (std::size_t)last_p * PAGE_TOKENS, iksc_p, cudaMemcpyDeviceToDevice, stream), "CoW iksc");
            cuda_check(cudaMemcpyAsync(zl2_bmin_[li] + (std::size_t)new_p * DSA_IDX_DIM, zl2_bmin_[li] + (std::size_t)last_p * DSA_IDX_DIM, box_p, cudaMemcpyDeviceToDevice, stream), "CoW bmin");
            cuda_check(cudaMemcpyAsync(zl2_bmax_[li] + (std::size_t)new_p * DSA_IDX_DIM, zl2_bmax_[li] + (std::size_t)last_p * DSA_IDX_DIM, box_p, cudaMemcpyDeviceToDevice, stream), "CoW bmax");
        }
    }
    cuda_check(cudaStreamSynchronize(stream), "CoW sync");
    session.page_ids.back() = new_p;
    session.page_table_version += 1;
    return new_p;
}

void PagedDSAPool::reset_hot_slot(int slot, cudaStream_t stream) {
    if (mode_ != KVMode::ZL2) return;
    k::fill_i32(hot_lp_ + (std::size_t)slot * HOT_PAGES, -1, HOT_PAGES, stream);
    cuda_check(cudaStreamSynchronize(stream), "reset_hot_slot sync");
}

HostHotFP8Snapshot PagedDSAPool::snapshot_hot_slot_to_host(int slot, cudaStream_t stream) const {
    if (mode_ != KVMode::ZL2) throw std::logic_error("snapshot_hot_slot_to_host requires ZL2");
    constexpr std::size_t hkv_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * DSA_HEAD_DIM;
    constexpr std::size_t hkvs_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * 2 * sizeof(float);
    constexpr std::size_t hlp_s = (std::size_t)HOT_PAGES * sizeof(int32_t);
    HostHotFP8Snapshot snap;
    snap.kf8 = PinnedBytes(hkv_s);
    snap.ks = PinnedBytes(hkvs_s);
    snap.vf8 = PinnedBytes(hkv_s);
    snap.vs = PinnedBytes(hkvs_s);
    snap.lp = PinnedBytes(hlp_s);
    cuda_check(cudaMemcpyAsync(snap.kf8.data(), hot_kf8_ + (std::size_t)slot * hkv_s, hkv_s, cudaMemcpyDeviceToHost, stream), "hot d2h kf8");
    cuda_check(cudaMemcpyAsync(snap.ks.data(), hot_ks_ + (std::size_t)slot * (hkvs_s / 4), hkvs_s, cudaMemcpyDeviceToHost, stream), "hot d2h ks");
    cuda_check(cudaMemcpyAsync(snap.vf8.data(), hot_vf8_ + (std::size_t)slot * hkv_s, hkv_s, cudaMemcpyDeviceToHost, stream), "hot d2h vf8");
    cuda_check(cudaMemcpyAsync(snap.vs.data(), hot_vs_ + (std::size_t)slot * (hkvs_s / 4), hkvs_s, cudaMemcpyDeviceToHost, stream), "hot d2h vs");
    cuda_check(cudaMemcpyAsync(snap.lp.data(), hot_lp_ + (std::size_t)slot * HOT_PAGES, hlp_s, cudaMemcpyDeviceToHost, stream), "hot d2h lp");
    cuda_check(cudaStreamSynchronize(stream), "hot d2h sync");
    return snap;
}

void PagedDSAPool::restore_hot_slot_to_gpu(const HostHotFP8Snapshot& snap, int slot, cudaStream_t stream) {
    if (mode_ != KVMode::ZL2) return;
    constexpr std::size_t hkv_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * DSA_HEAD_DIM;
    constexpr std::size_t hkvs_s = (std::size_t)NUM_DSA_LAYERS * HOT_PAGES * PAGE_TOKENS * 2 * sizeof(float);
    constexpr std::size_t hlp_s = (std::size_t)HOT_PAGES * sizeof(int32_t);
    cuda_check(cudaMemcpyAsync(hot_kf8_ + (std::size_t)slot * hkv_s, snap.kf8.data(), hkv_s, cudaMemcpyHostToDevice, stream), "hot h2d kf8");
    cuda_check(cudaMemcpyAsync(hot_ks_ + (std::size_t)slot * (hkvs_s / 4), snap.ks.data(), hkvs_s, cudaMemcpyHostToDevice, stream), "hot h2d ks");
    cuda_check(cudaMemcpyAsync(hot_vf8_ + (std::size_t)slot * hkv_s, snap.vf8.data(), hkv_s, cudaMemcpyHostToDevice, stream), "hot h2d vf8");
    cuda_check(cudaMemcpyAsync(hot_vs_ + (std::size_t)slot * (hkvs_s / 4), snap.vs.data(), hkvs_s, cudaMemcpyHostToDevice, stream), "hot h2d vs");
    cuda_check(cudaMemcpyAsync(hot_lp_ + (std::size_t)slot * HOT_PAGES, snap.lp.data(), hlp_s, cudaMemcpyHostToDevice, stream), "hot h2d lp");
    cuda_check(cudaStreamSynchronize(stream), "hot h2d sync");
}

// ---------------------------------------------------------------------------
// SerializedDDR4Swapper (max_concurrent_host_swaps == 1)
// ---------------------------------------------------------------------------
SerializedDDR4Swapper::SerializedDDR4Swapper(double min_host_avail_gib)
    : min_host_avail_gib_(min_host_avail_gib), xfer_stream_(make_nonblocking_stream()) {}

SerializedDDR4Swapper::~SerializedDDR4Swapper() {
    if (xfer_stream_) cudaStreamDestroy(xfer_stream_);
}

void SerializedDDR4Swapper::track_enter() {
    int cur = active_swaps_.fetch_add(1) + 1;
    int prev = max_concurrent_seen_.load();
    while (cur > prev && !max_concurrent_seen_.compare_exchange_weak(prev, cur)) {}
}

void SerializedDDR4Swapper::track_exit() {
    active_swaps_.fetch_sub(1);
}

void SerializedDDR4Swapper::guard_host_ram(std::size_t need_bytes) const {
    auto hm = read_linux_host_memory();
    double need_gib = static_cast<double>(need_bytes) / (1024.0 * 1024.0 * 1024.0);
    if (hm.phys_avail_gib - need_gib < min_host_avail_gib_) {
        throw std::runtime_error(
            "DDR4 swap guard: avail=" + std::to_string(hm.phys_avail_gib) +
            " GiB - need=" + std::to_string(need_gib) +
            " GiB < min=" + std::to_string(min_host_avail_gib_));
    }
}

HostGDPSnapshot SerializedDDR4Swapper::snapshot_gdp_to_host(const GDPSlotPool& gdp_pool, int slot, int token_pos) {
    std::lock_guard<std::mutex> lk(swap_mu_);
    track_enter();
    try {
        guard_host_ram(GDP_CONV_BYTES_SLOT + GDP_SSM_BYTES_SLOT);
        HostGDPSnapshot snap;
        snap.conv_cpu = PinnedBytes(GDP_CONV_BYTES_SLOT);
        snap.ssm_cpu = PinnedBytes(GDP_SSM_BYTES_SLOT);
        snap.token_pos = token_pos;
        double t0 = now_monotonic_s();
        cuda_check(cudaMemcpyAsync(snap.conv_cpu.data(), gdp_pool.conv_slot(slot), GDP_CONV_BYTES_SLOT, cudaMemcpyDeviceToHost, xfer_stream_), "snap gdp conv");
        cuda_check(cudaMemcpyAsync(snap.ssm_cpu.data(), gdp_pool.ssm_slot(slot), GDP_SSM_BYTES_SLOT, cudaMemcpyDeviceToHost, xfer_stream_), "snap gdp ssm");
        cuda_check(cudaStreamSynchronize(xfer_stream_), "snap gdp sync");
        total_swap_out_ms_ += (now_monotonic_s() - t0) * 1000.0;
        total_bytes_out_ += snap.nbytes();
        track_exit();
        return snap;
    } catch (...) {
        track_exit();
        throw;
    }
}

double SerializedDDR4Swapper::restore_gdp_to_gpu(const HostGDPSnapshot& snap, GDPSlotPool& gdp_pool, int slot) {
    std::lock_guard<std::mutex> lk(swap_mu_);
    track_enter();
    try {
        double t0 = now_monotonic_s();
        cuda_check(cudaMemcpyAsync(gdp_pool.conv_slot(slot), snap.conv_cpu.data(), GDP_CONV_BYTES_SLOT, cudaMemcpyHostToDevice, xfer_stream_), "rest gdp conv");
        cuda_check(cudaMemcpyAsync(gdp_pool.ssm_slot(slot), snap.ssm_cpu.data(), GDP_SSM_BYTES_SLOT, cudaMemcpyHostToDevice, xfer_stream_), "rest gdp ssm");
        cuda_check(cudaStreamSynchronize(xfer_stream_), "rest gdp sync");
        double ms = (now_monotonic_s() - t0) * 1000.0;
        total_swap_in_ms_ += ms;
        total_bytes_in_ += snap.nbytes();
        track_exit();
        return ms;
    } catch (...) {
        track_exit();
        throw;
    }
}

SerializedDDR4Swapper::SwapMetrics SerializedDDR4Swapper::swap_out_session(
    SessionState& session, PagedDSAPool& dsa_pool, GDPSlotPool& gdp_pool
) {
    if (session.is_swapped) throw std::logic_error("Session already swapped: " + session.session_id);
    const int n_p = static_cast<int>(session.page_ids.size());
    const bool is_zl2 = dsa_pool.is_zl2();
    std::size_t need_b = GDP_CONV_BYTES_SLOT + GDP_SSM_BYTES_SLOT +
                         (std::size_t)n_p * (is_zl2 ? ZL2_PAGE_BYTES_8L : FP8_PAGE_BYTES_8L) +
                         ((is_zl2 && session.gdp_slot >= 0) ? (HOT_SLOT_BYTES_8L + HOT_PAGES * 4) : 0);

    std::lock_guard<std::mutex> lk(swap_mu_);
    track_enter();
    try {
        guard_host_ram(need_b);
        double t0 = now_monotonic_s();
        auto bundle = std::make_unique<HostDSAPageBundle>();
        bundle->mode = dsa_pool.mode();
        bundle->n_pages = n_p;

        if (session.gdp_slot >= 0) {
            int slot = session.gdp_slot;
            auto gsnap = std::make_unique<HostGDPSnapshot>();
            gsnap->conv_cpu = PinnedBytes(GDP_CONV_BYTES_SLOT);
            gsnap->ssm_cpu = PinnedBytes(GDP_SSM_BYTES_SLOT);
            gsnap->token_pos = session.seq_len;
            cuda_check(cudaMemcpyAsync(gsnap->conv_cpu.data(), gdp_pool.conv_slot(slot), GDP_CONV_BYTES_SLOT, cudaMemcpyDeviceToHost, xfer_stream_), "swap_out conv");
            cuda_check(cudaMemcpyAsync(gsnap->ssm_cpu.data(), gdp_pool.ssm_slot(slot), GDP_SSM_BYTES_SLOT, cudaMemcpyDeviceToHost, xfer_stream_), "swap_out ssm");
            if (is_zl2) {
                bundle->hot_snap = dsa_pool.snapshot_hot_slot_to_host(slot, xfer_stream_);
                dsa_pool.reset_hot_slot(slot, xfer_stream_);
            }
            cuda_check(cudaStreamSynchronize(xfer_stream_), "swap_out gdp sync");
            session.swapped_gdp = std::move(gsnap);
            gdp_pool.free_slot(slot);
            session.gdp_slot = -1;
        }

        if (n_p > 0) {
            if (!is_zl2) {
                constexpr std::size_t kv_p = (std::size_t)PAGE_TOKENS * DSA_HEAD_DIM;
                constexpr std::size_t kvs_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(float);
                constexpr std::size_t ik_p = (std::size_t)PAGE_TOKENS * DSA_IDX_DIM;
                constexpr std::size_t iks_p = (std::size_t)PAGE_TOKENS * sizeof(float);
                bundle->kf8 = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * kv_p);
                bundle->ks = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * kvs_p);
                bundle->vf8 = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * kv_p);
                bundle->vs = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * kvs_p);
                bundle->idx_kf8 = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * ik_p);
                bundle->idx_ks = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * iks_p);
                for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
                    for (int i = 0; i < n_p; ++i) {
                        std::size_t pp = (std::size_t)session.page_ids[i];
                        std::size_t dst_i = (std::size_t)li * n_p + i;
                        cuda_check(cudaMemcpyAsync(bundle->kf8.as<uint8_t>() + dst_i * kv_p, dsa_pool.kf8(li) + pp * kv_p, kv_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h kf8");
                        cuda_check(cudaMemcpyAsync(bundle->ks.as<uint8_t>() + dst_i * kvs_p, dsa_pool.ks(li) + pp * (PAGE_TOKENS * 2), kvs_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h ks");
                        cuda_check(cudaMemcpyAsync(bundle->vf8.as<uint8_t>() + dst_i * kv_p, dsa_pool.vf8(li) + pp * kv_p, kv_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h vf8");
                        cuda_check(cudaMemcpyAsync(bundle->vs.as<uint8_t>() + dst_i * kvs_p, dsa_pool.vs(li) + pp * (PAGE_TOKENS * 2), kvs_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h vs");
                        cuda_check(cudaMemcpyAsync(bundle->idx_kf8.as<uint8_t>() + dst_i * ik_p, dsa_pool.idx_kf8(li) + pp * ik_p, ik_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h ikf8");
                        cuda_check(cudaMemcpyAsync(bundle->idx_ks.as<uint8_t>() + dst_i * iks_p, dsa_pool.idx_ks(li) + pp * PAGE_TOKENS, iks_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h iks");
                    }
                }
            } else {
                constexpr std::size_t kc_p = (std::size_t)PAGE_TOKENS * ZL2_KV_CODES * sizeof(int16_t);
                constexpr std::size_t ksc_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(__half);
                constexpr std::size_t ikc_p = (std::size_t)PAGE_TOKENS * ZL2_IDX_CODES * sizeof(int16_t);
                constexpr std::size_t iksc_p = (std::size_t)PAGE_TOKENS * sizeof(__half);
                constexpr std::size_t box_p = (std::size_t)DSA_IDX_DIM * sizeof(__half);
                bundle->k_code = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * kc_p);
                bundle->k_sc = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * ksc_p);
                bundle->v_code = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * kc_p);
                bundle->v_sc = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * ksc_p);
                bundle->ik_code = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * ikc_p);
                bundle->ik_sc = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * iksc_p);
                bundle->box_kmin = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * box_p);
                bundle->box_kmax = PinnedBytes((std::size_t)NUM_DSA_LAYERS * n_p * box_p);
                for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
                    for (int i = 0; i < n_p; ++i) {
                        std::size_t pp = (std::size_t)session.page_ids[i];
                        std::size_t dst_i = (std::size_t)li * n_p + i;
                        cuda_check(cudaMemcpyAsync(bundle->k_code.as<uint8_t>() + dst_i * kc_p, dsa_pool.k_code(li) + pp * PAGE_TOKENS * ZL2_KV_CODES, kc_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h kc");
                        cuda_check(cudaMemcpyAsync(bundle->k_sc.as<uint8_t>() + dst_i * ksc_p, dsa_pool.k_sc(li) + pp * PAGE_TOKENS * 2, ksc_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h ksc");
                        cuda_check(cudaMemcpyAsync(bundle->v_code.as<uint8_t>() + dst_i * kc_p, dsa_pool.v_code(li) + pp * PAGE_TOKENS * ZL2_KV_CODES, kc_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h vc");
                        cuda_check(cudaMemcpyAsync(bundle->v_sc.as<uint8_t>() + dst_i * ksc_p, dsa_pool.v_sc(li) + pp * PAGE_TOKENS * 2, ksc_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h vsc");
                        cuda_check(cudaMemcpyAsync(bundle->ik_code.as<uint8_t>() + dst_i * ikc_p, dsa_pool.ik_code(li) + pp * PAGE_TOKENS * ZL2_IDX_CODES, ikc_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h ikc");
                        cuda_check(cudaMemcpyAsync(bundle->ik_sc.as<uint8_t>() + dst_i * iksc_p, dsa_pool.ik_sc(li) + pp * PAGE_TOKENS, iksc_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h iksc");
                        cuda_check(cudaMemcpyAsync(bundle->box_kmin.as<uint8_t>() + dst_i * box_p, dsa_pool.box_kmin(li) + pp * DSA_IDX_DIM, box_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h bmin");
                        cuda_check(cudaMemcpyAsync(bundle->box_kmax.as<uint8_t>() + dst_i * box_p, dsa_pool.box_kmax(li) + pp * DSA_IDX_DIM, box_p, cudaMemcpyDeviceToHost, xfer_stream_), "d2h bmax");
                    }
                }
            }
            cuda_check(cudaStreamSynchronize(xfer_stream_), "swap_out dsa sync");
            dsa_pool.release_pages(session.page_ids);
            session.page_ids.clear();
            session.page_table_version += 1;
        }
        session.swapped_dsa = std::move(bundle);
        session.has_last_target_h = false;
        session.is_swapped = true;
        double ms = (now_monotonic_s() - t0) * 1000.0;
        total_swap_out_ms_ += ms;
        total_bytes_out_ += need_b;
        track_exit();
        return {ms, need_b, (double(need_b) / 1e9) / std::max(ms / 1e3, 1e-9)};
    } catch (...) {
        track_exit();
        throw;
    }
}

SerializedDDR4Swapper::SwapMetrics SerializedDDR4Swapper::swap_in_session(
    SessionState& session, PagedDSAPool& dsa_pool, GDPSlotPool& gdp_pool
) {
    if (!session.is_swapped) throw std::logic_error("Session not swapped: " + session.session_id);
    const bool is_zl2 = dsa_pool.is_zl2();
    const auto* bundle = session.swapped_dsa.get();
    const auto* gsnap = session.swapped_gdp.get();
    std::size_t need_b = (bundle ? bundle->nbytes() : 0) + (gsnap ? gsnap->nbytes() : 0);

    std::lock_guard<std::mutex> lk(swap_mu_);
    track_enter();
    std::vector<int32_t> alloc_pages;
    int alloc_slot = -1;
    try {
        double t0 = now_monotonic_s();
        if (gsnap) {
            alloc_slot = gdp_pool.alloc_slot(xfer_stream_);
        }
        if (bundle && bundle->n_pages > 0) {
            const int n_p = bundle->n_pages;
            alloc_pages = dsa_pool.alloc_pages(session.project_id, n_p);
            if (!is_zl2) {
                constexpr std::size_t kv_p = (std::size_t)PAGE_TOKENS * DSA_HEAD_DIM;
                constexpr std::size_t kvs_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(float);
                constexpr std::size_t ik_p = (std::size_t)PAGE_TOKENS * DSA_IDX_DIM;
                constexpr std::size_t iks_p = (std::size_t)PAGE_TOKENS * sizeof(float);
                for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
                    for (int i = 0; i < n_p; ++i) {
                        std::size_t pp = (std::size_t)alloc_pages[i];
                        std::size_t src_i = (std::size_t)li * n_p + i;
                        cuda_check(cudaMemcpyAsync(dsa_pool.kf8(li) + pp * kv_p, bundle->kf8.as<uint8_t>() + src_i * kv_p, kv_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d kf8");
                        cuda_check(cudaMemcpyAsync(dsa_pool.ks(li) + pp * (PAGE_TOKENS * 2), bundle->ks.as<uint8_t>() + src_i * kvs_p, kvs_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d ks");
                        cuda_check(cudaMemcpyAsync(dsa_pool.vf8(li) + pp * kv_p, bundle->vf8.as<uint8_t>() + src_i * kv_p, kv_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d vf8");
                        cuda_check(cudaMemcpyAsync(dsa_pool.vs(li) + pp * (PAGE_TOKENS * 2), bundle->vs.as<uint8_t>() + src_i * kvs_p, kvs_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d vs");
                        cuda_check(cudaMemcpyAsync(dsa_pool.idx_kf8(li) + pp * ik_p, bundle->idx_kf8.as<uint8_t>() + src_i * ik_p, ik_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d ikf8");
                        cuda_check(cudaMemcpyAsync(dsa_pool.idx_ks(li) + pp * PAGE_TOKENS, bundle->idx_ks.as<uint8_t>() + src_i * iks_p, iks_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d iks");
                    }
                }
            } else {
                constexpr std::size_t kc_p = (std::size_t)PAGE_TOKENS * ZL2_KV_CODES * sizeof(int16_t);
                constexpr std::size_t ksc_p = (std::size_t)PAGE_TOKENS * 2 * sizeof(__half);
                constexpr std::size_t ikc_p = (std::size_t)PAGE_TOKENS * ZL2_IDX_CODES * sizeof(int16_t);
                constexpr std::size_t iksc_p = (std::size_t)PAGE_TOKENS * sizeof(__half);
                constexpr std::size_t box_p = (std::size_t)DSA_IDX_DIM * sizeof(__half);
                for (int li = 0; li < NUM_DSA_LAYERS; ++li) {
                    for (int i = 0; i < n_p; ++i) {
                        std::size_t pp = (std::size_t)alloc_pages[i];
                        std::size_t src_i = (std::size_t)li * n_p + i;
                        cuda_check(cudaMemcpyAsync(dsa_pool.k_code(li) + pp * PAGE_TOKENS * ZL2_KV_CODES, bundle->k_code.as<uint8_t>() + src_i * kc_p, kc_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d kc");
                        cuda_check(cudaMemcpyAsync(dsa_pool.k_sc(li) + pp * PAGE_TOKENS * 2, bundle->k_sc.as<uint8_t>() + src_i * ksc_p, ksc_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d ksc");
                        cuda_check(cudaMemcpyAsync(dsa_pool.v_code(li) + pp * PAGE_TOKENS * ZL2_KV_CODES, bundle->v_code.as<uint8_t>() + src_i * kc_p, kc_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d vc");
                        cuda_check(cudaMemcpyAsync(dsa_pool.v_sc(li) + pp * PAGE_TOKENS * 2, bundle->v_sc.as<uint8_t>() + src_i * ksc_p, ksc_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d vsc");
                        cuda_check(cudaMemcpyAsync(dsa_pool.ik_code(li) + pp * PAGE_TOKENS * ZL2_IDX_CODES, bundle->ik_code.as<uint8_t>() + src_i * ikc_p, ikc_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d ikc");
                        cuda_check(cudaMemcpyAsync(dsa_pool.ik_sc(li) + pp * PAGE_TOKENS, bundle->ik_sc.as<uint8_t>() + src_i * iksc_p, iksc_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d iksc");
                        cuda_check(cudaMemcpyAsync(dsa_pool.box_kmin(li) + pp * DSA_IDX_DIM, bundle->box_kmin.as<uint8_t>() + src_i * box_p, box_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d bmin");
                        cuda_check(cudaMemcpyAsync(dsa_pool.box_kmax(li) + pp * DSA_IDX_DIM, bundle->box_kmax.as<uint8_t>() + src_i * box_p, box_p, cudaMemcpyHostToDevice, xfer_stream_), "h2d bmax");
                    }
                }
            }
        }
        if (gsnap) {
            cuda_check(cudaMemcpyAsync(gdp_pool.conv_slot(alloc_slot), gsnap->conv_cpu.data(), GDP_CONV_BYTES_SLOT, cudaMemcpyHostToDevice, xfer_stream_), "swap_in conv");
            cuda_check(cudaMemcpyAsync(gdp_pool.ssm_slot(alloc_slot), gsnap->ssm_cpu.data(), GDP_SSM_BYTES_SLOT, cudaMemcpyHostToDevice, xfer_stream_), "swap_in ssm");
            if (is_zl2 && bundle && bundle->hot_snap.has_value()) {
                dsa_pool.restore_hot_slot_to_gpu(*bundle->hot_snap, alloc_slot, xfer_stream_);
            } else if (is_zl2) {
                dsa_pool.reset_hot_slot(alloc_slot, xfer_stream_);
            }
        }
        cuda_check(cudaStreamSynchronize(xfer_stream_), "swap_in sync");
        if (bundle && bundle->n_pages > 0) {
            session.page_ids = std::move(alloc_pages);
            alloc_pages.clear();
            session.page_table_version += 1;
        }
        if (gsnap) {
            session.gdp_slot = alloc_slot;
            alloc_slot = -1;
        }
        session.has_last_target_h = false;
        session.swapped_gdp.reset();
        session.swapped_dsa.reset();
        session.is_swapped = false;
        session.last_touch_s = now_monotonic_s();
        double ms = (now_monotonic_s() - t0) * 1000.0;
        total_swap_in_ms_ += ms;
        total_bytes_in_ += need_b;
        track_exit();
        return {ms, need_b, (double(need_b) / 1e9) / std::max(ms / 1e3, 1e-9)};
    } catch (...) {
        cudaStreamSynchronize(xfer_stream_);
        if (!alloc_pages.empty()) dsa_pool.release_pages(alloc_pages);
        if (alloc_slot >= 0) gdp_pool.free_slot(alloc_slot);
        track_exit();
        throw;
    }
}

// ---------------------------------------------------------------------------
// PrefixCache (O(N) chained SHA-256 + project-isolated host GDP quotas)
// ---------------------------------------------------------------------------
static XXH128_hash_t prefix_header_xxh3(
    const std::string& project_id,
    const std::string& reasoning_effort,
    const std::string& system_prompt,
    const std::string& available_tools_json
) {
    XXH3_state_t* st = XXH3_createState();
    if (!st) throw std::runtime_error("XXH3_createState failed");
    XXH3_128bits_reset(st);
    auto add_field = [&](const char* tag, std::size_t tlen, const std::string& val) {
        XXH3_128bits_update(st, tag, tlen);
        uint64_t l = static_cast<uint64_t>(val.size());
        XXH3_128bits_update(st, &l, sizeof(l));
        if (l > 0) XXH3_128bits_update(st, val.data(), l);
    };
    add_field("proj", 4, project_id);
    add_field("effort", 6, reasoning_effort);
    add_field("sys", 3, system_prompt);
    add_field("tools", 5, available_tools_json);
    XXH128_hash_t h = XXH3_128bits_digest(st);
    XXH3_freeState(st);
    return h;
}

Sha256Digest xxh3_128_tokens(const int32_t* token_ids, std::size_t n_tokens) {
    XXH128_hash_t h = XXH3_128bits(token_ids, n_tokens * sizeof(int32_t));
    Sha256Digest out{};
    std::memcpy(out.data(), &h.low64, 8);
    std::memcpy(out.data() + 8, &h.high64, 8);
    uint64_t nt = static_cast<uint64_t>(n_tokens);
    uint64_t s2 = XXH3_64bits_withSeed(&nt, sizeof(nt), h.low64);
    uint64_t s3 = h.high64 ^ nt;
    std::memcpy(out.data() + 16, &s2, 8);
    std::memcpy(out.data() + 24, &s3, 8);
    return out;
}

std::vector<Sha256Digest> compute_page_chain_hashes(
    const int32_t* token_ids, std::size_t n_tokens,
    const std::string& system_prompt,
    const std::string& available_tools_json,
    const std::string& reasoning_effort,
    const std::string& project_id,
    std::size_t max_pages
) {
    std::size_t n_pages = n_tokens / PAGE_TOKENS;
    if (max_pages > 0 && max_pages < n_pages) n_pages = max_pages;
    std::vector<Sha256Digest> out;
    if (n_pages == 0) return out;
    out.resize(n_pages);
    const XXH128_hash_t hdr = prefix_header_xxh3(project_id, reasoning_effort, system_prompt, available_tools_json);
    XXH128_hash_t prev = hdr;
    alignas(32) uint8_t blk[16 + PAGE_TOKENS * sizeof(int32_t)];
    for (std::size_t p = 0; p < n_pages; ++p) {
        std::memcpy(blk, &prev.low64, 8);
        std::memcpy(blk + 8, &prev.high64, 8);
        std::memcpy(blk + 16, token_ids + p * PAGE_TOKENS, PAGE_TOKENS * sizeof(int32_t));
        prev = XXH3_128bits(blk, sizeof(blk));
        Sha256Digest& d = out[p];
        uint64_t s2 = prev.low64 ^ (static_cast<uint64_t>(p) * 0x9e3779b97f4a7c15ULL);
        uint64_t s3 = prev.high64 ^ hdr.high64;
        std::memcpy(d.data(), &prev.low64, 8);
        std::memcpy(d.data() + 8, &prev.high64, 8);
        std::memcpy(d.data() + 16, &s2, 8);
        std::memcpy(d.data() + 24, &s3, 8);
    }
    return out;
}

std::string sha256_hex(const Sha256Digest& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        s[i * 2 + 0] = kHex[(d[i] >> 4) & 0xFu];
        s[i * 2 + 1] = kHex[d[i] & 0xFu];
    }
    return s;
}

PrefixCache::PrefixCache(PagedDSAPool& dsa_pool, double max_host_gdp_gib)
    : dsa_pool_(dsa_pool),
      max_host_bytes_(static_cast<std::size_t>(max_host_gdp_gib * 1024.0 * 1024.0 * 1024.0)) {}

void PrefixCache::register_project_host_quota(const std::string& project_id, double max_host_gdp_gib) {
    project_quotas_[project_id] = static_cast<std::size_t>(max_host_gdp_gib * 1024.0 * 1024.0 * 1024.0);
    project_bytes_.try_emplace(project_id, 0);
}

void PrefixCache::evict_entry(const Sha256Digest& key) {
    auto it = map_.find(key);
    if (it == map_.end()) return;
    auto lit = it->second;
    std::size_t eb = lit->host_bytes();
    host_bytes_ = (host_bytes_ >= eb) ? (host_bytes_ - eb) : 0;
    auto& pb = project_bytes_[lit->project_id];
    pb = (pb >= eb) ? (pb - eb) : 0;
    dsa_pool_.release_pages(lit->page_ids);
    map_.erase(it);
    lru_.erase(lit);
}

void PrefixCache::evict_for_insert(const std::string& project_id, std::size_t need_bytes) {
    auto qit = project_quotas_.find(project_id);
    if (qit != project_quotas_.end()) {
        while (project_bytes_[project_id] + need_bytes > qit->second) {
            Sha256Digest victim{};
            bool found = false;
            for (const auto& e : lru_) {
                if (e.project_id == project_id) { victim = e.chain_key; found = true; break; }
            }
            if (!found) break;
            evict_entry(victim);
        }
    }
    while (host_bytes_ + need_bytes > max_host_bytes_ && !lru_.empty()) {
        Sha256Digest victim{};
        bool found = false;
        for (const auto& e : lru_) {
            if (!dsa_pool_.is_partition_protected(e.project_id) &&
                project_quotas_.find(e.project_id) == project_quotas_.end()) {
                victim = e.chain_key; found = true; break;
            }
        }
        if (!found) {
            for (const auto& e : lru_) {
                if (e.project_id == project_id) { victim = e.chain_key; found = true; break; }
            }
        }
        if (!found) {
            throw std::runtime_error(
                "PrefixCache host GDP ceiling reached without evicting quota-protected projects");
        }
        evict_entry(victim);
    }
}

std::string PrefixCache::insert_prefix(
    const int32_t* token_ids, std::size_t n_tokens,
    const std::vector<int32_t>& page_ids,
    GDPSlotPool& gdp_pool, int gdp_slot,
    SerializedDDR4Swapper& swapper,
    int session_seq_len,
    const std::string& system_prompt,
    const std::string& available_tools_json,
    const std::string& reasoning_effort,
    const std::string& project_id,
    cudaStream_t stream
) {
    std::size_t aligned = (n_tokens / PAGE_TOKENS) * PAGE_TOKENS;
    if (aligned == 0) return "";
    if (session_seq_len >= 0 && static_cast<std::size_t>(session_seq_len) != aligned) {
        throw std::invalid_argument(
            "GDP prefix snapshot must be taken at exact aligned boundary " + std::to_string(aligned) +
            ", got session_seq_len=" + std::to_string(session_seq_len));
    }
    if (session_seq_len < 0 && n_tokens != aligned) {
        throw std::invalid_argument(
            "insert_prefix requires page-aligned token_ids, got len=" + std::to_string(n_tokens));
    }
    std::size_t n_pages = aligned / PAGE_TOKENS;
    if (page_ids.size() < n_pages) {
        throw std::invalid_argument("insert_prefix page_ids shorter than aligned pages");
    }
    auto chain = compute_page_chain_hashes(
        token_ids, aligned, system_prompt, available_tools_json, reasoning_effort, project_id, n_pages);
    Sha256Digest ckey = chain.back();
    auto existing = map_.find(ckey);
    if (existing != map_.end()) {
        lru_.splice(lru_.end(), lru_, existing->second);
        existing->second->last_access_s = now_monotonic_s();
        return existing->second->key_hex;
    }
    HostGDPSnapshot snap = swapper.snapshot_gdp_to_host(gdp_pool, gdp_slot, static_cast<int>(aligned));
    std::optional<HostHotFP8Snapshot> hot_snap;
    if (dsa_pool_.is_zl2()) {
        cudaStream_t st = stream ? stream : make_nonblocking_stream();
        hot_snap = dsa_pool_.snapshot_hot_slot_to_host(gdp_slot, st);
        if (!stream) cudaStreamDestroy(st);
    }
    std::size_t eb = snap.nbytes() + (hot_snap.has_value() ? hot_snap->nbytes() : 0);
    evict_for_insert(project_id, eb);
    std::vector<int32_t> keep_pages(page_ids.begin(), page_ids.begin() + n_pages);
    dsa_pool_.retain_pages(keep_pages);

    PrefixEntry e;
    e.chain_key = ckey;
    e.key_hex = sha256_hex(ckey);
    e.project_id = project_id;
    e.n_tokens = static_cast<int>(aligned);
    e.page_ids = std::move(keep_pages);
    e.gdp_snapshot = std::move(snap);
    e.hot_snap = std::move(hot_snap);
    e.last_access_s = now_monotonic_s();
    lru_.push_back(std::move(e));
    auto it = std::prev(lru_.end());
    map_[ckey] = it;
    host_bytes_ += eb;
    project_bytes_[project_id] += eb;
    generation_ += 1;
    return it->key_hex;
}

const PrefixEntry* PrefixCache::match_longest_prefix(
    const int32_t* token_ids, std::size_t n_tokens,
    const std::string& system_prompt,
    const std::string& available_tools_json,
    const std::string& reasoning_effort,
    const std::string& project_id,
    int step_tokens,
    std::size_t max_tokens
) {
    if (lru_.empty()) { misses_ += 1; return nullptr; }
    std::size_t eff_n = (max_tokens > 0 && max_tokens < n_tokens) ? max_tokens : n_tokens;
    std::size_t n_pages = eff_n / PAGE_TOKENS;
    if (n_pages == 0) { misses_ += 1; return nullptr; }
    auto chain = compute_page_chain_hashes(
        token_ids, eff_n, system_prompt, available_tools_json, reasoning_effort, project_id, n_pages);
    int step_p = std::max(1, step_tokens / PAGE_TOKENS);
    for (int64_t idx = static_cast<int64_t>(chain.size()) - 1; idx >= 0; idx -= step_p) {
        auto it = map_.find(chain[static_cast<std::size_t>(idx)]);
        if (it != map_.end()) {
            it->second->last_access_s = now_monotonic_s();
            lru_.splice(lru_.end(), lru_, it->second);
            hits_ += 1;
            return &(*it->second);
        }
    }
    misses_ += 1;
    return nullptr;
}

int PrefixCache::clear_project(const std::string& project_id) {
    std::vector<Sha256Digest> to_del;
    for (const auto& e : lru_) {
        if (e.project_id == project_id) to_del.push_back(e.chain_key);
    }
    for (const auto& k : to_del) evict_entry(k);
    if (!to_del.empty()) generation_ += 1;
    return static_cast<int>(to_del.size());
}

int PrefixCache::evict_lru_for_pages(const std::string& project_id, int need_pages) {
    if (need_pages <= 0) return 0;
    int evicted = 0;
    while (!dsa_pool_.can_alloc(project_id, need_pages) && !lru_.empty()) {
        Sha256Digest victim{};
        bool found = false;
        // Pass 1: evict caller's own oldest cached prefix first (zero cross-dev impact!)
        for (const auto& e : lru_) {
            if (e.project_id == project_id) {
                victim = e.chain_key;
                found = true;
                break;
            }
        }
        // Pass 2: evict oldest entry from any unprotected project (never evict reserved developer partitions!)
        if (!found) {
            for (const auto& e : lru_) {
                if (!dsa_pool_.is_partition_protected(e.project_id) &&
                    project_quotas_.find(e.project_id) == project_quotas_.end()) {
                    victim = e.chain_key;
                    found = true;
                    break;
                }
            }
        }
        if (!found) break;
        evict_entry(victim);
        ++evicted;
    }
    return evicted;
}

} // namespace zl
