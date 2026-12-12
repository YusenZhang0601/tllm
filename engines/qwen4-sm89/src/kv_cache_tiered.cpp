#include "qwen4/kv_cache_tiered.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#endif

namespace qwen4 {

namespace {

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline uint64_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline size_t fastrange64(uint64_t h, size_t n) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    uint64_t hi = 0;
    _umul128(h, static_cast<uint64_t>(n), &hi);
    return static_cast<size_t>(hi);
#else
    return static_cast<size_t>((static_cast<unsigned __int128>(h) * static_cast<unsigned __int128>(n)) >> 64);
#endif
}

inline uint8_t* alloc_aligned_4k(size_t nbytes) {
    if (nbytes == 0) return nullptr;
#ifdef _WIN32
    return static_cast<uint8_t*>(_aligned_malloc(nbytes, 4096));
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, nbytes) != 0) return nullptr;
    return static_cast<uint8_t*>(p);
#endif
}

inline void free_aligned_4k(uint8_t* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// 0-ULP exact IEEE-754 round-to-nearest-even FP32 -> FP16 row conversion (F16C AVX2 on x86_64, exact scalar fallback)
inline void convert_f32_to_f16_row(const float* __restrict src, uint16_t* __restrict dst, uint32_t n) noexcept {
    uint32_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; i + 16u <= n; i += 16u) {
        const __m256 v0  = _mm256_loadu_ps(src + i);
        const __m256 v1  = _mm256_loadu_ps(src + i + 8u);
        const __m128i h0 = _mm256_cvtps_ph(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h1 = _mm256_cvtps_ph(v1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8u), h1);
    }
    for (; i + 8u <= n; i += 8u) {
        const __m256 v0  = _mm256_loadu_ps(src + i);
        const __m128i h0 = _mm256_cvtps_ph(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h0);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
}

// Wave 6 exact double-domain fmod text IMRoPE matching GPU apply_imrope_pair_f32 (0.000 deg @ 1M!).
inline void apply_text_imrope_64(float* x, int32_t pos, uint32_t n_rot, float freq_base) noexcept {
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    const uint32_t half   = n_rot / 2;
    const double base_d   = static_cast<double>(freq_base);
    const double n_rot_d  = static_cast<double>(n_rot);
    const double pos_d    = static_cast<double>(pos);
    for (uint32_t i = 0; i < half; ++i) {
        const double inv_freq = std::pow(base_d, -2.0 * static_cast<double>(i) / n_rot_d);
        const float angle = static_cast<float>(std::fmod(pos_d * inv_freq, TWO_PI));
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i]        = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

// Exact RMSNorm matching Phase 1 kv_cache.cpp:43-48 bit-for-bit!
inline void rms_norm_1d(float* x, const float* w, uint32_t n, float eps) noexcept {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (uint32_t i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
}

#ifdef _WIN32
struct WinKvIoOp {
    OVERLAPPED ov;        // MUST be first member for safe cast from LPOVERLAPPED
    uint32_t   slot_idx;  // index in WinKvIoOp pool [0..MAX_IOCP_QD-1]
    uint32_t   ring_idx;  // 8 KiB slot index in DMA ring
    size_t     miss_idx;  // index in req_t3_miss_indices (for reads) or job index (for writes)
    uint32_t   phys_id;
    DWORD      expected_bytes;
};
static_assert(offsetof(WinKvIoOp, ov) == 0, "OVERLAPPED must be at offset 0 for IOCP cast");

struct WinTokIoOp {
    OVERLAPPED ov;        // MUST be first member
    uint32_t   slot_idx;
    uint32_t   token_id;
    size_t     rel_offset;
    DWORD      expected_bytes;
};
static_assert(offsetof(WinTokIoOp, ov) == 0, "OVERLAPPED must be at offset 0 for IOCP cast");

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return {};
    std::wstring w(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), wlen);
    if (!w.empty() && w.back() == L'\0') w.pop_back();
    return w;
}
#endif

constexpr uint64_t TAG_EMPTY_VAL   = UINT64_MAX;
constexpr uint64_t TAG_REF_BIT     = 1ULL << 63;
constexpr uint64_t TAG_ID_MASK     = ~TAG_REF_BIT;

} // namespace

// ============================================================================
// System RAM Probe & Exact Budget Calculator
// ============================================================================

uint64_t query_system_available_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint64_t>(st.ullAvailPhys);
    }
    return 0;
#elif defined(__APPLE__)
    vm_size_t page_size = 4096;
    host_page_size(mach_host_self(), &page_size);
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm), &cnt) == KERN_SUCCESS) {
        const uint64_t avail_pages = static_cast<uint64_t>(vm.free_count) +
                                     static_cast<uint64_t>(vm.inactive_count) +
                                     static_cast<uint64_t>(vm.purgeable_count);
        return avail_pages * static_cast<uint64_t>(page_size);
    }
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        return mem / 2;
    }
    return 0;
#else
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t avail_kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line + 13, "%llu", &kb) == 1) {
                avail_kb = static_cast<uint64_t>(kb);
            }
            break;
        }
    }
    std::fclose(f);
    return avail_kb * 1024ULL;
#endif
}

TieredKvBudgetPlan compute_tiered_kv_budget(const TieredKvBudgetInput& in) noexcept {
    TieredKvBudgetPlan p{};
    p.n_qsa_layers         = std::max<uint32_t>(1u, in.n_qsa_layers);
    p.max_blocks_per_layer = (in.max_ctx + QSA_TIERED_BLOCK_TOKENS - 1u) / QSA_TIERED_BLOCK_TOKENS;
    p.max_total_blocks     = static_cast<uint64_t>(p.n_qsa_layers) * p.max_blocks_per_layer;

    const uint64_t slots_eff     = std::max<uint32_t>(1u, in.max_slots);
    const uint64_t indexer_bytes = p.max_total_blocks * QSA_TIERED_INDEXER_BYTES * slots_eff;
    if (in.indexer_on_gpu) {
        p.indexer_vram_bytes = indexer_bytes;
        p.indexer_ram_bytes  = 0;
    } else {
        p.indexer_vram_bytes = 0;
        p.indexer_ram_bytes  = indexer_bytes;
    }

    p.metadata_ram_bytes       = p.max_total_blocks * sizeof(QsaBlockMeta);
    p.dma_ring_pinned_bytes    = static_cast<uint64_t>(in.dma_ring_mib) * 1024ULL * 1024ULL;
    p.tok_embd_cache_ram_bytes = in.tok_embd_cache_bytes;
    p.tier3_nvme_max_bytes     = p.max_total_blocks * QSA_TIERED_BLOCK_BYTES;

    // Tier-1 VRAM hot block pool
    const uint64_t req_t1_bytes = static_cast<uint64_t>(in.vram_t1_budget_mib) * 1024ULL * 1024ULL;
    const uint64_t t1_cap_u64   = std::min<uint64_t>(req_t1_bytes / QSA_TIERED_BLOCK_BYTES, p.max_total_blocks);
    p.t1_capacity_blocks        = static_cast<uint32_t>(std::min<uint64_t>(t1_cap_u64, UINT32_MAX));
    p.t1_vram_bytes             = static_cast<uint64_t>(p.t1_capacity_blocks) * QSA_TIERED_BLOCK_BYTES;

    // Effective safe RAM ceiling enforcing BOTH <= 13.50 GiB AND live_avail - 3,072 MiB!
    const uint64_t live_avail = (in.live_sys_ram_avail_bytes > 0)
                                    ? in.live_sys_ram_avail_bytes
                                    : query_system_available_ram_bytes();
    uint64_t eff_ceiling = in.process_ram_ceiling_bytes;
    if (live_avail > 0) {
        const uint64_t avail_headroom = (live_avail > in.min_sys_ram_avail_bytes)
                                            ? (live_avail - in.min_sys_ram_avail_bytes)
                                            : 0ULL;
        eff_ceiling = std::min(eff_ceiling, avail_headroom);
    }
    p.effective_ram_ceiling_bytes = eff_ceiling;

    const uint64_t fixed_ram = in.non_kv_process_ram_bytes +
                               p.indexer_ram_bytes +
                               p.metadata_ram_bytes +
                               p.dma_ring_pinned_bytes +
                               p.tok_embd_cache_ram_bytes;

    const uint64_t rem_for_t2 = (eff_ceiling > fixed_ram) ? (eff_ceiling - fixed_ram) : 0ULL;
    const uint64_t full_kv_slabs = (p.tier3_nvme_max_bytes + QSA_TIER2_SLAB_BYTES - 1ULL) / QSA_TIER2_SLAB_BYTES;
    const uint64_t desired_t2_bytes = static_cast<uint64_t>(in.ram_t2_desired_mib) * 1024ULL * 1024ULL;
    const uint64_t desired_slabs = std::min<uint64_t>(desired_t2_bytes / QSA_TIER2_SLAB_BYTES, full_kv_slabs);
    const uint64_t max_safe_slabs = rem_for_t2 / QSA_TIER2_SLAB_BYTES;
    const uint64_t chosen_slabs   = std::min(desired_slabs, max_safe_slabs);

    p.t2_slabs           = static_cast<uint32_t>(std::min<uint64_t>(chosen_slabs, UINT32_MAX));
    p.t2_capacity_blocks = p.t2_slabs * QSA_TIER2_SLAB_BLOCKS;
    p.t2_ram_bytes       = static_cast<uint64_t>(p.t2_slabs) * QSA_TIER2_SLAB_BYTES;

    p.projected_total_ram_bytes = fixed_ram + p.t2_ram_bytes;
    p.within_ram_ceiling        = (p.projected_total_ram_bytes <= eff_ceiling);
    p.requires_tier3_nvme       = (p.t2_ram_bytes < p.tier3_nvme_max_bytes);
    return p;
}

// ============================================================================
// TieredKvCache Lifecycle & Low-Level OS/DMA Helpers
// ============================================================================

TieredKvCache::~TieredKvCache() {
    shutdown();
}

bool TieredKvCache::alloc_t2_slab(Tier2Slab& out_slab, std::string& err) {
    out_slab.ptr = nullptr;
#ifdef _WIN32
    void* p = VirtualAlloc(nullptr, slab_bytes_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) {
        err = "VirtualAlloc failed for Tier-2 KV slab (" + std::to_string(slab_bytes_) +
              " B, GetLastError=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    out_slab.ptr = static_cast<QsaKvBlockFP16*>(p);
#else
    void* p = ::mmap(nullptr, slab_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        err = "mmap failed for Tier-2 KV slab (" + std::to_string(slab_bytes_) + " B)";
        return false;
    }
    out_slab.ptr = static_cast<QsaKvBlockFP16*>(p);
#endif
    return true;
}

void TieredKvCache::free_t2_slab(Tier2Slab& slab) {
    if (!slab.ptr) return;
#ifdef _WIN32
    VirtualFree(slab.ptr, 0, MEM_RELEASE);
#else
    ::munmap(slab.ptr, slab_bytes_);
#endif
    slab.ptr = nullptr;
}

void TieredKvCache::update_pinned_telemetry() noexcept {
    const uint64_t stage_b = pinned_stage_ ? sizeof(PinnedKvStage) : 0ULL;
    const uint64_t ring_b  = dma_ring_is_cuda_pinned_ ? dma_ring_bytes_ : 0ULL;
    stats_.pinned_host_bytes      = stage_b + ring_b;
    stats_.peak_pinned_host_bytes = std::max<uint64_t>(stats_.peak_pinned_host_bytes, stats_.pinned_host_bytes);
}

void TieredKvCache::wait_prior_copy_dma_complete(uint32_t ch) {
    if (ch >= QSA_TIERED_PREFETCH_SLOTS) return;
    if (!ev_copy_pending_[ch] && !copy_work_unrecorded_[ch]) return;
    if (cuda_ && cuda_->is_ready()) {
        if (copy_work_unrecorded_[ch]) {
            if (cuda_->copy_stream()) cuda_->sync_copy();
        } else if (ev_copy_done_[ch]) {
            cuda_->sync_event(ev_copy_done_[ch]);
        } else if (cuda_->copy_stream()) {
            cuda_->sync_copy();
        }
    }
    ev_copy_pending_[ch]           = false;
    ev_copy_waited_on_compute_[ch] = false;
    copy_work_unrecorded_[ch]      = false;
}

void TieredKvCache::wait_all_copy_dma_complete() {
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        wait_prior_copy_dma_complete(ch);
    }
}

void TieredKvCache::order_compute_after_all_copy_events() {
    if (!cuda_ || !cuda_->is_ready() || !cuda_->copy_stream()) return;
    CUstream_t comp_s = cuda_->compute_stream();
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        if (ev_copy_pending_[ch] && !ev_copy_waited_on_compute_[ch] && ev_copy_done_[ch]) {
            cuda_->wait_event(ev_copy_done_[ch], comp_s);
            ev_copy_waited_on_compute_[ch] = true;
        }
    }
}

bool TieredKvCache::alloc_dma_ring(size_t nbytes, std::string& err) {
    free_dma_ring();
    const size_t min_bytes = static_cast<size_t>(QSA_TIERED_PREFETCH_SLOTS) * QSA_TIERED_BLOCK_BYTES;
    if (nbytes < min_bytes) nbytes = min_bytes;
    nbytes = ((nbytes + min_bytes - 1) / min_bytes) * min_bytes;

    // Dedicated 512 KiB 4K-aligned host bounce buffer for NVMe writes & single sync reads
    // (0 B CUDA-pinned; completely decoupled from pinned DMA read ring -> zero overwrite hazard!)
    write_bounce_buf_ = alloc_aligned_4k(static_cast<size_t>(QSA_TIERED_MAX_IOCP_QD) * QSA_TIERED_BLOCK_BYTES);
    if (!write_bounce_buf_) {
        err = "Failed to allocate 512 KiB 4 KiB-aligned NVMe write bounce buffer";
        return false;
    }

    if (cuda_ && cuda_->is_ready()) {
        void* p = cuda_->alloc_pinned(nbytes, CudaRuntime::PINNED_PORTABLE);
        if (!p) {
            free_aligned_4k(write_bounce_buf_);
            write_bounce_buf_ = nullptr;
            err = "CudaRuntime::alloc_pinned failed for KV DMA ring (" + std::to_string(nbytes) + " B)";
            return false;
        }
        dma_ring_base_           = static_cast<uint8_t*>(p);
        dma_ring_bytes_          = nbytes;
        dma_ring_blocks_         = static_cast<uint32_t>(nbytes / QSA_TIERED_BLOCK_BYTES);
        ch_ring_blocks_          = std::max<uint32_t>(1u, dma_ring_blocks_ / QSA_TIERED_PREFETCH_SLOTS);
        dma_ring_is_cuda_pinned_ = true;
        stats_.dma_ring_bytes    = nbytes;
        update_pinned_telemetry();
        return true;
    }

    dma_ring_base_ = alloc_aligned_4k(nbytes);
    if (!dma_ring_base_) {
        free_aligned_4k(write_bounce_buf_);
        write_bounce_buf_ = nullptr;
        err = "Failed to allocate 4 KiB-aligned KV DMA ring (" + std::to_string(nbytes) + " B)";
        return false;
    }
    dma_ring_bytes_          = nbytes;
    dma_ring_blocks_         = static_cast<uint32_t>(nbytes / QSA_TIERED_BLOCK_BYTES);
    ch_ring_blocks_          = std::max<uint32_t>(1u, dma_ring_blocks_ / QSA_TIERED_PREFETCH_SLOTS);
    dma_ring_is_cuda_pinned_ = false;
    stats_.dma_ring_bytes    = nbytes;
    update_pinned_telemetry();
    return true;
}

void TieredKvCache::free_dma_ring() {
    if (dma_ring_base_) {
        wait_all_copy_dma_complete();
        if (dma_ring_is_cuda_pinned_ && cuda_ && cuda_->is_ready()) {
            cuda_->free_pinned(dma_ring_base_, dma_ring_bytes_);
        } else if (!dma_ring_is_cuda_pinned_) {
            free_aligned_4k(dma_ring_base_);
        }
        dma_ring_base_ = nullptr;
    }
    free_aligned_4k(write_bounce_buf_);
    write_bounce_buf_        = nullptr;
    dma_ring_bytes_          = 0;
    dma_ring_blocks_         = 0;
    ch_ring_blocks_          = 0;
    dma_ring_is_cuda_pinned_ = false;
    stats_.dma_ring_bytes    = 0;
    update_pinned_telemetry();
}

void TieredKvCache::run_bg_read_job(BgReadJob& job) {
    job.ok     = true;
    job.err.clear();
    job.n_read = 0;
    job.loaded.clear();

    const size_t total = job.pids.size();
    if (total == 0) return;
    if (!dma_ring_base_ || job.read_ring_cap == 0) {
        job.ok  = false;
        job.err = "Tier-3 background IOCP pump: DMA ring unavailable";
        return;
    }
    job.loaded.reserve(total);
    uint8_t* const ch_ring_ptr =
        dma_ring_base_ + static_cast<size_t>(job.ring_base_blk) * QSA_TIERED_BLOCK_BYTES;

#ifdef _WIN32
    HANDLE hf   = static_cast<HANDLE>(win_bg_file_handle_);
    HANDLE iocp = static_cast<HANDLE>(win_bg_iocp_handle_);
    auto*  ops  = static_cast<WinKvIoOp*>(win_bg_io_slots_);
    if (!hf || !iocp || !ops) {
        job.ok  = false;
        job.err = "Tier-3 background IOCP pump: Win32 handles not open";
        return;
    }
    const uint32_t eff_qd = std::clamp<uint32_t>(
        job.qd, 1u, std::min<uint32_t>(QSA_TIERED_MAX_IOCP_QD, job.read_ring_cap));
    size_t next_submit = 0;
    size_t inflight    = 0;
    size_t completed   = 0;

    const size_t init_n = std::min<size_t>(total, eff_qd);
    for (size_t i = 0; i < init_n; ++i) {
        const uint32_t pid   = job.pids[next_submit];
        const uint64_t off   = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
        const uint32_t rslot = static_cast<uint32_t>(next_submit % job.read_ring_cap);
        auto& op = ops[i];
        std::memset(&op.ov, 0, sizeof(OVERLAPPED));
        op.ov.Offset      = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        op.ov.OffsetHigh  = static_cast<DWORD>(off >> 32);
        op.slot_idx       = static_cast<uint32_t>(i);
        op.ring_idx       = rslot;
        op.miss_idx       = next_submit;
        op.phys_id        = pid;
        op.expected_bytes = static_cast<DWORD>(QSA_TIERED_BLOCK_BYTES);

        uint8_t* dst_buf = ch_ring_ptr + static_cast<size_t>(rslot) * QSA_TIERED_BLOCK_BYTES;
        const BOOL ok = ReadFile(hf, dst_buf, op.expected_bytes, nullptr, &op.ov);
        if (!ok) {
            const DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                job.ok  = false;
                job.err = "Tier-3 BG IOCP ReadFile failed for phys_id=" + std::to_string(pid) +
                          " (GetLastError=" + std::to_string(gle) + ")";
                while (inflight > 0) {
                    DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                    GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                    --inflight;
                }
                return;
            }
        }
        ++inflight;
        ++next_submit;
    }

    while (completed < total) {
        DWORD xfer = 0;
        ULONG_PTR comp_key = 0;
        LPOVERLAPPED lp_ov = nullptr;
        const BOOL gok = GetQueuedCompletionStatus(iocp, &xfer, &comp_key, &lp_ov, INFINITE);
        if (!lp_ov) {
            job.ok  = false;
            job.err = "Tier-3 BG IOCP GetQueuedCompletionStatus failed (GetLastError=" +
                      std::to_string(GetLastError()) + ")";
            return;
        }
        auto* op = reinterpret_cast<WinKvIoOp*>(lp_ov);
        --inflight;
        ++completed;

        if (!gok || xfer != op->expected_bytes) {
            const DWORD gle = GetLastError();
            job.ok  = false;
            job.err = "Tier-3 BG IOCP completion error for phys_id=" + std::to_string(op->phys_id) +
                      " (xfer=" + std::to_string(xfer) + ", GetLastError=" + std::to_string(gle) + ")";
            while (inflight > 0) {
                DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                --inflight;
            }
            return;
        }
        job.n_read += 1;
        job.loaded.emplace_back(op->phys_id, op->ring_idx);

        if (next_submit < total) {
            const uint32_t pid   = job.pids[next_submit];
            const uint64_t off   = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
            const uint32_t rslot = static_cast<uint32_t>(next_submit % job.read_ring_cap);
            std::memset(&op->ov, 0, sizeof(OVERLAPPED));
            op->ov.Offset      = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            op->ov.OffsetHigh  = static_cast<DWORD>(off >> 32);
            op->ring_idx       = rslot;
            op->miss_idx       = next_submit;
            op->phys_id        = pid;
            op->expected_bytes = static_cast<DWORD>(QSA_TIERED_BLOCK_BYTES);

            uint8_t* dst_buf = ch_ring_ptr + static_cast<size_t>(rslot) * QSA_TIERED_BLOCK_BYTES;
            const BOOL ok = ReadFile(hf, dst_buf, op->expected_bytes, nullptr, &op->ov);
            if (!ok) {
                const DWORD gle = GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    job.ok  = false;
                    job.err = "Tier-3 BG IOCP refill ReadFile failed for phys_id=" + std::to_string(pid) +
                              " (GetLastError=" + std::to_string(gle) + ")";
                    while (inflight > 0) {
                        DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                        GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                        --inflight;
                    }
                    return;
                }
            }
            ++inflight;
            ++next_submit;
        }
    }
#else
    for (size_t i = 0; i < total; ++i) {
        const uint32_t pid   = job.pids[i];
        const uint64_t off   = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
        const uint32_t rslot = static_cast<uint32_t>(i % job.read_ring_cap);
        uint8_t* dst_buf = ch_ring_ptr + static_cast<size_t>(rslot) * QSA_TIERED_BLOCK_BYTES;
        const ssize_t r = ::pread(posix_fd_, dst_buf, QSA_TIERED_BLOCK_BYTES, static_cast<off_t>(off));
        if (r != static_cast<ssize_t>(QSA_TIERED_BLOCK_BYTES)) {
            job.ok  = false;
            job.err = "Tier-3 BG POSIX pread failed for phys_id=" + std::to_string(pid);
            return;
        }
        job.n_read += 1;
        job.loaded.emplace_back(pid, rslot);
    }
#endif
}

void TieredKvCache::io_pump_loop() {
    while (true) {
        uint32_t pick_ch = QSA_TIERED_PREFETCH_SLOTS;
        {
            std::unique_lock<std::mutex> lk(bg_mu_);
            bg_cv_.wait(lk, [&]() {
                if (bg_stop_) return true;
                for (uint32_t c = 0; c < QSA_TIERED_PREFETCH_SLOTS; ++c) {
                    if (bg_job_[c].queued) return true;
                }
                return false;
            });
            for (uint32_t c = 0; c < QSA_TIERED_PREFETCH_SLOTS; ++c) {
                if (bg_job_[c].queued) {
                    pick_ch = c;
                    bg_job_[c].queued  = false;
                    bg_job_[c].running = true;
                    break;
                }
            }
            if (pick_ch >= QSA_TIERED_PREFETCH_SLOTS && bg_stop_) break;
        }
        if (pick_ch < QSA_TIERED_PREFETCH_SLOTS) {
            run_bg_read_job(bg_job_[pick_ch]);
            {
                std::lock_guard<std::mutex> lk(bg_mu_);
                bg_job_[pick_ch].running = false;
                bg_job_[pick_ch].done    = true;
            }
            bg_done_cv_.notify_all();
        }
    }
}

void TieredKvCache::wait_bg_job(uint32_t ch) {
    if (ch >= QSA_TIERED_PREFETCH_SLOTS) return;
    std::unique_lock<std::mutex> lk(bg_mu_);
    bg_done_cv_.wait(lk, [&]() { return bg_job_[ch].done && !bg_job_[ch].queued && !bg_job_[ch].running; });
}

bool TieredKvCache::open_nvme_store(const std::string& path, std::string& err) {
    close_nvme_store();
    if (path.empty()) return true;

#ifdef _WIN32
    const std::wstring wpath = utf8_to_wide(path);
    HANDLE hf = CreateFileW(
        wpath.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        CREATE_ALWAYS,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "CreateFileW(NO_BUFFERING|OVERLAPPED) failed for Tier-3 NVMe KV store: " + path +
              " (GetLastError=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    HANDLE iocp = CreateIoCompletionPort(hf, nullptr, 0, 1);
    if (!iocp) {
        const DWORD gle = GetLastError();
        CloseHandle(hf);
        err = "CreateIoCompletionPort failed for Tier-3 NVMe KV store (GetLastError=" + std::to_string(gle) + ")";
        return false;
    }
    // Dedicated read-only Direct-IO handle + IOCP for zero-contention background prefill prefetch pump!
    HANDLE hf_bg = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hf_bg == INVALID_HANDLE_VALUE) {
        const DWORD gle = GetLastError();
        CloseHandle(iocp);
        CloseHandle(hf);
        err = "CreateFileW(BG read handle) failed for Tier-3 NVMe KV store: " + path +
              " (GetLastError=" + std::to_string(gle) + ")";
        return false;
    }
    HANDLE iocp_bg = CreateIoCompletionPort(hf_bg, nullptr, 0, 1);
    if (!iocp_bg) {
        const DWORD gle = GetLastError();
        CloseHandle(hf_bg);
        CloseHandle(iocp);
        CloseHandle(hf);
        err = "CreateIoCompletionPort(BG) failed for Tier-3 NVMe KV store (GetLastError=" + std::to_string(gle) + ")";
        return false;
    }
    win_file_handle_    = hf;
    win_iocp_handle_    = iocp;
    win_bg_file_handle_ = hf_bg;
    win_bg_iocp_handle_ = iocp_bg;
    win_io_slots_       = new WinKvIoOp[QSA_TIERED_MAX_IOCP_QD]{};
    win_bg_io_slots_    = new WinKvIoOp[QSA_TIERED_MAX_IOCP_QD]{};
#else
    posix_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (posix_fd_ < 0) {
        err = "open() failed for Tier-3 NVMe KV store: " + path;
        return false;
    }
#ifdef __APPLE__
    // Disable OS buffer cache on macOS to mirror FILE_FLAG_NO_BUFFERING semantics
    ::fcntl(posix_fd_, F_NOCACHE, 1);
#endif
#endif
    {
        std::lock_guard<std::mutex> lk(bg_mu_);
        bg_stop_ = false;
        for (uint32_t c = 0; c < QSA_TIERED_PREFETCH_SLOTS; ++c) {
            bg_job_[c] = BgReadJob{};
        }
    }
    io_pump_thread_ = std::thread(&TieredKvCache::io_pump_loop, this);
    nvme_enabled_ = true;
    return true;
}

void TieredKvCache::close_nvme_store() {
    if (io_pump_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_stop_ = true;
        }
        bg_cv_.notify_all();
        io_pump_thread_.join();
    }
#ifdef _WIN32
    if (win_bg_file_handle_) {
        CancelIoEx(static_cast<HANDLE>(win_bg_file_handle_), nullptr);
    }
    if (win_bg_iocp_handle_) {
        CloseHandle(static_cast<HANDLE>(win_bg_iocp_handle_));
        win_bg_iocp_handle_ = nullptr;
    }
    if (win_bg_file_handle_) {
        CloseHandle(static_cast<HANDLE>(win_bg_file_handle_));
        win_bg_file_handle_ = nullptr;
    }
    if (win_bg_io_slots_) {
        delete[] static_cast<WinKvIoOp*>(win_bg_io_slots_);
        win_bg_io_slots_ = nullptr;
    }
    if (win_file_handle_) {
        CancelIoEx(static_cast<HANDLE>(win_file_handle_), nullptr);
    }
    if (win_iocp_handle_) {
        CloseHandle(static_cast<HANDLE>(win_iocp_handle_));
        win_iocp_handle_ = nullptr;
    }
    if (win_file_handle_) {
        CloseHandle(static_cast<HANDLE>(win_file_handle_));
        win_file_handle_ = nullptr;
    }
    if (win_io_slots_) {
        delete[] static_cast<WinKvIoOp*>(win_io_slots_);
        win_io_slots_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    nvme_enabled_ = false;
}

void TieredKvCache::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        wait_bg_job(ch);
        pending_fetch_[ch] = PendingFetchState{};
    }
    fetch_pin_refcount_.clear();

    // Drain BOTH compute_stream and copy_stream BEFORE freeing pinned DMA rings/staging or VRAM!
    if (cuda_ && cuda_->is_ready()) {
        cuda_->sync();
        wait_all_copy_dma_complete();
        if (cuda_->copy_stream()) cuda_->sync_copy();
    }

    close_nvme_store();
    free_dma_ring();

    for (auto& sl : t2_slabs_) free_t2_slab(sl);
    t2_slabs_.clear();
    t2_slot_to_phys_.clear();
    t2_free_slots_.clear();
    t2_capacity_blocks_ = 0;

    if (cuda_ && cuda_->is_ready()) {
        if (d_t1_pool_ != 0) {
            cuda_->free_vram(d_t1_pool_, static_cast<size_t>(t1_capacity_blocks_) * QSA_TIERED_BLOCK_BYTES);
            d_t1_pool_ = 0;
        }
        for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
            if (d_gather_slots_[ch] != 0) {
                cuda_->free_vram(d_gather_slots_[ch], 512 * sizeof(int32_t));
                d_gather_slots_[ch] = 0;
            }
        }
        auto destroy_ev = [&](CUevent_t& ev) {
            if (ev != nullptr) {
                cuda_->destroy_event(ev);
                ev = nullptr;
            }
        };
        for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
            destroy_ev(ev_copy_done_[ch]);
        }
        destroy_ev(ev_comp_to_copy_);
        for (uint32_t w = 0; w < BLK_STAGE_WAVES; ++w)  destroy_ev(blk_wave_ev_[w]);
        for (uint32_t w = 0; w < BULK_IDX_WAVES; ++w)   destroy_ev(bulk_idx_ev_[w]);
        for (uint32_t w = 0; w < DECODE_TOK_WAVES; ++w) destroy_ev(tok_wave_ev_[w]);
        for (uint32_t w = 0; w < IDX_RING_WAVES; ++w)   destroy_ev(idx_wave_ev_[w]);
        if (pinned_stage_ != nullptr) {
            cuda_->free_pinned(pinned_stage_, sizeof(PinnedKvStage));
            pinned_stage_ = nullptr;
        }
        const size_t tail_raw_bytes   = static_cast<size_t>(QSA_TIERED_BLOCK_TOKENS) * QSA_TIERED_INDEXER_DIM * sizeof(float);
        const size_t recent_raw_bytes = static_cast<size_t>(QSA_TIERED_ROLLBACK_RING) * QSA_TIERED_INDEXER_DIM * sizeof(float);
        for (auto& s : slots_) {
            for (auto& ls : s.layers) {
                if (ls.d_pooled_keys != 0) {
                    cuda_->free_vram(ls.d_pooled_keys, static_cast<size_t>(max_blocks_layer_) * QSA_TIERED_INDEXER_BYTES);
                    ls.d_pooled_keys = 0;
                }
                if (ls.d_tail_raw_k != 0) {
                    cuda_->free_vram(ls.d_tail_raw_k, tail_raw_bytes);
                    ls.d_tail_raw_k = 0;
                }
                if (ls.d_recent_raw_k != 0) {
                    cuda_->free_vram(ls.d_recent_raw_k, recent_raw_bytes);
                    ls.d_recent_raw_k = 0;
                }
            }
        }
    }
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        ev_copy_pending_[ch]           = false;
        ev_copy_waited_on_compute_[ch] = false;
        copy_work_unrecorded_[ch]      = false;
    }
    for (uint32_t w = 0; w < BLK_STAGE_WAVES; ++w)  { blk_wave_stream_[w] = nullptr; blk_wave_pending_[w] = false; }
    for (uint32_t w = 0; w < BULK_IDX_WAVES; ++w)   { bulk_idx_pending_[w] = false; }
    for (uint32_t w = 0; w < DECODE_TOK_WAVES; ++w) { tok_wave_pending_[w] = false; }
    for (uint32_t w = 0; w < IDX_RING_WAVES; ++w)   { idx_wave_pending_[w] = false; }
    blk_cur_wave_ = blk_cur_pos_ = 0;
    bulk_idx_cur_wave_ = 0;
    tok_cur_wave_ = tok_cur_pos_ = 0;
    idx_cur_wave_ = idx_cur_pos_ = 0;
    t1_eviction_epoch_  = 0;
    t1_promotion_epoch_ = 0;
    update_pinned_telemetry();
    sim_vram_pool_.clear();
    sim_vram_active_    = false;
    t1_slot_to_phys_.clear();
    t1_free_slots_.clear();
    t1_capacity_blocks_ = 0;

    slots_.clear();
    phys_meta_.clear();
    free_phys_ids_.clear();
    qsa_model_layers_.clear();
    model_to_qsa_idx_.clear();

    stats_.t1_vram_bytes      = 0;
    stats_.t2_ram_bytes       = 0;
    stats_.indexer_vram_bytes = 0;
    stats_.indexer_ram_bytes  = 0;
    stats_.metadata_ram_bytes = 0;
    initialized_ = false;
}

bool TieredKvCache::init(const Qwen4Config& cfg, const TieredKvConfig& tk_cfg,
                         CudaRuntime* cuda, std::string& err) {
    shutdown();
    std::lock_guard<std::mutex> lk(mu_);

    cfg_    = cfg;
    tk_cfg_ = tk_cfg;
    cuda_   = cuda;

    max_ctx_          = std::max<uint32_t>(4u, tk_cfg.max_ctx);
    max_blocks_layer_ = (max_ctx_ + QSA_TIERED_BLOCK_TOKENS - 1u) / QSA_TIERED_BLOCK_TOKENS;
    max_slots_        = std::clamp<uint32_t>(tk_cfg.max_slots, 1u, QSA_TIERED_MAX_SLOTS);
    slab_blocks_      = (tk_cfg.test_slab_blocks > 0) ? tk_cfg.test_slab_blocks : QSA_TIER2_SLAB_BLOCKS;
    slab_bytes_       = static_cast<size_t>(slab_blocks_) * QSA_TIERED_BLOCK_BYTES;
    step_clock_       = 1;

    // 1. Discover ALL active QSA layers (10 trunk: 3,7,11,15,19,23,27,31,35,39 + blk.40 MTP if enabled!)
    const uint32_t total_layers = tk_cfg.enable_mtp ? cfg.block_count : cfg.n_layer();
    model_to_qsa_idx_.assign(cfg.block_count, -1);
    qsa_model_layers_.clear();
    for (uint32_t il = 0; il < total_layers; ++il) {
        const bool is_rec = (il < cfg.is_recurrent.size()) ? (cfg.is_recurrent[il] != 0) : false;
        if (!is_rec) {
            model_to_qsa_idx_[il] = static_cast<int32_t>(qsa_model_layers_.size());
            qsa_model_layers_.push_back(il);
        }
    }
    if (qsa_model_layers_.empty()) {
        err = "TieredKvCache::init: config contains 0 QSA layers";
        return false;
    }

    const uint32_t n_qsa = static_cast<uint32_t>(qsa_model_layers_.size());
    const bool use_cuda  = (cuda_ != nullptr && cuda_->is_ready());
    const bool idx_gpu   = use_cuda && tk_cfg.indexer_on_gpu;

    // 2. Compute safe budget plan honoring Tony <= 13.50 GiB & >= 3,072 MiB avail RAM
    TieredKvBudgetInput bi{};
    bi.max_ctx                   = max_ctx_;
    bi.n_qsa_layers              = n_qsa;
    bi.max_slots                 = max_slots_;
    bi.indexer_on_gpu            = idx_gpu;
    bi.vram_t1_budget_mib        = tk_cfg.t1_vram_budget_mib;
    bi.ram_t2_desired_mib        = tk_cfg.t2_ram_budget_mib;
    bi.dma_ring_mib              = tk_cfg.dma_ring_mib;
    bi.process_ram_ceiling_bytes = tk_cfg.process_ram_ceiling_bytes;
    bi.min_sys_ram_avail_bytes   = tk_cfg.min_sys_ram_avail_bytes;
    bi.non_kv_process_ram_bytes  = tk_cfg.non_kv_process_ram_bytes;
    bi.tok_embd_cache_bytes      = 0;
    const TieredKvBudgetPlan plan = compute_tiered_kv_budget(bi);

    // 3. Allocate pre-init 1,804 KiB (1.762 MiB <= 2 MiB) CUDA pinned staging ring + ring events + Tier-1 VRAM pool
    //    (Red-Team BUG-P2-7: 100% allocated upfront in init() BEFORE /health -> 0 post-init WDDM growth!)
    if (use_cuda) {
        void* stg = cuda_->alloc_pinned(sizeof(PinnedKvStage), CudaRuntime::PINNED_PORTABLE);
        if (!stg) {
            err = "TieredKvCache: failed to allocate 1,804 KiB pinned staging ring";
            return false;
        }
        std::memset(stg, 0, sizeof(PinnedKvStage));
        pinned_stage_ = static_cast<PinnedKvStage*>(stg);
        for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
            ev_copy_done_[ch]              = cuda_->create_event(true);
            ev_copy_pending_[ch]           = false;
            ev_copy_waited_on_compute_[ch] = false;
            copy_work_unrecorded_[ch]      = false;
        }
        ev_comp_to_copy_ = cuda_->create_event(true);
        for (uint32_t w = 0; w < BLK_STAGE_WAVES; ++w) {
            blk_wave_ev_[w]      = cuda_->create_event(true);
            blk_wave_stream_[w]  = nullptr;
            blk_wave_pending_[w] = false;
        }
        for (uint32_t w = 0; w < BULK_IDX_WAVES; ++w) {
            bulk_idx_ev_[w]      = cuda_->create_event(true);
            bulk_idx_pending_[w] = false;
        }
        for (uint32_t w = 0; w < DECODE_TOK_WAVES; ++w) {
            tok_wave_ev_[w]      = cuda_->create_event(true);
            tok_wave_pending_[w] = false;
        }
        for (uint32_t w = 0; w < IDX_RING_WAVES; ++w) {
            idx_wave_ev_[w]      = cuda_->create_event(true);
            idx_wave_pending_[w] = false;
        }
        blk_cur_wave_ = blk_cur_pos_ = 0;
        bulk_idx_cur_wave_ = 0;
        tok_cur_wave_ = tok_cur_pos_ = 0;
        idx_cur_wave_ = idx_cur_pos_ = 0;
        update_pinned_telemetry();
    }

    if (use_cuda && (tk_cfg.t1_vram_budget_mib > 0 || tk_cfg.test_t1_capacity_blocks > 0)) {
        uint64_t want_blocks = (tk_cfg.test_t1_capacity_blocks > 0)
                                   ? tk_cfg.test_t1_capacity_blocks
                                   : plan.t1_capacity_blocks;
        const uint64_t vram_rem = cuda_->vram_remaining_budget();
        const uint64_t max_fit  = (vram_rem > 4096) ? ((vram_rem - 4096) / QSA_TIERED_BLOCK_BYTES) : 0;
        want_blocks = std::min(want_blocks, max_fit);
        if (want_blocks > 0) {
            d_t1_pool_ = cuda_->alloc_vram(static_cast<size_t>(want_blocks) * QSA_TIERED_BLOCK_BYTES);
            if (d_t1_pool_ == 0) {
                err = "TieredKvCache: failed to allocate Tier-1 VRAM pool";
                return false;
            }
            for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
                d_gather_slots_[ch] = cuda_->alloc_vram(512 * sizeof(int32_t));
            }
            t1_capacity_blocks_ = static_cast<uint32_t>(want_blocks);
        }
    } else if (!use_cuda && tk_cfg.simulate_vram_for_test &&
               (tk_cfg.t1_vram_budget_mib > 0 || tk_cfg.test_t1_capacity_blocks > 0)) {
        const uint32_t want_blocks = (tk_cfg.test_t1_capacity_blocks > 0)
                                         ? tk_cfg.test_t1_capacity_blocks
                                         : plan.t1_capacity_blocks;
        if (want_blocks > 0) {
            sim_vram_pool_.resize(want_blocks);
            sim_vram_active_    = true;
            t1_capacity_blocks_ = want_blocks;
        }
    }

    t1_slot_to_phys_.assign(t1_capacity_blocks_, QSA_INVALID_PHYS_ID);
    t1_free_slots_.reserve(t1_capacity_blocks_);
    for (int32_t i = static_cast<int32_t>(t1_capacity_blocks_) - 1; i >= 0; --i) {
        t1_free_slots_.push_back(i);
    }
    t1_clock_hand_ = 0;

    // Clamp sink + recent window pins so pinned blocks never starve Tier-1 capacity
    if (t1_capacity_blocks_ > 0) {
        const uint32_t max_pin_per_layer = t1_capacity_blocks_ / std::max<uint32_t>(1u, 4u * n_qsa * max_slots_);
        eff_sink_blocks_   = std::min(tk_cfg.sink_blocks, max_pin_per_layer / 2u);
        eff_recent_blocks_ = std::min(tk_cfg.recent_window_blocks,
                                      std::max<uint32_t>(1u, max_pin_per_layer - eff_sink_blocks_));
    } else {
        eff_sink_blocks_   = 0;
        eff_recent_blocks_ = std::min<uint32_t>(tk_cfg.recent_window_blocks, 4u);
    }

    // 4. Allocate Tier-2 RAM warm block pool (VirtualAlloc / munmap slabs)
    uint32_t target_slabs = 0;
    if (tk_cfg.test_t2_capacity_blocks > 0) {
        target_slabs = (tk_cfg.test_t2_capacity_blocks + slab_blocks_ - 1u) / slab_blocks_;
    } else if (tk_cfg.t2_ram_budget_mib > 0) {
        target_slabs = plan.t2_slabs;
        // For tiny unit-test contexts (< 4 MiB total KV) ensure at least 1 slab if within RAM ceiling
        if (target_slabs == 0 && plan.within_ram_ceiling && plan.effective_ram_ceiling_bytes >= slab_bytes_) {
            target_slabs = 1;
        }
    }

    t2_slabs_.reserve(target_slabs);
    for (uint32_t s = 0; s < target_slabs; ++s) {
        Tier2Slab sl;
        if (!alloc_t2_slab(sl, err)) {
            return false;
        }
        t2_slabs_.push_back(sl);
    }
    t2_capacity_blocks_ = static_cast<uint32_t>(t2_slabs_.size()) * slab_blocks_;
    t2_slot_to_phys_.assign(t2_capacity_blocks_, QSA_INVALID_PHYS_ID);
    t2_free_slots_.reserve(t2_capacity_blocks_);
    for (int32_t i = static_cast<int32_t>(t2_capacity_blocks_) - 1; i >= 0; --i) {
        t2_free_slots_.push_back(i);
    }
    t2_clock_hand_ = 0;

    // 5. Open Tier-3 NVMe Direct-IO store + allocate bounded pinned DMA ring (16 MiB default -> 2 x 8 MiB channels)
    if (!tk_cfg.kv_nvme_path.empty()) {
        if (!open_nvme_store(tk_cfg.kv_nvme_path, err)) {
            return false;
        }
        const size_t ring_bytes = std::max<size_t>(
            static_cast<size_t>(tk_cfg.dma_ring_mib) * 1024ULL * 1024ULL,
            static_cast<size_t>(QSA_TIERED_PREFETCH_SLOTS * QSA_TIERED_MAX_IOCP_QD) * QSA_TIERED_BLOCK_BYTES);
        if (!alloc_dma_ring(ring_bytes, err)) {
            return false;
        }
    }
    update_pinned_telemetry();

    // 6. Initialize per-slot & per-QSA-layer 8.0x lossless Indexer (NO RAM/VRAM duplication!)
    slots_.resize(max_slots_);
    uint64_t total_idx_vram = 0;
    uint64_t total_idx_ram  = 0;
    const size_t idx_bytes_per_layer = static_cast<size_t>(max_blocks_layer_) * QSA_TIERED_INDEXER_BYTES;
    const size_t tail_raw_bytes      = static_cast<size_t>(QSA_TIERED_BLOCK_TOKENS) * QSA_TIERED_INDEXER_DIM * sizeof(float);
    const size_t recent_raw_bytes    = static_cast<size_t>(QSA_TIERED_ROLLBACK_RING) * QSA_TIERED_INDEXER_DIM * sizeof(float);

    for (uint32_t s = 0; s < max_slots_; ++s) {
        slots_[s].token_history.reserve(std::min<uint32_t>(max_ctx_, 65536u));
        slots_[s].layers.resize(n_qsa);
        for (uint32_t q = 0; q < n_qsa; ++q) {
            auto& ls = slots_[s].layers[q];
            ls.n_tokens   = 0;
            ls.tail_count = 0;
            ls.all_t1_valid       = true;
            ls.all_t1_value       = true;
            ls.all_t1_evict_epoch = t1_eviction_epoch_;
            ls.all_t1_promo_epoch = t1_promotion_epoch_;
            ls.gpu_idx_raw_dirty_host = false;
            ls.gpu_idx_raw_dirty_dev  = false;
            ls.tail_raw_k.assign(QSA_TIERED_BLOCK_TOKENS * QSA_TIERED_INDEXER_DIM, 0.0f);
            ls.recent_raw_k.assign(QSA_TIERED_ROLLBACK_RING * QSA_TIERED_INDEXER_DIM, 0.0f);
            ls.pool_first_pos.assign(max_blocks_layer_, 0);
            if (idx_gpu) {
                ls.d_pooled_keys = cuda_->alloc_vram(idx_bytes_per_layer);
                if (ls.d_pooled_keys == 0) {
                    // Graceful fallback to host RAM if VRAM budget tight
                    ls.pooled_keys_host.assign(static_cast<size_t>(max_blocks_layer_) * QSA_TIERED_INDEXER_DIM, 0);
                    total_idx_ram += idx_bytes_per_layer;
                } else {
                    cuda_->memset_zero(ls.d_pooled_keys, idx_bytes_per_layer);
                    total_idx_vram += idx_bytes_per_layer;
                    // Wave 6 GPU-direct Indexer raw tail/rollback ring (18 KiB/layer = 198 KiB total VRAM)
                    ls.d_tail_raw_k   = cuda_->alloc_vram(tail_raw_bytes);
                    ls.d_recent_raw_k = cuda_->alloc_vram(recent_raw_bytes);
                    if (ls.d_tail_raw_k != 0 && ls.d_recent_raw_k != 0) {
                        cuda_->memset_zero(ls.d_tail_raw_k, tail_raw_bytes);
                        cuda_->memset_zero(ls.d_recent_raw_k, recent_raw_bytes);
                    } else {
                        if (ls.d_tail_raw_k != 0)   { cuda_->free_vram(ls.d_tail_raw_k, tail_raw_bytes);     ls.d_tail_raw_k = 0; }
                        if (ls.d_recent_raw_k != 0) { cuda_->free_vram(ls.d_recent_raw_k, recent_raw_bytes); ls.d_recent_raw_k = 0; }
                    }
                }
            } else {
                ls.pooled_keys_host.assign(static_cast<size_t>(max_blocks_layer_) * QSA_TIERED_INDEXER_DIM, 0);
                total_idx_ram += idx_bytes_per_layer;
            }
        }
    }

    stats_.t1_vram_bytes      = static_cast<uint64_t>(t1_capacity_blocks_) * QSA_TIERED_BLOCK_BYTES;
    stats_.t2_ram_bytes       = static_cast<uint64_t>(t2_slabs_.size()) * slab_bytes_;
    stats_.indexer_vram_bytes = total_idx_vram;
    stats_.indexer_ram_bytes  = total_idx_ram;
    stats_.metadata_ram_bytes = phys_meta_.capacity() * sizeof(QsaBlockMeta);

    initialized_ = true;
    return true;
}

// ============================================================================
// Tier-1 / Tier-2 / Physical Block Management
// ============================================================================

QsaKvBlockFP16* TieredKvCache::t2_block_ptr(int32_t t2_slot) noexcept {
    const uint32_t u = static_cast<uint32_t>(t2_slot);
    return t2_slabs_[u / slab_blocks_].ptr + (u % slab_blocks_);
}

const QsaKvBlockFP16* TieredKvCache::t2_block_ptr(int32_t t2_slot) const noexcept {
    const uint32_t u = static_cast<uint32_t>(t2_slot);
    return t2_slabs_[u / slab_blocks_].ptr + (u % slab_blocks_);
}

uint32_t TieredKvCache::alloc_phys_block() {
    uint32_t pid = QSA_INVALID_PHYS_ID;
    if (!free_phys_ids_.empty()) {
        pid = free_phys_ids_.back();
        free_phys_ids_.pop_back();
        phys_meta_[pid] = QsaBlockMeta{};
    } else {
        pid = static_cast<uint32_t>(phys_meta_.size());
        phys_meta_.push_back(QsaBlockMeta{});
    }
    phys_meta_[pid].refcount  = 1;
    phys_meta_[pid].last_step = ++step_clock_;
    stats_.metadata_ram_bytes = phys_meta_.size() * sizeof(QsaBlockMeta);
    return pid;
}

void TieredKvCache::release_phys_block(uint32_t phys_id) {
    if (phys_id >= phys_meta_.size()) return;
    auto& m = phys_meta_[phys_id];
    if (m.refcount == 0) return;
    --m.refcount;
    if (m.refcount > 0) return;

    if (m.t1_slot >= 0) {
        t1_slot_to_phys_[static_cast<size_t>(m.t1_slot)] = QSA_INVALID_PHYS_ID;
        t1_free_slots_.push_back(m.t1_slot);
        m.t1_slot = -1;
        ++t1_eviction_epoch_;
    }
    if (m.t2_slot >= 0) {
        t2_slot_to_phys_[static_cast<size_t>(m.t2_slot)] = QSA_INVALID_PHYS_ID;
        t2_free_slots_.push_back(m.t2_slot);
        m.t2_slot = -1;
    }
    if (m.flags & QSA_BLK_FLAG_PINNED_FETCH) {
        fetch_pin_refcount_.erase(phys_id);
    }
    m.flags     = 0;
    m.hit_count = 0;
    m.last_step = 0;
    free_phys_ids_.push_back(phys_id);
}

void TieredKvCache::pin_fetch_phys(uint32_t pid) {
    if (pid >= phys_meta_.size()) return;
    ++fetch_pin_refcount_[pid];
    phys_meta_[pid].flags |= QSA_BLK_FLAG_PINNED_FETCH;
}

void TieredKvCache::unpin_fetch_phys(uint32_t pid) {
    auto it = fetch_pin_refcount_.find(pid);
    if (it != fetch_pin_refcount_.end()) {
        if (--(it->second) == 0) {
            fetch_pin_refcount_.erase(it);
            if (pid < phys_meta_.size()) {
                phys_meta_[pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_PINNED_FETCH);
            }
        }
    } else if (pid < phys_meta_.size()) {
        phys_meta_[pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_PINNED_FETCH);
    }
}

void TieredKvCache::unpin_layer_channel_unlocked(LayerSlotState& ls, uint32_t ch) {
    if (ch >= QSA_TIERED_PREFETCH_SLOTS) return;
    for (uint32_t pid : ls.pinned_fetch_phys[ch]) {
        unpin_fetch_phys(pid);
    }
    ls.pinned_fetch_phys[ch].clear();
}

bool TieredKvCache::check_layer_all_t1_unlocked(const LayerSlotState& ls) const noexcept {
    if (t1_capacity_blocks_ == 0) return ls.blk_to_phys.empty();
    if (ls.all_t1_valid) {
        if (ls.all_t1_value && ls.all_t1_evict_epoch == t1_eviction_epoch_) return true;
        if (!ls.all_t1_value && ls.all_t1_promo_epoch == t1_promotion_epoch_) return false;
    }
    bool all_in = true;
    for (uint32_t pid : ls.blk_to_phys) {
        if (pid == QSA_INVALID_PHYS_ID || pid >= phys_meta_.size() || phys_meta_[pid].t1_slot < 0) {
            all_in = false;
            break;
        }
    }
    ls.all_t1_valid       = true;
    ls.all_t1_value       = all_in;
    ls.all_t1_evict_epoch = t1_eviction_epoch_;
    ls.all_t1_promo_epoch = t1_promotion_epoch_;
    return all_in;
}

bool TieredKvCache::sync_idx_raw_dev_to_host_unlocked(LayerSlotState& ls, std::string& err) {
    if (!ls.gpu_idx_raw_dirty_dev) return true;
    if (cuda_ && cuda_->is_ready() && ls.d_tail_raw_k != 0 && ls.d_recent_raw_k != 0) {
        if (!cuda_->d2h(ls.tail_raw_k.data(), ls.d_tail_raw_k, ls.tail_raw_k.size() * sizeof(float)) ||
            !cuda_->d2h(ls.recent_raw_k.data(), ls.d_recent_raw_k, ls.recent_raw_k.size() * sizeof(float))) {
            err = "TieredKvCache: failed D2H sync of GPU indexer raw keys";
            return false;
        }
    }
    ls.gpu_idx_raw_dirty_dev = false;
    return true;
}

bool TieredKvCache::sync_idx_raw_host_to_dev_unlocked(LayerSlotState& ls, std::string& err) {
    if (!ls.gpu_idx_raw_dirty_host) return true;
    if (cuda_ && cuda_->is_ready() && ls.d_tail_raw_k != 0 && ls.d_recent_raw_k != 0) {
        if (!cuda_->h2d(ls.d_tail_raw_k, ls.tail_raw_k.data(), ls.tail_raw_k.size() * sizeof(float)) ||
            !cuda_->h2d(ls.d_recent_raw_k, ls.recent_raw_k.data(), ls.recent_raw_k.size() * sizeof(float))) {
            err = "TieredKvCache: failed H2D sync of host indexer raw keys to GPU";
            return false;
        }
    }
    ls.gpu_idx_raw_dirty_host = false;
    return true;
}

bool TieredKvCache::stage_block_h2d_async(CUdeviceptr_t dst, const QsaKvBlockFP16* src, CUstream_t stream) {
    // 1. If the current 8-block wave has in-progress slots on a different stream, seal it on its original
    //    stream and advance to the next wave so each wave's completion event strictly dominates one FIFO stream!
    if (blk_cur_pos_ > 0 && blk_wave_stream_[blk_cur_wave_] != stream) {
        if (blk_wave_ev_[blk_cur_wave_]) {
            cuda_->record_event(blk_wave_ev_[blk_cur_wave_], blk_wave_stream_[blk_cur_wave_]);
        }
        blk_wave_pending_[blk_cur_wave_] = true;
        blk_cur_wave_ = (blk_cur_wave_ + 1u) % BLK_STAGE_WAVES;
        blk_cur_pos_  = 0;
    }

    // 2. When entering a fresh wave, wait ONLY if this wave's prior epoch (56-64 blocks ago) is still pending!
    if (blk_cur_pos_ == 0) {
        if (blk_wave_pending_[blk_cur_wave_]) {
            if (blk_wave_ev_[blk_cur_wave_]) {
                cuda_->sync_event(blk_wave_ev_[blk_cur_wave_]);
            } else {
                cuda_->sync_stream(blk_wave_stream_[blk_cur_wave_]);
            }
            blk_wave_pending_[blk_cur_wave_] = false;
        }
        blk_wave_stream_[blk_cur_wave_] = stream;
    }

    // 3. Stage 8 KiB block into pre-allocated pinned ring slot and launch truly async H2D (ZERO sync!)
    const uint32_t slot = blk_cur_wave_ * BLK_STAGE_PER_WAVE + blk_cur_pos_;
    QsaKvBlockFP16* p_slot = &pinned_stage_->block_stage[slot];
    std::memcpy(p_slot, src, QSA_TIERED_BLOCK_BYTES);
    const bool ok = cuda_->h2d_async(dst, p_slot, QSA_TIERED_BLOCK_BYTES, stream);

    // 4. Advance wave cursor; record wave event when the 8th slot completes!
    ++blk_cur_pos_;
    if (blk_cur_pos_ >= BLK_STAGE_PER_WAVE) {
        if (blk_wave_ev_[blk_cur_wave_]) {
            cuda_->record_event(blk_wave_ev_[blk_cur_wave_], stream);
        }
        blk_wave_pending_[blk_cur_wave_] = true;
        blk_cur_wave_ = (blk_cur_wave_ + 1u) % BLK_STAGE_WAVES;
        blk_cur_pos_  = 0;
    }
    return ok;
}

bool TieredKvCache::upload_single_indexer_key_async(CUdeviceptr_t dst, const uint16_t* pooled_f16_128) {
    if (!cuda_ || !cuda_->is_ready()) return false;
    if (!pinned_stage_) {
        return cuda_->h2d(dst, pooled_f16_128, QSA_TIERED_INDEXER_BYTES);
    }
    if (idx_cur_pos_ == 0 && idx_wave_pending_[idx_cur_wave_]) {
        if (idx_wave_ev_[idx_cur_wave_]) {
            cuda_->sync_event(idx_wave_ev_[idx_cur_wave_]);
        } else {
            cuda_->sync();
        }
        idx_wave_pending_[idx_cur_wave_] = false;
    }
    const uint32_t slot = idx_cur_wave_ * IDX_RING_PER_WAVE + idx_cur_pos_;
    uint16_t* p_slot = pinned_stage_->idx_key_ring[slot];
    std::memcpy(p_slot, pooled_f16_128, QSA_TIERED_INDEXER_BYTES);

    CUstream_t comp_s = cuda_->compute_stream();
    const bool ok = cuda_->h2d_async(dst, p_slot, QSA_TIERED_INDEXER_BYTES, comp_s);

    ++idx_cur_pos_;
    if (idx_cur_pos_ >= IDX_RING_PER_WAVE) {
        if (idx_wave_ev_[idx_cur_wave_]) {
            cuda_->record_event(idx_wave_ev_[idx_cur_wave_], comp_s);
        }
        idx_wave_pending_[idx_cur_wave_] = true;
        idx_cur_wave_ = (idx_cur_wave_ + 1u) % IDX_RING_WAVES;
        idx_cur_pos_  = 0;
    }
    return ok;
}

bool TieredKvCache::copy_block_h2d(int32_t t1_slot, const QsaKvBlockFP16* src,
                                   bool overlap_copy_stream, bool src_is_pinned, uint32_t ch) {
    if (t1_slot < 0 || static_cast<uint32_t>(t1_slot) >= t1_capacity_blocks_) return false;
    const uint32_t c = (ch < QSA_TIERED_PREFETCH_SLOTS) ? ch : 0u;
    if (cuda_ && cuda_->is_ready() && d_t1_pool_ != 0) {
        const CUdeviceptr_t dst = d_t1_pool_ + static_cast<uint64_t>(t1_slot) * QSA_TIERED_BLOCK_BYTES;
        CUstream_t copy_s = cuda_->copy_stream();
        CUstream_t comp_s = cuda_->compute_stream();

        // Fast path 1: True async copy_stream H2D directly from caller-verified pinned buffer (e.g. DMA ring)
        if (overlap_copy_stream && src_is_pinned && copy_s) {
            const bool ok = cuda_->h2d_async(dst, src, QSA_TIERED_BLOCK_BYTES, copy_s);
            if (ok) copy_work_unrecorded_[c] = true;
            return ok;
        }

        // Fast path 2: Zero-sync pipelined 6-wave pinned block_stage[192] H2D on target stream!
        // Routes overlap_copy_stream -> copy_stream (e.g. T2->T1 prefill/decode when kv_nvme_path is empty!),
        // and non-overlap writes -> compute_stream (strictly FIFO-ordered before subsequent QSA kernels!).
        if (pinned_stage_) {
            if (overlap_copy_stream && copy_s) {
                const bool ok = stage_block_h2d_async(dst, src, copy_s);
                if (ok) copy_work_unrecorded_[c] = true;
                return ok;
            }
            order_compute_after_all_copy_events();
            return stage_block_h2d_async(dst, src, comp_s);
        }

        // Fallback (only if pinned_stage_ was somehow absent): synchronous compute_stream H2D
        order_compute_after_all_copy_events();
        return cuda_->h2d(dst, src, QSA_TIERED_BLOCK_BYTES);
    }
    if (sim_vram_active_) {
        std::memcpy(&sim_vram_pool_[static_cast<size_t>(t1_slot)], src, QSA_TIERED_BLOCK_BYTES);
        return true;
    }
    return false;
}

bool TieredKvCache::copy_block_d2h(QsaKvBlockFP16* dst, int32_t t1_slot) {
    if (t1_slot < 0 || static_cast<uint32_t>(t1_slot) >= t1_capacity_blocks_) return false;
    if (cuda_ && cuda_->is_ready() && d_t1_pool_ != 0) {
        wait_all_copy_dma_complete();
        if (cuda_->copy_stream()) cuda_->sync_copy();
        const CUdeviceptr_t src = d_t1_pool_ + static_cast<uint64_t>(t1_slot) * QSA_TIERED_BLOCK_BYTES;
        return cuda_->d2h(dst, src, QSA_TIERED_BLOCK_BYTES);
    }
    if (sim_vram_active_) {
        std::memcpy(dst, &sim_vram_pool_[static_cast<size_t>(t1_slot)], QSA_TIERED_BLOCK_BYTES);
        return true;
    }
    return false;
}

bool TieredKvCache::copy_token_h2d_compute(int32_t t1_slot, uint32_t sub,
                                           const uint16_t* k512, const uint16_t* v512) {
    if (t1_slot < 0 || static_cast<uint32_t>(t1_slot) >= t1_capacity_blocks_) return false;
    const size_t k_off  = static_cast<size_t>(sub) * QSA_TIERED_KV_ELEMS_TOK * sizeof(uint16_t);
    const size_t v_off  = 4096u + k_off;
    const size_t nbytes = QSA_TIERED_KV_ELEMS_TOK * sizeof(uint16_t); // 1,024 B
    if (cuda_ && cuda_->is_ready() && d_t1_pool_ != 0) {
        CUstream_t comp_s = cuda_->compute_stream();
        order_compute_after_all_copy_events();
        const CUdeviceptr_t base = d_t1_pool_ + static_cast<uint64_t>(t1_slot) * QSA_TIERED_BLOCK_BYTES;
        if (pinned_stage_) {
            // Zero-sync 64-slot (8 waves x 8 slots) pinned decode ring strictly on compute_stream!
            if (tok_cur_pos_ == 0 && tok_wave_pending_[tok_cur_wave_]) {
                if (tok_wave_ev_[tok_cur_wave_]) {
                    cuda_->sync_event(tok_wave_ev_[tok_cur_wave_]);
                } else {
                    cuda_->sync();
                }
                tok_wave_pending_[tok_cur_wave_] = false;
            }
            const uint32_t slot = tok_cur_wave_ * DECODE_TOK_PER_WAVE + tok_cur_pos_;
            uint16_t* ks = pinned_stage_->k_tok_ring[slot];
            uint16_t* vs = pinned_stage_->v_tok_ring[slot];
            std::memcpy(ks, k512, nbytes);
            std::memcpy(vs, v512, nbytes);

            const bool ok = cuda_->h2d_async(base + k_off, ks, nbytes, comp_s) &&
                            cuda_->h2d_async(base + v_off, vs, nbytes, comp_s);

            ++tok_cur_pos_;
            if (tok_cur_pos_ >= DECODE_TOK_PER_WAVE) {
                if (tok_wave_ev_[tok_cur_wave_]) {
                    cuda_->record_event(tok_wave_ev_[tok_cur_wave_], comp_s);
                }
                tok_wave_pending_[tok_cur_wave_] = true;
                tok_cur_wave_ = (tok_cur_wave_ + 1u) % DECODE_TOK_WAVES;
                tok_cur_pos_  = 0;
            }
            return ok;
        }
        return cuda_->h2d(base + k_off, k512, nbytes) &&
               cuda_->h2d(base + v_off, v512, nbytes);
    }
    if (sim_vram_active_) {
        auto& blk = sim_vram_pool_[static_cast<size_t>(t1_slot)];
        std::memcpy(blk.k_tok(sub), k512, nbytes);
        std::memcpy(blk.v_tok(sub), v512, nbytes);
        return true;
    }
    return false;
}

int32_t TieredKvCache::alloc_t1_slot(std::string& err) {
    if (t1_capacity_blocks_ == 0) return -1;
    if (!t1_free_slots_.empty()) {
        const int32_t sl = t1_free_slots_.back();
        t1_free_slots_.pop_back();
        return sl;
    }

    // Clock-Pro / LRU-K scan-resistant victim selection skipping pinned blocks
    constexpr uint8_t PIN_MASK = QSA_BLK_FLAG_PINNED_SINK | QSA_BLK_FLAG_PINNED_RECENT |
                                 QSA_BLK_FLAG_PINNED_FETCH | QSA_BLK_FLAG_INFLIGHT_IO;
    int32_t victim_slot = -1;
    // Pass 1-3: Clock-Pro frequency-weighted second-chance sweep
    for (uint32_t pass = 0; pass < 3 && victim_slot < 0; ++pass) {
        for (uint32_t scanned = 0; scanned < t1_capacity_blocks_; ++scanned) {
            const uint32_t slot = t1_clock_hand_;
            t1_clock_hand_ = (t1_clock_hand_ + 1u) % t1_capacity_blocks_;
            const uint32_t pid = t1_slot_to_phys_[slot];
            if (pid == QSA_INVALID_PHYS_ID) {
                return static_cast<int32_t>(slot);
            }
            auto& m = phys_meta_[pid];
            if (m.flags & PIN_MASK) continue;
            if (pass == 0 && ((m.flags & QSA_BLK_FLAG_CLOCK_REF) || m.hit_count > 1)) {
                m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_CLOCK_REF);
                m.hit_count >>= 1;
                continue;
            }
            if (pass == 1 && (m.flags & QSA_BLK_FLAG_CLOCK_REF)) {
                m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_CLOCK_REF);
                continue;
            }
            victim_slot = static_cast<int32_t>(slot);
            break;
        }
    }

    // Fallback: if all slots had PINNED_RECENT/SINK, allow evicting non-fetch/non-inflight oldest block
    if (victim_slot < 0) {
        constexpr uint8_t HARD_PIN = QSA_BLK_FLAG_PINNED_FETCH | QSA_BLK_FLAG_INFLIGHT_IO;
        uint32_t best_step = UINT32_MAX;
        for (uint32_t slot = 0; slot < t1_capacity_blocks_; ++slot) {
            const uint32_t pid = t1_slot_to_phys_[slot];
            if (pid == QSA_INVALID_PHYS_ID) return static_cast<int32_t>(slot);
            const auto& m = phys_meta_[pid];
            if (m.flags & HARD_PIN) continue;
            if (m.last_step < best_step) {
                best_step   = m.last_step;
                victim_slot = static_cast<int32_t>(slot);
            }
        }
    }

    if (victim_slot < 0) {
        err = "TieredKvCache: Tier-1 VRAM pool exhausted (all slots hard-pinned)";
        return -1;
    }

    const uint32_t old_pid = t1_slot_to_phys_[static_cast<size_t>(victim_slot)];
    auto& om = phys_meta_[old_pid];
    // Preserve dirty data if old_pid does NOT have a clean copy in Tier 2 or Tier 3!
    const bool safe_elsewhere = (om.t2_slot >= 0) ||
                                ((om.flags & QSA_BLK_FLAG_ON_NVME) && !(om.flags & QSA_BLK_FLAG_DIRTY_NVME));
    if (safe_elsewhere) {
        stats_.t1_evictions_zero_copy += 1;
    } else {
        if (t2_capacity_blocks_ > 0) {
            const int32_t t2_sl = alloc_t2_slot(err);
            if (t2_sl < 0) return -1;
            if (!copy_block_d2h(t2_block_ptr(t2_sl), victim_slot)) {
                err = "TieredKvCache: D2H copy failed during Tier-1 eviction";
                return -1;
            }
            om.t2_slot = t2_sl;
            t2_slot_to_phys_[static_cast<size_t>(t2_sl)] = old_pid;
            stats_.t1_evictions_d2h += 1;
        } else if (nvme_enabled_ && write_bounce_buf_) {
            QsaKvBlockFP16 tmp{};
            if (!copy_block_d2h(&tmp, victim_slot)) {
                err = "TieredKvCache: D2H copy failed during Tier-1 -> NVMe spill";
                return -1;
            }
            std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> one{{old_pid, &tmp}};
            if (!nvme_write_batch_iocp(one, 1, err)) return -1;
            om.flags |= QSA_BLK_FLAG_ON_NVME;
            om.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
            stats_.t1_evictions_d2h += 1;
        } else {
            err = "TieredKvCache: cannot evict dirty Tier-1 block with no Tier-2 or Tier-3 backing";
            return -1;
        }
    }

    om.t1_slot = -1;
    t1_slot_to_phys_[static_cast<size_t>(victim_slot)] = QSA_INVALID_PHYS_ID;
    ++t1_eviction_epoch_;
    return victim_slot;
}

int32_t TieredKvCache::alloc_t2_slot(std::string& err, int32_t max_allowed_slot) {
    if (t2_capacity_blocks_ == 0) return -1;
    const uint32_t limit = (max_allowed_slot > 0 && static_cast<uint32_t>(max_allowed_slot) <= t2_capacity_blocks_)
                               ? static_cast<uint32_t>(max_allowed_slot)
                               : t2_capacity_blocks_;

    // Pop a free slot strictly < limit
    while (!t2_free_slots_.empty()) {
        const int32_t sl = t2_free_slots_.back();
        if (static_cast<uint32_t>(sl) < limit) {
            t2_free_slots_.pop_back();
            return sl;
        }
        // Only scan from end if limit < t2_capacity_blocks_ (coupled shrink relocation)
        break;
    }
    if (limit < t2_capacity_blocks_) {
        for (size_t i = 0; i < t2_free_slots_.size(); ++i) {
            if (static_cast<uint32_t>(t2_free_slots_[i]) < limit) {
                const int32_t sl = t2_free_slots_[i];
                t2_free_slots_[i] = t2_free_slots_.back();
                t2_free_slots_.pop_back();
                return sl;
            }
        }
    }

    // Clock-Pro eviction in Tier 2 [0..limit-1]
    constexpr uint8_t HARD_PIN = QSA_BLK_FLAG_PINNED_FETCH | QSA_BLK_FLAG_INFLIGHT_IO;
    int32_t victim_slot = -1;
    for (uint32_t pass = 0; pass < 4 && victim_slot < 0; ++pass) {
        for (uint32_t scanned = 0; scanned < limit; ++scanned) {
            const uint32_t slot = t2_clock_hand_ % limit;
            t2_clock_hand_ = (slot + 1u) % limit;
            const uint32_t pid = t2_slot_to_phys_[slot];
            if (pid == QSA_INVALID_PHYS_ID) return static_cast<int32_t>(slot);
            auto& m = phys_meta_[pid];
            if (m.flags & HARD_PIN) continue;
            // Prefer evicting sealed clean blocks before sealed dirty blocks before unsealed/recent blocks
            if (pass == 0) {
                if ((m.flags & (QSA_BLK_FLAG_PINNED_SINK | QSA_BLK_FLAG_PINNED_RECENT)) ||
                    !(m.flags & QSA_BLK_FLAG_SEALED)) {
                    continue;
                }
                if (m.flags & QSA_BLK_FLAG_CLOCK_REF) {
                    m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_CLOCK_REF);
                    continue;
                }
            } else if (pass == 1) {
                if ((m.flags & (QSA_BLK_FLAG_PINNED_SINK | QSA_BLK_FLAG_PINNED_RECENT)) ||
                    !(m.flags & QSA_BLK_FLAG_SEALED)) {
                    continue;
                }
            } else if (pass == 2) {
                if (!(m.flags & QSA_BLK_FLAG_SEALED)) continue;
            }
            victim_slot = static_cast<int32_t>(slot);
            break;
        }
    }

    // Fallback pass: if every T2 slot is PINNED_FETCH (e.g. prefill gather n_req > t2_cap after coupled shrink),
    // safely evict a redundant T2 copy that is ALREADY resident in Tier-1 VRAM and clean on Tier-3 NVMe (0 writes!).
    if (victim_slot < 0) {
        for (uint32_t scanned = 0; scanned < limit; ++scanned) {
            const uint32_t slot = t2_clock_hand_ % limit;
            t2_clock_hand_ = (slot + 1u) % limit;
            const uint32_t pid = t2_slot_to_phys_[slot];
            if (pid == QSA_INVALID_PHYS_ID) return static_cast<int32_t>(slot);
            const auto& m = phys_meta_[pid];
            if (m.flags & QSA_BLK_FLAG_INFLIGHT_IO) continue;
            if (m.t1_slot >= 0 && (m.flags & QSA_BLK_FLAG_ON_NVME) && !(m.flags & QSA_BLK_FLAG_DIRTY_NVME)) {
                victim_slot = static_cast<int32_t>(slot);
                break;
            }
        }
    }

    if (victim_slot < 0) {
        err = "TieredKvCache: Tier-2 RAM pool exhausted (all slots hard-pinned)";
        return -1;
    }

    const uint32_t old_pid = t2_slot_to_phys_[static_cast<size_t>(victim_slot)];
    auto& om = phys_meta_[old_pid];
    const bool already_clean_nvme = (om.flags & QSA_BLK_FLAG_ON_NVME) && !(om.flags & QSA_BLK_FLAG_DIRTY_NVME);

    if (already_clean_nvme) {
        // Sealed immutable block already on NVMe -> ZERO disk writes!
        stats_.t2_evictions_zero_write += 1;
    } else {
        if (!nvme_enabled_) {
            err = "TieredKvCache: Tier-2 RAM capacity exceeded and Tier-3 NVMe path not configured";
            return -1;
        }
        // Amortized batch flush: gather victim + up to (decode_qd - 1) additional dirty sealed blocks
        // so one LBA-sorted IOCP QD=16 write cleans 16 blocks at once (next 15 evictions are 0-write!).
        const uint32_t batch_cap = std::clamp<uint32_t>(tk_cfg_.decode_iocp_qd, 1u, QSA_TIERED_MAX_IOCP_QD);
        std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> flush_jobs;
        flush_jobs.reserve(batch_cap);
        flush_jobs.emplace_back(old_pid, t2_block_ptr(victim_slot));

        for (uint32_t scan = 0; scan < limit && flush_jobs.size() < batch_cap; ++scan) {
            const uint32_t s = (static_cast<uint32_t>(victim_slot) + 1u + scan) % limit;
            if (static_cast<int32_t>(s) == victim_slot) break;
            const uint32_t pid = t2_slot_to_phys_[s];
            if (pid == QSA_INVALID_PHYS_ID) continue;
            const auto& pm = phys_meta_[pid];
            if ((pm.flags & QSA_BLK_FLAG_SEALED) &&
                (pm.flags & QSA_BLK_FLAG_DIRTY_NVME) &&
                !(pm.flags & HARD_PIN)) {
                flush_jobs.emplace_back(pid, t2_block_ptr(static_cast<int32_t>(s)));
            }
        }

        // LBA sort for NVMe write queue locality
        std::sort(flush_jobs.begin(), flush_jobs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        if (!nvme_write_batch_iocp(flush_jobs, batch_cap, err)) return -1;
        for (const auto& jb : flush_jobs) {
            auto& pm = phys_meta_[jb.first];
            pm.flags |= QSA_BLK_FLAG_ON_NVME;
            pm.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
        }
        stats_.t2_evictions_flushed += 1;
    }

    om.t2_slot = -1;
    t2_slot_to_phys_[static_cast<size_t>(victim_slot)] = QSA_INVALID_PHYS_ID;
    return victim_slot;
}

bool TieredKvCache::ensure_phys_in_t2(uint32_t phys_id, bool load_from_t3_or_t1, std::string& err) {
    auto& m = phys_meta_[phys_id];
    if (m.t2_slot >= 0) {
        m.flags |= QSA_BLK_FLAG_CLOCK_REF;
        return true;
    }
    if (t2_capacity_blocks_ == 0) return false;

    const int32_t sl = alloc_t2_slot(err);
    if (sl < 0) return false;

    QsaKvBlockFP16* dst = t2_block_ptr(sl);
    if (load_from_t3_or_t1) {
        if (m.t1_slot >= 0) {
            if (!copy_block_d2h(dst, m.t1_slot)) {
                t2_free_slots_.push_back(sl);
                err = "TieredKvCache: D2H load failed in ensure_phys_in_t2";
                return false;
            }
        } else if (m.flags & QSA_BLK_FLAG_ON_NVME) {
            if (!nvme_read_single_sync(phys_id, dst, err)) {
                t2_free_slots_.push_back(sl);
                return false;
            }
        } else {
            std::memset(dst, 0, QSA_TIERED_BLOCK_BYTES);
        }
    } else {
        std::memset(dst, 0, QSA_TIERED_BLOCK_BYTES);
    }

    m.t2_slot = sl;
    m.flags |= QSA_BLK_FLAG_CLOCK_REF;
    t2_slot_to_phys_[static_cast<size_t>(sl)] = phys_id;
    return true;
}

bool TieredKvCache::ensure_phys_in_t1(uint32_t phys_id, const QsaKvBlockFP16* host_src, std::string& err,
                                      bool overlap_copy_stream, bool src_is_pinned, uint32_t ch) {
    if (t1_capacity_blocks_ == 0) return true;
    auto& m = phys_meta_[phys_id];
    if (m.t1_slot >= 0) {
        m.flags |= QSA_BLK_FLAG_CLOCK_REF;
        return true;
    }
    const int32_t sl = alloc_t1_slot(err);
    if (sl < 0) return false;
    if (!copy_block_h2d(sl, host_src, overlap_copy_stream, src_is_pinned, ch)) {
        t1_free_slots_.push_back(sl);
        err = "TieredKvCache: H2D upload failed in ensure_phys_in_t1";
        return false;
    }
    m.t1_slot = sl;
    m.flags |= QSA_BLK_FLAG_CLOCK_REF;
    t1_slot_to_phys_[static_cast<size_t>(sl)] = phys_id;
    ++t1_promotion_epoch_;
    return true;
}

bool TieredKvCache::cow_block_if_shared(LayerSlotState& ls, uint32_t logical_blk, std::string& err) {
    if (logical_blk >= ls.blk_to_phys.size()) return true;
    const uint32_t old_pid = ls.blk_to_phys[logical_blk];
    if (old_pid == QSA_INVALID_PHYS_ID) return true;
    if (phys_meta_[old_pid].refcount <= 1) return true;

    // Copy-on-Write: read old block contents, allocate private physical block, decrement shared refcount
    QsaKvBlockFP16 tmp{};
    const auto& om = phys_meta_[old_pid];
    if (om.t2_slot >= 0) {
        std::memcpy(&tmp, t2_block_ptr(om.t2_slot), QSA_TIERED_BLOCK_BYTES);
    } else if (om.t1_slot >= 0) {
        if (!copy_block_d2h(&tmp, om.t1_slot)) {
            err = "TieredKvCache: CoW D2H copy failed";
            return false;
        }
    } else if (om.flags & QSA_BLK_FLAG_ON_NVME) {
        if (!nvme_read_single_sync(old_pid, &tmp, err)) return false;
    }

    const uint32_t new_pid = alloc_phys_block();
    auto& nm = phys_meta_[new_pid];
    nm.flags = static_cast<uint8_t>((om.flags & (QSA_BLK_FLAG_PINNED_SINK | QSA_BLK_FLAG_PINNED_RECENT | QSA_BLK_FLAG_SEALED)) |
                                    QSA_BLK_FLAG_DIRTY_NVME);
    if (t2_capacity_blocks_ > 0) {
        if (!ensure_phys_in_t2(new_pid, false, err)) {
            release_phys_block(new_pid);
            return false;
        }
        std::memcpy(t2_block_ptr(nm.t2_slot), &tmp, QSA_TIERED_BLOCK_BYTES);
    } else if (t1_capacity_blocks_ > 0) {
        if (!ensure_phys_in_t1(new_pid, &tmp, err)) {
            release_phys_block(new_pid);
            return false;
        }
    } else if (nvme_enabled_) {
        std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> one{{new_pid, &tmp}};
        if (!nvme_write_batch_iocp(one, 1, err)) {
            release_phys_block(new_pid);
            return false;
        }
        nm.flags |= QSA_BLK_FLAG_ON_NVME;
        nm.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
    }

    ls.blk_to_phys[logical_blk] = new_pid;
    release_phys_block(old_pid);
    return true;
}

// ============================================================================
// Tier-3 NVMe Direct-IO + Win32 IOCP Sliding-Window Engine
// ============================================================================

bool TieredKvCache::nvme_write_batch_iocp(const std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>>& jobs,
                                          uint32_t qd, std::string& err) {
    if (jobs.empty()) return true;
    if (!nvme_enabled_ || !write_bounce_buf_) {
        err = "TieredKvCache: Tier-3 NVMe store not open for write";
        return false;
    }
    // If an overlapped foreground IOCP read is still in flight on win_iocp_handle_, drain it first so
    // win_io_slots_ & win_iocp_handle_ never mix concurrent read/write completions!
    // (Background prefill pump uses its own dedicated win_bg_iocp_handle_ -> runs concurrently without stalling!)
    if (!draining_fetch_) {
        for (uint32_t c = 0; c < QSA_TIERED_PREFETCH_SLOTS; ++c) {
            if (pending_fetch_[c].active && !pending_fetch_[c].bg_submitted &&
                pending_fetch_[c].completed_count < pending_fetch_[c].req_t3_miss_indices.size()) {
                if (!drain_fetch_iocp_reads(c, err)) return false;
            }
        }
    }

    const uint32_t eff_qd = std::clamp<uint32_t>(qd, 1u, QSA_TIERED_MAX_IOCP_QD);

#ifdef _WIN32
    auto* ops = static_cast<WinKvIoOp*>(win_io_slots_);
    HANDLE hf   = static_cast<HANDLE>(win_file_handle_);
    HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);

    std::vector<uint32_t> free_ops;
    free_ops.reserve(eff_qd);
    for (uint32_t i = eff_qd; i > 0; --i) free_ops.push_back(i - 1u);

    size_t next_idx = 0;
    size_t inflight = 0;
    size_t done     = 0;
    const size_t total = jobs.size();

    while (done < total) {
        while (inflight < eff_qd && next_idx < total) {
            const uint32_t op_i = free_ops.back();
            free_ops.pop_back();
            auto& op = ops[op_i];
            std::memset(&op.ov, 0, sizeof(OVERLAPPED));

            const uint32_t pid = jobs[next_idx].first;
            const uint64_t off = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
            op.ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            op.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            op.slot_idx       = op_i;
            op.ring_idx       = op_i;
            op.miss_idx       = next_idx;
            op.phys_id        = pid;
            op.expected_bytes = static_cast<DWORD>(QSA_TIERED_BLOCK_BYTES);

            // Stage into dedicated 4 KiB-aligned write bounce slot (never clobbers pinned DMA read ring!)
            uint8_t* dst_buf = write_bounce_buf_ + static_cast<size_t>(op.slot_idx) * QSA_TIERED_BLOCK_BYTES;
            std::memcpy(dst_buf, jobs[next_idx].second, QSA_TIERED_BLOCK_BYTES);

            const BOOL ok = WriteFile(hf, dst_buf, op.expected_bytes, nullptr, &op.ov);
            if (!ok) {
                const DWORD gle = GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    err = "Tier-3 IOCP WriteFile failed at offset " + std::to_string(off) +
                          " (GetLastError=" + std::to_string(gle) + ")";
                    // Drain any already in-flight writes before returning
                    while (inflight > 0) {
                        DWORD xfer = 0; ULONG_PTR key = 0; LPOVERLAPPED lov = nullptr;
                        GetQueuedCompletionStatus(iocp, &xfer, &key, &lov, INFINITE);
                        --inflight;
                    }
                    return false;
                }
            }
            ++inflight;
            ++next_idx;
        }

        DWORD xfer = 0;
        ULONG_PTR comp_key = 0;
        LPOVERLAPPED lp_ov = nullptr;
        const BOOL gok = GetQueuedCompletionStatus(iocp, &xfer, &comp_key, &lp_ov, INFINITE);
        if (!lp_ov) {
            err = "Tier-3 IOCP Write GetQueuedCompletionStatus returned null OVERLAPPED (GetLastError=" +
                  std::to_string(GetLastError()) + ")";
            return false;
        }
        auto* op = reinterpret_cast<WinKvIoOp*>(lp_ov);
        --inflight;
        free_ops.push_back(op->slot_idx);

        if (!gok || xfer != op->expected_bytes) {
            err = "Tier-3 IOCP Write completion error for phys_id=" + std::to_string(op->phys_id) +
                  " (got=" + std::to_string(xfer) + ", GetLastError=" + std::to_string(GetLastError()) + ")";
            while (inflight > 0) {
                DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                --inflight;
            }
            return false;
        }
        stats_.nvme_writes        += 1;
        stats_.nvme_bytes_written += QSA_TIERED_BLOCK_BYTES;
        ++done;
    }
#else
    (void)eff_qd;
    for (const auto& jb : jobs) {
        const uint64_t off = static_cast<uint64_t>(jb.first) * QSA_TIERED_BLOCK_BYTES;
        std::memcpy(write_bounce_buf_, jb.second, QSA_TIERED_BLOCK_BYTES);
        const ssize_t w = ::pwrite(posix_fd_, write_bounce_buf_, QSA_TIERED_BLOCK_BYTES, static_cast<off_t>(off));
        if (w != static_cast<ssize_t>(QSA_TIERED_BLOCK_BYTES)) {
            err = "Tier-3 POSIX pwrite failed at phys_id=" + std::to_string(jb.first);
            return false;
        }
        stats_.nvme_writes        += 1;
        stats_.nvme_bytes_written += QSA_TIERED_BLOCK_BYTES;
    }
#endif
    return true;
}

bool TieredKvCache::nvme_read_single_sync(uint32_t phys_id, QsaKvBlockFP16* dst, std::string& err) {
    if (!nvme_enabled_ || !write_bounce_buf_) {
        err = "TieredKvCache: Tier-3 NVMe store not open for read";
        return false;
    }
    if (!draining_fetch_) {
        for (uint32_t c = 0; c < QSA_TIERED_PREFETCH_SLOTS; ++c) {
            if (pending_fetch_[c].active && !pending_fetch_[c].bg_submitted &&
                pending_fetch_[c].completed_count < pending_fetch_[c].req_t3_miss_indices.size()) {
                if (!drain_fetch_iocp_reads(c, err)) return false;
            }
        }
    }
    const uint64_t off = static_cast<uint64_t>(phys_id) * QSA_TIERED_BLOCK_BYTES;
#ifdef _WIN32
    auto* ops   = static_cast<WinKvIoOp*>(win_io_slots_);
    auto& op    = ops[0];
    HANDLE hf   = static_cast<HANDLE>(win_file_handle_);
    HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);
    std::memset(&op.ov, 0, sizeof(OVERLAPPED));
    op.ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
    op.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
    op.expected_bytes = static_cast<DWORD>(QSA_TIERED_BLOCK_BYTES);

    const BOOL ok = ReadFile(hf, write_bounce_buf_, op.expected_bytes, nullptr, &op.ov);
    if (!ok && GetLastError() != ERROR_IO_PENDING) {
        err = "Tier-3 IOCP single ReadFile failed (GetLastError=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    DWORD xfer = 0;
    ULONG_PTR key = 0;
    LPOVERLAPPED lp_ov = nullptr;
    const BOOL gok = GetQueuedCompletionStatus(iocp, &xfer, &key, &lp_ov, INFINITE);
    if (!gok || !lp_ov || xfer != op.expected_bytes) {
        err = "Tier-3 IOCP single Read completion failed (GetLastError=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    std::memcpy(dst, write_bounce_buf_, QSA_TIERED_BLOCK_BYTES);
#else
    const ssize_t r = ::pread(posix_fd_, write_bounce_buf_, QSA_TIERED_BLOCK_BYTES, static_cast<off_t>(off));
    if (r != static_cast<ssize_t>(QSA_TIERED_BLOCK_BYTES)) {
        err = "Tier-3 POSIX pread failed at phys_id=" + std::to_string(phys_id);
        return false;
    }
    std::memcpy(dst, write_bounce_buf_, QSA_TIERED_BLOCK_BYTES);
#endif
    stats_.nvme_reads      += 1;
    stats_.nvme_bytes_read += QSA_TIERED_BLOCK_BYTES;
    return true;
}

bool TieredKvCache::submit_fetch_iocp_reads(uint32_t ch, std::string& err, bool use_bg_pump) {
    if (ch >= QSA_TIERED_PREFETCH_SLOTS) {
        err = "submit_fetch_iocp_reads: invalid prefetch channel";
        return false;
    }
    auto& pf = pending_fetch_[ch];
    if (pf.req_t3_miss_indices.empty()) return true;
    if (!nvme_enabled_ || !dma_ring_base_ || ch_ring_blocks_ == 0) {
        err = "TieredKvCache: Tier-3 NVMe store not open for async fetch";
        return false;
    }

    const uint32_t ring_base_blk = ch * ch_ring_blocks_;
    uint8_t* const ch_ring_ptr =
        dma_ring_base_ + static_cast<size_t>(ring_base_blk) * QSA_TIERED_BLOCK_BYTES;
    const uint32_t read_ring_cap = (ch_ring_blocks_ > pf.t2_stage_cursor)
                                       ? (ch_ring_blocks_ - pf.t2_stage_cursor)
                                       : ch_ring_blocks_;
    const uint32_t eff_qd = std::clamp<uint32_t>(
        pf.qd, 1u, std::min<uint32_t>(QSA_TIERED_MAX_IOCP_QD, read_ring_cap));
    const size_t n_misses = pf.req_t3_miss_indices.size();

    // True asynchronous background prefill pump: hands Wave 0 (up to read_ring_cap = 1,024 blocks = 8 MiB!)
    // to io_pump_thread_ (dedicated win_bg_iocp_handle_ / thread-safe pread) so ALL QD=64 NVMe reads
    // stream in 100% parallel with GPU tc2q Flash-GQA on the sibling mini-batch!
    if (use_bg_pump && io_pump_thread_.joinable()) {
        wait_bg_job(ch);
        const size_t wave0 = std::min<size_t>(n_misses, read_ring_cap);
        {
            std::lock_guard<std::mutex> blk(bg_mu_);
            auto& job = bg_job_[ch];
            job.ok            = true;
            job.err.clear();
            job.n_read        = 0;
            job.loaded.clear();
            job.qd            = eff_qd;
            job.ring_base_blk = ring_base_blk;
            job.read_ring_cap = read_ring_cap;
            job.pids.resize(wave0);
            for (size_t i = 0; i < wave0; ++i) {
                const size_t req_pos = pf.req_t3_miss_indices[i];
                job.pids[i]          = pf.req_phys_ids[req_pos];
                pf.miss_ring_slot[i] = static_cast<int32_t>(ring_base_blk + static_cast<uint32_t>(i % read_ring_cap));
            }
            job.done   = false;
            job.queued = true;
        }
        pf.bg_submitted   = true;
        pf.bg_wave0_count = wave0;
        stats_.bg_prefetch_batches += 1;
        stats_.bg_prefetch_blocks  += wave0;
        bg_cv_.notify_one();
        return true;
    }

#ifdef _WIN32
    // Foreground single-thread low-latency decode path (zero thread wakeup -> 0 interference with het_pool!)
    auto* ops = static_cast<WinKvIoOp*>(win_io_slots_);
    HANDLE hf = static_cast<HANDLE>(win_file_handle_);

    // Issue initial QD wave immediately (runs concurrently with attn_q/k/v + QK-Norm + IMRoPE!)
    const size_t initial_wave = std::min<size_t>(n_misses, eff_qd);
    for (size_t i = 0; i < initial_wave; ++i) {
        const size_t req_pos = pf.req_t3_miss_indices[i];
        const uint32_t pid   = pf.req_phys_ids[req_pos];
        const uint64_t off   = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
        const uint32_t local_rslot = static_cast<uint32_t>(i % read_ring_cap);
        pf.miss_ring_slot[i] = static_cast<int32_t>(ring_base_blk + local_rslot);

        auto& op = ops[i];
        std::memset(&op.ov, 0, sizeof(OVERLAPPED));
        op.ov.Offset      = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        op.ov.OffsetHigh  = static_cast<DWORD>(off >> 32);
        op.slot_idx       = static_cast<uint32_t>(i);
        op.ring_idx       = local_rslot;
        op.miss_idx       = i;
        op.phys_id        = pid;
        op.expected_bytes = static_cast<DWORD>(QSA_TIERED_BLOCK_BYTES);

        uint8_t* dst_buf = ch_ring_ptr + static_cast<size_t>(local_rslot) * QSA_TIERED_BLOCK_BYTES;
        const BOOL ok = ReadFile(hf, dst_buf, op.expected_bytes, nullptr, &op.ov);
        if (!ok) {
            const DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                err = "Tier-3 IOCP async ReadFile failed for phys_id=" + std::to_string(pid) +
                      " (GetLastError=" + std::to_string(gle) + ")";
                HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);
                while (pf.inflight_count > 0) {
                    DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                    GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                    pf.inflight_count -= 1;
                }
                return false;
            }
        }
        pf.inflight_count  += 1;
        pf.next_submit_idx += 1;
    }
#else
    (void)ch_ring_ptr;
    (void)eff_qd;
    (void)n_misses;
    // POSIX non-bg fallback executes LBA-sorted preads cleanly in drain_fetch_iocp_reads()
#endif
    return true;
}

bool TieredKvCache::drain_fetch_iocp_reads(uint32_t ch, std::string& err) {
    if (ch >= QSA_TIERED_PREFETCH_SLOTS) {
        err = "drain_fetch_iocp_reads: invalid prefetch channel";
        return false;
    }
    auto& pf = pending_fetch_[ch];
    const size_t n_misses = pf.req_t3_miss_indices.size();
    if (n_misses == 0 || (pf.completed_count >= n_misses && !pf.bg_submitted)) return true;

    draining_fetch_ = true;
    struct DrainGuard {
        bool& flag;
        ~DrainGuard() { flag = false; }
    } dg{draining_fetch_};

    const uint32_t ring_base_blk = ch * ch_ring_blocks_;
    uint8_t* const ch_ring_ptr =
        dma_ring_base_ + static_cast<size_t>(ring_base_blk) * QSA_TIERED_BLOCK_BYTES;
    const uint32_t read_ring_cap = (ch_ring_blocks_ > pf.t2_stage_cursor)
                                       ? (ch_ring_blocks_ - pf.t2_stage_cursor)
                                       : ch_ring_blocks_;
    const bool can_overlap_pinned = dma_ring_is_cuda_pinned_ && (n_misses <= read_ring_cap);

    bool synced_comp_to_copy = false;
    auto promote_loaded_block = [&](uint32_t pid, const QsaKvBlockFP16* loaded_blk, std::string& perr) -> bool {
        auto& m = phys_meta_[pid];
        m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_INFLIGHT_IO);
        m.flags |= QSA_BLK_FLAG_CLOCK_REF;

        const QsaKvBlockFP16* h_src = loaded_blk;
        if (t2_capacity_blocks_ > 0 && m.t2_slot < 0) {
            const int32_t t2_sl = alloc_t2_slot(perr);
            if (t2_sl < 0) return false;
            std::memcpy(t2_block_ptr(t2_sl), loaded_blk, QSA_TIERED_BLOCK_BYTES);
            m.t2_slot = t2_sl;
            t2_slot_to_phys_[static_cast<size_t>(t2_sl)] = pid;
            h_src = t2_block_ptr(t2_sl);
        }
        if (t1_capacity_blocks_ > 0 && m.t1_slot < 0) {
            if (!synced_comp_to_copy && cuda_ && cuda_->is_ready() && cuda_->copy_stream() && ev_comp_to_copy_) {
                cuda_->record_event(ev_comp_to_copy_, cuda_->compute_stream());
                cuda_->wait_event(ev_comp_to_copy_, cuda_->copy_stream());
                synced_comp_to_copy = true;
            }
            // Direct copy_stream H2D from channel's pinned DMA ring half when non-overlapping, else block_stage[192]!
            const QsaKvBlockFP16* h2d_src = can_overlap_pinned ? loaded_blk : h_src;
            if (!ensure_phys_in_t1(pid, h2d_src, perr,
                                   /*overlap_copy_stream=*/true,
                                   /*src_is_pinned=*/can_overlap_pinned,
                                   ch)) {
                return false;
            }
        }
        return true;
    };

    // 1. Harvest background async prefill Wave 0 (already overlapped with GPU tc2q!)
    if (pf.bg_submitted) {
        wait_bg_job(ch);
        pf.bg_submitted = false;
        auto& job = bg_job_[ch];
        stats_.nvme_reads      += job.n_read;
        stats_.nvme_bytes_read += job.n_read * QSA_TIERED_BLOCK_BYTES;
        if (!job.ok) {
            for (size_t mi = 0; mi < n_misses; ++mi) {
                const uint32_t pid = pf.req_phys_ids[pf.req_t3_miss_indices[mi]];
                if (pid < phys_meta_.size()) {
                    phys_meta_[pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_INFLIGHT_IO);
                }
            }
            err = job.err;
            return false;
        }
        pf.next_submit_idx = pf.bg_wave0_count;
        pf.completed_count = pf.bg_wave0_count;
        for (const auto& wl : job.loaded) {
            const auto* loaded = reinterpret_cast<const QsaKvBlockFP16*>(
                ch_ring_ptr + static_cast<size_t>(wl.second) * QSA_TIERED_BLOCK_BYTES);
            if (!promote_loaded_block(wl.first, loaded, err)) return false;
        }
        if (pf.completed_count >= n_misses) return true;
    }

#ifdef _WIN32
    HANDLE hf   = static_cast<HANDLE>(win_file_handle_);
    HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);
    auto*  ops  = static_cast<WinKvIoOp*>(win_io_slots_);
    const uint32_t eff_qd = std::clamp<uint32_t>(
        pf.qd, 1u, std::min<uint32_t>(QSA_TIERED_MAX_IOCP_QD, read_ring_cap));

    // Process remaining waves in ring-bounded batches on foreground IOCP.
    // Within each wave: drain ALL IOCP reads to inflight_count==0 FIRST, THEN promote into T2/T1
    // (guarantees win_iocp_handle_ is 100% empty if alloc_t2_slot flushes dirty blocks via nvme_write_batch_iocp!).
    std::vector<std::pair<uint32_t, uint32_t>> wave_loaded; // {phys_id, local_rslot}
    wave_loaded.reserve(std::min<size_t>(n_misses - pf.completed_count, read_ring_cap));

    while (pf.completed_count < n_misses) {
        const size_t wave_start = pf.completed_count;
        const size_t wave_limit = std::min<size_t>(n_misses, wave_start + read_ring_cap);
        wave_loaded.clear();

        if (pf.inflight_count == 0) {
            const size_t init_n = std::min<size_t>(wave_limit - pf.next_submit_idx, eff_qd);
            for (size_t i = 0; i < init_n; ++i) {
                const size_t next_m        = pf.next_submit_idx++;
                const size_t req_pos       = pf.req_t3_miss_indices[next_m];
                const uint32_t pid         = pf.req_phys_ids[req_pos];
                const uint64_t off         = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
                const uint32_t local_rslot = static_cast<uint32_t>((next_m - wave_start) % read_ring_cap);
                pf.miss_ring_slot[next_m]  = static_cast<int32_t>(ring_base_blk + local_rslot);

                auto& op = ops[i];
                std::memset(&op.ov, 0, sizeof(OVERLAPPED));
                op.ov.Offset      = static_cast<DWORD>(off & 0xFFFFFFFFULL);
                op.ov.OffsetHigh  = static_cast<DWORD>(off >> 32);
                op.slot_idx       = static_cast<uint32_t>(i);
                op.ring_idx       = local_rslot;
                op.miss_idx       = next_m;
                op.phys_id        = pid;
                op.expected_bytes = static_cast<DWORD>(QSA_TIERED_BLOCK_BYTES);

                uint8_t* dst_buf = ch_ring_ptr + static_cast<size_t>(local_rslot) * QSA_TIERED_BLOCK_BYTES;
                const BOOL ok = ReadFile(hf, dst_buf, op.expected_bytes, nullptr, &op.ov);
                if (!ok) {
                    const DWORD gle = GetLastError();
                    if (gle != ERROR_IO_PENDING) {
                        err = "Tier-3 IOCP wave ReadFile failed for phys_id=" + std::to_string(pid) +
                              " (GetLastError=" + std::to_string(gle) + ")";
                        while (pf.inflight_count > 0) {
                            DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                            GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                            pf.inflight_count -= 1;
                        }
                        return false;
                    }
                }
                pf.inflight_count += 1;
            }
        }

        while (pf.completed_count < wave_limit) {
            DWORD xfer = 0;
            ULONG_PTR comp_key = 0;
            LPOVERLAPPED lp_ov = nullptr;
            const BOOL gok = GetQueuedCompletionStatus(iocp, &xfer, &comp_key, &lp_ov, INFINITE);
            if (!lp_ov) {
                err = "Tier-3 IOCP Read GetQueuedCompletionStatus failed (GetLastError=" +
                      std::to_string(GetLastError()) + ")";
                return false;
            }
            auto* op = reinterpret_cast<WinKvIoOp*>(lp_ov);
            pf.inflight_count  -= 1;
            pf.completed_count += 1;

            if (!gok || xfer != op->expected_bytes) {
                const DWORD gle = GetLastError();
                err = "Tier-3 IOCP Read completion error for phys_id=" + std::to_string(op->phys_id) +
                      " (xfer=" + std::to_string(xfer) + ", GetLastError=" + std::to_string(gle) + ")";
                while (pf.inflight_count > 0) {
                    DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                    GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                    pf.inflight_count -= 1;
                }
                return false;
            }

            stats_.nvme_reads      += 1;
            stats_.nvme_bytes_read += QSA_TIERED_BLOCK_BYTES;
            wave_loaded.emplace_back(op->phys_id, op->ring_idx);

            if (pf.next_submit_idx < wave_limit) {
                const size_t next_m        = pf.next_submit_idx++;
                const size_t req_pos       = pf.req_t3_miss_indices[next_m];
                const uint32_t pid         = pf.req_phys_ids[req_pos];
                const uint64_t off         = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
                const uint32_t local_rslot = static_cast<uint32_t>((next_m - wave_start) % read_ring_cap);
                pf.miss_ring_slot[next_m]  = static_cast<int32_t>(ring_base_blk + local_rslot);

                std::memset(&op->ov, 0, sizeof(OVERLAPPED));
                op->ov.Offset      = static_cast<DWORD>(off & 0xFFFFFFFFULL);
                op->ov.OffsetHigh  = static_cast<DWORD>(off >> 32);
                op->ring_idx       = local_rslot;
                op->miss_idx       = next_m;
                op->phys_id        = pid;
                op->expected_bytes = static_cast<DWORD>(QSA_TIERED_BLOCK_BYTES);

                uint8_t* dst_buf = ch_ring_ptr + static_cast<size_t>(local_rslot) * QSA_TIERED_BLOCK_BYTES;
                const BOOL ok = ReadFile(hf, dst_buf, op->expected_bytes, nullptr, &op->ov);
                if (!ok) {
                    const DWORD gle = GetLastError();
                    if (gle != ERROR_IO_PENDING) {
                        err = "Tier-3 IOCP sliding ReadFile failed for phys_id=" + std::to_string(pid) +
                              " (GetLastError=" + std::to_string(gle) + ")";
                        while (pf.inflight_count > 0) {
                            DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                            GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                            pf.inflight_count -= 1;
                        }
                        return false;
                    }
                }
                pf.inflight_count += 1;
            }
        }

        for (const auto& wl : wave_loaded) {
            const auto* loaded = reinterpret_cast<const QsaKvBlockFP16*>(
                ch_ring_ptr + static_cast<size_t>(wl.second) * QSA_TIERED_BLOCK_BYTES);
            if (!promote_loaded_block(wl.first, loaded, err)) return false;
        }
    }
#else
    for (size_t i = pf.completed_count; i < n_misses; ++i) {
        const size_t req_pos       = pf.req_t3_miss_indices[i];
        const uint32_t pid         = pf.req_phys_ids[req_pos];
        const uint64_t off         = static_cast<uint64_t>(pid) * QSA_TIERED_BLOCK_BYTES;
        const uint32_t local_rslot = static_cast<uint32_t>(i % read_ring_cap);
        pf.miss_ring_slot[i]       = static_cast<int32_t>(ring_base_blk + local_rslot);

        uint8_t* dst_buf = ch_ring_ptr + static_cast<size_t>(local_rslot) * QSA_TIERED_BLOCK_BYTES;
        const ssize_t r  = ::pread(posix_fd_, dst_buf, QSA_TIERED_BLOCK_BYTES, static_cast<off_t>(off));
        if (r != static_cast<ssize_t>(QSA_TIERED_BLOCK_BYTES)) {
            err = "Tier-3 POSIX pread failed for phys_id=" + std::to_string(pid);
            return false;
        }
        stats_.nvme_reads      += 1;
        stats_.nvme_bytes_read += QSA_TIERED_BLOCK_BYTES;

        const auto* loaded = reinterpret_cast<const QsaKvBlockFP16*>(dst_buf);
        if (!promote_loaded_block(pid, loaded, err)) return false;
        pf.completed_count += 1;
    }
#endif
    return true;
}

// ============================================================================
// Multi-Slot Sequence Management & CoW Prefix Sharing
// ============================================================================

void TieredKvCache::reset_slot(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= max_slots_) return;
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        if (pending_fetch_[ch].active && pending_fetch_[ch].slot_id == slot_id) {
            if (pending_fetch_[ch].bg_submitted) wait_bg_job(ch);
            for (uint32_t pid : pending_fetch_[ch].req_phys_ids) {
                if (pid < phys_meta_.size()) {
                    phys_meta_[pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_INFLIGHT_IO);
                }
            }
            pending_fetch_[ch] = PendingFetchState{};
        }
    }
    auto& slot = slots_[slot_id];
    slot.token_history.clear();
    for (auto& ls : slot.layers) {
        for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
            unpin_layer_channel_unlocked(ls, ch);
        }
        for (uint32_t pid : ls.blk_to_phys) {
            if (pid != QSA_INVALID_PHYS_ID) release_phys_block(pid);
        }
        ls.blk_to_phys.clear();
        ls.n_tokens   = 0;
        ls.tail_count = 0;
        ls.all_t1_valid       = true;
        ls.all_t1_value       = true;
        ls.all_t1_evict_epoch = t1_eviction_epoch_;
        ls.all_t1_promo_epoch = t1_promotion_epoch_;
        ls.gpu_idx_raw_dirty_host = true;
        ls.gpu_idx_raw_dirty_dev  = false;
        std::fill(ls.tail_raw_k.begin(), ls.tail_raw_k.end(), 0.0f);
        std::fill(ls.recent_raw_k.begin(), ls.recent_raw_k.end(), 0.0f);
    }
}

void TieredKvCache::reset_all() {
    for (uint32_t s = 0; s < max_slots_; ++s) reset_slot(s);
}

bool TieredKvCache::fork_slot_prefix(uint32_t src_slot, uint32_t dst_slot,
                                     uint32_t prefix_tokens, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (src_slot >= max_slots_ || dst_slot >= max_slots_ || src_slot == dst_slot) {
        err = "Invalid slot IDs for fork_slot_prefix";
        return false;
    }
    if (prefix_tokens > max_ctx_) {
        err = "prefix_tokens exceeds max_ctx";
        return false;
    }

    // Clear destination slot first (unlocked inline)
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        if (pending_fetch_[ch].active && pending_fetch_[ch].slot_id == dst_slot) {
            if (pending_fetch_[ch].bg_submitted) wait_bg_job(ch);
            pending_fetch_[ch] = PendingFetchState{};
        }
    }
    auto& dst = slots_[dst_slot];
    dst.token_history.clear();
    for (auto& ls : dst.layers) {
        for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
            unpin_layer_channel_unlocked(ls, ch);
        }
        for (uint32_t pid : ls.blk_to_phys) {
            if (pid != QSA_INVALID_PHYS_ID) release_phys_block(pid);
        }
        ls.blk_to_phys.clear();
        ls.n_tokens   = 0;
        ls.tail_count = 0;
        ls.all_t1_valid = false;
    }

    auto& src = slots_[src_slot];
    const size_t copy_hist = std::min<size_t>(prefix_tokens, src.token_history.size());
    dst.token_history.assign(src.token_history.begin(), src.token_history.begin() + static_cast<ptrdiff_t>(copy_hist));

    const uint32_t full_blocks = prefix_tokens / QSA_TIERED_BLOCK_TOKENS;
    const uint32_t rem_tokens  = prefix_tokens % QSA_TIERED_BLOCK_TOKENS;
    const uint32_t total_blks  = full_blocks + (rem_tokens > 0 ? 1u : 0u);

    for (size_t q = 0; q < src.layers.size(); ++q) {
        auto& sls = src.layers[q];
        auto& dls = dst.layers[q];
        if (!sync_idx_raw_dev_to_host_unlocked(sls, err)) return false;
        const uint32_t copy_toks = std::min(prefix_tokens, sls.n_tokens);
        const uint32_t cf_blks   = copy_toks / QSA_TIERED_BLOCK_TOKENS;
        const uint32_t cr_toks   = copy_toks % QSA_TIERED_BLOCK_TOKENS;
        const uint32_t c_blks    = cf_blks + (cr_toks > 0 ? 1u : 0u);
        (void)total_blks;

        dls.n_tokens   = copy_toks;
        dls.tail_count = cr_toks;
        dls.all_t1_valid = false;
        dls.gpu_idx_raw_dirty_host = true;
        dls.gpu_idx_raw_dirty_dev  = false;
        dls.blk_to_phys.assign(c_blks, QSA_INVALID_PHYS_ID);

        // Zero-copy share all complete 4-token blocks via refcount++!
        for (uint32_t b = 0; b < cf_blks && b < sls.blk_to_phys.size(); ++b) {
            const uint32_t pid = sls.blk_to_phys[b];
            if (pid != QSA_INVALID_PHYS_ID) {
                dls.blk_to_phys[b] = pid;
                phys_meta_[pid].refcount += 1;
            }
        }

        // Partial tail block (if prefix_tokens % 4 != 0): private CoW clone immediately so slots never alias writes!
        if (cr_toks > 0 && cf_blks < sls.blk_to_phys.size() && sls.blk_to_phys[cf_blks] != QSA_INVALID_PHYS_ID) {
            const uint32_t spid = sls.blk_to_phys[cf_blks];
            dls.blk_to_phys[cf_blks] = spid;
            phys_meta_[spid].refcount += 1;
            if (!cow_block_if_shared(dls, cf_blks, err)) return false;
            const uint32_t dpid = dls.blk_to_phys[cf_blks];
            phys_meta_[dpid].flags &= static_cast<uint8_t>(~(QSA_BLK_FLAG_SEALED | QSA_BLK_FLAG_ON_NVME));
            phys_meta_[dpid].flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_PINNED_RECENT;
        }

        // Copy contiguous pooled indexer keys for shared prefix [0 .. cf_blks - 1]
        if (cf_blks > 0) {
            const size_t key_elems = static_cast<size_t>(cf_blks) * QSA_TIERED_INDEXER_DIM;
            const size_t key_bytes = key_elems * sizeof(uint16_t);
            if (!sls.pooled_keys_host.empty() && !dls.pooled_keys_host.empty()) {
                std::memcpy(dls.pooled_keys_host.data(), sls.pooled_keys_host.data(), key_bytes);
            } else if (sls.d_pooled_keys != 0 && dls.d_pooled_keys != 0 && cuda_ && cuda_->is_ready()) {
                if (!cuda_->d2d_async(dls.d_pooled_keys, sls.d_pooled_keys, key_bytes, cuda_->compute_stream())) {
                    std::vector<uint16_t> tmp(key_elems);
                    if (!cuda_->d2h(tmp.data(), sls.d_pooled_keys, key_bytes) ||
                        !cuda_->h2d(dls.d_pooled_keys, tmp.data(), key_bytes)) {
                        err = "fork_slot_prefix: failed copying GPU indexer keys";
                        return false;
                    }
                }
            }
            std::memcpy(dls.pool_first_pos.data(), sls.pool_first_pos.data(),
                        static_cast<size_t>(cf_blks) * sizeof(int32_t));
        }

        // Copy tail & recent rollback ring for exact continuation/rollback
        dls.recent_raw_k = sls.recent_raw_k;
        if (cr_toks > 0) {
            const uint32_t base_pos = cf_blks * QSA_TIERED_BLOCK_TOKENS;
            for (uint32_t r = 0; r < cr_toks; ++r) {
                const uint32_t p = base_pos + r;
                std::memcpy(dls.tail_raw_k.data() + static_cast<size_t>(r) * QSA_TIERED_INDEXER_DIM,
                            sls.recent_raw_k.data() + static_cast<size_t>(p % QSA_TIERED_ROLLBACK_RING) * QSA_TIERED_INDEXER_DIM,
                            QSA_TIERED_INDEXER_DIM * sizeof(float));
            }
        }
    }
    return true;
}

void TieredKvCache::push_token_history(uint32_t slot_id, int32_t tok) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id < slots_.size()) slots_[slot_id].token_history.push_back(tok);
}

int32_t TieredKvCache::prev_token(uint32_t slot_id, size_t steps_back) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id >= slots_.size()) return -1;
    const auto& h = slots_[slot_id].token_history;
    if (steps_back == 0 || steps_back > h.size()) return -1;
    return h[h.size() - steps_back];
}

const std::vector<int32_t>& TieredKvCache::token_history(uint32_t slot_id) const {
    return slots_.at(slot_id).token_history;
}

void TieredKvCache::truncate_token_history(uint32_t slot_id, uint32_t new_len) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id < slots_.size() && slots_[slot_id].token_history.size() > new_len) {
        slots_[slot_id].token_history.resize(new_len);
    }
}

uint32_t TieredKvCache::seq_len(uint32_t slot_id, uint32_t model_layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return 0;
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return 0;
    return slots_[slot_id].layers[static_cast<size_t>(q)].n_tokens;
}

// ============================================================================
// Exact FP16 KV Write & Read
// ============================================================================

bool TieredKvCache::write_kv(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                             const float* k_f32_512, const float* v_f32_512, std::string& err) {
    uint16_t k16[QSA_TIERED_KV_ELEMS_TOK];
    uint16_t v16[QSA_TIERED_KV_ELEMS_TOK];
    convert_f32_to_f16_row(k_f32_512, k16, QSA_TIERED_KV_ELEMS_TOK);
    convert_f32_to_f16_row(v_f32_512, v16, QSA_TIERED_KV_ELEMS_TOK);
    return write_kv_f16(slot_id, model_layer, pos, k16, v16, err);
}

bool TieredKvCache::write_kv_f16(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                                 const uint16_t* k_f16_512, const uint16_t* v_f16_512, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer " + std::to_string(model_layer) + " is not a QSA layer"; return false; }
    if (pos >= max_ctx_) {
        err = "KV position " + std::to_string(pos) + " exceeds max_ctx " + std::to_string(max_ctx_);
        return false;
    }

    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    const uint32_t blk_id = pos / QSA_TIERED_BLOCK_TOKENS;
    const uint32_t sub    = pos % QSA_TIERED_BLOCK_TOKENS;

    if (blk_id >= ls.blk_to_phys.size()) {
        ls.blk_to_phys.resize(static_cast<size_t>(blk_id) + 1u, QSA_INVALID_PHYS_ID);
    }

    bool newly_allocated = false;
    if (ls.blk_to_phys[blk_id] == QSA_INVALID_PHYS_ID) {
        ls.blk_to_phys[blk_id] = alloc_phys_block();
        newly_allocated = true;
    } else if (!cow_block_if_shared(ls, blk_id, err)) {
        return false;
    }

    const uint32_t pid = ls.blk_to_phys[blk_id];
    auto& m = phys_meta_[pid];
    m.last_step = ++step_clock_;

    // Pin attention sinks (blocks 0..15) and active recent window
    if (blk_id < eff_sink_blocks_) {
        m.flags |= QSA_BLK_FLAG_PINNED_SINK;
    }
    m.flags |= QSA_BLK_FLAG_PINNED_RECENT;
    if (blk_id >= eff_recent_blocks_) {
        const uint32_t expire_blk = blk_id - eff_recent_blocks_;
        if (expire_blk >= eff_sink_blocks_ && expire_blk < ls.blk_to_phys.size()) {
            const uint32_t old_pid = ls.blk_to_phys[expire_blk];
            if (old_pid != QSA_INVALID_PHYS_ID && phys_meta_[old_pid].refcount == 1) {
                phys_meta_[old_pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_PINNED_RECENT);
            }
        }
    }

    const size_t kv_bytes = QSA_TIERED_KV_ELEMS_TOK * sizeof(uint16_t);
    const bool need_load  = (!newly_allocated && sub > 0);

    if (t2_capacity_blocks_ > 0) {
        if (!ensure_phys_in_t2(pid, need_load, err)) return false;
        QsaKvBlockFP16* blk = t2_block_ptr(m.t2_slot);
        std::memcpy(blk->k_tok(sub), k_f16_512, kv_bytes);
        std::memcpy(blk->v_tok(sub), v_f16_512, kv_bytes);

        m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_CLOCK_REF;
        m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_ON_NVME);
        if (sub == QSA_TIERED_BLOCK_TOKENS - 1u) {
            m.flags |= QSA_BLK_FLAG_SEALED;
        } else {
            m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_SEALED);
        }

        // Maintain Tier-1 VRAM coherence for hot/pinned blocks (ordered on compute_stream via pinned_stage_)
        if (t1_capacity_blocks_ > 0) {
            if (m.t1_slot >= 0) {
                if (!copy_token_h2d_compute(m.t1_slot, sub, k_f16_512, v_f16_512)) {
                    err = "TieredKvCache: Tier-1 token H2D mirror failed";
                    return false;
                }
            } else if (m.flags & (QSA_BLK_FLAG_PINNED_SINK | QSA_BLK_FLAG_PINNED_RECENT)) {
                if (!ensure_phys_in_t1(pid, blk, err, /*overlap_copy_stream=*/false, /*src_is_pinned=*/false)) {
                    return false;
                }
            }
        }

        // Optional eager NVMe mirror when a 4-token block seals
        if ((m.flags & QSA_BLK_FLAG_SEALED) && tk_cfg_.eager_nvme_mirror && nvme_enabled_) {
            std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> one{{pid, blk}};
            if (!nvme_write_batch_iocp(one, 1, err)) return false;
            m.flags |= QSA_BLK_FLAG_ON_NVME;
            m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
        }
    } else if (t1_capacity_blocks_ > 0) {
        // Tier-2 shrunk to 0 slabs: write directly via Tier-1 (ordered on compute_stream via pinned_stage_)
        QsaKvBlockFP16 tmp{};
        if (m.t1_slot >= 0) {
            if (!copy_token_h2d_compute(m.t1_slot, sub, k_f16_512, v_f16_512)) {
                err = "TieredKvCache: Tier-1 direct token write failed";
                return false;
            }
        } else {
            if (need_load && (m.flags & QSA_BLK_FLAG_ON_NVME)) {
                if (!nvme_read_single_sync(pid, &tmp, err)) return false;
            }
            std::memcpy(tmp.k_tok(sub), k_f16_512, kv_bytes);
            std::memcpy(tmp.v_tok(sub), v_f16_512, kv_bytes);
            if (!ensure_phys_in_t1(pid, &tmp, err, /*overlap_copy_stream=*/false, /*src_is_pinned=*/false)) {
                return false;
            }
        }
        m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_CLOCK_REF;
        m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_ON_NVME);
        if (sub == QSA_TIERED_BLOCK_TOKENS - 1u) m.flags |= QSA_BLK_FLAG_SEALED;
    } else if (nvme_enabled_) {
        // Both T1 and T2 are 0: direct read-modify-write via DMA ring to Tier-3 NVMe
        QsaKvBlockFP16 tmp{};
        if (need_load && (m.flags & QSA_BLK_FLAG_ON_NVME)) {
            if (!nvme_read_single_sync(pid, &tmp, err)) return false;
        }
        std::memcpy(tmp.k_tok(sub), k_f16_512, kv_bytes);
        std::memcpy(tmp.v_tok(sub), v_f16_512, kv_bytes);
        std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> one{{pid, &tmp}};
        if (!nvme_write_batch_iocp(one, 1, err)) return false;
        m.flags |= QSA_BLK_FLAG_ON_NVME;
        m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
        if (sub == QSA_TIERED_BLOCK_TOKENS - 1u) m.flags |= QSA_BLK_FLAG_SEALED;
    } else {
        err = "TieredKvCache: no storage tier available for write_kv";
        return false;
    }

    if (t1_capacity_blocks_ > 0 && m.t1_slot < 0) {
        ls.all_t1_valid       = true;
        ls.all_t1_value       = false;
        ls.all_t1_promo_epoch = t1_promotion_epoch_;
    }

    if (pos + 1u > ls.n_tokens) ls.n_tokens = pos + 1u;
    return true;
}

bool TieredKvCache::write_kv_and_indexer_batch(uint32_t slot_id, uint32_t model_layer,
                                               uint32_t base_pos, uint32_t count,
                                               const float* k_f32, const float* v_f32,
                                               const float* idx_k_raw_f32, const float* idx_k_norm_f32,
                                               std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer " + std::to_string(model_layer) + " is not a QSA layer"; return false; }
    if (count == 0) return true;
    if (base_pos >= max_ctx_ || count > max_ctx_ - base_pos) {
        err = "write_kv_and_indexer_batch: range [" + std::to_string(base_pos) + ", " +
              std::to_string(static_cast<uint64_t>(base_pos) + count) + ") exceeds max_ctx " +
              std::to_string(max_ctx_);
        return false;
    }
    if ((k_f32 != nullptr) != (v_f32 != nullptr)) {
        err = "write_kv_and_indexer_batch: k_f32 and v_f32 must both be non-null or both null";
        return false;
    }
    if ((idx_k_raw_f32 != nullptr) != (idx_k_norm_f32 != nullptr)) {
        err = "write_kv_and_indexer_batch: idx_k_raw_f32 and idx_k_norm_f32 must both be non-null or both null";
        return false;
    }

    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    const uint32_t end_pos = base_pos + count - 1u;

    // ------------------------------------------------------------------------
    // Part A: 8.0x Lossless QSA Indexer Batch (single lock, 1 bulk h2d_async!)
    // ------------------------------------------------------------------------
    if (idx_k_raw_f32 != nullptr && idx_k_norm_f32 != nullptr) {
        if (!sync_idx_raw_dev_to_host_unlocked(ls, err)) return false;
        const uint32_t D = QSA_TIERED_INDEXER_DIM; // 128

        // Update ROLLBACK_RING = 32 with the final min(count, 32) raw keys (0-ULP identical to serial!)
        const uint32_t ring_start = (count > QSA_TIERED_ROLLBACK_RING) ? (count - QSA_TIERED_ROLLBACK_RING) : 0u;
        for (uint32_t t = ring_start; t < count; ++t) {
            const uint32_t p = base_pos + t;
            std::memcpy(ls.recent_raw_k.data() + static_cast<size_t>(p % QSA_TIERED_ROLLBACK_RING) * D,
                        idx_k_raw_f32 + static_cast<size_t>(t) * D, D * sizeof(float));
        }

        const uint32_t first_end_pos =
            base_pos + (QSA_TIERED_BLOCK_TOKENS - 1u - (base_pos % QSA_TIERED_BLOCK_TOKENS));
        const uint32_t n_total_completed =
            (first_end_pos <= end_pos) ? (1u + (end_pos - first_end_pos) / QSA_TIERED_BLOCK_TOKENS) : 0u;
        const bool gpu_idx      = ls.pooled_keys_host.empty() && ls.d_pooled_keys != 0 && cuda_ && cuda_->is_ready();
        const bool use_bulk_idx = gpu_idx && (pinned_stage_ != nullptr) && (n_total_completed >= 2u);

        uint32_t wave_idx       = bulk_idx_cur_wave_;
        uint32_t wave_first_blk = 0;
        uint32_t wave_count     = 0;
        bool     wave_ready     = false;

        auto ensure_bulk_wave_ready = [&](uint32_t blk_id) {
            if (!wave_ready) {
                if (bulk_idx_pending_[wave_idx]) {
                    if (bulk_idx_ev_[wave_idx]) {
                        cuda_->sync_event(bulk_idx_ev_[wave_idx]);
                    } else {
                        cuda_->sync();
                    }
                    bulk_idx_pending_[wave_idx] = false;
                }
                wave_first_blk = blk_id;
                wave_count     = 0;
                wave_ready     = true;
            }
        };

        auto flush_bulk_wave = [&]() -> bool {
            if (!wave_ready || wave_count == 0) return true;
            const CUdeviceptr_t dst = ls.d_pooled_keys + static_cast<uint64_t>(wave_first_blk) * QSA_TIERED_INDEXER_BYTES;
            const size_t nbytes     = static_cast<size_t>(wave_count) * QSA_TIERED_INDEXER_BYTES;
            CUstream_t comp_s       = cuda_->compute_stream();
            if (!cuda_->h2d_async(dst, pinned_stage_->bulk_idx_stage[wave_idx], nbytes, comp_s)) {
                err = "write_kv_and_indexer_batch: bulk pooled indexer H2D failed";
                return false;
            }
            if (bulk_idx_ev_[wave_idx]) {
                cuda_->record_event(bulk_idx_ev_[wave_idx], comp_s);
            }
            bulk_idx_pending_[wave_idx] = true;
            wave_idx           = (wave_idx + 1u) % BULK_IDX_WAVES;
            bulk_idx_cur_wave_ = wave_idx;
            wave_count         = 0;
            wave_ready         = false;
            return true;
        };

        auto emit_pooled_block = [&](uint32_t blk_id, int32_t first_pos,
                                     const float* r0, const float* r1,
                                     const float* r2, const float* r3) -> bool {
            // Exact summation order matching serial append_indexer_k (0-ULP bit-identical!)
            float pooled[QSA_TIERED_INDEXER_DIM] = {};
            const float* rows[QSA_TIERED_BLOCK_TOKENS] = {r0, r1, r2, r3};
            for (uint32_t r = 0; r < QSA_TIERED_BLOCK_TOKENS; ++r) {
                const float* rk = rows[r];
                for (uint32_t j = 0; j < D; ++j) pooled[j] += rk[j];
            }
            const float inv_k = 1.0f / static_cast<float>(QSA_TIERED_BLOCK_TOKENS);
            for (uint32_t j = 0; j < D; ++j) pooled[j] *= inv_k;

            rms_norm_1d(pooled, idx_k_norm_f32, D, cfg_.rms_norm_eps);
            apply_text_imrope_64(pooled, first_pos, cfg_.rope_n_rot, cfg_.rope_freq_base);

            ls.pool_first_pos[blk_id] = first_pos;

            if (!ls.pooled_keys_host.empty()) {
                convert_f32_to_f16_row(pooled, ls.pooled_keys_host.data() + static_cast<size_t>(blk_id) * D, D);
                return true;
            }
            if (use_bulk_idx) {
                if (wave_ready && blk_id != wave_first_blk + wave_count) {
                    if (!flush_bulk_wave()) return false;
                }
                ensure_bulk_wave_ready(blk_id);
                uint16_t* dst16 = pinned_stage_->bulk_idx_stage[wave_idx] + static_cast<size_t>(wave_count) * D;
                convert_f32_to_f16_row(pooled, dst16, D);
                ++wave_count;
                if (wave_count >= BULK_IDX_WAVE_BLOCKS) {
                    if (!flush_bulk_wave()) return false;
                }
                return true;
            }
            if (gpu_idx) {
                uint16_t pooled_f16[QSA_TIERED_INDEXER_DIM];
                convert_f32_to_f16_row(pooled, pooled_f16, D);
                const CUdeviceptr_t dst = ls.d_pooled_keys + static_cast<uint64_t>(blk_id) * QSA_TIERED_INDEXER_BYTES;
                if (!upload_single_indexer_key_async(dst, pooled_f16)) {
                    err = "write_kv_and_indexer_batch: single pooled indexer H2D failed";
                    return false;
                }
            }
            return true;
        };

        uint32_t t = 0;
        const uint32_t init_sub = base_pos % QSA_TIERED_BLOCK_TOKENS;
        // 1. Prefix partial block (if base_pos is not 4-token aligned)
        if (init_sub != 0) {
            uint32_t sub = init_sub;
            while (t < count && sub < QSA_TIERED_BLOCK_TOKENS) {
                std::memcpy(ls.tail_raw_k.data() + static_cast<size_t>(sub) * D,
                            idx_k_raw_f32 + static_cast<size_t>(t) * D, D * sizeof(float));
                ++t;
                ++sub;
            }
            if (sub == QSA_TIERED_BLOCK_TOKENS) {
                const uint32_t blk_id    = (base_pos + t - 1u) / QSA_TIERED_BLOCK_TOKENS;
                const int32_t  first_pos = static_cast<int32_t>(blk_id * QSA_TIERED_BLOCK_TOKENS);
                if (!emit_pooled_block(blk_id, first_pos,
                                       ls.tail_raw_k.data() + 0u * D,
                                       ls.tail_raw_k.data() + 1u * D,
                                       ls.tail_raw_k.data() + 2u * D,
                                       ls.tail_raw_k.data() + 3u * D)) {
                    return false;
                }
                ls.tail_count = 0;
            } else {
                ls.tail_count = sub;
            }
        }

        // 2. Full 4-token aligned blocks directly from idx_k_raw_f32 (zero tail_raw_k copy!)
        while (t + QSA_TIERED_BLOCK_TOKENS <= count) {
            const uint32_t p0        = base_pos + t;
            const uint32_t blk_id    = p0 / QSA_TIERED_BLOCK_TOKENS;
            const int32_t  first_pos = static_cast<int32_t>(p0);
            const float*   base_ptr  = idx_k_raw_f32 + static_cast<size_t>(t) * D;
            if (!emit_pooled_block(blk_id, first_pos,
                                   base_ptr + 0u * D,
                                   base_ptr + 1u * D,
                                   base_ptr + 2u * D,
                                   base_ptr + 3u * D)) {
                return false;
            }
            ls.tail_count = 0;
            t += QSA_TIERED_BLOCK_TOKENS;
        }

        // 3. Trailing incomplete tokens (1..3) into tail_raw_k
        if (t < count) {
            const uint32_t rem = count - t;
            std::memcpy(ls.tail_raw_k.data(),
                        idx_k_raw_f32 + static_cast<size_t>(t) * D,
                        static_cast<size_t>(rem) * D * sizeof(float));
            ls.tail_count = rem;
        }

        // Flush remaining pooled indexer keys in ONE bulk async H2D!
        if (!flush_bulk_wave()) return false;
        ls.gpu_idx_raw_dirty_host = true;
    }

    // ------------------------------------------------------------------------
    // Part B: Exact FP16 KV Batch (Direct Tier-2 + Selective Async Tier-1!)
    // ------------------------------------------------------------------------
    if (k_f32 != nullptr && v_f32 != nullptr) {
        const uint32_t first_blk = base_pos / QSA_TIERED_BLOCK_TOKENS;
        const uint32_t last_blk  = end_pos / QSA_TIERED_BLOCK_TOKENS;
        if (last_blk >= ls.blk_to_phys.size()) {
            ls.blk_to_phys.resize(static_cast<size_t>(last_blk) + 1u, QSA_INVALID_PHYS_ID);
        }

        const uint32_t pin_recent_start =
            (last_blk + 1u > eff_recent_blocks_) ? (last_blk + 1u - eff_recent_blocks_) : 0u;
        // Guarantee at least the final min(t1_cap, 2) blocks (covering Wave 1 / Wave 2B M=4 tail boundary!)
        // and sinks stay T1-resident; whenever free T1 slots remain (t1_free_slots_.size() > tail_reserve),
        // populate 100% of newly written blocks into free T1 VRAM with ZERO evictions (unlocking Wave 4
        // all_resident_t1 zero-sort/zero-sync GPU prefill fast path while keeping 128K..1M eviction-free!).
        const uint32_t t1_tail_must    = (t1_capacity_blocks_ > 0)
                                             ? std::min<uint32_t>(t1_capacity_blocks_, 2u)
                                             : 0u;
        const uint32_t t1_recent_start =
            (last_blk + 1u > t1_tail_must) ? (last_blk + 1u - t1_tail_must) : 0u;
        const uint32_t tail_reserve =
            (last_blk >= t1_recent_start) ? (last_blk - std::max(first_blk, t1_recent_start) + 1u) : 0u;

        // Contiguous-run coalesced async Tier-1 H2D staging (packs up to 32 contiguous blocks = 256 KiB
        // per single cuMemcpyHtoDAsync_v2 into pinned block_stage[192] -> 4 async H2Ds & 0 syncs per sB=512!).
        int32_t  run_t1_start    = -1;
        uint32_t run_stage_start = 0;
        uint32_t run_len         = 0;

        auto flush_t1_run = [&]() -> bool {
            if (run_len == 0) return true;
            const CUdeviceptr_t dst = d_t1_pool_ + static_cast<uint64_t>(run_t1_start) * QSA_TIERED_BLOCK_BYTES;
            const void* src_p       = &pinned_stage_->block_stage[run_stage_start];
            const size_t nbytes     = static_cast<size_t>(run_len) * QSA_TIERED_BLOCK_BYTES;
            run_len = 0;
            if (!cuda_->h2d_async(dst, src_p, nbytes, cuda_->compute_stream())) {
                err = "write_kv_and_indexer_batch: coalesced Tier-1 H2D failed";
                return false;
            }
            return true;
        };

        auto enqueue_t1_block_coalesced = [&](int32_t t1_slot, const QsaKvBlockFP16* src_blk) -> bool {
            if (t1_slot < 0 || static_cast<uint32_t>(t1_slot) >= t1_capacity_blocks_) return false;
            if (cuda_ && cuda_->is_ready() && d_t1_pool_ != 0) {
                if (!pinned_stage_) {
                    return copy_block_h2d(t1_slot, src_blk, /*overlap_copy_stream=*/false, /*src_is_pinned=*/false);
                }
                CUstream_t comp_s = cuda_->compute_stream();
                order_compute_after_all_copy_events();
                // Seal prior partial wave if it belonged to a different stream (e.g. copy_stream)
                if (blk_cur_pos_ > 0 && blk_wave_stream_[blk_cur_wave_] != comp_s) {
                    if (blk_wave_ev_[blk_cur_wave_]) {
                        cuda_->record_event(blk_wave_ev_[blk_cur_wave_], blk_wave_stream_[blk_cur_wave_]);
                    }
                    blk_wave_pending_[blk_cur_wave_] = true;
                    blk_cur_wave_ = (blk_cur_wave_ + 1u) % BLK_STAGE_WAVES;
                    blk_cur_pos_  = 0;
                }
                // Flush if new VRAM t1_slot is not contiguous with current run
                if (run_len > 0 && t1_slot != run_t1_start + static_cast<int32_t>(run_len)) {
                    if (!flush_t1_run()) return false;
                }
                // On wave start, wait ONLY if this wave's previous epoch (160-192 blocks = 1.25-1.50 MiB ago) is pending
                if (blk_cur_pos_ == 0) {
                    if (blk_wave_pending_[blk_cur_wave_]) {
                        if (blk_wave_ev_[blk_cur_wave_]) {
                            cuda_->sync_event(blk_wave_ev_[blk_cur_wave_]);
                        } else {
                            cuda_->sync_stream(blk_wave_stream_[blk_cur_wave_]);
                        }
                        blk_wave_pending_[blk_cur_wave_] = false;
                    }
                    blk_wave_stream_[blk_cur_wave_] = comp_s;
                }
                // Copy immediately into pinned block_stage while T2 block pointer is guaranteed live!
                const uint32_t slot = blk_cur_wave_ * BLK_STAGE_PER_WAVE + blk_cur_pos_;
                std::memcpy(&pinned_stage_->block_stage[slot], src_blk, QSA_TIERED_BLOCK_BYTES);
                if (run_len == 0) {
                    run_t1_start    = t1_slot;
                    run_stage_start = slot;
                    run_len         = 1;
                } else {
                    ++run_len;
                }
                ++blk_cur_pos_;
                if (blk_cur_pos_ >= BLK_STAGE_PER_WAVE) {
                    if (!flush_t1_run()) return false;
                    if (blk_wave_ev_[blk_cur_wave_]) {
                        cuda_->record_event(blk_wave_ev_[blk_cur_wave_], comp_s);
                    }
                    blk_wave_pending_[blk_cur_wave_] = true;
                    blk_cur_wave_ = (blk_cur_wave_ + 1u) % BLK_STAGE_WAVES;
                    blk_cur_pos_  = 0;
                }
                return true;
            }
            if (sim_vram_active_) {
                std::memcpy(&sim_vram_pool_[static_cast<size_t>(t1_slot)], src_blk, QSA_TIERED_BLOCK_BYTES);
                return true;
            }
            return false;
        };

        std::vector<uint32_t> eager_sealed_pids;
        if (tk_cfg_.eager_nvme_mirror && nvme_enabled_ && t2_capacity_blocks_ > 0) {
            eager_sealed_pids.reserve(last_blk - first_blk + 1u);
        }

        for (uint32_t blk_id = first_blk; blk_id <= last_blk; ++blk_id) {
            const uint32_t blk_first_pos = blk_id * QSA_TIERED_BLOCK_TOKENS;
            const uint32_t tok_start_pos = std::max(base_pos, blk_first_pos);
            const uint32_t tok_end_pos   = std::min(end_pos, blk_first_pos + QSA_TIERED_BLOCK_TOKENS - 1u);
            const uint32_t sub_start     = tok_start_pos - blk_first_pos;
            const uint32_t sub_end       = tok_end_pos - blk_first_pos;
            const uint32_t sub_count     = sub_end - sub_start + 1u;

            bool newly_allocated = false;
            if (ls.blk_to_phys[blk_id] == QSA_INVALID_PHYS_ID) {
                ls.blk_to_phys[blk_id] = alloc_phys_block();
                newly_allocated = true;
            } else if (!cow_block_if_shared(ls, blk_id, err)) {
                (void)flush_t1_run();
                return false;
            }

            const uint32_t pid = ls.blk_to_phys[blk_id];
            auto& m = phys_meta_[pid];
            m.last_step = ++step_clock_;

            if (blk_id < eff_sink_blocks_) {
                m.flags |= QSA_BLK_FLAG_PINNED_SINK;
            }
            if (blk_id >= pin_recent_start) {
                m.flags |= QSA_BLK_FLAG_PINNED_RECENT;
            }
            if (blk_id >= eff_recent_blocks_) {
                const uint32_t expire_blk = blk_id - eff_recent_blocks_;
                if (expire_blk >= eff_sink_blocks_ && expire_blk < ls.blk_to_phys.size()) {
                    const uint32_t old_pid = ls.blk_to_phys[expire_blk];
                    if (old_pid != QSA_INVALID_PHYS_ID && phys_meta_[old_pid].refcount == 1) {
                        phys_meta_[old_pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_PINNED_RECENT);
                    }
                }
            }

            const bool need_load = (!newly_allocated && sub_start > 0);

            if (t2_capacity_blocks_ > 0) {
                if (!ensure_phys_in_t2(pid, need_load, err)) {
                    (void)flush_t1_run();
                    return false;
                }
                QsaKvBlockFP16* blk = t2_block_ptr(m.t2_slot);
                for (uint32_t sub = sub_start; sub <= sub_end; ++sub) {
                    const size_t t_idx = static_cast<size_t>((blk_first_pos + sub) - base_pos);
                    convert_f32_to_f16_row(k_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                           blk->k_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                    convert_f32_to_f16_row(v_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                           blk->v_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                }

                m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_CLOCK_REF;
                m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_ON_NVME);
                if (sub_end == QSA_TIERED_BLOCK_TOKENS - 1u) {
                    m.flags |= QSA_BLK_FLAG_SEALED;
                    if (tk_cfg_.eager_nvme_mirror && nvme_enabled_) {
                        eager_sealed_pids.push_back(pid);
                    }
                } else {
                    m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_SEALED);
                }

                // Coalesced bulk async Tier-1 VRAM update:
                //  - Always keep already-T1-resident blocks coherent
                //  - Always fill FREE Tier-1 VRAM slots (t1_free_slots_.size() > tail_reserve -> 0 evictions,
                //    unlocks 100% all_resident_t1 zero-sort GPU prefill fast path!)
                //  - Always ensure sinks + final tail_must blocks reside in T1 (reserving slots to avoid churn!)
                if (t1_capacity_blocks_ > 0) {
                    if (m.t1_slot >= 0) {
                        if (sub_count == 1u) {
                            if (!flush_t1_run()) return false;
                            if (!copy_token_h2d_compute(m.t1_slot, sub_start,
                                                        blk->k_tok(sub_start), blk->v_tok(sub_start))) {
                                err = "write_kv_and_indexer_batch: Tier-1 token H2D failed";
                                return false;
                            }
                        } else {
                            if (!enqueue_t1_block_coalesced(m.t1_slot, blk)) {
                                if (err.empty()) err = "write_kv_and_indexer_batch: Tier-1 block H2D update failed";
                                return false;
                            }
                        }
                    } else if (t1_free_slots_.size() > tail_reserve ||
                               blk_id < eff_sink_blocks_ ||
                               blk_id >= t1_recent_start) {
                        if (t1_free_slots_.empty()) {
                            if (!flush_t1_run()) return false;
                        }
                        const int32_t sl = alloc_t1_slot(err);
                        if (sl < 0) {
                            (void)flush_t1_run();
                            return false;
                        }
                        if (!enqueue_t1_block_coalesced(sl, blk)) {
                            t1_free_slots_.push_back(sl);
                            if (err.empty()) err = "write_kv_and_indexer_batch: Tier-1 block H2D upload failed";
                            return false;
                        }
                        m.t1_slot = sl;
                        m.flags |= QSA_BLK_FLAG_CLOCK_REF;
                        t1_slot_to_phys_[static_cast<size_t>(sl)] = pid;
                        ++t1_promotion_epoch_;
                    }
                    if (m.t1_slot < 0) {
                        ls.all_t1_valid       = true;
                        ls.all_t1_value       = false;
                        ls.all_t1_promo_epoch = t1_promotion_epoch_;
                    }
                }
            } else if (t1_capacity_blocks_ > 0) {
                // Tier-2 shrunk to 0 slabs: write via Tier-1 asynchronously on compute_stream
                if (m.t1_slot >= 0) {
                    if (sub_count == QSA_TIERED_BLOCK_TOKENS) {
                        QsaKvBlockFP16 tmp{};
                        for (uint32_t sub = 0; sub < QSA_TIERED_BLOCK_TOKENS; ++sub) {
                            const size_t t_idx = static_cast<size_t>((blk_first_pos + sub) - base_pos);
                            convert_f32_to_f16_row(k_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                                   tmp.k_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                            convert_f32_to_f16_row(v_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                                   tmp.v_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                        }
                        if (!copy_block_h2d(m.t1_slot, &tmp, /*overlap_copy_stream=*/false, /*src_is_pinned=*/false)) {
                            err = "write_kv_and_indexer_batch: Tier-1 direct block write failed";
                            return false;
                        }
                    } else {
                        uint16_t k16[QSA_TIERED_KV_ELEMS_TOK];
                        uint16_t v16[QSA_TIERED_KV_ELEMS_TOK];
                        for (uint32_t sub = sub_start; sub <= sub_end; ++sub) {
                            const size_t t_idx = static_cast<size_t>((blk_first_pos + sub) - base_pos);
                            convert_f32_to_f16_row(k_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK, k16, QSA_TIERED_KV_ELEMS_TOK);
                            convert_f32_to_f16_row(v_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK, v16, QSA_TIERED_KV_ELEMS_TOK);
                            if (!copy_token_h2d_compute(m.t1_slot, sub, k16, v16)) {
                                err = "write_kv_and_indexer_batch: Tier-1 direct token write failed";
                                return false;
                            }
                        }
                    }
                } else {
                    QsaKvBlockFP16 tmp{};
                    if (need_load && (m.flags & QSA_BLK_FLAG_ON_NVME)) {
                        if (!nvme_read_single_sync(pid, &tmp, err)) return false;
                    }
                    for (uint32_t sub = sub_start; sub <= sub_end; ++sub) {
                        const size_t t_idx = static_cast<size_t>((blk_first_pos + sub) - base_pos);
                        convert_f32_to_f16_row(k_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                               tmp.k_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                        convert_f32_to_f16_row(v_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                               tmp.v_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                    }
                    if (!ensure_phys_in_t1(pid, &tmp, err, /*overlap_copy_stream=*/false, /*src_is_pinned=*/false)) {
                        return false;
                    }
                }
                m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_CLOCK_REF;
                m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_ON_NVME);
                if (sub_end == QSA_TIERED_BLOCK_TOKENS - 1u) {
                    m.flags |= QSA_BLK_FLAG_SEALED;
                } else {
                    m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_SEALED);
                }
            } else if (nvme_enabled_) {
                // Both T1 and T2 are 0: direct read-modify-write to Tier-3 NVMe
                QsaKvBlockFP16 tmp{};
                if (need_load && (m.flags & QSA_BLK_FLAG_ON_NVME)) {
                    if (!nvme_read_single_sync(pid, &tmp, err)) return false;
                }
                for (uint32_t sub = sub_start; sub <= sub_end; ++sub) {
                    const size_t t_idx = static_cast<size_t>((blk_first_pos + sub) - base_pos);
                    convert_f32_to_f16_row(k_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                           tmp.k_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                    convert_f32_to_f16_row(v_f32 + t_idx * QSA_TIERED_KV_ELEMS_TOK,
                                           tmp.v_tok(sub), QSA_TIERED_KV_ELEMS_TOK);
                }
                std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> one{{pid, &tmp}};
                if (!nvme_write_batch_iocp(one, 1, err)) return false;
                m.flags |= QSA_BLK_FLAG_ON_NVME;
                m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
                if (sub_end == QSA_TIERED_BLOCK_TOKENS - 1u) {
                    m.flags |= QSA_BLK_FLAG_SEALED;
                } else {
                    m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_SEALED);
                }
            } else {
                err = "write_kv_and_indexer_batch: no storage tier available";
                return false;
            }
        }

        if (!flush_t1_run()) return false;
        if (end_pos + 1u > ls.n_tokens) ls.n_tokens = end_pos + 1u;

        // Batched LBA-sorted eager NVMe mirror (filters out blocks already flushed by T2 eviction during loop!)
        if (!eager_sealed_pids.empty()) {
            std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> jobs;
            jobs.reserve(eager_sealed_pids.size());
            for (uint32_t pid : eager_sealed_pids) {
                if (pid >= phys_meta_.size()) continue;
                const auto& m = phys_meta_[pid];
                if (m.t2_slot >= 0 && (m.flags & QSA_BLK_FLAG_SEALED) && (m.flags & QSA_BLK_FLAG_DIRTY_NVME)) {
                    jobs.emplace_back(pid, t2_block_ptr(m.t2_slot));
                }
            }
            if (!jobs.empty()) {
                std::sort(jobs.begin(), jobs.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                if (!nvme_write_batch_iocp(jobs, tk_cfg_.prefill_iocp_qd, err)) return false;
                for (const auto& jb : jobs) {
                    auto& m = phys_meta_[jb.first];
                    m.flags |= QSA_BLK_FLAG_ON_NVME;
                    m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
                }
            }
        }
    }

    return true;
}

bool TieredKvCache::read_block_f16(uint32_t slot_id, uint32_t model_layer, uint32_t logical_blk,
                                   QsaKvBlockFP16& out_blk, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer is not a QSA layer"; return false; }

    const auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    if (logical_blk >= ls.blk_to_phys.size() || ls.blk_to_phys[logical_blk] == QSA_INVALID_PHYS_ID) {
        err = "Requested logical KV block " + std::to_string(logical_blk) + " not written";
        return false;
    }

    const uint32_t pid = ls.blk_to_phys[logical_blk];
    auto& m = phys_meta_[pid];
    m.last_step = ++step_clock_;
    m.flags |= QSA_BLK_FLAG_CLOCK_REF;

    if (m.t2_slot >= 0) {
        std::memcpy(&out_blk, t2_block_ptr(m.t2_slot), QSA_TIERED_BLOCK_BYTES);
        stats_.t2_hits += 1;
        return true;
    }
    if (m.t1_slot >= 0) {
        if (!copy_block_d2h(&out_blk, m.t1_slot)) {
            err = "TieredKvCache: read_block_f16 D2H failed";
            return false;
        }
        stats_.t1_hits += 1;
        return true;
    }
    if (m.flags & QSA_BLK_FLAG_ON_NVME) {
        stats_.t3_nvme_misses += 1;
        if (t2_capacity_blocks_ > 0) {
            if (!ensure_phys_in_t2(pid, true, err)) return false;
            std::memcpy(&out_blk, t2_block_ptr(m.t2_slot), QSA_TIERED_BLOCK_BYTES);
            return true;
        }
        return nvme_read_single_sync(pid, &out_blk, err);
    }

    err = "TieredKvCache: block missing from all 3 tiers";
    return false;
}

bool TieredKvCache::read_kv_f32(uint32_t slot_id, uint32_t model_layer, uint32_t tok_idx,
                                float* k_f32_512, float* v_f32_512, std::string& err) {
    QsaKvBlockFP16 blk{};
    const uint32_t logical_blk = tok_idx / QSA_TIERED_BLOCK_TOKENS;
    const uint32_t sub         = tok_idx % QSA_TIERED_BLOCK_TOKENS;
    if (!read_block_f16(slot_id, model_layer, logical_blk, blk, err)) return false;
    const uint16_t* kt = blk.k_tok(sub);
    const uint16_t* vt = blk.v_tok(sub);
    for (uint32_t i = 0; i < QSA_TIERED_KV_ELEMS_TOK; ++i) {
        k_f32_512[i] = fp16_to_fp32(kt[i]);
        v_f32_512[i] = fp16_to_fp32(vt[i]);
    }
    return true;
}

// ============================================================================
// 8.0x Lossless QSA Indexer + ROLLBACK_RING = 32
// ============================================================================

bool TieredKvCache::append_indexer_k(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                                     const float* k_raw_128, const float* idx_k_norm_128, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer is not a QSA layer"; return false; }
    if (pos >= max_ctx_) { err = "Indexer position exceeds max_ctx"; return false; }

    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    if (!sync_idx_raw_dev_to_host_unlocked(ls, err)) return false;
    const uint32_t D   = QSA_TIERED_INDEXER_DIM; // 128
    const uint32_t sub = pos % QSA_TIERED_BLOCK_TOKENS;

    // Store raw key in rollback ring (32) and active tail buffer (4)
    std::memcpy(ls.recent_raw_k.data() + static_cast<size_t>(pos % QSA_TIERED_ROLLBACK_RING) * D,
                k_raw_128, D * sizeof(float));
    std::memcpy(ls.tail_raw_k.data() + static_cast<size_t>(sub) * D,
                k_raw_128, D * sizeof(float));
    ls.tail_count = sub + 1u;

    // When a 4-token block completes, compute exact pooled key:
    //   mean(4 raw keys) -> RMSNorm(idx_k_norm) -> IMRoPE(first_pos, n_rot=64) -> FP16 [128]
    if (sub == QSA_TIERED_BLOCK_TOKENS - 1u) {
        const uint32_t blk_id = pos / QSA_TIERED_BLOCK_TOKENS;
        float pooled[QSA_TIERED_INDEXER_DIM] = {};
        for (uint32_t r = 0; r < QSA_TIERED_BLOCK_TOKENS; ++r) {
            const float* rk = ls.tail_raw_k.data() + static_cast<size_t>(r) * D;
            for (uint32_t j = 0; j < D; ++j) pooled[j] += rk[j];
        }
        const float inv_k = 1.0f / static_cast<float>(QSA_TIERED_BLOCK_TOKENS);
        for (uint32_t j = 0; j < D; ++j) pooled[j] *= inv_k;

        rms_norm_1d(pooled, idx_k_norm_128, D, cfg_.rms_norm_eps);
        const int32_t first_pos = static_cast<int32_t>(pos - (QSA_TIERED_BLOCK_TOKENS - 1u));
        apply_text_imrope_64(pooled, first_pos, cfg_.rope_n_rot, cfg_.rope_freq_base);

        uint16_t pooled_f16[QSA_TIERED_INDEXER_DIM];
        convert_f32_to_f16_row(pooled, pooled_f16, D);

        if (!ls.pooled_keys_host.empty()) {
            std::memcpy(ls.pooled_keys_host.data() + static_cast<size_t>(blk_id) * D,
                        pooled_f16, QSA_TIERED_INDEXER_BYTES);
        } else if (ls.d_pooled_keys != 0 && cuda_ && cuda_->is_ready()) {
            const CUdeviceptr_t dst = ls.d_pooled_keys + static_cast<uint64_t>(blk_id) * QSA_TIERED_INDEXER_BYTES;
            if (!upload_single_indexer_key_async(dst, pooled_f16)) {
                err = "append_indexer_k: failed async H2D upload of pooled key";
                return false;
            }
        }
        ls.pool_first_pos[blk_id] = first_pos;
        ls.tail_count = 0;
    }
    ls.gpu_idx_raw_dirty_host = true;
    return true;
}

bool TieredKvCache::select_top_blocks_cpu(uint32_t slot_id, uint32_t model_layer,
                                          const float* q_idx_4x128, uint32_t cur_pos,
                                          std::vector<uint32_t>& out_top_blocks,
                                          uint32_t& out_tail_start, uint32_t& out_tail_count,
                                          std::string& err) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_top_blocks.clear();
    out_tail_start = 0;
    out_tail_count = 0;
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer is not a QSA layer"; return false; }

    const auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    const uint32_t kpool   = cfg_.indexer_kpool;     // 4
    const uint32_t D       = cfg_.indexer_head_dim;  // 128
    const uint32_t n_heads = cfg_.indexer_n_head;    // 4
    const uint32_t n_top   = cfg_.qsa_n_top_pools(); // 512

    const uint32_t n_vis   = cur_pos + 1u;
    const uint32_t n_pools = n_vis / kpool;
    const uint32_t n_tail  = n_vis % kpool;
    out_tail_start = n_pools * kpool;
    out_tail_count = n_tail;

    if (n_pools <= n_top) {
        out_top_blocks.resize(n_pools);
        std::iota(out_top_blocks.begin(), out_top_blocks.end(), 0u);
        return true;
    }

    // Access host pooled keys (or D2H if GPU-only indexer)
    std::vector<uint16_t> tmp_gpu_keys;
    const uint16_t* keys_ptr = nullptr;
    if (!ls.pooled_keys_host.empty()) {
        keys_ptr = ls.pooled_keys_host.data();
    } else if (ls.d_pooled_keys != 0 && cuda_ && cuda_->is_ready()) {
        tmp_gpu_keys.resize(static_cast<size_t>(n_pools) * D);
        if (!cuda_->d2h(tmp_gpu_keys.data(), ls.d_pooled_keys, tmp_gpu_keys.size() * sizeof(uint16_t))) {
            err = "select_top_blocks_cpu: D2H of GPU indexer keys failed";
            return false;
        }
        keys_ptr = tmp_gpu_keys.data();
    } else {
        err = "select_top_blocks_cpu: no indexer key buffer available";
        return false;
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<std::pair<float, uint32_t>> scored(n_pools);
    for (uint32_t b = 0; b < n_pools; ++b) {
        const uint16_t* kb = keys_ptr + static_cast<size_t>(b) * D;
        float k_f32[128];
        for (uint32_t j = 0; j < D; ++j) k_f32[j] = fp16_to_fp32(kb[j]);
        float total = 0.0f;
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* qh = q_idx_4x128 + static_cast<size_t>(h) * D;
            float dot = 0.0f;
            for (uint32_t j = 0; j < D; ++j) dot += qh[j] * k_f32[j];
            if (dot > 0.0f) total += dot * scale;
        }
        scored[b] = {total, b};
    }

    std::nth_element(scored.begin(), scored.begin() + n_top, scored.end(),
                     [](const auto& a, const auto& b) {
                         return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                     });

    out_top_blocks.resize(n_top);
    for (uint32_t i = 0; i < n_top; ++i) out_top_blocks[i] = scored[i].second;
    std::sort(out_top_blocks.begin(), out_top_blocks.end());
    return true;
}

CUdeviceptr_t TieredKvCache::indexer_keys_device_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return 0;
    const int32_t q = qsa_layer_index(model_layer);
    return (q >= 0) ? slots_[slot_id].layers[static_cast<size_t>(q)].d_pooled_keys : 0;
}

CUdeviceptr_t TieredKvCache::indexer_tail_raw_device_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return 0;
    const int32_t q = qsa_layer_index(model_layer);
    return (q >= 0) ? slots_[slot_id].layers[static_cast<size_t>(q)].d_tail_raw_k : 0;
}

CUdeviceptr_t TieredKvCache::indexer_recent_raw_device_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return 0;
    const int32_t q = qsa_layer_index(model_layer);
    return (q >= 0) ? slots_[slot_id].layers[static_cast<size_t>(q)].d_recent_raw_k : 0;
}

const uint16_t* TieredKvCache::indexer_keys_host_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return nullptr;
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return nullptr;
    const auto& v = slots_[slot_id].layers[static_cast<size_t>(q)].pooled_keys_host;
    return v.empty() ? nullptr : v.data();
}

uint32_t TieredKvCache::indexer_num_complete_blocks(uint32_t slot_id, uint32_t model_layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return 0;
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return 0;
    return slots_[slot_id].layers[static_cast<size_t>(q)].n_tokens / QSA_TIERED_BLOCK_TOKENS;
}

// ============================================================================
// Wave 6 Zero-Sync GPU-Direct Tier-1 KV & Indexer Accounting (CUDA Graph!)
// ============================================================================

QsaKvBlockFP16* TieredKvCache::sim_vram_block_ptr(int32_t t1_slot) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!sim_vram_active_ || t1_slot < 0 || static_cast<size_t>(t1_slot) >= sim_vram_pool_.size()) {
        return nullptr;
    }
    return &sim_vram_pool_[static_cast<size_t>(t1_slot)];
}

bool TieredKvCache::is_layer_all_t1_resident(uint32_t slot_id, uint32_t model_layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return false;
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return false;
    return check_layer_all_t1_unlocked(slots_[slot_id].layers[static_cast<size_t>(q)]);
}

bool TieredKvCache::export_layer_blk_to_t1(uint32_t slot_id, uint32_t model_layer,
                                           int32_t* out_slots, uint32_t max_blocks,
                                           uint32_t& out_n_blocks) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    out_n_blocks = 0;
    if (!initialized_ || slot_id >= slots_.size() || (!out_slots && max_blocks > 0)) return false;
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return false;
    const auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(ls.blk_to_phys.size(), max_blocks));
    out_n_blocks = n;
    bool all_t1 = (n == ls.blk_to_phys.size()) && (t1_capacity_blocks_ > 0 || n == 0);
    for (uint32_t b = 0; b < n; ++b) {
        const uint32_t pid = ls.blk_to_phys[b];
        const int32_t ts = (pid != QSA_INVALID_PHYS_ID && pid < phys_meta_.size()) ? phys_meta_[pid].t1_slot : -1;
        out_slots[b] = ts;
        if (ts < 0) all_t1 = false;
    }
    return all_t1;
}

bool TieredKvCache::prepare_gpu_direct_kv_step(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                                               int32_t& out_t1_slot, bool& out_all_t1_resident,
                                               std::string& err) {
    int32_t ignored_slot1 = -1;
    return prepare_gpu_direct_kv_batch(slot_id, model_layer, pos, 1u,
                                       out_t1_slot, ignored_slot1, out_all_t1_resident, err);
}

bool TieredKvCache::commit_gpu_direct_kv_step(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                                              std::string& err) {
    return commit_gpu_direct_kv_batch(slot_id, model_layer, pos, 1u, err);
}

bool TieredKvCache::prepare_gpu_direct_kv_batch(uint32_t slot_id, uint32_t model_layer,
                                                uint32_t base_pos, uint32_t count,
                                                int32_t& out_t1_slot0, int32_t& out_t1_slot1,
                                                bool& out_all_t1_resident, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    out_t1_slot0        = -1;
    out_t1_slot1        = -1;
    out_all_t1_resident = false;

    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer " + std::to_string(model_layer) + " is not a QSA layer"; return false; }
    if (count == 0) {
        out_all_t1_resident = check_layer_all_t1_unlocked(slots_[slot_id].layers[static_cast<size_t>(q)]);
        return true;
    }
    if (base_pos >= max_ctx_ || count > max_ctx_ - base_pos) {
        err = "prepare_gpu_direct_kv_batch: range exceeds max_ctx";
        return false;
    }
    if (t1_capacity_blocks_ == 0 || (d_t1_pool_ == 0 && !sim_vram_active_)) {
        // Tier-1 VRAM disabled -> signal caller cleanly to use normal CPU write_kv path
        return true;
    }

    const uint32_t end_pos   = base_pos + count - 1u;
    const uint32_t first_blk = base_pos / QSA_TIERED_BLOCK_TOKENS;
    const uint32_t last_blk  = end_pos / QSA_TIERED_BLOCK_TOKENS;
    if (last_blk - first_blk > 1u) {
        err = "prepare_gpu_direct_kv_batch: span covers > 2 logical blocks (expected M <= 4)";
        return false;
    }

    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    // One-time prefill->decode transition sync for GPU Indexer raw tail/recent ring (0 cost in steady decode!)
    if (ls.gpu_idx_raw_dirty_host) {
        if (!sync_idx_raw_host_to_dev_unlocked(ls, err)) return false;
    }
    order_compute_after_all_copy_events();

    if (last_blk >= ls.blk_to_phys.size()) {
        ls.blk_to_phys.resize(static_cast<size_t>(last_blk) + 1u, QSA_INVALID_PHYS_ID);
    }

    uint32_t temp_pinned_pid = QSA_INVALID_PHYS_ID;
    auto release_temp_pin = [&]() {
        if (temp_pinned_pid != QSA_INVALID_PHYS_ID) {
            unpin_fetch_phys(temp_pinned_pid);
            temp_pinned_pid = QSA_INVALID_PHYS_ID;
        }
    };

    int32_t slots_out[2] = {-1, -1};
    for (uint32_t bi = 0; bi <= (last_blk - first_blk); ++bi) {
        const uint32_t blk_id    = first_blk + bi;
        const uint32_t sub_start = (blk_id == first_blk) ? (base_pos % QSA_TIERED_BLOCK_TOKENS) : 0u;

        bool newly_allocated = false;
        if (ls.blk_to_phys[blk_id] == QSA_INVALID_PHYS_ID) {
            ls.blk_to_phys[blk_id] = alloc_phys_block();
            newly_allocated = true;
        } else if (!cow_block_if_shared(ls, blk_id, err)) {
            release_temp_pin();
            return false;
        }

        const uint32_t pid = ls.blk_to_phys[blk_id];
        auto& m = phys_meta_[pid];
        m.last_step = ++step_clock_;

        if (blk_id < eff_sink_blocks_) {
            m.flags |= QSA_BLK_FLAG_PINNED_SINK;
        }
        m.flags |= QSA_BLK_FLAG_PINNED_RECENT;
        if (blk_id >= eff_recent_blocks_) {
            const uint32_t expire_blk = blk_id - eff_recent_blocks_;
            if (expire_blk >= eff_sink_blocks_ && expire_blk < ls.blk_to_phys.size()) {
                const uint32_t old_pid = ls.blk_to_phys[expire_blk];
                if (old_pid != QSA_INVALID_PHYS_ID && phys_meta_[old_pid].refcount == 1) {
                    phys_meta_[old_pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_PINNED_RECENT);
                }
            }
        }

        // Ensure block resides in Tier-1 VRAM BEFORE detaching stale Tier-2 copy!
        if (m.t1_slot < 0) {
            const bool need_prefix = (!newly_allocated && sub_start > 0);
            if (need_prefix) {
                if (m.t2_slot >= 0) {
                    if (!ensure_phys_in_t1(pid, t2_block_ptr(m.t2_slot), err,
                                           /*overlap_copy_stream=*/false, /*src_is_pinned=*/false)) {
                        release_temp_pin();
                        return false;
                    }
                } else if (m.flags & QSA_BLK_FLAG_ON_NVME) {
                    QsaKvBlockFP16 tmp{};
                    if (!nvme_read_single_sync(pid, &tmp, err) ||
                        !ensure_phys_in_t1(pid, &tmp, err,
                                           /*overlap_copy_stream=*/false, /*src_is_pinned=*/false)) {
                        release_temp_pin();
                        return false;
                    }
                } else {
                    const int32_t sl = alloc_t1_slot(err);
                    if (sl < 0) { release_temp_pin(); return false; }
                    m.t1_slot = sl;
                    t1_slot_to_phys_[static_cast<size_t>(sl)] = pid;
                    ++t1_promotion_epoch_;
                }
            } else {
                // Brand-new or sub_start==0 block: allocate T1 VRAM slot directly (ZERO H2D upload!)
                const int32_t sl = alloc_t1_slot(err);
                if (sl < 0) { release_temp_pin(); return false; }
                m.t1_slot = sl;
                t1_slot_to_phys_[static_cast<size_t>(sl)] = pid;
                ++t1_promotion_epoch_;
            }
        }

        // Detach any stale Tier-2 mirror so Tier-1 VRAM is the sole authoritative copy!
        // If Tier-1 ever evicts this block later, alloc_t1_slot() sees t2_slot < 0 && DIRTY_NVME
        // and lazily D2Hs the exact GPU-written block into Tier-2 RAM (or Tier-3 NVMe) with 0 bit errors!
        if (m.t2_slot >= 0) {
            t2_slot_to_phys_[static_cast<size_t>(m.t2_slot)] = QSA_INVALID_PHYS_ID;
            t2_free_slots_.push_back(m.t2_slot);
            m.t2_slot = -1;
        }
        m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_CLOCK_REF;
        m.flags &= static_cast<uint8_t>(~(QSA_BLK_FLAG_ON_NVME | QSA_BLK_FLAG_SEALED));

        slots_out[bi] = m.t1_slot;
        // Temporarily hard-pin first block while allocating second block across boundary so it cannot be evicted!
        if (bi == 0 && last_blk > first_blk) {
            pin_fetch_phys(pid);
            temp_pinned_pid = pid;
        }
    }
    release_temp_pin();

    out_t1_slot0        = slots_out[0];
    out_t1_slot1        = (last_blk > first_blk) ? slots_out[1] : -1;
    out_all_t1_resident = check_layer_all_t1_unlocked(ls);
    return true;
}

bool TieredKvCache::commit_gpu_direct_kv_batch(uint32_t slot_id, uint32_t model_layer,
                                               uint32_t base_pos, uint32_t count,
                                               std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer " + std::to_string(model_layer) + " is not a QSA layer"; return false; }
    if (count == 0) return true;
    if (base_pos >= max_ctx_ || count > max_ctx_ - base_pos) {
        err = "commit_gpu_direct_kv_batch: range exceeds max_ctx";
        return false;
    }

    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    const uint32_t end_pos   = base_pos + count - 1u;
    const uint32_t first_blk = base_pos / QSA_TIERED_BLOCK_TOKENS;
    const uint32_t last_blk  = end_pos / QSA_TIERED_BLOCK_TOKENS;

    for (uint32_t blk_id = first_blk; blk_id <= last_blk; ++blk_id) {
        if (blk_id >= ls.blk_to_phys.size() || ls.blk_to_phys[blk_id] == QSA_INVALID_PHYS_ID) {
            err = "commit_gpu_direct_kv_batch: block " + std::to_string(blk_id) + " was not prepared";
            return false;
        }
        const uint32_t pid = ls.blk_to_phys[blk_id];
        auto& m = phys_meta_[pid];
        if (m.t1_slot < 0) {
            err = "commit_gpu_direct_kv_batch: block " + std::to_string(blk_id) + " missing from Tier-1 VRAM";
            return false;
        }
        const uint32_t sub_end = (blk_id == last_blk) ? (end_pos % QSA_TIERED_BLOCK_TOKENS)
                                                      : (QSA_TIERED_BLOCK_TOKENS - 1u);
        if (sub_end == QSA_TIERED_BLOCK_TOKENS - 1u) {
            m.flags |= QSA_BLK_FLAG_SEALED;
            if (blk_id < ls.pool_first_pos.size()) {
                ls.pool_first_pos[blk_id] = static_cast<int32_t>(blk_id * QSA_TIERED_BLOCK_TOKENS);
            }
        } else {
            m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_SEALED);
        }
        m.last_step = ++step_clock_;
    }

    if (end_pos + 1u > ls.n_tokens) ls.n_tokens = end_pos + 1u;
    ls.tail_count = ls.n_tokens % QSA_TIERED_BLOCK_TOKENS;
    if (ls.d_tail_raw_k != 0 && ls.d_recent_raw_k != 0) {
        ls.gpu_idx_raw_dirty_dev = true;
    }
    return true;
}

// ============================================================================
// 0-ULP MTP Rollback Across Block Boundaries
// ============================================================================

bool TieredKvCache::truncate_qsa(uint32_t slot_id, uint32_t model_layer, uint32_t new_len, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return true;

    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    // Release any active fetch pins on all channels of this layer first
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        unpin_layer_channel_unlocked(ls, ch);
    }

    const uint32_t old_n_tokens = ls.n_tokens;
    if (new_len >= old_n_tokens) return true;

    const uint32_t rem      = new_len % QSA_TIERED_BLOCK_TOKENS;
    const uint32_t base_pos = new_len - rem;
    if (rem > 0 && old_n_tokens > base_pos && (old_n_tokens - base_pos) > QSA_TIERED_ROLLBACK_RING) {
        err = "truncate_qsa rollback span " + std::to_string(old_n_tokens - base_pos) +
              " exceeds ROLLBACK_RING (" + std::to_string(QSA_TIERED_ROLLBACK_RING) + ")";
        return false;
    }

    static_assert(QSA_TIERED_ROLLBACK_RING % QSA_TIERED_BLOCK_TOKENS == 0,
                  "ROLLBACK_RING must be a multiple of BLOCK_TOKENS so GPU D2D rollback never wraps");
    const uint32_t D = QSA_TIERED_INDEXER_DIM;

    // Zero-sync 0-ULP GPU-resident rollback fast path: base_pos % 4 == 0 and ROLLBACK_RING == 32,
    // so [(base_pos % 32) .. (base_pos % 32) + rem - 1] is strictly contiguous in d_recent_raw_k!
    bool gpu_idx_rolled_back = false;
    if (ls.gpu_idx_raw_dirty_dev && cuda_ && cuda_->is_ready() &&
        ls.d_tail_raw_k != 0 && ls.d_recent_raw_k != 0) {
        bool ok_d2d = true;
        if (rem > 0) {
            const uint64_t src_off = static_cast<uint64_t>(base_pos % QSA_TIERED_ROLLBACK_RING) * D * sizeof(float);
            const size_t   nbytes  = static_cast<size_t>(rem) * D * sizeof(float);
            ok_d2d = cuda_->d2d_async(ls.d_tail_raw_k, ls.d_recent_raw_k + src_off, nbytes, cuda_->compute_stream());
        }
        if (ok_d2d) {
            gpu_idx_rolled_back       = true;
            ls.gpu_idx_raw_dirty_dev  = true;
            ls.gpu_idx_raw_dirty_host = false;
        }
    }
    if (!gpu_idx_rolled_back) {
        // Pull GPU-direct rollback ring if GPU q4_indexer_append_k_f16 wrote newer raw keys
        if (!sync_idx_raw_dev_to_host_unlocked(ls, err)) return false;

        // Reconstruct exact incomplete tail raw keys from ROLLBACK_RING = 32
        for (uint32_t r = 0; r < rem; ++r) {
            const uint32_t p = base_pos + r;
            std::memcpy(ls.tail_raw_k.data() + static_cast<size_t>(r) * D,
                        ls.recent_raw_k.data() + static_cast<size_t>(p % QSA_TIERED_ROLLBACK_RING) * D,
                        D * sizeof(float));
        }
        ls.gpu_idx_raw_dirty_host = true;
        if (cuda_ && cuda_->is_ready() && ls.d_tail_raw_k != 0 && ls.d_recent_raw_k != 0) {
            if (!sync_idx_raw_host_to_dev_unlocked(ls, err)) return false;
        }
    }
    ls.tail_count   = rem;
    ls.n_tokens     = new_len;
    ls.all_t1_valid = false;

    // Discard and release all logical blocks beyond keep_blocks
    const uint32_t keep_blocks = (new_len + QSA_TIERED_BLOCK_TOKENS - 1u) / QSA_TIERED_BLOCK_TOKENS;
    for (size_t b = keep_blocks; b < ls.blk_to_phys.size(); ++b) {
        if (ls.blk_to_phys[b] != QSA_INVALID_PHYS_ID) {
            release_phys_block(ls.blk_to_phys[b]);
            ls.blk_to_phys[b] = QSA_INVALID_PHYS_ID;
        }
    }
    if (ls.blk_to_phys.size() > keep_blocks) {
        ls.blk_to_phys.resize(keep_blocks);
    }

    // Unseal partial boundary block cleanly so speculative tokens on NVMe NEVER pollute subsequent seals,
    // while strictly preserving valid prefix sub-tokens [0..rem-1] across ALL tier configs (incl. t2_cap == 0!).
    if (rem > 0 && keep_blocks > 0) {
        const uint32_t bnd = keep_blocks - 1u;
        if (ls.blk_to_phys[bnd] != QSA_INVALID_PHYS_ID) {
            if (!cow_block_if_shared(ls, bnd, err)) return false;
            const uint32_t pid = ls.blk_to_phys[bnd];
            auto& m = phys_meta_[pid];

            const size_t kv_bytes = QSA_TIERED_KV_ELEMS_TOK * sizeof(uint16_t);
            uint16_t zeros[QSA_TIERED_KV_ELEMS_TOK] = {};

            if (m.t1_slot >= 0 && m.t2_slot < 0) {
                // Zero-D2H fast path for GPU-direct T1-authoritative block: scrub [rem..3] directly in T1 VRAM!
                for (uint32_t sub = rem; sub < QSA_TIERED_BLOCK_TOKENS; ++sub) {
                    if (!copy_token_h2d_compute(m.t1_slot, sub, zeros, zeros)) {
                        err = "truncate_qsa: Tier-1 zeroing H2D failed (T1-direct block)";
                        return false;
                    }
                }
                m.flags &= static_cast<uint8_t>(~(QSA_BLK_FLAG_SEALED | QSA_BLK_FLAG_ON_NVME));
                m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_PINNED_RECENT;
            } else if (t2_capacity_blocks_ > 0) {
                // Case A: Tier-2 RAM available -> load valid prefix [0..rem-1] back into RAM before clearing ON_NVME!
                if (m.t2_slot < 0) {
                    if (!ensure_phys_in_t2(pid, true, err)) return false;
                }
                m.flags &= static_cast<uint8_t>(~(QSA_BLK_FLAG_SEALED | QSA_BLK_FLAG_ON_NVME));
                m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_PINNED_RECENT;

                QsaKvBlockFP16* blk = t2_block_ptr(m.t2_slot);
                for (uint32_t sub = rem; sub < QSA_TIERED_BLOCK_TOKENS; ++sub) {
                    std::memset(blk->k_tok(sub), 0, kv_bytes);
                    std::memset(blk->v_tok(sub), 0, kv_bytes);
                }
                if (m.t1_slot >= 0) {
                    for (uint32_t sub = rem; sub < QSA_TIERED_BLOCK_TOKENS; ++sub) {
                        if (!copy_token_h2d_compute(m.t1_slot, sub, zeros, zeros)) {
                            err = "truncate_qsa: Tier-1 zeroing H2D failed";
                            return false;
                        }
                    }
                }
            } else if (t1_capacity_blocks_ > 0) {
                // Case B: Tier-2 shrunk to 0 slabs, Tier-1 VRAM active -> load NVMe prefix into T1 BEFORE clearing ON_NVME!
                if (m.t1_slot < 0) {
                    QsaKvBlockFP16 tmp{};
                    if (m.flags & QSA_BLK_FLAG_ON_NVME) {
                        if (!nvme_read_single_sync(pid, &tmp, err)) return false;
                    }
                    for (uint32_t sub = rem; sub < QSA_TIERED_BLOCK_TOKENS; ++sub) {
                        std::memset(tmp.k_tok(sub), 0, kv_bytes);
                        std::memset(tmp.v_tok(sub), 0, kv_bytes);
                    }
                    if (!ensure_phys_in_t1(pid, &tmp, err, /*overlap_copy_stream=*/false, /*src_is_pinned=*/false)) {
                        return false;
                    }
                } else {
                    for (uint32_t sub = rem; sub < QSA_TIERED_BLOCK_TOKENS; ++sub) {
                        if (!copy_token_h2d_compute(m.t1_slot, sub, zeros, zeros)) {
                            err = "truncate_qsa: Tier-1 zeroing H2D failed (t2_cap==0)";
                            return false;
                        }
                    }
                }
                m.flags &= static_cast<uint8_t>(~(QSA_BLK_FLAG_SEALED | QSA_BLK_FLAG_ON_NVME));
                m.flags |= QSA_BLK_FLAG_DIRTY_NVME | QSA_BLK_FLAG_PINNED_RECENT;
            } else if (nvme_enabled_) {
                // Case C: Both Tier-1 & Tier-2 are 0 -> scrub [rem..3] and persist clean partial prefix on Tier-3 NVMe!
                QsaKvBlockFP16 tmp{};
                if (m.flags & QSA_BLK_FLAG_ON_NVME) {
                    if (!nvme_read_single_sync(pid, &tmp, err)) return false;
                }
                for (uint32_t sub = rem; sub < QSA_TIERED_BLOCK_TOKENS; ++sub) {
                    std::memset(tmp.k_tok(sub), 0, kv_bytes);
                    std::memset(tmp.v_tok(sub), 0, kv_bytes);
                }
                std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> one{{pid, &tmp}};
                if (!nvme_write_batch_iocp(one, 1, err)) return false;
                m.flags &= static_cast<uint8_t>(~(QSA_BLK_FLAG_SEALED | QSA_BLK_FLAG_DIRTY_NVME));
                m.flags |= QSA_BLK_FLAG_ON_NVME | QSA_BLK_FLAG_PINNED_RECENT;
            }
        }
    }

    // Re-establish PINNED_RECENT on the surviving tail window
    if (keep_blocks > 0 && eff_recent_blocks_ > 0) {
        const uint32_t start_b = (keep_blocks > eff_recent_blocks_) ? (keep_blocks - eff_recent_blocks_) : 0u;
        for (uint32_t b = start_b; b < keep_blocks; ++b) {
            const uint32_t pid = ls.blk_to_phys[b];
            if (pid != QSA_INVALID_PHYS_ID) phys_meta_[pid].flags |= QSA_BLK_FLAG_PINNED_RECENT;
        }
    }
    return true;
}

bool TieredKvCache::truncate_all_trunk_qsa(uint32_t slot_id, uint32_t new_len, std::string& err) {
    const uint32_t n_trunk = cfg_.n_layer();
    for (uint32_t il : qsa_model_layers_) {
        if (il < n_trunk) {
            if (!truncate_qsa(slot_id, il, new_len, err)) return false;
        }
    }
    return true;
}

// ============================================================================
// Indexer-First Async Overlap API (§5.3)
// ============================================================================

bool TieredKvCache::begin_fetch_top512_async(uint32_t slot_id, uint32_t model_layer,
                                             const uint32_t* top_block_ids, size_t n_blocks,
                                             std::string& err, bool prefill_mode,
                                             uint32_t prefetch_slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (slot_id >= max_slots_) { err = "Invalid slot_id"; return false; }
    if (prefetch_slot >= QSA_TIERED_PREFETCH_SLOTS) { err = "Invalid prefetch_slot (expected 0 or 1)"; return false; }
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) { err = "Layer is not a QSA layer"; return false; }
    const uint32_t ch = prefetch_slot;
    auto& pf = pending_fetch_[ch];
    if (pf.active) {
        err = "Previous begin_fetch_top512_async on prefetch_slot " + std::to_string(ch) +
              " was not drained by wait_and_gather_top512";
        return false;
    }

    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];

    // Automatically unpin previous gather pins for THIS channel only (sibling channel stays protected!)
    unpin_layer_channel_unlocked(ls, ch);

    pf = PendingFetchState{};
    pf.active      = true;
    pf.channel     = ch;
    pf.slot_id     = slot_id;
    pf.model_layer = model_layer;
    pf.qsa_idx     = q;
    pf.qd          = prefill_mode ? tk_cfg_.prefill_iocp_qd : tk_cfg_.decode_iocp_qd;
    pf.start_ms    = now_ms();

    if (n_blocks == 0) return true;

    pf.req_logical_blks.reserve(n_blocks);
    pf.req_phys_ids.reserve(n_blocks);
    ls.pinned_fetch_phys[ch].reserve(n_blocks);

    const uint32_t cur_step = ++step_clock_;

    // Pass 1: Resolve all logical -> physical blocks and stamp refcounted FLAG_PINNED_FETCH BEFORE any eviction!
    std::vector<uint32_t> unique_blks(top_block_ids, top_block_ids + n_blocks);
    std::sort(unique_blks.begin(), unique_blks.end());
    unique_blks.erase(std::unique(unique_blks.begin(), unique_blks.end()), unique_blks.end());

    for (uint32_t blk_id : unique_blks) {
        if (blk_id >= ls.blk_to_phys.size() || ls.blk_to_phys[blk_id] == QSA_INVALID_PHYS_ID) {
            unpin_layer_channel_unlocked(ls, ch);
            pf.active = false;
            err = "begin_fetch_top512_async: logical block " + std::to_string(blk_id) + " unallocated";
            return false;
        }
        const uint32_t pid = ls.blk_to_phys[blk_id];
        auto& m = phys_meta_[pid];
        pin_fetch_phys(pid);
        m.flags |= QSA_BLK_FLAG_CLOCK_REF;
        m.last_step = cur_step;
        if (m.hit_count < 255u) ++m.hit_count;

        pf.req_logical_blks.push_back(blk_id);
        pf.req_phys_ids.push_back(pid);
        ls.pinned_fetch_phys[ch].push_back(pid);
    }

    auto cleanup_pending_on_err = [&]() {
        for (uint32_t mi : pf.req_t3_miss_indices) {
            const uint32_t pid = pf.req_phys_ids[mi];
            if (pid < phys_meta_.size()) {
                phys_meta_[pid].flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_INFLIGHT_IO);
            }
        }
        unpin_layer_channel_unlocked(ls, ch);
        pf.active = false;
    };

    // Wait ONLY for THIS channel's prior copy_stream H2D before reusing channel ch's DMA ring half!
    wait_prior_copy_dma_complete(ch);

    // Pass 2: Classify Tier-1 hits, Tier-2 hits (kick off pinned async H2D!), and Tier-3 NVMe misses!
    const size_t n_req = pf.req_phys_ids.size();
    const uint32_t ring_base_blk = ch * ch_ring_blocks_;
    uint8_t* const ch_ring_ptr = dma_ring_base_
                                     ? (dma_ring_base_ + static_cast<size_t>(ring_base_blk) * QSA_TIERED_BLOCK_BYTES)
                                     : nullptr;
    const bool ring_fits_all = dma_ring_is_cuda_pinned_ && (ch_ring_blocks_ > 0) && (n_req <= ch_ring_blocks_);
    bool synced_comp_to_copy = false;
    auto ensure_comp_to_copy_ordered = [&]() {
        if (!synced_comp_to_copy && cuda_ && cuda_->is_ready() && cuda_->copy_stream() && ev_comp_to_copy_) {
            cuda_->record_event(ev_comp_to_copy_, cuda_->compute_stream());
            cuda_->wait_event(ev_comp_to_copy_, cuda_->copy_stream());
            synced_comp_to_copy = true;
        }
    };

    for (size_t i = 0; i < n_req; ++i) {
        const uint32_t pid = pf.req_phys_ids[i];
        auto& m = phys_meta_[pid];
        if (m.t1_slot >= 0) {
            pf.t1_hits     += 1;
            stats_.t1_hits += 1;
        } else if (m.t2_slot >= 0) {
            pf.t2_hits     += 1;
            stats_.t2_hits += 1;
            if (t1_capacity_blocks_ > 0) {
                ensure_comp_to_copy_ordered();
                if (ring_fits_all && ch_ring_ptr != nullptr) {
                    const uint32_t local_rslot = ch_ring_blocks_ - 1u - pf.t2_stage_cursor++;
                    auto* p_stage = reinterpret_cast<QsaKvBlockFP16*>(
                        ch_ring_ptr + static_cast<size_t>(local_rslot) * QSA_TIERED_BLOCK_BYTES);
                    std::memcpy(p_stage, t2_block_ptr(m.t2_slot), QSA_TIERED_BLOCK_BYTES);
                    if (!ensure_phys_in_t1(pid, p_stage, err,
                                           /*overlap_copy_stream=*/true, /*src_is_pinned=*/true, ch)) {
                        cleanup_pending_on_err();
                        return false;
                    }
                } else {
                    if (!ensure_phys_in_t1(pid, t2_block_ptr(m.t2_slot), err,
                                           /*overlap_copy_stream=*/true, /*src_is_pinned=*/false, ch)) {
                        cleanup_pending_on_err();
                        return false;
                    }
                }
            }
        } else if (m.flags & QSA_BLK_FLAG_INFLIGHT_IO) {
            // Sibling prefetch channel is already reading this exact physical block from NVMe -> share it!
            pf.depends_on_other_ch = true;
            pf.req_shared_inflight_idx.push_back(static_cast<uint32_t>(i));
        } else if (m.flags & QSA_BLK_FLAG_ON_NVME) {
            pf.t3_misses         += 1;
            stats_.t3_nvme_misses += 1;
            m.flags |= QSA_BLK_FLAG_INFLIGHT_IO;
            pf.req_t3_miss_indices.push_back(static_cast<uint32_t>(i));
        } else {
            cleanup_pending_on_err();
            err = "begin_fetch_top512_async: block phys_id=" + std::to_string(pid) + " absent from all tiers";
            return false;
        }
    }

    // Pass 3: Sort Tier-3 NVMe misses by LBA (phys_id ascending) and fire IOCP QD=16 / BG QD=64 pump!
    if (!pf.req_t3_miss_indices.empty()) {
        std::sort(pf.req_t3_miss_indices.begin(), pf.req_t3_miss_indices.end(),
                  [&](uint32_t ia, uint32_t ib) {
                      return pf.req_phys_ids[ia] < pf.req_phys_ids[ib];
                  });
        pf.miss_ring_slot.assign(pf.req_t3_miss_indices.size(), -1);
        const uint32_t other_ch = 1u - ch;
        const bool other_fg_inflight =
            pending_fetch_[other_ch].active && !pending_fetch_[other_ch].bg_submitted &&
            (pending_fetch_[other_ch].inflight_count > 0);
        const bool use_bg_pump = prefill_mode || other_fg_inflight;
        if (!submit_fetch_iocp_reads(ch, err, use_bg_pump)) {
            cleanup_pending_on_err();
            return false;
        }
    }

    return true;
}

bool TieredKvCache::wait_and_gather_top512(uint32_t slot_id, uint32_t model_layer,
                                           GatheredTopBlocks& out, std::string& err,
                                           uint32_t prefetch_slot) {
    std::lock_guard<std::mutex> lk(mu_);
    out = GatheredTopBlocks{};
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (prefetch_slot >= QSA_TIERED_PREFETCH_SLOTS) { err = "Invalid prefetch_slot"; return false; }
    const uint32_t ch = prefetch_slot;
    auto& pf = pending_fetch_[ch];
    if (!pf.active ||
        pf.slot_id != slot_id ||
        pf.model_layer != model_layer) {
        err = "wait_and_gather_top512: no matching pending fetch for slot/layer/prefetch_slot";
        return false;
    }

    const double wait_t0 = now_ms();

    // If any requested block was already in-flight on the sibling prefetch channel, drain it first!
    if (pf.depends_on_other_ch) {
        const uint32_t other_ch = 1u - ch;
        if (pending_fetch_[other_ch].active) {
            if (!drain_fetch_iocp_reads(other_ch, err)) {
                pf.active = false;
                return false;
            }
            if (copy_work_unrecorded_[other_ch]) {
                copy_work_unrecorded_[ch] = true;
            }
        }
    }

    // Drain any in-flight NVMe IOCP reads (or harvest completed BG prefill wave) and promote into T2/T1
    if (!drain_fetch_iocp_reads(ch, err)) {
        pf.active = false;
        return false;
    }

    // Ensure any shared in-flight blocks from sibling channel are resident in T1 if T1 is enabled
    if (!pf.req_shared_inflight_idx.empty() && t1_capacity_blocks_ > 0) {
        for (uint32_t req_idx : pf.req_shared_inflight_idx) {
            const uint32_t pid = pf.req_phys_ids[req_idx];
            auto& m = phys_meta_[pid];
            if (m.t1_slot < 0) {
                if (m.t2_slot >= 0) {
                    if (!ensure_phys_in_t1(pid, t2_block_ptr(m.t2_slot), err,
                                           /*overlap_copy_stream=*/true, /*src_is_pinned=*/false, ch)) {
                        pf.active = false;
                        return false;
                    }
                } else if (m.flags & QSA_BLK_FLAG_ON_NVME) {
                    QsaKvBlockFP16 tmp{};
                    if (!nvme_read_single_sync(pid, &tmp, err) ||
                        !ensure_phys_in_t1(pid, &tmp, err,
                                           /*overlap_copy_stream=*/true, /*src_is_pinned=*/false, ch)) {
                        pf.active = false;
                        return false;
                    }
                }
            }
        }
    }

    const double done_ms = now_ms();
    const double exposed_ms = done_ms - wait_t0;
    const double overlap_ms = done_ms - pf.start_ms;
    stats_.fetch_exposed_wait_ms  += exposed_ms;
    stats_.fetch_total_overlap_ms += overlap_ms;

    const size_t n_req = pf.req_phys_ids.size();
    out.slot_id          = slot_id;
    out.model_layer      = model_layer;
    out.n_blocks         = static_cast<uint32_t>(n_req);
    out.block_ids        = pf.req_logical_blks;
    out.t1_slots.resize(n_req, -1);
    out.t1_device_ptrs.resize(n_req, 0);
    out.host_ptrs.resize(n_req, nullptr);
    out.t1_hits          = pf.t1_hits;
    out.t2_hits          = pf.t2_hits;
    out.t3_misses        = pf.t3_misses;
    out.exposed_wait_ms  = exposed_ms;
    out.total_overlap_ms = overlap_ms;

    // Build reverse lookup for DMA ring fallback when T2 capacity == 0
    std::unordered_map<size_t, int32_t> req_to_ring;
    if (t2_capacity_blocks_ == 0 && !pf.req_t3_miss_indices.empty()) {
        for (size_t mi = 0; mi < pf.req_t3_miss_indices.size(); ++mi) {
            req_to_ring[pf.req_t3_miss_indices[mi]] = pf.miss_ring_slot[mi];
        }
    }

    for (size_t i = 0; i < n_req; ++i) {
        const uint32_t pid = pf.req_phys_ids[i];
        const auto& m = phys_meta_[pid];
        out.t1_slots[i] = m.t1_slot;
        if (m.t1_slot >= 0 && d_t1_pool_ != 0) {
            out.t1_device_ptrs[i] = d_t1_pool_ + static_cast<uint64_t>(m.t1_slot) * QSA_TIERED_BLOCK_BYTES;
        }
        if (m.t2_slot >= 0) {
            out.host_ptrs[i] = t2_block_ptr(m.t2_slot);
        } else if (m.t1_slot >= 0 && sim_vram_active_) {
            out.host_ptrs[i] = &sim_vram_pool_[static_cast<size_t>(m.t1_slot)];
        } else {
            auto it = req_to_ring.find(i);
            if (it != req_to_ring.end() && it->second >= 0) {
                out.host_ptrs[i] = reinterpret_cast<const QsaKvBlockFP16*>(
                    dma_ring_base_ + static_cast<size_t>(it->second) * QSA_TIERED_BLOCK_BYTES);
            }
        }
    }

    // Upload compact int32_t[n_req] T1 slot indirection table via channel's persistent pinned_stage_ slot
    bool gather_used_copy = false;
    bool gather_used_comp = false;
    if (cuda_ && cuda_->is_ready() && d_gather_slots_[ch] != 0 && n_req > 0 && n_req <= 512) {
        if (pinned_stage_) {
            std::memcpy(pinned_stage_->gather_slots_stage[ch], out.t1_slots.data(), n_req * sizeof(int32_t));
            CUstream_t copy_s = cuda_->copy_stream();
            if (copy_s) {
                cuda_->h2d_async(d_gather_slots_[ch], pinned_stage_->gather_slots_stage[ch],
                                 n_req * sizeof(int32_t), copy_s);
                copy_work_unrecorded_[ch] = true;
                gather_used_copy          = true;
            } else {
                cuda_->h2d_async(d_gather_slots_[ch], pinned_stage_->gather_slots_stage[ch],
                                 n_req * sizeof(int32_t), cuda_->compute_stream());
                gather_used_comp = true;
            }
        } else {
            cuda_->h2d(d_gather_slots_[ch], out.t1_slots.data(), n_req * sizeof(int32_t));
        }
        out.d_t1_slot_table = d_gather_slots_[ch];
    }

    // Order channel ch's copy_stream H2D transfers before GPU GQA on compute_stream!
    if (cuda_ && cuda_->is_ready()) {
        if ((copy_work_unrecorded_[ch] || gather_used_copy) && cuda_->copy_stream() && ev_copy_done_[ch]) {
            cuda_->record_event(ev_copy_done_[ch], cuda_->copy_stream());
            cuda_->wait_event(ev_copy_done_[ch], cuda_->compute_stream());
            ev_copy_pending_[ch]           = true;
            ev_copy_waited_on_compute_[ch] = true;
            copy_work_unrecorded_[ch]      = false;
        } else if (gather_used_comp && ev_copy_done_[ch]) {
            cuda_->record_event(ev_copy_done_[ch], cuda_->compute_stream());
            ev_copy_pending_[ch]           = true;
            ev_copy_waited_on_compute_[ch] = true;
            copy_work_unrecorded_[ch]      = false;
        }
    }

    pf.active = false;
    return true;
}

void TieredKvCache::release_fetch_pins(uint32_t slot_id, uint32_t model_layer, uint32_t prefetch_slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return;
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return;
    auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    if (prefetch_slot == UINT32_MAX) {
        for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
            unpin_layer_channel_unlocked(ls, ch);
        }
    } else if (prefetch_slot < QSA_TIERED_PREFETCH_SLOTS) {
        unpin_layer_channel_unlocked(ls, prefetch_slot);
    }
}

// ============================================================================
// Red-Team #42 Guardrail #2: Coupled Eviction (VirtualFree / munmap Slabs!)
// ============================================================================

size_t TieredKvCache::shrink_tier2_ram_bytes(size_t bytes_to_free, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    err.clear();
    if (!initialized_ || bytes_to_free == 0 || t2_slabs_.empty()) return 0;

    // Drain any in-flight IOCP reads across all prefetch channels before touching slab pointers
    for (uint32_t ch = 0; ch < QSA_TIERED_PREFETCH_SLOTS; ++ch) {
        if (pending_fetch_[ch].active) {
            if (!drain_fetch_iocp_reads(ch, err)) return 0;
            pending_fetch_[ch].active = false;
        }
    }

    const size_t cur_slabs = t2_slabs_.size();
    const size_t min_slabs = std::min<size_t>(tk_cfg_.t2_min_slabs, cur_slabs);
    if (cur_slabs <= min_slabs) return 0;

    const size_t want_slabs = (bytes_to_free + slab_bytes_ - 1u) / slab_bytes_;
    const size_t max_release = cur_slabs - min_slabs;
    size_t release_slabs = std::min(want_slabs, max_release);
    if (release_slabs == 0) return 0;

    size_t keep_slabs     = cur_slabs - release_slabs;
    uint32_t new_capacity = static_cast<uint32_t>(keep_slabs * slab_blocks_);

    // Step 1: Relocate active unsealed/pinned blocks from slabs [keep_slabs..cur_slabs-1] into [0..new_capacity-1]
    //         and collect all dirty sealed blocks needing Tier-3 NVMe persistence!
    std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> dirty_flush_jobs;
    std::vector<std::pair<uint32_t, bool>> victims_to_detach; // {slot, was_already_clean_on_nvme}

    for (uint32_t sl = new_capacity; sl < t2_capacity_blocks_; ++sl) {
        const uint32_t pid = t2_slot_to_phys_[sl];
        if (pid == QSA_INVALID_PHYS_ID) continue;
        auto& m = phys_meta_[pid];

        const bool must_keep_in_ram = (!(m.flags & QSA_BLK_FLAG_SEALED) ||
                                       (m.flags & QSA_BLK_FLAG_PINNED_FETCH)) &&
                                      (new_capacity > 0);
        if (must_keep_in_ram) {
            std::string rerr;
            const int32_t dst_sl = alloc_t2_slot(rerr, static_cast<int32_t>(new_capacity));
            if (dst_sl >= 0) {
                std::memcpy(t2_block_ptr(dst_sl), t2_block_ptr(static_cast<int32_t>(sl)), QSA_TIERED_BLOCK_BYTES);
                m.t2_slot = dst_sl;
                t2_slot_to_phys_[static_cast<size_t>(dst_sl)] = pid;
                t2_slot_to_phys_[sl] = QSA_INVALID_PHYS_ID;
                continue;
            }
        }

        const bool already_clean_nvme = (m.flags & QSA_BLK_FLAG_ON_NVME) && !(m.flags & QSA_BLK_FLAG_DIRTY_NVME);
        if (!already_clean_nvme) {
            if (!nvme_enabled_) {
                // Cannot discard dirty block when Tier 3 is disabled!
                err = "shrink_tier2_ram_bytes: cannot evict dirty Tier-2 blocks without Tier-3 NVMe backing";
                return 0;
            }
            dirty_flush_jobs.emplace_back(pid, t2_block_ptr(static_cast<int32_t>(sl)));
        }
        victims_to_detach.emplace_back(sl, already_clean_nvme);
    }

    // Step 2: Flush all dirty blocks in target slabs to Tier-3 NVMe in one LBA-sorted IOCP QD=64 batch!
    if (!dirty_flush_jobs.empty()) {
        std::sort(dirty_flush_jobs.begin(), dirty_flush_jobs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        if (!nvme_write_batch_iocp(dirty_flush_jobs, tk_cfg_.prefill_iocp_qd, err)) {
            return 0;
        }
        for (const auto& jb : dirty_flush_jobs) {
            auto& pm = phys_meta_[jb.first];
            pm.flags |= QSA_BLK_FLAG_ON_NVME;
            pm.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
        }
        stats_.t2_evictions_flushed += dirty_flush_jobs.size();
    }

    // Step 3: Detach evicted blocks from Tier 2
    for (const auto& vd : victims_to_detach) {
        const uint32_t sl = vd.first;
        const uint32_t pid = t2_slot_to_phys_[sl];
        if (pid != QSA_INVALID_PHYS_ID) {
            if (vd.second) {
                stats_.t2_evictions_zero_write += 1;
            }
            phys_meta_[pid].t2_slot = -1;
            t2_slot_to_phys_[sl] = QSA_INVALID_PHYS_ID;
        }
    }

    // Step 4: Immediately VirtualFree / munmap target slabs back to OS!
    for (size_t s = keep_slabs; s < cur_slabs; ++s) {
        free_t2_slab(t2_slabs_[s]);
    }
    t2_slabs_.resize(keep_slabs);
    t2_capacity_blocks_ = new_capacity;
    t2_slot_to_phys_.resize(new_capacity);

    // Filter t2_free_slots_ to retain only slots < new_capacity
    t2_free_slots_.erase(
        std::remove_if(t2_free_slots_.begin(), t2_free_slots_.end(),
                       [new_capacity](int32_t sl) { return sl < 0 || static_cast<uint32_t>(sl) >= new_capacity; }),
        t2_free_slots_.end());
    t2_clock_hand_ = (new_capacity > 0) ? (t2_clock_hand_ % new_capacity) : 0u;

    const size_t freed_bytes = release_slabs * slab_bytes_;
    stats_.t2_ram_bytes               = static_cast<uint64_t>(t2_slabs_.size()) * slab_bytes_;
    stats_.coupled_shrink_calls       += 1;
    stats_.coupled_shrink_bytes_freed += freed_bytes;
    return freed_bytes;
}

size_t TieredKvCache::shrink_tier2_ram_bytes(size_t bytes_to_free) {
    std::string ignored_err;
    return shrink_tier2_ram_bytes(bytes_to_free, ignored_err);
}

size_t TieredKvCache::grow_tier2_ram_bytes(size_t bytes_to_add, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    err.clear();
    if (!initialized_ || bytes_to_add < slab_bytes_) return 0;

    // Enforce live OS headroom and 13.50 GiB process RAM ceiling before growing!
    const uint64_t live_avail = query_system_available_ram_bytes();
    uint64_t max_add = bytes_to_add;
    if (live_avail > 0) {
        const uint64_t avail_headroom = (live_avail > tk_cfg_.min_sys_ram_avail_bytes)
                                            ? (live_avail - tk_cfg_.min_sys_ram_avail_bytes) : 0ULL;
        max_add = std::min<uint64_t>(max_add, avail_headroom);
    }
    const uint64_t cur_proj = tk_cfg_.non_kv_process_ram_bytes + stats_.indexer_ram_bytes +
                              stats_.metadata_ram_bytes + stats_.dma_ring_bytes + stats_.t2_ram_bytes;
    const uint64_t ceil_rem = (tk_cfg_.process_ram_ceiling_bytes > cur_proj)
                                  ? (tk_cfg_.process_ram_ceiling_bytes - cur_proj) : 0ULL;
    max_add = std::min<uint64_t>(max_add, ceil_rem);

    const size_t add_slabs = static_cast<size_t>(max_add / slab_bytes_);
    if (add_slabs == 0) return 0;

    const uint32_t old_cap = t2_capacity_blocks_;
    size_t added = 0;
    for (size_t i = 0; i < add_slabs; ++i) {
        Tier2Slab sl;
        if (!alloc_t2_slab(sl, err)) break;
        t2_slabs_.push_back(sl);
        ++added;
    }
    if (added == 0) return 0;

    t2_capacity_blocks_ = static_cast<uint32_t>(t2_slabs_.size()) * slab_blocks_;
    t2_slot_to_phys_.resize(t2_capacity_blocks_, QSA_INVALID_PHYS_ID);
    for (int32_t sl = static_cast<int32_t>(t2_capacity_blocks_) - 1; sl >= static_cast<int32_t>(old_cap); --sl) {
        t2_free_slots_.push_back(sl);
    }
    stats_.t2_ram_bytes = static_cast<uint64_t>(t2_slabs_.size()) * slab_bytes_;
    return added * slab_bytes_;
}

bool TieredKvCache::flush_dirty_blocks_to_nvme(std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) { err = "TieredKvCache not initialized"; return false; }
    if (!nvme_enabled_) return true;

    std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>> jobs;
    for (uint32_t sl = 0; sl < t2_capacity_blocks_; ++sl) {
        const uint32_t pid = t2_slot_to_phys_[sl];
        if (pid == QSA_INVALID_PHYS_ID) continue;
        const auto& m = phys_meta_[pid];
        if ((m.flags & QSA_BLK_FLAG_SEALED) && (m.flags & QSA_BLK_FLAG_DIRTY_NVME)) {
            jobs.emplace_back(pid, t2_block_ptr(static_cast<int32_t>(sl)));
        }
    }
    // Also flush GPU-direct T1-authoritative sealed dirty blocks (m.t1_slot >= 0 && m.t2_slot < 0)
    std::vector<uint32_t> t1_only_pids;
    for (uint32_t sl = 0; sl < t1_capacity_blocks_; ++sl) {
        const uint32_t pid = t1_slot_to_phys_[sl];
        if (pid == QSA_INVALID_PHYS_ID) continue;
        const auto& m = phys_meta_[pid];
        if (m.t2_slot < 0 && (m.flags & QSA_BLK_FLAG_SEALED) && (m.flags & QSA_BLK_FLAG_DIRTY_NVME)) {
            t1_only_pids.push_back(pid);
        }
    }
    std::vector<QsaKvBlockFP16> t1_d2h_bufs(t1_only_pids.size());
    for (size_t i = 0; i < t1_only_pids.size(); ++i) {
        const uint32_t pid = t1_only_pids[i];
        if (!copy_block_d2h(&t1_d2h_bufs[i], phys_meta_[pid].t1_slot)) {
            err = "flush_dirty_blocks_to_nvme: D2H copy failed for GPU-direct T1 block";
            return false;
        }
        jobs.emplace_back(pid, &t1_d2h_bufs[i]);
    }
    if (jobs.empty()) return true;

    std::sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    if (!nvme_write_batch_iocp(jobs, tk_cfg_.prefill_iocp_qd, err)) return false;

    for (const auto& jb : jobs) {
        auto& m = phys_meta_[jb.first];
        m.flags |= QSA_BLK_FLAG_ON_NVME;
        m.flags &= static_cast<uint8_t>(~QSA_BLK_FLAG_DIRTY_NVME);
    }
    return true;
}

TieredKvStats TieredKvCache::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

void TieredKvCache::reset_counters() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t t1_b   = stats_.t1_vram_bytes;
    const uint64_t t2_b   = stats_.t2_ram_bytes;
    const uint64_t iv_b   = stats_.indexer_vram_bytes;
    const uint64_t ir_b   = stats_.indexer_ram_bytes;
    const uint64_t m_b    = stats_.metadata_ram_bytes;
    const uint64_t pin_b  = stats_.pinned_host_bytes;
    const uint64_t ppin_b = stats_.peak_pinned_host_bytes;
    const uint64_t dma_b  = stats_.dma_ring_bytes;
    stats_ = TieredKvStats{};
    stats_.t1_vram_bytes          = t1_b;
    stats_.t2_ram_bytes           = t2_b;
    stats_.indexer_vram_bytes     = iv_b;
    stats_.indexer_ram_bytes      = ir_b;
    stats_.metadata_ram_bytes     = m_b;
    stats_.pinned_host_bytes      = pin_b;
    stats_.peak_pinned_host_bytes = ppin_b;
    stats_.dma_ring_bytes         = dma_b;
}

BlockTier TieredKvCache::block_tier(uint32_t slot_id, uint32_t model_layer, uint32_t logical_blk) const noexcept {
    return block_meta(slot_id, model_layer, logical_blk).highest_tier();
}

QsaBlockMeta TieredKvCache::block_meta(uint32_t slot_id, uint32_t model_layer, uint32_t logical_blk) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || slot_id >= slots_.size()) return QsaBlockMeta{};
    const int32_t q = qsa_layer_index(model_layer);
    if (q < 0) return QsaBlockMeta{};
    const auto& ls = slots_[slot_id].layers[static_cast<size_t>(q)];
    if (logical_blk >= ls.blk_to_phys.size()) return QsaBlockMeta{};
    const uint32_t pid = ls.blk_to_phys[logical_blk];
    if (pid == QSA_INVALID_PHYS_ID || pid >= phys_meta_.size()) return QsaBlockMeta{};
    return phys_meta_[pid];
}

// ============================================================================
// DirectIoTokEmbdCache — Bounded 32 MiB Direct-IO Cache for tok_embd.weight
// ============================================================================

DirectIoTokEmbdCache::~DirectIoTokEmbdCache() {
    close();
}

void DirectIoTokEmbdCache::close() {
#ifdef _WIN32
    if (win_file_handle_) {
        CancelIoEx(static_cast<HANDLE>(win_file_handle_), nullptr);
    }
    if (win_iocp_handle_) {
        CloseHandle(static_cast<HANDLE>(win_iocp_handle_));
        win_iocp_handle_ = nullptr;
    }
    if (win_file_handle_) {
        CloseHandle(static_cast<HANDLE>(win_file_handle_));
        win_file_handle_ = nullptr;
    }
    if (win_io_slots_) {
        delete[] static_cast<WinTokIoOp*>(win_io_slots_);
        win_io_slots_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    free_aligned_4k(bounce_buf_);
    bounce_buf_ = nullptr;
    tags_.clear();
    rows_.clear();
    n_sets_    = 0;
    mem_table_ = nullptr;
    in_memory_ = false;
    is_open_   = false;
    stats_.ram_bytes = 0;
}

bool DirectIoTokEmbdCache::open(const std::string& main_gguf_path, const TensorDesc& tok_embd_desc,
                                uint32_t cache_budget_mib, std::string& err) {
    close();
    if (tok_embd_desc.type != GGMLType::BF16 || tok_embd_desc.ne[0] <= 0 || tok_embd_desc.ne[1] <= 0) {
        err = "DirectIoTokEmbdCache: token_embd.weight must be BF16 with positive dimensions";
        return false;
    }
    n_embd_      = static_cast<uint32_t>(tok_embd_desc.ne[0]);
    n_vocab_     = static_cast<uint32_t>(tok_embd_desc.ne[1]);
    row_bytes_   = static_cast<size_t>(n_embd_) * sizeof(uint16_t);
    data_offset_ = tok_embd_desc.abs_offset;

    // Allocate 4-way set-associative SoA exact BF16 row cache strictly <= cache_budget_mib
    if (cache_budget_mib > 0) {
        const size_t budget_bytes = static_cast<size_t>(cache_budget_mib) * 1024ULL * 1024ULL;
        const size_t set_bytes    = SET_WAYS * (sizeof(uint64_t) + row_bytes_);
        n_sets_ = std::max<size_t>(1u, budget_bytes / set_bytes);
        tags_.assign(n_sets_ * SET_WAYS, TAG_EMPTY_VAL);
        rows_.assign(n_sets_ * SET_WAYS * n_embd_, 0);
        stats_.ram_bytes = tags_.size() * sizeof(uint64_t) + rows_.size() * sizeof(uint16_t);
    }

    // Bounce buffer: MAX_IOCP_QD * (row_bytes rounded up + 1 extra sector for unaligned GGUF data_offset!)
    const size_t max_read_per_op = ((row_bytes_ + SECTOR_BYTES - 1u) / SECTOR_BYTES + 1u) * SECTOR_BYTES;
    bounce_buf_ = alloc_aligned_4k(MAX_IOCP_QD * max_read_per_op);
    if (!bounce_buf_) {
        err = "DirectIoTokEmbdCache: failed to allocate 4 KiB-aligned bounce buffer";
        close();
        return false;
    }

#ifdef _WIN32
    const std::wstring wpath = utf8_to_wide(main_gguf_path);
    HANDLE hf = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "DirectIoTokEmbdCache: CreateFileW failed for " + main_gguf_path +
              " (GetLastError=" + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hf, &fsz)) {
        CloseHandle(hf);
        err = "DirectIoTokEmbdCache: GetFileSizeEx failed";
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(fsz.QuadPart);

    HANDLE iocp = CreateIoCompletionPort(hf, nullptr, 0, 1);
    if (!iocp) {
        CloseHandle(hf);
        err = "DirectIoTokEmbdCache: CreateIoCompletionPort failed";
        close();
        return false;
    }
    win_file_handle_ = hf;
    win_iocp_handle_ = iocp;
    win_io_slots_    = new WinTokIoOp[MAX_IOCP_QD]{};
#else
    posix_fd_ = ::open(main_gguf_path.c_str(), O_RDONLY);
    if (posix_fd_ < 0) {
        err = "DirectIoTokEmbdCache: open() failed for " + main_gguf_path;
        close();
        return false;
    }
    struct stat st{};
    if (::fstat(posix_fd_, &st) == 0) {
        file_size_ = static_cast<uint64_t>(st.st_size);
    }
#ifdef __APPLE__
    ::fcntl(posix_fd_, F_NOCACHE, 1);
#endif
#endif

    is_open_ = true;
    return true;
}

void DirectIoTokEmbdCache::open_in_memory(const uint16_t* bf16_table, uint32_t n_vocab, uint32_t n_embd,
                                          uint32_t cache_budget_mib) {
    close();
    mem_table_ = bf16_table;
    n_vocab_   = n_vocab;
    n_embd_    = n_embd;
    row_bytes_ = static_cast<size_t>(n_embd) * sizeof(uint16_t);
    in_memory_ = true;
    is_open_   = true;
    if (cache_budget_mib > 0) {
        const size_t budget_bytes = static_cast<size_t>(cache_budget_mib) * 1024ULL * 1024ULL;
        const size_t set_bytes    = SET_WAYS * (sizeof(uint64_t) + row_bytes_);
        n_sets_ = std::max<size_t>(1u, budget_bytes / set_bytes);
        tags_.assign(n_sets_ * SET_WAYS, TAG_EMPTY_VAL);
        rows_.assign(n_sets_ * SET_WAYS * n_embd_, 0);
        stats_.ram_bytes = tags_.size() * sizeof(uint64_t) + rows_.size() * sizeof(uint16_t);
    }
}

const uint16_t* DirectIoTokEmbdCache::cache_lookup(uint32_t token_id) noexcept {
    if (n_sets_ == 0) return nullptr;
    const size_t set_idx = fastrange64(hash_u64(token_id), n_sets_);
    const size_t base    = set_idx * SET_WAYS;
    for (size_t w = 0; w < SET_WAYS; ++w) {
        uint64_t& t = tags_[base + w];
        if (t != TAG_EMPTY_VAL && (t & TAG_ID_MASK) == token_id) {
            t |= TAG_REF_BIT;
            return rows_.data() + (base + w) * n_embd_;
        }
    }
    return nullptr;
}

void DirectIoTokEmbdCache::cache_insert(uint32_t token_id, const uint16_t* bf16_row) noexcept {
    if (n_sets_ == 0) return;
    const size_t set_idx = fastrange64(hash_u64(token_id), n_sets_);
    const size_t base    = set_idx * SET_WAYS;
    size_t victim        = base;
    for (size_t w = 0; w < SET_WAYS; ++w) {
        const size_t idx = base + w;
        uint64_t& t = tags_[idx];
        if (t == TAG_EMPTY_VAL || (t & TAG_ID_MASK) == token_id) {
            t = static_cast<uint64_t>(token_id) | TAG_REF_BIT;
            std::memcpy(rows_.data() + idx * n_embd_, bf16_row, row_bytes_);
            return;
        }
        if ((t & TAG_REF_BIT) == 0) {
            victim = idx;
        } else {
            t &= TAG_ID_MASK; // Clock second-chance decay
        }
    }
    tags_[victim] = static_cast<uint64_t>(token_id) | TAG_REF_BIT;
    std::memcpy(rows_.data() + victim * n_embd_, bf16_row, row_bytes_);
}

bool DirectIoTokEmbdCache::direct_read_rows(const std::vector<uint32_t>& miss_toks, std::string& err) {
    if (miss_toks.empty()) return true;
    const size_t max_read_per_op = ((row_bytes_ + SECTOR_BYTES - 1u) / SECTOR_BYTES + 1u) * SECTOR_BYTES;

    // LBA-sort unique missing token IDs
    std::vector<uint32_t> sorted = miss_toks;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

#ifdef _WIN32
    auto* ops   = static_cast<WinTokIoOp*>(win_io_slots_);
    HANDLE hf   = static_cast<HANDLE>(win_file_handle_);
    HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);

    std::vector<uint32_t> free_ops;
    free_ops.reserve(MAX_IOCP_QD);
    for (uint32_t i = static_cast<uint32_t>(MAX_IOCP_QD); i > 0; --i) free_ops.push_back(i - 1u);

    size_t next_i = 0, inflight = 0, done = 0;
    const size_t total = sorted.size();

    while (done < total) {
        while (inflight < MAX_IOCP_QD && next_i < total) {
            const uint32_t op_i = free_ops.back();
            free_ops.pop_back();
            const uint32_t tok = sorted[next_i++];
            const uint64_t abs_off = data_offset_ + static_cast<uint64_t>(tok) * row_bytes_;
            const uint64_t sec_off = abs_off & ~(SECTOR_BYTES - 1ULL);
            const size_t   rel     = static_cast<size_t>(abs_off - sec_off);
            size_t rlen = ((rel + row_bytes_ + SECTOR_BYTES - 1u) / SECTOR_BYTES) * SECTOR_BYTES;
            if (file_size_ > 0 && sec_off + rlen > file_size_) {
                rlen = static_cast<size_t>(((file_size_ - sec_off + SECTOR_BYTES - 1ULL) / SECTOR_BYTES) * SECTOR_BYTES);
            }

            auto& op = ops[op_i];
            std::memset(&op.ov, 0, sizeof(OVERLAPPED));
            op.ov.Offset      = static_cast<DWORD>(sec_off & 0xFFFFFFFFULL);
            op.ov.OffsetHigh  = static_cast<DWORD>(sec_off >> 32);
            op.slot_idx       = op_i;
            op.token_id       = tok;
            op.rel_offset     = rel;
            op.expected_bytes = static_cast<DWORD>(rlen);

            uint8_t* dst = bounce_buf_ + static_cast<size_t>(op_i) * max_read_per_op;
            const BOOL ok = ReadFile(hf, dst, op.expected_bytes, nullptr, &op.ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                err = "DirectIoTokEmbdCache ReadFile failed for token " + std::to_string(tok);
                while (inflight > 0) {
                    DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                    GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                    --inflight;
                }
                return false;
            }
            ++inflight;
        }

        DWORD xfer = 0; ULONG_PTR key = 0; LPOVERLAPPED lp_ov = nullptr;
        const BOOL gok = GetQueuedCompletionStatus(iocp, &xfer, &key, &lp_ov, INFINITE);
        if (!gok || !lp_ov) {
            err = "DirectIoTokEmbdCache IOCP completion failed";
            if (lp_ov && inflight > 0) --inflight;
            while (inflight > 0) {
                DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                --inflight;
            }
            return false;
        }
        auto* op = reinterpret_cast<WinTokIoOp*>(lp_ov);
        --inflight;
        ++done;
        free_ops.push_back(op->slot_idx);

        if (op->rel_offset + row_bytes_ > xfer) {
            err = "DirectIoTokEmbdCache short read for token " + std::to_string(op->token_id);
            while (inflight > 0) {
                DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                --inflight;
            }
            return false;
        }
        const uint8_t* src = bounce_buf_ + static_cast<size_t>(op->slot_idx) * max_read_per_op + op->rel_offset;
        cache_insert(op->token_id, reinterpret_cast<const uint16_t*>(src));
        stats_.nvme_reads += 1;
        stats_.nvme_bytes += xfer;
    }
#else
    for (uint32_t tok : sorted) {
        const uint64_t abs_off = data_offset_ + static_cast<uint64_t>(tok) * row_bytes_;
        const uint64_t sec_off = abs_off & ~(SECTOR_BYTES - 1ULL);
        const size_t   rel     = static_cast<size_t>(abs_off - sec_off);
        size_t rlen = ((rel + row_bytes_ + SECTOR_BYTES - 1u) / SECTOR_BYTES) * SECTOR_BYTES;
        const ssize_t got = ::pread(posix_fd_, bounce_buf_, rlen, static_cast<off_t>(sec_off));
        if (got < 0 || rel + row_bytes_ > static_cast<size_t>(got)) {
            err = "DirectIoTokEmbdCache pread failed for token " + std::to_string(tok);
            return false;
        }
        cache_insert(tok, reinterpret_cast<const uint16_t*>(bounce_buf_ + rel));
        stats_.nvme_reads += 1;
        stats_.nvme_bytes += static_cast<uint64_t>(got);
    }
    (void)max_read_per_op;
#endif
    return true;
}

bool DirectIoTokEmbdCache::lookup_bf16(int32_t token_id, uint16_t* out_bf16, std::string& err) {
    if (!is_open_) { err = "DirectIoTokEmbdCache not open"; return false; }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= n_vocab_) {
        err = "DirectIoTokEmbdCache: token_id out of range: " + std::to_string(token_id);
        return false;
    }
    const uint32_t tok = static_cast<uint32_t>(token_id);
    stats_.lookups += 1;

    if (const uint16_t* hit = cache_lookup(tok)) {
        stats_.cache_hits += 1;
        std::memcpy(out_bf16, hit, row_bytes_);
        return true;
    }

    stats_.cache_misses += 1;
    if (in_memory_) {
        const uint16_t* src = mem_table_ + static_cast<size_t>(tok) * n_embd_;
        cache_insert(tok, src);
        std::memcpy(out_bf16, src, row_bytes_);
        return true;
    }

    if (n_sets_ > 0) {
        if (!direct_read_rows({tok}, err)) return false;
        const uint16_t* hit = cache_lookup(tok);
        if (hit) {
            std::memcpy(out_bf16, hit, row_bytes_);
            return true;
        }
    }

    // Fallback when cache_budget_mib == 0
    const uint64_t abs_off = data_offset_ + static_cast<uint64_t>(tok) * row_bytes_;
    const uint64_t sec_off = abs_off & ~(SECTOR_BYTES - 1ULL);
    const size_t   rel     = static_cast<size_t>(abs_off - sec_off);
    size_t rlen = ((rel + row_bytes_ + SECTOR_BYTES - 1u) / SECTOR_BYTES) * SECTOR_BYTES;
#ifdef _WIN32
    if (file_size_ > 0 && sec_off + rlen > file_size_) {
        rlen = static_cast<size_t>(((file_size_ - sec_off + SECTOR_BYTES - 1ULL) / SECTOR_BYTES) * SECTOR_BYTES);
    }
    auto* ops = static_cast<WinTokIoOp*>(win_io_slots_);
    auto& op  = ops[0];
    std::memset(&op.ov, 0, sizeof(OVERLAPPED));
    op.ov.Offset     = static_cast<DWORD>(sec_off & 0xFFFFFFFFULL);
    op.ov.OffsetHigh = static_cast<DWORD>(sec_off >> 32);
    const BOOL ok = ReadFile(static_cast<HANDLE>(win_file_handle_), bounce_buf_, static_cast<DWORD>(rlen), nullptr, &op.ov);
    if (!ok && GetLastError() != ERROR_IO_PENDING) { err = "DirectIoTokEmbdCache fallback ReadFile failed"; return false; }
    DWORD xfer = 0; ULONG_PTR key = 0; LPOVERLAPPED lp_ov = nullptr;
    if (!GetQueuedCompletionStatus(static_cast<HANDLE>(win_iocp_handle_), &xfer, &key, &lp_ov, INFINITE) ||
        rel + row_bytes_ > xfer) {
        err = "DirectIoTokEmbdCache fallback IOCP read failed";
        return false;
    }
    stats_.nvme_reads += 1;
    stats_.nvme_bytes += xfer;
#else
    const ssize_t got = ::pread(posix_fd_, bounce_buf_, rlen, static_cast<off_t>(sec_off));
    if (got < 0 || rel + row_bytes_ > static_cast<size_t>(got)) {
        err = "DirectIoTokEmbdCache fallback pread failed";
        return false;
    }
    stats_.nvme_reads += 1;
    stats_.nvme_bytes += static_cast<uint64_t>(got);
#endif
    std::memcpy(out_bf16, bounce_buf_ + rel, row_bytes_);
    return true;
}

bool DirectIoTokEmbdCache::lookup_f32(int32_t token_id, float* out_f32, std::string& err) {
    std::vector<uint16_t> tmp(n_embd_);
    if (!lookup_bf16(token_id, tmp.data(), err)) return false;
    for (uint32_t j = 0; j < n_embd_; ++j) out_f32[j] = bf16_to_fp32(tmp[j]);
    return true;
}

bool DirectIoTokEmbdCache::lookup_batch_f32(const int32_t* token_ids, size_t n_tokens,
                                            float* out_f32, std::string& err) {
    if (!is_open_) { err = "DirectIoTokEmbdCache not open"; return false; }
    if (n_tokens == 0) return true;

    std::vector<uint32_t> misses;
    std::vector<uint8_t>  is_hit(n_tokens, 0);
    // Count true hits BEFORE inserting misses!
    for (size_t i = 0; i < n_tokens; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= n_vocab_) {
            err = "DirectIoTokEmbdCache: batch token_id out of range";
            return false;
        }
        const uint32_t tok = static_cast<uint32_t>(token_ids[i]);
        stats_.lookups += 1;
        if (const uint16_t* hit = cache_lookup(tok)) {
            stats_.cache_hits += 1;
            is_hit[i] = 1;
            float* dst = out_f32 + i * n_embd_;
            for (uint32_t j = 0; j < n_embd_; ++j) dst[j] = bf16_to_fp32(hit[j]);
        } else {
            stats_.cache_misses += 1;
            if (in_memory_) {
                const uint16_t* src = mem_table_ + static_cast<size_t>(tok) * n_embd_;
                float* dst = out_f32 + i * n_embd_;
                for (uint32_t j = 0; j < n_embd_; ++j) dst[j] = bf16_to_fp32(src[j]);
                cache_insert(tok, src);
                is_hit[i] = 1;
            } else {
                misses.push_back(tok);
            }
        }
    }

    if (misses.empty()) return true;
    if (!direct_read_rows(misses, err)) return false;

    std::vector<uint16_t> tmp(n_embd_);
    for (size_t i = 0; i < n_tokens; ++i) {
        if (is_hit[i]) continue;
        const uint32_t tok = static_cast<uint32_t>(token_ids[i]);
        float* dst = out_f32 + i * n_embd_;
        if (const uint16_t* hit = cache_lookup(tok)) {
            for (uint32_t j = 0; j < n_embd_; ++j) dst[j] = bf16_to_fp32(hit[j]);
        } else {
            // Re-read single row if a giant batch evicted it within same set
            const uint64_t l_before = stats_.lookups;
            const uint64_t m_before = stats_.cache_misses;
            const uint64_t h_before = stats_.cache_hits;
            if (!lookup_bf16(token_ids[i], tmp.data(), err)) return false;
            stats_.lookups      = l_before;
            stats_.cache_misses = m_before;
            stats_.cache_hits   = h_before;
            for (uint32_t j = 0; j < n_embd_; ++j) dst[j] = bf16_to_fp32(tmp[j]);
        }
    }
    return true;
}

} // namespace qwen4
