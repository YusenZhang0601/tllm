#include "qwen4/ple_ngram_iocp.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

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
#include <sys/stat.h>
#include <unistd.h>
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

constexpr uint64_t PLE_TAG_EMPTY   = UINT64_MAX;
constexpr uint64_t PLE_TAG_REF_BIT = 1ULL << 63;
constexpr uint64_t PLE_TAG_ID_MASK = ~PLE_TAG_REF_BIT;

#ifdef _WIN32
struct WinPleIoOp {
    OVERLAPPED ov;        // MUST be first member for safe cast from LPOVERLAPPED
    uint32_t   slot_idx;  // index [0..MAX_ASYNC_QD-1] in DMA ring and win_io_slots_
    size_t     sec_idx;   // index into pending_sectors_
    DWORD      read_len;  // 4096 or 8192
};
static_assert(offsetof(WinPleIoOp, ov) == 0, "OVERLAPPED must be at offset 0 for IOCP cast");

std::wstring utf8_to_wide_ple(const std::string& s) {
    if (s.empty()) return {};
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return {};
    std::wstring w(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), wlen);
    if (!w.empty() && w.back() == L'\0') w.pop_back();
    return w;
}
#endif

} // namespace

// ============================================================================
// Batched Exact PLE Row Index Helpers (delegating 100% to compute_ple_row_indices)
// ============================================================================

void compute_ple_row_indices_sequential(const Qwen4Config& cfg,
                                        const int32_t* tokens, size_t n_tokens,
                                        int32_t prev1_before_0, int32_t prev2_before_0,
                                        int32_t* out_rows) noexcept {
    const size_t nh = cfg.ple_n_heads; // 16
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t cur = tokens[i];
        const int32_t p1  = (i >= 1) ? tokens[i - 1] : prev1_before_0;
        const int32_t p2  = (i >= 2) ? tokens[i - 2] : ((i == 1) ? prev1_before_0 : prev2_before_0);
        compute_ple_row_indices(cfg, cur, p1, p2, out_rows + i * nh);
    }
}

void compute_ple_row_indices_multi_slot(const Qwen4Config& cfg,
                                        const PleTokenTriplet* triplets, size_t n_tokens,
                                        int32_t* out_rows) noexcept {
    const size_t nh = cfg.ple_n_heads; // 16
    for (size_t i = 0; i < n_tokens; ++i) {
        compute_ple_row_indices(cfg, triplets[i].tok_cur, triplets[i].tok_prev1, triplets[i].tok_prev2,
                                out_rows + i * nh);
    }
}

PleRequestDelta PleNgramIocpStore::delta_stats(const PleStats& before, const PleStats& after) noexcept {
    PleRequestDelta d{};
    d.lookups     = after.total_lookups - before.total_lookups;
    d.cache_hits  = after.cache_hits    - before.cache_hits;
    d.nvme_reads  = after.nvme_reads    - before.nvme_reads;
    d.nvme_bytes  = after.nvme_bytes    - before.nvme_bytes;
    d.io_wait_ms  = after.io_wait_ms    - before.io_wait_ms;
    d.total_io_ms = after.total_io_ms   - before.total_io_ms;
    return d;
}

// ============================================================================
// PleNgramIocpStore Lifecycle
// ============================================================================

PleNgramIocpStore::~PleNgramIocpStore() {
    close();
}

void PleNgramIocpStore::close() {
#ifdef _WIN32
    if (win_file_handle_) {
        if (has_inflight_io_) {
            CancelIoEx(static_cast<HANDLE>(win_file_handle_), nullptr);
            if (win_iocp_handle_) {
                while (inflight_count_ > 0) {
                    DWORD xfer = 0; ULONG_PTR key = 0; LPOVERLAPPED lov = nullptr;
                    GetQueuedCompletionStatus(static_cast<HANDLE>(win_iocp_handle_), &xfer, &key, &lov, 100);
                    --inflight_count_;
                }
            }
        }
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
        delete[] static_cast<WinPleIoOp*>(win_io_slots_);
        win_io_slots_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif

    if (dma_ring_base_) {
        if (dma_is_cuda_pinned_ && cuda_ && cuda_->is_ready()) {
            cuda_->free_pinned(dma_ring_base_, static_cast<size_t>(dma_ring_bytes_));
        } else if (!dma_is_cuda_pinned_) {
            free_aligned_4k(dma_ring_base_);
        }
        dma_ring_base_ = nullptr;
    }

    dma_ring_bytes_     = 0;
    dma_is_cuda_pinned_ = false;
    pinned_host_bytes_  = 0;

    cache_tags_.clear();
    cache_rows_.clear();
    n_sets_          = 0;
    cache_ram_bytes_ = 0;

    batch_row_ids_.clear();
    stashed_hits_.clear();
    pending_sectors_.clear();
    has_pending_batch_ = false;
    has_inflight_io_   = false;
    next_submit_idx_   = 0;
    inflight_count_    = 0;

    cuda_       = nullptr;
    mem_table_  = nullptr;
    in_memory_  = false;
    is_open_    = false;
}

bool PleNgramIocpStore::open(const std::string& ple_gguf_path, const Qwen4Config& cfg,
                             uint32_t cache_budget_mib, const PleCanaryConfig& canary, std::string& err) {
    PleIocpConfig ic{};
    ic.cache_budget_mib = cache_budget_mib;
    ic.canary           = canary;
    return open(ple_gguf_path, cfg, ic, nullptr, err);
}

bool PleNgramIocpStore::open(const std::string& ple_gguf_path, const Qwen4Config& cfg,
                             const PleIocpConfig& iocp_cfg, CudaRuntime* cuda, std::string& err) {
    close();
    iocp_cfg_ = iocp_cfg;
    cuda_     = cuda;

    GGUFFile gf;
    if (!parse_gguf_header(ple_gguf_path, 1, gf, err, false)) {
        return false;
    }
    const TensorDesc* td = gf.find_tensor("per_layer_token_embd.weight");
    if (!td) {
        err = "PLE GGUF missing tensor per_layer_token_embd.weight: " + ple_gguf_path;
        return false;
    }
    if (td->type != GGMLType::BF16 || td->ne[0] != static_cast<int64_t>(cfg.ple_head_dim)) {
        err = "PLE tensor must be BF16 with ne[0]==128";
        return false;
    }
    uint64_t min_rows = 0;
    for (uint32_t h = 0; h < cfg.ple_n_heads; ++h) {
        if (h < cfg.ple_head_offsets.size() && h < cfg.ple_head_vocab_sizes.size()) {
            const uint64_t end = static_cast<uint64_t>(cfg.ple_head_offsets[h]) + cfg.ple_head_vocab_sizes[h];
            if (end > min_rows) min_rows = end;
        }
    }
    if (static_cast<uint64_t>(td->ne[1]) < min_rows) {
        err = "PLE tensor rows smaller than head_offsets + head_vocab_sizes";
        return false;
    }

    data_offset_ = td->abs_offset;
    n_rows_file_ = static_cast<uint64_t>(td->ne[1]);
    file_size_   = gf.file_size;

    // 1. Allocate high-density 4-way SoA user-space exact BF16 row cache (ZERO OS page cache!)
    if (iocp_cfg_.cache_budget_mib > 0) {
        const size_t max_bytes = static_cast<size_t>(iocp_cfg_.cache_budget_mib) * 1024ULL * 1024ULL;
        const size_t set_bytes = SET_WAYS * (sizeof(uint64_t) + ROW_BYTES); // 1,056 B per 4-way set
        n_sets_ = std::max<size_t>(1u, max_bytes / set_bytes);
        cache_tags_.assign(n_sets_ * SET_WAYS, PLE_TAG_EMPTY);
        cache_rows_.assign(n_sets_ * SET_WAYS * ROW_ELEMS, 0);
        cache_ram_bytes_ = cache_tags_.size() * sizeof(uint64_t) + cache_rows_.size() * sizeof(uint16_t);
    }

    // 2. Allocate contiguous bounded DMA ring: MAX_ASYNC_QD (64) * 8 KiB = 512 KiB
    const size_t ring_bytes = MAX_ASYNC_QD * OP_BUF_BYTES;
    if (iocp_cfg_.use_cuda_pinned && cuda_ && cuda_->is_ready()) {
        void* p = cuda_->alloc_pinned(ring_bytes, CudaRuntime::PINNED_PORTABLE);
        if (!p) {
            err = "PleNgramIocpStore: CudaRuntime::alloc_pinned failed for 512 KiB DMA ring";
            close();
            return false;
        }
        dma_ring_base_          = static_cast<uint8_t*>(p);
        dma_ring_bytes_         = ring_bytes;
        dma_is_cuda_pinned_     = true;
        pinned_host_bytes_      = ring_bytes;
        peak_pinned_host_bytes_ = std::max(peak_pinned_host_bytes_, pinned_host_bytes_);
    } else {
        dma_ring_base_ = alloc_aligned_4k(ring_bytes);
        if (!dma_ring_base_) {
            err = "PleNgramIocpStore: failed to allocate 4 KiB-aligned 512 KiB DMA ring";
            close();
            return false;
        }
        dma_ring_bytes_     = ring_bytes;
        dma_is_cuda_pinned_ = false;
        pinned_host_bytes_  = 0;
    }

    // 3. Open 40.96 GB PLE GGUF with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + IOCP
#ifdef _WIN32
    const std::wstring wpath = utf8_to_wide_ple(ple_gguf_path);
    HANDLE hf = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "PleNgramIocpStore: CreateFileW(NO_BUFFERING|OVERLAPPED) failed for " + ple_gguf_path +
              " (GetLastError=" + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    HANDLE iocp = CreateIoCompletionPort(hf, nullptr, 0, 1);
    if (!iocp) {
        const DWORD gle = GetLastError();
        CloseHandle(hf);
        err = "PleNgramIocpStore: CreateIoCompletionPort failed (GetLastError=" + std::to_string(gle) + ")";
        close();
        return false;
    }
    win_file_handle_ = hf;
    win_iocp_handle_ = iocp;
    win_io_slots_    = new WinPleIoOp[MAX_ASYNC_QD]{};
#else
    posix_fd_ = ::open(ple_gguf_path.c_str(), O_RDONLY);
    if (posix_fd_ < 0) {
        err = "PleNgramIocpStore: open() failed for " + ple_gguf_path;
        close();
        return false;
    }
#ifdef __APPLE__
    ::fcntl(posix_fd_, F_NOCACHE, 1);
#endif
#endif

    is_open_ = true;
    return true;
}

void PleNgramIocpStore::open_in_memory(const uint16_t* bf16_table, uint64_t n_rows,
                                       const Qwen4Config& /*cfg*/, const PleCanaryConfig& canary,
                                       uint32_t cache_budget_mib) {
    close();
    mem_table_       = bf16_table;
    n_rows_file_     = n_rows;
    iocp_cfg_.canary = canary;
    in_memory_       = true;
    is_open_         = true;
    if (cache_budget_mib > 0) {
        const size_t max_bytes = static_cast<size_t>(cache_budget_mib) * 1024ULL * 1024ULL;
        const size_t set_bytes = SET_WAYS * (sizeof(uint64_t) + ROW_BYTES);
        n_sets_ = std::max<size_t>(1u, max_bytes / set_bytes);
        cache_tags_.assign(n_sets_ * SET_WAYS, PLE_TAG_EMPTY);
        cache_rows_.assign(n_sets_ * SET_WAYS * ROW_ELEMS, 0);
        cache_ram_bytes_ = cache_tags_.size() * sizeof(uint64_t) + cache_rows_.size() * sizeof(uint16_t);
    }
}

// ============================================================================
// High-Density 4-Way SoA Exact BF16 Cache & Canary-Safe Row Emission
// ============================================================================

const uint16_t* PleNgramIocpStore::cache_lookup(uint64_t row_id) noexcept {
    if (n_sets_ == 0) return nullptr;
    const size_t base = fastrange64(hash_u64(row_id), n_sets_) * SET_WAYS;
    for (size_t w = 0; w < SET_WAYS; ++w) {
        uint64_t& t = cache_tags_[base + w];
        if (t != PLE_TAG_EMPTY && (t & PLE_TAG_ID_MASK) == row_id) {
            t |= PLE_TAG_REF_BIT;
            return cache_rows_.data() + (base + w) * ROW_ELEMS;
        }
    }
    return nullptr;
}

void PleNgramIocpStore::cache_insert(uint64_t row_id, const uint16_t* bf16_128) noexcept {
    if (n_sets_ == 0) return;
    const size_t base = fastrange64(hash_u64(row_id), n_sets_) * SET_WAYS;
    size_t victim     = base;
    for (size_t w = 0; w < SET_WAYS; ++w) {
        const size_t idx = base + w;
        uint64_t& t = cache_tags_[idx];
        if (t == PLE_TAG_EMPTY || (t & PLE_TAG_ID_MASK) == row_id) {
            t = (row_id & PLE_TAG_ID_MASK) | PLE_TAG_REF_BIT;
            std::memcpy(cache_rows_.data() + idx * ROW_ELEMS, bf16_128, ROW_BYTES);
            return;
        }
        if ((t & PLE_TAG_REF_BIT) == 0) {
            victim = idx;
        } else {
            t &= PLE_TAG_ID_MASK; // Clock second-chance decay
        }
    }
    cache_tags_[victim] = (row_id & PLE_TAG_ID_MASK) | PLE_TAG_REF_BIT;
    std::memcpy(cache_rows_.data() + victim * ROW_ELEMS, bf16_128, ROW_BYTES);
}

void PleNgramIocpStore::emit_row_f32(uint64_t row_id, const uint16_t* bf16_128, float* dst128) const noexcept {
    if (iocp_cfg_.canary.enabled && row_id == iocp_cfg_.canary.row) {
        const float cv = bf16_to_fp32(iocp_cfg_.canary.bf16_val);
        for (size_t j = 0; j < ROW_ELEMS; ++j) dst128[j] = cv;
        return;
    }
    for (size_t j = 0; j < ROW_ELEMS; ++j) {
        dst128[j] = bf16_to_fp32(bf16_128[j]);
    }
}

void PleNgramIocpStore::emit_row_bf16(uint64_t row_id, const uint16_t* bf16_128, uint16_t* dst128) const noexcept {
    if (iocp_cfg_.canary.enabled && row_id == iocp_cfg_.canary.row) {
        const uint16_t cv = iocp_cfg_.canary.bf16_val;
        for (size_t j = 0; j < ROW_ELEMS; ++j) dst128[j] = cv;
        return;
    }
    std::memcpy(dst128, bf16_128, ROW_BYTES);
}

// ============================================================================
// Two-Phase Async IOCP Sliding-Window Prefetch & Gather
// ============================================================================

bool PleNgramIocpStore::prefetch_async(const int32_t* row_ids, size_t n_rows, std::string& err) {
    if (!is_open_) {
        err = "PleNgramIocpStore not open";
        return false;
    }
    if (has_inflight_io_) {
        err = "PleNgramIocpStore: previous prefetch_async still has in-flight IOCP I/O";
        return false;
    }

    batch_row_ids_.assign(row_ids, row_ids + n_rows);
    stashed_hits_.clear();
    pending_sectors_.clear();
    has_pending_batch_ = true;
    has_inflight_io_   = false;
    next_submit_idx_   = 0;
    inflight_count_    = 0;

    if (n_rows == 0 || in_memory_) return true;

    prefetch_start_ms_ = now_ms();

    // Choose optimal IOCP queue depth: decode_qd (16) for M<=2 decode, batch_qd (64) for M>=3 MTP/prefill!
    const uint32_t target_qd = (n_rows <= 32) ? iocp_cfg_.decode_qd : iocp_cfg_.batch_qd;
    active_qd_ = std::clamp<uint32_t>(target_qd, 1u, static_cast<uint32_t>(MAX_ASYNC_QD));

    // Step 1: Probe exact cache BEFORE any miss is inserted (Gate 4.8 zero-miss-as-hit invariant!).
    // Stash hits immediately so large batches can NEVER suffer intra-batch eviction re-reads!
    std::unordered_map<uint64_t, size_t> sec_map;
    sec_map.reserve(n_rows);

    for (size_t i = 0; i < n_rows; ++i) {
        if (row_ids[i] < 0) {
            has_pending_batch_ = false;
            err = "PleNgramIocpStore: negative row_id " + std::to_string(row_ids[i]);
            return false;
        }
        const uint64_t r = static_cast<uint64_t>(row_ids[i]);
        if (r >= n_rows_file_) {
            has_pending_batch_ = false;
            err = "PleNgramIocpStore: row_id out of bounds: " + std::to_string(r);
            return false;
        }
        stats_.total_lookups += 1;

        if (const uint16_t* hit = cache_lookup(r)) {
            stats_.cache_hits += 1;
            StashedHit sh;
            sh.out_idx = i;
            sh.row_id  = r;
            std::memcpy(sh.bf16.data(), hit, ROW_BYTES);
            stashed_hits_.push_back(sh);
            continue;
        }

        const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
        const uint64_t sec_off = abs_off & ~(SECTOR_BYTES - 1ULL);
        const size_t   rel     = static_cast<size_t>(abs_off - sec_off);
        const uint32_t need_len = (rel + ROW_BYTES > SECTOR_BYTES)
                                      ? static_cast<uint32_t>(SECTOR_BYTES * 2)
                                      : static_cast<uint32_t>(SECTOR_BYTES);

        auto it = sec_map.find(sec_off);
        if (it == sec_map.end()) {
            const size_t idx = pending_sectors_.size();
            sec_map.emplace(sec_off, idx);
            PendingSector ps;
            ps.sector_offset = sec_off;
            ps.read_len      = need_len;
            ps.wanted.push_back({r, i});
            pending_sectors_.push_back(std::move(ps));
        } else {
            auto& ps = pending_sectors_[it->second];
            if (need_len > ps.read_len) ps.read_len = need_len;
            ps.wanted.push_back({r, i});
        }
    }

    if (pending_sectors_.empty()) return true;

    // Step 2: Sort unique sectors by LBA offset ascending for NVMe queue locality
    std::sort(pending_sectors_.begin(), pending_sectors_.end(),
              [](const PendingSector& a, const PendingSector& b) {
                  return a.sector_offset < b.sector_offset;
              });

    // Clamp read_len to sector-aligned file tail
    for (auto& ps : pending_sectors_) {
        if (file_size_ > 0 && ps.sector_offset + ps.read_len > file_size_) {
            const uint64_t rem = file_size_ - ps.sector_offset;
            ps.read_len = static_cast<uint32_t>(((rem + SECTOR_BYTES - 1ULL) / SECTOR_BYTES) * SECTOR_BYTES);
        }
    }

    has_inflight_io_ = true;

#ifdef _WIN32
    // Step 3: Immediately launch initial IOCP wave up to active_qd_ (hides behind Layer 0 compute!)
    auto* ops = static_cast<WinPleIoOp*>(win_io_slots_);
    HANDLE hf = static_cast<HANDLE>(win_file_handle_);

    const size_t wave = std::min<size_t>(pending_sectors_.size(), active_qd_);
    for (size_t w = 0; w < wave; ++w) {
        const auto& ps = pending_sectors_[w];
        auto& op = ops[w];
        std::memset(&op.ov, 0, sizeof(OVERLAPPED));
        op.ov.Offset     = static_cast<DWORD>(ps.sector_offset & 0xFFFFFFFFULL);
        op.ov.OffsetHigh = static_cast<DWORD>(ps.sector_offset >> 32);
        op.slot_idx      = static_cast<uint32_t>(w);
        op.sec_idx       = w;
        op.read_len      = static_cast<DWORD>(ps.read_len);

        uint8_t* dst_buf = dma_ring_base_ + w * OP_BUF_BYTES;
        const BOOL ok = ReadFile(hf, dst_buf, op.read_len, nullptr, &op.ov);
        if (!ok) {
            const DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                err = "PleNgramIocpStore: initial IOCP ReadFile failed at sector " +
                      std::to_string(ps.sector_offset) + " (GetLastError=" + std::to_string(gle) + ")";
                // Drain any already submitted ops before aborting
                HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);
                while (inflight_count_ > 0) {
                    DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                    GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                    --inflight_count_;
                }
                has_inflight_io_   = false;
                has_pending_batch_ = false;
                return false;
            }
        }
        inflight_count_  += 1;
        next_submit_idx_ += 1;
    }
#endif
    return true;
}

bool PleNgramIocpStore::finish_gather_impl(const int32_t* row_ids, size_t n_rows,
                                           float* out_f32, uint16_t* out_bf16, std::string& err) {
    if (!is_open_) {
        err = "PleNgramIocpStore not open";
        return false;
    }
    if (n_rows == 0) {
        has_pending_batch_ = false;
        return true;
    }

    auto emit_at = [&](size_t out_idx, uint64_t row_id, const uint16_t* bf16_128) {
        if (out_f32)  emit_row_f32(row_id, bf16_128, out_f32 + out_idx * ROW_ELEMS);
        if (out_bf16) emit_row_bf16(row_id, bf16_128, out_bf16 + out_idx * ROW_ELEMS);
    };

    if (in_memory_) {
        has_pending_batch_ = false;
        // Count true hits BEFORE inserting any misses (identical to disk path!)
        std::vector<uint8_t> hit_mask(n_rows, 0);
        for (size_t i = 0; i < n_rows; ++i) {
            if (row_ids[i] < 0 || static_cast<uint64_t>(row_ids[i]) >= n_rows_file_) {
                err = "In-memory PLE row_id out of bounds";
                return false;
            }
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            stats_.total_lookups += 1;
            if (const uint16_t* hit = cache_lookup(r)) {
                stats_.cache_hits += 1;
                hit_mask[i] = 1;
                emit_at(i, r, hit);
            }
        }
        for (size_t i = 0; i < n_rows; ++i) {
            if (hit_mask[i]) continue;
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            const uint16_t* src = mem_table_ + r * ROW_ELEMS;
            cache_insert(r, src);
            emit_at(i, r, src);
        }
        return true;
    }

    // If caller bypassed prefetch_async() directly or passed a different batch, run prefetch_async() automatically
    const bool matches_pending = has_pending_batch_ &&
                                 batch_row_ids_.size() == n_rows &&
                                 std::memcmp(batch_row_ids_.data(), row_ids, n_rows * sizeof(int32_t)) == 0;
    if (!matches_pending) {
        if (!prefetch_async(row_ids, n_rows, err)) return false;
    }

    // Emit all pre-stashed cache hits immediately (0 disk reads!)
    for (const auto& sh : stashed_hits_) {
        emit_at(sh.out_idx, sh.row_id, sh.bf16.data());
    }
    stashed_hits_.clear();

    if (has_inflight_io_) {
        const double wait_t0 = now_ms();
        const size_t total_sec = pending_sectors_.size();

#ifdef _WIN32
        HANDLE hf   = static_cast<HANDLE>(win_file_handle_);
        HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);

        size_t completed = 0;
        while (completed < total_sec) {
            DWORD xfer = 0;
            ULONG_PTR comp_key = 0;
            LPOVERLAPPED lp_ov = nullptr;
            const BOOL gok = GetQueuedCompletionStatus(iocp, &xfer, &comp_key, &lp_ov, INFINITE);
            if (!lp_ov) {
                err = "PleNgramIocpStore: GetQueuedCompletionStatus failed (GetLastError=" +
                      std::to_string(GetLastError()) + ")";
                has_inflight_io_   = false;
                has_pending_batch_ = false;
                return false;
            }
            auto* op = reinterpret_cast<WinPleIoOp*>(lp_ov);
            inflight_count_ -= 1;
            completed       += 1;

            if (!gok) {
                const DWORD gle = GetLastError();
                while (inflight_count_ > 0) {
                    DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                    GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                    inflight_count_ -= 1;
                }
                err = "PleNgramIocpStore: IOCP read completion failed (GetLastError=" + std::to_string(gle) + ")";
                has_inflight_io_   = false;
                has_pending_batch_ = false;
                return false;
            }

            stats_.nvme_reads += 1;
            stats_.nvme_bytes += xfer;

            const auto& ps   = pending_sectors_[op->sec_idx];
            const uint8_t* b = dma_ring_base_ + static_cast<size_t>(op->slot_idx) * OP_BUF_BYTES;
            for (const auto& w : ps.wanted) {
                const uint64_t abs_off = data_offset_ + w.row_id * ROW_BYTES;
                const size_t   rel     = static_cast<size_t>(abs_off - ps.sector_offset);
                if (rel + ROW_BYTES > xfer) {
                    while (inflight_count_ > 0) {
                        DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                        GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                        inflight_count_ -= 1;
                    }
                    err = "PleNgramIocpStore: short Direct-IO read for row " + std::to_string(w.row_id);
                    has_inflight_io_   = false;
                    has_pending_batch_ = false;
                    return false;
                }
                const auto* row_bf16 = reinterpret_cast<const uint16_t*>(b + rel);
                cache_insert(w.row_id, row_bf16);
                emit_at(w.out_idx, w.row_id, row_bf16);
            }

            // Sliding-window refill: immediately dispatch next LBA-sorted sector on this IOCP slot!
            if (next_submit_idx_ < total_sec) {
                const size_t sidx = next_submit_idx_++;
                const auto& nps   = pending_sectors_[sidx];
                std::memset(&op->ov, 0, sizeof(OVERLAPPED));
                op->ov.Offset     = static_cast<DWORD>(nps.sector_offset & 0xFFFFFFFFULL);
                op->ov.OffsetHigh = static_cast<DWORD>(nps.sector_offset >> 32);
                op->sec_idx       = sidx;
                op->read_len      = static_cast<DWORD>(nps.read_len);

                uint8_t* dst_buf = dma_ring_base_ + static_cast<size_t>(op->slot_idx) * OP_BUF_BYTES;
                const BOOL ok = ReadFile(hf, dst_buf, op->read_len, nullptr, &op->ov);
                if (!ok && GetLastError() != ERROR_IO_PENDING) {
                    const DWORD gle = GetLastError();
                    while (inflight_count_ > 0) {
                        DWORD dx = 0; ULONG_PTR dk = 0; LPOVERLAPPED dov = nullptr;
                        GetQueuedCompletionStatus(iocp, &dx, &dk, &dov, INFINITE);
                        inflight_count_ -= 1;
                    }
                    err = "PleNgramIocpStore: sliding IOCP ReadFile failed (GetLastError=" + std::to_string(gle) + ")";
                    has_inflight_io_   = false;
                    has_pending_batch_ = false;
                    return false;
                }
                inflight_count_ += 1;
            }
        }
#else
        for (size_t s = 0; s < total_sec; ++s) {
            const auto& ps = pending_sectors_[s];
            const ssize_t got = ::pread(posix_fd_, dma_ring_base_, ps.read_len, static_cast<off_t>(ps.sector_offset));
            if (got <= 0) {
                err = "PleNgramIocpStore: pread failed at sector " + std::to_string(ps.sector_offset);
                has_inflight_io_   = false;
                has_pending_batch_ = false;
                return false;
            }
            stats_.nvme_reads += 1;
            stats_.nvme_bytes += static_cast<uint64_t>(got);

            for (const auto& w : ps.wanted) {
                const uint64_t abs_off = data_offset_ + w.row_id * ROW_BYTES;
                const size_t   rel     = static_cast<size_t>(abs_off - ps.sector_offset);
                if (rel + ROW_BYTES > static_cast<size_t>(got)) {
                    err = "PleNgramIocpStore: short pread for row " + std::to_string(w.row_id);
                    has_inflight_io_   = false;
                    has_pending_batch_ = false;
                    return false;
                }
                const auto* row_bf16 = reinterpret_cast<const uint16_t*>(dma_ring_base_ + rel);
                cache_insert(w.row_id, row_bf16);
                emit_at(w.out_idx, w.row_id, row_bf16);
            }
        }
#endif

        const double done_ms = now_ms();
        stats_.io_wait_ms  += (done_ms - wait_t0);
        stats_.total_io_ms += (done_ms - prefetch_start_ms_);
        has_inflight_io_ = false;
        pending_sectors_.clear();
    }

    has_pending_batch_ = false;
    return true;
}

bool PleNgramIocpStore::wait_and_gather_f32(const int32_t* row_ids, size_t n_rows,
                                            float* out_f32, std::string& err) {
    return finish_gather_impl(row_ids, n_rows, out_f32, nullptr, err);
}

bool PleNgramIocpStore::wait_and_gather_bf16(const int32_t* row_ids, size_t n_rows,
                                             uint16_t* out_bf16, std::string& err) {
    return finish_gather_impl(row_ids, n_rows, nullptr, out_bf16, err);
}

} // namespace qwen4
