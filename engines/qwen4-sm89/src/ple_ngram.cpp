#include "qwen4/ple_ngram.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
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
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

uint8_t* alloc_aligned_4k(size_t nbytes) {
#ifdef _WIN32
    return static_cast<uint8_t*>(_aligned_malloc(nbytes, 4096));
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, nbytes) != 0) return nullptr;
    return static_cast<uint8_t*>(p);
#endif
}

void free_aligned_4k(uint8_t* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline uint64_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

} // namespace

// Exact PLE n-gram hash matching ggml-org/llama.cpp@ad4b0a3092 src/models/qwen4exp.cpp:1461-1487.
void compute_ple_row_indices(const Qwen4Config& cfg,
                             int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2,
                             int32_t* out_rows) noexcept {
    const int64_t eos      = cfg.ple_eos_token_id;
    const int64_t n_gram   = cfg.ple_ngram_size;      // 3
    const int64_t per_gram = cfg.ple_heads_per_ngram; // 8

    int64_t ctx[8] = {};
    ctx[0] = tok_cur; // EOS of token itself does NOT cut its own predecessor window
    const int32_t prevs[2] = {tok_prev1, tok_prev2};
    bool cut = false;
    for (int64_t s = 1; s < n_gram; ++s) {
        const int32_t t = cut ? -1 : ((s - 1 < 2) ? prevs[s - 1] : -1);
        cut = cut || (t < 0) || (t == eos);
        ctx[s] = cut ? eos : t;
    }

    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_multipliers[static_cast<size_t>(j)];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const size_t h = static_cast<size_t>(base + g);
            out_rows[h] = static_cast<int32_t>(
                (mixed % cfg.ple_head_vocab_sizes[h]) + cfg.ple_head_offsets[h]);
        }
    }
}

PleNgramStore::~PleNgramStore() {
    close();
}

void PleNgramStore::close() {
#ifdef _WIN32
    for (void* p : win_ov_) {
        if (p) {
            auto* ov = static_cast<OVERLAPPED*>(p);
            if (ov->hEvent) CloseHandle(ov->hEvent);
            delete ov;
        }
    }
    win_ov_.clear();
    if (win_handle_) {
        CloseHandle(static_cast<HANDLE>(win_handle_));
        win_handle_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    for (uint8_t* b : bounce_bufs_) free_aligned_4k(b);
    bounce_bufs_.clear();
    cache_slots_.clear();
    pending_sectors_.clear();
    is_open_ = false;
    in_memory_ = false;
    mem_table_ = nullptr;
    has_pending_io_ = false;
}

bool PleNgramStore::open(const std::string& ple_gguf_path, const Qwen4Config& cfg,
                         uint32_t cache_budget_mib, const PleCanaryConfig& canary, std::string& err) {
    close();
    canary_ = canary;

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
        const uint64_t end = static_cast<uint64_t>(cfg.ple_head_offsets[h]) + cfg.ple_head_vocab_sizes[h];
        if (end > min_rows) min_rows = end;
    }
    if (static_cast<uint64_t>(td->ne[1]) < min_rows) {
        err = "PLE tensor rows smaller than head_offsets + head_vocab_sizes";
        return false;
    }

    data_offset_ = td->abs_offset;
    n_rows_file_ = static_cast<uint64_t>(td->ne[1]);
    file_size_   = gf.file_size;

    // Allocate power-of-2 bounded exact user-space row cache (0 bytes OS page cache!)
    if (cache_budget_mib > 0) {
        const size_t max_bytes = static_cast<size_t>(cache_budget_mib) * 1024ULL * 1024ULL;
        const size_t raw_slots = max_bytes / sizeof(CacheSlot);
        size_t pow2 = 1024;
        while ((pow2 << 1) <= raw_slots && pow2 < (1ULL << 24)) pow2 <<= 1;
        cache_slots_.resize(pow2);
        cache_mask_ = pow2 - 1;
    }

    bounce_bufs_.resize(MAX_ASYNC_QD, nullptr);
    for (size_t i = 0; i < MAX_ASYNC_QD; ++i) {
        bounce_bufs_[i] = alloc_aligned_4k(SECTOR_BYTES * 2); // 8 KiB handles any row crossing 4KB boundary
        if (!bounce_bufs_[i]) {
            err = "Failed to allocate 4KB-aligned Direct-IO bounce buffer";
            close();
            return false;
        }
    }

#ifdef _WIN32
    // Convert UTF-8 path to UTF-16 for CreateFileW
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, ple_gguf_path.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, ple_gguf_path.c_str(), -1, wpath.data(), wlen);

    HANDLE h = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "CreateFileW(FILE_FLAG_NO_BUFFERING|OVERLAPPED) failed for PLE: " + ple_gguf_path +
              " (GetLastError=" + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    win_handle_ = h;
    win_ov_.resize(MAX_ASYNC_QD, nullptr);
    for (size_t i = 0; i < MAX_ASYNC_QD; ++i) {
        auto* ov = new OVERLAPPED{};
        ov->hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        win_ov_[i] = ov;
    }
#else
    posix_fd_ = ::open(ple_gguf_path.c_str(), O_RDONLY);
    if (posix_fd_ < 0) {
        err = "open() failed for PLE: " + ple_gguf_path;
        close();
        return false;
    }
#endif

    is_open_ = true;
    return true;
}

void PleNgramStore::open_in_memory(const uint16_t* bf16_table, uint64_t n_rows,
                                   const Qwen4Config& /*cfg*/, const PleCanaryConfig& canary) {
    close();
    in_memory_   = true;
    is_open_     = true;
    mem_table_   = bf16_table;
    n_rows_file_ = n_rows;
    canary_      = canary;
}

const uint16_t* PleNgramStore::cache_lookup(uint64_t row_id) noexcept {
    if (cache_slots_.empty()) return nullptr;
    const size_t base = static_cast<size_t>(hash_u64(row_id)) & cache_mask_;
    // 4-way linear probe for high hit rate and zero pointer chasing
    for (size_t p = 0; p < 4; ++p) {
        auto& sl = cache_slots_[(base + p) & cache_mask_];
        if (sl.row_id == row_id) {
            sl.ref_bit = 1;
            return sl.data;
        }
    }
    return nullptr;
}

void PleNgramStore::cache_insert(uint64_t row_id, const uint16_t* bf16_128) noexcept {
    if (cache_slots_.empty()) return;
    const size_t base = static_cast<size_t>(hash_u64(row_id)) & cache_mask_;
    // Prefer empty slot or unreferenced slot within 4-way set
    size_t victim = base;
    for (size_t p = 0; p < 4; ++p) {
        const size_t idx = (base + p) & cache_mask_;
        auto& sl = cache_slots_[idx];
        if (sl.row_id == UINT64_MAX || sl.row_id == row_id) {
            sl.row_id = row_id;
            sl.ref_bit = 1;
            std::memcpy(sl.data, bf16_128, ROW_BYTES);
            return;
        }
        if (sl.ref_bit == 0) {
            victim = idx;
        } else {
            sl.ref_bit = 0; // Clock second-chance decay
        }
    }
    auto& sl = cache_slots_[victim];
    sl.row_id = row_id;
    sl.ref_bit = 1;
    std::memcpy(sl.data, bf16_128, ROW_BYTES);
}

void PleNgramStore::emit_row_f32(uint64_t row_id, const uint16_t* bf16_128, float* dst128) const noexcept {
    if (canary_.enabled && row_id == canary_.row) {
        const float cv = bf16_to_fp32(canary_.bf16_val);
        for (size_t j = 0; j < ROW_ELEMS; ++j) dst128[j] = cv;
        return;
    }
    for (size_t j = 0; j < ROW_ELEMS; ++j) {
        dst128[j] = bf16_to_fp32(bf16_128[j]);
    }
}

bool PleNgramStore::prefetch_async(const int32_t* row_ids, size_t n_rows, std::string& err) {
    if (!is_open_) {
        err = "PleNgramStore not open";
        return false;
    }
    pending_sectors_.clear();
    has_pending_io_ = false;
    stats_counted_by_prefetch_ = false;
    if (in_memory_ || n_rows == 0) return true;

    prefetch_start_ms_ = now_ms();

    // Collect unique cache-missed 4KB-aligned sectors (Note: data_offset_=192 is not 4KB-aligned,
    // so a 256-byte row starting at 192 + row*256 can straddle a 4KB boundary -> read 8KB if straddling!).
    // Count true cache_hits & total_lookups BEFORE any NVMe miss is inserted into cache_slots_!
    std::unordered_map<uint64_t, size_t> sec_map;
    sec_map.reserve(n_rows);

    for (size_t i = 0; i < n_rows; ++i) {
        const uint64_t r = static_cast<uint64_t>(row_ids[i]);
        if (r >= n_rows_file_) {
            err = "PLE row_id out of bounds: " + std::to_string(r);
            return false;
        }
        stats_.total_lookups += 1;
        if (cache_lookup(r) != nullptr) {
            stats_.cache_hits += 1;
            continue;
        }
        const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
        const uint64_t sec_off = abs_off & ~(SECTOR_BYTES - 1ULL);
        auto it = sec_map.find(sec_off);
        if (it == sec_map.end()) {
            const size_t idx = pending_sectors_.size();
            sec_map.emplace(sec_off, idx);
            PendingSector ps;
            ps.sector_offset = sec_off;
            ps.wanted_rows.push_back(r);
            pending_sectors_.push_back(std::move(ps));
        } else {
            pending_sectors_[it->second].wanted_rows.push_back(r);
        }
    }
    stats_counted_by_prefetch_ = true;

    if (pending_sectors_.empty()) return true;

    // Sort by LBA offset for NVMe queue locality
    std::sort(pending_sectors_.begin(), pending_sectors_.end(),
              [](const PendingSector& a, const PendingSector& b) {
                  return a.sector_offset < b.sector_offset;
              });

    has_pending_io_ = true;

#ifdef _WIN32
    // Issue first wave up to MAX_ASYNC_QD (64) overlapped Direct-IO reads immediately!
    // During single-token decode (<=16 misses), ALL 16 reads fly concurrently behind Layer 0!
    const size_t wave = std::min(pending_sectors_.size(), MAX_ASYNC_QD);
    for (size_t w = 0; w < wave; ++w) {
        const uint64_t sec_off = pending_sectors_[w].sector_offset;
        // Check if any wanted row straddles 4KB sector end
        DWORD read_len = static_cast<DWORD>(SECTOR_BYTES);
        for (uint64_t r : pending_sectors_[w].wanted_rows) {
            const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
            if ((abs_off - sec_off) + ROW_BYTES > SECTOR_BYTES) {
                read_len = static_cast<DWORD>(SECTOR_BYTES * 2);
                break;
            }
        }
        if (sec_off + read_len > file_size_) {
            // Tail of file is already sector-padded or round up for NO_BUFFERING
            read_len = static_cast<DWORD>(((file_size_ - sec_off + SECTOR_BYTES - 1) / SECTOR_BYTES) * SECTOR_BYTES);
        }
        auto* ov = static_cast<OVERLAPPED*>(win_ov_[w]);
        ResetEvent(ov->hEvent);
        ov->Offset     = static_cast<DWORD>(sec_off & 0xFFFFFFFFULL);
        ov->OffsetHigh = static_cast<DWORD>(sec_off >> 32);
        DWORD got = 0;
        const BOOL ok = ReadFile(static_cast<HANDLE>(win_handle_), bounce_bufs_[w], read_len, &got, ov);
        if (!ok) {
            const DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                err = "Direct-IO ReadFile failed on PLE sector " + std::to_string(sec_off) +
                      " (GetLastError=" + std::to_string(gle) + ")";
                return false;
            }
        }
        stats_.nvme_reads += 1;
        stats_.nvme_bytes += read_len;
    }
#endif
    return true;
}

bool PleNgramStore::wait_and_gather_f32(const int32_t* row_ids, size_t n_rows, float* out_f32, std::string& err) {
    if (!is_open_) {
        err = "PleNgramStore not open";
        return false;
    }
    if (n_rows == 0) return true;

    if (in_memory_) {
        for (size_t i = 0; i < n_rows; ++i) {
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            if (r >= n_rows_file_) { err = "In-memory PLE row out of range"; return false; }
            stats_.total_lookups += 1;
            emit_row_f32(r, mem_table_ + r * ROW_ELEMS, out_f32 + i * ROW_ELEMS);
        }
        return true;
    }

    const double wait_t0 = now_ms();

    if (has_pending_io_) {
#ifdef _WIN32
        // Drain wave 0 (already in-flight behind Layer 0) and any overflow waves (prefill batches)
        size_t pos = 0;
        const size_t total = pending_sectors_.size();
        const size_t first_wave = std::min(total, MAX_ASYNC_QD);
        while (pos < total) {
            const size_t batch_n = (pos == 0) ? first_wave : std::min(total - pos, MAX_ASYNC_QD);
            if (pos > 0) {
                // Issue subsequent wave for large prefill batches
                for (size_t w = 0; w < batch_n; ++w) {
                    const auto& ps = pending_sectors_[pos + w];
                    DWORD read_len = static_cast<DWORD>(SECTOR_BYTES);
                    for (uint64_t r : ps.wanted_rows) {
                        const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
                        if ((abs_off - ps.sector_offset) + ROW_BYTES > SECTOR_BYTES) {
                            read_len = static_cast<DWORD>(SECTOR_BYTES * 2);
                            break;
                        }
                    }
                    if (ps.sector_offset + read_len > file_size_) {
                        read_len = static_cast<DWORD>(((file_size_ - ps.sector_offset + SECTOR_BYTES - 1) / SECTOR_BYTES) * SECTOR_BYTES);
                    }
                    auto* ov = static_cast<OVERLAPPED*>(win_ov_[w]);
                    ResetEvent(ov->hEvent);
                    ov->Offset     = static_cast<DWORD>(ps.sector_offset & 0xFFFFFFFFULL);
                    ov->OffsetHigh = static_cast<DWORD>(ps.sector_offset >> 32);
                    DWORD got = 0;
                    const BOOL ok = ReadFile(static_cast<HANDLE>(win_handle_), bounce_bufs_[w], read_len, &got, ov);
                    if (!ok && GetLastError() != ERROR_IO_PENDING) {
                        err = "Direct-IO wave ReadFile failed (GetLastError=" + std::to_string(GetLastError()) + ")";
                        return false;
                    }
                    stats_.nvme_reads += 1;
                    stats_.nvme_bytes += read_len;
                }
            }

            // Wait for all completions in this wave
            for (size_t w = 0; w < batch_n; ++w) {
                auto* ov = static_cast<OVERLAPPED*>(win_ov_[w]);
                DWORD got = 0;
                if (!GetOverlappedResult(static_cast<HANDLE>(win_handle_), ov, &got, TRUE)) {
                    err = "GetOverlappedResult failed on PLE Direct-IO (GetLastError=" +
                          std::to_string(GetLastError()) + ")";
                    return false;
                }
                const auto& ps = pending_sectors_[pos + w];
                for (uint64_t r : ps.wanted_rows) {
                    const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
                    const size_t rel = static_cast<size_t>(abs_off - ps.sector_offset);
                    if (rel + ROW_BYTES > got) {
                        err = "Short Direct-IO read for PLE row " + std::to_string(r);
                        return false;
                    }
                    cache_insert(r, reinterpret_cast<const uint16_t*>(bounce_bufs_[w] + rel));
                }
            }
            pos += batch_n;
        }
#else
        for (const auto& ps : pending_sectors_) {
            size_t read_len = SECTOR_BYTES;
            for (uint64_t r : ps.wanted_rows) {
                const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
                if ((abs_off - ps.sector_offset) + ROW_BYTES > SECTOR_BYTES) {
                    read_len = SECTOR_BYTES * 2;
                    break;
                }
            }
            const ssize_t got = ::pread(posix_fd_, bounce_bufs_[0], read_len, static_cast<off_t>(ps.sector_offset));
            if (got <= 0) {
                err = "pread failed on PLE file";
                return false;
            }
            stats_.nvme_reads += 1;
            stats_.nvme_bytes += static_cast<uint64_t>(got);
            for (uint64_t r : ps.wanted_rows) {
                const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
                const size_t rel = static_cast<size_t>(abs_off - ps.sector_offset);
                cache_insert(r, reinterpret_cast<const uint16_t*>(bounce_bufs_[0] + rel));
            }
        }
#endif
        const double done_ms = now_ms();
        stats_.io_wait_ms  += (done_ms - wait_t0);
        stats_.total_io_ms += (done_ms - prefetch_start_ms_);
        has_pending_io_ = false;
        pending_sectors_.clear();
    }

    // Gather every requested row from exact cache (or fallback direct read if cache_budget_mib==0).
    // Only record lookup/hit counters here if caller bypassed prefetch_async() directly.
    const bool need_count = !stats_counted_by_prefetch_;
    stats_counted_by_prefetch_ = false;
    for (size_t i = 0; i < n_rows; ++i) {
        const uint64_t r = static_cast<uint64_t>(row_ids[i]);
        if (need_count) stats_.total_lookups += 1;
        const uint16_t* hit = cache_lookup(r);
        if (hit) {
            if (need_count) stats_.cache_hits += 1;
            emit_row_f32(r, hit, out_f32 + i * ROW_ELEMS);
        } else {
            // Only reached if cache_budget_mib==0 or extreme hash-set thrash inside one giant batch
            uint16_t tmp[ROW_ELEMS];
            const uint64_t abs_off = data_offset_ + r * ROW_BYTES;
            const uint64_t sec_off = abs_off & ~(SECTOR_BYTES - 1ULL);
            const size_t rel = static_cast<size_t>(abs_off - sec_off);
            size_t rlen = (rel + ROW_BYTES > SECTOR_BYTES) ? (SECTOR_BYTES * 2) : SECTOR_BYTES;
            if (sec_off + rlen > file_size_) {
                rlen = static_cast<size_t>(((file_size_ - sec_off + SECTOR_BYTES - 1) / SECTOR_BYTES) * SECTOR_BYTES);
            }
#ifdef _WIN32
            auto* ov = static_cast<OVERLAPPED*>(win_ov_[0]);
            ResetEvent(ov->hEvent);
            ov->Offset     = static_cast<DWORD>(sec_off & 0xFFFFFFFFULL);
            ov->OffsetHigh = static_cast<DWORD>(sec_off >> 32);
            DWORD got = 0;
            BOOL ok = ReadFile(static_cast<HANDLE>(win_handle_), bounce_bufs_[0], static_cast<DWORD>(rlen), &got, ov);
            if (!ok && GetLastError() == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(static_cast<HANDLE>(win_handle_), ov, &got, TRUE);
            }
            if (!ok || rel + ROW_BYTES > got) { err = "Fallback PLE Direct-IO failed"; return false; }
#else
            const ssize_t got = ::pread(posix_fd_, bounce_bufs_[0], rlen, static_cast<off_t>(sec_off));
            if (got < 0 || rel + ROW_BYTES > static_cast<size_t>(got)) { err = "Fallback PLE pread failed"; return false; }
#endif
            stats_.nvme_reads += 1;
            stats_.nvme_bytes += rlen;
            std::memcpy(tmp, bounce_bufs_[0] + rel, ROW_BYTES);
            cache_insert(r, tmp);
            emit_row_f32(r, tmp, out_f32 + i * ROW_ELEMS);
        }
    }
    return true;
}

} // namespace qwen4
