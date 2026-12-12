#pragma once
// 40.96 GB BF16 N-gram (PLE) exact hash, zero-page-cache Direct-IO async reader,
// bounded user-space 0-ULP row cache, and Gate 4.8 canary perturbation interface.
// NEVER uses Windows mmap() on the 40.96 GB file (protects 32 GiB host RAM & desktop/WSL2).

#include "gguf.h"
#include "types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct PleCanaryConfig {
    bool     enabled = false;
    uint64_t row     = 0;
    uint16_t bf16_val = 0x3F80u; // fills all 128 dims of target row in memory only
};

struct PleStats {
    uint64_t total_lookups = 0;
    uint64_t cache_hits    = 0;
    uint64_t nvme_reads    = 0;
    uint64_t nvme_bytes    = 0;
    double   io_wait_ms    = 0.0;
    double   total_io_ms   = 0.0;
};

// Pure mathematical hash matching qwen4exp.cpp:1461-1487 bit-for-bit.
// prev1 = token at (p-1) or -1 if before BOS; prev2 = token at (p-2) or -1 if before BOS.
// CRITICAL: uses cfg.ple_eos_token_id (248044 <|endoftext|>), NEVER chat EOS (248046 <|im_end|>).
// Current token being EOS does NOT cut its own predecessor window!
void compute_ple_row_indices(const Qwen4Config& cfg,
                             int32_t tok_cur, int32_t tok_prev1, int32_t tok_prev2,
                             int32_t* out_rows /* size = cfg.ple_n_heads = 16 */) noexcept;

class PleNgramStore {
public:
    PleNgramStore() = default;
    ~PleNgramStore();

    PleNgramStore(const PleNgramStore&) = delete;
    PleNgramStore& operator=(const PleNgramStore&) = delete;

    // Opens the 40.96 GB BF16 N-gram GGUF via Win32 FILE_FLAG_NO_BUFFERING|OVERLAPPED (or pread on POSIX),
    // validates tensor shape [128, >=160003086] BF16, and allocates a bounded user-space exact row cache.
    bool open(const std::string& ple_gguf_path, const Qwen4Config& cfg,
              uint32_t cache_budget_mib, const PleCanaryConfig& canary, std::string& err);

    // For offline unit tests: attach an in-memory mock table (n_rows * 128 BF16)
    void open_in_memory(const uint16_t* bf16_table, uint64_t n_rows, const Qwen4Config& cfg,
                        const PleCanaryConfig& canary = {});

    void close();
    bool is_open() const noexcept { return is_open_; }

    // Async two-phase interface for Layer-0 latency hiding:
    //   1) Call prefetch_async(row_ids, n_rows) at t=0 BEFORE Layer 0 starts.
    //   2) Execute Layer 0 (GDN + MoE) on GPU/CPU while NVMe QD=16..64 Direct-IO runs in background.
    //   3) Call wait_and_gather_f32(row_ids, n_rows, out_f32) right before Layer 1 PLE projection.
    // out_f32 receives n_rows * 128 floats (for T tokens: n_rows = 16 * T -> [2048, T]).
    bool prefetch_async(const int32_t* row_ids, size_t n_rows, std::string& err);
    bool wait_and_gather_f32(const int32_t* row_ids, size_t n_rows, float* out_f32, std::string& err);

    // Synchronous convenience wrapper (prefetch + wait)
    bool gather_f32(const int32_t* row_ids, size_t n_rows, float* out_f32, std::string& err) {
        return prefetch_async(row_ids, n_rows, err) && wait_and_gather_f32(row_ids, n_rows, out_f32, err);
    }

    const PleStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = PleStats{}; }
    uint64_t data_offset() const noexcept { return data_offset_; }
    uint64_t n_rows_file() const noexcept { return n_rows_file_; }

private:
    static constexpr size_t SECTOR_BYTES   = 4096;
    static constexpr size_t ROW_ELEMS      = 128;
    static constexpr size_t ROW_BYTES      = 256; // 128 * sizeof(bf16)
    static constexpr size_t MAX_ASYNC_QD   = 64;

    // Bounded open-addressing + Clock-eviction exact BF16 row cache (ZERO OS page cache!)
    struct CacheSlot {
        uint64_t row_id = UINT64_MAX;
        uint8_t  ref_bit = 0;
        uint16_t data[ROW_ELEMS];
    };

    const uint16_t* cache_lookup(uint64_t row_id) noexcept;
    void cache_insert(uint64_t row_id, const uint16_t* bf16_128) noexcept;
    void emit_row_f32(uint64_t row_id, const uint16_t* bf16_128, float* dst128) const noexcept;

    bool     is_open_     = false;
    bool     in_memory_   = false;
    uint64_t data_offset_ = 0;
    uint64_t n_rows_file_ = 0;
    uint64_t file_size_   = 0;

    const uint16_t* mem_table_ = nullptr; // non-owning for unit tests
    PleCanaryConfig canary_{};
    PleStats        stats_{};

    // Bounded exact row cache
    std::vector<CacheSlot> cache_slots_;
    size_t cache_mask_  = 0;

    // Pending async Direct-IO batch (unique 4KB sectors)
    struct PendingSector {
        uint64_t sector_offset = 0;
        std::vector<uint64_t> wanted_rows;
        bool completed = false;
    };
    std::vector<PendingSector> pending_sectors_;
    bool has_pending_io_ = false;
    bool stats_counted_by_prefetch_ = false;
    double prefetch_start_ms_ = 0.0;

    // Platform file handle & aligned bounce buffers (opaque void* to keep header Win32-free)
    void*  win_handle_ = nullptr;
    [[maybe_unused]] int posix_fd_ = -1;
    std::vector<uint8_t*> bounce_bufs_; // MAX_ASYNC_QD aligned 4096-byte buffers
    std::vector<void*>    win_ov_;      // MAX_ASYNC_QD Win32 OVERLAPPED*
};

} // namespace qwen4
