#pragma once
// Phase 2 WP-D: Upgraded Win32 IOCP Direct-IO 40.96 GB BF16 N-gram (PLE) Engine.
//
// Zero third-party dependencies (C++20 stdlib + kernel32 Win32 IOCP + optional CudaRuntime pinned ring).
// NEVER uses Windows OS mmap() on the 40.96 GB file (zero page-cache pollution!).
//
// Key Phase 2 upgrades over Phase 1 PleNgramStore (while preserving 100% Gate 4.8 invariants):
//   1. True Win32 CreateIoCompletionPort sliding-window async batch reader (QD=16..64):
//      - Reaps completions out-of-order via GetQueuedCompletionStatus and refills slots immediately
//        (eliminating stop-and-go wave stalls for batched M=2..4 MTP verify, 2-way concurrency, and prefill!).
//   2. High-density 4-way set-associative SoA exact BF16 row cache (fastrange64):
//      - Fits ~1,016,796 exact BF16 rows into 256.0 MiB (1.94x higher capacity than power-of-2 rounding!).
//      - Single-pass scatter: zero fallback re-reads even when cache_budget_mib == 0 or on huge prefill batches!
//   3. Exact Gate 4.8 preservation:
//      - Reuses exact 0-ULP compute_ple_row_indices (EOS=248044, NEVER 248046; self-EOS does not cut window).
//      - In-memory --ngram-canary overlay (NEVER mutates backing file or cached clean bytes).
//      - Pre-insert hit/miss counting (cold misses are NEVER counted as cache_hits!) + PleRequestDelta helper.
//   4. Red-Team #42/#50 Guardrail #3:
//      - Reports exact live & peak pinned host DMA ring bytes (pinned_host_bytes() / peak_pinned_host_bytes())
//        for accurate live /metrics qwen4_pinned_host_bytes accounting!

#include "cuda_driver.h"
#include "gguf.h"
#include "ple_ngram.h"
#include "types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct PleTokenTriplet {
    int32_t tok_cur   = 0;
    int32_t tok_prev1 = -1;
    int32_t tok_prev2 = -1;
};

struct PleIocpConfig {
    uint32_t        cache_budget_mib   = 256; // bounded user-space exact BF16 row cache (256 MiB @ 1M)
    uint32_t        decode_qd          = 16;  // IOCP queue depth for M=1..2 decode
    uint32_t        batch_qd           = 64;  // IOCP queue depth for M>=3 / prefill
    bool            use_cuda_pinned    = false; // if true and CudaRuntime* ready, pins 512 KiB DMA ring via cuMemHostAlloc
    PleCanaryConfig canary{};
};

// Per-request delta telemetry for Gate 4.8 zero-bypass proof & 2-way concurrency attribution.
struct PleRequestDelta {
    uint64_t lookups     = 0;
    uint64_t cache_hits  = 0;
    uint64_t nvme_reads  = 0;
    uint64_t nvme_bytes  = 0;
    double   io_wait_ms  = 0.0;
    double   total_io_ms = 0.0;
};

// Compute exact PLE row indices for a sequential M-token MTP/prefill batch (16 rows per token).
void compute_ple_row_indices_sequential(const Qwen4Config& cfg,
                                        const int32_t* tokens, size_t n_tokens,
                                        int32_t prev1_before_0, int32_t prev2_before_0,
                                        int32_t* out_rows /* size = n_tokens * cfg.ple_n_heads */) noexcept;

// Compute exact PLE row indices for M independent slots (e.g. 2-way concurrency).
void compute_ple_row_indices_multi_slot(const Qwen4Config& cfg,
                                        const PleTokenTriplet* triplets, size_t n_tokens,
                                        int32_t* out_rows /* size = n_tokens * cfg.ple_n_heads */) noexcept;

class PleNgramIocpStore {
public:
    PleNgramIocpStore() = default;
    ~PleNgramIocpStore();

    PleNgramIocpStore(const PleNgramIocpStore&) = delete;
    PleNgramIocpStore& operator=(const PleNgramIocpStore&) = delete;

    // Open 40.96 GB BF16 N-gram GGUF via Win32 FILE_FLAG_NO_BUFFERING|OVERLAPPED + CreateIoCompletionPort
    // (or POSIX pread + F_NOCACHE on macOS). `cuda` is optional (only used if cfg.use_cuda_pinned == true).
    bool open(const std::string& ple_gguf_path, const Qwen4Config& cfg,
              const PleIocpConfig& iocp_cfg, CudaRuntime* cuda, std::string& err);

    // Drop-in signature compatible with Phase 1 PleNgramStore::open(...)
    bool open(const std::string& ple_gguf_path, const Qwen4Config& cfg,
              uint32_t cache_budget_mib, const PleCanaryConfig& canary, std::string& err);

    // Offline unit test mode: attach an in-memory mock BF16 table (n_rows * 128 BF16)
    void open_in_memory(const uint16_t* bf16_table, uint64_t n_rows, const Qwen4Config& cfg,
                        const PleCanaryConfig& canary = {}, uint32_t cache_budget_mib = 0);

    void close();
    bool is_open() const noexcept { return is_open_; }

    // Two-phase async Layer-0 latency hiding interface:
    //   1) Call prefetch_async(row_ids, n_rows, err) BEFORE Layer 0 starts (submits QD=16..64 IOCP reads).
    //   2) Execute Layer 0 on GPU/CPU while KC3000 NVMe serves misses in background.
    //   3) Call wait_and_gather_f32(...) or wait_and_gather_bf16(...) right before Layer 1 PLE injection.
    bool prefetch_async(const int32_t* row_ids, size_t n_rows, std::string& err);
    bool wait_and_gather_f32(const int32_t* row_ids, size_t n_rows, float* out_f32, std::string& err);
    bool wait_and_gather_bf16(const int32_t* row_ids, size_t n_rows, uint16_t* out_bf16, std::string& err);

    // Synchronous convenience wrappers
    bool gather_f32(const int32_t* row_ids, size_t n_rows, float* out_f32, std::string& err) {
        return prefetch_async(row_ids, n_rows, err) && wait_and_gather_f32(row_ids, n_rows, out_f32, err);
    }
    bool gather_bf16(const int32_t* row_ids, size_t n_rows, uint16_t* out_bf16, std::string& err) {
        return prefetch_async(row_ids, n_rows, err) && wait_and_gather_bf16(row_ids, n_rows, out_bf16, err);
    }

    // Gate 4.8 & Red-Team #42/#50 Guardrail #3 Telemetry
    const PleStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = PleStats{}; }
    static PleRequestDelta delta_stats(const PleStats& before, const PleStats& after) noexcept;

    uint64_t data_offset() const noexcept { return data_offset_; }
    uint64_t n_rows_file() const noexcept { return n_rows_file_; }
    uint64_t cache_ram_bytes() const noexcept { return cache_ram_bytes_; }
    size_t   cache_capacity_rows() const noexcept { return n_sets_ * SET_WAYS; }

    // Exact live & peak CUDA-pinned host DMA ring bytes allocated by THIS subsystem via CudaRuntime::alloc_pinned().
    // Red-Team BUG-P2-7: ALREADY tracked inside CudaRuntime::pinned_peak_bytes() — NEVER double-count in /metrics!
    uint64_t pinned_host_bytes() const noexcept { return pinned_host_bytes_; }
    uint64_t peak_pinned_host_bytes() const noexcept { return peak_pinned_host_bytes_; }
    uint64_t dma_ring_bytes() const noexcept { return dma_ring_bytes_; }
    bool     owns_cuda_pinned() const noexcept { return dma_is_cuda_pinned_; }

private:
    static constexpr size_t SECTOR_BYTES = 4096;
    static constexpr size_t ROW_ELEMS    = 128;
    static constexpr size_t ROW_BYTES    = 256; // 128 * sizeof(bf16)
    static constexpr size_t MAX_ASYNC_QD = 64;
    static constexpr size_t OP_BUF_BYTES = SECTOR_BYTES * 2; // 8 KiB handles any row straddling a 4 KiB sector!
    static constexpr size_t SET_WAYS     = 4;

    struct WantedOut {
        uint64_t row_id  = 0;
        size_t   out_idx = 0;
    };

    struct PendingSector {
        uint64_t sector_offset = 0;
        uint32_t read_len      = SECTOR_BYTES;
        std::vector<WantedOut> wanted;
    };

    struct StashedHit {
        size_t   out_idx = 0;
        uint64_t row_id  = 0;
        std::array<uint16_t, ROW_ELEMS> bf16;
    };

    const uint16_t* cache_lookup(uint64_t row_id) noexcept;
    void            cache_insert(uint64_t row_id, const uint16_t* bf16_128) noexcept;
    void            emit_row_f32(uint64_t row_id, const uint16_t* bf16_128, float* dst128) const noexcept;
    void            emit_row_bf16(uint64_t row_id, const uint16_t* bf16_128, uint16_t* dst128) const noexcept;
    bool            finish_gather_impl(const int32_t* row_ids, size_t n_rows,
                                       float* out_f32, uint16_t* out_bf16, std::string& err);

    bool     is_open_            = false;
    bool     in_memory_          = false;
    uint64_t data_offset_        = 0;
    uint64_t n_rows_file_        = 0;
    uint64_t file_size_          = 0;

    const uint16_t* mem_table_   = nullptr;
    CudaRuntime*    cuda_        = nullptr;
    PleIocpConfig   iocp_cfg_{};
    PleStats        stats_{};

    // Bounded high-density 4-way SoA user-space exact BF16 row cache (ZERO OS page cache!)
    size_t                n_sets_          = 0;
    uint64_t              cache_ram_bytes_ = 0;
    std::vector<uint64_t> cache_tags_; // bit63 = ref_bit; low 63 bits = row_id; UINT64_MAX = empty
    std::vector<uint16_t> cache_rows_; // [n_sets_ * 4 * 128]

    // Pending async batch state
    bool                        has_pending_batch_   = false;
    bool                        has_inflight_io_     = false;
    uint32_t                    active_qd_           = 16;
    double                      prefetch_start_ms_   = 0.0;
    std::vector<int32_t>        batch_row_ids_;
    std::vector<StashedHit>     stashed_hits_;
    std::vector<PendingSector>  pending_sectors_;
    size_t                      next_submit_idx_     = 0;
    size_t                      inflight_count_      = 0;

    // Platform handles & bounded contiguous 512 KiB DMA ring (64 * 8 KiB)
    [[maybe_unused]] void* win_file_handle_    = nullptr;
    [[maybe_unused]] void* win_iocp_handle_    = nullptr;
    [[maybe_unused]] void* win_io_slots_       = nullptr;
    [[maybe_unused]] int   posix_fd_           = -1;

    uint8_t* dma_ring_base_      = nullptr;
    uint64_t dma_ring_bytes_     = 0;
    bool     dma_is_cuda_pinned_ = false;
    uint64_t pinned_host_bytes_      = 0;
    uint64_t peak_pinned_host_bytes_ = 0;
};

} // namespace qwen4
