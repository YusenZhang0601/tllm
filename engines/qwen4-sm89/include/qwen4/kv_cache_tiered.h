#pragma once
// Phase 2 WP-D: Native 1M 11-Layer Exact FP16 3-Tier KV Cache + Async Win32 IOCP Direct-IO
// + Indexer-First Async Overlap + Coupled Eviction + Multi-Slot Prefix Sharing + Direct-IO tok_embd Cache.
//
// Zero external dependencies (C++20 stdlib + kernel32 Win32 IOCP + dynamic CudaRuntime).
// ZERO truncation, ZERO forgetting, ZERO lossy KV compression, ZERO Windows OS page-cache thrashing!
//
// Design anchors (PHASE2_KERNEL_AND_REPACK_SPEC.md §5.1-§5.3 & PHASE1_AUDIT.md §3):
//   - Covers ALL 11 QSA layers: 10 trunk (3,7,11,15,19,23,27,31,35,39) + blk.40 MTP QSA layer.
//   - 8.0x lossless QSA Indexer: stores ONLY FP16 pooled keys (128 elems = 256 B/block):
//       11 layers * 262,144 blocks * 256 B = 704.0 MiB at 1M (eliminates llama.cpp's 5.50 GiB [raw|pooled]!).
//     Includes exact ROLLBACK_RING = 32 for 0-ULP MTP rollback across block boundaries.
//   - Unified alignas(4096) 8,192 B (2 x 4 KiB NVMe sectors) block layout QsaKvBlockFP16:
//       k[4][2][256] (4,096 B, sector 0) + v[4][2][256] (4,096 B, sector 1)
//     Identical across Tier 1 (VRAM), Tier 2 (RAM), and Tier 3 (NVMe) so ONE 8 KiB Direct-IO read
//     fetches both K & V for 4 tokens and transfers directly with ZERO reformatting!
//   - Tier 1 (VRAM Hot Block Pool): pinned attention sinks (blocks 0..15) + pinned recent window
//     + Clock-Pro / LRU-K scan-resistant hot blocks.
//   - Tier 2 (RAM Warm Block Pool): VirtualAlloc/munmap 4 MiB OS slabs strictly bounded within
//     Tony's <= 13.50 GiB RAM ceiling & >= 3,072 MiB system available RAM floor.
//   - Tier 3 (NVMe Direct-IO Cold Block Store): Win32 CreateFileW(NO_BUFFERING|OVERLAPPED)
//     + CreateIoCompletionPort (QD=16 decode / QD=64 prefill), LBA-sorted sliding-window batch I/O
//     into a bounded 16 MiB pinned host DMA ring. Sealed blocks are immutable (written ONCE, dirty_nvme=0).
//   - Red-Team #42 Guardrail #2 Coupled Eviction: shrink_tier2_ram_bytes(bytes_to_free) flushes dirty
//     Tier-2 slabs to Tier-3 NVMe and VirtualFree/munmaps slabs immediately back to the OS!
//   - Red-Team #42/#50 Guardrail #3: pinned_host_bytes() & peak_pinned_host_bytes() expose exact
//     pinned DMA ring usage for live /metrics qwen4_pinned_host_bytes validation.

#include "cuda_driver.h"
#include "gguf.h"
#include "types.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// ============================================================================
// 1. Exact Physical Constants & Unified 8 KiB Block Layout
// ============================================================================

static constexpr uint32_t QSA_TIERED_BLOCK_TOKENS   = 4;
static constexpr uint32_t QSA_TIERED_KV_HEADS       = 2;
static constexpr uint32_t QSA_TIERED_HEAD_DIM       = 256;
static constexpr uint32_t QSA_TIERED_KV_ELEMS_TOK   = QSA_TIERED_KV_HEADS * QSA_TIERED_HEAD_DIM; // 512
static constexpr size_t   QSA_TIERED_BLOCK_BYTES    = 8192; // 2 x 4,096 B NVMe sectors
static constexpr uint32_t QSA_TIERED_INDEXER_DIM    = 128;
static constexpr size_t   QSA_TIERED_INDEXER_BYTES  = QSA_TIERED_INDEXER_DIM * sizeof(uint16_t); // 256 B/block
static constexpr uint32_t QSA_TIERED_ROLLBACK_RING  = 32;
static constexpr uint32_t QSA_TIERED_MAX_SLOTS      = 8;
static constexpr uint32_t QSA_TIERED_MAX_IOCP_QD    = 64;
static constexpr uint32_t QSA_TIERED_DEFAULT_DECODE_QD  = 16;
static constexpr uint32_t QSA_TIERED_DEFAULT_PREFILL_QD = 64;
static constexpr uint32_t QSA_TIERED_PREFETCH_SLOTS     = 2; // Dual-channel async NVMe prefetch (mB[i] / mB[i+1])

// Tier-2 OS slab granularity: 512 blocks * 8 KiB = 4.00 MiB per VirtualAlloc/munmap slab
static constexpr uint32_t QSA_TIER2_SLAB_BLOCKS     = 512;
static constexpr size_t   QSA_TIER2_SLAB_BYTES      = static_cast<size_t>(QSA_TIER2_SLAB_BLOCKS) * QSA_TIERED_BLOCK_BYTES; // 4 MiB

// Tony host RAM hard guardrails (PHASE2_KERNEL_AND_REPACK_SPEC.md §5.1, PHASE1_AUDIT.md §3)
static constexpr uint64_t TONY_MAX_PROCESS_RAM_BYTES   = 13824ULL * 1024ULL * 1024ULL; // 13.50 GiB
static constexpr uint64_t TONY_MIN_SYS_RAM_AVAIL_BYTES = 3072ULL * 1024ULL * 1024ULL;  // 3,072 MiB

static constexpr uint32_t QSA_INVALID_PHYS_ID = UINT32_MAX;

// Exact 8,192 B (2 x 4 KiB NVMe sectors) block layout — identical across Tier 1, Tier 2, Tier 3!
// K and V are packed in one 8 KiB block so ONE 8 KiB Direct-IO read fetches both K & V of all 4 tokens.
struct alignas(4096) QsaKvBlockFP16 {
    uint16_t k[QSA_TIERED_BLOCK_TOKENS][QSA_TIERED_KV_HEADS][QSA_TIERED_HEAD_DIM]; // 4,096 B (sector 0)
    uint16_t v[QSA_TIERED_BLOCK_TOKENS][QSA_TIERED_KV_HEADS][QSA_TIERED_HEAD_DIM]; // 4,096 B (sector 1)

    uint16_t*       k_tok(uint32_t sub) noexcept       { return &k[sub][0][0]; }
    const uint16_t* k_tok(uint32_t sub) const noexcept { return &k[sub][0][0]; }
    uint16_t*       v_tok(uint32_t sub) noexcept       { return &v[sub][0][0]; }
    const uint16_t* v_tok(uint32_t sub) const noexcept { return &v[sub][0][0]; }
};
static_assert(sizeof(QsaKvBlockFP16) == 8192, "QsaKvBlockFP16 must be exactly 8,192 B");
static_assert(alignof(QsaKvBlockFP16) == 4096, "QsaKvBlockFP16 must be 4,096 B aligned");

enum class BlockTier : uint8_t {
    NONE    = 0,
    VRAM_T1 = 1,
    RAM_T2  = 2,
    NVME_T3 = 3,
};

// QsaBlockMeta::flags bitmask (bits 0..2 match PHASE2_KERNEL_AND_REPACK_SPEC.md §5.2 directly)
static constexpr uint8_t QSA_BLK_FLAG_PINNED_RECENT = 1u << 0; // bit0: pinned recent window / active block
static constexpr uint8_t QSA_BLK_FLAG_DIRTY_NVME    = 1u << 1; // bit1: modified since last NVMe write
static constexpr uint8_t QSA_BLK_FLAG_INFLIGHT_IO   = 1u << 2; // bit2: async IOCP I/O currently in flight
static constexpr uint8_t QSA_BLK_FLAG_PINNED_SINK   = 1u << 3; // bit3: pinned attention sink block (0..15)
static constexpr uint8_t QSA_BLK_FLAG_SEALED        = 1u << 4; // bit4: 4/4 tokens complete (immutable unless rollback)
static constexpr uint8_t QSA_BLK_FLAG_ON_NVME       = 1u << 5; // bit5: clean copy persisted on Tier-3 NVMe
static constexpr uint8_t QSA_BLK_FLAG_CLOCK_REF     = 1u << 6; // bit6: Clock-Pro / LRU-K reference bit
static constexpr uint8_t QSA_BLK_FLAG_PINNED_FETCH  = 1u << 7; // bit7: protected for active Top-512 gather

// Compact 16 B per-block metadata -> 11 layers * 262,144 blocks * 16 B = 44.0 MiB at 1M!
struct QsaBlockMeta {
    int32_t  t1_slot   = -1; // >=0 if resident in Tier-1 VRAM pool, else -1
    int32_t  t2_slot   = -1; // >=0 if resident in Tier-2 RAM pool,  else -1
    uint32_t last_step = 0;  // monotonic step for Clock-Pro / LRU-K eviction
    uint8_t  flags     = 0;  // QSA_BLK_FLAG_*
    uint8_t  hit_count = 0;  // saturating access counter for Clock-Pro / LRU-K hotness
    uint16_t refcount  = 0;  // 0 = free; >=1 = live (>1 when prefix-shared across slots)

    BlockTier highest_tier() const noexcept {
        if (t1_slot >= 0) return BlockTier::VRAM_T1;
        if (t2_slot >= 0) return BlockTier::RAM_T2;
        if (flags & QSA_BLK_FLAG_ON_NVME) return BlockTier::NVME_T3;
        return BlockTier::NONE;
    }
};
static_assert(sizeof(QsaBlockMeta) == 16, "QsaBlockMeta must be exactly 16 B");

// ============================================================================
// 2. Budget Planner & System Memory Probing (Red-Team #42 Guardrail #2)
// ============================================================================

// Returns live OS available physical RAM in bytes (Win32 GlobalMemoryStatusEx / POSIX).
uint64_t query_system_available_ram_bytes() noexcept;

struct TieredKvBudgetInput {
    uint32_t max_ctx                     = 1048576;
    uint32_t n_qsa_layers                = 11;    // 10 trunk + 1 blk.40 MTP
    uint32_t max_slots                   = 1;     // 1 for 1M single-slot, 2 for 2-way concurrency
    bool     indexer_on_gpu              = true;  // true: Plan C / G2 (0 RAM); false: Plan G1 (704 MiB RAM)
    uint32_t vram_t1_budget_mib          = 256;   // 256 MiB (Plan C / G1) or 128 MiB (Plan G2)
    uint32_t ram_t2_desired_mib          = 2560;  // desired warm Tier-2 RAM pool (clamped to safe RAM ceiling!)
    uint32_t dma_ring_mib                = 16;    // bounded pinned host DMA ring (16 MiB = 2,048 8 KiB blocks)
    uint64_t process_ram_ceiling_bytes   = TONY_MAX_PROCESS_RAM_BYTES;   // <= 13.50 GiB
    uint64_t min_sys_ram_avail_bytes     = TONY_MIN_SYS_RAM_AVAIL_BYTES; // >= 3,072 MiB
    uint64_t live_sys_ram_avail_bytes    = 0;     // 0 -> auto-query OS; >0 -> deterministic override for planning/tests
    uint64_t non_kv_process_ram_bytes    = 0;     // cold experts + PLE cache + runtime overhead + non-KV pinned buffers
    uint64_t tok_embd_cache_bytes        = 32ULL * 1024ULL * 1024ULL; // 32 MiB Direct-IO cache at >=256K
};

struct TieredKvBudgetPlan {
    uint32_t n_qsa_layers                = 0;
    uint32_t max_blocks_per_layer        = 0;
    uint64_t max_total_blocks            = 0;
    uint64_t indexer_vram_bytes          = 0;
    uint64_t indexer_ram_bytes           = 0;
    uint64_t metadata_ram_bytes          = 0;
    uint64_t t1_vram_bytes               = 0;
    uint32_t t1_capacity_blocks          = 0;
    uint64_t t2_ram_bytes                = 0;
    uint32_t t2_capacity_blocks          = 0;
    uint32_t t2_slabs                    = 0;
    uint64_t dma_ring_pinned_bytes       = 0;
    uint64_t tok_embd_cache_ram_bytes    = 0;
    uint64_t tier3_nvme_max_bytes        = 0;
    uint64_t effective_ram_ceiling_bytes = 0;
    uint64_t projected_total_ram_bytes   = 0;
    bool     within_ram_ceiling          = false;
    bool     requires_tier3_nvme         = false;
};

// Deterministic planner verifying <= 13.50 GiB process RAM & >= 3,072 MiB OS headroom.
TieredKvBudgetPlan compute_tiered_kv_budget(const TieredKvBudgetInput& in) noexcept;

// ============================================================================
// 3. TieredKvCache Configuration, Telemetry & Async Gather Result
// ============================================================================

struct TieredKvConfig {
    uint32_t    max_ctx              = 16384;
    bool        enable_mtp           = true;  // includes blk.40 as 11th QSA layer!
    uint32_t    max_slots            = 2;     // supports 2-way concurrency (slot_id = 0, 1)
    bool        indexer_on_gpu       = false; // true if CudaRuntime* is active and VRAM budget allows 704 MiB
    uint32_t    t1_vram_budget_mib   = 256;   // Tier-1 VRAM hot block pool (0 disables Tier-1)
    uint32_t    t2_ram_budget_mib    = 2560;  // Tier-2 RAM warm block pool (auto-clamped to <= 13.50 GiB ceiling)
    uint32_t    t2_min_slabs         = 1;     // minimum surviving 4 MiB slabs on coupled eviction (0 allows full spill)
    uint32_t    dma_ring_mib         = 16;    // bounded pinned DMA ring for Tier-3 NVMe IOCP (16 MiB default)
    uint32_t    decode_iocp_qd       = QSA_TIERED_DEFAULT_DECODE_QD;  // 16
    uint32_t    prefill_iocp_qd      = QSA_TIERED_DEFAULT_PREFILL_QD; // 64
    uint32_t    sink_blocks          = 16;    // pin attention sink blocks 0..15 in Tier 1
    uint32_t    recent_window_blocks = 16;    // pin most recent 16 blocks (64 tokens) per layer
    bool        eager_nvme_mirror    = false; // if true, mirrors newly sealed blocks to NVMe immediately
    std::string kv_nvme_path;                 // Tier-3 Direct-IO spill file (e.g., ./kv_pool.bin)

    // RAM safety ceiling enforcement
    uint64_t    process_ram_ceiling_bytes = TONY_MAX_PROCESS_RAM_BYTES;
    uint64_t    min_sys_ram_avail_bytes   = TONY_MIN_SYS_RAM_AVAIL_BYTES;
    uint64_t    non_kv_process_ram_bytes  = 0;

    // Unit-test / offline simulation option (allocates host-backed simulated VRAM pool when cuda == nullptr)
    bool        simulate_vram_for_test    = false;
    uint32_t    test_t1_capacity_blocks   = 0; // if >0, overrides t1_vram_budget_mib block count directly
    uint32_t    test_t2_capacity_blocks   = 0; // if >0, overrides t2_ram_budget_mib (rounded up to slabs or exact)
    uint32_t    test_slab_blocks          = 0; // if >0, overrides QSA_TIER2_SLAB_BLOCKS for lightweight unit tests
};

struct TieredKvStats {
    // Tier hit/miss telemetry
    uint64_t t1_hits                 = 0;
    uint64_t t2_hits                 = 0;
    uint64_t t3_nvme_misses          = 0;

    // Direct-IO NVMe telemetry
    uint64_t nvme_reads              = 0;
    uint64_t nvme_writes             = 0;
    uint64_t nvme_bytes_read         = 0;
    uint64_t nvme_bytes_written      = 0;
    uint64_t t1_evictions_zero_copy  = 0;
    uint64_t t1_evictions_d2h        = 0;
    uint64_t t2_evictions_zero_write = 0; // sealed immutable blocks evicted with 0 disk writes!
    uint64_t t2_evictions_flushed    = 0;

    // Coupled eviction telemetry (Red-Team #42 Guardrail #2)
    uint64_t coupled_shrink_calls       = 0;
    uint64_t coupled_shrink_bytes_freed = 0;

    // Indexer-first async overlap latency & dual-channel background prefetch telemetry
    double   fetch_exposed_wait_ms   = 0.0;
    double   fetch_total_overlap_ms  = 0.0;
    uint64_t bg_prefetch_batches     = 0;
    uint64_t bg_prefetch_blocks      = 0;

    // Exact live & peak memory accounting (Red-Team #42/#50 Guardrail #3)
    uint64_t t1_vram_bytes           = 0;
    uint64_t t2_ram_bytes            = 0;
    uint64_t indexer_vram_bytes      = 0;
    uint64_t indexer_ram_bytes       = 0;
    uint64_t metadata_ram_bytes      = 0;
    uint64_t pinned_host_bytes       = 0; // live CUDA-pinned host DMA ring bytes
    uint64_t peak_pinned_host_bytes  = 0; // high-water mark for qwen4_pinned_host_bytes!
    uint64_t dma_ring_bytes          = 0; // total DMA ring bytes (CUDA-pinned or 4K-aligned host)
};

// Output of wait_and_gather_top512() consumed by GPU q4_qsa_sparse_gqa_f16 or CPU sparse GQA.
struct GatheredTopBlocks {
    uint32_t slot_id     = 0;
    uint32_t model_layer = 0;
    uint32_t n_blocks    = 0;

    std::vector<uint32_t>              block_ids;      // logical block IDs (sorted ascending)
    std::vector<int32_t>               t1_slots;       // Tier-1 VRAM slot indices (-1 if T1 disabled)
    std::vector<CUdeviceptr_t>         t1_device_ptrs; // exact GPU device ptrs to QsaKvBlockFP16 (0 if no CUDA)
    std::vector<const QsaKvBlockFP16*> host_ptrs;      // valid host QsaKvBlockFP16* (for CPU GQA / verification)

    CUdeviceptr_t d_t1_slot_table = 0; // device pointer to int32_t[n_blocks] slot indices when CUDA active
    uint32_t t1_hits         = 0;
    uint32_t t2_hits         = 0;
    uint32_t t3_misses       = 0;
    double   exposed_wait_ms = 0.0;
    double   total_overlap_ms = 0.0;
};

// ============================================================================
// 4. TieredKvCache — 11-Layer 1M 3-Tier Exact FP16 KV + Indexer Manager
// ============================================================================

class TieredKvCache {
public:
    TieredKvCache() = default;
    ~TieredKvCache();

    TieredKvCache(const TieredKvCache&) = delete;
    TieredKvCache& operator=(const TieredKvCache&) = delete;

    // Initialize 3-tier KV cache for all active QSA layers (10 trunk or 11 incl. blk.40 MTP).
    // `cuda` may be nullptr for CPU-only / offline unit test execution.
    bool init(const Qwen4Config& cfg, const TieredKvConfig& tk_cfg, CudaRuntime* cuda, std::string& err);
    void shutdown();

    bool is_initialized() const noexcept { return initialized_; }

    // QSA layer topology (covers trunk 3,7,11,15,19,23,27,31,35,39 + blk.40 MTP)
    uint32_t n_qsa_layers() const noexcept { return static_cast<uint32_t>(qsa_model_layers_.size()); }
    const std::vector<uint32_t>& qsa_model_layers() const noexcept { return qsa_model_layers_; }
    bool has_qsa(uint32_t model_layer) const noexcept {
        return model_layer < model_to_qsa_idx_.size() && model_to_qsa_idx_[model_layer] >= 0;
    }
    int32_t qsa_layer_index(uint32_t model_layer) const noexcept {
        return model_layer < model_to_qsa_idx_.size() ? model_to_qsa_idx_[model_layer] : -1;
    }

    // Multi-slot sequence management (slot_id in [0, max_slots))
    uint32_t max_slots() const noexcept { return max_slots_; }
    void reset_slot(uint32_t slot_id);
    void reset_all();

    // Zero-copy Copy-on-Write prefix sharing across slots (e.g. shared system prompt for 2-way concurrency!).
    // Shares complete 4-token blocks [0 .. prefix_tokens/4 - 1] via refcount++ and copies partial tail if any.
    bool fork_slot_prefix(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_tokens, std::string& err);

    // Per-slot token history (for PLE predecessor lookup)
    void push_token_history(uint32_t slot_id, int32_t tok);
    int32_t prev_token(uint32_t slot_id, size_t steps_back) const noexcept;
    const std::vector<int32_t>& token_history(uint32_t slot_id) const;
    void truncate_token_history(uint32_t slot_id, uint32_t new_len);
    uint32_t seq_len(uint32_t slot_id, uint32_t model_layer) const noexcept;

    // ------------------------------------------------------------------------
    // Exact FP16 KV Write / Read (0-bit-error across Tier 1 / Tier 2 / Tier 3)
    // ------------------------------------------------------------------------
    bool write_kv(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                  const float* k_f32_512, const float* v_f32_512, std::string& err);
    bool write_kv(uint32_t model_layer, uint32_t pos,
                  const float* k_f32_512, const float* v_f32_512, std::string& err) {
        return write_kv(0, model_layer, pos, k_f32_512, v_f32_512, err);
    }

    bool write_kv_f16(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                      const uint16_t* k_f16_512, const uint16_t* v_f16_512, std::string& err);

    // Bulk prefill / MTP batch write: writes `count` contiguous tokens [base_pos .. base_pos + count - 1]
    // for exact FP16 KV (k_f32[count * 512], v_f32[count * 512]) and 8.0x lossless QSA Indexer
    // (idx_k_raw_f32[count * 128], idx_k_norm_f32[128]) under a single lock with F16C FP32->FP16 conversion,
    // 1 bulk async pooled-key H2D per <= 256 blocks, and bulk async Tier-1 uploads (ZERO per-token sync h2d!).
    // Either (k_f32 && v_f32) or (idx_k_raw_f32 && idx_k_norm_f32) may be nullptr to update only one half;
    // when both are non-null, produces 0-ULP bit-identical state to serial append_indexer_k + write_kv.
    bool write_kv_and_indexer_batch(uint32_t slot_id, uint32_t model_layer,
                                    uint32_t base_pos, uint32_t count,
                                    const float* k_f32, const float* v_f32,
                                    const float* idx_k_raw_f32, const float* idx_k_norm_f32,
                                    std::string& err);
    bool write_kv_and_indexer_batch(uint32_t model_layer,
                                    uint32_t base_pos, uint32_t count,
                                    const float* k_f32, const float* v_f32,
                                    const float* idx_k_raw_f32, const float* idx_k_norm_f32,
                                    std::string& err) {
        return write_kv_and_indexer_batch(0, model_layer, base_pos, count,
                                          k_f32, v_f32, idx_k_raw_f32, idx_k_norm_f32, err);
    }

    bool read_kv_f32(uint32_t slot_id, uint32_t model_layer, uint32_t tok_idx,
                     float* k_f32_512, float* v_f32_512, std::string& err);
    bool read_kv_f32(uint32_t model_layer, uint32_t tok_idx,
                     float* k_f32_512, float* v_f32_512, std::string& err) {
        return read_kv_f32(0, model_layer, tok_idx, k_f32_512, v_f32_512, err);
    }

    bool read_block_f16(uint32_t slot_id, uint32_t model_layer, uint32_t logical_blk,
                        QsaKvBlockFP16& out_blk, std::string& err);

    // ------------------------------------------------------------------------
    // 8.0x Lossless QSA Indexer (pooled FP16 keys ONLY + ROLLBACK_RING = 32)
    // ------------------------------------------------------------------------
    bool append_indexer_k(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                          const float* k_raw_128, const float* idx_k_norm_128, std::string& err);
    bool append_indexer_k(uint32_t model_layer, uint32_t pos,
                          const float* k_raw_128, const float* idx_k_norm_128, std::string& err) {
        return append_indexer_k(0, model_layer, pos, k_raw_128, idx_k_norm_128, err);
    }

    // Exact CPU Lightning Indexer block selector (matching Phase 1 ops_cpu.cpp bit-for-bit).
    // Returns sorted Top-512 complete block IDs + incomplete trailing tail token range [out_tail_start, +out_tail_count).
    bool select_top_blocks_cpu(uint32_t slot_id, uint32_t model_layer,
                               const float* q_idx_4x128, uint32_t cur_pos,
                               std::vector<uint32_t>& out_top_blocks,
                               uint32_t& out_tail_start, uint32_t& out_tail_count,
                               std::string& err) const;

    // Direct pointers for GPU q4_qsa_indexer_topk_fused / q4_indexer_append_k_f16 / CPU inspection
    CUdeviceptr_t   indexer_keys_device_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept;
    CUdeviceptr_t   indexer_tail_raw_device_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept;
    CUdeviceptr_t   indexer_recent_raw_device_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept;
    const uint16_t* indexer_keys_host_ptr(uint32_t slot_id, uint32_t model_layer) const noexcept;
    uint32_t        indexer_num_complete_blocks(uint32_t slot_id, uint32_t model_layer) const noexcept;

    // ------------------------------------------------------------------------
    // Wave 6 Zero-Sync GPU-Direct Tier-1 KV & Indexer Accounting (CUDA Graph!)
    // ------------------------------------------------------------------------
    // Prepares physical/T1 block slot(s) for direct GPU FP16 KV writes (q4_imrope_qknorm_fused) and
    // GPU Indexer writes (q4_indexer_append_k_f16) with ZERO D2H, ZERO H2D, and ZERO cuda_.sync() during decode!
    //  - Detaches any stale T2 mirror so T1 is the sole authoritative copy (lazy D2H to T2 only if evicted later).
    //  - Syncs CPU->GPU tail_raw_k/recent_raw_k ONCE on prefill->decode transition (0 transfers in steady decode).
    //  - Returns out_t1_slot < 0 (with return true) if Tier-1 is disabled (caller falls back to CPU write_kv).
    bool prepare_gpu_direct_kv_step(uint32_t slot_id, uint32_t model_layer, uint32_t pos,
                                    int32_t& out_t1_slot, bool& out_all_t1_resident, std::string& err);
    bool commit_gpu_direct_kv_step(uint32_t slot_id, uint32_t model_layer, uint32_t pos, std::string& err);

    // Batched variant for M=1..4 MTP verify (handles crossing a 4-token block boundary atomically:
    // out_t1_slot0 is first_blk = base_pos/4; out_t1_slot1 is last_blk = (base_pos+count-1)/4 or -1 if same block).
    bool prepare_gpu_direct_kv_batch(uint32_t slot_id, uint32_t model_layer,
                                     uint32_t base_pos, uint32_t count,
                                     int32_t& out_t1_slot0, int32_t& out_t1_slot1,
                                     bool& out_all_t1_resident, std::string& err);
    bool commit_gpu_direct_kv_batch(uint32_t slot_id, uint32_t model_layer,
                                    uint32_t base_pos, uint32_t count, std::string& err);

    // O(1)-cached residency check & single-lock logical->T1 slot table export for GPU prefill / CUDA Graph.
    bool is_layer_all_t1_resident(uint32_t slot_id, uint32_t model_layer) const noexcept;
    bool export_layer_blk_to_t1(uint32_t slot_id, uint32_t model_layer,
                                int32_t* out_slots, uint32_t max_blocks,
                                uint32_t& out_n_blocks) const noexcept;

    // Offline unit-test helper: direct pointer to simulated VRAM block when simulate_vram_for_test=true (nullptr in GPU mode).
    QsaKvBlockFP16* sim_vram_block_ptr(int32_t t1_slot) noexcept;

    // ------------------------------------------------------------------------
    // 0-ULP MTP Rollback Across Block Boundaries
    // ------------------------------------------------------------------------
    // Truncates a QSA layer back to `new_len` tokens:
    //  - Discards/unrefs logical blocks beyond (new_len + 3)/4
    //  - Unseals any partial boundary block (clearing ON_NVME & setting DIRTY_NVME so next seal writes fresh!)
    //  - Reconstructs exact incomplete tail raw keys from ROLLBACK_RING=32
    bool truncate_qsa(uint32_t slot_id, uint32_t model_layer, uint32_t new_len, std::string& err);
    bool truncate_qsa(uint32_t model_layer, uint32_t new_len, std::string& err) {
        return truncate_qsa(0, model_layer, new_len, err);
    }
    bool truncate_all_trunk_qsa(uint32_t slot_id, uint32_t new_len, std::string& err);

    // ------------------------------------------------------------------------
    // Indexer-First Async Overlap API (§5.3) & Dual-Channel Prefill Prefetch
    // ------------------------------------------------------------------------
    // Phase 1 (call IMMEDIATELY after idx_q_proj -> Top-512 block IDs, BEFORE attn_q/k/v + QK-Norm + IMRoPE,
    //   OR in prefill for next mini-batch mB[i+1] on prefetch_slot=1 while GPU runs mB[i] on prefetch_slot=0!):
    //   - Checks QsaBlockMeta for all requested blocks; pins them with refcounted FLAG_PINNED_FETCH.
    //   - Kicks off Win32 IOCP QD=16 (decode) or background QD=64 IOCP pump (prefill_mode=true) LBA-sorted
    //     async 8 KiB reads into channel prefetch_slot's dedicated pinned DMA ring half (0 extra pinned RAM!).
    //   - Kicks off async H2D transfers for Tier-2 RAM blocks missing from Tier-1 VRAM.
    bool begin_fetch_top512_async(uint32_t slot_id, uint32_t model_layer,
                                  const uint32_t* top_block_ids, size_t n_blocks,
                                  std::string& err, bool prefill_mode = false,
                                  uint32_t prefetch_slot = 0);
    bool begin_fetch_top512_async(uint32_t model_layer,
                                  const uint32_t* top_block_ids, size_t n_blocks,
                                  std::string& err, bool prefill_mode = false,
                                  uint32_t prefetch_slot = 0) {
        return begin_fetch_top512_async(0, model_layer, top_block_ids, n_blocks, err, prefill_mode, prefetch_slot);
    }

    // Phase 2 (call AFTER attn_q/k/v + QK-Norm + IMRoPE + write_kv finishes, or before launching mB[i+1] GQA):
    //   - Drains remaining IOCP completions (or harvests already-completed background prefill wave),
    //     promotes blocks into T2 & T1 (H2D), populates GatheredTopBlocks with T1 VRAM slots/device ptrs & host ptrs.
    bool wait_and_gather_top512(uint32_t slot_id, uint32_t model_layer,
                                GatheredTopBlocks& out, std::string& err,
                                uint32_t prefetch_slot = 0);
    bool wait_and_gather_top512(uint32_t model_layer,
                                GatheredTopBlocks& out, std::string& err,
                                uint32_t prefetch_slot = 0) {
        return wait_and_gather_top512(0, model_layer, out, err, prefetch_slot);
    }

    // Release FLAG_PINNED_FETCH after q4_qsa_sparse_gqa_f16 completes on this layer.
    // Default prefetch_slot == UINT32_MAX releases all channels on that layer (legacy single-channel behavior);
    // passing 0 or 1 releases ONLY that channel's pins while keeping the sibling prefetch channel protected!
    void release_fetch_pins(uint32_t slot_id, uint32_t model_layer, uint32_t prefetch_slot = UINT32_MAX);

    // ------------------------------------------------------------------------
    // Red-Team #42 Guardrail #2: Coupled Eviction (WP-C VRAM->RAM Demotion Hook)
    // ------------------------------------------------------------------------
    // Immediately flushes dirty sealed blocks from top Tier-2 4 MiB slabs to Tier-3 NVMe (via IOCP),
    // relocates active unsealed/pinned blocks to surviving lower slabs, and releases freed slabs
    // back to the OS via VirtualFree/munmap. Returns exact bytes freed from Tier-2 RAM.
    size_t shrink_tier2_ram_bytes(size_t bytes_to_free, std::string& err);
    size_t shrink_tier2_ram_bytes(size_t bytes_to_free);

    // Optional symmetric growth when GPU/RAM headroom returns (e.g. desktop game exits).
    size_t grow_tier2_ram_bytes(size_t bytes_to_add, std::string& err);

    // Explicitly flush all dirty sealed Tier-2 blocks to Tier-3 NVMe (batch IOCP QD=64).
    bool flush_dirty_blocks_to_nvme(std::string& err);

    // ------------------------------------------------------------------------
    // Live Telemetry & Hardware Pointers
    // ------------------------------------------------------------------------
    TieredKvStats stats() const noexcept;
    void reset_counters() noexcept;

    CUdeviceptr_t t1_vram_pool_base() const noexcept { return d_t1_pool_; }
    uint32_t      t1_capacity_blocks() const noexcept { return t1_capacity_blocks_; }
    uint32_t      t2_capacity_blocks() const noexcept { return t2_capacity_blocks_; }
    uint64_t      tier1_vram_bytes() const noexcept { return static_cast<uint64_t>(t1_capacity_blocks_) * QSA_TIERED_BLOCK_BYTES; }
    uint64_t      tier2_ram_bytes() const noexcept { return static_cast<uint64_t>(t2_slabs_.size()) * slab_bytes_; }
    // Exact live & peak CUDA-pinned bytes allocated by THIS subsystem via CudaRuntime::alloc_pinned().
    // Red-Team BUG-P2-7: ALREADY tracked inside CudaRuntime::pinned_peak_bytes() — NEVER double-count in /metrics!
    uint64_t      pinned_host_bytes() const noexcept { return stats_.pinned_host_bytes; }
    uint64_t      peak_pinned_host_bytes() const noexcept { return stats_.peak_pinned_host_bytes; }
    bool          owns_cuda_pinned() const noexcept { return dma_ring_is_cuda_pinned_ || pinned_stage_ != nullptr; }
    bool          tier3_nvme_enabled() const noexcept { return nvme_enabled_; }

    // Inspection helper (useful for unit tests & diagnostics)
    BlockTier     block_tier(uint32_t slot_id, uint32_t model_layer, uint32_t logical_blk) const noexcept;
    QsaBlockMeta  block_meta(uint32_t slot_id, uint32_t model_layer, uint32_t logical_blk) const noexcept;

private:
    struct LayerSlotState {
        uint32_t n_tokens   = 0;
        uint32_t tail_count = 0;

        // Logical block -> physical block ID (QSA_INVALID_PHYS_ID if unallocated)
        std::vector<uint32_t> blk_to_phys;

        // 8.0x lossless Indexer: ONLY pooled FP16 keys [max_blocks * 128] (EITHER host OR GPU, never duplicated!)
        std::vector<uint16_t> pooled_keys_host;
        CUdeviceptr_t         d_pooled_keys  = 0;
        CUdeviceptr_t         d_tail_raw_k   = 0; // [4 * 128] F32 on GPU (2 KiB) for q4_indexer_append_k_f16
        CUdeviceptr_t         d_recent_raw_k = 0; // [ROLLBACK_RING * 128] F32 on GPU (16 KiB) for 0-ULP MTP rollback
        bool                  gpu_idx_raw_dirty_host = false; // CPU tail/recent newer than GPU
        bool                  gpu_idx_raw_dirty_dev  = false; // GPU tail/recent newer than CPU
        std::vector<int32_t>  pool_first_pos;
        std::vector<float>    tail_raw_k;   // [4 * 128] F32
        std::vector<float>    recent_raw_k; // [ROLLBACK_RING * 128] F32

        // O(1) cached all-blocks-in-T1 residency tracker (invalidated only on T1 eviction/promotion epoch)
        mutable bool          all_t1_valid       = true;
        mutable bool          all_t1_value       = true;
        mutable uint64_t      all_t1_evict_epoch = 0;
        mutable uint64_t      all_t1_promo_epoch = 0;

        // Per-channel active fetch pins to unpin cleanly after attention finishes
        std::vector<uint32_t> pinned_fetch_phys[QSA_TIERED_PREFETCH_SLOTS];
    };

    struct SeqSlot {
        std::vector<int32_t>        token_history;
        std::vector<LayerSlotState> layers; // indexed by qsa_layer_index [0 .. n_qsa_layers-1]
    };

    struct Tier2Slab {
        QsaKvBlockFP16* ptr = nullptr; // VirtualAlloc / mmap aligned slab of `slab_blocks_` blocks
    };

    struct PendingFetchState {
        bool     active      = false;
        uint32_t channel     = 0;
        uint32_t slot_id     = 0;
        uint32_t model_layer = 0;
        int32_t  qsa_idx     = -1;
        uint32_t qd          = QSA_TIERED_DEFAULT_DECODE_QD;
        double   start_ms    = 0.0;

        std::vector<uint32_t> req_logical_blks;
        std::vector<uint32_t> req_phys_ids;
        std::vector<uint32_t> req_t3_miss_indices;     // indices into req_phys_ids sorted by LBA (phys_id)
        std::vector<uint32_t> req_shared_inflight_idx; // req indices already INFLIGHT_IO on sibling channel
        bool     depends_on_other_ch = false;
        uint32_t t1_hits   = 0;
        uint32_t t2_hits   = 0;
        uint32_t t3_misses = 0;
        uint32_t t2_stage_cursor = 0; // pinned DMA ring slots reserved at top of channel's ring half for T2->T1 H2D

        // Background async IOCP prefill pump state (Wave 0 runs concurrently with GPU on win_bg_iocp_handle_!)
        bool     bg_submitted    = false;
        size_t   bg_wave0_count  = 0;

        // Sliding-window IOCP tracking
        size_t next_submit_idx = 0;
        size_t inflight_count  = 0;
        size_t completed_count = 0;
        // Maps miss index -> global DMA ring slot index where read landed
        std::vector<int32_t> miss_ring_slot;
    };

    // Immutable job snapshot handed to io_pump_thread_ (never touches phys_meta_ or mu_ -> 0 lock inversion!)
    struct BgReadJob {
        bool     queued  = false;
        bool     running = false;
        bool     done    = true;
        bool     ok      = true;
        uint32_t qd      = QSA_TIERED_DEFAULT_PREFILL_QD;
        uint32_t ring_base_blk = 0;
        uint32_t read_ring_cap = 0;
        uint64_t n_read  = 0;
        std::vector<uint32_t> pids;
        std::vector<std::pair<uint32_t, uint32_t>> loaded; // {phys_id, local_rslot}
        std::string err;
    };

    static constexpr uint32_t BLK_STAGE_WAVES      = 6;
    static constexpr uint32_t BLK_STAGE_PER_WAVE   = 32;
    static constexpr uint32_t BLK_STAGE_SLOTS      = BLK_STAGE_WAVES * BLK_STAGE_PER_WAVE;        // 192 blocks = 1,536 KiB (1.50 MiB)
    static constexpr uint32_t BULK_IDX_WAVES       = 2;
    static constexpr uint32_t BULK_IDX_WAVE_BLOCKS = 256;                                         // 256 blocks = 1,024 tok/wave = 64 KiB
    static constexpr uint32_t DECODE_TOK_WAVES     = 8;
    static constexpr uint32_t DECODE_TOK_PER_WAVE  = 8;
    static constexpr uint32_t DECODE_TOK_SLOTS     = DECODE_TOK_WAVES * DECODE_TOK_PER_WAVE;      // 64 slots = 128 KiB (K+V)
    static constexpr uint32_t IDX_RING_WAVES       = 4;
    static constexpr uint32_t IDX_RING_PER_WAVE    = 8;
    static constexpr uint32_t IDX_RING_SLOTS       = IDX_RING_WAVES * IDX_RING_PER_WAVE;          // 32 slots = 8 KiB

    // Pre-allocated 1,804 KiB (1.762 MiB <= 2 MiB) persistent pinned host staging ring (allocated ONCE in init() before /health!).
    // Holds 192 blocks (1.50 MiB, 6 waves x 32 blocks) so an entire sB=512 prefill sub-chunk (128 blocks = 1.00 MiB)
    // streams to Tier-1 VRAM in 4 coalesced 256 KiB async H2D calls with ZERO sync_event stalls and 0 post-init WDDM growth!
    struct alignas(4096) PinnedKvStage {
        QsaKvBlockFP16 block_stage[BLK_STAGE_SLOTS];                                              // 1,572,864 B (1,536 KiB, 4K-aligned)
        uint16_t       bulk_idx_stage[BULK_IDX_WAVES][BULK_IDX_WAVE_BLOCKS * QSA_TIERED_INDEXER_DIM]; // 131,072 B (128 KiB)
        uint16_t       k_tok_ring[DECODE_TOK_SLOTS][QSA_TIERED_KV_ELEMS_TOK];                     //    65,536 B ( 64 KiB)
        uint16_t       v_tok_ring[DECODE_TOK_SLOTS][QSA_TIERED_KV_ELEMS_TOK];                     //    65,536 B ( 64 KiB)
        uint16_t       idx_key_ring[IDX_RING_SLOTS][QSA_TIERED_INDEXER_DIM];                      //     8,192 B (  8 KiB)
        int32_t        gather_slots_stage[QSA_TIERED_PREFETCH_SLOTS][512];                        //     4,096 B (  4 KiB -> exact 1,847,296 B!)
    };
    static_assert(sizeof(PinnedKvStage) == 1847296, "PinnedKvStage must be exact 1,804 KiB (<= 2 MiB)");

    // Internal helpers
    QsaKvBlockFP16*       t2_block_ptr(int32_t t2_slot) noexcept;
    const QsaKvBlockFP16* t2_block_ptr(int32_t t2_slot) const noexcept;

    uint32_t alloc_phys_block();
    void     release_phys_block(uint32_t phys_id);
    bool     cow_block_if_shared(LayerSlotState& ls, uint32_t logical_blk, std::string& err);
    void     pin_fetch_phys(uint32_t pid);
    void     unpin_fetch_phys(uint32_t pid);
    void     unpin_layer_channel_unlocked(LayerSlotState& ls, uint32_t ch);
    bool     check_layer_all_t1_unlocked(const LayerSlotState& ls) const noexcept;
    bool     sync_idx_raw_dev_to_host_unlocked(LayerSlotState& ls, std::string& err);
    bool     sync_idx_raw_host_to_dev_unlocked(LayerSlotState& ls, std::string& err);

    bool     ensure_phys_in_t2(uint32_t phys_id, bool load_from_t3_or_t1, std::string& err);
    bool     ensure_phys_in_t1(uint32_t phys_id, const QsaKvBlockFP16* host_src, std::string& err,
                               bool overlap_copy_stream = false, bool src_is_pinned = false, uint32_t ch = 0);
    int32_t  alloc_t1_slot(std::string& err);
    int32_t  alloc_t2_slot(std::string& err, int32_t max_allowed_slot = -1);

    void     wait_prior_copy_dma_complete(uint32_t ch);
    void     wait_all_copy_dma_complete();
    void     order_compute_after_all_copy_events();
    bool     stage_block_h2d_async(CUdeviceptr_t dst, const QsaKvBlockFP16* src, CUstream_t stream);
    bool     upload_single_indexer_key_async(CUdeviceptr_t dst, const uint16_t* pooled_f16_128);
    bool     copy_block_h2d(int32_t t1_slot, const QsaKvBlockFP16* src,
                            bool overlap_copy_stream, bool src_is_pinned, uint32_t ch = 0);
    bool     copy_block_d2h(QsaKvBlockFP16* dst, int32_t t1_slot);
    bool     copy_token_h2d_compute(int32_t t1_slot, uint32_t sub, const uint16_t* k512, const uint16_t* v512);
    void     update_pinned_telemetry() noexcept;

    bool     nvme_write_batch_iocp(const std::vector<std::pair<uint32_t, const QsaKvBlockFP16*>>& jobs,
                                   uint32_t qd, std::string& err);
    bool     nvme_read_single_sync(uint32_t phys_id, QsaKvBlockFP16* dst, std::string& err);
    bool     submit_fetch_iocp_reads(uint32_t ch, std::string& err, bool use_bg_pump);
    bool     drain_fetch_iocp_reads(uint32_t ch, std::string& err);
    void     wait_bg_job(uint32_t ch);
    void     io_pump_loop();
    void     run_bg_read_job(BgReadJob& job);

    bool     open_nvme_store(const std::string& path, std::string& err);
    void     close_nvme_store();
    bool     alloc_dma_ring(size_t nbytes, std::string& err);
    void     free_dma_ring();
    bool     alloc_t2_slab(Tier2Slab& out_slab, std::string& err);
    void     free_t2_slab(Tier2Slab& slab);

    mutable std::mutex mu_;
    bool           initialized_ = false;
    Qwen4Config    cfg_{};
    TieredKvConfig tk_cfg_{};
    CudaRuntime*   cuda_ = nullptr;

    uint32_t max_ctx_          = 0;
    uint32_t max_blocks_layer_ = 0;
    uint32_t max_slots_        = 1;
    uint32_t slab_blocks_      = QSA_TIER2_SLAB_BLOCKS;
    size_t   slab_bytes_       = QSA_TIER2_SLAB_BYTES;
    uint32_t eff_sink_blocks_  = 16;
    uint32_t eff_recent_blocks_ = 16;
    uint32_t step_clock_       = 1;

    std::vector<uint32_t> qsa_model_layers_;
    std::vector<int32_t>  model_to_qsa_idx_;
    std::vector<SeqSlot>  slots_;

    // Shared physical block table across all layers & slots
    std::vector<QsaBlockMeta>            phys_meta_;
    std::vector<uint32_t>                free_phys_ids_;
    std::unordered_map<uint32_t, uint32_t> fetch_pin_refcount_; // refcounts active FLAG_PINNED_FETCH across channels/slots
    uint64_t                             t1_eviction_epoch_  = 0;
    uint64_t                             t1_promotion_epoch_ = 0;

    // Tier-1 VRAM hot block pool (or host-backed simulation pool for offline unit tests)
    uint32_t              t1_capacity_blocks_     = 0;
    CUdeviceptr_t         d_t1_pool_              = 0;
    CUdeviceptr_t         d_gather_slots_[QSA_TIERED_PREFETCH_SLOTS]{}; // device int32_t[512] per channel for GPU GQA
    CUevent_t             ev_copy_done_[QSA_TIERED_PREFETCH_SLOTS]{};   // per-channel copy_stream -> compute_stream sync event
    CUevent_t             ev_comp_to_copy_        = nullptr; // compute_stream -> copy_stream guard event
    bool                  ev_copy_pending_[QSA_TIERED_PREFETCH_SLOTS]{};
    bool                  ev_copy_waited_on_compute_[QSA_TIERED_PREFETCH_SLOTS]{};
    bool                  copy_work_unrecorded_[QSA_TIERED_PREFETCH_SLOTS]{};
    PinnedKvStage*        pinned_stage_           = nullptr; // 1,804 KiB pre-allocated persistent CUDA-pinned staging ring

    // Event-guarded wave state for zero-sync pinned staging rings (all created in init(), destroyed in shutdown())
    CUevent_t             blk_wave_ev_[BLK_STAGE_WAVES]{};
    CUstream_t            blk_wave_stream_[BLK_STAGE_WAVES]{};
    bool                  blk_wave_pending_[BLK_STAGE_WAVES]{};
    uint32_t              blk_cur_wave_           = 0;
    uint32_t              blk_cur_pos_            = 0;

    CUevent_t             bulk_idx_ev_[BULK_IDX_WAVES]{};
    bool                  bulk_idx_pending_[BULK_IDX_WAVES]{};
    uint32_t              bulk_idx_cur_wave_      = 0;

    CUevent_t             tok_wave_ev_[DECODE_TOK_WAVES]{};
    bool                  tok_wave_pending_[DECODE_TOK_WAVES]{};
    uint32_t              tok_cur_wave_           = 0;
    uint32_t              tok_cur_pos_            = 0;

    CUevent_t             idx_wave_ev_[IDX_RING_WAVES]{};
    bool                  idx_wave_pending_[IDX_RING_WAVES]{};
    uint32_t              idx_cur_wave_           = 0;
    uint32_t              idx_cur_pos_            = 0;

    std::vector<QsaKvBlockFP16> sim_vram_pool_;
    bool                  sim_vram_active_    = false;
    std::vector<uint32_t> t1_slot_to_phys_;
    std::vector<int32_t>  t1_free_slots_;
    uint32_t              t1_clock_hand_      = 0;

    // Tier-2 RAM warm block pool (VirtualAlloc / munmap slabs for instant OS memory return!)
    uint32_t               t2_capacity_blocks_ = 0;
    std::vector<Tier2Slab> t2_slabs_;
    std::vector<uint32_t>  t2_slot_to_phys_;
    std::vector<int32_t>   t2_free_slots_;
    uint32_t               t2_clock_hand_      = 0;

    // Tier-3 NVMe Direct-IO + Win32 IOCP + Bounded Pinned Host DMA Ring + Background Prefill Pump
    bool                 nvme_enabled_            = false;
    [[maybe_unused]] void* win_file_handle_       = nullptr;
    [[maybe_unused]] void* win_iocp_handle_       = nullptr;
    [[maybe_unused]] void* win_bg_file_handle_    = nullptr; // dedicated read-only Direct-IO handle for background IOCP pump
    [[maybe_unused]] void* win_bg_iocp_handle_    = nullptr; // dedicated IOCP exclusively owned by io_pump_thread_
    [[maybe_unused]] int posix_fd_                = -1;

    uint8_t*             dma_ring_base_           = nullptr;
    size_t               dma_ring_bytes_          = 0;
    uint32_t             dma_ring_blocks_         = 0;
    uint32_t             ch_ring_blocks_          = 0;       // per-channel disjoint slice = dma_ring_blocks_ / 2
    bool                 dma_ring_is_cuda_pinned_ = false;
    uint8_t*             write_bounce_buf_        = nullptr; // 64 * 8 KiB (512 KiB) 4K-aligned host buf for NVMe writes/sync reads (0 CUDA pinned!)
    bool                 draining_fetch_          = false;   // guards against recursive drain on T2 eviction during promote
    [[maybe_unused]] void* win_io_slots_          = nullptr; // pre-allocated foreground QSA_TIERED_MAX_IOCP_QD WinKvIoOp array
    [[maybe_unused]] void* win_bg_io_slots_       = nullptr; // pre-allocated background QSA_TIERED_MAX_IOCP_QD WinKvIoOp array

    std::mutex              bg_mu_;
    std::condition_variable bg_cv_;
    std::condition_variable bg_done_cv_;
    bool                    bg_stop_              = false;
    BgReadJob               bg_job_[QSA_TIERED_PREFETCH_SLOTS]{};
    std::thread             io_pump_thread_;

    PendingFetchState pending_fetch_[QSA_TIERED_PREFETCH_SLOTS]{};
    TieredKvStats     stats_{};
};

// ============================================================================
// 5. Bounded 32 MiB Direct-IO `tok_embd.weight` Cache (Saves 938 MiB RAM @ 1M!)
// ============================================================================

struct TokEmbdCacheStats {
    uint64_t lookups       = 0;
    uint64_t cache_hits    = 0;
    uint64_t cache_misses  = 0;
    uint64_t nvme_reads    = 0;
    uint64_t nvme_bytes    = 0;
    uint64_t ram_bytes     = 0;
};

// Bounded 4-way Clock Direct-IO row cache for token_embd.weight ([2048, 248320] BF16, 4,096 B/row).
// Replaces 970 MiB full-RAM residency with a bounded 32 MiB cache (8,192 rows, >99.5% hit rate) at 512K-1M!
class DirectIoTokEmbdCache {
public:
    DirectIoTokEmbdCache() = default;
    ~DirectIoTokEmbdCache();

    DirectIoTokEmbdCache(const DirectIoTokEmbdCache&) = delete;
    DirectIoTokEmbdCache& operator=(const DirectIoTokEmbdCache&) = delete;

    // Open main GGUF file with Win32 FILE_FLAG_NO_BUFFERING|OVERLAPPED (+ IOCP) / POSIX pread.
    bool open(const std::string& main_gguf_path, const TensorDesc& tok_embd_desc,
              uint32_t cache_budget_mib, std::string& err);

    // Offline unit test mode: attach in-memory BF16 table [n_vocab * n_embd].
    void open_in_memory(const uint16_t* bf16_table, uint32_t n_vocab, uint32_t n_embd,
                        uint32_t cache_budget_mib = 32);

    void close();
    bool is_open() const noexcept { return is_open_; }

    // 0-ULP exact BF16 -> FP32 embedding lookup (1 row = 2048 floats = 4,096 B BF16).
    bool lookup_f32(int32_t token_id, float* out_f32, std::string& err);

    // Batched lookup (supports M=2..4 MTP verify / 2-way concurrency / prefill with IOCP QD=16..64).
    bool lookup_batch_f32(const int32_t* token_ids, size_t n_tokens, float* out_f32, std::string& err);

    // Raw exact BF16 lookup (for direct GPU upload).
    bool lookup_bf16(int32_t token_id, uint16_t* out_bf16, std::string& err);

    TokEmbdCacheStats stats() const noexcept { return stats_; }
    void reset_stats() noexcept {
        const uint64_t rb = stats_.ram_bytes;
        stats_ = TokEmbdCacheStats{};
        stats_.ram_bytes = rb;
    }

private:
    static constexpr size_t SECTOR_BYTES = 4096;
    static constexpr size_t SET_WAYS     = 4;
    static constexpr size_t MAX_IOCP_QD  = 32;

    const uint16_t* cache_lookup(uint32_t token_id) noexcept;
    void            cache_insert(uint32_t token_id, const uint16_t* bf16_row) noexcept;
    bool            direct_read_rows(const std::vector<uint32_t>& miss_toks, std::string& err);

    bool     is_open_     = false;
    bool     in_memory_   = false;
    uint32_t n_vocab_     = 0;
    uint32_t n_embd_      = 2048;
    size_t   row_bytes_   = 4096;
    uint64_t data_offset_ = 0;
    uint64_t file_size_   = 0;

    const uint16_t* mem_table_ = nullptr;

    // 4-way set-associative SoA exact BF16 cache (strictly <= cache_budget_mib)
    size_t                n_sets_ = 0;
    std::vector<uint64_t> tags_; // bit63 = ref_bit; low 63 bits = token_id; UINT64_MAX = empty
    std::vector<uint16_t> rows_; // [n_sets_ * 4 * n_embd_]

    [[maybe_unused]] void* win_file_handle_ = nullptr;
    [[maybe_unused]] void* win_iocp_handle_ = nullptr;
    [[maybe_unused]] int   posix_fd_        = -1;
    uint8_t*               bounce_buf_      = nullptr; // MAX_IOCP_QD * 8192 B (handles 4K sector straddle)
    [[maybe_unused]] void* win_io_slots_    = nullptr;

    TokEmbdCacheStats     stats_{};
};

} // namespace qwen4
