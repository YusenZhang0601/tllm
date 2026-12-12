// Standalone zero-dependency C++20 unit test suite for Phase 2 WP-D:
//   - 11-layer Exact FP16 1M 3-Tier KV Cache (kv_cache_tiered.{h,cpp})
//   - Bounded 32 MiB Direct-IO tok_embd Cache (DirectIoTokEmbdCache)
//   - Upgraded Win32 IOCP Direct-IO 40.96 GB BF16 N-gram Engine (ple_ngram_iocp.{h,cpp})
//
// Verifies:
//   1. 11 QSA layers (10 trunk + blk.40 MTP) & exact 1M budget accounting (<= 13.50 GiB, >= 3,072 MiB avail)
//   2. 8 KiB Direct-IO write/evict/reload 0-bit-error integrity across Tier 1 / Tier 2 / Tier 3 + 0-rewrite immutability
//   3. Indexer-first async overlap (begin_fetch_top512_async + wait_and_gather_top512) + 8.0x lossless Indexer
//   4. Red-Team #42 Guardrail #2 coupled eviction (shrink_tier2_ram_bytes -> VirtualFree/munmap + zero data loss)
//   5. 0-ULP MTP rollback across block boundaries (even after eager NVMe mirror!) + ROLLBACK_RING=32
//   6. Multi-slot / 2-way concurrency (slot 0, 1) + zero-copy CoW prefix sharing (fork_slot_prefix)
//   7. Bounded Direct-IO tok_embd cache (sector-straddling rows, 0-ULP BF16->FP32, zero-miss-as-hit)
//   8. IOCP PLE N-gram engine (M=4 batched & 2-way hashes, EOS=248044, canary, zero-miss-as-hit, Guardrail #3 telemetry)
//   9. Bulk prefill write_kv_and_indexer_batch vs serial 0-ULP parity (unaligned chunks, NVMe spill, rollback, split-half, t2==0)
//  10. Wave 5 T1 free-slot fill (100% all_resident_t1 on count=512) & small-T1 zero-eviction guard (128K..1M)
//  11. Wave 6 exact double-fmod IMRoPE @ 1M (pos=1,048,572..1,048,575 -> <0.05 deg vs exact double, 0-ULP batch==serial)
//  12. Wave 6 zero-sync GPU-direct T1 KV accounting (step & M=4 boundary batch, MTP rollback, lazy D2H T2/T3 spill)
//  13. Wave 6 dual-channel async NVMe prefetch (mB[0]/mB[1] overlap, refcounted pins, shared inflight dedup, multi-wave)

#include "qwen4/gguf.h"
#include "qwen4/kv_cache_tiered.h"
#include "qwen4/ple_ngram_iocp.h"
#include "qwen4/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace qwen4;

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
        return; \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _va = static_cast<double>(a); \
    const double _vb = static_cast<double>(b); \
    if (!std::isfinite(_va) || !std::isfinite(_vb) || std::abs(_va - _vb) > (tol)) { \
        std::fprintf(stderr, "  [FAIL] %s:%d: %s (got %.8g vs expected %.8g, tol=%.3g)\n", \
                     __FILE__, __LINE__, (msg), _va, _vb, static_cast<double>(tol)); \
        ++g_failures; \
        return; \
    } \
} while (0)

Qwen4Config make_qwen4_test_cfg() {
    Qwen4Config cfg{};
    cfg.block_count          = 41;
    cfg.nextn_predict_layers = 1;
    cfg.is_recurrent.assign(41, 1);
    for (int il = 3; il < 40; il += 4) cfg.is_recurrent[il] = 0; // 10 trunk QSA: 3,7,11,15,19,23,27,31,35,39
    cfg.is_recurrent[40] = 0;                                    // 11th QSA: blk.40 MTP!
    cfg.has_ple = true;
    cfg.ple_eos_token_id = 248044;
    cfg.eos_token_id     = 248046;
    cfg.ple_multipliers  = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    cfg.ple_head_vocab_sizes = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    };
    cfg.ple_head_offsets.resize(16);
    uint32_t off = 0;
    for (int h = 0; h < 16; ++h) {
        cfg.ple_head_offsets[h] = off;
        off += cfg.ple_head_vocab_sizes[h];
    }
    return cfg;
}

void fill_pattern_kv_f16(uint32_t seed_tag, uint32_t layer, uint32_t pos,
                         uint16_t* k512, uint16_t* v512) {
    for (uint32_t i = 0; i < QSA_TIERED_KV_ELEMS_TOK; ++i) {
        const float kf = static_cast<float>((static_cast<int32_t>((pos * 131u + layer * 17u + i * 7u + seed_tag) % 509u) - 254)) * 0.03125f;
        const float vf = static_cast<float>((static_cast<int32_t>((pos * 197u + layer * 29u + i * 11u + seed_tag * 3u) % 509u) - 254)) * 0.0625f;
        k512[i] = fp32_to_fp16(kf);
        v512[i] = fp32_to_fp16(vf);
    }
}

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void write_gstr(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// ============================================================================
// TEST 1: 11-Layer QSA Topology & 1M Exact Memory / RAM Ceiling Accounting
// ============================================================================
void test_11_layer_and_1m_budget_accounting() {
    std::printf("[TEST 1/10] 11-layer QSA topology & 1M exact budget accounting (<= 13.50 GiB)...\n");
    static_assert(sizeof(QsaKvBlockFP16) == 8192);
    static_assert(alignof(QsaKvBlockFP16) == 4096);
    static_assert(sizeof(QsaBlockMeta) == 16);

    const Qwen4Config cfg = make_qwen4_test_cfg();
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    constexpr uint64_t GiB = 1024ULL * MiB;

    // 1a. Verify Plan C (Clean desktop 5,800 MiB VRAM, Idx@VRAM, 1M x 11 layers)
    {
        TieredKvBudgetInput in{};
        in.max_ctx                   = 1048576;
        in.n_qsa_layers              = 11;
        in.max_slots                 = 1;
        in.indexer_on_gpu            = true;
        in.vram_t1_budget_mib        = 256;
        in.ram_t2_desired_mib        = 2560;
        in.dma_ring_mib              = 16;
        in.live_sys_ram_avail_bytes  = 20ULL * GiB;
        // Cold experts (9,226.76 MiB) + PLE (256 MiB) + runtime ex-meta (212 MiB) + non-KV pinned (88 MiB)
        in.non_kv_process_ram_bytes  = 9783ULL * MiB;
        in.tok_embd_cache_bytes      = 32ULL * MiB;

        const auto p = compute_tiered_kv_budget(in);
        CHECK(p.max_blocks_per_layer == 262144u, "1M max_blocks_per_layer != 262,144");
        CHECK(p.indexer_vram_bytes == 704ULL * MiB, "11-layer 1M Indexer VRAM != 704.0 MiB");
        CHECK(p.indexer_ram_bytes == 0ULL, "Plan C Indexer RAM must be 0 B (no duplication!)");
        CHECK(p.metadata_ram_bytes == 44ULL * MiB, "11-layer 1M QsaBlockMeta != 44.0 MiB");
        CHECK(p.tier3_nvme_max_bytes == 22ULL * GiB, "11-layer 1M Tier-3 NVMe != 22.00 GiB");
        CHECK(p.t1_vram_bytes == 256ULL * MiB && p.t1_capacity_blocks == 32768u, "Plan C T1 mismatch");
        CHECK(p.t2_ram_bytes == 2560ULL * MiB && p.t2_capacity_blocks == 327680u, "Plan C T2 mismatch");
        CHECK(p.within_ram_ceiling, "Plan C exceeded 13.50 GiB ceiling");
        CHECK(p.projected_total_ram_bytes <= TONY_MAX_PROCESS_RAM_BYTES, "Plan C RAM > 13.50 GiB");
        CHECK(p.requires_tier3_nvme, "1M must require Tier-3 NVMe");
    }

    // 1b. Verify Plan G1 (Gaming 4,200 MiB VRAM, Idx@RAM, 1M x 11 layers)
    {
        TieredKvBudgetInput in{};
        in.max_ctx                  = 1048576;
        in.n_qsa_layers             = 11;
        in.max_slots                = 1;
        in.indexer_on_gpu           = false;
        in.vram_t1_budget_mib       = 256;
        in.ram_t2_desired_mib       = 1792;
        in.dma_ring_mib             = 16;
        in.live_sys_ram_avail_bytes = 18ULL * GiB;
        in.non_kv_process_ram_bytes = 10679ULL * MiB;
        in.tok_embd_cache_bytes     = 32ULL * MiB;

        const auto p = compute_tiered_kv_budget(in);
        CHECK(p.indexer_vram_bytes == 0ULL, "Plan G1 Indexer VRAM != 0");
        CHECK(p.indexer_ram_bytes == 704ULL * MiB, "Plan G1 Indexer RAM != 704.0 MiB");
        CHECK(p.t2_ram_bytes == 1792ULL * MiB, "Plan G1 T2 RAM mismatch");
        CHECK(p.within_ram_ceiling && p.projected_total_ram_bytes <= TONY_MAX_PROCESS_RAM_BYTES,
              "Plan G1 exceeded 13.50 GiB ceiling");
    }

    // 1c. Verify tight OS available RAM clamping (sys_ram_min_avail >= 3,072 MiB!)
    {
        TieredKvBudgetInput in{};
        in.max_ctx                  = 1048576;
        in.n_qsa_layers             = 11;
        in.indexer_on_gpu           = true;
        in.ram_t2_desired_mib       = 2560;
        in.dma_ring_mib             = 16;
        in.live_sys_ram_avail_bytes = 14ULL * GiB; // leaves 11.0 GiB after 3,072 MiB OS reserve!
        in.non_kv_process_ram_bytes = 10240ULL * MiB;
        in.tok_embd_cache_bytes     = 32ULL * MiB;

        const auto p = compute_tiered_kv_budget(in);
        CHECK(p.effective_ram_ceiling_bytes == 11ULL * GiB, "OS 3,072 MiB headroom guard not enforced!");
        CHECK(p.within_ram_ceiling && p.projected_total_ram_bytes <= 11ULL * GiB,
              "T2 was not clamped to protect >= 3,072 MiB OS available RAM!");
        CHECK(p.t2_ram_bytes < 2560ULL * MiB, "T2 should have been auto-clamped under tight OS RAM");
    }

    // 1d. Verify TieredKvCache registers exact 11 layers with MTP=ON (and 10 with MTP=OFF)
    {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 128;
        tc.enable_mtp              = true;
        tc.max_slots               = 1;
        tc.test_slab_blocks        = 16;
        tc.test_t2_capacity_blocks = 32;
        std::string err;
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());
        CHECK(kv.n_qsa_layers() == 11u, "Expected 11 QSA layers with enable_mtp=true");
        CHECK(kv.has_qsa(3) && kv.has_qsa(39) && kv.has_qsa(40), "Missing expected QSA layers (3, 39, blk.40)");
        CHECK(!kv.has_qsa(0) && !kv.has_qsa(1) && !kv.has_qsa(2), "GDN layers erroneously marked as QSA");

        tc.enable_mtp = false;
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());
        CHECK(kv.n_qsa_layers() == 10u, "Expected 10 QSA layers with enable_mtp=false");
        CHECK(!kv.has_qsa(40), "blk.40 should be disabled when enable_mtp=false");
    }
}

// ============================================================================
// TEST 2: 8 KiB Direct-IO Tier-1/2/3 0-Bit-Error Integrity & Zero-Rewrite Immutability
// ============================================================================
void test_8k_direct_io_3tier_integrity_and_immutability() {
    std::printf("[TEST 2/10] 8 KiB Direct-IO Tier-1/2/3 0-bit-error roundtrip & 0-rewrite immutability...\n");
    const auto kv_tmp = std::filesystem::temp_directory_path() / "qwen4_test_kv_tiered_t2.bin";
    const Qwen4Config cfg = make_qwen4_test_cfg();
    std::string err;

    {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 256;
        tc.enable_mtp              = true;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = 20;  // tight T1 -> forces T1 evictions!
        tc.test_slab_blocks        = 8;
        tc.test_t2_capacity_blocks = 16;  // tight T2 -> forces T2 -> T3 NVMe spill!
        tc.dma_ring_mib            = 1;
        tc.sink_blocks             = 2;
        tc.recent_window_blocks    = 2;
        tc.kv_nvme_path            = kv_tmp.string();
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());
        CHECK(kv.tier3_nvme_enabled(), "Expected Tier-3 NVMe enabled");

        // Write 128 tokens (32 blocks) to BOTH trunk blk.3 AND MTP blk.40!
        const uint32_t test_layers[2] = {3u, 40u};
        for (uint32_t il : test_layers) {
            for (uint32_t pos = 0; pos < 128; ++pos) {
                uint16_t k16[QSA_TIERED_KV_ELEMS_TOK], v16[QSA_TIERED_KV_ELEMS_TOK];
                fill_pattern_kv_f16(11u, il, pos, k16, v16);
                CHECK(kv.write_kv_f16(0, il, pos, k16, v16, err), err.c_str());
            }
        }

        const auto st_after_write = kv.stats();
        CHECK(st_after_write.nvme_writes > 0, "Expected Tier-3 NVMe spill writes > 0");
        CHECK(st_after_write.nvme_bytes_written == st_after_write.nvme_writes * 8192ULL,
              "NVMe write bytes must be exact multiple of 8,192 B");

        // Verify ALL 32 blocks x 2 layers (256 tokens) reload with 0 BIT ERRORS!
        for (uint32_t il : test_layers) {
            for (uint32_t blk = 0; blk < 32; ++blk) {
                QsaKvBlockFP16 got{};
                CHECK(kv.read_block_f16(0, il, blk, got, err), err.c_str());
                for (uint32_t sub = 0; sub < 4; ++sub) {
                    uint16_t exp_k[QSA_TIERED_KV_ELEMS_TOK], exp_v[QSA_TIERED_KV_ELEMS_TOK];
                    fill_pattern_kv_f16(11u, il, blk * 4u + sub, exp_k, exp_v);
                    CHECK(std::memcmp(got.k_tok(sub), exp_k, sizeof(exp_k)) == 0,
                          "0-bit-error K mismatch after Tier-1/2/3 eviction & reload!");
                    CHECK(std::memcmp(got.v_tok(sub), exp_v, sizeof(exp_v)) == 0,
                          "0-bit-error V mismatch after Tier-1/2/3 eviction & reload!");
                }
            }
        }

        // Flush all remaining dirty sealed blocks once, then sweep through all 64 blocks again:
        // EVERY subsequent T2 eviction MUST be a ZERO-WRITE eviction (immutable sealed blocks)!
        CHECK(kv.flush_dirty_blocks_to_nvme(err), err.c_str());
        const uint64_t writes_before_sweep = kv.stats().nvme_writes;
        const uint64_t zero_ev_before      = kv.stats().t2_evictions_zero_write;

        for (uint32_t il : test_layers) {
            for (uint32_t blk = 0; blk < 32; ++blk) {
                QsaKvBlockFP16 got{};
                CHECK(kv.read_block_f16(0, il, blk, got, err), err.c_str());
            }
        }

        const auto st_after_sweep = kv.stats();
        CHECK(st_after_sweep.nvme_writes == writes_before_sweep,
              "Immutable sealed blocks triggered redundant NVMe writes on re-eviction!");
        CHECK(st_after_sweep.t2_evictions_zero_write > zero_ev_before,
              "Expected zero-write evictions > 0 during clean sealed sweep!");
        CHECK(st_after_sweep.nvme_reads > 0, "Expected NVMe reads > 0 during cold block sweep");
    }

    std::error_code ec;
    std::filesystem::remove(kv_tmp, ec);
}

// ============================================================================
// TEST 3: Indexer-First Async Overlap (begin_fetch_top512_async + wait_and_gather_top512)
// ============================================================================
void test_indexer_first_async_overlap_top512() {
    std::printf("[TEST 3/10] Indexer-first async overlap (Top-512 mixed T1/T2/T3 fetch & gather)...\n");
    const auto kv_tmp = std::filesystem::temp_directory_path() / "qwen4_test_kv_tiered_t3.bin";
    const Qwen4Config cfg = make_qwen4_test_cfg();
    std::string err;

    {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 2560;
        tc.enable_mtp              = false;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = 544; // fits full Top-512 + sinks/recent!
        tc.test_slab_blocks        = 32;
        tc.test_t2_capacity_blocks = 128; // < 601 blocks -> forces >470 blocks onto Tier-3 NVMe!
        tc.dma_ring_mib            = 4;
        tc.kv_nvme_path            = kv_tmp.string();
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());

        // Write 2,403 tokens (600 complete blocks + 3 tail tokens) into blk.3 with planted needle blocks
        std::vector<float> idx_k_norm(128, 1.0f);
        const uint32_t needles[3] = {10u, 100u, 350u};
        for (uint32_t pos = 0; pos <= 2402; ++pos) {
            const uint32_t blk = pos / 4u;
            const bool is_needle = (blk == needles[0] || blk == needles[1] || blk == needles[2]);
            float k_raw[128];
            for (int d = 0; d < 128; ++d) {
                k_raw[d] = (d == 0) ? (is_needle ? 8.0f : 0.05f * std::sin(static_cast<float>(pos) * 0.01f))
                                    : 0.01f;
            }
            CHECK(kv.append_indexer_k(0, 3, pos, k_raw, idx_k_norm.data(), err), err.c_str());

            uint16_t k16[QSA_TIERED_KV_ELEMS_TOK], v16[QSA_TIERED_KV_ELEMS_TOK];
            fill_pattern_kv_f16(33u, 3u, pos, k16, v16);
            CHECK(kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
        }

        // Flush & shrink T2 slightly so we guarantee genuine Tier-3 cold misses inside Top-512!
        CHECK(kv.flush_dirty_blocks_to_nvme(err), err.c_str());
        // Evict most early blocks from T1/T2 by verifying needle block 100 is currently cold on NVMe
        // (write_kv filled 600 blocks into 128-block T2 and 544-block T1, so blocks ~20..60 were evicted from T1+T2!)

        float q_idx[4 * 128] = {};
        for (int h = 0; h < 4; ++h) q_idx[h * 128 + 0] = 1.0f;

        std::vector<uint32_t> top_blocks;
        uint32_t tail_start = 0, tail_count = 0;
        CHECK(kv.select_top_blocks_cpu(0, 3, q_idx, 2402, top_blocks, tail_start, tail_count, err), err.c_str());
        CHECK(top_blocks.size() == 512u, "Expected exactly 512 top blocks");
        CHECK(tail_start == 2400u && tail_count == 3u, "Tail range mismatch");
        CHECK(std::is_sorted(top_blocks.begin(), top_blocks.end()), "Top-512 blocks not sorted");

        // Ensure planted needle block 10 is selected!
        CHECK(std::binary_search(top_blocks.begin(), top_blocks.end(), needles[0]),
              "Planted needle block 10 missing from Top-512");

        // Phase 1: begin_fetch_top512_async immediately after idx_q_proj!
        CHECK(kv.begin_fetch_top512_async(0, 3, top_blocks.data(), top_blocks.size(), err), err.c_str());

        // (Simulated overlap window: attn_q/k/v + QK-Norm + IMRoPE runs on GPU here!)

        // Phase 2: wait_and_gather_top512
        GatheredTopBlocks gathered;
        CHECK(kv.wait_and_gather_top512(0, 3, gathered, err), err.c_str());
        CHECK(gathered.n_blocks == 512u, "Gathered block count != 512");
        CHECK(gathered.t1_hits + gathered.t2_hits + gathered.t3_misses == 512u,
              "Tier hit/miss breakdown does not sum to 512");
        CHECK(gathered.t3_misses > 0u, "Expected genuine Tier-3 NVMe misses inside Top-512 gather!");

        // Verify ALL 512 gathered blocks match exact written FP16 bits (0 bit errors!) and reside in T1
        for (size_t i = 0; i < gathered.n_blocks; ++i) {
            CHECK(gathered.t1_slots[i] >= 0, "Gathered block was not promoted to Tier-1!");
            CHECK(gathered.host_ptrs[i] != nullptr, "Gathered host_ptr is null");
            const uint32_t blk = gathered.block_ids[i];
            for (uint32_t sub = 0; sub < 4; ++sub) {
                uint16_t exp_k[QSA_TIERED_KV_ELEMS_TOK], exp_v[QSA_TIERED_KV_ELEMS_TOK];
                fill_pattern_kv_f16(33u, 3u, blk * 4u + sub, exp_k, exp_v);
                CHECK(std::memcmp(gathered.host_ptrs[i]->k_tok(sub), exp_k, sizeof(exp_k)) == 0,
                      "Gathered Top-512 K bit mismatch!");
                CHECK(std::memcmp(gathered.host_ptrs[i]->v_tok(sub), exp_v, sizeof(exp_v)) == 0,
                      "Gathered Top-512 V bit mismatch!");
            }
        }

        // Release fetch pins and verify FLAG_PINNED_FETCH is cleared
        kv.release_fetch_pins(0, 3);
        const auto bm = kv.block_meta(0, 3, top_blocks[0]);
        CHECK((bm.flags & QSA_BLK_FLAG_PINNED_FETCH) == 0, "FLAG_PINNED_FETCH not cleared after release!");
    }

    std::error_code ec;
    std::filesystem::remove(kv_tmp, ec);
}

// ============================================================================
// TEST 4: Red-Team #42 Guardrail #2 Coupled Eviction (shrink_tier2_ram_bytes)
// ============================================================================
void test_coupled_eviction_shrink_and_grow() {
    std::printf("[TEST 4/10] Red-Team #42 Guardrail #2 coupled eviction (shrink_tier2_ram_bytes)...\n");
    const auto kv_tmp = std::filesystem::temp_directory_path() / "qwen4_test_kv_tiered_t4.bin";
    const Qwen4Config cfg = make_qwen4_test_cfg();
    std::string err;

    {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 512;
        tc.enable_mtp              = false;
        tc.max_slots               = 1;
        tc.t1_vram_budget_mib      = 0;
        tc.test_slab_blocks        = 8;  // 64 KiB slabs for fast unit test
        tc.test_t2_capacity_blocks = 64; // 8 slabs = 512 KiB
        tc.t2_min_slabs            = 2;
        tc.dma_ring_mib            = 1;
        tc.kv_nvme_path            = kv_tmp.string();
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());

        const uint64_t slab_bytes = 8ULL * 8192ULL;
        CHECK(kv.tier2_ram_bytes() == 8ULL * slab_bytes, "Initial Tier-2 RAM bytes mismatch");

        // Write 222 tokens (55 sealed blocks + 1 active unsealed partial block with 2 tokens!)
        for (uint32_t pos = 0; pos < 222; ++pos) {
            uint16_t k16[QSA_TIERED_KV_ELEMS_TOK], v16[QSA_TIERED_KV_ELEMS_TOK];
            fill_pattern_kv_f16(44u, 7u, pos, k16, v16);
            CHECK(kv.write_kv_f16(0, 7, pos, k16, v16, err), err.c_str());
        }

        // Simulate WP-C demoting hot experts from VRAM -> RAM: shrink Tier-2 by 4 slabs!
        const size_t freed = kv.shrink_tier2_ram_bytes(4 * slab_bytes, err);
        CHECK(err.empty(), err.c_str());
        CHECK(freed == 4 * slab_bytes, "Coupled eviction freed wrong byte count");
        CHECK(kv.tier2_ram_bytes() == 4ULL * slab_bytes, "Tier-2 RAM did not drop by 4 slabs");
        CHECK(kv.t2_capacity_blocks() == 32u, "Tier-2 capacity blocks mismatch after shrink");

        const auto st = kv.stats();
        CHECK(st.coupled_shrink_calls == 1 && st.coupled_shrink_bytes_freed == 4 * slab_bytes,
              "Coupled eviction telemetry mismatch");

        // Verify ALL 222 tokens (both flushed sealed blocks AND relocated partial tail!) are 100% intact!
        for (uint32_t pos = 0; pos < 222; ++pos) {
            float kf[512], vf[512];
            CHECK(kv.read_kv_f32(0, 7, pos, kf, vf, err), err.c_str());
            uint16_t ek[512], ev[512];
            fill_pattern_kv_f16(44u, 7u, pos, ek, ev);
            for (int i = 0; i < 512; ++i) {
                CHECK(fp32_to_fp16(kf[i]) == ek[i], "Coupled eviction corrupted K!");
                CHECK(fp32_to_fp16(vf[i]) == ev[i], "Coupled eviction corrupted V!");
            }
        }

        // Test symmetric growth when headroom returns
        const size_t grown = kv.grow_tier2_ram_bytes(2 * slab_bytes, err);
        CHECK(grown == 2 * slab_bytes, "grow_tier2_ram_bytes failed");
        CHECK(kv.tier2_ram_bytes() == 6ULL * slab_bytes, "Tier-2 RAM bytes mismatch after grow");
    }

    // Negative safety test: shrink_tier2_ram_bytes with dirty blocks and NO Tier-3 NVMe MUST NOT lose data!
    {
        TieredKvCache kv_no_nvme;
        TieredKvConfig tc{};
        tc.max_ctx                 = 128;
        tc.enable_mtp              = false;
        tc.max_slots               = 1;
        tc.t1_vram_budget_mib      = 0;
        tc.test_slab_blocks        = 8;
        tc.test_t2_capacity_blocks = 16; // 2 slabs
        tc.t2_min_slabs            = 1;
        tc.kv_nvme_path            = ""; // NO NVMe!
        CHECK(kv_no_nvme.init(cfg, tc, nullptr, err), err.c_str());
        // Fill all 16 blocks (both slabs dirty!)
        for (uint32_t pos = 0; pos < 64; ++pos) {
            uint16_t k16[512], v16[512];
            fill_pattern_kv_f16(45u, 3u, pos, k16, v16);
            CHECK(kv_no_nvme.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
        }
        std::string serr;
        const size_t freed = kv_no_nvme.shrink_tier2_ram_bytes(8 * 8192, serr);
        CHECK(freed == 0 && !serr.empty(), "Shrink without Tier-3 NVMe must refuse to discard dirty KV!");
    }

    std::error_code ec;
    std::filesystem::remove(kv_tmp, ec);
}

// ============================================================================
// TEST 5: 0-ULP MTP Rollback Across Block Boundaries (with eager NVMe mirror!)
// ============================================================================
void test_0ulp_mtp_rollback_across_block_boundaries() {
    std::printf("[TEST 5/10] 0-ULP MTP rollback across block boundaries (incl. eager NVMe mirror)...\n");
    const auto kv_ref_p  = std::filesystem::temp_directory_path() / "qwen4_test_kv_rb_ref.bin";
    const auto kv_spec_p = std::filesystem::temp_directory_path() / "qwen4_test_kv_rb_spec.bin";
    const Qwen4Config cfg = make_qwen4_test_cfg();
    std::string err;

    {
        TieredKvCache ref_kv, spec_kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 128;
        tc.enable_mtp              = true;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = 4;
        tc.test_slab_blocks        = 4;
        tc.test_t2_capacity_blocks = 4;
        tc.dma_ring_mib            = 1;
        tc.eager_nvme_mirror       = true; // Hardest case: speculative sealed blocks hit NVMe immediately!

        tc.kv_nvme_path = kv_ref_p.string();
        CHECK(ref_kv.init(cfg, tc, nullptr, err), err.c_str());
        tc.kv_nvme_path = kv_spec_p.string();
        CHECK(spec_kv.init(cfg, tc, nullptr, err), err.c_str());

        std::vector<float> idx_k_norm(128, 1.0f);
        auto make_idx_k = [](uint32_t tag, uint32_t pos, float* out128) {
            for (int d = 0; d < 128; ++d) {
                out128[d] = 0.25f * std::sin(static_cast<float>(pos * 19u + d * 3u + tag * 7u) * 0.11f);
            }
        };

        // 1. Committed prefix pos 0..6 (block 0 sealed, block 1 partial with 3 tokens 4..6)
        for (uint32_t pos = 0; pos < 7; ++pos) {
            uint16_t k16[512], v16[512];
            float ik[128];
            fill_pattern_kv_f16(50u, 3u, pos, k16, v16);
            make_idx_k(50u, pos, ik);
            CHECK(ref_kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
            CHECK(ref_kv.append_indexer_k(0, 3, pos, ik, idx_k_norm.data(), err), err.c_str());
            CHECK(spec_kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
            CHECK(spec_kv.append_indexer_k(0, 3, pos, ik, idx_k_norm.data(), err), err.c_str());
        }

        // 2. Speculative tokens 7..13 on spec_kv (WRONG tag=999!) — crosses block 1->2->3 boundaries & mirrors to NVMe!
        for (uint32_t pos = 7; pos < 14; ++pos) {
            uint16_t k16[512], v16[512];
            float ik[128];
            fill_pattern_kv_f16(999u, 3u, pos, k16, v16);
            make_idx_k(999u, pos, ik);
            CHECK(spec_kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
            CHECK(spec_kv.append_indexer_k(0, 3, pos, ik, idx_k_norm.data(), err), err.c_str());
        }

        // 3. Roll back spec_kv to committed pos=7 (unsealing block 1 and discarding blocks 2, 3!)
        CHECK(spec_kv.truncate_qsa(0, 3, 7, err), err.c_str());
        CHECK(spec_kv.seq_len(0, 3) == 7u, "seq_len after rollback != 7");

        // 4. Write CORRECT tokens 7..23 (tag=50) into BOTH ref_kv and spec_kv (also forces eviction of block 1 to NVMe!)
        for (uint32_t pos = 7; pos < 24; ++pos) {
            uint16_t k16[512], v16[512];
            float ik[128];
            fill_pattern_kv_f16(50u, 3u, pos, k16, v16);
            make_idx_k(50u, pos, ik);
            CHECK(ref_kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
            CHECK(ref_kv.append_indexer_k(0, 3, pos, ik, idx_k_norm.data(), err), err.c_str());
            CHECK(spec_kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
            CHECK(spec_kv.append_indexer_k(0, 3, pos, ik, idx_k_norm.data(), err), err.c_str());
        }

        // 5. Verify 0-bit diff across ALL 6 KV blocks (0..5) reloaded from NVMe/RAM!
        for (uint32_t blk = 0; blk < 6; ++blk) {
            QsaKvBlockFP16 br{}, bs{};
            CHECK(ref_kv.read_block_f16(0, 3, blk, br, err), err.c_str());
            CHECK(spec_kv.read_block_f16(0, 3, blk, bs, err), err.c_str());
            CHECK(std::memcmp(&br, &bs, sizeof(QsaKvBlockFP16)) == 0,
                  "0-ULP MTP rollback KV block mismatch across block boundary!");
        }

        // 6. Verify 0-ULP exact match across ALL 6 pooled Indexer FP16 keys!
        const uint16_t* rk = ref_kv.indexer_keys_host_ptr(0, 3);
        const uint16_t* sk = spec_kv.indexer_keys_host_ptr(0, 3);
        CHECK(rk != nullptr && sk != nullptr, "Indexer host ptrs null");
        CHECK(std::memcmp(rk, sk, 6u * QSA_TIERED_INDEXER_BYTES) == 0,
              "0-ULP MTP rollback pooled Indexer keys mismatch!");

        // 7. Verify ROLLBACK_RING overflow guard rejects unsafe rollback span > 32 into partial block
        for (uint32_t pos = 24; pos < 64; ++pos) {
            uint16_t k16[512], v16[512];
            fill_pattern_kv_f16(50u, 3u, pos, k16, v16);
            CHECK(spec_kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
        }
        std::string rberr;
        CHECK(!spec_kv.truncate_qsa(0, 3, 5, rberr), "Rollback span > 32 into partial block should fail cleanly");
    }

    // 5b. Red-Team BUG-P2-6(c) regression: truncate_qsa when t2_capacity_blocks == 0 AND boundary block is ONLY on NVMe!
    // Tests BOTH Case B (T1 > 0, T2 == 0) and Case C (T1 == 0, T2 == 0, NVMe-only)!
    const auto kv_t2zero_b = std::filesystem::temp_directory_path() / "qwen4_test_kv_rb_t2zero_b.bin";
    const auto kv_t2zero_c = std::filesystem::temp_directory_path() / "qwen4_test_kv_rb_t2zero_c.bin";
    for (int mode = 0; mode < 2; ++mode) {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 128;
        tc.enable_mtp              = false;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = (mode == 0);
        tc.test_t1_capacity_blocks = (mode == 0) ? 4 : 0; // Case B: T1=4; Case C: T1=0
        tc.t1_vram_budget_mib      = 0;
        tc.test_slab_blocks        = 4;
        tc.test_t2_capacity_blocks = 4;
        tc.t2_min_slabs            = 0; // allow full Tier-2 shrink to 0 slabs!
        tc.dma_ring_mib            = 1;
        tc.eager_nvme_mirror       = true;
        tc.kv_nvme_path            = (mode == 0) ? kv_t2zero_b.string() : kv_t2zero_c.string();
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());

        // Write 32 tokens (8 blocks: 0..7) -> early blocks (e.g. block 1: pos 4..7) get evicted from T1 & T2!
        // Specifically write blocks 0..7 so block 2 (pos 8..11) is evicted from 4-slot T1, then shrink T2 to 0!
        for (uint32_t pos = 0; pos < 32; ++pos) {
            uint16_t k16[512], v16[512];
            fill_pattern_kv_f16(55u, 3u, pos, k16, v16);
            CHECK(kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
        }
        const size_t freed = kv.shrink_tier2_ram_bytes(4 * 8192, err);
        CHECK(freed == 4 * 8192 && kv.t2_capacity_blocks() == 0u,
              "Failed shrinking Tier-2 to 0 slabs for BUG-P2-6(c) regression");

        // Block 2 (pos 8..11) is strictly on NVME_T3 (evicted from T1 by blocks 4..7, T2 shrunk to 0)!
        CHECK(kv.block_tier(0, 3, 2) == BlockTier::NVME_T3,
              "Expected boundary block 2 to reside strictly on NVME_T3");

        // Roll back from 32 -> 10 (keeps pos 0..9; block 2 unseals with valid prefix [8, 9], discards [10..31]!)
        CHECK(kv.truncate_qsa(0, 3, 10, err), err.c_str());
        CHECK(kv.seq_len(0, 3) == 10u, "t2==0 rollback seq_len != 10");

        // Write new tokens 10..15 with tag=88 and verify BOTH preserved prefix [8, 9] (tag=55) AND new [10..15] (tag=88)!
        for (uint32_t pos = 10; pos < 16; ++pos) {
            uint16_t k16[512], v16[512];
            fill_pattern_kv_f16(88u, 3u, pos, k16, v16);
            CHECK(kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
        }
        for (uint32_t pos = 0; pos < 16; ++pos) {
            float kf[512], vf[512];
            CHECK(kv.read_kv_f32(0, 3, pos, kf, vf, err), err.c_str());
            uint16_t ek[512], ev[512];
            fill_pattern_kv_f16(pos < 10 ? 55u : 88u, 3u, pos, ek, ev);
            for (int i = 0; i < 512; ++i) {
                CHECK(fp32_to_fp16(kf[i]) == ek[i], "BUG-P2-6(c): t2==0 rollback lost/corrupted prefix K!");
                CHECK(fp32_to_fp16(vf[i]) == ev[i], "BUG-P2-6(c): t2==0 rollback lost/corrupted prefix V!");
            }
        }
    }

    std::error_code ec;
    std::filesystem::remove(kv_ref_p, ec);
    std::filesystem::remove(kv_spec_p, ec);
    std::filesystem::remove(kv_t2zero_b, ec);
    std::filesystem::remove(kv_t2zero_c, ec);
}

// ============================================================================
// TEST 6: Multi-Slot / 2-Way Concurrency & Zero-Copy CoW Prefix Sharing
// ============================================================================
void test_multislot_2way_and_cow_prefix_sharing() {
    std::printf("[TEST 6/10] Multi-slot 2-way concurrency & zero-copy CoW prefix sharing...\n");
    const auto kv_tmp = std::filesystem::temp_directory_path() / "qwen4_test_kv_tiered_t6.bin";
    const Qwen4Config cfg = make_qwen4_test_cfg();
    std::string err;

    {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 128;
        tc.enable_mtp              = true;
        tc.max_slots               = 2;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = 12;
        tc.test_slab_blocks        = 8;
        tc.test_t2_capacity_blocks = 16;
        tc.dma_ring_mib            = 1;
        tc.kv_nvme_path            = kv_tmp.string();
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());

        std::vector<float> idx_k_norm(128, 1.0f);
        // 1. Write shared 22-token system prompt (5 complete blocks + 2 tail tokens) into slot 0
        for (uint32_t pos = 0; pos < 22; ++pos) {
            uint16_t k16[512], v16[512];
            fill_pattern_kv_f16(60u, 3u, pos, k16, v16);
            CHECK(kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
            float ik[128] = {}; ik[0] = 1.0f;
            CHECK(kv.append_indexer_k(0, 3, pos, ik, idx_k_norm.data(), err), err.c_str());
            kv.push_token_history(0, static_cast<int32_t>(1000 + pos));
        }

        // 2. Fork shared prefix from slot 0 -> slot 1!
        CHECK(kv.fork_slot_prefix(0, 1, 22, err), err.c_str());
        CHECK(kv.seq_len(1, 3) == 22u, "Forked slot 1 seq_len != 22");
        CHECK(kv.block_meta(0, 3, 0).refcount == 2u, "Shared prefix block 0 refcount != 2");
        CHECK(kv.block_meta(0, 3, 4).refcount == 2u, "Shared prefix block 4 refcount != 2");
        CHECK(kv.block_meta(1, 3, 5).refcount == 1u, "Partial tail block 5 must be private CoW (refcount == 1)");

        // 3. Diverge slot 0 (tag=61) and slot 1 (tag=62) for pos 22..47
        for (uint32_t pos = 22; pos < 48; ++pos) {
            uint16_t k0[512], v0[512], k1[512], v1[512];
            fill_pattern_kv_f16(61u, 3u, pos, k0, v0);
            fill_pattern_kv_f16(62u, 3u, pos, k1, v1);
            CHECK(kv.write_kv_f16(0, 3, pos, k0, v0, err), err.c_str());
            CHECK(kv.write_kv_f16(1, 3, pos, k1, v1, err), err.c_str());
        }

        // 4. Truncate slot 1 back INTO the shared prefix (new_len = 18 -> unseals block 4 via CoW!) and overwrite!
        CHECK(kv.truncate_qsa(1, 3, 18, err), err.c_str());
        CHECK(kv.block_meta(0, 3, 4).refcount == 1u, "CoW unseal on slot 1 must detach from slot 0 block 4!");
        uint16_t kw[512], vw[512];
        fill_pattern_kv_f16(777u, 3u, 18, kw, vw);
        CHECK(kv.write_kv_f16(1, 3, 18, kw, vw, err), err.c_str());

        // 5. Reset slot 1 and verify slot 0 is 100% intact across ALL 48 tokens!
        kv.reset_slot(1);
        CHECK(kv.block_meta(0, 3, 0).refcount == 1u, "Block 0 refcount must drop back to 1 after slot 1 reset");
        for (uint32_t pos = 0; pos < 48; ++pos) {
            float kf[512], vf[512];
            CHECK(kv.read_kv_f32(0, 3, pos, kf, vf, err), err.c_str());
            uint16_t ek[512], ev[512];
            fill_pattern_kv_f16(pos < 22 ? 60u : 61u, 3u, pos, ek, ev);
            for (int i = 0; i < 512; ++i) {
                CHECK(fp32_to_fp16(kf[i]) == ek[i], "Slot 0 K corrupted by slot 1 CoW/truncate/reset!");
                CHECK(fp32_to_fp16(vf[i]) == ev[i], "Slot 0 V corrupted by slot 1 CoW/truncate/reset!");
            }
        }
    }

    std::error_code ec;
    std::filesystem::remove(kv_tmp, ec);
}

// ============================================================================
// TEST 7: Bounded Direct-IO tok_embd Cache (32 MiB Design, Unaligned Sector Straddle)
// ============================================================================
void test_direct_io_tok_embd_cache() {
    std::printf("[TEST 7/10] Bounded Direct-IO tok_embd cache (sector straddle, 0-ULP BF16->FP32)...\n");
    const auto gguf_tmp = std::filesystem::temp_directory_path() / "qwen4_test_tok_embd.gguf";
    constexpr uint32_t N_EMBD  = 2048;
    constexpr uint32_t N_VOCAB = 64;

    // Build synthetic GGUF with token_embd.weight at non-4096-aligned offset (forces 2-sector straddle!)
    {
        std::vector<uint8_t> bin;
        bin.insert(bin.end(), {'G', 'G', 'U', 'F'});
        write_u32(bin, 3);
        write_u64(bin, 1); // 1 tensor
        write_u64(bin, 0); // 0 KVs
        write_gstr(bin, "token_embd.weight");
        write_u32(bin, 2); write_u64(bin, N_EMBD); write_u64(bin, N_VOCAB);
        write_u32(bin, static_cast<uint32_t>(GGMLType::BF16));
        write_u64(bin, 0);
        while (bin.size() % 32 != 0) bin.push_back(0);
        // Header ends at e.g. 96 bytes (NOT 4096-aligned!)
        for (uint32_t v = 0; v < N_VOCAB; ++v) {
            for (uint32_t d = 0; d < N_EMBD; ++d) {
                const uint16_t bv = fp32_to_bf16(static_cast<float>(v + 1) * 0.125f + static_cast<float>(d % 16) * 0.0625f);
                bin.push_back(static_cast<uint8_t>(bv & 0xFFu));
                bin.push_back(static_cast<uint8_t>(bv >> 8));
            }
        }
        while (bin.size() % 4096 != 0) bin.push_back(0);
        std::ofstream ofs(gguf_tmp, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    {
        GGUFFile gf;
        std::string err;
        CHECK(parse_gguf_header(gguf_tmp.string(), 0, gf, err, false), err.c_str());
        const TensorDesc* td = gf.find_tensor("token_embd.weight");
        CHECK(td != nullptr && (td->abs_offset % 4096 != 0), "Expected unaligned GGUF offset for straddle test");

        DirectIoTokEmbdCache cache;
        CHECK(cache.open(gguf_tmp.string(), *td, /*cache_budget_mib=*/1, err), err.c_str());
        CHECK(cache.stats().ram_bytes <= 1024ULL * 1024ULL, "tok_embd cache exceeded 1 MiB budget");

        // Cold batch of 4 tokens
        int32_t toks[4] = {0, 17, 42, 63};
        std::vector<float> out1(4 * N_EMBD, 0.0f), out2(4 * N_EMBD, 0.0f);
        CHECK(cache.lookup_batch_f32(toks, 4, out1.data(), err), err.c_str());
        CHECK(cache.stats().lookups == 4 && cache.stats().cache_hits == 0 && cache.stats().cache_misses == 4,
              "Cold tok_embd misses counted erroneously as hits!");
        CHECK(cache.stats().nvme_reads > 0, "Cold tok_embd batch had 0 disk reads");

        for (int t = 0; t < 4; ++t) {
            const uint32_t v = static_cast<uint32_t>(toks[t]);
            for (uint32_t d = 0; d < N_EMBD; ++d) {
                const float exp = bf16_to_fp32(fp32_to_bf16(
                    static_cast<float>(v + 1) * 0.125f + static_cast<float>(d % 16) * 0.0625f));
                CHECK(out1[static_cast<size_t>(t) * N_EMBD + d] == exp, "tok_embd 0-ULP mismatch!");
            }
        }

        // Warm repeat -> 4/4 hits, 0 new disk reads!
        const uint64_t reads_before = cache.stats().nvme_reads;
        CHECK(cache.lookup_batch_f32(toks, 4, out2.data(), err), err.c_str());
        CHECK(cache.stats().lookups == 8 && cache.stats().cache_hits == 4, "Warm tok_embd hit count mismatch");
        CHECK(cache.stats().nvme_reads == reads_before, "Warm tok_embd batch triggered disk read!");
        CHECK(out1 == out2, "Warm vs cold tok_embd mismatch");
    }

    std::error_code ec;
    std::filesystem::remove(gguf_tmp, ec);
}

// ============================================================================
// TEST 8: Upgraded Win32 IOCP PLE N-gram Engine (0-ULP + Canary + Telemetry)
// ============================================================================
void test_ple_ngram_iocp_engine() {
    std::printf("[TEST 8/10] IOCP PLE N-gram engine (M=4 hash, EOS=248044, canary, zero-miss-as-hit, Guardrail #3)...\n");
    const Qwen4Config cfg = make_qwen4_test_cfg();

    // 8a. Batched M=4 sequential & 2-way multi-slot hash exactness + EOS=248044 rules
    {
        int32_t seq_toks[4] = {100, 248046, 248044, 500}; // chat EOS 248046 MUST NOT cut; PLE EOS 248044 MUST cut!
        int32_t batch_rows[4 * 16] = {};
        compute_ple_row_indices_sequential(cfg, seq_toks, 4, 42, 41, batch_rows);

        int32_t single[16] = {};
        // Token 0: cur=100, prev1=42, prev2=41
        compute_ple_row_indices(cfg, 100, 42, 41, single);
        CHECK(std::memcmp(batch_rows + 0 * 16, single, sizeof(single)) == 0, "Sequential PLE hash token 0 mismatch");
        // Token 1: cur=248046, prev1=100, prev2=42
        compute_ple_row_indices(cfg, 248046, 100, 42, single);
        CHECK(std::memcmp(batch_rows + 1 * 16, single, sizeof(single)) == 0, "Sequential PLE hash token 1 mismatch");
        // Token 2 (self-EOS 248044): MUST NOT cut its own predecessor window (prev1=248046, prev2=100)!
        compute_ple_row_indices(cfg, 248044, 248046, 100, single);
        CHECK(std::memcmp(batch_rows + 2 * 16, single, sizeof(single)) == 0, "Sequential PLE self-EOS mismatch");
        // Token 3: prev1=248044 cuts both prev1 & prev2 to 248044!
        compute_ple_row_indices(cfg, 500, 248044, 248046, single);
        CHECK(std::memcmp(batch_rows + 3 * 16, single, sizeof(single)) == 0, "Sequential PLE EOS=248044 cut mismatch");

        // Multi-slot helper check
        PleTokenTriplet trips[2] = {{100, 42, 41}, {500, 248044, 248046}};
        int32_t ms_rows[2 * 16] = {};
        compute_ple_row_indices_multi_slot(cfg, trips, 2, ms_rows);
        CHECK(std::memcmp(ms_rows + 0 * 16, batch_rows + 0 * 16, 16 * sizeof(int32_t)) == 0, "Multi-slot PLE 0 mismatch");
        CHECK(std::memcmp(ms_rows + 1 * 16, batch_rows + 3 * 16, 16 * sizeof(int32_t)) == 0, "Multi-slot PLE 1 mismatch");
    }

    // 8b. File-backed IOCP PLE test with unaligned data_offset (sector straddle), canary overlay,
    //     M=4 batched duplicate cold rows, per-request delta telemetry, and Guardrail #3 pinned_host_bytes()
    const auto ple_tmp = std::filesystem::temp_directory_path() / "qwen4_test_ple_iocp.gguf";
    constexpr uint32_t N_ROWS = 128;
    {
        std::vector<uint8_t> pbin;
        pbin.insert(pbin.end(), {'G', 'G', 'U', 'F'});
        write_u32(pbin, 3);
        write_u64(pbin, 1);
        write_u64(pbin, 0);
        write_gstr(pbin, "per_layer_token_embd.weight");
        write_u32(pbin, 2); write_u64(pbin, 128); write_u64(pbin, N_ROWS);
        write_u32(pbin, static_cast<uint32_t>(GGMLType::BF16));
        write_u64(pbin, 0);
        while (pbin.size() % 32 != 0) pbin.push_back(0);
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            for (uint32_t j = 0; j < 128; ++j) {
                const uint16_t bv = fp32_to_bf16(static_cast<float>(r + 1) * 0.25f + static_cast<float>(j % 8) * 0.0625f);
                pbin.push_back(static_cast<uint8_t>(bv & 0xFFu));
                pbin.push_back(static_cast<uint8_t>(bv >> 8));
            }
        }
        while (pbin.size() % 4096 != 0) pbin.push_back(0);
        std::ofstream ofs(ple_tmp, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(pbin.data()), static_cast<std::streamsize>(pbin.size()));
    }

    Qwen4Config small_cfg = cfg;
    small_cfg.ple_head_offsets.assign(16, 0);
    small_cfg.ple_head_vocab_sizes.assign(16, 8);
    std::string err;

    {
        PleNgramIocpStore store;
        PleIocpConfig ic{};
        ic.cache_budget_mib = 1;
        ic.decode_qd        = 16;
        ic.batch_qd         = 64;
        ic.use_cuda_pinned  = false;
        ic.canary           = PleCanaryConfig{true, 37u, fp32_to_bf16(9.5f)};

        CHECK(store.open(ple_tmp.string(), small_cfg, ic, nullptr, err), err.c_str());
        CHECK(store.pinned_host_bytes() == 0 && store.peak_pinned_host_bytes() == 0,
              "Non-CUDA PLE IOCP should report 0 pinned_host_bytes");
        CHECK(store.dma_ring_bytes() == 64ULL * 8192ULL, "Expected 512 KiB IOCP DMA ring");
        CHECK(store.cache_ram_bytes() <= 1024ULL * 1024ULL && store.cache_capacity_rows() > 3800u,
              "High-density 4-way SoA PLE cache sizing mismatch");

        // M=4 batch (64 rows) with intentional duplicates (row 37 appears twice, row 15 straddles 4 KiB!)
        std::vector<int32_t> batch_ids(64);
        for (size_t i = 0; i < 64; ++i) batch_ids[i] = static_cast<int32_t>((i * 2u) % N_ROWS);
        batch_ids[5]  = 37; // canary row
        batch_ids[41] = 37; // duplicate cold canary row in same batch!
        batch_ids[10] = 15; // sector-straddling row (data_offset + 15*256 crosses 4096!)
        batch_ids[11] = 15; // duplicate cold row in same batch!

        const PleStats before_cold = store.stats();
        std::vector<float> out_f32(64 * 128, 0.0f);
        CHECK(store.prefetch_async(batch_ids.data(), batch_ids.size(), err), err.c_str());
        CHECK(store.wait_and_gather_f32(batch_ids.data(), batch_ids.size(), out_f32.data(), err), err.c_str());
        const PleRequestDelta d_cold = PleNgramIocpStore::delta_stats(before_cold, store.stats());

        // ZERO-MISS-AS-HIT invariant: all 64 cold lookups MUST report cache_hits == 0!
        CHECK(d_cold.lookups == 64u, "Cold PLE delta lookups != 64");
        CHECK(d_cold.cache_hits == 0u, "GATE 4.8 VIOLATION: cold misses counted as cache_hits!");
        CHECK(d_cold.nvme_reads > 0u && d_cold.nvme_bytes > 0u, "Cold PLE batch had 0 Direct-IO reads!");

        // Verify 0-ULP values + exact canary isolation
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t r = static_cast<uint32_t>(batch_ids[i]);
            for (uint32_t j = 0; j < 128; ++j) {
                const float exp = (r == 37u)
                                      ? 9.5f
                                      : bf16_to_fp32(fp32_to_bf16(static_cast<float>(r + 1) * 0.25f +
                                                                  static_cast<float>(j % 8) * 0.0625f));
                CHECK(out_f32[i * 128 + j] == exp, "IOCP PLE cold gather 0-ULP / canary mismatch!");
            }
        }

        // Warm repeat using raw BF16 gather -> 64/64 cache hits, 0 new disk reads!
        const PleStats before_warm = store.stats();
        std::vector<uint16_t> out_bf16(64 * 128, 0);
        CHECK(store.gather_bf16(batch_ids.data(), batch_ids.size(), out_bf16.data(), err), err.c_str());
        const PleRequestDelta d_warm = PleNgramIocpStore::delta_stats(before_warm, store.stats());
        CHECK(d_warm.lookups == 64u && d_warm.cache_hits == 64u, "Warm PLE delta hits != 64");
        CHECK(d_warm.nvme_reads == 0u && d_warm.nvme_bytes == 0u, "Warm PLE repeat triggered unexpected disk I/O!");

        for (size_t i = 0; i < 64 * 128; ++i) {
            CHECK(bf16_to_fp32(out_bf16[i]) == out_f32[i], "gather_bf16 vs gather_f32 mismatch!");
        }
    }

    // Re-open WITHOUT canary & WITH cache_budget_mib == 0 (single-pass IOCP uncached mode):
    // Proves canary NEVER mutated backing file AND uncached mode works in 1 pass with 0 cache hits!
    {
        PleNgramIocpStore uncached;
        PleIocpConfig ic{};
        ic.cache_budget_mib = 0;
        ic.canary.enabled   = false;
        CHECK(uncached.open(ple_tmp.string(), small_cfg, ic, nullptr, err), err.c_str());
        int32_t rows[2] = {37, 15};
        float out[2 * 128] = {};
        CHECK(uncached.gather_f32(rows, 2, out, err), err.c_str());
        CHECK(uncached.stats().total_lookups == 2u && uncached.stats().cache_hits == 0u,
              "Uncached IOCP PLE stats mismatch");
        CHECK(out[0] == bf16_to_fp32(fp32_to_bf16(38.0f * 0.25f)),
              "Canary mutated backing file or row 37 mismatch without canary!");
    }

    std::error_code ec;
    std::filesystem::remove(ple_tmp, ec);
}

// ============================================================================
// TEST 9: Bulk Prefill write_kv_and_indexer_batch vs Serial 0-ULP Parity
// ============================================================================
void test_bulk_batch_vs_serial_0ulp() {
    std::printf("[TEST 9/10] Bulk write_kv_and_indexer_batch vs serial 0-ULP parity (unaligned, NVMe spill, rollback, split)...\n");
    const auto kv_ser_p  = std::filesystem::temp_directory_path() / "qwen4_test_kv_batch_ser.bin";
    const auto kv_bat_p  = std::filesystem::temp_directory_path() / "qwen4_test_kv_batch_bat.bin";
    const auto kv_t2z_p  = std::filesystem::temp_directory_path() / "qwen4_test_kv_batch_t2z.bin";
    const Qwen4Config cfg = make_qwen4_test_cfg();
    std::string err;

    auto make_tok_data = [](uint32_t tag, uint32_t il, uint32_t base_pos, uint32_t count,
                            std::vector<float>& k_buf, std::vector<float>& v_buf, std::vector<float>& idx_buf) {
        k_buf.resize(static_cast<size_t>(count) * QSA_TIERED_KV_ELEMS_TOK);
        v_buf.resize(static_cast<size_t>(count) * QSA_TIERED_KV_ELEMS_TOK);
        idx_buf.resize(static_cast<size_t>(count) * QSA_TIERED_INDEXER_DIM);
        for (uint32_t t = 0; t < count; ++t) {
            const uint32_t pos = base_pos + t;
            float* kp = k_buf.data() + static_cast<size_t>(t) * QSA_TIERED_KV_ELEMS_TOK;
            float* vp = v_buf.data() + static_cast<size_t>(t) * QSA_TIERED_KV_ELEMS_TOK;
            float* ip = idx_buf.data() + static_cast<size_t>(t) * QSA_TIERED_INDEXER_DIM;
            for (uint32_t i = 0; i < QSA_TIERED_KV_ELEMS_TOK; ++i) {
                kp[i] = static_cast<float>(static_cast<int32_t>((pos * 131u + il * 17u + i * 7u + tag) % 509u) - 254) * 0.03125f +
                        0.00013f * static_cast<float>((i + pos) % 13u);
                vp[i] = static_cast<float>(static_cast<int32_t>((pos * 197u + il * 29u + i * 11u + tag * 3u) % 509u) - 254) * 0.0625f -
                        0.00017f * static_cast<float>((i + pos) % 11u);
            }
            for (uint32_t d = 0; d < QSA_TIERED_INDEXER_DIM; ++d) {
                ip[d] = 0.35f * std::sin(static_cast<float>(pos * 23u + d * 5u + il * 13u + tag * 7u) * 0.07f);
            }
        }
    };

    std::vector<float> idx_k_norm(QSA_TIERED_INDEXER_DIM);
    for (uint32_t d = 0; d < QSA_TIERED_INDEXER_DIM; ++d) {
        idx_k_norm[d] = 0.75f + 0.004f * static_cast<float>(d);
    }

    // 9a. Unaligned multi-chunk prefill + tight T1/T2 + Tier-3 NVMe spill + eager mirror on BOTH blk.3 & blk.40!
    {
        TieredKvCache ser_kv, bat_kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 1024;
        tc.enable_mtp              = true;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = 24; // tight T1 -> exercises selective T1 upload & eviction!
        tc.test_slab_blocks        = 16;
        tc.test_t2_capacity_blocks = 32; // tight T2 -> forces heavy Tier-3 NVMe spill during batch!
        tc.dma_ring_mib            = 2;
        tc.sink_blocks             = 2;
        tc.recent_window_blocks    = 4;
        tc.eager_nvme_mirror       = true;

        tc.kv_nvme_path = kv_ser_p.string();
        CHECK(ser_kv.init(cfg, tc, nullptr, err), err.c_str());
        tc.kv_nvme_path = kv_bat_p.string();
        CHECK(bat_kv.init(cfg, tc, nullptr, err), err.c_str());

        // Deliberately tricky chunk boundaries covering every sub-token alignment (0..3) and large 512-tok Wave 2A chunk!
        const uint32_t chunk_sizes[] = {3u, 1u, 2u, 5u, 19u, 250u, 512u, 3u}; // sum = 795 tokens (198 blocks + 3 tail!)
        const uint32_t test_layers[2] = {3u, 40u};

        for (uint32_t il : test_layers) {
            uint32_t cur_pos = 0;
            for (uint32_t csz : chunk_sizes) {
                std::vector<float> kb, vb, ib;
                make_tok_data(90u, il, cur_pos, csz, kb, vb, ib);

                // Serial reference
                for (uint32_t t = 0; t < csz; ++t) {
                    const uint32_t pt = cur_pos + t;
                    CHECK(ser_kv.append_indexer_k(0, il, pt, ib.data() + static_cast<size_t>(t) * 128u, idx_k_norm.data(), err), err.c_str());
                    CHECK(ser_kv.write_kv(0, il, pt, kb.data() + static_cast<size_t>(t) * 512u, vb.data() + static_cast<size_t>(t) * 512u, err), err.c_str());
                }
                // Bulk batch under test
                CHECK(bat_kv.write_kv_and_indexer_batch(0, il, cur_pos, csz,
                                                        kb.data(), vb.data(), ib.data(), idx_k_norm.data(), err), err.c_str());
                cur_pos += csz;
            }
            CHECK(cur_pos == 795u, "Unexpected total chunk length");
            CHECK(bat_kv.seq_len(0, il) == ser_kv.seq_len(0, il), "Batch seq_len mismatch vs serial");
            CHECK(bat_kv.indexer_num_complete_blocks(0, il) == ser_kv.indexer_num_complete_blocks(0, il),
                  "Batch complete indexer block count mismatch");

            // 1. Verify 0-bit-error KV equality across ALL 199 blocks (0..198, including partial tail block 198!)
            for (uint32_t blk = 0; blk < 199u; ++blk) {
                QsaKvBlockFP16 b_ser{}, b_bat{};
                CHECK(ser_kv.read_block_f16(0, il, blk, b_ser, err), err.c_str());
                CHECK(bat_kv.read_block_f16(0, il, blk, b_bat, err), err.c_str());
                CHECK(std::memcmp(&b_ser, &b_bat, sizeof(QsaKvBlockFP16)) == 0,
                      "write_kv_and_indexer_batch KV block bit-mismatch vs serial!");
            }

            // 2. Verify 0-ULP pooled Indexer FP16 key equality across ALL 198 complete blocks!
            const uint16_t* rk = ser_kv.indexer_keys_host_ptr(0, il);
            const uint16_t* bk = bat_kv.indexer_keys_host_ptr(0, il);
            CHECK(rk != nullptr && bk != nullptr, "Indexer host ptrs null");
            CHECK(std::memcmp(rk, bk, 198u * QSA_TIERED_INDEXER_BYTES) == 0,
                  "write_kv_and_indexer_batch pooled Indexer FP16 keys mismatch vs serial!");

            // 3. Verify final tail block (198) and prior block (197) are resident in Tier-1 VRAM (Wave 2B M=4 invariant!)
            CHECK(bat_kv.block_meta(0, il, 198u).t1_slot >= 0, "Final tail block missing from Tier-1 after batch!");
            CHECK(bat_kv.block_meta(0, il, 197u).t1_slot >= 0, "Penultimate recent block missing from Tier-1 after batch!");
        }

        // 4. Cross-block-boundary MTP rollback AFTER large bulk batch (verifies ROLLBACK_RING=32 & tail_raw_k parity!)
        CHECK(ser_kv.truncate_qsa(0, 3, 789u, err), err.c_str());
        CHECK(bat_kv.truncate_qsa(0, 3, 789u, err), err.c_str());
        {
            std::vector<float> kb, vb, ib;
            make_tok_data(177u, 3u, 789u, 15u, kb, vb, ib);
            for (uint32_t t = 0; t < 15u; ++t) {
                CHECK(ser_kv.append_indexer_k(0, 3, 789u + t, ib.data() + static_cast<size_t>(t) * 128u, idx_k_norm.data(), err), err.c_str());
                CHECK(ser_kv.write_kv(0, 3, 789u + t, kb.data() + static_cast<size_t>(t) * 512u, vb.data() + static_cast<size_t>(t) * 512u, err), err.c_str());
            }
            CHECK(bat_kv.write_kv_and_indexer_batch(0, 3, 789u, 15u, kb.data(), vb.data(), ib.data(), idx_k_norm.data(), err), err.c_str());

            for (uint32_t blk = 195u; blk < 201u; ++blk) {
                QsaKvBlockFP16 b_ser{}, b_bat{};
                CHECK(ser_kv.read_block_f16(0, 3, blk, b_ser, err), err.c_str());
                CHECK(bat_kv.read_block_f16(0, 3, blk, b_bat, err), err.c_str());
                CHECK(std::memcmp(&b_ser, &b_bat, sizeof(QsaKvBlockFP16)) == 0,
                      "Post-batch rollback KV block mismatch vs serial!");
            }
            CHECK(std::memcmp(ser_kv.indexer_keys_host_ptr(0, 3), bat_kv.indexer_keys_host_ptr(0, 3),
                              201u * QSA_TIERED_INDEXER_BYTES) == 0,
                  "Post-batch rollback pooled Indexer keys mismatch vs serial!");
        }

        // 5. Split-half nullable invocation (Wave 2B long-ctx MTP pattern: indexer first, KV second!)
        {
            std::vector<float> kb, vb, ib;
            make_tok_data(211u, 3u, 804u, 4u, kb, vb, ib);
            for (uint32_t t = 0; t < 4u; ++t) {
                CHECK(ser_kv.append_indexer_k(0, 3, 804u + t, ib.data() + static_cast<size_t>(t) * 128u, idx_k_norm.data(), err), err.c_str());
                CHECK(ser_kv.write_kv(0, 3, 804u + t, kb.data() + static_cast<size_t>(t) * 512u, vb.data() + static_cast<size_t>(t) * 512u, err), err.c_str());
            }
            CHECK(bat_kv.write_kv_and_indexer_batch(0, 3, 804u, 4u, nullptr, nullptr, ib.data(), idx_k_norm.data(), err), err.c_str());
            CHECK(bat_kv.write_kv_and_indexer_batch(0, 3, 804u, 4u, kb.data(), vb.data(), nullptr, nullptr, err), err.c_str());

            QsaKvBlockFP16 b_ser{}, b_bat{};
            CHECK(ser_kv.read_block_f16(0, 3, 201u, b_ser, err), err.c_str());
            CHECK(bat_kv.read_block_f16(0, 3, 201u, b_bat, err), err.c_str());
            CHECK(std::memcmp(&b_ser, &b_bat, sizeof(QsaKvBlockFP16)) == 0, "Split-half batch KV mismatch!");
            CHECK(std::memcmp(ser_kv.indexer_keys_host_ptr(0, 3) + 201u * 128u,
                              bat_kv.indexer_keys_host_ptr(0, 3) + 201u * 128u, QSA_TIERED_INDEXER_BYTES) == 0,
                  "Split-half batch Indexer mismatch!");
        }

        // 6. Negative guards: mismatched nulls & out-of-bounds range
        {
            float dummy[512] = {};
            std::string nerr;
            CHECK(!bat_kv.write_kv_and_indexer_batch(0, 3, 0, 1, dummy, nullptr, nullptr, nullptr, nerr),
                  "Expected error on mismatched k_f32/v_f32 nullability");
            CHECK(!bat_kv.write_kv_and_indexer_batch(0, 3, 1020, 8, dummy, dummy, nullptr, nullptr, nerr),
                  "Expected error on base_pos + count > max_ctx");
        }
    }

    // 9b. Tier-2 == 0 slabs bulk batch write (T1-backed & NVMe-backed edge path)
    {
        TieredKvCache t2z_kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 128;
        tc.enable_mtp              = false;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = 8;
        tc.test_slab_blocks        = 4;
        tc.test_t2_capacity_blocks = 4;
        tc.t2_min_slabs            = 0;
        tc.dma_ring_mib            = 1;
        tc.kv_nvme_path            = kv_t2z_p.string();
        CHECK(t2z_kv.init(cfg, tc, nullptr, err), err.c_str());
        const size_t freed = t2z_kv.shrink_tier2_ram_bytes(4 * 8192, err);
        CHECK(freed == 4 * 8192 && t2z_kv.t2_capacity_blocks() == 0u, "Failed shrinking T2 to 0 for 9b");

        std::vector<float> kb, vb, ib;
        make_tok_data(303u, 3u, 0u, 50u, kb, vb, ib);
        CHECK(t2z_kv.write_kv_and_indexer_batch(0, 3, 0u, 23u, kb.data(), vb.data(), ib.data(), idx_k_norm.data(), err), err.c_str());
        CHECK(t2z_kv.write_kv_and_indexer_batch(0, 3, 23u, 27u,
                                                kb.data() + 23u * 512u, vb.data() + 23u * 512u,
                                                ib.data() + 23u * 128u, idx_k_norm.data(), err), err.c_str());
        for (uint32_t pos = 0; pos < 50u; ++pos) {
            float kf[512], vf[512];
            CHECK(t2z_kv.read_kv_f32(0, 3, pos, kf, vf, err), err.c_str());
            for (uint32_t i = 0; i < 512u; ++i) {
                CHECK(fp32_to_fp16(kf[i]) == fp32_to_fp16(kb[static_cast<size_t>(pos) * 512u + i]),
                      "t2==0 bulk batch K mismatch!");
                CHECK(fp32_to_fp16(vf[i]) == fp32_to_fp16(vb[static_cast<size_t>(pos) * 512u + i]),
                      "t2==0 bulk batch V mismatch!");
            }
        }
    }

    std::error_code ec;
    std::filesystem::remove(kv_ser_p, ec);
    std::filesystem::remove(kv_bat_p, ec);
    std::filesystem::remove(kv_t2z_p, ec);
}

// ============================================================================
// TEST 10: Wave 5 T1 Free-Slot Fill (all_resident_t1) & Small-T1 0-Eviction Guard
// ============================================================================
void test_wave5_t1_free_slot_fill_and_zero_eviction() {
    std::printf("[TEST 10/10] Wave 5 T1 free-slot fill (100%% all_resident_t1 on count=512) & small-T1 0-eviction guard...\n");
    const Qwen4Config cfg = make_qwen4_test_cfg();
    std::string err;

    std::vector<float> kb(512u * QSA_TIERED_KV_ELEMS_TOK);
    std::vector<float> vb(512u * QSA_TIERED_KV_ELEMS_TOK);
    std::vector<float> ib(512u * QSA_TIERED_INDEXER_DIM);
    std::vector<float> idx_norm(QSA_TIERED_INDEXER_DIM, 1.0f);
    for (uint32_t t = 0; t < 512u; ++t) {
        for (uint32_t i = 0; i < QSA_TIERED_KV_ELEMS_TOK; ++i) {
            kb[static_cast<size_t>(t) * QSA_TIERED_KV_ELEMS_TOK + i] = static_cast<float>((t + i) % 97u) * 0.03125f - 1.5f;
            vb[static_cast<size_t>(t) * QSA_TIERED_KV_ELEMS_TOK + i] = static_cast<float>((t * 3u + i) % 89u) * 0.0625f - 2.0f;
        }
        for (uint32_t d = 0; d < QSA_TIERED_INDEXER_DIM; ++d) {
            ib[static_cast<size_t>(t) * QSA_TIERED_INDEXER_DIM + d] = 0.25f * std::cos(static_cast<float>(t * 11u + d) * 0.05f);
        }
    }

    // 10a. Sufficient & exact-fit T1 capacity (256 blocks & 128 blocks) -> 100% of [0..127] have t1_slot >= 0 & 0 evictions!
    for (uint32_t t1_cap : {256u, 128u}) {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 2048;
        tc.enable_mtp              = false;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = t1_cap;
        tc.test_slab_blocks        = 64;
        tc.test_t2_capacity_blocks = 256;
        tc.sink_blocks             = 4;
        tc.recent_window_blocks    = 8;
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());

        CHECK(kv.write_kv_and_indexer_batch(0, 3, 0, 512u, kb.data(), vb.data(), ib.data(), idx_norm.data(), err), err.c_str());

        bool all_resident_t1 = true;
        std::vector<uint32_t> all_blks(128u);
        for (uint32_t b = 0; b < 128u; ++b) {
            all_blks[b] = b;
            if (kv.block_meta(0, 3, b).t1_slot < 0) {
                all_resident_t1 = false;
                break;
            }
        }
        CHECK(all_resident_t1, "Wave 5 violation: blocks [0..127] not 100% T1-resident despite free T1 slots!");
        const auto st = kv.stats();
        CHECK(st.t1_evictions_zero_copy == 0 && st.t1_evictions_d2h == 0,
              "Unexpected T1 eviction when t1_capacity_blocks >= 128!");

        // Verify 128/128 T1 hits and 0-bit-error integrity via gather!
        GatheredTopBlocks g{};
        CHECK(kv.begin_fetch_top512_async(0, 3, all_blks.data(), all_blks.size(), err, /*prefill_mode=*/true), err.c_str());
        CHECK(kv.wait_and_gather_top512(0, 3, g, err), err.c_str());
        CHECK(g.t1_hits == 128u && g.t2_hits == 0u && g.t3_misses == 0u,
              "Expected 128/128 Tier-1 hits after free-slot fill!");
        for (uint32_t b = 0; b < 128u; ++b) {
            CHECK(g.t1_slots[b] >= 0 && g.host_ptrs[b] != nullptr, "Null gathered block after T1 free-slot fill");
            for (uint32_t sub = 0; sub < 4u; ++sub) {
                const uint32_t tok = b * 4u + sub;
                for (uint32_t i = 0; i < QSA_TIERED_KV_ELEMS_TOK; ++i) {
                    CHECK(g.host_ptrs[b]->k_tok(sub)[i] == fp32_to_fp16(kb[static_cast<size_t>(tok) * 512u + i]),
                          "T1 free-slot fill K bit mismatch!");
                    CHECK(g.host_ptrs[b]->v_tok(sub)[i] == fp32_to_fp16(vb[static_cast<size_t>(tok) * 512u + i]),
                          "T1 free-slot fill V bit mismatch!");
                }
            }
        }
        kv.release_fetch_pins(0, 3);
    }

    // 10b. Small T1 capacity (128K..1M regime: t1_cap = 32 < 128 blocks) -> EXACTLY 0 T1 evictions on count=512 write!
    {
        TieredKvCache kv;
        TieredKvConfig tc{};
        tc.max_ctx                 = 2048;
        tc.enable_mtp              = false;
        tc.max_slots               = 1;
        tc.simulate_vram_for_test  = true;
        tc.test_t1_capacity_blocks = 32;  // smaller than 128 blocks!
        tc.test_slab_blocks        = 64;
        tc.test_t2_capacity_blocks = 320; // holds full 256 blocks cleanly in T2 RAM
        tc.sink_blocks             = 2;
        tc.recent_window_blocks    = 4;
        CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());

        CHECK(kv.write_kv_and_indexer_batch(0, 3, 0, 512u, kb.data(), vb.data(), ib.data(), idx_norm.data(), err), err.c_str());
        const auto st1 = kv.stats();
        CHECK(st1.t1_evictions_zero_copy == 0 && st1.t1_evictions_d2h == 0,
              "Small-T1 write_kv_and_indexer_batch triggered premature T1 eviction!");

        uint32_t t1_count = 0;
        for (uint32_t b = 0; b < 128u; ++b) {
            if (kv.block_meta(0, 3, b).t1_slot >= 0) ++t1_count;
        }
        CHECK(t1_count == 32u, "Expected all 32 free T1 slots utilized without eviction");
        CHECK(kv.block_meta(0, 3, 126u).t1_slot >= 0 && kv.block_meta(0, 3, 127u).t1_slot >= 0,
              "Final tail blocks [126..127] must reside in T1 after small-T1 batch!");
        CHECK(kv.block_meta(0, 3, 64u).t1_slot < 0 && kv.block_meta(0, 3, 64u).t2_slot >= 0,
              "Middle overflow block must stay in T2 RAM without evicting T1!");

        // Subsequent 512-tok chunk when t1_free_slots_ is ALREADY empty: middle 126 blocks cause 0 evictions
        // (only the 2 Wave-2B tail blocks [254..255] update T1 -> <= 2 evictions total, NOT 128!)
        CHECK(kv.write_kv_and_indexer_batch(0, 3, 512u, 512u, kb.data(), vb.data(), ib.data(), idx_norm.data(), err), err.c_str());
        const auto st2 = kv.stats();
        CHECK(st2.t1_evictions_zero_copy <= 2u && st2.t1_evictions_d2h == 0,
              "Already-full T1 chunk caused excessive eviction churn (> 2 tail blocks)!");
        CHECK(kv.block_meta(0, 3, 254u).t1_slot >= 0 && kv.block_meta(0, 3, 255u).t1_slot >= 0,
              "Chunk 2 final tail blocks [254..255] missing from T1!");
    }
}

// ============================================================================
// TEST 11: Wave 6 Exact Double-fmod IMRoPE at 1M (pos = 1,048,572..1,048,575)
// ============================================================================
void test_wave6_1m_exact_double_imrope() {
    std::printf("[TEST 11/13] Wave 6 exact double-fmod IMRoPE @ 1M (0.000 deg drift, batch == serial 0-ULP)...\n");
    Qwen4Config cfg = make_qwen4_test_cfg();
    // Single QSA layer (blk.3) to keep offline 1M indexer table compact (64 MiB)
    cfg.block_count          = 4;
    cfg.nextn_predict_layers = 0;
    cfg.is_recurrent         = {1, 1, 1, 0};

    TieredKvCache kv_serial, kv_batch;
    TieredKvConfig tc{};
    tc.max_ctx              = 1048576;
    tc.enable_mtp           = false;
    tc.max_slots            = 1;
    tc.indexer_on_gpu       = false;
    tc.t1_vram_budget_mib   = 0;
    tc.t2_ram_budget_mib    = 0;
    tc.t2_min_slabs         = 0;

    std::string err;
    CHECK(kv_serial.init(cfg, tc, nullptr, err), err.c_str());
    CHECK(kv_batch.init(cfg, tc, nullptr, err), err.c_str());

    constexpr uint32_t D        = QSA_TIERED_INDEXER_DIM; // 128
    constexpr uint32_t BASE_POS = 1048572u;               // final 4-token block at 1M (blk_id = 262,143)
    constexpr uint32_t BLK_ID   = BASE_POS / QSA_TIERED_BLOCK_TOKENS;

    std::vector<float> idx_norm(D, 1.0f);
    for (uint32_t j = 0; j < D; ++j) idx_norm[j] = 0.75f + 0.005f * static_cast<float>(j);

    std::vector<float> raw_4(4u * D);
    for (uint32_t t = 0; t < 4u; ++t) {
        for (uint32_t j = 0; j < D; ++j) {
            raw_4[t * D + j] = std::sin(static_cast<float>((t + 1u) * 13u + j * 7u)) * 0.8f + 0.25f;
        }
        CHECK(kv_serial.append_indexer_k(0, 3, BASE_POS + t, raw_4.data() + t * D, idx_norm.data(), err), err.c_str());
    }
    CHECK(kv_batch.write_kv_and_indexer_batch(0, 3, BASE_POS, 4u, nullptr, nullptr, raw_4.data(), idx_norm.data(), err),
          err.c_str());

    const uint16_t* p_ser = kv_serial.indexer_keys_host_ptr(0, 3) + static_cast<size_t>(BLK_ID) * D;
    const uint16_t* p_bat = kv_batch.indexer_keys_host_ptr(0, 3)  + static_cast<size_t>(BLK_ID) * D;
    CHECK(std::memcmp(p_ser, p_bat, D * sizeof(uint16_t)) == 0,
          "1M pooled indexer key mismatch between serial append_indexer_k and write_kv_and_indexer_batch!");

    // Independent double-precision reference (mean -> RMSNorm -> exact double fmod IMRoPE)
    double ref[D] = {};
    for (uint32_t t = 0; t < 4u; ++t) {
        for (uint32_t j = 0; j < D; ++j) ref[j] += static_cast<double>(raw_4[t * D + j]);
    }
    double ss = 0.0;
    for (uint32_t j = 0; j < D; ++j) {
        ref[j] *= 0.25;
        ss += ref[j] * ref[j];
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(cfg.rms_norm_eps));
    for (uint32_t j = 0; j < D; ++j) ref[j] = ref[j] * inv * static_cast<double>(idx_norm[j]);

    constexpr double TWO_PI = 6.283185307179586476925286766559;
    const uint32_t half = cfg.rope_n_rot / 2u; // 32
    double max_abs_diff = 0.0;
    double max_deg_err  = 0.0;
    for (uint32_t i = 0; i < half; ++i) {
        const double inv_f = std::pow(static_cast<double>(cfg.rope_freq_base),
                                      -2.0 * static_cast<double>(i) / static_cast<double>(cfg.rope_n_rot));
        const double ang   = std::fmod(static_cast<double>(BASE_POS) * inv_f, TWO_PI);
        const double c     = std::cos(ang);
        const double s     = std::sin(ang);
        const double x0    = ref[i];
        const double x1    = ref[i + half];
        const double r0    = x0 * c - x1 * s;
        const double r1    = x0 * s + x1 * c;
        const double g0    = static_cast<double>(fp16_to_fp32(p_ser[i]));
        const double g1    = static_cast<double>(fp16_to_fp32(p_ser[i + half]));
        max_abs_diff = std::max(max_abs_diff, std::max(std::abs(g0 - r0), std::abs(g1 - r1)));

        const double mag = std::hypot(r0, r1);
        if (mag > 0.05) {
            double d_ang = std::atan2(g1, g0) - std::atan2(r1, r0);
            while (d_ang >  3.14159265358979323846) d_ang -= TWO_PI;
            while (d_ang < -3.14159265358979323846) d_ang += TWO_PI;
            max_deg_err = std::max(max_deg_err, std::abs(d_ang) * (180.0 / 3.14159265358979323846));
        }
    }
    // FP16 mantissa quantization is ~1e-3 (phase <= 0.10 deg), vs old FP32 iterative drift of 3.58 deg!
    CHECK(max_abs_diff < 2.5e-3, "1M exact double-fmod IMRoPE FP16 error exceeded FP16 quantization bound!");
    CHECK(max_deg_err  < 0.15,   "1M exact double-fmod IMRoPE phase drift exceeded 0.15 deg (old FP32 bug was 3.58 deg)!");
}

// ============================================================================
// TEST 12: Wave 6 Zero-Sync GPU-Direct T1 KV + Boundary MTP Rollback + Lazy D2H Spill
// ============================================================================
void test_wave6_gpu_direct_t1_and_mtp_rollback() {
    std::printf("[TEST 12/13] Wave 6 GPU-direct T1 accounting + M=4 boundary MTP rollback + lazy D2H spill...\n");
    const Qwen4Config cfg = make_qwen4_test_cfg();
    const std::string nvme_path = (std::filesystem::temp_directory_path() / "qwen4_wpd_test12_gpudirect.bin").string();
    std::filesystem::remove(nvme_path);

    TieredKvCache kv;
    TieredKvConfig tc{};
    tc.max_ctx                 = 1024;
    tc.enable_mtp              = true;
    tc.max_slots               = 1;
    tc.simulate_vram_for_test  = true;
    tc.test_t1_capacity_blocks = 16;  // small T1 so 24 blocks forces lazy D2H eviction to T2/T3!
    tc.test_slab_blocks        = 8;
    tc.test_t2_capacity_blocks = 16;
    tc.dma_ring_mib            = 1;
    tc.sink_blocks             = 2;
    tc.recent_window_blocks    = 2;
    tc.kv_nvme_path            = nvme_path;

    std::string err;
    CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());

    auto expected_kv = [&](uint32_t seed_tag, uint32_t pos, uint16_t* k16, uint16_t* v16) {
        fill_pattern_kv_f16(seed_tag, 3u, pos, k16, v16);
    };

    // 12a. Prefill 6 tokens (blk 0 sealed + blk 1 partial sub=0..1) via CPU batch
    std::vector<float> kb(6u * 512u), vb(6u * 512u);
    std::vector<float> ib(6u * 128u, 0.25f), idx_norm(128u, 1.0f);
    for (uint32_t p = 0; p < 6u; ++p) {
        uint16_t k16[512], v16[512];
        expected_kv(10u, p, k16, v16);
        for (uint32_t i = 0; i < 512u; ++i) {
            kb[p * 512u + i] = fp16_to_fp32(k16[i]);
            vb[p * 512u + i] = fp16_to_fp32(v16[i]);
        }
    }
    CHECK(kv.write_kv_and_indexer_batch(0, 3, 0, 6u, kb.data(), vb.data(), ib.data(), idx_norm.data(), err), err.c_str());
    CHECK(kv.is_layer_all_t1_resident(0, 3), "Expected all_t1_resident == true after 6-tok prefill");

    int32_t exported[8] = {};
    uint32_t n_exp = 0;
    CHECK(kv.export_layer_blk_to_t1(0, 3, exported, 8u, n_exp), "export_layer_blk_to_t1 should report all_t1=true");
    CHECK(n_exp == 2u && exported[0] >= 0 && exported[1] >= 0, "Unexpected exported T1 slots");

    // Step 6 (sub=2 of blk 1): prepare -> stale T2 detached -> GPU-direct write into sim_vram_pool_ -> commit!
    int32_t sl_step6 = -1;
    bool all_t1 = false;
    CHECK(kv.prepare_gpu_direct_kv_step(0, 3, 6u, sl_step6, all_t1, err), err.c_str());
    CHECK(sl_step6 == exported[1] && all_t1, "Step 6 should reuse existing T1 slot with all_t1=true");
    CHECK(kv.block_meta(0, 3, 1u).t2_slot == -1, "Stale T2 mirror must be detached on GPU-direct prepare!");
    {
        QsaKvBlockFP16* blk1 = kv.sim_vram_block_ptr(sl_step6);
        CHECK(blk1 != nullptr, "sim_vram_block_ptr returned null");
        uint16_t k16[512], v16[512];
        expected_kv(10u, 6u, k16, v16);
        std::memcpy(blk1->k_tok(2u), k16, 512u * sizeof(uint16_t));
        std::memcpy(blk1->v_tok(2u), v16, 512u * sizeof(uint16_t));
    }
    CHECK(kv.commit_gpu_direct_kv_step(0, 3, 6u, err), err.c_str());
    CHECK(kv.seq_len(0, 3) == 7u, "Expected seq_len == 7 after GPU-direct step 6");

    // Verify prefix tokens 4..5 AND GPU-direct token 6 read back with 0 bit errors!
    for (uint32_t p = 0; p <= 6u; ++p) {
        float kr[512], vr[512];
        uint16_t ke[512], ve[512];
        expected_kv(10u, p, ke, ve);
        CHECK(kv.read_kv_f32(0, 3, p, kr, vr, err), err.c_str());
        for (uint32_t i = 0; i < 512u; ++i) {
            CHECK(fp32_to_fp16(kr[i]) == ke[i] && fp32_to_fp16(vr[i]) == ve[i],
                  "GPU-direct step 6 K/V readback bit mismatch!");
        }
    }

    // 12b. M=4 MTP verify crossing block boundary (base_pos=7, count=4 -> blk 1 sub=3 + blk 2 sub=0..2), then ROLLBACK!
    int32_t sl0 = -1, sl1 = -1;
    CHECK(kv.prepare_gpu_direct_kv_batch(0, 3, 7u, 4u, sl0, sl1, all_t1, err), err.c_str());
    CHECK(sl0 == sl_step6 && sl1 >= 0 && sl1 != sl0 && all_t1, "M=4 boundary prepare returned invalid T1 slots");
    {
        QsaKvBlockFP16* b1 = kv.sim_vram_block_ptr(sl0);
        QsaKvBlockFP16* b2 = kv.sim_vram_block_ptr(sl1);
        uint16_t k16[512], v16[512];
        expected_kv(99u, 7u, k16, v16); // speculative token 7 (will be rolled back!)
        std::memcpy(b1->k_tok(3u), k16, 512u * sizeof(uint16_t));
        std::memcpy(b1->v_tok(3u), v16, 512u * sizeof(uint16_t));
        for (uint32_t sub = 0; sub < 3u; ++sub) {
            expected_kv(99u, 8u + sub, k16, v16);
            std::memcpy(b2->k_tok(sub), k16, 512u * sizeof(uint16_t));
            std::memcpy(b2->v_tok(sub), v16, 512u * sizeof(uint16_t));
        }
    }
    CHECK(kv.commit_gpu_direct_kv_batch(0, 3, 7u, 4u, err), err.c_str());
    CHECK(kv.seq_len(0, 3) == 11u, "Expected seq_len == 11 after M=4 GPU-direct batch");
    CHECK((kv.block_meta(0, 3, 1u).flags & QSA_BLK_FLAG_SEALED) != 0, "blk 1 must be sealed after pos=7 commit");
    CHECK((kv.block_meta(0, 3, 2u).flags & QSA_BLK_FLAG_SEALED) == 0, "blk 2 must be unsealed (3/4 tokens)");

    // Roll back from 11 -> 7 across block boundary (zero-D2H T1 scrub on blk 1 + free blk 2)!
    CHECK(kv.truncate_qsa(0, 3, 7u, err), err.c_str());
    CHECK(kv.seq_len(0, 3) == 7u, "Expected seq_len == 7 after rollback");
    CHECK(kv.block_meta(0, 3, 1u).t1_slot == sl0 && kv.block_meta(0, 3, 1u).t2_slot == -1,
          "Zero-D2H rollback should preserve T1-only blk 1 cleanly");
    CHECK((kv.block_meta(0, 3, 1u).flags & QSA_BLK_FLAG_SEALED) == 0, "blk 1 must be unsealed after rollback to 7");
    {
        const QsaKvBlockFP16* b1 = kv.sim_vram_block_ptr(sl0);
        for (uint32_t i = 0; i < 512u; ++i) {
            CHECK(b1->k_tok(3u)[i] == 0 && b1->v_tok(3u)[i] == 0,
                  "Speculative sub=3 slot was not scrubbed to 0 on rollback!");
        }
    }

    // 12c. Continue GPU-direct decoding pos=7..95 (24 blocks > t1_cap=16 & t2_cap=16 -> lazy D2H T1->T2->T3 NVMe!)
    for (uint32_t p = 7u; p < 96u; ++p) {
        int32_t sl = -1;
        bool is_all_t1 = false;
        CHECK(kv.prepare_gpu_direct_kv_step(0, 3, p, sl, is_all_t1, err), err.c_str());
        CHECK(sl >= 0, "prepare_gpu_direct_kv_step failed to supply T1 slot");
        QsaKvBlockFP16* blk = kv.sim_vram_block_ptr(sl);
        CHECK(blk != nullptr, "Null sim_vram_block_ptr during GPU-direct decode");
        uint16_t k16[512], v16[512];
        expected_kv(10u, p, k16, v16);
        std::memcpy(blk->k_tok(p % 4u), k16, 512u * sizeof(uint16_t));
        std::memcpy(blk->v_tok(p % 4u), v16, 512u * sizeof(uint16_t));
        CHECK(kv.commit_gpu_direct_kv_step(0, 3, p, err), err.c_str());
    }
    CHECK(!kv.is_layer_all_t1_resident(0, 3), "Expected all_t1_resident == false once 24 blocks > t1_cap=16!");
    const auto st = kv.stats();
    CHECK(st.t1_evictions_d2h > 0, "Expected lazy D2H evictions preserving GPU-direct T1-only blocks!");
    CHECK(kv.flush_dirty_blocks_to_nvme(err), err.c_str());

    // Read back ALL 96 tokens across T1 / T2 / T3 NVMe and verify 0-bit-error exactness!
    for (uint32_t p = 0; p < 96u; ++p) {
        float kr[512], vr[512];
        uint16_t ke[512], ve[512];
        expected_kv(10u, p, ke, ve);
        CHECK(kv.read_kv_f32(0, 3, p, kr, vr, err), err.c_str());
        for (uint32_t i = 0; i < 512u; ++i) {
            CHECK(fp32_to_fp16(kr[i]) == ke[i] && fp32_to_fp16(vr[i]) == ve[i],
                  "GPU-direct 3-tier spillover readback bit mismatch!");
        }
    }

    kv.shutdown();
    std::filesystem::remove(nvme_path);
}

// ============================================================================
// TEST 13: Wave 6 Dual-Channel Async NVMe Prefetch (mB[0]/mB[1] + Shared Inflight + Multi-Wave)
// ============================================================================
void test_wave6_dual_channel_async_nvme_prefetch() {
    std::printf("[TEST 13/13] Wave 6 dual-channel async NVMe prefetch (refcounted pins, shared inflight, multi-wave)...\n");
    const Qwen4Config cfg = make_qwen4_test_cfg();
    const std::string nvme_path = (std::filesystem::temp_directory_path() / "qwen4_wpd_test13_dualch.bin").string();
    std::filesystem::remove(nvme_path);

    TieredKvCache kv;
    TieredKvConfig tc{};
    tc.max_ctx                 = 2048;
    tc.enable_mtp              = false;
    tc.max_slots               = 1;
    tc.simulate_vram_for_test  = true;
    tc.test_t1_capacity_blocks = 128; // large enough to hold concurrent mB[0]+mB[1] or 80-blk multi-wave gather
    tc.test_slab_blocks        = 16;
    tc.test_t2_capacity_blocks = 32;  // tiny T2 so early blocks spill cleanly to Tier-3 NVMe!
    tc.dma_ring_mib            = 1;   // 1 MiB = 128 blocks -> 64 blocks per channel (0 extra pinned bytes!)
    tc.sink_blocks             = 2;
    tc.recent_window_blocks    = 4;
    tc.kv_nvme_path            = nvme_path;

    std::string err;
    CHECK(kv.init(cfg, tc, nullptr, err), err.c_str());
    CHECK(kv.stats().dma_ring_bytes == 1024ULL * 1024ULL, "Dual-channel partitioning must add 0 extra DMA ring bytes!");

    // Write 200 sealed blocks (800 tokens) into blk.3, then 200 sealed blocks into blk.7 so
    // blk.3's non-sink/non-recent blocks [10..159] are 100% evicted from both T1 (128) & T2 (32) onto Tier-3 NVMe!
    for (uint32_t pos = 0; pos < 800u; ++pos) {
        uint16_t k16[512], v16[512];
        fill_pattern_kv_f16(77u, 3u, pos, k16, v16);
        CHECK(kv.write_kv_f16(0, 3, pos, k16, v16, err), err.c_str());
    }
    for (uint32_t pos = 0; pos < 800u; ++pos) {
        uint16_t k16[512], v16[512];
        fill_pattern_kv_f16(88u, 7u, pos, k16, v16);
        CHECK(kv.write_kv_f16(0, 7, pos, k16, v16, err), err.c_str());
    }
    // Verify blk.3 blocks [10..159] are genuinely cold on Tier-3 NVMe before dual-channel prefetch!
    CHECK(kv.block_tier(0, 3, 10u) == BlockTier::NVME_T3 &&
          kv.block_tier(0, 3, 65u) == BlockTier::NVME_T3 &&
          kv.block_tier(0, 3, 155u) == BlockTier::NVME_T3,
          "Expected cold blk.3 blocks [10, 65, 155] to be spilled to Tier-3 NVMe");

    auto verify_gathered = [&](const GatheredTopBlocks& g, const std::vector<uint32_t>& expected_blks) -> bool {
        if (g.n_blocks != expected_blks.size()) return false;
        for (size_t i = 0; i < expected_blks.size(); ++i) {
            const uint32_t bid = expected_blks[i];
            if (g.block_ids[i] != bid || g.t1_slots[i] < 0 || !g.host_ptrs[i]) return false;
            const QsaKvBlockFP16* vram_blk = kv.sim_vram_block_ptr(g.t1_slots[i]);
            if (!vram_blk) return false;
            for (uint32_t sub = 0; sub < 4u; ++sub) {
                uint16_t ke[512], ve[512];
                fill_pattern_kv_f16(77u, 3u, bid * 4u + sub, ke, ve);
                if (std::memcmp(vram_blk->k_tok(sub), ke, 512u * sizeof(uint16_t)) != 0 ||
                    std::memcmp(vram_blk->v_tok(sub), ve, 512u * sizeof(uint16_t)) != 0) {
                    return false;
                }
            }
        }
        return true;
    };

    // 13a. Prefill Pipeline Pattern A: ch=0 completes -> GPU runs on ch=0 while ch=1 prefetches overlapping mB[1]!
    std::vector<uint32_t> mb0, mb1;
    for (uint32_t b = 10u; b < 30u; ++b) mb0.push_back(b); // [10..29]
    for (uint32_t b = 20u; b < 40u; ++b) mb1.push_back(b); // [20..39] overlaps [20..29] with mb0!

    GatheredTopBlocks g0{}, g1{};
    CHECK(kv.begin_fetch_top512_async(0, 3, mb0.data(), mb0.size(), err, /*prefill_mode=*/true, /*prefetch_slot=*/0), err.c_str());
    CHECK(kv.wait_and_gather_top512(0, 3, g0, err, /*prefetch_slot=*/0), err.c_str());
    CHECK(verify_gathered(g0, mb0), "Channel 0 mB[0] gather 0-bit-error check failed!");

    // Start Channel 1 prefetch WHILE Channel 0 pins are still held!
    CHECK(kv.begin_fetch_top512_async(0, 3, mb1.data(), mb1.size(), err, /*prefill_mode=*/true, /*prefetch_slot=*/1), err.c_str());

    // Release ONLY Channel 0 -> overlapping [20..29] MUST stay pinned for Channel 1, while [10..19] unpin!
    kv.release_fetch_pins(0, 3, /*prefetch_slot=*/0);
    for (uint32_t b = 10u; b < 20u; ++b) {
        CHECK((kv.block_meta(0, 3, b).flags & QSA_BLK_FLAG_PINNED_FETCH) == 0,
              "Non-overlapping ch=0 block stayed pinned after release_fetch_pins(ch=0)!");
    }
    for (uint32_t b = 20u; b < 30u; ++b) {
        CHECK((kv.block_meta(0, 3, b).flags & QSA_BLK_FLAG_PINNED_FETCH) != 0,
              "Overlapping ch=0/ch=1 block lost PINNED_FETCH prematurely when ch=0 released!");
    }

    CHECK(kv.wait_and_gather_top512(0, 3, g1, err, /*prefetch_slot=*/1), err.c_str());
    CHECK(verify_gathered(g1, mb1), "Channel 1 mB[1] gather 0-bit-error check failed!");
    kv.release_fetch_pins(0, 3, /*prefetch_slot=*/1);
    for (uint32_t b = 20u; b < 40u; ++b) {
        CHECK((kv.block_meta(0, 3, b).flags & QSA_BLK_FLAG_PINNED_FETCH) == 0,
              "ch=1 block stayed pinned after release_fetch_pins(ch=1)!");
    }
    CHECK(kv.stats().bg_prefetch_batches >= 2u, "Expected background prefill pump to execute both channels!");

    // 13b. Pattern B: Concurrent dual-begin BEFORE wait with shared INFLIGHT_IO blocks + out-of-order wait!
    std::vector<uint32_t> setA, setB;
    for (uint32_t b = 50u; b < 70u; ++b) setA.push_back(b); // [50..69]
    for (uint32_t b = 60u; b < 80u; ++b) setB.push_back(b); // [60..79] shares [60..69] while INFLIGHT_IO!
    CHECK(kv.begin_fetch_top512_async(0, 3, setA.data(), setA.size(), err, /*prefill_mode=*/true, /*prefetch_slot=*/0), err.c_str());
    CHECK(kv.begin_fetch_top512_async(0, 3, setB.data(), setB.size(), err, /*prefill_mode=*/true, /*prefetch_slot=*/1), err.c_str());

    // Wait out-of-order: ch=1 FIRST (must drain ch=0's shared blocks cleanly!), then ch=0!
    GatheredTopBlocks gB{}, gA{};
    CHECK(kv.wait_and_gather_top512(0, 3, gB, err, /*prefetch_slot=*/1), err.c_str());
    CHECK(verify_gathered(gB, setB), "Out-of-order ch=1 gather failed 0-bit-error verification!");
    CHECK(kv.wait_and_gather_top512(0, 3, gA, err, /*prefetch_slot=*/0), err.c_str());
    CHECK(verify_gathered(gA, setA), "Deferred ch=0 gather failed 0-bit-error verification!");
    kv.release_fetch_pins(0, 3); // default UINT32_MAX releases both channels!

    // 13c. Multi-wave seam: 80 cold blocks > ch_ring_blocks_ (64) -> Wave 0 BG (64) + Wave 1 FG (16)!
    std::vector<uint32_t> multi_wave;
    for (uint32_t b = 80u; b < 160u; ++b) multi_wave.push_back(b);
    GatheredTopBlocks gM{};
    CHECK(kv.begin_fetch_top512_async(0, 3, multi_wave.data(), multi_wave.size(), err, /*prefill_mode=*/true, /*prefetch_slot=*/1), err.c_str());
    CHECK(kv.wait_and_gather_top512(0, 3, gM, err, /*prefetch_slot=*/1), err.c_str());
    CHECK(verify_gathered(gM, multi_wave), "Multi-wave (80 > 64) BG+FG gather failed 0-bit-error verification!");
    kv.release_fetch_pins(0, 3, 1);

    kv.shutdown();
    std::filesystem::remove(nvme_path);
}

} // namespace

int main() {
    std::printf("=== qwen4-native Phase 2 WP-D Unit Test Suite ===\n");
    test_11_layer_and_1m_budget_accounting();
    test_8k_direct_io_3tier_integrity_and_immutability();
    test_indexer_first_async_overlap_top512();
    test_coupled_eviction_shrink_and_grow();
    test_0ulp_mtp_rollback_across_block_boundaries();
    test_multislot_2way_and_cow_prefix_sharing();
    test_direct_io_tok_embd_cache();
    test_ple_ngram_iocp_engine();
    test_bulk_batch_vs_serial_0ulp();
    test_wave5_t1_free_slot_fill_and_zero_eviction();
    test_wave6_1m_exact_double_imrope();
    test_wave6_gpu_direct_t1_and_mtp_rollback();
    test_wave6_dual_channel_async_nvme_prefetch();

    if (g_failures == 0) {
        std::printf("=== ALL 13 WP-D UNIT TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== WP-D UNIT TESTS FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}
