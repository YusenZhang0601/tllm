// Standalone zero-dependency C++20 unit test suite for WP-C:
//   - Gather-Free AVX2/FMA .q4pack v2 SoA + raw GGML microkernels (all 6 routed IQ formats + Q4_K + Q8_0)
//   - Bit-identical M=1..4 batching (0 ULP vs serial M=1)
//   - Persistent 14T (6P+8E) 2.2:1 asymmetric pool + 20T compute mode + 2-barrier fused execution
//   - Lock-free Mapped Doorbell (< 4 MiB pinned cap) + M=4 expert deduplication + 100-run A/A 0-diff
//   - Zero-duplication freq/bytes Expert Placement Planner (10,240 experts == 11,548 MiB, 0 dup bytes)
//     + Clean/Gaming live headroom + Red-Team #42 Guardrail #2 Coupled KV Eviction Callback
//   - Optional --cpu-vnni (DEFAULT OFF) explicit opt-in verification

#include "qwen4/het_pool.h"
#include "qwen4/ops_cpu_avx2.h"
#include "qwen4/quant.h"
#include "qwen4/quant_tables.h"
#include "qwen4/types.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

using namespace qwen4;
using namespace qwen4::cpu_avx2;
using namespace qwen4::het;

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
        std::fprintf(stderr, "  [FAIL] %s:%d: %s (got %.9g vs expected %.9g, diff=%.3g, tol=%.3g)\n", \
                     __FILE__, __LINE__, (msg), _va, _vb, std::abs(_va - _vb), static_cast<double>(tol)); \
        ++g_failures; \
        return; \
    } \
} while (0)

// Deterministic valid packed GGML rows generator (clean FP16 d/dmin, zero NaN/Inf)
std::vector<uint8_t> make_synthetic_ggml_matrix(GGMLType t, int64_t K, int64_t N, uint32_t seed) {
    const size_t row_bytes = ggml_row_nbytes(t, K);
    const auto tr = ggml_type_traits(t);
    const size_t nblk = static_cast<size_t>(K / tr.block_size);
    std::vector<uint8_t> raw(static_cast<size_t>(N) * row_bytes, 0);

    for (int64_t r = 0; r < N; ++r) {
        uint8_t* ptr = raw.data() + static_cast<size_t>(r) * row_bytes;
        for (size_t i = 0; i < row_bytes; ++i) {
            ptr[i] = static_cast<uint8_t>((i * 73u + static_cast<size_t>(r) * 41u + seed * 17u + 13u) & 0xFFu);
        }
        // Realistic LLM per-block FP16 scales matching each format's grid/scale multiplier
        // (IQ3_S/IQ3_XXS/IQ2_* have scale*grid ~ 80..200 -> d ~ 4e-4..5e-4 yields realistic weights in [-0.25, +0.25])
        float base_d = 0.002f;
        if (t == GGMLType::IQ3_S || t == GGMLType::IQ3_XXS) base_d = 0.0004f;
        else if (t == GGMLType::IQ2_S || t == GGMLType::IQ2_XS || t == GGMLType::IQ2_XXS) base_d = 0.0005f;
        else if (t == GGMLType::IQ1_M) base_d = 0.002f;
        else if (t == GGMLType::Q4_K)  base_d = 0.0002f;
        else if (t == GGMLType::Q8_0)  base_d = 0.0005f;
        const float d_val    = base_d * static_cast<float>((r % 5) + 1);
        const float dmin_val = base_d * 0.5f * static_cast<float>((r % 3) + 1);
        const uint16_t d_fp16    = fp32_to_fp16(d_val);
        const uint16_t dmin_fp16 = fp32_to_fp16(dmin_val);

        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* bp = ptr + b * tr.type_size;
            if (t == GGMLType::Q6_K) {
                std::memcpy(bp + offsetof(BlockQ6_K, d), &d_fp16, 2);
            } else if (t == GGMLType::IQ1_M) {
                auto* blk = reinterpret_cast<BlockIQ1_M*>(bp);
                blk->scales[1] = static_cast<uint8_t>((blk->scales[1] & 0x0Fu) | ((d_fp16 & 0x000Fu) << 4));
                blk->scales[3] = static_cast<uint8_t>((blk->scales[3] & 0x0Fu) | ((d_fp16 & 0x00F0u)));
                blk->scales[5] = static_cast<uint8_t>((blk->scales[5] & 0x0Fu) | ((d_fp16 & 0x0F00u) >> 4));
                blk->scales[7] = static_cast<uint8_t>((blk->scales[7] & 0x0Fu) | ((d_fp16 & 0xF000u) >> 8));
            } else {
                std::memcpy(bp, &d_fp16, 2);
                if (t == GGMLType::Q4_K || t == GGMLType::Q5_K) {
                    std::memcpy(bp + 2, &dmin_fp16, 2);
                }
            }
        }
    }
    return raw;
}

std::vector<float> make_synthetic_x(int64_t K, uint32_t seed) {
    std::vector<float> x(static_cast<size_t>(K));
    for (int64_t i = 0; i < K; ++i) {
        x[static_cast<size_t>(i)] =
            0.25f * std::sin(static_cast<float>(i + 1) * 0.137f + static_cast<float>(seed) * 0.71f) +
            0.08f * std::cos(static_cast<float>(i * 3 + seed) * 0.053f);
    }
    return x;
}

// ---------------------------------------------------------------------------
// TEST 1: .q4pack v2 SoA Strip Packing 0-ULP Bijection & 128 B Alignment
// ---------------------------------------------------------------------------
void test_soa_pack_unpack_bijection() {
    std::printf("[TEST 1/7] .q4pack v2 SoA strip 0-ULP bijection & 128 B alignment...\n");
    // Verify branchless popcount ksigns_iq2xs matches lut::ksigns_iq2xs[0..127] bit-for-bit
    for (uint32_t i = 0; i < 128; ++i) {
        uint32_t pop = 0;
        for (uint32_t b = 0; b < 7; ++b) pop += (i >> b) & 1u;
        const uint8_t computed = static_cast<uint8_t>(i | ((pop & 1u) << 7));
        CHECK(computed == lut::ksigns_iq2xs[i], "popcount ksigns_iq2xs mismatch");
    }

    const GGMLType types[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M,
        GGMLType::Q4_K, GGMLType::Q8_0
    };
    const int64_t K = 512; // 2 superblocks (matches down_exps; also even nb -> 128B-aligned d_plane!)
    for (GGMLType t : types) {
        const size_t row_b   = ggml_row_nbytes(t, K);
        const size_t strip_b = soa_strip_bytes(t, K);
        CHECK(strip_b == 32u * row_b, "SoA strip_bytes != 32 * row_bytes (unexpected bloat!)");
        CHECK((soa_d_plane_bytes(t, K) % 128u) == 0u, "SoA d_plane not 128 B aligned");
        CHECK((soa_body_block_bytes(t) % 128u) == 0u, "SoA body_block not 128 B aligned");
        CHECK((strip_b % 128u) == 0u, "SoA strip not 128 B aligned");

        const auto raw = make_synthetic_ggml_matrix(t, K, 32, static_cast<uint32_t>(t));
        std::vector<uint8_t> packed(strip_b, 0xAAu);
        std::vector<uint8_t> unpacked(raw.size(), 0x55u);
        CHECK(pack_ggml_strip32_to_soa(t, raw.data(), packed.data(), K), "pack_ggml_strip32_to_soa failed");
        CHECK(unpack_soa_strip32_to_ggml(t, packed.data(), unpacked.data(), K), "unpack_soa_strip32_to_ggml failed");
        CHECK(std::memcmp(raw.data(), unpacked.data(), raw.size()) == 0,
              "SoA roundtrip memcmp != 0 (lossy repack!)");
    }

    // Odd-nb (BUG-P2-8 regression): verify align128(nb * 64u) matches q4pack.cpp for nb = 1 (K=256 / Q8_0 K=32)
    for (GGMLType t : types) {
        const auto tr = ggml_type_traits(t);
        const int64_t K_odd = static_cast<int64_t>(tr.block_size); // nb == 1 (odd!)
        const size_t dp_b   = soa_d_plane_bytes(t, K_odd);
        const size_t sb     = soa_strip_bytes(t, K_odd);
        CHECK((dp_b % 128u) == 0u, "Odd-nb d_plane not 128 B aligned");
        CHECK((sb % 128u) == 0u,   "Odd-nb strip not 128 B aligned");
        if (soa_has_d_plane(t)) {
            CHECK(dp_b == 128u, "Odd nb=1 d_plane_bytes must be align128(64) == 128 B");
        }
        const auto raw_odd = make_synthetic_ggml_matrix(t, K_odd, 32, static_cast<uint32_t>(t) + 55u);
        std::vector<uint8_t> packed_odd(sb, 0xCCu);
        std::vector<uint8_t> unpacked_odd(raw_odd.size(), 0x33u);
        CHECK(pack_ggml_strip32_to_soa(t, raw_odd.data(), packed_odd.data(), K_odd), "Odd-nb pack failed");
        CHECK(unpack_soa_strip32_to_ggml(t, packed_odd.data(), unpacked_odd.data(), K_odd), "Odd-nb unpack failed");
        CHECK(std::memcmp(raw_odd.data(), unpacked_odd.data(), raw_odd.size()) == 0, "Odd-nb SoA roundtrip memcmp != 0");

        const auto x_odd = make_synthetic_x(K_odd, 411u);
        const float* xp[1] = {x_odd.data()};
        float y_odd[32] = {};
        float* yp[1] = {y_odd};
        gemm_strip32_soa_f32(t, packed_odd.data(), xp, yp, 1, K_odd);
        const size_t rb_odd = ggml_row_nbytes(t, K_odd);
        for (int r = 0; r < 32; ++r) {
            const float ref = vec_dot_row_f32(t, raw_odd.data() + static_cast<size_t>(r) * rb_odd, x_odd.data(), K_odd);
            CHECK_NEAR(y_odd[r], ref, 1e-6, "Odd-nb=1 SoA GEMM parity failed");
        }
        // Also check VNNI path on odd nb=1!
        std::vector<QuantX32> qx_odd(static_cast<size_t>(K_odd / 32));
        quantize_x_per32_i8(x_odd.data(), K_odd, qx_odd.data());
        const QuantX32* qxp[1] = {qx_odd.data()};
        float y_odd_v[32] = {};
        float* ypv[1] = {y_odd_v};
        gemm_strip32_soa_vnni(t, packed_odd.data(), qxp, xp, ypv, 1, K_odd);
        for (int r = 0; r < 32; ++r) {
            CHECK(std::isfinite(y_odd_v[r]), "Odd-nb=1 VNNI non-finite output");
        }
    }
}

// ---------------------------------------------------------------------------
// TEST 2: Gather-Free AVX2/FMA SoA + GGML Parity vs Phase 1 vec_dot_row_f32 (< 1e-6)
// ---------------------------------------------------------------------------
void test_avx2_soa_parity_vs_phase1() {
    std::printf("[TEST 2/7] AVX2/FMA SoA & GGML parity vs Phase 1 FP32 vec_dot (< 1e-6)...\n");
    const GGMLType types[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M,
        GGMLType::Q4_K, GGMLType::Q8_0
    };
    const int64_t K = 2048; // Real routed gate/up K dimension!
    const auto x = make_synthetic_x(K, 101);
    const float* x_ptrs[1] = {x.data()};

    for (GGMLType t : types) {
        const auto raw = make_synthetic_ggml_matrix(t, K, 32, static_cast<uint32_t>(t) + 7u);
        const size_t row_b = ggml_row_nbytes(t, K);
        std::vector<uint8_t> soa(soa_strip_bytes(t, K));
        CHECK(pack_ggml_strip32_to_soa(t, raw.data(), soa.data(), K), "pack failed");

        float y_soa[32] = {};
        float y_ggml[32] = {};
        float* yp_soa[1]  = {y_soa};
        float* yp_ggml[1] = {y_ggml};

        gemm_strip32_soa_f32(t, soa.data(), x_ptrs, yp_soa, 1, K);
        gemm_rows_ggml_f32(t, raw.data(), x_ptrs, yp_ggml, 1, K, 0, 32);

        double max_err_soa  = 0.0;
        double max_err_ggml = 0.0;
        for (int r = 0; r < 32; ++r) {
            const float ref = vec_dot_row_f32(t, raw.data() + static_cast<size_t>(r) * row_b, x.data(), K);
            const double es = std::abs(static_cast<double>(y_soa[r])  - static_cast<double>(ref));
            const double eg = std::abs(static_cast<double>(y_ggml[r]) - static_cast<double>(ref));
            max_err_soa  = std::max(max_err_soa,  es);
            max_err_ggml = std::max(max_err_ggml, eg);
            CHECK_NEAR(y_soa[r],  ref, 1e-6, (std::string("SoA parity failed for ")  + ggml_type_traits(t).name).c_str());
            CHECK_NEAR(y_ggml[r], ref, 1e-6, (std::string("GGML parity failed for ") + ggml_type_traits(t).name).c_str());
        }
        std::printf("    %-8s K=%lld: max_abs_err(SoA)=%.3e, max_abs_err(GGML)=%.3e\n",
                    ggml_type_traits(t).name, static_cast<long long>(K), max_err_soa, max_err_ggml);
    }
}

// ---------------------------------------------------------------------------
// TEST 3: Batched M=1..4 Strictly BIT-IDENTICAL (0 ULP) to Serial M=1
// ---------------------------------------------------------------------------
void test_batched_m1_to_m4_bit_identical() {
    std::printf("[TEST 3/7] Batched M=2,3,4 bit-identical (0 ULP, memcmp==0) to serial M=1...\n");
    const GGMLType iq_types[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M
    };
    const int64_t K = 512;
    std::vector<float> xs[4];
    const float* x_all[4];
    for (int m = 0; m < 4; ++m) {
        xs[m] = make_synthetic_x(K, 200u + static_cast<uint32_t>(m) * 31u);
        x_all[m] = xs[m].data();
    }

    for (GGMLType t : iq_types) {
        const auto raw = make_synthetic_ggml_matrix(t, K, 32, static_cast<uint32_t>(t) + 99u);
        std::vector<uint8_t> soa(soa_strip_bytes(t, K));
        CHECK(pack_ggml_strip32_to_soa(t, raw.data(), soa.data(), K), "pack failed");

        // Serial M=1 reference (both SoA and GGML)
        float ref_soa[4][32] = {};
        float ref_ggml[4][32] = {};
        for (int m = 0; m < 4; ++m) {
            const float* xp[1] = {x_all[m]};
            float* ys[1] = {ref_soa[m]};
            float* yg[1] = {ref_ggml[m]};
            gemm_strip32_soa_f32(t, soa.data(), xp, ys, 1, K);
            gemm_rows_ggml_f32(t, raw.data(), xp, yg, 1, K, 0, 32);
        }

        // Batched M=2, 3, 4 MUST be strictly bit-identical (memcmp == 0)!
        for (int M = 2; M <= 4; ++M) {
            float bat_soa[4][32] = {};
            float bat_ggml[4][32] = {};
            float* ys[4] = {bat_soa[0],  bat_soa[1],  bat_soa[2],  bat_soa[3]};
            float* yg[4] = {bat_ggml[0], bat_ggml[1], bat_ggml[2], bat_ggml[3]};
            gemm_strip32_soa_f32(t, soa.data(), x_all, ys, M, K);
            gemm_rows_ggml_f32(t, raw.data(), x_all, yg, M, K, 0, 32);
            for (int m = 0; m < M; ++m) {
                CHECK(std::memcmp(bat_soa[m], ref_soa[m], sizeof(ref_soa[m])) == 0,
                      "SoA batched M=2..4 not bit-identical to serial M=1!");
                CHECK(std::memcmp(bat_ggml[m], ref_ggml[m], sizeof(ref_ggml[m])) == 0,
                      "GGML batched M=2..4 not bit-identical to serial M=1!");
            }
        }
    }

    // Also verify single-expert fused L1d cold_expert_ffn_single M=4 == serial M=1 (bit-identical!)
    const int64_t n_embd = 512, n_ff = 256;
    const auto wg_raw = make_synthetic_ggml_matrix(GGMLType::IQ2_S, n_embd, n_ff,   11);
    const auto wu_raw = make_synthetic_ggml_matrix(GGMLType::IQ2_S, n_embd, n_ff,   22);
    const auto wd_raw = make_synthetic_ggml_matrix(GGMLType::IQ3_S, n_ff,   n_embd, 33);
    std::vector<uint8_t> wg_soa(soa_matrix_bytes(GGMLType::IQ2_S, n_embd, n_ff));
    std::vector<uint8_t> wu_soa(soa_matrix_bytes(GGMLType::IQ2_S, n_embd, n_ff));
    std::vector<uint8_t> wd_soa(soa_matrix_bytes(GGMLType::IQ3_S, n_ff,   n_embd));
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ2_S, wg_raw.data(), wg_soa.data(), n_embd, n_ff), "pack gate");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ2_S, wu_raw.data(), wu_soa.data(), n_embd, n_ff), "pack up");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, wd_raw.data(), wd_soa.data(), n_ff, n_embd), "pack down");

    std::vector<float> y_ser[4], y_bat[4];
    float* yb_ptrs[4];
    for (int m = 0; m < 4; ++m) {
        y_ser[m].assign(n_embd, 0.0f);
        y_bat[m].assign(n_embd, 0.0f);
        yb_ptrs[m] = y_bat[m].data();
        const float* xp[1] = {x_all[m]};
        float* yp[1] = {y_ser[m].data()};
        cold_expert_ffn_single(GGMLType::IQ2_S, wg_soa.data(), GGMLType::IQ2_S, wu_soa.data(),
                               GGMLType::IQ3_S, wd_soa.data(), true, xp, yp, 1, n_embd, n_ff);
    }
    cold_expert_ffn_single(GGMLType::IQ2_S, wg_soa.data(), GGMLType::IQ2_S, wu_soa.data(),
                           GGMLType::IQ3_S, wd_soa.data(), true, x_all, yb_ptrs, 4, n_embd, n_ff);
    for (int m = 0; m < 4; ++m) {
        CHECK(std::memcmp(y_bat[m].data(), y_ser[m].data(), static_cast<size_t>(n_embd) * sizeof(float)) == 0,
              "cold_expert_ffn_single M=4 not bit-identical to serial M=1!");
    }
}

// ---------------------------------------------------------------------------
// TEST 4: 14T (6P+8E) 2.2:1 Asymmetric Partition & 2-Barrier Pool + 20T Mode
// ---------------------------------------------------------------------------
void test_14t_asymmetric_partition_and_pool() {
    std::printf("[TEST 4/7] 14T (6P+8E) 2.2:1 asymmetric partition, bubble reduction & 20T mode...\n");
    // Verify exact Tony topology constants: P={0,2,4,6,8,10}, E={12..19}
    const std::array<uint32_t, 6> exp_p = {0, 2, 4, 6, 8, 10};
    const std::array<uint32_t, 8> exp_e = {12, 13, 14, 15, 16, 17, 18, 19};
    CHECK(TONY_P_CORE_CPUS == exp_p, "P-core logical CPU list mismatch");
    CHECK(TONY_E_CORE_CPUS == exp_e, "E-core logical CPU list mismatch");

    // 64 strips (down_exps N=2048 / TILE_R=32) on 6P(22) + 8E(10)
    std::vector<int> w_asym(14), w_unif(14, 1);
    std::vector<double> speeds(14);
    for (int i = 0; i < 6; ++i) { w_asym[i] = WEIGHT_P_DDR5; speeds[i] = 25.99; }
    for (int i = 6; i < 14; ++i) { w_asym[i] = WEIGHT_E_DDR5; speeds[i] = 11.72; }

    const auto r_unif = compute_asymmetric_strip_partition(64, w_unif);
    const auto r_asym = compute_asymmetric_strip_partition(64, w_asym);
    const double bub_unif = estimate_tail_bubble_pct(r_unif, speeds);
    const double bub_asym = estimate_tail_bubble_pct(r_asym, speeds);

    // Exact Hamilton result for 64 strips: 4P*7 + 2P*6 + 8E*3 = 64
    int64_t sum_asym = 0;
    for (int i = 0; i < 4; ++i) CHECK(r_asym[i].count() == 7, "Expected 4 P-cores with 7 strips");
    for (int i = 4; i < 6; ++i) CHECK(r_asym[i].count() == 6, "Expected 2 P-cores with 6 strips");
    for (int i = 6; i < 14; ++i) CHECK(r_asym[i].count() == 3, "Expected 8 E-cores with 3 strips");
    for (const auto& r : r_asym) sum_asym += r.count();
    CHECK(sum_asym == 64, "Asymmetric strip partition sum != 64");
    CHECK(bub_unif > 60.0, "Expected uniform partition tail bubble > +60%");
    CHECK(bub_asym < 6.0,  "Expected 2.2:1 static partition tail bubble < +6%");
    std::printf("    64-strip tail bubble: uniform=+%.1f%% -> 2.2:1 static=+%.2f%%\n", bub_unif, bub_asym);

    // Exercise HetThreadPool in BOTH DECODE_14T and COMPUTE_20T modes + BOTH scheduling policies!
    HetThreadPool pool;
    HetThreadPool::Config pcfg{};
    pcfg.enable_20t_capacity  = true;
    pcfg.pin_threads          = true;
    pcfg.spin_before_sleep_us = 500;
    pool.init(pcfg);
    CHECK(pool.active_thread_count(HetPoolMode::DECODE_14T)  == 14, "DECODE_14T active count != 14");
    CHECK(pool.active_thread_count(HetPoolMode::COMPUTE_20T) == 20, "COMPUTE_20T active count != 20");
    for (int i = 0; i < 6; ++i) {
        CHECK(pool.is_p_core_slot(i) && pool.slot_logical_cpu(i) == exp_p[static_cast<size_t>(i)], "P-slot CPU map");
    }
    for (int i = 0; i < 8; ++i) {
        CHECK(!pool.is_p_core_slot(6 + i) && pool.slot_logical_cpu(6 + i) == exp_e[static_cast<size_t>(i)], "E-slot CPU map");
    }

    const HetPoolMode modes[] = {HetPoolMode::DECODE_14T, HetPoolMode::COMPUTE_20T};
    const HetSchedulePolicy policies[] = {HetSchedulePolicy::STATIC_ASYMMETRIC, HetSchedulePolicy::DYNAMIC_STRIDE_STEAL};
    for (auto mode : modes) {
        for (auto pol : policies) {
            constexpr int64_t P1 = 96;
            constexpr int64_t P2 = 384;
            std::vector<int32_t> p1_hits(P1, 0);
            std::vector<int32_t> p2_hits(P2, 0);
            std::atomic<int64_t> p1_sum{0};

            pool.parallel_2phase_strips(
                P1, P2, mode, false, pol,
                [&](int64_t s0, int64_t s1, int) {
                    for (int64_t s = s0; s < s1; ++s) {
                        p1_hits[static_cast<size_t>(s)] += 1;
                        p1_sum.fetch_add(1, std::memory_order_relaxed);
                    }
                },
                [&](int64_t s0, int64_t s1, int) {
                    // Barrier 1 guarantee: all P1 items MUST already be complete!
                    const bool p1_complete = (p1_sum.load(std::memory_order_acquire) == P1);
                    for (int64_t s = s0; s < s1; ++s) {
                        p2_hits[static_cast<size_t>(s)] += p1_complete ? 1 : -100;
                    }
                });

            for (int64_t s = 0; s < P1; ++s) CHECK(p1_hits[static_cast<size_t>(s)] == 1, "Phase 1 strip missed/duplicated");
            for (int64_t s = 0; s < P2; ++s) CHECK(p2_hits[static_cast<size_t>(s)] == 1, "Phase 2 strip or Barrier 1 failed");
        }
    }
    pool.shutdown();
}

// ---------------------------------------------------------------------------
// TEST 5: Lock-Free Doorbell (< 4 MiB) + M=4 Dedup + 100-Run Fixed Top-8 A/A 0-Diff
// ---------------------------------------------------------------------------
void test_doorbell_dedup_and_100run_determinism() {
    std::printf("[TEST 5/7] Mapped Doorbell (< 4 MiB), M=4 dedup & 100-run Top-8 A/A 0-diff...\n");
    // Hard pinned budget check (< 4 MiB for 1..4 slots, page-aligned)
    for (size_t slots = 1; slots <= 4; ++slots) {
        const size_t req = MappedDoorbellChannel::required_bytes(slots);
        CHECK((req % 4096u) == 0u, "Doorbell buffer not 4096 B page-aligned");
        CHECK(req < HET_MAX_DOORBELL_PINNED_BYTES, "Doorbell buffer >= 4 MiB cap!");
    }

    MappedDoorbellChannel chan;
    CHECK(chan.init_host_fallback(2), "MappedDoorbellChannel host fallback init failed");
    CHECK(chan.total_mapped_bytes() < HET_MAX_DOORBELL_PINNED_BYTES, "Allocated doorbell >= 4 MiB");

    // Build 1 layer with 8 experts (mix of IQ3_S gate/up and IQ2_S down) at real n_embd=2048, n_ff=512
    constexpr uint32_t N_EMBD = 2048;
    constexpr uint32_t N_FF   = 512;
    constexpr uint32_t N_EXP  = 8;
    const GGMLType tg = GGMLType::IQ3_S, tu = GGMLType::IQ3_S, td = GGMLType::IQ2_S;

    std::vector<std::vector<uint8_t>> raw_g(N_EXP), raw_u(N_EXP), raw_d(N_EXP);
    std::vector<std::vector<uint8_t>> soa_g(N_EXP), soa_u(N_EXP), soa_d(N_EXP);
    ColdLayerExpertTable tbl{};
    tbl.gate_type = tg; tbl.up_type = tu; tbl.down_type = td;
    tbl.n_embd = N_EMBD; tbl.n_ff_exp = N_FF; tbl.n_expert = N_EXP;
    tbl.is_soa = true;
    tbl.gate_ptrs.resize(N_EXP, nullptr);
    tbl.up_ptrs.resize(N_EXP, nullptr);
    tbl.down_ptrs.resize(N_EXP, nullptr);

    // Experts 0, 1 are "VRAM_HOT" (nullptr in RAM table -> 0 duplicate RAM bytes!), experts 2..7 are RAM_COLD
    for (uint32_t e = 0; e < N_EXP; ++e) {
        raw_g[e] = make_synthetic_ggml_matrix(tg, N_EMBD, N_FF,   1000u + e * 3u);
        raw_u[e] = make_synthetic_ggml_matrix(tu, N_EMBD, N_FF,   2000u + e * 3u);
        raw_d[e] = make_synthetic_ggml_matrix(td, N_FF,   N_EMBD, 3000u + e * 3u);
        soa_g[e].resize(soa_matrix_bytes(tg, N_EMBD, N_FF));
        soa_u[e].resize(soa_matrix_bytes(tu, N_EMBD, N_FF));
        soa_d[e].resize(soa_matrix_bytes(td, N_FF,   N_EMBD));
        CHECK(pack_ggml_matrix_to_soa(tg, raw_g[e].data(), soa_g[e].data(), N_EMBD, N_FF), "pack gate");
        CHECK(pack_ggml_matrix_to_soa(tu, raw_u[e].data(), soa_u[e].data(), N_EMBD, N_FF), "pack up");
        CHECK(pack_ggml_matrix_to_soa(td, raw_d[e].data(), soa_d[e].data(), N_FF, N_EMBD), "pack down");
        if (e >= 2) {
            tbl.gate_ptrs[e] = soa_g[e].data();
            tbl.up_ptrs[e]   = soa_u[e].data();
            tbl.down_ptrs[e] = soa_d[e].data();
        }
    }

    HetColdExpertEngine engine;
    HetThreadPool::Config pcfg{};
    pcfg.enable_20t_capacity  = false;
    pcfg.pin_threads          = true;
    pcfg.spin_before_sleep_us = 1000;
    engine.init(pcfg, CpuKernelOptions{false}, HetSchedulePolicy::DYNAMIC_STRIDE_STEAL);
    engine.register_layer_table(0, tbl);

    // Start background mapped doorbell listener thread (spins on gpu_req_seq -> signals cpu_done_seq)
    CHECK(engine.start_doorbell_listener(chan, 0, 2000), "start_doorbell_listener failed");
    HetDoorbellBlock* blk = chan.slot_host(0);

    // Phase 1 FP32 reference for one cold expert (e = 3, token m = 0)
    const auto x0 = make_synthetic_x(N_EMBD, 777);
    const auto x1 = make_synthetic_x(N_EMBD, 888);
    const auto x2 = make_synthetic_x(N_EMBD, 999);
    const auto x3 = make_synthetic_x(N_EMBD, 1111);

    std::vector<float> ref_hidden(N_FF), ref_out_e3_m0(N_EMBD);
    {
        const size_t rbg = ggml_row_nbytes(tg, N_EMBD);
        const size_t rbu = ggml_row_nbytes(tu, N_EMBD);
        const size_t rbd = ggml_row_nbytes(td, N_FF);
        for (uint32_t j = 0; j < N_FF; ++j) {
            const float gv = vec_dot_row_f32(tg, raw_g[3].data() + j * rbg, x0.data(), N_EMBD);
            const float uv = vec_dot_row_f32(tu, raw_u[3].data() + j * rbu, x0.data(), N_EMBD);
            ref_hidden[j] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        for (uint32_t i = 0; i < N_EMBD; ++i) {
            ref_out_e3_m0[i] = vec_dot_row_f32(td, raw_d[3].data() + i * rbd, ref_hidden.data(), N_FF);
        }
    }

    // 5a. Submit M=4 batched cold-expert request with SHARED cold experts (expert 3 hit by all 4 tokens!)
    blk->layer_idx     = 0;
    blk->batch_m       = 4;
    blk->use_soa_flag  = 1;
    blk->use_vnni_flag = 0;
    std::memcpy(blk->x_in[0], x0.data(), N_EMBD * sizeof(float));
    std::memcpy(blk->x_in[1], x1.data(), N_EMBD * sizeof(float));
    std::memcpy(blk->x_in[2], x2.data(), N_EMBD * sizeof(float));
    std::memcpy(blk->x_in[3], x3.data(), N_EMBD * sizeof(float));
    // 8 cold jobs across 4 tokens, but only 2 unique cold experts (e=3 hit 4x, e=5 hit 4x)!
    blk->n_cold_jobs = 8;
    for (uint16_t m = 0; m < 4; ++m) {
        blk->jobs[2 * m + 0] = ColdJobDesc{m, 2, 3, 0};
        blk->jobs[2 * m + 1] = ColdJobDesc{m, 5, 5, 0};
    }
    blk->gpu_req_seq.store(1, std::memory_order_release);
    while (blk->cpu_done_seq.load(std::memory_order_acquire) != 1) {
        std::this_thread::yield();
    }
    CHECK(blk->error_code == 0, "Doorbell M=4 request returned error");

    const auto st_m4 = engine.stats();
    CHECK(st_m4.total_cold_jobs == 8 && st_m4.unique_expert_groups == 2,
          "M=4 expert deduplication failed (expected 8 jobs -> 2 unique DDR5 reads!)");

    // Verify 14T 2.2:1 parallel AVX2 SoA matmul (gate [2048 -> 512]) matches Phase 1 vec_dot to STRICT < 1e-6!
    {
        std::vector<float> y_14t(N_FF, 0.0f);
        const size_t gate_sb = soa_strip_bytes(tg, N_EMBD);
        const size_t rbg = ggml_row_nbytes(tg, N_EMBD);
        engine.pool().parallel_for_strips(
            N_FF / Q4_SOA_TILE_R, HetPoolMode::DECODE_14T, false, HetSchedulePolicy::DYNAMIC_STRIDE_STEAL,
            [&](int64_t s0, int64_t s1, int) {
                const float* xp[1] = {x0.data()};
                for (int64_t s = s0; s < s1; ++s) {
                    float* yp[1] = {y_14t.data() + s * Q4_SOA_TILE_R};
                    gemm_strip32_soa_f32(tg, soa_g[3].data() + static_cast<size_t>(s) * gate_sb, xp, yp, 1, N_EMBD);
                }
            });
        double max_14t_vs_fp64 = 0.0;
        double max_14t_vs_ref  = 0.0;
        std::vector<float> w_row_f32(N_EMBD);
        for (uint32_t j = 0; j < N_FF; ++j) {
            const float ref = vec_dot_row_f32(tg, raw_g[3].data() + j * rbg, x0.data(), N_EMBD);
            dequantize_row(tg, raw_g[3].data() + j * rbg, w_row_f32.data(), N_EMBD);
            double fp64_ref = 0.0;
            for (uint32_t k = 0; k < N_EMBD; ++k) {
                fp64_ref += static_cast<double>(w_row_f32[k]) * static_cast<double>(x0[k]);
            }
            const double e_fp64 = std::abs(static_cast<double>(y_14t[j]) - fp64_ref);
            const double e_ref  = std::abs(static_cast<double>(y_14t[j]) - static_cast<double>(ref));
            max_14t_vs_fp64 = std::max(max_14t_vs_fp64, e_fp64);
            max_14t_vs_ref  = std::max(max_14t_vs_ref, e_ref);
            CHECK_NEAR(y_14t[j], fp64_ref, 1e-6, "14T 2.2:1 AVX2 SoA matmul != exact FP64 ground truth");
            const double rel_tol = 1e-6 * std::max(1.0, std::abs(static_cast<double>(ref)));
            CHECK_NEAR(y_14t[j], ref, rel_tol, "14T 2.2:1 AVX2 SoA matmul rel err vs Phase 1 vec_dot > 1e-6");
        }
        std::printf("    14T 2.2:1 AVX2 SoA matmul (IQ3_S 2048->512): max_err(FP64)=%.3e (< 1e-6), max_err(Phase1)=%.3e\n",
                    max_14t_vs_fp64, max_14t_vs_ref);
    }

    // Verify full 3-matmul chained SwiGLU doorbell output (gate+up+silu->down) for (m=0, e=3) matches Phase 1 FP32 MLP!
    double max_err = 0.0;
    for (uint32_t i = 0; i < N_EMBD; ++i) {
        const double e = std::abs(static_cast<double>(blk->cold_out[0][i]) - static_cast<double>(ref_out_e3_m0[i]));
        max_err = std::max(max_err, e);
        CHECK_NEAR(blk->cold_out[0][i], ref_out_e3_m0[i], 5e-6, "14T doorbell SwiGLU MLP != Phase 1 FP32 ref");
    }
    std::printf("    14T doorbell M=4 dedup (8 jobs -> 2 reads) SwiGLU MLP: max_abs_err=%.3e\n", max_err);

    // Verify M=4 doorbell output for (m=0, e=3) is 100% BIT-IDENTICAL to serial M=1 doorbell output!
    std::vector<float> m4_out_e3_m0(blk->cold_out[0], blk->cold_out[0] + N_EMBD);
    blk->layer_idx = 0; blk->batch_m = 1; blk->n_cold_jobs = 1;
    blk->use_soa_flag = 1; blk->use_vnni_flag = 0;
    blk->jobs[0] = ColdJobDesc{0, 2, 3, 0};
    std::memcpy(blk->x_in[0], x0.data(), N_EMBD * sizeof(float));
    blk->gpu_req_seq.store(2, std::memory_order_release);
    while (blk->cpu_done_seq.load(std::memory_order_acquire) != 2) std::this_thread::yield();
    CHECK(blk->error_code == 0, "Doorbell M=1 comparison request failed");
    CHECK(std::memcmp(blk->cold_out[0], m4_out_e3_m0.data(), N_EMBD * sizeof(float)) == 0,
          "Doorbell M=4 deduplicated output not bit-identical to serial M=1!");

    // 5b. 100-run Fixed Top-8 Rank Reduction A/A Bitwise Determinism (0 diff across 100 runs!)
    //     Simulate 2 hot GPU experts (ranks 0, 1) + 6 cold CPU experts (ranks 2..7) + shared expert.
    std::vector<float> shared_out = make_synthetic_x(N_EMBD, 505);
    std::vector<float> hot_out0   = make_synthetic_x(N_EMBD, 606);
    std::vector<float> hot_out1   = make_synthetic_x(N_EMBD, 707);
    const float top_w[8] = {0.21f, 0.17f, 0.14f, 0.12f, 0.11f, 0.10f, 0.08f, 0.07f};
    const float shared_gate = 0.62f;

    std::vector<float> baseline_final(N_EMBD, 0.0f);
    std::vector<float> run_final(N_EMBD, 0.0f);

    for (uint64_t run = 0; run < 100; ++run) {
        const uint64_t seq = 3 + run;
        blk->layer_idx     = 0;
        blk->batch_m       = 1;
        blk->n_cold_jobs   = 6;
        blk->use_soa_flag  = 1;
        blk->use_vnni_flag = 0;
        std::memcpy(blk->x_in[0], x0.data(), N_EMBD * sizeof(float));
        // Scramble cold job order in descriptor table across runs to prove rank_r order invariance!
        const uint16_t perm[6] = {
            static_cast<uint16_t>((run + 0) % 6), static_cast<uint16_t>((run + 1) % 6),
            static_cast<uint16_t>((run + 2) % 6), static_cast<uint16_t>((run + 3) % 6),
            static_cast<uint16_t>((run + 4) % 6), static_cast<uint16_t>((run + 5) % 6),
        };
        for (int j = 0; j < 6; ++j) {
            const uint16_t rank = static_cast<uint16_t>(2 + perm[j]);
            blk->jobs[j] = ColdJobDesc{0, rank, rank, 0};
        }
        blk->gpu_req_seq.store(seq, std::memory_order_release);
        while (blk->cpu_done_seq.load(std::memory_order_acquire) != seq) {
            std::this_thread::yield();
        }
        CHECK(blk->error_code == 0, "Doorbell 100-run loop error");

        // Place hot + cold partials strictly by original Top-8 rank_r before reduction!
        const float* rank_ptrs[8] = {};
        rank_ptrs[0] = hot_out0.data();
        rank_ptrs[1] = hot_out1.data();
        for (int j = 0; j < 6; ++j) {
            rank_ptrs[blk->jobs[j].rank_r] = blk->cold_out[j];
        }
        reduce_moe_fixed_order_f32(shared_out.data(), shared_gate, rank_ptrs, top_w, 8, run_final.data(), N_EMBD);

        if (run == 0) {
            baseline_final = run_final;
        } else {
            CHECK(std::memcmp(run_final.data(), baseline_final.data(), N_EMBD * sizeof(float)) == 0,
                  "Fixed Top-8 reduction failed 100-run A/A 0-diff determinism!");
        }
    }
    engine.stop_doorbell_listener();
    engine.shutdown();
    std::printf("    100/100 runs bit-identical (0 ULP, memcmp==0 across scrambled job order)\n");
}

// ---------------------------------------------------------------------------
// TEST 6: Zero-Duplication freq/bytes Expert Planner (10,240 == 11,548 MiB) + Coupled Eviction
// ---------------------------------------------------------------------------
void test_zero_duplication_planner_and_coupled_eviction() {
    std::printf("[TEST 6/7] Zero-duplication planner (10,240 == 11,548 MiB) & Coupled KV Eviction...\n");
    const auto geom = ExpertPlacementPlanner::qwen4_35b_rco_default_geometry();
    CHECK(geom.size() == 40, "Expected 40 trunk layers");

    ExpertPlacementPlanner planner;
    planner.init(geom, 256);

    // Verify exact 10,240 experts and 12,108,955,648 B == 11,548.00 MiB closure!
    const auto s0 = planner.summary();
    CHECK(s0.total_experts == 10240u, "total_experts != 10,240");
    CHECK(s0.total_routed_bytes == 12108955648ULL, "total_routed_bytes != 12,108,955,648 (11,548 MiB)");

    // Clean Desktop budget (~5,800 MiB VRAM, 6,825 MiB free, fixed 3,478.76 MiB -> ~2,321 MiB hot pool)
    PlacementBudget clean{};
    clean.vram_budget_cap_bytes     = 5800ULL << 20;
    clean.live_free_vram_bytes      = 6825ULL << 20;
    clean.vram_safety_reserve_bytes = 1024ULL << 20;
    clean.fixed_vram_bytes          = 3479ULL << 20;
    clean.ram_budget_cap_bytes      = 13824ULL << 20; // 13.50 GiB
    clean.live_avail_ram_bytes      = 17369ULL << 20;
    clean.ram_safety_reserve_bytes  = 3072ULL << 20;
    clean.fixed_ram_bytes           = 3208ULL << 20; // T2 KV 2560 + PLE/embd/rt 544 + pinned 104

    // ABI contract guard matching WP-B DHetDoorbellBlock (qwen4_sm89_fused.cu)
    static_assert(sizeof(HetDoorbellBlock) == 590720, "HetDoorbellBlock ABI size changed!");
    static_assert(offsetof(HetDoorbellBlock, cpu_done_seq) == 64,    "HetDoorbellBlock cpu_done_seq offset changed!");
    static_assert(offsetof(HetDoorbellBlock, jobs)         == 128,   "HetDoorbellBlock jobs offset changed!");
    static_assert(offsetof(HetDoorbellBlock, top_weights)  == 640,   "HetDoorbellBlock top_weights offset changed!");
    static_assert(offsetof(HetDoorbellBlock, x_in)         == 896,   "HetDoorbellBlock x_in offset changed!");
    static_assert(offsetof(HetDoorbellBlock, cold_out)     == 66432, "HetDoorbellBlock cold_out offset changed!");

    // 6a. Default AUTO_BALANCED_OR_FREQ under uniform prior (Wall D fix):
    //     MUST distribute hot budget evenly across ALL 40 layers so EVERY layer overlaps GPU+CPU!
    CHECK(planner.is_uniform_frequency(), "Fresh planner should report uniform frequency prior");
    const auto sc = planner.plan_initial(clean);
    std::string diag;
    CHECK(planner.verify_zero_duplication_invariants(&diag), diag.c_str());
    CHECK(sc.n_vram_hot + sc.n_ram_cold == 10240u, "Clean partition expert count != 10,240");
    CHECK(sc.vram_hot_bytes + sc.ram_cold_bytes == 12108955648ULL, "Clean partition byte conservation violated");
    CHECK(sc.duplicate_bytes == 0ULL, "Duplicate bytes != 0");
    CHECK(sc.vram_hot_bytes <= sc.effective_hot_vram_budget, "Exceeded hot VRAM budget");
    CHECK(sc.fits_ram_ceiling, "Clean desktop plan exceeded 13.50 GiB RAM ceiling");

    uint32_t min_hot = 256, max_hot = 0;
    for (uint32_t l = 0; l < 40; ++l) {
        const uint32_t hc = planner.hot_count_in_layer(l);
        min_hot = std::min(min_hot, hc);
        max_hot = std::max(max_hot, hc);
    }
    CHECK(min_hot >= 48u && max_hot <= 60u && (max_hot - min_hot) <= 1u,
          "Wall D violation: uniform-prior balanced plan failed to distribute hot experts evenly across all 40 layers!");
    std::printf("    Wall D uniform balanced (40 layers): hot/layer in [%u..%u], total_hot=%u (%.1f MiB)\n",
                min_hot, max_hot, sc.n_vram_hot, static_cast<double>(sc.vram_hot_bytes) / (1024.0 * 1024.0));

    // Verify balanced Gaming VRAM shrink ALSO preserves per-layer overlap across all 40 layers + 1:1 Coupled KV Eviction!
    {
        uint64_t mock_kv_bal = 2560ULL << 20;
        planner.set_coupled_kv_eviction_callback(
            [&](uint64_t bytes_to_free) -> uint64_t {
                const uint64_t f = std::min(bytes_to_free, mock_kv_bal);
                mock_kv_bal -= f;
                return f;
            }, true);
        const auto reb_bal = planner.rebalance_on_vram_shrink(1425ULL << 20, sc.projected_total_ram_bytes, 13824ULL << 20);
        CHECK(planner.verify_zero_duplication_invariants(&diag), diag.c_str());
        CHECK(reb_bal.ram_ceiling_preserved, "Balanced gaming shrink breached RAM ceiling");
        uint32_t g_min = 256, g_max = 0;
        for (uint32_t l = 0; l < 40; ++l) {
            const uint32_t hc = planner.hot_count_in_layer(l);
            g_min = std::min(g_min, hc);
            g_max = std::max(g_max, hc);
        }
        CHECK(g_min >= 25u && (g_max - g_min) <= 1u,
              "Balanced gaming shrink failed to preserve per-layer overlap across all 40 layers!");
    }

    // 6b. Explicit GLOBAL_FREQ_PER_BYTES mode (compact L1 packs ahead of heavy L39 under uniform prior)
    {
        PlacementBudget global_b = clean;
        global_b.strategy = PlacementStrategy::GLOBAL_FREQ_PER_BYTES;
        planner.plan_initial(global_b);
        CHECK(planner.location(1, 0) == ExpertTier::VRAM_HOT,    "GLOBAL_FREQ_PER_BYTES: compact L1 should be VRAM_HOT");
        CHECK(planner.location(39, 255) == ExpertTier::RAM_COLD, "GLOBAL_FREQ_PER_BYTES: heavy L39 should be RAM_COLD");
    }

    // 6c. Online freq/bytes residency boost: boost L39 expert #7 hit rate -> should beat cold experts!
    for (int step = 0; step < 300; ++step) {
        const int32_t hits[8] = {7, 7, 7, 7, 7, 7, 7, 7};
        planner.record_layer_hits(39, hits, 8, 0.99f);
    }
    CHECK(!planner.is_uniform_frequency(), "Calibrated planner should detect non-uniform frequencies");
    // Verify save/load binary prior roundtrip
    const auto prior_tmp = std::filesystem::temp_directory_path() / "qwen4_test_exp_prior.bin";
    std::string err;
    CHECK(planner.save_freq_prior(prior_tmp.string(), err), err.c_str());
    ExpertPlacementPlanner planner2;
    planner2.init(geom, 256);
    CHECK(planner2.load_freq_prior(prior_tmp.string(), err), err.c_str());
    std::error_code ec;
    std::filesystem::remove(prior_tmp, ec);

    // Check BALANCED_PER_LAYER with calibrated prior: L39 #7 hot AND all 40 layers still balanced!
    {
        PlacementBudget bal_cal = clean;
        bal_cal.strategy = PlacementStrategy::BALANCED_PER_LAYER;
        planner2.plan_initial(bal_cal);
        CHECK(planner2.location(39, 7) == ExpertTier::VRAM_HOT, "BALANCED_PER_LAYER should pick top-freq L39 #7");
        uint32_t c_min = 256, c_max = 0;
        for (uint32_t l = 0; l < 40; ++l) {
            const uint32_t hc = planner2.hot_count_in_layer(l);
            c_min = std::min(c_min, hc);
            c_max = std::max(c_max, hc);
        }
        CHECK(c_min >= 48u && (c_max - c_min) <= 1u, "BALANCED_PER_LAYER calibrated plan lost per-layer balance");
    }

    // Now test AUTO_BALANCED_OR_FREQ with calibrated prior -> switches to global freq/bytes + Gaming Coupled Eviction!
    const auto sc2 = planner2.plan_initial(clean);
    CHECK(planner2.location(39, 7) == ExpertTier::VRAM_HOT, "High-freq L39 expert #7 should be promoted to VRAM_HOT");
    CHECK(sc2.n_vram_hot + sc2.n_ram_cold == 10240u, "Prior reload expert sum != 10,240");

    // Simulate desktop game launch (VRAM shrinks from 5,800 MiB -> 4,200 MiB, hot budget drops by 900 MiB)
    // Register Red-Team #42 Guardrail #2 Coupled Eviction Callback backed by mock WP-D Tier-2 RAM KV (2,560 MiB)!
    uint64_t mock_tier2_ram_kv_bytes = 2560ULL << 20;
    uint64_t callback_calls = 0;
    planner2.set_coupled_kv_eviction_callback(
        [&](uint64_t bytes_to_free) -> uint64_t {
            ++callback_calls;
            const uint64_t freed = std::min(bytes_to_free, mock_tier2_ram_kv_bytes);
            mock_tier2_ram_kv_bytes -= freed;
            return freed;
        },
        /*always_couple_1to1=*/true);

    const uint64_t new_hot_budget = 1425ULL << 20; // Gaming G1 hot budget
    const uint64_t cur_total_ram  = sc2.projected_total_ram_bytes; // ~12.14 GiB
    const auto reb = planner2.rebalance_on_vram_shrink(new_hot_budget, cur_total_ram, 13824ULL << 20);
    CHECK(planner2.verify_zero_duplication_invariants(&diag), diag.c_str());
    CHECK(callback_calls == 1, "Coupled KV eviction callback was not invoked!");
    CHECK(reb.experts_demoted > 0, "Expected hot experts demoted on gaming VRAM shrink");
    CHECK(reb.vram_freed_bytes == reb.ram_added_bytes, "Demoted VRAM bytes != added RAM bytes");
    CHECK(reb.kv_eviction_requested_bytes == reb.ram_added_bytes, "1:1 coupled KV eviction request mismatch");
    CHECK(reb.kv_eviction_freed_bytes == reb.ram_added_bytes, "Mock Tier-2 KV should have freed equal bytes");
    CHECK(reb.ram_ceiling_preserved, "Total RAM breached 13.50 GiB ceiling after coupled eviction!");
    const auto sg = planner2.summary(clean.fixed_ram_bytes - reb.kv_eviction_freed_bytes, 13824ULL << 20);
    CHECK(sg.vram_hot_bytes <= new_hot_budget, "Post-rebalance VRAM_HOT exceeds new gaming budget");
    CHECK(sg.n_vram_hot + sg.n_ram_cold == 10240u, "Post-rebalance expert sum != 10,240");
    CHECK(sg.vram_hot_bytes + sg.ram_cold_bytes == 12108955648ULL, "Post-rebalance byte sum != 11,548 MiB");
    CHECK(sg.projected_total_ram_bytes <= (13824ULL << 20), "Projected RAM > 13.50 GiB after coupled eviction");
    std::printf("    Clean: hot=%u (%.1f MiB), cold=%u (%.1f MiB) -> Gaming demoted=%u (%.1f MiB), KV flushed=%.1f MiB\n",
                sc2.n_vram_hot, static_cast<double>(sc2.vram_hot_bytes) / (1024.0 * 1024.0),
                sc2.n_ram_cold, static_cast<double>(sc2.ram_cold_bytes) / (1024.0 * 1024.0),
                reb.experts_demoted, static_cast<double>(reb.vram_freed_bytes) / (1024.0 * 1024.0),
                static_cast<double>(reb.kv_eviction_freed_bytes) / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------
// TEST 7: Optional --cpu-vnni (STRICTLY DEFAULT OFF) & Explicit Opt-In Sanity
// ---------------------------------------------------------------------------
void test_optional_vnni_default_off_and_accuracy() {
    std::printf("[TEST 7/7] Optional --cpu-vnni (DEFAULT OFF) & explicit opt-in accuracy...\n");
    CpuKernelOptions default_opt{};
    CHECK(default_opt.enable_vnni == false, "CRITICAL: --cpu-vnni MUST be DEFAULT OFF!");

    const GGMLType iq_types[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M
    };
    const int64_t K = 512;
    std::vector<float> xs[4];
    std::vector<QuantX32> qxs[4];
    const float* x_ptrs[4];
    const QuantX32* qx_ptrs[4];
    for (int m = 0; m < 4; ++m) {
        xs[m] = make_synthetic_x(K, 500u + static_cast<uint32_t>(m) * 19u);
        qxs[m].resize(static_cast<size_t>(K / 32));
        quantize_x_per32_i8(xs[m].data(), K, qxs[m].data());
        x_ptrs[m]  = xs[m].data();
        qx_ptrs[m] = qxs[m].data();
    }

    for (GGMLType t : iq_types) {
        const auto raw = make_synthetic_ggml_matrix(t, K, 32, static_cast<uint32_t>(t) + 321u);
        std::vector<uint8_t> soa(soa_strip_bytes(t, K));
        CHECK(pack_ggml_strip32_to_soa(t, raw.data(), soa.data(), K), "pack failed");

        float y_f32[4][32]  = {};
        float y_vnni[4][32] = {};
        float y_vnni_s1[32] = {};
        float* yf[4] = {y_f32[0],  y_f32[1],  y_f32[2],  y_f32[3]};
        float* yv[4] = {y_vnni[0], y_vnni[1], y_vnni[2], y_vnni[3]};
        float* yv1[1] = {y_vnni_s1};

        gemm_strip32_soa_f32(t, soa.data(), x_ptrs, yf, 4, K);
        gemm_strip32_soa_vnni(t, soa.data(), qx_ptrs, x_ptrs, yv, 4, K);
        gemm_strip32_soa_vnni(t, soa.data(), qx_ptrs, x_ptrs, yv1, 1, K);

        // Bit-identical M=4 vs M=1 even in VNNI mode!
        CHECK(std::memcmp(y_vnni[0], y_vnni_s1, sizeof(y_vnni_s1)) == 0,
              "VNNI M=4 not bit-identical to serial M=1");

        // Cosine similarity vs exact FP32 > 0.999 across all 32 rows
        double dot = 0.0, nf = 0.0, nv = 0.0;
        for (int r = 0; r < 32; ++r) {
            CHECK(std::isfinite(y_vnni[0][r]), "Non-finite VNNI output");
            dot += static_cast<double>(y_f32[0][r])  * static_cast<double>(y_vnni[0][r]);
            nf  += static_cast<double>(y_f32[0][r])  * static_cast<double>(y_f32[0][r]);
            nv  += static_cast<double>(y_vnni[0][r]) * static_cast<double>(y_vnni[0][r]);
        }
        const double cos_sim = (nf > 0.0 && nv > 0.0) ? (dot / (std::sqrt(nf) * std::sqrt(nv))) : 1.0;
        CHECK(cos_sim > 0.999, (std::string("VNNI cosine similarity too low for ") + ggml_type_traits(t).name).c_str());
    }
    std::printf("    compiled_with_avx2_fma=%d, compiled_with_avx_vnni=%d (all 6 IQ formats cos > 0.999)\n",
                compiled_with_avx2_fma() ? 1 : 0, compiled_with_avx_vnni() ? 1 : 0);
}

// ---------------------------------------------------------------------------
// TEST 8: Exact INT16 vpmaddwd (--cpu-i16-madd, DEFAULT OFF), rel_l2 < 5e-5,
//         0-ULP M=1..4 Parity & DECODE_20T Doorbell Integration
// ---------------------------------------------------------------------------
void test_i16_madd_accuracy_m4_parity_and_decode_20t() {
    std::printf("[TEST 8/8] Exact INT16 vpmaddwd (DEFAULT OFF, rel_l2 < 5e-5), M=1..4 0-ULP & DECODE_20T...\n");
    CpuKernelOptions default_opt{};
    CHECK(default_opt.enable_i16_madd == false, "CRITICAL: --cpu-i16-madd MUST be DEFAULT OFF until Gate-4 certified!");

    const GGMLType iq_types[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M
    };
    const int64_t K = 2048;
    const int64_t N = 64;
    std::vector<float> xs[4];
    std::vector<QuantX32_I16> qxs[4];
    const float* x_ptrs[4];
    const QuantX32_I16* qx_ptrs[4];
    for (int m = 0; m < 4; ++m) {
        xs[m] = make_synthetic_x(K, 800u + static_cast<uint32_t>(m) * 29u);
        qxs[m].resize(static_cast<size_t>(K / 32));
        quantize_x_per32_i16(xs[m].data(), K, qxs[m].data());
        x_ptrs[m]  = xs[m].data();
        qx_ptrs[m] = qxs[m].data();
    }

    // Verify QuantX32_I16::sum8 exactness
    for (size_t b = 0; b < qxs[0].size(); ++b) {
        for (int g = 0; g < 4; ++g) {
            int32_t ref_s = 0;
            for (int j = 0; j < 8; ++j) ref_s += qxs[0][b].q[g * 8 + j];
            CHECK(qxs[0][b].sum8[g] == ref_s, "QuantX32_I16::sum8 exact sum mismatch!");
        }
    }

    for (GGMLType t : iq_types) {
        const auto raw = make_synthetic_ggml_matrix(t, K, N, static_cast<uint32_t>(t) + 613u);
        const size_t sb = soa_strip_bytes(t, K);
        std::vector<uint8_t> soa(static_cast<size_t>(N / 32) * sb);
        CHECK(pack_ggml_matrix_to_soa(t, raw.data(), soa.data(), K, N), "pack_ggml_matrix_to_soa failed");

        std::vector<float> y_f32[4], y_i16_b4[4], y_i16_b3[3], y_i16_b2[2], y_i16_s1[4];
        for (int m = 0; m < 4; ++m) {
            y_f32[m].resize(N, 0.0f);
            y_i16_b4[m].resize(N, 0.0f);
            y_i16_s1[m].resize(N, 0.0f);
            if (m < 3) y_i16_b3[m].resize(N, 0.0f);
            if (m < 2) y_i16_b2[m].resize(N, 0.0f);
        }

        for (int64_t s = 0; s < N / 32; ++s) {
            const uint8_t* ws = soa.data() + static_cast<size_t>(s) * sb;
            float* yf4[4] = {y_f32[0].data() + s * 32, y_f32[1].data() + s * 32, y_f32[2].data() + s * 32, y_f32[3].data() + s * 32};
            float* yi4[4] = {y_i16_b4[0].data() + s * 32, y_i16_b4[1].data() + s * 32, y_i16_b4[2].data() + s * 32, y_i16_b4[3].data() + s * 32};
            float* yi3[3] = {y_i16_b3[0].data() + s * 32, y_i16_b3[1].data() + s * 32, y_i16_b3[2].data() + s * 32};
            float* yi2[2] = {y_i16_b2[0].data() + s * 32, y_i16_b2[1].data() + s * 32};

            gemm_strip32_soa_f32(t, ws, x_ptrs, yf4, 4, K);
            gemm_strip32_soa_i16(t, ws, qx_ptrs, x_ptrs, yi4, 4, K);
            gemm_strip32_soa_i16(t, ws, qx_ptrs, x_ptrs, yi3, 3, K);
            gemm_strip32_soa_i16(t, ws, qx_ptrs, x_ptrs, yi2, 2, K);
            for (int m = 0; m < 4; ++m) {
                const QuantX32_I16* q1[1] = {qx_ptrs[m]};
                const float*        x1[1] = {x_ptrs[m]};
                float*              y1[1] = {y_i16_s1[m].data() + s * 32};
                gemm_strip32_soa_i16(t, ws, q1, x1, y1, 1, K);
            }
        }

        // Strict 0-ULP bit-identity across M=2, 3, 4 vs serial M=1!
        for (int m = 0; m < 4; ++m) {
            CHECK(std::memcmp(y_i16_b4[m].data(), y_i16_s1[m].data(), N * sizeof(float)) == 0,
                  (std::string("vpmaddwd M=4 not 0-ULP bit-identical to M=1 for ") + ggml_type_traits(t).name).c_str());
        }
        for (int m = 0; m < 3; ++m) {
            CHECK(std::memcmp(y_i16_b3[m].data(), y_i16_s1[m].data(), N * sizeof(float)) == 0,
                  (std::string("vpmaddwd M=3 not 0-ULP bit-identical to M=1 for ") + ggml_type_traits(t).name).c_str());
        }
        for (int m = 0; m < 2; ++m) {
            CHECK(std::memcmp(y_i16_b2[m].data(), y_i16_s1[m].data(), N * sizeof(float)) == 0,
                  (std::string("vpmaddwd M=2 not 0-ULP bit-identical to M=1 for ") + ggml_type_traits(t).name).c_str());
        }

        // Accuracy check: rel_l2 < 5e-5 vs strict FP32 SoA!
        double err_sq = 0.0, ref_sq = 0.0;
        for (int m = 0; m < 4; ++m) {
            for (int64_t r = 0; r < N; ++r) {
                CHECK(std::isfinite(y_i16_b4[m][r]), "Non-finite vpmaddwd output");
                const double diff = static_cast<double>(y_i16_b4[m][r]) - static_cast<double>(y_f32[m][r]);
                err_sq += diff * diff;
                ref_sq += static_cast<double>(y_f32[m][r]) * static_cast<double>(y_f32[m][r]);
            }
        }
        const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
        std::printf("    %-8s K=2048 vpmaddwd: rel_l2=%.3e (< 5e-5), M=1..4 0-ULP=PASS\n",
                    ggml_type_traits(t).name, rel_l2);
        CHECK(rel_l2 < 5e-5, (std::string("vpmaddwd rel_l2 >= 5e-5 for ") + ggml_type_traits(t).name).c_str());
    }

    // End-to-end DECODE_20T + use_vnni_flag=2 (--cpu-i16-madd) doorbell integration check!
    constexpr uint32_t N_EMBD = 2048;
    constexpr uint32_t N_FF   = 512;
    const auto raw_g = make_synthetic_ggml_matrix(GGMLType::IQ3_S, N_EMBD, N_FF, 701);
    const auto raw_u = make_synthetic_ggml_matrix(GGMLType::IQ2_S, N_EMBD, N_FF, 702);
    const auto raw_d = make_synthetic_ggml_matrix(GGMLType::IQ1_M, N_FF, N_EMBD, 703);
    std::vector<uint8_t> soa_g(soa_matrix_bytes(GGMLType::IQ3_S, N_EMBD, N_FF));
    std::vector<uint8_t> soa_u(soa_matrix_bytes(GGMLType::IQ2_S, N_EMBD, N_FF));
    std::vector<uint8_t> soa_d(soa_matrix_bytes(GGMLType::IQ1_M, N_FF, N_EMBD));
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, raw_g.data(), soa_g.data(), N_EMBD, N_FF), "pack g failed");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ2_S, raw_u.data(), soa_u.data(), N_EMBD, N_FF), "pack u failed");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ1_M, raw_d.data(), soa_d.data(), N_FF, N_EMBD), "pack d failed");

    HetColdExpertEngine eng;
    HetThreadPool::Config pcfg{};
    pcfg.enable_20t_capacity = true;
    pcfg.pin_threads = false;
    pcfg.spin_before_sleep_us = 200;
    eng.init(pcfg, CpuKernelOptions{}, HetSchedulePolicy::DYNAMIC_STRIDE_STEAL);
    eng.set_pool_mode(HetPoolMode::DECODE_20T);
    CHECK(eng.pool().active_thread_count(HetPoolMode::DECODE_20T) == 18u,
          "DECODE_20T must be starvation-safe capped at 18T (leaving CPUs {11,1} free for OS/CUDA)");
    CHECK(eng.pool().active_thread_count(HetPoolMode::DECODE_16T) == 16u, "DECODE_16T active thread count != 16");
    CHECK(eng.pool().active_thread_count(HetPoolMode::DECODE_6P)  == 6u,  "DECODE_6P active thread count != 6");

    ColdLayerExpertTable tbl{};
    tbl.gate_type = GGMLType::IQ3_S;
    tbl.up_type   = GGMLType::IQ2_S;
    tbl.down_type = GGMLType::IQ1_M;
    tbl.n_embd = N_EMBD; tbl.n_ff_exp = N_FF; tbl.n_expert = 1; tbl.is_soa = true;
    tbl.gate_ptrs = {soa_g.data()};
    tbl.up_ptrs   = {soa_u.data()};
    tbl.down_ptrs = {soa_d.data()};
    eng.register_layer_table(0, std::move(tbl));

    MappedDoorbellChannel ch;
    CHECK(ch.init_host_fallback(1), "host fallback failed");
    HetDoorbellBlock* blk = ch.slot_host(0);
    std::memcpy(blk->x_in[0], xs[0].data(), N_EMBD * sizeof(float));
    std::memcpy(blk->x_in[1], xs[1].data(), N_EMBD * sizeof(float));

    // Run strict FP32 baseline on DECODE_20T
    blk->layer_idx = 0; blk->batch_m = 2; blk->n_cold_jobs = 2;
    blk->use_soa_flag = 1; blk->use_vnni_flag = 0;
    blk->jobs[0] = ColdJobDesc{0, 0, 0, 0};
    blk->jobs[1] = ColdJobDesc{1, 0, 0, 0};
    blk->gpu_req_seq.store(1, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "DECODE_20T FP32 doorbell failed");
    std::vector<float> ref_y0(blk->cold_out[0], blk->cold_out[0] + N_EMBD);

    // Run --cpu-i16-madd (use_vnni_flag = 2) on DECODE_20T
    blk->use_vnni_flag = 2;
    blk->gpu_req_seq.store(2, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "DECODE_20T i16_madd doorbell failed");
    std::vector<float> i16_y0_m2(blk->cold_out[0], blk->cold_out[0] + N_EMBD);

    double esq = 0.0, rsq = 0.0;
    for (uint32_t i = 0; i < N_EMBD; ++i) {
        const double d = static_cast<double>(i16_y0_m2[i]) - static_cast<double>(ref_y0[i]);
        esq += d * d;
        rsq += static_cast<double>(ref_y0[i]) * static_cast<double>(ref_y0[i]);
    }
    const double mlp_rel_l2 = (rsq > 0.0) ? std::sqrt(esq / rsq) : 0.0;
    CHECK(mlp_rel_l2 < 5e-5, "DECODE_20T i16_madd SwiGLU MLP rel_l2 >= 5e-5!");

    // Verify M=2 dedup i16_madd output is 0-ULP bit-identical to serial M=1!
    blk->batch_m = 1; blk->n_cold_jobs = 1;
    blk->gpu_req_seq.store(3, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "DECODE_20T i16_madd M=1 doorbell failed");
    CHECK(std::memcmp(blk->cold_out[0], i16_y0_m2.data(), N_EMBD * sizeof(float)) == 0,
          "DECODE_20T i16_madd M=2 dedup not 0-ULP bit-identical to M=1!");
    eng.shutdown();
    std::printf("    DECODE_20T(18T safe) + i16_madd SwiGLU (IQ3_S+IQ2_S->IQ1_M): rel_l2=%.3e (< 5e-5), M=2 vs M=1 0-ULP=PASS\n",
                mlp_rel_l2);
}

// ---------------------------------------------------------------------------
// TEST 9: Extreme Outlier-Proof i16_madd (All 6 IQ, ±100..±120000, SwiGLU) +
//         Starvation-Safe 16T/18T + Adaptive cold=1 DECODE_6P Stress Test
// ---------------------------------------------------------------------------
void test_i16_outliers_starvation_safe_and_adaptive_6p() {
    std::printf("[TEST 9/9] Outlier-proof i16_madd (±100..±120k), starvation-safe 16T/18T & adaptive 6P...\n");

    // 9a. Verify reordered SMT map keeps CPU 1 (doorbell master CPU 0's sibling) LAST!
    const std::array<uint32_t, 6> exp_smt = {3, 5, 7, 9, 11, 1};
    CHECK(TONY_P_SMT_CORE_CPUS == exp_smt, "TONY_P_SMT_CORE_CPUS must place CPU 1 last (doorbell master isolation)");

    // 9b. Extreme outlier activations across ALL 6 IQ formats at BOTH K=2048 and K=512 (plus odd nb=1 K=256)
    const GGMLType iq_types[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M
    };
    const int64_t k_cases[] = {2048, 512, 256};

    for (int64_t K : k_cases) {
        const int64_t N = 64;
        std::vector<float> xs[4];
        for (int m = 0; m < 4; ++m) {
            xs[m] = make_synthetic_x(K, 9100u + static_cast<uint32_t>(K) + static_cast<uint32_t>(m) * 37u);
        }
        // Token 0: pure normal activation (NO outliers -> exercises non-outlier lane inside mixed outlier batch!)
        // Token 1: sharp single-channel extreme spikes (±100, ±1000, ±10000) across blocks
        xs[1][3]   =  100.0f;
        xs[1][37]  = -1000.0f;
        xs[1][129] =  10000.0f;
        if (K >= 512) xs[1][300] = -5000.0f;
        if (K >= 2048) xs[1][1777] = 120000.0f; // Wide-HC magnitude outlier!
        // Token 2: multi-spike bimodal & multi-scale collapse (4x1000 + 4x100 + 24x0.1, plus 16x100 + 16x0.1)
        for (int i = 0; i < 32; ++i) {
            if (i < 4) xs[2][i] = (i & 1) ? -1000.0f : 1000.0f;
            else if (i < 8) xs[2][i] = (i & 1) ? -100.0f : 100.0f;
            else xs[2][i] *= 0.1f;
        }
        for (int i = 0; i < 32; ++i) {
            xs[2][64 + i] = (i < 16) ? ((i & 1) ? -100.0f : 100.0f) : (xs[2][64 + i] * 0.05f);
        }
        // Token 3: subnormal block (1e-35) + all-zero block + ±100 spike block
        for (int i = 0; i < 32; ++i) xs[3][i] = (i & 1) ? -1e-35f : 1e-35f;
        for (int i = 0; i < 32; ++i) xs[3][32 + i] = 0.0f;
        xs[3][96 + 5] = -100.0f;

        std::vector<QuantX32_I16> qxs[4];
        const float*        x_ptrs[4];
        const QuantX32_I16* qx_ptrs[4];
        for (int m = 0; m < 4; ++m) {
            qxs[m].resize(static_cast<size_t>(K / 32));
            quantize_x_per32_i16(xs[m].data(), K, qxs[m].data());
            x_ptrs[m]  = xs[m].data();
            qx_ptrs[m] = qxs[m].data();
        }
        CHECK(qxs[1][0].is_outlier == 1u, "Expected single ±100 spike block flagged as outlier");
        CHECK(qxs[1][1].is_outlier == 1u, "Expected single -1000 spike block flagged as outlier");
        CHECK(qxs[2][0].is_outlier == 1u, "Expected multi-scale 4x1000+4x100+24x0.1 block flagged as outlier");
        CHECK(qxs[2][2].is_outlier == 1u, "Expected bimodal 16x100+16x0.05 block flagged as outlier");
        CHECK(qxs[3][0].is_outlier == 1u, "Expected subnormal 1e-35 block flagged as outlier");
        CHECK(qxs[3][1].is_outlier == 0u, "Expected exact all-zero block NOT flagged as outlier");

        double worst_rel_k = 0.0;
        for (GGMLType t : iq_types) {
            const auto raw = make_synthetic_ggml_matrix(t, K, N, static_cast<uint32_t>(t) + static_cast<uint32_t>(K) + 17u);
            const size_t sb = soa_strip_bytes(t, K);
            std::vector<uint8_t> soa(static_cast<size_t>(N / 32) * sb);
            CHECK(pack_ggml_matrix_to_soa(t, raw.data(), soa.data(), K, N), "outlier pack failed");

            std::vector<float> y_f32[4], y_i16_b4[4], y_i16_b2[2], y_i16_s1[4];
            for (int m = 0; m < 4; ++m) {
                y_f32[m].resize(N, 0.0f);
                y_i16_b4[m].resize(N, 0.0f);
                y_i16_s1[m].resize(N, 0.0f);
                if (m < 2) y_i16_b2[m].resize(N, 0.0f);
            }
            for (int64_t s = 0; s < N / 32; ++s) {
                const uint8_t* ws = soa.data() + static_cast<size_t>(s) * sb;
                float* yf4[4] = {y_f32[0].data() + s * 32, y_f32[1].data() + s * 32, y_f32[2].data() + s * 32, y_f32[3].data() + s * 32};
                float* yi4[4] = {y_i16_b4[0].data() + s * 32, y_i16_b4[1].data() + s * 32, y_i16_b4[2].data() + s * 32, y_i16_b4[3].data() + s * 32};
                float* yi2[2] = {y_i16_b2[0].data() + s * 32, y_i16_b2[1].data() + s * 32};
                gemm_strip32_soa_f32(t, ws, x_ptrs, yf4, 4, K);
                gemm_strip32_soa_i16(t, ws, qx_ptrs, x_ptrs, yi4, 4, K);
                gemm_strip32_soa_i16(t, ws, qx_ptrs, x_ptrs, yi2, 2, K);
                for (int m = 0; m < 4; ++m) {
                    const QuantX32_I16* q1[1] = {qx_ptrs[m]};
                    const float*        x1[1] = {x_ptrs[m]};
                    float*              y1[1] = {y_i16_s1[m].data() + s * 32};
                    gemm_strip32_soa_i16(t, ws, q1, x1, y1, 1, K);
                }
            }

            // Mixed outlier+normal batch M=4 and M=2 MUST be 0-ULP bit-identical to serial M=1!
            for (int m = 0; m < 4; ++m) {
                CHECK(std::memcmp(y_i16_b4[m].data(), y_i16_s1[m].data(), N * sizeof(float)) == 0,
                      (std::string("Outlier mixed-batch M=4 != serial M=1 (0-ULP) for ") + ggml_type_traits(t).name).c_str());
                if (m < 2) {
                    CHECK(std::memcmp(y_i16_b2[m].data(), y_i16_s1[m].data(), N * sizeof(float)) == 0,
                          (std::string("Outlier mixed-batch M=2 != serial M=1 (0-ULP) for ") + ggml_type_traits(t).name).c_str());
                }
                double esq = 0.0, rsq = 0.0;
                for (int64_t r = 0; r < N; ++r) {
                    CHECK(std::isfinite(y_i16_b4[m][r]), "Non-finite outlier i16 output");
                    const double diff = static_cast<double>(y_i16_b4[m][r]) - static_cast<double>(y_f32[m][r]);
                    esq += diff * diff;
                    rsq += static_cast<double>(y_f32[m][r]) * static_cast<double>(y_f32[m][r]);
                }
                const double rel = (rsq > 0.0) ? std::sqrt(esq / rsq) : 0.0;
                worst_rel_k = std::max(worst_rel_k, rel);
                CHECK(rel < 5e-5, (std::string("Outlier i16 rel_l2 >= 5e-5 for ") + ggml_type_traits(t).name).c_str());
            }
        }
        std::printf("    Outlier suite K=%-4lld (all 6 IQ, M=1..4 mixed): worst rel_l2=%.3e (< 5e-5), 0-ULP=PASS\n",
                    static_cast<long long>(K), worst_rel_k);
    }

    // 9c. Full SwiGLU MLP outlier doorbell (IQ3_XXS+IQ2_XS->IQ3_S) + Adaptive cold=1 DECODE_6P & 3-tier CV stress!
    constexpr uint32_t N_EMBD = 2048;
    constexpr uint32_t N_FF   = 512;
    constexpr uint32_t N_EXP  = 4;
    std::vector<std::vector<uint8_t>> soa_g(N_EXP), soa_u(N_EXP), soa_d(N_EXP);
    ColdLayerExpertTable tbl{};
    tbl.gate_type = GGMLType::IQ3_XXS;
    tbl.up_type   = GGMLType::IQ2_XS;
    tbl.down_type = GGMLType::IQ3_S;
    tbl.n_embd = N_EMBD; tbl.n_ff_exp = N_FF; tbl.n_expert = N_EXP; tbl.is_soa = true;
    tbl.gate_ptrs.resize(N_EXP);
    tbl.up_ptrs.resize(N_EXP);
    tbl.down_ptrs.resize(N_EXP);
    for (uint32_t e = 0; e < N_EXP; ++e) {
        const auto rg = make_synthetic_ggml_matrix(tbl.gate_type, N_EMBD, N_FF, 9300u + e * 7u);
        const auto ru = make_synthetic_ggml_matrix(tbl.up_type,   N_EMBD, N_FF, 9400u + e * 7u);
        const auto rd = make_synthetic_ggml_matrix(tbl.down_type, N_FF, N_EMBD, 9500u + e * 7u);
        soa_g[e].resize(soa_matrix_bytes(tbl.gate_type, N_EMBD, N_FF));
        soa_u[e].resize(soa_matrix_bytes(tbl.up_type,   N_EMBD, N_FF));
        soa_d[e].resize(soa_matrix_bytes(tbl.down_type, N_FF, N_EMBD));
        CHECK(pack_ggml_matrix_to_soa(tbl.gate_type, rg.data(), soa_g[e].data(), N_EMBD, N_FF), "pack g9");
        CHECK(pack_ggml_matrix_to_soa(tbl.up_type,   ru.data(), soa_u[e].data(), N_EMBD, N_FF), "pack u9");
        CHECK(pack_ggml_matrix_to_soa(tbl.down_type, rd.data(), soa_d[e].data(), N_FF, N_EMBD), "pack d9");
        tbl.gate_ptrs[e] = soa_g[e].data();
        tbl.up_ptrs[e]   = soa_u[e].data();
        tbl.down_ptrs[e] = soa_d[e].data();
    }

    HetColdExpertEngine eng;
    HetThreadPool::Config pcfg{};
    pcfg.enable_20t_capacity  = true;
    pcfg.pin_threads          = false;
    pcfg.spin_before_sleep_us = 100; // short spin to stress 3-tier CV sleep/wake transitions!
    eng.init(pcfg, CpuKernelOptions{}, HetSchedulePolicy::DYNAMIC_STRIDE_STEAL);
    CHECK(eng.adaptive_small_job_6p() == true, "adaptive_small_job_6p should default to true");
    CHECK(eng.pool().active_thread_count(HetPoolMode::DECODE_6P)   == 6u,  "DECODE_6P != 6");
    CHECK(eng.pool().active_thread_count(HetPoolMode::DECODE_14T)  == 14u, "DECODE_14T != 14");
    CHECK(eng.pool().active_thread_count(HetPoolMode::DECODE_16T)  == 16u, "DECODE_16T != 16");
    CHECK(eng.pool().active_thread_count(HetPoolMode::DECODE_20T)  == 18u, "DECODE_20T != 18");
    CHECK(eng.pool().active_thread_count(HetPoolMode::COMPUTE_20T) == 20u, "COMPUTE_20T != 20");
    for (int i = 0; i < 6; ++i) {
        CHECK(eng.pool().slot_logical_cpu(14 + i) == exp_smt[static_cast<size_t>(i)], "SMT slot CPU map mismatch");
    }
    eng.register_layer_table(0, std::move(tbl));

    MappedDoorbellChannel ch;
    CHECK(ch.init_host_fallback(1), "ch9 init failed");
    HetDoorbellBlock* blk = ch.slot_host(0);

    auto x_out0 = make_synthetic_x(N_EMBD, 9601u);
    auto x_out1 = make_synthetic_x(N_EMBD, 9602u);
    x_out0[11] = 100.0f; x_out0[503] = -1000.0f; // Extreme input outliers (also induces huge SwiGLU hidden!)
    x_out1[7]  = -500.0f;
    std::memcpy(blk->x_in[0], x_out0.data(), N_EMBD * sizeof(float));
    std::memcpy(blk->x_in[1], x_out1.data(), N_EMBD * sizeof(float));

    // FP32 reference for cold=1 (with adaptive 6P disabled = full 14T)
    eng.set_pool_mode(HetPoolMode::DECODE_14T);
    eng.set_adaptive_small_job_6p(false);
    blk->layer_idx = 0; blk->batch_m = 1; blk->n_cold_jobs = 1;
    blk->use_soa_flag = 1; blk->use_vnni_flag = 0;
    blk->jobs[0] = ColdJobDesc{0, 0, 0, 0};
    blk->gpu_req_seq.store(1, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "cold=1 14T FP32 failed");
    CHECK(eng.stats().small_job_6p_dispatches == 0u, "6P dispatch fired while disabled");
    std::vector<float> ref_c1_f32(blk->cold_out[0], blk->cold_out[0] + N_EMBD);

    // Same cold=1 with adaptive 6P ENABLED -> MUST be 0-ULP bit-identical to 14T!
    eng.set_adaptive_small_job_6p(true);
    blk->gpu_req_seq.store(2, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "cold=1 adaptive 6P FP32 failed");
    CHECK(eng.stats().small_job_6p_dispatches == 1u, "cold=1 did not route to adaptive DECODE_6P!");
    CHECK(std::memcmp(blk->cold_out[0], ref_c1_f32.data(), N_EMBD * sizeof(float)) == 0,
          "Adaptive DECODE_6P output not 0-ULP bit-identical to DECODE_14T!");

    // Same outlier input with --cpu-i16-madd (use_vnni_flag = 2) on adaptive 6P -> MUST pass rel_l2 < 5e-5!
    blk->use_vnni_flag = 2;
    blk->gpu_req_seq.store(3, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "cold=1 adaptive 6P i16_madd failed");
    CHECK(eng.stats().small_job_6p_dispatches == 2u, "cold=1 i16_madd did not route to DECODE_6P");
    std::vector<float> out_c1_i16(blk->cold_out[0], blk->cold_out[0] + N_EMBD);
    double esq = 0.0, rsq = 0.0;
    for (uint32_t i = 0; i < N_EMBD; ++i) {
        const double d = static_cast<double>(out_c1_i16[i]) - static_cast<double>(ref_c1_f32[i]);
        esq += d * d;
        rsq += static_cast<double>(ref_c1_f32[i]) * static_cast<double>(ref_c1_f32[i]);
    }
    const double swiglu_out_rel = (rsq > 0.0) ? std::sqrt(esq / rsq) : 0.0;
    CHECK(swiglu_out_rel < 5e-5, "Outlier SwiGLU MLP i16_madd rel_l2 >= 5e-5!");

    // Interleave 20 rounds across cold=1 (6P) <-> cold=4 (14T / 16T / 18T) + idle sleeps (3-tier CV stress!)
    const HetPoolMode stress_modes[] = {HetPoolMode::DECODE_14T, HetPoolMode::DECODE_16T, HetPoolMode::DECODE_20T};
    uint64_t seq = 4;
    for (int iter = 0; iter < 18; ++iter) {
        eng.set_pool_mode(stress_modes[iter % 3]);
        if ((iter % 2) == 0) {
            blk->batch_m = 1; blk->n_cold_jobs = 1; blk->use_vnni_flag = 2;
            blk->jobs[0] = ColdJobDesc{0, 0, 0, 0};
            blk->gpu_req_seq.store(seq++, std::memory_order_release);
            CHECK(eng.execute_doorbell_block(*blk), "Interleaved cold=1 failed");
            CHECK(std::memcmp(blk->cold_out[0], out_c1_i16.data(), N_EMBD * sizeof(float)) == 0,
                  "Interleaved cold=1 6P drift detected!");
        } else {
            blk->batch_m = 1; blk->n_cold_jobs = 4; blk->use_vnni_flag = 2;
            for (uint16_t e = 0; e < 4; ++e) blk->jobs[e] = ColdJobDesc{0, e, e, 0};
            blk->gpu_req_seq.store(seq++, std::memory_order_release);
            CHECK(eng.execute_doorbell_block(*blk), "Interleaved cold=4 failed");
            CHECK(std::memcmp(blk->cold_out[0], out_c1_i16.data(), N_EMBD * sizeof(float)) == 0,
                  "Interleaved cold=4 expert-0 drift vs cold=1 6P!");
        }
        if ((iter % 5) == 4) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1)); // force 3-tier CV park & re-wake!
        }
    }
    // 2 initial + 9 interleaved even rounds = 11 total 6P dispatches; 9 odd cold=4 rounds stayed on 14T/16T/18T!
    CHECK(eng.stats().small_job_6p_dispatches == 11u, "Unexpected adaptive 6P dispatch count");
    eng.shutdown();
    std::printf("    Outlier SwiGLU (IQ3_XXS+IQ2_XS->IQ3_S): rel_l2=%.3e (< 5e-5), 6P/14T/16T/18T interleave=PASS\n",
                swiglu_out_rel);
}

// ---------------------------------------------------------------------------
// TEST 10: Silicon-Matched 0-ULP NCL-4 Compact (All 6 IQ Bijection, FP32 < 1e-6,
//          M=1..4 0-ULP, Outlier-Guarded i16 vpmaddwd, Mixed Doorbell & FFN)
// ---------------------------------------------------------------------------
void test_ncl4_compact_bijection_and_dual_kernels() {
    std::printf("[TEST 10/11] NCL-4 Compact 0-ULP bijection, FP32/i16 dual kernels & mixed doorbell...\n");

    // 10a. Exact frozen geometry check (Spec §1.1 & Board #101)
    CHECK(ncl4_body_block_bytes(GGMLType::IQ3_S)   == 4224u, "IQ3_S NCL-4 body != 4224 B");
    CHECK(ncl4_body_block_bytes(GGMLType::IQ3_XXS) == 4224u, "IQ3_XXS NCL-4 body != 4224 B");
    CHECK(ncl4_body_block_bytes(GGMLType::IQ2_XXS) == 4224u, "IQ2_XXS NCL-4 body != 4224 B");
    CHECK(ncl4_body_block_bytes(GGMLType::IQ2_S)   == 4352u, "IQ2_S NCL-4 body != 4352 B");
    CHECK(ncl4_body_block_bytes(GGMLType::IQ2_XS)  == 4352u, "IQ2_XS NCL-4 body != 4352 B");
    CHECK(ncl4_body_block_bytes(GGMLType::IQ1_M)   == 4352u, "IQ1_M NCL-4 body != 4352 B");
    const size_t iq3s_expert_ncl4 =
        ncl4_matrix_bytes(GGMLType::IQ3_S, 2048, 512) * 2u +
        ncl4_matrix_bytes(GGMLType::IQ3_S, 512, 2048);
    CHECK(iq3s_expert_ncl4 == 1646592u, "Pure IQ3_S NCL-4 expert triple != 1,646,592 B (1,608 KiB)!");

    const GGMLType iq_types[] = {
        GGMLType::IQ3_S, GGMLType::IQ3_XXS, GGMLType::IQ2_S,
        GGMLType::IQ2_XS, GGMLType::IQ2_XXS, GGMLType::IQ1_M
    };

    // 10b. Literal 0-ULP bijection + FP32 FMA (< 1e-6) + M=1..4 0-ULP + Outlier i16 (< 5e-5) across ALL 6 IQ!
    for (int64_t K : {int64_t(2048), int64_t(512)}) {
        const int64_t N = 64;
        std::vector<float> xs[4];
        for (int m = 0; m < 4; ++m) {
            xs[m] = make_synthetic_x(K, 10100u + static_cast<uint32_t>(K) + static_cast<uint32_t>(m) * 41u);
        }
        // Normal batch for FP32 parity, plus mixed normal + extreme outlier batch for i16 parity!
        std::vector<float> xs_out[4] = {xs[0], xs[1], xs[2], xs[3]};
        xs_out[1][5]   =  100.0f;
        xs_out[1][41]  = -1000.0f;
        if (K >= 2048) xs_out[1][1555] = 120000.0f;
        for (int i = 0; i < 32; ++i) {
            if (i < 4) xs_out[2][i] = (i & 1) ? -1000.0f : 1000.0f;
            else if (i < 8) xs_out[2][i] = (i & 1) ? -100.0f : 100.0f;
            else xs_out[2][i] *= 0.1f;
        }
        for (int i = 0; i < 32; ++i) xs_out[3][i] = (i & 1) ? -1e-35f : 1e-35f;

        const float* x_ptrs[4]     = {xs[0].data(), xs[1].data(), xs[2].data(), xs[3].data()};
        const float* x_out_ptrs[4] = {xs_out[0].data(), xs_out[1].data(), xs_out[2].data(), xs_out[3].data()};
        std::vector<QuantX32_I16> qxs[4];
        const QuantX32_I16* qx_ptrs[4];
        for (int m = 0; m < 4; ++m) {
            qxs[m].resize(static_cast<size_t>(K / 32));
            quantize_x_per32_i16(xs_out[m].data(), K, qxs[m].data());
            qx_ptrs[m] = qxs[m].data();
        }

        double worst_f32_err = 0.0;
        double worst_i16_rel = 0.0;
        for (GGMLType t : iq_types) {
            const auto raw = make_synthetic_ggml_matrix(t, K, N, static_cast<uint32_t>(t) + static_cast<uint32_t>(K) + 73u);
            std::vector<uint8_t> soa(soa_matrix_bytes(t, K, N));
            std::vector<uint8_t> ncl4_from_soa(ncl4_matrix_bytes(t, K, N));
            std::vector<uint8_t> ncl4_from_ggml(ncl4_matrix_bytes(t, K, N));
            CHECK(pack_ggml_matrix_to_soa(t, raw.data(), soa.data(), K, N), "ncl4 test pack soa failed");
            CHECK(pack_soa_matrix_to_ncl4(t, soa.data(), ncl4_from_soa.data(), K, N), "pack_soa_matrix_to_ncl4 failed");
            CHECK(pack_ggml_matrix_to_ncl4(t, raw.data(), ncl4_from_ggml.data(), K, N), "pack_ggml_matrix_to_ncl4 failed");
            CHECK(std::memcmp(ncl4_from_soa.data(), ncl4_from_ggml.data(), ncl4_from_soa.size()) == 0,
                  "NCL-4 from SoA != NCL-4 from GGML!");

            // Exact 0-ULP weight dequantization bijection check vs GGML dequantize_row_f32!
            if (K == 2048) {
                const size_t row_b = ggml_row_nbytes(t, K);
                const size_t ncl4_sb = ncl4_strip_bytes(t, K);
                std::vector<float> ref_w(K), ncl4_w(K);
                for (int64_t r = 0; r < N; ++r) {
                    dequantize_row(t, raw.data() + static_cast<size_t>(r) * row_b, ref_w.data(), K);
                    CHECK(dequant_ncl4_strip32_row_f32(t, ncl4_from_soa.data() + static_cast<size_t>(r / 32) * ncl4_sb,
                                                       static_cast<int>(r % 32), K, ncl4_w.data()),
                          "dequant_ncl4_strip32_row_f32 failed");
                    for (int64_t k = 0; k < K; ++k) {
                        const float diff = std::fabs(ref_w[static_cast<size_t>(k)] - ncl4_w[static_cast<size_t>(k)]);
                        CHECK(diff == 0.0f, (std::string("NCL-4 dequant not literal 0-ULP for ") + ggml_type_traits(t).name).c_str());
                    }
                }
            }

            // FP32 FMA microkernel parity (< 1e-6 vs Phase 1) & M=1..4 0-ULP bit-identity!
            const size_t ncl4_sb = ncl4_strip_bytes(t, K);
            const size_t soa_sb  = soa_strip_bytes(t, K);
            std::vector<float> y_f32_b4[4], y_f32_b3[3], y_f32_b2[2], y_f32_s1[4];
            std::vector<float> y_ref_out[4], y_i16_b4[4], y_i16_b2[2], y_i16_s1[4];
            for (int m = 0; m < 4; ++m) {
                y_f32_b4[m].resize(N, 0.0f); y_f32_s1[m].resize(N, 0.0f);
                y_ref_out[m].resize(N, 0.0f); y_i16_b4[m].resize(N, 0.0f); y_i16_s1[m].resize(N, 0.0f);
                if (m < 3) y_f32_b3[m].resize(N, 0.0f);
                if (m < 2) { y_f32_b2[m].resize(N, 0.0f); y_i16_b2[m].resize(N, 0.0f); }
            }
            for (int64_t s = 0; s < N / 32; ++s) {
                const uint8_t* wn = ncl4_from_soa.data() + static_cast<size_t>(s) * ncl4_sb;
                const uint8_t* ws = soa.data() + static_cast<size_t>(s) * soa_sb;
                float* yf4[4] = {y_f32_b4[0].data()+s*32, y_f32_b4[1].data()+s*32, y_f32_b4[2].data()+s*32, y_f32_b4[3].data()+s*32};
                float* yf3[3] = {y_f32_b3[0].data()+s*32, y_f32_b3[1].data()+s*32, y_f32_b3[2].data()+s*32};
                float* yf2[2] = {y_f32_b2[0].data()+s*32, y_f32_b2[1].data()+s*32};
                gemm_strip32_ncl4_f32(t, wn, x_ptrs, yf4, 4, K);
                gemm_strip32_ncl4_f32(t, wn, x_ptrs, yf3, 3, K);
                gemm_strip32_ncl4_f32(t, wn, x_ptrs, yf2, 2, K);
                for (int m = 0; m < 4; ++m) {
                    const float* x1[1] = {x_ptrs[m]};
                    float* y1[1] = {y_f32_s1[m].data() + s * 32};
                    gemm_strip32_ncl4_f32(t, wn, x1, y1, 1, K);
                }

                float* yr4[4] = {y_ref_out[0].data()+s*32, y_ref_out[1].data()+s*32, y_ref_out[2].data()+s*32, y_ref_out[3].data()+s*32};
                float* yi4[4] = {y_i16_b4[0].data()+s*32,  y_i16_b4[1].data()+s*32,  y_i16_b4[2].data()+s*32,  y_i16_b4[3].data()+s*32};
                float* yi2[2] = {y_i16_b2[0].data()+s*32,  y_i16_b2[1].data()+s*32};
                gemm_strip32_soa_f32(t, ws, x_out_ptrs, yr4, 4, K);
                gemm_strip32_ncl4_i16(t, wn, qx_ptrs, x_out_ptrs, yi4, 4, K);
                gemm_strip32_ncl4_i16(t, wn, qx_ptrs, x_out_ptrs, yi2, 2, K);
                for (int m = 0; m < 4; ++m) {
                    const QuantX32_I16* q1[1] = {qx_ptrs[m]};
                    const float* x1[1] = {x_out_ptrs[m]};
                    float* y1[1] = {y_i16_s1[m].data() + s * 32};
                    gemm_strip32_ncl4_i16(t, wn, q1, x1, y1, 1, K);
                }
            }

            const size_t row_b = ggml_row_nbytes(t, K);
            for (int m = 0; m < 4; ++m) {
                CHECK(std::memcmp(y_f32_b4[m].data(), y_f32_s1[m].data(), N * sizeof(float)) == 0,
                      "NCL-4 FP32 M=4 not 0-ULP bit-identical to M=1!");
                if (m < 3) CHECK(std::memcmp(y_f32_b3[m].data(), y_f32_s1[m].data(), N * sizeof(float)) == 0,
                                 "NCL-4 FP32 M=3 not 0-ULP bit-identical to M=1!");
                if (m < 2) CHECK(std::memcmp(y_f32_b2[m].data(), y_f32_s1[m].data(), N * sizeof(float)) == 0,
                                 "NCL-4 FP32 M=2 not 0-ULP bit-identical to M=1!");
                double f32_esq = 0.0, f32_rsq = 0.0;
                for (int64_t r = 0; r < N; ++r) {
                    const float ref = vec_dot_row_f32(t, raw.data() + static_cast<size_t>(r) * row_b, xs[m].data(), K);
                    const double err = std::fabs(static_cast<double>(y_f32_b4[m][r]) - static_cast<double>(ref));
                    worst_f32_err = std::max(worst_f32_err, err);
                    f32_esq += err * err;
                    f32_rsq += static_cast<double>(ref) * static_cast<double>(ref);
                    const double tol = 1e-6 * std::max(1.0, std::fabs(static_cast<double>(ref)));
                    CHECK(err <= tol, (std::string("NCL-4 FP32 err > 1e-6*max(1,|ref|) for ") + ggml_type_traits(t).name).c_str());
                }
                const double f32_rel = (f32_rsq > 0.0) ? std::sqrt(f32_esq / f32_rsq) : 0.0;
                CHECK(f32_rel < 1e-6, (std::string("NCL-4 FP32 rel_l2 >= 1e-6 for ") + ggml_type_traits(t).name).c_str());

                CHECK(std::memcmp(y_i16_b4[m].data(), y_i16_s1[m].data(), N * sizeof(float)) == 0,
                      "NCL-4 i16 mixed-outlier M=4 not 0-ULP bit-identical to M=1!");
                if (m < 2) CHECK(std::memcmp(y_i16_b2[m].data(), y_i16_s1[m].data(), N * sizeof(float)) == 0,
                                 "NCL-4 i16 mixed-outlier M=2 not 0-ULP bit-identical to M=1!");
                double esq = 0.0, rsq = 0.0;
                for (int64_t r = 0; r < N; ++r) {
                    const double d = static_cast<double>(y_i16_b4[m][r]) - static_cast<double>(y_ref_out[m][r]);
                    esq += d * d;
                    rsq += static_cast<double>(y_ref_out[m][r]) * static_cast<double>(y_ref_out[m][r]);
                }
                const double rel = (rsq > 0.0) ? std::sqrt(esq / rsq) : 0.0;
                worst_i16_rel = std::max(worst_i16_rel, rel);
                CHECK(rel < 5e-5, (std::string("NCL-4 i16 outlier rel_l2 >= 5e-5 for ") + ggml_type_traits(t).name).c_str());
            }
        }
        std::printf("    NCL-4 K=%-4lld (all 6 IQ): dequant=0-ULP, FP32 max_err=%.3e (<1e-6), outlier i16 rel_l2=%.3e (<5e-5), M=1..4 0-ULP=PASS\n",
                    static_cast<long long>(K), worst_f32_err, worst_i16_rel);
    }

    // 10c. Mixed-layer Doorbell (Expert 0 = NCL-4 Compact, Expert 1 = .q4pack v2 SoA) + cold_expert_ffn_ncl4!
    constexpr uint32_t N_EMBD = 2048, N_FF = 512;
    const auto rg0 = make_synthetic_ggml_matrix(GGMLType::IQ3_S, N_EMBD, N_FF, 10501u);
    const auto ru0 = make_synthetic_ggml_matrix(GGMLType::IQ3_S, N_EMBD, N_FF, 10502u);
    const auto rd0 = make_synthetic_ggml_matrix(GGMLType::IQ3_S, N_FF, N_EMBD, 10503u);
    const auto rg1 = make_synthetic_ggml_matrix(GGMLType::IQ3_S, N_EMBD, N_FF, 10504u);
    const auto ru1 = make_synthetic_ggml_matrix(GGMLType::IQ3_S, N_EMBD, N_FF, 10505u);
    const auto rd1 = make_synthetic_ggml_matrix(GGMLType::IQ3_S, N_FF, N_EMBD, 10506u);

    std::vector<uint8_t> soa_g0(soa_matrix_bytes(GGMLType::IQ3_S, N_EMBD, N_FF));
    std::vector<uint8_t> soa_u0(soa_matrix_bytes(GGMLType::IQ3_S, N_EMBD, N_FF));
    std::vector<uint8_t> soa_d0(soa_matrix_bytes(GGMLType::IQ3_S, N_FF, N_EMBD));
    std::vector<uint8_t> soa_g1(soa_g0.size()), soa_u1(soa_u0.size()), soa_d1(soa_d0.size());
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, rg0.data(), soa_g0.data(), N_EMBD, N_FF), "pack g0");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, ru0.data(), soa_u0.data(), N_EMBD, N_FF), "pack u0");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, rd0.data(), soa_d0.data(), N_FF, N_EMBD), "pack d0");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, rg1.data(), soa_g1.data(), N_EMBD, N_FF), "pack g1");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, ru1.data(), soa_u1.data(), N_EMBD, N_FF), "pack u1");
    CHECK(pack_ggml_matrix_to_soa(GGMLType::IQ3_S, rd1.data(), soa_d1.data(), N_FF, N_EMBD), "pack d1");

    std::vector<uint8_t> ncl_g0(ncl4_matrix_bytes(GGMLType::IQ3_S, N_EMBD, N_FF));
    std::vector<uint8_t> ncl_u0(ncl4_matrix_bytes(GGMLType::IQ3_S, N_EMBD, N_FF));
    std::vector<uint8_t> ncl_d0(ncl4_matrix_bytes(GGMLType::IQ3_S, N_FF, N_EMBD));
    CHECK(pack_soa_matrix_to_ncl4(GGMLType::IQ3_S, soa_g0.data(), ncl_g0.data(), N_EMBD, N_FF), "ncl g0");
    CHECK(pack_soa_matrix_to_ncl4(GGMLType::IQ3_S, soa_u0.data(), ncl_u0.data(), N_EMBD, N_FF), "ncl u0");
    CHECK(pack_soa_matrix_to_ncl4(GGMLType::IQ3_S, soa_d0.data(), ncl_d0.data(), N_FF, N_EMBD), "ncl d0");

    HetColdExpertEngine eng;
    HetThreadPool::Config pcfg{};
    pcfg.enable_20t_capacity = false; pcfg.pin_threads = false; pcfg.spin_before_sleep_us = 200;
    eng.init(pcfg, CpuKernelOptions{}, HetSchedulePolicy::DYNAMIC_STRIDE_STEAL);

    // Layer 0: pure SoA reference; Layer 1: mixed (expert 0 = NCL-4, expert 1 = SoA!)
    ColdLayerExpertTable t_ref{};
    t_ref.gate_type = t_ref.up_type = t_ref.down_type = GGMLType::IQ3_S;
    t_ref.n_embd = N_EMBD; t_ref.n_ff_exp = N_FF; t_ref.n_expert = 2; t_ref.is_soa = true;
    t_ref.gate_ptrs = {soa_g0.data(), soa_g1.data()};
    t_ref.up_ptrs   = {soa_u0.data(), soa_u1.data()};
    t_ref.down_ptrs = {soa_d0.data(), soa_d1.data()};
    eng.register_layer_table(0, std::move(t_ref));

    ColdLayerExpertTable t_mix{};
    t_mix.gate_type = t_mix.up_type = t_mix.down_type = GGMLType::IQ3_S;
    t_mix.n_embd = N_EMBD; t_mix.n_ff_exp = N_FF; t_mix.n_expert = 2; t_mix.is_soa = true;
    t_mix.gate_ptrs = {ncl_g0.data(), soa_g1.data()};
    t_mix.up_ptrs   = {ncl_u0.data(), soa_u1.data()};
    t_mix.down_ptrs = {ncl_d0.data(), soa_d1.data()};
    t_mix.expert_is_ncl4 = {1u, 0u};
    eng.register_layer_table(1, std::move(t_mix));

    MappedDoorbellChannel ch;
    CHECK(ch.init_host_fallback(1), "ch10 init");
    HetDoorbellBlock* blk = ch.slot_host(0);
    auto x0 = make_synthetic_x(N_EMBD, 10601u);
    auto x1 = make_synthetic_x(N_EMBD, 10602u);
    std::memcpy(blk->x_in[0], x0.data(), N_EMBD * sizeof(float));
    std::memcpy(blk->x_in[1], x1.data(), N_EMBD * sizeof(float));

    blk->layer_idx = 0; blk->batch_m = 2; blk->n_cold_jobs = 3;
    blk->use_soa_flag = 1; blk->use_vnni_flag = 0;
    blk->jobs[0] = ColdJobDesc{0, 0, 0, 0};
    blk->jobs[1] = ColdJobDesc{1, 0, 0, 0};
    blk->jobs[2] = ColdJobDesc{0, 1, 1, 0};
    blk->gpu_req_seq.store(1, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "ref doorbell failed");
    std::vector<float> ref_j0(blk->cold_out[0], blk->cold_out[0] + N_EMBD);
    std::vector<float> ref_j2(blk->cold_out[2], blk->cold_out[2] + N_EMBD);

    // Mixed layer FP32: expert 0 -> NCL-4 FP32, expert 1 -> .q4pack SoA FP32!
    blk->layer_idx = 1; blk->use_vnni_flag = 0;
    blk->gpu_req_seq.store(2, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "mixed NCL-4 FP32 doorbell failed");
    CHECK(eng.stats().ncl4_groups_executed == 1u, "expected exactly 1 NCL-4 group executed");
    CHECK(std::memcmp(blk->cold_out[2], ref_j2.data(), N_EMBD * sizeof(float)) == 0,
          "SoA expert in mixed layer drifted!");
    double mix_esq = 0.0, mix_rsq = 0.0;
    for (uint32_t i = 0; i < N_EMBD; ++i) {
        const double d = static_cast<double>(blk->cold_out[0][i]) - static_cast<double>(ref_j0[i]);
        mix_esq += d * d;
        mix_rsq += static_cast<double>(ref_j0[i]) * static_cast<double>(ref_j0[i]);
    }
    const double mix_f32_rel = (mix_rsq > 0.0) ? std::sqrt(mix_esq / mix_rsq) : 0.0;
    CHECK(mix_f32_rel < 1e-6, "Mixed layer NCL-4 FP32 SwiGLU rel_l2 >= 1e-6!");

    // Mixed layer i16_madd (use_vnni_flag=2) + cold_expert_ffn_ncl4 check
    blk->use_vnni_flag = 2;
    blk->gpu_req_seq.store(3, std::memory_order_release);
    CHECK(eng.execute_doorbell_block(*blk), "mixed NCL-4 i16 doorbell failed");
    double esq = 0.0, rsq = 0.0;
    for (uint32_t i = 0; i < N_EMBD; ++i) {
        const double d = static_cast<double>(blk->cold_out[0][i]) - ref_j0[i];
        esq += d * d; rsq += static_cast<double>(ref_j0[i]) * ref_j0[i];
    }
    const double mix_i16_rel = std::sqrt(esq / rsq);
    CHECK(mix_i16_rel < 5e-5, "Mixed layer NCL-4 i16 SwiGLU rel_l2 >= 5e-5!");

    // Verify cold_expert_ffn_ncl4 (prefill_sched.cpp entrypoint) for M=1 FP32 and M=2 i16!
    std::vector<float> y_ffn0(N_EMBD, 0.0f), y_ffn1(N_EMBD, 0.0f);
    const float* fx[2] = {x0.data(), x1.data()};
    float*       fy[2] = {y_ffn0.data(), y_ffn1.data()};
    cold_expert_ffn_ncl4(GGMLType::IQ3_S, ncl_g0.data(), GGMLType::IQ3_S, ncl_u0.data(), GGMLType::IQ3_S, ncl_d0.data(),
                         fx, fy, 1, N_EMBD, N_FF, CpuKernelOptions{false, false});
    double ffn_esq = 0.0;
    for (uint32_t i = 0; i < N_EMBD; ++i) {
        const double d = static_cast<double>(y_ffn0[i]) - static_cast<double>(ref_j0[i]);
        ffn_esq += d * d;
    }
    const double ffn_f32_rel = (mix_rsq > 0.0) ? std::sqrt(ffn_esq / mix_rsq) : 0.0;
    CHECK(ffn_f32_rel < 1e-6, "cold_expert_ffn_ncl4 M=1 FP32 rel_l2 >= 1e-6!");

    cold_expert_ffn_ncl4(GGMLType::IQ3_S, ncl_g0.data(), GGMLType::IQ3_S, ncl_u0.data(), GGMLType::IQ3_S, ncl_d0.data(),
                         fx, fy, 2, N_EMBD, N_FF, CpuKernelOptions{false, true});
    CHECK(std::memcmp(y_ffn0.data(), blk->cold_out[0], N_EMBD * sizeof(float)) == 0,
          "cold_expert_ffn_ncl4 M=2 i16 != doorbell NCL-4 i16!");
    eng.shutdown();
    std::printf("    Mixed doorbell + cold_expert_ffn_ncl4: FP32 rel_l2=%.3e (<1e-6), i16 rel_l2=%.3e (<5e-5)=PASS\n",
                mix_f32_rel, mix_i16_rel);
}

// ---------------------------------------------------------------------------
// TEST 11: Budget-Capped NCL-4 Planner (<= 13.35 GiB across all 6 scenarios) +
//          17-Layer Pure-IQ3_S Zero-Fragmentation Dynamic PCIe Promotion
// ---------------------------------------------------------------------------
void test_ncl4_budget_cap_and_dynamic_promotion() {
    std::printf("[TEST 11/11] Budget-capped NCL-4 (<=13.35 GiB, 6 scenarios) & 17-layer dynamic swap...\n");

    const auto geom = ExpertPlacementPlanner::qwen4_35b_rco_default_geometry();
    uint32_t n_pure_iq3 = 0, n_pure_iq3_s = 0;
    for (const auto& lg : geom) {
        if (lg.is_pure_iq3_layer()) ++n_pure_iq3;
        if (lg.is_pure_iq3_s_layer()) {
            ++n_pure_iq3_s;
            CHECK(lg.triple_bytes() == 1351680ULL, "Pure IQ3_S VRAM bytes != 1,351,680 B");
            CHECK(lg.ncl4_triple_bytes() == 1646592ULL, "Pure IQ3_S NCL-4 bytes != 1,646,592 B");
            CHECK(lg.ncl4_delta_bytes() == 294912ULL, "Pure IQ3_S NCL-4 delta != 294,912 B (+288 KiB)");
        }
    }
    CHECK(n_pure_iq3 == 20u,   "Expected exactly 20 pure-IQ3 layers (5,120 experts)");
    CHECK(n_pure_iq3_s == 17u, "Expected exactly 17 pure-IQ3_S equal-size swap layers (4,352 experts)");

    // 11a. Verify ALL 6 Clean/Game 32K/128K/1M scenarios stay strictly <= 13.35 GiB (< 13.50 GiB red line)!
    struct Scenario {
        const char* name;
        uint64_t vram_cap_mib;
        uint64_t fixed_vram_mib;
        uint64_t fixed_ram_mib;
        double   min_iq3_cov_pct;
    };
    // Base non-KV RAM = 648 MiB (32M tok_embd + 256M PLE + 256M runtime + 104M pinned) + T2 KV / Indexer
    const Scenario scenarios[] = {
        {"Clean-32K",  5800, 3000,  648, 100.0},
        {"Clean-128K", 5800, 2700, 2696, 100.0},
        {"Clean-1M",   5800, 3300, 2184, 100.0},
        {"Game-32K",   4200, 2650, 1160, 100.0},
        {"Game-128K",  4200, 2720, 1928, 100.0},
        {"Game-1M",    4200, 2630, 2120,  90.0},
    };

    for (const auto& sc : scenarios) {
        ExpertPlacementPlanner pl;
        pl.init(geom, 256);
        PlacementBudget b{};
        b.vram_budget_cap_bytes     = sc.vram_cap_mib << 20;
        b.live_free_vram_bytes      = (sc.vram_cap_mib + 1024ULL) << 20;
        b.vram_safety_reserve_bytes = 1024ULL << 20;
        b.fixed_vram_bytes          = sc.fixed_vram_mib << 20;
        b.fixed_ram_bytes           = sc.fixed_ram_mib << 20;
        b.ram_budget_cap_bytes      = 13824ULL << 20;
        b.live_avail_ram_bytes      = 17369ULL << 20;
        b.strategy                  = PlacementStrategy::GLOBAL_FREQ_PER_BYTES; // compact IQ1/IQ2 in VRAM!
        pl.plan_initial(b);

        const auto ns = pl.plan_ncl4_cold_storage(b.fixed_ram_bytes, b.ram_budget_cap_bytes, HET_NCL4_RAM_CAP_BYTES);
        CHECK(pl.verify_zero_duplication_invariants(), "Zero-duplication violated after NCL-4 planning");
        CHECK(ns.within_ram_cap, (std::string("Exceeded 13.35 GiB cap on ") + sc.name).c_str());
        CHECK(ns.projected_total_ram_bytes <= HET_NCL4_RAM_CAP_BYTES, "Projected RAM > 13.35 GiB!");
        CHECK(ns.projected_total_ram_bytes <= (13824ULL << 20), "Projected RAM > 13.50 GiB red line!");
        const double iq3_pct = (ns.n_iq3_cold_total > 0)
                                   ? (100.0 * static_cast<double>(ns.n_iq3_ncl4) / static_cast<double>(ns.n_iq3_cold_total))
                                   : 100.0;
        CHECK(iq3_pct >= sc.min_iq3_cov_pct, (std::string("Pure IQ3 NCL-4 coverage too low on ") + sc.name).c_str());
        std::printf("    %-10s: cold=%u, IQ3_NCL4=%u/%u (%.1f%%), IQ2_NCL4=%u/%u, total_RAM=%.2f GiB (<=13.35 GiB)\n",
                    sc.name, ns.total_ram_cold, ns.n_iq3_ncl4, ns.n_iq3_cold_total, iq3_pct,
                    ns.n_iq2_ncl4, ns.n_iq2_cold_total,
                    static_cast<double>(ns.projected_total_ram_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    // 11b. 17-Layer Pure-IQ3_S Zero-Fragmentation Session-Level Dynamic PCIe Promotion
    ExpertPlacementPlanner dyn_pl;
    dyn_pl.init(geom, 256);
    PlacementBudget db{};
    db.vram_budget_cap_bytes     = 5800ULL << 20;
    db.live_free_vram_bytes      = 6824ULL << 20;
    db.vram_safety_reserve_bytes = 1024ULL << 20;
    db.fixed_vram_bytes          = 3479ULL << 20;
    db.fixed_ram_bytes           = 1500ULL << 20;
    db.strategy                  = PlacementStrategy::BALANCED_PER_LAYER;
    const auto init_sum = dyn_pl.plan_initial(db);
    const auto init_ncl = dyn_pl.plan_ncl4_cold_storage(db.fixed_ram_bytes);
    CHECK(dyn_pl.verify_zero_duplication_invariants(), "Initial dyn planner invariant failed");

    // Pick 1 pure-IQ3_S layer (L07) and identify 8 currently COLD target experts representing a skewed session!
    CHECK(geom[7].is_pure_iq3_s_layer(), "L07 must be pure IQ3_S");
    int32_t session_hot_ids[8];
    uint32_t found = 0;
    for (uint32_t e = 0; e < 256 && found < 8; ++e) {
        if (dyn_pl.location(7, e) == ExpertTier::RAM_COLD) {
            session_hot_ids[found++] = static_cast<int32_t>(e);
        }
    }
    CHECK(found == 8u, "Could not find 8 cold experts in L07");

    DynamicSwapConfig scfg{};
    scfg.max_swaps_per_token = 2;
    scfg.pure_iq3_s_only     = true;
    scfg.allow_cross_layer   = false;
    scfg.cooldown_tokens     = 8;
    dyn_pl.set_dynamic_swap_config(scfg);
    dyn_pl.reset_session_tracker();

    uint32_t total_swaps_committed = 0;
    for (int tok = 0; tok < 32; ++tok) {
        dyn_pl.begin_session_token();
        // Record hits on L07 (pure IQ3_S) AND L01 (IQ1_M/IQ2_XXS - must be ignored by pure_iq3_s_only!)
        dyn_pl.record_session_layer_hits(7, session_hot_ids, 8);
        dyn_pl.record_session_layer_hits(1, session_hot_ids, 8);

        const auto props = dyn_pl.propose_dynamic_swaps();
        CHECK(props.size() <= 2u, "Exceeded max_swaps_per_token=2 cap!");
        for (const auto& p : props) {
            CHECK(geom[p.promote_layer].is_pure_iq3_s_layer(), "Proposed swap outside 17 pure-IQ3_S layers!");
            CHECK(p.promote_layer == p.evict_layer, "Same-layer mode proposed cross-layer swap!");
            CHECK(p.vram_bytes == 1351680ULL && p.ram_ncl4_bytes == 1646592ULL, "Swap bytes mismatch!");
            CHECK(dyn_pl.commit_dynamic_swap(p), "commit_dynamic_swap failed!");
            ++total_swaps_committed;
            // Strict byte & count conservation after EVERY SINGLE swap!
            CHECK(dyn_pl.verify_zero_duplication_invariants(), "Zero-duplication broken after swap!");
            const auto s_now = dyn_pl.summary(db.fixed_ram_bytes);
            const auto n_now = dyn_pl.ncl4_summary(db.fixed_ram_bytes);
            CHECK(s_now.vram_hot_bytes == init_sum.vram_hot_bytes, "VRAM bytes drifted during equal-size swap!");
            CHECK(s_now.ram_cold_bytes == init_sum.ram_cold_bytes, "RAM cold bytes drifted during equal-size swap!");
            CHECK(n_now.ncl4_extra_ram_bytes == init_ncl.ncl4_extra_ram_bytes, "NCL-4 RAM bytes drifted during swap!");
        }
    }
    uint32_t promoted_hits = 0;
    for (int i = 0; i < 8; ++i) {
        if (dyn_pl.location(7, static_cast<uint32_t>(session_hot_ids[i])) == ExpertTier::VRAM_HOT) ++promoted_hits;
    }
    CHECK(promoted_hits == 8u, "All 8 hot session experts should be promoted into VRAM within 32 tokens!");
    CHECK(total_swaps_committed == 8u, "Cooldown/hysteresis should prevent redundant thrash swaps!");

    // Also test cross-layer equal-size swap mode (allow_cross_layer=true across 17 pure-IQ3_S layers)
    scfg.allow_cross_layer = true;
    dyn_pl.set_dynamic_swap_config(scfg);
    int32_t l15_ids[8];
    uint32_t f15 = 0;
    for (uint32_t e = 0; e < 256 && f15 < 8; ++e) {
        if (dyn_pl.location(15, e) == ExpertTier::RAM_COLD) l15_ids[f15++] = static_cast<int32_t>(e);
    }
    dyn_pl.begin_session_token();
    dyn_pl.record_session_layer_hits(15, l15_ids, 8);
    const auto xprops = dyn_pl.propose_dynamic_swaps(2);
    CHECK(xprops.size() == 2u, "Expected 2 equal-size cross-layer proposals");
    for (const auto& xp : xprops) {
        CHECK(dyn_pl.commit_dynamic_swap(xp), "Cross-layer equal-size commit failed");
        CHECK(dyn_pl.verify_zero_duplication_invariants(), "Zero-dup broken after cross-layer swap");
        CHECK(dyn_pl.summary(db.fixed_ram_bytes).vram_hot_bytes == init_sum.vram_hot_bytes, "VRAM drifted on cross-layer swap!");
        CHECK(dyn_pl.ncl4_summary(db.fixed_ram_bytes).ncl4_extra_ram_bytes == init_ncl.ncl4_extra_ram_bytes,
              "NCL-4 RAM drifted on cross-layer swap!");
    }

    // 11c. Default ALL-40-LAYER mixed-format same-layer zero-fragmentation dynamic promotion!
    //      Verify ALL 6 distinct layer quant combos (L00..L39: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S)
    //      swap strictly in-place within each layer with 0 B VRAM/RAM/NCL-4 drift (even under partial-NCL4 Game-1M)!
    DynamicSwapConfig default_cfg{};
    CHECK(default_cfg.pure_iq3_s_only == false, "Default DynamicSwapConfig must enable all 40 layers!");
    CHECK(default_cfg.allow_cross_layer == false, "Default DynamicSwapConfig must enforce same-layer pairing!");

    ExpertPlacementPlanner pl40;
    pl40.init(geom, 256);
    PlacementBudget b40{};
    b40.vram_budget_cap_bytes     = 4200ULL << 20; // Game VRAM cap -> partial-NCL4 mixed cold formats (NCL4 + Q4PACK)!
    b40.live_free_vram_bytes      = 5224ULL << 20;
    b40.vram_safety_reserve_bytes = 1024ULL << 20;
    b40.fixed_vram_bytes          = 2650ULL << 20;
    b40.fixed_ram_bytes           = 1928ULL << 20; // Game-128K RAM -> both NCL4 and Q4PACK cold slots exist!
    b40.strategy                  = PlacementStrategy::BALANCED_PER_LAYER;
    const auto sum40_init = pl40.plan_initial(b40);
    const auto ncl40_init = pl40.plan_ncl4_cold_storage(b40.fixed_ram_bytes, b40.ram_budget_cap_bytes, HET_NCL4_RAM_CAP_BYTES);
    CHECK(ncl40_init.within_ram_cap, "Game-128K balanced NCL-4 exceeded 13.35 GiB!");
    CHECK(ncl40_init.n_ncl4_experts > 0u && ncl40_init.n_q4pack_cold_experts > 0u,
          "Expected mixed NCL-4 + Q4PACK cold slots in Game-128K stress test");

    // Pick 1 representative layer from EVERY distinct quant family across all 40 layers:
    //   L00(IQ2_XXS/IQ3_S), L01(IQ1_M/IQ2_XXS), L02(IQ2_XXS/IQ2_XS), L03(IQ2_S), L07(IQ3_S), L13(IQ3_XXS/IQ3_S), L37(IQ3_XXS)
    const uint32_t mixed_layers[] = {0u, 1u, 2u, 3u, 7u, 13u, 37u};
    int32_t target_cold[7][4];
    for (size_t li = 0; li < 7; ++li) {
        const uint32_t l = mixed_layers[li];
        uint32_t cnt = 0;
        for (uint32_t e = 0; e < 256 && cnt < 4; ++e) {
            if (pl40.location(l, e) == ExpertTier::RAM_COLD) target_cold[li][cnt++] = static_cast<int32_t>(e);
        }
        CHECK(cnt == 4u, "Need 4 cold targets per representative layer");
    }

    uint32_t swaps_per_rep[7] = {};
    uint32_t saw_ncl4_slot = 0, saw_q4pack_slot = 0;
    for (int tok = 0; tok < 40; ++tok) {
        pl40.begin_session_token();
        for (size_t li = 0; li < 7; ++li) {
            pl40.record_session_layer_hits(mixed_layers[li], target_cold[li], 4);
        }
        const auto props40 = pl40.propose_dynamic_swaps(2);
        CHECK(props40.size() <= 2u, "All-40-layer exceeded max_swaps=2!");
        for (const auto& p : props40) {
            CHECK(p.promote_layer == p.evict_layer, "Same-layer mode produced cross-layer swap!");
            CHECK(p.vram_bytes == geom[p.promote_layer].triple_bytes(), "VRAM bytes mismatch!");
            CHECK(p.ram_ncl4_bytes == geom[p.promote_layer].ncl4_triple_bytes(), "RAM NCL-4 bytes mismatch!");
            const ColdStorageFormat exp_fmt = pl40.cold_storage_format(p.promote_layer, p.promote_expert_id);
            CHECK(p.slot_cold_format == exp_fmt, "slot_cold_format mismatch!");
            const uint64_t exp_slot_b = (exp_fmt == ColdStorageFormat::NCL4_COMPACT) ? p.ram_ncl4_bytes : p.vram_bytes;
            CHECK(p.ram_slot_bytes == exp_slot_b, "ram_slot_bytes mismatch!");
            if (exp_fmt == ColdStorageFormat::NCL4_COMPACT) ++saw_ncl4_slot;
            else ++saw_q4pack_slot;

            CHECK(pl40.commit_dynamic_swap(p), "All-40-layer commit_dynamic_swap failed!");
            // Evicted expert must inherit promoted expert's exact cold format -> 0 B RAM/VRAM drift!
            CHECK(pl40.cold_storage_format(p.evict_layer, p.evict_expert_id) == exp_fmt,
                  "Evicted expert did not inherit recycled RAM slot format!");
            CHECK(pl40.verify_zero_duplication_invariants(), "Zero-duplication broken on 40-layer swap!");
            const auto s_cur = pl40.summary(b40.fixed_ram_bytes);
            const auto n_cur = pl40.ncl4_summary(b40.fixed_ram_bytes, b40.ram_budget_cap_bytes, HET_NCL4_RAM_CAP_BYTES);
            CHECK(s_cur.vram_hot_bytes == sum40_init.vram_hot_bytes, "40-layer swap VRAM bytes drifted!");
            CHECK(s_cur.ram_cold_bytes == sum40_init.ram_cold_bytes, "40-layer swap RAM cold bytes drifted!");
            CHECK(n_cur.ncl4_extra_ram_bytes == ncl40_init.ncl4_extra_ram_bytes, "40-layer swap NCL-4 RAM drifted!");
            CHECK(n_cur.projected_total_ram_bytes <= HET_NCL4_RAM_CAP_BYTES, "40-layer swap exceeded 13.35 GiB!");
            for (size_t li = 0; li < 7; ++li) {
                if (p.promote_layer == mixed_layers[li]) ++swaps_per_rep[li];
            }
        }
    }
    for (size_t li = 0; li < 7; ++li) {
        CHECK(swaps_per_rep[li] == 4u, "All 4 hot targets in every representative mixed layer should promote!");
    }
    CHECK(saw_ncl4_slot > 0u && saw_q4pack_slot > 0u,
          "Expected mixed-layer dynamic swaps across BOTH NCL-4 and Q4PACK RAM slots!");

    // Negative safety test: commit_dynamic_swap MUST reject mismatched-geometry cross-layer pair (L01 vs L07)!
    DynamicSwapProposal bad_swap{};
    bad_swap.promote_layer = 1; bad_swap.evict_layer = 7;
    for (uint32_t e = 0; e < 256; ++e) {
        if (pl40.location(1, e) == ExpertTier::RAM_COLD) { bad_swap.promote_expert_id = e; break; }
    }
    for (uint32_t e = 0; e < 256; ++e) {
        if (pl40.location(7, e) == ExpertTier::VRAM_HOT) { bad_swap.evict_expert_id = e; break; }
    }
    CHECK(!pl40.commit_dynamic_swap(bad_swap), "CRITICAL: mismatched-size cross-layer swap (L01 vs L07) was not rejected!");

    std::printf("    Dynamic swap: 17-layer=%u/8 + ALL-40-layer mixed(7 quant families: %u NCL4 + %u Q4PACK slots, 0 B drift)=PASS\n",
                promoted_hits, saw_ncl4_slot, saw_q4pack_slot);
}

} // namespace

int main() {
    std::printf("=== qwen4-native Phase 2 WP-C Unit Test Suite (het_pool + ops_cpu_avx2) ===\n");
    test_soa_pack_unpack_bijection();
    test_avx2_soa_parity_vs_phase1();
    test_batched_m1_to_m4_bit_identical();
    test_14t_asymmetric_partition_and_pool();
    test_doorbell_dedup_and_100run_determinism();
    test_zero_duplication_planner_and_coupled_eviction();
    test_optional_vnni_default_off_and_accuracy();
    test_i16_madd_accuracy_m4_parity_and_decode_20t();
    test_i16_outliers_starvation_safe_and_adaptive_6p();
    test_ncl4_compact_bijection_and_dual_kernels();
    test_ncl4_budget_cap_and_dynamic_promotion();

    if (g_failures == 0) {
        std::printf("=== ALL 11 WP-C UNIT TEST SUITES PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== WP-C UNIT TESTS FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}
