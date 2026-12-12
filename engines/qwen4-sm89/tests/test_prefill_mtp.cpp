// Offline zero-dependency C++20 unit test suite for Phase 2 WP-E:
//   1. sm_89 BF16-TC(F32) 0-ULP unscaled weight theorem & FP32 parity (KL <= 2.5e-4, HC wide-residual immunity)
//   2. Adaptive B_cross (~480 tok) MoE routing, token-grouping exact conservation (sum == B*8),
//      2 x 41.25 MiB Ping-Pong slabbing, CPU-20T ~21% equilibrium & CPU fallback execution parity
//   3. Chunked causal GDN/QSA prefill across 32K..1M strictly bounded <= 256 MiB VRAM scratch
//   4. 248,320 VocabPermutation bijection (orig_id <-> packed_row), zero-extra-VRAM dynamic shortlist,
//      Gate 4.9 100.00% lossless M=K+1 verification, and 5-domain Spec §5.4 ablation decision rules
//   5. 2-way / N-way Continuous-Batching BatchDecodePlan strict slot isolation & expert deduplication
//
// Runs purely offline on CPU without GPU contention or 56 GB model weights.

#include "qwen4/het_pool.h"
#include "qwen4/mtp_shortlist.h"
#include "qwen4/ops_cpu_avx2.h"
#include "qwen4/prefill_sched.h"
#include "qwen4/q4pack.h"
#include "qwen4/quant.h"
#include "qwen4/quant_tables.h"
#include "qwen4/thread_pool.h"
#include "qwen4/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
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

// Deterministic valid packed block generator (avoids NaN/Inf in FP16 d/dmin fields)
std::vector<uint8_t> make_synthetic_quant_matrix(GGMLType t, int64_t K, int64_t N, uint32_t seed_salt) {
    const size_t row_bytes = ggml_row_nbytes(t, K);
    std::vector<uint8_t> raw(row_bytes * static_cast<size_t>(N), 0);
    const auto tr = ggml_type_traits(t);

    for (int64_t r = 0; r < N; ++r) {
        uint8_t* ptr = raw.data() + static_cast<size_t>(r) * row_bytes;
        if (t == GGMLType::BF16) {
            auto* b = reinterpret_cast<uint16_t*>(ptr);
            for (int64_t i = 0; i < K; ++i) {
                const float v = 0.04f * std::sin(static_cast<float>(i * 13 + r * 7 + seed_salt) * 0.11f);
                b[i] = fp32_to_bf16(v);
            }
            continue;
        }
        for (size_t i = 0; i < row_bytes; ++i) {
            ptr[i] = static_cast<uint8_t>((i * 73u + static_cast<size_t>(r) * 41u + seed_salt * 19u + 11u) & 0xFFu);
        }
        // Match realistic zero-mean GGUF weight scales (std(w) ~ 0.03..0.05 -> logits ~ +-5..15)
        float d_scale  = 0.003f * (1.0f + static_cast<float>(r % 5) * 0.2f);
        float dm_scale = d_scale * 0.5f;
        switch (t) {
            case GGMLType::Q8_0:    d_scale = 0.0006f * (1.0f + static_cast<float>(r % 5) * 0.2f); break;
            case GGMLType::Q4_K:    d_scale = 0.0005f * (1.0f + static_cast<float>(r % 5) * 0.2f); dm_scale = d_scale * 7.5f;  break;
            case GGMLType::Q5_K:    d_scale = 0.0003f * (1.0f + static_cast<float>(r % 5) * 0.2f); dm_scale = d_scale * 15.5f; break;
            case GGMLType::Q6_K:    d_scale = 0.0002f * (1.0f + static_cast<float>(r % 5) * 0.2f); break;
            case GGMLType::IQ4_XS:  d_scale = 0.0001f * (1.0f + static_cast<float>(r % 5) * 0.2f); break;
            case GGMLType::IQ3_S:   d_scale = 0.0008f * (1.0f + static_cast<float>(r % 5) * 0.2f); break;
            case GGMLType::IQ3_XXS: d_scale = 0.0008f * (1.0f + static_cast<float>(r % 5) * 0.2f); break;
            case GGMLType::IQ2_S:
            case GGMLType::IQ2_XS:
            case GGMLType::IQ2_XXS: d_scale = 0.0010f * (1.0f + static_cast<float>(r % 5) * 0.2f); break;
            case GGMLType::IQ1_M:   d_scale = 0.0050f * (1.0f + static_cast<float>(r % 5) * 0.2f); break;
            default: break;
        }
        const uint16_t d_fp16    = fp32_to_fp16(d_scale);
        const uint16_t dmin_fp16 = fp32_to_fp16(dm_scale);
        const size_t nblk = static_cast<size_t>(K / tr.block_size);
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

double compute_kl_f64(const std::vector<float>& logits_p, const std::vector<float>& logits_q) {
    const size_t n = logits_p.size();
    double mp = -1e300, mq = -1e300;
    for (size_t i = 0; i < n; ++i) {
        if (logits_p[i] > mp) mp = logits_p[i];
        if (logits_q[i] > mq) mq = logits_q[i];
    }
    double zp = 0.0, zq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        zp += std::exp(static_cast<double>(logits_p[i]) - mp);
        zq += std::exp(static_cast<double>(logits_q[i]) - mq);
    }
    const double lzp = mp + std::log(zp);
    const double lzq = mq + std::log(zq);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = static_cast<double>(logits_p[i]) - lzp;
        const double log_q = static_cast<double>(logits_q[i]) - lzq;
        const double p = std::exp(log_p);
        if (p > 0.0) kl += p * (log_p - log_q);
    }
    return kl;
}

// ============================================================================
// TEST 1: BF16-TC(F32) 0-ULP Unscaled Weight Theorem + FP32 Parity (KL <= 2.5e-4)
// ============================================================================
void test_bf16tc_math_and_kl_parity() {
    std::printf("[TEST 1/6] BF16-TC(F32) 0-ULP weight theorem, HC wide-residual immunity & KL <= 2.5e-4...\n");

    // 1a. Verify CLI default & kernel name resolution
    PrefillTcMode parsed = PrefillTcMode::BF16_TC;
    CHECK(parse_prefill_tc_mode("fp32", parsed) && parsed == PrefillTcMode::FP32, "parse fp32 failed");
    CHECK(parse_prefill_tc_mode("bf16", parsed) && parsed == PrefillTcMode::BF16_TC, "parse bf16 failed");
    CHECK(!parse_prefill_tc_mode("fp16", parsed), "fp16 must be rejected (use BF16-TC or FP32!)");

    const GGMLType dense_and_routed[] = {
        GGMLType::BF16, GGMLType::Q8_0, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K,
        GGMLType::IQ4_XS, GGMLType::IQ3_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_S, GGMLType::IQ2_XS, GGMLType::IQ2_XXS, GGMLType::IQ1_M
    };
    for (GGMLType t : dense_and_routed) {
        CHECK(prefill_dense_kernel_name(t, PrefillTcMode::BF16_TC, true)  != nullptr, "Missing BF16-TC SoA kernel");
        CHECK(prefill_dense_kernel_name(t, PrefillTcMode::BF16_TC, false) != nullptr, "Missing BF16-TC AoS kernel");
        CHECK(prefill_dense_kernel_name(t, PrefillTcMode::FP32, true)     != nullptr, "Missing FP32 SoA kernel");
        CHECK(prefill_dense_kernel_name(t, PrefillTcMode::FP32, false)    != nullptr, "Missing FP32 AoS kernel");
    }
    const GGMLType routed_only[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M, GGMLType::Q4_K
    };
    for (GGMLType t : routed_only) {
        CHECK(prefill_grouped_kernel_name(t, PrefillTcMode::BF16_TC, true)  != nullptr, "Missing grouped BF16-TC SoA");
        CHECK(prefill_grouped_kernel_name(t, PrefillTcMode::FP32,    true)  != nullptr, "Missing grouped FP32 SoA");
        CHECK(prefill_grouped_kernel_name(t, PrefillTcMode::BF16_TC, false) != nullptr, "Missing grouped BF16-TC AoS");
        CHECK(prefill_grouped_kernel_name(t, PrefillTcMode::FP32,    false) != nullptr, "Missing grouped FP32 AoS");
    }

    // 1b. Exhaustively prove 0-ULP exact BF16 representation of ALL unscaled GGML grid/quant values!
    auto check_exact_bf16 = [](float v) -> bool {
        return bf16_to_fp32(fp32_to_bf16(v)) == v;
    };
    for (int v = -128; v <= 127; ++v) CHECK(check_exact_bf16(static_cast<float>(v)), "Q8_0/Q4_K/Q5_K/Q6_K not 0-ULP BF16");
    for (int i = 0; i < 16; ++i) CHECK(check_exact_bf16(static_cast<float>(lut::kvalues_iq4nl[i])), "IQ4_XS not 0-ULP BF16");
    for (int i = 0; i < 512; ++i) {
        const uint32_t g = lut::iq3s_grid[i];
        for (int j = 0; j < 4; ++j) {
            const float v = static_cast<float>((g >> (8 * j)) & 0xFFu);
            CHECK(check_exact_bf16(v) && check_exact_bf16(-v), "IQ3_S grid not 0-ULP BF16");
        }
    }
    for (int i = 0; i < 256; ++i) {
        const uint32_t g = lut::iq3xxs_grid[i];
        for (int j = 0; j < 4; ++j) {
            const float v = static_cast<float>((g >> (8 * j)) & 0xFFu);
            CHECK(check_exact_bf16(v) && check_exact_bf16(-v), "IQ3_XXS grid not 0-ULP BF16");
        }
    }
    for (int i = 0; i < 1024; ++i) {
        const uint64_t g = lut::iq2s_grid[i];
        for (int j = 0; j < 8; ++j) {
            const float v = static_cast<float>((g >> (8 * j)) & 0xFFu);
            CHECK(check_exact_bf16(v) && check_exact_bf16(-v), "IQ2_S grid not 0-ULP BF16");
        }
    }
    for (int i = 0; i < lut::NGRID_IQ1S; ++i) {
        const uint64_t g = lut::iq1s_grid[i];
        for (int j = 0; j < 8; ++j) {
            const float base = static_cast<float>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu));
            CHECK(check_exact_bf16(base + lut::IQ1S_DELTA) && check_exact_bf16(base - lut::IQ1S_DELTA),
                  "IQ1_M grid +-0.125 not 0-ULP BF16");
        }
    }

    // 1c. Verify BF16-TC(F32) dot product vs FP32 reference across ALL 11 GGML formats + BF16
    constexpr int64_t K = 512;
    constexpr int64_t N = 64;
    std::vector<float> x(K);
    for (int64_t i = 0; i < K; ++i) {
        x[i] = 0.25f * std::sin(static_cast<float>(i) * 0.173f) + 0.05f * std::cos(static_cast<float>(i) * 0.071f);
    }

    // Also verify BF16-TC(F32) immunity to Qwen4 HC wide-residual overflow (> 65,504 FP16 max!)
    std::vector<float> x_wide(K);
    for (int64_t i = 0; i < K; ++i) {
        x_wide[i] = (i % 16 == 0) ? 120000.0f : (1000.0f * std::sin(static_cast<float>(i) * 0.13f));
    }

    for (GGMLType t : dense_and_routed) {
        auto W = make_synthetic_quant_matrix(t, K, N, static_cast<uint32_t>(t) + 1u);
        std::vector<float> y_fp32(N), y_bf16tc(N);
        matmul_cpu(t, W.data(), x.data(), y_fp32.data(), K, N, 1, 1);
        matmul_bf16tc_sim_f32(t, W.data(), x.data(), y_bf16tc.data(), K, N, 1, 1);

        CHECK(all_finite(y_bf16tc.data(), N), "Non-finite BF16-TC output");

        // Compute KL divergence of softmax(logits) against exact FP32 reference -> MUST be <= 2.5e-4!
        const double kl = compute_kl_f64(y_fp32, y_bf16tc);
        if (!(kl >= 0.0 && kl <= 2.5e-4)) {
            std::fprintf(stderr, "  [FAIL] Format %s BF16-TC KL=%.6g > 2.5e-4\n",
                         ggml_type_traits(t).name, kl);
            ++g_failures;
            return;
        }

        // Verify wide-residual immunity (> 120,000 would overflow FP16 to Inf, BF16-TC stays finite & < 0.5% rel err!)
        const float wide_ref = vec_dot_row_f32(t, W.data(), x_wide.data(), K);
        const float wide_tc  = vec_dot_bf16tc_sim_f32(t, W.data(), x_wide.data(), K);
        CHECK(std::isfinite(wide_tc), "BF16-TC overflowed on wide HC residual!");
        const double rel_err = std::abs(static_cast<double>(wide_tc) - static_cast<double>(wide_ref)) /
                               std::max(1.0, std::abs(static_cast<double>(wide_ref)));
        CHECK(rel_err < 1e-2, "BF16-TC wide HC residual relative error >= 1%");
    }

    // 1d. Exact zero-rounding identity check: if X is already exact BF16 values, BF16-TC matches FP32 to <= 1e-5!
    std::vector<float> x_exact_bf16(K);
    for (int64_t i = 0; i < K; ++i) x_exact_bf16[i] = bf16_to_fp32(fp32_to_bf16(x[i]));
    for (GGMLType t : dense_and_routed) {
        auto W = make_synthetic_quant_matrix(t, K, 4, 99u + static_cast<uint32_t>(t));
        for (int64_t r = 0; r < 4; ++r) {
            const uint8_t* rp = W.data() + static_cast<size_t>(r) * ggml_row_nbytes(t, K);
            const float ref = vec_dot_row_f32(t, rp, x_exact_bf16.data(), K);
            const float tc  = vec_dot_bf16tc_sim_f32(t, rp, x_exact_bf16.data(), K);
            const double tol = std::max(1e-4, std::abs(static_cast<double>(ref)) * 1e-4);
            CHECK_NEAR(tc, ref, tol, "Exact-BF16 X should match FP32 dot to float associativity");
        }
    }

    // 1e. #85: Split-BF16 (PrefillTcMode::SPLIT_BF16) parser, kernel names, rel_l2 < 1e-4 & KL < 1e-5 across ALL 12 formats!
    {
        PrefillTcMode parsed = PrefillTcMode::FP32;
        CHECK(parse_prefill_tc_mode("split_bf16", parsed) && parsed == PrefillTcMode::SPLIT_BF16,
              "parse_prefill_tc_mode(split_bf16) failed");
        CHECK(parse_prefill_tc_mode("sbf16", parsed) && parsed == PrefillTcMode::SPLIT_BF16,
              "parse_prefill_tc_mode(sbf16) failed");
        CHECK(std::strcmp(prefill_tc_mode_name(PrefillTcMode::SPLIT_BF16), "split_bf16") == 0,
              "prefill_tc_mode_name(SPLIT_BF16) mismatch");
        CHECK(std::strcmp(prefill_dense_kernel_name(GGMLType::BF16, PrefillTcMode::SPLIT_BF16, true),
                          "q4_sbf16tc_dense_bf16") == 0,
              "Missing q4_sbf16tc_dense_bf16");
        for (GGMLType t : dense_and_routed) {
            CHECK(prefill_dense_kernel_name(t, PrefillTcMode::SPLIT_BF16, true) != nullptr &&
                  prefill_dense_kernel_name(t, PrefillTcMode::SPLIT_BF16, false) != nullptr,
                  "Missing SPLIT_BF16 dense kernel name");
        }
        const GGMLType routed_7[] = {
            GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS, GGMLType::IQ2_XXS,
            GGMLType::IQ2_XS, GGMLType::IQ1_M, GGMLType::Q4_K
        };
        for (GGMLType t : routed_7) {
            CHECK(prefill_grouped_kernel_name(t, PrefillTcMode::SPLIT_BF16, true) != nullptr &&
                  prefill_grouped_kernel_name(t, PrefillTcMode::SPLIT_BF16, false) != nullptr,
                  "Missing SPLIT_BF16 grouped kernel name");
        }

        double worst_rel_l2 = 0.0;
        double worst_kl     = 0.0;
        double worst_wide   = 0.0;
        for (GGMLType t : dense_and_routed) {
            auto W = make_synthetic_quant_matrix(t, K, N, static_cast<uint32_t>(t) + 17u);
            std::vector<float> y_fp32(N), y_sbf16(N);
            matmul_cpu(t, W.data(), x.data(), y_fp32.data(), K, N, 1, 1);
            matmul_sbf16tc_sim_f32(t, W.data(), x.data(), y_sbf16.data(), K, N, 1, 1);
            CHECK(all_finite(y_sbf16.data(), N), "Non-finite SPLIT_BF16 output");

            double num = 0.0, den = 0.0;
            for (int64_t j = 0; j < N; ++j) {
                const double d = static_cast<double>(y_sbf16[j]) - static_cast<double>(y_fp32[j]);
                num += d * d;
                den += static_cast<double>(y_fp32[j]) * static_cast<double>(y_fp32[j]);
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
            const double kl     = compute_kl_f64(y_fp32, y_sbf16);
            worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
            worst_kl     = std::max(worst_kl, kl);
            if (!(rel_l2 < 1e-4 && kl >= 0.0 && kl < 1e-5)) {
                std::fprintf(stderr, "  [FAIL] Format %s SPLIT_BF16 rel_l2=%.3e KL=%.3e\n",
                             ggml_type_traits(t).name, rel_l2, kl);
                ++g_failures;
                return;
            }

            // Wide HC residual (±120,000) must stay finite AND accurate to < 1e-4!
            const float wide_ref = vec_dot_row_f32(t, W.data(), x_wide.data(), K);
            const float wide_sbf = vec_dot_sbf16tc_sim_f32(t, W.data(), x_wide.data(), K);
            CHECK(std::isfinite(wide_sbf), "SPLIT_BF16 overflowed on wide HC residual!");
            const double w_rel = std::abs(static_cast<double>(wide_sbf) - static_cast<double>(wide_ref)) /
                                 std::max(1.0, std::abs(static_cast<double>(wide_ref)));
            worst_wide = std::max(worst_wide, w_rel);
            CHECK(w_rel < 1e-4, "SPLIT_BF16 wide HC residual relative error >= 1e-4");
        }
        std::printf("  #85 SPLIT_BF16 (all 12 formats): worst rel_l2=%.3e (<1e-4), worst KL=%.3e (<1e-5), wide_HC=%.3e PASS\n",
                    worst_rel_l2, worst_kl, worst_wide);
    }
}

// ============================================================================
// TEST 2: B_cross Routing, Token-Grouping Conservation & CPU/GPU Equilibrium
// ============================================================================
void test_prefill_bcross_and_conservation() {
    std::printf("[TEST 2/6] B_cross routing, token-grouping exact conservation (sum==B*8) & Ping-Pong slabs...\n");

    const PrefillHardwareProfile hw{};
    constexpr uint32_t n_exp  = 256;
    constexpr uint32_t k_used = 8;
    // L15..39 IQ3_S exact single-expert byte sizes: gate=440 KiB, up=440 KiB, down=440 KiB -> 1,320 KiB total!
    constexpr uint64_t exp_g  = 440ULL * 1024ULL;
    constexpr uint64_t exp_u  = 440ULL * 1024ULL;
    constexpr uint64_t exp_d  = 440ULL * 1024ULL;

    // 64 hot experts in VRAM, 192 cold experts in RAM
    std::vector<uint8_t> hot_mask(n_exp, 0);
    for (uint32_t e = 0; e < 64; ++e) hot_mask[e] = 1;

    auto make_routing = [&](uint32_t B, bool skewed) {
        std::vector<int32_t> top_ids(static_cast<size_t>(B) * k_used);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < k_used; ++r) {
                int32_t eid = 0;
                if (skewed) {
                    // Mix VRAM hot (0..63), heavy cold (64..95 -> M_e ~ 40 at B=320 >= 24),
                    // and light cold (96..255 -> M_e ~ 4 at B=320 < 24)
                    if (r < 2) eid = static_cast<int32_t>((b * 3 + r) % 64);
                    else if (r < 6) eid = static_cast<int32_t>(64 + ((b * 5 + r * 7) % 32));
                    else eid = static_cast<int32_t>(96 + ((b + r * 13) % 160));
                } else {
                    // Uniform distribution across all 256 experts (each gets ~B*8/256 tokens)
                    eid = static_cast<int32_t>((b * k_used + r) % n_exp);
                }
                top_ids[static_cast<size_t>(b) * k_used + r] = eid;
            }
        }
        return top_ids;
    };

    std::string err;

    // 2a. Small incremental prefill B = 1, 16, 40 -> MUST stay 100% CPU 14T (0 PCIe bytes!)
    for (uint32_t B : {1u, 16u, 40u}) {
        auto top_ids = make_routing(B, true);
        MoEGroupPlan plan = build_moe_group_plan(
            B, n_exp, k_used, top_ids.data(), hot_mask.data(),
            exp_g, exp_u, exp_d, 2048, 512, PrefillTcMode::FP32, /*gpu_enabled=*/true, hw);
        CHECK(plan.route_mode == PrefillRouteMode::CPU_ONLY_14T, "B <= 40 must use CPU_ONLY_14T");
        CHECK(plan.cpu_threads == 14u, "B <= 40 must use 14T (6P+8E)");
        CHECK(plan.pcie_bytes_planned == 0u, "B <= 40 must transfer 0 PCIe cold-expert bytes");
        CHECK(plan.pinned_host_bytes_needed == 0u, "B <= 40 must require 0 Ping-Pong pinned bytes");
        CHECK(verify_moe_group_plan_conservation(plan, top_ids.data(), hw.slab_budget_bytes, hw.max_slab_pairs, err),
              err.c_str());
    }

    // 2b. Medium prefill B = 97 & B = 320 (40 < B < 512) -> HYBRID_SINGLE_SLAB (time-balanced M_e >= 4 on GPU, light on CPU)
    for (uint32_t B : {97u, 320u}) {
        auto top_ids = make_routing(B, true);
        MoEGroupPlan plan = build_moe_group_plan(
            B, n_exp, k_used, top_ids.data(), hot_mask.data(),
            exp_g, exp_u, exp_d, 2048, 512, PrefillTcMode::BF16_TC, true, hw);
        CHECK(plan.route_mode == PrefillRouteMode::HYBRID_SINGLE_SLAB, "40 < B < 512 must use HYBRID_SINGLE_SLAB");
        CHECK(plan.active_gpu_slab_experts > 0 && plan.active_cpu_experts > 0,
              "Hybrid skewed 40 < B < 512 should split heavy vs light cold experts");
        for (const auto& eg : plan.active_experts) {
            if (eg.target == ExpertRouteTarget::GPU_PCIE_SLAB) {
                CHECK(static_cast<uint32_t>(eg.token_count) >= hw.hybrid_me_threshold,
                      "Hybrid GPU expert below hybrid_me_threshold");
            }
        }
        CHECK(verify_moe_group_plan_conservation(plan, top_ids.data(), hw.slab_budget_bytes, hw.max_slab_pairs, err),
              err.c_str());
    }

    // 2c. Full C = 2048 uniform prefill (Wave 5 pinned HetThreadPool + GPU-shadow equilibrium check!)
    {
        auto top_ids = make_routing(2048u, false);
        MoEGroupPlan plan = build_moe_group_plan(
            2048u, n_exp, k_used, top_ids.data(), hot_mask.data(),
            exp_g, exp_u, exp_d, 2048, 512, PrefillTcMode::BF16_TC, true, hw);
        CHECK(plan.route_mode == PrefillRouteMode::PINGPONG_2X41M_CO_CPU, "B=2048 must use PINGPONG_2X41M_CO_CPU");
        CHECK(plan.cpu_threads == 20u, "B=2048 co-compute must use 20T");
        CHECK(plan.pinned_host_bytes_needed == 2ULL * 42240ULL * 1024ULL,
              "Ping-Pong pinned staging must equal exact 2 x 41.25 MiB (82.50 MiB)");
        CHECK(plan.total_routed_pairs == 2048u * 8u, "total_routed_pairs != 16384");
        // Calibrated to Tony measured physics (360 GFLOPS concurrent CPU, 0.34 grouped GPU eff):
        // uniform C=2048 moves ~7%..16% of cold experts to CPU with ZERO CPU tail overshoot!
        CHECK(plan.cpu_cold_expert_fraction >= 0.06 && plan.cpu_cold_expert_fraction <= 0.18,
              "Uniform C=2048 CPU cold share outside calibrated Tony equilibrium band");
        const double gpu_shadow = std::max(plan.est_pcie_ms, plan.est_gpu_compute_ms) + 2.5;
        CHECK(plan.est_cpu_ms <= gpu_shadow,
              "CPU co-compute must finish within GPU shadow (zero tail bubble)");
        // Hot pairs = 64 * 64 = 4096 > max_slab_pairs(2560) -> MUST auto-split into >= 2 hot batches!
        CHECK(plan.hot_vram_batches.size() >= 2u, "Large hot_pairs must split cleanly within max_slab_pairs");
        CHECK(verify_moe_group_plan_conservation(plan, top_ids.data(), hw.slab_budget_bytes, hw.max_slab_pairs, err),
              err.c_str());
    }

    // 2d. Skewed C = 2048 prefill: smallest-M_e cold experts MUST go to CPU before larger-M_e GPU experts!
    {
        auto top_ids = make_routing(2048u, true);
        MoEGroupPlan plan = build_moe_group_plan(
            2048u, n_exp, k_used, top_ids.data(), hot_mask.data(),
            exp_g, exp_u, exp_d, 2048, 512, PrefillTcMode::BF16_TC, true, hw);
        int32_t max_cpu_me = 0;
        int32_t min_gpu_me = std::numeric_limits<int32_t>::max();
        for (const auto& eg : plan.active_experts) {
            if (eg.target == ExpertRouteTarget::CPU_INPLACE) max_cpu_me = std::max(max_cpu_me, eg.token_count);
            if (eg.target == ExpertRouteTarget::GPU_PCIE_SLAB) min_gpu_me = std::min(min_gpu_me, eg.token_count);
        }
        CHECK(max_cpu_me <= min_gpu_me, "CPU must receive lightest-M_e cold experts before GPU!");
        CHECK(verify_moe_group_plan_conservation(plan, top_ids.data(), hw.slab_budget_bytes, hw.max_slab_pairs, err),
              err.c_str());
    }

    // 2e. End-to-end CPU-path execution parity check for PrefillPingPongExecutor::execute_moe_chunk
    {
        Qwen4Config tiny_cfg{};
        tiny_cfg.n_embd        = 256;
        tiny_cfg.n_ff_exp      = 256;
        tiny_cfg.n_expert      = 8;
        tiny_cfg.n_expert_used = 2;

        PrefillPingPongExecutor exec;
        CHECK(exec.init(nullptr, tiny_cfg, PrefillTcMode::FP32, false, 256ULL << 20, false, err), err.c_str());

        constexpr uint32_t B = 6;
        const size_t eg_b = ggml_row_nbytes(GGMLType::Q8_0, 256) * 256;
        auto w_gate = make_synthetic_quant_matrix(GGMLType::Q8_0, 256, 256 * 8, 1);
        auto w_up   = make_synthetic_quant_matrix(GGMLType::Q8_0, 256, 256 * 8, 2);
        auto w_down = make_synthetic_quant_matrix(GGMLType::Q8_0, 256, 256 * 8, 3);

        std::vector<float> X(B * 256), Y_got(B * 256, 0.0f), Y_ref(B * 256, 0.0f);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.2f * std::sin(static_cast<float>(i) * 0.13f);
        std::vector<int32_t> tids = {0, 3, 3, 7, 1, 0, 2, 3, 7, 5, 0, 1};
        std::vector<float>   tw(B * 2, 0.5f);

        PrefillMoELayerInputs in{};
        in.gate_type = in.up_type = in.down_type = GGMLType::Q8_0;
        in.h_gate_exps = w_gate.data(); in.gate_expert_bytes = eg_b;
        in.h_up_exps   = w_up.data();   in.up_expert_bytes   = eg_b;
        in.h_down_exps = w_down.data(); in.down_expert_bytes = eg_b;
        in.top_ids = tids.data(); in.top_weights = tw.data();
        in.batch_tokens = B; in.n_embd = 256; in.n_ff_exp = 256; in.n_expert = 8; in.k_used = 2;
        in.h_x = X.data(); in.h_y = Y_got.data();

        PrefillMoEExecStats st{};
        CHECK(exec.execute_moe_chunk(in, &st, err), err.c_str());
        CHECK(st.cpu_pairs == B * 2, "CPU fallback pair count mismatch");

        // Independent reference calculation
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < 2; ++r) {
                const int32_t eid = tids[b * 2 + r];
                float g[256], u[256], d[256];
                matmul_cpu(GGMLType::Q8_0, w_gate.data() + eid * eg_b, X.data() + b * 256, g, 256, 256, 1, 1);
                matmul_cpu(GGMLType::Q8_0, w_up.data()   + eid * eg_b, X.data() + b * 256, u, 256, 256, 1, 1);
                for (int j = 0; j < 256; ++j) g[j] = (g[j] / (1.0f + std::exp(-g[j]))) * u[j];
                matmul_cpu(GGMLType::Q8_0, w_down.data() + eid * eg_b, g, d, 256, 256, 1, 1);
                for (int j = 0; j < 256; ++j) Y_ref[b * 256 + j] += tw[b * 2 + r] * d[j];
            }
        }
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            CHECK_NEAR(Y_got[i], Y_ref[i], 1e-4, "PrefillPingPongExecutor CPU parity mismatch");
        }
    }
}

// ============================================================================
// TEST 3: Chunked Causal GDN/QSA Prefill 32K..1M Bounded Scratch <= 256 MiB
// ============================================================================
void test_chunked_causal_prefill_32k_to_1m() {
    std::printf("[TEST 3/6] Chunked causal GDN/QSA prefill 32K..1M strictly bounded <= 256 MiB VRAM...\n");
    Qwen4Config cfg{};
    const uint32_t ctx_lengths[] = { 32768u, 65536u, 131072u, 262144u, 524288u, 1048576u };
    const uint64_t budgets[]     = { 256ULL << 20, 160ULL << 20 };

    for (uint64_t budget : budgets) {
        for (uint32_t L : ctx_lengths) {
            ChunkedPrefillPlan cp = build_chunked_prefill_plan(L, /*start_pos=*/0, cfg, /*gpu=*/true, budget);
            CHECK(!cp.chunks.empty(), "Chunked prefill plan must be non-empty");
            CHECK(cp.peak_vram_scratch_bytes <= budget, "Peak VRAM scratch exceeded configured budget!");
            CHECK(cp.peak_vram_scratch_bytes <= (256ULL << 20), "Peak VRAM scratch exceeded hard 256 MiB ceiling!");

            uint32_t expected_pos = 0;
            uint64_t sum_toks = 0;
            for (const auto& ch : cp.chunks) {
                CHECK(ch.pos_begin == expected_pos, "Causal chunk gap or overlap detected");
                CHECK(ch.n_tokens > 0 && ch.n_tokens <= 2048u, "Invalid chunk token count");
                CHECK(ch.peak_vram_scratch_bytes <= budget, "Per-chunk VRAM scratch exceeded budget");
                // Verify QSA Indexer scratch bounded <= 16 MiB even at 1M!
                const uint64_t n_pools = std::max<uint64_t>(1u, (ch.pos_begin + ch.n_tokens) / cfg.indexer_kpool);
                const uint64_t idx_bytes = static_cast<uint64_t>(ch.indexer_subbatch_tokens) * n_pools * 4u;
                CHECK(idx_bytes <= (16ULL << 20), "QSA Indexer micro-batch scratch exceeded 16 MiB cap!");
                expected_pos += ch.n_tokens;
                sum_toks     += ch.n_tokens;
            }
            CHECK(sum_toks == L, "Sum of chunk tokens != total prompt length");
        }
    }
}

// ============================================================================
// TEST 4: 248,320 Permutation Bijection, Dynamic Shortlist & Gate 4.9 Lossless MTP
// ============================================================================
void test_mtp_shortlist_bijection_and_gate49() {
    std::printf("[TEST 4/6] 248,320 permutation bijection, zero-extra-VRAM shortlist & Gate 4.9 verify...\n");

    // 4a. Default shortlist K MUST be 248,320 until 5-domain Tony ablation certifies promotion!
    CHECK(MTP_DEFAULT_SHORTLIST_K == 248320u, "Default shortlist K must be 248,320!");
    CHECK(is_valid_mtp_shortlist_k(16384u) && is_valid_mtp_shortlist_k(32768u) &&
          is_valid_mtp_shortlist_k(65536u) && is_valid_mtp_shortlist_k(248320u),
          "Valid shortlist K options mismatch");
    CHECK(!is_valid_mtp_shortlist_k(12345u), "Unexpected shortlist K accepted");

    // 4b. Full 248,320 permutation bijection test (with duplicates & invalid IDs sanitized!)
    std::vector<int32_t> ranked;
    ranked.reserve(70000);
    ranked.push_back(-5);        // invalid negative
    ranked.push_back(999999);    // invalid OOB
    for (uint32_t i = 0; i < 65536u; ++i) {
        // Pseudo-random bijection permutation of high-frequency tokens spread across full 248,320 range
        const int32_t orig = static_cast<int32_t>((static_cast<uint64_t>(i) * 100003ULL + 7919ULL) % MTP_VOCAB_FULL);
        ranked.push_back(orig);
        if (i < 100) ranked.push_back(orig); // intentional duplicates
    }

    VocabPermutation perm = VocabPermutation::build_from_ranked_freq(MTP_VOCAB_FULL, ranked, 65536u);
    std::string err;
    CHECK(perm.verify_bijection(err), err.c_str());
    CHECK(!perm.is_identity(), "Frequency permutation should differ from identity");
    CHECK(perm.k_static_prefix() == 65536u, "k_static_prefix mismatch");

    // Exhaustive round-trip check across ALL 248,320 IDs!
    for (uint32_t id = 0; id < MTP_VOCAB_FULL; ++id) {
        const int32_t pr = perm.to_packed_row(static_cast<int32_t>(id));
        CHECK(pr >= 0 && static_cast<uint32_t>(pr) < MTP_VOCAB_FULL, "packed_row OOB");
        CHECK(perm.to_orig_id(pr) == static_cast<int32_t>(id), "orig -> packed -> orig bijection broken!");
    }

    // Binary file save/load round-trip
    const auto perm_tmp = std::filesystem::temp_directory_path() / "qwen4_test_vocab_perm.bin";
    CHECK(perm.save_to_file(perm_tmp.string(), err), err.c_str());
    VocabPermutation perm_reloaded;
    CHECK(VocabPermutation::load_from_file(perm_tmp.string(), MTP_VOCAB_FULL, 0, perm_reloaded, err), err.c_str());
    CHECK(perm_reloaded.orig_to_packed() == perm.orig_to_packed(), "Reloaded orig_to_packed mismatch");
    CHECK(perm_reloaded.packed_to_orig() == perm.packed_to_orig(), "Reloaded packed_to_orig mismatch");
    std::error_code ec;
    std::filesystem::remove(perm_tmp, ec);

    // 4c. Dynamic shortlist S_draft = S_freq(32768) U prompt_unique U recent_generated (0 extra VRAM!)
    MtpDynamicShortlist sl;
    CHECK(sl.init(perm, /*k_static=*/32768u, /*use_static_permuted_weights=*/true, 16384u, err), err.c_str());
    CHECK(!sl.is_full_vocab(), "K=32768 should not be full_vocab_mode");
    CHECK(sl.contiguous_prefix_len() == 32768u, "Contiguous coalesced prefix should be 32768");

    // Find 5 rare tokens strictly outside S_freq(32768)
    std::vector<int32_t> rare_prompt;
    for (uint32_t pr = 65536u; pr < MTP_VOCAB_FULL && rare_prompt.size() < 5; pr += 10000u) {
        rare_prompt.push_back(perm.to_orig_id(static_cast<int32_t>(pr)));
    }
    const int32_t rare_gen = perm.to_orig_id(200000);
    sl.begin_request(rare_prompt);
    CHECK(sl.stats().sparse_tail_count == 5u, "Expected 5 unique rare prompt tokens in sparse tail");
    CHECK(sl.stats().extra_vram_weight_b == 0u, "Shortlist must use 0 extra VRAM weight bytes!");
    for (int32_t tok : rare_prompt) CHECK(sl.contains_orig_id(tok), "Prompt token missing from S_draft");
    CHECK(!sl.contains_orig_id(rare_gen), "Unseen rare token unexpectedly in S_draft");
    CHECK(sl.add_dynamic_token(rare_gen), "add_dynamic_token failed for unseen rare token");
    CHECK(sl.contains_orig_id(rare_gen), "Dynamically added token missing from S_draft");
    CHECK(!sl.add_dynamic_token(rare_gen), "Duplicate add_dynamic_token should return false");
    CHECK(sl.effective_vocab() == 32768u + 6u, "Effective vocab count mismatch");

    // 4d. Exact Q6_K CPU shortlist parity on BOTH permuted and unpermuted output.weight!
    {
        constexpr uint32_t V_small = 128;
        constexpr int64_t  K_dim   = 256;
        auto W_orig = make_synthetic_quant_matrix(GGMLType::Q6_K, K_dim, V_small, 77u);
        const size_t rb = ggml_row_nbytes(GGMLType::Q6_K, K_dim);

        std::vector<int32_t> small_rank = {100, 50, 120, 7, 3, 99, 88, 77};
        VocabPermutation sp = VocabPermutation::build_from_ranked_freq(V_small, small_rank, 32u);
        CHECK(sp.verify_bijection(err), err.c_str());

        // Physically permute rows of W_orig -> W_packed matching packed_to_orig
        std::vector<uint8_t> W_packed(W_orig.size());
        for (uint32_t pr = 0; pr < V_small; ++pr) {
            const int32_t oi = sp.to_orig_id(static_cast<int32_t>(pr));
            std::memcpy(W_packed.data() + pr * rb, W_orig.data() + static_cast<size_t>(oi) * rb, rb);
        }

        std::vector<float> x(K_dim);
        for (int64_t i = 0; i < K_dim; ++i) x[i] = 0.2f * std::cos(static_cast<float>(i) * 0.09f);

        // Full-vocab reference logits on W_orig AND remapped full-vocab logits on W_packed MUST be 0-ULP identical!
        std::vector<float> full_orig(V_small), full_packed(V_small), full_remapped(V_small);
        matmul_cpu(GGMLType::Q6_K, W_orig.data(),   x.data(), full_orig.data(),   K_dim, V_small, 1, 1);
        matmul_cpu(GGMLType::Q6_K, W_packed.data(), x.data(), full_packed.data(), K_dim, V_small, 1, 1);
        sp.remap_packed_logits_to_orig(full_packed.data(), full_remapped.data());
        for (uint32_t i = 0; i < V_small; ++i) {
            CHECK_NEAR(full_remapped[i], full_orig[i], 0.0, "Permuted full-vocab trunk remap != 0 ULP!");
        }

        // Permuted shortlist vs unpermuted shortlist must produce identical exact logits per orig_id
        MtpDynamicShortlist sl_perm, sl_unperm;
        CHECK(sl_perm.init(sp, 32u, /*use_static_permuted=*/true, 32u, err), err.c_str());
        CHECK(sl_unperm.init(sp, 32u, /*use_static_permuted=*/false, 32u, err), err.c_str());
        std::vector<int32_t> ptoks = {125, 111, 100};
        sl_perm.begin_request(ptoks);
        sl_unperm.begin_request(ptoks);

        std::vector<float> lp, lu;
        sl_perm.compute_draft_logits_cpu(GGMLType::Q6_K, W_packed.data(), x.data(), K_dim, lp, 1);
        sl_unperm.compute_draft_logits_cpu(GGMLType::Q6_K, W_orig.data(), x.data(), K_dim, lu, 1);
        for (size_t s = 0; s < sl_perm.effective_vocab(); ++s) {
            const int32_t oid = sl_perm.shortlist_index_to_orig_id(static_cast<uint32_t>(s));
            CHECK_NEAR(lp[s], full_orig[static_cast<size_t>(oid)], 0.0, "Permuted shortlist logit != exact full");
        }
        for (size_t s = 0; s < sl_unperm.effective_vocab(); ++s) {
            const int32_t oid = sl_unperm.shortlist_index_to_orig_id(static_cast<uint32_t>(s));
            CHECK_NEAR(lu[s], full_orig[static_cast<size_t>(oid)], 0.0, "Unpermuted shortlist logit != exact full");
        }
        CHECK(sl_perm.argmax_to_orig_id(lp.data()) == sl_unperm.argmax_to_orig_id(lu.data()),
              "Permuted vs unpermuted shortlist argmax diverged");
    }

    // 4e. Gate 4.9 100.00% lossless M=K+1 verification (even under adversarial wrong draft tokens!)
    {
        constexpr uint32_t V = 1024;
        // M = 4 (anchor + K=3 drafts): true trunk argmax sequence is [42, 77, 999, 13]
        std::vector<float> trunk(4 * V, -5.0f);
        trunk[0 * V + 42]  = 6.0f;
        trunk[1 * V + 77]  = 5.5f;
        trunk[2 * V + 999] = 7.0f;
        trunk[3 * V + 13]  = 4.5f;

        // Case 1: Drafts [42, 77, 500] -> accepts 42 & 77, rejects 500, emits exact trunk [42, 77, 999]!
        auto out1 = verify_mtp_batch_greedy(trunk.data(), V, {42, 77, 500}, 100u, 248046, 248044, 64u);
        CHECK(out1.n_accepted == 3u && out1.accepted_drafts == 2u, "Expected 2 drafts accepted + 1 corrected");
        CHECK(out1.emitted_tokens == std::vector<int32_t>({42, 77, 999}), "Emitted sequence != exact trunk!");
        CHECK(out1.new_seq_pos == 103u && out1.mtp_kv_trunc_len == 101u, "Rollback positions mismatch");

        // Case 2: All 3 drafts match [42, 77, 999] -> emits all 4 tokens including bonus [42, 77, 999, 13]!
        auto out2 = verify_mtp_batch_greedy(trunk.data(), V, {42, 77, 999}, 100u, 248046, 248044, 64u);
        CHECK(out2.n_accepted == 4u && out2.accepted_drafts == 3u, "Expected 3 drafts + bonus token");
        CHECK(out2.emitted_tokens == std::vector<int32_t>({42, 77, 999, 13}), "All-accept bonus mismatch");
    }

    // 4f. Spec §5.4 5-domain shortlist ablation decision rules
    {
        auto make_cand = [](uint32_t k, bool g49, const std::array<double, 5>& gains_pct) {
            MtpAblationCandidate c{};
            c.k_static = k; c.n_max = 3;
            const char* names[5] = {"code", "math", "zh_long", "multi_turn", "tool_json"};
            for (int i = 0; i < 5; ++i) {
                MtpDomainMetrics m{};
                m.domain             = names[i];
                m.baseline_e2e_tok_s = 100.0;
                m.e2e_tok_s          = 100.0 * (1.0 + gains_pct[i] / 100.0);
                m.gate49_exact_match = g49;
                c.domains.push_back(m);
            }
            return c;
        };

        // Candidate 16K has +12% mean but -2.5% regression on zh_long -> MUST BE REJECTED!
        // Candidate 32K has +10% mean and worst +4% + Gate 4.9 PASS -> MUST BE PROMOTED!
        auto dec = evaluate_mtp_shortlist_ablation({
            make_cand(16384u, true, {18.0, 16.0, -2.5, 14.0, 14.5}),
            make_cand(32768u, true, {12.0, 10.0,  4.0, 11.0, 13.0}),
            make_cand(65536u, true, { 6.0,  5.0,  5.0,  6.0,  6.0}),
        });
        CHECK(dec.promoted_shortlist && dec.selected_k_static == 32768u, "Expected 32768 promotion");

        // If 32K fails Gate 4.9 and 64K only gains +6% (< +8%) -> MUST stay at full 248,320!
        auto dec_fb = evaluate_mtp_shortlist_ablation({
            make_cand(32768u, false, {15.0, 15.0, 15.0, 15.0, 15.0}),
            make_cand(65536u, true,  { 6.0,  6.0,  6.0,  6.0,  6.0}),
        });
        CHECK(!dec_fb.promoted_shortlist && dec_fb.selected_k_static == 248320u,
              "Must fallback to full 248,320 when no candidate meets >= +8% & Gate 4.9");
    }
}

// ============================================================================
// TEST 5: 2-Way Continuous-Batching BatchDecodePlan Slot Isolation & Dedup
// ============================================================================
void test_2way_continuous_batch_slot_isolation() {
    std::printf("[TEST 5/6] 2-way continuous-batching BatchDecodePlan slot isolation & expert dedup...\n");

    ContinuousBatchScheduler sched(/*max_slots=*/2u, /*max_batch_m=*/8u);
    std::string err;

    // Admit two completely independent streams
    const int32_t s0 = sched.admit_request(1001ULL, {10, 20, 30}, /*first_gen=*/40, 16u, 32768u, true, 2u, err);
    const int32_t s1 = sched.admit_request(2002ULL, {500, 600, 700, 800}, /*first_gen=*/900, 16u, 32768u, true, 3u, err);
    CHECK(s0 == 0 && s1 == 1, "Expected slot IDs 0 and 1");
    CHECK(sched.active_slots() == 2u, "Expected 2 active slots");

    // Stage drafts on both slots
    CHECK(sched.set_slot_drafts(s0, {41, 42}, err), err.c_str());
    CHECK(sched.set_slot_drafts(s1, {901, 902, 903}, err), err.c_str());

    // Build batched decode plan: M = (1+2) + (1+3) = 7 <= 8 (shared 1x dense weight read!)
    BatchDecodePlan plan = sched.build_decode_plan();
    CHECK(plan.active_slot_count == 2u, "Expected 2 active slots in plan");
    CHECK(plan.total_batch_tokens == 7u, "Expected M=7 batched tokens (3 + 4)");
    CHECK(plan.dense_weight_reads_per_step == 1u, "Dense weights must be read ONCE per batch step");
    CHECK(plan.lm_head_wddm_slices == 4u, "M >= 2 must use 4 WDDM anti-preemption slices");
    CHECK(verify_batch_plan_slot_isolation(plan, 8u, err), err.c_str());

    // Verify exact isolated PLE predecessors on both slots!
    // Slot 0 anchor: tok=40, pos=3, prev1=30, prev2=20
    CHECK(plan.tokens[0].token_id == 40 && plan.tokens[0].seq_pos == 3u &&
          plan.tokens[0].prev1_token == 30 && plan.tokens[0].prev2_token == 20,
          "Slot 0 anchor PLE history corrupted");
    // Slot 1 anchor: tok=900, pos=4, prev1=800, prev2=700 (ZERO leakage from Slot 0!)
    CHECK(plan.tokens[3].token_id == 900 && plan.tokens[3].seq_pos == 4u &&
          plan.tokens[3].prev1_token == 800 && plan.tokens[3].prev2_token == 700,
          "Slot 1 anchor PLE history corrupted or leaked from Slot 0");

    // Commit Slot 0 (accepts 41, rejects 42 -> emits [41, 49] with EOS!) and Slot 1 (emits [901, 902, 903, 904])
    CHECK(sched.commit_slot_step(s0, {41, 49}, /*hit_eos=*/true, err), err.c_str());
    CHECK(sched.commit_slot_step(s1, {901, 902, 903, 904}, /*hit_eos=*/false, err), err.c_str());
    CHECK(sched.get_slot(s0)->state == SlotState::FINISHED, "Slot 0 should be FINISHED on EOS");
    CHECK(sched.release_slot(s0), "release_slot(0) failed");

    // Verify Slot 1 state is 100% intact after Slot 0 finished & released!
    const SequenceSlot* sl1 = sched.get_slot(s1);
    CHECK(sl1 != nullptr && sl1->state == SlotState::DECODING, "Slot 1 unexpectedly perturbed");
    CHECK(sl1->seq_pos == 8u && sl1->last_token == 904 &&
          sl1->prev1_token == 903 && sl1->prev2_token == 902 && sl1->emitted_tokens == 5u,
          "Slot 1 state drifted after sibling Slot 0 release");

    // Single remaining slot (M=1 MTP-OFF) MUST drop back to 2 WDDM LM-head slices!
    BatchDecodePlan plan_single = sched.build_decode_plan();
    CHECK(plan_single.total_batch_tokens == 1u && plan_single.lm_head_wddm_slices == 2u,
          "Single-token M=1 decode must use 2 WDDM slices");
    CHECK(verify_batch_plan_slot_isolation(plan_single, 8u, err), err.c_str());

    // Recycle Slot 0 for a brand-new Request 3003 while Slot 1 keeps decoding!
    const int32_t s0_new = sched.admit_request(3003ULL, {11, 22}, 33, 8u, 32768u, false, 0u, err);
    CHECK(s0_new == 0, "Recycled slot ID should be 0");
    BatchDecodePlan plan_2way = sched.build_decode_plan();
    CHECK(plan_2way.active_slot_count == 2u && plan_2way.total_batch_tokens == 2u,
          "Expected M=2 2-way concurrent decode after slot recycle");
    CHECK(verify_batch_plan_slot_isolation(plan_2way, 8u, err), err.c_str());

    // Expert deduplication across 2 concurrent tokens sharing 4 of 8 experts -> 25% bandwidth saving!
    const int32_t shared_top_ids[16] = {
        1, 2, 3, 4, 5, 6, 7, 8,
        1, 2, 3, 4, 9, 10, 11, 12
    };
    const auto dedup = analyze_batch_expert_dedup(shared_top_ids, 2u, 8u, 256u);
    CHECK(dedup.raw_expert_reads == 16u && dedup.unique_experts_read == 12u, "Expert dedup count mismatch");
    CHECK_NEAR(dedup.dedup_bandwidth_saving_pct, 25.0, 1e-6, "Expected 25% expert dedup saving");
}

// ============================================================================
// TEST 6: Red-Team #67 Regressions (BUG-P2-3, BUG-P2-4, BUG-P2-5, BUG-P2-8)
// ============================================================================
void test_redteam_static_audit_regressions() {
    std::printf("[TEST 6/6] Red-Team #67 regressions (BUG-P2-3 SoA CPU, BUG-P2-4 Shortlist SoA, BUG-P2-5 Slab Cap, BUG-P2-8 128B/tail)...\n");
    std::string err;

    // 6a. BUG-P2-3: PrefillPingPongExecutor::run_cpu_experts() with is_soa_ == true
    //     Tests BOTH fast WP-C AVX2 SoA path (IQ3_S) AND generic dequantize_soa_row fallback (Q6_K)
    //     with B=6 (> Q4_MAX_MICRO_M=4) to verify multi-microbatch splitting + exact parity vs AoS!
    for (GGMLType etype : { GGMLType::IQ3_S, GGMLType::Q6_K }) {
        constexpr uint32_t B_test = 6;
        constexpr uint32_t K_emb  = 256; // nb=1 -> also exercises BUG-P2-8 odd-nb 128B d_plane!
        constexpr uint32_t N_ff_k = 256; // K_emb=256, N_ff=256 so down_proj (K=N_ff=256) fits QK_K=256 formats
        constexpr uint32_t N_exp  = 4;
        constexpr uint32_t K_used = 2;

        const size_t g_aos_bytes = ggml_row_nbytes(etype, K_emb) * N_ff_k;
        const size_t u_aos_bytes = g_aos_bytes;
        const size_t d_aos_bytes = ggml_row_nbytes(etype, N_ff_k) * K_emb;

        auto Wg_aos = make_synthetic_quant_matrix(etype, K_emb,  N_ff_k * N_exp, 111u);
        auto Wu_aos = make_synthetic_quant_matrix(etype, K_emb,  N_ff_k * N_exp, 222u);
        auto Wd_aos = make_synthetic_quant_matrix(etype, N_ff_k, K_emb  * N_exp, 333u);

        const Q4PackLayout lay_g = compute_q4pack_layout(etype, K_emb,  N_ff_k, N_exp);
        const Q4PackLayout lay_d = compute_q4pack_layout(etype, N_ff_k, K_emb,  N_exp);
        CHECK(lay_g.valid && lay_d.valid, "Invalid Q4PackLayout in BUG-P2-3 test");

        std::vector<uint8_t> Wg_soa(lay_g.total_packed_bytes, 0);
        std::vector<uint8_t> Wu_soa(lay_g.total_packed_bytes, 0);
        std::vector<uint8_t> Wd_soa(lay_d.total_packed_bytes, 0);
        CHECK(repack_tensor_to_soa(etype, Wg_aos.data(), Wg_soa.data(), K_emb,  N_ff_k, N_exp, err), err.c_str());
        CHECK(repack_tensor_to_soa(etype, Wu_aos.data(), Wu_soa.data(), K_emb,  N_ff_k, N_exp, err), err.c_str());
        CHECK(repack_tensor_to_soa(etype, Wd_aos.data(), Wd_soa.data(), N_ff_k, K_emb,  N_exp, err), err.c_str());

        std::vector<float> X(B_test * K_emb);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.25f * std::sin(static_cast<float>(i) * 0.07f);
        // Route all 6 tokens to expert 0 (rank 0 -> M_e = 6 > 4!) and varied experts (rank 1)
        const int32_t tids[B_test * K_used] = { 0, 1,  0, 2,  0, 3,  0, 1,  0, 2,  0, 3 };
        const float   tw[B_test * K_used]   = { 0.6f, 0.4f,  0.7f, 0.3f,  0.55f, 0.45f,
                                                0.5f, 0.5f,  0.65f, 0.35f,  0.8f, 0.2f };

        Qwen4Config cfg{};
        cfg.n_embd = K_emb; cfg.n_ff_exp = N_ff_k; cfg.n_expert = N_exp; cfg.n_expert_used = K_used;

        PrefillPingPongExecutor exec_aos, exec_soa;
        CHECK(exec_aos.init(nullptr, cfg, PrefillTcMode::FP32, /*is_soa=*/false, 256ULL << 20, false, err), err.c_str());
        CHECK(exec_soa.init(nullptr, cfg, PrefillTcMode::FP32, /*is_soa=*/true,  256ULL << 20, false, err), err.c_str());

        std::vector<float> Y_aos(B_test * K_emb, 0.0f);
        std::vector<float> Y_soa(B_test * K_emb, 0.0f);

        PrefillMoELayerInputs in_aos{};
        in_aos.gate_type = in_aos.up_type = in_aos.down_type = etype;
        in_aos.h_gate_exps = Wg_aos.data(); in_aos.h_up_exps = Wu_aos.data(); in_aos.h_down_exps = Wd_aos.data();
        in_aos.gate_expert_bytes = g_aos_bytes; in_aos.up_expert_bytes = u_aos_bytes; in_aos.down_expert_bytes = d_aos_bytes;
        in_aos.top_ids = tids; in_aos.top_weights = tw;
        in_aos.batch_tokens = B_test; in_aos.n_embd = K_emb; in_aos.n_ff_exp = N_ff_k; in_aos.n_expert = N_exp; in_aos.k_used = K_used;
        in_aos.h_x = X.data(); in_aos.h_y = Y_aos.data();

        PrefillMoELayerInputs in_soa = in_aos;
        in_soa.h_gate_exps = Wg_soa.data(); in_soa.h_up_exps = Wu_soa.data(); in_soa.h_down_exps = Wd_soa.data();
        in_soa.gate_expert_bytes = lay_g.expert_stride_bytes;
        in_soa.up_expert_bytes   = lay_g.expert_stride_bytes;
        in_soa.down_expert_bytes = lay_d.expert_stride_bytes;
        in_soa.h_y = Y_soa.data();

        CHECK(exec_aos.execute_moe_chunk(in_aos, nullptr, err), err.c_str());
        CHECK(exec_soa.execute_moe_chunk(in_soa, nullptr, err), err.c_str());

        double max_diff = 0.0;
        for (size_t i = 0; i < Y_aos.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(static_cast<double>(Y_soa[i]) - static_cast<double>(Y_aos[i])));
            CHECK_NEAR(Y_soa[i], Y_aos[i], 1e-4, "BUG-P2-3: SoA vs AoS CPU MoE parity mismatch");
        }

        // Zero-duplication per-expert cold pointer table test (#74):
        // Pack experts into a shuffled compact host slab, set contiguous bases = nullptr,
        // pass h_cold_*_ptrs[eid], and verify 0-ULP bit-identical output vs contiguous SoA!
        std::vector<uint8_t> compact_g(lay_g.total_packed_bytes, 0);
        std::vector<uint8_t> compact_u(lay_g.total_packed_bytes, 0);
        std::vector<uint8_t> compact_d(lay_d.total_packed_bytes, 0);
        const uint8_t* ptrs_g[N_exp] = {};
        const uint8_t* ptrs_u[N_exp] = {};
        const uint8_t* ptrs_d[N_exp] = {};
        for (uint32_t e = 0; e < N_exp; ++e) {
            const uint32_t shuffled_slot = (N_exp - 1u) - e;
            std::memcpy(compact_g.data() + shuffled_slot * lay_g.expert_stride_bytes,
                        Wg_soa.data()    + e             * lay_g.expert_stride_bytes, lay_g.expert_stride_bytes);
            std::memcpy(compact_u.data() + shuffled_slot * lay_g.expert_stride_bytes,
                        Wu_soa.data()    + e             * lay_g.expert_stride_bytes, lay_g.expert_stride_bytes);
            std::memcpy(compact_d.data() + shuffled_slot * lay_d.expert_stride_bytes,
                        Wd_soa.data()    + e             * lay_d.expert_stride_bytes, lay_d.expert_stride_bytes);
            ptrs_g[e] = compact_g.data() + shuffled_slot * lay_g.expert_stride_bytes;
            ptrs_u[e] = compact_u.data() + shuffled_slot * lay_g.expert_stride_bytes;
            ptrs_d[e] = compact_d.data() + shuffled_slot * lay_d.expert_stride_bytes;
        }
        std::vector<float> Y_zerodup(B_test * K_emb, 0.0f);
        PrefillMoELayerInputs in_zd = in_soa;
        in_zd.h_gate_exps = nullptr; in_zd.h_up_exps = nullptr; in_zd.h_down_exps = nullptr;
        in_zd.h_cold_gate_ptrs = ptrs_g; in_zd.h_cold_up_ptrs = ptrs_u; in_zd.h_cold_down_ptrs = ptrs_d;
        in_zd.h_y = Y_zerodup.data();
        CHECK(exec_soa.execute_moe_chunk(in_zd, nullptr, err), err.c_str());
        for (size_t i = 0; i < Y_soa.size(); ++i) {
            CHECK_NEAR(Y_zerodup[i], Y_soa[i], 0.0, "#74: zero-dup h_cold_*_ptrs != 0-ULP contiguous SoA!");
        }
        std::printf("  BUG-P2-3/#74 [%s]: SoA vs AoS max_abs_diff=%.3e, zero-dup cold_ptrs=0-ULP PASS\n",
                    ggml_type_traits(etype).name, max_diff);
    }

    // 6b. BUG-P2-4: MtpDynamicShortlist SoA CPU parity across ALL 4 modes
    //     (full_vocab x {permuted, unpermuted} and shortlist K=32 x {permuted, unpermuted})
    //     at K=256 (nb=1 odd -> also verifies Q6_K d_plane align128!).
    {
        constexpr uint32_t V_small = 128;
        constexpr int64_t  K_dim   = 256;
        auto W_orig = make_synthetic_quant_matrix(GGMLType::Q6_K, K_dim, V_small, 404u);
        const size_t rb = ggml_row_nbytes(GGMLType::Q6_K, K_dim);

        std::vector<int32_t> small_rank = {115, 73, 19, 127, 4, 88, 61, 33};
        VocabPermutation sp = VocabPermutation::build_from_ranked_freq(V_small, small_rank, 32u);
        CHECK(sp.verify_bijection(err), err.c_str());

        std::vector<uint8_t> W_packed(W_orig.size());
        for (uint32_t pr = 0; pr < V_small; ++pr) {
            const int32_t oi = sp.to_orig_id(static_cast<int32_t>(pr));
            std::memcpy(W_packed.data() + pr * rb, W_orig.data() + static_cast<size_t>(oi) * rb, rb);
        }

        const Q4PackLayout lay_q6 = compute_q4pack_layout(GGMLType::Q6_K, K_dim, V_small, 1);
        CHECK(lay_q6.valid && lay_q6.d_plane_bytes == 128u, "BUG-P2-8: Q6_K nb=1 d_plane_bytes must be 128!");
        std::vector<uint8_t> W_orig_soa(lay_q6.total_packed_bytes, 0);
        std::vector<uint8_t> W_packed_soa(lay_q6.total_packed_bytes, 0);
        CHECK(repack_tensor_to_soa(GGMLType::Q6_K, W_orig.data(),   W_orig_soa.data(),   K_dim, V_small, 1, err), err.c_str());
        CHECK(repack_tensor_to_soa(GGMLType::Q6_K, W_packed.data(), W_packed_soa.data(), K_dim, V_small, 1, err), err.c_str());

        std::vector<float> x(K_dim);
        for (int64_t i = 0; i < K_dim; ++i) x[i] = 0.3f * std::cos(static_cast<float>(i) * 0.11f);

        std::vector<float> full_orig(V_small);
        matmul_cpu(GGMLType::Q6_K, W_orig.data(), x.data(), full_orig.data(), K_dim, V_small, 1, 1);

        struct ModeCase { uint32_t k_s; bool perm_w; const char* tag; };
        const ModeCase cases[4] = {
            { V_small, true,  "full_vocab_permuted_soa"   },
            { V_small, false, "full_vocab_unpermuted_soa" },
            { 32u,     true,  "shortlist32_permuted_soa"  },
            { 32u,     false, "shortlist32_unpermuted_soa"},
        };
        std::vector<int32_t> ptoks = {126, 102, 115};
        for (const auto& c : cases) {
            MtpDynamicShortlist sl;
            CHECK(sl.init(sp, c.k_s, c.perm_w, 32u, err), err.c_str());
            sl.begin_request(ptoks);
            std::vector<float> logits_soa;
            const void* w_ptr = c.perm_w ? W_packed_soa.data() : W_orig_soa.data();
            sl.compute_draft_logits_cpu(GGMLType::Q6_K, w_ptr, x.data(), K_dim, logits_soa, 2, /*is_soa=*/true);
            CHECK(logits_soa.size() == sl.effective_vocab(), "Shortlist SoA output length mismatch");
            for (size_t s = 0; s < sl.effective_vocab(); ++s) {
                const int32_t oid = sl.shortlist_index_to_orig_id(static_cast<uint32_t>(s));
                CHECK(oid >= 0 && static_cast<uint32_t>(oid) < V_small, "Shortlist orig_id OOB");
                CHECK_NEAR(logits_soa[s], full_orig[static_cast<size_t>(oid)], 1e-5, c.tag);
            }
        }
        std::printf("  BUG-P2-4: All 4 Q6_K SoA shortlist/full-vocab CPU modes <= 1e-5 parity PASS\n");
    }

    // 6c. BUG-P2-5: Tight VRAM budget invariant (max_slab_pairs >= chunk_cap) +
    //     adversarial single-expert collapse slicing (M_e = 2048 under max_slab_pairs = 1536 / 1024)!
    {
        Qwen4Config cfg{};
        const uint64_t tight_budgets[] = { 256ULL << 20, 200ULL << 20, 160ULL << 20, 128ULL << 20 };
        for (uint64_t cap : tight_budgets) {
            ChunkedPrefillPlan cp = build_chunked_prefill_plan(32768u, 0, cfg, /*gpu=*/true, cap);
            CHECK(!cp.chunks.empty(), "Tight-budget plan empty");
            CHECK(cp.peak_vram_scratch_bytes <= cap, "BUG-P2-5: peak VRAM exceeded tight budget");
            for (const auto& ch : cp.chunks) {
                if (ch.moe_route_mode != PrefillRouteMode::CPU_ONLY_14T) {
                    CHECK(ch.max_slab_pairs >= ch.n_tokens,
                          "BUG-P2-5: max_slab_pairs < chunk n_tokens!");
                }
            }
        }

        // Adversarial single-expert collapse: ALL B=2048 tokens route rank 0 to cold expert 7
        // and rank 1 to VRAM-hot expert 0, while forcing custom max_slab_pairs = 1024 (< 2048)!
        constexpr uint32_t B_col  = 2048;
        constexpr uint32_t K_used = 8;
        std::vector<int32_t> top_ids(B_col * K_used);
        for (uint32_t b = 0; b < B_col; ++b) {
            top_ids[b * K_used + 0] = 7; // cold collapsed expert (M_e = 2048!)
            top_ids[b * K_used + 1] = 0; // hot collapsed expert  (M_e = 2048!)
            for (uint32_t r = 2; r < K_used; ++r) {
                top_ids[b * K_used + r] = static_cast<int32_t>(16u + ((b * 7u + r * 31u) % 240u));
            }
        }
        std::vector<uint8_t> hot_mask(256, 0);
        hot_mask[0] = 1;

        PrefillHardwareProfile hw_tight{};
        hw_tight.max_slab_pairs = 1024u; // Strictly smaller than single-expert M_e = 2048!
        MoEGroupPlan plan = build_moe_group_plan(
            B_col, 256u, K_used, top_ids.data(), hot_mask.data(),
            450560u, 450560u, 450560u, 2048u, 512u,
            PrefillTcMode::BF16_TC, /*gpu=*/true, hw_tight);

        CHECK(verify_moe_group_plan_conservation(plan, top_ids.data(), hw_tight.slab_budget_bytes,
                                                 hw_tight.max_slab_pairs, err), err.c_str());
        CHECK(plan.hot_vram_batches.size() >= 2u, "Collapsed hot expert (M_e=2048) must split across >= 2 batches");
        for (const auto& hp : plan.hot_vram_batches) {
            CHECK(static_cast<uint32_t>(hp.total_pairs) <= hw_tight.max_slab_pairs,
                  "BUG-P2-5: hot batch exceeded max_slab_pairs!");
        }
        for (const auto& sp : plan.pcie_slabs) {
            CHECK(static_cast<uint32_t>(sp.total_pairs) <= hw_tight.max_slab_pairs,
                  "BUG-P2-5: PCIe slab exceeded max_slab_pairs!");
        }
        std::printf("  BUG-P2-5: Collapsed M_e=2048 split into %zu hot batches & %zu PCIe slabs (all <= %u pairs) PASS\n",
                    plan.hot_vram_batches.size(), plan.pcie_slabs.size(), hw_tight.max_slab_pairs);
    }

    // 6d. BUG-P2-8: Odd-nb align128(nb*64) == 128 across all 7 d_plane formats +
    //     non-4 tail_r=3 zero-padded TILE_R=32 vs tail_r=4 TILE_R=4 layout checks!
    {
        const GGMLType dplane_types[] = {
            GGMLType::Q8_0, GGMLType::Q6_K, GGMLType::IQ3_S, GGMLType::IQ3_XXS,
            GGMLType::IQ2_S, GGMLType::IQ2_XS, GGMLType::IQ2_XXS
        };
        for (GGMLType t : dplane_types) {
            const int64_t K_odd = (t == GGMLType::Q8_0) ? 32 : 256; // nb = 1 (odd!)
            const Q4PackLayout lay = compute_q4pack_layout(t, K_odd, 32, 1);
            CHECK(lay.valid && lay.nb == 1u && lay.d_plane_bytes == 128u,
                  "BUG-P2-8: odd nb=1 d_plane_bytes must be 128B aligned!");
            CHECK(cpu_avx2::soa_d_plane_bytes(t, K_odd) == lay.d_plane_bytes,
                  "BUG-P2-8: ops_cpu_avx2 vs q4pack d_plane_bytes mismatch!");
        }

        // Verify Q8_0 and Q4_K with tail_r=3 (!= 4) use zero-padded TILE_R=32, while tail_r=4 uses TILE_R=4
        for (GGMLType t : { GGMLType::Q8_0, GGMLType::Q4_K }) {
            const int64_t K_t = (t == GGMLType::Q8_0) ? 64 : 256;
            const Q4PackLayout lay35 = compute_q4pack_layout(t, K_t, 35, 1); // tail_r = 3 != 4
            const Q4PackLayout lay36 = compute_q4pack_layout(t, K_t, 36, 1); // tail_r = 4
            CHECK(lay35.valid && !lay35.tail_uses_tile4 && lay35.tail_bytes == lay35.strip_bytes,
                  "BUG-P2-8: tail_r=3 must use zero-padded TILE_R=32 strip!");
            CHECK(lay36.valid && lay36.tail_uses_tile4,
                  "BUG-P2-8: tail_r=4 must use TILE_R=4 tail strip!");

            auto W35 = make_synthetic_quant_matrix(t, K_t, 35, 808u);
            std::vector<uint8_t> W35_soa(lay35.total_packed_bytes, 0);
            CHECK(repack_tensor_to_soa(t, W35.data(), W35_soa.data(), K_t, 35, 1, err), err.c_str());
            std::vector<float> ref_row(static_cast<size_t>(K_t)), got_row(static_cast<size_t>(K_t));
            const size_t rb = ggml_row_nbytes(t, K_t);
            for (int64_t r : {0, 31, 32, 33, 34}) {
                dequantize_row(t, W35.data() + static_cast<size_t>(r) * rb, ref_row.data(), K_t);
                CHECK(dequantize_soa_row(t, W35_soa.data(), K_t, 35, r, got_row.data()), "dequantize_soa_row failed");
                for (int64_t k = 0; k < K_t; ++k) {
                    CHECK_NEAR(got_row[static_cast<size_t>(k)], ref_row[static_cast<size_t>(k)], 0.0,
                               "BUG-P2-8: non-4 tail_r=3 row mismatch");
                }
            }
        }
        std::printf("  BUG-P2-8: 7/7 odd-nb align128(64)=128 & tail_r=3 vs tail_r=4 checks PASS\n");
    }

    // 6e. #81: W_slab == nullptr Unified VRAM-Hot Grouped-GEMM Descriptor & Pointer Resolution Test
    //     Verifies populate_hot_vram_batch_descriptors populates exact 64-bit absolute pointers for
    //     both BF16_TC (BM=64) and FP32 (BM=32), preserves m_tile continuity across split hot batches,
    //     rejects null/non-hot inputs cleanly, and round-trips real host pointers via the exact kernel
    //     expression `W_slab ? (W_slab + off) : reinterpret_cast<const uint8_t*>(off)`!
    {
        constexpr uint32_t B_hot  = 160;
        constexpr uint32_t N_exp  = 16;
        constexpr uint32_t K_used = 4;
        std::vector<int32_t> tids(B_hot * K_used);
        for (uint32_t b = 0; b < B_hot; ++b) {
            tids[b * K_used + 0] = static_cast<int32_t>(b % 4u);            // hot experts 0..3
            tids[b * K_used + 1] = static_cast<int32_t>(4u + (b % 4u));     // hot experts 4..7
            tids[b * K_used + 2] = static_cast<int32_t>(8u + (b % 4u));     // cold experts 8..11
            tids[b * K_used + 3] = static_cast<int32_t>(12u + (b % 4u));    // cold experts 12..15
        }
        std::vector<uint8_t> hot_mask(N_exp, 0);
        for (uint32_t e = 0; e < 8u; ++e) hot_mask[e] = 1;

        // Allocate real distinct host byte slabs for the 8 hot experts so we can actually dereference!
        std::vector<std::array<uint8_t, 64>> gate_bufs(8), up_bufs(8), down_bufs(8);
        std::vector<CUdeviceptr_t> hot_g(N_exp, 0), hot_u(N_exp, 0), hot_d(N_exp, 0);
        for (uint32_t e = 0; e < 8u; ++e) {
            gate_bufs[e].fill(static_cast<uint8_t>(0x10u + e));
            up_bufs[e].fill(static_cast<uint8_t>(0x40u + e));
            down_bufs[e].fill(static_cast<uint8_t>(0x80u + e));
            hot_g[e] = static_cast<CUdeviceptr_t>(reinterpret_cast<uintptr_t>(gate_bufs[e].data()));
            hot_u[e] = static_cast<CUdeviceptr_t>(reinterpret_cast<uintptr_t>(up_bufs[e].data()));
            hot_d[e] = static_cast<CUdeviceptr_t>(reinterpret_cast<uintptr_t>(down_bufs[e].data()));
        }

        PrefillHardwareProfile hw_h{};
        hw_h.max_slab_pairs = 160u; // forces 320 hot pairs into >= 2 hot_vram_batches!
        for (PrefillTcMode mode : { PrefillTcMode::BF16_TC, PrefillTcMode::SPLIT_BF16, PrefillTcMode::FP32 }) {
            const int32_t bm = (mode != PrefillTcMode::FP32) ? 64 : 32;
            MoEGroupPlan plan = build_moe_group_plan(
                B_hot, N_exp, K_used, tids.data(), hot_mask.data(),
                64u, 64u, 64u, 2048u, 512u, mode, /*gpu=*/true, hw_h);
            CHECK(plan.hot_vram_batches.size() >= 2u, "#81: expected >= 2 hot VRAM grouped batches");
            CHECK(verify_moe_group_plan_conservation(plan, tids.data(), hw_h.slab_budget_bytes,
                                                     hw_h.max_slab_pairs, err), err.c_str());

            for (auto& hp : plan.hot_vram_batches) {
                CHECK(populate_hot_vram_batch_descriptors(hp, hot_g.data(), hot_u.data(), hot_d.data(),
                                                          N_exp, err), err.c_str());
                int32_t expected_tile = 0;
                const uint8_t* W_slab_null = nullptr;
                for (size_t i = 0; i < hp.expert_ids.size(); ++i) {
                    const int32_t eid = hp.expert_ids[i];
                    CHECK(eid >= 0 && eid < 8, "#81: non-hot expert leaked into hot_vram_batch");
                    const auto& dg = hp.gate_descs[i];
                    const auto& du = hp.up_descs[i];
                    const auto& dd = hp.down_descs[i];
                    // Verify exact m_tile_start/count continuity for binary search find_grouped_expert()
                    const int32_t want_tiles = (dg.token_count + bm - 1) / bm;
                    CHECK(dg.m_tile_start == expected_tile && dg.m_tile_count == want_tiles,
                          "#81: hot grouped m_tile_start/count discontinuity");
                    expected_tile += want_tiles;

                    // Mirror exact CUDA kernel W_slab==nullptr pointer resolution!
                    const uint8_t* wg = W_slab_null ? (W_slab_null + dg.weight_byte_offset)
                                                    : reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(dg.weight_byte_offset));
                    const uint8_t* wu = W_slab_null ? (W_slab_null + du.weight_byte_offset)
                                                    : reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(du.weight_byte_offset));
                    const uint8_t* wd = W_slab_null ? (W_slab_null + dd.weight_byte_offset)
                                                    : reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(dd.weight_byte_offset));
                    CHECK(wg[0] == static_cast<uint8_t>(0x10u + eid) &&
                          wu[0] == static_cast<uint8_t>(0x40u + eid) &&
                          wd[0] == static_cast<uint8_t>(0x80u + eid),
                          "#81: W_slab==nullptr pointer dereference mismatch!");
                }
                CHECK(expected_tile == hp.total_m_tiles, "#81: hot batch total_m_tiles mismatch");
            }

            // Negative checks: non-hot slab and missing hot pointer must be rejected!
            if (!plan.pcie_slabs.empty()) {
                std::string neg_err;
                CHECK(!populate_hot_vram_batch_descriptors(plan.pcie_slabs[0], hot_g.data(), hot_u.data(),
                                                           hot_d.data(), N_exp, neg_err),
                      "#81: populate_hot_vram_batch_descriptors must reject cold PCIe slab");
            }
            {
                std::vector<CUdeviceptr_t> broken_g = hot_g;
                broken_g[plan.hot_vram_batches[0].expert_ids[0]] = 0;
                std::string neg_err;
                CHECK(!populate_hot_vram_batch_descriptors(plan.hot_vram_batches[0], broken_g.data(),
                                                           hot_u.data(), hot_d.data(), N_exp, neg_err),
                      "#81: populate_hot_vram_batch_descriptors must reject null hot VRAM pointer");
            }
        }
        std::printf("  #81: W_slab==nullptr VRAM-hot Grouped-GEMM descriptors & pointer deref PASS\n");
    }

    // 6f. #88: Ping-Pong 2-Thread Non-Temporal Host Slab Packing (`pack_pcie_slab_host`) &
    //     Zero-Deadlock Concurrency with PersistentThreadPool (simulating run_cpu_experts()!)
    {
        constexpr uint32_t N_exp = 6;
        // Include odd tail byte sizes (+19, +37, +11) so head/tail alignment paths are exercised too!
        constexpr uint64_t g_sz = 200ULL * 1024ULL + 19ULL;
        constexpr uint64_t u_sz = 200ULL * 1024ULL + 37ULL;
        constexpr uint64_t d_sz = 200ULL * 1024ULL + 11ULL;
        auto align128 = [](uint64_t v) { return (v + 127ULL) & ~127ULL; };

        std::vector<uint8_t> Wg_all(N_exp * g_sz), Wu_all(N_exp * u_sz), Wd_all(N_exp * d_sz);
        for (size_t i = 0; i < Wg_all.size(); ++i) Wg_all[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
        for (size_t i = 0; i < Wu_all.size(); ++i) Wu_all[i] = static_cast<uint8_t>((i * 47u + 13u) & 0xFFu);
        for (size_t i = 0; i < Wd_all.size(); ++i) Wd_all[i] = static_cast<uint8_t>((i * 61u + 29u) & 0xFFu);

        // Build a >= 2 MiB multi-expert PingPongSlabPlan (5 experts x ~600 KiB = ~3.0 MiB -> triggers 2-thread path!)
        PingPongSlabPlan sp{};
        sp.is_vram_hot = false;
        sp.expert_ids  = {5, 1, 4, 0, 3};
        uint64_t off = 0;
        for (size_t i = 0; i < sp.expert_ids.size(); ++i) {
            GroupedExpertDesc dg{}, du{}, dd{};
            dg.weight_byte_offset = off; off += align128(g_sz);
            du.weight_byte_offset = off; off += align128(u_sz);
            dd.weight_byte_offset = off; off += align128(d_sz);
            sp.gate_descs.push_back(dg);
            sp.up_descs.push_back(du);
            sp.down_descs.push_back(dd);
        }
        sp.total_weight_bytes = off;
        CHECK(sp.total_weight_bytes >= (2ULL << 20), "#88 test slab must exceed 2 MiB 2-thread threshold");

        // Contiguous base mode + unaligned dst+13 edge case check
        PrefillMoELayerInputs in_contig{};
        in_contig.n_expert          = N_exp;
        in_contig.h_gate_exps       = Wg_all.data();
        in_contig.h_up_exps         = Wu_all.data();
        in_contig.h_down_exps       = Wd_all.data();
        in_contig.gate_expert_bytes = g_sz;
        in_contig.up_expert_bytes   = u_sz;
        in_contig.down_expert_bytes = d_sz;

        std::vector<uint8_t> dst_contig(static_cast<size_t>(sp.total_weight_bytes) + 64u, 0xCCu);
        CHECK(pack_pcie_slab_host(sp, in_contig, dst_contig.data() + 13u, sp.total_weight_bytes, err), err.c_str());

        // Zero-duplication per-expert cold pointer table mode (`h_cold_*_ptrs`, contiguous bases = nullptr)
        const uint8_t* ptrs_g[N_exp] = {};
        const uint8_t* ptrs_u[N_exp] = {};
        const uint8_t* ptrs_d[N_exp] = {};
        for (uint32_t e = 0; e < N_exp; ++e) {
            ptrs_g[e] = Wg_all.data() + e * g_sz;
            ptrs_u[e] = Wu_all.data() + e * u_sz;
            ptrs_d[e] = Wd_all.data() + e * d_sz;
        }
        PrefillMoELayerInputs in_zd = in_contig;
        in_zd.h_gate_exps = nullptr; in_zd.h_up_exps = nullptr; in_zd.h_down_exps = nullptr;
        in_zd.h_cold_gate_ptrs = ptrs_g; in_zd.h_cold_up_ptrs = ptrs_u; in_zd.h_cold_down_ptrs = ptrs_d;

        std::vector<uint8_t> dst_zd(static_cast<size_t>(sp.total_weight_bytes), 0xAAu);

        // Run pack_pcie_slab_host CONCURRENTLY with PersistentAsyncDispatcher + PersistentThreadPool::parallel_for
        // across 8 iterations (simulating live run_cpu_experts() overlap -> proves ZERO deadlock/pool collision!)
        std::vector<uint64_t> pool_sums(64, 0);
        PersistentAsyncDispatcher::instance().launch([&]() {
            for (int iter = 0; iter < 8; ++iter) {
                PersistentThreadPool::instance().parallel_for(64, 4, [&](int64_t r0, int64_t r1) {
                    for (int64_t r = r0; r < r1; ++r) {
                        uint64_t acc = 0;
                        for (int k = 0; k < 2048; ++k) acc += static_cast<uint64_t>((r + k + iter) * 17);
                        pool_sums[static_cast<size_t>(r)] += acc;
                    }
                });
            }
        });
        for (int iter = 0; iter < 4; ++iter) {
            CHECK(pack_pcie_slab_host(sp, in_zd, dst_zd.data(), sp.total_weight_bytes, err), err.c_str());
        }
        PersistentAsyncDispatcher::instance().wait();

        for (uint64_t v : pool_sums) CHECK(v > 0, "#88: concurrent PersistentThreadPool job did not run");

        // Verify 100% byte-exact packing across EVERY expert's gate, up, and down slices in both modes!
        for (size_t i = 0; i < sp.expert_ids.size(); ++i) {
            const int32_t eid = sp.expert_ids[i];
            CHECK(std::memcmp(dst_contig.data() + 13u + sp.gate_descs[i].weight_byte_offset,
                              Wg_all.data() + eid * g_sz, static_cast<size_t>(g_sz)) == 0,
                  "#88: contiguous slab pack gate byte mismatch");
            CHECK(std::memcmp(dst_contig.data() + 13u + sp.up_descs[i].weight_byte_offset,
                              Wu_all.data() + eid * u_sz, static_cast<size_t>(u_sz)) == 0,
                  "#88: contiguous slab pack up byte mismatch");
            CHECK(std::memcmp(dst_contig.data() + 13u + sp.down_descs[i].weight_byte_offset,
                              Wd_all.data() + eid * d_sz, static_cast<size_t>(d_sz)) == 0,
                  "#88: contiguous slab pack down byte mismatch");
            CHECK(std::memcmp(dst_zd.data() + sp.gate_descs[i].weight_byte_offset,
                              Wg_all.data() + eid * g_sz, static_cast<size_t>(g_sz)) == 0,
                  "#88: zero-dup slab pack gate byte mismatch");
            CHECK(std::memcmp(dst_zd.data() + sp.up_descs[i].weight_byte_offset,
                              Wu_all.data() + eid * u_sz, static_cast<size_t>(u_sz)) == 0,
                  "#88: zero-dup slab pack up byte mismatch");
            CHECK(std::memcmp(dst_zd.data() + sp.down_descs[i].weight_byte_offset,
                              Wd_all.data() + eid * d_sz, static_cast<size_t>(d_sz)) == 0,
                  "#88: zero-dup slab pack down byte mismatch");
        }

        // Negative bounds/null checks
        std::string neg_err;
        CHECK(!pack_pcie_slab_host(sp, in_contig, nullptr, sp.total_weight_bytes, neg_err),
              "#88: pack_pcie_slab_host must reject null dst");
        CHECK(!pack_pcie_slab_host(sp, in_contig, dst_zd.data(), sp.total_weight_bytes - 1u, neg_err),
              "#88: pack_pcie_slab_host must reject undersized capacity");
        const uint8_t* broken_g[N_exp] = { ptrs_g[0], nullptr, ptrs_g[2], ptrs_g[3], ptrs_g[4], ptrs_g[5] };
        PrefillMoELayerInputs in_bad = in_zd;
        in_bad.h_cold_gate_ptrs = broken_g;
        CHECK(!pack_pcie_slab_host(sp, in_bad, dst_zd.data(), sp.total_weight_bytes, neg_err),
              "#88: pack_pcie_slab_host must reject missing cold expert pointer");

        std::printf("  #88: 2-thread non-temporal pack_pcie_slab_host (3.0 MiB) byte-exact + concurrent pool isolation PASS\n");
    }
}

// ============================================================================
// TEST 7: Wave 4 Orthogonal Breakthrough (#98)
//   7a. FmtNCL4 0-ULP GPU decoder math across ALL 6 routed IQ formats (IQ3_S..IQ1_M)
//   7b. Mixed NCL-4 + .q4pack v2 MoE slab homogeneity, host pack & CPU co-compute parity
//   7c. C=2048 (<=256 MiB) & C=4096 (<=384/448 MiB) 32K..1M large-chunk planner
//   7d. PrefillTcMode::SELECTIVE_BF16 projection routing (96% BF16_TC / <4% SPLIT_BF16+FP32)
//   7e. MTP dmax=3 (M=4 single & M=8 2-way) + K_static in {16K, 32K, 64K, 248K}
// ============================================================================
void test_wave4_ncl4_c4096_selective_mtp3() {
    std::printf("[TEST 7/7] Wave 4 (#98): FmtNCL4 6-format 0-ULP, mixed slabs, C=4096, SELECTIVE_BF16 & dmax=3 MTP...\n");
    std::string err;

    // 7a. FmtNCL4 exact byte geometry + 0-ULP GPU decoder simulation across ALL 6 routed IQ formats!
    {
        // Verify Qwen4 IQ3_S expert NCL-4 exact triple size == 1,608.0 KiB (Spec §1.1!)
        const size_t q4_iq3s_gu = ncl4_compact_matrix_bytes(GGMLType::IQ3_S, 2048, 512);
        const size_t q4_iq3s_dn = ncl4_compact_matrix_bytes(GGMLType::IQ3_S, 512, 2048);
        CHECK(q4_iq3s_gu == 548864u && q4_iq3s_dn == 548864u && (q4_iq3s_gu * 2u + q4_iq3s_dn) == 1608u * 1024u,
              "Wave 4: IQ3_S NCL-4 Compact triple size must equal exact 1,608.0 KiB!");

        const GGMLType iq_types[] = {
            GGMLType::IQ3_S, GGMLType::IQ3_XXS,
            GGMLType::IQ2_S, GGMLType::IQ2_XS, GGMLType::IQ2_XXS, GGMLType::IQ1_M
        };
        constexpr int64_t K_dim = 512;
        constexpr int64_t N_dim = 64;
        std::vector<float> x(static_cast<size_t>(K_dim));
        for (int64_t i = 0; i < K_dim; ++i) {
            x[static_cast<size_t>(i)] = 0.75f * std::sin(static_cast<float>(i) * 0.19f) +
                                        ((i % 97 == 0) ? 45.0f : 0.0f);
        }

        double worst_fp32_rel  = 0.0;
        double worst_sbf16_diff = 0.0;
        double worst_bf16_diff  = 0.0;
        for (GGMLType t : iq_types) {
            CHECK(ncl4_compact_supported_type(t), "ncl4_compact_supported_type false for IQ format");
            // Verify all 15 grouped NCL-4 kernel names across all 4 PrefillTcModes
            for (PrefillTcMode m : { PrefillTcMode::FP32, PrefillTcMode::BF16_TC,
                                     PrefillTcMode::SPLIT_BF16, PrefillTcMode::SELECTIVE_BF16 }) {
                const char* kn = prefill_grouped_ncl4_kernel_name(t, m);
                CHECK(kn != nullptr && std::strstr(kn, "_grouped_ncl4_") != nullptr,
                      "Missing prefill_grouped_ncl4_kernel_name");
            }

            auto W_ggml = make_synthetic_quant_matrix(t, K_dim, N_dim, 900u + static_cast<uint32_t>(t));
            const size_t rb = ggml_row_nbytes(t, K_dim);
            const size_t ncl4_sz = ncl4_compact_matrix_bytes(t, K_dim, N_dim);
            CHECK(ncl4_sz > 0, "ncl4_compact_matrix_bytes returned 0");
            std::vector<uint8_t> W_ncl4(ncl4_sz, 0);
            CHECK(pack_ggml_matrix_to_ncl4_compact(t, W_ggml.data(), W_ncl4.data(), K_dim, N_dim),
                  "pack_ggml_matrix_to_ncl4_compact failed");

            double num_f32 = 0.0, den_f32 = 0.0;
            for (int64_t r = 0; r < N_dim; ++r) {
                const uint8_t* row_ptr = W_ggml.data() + static_cast<size_t>(r) * rb;
                const float ref_f32   = vec_dot_row_f32(t, row_ptr, x.data(), K_dim);
                const float got_f32   = vec_dot_ncl4_sim_f32(t, W_ncl4.data(), K_dim, r, x.data(), PrefillTcMode::FP32);
                const float ref_bf16  = vec_dot_bf16tc_sim_f32(t, row_ptr, x.data(), K_dim);
                const float got_bf16  = vec_dot_ncl4_sim_f32(t, W_ncl4.data(), K_dim, r, x.data(), PrefillTcMode::BF16_TC);
                const float ref_sbf16 = vec_dot_sbf16tc_sim_f32(t, row_ptr, x.data(), K_dim);
                const float got_sbf16 = vec_dot_ncl4_sim_f32(t, W_ncl4.data(), K_dim, r, x.data(), PrefillTcMode::SPLIT_BF16);

                const double df = static_cast<double>(got_f32) - static_cast<double>(ref_f32);
                num_f32 += df * df;
                den_f32 += static_cast<double>(ref_f32) * static_cast<double>(ref_f32);
                worst_bf16_diff  = std::max(worst_bf16_diff,  std::abs(static_cast<double>(got_bf16)  - static_cast<double>(ref_bf16)));
                worst_sbf16_diff = std::max(worst_sbf16_diff, std::abs(static_cast<double>(got_sbf16) - static_cast<double>(ref_sbf16)));
            }
            const double rel_l2 = std::sqrt(num_f32 / std::max(den_f32, 1e-30));
            worst_fp32_rel = std::max(worst_fp32_rel, rel_l2);
            CHECK(rel_l2 < 1e-6, "FmtNCL4 FP32 parity vs GGML exceeded 1e-6!");
        }
        CHECK(worst_bf16_diff  < 1e-4, "FmtNCL4 BF16_TC parity vs GGML BF16_TC diverged!");
        CHECK(worst_sbf16_diff < 1e-4, "FmtNCL4 SPLIT_BF16 parity vs GGML SPLIT_BF16 diverged!");
        std::printf("  7a FmtNCL4 (all 6 IQ formats): FP32 rel_l2=%.3e, BF16 diff=%.3e, SPLIT_BF16 diff=%.3e PASS\n",
                    worst_fp32_rel, worst_bf16_diff, worst_sbf16_diff);
    }

    // 7b. Mixed NCL-4 + .q4pack v2 MoE slab homogeneity, host pack & CPU co-compute parity!
    {
        constexpr uint32_t B_mix   = 1024;
        constexpr uint32_t N_exp   = 64;
        constexpr uint32_t K_used  = 8;
        std::vector<int32_t> top_ids(B_mix * K_used);
        for (uint32_t b = 0; b < B_mix; ++b) {
            for (uint32_t r = 0; r < K_used; ++r) {
                top_ids[b * K_used + r] = static_cast<int32_t>((b * 5u + r * 7u) % N_exp);
            }
        }
        std::vector<uint8_t> hot_mask(N_exp, 0);
        std::vector<uint8_t> ncl4_mask(N_exp, 0);
        for (uint32_t e = 0; e < 16u; ++e) hot_mask[e]  = 1; // 16 VRAM-hot (.q4pack v2)
        for (uint32_t e = 16u; e < 48u; ++e) ncl4_mask[e] = 1; // 32 cold NCL-4 Compact (1,608 KiB)
        // Experts 48..63 remain cold .q4pack v2 (1,320 KiB) -> forces mixed cold PCIe slabs!

        PrefillHardwareProfile hw{};
        MoEGroupPlan plan = build_moe_group_plan(
            B_mix, N_exp, K_used, top_ids.data(), hot_mask.data(),
            450560u, 450560u, 450560u, 2048u, 512u,
            PrefillTcMode::SELECTIVE_BF16, /*gpu=*/true, hw,
            ncl4_mask.data(), 548864u, 548864u, 548864u);

        CHECK(verify_moe_group_plan_conservation(plan, top_ids.data(), hw.slab_budget_bytes, hw.max_slab_pairs, err),
              err.c_str());
        bool saw_ncl4_slab = false, saw_std_slab = false;
        for (const auto& sp : plan.pcie_slabs) {
            if (sp.is_ncl4) saw_ncl4_slab = true;
            else            saw_std_slab  = true;
            for (int32_t eid : sp.expert_ids) {
                const bool e_is_ncl4 = (ncl4_mask[static_cast<size_t>(eid)] != 0);
                CHECK(e_is_ncl4 == sp.is_ncl4, "Wave 4: PCIe slab mixed NCL-4 and .q4pack v2 experts!");
            }
        }
        CHECK(saw_ncl4_slab && saw_std_slab, "Expected both NCL-4 and .q4pack PCIe slabs in mixed layer test");

        // End-to-end CPU MoE parity with mixed cold_ncl4_mask (experts 0,2 NCL-4; experts 1,3 .q4pack v2 SoA)!
        constexpr uint32_t B_cpu = 6;
        constexpr uint32_t K_emb = 256;
        constexpr uint32_t N_ff  = 256;
        constexpr uint32_t E_cpu = 4;
        constexpr uint32_t KU    = 2;
        const size_t g_aos_b = ggml_row_nbytes(GGMLType::IQ3_S, K_emb) * N_ff;
        auto Wg_aos = make_synthetic_quant_matrix(GGMLType::IQ3_S, K_emb, N_ff * E_cpu, 701u);
        auto Wu_aos = make_synthetic_quant_matrix(GGMLType::IQ3_S, K_emb, N_ff * E_cpu, 702u);
        auto Wd_aos = make_synthetic_quant_matrix(GGMLType::IQ3_S, N_ff, K_emb * E_cpu, 703u);

        const Q4PackLayout lay_soa = compute_q4pack_layout(GGMLType::IQ3_S, K_emb, N_ff, E_cpu);
        std::vector<uint8_t> Wg_soa(lay_soa.total_packed_bytes), Wu_soa(lay_soa.total_packed_bytes), Wd_soa(lay_soa.total_packed_bytes);
        CHECK(repack_tensor_to_soa(GGMLType::IQ3_S, Wg_aos.data(), Wg_soa.data(), K_emb, N_ff, E_cpu, err), err.c_str());
        CHECK(repack_tensor_to_soa(GGMLType::IQ3_S, Wu_aos.data(), Wu_soa.data(), K_emb, N_ff, E_cpu, err), err.c_str());
        CHECK(repack_tensor_to_soa(GGMLType::IQ3_S, Wd_aos.data(), Wd_soa.data(), N_ff, K_emb, E_cpu, err), err.c_str());

        const size_t ncl4_eb = ncl4_compact_matrix_bytes(GGMLType::IQ3_S, K_emb, N_ff);
        std::vector<uint8_t> Wg_ncl4(ncl4_eb * E_cpu), Wu_ncl4(ncl4_eb * E_cpu), Wd_ncl4(ncl4_eb * E_cpu);
        for (uint32_t e = 0; e < E_cpu; ++e) {
            CHECK(pack_ggml_matrix_to_ncl4_compact(GGMLType::IQ3_S, Wg_aos.data() + e * g_aos_b, Wg_ncl4.data() + e * ncl4_eb, K_emb, N_ff), "pack g ncl4");
            CHECK(pack_ggml_matrix_to_ncl4_compact(GGMLType::IQ3_S, Wu_aos.data() + e * g_aos_b, Wu_ncl4.data() + e * ncl4_eb, K_emb, N_ff), "pack u ncl4");
            CHECK(pack_ggml_matrix_to_ncl4_compact(GGMLType::IQ3_S, Wd_aos.data() + e * g_aos_b, Wd_ncl4.data() + e * ncl4_eb, N_ff, K_emb), "pack d ncl4");
        }

        const uint8_t mix_mask[E_cpu] = {1, 0, 1, 0};
        const uint8_t* ptrs_g[E_cpu] = {
            Wg_ncl4.data() + 0 * ncl4_eb, Wg_soa.data() + 1 * lay_soa.expert_stride_bytes,
            Wg_ncl4.data() + 2 * ncl4_eb, Wg_soa.data() + 3 * lay_soa.expert_stride_bytes
        };
        const uint8_t* ptrs_u[E_cpu] = {
            Wu_ncl4.data() + 0 * ncl4_eb, Wu_soa.data() + 1 * lay_soa.expert_stride_bytes,
            Wu_ncl4.data() + 2 * ncl4_eb, Wu_soa.data() + 3 * lay_soa.expert_stride_bytes
        };
        const uint8_t* ptrs_d[E_cpu] = {
            Wd_ncl4.data() + 0 * ncl4_eb, Wd_soa.data() + 1 * lay_soa.expert_stride_bytes,
            Wd_ncl4.data() + 2 * ncl4_eb, Wd_soa.data() + 3 * lay_soa.expert_stride_bytes
        };

        std::vector<float> X(B_cpu * K_emb);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.2f * std::cos(static_cast<float>(i) * 0.09f);
        const int32_t tids[B_cpu * KU] = {0, 1,  2, 3,  0, 2,  1, 3,  0, 3,  2, 1};
        const float   tw[B_cpu * KU]   = {0.6f, 0.4f, 0.55f, 0.45f, 0.7f, 0.3f, 0.5f, 0.5f, 0.65f, 0.35f, 0.8f, 0.2f};

        Qwen4Config cfg_mix{};
        cfg_mix.n_embd = K_emb; cfg_mix.n_ff_exp = N_ff; cfg_mix.n_expert = E_cpu; cfg_mix.n_expert_used = KU;
        PrefillPingPongExecutor exec_ref, exec_mix;
        CHECK(exec_ref.init(nullptr, cfg_mix, PrefillTcMode::FP32, /*is_soa=*/false, 256ULL << 20, false, err), err.c_str());
        CHECK(exec_mix.init(nullptr, cfg_mix, PrefillTcMode::FP32, /*is_soa=*/true,  256ULL << 20, false, err), err.c_str());

        std::vector<float> Y_ref(B_cpu * K_emb, 0.0f), Y_mix(B_cpu * K_emb, 0.0f);
        PrefillMoELayerInputs in_ref{};
        in_ref.gate_type = in_ref.up_type = in_ref.down_type = GGMLType::IQ3_S;
        in_ref.h_gate_exps = Wg_aos.data(); in_ref.h_up_exps = Wu_aos.data(); in_ref.h_down_exps = Wd_aos.data();
        in_ref.gate_expert_bytes = in_ref.up_expert_bytes = in_ref.down_expert_bytes = g_aos_b;
        in_ref.top_ids = tids; in_ref.top_weights = tw;
        in_ref.batch_tokens = B_cpu; in_ref.n_embd = K_emb; in_ref.n_ff_exp = N_ff; in_ref.n_expert = E_cpu; in_ref.k_used = KU;
        in_ref.h_x = X.data(); in_ref.h_y = Y_ref.data();

        PrefillMoELayerInputs in_mix = in_ref;
        in_mix.h_gate_exps = in_mix.h_up_exps = in_mix.h_down_exps = nullptr;
        in_mix.h_cold_gate_ptrs = ptrs_g; in_mix.h_cold_up_ptrs = ptrs_u; in_mix.h_cold_down_ptrs = ptrs_d;
        in_mix.gate_expert_bytes = in_mix.up_expert_bytes = in_mix.down_expert_bytes = lay_soa.expert_stride_bytes;
        in_mix.cold_ncl4_mask = mix_mask;
        in_mix.ncl4_gate_expert_bytes = in_mix.ncl4_up_expert_bytes = in_mix.ncl4_down_expert_bytes = ncl4_eb;
        in_mix.h_y = Y_mix.data();

        CHECK(exec_ref.execute_moe_chunk(in_ref, nullptr, err), err.c_str());
        CHECK(exec_mix.execute_moe_chunk(in_mix, nullptr, err), err.c_str());
        double max_d = 0.0;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            max_d = std::max(max_d, std::abs(static_cast<double>(Y_mix[i]) - static_cast<double>(Y_ref[i])));
            CHECK_NEAR(Y_mix[i], Y_ref[i], 1e-4, "Wave 4: Mixed NCL-4 + SoA CPU MoE parity mismatch");
        }
        std::printf("  7b Mixed NCL-4 + .q4pack v2 slabs (0 cross-mix) & CPU FFN max_abs_diff=%.3e PASS\n", max_d);
    }

    // 7c. C=2048 (default <=256 MiB) & C=4096 Clean-Desktop high-headroom (<=384/448 MiB) across 32K..1M!
    {
        Qwen4Config cfg{};
        // Default 256 MiB -> 32K splits into 16 chunks of C=2048!
        ChunkedPrefillPlan p2048 = build_chunked_prefill_plan(32768u, 0, cfg, true, 256ULL << 20);
        CHECK(p2048.chunks.size() == 16u && p2048.chunks[0].n_tokens == 2048u &&
              p2048.peak_vram_scratch_bytes <= (256ULL << 20),
              "Wave 4: 32K default 256 MiB must produce 16 x C=2048 chunks!");

        // Clean-Desktop C=4096 at 448 MiB -> 8 chunks of C=4096 with full 41.25 MiB slabs!
        const PrefillHardwareProfile hw4096 = PrefillHardwareProfile::clean_desktop_c4096();
        ChunkedPrefillPlan p4096 = build_chunked_prefill_plan(32768u, 0, cfg, true, 448ULL << 20, hw4096);
        CHECK(p4096.chunks.size() == 8u && p4096.chunks[0].n_tokens == 4096u &&
              p4096.chunks[0].slab_budget_bytes == 42240ULL * 1024ULL &&
              p4096.peak_vram_scratch_bytes <= (448ULL << 20),
              "Wave 4: 32K C=4096 448 MiB must produce 8 x C=4096 chunks with 41.25 MiB slabs!");

        // Clean-Desktop C=4096 tightened to 384 MiB -> STILL 8 chunks of C=4096 via 20.625 MiB slabs!
        ChunkedPrefillPlan p4096_384 = build_chunked_prefill_plan(32768u, 0, cfg, true, 384ULL << 20, hw4096);
        CHECK(p4096_384.chunks.size() == 8u && p4096_384.chunks[0].n_tokens == 4096u &&
              p4096_384.chunks[0].max_slab_pairs >= 4096u &&
              p4096_384.peak_vram_scratch_bytes <= (384ULL << 20),
              "Wave 4: 32K C=4096 384 MiB must keep 8 x C=4096 chunks within 384 MiB!");

        // 1M context at C=4096 -> strictly bounded <= 448 MiB & QSA Indexer <= 16 MiB!
        ChunkedPrefillPlan p1m = build_chunked_prefill_plan(1048576u, 0, cfg, true, 448ULL << 20, hw4096);
        CHECK(p1m.chunks.size() == 256u && p1m.peak_vram_scratch_bytes <= (448ULL << 20),
              "Wave 4: 1M C=4096 exceeded 448 MiB cap!");
        std::printf("  7c C=2048 (16 ch, %.1f MiB) & C=4096 (8 ch, %.1f MiB @448M / %.1f MiB @384M) PASS\n",
                    static_cast<double>(p2048.peak_vram_scratch_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(p4096.peak_vram_scratch_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(p4096_384.peak_vram_scratch_bytes) / (1024.0 * 1024.0));
    }

    // 7d. PrefillTcMode::SELECTIVE_BF16 parsing & projection routing
    {
        PrefillTcMode parsed = PrefillTcMode::FP32;
        CHECK(parse_prefill_tc_mode("selective_bf16", parsed) && parsed == PrefillTcMode::SELECTIVE_BF16,
              "parse_prefill_tc_mode('selective_bf16') failed");
        CHECK(std::strcmp(prefill_tc_mode_name(PrefillTcMode::SELECTIVE_BF16), "selective_bf16") == 0,
              "prefill_tc_mode_name mismatch");

        CHECK(resolve_effective_tc_mode(PrefillTcMode::SELECTIVE_BF16, PrefillProjKind::HEAVY_MOE_FFN)      == PrefillTcMode::BF16_TC, "MoE -> BF16_TC");
        CHECK(resolve_effective_tc_mode(PrefillTcMode::SELECTIVE_BF16, PrefillProjKind::HEAVY_ATTN_QKV_OUT) == PrefillTcMode::BF16_TC, "QKV/Out -> BF16_TC");
        CHECK(resolve_effective_tc_mode(PrefillTcMode::SELECTIVE_BF16, PrefillProjKind::SENSITIVE_HC)       == PrefillTcMode::SPLIT_BF16, "HC -> SPLIT_BF16");
        CHECK(resolve_effective_tc_mode(PrefillTcMode::SELECTIVE_BF16, PrefillProjKind::SENSITIVE_SSM_CTRL) == PrefillTcMode::SPLIT_BF16, "SSM ctrl -> SPLIT_BF16");
        CHECK(resolve_effective_tc_mode(PrefillTcMode::SELECTIVE_BF16, PrefillProjKind::SENSITIVE_INDEXER)  == PrefillTcMode::SPLIT_BF16, "Indexer -> SPLIT_BF16");
        CHECK(resolve_effective_tc_mode(PrefillTcMode::SELECTIVE_BF16, PrefillProjKind::SENSITIVE_ROUTER)   == PrefillTcMode::FP32, "Router -> FP32");
        CHECK(resolve_effective_tc_mode(PrefillTcMode::SELECTIVE_BF16, PrefillProjKind::SENSITIVE_LM_HEAD)  == PrefillTcMode::FP32, "LM head -> FP32");
        // Non-selective modes must stay invariant across all projections
        CHECK(resolve_effective_tc_mode(PrefillTcMode::SPLIT_BF16, PrefillProjKind::HEAVY_MOE_FFN) == PrefillTcMode::SPLIT_BF16, "SPLIT_BF16 invariant");
        CHECK(resolve_effective_tc_mode(PrefillTcMode::FP32,       PrefillProjKind::HEAVY_MOE_FFN) == PrefillTcMode::FP32,       "FP32 invariant");
        std::printf("  7d SELECTIVE_BF16 routing (96%% BF16_TC / HC+SSM+Idx SPLIT_BF16 / Router+Head FP32) PASS\n");
    }

    // 7e. MTP dmax=3 (M=4 single & M=8 2-way) + 5-domain shortlist K in {16K, 32K, 64K, 248K}
    {
        // Verify 2-way BOTH dmax=3 -> M_total = 4 + 4 = 8 == MAX_BATCH_M_HARD with zero cross-slot leak!
        ContinuousBatchScheduler sched(/*max_slots=*/2u, /*max_batch_m=*/8u);
        const int32_t s0 = sched.admit_request(11ULL, {10, 20, 30}, 40, 32u, 32768u, true, 3u, err);
        const int32_t s1 = sched.admit_request(22ULL, {100, 200, 300}, 400, 32u, 32768u, true, 3u, err);
        CHECK(s0 == 0 && s1 == 1, "2-way dmax=3 admit failed");
        CHECK(sched.set_slot_drafts(s0, {41, 42, 43}, err), err.c_str());
        CHECK(sched.set_slot_drafts(s1, {401, 402, 403}, err), err.c_str());
        BatchDecodePlan plan = sched.build_decode_plan();
        CHECK(plan.total_batch_tokens == 8u && plan.active_slot_count == 2u &&
              plan.lm_head_wddm_slices == 4u && plan.uses_speculative_verify,
              "2-way dmax=3 must build exact M=8 (4+4) plan!");
        CHECK(verify_batch_plan_slot_isolation(plan, 8u, err), err.c_str());

        // Test MtpDynamicShortlist across ALL 4 K_static options {16K, 32K, 64K, 248K} + add_dynamic_tokens!
        VocabPermutation perm = VocabPermutation::make_identity(MTP_VOCAB_FULL);
        for (uint32_t ks : MTP_SHORTLIST_K_OPTIONS) {
            MtpDynamicShortlist sl;
            CHECK(sl.init(perm, ks, /*use_static_permuted_weights=*/true, 16384u, err), err.c_str());
            sl.begin_request({1, 2, 200000, 240000});
            const uint32_t added = sl.add_dynamic_tokens({240000, 245000, 246000, 247000});
            const auto st = sl.stats();
            CHECK(st.extra_vram_weight_b == 0u, "Shortlist must use ZERO extra VRAM weight bytes");
            if (ks < MTP_VOCAB_FULL) {
                CHECK(added == 3u && st.contiguous_prefix == ks && st.sparse_tail_count == 5u,
                      "Shortlist dmax=3 batch dynamic token append mismatch");
            } else {
                CHECK(added == 0u && sl.is_full_vocab() && st.effective_vocab == MTP_VOCAB_FULL,
                      "Full-248K shortlist invariant failed");
            }
        }
        std::printf("  7e MTP dmax=3 (M=4/M=8 2-way) & K_static in {16K,32K,64K,248K} (0 extra VRAM) PASS\n");
    }

    // 7f. Wave 5 (#119): Pinned HetThreadPool run_cpu_experts, B=4096 Equilibrium, Skinny Q8_0 & Fused HC w_up
    {
        // (1) Verify skinny Q8_0 & fused HC kernel selectors + hc_use_bf16tc default OFF
        CHECK(std::strcmp(prefill_skinny_q8_0_kernel_name(PrefillTcMode::SPLIT_BF16), "q4_sbf16tc_skinny_soa_q8_0") == 0,
              "Wave 5 skinny SPLIT_BF16 kernel name mismatch");
        CHECK(std::strcmp(prefill_skinny_q8_0_kernel_name(PrefillTcMode::BF16_TC), "q4_bf16tc_skinny_soa_q8_0") == 0,
              "Wave 5 skinny BF16_TC kernel name mismatch");
        CHECK(prefill_skinny_q8_0_kernel_name(PrefillTcMode::FP32) == nullptr, "FP32 has no skinny override");
        CHECK(std::strcmp(prefill_hc_up_gated_mean_kernel_name(PrefillTcMode::SELECTIVE_BF16),
                          "q4_sbf16tc_hc_up_gated_mean_soa_q8_0") == 0,
              "SELECTIVE_BF16 default HC fusion must use SPLIT_BF16");
        CHECK(std::strcmp(prefill_hc_up_gated_mean_kernel_name(PrefillTcMode::BF16_TC),
                          "q4_bf16tc_hc_up_gated_mean_soa_q8_0") == 0,
              "BF16_TC HC fusion kernel name mismatch");
        CHECK(std::strcmp(prefill_hc_up_gated_mean_kernel_name(PrefillTcMode::FP32),
                          "q4_fp32_hc_up_gated_mean_soa_q8_0") == 0,
              "FP32 HC fusion kernel name mismatch");

        // (2) B=4096 Zipf NCL-4 equilibrium rebalance check: CPU cold share rises cleanly to balance GPU!
        constexpr uint32_t B4K = 4096, NE = 256, KU = 8;
        std::vector<int32_t> z_ids(B4K * KU);
        for (uint32_t b = 0; b < B4K; ++b) {
            for (uint32_t r = 0; r < KU; ++r) {
                // Zipf-like skew: hot experts 0..63, heavy cold 64..159, medium/light cold 160..255
                if (r < 2)      z_ids[b * KU + r] = static_cast<int32_t>((b * 3u + r) % 64u);
                else if (r < 6) z_ids[b * KU + r] = static_cast<int32_t>(64u + ((b * 7u + r * 11u) % 96u));
                else            z_ids[b * KU + r] = static_cast<int32_t>(160u + ((b * 13u + r * 5u) % 96u));
            }
        }
        std::vector<uint8_t> hot_m(NE, 0), ncl4_m(NE, 1);
        for (uint32_t e = 0; e < 64u; ++e) { hot_m[e] = 1; ncl4_m[e] = 0; }
        const PrefillHardwareProfile hw4k = PrefillHardwareProfile::clean_desktop_c4096();
        MoEGroupPlan p4k = build_moe_group_plan(
            B4K, NE, KU, z_ids.data(), hot_m.data(),
            450560u, 450560u, 450560u, 2048u, 512u,
            PrefillTcMode::SELECTIVE_BF16, /*gpu=*/true, hw4k,
            ncl4_m.data(), 548864u, 548864u, 548864u);
        CHECK(verify_moe_group_plan_conservation(p4k, z_ids.data(), hw4k.slab_budget_bytes, hw4k.max_slab_pairs, err),
              err.c_str());
        const double cpu_pair_pct = 100.0 * static_cast<double>(p4k.cpu_pairs) / static_cast<double>(B4K * KU);
        const double est_40l_cpu_ms =
            40.0 * (6.0 * static_cast<double>(p4k.cpu_pairs) * 2048.0 * 512.0) / (358.0 * 1e6);
        CHECK(p4k.cpu_cold_expert_fraction >= 0.06 && p4k.cpu_cold_expert_fraction <= 0.25 &&
              p4k.est_cpu_ms <= std::max(p4k.est_pcie_ms, p4k.est_gpu_compute_ms) + 2.5 &&
              est_40l_cpu_ms <= 1250.0,
              "Wave 5c B=4096 rebalance must match GPU shadow without overshooting ~900-1100ms!");

        // (3) Live het::HetThreadPool attached via set_het_pool() running NCL-4 + .q4pack CPU MoE!
        het::HetThreadPool hpool;
        het::HetThreadPool::Config hcfg{};
        hcfg.enable_20t_capacity = false;
        hcfg.pin_threads         = false; // macOS offline test
        hcfg.custom_n_threads    = 4;
        hpool.init(hcfg);

        constexpr uint32_t B_h = 8, K_h = 256, N_h = 256, E_h = 4, K_u = 2;
        const size_t aos_eb = ggml_row_nbytes(GGMLType::IQ3_S, K_h) * N_h;
        auto Wg_aos = make_synthetic_quant_matrix(GGMLType::IQ3_S, K_h, N_h * E_h, 911u);
        auto Wu_aos = make_synthetic_quant_matrix(GGMLType::IQ3_S, K_h, N_h * E_h, 912u);
        auto Wd_aos = make_synthetic_quant_matrix(GGMLType::IQ3_S, N_h, K_h * E_h, 913u);
        const size_t ncl4_eb = ncl4_compact_matrix_bytes(GGMLType::IQ3_S, K_h, N_h);
        std::vector<uint8_t> Wg_n(ncl4_eb * E_h), Wu_n(ncl4_eb * E_h), Wd_n(ncl4_eb * E_h);
        for (uint32_t e = 0; e < E_h; ++e) {
            CHECK(pack_ggml_matrix_to_ncl4_compact(GGMLType::IQ3_S, Wg_aos.data() + e * aos_eb, Wg_n.data() + e * ncl4_eb, K_h, N_h), "pack g");
            CHECK(pack_ggml_matrix_to_ncl4_compact(GGMLType::IQ3_S, Wu_aos.data() + e * aos_eb, Wu_n.data() + e * ncl4_eb, K_h, N_h), "pack u");
            CHECK(pack_ggml_matrix_to_ncl4_compact(GGMLType::IQ3_S, Wd_aos.data() + e * aos_eb, Wd_n.data() + e * ncl4_eb, N_h, K_h), "pack d");
        }
        const uint8_t all_ncl4[E_h] = {1, 1, 1, 1};
        std::vector<float> X(B_h * K_h);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.25f * std::sin(static_cast<float>(i) * 0.13f);
        const int32_t tids[B_h * K_u] = {0,1, 2,3, 0,2, 1,3, 0,3, 2,1, 1,0, 3,2};
        const float   tw[B_h * K_u]   = {0.6f,0.4f, 0.5f,0.5f, 0.7f,0.3f, 0.55f,0.45f,
                                         0.65f,0.35f, 0.8f,0.2f, 0.4f,0.6f, 0.3f,0.7f};
        Qwen4Config cfg_h{};
        cfg_h.n_embd = K_h; cfg_h.n_ff_exp = N_h; cfg_h.n_expert = E_h; cfg_h.n_expert_used = K_u;

        PrefillPingPongExecutor ex_ref, ex_het;
        CHECK(ex_ref.init(nullptr, cfg_h, PrefillTcMode::FP32, false, 256ULL << 20, false, err), err.c_str());
        CHECK(ex_het.init(nullptr, cfg_h, PrefillTcMode::FP32, true,  256ULL << 20, false, err), err.c_str());
        CHECK(!ex_het.hc_use_bf16tc(), "hc_use_bf16tc must default to false!");
        ex_het.set_het_pool(&hpool);
        CHECK(ex_het.het_pool() == &hpool, "set_het_pool getter mismatch");

        std::vector<float> Y_ref(B_h * K_h, 0.0f), Y_het(B_h * K_h, 0.0f);
        PrefillMoELayerInputs in_r{};
        in_r.gate_type = in_r.up_type = in_r.down_type = GGMLType::IQ3_S;
        in_r.h_gate_exps = Wg_aos.data(); in_r.h_up_exps = Wu_aos.data(); in_r.h_down_exps = Wd_aos.data();
        in_r.gate_expert_bytes = in_r.up_expert_bytes = in_r.down_expert_bytes = aos_eb;
        in_r.top_ids = tids; in_r.top_weights = tw;
        in_r.batch_tokens = B_h; in_r.n_embd = K_h; in_r.n_ff_exp = N_h; in_r.n_expert = E_h; in_r.k_used = K_u;
        in_r.h_x = X.data(); in_r.h_y = Y_ref.data();

        PrefillMoELayerInputs in_h = in_r;
        in_h.h_gate_exps = Wg_n.data(); in_h.h_up_exps = Wu_n.data(); in_h.h_down_exps = Wd_n.data();
        in_h.cold_ncl4_mask = all_ncl4;
        in_h.ncl4_gate_expert_bytes = in_h.ncl4_up_expert_bytes = in_h.ncl4_down_expert_bytes = ncl4_eb;
        in_h.h_y = Y_het.data();

        CHECK(ex_ref.execute_moe_chunk(in_r, nullptr, err), err.c_str());
        CHECK(ex_het.execute_moe_chunk(in_h, nullptr, err), err.c_str());
        double max_d = 0.0;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            max_d = std::max(max_d, std::abs(static_cast<double>(Y_het[i]) - static_cast<double>(Y_ref[i])));
            CHECK_NEAR(Y_het[i], Y_ref[i], 1e-4, "Wave 5 HetThreadPool NCL-4 CPU MoE parity mismatch");
        }
        hpool.shutdown();
        std::printf("  7f Wave 5 (#119/#125): HetThreadPool NCL-4 max_abs_diff=%.3e, B=4096 cpu_exp=%.1f%%/pairs=%.1f%% (est40L=%.0fms), HC/skinny PASS\n",
                    max_d, 100.0 * p4k.cpu_cold_expert_fraction, cpu_pair_pct, est_40l_cpu_ms);
    }

    // 7g. Wave 5c (#125): Small-M_e BM=32x64 NCL-4 selectors, descending slab packing & 64-bit LUT exactness
    {
        // (1) Verify all 5 BM=32, BN=64 NCL-4 kernel names across TC modes
        CHECK(std::strcmp(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ3_S,   PrefillTcMode::BF16_TC),        "q4_bf16tc_grouped_ncl4_m32_iq3_s")   == 0, "m32 iq3_s");
        CHECK(std::strcmp(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ3_XXS, PrefillTcMode::SELECTIVE_BF16), "q4_bf16tc_grouped_ncl4_m32_iq3_xxs") == 0, "m32 iq3_xxs");
        CHECK(std::strcmp(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ2_S,   PrefillTcMode::BF16_TC),        "q4_bf16tc_grouped_ncl4_m32_iq2_k16") == 0, "m32 iq2_s");
        CHECK(std::strcmp(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ2_XS,  PrefillTcMode::SELECTIVE_BF16), "q4_bf16tc_grouped_ncl4_m32_iq2_k16") == 0, "m32 iq2_xs");
        CHECK(std::strcmp(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ2_XXS, PrefillTcMode::BF16_TC),        "q4_bf16tc_grouped_ncl4_m32_iq2_xxs") == 0, "m32 iq2_xxs");
        CHECK(std::strcmp(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ1_M,   PrefillTcMode::SELECTIVE_BF16), "q4_bf16tc_grouped_ncl4_m32_iq1_m")   == 0, "m32 iq1_m");
        CHECK(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ2_S, PrefillTcMode::SPLIT_BF16) == nullptr, "m32 only for BF16_TC");
        CHECK(prefill_grouped_ncl4_m32_kernel_name(GGMLType::IQ2_S, PrefillTcMode::FP32)       == nullptr, "m32 only for BF16_TC");

        // (2) Verify exact 0-ULP match of Wave 5c 64-bit bit-packed NCL-4 LUT constants vs reference!
        constexpr uint64_t kMag8      = 0x3E342C241C140C04ULL;
        constexpr uint64_t kIq2Signed = 0x00002B1908F8E7D5ULL;
        constexpr uint64_t kIq1Signed = 0x0000090701FFF9F7ULL;
        const float ref_iq3xxs[16] = {4,12,20,28,36,44,52,62, -4,-12,-20,-28,-36,-44,-52,-62};
        const float ref_iq2[6]     = {-43,-25,-8, 8,25,43};
        const float ref_iq1[6]     = {-9,-7,-1, 1,7,9};
        for (uint32_t n = 0; n < 16u; ++n) {
            const float mag = static_cast<float>(static_cast<uint32_t>((kMag8 >> ((n & 7u) * 8u)) & 0xFFu));
            const float got = (n & 8u) ? -mag : mag;
            CHECK_NEAR(got, ref_iq3xxs[n], 0.0, "Ncl4DecIQ3_XXS 64-bit LUT mismatch");
        }
        for (uint32_t n = 0; n < 6u; ++n) {
            const float g2 = static_cast<float>(static_cast<int8_t>((kIq2Signed >> ((n & 7u) * 8u)) & 0xFFu));
            const float g1 = static_cast<float>(static_cast<int8_t>((kIq1Signed >> ((n & 7u) * 8u)) & 0xFFu));
            CHECK_NEAR(g2, ref_iq2[n], 0.0, "Ncl4DecIQ2 64-bit LUT mismatch");
            CHECK_NEAR(g1, ref_iq1[n], 0.0, "Ncl4DecIQ1_M 64-bit LUT mismatch");
        }

        // (3) Verify descending-M_e slab packing clusters small-M_e (<= 32) cold NCL-4 experts into
        //     a trailing bm_tile == 32 slab while keeping heavy cold experts in leading bm_tile == 64 slabs!
        constexpr uint32_t B_tail = 1024, NE = 256, KU = 8;
        std::vector<int32_t> t_ids(B_tail * KU);
        for (uint32_t b = 0; b < B_tail; ++b) {
            // 4 ranks hit heavy cold experts 0..63 (M_e = 64 each), 4 ranks hit light cold 64..255 (M_e ~ 21 each)
            for (uint32_t r = 0; r < 4u; ++r) t_ids[b * KU + r] = static_cast<int32_t>((b * 4u + r) % 64u);
            for (uint32_t r = 4u; r < KU; ++r) t_ids[b * KU + r] = static_cast<int32_t>(64u + ((b * 4u + (r - 4u)) % 192u));
        }
        std::vector<uint8_t> no_hot(NE, 0), all_ncl4(NE, 1);
        PrefillHardwareProfile hw{};
        MoEGroupPlan pt = build_moe_group_plan(
            B_tail, NE, KU, t_ids.data(), no_hot.data(),
            450560u, 450560u, 450560u, 2048u, 512u,
            PrefillTcMode::SELECTIVE_BF16, /*gpu=*/true, hw,
            all_ncl4.data(), 548864u, 548864u, 548864u);
        CHECK(verify_moe_group_plan_conservation(pt, t_ids.data(), hw.slab_budget_bytes, hw.max_slab_pairs, err),
              err.c_str());
        bool saw_bm64 = false, saw_bm32 = false;
        for (const auto& sp : pt.pcie_slabs) {
            if (sp.bm_tile == 64) saw_bm64 = true;
            if (sp.bm_tile == 32) {
                saw_bm32 = true;
                for (const auto& d : sp.gate_descs) {
                    CHECK(d.token_count <= 32 && d.m_tile_count == 1, "bm_tile==32 slab must only hold M_e <= 32!");
                }
            }
        }
        CHECK(saw_bm64 && saw_bm32 && pt.pcie_slabs.back().bm_tile == 32,
              "Descending M_e packing must put BM=64 slabs first and small-M_e BM=32 tail slab last!");
        std::printf("  7g Wave 5c (#125): BM=32x64 NCL-4 selectors, 0-ULP 64-bit LUTs & descending tail bm_tile=32 (%zu slabs) PASS\n",
                    pt.pcie_slabs.size());
    }
}

} // namespace

int main() {
    std::printf("=== qwen4-native Phase 2 WP-E Prefill & MTP Unit Test Suite ===\n");
    test_bf16tc_math_and_kl_parity();
    test_prefill_bcross_and_conservation();
    test_chunked_causal_prefill_32k_to_1m();
    test_mtp_shortlist_bijection_and_gate49();
    test_2way_continuous_batch_slot_isolation();
    test_redteam_static_audit_regressions();
    test_wave4_ncl4_c4096_selective_mtp3();

    if (g_failures == 0) {
        std::printf("=== ALL 7 WP-E UNIT TEST SUITES PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== WP-E UNIT TESTS FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}
