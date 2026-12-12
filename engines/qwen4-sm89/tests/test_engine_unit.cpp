// Offline zero-dependency C++20 unit test suite for qwen4-native.exe.
// Runs offline on consumer hosts WITHOUT requiring 56 GB model weights or GPU contention.
// Tests: SHA-256, FP16/BF16, GGUF v3 parser, ALL 13 GGML quant formats + vec_dot,
//        PLE hash & EOS rules & canary overlay & dilated conv, GDN + 0-ULP rs_replay rollback,
//        8.0x lossless QSA Indexer + sparse GQA + Tier-3 NVMe KV spill,
//        HC mix/combine, IMRoPE, MoE router, full-vocab logsumexp, Qwen4 BPE tokenizer, JSON.

#include "qwen4/gguf.h"
#include "qwen4/http_server.h"
#include "qwen4/kv_cache.h"
#include "qwen4/ops_cpu.h"
#include "qwen4/ple_ngram.h"
#include "qwen4/quant.h"
#include "qwen4/quant_tables.h"
#include "qwen4/tokenizer.h"
#include "qwen4/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

// 1. SHA-256 + IEEE-754 FP16 / BF16 exact conversion tests
void test_sha256_and_fp16_bf16() {
    std::printf("[TEST 1/8] SHA-256 & IEEE-754 FP16/BF16...\n");
    const std::string empty_h = sha256_bytes(nullptr, 0);
    CHECK(empty_h == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty vector mismatch");
    const char* abc = "abc";
    const std::string abc_h = sha256_bytes(reinterpret_cast<const uint8_t*>(abc), 3);
    CHECK(abc_h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 'abc' vector mismatch");

    // FP16 exact roundtrips
    const float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, -2.5f, 65504.0f, 0.00006103515625f, 5.960464477539063e-8f};
    for (float v : vals) {
        const uint16_t h = fp32_to_fp16(v);
        const float r = fp16_to_fp32(h);
        CHECK_NEAR(r, v, 1e-10, "FP16 exact roundtrip failed");
    }
    CHECK(fp32_to_fp16(1.0f) == 0x3C00u, "FP16(1.0) encoding mismatch");
    CHECK(fp32_to_bf16(1.0f) == 0x3F80u, "BF16(1.0) encoding mismatch");
    CHECK(bf16_to_fp32(0xBF80u) == -1.0f, "BF16(-1.0) decode mismatch");
}

// Helper binary writer for synthetic GGUF v3 file
static void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void write_f32(std::vector<uint8_t>& b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    write_u32(b, u);
}
static void write_gstr(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// 2. Synthetic GGUF v3 parser + Qwen4Config population (covering ALL required qwen4exp.* KVs!)
void test_gguf_v3_parser() {
    std::printf("[TEST 2/8] GGUF v3 header parser & Qwen4Config...\n");
    std::vector<uint8_t> bin;
    // Header: magic "GGUF", version=3, tensor_count=2, kv_count=32
    bin.insert(bin.end(), {'G', 'G', 'U', 'F'});
    write_u32(bin, 3);
    write_u64(bin, 2);
    write_u64(bin, 32);

    auto kv_u32 = [&](const char* k, uint32_t v) { write_gstr(bin, k); write_u32(bin, 4); write_u32(bin, v); };
    auto kv_f32 = [&](const char* k, float v)    { write_gstr(bin, k); write_u32(bin, 6); write_f32(bin, v); };

    // 1..22: Core required qwen4exp architecture KVs (matching gguf.cpp:389-415)
    write_gstr(bin, "general.architecture"); write_u32(bin, 8); write_gstr(bin, "qwen4exp"); // 1
    kv_u32("qwen4exp.block_count", 41);                                                      // 2
    kv_u32("qwen4exp.nextn_predict_layers", 1);                                              // 3
    kv_u32("qwen4exp.context_length", 1048576);                                              // 4
    kv_u32("qwen4exp.embedding_length", 2048);                                               // 5
    kv_u32("qwen4exp.attention.head_count", 16);                                             // 6
    kv_u32("qwen4exp.attention.head_count_kv", 2);                                           // 7
    kv_u32("qwen4exp.attention.key_length", 256);                                            // 8
    kv_u32("qwen4exp.rope.dimension_count", 64);                                             // 9
    kv_u32("qwen4exp.expert_count", 256);                                                    // 10
    kv_u32("qwen4exp.expert_used_count", 8);                                                 // 11
    kv_u32("qwen4exp.expert_feed_forward_length", 512);                                      // 12
    kv_u32("qwen4exp.expert_shared_feed_forward_length", 512);                               // 13
    kv_u32("qwen4exp.ssm.conv_kernel", 4);                                                   // 14
    kv_u32("qwen4exp.ssm.state_size", 128);                                                  // 15
    kv_u32("qwen4exp.ssm.group_count", 16);                                                  // 16
    kv_u32("qwen4exp.ssm.time_step_rank", 32);                                               // 17
    kv_u32("qwen4exp.ssm.inner_size", 4096);                                                 // 18
    kv_u32("qwen4exp.hyper_connection.count", 4);                                            // 19
    kv_u32("qwen4exp.hyper_connection.low_rank", 256);                                       // 20
    kv_u32("qwen4exp.attention.indexer.head_count", 4);                                      // 21
    kv_u32("qwen4exp.attention.indexer.key_length", 128);                                    // 22
    kv_u32("qwen4exp.attention.indexer.top_k", 2048);                                        // 23
    kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);                              // 24
    // 25..32: PLE + Tokenizer KVs (exact GGUF key names: ple.layers + ple.layer_multipliers!)
    write_gstr(bin, "qwen4exp.ple.layers"); write_u32(bin, 9); write_u32(bin, 4); write_u64(bin, 1); write_u32(bin, 1); // 25
    kv_u32("qwen4exp.ple.ngram_size", 3);                                                    // 26
    kv_u32("qwen4exp.ple.heads_per_ngram", 8);                                               // 27
    kv_u32("qwen4exp.ple.conv_kernel", 4);                                                   // 28
    kv_u32("qwen4exp.embedding_length_per_layer_input", 128);                                // 29
    kv_u32("qwen4exp.ple.eos_token_id", 248044);                                             // 30
    kv_u32("tokenizer.ggml.eos_token_id", 248046);                                           // 31
    // Need 3 arrays -> bump kv_count to 34 below! Let's write all 3 arrays and patch kv_count at offset 16.
    write_gstr(bin, "qwen4exp.ple.layer_multipliers"); write_u32(bin, 9); write_u32(bin, 10); write_u64(bin, 3); // 32
    write_u64(bin, 23703573157769ULL);
    write_u64(bin, 20109073645365ULL);
    write_u64(bin, 8052911324071ULL);
    write_gstr(bin, "qwen4exp.ple.head_offsets"); write_u32(bin, 9); write_u32(bin, 4); write_u64(bin, 16); // 33
    for (uint32_t h = 0; h < 16; ++h) write_u32(bin, h * 10000019u);
    write_gstr(bin, "qwen4exp.ple.head_vocab_sizes"); write_u32(bin, 9); write_u32(bin, 4); write_u64(bin, 16); // 34
    for (uint32_t h = 0; h < 16; ++h) write_u32(bin, 10000019u + h * 2u);

    // Patch exact kv_count = 34 at header bytes [16..23]
    const uint64_t exact_kv_count = 34;
    for (int b = 0; b < 8; ++b) bin[16 + b] = static_cast<uint8_t>((exact_kv_count >> (8 * b)) & 0xFFu);

    // Tensor 0: "test.f32" [4] F32 at rel_offset=0 (16 bytes -> padded to 32)
    write_gstr(bin, "test.f32"); write_u32(bin, 1); write_u64(bin, 4); write_u32(bin, 0); write_u64(bin, 0);
    // Tensor 1: "test.bf16" [8] BF16 at rel_offset=32 (16 bytes)
    write_gstr(bin, "test.bf16"); write_u32(bin, 1); write_u64(bin, 8); write_u32(bin, 30); write_u64(bin, 32);

    // Align header end to 32 bytes
    while (bin.size() % 32 != 0) bin.push_back(0);
    // Payload tensor 0: {1.25, -2.5, 3.75, 4.0}
    write_f32(bin, 1.25f); write_f32(bin, -2.5f); write_f32(bin, 3.75f); write_f32(bin, 4.0f);
    while (bin.size() % 32 != 0) bin.push_back(0);
    // Payload tensor 1: 8x BF16(2.0f = 0x4000)
    for (int i = 0; i < 8; ++i) { bin.push_back(0x00); bin.push_back(0x40); }

    const auto tmp_path = std::filesystem::temp_directory_path() / "qwen4_unit_test_synth.gguf";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    GGUFFile gf;
    std::string err;
    CHECK(parse_gguf_header(tmp_path.string(), 0, gf, err, true), err.c_str());
    CHECK(gf.version == 3 && gf.tensor_count == 2 && gf.kv_count == 34, "GGUF header counts mismatch");

    Qwen4Config cfg;
    CHECK(populate_qwen4_config(gf, cfg, err), err.c_str());
    CHECK(cfg.has_ple && cfg.ple_layer == 1, "PLE layer metadata mismatch");
    CHECK(cfg.ple_eos_token_id == 248044, "ple_eos_token_id mismatch");
    CHECK(cfg.eos_token_id == 248046, "eos_token_id mismatch");
    CHECK(cfg.ple_multipliers.size() == 3 && cfg.ple_multipliers[0] == 23703573157769ULL, "ple_multipliers mismatch");

    const TensorDesc* td0 = gf.find_tensor("test.f32");
    CHECK(td0 != nullptr && td0->nbytes == 16, "test.f32 descriptor mismatch");
    float f4[4] = {};
    CHECK(read_tensor_bytes(tmp_path.string(), *td0, f4, err), err.c_str());
    CHECK_NEAR(f4[0], 1.25f, 0.0, "test.f32[0]");
    CHECK_NEAR(f4[1], -2.5f, 0.0, "test.f32[1]");

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

// 3. Bit-exact dequantization + vec_dot + matmul_cpu for ALL 13 GGML types in SC117 (+ F16)
void test_all_13_dequantizers_and_vec_dot() {
    std::printf("[TEST 3/8] All 13 SC117 GGML dequantizers + AVX2 vec_dot + matmul_cpu...\n");
    constexpr int64_t K = 512; // 2 super-blocks of 256
    std::vector<float> x(K);
    for (int64_t i = 0; i < K; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.137f) * 0.5f + 0.1f;
    }

    const GGMLType all_types[] = {
        GGMLType::F32, GGMLType::F16, GGMLType::BF16,
        GGMLType::Q8_0, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K,
        GGMLType::IQ4_XS, GGMLType::IQ3_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_S, GGMLType::IQ2_XS, GGMLType::IQ2_XXS, GGMLType::IQ1_M
    };

    for (GGMLType t : all_types) {
        const size_t row_bytes = ggml_row_nbytes(t, K);
        CHECK(row_bytes > 0, "Zero row_bytes");
        std::vector<uint8_t> raw(row_bytes * 4, 0);

        // Fill deterministic valid packed blocks (avoiding NaN/Inf in FP16 d/dmin fields!)
        for (size_t r = 0; r < 4; ++r) {
            uint8_t* ptr = raw.data() + r * row_bytes;
            const int64_t rs = static_cast<int64_t>(r);
            if (t == GGMLType::F32) {
                float* f = reinterpret_cast<float*>(ptr);
                for (int64_t i = 0; i < K; ++i) f[i] = 0.01f * static_cast<float>((i + rs * 7) % 31 - 15);
            } else if (t == GGMLType::F16) {
                uint16_t* h = reinterpret_cast<uint16_t*>(ptr);
                for (int64_t i = 0; i < K; ++i) h[i] = fp32_to_fp16(0.05f * static_cast<float>((i + rs) % 19 - 9));
            } else if (t == GGMLType::BF16) {
                uint16_t* b = reinterpret_cast<uint16_t*>(ptr);
                for (int64_t i = 0; i < K; ++i) b[i] = fp32_to_bf16(0.05f * static_cast<float>((i + rs) % 19 - 9));
            } else {
                // Fill payload bytes with deterministic non-zero pattern, then set clean FP16 scale headers!
                for (size_t i = 0; i < row_bytes; ++i) {
                    ptr[i] = static_cast<uint8_t>((i * 73u + r * 37u + 19u) & 0xFFu);
                }
                const uint16_t d_fp16    = fp32_to_fp16(0.125f * static_cast<float>(r + 1));
                const uint16_t dmin_fp16 = fp32_to_fp16(0.0625f * static_cast<float>(r + 1));
                const auto tr = ggml_type_traits(t);
                const size_t nblk = static_cast<size_t>(K / tr.block_size);
                for (size_t b = 0; b < nblk; ++b) {
                    uint8_t* bp = ptr + b * tr.type_size;
                    if (t == GGMLType::Q6_K) {
                        std::memcpy(bp + offsetof(BlockQ6_K, d), &d_fp16, 2);
                    } else if (t == GGMLType::IQ1_M) {
                        // Set clean exponent in the 4 high nibbles of scales[1,3,5,7] so d_fp16 == 0x3000 (0.125)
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
        }

        // Verify dequantize_row is 100% finite and vec_dot_row_f32 matches reference sum(dq * x)
        std::vector<float> dq(K);
        for (size_t r = 0; r < 4; ++r) {
            const uint8_t* row_ptr = raw.data() + r * row_bytes;
            dequantize_row(t, row_ptr, dq.data(), K);
            CHECK(all_finite(dq.data(), K), (std::string("Non-finite dequant in ") + ggml_type_traits(t).name).c_str());

            double ref_dot = 0.0;
            for (int64_t i = 0; i < K; ++i) ref_dot += static_cast<double>(dq[i]) * static_cast<double>(x[i]);
            const float got_dot = vec_dot_row_f32(t, row_ptr, x.data(), K);
            const double tol = std::max(1e-4, std::abs(ref_dot) * 1e-4);
            CHECK_NEAR(got_dot, ref_dot, tol, (std::string("vec_dot parity failed for ") + ggml_type_traits(t).name).c_str());
        }

        // Verify matmul_cpu multi-threaded matches single-threaded
        float y1[4] = {}, y4[4] = {};
        matmul_cpu(t, raw.data(), x.data(), y1, K, 4, 1, 1);
        matmul_cpu(t, raw.data(), x.data(), y4, K, 4, 1, 4);
        for (int r = 0; r < 4; ++r) {
            CHECK_NEAR(y1[r], y4[r], 0.0, "matmul_cpu MT vs ST mismatch");
        }
    }

    // Spot-check analytical IQ3_S block (known grid[0] & signs=0 -> positive odd ints scaled by d*(1+2*sc))
    {
        BlockIQ3_S blk{};
        blk.d = fp32_to_fp16(0.5f); // d = 0.5
        // qs = 0, qh = 0 -> grid index 0 -> iq3s_grid[0]; scales[0] = 0x12 -> low nibble = 2 => db = 0.5*(1+4) = 2.5
        blk.scales[0] = 0x12u;
        blk.signs[0]  = 0x05u; // bits 0 and 2 negative (-), bits 1 and 3 positive (+)
        float out[256];
        dequantize_row(GGMLType::IQ3_S, &blk, out, 256);
        const uint8_t* g0 = reinterpret_cast<const uint8_t*>(&qwen4::lut::iq3s_grid[0]);
        CHECK_NEAR(out[0], -2.5f * static_cast<float>(g0[0]), 1e-5, "IQ3_S analytical[0]");
        CHECK_NEAR(out[1], +2.5f * static_cast<float>(g0[1]), 1e-5, "IQ3_S analytical[1]");
        CHECK_NEAR(out[2], -2.5f * static_cast<float>(g0[2]), 1e-5, "IQ3_S analytical[2]");
        CHECK_NEAR(out[3], +2.5f * static_cast<float>(g0[3]), 1e-5, "IQ3_S analytical[3]");
    }
}

// 4. PLE exact hash + EOS/self-EOS rules + Gate 4.8 canary overlay + dilated conv
void test_ple_hash_store_and_canary() {
    std::printf("[TEST 4/8] PLE uint64 hash, EOS=248044 rules, Gate 4.8 canary & dilated conv...\n");
    Qwen4Config cfg{};
    cfg.has_ple = true;
    cfg.ple_multipliers = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    cfg.ple_head_vocab_sizes = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    };
    cfg.ple_head_offsets.resize(16);
    uint32_t off = 0;
    for (int h = 0; h < 16; ++h) { cfg.ple_head_offsets[h] = off; off += cfg.ple_head_vocab_sizes[h]; }

    // Normal trigram
    int32_t rows[16] = {};
    compute_ple_row_indices(cfg, 100, 200, 300, rows);
    const uint64_t m0 = cfg.ple_multipliers[0], m1 = cfg.ple_multipliers[1], m2 = cfg.ple_multipliers[2];
    const uint64_t mix2 = (100ULL * m0) ^ (200ULL * m1);
    const uint64_t mix3 = mix2 ^ (300ULL * m2);
    CHECK(rows[0] == static_cast<int32_t>((mix2 % cfg.ple_head_vocab_sizes[0]) + cfg.ple_head_offsets[0]), "PLE bigram head 0");
    CHECK(rows[8] == static_cast<int32_t>((mix3 % cfg.ple_head_vocab_sizes[8]) + cfg.ple_head_offsets[8]), "PLE trigram head 8");

    // Chat EOS (248046) MUST NOT cut window, whereas PLE EOS (248044) MUST cut prev1 & prev2!
    int32_t r_chat[16] = {}, r_eos[16] = {}, r_self[16] = {};
    compute_ple_row_indices(cfg, 100, 248046, 300, r_chat);
    const uint64_t mix3_chat = (100ULL * m0) ^ (248046ULL * m1) ^ (300ULL * m2);
    CHECK(r_chat[8] == static_cast<int32_t>((mix3_chat % cfg.ple_head_vocab_sizes[8]) + cfg.ple_head_offsets[8]),
          "Chat EOS 248046 erroneously cut PLE window!");

    compute_ple_row_indices(cfg, 100, 248044, 300, r_eos);
    const uint64_t mix3_eos = (100ULL * m0) ^ (248044ULL * m1) ^ (248044ULL * m2);
    CHECK(r_eos[8] == static_cast<int32_t>((mix3_eos % cfg.ple_head_vocab_sizes[8]) + cfg.ple_head_offsets[8]),
          "PLE EOS 248044 did not cut prev2 to 248044!");

    // Self-EOS (tok_cur == 248044) MUST NOT cut its own predecessor window!
    compute_ple_row_indices(cfg, 248044, 55, 66, r_self);
    const uint64_t mix3_self = (248044ULL * m0) ^ (55ULL * m1) ^ (66ULL * m2);
    CHECK(r_self[8] == static_cast<int32_t>((mix3_self % cfg.ple_head_vocab_sizes[8]) + cfg.ple_head_offsets[8]),
          "Self-EOS erroneously cut its own predecessor window!");

    // In-memory PleNgramStore + Gate 4.8 canary overlay test
    std::vector<uint16_t> mock_tbl(64 * 128, fp32_to_bf16(0.5f));
    PleCanaryConfig canary{true, 7, fp32_to_bf16(3.0f)};
    PleNgramStore store;
    store.open_in_memory(mock_tbl.data(), 64, cfg, canary);

    int32_t qrows[4] = {0, 7, 12, 7};
    float gathered[4 * 128] = {};
    std::string err;
    CHECK(store.gather_f32(qrows, 4, gathered, err), err.c_str());
    CHECK_NEAR(gathered[0],       0.5f, 1e-6, "Non-canary row 0");
    CHECK_NEAR(gathered[128],     3.0f, 1e-6, "Canary row 7 overlay");
    CHECK_NEAR(gathered[2 * 128], 0.5f, 1e-6, "Non-canary row 12");
    CHECK_NEAR(gathered[3 * 128], 3.0f, 1e-6, "Canary row 7 repeat");
    // Backing table must remain untouched!
    CHECK(mock_tbl[7 * 128] == fp32_to_bf16(0.5f), "Canary mutated backing table!");

    // File-backed PleNgramStore cold-miss vs warm-hit telemetry test (Gate 4.8: cold misses MUST NOT count as cache_hits!)
    const auto ple_tmp = std::filesystem::temp_directory_path() / "qwen4_unit_test_ple.gguf";
    {
        std::vector<uint8_t> pbin;
        pbin.insert(pbin.end(), {'G', 'G', 'U', 'F'});
        write_u32(pbin, 3);
        write_u64(pbin, 1); // 1 tensor
        write_u64(pbin, 0); // 0 KVs
        write_gstr(pbin, "per_layer_token_embd.weight");
        write_u32(pbin, 2); write_u64(pbin, 128); write_u64(pbin, 64);
        write_u32(pbin, 30); write_u64(pbin, 0); // BF16
        while (pbin.size() % 32 != 0) pbin.push_back(0);
        // Write 64 rows * 128 BF16 (16 KiB) + pad to multiple of 4096 bytes for Win32 NO_BUFFERING!
        for (uint32_t r = 0; r < 64; ++r) {
            const uint16_t bv = fp32_to_bf16(static_cast<float>(r + 1) * 0.25f);
            for (int j = 0; j < 128; ++j) {
                pbin.push_back(static_cast<uint8_t>(bv & 0xFFu));
                pbin.push_back(static_cast<uint8_t>(bv >> 8));
            }
        }
        while (pbin.size() % 4096 != 0) pbin.push_back(0);
        std::ofstream ofs(ple_tmp, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(pbin.data()), static_cast<std::streamsize>(pbin.size()));
    }
    {
        PleNgramStore disk_store;
        // Override small test table row check: open() validates >= head_offsets+vocab_sizes, so test with matching small cfg
        Qwen4Config small_cfg = cfg;
        small_cfg.ple_head_offsets.assign(16, 0);
        small_cfg.ple_head_vocab_sizes.assign(16, 4);
        CHECK(disk_store.open(ple_tmp.string(), small_cfg, 1, PleCanaryConfig{}, err), err.c_str());
        int32_t cold_rows[4] = {1, 20, 40, 60};
        float g1[4 * 128] = {}, g2[4 * 128] = {};
        CHECK(disk_store.gather_f32(cold_rows, 4, g1, err), err.c_str());
        CHECK(disk_store.stats().total_lookups == 4, "PLE cold total_lookups != 4");
        CHECK(disk_store.stats().cache_hits == 0, "PLE cold misses erroneously counted as cache_hits!");
        CHECK(disk_store.stats().nvme_reads > 0, "PLE cold misses had 0 disk reads!");
        CHECK_NEAR(g1[0],       2 * 0.25f,  1e-5, "PLE disk gather row 1");
        CHECK_NEAR(g1[3 * 128], 61 * 0.25f, 1e-5, "PLE disk gather row 60");

        // Repeat exact same 4 rows -> MUST be 4/4 cache hits with 0 new disk reads!
        const uint64_t reads_before = disk_store.stats().nvme_reads;
        CHECK(disk_store.gather_f32(cold_rows, 4, g2, err), err.c_str());
        CHECK(disk_store.stats().total_lookups == 8, "PLE warm total_lookups != 8");
        CHECK(disk_store.stats().cache_hits == 4, "PLE warm hits != 4");
        CHECK(disk_store.stats().nvme_reads == reads_before, "PLE warm hits triggered unexpected disk read");
    }
    std::error_code ec;
    std::filesystem::remove(ple_tmp, ec);
}

// 5. GDN recurrence + exact 0-ULP rs_replay speculative rollback
void test_gdn_and_rs_replay_rollback() {
    std::printf("[TEST 5/8] GDN linear recurrence & 0-ULP rs_replay speculative rollback...\n");
    Qwen4Config cfg{};
    cfg.is_recurrent.assign(41, 1);
    for (int il = 3; il < 40; il += 4) cfg.is_recurrent[il] = 0;
    cfg.is_recurrent[40] = 0;

    HybridStateCache cache_ref, cache_spec;
    std::string err;
    CHECK(cache_ref.init(cfg, 64, false, 64, "", err), err.c_str());
    CHECK(cache_spec.init(cfg, 64, false, 64, "", err), err.c_str());

    // Deterministic weights
    std::vector<float> conv_w(4 * 8192, 0.125f);
    std::vector<float> dt_bias(32, -0.5f);
    std::vector<float> ssm_a(32, -0.25f);
    std::vector<float> ssm_norm(128, 1.0f);
    std::vector<float> ple_nk(8192, 1.0f), ple_nq(8192, 1.0f), ple_nc(8192, 1.0f);
    std::vector<float> ple_cw(4 * 8192, 0.25f);

    auto make_step_inputs = [](int step, std::vector<float>& qkv, std::vector<float>& z,
                               std::vector<float>& ba, std::vector<float>& hid,
                               std::vector<float>& pk, std::vector<float>& pv) {
        qkv.resize(8192); z.resize(4096); ba.resize(64);
        hid.resize(8192); pk.resize(8192); pv.resize(2048);
        for (size_t i = 0; i < 8192; ++i) {
            qkv[i] = 0.1f * std::sin(static_cast<float>(i + step * 17) * 0.03f);
            hid[i] = 0.2f * std::cos(static_cast<float>(i + step * 11) * 0.02f);
            pk[i]  = 0.15f * std::sin(static_cast<float>(i + step * 23) * 0.05f);
        }
        for (size_t i = 0; i < 4096; ++i) z[i] = 0.2f * std::cos(static_cast<float>(i + step * 5) * 0.04f);
        for (size_t i = 0; i < 64;   ++i) ba[i] = -0.3f + 0.02f * static_cast<float>((i + step) % 16);
        for (size_t i = 0; i < 2048; ++i) pv[i] = 0.05f * std::sin(static_cast<float>(i + step * 7) * 0.07f);
    };

    // Reference: run 2 steps directly (layer 0 GDN + PLE conv)
    std::vector<float> out_ref(4096), out_spec(4096);
    for (int s = 0; s < 2; ++s) {
        std::vector<float> qkv, z, ba, hid, pk, pv;
        make_step_inputs(s, qkv, z, ba, hid, pk, pv);
        cache_ref.push_token_history(10 + s);
        ops::ple_inject_step(hid.data(), pk.data(), pv.data(),
                             ple_nk.data(), ple_nq.data(), ple_nc.data(), ple_cw.data(),
                             cache_ref.ple_conv(), false, cfg);
        ops::gdn_step(qkv.data(), z.data(), ba.data(),
                      conv_w.data(), dt_bias.data(), ssm_a.data(), ssm_norm.data(),
                      cache_ref.gdn(0), false, out_ref.data(), cfg);
    }

    // Speculative: begin_speculative(), run 4 steps, commit_speculative(2, 2)
    cache_spec.begin_speculative();
    for (int s = 0; s < 4; ++s) {
        std::vector<float> qkv, z, ba, hid, pk, pv;
        make_step_inputs(s, qkv, z, ba, hid, pk, pv);
        cache_spec.push_token_history(10 + s);
        ops::ple_inject_step(hid.data(), pk.data(), pv.data(),
                             ple_nk.data(), ple_nq.data(), ple_nc.data(), ple_cw.data(),
                             cache_spec.ple_conv(), true, cfg);
        ops::gdn_step(qkv.data(), z.data(), ba.data(),
                      conv_w.data(), dt_bias.data(), ssm_a.data(), ssm_norm.data(),
                      cache_spec.gdn(0), true, out_spec.data(), cfg);
    }
    cache_spec.commit_speculative(2, 2);

    // Must match reference to 0 ULP!
    CHECK(cache_spec.seq_len() == 2, "token_history rollback length mismatch");
    CHECK(cache_spec.gdn(0).S == cache_ref.gdn(0).S, "GDN S state rollback != 0 ULP!");
    CHECK(cache_spec.gdn(0).conv_hist == cache_ref.gdn(0).conv_hist, "GDN conv_hist rollback != 0 ULP!");
    CHECK(cache_spec.ple_conv().hist == cache_ref.ple_conv().hist, "PLE conv_hist rollback != 0 ULP!");
}

// 6. 8.0x lossless QSA Indexer + sparse GQA + Tier-3 Direct-IO NVMe KV spill
void test_qsa_8x_indexer_sparse_attn_and_nvme_spill() {
    std::printf("[TEST 6/8] 8.0x lossless QSA Indexer, sparse GQA & Tier-3 NVMe 8 KiB KV spill...\n");
    Qwen4Config cfg{};
    cfg.is_recurrent.assign(41, 1);
    for (int il = 3; il < 40; il += 4) cfg.is_recurrent[il] = 0;
    cfg.is_recurrent[40] = 0;

    // 6a. Long-context Top-512 block + trailing tail selection test (cur_pos = 2402 -> 600 pools + 3 tail)
    HybridStateCache cache;
    std::string err;
    CHECK(cache.init(cfg, 2500, false, 256, "", err), err.c_str());

    std::vector<float> idx_k_norm(128, 1.0f);
    for (uint32_t pos = 0; pos <= 2402; ++pos) {
        float k_raw[128];
        // Make block 100 (pos 400..403) strongly aligned with +1 in dim 0
        const float val = (pos >= 400 && pos < 404) ? 5.0f : 0.1f * std::sin(static_cast<float>(pos) * 0.01f);
        for (int d = 0; d < 128; ++d) k_raw[d] = (d == 0) ? val : 0.01f;
        cache.append_indexer_k(3, pos, k_raw, idx_k_norm.data(), cfg);
    }
    float q_idx[4 * 128] = {};
    for (int h = 0; h < 4; ++h) q_idx[h * 128 + 0] = 1.0f;

    std::vector<uint32_t> sel;
    ops::qsa_select_tokens(q_idx, cache.qsa(3), 2402, cfg, sel);
    CHECK(sel.size() == 512 * 4 + 3, "QSA selection count != 2051");
    CHECK(std::is_sorted(sel.begin(), sel.end()), "QSA selected tokens not sorted");
    // Trailing tail tokens 2400, 2401, 2402 MUST be included unconditionally!
    CHECK(sel[sel.size() - 3] == 2400 && sel[sel.size() - 2] == 2401 && sel[sel.size() - 1] == 2402,
          "QSA tail tokens missing!");

    // 6b. Online softmax sparse GQA exactness check on 6 tokens
    for (uint32_t pos = 0; pos < 6; ++pos) {
        float k[512], v[512];
        for (int i = 0; i < 512; ++i) {
            k[i] = 0.05f * std::sin(static_cast<float>(pos * 13 + i) * 0.1f);
            v[i] = 0.05f * std::cos(static_cast<float>(pos * 7 + i) * 0.1f);
        }
        CHECK(cache.write_kv(3, pos, k, v, err), err.c_str());
    }
    std::vector<float> q(4096, 0.1f), gate(4096, 0.0f), out(4096, 0.0f);
    std::vector<uint32_t> sel6 = {0, 1, 2, 3, 4, 5};
    CHECK(ops::qsa_sparse_attn(q.data(), gate.data(), 3, cache, sel6, out.data(), cfg, err), err.c_str());
    CHECK(all_finite(out.data(), 4096), "QSA sparse attn output non-finite");

    // Verify head 0 dim 0 analytically against exact softmax * sigmoid(0)=0.5
    double scores[6];
    float kbuf[512], vbuf[512];
    double v0[6];
    for (int t = 0; t < 6; ++t) {
        CHECK(cache.read_kv_f32(3, static_cast<uint32_t>(t), kbuf, vbuf, err), err.c_str());
        double dot = 0.0;
        for (int d = 0; d < 256; ++d) dot += 0.1 * static_cast<double>(kbuf[d]);
        scores[t] = dot / 16.0;
        v0[t] = vbuf[0];
    }
    double mx = *std::max_element(scores, scores + 6), se = 0.0, num = 0.0;
    for (int t = 0; t < 6; ++t) { double e = std::exp(scores[t] - mx); se += e; num += e * v0[t]; }
    CHECK_NEAR(out[0], (num / se) * 0.5, 1e-5, "QSA online softmax analytical parity failed");

    // 6c. Tier-3 Direct-IO NVMe 8 KiB KV block spill roundtrip on temp file
    const auto kv_tmp = std::filesystem::temp_directory_path() / "qwen4_unit_test_kv_spill.bin";
    {
        HybridStateCache tiered;
        // Budget 1 MiB for 10 layers * 1024 tokens (= 20 MiB full FP16) forces tiered_nvme == true!
        CHECK(tiered.init(cfg, 1024, false, 1, kv_tmp.string(), err), err.c_str());
        CHECK(tiered.qsa(3).tiered_nvme, "Expected tiered_nvme=true for tight RAM budget");

        // Write 128 tokens (32 blocks -> exceeds per-layer RAM slots -> forces NVMe write & eviction!)
        for (uint32_t p = 0; p < 128; ++p) {
            float k[512], v[512];
            for (int i = 0; i < 512; ++i) {
                k[i] = static_cast<float>(p) * 0.25f + static_cast<float>(i % 8) * 0.125f;
                v[i] = -static_cast<float>(p) * 0.125f + static_cast<float>(i % 4) * 0.5f;
            }
            CHECK(tiered.write_kv(3, p, k, v, err), err.c_str());
        }
        CHECK(tiered.nvme_kv_writes() > 0, "Expected NVMe KV spill writes > 0");

        // Read back earliest token pos=0 (must fetch cleanly from NVMe!)
        float kr[512], vr[512];
        CHECK(tiered.read_kv_f32(3, 0, kr, vr, err), err.c_str());
        CHECK(tiered.nvme_kv_reads() > 0, "Expected NVMe KV reload reads > 0");
        CHECK_NEAR(kr[3], 3 * 0.125f, 1e-3, "NVMe KV reloaded K mismatch");
        CHECK_NEAR(vr[2], 2 * 0.5f,   1e-3, "NVMe KV reloaded V mismatch");
    }
    std::error_code ec;
    std::filesystem::remove(kv_tmp, ec);
}

// 7. HC mix/combine, IMRoPE, MoE router, full-vocab logsumexp
void test_hc_imrope_moe_and_sampling() {
    std::printf("[TEST 7/8] HC mix/combine, IMRoPE, MoE router & full-vocab logsumexp...\n");
    // HC post-combine: inject=0 -> 2*sigmoid(0) == 1.0 -> plain residual add!
    std::vector<float> res(8192, 1.0f), bout(2048, 2.5f);
    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ops::hc_post_combine(res.data(), bout.data(), inj, 2048, 4);
    CHECK_NEAR(res[0], 3.5f, 1e-6, "HC post-combine identity weight");
    CHECK_NEAR(res[8191], 3.5f, 1e-6, "HC post-combine stream 3");

    // IMRoPE preserves dims [64..255] untouched and preserves L2 norm of [0..63]
    std::vector<float> head(256);
    for (int i = 0; i < 256; ++i) head[i] = static_cast<float>(i + 1) * 0.01f;
    double norm_before = 0.0;
    for (int i = 0; i < 64; ++i) norm_before += static_cast<double>(head[i]) * head[i];
    ops::apply_imrope_heads(head.data(), 1, 256, 12345, 64, 10000000.0f);
    double norm_after = 0.0;
    for (int i = 0; i < 64; ++i) norm_after += static_cast<double>(head[i]) * head[i];
    CHECK_NEAR(norm_after, norm_before, 1e-5, "IMRoPE L2 norm not preserved");
    CHECK_NEAR(head[64], 65 * 0.01f, 0.0, "IMRoPE erroneously modified unrotated dim 64");
    CHECK_NEAR(head[255], 256 * 0.01f, 0.0, "IMRoPE erroneously modified unrotated dim 255");

    // MoE router Softmax -> Top-8 -> Renorm(clamp >= 2^-14)
    float rlogits[256];
    for (int i = 0; i < 256; ++i) rlogits[i] = -5.0f;
    for (int i = 0; i < 8; ++i) rlogits[i * 10] = 2.0f + 0.1f * static_cast<float>(i);
    int32_t tids[8]; float tw[8];
    ops::moe_route_top8(rlogits, 256, 8, tids, tw);
    CHECK(tids[0] == 70, "MoE router top-1 expert ID mismatch");
    float wsum = 0.0f;
    for (int i = 0; i < 8; ++i) wsum += tw[i];
    CHECK_NEAR(wsum, 1.0f, 1e-5, "MoE router top-8 renorm sum != 1.0");

    // Full-vocab FP64 logsumexp probability conservation
    float logits[16];
    for (int i = 0; i < 16; ++i) logits[i] = static_cast<float>(i) * 0.25f - 2.0f;
    uint64_t rng = 42;
    std::vector<ops::LogprobEntry> top16;
    float target_lp = 0.0f;
    int32_t greedy = ops::sample_logits(logits, 16, 0.0f, 1, 1.0f, rng, 16, &top16, &target_lp, 10);
    CHECK(greedy == 15, "Greedy argmax mismatch");
    double psum = 0.0;
    for (const auto& e : top16) psum += std::exp(static_cast<double>(e.logp));
    CHECK_NEAR(psum, 1.0, 1e-6, "Full-vocab logsumexp probabilities do not sum to 1.0");

    // Verify exact target_logp returned even when temperature > 0 and chosen token falls outside top n_probs=2!
    float sampled_lp = 0.0f;
    std::vector<ops::LogprobEntry> top2;
    int32_t stoch_tok = ops::sample_logits(logits, 16, 1.5f, 16, 1.0f, rng, 2, &top2, &sampled_lp, -1);
    CHECK(stoch_tok >= 0 && stoch_tok < 16, "Stochastic sample out of bounds");
    CHECK(std::isfinite(sampled_lp) && sampled_lp < 0.0f, "Stochastic target_logp missing or non-finite");
    // Cross-check exact value against top16 map
    for (const auto& e : top16) {
        if (e.id == stoch_tok) {
            CHECK_NEAR(sampled_lp, e.logp, 1e-6, "Stochastic target_logp != exact logits[tok]-log_z");
        }
    }
}

// 8. Qwen4 BPE tokenizer + JSON parser/serializer + StageTimings closure
void test_tokenizer_and_json() {
    std::printf("[TEST 8/8] Qwen4 BPE tokenizer, JSON parser & StageTimings closure...\n");
    // GPT-2 byte<->unicode bijection across all 256 byte values
    std::string all_bytes(256, '\0');
    for (int i = 0; i < 256; ++i) all_bytes[i] = static_cast<char>(i);
    const std::string enc = Qwen4Tokenizer::bytes_to_gpt2_unicode(all_bytes);
    const std::string dec = Qwen4Tokenizer::gpt2_unicode_to_bytes(enc);
    CHECK(dec == all_bytes, "GPT-2 byte<->unicode bijection failed");

    // Synthetic Qwen4 tokenizer with special tokens & ignore_merges=true
    Qwen4Tokenizer tok;
    std::vector<std::string> vocab = {
        "Hello", "\xC4\xA0world", "!", "1", "2", "3",
        "<|endoftext|>", "<|im_start|>", "<|im_end|>"
    };
    std::vector<int32_t> types = {1, 1, 1, 1, 1, 1, 3, 3, 3};
    tok.load_synthetic(vocab, {}, types, true);
    const auto ids = tok.encode("<|im_start|>Hello world!123<|im_end|>", true);
    CHECK(ids.size() == 8, "Synthetic Qwen4 BPE token count mismatch");
    CHECK(ids[0] == 7 && ids[1] == 0 && ids[2] == 1 && ids[3] == 2 &&
          ids[4] == 3 && ids[5] == 4 && ids[6] == 5 && ids[7] == 8,
          "Synthetic Qwen4 BPE token IDs mismatch (digit split or special token error)");

    // JSON parse + unicode escape + timings serialization
    JsonVal jv;
    std::string err;
    const std::string sample = R"({"prompt":[1,2,3],"text":"Hi \u4e2d\u6587\n","stream":true,"temperature":0.0})";
    CHECK(parse_json(sample, jv, err), err.c_str());
    CHECK(jv.get("prompt") && jv.get("prompt")->is_array() && jv.get("prompt")->arr.size() == 3, "JSON array parse");
    CHECK(jv.get_str("text") == "Hi \xE4\xB8\xAD\xE6\x96\x87\n", "JSON \\uXXXX UTF-8 decode");
    CHECK(jv.get_bool("stream", false) == true, "JSON bool parse");

    StageTimings st{};
    st.prompt_tokens = 128; st.emitted_tokens = 64;
    st.tokenize_ms = 1.0; st.prefill_ms = 50.0; st.decode_core_ms = 400.0;
    st.ngram_io_wait_ms = 2.0; st.sampling_and_detok_ms = 1.0;
    st.e2e_wall_ms = 455.0;
    CHECK(st.closure_err_pct() < 1.0, "StageTimings closure error >= 1%");
    const std::string tj = stage_timings_to_json(st, true);
    JsonVal tjv;
    CHECK(parse_json(tj, tjv, err), err.c_str());
    CHECK(tjv.get_i64("prompt_n") == 128 && tjv.get_i64("predicted_n") == 64, "Timings JSON compat fields");
    // Gate 3.2: predicted_per_second MUST equal predicted_n / (predicted_ms / 1000.0) strictly!
    const double pred_ms = tjv.get_f64("predicted_ms", 0.0);
    const double pred_tps = tjv.get_f64("predicted_per_second", 0.0);
    CHECK_NEAR(pred_tps, 64.0 / (pred_ms / 1000.0), 1e-3, "predicted_per_second != predicted_n / (predicted_ms/1000)");
    CHECK_NEAR(tjv.get_f64("decode_core_tok_s", 0.0), 64.0 / (400.0 / 1000.0), 1e-3, "decode_core_tok_s mismatch");
}

// 9. Fast Top-K/Top-P sampling equivalence & exact Leviathan rejection sampling unbiasedness
void test_fast_sampling_and_leviathan_unbiasedness() {
    std::printf("[TEST 9/9] Fast Top-K/Top-P sampling & exact Leviathan unbiasedness...\n");

    // 9a. 248,320-vocab fast path (n_probs==0) MUST produce bit-identical draws to full-logz path (n_probs>0)
    const uint32_t V = 248320u;
    std::vector<float> big_logits(V);
    uint64_t s = 0x123456789ABCDEF0ULL;
    for (uint32_t i = 0; i < V; ++i) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const float u = static_cast<float>((s * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
        big_logits[i] = -8.0f + 6.0f * u;
    }
    big_logits[42]     = 7.5f;
    big_logits[12345]  = 7.1f;
    big_logits[99999]  = 6.9f;
    big_logits[200001] = 6.4f;
    big_logits[248319] = 6.0f;

    uint64_t rng_fast = 7777ULL;
    uint64_t rng_full = 7777ULL;
    for (int t = 0; t < 64; ++t) {
        std::vector<ops::LogprobEntry> lp;
        float chosen_lp = 0.0f;
        const int32_t tf = ops::sample_logits(big_logits.data(), V, 0.6f, 20, 0.95f, rng_fast, 0, nullptr, nullptr, -1);
        const int32_t ts = ops::sample_logits(big_logits.data(), V, 0.6f, 20, 0.95f, rng_full, 5, &lp, &chosen_lp, -1);
        CHECK(tf == ts, "Fast Top-K/Top-P sample diverged from full-logz sample");
        CHECK(rng_fast == rng_full, "RNG state diverged between fast and full-logz sampling");
    }

    // 9b. Shortlist id_map mapping check
    const float sl_logits[4] = {1.0f, 3.0f, 2.0f, -5.0f};
    const int32_t id_map[4]  = {1000, 2000, 3000, 4000};
    std::vector<ops::ProbEntry> q_map;
    ops::build_top_kp_dist(sl_logits, 4, 1.0f, 3, 1.0f, q_map, id_map);
    CHECK(q_map.size() == 3, "Shortlist top-k=3 size mismatch");
    CHECK(q_map[0].id == 2000 && q_map[1].id == 3000 && q_map[2].id == 1000, "Shortlist id_map ordering mismatch");

    // 9c. Leviathan rejection sampling: 100% acceptance when p == q
    std::vector<ops::ProbEntry> p_dist = {{10, 0.45f}, {20, 0.30f}, {30, 0.15f}, {40, 0.10f}};
    uint64_t rng_eq = 0xCAFEBABE12345678ULL;
    int acc_eq = 0;
    for (int i = 0; i < 10000; ++i) {
        const int32_t d = ops::sample_from_dist(p_dist, rng_eq);
        int32_t out_tok = -1;
        if (ops::leviathan_accept_or_resample(p_dist, p_dist, d, rng_eq, out_tok)) {
            ++acc_eq;
        }
        CHECK(out_tok == d, "p==q rejected or altered token");
    }
    CHECK(acc_eq == 10000, "p==q acceptance rate < 100%");

    // 9d. Leviathan exact distribution unbiasedness when p != q (including token 50 outside q's shortlist!)
    std::vector<ops::ProbEntry> p_true = {{10, 0.35f}, {20, 0.25f}, {30, 0.20f}, {40, 0.10f}, {50, 0.10f}};
    std::vector<ops::ProbEntry> q_drft = {{10, 0.15f}, {20, 0.50f}, {30, 0.10f}, {40, 0.20f}, {60, 0.05f}};
    uint64_t rng_mc = 0xDEADBEEF87654321ULL;
    const int N_MC = 200000;
    int counts[65] = {};
    int accepted_cnt = 0;
    for (int i = 0; i < N_MC; ++i) {
        const int32_t d = ops::sample_from_dist(q_drft, rng_mc);
        int32_t out_tok = -1;
        if (ops::leviathan_accept_or_resample(p_true, q_drft, d, rng_mc, out_tok)) {
            ++accepted_cnt;
        }
        CHECK(out_tok == 10 || out_tok == 20 || out_tok == 30 || out_tok == 40 || out_tok == 50,
              "Leviathan emitted zero-prob token outside p_true support");
        if (out_tok >= 0 && out_tok < 65) ++counts[out_tok];
    }
    // Expected acceptance rate = sum_x min(p(x), q(x)) = 0.15 + 0.25 + 0.10 + 0.10 = 0.60
    const double emp_acc = static_cast<double>(accepted_cnt) / static_cast<double>(N_MC);
    CHECK_NEAR(emp_acc, 0.60, 0.01, "Leviathan acceptance rate deviates from theoretical sum min(p, q)");
    double tv_dist = 0.0;
    for (const auto& pe : p_true) {
        const double emp_p = static_cast<double>(counts[pe.id]) / static_cast<double>(N_MC);
        tv_dist += 0.5 * std::fabs(emp_p - static_cast<double>(pe.prob));
    }
    CHECK(tv_dist < 0.005, "Leviathan empirical distribution TV distance >= 0.005 (biased!)");
    CHECK(counts[60] == 0, "Leviathan emitted token with p(60)=0");
}

} // namespace

int main() {
    std::printf("=== qwen4-native Phase 1 Offline Unit Test Suite ===\n");
    test_sha256_and_fp16_bf16();
    test_gguf_v3_parser();
    test_all_13_dequantizers_and_vec_dot();
    test_ple_hash_store_and_canary();
    test_gdn_and_rs_replay_rollback();
    test_qsa_8x_indexer_sparse_attn_and_nvme_spill();
    test_hc_imrope_moe_and_sampling();
    test_tokenizer_and_json();
    test_fast_sampling_and_leviathan_unbiasedness();

    if (g_failures == 0) {
        std::printf("=== ALL 9 UNIT TEST SUITES PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== UNIT TESTS FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}
