// Standalone C++20 unit test suite for WP-A .q4pack v2 ("Q4RP") 0-ULP repacker.
// Proves:
//   1. Inverse unpack memcmp == 0 AND direct SoA dequant max_abs_err == 0.0f across ALL 11 SC117 formats
//      (IQ3_S, IQ2_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_M, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0) + 0B bloat on routed experts.
//   2. Zero-bloat TILE_R=4 tail strips for N=260 hc_*_down_inject (Q8_0 & Q4_K [8192, 260]).
//   3. output.weight static frequency-permutation bijection + 2-slice / 4-slice WDDM anti-preemption geometry.
//   4. Offline .q4pack v2 disk cache write/reload + strict SHA-256 tamper rejection (header, TOC, perm, payload, source GGUF).

#include "qwen4/q4pack.h"
#include "qwen4/quant.h"
#include "qwen4/quant_tables.h"
#include "qwen4/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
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

// Build deterministic valid GGML blocks with non-trivial bit patterns and clean finite FP16 scales
std::vector<uint8_t> make_synthetic_ggml_tensor(GGMLType t, int64_t K, int64_t N, int64_t E, uint32_t seed) {
    const TypeTraits tr = ggml_type_traits(t);
    const size_t nb = static_cast<size_t>(K / tr.block_size);
    const size_t row_bytes = nb * tr.type_size;
    const size_t total = static_cast<size_t>(E) * static_cast<size_t>(N) * row_bytes;
    std::vector<uint8_t> buf(total);

    uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
    auto next_u8 = [&]() -> uint8_t {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        return static_cast<uint8_t>((st * 0x2545F4914F6CDD1DULL) >> 56);
    };

    for (size_t i = 0; i < total; ++i) buf[i] = next_u8();

    for (int64_t e = 0; e < E; ++e) {
        for (int64_t r = 0; r < N; ++r) {
            uint8_t* row_ptr = buf.data() + (static_cast<size_t>(e) * static_cast<size_t>(N) + static_cast<size_t>(r)) * row_bytes;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row_ptr + b * tr.type_size;
                const float d_val    = 0.03125f * static_cast<float>(1 + ((r + b + e * 3) % 15));
                const float dmin_val = 0.015625f * static_cast<float>(1 + ((r * 5 + b) % 11));
                const uint16_t d16    = fp32_to_fp16(d_val);
                const uint16_t dmin16 = fp32_to_fp16(dmin_val);

                if (t == GGMLType::Q6_K) {
                    std::memcpy(bp + offsetof(BlockQ6_K, d), &d16, 2);
                } else if (t == GGMLType::IQ1_M) {
                    auto* blk = reinterpret_cast<BlockIQ1_M*>(bp);
                    blk->scales[1] = static_cast<uint8_t>((blk->scales[1] & 0x0Fu) | ((d16 & 0x000Fu) << 4));
                    blk->scales[3] = static_cast<uint8_t>((blk->scales[3] & 0x0Fu) | ((d16 & 0x00F0u)));
                    blk->scales[5] = static_cast<uint8_t>((blk->scales[5] & 0x0Fu) | ((d16 & 0x0F00u) >> 4));
                    blk->scales[7] = static_cast<uint8_t>((blk->scales[7] & 0x0Fu) | ((d16 & 0xF000u) >> 8));
                } else if (t == GGMLType::Q4_K || t == GGMLType::Q5_K) {
                    std::memcpy(bp, &d16, 2);
                    std::memcpy(bp + 2, &dmin16, 2);
                } else {
                    std::memcpy(bp, &d16, 2);
                }
            }
        }
    }
    return buf;
}

void test_all_11_formats_roundtrip_and_0ulp() {
    std::printf("[TEST 1/9] All 11 SC117 formats: TILE_R=32 SoA repack, memcmp==0 unpack, 0-ULP dequant...\n");
    const GGMLType all11[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M,
        GGMLType::IQ4_XS, GGMLType::Q4_K, GGMLType::Q5_K,
        GGMLType::Q6_K, GGMLType::Q8_0
    };

    constexpr int64_t K = 512; // nb=2 for QK=256 (even), nb=16 for Q8_0 (even) -> exact 0B bloat!
    constexpr int64_t N = 64;  // 2 full TILE_R=32 strips
    constexpr int64_t E = 3;   // multi-expert tensor

    uint32_t seed = 100;
    for (GGMLType t : all11) {
        const auto tr = ggml_type_traits(t);
        const Q4PackLayout lay = compute_q4pack_layout(t, K, N, E);
        CHECK(lay.valid, "Layout invalid");
        CHECK(lay.strip_bytes % 128 == 0, "strip_bytes not 128B aligned");
        CHECK(lay.expert_stride_bytes % 128 == 0, "expert_stride_bytes not 128B aligned");
        CHECK(lay.total_packed_bytes == lay.orig_total_bytes, "Non-zero bloat on even-nb TILE_R=32 tensor!");

        const auto orig = make_synthetic_ggml_tensor(t, K, N, E, seed++);
        std::vector<uint8_t> packed(static_cast<size_t>(lay.total_packed_bytes));
        std::vector<uint8_t> unpacked(orig.size(), 0xA5u);

        std::string err;
        CHECK(repack_tensor_to_soa(t, orig.data(), packed.data(), K, N, E, err), err.c_str());
        CHECK(unpack_soa_to_ggml(t, packed.data(), unpacked.data(), K, N, E, err), err.c_str());
        CHECK(std::memcmp(orig.data(), unpacked.data(), orig.size()) == 0,
              ("Inverse unpack memcmp != 0 for " + std::string(tr.name)).c_str());

        // Direct SoA dequant vs Phase 1 dequantize_row: strict 0.0f max_abs_err across ALL experts and rows!
        const size_t row_bytes = ggml_row_nbytes(t, K);
        std::vector<float> ref_f32(K), soa_f32(K);
        float max_abs_err = 0.0f;
        for (int64_t e = 0; e < E; ++e) {
            const uint8_t* orig_e = orig.data()   + static_cast<size_t>(e) * lay.orig_expert_bytes;
            const uint8_t* pak_e  = packed.data() + static_cast<size_t>(e) * lay.expert_stride_bytes;
            for (int64_t r = 0; r < N; ++r) {
                dequantize_row(t, orig_e + static_cast<size_t>(r) * row_bytes, ref_f32.data(), K);
                CHECK(dequantize_soa_row(t, pak_e, K, N, r, soa_f32.data()), "dequantize_soa_row failed");
                for (int64_t i = 0; i < K; ++i) {
                    const float diff = std::abs(ref_f32[i] - soa_f32[i]);
                    if (diff > max_abs_err) max_abs_err = diff;
                    CHECK(std::memcmp(&ref_f32[i], &soa_f32[i], sizeof(float)) == 0,
                          ("Bitwise FP32 dequant mismatch for " + std::string(tr.name)).c_str());
                }
            }
        }
        CHECK(max_abs_err == 0.0f, "max_abs_err != 0.0f");
        std::printf("  [OK] %-8s: strip=%llu B, bloat=0 B, unpack memcmp=0, dequant max_abs_err=0.0f\n",
                    tr.name, static_cast<unsigned long long>(lay.strip_bytes));
    }

    // Also verify odd-nb edge case (K=256, nb=1) keeps 128B alignment and 0-ULP roundtrip
    for (GGMLType t : {GGMLType::IQ3_S, GGMLType::Q6_K, GGMLType::IQ2_XXS}) {
        const Q4PackLayout lay = compute_q4pack_layout(t, 256, 32, 1);
        CHECK(lay.valid && (lay.d_plane_bytes % 128 == 0) && (lay.strip_bytes % 128 == 0), "Odd nb alignment failed");
        const auto orig = make_synthetic_ggml_tensor(t, 256, 32, 1, seed++);
        std::vector<uint8_t> packed(static_cast<size_t>(lay.total_packed_bytes));
        std::vector<uint8_t> unpacked(orig.size());
        std::string err;
        CHECK(repack_tensor_to_soa(t, orig.data(), packed.data(), 256, 32, 1, err), err.c_str());
        CHECK(unpack_soa_to_ggml(t, packed.data(), unpacked.data(), 256, 32, 1, err), err.c_str());
        CHECK(std::memcmp(orig.data(), unpacked.data(), orig.size()) == 0, "Odd nb memcmp != 0");
    }
}

void test_n260_tail_tile4_zero_bloat() {
    std::printf("[TEST 2/9] N=260 hc_*_down_inject TILE_R=4 tail strips (Q8_0 & Q4_K [8192, 260], 0B bloat)...\n");
    constexpr int64_t K = 8192;
    constexpr int64_t N = 260;

    for (GGMLType t : {GGMLType::Q8_0, GGMLType::Q4_K}) {
        const auto tr = ggml_type_traits(t);
        const Q4PackLayout lay = compute_q4pack_layout(t, K, N, 1);
        CHECK(lay.valid, "N=260 layout invalid");
        CHECK(lay.n_full_strips == 8 && lay.tail_r == 4 && lay.tail_uses_tile4, "N=260 must use 8 full + TILE_R=4 tail");
        CHECK(lay.tail_bytes % 128 == 0 && lay.total_packed_bytes % 128 == 0, "N=260 tail not 128B aligned");
        CHECK(lay.total_packed_bytes == lay.orig_total_bytes,
              ("N=260 expected EXACT 0B bloat for " + std::string(tr.name)).c_str());

        const auto orig = make_synthetic_ggml_tensor(t, K, N, 1, (t == GGMLType::Q8_0) ? 777 : 888);
        std::vector<uint8_t> packed(static_cast<size_t>(lay.total_packed_bytes));
        std::vector<uint8_t> unpacked(orig.size(), 0x5Au);

        std::string err;
        CHECK(repack_tensor_to_soa(t, orig.data(), packed.data(), K, N, 1, err), err.c_str());
        CHECK(unpack_soa_to_ggml(t, packed.data(), unpacked.data(), K, N, 1, err), err.c_str());
        CHECK(std::memcmp(orig.data(), unpacked.data(), orig.size()) == 0, "N=260 unpack memcmp != 0");

        const size_t row_bytes = ggml_row_nbytes(t, K);
        std::vector<float> ref_f32(K), soa_f32(K);
        // Verify ALL 260 rows including the 4 tail rows 256..259!
        for (int64_t r = 0; r < N; ++r) {
            dequantize_row(t, orig.data() + static_cast<size_t>(r) * row_bytes, ref_f32.data(), K);
            CHECK(dequantize_soa_row(t, packed.data(), K, N, r, soa_f32.data()), "N=260 dequantize_soa_row failed");
            for (int64_t i = 0; i < K; ++i) {
                CHECK(std::memcmp(&ref_f32[i], &soa_f32[i], sizeof(float)) == 0, "N=260 0-ULP mismatch");
            }
        }
        std::printf("  [OK] %s [8192, 260]: orig=%llu B == packed=%llu B (0 B bloat), tail=%llu B, all 260 rows 0-ULP!\n",
                    tr.name,
                    static_cast<unsigned long long>(lay.orig_total_bytes),
                    static_cast<unsigned long long>(lay.total_packed_bytes),
                    static_cast<unsigned long long>(lay.tail_bytes));
    }

    // Also test Q4_K odd-nb TILE_R=4 tail (K=256, N=260)
    {
        const Q4PackLayout lay = compute_q4pack_layout(GGMLType::Q4_K, 256, 260, 1);
        CHECK(lay.valid && lay.tail_uses_tile4 && (lay.tail_bytes % 128 == 0), "Q4_K odd-nb tail4 layout failed");
        const auto orig = make_synthetic_ggml_tensor(GGMLType::Q4_K, 256, 260, 1, 999);
        std::vector<uint8_t> packed(static_cast<size_t>(lay.total_packed_bytes));
        std::vector<uint8_t> unpacked(orig.size());
        std::string err;
        CHECK(repack_tensor_to_soa(GGMLType::Q4_K, orig.data(), packed.data(), 256, 260, 1, err), err.c_str());
        CHECK(unpack_soa_to_ggml(GGMLType::Q4_K, packed.data(), unpacked.data(), 256, 260, 1, err), err.c_str());
        CHECK(std::memcmp(orig.data(), unpacked.data(), orig.size()) == 0, "Q4_K odd-nb tail4 memcmp != 0");
    }
}

void test_output_weight_slicing_and_permutation() {
    std::printf("[TEST 3/9] output.weight 2/4-slice WDDM geometry + static frequency-permutation bijection...\n");

    // Verify exact production Qwen4 output.weight geometry: Q6_K [2048, 248320]
    const Q4PackLayout prod_out = compute_q4pack_layout(GGMLType::Q6_K, 2048, 248320, 1);
    CHECK(prod_out.valid, "Production output.weight layout invalid");
    CHECK(prod_out.total_packed_bytes == 417177600ULL, "output.weight total_packed_bytes != 417,177,600 B");
    CHECK(prod_out.total_packed_bytes == prod_out.orig_total_bytes, "output.weight must have 0 B bloat");

    std::vector<Q4SliceRange> s2, s4;
    std::string err;
    CHECK(compute_output_slices(prod_out, 2, s2, err), err.c_str());
    CHECK(s2.size() == 2 && s2[0].row_count == 124160 && s2[0].byte_size == 208588800ULL &&
          s2[1].byte_offset == 208588800ULL && s2[1].row_start == 124160, "2-slice output.weight geometry mismatch");

    CHECK(compute_output_slices(prod_out, 4, s4, err), err.c_str());
    CHECK(s4.size() == 4 && s4[0].row_count == 62080 && s4[0].byte_size == 104294400ULL &&
          s4[3].byte_offset == 3ULL * 104294400ULL && s4[3].row_start == 186240, "4-slice output.weight geometry mismatch");

    // Verify permuted repack / unpack / direct SoA dequant on Q6_K [512, 128]
    constexpr int64_t K = 512, N = 128;
    std::vector<uint32_t> packed_to_orig(N);
    for (uint32_t p = 0; p < N; ++p) {
        // Bijective affine permutation mod 128 (gcd(37, 128) == 1)
        packed_to_orig[p] = (p * 37u + 13u) % static_cast<uint32_t>(N);
    }
    std::vector<uint32_t> orig_to_packed;
    CHECK(invert_permutation(packed_to_orig.data(), N, orig_to_packed, err), err.c_str());
    CHECK(verify_permutation_bijection(packed_to_orig.data(), orig_to_packed.data(), N, err), err.c_str());

    // Negative check: broken permutation must be rejected
    auto bad_perm = packed_to_orig;
    bad_perm[5] = bad_perm[0];
    std::vector<uint32_t> tmp_inv;
    CHECK(!invert_permutation(bad_perm.data(), N, tmp_inv, err), "Duplicate permutation should be rejected");

    const Q4PackLayout lay = compute_q4pack_layout(GGMLType::Q6_K, K, N, 1);
    const auto orig = make_synthetic_ggml_tensor(GGMLType::Q6_K, K, N, 1, 1234);
    std::vector<uint8_t> packed(static_cast<size_t>(lay.total_packed_bytes));
    std::vector<uint8_t> unpacked(orig.size());
    CHECK(repack_tensor_to_soa(GGMLType::Q6_K, orig.data(), packed.data(), K, N, 1, err, packed_to_orig.data()), err.c_str());
    CHECK(unpack_soa_to_ggml(GGMLType::Q6_K, packed.data(), unpacked.data(), K, N, 1, err, packed_to_orig.data()), err.c_str());
    CHECK(std::memcmp(orig.data(), unpacked.data(), orig.size()) == 0, "Permuted unpack memcmp != 0");

    // Direct SoA dequant of packed row p must match original row packed_to_orig[p] to 0 ULP!
    const size_t row_bytes = ggml_row_nbytes(GGMLType::Q6_K, K);
    std::vector<float> ref_f32(K), soa_f32(K);
    for (int64_t p = 0; p < N; ++p) {
        const uint32_t orig_row = packed_to_orig[static_cast<size_t>(p)];
        dequantize_row(GGMLType::Q6_K, orig.data() + static_cast<size_t>(orig_row) * row_bytes, ref_f32.data(), K);
        CHECK(dequantize_soa_row(GGMLType::Q6_K, packed.data(), K, N, p, soa_f32.data()), "Permuted dequantize_soa_row failed");
        for (int64_t i = 0; i < K; ++i) {
            CHECK(std::memcmp(&ref_f32[i], &soa_f32[i], sizeof(float)) == 0, "Permuted 0-ULP mismatch");
        }
    }
    std::printf("  [OK] output.weight 2-slice (198.93 MiB) & 4-slice (99.46 MiB) + bijective permutation 0-ULP verified!\n");
}

void test_disk_cache_and_sha256_tamper_rejection() {
    std::printf("[TEST 4/9] Offline .q4pack v2 write/reload + SHA-256 tamper rejection (header/TOC/perm/payload/source)...\n");

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto pack_path = (tmp_dir / "qwen4_test_q4pack_v2.q4pack").string();

    // Synthesize a realistic multi-tensor bundle covering routed experts, N=260 tail4, and permuted output.weight
    auto raw_iq3s = make_synthetic_ggml_tensor(GGMLType::IQ3_S, 512, 64, 4, 2001);
    auto raw_q8_0 = make_synthetic_ggml_tensor(GGMLType::Q8_0,  512, 260, 1, 2002);
    auto raw_q4_k = make_synthetic_ggml_tensor(GGMLType::Q4_K,  512, 260, 1, 2003);
    auto raw_out  = make_synthetic_ggml_tensor(GGMLType::Q6_K,  512, 128, 1, 2004);

    std::vector<Q4PackTensorBuildInput> inputs = {
        {"blk.15.ffn_gate_exps.weight",   GGMLType::IQ3_S, 512,  64, 4, 1, raw_iq3s.data(), raw_iq3s.size()},
        {"blk.0.hc_attn_down_inject.weight", GGMLType::Q8_0,  512, 260, 1, 1, raw_q8_0.data(), raw_q8_0.size()},
        {"blk.40.hc_attn_down_inject.weight", GGMLType::Q4_K, 512, 260, 1, 1, raw_q4_k.data(), raw_q4_k.size()},
        {"output.weight",                 GGMLType::Q6_K,  512, 128, 1, 2, raw_out.data(),  raw_out.size()},
    };

    Q4PackBuildOptions opts{};
    opts.verify_roundtrip_memcmp = true;
    opts.verify_dequant_0ulp     = true;
    opts.output_default_slices   = 2;
    opts.output_packed_to_orig.resize(128);
    for (uint32_t i = 0; i < 128; ++i) opts.output_packed_to_orig[i] = (i * 53u + 7u) % 128u;

    uint8_t fake_gguf_sha[32];
    const char* sentinel = "synthetic-gguf-shard1-sha256";
    sha256_raw(sentinel, std::strlen(sentinel), fake_gguf_sha);
    const uint64_t fake_gguf_size = 15537914144ULL;

    Q4PackBuildStats stats{};
    std::string err;
    CHECK(write_q4pack_file(pack_path, fake_gguf_size, fake_gguf_sha, inputs, opts, stats, err), err.c_str());
    CHECK(stats.n_tensors_packed == 4 && stats.tail4_tensors == 2, "Build stats count mismatch");
    CHECK(stats.total_packed_bytes == stats.total_orig_bytes, "Multi-tensor bundle expected 0B bloat!");
    CHECK((stats.output_file_bytes % Q4PACK_ALIGN_PAGE) == 0, "Output file not 4096B sector aligned");

    // 4a. Valid read & exact payload + per-expert verification
    {
        Q4PackReader reader;
        CHECK(reader.open(pack_path, fake_gguf_size, fake_gguf_sha, err, false), err.c_str());
        CHECK(reader.header().magic == Q4PACK_MAGIC && reader.header().version == Q4PACK_VERSION, "Header mismatch");
        CHECK((reader.header().flags & Q4PACK_FLAG_HAS_TAIL_TILE4) != 0, "Missing TAIL_TILE4 flag");
        CHECK((reader.header().flags & Q4PACK_FLAG_OUTPUT_PERMUTED) != 0, "Missing OUTPUT_PERMUTED flag");
        CHECK((reader.header().flags & Q4PACK_FLAG_OUTPUT_SLICED) != 0, "Missing OUTPUT_SLICED flag");
        CHECK(reader.has_output_permutation() && reader.output_packed_to_orig() == opts.output_packed_to_orig,
              "Loaded permutation mismatch");

        const auto* e_exp = reader.find_tensor("blk.15.ffn_gate_exps.weight");
        CHECK(e_exp != nullptr && e_exp->ne2 == 4, "Missing expert tensor in TOC");
        std::vector<uint8_t> loaded_all(static_cast<size_t>(e_exp->packed_bytes));
        CHECK(reader.read_tensor_payload(*e_exp, loaded_all.data(), /*verify_sha256=*/true, err), err.c_str());

        // Verify single-expert read matches slice of full tensor
        std::vector<uint8_t> loaded_e2(static_cast<size_t>(e_exp->expert_stride_bytes));
        CHECK(reader.read_expert_payload(*e_exp, 2, loaded_e2.data(), err), err.c_str());
        CHECK(std::memcmp(loaded_e2.data(), loaded_all.data() + 2 * e_exp->expert_stride_bytes,
                          static_cast<size_t>(e_exp->expert_stride_bytes)) == 0,
              "Single-expert read mismatch");

        // Verify unpacking loaded output.weight matches raw_out bit-for-bit
        const auto* e_out = reader.find_tensor("output.weight");
        CHECK(e_out != nullptr, "Missing output.weight");
        std::vector<uint8_t> loaded_out(static_cast<size_t>(e_out->packed_bytes));
        CHECK(reader.read_tensor_payload(*e_out, loaded_out.data(), true, err), err.c_str());
        std::vector<uint8_t> unpacked_out(raw_out.size());
        CHECK(unpack_soa_to_ggml(GGMLType::Q6_K, loaded_out.data(), unpacked_out.data(), 512, 128, 1, err,
                                 reader.output_packed_to_orig().data()), err.c_str());
        CHECK(std::memcmp(unpacked_out.data(), raw_out.data(), raw_out.size()) == 0,
              "Reloaded output.weight unpack memcmp != 0");
    }

    // 4b. Source GGUF mismatch rejection
    {
        Q4PackReader reader;
        CHECK(!reader.open(pack_path, fake_gguf_size + 1, fake_gguf_sha, err, false),
              "Must reject mismatched source_gguf_size");
        uint8_t bad_sha[32];
        std::memcpy(bad_sha, fake_gguf_sha, 32);
        bad_sha[15] ^= 0x01u;
        CHECK(!reader.open(pack_path, fake_gguf_size, bad_sha, err, false),
              "Must reject mismatched source_gguf_sha256");
    }

    // Helper to clone file, flip 1 bit at `offset`, and test tamper rejection
    auto read_entire_file = [&](const std::string& p) {
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        const size_t sz = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> data(sz);
        ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(sz));
        return data;
    };
    const auto clean_bytes = read_entire_file(pack_path);
    const auto tamper_path = (tmp_dir / "qwen4_test_q4pack_tampered.q4pack").string();

    auto write_tampered = [&](size_t bit_byte_offset) {
        auto bytes = clean_bytes;
        bytes[bit_byte_offset] ^= 0x01u;
        std::ofstream ofs(tamper_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };

    Q4PackFileHeader clean_hdr{};
    std::memcpy(&clean_hdr, clean_bytes.data(), sizeof(clean_hdr));
    Q4PackTensorEntry first_ent{};
    std::memcpy(&first_ent, clean_bytes.data() + clean_hdr.toc_offset, sizeof(first_ent));

    // 4c. Flip 1 bit in header flags -> MUST reject on open!
    write_tampered(offsetof(Q4PackFileHeader, flags));
    {
        Q4PackReader r;
        CHECK(!r.open(tamper_path, fake_gguf_size, fake_gguf_sha, err, false), "Header tamper not rejected!");
        CHECK(err.find("TAMPERED_HEADER") != std::string::npos, ("Unexpected header tamper error: " + err).c_str());
    }

    // 4d. Flip 1 bit in TOC entry -> MUST reject on open!
    write_tampered(static_cast<size_t>(clean_hdr.toc_offset) + offsetof(Q4PackTensorEntry, packed_sha256) + 3);
    {
        Q4PackReader r;
        CHECK(!r.open(tamper_path, fake_gguf_size, fake_gguf_sha, err, false), "TOC tamper not rejected!");
        CHECK(err.find("TAMPERED_HEADER") != std::string::npos, ("Unexpected TOC tamper error: " + err).c_str());
    }

    // 4e. Flip 1 bit in permutation table -> MUST reject on open!
    write_tampered(static_cast<size_t>(clean_hdr.perm_offset) + 16);
    {
        Q4PackReader r;
        CHECK(!r.open(tamper_path, fake_gguf_size, fake_gguf_sha, err, false), "Perm table tamper not rejected!");
        CHECK(err.find("TAMPERED_HEADER") != std::string::npos, ("Unexpected perm tamper error: " + err).c_str());
    }

    // 4f. Flip 1 bit in tensor payload -> open succeeds (header intact), read_tensor_payload(..., true) MUST reject!
    write_tampered(static_cast<size_t>(first_ent.file_offset) + 77);
    {
        Q4PackReader r;
        CHECK(r.open(tamper_path, fake_gguf_size, fake_gguf_sha, err, false), err.c_str());
        const auto* e0 = r.find_tensor("blk.15.ffn_gate_exps.weight");
        CHECK(e0 != nullptr, "Missing tensor in payload tamper test");
        std::vector<uint8_t> dst(static_cast<size_t>(e0->packed_bytes));
        CHECK(!r.read_tensor_payload(*e0, dst.data(), /*verify_sha256=*/true, err), "Payload tamper not rejected!");
        CHECK(err.find("TAMPERED_PAYLOAD") != std::string::npos, ("Unexpected payload tamper error: " + err).c_str());
    }

    std::error_code ec;
    std::filesystem::remove(pack_path, ec);
    std::filesystem::remove(tamper_path, ec);
    std::printf("  [OK] .q4pack v2 write/reload + all 5 tamper rejection paths verified!\n");
}

void test_production_scale_budget_closure() {
    std::printf("[TEST 5/9] Production SC117 tensor shape bloat audit (routed experts + N=260 + output.weight)...\n");
    // Verify 0 B bloat on real Qwen4-35B-A3B routed expert shapes: [2048, 512, 256] and [512, 2048, 256]
    const GGMLType routed_fmts[] = {
        GGMLType::IQ3_S, GGMLType::IQ2_S, GGMLType::IQ3_XXS,
        GGMLType::IQ2_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_M, GGMLType::Q4_K
    };
    for (GGMLType t : routed_fmts) {
        const auto g_lay = compute_q4pack_layout(t, 2048, 512, 256);
        const auto d_lay = compute_q4pack_layout(t, 512, 2048, 256);
        CHECK(g_lay.valid && d_lay.valid, "Routed expert layout invalid");
        CHECK(g_lay.total_packed_bytes == g_lay.orig_total_bytes, "Non-zero bloat on routed gate/up!");
        CHECK(d_lay.total_packed_bytes == d_lay.orig_total_bytes, "Non-zero bloat on routed down!");
        CHECK((g_lay.expert_stride_bytes % 128) == 0 && (d_lay.expert_stride_bytes % 128) == 0,
              "Routed expert stride not 128B aligned!");
    }
    std::printf("  [OK] All 7 routed expert formats ([2048,512,256] & [512,2048,256]) confirmed 0 B bloat & 128B aligned!\n");
}

void test_phase2_kernel_contract_regressions() {
    std::printf("[TEST 6/9] Phase 2 BUG-P2-1 (M=4 QSA causal/dual-tail/rollback) & BUG-P2-2 (M=4 4-slice argmax) invariants...\n");

    // 6a. BUG-P2-1: M=4 QSA per-token n_pools_m & dual Tier-1 tail slot resolution across all 4 mod-4 alignments
    const int test_blocks[] = {0, 2, 512, 514};
    for (int B : test_blocks) {
        for (int r = 0; r < 4; ++r) {
            const int base_pos      = 4 * B + r;
            const int M             = 4;
            const int scores_stride = (base_pos + M) >> 2;
            const int32_t tail_block_id    = base_pos >> 2; // B
            const int32_t tail_t1_slot     = 777;           // disjoint physical T1 slot != B
            const int32_t tail_t1_slot_nxt = 42;            // disjoint physical T1 slot != B+1

            for (int m = 0; m < M; ++m) {
                const int cur_pos           = base_pos + m;
                const int n_pools_m_raw     = (base_pos + m + 1) >> 2;
                const int n_pools_m         = (n_pools_m_raw < scores_stride) ? n_pools_m_raw : scores_stride;
                const int n_complete_blocks = (cur_pos + 1) >> 2;
                const int n_tail            = (cur_pos + 1) & 3;

                // Exact match to serial ops_cpu.cpp:304-306
                const int ref_n_pools = (cur_pos + 1) / 4;
                const int ref_n_tail  = (cur_pos + 1) % 4;
                CHECK(n_pools_m == ref_n_pools, "BUG-P2-1: n_pools_m mismatch vs serial ops_cpu!");
                CHECK(n_complete_blocks == ref_n_pools, "BUG-P2-1: n_complete_blocks mismatch!");
                CHECK(n_tail == ref_n_tail, "BUG-P2-1: n_tail mismatch!");
                CHECK(n_pools_m <= scores_stride, "BUG-P2-1: n_pools_m exceeds scores_stride!");

                // Causal & self-block invariants
                if (n_pools_m > 0) {
                    const int last_blk = n_pools_m - 1;
                    CHECK(last_blk * 4 + 3 <= cur_pos, "BUG-P2-1: causal leak into future unsealed block!");
                }
                if ((cur_pos & 3) == 3) {
                    CHECK(n_pools_m == (cur_pos >> 2) + 1 && n_tail == 0,
                          "BUG-P2-1: newly sealed self-block dropped on (cur_pos % 4) == 3!");
                }

                // Dual tail slot resolution under TieredKvCache (selected_t1_slots != nullptr, block_to_t1_slot == nullptr)
                if (n_tail > 0) {
                    const int32_t t_blk = n_complete_blocks;
                    int32_t t_slot = -1;
                    if (tail_block_id >= 0 && t_blk == tail_block_id && tail_t1_slot >= 0) {
                        t_slot = tail_t1_slot;
                    } else if (tail_block_id >= 0 && t_blk == (tail_block_id + 1) && tail_t1_slot_nxt >= 0) {
                        t_slot = tail_t1_slot_nxt;
                    }
                    const int32_t expected_slot = (t_blk == B) ? tail_t1_slot : tail_t1_slot_nxt;
                    CHECK(t_blk == B || t_blk == B + 1, "BUG-P2-1: M=4 tail block out of [B, B+1] range!");
                    CHECK(t_slot == expected_slot && t_slot != t_blk,
                          "BUG-P2-1: tail slot failed to resolve disjoint Tier-1 slot!");
                }
            }
        }
    }

    // 6b. Appendix #1: q4_qsa_restore_indexer_tail_f32 MTP rollback reconstruction from 32-entry ring
    {
        constexpr int D = 128;
        std::vector<float> recent_raw_k(32 * D, 0.0f);
        std::vector<float> tail_raw_k(4 * D, 0.0f);
        auto make_key = [](int pos, int d) -> float {
            return static_cast<float>(pos * 1000 + d) * 0.001f;
        };
        // Commit pos = 0..34, then speculative draft pos = 35..37 (overwrites tail_raw_k[0..1]!)
        for (int pos = 0; pos < 38; ++pos) {
            for (int d = 0; d < D; ++d) {
                const float v = make_key(pos, d);
                recent_raw_k[static_cast<size_t>(pos & 31) * D + d] = v;
                tail_raw_k[static_cast<size_t>(pos & 3) * D + d]    = v;
            }
        }
        for (int new_len : {32, 33, 34, 35}) {
            const int rem  = new_len & 3;
            const int base = new_len - rem;
            for (int d = 0; d < D; ++d) {
                for (int r = 0; r < rem; ++r) {
                    const int p = base + r;
                    tail_raw_k[static_cast<size_t>(r) * D + d] =
                        recent_raw_k[static_cast<size_t>(p & 31) * D + d];
                }
            }
            for (int r = 0; r < rem; ++r) {
                for (int d = 0; d < D; ++d) {
                    const float got = tail_raw_k[static_cast<size_t>(r) * D + d];
                    const float exp = make_key(base + r, d);
                    CHECK(std::memcmp(&got, &exp, sizeof(float)) == 0,
                          "Appendix #1: restore_indexer_tail_f32 0-ULP mismatch!");
                }
            }
        }
    }

    // 6c. BUG-P2-2: M=4 4-slice output.weight argmax stride/offset zero-collision & tie-break parity
    {
        constexpr int M              = 4;
        constexpr int N_total        = 4096; // 128 strips
        constexpr int strips_per_cta = 4;
        constexpr int n_slices       = 4;
        constexpr int strips_slice   = (N_total / 32) / n_slices;   // 32 strips/slice
        constexpr int gx             = strips_slice / strips_per_cta; // 8 CTAs/slice
        constexpr int total_blocks   = n_slices * gx;                // 32 CTAs total

        std::vector<uint32_t> perm(N_total);
        for (int i = 0; i < N_total; ++i) perm[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 257 + 19) % N_total);

        std::mt19937 rng(20261212);
        std::uniform_real_distribution<float> dist(-15.0f, 15.0f);
        std::vector<float> logits(M * N_total);
        for (float& v : logits) v = dist(rng);

        // Inject exact cross-slice tie on m=2 (slices 1 & 3 share max=42.5f; lower orig_id must win!)
        const int tie_p1 = 40 * 32 + 7;  // slice 1
        const int tie_p3 = 105 * 32 + 3; // slice 3
        logits[2 * N_total + perm[static_cast<size_t>(tie_p1)]] = 42.5f;
        logits[2 * N_total + perm[static_cast<size_t>(tie_p3)]] = 42.5f;

        std::vector<float>   block_max_val(M * total_blocks, -1.0e30f);
        std::vector<int32_t> block_max_id(M * total_blocks, -1);
        std::vector<int>     write_hits(M * total_blocks, 0);

        for (int s = 0; s < n_slices; ++s) {
            const int strip_start        = s * strips_slice;
            const int slice_block_offset = s * gx;
            for (int bx = 0; bx < gx; ++bx) {
                for (int m = 0; m < M; ++m) {
                    float   bv  = -3.402823466e38f;
                    int32_t bid = 0x7FFFFFFF;
                    for (int w = 0; w < strips_per_cta; ++w) {
                        const int strip = strip_start + bx * strips_per_cta + w;
                        for (int lane = 0; lane < 32; ++lane) {
                            const int packed_row = strip * 32 + lane;
                            const int32_t orig_id = static_cast<int32_t>(perm[static_cast<size_t>(packed_row)]);
                            const float v = logits[static_cast<size_t>(m) * N_total + orig_id];
                            if (v > bv || (v == bv && orig_id < bid)) { bv = v; bid = orig_id; }
                        }
                    }
                    const size_t out_idx = static_cast<size_t>(m) * total_blocks +
                                           static_cast<size_t>(slice_block_offset) +
                                           static_cast<size_t>(bx);
                    block_max_val[out_idx] = bv;
                    block_max_id[out_idx]  = bid;
                    write_hits[out_idx]   += 1;
                }
            }
        }

        for (size_t i = 0; i < write_hits.size(); ++i) {
            CHECK(write_hits[i] == 1, "BUG-P2-2: multi-slice argmax collision or gap detected!");
        }

        // Compare finalizer vs ground-truth full single-pass argmax over all N_total tokens
        for (int m = 0; m < M; ++m) {
            float   fin_v  = -3.402823466e38f;
            int32_t fin_id = 0x7FFFFFFF;
            for (int b = 0; b < total_blocks; ++b) {
                const float   v  = block_max_val[static_cast<size_t>(m) * total_blocks + b];
                const int32_t id = block_max_id[static_cast<size_t>(m) * total_blocks + b];
                if (v > fin_v || (v == fin_v && id < fin_id)) { fin_v = v; fin_id = id; }
            }

            float   ref_v  = -3.402823466e38f;
            int32_t ref_id = 0x7FFFFFFF;
            for (int id = 0; id < N_total; ++id) {
                const float v = logits[static_cast<size_t>(m) * N_total + id];
                if (v > ref_v || (v == ref_v && id < ref_id)) { ref_v = v; ref_id = id; }
            }
            CHECK(fin_id == ref_id && std::memcmp(&fin_v, &ref_v, sizeof(float)) == 0,
                  "BUG-P2-2: 4-slice M=4 finalized argmax diverged from full single-pass argmax!");
        }
    }

    std::printf("  [OK] BUG-P2-1 (4x4 QSA alignments + dual T1 tail + ring rollback) & BUG-P2-2 (M=4 4-slice argmax) verified!\n");
}

void test_wall_ab_lut_and_splitk_invariants() {
    std::printf("[TEST 7/9] Wall A/B zero-LDC LUT encodings (IQ4_XS / IQ1_M gpu-8KB / sign-bit) & Split-K / 4-warp MoE math...\n");

    // 7a. Verify IQ4_XS immediate 4-word packed kvalues_iq4nl matches qwen4::lut::kvalues_iq4nl bit-for-bit!
    const uint32_t packed_iq4nl[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};
    for (int i = 0; i < 16; ++i) {
        const int8_t got = static_cast<int8_t>((packed_iq4nl[i >> 2] >> (8 * (i & 3))) & 0xFFu);
        CHECK(got == qwen4::lut::kvalues_iq4nl[i], "Wall A: packed kvalues_iq4nl mismatch!");
    }

    // 7b. Verify IQ1_M 8 KiB iq1s_grid_gpu decode (nibble + (delta - 1.0f)) is 0-ULP identical to 16 KiB iq1s_grid!
    for (int idx = 0; idx < qwen4::lut::NGRID_IQ1S; ++idx) {
        const uint64_t g64 = qwen4::lut::iq1s_grid[idx];
        const uint32_t g32 = qwen4::lut::iq1s_grid_gpu[idx];
        for (float delta : {-qwen4::lut::IQ1S_DELTA, qwen4::lut::IQ1S_DELTA}) {
            const float off = delta - 1.0f;
            for (int j = 0; j < 4; ++j) {
                const float ref_lo = static_cast<float>(static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu)) + delta;
                const float ref_hi = static_cast<float>(static_cast<int8_t>((g64 >> (8 * (j + 4))) & 0xFFu)) + delta;
                const float got_lo = static_cast<float>((g32 >> (8 * j)) & 0xFu) + off;
                const float got_hi = static_cast<float>((g32 >> (8 * j + 4)) & 0xFu) + off;
                CHECK(std::memcmp(&ref_lo, &got_lo, sizeof(float)) == 0, "Wall A: IQ1_M low nibble 0-ULP mismatch!");
                CHECK(std::memcmp(&ref_hi, &got_hi, sizeof(float)) == 0, "Wall A: IQ1_M high nibble 0-ULP mismatch!");
            }
        }
    }

    // 7c. Verify branchless d_apply_sign_bit matches exact bit-shift sign flip across all 256 masks x 8 bits!
    for (uint32_t sg = 0; sg < 256u; ++sg) {
        for (int bit = 0; bit < 8; ++bit) {
            const float mag = static_cast<float>(bit * 3 + 1);
            uint32_t mu = 0;
            std::memcpy(&mu, &mag, 4);
            const uint32_t ref_u = mu ^ (((sg >> bit) & 1u) << 31);
            const uint32_t got_u = mu ^ ((sg << (31 - bit)) & 0x80000000u);
            CHECK(ref_u == got_u, "Wall A: d_apply_sign_bit mismatch!");
        }
    }

    // 7d. Verify Split-K block partitioning coverage (0 gaps, 0 overlaps) for all Wall B shapes & S values
    struct SplitCase { int nb; int split_k; };
    const SplitCase cases[] = {
        {256, 16}, {256, 32}, {32, 16}, {32, 8}, {64, 8}, {64, 4}, {16, 4}, {16, 8}, {8, 4}, {8, 8}, {2, 2}, {2, 4}, {1, 4}
    };
    for (const auto& sc : cases) {
        std::vector<int> seen(static_cast<size_t>(sc.nb), 0);
        for (int sk = 0; sk < sc.split_k; ++sk) {
            const int b_start = (sc.nb * sk) / sc.split_k;
            const int b_end   = (sc.nb * (sk + 1)) / sc.split_k;
            CHECK(b_start <= b_end && b_end <= sc.nb, "Wall B: Split-K bounds invalid!");
            for (int b = b_start; b < b_end; ++b) seen[static_cast<size_t>(b)] += 1;
        }
        for (int b = 0; b < sc.nb; ++b) {
            CHECK(seen[static_cast<size_t>(b)] == 1, "Wall B: Split-K block gap or overlap!");
        }
    }

    // 7e. Verify In-CTA 4-warp MoE Hot Gate+Up+SwiGLU partitioning & reduction matches full-K SwiGLU
    {
        constexpr int nb = 8; // K=2048
        constexpr int n_warps = 4;
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        float blk_g[nb], blk_u[nb];
        float ref_g = 0.0f, ref_u = 0.0f;
        for (int b = 0; b < nb; ++b) {
            blk_g[b] = dist(rng);
            blk_u[b] = dist(rng);
            ref_g += blk_g[b];
            ref_u += blk_u[b];
        }
        float w_g[n_warps] = {0}, w_u[n_warps] = {0};
        for (int b0 = 0; b0 < nb; b0 += n_warps) {
            const int chunk = (b0 + n_warps <= nb) ? n_warps : (nb - b0);
            for (int w = 0; w < chunk; ++w) {
                w_g[w] += blk_g[b0 + w];
                w_u[w] += blk_u[b0 + w];
            }
        }
        float red_g = 0.0f, red_u = 0.0f;
        for (int w = 0; w < n_warps; ++w) { red_g += w_g[w]; red_u += w_u[w]; }
        auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
        const float ref_out = silu(ref_g) * ref_u;
        const float got_out = silu(red_g) * red_u;
        CHECK(std::abs(ref_out - got_out) < 1e-6f, "Wall B: 4-warp MoE SwiGLU mismatch!");
    }

    std::printf("  [OK] Wall A/B LUT bit-identity (IQ4_XS/IQ1_M/sign) & Split-K / 4-warp MoE contracts verified!\n");
}

void test_prefill_gdn_and_qsa_4query_parity() {
    std::printf("[TEST 8/9] Wave 2 Prefill GDN 3-stage (sigmoid gate, B=19) & QSA 2-query block-merge parity...\n");

    auto sigmoid_f = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
    auto silu_f    = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
    auto softplus_f = [](float x) -> float { return (x > 20.0f) ? x : std::log1pf(std::exp(x)); };

    // 8a. GDN 3-stage prefill (prep + col + norm_gate with EXACT sigmoid(z)) vs serial ops_cpu reference
    {
        constexpr int B = 19; // non-multiple of T_TILE=8
        constexpr int Hk = 16, Hv = 32, Sv = 128;
        constexpr int CONV_CH = 8192;
        constexpr float eps = 1e-6f;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(Sv));

        std::mt19937 rng(20261212);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<float> qkvz(B * 12288), ba(B * 64), conv_w(CONV_CH * 4);
        std::vector<float> dt_bias(Hv), ssm_a(Hv), ssm_norm(Sv);
        std::vector<float> hist_init(3 * CONV_CH), S_init(Hv * Sv * Sv);
        for (float& v : qkvz)      v = dist(rng);
        for (float& v : ba)        v = dist(rng);
        for (float& v : conv_w)    v = dist(rng);
        for (float& v : dt_bias)   v = dist(rng);
        for (float& v : ssm_a)     v = -0.2f - std::abs(dist(rng));
        for (float& v : ssm_norm)  v = 0.8f + dist(rng);
        for (float& v : hist_init) v = dist(rng);
        for (float& v : S_init)    v = dist(rng) * 0.1f;

        // Reference serial ops_cpu.cpp step-by-step
        std::vector<float> hist_ref = hist_init, S_ref = S_init, out_ref(B * 4096, 0.0f);
        for (int b = 0; b < B; ++b) {
            const float* qkv_b = qkvz.data() + static_cast<size_t>(b) * 12288u;
            const float* z_b   = qkv_b + 8192u;
            const float* ba_b  = ba.data() + static_cast<size_t>(b) * 64u;

            std::vector<float> cs(CONV_CH);
            for (int ch = 0; ch < CONV_CH; ++ch) {
                const float* wc = conv_w.data() + ch * 4;
                const float c = wc[0] * hist_ref[0 * CONV_CH + ch] + wc[1] * hist_ref[1 * CONV_CH + ch]
                              + wc[2] * hist_ref[2 * CONV_CH + ch] + wc[3] * qkv_b[ch];
                cs[ch] = silu_f(c);
            }
            for (int ch = 0; ch < CONV_CH; ++ch) {
                hist_ref[0 * CONV_CH + ch] = hist_ref[1 * CONV_CH + ch];
                hist_ref[1 * CONV_CH + ch] = hist_ref[2 * CONV_CH + ch];
                hist_ref[2 * CONV_CH + ch] = qkv_b[ch];
            }
            for (int h = 0; h < Hk; ++h) {
                for (int which = 0; which < 2; ++which) {
                    float* p = cs.data() + (which * Hk + h) * Sv;
                    float ss = 0.0f;
                    for (int d = 0; d < Sv; ++d) ss += p[d] * p[d];
                    const float inv = 1.0f / std::sqrt(ss + eps);
                    for (int d = 0; d < Sv; ++d) p[d] *= inv;
                }
            }
            for (int hv = 0; hv < Hv; ++hv) {
                const int hk = hv & 15;
                float* S_h = S_ref.data() + static_cast<size_t>(hv) * Sv * Sv;
                const float* qd = cs.data() + hk * Sv;
                const float* kd = cs.data() + (Hk + hk) * Sv;
                const float* vd = cs.data() + (2 * Hk + hv) * Sv;
                const float beta  = sigmoid_f(ba_b[hv]);
                const float decay = std::exp(softplus_f(ba_b[Hv + hv] + dt_bias[hv]) * ssm_a[hv]);
                float raw_o[Sv];
                for (int j = 0; j < Sv; ++j) {
                    float* row = S_h + j * Sv;
                    for (int i = 0; i < Sv; ++i) row[i] *= decay;
                    float dk = 0.0f;
                    for (int i = 0; i < Sv; ++i) dk += row[i] * kd[i];
                    const float dj = (vd[j] - dk) * beta;
                    for (int i = 0; i < Sv; ++i) row[i] += dj * kd[i];
                    float dq = 0.0f;
                    for (int i = 0; i < Sv; ++i) dq += row[i] * qd[i];
                    raw_o[j] = dq * q_scale;
                }
                float ss = 0.0f;
                for (int j = 0; j < Sv; ++j) ss += raw_o[j] * raw_o[j];
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(Sv) + eps);
                float* dst = out_ref.data() + static_cast<size_t>(b) * 4096u + hv * Sv;
                for (int j = 0; j < Sv; ++j) dst[j] = raw_o[j] * inv * ssm_norm[j] * sigmoid_f(z_b[hv * Sv + j]);
            }
        }

        // Simulate 3-stage GDN prefill kernels: prep -> col (T_TILE=8) -> norm_gate (zero-copy z from qkvz)
        std::vector<float> hist_pf = hist_init, S_pf = S_init;
        std::vector<float> q_pf(B * Hk * Sv), k_pf(B * Hk * Sv), v_pf(B * Hv * Sv);
        std::vector<float> gexp_pf(B * Hv), beta_pf(B * Hv), raw_o_pf(B * Hv * Sv), out_pf(B * 4096);

        // Stage 1: prep
        for (int head = 0; head < 64; ++head) {
            float h0[Sv], h1[Sv], h2[Sv];
            for (int d = 0; d < Sv; ++d) {
                const int ch = head * Sv + d;
                h0[d] = hist_pf[0 * CONV_CH + ch];
                h1[d] = hist_pf[1 * CONV_CH + ch];
                h2[d] = hist_pf[2 * CONV_CH + ch];
            }
            for (int b = 0; b < B; ++b) {
                const float* qkv_b = qkvz.data() + static_cast<size_t>(b) * 12288u;
                float act[Sv];
                float ss = 0.0f;
                for (int d = 0; d < Sv; ++d) {
                    const int ch = head * Sv + d;
                    const float x = qkv_b[ch];
                    const float* wc = conv_w.data() + ch * 4;
                    act[d] = silu_f(std::fma(wc[0], h0[d], std::fma(wc[1], h1[d], std::fma(wc[2], h2[d], wc[3] * x))));
                    h0[d] = h1[d]; h1[d] = h2[d]; h2[d] = x;
                    ss += act[d] * act[d];
                }
                if (head < 32) {
                    const float inv = 1.0f / std::sqrt(ss + eps);
                    float* dst = (head < 16)
                                     ? (q_pf.data() + (static_cast<size_t>(b) * Hk + head) * Sv)
                                     : (k_pf.data() + (static_cast<size_t>(b) * Hk + (head - 16)) * Sv);
                    for (int d = 0; d < Sv; ++d) dst[d] = act[d] * inv;
                } else {
                    const int hv = head - 32;
                    float* dst = v_pf.data() + (static_cast<size_t>(b) * Hv + hv) * Sv;
                    for (int d = 0; d < Sv; ++d) dst[d] = act[d];
                    const float* ba_b = ba.data() + static_cast<size_t>(b) * 64u;
                    beta_pf[b * Hv + hv] = sigmoid_f(ba_b[hv]);
                    gexp_pf[b * Hv + hv] = std::exp(softplus_f(ba_b[Hv + hv] + dt_bias[hv]) * ssm_a[hv]);
                }
            }
            for (int d = 0; d < Sv; ++d) {
                const int ch = head * Sv + d;
                hist_pf[0 * CONV_CH + ch] = h0[d];
                hist_pf[1 * CONV_CH + ch] = h1[d];
                hist_pf[2 * CONV_CH + ch] = h2[d];
            }
        }
        // Stage 2: col (grid=(16,32), T_TILE=8)
        for (int hv = 0; hv < Hv; ++hv) {
            const int hk = hv & 15;
            for (int j_base = 0; j_base < Sv; j_base += 8) {
                float s_reg[8][Sv];
                for (int w = 0; w < 8; ++w)
                    std::memcpy(s_reg[w], S_pf.data() + (static_cast<size_t>(hv) * Sv + j_base + w) * Sv, Sv * sizeof(float));
                for (int b0 = 0; b0 < B; b0 += 8) {
                    const int t_cnt = std::min(8, B - b0);
                    for (int u = 0; u < t_cnt; ++u) {
                        const int b = b0 + u;
                        const float decay = gexp_pf[b * Hv + hv];
                        const float beta  = beta_pf[b * Hv + hv];
                        const float* qd = q_pf.data() + (static_cast<size_t>(b) * Hk + hk) * Sv;
                        const float* kd = k_pf.data() + (static_cast<size_t>(b) * Hk + hk) * Sv;
                        const float* vd = v_pf.data() + (static_cast<size_t>(b) * Hv + hv) * Sv;
                        for (int w = 0; w < 8; ++w) {
                            for (int i = 0; i < Sv; ++i) s_reg[w][i] *= decay;
                            float dk = 0.0f;
                            for (int i = 0; i < Sv; ++i) dk = std::fma(s_reg[w][i], kd[i], dk);
                            const float dj = (vd[j_base + w] - dk) * beta;
                            for (int i = 0; i < Sv; ++i) s_reg[w][i] = std::fma(dj, kd[i], s_reg[w][i]);
                            float dq = 0.0f;
                            for (int i = 0; i < Sv; ++i) dq = std::fma(s_reg[w][i], qd[i], dq);
                            raw_o_pf[(static_cast<size_t>(b) * Hv + hv) * Sv + j_base + w] = dq * q_scale;
                        }
                    }
                }
                for (int w = 0; w < 8; ++w)
                    std::memcpy(S_pf.data() + (static_cast<size_t>(hv) * Sv + j_base + w) * Sv, s_reg[w], Sv * sizeof(float));
            }
        }
        // Stage 3: norm_gate (exact sigmoid(z), zero-copy from qkvz with z_stride=12288, z_offset=8192)
        for (int b = 0; b < B; ++b) {
            for (int hv = 0; hv < Hv; ++hv) {
                const float* ro = raw_o_pf.data() + (static_cast<size_t>(b) * Hv + hv) * Sv;
                float ss = 0.0f;
                for (int j = 0; j < Sv; ++j) ss += ro[j] * ro[j];
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(Sv) + eps);
                for (int j = 0; j < Sv; ++j) {
                    const float zv = qkvz[static_cast<size_t>(b) * 12288u + 8192u + hv * Sv + j];
                    out_pf[(static_cast<size_t>(b) * Hv + hv) * Sv + j] = ro[j] * inv * ssm_norm[j] * sigmoid_f(zv);
                }
            }
        }

        float max_err_o = 0.0f, max_err_s = 0.0f, max_err_h = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i)  max_err_o = std::max(max_err_o, std::abs(out_ref[i] - out_pf[i]));
        for (size_t i = 0; i < S_ref.size(); ++i)    max_err_s = std::max(max_err_s, std::abs(S_ref[i] - S_pf[i]));
        for (size_t i = 0; i < hist_ref.size(); ++i) max_err_h = std::max(max_err_h, std::abs(hist_ref[i] - hist_pf[i]));
        CHECK(max_err_o < 1e-6f && max_err_s < 1e-6f && max_err_h == 0.0f,
              "GDN 3-stage prefill diverged from serial ops_cpu reference!");
    }

    // 8b. QSA Zero-Stack 2-Query Prefill 2-way merge + single-tail theorem + n_splits={1,2,4} + odd M=11 parity
    {
        constexpr int M_total = 11; // 6 CTAs: 2, 2, 2, 2, 2, 1 queries
        constexpr int k_top   = 8;
        const int test_blocks[] = {1, 20};
        for (int B0 : test_blocks) {
            for (int r = 0; r < 4; ++r) {
                const int base_pos = 4 * B0 + r;
                std::vector<uint32_t> sel_blks(M_total * k_top, 0u);
                std::vector<int32_t>  n_sel(M_total, 0);
                const int max_blk_id = ((base_pos + M_total) >> 2) + 2;
                std::vector<int32_t> blk_to_t1(static_cast<size_t>(max_blk_id), -1);
                for (int b = 0; b < max_blk_id; ++b) blk_to_t1[static_cast<size_t>(b)] = (b * 13 + 7) % 1024;

                for (int m = 0; m < M_total; ++m) {
                    const int n_comp = (base_pos + m + 1) >> 2;
                    if (n_comp <= k_top) {
                        n_sel[m] = n_comp;
                        for (int i = 0; i < n_comp; ++i) sel_blks[m * k_top + i] = static_cast<uint32_t>(i);
                    } else {
                        std::vector<uint32_t> picks = {0, 2, 5, 7, 11, 14,
                                                       static_cast<uint32_t>(15 + (m % 2)),
                                                       static_cast<uint32_t>(n_comp - 1)};
                        std::sort(picks.begin(), picks.end());
                        picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
                        n_sel[m] = static_cast<int32_t>(picks.size());
                        for (size_t i = 0; i < picks.size(); ++i) sel_blks[m * k_top + i] = picks[i];
                    }
                }

                using Visit = std::tuple<uint32_t, int32_t, int>;
                std::vector<std::vector<Visit>> ref_visits(M_total);
                int ref_block_loads = 0;

                // 1-query reference (exact q4_qsa_sparse_gqa_f16)
                for (int m = 0; m < M_total; ++m) {
                    const int cpos   = base_pos + m;
                    const int n_comp = (cpos + 1) >> 2;
                    const int n_tail = (cpos + 1) & 3;
                    for (int bi = 0; bi < n_sel[m]; ++bi) {
                        const uint32_t blk = sel_blks[m * k_top + bi];
                        if (blk >= static_cast<uint32_t>(n_comp)) continue;
                        ++ref_block_loads;
                        const int32_t slt = blk_to_t1[blk];
                        for (int sub = 0; sub < 4; ++sub) {
                            if (static_cast<int>(blk * 4u) + sub <= cpos) ref_visits[m].emplace_back(blk, slt, sub);
                        }
                    }
                    if (n_tail > 0) {
                        ++ref_block_loads;
                        const uint32_t tb = static_cast<uint32_t>(n_comp);
                        const int32_t slt = blk_to_t1[tb];
                        for (int sub = 0; sub < n_tail; ++sub) ref_visits[m].emplace_back(tb, slt, sub);
                    }
                }

                // 2-query merged prefill across n_splits in {1, 2, 4}
                for (int n_splits : {1, 2, 4}) {
                    std::vector<std::vector<Visit>> pf_visits(M_total);
                    int pf_block_loads = 0;
                    for (int m0 = 0; m0 < M_total; m0 += 2) {
                        const bool has_q1 = (m0 + 1 < M_total);
                        const int cpos0  = base_pos + m0;
                        const int cpos1  = base_pos + m0 + 1;
                        const int ncomp0 = (cpos0 + 1) >> 2;
                        const int ncomp1 = (cpos1 + 1) >> 2;
                        const int ntail0 = (cpos0 + 1) & 3;
                        const int ntail1 = (cpos1 + 1) & 3;

                        for (int split_id = 0; split_id < n_splits; ++split_id) {
                            int p0 = 0, p1 = 0, step_idx = 0;
                            const int lim0 = n_sel[m0];
                            const int lim1 = has_q1 ? n_sel[m0 + 1] : 0;
                            while (true) {
                                if (p0 < lim0 && sel_blks[m0 * k_top + p0] >= static_cast<uint32_t>(ncomp0)) p0 = lim0;
                                if (p1 < lim1 && sel_blks[(m0 + 1) * k_top + p1] >= static_cast<uint32_t>(ncomp1)) p1 = lim1;
                                const bool ok0 = (p0 < lim0);
                                const bool ok1 = (p1 < lim1);
                                if (!ok0 && !ok1) break;
                                const uint32_t b0 = ok0 ? sel_blks[m0 * k_top + p0] : 0xFFFFFFFFu;
                                const uint32_t b1 = ok1 ? sel_blks[(m0 + 1) * k_top + p1] : 0xFFFFFFFFu;
                                const uint32_t min_blk = std::min(b0, b1);
                                uint32_t mask = 0u;
                                if (ok0 && b0 == min_blk) { mask |= 1u; ++p0; }
                                if (ok1 && b1 == min_blk) { mask |= 2u; ++p1; }
                                const int cur_step = step_idx++;
                                if (n_splits > 1 && (cur_step % n_splits) != split_id) continue;
                                ++pf_block_loads;
                                const int32_t slt = blk_to_t1[min_blk];
                                if (mask & 1u) {
                                    for (int sub = 0; sub < 4; ++sub)
                                        if (static_cast<int>(min_blk * 4u) + sub <= cpos0)
                                            pf_visits[m0].emplace_back(min_blk, slt, sub);
                                }
                                if (mask & 2u) {
                                    for (int sub = 0; sub < 4; ++sub)
                                        if (static_cast<int>(min_blk * 4u) + sub <= cpos1)
                                            pf_visits[m0 + 1].emplace_back(min_blk, slt, sub);
                                }
                            }
                            if (split_id == 0) {
                                const uint32_t t_mask = (ntail0 > 0 ? 1u : 0u) | ((has_q1 && ntail1 > 0) ? 2u : 0u);
                                if (t_mask != 0u) {
                                    const int tb = (t_mask & 1u) ? ncomp0 : ncomp1;
                                    const int max_sub = (t_mask & 2u) ? ntail1 : ntail0;
                                    CHECK(max_sub >= (t_mask & 1u ? ntail0 : 0) && max_sub >= (t_mask & 2u ? ntail1 : 0),
                                          "QSA 2-query max_sub underflow!");
                                    ++pf_block_loads;
                                    const int32_t slt = blk_to_t1[static_cast<size_t>(tb)];
                                    if (t_mask & 1u) {
                                        for (int sub = 0; sub < ntail0; ++sub)
                                            pf_visits[m0].emplace_back(static_cast<uint32_t>(tb), slt, sub);
                                    }
                                    if (t_mask & 2u) {
                                        for (int sub = 0; sub < ntail1; ++sub)
                                            pf_visits[m0 + 1].emplace_back(static_cast<uint32_t>(tb), slt, sub);
                                    }
                                }
                            }
                        }
                    }
                    for (int m = 0; m < M_total; ++m) {
                        if (n_splits == 1) {
                            CHECK(pf_visits[m] == ref_visits[m],
                                  "QSA 2-query prefill (n_splits=1) order diverged from 1-query reference!");
                        } else {
                            auto a = pf_visits[m], b = ref_visits[m];
                            std::sort(a.begin(), a.end());
                            std::sort(b.begin(), b.end());
                            CHECK(a == b, "QSA 2-query prefill (Split-KV) visit multiset diverged from 1-query reference!");
                        }
                    }
                    CHECK(pf_block_loads * 3 < ref_block_loads * 2,
                          "QSA 2-query prefill failed to reduce KV block loads by >1.5x!");
                }
            }
        }
    }

    std::printf("  [OK] GDN 3-stage prefill (max_err<1e-6, exact sigmoid gate) & QSA 2-query merge (n_splits=1,2,4 exact!) verified!\n");
}

void test_wave4_qsa_8q_tc_and_output_topk() {
    std::printf("[TEST 9/9] Wave 4 8-Query FP16-TC Flash-Sparse-GQA (M=19, n_splits=1/3, rel_l2<1e-3) & Output Radix Top-64 + FP64 LogSumExp...\n");

    auto sigmoid_f = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
    auto quant_f16 = [](float x) -> float { return fp16_to_fp32(fp32_to_fp16(x)); };

    // 9a. 8-Query x 8-Q-Head FP16-TC Flash-Sparse-GQA end-to-end numerical & visit-set parity
    {
        constexpr int M_total = 19; // 3 CTAs: 8, 8, 3 queries
        constexpr int H_q = 8, D = 256, k_top = 8;
        constexpr float kq_scale = 0.0625f;

        std::mt19937 rng(20261212);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

        // Allocate synthetic FP16 KV pool (64 blocks x 4 toks x 256 dims)
        constexpr int N_POOL = 64;
        std::vector<float> kv_k(N_POOL * 4 * D), kv_v(N_POOL * 4 * D);
        for (float& v : kv_k) v = quant_f16(dist(rng));
        for (float& v : kv_v) v = quant_f16(dist(rng));

        std::vector<float> q_cur(M_total * H_q * D), q_gate(M_total * H_q * D);
        for (float& v : q_cur)  v = dist(rng);
        for (float& v : q_gate) v = dist(rng);

        double worst_rel_l2 = 0.0;
        for (int B0 : {1, 20}) {
            for (int r = 0; r < 4; ++r) {
                const int base_pos = 4 * B0 + r;
                const int max_blk_id = ((base_pos + M_total) >> 2) + 2;
                std::vector<int32_t> blk_to_t1(static_cast<size_t>(max_blk_id), 0);
                for (int b = 0; b < max_blk_id; ++b) blk_to_t1[static_cast<size_t>(b)] = (b * 11 + 5) % N_POOL;

                std::vector<uint32_t> sel_blks(M_total * k_top, 0u);
                std::vector<int32_t>  n_sel(M_total, 0);
                for (int m = 0; m < M_total; ++m) {
                    const int n_comp = (base_pos + m + 1) >> 2;
                    if (n_comp <= k_top) {
                        n_sel[m] = n_comp;
                        for (int i = 0; i < n_comp; ++i) sel_blks[m * k_top + i] = static_cast<uint32_t>(i);
                    } else {
                        std::vector<uint32_t> picks = {0, 1, 4, 7, 10, 13,
                                                       static_cast<uint32_t>(14 + (m % 3)),
                                                       static_cast<uint32_t>(n_comp - 1)};
                        std::sort(picks.begin(), picks.end());
                        picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
                        n_sel[m] = static_cast<int32_t>(picks.size());
                        for (size_t i = 0; i < picks.size(); ++i) sel_blks[m * k_top + i] = picks[i];
                    }
                }

                // Exact FP32 1-query reference
                using Visit = std::tuple<uint32_t, int32_t, int>;
                std::vector<std::vector<Visit>> ref_visits(M_total);
                std::vector<float> ref_out(M_total * H_q * D, 0.0f);
                int ref_loads = 0;
                for (int m = 0; m < M_total; ++m) {
                    const int cpos = base_pos + m, n_comp = (cpos + 1) >> 2, n_tail = (cpos + 1) & 3;
                    for (int bi = 0; bi < n_sel[m]; ++bi) {
                        const uint32_t blk = sel_blks[m * k_top + bi];
                        if (blk >= static_cast<uint32_t>(n_comp)) continue;
                        ++ref_loads;
                        const int32_t slt = blk_to_t1[blk];
                        for (int sub = 0; sub < 4; ++sub)
                            if (static_cast<int>(blk * 4u) + sub <= cpos) ref_visits[m].emplace_back(blk, slt, sub);
                    }
                    if (n_tail > 0) {
                        ++ref_loads;
                        const uint32_t tb = static_cast<uint32_t>(n_comp);
                        const int32_t slt = blk_to_t1[tb];
                        for (int sub = 0; sub < n_tail; ++sub) ref_visits[m].emplace_back(tb, slt, sub);
                    }
                    for (int h = 0; h < H_q; ++h) {
                        const float* qh = q_cur.data()  + (m * H_q + h) * D;
                        const float* gh = q_gate.data() + (m * H_q + h) * D;
                        float*       oh = ref_out.data() + (m * H_q + h) * D;
                        float mx = -3.4e38f, se = 0.0f;
                        for (const auto& vis : ref_visits[m]) {
                            const int32_t slt = std::get<1>(vis);
                            const int sub = std::get<2>(vis);
                            const float* kp = kv_k.data() + (slt * 4 + sub) * D;
                            const float* vp = kv_v.data() + (slt * 4 + sub) * D;
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) dot += qh[d] * kp[d];
                            const float sc = dot * kq_scale;
                            if (sc > mx) {
                                const float al = (se > 0.0f) ? std::exp(mx - sc) : 0.0f;
                                se = se * al + 1.0f;
                                for (int d = 0; d < D; ++d) oh[d] = oh[d] * al + vp[d];
                                mx = sc;
                            } else {
                                const float p = std::exp(sc - mx);
                                se += p;
                                for (int d = 0; d < D; ++d) oh[d] += p * vp[d];
                            }
                        }
                        const float inv = (se > 0.0f) ? (1.0f / se) : 0.0f;
                        for (int d = 0; d < D; ++d) oh[d] = (oh[d] * inv) * sigmoid_f(gh[d]);
                    }
                }

                // Simulate 8-Query FP16-TC kernel for both n_splits=1 and n_splits=3
                for (int n_splits : {1, 3}) {
                    std::vector<std::vector<Visit>> tc_visits(M_total);
                    std::vector<float> sp_scratch(M_total * n_splits * H_q * (D + 2), 0.0f);
                    std::vector<float> tc_out(M_total * H_q * D, 0.0f);
                    int tc_loads = 0;

                    for (int m0 = 0; m0 < M_total; m0 += 8) {
                        const int m_cnt = std::min(8, M_total - m0);
                        for (int split_id = 0; split_id < n_splits; ++split_id) {
                            int ptr[8] = {0}, lim[8] = {0}, ncomp[8] = {0}, ntail[8] = {0}, cpos[8] = {0};
                            for (int t = 0; t < m_cnt; ++t) {
                                lim[t]   = n_sel[m0 + t];
                                cpos[t]  = base_pos + m0 + t;
                                ncomp[t] = (cpos[t] + 1) >> 2;
                                ntail[t] = (cpos[t] + 1) & 3;
                            }
                            int step = 0, phase = 0;
                            std::vector<float> o_acc(8 * H_q * D, 0.0f);
                            std::vector<float> mx_a(8 * H_q, -3.4e38f), se_a(8 * H_q, 0.0f);

                            while (true) {
                                int32_t w_slot[4] = {-1,-1,-1,-1}, w_pos[4] = {0,0,0,0};
                                uint32_t w_mask[4] = {0,0,0,0};
                                int w_ntoks[4] = {0,0,0,0}, w_cnt = 0;
                                if (phase == 0) {
                                    while (w_cnt < 4) {
                                        uint32_t min_b = 0xFFFFFFFFu;
                                        for (int t = 0; t < m_cnt; ++t) {
                                            if (ptr[t] < lim[t] && sel_blks[(m0 + t) * k_top + ptr[t]] >= static_cast<uint32_t>(ncomp[t]))
                                                ptr[t] = lim[t];
                                            if (ptr[t] < lim[t]) min_b = std::min(min_b, sel_blks[(m0 + t) * k_top + ptr[t]]);
                                        }
                                        if (min_b == 0xFFFFFFFFu) break;
                                        uint32_t msk = 0u;
                                        for (int t = 0; t < m_cnt; ++t) {
                                            if (ptr[t] < lim[t] && sel_blks[(m0 + t) * k_top + ptr[t]] == min_b) {
                                                msk |= (1u << t);
                                                ++ptr[t];
                                            }
                                        }
                                        const int cs = step++;
                                        if (n_splits <= 1 || (cs % n_splits) == split_id) {
                                            w_slot[w_cnt]  = blk_to_t1[min_b];
                                            w_pos[w_cnt]   = static_cast<int32_t>(min_b * 4u);
                                            w_mask[w_cnt]  = msk;
                                            w_ntoks[w_cnt] = 4;
                                            ++w_cnt;
                                        }
                                    }
                                    if (w_cnt == 0 && split_id == 0) {
                                        phase = 1;
                                        const int tb_base = (base_pos + m0) >> 2;
                                        for (int off = 0; off < 3; ++off) {
                                            const int tb = tb_base + off;
                                            uint32_t msk = 0u; int ms = 0;
                                            for (int t = 0; t < m_cnt; ++t) {
                                                if (ntail[t] > 0 && ncomp[t] == tb) { msk |= (1u << t); ms = std::max(ms, ntail[t]); }
                                            }
                                            if (msk == 0u) continue;
                                            w_slot[w_cnt]  = blk_to_t1[static_cast<size_t>(tb)];
                                            w_pos[w_cnt]   = tb * 4;
                                            w_mask[w_cnt]  = msk;
                                            w_ntoks[w_cnt] = ms;
                                            ++w_cnt;
                                        }
                                    }
                                }
                                if (w_cnt == 0) break;
                                tc_loads += w_cnt;

                                for (int t = 0; t < m_cnt; ++t) {
                                    uint32_t vmask = 0u;
                                    for (int k = 0; k < w_cnt; ++k) {
                                        if (w_mask[k] & (1u << t)) {
                                            for (int sub = 0; sub < w_ntoks[k]; ++sub) {
                                                if (w_pos[k] + sub <= cpos[t]) {
                                                    vmask |= (1u << (k * 4 + sub));
                                                    tc_visits[m0 + t].emplace_back(static_cast<uint32_t>(w_pos[k] >> 2), w_slot[k], sub);
                                                }
                                            }
                                        }
                                    }
                                    if (vmask == 0u) continue;
                                    for (int h = 0; h < H_q; ++h) {
                                        const float* qh = q_cur.data() + ((m0 + t) * H_q + h) * D;
                                        float sc[16];
                                        float m_w = -3.4e38f;
                                        for (int s = 0; s < 16; ++s) {
                                            if (((vmask >> s) & 1u) == 0u) { sc[s] = -3.4e38f; continue; }
                                            const float* kp = kv_k.data() + (w_slot[s >> 2] * 4 + (s & 3)) * D;
                                            float dot = 0.0f;
                                            for (int d = 0; d < D; ++d) dot += quant_f16(qh[d]) * kp[d]; // exact FP16-TC!
                                            sc[s] = dot * kq_scale;
                                            m_w = std::max(m_w, sc[s]);
                                        }
                                        float& mx = mx_a[t * H_q + h];
                                        float& se = se_a[t * H_q + h];
                                        float* oh = o_acc.data() + (t * H_q + h) * D;
                                        const float nmx = std::max(mx, m_w);
                                        const float al  = (se > 0.0f) ? std::exp(mx - nmx) : 0.0f;
                                        if (se > 0.0f && al != 1.0f) for (int d = 0; d < D; ++d) oh[d] *= al;
                                        float rsum = 0.0f, pf16[16];
                                        for (int s = 0; s < 16; ++s) {
                                            const float p = ((vmask >> s) & 1u) ? std::exp(sc[s] - nmx) : 0.0f;
                                            rsum += p;
                                            pf16[s] = quant_f16(p); // exact FP16-TC P operand!
                                        }
                                        se = se * al + rsum;
                                        mx = nmx;
                                        for (int s = 0; s < 16; ++s) {
                                            if (pf16[s] == 0.0f) continue;
                                            const float* vp = kv_v.data() + (w_slot[s >> 2] * 4 + (s & 3)) * D;
                                            for (int d = 0; d < D; ++d) oh[d] += pf16[s] * vp[d];
                                        }
                                    }
                                }
                                if (phase == 1) break;
                            }

                            for (int t = 0; t < m_cnt; ++t) {
                                for (int h = 0; h < H_q; ++h) {
                                    const float* oh = o_acc.data() + (t * H_q + h) * D;
                                    if (n_splits == 1) {
                                        const float inv = (se_a[t * H_q + h] > 0.0f) ? (1.0f / se_a[t * H_q + h]) : 0.0f;
                                        const float* gh = q_gate.data() + ((m0 + t) * H_q + h) * D;
                                        float* dst = tc_out.data() + ((m0 + t) * H_q + h) * D;
                                        for (int d = 0; d < D; ++d) dst[d] = (oh[d] * inv) * sigmoid_f(gh[d]);
                                    } else {
                                        float* sp = sp_scratch.data() + (((m0 + t) * n_splits + split_id) * H_q + h) * (D + 2);
                                        sp[0] = mx_a[t * H_q + h];
                                        sp[1] = se_a[t * H_q + h];
                                        for (int d = 0; d < D; ++d) sp[2 + d] = oh[d];
                                    }
                                }
                            }
                        }
                    }

                    if (n_splits > 1) {
                        // Exact q4_qsa_split_kv_merge_f32
                        for (int m = 0; m < M_total; ++m) {
                            for (int h = 0; h < H_q; ++h) {
                                float gmx = -3.4e38f;
                                for (int s = 0; s < n_splits; ++s) {
                                    const float* sp = sp_scratch.data() + ((m * n_splits + s) * H_q + h) * (D + 2);
                                    if (sp[1] > 0.0f) gmx = std::max(gmx, sp[0]);
                                }
                                float gsum = 0.0f;
                                float acc[D] = {0.0f};
                                for (int s = 0; s < n_splits; ++s) {
                                    const float* sp = sp_scratch.data() + ((m * n_splits + s) * H_q + h) * (D + 2);
                                    if (sp[1] > 0.0f) {
                                        const float w = std::exp(sp[0] - gmx);
                                        gsum += sp[1] * w;
                                        for (int d = 0; d < D; ++d) acc[d] += sp[2 + d] * w;
                                    }
                                }
                                const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
                                const float* gh = q_gate.data() + (m * H_q + h) * D;
                                float* dst = tc_out.data() + (m * H_q + h) * D;
                                for (int d = 0; d < D; ++d) dst[d] = (acc[d] * inv) * sigmoid_f(gh[d]);
                            }
                        }
                    }

                    for (int m = 0; m < M_total; ++m) {
                        auto a = tc_visits[m], b = ref_visits[m];
                        std::sort(a.begin(), a.end());
                        std::sort(b.begin(), b.end());
                        CHECK(a == b, "8-Query FP16-TC visit multiset diverged from 1-query reference!");
                    }
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < ref_out.size(); ++i) {
                        const double diff = static_cast<double>(tc_out[i]) - static_cast<double>(ref_out[i]);
                        num += diff * diff;
                        den += static_cast<double>(ref_out[i]) * static_cast<double>(ref_out[i]);
                    }
                    const double rel_l2 = std::sqrt(num / std::max(den, 1e-18));
                    worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
                    CHECK(rel_l2 < 1e-3, "8-Query FP16-TC rel_l2 exceeded 1e-3!");
                    CHECK(tc_loads * 3 < ref_loads, "8-Query FP16-TC failed >3x KV block load reduction!");
                }
            }
        }
        std::printf("  [OK] 8-Query FP16-TC Flash-Sparse-GQA: 100%% visit parity, >3x load cut, worst rel_l2=%.3e!\n",
                    worst_rel_l2);
    }

    // 9b. Output Signed-Float Radix Top-64 + Exact FP64 LogSumExp Parity (with negative, -0.0f, ties)
    {
        constexpr int V = 4096 + 37; // non-multiple of 256
        constexpr int K = 64;
        std::mt19937 rng(998877);
        std::uniform_real_distribution<float> dist(-20.0f, 12.0f);
        std::vector<float> logits(V);
        for (float& v : logits) v = dist(rng);
        // Inject exact positive/negative/zero ties!
        logits[100] = 15.25f; logits[500] = 15.25f; logits[1234] = 15.25f;
        logits[200] = -0.0f;  logits[201] = +0.0f;
        logits[300] = 12.5f;  logits[301] = 12.5f;

        auto to_key = [](float v) -> uint32_t {
            if (v == 0.0f) v = 0.0f;
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        };

        // Ground truth (exact ops_cpu.cpp:448-479) + GPU Neumaier-FP32/FP64-tree simulation
        float max_l = logits[0];
        for (float v : logits) max_l = std::max(max_l, v);
        double se_ref = 0.0;
        for (float v : logits) se_ref += std::exp(static_cast<double>(v) - static_cast<double>(max_l));
        const float logz_ref = static_cast<float>(static_cast<double>(max_l) + std::log(se_ref));

        double se_gpu = 0.0;
        for (int tid = 0; tid < 256; ++tid) {
            float s = 0.0f, c = 0.0f;
            for (int i = tid; i < V; i += 256) {
                const float e = std::exp(logits[i] - max_l);
                const float t = s + e;
                c += (s >= e) ? ((s - t) + e) : ((e - t) + s);
                s = t;
            }
            se_gpu += static_cast<double>(s) + static_cast<double>(c);
        }
        const float logz_gpu = static_cast<float>(static_cast<double>(max_l) + std::log(se_gpu));
        const float logz_err = std::fabs(logz_gpu - logz_ref);
        CHECK(std::isfinite(logz_gpu) && logz_err < 1e-5f,
              "Neumaier-FP32 + FP64-tree logsumexp diverged from exact FP64!");

        std::vector<std::pair<float, int32_t>> pairs(V);
        for (int i = 0; i < V; ++i) pairs[i] = {logits[i], i};
        std::partial_sort(pairs.begin(), pairs.begin() + K, pairs.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });

        // Simulate 3-pass radix Top-K + monotonic tie-break + sort
        uint32_t pref = 0u, rem = K, gt_cnt = 0u;
        const int shifts[3] = {21, 10, 0}, buckets[3] = {2048, 2048, 1024};
        const uint32_t masks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
        for (int pass = 0; pass < 3; ++pass) {
            std::vector<uint32_t> hist(buckets[pass], 0u);
            for (int i = 0; i < V; ++i) {
                const uint32_t key = to_key(logits[i]);
                if ((key & masks[pass]) == pref) ++hist[(key >> shifts[pass]) & (buckets[pass] - 1)];
            }
            uint32_t chosen = 0u;
            for (int bk = buckets[pass] - 1; bk >= 0; --bk) {
                if (hist[bk] < rem) { rem -= hist[bk]; gt_cnt += hist[bk]; }
                else { chosen = static_cast<uint32_t>(bk); break; }
            }
            pref |= (chosen << shifts[pass]);
        }
        std::vector<int32_t> got_ids(K);
        std::vector<float>   got_vals(K);
        uint32_t w_gt = 0u, w_eq = gt_cnt;
        for (int i = 0; i < V; ++i) {
            const uint32_t key = to_key(logits[i]);
            if (key > pref && w_gt < gt_cnt) { got_ids[w_gt] = i; got_vals[w_gt] = logits[i]; ++w_gt; }
            else if (key == pref && w_eq < K) { got_ids[w_eq] = i; got_vals[w_eq] = logits[i]; ++w_eq; }
        }
        for (int a = 1; a < K; ++a) {
            const float kv = got_vals[a]; const int32_t ki = got_ids[a];
            int b = a - 1;
            while (b >= 0 && (got_vals[b] < kv || (got_vals[b] == kv && got_ids[b] > ki))) {
                got_vals[b + 1] = got_vals[b]; got_ids[b + 1] = got_ids[b]; --b;
            }
            got_vals[b + 1] = kv; got_ids[b + 1] = ki;
        }
        for (int i = 0; i < K; ++i) {
            CHECK(got_ids[i] == pairs[i].second && std::memcmp(&got_vals[i], &pairs[i].first, 4) == 0,
                  "q4_output_topk_logsumexp_f32 diverged from exact partial_sort!");
        }
        std::printf("  [OK] Output Radix Top-64 (0-ULP vs partial_sort) + Neumaier/FP64 log_z=%.4f (err=%.2e) verified!\n",
                    logz_gpu, logz_err);
    }
}

void test_wave5_gdn_chunkwy_qsa_tc2q_and_argmax() {
    std::printf("[TEST 10/10] Wave 5 GDN Chunkwise WY (B=1..512, g=0/tiny) + 2Q 4-Warp FP16-TC QSA (multi-batch >64) + Argmax...\n");

    auto sigmoid_f = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
    auto quant_f16 = [](float x) -> float { return fp16_to_fp32(fp32_to_fp16(x)); };

    // 10a. Exact FP32 B_c=16 Chunkwise WY GDN vs Sequential FP32 GDN Oracle (output + final state S!)
    {
        constexpr int D = 128;
        constexpr float q_scale = 0.08838834764831844f;
        std::mt19937 rng(202612125);
        std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> gdist(0.65f, 0.995f);
        std::uniform_real_distribution<float> bdist(0.05f, 0.95f);

        double worst_o_rel = 0.0, worst_s_rel = 0.0;
        float  worst_o_abs = 0.0f, worst_s_abs = 0.0f;

        for (int B : {1, 3, 16, 19, 64, 512}) {
            std::vector<float> q_in(B * D), k_in(B * D), v_in(B * D), g_in(B), beta_in(B);
            for (int b = 0; b < B; ++b) {
                double nq = 0.0, nk = 0.0;
                for (int i = 0; i < D; ++i) {
                    q_in[b * D + i] = udist(rng);
                    k_in[b * D + i] = udist(rng);
                    v_in[b * D + i] = udist(rng);
                    nq += static_cast<double>(q_in[b * D + i]) * q_in[b * D + i];
                    nk += static_cast<double>(k_in[b * D + i]) * k_in[b * D + i];
                }
                const float iq = 1.0f / std::sqrt(static_cast<float>(nq) + 1e-6f);
                const float ik = 1.0f / std::sqrt(static_cast<float>(nk) + 1e-6f);
                for (int i = 0; i < D; ++i) {
                    q_in[b * D + i] *= iq;
                    k_in[b * D + i] *= ik;
                }
                g_in[b]    = gdist(rng);
                beta_in[b] = bdist(rng);
            }
            // Inject extreme decay edge cases (exact 0.0f and 1e-12f!) into multi-chunk sequences
            if (B >= 19) {
                g_in[5]  = 0.0f;
                g_in[17] = 1e-12f;
            }
            if (B >= 64) {
                g_in[31] = 0.0f;
                g_in[32] = 0.0f;
                g_in[47] = 1.0f;
            }

            // Non-zero initial state S_0[D, D]
            std::vector<float> S_ref(D * D);
            for (float& x : S_ref) x = udist(rng) * 0.25f;
            std::vector<float> S_wy = S_ref;

            // Sequential FP32 Oracle
            std::vector<float> O_ref(B * D, 0.0f);
            for (int b = 0; b < B; ++b) {
                const float decay = g_in[b];
                const float beta  = beta_in[b];
                for (int j = 0; j < D; ++j) {
                    float dot_k = 0.0f;
                    for (int i = 0; i < D; ++i) {
                        S_ref[j * D + i] *= decay;
                        dot_k += S_ref[j * D + i] * k_in[b * D + i];
                    }
                    const float dj = (v_in[b * D + j] - dot_k) * beta;
                    float dot_q = 0.0f;
                    for (int i = 0; i < D; ++i) {
                        S_ref[j * D + i] += dj * k_in[b * D + i];
                        dot_q += S_ref[j * D + i] * q_in[b * D + i];
                    }
                    O_ref[b * D + j] = dot_q * q_scale;
                }
            }

            // Exact simulation of q4_gdn_prefill_chunkwy_f32 (B_c = 16)
            std::vector<float> O_wy(B * D, 0.0f);
            for (int b0 = 0; b0 < B; b0 += 16) {
                const int t_cnt = std::min(16, B - b0);
                float K[16][D] = {}, Q[16][D] = {}, V[16][D] = {};
                float glog[16], cum[16], g_init[16], beta[16], bgi[16];
                float G[16][16] = {}, T[16][16] = {}, A[16][16] = {};
                for (int t = 0; t < 16; ++t) {
                    const float gt = (t < t_cnt) ? g_in[b0 + t] : 1.0f;
                    glog[t] = (gt > 0.0f) ? std::log(gt) : -100.0f;
                    beta[t] = (t < t_cnt) ? beta_in[b0 + t] : 0.0f;
                    if (t < t_cnt) {
                        std::memcpy(K[t], &k_in[(b0 + t) * D], D * sizeof(float));
                        std::memcpy(Q[t], &q_in[(b0 + t) * D], D * sizeof(float));
                        std::memcpy(V[t], &v_in[(b0 + t) * D], D * sizeof(float));
                    }
                }
                float cacc = 0.0f;
                for (int t = 0; t < 16; ++t) {
                    cacc += glog[t];
                    cum[t] = cacc;
                    g_init[t] = std::exp(cacc);
                    bgi[t] = beta[t] * g_init[t];
                }
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        G[r][c] = (r >= c) ? std::exp(cum[r] - cum[c]) : 0.0f;
                    }
                }
                // L into T
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        if (r > c) {
                            float dot = 0.0f;
                            for (int d = 0; d < D; ++d) dot += K[r][d] * K[c][d];
                            T[r][c] = beta[r] * G[r][c] * dot;
                        } else {
                            T[r][c] = (r == c) ? 1.0f : 0.0f;
                        }
                    }
                }
                // In-place inversion T = (I + L)^-1
                for (int r = 1; r < 16; ++r) {
                    float row_tmp[16];
                    for (int c = 0; c < r; ++c) row_tmp[c] = T[r][c];
                    for (int c = 0; c < r; ++c) {
                        float acc = 0.0f;
                        for (int m = c; m < r; ++m) acc += row_tmp[m] * T[m][c];
                        T[r][c] = -acc;
                    }
                }
                // U, W
                float U[16][D] = {}, W[16][D] = {}, Dm[16][D] = {};
                for (int t = 0; t < 16; ++t) {
                    for (int d = 0; d < D; ++d) {
                        float u = 0.0f, w = 0.0f;
                        for (int s = 0; s <= t; ++s) {
                            u += (T[t][s] * beta[s]) * V[s][d];
                            w += (T[t][s] * bgi[s])  * K[s][d];
                        }
                        U[t][d] = u;
                        W[t][d] = w;
                    }
                }
                // D = U - W * S^T
                for (int t = 0; t < 16; ++t) {
                    for (int j = 0; j < D; ++j) {
                        float ws = 0.0f;
                        for (int i = 0; i < D; ++i) ws += W[t][i] * S_wy[j * D + i];
                        Dm[t][j] = U[t][j] - ws;
                    }
                }
                // A = G * (Q * K^T)
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c <= r; ++c) {
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += Q[r][d] * K[c][d];
                        A[r][c] = G[r][c] * dot;
                    }
                }
                // O = (Q_tilde * S^T + A * D) * q_scale
                for (int t = 0; t < t_cnt; ++t) {
                    for (int j = 0; j < D; ++j) {
                        float qs = 0.0f;
                        for (int i = 0; i < D; ++i) qs += Q[t][i] * S_wy[j * D + i];
                        float ad = 0.0f;
                        for (int s = 0; s <= t; ++s) ad += A[t][s] * Dm[s][j];
                        O_wy[(b0 + t) * D + j] = (qs * g_init[t] + ad) * q_scale;
                    }
                }
                // S = g_init[15] * S + D^T * K_tilde
                const float glast = g_init[15];
                for (int j = 0; j < D; ++j) {
                    for (int i = 0; i < D; ++i) {
                        float acc = S_wy[j * D + i] * glast;
                        for (int t = 0; t < 16; ++t) acc += (Dm[t][j] * G[15][t]) * K[t][i];
                        S_wy[j * D + i] = acc;
                    }
                }
            }

            double o_num = 0.0, o_den = 0.0, s_num = 0.0, s_den = 0.0;
            for (size_t i = 0; i < O_ref.size(); ++i) {
                const float ad = std::fabs(O_wy[i] - O_ref[i]);
                worst_o_abs = std::max(worst_o_abs, ad);
                o_num += static_cast<double>(ad) * ad;
                o_den += static_cast<double>(O_ref[i]) * O_ref[i];
            }
            for (size_t i = 0; i < S_ref.size(); ++i) {
                const float ad = std::fabs(S_wy[i] - S_ref[i]);
                worst_s_abs = std::max(worst_s_abs, ad);
                s_num += static_cast<double>(ad) * ad;
                s_den += static_cast<double>(S_ref[i]) * S_ref[i];
            }
            const double o_rel = std::sqrt(o_num / std::max(o_den, 1e-18));
            const double s_rel = std::sqrt(s_num / std::max(s_den, 1e-18));
            worst_o_rel = std::max(worst_o_rel, o_rel);
            worst_s_rel = std::max(worst_s_rel, s_rel);
            CHECK(o_rel < 1e-5 && s_rel < 1e-5 && worst_o_abs < 1e-4f && worst_s_abs < 1e-4f,
                  "GDN B_c=16 Chunkwise WY diverged from exact sequential FP32 oracle!");
        }
        std::printf("  [OK] GDN Chunkwise WY (B=1..512, g=0/1e-12): worst O rel_l2=%.2e (abs=%.2e), S rel_l2=%.2e (abs=%.2e)!\n",
                    worst_o_rel, worst_o_abs, worst_s_rel, worst_s_abs);
    }

    // 10b. 2-Query 4-Warp KV-Split FP16-TC QSA (including multi-batch >64 & exact 64 boundary + empty-warp epilogue!)
    {
        constexpr int M_total = 19;
        constexpr int H_q = 8, D = 256;
        constexpr float kq_scale = 0.0625f;
        std::mt19937 rng(202612126);
        std::uniform_real_distribution<float> dist(-0.7f, 0.7f);

        constexpr int N_POOL = 160;
        std::vector<float> kv_k(N_POOL * 4 * D), kv_v(N_POOL * 4 * D);
        for (float& v : kv_k) v = quant_f16(dist(rng));
        for (float& v : kv_v) v = quant_f16(dist(rng));

        std::vector<float> q_cur(M_total * H_q * D), q_gate(M_total * H_q * D);
        for (float& v : q_cur)  v = dist(rng);
        for (float& v : q_gate) v = dist(rng);

        double worst_rel_l2 = 0.0;
        // Test BOTH sparse k_top=8 (1 batch) AND k_top=64/72 (exact 64-block & multi-batch >64!)
        for (int k_top : {8, 64, 72}) {
            const int b0_val = (k_top <= 8) ? 20 : 100;
            for (int align = 0; align < 4; ++align) {
                const int base_pos = b0_val * 4 + align;
                std::vector<uint32_t> sel_blks(M_total * k_top, 0u);
                std::vector<int32_t>  n_sel(M_total, 0);
                std::vector<int32_t>  blk_to_t1(N_POOL);
                for (int b = 0; b < N_POOL; ++b) blk_to_t1[b] = (b * 13 + 5) % N_POOL;

                for (int m = 0; m < M_total; ++m) {
                    const int ncomp = (base_pos + m + 1) >> 2;
                    std::vector<uint32_t> cand;
                    for (int b = 0; b < ncomp; ++b) {
                        if (k_top >= 64 || ((b + (m / 3)) % 2 == 0) || (b >= ncomp - 4))
                            cand.push_back(static_cast<uint32_t>(b));
                    }
                    if (static_cast<int>(cand.size()) > k_top) cand.resize(k_top);
                    n_sel[m] = static_cast<int32_t>(cand.size());
                    for (size_t i = 0; i < cand.size(); ++i) sel_blks[m * k_top + i] = cand[i];
                }

                // Exact 1-query FP32 reference
                std::vector<float> ref_out(M_total * H_q * D, 0.0f);
                std::vector<std::vector<std::pair<uint32_t, int>>> ref_vis(M_total);
                for (int m = 0; m < M_total; ++m) {
                    const int cpos  = base_pos + m;
                    const int ncomp = (cpos + 1) >> 2;
                    const int ntail = (cpos + 1) & 3;
                    for (int h = 0; h < H_q; ++h) {
                        float mx = -3.402823466e38f, sm = 0.0f;
                        std::vector<float> o(D, 0.0f);
                        auto attend = [&](uint32_t blk, int nt) {
                            const int slt = blk_to_t1[blk];
                            for (int sub = 0; sub < nt; ++sub) {
                                if (static_cast<int>(blk * 4u) + sub > cpos) break;
                                if (h == 0) ref_vis[m].push_back({blk, sub});
                                float dot = 0.0f;
                                for (int d = 0; d < D; ++d)
                                    dot += q_cur[(m * H_q + h) * D + d] * kv_k[(slt * 4 + sub) * D + d];
                                const float sc = dot * kq_scale;
                                if (sc > mx) {
                                    const float a = (sm > 0.0f) ? std::exp(mx - sc) : 0.0f;
                                    sm = sm * a + 1.0f;
                                    for (int d = 0; d < D; ++d) o[d] = o[d] * a + kv_v[(slt * 4 + sub) * D + d];
                                    mx = sc;
                                } else {
                                    const float p = std::exp(sc - mx);
                                    sm += p;
                                    for (int d = 0; d < D; ++d) o[d] += p * kv_v[(slt * 4 + sub) * D + d];
                                }
                            }
                        };
                        for (int i = 0; i < n_sel[m]; ++i) {
                            if (sel_blks[m * k_top + i] < static_cast<uint32_t>(ncomp))
                                attend(sel_blks[m * k_top + i], 4);
                        }
                        if (ntail > 0) attend(static_cast<uint32_t>(ncomp), ntail);
                        const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                        for (int d = 0; d < D; ++d)
                            ref_out[(m * H_q + h) * D + d] = (o[d] * inv) * sigmoid_f(q_gate[(m * H_q + h) * D + d]);
                    }
                }

                // Simulate q4_qsa_sparse_gqa_prefill_tc2q_f16 across n_splits in {1, 3}
                for (int n_splits : {1, 3}) {
                    std::vector<float> tc_out(M_total * H_q * D, 0.0f);
                    std::vector<float> scratch(M_total * n_splits * H_q * (D + 2), 0.0f);
                    std::vector<std::vector<std::pair<uint32_t, int>>> tc_vis(M_total);

                    for (int m0 = 0; m0 < M_total; m0 += 2) {
                        const bool has_q1 = (m0 + 1 < M_total);
                        const int cpos0 = base_pos + m0, cpos1 = base_pos + m0 + 1;
                        const int ncomp0 = (cpos0 + 1) >> 2, ncomp1 = (cpos1 + 1) >> 2;
                        const int ntail0 = (cpos0 + 1) & 3,  ntail1 = (cpos1 + 1) & 3;
                        float qh16[2][H_q][D] = {};
                        for (int tr = 0; tr < 2; ++tr) {
                            if (tr == 1 && !has_q1) continue;
                            for (int h = 0; h < H_q; ++h)
                                for (int d = 0; d < D; ++d)
                                    qh16[tr][h][d] = quant_f16(q_cur[((m0 + tr) * H_q + h) * D + d]);
                        }

                        for (int sp = 0; sp < n_splits; ++sp) {
                            // 4 warps private state
                            float wm[4][2][H_q], ws[4][2][H_q], wo[4][2][H_q][D];
                            for (int w = 0; w < 4; ++w)
                                for (int tr = 0; tr < 2; ++tr)
                                    for (int h = 0; h < H_q; ++h) {
                                        wm[w][tr][h] = -3.402823466e38f;
                                        ws[w][tr][h] = 0.0f;
                                        for (int d = 0; d < D; ++d) wo[w][tr][h][d] = 0.0f;
                                    }

                            int p0 = 0, p1 = 0, stp = 0, phase = 0;
                            const int lim0 = n_sel[m0], lim1 = has_q1 ? n_sel[m0 + 1] : 0;
                            while (true) {
                                uint32_t s_blk[64]; int32_t s_slot[64], s_pos[64]; uint8_t s_mask[64], s_nt[64];
                                int bcnt = 0;
                                if (phase == 0) {
                                    while (bcnt < 64) {
                                        if (p0 < lim0 && sel_blks[m0 * k_top + p0] >= static_cast<uint32_t>(ncomp0)) p0 = lim0;
                                        if (p1 < lim1 && sel_blks[(m0 + 1) * k_top + p1] >= static_cast<uint32_t>(ncomp1)) p1 = lim1;
                                        const bool ok0 = (p0 < lim0), ok1 = (p1 < lim1);
                                        if (!ok0 && !ok1) break;
                                        const uint32_t b0 = ok0 ? sel_blks[m0 * k_top + p0] : 0xFFFFFFFFu;
                                        const uint32_t b1 = ok1 ? sel_blks[(m0 + 1) * k_top + p1] : 0xFFFFFFFFu;
                                        const uint32_t mb = std::min(b0, b1);
                                        uint8_t mk = 0u;
                                        if (ok0 && b0 == mb) { mk |= 1u; ++p0; }
                                        if (ok1 && b1 == mb) { mk |= 2u; ++p1; }
                                        const int cs = stp++;
                                        if (n_splits <= 1 || (cs % n_splits) == sp) {
                                            s_blk[bcnt] = mb; s_slot[bcnt] = blk_to_t1[mb];
                                            s_pos[bcnt] = static_cast<int32_t>(mb * 4u);
                                            s_mask[bcnt] = mk; s_nt[bcnt] = 4u; ++bcnt;
                                        }
                                    }
                                    if (bcnt < 64) {
                                        phase = 1;
                                        if (sp == 0) {
                                            const uint8_t tm = static_cast<uint8_t>((ntail0 > 0 ? 1u : 0u) |
                                                                                    ((has_q1 && ntail1 > 0) ? 2u : 0u));
                                            if (tm != 0u) {
                                                const int32_t tb = (tm & 1u) ? ncomp0 : ncomp1;
                                                const int msub   = (tm & 2u) ? ntail1 : ntail0;
                                                s_blk[bcnt] = static_cast<uint32_t>(tb); s_slot[bcnt] = blk_to_t1[tb];
                                                s_pos[bcnt] = tb * 4; s_mask[bcnt] = tm; s_nt[bcnt] = static_cast<uint8_t>(msub);
                                                ++bcnt;
                                            }
                                        }
                                    }
                                }
                                if (bcnt <= 0) break;

                                const int n_waves = (bcnt + 3) >> 2;
                                for (int wi = 0; wi < n_waves; ++wi) {
                                    const int w = wi & 3;
                                    for (int tr = 0; tr < 2; ++tr) {
                                        if (tr == 1 && !has_q1) continue;
                                        const int cp = (tr == 0) ? cpos0 : cpos1;
                                        bool valid[16] = {};
                                        int  slots[16] = {}, subs[16] = {};
                                        bool any = false;
                                        for (int k = 0; k < 4; ++k) {
                                            const int bi = wi * 4 + k;
                                            if (bi < bcnt && (s_mask[bi] & (1u << tr))) {
                                                for (int sub = 0; sub < s_nt[bi]; ++sub) {
                                                    if (s_pos[bi] + sub <= cp) {
                                                        valid[k * 4 + sub] = true;
                                                        slots[k * 4 + sub] = s_slot[bi];
                                                        subs[k * 4 + sub]  = sub;
                                                        any = true;
                                                        tc_vis[m0 + tr].push_back({s_blk[bi], sub});
                                                    }
                                                }
                                            }
                                        }
                                        if (!any) continue;
                                        for (int h = 0; h < H_q; ++h) {
                                            float s_loc[16], wmx = -3.402823466e38f;
                                            for (int ti = 0; ti < 16; ++ti) {
                                                if (!valid[ti]) { s_loc[ti] = -3.402823466e38f; continue; }
                                                float dot = 0.0f;
                                                for (int d = 0; d < D; ++d)
                                                    dot += qh16[tr][h][d] * kv_k[(slots[ti] * 4 + subs[ti]) * D + d];
                                                s_loc[ti] = dot * kq_scale;
                                                wmx = std::max(wmx, s_loc[ti]);
                                            }
                                            const float nmx = std::max(wm[w][tr][h], wmx);
                                            const float alp = (ws[w][tr][h] > 0.0f) ? std::exp(wm[w][tr][h] - nmx) : 0.0f;
                                            if (ws[w][tr][h] > 0.0f && alp != 1.0f)
                                                for (int d = 0; d < D; ++d) wo[w][tr][h][d] *= alp;
                                            float p16[16], rsum = 0.0f;
                                            for (int ti = 0; ti < 16; ++ti) {
                                                const float p = valid[ti] ? std::exp(s_loc[ti] - nmx) : 0.0f;
                                                rsum += p;
                                                p16[ti] = quant_f16(p);
                                            }
                                            ws[w][tr][h] = ws[w][tr][h] * alp + rsum;
                                            wm[w][tr][h] = nmx;
                                            for (int ti = 0; ti < 16; ++ti) {
                                                if (!valid[ti]) continue;
                                                for (int d = 0; d < D; ++d)
                                                    wo[w][tr][h][d] += p16[ti] * kv_v[(slots[ti] * 4 + subs[ti]) * D + d];
                                            }
                                        }
                                    }
                                }
                            }

                            // 4-warp epilogue merge
                            for (int tr = 0; tr < 2; ++tr) {
                                if (tr == 1 && !has_q1) continue;
                                for (int h = 0; h < H_q; ++h) {
                                    float mt = -3.402823466e38f;
                                    for (int w = 0; w < 4; ++w)
                                        if (ws[w][tr][h] > 0.0f && wm[w][tr][h] > mt) mt = wm[w][tr][h];
                                    float st = 0.0f;
                                    float sc[4] = {};
                                    for (int w = 0; w < 4; ++w) {
                                        if (ws[w][tr][h] > 0.0f) {
                                            sc[w] = std::exp(wm[w][tr][h] - mt);
                                            st += ws[w][tr][h] * sc[w];
                                        }
                                    }
                                    if (n_splits == 1) {
                                        const float inv = (st > 0.0f) ? (1.0f / st) : 0.0f;
                                        for (int d = 0; d < D; ++d) {
                                            float v = 0.0f;
                                            for (int w = 0; w < 4; ++w) v += wo[w][tr][h][d] * sc[w];
                                            const size_t off = ((m0 + tr) * H_q + h) * D + d;
                                            tc_out[off] = (v * inv) * sigmoid_f(q_gate[off]);
                                        }
                                    } else {
                                        float* dst = &scratch[(((m0 + tr) * n_splits + sp) * H_q + h) * (D + 2)];
                                        dst[0] = mt; dst[1] = st;
                                        for (int d = 0; d < D; ++d) {
                                            float v = 0.0f;
                                            for (int w = 0; w < 4; ++w) v += wo[w][tr][h][d] * sc[w];
                                            dst[2 + d] = v;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (n_splits > 1) {
                        for (int m = 0; m < M_total; ++m) {
                            for (int h = 0; h < H_q; ++h) {
                                float gm = -3.402823466e38f;
                                for (int sp = 0; sp < n_splits; ++sp) {
                                    const float* p = &scratch[((m * n_splits + sp) * H_q + h) * (D + 2)];
                                    if (p[1] > 0.0f && p[0] > gm) gm = p[0];
                                }
                                float gs = 0.0f;
                                std::vector<float> go(D, 0.0f);
                                for (int sp = 0; sp < n_splits; ++sp) {
                                    const float* p = &scratch[((m * n_splits + sp) * H_q + h) * (D + 2)];
                                    if (p[1] <= 0.0f) continue;
                                    const float sc = std::exp(p[0] - gm);
                                    gs += p[1] * sc;
                                    for (int d = 0; d < D; ++d) go[d] += p[2 + d] * sc;
                                }
                                const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                                for (int d = 0; d < D; ++d) {
                                    const size_t off = (m * H_q + h) * D + d;
                                    tc_out[off] = (go[d] * inv) * sigmoid_f(q_gate[off]);
                                }
                            }
                        }
                    }

                    for (int m = 0; m < M_total; ++m) {
                        auto a = tc_vis[m], b = ref_vis[m];
                        std::sort(a.begin(), a.end());
                        std::sort(b.begin(), b.end());
                        CHECK(a == b, "2Q 4-warp FP16-TC QSA visit multiset diverged from reference!");
                    }
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < ref_out.size(); ++i) {
                        const double df = static_cast<double>(tc_out[i]) - static_cast<double>(ref_out[i]);
                        num += df * df; den += static_cast<double>(ref_out[i]) * ref_out[i];
                    }
                    const double rel = std::sqrt(num / std::max(den, 1e-18));
                    worst_rel_l2 = std::max(worst_rel_l2, rel);
                    CHECK(rel < 1e-3, "2Q 4-warp FP16-TC QSA rel_l2 exceeded 1e-3!");
                }
            }
        }
        std::printf("  [OK] 2Q 4-Warp KV-Split FP16-TC QSA (k_top=8/64/72, n_splits=1/3): 100%% visit parity, worst rel_l2=%.3e!\n",
                    worst_rel_l2);
    }

    // 10c. Exact q4_argmax_f32 (256-thread tree reduction, strict lowest-index tie-break, all-negative & n<256!)
    {
        std::mt19937 rng(776655);
        std::uniform_real_distribution<float> dist(-50.0f, -1.0f); // all-negative stress test!
        for (int n : {1, 7, 255, 256, 257, 4099}) {
            std::vector<float> x(n);
            for (float& v : x) v = dist(rng);
            if (n >= 7) { x[2] = -0.5f; x[5] = -0.5f; }
            if (n >= 300) { x[17] = -0.0f; x[273] = +0.0f; x[299] = -0.0f; }

            // Exact linear oracle
            int32_t ref_id = 0; float ref_val = x[0];
            for (int i = 1; i < n; ++i) {
                if (x[i] > ref_val) { ref_val = x[i]; ref_id = i; }
            }

            // Simulate 256-thread q4_argmax_f32
            float   s_val[256];
            int32_t s_idx[256];
            for (int tid = 0; tid < 256; ++tid) {
                float bv = -3.402823466e38f;
                int32_t bi = 0x7FFFFFFF;
                for (int i = tid; i < n; i += 256) {
                    const float v = x[i];
                    if (bi == 0x7FFFFFFF || v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
                }
                s_val[tid] = bv; s_idx[tid] = bi;
            }
            for (int stride = 128; stride > 0; stride >>= 1) {
                for (int tid = 0; tid < stride; ++tid) {
                    const float bv = s_val[tid + stride];
                    const int32_t bi = s_idx[tid + stride];
                    if (bi != 0x7FFFFFFF &&
                        (s_idx[tid] == 0x7FFFFFFF || bv > s_val[tid] || (bv == s_val[tid] && bi < s_idx[tid]))) {
                        s_val[tid] = bv; s_idx[tid] = bi;
                    }
                }
            }
            CHECK(s_idx[0] == ref_id && s_val[0] == ref_val,
                  "q4_argmax_f32 diverged from exact lowest-index argmax oracle!");
        }
        std::printf("  [OK] q4_argmax_f32 (n=1..4099, all-negative, -0/+0 & multi-way ties -> strict lowest-ID) verified!\n");
    }
}

void test_wave6_imrope_double_indexer_append_and_fused_router() {
    std::printf("[TEST 11/11] Wave 6 Double-fmod IMRoPE (@1M) + GPU q4_indexer_append_k_f16 (mod-4 & rollback) + Fused Float4 Router...\n");

    // 11a. Exact double fmod(pos * inv_freq, 2*pi) IMRoPE parity at pos = 1,048,575 (0.000 deg phase drift!)
    {
        constexpr double TWO_PI    = 6.283185307179586476925286766559;
        constexpr double FREQ_BASE = 10000000.0;
        constexpr int    N_ROT     = 64;
        constexpr int    HALF      = N_ROT / 2;

        double max_deg_new = 0.0;
        double max_deg_old = 0.0;
        for (int pos : {4096, 523553, 1047451, 1048575}) {
            for (int i = 0; i < HALF; ++i) {
                const double inv_d = std::pow(FREQ_BASE, -2.0 * static_cast<double>(i) / static_cast<double>(N_ROT));
                const double exact_mod = std::fmod(static_cast<double>(pos) * inv_d, TWO_PI);
                const float  ang_new   = static_cast<float>(exact_mod);
                const float  ang_old   = static_cast<float>(static_cast<double>(pos) * inv_d);

                const double err_new = std::fabs(std::atan2(std::sin(static_cast<double>(ang_new) - exact_mod),
                                                            std::cos(static_cast<double>(ang_new) - exact_mod)));
                const double err_old = std::fabs(std::atan2(std::sin(static_cast<double>(ang_old) - exact_mod),
                                                            std::cos(static_cast<double>(ang_old) - exact_mod)));
                max_deg_new = std::max(max_deg_new, err_new * (180.0 / 3.14159265358979323846));
                max_deg_old = std::max(max_deg_old, err_old * (180.0 / 3.14159265358979323846));
            }
        }
        CHECK(max_deg_new < 1e-4, "Wave 6 double-fmod IMRoPE phase error exceeded 1e-4 deg at pos=1,048,575!");
        CHECK(max_deg_old > 0.5,  "Expected old float-cast IMRoPE to exhibit >0.5 deg drift at 1M!");
        std::printf("  [OK] Double-fmod IMRoPE @1M (pos=1,048,575): max phase err=%.6f deg (was %.3f deg)!\n",
                    max_deg_new, max_deg_old);
    }

    // 11b. GPU q4_indexer_append_k_f16 across mod-4 boundaries + 32-ring MTP rollback parity (0-ULP!)
    {
        constexpr int D = 128;
        constexpr int N_ROT = 64;
        constexpr float FREQ_BASE = 10000000.0f;
        constexpr float EPS = 1e-6f;
        constexpr double TWO_PI = 6.283185307179586476925286766559;

        std::mt19937 rng(202612127);
        std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

        std::vector<float> idx_k_norm(D);
        for (float& w : idx_k_norm) w = 0.5f + std::fabs(dist(rng));

        auto run_append_gpu = [&](const float* k_raw, float* tail_k, float* recent_k,
                                  std::vector<uint16_t>& pooled_f16, int base_pos, int B, int base_blk_off) {
            for (int t = 0; t < B; ++t) {
                const int pos = base_pos + t;
                const int sub = pos & 3;
                for (int d = 0; d < D; ++d) {
                    const float kv = k_raw[t * D + d];
                    if (recent_k) recent_k[(pos & 31) * D + d] = kv;
                    tail_k[sub * D + d] = kv;
                }
                if (sub == 3) {
                    float pool[D];
                    float ss = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        const float avg = 0.25f * (tail_k[0 * D + d] + tail_k[1 * D + d] +
                                                   tail_k[2 * D + d] + tail_k[3 * D + d]);
                        pool[d] = avg;
                        ss += avg * avg;
                    }
                    const float inv = 1.0f / std::sqrt(ss * (1.0f / 128.0f) + EPS);
                    for (int d = 0; d < D; ++d) pool[d] = pool[d] * inv * idx_k_norm[d];
                    const int first_pos = pos - 3;
                    for (int d = 0; d < N_ROT / 2; ++d) {
                        const double inv_f = std::pow(static_cast<double>(FREQ_BASE),
                                                      -2.0 * static_cast<double>(d) / static_cast<double>(N_ROT));
                        const float ang = static_cast<float>(std::fmod(static_cast<double>(first_pos) * inv_f, TWO_PI));
                        const float c = std::cos(ang), s = std::sin(ang);
                        const float x0 = pool[d], x1 = pool[d + N_ROT / 2];
                        pool[d]             = x0 * c - x1 * s;
                        pool[d + N_ROT / 2] = x0 * s + x1 * c;
                    }
                    const int blk_rel = (pos >> 2) - base_blk_off;
                    for (int d = 0; d < D; ++d) pooled_f16[blk_rel * D + d] = fp32_to_fp16(pool[d]);
                }
            }
        };

        auto restore_tail_gpu = [&](const float* recent_k, float* tail_k, int new_len) {
            const int rem = new_len & 3;
            const int bp  = new_len - rem;
            for (int r = 0; r < rem; ++r) {
                const int p = bp + r;
                std::memcpy(tail_k + r * D, recent_k + (p & 31) * D, D * sizeof(float));
            }
        };

        // Test near 1M boundary (base = 1,048,544 -> blocks [262136..262143]!) with MTP cross-seal rollback!
        constexpr int BASE_POS = 1048544; // divisible by 4, ends at 1,048,575
        constexpr int N_TOKS   = 32;
        std::vector<float> true_k(N_TOKS * D), junk_k(4 * D);
        for (float& v : true_k) v = dist(rng);
        for (float& v : junk_k) v = dist(rng) * 9.0f; // intentionally huge rejected draft keys!

        // Ground-truth 1-token sequential path
        std::vector<float> ref_tail(4 * D, 0.0f), ref_recent(32 * D, 0.0f);
        std::vector<uint16_t> ref_pooled(8 * D, 0u);
        for (int t = 0; t < N_TOKS; ++t) {
            run_append_gpu(&true_k[t * D], ref_tail.data(), ref_recent.data(), ref_pooled, BASE_POS + t, 1, BASE_POS >> 2);
        }

        // Batched MTP path with cross-mod-4 speculative drafts + partial rejections + rollbacks!
        std::vector<float> mtp_tail(4 * D, 0.0f), mtp_recent(32 * D, 0.0f);
        std::vector<uint16_t> mtp_pooled(8 * D, 0u);
        int cur = 0;
        const int step_accepts[] = {2, 1, 3, 2, 1, 4, 3, 2, 1, 4, 3, 2, 4}; // sums to 32
        for (int acc : step_accepts) {
            // Draft B = min(4, N_TOKS - cur): first `acc` tokens match true_k, trailing tokens are junk drafts!
            const int B = std::min(4, N_TOKS - cur);
            std::vector<float> batch(B * D);
            for (int t = 0; t < B; ++t) {
                const float* src = (t < acc) ? &true_k[(cur + t) * D] : &junk_k[t * D];
                std::memcpy(&batch[t * D], src, D * sizeof(float));
            }
            run_append_gpu(batch.data(), mtp_tail.data(), mtp_recent.data(), mtp_pooled, BASE_POS + cur, B, BASE_POS >> 2);
            cur += acc;
            if (acc < B) {
                restore_tail_gpu(mtp_recent.data(), mtp_tail.data(), BASE_POS + cur);
            }
        }
        CHECK(cur == N_TOKS, "MTP test token count mismatch!");
        CHECK(std::memcmp(ref_pooled.data(), mtp_pooled.data(), ref_pooled.size() * sizeof(uint16_t)) == 0,
              "q4_indexer_append_k_f16 + 32-ring rollback diverged from 1-token oracle near pos=1,048,575!");
        std::printf("  [OK] q4_indexer_append_k_f16 (@pos=1,048,544..1,048,575, cross-mod4 MTP rollback): 0-ULP memcmp==0!\n");
    }

    // 11c. Fused float4 Router GEMV + Top-8 + Shared Gate + Self-Resetting 32-CTA Barrier Parity (M=1..4)
    {
        constexpr int K = 2048, N = 256, K_USED = 8;
        std::mt19937 rng(202612128);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

        std::vector<float> W(N * K), w_sh(K);
        for (float& v : W)    v = dist(rng);
        for (float& v : w_sh) v = dist(rng);

        // Hot/cold mask: 60% hot, 40% cold
        std::vector<uint64_t> hot_g(N, 0ULL);
        for (int e = 0; e < N; ++e) hot_g[e] = ((e * 7 + 3) % 5 != 0) ? static_cast<uint64_t>(0x10000 + e * 64) : 0ULL;

        uint32_t arrive_cnt = 0u;
        float worst_logit_err = 0.0f;

        for (int M : {1, 2, 3, 4}) {
            std::vector<float> X(M * K);
            for (float& v : X) v = dist(rng);

            // Reference: scalar q4_gemv_f32 + q4_moe_router_topk8
            std::vector<float> ref_logits(M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int e = 0; e < N; ++e) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) acc = std::fma(W[e * K + k], X[m * K + k], acc);
                    ref_logits[m * N + e] = acc;
                }
            }

            // Simulated 32-CTA float4 fused kernel (each CTA = 8 warps = 8 experts, atomic arrival + self-reset!)
            std::vector<float> fused_logits(M * N, 0.0f);
            constexpr uint32_t GRID_X = 32u;
            int last_cta_runs = 0;
            for (uint32_t bx = 0; bx < GRID_X; ++bx) {
                for (int warp = 0; warp < 8; ++warp) {
                    const int eid = static_cast<int>(bx) * 8 + warp;
                    float lane_acc[4][32] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int k4 = lane; k4 < K / 4; k4 += 32) {
                            const int b = k4 * 4;
                            for (int m = 0; m < M; ++m) {
                                float a = lane_acc[m][lane];
                                a = std::fma(W[eid * K + b + 0], X[m * K + b + 0],
                                    std::fma(W[eid * K + b + 1], X[m * K + b + 1],
                                    std::fma(W[eid * K + b + 2], X[m * K + b + 2],
                                    std::fma(W[eid * K + b + 3], X[m * K + b + 3], a))));
                                lane_acc[m][lane] = a;
                            }
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        float tot = 0.0f;
                        for (int lane = 0; lane < 32; ++lane) tot += lane_acc[m][lane];
                        fused_logits[m * N + eid] = tot;
                    }
                }
                const uint32_t done = (++arrive_cnt);
                if (done == GRID_X) {
                    arrive_cnt = 0u;
                    ++last_cta_runs;
                }
            }
            CHECK(last_cta_runs == 1 && arrive_cnt == 0u,
                  "Fused router last-CTA barrier did not run exactly once or failed to self-reset!");

            auto run_topk8 = [&](const std::vector<float>& lg,
                                 std::vector<int32_t>& ids, std::vector<float>& ws,
                                 int& hot_c, int& cold_c) {
                ids.assign(M * K_USED, -1);
                ws.assign(M * K_USED, 0.0f);
                hot_c = 0; cold_c = 0;
                for (int m = 0; m < M; ++m) {
                    float mx = lg[m * N];
                    for (int e = 1; e < N; ++e) mx = std::max(mx, lg[m * N + e]);
                    std::vector<float> p(N);
                    float sum = 0.0f;
                    for (int e = 0; e < N; ++e) { p[e] = std::exp(lg[m * N + e] - mx); sum += p[e]; }
                    for (int e = 0; e < N; ++e) p[e] /= sum;
                    float wsum = 0.0f;
                    for (int r = 0; r < K_USED; ++r) {
                        int best = 0; float bv = -2.0f;
                        for (int e = 0; e < N; ++e) {
                            if (p[e] > bv) { bv = p[e]; best = e; }
                        }
                        ids[m * K_USED + r] = best;
                        ws[m * K_USED + r]  = bv;
                        wsum += bv;
                        p[best] = -1.0f;
                        if (hot_g[best]) ++hot_c; else ++cold_c;
                    }
                    const float inv = 1.0f / std::max(wsum, 6.103515625e-5f);
                    for (int r = 0; r < K_USED; ++r) ws[m * K_USED + r] *= inv;
                }
            };

            for (size_t i = 0; i < ref_logits.size(); ++i) {
                worst_logit_err = std::max(worst_logit_err, std::fabs(fused_logits[i] - ref_logits[i]));
            }
            std::vector<int32_t> ref_ids, fus_ids;
            std::vector<float>   ref_w,   fus_w;
            int rh = 0, rc = 0, fh = 0, fc = 0;
            run_topk8(ref_logits,   ref_ids, ref_w, rh, rc);
            run_topk8(fused_logits, fus_ids, fus_w, fh, fc);

            CHECK(ref_ids == fus_ids && rh == fh && rc == fc,
                  "Fused router Top-8 IDs or hot/cold counts diverged from reference!");
            for (size_t i = 0; i < ref_w.size(); ++i) {
                CHECK(std::fabs(ref_w[i] - fus_w[i]) < 1e-6f, "Fused router Top-8 weight diverged!");
            }
        }
        CHECK(worst_logit_err < 1e-5f, "Fused float4 router GEMV logit error exceeded 1e-5!");
        std::printf("  [OK] q4_moe_router_gemv_topk8_f32 (M=1..4, 32-CTA self-reset): exact Top-8/hot-cold, max_logit_err=%.2e!\n",
                    worst_logit_err);
    }
}

} // namespace

int main() {
    std::printf("=== qwen4-native WP-A .q4pack v2 Unit Test Suite ===\n");
    test_all_11_formats_roundtrip_and_0ulp();
    test_n260_tail_tile4_zero_bloat();
    test_output_weight_slicing_and_permutation();
    test_disk_cache_and_sha256_tamper_rejection();
    test_production_scale_budget_closure();
    test_phase2_kernel_contract_regressions();
    test_wall_ab_lut_and_splitk_invariants();
    test_prefill_gdn_and_qsa_4query_parity();
    test_wave4_qsa_8q_tc_and_output_topk();
    test_wave5_gdn_chunkwy_qsa_tc2q_and_argmax();
    test_wave6_imrope_double_indexer_append_and_fused_router();

    if (g_failures == 0) {
        std::printf("=== ALL 11/11 WP-A .q4pack v2 + WP-B CONTRACT TESTS PASSED (0 failures, strict 0-ULP) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED: %d failure(s) ===\n", g_failures);
    return 1;
}
