#pragma once
// Gather-Free AVX2/FMA (.q4pack v2 TILE_R=32 SoA + raw GGML AoS fallback) and optional
// AVX-VNNI (--cpu-vnni, DEFAULT OFF) cold-expert microkernels for qwen4-native.exe (WP-C).
//
// Target CPU: Intel Core i5-14600KF (6P+8E, AVX2/FMA/F16C/BMI2/AVX-VNNI, 32 KiB E-L1d, 48 KiB P-L1d).
// Zero external dependencies (pure C++20 + x86 intrinsics with portable scalar fallback).
//
// Mathematical & Tier A Gate 4 guarantees:
//   - Strict FP32 accumulation (default path) matching Phase 1 vec_dot_row_f32 to < 1e-6.
//   - Batched M=2, 3, 4 reads each cold expert's DDR5 bytes ONCE and produces results
//     strictly BIT-IDENTICAL (0 ULP) to serial M=1 execution on each token.
//   - Fused gate + up -> silu(gate)*up -> down keeps the 512-element intermediate in L1d
//     (2 KiB for M=1, 8 KiB for M=4) with zero unnecessary RAM writeback.
//   - Optional --cpu-vnni (AVX-VNNI vpdpbusd) is STRICTLY DEFAULT OFF behind explicit flag;
//     must independently pass Red-Team Gate 4 before ever being enabled by default.

#include "quant.h"
#include "types.h"

#include <cstddef>
#include <cstdint>

namespace qwen4::cpu_avx2 {

// Unified .q4pack v2 SoA strip height (matches PHASE2_KERNEL_AND_REPACK_SPEC.md §1.2-1.3)
static constexpr int Q4_SOA_TILE_R = 32;
static constexpr int Q4_MAX_MICRO_M = 4;

// Runtime kernel policy (BOTH VNNI and i16_madd are strictly DEFAULT OFF until Gate-4 certified!)
struct CpuKernelOptions {
    bool enable_vnni     = false; // --cpu-vnni (INT8 vpdpbusd): FAILED Gate 4 (KL=1.55e-2); keep false!
    bool enable_i16_madd = false; // --cpu-i16-madd (INT16 vpmaddwd, rel_l2 ~ 1.5e-5): DEFAULT OFF until Gate-4 certified!
};

// Pre-quantized per-32-element INT16 activation block used ONLY when enable_i16_madd == true.
// Quantizing per 32 elements to [-32767, +32767] gives rel_l2 ~ 1.5e-5 on normal activations while
// enabling exact INT16 x INT16 -> INT32 vpmaddwd across all 6 IQ formats. Any 32-element block with
// extreme outlier spikes (wide dynamic range / non-finite / subnormal) sets is_outlier != 0 so the
// strip kernel executes exact FP32 on that subblock (preserving rel_l2 < 5e-5 even under ±10000 spikes!).
struct alignas(32) QuantX32_I16 {
    int16_t  q[32];      // 64 B (32B-aligned): exact symmetric INT16 in [-32767, +32767]
    int32_t  sum8[4];    // 16 B: exact sums of q[0..7], q[8..15], q[16..23], q[24..31] (for IQ1_M delta!)
    float    d;          // 4 B: scale = max_abs / 32767.0f (0.0f if block is all zeros)
    uint32_t is_outlier; // 4 B: non-zero => wide dynamic range / outlier / non-finite; exact FP32 subblock!
    float    _pad[2];    // 8 B -> exact 96 bytes (multiple of 32 bytes)
};
static_assert(sizeof(QuantX32_I16) == 96);

// Pre-quantized per-32-element activation block used ONLY when enable_vnni == true.
// Quantizing per 32 elements matches every IQ subblock width and limits INT8 range loss
// (qx in [-127, +127] so _mm256_sign_epi8 never overflows on -128!).
struct alignas(32) QuantX32 {
    int8_t  qx[32];      // symmetric INT8 quantized activation in [-127, +127]
    float   d;           // scale = amax / 127.0f (0.0f if all zeros)
    int32_t sum_lo16;    // sum(qx[0..15])  (used by IQ1_M shifted VNNI)
    int32_t sum_hi16;    // sum(qx[16..31]) (used by IQ1_M shifted VNNI)
    float   _pad[5];     // pad struct to exact 64 bytes (1 cache line)
};
static_assert(sizeof(QuantX32) == 64);

// ---------------------------------------------------------------------------
// 1. Self-contained .q4pack v2 SoA layout geometry (100% bit-exact to Spec §1.3)
// ---------------------------------------------------------------------------

inline constexpr bool soa_supported_type(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ1_M:
        case GGMLType::Q4_K:
        case GGMLType::Q8_0:
            return true;
        default:
            return false;
    }
}

inline constexpr bool soa_has_d_plane(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::Q6_K:
        case GGMLType::Q8_0:
            return true;
        default:
            return false;
    }
}

inline constexpr size_t soa_body_block_bytes(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::IQ3_S:   return 3456;
        case GGMLType::IQ2_S:   return 2560;
        case GGMLType::IQ3_XXS: return 3072;
        case GGMLType::IQ2_XXS: return 2048;
        case GGMLType::IQ2_XS:  return 2304;
        case GGMLType::IQ1_M:   return 1792;
        case GGMLType::Q6_K:    return 6656;
        case GGMLType::Q5_K:    return 5632;
        case GGMLType::Q4_K:    return 4608;
        case GGMLType::IQ4_XS:  return 4352;
        case GGMLType::Q8_0:    return 1024;
        default:                return 0;
    }
}

inline constexpr size_t soa_align128(size_t n) noexcept {
    return (n + 127u) & ~static_cast<size_t>(127u);
}

inline constexpr size_t soa_d_plane_bytes(GGMLType t, int64_t K) noexcept {
    if (!soa_has_d_plane(t)) return 0;
    const auto tr = ggml_type_traits(t);
    if (tr.block_size == 0) return 0;
    const size_t nb = static_cast<size_t>(K / tr.block_size);
    // Align to 128 B matching q4pack.cpp:1176 & qwen4_sm89_soa.cu:793 (0 B pad for all even nb).
    return soa_align128(nb * 64u);
}

inline constexpr size_t soa_strip_bytes(GGMLType t, int64_t K) noexcept {
    const auto tr = ggml_type_traits(t);
    const size_t body = soa_body_block_bytes(t);
    if (tr.block_size == 0 || body == 0) return 0;
    const size_t nb = static_cast<size_t>(K / tr.block_size);
    return soa_d_plane_bytes(t, K) + nb * body;
}

inline constexpr size_t soa_matrix_bytes(GGMLType t, int64_t K, int64_t N) noexcept {
    return static_cast<size_t>(N / Q4_SOA_TILE_R) * soa_strip_bytes(t, K);
}

// Bit-exact (0-ULP invertible) strip-level & matrix-level SoA pack/unpack helpers
// matching PHASE2_KERNEL_AND_REPACK_SPEC.md §1.3 byte-for-byte.
// Useful for offline unit tests and in-memory repacking before .q4pack cache is loaded.
bool pack_ggml_strip32_to_soa(GGMLType type, const void* src_32rows, void* dst_strip, int64_t K) noexcept;
bool unpack_soa_strip32_to_ggml(GGMLType type, const void* src_strip, void* dst_32rows, int64_t K) noexcept;
bool pack_ggml_matrix_to_soa(GGMLType type, const void* src_W, void* dst_W_soa, int64_t K, int64_t N) noexcept;

// ---------------------------------------------------------------------------
// 2. Gather-Free AVX2/FMA .q4pack v2 SoA Strip Microkernels (Strict FP32 Acc)
// ---------------------------------------------------------------------------

// Computes 1 strip of 32 output rows (rows [strip*32 .. strip*32+31]) for M tokens (M >= 1,
// fast-pathed for M = 1, 2, 3, 4; arbitrary M processed in chunks of 4).
// Reads the strip's DDR5 bytes ONCE across up to 4 tokens!
// Guarantees: for any M in 1..4, Y_ptrs[m][0..31] is BIT-IDENTICAL to calling with M=1.
void gemm_strip32_soa_f32(
    GGMLType type,
    const uint8_t* W_strip,
    const float* const* X_ptrs, // M pointers, each length K (multiple of QK)
    float* const* Y_ptrs,       // M pointers, each receives 32 output floats
    int M,
    int64_t K) noexcept;

// Fused Gate + Up + SiLU*Up for a single 32-row strip (M tokens in 1..4):
//   Computes g[m][0..31] = W_gate_strip @ x[m], u[m][0..31] = W_up_strip @ x[m],
//   and writes hidden_ptrs[m][0..31] = silu_f32(g[m][r]) * u[m][r] directly into L1d!
// Eliminates intermediate gate/up RAM writeback completely.
void fused_gate_up_silu_strip32_soa_f32(
    GGMLType gate_type,
    const uint8_t* W_gate_strip,
    GGMLType up_type,
    const uint8_t* W_up_strip,
    const float* const* X_ptrs,      // M pointers, each length K (2048)
    float* const* hidden_ptrs,       // M pointers, each receives 32 fused floats
    int M,
    int64_t K) noexcept;

// ---------------------------------------------------------------------------
// 3. Raw GGML AoS Fallback Microkernels (AVX2/FMA, Strict FP32 Acc)
// ---------------------------------------------------------------------------

// Computes rows [r0, r1) of a raw GGML quantized matrix W [K, N] for M tokens (M >= 1).
// Uses fast gather-free AVX2/FMA dequant-dot for all 6 routed IQ formats (IQ3_S, IQ2_S,
// IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_M) plus Q4_K/Q8_0, and falls back to vec_dot_row_f32
// for any other type. Reading each row ONCE across up to 4 tokens, bit-identical to M=1.
void gemm_rows_ggml_f32(
    GGMLType type,
    const void* W_ggml,
    const float* const* X_ptrs, // M pointers, each length K
    float* const* Y_ptrs,       // M pointers, each receives (r1 - r0) floats at Y_ptrs[m][0..r1-r0-1]
    int M,
    int64_t K,
    int64_t r0,
    int64_t r1) noexcept;

// Fused Gate + Up + SiLU*Up on raw GGML rows [r0, r1) for M tokens (M in 1..4).
void fused_gate_up_silu_rows_ggml_f32(
    GGMLType gate_type,
    const void* W_gate_ggml,
    GGMLType up_type,
    const void* W_up_ggml,
    const float* const* X_ptrs,
    float* const* hidden_ptrs,       // M pointers, each receives (r1 - r0) fused floats
    int M,
    int64_t K,
    int64_t r0,
    int64_t r1) noexcept;

// ---------------------------------------------------------------------------
// 4. Single-Expert L1d-Resident Fused Cold-Expert Kernel (gate+up+silu -> down)
// ---------------------------------------------------------------------------

// Executes a complete cold routed expert FFN for M tokens (M in 1..4) on a single thread:
//   hidden[m][0..n_ff-1] = silu(W_gate @ x[m]) * (W_up @ x[m])   (kept in stack L1d buffer!)
//   y_out[m][0..n_embd-1] = W_down @ hidden[m]
// Supports both .q4pack v2 SoA (is_soa = true) and raw GGML AoS (is_soa = false).
// When opt.enable_vnni == true, routes through the optional AVX-VNNI INT8 path.
void cold_expert_ffn_single(
    GGMLType gate_type, const void* W_gate,
    GGMLType up_type,   const void* W_up,
    GGMLType down_type, const void* W_down,
    bool is_soa,
    const float* const* X_ptrs,      // M pointers, each length n_embd (2048)
    float* const* Y_ptrs,            // M pointers, each length n_embd (2048)
    int M,
    int64_t n_embd,                  // 2048
    int64_t n_ff,                    // 512
    const CpuKernelOptions& opt = {}) noexcept;

// ---------------------------------------------------------------------------
// 5. Optional AVX-VNNI (--cpu-vnni) Path — STRICTLY DEFAULT OFF
// ---------------------------------------------------------------------------

// Dynamically quantizes FP32 activation x[0..K-1] into K/32 QuantX32 blocks ([-127, +127]).
void quantize_x_per32_i8(const float* x, int64_t K, QuantX32* dst) noexcept;

// AVX-VNNI vpdpbusd strip kernel (32 rows, M tokens in 1..4) for .q4pack v2 SoA strips.
// Only invoked when caller explicitly sets CpuKernelOptions::enable_vnni = true!
void gemm_strip32_soa_vnni(
    GGMLType type,
    const uint8_t* W_strip,
    const QuantX32* const* QX_ptrs,
    const float* const* X_f32_fallback, // used if type has no VNNI path (e.g. Q4_K fallback)
    float* const* Y_ptrs,
    int M,
    int64_t K) noexcept;

// AVX-VNNI vpdpbusd raw GGML AoS rows [r0, r1) fallback (when --cpu-vnni is requested before .q4pack).
void gemm_rows_ggml_vnni(
    GGMLType type,
    const void* W_ggml,
    const QuantX32* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* Y_ptrs,
    int M,
    int64_t K,
    int64_t r0,
    int64_t r1) noexcept;

// ---------------------------------------------------------------------------
// 5b. Exact 16-bit Integer vpmaddwd Path (--cpu-i16-madd) — STRICTLY DEFAULT OFF
// ---------------------------------------------------------------------------

// Dynamically quantizes FP32 activation x[0..K-1] into K/32 QuantX32_I16 blocks ([-32767, +32767]).
// Also computes exact sum8[0..3] for zero-branch IQ1_M delta folding.
void quantize_x_per32_i16(const float* x, int64_t K, QuantX32_I16* dst) noexcept;

// Exact INT16 x INT16 -> INT32 vpmaddwd strip kernel (32 rows, M tokens in 1..4) for .q4pack v2 SoA.
// All 6 routed IQ formats (IQ3_S, IQ2_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_M) use compact L1d int16 LUTs
// and ZERO per-32 horizontal sums (reduce ONCE per 256-weight superblock). Falls back to FP32 for Q4_K/Q8_0.
// M=2,3,4 is strictly BIT-IDENTICAL (0 ULP, memcmp==0) to serial M=1!
void gemm_strip32_soa_i16(
    GGMLType type,
    const uint8_t* W_strip,
    const QuantX32_I16* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* Y_ptrs,
    int M,
    int64_t K) noexcept;

// Fused Gate + Up + SiLU*Up using vpmaddwd INT16 on a single 32-row SoA strip (M in 1..4).
void fused_gate_up_silu_strip32_soa_i16(
    GGMLType gate_type,
    const uint8_t* W_gate_strip,
    GGMLType up_type,
    const uint8_t* W_up_strip,
    const QuantX32_I16* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* hidden_ptrs,
    int M,
    int64_t K) noexcept;

// Raw GGML AoS rows [r0, r1) exact INT16 vpmaddwd path (for pre-.q4pack fallback).
void gemm_rows_ggml_i16(
    GGMLType type,
    const void* W_ggml,
    const QuantX32_I16* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* Y_ptrs,
    int M,
    int64_t K,
    int64_t r0,
    int64_t r1) noexcept;

// ---------------------------------------------------------------------------
// 5c. Silicon-Matched 0-ULP NCL-4 Compact Representation (CPU RAM + GPU FmtNCL4)
//     ABI FROZEN per ORTHOGONAL_NCL4_AND_PIVOT_SPEC.md & Board #101:
//       - Strip header: d_plane[nb][32] FP16 scales, padded to align128(nb * 64)
//       - Superblock body (32 rows x 256 weights):
//         * Offset 0..4095 (4,096 B): nibbles[32][128 B] (row r at +r*128, 128-B aligned),
//           16 groups g=0..15 of 8 bytes each (Split-Lo/Hi-8):
//             byte[g*8 + j] = lo_nibble(w[g*16 + j]) | (hi_nibble(w[g*16 + 8 + j]) << 4)
//         * Offset 4096:
//           Layout A (K_SUB=32: IQ3_S, IQ3_XXS, IQ2_XXS): sc[32][4 B] = 128 B (blk=4,224 B, 134 B/256w)
//           Layout B (K_SUB=16: IQ2_S, IQ2_XS,  IQ1_M):   sc[32][8 B] = 256 B (blk=4,352 B, 138 B/256w)
//       - 0-ULP Nibble Values:
//         * IQ3_S:   w = 2*n - 15 (n in 0..15; pure linear, ZERO VPSHUFB / ZERO Port-5!), sc = 2*s+1, d_mul = 1.0f
//         * IQ3_XXS: mag = {4,12,20,28,36,44,52,62}[n&7], neg if n&8, sc = s+0.5f, d_mul = 0.5f
//         * IQ2_S/IQ2_XS/IQ2_XXS: {-43,-25,-8,+8,+25,+43}[n] (n in 0..5), sc = s+0.5f, d_mul = 0.25f
//         * IQ1_M:   {-9,-7,-1,+1,+7,+9}[n] (n in 0..5), sc = 2*s+1 (s in 0..7), d_mul = 0.125f
// ---------------------------------------------------------------------------

inline constexpr bool ncl4_supported_type(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::IQ3_S:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ2_S:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ1_M:
            return true;
        default:
            return false;
    }
}

inline constexpr bool ncl4_is_ksub16(GGMLType t) noexcept {
    return (t == GGMLType::IQ2_S || t == GGMLType::IQ2_XS || t == GGMLType::IQ1_M);
}

inline constexpr size_t ncl4_body_block_bytes(GGMLType t) noexcept {
    if (!ncl4_supported_type(t)) return 0;
    return ncl4_is_ksub16(t) ? 4352u : 4224u;
}

inline constexpr size_t ncl4_d_plane_bytes(GGMLType t, int64_t K) noexcept {
    if (!ncl4_supported_type(t) || K <= 0 || (K % QK_K) != 0) return 0;
    const size_t nb = static_cast<size_t>(K / QK_K);
    return soa_align128(nb * 64u);
}

inline constexpr size_t ncl4_strip_bytes(GGMLType t, int64_t K) noexcept {
    const size_t body = ncl4_body_block_bytes(t);
    if (body == 0 || K <= 0 || (K % QK_K) != 0) return 0;
    const size_t nb = static_cast<size_t>(K / QK_K);
    return ncl4_d_plane_bytes(t, K) + nb * body;
}

inline constexpr size_t ncl4_matrix_bytes(GGMLType t, int64_t K, int64_t N) noexcept {
    if (!ncl4_supported_type(t) || N <= 0 || (N % Q4_SOA_TILE_R) != 0) return 0;
    return static_cast<size_t>(N / Q4_SOA_TILE_R) * ncl4_strip_bytes(t, K);
}

// Load-time 0-ULP transcoders from .q4pack v2 SoA or raw GGML AoS -> NCL-4 Compact
bool pack_soa_strip32_to_ncl4(GGMLType type, const void* src_soa_strip, void* dst_ncl4_strip, int64_t K) noexcept;
bool pack_ggml_strip32_to_ncl4(GGMLType type, const void* src_ggml_32rows, void* dst_ncl4_strip, int64_t K) noexcept;
bool pack_soa_matrix_to_ncl4(GGMLType type, const void* src_W_soa, void* dst_W_ncl4, int64_t K, int64_t N) noexcept;
bool pack_ggml_matrix_to_ncl4(GGMLType type, const void* src_W_ggml, void* dst_W_ncl4, int64_t K, int64_t N) noexcept;

// Exact 0-ULP inverse dequantizer of a single row in an NCL-4 Compact strip (for bijection tests)
bool dequant_ncl4_strip32_row_f32(GGMLType type, const void* src_ncl4_strip, int row_in_strip,
                                  int64_t K, float* dst_f32) noexcept;

// Literal 0-ULP pure AVX2 FP32 FMA microkernels for NCL-4 Compact (DEFAULT for M=1 decode!):
//   - IQ3_S: VPMOVZXBD + 2*n-15 (ZERO VPSHUFB, ZERO Port-5, ZERO L1d LUT!)
//   - IQ3_XXS / IQ2_* / IQ1_M: VPMOVZXBD + in-register VPERMPS LUT (ZERO L1d LUT!)
//   - M=1..4 strictly BIT-IDENTICAL (0 ULP, memcmp==0)!
void gemm_strip32_ncl4_f32(
    GGMLType type,
    const uint8_t* W_strip,
    const float* const* X_ptrs,
    float* const* Y_ptrs,
    int M,
    int64_t K) noexcept;

void fused_gate_up_silu_strip32_ncl4_f32(
    GGMLType gate_type,
    const uint8_t* W_gate_strip,
    GGMLType up_type,
    const uint8_t* W_up_strip,
    const float* const* X_ptrs,
    float* const* hidden_ptrs,
    int M,
    int64_t K) noexcept;

// Outlier-guarded INT16 vpmaddwd microkernels for NCL-4 Compact (for M=2..4 MTP/prefill when enable_i16_madd==true!):
//   - Uses VPSHUFB + VPMOVSXBW + VPMADDWD (or linear 2*n-15 on IQ3_S) with strip-hoisted exact FP32 outlier guard.
//   - M=1..4 strictly BIT-IDENTICAL (0 ULP, memcmp==0) EVEN on mixed normal+outlier batches!
void gemm_strip32_ncl4_i16(
    GGMLType type,
    const uint8_t* W_strip,
    const QuantX32_I16* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* Y_ptrs,
    int M,
    int64_t K) noexcept;

void fused_gate_up_silu_strip32_ncl4_i16(
    GGMLType gate_type,
    const uint8_t* W_gate_strip,
    GGMLType up_type,
    const uint8_t* W_up_strip,
    const QuantX32_I16* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* hidden_ptrs,
    int M,
    int64_t K) noexcept;

// Single-expert L1d-resident fused FFN on NCL-4 Compact weights (for prefill_sched.cpp::run_cpu_experts()).
// Automatically routes M>=2 && opt.enable_i16_madd -> outlier-guarded NCL-4 vpmaddwd, and M==1 / default -> 0-ULP FP32 FMA!
void cold_expert_ffn_ncl4(
    GGMLType gate_type, const void* W_gate_ncl4,
    GGMLType up_type,   const void* W_up_ncl4,
    GGMLType down_type, const void* W_down_ncl4,
    const float* const* X_ptrs,
    float* const* Y_ptrs,
    int M,
    int64_t n_embd,
    int64_t n_ff,
    const CpuKernelOptions& opt = {}) noexcept;

// ---------------------------------------------------------------------------
// 6. Fixed-Order Top-8 Deterministic MoE Reduction (100% A/A 0-diff Guarantee)
// ---------------------------------------------------------------------------

// Reduces shared expert + K (typically 8) routed expert outputs in FIXED index order r = 0..k-1:
//   out[i] = shared_gate * shared_out[i] + sum_{r=0..k-1} top_weights[r] * rank_outs[r][i]
// Note: rank_outs[r] MUST correspond to Top-8 rank r (NOT completion order!), ensuring
// 100% bitwise A/A determinism regardless of CPU/GPU race or thread scheduling order.
// If shared_out == nullptr, starts from 0.0f.
void reduce_moe_fixed_order_f32(
    const float* shared_out,
    float shared_gate,
    const float* const* rank_outs,
    const float* top_weights,
    uint32_t k_used,
    float* out,
    uint32_t n_embd) noexcept;

// Compile-time capability queries (for telemetry & unit tests)
bool compiled_with_avx2_fma() noexcept;
bool compiled_with_avx_vnni() noexcept;

} // namespace qwen4::cpu_avx2
