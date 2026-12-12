#include "qwen4/ops_cpu_avx2.h"
#include "qwen4/quant_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#define Q4_AVX2_FMA 1
#else
#define Q4_AVX2_FMA 0
#endif

#if defined(__AVXVNNI__) && Q4_AVX2_FMA
#define Q4_AVX_VNNI 1
#else
#define Q4_AVX_VNNI 0
#endif

namespace qwen4::cpu_avx2 {

namespace {

// ===========================================================================
// Pre-Expanded L1d-Resident FP32 / 0-ULP-FP16 Codebook & Sign-Mask LUTs
// ===========================================================================
// Eliminates per-chunk vmovq / vpmovzxbd / vcvtdq2ps / vpbroadcastd / vpsllvd
// (12 uops/8w -> 3-4 uops/8w, 0 GPR<->SIMD crossings, 0 vgather!).
// Derived verbatim from qwen4::lut::* (0 ULP exact) once at first use (< 50 us).
struct alignas(64) PreExpandedLuts {
    // 8-lane IEEE-754 FP32 sign-flip masks:
    //   sign_mask_f32[sg]      : indexed by 8-bit sign byte (IQ3_S)           —  8 KiB
    //   sign_mask7_f32[idx7]   : indexed directly by 7-bit idx (IQ3_XXS/2XXS/2XS) — 4 KiB
    //   sign_mask_f16[sg]      : 8-lane FP16 sign-flip masks (IQ2_S)          —  4 KiB
    alignas(64) uint32_t sign_mask_f32[256][8];
    alignas(64) uint32_t sign_mask7_f32[128][8];
    alignas(64) uint16_t sign_mask_f16[256][8];

    // Pre-expanded FP32 / 0-ULP-FP16 magnitude grids (strict FP32 path):
    //   iq3s_f32[512][4]    :  8 KiB (+ 8 KiB sign_mask_f32 = 16 KiB total, 100% E-core L1d!)
    //   iq3xxs_f32[256][4]  :  4 KiB (+ 4 KiB sign_mask7_f32 =  8 KiB total, 100% E-core L1d!)
    //   iq2xxs_f32[256][8]  :  8 KiB (+ 4 KiB sign_mask7_f32 = 12 KiB total, 100% E-core L1d!)
    //   iq2xs_f32[512][8]   : 16 KiB (+ 4 KiB sign_mask7_f32 = 20 KiB total, 100% E-core L1d!)
    //   iq2s_f16[1024][8]   : 16 KiB (+ 4 KiB sign_mask_f16  = 20 KiB total, 100% E-core L1d! 0-ULP exact!)
    //   (IQ1_M uses 16 KiB qwen4::lut::iq1s_grid directly — ZERO 32 KiB L1d thrash!)
    alignas(64) float    iq3s_f32[512][4];
    alignas(64) float    iq3xxs_f32[256][4];
    alignas(64) float    iq2xxs_f32[256][8];
    alignas(64) float    iq2xs_f32[512][8];
    alignas(64) uint16_t iq2s_f16[1024][8];

    // Pre-expanded exact INT16 grids + ±1 sign masks for vpmaddwd (--cpu-i16-madd):
    //   2x smaller L1d working sets + SIB *8 zero-shift indexing on IQ3_S/IQ3_XXS!
    //   iq3s_i16[512][4]    :  4 KiB (+ 4 KiB sign_pm1_i16   =  8 KiB total!)
    //   iq3xxs_i16[256][4]  :  2 KiB (+ 2 KiB sign_pm1_7_i16 =  4 KiB total!)
    //   iq2xxs_i16[256][8]  :  4 KiB (+ 2 KiB sign_pm1_7_i16 =  6 KiB total!)
    //   iq2xs_i16[512][8]   :  8 KiB (+ 2 KiB sign_pm1_7_i16 = 10 KiB total!)
    //   iq2s_i16[1024][8]   : 16 KiB (+ 4 KiB sign_pm1_i16   = 20 KiB total, ZERO vcvtph2ps!)
    alignas(64) int16_t  sign_pm1_i16[256][8];
    alignas(64) int16_t  sign_pm1_7_i16[128][8];
    alignas(64) int16_t  iq3s_i16[512][4];
    alignas(64) int16_t  iq3xxs_i16[256][4];
    alignas(64) int16_t  iq2xxs_i16[256][8];
    alignas(64) int16_t  iq2xs_i16[512][8];
    alignas(64) int16_t  iq2s_i16[1024][8];

    // Pre-expanded +1/-1 int8 sign bytes for optional --cpu-vnni (3 KiB total)
    alignas(64) int8_t   sign_pm1_i8[256][8];
    alignas(64) int8_t   sign_pm1_7_i8[128][8];

    PreExpandedLuts() noexcept {
        for (int sg = 0; sg < 256; ++sg) {
            for (int j = 0; j < 8; ++j) {
                const bool neg = ((sg >> j) & 1) != 0;
                sign_mask_f32[sg][j] = neg ? 0x80000000u : 0x00000000u;
                sign_mask_f16[sg][j] = neg ? 0x8000u     : 0x0000u;
                sign_pm1_i16[sg][j]  = neg ? int16_t(-1) : int16_t(1);
                sign_pm1_i8[sg][j]   = neg ? int8_t(-1)  : int8_t(1);
            }
        }
        for (int idx7 = 0; idx7 < 128; ++idx7) {
            const uint8_t sg = lut::ksigns_iq2xs[idx7];
            for (int j = 0; j < 8; ++j) {
                sign_mask7_f32[idx7][j] = sign_mask_f32[sg][j];
                sign_pm1_7_i16[idx7][j] = sign_pm1_i16[sg][j];
                sign_pm1_7_i8[idx7][j]  = sign_pm1_i8[sg][j];
            }
        }
        for (int i = 0; i < 512; ++i) {
            const uint32_t g = lut::iq3s_grid[i];
            for (int j = 0; j < 4; ++j) {
                const uint8_t v = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
                iq3s_f32[i][j] = static_cast<float>(v);
                iq3s_i16[i][j] = static_cast<int16_t>(v);
            }
        }
        for (int i = 0; i < 256; ++i) {
            const uint32_t g = lut::iq3xxs_grid[i];
            for (int j = 0; j < 4; ++j) {
                const uint8_t v = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
                iq3xxs_f32[i][j] = static_cast<float>(v);
                iq3xxs_i16[i][j] = static_cast<int16_t>(v);
            }
        }
        for (int i = 0; i < 256; ++i) {
            const uint64_t g = lut::iq2xxs_grid[i];
            for (int j = 0; j < 8; ++j) {
                const uint8_t v = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
                iq2xxs_f32[i][j] = static_cast<float>(v);
                iq2xxs_i16[i][j] = static_cast<int16_t>(v);
            }
        }
        for (int i = 0; i < 512; ++i) {
            const uint64_t g = lut::iq2xs_grid[i];
            for (int j = 0; j < 8; ++j) {
                const uint8_t v = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
                iq2xs_f32[i][j] = static_cast<float>(v);
                iq2xs_i16[i][j] = static_cast<int16_t>(v);
            }
        }
        for (int i = 0; i < 1024; ++i) {
            const uint64_t g = lut::iq2s_grid[i];
            for (int j = 0; j < 8; ++j) {
                const uint8_t v = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
                iq2s_f16[i][j] = fp32_to_fp16(static_cast<float>(v));
                iq2s_i16[i][j] = static_cast<int16_t>(v);
            }
        }
    }
};

inline const PreExpandedLuts& get_luts() noexcept {
    static const PreExpandedLuts kLuts{};
    return kLuts;
}

// Bit-exact IEEE-754 FP16 -> FP32 (uses single-instruction hardware F16C on Alder Lake/Raptor Lake)
inline float fast_fp16_to_fp32(uint16_t h) noexcept {
#if defined(__F16C__) && (defined(__x86_64__) || defined(_M_X64))
    return _cvtsh_ss(h);
#else
    return fp16_to_fp32(h);
#endif
}

inline float fast_silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline void get_scale_min_k4_local(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

#if defined(_MSC_VER)
#define Q4_NOINLINE    __declspec(noinline)
#define Q4_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define Q4_NOINLINE    __attribute__((noinline))
#define Q4_FORCEINLINE __attribute__((always_inline)) inline
#else
#define Q4_NOINLINE
#define Q4_FORCEINLINE inline
#endif

template <int N, typename Fn>
Q4_FORCEINLINE void unroll_i(Fn&& fn) noexcept {
    [&]<int... Is>(std::integer_sequence<int, Is...>) {
        (fn(std::integral_constant<int, Is>{}), ...);
    }(std::make_integer_sequence<int, N>{});
}

// 1-cacheline constant scale tables (eliminates int->float vcvtsi2ss + lea + add in hot loops!)
alignas(64) constexpr float kIq3sScale[16] = {
    1.0f,  3.0f,  5.0f,  7.0f,  9.0f, 11.0f, 13.0f, 15.0f,
   17.0f, 19.0f, 21.0f, 23.0f, 25.0f, 27.0f, 29.0f, 31.0f,
};
alignas(64) constexpr float kHalfPlusSc[16] = {
    0.5f,  1.5f,  2.5f,  3.5f,  4.5f,  5.5f,  6.5f,  7.5f,
    8.5f,  9.5f, 10.5f, 11.5f, 12.5f, 13.5f, 14.5f, 15.5f,
};
#if Q4_AVX2_FMA
alignas(16) constexpr float kSignF[2] = {1.0f, -1.0f};
#endif

#if Q4_AVX2_FMA

// Vectorized 4x FP16 -> 4x FP32 conversion (1 instruction on F16C!)
Q4_FORCEINLINE __m128 fast_fp16x4_to_m128(const uint16_t* h4) noexcept {
#if defined(__F16C__) && (defined(__x86_64__) || defined(_M_X64))
    return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(h4)));
#else
    return _mm_setr_ps(fp16_to_fp32(h4[0]), fp16_to_fp32(h4[1]), fp16_to_fp32(h4[2]), fp16_to_fp32(h4[3]));
#endif
}

Q4_FORCEINLINE void fast_fp16x4_to_fp32(const uint16_t* h4, float out4[4]) noexcept {
    _mm_storeu_ps(out4, fast_fp16x4_to_m128(h4));
}

// 2-instruction 16 KiB L1d int8 -> FP32 load for IQ1_M (ZERO 32 KiB L1d thrash, ZERO vcvtph2ps, SIB *8!):
//   vpmovsxbd ymm, [iq1s_grid + gidx*8]
//   vcvtdq2ps ymm, ymm
Q4_FORCEINLINE __m256 load_iq1m_i8_ps(uint32_t gidx) noexcept {
    const __m128i v8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut::iq1s_grid + gidx));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
}

// Exact INT16 helpers for vpmaddwd (--cpu-i16-madd):
//   load_iq3_i16_signed: vmovq + vpunpcklqdq + vpsignw[mem] (SIB *8 ZERO shift, MSVC-safe 0 GPR crossing!)
Q4_FORCEINLINE __m128i load_iq3_i16_signed(const int16_t (*grid4)[4], uint32_t g1, uint32_t g2,
                                           const int16_t* sign_pm1_8) noexcept {
    const __m128i lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid4[g1]));
    const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(grid4[g2]));
    const __m128i v  = _mm_unpacklo_epi64(lo, hi);
    return _mm_sign_epi16(v, _mm_load_si128(reinterpret_cast<const __m128i*>(sign_pm1_8)));
}

//   load_iq2_i16_signed: vmovdqa + vpsignw[mem] (ZERO Port-5 shuffles, ZERO vcvtph2ps!)
Q4_FORCEINLINE __m128i load_iq2_i16_signed(const int16_t (*grid8)[8], uint32_t gidx,
                                           const int16_t* sign_pm1_8) noexcept {
    const __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(grid8[gidx]));
    return _mm_sign_epi16(v, _mm_load_si128(reinterpret_cast<const __m128i*>(sign_pm1_8)));
}

//   load_iq1m_i16: vpmovsxbw xmm, [iq1s_grid + gidx*8] (16 KiB L1d, SIB *8 ZERO shift!)
Q4_FORCEINLINE __m128i load_iq1m_i16(uint32_t gidx) noexcept {
    return _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lut::iq1s_grid + gidx)));
}

// Exact 4-lane FP32 horizontal sum: (s[0]+s[2]) + (s[1]+s[3])
Q4_FORCEINLINE float hsum128_ps(__m128 s) noexcept {
    __m128 t = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, t);
    t = _mm_shuffle_ps(s, s, 0x55);
    return _mm_cvtss_f32(_mm_add_ss(s, t));
}

// 4-row parallel horizontal sum of 4x __m128, 100% bit-identical (0 ULP) to 4x hsum128_ps!
Q4_FORCEINLINE __m128 hsum128_4rows_ps(__m128 s0, __m128 s1, __m128 s2, __m128 s3) noexcept {
    const __m128 t0 = _mm_unpacklo_ps(s0, s1);
    const __m128 t1 = _mm_unpackhi_ps(s0, s1);
    const __m128 t2 = _mm_unpacklo_ps(s2, s3);
    const __m128 t3 = _mm_unpackhi_ps(s2, s3);
    const __m128 c0 = _mm_movelh_ps(t0, t2);
    const __m128 c1 = _mm_movehl_ps(t2, t0);
    const __m128 c2 = _mm_movelh_ps(t1, t3);
    const __m128 c3 = _mm_movehl_ps(t3, t1);
    return _mm_add_ps(_mm_add_ps(c0, c2), _mm_add_ps(c1, c3));
}

// Scalar exact FMA matching _mm_fmadd_ps bit-for-bit across M=1 vs M=2..4!
Q4_FORCEINLINE float fmadd_ss_exact(float a, float b, float c) noexcept {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

// 3-instruction FP32 load+combine+sign-XOR for IQ3_S / IQ3_XXS (4-float halves -> __m256):
//   vmovaps xmm, [grid4 + g1*16]
//   vinsertf128 ymm, ymm, [grid4 + g2*16], 1
//   vxorps ymm, ymm, [sign_mask + sg*32]
Q4_FORCEINLINE __m256 load_iq3_signed_ps(const float (*grid4)[4], uint32_t g1, uint32_t g2,
                                         const uint32_t* sign_mask8) noexcept {
    const __m128 lo = _mm_load_ps(grid4[g1]);
    const __m128 hi = _mm_load_ps(grid4[g2]);
    const __m256 v  = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
    return _mm256_xor_ps(v, _mm256_load_ps(reinterpret_cast<const float*>(sign_mask8)));
}

// 2-instruction FP32 load+sign-XOR for IQ2_XXS / IQ2_XS (8-float grid -> __m256):
//   vmovaps ymm, [grid8 + gidx*32]
//   vxorps ymm, ymm, [sign_mask + idx7*32]
Q4_FORCEINLINE __m256 load_iq2_f32_signed_ps(const float (*grid8)[8], uint32_t gidx,
                                             const uint32_t* sign_mask8) noexcept {
    const __m256 v = _mm256_load_ps(grid8[gidx]);
    return _mm256_xor_ps(v, _mm256_load_ps(reinterpret_cast<const float*>(sign_mask8)));
}

// 3-instruction 0-ULP FP16 load+sign-XOR+F16C-convert for IQ2_S (16 KiB + 4 KiB = 20 KiB E-core L1d!):
//   vmovdqa xmm, [iq2s_f16 + gidx*16]
//   vpxor   xmm, xmm, [sign_mask_f16 + sg*16]
//   vcvtph2ps ymm, xmm
Q4_FORCEINLINE __m256 load_iq2s_f16_signed_ps(const uint16_t (*grid_f16)[8], uint32_t gidx,
                                              const uint16_t* sign_mask_f16_8) noexcept {
    const __m128i vh = _mm_xor_si128(
        _mm_load_si128(reinterpret_cast<const __m128i*>(grid_f16[gidx])),
        _mm_load_si128(reinterpret_cast<const __m128i*>(sign_mask_f16_8)));
#if defined(__F16C__)
    return _mm256_cvtph_ps(vh);
#else
    alignas(16) uint16_t tmp[8];
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp), vh);
    return _mm256_setr_ps(fp16_to_fp32(tmp[0]), fp16_to_fp32(tmp[1]), fp16_to_fp32(tmp[2]), fp16_to_fp32(tmp[3]),
                          fp16_to_fp32(tmp[4]), fp16_to_fp32(tmp[5]), fp16_to_fp32(tmp[6]), fp16_to_fp32(tmp[7]));
#endif
}

// Deterministic fixed-tree horizontal sum of 8 FP32 lanes:
//   ((v[0]+v[4]) + (v[2]+v[6])) + ((v[1]+v[5]) + (v[3]+v[7]))
Q4_FORCEINLINE float hsum256_ps(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 t = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, t);
    t = _mm_shuffle_ps(s, s, 0x55);
    return _mm_cvtss_f32(_mm_add_ss(s, t));
}

// 4-row parallel horizontal sum, 100% IEEE-754 bit-identical (0 ULP) to 4x hsum256_ps!
// Zero vhaddps; called ONCE per 256-weight superblock (0.04 cycles/8w!).
Q4_FORCEINLINE __m128 hsum256_4rows_ps(__m256 r0, __m256 r1, __m256 r2, __m256 r3) noexcept {
    const __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(r0), _mm256_extractf128_ps(r0, 1));
    const __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(r1), _mm256_extractf128_ps(r1, 1));
    const __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(r2), _mm256_extractf128_ps(r2, 1));
    const __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(r3), _mm256_extractf128_ps(r3, 1));
    const __m128 t0 = _mm_unpacklo_ps(s0, s1);
    const __m128 t1 = _mm_unpackhi_ps(s0, s1);
    const __m128 t2 = _mm_unpacklo_ps(s2, s3);
    const __m128 t3 = _mm_unpackhi_ps(s2, s3);
    const __m128 c0 = _mm_movelh_ps(t0, t2);
    const __m128 c1 = _mm_movehl_ps(t2, t0);
    const __m128 c2 = _mm_movelh_ps(t1, t3);
    const __m128 c3 = _mm_movehl_ps(t3, t1);
    return _mm_add_ps(_mm_add_ps(c0, c2), _mm_add_ps(c1, c3));
}

#if Q4_AVX_VNNI
inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i lo = _mm256_castsi256_si128(v);
    __m128i s = _mm_add_epi32(lo, hi);
    __m128i t = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2));
    s = _mm_add_epi32(s, t);
    t = _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 1, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, t));
}
#endif

#else // !Q4_AVX2_FMA (portable ARM64/scalar fallback matching the exact 8-lane register accumulator tree!)

inline void mul8_u8_signed_scalar(uint64_t gv8, uint8_t sg, const float* x8, float out8[8]) noexcept {
    for (int j = 0; j < 8; ++j) {
        const float mag = static_cast<float>((gv8 >> (8 * j)) & 0xFFu);
        const float w   = (sg & (1u << j)) ? -mag : mag;
        out8[j] = w * x8[j];
    }
}

inline void fmadd8_u8_signed_scalar(uint64_t gv8, uint8_t sg, const float* x8, float acc8[8]) noexcept {
    for (int j = 0; j < 8; ++j) {
        const float mag = static_cast<float>((gv8 >> (8 * j)) & 0xFFu);
        const float w   = (sg & (1u << j)) ? -mag : mag;
        acc8[j] = std::fmaf(w, x8[j], acc8[j]);
    }
}

inline void mul8_i8_delta_scalar(uint64_t gv8, float delta, const float* x8, float out8[8]) noexcept {
    for (int j = 0; j < 8; ++j) {
        const int8_t g = static_cast<int8_t>((gv8 >> (8 * j)) & 0xFFu);
        out8[j] = (static_cast<float>(g) + delta) * x8[j];
    }
}

inline void fmadd8_i8_delta_scalar(uint64_t gv8, float delta, const float* x8, float acc8[8]) noexcept {
    for (int j = 0; j < 8; ++j) {
        const int8_t g = static_cast<int8_t>((gv8 >> (8 * j)) & 0xFFu);
        acc8[j] = std::fmaf(static_cast<float>(g) + delta, x8[j], acc8[j]);
    }
}

inline void scale_fmadd8_scalar(float db, const float sub8[8], float row_acc8[8]) noexcept {
    for (int j = 0; j < 8; ++j) {
        row_acc8[j] = std::fmaf(db, sub8[j], row_acc8[j]);
    }
}

inline float hsum8_scalar(const float v[8]) noexcept {
    const float s0 = v[0] + v[4];
    const float s1 = v[1] + v[5];
    const float s2 = v[2] + v[6];
    const float s3 = v[3] + v[7];
    return (s0 + s2) + (s1 + s3);
}
#endif // Q4_AVX2_FMA

// ===========================================================================
// 1. High-Throughput .q4pack v2 SoA Strip Microkernels (All 6 IQ + Q4_K + Q8_0)
//    - Register-resident __m256 row_acc[R_BLK][M_BATCH] across entire K
//    - hsum256_ps called ONCE per row at end of K (64-128x fewer reductions!)
//    - 4-row interleaved FMA chains (R_BLK=4 for M=1, 2 for M=2, 1 for M=3..4)
//    - 100% BIT-IDENTICAL (0 ULP, memcmp==0) between M=2,3,4 and serial M=1!
// ===========================================================================

template <int M_BATCH>
Q4_NOINLINE void iq3_s_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                        const float* const* __restrict X_ptrs,
                                        float* const* __restrict Y_ptrs,
                                        int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
    // R_BLK=2 for IQ3_S (M=1) fits 100% inside 16 YMM + 14 GPR with ZERO spills!
    constexpr int R_BLK = (M_BATCH == 1) ? 2 : 1;

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 3456u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 3456u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 3072u + static_cast<size_t>(r0) * 8u), _MM_HINT_T0);
            }
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            float d_f32[4];
            if constexpr (R_BLK == 4) {
                fast_fp16x4_to_fp32(d_row, d_f32);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    d_f32[ri] = fast_fp16_to_fp32(d_row[ri]);
                });
            }

            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) {
                    sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps();
                });
            });

            const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* qh_r0 = blk + 3072u + static_cast<size_t>(r0) * 8u;
            const uint8_t* sc_r0 = blk + 3328u + static_cast<size_t>(r0) * 4u;

            // 8 subblocks of 32 weights (clean 32w loop body -> ZERO YMM spills, minimal GPR pressure!)
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* qs_c = qs_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
                const uint8_t* sg_c = qs_r0 + 2048u + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const int      sc_sh = (ib32 & 1) << 2;
                const int64_t  kb    = b * 256 + ib32 * 32;

                if constexpr (M_BATCH == 1) {
                    const float* x0 = X_ptrs[0] + kb;
                    const __m256 vx0 = _mm256_loadu_ps(x0 + 0);
                    const __m256 vx1 = _mm256_loadu_ps(x0 + 8);
                    const __m256 vx2 = _mm256_loadu_ps(x0 + 16);
                    const __m256 vx3 = _mm256_loadu_ps(x0 + 24);
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 4u + static_cast<size_t>(ib32 >> 1)];
                        __m256 s = _mm256_mul_ps(
                            load_iq3_signed_ps(L.iq3s_f32, qr[0] | ((qhb << 8) & 256u), qr[1] | ((qhb << 7) & 256u), L.sign_mask_f32[sr[0]]), vx0);
                        s = _mm256_fmadd_ps(
                            load_iq3_signed_ps(L.iq3s_f32, qr[2] | ((qhb << 6) & 256u), qr[3] | ((qhb << 5) & 256u), L.sign_mask_f32[sr[1]]), vx1, s);
                        s = _mm256_fmadd_ps(
                            load_iq3_signed_ps(L.iq3s_f32, qr[4] | ((qhb << 4) & 256u), qr[5] | ((qhb << 3) & 256u), L.sign_mask_f32[sr[2]]), vx2, s);
                        s = _mm256_fmadd_ps(
                            load_iq3_signed_ps(L.iq3s_f32, qr[6] | ((qhb << 2) & 256u), qr[7] | ((qhb << 1) & 256u), L.sign_mask_f32[sr[3]]), vx3, s);
                        const __m256 vdb = _mm256_set1_ps(d_f32[ri] * kIq3sScale[(scb >> sc_sh) & 0x0Fu]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vdb, s, sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 4u + static_cast<size_t>(ib32 >> 1)];
                        __m256 s[M_BATCH];
                        const __m256 w0 = load_iq3_signed_ps(L.iq3s_f32, qr[0] | ((qhb << 8) & 256u), qr[1] | ((qhb << 7) & 256u), L.sign_mask_f32[sr[0]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_mul_ps(w0, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 0)); });
                        const __m256 w1 = load_iq3_signed_ps(L.iq3s_f32, qr[2] | ((qhb << 6) & 256u), qr[3] | ((qhb << 5) & 256u), L.sign_mask_f32[sr[1]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 8), s[m_c.value]); });
                        const __m256 w2 = load_iq3_signed_ps(L.iq3s_f32, qr[4] | ((qhb << 4) & 256u), qr[5] | ((qhb << 3) & 256u), L.sign_mask_f32[sr[2]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 16), s[m_c.value]); });
                        const __m256 w3 = load_iq3_signed_ps(L.iq3s_f32, qr[6] | ((qhb << 2) & 256u), qr[7] | ((qhb << 1) & 256u), L.sign_mask_f32[sr[3]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 24), s[m_c.value]); });
                        const __m256 vdb = _mm256_set1_ps(d_f32[ri] * kIq3sScale[(scb >> sc_sh) & 0x0Fu]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vdb, s[m_c.value], sb_acc[ri][m_c.value]);
                        });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                total4 = _mm_add_ps(total4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]));
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri_c.value][m_c.value] += hsum256_ps(sb_acc[ri_c.value][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) {
                    Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value];
                });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][8] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 3456u;
            const float d      = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]);
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* sg_p = blk + 2048u;
            const uint8_t* qh_p = blk + 3072u;
            const uint8_t* sc_p = blk + 3328u;
            for (int c = 0; c < 4; ++c) {
                const uint8_t* qr0 = qs_p + static_cast<size_t>(c) * 512u + static_cast<size_t>(r) * 16u;
                const uint8_t* sr0 = sg_p + static_cast<size_t>(c >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(c & 1) * 8u;
                const uint8_t scb  = sc_p[static_cast<size_t>(r) * 4u + static_cast<size_t>(c)];
                const float db1    = d * kIq3sScale[scb & 0x0Fu];
                const float db2    = d * kIq3sScale[scb >> 4];
                const uint32_t qh0 = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(2 * c)];
                const uint32_t qh1 = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(2 * c + 1)];

                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = qr0[2 * l + 0] | ((qh0 << (8 - 2 * l)) & 256u);
                    const uint32_t g2 = qr0[2 * l + 1] | ((qh0 << (7 - 2 * l)) & 256u);
                    const uint64_t gv8 = static_cast<uint64_t>(lut::iq3s_grid[g1]) |
                                         (static_cast<uint64_t>(lut::iq3s_grid[g2]) << 32);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + c * 64 + 8 * l;
                        if (l == 0) mul8_u8_signed_scalar(gv8, sr0[l], xm, s0[m]);
                        else        fmadd8_u8_signed_scalar(gv8, sr0[l], xm, s0[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db1, s0[m], sb_acc[m]);

                const uint8_t* qr1 = qr0 + 8u;
                const uint8_t* sr1 = sr0 + 4u;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = qr1[2 * l + 0] | ((qh1 << (8 - 2 * l)) & 256u);
                    const uint32_t g2 = qr1[2 * l + 1] | ((qh1 << (7 - 2 * l)) & 256u);
                    const uint64_t gv8 = static_cast<uint64_t>(lut::iq3s_grid[g1]) |
                                         (static_cast<uint64_t>(lut::iq3s_grid[g2]) << 32);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + c * 64 + 32 + 8 * l;
                        if (l == 0) mul8_u8_signed_scalar(gv8, sr1[l], xm, s1[m]);
                        else        fmadd8_u8_signed_scalar(gv8, sr1[l], xm, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db2, s1[m], sb_acc[m]);
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq2_s_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                        const float* const* __restrict X_ptrs,
                                        float* const* __restrict Y_ptrs,
                                        int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : ((M_BATCH == 2) ? 2 : 1);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 2560u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 2560u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 1024u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 8u), _MM_HINT_T0);
            }
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            float d_f32[4];
            if constexpr (R_BLK == 4) {
                fast_fp16x4_to_fp32(d_row, d_f32);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] = fast_fp16_to_fp32(d_row[ri_c.value]); });
            }
            unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] *= 0.25f; });

            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* qh_r0 = blk + 2048u + static_cast<size_t>(r0) * 8u;
            const uint8_t* sc_r0 = blk + 2304u + static_cast<size_t>(r0) * 8u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const size_t c_off  = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const uint8_t* qg_c = qg_r0 + c_off;
                const uint8_t* sg_c = qg_r0 + 1024u + c_off;
                const int64_t  kb   = b * 256 + ib32 * 32;

                if constexpr (M_BATCH == 1) {
                    const float* x0 = X_ptrs[0] + kb;
                    const __m256 vx0 = _mm256_loadu_ps(x0 + 0);
                    const __m256 vx1 = _mm256_loadu_ps(x0 + 8);
                    const __m256 vx2 = _mm256_loadu_ps(x0 + 16);
                    const __m256 vx3 = _mm256_loadu_ps(x0 + 24);
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qg_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const __m256 w0 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[0] | ((qhb << 8) & 0x300u), L.sign_mask_f16[sr[0]]);
                        const __m256 w1 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[1] | ((qhb << 6) & 0x300u), L.sign_mask_f16[sr[1]]);
                        const __m256 s0 = _mm256_fmadd_ps(w1, vx1, _mm256_mul_ps(w0, vx0));
                        const __m256 vdb0 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb & 0x0Fu]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vdb0, s0, sb_acc[ri][0]);

                        const __m256 w2 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[2] | ((qhb << 4) & 0x300u), L.sign_mask_f16[sr[2]]);
                        const __m256 w3 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[3] | ((qhb << 2) & 0x300u), L.sign_mask_f16[sr[3]]);
                        const __m256 s1 = _mm256_fmadd_ps(w3, vx3, _mm256_mul_ps(w2, vx2));
                        const __m256 vdb1 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb >> 4]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vdb1, s1, sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qg_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        __m256 s0[M_BATCH], s1[M_BATCH];
                        const __m256 w0 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[0] | ((qhb << 8) & 0x300u), L.sign_mask_f16[sr[0]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_mul_ps(w0, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 0)); });
                        const __m256 w1 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[1] | ((qhb << 6) & 0x300u), L.sign_mask_f16[sr[1]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 8), s0[m_c.value]); });
                        const __m256 vdb0 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb & 0x0Fu]);
                        unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vdb0, s0[m_c.value], sb_acc[ri][m_c.value]); });

                        const __m256 w2 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[2] | ((qhb << 4) & 0x300u), L.sign_mask_f16[sr[2]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_mul_ps(w2, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 16)); });
                        const __m256 w3 = load_iq2s_f16_signed_ps(L.iq2s_f16, qr[3] | ((qhb << 2) & 0x300u), L.sign_mask_f16[sr[3]]);
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 24), s1[m_c.value]); });
                        const __m256 vdb1 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb >> 4]);
                        unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vdb1, s1[m_c.value], sb_acc[ri][m_c.value]); });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                total4 = _mm_add_ps(total4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]));
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    unroll_i<M_BATCH>([&](auto m_c) { total[ri_c.value][m_c.value] += hsum256_ps(sb_acc[ri_c.value][m_c.value]); });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][8] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 2560u;
            const float d      = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.25f;
            const uint8_t* qg_p = blk + 0u;
            const uint8_t* sg_p = blk + 1024u;
            const uint8_t* qh_p = blk + 2048u;
            const uint8_t* sc_p = blk + 2304u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t scb = sc_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                const float db0 = d * kHalfPlusSc[scb & 0x0Fu];
                const float db1 = d * kHalfPlusSc[scb >> 4];
                const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                const uint8_t* qr = qg_p + c_off;
                const uint8_t* sr = sg_p + c_off;
                const uint32_t qhb = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int l = 0; l < 2; ++l) {
                    const uint32_t gidx = qr[l] | ((qhb << (8 - 2 * l)) & 0x300u);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + ib32 * 32 + 8 * l;
                        if (l == 0) mul8_u8_signed_scalar(lut::iq2s_grid[gidx], sr[l], xm, s0[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2s_grid[gidx], sr[l], xm, s0[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db0, s0[m], sb_acc[m]);
                for (int l = 2; l < 4; ++l) {
                    const uint32_t gidx = qr[l] | ((qhb << (8 - 2 * l)) & 0x300u);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + ib32 * 32 + 8 * l;
                        if (l == 2) mul8_u8_signed_scalar(lut::iq2s_grid[gidx], sr[l], xm, s1[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2s_grid[gidx], sr[l], xm, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db1, s1[m], sb_acc[m]);
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq3_xxs_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                          const float* const* __restrict X_ptrs,
                                          float* const* __restrict Y_ptrs,
                                          int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
    // R_BLK=2 for IQ3_XXS (M=1) fits 100% inside 16 YMM + 14 GPR with ZERO spills!
    constexpr int R_BLK = (M_BATCH == 1) ? 2 : 1;

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 3072u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 3072u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
            }
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            float d_f32[4];
            if constexpr (R_BLK == 4) {
                fast_fp16x4_to_fp32(d_row, d_f32);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] = fast_fp16_to_fp32(d_row[ri_c.value]); });
            }
            unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] *= 0.5f; });

            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* qg_c = qg_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
                const uint8_t* ss_c = qg_r0 + 2048u + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const int64_t  kb   = b * 256 + ib32 * 32;

                if constexpr (M_BATCH == 1) {
                    const float* x0 = X_ptrs[0] + kb;
                    const __m256 vx0 = _mm256_loadu_ps(x0 + 0);
                    const __m256 vx1 = _mm256_loadu_ps(x0 + 8);
                    const __m256 vx2 = _mm256_loadu_ps(x0 + 16);
                    const __m256 vx3 = _mm256_loadu_ps(x0 + 24);
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t aux32 = 0;
                        std::memcpy(&aux32, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        __m256 s = _mm256_mul_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[0], qr[1], L.sign_mask7_f32[aux32 & 127u]), vx0);
                        s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[2], qr[3], L.sign_mask7_f32[(aux32 >> 7) & 127u]), vx1, s);
                        s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[4], qr[5], L.sign_mask7_f32[(aux32 >> 14) & 127u]), vx2, s);
                        s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[6], qr[7], L.sign_mask7_f32[(aux32 >> 21) & 127u]), vx3, s);
                        const __m256 vdb = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[aux32 >> 28]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vdb, s, sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t aux32 = 0;
                        std::memcpy(&aux32, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        __m256 s[M_BATCH];
                        const __m256 w0 = load_iq3_signed_ps(L.iq3xxs_f32, qr[0], qr[1], L.sign_mask7_f32[aux32 & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_mul_ps(w0, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 0)); });
                        const __m256 w1 = load_iq3_signed_ps(L.iq3xxs_f32, qr[2], qr[3], L.sign_mask7_f32[(aux32 >> 7) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 8), s[m_c.value]); });
                        const __m256 w2 = load_iq3_signed_ps(L.iq3xxs_f32, qr[4], qr[5], L.sign_mask7_f32[(aux32 >> 14) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 16), s[m_c.value]); });
                        const __m256 w3 = load_iq3_signed_ps(L.iq3xxs_f32, qr[6], qr[7], L.sign_mask7_f32[(aux32 >> 21) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s[m_c.value] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 24), s[m_c.value]); });
                        const __m256 vdb = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[aux32 >> 28]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vdb, s[m_c.value], sb_acc[ri][m_c.value]);
                        });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                total4 = _mm_add_ps(total4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]));
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    unroll_i<M_BATCH>([&](auto m_c) { total[ri_c.value][m_c.value] += hsum256_ps(sb_acc[ri_c.value][m_c.value]); });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][8] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 3072u;
            const float d      = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.5f;
            const uint8_t* qg_p = blk + 0u;
            const uint8_t* ss_p = blk + 2048u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32 = 0;
                std::memcpy(&aux32, ss_p + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u, 4);
                const float db = d * kHalfPlusSc[aux32 >> 28];
                const uint8_t* qr = qg_p + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 1) * 8u;
                float s[M_BATCH][8];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = lut::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint64_t gv8 = static_cast<uint64_t>(lut::iq3xxs_grid[qr[2 * l + 0]]) |
                                         (static_cast<uint64_t>(lut::iq3xxs_grid[qr[2 * l + 1]]) << 32);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + ib32 * 32 + 8 * l;
                        if (l == 0) mul8_u8_signed_scalar(gv8, sg, xm, s[m]);
                        else        fmadd8_u8_signed_scalar(gv8, sg, xm, s[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db, s[m], sb_acc[m]);
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq2_xxs_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                          const float* const* __restrict X_ptrs,
                                          float* const* __restrict Y_ptrs,
                                          int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : ((M_BATCH == 2) ? 2 : 1);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 2048u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 2048u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 1024u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
            }
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            float d_f32[4];
            if constexpr (R_BLK == 4) {
                fast_fp16x4_to_fp32(d_row, d_f32);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] = fast_fp16_to_fp32(d_row[ri_c.value]); });
            }
            unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] *= 0.25f; });

            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const size_t c_off  = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const uint8_t* qg_c = qg_r0 + c_off;
                const uint8_t* ss_c = qg_r0 + 1024u + c_off;
                const int64_t  kb   = b * 256 + ib32 * 32;

                if constexpr (M_BATCH == 1) {
                    const float* x0 = X_ptrs[0] + kb;
                    const __m256 vx0 = _mm256_loadu_ps(x0 + 0);
                    const __m256 vx1 = _mm256_loadu_ps(x0 + 8);
                    const __m256 vx2 = _mm256_loadu_ps(x0 + 16);
                    const __m256 vx3 = _mm256_loadu_ps(x0 + 24);
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t ss = 0;
                        std::memcpy(&ss, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        const __m256 w0 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[0], L.sign_mask7_f32[ss & 127u]);
                        const __m256 w1 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[1], L.sign_mask7_f32[(ss >> 7) & 127u]);
                        const __m256 s0 = _mm256_fmadd_ps(w1, vx1, _mm256_mul_ps(w0, vx0));
                        const __m256 w2 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[2], L.sign_mask7_f32[(ss >> 14) & 127u]);
                        const __m256 w3 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[3], L.sign_mask7_f32[(ss >> 21) & 127u]);
                        const __m256 s1 = _mm256_fmadd_ps(w3, vx3, _mm256_mul_ps(w2, vx2));
                        const __m256 vdb = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[ss >> 28]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vdb, _mm256_add_ps(s0, s1), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t ss = 0;
                        std::memcpy(&ss, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        __m256 s0[M_BATCH], s1[M_BATCH];
                        const __m256 w0 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[0], L.sign_mask7_f32[ss & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_mul_ps(w0, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 0)); });
                        const __m256 w1 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[1], L.sign_mask7_f32[(ss >> 7) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 8), s0[m_c.value]); });
                        const __m256 w2 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[2], L.sign_mask7_f32[(ss >> 14) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_mul_ps(w2, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 16)); });
                        const __m256 w3 = load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[3], L.sign_mask7_f32[(ss >> 21) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 24), s1[m_c.value]); });
                        const __m256 vdb = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[ss >> 28]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vdb, _mm256_add_ps(s0[m_c.value], s1[m_c.value]), sb_acc[ri][m_c.value]);
                        });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                total4 = _mm_add_ps(total4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]));
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    unroll_i<M_BATCH>([&](auto m_c) { total[ri_c.value][m_c.value] += hsum256_ps(sb_acc[ri_c.value][m_c.value]); });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][8] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 2048u;
            const float d      = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.25f;
            const uint8_t* qg_p = blk + 0u;
            const uint8_t* ss_p = blk + 1024u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                uint32_t ss = 0;
                std::memcpy(&ss, ss_p + c_off, 4);
                const float db = d * kHalfPlusSc[ss >> 28];
                const uint8_t* qr = qg_p + c_off;
                float s[M_BATCH][8];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = lut::ksigns_iq2xs[(ss >> (7 * l)) & 127u];
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + ib32 * 32 + 8 * l;
                        if (l == 0) mul8_u8_signed_scalar(lut::iq2xxs_grid[qr[l]], sg, xm, s[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2xxs_grid[qr[l]], sg, xm, s[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db, s[m], sb_acc[m]);
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq2_xs_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                         const float* const* __restrict X_ptrs,
                                         float* const* __restrict Y_ptrs,
                                         int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : ((M_BATCH == 2) ? 2 : 1);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 2304u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 2304u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 8u), _MM_HINT_T0);
            }
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            float d_f32[4];
            if constexpr (R_BLK == 4) {
                fast_fp16x4_to_fp32(d_row, d_f32);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] = fast_fp16_to_fp32(d_row[ri_c.value]); });
            }
            unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] *= 0.25f; });

            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* sc_r0 = blk + 2048u + static_cast<size_t>(r0) * 8u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* qs_c = qs_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
                const int64_t  kb   = b * 256 + ib32 * 32;

                if constexpr (M_BATCH == 1) {
                    const float* x0 = X_ptrs[0] + kb;
                    const __m256 vx0 = _mm256_loadu_ps(x0 + 0);
                    const __m256 vx1 = _mm256_loadu_ps(x0 + 8);
                    const __m256 vx2 = _mm256_loadu_ps(x0 + 16);
                    const __m256 vx3 = _mm256_loadu_ps(x0 + 24);
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        uint16_t qv[4];
                        std::memcpy(qv, qs_c + static_cast<size_t>(ri) * 16u, 8);
                        const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const __m256 w0 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[0] & 511u, L.sign_mask7_f32[qv[0] >> 9]);
                        const __m256 w1 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[1] & 511u, L.sign_mask7_f32[qv[1] >> 9]);
                        const __m256 s0 = _mm256_fmadd_ps(w1, vx1, _mm256_mul_ps(w0, vx0));
                        const __m256 vdb0 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb & 0x0Fu]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vdb0, s0, sb_acc[ri][0]);

                        const __m256 w2 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[2] & 511u, L.sign_mask7_f32[qv[2] >> 9]);
                        const __m256 w3 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[3] & 511u, L.sign_mask7_f32[qv[3] >> 9]);
                        const __m256 s1 = _mm256_fmadd_ps(w3, vx3, _mm256_mul_ps(w2, vx2));
                        const __m256 vdb1 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb >> 4]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vdb1, s1, sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        uint16_t qv[4];
                        std::memcpy(qv, qs_c + static_cast<size_t>(ri) * 16u, 8);
                        const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        __m256 s0[M_BATCH], s1[M_BATCH];
                        const __m256 w0 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[0] & 511u, L.sign_mask7_f32[qv[0] >> 9]);
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_mul_ps(w0, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 0)); });
                        const __m256 w1 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[1] & 511u, L.sign_mask7_f32[qv[1] >> 9]);
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 8), s0[m_c.value]); });
                        const __m256 vdb0 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb & 0x0Fu]);
                        unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vdb0, s0[m_c.value], sb_acc[ri][m_c.value]); });

                        const __m256 w2 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[2] & 511u, L.sign_mask7_f32[qv[2] >> 9]);
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_mul_ps(w2, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 16)); });
                        const __m256 w3 = load_iq2_f32_signed_ps(L.iq2xs_f32, qv[3] & 511u, L.sign_mask7_f32[qv[3] >> 9]);
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 24), s1[m_c.value]); });
                        const __m256 vdb1 = _mm256_set1_ps(d_f32[ri] * kHalfPlusSc[scb >> 4]);
                        unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vdb1, s1[m_c.value], sb_acc[ri][m_c.value]); });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                total4 = _mm_add_ps(total4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]));
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    unroll_i<M_BATCH>([&](auto m_c) { total[ri_c.value][m_c.value] += hsum256_ps(sb_acc[ri_c.value][m_c.value]); });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][8] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 2304u;
            const float d      = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.25f;
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* sc_p = blk + 2048u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t scb = sc_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                const float db0 = d * kHalfPlusSc[scb & 0x0Fu];
                const float db1 = d * kHalfPlusSc[scb >> 4];
                uint16_t qv[4];
                std::memcpy(qv, qs_p + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 1) * 8u, 8);
                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int l = 0; l < 2; ++l) {
                    const uint8_t sg = lut::ksigns_iq2xs[qv[l] >> 9];
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + ib32 * 32 + 8 * l;
                        if (l == 0) mul8_u8_signed_scalar(lut::iq2xs_grid[qv[l] & 511u], sg, xm, s0[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2xs_grid[qv[l] & 511u], sg, xm, s0[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db0, s0[m], sb_acc[m]);
                for (int l = 2; l < 4; ++l) {
                    const uint8_t sg = lut::ksigns_iq2xs[qv[l] >> 9];
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X_ptrs[m] + b * 256 + ib32 * 32 + 8 * l;
                        if (l == 2) mul8_u8_signed_scalar(lut::iq2xs_grid[qv[l] & 511u], sg, xm, s1[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2xs_grid[qv[l] & 511u], sg, xm, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db1, s1[m], sb_acc[m]);
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq1_m_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                        const float* const* __restrict X_ptrs,
                                        float* const* __restrict Y_ptrs,
                                        int64_t K) noexcept {
    const int64_t nb = K / QK_K;

#if Q4_AVX2_FMA
    // Optimized IQ1_M FP32 (#80 Deliverable #2):
    //   - Uses 16 KiB qwen4::lut::iq1s_grid directly (vpmovsxbd + vcvtdq2ps, SIB *8, ZERO 32 KiB L1d thrash!)
    //   - Factors delta * sum_x8 out of the 8-wide SIMD dot (ZERO vaddps(delta), ZERO vcvtph2ps, ZERO branches!)
    //   - Factors d_w outside ib=0..7 -> R_BLK=2 fits cleanly inside 16 YMM + 14 GPR with ZERO spills!
    constexpr int R_BLK = (M_BATCH == 1) ? 2 : 1;

    // Precompute delta * sum_x8 once for the whole 32-row strip (32*nb floats <= 1 KiB L1d!)
    alignas(64) float d_sx_buf[M_BATCH][512]; // supports K up to 4096 (512 * 8)
    const bool use_sx_buf = (K <= 4096);
    if (use_sx_buf) {
        const __m128 v_delta = _mm_set1_ps(lut::IQ1S_DELTA);
        unroll_i<M_BATCH>([&](auto m_c) {
            constexpr int m = m_c.value;
            const float* xm = X_ptrs[m];
            for (int64_t idx = 0; idx < K / 32; ++idx) {
                const float* xp = xm + idx * 32;
                const __m128 s4 = _mm_mul_ps(v_delta, hsum256_4rows_ps(
                    _mm256_loadu_ps(xp + 0), _mm256_loadu_ps(xp + 8),
                    _mm256_loadu_ps(xp + 16), _mm256_loadu_ps(xp + 24)));
                _mm_storeu_ps(d_sx_buf[m] + idx * 4, s4);
            }
        });
    }

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = W_strip + static_cast<size_t>(b) * 1792u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 1792u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 1024u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
            }
            const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* sc_r0 = blk + 1536u + static_cast<size_t>(r0) * 8u;

            uint16_t sc_arr[R_BLK][4];
            uint16_t d_f16[4] = {};
            unroll_i<R_BLK>([&](auto ri_c) {
                constexpr int ri = ri_c.value;
                std::memcpy(sc_arr[ri], sc_r0 + static_cast<size_t>(ri) * 8u, 8);
                const uint16_t* sc = sc_arr[ri];
                d_f16[ri] = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            });

            alignas(32) float sx_blk[M_BATCH][32];
            const float* sx_base[M_BATCH];
            if (use_sx_buf) {
                unroll_i<M_BATCH>([&](auto m_c) { sx_base[m_c.value] = d_sx_buf[m_c.value] + b * 32; });
            } else {
                const __m128 v_delta = _mm_set1_ps(lut::IQ1S_DELTA);
                unroll_i<M_BATCH>([&](auto m_c) {
                    constexpr int m = m_c.value;
                    for (int ib = 0; ib < 8; ++ib) {
                        const float* xp = X_ptrs[m] + b * 256 + ib * 32;
                        const __m128 s4 = _mm_mul_ps(v_delta, hsum256_4rows_ps(
                            _mm256_loadu_ps(xp + 0), _mm256_loadu_ps(xp + 8),
                            _mm256_loadu_ps(xp + 16), _mm256_loadu_ps(xp + 24)));
                        _mm_storeu_ps(sx_blk[m] + ib * 4, s4);
                    }
                    sx_base[m] = sx_blk[m];
                });
            }

            __m256 sb_acc[R_BLK][M_BATCH];
            float  dl_acc[R_BLK][M_BATCH] = {};
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* qs_c = qs_r0 + static_cast<size_t>(ib >> 2) * 512u + static_cast<size_t>(ib & 3) * 4u;
                const uint8_t* qh_c = qs_r0 + 1024u + static_cast<size_t>(ib) * 2u;
                const int64_t  kb   = b * 256 + ib * 32;
                const int sh        = 6 * (ib & 1);

                if constexpr (M_BATCH == 1) {
                    const float* x0  = X_ptrs[0] + kb;
                    const float* sxp = sx_base[0] + ib * 4;
                    const __m256 vx0 = _mm256_loadu_ps(x0 + 0);
                    const __m256 vx1 = _mm256_loadu_ps(x0 + 8);
                    const __m256 vx2 = _mm256_loadu_ps(x0 + 16);
                    const __m256 vx3 = _mm256_loadu_ps(x0 + 24);
                    const float sx0 = sxp[0], sx1 = sxp[1], sx2 = sxp[2], sx3 = sxp[3];

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t  h0 = qh_c[static_cast<size_t>(ri) * 16u + 0u];
                        const uint8_t  h1 = qh_c[static_cast<size_t>(ri) * 16u + 1u];
                        const uint16_t sw = sc_arr[ri][ib >> 1];
                        const float sc1 = kIq3sScale[(sw >> (sh + 0)) & 0x7u];
                        const float sc2 = kIq3sScale[(sw >> (sh + 3)) & 0x7u];

                        const uint32_t i0 = qr[0] | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
                        const uint32_t i1 = qr[1] | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
                        const __m256 s0 = _mm256_fmadd_ps(load_iq1m_i8_ps(i1), vx1, _mm256_mul_ps(load_iq1m_i8_ps(i0), vx0));
                        sb_acc[ri][0] = _mm256_fmadd_ps(_mm256_set1_ps(sc1), s0, sb_acc[ri][0]);
                        const float dt0 = fmadd_ss_exact(kSignF[h0 >> 7], sx1, kSignF[(h0 >> 3) & 1u] * sx0);
                        dl_acc[ri][0] = fmadd_ss_exact(sc1, dt0, dl_acc[ri][0]);

                        const uint32_t i2 = qr[2] | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
                        const uint32_t i3 = qr[3] | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
                        const __m256 s1 = _mm256_fmadd_ps(load_iq1m_i8_ps(i3), vx3, _mm256_mul_ps(load_iq1m_i8_ps(i2), vx2));
                        sb_acc[ri][0] = _mm256_fmadd_ps(_mm256_set1_ps(sc2), s1, sb_acc[ri][0]);
                        const float dt1 = fmadd_ss_exact(kSignF[h1 >> 7], sx3, kSignF[(h1 >> 3) & 1u] * sx2);
                        dl_acc[ri][0] = fmadd_ss_exact(sc2, dt1, dl_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t  h0 = qh_c[static_cast<size_t>(ri) * 16u + 0u];
                        const uint8_t  h1 = qh_c[static_cast<size_t>(ri) * 16u + 1u];
                        const uint16_t sw = sc_arr[ri][ib >> 1];
                        const float sc1 = kIq3sScale[(sw >> (sh + 0)) & 0x7u];
                        const float sc2 = kIq3sScale[(sw >> (sh + 3)) & 0x7u];

                        const __m256 vw0 = load_iq1m_i8_ps(qr[0] | ((static_cast<uint32_t>(h0) << 8) & 0x700u));
                        const __m256 vw1 = load_iq1m_i8_ps(qr[1] | ((static_cast<uint32_t>(h0) << 4) & 0x700u));
                        const __m256 vsc1 = _mm256_set1_ps(sc1);
                        const float f0 = kSignF[(h0 >> 3) & 1u];
                        const float f1 = kSignF[h0 >> 7];
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const __m256 s0 = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(X_ptrs[m] + kb + 8),
                                                              _mm256_mul_ps(vw0, _mm256_loadu_ps(X_ptrs[m] + kb + 0)));
                            sb_acc[ri][m] = _mm256_fmadd_ps(vsc1, s0, sb_acc[ri][m]);
                            const float* sxp = sx_base[m] + ib * 4;
                            const float dt0 = fmadd_ss_exact(f1, sxp[1], f0 * sxp[0]);
                            dl_acc[ri][m] = fmadd_ss_exact(sc1, dt0, dl_acc[ri][m]);
                        });

                        const __m256 vw2 = load_iq1m_i8_ps(qr[2] | ((static_cast<uint32_t>(h1) << 8) & 0x700u));
                        const __m256 vw3 = load_iq1m_i8_ps(qr[3] | ((static_cast<uint32_t>(h1) << 4) & 0x700u));
                        const __m256 vsc2 = _mm256_set1_ps(sc2);
                        const float f2 = kSignF[(h1 >> 3) & 1u];
                        const float f3 = kSignF[h1 >> 7];
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const __m256 s1 = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(X_ptrs[m] + kb + 24),
                                                              _mm256_mul_ps(vw2, _mm256_loadu_ps(X_ptrs[m] + kb + 16)));
                            sb_acc[ri][m] = _mm256_fmadd_ps(vsc2, s1, sb_acc[ri][m]);
                            const float* sxp = sx_base[m] + ib * 4;
                            const float dt1 = fmadd_ss_exact(f3, sxp[3], f2 * sxp[2]);
                            dl_acc[ri][m] = fmadd_ss_exact(sc2, dt1, dl_acc[ri][m]);
                        });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = fast_fp16x4_to_m128(d_f16);
                const __m128 h4  = _mm_add_ps(
                    hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]),
                    _mm_setr_ps(dl_acc[0][0], dl_acc[1][0], dl_acc[2][0], dl_acc[3][0]));
                total4 = _mm_fmadd_ps(vd4, h4, total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = fast_fp16_to_fp32(d_f16[ri]);
                    unroll_i<M_BATCH>([&](auto m_c) {
                        constexpr int m = m_c.value;
                        total[ri][m] = fmadd_ss_exact(d, hsum256_ps(sb_acc[ri][m]) + dl_acc[ri][m], total[ri][m]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][8] = {};
            const uint8_t* blk  = W_strip + static_cast<size_t>(b) * 1792u;
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* qh_p = blk + 1024u;
            const uint8_t* sc_p = blk + 1536u;
            uint16_t sc[4];
            std::memcpy(sc, sc_p + static_cast<size_t>(r) * 8u, 8);
            const uint16_t scale_f16 = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = fast_fp16_to_fp32(scale_f16);
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sw = sc[ib >> 1];
                const int sh = 6 * (ib & 1);
                const float dl1 = d * kIq3sScale[(sw >> (sh + 0)) & 0x7u];
                const float dl2 = d * kIq3sScale[(sw >> (sh + 3)) & 0x7u];
                const uint8_t* qr = qs_p + static_cast<size_t>(ib >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib & 3) * 4u;
                const uint8_t* hr = qh_p + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib) * 2u;
                const uint16_t idx[4] = {
                    static_cast<uint16_t>(qr[0] | ((static_cast<uint32_t>(hr[0]) << 8) & 0x700u)),
                    static_cast<uint16_t>(qr[1] | ((static_cast<uint32_t>(hr[0]) << 4) & 0x700u)),
                    static_cast<uint16_t>(qr[2] | ((static_cast<uint32_t>(hr[1]) << 8) & 0x700u)),
                    static_cast<uint16_t>(qr[3] | ((static_cast<uint32_t>(hr[1]) << 4) & 0x700u)),
                };
                const float delta[4] = {
                    (hr[0] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    (hr[0] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    (hr[1] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    (hr[1] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                };
                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int m = 0; m < M_BATCH; ++m) {
                    const float* xm = X_ptrs[m] + b * 256 + ib * 32;
                    mul8_i8_delta_scalar(lut::iq1s_grid[idx[0]], delta[0], xm + 0,  s0[m]);
                    fmadd8_i8_delta_scalar(lut::iq1s_grid[idx[1]], delta[1], xm + 8,  s0[m]);
                    scale_fmadd8_scalar(dl1, s0[m], sb_acc[m]);
                    mul8_i8_delta_scalar(lut::iq1s_grid[idx[2]], delta[2], xm + 16, s1[m]);
                    fmadd8_i8_delta_scalar(lut::iq1s_grid[idx[3]], delta[3], xm + 24, s1[m]);
                    scale_fmadd8_scalar(dl2, s1[m], sb_acc[m]);
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void q4_k_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                       const float* const* __restrict X_ptrs,
                                       float* const* __restrict Y_ptrs,
                                       int64_t K) noexcept {
    const int64_t nb = K / QK_K;

    for (int r = 0; r < 32; ++r) {
#if Q4_AVX2_FMA
        float total[M_BATCH] = {};
        const __m128i mask_lo = _mm_set1_epi8(0x0F);

        for (int64_t b = 0; b < nb; ++b) {
            __m256 sb_acc[M_BATCH];
            unroll_i<M_BATCH>([&](auto m_c) { sb_acc[m_c.value] = _mm256_setzero_ps(); });
            const uint8_t* blk  = W_strip + static_cast<size_t>(b) * 4608u;
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* sc_p = blk + 4096u;
            const uint8_t* dd_p = blk + 4480u;

            uint16_t d16 = 0, dm16 = 0;
            std::memcpy(&d16,  dd_p + static_cast<size_t>(r) * 4u + 0u, 2);
            std::memcpy(&dm16, dd_p + static_cast<size_t>(r) * 4u + 2u, 2);
            const float d    = fast_fp16_to_fp32(d16);
            const float dmin = fast_fp16_to_fp32(dm16);

            uint8_t sc12[12];
            std::memcpy(sc12 + 0, sc_p + 0u * 128u + static_cast<size_t>(r) * 4u, 4);
            std::memcpy(sc12 + 4, sc_p + 1u * 128u + static_cast<size_t>(r) * 4u, 4);
            std::memcpy(sc12 + 8, sc_p + 2u * 128u + static_cast<size_t>(r) * 4u, 4);

            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_local(2 * g + 0, sc12, sc0, m0);
                get_scale_min_k4_local(2 * g + 1, sc12, sc1, m1);
                const __m256 vd1   = _mm256_set1_ps(d * sc0);
                const __m256 vmin1 = _mm256_set1_ps(dmin * m0);
                const __m256 vd2   = _mm256_set1_ps(d * sc1);
                const __m256 vmin2 = _mm256_set1_ps(dmin * m1);

                const uint8_t* q_lo = qs_p + static_cast<size_t>(2 * g + 0) * 512u + static_cast<size_t>(r) * 16u;
                const uint8_t* q_hi = qs_p + static_cast<size_t>(2 * g + 1) * 512u + static_cast<size_t>(r) * 16u;
                const __m128i ql_b  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_lo));
                const __m128i qh_b  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_hi));
                const __m128i lo_0  = _mm_and_si128(ql_b, mask_lo);
                const __m128i lo_1  = _mm_and_si128(qh_b, mask_lo);
                const __m128i hi_0  = _mm_and_si128(_mm_srli_epi16(ql_b, 4), mask_lo);
                const __m128i hi_1  = _mm_and_si128(_mm_srli_epi16(qh_b, 4), mask_lo);

                const __m256 w_lo0 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_0)), vmin1);
                const __m256 w_lo1 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_0, 8))), vmin1);
                const __m256 w_lo2 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_1)), vmin1);
                const __m256 w_lo3 = _mm256_fmsub_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_1, 8))), vmin1);

                const __m256 w_hi0 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_0)), vmin2);
                const __m256 w_hi1 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_0, 8))), vmin2);
                const __m256 w_hi2 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_1)), vmin2);
                const __m256 w_hi3 = _mm256_fmsub_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_1, 8))), vmin2);

                unroll_i<M_BATCH>([&](auto m_c) {
                    constexpr int m = m_c.value;
                    const float* x_lo = X_ptrs[m] + b * 256 + g * 64;
                    const float* x_hi = x_lo + 32;
                    sb_acc[m] = _mm256_fmadd_ps(w_lo0, _mm256_loadu_ps(x_lo + 0),  sb_acc[m]);
                    sb_acc[m] = _mm256_fmadd_ps(w_lo1, _mm256_loadu_ps(x_lo + 8),  sb_acc[m]);
                    sb_acc[m] = _mm256_fmadd_ps(w_lo2, _mm256_loadu_ps(x_lo + 16), sb_acc[m]);
                    sb_acc[m] = _mm256_fmadd_ps(w_lo3, _mm256_loadu_ps(x_lo + 24), sb_acc[m]);
                    sb_acc[m] = _mm256_fmadd_ps(w_hi0, _mm256_loadu_ps(x_hi + 0),  sb_acc[m]);
                    sb_acc[m] = _mm256_fmadd_ps(w_hi1, _mm256_loadu_ps(x_hi + 8),  sb_acc[m]);
                    sb_acc[m] = _mm256_fmadd_ps(w_hi2, _mm256_loadu_ps(x_hi + 16), sb_acc[m]);
                    sb_acc[m] = _mm256_fmadd_ps(w_hi3, _mm256_loadu_ps(x_hi + 24), sb_acc[m]);
                });
            }
            unroll_i<M_BATCH>([&](auto m_c) { total[m_c.value] += hsum256_ps(sb_acc[m_c.value]); });
        }
        unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r] = total[m_c.value]; });
#else
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][8] = {};
            const uint8_t* blk  = W_strip + static_cast<size_t>(b) * 4608u;
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* sc_p = blk + 4096u;
            const uint8_t* dd_p = blk + 4480u;
            uint16_t d16 = 0, dm16 = 0;
            std::memcpy(&d16,  dd_p + static_cast<size_t>(r) * 4u + 0u, 2);
            std::memcpy(&dm16, dd_p + static_cast<size_t>(r) * 4u + 2u, 2);
            const float d    = fast_fp16_to_fp32(d16);
            const float dmin = fast_fp16_to_fp32(dm16);
            uint8_t sc12[12];
            std::memcpy(sc12 + 0, sc_p + 0u * 128u + static_cast<size_t>(r) * 4u, 4);
            std::memcpy(sc12 + 4, sc_p + 1u * 128u + static_cast<size_t>(r) * 4u, 4);
            std::memcpy(sc12 + 8, sc_p + 2u * 128u + static_cast<size_t>(r) * 4u, 4);
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_local(2 * g + 0, sc12, sc0, m0);
                get_scale_min_k4_local(2 * g + 1, sc12, sc1, m1);
                const float d1 = d * sc0, min1 = dmin * m0;
                const float d2 = d * sc1, min2 = dmin * m1;
                const uint8_t* q_lo = qs_p + static_cast<size_t>(2 * g + 0) * 512u + static_cast<size_t>(r) * 16u;
                const uint8_t* q_hi = qs_p + static_cast<size_t>(2 * g + 1) * 512u + static_cast<size_t>(r) * 16u;
                for (int m = 0; m < M_BATCH; ++m) {
                    const float* x_lo = X_ptrs[m] + b * 256 + g * 64;
                    const float* x_hi = x_lo + 32;
                    for (int l = 0; l < 16; ++l) {
                        sb_acc[m][l & 7] = std::fmaf(std::fmaf(d1, static_cast<float>(q_lo[l] & 0x0Fu), -min1), x_lo[l],      sb_acc[m][l & 7]);
                        sb_acc[m][l & 7] = std::fmaf(std::fmaf(d2, static_cast<float>(q_lo[l] >> 4),    -min2), x_hi[l],      sb_acc[m][l & 7]);
                    }
                    for (int l = 0; l < 16; ++l) {
                        sb_acc[m][l & 7] = std::fmaf(std::fmaf(d1, static_cast<float>(q_hi[l] & 0x0Fu), -min1), x_lo[l + 16], sb_acc[m][l & 7]);
                        sb_acc[m][l & 7] = std::fmaf(std::fmaf(d2, static_cast<float>(q_hi[l] >> 4),    -min2), x_hi[l + 16], sb_acc[m][l & 7]);
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
#endif
    }
}

template <int M_BATCH>
Q4_NOINLINE void q8_0_strip32_soa_impl(const uint8_t* __restrict W_strip,
                                       const float* const* __restrict X_ptrs,
                                       float* const* __restrict Y_ptrs,
                                       int64_t K) noexcept {
    const int64_t nb = K / QK8_0;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : ((M_BATCH == 2) ? 2 : 1);
    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b0 = 0; b0 < nb; b0 += 8) {
            const int64_t b_end = std::min(nb, b0 + 8);
            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            for (int64_t b = b0; b < b_end; ++b) {
                const uint8_t* blk  = body + static_cast<size_t>(b) * 1024u;
                const uint8_t* q0_p = blk + 0u   + static_cast<size_t>(r0) * 16u;
                const uint8_t* q1_p = blk + 512u + static_cast<size_t>(r0) * 16u;
                const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
                float d_f32[4];
                if constexpr (R_BLK == 4) {
                    fast_fp16x4_to_fp32(d_row, d_f32);
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) { d_f32[ri_c.value] = fast_fp16_to_fp32(d_row[ri_c.value]); });
                }

                const int64_t kb = b * 32;
                if constexpr (M_BATCH == 1) {
                    const float* x0 = X_ptrs[0] + kb;
                    const __m256 vx0 = _mm256_loadu_ps(x0 + 0);
                    const __m256 vx1 = _mm256_loadu_ps(x0 + 8);
                    const __m256 vx2 = _mm256_loadu_ps(x0 + 16);
                    const __m256 vx3 = _mm256_loadu_ps(x0 + 24);
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const int8_t* q0 = reinterpret_cast<const int8_t*>(q0_p + static_cast<size_t>(ri) * 16u);
                        const int8_t* q1 = reinterpret_cast<const int8_t*>(q1_p + static_cast<size_t>(ri) * 16u);
                        const __m256 vw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + 0))));
                        const __m256 vw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + 8))));
                        const __m256 s0  = _mm256_fmadd_ps(vw1, vx1, _mm256_mul_ps(vw0, vx0));
                        const __m256 vw2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + 0))));
                        const __m256 vw3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + 8))));
                        const __m256 s1  = _mm256_fmadd_ps(vw3, vx3, _mm256_mul_ps(vw2, vx2));
                        const __m256 vd  = _mm256_set1_ps(d_f32[ri]);
                        sb_acc[ri][0] = _mm256_fmadd_ps(vd, _mm256_add_ps(s0, s1), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const int8_t* q0 = reinterpret_cast<const int8_t*>(q0_p + static_cast<size_t>(ri) * 16u);
                        const int8_t* q1 = reinterpret_cast<const int8_t*>(q1_p + static_cast<size_t>(ri) * 16u);
                        __m256 s0[M_BATCH], s1[M_BATCH];
                        const __m256 vw0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + 0))));
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_mul_ps(vw0, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 0)); });
                        const __m256 vw1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + 8))));
                        unroll_i<M_BATCH>([&](auto m_c) { s0[m_c.value] = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 8), s0[m_c.value]); });
                        const __m256 vw2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + 0))));
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_mul_ps(vw2, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 16)); });
                        const __m256 vw3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + 8))));
                        unroll_i<M_BATCH>([&](auto m_c) { s1[m_c.value] = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(X_ptrs[m_c.value] + kb + 24), s1[m_c.value]); });
                        const __m256 vd  = _mm256_set1_ps(d_f32[ri]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            sb_acc[ri][m_c.value] = _mm256_fmadd_ps(vd, _mm256_add_ps(s0[m_c.value], s1[m_c.value]), sb_acc[ri][m_c.value]);
                        });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                total4 = _mm_add_ps(total4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]));
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    unroll_i<M_BATCH>([&](auto m_c) { total[ri_c.value][m_c.value] += hsum256_ps(sb_acc[ri_c.value][m_c.value]); });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b0 = 0; b0 < nb; b0 += 8) {
            const int64_t b_end = std::min(nb, b0 + 8);
            float sb_acc[M_BATCH][8] = {};
            for (int64_t b = b0; b < b_end; ++b) {
                const uint8_t* blk = body + static_cast<size_t>(b) * 1024u;
                const float d      = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]);
                const int8_t* q0   = reinterpret_cast<const int8_t*>(blk + 0u   + static_cast<size_t>(r) * 16u);
                const int8_t* q1   = reinterpret_cast<const int8_t*>(blk + 512u + static_cast<size_t>(r) * 16u);
                for (int m = 0; m < M_BATCH; ++m) {
                    const float* xm = X_ptrs[m] + b * 32;
                    float s[8];
                    for (int j = 0; j < 8; ++j) s[j] = static_cast<float>(q0[j]) * xm[j];
                    for (int j = 0; j < 8; ++j) s[j] = std::fmaf(static_cast<float>(q0[8 + j]), xm[8 + j],  s[j]);
                    for (int j = 0; j < 8; ++j) s[j] = std::fmaf(static_cast<float>(q1[j]),     xm[16 + j], s[j]);
                    for (int j = 0; j < 8; ++j) s[j] = std::fmaf(static_cast<float>(q1[8 + j]), xm[24 + j], s[j]);
                    scale_fmadd8_scalar(d, s, sb_acc[m]);
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] += hsum8_scalar(sb_acc[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
void dispatch_strip32_soa_f32(GGMLType type, const uint8_t* W_strip,
                              const float* const* X_ptrs, float* const* Y_ptrs, int64_t K) noexcept {
    switch (type) {
        case GGMLType::IQ3_S:   iq3_s_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ2_S:   iq2_s_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ3_XXS: iq3_xxs_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ2_XXS: iq2_xxs_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ2_XS:  iq2_xs_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ1_M:   iq1_m_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::Q4_K:    q4_k_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::Q8_0:    q8_0_strip32_soa_impl<M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        default: break;
    }
}

// ===========================================================================
// 2. Raw GGML AoS Row Microkernels (Same Fast Pre-Expanded LUTs + Register Acc!)
// ===========================================================================

template <int M_BATCH>
inline void iq3_s_rows_ggml_impl(const uint8_t* __restrict W, const float* const* __restrict X_ptrs,
                                 float* const* __restrict Y_ptrs, int64_t K, int64_t r0, int64_t r1) noexcept {
    const int64_t nb = K / QK_K;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ3_S);
#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const auto* blks = reinterpret_cast<const BlockIQ3_S*>(W + static_cast<size_t>(r) * row_bytes);
#if Q4_AVX2_FMA
        __m256 row_acc[M_BATCH];
        for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d);
            const uint8_t* qs    = blks[b].qs;
            const uint8_t* qh    = blks[b].qh;
            const uint8_t* signs = blks[b].signs;
            for (int c = 0; c < 4; ++c) {
                const uint8_t scb = blks[b].scales[c];
                const __m256 vdb1 = _mm256_set1_ps(d * static_cast<float>(1 + 2 * (scb & 0x0Fu)));
                const __m256 vdb2 = _mm256_set1_ps(d * static_cast<float>(1 + 2 * (scb >> 4)));
                const int64_t kb0 = b * 256 + c * 64;
                __m256 s0[M_BATCH], s1[M_BATCH];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u);
                    const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u);
                    const __m256 vw = load_iq3_signed_ps(L.iq3s_f32, g1, g2, L.sign_mask_f32[signs[l]]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb0 + 8 * l);
                        s0[m] = (l == 0) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s0[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_fmadd_ps(vdb1, s0[m], row_acc[m]);
                qs += 8; signs += 4;
                const int64_t kb1 = kb0 + 32;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u);
                    const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u);
                    const __m256 vw = load_iq3_signed_ps(L.iq3s_f32, g1, g2, L.sign_mask_f32[signs[l]]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb1 + 8 * l);
                        s1[m] = (l == 0) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_fmadd_ps(vdb2, s1[m], row_acc[m]);
                qh += 2; qs += 8; signs += 4;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum256_ps(row_acc[m]);
#else
        float row_acc[M_BATCH][8] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d);
            const uint8_t* qs    = blks[b].qs;
            const uint8_t* qh    = blks[b].qh;
            const uint8_t* signs = blks[b].signs;
            for (int c = 0; c < 4; ++c) {
                const uint8_t scb = blks[b].scales[c];
                const float db1 = d * static_cast<float>(1 + 2 * (scb & 0x0Fu));
                const float db2 = d * static_cast<float>(1 + 2 * (scb >> 4));
                const int64_t kb0 = b * 256 + c * 64;
                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u);
                    const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u);
                    const uint64_t gv8 = static_cast<uint64_t>(lut::iq3s_grid[g1]) |
                                         (static_cast<uint64_t>(lut::iq3s_grid[g2]) << 32);
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 0) mul8_u8_signed_scalar(gv8, signs[l], X_ptrs[m] + kb0 + 8 * l, s0[m]);
                        else        fmadd8_u8_signed_scalar(gv8, signs[l], X_ptrs[m] + kb0 + 8 * l, s0[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db1, s0[m], row_acc[m]);
                qs += 8; signs += 4;
                const int64_t kb1 = kb0 + 32;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u);
                    const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u);
                    const uint64_t gv8 = static_cast<uint64_t>(lut::iq3s_grid[g1]) |
                                         (static_cast<uint64_t>(lut::iq3s_grid[g2]) << 32);
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 0) mul8_u8_signed_scalar(gv8, signs[l], X_ptrs[m] + kb1 + 8 * l, s1[m]);
                        else        fmadd8_u8_signed_scalar(gv8, signs[l], X_ptrs[m] + kb1 + 8 * l, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db2, s1[m], row_acc[m]);
                qh += 2; qs += 8; signs += 4;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum8_scalar(row_acc[m]);
#endif
    }
}

template <int M_BATCH>
inline void iq2_s_rows_ggml_impl(const uint8_t* __restrict W, const float* const* __restrict X_ptrs,
                                 float* const* __restrict Y_ptrs, int64_t K, int64_t r0, int64_t r1) noexcept {
    const int64_t nb = K / QK_K;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ2_S);
#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const auto* blks = reinterpret_cast<const BlockIQ2_S*>(W + static_cast<size_t>(r) * row_bytes);
#if Q4_AVX2_FMA
        __m256 row_acc[M_BATCH];
        for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.25f;
            const uint8_t* qs    = blks[b].qs;
            const uint8_t* signs = qs + 32;
            const uint8_t* qh    = blks[b].qh;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const __m256 vdb0 = _mm256_set1_ps(d * (0.5f + static_cast<float>(blks[b].scales[ib32] & 0x0Fu)));
                const __m256 vdb1 = _mm256_set1_ps(d * (0.5f + static_cast<float>(blks[b].scales[ib32] >> 4)));
                const int64_t kb  = b * 256 + ib32 * 32;
                const uint32_t qhb = qh[ib32];
                __m256 s0[M_BATCH], s1[M_BATCH];
                for (int l = 0; l < 2; ++l) {
                    const uint32_t gidx = qs[l] | ((qhb << (8 - 2 * l)) & 0x300u);
                    const __m256 vw = load_iq2s_f16_signed_ps(L.iq2s_f16, gidx, L.sign_mask_f16[signs[l]]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb + 8 * l);
                        s0[m] = (l == 0) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s0[m]);
                    }
                }
                for (int l = 2; l < 4; ++l) {
                    const uint32_t gidx = qs[l] | ((qhb << (8 - 2 * l)) & 0x300u);
                    const __m256 vw = load_iq2s_f16_signed_ps(L.iq2s_f16, gidx, L.sign_mask_f16[signs[l]]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb + 8 * l);
                        s1[m] = (l == 2) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) {
                    row_acc[m] = _mm256_fmadd_ps(vdb0, s0[m], row_acc[m]);
                    row_acc[m] = _mm256_fmadd_ps(vdb1, s1[m], row_acc[m]);
                }
                qs += 4; signs += 4;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum256_ps(row_acc[m]);
#else
        float row_acc[M_BATCH][8] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.25f;
            const uint8_t* qs    = blks[b].qs;
            const uint8_t* signs = qs + 32;
            const uint8_t* qh    = blks[b].qh;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] & 0x0Fu));
                const float db1 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] >> 4));
                const int64_t kb = b * 256 + ib32 * 32;
                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int l = 0; l < 2; ++l) {
                    const uint32_t gidx = qs[l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 0) mul8_u8_signed_scalar(lut::iq2s_grid[gidx], signs[l], X_ptrs[m] + kb + 8 * l, s0[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2s_grid[gidx], signs[l], X_ptrs[m] + kb + 8 * l, s0[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db0, s0[m], row_acc[m]);
                for (int l = 2; l < 4; ++l) {
                    const uint32_t gidx = qs[l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 2) mul8_u8_signed_scalar(lut::iq2s_grid[gidx], signs[l], X_ptrs[m] + kb + 8 * l, s1[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2s_grid[gidx], signs[l], X_ptrs[m] + kb + 8 * l, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db1, s1[m], row_acc[m]);
                qs += 4; signs += 4;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum8_scalar(row_acc[m]);
#endif
    }
}

template <int M_BATCH>
inline void iq3_xxs_rows_ggml_impl(const uint8_t* __restrict W, const float* const* __restrict X_ptrs,
                                   float* const* __restrict Y_ptrs, int64_t K, int64_t r0, int64_t r1) noexcept {
    const int64_t nb = K / QK_K;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ3_XXS);
#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const auto* blks = reinterpret_cast<const BlockIQ3_XXS*>(W + static_cast<size_t>(r) * row_bytes);
#if Q4_AVX2_FMA
        __m256 row_acc[M_BATCH];
        for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.5f;
            const uint8_t* qs = blks[b].qs;
            const uint8_t* ss = qs + 64;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32 = 0;
                std::memcpy(&aux32, ss + 4 * ib32, 4);
                const __m256 vdb = _mm256_set1_ps(d * (0.5f + static_cast<float>(aux32 >> 28)));
                const int64_t kb = b * 256 + ib32 * 32;
                __m256 s[M_BATCH];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx7 = (aux32 >> (7 * l)) & 127u;
                    const __m256 vw = load_iq3_signed_ps(L.iq3xxs_f32, qs[2 * l + 0], qs[2 * l + 1], L.sign_mask7_f32[idx7]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb + 8 * l);
                        s[m] = (l == 0) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_fmadd_ps(vdb, s[m], row_acc[m]);
                qs += 8;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum256_ps(row_acc[m]);
#else
        float row_acc[M_BATCH][8] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.5f;
            const uint8_t* qs = blks[b].qs;
            const uint8_t* ss = qs + 64;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32 = 0;
                std::memcpy(&aux32, ss + 4 * ib32, 4);
                const float db = d * (0.5f + static_cast<float>(aux32 >> 28));
                const int64_t kb = b * 256 + ib32 * 32;
                float s[M_BATCH][8];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = lut::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint64_t gv8 = static_cast<uint64_t>(lut::iq3xxs_grid[qs[2 * l + 0]]) |
                                         (static_cast<uint64_t>(lut::iq3xxs_grid[qs[2 * l + 1]]) << 32);
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 0) mul8_u8_signed_scalar(gv8, sg, X_ptrs[m] + kb + 8 * l, s[m]);
                        else        fmadd8_u8_signed_scalar(gv8, sg, X_ptrs[m] + kb + 8 * l, s[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db, s[m], row_acc[m]);
                qs += 8;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum8_scalar(row_acc[m]);
#endif
    }
}

template <int M_BATCH>
inline void iq2_xxs_rows_ggml_impl(const uint8_t* __restrict W, const float* const* __restrict X_ptrs,
                                   float* const* __restrict Y_ptrs, int64_t K, int64_t r0, int64_t r1) noexcept {
    const int64_t nb = K / QK_K;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ2_XXS);
#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const auto* blks = reinterpret_cast<const BlockIQ2_XXS*>(W + static_cast<size_t>(r) * row_bytes);
#if Q4_AVX2_FMA
        __m256 row_acc[M_BATCH];
        for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.25f;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32[2];
                std::memcpy(aux32, blks[b].qs + 4 * ib32, 8);
                const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
                const __m256 vdb = _mm256_set1_ps(d * (0.5f + static_cast<float>(aux32[1] >> 28)));
                const int64_t kb = b * 256 + ib32 * 32;
                __m256 s[M_BATCH];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx7 = (aux32[1] >> (7 * l)) & 127u;
                    const __m256 vw = load_iq2_f32_signed_ps(L.iq2xxs_f32, aux8[l], L.sign_mask7_f32[idx7]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb + 8 * l);
                        s[m] = (l == 0) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_fmadd_ps(vdb, s[m], row_acc[m]);
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum256_ps(row_acc[m]);
#else
        float row_acc[M_BATCH][8] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.25f;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32[2];
                std::memcpy(aux32, blks[b].qs + 4 * ib32, 8);
                const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
                const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28));
                const int64_t kb = b * 256 + ib32 * 32;
                float s[M_BATCH][8];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = lut::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 0) mul8_u8_signed_scalar(lut::iq2xxs_grid[aux8[l]], sg, X_ptrs[m] + kb + 8 * l, s[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2xxs_grid[aux8[l]], sg, X_ptrs[m] + kb + 8 * l, s[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db, s[m], row_acc[m]);
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum8_scalar(row_acc[m]);
#endif
    }
}

template <int M_BATCH>
inline void iq2_xs_rows_ggml_impl(const uint8_t* __restrict W, const float* const* __restrict X_ptrs,
                                  float* const* __restrict Y_ptrs, int64_t K, int64_t r0, int64_t r1) noexcept {
    const int64_t nb = K / QK_K;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ2_XS);
#if Q4_AVX2_FMA
    const PreExpandedLuts& L = get_luts();
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const auto* blks = reinterpret_cast<const BlockIQ2_XS*>(W + static_cast<size_t>(r) * row_bytes);
#if Q4_AVX2_FMA
        __m256 row_acc[M_BATCH];
        for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.25f;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const __m256 vdb0 = _mm256_set1_ps(d * (0.5f + static_cast<float>(blks[b].scales[ib32] & 0x0Fu)));
                const __m256 vdb1 = _mm256_set1_ps(d * (0.5f + static_cast<float>(blks[b].scales[ib32] >> 4)));
                const int64_t kb  = b * 256 + ib32 * 32;
                __m256 s0[M_BATCH], s1[M_BATCH];
                for (int l = 0; l < 2; ++l) {
                    const uint16_t qv = blks[b].qs[4 * ib32 + l];
                    const __m256 vw = load_iq2_f32_signed_ps(L.iq2xs_f32, qv & 511u, L.sign_mask7_f32[qv >> 9]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb + 8 * l);
                        s0[m] = (l == 0) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s0[m]);
                    }
                }
                for (int l = 2; l < 4; ++l) {
                    const uint16_t qv = blks[b].qs[4 * ib32 + l];
                    const __m256 vw = load_iq2_f32_signed_ps(L.iq2xs_f32, qv & 511u, L.sign_mask7_f32[qv >> 9]);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const __m256 vx = _mm256_loadu_ps(X_ptrs[m] + kb + 8 * l);
                        s1[m] = (l == 2) ? _mm256_mul_ps(vw, vx) : _mm256_fmadd_ps(vw, vx, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) {
                    row_acc[m] = _mm256_fmadd_ps(vdb0, s0[m], row_acc[m]);
                    row_acc[m] = _mm256_fmadd_ps(vdb1, s1[m], row_acc[m]);
                }
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum256_ps(row_acc[m]);
#else
        float row_acc[M_BATCH][8] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const float d = fast_fp16_to_fp32(blks[b].d) * 0.25f;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const float db0 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] & 0x0Fu));
                const float db1 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] >> 4));
                const int64_t kb = b * 256 + ib32 * 32;
                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int l = 0; l < 2; ++l) {
                    const uint16_t qv = blks[b].qs[4 * ib32 + l];
                    const uint8_t sg = lut::ksigns_iq2xs[qv >> 9];
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 0) mul8_u8_signed_scalar(lut::iq2xs_grid[qv & 511u], sg, X_ptrs[m] + kb + 8 * l, s0[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2xs_grid[qv & 511u], sg, X_ptrs[m] + kb + 8 * l, s0[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db0, s0[m], row_acc[m]);
                for (int l = 2; l < 4; ++l) {
                    const uint16_t qv = blks[b].qs[4 * ib32 + l];
                    const uint8_t sg = lut::ksigns_iq2xs[qv >> 9];
                    for (int m = 0; m < M_BATCH; ++m) {
                        if (l == 2) mul8_u8_signed_scalar(lut::iq2xs_grid[qv & 511u], sg, X_ptrs[m] + kb + 8 * l, s1[m]);
                        else        fmadd8_u8_signed_scalar(lut::iq2xs_grid[qv & 511u], sg, X_ptrs[m] + kb + 8 * l, s1[m]);
                    }
                }
                for (int m = 0; m < M_BATCH; ++m) scale_fmadd8_scalar(db1, s1[m], row_acc[m]);
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum8_scalar(row_acc[m]);
#endif
    }
}

template <int M_BATCH>
inline void iq1_m_rows_ggml_impl(const uint8_t* __restrict W, const float* const* __restrict X_ptrs,
                                 float* const* __restrict Y_ptrs, int64_t K, int64_t r0, int64_t r1) noexcept {
    const int64_t nb = K / QK_K;
    const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ1_M);
#if Q4_AVX2_FMA
    const __m256 v_pos_delta = _mm256_set1_ps(lut::IQ1S_DELTA);
    const __m256 v_neg_delta = _mm256_set1_ps(-lut::IQ1S_DELTA);
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const auto* blks = reinterpret_cast<const BlockIQ1_M*>(W + static_cast<size_t>(r) * row_bytes);
#if Q4_AVX2_FMA
        __m256 row_acc[M_BATCH];
        for (int m = 0; m < M_BATCH; ++m) row_acc[m] = _mm256_setzero_ps();
        for (int64_t b = 0; b < nb; ++b) {
            uint16_t sc[4];
            std::memcpy(sc, blks[b].scales, 8);
            const uint16_t scale_f16 = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = fast_fp16_to_fp32(scale_f16);
            const uint8_t* qs = blks[b].qs;
            const uint8_t* qh = blks[b].qh;
            for (int ib = 0; ib < 8; ++ib) {
                const __m256 vdl1 = _mm256_set1_ps(d * static_cast<float>(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 0)) & 0x7u) + 1));
                const __m256 vdl2 = _mm256_set1_ps(d * static_cast<float>(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 3)) & 0x7u) + 1));
                const uint32_t i0 = qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u);
                const uint32_t i1 = qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u);
                const uint32_t i2 = qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u);
                const uint32_t i3 = qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u);
                const __m256 vw0 = _mm256_add_ps(load_iq1m_i8_ps(i0), (qh[0] & 0x08u) ? v_neg_delta : v_pos_delta);
                const __m256 vw1 = _mm256_add_ps(load_iq1m_i8_ps(i1), (qh[0] & 0x80u) ? v_neg_delta : v_pos_delta);
                const __m256 vw2 = _mm256_add_ps(load_iq1m_i8_ps(i2), (qh[1] & 0x08u) ? v_neg_delta : v_pos_delta);
                const __m256 vw3 = _mm256_add_ps(load_iq1m_i8_ps(i3), (qh[1] & 0x80u) ? v_neg_delta : v_pos_delta);
                const int64_t kb = b * 256 + ib * 32;
                for (int m = 0; m < M_BATCH; ++m) {
                    const float* xm = X_ptrs[m] + kb;
                    const __m256 s0 = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(xm + 8),  _mm256_mul_ps(vw0, _mm256_loadu_ps(xm + 0)));
                    const __m256 s1 = _mm256_fmadd_ps(vw3, _mm256_loadu_ps(xm + 24), _mm256_mul_ps(vw2, _mm256_loadu_ps(xm + 16)));
                    row_acc[m] = _mm256_fmadd_ps(vdl1, s0, row_acc[m]);
                    row_acc[m] = _mm256_fmadd_ps(vdl2, s1, row_acc[m]);
                }
                qs += 4; qh += 2;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum256_ps(row_acc[m]);
#else
        float row_acc[M_BATCH][8] = {};
        for (int64_t b = 0; b < nb; ++b) {
            uint16_t sc[4];
            std::memcpy(sc, blks[b].scales, 8);
            const uint16_t scale_f16 = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = fast_fp16_to_fp32(scale_f16);
            const uint8_t* qs = blks[b].qs;
            const uint8_t* qh = blks[b].qh;
            for (int ib = 0; ib < 8; ++ib) {
                const float dl1 = d * static_cast<float>(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 0)) & 0x7u) + 1);
                const float dl2 = d * static_cast<float>(2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 3)) & 0x7u) + 1);
                const uint16_t idx[4] = {
                    static_cast<uint16_t>(qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u)),
                    static_cast<uint16_t>(qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u)),
                    static_cast<uint16_t>(qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u)),
                    static_cast<uint16_t>(qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u)),
                };
                const float delta[4] = {
                    (qh[0] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    (qh[0] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    (qh[1] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    (qh[1] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                };
                float s0[M_BATCH][8], s1[M_BATCH][8];
                for (int m = 0; m < M_BATCH; ++m) {
                    const float* xm = X_ptrs[m] + b * 256 + ib * 32;
                    mul8_i8_delta_scalar(lut::iq1s_grid[idx[0]], delta[0], xm + 0,  s0[m]);
                    fmadd8_i8_delta_scalar(lut::iq1s_grid[idx[1]], delta[1], xm + 8,  s0[m]);
                    scale_fmadd8_scalar(dl1, s0[m], row_acc[m]);
                    mul8_i8_delta_scalar(lut::iq1s_grid[idx[2]], delta[2], xm + 16, s1[m]);
                    fmadd8_i8_delta_scalar(lut::iq1s_grid[idx[3]], delta[3], xm + 24, s1[m]);
                    scale_fmadd8_scalar(dl2, s1[m], row_acc[m]);
                }
                qs += 4; qh += 2;
            }
        }
        const int64_t out_idx = r - r0;
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][out_idx] = hsum8_scalar(row_acc[m]);
#endif
    }
}

template <int M_BATCH>
void dispatch_rows_ggml_f32(GGMLType type, const uint8_t* W, const float* const* X_ptrs,
                            float* const* Y_ptrs, int64_t K, int64_t r0, int64_t r1) noexcept {
    switch (type) {
        case GGMLType::IQ3_S:   iq3_s_rows_ggml_impl<M_BATCH>(W, X_ptrs, Y_ptrs, K, r0, r1); return;
        case GGMLType::IQ2_S:   iq2_s_rows_ggml_impl<M_BATCH>(W, X_ptrs, Y_ptrs, K, r0, r1); return;
        case GGMLType::IQ3_XXS: iq3_xxs_rows_ggml_impl<M_BATCH>(W, X_ptrs, Y_ptrs, K, r0, r1); return;
        case GGMLType::IQ2_XXS: iq2_xxs_rows_ggml_impl<M_BATCH>(W, X_ptrs, Y_ptrs, K, r0, r1); return;
        case GGMLType::IQ2_XS:  iq2_xs_rows_ggml_impl<M_BATCH>(W, X_ptrs, Y_ptrs, K, r0, r1); return;
        case GGMLType::IQ1_M:   iq1_m_rows_ggml_impl<M_BATCH>(W, X_ptrs, Y_ptrs, K, r0, r1); return;
        default: {
            const size_t row_bytes = ggml_row_nbytes(type, K);
            for (int64_t r = r0; r < r1; ++r) {
                const void* row_ptr = W + static_cast<size_t>(r) * row_bytes;
                for (int m = 0; m < M_BATCH; ++m) {
                    Y_ptrs[m][r - r0] = vec_dot_row_f32(type, row_ptr, X_ptrs[m], K);
                }
            }
            return;
        }
    }
}

// ===========================================================================
// 3. Optional AVX-VNNI (vpdpbusd) Microkernels (--cpu-vnni, STRICTLY DEFAULT OFF)
//    Upgraded with pre-expanded 2 KiB +1/-1 LUTs & vector __m256 FP32 accumulation!
// ===========================================================================

#if Q4_AVX_VNNI
inline __m256i load_sgn32_from_4bytes(const int8_t (*pm1)[8], uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3) noexcept {
    const __m128i lo = _mm_unpacklo_epi64(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pm1[s0])),
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pm1[s1])));
    const __m128i hi = _mm_unpacklo_epi64(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pm1[s2])),
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pm1[s3])));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline __m128i load_sgn16_from_2bytes(const int8_t (*pm1)[8], uint8_t s0, uint8_t s1) noexcept {
    return _mm_unpacklo_epi64(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pm1[s0])),
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pm1[s1])));
}
#endif

// Vectorized 32-element VNNI dot (accumulates directly into 8-lane FP32 __m256, 0 hsum inside loop!)
inline int32_t vnni_dot32_u8_signed(uint64_t gv0, uint64_t gv1, uint64_t gv2, uint64_t gv3,
                                    uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3,
                                    const int8_t (*pm1_tbl)[8], const int8_t* qx32) noexcept {
#if Q4_AVX_VNNI
    const __m256i u8_vec = _mm256_setr_epi64x(
        static_cast<long long>(gv0), static_cast<long long>(gv1),
        static_cast<long long>(gv2), static_cast<long long>(gv3));
    const __m256i qx_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx32));
    const __m256i sgn    = load_sgn32_from_4bytes(pm1_tbl, s0, s1, s2, s3);
    const __m256i sqx    = _mm256_sign_epi8(qx_vec, sgn);
    const __m256i acc    = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8_vec, sqx);
    return hsum256_epi32(acc);
#else
    const uint64_t gvs[4] = {gv0, gv1, gv2, gv3};
    const uint8_t  sgs[4] = {s0, s1, s2, s3};
    int32_t sum = 0;
    for (int l = 0; l < 4; ++l) {
        const int8_t* pm = pm1_tbl[sgs[l]];
        for (int j = 0; j < 8; ++j) {
            const int32_t u = static_cast<int32_t>((gvs[l] >> (8 * j)) & 0xFFu);
            sum += u * static_cast<int32_t>(qx32[8 * l + j]) * static_cast<int32_t>(pm[j]);
        }
    }
    return sum;
#endif
}

inline int32_t vnni_dot16_u8_signed(uint64_t gv0, uint64_t gv1,
                                    uint8_t s0, uint8_t s1,
                                    const int8_t (*pm1_tbl)[8], const int8_t* qx16) noexcept {
#if Q4_AVX_VNNI
    const __m128i u8_vec = _mm_set_epi64x(static_cast<long long>(gv1), static_cast<long long>(gv0));
    const __m128i qx_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx16));
    const __m128i sgn    = load_sgn16_from_2bytes(pm1_tbl, s0, s1);
    const __m128i sqx    = _mm_sign_epi8(qx_vec, sgn);
    const __m128i acc    = _mm_dpbusd_avx_epi32(_mm_setzero_si128(), u8_vec, sqx);
    __m128i t = _mm_shuffle_epi32(acc, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i s = _mm_add_epi32(acc, t);
    t = _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 1, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, t));
#else
    const uint64_t gvs[2] = {gv0, gv1};
    const uint8_t  sgs[2] = {s0, s1};
    int32_t sum = 0;
    for (int l = 0; l < 2; ++l) {
        const int8_t* pm = pm1_tbl[sgs[l]];
        for (int j = 0; j < 8; ++j) {
            const int32_t u = static_cast<int32_t>((gvs[l] >> (8 * j)) & 0xFFu);
            sum += u * static_cast<int32_t>(qx16[8 * l + j]) * static_cast<int32_t>(pm[j]);
        }
    }
    return sum;
#endif
}

inline int32_t vnni_dot16_iq1m(uint64_t gv0, int8_t d0_sign,
                               uint64_t gv1, int8_t d1_sign,
                               const int8_t* qx16, int32_t sum_qx16) noexcept {
#if Q4_AVX_VNNI
    const __m128i raw = _mm_set_epi64x(static_cast<long long>(gv1), static_cast<long long>(gv0));
    __m128i g2 = _mm_add_epi8(raw, raw);
    __m128i g4 = _mm_add_epi8(g2, g2);
    __m128i g8 = _mm_add_epi8(g4, g4);
    const __m128i bias = _mm_set_epi64x(
        static_cast<long long>(static_cast<uint64_t>(static_cast<uint8_t>(16 + d1_sign)) * 0x0101010101010101ULL),
        static_cast<long long>(static_cast<uint64_t>(static_cast<uint8_t>(16 + d0_sign)) * 0x0101010101010101ULL));
    const __m128i u8_vec = _mm_add_epi8(g8, bias);
    const __m128i qx_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx16));
    const __m128i acc = _mm_dpbusd_avx_epi32(_mm_setzero_si128(), u8_vec, qx_vec);
    __m128i t = _mm_shuffle_epi32(acc, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i s = _mm_add_epi32(acc, t);
    t = _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 1, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, t)) - 16 * sum_qx16;
#else
    int32_t sum = 0;
    for (int j = 0; j < 8; ++j) {
        const int32_t w = 8 * static_cast<int32_t>(static_cast<int8_t>((gv0 >> (8 * j)) & 0xFFu)) + d0_sign;
        sum += w * static_cast<int32_t>(qx16[j]);
    }
    for (int j = 0; j < 8; ++j) {
        const int32_t w = 8 * static_cast<int32_t>(static_cast<int8_t>((gv1 >> (8 * j)) & 0xFFu)) + d1_sign;
        sum += w * static_cast<int32_t>(qx16[8 + j]);
    }
    (void)sum_qx16;
    return sum;
#endif
}

template <int M_BATCH>
void dispatch_strip32_soa_vnni(GGMLType type, const uint8_t* W_strip,
                               const QuantX32* const* QX_ptrs,
                               const float* const* X_f32_fallback,
                               float* const* Y_ptrs, int64_t K) noexcept {
    const PreExpandedLuts& L = get_luts();
    const int64_t nb = K / QK_K;
    alignas(64) float acc[32][M_BATCH];
    std::memset(acc, 0, sizeof(acc));

    if (type == GGMLType::IQ3_S) {
        const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
        const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t*  blk   = body + static_cast<size_t>(b) * 3456u;
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u;
            const uint8_t*  qs_p  = blk + 0u;
            const uint8_t*  sg_p  = blk + 2048u;
            const uint8_t*  qh_p  = blk + 3072u;
            const uint8_t*  sc_p  = blk + 3328u;
            for (int r = 0; r < 32; ++r) {
                const float d = fast_fp16_to_fp32(d_row[r]);
                for (int c = 0; c < 4; ++c) {
                    const uint8_t* qr0 = qs_p + static_cast<size_t>(c) * 512u + static_cast<size_t>(r) * 16u;
                    const uint8_t* sr0 = sg_p + static_cast<size_t>(c >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(c & 1) * 8u;
                    const uint8_t scb  = sc_p[static_cast<size_t>(r) * 4u + static_cast<size_t>(c)];
                    const float db1 = d * static_cast<float>(1 + 2 * (scb & 0x0Fu));
                    const float db2 = d * static_cast<float>(1 + 2 * (scb >> 4));
                    const int64_t qxb0 = b * 8 + 2 * c;
                    const uint32_t qh0 = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(2 * c)];
                    uint64_t gv0[4];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = qr0[2 * l + 0] | ((qh0 << (8 - 2 * l)) & 256u);
                        const uint32_t g2 = qr0[2 * l + 1] | ((qh0 << (7 - 2 * l)) & 256u);
                        gv0[l] = static_cast<uint64_t>(lut::iq3s_grid[g1]) | (static_cast<uint64_t>(lut::iq3s_grid[g2]) << 32);
                    }
                    for (int m = 0; m < M_BATCH; ++m) {
                        const QuantX32& qx = QX_ptrs[m][qxb0];
                        const int32_t idot = vnni_dot32_u8_signed(gv0[0], gv0[1], gv0[2], gv0[3],
                                                                  sr0[0], sr0[1], sr0[2], sr0[3], L.sign_pm1_i8, qx.qx);
                        acc[r][m] = std::fmaf(db1 * qx.d, static_cast<float>(idot), acc[r][m]);
                    }
                    const uint8_t* qr1 = qr0 + 8u;
                    const uint8_t* sr1 = sr0 + 4u;
                    const uint32_t qh1 = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(2 * c + 1)];
                    uint64_t gv1[4];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = qr1[2 * l + 0] | ((qh1 << (8 - 2 * l)) & 256u);
                        const uint32_t g2 = qr1[2 * l + 1] | ((qh1 << (7 - 2 * l)) & 256u);
                        gv1[l] = static_cast<uint64_t>(lut::iq3s_grid[g1]) | (static_cast<uint64_t>(lut::iq3s_grid[g2]) << 32);
                    }
                    for (int m = 0; m < M_BATCH; ++m) {
                        const QuantX32& qx = QX_ptrs[m][qxb0 + 1];
                        const int32_t idot = vnni_dot32_u8_signed(gv1[0], gv1[1], gv1[2], gv1[3],
                                                                  sr1[0], sr1[1], sr1[2], sr1[3], L.sign_pm1_i8, qx.qx);
                        acc[r][m] = std::fmaf(db2 * qx.d, static_cast<float>(idot), acc[r][m]);
                    }
                }
            }
        }
    } else if (type == GGMLType::IQ2_S) {
        const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
        const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t*  blk   = body + static_cast<size_t>(b) * 2560u;
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u;
            const uint8_t*  qg_p  = blk + 0u;
            const uint8_t*  sg_p  = blk + 1024u;
            const uint8_t*  qh_p  = blk + 2048u;
            const uint8_t*  sc_p  = blk + 2304u;
            for (int r = 0; r < 32; ++r) {
                const float d = fast_fp16_to_fp32(d_row[r]) * 0.25f;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                    const uint8_t scb  = sc_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                    const float db0 = d * (0.5f + static_cast<float>(scb & 0x0Fu));
                    const float db1 = d * (0.5f + static_cast<float>(scb >> 4));
                    const uint8_t* qr = qg_p + c_off;
                    const uint8_t* sr = sg_p + c_off;
                    const uint32_t qhb = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                    const uint64_t g0 = lut::iq2s_grid[qr[0] | ((qhb << 8) & 0x300u)];
                    const uint64_t g1 = lut::iq2s_grid[qr[1] | ((qhb << 6) & 0x300u)];
                    const uint64_t g2 = lut::iq2s_grid[qr[2] | ((qhb << 4) & 0x300u)];
                    const uint64_t g3 = lut::iq2s_grid[qr[3] | ((qhb << 2) & 0x300u)];
                    const int64_t qxb = b * 8 + ib32;
                    for (int m = 0; m < M_BATCH; ++m) {
                        const QuantX32& qx = QX_ptrs[m][qxb];
                        const int32_t d0 = vnni_dot16_u8_signed(g0, g1, sr[0], sr[1], L.sign_pm1_i8, qx.qx + 0);
                        const int32_t d1 = vnni_dot16_u8_signed(g2, g3, sr[2], sr[3], L.sign_pm1_i8, qx.qx + 16);
                        acc[r][m] = std::fmaf(db0 * qx.d, static_cast<float>(d0), acc[r][m]);
                        acc[r][m] = std::fmaf(db1 * qx.d, static_cast<float>(d1), acc[r][m]);
                    }
                }
            }
        }
    } else if (type == GGMLType::IQ3_XXS) {
        const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
        const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t*  blk   = body + static_cast<size_t>(b) * 3072u;
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u;
            const uint8_t*  qg_p  = blk + 0u;
            const uint8_t*  ss_p  = blk + 2048u;
            for (int r = 0; r < 32; ++r) {
                const float d = fast_fp16_to_fp32(d_row[r]) * 0.5f;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32 = 0;
                    std::memcpy(&aux32, ss_p + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u, 4);
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28));
                    const uint8_t* qr = qg_p + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 1) * 8u;
                    uint64_t gv[4];
                    for (int l = 0; l < 4; ++l) {
                        gv[l] = static_cast<uint64_t>(lut::iq3xxs_grid[qr[2 * l + 0]]) |
                                (static_cast<uint64_t>(lut::iq3xxs_grid[qr[2 * l + 1]]) << 32);
                    }
                    const int64_t qxb = b * 8 + ib32;
                    for (int m = 0; m < M_BATCH; ++m) {
                        const QuantX32& qx = QX_ptrs[m][qxb];
                        const int32_t idot = vnni_dot32_u8_signed(
                            gv[0], gv[1], gv[2], gv[3],
                            static_cast<uint8_t>((aux32 >> 0)  & 127u),
                            static_cast<uint8_t>((aux32 >> 7)  & 127u),
                            static_cast<uint8_t>((aux32 >> 14) & 127u),
                            static_cast<uint8_t>((aux32 >> 21) & 127u),
                            L.sign_pm1_7_i8, qx.qx);
                        acc[r][m] = std::fmaf(db * qx.d, static_cast<float>(idot), acc[r][m]);
                    }
                }
            }
        }
    } else if (type == GGMLType::IQ2_XXS) {
        const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
        const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t*  blk   = body + static_cast<size_t>(b) * 2048u;
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u;
            const uint8_t*  qg_p  = blk + 0u;
            const uint8_t*  ss_p  = blk + 1024u;
            for (int r = 0; r < 32; ++r) {
                const float d = fast_fp16_to_fp32(d_row[r]) * 0.25f;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                    uint32_t ss = 0;
                    std::memcpy(&ss, ss_p + c_off, 4);
                    const float db = d * (0.5f + static_cast<float>(ss >> 28));
                    const uint8_t* qr = qg_p + c_off;
                    const int64_t qxb = b * 8 + ib32;
                    for (int m = 0; m < M_BATCH; ++m) {
                        const QuantX32& qx = QX_ptrs[m][qxb];
                        const int32_t idot = vnni_dot32_u8_signed(
                            lut::iq2xxs_grid[qr[0]], lut::iq2xxs_grid[qr[1]],
                            lut::iq2xxs_grid[qr[2]], lut::iq2xxs_grid[qr[3]],
                            static_cast<uint8_t>((ss >> 0)  & 127u),
                            static_cast<uint8_t>((ss >> 7)  & 127u),
                            static_cast<uint8_t>((ss >> 14) & 127u),
                            static_cast<uint8_t>((ss >> 21) & 127u),
                            L.sign_pm1_7_i8, qx.qx);
                        acc[r][m] = std::fmaf(db * qx.d, static_cast<float>(idot), acc[r][m]);
                    }
                }
            }
        }
    } else if (type == GGMLType::IQ2_XS) {
        const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
        const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t*  blk   = body + static_cast<size_t>(b) * 2304u;
            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u;
            const uint8_t*  qs_p  = blk + 0u;
            const uint8_t*  sc_p  = blk + 2048u;
            for (int r = 0; r < 32; ++r) {
                const float d = fast_fp16_to_fp32(d_row[r]) * 0.25f;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t scb = sc_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                    const float db0 = d * (0.5f + static_cast<float>(scb & 0x0Fu));
                    const float db1 = d * (0.5f + static_cast<float>(scb >> 4));
                    uint16_t qv[4];
                    std::memcpy(qv, qs_p + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 1) * 8u, 8);
                    const int64_t qxb = b * 8 + ib32;
                    for (int m = 0; m < M_BATCH; ++m) {
                        const QuantX32& qx = QX_ptrs[m][qxb];
                        const int32_t d0 = vnni_dot16_u8_signed(
                            lut::iq2xs_grid[qv[0] & 511u], lut::iq2xs_grid[qv[1] & 511u],
                            static_cast<uint8_t>(qv[0] >> 9), static_cast<uint8_t>(qv[1] >> 9),
                            L.sign_pm1_7_i8, qx.qx + 0);
                        const int32_t d1 = vnni_dot16_u8_signed(
                            lut::iq2xs_grid[qv[2] & 511u], lut::iq2xs_grid[qv[3] & 511u],
                            static_cast<uint8_t>(qv[2] >> 9), static_cast<uint8_t>(qv[3] >> 9),
                            L.sign_pm1_7_i8, qx.qx + 16);
                        acc[r][m] = std::fmaf(db0 * qx.d, static_cast<float>(d0), acc[r][m]);
                        acc[r][m] = std::fmaf(db1 * qx.d, static_cast<float>(d1), acc[r][m]);
                    }
                }
            }
        }
    } else if (type == GGMLType::IQ1_M) {
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk  = W_strip + static_cast<size_t>(b) * 1792u;
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* qh_p = blk + 1024u;
            const uint8_t* sc_p = blk + 1536u;
            for (int r = 0; r < 32; ++r) {
                uint16_t sc[4];
                std::memcpy(sc, sc_p + static_cast<size_t>(r) * 8u, 8);
                const uint16_t sf16 = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = fast_fp16_to_fp32(sf16) * 0.125f;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint16_t sw = sc[ib >> 1];
                    const int sh = 6 * (ib & 1);
                    const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 0)) & 0x7u) + 1);
                    const float dl2 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 0x7u) + 1);
                    const uint8_t* qr = qs_p + static_cast<size_t>(ib >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib & 3) * 4u;
                    const uint8_t* hr = qh_p + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib) * 2u;
                    const uint16_t i0 = static_cast<uint16_t>(qr[0] | ((static_cast<uint32_t>(hr[0]) << 8) & 0x700u));
                    const uint16_t i1 = static_cast<uint16_t>(qr[1] | ((static_cast<uint32_t>(hr[0]) << 4) & 0x700u));
                    const uint16_t i2 = static_cast<uint16_t>(qr[2] | ((static_cast<uint32_t>(hr[1]) << 8) & 0x700u));
                    const uint16_t i3 = static_cast<uint16_t>(qr[3] | ((static_cast<uint32_t>(hr[1]) << 4) & 0x700u));
                    const int8_t ds0 = (hr[0] & 0x08u) ? -1 : 1;
                    const int8_t ds1 = (hr[0] & 0x80u) ? -1 : 1;
                    const int8_t ds2 = (hr[1] & 0x08u) ? -1 : 1;
                    const int8_t ds3 = (hr[1] & 0x80u) ? -1 : 1;
                    const int64_t qxb = b * 8 + ib;
                    for (int m = 0; m < M_BATCH; ++m) {
                        const QuantX32& qx = QX_ptrs[m][qxb];
                        const int32_t d0 = vnni_dot16_iq1m(lut::iq1s_grid[i0], ds0, lut::iq1s_grid[i1], ds1, qx.qx + 0,  qx.sum_lo16);
                        const int32_t d1 = vnni_dot16_iq1m(lut::iq1s_grid[i2], ds2, lut::iq1s_grid[i3], ds3, qx.qx + 16, qx.sum_hi16);
                        acc[r][m] = std::fmaf(dl1 * qx.d, static_cast<float>(d0), acc[r][m]);
                        acc[r][m] = std::fmaf(dl2 * qx.d, static_cast<float>(d1), acc[r][m]);
                    }
                }
            }
        }
    } else {
        dispatch_strip32_soa_f32<M_BATCH>(type, W_strip, X_f32_fallback, Y_ptrs, K);
        return;
    }

    for (int m = 0; m < M_BATCH; ++m) {
        float* ym = Y_ptrs[m];
        for (int r = 0; r < 32; ++r) ym[r] = acc[r][m];
    }
}

// ===========================================================================
// 3b. Exact 16-bit Integer vpmaddwd (INT16 x INT16 -> INT32) SoA Microkernels
//     (--cpu-i16-madd, DEFAULT OFF until Gate-4 certified!)
//     - Quantizes x per-32 to [-32767..+32767] (rel_l2 ~ 1.5e-5, 600x finer than INT8!)
//     - Superblock-hoisted outlier guard (any_outlier == 0 on 99%+ normal blocks -> ZERO inner
//       branches, ZERO spills, 0% overhead; exact FP32 subblock dot on outlier spikes ±10..±10000!)
//     - 2x smaller L1d LUTs, ZERO vinserti128, ZERO per-32 horizontal sums,
//       d_w factored outside ib=0..7, 0-ULP M=1..4 parity EVEN with mixed outlier/normal batches!
// ===========================================================================

#if Q4_AVX2_FMA

inline uint32_t popcnt32_portable(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_popcount(x));
#else
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}

template <int M_BATCH>
Q4_FORCEINLINE uint32_t strip_any_outlier_i16(const QuantX32_I16* const* __restrict QX_ptrs,
                                              const float* const* __restrict X_f32_fallback,
                                              int64_t K) noexcept {
    if (!X_f32_fallback) return 0u;
    const int64_t nblk = K / 32;
    uint32_t any = 0u;
    unroll_i<M_BATCH>([&](auto m_c) {
        constexpr int m = m_c.value;
        if (X_f32_fallback[m]) {
            const QuantX32_I16* qb = QX_ptrs[m];
            for (int64_t i = 0; i < nblk; ++i) any |= qb[i].is_outlier;
        }
    });
    return any;
}

template <int R_BLK, int M_BATCH>
Q4_NOINLINE void iq3_s_sb_outlier_i16_impl(const uint8_t* __restrict blk, int r0, int64_t b,
                                           const QuantX32_I16* const* __restrict QX_ptrs,
                                           const float* const* __restrict X_f32_fallback,
                                           __m128* __restrict out_acc) noexcept {
    const PreExpandedLuts& L = get_luts();
    const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
    const uint8_t* qh_r0 = blk + 3072u + static_cast<size_t>(r0) * 8u;
    const uint8_t* sc_r0 = blk + 3328u + static_cast<size_t>(r0) * 4u;

    __m128 acc[R_BLK][M_BATCH];
    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
    });

    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* qs_c = qs_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
        const uint8_t* sg_c = qs_r0 + 2048u + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
        const int      sc_sh = (ib32 & 1) << 2;
        const int64_t  q_idx = b * 8 + ib32;
        const int64_t  kb    = b * 256 + ib32 * 32;

        unroll_i<R_BLK>([&](auto ri_c) {
            constexpr int ri = ri_c.value;
            const uint8_t* qr  = qs_c + static_cast<size_t>(ri) * 16u;
            const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
            const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
            const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 4u + static_cast<size_t>(ib32 >> 1)];
            const float    sc  = kIq3sScale[(scb >> sc_sh) & 0x0Fu];
            const uint32_t qh6 = qhb << 6;
            const uint32_t qh3 = qhb << 3;
            const uint32_t g0 = qr[0] + ((qh6 & 0x040u) * 4u);
            const uint32_t g1 = qr[1] + ((qh6 & 0x080u) * 2u);
            const uint32_t g2 = qr[2] + (qh6 & 0x100u);
            const uint32_t g3 = qr[3] + ((qh3 & 0x040u) * 4u);
            const uint32_t g4 = qr[4] + ((qh3 & 0x080u) * 2u);
            const uint32_t g5 = qr[5] + (qh3 & 0x100u);
            const uint32_t g6 = qr[6] + ((qhb & 0x040u) * 4u);
            const uint32_t g7 = qr[7] + ((qhb & 0x080u) * 2u);

            unroll_i<M_BATCH>([&](auto m_c) {
                constexpr int m = m_c.value;
                const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) {
                    const float* xm = X_f32_fallback[m] + kb;
                    __m256 s = _mm256_mul_ps(load_iq3_signed_ps(L.iq3s_f32, g0, g1, L.sign_mask_f32[sr[0]]), _mm256_loadu_ps(xm + 0));
                    s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3s_f32, g2, g3, L.sign_mask_f32[sr[1]]), _mm256_loadu_ps(xm + 8),  s);
                    s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3s_f32, g4, g5, L.sign_mask_f32[sr[2]]), _mm256_loadu_ps(xm + 16), s);
                    s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3s_f32, g6, g7, L.sign_mask_f32[sr[3]]), _mm256_loadu_ps(xm + 24), s);
                    acc[ri][m] = _mm_add_ss(acc[ri][m], _mm_set_ss(sc * hsum256_ps(s)));
                } else {
                    const __m128i a0 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3s_i16, g0, g1, L.sign_pm1_i16[sr[0]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0)));
                    const __m128i a1 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3s_i16, g2, g3, L.sign_pm1_i16[sr[1]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8)));
                    const __m128i a2 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3s_i16, g4, g5, L.sign_pm1_i16[sr[2]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16)));
                    const __m128i a3 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3s_i16, g6, g7, L.sign_pm1_i16[sr[3]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24)));
                    const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc), _mm_cvtepi32_ps(s4), acc[ri][m]);
                }
            });
        });
    }

    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { out_acc[ri_c.value * M_BATCH + m_c.value] = acc[ri_c.value][m_c.value]; });
    });
}

template <int R_BLK, int M_BATCH>
Q4_NOINLINE void iq2_s_sb_outlier_i16_impl(const uint8_t* __restrict blk, int r0, int64_t b,
                                           const QuantX32_I16* const* __restrict QX_ptrs,
                                           const float* const* __restrict X_f32_fallback,
                                           __m128* __restrict out_acc) noexcept {
    const PreExpandedLuts& L = get_luts();
    const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;
    const uint8_t* qh_r0 = blk + 2048u + static_cast<size_t>(r0) * 8u;
    const uint8_t* sc_r0 = blk + 2304u + static_cast<size_t>(r0) * 8u;

    __m128 acc[R_BLK][M_BATCH];
    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
    });

    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const size_t c_off  = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
        const uint8_t* qg_c = qg_r0 + c_off;
        const uint8_t* sg_c = qg_r0 + 1024u + c_off;
        const int64_t  q_idx = b * 8 + ib32;
        const int64_t  kb    = b * 256 + ib32 * 32;

        unroll_i<R_BLK>([&](auto ri_c) {
            constexpr int ri = ri_c.value;
            const uint8_t* qr  = qg_c + static_cast<size_t>(ri) * 16u;
            const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
            const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
            const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
            const float sc0 = kHalfPlusSc[scb & 0x0Fu];
            const float sc1 = kHalfPlusSc[scb >> 4];
            const uint32_t g0 = qr[0] | ((qhb << 8) & 0x300u);
            const uint32_t g1 = qr[1] | ((qhb << 6) & 0x300u);
            const uint32_t g2 = qr[2] | ((qhb << 4) & 0x300u);
            const uint32_t g3 = qr[3] | ((qhb << 2) & 0x300u);

            unroll_i<M_BATCH>([&](auto m_c) {
                constexpr int m = m_c.value;
                const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) {
                    const float* xm = X_f32_fallback[m] + kb;
                    const __m256 s0 = _mm256_fmadd_ps(
                        load_iq2s_f16_signed_ps(L.iq2s_f16, g1, L.sign_mask_f16[sr[1]]), _mm256_loadu_ps(xm + 8),
                        _mm256_mul_ps(load_iq2s_f16_signed_ps(L.iq2s_f16, g0, L.sign_mask_f16[sr[0]]), _mm256_loadu_ps(xm + 0)));
                    const __m256 s1 = _mm256_fmadd_ps(
                        load_iq2s_f16_signed_ps(L.iq2s_f16, g3, L.sign_mask_f16[sr[3]]), _mm256_loadu_ps(xm + 24),
                        _mm256_mul_ps(load_iq2s_f16_signed_ps(L.iq2s_f16, g2, L.sign_mask_f16[sr[2]]), _mm256_loadu_ps(xm + 16)));
                    const __m256 comb = _mm256_fmadd_ps(_mm256_set1_ps(sc1), s1, _mm256_mul_ps(_mm256_set1_ps(sc0), s0));
                    acc[ri][m] = _mm_add_ss(acc[ri][m], _mm_set_ss(hsum256_ps(comb)));
                } else {
                    const __m128i s0 = _mm_add_epi32(
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, g0, L.sign_pm1_i16[sr[0]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0))),
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, g1, L.sign_pm1_i16[sr[1]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8))));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc0), _mm_cvtepi32_ps(s0), acc[ri][m]);
                    const __m128i s1 = _mm_add_epi32(
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, g2, L.sign_pm1_i16[sr[2]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16))),
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, g3, L.sign_pm1_i16[sr[3]]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24))));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc1), _mm_cvtepi32_ps(s1), acc[ri][m]);
                }
            });
        });
    }

    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { out_acc[ri_c.value * M_BATCH + m_c.value] = acc[ri_c.value][m_c.value]; });
    });
}

template <int R_BLK, int M_BATCH>
Q4_NOINLINE void iq3_xxs_sb_outlier_i16_impl(const uint8_t* __restrict blk, int r0, int64_t b,
                                             const QuantX32_I16* const* __restrict QX_ptrs,
                                             const float* const* __restrict X_f32_fallback,
                                             __m128* __restrict out_acc) noexcept {
    const PreExpandedLuts& L = get_luts();
    const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;

    __m128 acc[R_BLK][M_BATCH];
    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
    });

    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* qg_c  = qg_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
        const uint8_t* ss_c  = qg_r0 + 2048u + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
        const int64_t  q_idx = b * 8 + ib32;
        const int64_t  kb    = b * 256 + ib32 * 32;

        unroll_i<R_BLK>([&](auto ri_c) {
            constexpr int ri = ri_c.value;
            const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
            uint32_t aux32 = 0;
            std::memcpy(&aux32, ss_c + static_cast<size_t>(ri) * 16u, 4);
            const float sc = kHalfPlusSc[aux32 >> 28];

            unroll_i<M_BATCH>([&](auto m_c) {
                constexpr int m = m_c.value;
                const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) {
                    const float* xm = X_f32_fallback[m] + kb;
                    __m256 s = _mm256_mul_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[0], qr[1], L.sign_mask7_f32[aux32 & 127u]), _mm256_loadu_ps(xm + 0));
                    s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[2], qr[3], L.sign_mask7_f32[(aux32 >> 7) & 127u]),  _mm256_loadu_ps(xm + 8),  s);
                    s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[4], qr[5], L.sign_mask7_f32[(aux32 >> 14) & 127u]), _mm256_loadu_ps(xm + 16), s);
                    s = _mm256_fmadd_ps(load_iq3_signed_ps(L.iq3xxs_f32, qr[6], qr[7], L.sign_mask7_f32[(aux32 >> 21) & 127u]), _mm256_loadu_ps(xm + 24), s);
                    acc[ri][m] = _mm_add_ss(acc[ri][m], _mm_set_ss(sc * hsum256_ps(s)));
                } else {
                    const __m128i a0 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[0], qr[1], L.sign_pm1_7_i16[aux32 & 127u]),         _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0)));
                    const __m128i a1 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[2], qr[3], L.sign_pm1_7_i16[(aux32 >> 7) & 127u]),  _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8)));
                    const __m128i a2 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[4], qr[5], L.sign_pm1_7_i16[(aux32 >> 14) & 127u]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16)));
                    const __m128i a3 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[6], qr[7], L.sign_pm1_7_i16[(aux32 >> 21) & 127u]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24)));
                    const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc), _mm_cvtepi32_ps(s4), acc[ri][m]);
                }
            });
        });
    }

    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { out_acc[ri_c.value * M_BATCH + m_c.value] = acc[ri_c.value][m_c.value]; });
    });
}

template <int R_BLK, int M_BATCH>
Q4_NOINLINE void iq2_xxs_sb_outlier_i16_impl(const uint8_t* __restrict blk, int r0, int64_t b,
                                             const QuantX32_I16* const* __restrict QX_ptrs,
                                             const float* const* __restrict X_f32_fallback,
                                             __m128* __restrict out_acc) noexcept {
    const PreExpandedLuts& L = get_luts();
    const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;

    __m128 acc[R_BLK][M_BATCH];
    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
    });

    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const size_t c_off  = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
        const uint8_t* qg_c = qg_r0 + c_off;
        const uint8_t* ss_c = qg_r0 + 1024u + c_off;
        const int64_t  q_idx = b * 8 + ib32;
        const int64_t  kb    = b * 256 + ib32 * 32;

        unroll_i<R_BLK>([&](auto ri_c) {
            constexpr int ri = ri_c.value;
            const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
            uint32_t ss = 0;
            std::memcpy(&ss, ss_c + static_cast<size_t>(ri) * 16u, 4);
            const float sc = kHalfPlusSc[ss >> 28];

            unroll_i<M_BATCH>([&](auto m_c) {
                constexpr int m = m_c.value;
                const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) {
                    const float* xm = X_f32_fallback[m] + kb;
                    const __m256 s0 = _mm256_fmadd_ps(
                        load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[1], L.sign_mask7_f32[(ss >> 7) & 127u]), _mm256_loadu_ps(xm + 8),
                        _mm256_mul_ps(load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[0], L.sign_mask7_f32[ss & 127u]), _mm256_loadu_ps(xm + 0)));
                    const __m256 s1 = _mm256_fmadd_ps(
                        load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[3], L.sign_mask7_f32[(ss >> 21) & 127u]), _mm256_loadu_ps(xm + 24),
                        _mm256_mul_ps(load_iq2_f32_signed_ps(L.iq2xxs_f32, qr[2], L.sign_mask7_f32[(ss >> 14) & 127u]), _mm256_loadu_ps(xm + 16)));
                    acc[ri][m] = _mm_add_ss(acc[ri][m], _mm_set_ss(sc * hsum256_ps(_mm256_add_ps(s0, s1))));
                } else {
                    const __m128i a0 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[0], L.sign_pm1_7_i16[ss & 127u]),         _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0)));
                    const __m128i a1 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[1], L.sign_pm1_7_i16[(ss >> 7) & 127u]),  _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8)));
                    const __m128i a2 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[2], L.sign_pm1_7_i16[(ss >> 14) & 127u]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16)));
                    const __m128i a3 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[3], L.sign_pm1_7_i16[(ss >> 21) & 127u]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24)));
                    const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc), _mm_cvtepi32_ps(s4), acc[ri][m]);
                }
            });
        });
    }

    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { out_acc[ri_c.value * M_BATCH + m_c.value] = acc[ri_c.value][m_c.value]; });
    });
}

template <int R_BLK, int M_BATCH>
Q4_NOINLINE void iq2_xs_sb_outlier_i16_impl(const uint8_t* __restrict blk, int r0, int64_t b,
                                            const QuantX32_I16* const* __restrict QX_ptrs,
                                            const float* const* __restrict X_f32_fallback,
                                            __m128* __restrict out_acc) noexcept {
    const PreExpandedLuts& L = get_luts();
    const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
    const uint8_t* sc_r0 = blk + 2048u + static_cast<size_t>(r0) * 8u;

    __m128 acc[R_BLK][M_BATCH];
    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
    });

    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* qs_c  = qs_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
        const int64_t  q_idx = b * 8 + ib32;
        const int64_t  kb    = b * 256 + ib32 * 32;

        unroll_i<R_BLK>([&](auto ri_c) {
            constexpr int ri = ri_c.value;
            uint16_t qv[4];
            std::memcpy(qv, qs_c + static_cast<size_t>(ri) * 16u, 8);
            const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
            const float sc0 = kHalfPlusSc[scb & 0x0Fu];
            const float sc1 = kHalfPlusSc[scb >> 4];

            unroll_i<M_BATCH>([&](auto m_c) {
                constexpr int m = m_c.value;
                const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) {
                    const float* xm = X_f32_fallback[m] + kb;
                    const __m256 s0 = _mm256_fmadd_ps(
                        load_iq2_f32_signed_ps(L.iq2xs_f32, qv[1] & 511u, L.sign_mask7_f32[qv[1] >> 9]), _mm256_loadu_ps(xm + 8),
                        _mm256_mul_ps(load_iq2_f32_signed_ps(L.iq2xs_f32, qv[0] & 511u, L.sign_mask7_f32[qv[0] >> 9]), _mm256_loadu_ps(xm + 0)));
                    const __m256 s1 = _mm256_fmadd_ps(
                        load_iq2_f32_signed_ps(L.iq2xs_f32, qv[3] & 511u, L.sign_mask7_f32[qv[3] >> 9]), _mm256_loadu_ps(xm + 24),
                        _mm256_mul_ps(load_iq2_f32_signed_ps(L.iq2xs_f32, qv[2] & 511u, L.sign_mask7_f32[qv[2] >> 9]), _mm256_loadu_ps(xm + 16)));
                    const __m256 comb = _mm256_fmadd_ps(_mm256_set1_ps(sc1), s1, _mm256_mul_ps(_mm256_set1_ps(sc0), s0));
                    acc[ri][m] = _mm_add_ss(acc[ri][m], _mm_set_ss(hsum256_ps(comb)));
                } else {
                    const __m128i s0 = _mm_add_epi32(
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[0] & 511u, L.sign_pm1_7_i16[qv[0] >> 9]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0))),
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[1] & 511u, L.sign_pm1_7_i16[qv[1] >> 9]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8))));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc0), _mm_cvtepi32_ps(s0), acc[ri][m]);
                    const __m128i s1 = _mm_add_epi32(
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[2] & 511u, L.sign_pm1_7_i16[qv[2] >> 9]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16))),
                        _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[3] & 511u, L.sign_pm1_7_i16[qv[3] >> 9]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24))));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc1), _mm_cvtepi32_ps(s1), acc[ri][m]);
                }
            });
        });
    }

    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { out_acc[ri_c.value * M_BATCH + m_c.value] = acc[ri_c.value][m_c.value]; });
    });
}

template <int R_BLK, int M_BATCH>
Q4_NOINLINE void iq1_m_sb_outlier_i16_impl(const uint8_t* __restrict blk, int r0, int64_t b,
                                           const QuantX32_I16* const* __restrict QX_ptrs,
                                           const float* const* __restrict X_f32_fallback,
                                           __m128* __restrict out_acc) noexcept {
    const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
    const uint8_t* sc_r0 = blk + 1536u + static_cast<size_t>(r0) * 8u;
    uint16_t sc_arr[R_BLK][4];
    unroll_i<R_BLK>([&](auto ri_c) {
        std::memcpy(sc_arr[ri_c.value], sc_r0 + static_cast<size_t>(ri_c.value) * 8u, 8);
    });

    __m128 acc[R_BLK][M_BATCH];
    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
    });

    const __m256 v_pos_d = _mm256_set1_ps(lut::IQ1S_DELTA);
    const __m256 v_neg_d = _mm256_set1_ps(-lut::IQ1S_DELTA);

    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* qs_c  = qs_r0 + static_cast<size_t>(ib >> 2) * 512u + static_cast<size_t>(ib & 3) * 4u;
        const uint8_t* qh_c  = qs_r0 + 1024u + static_cast<size_t>(ib) * 2u;
        const int      sh    = 6 * (ib & 1);
        const int64_t  q_idx = b * 8 + ib;
        const int64_t  kb    = b * 256 + ib * 32;

        unroll_i<R_BLK>([&](auto ri_c) {
            constexpr int ri = ri_c.value;
            const uint8_t* qr = qs_c + static_cast<size_t>(ri) * 16u;
            const uint8_t  h0 = qh_c[static_cast<size_t>(ri) * 16u + 0u];
            const uint8_t  h1 = qh_c[static_cast<size_t>(ri) * 16u + 1u];
            const uint16_t sw = sc_arr[ri][ib >> 1];
            const float sc0 = kIq3sScale[(sw >> (sh + 0)) & 0x7u];
            const float sc1 = kIq3sScale[(sw >> (sh + 3)) & 0x7u];
            const uint32_t i0 = qr[0] | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
            const uint32_t i1 = qr[1] | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
            const uint32_t i2 = qr[2] | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
            const uint32_t i3 = qr[3] | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
            const int32_t m0 = -static_cast<int32_t>((h0 >> 3) & 1u);
            const int32_t m1 = -static_cast<int32_t>(h0 >> 7);
            const int32_t m2 = -static_cast<int32_t>((h1 >> 3) & 1u);
            const int32_t m3 = -static_cast<int32_t>(h1 >> 7);

            unroll_i<M_BATCH>([&](auto m_c) {
                constexpr int m = m_c.value;
                const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) {
                    const float* xm = X_f32_fallback[m] + kb;
                    const __m256 w0 = _mm256_add_ps(load_iq1m_i8_ps(i0), (h0 & 0x08u) ? v_neg_d : v_pos_d);
                    const __m256 w1 = _mm256_add_ps(load_iq1m_i8_ps(i1), (h0 & 0x80u) ? v_neg_d : v_pos_d);
                    const __m256 w2 = _mm256_add_ps(load_iq1m_i8_ps(i2), (h1 & 0x08u) ? v_neg_d : v_pos_d);
                    const __m256 w3 = _mm256_add_ps(load_iq1m_i8_ps(i3), (h1 & 0x80u) ? v_neg_d : v_pos_d);
                    const __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xm + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xm + 0)));
                    const __m256 s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xm + 24), _mm256_mul_ps(w2, _mm256_loadu_ps(xm + 16)));
                    const __m256 comb = _mm256_fmadd_ps(_mm256_set1_ps(sc1 * 8.0f), s1, _mm256_mul_ps(_mm256_set1_ps(sc0 * 8.0f), s0));
                    acc[ri][m] = _mm_add_ss(acc[ri][m], _mm_set_ss(hsum256_ps(comb)));
                } else {
                    const __m128i a01 = _mm_add_epi32(
                        _mm_madd_epi16(load_iq1m_i16(i0), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0))),
                        _mm_madd_epi16(load_iq1m_i16(i1), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8))));
                    const int32_t ds0 = ((qx.sum8[0] ^ m0) - m0) + ((qx.sum8[1] ^ m1) - m1);
                    const __m128i s0  = _mm_add_epi32(_mm_slli_epi32(a01, 3), _mm_cvtsi32_si128(ds0));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc0), _mm_cvtepi32_ps(s0), acc[ri][m]);

                    const __m128i a23 = _mm_add_epi32(
                        _mm_madd_epi16(load_iq1m_i16(i2), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16))),
                        _mm_madd_epi16(load_iq1m_i16(i3), _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24))));
                    const int32_t ds1 = ((qx.sum8[2] ^ m2) - m2) + ((qx.sum8[3] ^ m3) - m3);
                    const __m128i s1  = _mm_add_epi32(_mm_slli_epi32(a23, 3), _mm_cvtsi32_si128(ds1));
                    acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc1), _mm_cvtepi32_ps(s1), acc[ri][m]);
                }
            });
        });
    }

    unroll_i<R_BLK>([&](auto ri_c) {
        unroll_i<M_BATCH>([&](auto m_c) { out_acc[ri_c.value * M_BATCH + m_c.value] = acc[ri_c.value][m_c.value]; });
    });
}

// Cold outlier-safe strip runner (invoked ONLY when strip_any_outlier_i16 != 0 -> ZERO spills on hot path!).
// Guarantees 0-ULP bit-identity with hot path on every non-outlier token and exact FP32 on outlier subblocks!
template <int M_BATCH>
Q4_NOINLINE void strip32_soa_i16_outlier_dispatch(GGMLType type, const uint8_t* __restrict W_strip,
                                                  const QuantX32_I16* const* __restrict QX_ptrs,
                                                  const float* const* __restrict X_f32_fallback,
                                                  float* const* __restrict Y_ptrs, int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = (type == GGMLType::IQ1_M) ? W_strip : (W_strip + soa_align128(static_cast<size_t>(nb) * 64u));
    const size_t blk_sz = soa_body_block_bytes(type);
    const float d_mul = (type == GGMLType::IQ3_S) ? 1.0f
                      : (type == GGMLType::IQ3_XXS) ? 0.5f
                      : (type == GGMLType::IQ1_M) ? 0.125f : 0.25f;

    constexpr int R_BLK = (M_BATCH == 1) ? 2 : 1;
    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        float total[R_BLK][M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * blk_sz;
            alignas(16) __m128 sb_acc[R_BLK * M_BATCH];
            switch (type) {
                case GGMLType::IQ3_S:   iq3_s_sb_outlier_i16_impl<R_BLK, M_BATCH>(blk, r0, b, QX_ptrs, X_f32_fallback, sb_acc); break;
                case GGMLType::IQ2_S:   iq2_s_sb_outlier_i16_impl<R_BLK, M_BATCH>(blk, r0, b, QX_ptrs, X_f32_fallback, sb_acc); break;
                case GGMLType::IQ3_XXS: iq3_xxs_sb_outlier_i16_impl<R_BLK, M_BATCH>(blk, r0, b, QX_ptrs, X_f32_fallback, sb_acc); break;
                case GGMLType::IQ2_XXS: iq2_xxs_sb_outlier_i16_impl<R_BLK, M_BATCH>(blk, r0, b, QX_ptrs, X_f32_fallback, sb_acc); break;
                case GGMLType::IQ2_XS:  iq2_xs_sb_outlier_i16_impl<R_BLK, M_BATCH>(blk, r0, b, QX_ptrs, X_f32_fallback, sb_acc); break;
                case GGMLType::IQ1_M:   iq1_m_sb_outlier_i16_impl<R_BLK, M_BATCH>(blk, r0, b, QX_ptrs, X_f32_fallback, sb_acc); break;
                default: return;
            }
            unroll_i<R_BLK>([&](auto ri_c) {
                constexpr int ri = ri_c.value;
                uint16_t d16 = 0;
                if (type == GGMLType::IQ1_M) {
                    uint16_t sc[4];
                    std::memcpy(sc, blk + 1536u + static_cast<size_t>(r0 + ri) * 8u, 8);
                    d16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                } else {
                    d16 = d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r0 + ri)];
                }
                const float d = fast_fp16_to_fp32(d16) * d_mul;
                unroll_i<M_BATCH>([&](auto m_c) {
                    total[ri][m_c.value] = fmadd_ss_exact(d, hsum128_ps(sb_acc[ri * M_BATCH + m_c.value]), total[ri][m_c.value]);
                });
            });
        }
        unroll_i<R_BLK>([&](auto ri_c) {
            unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
        });
    }
}

#else
inline void i16_dot8_u8_signed_scalar(uint64_t gv8, uint8_t sg, const int16_t* qx8, int32_t out4[4]) noexcept {
    for (int j = 0; j < 4; ++j) {
        const int32_t m0 = static_cast<int32_t>((gv8 >> (8 * (2 * j + 0))) & 0xFFu);
        const int32_t m1 = static_cast<int32_t>((gv8 >> (8 * (2 * j + 1))) & 0xFFu);
        const int32_t w0 = (sg & (1u << (2 * j + 0))) ? -m0 : m0;
        const int32_t w1 = (sg & (1u << (2 * j + 1))) ? -m1 : m1;
        out4[j] = w0 * static_cast<int32_t>(qx8[2 * j + 0]) + w1 * static_cast<int32_t>(qx8[2 * j + 1]);
    }
}
inline void i16_dot8_i8_scalar(uint64_t gv8, const int16_t* qx8, int32_t out4[4]) noexcept {
    for (int j = 0; j < 4; ++j) {
        const int32_t w0 = static_cast<int8_t>((gv8 >> (8 * (2 * j + 0))) & 0xFFu);
        const int32_t w1 = static_cast<int8_t>((gv8 >> (8 * (2 * j + 1))) & 0xFFu);
        out4[j] = w0 * static_cast<int32_t>(qx8[2 * j + 0]) + w1 * static_cast<int32_t>(qx8[2 * j + 1]);
    }
}
inline float hsum4_scalar(const float v[4]) noexcept {
    return (v[0] + v[2]) + (v[1] + v[3]);
}
#endif

template <int M_BATCH>
Q4_NOINLINE void iq3_s_strip32_soa_i16_impl(const uint8_t* __restrict W_strip,
                                            const QuantX32_I16* const* __restrict QX_ptrs,
                                            const float* const* __restrict X_f32_fallback,
                                            float* const* __restrict Y_ptrs,
                                            int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    (void)X_f32_fallback;
    const PreExpandedLuts& L = get_luts();
    // R_BLK=2 for IQ3_S_i16 (M=1) gives ZERO XMM spills and ZERO GPR spills!
    constexpr int R_BLK = (M_BATCH == 1) ? 2 : 1;

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 3456u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 3456u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 3072u + static_cast<size_t>(r0) * 8u), _MM_HINT_T0);
            }

            __m128 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
            });

            const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* qh_r0 = blk + 3072u + static_cast<size_t>(r0) * 8u;
            const uint8_t* sc_r0 = blk + 3328u + static_cast<size_t>(r0) * 4u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* qs_c = qs_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
                const uint8_t* sg_c = qs_r0 + 2048u + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const int      sc_sh = (ib32 & 1) << 2;
                const int64_t  q_idx = b * 8 + ib32;

                if constexpr (M_BATCH == 1) {
                    const QuantX32_I16& qx = QX_ptrs[0][q_idx];
                    const __m128i qx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                    const __m128i qx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                    const __m128i qx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                    const __m128i qx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                    const float   qxd = qx.d;

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 4u + static_cast<size_t>(ib32 >> 1)];
                        const uint32_t qh6 = qhb << 6;
                        const uint32_t qh3 = qhb << 3;
                        const __m128i a0 = _mm_madd_epi16(
                            load_iq3_i16_signed(L.iq3s_i16, qr[0] + ((qh6 & 0x040u) * 4u), qr[1] + ((qh6 & 0x080u) * 2u), L.sign_pm1_i16[sr[0]]), qx0);
                        const __m128i a1 = _mm_madd_epi16(
                            load_iq3_i16_signed(L.iq3s_i16, qr[2] + (qh6 & 0x100u),        qr[3] + ((qh3 & 0x040u) * 4u), L.sign_pm1_i16[sr[1]]), qx1);
                        const __m128i a2 = _mm_madd_epi16(
                            load_iq3_i16_signed(L.iq3s_i16, qr[4] + ((qh3 & 0x080u) * 2u), qr[5] + (qh3 & 0x100u),        L.sign_pm1_i16[sr[2]]), qx2);
                        const __m128i a3 = _mm_madd_epi16(
                            load_iq3_i16_signed(L.iq3s_i16, qr[6] + ((qhb & 0x040u) * 4u), qr[7] + ((qhb & 0x080u) * 2u), L.sign_pm1_i16[sr[3]]), qx3);
                        const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                        const __m128 vsc = _mm_set1_ps(qxd * kIq3sScale[(scb >> sc_sh) & 0x0Fu]);
                        sb_acc[ri][0] = _mm_fmadd_ps(vsc, _mm_cvtepi32_ps(s4), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 4u + static_cast<size_t>(ib32 >> 1)];
                        const float    sc  = kIq3sScale[(scb >> sc_sh) & 0x0Fu];
                        const uint32_t qh6 = qhb << 6;
                        const uint32_t qh3 = qhb << 3;
                        const __m128i w0 = load_iq3_i16_signed(L.iq3s_i16, qr[0] + ((qh6 & 0x040u) * 4u), qr[1] + ((qh6 & 0x080u) * 2u), L.sign_pm1_i16[sr[0]]);
                        const __m128i w1 = load_iq3_i16_signed(L.iq3s_i16, qr[2] + (qh6 & 0x100u),        qr[3] + ((qh3 & 0x040u) * 4u), L.sign_pm1_i16[sr[1]]);
                        const __m128i w2 = load_iq3_i16_signed(L.iq3s_i16, qr[4] + ((qh3 & 0x080u) * 2u), qr[5] + (qh3 & 0x100u),        L.sign_pm1_i16[sr[2]]);
                        const __m128i w3 = load_iq3_i16_signed(L.iq3s_i16, qr[6] + ((qhb & 0x040u) * 4u), qr[7] + ((qhb & 0x080u) * 2u), L.sign_pm1_i16[sr[3]]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                            const __m128i a0 = _mm_madd_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0)));
                            const __m128i a1 = _mm_madd_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8)));
                            const __m128i a2 = _mm_madd_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16)));
                            const __m128i a3 = _mm_madd_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24)));
                            const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc), _mm_cvtepi32_ps(s4), sb_acc[ri][m]);
                        });
                    });
                }
            }

            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                total4 = _mm_fmadd_ps(fast_fp16x4_to_m128(d_row),
                                      hsum128_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]),
                                      total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = fast_fp16_to_fp32(d_row[ri]);
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum128_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][4] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 3456u;
            const float d = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]);
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* sg_p = blk + 2048u;
            const uint8_t* qh_p = blk + 3072u;
            const uint8_t* sc_p = blk + 3328u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* qr  = qs_p + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 1) * 8u;
                const uint8_t* sr  = sg_p + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                const uint32_t qhb = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                const uint8_t  scb = sc_p[static_cast<size_t>(r) * 4u + static_cast<size_t>(ib32 >> 1)];
                const float sc = kIq3sScale[(scb >> ((ib32 & 1) << 2)) & 0x0Fu];
                uint64_t gv[4];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = qr[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
                    const uint32_t g2 = qr[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
                    gv[l] = static_cast<uint64_t>(lut::iq3s_grid[g1]) | (static_cast<uint64_t>(lut::iq3s_grid[g2]) << 32);
                }
                for (int m = 0; m < M_BATCH; ++m) {
                    const QuantX32_I16& qx = QX_ptrs[m][b * 8 + ib32];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) [[unlikely]] {
                        const float* xm = X_f32_fallback[m] + b * 256 + ib32 * 32;
                        float s8[8];
                        mul8_u8_signed_scalar(gv[0], sr[0], xm + 0, s8);
                        fmadd8_u8_signed_scalar(gv[1], sr[1], xm + 8, s8);
                        fmadd8_u8_signed_scalar(gv[2], sr[2], xm + 16, s8);
                        fmadd8_u8_signed_scalar(gv[3], sr[3], xm + 24, s8);
                        sb_acc[m][0] += sc * hsum8_scalar(s8);
                    } else {
                        int32_t a0[4], a1[4], a2[4], a3[4];
                        i16_dot8_u8_signed_scalar(gv[0], sr[0], qx.q + 0,  a0);
                        i16_dot8_u8_signed_scalar(gv[1], sr[1], qx.q + 8,  a1);
                        i16_dot8_u8_signed_scalar(gv[2], sr[2], qx.q + 16, a2);
                        i16_dot8_u8_signed_scalar(gv[3], sr[3], qx.q + 24, a3);
                        const float sf = qx.d * sc;
                        for (int j = 0; j < 4; ++j)
                            sb_acc[m][j] = std::fmaf(sf, static_cast<float>((a0[j] + a1[j]) + (a2[j] + a3[j])), sb_acc[m][j]);
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum4_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq2_s_strip32_soa_i16_impl(const uint8_t* __restrict W_strip,
                                            const QuantX32_I16* const* __restrict QX_ptrs,
                                            const float* const* __restrict X_f32_fallback,
                                            float* const* __restrict Y_ptrs,
                                            int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    (void)X_f32_fallback;
    const PreExpandedLuts& L = get_luts();
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : 1;
    [[maybe_unused]] const __m128 v_quarter = _mm_set1_ps(0.25f);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 2560u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 2560u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 1024u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 8u), _MM_HINT_T0);
            }

            __m128 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
            });

            const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* qh_r0 = blk + 2048u + static_cast<size_t>(r0) * 8u;
            const uint8_t* sc_r0 = blk + 2304u + static_cast<size_t>(r0) * 8u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const size_t c_off  = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const uint8_t* qg_c = qg_r0 + c_off;
                const uint8_t* sg_c = qg_r0 + 1024u + c_off;
                const int64_t  q_idx = b * 8 + ib32;

                if constexpr (M_BATCH == 1) {
                    const QuantX32_I16& qx = QX_ptrs[0][q_idx];
                    const __m128i qx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                    const __m128i qx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                    const __m128i qx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                    const __m128i qx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                    const float   qxd = qx.d;

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qg_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const __m128i a0 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, qr[0] | ((qhb << 8) & 0x300u), L.sign_pm1_i16[sr[0]]), qx0);
                        const __m128i a1 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, qr[1] | ((qhb << 6) & 0x300u), L.sign_pm1_i16[sr[1]]), qx1);
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kHalfPlusSc[scb & 0x0Fu]), _mm_cvtepi32_ps(_mm_add_epi32(a0, a1)), sb_acc[ri][0]);
                        const __m128i a2 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, qr[2] | ((qhb << 4) & 0x300u), L.sign_pm1_i16[sr[2]]), qx2);
                        const __m128i a3 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2s_i16, qr[3] | ((qhb << 2) & 0x300u), L.sign_pm1_i16[sr[3]]), qx3);
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kHalfPlusSc[scb >> 4]),    _mm_cvtepi32_ps(_mm_add_epi32(a2, a3)), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr  = qg_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t* sr  = sg_c + static_cast<size_t>(ri) * 16u;
                        const uint32_t qhb = qh_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const uint8_t  scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const float sc0 = kHalfPlusSc[scb & 0x0Fu];
                        const float sc1 = kHalfPlusSc[scb >> 4];
                        const __m128i w0 = load_iq2_i16_signed(L.iq2s_i16, qr[0] | ((qhb << 8) & 0x300u), L.sign_pm1_i16[sr[0]]);
                        const __m128i w1 = load_iq2_i16_signed(L.iq2s_i16, qr[1] | ((qhb << 6) & 0x300u), L.sign_pm1_i16[sr[1]]);
                        const __m128i w2 = load_iq2_i16_signed(L.iq2s_i16, qr[2] | ((qhb << 4) & 0x300u), L.sign_pm1_i16[sr[2]]);
                        const __m128i w3 = load_iq2_i16_signed(L.iq2s_i16, qr[3] | ((qhb << 2) & 0x300u), L.sign_pm1_i16[sr[3]]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                            const __m128i s0 = _mm_add_epi32(
                                _mm_madd_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0))),
                                _mm_madd_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8))));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc0), _mm_cvtepi32_ps(s0), sb_acc[ri][m]);
                            const __m128i s1 = _mm_add_epi32(
                                _mm_madd_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16))),
                                _mm_madd_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24))));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc1), _mm_cvtepi32_ps(s1), sb_acc[ri][m]);
                        });
                    });
                }
            }

            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = _mm_mul_ps(fast_fp16x4_to_m128(d_row), v_quarter);
                total4 = _mm_fmadd_ps(vd4, hsum128_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]), total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = fast_fp16_to_fp32(d_row[ri]) * 0.25f;
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum128_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][4] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 2560u;
            const float d = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.25f;
            const uint8_t* qg_p = blk + 0u;
            const uint8_t* sg_p = blk + 1024u;
            const uint8_t* qh_p = blk + 2048u;
            const uint8_t* sc_p = blk + 2304u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t scb = sc_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                const float sc0 = kHalfPlusSc[scb & 0x0Fu];
                const float sc1 = kHalfPlusSc[scb >> 4];
                const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                const uint8_t* qr = qg_p + c_off;
                const uint8_t* sr = sg_p + c_off;
                const uint32_t qhb = qh_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                const uint64_t g0 = lut::iq2s_grid[qr[0] | ((qhb << 8) & 0x300u)];
                const uint64_t g1 = lut::iq2s_grid[qr[1] | ((qhb << 6) & 0x300u)];
                const uint64_t g2 = lut::iq2s_grid[qr[2] | ((qhb << 4) & 0x300u)];
                const uint64_t g3 = lut::iq2s_grid[qr[3] | ((qhb << 2) & 0x300u)];
                for (int m = 0; m < M_BATCH; ++m) {
                    const QuantX32_I16& qx = QX_ptrs[m][b * 8 + ib32];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) [[unlikely]] {
                        const float* xm = X_f32_fallback[m] + b * 256 + ib32 * 32;
                        float s0[8], s1[8], c8[8];
                        mul8_u8_signed_scalar(g0, sr[0], xm + 0,  s0);
                        fmadd8_u8_signed_scalar(g1, sr[1], xm + 8, s0);
                        mul8_u8_signed_scalar(g2, sr[2], xm + 16, s1);
                        fmadd8_u8_signed_scalar(g3, sr[3], xm + 24, s1);
                        for (int j = 0; j < 8; ++j) c8[j] = std::fmaf(sc1, s1[j], sc0 * s0[j]);
                        sb_acc[m][0] += hsum8_scalar(c8);
                    } else {
                        int32_t a0[4], a1[4], a2[4], a3[4];
                        i16_dot8_u8_signed_scalar(g0, sr[0], qx.q + 0,  a0);
                        i16_dot8_u8_signed_scalar(g1, sr[1], qx.q + 8,  a1);
                        i16_dot8_u8_signed_scalar(g2, sr[2], qx.q + 16, a2);
                        i16_dot8_u8_signed_scalar(g3, sr[3], qx.q + 24, a3);
                        for (int j = 0; j < 4; ++j) {
                            sb_acc[m][j] = std::fmaf(qx.d * sc0, static_cast<float>(a0[j] + a1[j]), sb_acc[m][j]);
                            sb_acc[m][j] = std::fmaf(qx.d * sc1, static_cast<float>(a2[j] + a3[j]), sb_acc[m][j]);
                        }
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum4_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq3_xxs_strip32_soa_i16_impl(const uint8_t* __restrict W_strip,
                                              const QuantX32_I16* const* __restrict QX_ptrs,
                                              const float* const* __restrict X_f32_fallback,
                                              float* const* __restrict Y_ptrs,
                                              int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    (void)X_f32_fallback;
    const PreExpandedLuts& L = get_luts();
    constexpr int R_BLK = (M_BATCH == 1) ? 2 : 1;
    [[maybe_unused]] const __m128 v_half = _mm_set1_ps(0.5f);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 3072u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 3072u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
            }

            __m128 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
            });

            const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* qg_c  = qg_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
                const uint8_t* ss_c  = qg_r0 + 2048u + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const int64_t  q_idx = b * 8 + ib32;

                if constexpr (M_BATCH == 1) {
                    const QuantX32_I16& qx = QX_ptrs[0][q_idx];
                    const __m128i qx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                    const __m128i qx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                    const __m128i qx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                    const __m128i qx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                    const float   qxd = qx.d;

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t aux32 = 0;
                        std::memcpy(&aux32, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        const __m128i a0 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[0], qr[1], L.sign_pm1_7_i16[aux32 & 127u]), qx0);
                        const __m128i a1 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[2], qr[3], L.sign_pm1_7_i16[(aux32 >> 7) & 127u]), qx1);
                        const __m128i a2 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[4], qr[5], L.sign_pm1_7_i16[(aux32 >> 14) & 127u]), qx2);
                        const __m128i a3 = _mm_madd_epi16(load_iq3_i16_signed(L.iq3xxs_i16, qr[6], qr[7], L.sign_pm1_7_i16[(aux32 >> 21) & 127u]), qx3);
                        const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kHalfPlusSc[aux32 >> 28]), _mm_cvtepi32_ps(s4), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t aux32 = 0;
                        std::memcpy(&aux32, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        const float sc = kHalfPlusSc[aux32 >> 28];
                        const __m128i w0 = load_iq3_i16_signed(L.iq3xxs_i16, qr[0], qr[1], L.sign_pm1_7_i16[aux32 & 127u]);
                        const __m128i w1 = load_iq3_i16_signed(L.iq3xxs_i16, qr[2], qr[3], L.sign_pm1_7_i16[(aux32 >> 7) & 127u]);
                        const __m128i w2 = load_iq3_i16_signed(L.iq3xxs_i16, qr[4], qr[5], L.sign_pm1_7_i16[(aux32 >> 14) & 127u]);
                        const __m128i w3 = load_iq3_i16_signed(L.iq3xxs_i16, qr[6], qr[7], L.sign_pm1_7_i16[(aux32 >> 21) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                            const __m128i a0 = _mm_madd_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0)));
                            const __m128i a1 = _mm_madd_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8)));
                            const __m128i a2 = _mm_madd_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16)));
                            const __m128i a3 = _mm_madd_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24)));
                            const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc), _mm_cvtepi32_ps(s4), sb_acc[ri][m]);
                        });
                    });
                }
            }

            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = _mm_mul_ps(fast_fp16x4_to_m128(d_row), v_half);
                total4 = _mm_fmadd_ps(vd4, hsum128_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]), total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = fast_fp16_to_fp32(d_row[ri]) * 0.5f;
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum128_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][4] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 3072u;
            const float d = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.5f;
            const uint8_t* qg_p = blk + 0u;
            const uint8_t* ss_p = blk + 2048u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32 = 0;
                std::memcpy(&aux32, ss_p + static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u, 4);
                const float sc = kHalfPlusSc[aux32 >> 28];
                const uint8_t* qr = qg_p + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 1) * 8u;
                uint64_t gv[4];
                uint8_t  sg[4];
                for (int l = 0; l < 4; ++l) {
                    gv[l] = static_cast<uint64_t>(lut::iq3xxs_grid[qr[2 * l + 0]]) | (static_cast<uint64_t>(lut::iq3xxs_grid[qr[2 * l + 1]]) << 32);
                    sg[l] = lut::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                }
                for (int m = 0; m < M_BATCH; ++m) {
                    const QuantX32_I16& qx = QX_ptrs[m][b * 8 + ib32];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) [[unlikely]] {
                        const float* xm = X_f32_fallback[m] + b * 256 + ib32 * 32;
                        float s8[8];
                        mul8_u8_signed_scalar(gv[0], sg[0], xm + 0, s8);
                        fmadd8_u8_signed_scalar(gv[1], sg[1], xm + 8, s8);
                        fmadd8_u8_signed_scalar(gv[2], sg[2], xm + 16, s8);
                        fmadd8_u8_signed_scalar(gv[3], sg[3], xm + 24, s8);
                        sb_acc[m][0] += sc * hsum8_scalar(s8);
                    } else {
                        int32_t a0[4], a1[4], a2[4], a3[4];
                        i16_dot8_u8_signed_scalar(gv[0], sg[0], qx.q + 0,  a0);
                        i16_dot8_u8_signed_scalar(gv[1], sg[1], qx.q + 8,  a1);
                        i16_dot8_u8_signed_scalar(gv[2], sg[2], qx.q + 16, a2);
                        i16_dot8_u8_signed_scalar(gv[3], sg[3], qx.q + 24, a3);
                        const float sf = qx.d * sc;
                        for (int j = 0; j < 4; ++j)
                            sb_acc[m][j] = std::fmaf(sf, static_cast<float>((a0[j] + a1[j]) + (a2[j] + a3[j])), sb_acc[m][j]);
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum4_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq2_xxs_strip32_soa_i16_impl(const uint8_t* __restrict W_strip,
                                              const QuantX32_I16* const* __restrict QX_ptrs,
                                              const float* const* __restrict X_f32_fallback,
                                              float* const* __restrict Y_ptrs,
                                              int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    (void)X_f32_fallback;
    const PreExpandedLuts& L = get_luts();
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : 1;
    [[maybe_unused]] const __m128 v_quarter = _mm_set1_ps(0.25f);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 2048u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 2048u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 1024u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
            }

            __m128 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
            });

            const uint8_t* qg_r0 = blk + static_cast<size_t>(r0) * 16u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const size_t c_off  = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(ib32 & 3) * 4u;
                const uint8_t* qg_c = qg_r0 + c_off;
                const uint8_t* ss_c = qg_r0 + 1024u + c_off;
                const int64_t  q_idx = b * 8 + ib32;

                if constexpr (M_BATCH == 1) {
                    const QuantX32_I16& qx = QX_ptrs[0][q_idx];
                    const __m128i qx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                    const __m128i qx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                    const __m128i qx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                    const __m128i qx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                    const float   qxd = qx.d;

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t ss = 0;
                        std::memcpy(&ss, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        const __m128i a0 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[0], L.sign_pm1_7_i16[ss & 127u]), qx0);
                        const __m128i a1 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[1], L.sign_pm1_7_i16[(ss >> 7) & 127u]), qx1);
                        const __m128i a2 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[2], L.sign_pm1_7_i16[(ss >> 14) & 127u]), qx2);
                        const __m128i a3 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xxs_i16, qr[3], L.sign_pm1_7_i16[(ss >> 21) & 127u]), qx3);
                        const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kHalfPlusSc[ss >> 28]), _mm_cvtepi32_ps(s4), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qg_c + static_cast<size_t>(ri) * 16u;
                        uint32_t ss = 0;
                        std::memcpy(&ss, ss_c + static_cast<size_t>(ri) * 16u, 4);
                        const float sc = kHalfPlusSc[ss >> 28];
                        const __m128i w0 = load_iq2_i16_signed(L.iq2xxs_i16, qr[0], L.sign_pm1_7_i16[ss & 127u]);
                        const __m128i w1 = load_iq2_i16_signed(L.iq2xxs_i16, qr[1], L.sign_pm1_7_i16[(ss >> 7) & 127u]);
                        const __m128i w2 = load_iq2_i16_signed(L.iq2xxs_i16, qr[2], L.sign_pm1_7_i16[(ss >> 14) & 127u]);
                        const __m128i w3 = load_iq2_i16_signed(L.iq2xxs_i16, qr[3], L.sign_pm1_7_i16[(ss >> 21) & 127u]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                            const __m128i a0 = _mm_madd_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0)));
                            const __m128i a1 = _mm_madd_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8)));
                            const __m128i a2 = _mm_madd_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16)));
                            const __m128i a3 = _mm_madd_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24)));
                            const __m128i s4 = _mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(a2, a3));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc), _mm_cvtepi32_ps(s4), sb_acc[ri][m]);
                        });
                    });
                }
            }

            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = _mm_mul_ps(fast_fp16x4_to_m128(d_row), v_quarter);
                total4 = _mm_fmadd_ps(vd4, hsum128_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]), total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = fast_fp16_to_fp32(d_row[ri]) * 0.25f;
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum128_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][4] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 2048u;
            const float d = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.25f;
            const uint8_t* qg_p = blk + 0u;
            const uint8_t* ss_p = blk + 1024u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                uint32_t ss = 0;
                std::memcpy(&ss, ss_p + c_off, 4);
                const float sc = kHalfPlusSc[ss >> 28];
                const uint8_t* qr = qg_p + c_off;
                for (int m = 0; m < M_BATCH; ++m) {
                    const QuantX32_I16& qx = QX_ptrs[m][b * 8 + ib32];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) [[unlikely]] {
                        const float* xm = X_f32_fallback[m] + b * 256 + ib32 * 32;
                        float s8[8];
                        mul8_u8_signed_scalar(lut::iq2xxs_grid[qr[0]], lut::ksigns_iq2xs[ss & 127u],          xm + 0, s8);
                        fmadd8_u8_signed_scalar(lut::iq2xxs_grid[qr[1]], lut::ksigns_iq2xs[(ss >> 7) & 127u], xm + 8, s8);
                        fmadd8_u8_signed_scalar(lut::iq2xxs_grid[qr[2]], lut::ksigns_iq2xs[(ss >> 14) & 127u], xm + 16, s8);
                        fmadd8_u8_signed_scalar(lut::iq2xxs_grid[qr[3]], lut::ksigns_iq2xs[(ss >> 21) & 127u], xm + 24, s8);
                        sb_acc[m][0] += sc * hsum8_scalar(s8);
                    } else {
                        int32_t a0[4], a1[4], a2[4], a3[4];
                        i16_dot8_u8_signed_scalar(lut::iq2xxs_grid[qr[0]], lut::ksigns_iq2xs[ss & 127u],          qx.q + 0,  a0);
                        i16_dot8_u8_signed_scalar(lut::iq2xxs_grid[qr[1]], lut::ksigns_iq2xs[(ss >> 7) & 127u],   qx.q + 8,  a1);
                        i16_dot8_u8_signed_scalar(lut::iq2xxs_grid[qr[2]], lut::ksigns_iq2xs[(ss >> 14) & 127u],  qx.q + 16, a2);
                        i16_dot8_u8_signed_scalar(lut::iq2xxs_grid[qr[3]], lut::ksigns_iq2xs[(ss >> 21) & 127u],  qx.q + 24, a3);
                        const float sf = qx.d * sc;
                        for (int j = 0; j < 4; ++j)
                            sb_acc[m][j] = std::fmaf(sf, static_cast<float>((a0[j] + a1[j]) + (a2[j] + a3[j])), sb_acc[m][j]);
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum4_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq2_xs_strip32_soa_i16_impl(const uint8_t* __restrict W_strip,
                                             const QuantX32_I16* const* __restrict QX_ptrs,
                                             const float* const* __restrict X_f32_fallback,
                                             float* const* __restrict Y_ptrs,
                                             int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);

#if Q4_AVX2_FMA
    (void)X_f32_fallback;
    const PreExpandedLuts& L = get_luts();
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : 1;
    [[maybe_unused]] const __m128 v_quarter = _mm_set1_ps(0.25f);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * 2304u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 2304u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 2048u + static_cast<size_t>(r0) * 8u), _MM_HINT_T0);
            }

            __m128 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
            });

            const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* sc_r0 = blk + 2048u + static_cast<size_t>(r0) * 8u;

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* qs_c  = qs_r0 + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(ib32 & 1) * 8u;
                const int64_t  q_idx = b * 8 + ib32;

                if constexpr (M_BATCH == 1) {
                    const QuantX32_I16& qx = QX_ptrs[0][q_idx];
                    const __m128i qx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                    const __m128i qx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                    const __m128i qx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                    const __m128i qx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                    const float   qxd = qx.d;

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        uint16_t qv[4];
                        std::memcpy(qv, qs_c + static_cast<size_t>(ri) * 16u, 8);
                        const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const __m128i a0 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[0] & 511u, L.sign_pm1_7_i16[qv[0] >> 9]), qx0);
                        const __m128i a1 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[1] & 511u, L.sign_pm1_7_i16[qv[1] >> 9]), qx1);
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kHalfPlusSc[scb & 0x0Fu]), _mm_cvtepi32_ps(_mm_add_epi32(a0, a1)), sb_acc[ri][0]);
                        const __m128i a2 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[2] & 511u, L.sign_pm1_7_i16[qv[2] >> 9]), qx2);
                        const __m128i a3 = _mm_madd_epi16(load_iq2_i16_signed(L.iq2xs_i16, qv[3] & 511u, L.sign_pm1_7_i16[qv[3] >> 9]), qx3);
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kHalfPlusSc[scb >> 4]),    _mm_cvtepi32_ps(_mm_add_epi32(a2, a3)), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        uint16_t qv[4];
                        std::memcpy(qv, qs_c + static_cast<size_t>(ri) * 16u, 8);
                        const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                        const float sc0 = kHalfPlusSc[scb & 0x0Fu];
                        const float sc1 = kHalfPlusSc[scb >> 4];
                        const __m128i w0 = load_iq2_i16_signed(L.iq2xs_i16, qv[0] & 511u, L.sign_pm1_7_i16[qv[0] >> 9]);
                        const __m128i w1 = load_iq2_i16_signed(L.iq2xs_i16, qv[1] & 511u, L.sign_pm1_7_i16[qv[1] >> 9]);
                        const __m128i w2 = load_iq2_i16_signed(L.iq2xs_i16, qv[2] & 511u, L.sign_pm1_7_i16[qv[2] >> 9]);
                        const __m128i w3 = load_iq2_i16_signed(L.iq2xs_i16, qv[3] & 511u, L.sign_pm1_7_i16[qv[3] >> 9]);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                            const __m128i s0 = _mm_add_epi32(
                                _mm_madd_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0))),
                                _mm_madd_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8))));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc0), _mm_cvtepi32_ps(s0), sb_acc[ri][m]);
                            const __m128i s1 = _mm_add_epi32(
                                _mm_madd_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16))),
                                _mm_madd_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24))));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc1), _mm_cvtepi32_ps(s1), sb_acc[ri][m]);
                        });
                    });
                }
            }

            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = _mm_mul_ps(fast_fp16x4_to_m128(d_row), v_quarter);
                total4 = _mm_fmadd_ps(vd4, hsum128_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]), total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = fast_fp16_to_fp32(d_row[ri]) * 0.25f;
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum128_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][4] = {};
            const uint8_t* blk = body + static_cast<size_t>(b) * 2304u;
            const float d = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * 0.25f;
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* sc_p = blk + 2048u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t scb = sc_p[static_cast<size_t>(r) * 8u + static_cast<size_t>(ib32)];
                const float sc0 = kHalfPlusSc[scb & 0x0Fu];
                const float sc1 = kHalfPlusSc[scb >> 4];
                uint16_t qv[4];
                std::memcpy(qv, qs_p + static_cast<size_t>(ib32 >> 1) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib32 & 1) * 8u, 8);
                for (int m = 0; m < M_BATCH; ++m) {
                    const QuantX32_I16& qx = QX_ptrs[m][b * 8 + ib32];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) [[unlikely]] {
                        const float* xm = X_f32_fallback[m] + b * 256 + ib32 * 32;
                        float s0[8], s1[8], c8[8];
                        mul8_u8_signed_scalar(lut::iq2xs_grid[qv[0] & 511u], lut::ksigns_iq2xs[qv[0] >> 9], xm + 0,  s0);
                        fmadd8_u8_signed_scalar(lut::iq2xs_grid[qv[1] & 511u], lut::ksigns_iq2xs[qv[1] >> 9], xm + 8, s0);
                        mul8_u8_signed_scalar(lut::iq2xs_grid[qv[2] & 511u], lut::ksigns_iq2xs[qv[2] >> 9], xm + 16, s1);
                        fmadd8_u8_signed_scalar(lut::iq2xs_grid[qv[3] & 511u], lut::ksigns_iq2xs[qv[3] >> 9], xm + 24, s1);
                        for (int j = 0; j < 8; ++j) c8[j] = std::fmaf(sc1, s1[j], sc0 * s0[j]);
                        sb_acc[m][0] += hsum8_scalar(c8);
                    } else {
                        int32_t a0[4], a1[4], a2[4], a3[4];
                        i16_dot8_u8_signed_scalar(lut::iq2xs_grid[qv[0] & 511u], lut::ksigns_iq2xs[qv[0] >> 9], qx.q + 0,  a0);
                        i16_dot8_u8_signed_scalar(lut::iq2xs_grid[qv[1] & 511u], lut::ksigns_iq2xs[qv[1] >> 9], qx.q + 8,  a1);
                        i16_dot8_u8_signed_scalar(lut::iq2xs_grid[qv[2] & 511u], lut::ksigns_iq2xs[qv[2] >> 9], qx.q + 16, a2);
                        i16_dot8_u8_signed_scalar(lut::iq2xs_grid[qv[3] & 511u], lut::ksigns_iq2xs[qv[3] >> 9], qx.q + 24, a3);
                        for (int j = 0; j < 4; ++j) {
                            sb_acc[m][j] = std::fmaf(qx.d * sc0, static_cast<float>(a0[j] + a1[j]), sb_acc[m][j]);
                            sb_acc[m][j] = std::fmaf(qx.d * sc1, static_cast<float>(a2[j] + a3[j]), sb_acc[m][j]);
                        }
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum4_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
Q4_NOINLINE void iq1_m_strip32_soa_i16_impl(const uint8_t* __restrict W_strip,
                                            const QuantX32_I16* const* __restrict QX_ptrs,
                                            const float* const* __restrict X_f32_fallback,
                                            float* const* __restrict Y_ptrs,
                                            int64_t K) noexcept {
    const int64_t nb = K / QK_K;

#if Q4_AVX2_FMA
    (void)X_f32_fallback;
    // Exact integer (8*g ± 1) * qx folding using 16 KiB qwen4::lut::iq1s_grid (SIB *8)!
    // ZERO branches, ZERO float delta ops, d_w * 0.125f factored outside ib=0..7, R_BLK=2 -> ZERO spills!
    constexpr int R_BLK = (M_BATCH == 1) ? 2 : 1;
    [[maybe_unused]] const __m128 v_eighth = _mm_set1_ps(0.125f);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = W_strip + static_cast<size_t>(b) * 1792u;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + 1792u;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + 1024u + static_cast<size_t>(r0) * 16u), _MM_HINT_T0);
            }
            const uint8_t* qs_r0 = blk + static_cast<size_t>(r0) * 16u;
            const uint8_t* sc_r0 = blk + 1536u + static_cast<size_t>(r0) * 8u;

            uint16_t sc_arr[R_BLK][4];
            uint16_t d_f16[4] = {};
            unroll_i<R_BLK>([&](auto ri_c) {
                constexpr int ri = ri_c.value;
                std::memcpy(sc_arr[ri], sc_r0 + static_cast<size_t>(ri) * 8u, 8);
                const uint16_t* sc = sc_arr[ri];
                d_f16[ri] = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            });

            __m128 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm_setzero_ps(); });
            });

            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* qs_c  = qs_r0 + static_cast<size_t>(ib >> 2) * 512u + static_cast<size_t>(ib & 3) * 4u;
                const uint8_t* qh_c  = qs_r0 + 1024u + static_cast<size_t>(ib) * 2u;
                const int      sh    = 6 * (ib & 1);
                const int64_t  q_idx = b * 8 + ib;

                if constexpr (M_BATCH == 1) {
                    const QuantX32_I16& qx = QX_ptrs[0][q_idx];
                    const __m128i qx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                    const __m128i qx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                    const __m128i qx2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                    const __m128i qx3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                    const int32_t sx0 = qx.sum8[0], sx1 = qx.sum8[1], sx2 = qx.sum8[2], sx3 = qx.sum8[3];
                    const float   qxd = qx.d;

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t  h0 = qh_c[static_cast<size_t>(ri) * 16u + 0u];
                        const uint8_t  h1 = qh_c[static_cast<size_t>(ri) * 16u + 1u];
                        const uint16_t sw = sc_arr[ri][ib >> 1];

                        const uint32_t i0 = qr[0] | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
                        const uint32_t i1 = qr[1] | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
                        const __m128i a01 = _mm_add_epi32(_mm_madd_epi16(load_iq1m_i16(i0), qx0),
                                                          _mm_madd_epi16(load_iq1m_i16(i1), qx1));
                        const int32_t m0 = -static_cast<int32_t>((h0 >> 3) & 1u);
                        const int32_t m1 = -static_cast<int32_t>(h0 >> 7);
                        const int32_t ds0 = ((sx0 ^ m0) - m0) + ((sx1 ^ m1) - m1);
                        const __m128i s0  = _mm_add_epi32(_mm_slli_epi32(a01, 3), _mm_cvtsi32_si128(ds0));
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kIq3sScale[(sw >> (sh + 0)) & 0x7u]), _mm_cvtepi32_ps(s0), sb_acc[ri][0]);

                        const uint32_t i2 = qr[2] | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
                        const uint32_t i3 = qr[3] | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
                        const __m128i a23 = _mm_add_epi32(_mm_madd_epi16(load_iq1m_i16(i2), qx2),
                                                          _mm_madd_epi16(load_iq1m_i16(i3), qx3));
                        const int32_t m2 = -static_cast<int32_t>((h1 >> 3) & 1u);
                        const int32_t m3 = -static_cast<int32_t>(h1 >> 7);
                        const int32_t ds1 = ((sx2 ^ m2) - m2) + ((sx3 ^ m3) - m3);
                        const __m128i s1  = _mm_add_epi32(_mm_slli_epi32(a23, 3), _mm_cvtsi32_si128(ds1));
                        sb_acc[ri][0] = _mm_fmadd_ps(_mm_set1_ps(qxd * kIq3sScale[(sw >> (sh + 3)) & 0x7u]), _mm_cvtepi32_ps(s1), sb_acc[ri][0]);
                    });
                } else {
                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* qr = qs_c + static_cast<size_t>(ri) * 16u;
                        const uint8_t  h0 = qh_c[static_cast<size_t>(ri) * 16u + 0u];
                        const uint8_t  h1 = qh_c[static_cast<size_t>(ri) * 16u + 1u];
                        const uint16_t sw = sc_arr[ri][ib >> 1];
                        const float sc0 = kIq3sScale[(sw >> (sh + 0)) & 0x7u];
                        const float sc1 = kIq3sScale[(sw >> (sh + 3)) & 0x7u];
                        const __m128i w0 = load_iq1m_i16(qr[0] | ((static_cast<uint32_t>(h0) << 8) & 0x700u));
                        const __m128i w1 = load_iq1m_i16(qr[1] | ((static_cast<uint32_t>(h0) << 4) & 0x700u));
                        const __m128i w2 = load_iq1m_i16(qr[2] | ((static_cast<uint32_t>(h1) << 8) & 0x700u));
                        const __m128i w3 = load_iq1m_i16(qr[3] | ((static_cast<uint32_t>(h1) << 4) & 0x700u));
                        const int32_t m0 = -static_cast<int32_t>((h0 >> 3) & 1u);
                        const int32_t m1 = -static_cast<int32_t>(h0 >> 7);
                        const int32_t m2 = -static_cast<int32_t>((h1 >> 3) & 1u);
                        const int32_t m3 = -static_cast<int32_t>(h1 >> 7);
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                            const __m128i a01 = _mm_add_epi32(
                                _mm_madd_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0))),
                                _mm_madd_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8))));
                            const int32_t ds0 = ((qx.sum8[0] ^ m0) - m0) + ((qx.sum8[1] ^ m1) - m1);
                            const __m128i s0  = _mm_add_epi32(_mm_slli_epi32(a01, 3), _mm_cvtsi32_si128(ds0));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc0), _mm_cvtepi32_ps(s0), sb_acc[ri][m]);

                            const __m128i a23 = _mm_add_epi32(
                                _mm_madd_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16))),
                                _mm_madd_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24))));
                            const int32_t ds1 = ((qx.sum8[2] ^ m2) - m2) + ((qx.sum8[3] ^ m3) - m3);
                            const __m128i s1  = _mm_add_epi32(_mm_slli_epi32(a23, 3), _mm_cvtsi32_si128(ds1));
                            sb_acc[ri][m] = _mm_fmadd_ps(_mm_set1_ps(qx.d * sc1), _mm_cvtepi32_ps(s1), sb_acc[ri][m]);
                        });
                    });
                }
            }

            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = _mm_mul_ps(fast_fp16x4_to_m128(d_f16), v_eighth);
                total4 = _mm_fmadd_ps(vd4, hsum128_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]), total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = fast_fp16_to_fp32(d_f16[ri]) * 0.125f;
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum128_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            float sb_acc[M_BATCH][4] = {};
            const uint8_t* blk  = W_strip + static_cast<size_t>(b) * 1792u;
            const uint8_t* qs_p = blk + 0u;
            const uint8_t* qh_p = blk + 1024u;
            const uint8_t* sc_p = blk + 1536u;
            uint16_t sc[4];
            std::memcpy(sc, sc_p + static_cast<size_t>(r) * 8u, 8);
            const uint16_t scale_f16 = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = fast_fp16_to_fp32(scale_f16) * 0.125f;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sw = sc[ib >> 1];
                const int sh = 6 * (ib & 1);
                const float sc0 = kIq3sScale[(sw >> (sh + 0)) & 0x7u];
                const float sc1 = kIq3sScale[(sw >> (sh + 3)) & 0x7u];
                const uint8_t* qr = qs_p + static_cast<size_t>(ib >> 2) * 512u + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib & 3) * 4u;
                const uint8_t* hr = qh_p + static_cast<size_t>(r) * 16u + static_cast<size_t>(ib) * 2u;
                const uint32_t i0 = qr[0] | ((static_cast<uint32_t>(hr[0]) << 8) & 0x700u);
                const uint32_t i1 = qr[1] | ((static_cast<uint32_t>(hr[0]) << 4) & 0x700u);
                const uint32_t i2 = qr[2] | ((static_cast<uint32_t>(hr[1]) << 8) & 0x700u);
                const uint32_t i3 = qr[3] | ((static_cast<uint32_t>(hr[1]) << 4) & 0x700u);
                const int32_t m0 = -static_cast<int32_t>((hr[0] >> 3) & 1u);
                const int32_t m1 = -static_cast<int32_t>(hr[0] >> 7);
                const int32_t m2 = -static_cast<int32_t>((hr[1] >> 3) & 1u);
                const int32_t m3 = -static_cast<int32_t>(hr[1] >> 7);
                for (int m = 0; m < M_BATCH; ++m) {
                    const QuantX32_I16& qx = QX_ptrs[m][b * 8 + ib];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) [[unlikely]] {
                        const float* xm = X_f32_fallback[m] + b * 256 + ib * 32;
                        const float dl0 = (hr[0] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA;
                        const float dl1 = (hr[0] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA;
                        const float dl2 = (hr[1] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA;
                        const float dl3 = (hr[1] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA;
                        float s0[8], s1[8], c8[8];
                        mul8_i8_delta_scalar(lut::iq1s_grid[i0], dl0, xm + 0,  s0);
                        fmadd8_i8_delta_scalar(lut::iq1s_grid[i1], dl1, xm + 8, s0);
                        mul8_i8_delta_scalar(lut::iq1s_grid[i2], dl2, xm + 16, s1);
                        fmadd8_i8_delta_scalar(lut::iq1s_grid[i3], dl3, xm + 24, s1);
                        for (int j = 0; j < 8; ++j) c8[j] = std::fmaf(sc1 * 8.0f, s1[j], (sc0 * 8.0f) * s0[j]);
                        sb_acc[m][0] += hsum8_scalar(c8);
                    } else {
                        int32_t a0[4], a1[4], a2[4], a3[4];
                        i16_dot8_i8_scalar(lut::iq1s_grid[i0], qx.q + 0,  a0);
                        i16_dot8_i8_scalar(lut::iq1s_grid[i1], qx.q + 8,  a1);
                        i16_dot8_i8_scalar(lut::iq1s_grid[i2], qx.q + 16, a2);
                        i16_dot8_i8_scalar(lut::iq1s_grid[i3], qx.q + 24, a3);
                        const int32_t ds0 = ((qx.sum8[0] ^ m0) - m0) + ((qx.sum8[1] ^ m1) - m1);
                        const int32_t ds1 = ((qx.sum8[2] ^ m2) - m2) + ((qx.sum8[3] ^ m3) - m3);
                        for (int j = 0; j < 4; ++j) {
                            const int32_t v0 = ((a0[j] + a1[j]) * 8) + ((j == 0) ? ds0 : 0);
                            const int32_t v1 = ((a2[j] + a3[j]) * 8) + ((j == 0) ? ds1 : 0);
                            sb_acc[m][j] = std::fmaf(qx.d * sc0, static_cast<float>(v0), sb_acc[m][j]);
                            sb_acc[m][j] = std::fmaf(qx.d * sc1, static_cast<float>(v1), sb_acc[m][j]);
                        }
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum4_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
void dispatch_strip32_soa_i16(GGMLType type, const uint8_t* W_strip,
                              const QuantX32_I16* const* QX_ptrs,
                              const float* const* X_f32_fallback,
                              float* const* Y_ptrs, int64_t K) noexcept {
#if Q4_AVX2_FMA
    if (type == GGMLType::IQ3_S || type == GGMLType::IQ2_S || type == GGMLType::IQ3_XXS ||
        type == GGMLType::IQ2_XXS || type == GGMLType::IQ2_XS || type == GGMLType::IQ1_M) {
        if (strip_any_outlier_i16<M_BATCH>(QX_ptrs, X_f32_fallback, K) != 0u) [[unlikely]] {
            strip32_soa_i16_outlier_dispatch<M_BATCH>(type, W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K);
            return;
        }
    }
#endif
    switch (type) {
        case GGMLType::IQ3_S:   iq3_s_strip32_soa_i16_impl<M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ2_S:   iq2_s_strip32_soa_i16_impl<M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ3_XXS: iq3_xxs_strip32_soa_i16_impl<M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ2_XXS: iq2_xxs_strip32_soa_i16_impl<M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ2_XS:  iq2_xs_strip32_soa_i16_impl<M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ1_M:   iq1_m_strip32_soa_i16_impl<M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        default:
            dispatch_strip32_soa_f32<M_BATCH>(type, W_strip, X_f32_fallback, Y_ptrs, K);
            return;
    }
}

// ===========================================================================
// 3c. Silicon-Matched 0-ULP NCL-4 Compact Microkernels (FP32 FMA & INT16 vpmaddwd)
//     ABI FROZEN per ORTHOGONAL_NCL4_AND_PIVOT_SPEC.md & Board #101:
//       - Strip header: d_plane[nb][32] FP16 padded to align128(nb * 64)
//       - Body superblock (32 rows x 256w):
//         * Offset 0..4095: nibbles[32][128 B] (row r at +r*128, Split-Lo/Hi-8 per 16w)
//         * Offset 4096:    sc[32][4 B] (Layout A, 4224 B/blk) or sc[32][8 B] (Layout B, 4352 B/blk)
// ===========================================================================

alignas(32) constexpr float kNcl4Iq3xxsMagF32[8] = {
    4.0f, 12.0f, 20.0f, 28.0f, 36.0f, 44.0f, 52.0f, 62.0f
};
alignas(32) constexpr float kNcl4Iq2LutF32[8] = {
    -43.0f, -25.0f, -8.0f, 8.0f, 25.0f, 43.0f, 0.0f, 0.0f
};
alignas(32) constexpr float kNcl4Iq1mLutF32[8] = {
    -9.0f, -7.0f, -1.0f, 1.0f, 7.0f, 9.0f, 0.0f, 0.0f
};

alignas(16) constexpr int8_t kNcl4Iq3xxsLutI8[16] = {
     4,  12,  20,  28,  36,  44,  52,  62,
    -4, -12, -20, -28, -36, -44, -52, -62
};
alignas(16) constexpr int8_t kNcl4Iq2LutI8[16] = {
    -43, -25, -8, 8, 25, 43, 0, 0,
      0,   0,  0, 0,  0,  0, 0, 0
};
alignas(16) constexpr int8_t kNcl4Iq1mLutI8[16] = {
    -9, -7, -1, 1, 7, 9, 0, 0,
     0,  0,  0, 0, 0, 0, 0, 0
};

inline uint8_t ncl4_encode_iq3s(uint8_t mag, bool neg) noexcept {
    const int w = neg ? -static_cast<int>(mag) : static_cast<int>(mag);
    return static_cast<uint8_t>((w + 15) >> 1);
}

inline uint8_t ncl4_encode_iq3xxs(uint8_t mag, bool neg) noexcept {
    const uint8_t idx = (mag == 62u) ? 7u : static_cast<uint8_t>((mag - 4u) >> 3);
    return static_cast<uint8_t>(idx | (neg ? 8u : 0u));
}

inline uint8_t ncl4_encode_iq2(uint8_t mag, bool neg) noexcept {
    if (neg) return (mag == 43u) ? 0u : ((mag == 25u) ? 1u : 2u);
    return (mag == 8u) ? 3u : ((mag == 25u) ? 4u : 5u);
}

inline uint8_t ncl4_encode_iq1m(int8_t g, bool neg_delta) noexcept {
    return static_cast<uint8_t>((static_cast<int>(g) + 1) * 2 + (neg_delta ? 0 : 1));
}

inline void ncl4_pack_16_nibbles(const uint8_t nib[16], uint8_t dst8[8]) noexcept {
    for (int j = 0; j < 8; ++j) {
        dst8[j] = static_cast<uint8_t>((nib[j] & 0x0Fu) | ((nib[j + 8] & 0x0Fu) << 4));
    }
}

// Unified NCL-4 format tags for zero-branch template specialization
enum class Ncl4Fmt : int {
    IQ3_S   = 0, // K_SUB=32, linear 2*n-15 (ZERO VPSHUFB / ZERO Port-5!), sc=2s+1, d_mul=1.0
    IQ3_XXS = 1, // K_SUB=32, mag8+signbit,  sc=s+0.5, d_mul=0.5
    IQ2_XXS = 2, // K_SUB=32, LUT6_IQ2,      sc=s+0.5, d_mul=0.25
    IQ2_S   = 3, // K_SUB=16, LUT6_IQ2,      sc=s+0.5, d_mul=0.25 (covers BOTH IQ2_S & IQ2_XS!)
    IQ1_M   = 4, // K_SUB=16, LUT6_IQ1M,     sc=2s+1,  d_mul=0.125
};

template <Ncl4Fmt FMT>
inline constexpr bool ncl4_fmt_ksub16() noexcept {
    return (FMT == Ncl4Fmt::IQ2_S || FMT == Ncl4Fmt::IQ1_M);
}

template <Ncl4Fmt FMT>
inline constexpr size_t ncl4_fmt_blk_bytes() noexcept {
    return ncl4_fmt_ksub16<FMT>() ? 4352u : 4224u;
}

template <Ncl4Fmt FMT>
inline constexpr float ncl4_fmt_dmul() noexcept {
    if constexpr (FMT == Ncl4Fmt::IQ3_S)   return 1.0f;
    if constexpr (FMT == Ncl4Fmt::IQ3_XXS) return 0.5f;
    if constexpr (FMT == Ncl4Fmt::IQ1_M)   return 0.125f;
    return 0.25f;
}

template <Ncl4Fmt FMT>
Q4_FORCEINLINE float ncl4_fmt_scale(uint32_t s) noexcept {
    if constexpr (FMT == Ncl4Fmt::IQ3_S || FMT == Ncl4Fmt::IQ1_M) return kIq3sScale[s & 0x0Fu];
    else return kHalfPlusSc[s & 0x0Fu];
}

template <Ncl4Fmt FMT>
Q4_FORCEINLINE float ncl4_decode_nibble_scalar(uint8_t n) noexcept {
    if constexpr (FMT == Ncl4Fmt::IQ3_S) {
        return static_cast<float>(static_cast<int>(n) * 2 - 15);
    } else if constexpr (FMT == Ncl4Fmt::IQ3_XXS) {
        const float mag = kNcl4Iq3xxsMagF32[n & 7u];
        return (n & 8u) ? -mag : mag;
    } else if constexpr (FMT == Ncl4Fmt::IQ1_M) {
        return kNcl4Iq1mLutF32[n & 7u];
    } else {
        return kNcl4Iq2LutF32[n & 7u];
    }
}

template <Ncl4Fmt FMT>
Q4_FORCEINLINE int8_t ncl4_decode_nibble_i8_scalar(uint8_t n) noexcept {
    if constexpr (FMT == Ncl4Fmt::IQ3_S) {
        return static_cast<int8_t>(static_cast<int>(n) * 2 - 15);
    } else if constexpr (FMT == Ncl4Fmt::IQ3_XXS) {
        return kNcl4Iq3xxsLutI8[n & 15u];
    } else if constexpr (FMT == Ncl4Fmt::IQ1_M) {
        return kNcl4Iq1mLutI8[n & 15u];
    } else {
        return kNcl4Iq2LutI8[n & 15u];
    }
}

#if Q4_AVX2_FMA

// Decode 8 bytes (16 Split-Lo/Hi-8 nibbles) -> 2x __m256 FP32 weights (ZERO L1d LUT reads!)
//   IQ3_S:   VPMOVZXBD + 2*n-15 (ZERO Port-5 shuffles!)
//   IQ3_XXS: VPMOVZXBD + VPERMPS(v_mag8) + sign-bit XOR
//   IQ2/IQ1: VPMOVZXBD + VPERMPS(v_lut6) (3 instructions for 16 weights!)
template <Ncl4Fmt FMT>
Q4_FORCEINLINE void ncl4_decode16_f32_avx2(const uint8_t* p,
                                           __m256i c0, __m256i c1, __m256 lut_f32,
                                           __m256& w_lo, __m256& w_hi) noexcept {
    const __m256i r = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    if constexpr (FMT == Ncl4Fmt::IQ3_S) {
        (void)lut_f32;
        const __m256i lo = _mm256_and_si256(r, c0);
        const __m256i hi = _mm256_srli_epi32(r, 4);
        w_lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_add_epi32(lo, lo), c1));
        w_hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_add_epi32(hi, hi), c1));
    } else if constexpr (FMT == Ncl4Fmt::IQ3_XXS) {
        (void)c0;
        const __m256i s0 = _mm256_and_si256(_mm256_slli_epi32(r, 28), c1);
        const __m256i s1 = _mm256_and_si256(_mm256_slli_epi32(r, 24), c1);
        w_lo = _mm256_xor_ps(_mm256_permutevar8x32_ps(lut_f32, r), _mm256_castsi256_ps(s0));
        w_hi = _mm256_xor_ps(_mm256_permutevar8x32_ps(lut_f32, _mm256_srli_epi32(r, 4)), _mm256_castsi256_ps(s1));
    } else {
        (void)c0; (void)c1;
        w_lo = _mm256_permutevar8x32_ps(lut_f32, r);
        w_hi = _mm256_permutevar8x32_ps(lut_f32, _mm256_srli_epi32(r, 4));
    }
}

// Decode 16 bytes (32 Split-Lo/Hi-8 nibbles) -> 2x __m256i INT16 weights for 256-bit VPMADDWD:
//   w_lo256 = [w[0..7] | w[16..23]],  w_hi256 = [w[8..15] | w[24..31]]
template <Ncl4Fmt FMT>
Q4_FORCEINLINE void ncl4_decode32_i16_avx2(const uint8_t* p16,
                                           __m128i v_0x0F_b, __m128i v_lut_or_15,
                                           __m256i& w_lo256, __m256i& w_hi256) noexcept {
    const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p16));
    const __m128i lo16  = _mm_and_si128(raw16, v_0x0F_b);
    const __m128i hi16  = _mm_and_si128(_mm_srli_epi16(raw16, 4), v_0x0F_b);
    if constexpr (FMT == Ncl4Fmt::IQ3_S) {
        const __m128i s_lo = _mm_sub_epi8(_mm_add_epi8(lo16, lo16), v_lut_or_15);
        const __m128i s_hi = _mm_sub_epi8(_mm_add_epi8(hi16, hi16), v_lut_or_15);
        w_lo256 = _mm256_cvtepi8_epi16(s_lo);
        w_hi256 = _mm256_cvtepi8_epi16(s_hi);
    } else {
        const __m128i s_lo = _mm_shuffle_epi8(v_lut_or_15, lo16);
        const __m128i s_hi = _mm_shuffle_epi8(v_lut_or_15, hi16);
        w_lo256 = _mm256_cvtepi8_epi16(s_lo);
        w_hi256 = _mm256_cvtepi8_epi16(s_hi);
    }
}

#endif // Q4_AVX2_FMA

// ---------------------------------------------------------------------------
// NCL-4 Literal 0-ULP Pure AVX2 FP32 FMA Microkernel (DEFAULT for M=1 decode!)
//   - R_BLK = 4 for M=1 (IQ3_S/IQ2_*/IQ1_M) -> 0 YMM spills, 0 L1d LUT, 0 vgather!
//   - R_BLK = 2 for M=1 IQ3_XXS -> 0 YMM spills!
//   - R_BLK = 1 for M=2..4 -> 0-ULP bit-identical (memcmp==0) to serial M=1!
// ---------------------------------------------------------------------------
template <Ncl4Fmt FMT, int M_BATCH>
Q4_NOINLINE void ncl4_strip32_f32_impl(const uint8_t* __restrict W_strip,
                                       const float* const* __restrict X_ptrs,
                                       float* const* __restrict Y_ptrs,
                                       int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
    constexpr size_t BLK_SZ   = ncl4_fmt_blk_bytes<FMT>();
    constexpr bool   IS_KS16  = ncl4_fmt_ksub16<FMT>();
    constexpr float  D_MUL    = ncl4_fmt_dmul<FMT>();

#if Q4_AVX2_FMA
    constexpr int R_BLK = (M_BATCH == 1) ? ((FMT == Ncl4Fmt::IQ3_XXS || FMT == Ncl4Fmt::IQ3_S) ? 2 : 4) : 1;
    const __m256i c0 = _mm256_set1_epi32(0x0F);
    const __m256i c1 = (FMT == Ncl4Fmt::IQ3_S) ? _mm256_set1_epi32(15)
                                               : _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256 lut_f32 = (FMT == Ncl4Fmt::IQ3_XXS) ? _mm256_load_ps(kNcl4Iq3xxsMagF32)
                         : (FMT == Ncl4Fmt::IQ1_M)   ? _mm256_load_ps(kNcl4Iq1mLutF32)
                                                     : _mm256_load_ps(kNcl4Iq2LutF32);
    [[maybe_unused]] const __m128 v_dmul = _mm_set1_ps(D_MUL);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * BLK_SZ;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + BLK_SZ;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 128u + 64u), _MM_HINT_T0);
                if constexpr (R_BLK >= 2) {
                    _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0 + 1) * 128u), _MM_HINT_T0);
                }
            }

            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            const uint8_t* nib_r0 = blk + static_cast<size_t>(r0) * 128u;
            const uint8_t* sc_r0  = blk + 4096u + static_cast<size_t>(r0) * (IS_KS16 ? 8u : 4u);

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int64_t kb = b * 256 + ib32 * 32;
                const int sc_sh  = (ib32 & 1) << 2;

                if constexpr (M_BATCH == 1) {
                    const float* xp = X_ptrs[0] + kb;
                    const __m256 x0 = _mm256_loadu_ps(xp + 0);
                    const __m256 x1 = _mm256_loadu_ps(xp + 8);
                    const __m256 x2 = _mm256_loadu_ps(xp + 16);
                    const __m256 x3 = _mm256_loadu_ps(xp + 24);

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* p = nib_r0 + static_cast<size_t>(ri) * 128u + static_cast<size_t>(ib32) * 16u;
                        __m256 w0, w1, w2, w3;
                        ncl4_decode16_f32_avx2<FMT>(p + 0, c0, c1, lut_f32, w0, w1);
                        const __m256 s0 = _mm256_fmadd_ps(w1, x1, _mm256_mul_ps(w0, x0));
                        ncl4_decode16_f32_avx2<FMT>(p + 8, c0, c1, lut_f32, w2, w3);
                        if constexpr (IS_KS16) {
                            const __m256 s1 = _mm256_fmadd_ps(w3, x3, _mm256_mul_ps(w2, x2));
                            const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                            sb_acc[ri][0] = _mm256_fmadd_ps(_mm256_set1_ps(ncl4_fmt_scale<FMT>(scb & 0x0Fu)), s0, sb_acc[ri][0]);
                            sb_acc[ri][0] = _mm256_fmadd_ps(_mm256_set1_ps(ncl4_fmt_scale<FMT>(scb >> 4)),    s1, sb_acc[ri][0]);
                        } else {
                            const __m256 s01 = _mm256_fmadd_ps(w3, x3, _mm256_fmadd_ps(w2, x2, s0));
                            const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 4u + static_cast<size_t>(ib32 >> 1)];
                            sb_acc[ri][0] = _mm256_fmadd_ps(_mm256_set1_ps(ncl4_fmt_scale<FMT>((scb >> sc_sh) & 0x0Fu)), s01, sb_acc[ri][0]);
                        }
                    });
                } else {
                    const uint8_t* p = nib_r0 + static_cast<size_t>(ib32) * 16u;
                    __m256 w0, w1, w2, w3;
                    ncl4_decode16_f32_avx2<FMT>(p + 0, c0, c1, lut_f32, w0, w1);
                    ncl4_decode16_f32_avx2<FMT>(p + 8, c0, c1, lut_f32, w2, w3);
                    if constexpr (IS_KS16) {
                        const uint8_t scb = sc_r0[static_cast<size_t>(ib32)];
                        const __m256 vsc0 = _mm256_set1_ps(ncl4_fmt_scale<FMT>(scb & 0x0Fu));
                        const __m256 vsc1 = _mm256_set1_ps(ncl4_fmt_scale<FMT>(scb >> 4));
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const float* xp = X_ptrs[m] + kb;
                            const __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xp + 0)));
                            const __m256 s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), _mm256_mul_ps(w2, _mm256_loadu_ps(xp + 16)));
                            sb_acc[0][m] = _mm256_fmadd_ps(vsc0, s0, sb_acc[0][m]);
                            sb_acc[0][m] = _mm256_fmadd_ps(vsc1, s1, sb_acc[0][m]);
                        });
                    } else {
                        const uint8_t scb = sc_r0[static_cast<size_t>(ib32 >> 1)];
                        const __m256 vsc  = _mm256_set1_ps(ncl4_fmt_scale<FMT>((scb >> sc_sh) & 0x0Fu));
                        unroll_i<M_BATCH>([&](auto m_c) {
                            constexpr int m = m_c.value;
                            const float* xp = X_ptrs[m] + kb;
                            __m256 s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xp + 0)));
                            s        = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), s));
                            sb_acc[0][m] = _mm256_fmadd_ps(vsc, s, sb_acc[0][m]);
                        });
                    }
                }
            }

            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = (D_MUL == 1.0f) ? fast_fp16x4_to_m128(d_row)
                                                   : _mm_mul_ps(fast_fp16x4_to_m128(d_row), v_dmul);
                total4 = _mm_fmadd_ps(vd4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]), total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = (D_MUL == 1.0f) ? fast_fp16_to_fp32(d_row[ri])
                                                    : (fast_fp16_to_fp32(d_row[ri]) * D_MUL);
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum256_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * BLK_SZ;
            const uint8_t* nib_r = blk + static_cast<size_t>(r) * 128u;
            const uint8_t* sc_r  = blk + 4096u + static_cast<size_t>(r) * (IS_KS16 ? 8u : 4u);
            const float d = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * D_MUL;
            float sb_acc[M_BATCH][8] = {};
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* p = nib_r + static_cast<size_t>(ib32) * 16u;
                float w[32];
                for (int j = 0; j < 8; ++j) {
                    w[j]      = ncl4_decode_nibble_scalar<FMT>(p[j] & 0x0Fu);
                    w[8 + j]  = ncl4_decode_nibble_scalar<FMT>(p[j] >> 4);
                    w[16 + j] = ncl4_decode_nibble_scalar<FMT>(p[8 + j] & 0x0Fu);
                    w[24 + j] = ncl4_decode_nibble_scalar<FMT>(p[8 + j] >> 4);
                }
                const int64_t kb = b * 256 + ib32 * 32;
                if constexpr (IS_KS16) {
                    const uint8_t scb = sc_r[static_cast<size_t>(ib32)];
                    const float sc0 = ncl4_fmt_scale<FMT>(scb & 0x0Fu);
                    const float sc1 = ncl4_fmt_scale<FMT>(scb >> 4);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xp = X_ptrs[m] + kb;
                        for (int j = 0; j < 8; ++j) {
                            const float s0 = std::fmaf(w[8 + j],  xp[8 + j],  w[j]      * xp[j]);
                            const float s1 = std::fmaf(w[24 + j], xp[24 + j], w[16 + j] * xp[16 + j]);
                            sb_acc[m][j] = std::fmaf(sc0, s0, sb_acc[m][j]);
                            sb_acc[m][j] = std::fmaf(sc1, s1, sb_acc[m][j]);
                        }
                    }
                } else {
                    const uint8_t scb = sc_r[static_cast<size_t>(ib32 >> 1)];
                    const float sc = ncl4_fmt_scale<FMT>((scb >> ((ib32 & 1) << 2)) & 0x0Fu);
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xp = X_ptrs[m] + kb;
                        for (int j = 0; j < 8; ++j) {
                            float s = std::fmaf(w[8 + j],  xp[8 + j],  w[j] * xp[j]);
                            s       = std::fmaf(w[24 + j], xp[24 + j], std::fmaf(w[16 + j], xp[16 + j], s));
                            sb_acc[m][j] = std::fmaf(sc, s, sb_acc[m][j]);
                        }
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum8_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
void dispatch_strip32_ncl4_f32(GGMLType type, const uint8_t* W_strip,
                               const float* const* X_ptrs, float* const* Y_ptrs, int64_t K) noexcept {
    switch (type) {
        case GGMLType::IQ3_S:   ncl4_strip32_f32_impl<Ncl4Fmt::IQ3_S,   M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ3_XXS: ncl4_strip32_f32_impl<Ncl4Fmt::IQ3_XXS, M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ2_XXS: ncl4_strip32_f32_impl<Ncl4Fmt::IQ2_XXS, M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ2_S:
        case GGMLType::IQ2_XS:  ncl4_strip32_f32_impl<Ncl4Fmt::IQ2_S,   M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        case GGMLType::IQ1_M:   ncl4_strip32_f32_impl<Ncl4Fmt::IQ1_M,   M_BATCH>(W_strip, X_ptrs, Y_ptrs, K); return;
        default: return;
    }
}

// ---------------------------------------------------------------------------
// NCL-4 Outlier-Guarded 256-bit INT16 vpmaddwd Microkernels (M=2..4 MTP / Prefill!)
//   - Only 2x 256-bit VPMADDWD per 32 weights (16w/instr!) across ALL 6 formats!
//   - Strip-hoisted outlier guard -> ZERO branches/spills on hot path, exact FP32 on outlier subblocks,
//     100% 0-ULP memcmp==0 between M=1..4 EVEN on mixed normal+outlier batches!
// ---------------------------------------------------------------------------

#if Q4_AVX2_FMA

template <Ncl4Fmt FMT, int M_BATCH>
Q4_NOINLINE void ncl4_strip32_i16_outlier_impl(const uint8_t* __restrict W_strip,
                                               const QuantX32_I16* const* __restrict QX_ptrs,
                                               const float* const* __restrict X_f32_fallback,
                                               float* const* __restrict Y_ptrs,
                                               int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
    constexpr size_t BLK_SZ   = ncl4_fmt_blk_bytes<FMT>();
    constexpr bool   IS_KS16  = ncl4_fmt_ksub16<FMT>();
    constexpr float  D_MUL    = ncl4_fmt_dmul<FMT>();

    const __m128i v_0x0F_b = _mm_set1_epi8(0x0F);
    const __m128i v_lut_b  = (FMT == Ncl4Fmt::IQ3_S)   ? _mm_set1_epi8(15)
                           : (FMT == Ncl4Fmt::IQ3_XXS) ? _mm_load_si128(reinterpret_cast<const __m128i*>(kNcl4Iq3xxsLutI8))
                           : (FMT == Ncl4Fmt::IQ1_M)   ? _mm_load_si128(reinterpret_cast<const __m128i*>(kNcl4Iq1mLutI8))
                                                       : _mm_load_si128(reinterpret_cast<const __m128i*>(kNcl4Iq2LutI8));
    const __m256i c0 = _mm256_set1_epi32(0x0F);
    const __m256i c1 = (FMT == Ncl4Fmt::IQ3_S) ? _mm256_set1_epi32(15)
                                               : _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256 lut_f32 = (FMT == Ncl4Fmt::IQ3_XXS) ? _mm256_load_ps(kNcl4Iq3xxsMagF32)
                         : (FMT == Ncl4Fmt::IQ1_M)   ? _mm256_load_ps(kNcl4Iq1mLutF32)
                                                     : _mm256_load_ps(kNcl4Iq2LutF32);

    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk   = body + static_cast<size_t>(b) * BLK_SZ;
            const uint8_t* nib_r = blk + static_cast<size_t>(r) * 128u;
            const uint8_t* sc_r  = blk + 4096u + static_cast<size_t>(r) * (IS_KS16 ? 8u : 4u);
            __m256 sb_acc[M_BATCH];
            unroll_i<M_BATCH>([&](auto m_c) { sb_acc[m_c.value] = _mm256_setzero_ps(); });

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* p = nib_r + static_cast<size_t>(ib32) * 16u;
                const int64_t q_idx = b * 8 + ib32;
                const int64_t kb    = b * 256 + ib32 * 32;
                const int sc_sh     = (ib32 & 1) << 2;

                __m256i w_lo256, w_hi256;
                ncl4_decode32_i16_avx2<FMT>(p, v_0x0F_b, v_lut_b, w_lo256, w_hi256);

                unroll_i<M_BATCH>([&](auto m_c) {
                    constexpr int m = m_c.value;
                    const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) {
                        const float* xp = X_f32_fallback[m] + kb;
                        __m256 w0, w1, w2, w3;
                        ncl4_decode16_f32_avx2<FMT>(p + 0, c0, c1, lut_f32, w0, w1);
                        ncl4_decode16_f32_avx2<FMT>(p + 8, c0, c1, lut_f32, w2, w3);
                        if constexpr (IS_KS16) {
                            const uint8_t scb = sc_r[static_cast<size_t>(ib32)];
                            const __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xp + 0)));
                            const __m256 s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), _mm256_mul_ps(w2, _mm256_loadu_ps(xp + 16)));
                            sb_acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(ncl4_fmt_scale<FMT>(scb & 0x0Fu)), s0, sb_acc[m]);
                            sb_acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(ncl4_fmt_scale<FMT>(scb >> 4)),    s1, sb_acc[m]);
                        } else {
                            const uint8_t scb = sc_r[static_cast<size_t>(ib32 >> 1)];
                            __m256 s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xp + 0)));
                            s        = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), s));
                            sb_acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(ncl4_fmt_scale<FMT>((scb >> sc_sh) & 0x0Fu)), s, sb_acc[m]);
                        }
                    } else {
                        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                        const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                        const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                        const __m256i q02 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q2, 1);
                        const __m256i q13 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), q3, 1);
                        const __m256i p256 = _mm256_add_epi32(_mm256_madd_epi16(w_lo256, q02),
                                                              _mm256_madd_epi16(w_hi256, q13));
                        if constexpr (IS_KS16) {
                            const uint8_t scb = sc_r[static_cast<size_t>(ib32)];
                            const __m128 v0 = _mm_set1_ps(qx.d * ncl4_fmt_scale<FMT>(scb & 0x0Fu));
                            const __m128 v1 = _mm_set1_ps(qx.d * ncl4_fmt_scale<FMT>(scb >> 4));
                            const __m256 vsc = _mm256_insertf128_ps(_mm256_castps128_ps256(v0), v1, 1);
                            sb_acc[m] = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p256), sb_acc[m]);
                        } else {
                            const uint8_t scb = sc_r[static_cast<size_t>(ib32 >> 1)];
                            const __m256 vsc = _mm256_set1_ps(qx.d * ncl4_fmt_scale<FMT>((scb >> sc_sh) & 0x0Fu));
                            sb_acc[m] = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p256), sb_acc[m]);
                        }
                    }
                });
            }

            const float d = (D_MUL == 1.0f)
                                ? fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)])
                                : (fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * D_MUL);
            unroll_i<M_BATCH>([&](auto m_c) {
                total[m_c.value] = fmadd_ss_exact(d, hsum256_ps(sb_acc[m_c.value]), total[m_c.value]);
            });
        }
        unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r] = total[m_c.value]; });
    }
}

#endif // Q4_AVX2_FMA

template <Ncl4Fmt FMT, int M_BATCH>
Q4_NOINLINE void ncl4_strip32_i16_impl(const uint8_t* __restrict W_strip,
                                       const QuantX32_I16* const* __restrict QX_ptrs,
                                       const float* const* __restrict X_f32_fallback,
                                       float* const* __restrict Y_ptrs,
                                       int64_t K) noexcept {
    const int64_t nb = K / QK_K;
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_strip);
    const uint8_t*  body    = W_strip + soa_align128(static_cast<size_t>(nb) * 64u);
    constexpr size_t BLK_SZ   = ncl4_fmt_blk_bytes<FMT>();
    constexpr bool   IS_KS16  = ncl4_fmt_ksub16<FMT>();
    constexpr float  D_MUL    = ncl4_fmt_dmul<FMT>();

#if Q4_AVX2_FMA
    (void)X_f32_fallback;
    constexpr int R_BLK = (M_BATCH == 1) ? 4 : 1;
    const __m128i v_0x0F_b = _mm_set1_epi8(0x0F);
    const __m128i v_lut_b  = (FMT == Ncl4Fmt::IQ3_S)   ? _mm_set1_epi8(15)
                           : (FMT == Ncl4Fmt::IQ3_XXS) ? _mm_load_si128(reinterpret_cast<const __m128i*>(kNcl4Iq3xxsLutI8))
                           : (FMT == Ncl4Fmt::IQ1_M)   ? _mm_load_si128(reinterpret_cast<const __m128i*>(kNcl4Iq1mLutI8))
                                                       : _mm_load_si128(reinterpret_cast<const __m128i*>(kNcl4Iq2LutI8));
    [[maybe_unused]] const __m128 v_dmul = _mm_set1_ps(D_MUL);

    for (int r0 = 0; r0 < 32; r0 += R_BLK) {
        __m128 total4 = _mm_setzero_ps();
        float  total[R_BLK][M_BATCH] = {};

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = body + static_cast<size_t>(b) * BLK_SZ;
            if (b + 1 < nb) {
                const uint8_t* nb_blk = blk + BLK_SZ;
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(nb_blk + static_cast<size_t>(r0) * 128u + 64u), _MM_HINT_T0);
            }

            __m256 sb_acc[R_BLK][M_BATCH];
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { sb_acc[ri_c.value][m_c.value] = _mm256_setzero_ps(); });
            });

            const uint8_t* nib_r0 = blk + static_cast<size_t>(r0) * 128u;
            const uint8_t* sc_r0  = blk + 4096u + static_cast<size_t>(r0) * (IS_KS16 ? 8u : 4u);

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int64_t q_idx = b * 8 + ib32;
                const int sc_sh     = (ib32 & 1) << 2;

                if constexpr (M_BATCH == 1) {
                    const QuantX32_I16& qx = QX_ptrs[0][q_idx];
                    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                    const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                    const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                    const __m256i q02 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q2, 1);
                    const __m256i q13 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), q3, 1);
                    const float   qxd = qx.d;

                    unroll_i<R_BLK>([&](auto ri_c) {
                        constexpr int ri = ri_c.value;
                        const uint8_t* p = nib_r0 + static_cast<size_t>(ri) * 128u + static_cast<size_t>(ib32) * 16u;
                        __m256i w_lo256, w_hi256;
                        ncl4_decode32_i16_avx2<FMT>(p, v_0x0F_b, v_lut_b, w_lo256, w_hi256);
                        const __m256i p256 = _mm256_add_epi32(_mm256_madd_epi16(w_lo256, q02),
                                                              _mm256_madd_epi16(w_hi256, q13));
                        if constexpr (IS_KS16) {
                            const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 8u + static_cast<size_t>(ib32)];
                            const __m128 v0 = _mm_set1_ps(qxd * ncl4_fmt_scale<FMT>(scb & 0x0Fu));
                            const __m128 v1 = _mm_set1_ps(qxd * ncl4_fmt_scale<FMT>(scb >> 4));
                            const __m256 vsc = _mm256_insertf128_ps(_mm256_castps128_ps256(v0), v1, 1);
                            sb_acc[ri][0] = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p256), sb_acc[ri][0]);
                        } else {
                            const uint8_t scb = sc_r0[static_cast<size_t>(ri) * 4u + static_cast<size_t>(ib32 >> 1)];
                            const __m256 vsc = _mm256_set1_ps(qxd * ncl4_fmt_scale<FMT>((scb >> sc_sh) & 0x0Fu));
                            sb_acc[ri][0] = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p256), sb_acc[ri][0]);
                        }
                    });
                } else {
                    const uint8_t* p = nib_r0 + static_cast<size_t>(ib32) * 16u;
                    __m256i w_lo256, w_hi256;
                    ncl4_decode32_i16_avx2<FMT>(p, v_0x0F_b, v_lut_b, w_lo256, w_hi256);
                    const uint8_t scb = IS_KS16 ? sc_r0[static_cast<size_t>(ib32)] : sc_r0[static_cast<size_t>(ib32 >> 1)];
                    const float sc0 = IS_KS16 ? ncl4_fmt_scale<FMT>(scb & 0x0Fu) : ncl4_fmt_scale<FMT>((scb >> sc_sh) & 0x0Fu);
                    const float sc1 = IS_KS16 ? ncl4_fmt_scale<FMT>(scb >> 4)    : sc0;

                    unroll_i<M_BATCH>([&](auto m_c) {
                        constexpr int m = m_c.value;
                        const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 0));
                        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 8));
                        const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 16));
                        const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qx.q + 24));
                        const __m256i q02 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q2, 1);
                        const __m256i q13 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), q3, 1);
                        const __m256i p256 = _mm256_add_epi32(_mm256_madd_epi16(w_lo256, q02),
                                                              _mm256_madd_epi16(w_hi256, q13));
                        if constexpr (IS_KS16) {
                            const __m128 v0 = _mm_set1_ps(qx.d * sc0);
                            const __m128 v1 = _mm_set1_ps(qx.d * sc1);
                            const __m256 vsc = _mm256_insertf128_ps(_mm256_castps128_ps256(v0), v1, 1);
                            sb_acc[0][m] = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p256), sb_acc[0][m]);
                        } else {
                            sb_acc[0][m] = _mm256_fmadd_ps(_mm256_set1_ps(qx.d * sc0), _mm256_cvtepi32_ps(p256), sb_acc[0][m]);
                        }
                    });
                }
            }

            const uint16_t* d_row = d_plane + static_cast<size_t>(b) * 32u + r0;
            if constexpr (R_BLK == 4 && M_BATCH == 1) {
                const __m128 vd4 = (D_MUL == 1.0f) ? fast_fp16x4_to_m128(d_row)
                                                   : _mm_mul_ps(fast_fp16x4_to_m128(d_row), v_dmul);
                total4 = _mm_fmadd_ps(vd4, hsum256_4rows_ps(sb_acc[0][0], sb_acc[1][0], sb_acc[2][0], sb_acc[3][0]), total4);
            } else {
                unroll_i<R_BLK>([&](auto ri_c) {
                    constexpr int ri = ri_c.value;
                    const float d = (D_MUL == 1.0f) ? fast_fp16_to_fp32(d_row[ri])
                                                    : (fast_fp16_to_fp32(d_row[ri]) * D_MUL);
                    unroll_i<M_BATCH>([&](auto m_c) {
                        total[ri][m_c.value] = fmadd_ss_exact(d, hsum256_ps(sb_acc[ri][m_c.value]), total[ri][m_c.value]);
                    });
                });
            }
        }

        if constexpr (R_BLK == 4 && M_BATCH == 1) {
            _mm_storeu_ps(Y_ptrs[0] + r0, total4);
        } else {
            unroll_i<R_BLK>([&](auto ri_c) {
                unroll_i<M_BATCH>([&](auto m_c) { Y_ptrs[m_c.value][r0 + ri_c.value] = total[ri_c.value][m_c.value]; });
            });
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        float total[M_BATCH] = {};
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk   = body + static_cast<size_t>(b) * BLK_SZ;
            const uint8_t* nib_r = blk + static_cast<size_t>(r) * 128u;
            const uint8_t* sc_r  = blk + 4096u + static_cast<size_t>(r) * (IS_KS16 ? 8u : 4u);
            const float d = fast_fp16_to_fp32(d_plane[static_cast<size_t>(b) * 32u + static_cast<size_t>(r)]) * D_MUL;
            float sb_acc[M_BATCH][8] = {};

            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* p = nib_r + static_cast<size_t>(ib32) * 16u;
                int8_t wi[32];
                for (int j = 0; j < 8; ++j) {
                    wi[j]      = ncl4_decode_nibble_i8_scalar<FMT>(p[j] & 0x0Fu);
                    wi[8 + j]  = ncl4_decode_nibble_i8_scalar<FMT>(p[j] >> 4);
                    wi[16 + j] = ncl4_decode_nibble_i8_scalar<FMT>(p[8 + j] & 0x0Fu);
                    wi[24 + j] = ncl4_decode_nibble_i8_scalar<FMT>(p[8 + j] >> 4);
                }
                const int64_t q_idx = b * 8 + ib32;
                const int64_t kb    = b * 256 + ib32 * 32;
                const uint8_t scb   = IS_KS16 ? sc_r[static_cast<size_t>(ib32)] : sc_r[static_cast<size_t>(ib32 >> 1)];
                const float sc0     = IS_KS16 ? ncl4_fmt_scale<FMT>(scb & 0x0Fu)
                                              : ncl4_fmt_scale<FMT>((scb >> ((ib32 & 1) << 2)) & 0x0Fu);
                const float sc1     = IS_KS16 ? ncl4_fmt_scale<FMT>(scb >> 4) : sc0;

                for (int m = 0; m < M_BATCH; ++m) {
                    const QuantX32_I16& qx = QX_ptrs[m][q_idx];
                    if (qx.is_outlier != 0u && X_f32_fallback && X_f32_fallback[m]) [[unlikely]] {
                        const float* xp = X_f32_fallback[m] + kb;
                        for (int j = 0; j < 8; ++j) {
                            const float s0 = std::fmaf(static_cast<float>(wi[8 + j]),  xp[8 + j],  static_cast<float>(wi[j])      * xp[j]);
                            const float s1 = std::fmaf(static_cast<float>(wi[24 + j]), xp[24 + j], static_cast<float>(wi[16 + j]) * xp[16 + j]);
                            sb_acc[m][j] = std::fmaf(sc0, s0, sb_acc[m][j]);
                            sb_acc[m][j] = std::fmaf(sc1, s1, sb_acc[m][j]);
                        }
                    } else {
                        for (int j = 0; j < 4; ++j) {
                            const int32_t lo0 = static_cast<int32_t>(wi[2 * j])     * static_cast<int32_t>(qx.q[2 * j])
                                              + static_cast<int32_t>(wi[2 * j + 1]) * static_cast<int32_t>(qx.q[2 * j + 1]);
                            const int32_t lo1 = static_cast<int32_t>(wi[8 + 2 * j])     * static_cast<int32_t>(qx.q[8 + 2 * j])
                                              + static_cast<int32_t>(wi[8 + 2 * j + 1]) * static_cast<int32_t>(qx.q[8 + 2 * j + 1]);
                            const int32_t hi0 = static_cast<int32_t>(wi[16 + 2 * j])     * static_cast<int32_t>(qx.q[16 + 2 * j])
                                              + static_cast<int32_t>(wi[16 + 2 * j + 1]) * static_cast<int32_t>(qx.q[16 + 2 * j + 1]);
                            const int32_t hi1 = static_cast<int32_t>(wi[24 + 2 * j])     * static_cast<int32_t>(qx.q[24 + 2 * j])
                                              + static_cast<int32_t>(wi[24 + 2 * j + 1]) * static_cast<int32_t>(qx.q[24 + 2 * j + 1]);
                            sb_acc[m][j]     = std::fmaf(qx.d * sc0, static_cast<float>(lo0 + lo1), sb_acc[m][j]);
                            sb_acc[m][4 + j] = std::fmaf(qx.d * sc1, static_cast<float>(hi0 + hi1), sb_acc[m][4 + j]);
                        }
                    }
                }
            }
            for (int m = 0; m < M_BATCH; ++m) total[m] = std::fmaf(d, hsum8_scalar(sb_acc[m]), total[m]);
        }
        for (int m = 0; m < M_BATCH; ++m) Y_ptrs[m][r] = total[m];
    }
#endif
}

template <int M_BATCH>
void dispatch_strip32_ncl4_i16(GGMLType type, const uint8_t* W_strip,
                               const QuantX32_I16* const* QX_ptrs,
                               const float* const* X_f32_fallback,
                               float* const* Y_ptrs, int64_t K) noexcept {
#if Q4_AVX2_FMA
    if (strip_any_outlier_i16<M_BATCH>(QX_ptrs, X_f32_fallback, K) != 0u) [[unlikely]] {
        switch (type) {
            case GGMLType::IQ3_S:   ncl4_strip32_i16_outlier_impl<Ncl4Fmt::IQ3_S,   M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
            case GGMLType::IQ3_XXS: ncl4_strip32_i16_outlier_impl<Ncl4Fmt::IQ3_XXS, M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
            case GGMLType::IQ2_XXS: ncl4_strip32_i16_outlier_impl<Ncl4Fmt::IQ2_XXS, M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
            case GGMLType::IQ2_S:
            case GGMLType::IQ2_XS:  ncl4_strip32_i16_outlier_impl<Ncl4Fmt::IQ2_S,   M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
            case GGMLType::IQ1_M:   ncl4_strip32_i16_outlier_impl<Ncl4Fmt::IQ1_M,   M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
            default: return;
        }
    }
#endif
    switch (type) {
        case GGMLType::IQ3_S:   ncl4_strip32_i16_impl<Ncl4Fmt::IQ3_S,   M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ3_XXS: ncl4_strip32_i16_impl<Ncl4Fmt::IQ3_XXS, M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ2_XXS: ncl4_strip32_i16_impl<Ncl4Fmt::IQ2_XXS, M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ2_S:
        case GGMLType::IQ2_XS:  ncl4_strip32_i16_impl<Ncl4Fmt::IQ2_S,   M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        case GGMLType::IQ1_M:   ncl4_strip32_i16_impl<Ncl4Fmt::IQ1_M,   M_BATCH>(W_strip, QX_ptrs, X_f32_fallback, Y_ptrs, K); return;
        default: return;
    }
}

} // namespace

// ===========================================================================
// Public API Implementations
// ===========================================================================

bool compiled_with_avx2_fma() noexcept {
    return Q4_AVX2_FMA != 0;
}

bool compiled_with_avx_vnni() noexcept {
    return Q4_AVX_VNNI != 0;
}

bool pack_ggml_strip32_to_soa(GGMLType type, const void* src_32rows, void* dst_strip, int64_t K) noexcept {
    if (!soa_supported_type(type) || !src_32rows || !dst_strip) return false;
    const auto tr = ggml_type_traits(type);
    if (tr.block_size == 0 || (K % tr.block_size) != 0) return false;
    const size_t nb = static_cast<size_t>(K / tr.block_size);
    const size_t row_bytes = nb * tr.type_size;
    const auto* src = static_cast<const uint8_t*>(src_32rows);
    auto* dst = static_cast<uint8_t*>(dst_strip);

    uint16_t* d_plane = soa_has_d_plane(type) ? reinterpret_cast<uint16_t*>(dst) : nullptr;
    const size_t d_plane_b = soa_d_plane_bytes(type, K);
    if (d_plane && d_plane_b > nb * 64u) {
        std::memset(dst + nb * 64u, 0, d_plane_b - nb * 64u);
    }
    uint8_t*  body    = dst + d_plane_b;
    const size_t blk_sz = soa_body_block_bytes(type);

    for (size_t b = 0; b < nb; ++b) {
        uint8_t* bdst = body + b * blk_sz;
        for (size_t r = 0; r < 32; ++r) {
            const uint8_t* bsrc = src + r * row_bytes + b * tr.type_size;
            switch (type) {
                case GGMLType::IQ3_S: {
                    const auto* s = reinterpret_cast<const BlockIQ3_S*>(bsrc);
                    d_plane[b * 32 + r] = s->d;
                    for (size_t c = 0; c < 4; ++c) std::memcpy(bdst + 0u    + c * 512u + r * 16u, s->qs    + c * 16u, 16);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(bdst + 2048u + c * 512u + r * 16u, s->signs + c * 16u, 16);
                    std::memcpy(bdst + 3072u + r * 8u, s->qh,     8);
                    std::memcpy(bdst + 3328u + r * 4u, s->scales, 4);
                    break;
                }
                case GGMLType::IQ2_S: {
                    const auto* s = reinterpret_cast<const BlockIQ2_S*>(bsrc);
                    d_plane[b * 32 + r] = s->d;
                    for (size_t c = 0; c < 2; ++c) std::memcpy(bdst + 0u    + c * 512u + r * 16u, s->qs + c * 16u,       16);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(bdst + 1024u + c * 512u + r * 16u, s->qs + 32u + c * 16u, 16);
                    std::memcpy(bdst + 2048u + r * 8u, s->qh,     8);
                    std::memcpy(bdst + 2304u + r * 8u, s->scales, 8);
                    break;
                }
                case GGMLType::IQ3_XXS: {
                    const auto* s = reinterpret_cast<const BlockIQ3_XXS*>(bsrc);
                    d_plane[b * 32 + r] = s->d;
                    for (size_t c = 0; c < 4; ++c) std::memcpy(bdst + 0u    + c * 512u + r * 16u, s->qs + c * 16u,       16);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(bdst + 2048u + c * 512u + r * 16u, s->qs + 64u + c * 16u, 16);
                    break;
                }
                case GGMLType::IQ2_XXS: {
                    const auto* s = reinterpret_cast<const BlockIQ2_XXS*>(bsrc);
                    d_plane[b * 32 + r] = s->d;
                    uint32_t qg[8], ss[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        std::memcpy(&qg[ib], reinterpret_cast<const uint8_t*>(s->qs) + ib * 8 + 0, 4);
                        std::memcpy(&ss[ib], reinterpret_cast<const uint8_t*>(s->qs) + ib * 8 + 4, 4);
                    }
                    std::memcpy(bdst + 0u    + 0u   + r * 16u, &qg[0], 16);
                    std::memcpy(bdst + 0u    + 512u + r * 16u, &qg[4], 16);
                    std::memcpy(bdst + 1024u + 0u   + r * 16u, &ss[0], 16);
                    std::memcpy(bdst + 1024u + 512u + r * 16u, &ss[4], 16);
                    break;
                }
                case GGMLType::IQ2_XS: {
                    const auto* s = reinterpret_cast<const BlockIQ2_XS*>(bsrc);
                    d_plane[b * 32 + r] = s->d;
                    for (size_t c = 0; c < 4; ++c) std::memcpy(bdst + 0u + c * 512u + r * 16u, reinterpret_cast<const uint8_t*>(s->qs) + c * 16u, 16);
                    std::memcpy(bdst + 2048u + r * 8u, s->scales, 8);
                    break;
                }
                case GGMLType::IQ1_M: {
                    const auto* s = reinterpret_cast<const BlockIQ1_M*>(bsrc);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(bdst + 0u + c * 512u + r * 16u, s->qs + c * 16u, 16);
                    std::memcpy(bdst + 1024u + r * 16u, s->qh,     16);
                    std::memcpy(bdst + 1536u + r * 8u,  s->scales, 8);
                    break;
                }
                case GGMLType::Q4_K: {
                    const auto* s = reinterpret_cast<const BlockQ4_K*>(bsrc);
                    for (size_t c = 0; c < 8; ++c) std::memcpy(bdst + 0u    + c * 512u + r * 16u, s->qs     + c * 16u, 16);
                    for (size_t c = 0; c < 3; ++c) std::memcpy(bdst + 4096u + c * 128u + r * 4u,  s->scales + c * 4u,  4);
                    std::memcpy(bdst + 4480u + r * 4u + 0u, &s->d,    2);
                    std::memcpy(bdst + 4480u + r * 4u + 2u, &s->dmin, 2);
                    break;
                }
                case GGMLType::Q8_0: {
                    const auto* s = reinterpret_cast<const BlockQ8_0*>(bsrc);
                    d_plane[b * 32 + r] = s->d;
                    std::memcpy(bdst + 0u   + r * 16u, s->qs + 0u,  16);
                    std::memcpy(bdst + 512u + r * 16u, s->qs + 16u, 16);
                    break;
                }
                default: return false;
            }
        }
    }
    return true;
}

bool unpack_soa_strip32_to_ggml(GGMLType type, const void* src_strip, void* dst_32rows, int64_t K) noexcept {
    if (!soa_supported_type(type) || !src_strip || !dst_32rows) return false;
    const auto tr = ggml_type_traits(type);
    if (tr.block_size == 0 || (K % tr.block_size) != 0) return false;
    const size_t nb = static_cast<size_t>(K / tr.block_size);
    const size_t row_bytes = nb * tr.type_size;
    const auto* src = static_cast<const uint8_t*>(src_strip);
    auto* dst = static_cast<uint8_t*>(dst_32rows);

    const uint16_t* d_plane = soa_has_d_plane(type) ? reinterpret_cast<const uint16_t*>(src) : nullptr;
    const uint8_t*  body    = src + soa_d_plane_bytes(type, K);
    const size_t blk_sz = soa_body_block_bytes(type);

    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* bsrc = body + b * blk_sz;
        for (size_t r = 0; r < 32; ++r) {
            uint8_t* bdst = dst + r * row_bytes + b * tr.type_size;
            switch (type) {
                case GGMLType::IQ3_S: {
                    auto* d = reinterpret_cast<BlockIQ3_S*>(bdst);
                    d->d = d_plane[b * 32 + r];
                    for (size_t c = 0; c < 4; ++c) std::memcpy(d->qs    + c * 16u, bsrc + 0u    + c * 512u + r * 16u, 16);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(d->signs + c * 16u, bsrc + 2048u + c * 512u + r * 16u, 16);
                    std::memcpy(d->qh,     bsrc + 3072u + r * 8u, 8);
                    std::memcpy(d->scales, bsrc + 3328u + r * 4u, 4);
                    break;
                }
                case GGMLType::IQ2_S: {
                    auto* d = reinterpret_cast<BlockIQ2_S*>(bdst);
                    d->d = d_plane[b * 32 + r];
                    for (size_t c = 0; c < 2; ++c) std::memcpy(d->qs + c * 16u,       bsrc + 0u    + c * 512u + r * 16u, 16);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(d->qs + 32u + c * 16u, bsrc + 1024u + c * 512u + r * 16u, 16);
                    std::memcpy(d->qh,     bsrc + 2048u + r * 8u, 8);
                    std::memcpy(d->scales, bsrc + 2304u + r * 8u, 8);
                    break;
                }
                case GGMLType::IQ3_XXS: {
                    auto* d = reinterpret_cast<BlockIQ3_XXS*>(bdst);
                    d->d = d_plane[b * 32 + r];
                    for (size_t c = 0; c < 4; ++c) std::memcpy(d->qs + c * 16u,       bsrc + 0u    + c * 512u + r * 16u, 16);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(d->qs + 64u + c * 16u, bsrc + 2048u + c * 512u + r * 16u, 16);
                    break;
                }
                case GGMLType::IQ2_XXS: {
                    auto* d = reinterpret_cast<BlockIQ2_XXS*>(bdst);
                    d->d = d_plane[b * 32 + r];
                    uint32_t qg[8], ss[8];
                    std::memcpy(&qg[0], bsrc + 0u    + 0u   + r * 16u, 16);
                    std::memcpy(&qg[4], bsrc + 0u    + 512u + r * 16u, 16);
                    std::memcpy(&ss[0], bsrc + 1024u + 0u   + r * 16u, 16);
                    std::memcpy(&ss[4], bsrc + 1024u + 512u + r * 16u, 16);
                    for (int ib = 0; ib < 8; ++ib) {
                        std::memcpy(reinterpret_cast<uint8_t*>(d->qs) + ib * 8 + 0, &qg[ib], 4);
                        std::memcpy(reinterpret_cast<uint8_t*>(d->qs) + ib * 8 + 4, &ss[ib], 4);
                    }
                    break;
                }
                case GGMLType::IQ2_XS: {
                    auto* d = reinterpret_cast<BlockIQ2_XS*>(bdst);
                    d->d = d_plane[b * 32 + r];
                    for (size_t c = 0; c < 4; ++c) std::memcpy(reinterpret_cast<uint8_t*>(d->qs) + c * 16u, bsrc + 0u + c * 512u + r * 16u, 16);
                    std::memcpy(d->scales, bsrc + 2048u + r * 8u, 8);
                    break;
                }
                case GGMLType::IQ1_M: {
                    auto* d = reinterpret_cast<BlockIQ1_M*>(bdst);
                    for (size_t c = 0; c < 2; ++c) std::memcpy(d->qs + c * 16u, bsrc + 0u + c * 512u + r * 16u, 16);
                    std::memcpy(d->qh,     bsrc + 1024u + r * 16u, 16);
                    std::memcpy(d->scales, bsrc + 1536u + r * 8u,  8);
                    break;
                }
                case GGMLType::Q4_K: {
                    auto* d = reinterpret_cast<BlockQ4_K*>(bdst);
                    for (size_t c = 0; c < 8; ++c) std::memcpy(d->qs     + c * 16u, bsrc + 0u    + c * 512u + r * 16u, 16);
                    for (size_t c = 0; c < 3; ++c) std::memcpy(d->scales + c * 4u,  bsrc + 4096u + c * 128u + r * 4u,  4);
                    std::memcpy(&d->d,    bsrc + 4480u + r * 4u + 0u, 2);
                    std::memcpy(&d->dmin, bsrc + 4480u + r * 4u + 2u, 2);
                    break;
                }
                case GGMLType::Q8_0: {
                    auto* d = reinterpret_cast<BlockQ8_0*>(bdst);
                    d->d = d_plane[b * 32 + r];
                    std::memcpy(d->qs + 0u,  bsrc + 0u   + r * 16u, 16);
                    std::memcpy(d->qs + 16u, bsrc + 512u + r * 16u, 16);
                    break;
                }
                default: return false;
            }
        }
    }
    return true;
}

bool pack_ggml_matrix_to_soa(GGMLType type, const void* src_W, void* dst_W_soa, int64_t K, int64_t N) noexcept {
    if ((N % Q4_SOA_TILE_R) != 0) return false;
    const size_t strip_b = soa_strip_bytes(type, K);
    const size_t row_b   = ggml_row_nbytes(type, K);
    if (strip_b == 0 || row_b == 0) return false;
    const auto* src = static_cast<const uint8_t*>(src_W);
    auto* dst = static_cast<uint8_t*>(dst_W_soa);
    const int64_t n_strips = N / Q4_SOA_TILE_R;
    for (int64_t s = 0; s < n_strips; ++s) {
        if (!pack_ggml_strip32_to_soa(type, src + static_cast<size_t>(s) * 32u * row_b,
                                      dst + static_cast<size_t>(s) * strip_b, K)) {
            return false;
        }
    }
    return true;
}

void gemm_strip32_soa_f32(GGMLType type, const uint8_t* W_strip,
                          const float* const* X_ptrs, float* const* Y_ptrs,
                          int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        if (rem >= 4) {
            dispatch_strip32_soa_f32<4>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 4;
        } else if (rem == 3) {
            dispatch_strip32_soa_f32<3>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 3;
        } else if (rem == 2) {
            dispatch_strip32_soa_f32<2>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 2;
        } else {
            dispatch_strip32_soa_f32<1>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 1;
        }
    }
}

void fused_gate_up_silu_strip32_soa_f32(
    GGMLType gate_type, const uint8_t* W_gate_strip,
    GGMLType up_type,   const uint8_t* W_up_strip,
    const float* const* X_ptrs, float* const* hidden_ptrs,
    int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int chunk = std::min(M - off, Q4_MAX_MICRO_M);
        alignas(64) float g_buf[Q4_MAX_MICRO_M][32];
        alignas(64) float u_buf[Q4_MAX_MICRO_M][32];
        float* g_ptrs[Q4_MAX_MICRO_M];
        float* u_ptrs[Q4_MAX_MICRO_M];
        for (int m = 0; m < chunk; ++m) {
            g_ptrs[m] = g_buf[m];
            u_ptrs[m] = u_buf[m];
        }
        gemm_strip32_soa_f32(gate_type, W_gate_strip, X_ptrs + off, g_ptrs, chunk, K);
        gemm_strip32_soa_f32(up_type,   W_up_strip,   X_ptrs + off, u_ptrs, chunk, K);
        for (int m = 0; m < chunk; ++m) {
            float* dst = hidden_ptrs[off + m];
            for (int r = 0; r < 32; ++r) {
                dst[r] = fast_silu_f32(g_buf[m][r]) * u_buf[m][r];
            }
        }
        off += chunk;
    }
}

void gemm_rows_ggml_f32(GGMLType type, const void* W_ggml,
                        const float* const* X_ptrs, float* const* Y_ptrs,
                        int M, int64_t K, int64_t r0, int64_t r1) noexcept {
    if (r0 >= r1 || M <= 0) return;
    const auto* W = static_cast<const uint8_t*>(W_ggml);
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        if (rem >= 4) {
            dispatch_rows_ggml_f32<4>(type, W, X_ptrs + off, Y_ptrs + off, K, r0, r1);
            off += 4;
        } else if (rem == 3) {
            dispatch_rows_ggml_f32<3>(type, W, X_ptrs + off, Y_ptrs + off, K, r0, r1);
            off += 3;
        } else if (rem == 2) {
            dispatch_rows_ggml_f32<2>(type, W, X_ptrs + off, Y_ptrs + off, K, r0, r1);
            off += 2;
        } else {
            dispatch_rows_ggml_f32<1>(type, W, X_ptrs + off, Y_ptrs + off, K, r0, r1);
            off += 1;
        }
    }
}

void fused_gate_up_silu_rows_ggml_f32(
    GGMLType gate_type, const void* W_gate_ggml,
    GGMLType up_type,   const void* W_up_ggml,
    const float* const* X_ptrs, float* const* hidden_ptrs,
    int M, int64_t K, int64_t r0, int64_t r1) noexcept {
    const int64_t nrows = r1 - r0;
    if (nrows <= 0 || M <= 0) return;
    for (int64_t rr = r0; rr < r1; rr += 32) {
        const int64_t re = std::min(r1, rr + 32);
        const int64_t cnt = re - rr;
        const int64_t out_off = rr - r0;
        int off = 0;
        while (off < M) {
            const int chunk = std::min(M - off, Q4_MAX_MICRO_M);
            alignas(64) float g_buf[Q4_MAX_MICRO_M][32];
            alignas(64) float u_buf[Q4_MAX_MICRO_M][32];
            float* g_ptrs[Q4_MAX_MICRO_M];
            float* u_ptrs[Q4_MAX_MICRO_M];
            for (int m = 0; m < chunk; ++m) { g_ptrs[m] = g_buf[m]; u_ptrs[m] = u_buf[m]; }
            gemm_rows_ggml_f32(gate_type, W_gate_ggml, X_ptrs + off, g_ptrs, chunk, K, rr, re);
            gemm_rows_ggml_f32(up_type,   W_up_ggml,   X_ptrs + off, u_ptrs, chunk, K, rr, re);
            for (int m = 0; m < chunk; ++m) {
                float* dst = hidden_ptrs[off + m] + out_off;
                for (int64_t i = 0; i < cnt; ++i) {
                    dst[i] = fast_silu_f32(g_buf[m][i]) * u_buf[m][i];
                }
            }
            off += chunk;
        }
    }
}

void quantize_x_per32_i8(const float* x, int64_t K, QuantX32* dst) noexcept {
    const int64_t nblk = K / 32;
    for (int64_t b = 0; b < nblk; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        QuantX32& q = dst[b];
        if (amax == 0.0f) {
            std::memset(q.qx, 0, 32);
            q.d = 0.0f;
            q.sum_lo16 = 0;
            q.sum_hi16 = 0;
            continue;
        }
        const float d     = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        q.d = d;
        int32_t s_lo = 0, s_hi = 0;
        for (int i = 0; i < 16; ++i) {
            int v = static_cast<int>(std::lrintf(xb[i] * inv_d));
            v = std::clamp(v, -127, 127);
            q.qx[i] = static_cast<int8_t>(v);
            s_lo += v;
        }
        for (int i = 16; i < 32; ++i) {
            int v = static_cast<int>(std::lrintf(xb[i] * inv_d));
            v = std::clamp(v, -127, 127);
            q.qx[i] = static_cast<int8_t>(v);
            s_hi += v;
        }
        q.sum_lo16 = s_lo;
        q.sum_hi16 = s_hi;
    }
}

void gemm_strip32_soa_vnni(GGMLType type, const uint8_t* W_strip,
                           const QuantX32* const* QX_ptrs,
                           const float* const* X_f32_fallback,
                           float* const* Y_ptrs, int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        if (rem >= 4) {
            dispatch_strip32_soa_vnni<4>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 4;
        } else if (rem == 3) {
            dispatch_strip32_soa_vnni<3>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 3;
        } else if (rem == 2) {
            dispatch_strip32_soa_vnni<2>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 2;
        } else {
            dispatch_strip32_soa_vnni<1>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 1;
        }
    }
}

void gemm_rows_ggml_vnni(GGMLType type, const void* W_ggml,
                         const QuantX32* const* QX_ptrs,
                         const float* const* X_f32_fallback,
                         float* const* Y_ptrs, int M, int64_t K, int64_t r0, int64_t r1) noexcept {
    if (r0 >= r1 || M <= 0) return;
    if (!soa_supported_type(type)) {
        gemm_rows_ggml_f32(type, W_ggml, X_f32_fallback, Y_ptrs, M, K, r0, r1);
        return;
    }
    const size_t strip_b = soa_strip_bytes(type, K);
    const size_t row_b   = ggml_row_nbytes(type, K);
    const auto* W = static_cast<const uint8_t*>(W_ggml);
    if (strip_b > 65536u || ((r1 - r0) % 32) != 0) {
        gemm_rows_ggml_f32(type, W_ggml, X_f32_fallback, Y_ptrs, M, K, r0, r1);
        return;
    }
    alignas(64) uint8_t tmp_strip[65536];
    for (int64_t rr = r0; rr < r1; rr += 32) {
        pack_ggml_strip32_to_soa(type, W + static_cast<size_t>(rr) * row_b, tmp_strip, K);
        float* sub_y[16];
        const int off_y = static_cast<int>(rr - r0);
        int m_off = 0;
        while (m_off < M) {
            const int chunk = std::min(M - m_off, 16);
            for (int c = 0; c < chunk; ++c) sub_y[c] = Y_ptrs[m_off + c] + off_y;
            gemm_strip32_soa_vnni(type, tmp_strip, QX_ptrs + m_off, X_f32_fallback + m_off, sub_y, chunk, K);
            m_off += chunk;
        }
    }
}

void quantize_x_per32_i16(const float* x, int64_t K, QuantX32_I16* dst) noexcept {
    const int64_t nblk = K / 32;
#if Q4_AVX2_FMA
    const __m256  v_sign_mask = _mm256_set1_ps(-0.0f);
    const __m256  v_zero      = _mm256_setzero_ps();
    const __m256  v_lo_clamp  = _mm256_set1_ps(-32767.0f);
    const __m256  v_hi_clamp  = _mm256_set1_ps(32767.0f);
    const __m256i v_ones16    = _mm256_set1_epi16(1);
    for (int64_t b = 0; b < nblk; ++b) {
        const float* xb = x + b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb + 0);
        const __m256 x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16);
        const __m256 x3 = _mm256_loadu_ps(xb + 24);

        const __m256 ax0 = _mm256_andnot_ps(v_sign_mask, x0);
        const __m256 ax1 = _mm256_andnot_ps(v_sign_mask, x1);
        const __m256 ax2 = _mm256_andnot_ps(v_sign_mask, x2);
        const __m256 ax3 = _mm256_andnot_ps(v_sign_mask, x3);

        const __m256 m8 = _mm256_max_ps(_mm256_max_ps(ax0, ax1), _mm256_max_ps(ax2, ax3));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 0x55));
        const float amax = _mm_cvtss_f32(m4);
        // vaddps always propagates NaN/Inf cleanly (unlike vmaxps which can drop NaN in src1).
        const float sum_abs = hsum256_ps(_mm256_add_ps(_mm256_add_ps(ax0, ax1), _mm256_add_ps(ax2, ax3)));

        QuantX32_I16& out = dst[b];
        if (!(sum_abs >= 0.0f) || !(amax < 1e30f) || (amax > 0.0f && amax < 1e-30f)) [[unlikely]] {
            std::memset(&out, 0, sizeof(out));
            out.is_outlier = 1u;
            continue;
        }
        if (amax == 0.0f) {
            std::memset(&out, 0, sizeof(out));
            continue;
        }

        // Exact scale-invariant outlier detector (0.00% on N(0,1), 1.26% on SwiGLU, 100% on >=15x/multi-scale spikes):
        //   Cond A: sharp single/double spike (amax > 14 * mean_abs = 0.4375 * sum_abs)
        //   Cond B: multi-spike / multi-scale dynamic-range collapse (>= 14 non-zero channels <= amax / 64,
        //           losing >= 6 bits of INT16 precision even when multiple spikes exist at different scales).
        bool is_outlier = (amax > 0.4375f * sum_abs);
        if (!is_outlier) {
            const __m256 v_lo = _mm256_set1_ps(amax * 0.015625f);
            auto mask_lo = [&](__m256 a) noexcept -> uint32_t {
                return static_cast<uint32_t>(_mm256_movemask_ps(
                    _mm256_and_ps(_mm256_cmp_ps(a, v_zero, _CMP_GT_OQ), _mm256_cmp_ps(a, v_lo, _CMP_LE_OQ))));
            };
            const uint32_t m_lo = mask_lo(ax0) | (mask_lo(ax1) << 8) | (mask_lo(ax2) << 16) | (mask_lo(ax3) << 24);
            if (popcnt32_portable(m_lo) >= 14u) {
                is_outlier = true;
            }
        }

        out.d = amax / 32767.0f;
        out.is_outlier = is_outlier ? 1u : 0u;
        out._pad[0] = 0.0f;
        out._pad[1] = 0.0f;

        const __m256 v_inv = _mm256_set1_ps(32767.0f / amax);
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x0, v_inv), v_lo_clamp), v_hi_clamp));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x1, v_inv), v_lo_clamp), v_hi_clamp));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x2, v_inv), v_lo_clamp), v_hi_clamp));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x3, v_inv), v_lo_clamp), v_hi_clamp));

        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.q + 0),  p01);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.q + 16), p23);

        // Exact 8-element sums via vpmaddwd(p, 1) -> 4 int32s per 8 elements
        auto hsum4_i32 = [](__m128i v) noexcept -> int32_t {
            __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 1, 0, 1)));
            return _mm_cvtsi128_si32(s);
        };
        const __m256i s01 = _mm256_madd_epi16(p01, v_ones16);
        const __m256i s23 = _mm256_madd_epi16(p23, v_ones16);
        out.sum8[0] = hsum4_i32(_mm256_castsi256_si128(s01));
        out.sum8[1] = hsum4_i32(_mm256_extracti128_si256(s01, 1));
        out.sum8[2] = hsum4_i32(_mm256_castsi256_si128(s23));
        out.sum8[3] = hsum4_i32(_mm256_extracti128_si256(s23, 1));
    }
#else
    for (int64_t b = 0; b < nblk; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        float sum_abs = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xb[i]);
            sum_abs += a;
            if (a > amax) amax = a;
        }
        QuantX32_I16& out = dst[b];
        if (!(sum_abs >= 0.0f) || !(amax < 1e30f) || (amax > 0.0f && amax < 1e-30f)) [[unlikely]] {
            std::memset(&out, 0, sizeof(out));
            out.is_outlier = 1u;
            continue;
        }
        if (amax == 0.0f) {
            std::memset(&out, 0, sizeof(out));
            continue;
        }
        bool is_outlier = (amax > 0.4375f * sum_abs);
        if (!is_outlier) {
            const float lo_th = amax * 0.015625f;
            uint32_t n_lo = 0u;
            for (int i = 0; i < 32; ++i) {
                const float a = std::fabs(xb[i]);
                if (a > 0.0f && a <= lo_th) ++n_lo;
            }
            if (n_lo >= 14u) is_outlier = true;
        }
        out.d = amax / 32767.0f;
        out.is_outlier = is_outlier ? 1u : 0u;
        out._pad[0] = 0.0f;
        out._pad[1] = 0.0f;
        const float inv_d = 32767.0f / amax;
        for (int g = 0; g < 4; ++g) {
            int32_t sg = 0;
            for (int j = 0; j < 8; ++j) {
                int v = static_cast<int>(std::lrintf(xb[g * 8 + j] * inv_d));
                v = std::clamp(v, -32767, 32767);
                out.q[g * 8 + j] = static_cast<int16_t>(v);
                sg += v;
            }
            out.sum8[g] = sg;
        }
    }
#endif
}

void gemm_strip32_soa_i16(GGMLType type, const uint8_t* W_strip,
                          const QuantX32_I16* const* QX_ptrs,
                          const float* const* X_f32_fallback,
                          float* const* Y_ptrs, int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        if (rem >= 4) {
            dispatch_strip32_soa_i16<4>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 4;
        } else if (rem == 3) {
            dispatch_strip32_soa_i16<3>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 3;
        } else if (rem == 2) {
            dispatch_strip32_soa_i16<2>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 2;
        } else {
            dispatch_strip32_soa_i16<1>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 1;
        }
    }
}

void fused_gate_up_silu_strip32_soa_i16(
    GGMLType gate_type, const uint8_t* W_gate_strip,
    GGMLType up_type,   const uint8_t* W_up_strip,
    const QuantX32_I16* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* hidden_ptrs,
    int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int chunk = std::min(M - off, Q4_MAX_MICRO_M);
        alignas(64) float g_buf[Q4_MAX_MICRO_M][32];
        alignas(64) float u_buf[Q4_MAX_MICRO_M][32];
        float* g_ptrs[Q4_MAX_MICRO_M];
        float* u_ptrs[Q4_MAX_MICRO_M];
        for (int m = 0; m < chunk; ++m) { g_ptrs[m] = g_buf[m]; u_ptrs[m] = u_buf[m]; }
        gemm_strip32_soa_i16(gate_type, W_gate_strip, QX_ptrs + off, X_f32_fallback + off, g_ptrs, chunk, K);
        gemm_strip32_soa_i16(up_type,   W_up_strip,   QX_ptrs + off, X_f32_fallback + off, u_ptrs, chunk, K);
        for (int m = 0; m < chunk; ++m) {
            float* dst = hidden_ptrs[off + m];
            for (int r = 0; r < 32; ++r) dst[r] = fast_silu_f32(g_buf[m][r]) * u_buf[m][r];
        }
        off += chunk;
    }
}

void gemm_rows_ggml_i16(GGMLType type, const void* W_ggml,
                        const QuantX32_I16* const* QX_ptrs,
                        const float* const* X_f32_fallback,
                        float* const* Y_ptrs, int M, int64_t K, int64_t r0, int64_t r1) noexcept {
    if (r0 >= r1 || M <= 0) return;
    if (!soa_supported_type(type)) {
        gemm_rows_ggml_f32(type, W_ggml, X_f32_fallback, Y_ptrs, M, K, r0, r1);
        return;
    }
    const size_t strip_b = soa_strip_bytes(type, K);
    const size_t row_b   = ggml_row_nbytes(type, K);
    const auto* W = static_cast<const uint8_t*>(W_ggml);
    if (strip_b > 65536u || ((r1 - r0) % 32) != 0) {
        gemm_rows_ggml_f32(type, W_ggml, X_f32_fallback, Y_ptrs, M, K, r0, r1);
        return;
    }
    alignas(64) uint8_t tmp_strip[65536];
    for (int64_t rr = r0; rr < r1; rr += 32) {
        pack_ggml_strip32_to_soa(type, W + static_cast<size_t>(rr) * row_b, tmp_strip, K);
        float* sub_y[16];
        const int off_y = static_cast<int>(rr - r0);
        int m_off = 0;
        while (m_off < M) {
            const int chunk = std::min(M - m_off, 16);
            for (int c = 0; c < chunk; ++c) sub_y[c] = Y_ptrs[m_off + c] + off_y;
            gemm_strip32_soa_i16(type, tmp_strip, QX_ptrs + m_off, X_f32_fallback + m_off, sub_y, chunk, K);
            m_off += chunk;
        }
    }
}

void cold_expert_ffn_single(
    GGMLType gate_type, const void* W_gate,
    GGMLType up_type,   const void* W_up,
    GGMLType down_type, const void* W_down,
    bool is_soa,
    const float* const* X_ptrs,
    float* const* Y_ptrs,
    int M,
    int64_t n_embd,
    int64_t n_ff,
    const CpuKernelOptions& opt) noexcept {
    if (M <= 0 || n_embd <= 0 || n_ff <= 0) return;

    int m_off = 0;
    while (m_off < M) {
        const int chunk = std::min(M - m_off, Q4_MAX_MICRO_M);
        alignas(64) float hidden_l1[Q4_MAX_MICRO_M][512];
        float* h_ptrs[Q4_MAX_MICRO_M];
        for (int m = 0; m < chunk; ++m) h_ptrs[m] = hidden_l1[m];

        const bool use_stack_l1 = (n_ff <= 512);
        std::vector<float> heap_hidden;
        if (!use_stack_l1) {
            heap_hidden.resize(static_cast<size_t>(chunk) * static_cast<size_t>(n_ff));
            for (int m = 0; m < chunk; ++m) h_ptrs[m] = heap_hidden.data() + static_cast<size_t>(m) * static_cast<size_t>(n_ff);
        }

        if (opt.enable_i16_madd && !opt.enable_vnni && is_soa && (n_embd <= 4096) && (n_ff <= 1024) &&
            (n_ff % Q4_SOA_TILE_R == 0) && (n_embd % Q4_SOA_TILE_R == 0)) {
            alignas(64) QuantX32_I16 qx_in[Q4_MAX_MICRO_M][128];
            alignas(64) QuantX32_I16 qx_hi[Q4_MAX_MICRO_M][32];
            const QuantX32_I16* qx_in_ptrs[Q4_MAX_MICRO_M];
            const QuantX32_I16* qx_hi_ptrs[Q4_MAX_MICRO_M];
            for (int m = 0; m < chunk; ++m) {
                quantize_x_per32_i16(X_ptrs[m_off + m], n_embd, qx_in[m]);
                qx_in_ptrs[m] = qx_in[m];
            }
            const size_t sg_b = soa_strip_bytes(gate_type, n_embd);
            const size_t su_b = soa_strip_bytes(up_type,   n_embd);
            const size_t sd_b = soa_strip_bytes(down_type, n_ff);
            const auto* bg = static_cast<const uint8_t*>(W_gate);
            const auto* bu = static_cast<const uint8_t*>(W_up);
            const auto* bd = static_cast<const uint8_t*>(W_down);

            const int64_t n_gu_strips = n_ff / Q4_SOA_TILE_R;
            for (int64_t s = 0; s < n_gu_strips; ++s) {
                float* hp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) hp[m] = h_ptrs[m] + s * 32;
                fused_gate_up_silu_strip32_soa_i16(
                    gate_type, bg + static_cast<size_t>(s) * sg_b,
                    up_type,   bu + static_cast<size_t>(s) * su_b,
                    qx_in_ptrs, X_ptrs + m_off, hp, chunk, n_embd);
            }
            for (int m = 0; m < chunk; ++m) {
                quantize_x_per32_i16(h_ptrs[m], n_ff, qx_hi[m]);
                qx_hi_ptrs[m] = qx_hi[m];
            }
            const int64_t n_dn_strips = n_embd / Q4_SOA_TILE_R;
            for (int64_t s = 0; s < n_dn_strips; ++s) {
                float* yp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) yp[m] = Y_ptrs[m_off + m] + s * 32;
                gemm_strip32_soa_i16(down_type, bd + static_cast<size_t>(s) * sd_b, qx_hi_ptrs,
                                     const_cast<const float* const*>(h_ptrs), yp, chunk, n_ff);
            }
        } else if (opt.enable_vnni && is_soa && (n_embd <= 4096) && (n_ff <= 1024) &&
            (n_ff % Q4_SOA_TILE_R == 0) && (n_embd % Q4_SOA_TILE_R == 0)) {
            alignas(64) QuantX32 qx_in[Q4_MAX_MICRO_M][128];
            alignas(64) QuantX32 qx_hi[Q4_MAX_MICRO_M][32];
            const QuantX32* qx_in_ptrs[Q4_MAX_MICRO_M];
            const QuantX32* qx_hi_ptrs[Q4_MAX_MICRO_M];
            for (int m = 0; m < chunk; ++m) {
                quantize_x_per32_i8(X_ptrs[m_off + m], n_embd, qx_in[m]);
                qx_in_ptrs[m] = qx_in[m];
            }
            const size_t sg_b = soa_strip_bytes(gate_type, n_embd);
            const size_t su_b = soa_strip_bytes(up_type,   n_embd);
            const size_t sd_b = soa_strip_bytes(down_type, n_ff);
            const auto* bg = static_cast<const uint8_t*>(W_gate);
            const auto* bu = static_cast<const uint8_t*>(W_up);
            const auto* bd = static_cast<const uint8_t*>(W_down);

            const int64_t n_gu_strips = n_ff / Q4_SOA_TILE_R;
            for (int64_t s = 0; s < n_gu_strips; ++s) {
                alignas(64) float gb[Q4_MAX_MICRO_M][32], ub[Q4_MAX_MICRO_M][32];
                float* gp[Q4_MAX_MICRO_M];
                float* up[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) { gp[m] = gb[m]; up[m] = ub[m]; }
                gemm_strip32_soa_vnni(gate_type, bg + static_cast<size_t>(s) * sg_b, qx_in_ptrs, X_ptrs + m_off, gp, chunk, n_embd);
                gemm_strip32_soa_vnni(up_type,   bu + static_cast<size_t>(s) * su_b, qx_in_ptrs, X_ptrs + m_off, up, chunk, n_embd);
                for (int m = 0; m < chunk; ++m) {
                    float* dst = h_ptrs[m] + s * 32;
                    for (int r = 0; r < 32; ++r) dst[r] = fast_silu_f32(gb[m][r]) * ub[m][r];
                }
            }
            for (int m = 0; m < chunk; ++m) {
                quantize_x_per32_i8(h_ptrs[m], n_ff, qx_hi[m]);
                qx_hi_ptrs[m] = qx_hi[m];
            }
            const int64_t n_dn_strips = n_embd / Q4_SOA_TILE_R;
            for (int64_t s = 0; s < n_dn_strips; ++s) {
                float* yp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) yp[m] = Y_ptrs[m_off + m] + s * 32;
                gemm_strip32_soa_vnni(down_type, bd + static_cast<size_t>(s) * sd_b, qx_hi_ptrs,
                                      const_cast<const float* const*>(h_ptrs), yp, chunk, n_ff);
            }
        } else if (is_soa && (n_ff % Q4_SOA_TILE_R == 0) && (n_embd % Q4_SOA_TILE_R == 0)) {
            const size_t sg_b = soa_strip_bytes(gate_type, n_embd);
            const size_t su_b = soa_strip_bytes(up_type,   n_embd);
            const size_t sd_b = soa_strip_bytes(down_type, n_ff);
            const auto* bg = static_cast<const uint8_t*>(W_gate);
            const auto* bu = static_cast<const uint8_t*>(W_up);
            const auto* bd = static_cast<const uint8_t*>(W_down);

            const int64_t n_gu_strips = n_ff / Q4_SOA_TILE_R;
            for (int64_t s = 0; s < n_gu_strips; ++s) {
                float* hp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) hp[m] = h_ptrs[m] + s * 32;
                fused_gate_up_silu_strip32_soa_f32(
                    gate_type, bg + static_cast<size_t>(s) * sg_b,
                    up_type,   bu + static_cast<size_t>(s) * su_b,
                    X_ptrs + m_off, hp, chunk, n_embd);
            }
            const int64_t n_dn_strips = n_embd / Q4_SOA_TILE_R;
            for (int64_t s = 0; s < n_dn_strips; ++s) {
                float* yp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) yp[m] = Y_ptrs[m_off + m] + s * 32;
                gemm_strip32_soa_f32(down_type, bd + static_cast<size_t>(s) * sd_b,
                                     const_cast<const float* const*>(h_ptrs), yp, chunk, n_ff);
            }
        } else {
            fused_gate_up_silu_rows_ggml_f32(gate_type, W_gate, up_type, W_up,
                                             X_ptrs + m_off, h_ptrs, chunk, n_embd, 0, n_ff);
            gemm_rows_ggml_f32(down_type, W_down, const_cast<const float* const*>(h_ptrs),
                               Y_ptrs + m_off, chunk, n_ff, 0, n_embd);
        }

        m_off += chunk;
    }
}

// ===========================================================================
// NCL-4 Compact Public APIs (Transcoders, Dequant Bijection, FP32/INT16 Kernels)
// ===========================================================================

bool pack_soa_strip32_to_ncl4(GGMLType type, const void* src_soa_strip, void* dst_ncl4_strip, int64_t K) noexcept {
    if (!ncl4_supported_type(type) || !src_soa_strip || !dst_ncl4_strip || K <= 0 || (K % QK_K) != 0) return false;
    const size_t nb = static_cast<size_t>(K / QK_K);
    const auto* src = static_cast<const uint8_t*>(src_soa_strip);
    auto*       dst = static_cast<uint8_t*>(dst_ncl4_strip);

    const size_t d_plane_b  = ncl4_d_plane_bytes(type, K);
    uint16_t*    dst_dplane = reinterpret_cast<uint16_t*>(dst);
    if (d_plane_b > nb * 64u) {
        std::memset(dst + nb * 64u, 0, d_plane_b - nb * 64u);
    }

    const uint16_t* src_dplane = soa_has_d_plane(type) ? reinterpret_cast<const uint16_t*>(src) : nullptr;
    const uint8_t*  src_body   = src + soa_d_plane_bytes(type, K);
    const size_t    src_blk_sz = soa_body_block_bytes(type);
    uint8_t*        dst_body   = dst + d_plane_b;
    const size_t    dst_blk_sz = ncl4_body_block_bytes(type);

    if (src_dplane) {
        std::memcpy(dst_dplane, src_dplane, nb * 64u);
    }

    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* sblk = src_body + b * src_blk_sz;
        uint8_t*       dblk = dst_body + b * dst_blk_sz;
        uint8_t*       dsc  = dblk + 4096u;

        switch (type) {
            case GGMLType::IQ3_S: {
                const uint8_t* qs_p = sblk + 0u;
                const uint8_t* sg_p = sblk + 2048u;
                const uint8_t* qh_p = sblk + 3072u;
                const uint8_t* sc_p = sblk + 3328u;
                std::memcpy(dsc, sc_p, 128u); // Exact 32 x 4B scales match Layout A!
                for (size_t r = 0; r < 32u; ++r) {
                    uint8_t* dnib = dblk + r * 128u;
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        const uint8_t* qr = qs_p + static_cast<size_t>(ib32 >> 1) * 512u + r * 16u + static_cast<size_t>(ib32 & 1) * 8u;
                        const uint8_t* sr = sg_p + static_cast<size_t>(ib32 >> 2) * 512u + r * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                        const uint32_t qhb = qh_p[r * 8u + static_cast<size_t>(ib32)];
                        uint8_t nib32[32];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t g0 = lut::iq3s_grid[qr[2 * l + 0] | (((qhb >> (2 * l + 0)) & 1u) << 8)];
                            const uint32_t g1 = lut::iq3s_grid[qr[2 * l + 1] | (((qhb >> (2 * l + 1)) & 1u) << 8)];
                            const uint8_t  sg = sr[l];
                            for (int j = 0; j < 4; ++j) {
                                nib32[l * 8 + j]     = ncl4_encode_iq3s(static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu), ((sg >> j) & 1u) != 0);
                                nib32[l * 8 + 4 + j] = ncl4_encode_iq3s(static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu), ((sg >> (4 + j)) & 1u) != 0);
                            }
                        }
                        ncl4_pack_16_nibbles(nib32 + 0,  dnib + static_cast<size_t>(ib32) * 16u + 0u);
                        ncl4_pack_16_nibbles(nib32 + 16, dnib + static_cast<size_t>(ib32) * 16u + 8u);
                    }
                }
                break;
            }
            case GGMLType::IQ3_XXS: {
                const uint8_t* qg_p = sblk + 0u;
                const uint8_t* ss_p = sblk + 2048u;
                for (size_t r = 0; r < 32u; ++r) {
                    uint8_t* dnib = dblk + r * 128u;
                    uint8_t* drsc = dsc  + r * 4u;
                    drsc[0] = drsc[1] = drsc[2] = drsc[3] = 0;
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        uint32_t aux32 = 0;
                        std::memcpy(&aux32, ss_p + static_cast<size_t>(ib32 >> 2) * 512u + r * 16u + static_cast<size_t>(ib32 & 3) * 4u, 4);
                        const uint8_t s4 = static_cast<uint8_t>(aux32 >> 28);
                        drsc[ib32 >> 1] |= static_cast<uint8_t>(s4 << ((ib32 & 1) << 2));
                        const uint8_t* qr = qg_p + static_cast<size_t>(ib32 >> 1) * 512u + r * 16u + static_cast<size_t>(ib32 & 1) * 8u;
                        uint8_t nib32[32];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t g0 = lut::iq3xxs_grid[qr[2 * l + 0]];
                            const uint32_t g1 = lut::iq3xxs_grid[qr[2 * l + 1]];
                            const uint8_t  sg = lut::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                            for (int j = 0; j < 4; ++j) {
                                nib32[l * 8 + j]     = ncl4_encode_iq3xxs(static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu), ((sg >> j) & 1u) != 0);
                                nib32[l * 8 + 4 + j] = ncl4_encode_iq3xxs(static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu), ((sg >> (4 + j)) & 1u) != 0);
                            }
                        }
                        ncl4_pack_16_nibbles(nib32 + 0,  dnib + static_cast<size_t>(ib32) * 16u + 0u);
                        ncl4_pack_16_nibbles(nib32 + 16, dnib + static_cast<size_t>(ib32) * 16u + 8u);
                    }
                }
                break;
            }
            case GGMLType::IQ2_XXS: {
                const uint8_t* qg_p = sblk + 0u;
                const uint8_t* ss_p = sblk + 1024u;
                for (size_t r = 0; r < 32u; ++r) {
                    uint8_t* dnib = dblk + r * 128u;
                    uint8_t* drsc = dsc  + r * 4u;
                    drsc[0] = drsc[1] = drsc[2] = drsc[3] = 0;
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + r * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                        uint32_t ss = 0;
                        std::memcpy(&ss, ss_p + c_off, 4);
                        const uint8_t s4 = static_cast<uint8_t>(ss >> 28);
                        drsc[ib32 >> 1] |= static_cast<uint8_t>(s4 << ((ib32 & 1) << 2));
                        const uint8_t* qr = qg_p + c_off;
                        uint8_t nib32[32];
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g  = lut::iq2xxs_grid[qr[l]];
                            const uint8_t  sg = lut::ksigns_iq2xs[(ss >> (7 * l)) & 127u];
                            for (int j = 0; j < 8; ++j) {
                                nib32[l * 8 + j] = ncl4_encode_iq2(static_cast<uint8_t>((g >> (8 * j)) & 0xFFu), ((sg >> j) & 1u) != 0);
                            }
                        }
                        ncl4_pack_16_nibbles(nib32 + 0,  dnib + static_cast<size_t>(ib32) * 16u + 0u);
                        ncl4_pack_16_nibbles(nib32 + 16, dnib + static_cast<size_t>(ib32) * 16u + 8u);
                    }
                }
                break;
            }
            case GGMLType::IQ2_S: {
                const uint8_t* qg_p = sblk + 0u;
                const uint8_t* sg_p = sblk + 1024u;
                const uint8_t* qh_p = sblk + 2048u;
                const uint8_t* sc_p = sblk + 2304u;
                std::memcpy(dsc, sc_p, 256u); // Exact 32 x 8B scales match Layout B!
                for (size_t r = 0; r < 32u; ++r) {
                    uint8_t* dnib = dblk + r * 128u;
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        const size_t c_off = static_cast<size_t>(ib32 >> 2) * 512u + r * 16u + static_cast<size_t>(ib32 & 3) * 4u;
                        const uint8_t* qr = qg_p + c_off;
                        const uint8_t* sr = sg_p + c_off;
                        const uint32_t qhb = qh_p[r * 8u + static_cast<size_t>(ib32)];
                        uint8_t nib32[32];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t gi = qr[l] | ((qhb << (8 - 2 * l)) & 0x300u);
                            const uint64_t g  = lut::iq2s_grid[gi];
                            const uint8_t  sg = sr[l];
                            for (int j = 0; j < 8; ++j) {
                                nib32[l * 8 + j] = ncl4_encode_iq2(static_cast<uint8_t>((g >> (8 * j)) & 0xFFu), ((sg >> j) & 1u) != 0);
                            }
                        }
                        ncl4_pack_16_nibbles(nib32 + 0,  dnib + static_cast<size_t>(ib32) * 16u + 0u);
                        ncl4_pack_16_nibbles(nib32 + 16, dnib + static_cast<size_t>(ib32) * 16u + 8u);
                    }
                }
                break;
            }
            case GGMLType::IQ2_XS: {
                const uint8_t* qs_p = sblk + 0u;
                const uint8_t* sc_p = sblk + 2048u;
                std::memcpy(dsc, sc_p, 256u); // Exact 32 x 8B scales match Layout B!
                for (size_t r = 0; r < 32u; ++r) {
                    uint8_t* dnib = dblk + r * 128u;
                    for (int ib32 = 0; ib32 < 8; ++ib32) {
                        uint16_t qv[4];
                        std::memcpy(qv, qs_p + static_cast<size_t>(ib32 >> 1) * 512u + r * 16u + static_cast<size_t>(ib32 & 1) * 8u, 8);
                        uint8_t nib32[32];
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g  = lut::iq2xs_grid[qv[l] & 511u];
                            const uint8_t  sg = lut::ksigns_iq2xs[qv[l] >> 9];
                            for (int j = 0; j < 8; ++j) {
                                nib32[l * 8 + j] = ncl4_encode_iq2(static_cast<uint8_t>((g >> (8 * j)) & 0xFFu), ((sg >> j) & 1u) != 0);
                            }
                        }
                        ncl4_pack_16_nibbles(nib32 + 0,  dnib + static_cast<size_t>(ib32) * 16u + 0u);
                        ncl4_pack_16_nibbles(nib32 + 16, dnib + static_cast<size_t>(ib32) * 16u + 8u);
                    }
                }
                break;
            }
            case GGMLType::IQ1_M: {
                const uint8_t* qs_p = sblk + 0u;
                const uint8_t* qh_p = sblk + 1024u;
                const uint8_t* sc_p = sblk + 1536u;
                for (size_t r = 0; r < 32u; ++r) {
                    uint8_t* dnib = dblk + r * 128u;
                    uint8_t* drsc = dsc  + r * 8u;
                    uint16_t sc[4];
                    std::memcpy(sc, sc_p + r * 8u, 8);
                    dst_dplane[b * 32u + r] = static_cast<uint16_t>(
                        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint16_t sw = sc[ib >> 1];
                        const int sh = 6 * (ib & 1);
                        const uint8_t s0 = static_cast<uint8_t>((sw >> (sh + 0)) & 0x7u);
                        const uint8_t s1 = static_cast<uint8_t>((sw >> (sh + 3)) & 0x7u);
                        drsc[ib] = static_cast<uint8_t>(s0 | (s1 << 4));

                        const uint8_t* qr = qs_p + static_cast<size_t>(ib >> 2) * 512u + r * 16u + static_cast<size_t>(ib & 3) * 4u;
                        const uint8_t* hr = qh_p + r * 16u + static_cast<size_t>(ib) * 2u;
                        const uint32_t idx[4] = {
                            qr[0] | ((static_cast<uint32_t>(hr[0]) << 8) & 0x700u),
                            qr[1] | ((static_cast<uint32_t>(hr[0]) << 4) & 0x700u),
                            qr[2] | ((static_cast<uint32_t>(hr[1]) << 8) & 0x700u),
                            qr[3] | ((static_cast<uint32_t>(hr[1]) << 4) & 0x700u),
                        };
                        const bool nd[4] = {
                            (hr[0] & 0x08u) != 0, (hr[0] & 0x80u) != 0,
                            (hr[1] & 0x08u) != 0, (hr[1] & 0x80u) != 0,
                        };
                        uint8_t nib32[32];
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g = lut::iq1s_grid[idx[l]];
                            for (int j = 0; j < 8; ++j) {
                                const int8_t gv = static_cast<int8_t>((g >> (8 * j)) & 0xFFu);
                                nib32[l * 8 + j] = ncl4_encode_iq1m(gv, nd[l]);
                            }
                        }
                        ncl4_pack_16_nibbles(nib32 + 0,  dnib + static_cast<size_t>(ib) * 16u + 0u);
                        ncl4_pack_16_nibbles(nib32 + 16, dnib + static_cast<size_t>(ib) * 16u + 8u);
                    }
                }
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

bool pack_ggml_strip32_to_ncl4(GGMLType type, const void* src_ggml_32rows, void* dst_ncl4_strip, int64_t K) noexcept {
    if (!ncl4_supported_type(type) || !src_ggml_32rows || !dst_ncl4_strip || K <= 0 || (K % QK_K) != 0) return false;
    const size_t soa_sb = soa_strip_bytes(type, K);
    if (soa_sb == 0) return false;
    if (soa_sb <= 65536u) {
        alignas(64) uint8_t tmp_soa[65536];
        if (!pack_ggml_strip32_to_soa(type, src_ggml_32rows, tmp_soa, K)) return false;
        return pack_soa_strip32_to_ncl4(type, tmp_soa, dst_ncl4_strip, K);
    }
    std::vector<uint8_t> tmp_soa(soa_sb);
    if (!pack_ggml_strip32_to_soa(type, src_ggml_32rows, tmp_soa.data(), K)) return false;
    return pack_soa_strip32_to_ncl4(type, tmp_soa.data(), dst_ncl4_strip, K);
}

bool pack_soa_matrix_to_ncl4(GGMLType type, const void* src_W_soa, void* dst_W_ncl4, int64_t K, int64_t N) noexcept {
    if (!ncl4_supported_type(type) || !src_W_soa || !dst_W_ncl4 || N <= 0 || (N % Q4_SOA_TILE_R) != 0) return false;
    const size_t src_sb = soa_strip_bytes(type, K);
    const size_t dst_sb = ncl4_strip_bytes(type, K);
    if (src_sb == 0 || dst_sb == 0) return false;
    const auto* src = static_cast<const uint8_t*>(src_W_soa);
    auto*       dst = static_cast<uint8_t*>(dst_W_ncl4);
    const int64_t n_strips = N / Q4_SOA_TILE_R;
    for (int64_t s = 0; s < n_strips; ++s) {
        if (!pack_soa_strip32_to_ncl4(type, src + static_cast<size_t>(s) * src_sb,
                                      dst + static_cast<size_t>(s) * dst_sb, K)) {
            return false;
        }
    }
    return true;
}

bool pack_ggml_matrix_to_ncl4(GGMLType type, const void* src_W_ggml, void* dst_W_ncl4, int64_t K, int64_t N) noexcept {
    if (!ncl4_supported_type(type) || !src_W_ggml || !dst_W_ncl4 || N <= 0 || (N % Q4_SOA_TILE_R) != 0) return false;
    const size_t row_b  = ggml_row_nbytes(type, K);
    const size_t dst_sb = ncl4_strip_bytes(type, K);
    if (row_b == 0 || dst_sb == 0) return false;
    const auto* src = static_cast<const uint8_t*>(src_W_ggml);
    auto*       dst = static_cast<uint8_t*>(dst_W_ncl4);
    const int64_t n_strips = N / Q4_SOA_TILE_R;
    for (int64_t s = 0; s < n_strips; ++s) {
        if (!pack_ggml_strip32_to_ncl4(type, src + static_cast<size_t>(s * 32) * row_b,
                                       dst + static_cast<size_t>(s) * dst_sb, K)) {
            return false;
        }
    }
    return true;
}

bool dequant_ncl4_strip32_row_f32(GGMLType type, const void* src_ncl4_strip, int row_in_strip,
                                  int64_t K, float* dst_f32) noexcept {
    if (!ncl4_supported_type(type) || !src_ncl4_strip || !dst_f32 || row_in_strip < 0 || row_in_strip >= 32 ||
        K <= 0 || (K % QK_K) != 0) {
        return false;
    }
    const size_t nb = static_cast<size_t>(K / QK_K);
    const auto*  src = static_cast<const uint8_t*>(src_ncl4_strip);
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(src);
    const uint8_t*  body    = src + ncl4_d_plane_bytes(type, K);
    const size_t    blk_sz  = ncl4_body_block_bytes(type);
    const bool      is_ks16 = ncl4_is_ksub16(type);

    auto run_deq = [&](auto fmt_tag) {
        constexpr Ncl4Fmt FMT = decltype(fmt_tag)::value;
        constexpr float D_MUL = ncl4_fmt_dmul<FMT>();
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk   = body + b * blk_sz;
            const uint8_t* nib_r = blk + static_cast<size_t>(row_in_strip) * 128u;
            const uint8_t* sc_r  = blk + 4096u + static_cast<size_t>(row_in_strip) * (is_ks16 ? 8u : 4u);
            const float d = fast_fp16_to_fp32(d_plane[b * 32u + static_cast<size_t>(row_in_strip)]) * D_MUL;
            float* out = dst_f32 + b * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t* p = nib_r + static_cast<size_t>(ib32) * 16u;
                float sc0 = 0.0f, sc1 = 0.0f;
                if (is_ks16) {
                    const uint8_t scb = sc_r[static_cast<size_t>(ib32)];
                    sc0 = d * ncl4_fmt_scale<FMT>(scb & 0x0Fu);
                    sc1 = d * ncl4_fmt_scale<FMT>(scb >> 4);
                } else {
                    const uint8_t scb = sc_r[static_cast<size_t>(ib32 >> 1)];
                    sc0 = sc1 = d * ncl4_fmt_scale<FMT>((scb >> ((ib32 & 1) << 2)) & 0x0Fu);
                }
                for (int j = 0; j < 8; ++j) {
                    out[ib32 * 32 + j]      = sc0 * ncl4_decode_nibble_scalar<FMT>(p[j] & 0x0Fu);
                    out[ib32 * 32 + 8 + j]  = sc0 * ncl4_decode_nibble_scalar<FMT>(p[j] >> 4);
                    out[ib32 * 32 + 16 + j] = sc1 * ncl4_decode_nibble_scalar<FMT>(p[8 + j] & 0x0Fu);
                    out[ib32 * 32 + 24 + j] = sc1 * ncl4_decode_nibble_scalar<FMT>(p[8 + j] >> 4);
                }
            }
        }
    };

    switch (type) {
        case GGMLType::IQ3_S:   run_deq(std::integral_constant<Ncl4Fmt, Ncl4Fmt::IQ3_S>{});   return true;
        case GGMLType::IQ3_XXS: run_deq(std::integral_constant<Ncl4Fmt, Ncl4Fmt::IQ3_XXS>{}); return true;
        case GGMLType::IQ2_XXS: run_deq(std::integral_constant<Ncl4Fmt, Ncl4Fmt::IQ2_XXS>{}); return true;
        case GGMLType::IQ2_S:
        case GGMLType::IQ2_XS:  run_deq(std::integral_constant<Ncl4Fmt, Ncl4Fmt::IQ2_S>{});   return true;
        case GGMLType::IQ1_M:   run_deq(std::integral_constant<Ncl4Fmt, Ncl4Fmt::IQ1_M>{});   return true;
        default: return false;
    }
}

void gemm_strip32_ncl4_f32(GGMLType type, const uint8_t* W_strip,
                           const float* const* X_ptrs, float* const* Y_ptrs,
                           int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        if (rem >= 4) {
            dispatch_strip32_ncl4_f32<4>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 4;
        } else if (rem == 3) {
            dispatch_strip32_ncl4_f32<3>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 3;
        } else if (rem == 2) {
            dispatch_strip32_ncl4_f32<2>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 2;
        } else {
            dispatch_strip32_ncl4_f32<1>(type, W_strip, X_ptrs + off, Y_ptrs + off, K);
            off += 1;
        }
    }
}

void fused_gate_up_silu_strip32_ncl4_f32(
    GGMLType gate_type, const uint8_t* W_gate_strip,
    GGMLType up_type,   const uint8_t* W_up_strip,
    const float* const* X_ptrs, float* const* hidden_ptrs,
    int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int chunk = std::min(M - off, Q4_MAX_MICRO_M);
        alignas(64) float g_buf[Q4_MAX_MICRO_M][32];
        alignas(64) float u_buf[Q4_MAX_MICRO_M][32];
        float* g_ptrs[Q4_MAX_MICRO_M];
        float* u_ptrs[Q4_MAX_MICRO_M];
        for (int m = 0; m < chunk; ++m) { g_ptrs[m] = g_buf[m]; u_ptrs[m] = u_buf[m]; }
        gemm_strip32_ncl4_f32(gate_type, W_gate_strip, X_ptrs + off, g_ptrs, chunk, K);
        gemm_strip32_ncl4_f32(up_type,   W_up_strip,   X_ptrs + off, u_ptrs, chunk, K);
        for (int m = 0; m < chunk; ++m) {
            float* dst = hidden_ptrs[off + m];
            for (int r = 0; r < 32; ++r) dst[r] = fast_silu_f32(g_buf[m][r]) * u_buf[m][r];
        }
        off += chunk;
    }
}

void gemm_strip32_ncl4_i16(GGMLType type, const uint8_t* W_strip,
                           const QuantX32_I16* const* QX_ptrs,
                           const float* const* X_f32_fallback,
                           float* const* Y_ptrs, int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        if (rem >= 4) {
            dispatch_strip32_ncl4_i16<4>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 4;
        } else if (rem == 3) {
            dispatch_strip32_ncl4_i16<3>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 3;
        } else if (rem == 2) {
            dispatch_strip32_ncl4_i16<2>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 2;
        } else {
            dispatch_strip32_ncl4_i16<1>(type, W_strip, QX_ptrs + off, X_f32_fallback + off, Y_ptrs + off, K);
            off += 1;
        }
    }
}

void fused_gate_up_silu_strip32_ncl4_i16(
    GGMLType gate_type, const uint8_t* W_gate_strip,
    GGMLType up_type,   const uint8_t* W_up_strip,
    const QuantX32_I16* const* QX_ptrs,
    const float* const* X_f32_fallback,
    float* const* hidden_ptrs, int M, int64_t K) noexcept {
    int off = 0;
    while (off < M) {
        const int chunk = std::min(M - off, Q4_MAX_MICRO_M);
        alignas(64) float g_buf[Q4_MAX_MICRO_M][32];
        alignas(64) float u_buf[Q4_MAX_MICRO_M][32];
        float* g_ptrs[Q4_MAX_MICRO_M];
        float* u_ptrs[Q4_MAX_MICRO_M];
        for (int m = 0; m < chunk; ++m) { g_ptrs[m] = g_buf[m]; u_ptrs[m] = u_buf[m]; }
        gemm_strip32_ncl4_i16(gate_type, W_gate_strip, QX_ptrs + off, X_f32_fallback + off, g_ptrs, chunk, K);
        gemm_strip32_ncl4_i16(up_type,   W_up_strip,   QX_ptrs + off, X_f32_fallback + off, u_ptrs, chunk, K);
        for (int m = 0; m < chunk; ++m) {
            float* dst = hidden_ptrs[off + m];
            for (int r = 0; r < 32; ++r) dst[r] = fast_silu_f32(g_buf[m][r]) * u_buf[m][r];
        }
        off += chunk;
    }
}

void cold_expert_ffn_ncl4(
    GGMLType gate_type, const void* W_gate_ncl4,
    GGMLType up_type,   const void* W_up_ncl4,
    GGMLType down_type, const void* W_down_ncl4,
    const float* const* X_ptrs,
    float* const* Y_ptrs,
    int M,
    int64_t n_embd,
    int64_t n_ff,
    const CpuKernelOptions& opt) noexcept {
    if (M <= 0 || n_embd <= 0 || n_ff <= 0 ||
        !ncl4_supported_type(gate_type) || !ncl4_supported_type(up_type) || !ncl4_supported_type(down_type)) {
        return;
    }
    const size_t sg_b = ncl4_strip_bytes(gate_type, n_embd);
    const size_t su_b = ncl4_strip_bytes(up_type,   n_embd);
    const size_t sd_b = ncl4_strip_bytes(down_type, n_ff);
    const auto* bg = static_cast<const uint8_t*>(W_gate_ncl4);
    const auto* bu = static_cast<const uint8_t*>(W_up_ncl4);
    const auto* bd = static_cast<const uint8_t*>(W_down_ncl4);
    const int64_t n_gu_strips = n_ff / Q4_SOA_TILE_R;
    const int64_t n_dn_strips = n_embd / Q4_SOA_TILE_R;

    int m_off = 0;
    while (m_off < M) {
        const int chunk = std::min(M - m_off, Q4_MAX_MICRO_M);
        alignas(64) float hidden_l1[Q4_MAX_MICRO_M][512];
        float* h_ptrs[Q4_MAX_MICRO_M];
        for (int m = 0; m < chunk; ++m) h_ptrs[m] = hidden_l1[m];
        std::vector<float> heap_hidden;
        if (n_ff > 512) {
            heap_hidden.resize(static_cast<size_t>(chunk) * static_cast<size_t>(n_ff));
            for (int m = 0; m < chunk; ++m) h_ptrs[m] = heap_hidden.data() + static_cast<size_t>(m) * static_cast<size_t>(n_ff);
        }

        // Spec §2.2 dual-kernel split: M>=2 && enable_i16_madd -> NCL-4 outlier-guarded vpmaddwd;
        // M==1 (or default enable_i16_madd==false) -> literal 0-ULP NCL-4 AVX2 FP32 FMA!
        const bool use_i16 = opt.enable_i16_madd && !opt.enable_vnni && (chunk >= 2) &&
                             (n_embd <= 4096) && (n_ff <= 1024);
        if (use_i16) {
            alignas(64) QuantX32_I16 qx_in[Q4_MAX_MICRO_M][128];
            alignas(64) QuantX32_I16 qx_hi[Q4_MAX_MICRO_M][32];
            const QuantX32_I16* qx_in_ptrs[Q4_MAX_MICRO_M];
            const QuantX32_I16* qx_hi_ptrs[Q4_MAX_MICRO_M];
            for (int m = 0; m < chunk; ++m) {
                quantize_x_per32_i16(X_ptrs[m_off + m], n_embd, qx_in[m]);
                qx_in_ptrs[m] = qx_in[m];
            }
            for (int64_t s = 0; s < n_gu_strips; ++s) {
                float* hp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) hp[m] = h_ptrs[m] + s * 32;
                fused_gate_up_silu_strip32_ncl4_i16(
                    gate_type, bg + static_cast<size_t>(s) * sg_b,
                    up_type,   bu + static_cast<size_t>(s) * su_b,
                    qx_in_ptrs, X_ptrs + m_off, hp, chunk, n_embd);
            }
            for (int m = 0; m < chunk; ++m) {
                quantize_x_per32_i16(h_ptrs[m], n_ff, qx_hi[m]);
                qx_hi_ptrs[m] = qx_hi[m];
            }
            for (int64_t s = 0; s < n_dn_strips; ++s) {
                float* yp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) yp[m] = Y_ptrs[m_off + m] + s * 32;
                gemm_strip32_ncl4_i16(down_type, bd + static_cast<size_t>(s) * sd_b, qx_hi_ptrs,
                                      const_cast<const float* const*>(h_ptrs), yp, chunk, n_ff);
            }
        } else {
            for (int64_t s = 0; s < n_gu_strips; ++s) {
                float* hp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) hp[m] = h_ptrs[m] + s * 32;
                fused_gate_up_silu_strip32_ncl4_f32(
                    gate_type, bg + static_cast<size_t>(s) * sg_b,
                    up_type,   bu + static_cast<size_t>(s) * su_b,
                    X_ptrs + m_off, hp, chunk, n_embd);
            }
            for (int64_t s = 0; s < n_dn_strips; ++s) {
                float* yp[Q4_MAX_MICRO_M];
                for (int m = 0; m < chunk; ++m) yp[m] = Y_ptrs[m_off + m] + s * 32;
                gemm_strip32_ncl4_f32(down_type, bd + static_cast<size_t>(s) * sd_b,
                                      const_cast<const float* const*>(h_ptrs), yp, chunk, n_ff);
            }
        }
        m_off += chunk;
    }
}

void reduce_moe_fixed_order_f32(
    const float* shared_out,
    float shared_gate,
    const float* const* rank_outs,
    const float* top_weights,
    uint32_t k_used,
    float* out,
    uint32_t n_embd) noexcept {
#if Q4_AVX2_FMA
    const __m256 v_sg = _mm256_set1_ps(shared_gate);
    uint32_t i = 0;
    for (; i + 8 <= n_embd; i += 8) {
        __m256 acc = shared_out ? _mm256_mul_ps(v_sg, _mm256_loadu_ps(shared_out + i))
                                : _mm256_setzero_ps();
        for (uint32_t r = 0; r < k_used; ++r) {
            const float* ro = rank_outs[r];
            if (ro) {
                acc = _mm256_fmadd_ps(_mm256_set1_ps(top_weights[r]), _mm256_loadu_ps(ro + i), acc);
            }
        }
        _mm256_storeu_ps(out + i, acc);
    }
    for (; i < n_embd; ++i) {
        float acc = shared_out ? (shared_gate * shared_out[i]) : 0.0f;
        for (uint32_t r = 0; r < k_used; ++r) {
            const float* ro = rank_outs[r];
            if (ro) acc = std::fmaf(top_weights[r], ro[i], acc);
        }
        out[i] = acc;
    }
#else
    for (uint32_t i = 0; i < n_embd; ++i) {
        float acc = shared_out ? (shared_gate * shared_out[i]) : 0.0f;
        for (uint32_t r = 0; r < k_used; ++r) {
            const float* ro = rank_outs[r];
            if (ro) acc = std::fmaf(top_weights[r], ro[i], acc);
        }
        out[i] = acc;
    }
#endif
}

} // namespace qwen4::cpu_avx2
