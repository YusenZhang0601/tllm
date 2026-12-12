#pragma once
// Bit-exact GGML dequantization & dot-product kernels for ALL 13 types in Qwen4-35B-A3B GSQ-RCO-IQ3_XXS
// (plus F16 for KV cache). Every block struct and dequantization formula matches
// ggml-org/llama.cpp@ad4b0a3092 ggml/src/ggml-common.h & ggml-quants.c bit-for-bit (0 ULP).

#include "types.h"

#include <cstddef>
#include <cstdint>

namespace qwen4 {

static constexpr int QK8_0       = 32;
static constexpr int QK_K        = 256;
static constexpr int K_SCALE_SZ  = 12;
static constexpr int IQ3S_N_SC   = QK_K / 64; // 4

#pragma pack(push, 1)

struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[QK8_0];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SZ];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SZ];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

struct BlockIQ1_M {
    uint8_t qs[QK_K / 8];
    uint8_t qh[QK_K / 16];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(BlockIQ1_M) == 56);

struct BlockIQ2_XXS {
    uint16_t d;
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(BlockIQ2_XXS) == 66);

struct BlockIQ2_XS {
    uint16_t d;
    uint16_t qs[QK_K / 8];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(BlockIQ2_XS) == 74);

struct BlockIQ2_S {
    uint16_t d;
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(BlockIQ2_S) == 82);

struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t  qs[3 * QK_K / 8];
};
static_assert(sizeof(BlockIQ3_XXS) == 98);

struct BlockIQ3_S {
    uint16_t d;
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  signs[QK_K / 8];
    uint8_t  scales[IQ3S_N_SC];
};
static_assert(sizeof(BlockIQ3_S) == 110);

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(BlockIQ4_XS) == 136);

#pragma pack(pop)

// Bit-exact row dequantization: dst[0..k-1] matches ggml dequantize_row_* to 0 ULP.
void dequantize_row(GGMLType type, const void* src, float* dst, int64_t k);

// Exact FP32-accumulated dot product: sum_{i=0..k-1} dequant(row)[i] * x[i].
// Uses AVX2+FMA when compiled with __AVX2__/__FMA__, preserving FP32 accumulation (Tier A Gate 4).
float vec_dot_row_f32(GGMLType type, const void* row_src, const float* x, int64_t k);

// Matrix-vector / matrix-matrix multiplication:
// W has shape [K, N] in GGML column-major (= N rows of length K, contiguous along K).
// X has shape [K, M] (M tokens, each length K).
// Y has shape [N, M] (M tokens, each length N).
void matmul_cpu(GGMLType w_type, const void* W, const float* X, float* Y,
                int64_t K, int64_t N, int64_t M, int n_threads);

// Lossless SoA repack header (Phase 2 hook: bit-exact 0 ULP layout transform for sm_89 coalescing).
struct RepackHeader {
    uint32_t magic   = 0x51345250u; // "Q4RP"
    uint32_t version = 1;
    GGMLType orig_type = GGMLType::F32;
    int64_t  ne0     = 0;
    int64_t  ne1     = 0;
    uint64_t orig_payload_bytes = 0;
};

} // namespace qwen4
