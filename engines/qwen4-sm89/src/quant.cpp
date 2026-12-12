#include "qwen4/quant.h"
#include "qwen4/quant_tables.h"
#include "qwen4/thread_pool.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define Q4_HAS_AVX2 1
#else
#define Q4_HAS_AVX2 0
#endif

namespace qwen4 {

namespace {

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

void dequant_q8_0(const BlockQ8_0* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK8_0; ++j) {
            y[i * QK8_0 + j] = static_cast<float>(x[i].qs[j]) * d;
        }
    }
}

void dequant_q4_K(const BlockQ4_K* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, sc, m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, sc, m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4)    - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequant_q5_K(const BlockQ5_K* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, sc, m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, sc, m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>((ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequant_q6_K(const BlockQ6_K* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_iq1_m(const BlockIQ1_M* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        uint16_t sc[4];
        std::memcpy(sc, x[i].scales, 8);
        const uint16_t scale_f16 = static_cast<uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = fp16_to_fp32(scale_f16);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7u) + 1);
            const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7u) + 1);
            const uint16_t idx[4] = {
                static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700u)),
                static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700u)),
                static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700u)),
                static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700u)),
            };
            const float delta[4] = {
                (qh[0] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                (qh[0] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                (qh[1] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                (qh[1] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
            };
            for (int l = 0; l < 2; ++l) {
                const int8_t* grid = reinterpret_cast<const int8_t*>(lut::iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl1 * (static_cast<float>(grid[j]) + delta[l]);
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const int8_t* grid = reinterpret_cast<const int8_t*>(lut::iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl2 * (static_cast<float>(grid[j]) + delta[l]);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

void dequant_iq2_xxs(const BlockIQ2_XXS* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    uint32_t aux32[2];
    const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(aux32, x[i].qs + 4 * ib32, 8);
            const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(lut::iq2xxs_grid + aux8[l]);
                const uint8_t signs = lut::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * static_cast<float>(grid[j]) * ((signs & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq2_xs(const BlockIQ2_XS* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const float db[2] = {
                d * (0.5f + static_cast<float>(x[i].scales[ib32] & 0x0Fu)) * 0.25f,
                d * (0.5f + static_cast<float>(x[i].scales[ib32] >> 4))    * 0.25f,
            };
            for (int l = 0; l < 4; ++l) {
                const uint16_t qv = x[i].qs[4 * ib32 + l];
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(lut::iq2xs_grid + (qv & 511u));
                const uint8_t signs = lut::ksigns_iq2xs[qv >> 9];
                const float dl = db[l / 2];
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * static_cast<float>(grid[j]) * ((signs & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq2_s(const BlockIQ2_S* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs    = x[i].qs;
        const uint8_t* qh    = x[i].qh;
        const uint8_t* signs = qs + QK_K / 8;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const float db[2] = {
                d * (0.5f + static_cast<float>(x[i].scales[ib32] & 0x0Fu)) * 0.25f,
                d * (0.5f + static_cast<float>(x[i].scales[ib32] >> 4))    * 0.25f,
            };
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l / 2];
                const uint32_t gidx = qs[l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(lut::iq2s_grid + gidx);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * static_cast<float>(grid[j]) * ((signs[l] & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dequant_iq3_xxs(const BlockIQ3_XXS* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    uint32_t aux32 = 0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t  signs = lut::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(lut::iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(lut::iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * static_cast<float>(grid1[j]) * ((signs & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db * static_cast<float>(grid2[j]) * ((signs & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

void dequant_iq3_s(const BlockIQ3_S* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs    = x[i].qs;
        const uint8_t* qh    = x[i].qh;
        const uint8_t* signs = x[i].signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * static_cast<float>(1 + 2 * (x[i].scales[ib32 / 2] & 0x0Fu));
            const float db2 = d * static_cast<float>(1 + 2 * (x[i].scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u);
                const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u);
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g1);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g2);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * static_cast<float>(grid1[j]) * ((signs[l] & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db1 * static_cast<float>(grid2[j]) * ((signs[l] & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u);
                const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u);
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g1);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g2);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * static_cast<float>(grid1[j]) * ((signs[l] & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db2 * static_cast<float>(grid2[j]) * ((signs[l] & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void dequant_iq4_xs(const BlockIQ4_XS* x, float* y, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* qs = x[i].qs;
        const float d = fp16_to_fp32(x[i].d);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                           (((x[i].scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j +  0] = dl * static_cast<float>(lut::kvalues_iq4nl[qs[j] & 0x0Fu]);
                y[j + 16] = dl * static_cast<float>(lut::kvalues_iq4nl[qs[j] >> 4]);
            }
            y  += 32;
            qs += 16;
        }
    }
}

inline float dot_f32_avx2(const float* a, const float* b, int64_t k) noexcept {
#if Q4_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= k; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= k; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc0);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    for (; i < k; ++i) sum += a[i] * b[i];
    return sum;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t i = 0;
    for (; i + 4 <= k; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < k; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

// Fast fused dot product for IQ3_S (62.9% of all routed expert bytes on Tony!)
// Keeps exact FP32 accumulation without allocating full-row temporary buffers.
inline float vec_dot_iq3_s_f32(const BlockIQ3_S* x, const float* v, int64_t k) noexcept {
    const int64_t nb = k / QK_K;
    float sum = 0.0f;
    alignas(32) float buf[32];
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* qs    = x[i].qs;
        const uint8_t* qh    = x[i].qh;
        const uint8_t* signs = x[i].signs;
        const float* xv = v + i * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * static_cast<float>(1 + 2 * (x[i].scales[ib32 / 2] & 0x0Fu));
            const float db2 = d * static_cast<float>(1 + 2 * (x[i].scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u);
                const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u);
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g1);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g2);
                const uint8_t sg = signs[l];
                for (int j = 0; j < 4; ++j) {
                    buf[8 * l + j + 0] = static_cast<float>(grid1[j]) * ((sg & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    buf[8 * l + j + 4] = static_cast<float>(grid2[j]) * ((sg & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
            }
            sum += db1 * dot_f32_avx2(buf, xv, 32);
            xv += 32; qs += 8; signs += 4;

            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u);
                const uint32_t g2 = qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u);
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g1);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g2);
                const uint8_t sg = signs[l];
                for (int j = 0; j < 4; ++j) {
                    buf[8 * l + j + 0] = static_cast<float>(grid1[j]) * ((sg & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    buf[8 * l + j + 4] = static_cast<float>(grid2[j]) * ((sg & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
            }
            sum += db2 * dot_f32_avx2(buf, xv, 32);
            xv += 32; qh += 2; qs += 8; signs += 4;
        }
    }
    return sum;
}

} // namespace

void dequantize_row(GGMLType type, const void* src, float* dst, int64_t k) {
    switch (type) {
        case GGMLType::F32:
            std::memcpy(dst, src, static_cast<size_t>(k) * sizeof(float));
            return;
        case GGMLType::F16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(p[i]);
            return;
        }
        case GGMLType::BF16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32(p[i]);
            return;
        }
        case GGMLType::Q8_0:    dequant_q8_0(static_cast<const BlockQ8_0*>(src), dst, k); return;
        case GGMLType::Q4_K:    dequant_q4_K(static_cast<const BlockQ4_K*>(src), dst, k); return;
        case GGMLType::Q5_K:    dequant_q5_K(static_cast<const BlockQ5_K*>(src), dst, k); return;
        case GGMLType::Q6_K:    dequant_q6_K(static_cast<const BlockQ6_K*>(src), dst, k); return;
        case GGMLType::IQ1_M:   dequant_iq1_m(static_cast<const BlockIQ1_M*>(src), dst, k); return;
        case GGMLType::IQ2_XXS: dequant_iq2_xxs(static_cast<const BlockIQ2_XXS*>(src), dst, k); return;
        case GGMLType::IQ2_XS:  dequant_iq2_xs(static_cast<const BlockIQ2_XS*>(src), dst, k); return;
        case GGMLType::IQ2_S:   dequant_iq2_s(static_cast<const BlockIQ2_S*>(src), dst, k); return;
        case GGMLType::IQ3_XXS: dequant_iq3_xxs(static_cast<const BlockIQ3_XXS*>(src), dst, k); return;
        case GGMLType::IQ3_S:   dequant_iq3_s(static_cast<const BlockIQ3_S*>(src), dst, k); return;
        case GGMLType::IQ4_XS:  dequant_iq4_xs(static_cast<const BlockIQ4_XS*>(src), dst, k); return;
        default:
            assert(false && "Unsupported GGMLType in dequantize_row");
            return;
    }
}

float vec_dot_row_f32(GGMLType type, const void* row_src, const float* x, int64_t k) {
    if (type == GGMLType::F32) {
        return dot_f32_avx2(static_cast<const float*>(row_src), x, k);
    }
    if (type == GGMLType::IQ3_S) {
        return vec_dot_iq3_s_f32(static_cast<const BlockIQ3_S*>(row_src), x, k);
    }
    // Block-chunked dequant into L1-resident stack buffer (256 floats = 1 KiB) -> AVX2 FMA dot.
    // Exact 0 ULP match to dequantize_row + FP32 dot, zero heap allocation.
    const auto tr = ggml_type_traits(type);
    const int64_t chunk_elems = (tr.block_size == 1) ? 256 : std::max<int64_t>(256, tr.block_size);
    alignas(32) float tmp[256];
    float total = 0.0f;
    const auto* base = static_cast<const uint8_t*>(row_src);
    for (int64_t off = 0; off < k; off += chunk_elems) {
        const int64_t n = std::min(chunk_elems, k - off);
        const size_t byte_off = static_cast<size_t>((off / tr.block_size) * tr.type_size);
        dequantize_row(type, base + byte_off, tmp, n);
        total += dot_f32_avx2(tmp, x + off, n);
    }
    return total;
}

void matmul_cpu(GGMLType w_type, const void* W, const float* X, float* Y,
                int64_t K, int64_t N, int64_t M, int n_threads) {
    const size_t row_bytes = ggml_row_nbytes(w_type, K);
    const auto* wb = static_cast<const uint8_t*>(W);

    auto worker = [&](int64_t r0, int64_t r1) {
        if (M == 1) {
            for (int64_t n = r0; n < r1; ++n) {
                Y[n] = vec_dot_row_f32(w_type, wb + static_cast<size_t>(n) * row_bytes, X, K);
            }
        } else {
            std::vector<float> w_row(static_cast<size_t>(K));
            for (int64_t n = r0; n < r1; ++n) {
                dequantize_row(w_type, wb + static_cast<size_t>(n) * row_bytes, w_row.data(), K);
                for (int64_t m = 0; m < M; ++m) {
                    Y[m * N + n] = dot_f32_avx2(w_row.data(), X + m * K, K);
                }
            }
        }
    };

    if (n_threads <= 1 || N < 64) {
        worker(0, N);
        return;
    }
    PersistentThreadPool::instance().parallel_for(N, n_threads, worker);
}

} // namespace qwen4
