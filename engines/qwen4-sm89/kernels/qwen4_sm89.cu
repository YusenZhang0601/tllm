// Standalone Ada sm_89 CUDA kernels for Qwen4-35B-A3B native inference engine.
// Compiled via WSL2: nvcc -arch=sm_89 -ptx -O3 -I../include qwen4_sm89.cu -o qwen4_sm89.ptx
// ZERO cudart/cublas/ggml runtime dependencies; loaded via dynamic nvcuda.dll Driver API.
// Every quantized GEMV uses bit-exact GGML dequant formulas + FP32 accumulation (Tier A Gate 4).

#include <cuda_fp16.h>
#include <stdint.h>

#include "qwen4/quant_tables.h"

namespace {

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint8_t d_ksigns_iq2xs(uint32_t i7) {
    // Bit-identical to ksigns_iq2xs[i7]: 7 bits + even parity at bit 7 (1 single instruction!)
    return static_cast<uint8_t>(i7 | ((__popc(i7) & 1u) << 7));
}

__device__ __forceinline__ void d_get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63u;
        m  = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

#pragma pack(push, 1)
struct DBlockQ8_0   { uint16_t d; int8_t qs[32]; };
struct DBlockQ4_K   { uint16_t d, dmin; uint8_t scales[12], qs[128]; };
struct DBlockQ5_K   { uint16_t d, dmin; uint8_t scales[12], qh[32], qs[128]; };
struct DBlockQ6_K   { uint8_t ql[128], qh[64]; int8_t scales[16]; uint16_t d; };
struct DBlockIQ1_M  { uint8_t qs[32], qh[16], scales[8]; };
struct DBlockIQ2_XXS{ uint16_t d, qs[32]; };
struct DBlockIQ2_XS { uint16_t d, qs[32]; uint8_t scales[8]; };
struct DBlockIQ2_S  { uint16_t d; uint8_t qs[64], qh[8], scales[8]; };
struct DBlockIQ3_XXS{ uint16_t d; uint8_t qs[96]; };
struct DBlockIQ3_S  { uint16_t d; uint8_t qs[64], qh[8], signs[32], scales[4]; };
struct DBlockIQ4_XS { uint16_t d, scales_h; uint8_t scales_l[4], qs[128]; };
#pragma pack(pop)

} // namespace

// ============================================================================
// 1. ALL 13 BIT-EXACT QUANTIZED GEMV / MATMUL KERNELS (1 warp/row, FP32 accum)
//    grid = (ceil(N/4), M, 1), block = (128, 1, 1)
// ============================================================================

extern "C" __global__ void q4_gemv_f32(
        const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const float* w_row = W + static_cast<size_t>(row) * K;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(w_row[i], x_row[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

// High-throughput exact FP32 tiled GEMM for batched prefill routers (e.g. ffn_gate_inp [2048,256] x B=2048/4096).
// Eliminates 131K un-tiled GEMV CTAs during Cold-32K..1M prefill while staying 100% FP32 exact (0 spills, 0 c[0x3]).
// grid = (ceil(N/64), ceil(M/64), 1), block = (16, 16, 1)
extern "C" __global__ void q4_gemm_f32_tiled(
        const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N, int M) {
    __shared__ float sX[64][17];
    __shared__ float sW[64][17];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int gk = k0 + tx;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i * 16 + ty;
            const int gm = m0 + r;
            const int gn = n0 + r;
            sX[r][tx] = (gm < M && gk < K) ? X[static_cast<size_t>(gm) * K + gk] : 0.0f;
            sW[r][tx] = (gn < N && gk < K) ? W[static_cast<size_t>(gn) * K + gk] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float xv[4];
            float wv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = sX[ty * 4 + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wv[j] = sW[tx * 4 + j][kk];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(wv[j], xv[i], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx * 4 + j;
            if (gn < N) Y[static_cast<size_t>(gm) * N + gn] = acc[i][j];
        }
    }
}

extern "C" __global__ void q4_gemv_bf16(
        const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const uint16_t* w_row = W + static_cast<size_t>(row) * K;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(d_bf16_to_f32(w_row[i]), x_row[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_q8_0(
        const DBlockQ8_0* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int nb = K >> 5;
    const DBlockQ8_0* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = d_fp16_to_f32(blk_row[b].d);
        acc = fmaf(d * static_cast<float>(blk_row[b].qs[lane]), x_row[b * 32 + lane], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_q4_k(
        const DBlockQ4_K* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int nb = K >> 8;
    const DBlockQ4_K* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const DBlockQ4_K& blk = blk_row[b];
        const float d   = d_fp16_to_f32(blk.d);
        const float min = d_fp16_to_f32(blk.dmin);
        const float* xb = x_row + b * 256;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            d_get_scale_min_k4(2 * g + 0, blk.scales, sc1, m1);
            d_get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
            const uint8_t qv = blk.qs[g * 32 + lane];
            const float w0 = (d * sc1) * static_cast<float>(qv & 0x0Fu) - (min * m1);
            const float w1 = (d * sc2) * static_cast<float>(qv >> 4)    - (min * m2);
            acc = fmaf(w0, xb[g * 64 + lane], acc);
            acc = fmaf(w1, xb[g * 64 + 32 + lane], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_q5_k(
        const DBlockQ5_K* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int nb = K >> 8;
    const DBlockQ5_K* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const DBlockQ5_K& blk = blk_row[b];
        const float d   = d_fp16_to_f32(blk.d);
        const float min = d_fp16_to_f32(blk.dmin);
        const float* xb = x_row + b * 256;
        const uint8_t qh_byte = blk.qh[lane];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            d_get_scale_min_k4(2 * g + 0, blk.scales, sc1, m1);
            d_get_scale_min_k4(2 * g + 1, blk.scales, sc2, m2);
            const uint8_t ql = blk.qs[g * 32 + lane];
            const int h0 = (qh_byte & (1u << (2 * g + 0))) ? 16 : 0;
            const int h1 = (qh_byte & (1u << (2 * g + 1))) ? 16 : 0;
            const float w0 = (d * sc1) * static_cast<float>((ql & 0x0Fu) + h0) - (min * m1);
            const float w1 = (d * sc2) * static_cast<float>((ql >> 4)    + h1) - (min * m2);
            acc = fmaf(w0, xb[g * 64 + lane], acc);
            acc = fmaf(w1, xb[g * 64 + 32 + lane], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_q6_k(
        const DBlockQ6_K* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int nb = K >> 8;
    const DBlockQ6_K* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    const int is = lane >> 4;
    for (int b = 0; b < nb; ++b) {
        const DBlockQ6_K& blk = blk_row[b];
        const float d = d_fp16_to_f32(blk.d);
        const float* xb = x_row + b * 256;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk.ql + half * 64;
            const uint8_t* qh = blk.qh + half * 32;
            const int8_t*  sc = blk.scales + half * 8;
            const float*   xh = xb + half * 128;
            const uint8_t  h  = qh[lane];
            const int8_t q1 = static_cast<int8_t>((ql[lane +  0] & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[lane + 32] & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[lane +  0] >> 4)    | (((h >> 4) & 3u) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[lane + 32] >> 4)    | (((h >> 6) & 3u) << 4)) - 32;
            acc = fmaf(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1), xh[lane +  0], acc);
            acc = fmaf(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2), xh[lane + 32], acc);
            acc = fmaf(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3), xh[lane + 64], acc);
            acc = fmaf(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4), xh[lane + 96], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_iq4_xs(
        const DBlockIQ4_XS* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int nb = K >> 8;
    const DBlockIQ4_XS* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    const int sub_ib = lane >> 4; // 0 or 1 -> each lane handles 1 of 16 byte pairs per 2 subblocks
    const int j      = lane & 15;
    for (int b = 0; b < nb; ++b) {
        const DBlockIQ4_XS& blk = blk_row[b];
        const float d = d_fp16_to_f32(blk.d);
        const float* xb = x_row + b * 256;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int ib = pair * 2 + sub_ib;
            const int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                           (((blk.scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t q = blk.qs[ib * 16 + j];
            acc = fmaf(dl * static_cast<float>(qwen4::lut::kvalues_iq4nl[q & 0x0Fu]), xb[ib * 32 + j],      acc);
            acc = fmaf(dl * static_cast<float>(qwen4::lut::kvalues_iq4nl[q >> 4]),    xb[ib * 32 + j + 16], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

// Helper macro pattern: for IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M,
// 1 super-block = 256 weights = 32 groups of 8 weights -> 1 warp lane handles 1 group of 8 weights!

extern "C" __global__ void q4_gemv_iq3_s(
        const DBlockIQ3_S* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31; // group 0..31 (each group = 8 weights = ib32*4 + l)
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int ib32 = lane >> 2; // 0..7
    const int l    = lane & 3;  // 0..3
    const int nb   = K >> 8;
    const DBlockIQ3_S* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const DBlockIQ3_S& blk = blk_row[b];
        const float d = d_fp16_to_f32(blk.d);
        const uint8_t sc_byte = blk.scales[ib32 >> 1];
        const int sc = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
        const float db = d * static_cast<float>(1 + 2 * sc);

        const uint8_t qh_b = blk.qh[ib32];
        const uint32_t g1 = blk.qs[ib32 * 8 + 2 * l + 0] | ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 256u);
        const uint32_t g2 = blk.qs[ib32 * 8 + 2 * l + 1] | ((static_cast<uint32_t>(qh_b) << (7 - 2 * l)) & 256u);
        const uint32_t w1 = qwen4::lut::iq3s_grid[g1];
        const uint32_t w2 = qwen4::lut::iq3s_grid[g2];
        const uint8_t  sg = blk.signs[lane];
        const float*   xl = x_row + b * 256 + lane * 8;

        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m1 = static_cast<float>((w1 >> (8 * j)) & 0xFFu);
            const float m2 = static_cast<float>((w2 >> (8 * j)) & 0xFFu);
            s = fmaf(((sg & (1u << (j + 0))) ? -m1 : m1), xl[j + 0], s);
            s = fmaf(((sg & (1u << (j + 4))) ? -m2 : m2), xl[j + 4], s);
        }
        acc = fmaf(db, s, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_iq3_xxs(
        const DBlockIQ3_XXS* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int nb   = K >> 8;
    const DBlockIQ3_XXS* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const DBlockIQ3_XXS& blk = blk_row[b];
        const float d = d_fp16_to_f32(blk.d);
        uint32_t aux32 = 0;
        memcpy(&aux32, blk.qs + 64 + 4 * ib32, 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint8_t sg = d_ksigns_iq2xs((aux32 >> (7 * l)) & 127u);
        const uint32_t w1 = qwen4::lut::iq3xxs_grid[blk.qs[ib32 * 8 + 2 * l + 0]];
        const uint32_t w2 = qwen4::lut::iq3xxs_grid[blk.qs[ib32 * 8 + 2 * l + 1]];
        const float* xl = x_row + b * 256 + lane * 8;

        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m1 = static_cast<float>((w1 >> (8 * j)) & 0xFFu);
            const float m2 = static_cast<float>((w2 >> (8 * j)) & 0xFFu);
            s = fmaf(((sg & (1u << (j + 0))) ? -m1 : m1), xl[j + 0], s);
            s = fmaf(((sg & (1u << (j + 4))) ? -m2 : m2), xl[j + 4], s);
        }
        acc = fmaf(db, s, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_iq2_s(
        const DBlockIQ2_S* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int nb   = K >> 8;
    const DBlockIQ2_S* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const DBlockIQ2_S& blk = blk_row[b];
        const float d = d_fp16_to_f32(blk.d);
        const uint8_t sc_b = blk.scales[ib32];
        const int sc = (l >= 2) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float dl = d * (0.5f + static_cast<float>(sc)) * 0.25f;
        const uint32_t gidx = blk.qs[lane] | ((static_cast<uint32_t>(blk.qh[ib32]) << (8 - 2 * l)) & 0x300u);
        const uint64_t gv = qwen4::lut::iq2s_grid[gidx];
        const uint8_t  sg = blk.qs[32 + lane];
        const float*   xl = x_row + b * 256 + lane * 8;

        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mv = static_cast<float>((gv >> (8 * j)) & 0xFFu);
            s = fmaf(((sg & (1u << j)) ? -mv : mv), xl[j], s);
        }
        acc = fmaf(dl, s, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_iq2_xs(
        const DBlockIQ2_XS* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int nb   = K >> 8;
    const DBlockIQ2_XS* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const DBlockIQ2_XS& blk = blk_row[b];
        const float d = d_fp16_to_f32(blk.d);
        const uint8_t sc_b = blk.scales[ib32];
        const int sc = (l >= 2) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float dl = d * (0.5f + static_cast<float>(sc)) * 0.25f;
        const uint16_t qv = blk.qs[lane];
        const uint64_t gv = qwen4::lut::iq2xs_grid[qv & 511u];
        const uint8_t  sg = d_ksigns_iq2xs(qv >> 9);
        const float*   xl = x_row + b * 256 + lane * 8;

        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mv = static_cast<float>((gv >> (8 * j)) & 0xFFu);
            s = fmaf(((sg & (1u << j)) ? -mv : mv), xl[j], s);
        }
        acc = fmaf(dl, s, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_iq2_xxs(
        const DBlockIQ2_XXS* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int nb   = K >> 8;
    const DBlockIQ2_XXS* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const DBlockIQ2_XXS& blk = blk_row[b];
        const float d = d_fp16_to_f32(blk.d);
        uint32_t aux32[2];
        memcpy(aux32, blk.qs + 4 * ib32, 8);
        const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
        const uint8_t gidx = static_cast<uint8_t>((aux32[0] >> (8 * l)) & 0xFFu);
        const uint64_t gv  = qwen4::lut::iq2xxs_grid[gidx];
        const uint8_t  sg  = d_ksigns_iq2xs((aux32[1] >> (7 * l)) & 127u);
        const float*   xl  = x_row + b * 256 + lane * 8;

        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mv = static_cast<float>((gv >> (8 * j)) & 0xFFu);
            s = fmaf(((sg & (1u << j)) ? -mv : mv), xl[j], s);
        }
        acc = fmaf(db, s, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

extern "C" __global__ void q4_gemv_iq1_m(
        const DBlockIQ1_M* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
        int K, int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int m    = blockIdx.y;
    if (row >= N) return;

    const int ib = lane >> 2; // 0..7
    const int l  = lane & 3;  // 0..3
    const int nb = K >> 8;
    const DBlockIQ1_M* blk_row = W + static_cast<size_t>(row) * nb;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const DBlockIQ1_M& blk = blk_row[b];
        uint16_t sc[4];
        memcpy(sc, blk.scales, 8);
        const uint16_t d16 = static_cast<uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = d_fp16_to_f32(d16);
        const int shift = 6 * (ib & 1) + ((l >= 2) ? 3 : 0);
        const float dl = d * static_cast<float>(2 * ((sc[ib >> 1] >> shift) & 7u) + 1);

        const uint8_t qh_b = blk.qh[ib * 2 + (l >> 1)];
        const uint16_t idx = static_cast<uint16_t>(
            blk.qs[lane] | (((l & 1) ? (qh_b << 4) : (qh_b << 8)) & 0x700u));
        const float delta = (qh_b & ((l & 1) ? 0x80u : 0x08u)) ? -qwen4::lut::IQ1S_DELTA : qwen4::lut::IQ1S_DELTA;
        const uint64_t gv = qwen4::lut::iq1s_grid[idx];
        const float* xl = x_row + b * 256 + lane * 8;

        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int8_t gval = static_cast<int8_t>((gv >> (8 * j)) & 0xFFu);
            s = fmaf(static_cast<float>(gval) + delta, xl[j], s);
        }
        acc = fmaf(dl, s, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = acc;
}

// ============================================================================
// 2. FUSED CORE TRANSFORMER / HC / ACTIVATION / QSA INDEXER KERNELS
// ============================================================================

extern "C" __global__ void q4_grouped_rms_norm_f32(
        const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
        int n_embd, int w_groups, float eps) {
    const int g = blockIdx.x;
    const float* xg = x + static_cast<size_t>(g) * n_embd;
    const float* wg = w + static_cast<size_t>(g % w_groups) * n_embd;
    float*       yg = y + static_cast<size_t>(g) * n_embd;

    __shared__ float smem[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xg[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w_i = 0; w_i < (blockDim.x >> 5); ++w_i) tot += smem[w_i];
        smem[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yg[i] = xg[i] * inv * wg[i];
    }
}

extern "C" __global__ void q4_hc_pre_gated_mean_f32(
        const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
        int n_embd, int hc, int n_tokens) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_embd * n_tokens;
    if (tid >= total) return;
    const int t = tid / n_embd;
    const int d = tid % n_embd;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(t) * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = base + static_cast<size_t>(c) * n_embd + d;
        const float g = 1.0f / (1.0f + expf(-gate[idx]));
        acc = fmaf(xn[idx], g, acc);
    }
    out[tid] = acc * inv_hc;
}

extern "C" __global__ void q4_hc_post_combine_f32(
        float* __restrict__ res, const float* __restrict__ block_out, const float* __restrict__ inject,
        int n_embd, int hc, int n_tokens) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_embd * hc * n_tokens;
    if (tid >= total) return;
    const int d = tid % n_embd;
    const int tmp = tid / n_embd;
    const int c = tmp % hc;
    const int t = tmp / hc;
    const float w = 2.0f / (1.0f + expf(-inject[t * hc + c]));
    res[tid] = fmaf(w, block_out[t * n_embd + d], res[tid]);
}

extern "C" __global__ void q4_broadcast_hc_f32(
        const float* __restrict__ emb, float* __restrict__ res_hc,
        int n_embd, int hc) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_embd * hc;
    if (tid >= total) return;
    res_hc[tid] = emb[tid % n_embd];
}

extern "C" __global__ void q4_hc_down_scale_silu_f32(
        const float* __restrict__ lo_inj, float* __restrict__ lo_out, float* __restrict__ inject_out,
        int n_lo, int hc, int has_inject) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int i = threadIdx.x; i < n_lo; i += blockDim.x) {
        const float v = lo_inj[i] * inv_hc;
        lo_out[i] = v / (1.0f + expf(-v));
    }
    if (has_inject && threadIdx.x < hc) {
        inject_out[threadIdx.x] = lo_inj[n_lo + threadIdx.x] * inv_hc;
    }
}

// Wave 0 GPU-resident GDN Conv1D (k=4) + conv_hist shift + SiLU + head-wise L2-norm for Q[16,128] & K[16,128].
// Launched with grid=(64, 1, 1), block=(128, 1, 1): 1 CTA per 128-dim head (0..15=Q, 16..31=K, 32..63=V).
extern "C" __global__ void q4_gdn_conv_silu_l2_f32(
        const float* __restrict__ qkv_8192,
        const float* __restrict__ w_conv_4x8192,
        float* __restrict__ conv_hist_3x8192,
        float* __restrict__ q_2048,
        float* __restrict__ k_2048,
        float* __restrict__ v_4096,
        float eps) {
    const int h   = blockIdx.x;   // 0..63
    const int tid = threadIdx.x;  // 0..127
    const int ch  = h * 128 + tid;

    const float h0 = conv_hist_3x8192[0 * 8192 + ch];
    const float h1 = conv_hist_3x8192[1 * 8192 + ch];
    const float h2 = conv_hist_3x8192[2 * 8192 + ch];
    const float x  = qkv_8192[ch];

    const float* wc = w_conv_4x8192 + static_cast<size_t>(ch) * 4;
    const float acc = fmaf(wc[3], x, fmaf(wc[2], h2, fmaf(wc[1], h1, wc[0] * h0)));

    // Shift 3-slot causal conv history in-place (channel-exclusive, race-free)
    conv_hist_3x8192[0 * 8192 + ch] = h1;
    conv_hist_3x8192[1 * 8192 + ch] = h2;
    conv_hist_3x8192[2 * 8192 + ch] = x;

    float val = acc / (1.0f + expf(-acc)); // SiLU

    if (h < 32) {
        // Exact GDN L2-norm: val / sqrt(sum(val^2) + eps) across 128 channels of this head
        __shared__ float smem[4];
        float sq = warp_reduce_sum(val * val);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            const float tot = smem[0] + smem[1] + smem[2] + smem[3];
            smem[0] = rsqrtf(tot + eps);
        }
        __syncthreads();
        val *= smem[0];
        if (h < 16) {
            q_2048[h * 128 + tid] = val;
        } else {
            k_2048[(h - 16) * 128 + tid] = val;
        }
    } else {
        v_4096[(h - 32) * 128 + tid] = val;
    }
}

// Wave 0 GPU-resident GDN DeltaNet Recurrence + Sigmoid-gated RMSNorm (1 CTA per V-head, coalesced column-major S).
// Launched with grid=(32, 1, 1), block=(128, 1, 1): thread j owns row j of S_h (stored column-major S_h[i*128 + j]).
// Exact match to ops_cpu.cpp::gdn_step (STRICTLY sigmoid(z), NEVER silu(z)!).
extern "C" __global__ void q4_gdn_recurrence_f32(
        const float* __restrict__ q_2048,
        const float* __restrict__ k_2048,
        const float* __restrict__ v_4096,
        const float* __restrict__ z_4096,
        const float* __restrict__ ba_64,
        const float* __restrict__ dt_bias_32,
        const float* __restrict__ ssm_a_32,
        const float* __restrict__ ssm_norm_128,
        float* __restrict__ S_32x128x128,
        float* __restrict__ out_4096,
        float eps) {
    const int hv = blockIdx.x;   // 0..31
    const int hk = hv & 15;      // hv % 16
    const int j  = threadIdx.x;  // 0..127 (output/state row)

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_meta[4];  // [0]=decay, [1]=beta, [2..3]=scratch
    __shared__ float s_rms[4];

    s_q[j] = q_2048[hk * 128 + j];
    s_k[j] = k_2048[hk * 128 + j];
    if (j == 0) {
        const float beta_raw  = ba_64[hv];
        const float alpha_raw = ba_64[32 + hv] + dt_bias_32[hv];
        const float sp        = (alpha_raw > 20.0f) ? alpha_raw : log1pf(expf(alpha_raw));
        const float gate      = sp * ssm_a_32[hv];
        s_meta[0] = expf(gate);
        s_meta[1] = 1.0f / (1.0f + expf(-beta_raw));
    }
    __syncthreads();

    const float decay = s_meta[0];
    const float beta  = s_meta[1];
    float* S_h = S_32x128x128 + static_cast<size_t>(hv) * 16384; // column-major [i*128 + j]

    // Pass 1 (coalesced read): dot_j = sum_i (S_h[i, j] * decay) * k[i]
    float dot = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        const float s_dec = S_h[i * 128 + j] * decay;
        dot = fmaf(s_dec, s_k[i], dot);
    }
    const float delta_j = (v_4096[hv * 128 + j] - dot) * beta;

    // Pass 2 (coalesced RMW, L2-hot 2 MiB state): S_new = S*decay + delta_j*k[i], raw_o = sum_i S_new * q[i]
    float raw_o = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        const float s_new = fmaf(delta_j, s_k[i], S_h[i * 128 + j] * decay);
        S_h[i * 128 + j] = s_new;
        raw_o = fmaf(s_new, s_q[i], raw_o);
    }
    raw_o *= 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

    // RMSNorm(raw_o, ssm_norm_128, eps) * sigmoid(z)
    float sq = warp_reduce_sum(raw_o * raw_o);
    if ((j & 31) == 0) s_rms[j >> 5] = sq;
    __syncthreads();
    if (j == 0) {
        const float tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    const float z_val = z_4096[hv * 128 + j];
    const float sig_z = 1.0f / (1.0f + expf(-z_val));
    out_4096[hv * 128 + j] = (raw_o * s_rms[0] * ssm_norm_128[j]) * sig_z;
}

extern "C" __global__ void q4_silu_mul_f32(
        const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

extern "C" __global__ void q4_silu_inplace_f32(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = v / (1.0f + expf(-v));
}

// QSA Lightning Indexer exact score over all n_pools FP16 pooled keys (1 warp per pool):
//   score[b] = (1/sqrt(head_dim)) * sum_{h=0..n_heads-1} relu(dot(q[h], k_pool[b]))
extern "C" __global__ void q4_qsa_indexer_score_f32(
        const float* __restrict__ q, const uint16_t* __restrict__ k_pool_f16, float* __restrict__ scores,
        int n_pools, int n_heads, int head_dim) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * 4 + warp;
    if (b >= n_pools) return;

    const uint16_t* kb = k_pool_f16 + static_cast<size_t>(b) * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q + static_cast<size_t>(h) * head_dim;
        float dot = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            dot = fmaf(qh[i], d_fp16_to_f32(kb[i]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * scale;
    }
    if (lane == 0) scores[b] = total;
}

// Batched broadcast [B, n_embd] -> [B, hc, n_embd] (Wave 2A prefill embedding init)
extern "C" __global__ void q4_broadcast_hc_batch_f32(
        const float* __restrict__ emb, float* __restrict__ res, int n_embd, int hc, int B) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * hc * n_embd;
    if (tid >= total) return;
    const int d   = tid % n_embd;
    const int tmp = tid / n_embd;
    const int b   = tmp / hc;
    res[tid] = emb[static_cast<size_t>(b) * n_embd + d];
}

// Batched shared-expert scalar gate: out[b] = sigmoid(dot(w_shexp, x[b]))
// grid = (B, 1, 1), block = (256, 1, 1)
extern "C" __global__ void q4_shared_gate_batch_f32(
        const float* __restrict__ x, const float* __restrict__ w_shexp, float* __restrict__ out,
        int n_embd, int B) {
    const int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float smem[32];
    const float* xb = x + static_cast<size_t>(b) * n_embd;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dot = fmaf(xb[i], w_shexp[i], dot);
    }
    const float wsum = warp_reduce_sum(dot);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = wsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tot += smem[w];
        out[b] = 1.0f / (1.0f + expf(-tot));
    }
}

// Batched MTP (blk.40) eh_proj input packer:
//   - rms_norm(emb[b], w_enorm, n_embd)
//   - rms_norm(h_prev[b], w_hnorm, hc*n_embd) (single norm across all 8192 elements!)
//   - packs [4*B, 2*n_embd]: row (b*hc + c) = [e_norm(2048) | h_norm_c(2048)]
// grid = (B, 1, 1), block = (256, 1, 1)
extern "C" __global__ void q4_mtp_eh_pack_batch_f32(
        const float* __restrict__ emb,    // [B, 2048]
        const float* __restrict__ h_prev, // [B, 8192]
        const float* __restrict__ w_enorm,// [2048]
        const float* __restrict__ w_hnorm,// [8192]
        float*       __restrict__ eh_out, // [B, 4, 4096]
        int n_embd, int hc, int B, float eps) {
    const int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float smem[32];
    __shared__ float s_inv_e;
    __shared__ float s_inv_h;

    const int hc_dim = hc * n_embd;
    const float* eb = emb    + static_cast<size_t>(b) * n_embd;
    const float* hb = h_prev + static_cast<size_t>(b) * hc_dim;

    float sse = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) sse = fmaf(eb[i], eb[i], sse);
    float we = warp_reduce_sum(sse);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = we;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) t += smem[w];
        s_inv_e = rsqrtf(t / static_cast<float>(n_embd) + eps);
    }

    float ssh = 0.0f;
    for (int i = threadIdx.x; i < hc_dim; i += blockDim.x) ssh = fmaf(hb[i], hb[i], ssh);
    float wh = warp_reduce_sum(ssh);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = wh;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) t += smem[w];
        s_inv_h = rsqrtf(t / static_cast<float>(hc_dim) + eps);
    }
    __syncthreads();

    const float inv_e = s_inv_e;
    const float inv_h = s_inv_h;
    float* ob = eh_out + static_cast<size_t>(b) * hc * (2u * n_embd);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float ev = eb[i] * inv_e * w_enorm[i];
        for (int c = 0; c < hc; ++c) {
            float* row = ob + static_cast<size_t>(c) * (2u * n_embd);
            row[i]          = ev;
            row[n_embd + i] = hb[static_cast<size_t>(c) * n_embd + i] * inv_h * w_hnorm[static_cast<size_t>(c) * n_embd + i];
        }
    }
}
