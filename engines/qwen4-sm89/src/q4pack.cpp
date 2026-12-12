#include "qwen4/q4pack.h"
#include "qwen4/gguf.h"
#include "qwen4/quant_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace qwen4 {

namespace {

inline constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

// ============================================================================
// Pure C++20 FIPS 180-4 Streaming SHA-256 (zero external dependencies)
// ============================================================================
struct Sha256Stream {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buflen = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void init() noexcept {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u; state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu; state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        buflen = 0;
    }

    void transform(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i + 0]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8)  |  uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        if (buflen > 0) {
            const size_t take = std::min(64u - buflen, len);
            std::memcpy(buf + buflen, p, take);
            buflen += take;
            p += take;
            len -= take;
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
        while (len >= 64) {
            transform(p);
            bitlen += 512;
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf, p, len);
            buflen = len;
        }
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += static_cast<uint64_t>(buflen) * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8)  & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>( state[i]        & 0xFFu);
        }
    }
};

// Compute header_sha256 covering header fields (excluding header_sha256 itself), TOC, and perm tables.
void compute_header_digest(const Q4PackFileHeader& hdr,
                           const std::vector<Q4PackTensorEntry>& entries,
                           const std::vector<uint32_t>& packed_to_orig,
                           const std::vector<uint32_t>& orig_to_packed,
                           uint8_t out[32]) noexcept {
    Sha256Stream sha;
    sha.init();
    // Hash all header bytes before header_sha256[32] (exact 96 bytes)
    sha.update(&hdr, offsetof(Q4PackFileHeader, header_sha256));
    if (!entries.empty()) {
        sha.update(entries.data(), entries.size() * sizeof(Q4PackTensorEntry));
    }
    if (!packed_to_orig.empty()) {
        sha.update(packed_to_orig.data(), packed_to_orig.size() * sizeof(uint32_t));
    }
    if (!orig_to_packed.empty()) {
        sha.update(orig_to_packed.data(), orig_to_packed.size() * sizeof(uint32_t));
    }
    sha.finish(out);
}

inline void get_scale_min_k4_local(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// ============================================================================
// Exact TILE_R=32 Pack & Unpack Per Format (matching PHASE2_KERNEL_AND_REPACK_SPEC.md §1.3)
// ============================================================================

inline const uint8_t* get_src_row(const uint8_t* exp_src, size_t row_bytes,
                                  int64_t packed_row, const uint32_t* perm) noexcept {
    const int64_t src_row = perm ? static_cast<int64_t>(perm[packed_row]) : packed_row;
    return exp_src + static_cast<size_t>(src_row) * row_bytes;
}

inline uint8_t* get_dst_row(uint8_t* exp_dst, size_t row_bytes,
                            int64_t packed_row, const uint32_t* perm) noexcept {
    const int64_t dst_row = perm ? static_cast<int64_t>(perm[packed_row]) : packed_row;
    return exp_dst + static_cast<size_t>(dst_row) * row_bytes;
}

void pack_strip_tile32(const Q4PackLayout& lay, const uint8_t* exp_src, size_t row_bytes,
                       uint8_t* strip_dst, int64_t row_start, uint32_t active_rows,
                       const uint32_t* perm) noexcept {
    // Zero-initialize entire strip (ensures deterministic 0 padding for any unused tail rows or odd-nb pad)
    std::memset(strip_dst, 0, static_cast<size_t>(lay.strip_bytes));

    uint16_t* d_plane  = lay.has_d_plane ? reinterpret_cast<uint16_t*>(strip_dst) : nullptr;
    uint8_t*  body_all = strip_dst + lay.d_plane_bytes;
    const uint32_t nb  = lay.nb;

    for (uint32_t r = 0; r < active_rows; ++r) {
        const uint8_t* src_row = get_src_row(exp_src, row_bytes, row_start + r, perm);

        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk_raw = src_row + static_cast<size_t>(b) * lay.orig_block_bytes;
            uint8_t* body = body_all + static_cast<size_t>(b) * lay.block_body_bytes;

            switch (lay.type) {
                case GGMLType::IQ3_S: {
                    const auto* blk = reinterpret_cast<const BlockIQ3_S*>(blk_raw);
                    d_plane[b * 32 + r] = blk->d;
                    // +0: qs[4][32] (uint4), +2048: signs[2][32] (uint4), +3072: qh[1][32] (uint2), +3328: scales[1][32] (u32)
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->qs + c * 16, 16);
                    }
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(body + 2048 + (c * 32 + r) * 16, blk->signs + c * 16, 16);
                    }
                    std::memcpy(body + 3072 + r * 8, blk->qh, 8);
                    std::memcpy(body + 3328 + r * 4, blk->scales, 4);
                    break;
                }
                case GGMLType::IQ2_S: {
                    const auto* blk = reinterpret_cast<const BlockIQ2_S*>(blk_raw);
                    d_plane[b * 32 + r] = blk->d;
                    // +0: qs_grid[2][32] (uint4), +1024: qs_sign[2][32] (uint4), +2048: qh[1][32] (uint2), +2304: scales[1][32] (uint2)
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->qs + c * 16, 16);
                        std::memcpy(body + 1024 + (c * 32 + r) * 16, blk->qs + 32 + c * 16, 16);
                    }
                    std::memcpy(body + 2048 + r * 8, blk->qh, 8);
                    std::memcpy(body + 2304 + r * 8, blk->scales, 8);
                    break;
                }
                case GGMLType::IQ3_XXS: {
                    const auto* blk = reinterpret_cast<const BlockIQ3_XXS*>(blk_raw);
                    d_plane[b * 32 + r] = blk->d;
                    // +0: qs_grid[4][32] (uint4, qs[0..63]), +2048: qs_ss[2][32] (uint4, qs[64..95])
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->qs + c * 16, 16);
                    }
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(body + 2048 + (c * 32 + r) * 16, blk->qs + 64 + c * 16, 16);
                    }
                    break;
                }
                case GGMLType::IQ2_XXS: {
                    const auto* blk = reinterpret_cast<const BlockIQ2_XXS*>(blk_raw);
                    d_plane[b * 32 + r] = blk->d;
                    // Deinterleave 8 x {aux32[0], aux32[1]} -> +0: qs_grid[2][32] (uint4), +1024: qs_ss[2][32] (uint4)
                    uint32_t words[16];
                    std::memcpy(words, blk->qs, 64);
                    uint32_t grid_w[8], ss_w[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        grid_w[ib] = words[2 * ib + 0];
                        ss_w[ib]   = words[2 * ib + 1];
                    }
                    std::memcpy(body + 0    + (0 * 32 + r) * 16, grid_w + 0, 16);
                    std::memcpy(body + 0    + (1 * 32 + r) * 16, grid_w + 4, 16);
                    std::memcpy(body + 1024 + (0 * 32 + r) * 16, ss_w + 0, 16);
                    std::memcpy(body + 1024 + (1 * 32 + r) * 16, ss_w + 4, 16);
                    break;
                }
                case GGMLType::IQ2_XS: {
                    const auto* blk = reinterpret_cast<const BlockIQ2_XS*>(blk_raw);
                    d_plane[b * 32 + r] = blk->d;
                    // +0: qs[4][32] (uint4, 64B = 32 x u16), +2048: scales[1][32] (uint2, 8B)
                    const auto* qs_bytes = reinterpret_cast<const uint8_t*>(blk->qs);
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, qs_bytes + c * 16, 16);
                    }
                    std::memcpy(body + 2048 + r * 8, blk->scales, 8);
                    break;
                }
                case GGMLType::IQ1_M: {
                    const auto* blk = reinterpret_cast<const BlockIQ1_M*>(blk_raw);
                    // +0: qs[2][32] (uint4), +1024: qh[1][32] (uint4), +1536: scales[1][32] (uint2)
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->qs + c * 16, 16);
                    }
                    std::memcpy(body + 1024 + r * 16, blk->qh, 16);
                    std::memcpy(body + 1536 + r * 8,  blk->scales, 8);
                    break;
                }
                case GGMLType::Q6_K: {
                    const auto* blk = reinterpret_cast<const BlockQ6_K*>(blk_raw);
                    d_plane[b * 32 + r] = blk->d;
                    // +0: ql[8][32] (uint4), +4096: qh[4][32] (uint4), +6144: scales[1][32] (uint4)
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->ql + c * 16, 16);
                    }
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(body + 4096 + (c * 32 + r) * 16, blk->qh + c * 16, 16);
                    }
                    std::memcpy(body + 6144 + r * 16, blk->scales, 16);
                    break;
                }
                case GGMLType::Q5_K: {
                    const auto* blk = reinterpret_cast<const BlockQ5_K*>(blk_raw);
                    // +0: qs[8][32] (uint4), +4096: qh[2][32] (uint4), +5120: scales[3][32] (u32), +5504: d_dmin[1][32] (u32)
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->qs + c * 16, 16);
                    }
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(body + 4096 + (c * 32 + r) * 16, blk->qh + c * 16, 16);
                    }
                    for (int c = 0; c < 3; ++c) {
                        std::memcpy(body + 5120 + (c * 32 + r) * 4, blk->scales + c * 4, 4);
                    }
                    uint32_t d_dmin = static_cast<uint32_t>(blk->d) | (static_cast<uint32_t>(blk->dmin) << 16);
                    std::memcpy(body + 5504 + r * 4, &d_dmin, 4);
                    break;
                }
                case GGMLType::Q4_K: {
                    const auto* blk = reinterpret_cast<const BlockQ4_K*>(blk_raw);
                    // +0: qs[8][32] (uint4), +4096: scales[3][32] (u32), +4480: d_dmin[1][32] (u32)
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->qs + c * 16, 16);
                    }
                    for (int c = 0; c < 3; ++c) {
                        std::memcpy(body + 4096 + (c * 32 + r) * 4, blk->scales + c * 4, 4);
                    }
                    uint32_t d_dmin = static_cast<uint32_t>(blk->d) | (static_cast<uint32_t>(blk->dmin) << 16);
                    std::memcpy(body + 4480 + r * 4, &d_dmin, 4);
                    break;
                }
                case GGMLType::IQ4_XS: {
                    const auto* blk = reinterpret_cast<const BlockIQ4_XS*>(blk_raw);
                    // +0: qs[8][32] (uint4), +4096: d_sc_h[1][32] (u32), +4224: scales_l[1][32] (u32)
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(body + 0 + (c * 32 + r) * 16, blk->qs + c * 16, 16);
                    }
                    uint32_t d_sch = static_cast<uint32_t>(blk->d) | (static_cast<uint32_t>(blk->scales_h) << 16);
                    std::memcpy(body + 4096 + r * 4, &d_sch, 4);
                    std::memcpy(body + 4224 + r * 4, blk->scales_l, 4);
                    break;
                }
                case GGMLType::Q8_0: {
                    const auto* blk = reinterpret_cast<const BlockQ8_0*>(blk_raw);
                    d_plane[b * 32 + r] = blk->d;
                    // +0: qs[2][32] (uint4, 32 x int8_t)
                    std::memcpy(body + 0 + (0 * 32 + r) * 16, blk->qs + 0, 16);
                    std::memcpy(body + 0 + (1 * 32 + r) * 16, blk->qs + 16, 16);
                    break;
                }
                default:
                    break;
            }
        }
    }
}

void unpack_strip_tile32(const Q4PackLayout& lay, const uint8_t* strip_src,
                         uint8_t* exp_dst, size_t row_bytes, int64_t row_start,
                         uint32_t active_rows, const uint32_t* perm) noexcept {
    const uint16_t* d_plane  = lay.has_d_plane ? reinterpret_cast<const uint16_t*>(strip_src) : nullptr;
    const uint8_t*  body_all = strip_src + lay.d_plane_bytes;
    const uint32_t  nb       = lay.nb;

    for (uint32_t r = 0; r < active_rows; ++r) {
        uint8_t* dst_row = get_dst_row(exp_dst, row_bytes, row_start + r, perm);

        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk_raw = dst_row + static_cast<size_t>(b) * lay.orig_block_bytes;
            const uint8_t* body = body_all + static_cast<size_t>(b) * lay.block_body_bytes;

            switch (lay.type) {
                case GGMLType::IQ3_S: {
                    auto* blk = reinterpret_cast<BlockIQ3_S*>(blk_raw);
                    blk->d = d_plane[b * 32 + r];
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(blk->qs + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(blk->signs + c * 16, body + 2048 + (c * 32 + r) * 16, 16);
                    }
                    std::memcpy(blk->qh,     body + 3072 + r * 8, 8);
                    std::memcpy(blk->scales, body + 3328 + r * 4, 4);
                    break;
                }
                case GGMLType::IQ2_S: {
                    auto* blk = reinterpret_cast<BlockIQ2_S*>(blk_raw);
                    blk->d = d_plane[b * 32 + r];
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(blk->qs + c * 16,      body + 0    + (c * 32 + r) * 16, 16);
                        std::memcpy(blk->qs + 32 + c * 16, body + 1024 + (c * 32 + r) * 16, 16);
                    }
                    std::memcpy(blk->qh,     body + 2048 + r * 8, 8);
                    std::memcpy(blk->scales, body + 2304 + r * 8, 8);
                    break;
                }
                case GGMLType::IQ3_XXS: {
                    auto* blk = reinterpret_cast<BlockIQ3_XXS*>(blk_raw);
                    blk->d = d_plane[b * 32 + r];
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(blk->qs + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(blk->qs + 64 + c * 16, body + 2048 + (c * 32 + r) * 16, 16);
                    }
                    break;
                }
                case GGMLType::IQ2_XXS: {
                    auto* blk = reinterpret_cast<BlockIQ2_XXS*>(blk_raw);
                    blk->d = d_plane[b * 32 + r];
                    uint32_t grid_w[8], ss_w[8], words[16];
                    std::memcpy(grid_w + 0, body + 0    + (0 * 32 + r) * 16, 16);
                    std::memcpy(grid_w + 4, body + 0    + (1 * 32 + r) * 16, 16);
                    std::memcpy(ss_w + 0,   body + 1024 + (0 * 32 + r) * 16, 16);
                    std::memcpy(ss_w + 4,   body + 1024 + (1 * 32 + r) * 16, 16);
                    for (int ib = 0; ib < 8; ++ib) {
                        words[2 * ib + 0] = grid_w[ib];
                        words[2 * ib + 1] = ss_w[ib];
                    }
                    std::memcpy(blk->qs, words, 64);
                    break;
                }
                case GGMLType::IQ2_XS: {
                    auto* blk = reinterpret_cast<BlockIQ2_XS*>(blk_raw);
                    blk->d = d_plane[b * 32 + r];
                    auto* qs_bytes = reinterpret_cast<uint8_t*>(blk->qs);
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(qs_bytes + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    std::memcpy(blk->scales, body + 2048 + r * 8, 8);
                    break;
                }
                case GGMLType::IQ1_M: {
                    auto* blk = reinterpret_cast<BlockIQ1_M*>(blk_raw);
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(blk->qs + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    std::memcpy(blk->qh,     body + 1024 + r * 16, 16);
                    std::memcpy(blk->scales, body + 1536 + r * 8,  8);
                    break;
                }
                case GGMLType::Q6_K: {
                    auto* blk = reinterpret_cast<BlockQ6_K*>(blk_raw);
                    blk->d = d_plane[b * 32 + r];
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(blk->ql + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    for (int c = 0; c < 4; ++c) {
                        std::memcpy(blk->qh + c * 16, body + 4096 + (c * 32 + r) * 16, 16);
                    }
                    std::memcpy(blk->scales, body + 6144 + r * 16, 16);
                    break;
                }
                case GGMLType::Q5_K: {
                    auto* blk = reinterpret_cast<BlockQ5_K*>(blk_raw);
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(blk->qs + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    for (int c = 0; c < 2; ++c) {
                        std::memcpy(blk->qh + c * 16, body + 4096 + (c * 32 + r) * 16, 16);
                    }
                    for (int c = 0; c < 3; ++c) {
                        std::memcpy(blk->scales + c * 4, body + 5120 + (c * 32 + r) * 4, 4);
                    }
                    uint32_t d_dmin = 0;
                    std::memcpy(&d_dmin, body + 5504 + r * 4, 4);
                    blk->d    = static_cast<uint16_t>(d_dmin & 0xFFFFu);
                    blk->dmin = static_cast<uint16_t>(d_dmin >> 16);
                    break;
                }
                case GGMLType::Q4_K: {
                    auto* blk = reinterpret_cast<BlockQ4_K*>(blk_raw);
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(blk->qs + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    for (int c = 0; c < 3; ++c) {
                        std::memcpy(blk->scales + c * 4, body + 4096 + (c * 32 + r) * 4, 4);
                    }
                    uint32_t d_dmin = 0;
                    std::memcpy(&d_dmin, body + 4480 + r * 4, 4);
                    blk->d    = static_cast<uint16_t>(d_dmin & 0xFFFFu);
                    blk->dmin = static_cast<uint16_t>(d_dmin >> 16);
                    break;
                }
                case GGMLType::IQ4_XS: {
                    auto* blk = reinterpret_cast<BlockIQ4_XS*>(blk_raw);
                    for (int c = 0; c < 8; ++c) {
                        std::memcpy(blk->qs + c * 16, body + 0 + (c * 32 + r) * 16, 16);
                    }
                    uint32_t d_sch = 0;
                    std::memcpy(&d_sch, body + 4096 + r * 4, 4);
                    blk->d        = static_cast<uint16_t>(d_sch & 0xFFFFu);
                    blk->scales_h = static_cast<uint16_t>(d_sch >> 16);
                    std::memcpy(blk->scales_l, body + 4224 + r * 4, 4);
                    break;
                }
                case GGMLType::Q8_0: {
                    auto* blk = reinterpret_cast<BlockQ8_0*>(blk_raw);
                    blk->d = d_plane[b * 32 + r];
                    std::memcpy(blk->qs + 0,  body + 0 + (0 * 32 + r) * 16, 16);
                    std::memcpy(blk->qs + 16, body + 0 + (1 * 32 + r) * 16, 16);
                    break;
                }
                default:
                    break;
            }
        }
    }
}

// ============================================================================
// Zero-Bloat TILE_R=4 Tail Strip Pack & Unpack for N=260 hc_*_down_inject (Q8_0 & Q4_K)
// ============================================================================

void pack_tail_tile4_q8_0(const Q4PackLayout& lay, const uint8_t* exp_src, size_t row_bytes,
                          uint8_t* tail_dst, int64_t row_start, const uint32_t* perm) noexcept {
    std::memset(tail_dst, 0, static_cast<size_t>(lay.tail_bytes));
    const uint32_t nb = lay.nb;
    const uint64_t d_bytes = align_up(static_cast<uint64_t>(nb) * 8ULL, Q4PACK_ALIGN_STRIP);
    uint16_t* d_plane = reinterpret_cast<uint16_t*>(tail_dst);
    uint8_t*  body_all = tail_dst + d_bytes;

    for (uint32_t r = 0; r < 4; ++r) {
        const uint8_t* src_row = get_src_row(exp_src, row_bytes, row_start + r, perm);
        for (uint32_t b = 0; b < nb; ++b) {
            const auto* blk = reinterpret_cast<const BlockQ8_0*>(src_row + static_cast<size_t>(b) * sizeof(BlockQ8_0));
            d_plane[b * 4 + r] = blk->d;
            uint8_t* body = body_all + static_cast<size_t>(b) * 128u;
            std::memcpy(body + (0 * 4 + r) * 16, blk->qs + 0,  16);
            std::memcpy(body + (1 * 4 + r) * 16, blk->qs + 16, 16);
        }
    }
}

void unpack_tail_tile4_q8_0(const Q4PackLayout& lay, const uint8_t* tail_src,
                            uint8_t* exp_dst, size_t row_bytes, int64_t row_start,
                            const uint32_t* perm) noexcept {
    const uint32_t nb = lay.nb;
    const uint64_t d_bytes = align_up(static_cast<uint64_t>(nb) * 8ULL, Q4PACK_ALIGN_STRIP);
    const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(tail_src);
    const uint8_t*  body_all = tail_src + d_bytes;

    for (uint32_t r = 0; r < 4; ++r) {
        uint8_t* dst_row = get_dst_row(exp_dst, row_bytes, row_start + r, perm);
        for (uint32_t b = 0; b < nb; ++b) {
            auto* blk = reinterpret_cast<BlockQ8_0*>(dst_row + static_cast<size_t>(b) * sizeof(BlockQ8_0));
            blk->d = d_plane[b * 4 + r];
            const uint8_t* body = body_all + static_cast<size_t>(b) * 128u;
            std::memcpy(blk->qs + 0,  body + (0 * 4 + r) * 16, 16);
            std::memcpy(blk->qs + 16, body + (1 * 4 + r) * 16, 16);
        }
    }
}

// Q4_K TILE_R=4 pair-packed layout (0B bloat for even nb, e.g. nb=32 for K=8192!):
//   For pair p = 0 .. (nb/2)-1 (1,152 B = 9 * 128 B):
//     +0:    qs_even[8][4] (uint4, 512 B, block 2p)
//     +512:  qs_odd[8][4]  (uint4, 512 B, block 2p+1)
//     +1024: meta_even[4]  (16 B/row: scales[12] + d(u16) + dmin(u16) = 64 B, block 2p)
//     +1088: meta_odd[4]   (16 B/row: scales[12] + d(u16) + dmin(u16) = 64 B, block 2p+1)
//   If nb is odd, trailing single block (640 B = 5 * 128 B):
//     +0:    qs[8][4] (512 B), +512: meta[4] (64 B), +576: 64 B zero pad.
void pack_tail_tile4_q4_k(const Q4PackLayout& lay, const uint8_t* exp_src, size_t row_bytes,
                          uint8_t* tail_dst, int64_t row_start, const uint32_t* perm) noexcept {
    std::memset(tail_dst, 0, static_cast<size_t>(lay.tail_bytes));
    const uint32_t nb = lay.nb;
    const uint32_t n_pairs = nb / 2;

    for (uint32_t r = 0; r < 4; ++r) {
        const uint8_t* src_row = get_src_row(exp_src, row_bytes, row_start + r, perm);
        for (uint32_t p = 0; p < n_pairs; ++p) {
            const auto* b0 = reinterpret_cast<const BlockQ4_K*>(src_row + static_cast<size_t>(2 * p + 0) * sizeof(BlockQ4_K));
            const auto* b1 = reinterpret_cast<const BlockQ4_K*>(src_row + static_cast<size_t>(2 * p + 1) * sizeof(BlockQ4_K));
            uint8_t* pair_dst = tail_dst + static_cast<size_t>(p) * 1152u;
            for (int c = 0; c < 8; ++c) {
                std::memcpy(pair_dst + 0   + (c * 4 + r) * 16, b0->qs + c * 16, 16);
                std::memcpy(pair_dst + 512 + (c * 4 + r) * 16, b1->qs + c * 16, 16);
            }
            uint8_t* m0 = pair_dst + 1024 + r * 16;
            std::memcpy(m0, b0->scales, 12);
            uint32_t dd0 = static_cast<uint32_t>(b0->d) | (static_cast<uint32_t>(b0->dmin) << 16);
            std::memcpy(m0 + 12, &dd0, 4);

            uint8_t* m1 = pair_dst + 1088 + r * 16;
            std::memcpy(m1, b1->scales, 12);
            uint32_t dd1 = static_cast<uint32_t>(b1->d) | (static_cast<uint32_t>(b1->dmin) << 16);
            std::memcpy(m1 + 12, &dd1, 4);
        }
        if (nb & 1u) {
            const uint32_t b = nb - 1;
            const auto* bk = reinterpret_cast<const BlockQ4_K*>(src_row + static_cast<size_t>(b) * sizeof(BlockQ4_K));
            uint8_t* s_dst = tail_dst + static_cast<size_t>(n_pairs) * 1152u;
            for (int c = 0; c < 8; ++c) {
                std::memcpy(s_dst + (c * 4 + r) * 16, bk->qs + c * 16, 16);
            }
            uint8_t* m = s_dst + 512 + r * 16;
            std::memcpy(m, bk->scales, 12);
            uint32_t dd = static_cast<uint32_t>(bk->d) | (static_cast<uint32_t>(bk->dmin) << 16);
            std::memcpy(m + 12, &dd, 4);
        }
    }
}

void unpack_tail_tile4_q4_k(const Q4PackLayout& lay, const uint8_t* tail_src,
                            uint8_t* exp_dst, size_t row_bytes, int64_t row_start,
                            const uint32_t* perm) noexcept {
    const uint32_t nb = lay.nb;
    const uint32_t n_pairs = nb / 2;

    for (uint32_t r = 0; r < 4; ++r) {
        uint8_t* dst_row = get_dst_row(exp_dst, row_bytes, row_start + r, perm);
        for (uint32_t p = 0; p < n_pairs; ++p) {
            auto* b0 = reinterpret_cast<BlockQ4_K*>(dst_row + static_cast<size_t>(2 * p + 0) * sizeof(BlockQ4_K));
            auto* b1 = reinterpret_cast<BlockQ4_K*>(dst_row + static_cast<size_t>(2 * p + 1) * sizeof(BlockQ4_K));
            const uint8_t* pair_src = tail_src + static_cast<size_t>(p) * 1152u;
            for (int c = 0; c < 8; ++c) {
                std::memcpy(b0->qs + c * 16, pair_src + 0   + (c * 4 + r) * 16, 16);
                std::memcpy(b1->qs + c * 16, pair_src + 512 + (c * 4 + r) * 16, 16);
            }
            const uint8_t* m0 = pair_src + 1024 + r * 16;
            std::memcpy(b0->scales, m0, 12);
            uint32_t dd0 = 0;
            std::memcpy(&dd0, m0 + 12, 4);
            b0->d    = static_cast<uint16_t>(dd0 & 0xFFFFu);
            b0->dmin = static_cast<uint16_t>(dd0 >> 16);

            const uint8_t* m1 = pair_src + 1088 + r * 16;
            std::memcpy(b1->scales, m1, 12);
            uint32_t dd1 = 0;
            std::memcpy(&dd1, m1 + 12, 4);
            b1->d    = static_cast<uint16_t>(dd1 & 0xFFFFu);
            b1->dmin = static_cast<uint16_t>(dd1 >> 16);
        }
        if (nb & 1u) {
            const uint32_t b = nb - 1;
            auto* bk = reinterpret_cast<BlockQ4_K*>(dst_row + static_cast<size_t>(b) * sizeof(BlockQ4_K));
            const uint8_t* s_src = tail_src + static_cast<size_t>(n_pairs) * 1152u;
            for (int c = 0; c < 8; ++c) {
                std::memcpy(bk->qs + c * 16, s_src + (c * 4 + r) * 16, 16);
            }
            const uint8_t* m = s_src + 512 + r * 16;
            std::memcpy(bk->scales, m, 12);
            uint32_t dd = 0;
            std::memcpy(&dd, m + 12, 4);
            bk->d    = static_cast<uint16_t>(dd & 0xFFFFu);
            bk->dmin = static_cast<uint16_t>(dd >> 16);
        }
    }
}

// ============================================================================
// Direct SoA Dequantization (reads SoA planes directly, proving 0-ULP vs GGML)
// ============================================================================
bool dequant_soa_row_tile32(const Q4PackLayout& lay, const uint8_t* strip_src,
                            uint32_t r, float* y) noexcept {
    const uint16_t* d_plane  = lay.has_d_plane ? reinterpret_cast<const uint16_t*>(strip_src) : nullptr;
    const uint8_t*  body_all = strip_src + lay.d_plane_bytes;
    const uint32_t  nb       = lay.nb;

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* body = body_all + static_cast<size_t>(b) * lay.block_body_bytes;
        float* yb = y + static_cast<size_t>(b) * lay.qk;

        switch (lay.type) {
            case GGMLType::Q8_0: {
                const float d = fp16_to_fp32(d_plane[b * 32 + r]);
                const auto* q0 = reinterpret_cast<const int8_t*>(body + (0 * 32 + r) * 16);
                const auto* q1 = reinterpret_cast<const int8_t*>(body + (1 * 32 + r) * 16);
                for (int j = 0; j < 16; ++j) yb[j]      = static_cast<float>(q0[j]) * d;
                for (int j = 0; j < 16; ++j) yb[j + 16] = static_cast<float>(q1[j]) * d;
                break;
            }
            case GGMLType::Q4_K: {
                uint32_t d_dmin = 0;
                std::memcpy(&d_dmin, body + 4480 + r * 4, 4);
                const float d   = fp16_to_fp32(static_cast<uint16_t>(d_dmin & 0xFFFFu));
                const float min = fp16_to_fp32(static_cast<uint16_t>(d_dmin >> 16));
                uint8_t scales[12];
                for (int c = 0; c < 3; ++c) std::memcpy(scales + c * 4, body + 4096 + (c * 32 + r) * 4, 4);
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_local(2 * g + 0, scales, sc1, m1);
                    get_scale_min_k4_local(2 * g + 1, scales, sc2, m2);
                    const float d1 = d * sc1, dm1 = min * m1;
                    const float d2 = d * sc2, dm2 = min * m2;
                    const uint8_t* ql0 = body + ((2 * g + 0) * 32 + r) * 16;
                    const uint8_t* ql1 = body + ((2 * g + 1) * 32 + r) * 16;
                    for (int l = 0; l < 16; ++l) {
                        yb[g * 64 + l]      = d1 * static_cast<float>(ql0[l] & 0x0Fu) - dm1;
                        yb[g * 64 + 16 + l] = d1 * static_cast<float>(ql1[l] & 0x0Fu) - dm1;
                        yb[g * 64 + 32 + l] = d2 * static_cast<float>(ql0[l] >> 4)    - dm2;
                        yb[g * 64 + 48 + l] = d2 * static_cast<float>(ql1[l] >> 4)    - dm2;
                    }
                }
                break;
            }
            case GGMLType::Q5_K: {
                uint32_t d_dmin = 0;
                std::memcpy(&d_dmin, body + 5504 + r * 4, 4);
                const float d   = fp16_to_fp32(static_cast<uint16_t>(d_dmin & 0xFFFFu));
                const float min = fp16_to_fp32(static_cast<uint16_t>(d_dmin >> 16));
                uint8_t scales[12];
                for (int c = 0; c < 3; ++c) std::memcpy(scales + c * 4, body + 5120 + (c * 32 + r) * 4, 4);
                const uint8_t* qh0 = body + 4096 + (0 * 32 + r) * 16;
                const uint8_t* qh1 = body + 4096 + (1 * 32 + r) * 16;
                uint8_t u1 = 1, u2 = 2;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_local(2 * g + 0, scales, sc1, m1);
                    get_scale_min_k4_local(2 * g + 1, scales, sc2, m2);
                    const float d1 = d * sc1, dm1 = min * m1;
                    const float d2 = d * sc2, dm2 = min * m2;
                    const uint8_t* ql0 = body + ((2 * g + 0) * 32 + r) * 16;
                    const uint8_t* ql1 = body + ((2 * g + 1) * 32 + r) * 16;
                    for (int l = 0; l < 16; ++l) {
                        yb[g * 64 + l]      = d1 * static_cast<float>((ql0[l] & 0x0Fu) + ((qh0[l] & u1) ? 16 : 0)) - dm1;
                        yb[g * 64 + 16 + l] = d1 * static_cast<float>((ql1[l] & 0x0Fu) + ((qh1[l] & u1) ? 16 : 0)) - dm1;
                        yb[g * 64 + 32 + l] = d2 * static_cast<float>((ql0[l] >> 4)    + ((qh0[l] & u2) ? 16 : 0)) - dm2;
                        yb[g * 64 + 48 + l] = d2 * static_cast<float>((ql1[l] >> 4)    + ((qh1[l] & u2) ? 16 : 0)) - dm2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
                break;
            }
            case GGMLType::Q6_K: {
                const float d = fp16_to_fp32(d_plane[b * 32 + r]);
                const auto* sc = reinterpret_cast<const int8_t*>(body + 6144 + r * 16);
                for (int half = 0; half < 2; ++half) {
                    for (int is = 0; is < 2; ++is) {
                        const uint8_t* ql_lo = body + 0    + ((4 * half + is)     * 32 + r) * 16;
                        const uint8_t* ql_hi = body + 0    + ((4 * half + 2 + is) * 32 + r) * 16;
                        const uint8_t* qh_v  = body + 4096 + ((2 * half + is)     * 32 + r) * 16;
                        const int8_t*  sh    = sc + half * 8;
                        float* yh = yb + half * 128 + is * 16;
                        for (int l = 0; l < 16; ++l) {
                            const uint8_t h = qh_v[l];
                            const int8_t q1 = static_cast<int8_t>((ql_lo[l] & 0x0Fu) | (((h >> 0) & 3u) << 4)) - 32;
                            const int8_t q2 = static_cast<int8_t>((ql_hi[l] & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32;
                            const int8_t q3 = static_cast<int8_t>((ql_lo[l] >> 4)    | (((h >> 4) & 3u) << 4)) - 32;
                            const int8_t q4 = static_cast<int8_t>((ql_hi[l] >> 4)    | (((h >> 6) & 3u) << 4)) - 32;
                            yh[l +  0] = d * static_cast<float>(sh[is + 0]) * static_cast<float>(q1);
                            yh[l + 32] = d * static_cast<float>(sh[is + 2]) * static_cast<float>(q2);
                            yh[l + 64] = d * static_cast<float>(sh[is + 4]) * static_cast<float>(q3);
                            yh[l + 96] = d * static_cast<float>(sh[is + 6]) * static_cast<float>(q4);
                        }
                    }
                }
                break;
            }
            case GGMLType::IQ4_XS: {
                uint32_t d_sch = 0, sc_l = 0;
                std::memcpy(&d_sch, body + 4096 + r * 4, 4);
                std::memcpy(&sc_l,  body + 4224 + r * 4, 4);
                const float d = fp16_to_fp32(static_cast<uint16_t>(d_sch & 0xFFFFu));
                const uint16_t scales_h = static_cast<uint16_t>(d_sch >> 16);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>(((sc_l >> (4 * ib)) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* qs = body + (ib * 32 + r) * 16;
                    for (int j = 0; j < 16; ++j) {
                        yb[ib * 32 + j +  0] = dl * static_cast<float>(lut::kvalues_iq4nl[qs[j] & 0x0Fu]);
                        yb[ib * 32 + j + 16] = dl * static_cast<float>(lut::kvalues_iq4nl[qs[j] >> 4]);
                    }
                }
                break;
            }
            case GGMLType::IQ3_S: {
                const float d = fp16_to_fp32(d_plane[b * 32 + r]);
                const uint8_t* qh = body + 3072 + r * 8;
                uint32_t sc_word = 0;
                std::memcpy(&sc_word, body + 3328 + r * 4, 4);
                for (int c = 0; c < 4; ++c) {
                    const uint8_t* qs_c = body + 0 + (c * 32 + r) * 16;
                    const uint8_t* sg_h = body + 2048 + ((c >> 1) * 32 + r) * 16 + (c & 1) * 8;
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ib32 = 2 * c + sub;
                        const int sc = static_cast<int>((sc_word >> (4 * ib32)) & 0x0Fu);
                        const float db = d * static_cast<float>(1 + 2 * sc);
                        const uint8_t qh_b = qh[ib32];
                        const uint8_t* qs8 = qs_c + sub * 8;
                        const uint8_t* sg4 = sg_h + sub * 4;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t g1 = qs8[2 * l + 0] | (((static_cast<uint32_t>(qh_b) >> (2 * l + 0)) & 1u) << 8);
                            const uint32_t g2 = qs8[2 * l + 1] | (((static_cast<uint32_t>(qh_b) >> (2 * l + 1)) & 1u) << 8);
                            const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g1);
                            const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g2);
                            for (int j = 0; j < 4; ++j) {
                                yb[ib32 * 32 + l * 8 + j + 0] = db * static_cast<float>(grid1[j]) * ((sg4[l] & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                                yb[ib32 * 32 + l * 8 + j + 4] = db * static_cast<float>(grid2[j]) * ((sg4[l] & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case GGMLType::IQ3_XXS: {
                const float d = fp16_to_fp32(d_plane[b * 32 + r]);
                for (int c = 0; c < 4; ++c) {
                    const uint8_t* qs_c = body + 0 + (c * 32 + r) * 16;
                    const uint8_t* ss_h = body + 2048 + ((c >> 1) * 32 + r) * 16 + (c & 1) * 8;
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ib32 = 2 * c + sub;
                        uint32_t aux32 = 0;
                        std::memcpy(&aux32, ss_h + sub * 4, 4);
                        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                        const uint8_t* qs8 = qs_c + sub * 8;
                        for (int l = 0; l < 4; ++l) {
                            const uint8_t signs = lut::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                            const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(lut::iq3xxs_grid + qs8[2 * l + 0]);
                            const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(lut::iq3xxs_grid + qs8[2 * l + 1]);
                            for (int j = 0; j < 4; ++j) {
                                yb[ib32 * 32 + l * 8 + j + 0] = db * static_cast<float>(grid1[j]) * ((signs & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                                yb[ib32 * 32 + l * 8 + j + 4] = db * static_cast<float>(grid2[j]) * ((signs & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case GGMLType::IQ2_S: {
                const float d = fp16_to_fp32(d_plane[b * 32 + r]);
                const uint8_t* qh = body + 2048 + r * 8;
                const uint8_t* sc = body + 2304 + r * 8;
                for (int c = 0; c < 2; ++c) {
                    const uint8_t* qg = body + 0    + (c * 32 + r) * 16;
                    const uint8_t* qs = body + 1024 + (c * 32 + r) * 16;
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ib32 = 4 * c + sub;
                        const float db[2] = {
                            d * (0.5f + static_cast<float>(sc[ib32] & 0x0Fu)) * 0.25f,
                            d * (0.5f + static_cast<float>(sc[ib32] >> 4))    * 0.25f,
                        };
                        for (int l = 0; l < 4; ++l) {
                            const float dl = db[l / 2];
                            const uint32_t gidx = qg[sub * 4 + l] | (((static_cast<uint32_t>(qh[ib32]) >> (2 * l)) & 3u) << 8);
                            const uint8_t* grid = reinterpret_cast<const uint8_t*>(lut::iq2s_grid + gidx);
                            const uint8_t  sg   = qs[sub * 4 + l];
                            for (int j = 0; j < 8; ++j) {
                                yb[ib32 * 32 + l * 8 + j] = dl * static_cast<float>(grid[j]) * ((sg & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case GGMLType::IQ2_XS: {
                const float d = fp16_to_fp32(d_plane[b * 32 + r]);
                const uint8_t* sc = body + 2048 + r * 8;
                for (int c = 0; c < 4; ++c) {
                    uint16_t qv8[8];
                    std::memcpy(qv8, body + 0 + (c * 32 + r) * 16, 16);
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ib32 = 2 * c + sub;
                        const float db[2] = {
                            d * (0.5f + static_cast<float>(sc[ib32] & 0x0Fu)) * 0.25f,
                            d * (0.5f + static_cast<float>(sc[ib32] >> 4))    * 0.25f,
                        };
                        for (int l = 0; l < 4; ++l) {
                            const uint16_t qv = qv8[sub * 4 + l];
                            const uint8_t* grid = reinterpret_cast<const uint8_t*>(lut::iq2xs_grid + (qv & 511u));
                            const uint8_t signs = lut::ksigns_iq2xs[qv >> 9];
                            const float dl = db[l / 2];
                            for (int j = 0; j < 8; ++j) {
                                yb[ib32 * 32 + l * 8 + j] = dl * static_cast<float>(grid[j]) * ((signs & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case GGMLType::IQ2_XXS: {
                const float d = fp16_to_fp32(d_plane[b * 32 + r]);
                for (int c = 0; c < 2; ++c) {
                    uint32_t gw[4], sw[4];
                    std::memcpy(gw, body + 0    + (c * 32 + r) * 16, 16);
                    std::memcpy(sw, body + 1024 + (c * 32 + r) * 16, 16);
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ib32 = 4 * c + sub;
                        const float db = d * (0.5f + static_cast<float>(sw[sub] >> 28)) * 0.25f;
                        for (int l = 0; l < 4; ++l) {
                            const uint8_t gidx = static_cast<uint8_t>((gw[sub] >> (8 * l)) & 0xFFu);
                            const uint8_t* grid = reinterpret_cast<const uint8_t*>(lut::iq2xxs_grid + gidx);
                            const uint8_t signs = lut::ksigns_iq2xs[(sw[sub] >> (7 * l)) & 127u];
                            for (int j = 0; j < 8; ++j) {
                                yb[ib32 * 32 + l * 8 + j] = db * static_cast<float>(grid[j]) * ((signs & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case GGMLType::IQ1_M: {
                uint16_t sc[4];
                std::memcpy(sc, body + 1536 + r * 8, 8);
                const uint16_t d16 = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = fp16_to_fp32(d16);
                const uint8_t* qh = body + 1024 + r * 16;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t* qs = body + ((ib >> 2) * 32 + r) * 16 + (ib & 3) * 4;
                    const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7u) + 1);
                    const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7u) + 1);
                    const uint8_t qh0 = qh[2 * ib + 0];
                    const uint8_t qh1 = qh[2 * ib + 1];
                    const uint16_t idx[4] = {
                        static_cast<uint16_t>(qs[0] | ((qh0 << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[1] | ((qh0 << 4) & 0x700u)),
                        static_cast<uint16_t>(qs[2] | ((qh1 << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[3] | ((qh1 << 4) & 0x700u)),
                    };
                    const float delta[4] = {
                        (qh0 & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                        (qh0 & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                        (qh1 & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                        (qh1 & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    };
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? dl1 : dl2;
                        const int8_t* grid = reinterpret_cast<const int8_t*>(lut::iq1s_grid + idx[l]);
                        for (int j = 0; j < 8; ++j) {
                            yb[ib * 32 + l * 8 + j] = dl * (static_cast<float>(grid[j]) + delta[l]);
                        }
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

bool dequant_soa_row_tail4(const Q4PackLayout& lay, const uint8_t* tail_src,
                           uint32_t r, float* y) noexcept {
    const uint32_t nb = lay.nb;
    if (lay.type == GGMLType::Q8_0) {
        const uint64_t d_bytes = align_up(static_cast<uint64_t>(nb) * 8ULL, Q4PACK_ALIGN_STRIP);
        const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(tail_src);
        const uint8_t*  body_all = tail_src + d_bytes;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(d_plane[b * 4 + r]);
            const uint8_t* body = body_all + static_cast<size_t>(b) * 128u;
            const auto* q0 = reinterpret_cast<const int8_t*>(body + (0 * 4 + r) * 16);
            const auto* q1 = reinterpret_cast<const int8_t*>(body + (1 * 4 + r) * 16);
            float* yb = y + static_cast<size_t>(b) * 32u;
            for (int j = 0; j < 16; ++j) yb[j]      = static_cast<float>(q0[j]) * d;
            for (int j = 0; j < 16; ++j) yb[j + 16] = static_cast<float>(q1[j]) * d;
        }
        return true;
    }
    if (lay.type == GGMLType::Q4_K) {
        auto decode_one = [&](const uint8_t* qs_base, const uint8_t* meta_r, float* yb) {
            uint8_t scales[12];
            std::memcpy(scales, meta_r, 12);
            uint32_t dd = 0;
            std::memcpy(&dd, meta_r + 12, 4);
            const float d   = fp16_to_fp32(static_cast<uint16_t>(dd & 0xFFFFu));
            const float min = fp16_to_fp32(static_cast<uint16_t>(dd >> 16));
            for (int g = 0; g < 4; ++g) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_local(2 * g + 0, scales, sc1, m1);
                get_scale_min_k4_local(2 * g + 1, scales, sc2, m2);
                const float d1 = d * sc1, dm1 = min * m1;
                const float d2 = d * sc2, dm2 = min * m2;
                const uint8_t* ql0 = qs_base + ((2 * g + 0) * 4 + r) * 16;
                const uint8_t* ql1 = qs_base + ((2 * g + 1) * 4 + r) * 16;
                for (int l = 0; l < 16; ++l) {
                    yb[g * 64 + l]      = d1 * static_cast<float>(ql0[l] & 0x0Fu) - dm1;
                    yb[g * 64 + 16 + l] = d1 * static_cast<float>(ql1[l] & 0x0Fu) - dm1;
                    yb[g * 64 + 32 + l] = d2 * static_cast<float>(ql0[l] >> 4)    - dm2;
                    yb[g * 64 + 48 + l] = d2 * static_cast<float>(ql1[l] >> 4)    - dm2;
                }
            }
        };
        const uint32_t n_pairs = nb / 2;
        for (uint32_t p = 0; p < n_pairs; ++p) {
            const uint8_t* pair_src = tail_src + static_cast<size_t>(p) * 1152u;
            decode_one(pair_src + 0,   pair_src + 1024 + r * 16, y + static_cast<size_t>(2 * p + 0) * 256u);
            decode_one(pair_src + 512, pair_src + 1088 + r * 16, y + static_cast<size_t>(2 * p + 1) * 256u);
        }
        if (nb & 1u) {
            const uint8_t* s_src = tail_src + static_cast<size_t>(n_pairs) * 1152u;
            decode_one(s_src, s_src + 512 + r * 16, y + static_cast<size_t>(nb - 1) * 256u);
        }
        return true;
    }
    return false;
}

bool write_zeros_to_offset(std::ofstream& ofs, uint64_t& cur_pos, uint64_t target_pos, std::string& err) {
    if (target_pos < cur_pos) {
        err = "q4pack internal error: backward seek in writer";
        return false;
    }
    static const uint8_t zeros[4096] = {};
    while (cur_pos < target_pos) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(sizeof(zeros), target_pos - cur_pos));
        if (!ofs.write(reinterpret_cast<const char*>(zeros), static_cast<std::streamsize>(chunk))) {
            err = "q4pack write failed while padding to 4096B boundary";
            return false;
        }
        cur_pos += chunk;
    }
    return true;
}

bool verify_packed_tensor_0ulp(const Q4PackLayout& lay,
                               const uint8_t* raw_ggml,
                               const uint8_t* packed_soa,
                               const uint32_t* perm,
                               bool check_memcmp,
                               bool check_dequant,
                               std::string& err) {
    if (check_memcmp) {
        std::vector<uint8_t> roundtrip(static_cast<size_t>(lay.orig_expert_bytes));
        for (int64_t e = 0; e < lay.E; ++e) {
            const uint8_t* src_e = raw_ggml   + static_cast<size_t>(e) * lay.orig_expert_bytes;
            const uint8_t* pak_e = packed_soa + static_cast<size_t>(e) * lay.expert_stride_bytes;
            if (!unpack_soa_to_ggml(lay.type, pak_e, roundtrip.data(), lay.K, lay.N, 1, err, perm)) {
                return false;
            }
            if (std::memcmp(src_e, roundtrip.data(), static_cast<size_t>(lay.orig_expert_bytes)) != 0) {
                err = "Q4PACK_SELFCHECK_FAIL: inverse unpack memcmp != 0 at expert " + std::to_string(e);
                return false;
            }
        }
    }
    if (check_dequant) {
        const size_t row_bytes = ggml_row_nbytes(lay.type, lay.K);
        std::vector<float> ref_row(static_cast<size_t>(lay.K));
        std::vector<float> soa_row(static_cast<size_t>(lay.K));

        // Sample boundary rows (first, mid, strip edges, tail rows, last) across first & last experts
        std::vector<int64_t> check_experts;
        check_experts.push_back(0);
        if (lay.E > 1) check_experts.push_back(lay.E / 2);
        if (lay.E > 2) check_experts.push_back(lay.E - 1);

        std::vector<int64_t> check_rows;
        if (lay.N <= 300) {
            for (int64_t r = 0; r < lay.N; ++r) check_rows.push_back(r);
        } else {
            const int64_t candidates[] = {0, 1, 15, 31, 32, 63, 64, lay.N / 2 - 1, lay.N / 2,
                                          lay.N - 33, lay.N - 32, lay.N - 5, lay.N - 4, lay.N - 2, lay.N - 1};
            for (int64_t r : candidates) {
                if (r >= 0 && r < lay.N) check_rows.push_back(r);
            }
        }

        for (int64_t e : check_experts) {
            const uint8_t* src_e = raw_ggml   + static_cast<size_t>(e) * lay.orig_expert_bytes;
            const uint8_t* pak_e = packed_soa + static_cast<size_t>(e) * lay.expert_stride_bytes;
            for (int64_t pr : check_rows) {
                const int64_t orig_r = perm ? static_cast<int64_t>(perm[pr]) : pr;
                dequantize_row(lay.type, src_e + static_cast<size_t>(orig_r) * row_bytes, ref_row.data(), lay.K);
                if (!dequantize_soa_row(lay.type, pak_e, lay.K, lay.N, pr, soa_row.data())) {
                    err = "Q4PACK_SELFCHECK_FAIL: dequantize_soa_row failed";
                    return false;
                }
                for (int64_t i = 0; i < lay.K; ++i) {
                    if (std::memcmp(&ref_row[i], &soa_row[i], sizeof(float)) != 0) {
                        const float diff = std::abs(ref_row[i] - soa_row[i]);
                        if (diff != 0.0f) {
                            err = "Q4PACK_SELFCHECK_FAIL: non-zero ULP dequant diff at expert=" + std::to_string(e) +
                                  " row=" + std::to_string(pr) + " col=" + std::to_string(i);
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

// ============================================================================
// Public Helpers: SHA-256, Layout, Slicing, Permutation
// ============================================================================

void sha256_raw(const void* data, size_t len, uint8_t digest_out[32]) noexcept {
    Sha256Stream sha;
    sha.init();
    if (data && len > 0) sha.update(data, len);
    sha.finish(digest_out);
}

bool sha256_file_raw(const std::string& path, uint8_t digest_out[32], uint64_t* file_size_out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Failed to open file for SHA-256: " + path;
        return false;
    }
    Sha256Stream sha;
    sha.init();
    std::vector<uint8_t> buf(4ULL * 1024ULL * 1024ULL);
    uint64_t total = 0;
    while (f) {
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = f.gcount();
        if (got > 0) {
            sha.update(buf.data(), static_cast<size_t>(got));
            total += static_cast<uint64_t>(got);
        }
    }
    if (f.bad()) {
        err = "I/O error while computing SHA-256 of: " + path;
        return false;
    }
    sha.finish(digest_out);
    if (file_size_out) *file_size_out = total;
    return true;
}

std::string sha256_to_hex(const uint8_t digest[32]) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[2 * i + 0] = HEX[(digest[i] >> 4) & 0xFu];
        out[2 * i + 1] = HEX[ digest[i]       & 0xFu];
    }
    return out;
}

bool is_q4pack_supported_type(GGMLType type) noexcept {
    switch (type) {
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ1_M:
        case GGMLType::IQ4_XS:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::Q8_0:
            return true;
        default:
            return false;
    }
}

Q4PackLayout compute_q4pack_layout(GGMLType type, int64_t K, int64_t N, int64_t E) noexcept {
    Q4PackLayout lay{};
    lay.type = type;
    if (!is_q4pack_supported_type(type) || K <= 0 || N <= 0 || E <= 0) {
        return lay;
    }
    const TypeTraits tr = ggml_type_traits(type);
    if (tr.block_size == 0 || (K % tr.block_size) != 0) {
        return lay;
    }

    lay.qk               = tr.block_size;
    lay.orig_block_bytes = tr.type_size;
    lay.nb               = static_cast<uint32_t>(K / tr.block_size);
    lay.K                = K;
    lay.N                = N;
    lay.E                = E;
    lay.n_full_strips    = static_cast<uint32_t>(N / Q4PACK_TILE_R);
    lay.tail_r           = static_cast<uint32_t>(N % Q4PACK_TILE_R);

    switch (type) {
        case GGMLType::IQ3_S:   lay.has_d_plane = true;  lay.block_body_bytes = 3456; break;
        case GGMLType::IQ2_S:   lay.has_d_plane = true;  lay.block_body_bytes = 2560; break;
        case GGMLType::IQ3_XXS: lay.has_d_plane = true;  lay.block_body_bytes = 3072; break;
        case GGMLType::IQ2_XXS: lay.has_d_plane = true;  lay.block_body_bytes = 2048; break;
        case GGMLType::IQ2_XS:  lay.has_d_plane = true;  lay.block_body_bytes = 2304; break;
        case GGMLType::IQ1_M:   lay.has_d_plane = false; lay.block_body_bytes = 1792; break;
        case GGMLType::Q6_K:    lay.has_d_plane = true;  lay.block_body_bytes = 6656; break;
        case GGMLType::Q5_K:    lay.has_d_plane = false; lay.block_body_bytes = 5632; break;
        case GGMLType::Q4_K:    lay.has_d_plane = false; lay.block_body_bytes = 4608; break;
        case GGMLType::IQ4_XS:  lay.has_d_plane = false; lay.block_body_bytes = 4352; break;
        case GGMLType::Q8_0:    lay.has_d_plane = true;  lay.block_body_bytes = 1024; break;
        default: return lay;
    }

    // For all even nb (100% of Qwen4-35B-A3B: nb in {2,8,16,64,256}), nb*64 is already 128B aligned (0B pad!).
    lay.d_plane_bytes = lay.has_d_plane
                            ? align_up(static_cast<uint64_t>(lay.nb) * 64ULL, Q4PACK_ALIGN_STRIP)
                            : 0ULL;
    lay.strip_bytes   = lay.d_plane_bytes + static_cast<uint64_t>(lay.nb) * lay.block_body_bytes;

    if (lay.tail_r == 0) {
        lay.tail_uses_tile4 = false;
        lay.tail_bytes      = 0;
    } else if (lay.tail_r == Q4PACK_TAIL_TILE_R && type == GGMLType::Q8_0) {
        lay.tail_uses_tile4 = true;
        const uint64_t tail_d = align_up(static_cast<uint64_t>(lay.nb) * 8ULL, Q4PACK_ALIGN_STRIP);
        lay.tail_bytes = tail_d + static_cast<uint64_t>(lay.nb) * 128ULL;
    } else if (lay.tail_r == Q4PACK_TAIL_TILE_R && type == GGMLType::Q4_K) {
        lay.tail_uses_tile4 = true;
        const uint64_t n_pairs = lay.nb / 2;
        const uint64_t odd_blk = (lay.nb & 1u) ? 640ULL : 0ULL;
        lay.tail_bytes = n_pairs * 1152ULL + odd_blk;
    } else {
        // Generic fallback for any non-standard tail_r: zero-padded TILE_R=32 final strip
        lay.tail_uses_tile4 = false;
        lay.tail_bytes      = lay.strip_bytes;
    }

    lay.expert_stride_bytes = static_cast<uint64_t>(lay.n_full_strips) * lay.strip_bytes + lay.tail_bytes;
    lay.total_packed_bytes  = lay.expert_stride_bytes * static_cast<uint64_t>(E);
    lay.orig_expert_bytes   = static_cast<uint64_t>(N) * static_cast<uint64_t>(lay.nb) * lay.orig_block_bytes;
    lay.orig_total_bytes    = lay.orig_expert_bytes * static_cast<uint64_t>(E);
    lay.valid               = true;
    return lay;
}

bool compute_output_slices(const Q4PackLayout& layout, uint32_t n_slices,
                           std::vector<Q4SliceRange>& slices_out, std::string& err) {
    slices_out.clear();
    if (!layout.valid || layout.E != 1 || layout.tail_r != 0) {
        err = "compute_output_slices requires valid 2D tensor with N divisible by 32";
        return false;
    }
    if (n_slices == 0 || (layout.n_full_strips % n_slices) != 0) {
        err = "Output strip count (" + std::to_string(layout.n_full_strips) +
              ") is not divisible by n_slices=" + std::to_string(n_slices);
        return false;
    }
    const uint32_t strips_per_slice = layout.n_full_strips / n_slices;
    const uint32_t rows_per_slice   = strips_per_slice * Q4PACK_TILE_R;
    const uint64_t bytes_per_slice  = static_cast<uint64_t>(strips_per_slice) * layout.strip_bytes;

    slices_out.resize(n_slices);
    for (uint32_t s = 0; s < n_slices; ++s) {
        Q4SliceRange r{};
        r.slice_idx   = s;
        r.strip_start = s * strips_per_slice;
        r.strip_count = strips_per_slice;
        r.row_start   = s * rows_per_slice;
        r.row_count   = rows_per_slice;
        r.byte_offset = static_cast<uint64_t>(s) * bytes_per_slice;
        r.byte_size   = bytes_per_slice;
        slices_out[s] = r;
    }
    return true;
}

bool verify_permutation_bijection(const uint32_t* packed_to_orig,
                                  const uint32_t* orig_to_packed,
                                  size_t n, std::string& err) {
    if (!packed_to_orig || !orig_to_packed || n == 0) {
        err = "Invalid null/empty permutation table";
        return false;
    }
    std::vector<uint8_t> seen(n, 0);
    for (size_t p = 0; p < n; ++p) {
        const uint32_t orig = packed_to_orig[p];
        if (orig >= n) {
            err = "Permutation packed_to_orig[" + std::to_string(p) + "] out of range";
            return false;
        }
        if (seen[orig]) {
            err = "Duplicate token ID in packed_to_orig: " + std::to_string(orig);
            return false;
        }
        seen[orig] = 1;
        if (orig_to_packed[orig] != static_cast<uint32_t>(p)) {
            err = "Permutation inverse mismatch at packed=" + std::to_string(p) +
                  " orig=" + std::to_string(orig);
            return false;
        }
    }
    return true;
}

bool invert_permutation(const uint32_t* packed_to_orig, size_t n,
                        std::vector<uint32_t>& orig_to_packed_out, std::string& err) {
    if (!packed_to_orig || n == 0) {
        err = "Cannot invert null/empty permutation";
        return false;
    }
    orig_to_packed_out.assign(n, UINT32_MAX);
    for (size_t p = 0; p < n; ++p) {
        const uint32_t orig = packed_to_orig[p];
        if (orig >= n) {
            err = "packed_to_orig value out of bounds at index " + std::to_string(p);
            orig_to_packed_out.clear();
            return false;
        }
        if (orig_to_packed_out[orig] != UINT32_MAX) {
            err = "Duplicate target in packed_to_orig: " + std::to_string(orig);
            orig_to_packed_out.clear();
            return false;
        }
        orig_to_packed_out[orig] = static_cast<uint32_t>(p);
    }
    return true;
}

// ============================================================================
// In-Memory Repack / Unpack / Direct SoA Dequant
// ============================================================================

bool repack_tensor_to_soa(GGMLType type, const void* src_ggml, void* dst_soa,
                          int64_t K, int64_t N, int64_t E,
                          std::string& err,
                          const uint32_t* packed_to_orig_perm) {
    const Q4PackLayout lay = compute_q4pack_layout(type, K, N, E);
    if (!lay.valid) {
        err = "Unsupported type or invalid dimensions in repack_tensor_to_soa";
        return false;
    }
    if (!src_ggml || !dst_soa) {
        err = "Null buffer passed to repack_tensor_to_soa";
        return false;
    }
    if (packed_to_orig_perm && E != 1) {
        err = "Row permutation is only valid for 2D tensors (E == 1)";
        return false;
    }

    const size_t row_bytes = ggml_row_nbytes(type, K);
    const auto*  src_base  = static_cast<const uint8_t*>(src_ggml);
    auto*        dst_base  = static_cast<uint8_t*>(dst_soa);

    for (int64_t e = 0; e < E; ++e) {
        const uint8_t* exp_src = src_base + static_cast<size_t>(e) * lay.orig_expert_bytes;
        uint8_t*       exp_dst = dst_base + static_cast<size_t>(e) * lay.expert_stride_bytes;

        for (uint32_t s = 0; s < lay.n_full_strips; ++s) {
            uint8_t* strip_dst = exp_dst + static_cast<size_t>(s) * lay.strip_bytes;
            pack_strip_tile32(lay, exp_src, row_bytes, strip_dst,
                              static_cast<int64_t>(s) * Q4PACK_TILE_R, Q4PACK_TILE_R, packed_to_orig_perm);
        }
        if (lay.tail_r > 0) {
            uint8_t* tail_dst = exp_dst + static_cast<size_t>(lay.n_full_strips) * lay.strip_bytes;
            const int64_t tail_row_start = static_cast<int64_t>(lay.n_full_strips) * Q4PACK_TILE_R;
            if (lay.tail_uses_tile4 && lay.type == GGMLType::Q8_0) {
                pack_tail_tile4_q8_0(lay, exp_src, row_bytes, tail_dst, tail_row_start, packed_to_orig_perm);
            } else if (lay.tail_uses_tile4 && lay.type == GGMLType::Q4_K) {
                pack_tail_tile4_q4_k(lay, exp_src, row_bytes, tail_dst, tail_row_start, packed_to_orig_perm);
            } else {
                pack_strip_tile32(lay, exp_src, row_bytes, tail_dst, tail_row_start, lay.tail_r, packed_to_orig_perm);
            }
        }
    }
    return true;
}

bool unpack_soa_to_ggml(GGMLType type, const void* src_soa, void* dst_ggml,
                        int64_t K, int64_t N, int64_t E,
                        std::string& err,
                        const uint32_t* packed_to_orig_perm) {
    const Q4PackLayout lay = compute_q4pack_layout(type, K, N, E);
    if (!lay.valid) {
        err = "Unsupported type or invalid dimensions in unpack_soa_to_ggml";
        return false;
    }
    if (!src_soa || !dst_ggml) {
        err = "Null buffer passed to unpack_soa_to_ggml";
        return false;
    }
    if (packed_to_orig_perm && E != 1) {
        err = "Row permutation is only valid for 2D tensors (E == 1)";
        return false;
    }

    const size_t row_bytes = ggml_row_nbytes(type, K);
    const auto*  src_base  = static_cast<const uint8_t*>(src_soa);
    auto*        dst_base  = static_cast<uint8_t*>(dst_ggml);

    for (int64_t e = 0; e < E; ++e) {
        const uint8_t* exp_src = src_base + static_cast<size_t>(e) * lay.expert_stride_bytes;
        uint8_t*       exp_dst = dst_base + static_cast<size_t>(e) * lay.orig_expert_bytes;

        for (uint32_t s = 0; s < lay.n_full_strips; ++s) {
            const uint8_t* strip_src = exp_src + static_cast<size_t>(s) * lay.strip_bytes;
            unpack_strip_tile32(lay, strip_src, exp_dst, row_bytes,
                                static_cast<int64_t>(s) * Q4PACK_TILE_R, Q4PACK_TILE_R, packed_to_orig_perm);
        }
        if (lay.tail_r > 0) {
            const uint8_t* tail_src = exp_src + static_cast<size_t>(lay.n_full_strips) * lay.strip_bytes;
            const int64_t tail_row_start = static_cast<int64_t>(lay.n_full_strips) * Q4PACK_TILE_R;
            if (lay.tail_uses_tile4 && lay.type == GGMLType::Q8_0) {
                unpack_tail_tile4_q8_0(lay, tail_src, exp_dst, row_bytes, tail_row_start, packed_to_orig_perm);
            } else if (lay.tail_uses_tile4 && lay.type == GGMLType::Q4_K) {
                unpack_tail_tile4_q4_k(lay, tail_src, exp_dst, row_bytes, tail_row_start, packed_to_orig_perm);
            } else {
                unpack_strip_tile32(lay, tail_src, exp_dst, row_bytes, tail_row_start, lay.tail_r, packed_to_orig_perm);
            }
        }
    }
    return true;
}

bool dequantize_soa_row(GGMLType type, const void* expert_soa,
                        int64_t K, int64_t N, int64_t row, float* dst_f32) {
    if (!expert_soa || !dst_f32 || row < 0 || row >= N) return false;
    const Q4PackLayout lay = compute_q4pack_layout(type, K, N, 1);
    if (!lay.valid) return false;

    const auto* base = static_cast<const uint8_t*>(expert_soa);
    const uint32_t strip = static_cast<uint32_t>(row / Q4PACK_TILE_R);
    const uint32_t r_in  = static_cast<uint32_t>(row % Q4PACK_TILE_R);
    if (strip < lay.n_full_strips) {
        return dequant_soa_row_tile32(lay, base + static_cast<size_t>(strip) * lay.strip_bytes, r_in, dst_f32);
    }
    const uint8_t* tail_src = base + static_cast<size_t>(lay.n_full_strips) * lay.strip_bytes;
    if (lay.tail_uses_tile4) {
        return dequant_soa_row_tail4(lay, tail_src, r_in, dst_f32);
    }
    return dequant_soa_row_tile32(lay, tail_src, r_in, dst_f32);
}

// ============================================================================
// Offline .q4pack v2 Writer & Streaming GGUF Builder
// ============================================================================

bool write_q4pack_file(const std::string& out_path,
                       uint64_t source_gguf_size,
                       const uint8_t source_gguf_sha256[32],
                       const std::vector<Q4PackTensorBuildInput>& tensors,
                       const Q4PackBuildOptions& opts,
                       Q4PackBuildStats& stats_out,
                       std::string& err) {
    stats_out = Q4PackBuildStats{};
    if (tensors.empty()) {
        err = "write_q4pack_file: tensor list is empty";
        return false;
    }

    // Validate optional output.weight permutation table up front
    std::vector<uint32_t> orig_to_packed;
    const bool has_perm = !opts.output_packed_to_orig.empty();
    if (has_perm) {
        if (!invert_permutation(opts.output_packed_to_orig.data(), opts.output_packed_to_orig.size(),
                                orig_to_packed, err)) {
            return false;
        }
    }

    const uint32_t n_tensors = static_cast<uint32_t>(tensors.size());
    std::vector<Q4PackTensorEntry> entries(n_tensors);

    Q4PackFileHeader hdr{};
    hdr.magic                 = Q4PACK_MAGIC;
    hdr.version               = Q4PACK_VERSION;
    hdr.flags                 = Q4PACK_FLAG_SOA_TILE32;
    hdr.n_tensors             = n_tensors;
    hdr.source_gguf_size      = source_gguf_size;
    if (source_gguf_sha256) {
        std::memcpy(hdr.source_gguf_sha256, source_gguf_sha256, 32);
    }
    hdr.toc_offset            = Q4PACK_ALIGN_PAGE;
    hdr.output_default_slices = opts.output_default_slices ? opts.output_default_slices : 2u;

    uint64_t cursor = hdr.toc_offset + static_cast<uint64_t>(n_tensors) * sizeof(Q4PackTensorEntry);
    cursor = align_up(cursor, Q4PACK_ALIGN_PAGE);

    if (has_perm) {
        hdr.flags      |= Q4PACK_FLAG_OUTPUT_PERMUTED;
        hdr.perm_offset = cursor;
        hdr.perm_count  = static_cast<uint32_t>(opts.output_packed_to_orig.size());
        const uint64_t perm_bytes = 2ULL * static_cast<uint64_t>(hdr.perm_count) * sizeof(uint32_t);
        cursor = align_up(cursor + perm_bytes, Q4PACK_ALIGN_PAGE);
    }

    hdr.payload_base_offset = cursor;

    // Pre-validate all layouts & assign 4096B-aligned file offsets
    for (uint32_t i = 0; i < n_tensors; ++i) {
        const auto& inp = tensors[i];
        if (inp.name.empty() || inp.name.size() >= sizeof(Q4PackTensorEntry::name)) {
            err = "Invalid tensor name length: " + inp.name;
            return false;
        }
        const Q4PackLayout lay = compute_q4pack_layout(inp.type, inp.ne0, inp.ne1, inp.ne2);
        if (!lay.valid) {
            err = "Unsupported/invalid layout for tensor: " + inp.name;
            return false;
        }
        if (!inp.raw_ggml_data || inp.raw_ggml_bytes != lay.orig_total_bytes) {
            err = "Source payload size mismatch for tensor: " + inp.name;
            return false;
        }
        if (has_perm && inp.name == "output.weight") {
            if (inp.ne2 != 1 || static_cast<uint64_t>(inp.ne1) != opts.output_packed_to_orig.size()) {
                err = "output.weight row count does not match permutation length";
                return false;
            }
        }
        if (lay.tail_uses_tile4) {
            hdr.flags |= Q4PACK_FLAG_HAS_TAIL_TILE4;
            ++stats_out.tail4_tensors;
        }

        Q4PackTensorEntry& ent = entries[i];
        std::memset(&ent, 0, sizeof(ent));
        std::memcpy(ent.name, inp.name.data(), inp.name.size());
        ent.orig_type           = static_cast<uint32_t>(inp.type);
        ent.tile_r              = Q4PACK_TILE_R;
        ent.tail_r              = lay.tail_r;
        ent.n_slices            = inp.n_slices ? inp.n_slices : 1u;
        if (inp.name == "output.weight" && ent.n_slices >= 2) {
            hdr.flags |= Q4PACK_FLAG_OUTPUT_SLICED;
        }
        ent.ne0                 = inp.ne0;
        ent.ne1                 = inp.ne1;
        ent.ne2                 = inp.ne2;
        ent.file_offset         = cursor;
        ent.packed_bytes        = lay.total_packed_bytes;
        ent.orig_payload_bytes  = lay.orig_total_bytes;
        ent.expert_stride_bytes = lay.expert_stride_bytes;

        cursor = align_up(cursor + lay.total_packed_bytes, Q4PACK_ALIGN_PAGE);
    }

    const std::string tmp_path = out_path + ".tmp";
    auto cleanup_tmp = [&]() {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "Failed to create temporary .q4pack file: " + tmp_path;
            return false;
        }

        // Write placeholder header + TOC + perm area, then stream payloads
        uint64_t write_pos = 0;
        if (!write_zeros_to_offset(ofs, write_pos, hdr.payload_base_offset, err)) {
            ofs.close();
            cleanup_tmp();
            return false;
        }

        std::vector<uint8_t> packed_buf;
        for (uint32_t i = 0; i < n_tensors; ++i) {
            const auto& inp = tensors[i];
            Q4PackTensorEntry& ent = entries[i];
            const Q4PackLayout lay = compute_q4pack_layout(inp.type, inp.ne0, inp.ne1, inp.ne2);

            packed_buf.resize(static_cast<size_t>(lay.total_packed_bytes));
            const uint32_t* perm = (has_perm && inp.name == "output.weight")
                                       ? opts.output_packed_to_orig.data() : nullptr;

            if (!repack_tensor_to_soa(inp.type, inp.raw_ggml_data, packed_buf.data(),
                                      inp.ne0, inp.ne1, inp.ne2, err, perm)) {
                ofs.close();
                cleanup_tmp();
                return false;
            }

            if (!verify_packed_tensor_0ulp(lay, static_cast<const uint8_t*>(inp.raw_ggml_data),
                                           packed_buf.data(), perm,
                                           opts.verify_roundtrip_memcmp,
                                           opts.verify_dequant_0ulp, err)) {
                err = "[" + inp.name + "] " + err;
                ofs.close();
                cleanup_tmp();
                return false;
            }

            sha256_raw(packed_buf.data(), packed_buf.size(), ent.packed_sha256);

            if (!write_zeros_to_offset(ofs, write_pos, ent.file_offset, err)) {
                ofs.close();
                cleanup_tmp();
                return false;
            }
            if (!ofs.write(reinterpret_cast<const char*>(packed_buf.data()),
                           static_cast<std::streamsize>(packed_buf.size()))) {
                err = "Failed writing packed payload for tensor: " + inp.name;
                ofs.close();
                cleanup_tmp();
                return false;
            }
            write_pos += packed_buf.size();

            stats_out.n_tensors_packed   += 1;
            stats_out.total_orig_bytes   += lay.orig_total_bytes;
            stats_out.total_packed_bytes += lay.total_packed_bytes;
        }

        // Pad final file length to 4096B (safe for Direct-IO FILE_FLAG_NO_BUFFERING tail reads!)
        const uint64_t final_size = align_up(write_pos, Q4PACK_ALIGN_PAGE);
        if (!write_zeros_to_offset(ofs, write_pos, final_size, err)) {
            ofs.close();
            cleanup_tmp();
            return false;
        }
        stats_out.output_file_bytes = final_size;

        // Compute header_sha256 over final header + TOC + perm tables, then seek back and write them
        compute_header_digest(hdr, entries, opts.output_packed_to_orig, orig_to_packed, hdr.header_sha256);

        ofs.seekp(0, std::ios::beg);
        if (!ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr))) {
            err = "Failed writing Q4PackFileHeader";
            ofs.close();
            cleanup_tmp();
            return false;
        }
        ofs.seekp(static_cast<std::streamoff>(hdr.toc_offset), std::ios::beg);
        if (!ofs.write(reinterpret_cast<const char*>(entries.data()),
                       static_cast<std::streamsize>(entries.size() * sizeof(Q4PackTensorEntry)))) {
            err = "Failed writing Q4Pack TOC";
            ofs.close();
            cleanup_tmp();
            return false;
        }
        if (has_perm) {
            ofs.seekp(static_cast<std::streamoff>(hdr.perm_offset), std::ios::beg);
            if (!ofs.write(reinterpret_cast<const char*>(opts.output_packed_to_orig.data()),
                           static_cast<std::streamsize>(opts.output_packed_to_orig.size() * sizeof(uint32_t))) ||
                !ofs.write(reinterpret_cast<const char*>(orig_to_packed.data()),
                           static_cast<std::streamsize>(orig_to_packed.size() * sizeof(uint32_t)))) {
                err = "Failed writing Q4Pack permutation tables";
                ofs.close();
                cleanup_tmp();
                return false;
            }
        }
        ofs.flush();
        if (!ofs.good()) {
            err = "Flush failed on temporary .q4pack file";
            ofs.close();
            cleanup_tmp();
            return false;
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        // Windows rename fails if target already exists; replace safely
        std::filesystem::remove(out_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, out_path, ec);
        if (ec) {
            cleanup_tmp();
            err = "Failed atomic rename of .q4pack file: " + ec.message();
            return false;
        }
    }
    return true;
}

bool build_q4pack_from_gguf(const std::string& gguf_path,
                            const std::string& out_q4pack_path,
                            const Q4PackBuildOptions& opts,
                            Q4PackBuildStats& stats_out,
                            std::string& err) {
    stats_out = Q4PackBuildStats{};
    GGUFFile gf;
    if (!parse_gguf_header(gguf_path, 0, gf, err, /*load_vocab_arrays=*/false)) {
        return false;
    }

    uint8_t gguf_sha[32] = {};
    uint64_t gguf_size = 0;
    if (!sha256_file_raw(gguf_path, gguf_sha, &gguf_size, err)) {
        return false;
    }

    // Collect all supported quantized tensors in GGUF order
    std::vector<const TensorDesc*> q_tensors;
    q_tensors.reserve(gf.tensors.size());
    for (const auto& td : gf.tensors) {
        if (is_q4pack_supported_type(td.type)) {
            q_tensors.push_back(&td);
        }
    }
    if (q_tensors.empty()) {
        err = "No quantized tensors found in GGUF: " + gguf_path;
        return false;
    }

    std::vector<uint32_t> orig_to_packed;
    const bool has_perm = !opts.output_packed_to_orig.empty();
    if (has_perm) {
        if (!invert_permutation(opts.output_packed_to_orig.data(), opts.output_packed_to_orig.size(),
                                orig_to_packed, err)) {
            return false;
        }
    }

    const uint32_t n_tensors = static_cast<uint32_t>(q_tensors.size());
    std::vector<Q4PackTensorEntry> entries(n_tensors);

    Q4PackFileHeader hdr{};
    hdr.magic                 = Q4PACK_MAGIC;
    hdr.version               = Q4PACK_VERSION;
    hdr.flags                 = Q4PACK_FLAG_SOA_TILE32;
    hdr.n_tensors             = n_tensors;
    hdr.source_gguf_size      = gguf_size;
    std::memcpy(hdr.source_gguf_sha256, gguf_sha, 32);
    hdr.toc_offset            = Q4PACK_ALIGN_PAGE;
    hdr.output_default_slices = opts.output_default_slices ? opts.output_default_slices : 2u;

    uint64_t cursor = align_up(hdr.toc_offset + static_cast<uint64_t>(n_tensors) * sizeof(Q4PackTensorEntry),
                               Q4PACK_ALIGN_PAGE);
    if (has_perm) {
        hdr.flags      |= Q4PACK_FLAG_OUTPUT_PERMUTED;
        hdr.perm_offset = cursor;
        hdr.perm_count  = static_cast<uint32_t>(opts.output_packed_to_orig.size());
        cursor = align_up(cursor + 2ULL * static_cast<uint64_t>(hdr.perm_count) * sizeof(uint32_t),
                          Q4PACK_ALIGN_PAGE);
    }
    hdr.payload_base_offset = cursor;

    for (uint32_t i = 0; i < n_tensors; ++i) {
        const TensorDesc& td = *q_tensors[i];
        const int64_t K = td.ne[0];
        const int64_t N = td.ne[1];
        const int64_t E = td.ne[2];
        const Q4PackLayout lay = compute_q4pack_layout(td.type, K, N, E);
        if (!lay.valid || td.nbytes != lay.orig_total_bytes) {
            err = "GGUF tensor layout mismatch for " + td.name;
            return false;
        }
        if (lay.tail_uses_tile4) {
            hdr.flags |= Q4PACK_FLAG_HAS_TAIL_TILE4;
            ++stats_out.tail4_tensors;
        }

        Q4PackTensorEntry& ent = entries[i];
        std::memset(&ent, 0, sizeof(ent));
        if (td.name.size() >= sizeof(ent.name)) {
            err = "GGUF tensor name exceeds 63 chars: " + td.name;
            return false;
        }
        std::memcpy(ent.name, td.name.data(), td.name.size());
        ent.orig_type           = static_cast<uint32_t>(td.type);
        ent.tile_r              = Q4PACK_TILE_R;
        ent.tail_r              = lay.tail_r;
        ent.n_slices            = (td.name == "output.weight") ? hdr.output_default_slices : 1u;
        if (td.name == "output.weight" && ent.n_slices >= 2) {
            hdr.flags |= Q4PACK_FLAG_OUTPUT_SLICED;
        }
        ent.ne0                 = K;
        ent.ne1                 = N;
        ent.ne2                 = E;
        ent.file_offset         = cursor;
        ent.packed_bytes        = lay.total_packed_bytes;
        ent.orig_payload_bytes  = lay.orig_total_bytes;
        ent.expert_stride_bytes = lay.expert_stride_bytes;
        cursor = align_up(cursor + lay.total_packed_bytes, Q4PACK_ALIGN_PAGE);
    }

    const std::string tmp_path = out_q4pack_path + ".tmp";
    auto cleanup_tmp = [&]() {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "Failed creating temp .q4pack file: " + tmp_path;
            return false;
        }

        uint64_t write_pos = 0;
        if (!write_zeros_to_offset(ofs, write_pos, hdr.payload_base_offset, err)) {
            ofs.close(); cleanup_tmp(); return false;
        }

        std::vector<uint8_t> raw_buf;
        std::vector<uint8_t> packed_buf;
        for (uint32_t i = 0; i < n_tensors; ++i) {
            const TensorDesc& td = *q_tensors[i];
            Q4PackTensorEntry& ent = entries[i];
            const Q4PackLayout lay = compute_q4pack_layout(td.type, td.ne[0], td.ne[1], td.ne[2]);

            raw_buf.resize(static_cast<size_t>(td.nbytes));
            if (!read_tensor_bytes(gguf_path, td, raw_buf.data(), err)) {
                ofs.close(); cleanup_tmp(); return false;
            }
            packed_buf.resize(static_cast<size_t>(lay.total_packed_bytes));
            const uint32_t* perm = (has_perm && td.name == "output.weight")
                                       ? opts.output_packed_to_orig.data() : nullptr;

            if (!repack_tensor_to_soa(td.type, raw_buf.data(), packed_buf.data(),
                                      td.ne[0], td.ne[1], td.ne[2], err, perm)) {
                ofs.close(); cleanup_tmp(); return false;
            }
            if (!verify_packed_tensor_0ulp(lay, raw_buf.data(), packed_buf.data(), perm,
                                           opts.verify_roundtrip_memcmp,
                                           opts.verify_dequant_0ulp, err)) {
                err = "[" + td.name + "] " + err;
                ofs.close(); cleanup_tmp(); return false;
            }

            sha256_raw(packed_buf.data(), packed_buf.size(), ent.packed_sha256);

            if (!write_zeros_to_offset(ofs, write_pos, ent.file_offset, err)) {
                ofs.close(); cleanup_tmp(); return false;
            }
            if (!ofs.write(reinterpret_cast<const char*>(packed_buf.data()),
                           static_cast<std::streamsize>(packed_buf.size()))) {
                err = "Failed writing packed tensor: " + td.name;
                ofs.close(); cleanup_tmp(); return false;
            }
            write_pos += packed_buf.size();

            stats_out.n_tensors_packed   += 1;
            stats_out.total_orig_bytes   += lay.orig_total_bytes;
            stats_out.total_packed_bytes += lay.total_packed_bytes;
        }

        const uint64_t final_size = align_up(write_pos, Q4PACK_ALIGN_PAGE);
        if (!write_zeros_to_offset(ofs, write_pos, final_size, err)) {
            ofs.close(); cleanup_tmp(); return false;
        }
        stats_out.output_file_bytes = final_size;

        compute_header_digest(hdr, entries, opts.output_packed_to_orig, orig_to_packed, hdr.header_sha256);

        ofs.seekp(0, std::ios::beg);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.seekp(static_cast<std::streamoff>(hdr.toc_offset), std::ios::beg);
        ofs.write(reinterpret_cast<const char*>(entries.data()),
                  static_cast<std::streamsize>(entries.size() * sizeof(Q4PackTensorEntry)));
        if (has_perm) {
            ofs.seekp(static_cast<std::streamoff>(hdr.perm_offset), std::ios::beg);
            ofs.write(reinterpret_cast<const char*>(opts.output_packed_to_orig.data()),
                      static_cast<std::streamsize>(opts.output_packed_to_orig.size() * sizeof(uint32_t)));
            ofs.write(reinterpret_cast<const char*>(orig_to_packed.data()),
                      static_cast<std::streamsize>(orig_to_packed.size() * sizeof(uint32_t)));
        }
        ofs.flush();
        if (!ofs.good()) {
            err = "Write/flush error finalizing .q4pack";
            ofs.close(); cleanup_tmp(); return false;
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, out_q4pack_path, ec);
    if (ec) {
        std::filesystem::remove(out_q4pack_path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, out_q4pack_path, ec);
        if (ec) {
            cleanup_tmp();
            err = "Failed atomic rename of .q4pack: " + ec.message();
            return false;
        }
    }
    return true;
}

// ============================================================================
// Q4PackReader (SHA-256 Tamper-Rejecting Zero-Copy / Aligned Direct-IO Loader)
// ============================================================================

Q4PackReader::~Q4PackReader() {
    close();
}

void Q4PackReader::close() {
#ifdef _WIN32
    if (win_handle_) {
        CloseHandle(static_cast<HANDLE>(win_handle_));
        win_handle_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    open_          = false;
    use_direct_io_ = false;
    file_size_     = 0;
    path_.clear();
    entries_.clear();
    packed_to_orig_.clear();
    orig_to_packed_.clear();
    std::memset(&header_, 0, sizeof(header_));
}

bool Q4PackReader::read_file_range(uint64_t abs_offset, void* dst, size_t nbytes, std::string& err) const {
    if (nbytes == 0) return true;
    if (abs_offset > file_size_ || nbytes > file_size_ - abs_offset) {
        err = "Q4PACK_ERR_EOF: requested read exceeds file bounds";
        return false;
    }

#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(win_handle_);
    auto* out = static_cast<uint8_t*>(dst);
    if (!use_direct_io_) {
        uint64_t off = abs_offset;
        size_t rem = nbytes;
        while (rem > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 64u * 1024u * 1024u));
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD got = 0;
            if (!ReadFile(h, out, chunk, &got, &ov) || got != chunk) {
                err = "Q4PACK_ERR_IO: Win32 ReadFile failed";
                return false;
            }
            off += chunk;
            out += chunk;
            rem -= chunk;
        }
        return true;
    }

    // Direct-IO path (FILE_FLAG_NO_BUFFERING): requires 4096B aligned offset, size, and buffer!
    const uint64_t aligned_start = abs_offset & ~(Q4PACK_ALIGN_PAGE - 1u);
    const uint64_t aligned_end   = align_up(abs_offset + nbytes, Q4PACK_ALIGN_PAGE);
    const bool dst_aligned = (reinterpret_cast<uintptr_t>(dst) % Q4PACK_ALIGN_PAGE) == 0;
    if (dst_aligned && aligned_start == abs_offset && aligned_end == abs_offset + nbytes && aligned_end <= file_size_) {
        uint64_t off = abs_offset;
        size_t rem = nbytes;
        while (rem > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 32u * 1024u * 1024u));
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD got = 0;
            if (!ReadFile(h, out, chunk, &got, &ov) || got != chunk) {
                err = "Q4PACK_ERR_DIRECT_IO: Win32 aligned ReadFile failed";
                return false;
            }
            off += chunk;
            out += chunk;
            rem -= chunk;
        }
        return true;
    }

    // Bounce via 1 MiB 4096B-aligned chunk buffer
    constexpr size_t BOUNCE_SZ = 1024u * 1024u;
    auto* bounce = static_cast<uint8_t*>(_aligned_malloc(BOUNCE_SZ, Q4PACK_ALIGN_PAGE));
    if (!bounce) {
        err = "Q4PACK_ERR_OOM: _aligned_malloc failed for Direct-IO bounce buffer";
        return false;
    }
    uint64_t file_pos = aligned_start;
    size_t copied = 0;
    while (copied < nbytes) {
        const uint64_t rem_aligned = std::min<uint64_t>(aligned_end - file_pos, BOUNCE_SZ);
        const DWORD to_read = static_cast<DWORD>(std::min<uint64_t>(rem_aligned, file_size_ - file_pos));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(file_pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(file_pos >> 32);
        DWORD got = 0;
        if (!ReadFile(h, bounce, to_read, &got, &ov) || got != to_read) {
            _aligned_free(bounce);
            err = "Q4PACK_ERR_DIRECT_IO: Win32 bounce ReadFile failed";
            return false;
        }
        const uint64_t win_start = std::max(file_pos, abs_offset);
        const uint64_t win_end   = std::min(file_pos + got, abs_offset + nbytes);
        if (win_end > win_start) {
            const size_t take = static_cast<size_t>(win_end - win_start);
            std::memcpy(out + (win_start - abs_offset), bounce + (win_start - file_pos), take);
            copied += take;
        }
        file_pos += got;
    }
    _aligned_free(bounce);
    return true;
#else
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t off = abs_offset;
    size_t rem = nbytes;
    while (rem > 0) {
        const ssize_t got = ::pread(posix_fd_, out, rem, static_cast<off_t>(off));
        if (got <= 0) {
            err = "Q4PACK_ERR_IO: pread failed";
            return false;
        }
        off += static_cast<uint64_t>(got);
        out += static_cast<size_t>(got);
        rem -= static_cast<size_t>(got);
    }
    return true;
#endif
}

bool Q4PackReader::open(const std::string& path,
                        uint64_t expected_gguf_size,
                        const uint8_t* expected_gguf_sha256,
                        std::string& err,
                        bool use_direct_io) {
    close();
    path_          = path;
    use_direct_io_ = use_direct_io;

#ifdef _WIN32
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    const DWORD flags = use_direct_io
                            ? (FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)
                            : FILE_ATTRIBUTE_NORMAL;
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "Failed to open .q4pack file: " + path;
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < static_cast<LONGLONG>(Q4PACK_ALIGN_PAGE)) {
        CloseHandle(h);
        err = "Invalid or truncated .q4pack file: " + path;
        return false;
    }
    win_handle_ = h;
    file_size_  = static_cast<uint64_t>(fsz.QuadPart);
#else
    posix_fd_ = ::open(path.c_str(), O_RDONLY);
    if (posix_fd_ < 0) {
        err = "Failed to open .q4pack file: " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(posix_fd_, &st) != 0 || st.st_size < static_cast<off_t>(Q4PACK_ALIGN_PAGE)) {
        close();
        err = "Invalid or truncated .q4pack file: " + path;
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
#endif

    if (!read_file_range(0, &header_, sizeof(header_), err)) {
        close();
        return false;
    }

    if (header_.magic != Q4PACK_MAGIC) {
        close();
        err = "Q4PACK_ERR_BAD_MAGIC: invalid .q4pack magic";
        return false;
    }
    if (header_.version != Q4PACK_VERSION) {
        close();
        err = "Q4PACK_ERR_BAD_VERSION: unsupported .q4pack version";
        return false;
    }
    if (header_.n_tensors == 0 || header_.n_tensors > 100000u) {
        close();
        err = "Q4PACK_ERR_BAD_HEADER: invalid n_tensors count";
        return false;
    }
    if ((header_.toc_offset % Q4PACK_ALIGN_PAGE) != 0 ||
        (header_.payload_base_offset % Q4PACK_ALIGN_PAGE) != 0) {
        close();
        err = "Q4PACK_ERR_BAD_ALIGN: header offsets not 4096B aligned";
        return false;
    }

    if (expected_gguf_size != 0 && header_.source_gguf_size != expected_gguf_size) {
        close();
        err = "Q4PACK_ERR_SOURCE_MISMATCH: source GGUF size mismatch";
        return false;
    }
    if (expected_gguf_sha256 != nullptr &&
        std::memcmp(header_.source_gguf_sha256, expected_gguf_sha256, 32) != 0) {
        close();
        err = "Q4PACK_ERR_SOURCE_MISMATCH: source GGUF SHA-256 mismatch";
        return false;
    }

    entries_.resize(header_.n_tensors);
    const size_t toc_bytes = entries_.size() * sizeof(Q4PackTensorEntry);
    if (!read_file_range(header_.toc_offset, entries_.data(), toc_bytes, err)) {
        close();
        return false;
    }

    if (header_.flags & Q4PACK_FLAG_OUTPUT_PERMUTED) {
        if (header_.perm_count == 0 || (header_.perm_offset % Q4PACK_ALIGN_PAGE) != 0) {
            close();
            err = "Q4PACK_ERR_BAD_PERM: invalid permutation header metadata";
            return false;
        }
        packed_to_orig_.resize(header_.perm_count);
        orig_to_packed_.resize(header_.perm_count);
        const size_t one_tab = static_cast<size_t>(header_.perm_count) * sizeof(uint32_t);
        if (!read_file_range(header_.perm_offset, packed_to_orig_.data(), one_tab, err) ||
            !read_file_range(header_.perm_offset + one_tab, orig_to_packed_.data(), one_tab, err)) {
            close();
            return false;
        }
    }

    // Strict cryptographic header/TOC/perm tamper check!
    uint8_t calc_hdr_sha[32] = {};
    compute_header_digest(header_, entries_, packed_to_orig_, orig_to_packed_, calc_hdr_sha);
    if (std::memcmp(calc_hdr_sha, header_.header_sha256, 32) != 0) {
        close();
        err = "Q4PACK_ERR_TAMPERED_HEADER: header/TOC/permutation SHA-256 mismatch";
        return false;
    }

    if (!packed_to_orig_.empty()) {
        if (!verify_permutation_bijection(packed_to_orig_.data(), orig_to_packed_.data(),
                                          packed_to_orig_.size(), err)) {
            close();
            err = "Q4PACK_ERR_TAMPERED_PERM: " + err;
            return false;
        }
    }

    // Validate every TOC entry geometry & file bounds
    for (const auto& ent : entries_) {
        if ((ent.file_offset % Q4PACK_ALIGN_PAGE) != 0 ||
            (ent.packed_bytes % Q4PACK_ALIGN_STRIP) != 0 ||
            (ent.expert_stride_bytes % Q4PACK_ALIGN_STRIP) != 0) {
            close();
            err = "Q4PACK_ERR_BAD_ENTRY_ALIGN: misaligned TOC entry";
            return false;
        }
        if (ent.file_offset < header_.payload_base_offset ||
            ent.file_offset > file_size_ ||
            ent.packed_bytes > file_size_ - ent.file_offset) {
            close();
            err = "Q4PACK_ERR_BAD_ENTRY_BOUNDS: TOC entry exceeds file size";
            return false;
        }
    }

    open_ = true;
    return true;
}

const Q4PackTensorEntry* Q4PackReader::find_tensor(const std::string& name) const noexcept {
    for (const auto& ent : entries_) {
        if (std::strncmp(ent.name, name.c_str(), sizeof(ent.name)) == 0) {
            return &ent;
        }
    }
    return nullptr;
}

bool Q4PackReader::read_tensor_payload(const Q4PackTensorEntry& entry, void* dst,
                                       bool verify_sha256, std::string& err) const {
    if (!open_ || !dst) {
        err = "Q4PackReader not open or null dst";
        return false;
    }
    if (!read_file_range(entry.file_offset, dst, static_cast<size_t>(entry.packed_bytes), err)) {
        return false;
    }
    if (verify_sha256) {
        uint8_t calc[32] = {};
        sha256_raw(dst, static_cast<size_t>(entry.packed_bytes), calc);
        if (std::memcmp(calc, entry.packed_sha256, 32) != 0) {
            err = std::string("Q4PACK_ERR_TAMPERED_PAYLOAD: SHA-256 mismatch for tensor ") + entry.name;
            return false;
        }
    }
    return true;
}

bool Q4PackReader::read_expert_payload(const Q4PackTensorEntry& entry, uint32_t expert_idx,
                                       void* dst, std::string& err) const {
    if (!open_ || !dst) {
        err = "Q4PackReader not open or null dst";
        return false;
    }
    if (static_cast<int64_t>(expert_idx) >= entry.ne2) {
        err = "Expert index out of range";
        return false;
    }
    const uint64_t abs_off = entry.file_offset + static_cast<uint64_t>(expert_idx) * entry.expert_stride_bytes;
    return read_file_range(abs_off, dst, static_cast<size_t>(entry.expert_stride_bytes), err);
}

} // namespace qwen4
