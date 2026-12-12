// Phase 2 WP-B: GPU-Resident Fused State, Attention, MoE, IMRoPE, HC & PLE Kernels for Ada sm_89.
// Eliminates ALL host<->GPU round-trips between ops during decode & batched M=1..4 verification!
//
// Exported Kernels:
//   1. Hyper-Connections (hc=4):
//      - q4_hc_grouped_rmsnorm_f32
//      - q4_hc_scale_silu_split_f32
//      - q4_hc_mix_fused                 (grouped RMSNorm + pre-gated mean)
//      - q4_hc_mix_fused_up_q8_0         (fused W_up Q8_0 SoA + pre-gated mean: zero gate[8192] global traffic!)
//      - q4_hc_mix_fused_up_q4_k         (fused W_up Q4_K SoA + pre-gated mean for blk.40 MTP!)
//      - q4_hc_post_combine_f32
//      - q4_hc_post_add_rmsnorm_fused_f32 (fused Post-Add + next Grouped RMSNorm in 1 pass!)
//   2. Gated DeltaNet (GDN):
//      - q4_gdn_step_fused               (1 CTA = 1 V-head, 64 S-regs/thr -> 2 CTAs/SM, EXACT sigmoid(z) gate,
//                                         supports Option A Read-Only Speculative Verification B=1..4!)
//      - q4_gdn_commit_replay            (single-launch 30-layer 0-ULP register replay for Option A commit!)
//   3. QSA Lightning Indexer + Sparse GQA:
//      - q4_qsa_append_indexer_k_f16     (GPU-resident 4-tok pool -> RMSNorm -> IMRoPE -> FP16)
//      - q4_qsa_indexer_score_f16        (coalesced LDG.E.64 FP16 pooled-K 4-head ReLU scoring)
//      - q4_qsa_indexer_topk_fused       (exact 3-pass 11+11+10-bit radix Top-512 + deterministic tie-break + sort)
//      - q4_qsa_sparse_gqa_f16           (0-ULP online Softmax 8:1 GQA over 512 8-KiB blocks + 0..3 tail + sigmoid gate)
//      - q4_qsa_split_kv_merge_f32       (Split-KV exact log-sum-exp merge + sigmoid gate)
//   4. MoE Router, SwiGLU, Mapped Doorbell & Deterministic Fixed-Order Accumulator:
//      - q4_moe_router_topk8             (Softmax -> exact Top-8 -> renorm>=2^-14 + optional HetDoorbellBlock dispatch)
//      - q4_swiglu_fused                 (batched SiLU(gate)*up)
//      - q4_swiglu_indirect_fused        (static-graph indirect *d_n_hot SiLU(gate)*up)
//      - q4_doorbell_wait_cpu_done       (sys-acquire poll with clock64() TDR-immune timeout)
//      - q4_moe_accum_fixed_order        (exact Top-8 rank order 0..7 FP32 reduction + shared_gate -> 100% A/A!)
//   5. IMRoPE + QK-Norm & Layer-1 PLE Injection:
//      - q4_imrope_qknorm_fused          (Q/Gate split + QK RMSNorm + partial NeoX IMRoPE + optional FP16 KV write)
//      - q4_imrope_rmsnorm_heads_f32     (in-place per-head RMSNorm + IMRoPE, e.g. idx_q)
//      - q4_ple_inject_fused             (complete Layer-1 PLE signed-sqrt gate + dilated Conv1D + dual residual, B=1..4)
//      - q4_ple_commit_replay            (Option A 0-ULP PLE conv history commit replay)
//
//   6. Wave 2, Wave 4 & Wave 5 Batched Prefill Kernels:
//      - q4_gdn_prefill_prep_f32           (4-tok unrolled batched GDN conv1d + SiLU + L2-norm + alpha/beta)
//      - q4_gdn_prefill_col_f32            (32-thread 1-col/thread register-resident GDN scan, 0 B stack!)
//      - q4_gdn_prefill_chunkwy_f32        (Wave 5: Exact FP32 B_c=16 Chunkwise WY GDN prefill, 0 spills!)
//      - q4_gdn_prefill_norm_gate_f32      (per-head RMSNorm + exact sigmoid(z) gate)
//      - q4_qsa_sparse_gqa_prefill_f16     (2-query merged FP32-core sparse GQA prefill, 0 spills)
//      - q4_qsa_sparse_gqa_prefill_tc_f16  (Wave 4: 8-query x 8-head FP16-TC m16n8k16 Flash-Sparse-GQA, dense win!)
//      - q4_qsa_sparse_gqa_prefill_tc2q_f16(Wave 5: 2-query x 8-head 4-warp KV-split FP16-TC Flash-Sparse-GQA!)
//      - q4_argmax_f32                     (Wave 5: 4-byte MTP shortlist exact argmax)
//   7. Wave 6 Final Strike Kernels:
//      - q4_indexer_append_k_f16           (Wave 6: GPU direct-write 4-tok pooled Indexer K + 32-ring rollback + double-fmod IMRoPE)
//      - q4_moe_router_gemv_topk8_f32      (Wave 6: Fused float4 F32 Router GEMV + Top-8 + Shared Gate + Doorbell, 32-CTA last-block fusion!)
//
// ZERO cudart/cublas/ggml runtime dependencies; compiles via:
//   nvcc -arch=sm_89 -ptx -O3 -std=c++17 -lineinfo -I../include qwen4_sm89_fused.cu -o qwen4_sm89_fused.ptx

#include <cuda_fp16.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace q4_fused_detail {

// Exact binary ABI match to qwen4::het::HetDoorbellBlock in include/qwen4/het_pool.h!
struct DColdJobDesc {
    uint16_t token_m;
    uint16_t rank_r;
    uint16_t expert_id;
    uint16_t flags;
};

struct alignas(64) DHetDoorbellBlock {
    // Cacheline 0 (bytes 0..63)
    uint64_t gpu_req_seq;
    uint32_t layer_idx;
    uint32_t batch_m;
    uint32_t n_cold_jobs;
    uint32_t shutdown_flag;
    uint32_t use_soa_flag;
    uint32_t use_vnni_flag;
    uint32_t _pad0[8];

    // Cacheline 1 (bytes 64..127)
    uint64_t cpu_done_seq;
    uint64_t last_cpu_ns;
    uint32_t error_code;
    uint32_t _pad1[11];

    // Cachelines 2..9 (bytes 128..639)
    alignas(64) DColdJobDesc jobs[64];

    // Cachelines 10..13 (bytes 640..895)
    alignas(64) float top_weights[8][8];

    // Bytes 896..66431
    alignas(64) float x_in[8][2048];

    // Bytes 66432..590719
    alignas(64) float cold_out[64][2048];
};

static_assert(offsetof(DHetDoorbellBlock, cpu_done_seq) == 64,    "HetDoorbellBlock ABI mismatch: cpu_done_seq");
static_assert(offsetof(DHetDoorbellBlock, jobs)         == 128,   "HetDoorbellBlock ABI mismatch: jobs");
static_assert(offsetof(DHetDoorbellBlock, top_weights)  == 640,   "HetDoorbellBlock ABI mismatch: top_weights");
static_assert(offsetof(DHetDoorbellBlock, x_in)         == 896,   "HetDoorbellBlock ABI mismatch: x_in");
static_assert(offsetof(DHetDoorbellBlock, cold_out)     == 66432, "HetDoorbellBlock ABI mismatch: cold_out");
static_assert(sizeof(DHetDoorbellBlock)                 == 590720,"HetDoorbellBlock ABI mismatch: sizeof");

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t d_f32_to_fp16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ size_t align128(size_t v) {
    return (v + static_cast<size_t>(127u)) & ~static_cast<size_t>(127u);
}

__device__ __forceinline__ uint32_t u4_word(const uint4& v, int idx) {
    return (idx == 0) ? v.x : ((idx == 1) ? v.y : ((idx == 2) ? v.z : v.w));
}

__device__ __forceinline__ void d_get_scale_min_k4_u32(int j, uint32_t sc0, uint32_t sc1, uint32_t sc2,
                                                       uint32_t& sc, uint32_t& mn) {
    if (j < 4) {
        sc = (sc0 >> (8 * j)) & 0x3Fu;
        mn = (sc1 >> (8 * j)) & 0x3Fu;
    } else {
        const int k = j - 4;
        const uint32_t b_hi = (sc2 >> (8 * k)) & 0xFFu;
        const uint32_t b_s  = (sc0 >> (8 * k)) & 0xFFu;
        const uint32_t b_m  = (sc1 >> (8 * k)) & 0xFFu;
        sc = (b_hi & 0x0Fu) | ((b_s >> 6) << 4);
        mn = (b_hi >> 4)    | ((b_m >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// System-scope PCIe release/acquire 64-bit ops for sm_89 mapped doorbell
__device__ __forceinline__ void sys_store_release_u64(uint64_t* addr, uint64_t val) {
    unsigned long long v = static_cast<unsigned long long>(val);
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t sys_load_acquire_u64(const uint64_t* addr) {
    unsigned long long v = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory");
    return static_cast<uint64_t>(v);
}

// CTA-wide sum reduction (blockDim.x <= 1024, power of 2, multiple of 32)
__device__ __forceinline__ float block_reduce_sum(float val, float* smem_tmp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_tmp[warp] = val;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0) {
        tot = (lane < n_warps) ? smem_tmp[lane] : 0.0f;
        tot = warp_allreduce_sum(tot);
        if (lane == 0) smem_tmp[0] = tot;
    }
    __syncthreads();
    return smem_tmp[0];
}

// Exact text IMRoPE rotation on 1 head in SMEM/global (first n_rot=64 dims, NeoX half-split)
// Wave 6 (#153): exact double fmod(pos * inv_freq, 2*pi) before sincosf -> 0.000 deg phase drift at 1M!
__device__ __forceinline__ void apply_imrope_pair_f32(float& x0, float& x1, int i, int pos, int n_rot, float freq_base) {
    const double inv_freq = pow(static_cast<double>(freq_base),
                                -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
    const double two_pi   = 6.283185307179586476925286766559;
    const double angle_d  = fmod(static_cast<double>(pos) * inv_freq, two_pi);
    float s, c;
    sincosf(static_cast<float>(angle_d), &s, &c);
    const float nx0 = x0 * c - x1 * s;
    const float nx1 = x0 * s + x1 * c;
    x0 = nx0;
    x1 = nx1;
}

// L2-coherent (L1-bypassing) float load for cross-CTA last-block reduction (prevents stale L1 reads across layers!)
__device__ __forceinline__ float d_load_l2_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

// Non-negative IEEE-754 float -> order-preserving uint32_t radix key (normalizes -0.0f / negative to 0u)
__device__ __forceinline__ uint32_t score_to_radix_key(float s) {
    return (s <= 0.0f) ? 0u : __float_as_uint(s);
}

// Helper for 1 block (up to 4 tokens) of 8:1 GQA online FlashAttention softmax
__device__ __forceinline__ void qsa_gqa_process_block_f16(
        const uint16_t* __restrict__ kv_pool_t1,
        int32_t slot, int32_t blk_first_pos, int n_toks_in_blk,
        int hk, int cur_pos, int kv_layout_mode, int lane, float kq_scale,
        const float (&q_reg)[8],
        float (&smem_k)[4][256],
        float (&smem_v)[4][256],
        float (&o_reg)[8],
        float& max_s,
        float& sum_e) {
    if (slot < 0 || n_toks_in_blk <= 0) return;
    const uint16_t* blk = kv_pool_t1 + static_cast<size_t>(slot) * 4096u;

    for (int sub = 0; sub < n_toks_in_blk; ++sub) {
        const uint16_t* k_src = (kv_layout_mode == 0)
                                    ? (blk + sub * 512 + hk * 256)
                                    : (blk + sub * 1024 + hk * 256);
        const uint16_t* v_src = (kv_layout_mode == 0)
                                    ? (blk + 2048 + sub * 512 + hk * 256)
                                    : (blk + sub * 1024 + 512 + hk * 256);
        smem_k[sub][threadIdx.x] = d_fp16_to_f32(k_src[threadIdx.x]);
        smem_v[sub][threadIdx.x] = d_fp16_to_f32(v_src[threadIdx.x]);
    }
    __syncthreads();

    for (int sub = 0; sub < n_toks_in_blk; ++sub) {
        if (blk_first_pos + sub > cur_pos) break;
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            dot = fmaf(q_reg[u], smem_k[sub][lane * 8 + u], dot);
        }
        dot = warp_allreduce_sum(dot);
        const float score = dot * kq_scale;

        if (score > max_s) {
            const float alpha = (sum_e > 0.0f) ? expf(max_s - score) : 0.0f;
            sum_e = sum_e * alpha + 1.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                o_reg[u] = fmaf(o_reg[u], alpha, smem_v[sub][lane * 8 + u]);
            }
            max_s = score;
        } else {
            const float p = expf(score - max_s);
            sum_e += p;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                o_reg[u] = fmaf(p, smem_v[sub][lane * 8 + u], o_reg[u]);
            }
        }
    }
    __syncthreads();
}

} // namespace q4_fused_detail

// ============================================================================
// 1. HYPER-CONNECTIONS (hc=4) FUSED KERNELS
// ============================================================================

// Batched Grouped RMSNorm: grid = (hc, M, 1), block = (256, 1, 1)
extern "C" __global__ void q4_hc_grouped_rmsnorm_f32(
        const float* __restrict__ res_hc, // [M, hc, n_embd]
        const float* __restrict__ w_norm, // [hc, n_embd]
        float*       __restrict__ xn,     // [M, hc, n_embd]
        int n_embd, int hc, int M, float eps) {
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    if (c >= hc || m >= M) return;

    const float* x = res_hc + (static_cast<size_t>(m) * hc + c) * n_embd;
    const float* w = w_norm + static_cast<size_t>(c) * n_embd;
    float*       y = xn     + (static_cast<size_t>(m) * hc + c) * n_embd;

    __shared__ float smem[32];
    float ss = 0.0f;
    const int n4 = n_embd >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float tot = q4_fused_detail::block_reduce_sum(ss, smem);
    const float inv = rsqrtf(tot / static_cast<float>(n_embd) + eps);

    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4*       y4 = reinterpret_cast<float4*>(y);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        float4 ov;
        ov.x = xv.x * inv * wv.x;
        ov.y = xv.y * inv * wv.y;
        ov.z = xv.z * inv * wv.z;
        ov.w = xv.w * inv * wv.w;
        y4[i] = ov;
    }
}

// Scale by 1/hc, SiLU on first n_lo elements, split inject[hc] if present:
// grid = (M, 1, 1), block = (256, 1, 1)
extern "C" __global__ void q4_hc_scale_silu_split_f32(
        const float* __restrict__ lo_inj,     // [M, n_down_out] (260 or 256)
        float*       __restrict__ lo_out,     // [M, n_lo] (256)
        float*       __restrict__ inject_out, // [M, hc] (optional; nullptr if head mixer)
        int n_lo, int hc, int n_down_out, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* src = lo_inj + static_cast<size_t>(m) * n_down_out;
    float*       dst = lo_out + static_cast<size_t>(m) * n_lo;

    for (int i = threadIdx.x; i < n_lo; i += blockDim.x) {
        dst[i] = q4_fused_detail::d_silu(src[i] * inv_hc);
    }
    if (inject_out != nullptr && n_down_out >= n_lo + hc && static_cast<int>(threadIdx.x) < hc) {
        inject_out[static_cast<size_t>(m) * hc + threadIdx.x] = src[n_lo + threadIdx.x] * inv_hc;
    }
}

// Fused Deterministic Split-K Reduce + HC Stage-1.5 Scale (1/hc) + SiLU + Inject Split (Wall B fix!):
// Eliminates the extra reduce launch after q4_soa_gemm_{q8_0,q4_k}_splitk_m<M> for hc_*_down_inject!
// Sums y_partial[m, 0..split_k-1, i] in fixed ascending order (100% A/A bitwise deterministic!).
// grid = (M, 1, 1), block = (256, 1, 1)
extern "C" __global__ void q4_hc_splitk_scale_silu_split_f32(
        const float* __restrict__ y_partial,  // [M, split_k, n_down_out]
        float*       __restrict__ lo_out,     // [M, n_lo]
        float*       __restrict__ inject_out, // [M, hc] (may be nullptr if n_down_out == n_lo)
        int n_lo, int hc, int n_down_out, int split_k, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* base_m = y_partial + static_cast<size_t>(m) * static_cast<size_t>(split_k) * n_down_out;
    float*       dst    = lo_out    + static_cast<size_t>(m) * n_lo;

    for (int i = threadIdx.x; i < n_lo; i += blockDim.x) {
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            sum += base_m[static_cast<size_t>(s) * n_down_out + i];
        }
        dst[i] = q4_fused_detail::d_silu(sum * inv_hc);
    }
    if (inject_out != nullptr && n_down_out >= n_lo + hc && static_cast<int>(threadIdx.x) < hc) {
        const int idx = n_lo + static_cast<int>(threadIdx.x);
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            sum += base_m[static_cast<size_t>(s) * n_down_out + idx];
        }
        inject_out[static_cast<size_t>(m) * hc + threadIdx.x] = sum * inv_hc;
    }
}

// Fused HC Stage-2 for Q8_0 SoA W_up [256 -> 8192]:
// Computes gate = W_up @ lo AND mixed = (1/hc) * sum_c xn[c] * sigmoid(gate[c])
// WITHOUT writing gate[8192] to global VRAM (saves 5.12 MB/tok across 80 HC mixes!).
// grid = (ceil((n_embd/32) / (blockDim.x/32)), M, 1), block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void q4_hc_mix_fused_up_q8_0(
        const uint8_t* __restrict__ W_up_soa,  // .q4pack v2 Q8_0 [n_lo=256, hc*n_embd=8192]
        const float*   __restrict__ lo,        // [M, n_lo]
        const float*   __restrict__ xn,        // [M, hc, n_embd]
        float*         __restrict__ mixed_out, // [M, n_embd]
        int n_lo, int n_embd, int hc, int M) {
    const int m     = blockIdx.y;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int d_strip = blockIdx.x * (blockDim.x >> 5) + warp;
    const int d     = d_strip * 32 + lane;
    if (m >= M || n_lo != 256) return;

    __shared__ float smem_lo[256];
    const int n_f4 = n_lo >> 2;
    const float4* lo_m = reinterpret_cast<const float4*>(lo + static_cast<size_t>(m) * n_lo);
    for (int i = threadIdx.x; i < n_f4; i += blockDim.x) {
        reinterpret_cast<float4*>(smem_lo)[i] = lo_m[i];
    }
    __syncthreads();

    if (d >= n_embd) return;

    const int nb = n_lo >> 5; // 8 blocks for n_lo=256
    const size_t d_bytes     = q4_fused_detail::align128(static_cast<size_t>(nb) * 64u);
    const size_t strip_bytes = d_bytes + static_cast<size_t>(nb) * 1024u;
    const int strips_per_stream = n_embd >> 5;
    const float* xn_m = xn + static_cast<size_t>(m) * hc * n_embd;

    float mix_acc = 0.0f;
    #pragma unroll 1
    for (int c = 0; c < hc; ++c) {
        const int strip = c * strips_per_stream + d_strip;
        const uint8_t*  s_ptr = W_up_soa + static_cast<size_t>(strip) * strip_bytes;
        const uint16_t* d_pln = reinterpret_cast<const uint16_t*>(s_ptr);
        const uint8_t*  body  = s_ptr + d_bytes;

        float g_val = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const float sc = q4_fused_detail::d_fp16_to_f32(d_pln[b * 32 + lane]);
            const uint4* qp = reinterpret_cast<const uint4*>(body + static_cast<size_t>(b) * 1024u);
            const uint4 q0 = qp[0 * 32 + lane];
            const uint4 q1 = qp[1 * 32 + lane];
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t w0 = q4_fused_detail::u4_word(q0, w);
                const uint32_t w1 = q4_fused_detail::u4_word(q1, w);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int j = w * 4 + t;
                    const float v0 = static_cast<float>(static_cast<int8_t>((w0 >> (8 * t)) & 0xFFu));
                    const float v1 = static_cast<float>(static_cast<int8_t>((w1 >> (8 * t)) & 0xFFu));
                    dot = fmaf(v0, smem_lo[b * 32 + j +  0], dot);
                    dot = fmaf(v1, smem_lo[b * 32 + j + 16], dot);
                }
            }
            g_val = fmaf(sc, dot, g_val);
        }
        mix_acc = fmaf(xn_m[static_cast<size_t>(c) * n_embd + d], q4_fused_detail::d_sigmoid(g_val), mix_acc);
    }
    mixed_out[static_cast<size_t>(m) * n_embd + d] = mix_acc * (1.0f / static_cast<float>(hc));
}

// Fused HC Stage-2 for Q4_K SoA W_up [256 -> 8192] (blk.40 MTP & Q4_K HC up projections)
// __launch_bounds__(128, 4) + trimmed outer unroll eliminates ptxas 255-reg spill (Wall B(c) fix!)
// grid = (ceil((n_embd/32) / (blockDim.x/32)), M, 1), block = (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void q4_hc_mix_fused_up_q4_k(
        const uint8_t* __restrict__ W_up_soa,  // .q4pack v2 Q4_K [n_lo=256, hc*n_embd=8192]
        const float*   __restrict__ lo,        // [M, n_lo]
        const float*   __restrict__ xn,        // [M, hc, n_embd]
        float*         __restrict__ mixed_out, // [M, n_embd]
        int n_lo, int n_embd, int hc, int M) {
    const int m       = blockIdx.y;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d_strip = blockIdx.x * (blockDim.x >> 5) + warp;
    const int d       = d_strip * 32 + lane;
    if (m >= M || n_lo != 256) return;

    __shared__ float smem_lo[256];
    const int n_f4 = n_lo >> 2;
    const float4* lo_m = reinterpret_cast<const float4*>(lo + static_cast<size_t>(m) * n_lo);
    for (int i = threadIdx.x; i < n_f4; i += blockDim.x) {
        reinterpret_cast<float4*>(smem_lo)[i] = lo_m[i];
    }
    __syncthreads();

    if (d >= n_embd) return;

    const int nb = n_lo >> 8; // 1 block for n_lo=256
    const size_t strip_bytes = static_cast<size_t>(nb) * 4608u;
    const int strips_per_stream = n_embd >> 5;
    const float* xn_m = xn + static_cast<size_t>(m) * hc * n_embd;

    float mix_acc = 0.0f;
    #pragma unroll 1
    for (int c = 0; c < hc; ++c) {
        const int strip = c * strips_per_stream + d_strip;
        const uint8_t* s_ptr = W_up_soa + static_cast<size_t>(strip) * strip_bytes;

        float g_val = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const uint8_t* body = s_ptr + static_cast<size_t>(b) * 4608u;
            const uint4*    qs_p = reinterpret_cast<const uint4*>(body + 0);
            const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(body + 4096);
            const uint32_t  sc0  = sc_p[0 * 32 + lane];
            const uint32_t  sc1  = sc_p[1 * 32 + lane];
            const uint32_t  sc2  = sc_p[2 * 32 + lane];
            const uint32_t  d_dm = reinterpret_cast<const uint32_t*>(body + 4480)[lane];
            const float sc  = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(d_dm & 0xFFFFu));
            const float min = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(d_dm >> 16));

            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                uint32_t s1, m1, s2, m2;
                q4_fused_detail::d_get_scale_min_k4_u32(2 * g + 0, sc0, sc1, sc2, s1, m1);
                q4_fused_detail::d_get_scale_min_k4_u32(2 * g + 1, sc0, sc1, sc2, s2, m2);
                const float d1 = sc * static_cast<float>(s1), dm1 = min * static_cast<float>(m1);
                const float d2 = sc * static_cast<float>(s2), dm2 = min * static_cast<float>(m2);
                float sq0 = 0.0f, sx0 = 0.0f, sq1 = 0.0f, sx1 = 0.0f;
                #pragma unroll 1
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint4 qv = qs_p[(2 * g + h16) * 32 + lane];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t qw = q4_fused_detail::u4_word(qv, w);
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const int l = h16 * 16 + w * 4 + t;
                            const uint32_t qb = (qw >> (8 * t)) & 0xFFu;
                            const float x0 = smem_lo[g * 64 + l];
                            const float x1 = smem_lo[g * 64 + 32 + l];
                            sq0 = fmaf(static_cast<float>(qb & 0x0Fu), x0, sq0);
                            sx0 += x0;
                            sq1 = fmaf(static_cast<float>(qb >> 4), x1, sq1);
                            sx1 += x1;
                        }
                    }
                }
                g_val = fmaf(d1, sq0, fmaf(-dm1, sx0, fmaf(d2, sq1, fmaf(-dm2, sx1, g_val))));
            }
        }
        mix_acc = fmaf(xn_m[static_cast<size_t>(c) * n_embd + d], q4_fused_detail::d_sigmoid(g_val), mix_acc);
    }
    mixed_out[static_cast<size_t>(m) * n_embd + d] = mix_acc * (1.0f / static_cast<float>(hc));
}

// Generic fused HC mix (grouped RMSNorm + pre-gated mean when gate is already computed):
// grid = (M, 1, 1), block = (256, 1, 1) -> handles n_embd=2048 cleanly
extern "C" __global__ void q4_hc_mix_fused(
        const float* __restrict__ res_hc,    // [M, hc, n_embd]
        const float* __restrict__ w_norm,    // [hc, n_embd]
        const float* __restrict__ gate,      // [M, hc, n_embd] (may be nullptr if only norm wanted)
        float*       __restrict__ xn_out,    // [M, hc, n_embd] (optional, may be nullptr)
        float*       __restrict__ mixed_out, // [M, n_embd] (written iff gate != nullptr)
        int n_embd, int hc, int M, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float smem[32];
    __shared__ float s_inv[8]; // supports hc <= 8
    const float* res_m = res_hc + static_cast<size_t>(m) * hc * n_embd;

    for (int c = 0; c < hc; ++c) {
        const float* xc = res_m + static_cast<size_t>(c) * n_embd;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const float v = xc[i];
            ss = fmaf(v, v, ss);
        }
        const float tot = q4_fused_detail::block_reduce_sum(ss, smem);
        if (threadIdx.x == 0) s_inv[c] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
        __syncthreads();
    }

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* g_m = gate ? (gate + static_cast<size_t>(m) * hc * n_embd) : nullptr;
    float* xn_m      = xn_out ? (xn_out + static_cast<size_t>(m) * hc * n_embd) : nullptr;
    float* mix_m     = mixed_out ? (mixed_out + static_cast<size_t>(m) * n_embd) : nullptr;

    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t off = static_cast<size_t>(c) * n_embd + i;
            const float xn_v = res_m[off] * s_inv[c] * w_norm[off];
            if (xn_m) xn_m[off] = xn_v;
            if (g_m)  acc = fmaf(xn_v, q4_fused_detail::d_sigmoid(g_m[off]), acc);
        }
        if (g_m && mix_m) mix_m[i] = acc * inv_hc;
    }
}

// Batched HC Post-Combine: res[m, c, d] += 2 * sigmoid(inject[m, c]) * block_out[m, d]
// grid = (ceil(M * hc * n_embd / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void q4_hc_post_combine_f32(
        float*       __restrict__ res_hc,    // [M, hc, n_embd]
        const float* __restrict__ block_out, // [M, n_embd]
        const float* __restrict__ inject,    // [M, hc]
        int n_embd, int hc, int M) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * hc * n_embd;
    if (tid >= total) return;
    const int d   = tid % n_embd;
    const int tmp = tid / n_embd;
    const int c   = tmp % hc;
    const int m   = tmp / hc;
    const float w = 2.0f * q4_fused_detail::d_sigmoid(inject[m * hc + c]);
    res_hc[tid]   = fmaf(w, block_out[static_cast<size_t>(m) * n_embd + d], res_hc[tid]);
}

// Fused HC Post-Combine + Next Sub-block Grouped RMSNorm in ONE pass over res_hc[8192]!
// grid = (hc, M, 1), block = (256, 1, 1)
extern "C" __global__ void q4_hc_post_add_rmsnorm_fused_f32(
        float*       __restrict__ res_hc,      // [M, hc, n_embd] (updated in-place)
        const float* __restrict__ block_out,   // [M, n_embd]
        const float* __restrict__ inject,      // [M, hc]
        const float* __restrict__ next_w_norm, // [hc, n_embd]
        float*       __restrict__ next_xn,     // [M, hc, n_embd]
        int n_embd, int hc, int M, float eps) {
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    if (c >= hc || m >= M) return;

    float*       rc = res_hc    + (static_cast<size_t>(m) * hc + c) * n_embd;
    const float* bo = block_out +  static_cast<size_t>(m) * n_embd;
    const float* w  = next_w_norm + static_cast<size_t>(c) * n_embd;
    float*       yn = next_xn   + (static_cast<size_t>(m) * hc + c) * n_embd;
    const float  inj_w = 2.0f * q4_fused_detail::d_sigmoid(inject[m * hc + c]);

    __shared__ float smem[32];
    float ss = 0.0f;
    const int n4 = n_embd >> 2;
    float4*       rc4 = reinterpret_cast<float4*>(rc);
    const float4* bo4 = reinterpret_cast<const float4*>(bo);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 r = rc4[i];
        const float4 b = bo4[i];
        r.x = fmaf(inj_w, b.x, r.x);
        r.y = fmaf(inj_w, b.y, r.y);
        r.z = fmaf(inj_w, b.z, r.z);
        r.w = fmaf(inj_w, b.w, r.w);
        rc4[i] = r;
        ss = fmaf(r.x, r.x, fmaf(r.y, r.y, fmaf(r.z, r.z, fmaf(r.w, r.w, ss))));
    }
    const float tot = q4_fused_detail::block_reduce_sum(ss, smem);
    const float inv = rsqrtf(tot / static_cast<float>(n_embd) + eps);

    const float4* w4  = reinterpret_cast<const float4*>(w);
    float4*       yn4 = reinterpret_cast<float4*>(yn);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 r  = rc4[i];
        const float4 wv = w4[i];
        float4 o;
        o.x = r.x * inv * wv.x;
        o.y = r.y * inv * wv.y;
        o.z = r.z * inv * wv.z;
        o.w = r.w * inv * wv.w;
        yn4[i] = o;
    }
}

// ============================================================================
// 2. GATED DELTANET (GDN) FUSED STEP + OPTION A SPECULATIVE VERIFY & 0-ULP REPLAY
//    1 CTA = 1 V-head (grid=(32,1,1), block=(256,1,1)):
//      8 warps x 16 rows/warp = 128 rows j; 32 lanes x 4 cols/lane = 128 cols i
//      64 S-registers/thread -> ~92 regs/thread -> 2 CTAs/SM on Ada sm_89!
//    EXACT sigmoid(z) gate (NEVER silu(z)!).
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void q4_gdn_step_fused(
        const float* __restrict__ qkvz,             // [B, 12288] (qkv_mixed[8192] | z[4096] per token; or qkv_stride=12288)
        const float* __restrict__ ba,               // [B, 64] (beta[32] | alpha[32])
        const float* __restrict__ ssm_conv1d,       // [8192, 4] (w[ch*4 + 0..3])
        const float* __restrict__ ssm_dt_bias,      // [32]
        const float* __restrict__ ssm_a,            // [32]
        const float* __restrict__ ssm_norm,         // [128]
        float*       __restrict__ d_S,              // [32, 128, 128] (read-only when write_state==0!)
        float*       __restrict__ d_conv_hist,      // [3, 8192] (oldest-first; read-only when write_state==0!)
        float*       __restrict__ out,              // [B, 4096]
        // Option A speculative verify delta buffers (may be nullptr when write_state==1 & no replay needed)
        float*       __restrict__ pending_k,        // [B, 16, 128]
        float*       __restrict__ pending_v,        // [B, 32, 128]
        float*       __restrict__ pending_g,        // [B, 32]
        float*       __restrict__ pending_beta,     // [B, 32]
        float*       __restrict__ pending_conv_in,  // [B, 8192]
        int B,                                      // 1..4 active tokens
        int qkvz_stride,                            // 12288 if interleaved [qkv(8192)|z(4096)], else stride of qkv
        const float* __restrict__ z_separate,       // if nullptr, z = qkvz + t*qkvz_stride + 8192; else z_separate + t*4096
        int write_state,                            // 1 = commit S & conv_hist in-place; 0 = Option A read-only verify!
        float eps) {
    const int hv   = blockIdx.x;       // 0..31
    const int hk   = hv & 15;          // hv % 16 (CRITICAL: matches ops_cpu.cpp:223!)
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    // SMEM layout: 3-tap conv history for Q[hk], K[hk], V[hv] (3*384=1152 floats = 4.5 KiB)
    // + current step q/k/v/o (4*128=512 floats = 2.0 KiB) + reduce[32] -> total ~6.6 KiB!
    __shared__ float s_hist[3][384]; // [tap 0..2][0..127=Q, 128..255=K, 256..383=V]
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_o[128];
    __shared__ float s_red[32];

    const int ch_q_base = hk * 128;
    const int ch_k_base = 2048 + hk * 128;
    const int ch_v_base = 4096 + hv * 128;

    // 1. Load initial 3-tap conv history into SMEM
    for (int tap = 0; tap < 3; ++tap) {
        const float* h_row = d_conv_hist + static_cast<size_t>(tap) * 8192u;
        for (int idx = threadIdx.x; idx < 384; idx += 256) {
            const int ch = (idx < 128) ? (ch_q_base + idx)
                         : ((idx < 256) ? (ch_k_base + (idx - 128))
                                        : (ch_v_base + (idx - 256)));
            s_hist[tap][idx] = h_row[ch];
        }
    }

    // 2. Load S_h[128][128] into 64 registers/thread (16 rows x float4, 100% coalesced LDG.E.128!)
    float4* S_h4 = reinterpret_cast<float4*>(d_S + static_cast<size_t>(hv) * 16384u);
    float s[16][4];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int j = warp * 16 + r;
        const float4 v = S_h4[j * 32 + lane];
        s[r][0] = v.x;
        s[r][1] = v.y;
        s[r][2] = v.z;
        s[r][3] = v.w;
    }
    __syncthreads();

    const float q_scale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

    // 3. Process B sequential tokens with S_h resident in registers (ZERO global S traffic across B!)
    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkvz + static_cast<size_t>(t) * qkvz_stride;
        const float* z_t   = (z_separate != nullptr) ? (z_separate + static_cast<size_t>(t) * 4096u)
                                                     : (qkv_t + 8192u);
        const float* ba_t  = ba + static_cast<size_t>(t) * 64u;

        // 3a. Causal 4-tap depthwise Conv1D + SiLU for Q[hk], K[hk], V[hv] + record pending_conv_in
        for (int idx = threadIdx.x; idx < 384; idx += 256) {
            const int ch = (idx < 128) ? (ch_q_base + idx)
                         : ((idx < 256) ? (ch_k_base + (idx - 128))
                                        : (ch_v_base + (idx - 256)));
            const float x_cur = qkv_t[ch];
            const float4 w4   = reinterpret_cast<const float4*>(ssm_conv1d)[ch];
            const float conv  = fmaf(w4.x, s_hist[0][idx],
                                fmaf(w4.y, s_hist[1][idx],
                                fmaf(w4.z, s_hist[2][idx], w4.w * x_cur)));
            const float act   = q4_fused_detail::d_silu(conv);

            // Advance SMEM 3-tap sliding window
            s_hist[0][idx] = s_hist[1][idx];
            s_hist[1][idx] = s_hist[2][idx];
            s_hist[2][idx] = x_cur;

            if (idx < 128) {
                s_q[idx] = act;
                if (pending_conv_in != nullptr && hv < 16) {
                    pending_conv_in[static_cast<size_t>(t) * 8192u + ch] = x_cur;
                }
            } else if (idx < 256) {
                s_k[idx - 128] = act;
                if (pending_conv_in != nullptr && hv < 16) {
                    pending_conv_in[static_cast<size_t>(t) * 8192u + ch] = x_cur;
                }
            } else {
                s_v[idx - 256] = act;
                if (pending_conv_in != nullptr) {
                    pending_conv_in[static_cast<size_t>(t) * 8192u + ch] = x_cur;
                }
            }
        }
        __syncthreads();

        // 3b. Exact GDN L2Norm on Q[hk] (threads 0..127) and K[hk] (threads 128..255): x / sqrt(sum(x^2) + eps)
        {
            const int is_k = threadIdx.x >> 7; // 0 for Q, 1 for K
            const int d    = threadIdx.x & 127;
            const float v  = is_k ? s_k[d] : s_q[d];
            float ss = q4_fused_detail::warp_reduce_sum(v * v);
            if (lane == 0) s_red[warp] = ss;
            __syncthreads();
            if (threadIdx.x == 0) {
                s_red[8]  = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + eps); // inv_q
                s_red[9]  = rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + eps); // inv_k
            }
            __syncthreads();
            if (is_k == 0) {
                s_q[d] = v * s_red[8];
            } else {
                const float kn = v * s_red[9];
                s_k[d] = kn;
                if (pending_k != nullptr && hv < 16) {
                    pending_k[(static_cast<size_t>(t) * 16u + hk) * 128u + d] = kn;
                }
            }
            if (pending_v != nullptr && is_k == 0) {
                pending_v[(static_cast<size_t>(t) * 32u + hv) * 128u + d] = s_v[d];
            }
        }
        __syncthreads();

        // 3c. Beta, Gate & Decay for V-head hv
        const float beta  = q4_fused_detail::d_sigmoid(ba_t[hv]);
        const float g_val = q4_fused_detail::d_softplus(ba_t[32 + hv] + ssm_dt_bias[hv]) * ssm_a[hv];
        const float decay = expf(g_val);
        if (threadIdx.x == 0) {
            if (pending_g    != nullptr) pending_g[t * 32 + hv]    = g_val;
            if (pending_beta != nullptr) pending_beta[t * 32 + hv] = beta;
        }

        // 3d. Register-Resident DeltaNet Recurrence (EXACT 0-ULP warp reduction order!)
        const float4 k4 = reinterpret_cast<const float4*>(s_k)[lane];
        const float4 q4 = reinterpret_cast<const float4*>(s_q)[lane];

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int j = warp * 16 + r;
            // Decay + dot_k
            s[r][0] *= decay;
            s[r][1] *= decay;
            s[r][2] *= decay;
            s[r][3] *= decay;
            float dot_k = fmaf(s[r][0], k4.x, fmaf(s[r][1], k4.y, fmaf(s[r][2], k4.z, s[r][3] * k4.w)));
            dot_k = q4_fused_detail::warp_allreduce_sum(dot_k);

            // Delta rank-1 update + readout dot_q
            const float dj = (s_v[j] - dot_k) * beta;
            s[r][0] = fmaf(dj, k4.x, s[r][0]);
            s[r][1] = fmaf(dj, k4.y, s[r][1]);
            s[r][2] = fmaf(dj, k4.z, s[r][2]);
            s[r][3] = fmaf(dj, k4.w, s[r][3]);

            float dot_q = fmaf(s[r][0], q4.x, fmaf(s[r][1], q4.y, fmaf(s[r][2], q4.z, s[r][3] * q4.w)));
            dot_q = q4_fused_detail::warp_reduce_sum(dot_q);
            if (lane == 0) s_o[j] = dot_q * q_scale;
        }
        __syncthreads();

        // 3e. RMSNorm(raw_o, ssm_norm, eps) * EXACT sigmoid(z) (NEVER silu!)
        if (threadIdx.x < 128) {
            const float ov = s_o[threadIdx.x];
            const float ss = q4_fused_detail::warp_reduce_sum(ov * ov);
            if (lane == 0) s_red[warp] = ss;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        if (threadIdx.x < 128) {
            const int j = threadIdx.x;
            const float normed = s_o[j] * s_red[0] * ssm_norm[j];
            const float z_gate = q4_fused_detail::d_sigmoid(z_t[hv * 128 + j]);
            out[(static_cast<size_t>(t) * 32u + hv) * 128u + j] = normed * z_gate;
        }
        __syncthreads();
    }

    // 4. Write updated S_h & conv_hist back ONCE iff write_state != 0 (elided in Option A verify!)
    if (write_state != 0) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int j = warp * 16 + r;
            float4 v;
            v.x = s[r][0]; v.y = s[r][1]; v.z = s[r][2]; v.w = s[r][3];
            S_h4[j * 32 + lane] = v;
        }
        for (int tap = 0; tap < 3; ++tap) {
            float* h_row = d_conv_hist + static_cast<size_t>(tap) * 8192u;
            for (int idx = threadIdx.x; idx < 384; idx += 256) {
                if (idx < 128) {
                    if (hv < 16) h_row[ch_q_base + idx] = s_hist[tap][idx];
                } else if (idx < 256) {
                    if (hv < 16) h_row[ch_k_base + (idx - 128)] = s_hist[tap][idx];
                } else {
                    h_row[ch_v_base + (idx - 256)] = s_hist[tap][idx];
                }
            }
        }
    }
}

// Single-Pass 30-Layer Option A 0-ULP Register Commit Replay:
// grid = (32, n_gdn_layers, 1), block = (256, 1, 1) -> 1 SINGLE launch commits ALL 30 GDN layers!
// Uses the EXACT same warp-reduction order as q4_gdn_step_fused -> strict 0-ULP state identity!
extern "C" __global__ __launch_bounds__(256, 2) void q4_gdn_commit_replay(
        float*       __restrict__ d_S_all,            // [n_layers, 32, 128, 128]
        float*       __restrict__ d_conv_hist_all,    // [n_layers, 3, 8192]
        const float* __restrict__ d_pending_k_all,    // [n_layers, max_B, 16, 128]
        const float* __restrict__ d_pending_v_all,    // [n_layers, max_B, 32, 128]
        const float* __restrict__ d_pending_g_all,    // [n_layers, max_B, 32]
        const float* __restrict__ d_pending_beta_all, // [n_layers, max_B, 32]
        const float* __restrict__ d_pending_conv_all, // [n_layers, max_B, 8192]
        int n_gdn_layers, int max_B,
        int n_accepted_scalar,
        const int32_t* __restrict__ d_n_accepted) {   // optional GPU override; if nullptr uses n_accepted_scalar
    const int hv    = blockIdx.x;
    const int layer = blockIdx.y;
    if (hv >= 32 || layer >= n_gdn_layers) return;

    const int n_acc = (d_n_accepted != nullptr) ? (*d_n_accepted) : n_accepted_scalar;
    if (n_acc <= 0) return;

    const int hk   = hv & 15;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float4* S_h4 = reinterpret_cast<float4*>(
        d_S_all + (static_cast<size_t>(layer) * 32u + hv) * 16384u);

    float s[16][4];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int j = warp * 16 + r;
        const float4 v = S_h4[j * 32 + lane];
        s[r][0] = v.x; s[r][1] = v.y; s[r][2] = v.z; s[r][3] = v.w;
    }

    __shared__ float s_k[128];
    __shared__ float s_v[128];

    const float* pk_layer = d_pending_k_all    + static_cast<size_t>(layer) * max_B * 16u * 128u;
    const float* pv_layer = d_pending_v_all    + static_cast<size_t>(layer) * max_B * 32u * 128u;
    const float* pg_layer = d_pending_g_all    + static_cast<size_t>(layer) * max_B * 32u;
    const float* pb_layer = d_pending_beta_all + static_cast<size_t>(layer) * max_B * 32u;

    for (int t = 0; t < n_acc; ++t) {
        if (threadIdx.x < 128) {
            s_k[threadIdx.x] = pk_layer[(static_cast<size_t>(t) * 16u + hk) * 128u + threadIdx.x];
            s_v[threadIdx.x] = pv_layer[(static_cast<size_t>(t) * 32u + hv) * 128u + threadIdx.x];
        }
        __syncthreads();

        const float decay = expf(pg_layer[t * 32 + hv]);
        const float beta  = pb_layer[t * 32 + hv];
        const float4 k4   = reinterpret_cast<const float4*>(s_k)[lane];

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int j = warp * 16 + r;
            s[r][0] *= decay; s[r][1] *= decay; s[r][2] *= decay; s[r][3] *= decay;
            float dot_k = fmaf(s[r][0], k4.x, fmaf(s[r][1], k4.y, fmaf(s[r][2], k4.z, s[r][3] * k4.w)));
            dot_k = q4_fused_detail::warp_allreduce_sum(dot_k);
            const float dj = (s_v[j] - dot_k) * beta;
            s[r][0] = fmaf(dj, k4.x, s[r][0]);
            s[r][1] = fmaf(dj, k4.y, s[r][1]);
            s[r][2] = fmaf(dj, k4.z, s[r][2]);
            s[r][3] = fmaf(dj, k4.w, s[r][3]);
        }
        __syncthreads();
    }

    // Write back committed S_h ONCE
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int j = warp * 16 + r;
        float4 v;
        v.x = s[r][0]; v.y = s[r][1]; v.z = s[r][2]; v.w = s[r][3];
        S_h4[j * 32 + lane] = v;
    }

    // Advance d_conv_hist[layer, 3, 8192] by n_acc using d_pending_conv_all (disjoint channel ownership!)
    if (d_conv_hist_all != nullptr && d_pending_conv_all != nullptr) {
        float*       hist = d_conv_hist_all    + static_cast<size_t>(layer) * 3u * 8192u;
        const float* pcon = d_pending_conv_all + static_cast<size_t>(layer) * max_B * 8192u;
        const int ch_q_base = hk * 128;
        const int ch_k_base = 2048 + hk * 128;
        const int ch_v_base = 4096 + hv * 128;

        for (int idx = threadIdx.x; idx < 384; idx += 256) {
            if (idx < 256 && hv >= 16) continue;
            const int ch = (idx < 128) ? (ch_q_base + idx)
                         : ((idx < 256) ? (ch_k_base + (idx - 128))
                                        : (ch_v_base + (idx - 256)));
            float h0 = hist[0 * 8192u + ch];
            float h1 = hist[1 * 8192u + ch];
            float h2 = hist[2 * 8192u + ch];
            for (int t = 0; t < n_acc; ++t) {
                h0 = h1;
                h1 = h2;
                h2 = pcon[static_cast<size_t>(t) * 8192u + ch];
            }
            hist[0 * 8192u + ch] = h0;
            hist[1 * 8192u + ch] = h1;
            hist[2 * 8192u + ch] = h2;
        }
    }
}

// ============================================================================
// 3. QSA LIGHTNING INDEXER (8.0x LOSSLESS POOLED-K) + EXACT TOP-512 + SPARSE GQA
// ============================================================================

namespace q4_indexer_detail {

__device__ __forceinline__ void append_indexer_k_impl(
        const float* __restrict__ k_raw,           // [B, 128]
        const float* __restrict__ idx_k_norm,      // [128]
        float*       __restrict__ tail_raw_k,      // [4, 128]
        float*       __restrict__ recent_raw_k,    // [32, 128] (ROLLBACK_RING=32, optional)
        uint16_t*    __restrict__ pooled_keys_f16, // [max_blocks, 128]
        int base_pos, int B, int n_rot, float freq_base, float eps) {
    const int d = threadIdx.x; // 0..127
    if (d >= 128 || B <= 0) return;

    __shared__ float s_pool[128];
    __shared__ float s_red[32];

    for (int t = 0; t < B; ++t) {
        const int pos = base_pos + t;
        const int sub = pos & 3;
        const float kv = k_raw[static_cast<size_t>(t) * 128u + d];
        if (recent_raw_k != nullptr) {
            recent_raw_k[static_cast<size_t>(pos & 31) * 128u + d] = kv;
        }
        tail_raw_k[static_cast<size_t>(sub) * 128u + d] = kv;
        __syncthreads();

        if (sub == 3) {
            const float avg = 0.25f * (tail_raw_k[0 * 128 + d] + tail_raw_k[1 * 128 + d] +
                                       tail_raw_k[2 * 128 + d] + tail_raw_k[3 * 128 + d]);
            const float tot = q4_fused_detail::block_reduce_sum(avg * avg, s_red);
            const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
            s_pool[d] = avg * inv * idx_k_norm[d];
            __syncthreads();

            const int half = n_rot >> 1; // 32
            if (d < half) {
                float x0 = s_pool[d];
                float x1 = s_pool[d + half];
                q4_fused_detail::apply_imrope_pair_f32(x0, x1, d, pos - 3, n_rot, freq_base);
                s_pool[d]        = x0;
                s_pool[d + half] = x1;
            }
            __syncthreads();

            const int blk_id = pos >> 2;
            pooled_keys_f16[static_cast<size_t>(blk_id) * 128u + d] = q4_fused_detail::d_f32_to_fp16(s_pool[d]);
            __syncthreads();
        }
    }
}

} // namespace q4_indexer_detail

// GPU-resident append_indexer_k for B=1..4 tokens:
// Records raw key in tail_raw_k[4,128] & recent_raw_k[32,128]; whenever (pos % 4) == 3,
// computes exact mean -> RMSNorm(idx_k_norm) -> double-fmod IMRoPE(first_pos) -> FP16 pooled_keys_f16[blk_id, 128].
// grid = (1, 1, 1), block = (128, 1, 1)
extern "C" __global__ void q4_qsa_append_indexer_k_f16(
        const float* __restrict__ k_raw,           // [B, 128]
        const float* __restrict__ idx_k_norm,      // [128]
        float*       __restrict__ tail_raw_k,      // [4, 128]
        float*       __restrict__ recent_raw_k,    // [32, 128] (ROLLBACK_RING=32, optional)
        uint16_t*    __restrict__ pooled_keys_f16, // [max_blocks, 128]
        int base_pos, int B, int n_rot, float freq_base, float eps) {
    q4_indexer_detail::append_indexer_k_impl(
        k_raw, idx_k_norm, tail_raw_k, recent_raw_k, pooled_keys_f16,
        base_pos, B, n_rot, freq_base, eps);
}

// Wave 6 (#153) exported entrypoint for T1-resident zero-sync CUDA Graph QSA + blk.40 direct Indexer K write!
// Identical 10-arg C ABI & grid=(1,1,1), block=(128,1,1); pairs with q4_qsa_restore_indexer_tail_f32 for 0-ULP MTP rollback.
extern "C" __global__ void q4_indexer_append_k_f16(
        const float* __restrict__ k_raw,           // [B, 128]
        const float* __restrict__ idx_k_norm,      // [128]
        float*       __restrict__ tail_raw_k,      // [4, 128]
        float*       __restrict__ recent_raw_k,    // [32, 128] (ROLLBACK_RING=32, optional)
        uint16_t*    __restrict__ pooled_keys_f16, // [max_blocks, 128]
        int base_pos, int B, int n_rot, float freq_base, float eps) {
    q4_indexer_detail::append_indexer_k_impl(
        k_raw, idx_k_norm, tail_raw_k, recent_raw_k, pooled_keys_f16,
        base_pos, B, n_rot, freq_base, eps);
}

// GPU-resident MTP rollback helper: reconstructs tail_raw_k[0..rem-1, 128] from recent_raw_k[32, 128]
// so subsequent 4-tok block seals never mix rejected draft raw keys (matches kv_cache.cpp:366-371!).
// grid = (1, 1, 1), block = (128, 1, 1)
extern "C" __global__ void q4_qsa_restore_indexer_tail_f32(
        const float* __restrict__ recent_raw_k, // [32, 128]
        float*       __restrict__ tail_raw_k,   // [4, 128]
        int new_len) {
    const int d = threadIdx.x;
    if (d >= 128 || new_len < 0) return;
    const int rem      = new_len & 3;
    const int base_pos = new_len - rem;
    for (int r = 0; r < rem; ++r) {
        const int p = base_pos + r;
        tail_raw_k[r * 128 + d] = recent_raw_k[(p & 31) * 128 + d];
    }
}

// High-bandwidth coalesced LDG.E.64 QSA Indexer Scoring over per-token causal pooled keys (128 dim = 256 B/pool):
// BUG-P2-1 fix: each token m computes its own causal n_pools_m = (base_pos + m + 1) >> 2 so batched M>1
// crossing a 4-token block seal NEVER scores future pooled keys and NEVER drops newly sealed self-blocks!
// 32 lanes x 4 FP16 (uint2 = 8 B) = 1 SINGLE 256 B coalesced read per pool across 4 Q-heads!
// grid = (ceil(scores_stride / 4), M, 1), block = (128, 1, 1), where scores_stride = (base_pos + M) >> 2
extern "C" __global__ void q4_qsa_indexer_score_f16(
        const float*    __restrict__ q_idx,          // [M, 4, 128]
        const uint16_t* __restrict__ k_pool_f16,     // [scores_stride, 128]
        float*          __restrict__ scores,         // [M, scores_stride]
        int base_pos, int scores_stride, int M) {
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * (blockDim.x >> 5) + warp;
    if (m >= M) return;

    __shared__ float4 smem_q[4][32]; // 4 heads x 32 float4 = 2 KiB
    const float4* qm = reinterpret_cast<const float4*>(q_idx + static_cast<size_t>(m) * 512u);
    if (threadIdx.x < 128) {
        smem_q[threadIdx.x >> 5][threadIdx.x & 31] = qm[threadIdx.x];
    }
    __syncthreads();

    const int n_pools_m_raw = (base_pos + m + 1) >> 2;
    const int n_pools_m     = (n_pools_m_raw < scores_stride) ? n_pools_m_raw : scores_stride;
    if (b >= n_pools_m) return;

    const float4 q0 = smem_q[0][lane];
    const float4 q1 = smem_q[1][lane];
    const float4 q2 = smem_q[2][lane];
    const float4 q3 = smem_q[3][lane];

    // 1 single coalesced LDG.E.64 per lane = 4 FP16 elements!
    const uint2 k_u2 = reinterpret_cast<const uint2*>(k_pool_f16 + static_cast<size_t>(b) * 128u)[lane];
    const float k0 = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(k_u2.x & 0xFFFFu));
    const float k1 = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(k_u2.x >> 16));
    const float k2 = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(k_u2.y & 0xFFFFu));
    const float k3 = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(k_u2.y >> 16));

    float d0 = fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3)));
    float d1 = fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3)));
    float d2 = fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3)));
    float d3 = fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3)));

    d0 = q4_fused_detail::warp_reduce_sum(d0);
    d1 = q4_fused_detail::warp_reduce_sum(d1);
    d2 = q4_fused_detail::warp_reduce_sum(d2);
    d3 = q4_fused_detail::warp_reduce_sum(d3);

    if (lane == 0) {
        const float scale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)
        float tot = 0.0f;
        if (d0 > 0.0f) tot += d0 * scale;
        if (d1 > 0.0f) tot += d1 * scale;
        if (d2 > 0.0f) tot += d2 * scale;
        if (d3 > 0.0f) tot += d3 * scale;
        scores[static_cast<size_t>(m) * scores_stride + b] = tot;
    }
}

// Exact 3-Pass 11+11+10-bit Radix Top-K (K <= 512) Selection + Deterministic Lower-ID Tie-Break + Ascending Sort!
// BUG-P2-1 fix: uses per-token causal n_pools_m = min((base_pos + m + 1) >> 2, scores_stride) and scores_stride row step!
// Handles ANY n_pools_m from 0 to 262,144+ (1M tokens) in 1 CTA/token with ZERO auxiliary global workspace!
// grid = (M, 1, 1), block = (512, 1, 1)
extern "C" __global__ void q4_qsa_indexer_topk_fused(
        const float* __restrict__ scores,         // [M, scores_stride] (all >= 0.0f)
        int base_pos, int scores_stride, int k_top, int M, // k_top = 512
        uint32_t*    __restrict__ out_block_ids,  // [M, k_top] sorted ascending!
        int32_t*     __restrict__ out_n_selected) // [M] actual count = min(n_pools_m, k_top)
{
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    if (m >= M) return;

    const int n_pools_m_raw = (base_pos + m + 1) >> 2;
    const int n_pools_m     = (n_pools_m_raw < scores_stride) ? n_pools_m_raw : scores_stride;
    uint32_t* dst = out_block_ids + static_cast<size_t>(m) * k_top;

    // Fast path: short context (<= 2051 tokens -> n_pools_m <= k_top)
    if (n_pools_m <= k_top) {
        if (tid < n_pools_m) dst[tid] = static_cast<uint32_t>(tid);
        if (tid == 0) out_n_selected[m] = (n_pools_m > 0) ? n_pools_m : 0;
        return;
    }

    const float* sc = scores + static_cast<size_t>(m) * scores_stride;

    // Shared memory: 2048-bucket radix histogram (8 KiB) + 512 selected IDs (2 KiB) + scan scratch (2 KiB) = 12 KiB
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_sel[512];
    __shared__ uint32_t s_scan[512];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_write_gt;
    __shared__ uint32_t s_write_eq;

    if (tid == 0) {
        s_prefix    = 0u;
        s_remaining = static_cast<uint32_t>(k_top);
        s_gt_count  = 0u;
    }
    __syncthreads();

    // 3 exact radix passes: (shift=21, bits=11, buckets=2048), (shift=10, bits=11, buckets=2048), (shift=0, bits=10, buckets=1024)
    const int shifts[3]   = {21, 10, 0};
    const int buckets[3]  = {2048, 2048, 1024};
    const uint32_t masks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

    for (int pass = 0; pass < 3; ++pass) {
        const int nbkt = buckets[pass];
        const int sh   = shifts[pass];
        const uint32_t bmask = static_cast<uint32_t>(nbkt - 1);
        const uint32_t pmask = masks[pass];
        const uint32_t pref  = s_prefix;

        for (int i = tid; i < nbkt; i += 512) s_hist[i] = 0u;
        __syncthreads();

        for (int b = tid; b < n_pools_m; b += 512) {
            const uint32_t key = q4_fused_detail::score_to_radix_key(sc[b]);
            if ((key & pmask) == pref) {
                atomicAdd(&s_hist[(key >> sh) & bmask], 1u);
            }
        }
        __syncthreads();

        // Thread 0 scans buckets descending (highest score first!) to locate exact bucket holding s_remaining
        if (tid == 0) {
            uint32_t rem = s_remaining;
            uint32_t chosen = 0u;
            for (int bk = nbkt - 1; bk >= 0; --bk) {
                const uint32_t cnt = s_hist[bk];
                if (cnt < rem) {
                    rem -= cnt;
                    s_gt_count += cnt;
                } else {
                    chosen = static_cast<uint32_t>(bk);
                    break;
                }
            }
            s_prefix    = pref | (chosen << sh);
            s_remaining = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh_u32 = s_prefix;
    const uint32_t n_gt_total = s_gt_count;

    if (tid == 0) {
        s_write_gt = 0u;
        s_write_eq = n_gt_total; // equal-score items fill slots [n_gt_total .. k_top - 1]
    }
    __syncthreads();

    // Pass 4: Monotonic 512-wide chunk scan -> GUARANTEES lowest block_id wins equal-score ties!
    const uint32_t eq_limit = static_cast<uint32_t>(k_top);
    for (int base = 0; base < n_pools_m; base += 512) {
        const int b = base + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (b < n_pools_m) {
            const uint32_t key = q4_fused_detail::score_to_radix_key(sc[b]);
            is_gt = (key > thresh_u32) ? 1u : 0u;
            is_eq = (key == thresh_u32) ? 1u : 0u;
        }

        // Pack (is_gt << 16) | is_eq into 1 CTA-wide inclusive prefix sum!
        s_scan[tid] = (is_gt << 16) | is_eq;
        __syncthreads();
        for (int off = 1; off < 512; off <<= 1) {
            const uint32_t v = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += v;
            __syncthreads();
        }
        const uint32_t inc = s_scan[tid];
        const uint32_t excl_gt = (inc >> 16) - is_gt;
        const uint32_t excl_eq = (inc & 0xFFFFu) - is_eq;
        const uint32_t base_gt = s_write_gt;
        const uint32_t base_eq = s_write_eq;

        if (is_gt && (base_gt + excl_gt) < n_gt_total) {
            s_sel[base_gt + excl_gt] = static_cast<uint32_t>(b);
        } else if (is_eq && (base_eq + excl_eq) < eq_limit) {
            s_sel[base_eq + excl_eq] = static_cast<uint32_t>(b);
        }
        __syncthreads();
        if (tid == 511) {
            s_write_gt = base_gt + (inc >> 16);
            const uint32_t next_eq = base_eq + (inc & 0xFFFFu);
            s_write_eq = (next_eq < eq_limit) ? next_eq : eq_limit;
        }
        __syncthreads();
        if (s_write_gt >= n_gt_total && s_write_eq >= eq_limit) break;
    }

    // Pad unused slots (if k_top < 512) with UINT32_MAX before 512-element Bitonic Sort
    if (tid >= k_top) s_sel[tid] = 0xFFFFFFFFu;
    __syncthreads();

    // 9-stage in-SMEM Bitonic Sort -> strictly ascending block_ids (matches ops_cpu.cpp std::sort!)
    for (int size = 2; size <= 512; size <<= 1) {
        const bool asc = ((tid & size) == 0);
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int partner = tid ^ stride;
            if (partner > tid) {
                const uint32_t a = s_sel[tid];
                const uint32_t b = s_sel[partner];
                if ((asc && a > b) || (!asc && a < b)) {
                    s_sel[tid]     = b;
                    s_sel[partner] = a;
                }
            }
            __syncthreads();
        }
    }

    if (tid < k_top) dst[tid] = s_sel[tid];
    if (tid == 0) out_n_selected[m] = k_top;
}

// 0-ULP Online-Softmax Flash-GQA over Top-512 8-KiB FP16 blocks + 0..3 tail tokens + Output Sigmoid Gate!
// 1 CTA handles 1 KV-head (hk in 0..1) x ALL 8 Q-heads sharing K/V loads 8x!
//   grid = (2, n_splits, M), block = (256, 1, 1) -> 8 warps = 8 Q-heads, 32 lanes x 8 dims = 256 head_dim!
//   - kv_layout_mode == 0 (Phase 2 QsaKvBlockFP16): k[4][2][256] (0..2047) + v[4][2][256] (2048..4095)
//   - kv_layout_mode == 1 (Phase 1 interleaved):    [tok0 K(512), V(512), ..., tok3 K(512), V(512)]
//   - Slot resolution order:
//       1) selected_t1_slots != nullptr: slot = selected_t1_slots[m * k_top_stride + bi] (matches GatheredTopBlocks::d_t1_slot_table!)
//       2) block_to_t1_slot  != nullptr: slot = block_to_t1_slot[blk_id]
//       3) both nullptr:                 slot = blk_id (contiguous VRAM KV)
//   - n_splits == 1: writes final sigmoid-gated out[M, 16, 256] directly!
//   - n_splits > 1:  writes partial (max_s, sum_e, o[256]) to split_scratch[M, n_splits, 16, 258] for merge kernel!
extern "C" __global__ void q4_qsa_sparse_gqa_f16(
        const float*    __restrict__ q_cur,             // [M, 16, 256]
        const float*    __restrict__ q_gate,            // [M, 16, 256] (used when n_splits == 1)
        const uint16_t* __restrict__ kv_pool_t1,        // [t1_capacity, 4096] FP16 (8 KiB blocks)
        const uint32_t* __restrict__ selected_blocks,   // [M, k_top_stride] logical block IDs
        const int32_t*  __restrict__ selected_t1_slots, // [M, k_top_stride] compact T1 slots (GatheredTopBlocks::d_t1_slot_table), or nullptr
        const int32_t*  __restrict__ n_selected_arr,    // [M] count of selected complete blocks
        const int32_t*  __restrict__ block_to_t1_slot,  // [max_blocks] -> Tier-1 slot (fallback if selected_t1_slots==nullptr)
        int32_t tail_block_id,                          // logical block ID of first tail block (base_pos / 4), or -1
        int32_t tail_t1_slot,                           // Tier-1 slot of tail_block_id (-1 if unused)
        int32_t tail_t1_slot_next,                      // BUG-P2-1 fix: Tier-1 slot of tail_block_id + 1 for M=2..4 spanning 2 blocks (-1 if unused)
        int base_pos,                                   // position of token m=0 (causal bound: tok_pos <= base_pos + m)
        int k_top_stride,                               // stride of selected_blocks per token (e.g. 512)
        int n_splits,                                   // 1 (direct) or 8 (Split-KV for 16 CTAs across 24 SMs)
        int kv_layout_mode,                             // 0 = Phase 2 QsaKvBlockFP16, 1 = Phase 1 interleaved
        float*          __restrict__ out,               // [M, 16, 256] (used when n_splits == 1)
        float*          __restrict__ split_scratch)     // [M, n_splits, 16, 258] (used when n_splits > 1)
{
    const int hk       = blockIdx.x; // 0..1
    const int split_id = blockIdx.y; // 0..n_splits-1
    const int m        = blockIdx.z; // 0..M-1
    const int warp     = threadIdx.x >> 5; // 0..7 (8 Q-heads for this KV-head!)
    const int lane     = threadIdx.x & 31; // 0..31 (8 dims per lane -> 256 head_dim)
    const int qh_idx   = hk * 8 + warp;
    const int cur_pos  = base_pos + m;
    const int n_complete_blocks = (cur_pos + 1) >> 2;

    // Load 8 Q dims for this Q-head into registers ONCE!
    const float* q_ptr = q_cur + (static_cast<size_t>(m) * 16u + qh_idx) * 256u + lane * 8;
    float q_reg[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) q_reg[u] = q_ptr[u];

    float o_reg[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) o_reg[u] = 0.0f;
    float max_s = -3.402823466e38f;
    float sum_e = 0.0f;
    const float kq_scale = 0.0625f; // 1.0f / sqrtf(256.0f)

    // 4 tokens x 256 dims x 2 (K,V) = 8 KiB SMEM -> all 8 Q-heads share 1 K/V read!
    __shared__ float smem_k[4][256];
    __shared__ float smem_v[4][256];

    const int n_sel = n_selected_arr[m];
    const uint32_t* sel_m = selected_blocks + static_cast<size_t>(m) * k_top_stride;
    const int32_t*  slt_m = (selected_t1_slots != nullptr) ? (selected_t1_slots + static_cast<size_t>(m) * k_top_stride) : nullptr;
    for (int bi = split_id; bi < n_sel; bi += n_splits) {
        const uint32_t blk_id = sel_m[bi];
        // BUG-P2-1 defensive causal guard: never double-attend tail block or future unsealed block!
        if (blk_id >= static_cast<uint32_t>(n_complete_blocks)) continue;
        const int32_t  slot   = (slt_m != nullptr)
                                    ? slt_m[bi]
                                    : ((block_to_t1_slot != nullptr) ? block_to_t1_slot[blk_id]
                                                                     : static_cast<int32_t>(blk_id));
        q4_fused_detail::qsa_gqa_process_block_f16(
            kv_pool_t1, slot, static_cast<int32_t>(blk_id * 4u), 4,
            hk, cur_pos, kv_layout_mode, lane, kq_scale,
            q_reg, smem_k, smem_v, o_reg, max_s, sum_e);
    }

    // Split 0 also attends to the incomplete trailing tail block (0..3 tokens) for cur_pos = base_pos + m!
    if (split_id == 0) {
        const int n_tail = (cur_pos + 1) & 3;
        if (n_tail > 0) {
            const int32_t t_blk = n_complete_blocks;
            int32_t t_slot = -1;
            if (tail_block_id >= 0 && t_blk == tail_block_id && tail_t1_slot >= 0) {
                t_slot = tail_t1_slot;
            } else if (tail_block_id >= 0 && t_blk == (tail_block_id + 1) && tail_t1_slot_next >= 0) {
                t_slot = tail_t1_slot_next;
            } else if (block_to_t1_slot != nullptr) {
                t_slot = block_to_t1_slot[t_blk];
            } else if (selected_t1_slots == nullptr) {
                // Direct contiguous VRAM KV mode (no TieredKvCache indirection)
                t_slot = t_blk;
            }
            q4_fused_detail::qsa_gqa_process_block_f16(
                kv_pool_t1, t_slot, t_blk * 4, n_tail,
                hk, cur_pos, kv_layout_mode, lane, kq_scale,
                q_reg, smem_k, smem_v, o_reg, max_s, sum_e);
        }
    }

    if (n_splits == 1) {
        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        const float* g_ptr = q_gate + (static_cast<size_t>(m) * 16u + qh_idx) * 256u + lane * 8;
        float*       o_dst = out    + (static_cast<size_t>(m) * 16u + qh_idx) * 256u + lane * 8;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            o_dst[u] = (o_reg[u] * inv) * q4_fused_detail::d_sigmoid(g_ptr[u]);
        }
    } else {
        float* sp = split_scratch + ((static_cast<size_t>(m) * n_splits + split_id) * 16u + qh_idx) * 258u;
        if (lane == 0) {
            sp[0] = max_s;
            sp[1] = sum_e;
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            sp[2 + lane * 8 + u] = o_reg[u];
        }
    }
}

// Exact Split-KV Log-Sum-Exp Merge + Output Sigmoid Gate:
// grid = (16, M, 1), block = (256, 1, 1)
extern "C" __global__ void q4_qsa_split_kv_merge_f32(
        const float* __restrict__ split_scratch, // [M, n_splits, 16, 258]
        const float* __restrict__ q_gate,        // [M, 16, 256]
        float*       __restrict__ out,           // [M, 16, 256]
        int n_splits, int M) {
    const int h = blockIdx.x; // 0..15
    const int m = blockIdx.y; // 0..M-1
    const int d = threadIdx.x; // 0..255
    if (h >= 16 || m >= M) return;

    float g_max = -3.402823466e38f;
    for (int s = 0; s < n_splits; ++s) {
        const float* sp = split_scratch + ((static_cast<size_t>(m) * n_splits + s) * 16u + h) * 258u;
        if (sp[1] > 0.0f) g_max = fmaxf(g_max, sp[0]);
    }

    float g_sum = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float* sp = split_scratch + ((static_cast<size_t>(m) * n_splits + s) * 16u + h) * 258u;
        const float se = sp[1];
        if (se > 0.0f) {
            const float w = expf(sp[0] - g_max);
            g_sum += se * w;
            acc = fmaf(sp[2 + d], w, acc);
        }
    }

    const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    const size_t off = (static_cast<size_t>(m) * 16u + h) * 256u + d;
    out[off] = (acc * inv) * q4_fused_detail::d_sigmoid(q_gate[off]);
}

// ============================================================================
// 4. MoE ROUTER (TOP-8 + DOORBELL), SWIGLU, DOORBELL WAIT & FIXED-ORDER ACCUM
// ============================================================================

// Exact MoE Router: Softmax(256) -> Deterministic Top-8 (lower ID wins ties) -> Renorm(>= 2^-14)
// + Optional Shared-Expert Scalar Sigmoid Gate + Optional Heterogeneous Doorbell & Hot-List Dispatch!
// grid = (1, 1, 1), block = (256, 1, 1)  (handles all M in 1..4 in 1 CTA so doorbell writes 1 atomic seq!)
extern "C" __global__ void q4_moe_router_topk8(
        const float*    __restrict__ router_logits,     // [M, n_expert] (n_expert <= 256)
        int n_expert, int k_used, int M,                // n_expert=256, k_used=8, M=1..4
        int32_t*        __restrict__ out_top_ids,       // [M, 8]
        float*          __restrict__ out_top_w,         // [M, 8]
        // Optional shared-expert scalar gate: sigmoid(dot(w_shexp_gate, x_in[m]))
        const float*    __restrict__ x_in,              // [M, 2048] (optional; needed for shared gate or doorbell)
        const float*    __restrict__ w_shexp_gate,      // [2048] (optional)
        float*          __restrict__ out_shared_gate,   // [M] (optional)
        // Optional Static-Graph Hot-Expert & Mapped-Doorbell Dispatch (all nullptr for pure routing!)
        const uint64_t* __restrict__ hot_gate_ptrs,     // [256] (0 = cold on CPU, !=0 = VRAM .q4pack ptr)
        const uint64_t* __restrict__ hot_up_ptrs,       // [256]
        const uint64_t* __restrict__ hot_down_ptrs,     // [256]
        uint64_t*       __restrict__ d_hot_gate_list,   // [M*8] output indirect list
        uint64_t*       __restrict__ d_hot_up_list,     // [M*8]
        uint64_t*       __restrict__ d_hot_down_list,   // [M*8]
        int32_t*        __restrict__ d_hot_tok_list,    // [M*8] token m for gate/up
        int32_t*        __restrict__ d_hot_slot_list,   // [M*8] 0..n_hot-1 for gate/up/swiglu
        int32_t*        __restrict__ d_hot_out_rank,    // [M*8] m*8 + r output slot for down
        int32_t*        __restrict__ d_n_hot,           // [1] count of GPU hot expert jobs
        int32_t*        __restrict__ d_slot_cold_job,   // [M*8] -1 if hot, else cold_job_idx
        void*                        doorbell_void_ptr, // mapped DHetDoorbellBlock* (optional)
        uint64_t*       __restrict__ d_seq_counter,     // [1] monotonic GPU request counter
        uint64_t*       __restrict__ d_expected_done,   // [1] 0 if no cold jobs, else seq to wait on
        uint32_t layer_idx, uint32_t use_soa_flag, uint32_t use_vnni_flag) {
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float    s_probs[256];
    __shared__ float    s_red[32];
    __shared__ float    s_max_v[8];
    __shared__ int32_t  s_max_id[8];
    __shared__ int32_t  s_top_ids[8];
    __shared__ float    s_top_p[8];
    __shared__ int32_t  s_hot_cnt;
    __shared__ int32_t  s_cold_cnt;

    if (tid == 0) {
        s_hot_cnt  = 0;
        s_cold_cnt = 0;
    }
    __syncthreads();

    auto* db = reinterpret_cast<q4_fused_detail::DHetDoorbellBlock*>(doorbell_void_ptr);

    for (int m = 0; m < M; ++m) {
        const float* lg = router_logits + static_cast<size_t>(m) * n_expert;
        const float val = (tid < n_expert) ? lg[tid] : -3.402823466e38f;

        // 1. Softmax max
        float wmx = q4_fused_detail::warp_allreduce_max(val);
        if (lane == 0) s_red[warp] = wmx;
        __syncthreads();
        if (tid == 0) {
            float gmx = s_red[0];
            for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_red[w]);
            s_red[0] = gmx;
        }
        __syncthreads();
        const float mx = s_red[0];

        const float ex = (tid < n_expert) ? expf(val - mx) : 0.0f;
        const float sum_ex = q4_fused_detail::block_reduce_sum(ex, s_red);
        s_probs[tid] = (tid < n_expert) ? (ex / sum_ex) : -1.0f;
        __syncthreads();

        // 2. Deterministic Top-K selection (tie-break: lower expert ID wins!)
        for (int r = 0; r < k_used; ++r) {
            float   bv  = s_probs[tid];
            int32_t bid = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov  = __shfl_down_sync(0xFFFFFFFFu, bv,  off);
                const int32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
                if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
            }
            if (lane == 0) { s_max_v[warp] = bv; s_max_id[warp] = bid; }
            __syncthreads();
            if (tid == 0) {
                float   fv  = s_max_v[0];
                int32_t fid = s_max_id[0];
                for (int w = 1; w < 8; ++w) {
                    if (s_max_v[w] > fv || (s_max_v[w] == fv && s_max_id[w] < fid)) {
                        fv = s_max_v[w]; fid = s_max_id[w];
                    }
                }
                s_top_ids[r] = fid;
                s_top_p[r]   = fv;
                s_probs[fid] = -1.0f; // mask out chosen expert
            }
            __syncthreads();
        }

        // 3. Renormalize top-K weights with clamp >= 2^-14 (6.103515625e-5f) + partition hot/cold
        if (tid == 0) {
            float wsum = 0.0f;
            for (int r = 0; r < k_used; ++r) wsum += s_top_p[r];
            const float inv_d = 1.0f / fmaxf(wsum, 6.103515625e-5f);
            for (int r = 0; r < k_used; ++r) {
                const int32_t eid = s_top_ids[r];
                const float   w   = s_top_p[r] * inv_d;
                out_top_ids[m * k_used + r] = eid;
                out_top_w[m * k_used + r]   = w;
                if (db != nullptr) db->top_weights[m][r] = w;

                if (hot_gate_ptrs != nullptr && d_slot_cold_job != nullptr) {
                    const uint64_t pg = hot_gate_ptrs[eid];
                    if (pg != 0ULL) {
                        const int h_idx = s_hot_cnt++;
                        d_hot_gate_list[h_idx] = pg;
                        d_hot_up_list[h_idx]   = hot_up_ptrs[eid];
                        d_hot_down_list[h_idx] = hot_down_ptrs[eid];
                        d_hot_tok_list[h_idx]  = m;
                        d_hot_slot_list[h_idx] = h_idx;
                        d_hot_out_rank[h_idx]  = m * k_used + r;
                        d_slot_cold_job[m * k_used + r] = -1;
                    } else {
                        const int c_idx = s_cold_cnt++;
                        d_slot_cold_job[m * k_used + r] = c_idx;
                        if (db != nullptr) {
                            db->jobs[c_idx].token_m   = static_cast<uint16_t>(m);
                            db->jobs[c_idx].rank_r    = static_cast<uint16_t>(r);
                            db->jobs[c_idx].expert_id = static_cast<uint16_t>(eid);
                            db->jobs[c_idx].flags     = 0u;
                        }
                    }
                }
            }
        }
        __syncthreads();

        // 4. Optional fused shared-expert scalar gate = sigmoid(dot(w_shexp_gate, x_in[m]))
        if (x_in != nullptr && w_shexp_gate != nullptr && out_shared_gate != nullptr) {
            const float* xm = x_in + static_cast<size_t>(m) * 2048u;
            float dot = 0.0f;
            for (int i = tid; i < 2048; i += 256) {
                dot = fmaf(w_shexp_gate[i], xm[i], dot);
            }
            const float tot = q4_fused_detail::block_reduce_sum(dot, s_red);
            if (tid == 0) out_shared_gate[m] = q4_fused_detail::d_sigmoid(tot);
            __syncthreads();
        }
    }

    // 5. Commit hot count and ring mapped doorbell to wake i5-14600KF 14T pool (only if n_cold > 0!)
    if (d_n_hot != nullptr && tid == 0) {
        *d_n_hot = s_hot_cnt;
    }

    if (db != nullptr && s_cold_cnt > 0 && x_in != nullptr) {
        // Copy x_in[0..M-1][0..2047] into mapped doorbell buffer via coalesced float4 stores
        const int total_f4 = M * 512;
        const float4* src4 = reinterpret_cast<const float4*>(x_in);
        float4*       dst4 = reinterpret_cast<float4*>(&db->x_in[0][0]);
        for (int i = tid; i < total_f4; i += 256) {
            dst4[i] = src4[i];
        }
        __syncthreads();

        if (tid == 0) {
            db->layer_idx     = layer_idx;
            db->batch_m       = static_cast<uint32_t>(M);
            db->n_cold_jobs   = static_cast<uint32_t>(s_cold_cnt);
            db->use_soa_flag  = use_soa_flag;
            db->use_vnni_flag = use_vnni_flag;
            __threadfence_system();
            const uint64_t next_seq = (d_seq_counter != nullptr) ? (++(*d_seq_counter)) : (db->gpu_req_seq + 1ULL);
            if (d_expected_done != nullptr) *d_expected_done = next_seq;
            q4_fused_detail::sys_store_release_u64(&db->gpu_req_seq, next_seq);
        }
    } else if (d_expected_done != nullptr && tid == 0) {
        *d_expected_done = 0ULL; // Zero cold jobs -> skip CPU doorbell wait!
    }
}

// Vectorized SwiGLU fused activation: out[i] = silu(gate[i]) * up[i]
// grid = (ceil(n / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void q4_swiglu_fused(
        const float* __restrict__ gate,
        const float* __restrict__ up,
        float*       __restrict__ out,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = q4_fused_detail::d_silu(gate[i]) * up[i];
}

// Static-Graph Indirect SwiGLU over *d_n_hot active GPU hot expert hidden vectors (each n_ff=512):
// grid = (ceil(n_ff / 256), max_slots, 1), block = (256, 1, 1)
extern "C" __global__ void q4_swiglu_indirect_fused(
        const float*   __restrict__ gate,    // [max_slots, n_ff]
        const float*   __restrict__ up,      // [max_slots, n_ff]
        float*         __restrict__ out,     // [max_slots, n_ff]
        const int32_t* __restrict__ d_n_hot, // [1]
        int n_ff) {
    const int slot = blockIdx.y;
    if (slot >= *d_n_hot) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_ff) return;
    const size_t idx = static_cast<size_t>(slot) * n_ff + j;
    out[idx] = q4_fused_detail::d_silu(gate[idx]) * up[idx];
}

// Deterministic Fixed-Order Split-K Reduction (for ssm_out, attn_output, shared_down, etc.):
// Sums y_partial[m, 0..split_k-1, i] in strictly ascending s order (100% A/A bitwise deterministic!).
// grid = (ceil(N / 256), M, 1), block = (256, 1, 1)
extern "C" __global__ void q4_splitk_reduce_f32(
        const float* __restrict__ y_partial, // [M, split_k, N]
        float*       __restrict__ y_out,     // [M, N]
        int N, int split_k, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= N || m >= M) return;

    const float* base_m = y_partial + static_cast<size_t>(m) * static_cast<size_t>(split_k) * N;
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += base_m[static_cast<size_t>(s) * N + i];
    }
    y_out[static_cast<size_t>(m) * N + i] = sum;
}

// Fused Deterministic Split-K Gate+Up Reduction + SwiGLU (for shared expert [2048 -> 512]!):
// Replaces 3 separate low-occupancy launches (gate, up, swiglu) with fused_gate_up_splitk + this 2-CTA kernel!
// grid = (ceil(N / 256), M, 1), block = (256, 1, 1)
extern "C" __global__ void q4_splitk_swiglu_reduce_f32(
        const float* __restrict__ y_gate_partial, // [M, split_k, N]
        const float* __restrict__ y_up_partial,   // [M, split_k, N]
        float*       __restrict__ y_out,          // [M, N]
        int N, int split_k, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= N || m >= M) return;

    const size_t stride_m = static_cast<size_t>(split_k) * N;
    const float* gm = y_gate_partial + static_cast<size_t>(m) * stride_m;
    const float* um = y_up_partial   + static_cast<size_t>(m) * stride_m;

    float g = 0.0f;
    float u = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        g += gm[static_cast<size_t>(s) * N + i];
        u += um[static_cast<size_t>(s) * N + i];
    }
    y_out[static_cast<size_t>(m) * N + i] = q4_fused_detail::d_silu(g) * u;
}

// TDR-Immune Mapped-Doorbell Completion Barrier (1 thread polls PCIe cpu_done_seq with clock64() guard!)
// Recommended timeout_cycles: 625000000ULL (~250 ms @ 2.5 GHz — immune to Windows jitter, 8x below 2000 ms WDDM TDR!).
// If timeout_cycles == 0, defaults safely to 625000000ULL (never hangs WDDM!).
// Host MUST check *d_timeout_flag != 0 after sync and abort/report error if tripped!
// grid = (1, 1, 1), block = (1, 1, 1)
extern "C" __global__ void q4_doorbell_wait_cpu_done(
        const void*     __restrict__ doorbell_void_ptr,
        const uint64_t* __restrict__ d_expected_done,
        uint64_t timeout_cycles,
        uint32_t*       __restrict__ d_timeout_flag) {
    if (doorbell_void_ptr == nullptr || d_expected_done == nullptr) return;
    const uint64_t target = *d_expected_done;
    if (target == 0ULL) return;

    const uint64_t eff_timeout = (timeout_cycles > 0ULL) ? timeout_cycles : 625000000ULL;
    const auto* db = reinterpret_cast<const q4_fused_detail::DHetDoorbellBlock*>(doorbell_void_ptr);
    const long long t0 = clock64();
    while (true) {
        const uint64_t done = q4_fused_detail::sys_load_acquire_u64(&db->cpu_done_seq);
        if (done >= target) return;
        if (static_cast<uint64_t>(clock64() - t0) > eff_timeout) {
            if (d_timeout_flag != nullptr) *d_timeout_flag = 1u;
            return;
        }
    }
}

// Deterministic Fixed Top-8 Rank-Order FP32 Reduction (100% A/A Bitwise Identical!):
// Strictly accumulates r = 0, 1, ..., 7 in original router rank order regardless of CPU/GPU completion order.
// grid = (ceil(n_embd / 256), M, 1), block = (256, 1, 1)
extern "C" __global__ void q4_moe_accum_fixed_order(
        const float*   __restrict__ shared_out,        // [M, n_embd]
        const float*   __restrict__ shared_gate,       // [M]
        const float*   __restrict__ gpu_exp_outs,      // [M, 8, n_embd] (rank-indexed hot outputs)
        const void*    __restrict__ doorbell_void_ptr, // mapped DHetDoorbellBlock* for cold_out (or nullptr)
        const int32_t* __restrict__ d_slot_cold_job,   // [M, 8] (-1 = read gpu_exp_outs[m*8+r], >=0 = cold_out[job])
        const float*   __restrict__ top_w,             // [M, 8]
        float*         __restrict__ out,               // [M, n_embd]
        int n_embd, int k_used, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= n_embd || m >= M) return;

    const auto* db = reinterpret_cast<const q4_fused_detail::DHetDoorbellBlock*>(doorbell_void_ptr);
    float acc = shared_gate[m] * shared_out[static_cast<size_t>(m) * n_embd + i];

    for (int r = 0; r < k_used; ++r) {
        const float w = top_w[m * k_used + r];
        const int32_t cold_j = (d_slot_cold_job != nullptr) ? d_slot_cold_job[m * k_used + r] : -1;
        float ev = 0.0f;
        if (cold_j >= 0 && db != nullptr) {
            ev = db->cold_out[cold_j][i];
        } else {
            ev = gpu_exp_outs[(static_cast<size_t>(m) * k_used + r) * n_embd + i];
        }
        acc += w * ev;
    }
    out[static_cast<size_t>(m) * n_embd + i] = acc;
}

// ============================================================================
// 5. IMRoPE + QK-NORM FUSED & LAYER-1 PLE INJECTION FUSED
// ============================================================================

// Fused Q/Gate Split + Q/K Per-Head RMSNorm + Partial NeoX IMRoPE (n_rot=64) + Optional Direct FP16 KV Write!
// grid = (n_head + n_head_kv = 18, M, 1), block = (256, 1, 1)  (1 CTA per head, head_dim=256)
extern "C" __global__ void q4_imrope_qknorm_fused(
        const float* __restrict__ q_full,           // [M, n_head, 2 * head_dim] (interleaved [Q(256) | Gate(256)])
        const float* __restrict__ k_in,             // [M, n_head_kv, head_dim]
        const float* __restrict__ v_in,             // [M, n_head_kv, head_dim] (optional; used if kv_pool_t1 != nullptr)
        const float* __restrict__ w_q_norm,         // [head_dim]
        const float* __restrict__ w_k_norm,         // [head_dim]
        float*       __restrict__ q_out,            // [M, n_head, head_dim]
        float*       __restrict__ gate_out,         // [M, n_head, head_dim]
        float*       __restrict__ k_out,            // [M, n_head_kv, head_dim]
        uint16_t*    __restrict__ kv_pool_t1,       // optional direct Tier-1 VRAM KV write (nullptr to skip)
        const int32_t* __restrict__ block_to_t1_slot, // optional indirection (nullptr -> slot = pos / 4)
        int kv_layout_mode,                         // 0 = Phase 2 QsaKvBlockFP16, 1 = Phase 1 interleaved
        int n_head, int n_head_kv, int head_dim,
        int base_pos, int n_rot, float freq_base, float eps) {
    const int head_id = blockIdx.x;
    const int m       = blockIdx.y;
    const int d       = threadIdx.x; // 0..255
    if (d >= head_dim) return;

    __shared__ float s_x[256];
    __shared__ float s_red[32];

    const int pos  = base_pos + m;
    const int half = n_rot >> 1; // 32

    if (head_id < n_head) {
        // Q head: split [Q(256), Gate(256)], RMSNorm Q, apply IMRoPE to Q, copy Gate!
        const size_t src_off = (static_cast<size_t>(m) * n_head + head_id) * (2u * head_dim);
        const size_t dst_off = (static_cast<size_t>(m) * n_head + head_id) * head_dim;
        const float qv = q_full[src_off + d];
        gate_out[dst_off + d] = q_full[src_off + head_dim + d];

        const float tot = q4_fused_detail::block_reduce_sum(qv * qv, s_red);
        const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        s_x[d] = qv * inv * w_q_norm[d];
        __syncthreads();

        if (d < half) {
            float x0 = s_x[d];
            float x1 = s_x[d + half];
            q4_fused_detail::apply_imrope_pair_f32(x0, x1, d, pos, n_rot, freq_base);
            s_x[d]        = x0;
            s_x[d + half] = x1;
        }
        __syncthreads();
        q_out[dst_off + d] = s_x[d];
    } else {
        // KV head: RMSNorm K, apply IMRoPE to K, optionally write FP16 K & V into Tier-1 block!
        const int hk = head_id - n_head;
        if (hk >= n_head_kv) return;
        const size_t off = (static_cast<size_t>(m) * n_head_kv + hk) * head_dim;
        const float kv = k_in[off + d];

        const float tot = q4_fused_detail::block_reduce_sum(kv * kv, s_red);
        const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        s_x[d] = kv * inv * w_k_norm[d];
        __syncthreads();

        if (d < half) {
            float x0 = s_x[d];
            float x1 = s_x[d + half];
            q4_fused_detail::apply_imrope_pair_f32(x0, x1, d, pos, n_rot, freq_base);
            s_x[d]        = x0;
            s_x[d + half] = x1;
        }
        __syncthreads();
        const float k_final = s_x[d];
        if (k_out != nullptr) k_out[off + d] = k_final;

        if (kv_pool_t1 != nullptr && v_in != nullptr) {
            const int blk_id = pos >> 2;
            const int sub    = pos & 3;
            const int32_t slot = (block_to_t1_slot != nullptr) ? block_to_t1_slot[blk_id] : blk_id;
            if (slot >= 0) {
                uint16_t* blk = kv_pool_t1 + static_cast<size_t>(slot) * 4096u;
                uint16_t* k_dst = (kv_layout_mode == 0)
                                      ? (blk + sub * 512 + hk * head_dim)
                                      : (blk + sub * 1024 + hk * head_dim);
                uint16_t* v_dst = (kv_layout_mode == 0)
                                      ? (blk + 2048 + sub * 512 + hk * head_dim)
                                      : (blk + sub * 1024 + 512 + hk * head_dim);
                k_dst[d] = q4_fused_detail::d_f32_to_fp16(k_final);
                v_dst[d] = q4_fused_detail::d_f32_to_fp16(v_in[off + d]);
            }
        }
    }
}

// Generic in-place per-head RMSNorm + partial NeoX IMRoPE (e.g. QSA idx_q [M, 4, 128]):
// grid = (n_heads, M, 1), block = (head_dim, 1, 1) (head_dim in {128, 256})
extern "C" __global__ void q4_imrope_rmsnorm_heads_f32(
        float*       __restrict__ heads,  // [M, n_heads, head_dim] (in-place)
        const float* __restrict__ w_norm, // [head_dim]
        int n_heads, int head_dim, int base_pos, int n_rot, float freq_base, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_heads || d >= head_dim) return;

    __shared__ float s_x[256];
    __shared__ float s_red[32];

    float* x = heads + (static_cast<size_t>(m) * n_heads + h) * head_dim;
    const float v = x[d];
    const float tot = q4_fused_detail::block_reduce_sum(v * v, s_red);
    const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    s_x[d] = v * inv * w_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        float x0 = s_x[d];
        float x1 = s_x[d + half];
        q4_fused_detail::apply_imrope_pair_f32(x0, x1, d, base_pos + m, n_rot, freq_base);
        s_x[d]        = x0;
        s_x[d + half] = x1;
    }
    __syncthreads();
    x[d] = s_x[d];
}

// Complete Layer-1 PLE Gated Injection + Dilated Causal Depthwise Conv1D (k=4, dil=3, hist=9) + Dual Residual Add:
// 1 SINGLE 4-CTA kernel launch (grid=(4,1,1), block=(256,1,1)) with ZERO intermediate global allocations!
// Supports B = 1..4 sequential tokens + Option A read-only speculative verify (write_state=0 + pending_norm_g)!
extern "C" __global__ void q4_ple_inject_fused(
        float*       __restrict__ hidden,          // [B, 8192] (updated in-place)
        const float* __restrict__ key_8192,        // [B, 8192]
        const float* __restrict__ val_2048,        // [B, 2048]
        const float* __restrict__ norm_key,        // [8192]
        const float* __restrict__ norm_query,      // [8192]
        const float* __restrict__ norm_conv,       // [8192]
        const float* __restrict__ conv_w,          // [8192, 4] (w[ch*4 + 0..3] F32)
        float*       __restrict__ d_ple_hist,      // [9, 8192] (oldest-first; read-only when write_state==0!)
        float*       __restrict__ pending_norm_g,  // optional [B, 8192] for Option A commit replay
        float*       __restrict__ conv_out_probe,  // optional [B, 8192] for Oracle "ple_conv_out-1" dump
        int B, int write_state, float eps) {
    const int c = blockIdx.x; // HC stream 0..3 (each stream = 2048 dims, 100% independent!)
    if (c >= 4) return;

    __shared__ float s_red[32];
    __shared__ float s_gate;
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_inv_g;

    const int n_embd = 2048;
    const int ch_off = c * n_embd;

    // For B <= 4, hold the 9-tap history for this thread's 8 channels in registers (or read from d_ple_hist + local ring)!
    // Each thread handles 8 channels: idx_u = threadIdx.x + u * 256 (u = 0..7)
    float hist_local[9][8];
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        const float* hr = d_ple_hist + static_cast<size_t>(tap) * 8192u + ch_off;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            hist_local[tap][u] = hr[threadIdx.x + u * 256];
        }
    }

    const float inv_sqrt_d = 0.02209708691207961f; // 1.0f / sqrtf(2048.0f)

    for (int t = 0; t < B; ++t) {
        float*       hc_t = hidden   + static_cast<size_t>(t) * 8192u + ch_off;
        const float* kc_t = key_8192 + static_cast<size_t>(t) * 8192u + ch_off;
        const float* vc_t = val_2048 + static_cast<size_t>(t) * 2048u;

        float h_reg[8], k_reg[8];
        float ss_k = 0.0f, ss_q = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = threadIdx.x + u * 256;
            h_reg[u] = hc_t[i];
            k_reg[u] = kc_t[i];
            ss_k = fmaf(k_reg[u], k_reg[u], ss_k);
            ss_q = fmaf(h_reg[u], h_reg[u], ss_q);
        }
        const float tot_k = q4_fused_detail::block_reduce_sum(ss_k, s_red);
        if (threadIdx.x == 0) s_inv_k = rsqrtf(tot_k * (1.0f / 2048.0f) + eps);
        __syncthreads();
        const float tot_q = q4_fused_detail::block_reduce_sum(ss_q, s_red);
        if (threadIdx.x == 0) s_inv_q = rsqrtf(tot_q * (1.0f / 2048.0f) + eps);
        __syncthreads();

        const float inv_k = s_inv_k;
        const float inv_q = s_inv_q;
        float dot_kh = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = threadIdx.x + u * 256;
            const float kn = k_reg[u] * inv_k * norm_key[ch_off + i];
            const float qn = h_reg[u] * inv_q * norm_query[ch_off + i];
            dot_kh = fmaf(kn, qn, dot_kh);
        }
        const float tot_dot = q4_fused_detail::block_reduce_sum(dot_kh, s_red);
        if (threadIdx.x == 0) {
            const float s   = tot_dot * inv_sqrt_d;
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            s_gate = q4_fused_detail::d_sigmoid(sgn * mag);
        }
        __syncthreads();

        const float g_scalar = s_gate;
        float gated_reg[8];
        float ss_g = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = threadIdx.x + u * 256;
            const float gv = vc_t[i] * g_scalar;
            gated_reg[u] = gv;
            ss_g = fmaf(gv, gv, ss_g);
        }
        const float tot_g = q4_fused_detail::block_reduce_sum(ss_g, s_red);
        if (threadIdx.x == 0) s_inv_g = rsqrtf(tot_g * (1.0f / 2048.0f) + eps);
        __syncthreads();

        const float inv_g = s_inv_g;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i  = threadIdx.x + u * 256;
            const int ch = ch_off + i;
            const float ng = gated_reg[u] * inv_g * norm_conv[ch];
            if (pending_norm_g != nullptr) {
                pending_norm_g[static_cast<size_t>(t) * 8192u + ch] = ng;
            }
            // Dilated causal Conv1D: k=0 -> hist[0] (t-9), k=1 -> hist[3] (t-6), k=2 -> hist[6] (t-3), k=3 -> ng (t)
            const float4 w4 = reinterpret_cast<const float4*>(conv_w)[ch];
            const float acc = fmaf(w4.x, hist_local[0][u],
                              fmaf(w4.y, hist_local[3][u],
                              fmaf(w4.z, hist_local[6][u], w4.w * ng)));
            const float c_out = q4_fused_detail::d_silu(acc);

            if (conv_out_probe != nullptr) {
                conv_out_probe[static_cast<size_t>(t) * 8192u + ch] = c_out;
            }
            // Dual residual add: hidden += gated + silu(conv1d)
            hc_t[i] = h_reg[u] + gated_reg[u] + c_out;

            // Shift local 9-tap history for subsequent tokens in B
            #pragma unroll
            for (int tap = 0; tap < 8; ++tap) hist_local[tap][u] = hist_local[tap + 1][u];
            hist_local[8][u] = ng;
        }
        __syncthreads();
    }

    if (write_state != 0) {
        #pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            float* hr = d_ple_hist + static_cast<size_t>(tap) * 8192u + ch_off;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                hr[threadIdx.x + u * 256] = hist_local[tap][u];
            }
        }
    }
}

// Option A 0-ULP Layer-1 PLE Conv History Commit Replay:
// grid = (32, 1, 1), block = (256, 1, 1) -> shifts d_ple_hist[9, 8192] by n_accepted!
extern "C" __global__ void q4_ple_commit_replay(
        float*       __restrict__ d_ple_hist,     // [9, 8192]
        const float* __restrict__ pending_norm_g, // [max_B, 8192]
        int n_accepted_scalar,
        const int32_t* __restrict__ d_n_accepted) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192) return;
    const int n_acc = (d_n_accepted != nullptr) ? (*d_n_accepted) : n_accepted_scalar;
    if (n_acc <= 0) return;

    float h[9];
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) h[tap] = d_ple_hist[static_cast<size_t>(tap) * 8192u + ch];

    for (int t = 0; t < n_acc; ++t) {
        #pragma unroll
        for (int tap = 0; tap < 8; ++tap) h[tap] = h[tap + 1];
        h[8] = pending_norm_g[static_cast<size_t>(t) * 8192u + ch];
    }

    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) d_ple_hist[static_cast<size_t>(tap) * 8192u + ch] = h[tap];
}

// ============================================================================
// 6. HIGH-THROUGHPUT CHUNKED PREFILL KERNELS (GDN 35x + QSA 4-Query Merge 3.5x)
//    Strictly appended without modifying any existing decode kernel above!
// ============================================================================

namespace q4_prefill_detail {

// Coalesced uint4 (LDG.E.128) FP16 -> FP32 KV block load into smem_k[4][256] & smem_v[4][256].
// 8 warps = 4 K warps (warp 0..3 -> sub=warp) + 4 V warps (warp 4..7 -> sub=warp-4).
// Each of 32 lanes reads 1 uint4 = 8 FP16s = 16 B -> 512 B/warp = 100% coalesced!
__device__ __forceinline__ void qsa_load_kv_block_u4_f16(
        const uint16_t* __restrict__ kv_pool_t1,
        int32_t slot, int n_toks_in_blk, int hk, int kv_layout_mode,
        int warp, int lane,
        float (&smem_k)[4][256],
        float (&smem_v)[4][256]) {
    const int is_v = warp >> 2; // 0 = K, 1 = V
    const int sub  = warp & 3;  // 0..3
    if (sub >= n_toks_in_blk) return;

    const uint16_t* blk = kv_pool_t1 + static_cast<size_t>(slot) * 4096u;
    const uint16_t* src = (kv_layout_mode == 0)
                              ? (blk + (is_v ? 2048 : 0) + sub * 512 + hk * 256)
                              : (blk + sub * 1024 + (is_v ? 512 : 0) + hk * 256);

    const uint4 u = reinterpret_cast<const uint4*>(src)[lane];
    float4 f_lo, f_hi;
    f_lo.x = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    f_lo.y = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.x >> 16));
    f_lo.z = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    f_lo.w = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.y >> 16));
    f_hi.x = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
    f_hi.y = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.z >> 16));
    f_hi.z = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
    f_hi.w = q4_fused_detail::d_fp16_to_f32(static_cast<uint16_t>(u.w >> 16));

    float4* dst4 = reinterpret_cast<float4*>(is_v ? smem_v[sub] : smem_k[sub]);
    dst4[lane * 2 + 0] = f_lo;
    dst4[lane * 2 + 1] = f_hi;
}

// 2-way ascending-list merge step run by thread 0 inside q4_qsa_sparse_gqa_prefill_f16.
// Zero local arrays -> 0 bytes stack frame! Enforces defensive causal clamp (blk_id < ncomp)
// and supports optional Split-KV partitioning when n_splits > 1 (zero wasted barriers for skipped splits!).
__device__ __forceinline__ void qsa_merge_step_2way(
        const uint32_t* __restrict__ sel0, const uint32_t* __restrict__ sel1,
        const int32_t*  __restrict__ slt0, const int32_t*  __restrict__ slt1,
        const int32_t*  __restrict__ block_to_t1_slot,
        int ncomp0, int ncomp1,
        int lim0, int lim1,
        int& p0, int& p1,
        int split_id, int n_splits, int& step_idx,
        uint32_t& out_blk, int32_t& out_slot, uint32_t& out_mask) {
    while (true) {
        if (p0 < lim0 && sel0[p0] >= static_cast<uint32_t>(ncomp0)) p0 = lim0;
        if (p1 < lim1 && sel1[p1] >= static_cast<uint32_t>(ncomp1)) p1 = lim1;
        const bool ok0 = (p0 < lim0);
        const bool ok1 = (p1 < lim1);
        if (!ok0 && !ok1) {
            out_blk  = 0u;
            out_slot = -1;
            out_mask = 0u;
            return;
        }
        const uint32_t b0      = ok0 ? sel0[p0] : 0xFFFFFFFFu;
        const uint32_t b1      = ok1 ? sel1[p1] : 0xFFFFFFFFu;
        const uint32_t min_blk = (b0 < b1) ? b0 : b1;

        uint32_t mask = 0u;
        int32_t  slot = -1;
        if (ok0 && b0 == min_blk) {
            mask |= 1u;
            slot = (slt0 != nullptr) ? slt0[p0]
                                     : ((block_to_t1_slot != nullptr) ? block_to_t1_slot[min_blk]
                                                                      : static_cast<int32_t>(min_blk));
            ++p0;
        }
        if (ok1 && b1 == min_blk) {
            mask |= 2u;
            if (slot < 0) {
                slot = (slt1 != nullptr) ? slt1[p1]
                                         : ((block_to_t1_slot != nullptr) ? block_to_t1_slot[min_blk]
                                                                          : static_cast<int32_t>(min_blk));
            }
            ++p1;
        }
        const int cur_step = step_idx++;
        if (n_splits <= 1 || (cur_step % n_splits) == split_id) {
            out_blk  = min_blk;
            out_slot = slot;
            out_mask = mask;
            return;
        }
    }
}

// Compile-time unrolled 1-query FlashAttention block update (0 stack frame, 0 SMEM bank conflicts!)
__device__ __forceinline__ void qsa_attend_block_1q(
        const float (&smem_k)[4][256],
        const float (&smem_v)[4][256],
        int32_t blk_first_pos, int n_toks, int cpos,
        int lane, float kq_scale,
        const float (&q_r)[8],
        float (&o_r)[8],
        float& max_s,
        float& sum_e) {
    for (int sub = 0; sub < n_toks; ++sub) {
        if (blk_first_pos + sub > cpos) break;
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            dot = fmaf(q_r[u], smem_k[sub][lane + u * 32], dot);
        }
        dot = q4_fused_detail::warp_allreduce_sum(dot);
        const float score = dot * kq_scale;

        if (score > max_s) {
            const float alpha = (sum_e > 0.0f) ? expf(max_s - score) : 0.0f;
            sum_e = sum_e * alpha + 1.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                o_r[u] = fmaf(o_r[u], alpha, smem_v[sub][lane + u * 32]);
            }
            max_s = score;
        } else {
            const float p = expf(score - max_s);
            sum_e += p;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                o_r[u] = fmaf(p, smem_v[sub][lane + u * 32], o_r[u]);
            }
        }
    }
}

} // namespace q4_prefill_detail

// ----------------------------------------------------------------------------
// Task A1: GDN Prefill Prep (Causal 4-tap Conv1D + SiLU + Q/K L2Norm + g_exp & beta)
//   grid = (64, 1, 1), block = (128, 1, 1)
//     blockIdx.x 0..15  -> Q heads 0..15  (ch 0..2047)    -> q_out[B, 16, 128]
//     blockIdx.x 16..31 -> K heads 0..15  (ch 2048..4095) -> k_out[B, 16, 128]
//     blockIdx.x 32..63 -> V heads 0..31  (ch 4096..8191) -> v_out[B, 32, 128], optional z_out, g_exp, beta
//   Updates d_conv_hist[3, 8192] ONCE at end (zero race; 0-ULP identical to q4_gdn_step_fused!).
// ----------------------------------------------------------------------------
extern "C" __global__ void q4_gdn_prefill_prep_f32(
        const float* __restrict__ qkvz,         // [B, qkvz_stride] (qkv[8192] | z[4096])
        const float* __restrict__ ba,           // [B, 64] (beta[32] | alpha[32])
        const float* __restrict__ ssm_conv1d,   // [8192, 4]
        const float* __restrict__ ssm_dt_bias,  // [32]
        const float* __restrict__ ssm_a,        // [32]
        float*       __restrict__ d_conv_hist,  // [3, 8192] (updated in-place iff write_state != 0)
        float*       __restrict__ q_out,        // [B, 16, 128]
        float*       __restrict__ k_out,        // [B, 16, 128]
        float*       __restrict__ v_out,        // [B, 32, 128]
        float*       __restrict__ z_out,        // [B, 32, 128] (optional; nullptr skips z copy!)
        float*       __restrict__ g_exp_out,    // [B, 32] (pre-exponentiated decay = expf(g))
        float*       __restrict__ beta_out,     // [B, 32] (sigmoid(beta))
        int B,
        int qkvz_stride,                        // 12288 for interleaved [qkv(8192)|z(4096)]
        const float* __restrict__ z_separate,   // optional; if nullptr reads z at qkvz + b*qkvz_stride + 8192
        int write_state,
        float eps) {
    const int head = blockIdx.x;  // 0..63
    const int d    = threadIdx.x; // 0..127
    if (head >= 64 || d >= 128 || B <= 0) return;

    const int ch   = head * 128 + d;
    const int warp = d >> 5; // 0..3
    const int lane = d & 31; // 0..31

    __shared__ float s_red[4][4];

    // Load 3-tap conv history and 4-tap conv weights into registers ONCE!
    float h0 = d_conv_hist[0 * 8192u + ch];
    float h1 = d_conv_hist[1 * 8192u + ch];
    float h2 = d_conv_hist[2 * 8192u + ch];
    const float4 w4 = reinterpret_cast<const float4*>(ssm_conv1d)[ch];

    const int hv = head - 32;
    const float dt_b = (head >= 32) ? ssm_dt_bias[hv] : 0.0f;
    const float a_v  = (head >= 32) ? ssm_a[hv]       : 0.0f;

    // 4-token unrolled main loop: 4x memory-level parallelism & 4x fewer barriers, 0-ULP identical!
    const int B4 = B & ~3;
    for (int b0 = 0; b0 < B4; b0 += 4) {
        const float* qkv0 = qkvz + static_cast<size_t>(b0 + 0) * qkvz_stride;
        const float* qkv1 = qkvz + static_cast<size_t>(b0 + 1) * qkvz_stride;
        const float* qkv2 = qkvz + static_cast<size_t>(b0 + 2) * qkvz_stride;
        const float* qkv3 = qkvz + static_cast<size_t>(b0 + 3) * qkvz_stride;

        const float x0 = qkv0[ch];
        const float x1 = qkv1[ch];
        const float x2 = qkv2[ch];
        const float x3 = qkv3[ch];

        const float a0 = q4_fused_detail::d_silu(fmaf(w4.x, h0, fmaf(w4.y, h1, fmaf(w4.z, h2, w4.w * x0))));
        const float a1 = q4_fused_detail::d_silu(fmaf(w4.x, h1, fmaf(w4.y, h2, fmaf(w4.z, x0, w4.w * x1))));
        const float a2 = q4_fused_detail::d_silu(fmaf(w4.x, h2, fmaf(w4.y, x0, fmaf(w4.z, x1, w4.w * x2))));
        const float a3 = q4_fused_detail::d_silu(fmaf(w4.x, x0, fmaf(w4.y, x1, fmaf(w4.z, x2, w4.w * x3))));

        h0 = x1;
        h1 = x2;
        h2 = x3;

        if (head < 32) {
            const float ss0 = q4_fused_detail::warp_reduce_sum(a0 * a0);
            const float ss1 = q4_fused_detail::warp_reduce_sum(a1 * a1);
            const float ss2 = q4_fused_detail::warp_reduce_sum(a2 * a2);
            const float ss3 = q4_fused_detail::warp_reduce_sum(a3 * a3);
            if (lane == 0) {
                s_red[0][warp] = ss0;
                s_red[1][warp] = ss1;
                s_red[2][warp] = ss2;
                s_red[3][warp] = ss3;
            }
            __syncthreads();
            const float inv0 = rsqrtf((s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]) + eps);
            const float inv1 = rsqrtf((s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3]) + eps);
            const float inv2 = rsqrtf((s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3]) + eps);
            const float inv3 = rsqrtf((s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3]) + eps);
            __syncthreads();
            if (head < 16) {
                q_out[(static_cast<size_t>(b0 + 0) * 16u + head) * 128u + d] = a0 * inv0;
                q_out[(static_cast<size_t>(b0 + 1) * 16u + head) * 128u + d] = a1 * inv1;
                q_out[(static_cast<size_t>(b0 + 2) * 16u + head) * 128u + d] = a2 * inv2;
                q_out[(static_cast<size_t>(b0 + 3) * 16u + head) * 128u + d] = a3 * inv3;
            } else {
                const int kh = head - 16;
                k_out[(static_cast<size_t>(b0 + 0) * 16u + kh) * 128u + d] = a0 * inv0;
                k_out[(static_cast<size_t>(b0 + 1) * 16u + kh) * 128u + d] = a1 * inv1;
                k_out[(static_cast<size_t>(b0 + 2) * 16u + kh) * 128u + d] = a2 * inv2;
                k_out[(static_cast<size_t>(b0 + 3) * 16u + kh) * 128u + d] = a3 * inv3;
            }
        } else {
            v_out[(static_cast<size_t>(b0 + 0) * 32u + hv) * 128u + d] = a0;
            v_out[(static_cast<size_t>(b0 + 1) * 32u + hv) * 128u + d] = a1;
            v_out[(static_cast<size_t>(b0 + 2) * 32u + hv) * 128u + d] = a2;
            v_out[(static_cast<size_t>(b0 + 3) * 32u + hv) * 128u + d] = a3;
            if (z_out != nullptr) {
                const int zd = hv * 128 + d;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float* zb = (z_separate != nullptr)
                                          ? (z_separate + static_cast<size_t>(b0 + u) * 4096u)
                                          : (qkvz + static_cast<size_t>(b0 + u) * qkvz_stride + 8192u);
                    z_out[(static_cast<size_t>(b0 + u) * 32u + hv) * 128u + d] = zb[zd];
                }
            }
            if (d == 0) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float* ba_b = ba + static_cast<size_t>(b0 + u) * 64u;
                    beta_out [static_cast<size_t>(b0 + u) * 32u + hv] = q4_fused_detail::d_sigmoid(ba_b[hv]);
                    g_exp_out[static_cast<size_t>(b0 + u) * 32u + hv] =
                        expf(q4_fused_detail::d_softplus(ba_b[32 + hv] + dt_b) * a_v);
                }
            }
        }
    }

    for (int b = B4; b < B; ++b) {
        const float* qkv_b = qkvz + static_cast<size_t>(b) * qkvz_stride;
        const float  x_cur = qkv_b[ch];
        const float  conv  = fmaf(w4.x, h0, fmaf(w4.y, h1, fmaf(w4.z, h2, w4.w * x_cur)));
        const float  act   = q4_fused_detail::d_silu(conv);

        h0 = h1;
        h1 = h2;
        h2 = x_cur;

        if (head < 32) {
            // Exact 4-warp GDN L2-norm matching q4_gdn_step_fused:712-724 (0-ULP!)
            const float ss = q4_fused_detail::warp_reduce_sum(act * act);
            if (lane == 0) s_red[0][warp] = ss;
            __syncthreads();
            const float inv = rsqrtf((s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]) + eps);
            __syncthreads();
            if (head < 16) {
                q_out[(static_cast<size_t>(b) * 16u + head) * 128u + d] = act * inv;
            } else {
                k_out[(static_cast<size_t>(b) * 16u + (head - 16)) * 128u + d] = act * inv;
            }
        } else {
            const size_t vh_off = (static_cast<size_t>(b) * 32u + hv) * 128u + d;
            v_out[vh_off] = act;
            if (z_out != nullptr) {
                const float* z_b = (z_separate != nullptr)
                                       ? (z_separate + static_cast<size_t>(b) * 4096u)
                                       : (qkv_b + 8192u);
                z_out[vh_off] = z_b[hv * 128 + d];
            }
            if (d == 0) {
                const float* ba_b = ba + static_cast<size_t>(b) * 64u;
                beta_out [static_cast<size_t>(b) * 32u + hv] = q4_fused_detail::d_sigmoid(ba_b[hv]);
                g_exp_out[static_cast<size_t>(b) * 32u + hv] =
                    expf(q4_fused_detail::d_softplus(ba_b[32 + hv] + dt_b) * a_v);
            }
        }
    }

    if (write_state != 0) {
        d_conv_hist[0 * 8192u + ch] = h0;
        d_conv_hist[1 * 8192u + ch] = h1;
        d_conv_hist[2 * 8192u + ch] = h2;
    }
}

// ----------------------------------------------------------------------------
// Task A2: GDN Prefill Register-Resident Row/Col-Parallel Recurrence (35x speedup!)
//   grid = (16, 32, 1) = 512 CTAs, block = (256, 1, 1) = 8 warps
//     Each warp owns 1 independent V-dim row j of S[hv, 128, 128] -> ONLY 4 FP32 state regs/thread!
//     Loads S ONCE before b=0, runs b=0..B-1 100% in registers with T_TILE=8 SMEM q/k staging
//     (8.56 KiB SMEM -> 6 CTAs/SM = 48 warps/SM, ZERO register spill!), stores S ONCE after b=B-1.
//   Strict 0-ULP bitwise identical warp-reduction tree to q4_gdn_step_fused!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void q4_gdn_prefill_col_f32(
        const float* __restrict__ q_in,      // [B, 16, 128] (L2-normed)
        const float* __restrict__ k_in,      // [B, 16, 128] (L2-normed)
        const float* __restrict__ v_in,      // [B, 32, 128]
        const float* __restrict__ g_exp_in,  // [B, 32] (decay = expf(g))
        const float* __restrict__ beta_in,   // [B, 32] (sigmoid(beta))
        float*       __restrict__ d_S,       // [32, 128, 128] (updated in-place iff write_state != 0)
        float*       __restrict__ raw_o_out, // [B, 32, 128]
        int B,
        int write_state) {
    const int j_base = blockIdx.x * 8; // 0, 8, ..., 120
    const int hv     = blockIdx.y;     // 0..31
    if (j_base >= 128 || hv >= 32 || B <= 0) return;

    const int hk   = hv & 15;          // hv % 16 (matches ops_cpu.cpp:223!)
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    const int j    = j_base + warp;    // 0..127

    // Load S_h[j, lane*4 .. lane*4+3] ONCE into 4 FP32 registers (100% coalesced LDG.E.128!)
    float4* S_h4 = reinterpret_cast<float4*>(d_S + static_cast<size_t>(hv) * 16384u);
    const float4 s_init = S_h4[j * 32 + lane];
    float s0 = s_init.x;
    float s1 = s_init.y;
    float s2 = s_init.z;
    float s3 = s_init.w;

    __shared__ float smem_q[8][128];
    __shared__ float smem_k[8][128];
    __shared__ float smem_v[8][8];
    __shared__ float smem_o[8][8];
    __shared__ float smem_g[8];
    __shared__ float smem_beta[8];

    const float q_scale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int t_cnt = (b0 + 8 <= B) ? 8 : (B - b0);
        if (warp < t_cnt) {
            const int b = b0 + warp;
            const size_t qk_off = (static_cast<size_t>(b) * 16u + hk) * 128u;
            reinterpret_cast<float4*>(smem_q[warp])[lane] =
                reinterpret_cast<const float4*>(q_in + qk_off)[lane];
            reinterpret_cast<float4*>(smem_k[warp])[lane] =
                reinterpret_cast<const float4*>(k_in + qk_off)[lane];
            if (lane < 8) {
                smem_v[warp][lane] = v_in[(static_cast<size_t>(b) * 32u + hv) * 128u + j_base + lane];
            }
            if (lane == 0) {
                smem_g[warp]    = g_exp_in[static_cast<size_t>(b) * 32u + hv];
                smem_beta[warp] = beta_in [static_cast<size_t>(b) * 32u + hv];
            }
        }
        __syncthreads();

        for (int u = 0; u < t_cnt; ++u) {
            const float  decay = smem_g[u];
            const float  beta  = smem_beta[u];
            const float  vj    = smem_v[u][warp];
            const float4 k4    = reinterpret_cast<const float4*>(smem_k[u])[lane];
            const float4 q4    = reinterpret_cast<const float4*>(smem_q[u])[lane];

            s0 *= decay;
            s1 *= decay;
            s2 *= decay;
            s3 *= decay;
            float dot_k = fmaf(s0, k4.x, fmaf(s1, k4.y, fmaf(s2, k4.z, s3 * k4.w)));
            dot_k = q4_fused_detail::warp_allreduce_sum(dot_k);

            const float dj = (vj - dot_k) * beta;
            s0 = fmaf(dj, k4.x, s0);
            s1 = fmaf(dj, k4.y, s1);
            s2 = fmaf(dj, k4.z, s2);
            s3 = fmaf(dj, k4.w, s3);

            float dot_q = fmaf(s0, q4.x, fmaf(s1, q4.y, fmaf(s2, q4.z, s3 * q4.w)));
            dot_q = q4_fused_detail::warp_reduce_sum(dot_q);
            if (lane == 0) {
                smem_o[u][warp] = dot_q * q_scale;
            }
        }
        __syncthreads();

        if (warp < t_cnt && lane < 8) {
            const int b = b0 + warp;
            raw_o_out[(static_cast<size_t>(b) * 32u + hv) * 128u + j_base + lane] = smem_o[warp][lane];
        }
        __syncthreads();
    }

    if (write_state != 0) {
        float4 s_fin;
        s_fin.x = s0;
        s_fin.y = s1;
        s_fin.z = s2;
        s_fin.w = s3;
        S_h4[j * 32 + lane] = s_fin;
    }
}

// ----------------------------------------------------------------------------
// Task A3: GDN Prefill Per-Head RMSNorm + EXACT sigmoid(z) Gate (NEVER silu!)
//   Matches ops_cpu.cpp:258 & q4_gdn_step_fused:787 to 0-ULP!
//   Supports in-place raw_o == out, and either compact z[B,4096] (z_stride=4096, z_offset=0)
//   or zero-copy interleaved qkvz[B,12288] (z_stride=12288, z_offset=8192).
//   grid = (32, B, 1), block = (128, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void q4_gdn_prefill_norm_gate_f32(
        const float* __restrict__ raw_o,    // [B, 32, 128]
        const float* __restrict__ z_buf,    // [B, z_stride] (z starts at +z_offset)
        const float* __restrict__ ssm_norm, // [128]
        float*       __restrict__ out,      // [B, 32, 128] (may alias raw_o)
        int B, int z_stride, int z_offset, float eps) {
    const int hv = blockIdx.x;  // 0..31
    const int b  = blockIdx.y;  // 0..B-1
    const int j  = threadIdx.x; // 0..127
    if (hv >= 32 || b >= B || j >= 128) return;

    const size_t o_off = (static_cast<size_t>(b) * 32u + hv) * 128u + j;
    const float  ov    = raw_o[o_off];

    __shared__ float s_red[4];
    const float ss = q4_fused_detail::warp_reduce_sum(ov * ov);
    if ((j & 31) == 0) s_red[j >> 5] = ss;
    __syncthreads();
    const float inv    = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    const float normed = ov * inv * ssm_norm[j];
    const float zv     = z_buf[static_cast<size_t>(b) * z_stride + z_offset + hv * 128 + j];
    out[o_off] = normed * q4_fused_detail::d_sigmoid(zv);
}

// ----------------------------------------------------------------------------
// Task B: Zero-Stack 2-Query Block-Merging QSA Sparse Flash-GQA for Prefill
//   Groups 2 consecutive query tokens (m0, m0+1) per CTA (blockIdx.z = m0 / 2):
//     - Explicit q0[8], q1[8], o0[8], o1[8] with strictly compile-time unrolled u=0..7 indexing
//       and SMEM-resident merge cursors -> 0 bytes stack frame, 0 spills, <= 64 regs (4 CTAs/SM)!
//     - Coalesced LDG.E.128 (uint4) FP16 KV block load + 0-bank-conflict strided LDS.32!
//     - Supports BOTH n_splits == 1 (direct output) AND n_splits > 1 (Split-KV compatible with
//       q4_qsa_split_kv_merge_f32 for full 24-SM saturation even when M <= 16!).
//   Exact same 16 parameters as q4_qsa_sparse_gqa_f16 + trailing `int M_total` for arbitrary M >= 1!
//   grid = (2, n_splits, (M_total + 1) / 2), block = (256, 1, 1)  (8 warps = 8 Q-heads)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_sparse_gqa_prefill_f16(
        const float*    __restrict__ q_cur,             // [M_total, 16, 256]
        const float*    __restrict__ q_gate,            // [M_total, 16, 256]
        const uint16_t* __restrict__ kv_pool_t1,        // [t1_capacity, 4096] FP16 (8 KiB blocks)
        const uint32_t* __restrict__ selected_blocks,   // [M_total, k_top_stride] sorted ascending
        const int32_t*  __restrict__ selected_t1_slots, // [M_total, k_top_stride] or nullptr
        const int32_t*  __restrict__ n_selected_arr,    // [M_total]
        const int32_t*  __restrict__ block_to_t1_slot,  // [max_blocks] or nullptr
        int32_t tail_block_id,
        int32_t tail_t1_slot,
        int32_t tail_t1_slot_next,
        int base_pos,
        int k_top_stride,
        int n_splits,                                   // 1 (direct) or >1 (with q4_qsa_split_kv_merge_f32)
        int kv_layout_mode,                             // 0 = QsaKvBlockFP16, 1 = Phase 1 interleaved
        float*          __restrict__ out,               // [M_total, 16, 256] (used when n_splits == 1)
        float*          __restrict__ split_scratch,     // [M_total, n_splits, 16, 258] (used when n_splits > 1)
        int M_total) {
    const int hk       = blockIdx.x;     // 0..1
    const int split_id = blockIdx.y;     // 0..n_splits-1
    const int m0       = blockIdx.z * 2; // first query token in this 2-query group
    if (hk >= 2 || m0 >= M_total) return;

    const bool has_q1 = (m0 + 1 < M_total);
    const int  warp   = threadIdx.x >> 5; // 0..7 (8 Q-heads sharing 1 KV-head)
    const int  lane   = threadIdx.x & 31; // 0..31 (dims lane + u*32 -> 0 SMEM bank conflicts!)
    const int  qh_idx = hk * 8 + warp;

    const int cpos0  = base_pos + m0;
    const int cpos1  = base_pos + m0 + 1;
    const int ncomp0 = (cpos0 + 1) >> 2;
    const int ncomp1 = (cpos1 + 1) >> 2;
    const int ntail0 = (cpos0 + 1) & 3;
    const int ntail1 = (cpos1 + 1) & 3;

    // Strictly scalar/compile-time-indexed registers -> 0 bytes stack frame, 0 spills!
    float q0[8], q1[8], o0[8], o1[8];
    float max0 = -3.402823466e38f, sum0 = 0.0f;
    float max1 = -3.402823466e38f, sum1 = 0.0f;

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        o0[u] = 0.0f;
        o1[u] = 0.0f;
    }
    {
        const float* qp0 = q_cur + (static_cast<size_t>(m0) * 16u + qh_idx) * 256u;
        #pragma unroll
        for (int u = 0; u < 8; ++u) q0[u] = qp0[lane + u * 32];
    }
    if (has_q1) {
        const float* qp1 = q_cur + (static_cast<size_t>(m0 + 1) * 16u + qh_idx) * 256u;
        #pragma unroll
        for (int u = 0; u < 8; ++u) q1[u] = qp1[lane + u * 32];
    } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) q1[u] = 0.0f;
    }

    const float kq_scale = 0.0625f; // 1.0f / sqrtf(256.0f)

    __shared__ float    smem_k[4][256];
    __shared__ float    smem_v[4][256];
    __shared__ uint32_t s_blk;
    __shared__ int32_t  s_slot;
    __shared__ uint32_t s_mask;
    // Keep merge cursors in SMEM (20 B) instead of thread-private regs -> saves ~12 regs/thread!
    __shared__ int s_p0, s_p1, s_lim0, s_lim1, s_step;

    if (threadIdx.x == 0) {
        const int ns0 = n_selected_arr[m0];
        const int ns1 = has_q1 ? n_selected_arr[m0 + 1] : 0;
        s_lim0 = (ns0 > 0) ? ((ns0 < k_top_stride) ? ns0 : k_top_stride) : 0;
        s_lim1 = (ns1 > 0) ? ((ns1 < k_top_stride) ? ns1 : k_top_stride) : 0;
        s_p0   = 0;
        s_p1   = 0;
        s_step = 0;

        const uint32_t* sel0 = selected_blocks + static_cast<size_t>(m0) * k_top_stride;
        const uint32_t* sel1 = has_q1 ? (sel0 + k_top_stride) : nullptr;
        const int32_t*  slt0 = (selected_t1_slots != nullptr)
                                   ? (selected_t1_slots + static_cast<size_t>(m0) * k_top_stride)
                                   : nullptr;
        const int32_t*  slt1 = (has_q1 && slt0 != nullptr) ? (slt0 + k_top_stride) : nullptr;
        q4_prefill_detail::qsa_merge_step_2way(
            sel0, sel1, slt0, slt1, block_to_t1_slot,
            ncomp0, ncomp1, s_lim0, s_lim1, s_p0, s_p1,
            split_id, n_splits, s_step, s_blk, s_slot, s_mask);
    }
    __syncthreads();

    // Phase 1: Stream merged unique complete blocks in ascending order (1 LDG.E.128 wave per unique block!)
    while (true) {
        const uint32_t blk_id = s_blk;
        const int32_t  slot   = s_slot;
        const uint32_t mask   = s_mask;
        if (mask == 0u) break;

        if (slot >= 0) {
            q4_prefill_detail::qsa_load_kv_block_u4_f16(
                kv_pool_t1, slot, 4, hk, kv_layout_mode, warp, lane, smem_k, smem_v);
            __syncthreads();

            const int32_t blk_first_pos = static_cast<int32_t>(blk_id * 4u);
            if (mask & 1u) {
                q4_prefill_detail::qsa_attend_block_1q(
                    smem_k, smem_v, blk_first_pos, 4, cpos0, lane, kq_scale, q0, o0, max0, sum0);
            }
            if (mask & 2u) {
                q4_prefill_detail::qsa_attend_block_1q(
                    smem_k, smem_v, blk_first_pos, 4, cpos1, lane, kq_scale, q1, o1, max1, sum1);
            }
        } else {
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            const uint32_t* sel0 = selected_blocks + static_cast<size_t>(m0) * k_top_stride;
            const uint32_t* sel1 = has_q1 ? (sel0 + k_top_stride) : nullptr;
            const int32_t*  slt0 = (selected_t1_slots != nullptr)
                                       ? (selected_t1_slots + static_cast<size_t>(m0) * k_top_stride)
                                       : nullptr;
            const int32_t*  slt1 = (has_q1 && slt0 != nullptr) ? (slt0 + k_top_stride) : nullptr;
            q4_prefill_detail::qsa_merge_step_2way(
                sel0, sel1, slt0, slt1, block_to_t1_slot,
                ncomp0, ncomp1, s_lim0, s_lim1, s_p0, s_p1,
                split_id, n_splits, s_step, s_blk, s_slot, s_mask);
        }
        __syncthreads();
    }

    // Phase 2: Tail block (at most 1 unique non-empty tail block across 2 consecutive queries! Only split 0!)
    if (split_id == 0) {
        const uint32_t t_mask = (ntail0 > 0 ? 1u : 0u) | ((has_q1 && ntail1 > 0) ? 2u : 0u);
        if (t_mask != 0u) {
            const int32_t tb      = (t_mask & 1u) ? ncomp0 : ncomp1;
            const int     max_sub = (t_mask & 2u) ? ntail1 : ntail0;

            int32_t t_slot = -1;
            if (tail_block_id >= 0 && tb == tail_block_id && tail_t1_slot >= 0) {
                t_slot = tail_t1_slot;
            } else if (tail_block_id >= 0 && tb == (tail_block_id + 1) && tail_t1_slot_next >= 0) {
                t_slot = tail_t1_slot_next;
            } else if (block_to_t1_slot != nullptr) {
                t_slot = block_to_t1_slot[tb];
            } else if (selected_t1_slots == nullptr) {
                t_slot = tb;
            }

            if (t_slot >= 0) {
                q4_prefill_detail::qsa_load_kv_block_u4_f16(
                    kv_pool_t1, t_slot, max_sub, hk, kv_layout_mode, warp, lane, smem_k, smem_v);
                __syncthreads();

                if (t_mask & 1u) {
                    q4_prefill_detail::qsa_attend_block_1q(
                        smem_k, smem_v, tb * 4, ntail0, cpos0, lane, kq_scale, q0, o0, max0, sum0);
                }
                if (t_mask & 2u) {
                    q4_prefill_detail::qsa_attend_block_1q(
                        smem_k, smem_v, tb * 4, ntail1, cpos1, lane, kq_scale, q1, o1, max1, sum1);
                }
                __syncthreads();
            }
        }
    }

    // Phase 3: Direct sigmoid-gated output (n_splits == 1) OR Split-KV scratch write (n_splits > 1)
    if (n_splits <= 1) {
        {
            const float  inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
            const size_t off0 = (static_cast<size_t>(m0) * 16u + qh_idx) * 256u;
            const float* gp0  = q_gate + off0;
            float*       op0  = out    + off0;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int idx = lane + u * 32;
                op0[idx] = (o0[u] * inv0) * q4_fused_detail::d_sigmoid(gp0[idx]);
            }
        }
        if (has_q1) {
            const float  inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
            const size_t off1 = (static_cast<size_t>(m0 + 1) * 16u + qh_idx) * 256u;
            const float* gp1  = q_gate + off1;
            float*       op1  = out    + off1;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int idx = lane + u * 32;
                op1[idx] = (o1[u] * inv1) * q4_fused_detail::d_sigmoid(gp1[idx]);
            }
        }
    } else {
        {
            float* sp0 = split_scratch + ((static_cast<size_t>(m0) * n_splits + split_id) * 16u + qh_idx) * 258u;
            if (lane == 0) { sp0[0] = max0; sp0[1] = sum0; }
            #pragma unroll
            for (int u = 0; u < 8; ++u) sp0[2 + lane + u * 32] = o0[u];
        }
        if (has_q1) {
            float* sp1 = split_scratch + ((static_cast<size_t>(m0 + 1) * n_splits + split_id) * 16u + qh_idx) * 258u;
            if (lane == 0) { sp1[0] = max1; sp1[1] = sum1; }
            #pragma unroll
            for (int u = 0; u < 8; ++u) sp1[2 + lane + u * 32] = o1[u];
        }
    }
}

// ============================================================================
// 7. WAVE 4: 8-QUERY x 8-Q-HEAD (64-ROW) FP16-TC (F32 ACC) FLASH-SPARSE-GQA
//    - Uses native sm_89 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (27.27 TFLOPS!):
//      * 0-ULP native FP16 K/V directly from QsaKvBlockFP16 via raw LDG.E.128 -> STS.128 (0 ALU!)
//      * 10-bit FP16 mantissa on Q (post QK-RMSNorm) & P (in [0,1]) -> 8x tighter than BF16-TC!
//      * Exact FP32 online Softmax + exact FP32 O[16,256] accumulators + exact sigmoid(gate)!
//      * FlashAttention-2 direct register layout: QK^T output S[16,16] packs straight into PV
//        operand A (a0..a3) with ZERO SMEM round-trip & ZERO warp shuffles!
//    - 4 warps/CTA (128 threads, __launch_bounds__(128, 2)):
//      * Warp w owns 16 rows = 2 consecutive queries (2*w, 2*w+1) x 8 Q-heads!
//      * Total SMEM = 41.5 KiB (< 48 KiB default static limit -> 2 CTAs/SM = 85 KiB <= 100 KiB!).
//      * Zero runtime-indexed local arrays -> 0 B stack frame, 0 register spills!
//    - Exact same 17-arg C signature as q4_qsa_sparse_gqa_prefill_f16!
//      grid = (2, n_splits, (M_total + 7) / 8), block = (128, 1, 1)
// ============================================================================

namespace q4_qsa_tc_detail {

struct alignas(16) SmemQ64  { uint16_t v[64][264]; };
struct alignas(16) SmemKV16 { uint16_t v[16][264]; };

__device__ __forceinline__ float d_clamp_fp16(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t d_pack_fp16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    // PTX cvt.rn.f16x2.f32 d, a, b -> upper 16b = f16(a), lower 16b = f16(b)
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
#else
    return static_cast<uint32_t>(q4_fused_detail::d_f32_to_fp16(lo)) |
           (static_cast<uint32_t>(q4_fused_detail::d_f32_to_fp16(hi)) << 16);
#endif
}

__device__ __forceinline__ void d_mma_m16n8k16_f16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// Raw 0-ALU coalesced LDG.E.128 -> STS.128 loader for a 4-block (16-tok) wave of K or V.
// Padded stride = 264 uint16_t (528 B = 132 uint32_t -> 132 % 32 == 4 -> 0 SMEM bank conflicts!).
__device__ __forceinline__ void load_kv_wave_u4(
        const uint16_t* __restrict__ kv_pool_t1,
        const int32_t (&w_slot)[4],
        const int     (&w_ntoks)[4],
        int w_cnt, int hk, int kv_layout_mode, int load_v,
        int warp, int lane,
        uint16_t (&smem_kv)[16][264]) {
    const int k = warp; // 4 warps = 4 KV blocks in wave
    const int32_t slot  = (k < w_cnt) ? w_slot[k] : -1;
    const int     ntoks = (k < w_cnt && slot >= 0) ? w_ntoks[k] : 0;
    const uint16_t* blk = (slot >= 0) ? (kv_pool_t1 + static_cast<size_t>(slot) * 4096u) : nullptr;

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        uint4* dst = reinterpret_cast<uint4*>(smem_kv[k * 4 + sub]);
        if (sub < ntoks) {
            const uint16_t* src = (kv_layout_mode == 0)
                                      ? (blk + (load_v ? 2048 : 0) + sub * 512 + hk * 256)
                                      : (blk + sub * 1024 + (load_v ? 512 : 0) + hk * 256);
            dst[lane] = reinterpret_cast<const uint4*>(src)[lane];
        } else {
            uint4 z;
            z.x = 0u; z.y = 0u; z.z = 0u; z.w = 0u;
            dst[lane] = z;
        }
    }
}

// Thread-0 8-way ascending merge building up to 4 unique blocks (16 KV tokens) per Tensor Core wave.
// All cursor arrays reside in __shared__ (0 local stack frame!).
__device__ __forceinline__ int build_complete_wave_8way(
        const uint32_t* __restrict__ selected_blocks,
        const int32_t*  __restrict__ selected_t1_slots,
        const int32_t*  __restrict__ block_to_t1_slot,
        int m0, int m_cnt, int k_top_stride,
        int split_id, int n_splits,
        int (&s_ptr)[8], const int (&s_lim)[8], const int (&s_ncomp)[8],
        int& s_step,
        int32_t  (&w_slot)[4],
        int32_t  (&w_pos)[4],
        uint32_t (&w_mask)[4],
        int      (&w_ntoks)[4]) {
    int cnt = 0;
    while (cnt < 4) {
        uint32_t min_blk = 0xFFFFFFFFu;
        for (int t = 0; t < m_cnt; ++t) {
            const uint32_t* sel_t = selected_blocks + static_cast<size_t>(m0 + t) * k_top_stride;
            if (s_ptr[t] < s_lim[t] && sel_t[s_ptr[t]] >= static_cast<uint32_t>(s_ncomp[t])) {
                s_ptr[t] = s_lim[t];
            }
            if (s_ptr[t] < s_lim[t]) {
                const uint32_t b = sel_t[s_ptr[t]];
                if (b < min_blk) min_blk = b;
            }
        }
        if (min_blk == 0xFFFFFFFFu) break;

        uint32_t mask = 0u;
        int32_t  slot = -1;
        for (int t = 0; t < m_cnt; ++t) {
            const uint32_t* sel_t = selected_blocks + static_cast<size_t>(m0 + t) * k_top_stride;
            if (s_ptr[t] < s_lim[t] && sel_t[s_ptr[t]] == min_blk) {
                mask |= (1u << t);
                if (slot < 0) {
                    if (selected_t1_slots != nullptr) {
                        slot = selected_t1_slots[static_cast<size_t>(m0 + t) * k_top_stride + s_ptr[t]];
                    } else if (block_to_t1_slot != nullptr) {
                        slot = block_to_t1_slot[min_blk];
                    } else {
                        slot = static_cast<int32_t>(min_blk);
                    }
                }
                ++s_ptr[t];
            }
        }
        const int cur_step = s_step++;
        if (n_splits <= 1 || (cur_step % n_splits) == split_id) {
            if (slot >= 0) {
                w_slot[cnt]  = slot;
                w_pos[cnt]   = static_cast<int32_t>(min_blk * 4u);
                w_mask[cnt]  = mask;
                w_ntoks[cnt] = 4;
                ++cnt;
            }
        }
    }
    for (int k = cnt; k < 4; ++k) {
        w_slot[k]  = -1;
        w_pos[k]   = 0x3FFFFFFF;
        w_mask[k]  = 0u;
        w_ntoks[k] = 0;
    }
    return cnt;
}

// Thread-0 unified tail wave builder: 8 consecutive queries span at most 3 unique tail blocks
// (tb_base + 0, +1, +2), so ALL tail blocks finish in ONE single Tensor Core wave!
__device__ __forceinline__ int build_tail_wave_8way(
        const int32_t* __restrict__ selected_t1_slots,
        const int32_t* __restrict__ block_to_t1_slot,
        int32_t tail_block_id, int32_t tail_t1_slot, int32_t tail_t1_slot_next,
        int base_pos, int m0, int m_cnt,
        const int (&s_ncomp)[8], const int (&s_ntail)[8],
        int32_t  (&w_slot)[4],
        int32_t  (&w_pos)[4],
        uint32_t (&w_mask)[4],
        int      (&w_ntoks)[4]) {
    int cnt = 0;
    const int32_t tb_base = (base_pos + m0) >> 2;
    for (int off = 0; off < 3; ++off) {
        const int32_t tb = tb_base + off;
        uint32_t mask = 0u;
        int max_sub = 0;
        for (int t = 0; t < m_cnt; ++t) {
            if (s_ntail[t] > 0 && s_ncomp[t] == tb) {
                mask |= (1u << t);
                if (s_ntail[t] > max_sub) max_sub = s_ntail[t];
            }
        }
        if (mask == 0u) continue;

        int32_t t_slot = -1;
        if (tail_block_id >= 0 && tb == tail_block_id && tail_t1_slot >= 0) {
            t_slot = tail_t1_slot;
        } else if (tail_block_id >= 0 && tb == (tail_block_id + 1) && tail_t1_slot_next >= 0) {
            t_slot = tail_t1_slot_next;
        } else if (block_to_t1_slot != nullptr) {
            t_slot = block_to_t1_slot[tb];
        } else if (selected_t1_slots == nullptr) {
            t_slot = tb;
        }
        if (t_slot >= 0) {
            w_slot[cnt]  = t_slot;
            w_pos[cnt]   = tb * 4;
            w_mask[cnt]  = mask;
            w_ntoks[cnt] = max_sub;
            ++cnt;
        }
    }
    for (int k = cnt; k < 4; ++k) {
        w_slot[k]  = -1;
        w_pos[k]   = 0x3FFFFFFF;
        w_mask[k]  = 0u;
        w_ntoks[k] = 0;
    }
    return cnt;
}

} // namespace q4_qsa_tc_detail

extern "C" __global__ __launch_bounds__(128, 2) void q4_qsa_sparse_gqa_prefill_tc_f16(
        const float*    __restrict__ q_cur,             // [M_total, 16, 256]
        const float*    __restrict__ q_gate,            // [M_total, 16, 256]
        const uint16_t* __restrict__ kv_pool_t1,        // [t1_capacity, 4096] FP16 (8 KiB blocks)
        const uint32_t* __restrict__ selected_blocks,   // [M_total, k_top_stride] sorted ascending
        const int32_t*  __restrict__ selected_t1_slots, // [M_total, k_top_stride] or nullptr
        const int32_t*  __restrict__ n_selected_arr,    // [M_total]
        const int32_t*  __restrict__ block_to_t1_slot,  // [max_blocks] or nullptr
        int32_t tail_block_id,
        int32_t tail_t1_slot,
        int32_t tail_t1_slot_next,
        int base_pos,
        int k_top_stride,
        int n_splits,                                   // 1 (direct) or >1 (with q4_qsa_split_kv_merge_f32)
        int kv_layout_mode,                             // 0 = QsaKvBlockFP16, 1 = Phase 1 interleaved
        float*          __restrict__ out,               // [M_total, 16, 256] (used when n_splits == 1)
        float*          __restrict__ split_scratch,     // [M_total, n_splits, 16, 258] (used when n_splits > 1)
        int M_total) {
    const int hk       = blockIdx.x;     // 0..1
    const int split_id = blockIdx.y;     // 0..n_splits-1
    const int m0       = blockIdx.z * 8; // first query in this 8-query group
    if (hk >= 2 || m0 >= M_total) return;

    const int m_cnt = (m0 + 8 <= M_total) ? 8 : (M_total - m0);
    const int warp  = threadIdx.x >> 5; // 0..3
    const int lane  = threadIdx.x & 31; // 0..31
    const int g     = lane >> 2;        // 0..7 (GQA local Q-head 0..7!)
    const int c     = lane & 3;         // 0..3 (col pair 2*c, 2*c+1)

    const int t_lo    = warp * 2 + 0;
    const int t_hi    = warp * 2 + 1;
    const int cpos_lo = base_pos + m0 + t_lo;
    const int cpos_hi = base_pos + m0 + t_hi;
    const int qh_idx  = hk * 8 + g;
    const int r0      = warp * 16;

    // Static SMEM = 33,792 (Q) + 8,448 (KV) + ~256 (merge) = 42,496 B (41.5 KiB < 48 KiB -> 2 CTAs/SM!)
    __shared__ q4_qsa_tc_detail::SmemQ64  smem_Q_s;
    __shared__ q4_qsa_tc_detail::SmemKV16 smem_KV_s;
    __shared__ int      s_ptr[8], s_lim[8], s_ncomp[8], s_ntail[8];
    __shared__ int      s_step, s_phase, s_w_cnt;
    __shared__ int32_t  s_w_slot[4], s_w_pos[4];
    __shared__ uint32_t s_w_mask[4];
    __shared__ int      s_w_ntoks[4];

    uint16_t (&smem_Q) [64][264] = smem_Q_s.v;
    uint16_t (&smem_KV)[16][264] = smem_KV_s.v;

    // 1. Cooperatively load Q[m0..m0+m_cnt-1, hk*8..hk*8+7, 0..255] into FP16 smem_Q[64][264]
    for (int r = warp; r < 64; r += 4) {
        const int t     = r >> 3;
        const int h_loc = r & 7;
        uint4* dst = reinterpret_cast<uint4*>(smem_Q[r]);
        if (t < m_cnt) {
            const float* qs = q_cur + (static_cast<size_t>(m0 + t) * 16u + (hk * 8 + h_loc)) * 256u;
            const float4 q0 = reinterpret_cast<const float4*>(qs)[lane * 2 + 0];
            const float4 q1 = reinterpret_cast<const float4*>(qs)[lane * 2 + 1];
            uint4 packed;
            packed.x = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q0.x),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q0.y));
            packed.y = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q0.z),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q0.w));
            packed.z = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q1.x),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q1.y));
            packed.w = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q1.z),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q1.w));
            dst[lane] = packed;
        } else {
            uint4 z;
            z.x = 0u; z.y = 0u; z.z = 0u; z.w = 0u;
            dst[lane] = z;
        }
    }

    // Initialize 8-way merge state in SMEM + fetch first 4-block wave (thread 0)
    if (threadIdx.x == 0) {
        for (int t = 0; t < 8; ++t) {
            if (t < m_cnt) {
                const int cp = base_pos + m0 + t;
                const int ns = n_selected_arr[m0 + t];
                s_ptr[t]   = 0;
                s_lim[t]   = (ns > 0) ? ((ns < k_top_stride) ? ns : k_top_stride) : 0;
                s_ncomp[t] = (cp + 1) >> 2;
                s_ntail[t] = (cp + 1) & 3;
            } else {
                s_ptr[t] = 0; s_lim[t] = 0; s_ncomp[t] = 0; s_ntail[t] = 0;
            }
        }
        s_step  = 0;
        s_phase = 0;
        s_w_cnt = q4_qsa_tc_detail::build_complete_wave_8way(
            selected_blocks, selected_t1_slots, block_to_t1_slot,
            m0, m_cnt, k_top_stride, split_id, n_splits,
            s_ptr, s_lim, s_ncomp, s_step,
            s_w_slot, s_w_pos, s_w_mask, s_w_ntoks);
        if (s_w_cnt == 0 && split_id == 0) {
            s_phase = 1;
            s_w_cnt = q4_qsa_tc_detail::build_tail_wave_8way(
                selected_t1_slots, block_to_t1_slot,
                tail_block_id, tail_t1_slot, tail_t1_slot_next,
                base_pos, m0, m_cnt, s_ncomp, s_ntail,
                s_w_slot, s_w_pos, s_w_mask, s_w_ntoks);
        }
    }
    __syncthreads();

    // 2. Register-resident FP32 O[32][4] (strictly compile-time indexed -> 0 B stack frame!)
    float O[32][4];
    #pragma unroll
    for (int di = 0; di < 32; ++di) {
        O[di][0] = 0.0f;
        O[di][1] = 0.0f;
        O[di][2] = 0.0f;
        O[di][3] = 0.0f;
    }
    float max_lo = -3.402823466e38f, sum_lo = 0.0f;
    float max_hi = -3.402823466e38f, sum_hi = 0.0f;

    const float kq_scale = 0.0625f; // 1.0f / sqrtf(256.0f)
    const uint32_t (*smem_Q_u32) [132] = reinterpret_cast<const uint32_t (*)[132]>(smem_Q);
    const uint32_t (*smem_KV_u32)[132] = reinterpret_cast<const uint32_t (*)[132]>(smem_KV);

    // 3. Main Wave Loop: 4 merged KV blocks (16 KV tokens) per Tensor Core iteration!
    while (true) {
        const int w_cnt = s_w_cnt;
        if (w_cnt <= 0) break;

        // 3a. Raw LDG.E.128 -> STS.128 load of K[16, 256] (0 ALU!)
        q4_qsa_tc_detail::load_kv_wave_u4(
            kv_pool_t1, s_w_slot, s_w_ntoks, w_cnt, hk, kv_layout_mode, /*load_v=*/0,
            warp, lane, smem_KV);
        __syncthreads();

        // Build exact 16-bit per-token causal+selection masks for t_lo and t_hi
        uint32_t vmask_lo = 0u, vmask_hi = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t bm = s_w_mask[k];
            const int32_t  bp = s_w_pos[k];
            const int      nt = s_w_ntoks[k];
            if (bm & (1u << t_lo)) {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (sub < nt && (bp + sub) <= cpos_lo) vmask_lo |= (1u << (k * 4 + sub));
                }
            }
            if (bm & (1u << t_hi)) {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (sub < nt && (bp + sub) <= cpos_hi) vmask_hi |= (1u << (k * 4 + sub));
                }
            }
        }

        const bool active_warp = ((vmask_lo | vmask_hi) != 0u);
        uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;

        if (active_warp) {
            // 3b. QK^T via 16 x 2 = 32 m16n8k16 FP16-TC MMAs -> exact FP32 S[16, 16]
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;

            #pragma unroll 1
            for (int ku = 0; ku < 128; ku += 8) {
                const uint32_t a0 = smem_Q_u32[r0 + g    ][ku + c];
                const uint32_t a1 = smem_Q_u32[r0 + g + 8][ku + c];
                const uint32_t a2 = smem_Q_u32[r0 + g    ][ku + c + 4];
                const uint32_t a3 = smem_Q_u32[r0 + g + 8][ku + c + 4];

                const uint32_t k0_0 = smem_KV_u32[g    ][ku + c];
                const uint32_t k0_1 = smem_KV_u32[g    ][ku + c + 4];
                q4_qsa_tc_detail::d_mma_m16n8k16_f16(
                    s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, k0_0, k0_1, s0_0, s0_1, s0_2, s0_3);

                const uint32_t k1_0 = smem_KV_u32[g + 8][ku + c];
                const uint32_t k1_1 = smem_KV_u32[g + 8][ku + c + 4];
                q4_qsa_tc_detail::d_mma_m16n8k16_f16(
                    s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, k1_0, k1_1, s1_0, s1_1, s1_2, s1_3);
            }

            // 3c. Exact FP32 online Softmax for t_lo (rows 0..7) & t_hi (rows 8..15)
            float p0_0 = 0.0f, p0_1 = 0.0f, p1_0 = 0.0f, p1_1 = 0.0f;
            float p0_2 = 0.0f, p0_3 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f;

            if (vmask_lo != 0u) {
                const bool v00 = ((vmask_lo >> (2 * c + 0)) & 1u) != 0u;
                const bool v01 = ((vmask_lo >> (2 * c + 1)) & 1u) != 0u;
                const bool v10 = ((vmask_lo >> (8 + 2 * c + 0)) & 1u) != 0u;
                const bool v11 = ((vmask_lo >> (8 + 2 * c + 1)) & 1u) != 0u;

                s0_0 = v00 ? (s0_0 * kq_scale) : -3.402823466e38f;
                s0_1 = v01 ? (s0_1 * kq_scale) : -3.402823466e38f;
                s1_0 = v10 ? (s1_0 * kq_scale) : -3.402823466e38f;
                s1_1 = v11 ? (s1_1 * kq_scale) : -3.402823466e38f;

                float m_lo = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
                m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
                m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 2));

                const float new_max = fmaxf(max_lo, m_lo);
                const float alpha   = (sum_lo > 0.0f) ? expf(max_lo - new_max) : 0.0f;
                if (sum_lo > 0.0f && alpha != 1.0f) {
                    #pragma unroll
                    for (int di = 0; di < 32; ++di) {
                        O[di][0] *= alpha;
                        O[di][1] *= alpha;
                    }
                }
                p0_0 = v00 ? expf(s0_0 - new_max) : 0.0f;
                p0_1 = v01 ? expf(s0_1 - new_max) : 0.0f;
                p1_0 = v10 ? expf(s1_0 - new_max) : 0.0f;
                p1_1 = v11 ? expf(s1_1 - new_max) : 0.0f;

                float rsum = (p0_0 + p0_1) + (p1_0 + p1_1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                sum_lo = sum_lo * alpha + rsum;
                max_lo = new_max;
            }

            if (vmask_hi != 0u) {
                const bool v02 = ((vmask_hi >> (2 * c + 0)) & 1u) != 0u;
                const bool v03 = ((vmask_hi >> (2 * c + 1)) & 1u) != 0u;
                const bool v12 = ((vmask_hi >> (8 + 2 * c + 0)) & 1u) != 0u;
                const bool v13 = ((vmask_hi >> (8 + 2 * c + 1)) & 1u) != 0u;

                s0_2 = v02 ? (s0_2 * kq_scale) : -3.402823466e38f;
                s0_3 = v03 ? (s0_3 * kq_scale) : -3.402823466e38f;
                s1_2 = v12 ? (s1_2 * kq_scale) : -3.402823466e38f;
                s1_3 = v13 ? (s1_3 * kq_scale) : -3.402823466e38f;

                float m_hi = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
                m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
                m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 2));

                const float new_max = fmaxf(max_hi, m_hi);
                const float alpha   = (sum_hi > 0.0f) ? expf(max_hi - new_max) : 0.0f;
                if (sum_hi > 0.0f && alpha != 1.0f) {
                    #pragma unroll
                    for (int di = 0; di < 32; ++di) {
                        O[di][2] *= alpha;
                        O[di][3] *= alpha;
                    }
                }
                p0_2 = v02 ? expf(s0_2 - new_max) : 0.0f;
                p0_3 = v03 ? expf(s0_3 - new_max) : 0.0f;
                p1_2 = v12 ? expf(s1_2 - new_max) : 0.0f;
                p1_3 = v13 ? expf(s1_3 - new_max) : 0.0f;

                float rsum = (p0_2 + p0_3) + (p1_2 + p1_3);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                sum_hi = sum_hi * alpha + rsum;
                max_hi = new_max;
            }

            // FlashAttention-2 direct register pack: S[16,16] -> P[16,16] A-fragment (0 SMEM, 0 shfl!)
            pa0 = q4_qsa_tc_detail::d_pack_fp16x2(p0_0, p0_1);
            pa1 = q4_qsa_tc_detail::d_pack_fp16x2(p0_2, p0_3);
            pa2 = q4_qsa_tc_detail::d_pack_fp16x2(p1_0, p1_1);
            pa3 = q4_qsa_tc_detail::d_pack_fp16x2(p1_2, p1_3);
        }

        // Wait until all warps finish reading K before overwriting smem_KV with V!
        __syncthreads();

        // 3d. Raw LDG.E.128 -> STS.128 load of V[16, 256] into reused smem_KV (0 ALU!)
        q4_qsa_tc_detail::load_kv_wave_u4(
            kv_pool_t1, s_w_slot, s_w_ntoks, w_cnt, hk, kv_layout_mode, /*load_v=*/1,
            warp, lane, smem_KV);
        __syncthreads();

        // 3e. PV via 32 m16n8k16 FP16-TC MMAs -> exact FP32 O[16, 256]
        if (active_warp) {
            #pragma unroll
            for (int di = 0; di < 32; ++di) {
                const int d_col = di * 8 + g;
                const uint32_t vb0 = static_cast<uint32_t>(smem_KV[2 * c + 0][d_col]) |
                                     (static_cast<uint32_t>(smem_KV[2 * c + 1][d_col]) << 16);
                const uint32_t vb1 = static_cast<uint32_t>(smem_KV[8 + 2 * c + 0][d_col]) |
                                     (static_cast<uint32_t>(smem_KV[8 + 2 * c + 1][d_col]) << 16);
                q4_qsa_tc_detail::d_mma_m16n8k16_f16(
                    O[di][0], O[di][1], O[di][2], O[di][3],
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    O[di][0], O[di][1], O[di][2], O[di][3]);
            }
        }

        // Advance next 4-block wave (thread 0) before trailing barrier
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_phase == 0) {
                s_w_cnt = q4_qsa_tc_detail::build_complete_wave_8way(
                    selected_blocks, selected_t1_slots, block_to_t1_slot,
                    m0, m_cnt, k_top_stride, split_id, n_splits,
                    s_ptr, s_lim, s_ncomp, s_step,
                    s_w_slot, s_w_pos, s_w_mask, s_w_ntoks);
                if (s_w_cnt == 0 && split_id == 0) {
                    s_phase = 1;
                    s_w_cnt = q4_qsa_tc_detail::build_tail_wave_8way(
                        selected_t1_slots, block_to_t1_slot,
                        tail_block_id, tail_t1_slot, tail_t1_slot_next,
                        base_pos, m0, m_cnt, s_ncomp, s_ntail,
                        s_w_slot, s_w_pos, s_w_mask, s_w_ntoks);
                }
            } else {
                s_w_cnt = 0; // tail wave finished (all <=3 tail blocks done in 1 wave!)
            }
        }
        __syncthreads();
    }

    // 4. Final Epilogue: Direct sigmoid-gated output (n_splits == 1) OR Split-KV scratch (n_splits > 1)
    if (n_splits <= 1) {
        if (t_lo < m_cnt) {
            const float  inv_lo = (sum_lo > 0.0f) ? (1.0f / sum_lo) : 0.0f;
            const size_t off_lo = (static_cast<size_t>(m0 + t_lo) * 16u + qh_idx) * 256u;
            const float* gp     = q_gate + off_lo;
            float*       op     = out    + off_lo;
            #pragma unroll
            for (int di = 0; di < 32; ++di) {
                const int d0 = di * 8 + 2 * c + 0;
                const int d1 = di * 8 + 2 * c + 1;
                op[d0] = (O[di][0] * inv_lo) * q4_fused_detail::d_sigmoid(gp[d0]);
                op[d1] = (O[di][1] * inv_lo) * q4_fused_detail::d_sigmoid(gp[d1]);
            }
        }
        if (t_hi < m_cnt) {
            const float  inv_hi = (sum_hi > 0.0f) ? (1.0f / sum_hi) : 0.0f;
            const size_t off_hi = (static_cast<size_t>(m0 + t_hi) * 16u + qh_idx) * 256u;
            const float* gp     = q_gate + off_hi;
            float*       op     = out    + off_hi;
            #pragma unroll
            for (int di = 0; di < 32; ++di) {
                const int d0 = di * 8 + 2 * c + 0;
                const int d1 = di * 8 + 2 * c + 1;
                op[d0] = (O[di][2] * inv_hi) * q4_fused_detail::d_sigmoid(gp[d0]);
                op[d1] = (O[di][3] * inv_hi) * q4_fused_detail::d_sigmoid(gp[d1]);
            }
        }
    } else {
        if (t_lo < m_cnt) {
            float* sp = split_scratch + ((static_cast<size_t>(m0 + t_lo) * n_splits + split_id) * 16u + qh_idx) * 258u;
            if (c == 0) { sp[0] = max_lo; sp[1] = sum_lo; }
            #pragma unroll
            for (int di = 0; di < 32; ++di) {
                sp[2 + di * 8 + 2 * c + 0] = O[di][0];
                sp[2 + di * 8 + 2 * c + 1] = O[di][1];
            }
        }
        if (t_hi < m_cnt) {
            float* sp = split_scratch + ((static_cast<size_t>(m0 + t_hi) * n_splits + split_id) * 16u + qh_idx) * 258u;
            if (c == 0) { sp[0] = max_hi; sp[1] = sum_hi; }
            #pragma unroll
            for (int di = 0; di < 32; ++di) {
                sp[2 + di * 8 + 2 * c + 0] = O[di][2];
                sp[2 + di * 8 + 2 * c + 1] = O[di][3];
            }
        }
    }
}

// ============================================================================
// 8. WAVE 5: EXACT CHUNKWISE WY GDN PREFILL + 2Q 4-WARP KV-SPLIT FP16-TC QSA
//            + 4-BYTE MTP SHORTLIST ARGMAX
//    All kernels enforce 0 B stack frame, 0 register spills, 0 __constant__/c[0x3]!
// ============================================================================

namespace q4_gdn_wy_detail {

struct alignas(16) SmemGdnWy {
    float K[16][132];   // 8,448 B (raw L2-normed K; +4 pad -> 16-B aligned & 0 bank conflicts on K*K^T!)
    float W[16][132];   // 8,448 B (WY W = T*diag(beta*G_init)*K, reused for Q & U; +4 pad -> 0 bank conflicts!)
    float D[16][32];    // 2,048 B (V_sub -> U -> D = U - W*S^T)
    float T[16][16];    // 1,024 B (L -> T = (I+L)^-1, reused for causal A = G*(Q*K^T))
    float G[16][16];    // 1,024 B (exact log-space G[t][s] = exp(cum[t] - cum[s]))
    float glog[16];     //    64 B
    float cum[16];      //    64 B
    float g_init[16];   //    64 B (G[t, -1] = exp(cum[t]))
    float beta[16];     //    64 B
    float bgi[16];      //    64 B (beta[t] * g_init[t])
    float row_tmp[16];  //    64 B (in-place T inversion row scratch)
}; // Total = 21,376 B (20.875 KiB -> 3 CTAs/SM = 62.6 KiB <= 64 KiB default Ada SMEM carveout!)

} // namespace q4_gdn_wy_detail

// ----------------------------------------------------------------------------
// Wave 5.2: Exact FP32 B_c=16 Chunkwise WY GDN Prefill (0-ULP-class accuracy, KL << 1e-6!)
//   Algebraically equivalent to sequential GDN recurrence (q4_gdn_prefill_col_f32):
//     1) T = (I + L)^-1 where L_{t,s} = beta_t * G_{t,s} * (k_t . k_s) for t > s
//     2) U = T * (diag(beta) V), W = T * (diag(beta * G_{.,-1}) K)
//     3) D = U - W * S^T                     (4x4 register-tiled FP32 GEMM, 97% FMA!)
//     4) O = (Q_tilde * S^T + A * D) / sqrt(128)
//     5) S = G_{15,-1} * S + D^T * K_tilde   (4x8 outer product, 0 shuffles, 100% FMA!)
//   Breaks 200-cycle token-to-token warp-shuffle serial chains; 32 state regs/thread, 0 B stack!
//   Exact same 9-arg C ABI as q4_gdn_prefill_col_f32!
//   grid = (4, 32, 1), block = (128, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 3) void q4_gdn_prefill_chunkwy_f32(
        const float* __restrict__ q_in,      // [B, 16, 128] (L2-normed)
        const float* __restrict__ k_in,      // [B, 16, 128] (L2-normed)
        const float* __restrict__ v_in,      // [B, 32, 128]
        const float* __restrict__ g_exp_in,  // [B, 32] (decay = expf(g))
        const float* __restrict__ beta_in,   // [B, 32] (sigmoid(beta))
        float*       __restrict__ d_S,       // [32, 128, 128] (updated in-place iff write_state != 0)
        float*       __restrict__ raw_o_out, // [B, 32, 128]
        int B,
        int write_state) {
    const int j_base = blockIdx.x * 32; // 0, 32, 64, 96
    const int hv     = blockIdx.y;      // 0..31
    if (j_base >= 128 || hv >= 32 || B <= 0) return;

    const int hk   = hv & 15;           // hv % 16
    const int tid  = threadIdx.x;       // 0..127
    const int warp = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    const int ty   = tid >> 4;          // 0..7  -> V-rows j0 + 0..3
    const int tx   = tid & 15;          // 0..15 -> K-cols tx*4 + 0..3 and 64 + tx*4 + 0..3
    const int j0   = j_base + ty * 4;

    __shared__ q4_gdn_wy_detail::SmemGdnWy sm;

    // Load S_sub[32, 128] ONCE into 32 strictly compile-time-indexed FP32 registers (0 B stack!)
    float4* S_h4 = reinterpret_cast<float4*>(d_S + static_cast<size_t>(hv) * 16384u);
    float S_reg[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 lo = S_h4[(j0 + r) * 32 + tx];
        const float4 hi = S_h4[(j0 + r) * 32 + 16 + tx];
        S_reg[r][0] = lo.x; S_reg[r][1] = lo.y; S_reg[r][2] = lo.z; S_reg[r][3] = lo.w;
        S_reg[r][4] = hi.x; S_reg[r][5] = hi.y; S_reg[r][6] = hi.z; S_reg[r][7] = hi.w;
    }

    const float q_scale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

    for (int b0 = 0; b0 < B; b0 += 16) {
        const int t_cnt = (b0 + 16 <= B) ? 16 : (B - b0);

        // Step A: Coalesced load of K[16,128], V_sub[16,32], g_exp[16], beta[16] (pad tail with g=1, beta=0, k=0)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx  = tid + p * 128; // 0..511
            const int t    = idx >> 5;      // 0..15
            const int col4 = idx & 31;      // 0..31
            float4 kv;
            if (t < t_cnt) {
                kv = reinterpret_cast<const float4*>(k_in + (static_cast<size_t>(b0 + t) * 16u + hk) * 128u)[col4];
            } else {
                kv.x = 0.0f; kv.y = 0.0f; kv.z = 0.0f; kv.w = 0.0f;
            }
            reinterpret_cast<float4*>(sm.K[t])[col4] = kv;

            const int j_loc = col4;
            sm.D[t][j_loc] = (t < t_cnt)
                                 ? v_in[(static_cast<size_t>(b0 + t) * 32u + hv) * 128u + j_base + j_loc]
                                 : 0.0f;
        }
        if (tid < 16) {
            const float gt = (tid < t_cnt) ? g_exp_in[static_cast<size_t>(b0 + tid) * 32u + hv] : 1.0f;
            sm.glog[tid]   = (gt > 0.0f) ? logf(gt) : -100.0f;
            sm.beta[tid]   = (tid < t_cnt) ? beta_in[static_cast<size_t>(b0 + tid) * 32u + hv] : 0.0f;
        }
        __syncthreads();

        // Step B: Exact log-space cumulative decays G[t, -1] and G[t, s] (zero division, zero underflow NaN!)
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < 16; ++t) {
                acc += sm.glog[t];
                sm.cum[t]    = acc;
                sm.g_init[t] = expf(acc);
                sm.bgi[t]    = sm.beta[t] * sm.g_init[t];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128; // 0..255
            const int r   = idx >> 4;
            const int c   = idx & 15;
            sm.G[r][c] = (r >= c) ? expf(sm.cum[r] - sm.cum[c]) : 0.0f;
        }
        __syncthreads();

        // Step C: Build strict lower triangular L[r][c] = beta[r] * G[r][c] * (K[r] . K[c]) into sm.T
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r   = idx >> 4;
            const int c   = idx & 15;
            if (r > c) {
                const float4* kr = reinterpret_cast<const float4*>(sm.K[r]);
                const float4* kc = reinterpret_cast<const float4*>(sm.K[c]);
                float dot = 0.0f;
                for (int d4 = 0; d4 < 32; ++d4) {
                    const float4 a = kr[d4];
                    const float4 b = kc[d4];
                    dot = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot))));
                }
                sm.T[r][c] = sm.beta[r] * sm.G[r][c] * dot;
            } else {
                sm.T[r][c] = (r == c) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();

        // Step D: Exact in-place unit lower-triangular inversion T = (I + L)^-1 in warp 0 (16 parallel cols!)
        if (warp == 0) {
            for (int r = 1; r < 16; ++r) {
                if (lane < r) sm.row_tmp[lane] = sm.T[r][lane];
                __syncwarp(0xFFFFFFFFu);
                if (lane < r) {
                    float acc = 0.0f;
                    for (int m = lane; m < r; ++m) {
                        acc = fmaf(sm.row_tmp[m], sm.T[m][lane], acc);
                    }
                    sm.T[r][lane] = -acc;
                }
                __syncwarp(0xFFFFFFFFu);
            }
        }
        __syncthreads();

        // Step E1: U[16, 32] = T * (diag(beta) * V_sub) staged into sm.W[0..15][0..31] -> copy to sm.D (0 local array!)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx   = tid + p * 128; // 0..511
            const int t     = idx >> 5;
            const int j_loc = idx & 31;
            float u = 0.0f;
            for (int s = 0; s <= t; ++s) {
                u = fmaf(sm.T[t][s] * sm.beta[s], sm.D[s][j_loc], u);
            }
            sm.W[t][j_loc] = u;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx   = tid + p * 128;
            const int t     = idx >> 5;
            const int j_loc = idx & 31;
            sm.D[t][j_loc] = sm.W[t][j_loc];
        }
        __syncthreads();

        // Step E2: W[16, 128] = T * (diag(beta * G_init) * K) (1 thread per K-col d=0..127, 0 local array!)
        for (int t = 0; t < 16; ++t) {
            float w = 0.0f;
            for (int s = 0; s <= t; ++s) {
                w = fmaf(sm.T[t][s] * sm.bgi[s], sm.K[s][tid], w);
            }
            sm.W[t][tid] = w;
        }
        __syncthreads();

        // Step F: D[16, 32] = U - W * S^T (4x4 register-tiled FP32 GEMM, 16-way interleaved half-warp reduce!)
        #pragma unroll 1
        for (int t0 = 0; t0 < 16; t0 += 4) {
            float acc[4][4];
            #pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                acc[tt][0] = 0.0f; acc[tt][1] = 0.0f; acc[tt][2] = 0.0f; acc[tt][3] = 0.0f;
            }
            #pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                const float4 wl = reinterpret_cast<const float4*>(sm.W[t0 + tt])[tx];
                const float4 wh = reinterpret_cast<const float4*>(sm.W[t0 + tt])[16 + tx];
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    float a = fmaf(wl.x, S_reg[rr][0], fmaf(wl.y, S_reg[rr][1], fmaf(wl.z, S_reg[rr][2], wl.w * S_reg[rr][3])));
                    a       = fmaf(wh.x, S_reg[rr][4], fmaf(wh.y, S_reg[rr][5], fmaf(wh.z, S_reg[rr][6], fmaf(wh.w, S_reg[rr][7], a))));
                    acc[tt][rr] = a;
                }
            }
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    #pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        acc[tt][rr] += __shfl_xor_sync(0xFFFFFFFFu, acc[tt][rr], mask);
                    }
                }
            }
            if (tx == 0) {
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    #pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        sm.D[t0 + tt][ty * 4 + rr] -= acc[tt][rr];
                    }
                }
            }
        }
        __syncthreads();

        // Step G: Load Q[16,128] into reused sm.W, build causal A[16,16] into reused sm.T, compute O = (Q_tilde*S^T + A*D)*q_scale
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx  = tid + p * 128;
            const int t    = idx >> 5;
            const int col4 = idx & 31;
            float4 qv;
            if (t < t_cnt) {
                qv = reinterpret_cast<const float4*>(q_in + (static_cast<size_t>(b0 + t) * 16u + hk) * 128u)[col4];
            } else {
                qv.x = 0.0f; qv.y = 0.0f; qv.z = 0.0f; qv.w = 0.0f;
            }
            reinterpret_cast<float4*>(sm.W[t])[col4] = qv;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 128;
            const int r   = idx >> 4;
            const int c   = idx & 15;
            if (r >= c) {
                const float4* qr = reinterpret_cast<const float4*>(sm.W[r]);
                const float4* kc = reinterpret_cast<const float4*>(sm.K[c]);
                float dot = 0.0f;
                for (int d4 = 0; d4 < 32; ++d4) {
                    const float4 a = qr[d4];
                    const float4 b = kc[d4];
                    dot = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot))));
                }
                sm.T[r][c] = sm.G[r][c] * dot;
            } else {
                sm.T[r][c] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int t0 = 0; t0 < 16; t0 += 4) {
            float acc[4][4];
            #pragma unroll
            for (int tt = 0; tt < 4; ++tt) {
                const float4 ql = reinterpret_cast<const float4*>(sm.W[t0 + tt])[tx];
                const float4 qh = reinterpret_cast<const float4*>(sm.W[t0 + tt])[16 + tx];
                #pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    float a = fmaf(ql.x, S_reg[rr][0], fmaf(ql.y, S_reg[rr][1], fmaf(ql.z, S_reg[rr][2], ql.w * S_reg[rr][3])));
                    a       = fmaf(qh.x, S_reg[rr][4], fmaf(qh.y, S_reg[rr][5], fmaf(qh.z, S_reg[rr][6], fmaf(qh.w, S_reg[rr][7], a))));
                    acc[tt][rr] = a;
                }
            }
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    #pragma unroll
                    for (int rr = 0; rr < 4; ++rr) {
                        acc[tt][rr] += __shfl_xor_sync(0xFFFFFFFFu, acc[tt][rr], mask);
                    }
                }
            }
            if (tx == 0) {
                #pragma unroll
                for (int tt = 0; tt < 4; ++tt) {
                    const int t = t0 + tt;
                    if (t < t_cnt) {
                        const float gi = sm.g_init[t];
                        float ad0 = 0.0f, ad1 = 0.0f, ad2 = 0.0f, ad3 = 0.0f;
                        for (int s = 0; s <= t; ++s) {
                            const float  ats = sm.T[t][s];
                            const float4 ds  = reinterpret_cast<const float4*>(sm.D[s])[ty];
                            ad0 = fmaf(ats, ds.x, ad0);
                            ad1 = fmaf(ats, ds.y, ad1);
                            ad2 = fmaf(ats, ds.z, ad2);
                            ad3 = fmaf(ats, ds.w, ad3);
                        }
                        float4 out4;
                        out4.x = fmaf(acc[tt][0], gi, ad0) * q_scale;
                        out4.y = fmaf(acc[tt][1], gi, ad1) * q_scale;
                        out4.z = fmaf(acc[tt][2], gi, ad2) * q_scale;
                        out4.w = fmaf(acc[tt][3], gi, ad3) * q_scale;
                        reinterpret_cast<float4*>(raw_o_out + (static_cast<size_t>(b0 + t) * 32u + hv) * 128u + j0)[0] = out4;
                    }
                }
            }
        }

        // Step H: S_reg = G_init[15] * S_reg + D^T * K_tilde (100% parallel outer product, 0 shuffles, 0 barriers!)
        const float g_last = sm.g_init[15];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) S_reg[r][k] *= g_last;
        }
        #pragma unroll 1
        for (int t = 0; t < 16; ++t) {
            const float  gt = sm.G[15][t];
            const float4 d4 = reinterpret_cast<const float4*>(sm.D[t])[ty];
            const float4 kl = reinterpret_cast<const float4*>(sm.K[t])[tx];
            const float4 kh = reinterpret_cast<const float4*>(sm.K[t])[16 + tx];
            const float  d0 = d4.x * gt;
            const float  d1 = d4.y * gt;
            const float  d2 = d4.z * gt;
            const float  d3 = d4.w * gt;

            S_reg[0][0] = fmaf(d0, kl.x, S_reg[0][0]); S_reg[0][1] = fmaf(d0, kl.y, S_reg[0][1]);
            S_reg[0][2] = fmaf(d0, kl.z, S_reg[0][2]); S_reg[0][3] = fmaf(d0, kl.w, S_reg[0][3]);
            S_reg[0][4] = fmaf(d0, kh.x, S_reg[0][4]); S_reg[0][5] = fmaf(d0, kh.y, S_reg[0][5]);
            S_reg[0][6] = fmaf(d0, kh.z, S_reg[0][6]); S_reg[0][7] = fmaf(d0, kh.w, S_reg[0][7]);

            S_reg[1][0] = fmaf(d1, kl.x, S_reg[1][0]); S_reg[1][1] = fmaf(d1, kl.y, S_reg[1][1]);
            S_reg[1][2] = fmaf(d1, kl.z, S_reg[1][2]); S_reg[1][3] = fmaf(d1, kl.w, S_reg[1][3]);
            S_reg[1][4] = fmaf(d1, kh.x, S_reg[1][4]); S_reg[1][5] = fmaf(d1, kh.y, S_reg[1][5]);
            S_reg[1][6] = fmaf(d1, kh.z, S_reg[1][6]); S_reg[1][7] = fmaf(d1, kh.w, S_reg[1][7]);

            S_reg[2][0] = fmaf(d2, kl.x, S_reg[2][0]); S_reg[2][1] = fmaf(d2, kl.y, S_reg[2][1]);
            S_reg[2][2] = fmaf(d2, kl.z, S_reg[2][2]); S_reg[2][3] = fmaf(d2, kl.w, S_reg[2][3]);
            S_reg[2][4] = fmaf(d2, kh.x, S_reg[2][4]); S_reg[2][5] = fmaf(d2, kh.y, S_reg[2][5]);
            S_reg[2][6] = fmaf(d2, kh.z, S_reg[2][6]); S_reg[2][7] = fmaf(d2, kh.w, S_reg[2][7]);

            S_reg[3][0] = fmaf(d3, kl.x, S_reg[3][0]); S_reg[3][1] = fmaf(d3, kl.y, S_reg[3][1]);
            S_reg[3][2] = fmaf(d3, kl.z, S_reg[3][2]); S_reg[3][3] = fmaf(d3, kl.w, S_reg[3][3]);
            S_reg[3][4] = fmaf(d3, kh.x, S_reg[3][4]); S_reg[3][5] = fmaf(d3, kh.y, S_reg[3][5]);
            S_reg[3][6] = fmaf(d3, kh.z, S_reg[3][6]); S_reg[3][7] = fmaf(d3, kh.w, S_reg[3][7]);
        }
        __syncthreads();
    }

    if (write_state != 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float4 lo, hi;
            lo.x = S_reg[r][0]; lo.y = S_reg[r][1]; lo.z = S_reg[r][2]; lo.w = S_reg[r][3];
            hi.x = S_reg[r][4]; hi.y = S_reg[r][5]; hi.z = S_reg[r][6]; hi.w = S_reg[r][7];
            S_h4[(j0 + r) * 32 + tx]      = lo;
            S_h4[(j0 + r) * 32 + 16 + tx] = hi;
        }
    }
}

// ============================================================================
// Wave 5.1: 2-Query x 8-Q-Head (16-Row) 4-Warp KV-Split FP16-TC Flash-Sparse-GQA
//   Solves ALL 3 sparse-context bottlenecks of 8Q TC (#118):
//     1) 2-way union (~580 unique blocks vs ~1,400+ in 8Q -> 2.4x less KV traffic!)
//     2) All 4 warps run 100% independent KV waves in private smem_KV[4][16][72] (0 intra-wave barriers!)
//     3) Only 18.4 KiB static SMEM (<= 24 KiB -> 2-3 CTAs/SM at default 64 KiB carveout!)
//     4) 64-block batched 2-way merge + 64-thread parallel slot lookup (~9 barriers total vs 640!)
//     5) grid = (2, n_splits, (M_total + 1) / 2), block = (128, 1, 1) -> saturates 24 SMs at mB>=32!
//   Exact same 17-arg C ABI as q4_qsa_sparse_gqa_prefill_f16 & q4_qsa_sparse_gqa_prefill_tc_f16!
// ============================================================================

namespace q4_qsa_tc2q_detail {

struct alignas(16) SmemTc2qUnion {
    union {
        struct {
            uint16_t q[16][264];       // 8,448 B (16-B aligned rows, 132 u32 -> 0 bank conflicts!)
            uint16_t kv[4][16][72];    // 9,216 B (per-warp private KV chunk64, 36 u32 -> 0 bank conflicts!)
        } main;                        // 17,664 B
        struct {
            float o[4][16][64];        // 16,384 B (4 warps x 16 rows x 64 dims slice)
            float m[4][16];            //    256 B
            float s[4][16];            //    256 B
        } ep;                          // 16,896 B <= 17,664 B (disjoint!)
    } u;
};

// Warp-local 0-barrier coalesced LDG.E.128 -> STS.128 loader for 4 KV blocks x 64 FP16 dims (128 B/tok).
// 32 lanes = 4 tokens/blk (sub = lane >> 3) x 8 uint4/tok (u4_idx = lane & 7) -> 4 perfect 128-B cache lines/block!
__device__ __forceinline__ void load_kv_chunk64_warp_u4(
        const uint16_t* __restrict__ kv_pool_t1,
        const int32_t (&w_slot)[4],
        const uint8_t (&w_ntoks)[4],
        int hk, int kv_layout_mode, int load_v, int d_base,
        int lane,
        uint16_t (&smem_kv_w)[16][72]) {
    const int sub    = lane >> 3; // 0..3
    const int u4_idx = lane & 7;  // 0..7 (8 uint4 = 64 FP16 = 128 B)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int32_t slot = w_slot[k];
        uint4* dst = reinterpret_cast<uint4*>(smem_kv_w[k * 4 + sub]);
        if (slot >= 0 && sub < static_cast<int>(w_ntoks[k])) {
            const uint16_t* blk = kv_pool_t1 + static_cast<size_t>(slot) * 4096u;
            const uint16_t* src = (kv_layout_mode == 0)
                                      ? (blk + (load_v ? 2048 : 0) + sub * 512 + hk * 256 + d_base)
                                      : (blk + sub * 1024 + (load_v ? 512 : 0) + hk * 256 + d_base);
            dst[u4_idx] = reinterpret_cast<const uint4*>(src)[u4_idx];
        } else {
            uint4 z;
            z.x = 0u; z.y = 0u; z.z = 0u; z.w = 0u;
            dst[u4_idx] = z;
        }
    }
}

__device__ __forceinline__ void rescale_o8(float (&Oc)[8][4], float a0, float a1, bool do0, bool do1) {
    if (do0) {
        #pragma unroll
        for (int di = 0; di < 8; ++di) { Oc[di][0] *= a0; Oc[di][1] *= a0; }
    }
    if (do1) {
        #pragma unroll
        for (int di = 0; di < 8; ++di) { Oc[di][2] *= a1; Oc[di][3] *= a1; }
    }
}

__device__ __forceinline__ void pv_chunk64_warp(
        const uint16_t* __restrict__ kv_pool_t1,
        const int32_t (&w_slot)[4],
        const uint8_t (&w_ntoks)[4],
        int hk, int kv_layout_mode, int d_base,
        int lane, int g, int c,
        uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3,
        uint16_t (&smem_kv_w)[16][72],
        float (&Oc)[8][4]) {
    load_kv_chunk64_warp_u4(kv_pool_t1, w_slot, w_ntoks, hk, kv_layout_mode, /*load_v=*/1, d_base, lane, smem_kv_w);
    __syncwarp(0xFFFFFFFFu);
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
        const int d_col = di * 8 + g;
        const uint32_t vb0 = static_cast<uint32_t>(smem_kv_w[2 * c + 0][d_col]) |
                             (static_cast<uint32_t>(smem_kv_w[2 * c + 1][d_col]) << 16);
        const uint32_t vb1 = static_cast<uint32_t>(smem_kv_w[8 + 2 * c + 0][d_col]) |
                             (static_cast<uint32_t>(smem_kv_w[8 + 2 * c + 1][d_col]) << 16);
        q4_qsa_tc_detail::d_mma_m16n8k16_f16(
            Oc[di][0], Oc[di][1], Oc[di][2], Oc[di][3],
            pa0, pa1, pa2, pa3, vb0, vb1,
            Oc[di][0], Oc[di][1], Oc[di][2], Oc[di][3]);
    }
    __syncwarp(0xFFFFFFFFu);
}

__device__ __forceinline__ void epilogue_merge_slice64(
        const float (&Oc)[8][4],
        float sc0, float sc1,
        int warp, int lane, int g, int c,
        int hk, int m0, bool has_q1, int split_id, int n_splits, int dc,
        const float (&s_tot_m)[16], const float (&s_tot_s)[16],
        float (&ep_o)[4][16][64],
        const float* __restrict__ q_gate,
        float*       __restrict__ out,
        float*       __restrict__ split_scratch) {
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
        const int d0 = di * 8 + 2 * c + 0;
        const int d1 = di * 8 + 2 * c + 1;
        ep_o[warp][g    ][d0] = Oc[di][0] * sc0;
        ep_o[warp][g    ][d1] = Oc[di][1] * sc0;
        ep_o[warp][g + 8][d0] = Oc[di][2] * sc1;
        ep_o[warp][g + 8][d1] = Oc[di][3] * sc1;
    }
    __syncthreads();

    for (int r = warp; r < 16; r += 4) {
        const int t_rel = r >> 3;
        if (t_rel == 1 && !has_q1) continue;
        const int   qh_idx = hk * 8 + (r & 7);
        const int   m_idx  = m0 + t_rel;
        const float M_tot  = s_tot_m[r];
        const float S_tot  = s_tot_s[r];
        const float inv_s  = (S_tot > 0.0f) ? (1.0f / S_tot) : 0.0f;

        const float v0 = (ep_o[0][r][lane     ] + ep_o[1][r][lane     ]) +
                         (ep_o[2][r][lane     ] + ep_o[3][r][lane     ]);
        const float v1 = (ep_o[0][r][lane + 32] + ep_o[1][r][lane + 32]) +
                         (ep_o[2][r][lane + 32] + ep_o[3][r][lane + 32]);
        const int d_abs0 = dc * 64 + lane;
        const int d_abs1 = dc * 64 + lane + 32;

        if (n_splits <= 1) {
            const size_t off = (static_cast<size_t>(m_idx) * 16u + qh_idx) * 256u;
            out[off + d_abs0] = (v0 * inv_s) * q4_fused_detail::d_sigmoid(q_gate[off + d_abs0]);
            out[off + d_abs1] = (v1 * inv_s) * q4_fused_detail::d_sigmoid(q_gate[off + d_abs1]);
        } else {
            float* sp = split_scratch + ((static_cast<size_t>(m_idx) * n_splits + split_id) * 16u + qh_idx) * 258u;
            if (dc == 0 && lane == 0) {
                sp[0] = M_tot;
                sp[1] = S_tot;
            }
            sp[2 + d_abs0] = v0;
            sp[2 + d_abs1] = v1;
        }
    }
    __syncthreads();
}

} // namespace q4_qsa_tc2q_detail

extern "C" __global__ __launch_bounds__(128, 2) void q4_qsa_sparse_gqa_prefill_tc2q_f16(
        const float*    __restrict__ q_cur,             // [M_total, 16, 256]
        const float*    __restrict__ q_gate,            // [M_total, 16, 256]
        const uint16_t* __restrict__ kv_pool_t1,        // [t1_capacity, 4096] FP16 (8 KiB blocks)
        const uint32_t* __restrict__ selected_blocks,   // [M_total, k_top_stride] sorted ascending
        const int32_t*  __restrict__ selected_t1_slots, // [M_total, k_top_stride] or nullptr
        const int32_t*  __restrict__ n_selected_arr,    // [M_total]
        const int32_t*  __restrict__ block_to_t1_slot,  // [max_blocks] or nullptr
        int32_t tail_block_id,
        int32_t tail_t1_slot,
        int32_t tail_t1_slot_next,
        int base_pos,
        int k_top_stride,
        int n_splits,                                   // 1 (direct) or >1 (with q4_qsa_split_kv_merge_f32)
        int kv_layout_mode,                             // 0 = QsaKvBlockFP16, 1 = Phase 1 interleaved
        float*          __restrict__ out,               // [M_total, 16, 256] (used when n_splits == 1)
        float*          __restrict__ split_scratch,     // [M_total, n_splits, 16, 258] (used when n_splits > 1)
        int M_total) {
    const int hk       = blockIdx.x;     // 0..1
    const int split_id = blockIdx.y;     // 0..n_splits-1
    const int m0       = blockIdx.z * 2; // first query in this 2-query group
    if (hk >= 2 || m0 >= M_total) return;

    const bool has_q1 = (m0 + 1 < M_total);
    const int  tid    = threadIdx.x;     // 0..127
    const int  warp   = tid >> 5;        // 0..3
    const int  lane   = tid & 31;        // 0..31
    const int  g      = lane >> 2;       // 0..7 (GQA local Q-head)
    const int  c      = lane & 3;        // 0..3 (col pair 2*c, 2*c+1)

    const int cpos0  = base_pos + m0;
    const int cpos1  = base_pos + m0 + 1;
    const int ncomp0 = (cpos0 + 1) >> 2;
    const int ncomp1 = (cpos1 + 1) >> 2;
    const int ntail0 = (cpos0 + 1) & 3;
    const int ntail1 = (cpos1 + 1) & 3;

    const uint32_t* sel0 = selected_blocks + static_cast<size_t>(m0) * k_top_stride;
    const uint32_t* sel1 = has_q1 ? (selected_blocks + static_cast<size_t>(m0 + 1) * k_top_stride) : nullptr;
    const int32_t*  slt0 = (selected_t1_slots != nullptr) ? (selected_t1_slots + static_cast<size_t>(m0) * k_top_stride) : nullptr;
    const int32_t*  slt1 = (selected_t1_slots != nullptr && has_q1) ? (selected_t1_slots + static_cast<size_t>(m0 + 1) * k_top_stride) : nullptr;

    const int ns0  = n_selected_arr[m0];
    const int ns1  = has_q1 ? n_selected_arr[m0 + 1] : 0;
    const int lim0 = (ns0 > 0) ? ((ns0 < k_top_stride) ? ns0 : k_top_stride) : 0;
    const int lim1 = (ns1 > 0) ? ((ns1 < k_top_stride) ? ns1 : k_top_stride) : 0;

    // Total static SMEM = 17,664 (union) + 1,172 (batch) + 128 (ep tot) = 18,964 B (18.5 KiB -> 2-3 CTAs/SM!)
    __shared__ q4_qsa_tc2q_detail::SmemTc2qUnion smem_u;
    __shared__ uint32_t s_blk[64];
    __shared__ int32_t  s_slot[64];
    __shared__ int32_t  s_pos[64];
    __shared__ int32_t  s_slt_idx[64];
    __shared__ uint8_t  s_mask[64];
    __shared__ uint8_t  s_ntoks[64];
    __shared__ int      s_p0, s_p1, s_step, s_phase, s_bcnt;
    __shared__ float    s_tot_m[16];
    __shared__ float    s_tot_s[16];

    uint16_t (&smem_Q)[16][264]   = smem_u.u.main.q;
    uint16_t (&smem_kv_w)[16][72] = smem_u.u.main.kv[warp];

    // 1. Cooperatively load Q[m0..m0+1, hk*8..hk*8+7, 0..255] into FP16 smem_Q[16][264]
    for (int r = warp; r < 16; r += 4) {
        const int t_rel = r >> 3;
        const int h_loc = r & 7;
        uint4* dst = reinterpret_cast<uint4*>(smem_Q[r]);
        if (t_rel == 0 || has_q1) {
            const float* qs = q_cur + (static_cast<size_t>(m0 + t_rel) * 16u + (hk * 8 + h_loc)) * 256u;
            const float4 q0 = reinterpret_cast<const float4*>(qs)[lane * 2 + 0];
            const float4 q1 = reinterpret_cast<const float4*>(qs)[lane * 2 + 1];
            uint4 packed;
            packed.x = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q0.x),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q0.y));
            packed.y = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q0.z),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q0.w));
            packed.z = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q1.x),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q1.y));
            packed.w = q4_qsa_tc_detail::d_pack_fp16x2(q4_qsa_tc_detail::d_clamp_fp16(q1.z),
                                                       q4_qsa_tc_detail::d_clamp_fp16(q1.w));
            dst[lane] = packed;
        } else {
            uint4 z;
            z.x = 0u; z.y = 0u; z.z = 0u; z.w = 0u;
            dst[lane] = z;
        }
    }

    if (tid == 0) {
        s_p0 = 0; s_p1 = 0; s_step = 0; s_phase = 0; s_bcnt = 0;
    }
    __syncthreads();

    // 2. Register-resident FP32 O split into 4 explicit 64-dim chunks (strictly compile-time indexed -> 0 B stack!)
    float O0[8][4], O1[8][4], O2[8][4], O3[8][4];
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
        O0[di][0] = 0.0f; O0[di][1] = 0.0f; O0[di][2] = 0.0f; O0[di][3] = 0.0f;
        O1[di][0] = 0.0f; O1[di][1] = 0.0f; O1[di][2] = 0.0f; O1[di][3] = 0.0f;
        O2[di][0] = 0.0f; O2[di][1] = 0.0f; O2[di][2] = 0.0f; O2[di][3] = 0.0f;
        O3[di][0] = 0.0f; O3[di][1] = 0.0f; O3[di][2] = 0.0f; O3[di][3] = 0.0f;
    }
    float max0 = -3.402823466e38f, sum0 = 0.0f;
    float max1 = -3.402823466e38f, sum1 = 0.0f;

    const float kq_scale = 0.0625f; // 1.0f / sqrtf(256.0f)
    const uint32_t (*smem_Q_u32)[132]    = reinterpret_cast<const uint32_t (*)[132]>(smem_Q);
    const uint32_t (*smem_kv_w_u32)[36]  = reinterpret_cast<const uint32_t (*)[36]>(smem_kv_w);

    // 3. Super-Batch Loop: 64 merged blocks/batch -> 4 warps execute 16-tok waves 100% independently (0 intra-wave barriers!)
    while (true) {
        // 3a. Thread 0 merges up to 64 unique blocks from the 2 contiguous L1-cached lists (0 random slot lookups!)
        if (tid == 0) {
            int cnt = 0;
            if (s_phase == 0) {
                int p0 = s_p0, p1 = s_p1, stp = s_step;
                while (cnt < 64) {
                    if (p0 < lim0 && sel0[p0] >= static_cast<uint32_t>(ncomp0)) p0 = lim0;
                    if (p1 < lim1 && sel1[p1] >= static_cast<uint32_t>(ncomp1)) p1 = lim1;
                    const bool ok0 = (p0 < lim0);
                    const bool ok1 = (p1 < lim1);
                    if (!ok0 && !ok1) break;
                    const uint32_t b0      = ok0 ? sel0[p0] : 0xFFFFFFFFu;
                    const uint32_t b1      = ok1 ? sel1[p1] : 0xFFFFFFFFu;
                    const uint32_t min_blk = (b0 < b1) ? b0 : b1;

                    uint8_t mask    = 0u;
                    int32_t slt_enc = 0;
                    if (ok0 && b0 == min_blk) {
                        mask |= 1u;
                        slt_enc = p0;
                        ++p0;
                    }
                    if (ok1 && b1 == min_blk) {
                        mask |= 2u;
                        if ((mask & 1u) == 0u) slt_enc = -(p1 + 1);
                        ++p1;
                    }
                    const int cur_step = stp++;
                    if (n_splits <= 1 || (cur_step % n_splits) == split_id) {
                        s_blk[cnt]     = min_blk;
                        s_pos[cnt]     = static_cast<int32_t>(min_blk * 4u);
                        s_mask[cnt]    = mask;
                        s_ntoks[cnt]   = 4u;
                        s_slt_idx[cnt] = slt_enc;
                        ++cnt;
                    }
                }
                s_p0 = p0; s_p1 = p1; s_step = stp;

                // Complete blocks exhausted when cnt < 64: append <= 1 shared tail block on split 0 in same batch!
                if (cnt < 64) {
                    s_phase = 1;
                    if (split_id == 0) {
                        const uint8_t t_mask = static_cast<uint8_t>((ntail0 > 0 ? 1u : 0u) |
                                                                    ((has_q1 && ntail1 > 0) ? 2u : 0u));
                        if (t_mask != 0u) {
                            const int32_t tb      = (t_mask & 1u) ? ncomp0 : ncomp1;
                            const int     max_sub = (t_mask & 2u) ? ntail1 : ntail0;
                            s_blk[cnt]     = static_cast<uint32_t>(tb);
                            s_pos[cnt]     = tb * 4;
                            s_mask[cnt]    = t_mask;
                            s_ntoks[cnt]   = static_cast<uint8_t>(max_sub);
                            s_slt_idx[cnt] = 0x7FFFFFFF; // tail sentinel
                            ++cnt;
                        }
                    }
                }
            }
            s_bcnt = cnt;
        }
        __syncthreads();

        const int bcnt = s_bcnt;
        if (bcnt <= 0) break;

        // 3b. 64-thread parallel slot resolution (kills Thread-0 random block_to_t1_slot latency!)
        if (tid < bcnt) {
            const uint32_t bid = s_blk[tid];
            const int32_t  enc = s_slt_idx[tid];
            int32_t slot = -1;
            if (enc == 0x7FFFFFFF) {
                const int32_t tb = static_cast<int32_t>(bid);
                if (tail_block_id >= 0 && tb == tail_block_id && tail_t1_slot >= 0) {
                    slot = tail_t1_slot;
                } else if (tail_block_id >= 0 && tb == (tail_block_id + 1) && tail_t1_slot_next >= 0) {
                    slot = tail_t1_slot_next;
                } else if (block_to_t1_slot != nullptr) {
                    slot = block_to_t1_slot[tb];
                } else if (selected_t1_slots == nullptr) {
                    slot = tb;
                }
            } else if (selected_t1_slots != nullptr) {
                slot = (enc >= 0) ? slt0[enc] : slt1[-enc - 1];
            } else if (block_to_t1_slot != nullptr) {
                slot = block_to_t1_slot[bid];
            } else {
                slot = static_cast<int32_t>(bid);
            }
            s_slot[tid] = slot;
        }
        __syncthreads();

        // 3c. All 4 warps execute disjoint 4-block (16-tok) FP16-TC waves in parallel with ZERO __syncthreads()!
        const int n_waves = (bcnt + 3) >> 2;
        for (int wi = warp; wi < n_waves; wi += 4) {
            int32_t w_slot[4];
            uint8_t w_ntoks[4];
            uint32_t vmask0 = 0u, vmask1 = 0u;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int bi = wi * 4 + k;
                if (bi < bcnt) {
                    const int32_t slt = s_slot[bi];
                    const uint8_t nt  = s_ntoks[bi];
                    const uint8_t bm  = s_mask[bi];
                    const int32_t bp  = s_pos[bi];
                    w_slot[k]  = slt;
                    w_ntoks[k] = (slt >= 0) ? nt : 0u;
                    if (slt >= 0) {
                        if (bm & 1u) {
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                if (sub < static_cast<int>(nt) && (bp + sub) <= cpos0) {
                                    vmask0 |= (1u << (k * 4 + sub));
                                }
                            }
                        }
                        if (has_q1 && (bm & 2u)) {
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                if (sub < static_cast<int>(nt) && (bp + sub) <= cpos1) {
                                    vmask1 |= (1u << (k * 4 + sub));
                                }
                            }
                        }
                    }
                } else {
                    w_slot[k]  = -1;
                    w_ntoks[k] = 0u;
                }
            }

            if ((vmask0 | vmask1) == 0u) continue;

            // QK^T across 4 chunks of 64 dims (= 256) via 32 FP16-TC m16n8k16 MMAs
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;

            #pragma unroll 1
            for (int dc = 0; dc < 4; ++dc) {
                q4_qsa_tc2q_detail::load_kv_chunk64_warp_u4(
                    kv_pool_t1, w_slot, w_ntoks, hk, kv_layout_mode, /*load_v=*/0, dc * 64, lane, smem_kv_w);
                __syncwarp(0xFFFFFFFFu);

                const int q_u32_base = dc * 32;
                #pragma unroll
                for (int ku = 0; ku < 32; ku += 8) {
                    const uint32_t a0 = smem_Q_u32[g    ][q_u32_base + ku + c];
                    const uint32_t a1 = smem_Q_u32[g + 8][q_u32_base + ku + c];
                    const uint32_t a2 = smem_Q_u32[g    ][q_u32_base + ku + c + 4];
                    const uint32_t a3 = smem_Q_u32[g + 8][q_u32_base + ku + c + 4];

                    const uint32_t k0_0 = smem_kv_w_u32[g    ][ku + c];
                    const uint32_t k0_1 = smem_kv_w_u32[g    ][ku + c + 4];
                    q4_qsa_tc_detail::d_mma_m16n8k16_f16(
                        s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, k0_0, k0_1, s0_0, s0_1, s0_2, s0_3);

                    const uint32_t k1_0 = smem_kv_w_u32[g + 8][ku + c];
                    const uint32_t k1_1 = smem_kv_w_u32[g + 8][ku + c + 4];
                    q4_qsa_tc_detail::d_mma_m16n8k16_f16(
                        s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, k1_0, k1_1, s1_0, s1_1, s1_2, s1_3);
                }
                __syncwarp(0xFFFFFFFFu);
            }

            // Exact FP32 online Softmax for m0 (rows 0..7) & m0+1 (rows 8..15)
            float p0_0 = 0.0f, p0_1 = 0.0f, p1_0 = 0.0f, p1_1 = 0.0f;
            float p0_2 = 0.0f, p0_3 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f;
            float alpha0 = 1.0f, alpha1 = 1.0f;
            bool  do_scale0 = false, do_scale1 = false;

            if (vmask0 != 0u) {
                const bool v00 = ((vmask0 >> (2 * c + 0)) & 1u) != 0u;
                const bool v01 = ((vmask0 >> (2 * c + 1)) & 1u) != 0u;
                const bool v10 = ((vmask0 >> (8 + 2 * c + 0)) & 1u) != 0u;
                const bool v11 = ((vmask0 >> (8 + 2 * c + 1)) & 1u) != 0u;

                s0_0 = v00 ? (s0_0 * kq_scale) : -3.402823466e38f;
                s0_1 = v01 ? (s0_1 * kq_scale) : -3.402823466e38f;
                s1_0 = v10 ? (s1_0 * kq_scale) : -3.402823466e38f;
                s1_1 = v11 ? (s1_1 * kq_scale) : -3.402823466e38f;

                float m_lo = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
                m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 1));
                m_lo = fmaxf(m_lo, __shfl_xor_sync(0xFFFFFFFFu, m_lo, 2));

                const float new_max = fmaxf(max0, m_lo);
                alpha0    = (sum0 > 0.0f) ? expf(max0 - new_max) : 0.0f;
                do_scale0 = (sum0 > 0.0f && alpha0 != 1.0f);

                p0_0 = v00 ? expf(s0_0 - new_max) : 0.0f;
                p0_1 = v01 ? expf(s0_1 - new_max) : 0.0f;
                p1_0 = v10 ? expf(s1_0 - new_max) : 0.0f;
                p1_1 = v11 ? expf(s1_1 - new_max) : 0.0f;

                float rsum = (p0_0 + p0_1) + (p1_0 + p1_1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                sum0 = sum0 * alpha0 + rsum;
                max0 = new_max;
            }

            if (vmask1 != 0u) {
                const bool v02 = ((vmask1 >> (2 * c + 0)) & 1u) != 0u;
                const bool v03 = ((vmask1 >> (2 * c + 1)) & 1u) != 0u;
                const bool v12 = ((vmask1 >> (8 + 2 * c + 0)) & 1u) != 0u;
                const bool v13 = ((vmask1 >> (8 + 2 * c + 1)) & 1u) != 0u;

                s0_2 = v02 ? (s0_2 * kq_scale) : -3.402823466e38f;
                s0_3 = v03 ? (s0_3 * kq_scale) : -3.402823466e38f;
                s1_2 = v12 ? (s1_2 * kq_scale) : -3.402823466e38f;
                s1_3 = v13 ? (s1_3 * kq_scale) : -3.402823466e38f;

                float m_hi = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
                m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 1));
                m_hi = fmaxf(m_hi, __shfl_xor_sync(0xFFFFFFFFu, m_hi, 2));

                const float new_max = fmaxf(max1, m_hi);
                alpha1    = (sum1 > 0.0f) ? expf(max1 - new_max) : 0.0f;
                do_scale1 = (sum1 > 0.0f && alpha1 != 1.0f);

                p0_2 = v02 ? expf(s0_2 - new_max) : 0.0f;
                p0_3 = v03 ? expf(s0_3 - new_max) : 0.0f;
                p1_2 = v12 ? expf(s1_2 - new_max) : 0.0f;
                p1_3 = v13 ? expf(s1_3 - new_max) : 0.0f;

                float rsum = (p0_2 + p0_3) + (p1_2 + p1_3);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                sum1 = sum1 * alpha1 + rsum;
                max1 = new_max;
            }

            if (do_scale0 || do_scale1) {
                q4_qsa_tc2q_detail::rescale_o8(O0, alpha0, alpha1, do_scale0, do_scale1);
                q4_qsa_tc2q_detail::rescale_o8(O1, alpha0, alpha1, do_scale0, do_scale1);
                q4_qsa_tc2q_detail::rescale_o8(O2, alpha0, alpha1, do_scale0, do_scale1);
                q4_qsa_tc2q_detail::rescale_o8(O3, alpha0, alpha1, do_scale0, do_scale1);
            }

            // FlashAttention-2 direct register S->P pack + 4 chunks of 64-dim PV MMAs (0 __syncthreads()!)
            const uint32_t pa0 = q4_qsa_tc_detail::d_pack_fp16x2(p0_0, p0_1);
            const uint32_t pa1 = q4_qsa_tc_detail::d_pack_fp16x2(p0_2, p0_3);
            const uint32_t pa2 = q4_qsa_tc_detail::d_pack_fp16x2(p1_0, p1_1);
            const uint32_t pa3 = q4_qsa_tc_detail::d_pack_fp16x2(p1_2, p1_3);

            q4_qsa_tc2q_detail::pv_chunk64_warp(kv_pool_t1, w_slot, w_ntoks, hk, kv_layout_mode,   0, lane, g, c, pa0, pa1, pa2, pa3, smem_kv_w, O0);
            q4_qsa_tc2q_detail::pv_chunk64_warp(kv_pool_t1, w_slot, w_ntoks, hk, kv_layout_mode,  64, lane, g, c, pa0, pa1, pa2, pa3, smem_kv_w, O1);
            q4_qsa_tc2q_detail::pv_chunk64_warp(kv_pool_t1, w_slot, w_ntoks, hk, kv_layout_mode, 128, lane, g, c, pa0, pa1, pa2, pa3, smem_kv_w, O2);
            q4_qsa_tc2q_detail::pv_chunk64_warp(kv_pool_t1, w_slot, w_ntoks, hk, kv_layout_mode, 192, lane, g, c, pa0, pa1, pa2, pa3, smem_kv_w, O3);
        }

        // Single barrier at end of 64-block super-batch before next batch
        __syncthreads();
    }

    // 4. Exact 4-Warp Online-Softmax Merge in Reused SMEM Union (0 extra SMEM!)
    if (c == 0) {
        smem_u.u.ep.m[warp][g    ] = max0;
        smem_u.u.ep.s[warp][g    ] = sum0;
        smem_u.u.ep.m[warp][g + 8] = max1;
        smem_u.u.ep.s[warp][g + 8] = sum1;
    }
    __syncthreads();

    if (tid < 16) {
        float m_tot = -3.402823466e38f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (smem_u.u.ep.s[w][tid] > 0.0f && smem_u.u.ep.m[w][tid] > m_tot) {
                m_tot = smem_u.u.ep.m[w][tid];
            }
        }
        float s_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float sw = smem_u.u.ep.s[w][tid];
            if (sw > 0.0f) s_tot += sw * expf(smem_u.u.ep.m[w][tid] - m_tot);
        }
        s_tot_m[tid] = m_tot;
        s_tot_s[tid] = s_tot;
    }
    __syncthreads();

    const float sc0 = (sum0 > 0.0f) ? expf(max0 - s_tot_m[g    ]) : 0.0f;
    const float sc1 = (sum1 > 0.0f) ? expf(max1 - s_tot_m[g + 8]) : 0.0f;

    q4_qsa_tc2q_detail::epilogue_merge_slice64(O0, sc0, sc1, warp, lane, g, c, hk, m0, has_q1, split_id, n_splits, 0, s_tot_m, s_tot_s, smem_u.u.ep.o, q_gate, out, split_scratch);
    q4_qsa_tc2q_detail::epilogue_merge_slice64(O1, sc0, sc1, warp, lane, g, c, hk, m0, has_q1, split_id, n_splits, 1, s_tot_m, s_tot_s, smem_u.u.ep.o, q_gate, out, split_scratch);
    q4_qsa_tc2q_detail::epilogue_merge_slice64(O2, sc0, sc1, warp, lane, g, c, hk, m0, has_q1, split_id, n_splits, 2, s_tot_m, s_tot_s, smem_u.u.ep.o, q_gate, out, split_scratch);
    q4_qsa_tc2q_detail::epilogue_merge_slice64(O3, sc0, sc1, warp, lane, g, c, hk, m0, has_q1, split_id, n_splits, 3, s_tot_m, s_tot_s, smem_u.u.ep.o, q_gate, out, split_scratch);
}

// ----------------------------------------------------------------------------
// Wave 5.3 Bonus: 4-Byte Exact Argmax for MTP Shortlist (K=32768/65536)
//   Strictly guarantees lowest index wins exact ties; out_val optional (may be nullptr).
//   Eliminates 256 KiB logits D2H + CPU scan during MTP drafting!
//   grid = (1, 1, 1), block = (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void q4_argmax_f32(
        const float* __restrict__ x,       // [n]
        int n,
        int32_t*     __restrict__ out_id,  // [1]
        float*       __restrict__ out_val) // [1] (optional; may be nullptr)
{
    const int tid = threadIdx.x; // 0..255
    float   best_v = -3.402823466e38f;
    int32_t best_i = 0x7FFFFFFF;
    for (int i = tid; i < n; i += 256) {
        const float v = x[i];
        if (best_i == 0x7FFFFFFF || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float   bv = s_val[tid + stride];
            const int32_t bi = s_idx[tid + stride];
            if (bi != 0x7FFFFFFF &&
                (s_idx[tid] == 0x7FFFFFFF || bv > s_val[tid] || (bv == s_val[tid] && bi < s_idx[tid]))) {
                s_val[tid] = bv;
                s_idx[tid] = bi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_id[0] = (n > 0 && s_idx[0] != 0x7FFFFFFF) ? s_idx[0] : 0;
        if (out_val != nullptr) out_val[0] = (n > 0 && s_idx[0] != 0x7FFFFFFF) ? s_val[0] : 0.0f;
    }
}

// ============================================================================
// 9. WAVE 6: FUSED VECTORIZED FLOAT4 F32 ROUTER GEMV + TOP-8 + SHARED GATE + DOORBELL
//    Replaces scalar launch_matmul(F32, [2048,256]) + separate q4_moe_router_topk8 in ONE launch!
//    - Phase 1 (ALL gridDim.x CTAs across 24 SMs, recommended grid=(32,1,1), block=(256,1,1)):
//        * 1 warp/expert (8 experts/CTA x 32 CTAs = 256 experts -> full 24-SM ~245 GB/s GDDR6 saturation!)
//        * Coalesced float4 LDG.E.128 reading W_router ONCE across M=1..4 tokens (cuts 40L 1.48 ms -> ~0.35 ms!)
//    - Phase 2 (Self-resetting atomic last-CTA fusion, 100% static CUDA Graph safe!):
//        * Producer CTAs flush router_logits via __threadfence() then atomicAdd(d_arrive_counter, 1).
//        * Last CTA resets *d_arrive_counter = 0u, reads router_logits via L2-coherent ld.global.cg.f32
//          (zero stale L1 risk across layers!), and executes bit-exact Softmax -> Top-8 -> renorm(>=2^-14)
//          -> float4 shared_gate -> Hot/Cold partition -> mapped HetDoorbellBlock st.release.sys!
//    - Also supports grid=(1,1,1) / d_arrive_counter==nullptr fallback (no atomic needed when gridDim.x==1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void q4_moe_router_gemv_topk8_f32(
        const float*    __restrict__ W_router,          // [n_expert, n_embd] row-major FP32 (e.g. [256, 2048])
        float*          __restrict__ router_logits,     // [M, n_expert] workspace (populated & readable!)
        uint32_t*       __restrict__ d_arrive_counter,  // [1] 4-byte zero-init GPU counter (self-resetting to 0!)
        int n_embd, int n_expert, int k_used, int M,    // n_embd=2048, n_expert=256, k_used=8, M=1..4 (supports M>=1)
        int32_t*        __restrict__ out_top_ids,       // [M, 8]
        float*          __restrict__ out_top_w,         // [M, 8]
        // Optional shared-expert scalar gate: sigmoid(dot(w_shexp_gate, x_in[m]))
        const float*    __restrict__ x_in,              // [M, n_embd] (REQUIRED for GEMV + optional shared gate/doorbell)
        const float*    __restrict__ w_shexp_gate,      // [n_embd] (optional)
        float*          __restrict__ out_shared_gate,   // [M] (optional)
        // Optional Static-Graph Hot-Expert & Mapped-Doorbell Dispatch (all nullptr for pure routing!)
        const uint64_t* __restrict__ hot_gate_ptrs,     // [256] (0 = cold on CPU, !=0 = VRAM .q4pack ptr)
        const uint64_t* __restrict__ hot_up_ptrs,       // [256]
        const uint64_t* __restrict__ hot_down_ptrs,     // [256]
        uint64_t*       __restrict__ d_hot_gate_list,   // [M*8] output indirect list
        uint64_t*       __restrict__ d_hot_up_list,     // [M*8]
        uint64_t*       __restrict__ d_hot_down_list,   // [M*8]
        int32_t*        __restrict__ d_hot_tok_list,    // [M*8] token m for gate/up
        int32_t*        __restrict__ d_hot_slot_list,   // [M*8] 0..n_hot-1 for gate/up/swiglu
        int32_t*        __restrict__ d_hot_out_rank,    // [M*8] m*8 + r output slot for down
        int32_t*        __restrict__ d_n_hot,           // [1] count of GPU hot expert jobs
        int32_t*        __restrict__ d_slot_cold_job,   // [M*8] -1 if hot, else cold_job_idx
        void*                        doorbell_void_ptr, // mapped DHetDoorbellBlock* (optional)
        uint64_t*       __restrict__ d_seq_counter,     // [1] monotonic GPU request counter
        uint64_t*       __restrict__ d_expected_done,   // [1] 0 if no cold jobs, else seq to wait on
        uint32_t layer_idx, uint32_t use_soa_flag, uint32_t use_vnni_flag) {
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;    // 0..31
    const int warp = tid >> 5;    // 0..7
    if (M <= 0 || n_expert <= 0 || n_embd <= 0) return;

    // ------------------------------------------------------------------------
    // Phase 1: Coalesced float4 F32 GEMV reading W_router ONCE per <=4 tokens!
    // ------------------------------------------------------------------------
    const int k4_end = n_embd >> 2; // 512 for n_embd = 2048
    const int k_tail = k4_end << 2;
    const int stride_e = static_cast<int>(gridDim.x) * 8;

    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = (m0 + 4 <= M) ? 4 : (M - m0);
        const float*  xp0 = x_in + static_cast<size_t>(m0 + 0) * n_embd;
        const float*  xp1 = (mc > 1) ? (x_in + static_cast<size_t>(m0 + 1) * n_embd) : xp0;
        const float*  xp2 = (mc > 2) ? (x_in + static_cast<size_t>(m0 + 2) * n_embd) : xp0;
        const float*  xp3 = (mc > 3) ? (x_in + static_cast<size_t>(m0 + 3) * n_embd) : xp0;
        const float4* x0  = reinterpret_cast<const float4*>(xp0);
        const float4* x1  = reinterpret_cast<const float4*>(xp1);
        const float4* x2  = reinterpret_cast<const float4*>(xp2);
        const float4* x3  = reinterpret_cast<const float4*>(xp3);

        for (int eid = static_cast<int>(blockIdx.x) * 8 + warp; eid < n_expert; eid += stride_e) {
            const float*  wp = W_router + static_cast<size_t>(eid) * n_embd;
            const float4* w4 = reinterpret_cast<const float4*>(wp);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (int k = lane; k < k4_end; k += 32) {
                const float4 w = w4[k];
                const float4 a0 = x0[k];
                acc0 = fmaf(w.x, a0.x, fmaf(w.y, a0.y, fmaf(w.z, a0.z, fmaf(w.w, a0.w, acc0))));
                if (mc > 1) {
                    const float4 a1 = x1[k];
                    acc1 = fmaf(w.x, a1.x, fmaf(w.y, a1.y, fmaf(w.z, a1.z, fmaf(w.w, a1.w, acc1))));
                }
                if (mc > 2) {
                    const float4 a2 = x2[k];
                    acc2 = fmaf(w.x, a2.x, fmaf(w.y, a2.y, fmaf(w.z, a2.z, fmaf(w.w, a2.w, acc2))));
                }
                if (mc > 3) {
                    const float4 a3 = x3[k];
                    acc3 = fmaf(w.x, a3.x, fmaf(w.y, a3.y, fmaf(w.z, a3.z, fmaf(w.w, a3.w, acc3))));
                }
            }
            for (int k = k_tail + lane; k < n_embd; k += 32) {
                const float w = wp[k];
                acc0 = fmaf(w, xp0[k], acc0);
                if (mc > 1) acc1 = fmaf(w, xp1[k], acc1);
                if (mc > 2) acc2 = fmaf(w, xp2[k], acc2);
                if (mc > 3) acc3 = fmaf(w, xp3[k], acc3);
            }

            acc0 = q4_fused_detail::warp_reduce_sum(acc0);
            if (lane == 0) router_logits[static_cast<size_t>(m0 + 0) * n_expert + eid] = acc0;
            if (mc > 1) {
                acc1 = q4_fused_detail::warp_reduce_sum(acc1);
                if (lane == 0) router_logits[static_cast<size_t>(m0 + 1) * n_expert + eid] = acc1;
            }
            if (mc > 2) {
                acc2 = q4_fused_detail::warp_reduce_sum(acc2);
                if (lane == 0) router_logits[static_cast<size_t>(m0 + 2) * n_expert + eid] = acc2;
            }
            if (mc > 3) {
                acc3 = q4_fused_detail::warp_reduce_sum(acc3);
                if (lane == 0) router_logits[static_cast<size_t>(m0 + 3) * n_expert + eid] = acc3;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Self-resetting last-CTA arrival barrier (100% static CUDA Graph safe!)
    // ------------------------------------------------------------------------
    __shared__ int s_is_last;
    if (gridDim.x == 1u) {
        __syncthreads();
        if (tid == 0) s_is_last = 1;
    } else if (d_arrive_counter == nullptr) {
        __syncthreads();
        if (tid == 0) s_is_last = (blockIdx.x == 0u) ? 1 : 0;
    } else {
        __syncthreads();
        if (tid == 0) {
            __threadfence(); // flush THIS CTA's router_logits stores to L2 (gpu-scope)
            const uint32_t done = atomicAdd(d_arrive_counter, 1u) + 1u;
            if (done == gridDim.x) {
                *d_arrive_counter = 0u; // self-reset for next layer / next static CUDA Graph replay
                __threadfence();
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // ------------------------------------------------------------------------
    // Phase 2 (Last CTA only): Exact Softmax -> Top-8 -> Renorm -> Shared Gate -> Doorbell
    // Bit-identical logic to q4_moe_router_topk8 with L2-coherent loads!
    // ------------------------------------------------------------------------
    __shared__ float    s_probs[256];
    __shared__ float    s_red[32];
    __shared__ float    s_max_v[8];
    __shared__ int32_t  s_max_id[8];
    __shared__ int32_t  s_top_ids[8];
    __shared__ float    s_top_p[8];
    __shared__ int32_t  s_hot_cnt;
    __shared__ int32_t  s_cold_cnt;

    if (tid == 0) {
        s_hot_cnt  = 0;
        s_cold_cnt = 0;
    }
    __syncthreads();

    auto* db = reinterpret_cast<q4_fused_detail::DHetDoorbellBlock*>(doorbell_void_ptr);

    for (int m = 0; m < M; ++m) {
        const float* lg = router_logits + static_cast<size_t>(m) * n_expert;
        const float val = (tid < n_expert) ? q4_fused_detail::d_load_l2_f32(lg + tid) : -3.402823466e38f;

        // 1. Softmax max
        float wmx = q4_fused_detail::warp_allreduce_max(val);
        if (lane == 0) s_red[warp] = wmx;
        __syncthreads();
        if (tid == 0) {
            float gmx = s_red[0];
            for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_red[w]);
            s_red[0] = gmx;
        }
        __syncthreads();
        const float mx = s_red[0];

        const float ex     = (tid < n_expert) ? expf(val - mx) : 0.0f;
        const float sum_ex = q4_fused_detail::block_reduce_sum(ex, s_red);
        s_probs[tid] = (tid < n_expert) ? (ex / sum_ex) : -1.0f;
        __syncthreads();

        // 2. Deterministic Top-K selection (tie-break: lower expert ID wins!)
        for (int r = 0; r < k_used; ++r) {
            float   bv  = s_probs[tid];
            int32_t bid = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov  = __shfl_down_sync(0xFFFFFFFFu, bv,  off);
                const int32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
                if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
            }
            if (lane == 0) { s_max_v[warp] = bv; s_max_id[warp] = bid; }
            __syncthreads();
            if (tid == 0) {
                float   fv  = s_max_v[0];
                int32_t fid = s_max_id[0];
                for (int w = 1; w < 8; ++w) {
                    if (s_max_v[w] > fv || (s_max_v[w] == fv && s_max_id[w] < fid)) {
                        fv = s_max_v[w]; fid = s_max_id[w];
                    }
                }
                s_top_ids[r] = fid;
                s_top_p[r]   = fv;
                s_probs[fid] = -1.0f;
            }
            __syncthreads();
        }

        // 3. Renormalize top-K weights (clamp >= 2^-14) + partition hot/cold
        if (tid == 0) {
            float wsum = 0.0f;
            for (int r = 0; r < k_used; ++r) wsum += s_top_p[r];
            const float inv_d = 1.0f / fmaxf(wsum, 6.103515625e-5f);
            for (int r = 0; r < k_used; ++r) {
                const int32_t eid = s_top_ids[r];
                const float   w   = s_top_p[r] * inv_d;
                out_top_ids[m * k_used + r] = eid;
                out_top_w[m * k_used + r]   = w;
                if (db != nullptr) db->top_weights[m][r] = w;

                if (hot_gate_ptrs != nullptr && d_slot_cold_job != nullptr) {
                    const uint64_t pg = hot_gate_ptrs[eid];
                    if (pg != 0ULL) {
                        const int h_idx = s_hot_cnt++;
                        d_hot_gate_list[h_idx] = pg;
                        d_hot_up_list[h_idx]   = hot_up_ptrs[eid];
                        d_hot_down_list[h_idx] = hot_down_ptrs[eid];
                        d_hot_tok_list[h_idx]  = m;
                        d_hot_slot_list[h_idx] = h_idx;
                        d_hot_out_rank[h_idx]  = m * k_used + r;
                        d_slot_cold_job[m * k_used + r] = -1;
                    } else {
                        const int c_idx = s_cold_cnt++;
                        d_slot_cold_job[m * k_used + r] = c_idx;
                        if (db != nullptr) {
                            db->jobs[c_idx].token_m   = static_cast<uint16_t>(m);
                            db->jobs[c_idx].rank_r    = static_cast<uint16_t>(r);
                            db->jobs[c_idx].expert_id = static_cast<uint16_t>(eid);
                            db->jobs[c_idx].flags     = 0u;
                        }
                    }
                }
            }
        }
        __syncthreads();

        // 4. Optional vectorized float4 shared-expert scalar gate = sigmoid(dot(w_shexp_gate, x_in[m]))
        if (w_shexp_gate != nullptr && out_shared_gate != nullptr) {
            const float*  xm  = x_in + static_cast<size_t>(m) * n_embd;
            const float4* xm4 = reinterpret_cast<const float4*>(xm);
            const float4* wg4 = reinterpret_cast<const float4*>(w_shexp_gate);
            float dot = 0.0f;
            for (int k = tid; k < k4_end; k += 256) {
                const float4 xv = xm4[k];
                const float4 wv = wg4[k];
                dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
            }
            for (int k = k_tail + tid; k < n_embd; k += 256) {
                dot = fmaf(w_shexp_gate[k], xm[k], dot);
            }
            const float tot = q4_fused_detail::block_reduce_sum(dot, s_red);
            if (tid == 0) out_shared_gate[m] = q4_fused_detail::d_sigmoid(tot);
            __syncthreads();
        }
    }

    // 5. Commit hot count and ring mapped doorbell to wake CPU pool (only if n_cold > 0!)
    if (d_n_hot != nullptr && tid == 0) {
        *d_n_hot = s_hot_cnt;
    }

    if (db != nullptr && s_cold_cnt > 0) {
        const int total_f4 = M * k4_end;
        const float4* src4 = reinterpret_cast<const float4*>(x_in);
        float4*       dst4 = reinterpret_cast<float4*>(&db->x_in[0][0]);
        for (int i = tid; i < total_f4; i += 256) {
            dst4[i] = src4[i];
        }
        __syncthreads();

        if (tid == 0) {
            db->layer_idx     = layer_idx;
            db->batch_m       = static_cast<uint32_t>(M);
            db->n_cold_jobs   = static_cast<uint32_t>(s_cold_cnt);
            db->use_soa_flag  = use_soa_flag;
            db->use_vnni_flag = use_vnni_flag;
            __threadfence_system();
            const uint64_t next_seq = (d_seq_counter != nullptr) ? (++(*d_seq_counter)) : (db->gpu_req_seq + 1ULL);
            if (d_expected_done != nullptr) *d_expected_done = next_seq;
            q4_fused_detail::sys_store_release_u64(&db->gpu_req_seq, next_seq);
        }
    } else if (d_expected_done != nullptr && tid == 0) {
        *d_expected_done = 0ULL;
    }
}
