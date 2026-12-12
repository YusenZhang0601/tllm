#pragma once
// Phase 2 WP-E: C=2048 Ping-Pong PCIe + CPU Co-Compute Prefill Scheduler,
// Adaptive B_cross (~480 tok) MoE Routing & Token-Grouping, Chunked Causal GDN/QSA
// 32K..1M Prefill Planner (VRAM scratch strictly <= 256 MiB), and BF16-TC(F32) / FP32
// Kernel Dispatch + Software Reference Simulator for qwen4-native.exe.
//
// Zero third-party dependencies (C++20 stdlib only).

#include "cuda_driver.h"
#include "quant.h"
#include "types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

namespace het {
class HetThreadPool;
} // namespace het

// CLI flag --prefill-tc fp32|bf16|split_bf16|selective_bf16.
// CRITICAL RED-TEAM GUARDRAIL: Default is FP32 until Gate 4 independently certifies
// BF16_TC, SPLIT_BF16, or SELECTIVE_BF16 (KL <= 2.5e-4, PPL <= 0.10%, 0 high-confidence flips).
//   - SPLIT_BF16: 2-term activation (x_hi, x_lo) + 1-term 0-ULP weight B -> KL ~ 1e-7 Tier A!
//   - SELECTIVE_BF16 (Wave 4 §3.4, DEFAULT OFF pending Gate 4): keeps <4% sensitive control
//     projections (hc_*, ssm_beta_alpha, idx_*, router, lm_head) in SPLIT_BF16/FP32 while
//     running 96% heavyweight MoE / QKV / Out in 1-term 27.27 TFLOPS BF16-TC(F32)!
enum class PrefillTcMode : uint8_t {
    FP32           = 0,
    BF16_TC        = 1,
    SPLIT_BF16     = 2,
    SELECTIVE_BF16 = 3,
};

// Projection sensitivity classification for PrefillTcMode::SELECTIVE_BF16 (Wave 4 §3.4).
enum class PrefillProjKind : uint8_t {
    HEAVY_MOE_FFN      = 0, // Routed + shared expert gate/up/down -> 1-term BF16_TC
    HEAVY_ATTN_QKV_OUT = 1, // GDN qkvz/ssm_out, QSA q/k/v/o -> 1-term BF16_TC
    SENSITIVE_HC       = 2, // hc_*_down / hc_*_up (wide residual ±200..±1000) -> SPLIT_BF16
    SENSITIVE_SSM_CTRL = 3, // ssm_beta_alpha / GDN gating -> SPLIT_BF16
    SENSITIVE_INDEXER  = 4, // QSA idx_q / idx_k / idx_w -> SPLIT_BF16
    SENSITIVE_ROUTER   = 5, // MoE ffn_gate_inp router -> FP32 (tiny [B, 256])
    SENSITIVE_LM_HEAD  = 6, // output.weight / MTP head -> FP32 (exact logits)
};

bool          parse_prefill_tc_mode(const std::string& s, PrefillTcMode& out) noexcept;
const char*   prefill_tc_mode_name(PrefillTcMode mode) noexcept;
PrefillTcMode resolve_effective_tc_mode(PrefillTcMode mode, PrefillProjKind proj) noexcept;

// Adaptive 3-zone cold-expert routing regime (PHASE2_KERNEL_AND_REPACK_SPEC.md §4.1 & §4.3):
//   B <= 128        -> CPU_ONLY_14T          (DDR5 74.13 GB/s is 6.0x faster than PCIe 12.31 GB/s)
//   128 < B < 512   -> HYBRID_SINGLE_SLAB    (M_e >= 24 cold experts -> GPU single slab; light -> CPU)
//   B >= 512..2048  -> PINGPONG_2X41M_CO_CPU (2 x 41.25 MiB PCIe Ping-Pong + CPU 20T ~21% dynamic co-compute)
enum class PrefillRouteMode : uint8_t {
    CPU_ONLY_14T          = 0,
    HYBRID_SINGLE_SLAB    = 1,
    PINGPONG_2X41M_CO_CPU = 2,
};

const char* prefill_route_mode_name(PrefillRouteMode mode) noexcept;

enum class ExpertRouteTarget : uint8_t {
    VRAM_HOT      = 0, // Already pinned in VRAM hot-expert pool (0 PCIe bytes)
    GPU_PCIE_SLAB = 1, // Streamed host -> GPU via Ping-Pong pinned slab
    CPU_INPLACE   = 2, // Computed in-place on host CPU DDR5
};

// Tony physical constants (hardware_ledger.json + PHASE2_KERNEL_AND_REPACK_SPEC.md §4).
struct PrefillHardwareProfile {
    double   gpu_bf16_tflops          = 27.27;   // RTX 4060 Ada sm_89 BF16-TC(F32) measured
    double   gpu_fp32_tflops          = 12.59;   // RTX 4060 Ada sm_89 FP32 SIMD measured
    double   gpu_tc_efficiency        = 0.34;    // Effective end-to-end grouped-MoE TFLOPS fraction (~9.27 TFLOPS incl. Zipf padding/gather/accum)
    double   pcie_h2d_gbps            = 12.314;  // PCIe Gen4 x8 pinned H2D measured
    double   cpu_fp32_gflops          = 360.0;   // Measured Tony i5-14600KF 18T NCL-4 FP32 concurrent with Ping-Pong (#125: 358 GFLOPS!)
    double   ddr5_gbps                = 74.13;   // i5-14600KF 14T DDR5-6000 measured
    uint32_t cpu_threads_small        = 14;      // 14T (6P+8E) optimal for DDR5-bound B <= 40
    uint32_t cpu_threads_prefill      = 20;      // 18T/20T pinned HetThreadPool for compute-bound co-compute
    uint32_t b_cpu_only_max           = 40;      // B <= 40 -> 100% CPU in-place; B >= 41 uses GPU single-slab + CPU!
    uint32_t b_cross                  = 480;     // Analytical crossover tok count
    uint32_t b_pingpong_min           = 512;     // B >= 512 -> 2 x 41.25 MiB Ping-Pong + CPU co-compute
    uint32_t hybrid_me_threshold      = 4;       // 40 < B < 512: M_e >= 4 eligible for GPU single-slab equilibrium!
    uint32_t max_chunk_tokens         = 2048;    // C = 2048 default Cold-32K+ chunk (<= 256 MiB scratch)
    uint64_t slab_budget_bytes        = 42240ULL * 1024ULL;       // 41.25 MiB = 32 * 1,320 KiB (or 26 * 1,608 KiB NCL-4)
    uint64_t vram_scratch_limit_bytes = 256ULL * 1024ULL * 1024ULL; // Hard <= 256 MiB default scratch ceiling!
    uint32_t max_slab_pairs           = 2560;    // Bounds per-slab activation scratch <= 50 MiB

    // Clean-desktop high-headroom C = 4096 tier (Wave 4 §3.4): cuts 32K PCIe cold rounds
    // from 64 (C=512) -> 8 (C=4096) within 448 MiB temporary scratch (strictly desktop-safe!).
    static PrefillHardwareProfile clean_desktop_c4096() noexcept {
        PrefillHardwareProfile p{};
        p.max_chunk_tokens         = 4096u;
        p.max_slab_pairs           = 4096u;
        p.slab_budget_bytes        = 42240ULL * 1024ULL;       // 41.25 MiB
        p.vram_scratch_limit_bytes = 448ULL * 1024ULL * 1024ULL; // Fits C=4096 + 2x41.25M + 4096 pairs (418.8 MiB)
        return p;
    }
};

// Exact 24-byte ABI match to GroupedExpertDescDev in kernels/qwen4_sm89_bf16tc.cu.
struct GroupedExpertDesc {
    uint64_t weight_byte_offset = 0; // byte offset inside PCIe slab, OR absolute 64-bit CUdeviceptr when W_slab == nullptr (VRAM-hot batch!)
    int32_t  token_offset       = 0; // start row in slab-local gathered activation buffer
    int32_t  token_count        = 0; // M_e >= 1
    int32_t  m_tile_start       = 0; // prefix sum of ceil(M_e / BM)
    int32_t  m_tile_count       = 0; // ceil(M_e / BM)
};
static_assert(sizeof(GroupedExpertDesc) == 24, "GroupedExpertDesc ABI mismatch with CUDA kernel");

struct ExpertGroup {
    int32_t           expert_id     = 0;
    int32_t           global_offset = 0; // offset in global sorted [B*k_used] arrays
    int32_t           token_count   = 0; // M_e >= 1
    ExpertRouteTarget target        = ExpertRouteTarget::CPU_INPLACE;
    int32_t           slab_idx      = -1; // >= 0 iff target == GPU_PCIE_SLAB
};

// Execution plan for a single <= 41.25 MiB Ping-Pong PCIe slab (or the VRAM-hot expert batch).
struct PingPongSlabPlan {
    int32_t  slab_idx          = 0;
    bool     is_vram_hot       = false;
    bool     is_ncl4           = false; // true => all experts in this cold slab use NCL-4 Compact (#101 ABI)
    int32_t  bm_tile           = 64;    // 32 for small-M_e (max M_e <= 32) BF16_TC NCL-4 slabs, 64 for BF16_TC/SPLIT_BF16, 32 for FP32
    uint64_t total_weight_bytes = 0; // <= 41.25 MiB for PCIe slabs
    int32_t  total_pairs       = 0;  // <= max_slab_pairs
    int32_t  total_m_tiles     = 0;  // sum of m_tile_count across experts in this slab

    std::vector<int32_t>           expert_ids;
    std::vector<GroupedExpertDesc> gate_descs;
    std::vector<GroupedExpertDesc> up_descs;
    std::vector<GroupedExpertDesc> down_descs;

    // Slab-local gather/scatter maps (each entry maps to [0..total_pairs-1], or -1 if absent from slab)
    std::vector<int32_t> pair_to_token;        // [total_pairs] -> token index in [0..B-1]
    std::vector<int32_t> rank_to_local_pair;   // [B * k_used]  -> [0..total_pairs-1] or -1
};

// Complete layer-level MoE routing, token-grouping, Ping-Pong slabbing, and CPU co-compute plan.
struct MoEGroupPlan {
    uint32_t         batch_tokens = 0;
    uint32_t         n_expert     = 256;
    uint32_t         k_used       = 8;
    PrefillRouteMode route_mode   = PrefillRouteMode::CPU_ONLY_14T;
    PrefillTcMode    tc_mode      = PrefillTcMode::FP32;
    uint32_t         cpu_threads  = 14;

    // Global conservation arrays (size == batch_tokens * k_used):
    // pair_to_token[p] in [0..B-1]; rank_to_pair[b * k_used + r] is a bijection onto [0..B*k_used-1].
    std::vector<int32_t>     pair_to_token;
    std::vector<int32_t>     rank_to_pair;
    std::vector<ExpertGroup> active_experts; // sorted by expert_id ascending

    // Partitioned execution groups:
    std::vector<PingPongSlabPlan> hot_vram_batches; // VRAM-resident hot experts (0 PCIe transfer, each <= max_slab_pairs)
    std::vector<PingPongSlabPlan> pcie_slabs;       // <= 41.25 MiB & <= max_slab_pairs each, double-buffered Ping-Pong

    // CPU in-place cold experts (computed concurrently with GPU Ping-Pong slabs!)
    std::vector<int32_t> cpu_expert_ids;
    std::vector<int32_t> cpu_expert_offsets;      // offset in cpu_pair_to_token
    std::vector<int32_t> cpu_expert_counts;       // M_e per CPU expert
    std::vector<int32_t> cpu_pair_to_token;       // [cpu_pairs]
    std::vector<int32_t> cpu_rank_to_local_pair;  // [B * k_used] -> [0..cpu_pairs-1] or -1

    // Exact telemetry & analytical equilibrium estimates
    uint32_t total_routed_pairs       = 0; // strictly == batch_tokens * k_used
    uint32_t hot_pairs                = 0;
    uint32_t gpu_slab_pairs           = 0;
    uint32_t cpu_pairs                = 0;
    uint32_t active_hot_experts       = 0;
    uint32_t active_gpu_slab_experts  = 0;
    uint32_t active_cpu_experts       = 0;
    double   cpu_cold_expert_fraction = 0.0;
    uint64_t pcie_bytes_planned       = 0;
    uint64_t pinned_host_bytes_needed = 0; // 0 (CPU-only), 1 slab (hybrid), or 2 slabs (Ping-Pong)
    double   est_pcie_ms              = 0.0;
    double   est_cpu_ms               = 0.0;
    double   est_gpu_compute_ms       = 0.0;
};

// Builds an adaptive, load-balanced, strictly conserving MoE token-grouping + Ping-Pong slab plan.
// Optional `cold_ncl4_mask[n_expert]` marks cold experts stored in NCL-4 Compact format (#101);
// NCL-4 and .q4pack v2/AoS experts are NEVER mixed inside the same PCIe slab!
MoEGroupPlan build_moe_group_plan(
    uint32_t batch_tokens,
    uint32_t n_expert,
    uint32_t k_used,
    const int32_t* top_ids,       // [batch_tokens * k_used]
    const uint8_t* hot_mask,      // [n_expert] non-zero iff resident in VRAM hot pool (nullable -> all cold)
    uint64_t gate_expert_bytes,
    uint64_t up_expert_bytes,
    uint64_t down_expert_bytes,
    uint32_t n_embd,
    uint32_t n_ff_exp,
    PrefillTcMode tc_mode,
    bool gpu_enabled,
    const PrefillHardwareProfile& hw = PrefillHardwareProfile{},
    const uint8_t* cold_ncl4_mask    = nullptr, // [n_expert] non-zero iff cold expert is NCL-4 Compact
    uint64_t ncl4_gate_expert_bytes  = 0,
    uint64_t ncl4_up_expert_bytes    = 0,
    uint64_t ncl4_down_expert_bytes  = 0);

// Populates a VRAM-hot batch's `gate_descs`, `up_descs`, `down_descs` with absolute 64-bit
// `CUdeviceptr_t` addresses from `hot_exp_{gate,up,down}[eid]` so hot batches execute via
// the exact same 3 Grouped-GEMM + 1 SwiGLU launches (`W_slab == nullptr`) as cold PCIe slabs!
bool populate_hot_vram_batch_descriptors(
    PingPongSlabPlan& hot_batch,
    const CUdeviceptr_t* hot_exp_gate,
    const CUdeviceptr_t* hot_exp_up,
    const CUdeviceptr_t* hot_exp_down,
    uint32_t n_expert,
    std::string& err);

// Strict verification helper (used by unit tests & Gate 0 self-checks):
// Verifies sum(group_counts) == B * k_used, bijection of rank_to_pair, exact 1-of-3 coverage of
// every routed (b, r) pair, and hard slab byte/pair bounds.
bool verify_moe_group_plan_conservation(
    const MoEGroupPlan& plan,
    const int32_t* top_ids,
    uint64_t max_slab_bytes,
    uint32_t max_slab_pairs,
    std::string& err);

// ============================================================================
// Chunked Causal GDN/QSA Prefill Planner (32K / 64K / 128K / 256K / 512K / 1M)
// Keeps VRAM scratch strictly <= vram_scratch_limit_bytes (<= 256 MiB) with ZERO OOM!
// ============================================================================

struct CausalPrefillChunk {
    uint32_t         chunk_idx                = 0;
    uint32_t         pos_begin                = 0;
    uint32_t         n_tokens                 = 0; // <= 2048
    uint32_t         attn_subchunk_tokens     = 0; // <= 512 (bounds GDN qkvz / QSA Q scratch)
    uint32_t         indexer_subbatch_tokens  = 0; // bounds QSA Indexer score scratch <= 16 MiB even at 1M!
    PrefillRouteMode moe_route_mode           = PrefillRouteMode::CPU_ONLY_14T;
    uint64_t         slab_budget_bytes        = 0; // <= 41.25 MiB
    uint32_t         max_slab_pairs           = 0;
    uint64_t         peak_attn_vram_bytes     = 0;
    uint64_t         peak_moe_vram_bytes      = 0;
    uint64_t         peak_vram_scratch_bytes  = 0; // max(attn, moe) <= limit <= 256 MiB
    uint64_t         pinned_host_bytes        = 0; // 0, 1*slab, or 2*slab
};

struct ChunkedPrefillPlan {
    uint32_t start_pos                  = 0;
    uint32_t total_tokens               = 0;
    uint64_t vram_scratch_limit_bytes   = 256ULL * 1024ULL * 1024ULL;
    uint64_t peak_vram_scratch_bytes    = 0;
    uint64_t peak_pinned_host_bytes     = 0;
    std::vector<CausalPrefillChunk> chunks;
};

ChunkedPrefillPlan build_chunked_prefill_plan(
    uint32_t total_prompt_tokens,
    uint32_t start_pos,
    const Qwen4Config& cfg,
    bool gpu_enabled,
    uint64_t vram_scratch_limit_bytes = 256ULL * 1024ULL * 1024ULL,
    const PrefillHardwareProfile& hw = PrefillHardwareProfile{});

// ============================================================================
// Kernel Name Selectors & Exact Software BF16-TC(F32) Reference Simulator
// ============================================================================

const char* prefill_dense_kernel_name(GGMLType type, PrefillTcMode mode, bool is_soa) noexcept;
const char* prefill_grouped_kernel_name(GGMLType type, PrefillTcMode mode, bool is_soa) noexcept;
// Wave 4 Zero-Copy NCL-4 Compact grouped-GEMM kernel name (IQ3_S, IQ3_XXS, IQ2_S/XS->iq2_k16, IQ2_XXS, IQ1_M).
const char* prefill_grouped_ncl4_kernel_name(GGMLType type, PrefillTcMode mode) noexcept;
// Wave 5c Small-M_e (BM=32, BN=64, 8 KiB SMEM -> up to 6 CTAs/SM) NCL-4 BF16_TC grouped-GEMM kernel name.
const char* prefill_grouped_ncl4_m32_kernel_name(GGMLType type, PrefillTcMode mode) noexcept;
// Wave 5 skinny BM=32, BN=32 Q8_0 kernel (w_down_inj [512,260], ssm_beta_alpha, idx_k, router) &
// fused HC w_up + hc_pre_gated_mean kernel (0 intermediate d_pf_qkvz_ DRAM traffic!).
const char* prefill_skinny_q8_0_kernel_name(PrefillTcMode mode) noexcept;
const char* prefill_hc_up_gated_mean_kernel_name(PrefillTcMode mode) noexcept;

// Exact NCL-4 Compact (TILE_R=32, Split-Lo/Hi-8) layout geometry & 0-ULP reference simulator
// matching WP-C frozen ABI (#101) byte-for-byte for offline GPU FmtNCL4 verification & fallback.
bool   ncl4_compact_supported_type(GGMLType type) noexcept;
size_t ncl4_compact_body_block_bytes(GGMLType type) noexcept;
size_t ncl4_compact_strip_bytes(GGMLType type, int64_t K) noexcept;
size_t ncl4_compact_matrix_bytes(GGMLType type, int64_t K, int64_t N) noexcept;
bool   pack_ggml_matrix_to_ncl4_compact(GGMLType type, const void* src_W_ggml,
                                        void* dst_W_ncl4, int64_t K, int64_t N) noexcept;
float  vec_dot_ncl4_sim_f32(GGMLType type, const void* W_ncl4, int64_t K, int64_t row,
                            const float* x, PrefillTcMode mode) noexcept;

// Bit-exact CPU software simulator of sm_89 BF16-TC(F32) kernel math for ALL 11 GGML formats + BF16:
//   - Weights: 0-ULP exact unscaled BF16 values
//   - Activations X: IEEE round-to-nearest-even FP32 -> BF16
//   - MMA inner product: FP32 accumulation per K_sub (16 or 32)
//   - Sub-block scale (and Q4_K/Q5_K min * exact FP32 sum(X)): FP32 post-multiply!
// Used for offline Gate 4 parity/KL verification without requiring GPU access.
float vec_dot_bf16tc_sim_f32(GGMLType type, const void* row_src, const float* x, int64_t k);

void matmul_bf16tc_sim_f32(GGMLType w_type, const void* W, const float* X, float* Y,
                           int64_t K, int64_t N, int64_t M, int n_threads = 1);

// Exact CPU software simulator of sm_89 SPLIT_BF16 (2-term activation X_hi + X_lo, 1-term 0-ULP weight B):
//   x_hi = bf16_rn(x), x_lo = bf16_rn(x - x_hi) -> 15-16 bit mantissa, rel_l2 < 1e-4, KL < 1e-5!
float vec_dot_sbf16tc_sim_f32(GGMLType type, const void* row_src, const float* x, int64_t k);

void matmul_sbf16tc_sim_f32(GGMLType w_type, const void* W, const float* X, float* Y,
                            int64_t K, int64_t N, int64_t M, int n_threads = 1);

// ============================================================================
// Runtime Ping-Pong PCIe + CPU Co-Compute MoE Executor
// ============================================================================

struct PrefillMoELayerInputs {
    // Quantized weight types (may differ across RCO layers, e.g. IQ1_M / IQ2_* / IQ3_* / Q4_K)
    GGMLType gate_type = GGMLType::IQ3_S;
    GGMLType up_type   = GGMLType::IQ3_S;
    GGMLType down_type = GGMLType::IQ3_S;

    // Host pointers to ALL 256 experts (contiguous layout: host_base + e * expert_*_bytes).
    const uint8_t* h_gate_exps = nullptr;
    const uint8_t* h_up_exps   = nullptr;
    const uint8_t* h_down_exps = nullptr;
    // Optional zero-duplication per-expert cold host pointer tables [n_expert] (nullptr for
    // VRAM-hot experts; when non-null, overrides contiguous h_*_exps + eid * stride!).
    const uint8_t* const* h_cold_gate_ptrs = nullptr;
    const uint8_t* const* h_cold_up_ptrs   = nullptr;
    const uint8_t* const* h_cold_down_ptrs = nullptr;
    uint64_t       gate_expert_bytes = 0;
    uint64_t       up_expert_bytes   = 0;
    uint64_t       down_expert_bytes = 0;

    // Wave 4 Zero-Duplication NCL-4 Compact cold-expert metadata (all optional / default off):
    // When `cold_ncl4_mask != nullptr`, cold expert `eid` with `cold_ncl4_mask[eid] != 0` resides
    // in host RAM in frozen #101 NCL-4 Compact format (using `ncl4_*_expert_bytes` if non-zero,
    // else auto-derived from `ncl4_compact_matrix_bytes`) and is streamed directly to GPU FmtNCL4
    // kernels OR run in-place on WP-C NCL-4 CPU kernels with ZERO RAM duplication!
    const uint8_t* cold_ncl4_mask         = nullptr; // [n_expert] nullable
    uint64_t       ncl4_gate_expert_bytes = 0;
    uint64_t       ncl4_up_expert_bytes   = 0;
    uint64_t       ncl4_down_expert_bytes = 0;
    bool           enable_cpu_i16_madd    = false; // Forwarded to WP-C CpuKernelOptions (DEFAULT OFF!)

    // Per-expert VRAM hot pointers (0 if cold in RAM), length == n_expert (256)
    const CUdeviceptr_t* hot_exp_gate = nullptr;
    const CUdeviceptr_t* hot_exp_up   = nullptr;
    const CUdeviceptr_t* hot_exp_down = nullptr;

    // Optional already-computed shared expert outputs on GPU/host
    CUdeviceptr_t d_shared_out  = 0;       // [B, n_embd] FP32 (nullable)
    CUdeviceptr_t d_shared_gate = 0;       // [B] FP32 (nullable)
    const float*  h_shared_out  = nullptr; // host fallback when CPU-only
    const float*  h_shared_gate = nullptr;

    // Routing outputs for chunk [B, k_used]
    const int32_t* top_ids     = nullptr; // [B * k_used]
    const float*   top_weights = nullptr; // [B * k_used]
    uint32_t       batch_tokens = 0;
    uint32_t       n_embd       = 2048;
    uint32_t       n_ff_exp     = 512;
    uint32_t       n_expert     = 256;
    uint32_t       k_used       = 8;

    // Chunk activations [B, n_embd] (GPU resident if d_x != 0, plus host pointer for CPU co-compute)
    CUdeviceptr_t d_x = 0;
    CUdeviceptr_t d_y = 0;
    const float*  h_x = nullptr;
    float*        h_y = nullptr;
};

// Packs a PCIe Ping-Pong slab's cold expert weights into `dst_pinned_slab` using a dedicated
// 2-thread non-temporal AVX2 streaming copier (_mm256_stream_si256 + _mm_sfence on x86_64)
// completely independent of PersistentThreadPool (zero collision with concurrent run_cpu_experts!).
bool pack_pcie_slab_host(
    const PingPongSlabPlan& sp,
    const PrefillMoELayerInputs& in,
    void* dst_pinned_slab,
    uint64_t dst_capacity_bytes,
    std::string& err);

struct PrefillMoEExecStats {
    PrefillRouteMode route_mode         = PrefillRouteMode::CPU_ONLY_14T;
    uint32_t         slabs_transferred  = 0;
    uint64_t         pcie_bytes_copied  = 0;
    uint32_t         hot_pairs          = 0;
    uint32_t         gpu_slab_pairs     = 0;
    uint32_t         cpu_pairs          = 0;
    double           gpu_ms             = 0.0;
    double           cpu_ms             = 0.0;
    double           total_ms           = 0.0;
};

class PrefillPingPongExecutor {
public:
    PrefillPingPongExecutor() = default;
    ~PrefillPingPongExecutor();

    PrefillPingPongExecutor(const PrefillPingPongExecutor&) = delete;
    PrefillPingPongExecutor& operator=(const PrefillPingPongExecutor&) = delete;

    // Initializes executor against an already-initialized CudaRuntime (which has loaded
    // qwen4_sm89_bf16tc.ptx via cuda.load_ptx_module).
    //
    // CRITICAL RED-TEAM BUG-P2-7 / GATE 5 INTEGRATION CONTRACT:
    //   1. In server / GPU-prefill mode, callers MUST pass `preallocate_pingpong = true`
    //      during model load BEFORE `/health` returns, so the 2 x 41.25 MiB (82.50 MiB)
    //      pinned H2D slabs are included in post-init baseline (otherwise lazy post-/health
    //      allocation exceeds Gate 5 `wddm_shared_peak - wddm_shared_post_init <= 64.0 MiB`).
    //   2. All pinned slabs are allocated through `cuda_->alloc_pinned()` and ALREADY tracked
    //      in `CudaRuntime::pinned_peak_bytes()`. `/metrics qwen4_pinned_host_bytes` MUST read
    //      `cuda.pinned_peak_bytes()` ONLY — NEVER add `pinned_host_bytes()` on top (zero double-counting!).
    bool init(CudaRuntime* cuda,
              const Qwen4Config& cfg,
              PrefillTcMode tc_mode,
              bool is_soa,
              uint64_t vram_scratch_limit_bytes,
              bool preallocate_pingpong,
              std::string& err,
              const PrefillHardwareProfile& hw = PrefillHardwareProfile{});

    void shutdown();

    // Releases the 2 x 41.25 MiB pinned H2D staging slabs after long prefill completes
    // (peak bytes remain preserved in CudaRuntime::pinned_peak_bytes() for Gate 5 audit!).
    void release_pingpong_pinned();

    bool          is_initialized() const noexcept { return initialized_; }
    PrefillTcMode tc_mode() const noexcept { return tc_mode_; }
    void          set_tc_mode(PrefillTcMode m) noexcept { tc_mode_ = m; }
    bool          is_soa() const noexcept { return is_soa_; }
    void          set_is_soa(bool s) noexcept { is_soa_ = s; }
    // Optional pinned WP-C HetThreadPool (~67 GB/s NCL-4 DDR5); falls back to PersistentThreadPool when null.
    void          set_het_pool(het::HetThreadPool* pool) noexcept { het_pool_ = pool; }
    het::HetThreadPool* het_pool() const noexcept { return het_pool_; }
    // Optional Gate-4 ablation toggle: run SENSITIVE_HC under 1-term BF16_TC instead of SPLIT_BF16
    // when tc_mode == SELECTIVE_BF16 (DEFAULT FALSE -> SPLIT_BF16 until Gate 4 certifies!).
    void          set_hc_use_bf16tc(bool enable) noexcept { hc_use_bf16tc_ = enable; }
    bool          hc_use_bf16tc() const noexcept { return hc_use_bf16tc_; }

    uint64_t vram_scratch_bytes() const noexcept { return vram_scratch_bytes_; }
    // Subsystem-local live pinned slab bytes (diagnostic slice ALREADY counted inside
    // CudaRuntime::pinned_peak_bytes(); NEVER add to /metrics qwen4_pinned_host_bytes!).
    uint64_t pinned_host_bytes() const noexcept { return pinned_host_bytes_; }
    uint64_t slab_budget_bytes() const noexcept { return slab_budget_bytes_; }
    uint32_t max_slab_pairs() const noexcept { return max_slab_pairs_; }

    // Dispatches dense prefill GEMM Y[M, N] = X[M, K] * W[N, K]^T via effective TC mode
    // (under SELECTIVE_BF16, `proj` selects 1-term BF16_TC vs SPLIT_BF16 vs FP32; automatically
    // uses BM=32, BN=32 skinny Q8_0 kernel when ceil(N/64)*ceil(M/64) < 72 for 3x-4x occupancy!).
    bool launch_dense_gemm(GGMLType w_type,
                           CUdeviceptr_t d_W,
                           CUdeviceptr_t d_X,
                           CUdeviceptr_t d_Y,
                           int32_t K, int32_t N, int32_t M,
                           CUstream_t stream,
                           std::string& err,
                           PrefillProjKind proj = PrefillProjKind::HEAVY_ATTN_QKV_OUT);

    // Wave 5 fused HC prefill w_up + hc_pre_gated_mean (Q8_0 SoA):
    //   Out[M, n_embd] = (1/hc) * sum_c Xn[M, c*n_embd+d] * sigmoid((X_lo @ W_up[c]^T)[M, d])
    // Eliminates 20.48 GB/chunk intermediate d_pf_qkvz_ DRAM traffic & 640 kernel launches!
    // Returns false with `err` only on real launch error; caller may fallback if w_type != Q8_0 or !is_soa.
    bool launch_hc_up_gated_mean(GGMLType w_type,
                                 CUdeviceptr_t d_W_up,
                                 CUdeviceptr_t d_X_lo,
                                 CUdeviceptr_t d_Xn,
                                 CUdeviceptr_t d_mixed_out,
                                 int32_t K_lo, int32_t n_embd, int32_t hc, int32_t M,
                                 CUstream_t stream,
                                 std::string& err);

    // Executes one chunked MoE layer using adaptive routing:
    //   - B <= 40: in-place CPU 14T (HetThreadPool) + VRAM hot experts (0 PCIe cold transfer)
    //   - 40 < B < 512: time-balanced single-slab PCIe (M_e >= 4) + concurrent CPU HetThreadPool
    //   - B >= 512..4096: 2 x 41.25 MiB true 3-stage pinned Ping-Pong + concurrent CPU HetThreadPool!
    bool execute_moe_chunk(const PrefillMoELayerInputs& in,
                           PrefillMoEExecStats* stats_out,
                           std::string& err);

private:
    bool ensure_gpu_scratch_and_pingpong(int n_pcie_slabs_needed, std::string& err);
    bool stage_and_upload_slab_meta(const PingPongSlabPlan& slab,
                                    int meta_slot,
                                    CUstream_t upload_stream,
                                    std::string& err);
    bool run_slab_on_gpu(const PrefillMoELayerInputs& in,
                         const PingPongSlabPlan& slab,
                         CUdeviceptr_t d_slab_weights,
                         int meta_slot,
                         bool meta_preloaded,
                         std::string& err);
    void run_cpu_experts(const PrefillMoELayerInputs& in,
                         const MoEGroupPlan& plan,
                         std::vector<float>& cpu_y_out) const;

    CudaRuntime*           cuda_          = nullptr;
    het::HetThreadPool*    het_pool_      = nullptr;
    Qwen4Config            cfg_{};
    PrefillHardwareProfile hw_{};
    PrefillTcMode          tc_mode_       = PrefillTcMode::FP32;
    bool                   is_soa_        = true;
    bool                   hc_use_bf16tc_ = false;
    bool                   initialized_   = false;

    uint64_t vram_scratch_limit_bytes_ = 256ULL * 1024ULL * 1024ULL;
    uint64_t slab_budget_bytes_        = 42240ULL * 1024ULL; // <= 41.25 MiB
    uint32_t max_slab_pairs_           = 2560;
    uint32_t max_chunk_tokens_         = 2048;

    // 2 x <=41.25 MiB Ping-Pong VRAM & Pinned Host slabs
    CUdeviceptr_t d_slab_[2]        = {0, 0};
    void*         h_slab_pinned_[2] = {nullptr, nullptr};
    size_t        h_slab_bytes_[2]  = {0, 0};
    CUevent_t     ev_h2d_done_[2]   = {nullptr, nullptr};
    CUevent_t     ev_comp_done_[2]  = {nullptr, nullptr};

    // Wave 5 zero-stall pinned metadata staging (slots 0..1 = Ping-Pong slabs, slot 2 = VRAM-hot!)
    // Eliminates >64 KiB pageable cuMemcpyHtoDAsync implicit stream sync across all 220 slabs!
    void*     h_meta_pinned_[3]     = {nullptr, nullptr, nullptr};
    size_t    h_meta_slot_bytes_    = 0;
    size_t    meta_off_r2p_         = 0;
    size_t    meta_off_dg_          = 0;
    size_t    meta_off_du_          = 0;
    size_t    meta_off_dd_          = 0;
    void*     h_top_weights_pinned_ = nullptr;
    size_t    h_top_weights_bytes_  = 0;
    CUevent_t ev_hot_meta_done_     = nullptr;

    // Bounded per-slab GPU MoE activation & metadata scratch (slots 0..1 Ping-Pong, slot 2 VRAM-hot)
    CUdeviceptr_t d_x_slab_           = 0; // [max_slab_pairs, n_embd] FP32
    CUdeviceptr_t d_gate_slab_        = 0; // [max_slab_pairs, n_ff_exp] FP32
    CUdeviceptr_t d_up_slab_          = 0; // [max_slab_pairs, n_ff_exp] FP32
    CUdeviceptr_t d_y_slab_           = 0; // [max_slab_pairs, n_embd] FP32
    CUdeviceptr_t d_y_accum_f64_      = 0; // [max_chunk_tokens, n_embd] FP64 (order-invariant reduction!)
    CUdeviceptr_t d_descs_gate_[3]    = {0, 0, 0};
    CUdeviceptr_t d_descs_up_[3]      = {0, 0, 0};
    CUdeviceptr_t d_descs_down_[3]    = {0, 0, 0};
    CUdeviceptr_t d_pair_to_tok_[3]   = {0, 0, 0}; // [max_slab_pairs] int32
    CUdeviceptr_t d_rank_to_pair_[3]  = {0, 0, 0}; // [max_chunk_tokens * 8] int32
    CUdeviceptr_t d_top_weights_      = 0;         // [max_chunk_tokens * 8] float

    size_t d_x_slab_bytes_      = 0;
    size_t d_gate_slab_bytes_   = 0;
    size_t d_up_slab_bytes_     = 0;
    size_t d_y_slab_bytes_      = 0;
    size_t d_y_accum_f64_bytes_ = 0;
    size_t d_descs_bytes_       = 0;
    size_t d_pair_to_tok_bytes_ = 0;
    size_t d_rank_to_pair_bytes_ = 0;
    size_t d_top_weights_bytes_ = 0;

    uint64_t vram_scratch_bytes_ = 0;
    uint64_t pinned_host_bytes_  = 0;
};

} // namespace qwen4
