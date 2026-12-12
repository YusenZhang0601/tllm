#pragma once
// Zero-dependency dynamic CUDA Driver API wrapper (loads nvcuda.dll / libcuda.so.1 at runtime).
// ZERO cudart, ZERO cublas, ZERO external CUDA DLLs required!
// Supports:
//  - Multi-module standalone sm_89 PTX/CUBIN loading (baseline + WP-B SoA/fused + WP-E BF16-TC)
//  - Dual non-blocking streams (compute + copy) & CUDA Events for PCIe/compute overlap
//  - Pinned + device-mapped host memory (CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE) with live & peak
//    byte telemetry wired directly to /metrics qwen4_pinned_host_bytes (Red-Team Guardrail #3)
//  - Native CUDA Graph capture / instantiate / param update / launch via nvcuda.dll
//  - Hard VRAM budget enforcement preventing WDDM Shared GPU Memory spillover on RTX 4060 8 GiB.

#include "types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

using CUdeviceptr_t = uint64_t;
using CUstream_t    = void*;
using CUevent_t     = void*;
using CUmodule_t    = void*;
using CUfunction_t  = void*;
using CUgraph_t     = void*;
using CUgraphExec_t = void*;
using CUgraphNode_t = void*;

// Exact binary ABI match to CUDA Driver API CUDA_KERNEL_NODE_PARAMS (CUDA 10.0 - 12.x)
struct CudaKernelNodeParams {
    CUfunction_t func           = nullptr;
    unsigned int gridDimX       = 1;
    unsigned int gridDimY       = 1;
    unsigned int gridDimZ       = 1;
    unsigned int blockDimX      = 1;
    unsigned int blockDimY      = 1;
    unsigned int blockDimZ      = 1;
    unsigned int sharedMemBytes = 0;
    void**       kernelParams   = nullptr;
    void**       extra          = nullptr;
};

struct CudaDeviceInfo {
    std::string name;
    int         cc_major     = 0;
    int         cc_minor     = 0;
    uint64_t    total_bytes  = 0;
    uint64_t    free_bytes   = 0;
};

class CudaRuntime {
public:
    static constexpr uint32_t PINNED_PORTABLE      = 0x01u;
    static constexpr uint32_t PINNED_DEVICEMAP     = 0x02u;
    static constexpr uint32_t PINNED_WRITECOMBINED = 0x04u;

    static constexpr uint32_t STREAM_CAPTURE_GLOBAL       = 0u;
    static constexpr uint32_t STREAM_CAPTURE_THREAD_LOCAL = 1u;
    static constexpr uint32_t STREAM_CAPTURE_RELAXED      = 2u;

    CudaRuntime() = default;
    ~CudaRuntime();

    CudaRuntime(const CudaRuntime&) = delete;
    CudaRuntime& operator=(const CudaRuntime&) = delete;

    // Dynamically load nvcuda.dll, retain primary context on device 0, load primary sm_89 PTX/CUBIN.
    // Enforces safe VRAM cap: never allocates beyond min(budget_mib, free_vram - 1024 MiB).
    bool init(uint32_t budget_mib, const std::string& ptx_or_cubin_path,
              const char* embedded_ptx, std::string& err);
    void shutdown();

    bool is_ready() const noexcept { return ready_; }
    bool ensure_context_current() const;
    const CudaDeviceInfo& device_info() const noexcept { return dev_info_; }

    uint64_t vram_budget_bytes() const noexcept { return vram_budget_bytes_; }
    uint64_t vram_allocated_bytes() const noexcept { return vram_allocated_bytes_; }
    uint64_t vram_remaining_budget() const noexcept {
        return vram_allocated_bytes_ < vram_budget_bytes_
                   ? (vram_budget_bytes_ - vram_allocated_bytes_) : 0;
    }

    // Live + high-water pinned host bytes (reported to /metrics qwen4_pinned_host_bytes)
    uint64_t pinned_allocated_bytes() const noexcept {
        return pinned_allocated_bytes_.load(std::memory_order_relaxed);
    }
    uint64_t pinned_peak_bytes() const noexcept {
        return pinned_peak_bytes_.load(std::memory_order_relaxed);
    }
    // Allow subsystems (e.g. WP-C/D/E) that track pinned rings to add/remove bytes atomically
    void add_external_pinned_bytes(int64_t delta) noexcept;

    bool query_vram(uint64_t& free_b, uint64_t& total_b) const;

    // Streams & Events (compute stream = primary execution; copy stream = async PCIe H2D/D2H)
    CUstream_t compute_stream() const noexcept { return cu_stream_; }
    CUstream_t copy_stream() const noexcept { return cu_stream_copy_; }
    bool       sync();
    bool       sync_copy();
    bool       sync_stream(CUstream_t stream);

    CUevent_t  create_event(bool disable_timing = true);
    void       destroy_event(CUevent_t ev);
    bool       record_event(CUevent_t ev, CUstream_t stream = nullptr);
    bool       wait_event(CUevent_t ev, CUstream_t stream = nullptr);
    bool       sync_event(CUevent_t ev);

    // Budget-guarded VRAM allocation (returns 0 if exceeding safe budget -> prevents WDDM cliff!)
    CUdeviceptr_t alloc_vram(size_t nbytes);
    void          free_vram(CUdeviceptr_t ptr, size_t nbytes);

    // Pinned & mapped host memory (for 2.2 us doorbell, KV DMA ring, C=2048 ping-pong staging)
    void* alloc_pinned(size_t nbytes, uint32_t flags = PINNED_DEVICEMAP | PINNED_PORTABLE);
    void  free_pinned(void* ptr, size_t nbytes = 0);
    bool  get_host_device_pointer(void* host_ptr, CUdeviceptr_t& dev_ptr_out) const;

    // Memory transfers & memset (stream == nullptr defaults to compute_stream())
    bool h2d(CUdeviceptr_t dst, const void* src, size_t nbytes);
    bool d2h(void* dst, CUdeviceptr_t src, size_t nbytes);
    bool h2d_async(CUdeviceptr_t dst, const void* src, size_t nbytes, CUstream_t stream = nullptr);
    bool d2h_async(void* dst, CUdeviceptr_t src, size_t nbytes, CUstream_t stream = nullptr);
    bool d2d_async(CUdeviceptr_t dst, CUdeviceptr_t src, size_t nbytes, CUstream_t stream = nullptr);
    bool memset_zero(CUdeviceptr_t dst, size_t nbytes);
    bool memset_zero_async(CUdeviceptr_t dst, size_t nbytes, CUstream_t stream = nullptr);
    bool memset_u32_async(CUdeviceptr_t dst, uint32_t value, size_t count, CUstream_t stream = nullptr);

    // Multi-module PTX/CUBIN loading & generic kernel lookup/launch (used by WP-B / WP-E)
    bool         load_ptx_module(const std::string& mod_tag, const void* ptx_or_cubin, std::string& err);
    bool         load_ptx_module_file(const std::string& mod_tag, const std::string& path, std::string& err);
    CUfunction_t get_kernel(const char* name);
    bool         launch_kernel(CUfunction_t fn,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               uint32_t smem_bytes, void** params,
                               CUstream_t stream = nullptr);
    bool         launch_kernel_by_name(const char* name,
                                       uint32_t gx, uint32_t gy, uint32_t gz,
                                       uint32_t bx, uint32_t by, uint32_t bz,
                                       uint32_t smem_bytes, void** params,
                                       CUstream_t stream = nullptr);

    // Native CUDA Graph Driver API (used by WP-B cuda_graph.{h,cpp})
    bool graph_available() const noexcept;
    bool stream_begin_capture(CUstream_t stream = nullptr, uint32_t mode = STREAM_CAPTURE_THREAD_LOCAL);
    bool stream_end_capture(CUgraph_t& graph_out, CUstream_t stream = nullptr);
    bool graph_instantiate(CUgraphExec_t& exec_out, CUgraph_t graph, uint64_t flags = 0);
    bool graph_launch(CUgraphExec_t exec, CUstream_t stream = nullptr);
    bool graph_get_nodes(CUgraph_t graph, std::vector<CUgraphNode_t>& nodes_out) const;
    bool graph_kernel_node_get_params(CUgraphNode_t node, CudaKernelNodeParams& params_out) const;
    bool graph_exec_kernel_node_set_params(CUgraphExec_t exec, CUgraphNode_t node,
                                           const CudaKernelNodeParams& params);
    void graph_exec_destroy(CUgraphExec_t exec);
    void graph_destroy(CUgraph_t graph);

    // Baseline Phase 1 & Wave 0 kernel launch primitives (exact FP32-accumulated sm_89 kernels)
    bool launch_matmul(GGMLType w_type, CUdeviceptr_t d_W, CUdeviceptr_t d_X, CUdeviceptr_t d_Y,
                       int32_t K, int32_t N, int32_t M, CUstream_t stream = nullptr);
    bool launch_grouped_rms_norm(CUdeviceptr_t d_x, CUdeviceptr_t d_w, CUdeviceptr_t d_y,
                                 int32_t n_embd, int32_t n_groups, int32_t w_groups, float eps,
                                 CUstream_t stream = nullptr);
    bool launch_hc_down_scale_silu(CUdeviceptr_t d_lo_inj, CUdeviceptr_t d_lo_out,
                                   CUdeviceptr_t d_inject_out, int32_t n_lo, int32_t hc,
                                   int32_t has_inject, CUstream_t stream = nullptr);
    bool launch_hc_pre_gated_mean(CUdeviceptr_t d_xn, CUdeviceptr_t d_gate, CUdeviceptr_t d_out,
                                  int32_t n_embd, int32_t hc, int32_t n_tokens,
                                  CUstream_t stream = nullptr);
    bool launch_hc_post_combine(CUdeviceptr_t d_res, CUdeviceptr_t d_block_out, CUdeviceptr_t d_inject,
                                int32_t n_embd, int32_t hc, int32_t n_tokens,
                                CUstream_t stream = nullptr);
    bool launch_broadcast_hc(CUdeviceptr_t d_emb_2048, CUdeviceptr_t d_res_8192,
                             int32_t n_embd, int32_t hc, CUstream_t stream = nullptr);
    bool launch_broadcast_hc_batch(CUdeviceptr_t d_emb, CUdeviceptr_t d_res,
                                   int32_t n_embd, int32_t hc, int32_t B, CUstream_t stream = nullptr);
    bool launch_shared_gate_batch(CUdeviceptr_t d_x, CUdeviceptr_t d_w_shexp, CUdeviceptr_t d_out,
                                  int32_t n_embd, int32_t B, CUstream_t stream = nullptr);
    bool launch_mtp_eh_pack_batch(CUdeviceptr_t d_emb, CUdeviceptr_t d_h_prev,
                                  CUdeviceptr_t d_w_enorm, CUdeviceptr_t d_w_hnorm,
                                  CUdeviceptr_t d_eh_out, int32_t n_embd, int32_t hc, int32_t B,
                                  float eps, CUstream_t stream = nullptr);
    bool launch_gdn_conv_silu_l2(CUdeviceptr_t d_qkv_8192, CUdeviceptr_t d_w_conv_4x8192,
                                 CUdeviceptr_t d_conv_hist_3x8192,
                                 CUdeviceptr_t d_q_2048, CUdeviceptr_t d_k_2048, CUdeviceptr_t d_v_4096,
                                 float eps, CUstream_t stream = nullptr);
    bool launch_gdn_recurrence(CUdeviceptr_t d_q_2048, CUdeviceptr_t d_k_2048, CUdeviceptr_t d_v_4096,
                               CUdeviceptr_t d_z_4096, CUdeviceptr_t d_ba_64,
                               CUdeviceptr_t d_dt_bias_32, CUdeviceptr_t d_ssm_a_32,
                               CUdeviceptr_t d_ssm_norm_128, CUdeviceptr_t d_S_32x128x128,
                               CUdeviceptr_t d_out_4096, float eps, CUstream_t stream = nullptr);
    bool launch_silu_mul(CUdeviceptr_t d_gate, CUdeviceptr_t d_up, CUdeviceptr_t d_out, int32_t n,
                         CUstream_t stream = nullptr);
    bool launch_silu_inplace(CUdeviceptr_t d_x, int32_t n, CUstream_t stream = nullptr);
    bool launch_qsa_indexer_score(CUdeviceptr_t d_q, CUdeviceptr_t d_k_pool_f16, CUdeviceptr_t d_scores,
                                  int32_t n_pools, int32_t n_heads, int32_t head_dim,
                                  CUstream_t stream = nullptr);

    // Phase 2 WP-B .q4pack v2 SoA GEMM, Static-Graph Indirect Hot-MoE, Sliced Q6_K LM Head,
    // and Fused HC / GDN / QSA / MoE-Doorbell / IMRoPE / PLE launch primitives
    bool has_soa_kernels() const noexcept;
    bool has_fused_kernels() const noexcept;

    bool launch_soa_gemm(GGMLType w_type, CUdeviceptr_t d_W_soa, CUdeviceptr_t d_X, CUdeviceptr_t d_Y,
                         int32_t K, int32_t N, int32_t M, CUstream_t stream = nullptr);
    bool supports_soa_splitk(GGMLType w_type) const noexcept;
    bool launch_soa_gemm_splitk(GGMLType w_type, CUdeviceptr_t d_W_soa, CUdeviceptr_t d_X, CUdeviceptr_t d_Y_partial,
                                int32_t K, int32_t N, int32_t M, int32_t split_k, uint32_t warps_per_blk = 1u,
                                CUstream_t stream = nullptr);
    bool launch_soa_fused_gate_up_splitk(GGMLType w_type, CUdeviceptr_t d_Wg_soa, CUdeviceptr_t d_Wu_soa,
                                         CUdeviceptr_t d_X, CUdeviceptr_t d_Yg_partial, CUdeviceptr_t d_Yu_partial,
                                         int32_t K, int32_t N, int32_t M, int32_t split_k,
                                         uint32_t warps_per_blk = 1u, CUstream_t stream = nullptr);
    bool launch_soa_moe_hot(GGMLType w_type,
                            CUdeviceptr_t d_hot_w_ptrs, CUdeviceptr_t d_hot_in_idx,
                            CUdeviceptr_t d_hot_out_idx, CUdeviceptr_t d_n_hot,
                            CUdeviceptr_t d_X, CUdeviceptr_t d_Y,
                            int32_t K, int32_t N, int32_t max_slots,
                            CUstream_t stream = nullptr);
    bool launch_soa_moe_hot_gate_up_swiglu(GGMLType w_type,
                                           CUdeviceptr_t d_hot_gate_ptrs, CUdeviceptr_t d_hot_up_ptrs,
                                           CUdeviceptr_t d_hot_in_idx, CUdeviceptr_t d_hot_out_idx,
                                           CUdeviceptr_t d_n_hot, CUdeviceptr_t d_X, CUdeviceptr_t d_Y_hidden,
                                           int32_t K, int32_t N, int32_t max_slots,
                                           CUstream_t stream = nullptr);
    bool launch_splitk_reduce(CUdeviceptr_t d_Y_partial, CUdeviceptr_t d_Y_out,
                              int32_t N, int32_t split_k, int32_t M, CUstream_t stream = nullptr);
    bool launch_splitk_swiglu_reduce(CUdeviceptr_t d_Yg_partial, CUdeviceptr_t d_Yu_partial, CUdeviceptr_t d_Y_out,
                                     int32_t N, int32_t split_k, int32_t M, CUstream_t stream = nullptr);
    bool launch_output_sliced_q6k(CUdeviceptr_t d_W_soa, CUdeviceptr_t d_X, CUdeviceptr_t d_Y_logits,
                                  int32_t K, int32_t N_total, int32_t strip_start, int32_t strip_count,
                                  CUdeviceptr_t d_perm, CUdeviceptr_t d_blk_val, CUdeviceptr_t d_blk_id,
                                  int32_t block_max_stride, int32_t slice_block_offset,
                                  int32_t M, uint32_t* out_grid_x = nullptr,
                                  CUstream_t stream = nullptr);
    bool launch_output_argmax_finalize(CUdeviceptr_t d_blk_val, CUdeviceptr_t d_blk_id,
                                       int32_t n_blocks, int32_t M,
                                       CUdeviceptr_t d_out_toks, CUdeviceptr_t d_out_vals,
                                       CUstream_t stream = nullptr);

    bool launch_hc_grouped_rmsnorm(CUdeviceptr_t d_res_hc, CUdeviceptr_t d_w_norm, CUdeviceptr_t d_xn,
                                   int32_t n_embd, int32_t hc, int32_t M, float eps,
                                   CUstream_t stream = nullptr);
    bool launch_hc_scale_silu_split(CUdeviceptr_t d_lo_inj, CUdeviceptr_t d_lo_out,
                                    CUdeviceptr_t d_inject_out, int32_t n_lo, int32_t hc,
                                    int32_t n_down_out, int32_t M, CUstream_t stream = nullptr);
    bool launch_hc_splitk_scale_silu_split(CUdeviceptr_t d_y_partial, CUdeviceptr_t d_lo_out,
                                           CUdeviceptr_t d_inject_out, int32_t n_lo, int32_t hc,
                                           int32_t n_down_out, int32_t split_k, int32_t M,
                                           CUstream_t stream = nullptr);
    bool launch_hc_mix_fused_up(GGMLType w_up_type, CUdeviceptr_t d_w_up_soa, CUdeviceptr_t d_lo,
                                CUdeviceptr_t d_xn, CUdeviceptr_t d_mixed_out,
                                int32_t n_lo, int32_t n_embd, int32_t hc, int32_t M,
                                CUstream_t stream = nullptr);
    bool launch_hc_post_add_rmsnorm(CUdeviceptr_t d_res_hc, CUdeviceptr_t d_block_out,
                                    CUdeviceptr_t d_inject, CUdeviceptr_t d_next_w_norm,
                                    CUdeviceptr_t d_next_xn, int32_t n_embd, int32_t hc,
                                    int32_t M, float eps, CUstream_t stream = nullptr);

    bool launch_gdn_step_fused(CUdeviceptr_t d_qkvz, CUdeviceptr_t d_ba,
                               CUdeviceptr_t d_ssm_conv1d, CUdeviceptr_t d_ssm_dt_bias,
                               CUdeviceptr_t d_ssm_a, CUdeviceptr_t d_ssm_norm,
                               CUdeviceptr_t d_S, CUdeviceptr_t d_conv_hist, CUdeviceptr_t d_out,
                               CUdeviceptr_t d_pend_k, CUdeviceptr_t d_pend_v,
                               CUdeviceptr_t d_pend_g, CUdeviceptr_t d_pend_beta,
                               CUdeviceptr_t d_pend_conv_in,
                               int32_t B, int32_t qkvz_stride, CUdeviceptr_t d_z_sep,
                               int32_t write_state, float eps, CUstream_t stream = nullptr);

    bool launch_gdn_commit_replay(CUdeviceptr_t d_S_all, CUdeviceptr_t d_conv_hist_all,
                                  CUdeviceptr_t d_pend_k_all, CUdeviceptr_t d_pend_v_all,
                                  CUdeviceptr_t d_pend_g_all, CUdeviceptr_t d_pend_beta_all,
                                  CUdeviceptr_t d_pend_conv_all,
                                  int32_t n_gdn_layers, int32_t max_B,
                                  int32_t n_accepted_scalar, CUdeviceptr_t d_n_accepted,
                                  CUstream_t stream = nullptr);

    // High-throughput Wave 2A Chunked Prefill GDN (3-stage register-resident) & 4-Query QSA kernels
    bool launch_gdn_prefill_prep(CUdeviceptr_t d_qkvz, CUdeviceptr_t d_ba,
                                 CUdeviceptr_t d_ssm_conv1d, CUdeviceptr_t d_ssm_dt_bias,
                                 CUdeviceptr_t d_ssm_a, CUdeviceptr_t d_conv_hist,
                                 CUdeviceptr_t d_q_out, CUdeviceptr_t d_k_out,
                                 CUdeviceptr_t d_v_out, CUdeviceptr_t d_z_out,
                                 CUdeviceptr_t d_g_exp_out, CUdeviceptr_t d_beta_out,
                                 int32_t B, int32_t qkvz_stride, CUdeviceptr_t d_z_sep,
                                 int32_t write_state, float eps, CUstream_t stream = nullptr);
    bool launch_gdn_prefill_col(CUdeviceptr_t d_q_in, CUdeviceptr_t d_k_in,
                                CUdeviceptr_t d_v_in, CUdeviceptr_t d_g_exp_in,
                                CUdeviceptr_t d_beta_in, CUdeviceptr_t d_S,
                                CUdeviceptr_t d_raw_o_out, int32_t B,
                                int32_t write_state, CUstream_t stream = nullptr);
    bool launch_gdn_prefill_chunkwy(CUdeviceptr_t d_q_in, CUdeviceptr_t d_k_in,
                                    CUdeviceptr_t d_v_in, CUdeviceptr_t d_g_exp_in,
                                    CUdeviceptr_t d_beta_in, CUdeviceptr_t d_S,
                                    CUdeviceptr_t d_raw_o_out, int32_t B,
                                    int32_t write_state, CUstream_t stream = nullptr);
    bool launch_gdn_prefill_norm_gate(CUdeviceptr_t d_raw_o, CUdeviceptr_t d_z_buf,
                                      CUdeviceptr_t d_ssm_norm, CUdeviceptr_t d_out,
                                      int32_t B, int32_t z_stride, int32_t z_offset,
                                      float eps, CUstream_t stream = nullptr);
    bool launch_qsa_sparse_gqa_prefill_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                           CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                           CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                           CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                           int32_t tail_t1_slot_next,
                                           int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                           int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                           CUdeviceptr_t d_split_scratch, int32_t M_total,
                                           CUstream_t stream = nullptr);
    bool launch_qsa_sparse_gqa_prefill_tc_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                              CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                              CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                              CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                              int32_t tail_t1_slot_next,
                                              int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                              int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                              CUdeviceptr_t d_split_scratch, int32_t M_total,
                                              CUstream_t stream = nullptr);
    bool launch_qsa_sparse_gqa_prefill_tc2q_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                                CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                                CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                                CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                                int32_t tail_t1_slot_next,
                                                int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                                int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                                CUdeviceptr_t d_split_scratch, int32_t M_total,
                                                CUstream_t stream = nullptr);
    bool launch_argmax_f32(CUdeviceptr_t d_x, int32_t n, CUdeviceptr_t d_out_id,
                           CUdeviceptr_t d_out_val, CUstream_t stream = nullptr);
    bool launch_output_topk_logsumexp_f32(CUdeviceptr_t d_logits, int32_t n_vocab, int32_t k_top, int32_t M,
                                          CUdeviceptr_t d_out_top_ids, CUdeviceptr_t d_out_top_logits,
                                          CUdeviceptr_t d_out_log_z, CUstream_t stream = nullptr);

    bool launch_ple_inject_fused(CUdeviceptr_t d_hidden, CUdeviceptr_t d_key_8192, CUdeviceptr_t d_val_2048,
                                 CUdeviceptr_t d_norm_key, CUdeviceptr_t d_norm_query,
                                 CUdeviceptr_t d_norm_conv, CUdeviceptr_t d_conv_w,
                                 CUdeviceptr_t d_ple_hist, CUdeviceptr_t d_pend_norm_g,
                                 CUdeviceptr_t d_conv_probe, int32_t B, int32_t write_state,
                                 float eps, CUstream_t stream = nullptr);
    bool launch_ple_commit_replay(CUdeviceptr_t d_ple_hist, CUdeviceptr_t d_pend_norm_g,
                                  int32_t n_accepted_scalar, CUdeviceptr_t d_n_accepted,
                                  CUstream_t stream = nullptr);

    bool launch_indexer_append_k_f16(CUdeviceptr_t d_k_raw, CUdeviceptr_t d_idx_k_norm,
                                     CUdeviceptr_t d_tail_raw_k, CUdeviceptr_t d_recent_raw_k,
                                     CUdeviceptr_t d_pooled_keys_f16,
                                     int32_t base_pos, int32_t B, int32_t n_rot,
                                     float freq_base, float eps, CUstream_t stream = nullptr);
    bool launch_qsa_restore_indexer_tail(CUdeviceptr_t d_recent_raw_k, CUdeviceptr_t d_tail_raw_k,
                                         int32_t new_len, CUstream_t stream = nullptr);
    bool launch_qsa_indexer_score_f16(CUdeviceptr_t d_q_idx, CUdeviceptr_t d_k_pool_f16,
                                      CUdeviceptr_t d_scores, int32_t base_pos, int32_t scores_stride,
                                      int32_t M, CUstream_t stream = nullptr);
    bool launch_qsa_indexer_topk_fused(CUdeviceptr_t d_scores, int32_t base_pos, int32_t scores_stride,
                                       int32_t k_top, int32_t M, CUdeviceptr_t d_out_block_ids,
                                       CUdeviceptr_t d_out_n_selected, CUstream_t stream = nullptr);
    bool launch_imrope_rmsnorm_heads(CUdeviceptr_t d_heads, CUdeviceptr_t d_w_norm,
                                     int32_t n_heads, int32_t head_dim, int32_t base_pos,
                                     int32_t n_rot, float freq_base, float eps, int32_t M,
                                     CUstream_t stream = nullptr);
    bool launch_imrope_qknorm_fused(CUdeviceptr_t d_q_full, CUdeviceptr_t d_k_in, CUdeviceptr_t d_v_in,
                                    CUdeviceptr_t d_w_q_norm, CUdeviceptr_t d_w_k_norm,
                                    CUdeviceptr_t d_q_out, CUdeviceptr_t d_gate_out, CUdeviceptr_t d_k_out,
                                    CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_blk_to_t1,
                                    int32_t kv_layout_mode, int32_t n_head, int32_t n_head_kv,
                                    int32_t head_dim, int32_t base_pos, int32_t n_rot,
                                    float freq_base, float eps, int32_t M,
                                    CUstream_t stream = nullptr);
    bool launch_qsa_sparse_gqa_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                   CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                   CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                   CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                   int32_t tail_t1_slot_next,
                                   int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                   int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                   CUdeviceptr_t d_split_scratch, int32_t M,
                                   CUstream_t stream = nullptr);
    bool launch_qsa_split_kv_merge(CUdeviceptr_t d_split_scratch, CUdeviceptr_t d_q_gate,
                                   CUdeviceptr_t d_out, int32_t n_splits, int32_t M,
                                   CUstream_t stream = nullptr);

    bool launch_moe_router_gemv_topk8_f32(CUdeviceptr_t d_w_router, CUdeviceptr_t d_router_logits,
                                          CUdeviceptr_t d_arrive_counter,
                                          int32_t n_embd, int32_t n_expert, int32_t k_used, int32_t M,
                                          CUdeviceptr_t d_top_ids, CUdeviceptr_t d_top_w,
                                          CUdeviceptr_t d_x_in, CUdeviceptr_t d_w_shexp_gate, CUdeviceptr_t d_shared_gate,
                                          CUdeviceptr_t d_hot_gate_ptrs, CUdeviceptr_t d_hot_up_ptrs, CUdeviceptr_t d_hot_down_ptrs,
                                          CUdeviceptr_t d_hot_gate_list, CUdeviceptr_t d_hot_up_list, CUdeviceptr_t d_hot_down_list,
                                          CUdeviceptr_t d_hot_tok_list, CUdeviceptr_t d_hot_slot_list, CUdeviceptr_t d_hot_out_rank,
                                          CUdeviceptr_t d_n_hot, CUdeviceptr_t d_slot_cold_job,
                                          CUdeviceptr_t d_doorbell_ptr, CUdeviceptr_t d_seq_counter,
                                          CUdeviceptr_t d_expected_done,
                                          uint32_t layer_idx, uint32_t use_soa_flag, uint32_t use_vnni_flag,
                                          CUstream_t stream = nullptr);
    bool launch_moe_router_topk8(CUdeviceptr_t d_router_logits, int32_t n_expert, int32_t k_used, int32_t M,
                                 CUdeviceptr_t d_top_ids, CUdeviceptr_t d_top_w,
                                 CUdeviceptr_t d_x_in, CUdeviceptr_t d_w_shexp_gate, CUdeviceptr_t d_shared_gate,
                                 CUdeviceptr_t d_hot_gate_ptrs, CUdeviceptr_t d_hot_up_ptrs, CUdeviceptr_t d_hot_down_ptrs,
                                 CUdeviceptr_t d_hot_gate_list, CUdeviceptr_t d_hot_up_list, CUdeviceptr_t d_hot_down_list,
                                 CUdeviceptr_t d_hot_tok_list, CUdeviceptr_t d_hot_slot_list, CUdeviceptr_t d_hot_out_rank,
                                 CUdeviceptr_t d_n_hot, CUdeviceptr_t d_slot_cold_job,
                                 CUdeviceptr_t d_doorbell_ptr, CUdeviceptr_t d_seq_counter,
                                 CUdeviceptr_t d_expected_done,
                                 uint32_t layer_idx, uint32_t use_soa_flag, uint32_t use_vnni_flag,
                                 CUstream_t stream = nullptr);
    bool launch_swiglu_indirect(CUdeviceptr_t d_gate, CUdeviceptr_t d_up, CUdeviceptr_t d_out,
                                CUdeviceptr_t d_n_hot, int32_t n_ff, int32_t max_slots,
                                CUstream_t stream = nullptr);
    bool launch_doorbell_wait(CUdeviceptr_t d_doorbell_ptr, CUdeviceptr_t d_expected_done,
                              uint64_t timeout_cycles, CUdeviceptr_t d_timeout_flag,
                              CUstream_t stream = nullptr);
    bool launch_moe_accum_fixed_order(CUdeviceptr_t d_shared_out, CUdeviceptr_t d_shared_gate,
                                      CUdeviceptr_t d_gpu_exp_outs, CUdeviceptr_t d_doorbell_ptr,
                                      CUdeviceptr_t d_slot_cold_job, CUdeviceptr_t d_top_w,
                                      CUdeviceptr_t d_out, int32_t n_embd, int32_t k_used, int32_t M,
                                      CUstream_t stream = nullptr);

private:
    bool load_kernel_from_mod(CUmodule_t mod, const char* name, std::string& err);
    bool launch_raw(const char* name, uint32_t gx, uint32_t gy, uint32_t gz,
                    uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem_bytes,
                    void** params, CUstream_t stream = nullptr);
    void update_pinned_peak(uint64_t cur) noexcept;

    bool                  ready_ = false;
    CudaDeviceInfo        dev_info_{};
    uint64_t              vram_budget_bytes_    = 0;
    uint64_t              vram_allocated_bytes_ = 0;
    std::atomic<uint64_t> pinned_allocated_bytes_{0};
    std::atomic<uint64_t> pinned_peak_bytes_{0};

    void*      lib_handle_     = nullptr;
    void*      cu_ctx_         = nullptr;
    CUmodule_t cu_mod_         = nullptr;
    CUstream_t cu_stream_      = nullptr;
    CUstream_t cu_stream_copy_ = nullptr;

    std::unordered_map<std::string, CUmodule_t>   extra_modules_;
    std::unordered_map<std::string, CUfunction_t> kernels_;

    // Dynamically resolved CUDA Driver API function pointers
    struct Api;
    Api* api_ = nullptr;
};

} // namespace qwen4
