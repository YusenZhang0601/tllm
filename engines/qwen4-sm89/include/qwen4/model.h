#pragma once
// Complete Qwen4-35B-A3B Native Model Loader, Heterogeneous VRAM/RAM Placement Planner,
// 40-layer Trunk Forward, blk.40 MTP Speculative Draft/Verify, and Oracle Dump Hooks.

#include "cuda_driver.h"
#include "cuda_graph.h"
#include "gguf.h"
#include "het_pool.h"
#include "kv_cache.h"
#include "kv_cache_tiered.h"
#include "mtp_shortlist.h"
#include "ops_cpu.h"
#include "ple_ngram.h"
#include "ple_ngram_iocp.h"
#include "prefill_sched.h"
#include "q4pack.h"
#include "quant.h"
#include "tokenizer.h"
#include "types.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace qwen4 {

// Weight tensor handle supporting either GPU VRAM residency OR CPU RAM residency,
// and either GGML AoS layout OR .q4pack v2 128B-aligned TILE_R=32 SoA layout.
struct WeightTensor {
    TensorDesc    desc{};
    bool          on_gpu = false;
    bool          is_soa = false;
    CUdeviceptr_t d_ptr  = 0;
    std::vector<uint8_t> h_data; // populated if on CPU RAM (or for small F32/norm/router reads)

    const void* host_ptr() const noexcept { return h_data.empty() ? nullptr : h_data.data(); }
    const float* host_f32() const noexcept { return reinterpret_cast<const float*>(host_ptr()); }
};

struct LayerWeights {
    bool is_recurrent  = true;
    bool has_ple       = false;
    bool is_mtp        = false;
    bool routed_is_soa = false;

    // Hyper-Connections (2 sub-blocks per layer)
    WeightTensor hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    WeightTensor hc_ffn_norm,  hc_ffn_down_inject,  hc_ffn_up;

    // GDN linear attention (30 layers)
    WeightTensor attn_qkv_gate, ssm_beta_alpha, ssm_conv1d, ssm_dt_bias, ssm_a, ssm_norm, ssm_out;

    // QSA sparse attention + indexer (10 trunk layers + blk.40 MTP)
    WeightTensor attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    WeightTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // Layer-1 PLE dense projections (ple_conv1d is BF16 in GGUF -> pre-converted to F32 host + GPU vec)
    WeightTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    std::vector<float> ple_conv1d_f32;
    CUdeviceptr_t d_ple_conv1d_f32 = 0;

    // MoE (all 41 layers)
    WeightTensor ffn_gate_inp;        // [2048, 256] F32
    WeightTensor ffn_gate_inp_shexp;  // [2048] F32 (also uploaded to GPU for fused router+shexp gate)
    WeightTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp; // Q8_0 (or Q4_K in MTP)
    WeightTensor ffn_gate_exps,  ffn_up_exps,  ffn_down_exps;  // [K, N, 256] (fallback when zero-dup disabled)

    // Phase 2 Zero-Duplication Disjoint Hot (VRAM) / Cold (RAM) Slabs (duplicate_bytes == 0!)
    CUdeviceptr_t d_hot_gate_slab       = 0;
    CUdeviceptr_t d_hot_up_slab         = 0;
    CUdeviceptr_t d_hot_down_slab       = 0;
    size_t        d_hot_gate_slab_bytes = 0;
    size_t        d_hot_up_slab_bytes   = 0;
    size_t        d_hot_down_slab_bytes = 0;
    std::vector<uint8_t> h_cold_gate_slab;
    std::vector<uint8_t> h_cold_up_slab;
    std::vector<uint8_t> h_cold_down_slab;
    std::vector<const uint8_t*> cold_exp_gate_ptrs; // [256] nullptr for VRAM-hot experts (for Wave 2A prefill!)
    std::vector<const uint8_t*> cold_exp_up_ptrs;
    std::vector<const uint8_t*> cold_exp_down_ptrs;
    std::vector<uint8_t>        cold_exp_is_ncl4;   // [256] 1 = RAM cold expert stored in NCL-4 Compact (#101 ABI)
    size_t ncl4_gate_bytes = 0;                     // per-expert NCL-4 matrix bytes (0 if unsupported)
    size_t ncl4_up_bytes   = 0;
    size_t ncl4_down_bytes = 0;
    const Q4PackTensorEntry* q4pack_gate_entry = nullptr; // cached TOC ptr for 1-expert dynamic promotion reads
    const Q4PackTensorEntry* q4pack_up_entry   = nullptr;
    const Q4PackTensorEntry* q4pack_down_entry = nullptr;

    // Per-expert VRAM hot-cache map (expert_id -> device pointers; 0 if cold in RAM) + GPU copy for router kernel
    std::vector<CUdeviceptr_t> hot_exp_gate;
    std::vector<CUdeviceptr_t> hot_exp_up;
    std::vector<CUdeviceptr_t> hot_exp_down;
    CUdeviceptr_t d_hot_gate_ptrs = 0; // [256] uint64_t on GPU
    CUdeviceptr_t d_hot_up_ptrs   = 0; // [256] uint64_t on GPU
    CUdeviceptr_t d_hot_down_ptrs = 0; // [256] uint64_t on GPU
    size_t expert_gate_bytes = 0;
    size_t expert_up_bytes   = 0;
    size_t expert_down_bytes = 0;

    // MTP-only (blk.40)
    WeightTensor nextn_eh_proj, nextn_enorm, nextn_hnorm;
    WeightTensor nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;
};

struct GenerationResult {
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> generated_tokens;
    std::string          generated_text;
    StageTimings         timings;
    // Optional per-position top-K logprobs (for Gate 4 parity/KL/PPL checks)
    struct PosLogprobs {
        int32_t pos = 0;
        int32_t token_id = 0;
        float   target_logp = 0.0f;
        std::vector<ops::LogprobEntry> topk;
    };
    std::vector<PosLogprobs> prompt_logprobs;
    std::vector<PosLogprobs> gen_logprobs;
};

struct EmbeddedPtxBundle {
    const char* base   = nullptr;
    const char* soa    = nullptr;
    const char* fused  = nullptr;
    const char* bf16tc = nullptr;
};

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    bool load(const EngineOptions& opts, const char* embedded_ptx, std::string& err) {
        EmbeddedPtxBundle bundle{};
        bundle.base = embedded_ptx;
        return load(opts, bundle, err);
    }
    bool load(const EngineOptions& opts, const EmbeddedPtxBundle& ptx_bundle, std::string& err);
    void unload();

    void reset_context();
    void reset_slot(uint32_t slot_id);

    struct ConcurrentSlotRequest {
        std::vector<int32_t> prompt_tokens;
        int                  max_tokens  = 128;
        float                temperature = 0.0f;
        int                  top_k       = 1;
        float                top_p       = 1.0f;
        uint64_t             seed        = 42;
        int                  n_probs     = 0;
        GenerationResult*    out         = nullptr;
        std::function<void(int32_t, const std::string&)> token_cb;
        std::function<void()> on_done_cb;
    };

    // Wave 2C 2-Way Continuous-Batching Concurrent Generation (M = 2..8 shared weight reads,
    // 100% isolated per-slot GDN/PLE/TieredKvCache states & Gate 4.9 full-vocab greedy verify!).
    bool generate_concurrent_slots(std::vector<ConcurrentSlotRequest>& reqs, std::string& err);

    // Forward single token at sequence position `pos` through 40 trunk layers -> logits [n_vocab].
    // If compute_logits == false (non-final prefill tokens), skips output_hc & LM head matmul (saves 398 MiB/tok!).
    // Also records pre-head wide residual h_nextn_8192 for MTP if requested.
    bool forward_trunk_token(int32_t token_id, uint32_t pos, bool record_pending,
                             bool compute_logits,
                             std::vector<float>& logits_out,
                             std::vector<float>* h_nextn_out,
                             StageTimings& st, std::string& err);

    // Forward single step through blk.40 MTP head -> draft logits [n_vocab] + next h_8192.
    // If compute_logits == false (MTP KV catch-up), skips head mixer & LM head matmul.
    bool forward_mtp_step(int32_t token_id, uint32_t pos, const float* h_in_8192,
                          bool compute_logits,
                          std::vector<float>& logits_out,
                          std::vector<float>& h_next_out,
                          StageTimings& st, std::string& err);

    // Full end-to-end generation (prefill + decode, with optional lossless MTP draft/verify).
    // If `cache_prompt` is true, automatically matches longest common prefix against live tail
    // or GDN+PLE checkpoint ring and runs exact lossless incremental prefill.
    // If `token_cb` is non-null, invoked per newly emitted token (for SSE streaming TTFT).
    bool generate(const std::vector<int32_t>& prompt_tokens,
                  int max_tokens, float temperature, int top_k, float top_p, uint64_t seed,
                  int n_probs, bool compute_prompt_logprobs, bool cache_prompt,
                  GenerationResult& out,
                  const std::function<void(int32_t, const std::string&)>& token_cb,
                  std::string& err,
                  uint32_t cache_anchor_pos = 0u,
                  const std::atomic<bool>* abort_flag = nullptr);

    const EngineOptions&     options() const noexcept { return opts_; }
    const Qwen4Config&       config() const noexcept { return cfg_; }
    const Qwen4Tokenizer&    tokenizer() const noexcept { return tokenizer_; }
    const CudaRuntime&       cuda() const noexcept { return cuda_; }
    const PleNgramIocpStore& ple() const noexcept { return ple_; }
    const HybridStateCache&  cache() const noexcept { return cache_; }
    const TieredKvCache&     tiered_kv() const noexcept { return tiered_kv_; }
    bool                     wave1_fast_active() const noexcept { return wave1_fast_active_; }
    uint32_t hot_experts_loaded() const noexcept { return hot_experts_loaded_; }
    uint32_t gpu_layers_loaded() const noexcept { return gpu_layers_loaded_; }
    size_t   prefix_ckpts_count() const noexcept { return prefix_ckpts_count_.load(std::memory_order_relaxed); }
    uint32_t prefix_ckpts_capacity() const noexcept { return opts_.prefix_ckpts; }
    uint64_t prefix_cache_hits_total() const noexcept { return prefix_cache_hits_total_.load(std::memory_order_relaxed); }
    uint64_t prefix_cached_tokens_total() const noexcept { return prefix_cached_tokens_total_.load(std::memory_order_relaxed); }
    uint32_t live_tail_pos() const noexcept { return live_tail_pos_atomic_.load(std::memory_order_relaxed); }
    const std::vector<float>& last_prompt_logits() const noexcept { return last_trunk_logits_; }
    bool save_calibrated_prior(const std::string& path, std::string& err);

private:
    bool load_weight(const GGUFFile& gf, const std::string& name, bool to_gpu,
                     bool keep_host_copy, WeightTensor& out, std::string& err);
    bool linear_forward(const WeightTensor& W, const float* x_host, float* y_host,
                        int64_t K, int64_t N, std::string& err);
    void run_hc_mix(const WeightTensor& w_norm, const WeightTensor& w_down_inj, const WeightTensor& w_up,
                    const float* res_hc_8192, float* mixed_2048, float* inject_4, std::string& err);
    bool run_hc_mix_gpu(const WeightTensor& w_norm, const WeightTensor& w_down_inj, const WeightTensor& w_up,
                        CUdeviceptr_t d_res_hc, CUdeviceptr_t d_mixed_out, CUdeviceptr_t d_inject_out,
                        std::string& err);
    bool run_hc_mix_fused_gpu(const WeightTensor& w_norm, const WeightTensor& w_down_inj, const WeightTensor& w_up,
                              CUdeviceptr_t d_res_hc, CUdeviceptr_t d_mixed_out, CUdeviceptr_t d_inject_out,
                              int32_t M, std::string& err);
    bool run_hc_from_xn_fused_gpu(const WeightTensor& w_down_inj, const WeightTensor& w_up,
                                  CUdeviceptr_t d_xn, CUdeviceptr_t d_mixed_out, CUdeviceptr_t d_inject_out,
                                  int32_t M, std::string& err);
    bool record_moe_tail_wave1(uint32_t il, bool use_doorbell, bool fuse_next_rmsnorm,
                               CUdeviceptr_t d_next_w_norm, std::string& err);
    bool record_gdn_moe_layer_wave1(uint32_t il, bool skip_initial_rmsnorm, bool fuse_next_rmsnorm,
                                    CUdeviceptr_t d_next_w_norm, std::string& err);
    bool run_qsa_pre_proj_graph(uint32_t il, int32_t M, bool need_idx_q, CUdeviceptr_t d_res_target, std::string& err);
    bool sync_qsa_direct_t1_map(uint32_t slot_id, uint32_t il, uint32_t first_blk, int32_t slot0,
                                uint32_t last_blk, int32_t slot1, bool catchup_pin_bank,
                                CUdeviceptr_t& d_map_out, std::string& err);
    void invalidate_qsa_t1_map(uint32_t slot_id, uint32_t il, uint32_t from_blk = 0) noexcept;
    void invalidate_all_qsa_t1_maps(uint32_t slot_id, uint32_t from_blk = 0) noexcept;
    bool run_qsa_layer_wave1(uint32_t il, uint32_t pos, StageTimings& st, std::string& err);
    bool run_output_head_wave1(const WeightTensor& w_norm, const WeightTensor& w_down, const WeightTensor& w_up,
                               CUdeviceptr_t d_res_hc, int32_t* greedy_tok_out,
                               std::vector<float>& logits_out, std::string& err);
    bool forward_trunk_token_wave1(int32_t token_id, uint32_t pos, bool compute_logits,
                                   int32_t* greedy_tok_out,
                                   std::vector<float>& logits_out,
                                   std::vector<float>* h_nextn_out,
                                   StageTimings& st, std::string& err);
    bool forward_mtp_step_wave1(int32_t token_id, uint32_t pos, const float* h_in_8192,
                                bool compute_logits, int32_t* greedy_tok_out,
                                std::vector<float>& logits_out,
                                std::vector<float>* h_next_out,
                                StageTimings& st, std::string& err,
                                bool reuse_gpu_h_prev = false,
                                CUdeviceptr_t d_h_in_override = 0,
                                std::vector<float>* shortlist_logits_out = nullptr);
    bool sync_mtp_kv_catchup_wave2(const int32_t* tokens, uint32_t base_pos, const float* h_prev_batch,
                                   uint32_t count, uint32_t slot_id, std::string& err,
                                   CUdeviceptr_t d_h_in_override = 0);
    bool record_moe_tail_batch_wave2(uint32_t il, int32_t M, bool use_doorbell, bool fuse_next_rmsnorm,
                                     CUdeviceptr_t d_next_w_norm, std::string& err);
    bool record_gdn_moe_layer_batch_wave2(uint32_t il, uint32_t slot_id, int32_t M, bool write_state,
                                          bool skip_initial_rmsnorm, bool fuse_next_rmsnorm,
                                          CUdeviceptr_t d_next_w_norm, std::string& err);
    bool run_qsa_layer_batch_wave2(uint32_t il, uint32_t slot_id, uint32_t base_pos, int32_t M,
                                   StageTimings& st, std::string& err);
    bool run_output_head_batch_wave2(const WeightTensor& w_norm, const WeightTensor& w_down, const WeightTensor& w_up,
                                     CUdeviceptr_t d_res_hc, int32_t M, int32_t* greedy_toks_out, std::string& err);
    bool run_output_head_batch_logits_wave2(const WeightTensor& w_norm, const WeightTensor& w_down, const WeightTensor& w_up,
                                            CUdeviceptr_t d_res_hc, int32_t M, std::vector<float>& logits_batch_out,
                                            std::string& err);
    bool forward_trunk_verify_batch_wave2(const int32_t* tokens, int32_t M, uint32_t base_pos, uint32_t slot_id,
                                          int32_t* greedy_toks_out, std::vector<float>* h_all_out,
                                          StageTimings& st, std::string& err,
                                          std::vector<float>* logits_batch_out = nullptr);
    bool commit_option_a_replay_wave2(uint32_t slot_id, uint32_t n_accepted, std::string& err);
    bool commit_option_a_replay_offset_wave2(uint32_t slot_id, int32_t m_offset, uint32_t n_accepted, std::string& err);
    bool record_gdn_moe_layer_multislot_wave2(uint32_t il, const uint32_t* slot_ids, const int32_t* slot_offs,
                                              const int32_t* slot_lens, int32_t S, int32_t M_total,
                                              bool write_state, bool skip_initial_rmsnorm, bool fuse_next_rmsnorm,
                                              CUdeviceptr_t d_next_w_norm, std::string& err);
    bool run_qsa_layer_multislot_wave2(uint32_t il, const uint32_t* slot_ids, const int32_t* slot_offs,
                                       const int32_t* slot_lens, const uint32_t* base_pos, int32_t S, int32_t M_total,
                                       StageTimings** st_ptrs, std::string& err);
    bool forward_multislot_trunk_wave2(const uint32_t* slot_ids, const int32_t* const* seq_toks,
                                       const int32_t* seq_lens, const uint32_t* base_pos, int32_t S,
                                       bool write_state, int32_t* greedy_toks_out, std::vector<float>* h_all_out,
                                       StageTimings** st_ptrs, std::string& err);
    bool forward_mtp_multislot_wave2(const uint32_t* slot_ids, const int32_t* tokens, const uint32_t* positions,
                                     const float* const* h_in_ptrs, int32_t S, int32_t* greedy_toks_out,
                                     std::vector<float>& h_next_all_out, std::string& err);
    bool lookup_tok_embd_f32(const int32_t* tokens, size_t count, float* out_f32, std::string& err);
    bool run_hc_mix_prefill_wave2(const WeightTensor& w_norm, const WeightTensor& w_down_inj, const WeightTensor& w_up,
                                  CUdeviceptr_t d_res_hc, CUdeviceptr_t d_mixed_out, CUdeviceptr_t d_inject_out,
                                  uint32_t B, std::string& err,
                                  CUdeviceptr_t d_prev_block_out = 0, CUdeviceptr_t d_prev_inject = 0);
    bool run_qsa_layer_prefill_wave2(uint32_t il, uint32_t slot_id, uint32_t base_pos, uint32_t B,
                                     StageTimings& st, std::string& err);
    bool run_mtp_prefill_catchup_wave2(const std::vector<float>& h_emb_chunk, uint32_t base_pos, uint32_t B,
                                       uint32_t slot_id, std::string& err);
    bool forward_trunk_prefill_chunk_wave2(const int32_t* tokens, uint32_t B, uint32_t base_pos, uint32_t slot_id,
                                           bool need_final_logits, bool need_mtp_catchup,
                                           const float* h_prev_before_chunk,
                                           std::vector<float>& final_logits_out,
                                           std::vector<float>* h_final_out,
                                           StageTimings& st, std::string& err);
    void run_moe_layer(const LayerWeights& lw, const float* x_2048, float* out_2048,
                       StageTimings& st, std::string& err);
    void run_moe_layer_gpu_input(const LayerWeights& lw, CUdeviceptr_t d_x_2048,
                                 float* out_2048, StageTimings& st, std::string& err);
    bool needs_layer_dump(const std::string& tag) const noexcept;
    void maybe_dump_layer(const std::string& tag, const float* data, size_t n);

    EngineOptions              opts_{};
    Qwen4Config                cfg_{};
    GGUFFile                   main_gguf_{};
    Q4PackReader               q4pack_{};
    Qwen4Tokenizer             tokenizer_;
    PleNgramIocpStore          ple_;
    HybridStateCache           cache_;
    TieredKvCache              tiered_kv_;
    CudaRuntime                cuda_;
    het::ExpertPlacementPlanner planner_;
    het::MappedDoorbellChannel doorbell_chan_;
    het::HetColdExpertEngine   het_engine_;
    SegmentedGraphBank         graph_bank_;
    VocabPermutation           vocab_perm_;
    MtpDynamicShortlist        mtp_shortlist_;
    PrefillPingPongExecutor    prefill_exec_;
    DirectIoTokEmbdCache       tok_embd_cache_;
    static constexpr int32_t   MAX_DECODE_M = 8;
    static constexpr uint32_t  PF_SUB_B     = 512;

    // Global weights
    WeightTensor tok_embd_;       // [2048, 248320] BF16 (kept in RAM: 970 MiB, 1 row read/tok)
    WeightTensor output_hc_norm_, output_hc_down_, output_hc_up_;
    WeightTensor output_weight_;  // [2048, 248320] Q6_K (on GPU: 397.85 MiB)

    std::vector<LayerWeights> layers_; // 40 trunk + optional 1 MTP

    // Reusable GPU scratch buffers (allocated once at load, zero per-token cudaMalloc!)
    CUdeviceptr_t d_x_buf_    = 0; // max 12288 floats (48 KiB)
    CUdeviceptr_t d_y_buf_    = 0; // max 248320 floats (993 KiB for LM head!)
    CUdeviceptr_t d_exp_tmp_  = 0; // max 2048 floats (8 KiB)
    CUdeviceptr_t d_exp_gate_ = 0; // max 512 floats (2 KiB)
    CUdeviceptr_t d_exp_up_   = 0; // max 512 floats (2 KiB)

    // Wave 0 / Wave 1 GPU-resident trunk HC + GDN + QSA + PLE + MoE-Doorbell scratch
    bool          gpu_trunk_active_    = false;
    bool          wave1_fast_active_   = false;
    bool          prefill_fast_active_ = false;
    bool          use_tiered_kv_       = false;
    uint32_t      pf_chunk_c_          = 2048;
    uint32_t      pf_qsa_mb_           = 32;
    size_t        pf_max_blocks_       = 512;
    CUdeviceptr_t d_pf_res_hc_alloc_   = 0; // (pf_chunk_c_ + 1) * 8192 floats (row 0 = h_prev carry for MTP!)
    CUdeviceptr_t d_pf_res_hc_         = 0; // d_pf_res_hc_alloc_ + 8192 floats
    CUdeviceptr_t d_pf_mixed_          = 0; // pf_chunk_c_ * 2048 floats
    CUdeviceptr_t d_pf_block_out_      = 0; // pf_chunk_c_ * 2048 floats
    CUdeviceptr_t d_pf_router_         = 0; // pf_chunk_c_ * 256 floats
    CUdeviceptr_t d_pf_inj_            = 0; // pf_chunk_c_ * 4 floats
    CUdeviceptr_t d_pf_shared_gate_    = 0; // pf_chunk_c_ floats
    CUdeviceptr_t d_pf_xn_             = 0; // PF_SUB_B * 8192 floats
    CUdeviceptr_t d_pf_qkvz_           = 0; // PF_SUB_B * 12288 floats (aliased as shared_out / hc_gate / mtp eh_in!)
    CUdeviceptr_t d_pf_q_cur_          = 0; // PF_SUB_B * 4096 floats (aliased as gdn_out / sh_gate!)
    CUdeviceptr_t d_pf_q_gate_         = 0; // PF_SUB_B * 4096 floats (aliased as sh_up!)
    CUdeviceptr_t d_pf_attn_out_       = 0; // PF_SUB_B * 4096 floats
    CUdeviceptr_t d_pf_lo_inj_         = 0; // PF_SUB_B * 264 floats
    CUdeviceptr_t d_pf_lo_             = 0; // PF_SUB_B * 256 floats
    CUdeviceptr_t d_pf_ba_             = 0; // PF_SUB_B * 64 floats
    CUdeviceptr_t d_pf_idx_k_          = 0; // PF_SUB_B * 128 floats
    CUdeviceptr_t d_pf_idx_q_          = 0; // PF_SUB_B * 512 floats
    CUdeviceptr_t d_pf_k_              = 0; // PF_SUB_B * 512 floats
    CUdeviceptr_t d_pf_v_              = 0; // PF_SUB_B * 512 floats
    CUdeviceptr_t d_pf_k_cur_          = 0; // PF_SUB_B * 512 floats
    CUdeviceptr_t d_pf_qsa_scores_     = 0; // pf_qsa_mb_ * pf_max_blocks_ floats (<= 16 MiB!)
    size_t        d_pf_qsa_scores_bytes_ = 0;
    CUdeviceptr_t d_pf_qsa_sel_blks_   = 0; // 64 * 512 uint32_t
    CUdeviceptr_t d_pf_qsa_n_sel_      = 0; // 64 int32_t
    CUdeviceptr_t d_pf_blk_to_t1_      = 0; // pf_max_blocks_ int32_t
    float*        h_pf_router_pin_     = nullptr; // pf_chunk_c_ * 256 floats (pinned for overlapped copy_stream D2H)
    float*        h_pf_moe_x_pin_      = nullptr; // pf_chunk_c_ * 2048 floats (pinned for overlapped copy_stream D2H)
    CUevent_t     ev_pf_mixed_ready_   = nullptr;
    CUdeviceptr_t d_emb_buf_         = 0; // 2048 floats
    CUdeviceptr_t d_res_hc_          = 0; // 8192 floats
    CUdeviceptr_t d_mtp_res_hc_      = 0; // 8192 floats (for blk.40 MTP GPU forward)
    CUdeviceptr_t d_hc_xn_           = 0; // 8192 floats
    CUdeviceptr_t d_hc_lo_inj_       = 0; // 264 floats
    CUdeviceptr_t d_hc_lo_           = 0; // 256 floats
    CUdeviceptr_t d_hc_inj_attn_     = 0; // 4 floats
    CUdeviceptr_t d_hc_inj_ffn_      = 0; // 4 floats
    CUdeviceptr_t d_hc_gate_         = 0; // 8192 floats
    CUdeviceptr_t d_mixed_           = 0; // 2048 floats
    CUdeviceptr_t d_block_out_       = 0; // 2048 floats
    CUdeviceptr_t d_qkvz_            = 0; // 12288 floats
    CUdeviceptr_t d_ba_              = 0; // 64 floats
    CUdeviceptr_t d_gdn_q_           = 0; // 2048 floats
    CUdeviceptr_t d_gdn_k_           = 0; // 2048 floats
    CUdeviceptr_t d_gdn_v_           = 0; // 4096 floats
    CUdeviceptr_t d_gdn_out_         = 0; // 4096 floats
    CUdeviceptr_t d_qsa_idx_k_       = 0; // 128 floats
    CUdeviceptr_t d_qsa_idx_q_       = 0; // 512 floats
    CUdeviceptr_t d_qsa_q_full_      = 0; // 8192 floats
    CUdeviceptr_t d_qsa_k_           = 0; // 512 floats
    CUdeviceptr_t d_qsa_v_           = 0; // 512 floats
    CUdeviceptr_t d_router_logits_   = 0; // 256 floats

    // Wave 1 GPU PLE + QSA + Static-Graph MoE + Sliced Output buffers
    CUdeviceptr_t d_ple_hist_        = 0; // [9, 8192] F32 = 288 KiB
    CUdeviceptr_t d_ple_key_         = 0; // 8192 floats
    CUdeviceptr_t d_ple_val_         = 0; // 2048 floats
    CUdeviceptr_t d_ple_probe_       = 0; // 8192 floats
    CUdeviceptr_t d_qsa_q_cur_       = 0; // 4096 floats
    CUdeviceptr_t d_qsa_q_gate_      = 0; // 4096 floats
    CUdeviceptr_t d_qsa_k_cur_       = 0; // 512 floats
    CUdeviceptr_t d_qsa_attn_out_    = 0; // 4096 floats
    CUdeviceptr_t d_qsa_scores_      = 0; // [max_blocks] floats
    size_t        d_qsa_scores_bytes_ = 0;
    CUdeviceptr_t d_qsa_sel_blks_    = 0; // 4 * 512 uint32_t
    CUdeviceptr_t d_qsa_sel_t1_slots_ = 0; // 4 * 512 int32_t (batched M>1 T1 slot map)
    CUdeviceptr_t d_qsa_n_sel_       = 0; // 4 int32_t
    CUdeviceptr_t d_qsa_split_scratch_ = 0; // 4 * 8 * 16 * 258 floats = 528 KiB
    CUdeviceptr_t d_pend_k_all_      = 0; // [30, 4, 16, 128] F32 (Option A replay)
    CUdeviceptr_t d_pend_v_all_      = 0; // [30, 4, 32, 128] F32
    CUdeviceptr_t d_pend_g_all_      = 0; // [30, 4, 32] F32
    CUdeviceptr_t d_pend_beta_all_   = 0; // [30, 4, 32] F32
    CUdeviceptr_t d_pend_conv_all_   = 0; // [30, 4, 8192] F32
    CUdeviceptr_t d_pend_ple_norm_g_ = 0; // [4, 8192] F32
    size_t        d_pend_k_bytes_    = 0;
    size_t        d_pend_v_bytes_    = 0;
    size_t        d_pend_g_bytes_    = 0;
    size_t        d_pend_beta_bytes_ = 0;
    size_t        d_pend_conv_bytes_ = 0;
    CUdeviceptr_t d_top_ids_         = 0; // 32 int32_t
    CUdeviceptr_t d_top_w_           = 0; // 32 floats
    CUdeviceptr_t d_shared_gate_     = 0; // 4 floats
    CUdeviceptr_t d_shared_out_      = 0; // 4 * 2048 floats
    CUdeviceptr_t d_hot_gate_list_   = 0; // 32 uint64_t
    CUdeviceptr_t d_hot_up_list_     = 0; // 32 uint64_t
    CUdeviceptr_t d_hot_down_list_   = 0; // 32 uint64_t
    CUdeviceptr_t d_hot_tok_list_    = 0; // 32 int32_t
    CUdeviceptr_t d_hot_slot_list_   = 0; // 32 int32_t
    CUdeviceptr_t d_hot_out_rank_    = 0; // 32 int32_t
    CUdeviceptr_t d_n_hot_           = 0; // 1 int32_t
    CUdeviceptr_t d_slot_cold_job_   = 0; // 32 int32_t
    CUdeviceptr_t d_seq_counter_     = 0; // 1 uint64_t
    CUdeviceptr_t d_expected_done_   = 0; // 1 uint64_t
    CUdeviceptr_t d_timeout_flag_    = 0; // 1 uint32_t
    CUdeviceptr_t d_router_arrive_   = 0; // 1 uint32_t (Wave 6 self-clearing CTA arrive counter)
    CUdeviceptr_t d_hot_exp_gate_    = 0; // 32 * 512 floats
    CUdeviceptr_t d_hot_exp_up_      = 0; // 32 * 512 floats
    CUdeviceptr_t d_gpu_exp_outs_    = 0; // 32 * 2048 floats
    CUdeviceptr_t d_out_blk_val_     = 0; // 4 * 2048 floats
    CUdeviceptr_t d_out_blk_id_      = 0; // 4 * 2048 int32_t
    CUdeviceptr_t d_out_argmax_tok_  = 0; // 4 int32_t
    CUdeviceptr_t d_splitk_buf0_     = 0; // 32768 floats (128 KiB: hc_dn S=16, shared S=8, ssm_out/attn_out S=4)
    CUdeviceptr_t d_splitk_buf1_     = 0; // 32768 floats (128 KiB: fused shared up S=8)

    std::vector<int32_t>       gdn_layer_to_idx_; // [n_trunk] -> compact 0..29 (or -1 for QSA)
    uint32_t                   n_gdn_layers_ = 0;
    // Wave 6 Zero-Sync GPU-Direct Tier-1 logical->slot maps (11 QSA layers x n_slots, +0 B extra pinned RAM!)
    uint32_t                                      qsa_t1_map_cap_ = 0;
    std::vector<int32_t>                          qsa_layer_to_idx_;         // [n_trunk + 1] -> 0..10 (-1 for GDN)
    std::vector<std::vector<CUdeviceptr_t>>       d_qsa_blk_to_t1_;          // [n_slots][11]
    std::vector<std::vector<std::vector<int32_t>>> h_qsa_blk_to_t1_;         // [n_slots][11][cap]
    std::vector<std::vector<uint32_t>>            h_qsa_blk_to_t1_synced_;   // [n_slots][11]
    std::vector<CUdeviceptr_t> d_gdn_S_all_;      // [n_slots] contiguous [30, 32, 128, 128] (60.0 MiB/slot)
    std::vector<CUdeviceptr_t> d_gdn_conv_all_;   // [n_slots] contiguous [30, 3, 8192] (2.81 MiB/slot)
    std::vector<CUdeviceptr_t> d_ple_hist_slots_; // [n_slots] contiguous [9, 8192] (288 KiB/slot)
    std::vector<CUdeviceptr_t> d_gdn_S_;          // [n_trunk] slot-0 alias pointers into d_gdn_S_all_[0]
    std::vector<CUdeviceptr_t> d_gdn_conv_;       // [n_trunk] slot-0 alias pointers into d_gdn_conv_all_[0]
    size_t        d_gdn_S_bytes_    = 0;
    size_t        d_gdn_conv_bytes_ = 0;

    // Tiny pinned host staging buffers (< 150 KiB total) + event for compute/copy stream overlap
    CUevent_t     ev_router_ready_  = nullptr;
    float*        h_pin_mixed_      = nullptr; // 2048 floats
    float*        h_pin_router_     = nullptr; // 256 floats
    float*        h_pin_block_out_  = nullptr; // 2048 floats
    float*        h_pin_shared_     = nullptr; // 2048 floats
    float*        h_pin_exp_outs_   = nullptr; // 8 * 2048 floats
    float*        h_pin_idx_k_      = nullptr; // 4 * 128 floats
    float*        h_pin_k_cur_      = nullptr; // 4 * 512 floats
    float*        h_pin_v_cur_      = nullptr; // 4 * 512 floats
    uint32_t*     h_pin_sel_blks_   = nullptr; // 4 * 512 uint32_t
    int32_t*      h_pin_sel_t1_slots_ = nullptr; // 4 * 512 int32_t
    int32_t*      h_pin_n_sel_      = nullptr; // 4 int32_t
    int32_t*      h_pin_argmax_tok_      = nullptr; // 24 int32_t ([0..7]=toks, [8]=timeout, [12..19]=best_vals)
    // Wave 5/6 All-40-Layer Zero-Fragmentation Deterministic Pipelined Epoch Dynamic Promotion state
    static constexpr uint32_t MAX_ASYNC_SWAPS = 12;
    static constexpr uint32_t DYN_EPOCH_TOKS  = 16;
    struct StagedDynamicSwap {
        het::DynamicSwapProposal prop{};
        size_t eg = 0, eu = 0, ed = 0;
        size_t ng = 0, nu = 0, nd = 0;
        bool   slot_is_ncl4 = false;
        size_t vram_off = 0;
        size_t ram_off  = 0;
    };
    std::vector<het::ColdLayerExpertTable> cold_layer_tables_; // [n_trunk] mirror for lock-free boundary slot swap
    CUdeviceptr_t d_session_top_ids_     = 0;       // [n_trunk * MAX_DECODE_M * 8] int32 on GPU
    int32_t*      h_pin_session_top_ids_ = nullptr; // pinned [n_trunk * MAX_DECODE_M * 8] int32
    CUdeviceptr_t d_dyn_stage_           = 0;       // MAX_ASYNC_SWAPS * dyn_slot_vram_bytes_ (~2.6 MiB VRAM)
    uint8_t*      h_dyn_in_pin_          = nullptr; // pinned staging for async NVMe -> copy_stream H2D
    uint8_t*      h_dyn_out_pin_         = nullptr; // pinned staging for async copy_stream D2H -> NCL-4
    CUevent_t     ev_dyn_copy_           = nullptr;
    CUevent_t     ev_dyn_commit_         = nullptr; // orders comp_s d2d commit strictly before next copy_s overwrite!
    size_t        dyn_slot_vram_bytes_   = 0;
    size_t        dyn_slot_ram_bytes_    = 0;
    std::vector<uint8_t> h_dyn_out_ram_;            // background-transcoded NCL-4 / Q4PACK bytes for e_out
    std::vector<uint8_t> h_dyn_promote_in_;         // sync fallback staging buffer
    std::vector<uint8_t> h_dyn_evict_out_;          // sync fallback staging buffer
    std::mutex              dyn_swap_mu_;
    std::condition_variable dyn_swap_cv_;
    std::condition_variable dyn_swap_done_cv_;
    std::thread             dyn_swap_worker_;
    bool                    dyn_swap_worker_started_ = false;
    bool                    dyn_swap_stop_           = false;
    bool                    dyn_swap_busy_           = false;
    bool                    dyn_wait_commit_         = false;
    std::atomic<bool>       dyn_swap_ready_{false};
    bool                    dyn_swap_ok_             = true;
    std::string             dyn_swap_err_;
    std::vector<StagedDynamicSwap> dyn_swap_batch_;
    uint64_t      dyn_swaps_committed_       = 0;
    bool          dyn_mid_decode_swap_ok_    = true;
    bool          timer_1ms_active_          = false;
    bool apply_session_dynamic_promotion(int32_t M, std::string& err, bool already_d2h = false,
                                         bool allow_mid_decode_swap = true);
    bool promote_session_experts_deterministic(uint32_t max_total_swaps, std::string& err);
    bool wait_and_commit_dynamic_swaps(std::string& err);
    bool launch_deterministic_dyn_epoch(std::string& err);
    bool commit_ready_dynamic_swaps(std::string& err);
    bool launch_async_dynamic_swaps(const std::vector<het::DynamicSwapProposal>& swaps, std::string& err);
    void drain_async_dynamic_swap();
    void dyn_swap_worker_loop();
    bool execute_dynamic_swaps_locked(const std::vector<het::DynamicSwapProposal>& swaps, std::string& err);

    std::vector<float> tmp_logits_buf_;

    // Exact multi-turn prefix-cache checkpoint ring (4-token QSA block aligned, ~63.1 MiB RAM/ckpt)
    struct PrefixCheckpoint {
        uint32_t           pos           = 0;
        bool               is_anchor     = false; // pinned system-prompt / tools boundary
        bool               is_turn_start = false; // protected latest turn prefill_end boundary
        bool               mtp_synced    = false; // blk.40 QSA KV synced to pos
        std::vector<float> gdn_S;                 // [n_gdn_layers_ * 32 * 128 * 128]
        std::vector<float> gdn_conv;              // [n_gdn_layers_ * 3 * 8192]
        std::vector<float> ple_hist;              // [9 * 8192]
        std::vector<float> h_nextn;               // [8192] exact trunk residual at pos - 1
    };
    bool capture_prefix_checkpoint(uint32_t pos, const float* h_nextn_8192,
                                   bool is_anchor, bool mtp_synced, std::string& err,
                                   bool is_turn_start = false);
    bool restore_prefix_checkpoint(size_t ckpt_idx, std::vector<float>& h_trunk_out,
                                   bool want_mtp, std::string& err);
    void clear_prefix_checkpoints() noexcept;

    bool               last_prompt_valid_   = false;
    bool               live_tail_valid_     = false;
    bool               live_tail_mtp_synced_ = false;
    uint32_t           live_tail_pos_       = 0;
    std::vector<float> last_trunk_logits_;
    std::vector<float> last_trunk_h_nextn_;
    std::vector<PrefixCheckpoint> prefix_ckpts_;
    std::atomic<size_t>   prefix_ckpts_count_{0};
    std::atomic<uint64_t> prefix_cache_hits_total_{0};
    std::atomic<uint64_t> prefix_cached_tokens_total_{0};
    std::atomic<uint32_t> live_tail_pos_atomic_{0};

    // Layer dump filter set
    bool                            dump_all_layers_ = false;
    std::unordered_set<std::string> dump_layers_;
    uint32_t                        dump_step_counter_ = 0;

    uint32_t gpu_layers_loaded_  = 0;
    uint32_t hot_experts_loaded_ = 0;
    int32_t  active_qsa_fetch_layer_ = -1;
    bool     loaded_             = false;
    std::vector<uint64_t> calib_hit_counts_;
    uint64_t              calib_total_tokens_ = 0;
};

} // namespace qwen4
