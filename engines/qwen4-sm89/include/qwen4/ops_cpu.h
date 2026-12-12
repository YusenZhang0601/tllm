#pragma once
// Reference & AVX2/FMA exact FP32 math primitives for Qwen4-35B-A3B:
// - Grouped RMSNorm, GDN L2Norm, Hyper-Connection mix/combine
// - PLE signed-sqrt gate + dilated causal depthwise Conv1D (k=4, dilation=3)
// - GDN conv1d + SiLU + DeltaNet recurrence + Sigmoid-gated RMSNorm
// - IMRoPE (64-dim partial NeoX for text), QSA Lightning Indexer + Top-512 sparse GQA
// - MoE Softmax -> Top-8 -> Renormalize(clamp >= 2^-14) + SwiGLU + Sigmoid shared expert
// - Greedy / Top-K / Top-P sampling + exact Top-K log-probabilities (with full vocab logsumexp)

#include "kv_cache.h"
#include "types.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace qwen4::ops {

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x) noexcept {
    // Numerically stable softplus matching ggml_softplus
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

// Single-vector RMSNorm: y[i] = (x[i] / sqrt(mean(x^2) + eps)) * w[i]
void rms_norm(const float* x, const float* w, float* y, uint32_t n, float eps) noexcept;

// Grouped RMSNorm over [n_embd, hc] where each stream c in [0..hc-1] has its own RMS and gamma w[c*n_embd..]
void grouped_rms_norm(const float* x, const float* w, float* y, uint32_t n_embd, uint32_t hc, float eps) noexcept;

// GDN L2 norm matching models.h:14-18: rms_norm(x, eps/n) / sqrt(n) == x / sqrt(sum(x^2) + eps)
void gdn_l2_norm(float* x, uint32_t n, float eps) noexcept;

// Hyper-Connection pre-mix combine: given xn[hc*n_embd] and gate[hc*n_embd],
// computes out[i] = (1/hc) * sum_c xn[c*n_embd + i] * sigmoid(gate[c*n_embd + i]).
void hc_pre_gated_mean(const float* xn, const float* gate, float* out, uint32_t n_embd, uint32_t hc) noexcept;

// Hyper-Connection post-combine: res[c*n_embd + i] += 2 * sigmoid(inject[c]) * block_out[i].
void hc_post_combine(float* res, const float* block_out, const float* inject, uint32_t n_embd, uint32_t hc) noexcept;

// Layer-1 PLE gated injection + dilated causal Conv1D (k=4, dilation=3, hist=9) + residual add:
//   key [8192] = W_ple_key @ ple_emb, val [2048] = W_ple_value @ ple_emb
//   hidden [8192] updated in-place: hidden += gated + silu(dilated_conv1d(norm_conv(gated)))
void ple_inject_step(float* hidden_8192,
                     const float* key_8192,
                     const float* val_2048,
                     const float* norm_key_8192,
                     const float* norm_query_8192,
                     const float* norm_conv_8192,
                     const float* conv_w_4x8192, // GGML [4, 8192]: w[c*4 + k]
                     PleConvState& conv_state,
                     bool record_pending,
                     const Qwen4Config& cfg,
                     float* conv_out_8192 = nullptr);

// Single-token GDN step (Conv1D + SiLU + L2Norm + DeltaNet recurrence + Sigmoid-gated RMSNorm):
//   qkv_mixed [8192], z [4096], ba [64] (beta[32] | alpha[32])
//   outputs final_output [4096] (ready for ssm_out matmul).
void gdn_step(const float* qkv_mixed_8192,
              const float* z_4096,
              const float* ba_64,
              const float* ssm_conv1d_4x8192, // GGML [4, 8192]
              const float* ssm_dt_bias_32,
              const float* ssm_a_32,
              const float* ssm_norm_128,
              GdnLayerState& state,
              bool record_pending,
              float* out_4096,
              const Qwen4Config& cfg,
              int n_threads = 1);

// IMRoPE for text positions (exact NeoX partial RoPE on first 64 dims of each head)
void apply_imrope_heads(float* heads, uint32_t n_heads, uint32_t head_dim,
                        int32_t pos, uint32_t n_rot, float freq_base) noexcept;

// QSA Lightning Indexer scoring + Top-512 block selection + unconditional tail tokens.
// Returns sorted/selected KV token indices (size <= 2051).
void qsa_select_tokens(const float* q_idx_4x128,
                       const QsaLayerCache& qc,
                       uint32_t cur_pos,
                       const Qwen4Config& cfg,
                       std::vector<uint32_t>& selected_toks);

// Sparse GQA attention over `selected_toks` (<=2051 tokens) + output sigmoid gate:
//   q_cur [16, 256], gate [16, 256] -> out_gated [4096] (ready for attn_output matmul).
bool qsa_sparse_attn(const float* q_cur_4096,
                     const float* gate_4096,
                     uint32_t il,
                     HybridStateCache& cache,
                     const std::vector<uint32_t>& selected_toks,
                     float* out_4096,
                     const Qwen4Config& cfg,
                     std::string& err);

// MoE router: Softmax over all 256 logits -> Top-8 -> renormalize with clamp >= 2^-14.
void moe_route_top8(const float* logits_256, uint32_t n_expert, uint32_t k,
                    int32_t* top_ids, float* top_weights) noexcept;

// Exact full-vocab log-softmax Top-K extraction + greedy argmax / stochastic sampling.
struct LogprobEntry {
    int32_t id   = 0;
    float   logp = 0.0f;
};

// Sparse probability distribution entry (used for fast Top-K/Top-P & lossless Leviathan MTP).
struct ProbEntry {
    int32_t id   = 0;
    float   prob = 0.0f;
};

// Deterministic xorshift64* uniform [0, 1) draw.
inline double next_uniform01(uint64_t& rng_state) noexcept {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<double>((rng_state * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

// Fast zero-alloc Top-K + Top-P normalized probability distribution (optional index->vocab id_map).
void build_top_kp_dist(const float* logits, uint32_t n_vocab,
                       float temperature, int top_k, float top_p,
                       std::vector<ProbEntry>& out_dist,
                       const int32_t* id_map = nullptr);

// Sample a token ID from a normalized sparse distribution.
int32_t sample_from_dist(const std::vector<ProbEntry>& dist, uint64_t& rng_state) noexcept;

// Exact lossless Leviathan speculative rejection sampling:
//   - Returns true and sets out_tok = draft_tok if accepted with prob min(1, p(d)/q(d)).
//   - Returns false and sets out_tok ~ norm(max(0, p - q)) if rejected.
bool leviathan_accept_or_resample(const std::vector<ProbEntry>& p_dist,
                                  const std::vector<ProbEntry>& q_dist,
                                  int32_t draft_tok,
                                  uint64_t& rng_state,
                                  int32_t& out_tok);

int32_t sample_logits(const float* logits, uint32_t n_vocab,
                      float temperature, int top_k, float top_p, uint64_t& rng_state,
                      int n_probs, std::vector<LogprobEntry>* top_logprobs_out,
                      float* target_logp_out = nullptr, int32_t target_id = -1);

} // namespace qwen4::ops
