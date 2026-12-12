#include "qwen4/ops_cpu.h"
#include "qwen4/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace qwen4::ops {

void rms_norm(const float* x, const float* w, float* y, uint32_t n, float eps) noexcept {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double v = x[i];
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (uint32_t i = 0; i < n; ++i) {
        y[i] = x[i] * inv * w[i];
    }
}

void grouped_rms_norm(const float* x, const float* w, float* y, uint32_t n_embd, uint32_t hc, float eps) noexcept {
    for (uint32_t c = 0; c < hc; ++c) {
        const size_t off = static_cast<size_t>(c) * n_embd;
        rms_norm(x + off, w + off, y + off, n_embd, eps);
    }
}

void gdn_l2_norm(float* x, uint32_t n, float eps) noexcept {
    // Matches models.h:14-18: ggml_scale(rms_norm(x, eps/n), 1/sqrt(n)) == x / sqrt(sum(x^2) + eps)
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double v = x[i];
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) + eps);
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

void hc_pre_gated_mean(const float* xn, const float* gate, float* out, uint32_t n_embd, uint32_t hc) noexcept {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (uint32_t i = 0; i < n_embd; ++i) {
        float acc = 0.0f;
        for (uint32_t c = 0; c < hc; ++c) {
            const size_t idx = static_cast<size_t>(c) * n_embd + i;
            acc += xn[idx] * sigmoid_f32(gate[idx]);
        }
        out[i] = acc * inv_hc;
    }
}

void hc_post_combine(float* res, const float* block_out, const float* inject, uint32_t n_embd, uint32_t hc) noexcept {
    for (uint32_t c = 0; c < hc; ++c) {
        const float w = 2.0f * sigmoid_f32(inject[c]);
        float* rc = res + static_cast<size_t>(c) * n_embd;
        for (uint32_t i = 0; i < n_embd; ++i) {
            rc[i] += w * block_out[i];
        }
    }
}

// Exact Layer-1 PLE gated injection + dilated depthwise causal Conv1D (qwen4exp.cpp:1559-1643)
void ple_inject_step(float* hidden_8192,
                     const float* key_8192,
                     const float* val_2048,
                     const float* norm_key_8192,
                     const float* norm_query_8192,
                     const float* norm_conv_8192,
                     const float* conv_w_4x8192,
                     PleConvState& conv_state,
                     bool record_pending,
                     const Qwen4Config& cfg,
                     float* conv_out_8192) {
    const uint32_t n_embd = cfg.n_embd;   // 2048
    const uint32_t hc     = cfg.hc_count; // 4
    const uint32_t hc_dim = cfg.hc_dim(); // 8192
    const float    eps    = cfg.rms_norm_eps;

    std::vector<float> key_n(hc_dim), query_n(hc_dim);
    grouped_rms_norm(key_8192, norm_key_8192, key_n.data(), n_embd, hc, eps);
    grouped_rms_norm(hidden_8192, norm_query_8192, query_n.data(), n_embd, hc, eps);

    // Per-stream dot product -> signed sqrt -> sigmoid gate
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(n_embd));
    float gates[8] = {};
    for (uint32_t c = 0; c < hc; ++c) {
        const float* kc = key_n.data()   + static_cast<size_t>(c) * n_embd;
        const float* qc = query_n.data() + static_cast<size_t>(c) * n_embd;
        double dot = 0.0;
        for (uint32_t i = 0; i < n_embd; ++i) dot += static_cast<double>(kc[i]) * qc[i];
        const float s = static_cast<float>(dot) * inv_sqrt_d;
        const float mag = std::sqrt(std::max(std::abs(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        gates[c] = sigmoid_f32(sgn * mag);
    }

    // Broadcast value across hc streams and scale by gate
    std::vector<float> gated(hc_dim);
    for (uint32_t c = 0; c < hc; ++c) {
        const float g = gates[c];
        float* dst = gated.data() + static_cast<size_t>(c) * n_embd;
        for (uint32_t i = 0; i < n_embd; ++i) dst[i] = val_2048[i] * g;
    }

    // Grouped RMSNorm before dilated causal depthwise Conv1D
    std::vector<float> norm_g(hc_dim);
    grouped_rms_norm(gated.data(), norm_conv_8192, norm_g.data(), n_embd, hc, eps);

    if (record_pending) {
        conv_state.pending_inputs.push_back(norm_g);
    }

    // Dilated depthwise causal conv: kern=4, dil=3, hist=9 (indices 0..8 oldest-first; current is t=9)
    //   out[c] = sum_{k=0..3} w[c*4 + k] * x[t - (3 - k) * 3]
    //   k=0 -> t-9 = hist[0], k=1 -> t-6 = hist[3], k=2 -> t-3 = hist[6], k=3 -> t = norm_g
    const uint32_t hist_cols = cfg.ple_conv_hist(); // 9
    const uint32_t dil       = cfg.ple_ngram_size;  // 3
    const uint32_t kern      = cfg.ple_conv_kernel; // 4

    std::vector<float> conv_out(hc_dim);
    for (uint32_t ch = 0; ch < hc_dim; ++ch) {
        const float* wc = conv_w_4x8192 + static_cast<size_t>(ch) * kern;
        float acc = 0.0f;
        for (uint32_t k = 0; k < kern; ++k) {
            const uint32_t lag = (kern - 1 - k) * dil;
            const float x_val = (lag == 0)
                                    ? norm_g[ch]
                                    : conv_state.hist[static_cast<size_t>(hist_cols - lag) * hc_dim + ch];
            acc += wc[k] * x_val;
        }
        conv_out[ch] = silu_f32(acc);
    }

    // Shift PLE conv history left by 1 and append current norm_g
    std::memmove(conv_state.hist.data(), conv_state.hist.data() + hc_dim,
                 static_cast<size_t>(hist_cols - 1) * hc_dim * sizeof(float));
    std::memcpy(conv_state.hist.data() + static_cast<size_t>(hist_cols - 1) * hc_dim,
                norm_g.data(), hc_dim * sizeof(float));

    // Optional probe copy matching upstream qwen4exp.cpp:1638-1640 ("ple_conv_out" = silu(conv1d) BEFORE residual add!)
    if (conv_out_8192) {
        std::memcpy(conv_out_8192, conv_out.data(), hc_dim * sizeof(float));
    }

    // Dual residual add: hidden_new = hidden + gated + silu(conv_out)
    for (uint32_t i = 0; i < hc_dim; ++i) {
        hidden_8192[i] += gated[i] + conv_out[i];
    }
}

// Exact GDN linear attention single-token step (qwen4exp.cpp:1212-1342, ggml-cpu/ops.cpp:11375-11495)
void gdn_step(const float* qkv_mixed_8192,
              const float* z_4096,
              const float* ba_64,
              const float* ssm_conv1d_4x8192,
              const float* ssm_dt_bias_32,
              const float* ssm_a_32,
              const float* ssm_norm_128,
              GdnLayerState& state,
              bool record_pending,
              float* out_4096,
              const Qwen4Config& cfg,
              int n_threads) {
    const uint32_t conv_ch = cfg.gdn_conv_channels(); // 8192
    const uint32_t kern    = cfg.ssm_conv_kernel;     // 4
    const uint32_t h_cols  = kern - 1;                // 3
    const uint32_t H_k     = cfg.ssm_n_group;         // 16
    const uint32_t H_v     = cfg.ssm_dt_rank;         // 32
    const uint32_t S_v     = cfg.ssm_d_state;         // 128

    // 1. Causal depthwise Conv1D (k=4) + SiLU
    std::vector<float> conv_silu(conv_ch);
    for (uint32_t ch = 0; ch < conv_ch; ++ch) {
        const float* wc = ssm_conv1d_4x8192 + static_cast<size_t>(ch) * kern;
        float acc = wc[0] * state.conv_hist[0 * conv_ch + ch]
                  + wc[1] * state.conv_hist[1 * conv_ch + ch]
                  + wc[2] * state.conv_hist[2 * conv_ch + ch]
                  + wc[3] * qkv_mixed_8192[ch];
        conv_silu[ch] = silu_f32(acc);
    }

    // Advance conv history
    std::memmove(state.conv_hist.data(), state.conv_hist.data() + conv_ch,
                 static_cast<size_t>(h_cols - 1) * conv_ch * sizeof(float));
    std::memcpy(state.conv_hist.data() + static_cast<size_t>(h_cols - 1) * conv_ch,
                qkv_mixed_8192, conv_ch * sizeof(float));

    // 2. Slice Q [16,128], K [16,128], V [32,128] and apply L2 norm to Q and K
    float* q_ptr = conv_silu.data();
    float* k_ptr = conv_silu.data() + static_cast<size_t>(H_k) * S_v;
    float* v_ptr = conv_silu.data() + static_cast<size_t>(2 * H_k) * S_v;

    for (uint32_t h = 0; h < H_k; ++h) {
        gdn_l2_norm(q_ptr + static_cast<size_t>(h) * S_v, S_v, cfg.rms_norm_eps);
        gdn_l2_norm(k_ptr + static_cast<size_t>(h) * S_v, S_v, cfg.rms_norm_eps);
    }

    // 3. Beta = sigmoid(ba[0..31]), gate = softplus(ba[32..63] + ssm_dt_bias) * ssm_a
    float beta[32], gate[32];
    for (uint32_t h = 0; h < H_v; ++h) {
        beta[h] = sigmoid_f32(ba_64[h]);
        gate[h] = softplus_f32(ba_64[H_v + h] + ssm_dt_bias_32[h]) * ssm_a_32[h];
    }

    if (record_pending) {
        GdnPendingStep ps;
        ps.k.assign(k_ptr, k_ptr + static_cast<size_t>(H_k) * S_v);
        ps.v.assign(v_ptr, v_ptr + static_cast<size_t>(H_v) * S_v);
        ps.g.assign(gate, gate + H_v);
        ps.beta.assign(beta, beta + H_v);
        ps.conv_in.assign(qkv_mixed_8192, qkv_mixed_8192 + conv_ch);
        state.pending_steps.push_back(std::move(ps));
    }

    // 4. DeltaNet recurrence + Sigmoid-gated RMSNorm (qwen4exp.cpp:724: sigmoid(z), NOT silu!)
    //    All 32 value heads hv in [0..31] have completely disjoint state S_h and output slices ->
    //    parallelizing across PersistentThreadPool is 100% 0-ULP bit-exact!
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_v));
    auto run_heads = [&](int64_t h0, int64_t h1) {
        for (uint32_t hv = static_cast<uint32_t>(h0); hv < static_cast<uint32_t>(h1); ++hv) {
            const uint32_t hk = hv % H_k;
            float* S_h = state.S.data() + static_cast<size_t>(hv) * S_v * S_v;
            const float* q_d = q_ptr + static_cast<size_t>(hk) * S_v;
            const float* k_d = k_ptr + static_cast<size_t>(hk) * S_v;
            const float* v_d = v_ptr + static_cast<size_t>(hv) * S_v;
            const float decay = std::exp(gate[hv]);
            const float b_val = beta[hv];

            for (uint32_t idx = 0; idx < S_v * S_v; ++idx) S_h[idx] *= decay;

            float delta[128];
            for (uint32_t j = 0; j < S_v; ++j) {
                const float* row = S_h + static_cast<size_t>(j) * S_v;
                float dot = 0.0f;
                for (uint32_t i = 0; i < S_v; ++i) dot += row[i] * k_d[i];
                delta[j] = (v_d[j] - dot) * b_val;
            }
            for (uint32_t j = 0; j < S_v; ++j) {
                float* row = S_h + static_cast<size_t>(j) * S_v;
                const float dj = delta[j];
                for (uint32_t i = 0; i < S_v; ++i) row[i] += dj * k_d[i];
            }

            float raw_o[128];
            for (uint32_t j = 0; j < S_v; ++j) {
                const float* row = S_h + static_cast<size_t>(j) * S_v;
                float dot = 0.0f;
                for (uint32_t i = 0; i < S_v; ++i) dot += row[i] * q_d[i];
                raw_o[j] = dot * q_scale;
            }

            float* o_dst = out_4096 + static_cast<size_t>(hv) * S_v;
            const float* z_h = z_4096 + static_cast<size_t>(hv) * S_v;
            rms_norm(raw_o, ssm_norm_128, o_dst, S_v, cfg.rms_norm_eps);
            for (uint32_t j = 0; j < S_v; ++j) {
                o_dst[j] *= sigmoid_f32(z_h[j]);
            }
        }
    };
    if (n_threads > 1) {
        PersistentThreadPool::instance().parallel_for(static_cast<int64_t>(H_v), n_threads, run_heads);
    } else {
        run_heads(0, static_cast<int64_t>(H_v));
    }
}

void apply_imrope_heads(float* heads, uint32_t n_heads, uint32_t head_dim,
                        int32_t pos, uint32_t n_rot, float freq_base) noexcept {
    const uint32_t half = n_rot / 2;
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    float cos_t[64], sin_t[64];
    float inv_freq = 1.0f;
    for (uint32_t i = 0; i < half; ++i) {
        const float ang = static_cast<float>(pos) * inv_freq;
        cos_t[i] = std::cos(ang);
        sin_t[i] = std::sin(ang);
        inv_freq *= theta_scale;
    }
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* x = heads + static_cast<size_t>(h) * head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            const float x0 = x[i];
            const float x1 = x[i + half];
            x[i]        = x0 * cos_t[i] - x1 * sin_t[i];
            x[i + half] = x0 * sin_t[i] + x1 * cos_t[i];
        }
    }
}

void qsa_select_tokens(const float* q_idx_4x128,
                       const QsaLayerCache& qc,
                       uint32_t cur_pos,
                       const Qwen4Config& cfg,
                       std::vector<uint32_t>& selected_toks) {
    selected_toks.clear();
    const uint32_t kpool   = cfg.indexer_kpool;       // 4
    const uint32_t D       = cfg.indexer_head_dim;    // 128
    const uint32_t n_heads = cfg.indexer_n_head;      // 4
    const uint32_t n_top   = cfg.qsa_n_top_pools();   // 512

    // Number of complete causal 4-token blocks visible up to cur_pos (inclusive)
    const uint32_t n_vis_tokens = cur_pos + 1;
    const uint32_t n_pools      = n_vis_tokens / kpool;
    const uint32_t n_tail       = n_vis_tokens % kpool;

    if (n_pools <= n_top) {
        // Short context (<= 2051 tokens): all visible tokens fit within budget!
        selected_toks.resize(n_vis_tokens);
        std::iota(selected_toks.begin(), selected_toks.end(), 0u);
        return;
    }

    // Score all n_pools complete blocks using Lightning Indexer formula:
    //   score[b] = (1/sqrt(128)) * sum_{h=0..3} relu(dot(q_idx[h], k_pool[b]))
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<std::pair<float, uint32_t>> scored(n_pools);
    for (uint32_t b = 0; b < n_pools; ++b) {
        const uint16_t* kb = qc.pooled_keys_f16.data() + static_cast<size_t>(b) * D;
        float k_f32[128];
        for (uint32_t j = 0; j < D; ++j) k_f32[j] = fp16_to_fp32(kb[j]);
        float total = 0.0f;
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* qh = q_idx_4x128 + static_cast<size_t>(h) * D;
            float dot = 0.0f;
            for (uint32_t j = 0; j < D; ++j) dot += qh[j] * k_f32[j];
            if (dot > 0.0f) total += dot * scale;
        }
        scored[b] = {total, b};
    }

    // Top-512 blocks
    std::nth_element(scored.begin(), scored.begin() + n_top, scored.end(),
                     [](const auto& a, const auto& b) {
                         return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                     });

    selected_toks.reserve(static_cast<size_t>(n_top) * kpool + n_tail);
    for (uint32_t i = 0; i < n_top; ++i) {
        const uint32_t base = scored[i].second * kpool;
        for (uint32_t r = 0; r < kpool; ++r) selected_toks.push_back(base + r);
    }
    // Unconditionally append incomplete trailing tail tokens (0..3)
    const uint32_t tail_start = n_pools * kpool;
    for (uint32_t r = 0; r < n_tail; ++r) selected_toks.push_back(tail_start + r);
    std::sort(selected_toks.begin(), selected_toks.end());
}

bool qsa_sparse_attn(const float* q_cur_4096,
                     const float* gate_4096,
                     uint32_t il,
                     HybridStateCache& cache,
                     const std::vector<uint32_t>& selected_toks,
                     float* out_4096,
                     const Qwen4Config& cfg,
                     std::string& err) {
    const uint32_t n_head    = cfg.n_head;    // 16
    const uint32_t n_head_kv = cfg.n_head_kv; // 2
    const uint32_t hd        = cfg.head_dim;  // 256
    const uint32_t gqa_ratio = n_head / n_head_kv; // 8
    const float    kq_scale  = 1.0f / std::sqrt(static_cast<float>(hd)); // 0.0625
    const size_t   n_sel     = selected_toks.size();

    // Online FlashAttention-style streaming softmax in FP32 over selected_toks (<=2051)
    std::vector<float> max_s(n_head, -std::numeric_limits<float>::infinity());
    std::vector<float> sum_e(n_head, 0.0f);
    std::fill(out_4096, out_4096 + static_cast<size_t>(n_head) * hd, 0.0f);

    float k_buf[512], v_buf[512];
    for (size_t si = 0; si < n_sel; ++si) {
        if (!cache.read_kv_f32(il, selected_toks[si], k_buf, v_buf, err)) return false;

        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t hk = h / gqa_ratio;
            const float* qh = q_cur_4096 + static_cast<size_t>(h) * hd;
            const float* kh = k_buf      + static_cast<size_t>(hk) * hd;
            const float* vh = v_buf      + static_cast<size_t>(hk) * hd;
            float*       oh = out_4096   + static_cast<size_t>(h) * hd;

            float dot = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
            const float score = dot * kq_scale;

            if (score > max_s[h]) {
                const float alpha = std::exp(max_s[h] - score);
                sum_e[h] = sum_e[h] * alpha + 1.0f;
                for (uint32_t d = 0; d < hd; ++d) oh[d] = oh[d] * alpha + vh[d];
                max_s[h] = score;
            } else {
                const float p = std::exp(score - max_s[h]);
                sum_e[h] += p;
                for (uint32_t d = 0; d < hd; ++d) oh[d] += p * vh[d];
            }
        }
    }

    // Normalize by softmax denominator and multiply by sigmoid(gate)
    for (uint32_t h = 0; h < n_head; ++h) {
        const float inv = (sum_e[h] > 0.0f) ? (1.0f / sum_e[h]) : 0.0f;
        float* oh = out_4096 + static_cast<size_t>(h) * hd;
        const float* gh = gate_4096 + static_cast<size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            oh[d] = (oh[d] * inv) * sigmoid_f32(gh[d]);
        }
    }
    return true;
}

void moe_route_top8(const float* logits_256, uint32_t n_expert, uint32_t k,
                    int32_t* top_ids, float* top_weights) noexcept {
    // 1. Softmax over all n_expert logits
    float mx = logits_256[0];
    for (uint32_t i = 1; i < n_expert; ++i) mx = std::max(mx, logits_256[i]);
    float probs[512];
    double sum = 0.0;
    for (uint32_t i = 0; i < n_expert; ++i) {
        probs[i] = std::exp(logits_256[i] - mx);
        sum += probs[i];
    }
    const float inv_s = 1.0f / static_cast<float>(sum);
    for (uint32_t i = 0; i < n_expert; ++i) probs[i] *= inv_s;

    // 2. Top-K selection (deterministic tie-break by lower expert ID)
    std::pair<float, int32_t> pairs[512];
    for (uint32_t i = 0; i < n_expert; ++i) pairs[i] = {probs[i], static_cast<int32_t>(i)};
    std::partial_sort(pairs, pairs + k, pairs + n_expert,
                      [](const auto& a, const auto& b) {
                          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                      });

    // 3. Renormalize top-K probabilities with clamp >= 2^-14 (llama-graph.cpp:2563)
    float wsum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) wsum += pairs[i].first;
    const float denom = std::max(wsum, 6.103515625e-5f);
    const float inv_d = 1.0f / denom;
    for (uint32_t i = 0; i < k; ++i) {
        top_ids[i]     = pairs[i].second;
        top_weights[i] = pairs[i].first * inv_d;
    }
}

namespace {

// Extract Top-K (val, index) descending with deterministic tie-breaking (smaller index wins).
// Uses a tiny K-element min-heap with scalar threshold pruning -> ~0.12 ms on 248,320 logits with 0 huge allocs!
void extract_topk_fast(const float* logits, uint32_t n_vocab, uint32_t K,
                       std::vector<std::pair<float, int32_t>>& out) {
    out.clear();
    if (n_vocab == 0 || K == 0) return;
    const uint32_t k_eff = std::min<uint32_t>(K, n_vocab);

    auto better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) noexcept {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    if (k_eff <= 256u) {
        out.resize(k_eff);
        for (uint32_t i = 0; i < k_eff; ++i) {
            out[i] = {logits[i], static_cast<int32_t>(i)};
        }
        // Build min-heap where root out[0] is the WORST element among the current Top-K
        auto sift_down = [&](uint32_t idx) noexcept {
            while (true) {
                uint32_t l = idx * 2u + 1u;
                if (l >= k_eff) break;
                uint32_t r = l + 1u;
                uint32_t worst = l;
                if (r < k_eff && better(out[l], out[r])) worst = r;
                if (better(out[worst], out[idx])) break;
                std::swap(out[idx], out[worst]);
                idx = worst;
            }
        };
        for (int i = static_cast<int>(k_eff / 2u) - 1; i >= 0; --i) {
            sift_down(static_cast<uint32_t>(i));
        }

        float   min_v  = out[0].first;
        int32_t min_id = out[0].second;
        for (uint32_t i = k_eff; i < n_vocab; ++i) {
            const float v = logits[i];
            if (v > min_v || (v == min_v && static_cast<int32_t>(i) < min_id)) {
                out[0] = {v, static_cast<int32_t>(i)};
                sift_down(0u);
                min_v  = out[0].first;
                min_id = out[0].second;
            }
        }
        std::sort(out.begin(), out.end(), better);
        return;
    }

    out.reserve(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        out.emplace_back(logits[i], static_cast<int32_t>(i));
    }
    std::partial_sort(out.begin(), out.begin() + k_eff, out.end(), better);
    out.resize(k_eff);
}

} // namespace

void build_top_kp_dist(const float* logits, uint32_t n_vocab,
                       float temperature, int top_k, float top_p,
                       std::vector<ProbEntry>& out_dist,
                       const int32_t* id_map) {
    out_dist.clear();
    if (!logits || n_vocab == 0) return;

    if (temperature <= 0.0f) {
        float   best_v  = logits[0];
        int32_t best_id = 0;
        for (uint32_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_v) {
                best_v  = logits[i];
                best_id = static_cast<int32_t>(i);
            }
        }
        const int32_t mapped = id_map ? id_map[static_cast<uint32_t>(best_id)] : best_id;
        out_dist.push_back({mapped, 1.0f});
        return;
    }

    const uint32_t K = (top_k > 0 && static_cast<uint32_t>(top_k) < n_vocab)
                           ? static_cast<uint32_t>(top_k) : std::min<uint32_t>(64u, n_vocab);
    std::vector<std::pair<float, int32_t>> cand;
    extract_topk_fast(logits, n_vocab, K, cand);
    if (cand.empty()) return;

    const float  max_l = cand[0].first;
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const uint32_t n_c = static_cast<uint32_t>(cand.size());
    std::vector<double> probs(n_c);
    double psum = 0.0;
    for (uint32_t i = 0; i < n_c; ++i) {
        probs[i] = std::exp((static_cast<double>(cand[i].first) - static_cast<double>(max_l)) * inv_t);
        psum += probs[i];
    }
    if (psum <= 0.0 || !std::isfinite(psum)) {
        const int32_t mapped = id_map ? id_map[static_cast<uint32_t>(cand[0].second)] : cand[0].second;
        out_dist.push_back({mapped, 1.0f});
        return;
    }
    const double inv_psum = 1.0 / psum;
    for (uint32_t i = 0; i < n_c; ++i) probs[i] *= inv_psum;

    // Exact Top-P nucleus truncation
    double cum = 0.0;
    uint32_t cut = n_c;
    const double tp = (top_p > 0.0f && top_p < 1.0f) ? static_cast<double>(top_p) : 1.0;
    for (uint32_t i = 0; i < n_c; ++i) {
        cum += probs[i];
        if (cum >= tp) {
            cut = i + 1u;
            break;
        }
    }
    double norm_c = 0.0;
    for (uint32_t i = 0; i < cut; ++i) norm_c += probs[i];
    const double inv_norm = (norm_c > 0.0) ? (1.0 / norm_c) : 1.0;

    out_dist.reserve(cut);
    for (uint32_t i = 0; i < cut; ++i) {
        const int32_t raw_id = cand[i].second;
        const int32_t mapped = id_map ? id_map[static_cast<uint32_t>(raw_id)] : raw_id;
        out_dist.push_back({mapped, static_cast<float>(probs[i] * inv_norm)});
    }
}

int32_t sample_from_dist(const std::vector<ProbEntry>& dist, uint64_t& rng_state) noexcept {
    if (dist.empty()) return 0;
    if (dist.size() == 1u) return dist[0].id;
    const double u = next_uniform01(rng_state);
    double acc = 0.0;
    for (size_t i = 0; i < dist.size(); ++i) {
        acc += static_cast<double>(dist[i].prob);
        if (u <= acc) return dist[i].id;
    }
    return dist.back().id;
}

bool leviathan_accept_or_resample(const std::vector<ProbEntry>& p_dist,
                                  const std::vector<ProbEntry>& q_dist,
                                  int32_t draft_tok,
                                  uint64_t& rng_state,
                                  int32_t& out_tok) {
    auto lookup_prob = [](const std::vector<ProbEntry>& d, int32_t id) noexcept -> double {
        for (const auto& e : d) {
            if (e.id == id) return static_cast<double>(e.prob);
        }
        return 0.0;
    };

    const double p_d = lookup_prob(p_dist, draft_tok);
    const double q_d = lookup_prob(q_dist, draft_tok);
    const double u   = next_uniform01(rng_state);
    if (q_d > 0.0 && (p_d >= q_d || u * q_d < p_d)) {
        out_tok = draft_tok;
        return true;
    }

    // Exact residual distribution r(x) = norm(max(0, p(x) - q(x)))
    std::vector<ProbEntry> res;
    res.reserve(p_dist.size());
    double r_sum = 0.0;
    for (const auto& pe : p_dist) {
        const double qx = lookup_prob(q_dist, pe.id);
        const double diff = static_cast<double>(pe.prob) - qx;
        if (diff > 0.0) {
            res.push_back({pe.id, static_cast<float>(diff)});
            r_sum += diff;
        }
    }
    if (r_sum > 1e-12 && !res.empty()) {
        const double inv_r = 1.0 / r_sum;
        for (auto& re : res) re.prob = static_cast<float>(static_cast<double>(re.prob) * inv_r);
        out_tok = sample_from_dist(res, rng_state);
    } else {
        out_tok = sample_from_dist(p_dist, rng_state);
    }
    return false;
}

int32_t sample_logits(const float* logits, uint32_t n_vocab,
                      float temperature, int top_k, float top_p, uint64_t& rng_state,
                      int n_probs, std::vector<LogprobEntry>* top_logprobs_out,
                      float* target_logp_out, int32_t target_id) {
    const bool need_logz = (target_logp_out != nullptr) || (n_probs > 0 && top_logprobs_out != nullptr);

    // Fast path when logprobs are not requested (saves 248K FP64 std::exp + 2 MiB vector alloc!)
    if (!need_logz) {
        if (temperature <= 0.0f) {
            float max_l = logits[0];
            int32_t argmax_id = 0;
            for (uint32_t i = 1; i < n_vocab; ++i) {
                if (logits[i] > max_l) {
                    max_l = logits[i];
                    argmax_id = static_cast<int32_t>(i);
                }
            }
            return argmax_id;
        }
        std::vector<ProbEntry> dist;
        build_top_kp_dist(logits, n_vocab, temperature, top_k, top_p, dist);
        return sample_from_dist(dist, rng_state);
    }

    // Exact FP64 logsumexp over FULL vocabulary (never truncating tail mass for Gate 4 PPL/logprobs!)
    float max_l = logits[0];
    int32_t argmax_id = 0;
    for (uint32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            argmax_id = static_cast<int32_t>(i);
        }
    }

    double sum_exp = 0.0;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_l));
    }
    const double log_z = static_cast<double>(max_l) + std::log(sum_exp);

    if (target_logp_out && target_id >= 0 && static_cast<uint32_t>(target_id) < n_vocab) {
        *target_logp_out = static_cast<float>(static_cast<double>(logits[target_id]) - log_z);
    }

    if (n_probs > 0 && top_logprobs_out) {
        const uint32_t K = std::min<uint32_t>(static_cast<uint32_t>(n_probs), n_vocab);
        std::vector<std::pair<float, int32_t>> top;
        extract_topk_fast(logits, n_vocab, K, top);
        top_logprobs_out->resize(top.size());
        for (size_t i = 0; i < top.size(); ++i) {
            (*top_logprobs_out)[i] = {top[i].second, static_cast<float>(static_cast<double>(top[i].first) - log_z)};
        }
    }

    if (temperature <= 0.0f) {
        if (target_logp_out && target_id < 0) {
            *target_logp_out = static_cast<float>(static_cast<double>(logits[argmax_id]) - log_z);
        }
        return argmax_id;
    }

    std::vector<ProbEntry> dist;
    build_top_kp_dist(logits, n_vocab, temperature, top_k, top_p, dist);
    const int32_t chosen = sample_from_dist(dist, rng_state);
    if (target_logp_out && target_id < 0) {
        *target_logp_out = static_cast<float>(static_cast<double>(logits[chosen]) - log_z);
    }
    return chosen;
}

} // namespace qwen4::ops
