#pragma once
// Core types, model hyperparameters, GGML quant metadata, bit-exact FP16/BF16 helpers,
// and dual-metric stage timing structures for qwen4-native.exe.
// Zero third-party dependencies (C++20 stdlib only).

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace qwen4 {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

struct TypeTraits {
    const char* name;
    uint32_t    block_size;
    uint32_t    type_size;
};

inline constexpr TypeTraits ggml_type_traits(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::F32:     return {"F32",     1,   4};
        case GGMLType::F16:     return {"F16",     1,   2};
        case GGMLType::BF16:    return {"BF16",    1,   2};
        case GGMLType::Q8_0:    return {"Q8_0",    32,  34};
        case GGMLType::Q4_K:    return {"Q4_K",    256, 144};
        case GGMLType::Q5_K:    return {"Q5_K",    256, 176};
        case GGMLType::Q6_K:    return {"Q6_K",    256, 210};
        case GGMLType::IQ1_M:   return {"IQ1_M",   256, 56};
        case GGMLType::IQ2_XXS: return {"IQ2_XXS", 256, 66};
        case GGMLType::IQ2_XS:  return {"IQ2_XS",  256, 74};
        case GGMLType::IQ2_S:   return {"IQ2_S",   256, 82};
        case GGMLType::IQ3_XXS: return {"IQ3_XXS", 256, 98};
        case GGMLType::IQ3_S:   return {"IQ3_S",   256, 110};
        case GGMLType::IQ4_XS:  return {"IQ4_XS",  256, 136};
        case GGMLType::I8:      return {"I8",      1,   1};
        case GGMLType::I16:     return {"I16",     1,   2};
        case GGMLType::I32:     return {"I32",     1,   4};
        case GGMLType::I64:     return {"I64",     1,   8};
        case GGMLType::F64:     return {"F64",     1,   8};
        default:                return {"UNKNOWN", 1,   0};
    }
}

inline constexpr size_t ggml_row_nbytes(GGMLType t, int64_t ne0) noexcept {
    const auto tr = ggml_type_traits(t);
    return static_cast<size_t>((ne0 / tr.block_size) * tr.type_size);
}

// Bit-exact IEEE-754 half (FP16) -> FP32 (matching GGML_FP16_TO_FP32 bit-for-bit)
inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal half -> normalized float32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Bit-exact FP32 -> IEEE-754 half (round-to-nearest-even)
inline uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) {
        // Inf or NaN or overflow
        if (abs_x > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_x >> 13) & 0x01FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
        // Subnormal or zero
        if (abs_x < 0x33000000u) return sign;
        const uint32_t exp = (abs_x >> 23);
        const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (half_m & 1u))) {
            ++half_m;
        }
        return static_cast<uint16_t>(sign | half_m);
    }
    const uint32_t exp = ((abs_x >> 23) - 127u + 15u);
    const uint32_t mant = abs_x & 0x007FFFFFu;
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0;
            return static_cast<uint16_t>(sign | ((exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | half_m);
}

// Bit-exact BF16 -> FP32 (0 ULP exact: shift left 16 bits)
inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Bit-exact FP32 -> BF16 (round-to-nearest-even)
inline uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// Exact Qwen4-35B-A3B (qwen4exp) hyperparameters populated from GGUF KV metadata.
struct Qwen4Config {
    static constexpr int MAX_LAYERS    = 64;
    static constexpr int MAX_PLE_NGRAM = 8;
    static constexpr int MAX_PLE_HEADS = 32;

    std::string arch = "qwen4exp";
    uint32_t block_count           = 41;   // 40 trunk + 1 MTP
    uint32_t nextn_predict_layers  = 1;
    uint32_t n_layer() const noexcept { return block_count - nextn_predict_layers; }

    uint32_t context_length        = 1048576;
    uint32_t n_embd                = 2048;
    uint32_t n_vocab               = 248320;
    float    rms_norm_eps          = 1e-6f;

    // QSA full/sparse attention
    uint32_t n_head                = 16;
    uint32_t n_head_kv             = 2;
    uint32_t head_dim              = 256;
    uint32_t rope_n_rot            = 64;
    float    rope_freq_base        = 10000000.0f;
    std::array<int32_t, 4> rope_sections = {11, 11, 10, 0};

    // QSA Lightning Indexer
    uint32_t indexer_n_head        = 4;
    uint32_t indexer_head_dim      = 128;
    uint32_t indexer_top_k         = 2048;
    uint32_t indexer_kpool         = 4; // compress_ratio = 4 -> 512 blocks

    // Gated DeltaNet (GDN) linear attention
    uint32_t ssm_conv_kernel       = 4;
    uint32_t ssm_d_state           = 128;  // head_k_dim == head_v_dim == 128
    uint32_t ssm_n_group           = 16;   // n_k_heads
    uint32_t ssm_dt_rank           = 32;   // n_v_heads
    uint32_t ssm_d_inner           = 4096; // 32 * 128

    // Hyper-Connections (GatedResidual)
    uint32_t hc_count              = 4;
    uint32_t hc_low_rank           = 256;
    uint32_t hc_dim() const noexcept { return hc_count * n_embd; } // 8192

    // MoE
    uint32_t n_expert              = 256;
    uint32_t n_expert_used         = 8;
    uint32_t n_ff_exp              = 512;
    uint32_t n_ff_shexp            = 512;

    // Per-layer flags
    std::vector<uint8_t>  is_recurrent;     // size = block_count (41)
    std::vector<uint32_t> compress_ratios;  // size = block_count (41)

    // PLE 40.96 GB BF16 N-gram embedding
    bool     has_ple               = false;
    int32_t  ple_layer             = 1;     // blk.1
    uint32_t ple_ngram_size        = 3;
    uint32_t ple_heads_per_ngram   = 8;
    uint32_t ple_n_heads           = 16;
    uint32_t ple_head_dim          = 128;
    uint32_t ple_conv_kernel       = 4;
    int32_t  ple_eos_token_id      = 248044; // <|endoftext|> (NOT 248046 <|im_end|>!)
    int32_t  ple_image_token_id    = 248056; // <|image_pad|>
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    // Tokenizer IDs
    int32_t  eos_token_id          = 248046; // <|im_end|>
    int32_t  pad_token_id          = 248044; // <|endoftext|>
    bool     add_bos_token         = false;
    bool     add_eos_token         = false;

    uint32_t gdn_conv_channels() const noexcept {
        return 2 * ssm_n_group * ssm_d_state + ssm_dt_rank * ssm_d_state; // 8192
    }
    uint32_t ple_conv_hist() const noexcept {
        return (ple_conv_kernel - 1) * ple_ngram_size; // 9
    }
    uint32_t qsa_n_top_pools() const noexcept {
        return indexer_top_k / indexer_kpool; // 512
    }
    uint32_t qsa_max_selected_tokens() const noexcept {
        return indexer_top_k + (indexer_kpool - 1); // 2051
    }
};

// Descriptor for one tensor located inside a GGUF shard file.
struct TensorDesc {
    std::string name;
    int         shard_idx = 0; // 0 = main shard, 1 = PLE shard
    uint32_t    n_dims    = 0;
    std::array<int64_t, 4> ne = {1, 1, 1, 1};
    GGMLType    type      = GGMLType::F32;
    uint64_t    rel_offset = 0;  // offset from shard data_offset
    uint64_t    abs_offset = 0;  // absolute byte offset in shard file
    uint64_t    nbytes     = 0;  // exact payload bytes

    int64_t nelements() const noexcept {
        return ne[0] * ne[1] * ne[2] * ne[3];
    }
};

// Dual-metric disjoint stage timing structure (enforces Red-Team Gate 3.2 <= 3% closure).
struct StageTimings {
    int64_t prompt_tokens         = 0;
    int64_t cached_tokens         = 0;
    int64_t emitted_tokens        = 0;
    int64_t drafted_tokens        = 0;
    int64_t accepted_draft_tokens = 0;

    // Disjoint additive wall-clock components (ms)
    double e2e_wall_ms            = 0.0;
    double ttft_ms                = 0.0;
    double tokenize_ms            = 0.0;
    double prefill_ms             = 0.0;
    double decode_core_ms         = 0.0;
    double ngram_io_wait_ms       = 0.0; // exposed wait not hidden behind Layer 0
    double ngram_total_io_ms      = 0.0; // telemetry: total async IO time
    double mtp_draft_ms           = 0.0;
    double mtp_verify_rollback_ms = 0.0;
    double sampling_and_detok_ms  = 0.0;

    // Fine-grained per-family accumulators (telemetry, sub-breakdown of prefill/decode)
    double t_hc_ms                = 0.0;
    double t_gdn_ms               = 0.0;
    double t_qsa_indexer_ms       = 0.0;
    double t_qsa_attn_ms          = 0.0;
    double t_ple_compute_ms       = 0.0;
    double t_moe_router_ms        = 0.0;
    double t_moe_gpu_exp_ms       = 0.0;
    double t_moe_cpu_exp_ms       = 0.0;
    double t_moe_shared_ms        = 0.0;
    double t_lm_head_ms           = 0.0;

    // N-gram telemetry (for Gate 4.8 zero-bypass proof)
    uint64_t ngram_lookups        = 0;
    uint64_t ngram_cache_hits     = 0;
    uint64_t ngram_nvme_reads     = 0;
    uint64_t ngram_nvme_bytes     = 0;

    double win_ms() const noexcept {
        const int64_t windows = (emitted_tokens - accepted_draft_tokens) > 0
                                    ? (emitted_tokens - accepted_draft_tokens) : 1;
        return emitted_tokens > 0 ? (decode_core_ms / static_cast<double>(windows)) : 0.0;
    }

    double disjoint_sum_ms() const noexcept {
        return tokenize_ms + prefill_ms + decode_core_ms + ngram_io_wait_ms +
               mtp_draft_ms + mtp_verify_rollback_ms + sampling_and_detok_ms;
    }

    double closure_err_pct() const noexcept {
        if (e2e_wall_ms <= 0.0) return 0.0;
        return std::abs(e2e_wall_ms - disjoint_sum_ms()) / e2e_wall_ms * 100.0;
    }
};

// Runtime options mapped 1:1 from CLI flags (aligned with harness & Gate Protocol).
struct EngineOptions {
    std::string model_path;
    std::string ple_path;
    uint32_t    n_ctx           = 16384;
    int         n_threads       = 14;     // i5-14600KF measured DDR5 peak: 14T (6P+8E) = 65.97 GB/s (hw-scout #18)
    uint32_t    gpu_budget_mib  = 5600;   // safe budget keeping >=1024 MiB VRAM free on 8 GiB 4060
    uint32_t    ram_budget_mib  = 14000;  // safe budget keeping >=3072 MiB RAM free on 32 GiB Tony
    uint32_t    ngram_cache_mib = 512;    // bounded user-space exact BF16 row cache (ZERO OS mmap!)
    bool        mtp_enabled     = false;
    int         mtp_draft_max   = 3;
    bool        use_cuda        = true;
    bool        cpu_only        = false;
    std::string ptx_path;                 // optional override for sidecar qwen4_sm89.ptx/cubin
    std::string kv_nvme_path;             // optional Direct-IO cold KV path for 512K..1M contexts

    // Generation / Harness inspection hooks
    std::string prompt;
    std::string prompt_file;
    std::string tokens_file;
    int         max_tokens      = 64;
    float       temperature     = 0.0f;
    float       top_p           = 0.95f;
    int         top_k           = 20;
    uint64_t    seed            = 42;
    int         n_probs         = 0;      // >0: record top-K logprobs per position (e.g. 64)

    // Oracle / Red-Team anti-cheat hooks
    std::string dump_logits_path;         // write FP32 logits or top-K logprobs JSONL
    std::string dump_layer_spec;          // e.g. "embed,ple_embd,0,1,3,20,39,final"
    std::string dump_layer_dir;
    std::string timing_json_path;

    // Gate 4.8 N-gram canary perturbation hook: "row=<uint64>,bf16=<hex16>" (in-memory overlay only, never mutates file!)
    bool        ngram_canary_enabled = false;
    uint64_t    ngram_canary_row     = 0;
    uint16_t    ngram_canary_bf16    = 0x3F80u; // +1.0f in BF16
    bool        allow_no_ple_counterfactual = false; // Gate 4.8/6: explicit opt-in only; default hard-fails if --ple missing

    // HTTP server mode
    bool        server_mode     = false;
    std::string server_host     = "127.0.0.1";
    int         server_port     = 8080;

    // Phase 2 acceleration & memory-tier flags (strict Red-Team Guardrail defaults!)
    std::string pack_cache_path;          // --pack-cache <path.q4pack>: load/build .q4pack v2 SoA cache
    std::string repack_only_path;         // --repack-only <path.q4pack>: offline repack GGUF -> .q4pack v2 and exit
    std::string prefill_tc      = "fp32"; // --prefill-tc fp32|split_bf16|selective_bf16|bf16 (default fp32!)
    uint32_t    prefill_chunk_c = 2048;   // --prefill-chunk 1024|2048|4096 (default 2048; 4096 for clean desktop)
    bool        cpu_vnni        = false;  // --cpu-vnni (STRICTLY default OFF; failed Gate 4)
    bool        cpu_i16_madd    = false;  // --cpu-i16-madd (exact 16-bit vpmaddwd; default OFF until Gate 4 certified!)
    bool        dynamic_promote = true;   // --dynamic-promote on|off (Wave 6 default ON for <256K ctx; zero-overfit!)
    bool        dynamic_promote_explicit = false;
    bool        enable_ncl4     = true;   // --ncl4 on|off (Wave 4 budget-capped 0-ULP NCL-4 Compact CPU cold experts)
    std::string expert_prior_path;        // --expert-prior <path|none> (explicit opt-in only; default none -> zero overfit!)
    std::string calibrate_prior_path;     // --calibrate-prior <path> (record routing counts and save Q4EP prior)
    uint32_t    mtp_shortlist_k = 0;      // --mtp-shortlist-k <K> (0 = full 248320 vocab)
    bool        use_cuda_graph  = true;   // --cuda-graph on|off (segmented CUDA Graph decode capture)
    uint32_t    kv_t1_mib       = 256;    // --kv-t1-mib: Tier-1 VRAM hot KV block pool MiB
    uint32_t    kv_t2_mib       = 2560;   // --kv-t2-mib: Tier-2 RAM warm KV block pool MiB (clamped to <=13.5 GiB)
    uint32_t    max_slots       = 2;      // --slots: max concurrent sequence slots (1..8)
    uint32_t    prefix_ckpts    = 0;      // --prefix-ckpts: multi-turn GDN+PLE checkpoint ring slots (~63 MiB RAM each; auto=4 in --server)
    bool        prefix_ckpts_explicit = false;
};

// Finite guard (Gate 0.4: never let NaN/Inf pass silently)
inline bool all_finite(const float* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

} // namespace qwen4
