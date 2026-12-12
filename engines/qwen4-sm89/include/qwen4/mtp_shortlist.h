#pragma once
// Phase 2 WP-E: Batched M=K+1 Lossless MTP Verification, 5-Domain Zero-Extra-VRAM
// Dynamic Shortlist with Static Permutation Bijection, and 2-Way / N-Way Continuous-Batching
// Decode Planner (BatchDecodePlan) for qwen4-native.exe.
//
// Mathematical Guarantees (Red-Team Gate 4.9 == 100.00%):
// 1. Dynamic shortlist S_draft = S_freq(K_static) U prompt_unique U recent_generated is used
//    EXCLUSIVELY for blk.40 MTP drafting (0 extra VRAM weight copies!).
// 2. Trunk verification ALWAYS evaluates FULL 248,320-vocab exact FP32 logits (un-permuted
//    via VocabPermutation::packed_to_orig if output.weight is statically permuted).
// 3. Default K_static = 248,320 (full vocab) until Tony 5-domain ABAB ablation proves
//    mean E2E gain >= +8% with zero single-domain regression (>= -1%) per Spec §5.4.
// 4. BatchDecodePlan groups active slots (M=2 concurrent streams or M=K+1 MTP verify) so
//    dense weights (2.425 GB), shared experts, and hot/cold routed experts are read ONCE
//    per batch step while strictly isolating per-slot GDN/QSA/PLE state.

#include "cuda_driver.h"
#include "types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

static constexpr uint32_t MTP_VOCAB_FULL          = 248320u;
static constexpr uint32_t MTP_DEFAULT_SHORTLIST_K = MTP_VOCAB_FULL; // Default 248,320 until 5-domain ablation passes!
static constexpr std::array<uint32_t, 4> MTP_SHORTLIST_K_OPTIONS = {
    16384u, 32768u, 65536u, 248320u
};

bool     is_valid_mtp_shortlist_k(uint32_t k) noexcept;
uint32_t clamp_mtp_shortlist_k(uint32_t k, uint32_t n_vocab) noexcept;

// ============================================================================
// 1. Static Output-Head Vocabulary Permutation Bijection (orig_id <-> packed_row)
//    Places top K_static frequent tokens into contiguous packed rows [0..K_static-1]
//    for 100% coalesced TILE_R=32 SoA drafting with ZERO extra VRAM!
// ============================================================================

class VocabPermutation {
public:
    VocabPermutation() = default;

    // Identity bijection (orig_id == packed_row for all 0..n_vocab-1).
    static VocabPermutation make_identity(uint32_t n_vocab = MTP_VOCAB_FULL);

    // Builds an exact invertible bijection over [0..n_vocab-1] placing the first `k_static`
    // valid unique IDs from `ranked_freq_ids` into packed rows [0..k_static-1] (padded with
    // lowest unused orig_ids if ranked_freq_ids has fewer unique entries), and all remaining
    // tokens in ascending orig_id order into [k_static..n_vocab-1].
    static VocabPermutation build_from_ranked_freq(
        uint32_t n_vocab,
        const std::vector<int32_t>& ranked_freq_ids,
        uint32_t k_static);

    // Zero-dependency binary serialization ("Q4VP" v1) for offline 5-domain frequency table.
    bool save_to_file(const std::string& path, std::string& err) const;
    static bool load_from_file(const std::string& path,
                               uint32_t expected_vocab,
                               uint32_t override_k_static,
                               VocabPermutation& out,
                               std::string& err);

    // Exhaustive O(n_vocab) bijection check (orig_id <-> packed_row 100% invertible).
    bool verify_bijection(std::string& err) const;

    uint32_t n_vocab() const noexcept { return n_vocab_; }
    uint32_t k_static_prefix() const noexcept { return k_static_prefix_; }
    bool     is_identity() const noexcept { return is_identity_; }

    int32_t to_packed_row(int32_t orig_id) const noexcept {
        if (orig_id < 0 || static_cast<uint32_t>(orig_id) >= n_vocab_) return -1;
        return orig_to_packed_[static_cast<size_t>(orig_id)];
    }
    int32_t to_orig_id(int32_t packed_row) const noexcept {
        if (packed_row < 0 || static_cast<uint32_t>(packed_row) >= n_vocab_) return -1;
        return packed_to_orig_[static_cast<size_t>(packed_row)];
    }

    const std::vector<int32_t>& orig_to_packed() const noexcept { return orig_to_packed_; }
    const std::vector<int32_t>& packed_to_orig() const noexcept { return packed_to_orig_; }

    // Un-permutes full-vocab trunk logits from packed row order back to canonical orig_id order.
    // Trunk verification ALWAYS runs full 248,320 logits and calls this when !is_identity().
    void remap_packed_logits_to_orig(const float* packed_logits, float* orig_logits) const noexcept;

private:
    uint32_t             n_vocab_         = 0;
    uint32_t             k_static_prefix_ = 0;
    bool                 is_identity_     = true;
    std::vector<int32_t> orig_to_packed_; // [n_vocab]
    std::vector<int32_t> packed_to_orig_; // [n_vocab]
};

// ============================================================================
// 2. Zero-Extra-VRAM Dynamic MTP Draft Shortlist
//    S_draft = S_freq(K_static) U prompt_unique U recent_generated
// ============================================================================

struct MtpShortlistStats {
    uint32_t n_vocab              = 0;
    uint32_t k_static             = 0;
    uint32_t contiguous_prefix    = 0; // Coalesced VRAM prefix [0..contiguous_prefix-1]
    uint32_t sparse_tail_count    = 0; // Dynamic prompt/recent tokens outside S_freq
    uint32_t effective_vocab      = 0; // contiguous_prefix + sparse_tail_count
    double   lm_head_read_ratio   = 1.0; // effective_vocab / n_vocab
    uint64_t extra_vram_weight_b  = 0; // Strictly 0 bytes!
    uint64_t index_vram_bytes     = 0; // Tiny int32 index buffer (< 1 MiB)
};

class MtpDynamicShortlist {
public:
    MtpDynamicShortlist() = default;
    ~MtpDynamicShortlist();

    MtpDynamicShortlist(const MtpDynamicShortlist&) = delete;
    MtpDynamicShortlist& operator=(const MtpDynamicShortlist&) = delete;

    // Configures shortlist with permutation & K_static (default 248,320 = full vocab).
    // When `use_static_permuted_weights == true`, rows [0..k_static-1] are contiguous in
    // output.weight; when false, all active shortlist rows are addressed sparsely (0 extra VRAM).
    bool init(const VocabPermutation& perm,
              uint32_t k_static,
              bool use_static_permuted_weights,
              uint32_t max_dynamic_tail = 16384u,
              std::string& err = dummy_err());

    void release_gpu();

    // Resets dynamic tail for a new request and ingests unique prompt tokens in O(L).
    void begin_request(const std::vector<int32_t>& prompt_tokens);

    // O(1) incremental append when a newly emitted token falls outside S_draft.
    bool add_dynamic_token(int32_t orig_token_id);
    // Batch append for M=K+1 (e.g. dmax=3 -> up to 4 emitted tokens/round); returns newly added count.
    uint32_t add_dynamic_tokens(const std::vector<int32_t>& orig_token_ids);

    // Membership test in O(1) (for coverage telemetry P(true_draft_top1 in S_draft)).
    bool contains_orig_id(int32_t orig_token_id) const noexcept;

    bool     is_full_vocab() const noexcept { return full_vocab_mode_; }
    uint32_t effective_vocab() const noexcept { return static_cast<uint32_t>(shortlist_orig_ids_.size()); }
    uint32_t contiguous_prefix_len() const noexcept { return contiguous_prefix_len_; }
    uint32_t k_static() const noexcept { return k_static_; }
    uint32_t n_vocab() const noexcept { return perm_.n_vocab(); }

    const VocabPermutation&     permutation() const noexcept { return perm_; }
    const std::vector<int32_t>& tail_packed_rows() const noexcept { return tail_packed_rows_; }
    const std::vector<int32_t>& shortlist_orig_ids() const noexcept { return shortlist_orig_ids_; }
    const std::vector<int32_t>& shortlist_packed_rows() const noexcept { return shortlist_packed_rows_; }

    MtpShortlistStats stats() const noexcept;

    // Maps shortlist logit index s in [0..V_eff-1] back to canonical orig token ID.
    int32_t shortlist_index_to_orig_id(uint32_t s_idx) const noexcept {
        return (s_idx < shortlist_orig_ids_.size()) ? shortlist_orig_ids_[s_idx] : -1;
    }

    // Deterministic argmax over shortlist_logits[0..V_eff-1] returning canonical orig token ID.
    // Tie-breaks by smaller canonical orig_id so it matches full-vocab argmax identically
    // whenever true full-vocab argmax belongs to S_draft!
    int32_t argmax_to_orig_id(const float* shortlist_logits, float* best_logit_out = nullptr) const noexcept;

    // Exact FP32 CPU evaluation of shortlist draft logits (used for offline tests & CPU-only mode).
    // Set `is_soa = true` when W_output_weight is in .q4pack v2 TILE_R=32 SoA format (BUG-P2-4).
    void compute_draft_logits_cpu(GGMLType w_type,
                                  const void* W_output_weight,
                                  const float* x_2048,
                                  int64_t K,
                                  std::vector<float>& shortlist_logits_out,
                                  int n_threads = 1,
                                  bool is_soa = false) const;

    // Zero-extra-VRAM GPU draft LM-head launch using qwen4_sm89_bf16tc.cu shortlist kernels (BUG-P2-4):
    //   - full_vocab_mode && is_soa:
    //       WDDM 2-slice (M==1) / 4-slice (M>=2) q4_q6_k_sliced_soa_f32 [0..n_vocab-1] (arbitrary M>=1)
    //   - full_vocab_mode && !is_soa:
    //       AoS cuda.launch_matmul(GGMLType::Q6_K, ...)
    //   - !full_vocab_mode && is_soa && use_static_permuted_weights:
    //       q4_q6_k_shortlist_prefix_soa_f32 [0..K_static-1] (arbitrary M>=1) +
    //       q4_q6_k_shortlist_tail_soa_f32   [K_static..V_eff-1]
    //   - !full_vocab_mode && is_soa && !use_static_permuted_weights:
    //       q4_q6_k_shortlist_tail_soa_f32   [0..V_eff-1] over canonical SoA rows (NEVER AoS!)
    //   - !full_vocab_mode && !is_soa:
    //       q4_q6_k_shortlist_sparse_aos_f32 [0..V_eff-1]
    bool launch_draft_logits_gpu(CudaRuntime& cuda,
                                 CUdeviceptr_t d_output_weight,
                                 bool is_soa,
                                 CUdeviceptr_t d_x,
                                 CUdeviceptr_t d_logits_shortlist,
                                 int32_t K, int32_t M,
                                 CUstream_t stream,
                                 std::string& err);

private:
    static std::string& dummy_err() {
        static thread_local std::string s;
        return s;
    }
    void rebuild_active_lists();

    VocabPermutation     perm_;
    uint32_t             k_static_                    = MTP_DEFAULT_SHORTLIST_K;
    uint32_t             contiguous_prefix_len_       = 0;
    uint32_t             max_dynamic_tail_            = 16384u;
    bool                 use_static_permuted_weights_ = true;
    bool                 full_vocab_mode_             = true;

    // Flat O(1) membership bitmap [n_vocab] (248 KiB RAM)
    std::vector<uint8_t> in_shortlist_;
    // Dynamic tail packed rows (outside [0..contiguous_prefix_len-1])
    std::vector<int32_t> tail_packed_rows_;
    // Full active index vectors (size == V_eff): [prefix | sorted tail]
    std::vector<int32_t> shortlist_packed_rows_;
    std::vector<int32_t> shortlist_orig_ids_;

    // Tiny GPU index buffer for sparse tail / AoS rows (NEVER weight copies!)
    CudaRuntime*         gpu_owner_         = nullptr;
    CUdeviceptr_t        d_row_indices_     = 0;
    size_t               d_row_indices_cap_ = 0;
    bool                 gpu_indices_dirty_ = true;
};

// ============================================================================
// 3. 5-Domain MTP Shortlist Ablation Decision Protocol (Spec §5.4)
// ============================================================================

struct MtpDomainMetrics {
    std::string domain;             // code | math | zh_long | multi_turn | tool_json
    double      coverage_rate       = 1.0; // P(true_draft_top1 in S_draft)
    double      alpha_accept        = 0.0; // Accepted draft fraction
    double      baseline_alpha      = 0.0; // Full-248K baseline alpha
    double      expected_len        = 1.0; // E[L] tokens per verify window
    double      draft_ms            = 0.0;
    double      verify_ms           = 0.0;
    double      core_tok_s          = 0.0;
    double      e2e_tok_s           = 0.0;
    double      baseline_e2e_tok_s  = 0.0;
    bool        gate49_exact_match  = false; // Greedy MTP-ON == MTP-OFF 100.00%
};

struct MtpAblationCandidate {
    uint32_t                      k_static = MTP_VOCAB_FULL;
    uint32_t                      n_max    = 3;
    std::vector<MtpDomainMetrics> domains;
};

struct MtpAblationDecision {
    uint32_t    selected_k_static     = MTP_VOCAB_FULL;
    uint32_t    selected_n_max        = 3;
    double      mean_e2e_gain_pct     = 0.0;
    double      worst_domain_gain_pct = 0.0;
    bool        promoted_shortlist    = false; // true iff selected_k_static < 248320
    std::string rationale;
};

// Evaluates candidates strictly enforcing Spec §5.4:
//   - Gate 4.9 exact match MUST hold on 100% of domains;
//   - Mean E2E speedup >= +8.0% AND worst single-domain E2E delta >= -1.0%;
//   - Otherwise stays at / falls back to 248,320 full vocab.
MtpAblationDecision evaluate_mtp_shortlist_ablation(
    const std::vector<MtpAblationCandidate>& candidates);

// ============================================================================
// 4. Batched M = K + 1 Lossless MTP Verification (100.00% Full-248K Equivalence)
// ============================================================================

struct MtpVerifyOutcome {
    uint32_t             n_accepted        = 1;     // Trunk positions committed (1 .. K+1)
    uint32_t             accepted_drafts   = 0;     // Accepted draft count (0 .. K)
    std::vector<int32_t> emitted_tokens;            // Verified emitted tokens (size 1 .. K+1)
    int32_t              next_input_token  = -1;    // Token feeding next draft/decode step
    bool                 hit_eos           = false;
    uint32_t             new_seq_pos       = 0;     // verify_start_pos + n_accepted
    uint32_t             mtp_kv_trunc_len  = 0;     // verify_start_pos + 1 before accepted-h replay
};

// Exact lossless greedy verification over FULL n_vocab (248,320) trunk logits for M = 1 + K tokens.
// `trunk_logits_batch` has shape [1 + K, n_vocab] in canonical orig_id order (NEVER shortlist!).
// Guarantee: emitted sequence is 100.00% bit-for-bit identical to MTP-OFF (Gate 4.9 == 100.00%).
MtpVerifyOutcome verify_mtp_batch_greedy(
    const float* trunk_logits_batch,
    uint32_t n_vocab,
    const std::vector<int32_t>& draft_tokens,
    uint32_t verify_start_pos,
    int32_t eos_token_id,
    int32_t ple_eos_token_id,
    uint32_t max_emit_remaining);

// Exact lossless stochastic speculative verification (Leviathan et al. rejection sampling)
// over FULL n_vocab trunk distribution p_trunk vs draft distribution q_draft (zero outside S_draft).
MtpVerifyOutcome verify_mtp_batch_stochastic(
    const float* trunk_logits_batch,    // [1 + K, n_vocab] full trunk logits
    const float* draft_probs_at_tokens, // [K] q_draft(draft_tokens[j]) in (0, 1]
    const float* draft_full_probs_opt,  // optional [K, n_vocab] full q_draft for exact residual (nullable -> pure p_trunk fallback on reject)
    uint32_t n_vocab,
    const std::vector<int32_t>& draft_tokens,
    uint32_t verify_start_pos,
    float temperature,
    int32_t eos_token_id,
    int32_t ple_eos_token_id,
    uint32_t max_emit_remaining,
    uint64_t& rng_state);

// ============================================================================
// 5. 2-Way (and N-Way) Continuous-Batching Decode Planner (BatchDecodePlan)
//    Groups active slots (M=2 concurrent streams or M=K+1 MTP verify) so dense
//    weights (2.425 GB), shared experts, and hot/cold routed experts are read
//    ONCE per batch step with strict per-slot state isolation!
// ============================================================================

enum class SlotState : uint8_t {
    FREE       = 0,
    PREFILLING = 1,
    DECODING   = 2,
    FINISHED   = 3,
};

struct SequenceSlot {
    int32_t   slot_id           = -1;
    uint64_t  request_id        = 0;
    SlotState state             = SlotState::FREE;

    // Strictly isolated per-slot state handles (NEVER aliased between active slots!)
    uint32_t  gdn_state_slot    = 0;
    uint32_t  kv_block_table_id = 0;
    uint32_t  ple_conv_slot     = 0;

    // Isolated sequence position & PLE predecessor window
    uint32_t  seq_pos           = 0;
    int32_t   last_token        = -1;
    int32_t   prev1_token       = -1;
    int32_t   prev2_token       = -1;
    uint32_t  emitted_tokens    = 0;
    uint32_t  max_tokens        = 0;
    uint32_t  max_ctx           = 32768;

    // Optional per-slot MTP speculative drafts for batched verify
    bool                 mtp_enabled = false;
    uint32_t             mtp_draft_k = 0;
    std::vector<int32_t> pending_drafts;
};

struct BatchTokenEntry {
    uint32_t batch_row            = 0;  // 0 .. M_total - 1
    int32_t  slot_id              = -1;
    uint64_t request_id           = 0;
    int32_t  token_id             = -1;
    uint32_t seq_pos              = 0;  // This slot's exact sequence position
    int32_t  prev1_token          = -1; // Strictly from THIS slot's history
    int32_t  prev2_token          = -1; // Strictly from THIS slot's history
    uint32_t gdn_state_slot       = 0;
    uint32_t kv_block_table_id    = 0;
    uint32_t ple_conv_slot        = 0;
    bool     is_speculative_draft = false;
    uint32_t draft_index_in_slot  = 0;  // 0 = committed anchor token; 1..K = draft tokens
};

struct BatchSlotSlice {
    int32_t  slot_id         = -1;
    uint64_t request_id      = 0;
    uint32_t batch_row_begin = 0;
    uint32_t batch_row_count = 0; // 1 (MTP-OFF) or 1+K (MTP-ON)
    uint32_t start_seq_pos   = 0;
};

struct BatchExpertDedupStats {
    uint32_t raw_expert_reads          = 0; // M_total * k_used
    uint32_t unique_experts_read       = 0; // Unique expert IDs read ONCE for the whole batch!
    double   dedup_bandwidth_saving_pct = 0.0;
};

struct BatchDecodePlan {
    uint32_t                     step_id                      = 0;
    uint32_t                     total_batch_tokens           = 0; // M_total in [0..max_batch_m]
    uint32_t                     active_slot_count            = 0;
    uint32_t                     dense_weight_reads_per_step  = 1; // Always 1 (shared across all M_total!)
    uint32_t                     lm_head_wddm_slices          = 2; // 2 for M==1, 4 for M>=2 (Spec §1.5!)
    bool                         uses_speculative_verify      = false;
    std::vector<BatchSlotSlice>  slot_slices;
    std::vector<BatchTokenEntry> tokens;
};

// Computes routed-expert deduplication across all M_total tokens in a batched decode step.
// Experts shared across concurrent streams (or K+1 draft tokens) are loaded ONCE!
BatchExpertDedupStats analyze_batch_expert_dedup(
    const int32_t* top_ids, // [M_total * k_used]
    uint32_t m_total,
    uint32_t k_used,
    uint32_t n_expert);

// Strict invariant verifier (used by unit tests & Gate 0 self-checks):
// Confirms zero cross-slot state aliasing, exact per-slot position/PLE continuity,
// WDDM anti-preemption slice count, and bounded M_total <= max_batch_m.
bool verify_batch_plan_slot_isolation(
    const BatchDecodePlan& plan,
    uint32_t max_batch_m,
    std::string& err);

class ContinuousBatchScheduler {
public:
    static constexpr uint32_t MAX_BATCH_M_HARD = 8u; // Matches HetDoorbellBlock x_in[8][2048] (Spec §3.2)

    ContinuousBatchScheduler(uint32_t max_slots = 2u, uint32_t max_batch_m = 8u);

    // Allocates an isolated slot for a new incoming request. Returns slot_id >= 0, or -1 if full.
    int32_t admit_request(uint64_t request_id,
                          const std::vector<int32_t>& prompt_tokens,
                          int32_t first_generated_token,
                          uint32_t max_tokens,
                          uint32_t max_ctx,
                          bool mtp_enabled,
                          uint32_t mtp_draft_k,
                          std::string& err);

    // Stages K draft tokens for a decoding slot prior to calling build_decode_plan().
    bool set_slot_drafts(int32_t slot_id, const std::vector<int32_t>& drafts, std::string& err);

    // Builds a single batched decode plan across all active DECODING slots so dense weights
    // (2.425 GB), shared experts, and hot/cold routed experts are read ONCE for all M_total tokens!
    BatchDecodePlan build_decode_plan();

    // Commits verified emitted tokens for one slot (advancing ONLY that slot's seq_pos,
    // PLE prev1/prev2 history, and emitted counter without touching any other slot!).
    bool commit_slot_step(int32_t slot_id,
                          const std::vector<int32_t>& emitted_tokens,
                          bool hit_eos,
                          std::string& err);

    // Releases a finished or cancelled slot cleanly without perturbing sibling slots.
    bool release_slot(int32_t slot_id);

    uint32_t max_slots() const noexcept { return max_slots_; }
    uint32_t max_batch_m() const noexcept { return max_batch_m_; }
    uint32_t active_slots() const noexcept;
    const SequenceSlot* get_slot(int32_t slot_id) const noexcept;

private:
    uint32_t                  max_slots_   = 2u;
    uint32_t                  max_batch_m_ = 8u;
    uint32_t                  step_seq_    = 0;
    std::vector<SequenceSlot> slots_;
};

} // namespace qwen4
