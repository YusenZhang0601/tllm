#pragma once
// Exact hybrid state manager for Qwen4-35B-A3B:
// 1) 30-layer GDN fixed recurrent state (62.81 MiB F32) + Layer-1 PLE dilated conv state (288 KiB F32)
//    + exact 0-ULP rs_replay speculative rollback (Phase 1 snapshots committed state once per verify window
//      and replays accepted prefix; Phase 2 elides snapshot copy on accept-all / GPU double-buffered state).
// 2) 8.0x lossless QSA Indexer pooled-key cache (640 MiB @ 1M FP16 vs llama.cpp's 5.00 GiB!).
// 3) 8 KiB block-aligned exact FP16 KV cache (4 tokens = 8,192 B = 2x 4KB NVMe sectors):
//    - RAM-resident up to ram_kv_budget_mib (covers <=256K 100% in RAM)
//    - Seamless Tier-3 Direct-IO NVMe cold-block spillover for 512K..1M exact zero-loss context!

#include "types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

static constexpr uint32_t QSA_BLOCK_TOKENS = 4;
// 4 tokens * 2 kv_heads * 256 head_dim * 2 bytes * 2 (K+V) = 8,192 bytes = 2 NVMe 4KB sectors!
static constexpr size_t   QSA_BLOCK_BYTES_FP16 = 8192;

// Snapshot of speculative pending tokens for exact GDN + PLE rollback (rs_replay)
struct GdnPendingStep {
    std::vector<float> k;    // [16 * 128]
    std::vector<float> v;    // [32 * 128]
    std::vector<float> g;    // [32]
    std::vector<float> beta; // [32]
    std::vector<float> conv_in; // [8192]
};

struct GdnLayerState {
    std::vector<float> S;          // [32, 128, 128] F32 (2.00 MiB)
    std::vector<float> conv_hist;  // [3, 8192] F32 (96 KiB) — oldest-first: [t-3, t-2, t-1]

    // Exact rs_replay rollback state (for MTP verification of up to K+1 tokens)
    std::vector<float> committed_S;
    std::vector<float> committed_conv_hist;
    std::vector<GdnPendingStep> pending_steps;
};

struct PleConvState {
    std::vector<float> hist; // [9, 8192] F32 (288 KiB) — oldest-first
    std::vector<float> committed_hist;
    std::vector<std::vector<float>> pending_inputs; // each [8192]
};

// Per-QSA-layer 8.0x lossless Indexer + 8 KiB block-aligned FP16 KV store
struct QsaLayerCache {
    uint32_t layer_idx  = 0;
    uint32_t max_tokens = 0;
    uint32_t max_blocks = 0;
    uint32_t n_tokens   = 0; // current sequence length

    // 8.0x lossless Indexer cache:
    // ONLY pooled keys [max_blocks, 128] FP16 (64 MiB/layer at 1M!) + tiny tail raw keys [4, 128] F32
    std::vector<uint16_t> pooled_keys_f16; // [max_blocks * 128]
    std::vector<int32_t>  pool_first_pos;  // [max_blocks] pos of first token in block
    std::vector<float>    tail_raw_k;      // [4 * 128] F32 for current incomplete 0..3 tail
    uint32_t              tail_count = 0;

    // Small raw-key ring for exact rollback of last <=32 tokens (supports mtp_draft_max <= 16 + 4-tok tail safely)
    static constexpr uint32_t ROLLBACK_RING = 32;
    std::vector<float>    recent_raw_k;    // [ROLLBACK_RING * 128] F32

    // Exact FP16 KV blocks (each block = 8,192 B = K[4,2,256] FP16 + V[4,2,256] FP16):
    // Mode 1 (in-RAM): kv_blocks_ram holds all max_blocks * 4096 uint16_t.
    // Mode 2 (tiered NVMe cold spill for 512K..1M): ram_slot_pool holds bounded warm blocks,
    //   cold blocks spilled/fetched via 8 KiB sector-aligned file I/O.
    bool                  tiered_nvme = false;
    uint32_t              ram_capacity_blocks = 0;
    std::vector<uint16_t> kv_blocks_ram; // [ram_capacity_blocks * 4096]
    // Block residency table when tiered_nvme == true: block_id -> ram_slot (-1 if on NVMe)
    std::vector<int32_t>  block_to_ram_slot;
    std::vector<int32_t>  ram_slot_to_block;
    std::vector<uint8_t>  ram_slot_dirty;
    uint32_t              evict_clock = 0;

    // Backing file offset for this layer's blocks (when tiered_nvme == true)
    uint64_t              nvme_layer_offset = 0;
};

class HybridStateCache {
public:
    HybridStateCache() = default;
    ~HybridStateCache();

    bool init(const Qwen4Config& cfg, uint32_t max_ctx, bool enable_mtp,
              uint32_t kv_ram_budget_mib, const std::string& kv_nvme_path, std::string& err);

    void reset();

    // Token history for exact PLE predecessor lookup [t[p-1], t[p-2]]
    void push_token_history(int32_t tok) { token_history_.push_back(tok); }
    int32_t prev_token(size_t steps_back) const noexcept {
        if (steps_back == 0 || steps_back > token_history_.size()) return -1;
        return token_history_[token_history_.size() - steps_back];
    }
    const std::vector<int32_t>& token_history() const noexcept { return token_history_; }
    size_t seq_len() const noexcept { return token_history_.size(); }

    // GDN / PLE accessors
    GdnLayerState& gdn(uint32_t il) { return gdn_states_[gdn_slot_map_[il]]; }
    PleConvState&  ple_conv() { return ple_conv_state_; }

    // QSA layer accessors (supports il in trunk QSA layers AND il == 40 MTP layer)
    QsaLayerCache& qsa(uint32_t il) { return qsa_caches_[qsa_slot_map_[il]]; }
    bool has_qsa(uint32_t il) const noexcept {
        return il < qsa_slot_map_.size() && qsa_slot_map_[il] >= 0;
    }

    // Write K[2,256] + V[2,256] (FP32 -> FP16) into QSA layer at sequence position pos
    bool write_kv(uint32_t il, uint32_t pos, const float* k_f32, const float* v_f32, std::string& err);

    // Fetch exact FP16 K[512] and V[512] for token index `tok_idx` in QSA layer (handling Tier-3 NVMe if needed)
    bool read_kv_f32(uint32_t il, uint32_t tok_idx, float* k_f32, float* v_f32, std::string& err);

    // Append raw indexer key [128] at sequence position pos; when a 4-token block completes,
    // computes exact mean -> RMSNorm(idx_k_norm) -> IMRoPE(first_pos) and stores FP16 pooled key!
    void append_indexer_k(uint32_t il, uint32_t pos, const float* k_raw_128,
                          const float* idx_k_norm_128, const Qwen4Config& cfg);

    // Speculative MTP rollback:
    //   begin_speculative(): snapshots committed GDN/PLE state before verifying B = K+1 tokens
    //   commit_speculative(n_accepted): replays exact accepted prefix (0 ULP), truncates QSA KV/Indexer & token_history
    void begin_speculative();
    void commit_speculative(uint32_t n_accepted, uint32_t new_seq_len);

    // Truncate MTP's own blk.40 QSA KV/Indexer cache back to `new_len`
    void truncate_qsa(uint32_t il, uint32_t new_len);

    uint64_t nvme_kv_reads() const noexcept { return nvme_kv_reads_; }
    uint64_t nvme_kv_writes() const noexcept { return nvme_kv_writes_; }

private:
    bool ensure_block_in_ram(QsaLayerCache& qc, uint32_t blk_id, bool load_from_disk, std::string& err);
    bool nvme_write_block(uint64_t abs_off, const uint16_t* data4096, std::string& err);
    bool nvme_read_block(uint64_t abs_off, uint16_t* data4096, std::string& err);

    Qwen4Config cfg_{};
    uint32_t max_ctx_ = 0;
    std::vector<int32_t> token_history_;

    std::vector<int32_t>       gdn_slot_map_; // layer_idx -> index into gdn_states_
    std::vector<GdnLayerState> gdn_states_;
    PleConvState               ple_conv_state_;

    std::vector<int32_t>       qsa_slot_map_; // layer_idx -> index into qsa_caches_
    std::vector<QsaLayerCache> qsa_caches_;

    // Backing file for Tier-3 NVMe cold KV blocks (512K..1M)
    void*    win_kv_handle_ = nullptr;
    [[maybe_unused]] int posix_kv_fd_ = -1;
    uint8_t* kv_io_buf_     = nullptr; // 8 KiB 4KB-aligned bounce buffer
    uint64_t nvme_kv_reads_  = 0;
    uint64_t nvme_kv_writes_ = 0;
};

} // namespace qwen4
