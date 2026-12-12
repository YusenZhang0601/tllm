#include "qwen4/kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace qwen4 {

namespace {

inline void apply_text_imrope_64(float* x, int32_t pos, uint32_t n_rot, float freq_base) noexcept {
    // For text tokens (p_t == p_h == p_w == pos), IMRoPE collapses bit-identically
    // to standard NeoX partial RoPE on pairs (i, i + n_rot/2) for i in [0, n_rot/2).
    // Dims [n_rot .. head_dim-1] are untouched!
    const uint32_t half = n_rot / 2;
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    float inv_freq = 1.0f;
    for (uint32_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(pos) * inv_freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i]        = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        inv_freq *= theta_scale;
    }
}

inline void rms_norm_1d(float* x, const float* w, uint32_t n, float eps) noexcept {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (uint32_t i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
}

uint8_t* alloc_aligned_8k() {
#ifdef _WIN32
    return static_cast<uint8_t*>(_aligned_malloc(QSA_BLOCK_BYTES_FP16, 4096));
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, QSA_BLOCK_BYTES_FP16) != 0) return nullptr;
    return static_cast<uint8_t*>(p);
#endif
}

void free_aligned_8k(uint8_t* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

HybridStateCache::~HybridStateCache() {
#ifdef _WIN32
    if (win_kv_handle_) {
        CloseHandle(static_cast<HANDLE>(win_kv_handle_));
        win_kv_handle_ = nullptr;
    }
#else
    if (posix_kv_fd_ >= 0) {
        ::close(posix_kv_fd_);
        posix_kv_fd_ = -1;
    }
#endif
    free_aligned_8k(kv_io_buf_);
    kv_io_buf_ = nullptr;
}

bool HybridStateCache::init(const Qwen4Config& cfg, uint32_t max_ctx, bool enable_mtp,
                            uint32_t kv_ram_budget_mib, const std::string& kv_nvme_path, std::string& err) {
    cfg_     = cfg;
    max_ctx_ = max_ctx;

    const uint32_t total_layers = enable_mtp ? cfg.block_count : cfg.n_layer();
    gdn_slot_map_.assign(cfg.block_count, -1);
    qsa_slot_map_.assign(cfg.block_count, -1);
    gdn_states_.clear();
    qsa_caches_.clear();

    uint32_t n_qsa_layers = 0;
    for (uint32_t il = 0; il < total_layers; ++il) {
        if (il < cfg.is_recurrent.size() && cfg.is_recurrent[il]) {
            gdn_slot_map_[il] = static_cast<int32_t>(gdn_states_.size());
            GdnLayerState st;
            st.S.assign(static_cast<size_t>(cfg.ssm_dt_rank) * cfg.ssm_d_state * cfg.ssm_d_state, 0.0f);
            st.conv_hist.assign(static_cast<size_t>(cfg.ssm_conv_kernel - 1) * cfg.gdn_conv_channels(), 0.0f);
            gdn_states_.push_back(std::move(st));
        } else {
            ++n_qsa_layers;
        }
    }

    // Layer-1 PLE dilated causal conv history: (4-1)*3 * 8192 F32 = 288 KiB
    ple_conv_state_.hist.assign(static_cast<size_t>(cfg.ple_conv_hist()) * cfg.hc_dim(), 0.0f);

    // Calculate QSA block budget across all active QSA layers (10 trunk or 11 with MTP)
    const uint32_t max_blocks = (max_ctx + QSA_BLOCK_TOKENS - 1) / QSA_BLOCK_TOKENS;
    const uint64_t full_kv_bytes = static_cast<uint64_t>(n_qsa_layers) * max_blocks * QSA_BLOCK_BYTES_FP16;
    const uint64_t ram_budget_bytes = static_cast<uint64_t>(kv_ram_budget_mib) * 1024ULL * 1024ULL;
    const bool need_tier3 = (full_kv_bytes > ram_budget_bytes) && !kv_nvme_path.empty();

    uint32_t ram_blocks_per_layer = max_blocks;
    if (need_tier3) {
        const uint64_t per_layer_ram = ram_budget_bytes / std::max<uint32_t>(1, n_qsa_layers);
        ram_blocks_per_layer = static_cast<uint32_t>(std::max<uint64_t>(8ULL, per_layer_ram / QSA_BLOCK_BYTES_FP16));
        ram_blocks_per_layer = std::min(ram_blocks_per_layer, max_blocks);
        kv_io_buf_ = alloc_aligned_8k();
        if (!kv_io_buf_) { err = "Failed to allocate 8KB aligned KV Direct-IO buffer"; return false; }

#ifdef _WIN32
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, kv_nvme_path.c_str(), -1, nullptr, 0);
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, kv_nvme_path.c_str(), -1, wpath.data(), wlen);
        HANDLE h = CreateFileW(
            wpath.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
            CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "Failed to create Tier-3 NVMe KV spill file: " + kv_nvme_path;
            return false;
        }
        win_kv_handle_ = h;
#else
        posix_kv_fd_ = ::open(kv_nvme_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (posix_kv_fd_ < 0) {
            err = "Failed to create Tier-3 NVMe KV spill file: " + kv_nvme_path;
            return false;
        }
#endif
    }

    uint64_t layer_file_off = 0;
    for (uint32_t il = 0; il < total_layers; ++il) {
        if (il < cfg.is_recurrent.size() && cfg.is_recurrent[il]) continue;
        qsa_slot_map_[il] = static_cast<int32_t>(qsa_caches_.size());
        QsaLayerCache qc;
        qc.layer_idx  = il;
        qc.max_tokens = max_ctx;
        qc.max_blocks = max_blocks;
        qc.pooled_keys_f16.assign(static_cast<size_t>(max_blocks) * cfg.indexer_head_dim, 0);
        qc.pool_first_pos.assign(max_blocks, 0);
        qc.tail_raw_k.assign(QSA_BLOCK_TOKENS * cfg.indexer_head_dim, 0.0f);
        qc.recent_raw_k.assign(QsaLayerCache::ROLLBACK_RING * cfg.indexer_head_dim, 0.0f);

        qc.tiered_nvme = need_tier3;
        qc.ram_capacity_blocks = ram_blocks_per_layer;
        qc.kv_blocks_ram.assign(static_cast<size_t>(ram_blocks_per_layer) * (QSA_BLOCK_BYTES_FP16 / 2), 0);
        if (need_tier3) {
            qc.block_to_ram_slot.assign(max_blocks, -1);
            qc.ram_slot_to_block.assign(ram_blocks_per_layer, -1);
            qc.ram_slot_dirty.assign(ram_blocks_per_layer, 0);
            qc.nvme_layer_offset = layer_file_off;
            layer_file_off += static_cast<uint64_t>(max_blocks) * QSA_BLOCK_BYTES_FP16;
        }
        qsa_caches_.push_back(std::move(qc));
    }

    token_history_.reserve(std::min<uint32_t>(max_ctx, 65536));
    return true;
}

void HybridStateCache::reset() {
    token_history_.clear();
    for (auto& g : gdn_states_) {
        std::fill(g.S.begin(), g.S.end(), 0.0f);
        std::fill(g.conv_hist.begin(), g.conv_hist.end(), 0.0f);
        g.pending_steps.clear();
    }
    std::fill(ple_conv_state_.hist.begin(), ple_conv_state_.hist.end(), 0.0f);
    ple_conv_state_.pending_inputs.clear();
    for (auto& q : qsa_caches_) {
        q.n_tokens = 0;
        q.tail_count = 0;
        if (q.tiered_nvme) {
            std::fill(q.block_to_ram_slot.begin(), q.block_to_ram_slot.end(), -1);
            std::fill(q.ram_slot_to_block.begin(), q.ram_slot_to_block.end(), -1);
            std::fill(q.ram_slot_dirty.begin(), q.ram_slot_dirty.end(), 0);
        }
    }
}

bool HybridStateCache::nvme_write_block(uint64_t abs_off, const uint16_t* data4096, std::string& err) {
    std::memcpy(kv_io_buf_, data4096, QSA_BLOCK_BYTES_FP16);
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset     = static_cast<DWORD>(abs_off & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(abs_off >> 32);
    DWORD written = 0;
    if (!WriteFile(static_cast<HANDLE>(win_kv_handle_), kv_io_buf_, QSA_BLOCK_BYTES_FP16, &written, &ov) ||
        written != QSA_BLOCK_BYTES_FP16) {
        err = "Tier-3 NVMe KV WriteFile failed";
        return false;
    }
#else
    const ssize_t w = ::pwrite(posix_kv_fd_, kv_io_buf_, QSA_BLOCK_BYTES_FP16, static_cast<off_t>(abs_off));
    if (w != static_cast<ssize_t>(QSA_BLOCK_BYTES_FP16)) {
        err = "Tier-3 NVMe KV pwrite failed";
        return false;
    }
#endif
    nvme_kv_writes_ += 1;
    return true;
}

bool HybridStateCache::nvme_read_block(uint64_t abs_off, uint16_t* data4096, std::string& err) {
#ifdef _WIN32
    OVERLAPPED ov{};
    ov.Offset     = static_cast<DWORD>(abs_off & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(abs_off >> 32);
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(win_kv_handle_), kv_io_buf_, QSA_BLOCK_BYTES_FP16, &got, &ov) ||
        got != QSA_BLOCK_BYTES_FP16) {
        err = "Tier-3 NVMe KV ReadFile failed";
        return false;
    }
#else
    const ssize_t r = ::pread(posix_kv_fd_, kv_io_buf_, QSA_BLOCK_BYTES_FP16, static_cast<off_t>(abs_off));
    if (r != static_cast<ssize_t>(QSA_BLOCK_BYTES_FP16)) {
        err = "Tier-3 NVMe KV pread failed";
        return false;
    }
#endif
    std::memcpy(data4096, kv_io_buf_, QSA_BLOCK_BYTES_FP16);
    nvme_kv_reads_ += 1;
    return true;
}

bool HybridStateCache::ensure_block_in_ram(QsaLayerCache& qc, uint32_t blk_id, bool load_from_disk, std::string& err) {
    if (!qc.tiered_nvme) return true;
    if (qc.block_to_ram_slot[blk_id] >= 0) return true;

    const uint32_t slot = qc.evict_clock;
    qc.evict_clock = (qc.evict_clock + 1) % qc.ram_capacity_blocks;
    const int32_t old_blk = qc.ram_slot_to_block[slot];
    uint16_t* slot_ptr = qc.kv_blocks_ram.data() + static_cast<size_t>(slot) * (QSA_BLOCK_BYTES_FP16 / 2);

    if (old_blk >= 0) {
        if (qc.ram_slot_dirty[slot]) {
            const uint64_t old_off = qc.nvme_layer_offset + static_cast<uint64_t>(old_blk) * QSA_BLOCK_BYTES_FP16;
            if (!nvme_write_block(old_off, slot_ptr, err)) return false;
            qc.ram_slot_dirty[slot] = 0;
        }
        qc.block_to_ram_slot[static_cast<size_t>(old_blk)] = -1;
    }

    if (load_from_disk) {
        const uint64_t new_off = qc.nvme_layer_offset + static_cast<uint64_t>(blk_id) * QSA_BLOCK_BYTES_FP16;
        if (!nvme_read_block(new_off, slot_ptr, err)) return false;
    }

    qc.ram_slot_to_block[slot] = static_cast<int32_t>(blk_id);
    qc.block_to_ram_slot[blk_id] = static_cast<int32_t>(slot);
    return true;
}

bool HybridStateCache::write_kv(uint32_t il, uint32_t pos, const float* k_f32, const float* v_f32, std::string& err) {
    auto& qc = qsa(il);
    if (pos >= qc.max_tokens) {
        err = "KV position " + std::to_string(pos) + " exceeds n_ctx " + std::to_string(qc.max_tokens);
        return false;
    }
    const uint32_t blk_id = pos / QSA_BLOCK_TOKENS;
    const uint32_t sub    = pos % QSA_BLOCK_TOKENS;
    const bool is_partial = (sub > 0) && qc.tiered_nvme && (qc.block_to_ram_slot[blk_id] < 0);
    if (!ensure_block_in_ram(qc, blk_id, is_partial, err)) return false;

    const uint32_t slot = qc.tiered_nvme ? static_cast<uint32_t>(qc.block_to_ram_slot[blk_id]) : blk_id;
    uint16_t* blk_ptr = qc.kv_blocks_ram.data() + static_cast<size_t>(slot) * (QSA_BLOCK_BYTES_FP16 / 2);
    // Block layout (4096 uint16_t = 8,192 B): [tok0 K(512), tok0 V(512), ..., tok3 K(512), tok3 V(512)]
    uint16_t* tok_k = blk_ptr + static_cast<size_t>(sub) * 1024;
    uint16_t* tok_v = tok_k + 512;
    for (int i = 0; i < 512; ++i) {
        tok_k[i] = fp32_to_fp16(k_f32[i]);
        tok_v[i] = fp32_to_fp16(v_f32[i]);
    }
    if (qc.tiered_nvme) qc.ram_slot_dirty[slot] = 1;
    if (pos + 1 > qc.n_tokens) qc.n_tokens = pos + 1;
    return true;
}

bool HybridStateCache::read_kv_f32(uint32_t il, uint32_t tok_idx, float* k_f32, float* v_f32, std::string& err) {
    auto& qc = qsa(il);
    const uint32_t blk_id = tok_idx / QSA_BLOCK_TOKENS;
    const uint32_t sub    = tok_idx % QSA_BLOCK_TOKENS;
    if (!ensure_block_in_ram(qc, blk_id, true, err)) return false;

    const uint32_t slot = qc.tiered_nvme ? static_cast<uint32_t>(qc.block_to_ram_slot[blk_id]) : blk_id;
    const uint16_t* blk_ptr = qc.kv_blocks_ram.data() + static_cast<size_t>(slot) * (QSA_BLOCK_BYTES_FP16 / 2);
    const uint16_t* tok_k = blk_ptr + static_cast<size_t>(sub) * 1024;
    const uint16_t* tok_v = tok_k + 512;
    for (int i = 0; i < 512; ++i) {
        k_f32[i] = fp16_to_fp32(tok_k[i]);
        v_f32[i] = fp16_to_fp32(tok_v[i]);
    }
    return true;
}

void HybridStateCache::append_indexer_k(uint32_t il, uint32_t pos, const float* k_raw_128,
                                        const float* idx_k_norm_128, const Qwen4Config& cfg) {
    auto& qc = qsa(il);
    const uint32_t D = cfg.indexer_head_dim; // 128
    const uint32_t sub = pos % QSA_BLOCK_TOKENS;

    // Save raw key in rollback ring & tail buffer
    std::memcpy(qc.recent_raw_k.data() + static_cast<size_t>(pos % QsaLayerCache::ROLLBACK_RING) * D,
                k_raw_128, D * sizeof(float));
    std::memcpy(qc.tail_raw_k.data() + static_cast<size_t>(sub) * D, k_raw_128, D * sizeof(float));
    qc.tail_count = sub + 1;

    // When a 4-token block completes, compute exact pooled key:
    //   mean(4 raw keys) -> RMSNorm(index_k_norm) -> IMRoPE(pos of first member, n_rot=64)
    if (sub == QSA_BLOCK_TOKENS - 1) {
        const uint32_t blk_id = pos / QSA_BLOCK_TOKENS;
        float pooled[128] = {};
        for (uint32_t r = 0; r < QSA_BLOCK_TOKENS; ++r) {
            const float* rk = qc.tail_raw_k.data() + static_cast<size_t>(r) * D;
            for (uint32_t j = 0; j < D; ++j) pooled[j] += rk[j];
        }
        const float inv_k = 1.0f / static_cast<float>(QSA_BLOCK_TOKENS);
        for (uint32_t j = 0; j < D; ++j) pooled[j] *= inv_k;

        rms_norm_1d(pooled, idx_k_norm_128, D, cfg.rms_norm_eps);
        const int32_t first_pos = static_cast<int32_t>(pos - (QSA_BLOCK_TOKENS - 1));
        apply_text_imrope_64(pooled, first_pos, cfg.rope_n_rot, cfg.rope_freq_base);

        uint16_t* dst = qc.pooled_keys_f16.data() + static_cast<size_t>(blk_id) * D;
        for (uint32_t j = 0; j < D; ++j) dst[j] = fp32_to_fp16(pooled[j]);
        qc.pool_first_pos[blk_id] = first_pos;
        qc.tail_count = 0;
    }
}

void HybridStateCache::truncate_qsa(uint32_t il, uint32_t new_len) {
    if (!has_qsa(il)) return;
    auto& qc = qsa(il);
    const uint32_t old_n_tokens = qc.n_tokens;
    qc.n_tokens = new_len;
    const uint32_t rem = new_len % QSA_BLOCK_TOKENS;
    qc.tail_count = rem;
    // Reconstruct incomplete tail raw keys from rollback ring (hard-guarded against ring wrap corruption!)
    const uint32_t D = cfg_.indexer_head_dim;
    const uint32_t base_pos = new_len - rem;
    if (rem > 0 && old_n_tokens > base_pos && (old_n_tokens - base_pos) > QsaLayerCache::ROLLBACK_RING) {
        std::fprintf(stderr,
                     "[qwen4-native] FATAL: truncate_qsa rollback span %u exceeds ROLLBACK_RING (%u) at layer %u\n",
                     old_n_tokens - base_pos, QsaLayerCache::ROLLBACK_RING, il);
        std::abort();
    }
    for (uint32_t r = 0; r < rem; ++r) {
        const uint32_t p = base_pos + r;
        std::memcpy(qc.tail_raw_k.data() + static_cast<size_t>(r) * D,
                    qc.recent_raw_k.data() + static_cast<size_t>(p % QsaLayerCache::ROLLBACK_RING) * D,
                    D * sizeof(float));
    }
}

void HybridStateCache::begin_speculative() {
    for (auto& g : gdn_states_) {
        g.committed_S = g.S;
        g.committed_conv_hist = g.conv_hist;
        g.pending_steps.clear();
    }
    ple_conv_state_.committed_hist = ple_conv_state_.hist;
    ple_conv_state_.pending_inputs.clear();
}

void HybridStateCache::commit_speculative(uint32_t n_accepted, uint32_t new_seq_len) {
    // Exact rs_replay rollback for all 30 GDN layers + Layer-1 PLE conv state
    const uint32_t S_v = cfg_.ssm_d_state; // 128
    const uint32_t H_v = cfg_.ssm_dt_rank; // 32
    const uint32_t H_k = cfg_.ssm_n_group; // 16
    const uint32_t conv_ch = cfg_.gdn_conv_channels();
    const uint32_t conv_hist_cols = cfg_.ssm_conv_kernel - 1; // 3

    for (auto& g : gdn_states_) {
        const uint32_t pending = static_cast<uint32_t>(g.pending_steps.size());
        if (pending == 0 || n_accepted >= pending) {
            // Fast path: zero rejected tokens were forwarded into g.S/g.conv_hist -> already exact!
            g.pending_steps.clear();
            continue;
        }
        g.S = g.committed_S;
        g.conv_hist = g.committed_conv_hist;
        const uint32_t steps = std::min<uint32_t>(n_accepted, pending);
        for (uint32_t t = 0; t < steps; ++t) {
            const auto& ps = g.pending_steps[t];
            // Advance conv_hist (shift left by 1, push ps.conv_in at tail)
            if (conv_hist_cols > 1) {
                std::memmove(g.conv_hist.data(), g.conv_hist.data() + conv_ch,
                             static_cast<size_t>(conv_hist_cols - 1) * conv_ch * sizeof(float));
            }
            std::memcpy(g.conv_hist.data() + static_cast<size_t>(conv_hist_cols - 1) * conv_ch,
                        ps.conv_in.data(), conv_ch * sizeof(float));

            // Replay exact GDN delta recurrence per V head
            for (uint32_t hv = 0; hv < H_v; ++hv) {
                const uint32_t hk = hv % H_k;
                float* S_h = g.S.data() + static_cast<size_t>(hv) * S_v * S_v;
                const float* k_d = ps.k.data() + static_cast<size_t>(hk) * S_v;
                const float* v_d = ps.v.data() + static_cast<size_t>(hv) * S_v;
                const float decay = std::exp(ps.g[hv]);
                const float beta = ps.beta[hv];
                for (uint32_t idx = 0; idx < S_v * S_v; ++idx) S_h[idx] *= decay;
                float delta[128];
                for (uint32_t j = 0; j < S_v; ++j) {
                    float dot = 0.0f;
                    const float* row = S_h + static_cast<size_t>(j) * S_v;
                    for (uint32_t i = 0; i < S_v; ++i) dot += row[i] * k_d[i];
                    delta[j] = (v_d[j] - dot) * beta;
                }
                for (uint32_t j = 0; j < S_v; ++j) {
                    float* row = S_h + static_cast<size_t>(j) * S_v;
                    const float dj = delta[j];
                    for (uint32_t i = 0; i < S_v; ++i) row[i] += dj * k_d[i];
                }
            }
        }
        g.pending_steps.clear();
    }

    // Replay Layer-1 PLE dilated conv history
    {
        const uint32_t pending_ple = static_cast<uint32_t>(ple_conv_state_.pending_inputs.size());
        if (pending_ple > 0 && n_accepted < pending_ple) {
            ple_conv_state_.hist = ple_conv_state_.committed_hist;
            const uint32_t hist_cols = cfg_.ple_conv_hist(); // 9
            const uint32_t ch = cfg_.hc_dim();               // 8192
            const uint32_t steps = std::min<uint32_t>(n_accepted, pending_ple);
            for (uint32_t t = 0; t < steps; ++t) {
                std::memmove(ple_conv_state_.hist.data(), ple_conv_state_.hist.data() + ch,
                             static_cast<size_t>(hist_cols - 1) * ch * sizeof(float));
                std::memcpy(ple_conv_state_.hist.data() + static_cast<size_t>(hist_cols - 1) * ch,
                            ple_conv_state_.pending_inputs[t].data(), ch * sizeof(float));
            }
        }
        ple_conv_state_.pending_inputs.clear();
    }

    // Truncate trunk QSA caches and token history
    for (uint32_t il = 0; il < cfg_.n_layer(); ++il) {
        if (has_qsa(il)) truncate_qsa(il, new_seq_len);
    }
    if (token_history_.size() > new_seq_len) {
        token_history_.resize(new_seq_len);
    }
}

} // namespace qwen4
