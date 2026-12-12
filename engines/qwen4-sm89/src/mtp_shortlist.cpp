#include "qwen4/mtp_shortlist.h"
#include "qwen4/q4pack.h"
#include "qwen4/quant.h"
#include "qwen4/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace qwen4 {

namespace {

static constexpr uint32_t Q4VP_MAGIC   = 0x50563451u; // "Q4VP"
static constexpr uint32_t Q4VP_VERSION = 1u;

inline uint64_t xorshift64star(uint64_t& state) noexcept {
    if (state == 0) state = 0x9E3779B97F4A7C15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline double rand_u01(uint64_t& state) noexcept {
    return static_cast<double>(xorshift64star(state) >> 11) * (1.0 / 9007199254740992.0);
}

inline int32_t exact_argmax_full_vocab(const float* logits, uint32_t n_vocab) noexcept {
    int32_t best_id = 0;
    float   best_v  = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v > best_v) {
            best_v  = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

inline void compute_softmax_f64(const float* logits, uint32_t n_vocab, float temperature,
                                std::vector<double>& probs_out) {
    probs_out.resize(n_vocab);
    const double inv_t = 1.0 / static_cast<double>(std::max(temperature, 1e-6f));
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const double z = static_cast<double>(logits[i]) * inv_t;
        if (z > mx) mx = z;
    }
    double sum_e = 0.0;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const double e = std::exp(static_cast<double>(logits[i]) * inv_t - mx);
        probs_out[i] = e;
        sum_e += e;
    }
    const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : (1.0 / static_cast<double>(n_vocab));
    for (uint32_t i = 0; i < n_vocab; ++i) {
        probs_out[i] *= inv_sum;
    }
}

inline int32_t sample_categorical(const std::vector<double>& probs, uint64_t& rng_state) noexcept {
    const double u = rand_u01(rng_state);
    double cdf = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (u < cdf) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(probs.empty() ? 0 : probs.size() - 1);
}

} // namespace

// ============================================================================
// Shortlist K Helpers
// ============================================================================

bool is_valid_mtp_shortlist_k(uint32_t k) noexcept {
    for (uint32_t opt : MTP_SHORTLIST_K_OPTIONS) {
        if (k == opt) return true;
    }
    return false;
}

uint32_t clamp_mtp_shortlist_k(uint32_t k, uint32_t n_vocab) noexcept {
    if (k == 0 || k >= n_vocab) return n_vocab;
    return k;
}

// ============================================================================
// 1. VocabPermutation Implementation
// ============================================================================

VocabPermutation VocabPermutation::make_identity(uint32_t n_vocab) {
    VocabPermutation p;
    p.n_vocab_         = n_vocab;
    p.k_static_prefix_ = n_vocab;
    p.is_identity_     = true;
    p.orig_to_packed_.resize(n_vocab);
    p.packed_to_orig_.resize(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        p.orig_to_packed_[i] = static_cast<int32_t>(i);
        p.packed_to_orig_[i] = static_cast<int32_t>(i);
    }
    return p;
}

VocabPermutation VocabPermutation::build_from_ranked_freq(
    uint32_t n_vocab,
    const std::vector<int32_t>& ranked_freq_ids,
    uint32_t k_static)
{
    VocabPermutation p;
    p.n_vocab_         = n_vocab;
    p.k_static_prefix_ = std::min(k_static, n_vocab);
    p.orig_to_packed_.assign(n_vocab, -1);
    p.packed_to_orig_.assign(n_vocab, -1);

    std::vector<uint8_t> placed(n_vocab, 0);
    uint32_t write_row = 0;

    // Place top unique frequent token IDs into contiguous packed rows [0..k_static_prefix-1]
    for (int32_t orig : ranked_freq_ids) {
        if (write_row >= p.k_static_prefix_) break;
        if (orig < 0 || static_cast<uint32_t>(orig) >= n_vocab) continue;
        if (placed[static_cast<size_t>(orig)] != 0) continue;
        placed[static_cast<size_t>(orig)] = 1;
        p.packed_to_orig_[write_row] = orig;
        p.orig_to_packed_[static_cast<size_t>(orig)] = static_cast<int32_t>(write_row);
        ++write_row;
    }

    // Fill remaining rows (both any unfilled prefix and the tail [k_static_prefix..n_vocab-1])
    // in ascending canonical orig_id order -> guaranteed strict bijection over [0..n_vocab-1]!
    for (uint32_t orig = 0; orig < n_vocab; ++orig) {
        if (placed[orig] != 0) continue;
        placed[orig] = 1;
        p.packed_to_orig_[write_row] = static_cast<int32_t>(orig);
        p.orig_to_packed_[orig]      = static_cast<int32_t>(write_row);
        ++write_row;
    }

    p.is_identity_ = true;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        if (p.orig_to_packed_[i] != static_cast<int32_t>(i)) {
            p.is_identity_ = false;
            break;
        }
    }
    return p;
}

bool VocabPermutation::verify_bijection(std::string& err) const {
    if (n_vocab_ == 0) {
        err = "VocabPermutation is empty (n_vocab == 0)";
        return false;
    }
    if (orig_to_packed_.size() != n_vocab_ || packed_to_orig_.size() != n_vocab_) {
        err = "VocabPermutation array sizes do not match n_vocab";
        return false;
    }
    std::vector<uint8_t> seen_packed(n_vocab_, 0);
    std::vector<uint8_t> seen_orig(n_vocab_, 0);
    for (uint32_t i = 0; i < n_vocab_; ++i) {
        const int32_t pr = orig_to_packed_[i];
        const int32_t oi = packed_to_orig_[i];
        if (pr < 0 || static_cast<uint32_t>(pr) >= n_vocab_) {
            err = "orig_to_packed out of range at orig_id=" + std::to_string(i);
            return false;
        }
        if (oi < 0 || static_cast<uint32_t>(oi) >= n_vocab_) {
            err = "packed_to_orig out of range at packed_row=" + std::to_string(i);
            return false;
        }
        if (seen_packed[static_cast<size_t>(pr)] != 0) {
            err = "Duplicate packed_row in orig_to_packed";
            return false;
        }
        if (seen_orig[static_cast<size_t>(oi)] != 0) {
            err = "Duplicate orig_id in packed_to_orig";
            return false;
        }
        seen_packed[static_cast<size_t>(pr)] = 1;
        seen_orig[static_cast<size_t>(oi)]   = 1;

        if (packed_to_orig_[static_cast<size_t>(pr)] != static_cast<int32_t>(i)) {
            err = "Non-invertible mapping: packed_to_orig[orig_to_packed[i]] != i";
            return false;
        }
        if (orig_to_packed_[static_cast<size_t>(oi)] != static_cast<int32_t>(i)) {
            err = "Non-invertible mapping: orig_to_packed[packed_to_orig[i]] != i";
            return false;
        }
    }
    return true;
}

bool VocabPermutation::save_to_file(const std::string& path, std::string& err) const {
    if (!verify_bijection(err)) return false;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "Failed to open VocabPermutation output file: " + path;
        return false;
    }
    const uint32_t hdr[4] = { Q4VP_MAGIC, Q4VP_VERSION, n_vocab_, k_static_prefix_ };
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(packed_to_orig_.data()),
              static_cast<std::streamsize>(packed_to_orig_.size() * sizeof(int32_t)));
    if (!ofs.good()) {
        err = "I/O error writing VocabPermutation file: " + path;
        return false;
    }
    return true;
}

bool VocabPermutation::load_from_file(const std::string& path,
                                      uint32_t expected_vocab,
                                      uint32_t override_k_static,
                                      VocabPermutation& out,
                                      std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "Failed to open VocabPermutation file: " + path;
        return false;
    }
    uint32_t hdr[4] = {};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs.good() || hdr[0] != Q4VP_MAGIC || hdr[1] != Q4VP_VERSION) {
        err = "Invalid VocabPermutation header magic/version in " + path;
        return false;
    }
    const uint32_t nv = hdr[2];
    const uint32_t ks = hdr[3];
    if (expected_vocab > 0 && nv != expected_vocab) {
        err = "VocabPermutation n_vocab mismatch (" + std::to_string(nv) + " vs expected " +
              std::to_string(expected_vocab) + ")";
        return false;
    }
    std::vector<int32_t> p2o(nv);
    ifs.read(reinterpret_cast<char*>(p2o.data()), static_cast<std::streamsize>(nv * sizeof(int32_t)));
    if (!ifs.good()) {
        err = "Truncated VocabPermutation payload in " + path;
        return false;
    }
    VocabPermutation loaded;
    loaded.n_vocab_         = nv;
    loaded.k_static_prefix_ = (override_k_static > 0) ? std::min(override_k_static, nv) : std::min(ks, nv);
    loaded.packed_to_orig_  = std::move(p2o);
    loaded.orig_to_packed_.assign(nv, -1);
    loaded.is_identity_     = true;
    for (uint32_t row = 0; row < nv; ++row) {
        const int32_t orig = loaded.packed_to_orig_[row];
        if (orig < 0 || static_cast<uint32_t>(orig) >= nv) {
            err = "Corrupt orig_id in VocabPermutation file";
            return false;
        }
        loaded.orig_to_packed_[static_cast<size_t>(orig)] = static_cast<int32_t>(row);
        if (orig != static_cast<int32_t>(row)) loaded.is_identity_ = false;
    }
    if (!loaded.verify_bijection(err)) return false;
    out = std::move(loaded);
    return true;
}

void VocabPermutation::remap_packed_logits_to_orig(const float* packed_logits,
                                                   float* orig_logits) const noexcept {
    if (!packed_logits || !orig_logits || n_vocab_ == 0) return;
    if (is_identity_) {
        if (packed_logits != orig_logits) {
            std::memcpy(orig_logits, packed_logits, static_cast<size_t>(n_vocab_) * sizeof(float));
        }
        return;
    }
    // Safe even if caller passes same buffer by using a small scratch only on aliasing; normally distinct.
    if (packed_logits == orig_logits) {
        std::vector<float> tmp(packed_logits, packed_logits + n_vocab_);
        for (uint32_t r = 0; r < n_vocab_; ++r) {
            orig_logits[packed_to_orig_[r]] = tmp[r];
        }
        return;
    }
    for (uint32_t r = 0; r < n_vocab_; ++r) {
        orig_logits[packed_to_orig_[r]] = packed_logits[r];
    }
}

// ============================================================================
// 2. MtpDynamicShortlist Implementation
// ============================================================================

MtpDynamicShortlist::~MtpDynamicShortlist() {
    release_gpu();
}

void MtpDynamicShortlist::release_gpu() {
    if (gpu_owner_ && gpu_owner_->is_ready() && d_row_indices_ != 0) {
        gpu_owner_->free_vram(d_row_indices_, d_row_indices_cap_);
    }
    d_row_indices_     = 0;
    d_row_indices_cap_ = 0;
    gpu_owner_         = nullptr;
    gpu_indices_dirty_ = true;
}

bool MtpDynamicShortlist::init(const VocabPermutation& perm,
                               uint32_t k_static,
                               bool use_static_permuted_weights,
                               uint32_t max_dynamic_tail,
                               std::string& err) {
    release_gpu();
    if (!perm.verify_bijection(err)) return false;

    perm_                        = perm;
    const uint32_t nv            = perm_.n_vocab();
    k_static_                    = clamp_mtp_shortlist_k(k_static, nv);
    use_static_permuted_weights_ = use_static_permuted_weights;
    max_dynamic_tail_            = max_dynamic_tail;
    full_vocab_mode_             = (k_static_ >= nv);

    if (full_vocab_mode_) {
        contiguous_prefix_len_ = nv;
    } else if (use_static_permuted_weights_) {
        // Because rows [0..perm.k_static_prefix()-1] are frequency-ranked descending,
        // any K_static <= perm.k_static_prefix() is a contiguous coalesced prefix!
        contiguous_prefix_len_ = std::min(k_static_, perm_.k_static_prefix());
    } else {
        contiguous_prefix_len_ = 0;
    }

    in_shortlist_.assign(nv, 0);
    begin_request({});
    return true;
}

void MtpDynamicShortlist::rebuild_active_lists() {
    const uint32_t nv = perm_.n_vocab();
    shortlist_packed_rows_.clear();
    shortlist_orig_ids_.clear();

    if (full_vocab_mode_) {
        shortlist_packed_rows_.resize(nv);
        shortlist_orig_ids_.resize(nv);
        for (uint32_t r = 0; r < nv; ++r) {
            shortlist_packed_rows_[r] = static_cast<int32_t>(r);
            shortlist_orig_ids_[r]    = use_static_permuted_weights_
                                            ? perm_.to_orig_id(static_cast<int32_t>(r))
                                            : static_cast<int32_t>(r);
        }
        gpu_indices_dirty_ = true;
        return;
    }

    // Sort dynamic tail packed rows ascending for GPU L2/DRAM row locality
    std::sort(tail_packed_rows_.begin(), tail_packed_rows_.end());
    tail_packed_rows_.erase(std::unique(tail_packed_rows_.begin(), tail_packed_rows_.end()),
                            tail_packed_rows_.end());

    const size_t total = static_cast<size_t>(contiguous_prefix_len_) + tail_packed_rows_.size();
    shortlist_packed_rows_.reserve(total);
    shortlist_orig_ids_.reserve(total);

    for (uint32_t r = 0; r < contiguous_prefix_len_; ++r) {
        shortlist_packed_rows_.push_back(static_cast<int32_t>(r));
        shortlist_orig_ids_.push_back(perm_.to_orig_id(static_cast<int32_t>(r)));
    }
    for (int32_t pr : tail_packed_rows_) {
        shortlist_packed_rows_.push_back(pr);
        shortlist_orig_ids_.push_back(use_static_permuted_weights_ ? perm_.to_orig_id(pr) : pr);
    }
    gpu_indices_dirty_ = true;
}

void MtpDynamicShortlist::begin_request(const std::vector<int32_t>& prompt_tokens) {
    const uint32_t nv = perm_.n_vocab();
    if (nv == 0) return;

    std::fill(in_shortlist_.begin(), in_shortlist_.end(), 0);
    tail_packed_rows_.clear();

    if (full_vocab_mode_) {
        std::fill(in_shortlist_.begin(), in_shortlist_.end(), 1);
        rebuild_active_lists();
        return;
    }

    // 1. Seed static frequency set S_freq(K_static):
    //    - If use_static_permuted_weights_: physical rows [0..contiguous_prefix_len_-1] are contiguous;
    //      any remaining static rows use their packed row index.
    //    - If !use_static_permuted_weights_: output.weight on disk is in canonical orig_id row order,
    //      so physical row == orig_id (while perm_ still ranks the top K_static frequent orig_ids!).
    for (uint32_t r = 0; r < k_static_; ++r) {
        const int32_t orig = perm_.to_orig_id(static_cast<int32_t>(r));
        if (orig >= 0 && static_cast<uint32_t>(orig) < nv) {
            in_shortlist_[static_cast<size_t>(orig)] = 1;
            if (r >= contiguous_prefix_len_) {
                tail_packed_rows_.push_back(use_static_permuted_weights_ ? static_cast<int32_t>(r) : orig);
            }
        }
    }

    // 2. Union unique prompt tokens outside S_freq(K_static)
    const size_t tail_cap = static_cast<size_t>(k_static_ - contiguous_prefix_len_) + max_dynamic_tail_;
    for (int32_t tok : prompt_tokens) {
        if (tok < 0 || static_cast<uint32_t>(tok) >= nv) continue;
        if (in_shortlist_[static_cast<size_t>(tok)] != 0) continue;
        if (tail_packed_rows_.size() >= tail_cap) break;
        in_shortlist_[static_cast<size_t>(tok)] = 1;
        tail_packed_rows_.push_back(use_static_permuted_weights_ ? perm_.to_packed_row(tok) : tok);
    }

    rebuild_active_lists();
}

bool MtpDynamicShortlist::add_dynamic_token(int32_t orig_token_id) {
    if (full_vocab_mode_) return false;
    const uint32_t nv = perm_.n_vocab();
    if (orig_token_id < 0 || static_cast<uint32_t>(orig_token_id) >= nv) return false;
    if (in_shortlist_[static_cast<size_t>(orig_token_id)] != 0) return false;

    const size_t tail_cap = static_cast<size_t>(k_static_ - contiguous_prefix_len_) + max_dynamic_tail_;
    if (tail_packed_rows_.size() >= tail_cap) return false;

    const int32_t phys_row = use_static_permuted_weights_ ? perm_.to_packed_row(orig_token_id) : orig_token_id;
    in_shortlist_[static_cast<size_t>(orig_token_id)] = 1;
    tail_packed_rows_.push_back(phys_row);
    shortlist_packed_rows_.push_back(phys_row);
    shortlist_orig_ids_.push_back(orig_token_id);
    gpu_indices_dirty_ = true;
    return true;
}

uint32_t MtpDynamicShortlist::add_dynamic_tokens(const std::vector<int32_t>& orig_token_ids) {
    uint32_t added = 0;
    for (int32_t tok : orig_token_ids) {
        if (add_dynamic_token(tok)) ++added;
    }
    return added;
}

bool MtpDynamicShortlist::contains_orig_id(int32_t orig_token_id) const noexcept {
    if (orig_token_id < 0 || static_cast<uint32_t>(orig_token_id) >= in_shortlist_.size()) return false;
    return in_shortlist_[static_cast<size_t>(orig_token_id)] != 0;
}

MtpShortlistStats MtpDynamicShortlist::stats() const noexcept {
    MtpShortlistStats st{};
    st.n_vocab             = perm_.n_vocab();
    st.k_static            = k_static_;
    st.contiguous_prefix   = contiguous_prefix_len_;
    st.sparse_tail_count   = static_cast<uint32_t>(tail_packed_rows_.size());
    st.effective_vocab     = static_cast<uint32_t>(shortlist_orig_ids_.size());
    st.lm_head_read_ratio  = (st.n_vocab > 0) ? (static_cast<double>(st.effective_vocab) / static_cast<double>(st.n_vocab)) : 1.0;
    st.extra_vram_weight_b = 0; // Strictly ZERO extra VRAM weight copies!
    st.index_vram_bytes    = d_row_indices_cap_;
    return st;
}

int32_t MtpDynamicShortlist::argmax_to_orig_id(const float* shortlist_logits,
                                               float* best_logit_out) const noexcept {
    const size_t n = shortlist_orig_ids_.size();
    if (!shortlist_logits || n == 0) return -1;
    int32_t best_oid = shortlist_orig_ids_[0];
    float   best_v   = shortlist_logits[0];
    for (size_t i = 1; i < n; ++i) {
        const float   v   = shortlist_logits[i];
        const int32_t oid = shortlist_orig_ids_[i];
        if (v > best_v || (v == best_v && oid < best_oid)) {
            best_v   = v;
            best_oid = oid;
        }
    }
    if (best_logit_out) *best_logit_out = best_v;
    return best_oid;
}

void MtpDynamicShortlist::compute_draft_logits_cpu(GGMLType w_type,
                                                   const void* W_output_weight,
                                                   const float* x_2048,
                                                   int64_t K,
                                                   std::vector<float>& shortlist_logits_out,
                                                   int n_threads,
                                                   bool is_soa) const {
    const size_t v_eff = shortlist_packed_rows_.size();
    shortlist_logits_out.resize(v_eff);
    if (v_eff == 0) return;

    const auto* wb = static_cast<const uint8_t*>(W_output_weight);

    if (is_soa && is_q4pack_supported_type(w_type)) {
        const int64_t n_vocab = static_cast<int64_t>(perm_.n_vocab());
        auto worker = [&](int64_t r0, int64_t r1) {
            std::vector<float> tmp_row(static_cast<size_t>(K));
            for (int64_t s = r0; s < r1; ++s) {
                const int32_t packed_row = shortlist_packed_rows_[static_cast<size_t>(s)];
                if (!dequantize_soa_row(w_type, wb, K, n_vocab, packed_row, tmp_row.data())) {
                    shortlist_logits_out[static_cast<size_t>(s)] = 0.0f;
                    continue;
                }
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    acc = std::fmaf(tmp_row[static_cast<size_t>(k)], x_2048[static_cast<size_t>(k)], acc);
                }
                shortlist_logits_out[static_cast<size_t>(s)] = acc;
            }
        };

        if (n_threads <= 1 || v_eff < 64) {
            worker(0, static_cast<int64_t>(v_eff));
            return;
        }
        PersistentThreadPool::instance().parallel_for(static_cast<int64_t>(v_eff), n_threads, worker);
        return;
    }

    const size_t row_bytes = ggml_row_nbytes(w_type, K);
    auto worker = [&](int64_t r0, int64_t r1) {
        for (int64_t s = r0; s < r1; ++s) {
            const int32_t packed_row = shortlist_packed_rows_[static_cast<size_t>(s)];
            shortlist_logits_out[static_cast<size_t>(s)] =
                vec_dot_row_f32(w_type, wb + static_cast<size_t>(packed_row) * row_bytes, x_2048, K);
        }
    };

    if (n_threads <= 1 || v_eff < 64) {
        worker(0, static_cast<int64_t>(v_eff));
        return;
    }
    PersistentThreadPool::instance().parallel_for(static_cast<int64_t>(v_eff), n_threads, worker);
}

bool MtpDynamicShortlist::launch_draft_logits_gpu(CudaRuntime& cuda,
                                                  CUdeviceptr_t d_output_weight,
                                                  bool is_soa,
                                                  CUdeviceptr_t d_x,
                                                  CUdeviceptr_t d_logits_shortlist,
                                                  int32_t K, int32_t M,
                                                  CUstream_t stream,
                                                  std::string& err) {
    if (!cuda.is_ready()) {
        err = "CudaRuntime is not ready for MTP shortlist draft launch";
        return false;
    }
    if (M <= 0) return true;

    const int32_t n_vocab = static_cast<int32_t>(perm_.n_vocab());
    int32_t       v_eff   = static_cast<int32_t>(shortlist_orig_ids_.size());
    if (v_eff <= 0) return true;

    // 1. Full vocab mode (default K_static == 248,320 per Red-Team #42 guardrail):
    //    BUG-P2-4 fix: dispatch WDDM 2/4-slice SoA kernel when `is_soa == true` (NEVER feed SoA to AoS!).
    if (full_vocab_mode_) {
        if (is_soa) {
            CUfunction_t fn_sliced = cuda.get_kernel("q4_q6_k_sliced_soa_f32");
            if (!fn_sliced) {
                err = "Missing kernel q4_q6_k_sliced_soa_f32 for full-vocab SoA MTP draft";
                return false;
            }
            const int32_t total_strips = (n_vocab + 31) / 32;
            int32_t n_slices = (M <= 1) ? 2 : 4; // Spec §1.5 WDDM 200Hz anti-preemption slicing!
            if (total_strips < n_slices) n_slices = 1;
            for (int32_t s = 0; s < n_slices; ++s) {
                const int32_t strip_beg = (total_strips * s) / n_slices;
                const int32_t strip_end = (total_strips * (s + 1)) / n_slices;
                int32_t row_start = strip_beg * 32;
                int32_t row_count = std::min(n_vocab, strip_end * 32) - row_start;
                if (row_count <= 0) continue;
                const uint32_t gx = static_cast<uint32_t>((row_count + 127) / 128);
                void* p[] = { &d_output_weight, &d_x, &d_logits_shortlist,
                              &K, &row_start, &row_count, &v_eff, &M };
                if (!cuda.launch_kernel(fn_sliced, gx, 1, 1, 128, 1, 1, 0, p, stream)) {
                    err = "Launch failed for q4_q6_k_sliced_soa_f32 (slice " + std::to_string(s) + ")";
                    return false;
                }
            }
            return true;
        }
        if (!cuda.launch_matmul(GGMLType::Q6_K, d_output_weight, d_x, d_logits_shortlist, K, n_vocab, M, stream)) {
            err = "Full-vocab AoS MTP draft LM-head matmul launch failed";
            return false;
        }
        return true;
    }

    auto ensure_row_idx_buf = [&](const std::vector<int32_t>& rows) -> bool {
        if (rows.empty()) return true;
        const size_t need = rows.size() * sizeof(int32_t);
        if (gpu_owner_ != &cuda || d_row_indices_cap_ < need) {
            release_gpu();
            const size_t alloc_sz = std::max<size_t>(need, 65536u);
            CUdeviceptr_t p = cuda.alloc_vram(alloc_sz);
            if (!p) {
                err = "Failed to allocate tiny GPU index buffer for MTP shortlist";
                return false;
            }
            gpu_owner_         = &cuda;
            d_row_indices_     = p;
            d_row_indices_cap_ = alloc_sz;
            gpu_indices_dirty_ = true;
        }
        if (gpu_indices_dirty_) {
            if (!cuda.h2d_async(d_row_indices_, rows.data(), need, stream)) {
                err = "H2D failed uploading MTP shortlist row indices";
                return false;
            }
            gpu_indices_dirty_ = false;
        }
        return true;
    };

    // 2. Active shortlist with .q4pack v2 SoA weights
    if (is_soa) {
        if (use_static_permuted_weights_) {
            // 2a. Coalesced TILE_R=32 SoA launch over contiguous static prefix [0..K_static-1]
            //     (q4_q6_k_shortlist_prefix_soa_f32 loops arbitrary M >= 1 in 4-token chunks!)
            if (contiguous_prefix_len_ > 0) {
                CUfunction_t fn_pre = cuda.get_kernel("q4_q6_k_shortlist_prefix_soa_f32");
                if (!fn_pre) { err = "Missing kernel q4_q6_k_shortlist_prefix_soa_f32"; return false; }
                int32_t k_pre = static_cast<int32_t>(contiguous_prefix_len_);
                const uint32_t gx = static_cast<uint32_t>((k_pre + 127) / 128);
                void* p[] = { &d_output_weight, &d_x, &d_logits_shortlist, &K, &k_pre, &v_eff, &M };
                if (!cuda.launch_kernel(fn_pre, gx, 1, 1, 128, 1, 1, 0, p, stream)) {
                    err = "Launch failed for q4_q6_k_shortlist_prefix_soa_f32";
                    return false;
                }
            }
            // 2b. Sparse dynamic tail launch over (prompt_unique U recent_generated) \ S_freq
            if (!tail_packed_rows_.empty()) {
                if (!ensure_row_idx_buf(tail_packed_rows_)) return false;
                CUfunction_t fn_tail = cuda.get_kernel("q4_q6_k_shortlist_tail_soa_f32");
                if (!fn_tail) { err = "Missing kernel q4_q6_k_shortlist_tail_soa_f32"; return false; }
                int32_t n_tail  = static_cast<int32_t>(tail_packed_rows_.size());
                int32_t out_off = static_cast<int32_t>(contiguous_prefix_len_);
                const uint32_t gx = static_cast<uint32_t>((n_tail + 3) / 4);
                void* p[] = { &d_output_weight, &d_row_indices_, &d_x, &d_logits_shortlist,
                              &K, &n_tail, &out_off, &v_eff };
                if (!cuda.launch_kernel(fn_tail, gx, static_cast<uint32_t>(M), 1, 128, 1, 1, 0, p, stream)) {
                    err = "Launch failed for q4_q6_k_shortlist_tail_soa_f32";
                    return false;
                }
            }
            return true;
        }

        // 2c. Unpermuted .q4pack v2 SoA shortlist (BUG-P2-4 fix): dispatch SoA sparse kernel
        //     with out_off=0 over shortlist_packed_rows_ (NEVER fall through to AoS!).
        if (!ensure_row_idx_buf(shortlist_packed_rows_)) return false;
        CUfunction_t fn_soa_sparse = cuda.get_kernel("q4_q6_k_shortlist_tail_soa_f32");
        if (!fn_soa_sparse) { err = "Missing kernel q4_q6_k_shortlist_tail_soa_f32"; return false; }
        int32_t n_tail  = v_eff;
        int32_t out_off = 0;
        const uint32_t gx = static_cast<uint32_t>((n_tail + 3) / 4);
        void* p[] = { &d_output_weight, &d_row_indices_, &d_x, &d_logits_shortlist,
                      &K, &n_tail, &out_off, &v_eff };
        if (!cuda.launch_kernel(fn_soa_sparse, gx, static_cast<uint32_t>(M), 1, 128, 1, 1, 0, p, stream)) {
            err = "Launch failed for unpermuted SoA q4_q6_k_shortlist_tail_soa_f32";
            return false;
        }
        return true;
    }

    // 3. Raw GGML AoS compatibility path (`is_soa == false`): single zero-extra-VRAM sparse launch
    if (!ensure_row_idx_buf(shortlist_packed_rows_)) return false;
    CUfunction_t fn_aos = cuda.get_kernel("q4_q6_k_shortlist_sparse_aos_f32");
    if (!fn_aos) { err = "Missing kernel q4_q6_k_shortlist_sparse_aos_f32"; return false; }
    const uint32_t gx = static_cast<uint32_t>((v_eff + 3) / 4);
    void* p[] = { &d_output_weight, &d_row_indices_, &d_x, &d_logits_shortlist, &K, &v_eff };
    if (!cuda.launch_kernel(fn_aos, gx, static_cast<uint32_t>(M), 1, 128, 1, 1, 0, p, stream)) {
        err = "Launch failed for q4_q6_k_shortlist_sparse_aos_f32";
        return false;
    }
    return true;
}

// ============================================================================
// 3. 5-Domain MTP Shortlist Ablation Decision Protocol (Spec §5.4)
// ============================================================================

MtpAblationDecision evaluate_mtp_shortlist_ablation(
    const std::vector<MtpAblationCandidate>& candidates)
{
    MtpAblationDecision dec{};
    dec.selected_k_static     = MTP_VOCAB_FULL;
    dec.selected_n_max        = 3;
    dec.promoted_shortlist    = false;
    dec.rationale             = "No shortlist candidate passed Spec §5.4 gates; keeping full 248,320 vocab.";

    double best_mean_gain = -1e9;
    for (const auto& c : candidates) {
        if (c.k_static >= MTP_VOCAB_FULL || c.domains.empty()) continue;

        bool   all_gate49_ok = true;
        double sum_gain_pct  = 0.0;
        double worst_gain    = std::numeric_limits<double>::infinity();

        for (const auto& d : c.domains) {
            if (!d.gate49_exact_match || d.baseline_e2e_tok_s <= 0.0) {
                all_gate49_ok = false;
                break;
            }
            const double gain_pct = (d.e2e_tok_s - d.baseline_e2e_tok_s) / d.baseline_e2e_tok_s * 100.0;
            sum_gain_pct += gain_pct;
            if (gain_pct < worst_gain) worst_gain = gain_pct;
        }
        if (!all_gate49_ok) continue;

        const double mean_gain = sum_gain_pct / static_cast<double>(c.domains.size());
        // Spec §5.4 hard promotion gate: mean E2E >= +8.0% AND every single domain >= -1.0%
        if (mean_gain >= 8.0 && worst_gain >= -1.0 && mean_gain > best_mean_gain) {
            best_mean_gain            = mean_gain;
            dec.selected_k_static     = c.k_static;
            dec.selected_n_max        = c.n_max;
            dec.mean_e2e_gain_pct     = mean_gain;
            dec.worst_domain_gain_pct = worst_gain;
            dec.promoted_shortlist    = true;
            std::ostringstream oss;
            oss << "Promoted K_static=" << c.k_static << " (n_max=" << c.n_max
                << "): Gate 4.9 100% PASS on all " << c.domains.size()
                << " domains, mean E2E +" << mean_gain << "% (>= +8%), worst domain "
                << worst_gain << "% (>= -1%).";
            dec.rationale = oss.str();
        }
    }
    return dec;
}

// ============================================================================
// 4. Batched M = K + 1 Lossless MTP Verification (100.00% Full-248K Equivalence)
// ============================================================================

MtpVerifyOutcome verify_mtp_batch_greedy(
    const float* trunk_logits_batch,
    uint32_t n_vocab,
    const std::vector<int32_t>& draft_tokens,
    uint32_t verify_start_pos,
    int32_t eos_token_id,
    int32_t ple_eos_token_id,
    uint32_t max_emit_remaining)
{
    MtpVerifyOutcome out{};
    const size_t K = draft_tokens.size();
    const size_t M = 1 + K;
    out.emitted_tokens.reserve(M);

    for (size_t j = 0; j < M; ++j) {
        const float* row_logits = trunk_logits_batch + j * static_cast<size_t>(n_vocab);
        const int32_t tok = exact_argmax_full_vocab(row_logits, n_vocab);
        out.emitted_tokens.push_back(tok);
        out.n_accepted       = static_cast<uint32_t>(j + 1);
        out.next_input_token = tok;

        if (tok == eos_token_id || tok == ple_eos_token_id) {
            out.hit_eos = true;
            break;
        }
        if (out.emitted_tokens.size() >= max_emit_remaining) {
            break;
        }
        if (j < K && tok == draft_tokens[j]) {
            ++out.accepted_drafts;
            continue;
        }
        break; // First mismatch -> stop immediately (Gate 4.9 == 100.00% lossless!)
    }

    out.new_seq_pos      = verify_start_pos + out.n_accepted;
    out.mtp_kv_trunc_len = verify_start_pos + 1u;
    return out;
}

MtpVerifyOutcome verify_mtp_batch_stochastic(
    const float* trunk_logits_batch,
    const float* draft_probs_at_tokens,
    const float* draft_full_probs_opt,
    uint32_t n_vocab,
    const std::vector<int32_t>& draft_tokens,
    uint32_t verify_start_pos,
    float temperature,
    int32_t eos_token_id,
    int32_t ple_eos_token_id,
    uint32_t max_emit_remaining,
    uint64_t& rng_state)
{
    if (temperature <= 0.0f) {
        return verify_mtp_batch_greedy(trunk_logits_batch, n_vocab, draft_tokens,
                                       verify_start_pos, eos_token_id, ple_eos_token_id, max_emit_remaining);
    }

    MtpVerifyOutcome out{};
    const size_t K = draft_tokens.size();
    out.emitted_tokens.reserve(1 + K);

    std::vector<double> p_trunk;
    std::vector<double> residual;
    bool all_accepted = true;

    for (size_t j = 0; j < K; ++j) {
        const float* row_logits = trunk_logits_batch + j * static_cast<size_t>(n_vocab);
        compute_softmax_f64(row_logits, n_vocab, temperature, p_trunk);

        const int32_t d_tok = draft_tokens[j];
        const double  p_d   = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < n_vocab)
                                  ? p_trunk[static_cast<size_t>(d_tok)] : 0.0;
        const double  q_d   = (draft_probs_at_tokens && draft_probs_at_tokens[j] > 0.0f)
                                  ? static_cast<double>(draft_probs_at_tokens[j]) : 1.0;

        const double accept_prob = std::min(1.0, p_d / q_d);
        if (rand_u01(rng_state) < accept_prob) {
            out.emitted_tokens.push_back(d_tok);
            ++out.accepted_drafts;
            out.n_accepted       = static_cast<uint32_t>(j + 1);
            out.next_input_token = d_tok;
            if (d_tok == eos_token_id || d_tok == ple_eos_token_id) {
                out.hit_eos  = true;
                all_accepted = false;
                break;
            }
            if (out.emitted_tokens.size() >= max_emit_remaining) {
                all_accepted = false;
                break;
            }
        } else {
            // Rejected: sample from exact residual distribution norm(max(0, p_trunk - q_draft))
            int32_t corr_tok = -1;
            if (draft_full_probs_opt) {
                const float* q_row = draft_full_probs_opt + j * static_cast<size_t>(n_vocab);
                residual.resize(n_vocab);
                double sum_r = 0.0;
                for (uint32_t i = 0; i < n_vocab; ++i) {
                    const double diff = std::max(0.0, p_trunk[i] - static_cast<double>(q_row[i]));
                    residual[i] = diff;
                    sum_r += diff;
                }
                if (sum_r > 0.0) {
                    const double inv_r = 1.0 / sum_r;
                    for (uint32_t i = 0; i < n_vocab; ++i) residual[i] *= inv_r;
                    corr_tok = sample_categorical(residual, rng_state);
                } else {
                    corr_tok = sample_categorical(p_trunk, rng_state);
                }
            } else {
                corr_tok = sample_categorical(p_trunk, rng_state);
            }
            out.emitted_tokens.push_back(corr_tok);
            out.n_accepted       = static_cast<uint32_t>(j + 1);
            out.next_input_token = corr_tok;
            if (corr_tok == eos_token_id || corr_tok == ple_eos_token_id) {
                out.hit_eos = true;
            }
            all_accepted = false;
            break;
        }
    }

    // Bonus token at position K when all K drafts were accepted and limit not reached
    if (all_accepted && out.emitted_tokens.size() < max_emit_remaining) {
        const float* bonus_logits = trunk_logits_batch + K * static_cast<size_t>(n_vocab);
        compute_softmax_f64(bonus_logits, n_vocab, temperature, p_trunk);
        const int32_t bonus_tok = sample_categorical(p_trunk, rng_state);
        out.emitted_tokens.push_back(bonus_tok);
        out.n_accepted       = static_cast<uint32_t>(K + 1);
        out.next_input_token = bonus_tok;
        if (bonus_tok == eos_token_id || bonus_tok == ple_eos_token_id) {
            out.hit_eos = true;
        }
    }

    out.new_seq_pos      = verify_start_pos + out.n_accepted;
    out.mtp_kv_trunc_len = verify_start_pos + 1u;
    return out;
}

// ============================================================================
// 5. 2-Way / N-Way Continuous-Batching Decode Planner (BatchDecodePlan)
// ============================================================================

BatchExpertDedupStats analyze_batch_expert_dedup(
    const int32_t* top_ids,
    uint32_t m_total,
    uint32_t k_used,
    uint32_t n_expert)
{
    BatchExpertDedupStats st{};
    st.raw_expert_reads = m_total * k_used;
    if (!top_ids || st.raw_expert_reads == 0 || n_expert == 0) return st;

    std::vector<uint8_t> seen(n_expert, 0);
    uint32_t uniq = 0;
    for (uint32_t i = 0; i < st.raw_expert_reads; ++i) {
        const int32_t eid = top_ids[i];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_expert && seen[static_cast<size_t>(eid)] == 0) {
            seen[static_cast<size_t>(eid)] = 1;
            ++uniq;
        }
    }
    st.unique_experts_read = uniq;
    st.dedup_bandwidth_saving_pct =
        (1.0 - static_cast<double>(uniq) / static_cast<double>(st.raw_expert_reads)) * 100.0;
    return st;
}

bool verify_batch_plan_slot_isolation(
    const BatchDecodePlan& plan,
    uint32_t max_batch_m,
    std::string& err)
{
    if (plan.total_batch_tokens != plan.tokens.size()) {
        err = "total_batch_tokens != tokens.size()";
        return false;
    }
    if (plan.total_batch_tokens > max_batch_m) {
        err = "total_batch_tokens exceeds max_batch_m";
        return false;
    }
    if (plan.total_batch_tokens == 0) return true;

    if (plan.dense_weight_reads_per_step != 1u) {
        err = "dense_weight_reads_per_step must equal 1 for single-read batch amortization";
        return false;
    }
    // WDDM 200 Hz anti-preemption slice rule (PHASE2_KERNEL_AND_REPACK_SPEC.md §1.5)
    const uint32_t want_slices = (plan.total_batch_tokens <= 1u) ? 2u : 4u;
    if (plan.lm_head_wddm_slices != want_slices) {
        err = "lm_head_wddm_slices violates Spec §1.5 (2 for M=1, 4 for M>=2)";
        return false;
    }

    std::unordered_set<int32_t>  seen_slots;
    std::unordered_set<uint32_t> seen_gdn;
    std::unordered_set<uint32_t> seen_kv;
    std::unordered_set<uint32_t> seen_ple;
    uint32_t total_slice_rows = 0;

    for (const auto& sl : plan.slot_slices) {
        if (sl.batch_row_count == 0) {
            err = "Empty BatchSlotSlice";
            return false;
        }
        if (sl.batch_row_begin != total_slice_rows) {
            err = "Non-contiguous BatchSlotSlice ranges";
            return false;
        }
        if (!seen_slots.insert(sl.slot_id).second) {
            err = "Duplicate slot_id in BatchDecodePlan";
            return false;
        }
        if (sl.batch_row_begin + sl.batch_row_count > plan.total_batch_tokens) {
            err = "BatchSlotSlice out of bounds";
            return false;
        }

        const auto& first_tok = plan.tokens[sl.batch_row_begin];
        if (!seen_gdn.insert(first_tok.gdn_state_slot).second) {
            err = "Cross-slot GDN state slot aliasing detected!";
            return false;
        }
        if (!seen_kv.insert(first_tok.kv_block_table_id).second) {
            err = "Cross-slot QSA KV block table aliasing detected!";
            return false;
        }
        if (!seen_ple.insert(first_tok.ple_conv_slot).second) {
            err = "Cross-slot PLE conv state slot aliasing detected!";
            return false;
        }

        for (uint32_t k = 0; k < sl.batch_row_count; ++k) {
            const uint32_t row = sl.batch_row_begin + k;
            const auto& te = plan.tokens[row];
            if (te.batch_row != row) {
                err = "BatchTokenEntry.batch_row mismatch";
                return false;
            }
            if (te.slot_id != sl.slot_id || te.request_id != sl.request_id) {
                err = "BatchTokenEntry slot_id/request_id mismatch";
                return false;
            }
            if (te.gdn_state_slot != first_tok.gdn_state_slot ||
                te.kv_block_table_id != first_tok.kv_block_table_id ||
                te.ple_conv_slot != first_tok.ple_conv_slot) {
                err = "Intra-slot state handle drift";
                return false;
            }
            if (te.seq_pos != sl.start_seq_pos + k) {
                err = "Intra-slot seq_pos non-consecutive";
                return false;
            }
            if (k == 0 && te.is_speculative_draft) {
                err = "First token in slot slice must be committed anchor (not draft)";
                return false;
            }
            if (k > 0) {
                if (!te.is_speculative_draft || te.draft_index_in_slot != k) {
                    err = "Speculative draft token metadata mismatch";
                    return false;
                }
                // Verify strict intra-slot PLE predecessor chain (ZERO cross-slot leakage!)
                const auto& prev_te = plan.tokens[row - 1];
                if (te.prev1_token != prev_te.token_id || te.prev2_token != prev_te.prev1_token) {
                    err = "PLE predecessor chain broken or leaked across slots!";
                    return false;
                }
            }
        }
        total_slice_rows += sl.batch_row_count;
    }

    if (total_slice_rows != plan.total_batch_tokens) {
        err = "Sum of slot_slices.batch_row_count != total_batch_tokens";
        return false;
    }
    return true;
}

ContinuousBatchScheduler::ContinuousBatchScheduler(uint32_t max_slots, uint32_t max_batch_m)
    : max_slots_(std::max<uint32_t>(1u, std::min<uint32_t>(max_slots, MAX_BATCH_M_HARD))),
      max_batch_m_(std::max<uint32_t>(1u, std::min<uint32_t>(max_batch_m, MAX_BATCH_M_HARD)))
{
    if (max_batch_m_ < max_slots_) max_batch_m_ = max_slots_;
    slots_.resize(max_slots_);
    for (uint32_t s = 0; s < max_slots_; ++s) {
        slots_[s].slot_id           = static_cast<int32_t>(s);
        slots_[s].state             = SlotState::FREE;
        slots_[s].gdn_state_slot    = s;
        slots_[s].kv_block_table_id = s;
        slots_[s].ple_conv_slot     = s;
    }
}

int32_t ContinuousBatchScheduler::admit_request(uint64_t request_id,
                                                const std::vector<int32_t>& prompt_tokens,
                                                int32_t first_generated_token,
                                                uint32_t max_tokens,
                                                uint32_t max_ctx,
                                                bool mtp_enabled,
                                                uint32_t mtp_draft_k,
                                                std::string& err)
{
    if (prompt_tokens.empty()) {
        err = "Cannot admit request with empty prompt_tokens";
        return -1;
    }
    for (uint32_t s = 0; s < max_slots_; ++s) {
        if (slots_[s].state == SlotState::FREE) {
            SequenceSlot& sl = slots_[s];
            sl.request_id     = request_id;
            sl.state          = (max_tokens > 1 && prompt_tokens.size() < max_ctx)
                                    ? SlotState::DECODING : SlotState::FINISHED;
            sl.seq_pos        = static_cast<uint32_t>(prompt_tokens.size());
            sl.last_token     = first_generated_token;
            sl.prev1_token    = prompt_tokens.back();
            sl.prev2_token    = (prompt_tokens.size() >= 2) ? prompt_tokens[prompt_tokens.size() - 2] : -1;
            sl.emitted_tokens = 1; // first_generated_token already emitted from prefill logits
            sl.max_tokens     = max_tokens;
            sl.max_ctx        = max_ctx;
            sl.mtp_enabled    = mtp_enabled;
            sl.mtp_draft_k    = mtp_enabled ? std::min<uint32_t>(mtp_draft_k, 3u) : 0u;
            sl.pending_drafts.clear();
            // State handles strictly stay tied 1:1 to slot index s (ZERO aliasing!)
            sl.gdn_state_slot    = s;
            sl.kv_block_table_id = s;
            sl.ple_conv_slot     = s;
            return static_cast<int32_t>(s);
        }
    }
    err = "No free continuous-batching slots available";
    return -1;
}

bool ContinuousBatchScheduler::set_slot_drafts(int32_t slot_id,
                                               const std::vector<int32_t>& drafts,
                                               std::string& err)
{
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= max_slots_) {
        err = "Invalid slot_id";
        return false;
    }
    SequenceSlot& sl = slots_[static_cast<size_t>(slot_id)];
    if (sl.state != SlotState::DECODING) {
        err = "Slot is not in DECODING state";
        return false;
    }
    sl.pending_drafts = drafts;
    if (sl.pending_drafts.size() > sl.mtp_draft_k) {
        sl.pending_drafts.resize(sl.mtp_draft_k);
    }
    return true;
}

BatchDecodePlan ContinuousBatchScheduler::build_decode_plan() {
    BatchDecodePlan plan{};
    plan.step_id                     = ++step_seq_;
    plan.dense_weight_reads_per_step = 1u;

    // Count active DECODING slots first so every active slot is guaranteed its committed anchor token
    std::vector<uint32_t> active;
    active.reserve(max_slots_);
    for (uint32_t s = 0; s < max_slots_; ++s) {
        if (slots_[s].state == SlotState::DECODING &&
            slots_[s].emitted_tokens < slots_[s].max_tokens &&
            slots_[s].seq_pos < slots_[s].max_ctx) {
            active.push_back(s);
        }
    }
    if (active.empty()) {
        plan.lm_head_wddm_slices = 2u;
        return plan;
    }

    // Remaining token budget for speculative drafts beyond 1 committed anchor per active slot
    uint32_t draft_budget = (max_batch_m_ > active.size())
                                ? static_cast<uint32_t>(max_batch_m_ - active.size()) : 0u;
    const uint32_t fair_drafts_per_slot =
        active.empty() ? 0u : std::max<uint32_t>(1u, draft_budget / static_cast<uint32_t>(active.size()));

    for (uint32_t s : active) {
        const SequenceSlot& sl = slots_[s];
        const uint32_t row_begin = static_cast<uint32_t>(plan.tokens.size());

        // 1. Committed anchor token (last_token at sl.seq_pos)
        BatchTokenEntry anchor{};
        anchor.batch_row            = row_begin;
        anchor.slot_id              = sl.slot_id;
        anchor.request_id           = sl.request_id;
        anchor.token_id             = sl.last_token;
        anchor.seq_pos              = sl.seq_pos;
        anchor.prev1_token          = sl.prev1_token;
        anchor.prev2_token          = sl.prev2_token;
        anchor.gdn_state_slot       = sl.gdn_state_slot;
        anchor.kv_block_table_id    = sl.kv_block_table_id;
        anchor.ple_conv_slot        = sl.ple_conv_slot;
        anchor.is_speculative_draft = false;
        anchor.draft_index_in_slot  = 0;
        plan.tokens.push_back(anchor);

        // 2. Optional speculative drafts for THIS slot (strictly bounded by ctx, max_tokens & batch budget)
        uint32_t n_drafts = 0;
        if (sl.mtp_enabled && !sl.pending_drafts.empty() && draft_budget > 0) {
            const uint32_t rem_ctx = (sl.max_ctx > sl.seq_pos + 1u) ? (sl.max_ctx - sl.seq_pos - 1u) : 0u;
            const uint32_t rem_tok = (sl.max_tokens > sl.emitted_tokens + 1u)
                                         ? (sl.max_tokens - sl.emitted_tokens - 1u) : 0u;
            n_drafts = static_cast<uint32_t>(sl.pending_drafts.size());
            n_drafts = std::min(n_drafts, std::min(rem_ctx, rem_tok));
            n_drafts = std::min(n_drafts, std::min(draft_budget, fair_drafts_per_slot));
        }

        int32_t cur_prev1 = sl.last_token;
        int32_t cur_prev2 = sl.prev1_token;
        for (uint32_t d = 0; d < n_drafts; ++d) {
            BatchTokenEntry de{};
            de.batch_row            = static_cast<uint32_t>(plan.tokens.size());
            de.slot_id              = sl.slot_id;
            de.request_id           = sl.request_id;
            de.token_id             = sl.pending_drafts[d];
            de.seq_pos              = sl.seq_pos + 1u + d;
            de.prev1_token          = cur_prev1;
            de.prev2_token          = cur_prev2;
            de.gdn_state_slot       = sl.gdn_state_slot;
            de.kv_block_table_id    = sl.kv_block_table_id;
            de.ple_conv_slot        = sl.ple_conv_slot;
            de.is_speculative_draft = true;
            de.draft_index_in_slot  = d + 1u;
            plan.tokens.push_back(de);

            cur_prev2 = cur_prev1;
            cur_prev1 = sl.pending_drafts[d];
            --draft_budget;
            plan.uses_speculative_verify = true;
        }

        BatchSlotSlice slice{};
        slice.slot_id         = sl.slot_id;
        slice.request_id      = sl.request_id;
        slice.batch_row_begin = row_begin;
        slice.batch_row_count = 1u + n_drafts;
        slice.start_seq_pos   = sl.seq_pos;
        plan.slot_slices.push_back(slice);
    }

    plan.total_batch_tokens  = static_cast<uint32_t>(plan.tokens.size());
    plan.active_slot_count   = static_cast<uint32_t>(plan.slot_slices.size());
    // WDDM 200 Hz anti-preemption slice count (PHASE2_KERNEL_AND_REPACK_SPEC.md §1.5)
    plan.lm_head_wddm_slices = (plan.total_batch_tokens <= 1u) ? 2u : 4u;
    return plan;
}

bool ContinuousBatchScheduler::commit_slot_step(int32_t slot_id,
                                                const std::vector<int32_t>& emitted_tokens,
                                                bool hit_eos,
                                                std::string& err)
{
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= max_slots_) {
        err = "Invalid slot_id";
        return false;
    }
    SequenceSlot& sl = slots_[static_cast<size_t>(slot_id)];
    if (sl.state != SlotState::DECODING) {
        err = "Cannot commit step on non-DECODING slot";
        return false;
    }
    if (emitted_tokens.empty()) {
        err = "commit_slot_step requires at least 1 emitted token";
        return false;
    }

    // Advance ONLY this slot's isolated sequence state!
    // Each committed trunk step consumed input `sl.last_token` (then drafts[0..n-2]) and emitted `emitted_tokens`.
    // Therefore the token fed into the NEXT step is `emitted_tokens.back()`, and its immediate predecessors
    // in the sequence are the inputs processed in this step:
    //   - if n_emitted == 1: inputs = [sl.last_token] -> new prev2 = old prev1, new prev1 = old last_token
    //   - if n_emitted >= 2: inputs = [sl.last_token, emitted[0], ..., emitted[n-2]]
    //                        -> new prev2 = input[n-2], new prev1 = input[n-1] = emitted[n-2]
    const size_t n = emitted_tokens.size();
    if (n == 1) {
        sl.prev2_token = sl.prev1_token;
        sl.prev1_token = sl.last_token;
    } else {
        sl.prev2_token = (n == 2) ? sl.last_token : emitted_tokens[n - 3];
        sl.prev1_token = emitted_tokens[n - 2];
    }
    sl.last_token      = emitted_tokens.back();
    sl.seq_pos        += static_cast<uint32_t>(n);
    sl.emitted_tokens += static_cast<uint32_t>(n);
    sl.pending_drafts.clear();

    if (hit_eos || sl.emitted_tokens >= sl.max_tokens || sl.seq_pos >= sl.max_ctx) {
        sl.state = SlotState::FINISHED;
    }
    return true;
}

bool ContinuousBatchScheduler::release_slot(int32_t slot_id) {
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= max_slots_) return false;
    SequenceSlot& sl = slots_[static_cast<size_t>(slot_id)];
    sl.request_id     = 0;
    sl.state          = SlotState::FREE;
    sl.seq_pos        = 0;
    sl.last_token     = -1;
    sl.prev1_token    = -1;
    sl.prev2_token    = -1;
    sl.emitted_tokens = 0;
    sl.max_tokens     = 0;
    sl.mtp_enabled    = false;
    sl.mtp_draft_k    = 0;
    sl.pending_drafts.clear();
    return true;
}

uint32_t ContinuousBatchScheduler::active_slots() const noexcept {
    uint32_t c = 0;
    for (const auto& sl : slots_) {
        if (sl.state == SlotState::DECODING || sl.state == SlotState::PREFILLING) ++c;
    }
    return c;
}

const SequenceSlot* ContinuousBatchScheduler::get_slot(int32_t slot_id) const noexcept {
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= max_slots_) return nullptr;
    return &slots_[static_cast<size_t>(slot_id)];
}

} // namespace qwen4
