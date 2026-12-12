#include "qwen4/prefill_sched.h"
#include "qwen4/het_pool.h"
#include "qwen4/ops_cpu.h"
#include "qwen4/ops_cpu_avx2.h"
#include "qwen4/q4pack.h"
#include "qwen4/quant_tables.h"
#include "qwen4/thread_pool.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#define Q4_PREFILL_AVX2_STREAM 1
#else
#define Q4_PREFILL_AVX2_STREAM 0
#endif

namespace qwen4 {

namespace {

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline int32_t ceil_div_i32(int32_t a, int32_t b) noexcept {
    return (a + b - 1) / b;
}

inline float round_f32_to_bf16_f32(float v) noexcept {
    return bf16_to_fp32(fp32_to_bf16(v));
}

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// Compute exact FLOPs for one SwiGLU expert processing M_e tokens:
// gate (K*N) + up (K*N) + down (N*K) = 3 matrices * 2 FLOPs/MAC * M_e * n_embd * n_ff_exp.
inline double expert_swiglu_flops(uint32_t M_e, uint32_t n_embd, uint32_t n_ff_exp) noexcept {
    return 6.0 * static_cast<double>(M_e) * static_cast<double>(n_embd) * static_cast<double>(n_ff_exp);
}

// Exact analytical CPU execution time (ms) for one expert with M_e tokens on i5-14600KF.
inline double estimate_cpu_expert_ms(uint32_t M_e,
                                     uint64_t triple_bytes,
                                     uint32_t n_embd,
                                     uint32_t n_ff_exp,
                                     const PrefillHardwareProfile& hw) noexcept {
    const double t_bw_ms      = static_cast<double>(triple_bytes) / (hw.ddr5_gbps * 1e6);
    const double t_compute_ms = expert_swiglu_flops(M_e, n_embd, n_ff_exp) / (hw.cpu_fp32_gflops * 1e6);
    return std::max(t_bw_ms, t_compute_ms);
}

// Resolves host pointer for cold expert `eid`: prefers zero-duplication per-expert pointer table
// (`h_cold_*_ptrs[eid]`) when provided, falling back to contiguous `base + eid * stride_bytes`.
inline const uint8_t* resolve_cold_expert_ptr(const uint8_t* const* cold_ptrs,
                                              const uint8_t* base,
                                              uint64_t stride_bytes,
                                              int32_t eid) noexcept {
    if (cold_ptrs) return cold_ptrs[eid];
    return base ? (base + static_cast<size_t>(eid) * stride_bytes) : nullptr;
}

// Non-temporal AVX2 streaming copy into 128B-aligned CUDA pinned staging slabs:
// Eliminates RFO read-for-ownership traffic (-33% DDR5 bandwidth!) and prevents 41.25 MiB slab
// writes from evicting concurrent run_cpu_experts() working sets out of the 24 MiB L3 cache!
// Caller MUST execute `fence_stream_stores()` after all streaming writes before CUDA H2D DMA.
inline void memcpy_stream_to_pinned(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
#if Q4_PREFILL_AVX2_STREAM
    // Align dst up to 32 B (normally already 128 B aligned from cuMemHostAlloc + align_up_u64(128))
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const size_t head = (32u - (addr & 31u)) & 31u;
    if (nbytes < 256u || head >= nbytes) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    if (head > 0) {
        std::memcpy(dst, src, head);
        dst    += head;
        src    += head;
        nbytes -= head;
    }
    size_t i = 0;
    for (; i + 128u <= nbytes; i += 128u) {
        if (i + 576u < nbytes) {
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 512u), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 576u), _MM_HINT_NTA);
        }
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i +  0u));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i +  0u), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
    }
    for (; i + 32u <= nbytes; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
    if (i < nbytes) {
        std::memcpy(dst + i, src + i, nbytes - i);
    }
#else
    std::memcpy(dst, src, nbytes);
#endif
}

inline void fence_stream_stores() noexcept {
#if Q4_PREFILL_AVX2_STREAM
    _mm_sfence();
#endif
}

// Dedicated 1-background-worker helper (2 threads total with caller) strictly independent of
// PersistentThreadPool (which concurrently runs run_cpu_experts()!) and 0% CPU when idle!
class DedicatedSlabPackWorker {
public:
    static DedicatedSlabPackWorker& instance() {
        static DedicatedSlabPackWorker inst;
        return inst;
    }

    // Runs `worker_fn()` on the dedicated helper thread concurrently with `caller_fn()` on the
    // calling thread, joining cleanly before returning (0 thread-spawn overhead per slab,
    // serialized across multiple callers via call_mu_).
    void run_2way(std::function<void()> worker_fn, const std::function<void()>& caller_fn) {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) {
                worker_ = std::thread([this]() { loop(); });
                started_ = true;
            }
            task_ = std::move(worker_fn);
            busy_ = true;
        }
        cv_work_.notify_one();
        struct JoinGuard {
            DedicatedSlabPackWorker* self;
            ~JoinGuard() {
                std::unique_lock<std::mutex> lk(self->mu_);
                self->cv_done_.wait(lk, [&]() { return !self->busy_; });
            }
        } guard{this};
        caller_fn();
    }

    ~DedicatedSlabPackWorker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
        }
        cv_work_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

private:
    DedicatedSlabPackWorker() = default;

    void loop() {
        while (true) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return busy_ || stop_; });
                if (stop_ && !busy_) return;
                fn = std::move(task_);
            }
            if (fn) fn();
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex              call_mu_;
    std::mutex              mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void()>   task_;
    std::thread             worker_;
    bool                    started_ = false;
    bool                    busy_    = false;
    bool                    stop_    = false;
};

// Generic 0-ULP .q4pack v2 SoA CPU matmul fallback for any quantized type not in
// cpu_avx2::soa_supported_type (e.g. Q5_K / Q6_K / IQ4_XS) or non-32-multiple shapes.
inline void matmul_soa_generic_cpu(GGMLType w_type,
                                   const uint8_t* W_soa,
                                   const float* X,
                                   float* Y,
                                   int64_t K,
                                   int64_t N,
                                   int64_t M,
                                   int n_threads) {
    if (!is_q4pack_supported_type(w_type)) {
        matmul_cpu(w_type, W_soa, X, Y, K, N, M, n_threads);
        return;
    }
    auto worker = [&](int64_t r0, int64_t r1) {
        std::vector<float> w_row(static_cast<size_t>(K));
        for (int64_t n = r0; n < r1; ++n) {
            if (!dequantize_soa_row(w_type, W_soa, K, N, n, w_row.data())) {
                std::fill(w_row.begin(), w_row.end(), 0.0f);
            }
            for (int64_t m = 0; m < M; ++m) {
                const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    acc = std::fmaf(w_row[static_cast<size_t>(k)], xm[static_cast<size_t>(k)], acc);
                }
                Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
            }
        }
    };
    if (n_threads <= 1 || N < 64) {
        worker(0, N);
        return;
    }
    PersistentThreadPool::instance().parallel_for(N, n_threads, worker);
}

} // namespace

// ============================================================================
// Mode Parsers & Kernel Name Lookups
// ============================================================================

bool parse_prefill_tc_mode(const std::string& s, PrefillTcMode& out) noexcept {
    if (s == "fp32" || s == "f32" || s == "FP32" || s == "F32") {
        out = PrefillTcMode::FP32;
        return true;
    }
    if (s == "bf16" || s == "bf16tc" || s == "BF16" || s == "BF16_TC") {
        out = PrefillTcMode::BF16_TC;
        return true;
    }
    if (s == "split_bf16" || s == "split-bf16" || s == "sbf16" || s == "sbf16tc" ||
        s == "SPLIT_BF16" || s == "SBF16") {
        out = PrefillTcMode::SPLIT_BF16;
        return true;
    }
    if (s == "selective_bf16" || s == "selective-bf16" || s == "selective" ||
        s == "SELECTIVE_BF16") {
        out = PrefillTcMode::SELECTIVE_BF16;
        return true;
    }
    return false;
}

const char* prefill_tc_mode_name(PrefillTcMode mode) noexcept {
    switch (mode) {
        case PrefillTcMode::BF16_TC:        return "bf16";
        case PrefillTcMode::SPLIT_BF16:     return "split_bf16";
        case PrefillTcMode::SELECTIVE_BF16: return "selective_bf16";
        case PrefillTcMode::FP32:
        default:                            return "fp32";
    }
}

PrefillTcMode resolve_effective_tc_mode(PrefillTcMode mode, PrefillProjKind proj) noexcept {
    if (mode != PrefillTcMode::SELECTIVE_BF16) return mode;
    switch (proj) {
        case PrefillProjKind::HEAVY_MOE_FFN:
        case PrefillProjKind::HEAVY_ATTN_QKV_OUT:
            return PrefillTcMode::BF16_TC;    // 96% FLOPs -> 27.27 TFLOPS 1-term BF16-TC(F32)
        case PrefillProjKind::SENSITIVE_HC:
        case PrefillProjKind::SENSITIVE_SSM_CTRL:
        case PrefillProjKind::SENSITIVE_INDEXER:
            return PrefillTcMode::SPLIT_BF16; // <4% sensitive control -> 15-16b mantissa KL ~ 1e-7
        case PrefillProjKind::SENSITIVE_ROUTER:
        case PrefillProjKind::SENSITIVE_LM_HEAD:
        default:
            return PrefillTcMode::FP32;       // Exact FP32 router & output logits
    }
}

const char* prefill_route_mode_name(PrefillRouteMode mode) noexcept {
    switch (mode) {
        case PrefillRouteMode::CPU_ONLY_14T:          return "cpu_only_14t";
        case PrefillRouteMode::HYBRID_SINGLE_SLAB:    return "hybrid_single_slab";
        case PrefillRouteMode::PINGPONG_2X41M_CO_CPU: return "pingpong_2x41m_co_cpu";
        default:                                      return "unknown";
    }
}

const char* prefill_dense_kernel_name(GGMLType type, PrefillTcMode mode, bool is_soa) noexcept {
    // Under SELECTIVE_BF16, default heavy dense dispatch resolves to 1-term BF16_TC
    // (callers resolve sensitive control projections via resolve_effective_tc_mode first!).
    const PrefillTcMode eff = resolve_effective_tc_mode(mode, PrefillProjKind::HEAVY_ATTN_QKV_OUT);
    if (type == GGMLType::BF16) {
        if (eff == PrefillTcMode::BF16_TC)    return "q4_bf16tc_dense_bf16";
        if (eff == PrefillTcMode::SPLIT_BF16) return "q4_sbf16tc_dense_bf16";
        return "q4_fp32_dense_bf16";
    }
    if (eff == PrefillTcMode::SPLIT_BF16) {
        if (is_soa) {
            switch (type) {
                case GGMLType::Q8_0:    return "q4_sbf16tc_soa_q8_0";
                case GGMLType::Q4_K:    return "q4_sbf16tc_soa_q4_k";
                case GGMLType::Q5_K:    return "q4_sbf16tc_soa_q5_k";
                case GGMLType::Q6_K:    return "q4_sbf16tc_soa_q6_k";
                case GGMLType::IQ4_XS:  return "q4_sbf16tc_soa_iq4_xs";
                case GGMLType::IQ3_S:   return "q4_sbf16tc_soa_iq3_s";
                case GGMLType::IQ3_XXS: return "q4_sbf16tc_soa_iq3_xxs";
                case GGMLType::IQ2_S:   return "q4_sbf16tc_soa_iq2_s";
                case GGMLType::IQ2_XS:  return "q4_sbf16tc_soa_iq2_xs";
                case GGMLType::IQ2_XXS: return "q4_sbf16tc_soa_iq2_xxs";
                case GGMLType::IQ1_M:   return "q4_sbf16tc_soa_iq1_m";
                default:                return nullptr;
            }
        } else {
            switch (type) {
                case GGMLType::Q8_0:    return "q4_sbf16tc_aos_q8_0";
                case GGMLType::Q4_K:    return "q4_sbf16tc_aos_q4_k";
                case GGMLType::Q5_K:    return "q4_sbf16tc_aos_q5_k";
                case GGMLType::Q6_K:    return "q4_sbf16tc_aos_q6_k";
                case GGMLType::IQ4_XS:  return "q4_sbf16tc_aos_iq4_xs";
                case GGMLType::IQ3_S:   return "q4_sbf16tc_aos_iq3_s";
                case GGMLType::IQ3_XXS: return "q4_sbf16tc_aos_iq3_xxs";
                case GGMLType::IQ2_S:   return "q4_sbf16tc_aos_iq2_s";
                case GGMLType::IQ2_XS:  return "q4_sbf16tc_aos_iq2_xs";
                case GGMLType::IQ2_XXS: return "q4_sbf16tc_aos_iq2_xxs";
                case GGMLType::IQ1_M:   return "q4_sbf16tc_aos_iq1_m";
                default:                return nullptr;
            }
        }
    }
    if (eff == PrefillTcMode::BF16_TC) {
        if (is_soa) {
            switch (type) {
                case GGMLType::Q8_0:    return "q4_bf16tc_soa_q8_0";
                case GGMLType::Q4_K:    return "q4_bf16tc_soa_q4_k";
                case GGMLType::Q5_K:    return "q4_bf16tc_soa_q5_k";
                case GGMLType::Q6_K:    return "q4_bf16tc_soa_q6_k";
                case GGMLType::IQ4_XS:  return "q4_bf16tc_soa_iq4_xs";
                case GGMLType::IQ3_S:   return "q4_bf16tc_soa_iq3_s";
                case GGMLType::IQ3_XXS: return "q4_bf16tc_soa_iq3_xxs";
                case GGMLType::IQ2_S:   return "q4_bf16tc_soa_iq2_s";
                case GGMLType::IQ2_XS:  return "q4_bf16tc_soa_iq2_xs";
                case GGMLType::IQ2_XXS: return "q4_bf16tc_soa_iq2_xxs";
                case GGMLType::IQ1_M:   return "q4_bf16tc_soa_iq1_m";
                default:                return nullptr;
            }
        } else {
            switch (type) {
                case GGMLType::Q8_0:    return "q4_bf16tc_aos_q8_0";
                case GGMLType::Q4_K:    return "q4_bf16tc_aos_q4_k";
                case GGMLType::Q5_K:    return "q4_bf16tc_aos_q5_k";
                case GGMLType::Q6_K:    return "q4_bf16tc_aos_q6_k";
                case GGMLType::IQ4_XS:  return "q4_bf16tc_aos_iq4_xs";
                case GGMLType::IQ3_S:   return "q4_bf16tc_aos_iq3_s";
                case GGMLType::IQ3_XXS: return "q4_bf16tc_aos_iq3_xxs";
                case GGMLType::IQ2_S:   return "q4_bf16tc_aos_iq2_s";
                case GGMLType::IQ2_XS:  return "q4_bf16tc_aos_iq2_xs";
                case GGMLType::IQ2_XXS: return "q4_bf16tc_aos_iq2_xxs";
                case GGMLType::IQ1_M:   return "q4_bf16tc_aos_iq1_m";
                default:                return nullptr;
            }
        }
    } else {
        if (is_soa) {
            switch (type) {
                case GGMLType::Q8_0:    return "q4_fp32_soa_q8_0";
                case GGMLType::Q4_K:    return "q4_fp32_soa_q4_k";
                case GGMLType::Q5_K:    return "q4_fp32_soa_q5_k";
                case GGMLType::Q6_K:    return "q4_fp32_soa_q6_k";
                case GGMLType::IQ4_XS:  return "q4_fp32_soa_iq4_xs";
                case GGMLType::IQ3_S:   return "q4_fp32_soa_iq3_s";
                case GGMLType::IQ3_XXS: return "q4_fp32_soa_iq3_xxs";
                case GGMLType::IQ2_S:   return "q4_fp32_soa_iq2_s";
                case GGMLType::IQ2_XS:  return "q4_fp32_soa_iq2_xs";
                case GGMLType::IQ2_XXS: return "q4_fp32_soa_iq2_xxs";
                case GGMLType::IQ1_M:   return "q4_fp32_soa_iq1_m";
                default:                return nullptr;
            }
        } else {
            switch (type) {
                case GGMLType::Q8_0:    return "q4_fp32_aos_q8_0";
                case GGMLType::Q4_K:    return "q4_fp32_aos_q4_k";
                case GGMLType::Q5_K:    return "q4_fp32_aos_q5_k";
                case GGMLType::Q6_K:    return "q4_fp32_aos_q6_k";
                case GGMLType::IQ4_XS:  return "q4_fp32_aos_iq4_xs";
                case GGMLType::IQ3_S:   return "q4_fp32_aos_iq3_s";
                case GGMLType::IQ3_XXS: return "q4_fp32_aos_iq3_xxs";
                case GGMLType::IQ2_S:   return "q4_fp32_aos_iq2_s";
                case GGMLType::IQ2_XS:  return "q4_fp32_aos_iq2_xs";
                case GGMLType::IQ2_XXS: return "q4_fp32_aos_iq2_xxs";
                case GGMLType::IQ1_M:   return "q4_fp32_aos_iq1_m";
                default:                return nullptr;
            }
        }
    }
}

const char* prefill_grouped_kernel_name(GGMLType type, PrefillTcMode mode, bool is_soa) noexcept {
    const PrefillTcMode eff = resolve_effective_tc_mode(mode, PrefillProjKind::HEAVY_MOE_FFN);
    if (eff == PrefillTcMode::SPLIT_BF16) {
        if (is_soa) {
            switch (type) {
                case GGMLType::IQ3_S:   return "q4_sbf16tc_grouped_soa_iq3_s";
                case GGMLType::IQ2_S:   return "q4_sbf16tc_grouped_soa_iq2_s";
                case GGMLType::IQ3_XXS: return "q4_sbf16tc_grouped_soa_iq3_xxs";
                case GGMLType::IQ2_XXS: return "q4_sbf16tc_grouped_soa_iq2_xxs";
                case GGMLType::IQ2_XS:  return "q4_sbf16tc_grouped_soa_iq2_xs";
                case GGMLType::IQ1_M:   return "q4_sbf16tc_grouped_soa_iq1_m";
                case GGMLType::Q4_K:    return "q4_sbf16tc_grouped_soa_q4_k";
                default:                return nullptr;
            }
        } else {
            switch (type) {
                case GGMLType::IQ3_S:   return "q4_sbf16tc_grouped_aos_iq3_s";
                case GGMLType::IQ2_S:   return "q4_sbf16tc_grouped_aos_iq2_s";
                case GGMLType::IQ3_XXS: return "q4_sbf16tc_grouped_aos_iq3_xxs";
                case GGMLType::IQ2_XXS: return "q4_sbf16tc_grouped_aos_iq2_xxs";
                case GGMLType::IQ2_XS:  return "q4_sbf16tc_grouped_aos_iq2_xs";
                case GGMLType::IQ1_M:   return "q4_sbf16tc_grouped_aos_iq1_m";
                case GGMLType::Q4_K:    return "q4_sbf16tc_grouped_aos_q4_k";
                default:                return nullptr;
            }
        }
    }
    if (eff == PrefillTcMode::BF16_TC) {
        if (is_soa) {
            switch (type) {
                case GGMLType::IQ3_S:   return "q4_bf16tc_grouped_soa_iq3_s";
                case GGMLType::IQ2_S:   return "q4_bf16tc_grouped_soa_iq2_s";
                case GGMLType::IQ3_XXS: return "q4_bf16tc_grouped_soa_iq3_xxs";
                case GGMLType::IQ2_XXS: return "q4_bf16tc_grouped_soa_iq2_xxs";
                case GGMLType::IQ2_XS:  return "q4_bf16tc_grouped_soa_iq2_xs";
                case GGMLType::IQ1_M:   return "q4_bf16tc_grouped_soa_iq1_m";
                case GGMLType::Q4_K:    return "q4_bf16tc_grouped_soa_q4_k";
                default:                return nullptr;
            }
        } else {
            switch (type) {
                case GGMLType::IQ3_S:   return "q4_bf16tc_grouped_aos_iq3_s";
                case GGMLType::IQ2_S:   return "q4_bf16tc_grouped_aos_iq2_s";
                case GGMLType::IQ3_XXS: return "q4_bf16tc_grouped_aos_iq3_xxs";
                case GGMLType::IQ2_XXS: return "q4_bf16tc_grouped_aos_iq2_xxs";
                case GGMLType::IQ2_XS:  return "q4_bf16tc_grouped_aos_iq2_xs";
                case GGMLType::IQ1_M:   return "q4_bf16tc_grouped_aos_iq1_m";
                case GGMLType::Q4_K:    return "q4_bf16tc_grouped_aos_q4_k";
                default:                return nullptr;
            }
        }
    } else {
        if (is_soa) {
            switch (type) {
                case GGMLType::IQ3_S:   return "q4_fp32_grouped_soa_iq3_s";
                case GGMLType::IQ2_S:   return "q4_fp32_grouped_soa_iq2_s";
                case GGMLType::IQ3_XXS: return "q4_fp32_grouped_soa_iq3_xxs";
                case GGMLType::IQ2_XXS: return "q4_fp32_grouped_soa_iq2_xxs";
                case GGMLType::IQ2_XS:  return "q4_fp32_grouped_soa_iq2_xs";
                case GGMLType::IQ1_M:   return "q4_fp32_grouped_soa_iq1_m";
                case GGMLType::Q4_K:    return "q4_fp32_grouped_soa_q4_k";
                default:                return nullptr;
            }
        } else {
            switch (type) {
                case GGMLType::IQ3_S:   return "q4_fp32_grouped_aos_iq3_s";
                case GGMLType::IQ2_S:   return "q4_fp32_grouped_aos_iq2_s";
                case GGMLType::IQ3_XXS: return "q4_fp32_grouped_aos_iq3_xxs";
                case GGMLType::IQ2_XXS: return "q4_fp32_grouped_aos_iq2_xxs";
                case GGMLType::IQ2_XS:  return "q4_fp32_grouped_aos_iq2_xs";
                case GGMLType::IQ1_M:   return "q4_fp32_grouped_aos_iq1_m";
                case GGMLType::Q4_K:    return "q4_fp32_grouped_aos_q4_k";
                default:                return nullptr;
            }
        }
    }
}

const char* prefill_grouped_ncl4_kernel_name(GGMLType type, PrefillTcMode mode) noexcept {
    const PrefillTcMode eff = resolve_effective_tc_mode(mode, PrefillProjKind::HEAVY_MOE_FFN);
    if (eff == PrefillTcMode::SPLIT_BF16) {
        switch (type) {
            case GGMLType::IQ3_S:   return "q4_sbf16tc_grouped_ncl4_iq3_s";
            case GGMLType::IQ3_XXS: return "q4_sbf16tc_grouped_ncl4_iq3_xxs";
            case GGMLType::IQ2_S:
            case GGMLType::IQ2_XS:  return "q4_sbf16tc_grouped_ncl4_iq2_k16";
            case GGMLType::IQ2_XXS: return "q4_sbf16tc_grouped_ncl4_iq2_xxs";
            case GGMLType::IQ1_M:   return "q4_sbf16tc_grouped_ncl4_iq1_m";
            default:                return nullptr;
        }
    }
    if (eff == PrefillTcMode::BF16_TC) {
        switch (type) {
            case GGMLType::IQ3_S:   return "q4_bf16tc_grouped_ncl4_iq3_s";
            case GGMLType::IQ3_XXS: return "q4_bf16tc_grouped_ncl4_iq3_xxs";
            case GGMLType::IQ2_S:
            case GGMLType::IQ2_XS:  return "q4_bf16tc_grouped_ncl4_iq2_k16";
            case GGMLType::IQ2_XXS: return "q4_bf16tc_grouped_ncl4_iq2_xxs";
            case GGMLType::IQ1_M:   return "q4_bf16tc_grouped_ncl4_iq1_m";
            default:                return nullptr;
        }
    }
    switch (type) {
        case GGMLType::IQ3_S:   return "q4_fp32_grouped_ncl4_iq3_s";
        case GGMLType::IQ3_XXS: return "q4_fp32_grouped_ncl4_iq3_xxs";
        case GGMLType::IQ2_S:
        case GGMLType::IQ2_XS:  return "q4_fp32_grouped_ncl4_iq2_k16";
        case GGMLType::IQ2_XXS: return "q4_fp32_grouped_ncl4_iq2_xxs";
        case GGMLType::IQ1_M:   return "q4_fp32_grouped_ncl4_iq1_m";
        default:                return nullptr;
    }
}

const char* prefill_grouped_ncl4_m32_kernel_name(GGMLType type, PrefillTcMode mode) noexcept {
    const PrefillTcMode eff = resolve_effective_tc_mode(mode, PrefillProjKind::HEAVY_MOE_FFN);
    if (eff != PrefillTcMode::BF16_TC) return nullptr;
    switch (type) {
        case GGMLType::IQ3_S:   return "q4_bf16tc_grouped_ncl4_m32_iq3_s";
        case GGMLType::IQ3_XXS: return "q4_bf16tc_grouped_ncl4_m32_iq3_xxs";
        case GGMLType::IQ2_S:
        case GGMLType::IQ2_XS:  return "q4_bf16tc_grouped_ncl4_m32_iq2_k16";
        case GGMLType::IQ2_XXS: return "q4_bf16tc_grouped_ncl4_m32_iq2_xxs";
        case GGMLType::IQ1_M:   return "q4_bf16tc_grouped_ncl4_m32_iq1_m";
        default:                return nullptr;
    }
}

const char* prefill_skinny_q8_0_kernel_name(PrefillTcMode mode) noexcept {
    if (mode == PrefillTcMode::SPLIT_BF16) return "q4_sbf16tc_skinny_soa_q8_0";
    if (mode == PrefillTcMode::BF16_TC || mode == PrefillTcMode::SELECTIVE_BF16) {
        return "q4_bf16tc_skinny_soa_q8_0";
    }
    return nullptr;
}

const char* prefill_hc_up_gated_mean_kernel_name(PrefillTcMode mode) noexcept {
    const PrefillTcMode eff = resolve_effective_tc_mode(mode, PrefillProjKind::SENSITIVE_HC);
    if (eff == PrefillTcMode::SPLIT_BF16) return "q4_sbf16tc_hc_up_gated_mean_soa_q8_0";
    if (eff == PrefillTcMode::BF16_TC)    return "q4_bf16tc_hc_up_gated_mean_soa_q8_0";
    return "q4_fp32_hc_up_gated_mean_soa_q8_0";
}

bool ncl4_compact_supported_type(GGMLType type) noexcept {
    return cpu_avx2::ncl4_supported_type(type);
}

size_t ncl4_compact_body_block_bytes(GGMLType type) noexcept {
    return cpu_avx2::ncl4_body_block_bytes(type);
}

size_t ncl4_compact_strip_bytes(GGMLType type, int64_t K) noexcept {
    return cpu_avx2::ncl4_strip_bytes(type, K);
}

size_t ncl4_compact_matrix_bytes(GGMLType type, int64_t K, int64_t N) noexcept {
    return cpu_avx2::ncl4_matrix_bytes(type, K, N);
}

bool pack_ggml_matrix_to_ncl4_compact(GGMLType type, const void* src_W_ggml,
                                      void* dst_W_ncl4, int64_t K, int64_t N) noexcept {
    return cpu_avx2::pack_ggml_matrix_to_ncl4(type, src_W_ggml, dst_W_ncl4, K, N);
}

float vec_dot_ncl4_sim_f32(GGMLType type, const void* W_ncl4, int64_t K, int64_t row,
                           const float* x, PrefillTcMode mode) noexcept {
    if (!W_ncl4 || !x || !cpu_avx2::ncl4_supported_type(type) || K <= 0 || (K % QK_K) != 0 || row < 0) {
        return 0.0f;
    }
    const PrefillTcMode eff = resolve_effective_tc_mode(mode, PrefillProjKind::HEAVY_MOE_FFN);
    const bool is_ksub16    = cpu_avx2::ncl4_is_ksub16(type);
    const size_t blk_bytes  = cpu_avx2::ncl4_body_block_bytes(type);
    const int64_t nb        = K / QK_K;
    const size_t d_bytes    = cpu_avx2::ncl4_d_plane_bytes(type, K);
    const size_t strip_b    = d_bytes + static_cast<size_t>(nb) * blk_bytes;

    const int64_t strip = row >> 5;
    const int64_t lane  = row & 31;
    const auto* sp      = static_cast<const uint8_t*>(W_ncl4) + static_cast<size_t>(strip) * strip_b;

    auto decode_nib = [&](uint32_t n) noexcept -> float {
        switch (type) {
            case GGMLType::IQ3_S:
                return static_cast<float>(2 * static_cast<int>(n) - 15);
            case GGMLType::IQ3_XXS: {
                const int m   = static_cast<int>(n & 7u);
                const int mag = 4 + 8 * m + ((m == 7) ? 2 : 0);
                return (n & 8u) ? -static_cast<float>(mag) : static_cast<float>(mag);
            }
            case GGMLType::IQ2_S:
            case GGMLType::IQ2_XS:
            case GGMLType::IQ2_XXS: {
                static constexpr float kIq2[6] = {-43.0f, -25.0f, -8.0f, 8.0f, 25.0f, 43.0f};
                return (n < 6u) ? kIq2[n] : 0.0f;
            }
            case GGMLType::IQ1_M: {
                static constexpr float kIq1[6] = {-9.0f, -7.0f, -1.0f, 1.0f, 7.0f, 9.0f};
                return (n < 6u) ? kIq1[n] : 0.0f;
            }
            default:
                return 0.0f;
        }
    };

    auto eval_scale = [&](float d, uint32_t s) noexcept -> float {
        switch (type) {
            case GGMLType::IQ3_S:   return d * static_cast<float>(2u * s + 1u);
            case GGMLType::IQ3_XXS: return d * (static_cast<float>(s) + 0.5f) * 0.5f;
            case GGMLType::IQ2_S:
            case GGMLType::IQ2_XS:
            case GGMLType::IQ2_XXS: return d * (static_cast<float>(s) + 0.5f) * 0.25f;
            case GGMLType::IQ1_M:   return d * static_cast<float>(2u * s + 1u) * 0.125f;
            default:                return 0.0f;
        }
    };

    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t d16 = 0;
        std::memcpy(&d16, sp + (static_cast<size_t>(b) * 32u + static_cast<size_t>(lane)) * 2u, 2);
        const float d = fp16_to_fp32(d16);
        const uint8_t* blk = sp + d_bytes + static_cast<size_t>(b) * blk_bytes;

        uint32_t sc32 = 0;
        uint8_t  sc64[8] = {};
        if (!is_ksub16) {
            std::memcpy(&sc32, blk + 4096u + static_cast<size_t>(lane) * 4u, 4);
        } else {
            std::memcpy(sc64, blk + 4096u + static_cast<size_t>(lane) * 8u, 8);
        }

        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* q16 = blk + static_cast<size_t>(lane) * 128u + static_cast<size_t>(ib32) * 16u;
            const float*   xb  = x + b * 256 + ib32 * 32;

            float sc0 = 0.0f, sc1 = 0.0f;
            if (!is_ksub16) {
                const uint32_t s = (sc32 >> (4 * ib32)) & 0x0Fu;
                sc0 = sc1 = eval_scale(d, s);
            } else {
                const uint8_t scb = sc64[ib32];
                sc0 = eval_scale(d, static_cast<uint32_t>(scb & 0x0Fu));
                sc1 = eval_scale(d, static_cast<uint32_t>(scb >> 4));
            }

            // Mirror exact Split-Lo/Hi-8 unpack of GPU emit_ncl4_k32
            float w[32];
            for (int j = 0; j < 8; ++j) {
                w[0  + j] = decode_nib(q16[j]     & 0x0Fu);
                w[8  + j] = decode_nib(q16[j]     >> 4);
                w[16 + j] = decode_nib(q16[8 + j] & 0x0Fu);
                w[24 + j] = decode_nib(q16[8 + j] >> 4);
            }

            if (eff == PrefillTcMode::FP32) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    s0 = std::fmaf(w[j],      xb[j],      s0);
                    s1 = std::fmaf(w[16 + j], xb[16 + j], s1);
                }
                acc = std::fmaf(sc0, s0, acc);
                acc = std::fmaf(sc1, s1, acc);
            } else if (eff == PrefillTcMode::BF16_TC) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    s0 += round_f32_to_bf16_f32(w[j])      * round_f32_to_bf16_f32(xb[j]);
                    s1 += round_f32_to_bf16_f32(w[16 + j]) * round_f32_to_bf16_f32(xb[16 + j]);
                }
                if (is_ksub16) {
                    acc = std::fmaf(sc0, s0, acc);
                    acc = std::fmaf(sc1, s1, acc);
                } else {
                    acc = std::fmaf(sc0, s0 + s1, acc);
                }
            } else {
                // SPLIT_BF16: 2-term activation (x_hi + x_lo), 1-term 0-ULP BF16 weight
                float s0_lo = 0.0f, s0_hi = 0.0f, s1_lo = 0.0f, s1_hi = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const float w0  = round_f32_to_bf16_f32(w[j]);
                    const float x0h = round_f32_to_bf16_f32(xb[j]);
                    const float x0l = round_f32_to_bf16_f32(xb[j] - x0h);
                    s0_lo += w0 * x0l;
                    s0_hi += w0 * x0h;

                    const float w1  = round_f32_to_bf16_f32(w[16 + j]);
                    const float x1h = round_f32_to_bf16_f32(xb[16 + j]);
                    const float x1l = round_f32_to_bf16_f32(xb[16 + j] - x1h);
                    s1_lo += w1 * x1l;
                    s1_hi += w1 * x1h;
                }
                if (is_ksub16) {
                    acc = std::fmaf(sc0, s0_lo + s0_hi, acc);
                    acc = std::fmaf(sc1, s1_lo + s1_hi, acc);
                } else {
                    acc = std::fmaf(sc0, (s0_lo + s0_hi) + (s1_lo + s1_hi), acc);
                }
            }
        }
    }
    return acc;
}

// ============================================================================
// Exact Software Simulator of sm_89 BF16-TC(F32) Dequant-Scale Math
// ============================================================================

float vec_dot_bf16tc_sim_f32(GGMLType type, const void* row_src, const float* x, int64_t k) {
    float acc = 0.0f;
    switch (type) {
        case GGMLType::BF16: {
            const auto* w = static_cast<const uint16_t*>(row_src);
            for (int64_t i = 0; i < k; ++i) {
                acc = std::fmaf(bf16_to_fp32(w[i]), round_f32_to_bf16_f32(x[i]), acc);
            }
            return acc;
        }
        case GGMLType::F32: {
            const auto* w = static_cast<const float*>(row_src);
            for (int64_t i = 0; i < k; ++i) {
                acc = std::fmaf(round_f32_to_bf16_f32(w[i]), round_f32_to_bf16_f32(x[i]), acc);
            }
            return acc;
        }
        case GGMLType::F16: {
            const auto* w = static_cast<const uint16_t*>(row_src);
            for (int64_t i = 0; i < k; ++i) {
                acc = std::fmaf(round_f32_to_bf16_f32(fp16_to_fp32(w[i])), round_f32_to_bf16_f32(x[i]), acc);
            }
            return acc;
        }
        case GGMLType::Q8_0: {
            const auto* blks = static_cast<const BlockQ8_0*>(row_src);
            const int64_t nb = k / QK8_0;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                float tmp = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float q_bf16 = round_f32_to_bf16_f32(static_cast<float>(blks[b].qs[j]));
                    tmp = std::fmaf(q_bf16, round_f32_to_bf16_f32(x[b * 32 + j]), tmp);
                }
                acc = std::fmaf(d, tmp, acc);
            }
            return acc;
        }
        case GGMLType::Q4_K: {
            const auto* blks = static_cast<const BlockQ4_K*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d    = fp16_to_fp32(blks[b].d);
                const float dmin = fp16_to_fp32(blks[b].dmin);
                const float* xb  = x + b * 256;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_host(2 * g + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4_host(2 * g + 1, blks[b].scales, sc2, m2);
                    float tmp0 = 0.0f, xsum0 = 0.0f;
                    float tmp1 = 0.0f, xsum1 = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t qv = blks[b].qs[g * 32 + l];
                        const float x0 = round_f32_to_bf16_f32(xb[g * 64 + l]);
                        const float x1 = round_f32_to_bf16_f32(xb[g * 64 + 32 + l]);
                        xsum0 += x0;
                        xsum1 += x1;
                        tmp0 = std::fmaf(round_f32_to_bf16_f32(static_cast<float>(qv & 0x0Fu)), x0, tmp0);
                        tmp1 = std::fmaf(round_f32_to_bf16_f32(static_cast<float>(qv >> 4)),    x1, tmp1);
                    }
                    acc = std::fmaf(d * sc1, tmp0, acc);
                    acc = std::fmaf(-(dmin * m1), xsum0, acc);
                    acc = std::fmaf(d * sc2, tmp1, acc);
                    acc = std::fmaf(-(dmin * m2), xsum1, acc);
                }
            }
            return acc;
        }
        case GGMLType::Q5_K: {
            const auto* blks = static_cast<const BlockQ5_K*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d    = fp16_to_fp32(blks[b].d);
                const float dmin = fp16_to_fp32(blks[b].dmin);
                const float* xb  = x + b * 256;
                uint8_t u1 = 1, u2 = 2;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_host(2 * g + 0, blks[b].scales, sc1, m1);
                    get_scale_min_k4_host(2 * g + 1, blks[b].scales, sc2, m2);
                    float tmp0 = 0.0f, xsum0 = 0.0f;
                    float tmp1 = 0.0f, xsum1 = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t ql = blks[b].qs[g * 32 + l];
                        const uint8_t qh = blks[b].qh[l];
                        const float q0 = static_cast<float>((ql & 0x0Fu) + ((qh & u1) ? 16 : 0));
                        const float q1 = static_cast<float>((ql >> 4)    + ((qh & u2) ? 16 : 0));
                        const float x0 = round_f32_to_bf16_f32(xb[g * 64 + l]);
                        const float x1 = round_f32_to_bf16_f32(xb[g * 64 + 32 + l]);
                        xsum0 += x0;
                        xsum1 += x1;
                        tmp0 = std::fmaf(round_f32_to_bf16_f32(q0), x0, tmp0);
                        tmp1 = std::fmaf(round_f32_to_bf16_f32(q1), x1, tmp1);
                    }
                    acc = std::fmaf(d * sc1, tmp0, acc);
                    acc = std::fmaf(-(dmin * m1), xsum0, acc);
                    acc = std::fmaf(d * sc2, tmp1, acc);
                    acc = std::fmaf(-(dmin * m2), xsum1, acc);
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return acc;
        }
        case GGMLType::Q6_K: {
            const auto* blks = static_cast<const BlockQ6_K*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float* xb = x + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const int half  = ib32 >> 2;
                    const int qg    = ib32 & 3;
                    const int ql_sh = (qg >= 2) ? 4 : 0;
                    const int qh_sh = 2 * qg;
                    const uint8_t* ql = blks[b].ql + half * 64 + (qg & 1) * 32;
                    const uint8_t* qh = blks[b].qh + half * 32;
                    const float sc0 = d * static_cast<float>(blks[b].scales[ib32 * 2 + 0]);
                    const float sc1 = d * static_cast<float>(blks[b].scales[ib32 * 2 + 1]);
                    const float* x32 = xb + ib32 * 32;
                    float tmp0 = 0.0f, tmp1 = 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        const int q0 = static_cast<int>(((ql[l +  0] >> ql_sh) & 0x0Fu) | (((qh[l +  0] >> qh_sh) & 3u) << 4)) - 32;
                        const int q1 = static_cast<int>(((ql[l + 16] >> ql_sh) & 0x0Fu) | (((qh[l + 16] >> qh_sh) & 3u) << 4)) - 32;
                        tmp0 = std::fmaf(round_f32_to_bf16_f32(static_cast<float>(q0)), round_f32_to_bf16_f32(x32[l +  0]), tmp0);
                        tmp1 = std::fmaf(round_f32_to_bf16_f32(static_cast<float>(q1)), round_f32_to_bf16_f32(x32[l + 16]), tmp1);
                    }
                    acc = std::fmaf(sc0, tmp0, acc);
                    acc = std::fmaf(sc1, tmp1, acc);
                }
            }
            return acc;
        }
        case GGMLType::IQ4_XS: {
            const auto* blks = static_cast<const BlockIQ4_XS*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float* xb = x + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((blks[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                   (((blks[b].scales_h >> (2 * ib)) & 3u) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* qs = blks[b].qs + ib * 16;
                    const float* x32  = xb + ib * 32;
                    float tmp = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const float q0 = round_f32_to_bf16_f32(static_cast<float>(lut::kvalues_iq4nl[qs[j] & 0x0Fu]));
                        const float q1 = round_f32_to_bf16_f32(static_cast<float>(lut::kvalues_iq4nl[qs[j] >> 4]));
                        tmp = std::fmaf(q0, round_f32_to_bf16_f32(x32[j +  0]), tmp);
                        tmp = std::fmaf(q1, round_f32_to_bf16_f32(x32[j + 16]), tmp);
                    }
                    acc = std::fmaf(dl, tmp, acc);
                }
            }
            return acc;
        }
        case GGMLType::IQ3_S: {
            const auto* blks = static_cast<const BlockIQ3_S*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float* xb = x + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t sb = blks[b].scales[ib32 >> 1];
                    const int sc = (ib32 & 1) ? (sb >> 4) : (sb & 0x0Fu);
                    const float db = d * static_cast<float>(1 + 2 * sc);
                    const uint8_t qh = blks[b].qh[ib32];
                    float tmp = 0.0f;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = blks[b].qs[ib32 * 8 + 2 * l + 0] | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u);
                        const uint32_t g2 = blks[b].qs[ib32 * 8 + 2 * l + 1] | ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u);
                        const uint8_t* gr1 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g1);
                        const uint8_t* gr2 = reinterpret_cast<const uint8_t*>(lut::iq3s_grid + g2);
                        const uint8_t  sg  = blks[b].signs[ib32 * 4 + l];
                        const float*   xl  = xb + ib32 * 32 + l * 8;
                        for (int j = 0; j < 4; ++j) {
                            const float w0 = ((sg & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f) * static_cast<float>(gr1[j]);
                            const float w1 = ((sg & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f) * static_cast<float>(gr2[j]);
                            tmp = std::fmaf(round_f32_to_bf16_f32(w0), round_f32_to_bf16_f32(xl[j + 0]), tmp);
                            tmp = std::fmaf(round_f32_to_bf16_f32(w1), round_f32_to_bf16_f32(xl[j + 4]), tmp);
                        }
                    }
                    acc = std::fmaf(db, tmp, acc);
                }
            }
            return acc;
        }
        case GGMLType::IQ3_XXS: {
            const auto* blks = static_cast<const BlockIQ3_XXS*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float* xb = x + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32 = 0;
                    std::memcpy(&aux32, blks[b].qs + 64 + 4 * ib32, 4);
                    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                    float tmp = 0.0f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t sg = lut::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                        const uint8_t* gr1 = reinterpret_cast<const uint8_t*>(lut::iq3xxs_grid + blks[b].qs[ib32 * 8 + 2 * l + 0]);
                        const uint8_t* gr2 = reinterpret_cast<const uint8_t*>(lut::iq3xxs_grid + blks[b].qs[ib32 * 8 + 2 * l + 1]);
                        const float* xl = xb + ib32 * 32 + l * 8;
                        for (int j = 0; j < 4; ++j) {
                            const float w0 = ((sg & lut::kmask_iq2xs[j + 0]) ? -1.0f : 1.0f) * static_cast<float>(gr1[j]);
                            const float w1 = ((sg & lut::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f) * static_cast<float>(gr2[j]);
                            tmp = std::fmaf(round_f32_to_bf16_f32(w0), round_f32_to_bf16_f32(xl[j + 0]), tmp);
                            tmp = std::fmaf(round_f32_to_bf16_f32(w1), round_f32_to_bf16_f32(xl[j + 4]), tmp);
                        }
                    }
                    acc = std::fmaf(db, tmp, acc);
                }
            }
            return acc;
        }
        case GGMLType::IQ2_S: {
            const auto* blks = static_cast<const BlockIQ2_S*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float* xb = x + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float sc0 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] & 0x0Fu)) * 0.25f;
                    const float sc1 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] >> 4))    * 0.25f;
                    float tmp0 = 0.0f, tmp1 = 0.0f;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gidx = blks[b].qs[ib32 * 4 + l] |
                                              ((static_cast<uint32_t>(blks[b].qh[ib32]) << (8 - 2 * l)) & 0x300u);
                        const uint8_t* gr = reinterpret_cast<const uint8_t*>(lut::iq2s_grid + gidx);
                        const uint8_t  sg = blks[b].qs[32 + ib32 * 4 + l];
                        const float*   xl = xb + ib32 * 32 + l * 8;
                        float& dst_tmp = (l < 2) ? tmp0 : tmp1;
                        for (int j = 0; j < 8; ++j) {
                            const float w = ((sg & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f) * static_cast<float>(gr[j]);
                            dst_tmp = std::fmaf(round_f32_to_bf16_f32(w), round_f32_to_bf16_f32(xl[j]), dst_tmp);
                        }
                    }
                    acc = std::fmaf(sc0, tmp0, acc);
                    acc = std::fmaf(sc1, tmp1, acc);
                }
            }
            return acc;
        }
        case GGMLType::IQ2_XS: {
            const auto* blks = static_cast<const BlockIQ2_XS*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float* xb = x + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float sc0 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] & 0x0Fu)) * 0.25f;
                    const float sc1 = d * (0.5f + static_cast<float>(blks[b].scales[ib32] >> 4))    * 0.25f;
                    float tmp0 = 0.0f, tmp1 = 0.0f;
                    for (int l = 0; l < 4; ++l) {
                        const uint16_t qv = blks[b].qs[4 * ib32 + l];
                        const uint8_t* gr = reinterpret_cast<const uint8_t*>(lut::iq2xs_grid + (qv & 511u));
                        const uint8_t  sg = lut::ksigns_iq2xs[qv >> 9];
                        const float*   xl = xb + ib32 * 32 + l * 8;
                        float& dst_tmp = (l < 2) ? tmp0 : tmp1;
                        for (int j = 0; j < 8; ++j) {
                            const float w = ((sg & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f) * static_cast<float>(gr[j]);
                            dst_tmp = std::fmaf(round_f32_to_bf16_f32(w), round_f32_to_bf16_f32(xl[j]), dst_tmp);
                        }
                    }
                    acc = std::fmaf(sc0, tmp0, acc);
                    acc = std::fmaf(sc1, tmp1, acc);
                }
            }
            return acc;
        }
        case GGMLType::IQ2_XXS: {
            const auto* blks = static_cast<const BlockIQ2_XXS*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float* xb = x + b * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32[2];
                    std::memcpy(aux32, blks[b].qs + 4 * ib32, 8);
                    const auto* aux8 = reinterpret_cast<const uint8_t*>(aux32);
                    const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
                    float tmp = 0.0f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* gr = reinterpret_cast<const uint8_t*>(lut::iq2xxs_grid + aux8[l]);
                        const uint8_t  sg = lut::ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
                        const float*   xl = xb + ib32 * 32 + l * 8;
                        for (int j = 0; j < 8; ++j) {
                            const float w = ((sg & lut::kmask_iq2xs[j]) ? -1.0f : 1.0f) * static_cast<float>(gr[j]);
                            tmp = std::fmaf(round_f32_to_bf16_f32(w), round_f32_to_bf16_f32(xl[j]), tmp);
                        }
                    }
                    acc = std::fmaf(db, tmp, acc);
                }
            }
            return acc;
        }
        case GGMLType::IQ1_M: {
            const auto* blks = static_cast<const BlockIQ1_M*>(row_src);
            const int64_t nb = k / QK_K;
            for (int64_t b = 0; b < nb; ++b) {
                uint16_t sc[4];
                std::memcpy(sc, blks[b].scales, 8);
                const uint16_t d16 = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                const float d = fp16_to_fp32(d16);
                const float* xb = x + b * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7u) + 1);
                    const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7u) + 1);
                    const uint8_t* qs = blks[b].qs + ib * 4;
                    const uint8_t* qh = blks[b].qh + ib * 2;
                    const uint16_t idx[4] = {
                        static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700u)),
                        static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700u)),
                        static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700u)),
                    };
                    const float delta[4] = {
                        (qh[0] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                        (qh[0] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                        (qh[1] & 0x08u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                        (qh[1] & 0x80u) ? -lut::IQ1S_DELTA : lut::IQ1S_DELTA,
                    };
                    float tmp0 = 0.0f, tmp1 = 0.0f;
                    for (int l = 0; l < 4; ++l) {
                        const auto* gr = reinterpret_cast<const int8_t*>(lut::iq1s_grid + idx[l]);
                        const float* xl = xb + ib * 32 + l * 8;
                        float& dst_tmp = (l < 2) ? tmp0 : tmp1;
                        for (int j = 0; j < 8; ++j) {
                            const float w = round_f32_to_bf16_f32(static_cast<float>(gr[j]) + delta[l]);
                            dst_tmp = std::fmaf(w, round_f32_to_bf16_f32(xl[j]), dst_tmp);
                        }
                    }
                    acc = std::fmaf(dl1, tmp0, acc);
                    acc = std::fmaf(dl2, tmp1, acc);
                }
            }
            return acc;
        }
        default:
            return vec_dot_row_f32(type, row_src, x, k);
    }
}

void matmul_bf16tc_sim_f32(GGMLType w_type, const void* W, const float* X, float* Y,
                           int64_t K, int64_t N, int64_t M, int n_threads) {
    const size_t row_bytes = ggml_row_nbytes(w_type, K);
    const auto* wb = static_cast<const uint8_t*>(W);
    auto worker = [&](int64_t r0, int64_t r1) {
        for (int64_t n = r0; n < r1; ++n) {
            const uint8_t* row_ptr = wb + static_cast<size_t>(n) * row_bytes;
            for (int64_t m = 0; m < M; ++m) {
                Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                    vec_dot_bf16tc_sim_f32(w_type, row_ptr, X + static_cast<size_t>(m) * static_cast<size_t>(K), K);
            }
        }
    };
    if (n_threads <= 1 || N < 64) {
        worker(0, N);
        return;
    }
    PersistentThreadPool::instance().parallel_for(N, n_threads, worker);
}

float vec_dot_sbf16tc_sim_f32(GGMLType type, const void* row_src, const float* x, int64_t k) {
    std::vector<float> x_hi(static_cast<size_t>(k));
    std::vector<float> x_lo(static_cast<size_t>(k));
    for (int64_t i = 0; i < k; ++i) {
        const float hi = round_f32_to_bf16_f32(x[i]);
        x_hi[static_cast<size_t>(i)] = hi;
        x_lo[static_cast<size_t>(i)] = round_f32_to_bf16_f32(x[i] - hi);
    }
    return vec_dot_bf16tc_sim_f32(type, row_src, x_lo.data(), k) +
           vec_dot_bf16tc_sim_f32(type, row_src, x_hi.data(), k);
}

void matmul_sbf16tc_sim_f32(GGMLType w_type, const void* W, const float* X, float* Y,
                            int64_t K, int64_t N, int64_t M, int n_threads) {
    const size_t total_x = static_cast<size_t>(M) * static_cast<size_t>(K);
    std::vector<float> X_hi(total_x);
    std::vector<float> X_lo(total_x);
    for (size_t i = 0; i < total_x; ++i) {
        const float hi = round_f32_to_bf16_f32(X[i]);
        X_hi[i] = hi;
        X_lo[i] = round_f32_to_bf16_f32(X[i] - hi);
    }
    const size_t row_bytes = ggml_row_nbytes(w_type, K);
    const auto* wb = static_cast<const uint8_t*>(W);
    auto worker = [&](int64_t r0, int64_t r1) {
        for (int64_t n = r0; n < r1; ++n) {
            const uint8_t* row_ptr = wb + static_cast<size_t>(n) * row_bytes;
            for (int64_t m = 0; m < M; ++m) {
                const size_t xoff = static_cast<size_t>(m) * static_cast<size_t>(K);
                Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                    vec_dot_bf16tc_sim_f32(w_type, row_ptr, X_lo.data() + xoff, K) +
                    vec_dot_bf16tc_sim_f32(w_type, row_ptr, X_hi.data() + xoff, K);
            }
        }
    };
    if (n_threads <= 1 || N < 64) {
        worker(0, N);
        return;
    }
    PersistentThreadPool::instance().parallel_for(N, n_threads, worker);
}

// ============================================================================
// Adaptive MoE Token-Grouping & Ping-Pong Slab + CPU Co-Compute Planner
// ============================================================================

MoEGroupPlan build_moe_group_plan(
    uint32_t batch_tokens,
    uint32_t n_expert,
    uint32_t k_used,
    const int32_t* top_ids,
    const uint8_t* hot_mask,
    uint64_t gate_expert_bytes,
    uint64_t up_expert_bytes,
    uint64_t down_expert_bytes,
    uint32_t n_embd,
    uint32_t n_ff_exp,
    PrefillTcMode tc_mode,
    bool gpu_enabled,
    const PrefillHardwareProfile& hw,
    const uint8_t* cold_ncl4_mask,
    uint64_t ncl4_gate_expert_bytes,
    uint64_t ncl4_up_expert_bytes,
    uint64_t ncl4_down_expert_bytes)
{
    MoEGroupPlan plan{};
    plan.batch_tokens = batch_tokens;
    plan.n_expert     = n_expert;
    plan.k_used       = k_used;
    plan.tc_mode      = tc_mode;

    const uint32_t total_pairs = batch_tokens * k_used;
    plan.total_routed_pairs = total_pairs;
    if (batch_tokens == 0 || k_used == 0 || n_expert == 0 || !top_ids) {
        return plan;
    }

    // 1. Select adaptive routing regime around B_cross (~480 tok)
    if (!gpu_enabled || batch_tokens <= hw.b_cpu_only_max) {
        plan.route_mode  = PrefillRouteMode::CPU_ONLY_14T;
        plan.cpu_threads = hw.cpu_threads_small; // 14T (6P+8E) optimal for DDR5-bound B <= 128
    } else if (batch_tokens < hw.b_pingpong_min) {
        plan.route_mode  = PrefillRouteMode::HYBRID_SINGLE_SLAB;
        plan.cpu_threads = hw.cpu_threads_prefill;
    } else {
        plan.route_mode  = PrefillRouteMode::PINGPONG_2X41M_CO_CPU;
        plan.cpu_threads = hw.cpu_threads_prefill; // 20T compute-bound co-compute (~985 GFLOPS)
    }

    // 2. Counting-sort token-expert pairs by expert_id -> O(B * k_used) exact conservation!
    std::vector<int32_t> counts(n_expert, 0);
    for (uint32_t p = 0; p < total_pairs; ++p) {
        const int32_t eid = top_ids[p];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_expert) {
            ++counts[static_cast<uint32_t>(eid)];
        }
    }

    std::vector<int32_t> offsets(n_expert + 1, 0);
    for (uint32_t e = 0; e < n_expert; ++e) {
        offsets[e + 1] = offsets[e] + counts[e];
    }

    plan.pair_to_token.assign(total_pairs, -1);
    plan.rank_to_pair.assign(total_pairs, -1);
    std::vector<int32_t> pair_to_br(total_pairs, -1); // stores b*k_used + r for slab rank map build

    std::vector<int32_t> cursor = offsets;
    for (uint32_t b = 0; b < batch_tokens; ++b) {
        for (uint32_t r = 0; r < k_used; ++r) {
            const uint32_t br  = b * k_used + r;
            const int32_t  eid = top_ids[br];
            if (eid < 0 || static_cast<uint32_t>(eid) >= n_expert) continue;
            const int32_t pos = cursor[static_cast<uint32_t>(eid)]++;
            plan.pair_to_token[static_cast<size_t>(pos)] = static_cast<int32_t>(b);
            plan.rank_to_pair[static_cast<size_t>(br)]   = pos;
            pair_to_br[static_cast<size_t>(pos)]         = static_cast<int32_t>(br);
        }
    }

    // Build active expert list & separate VRAM-hot vs cold active experts
    std::vector<size_t> cold_indices;
    cold_indices.reserve(n_expert);
    plan.active_experts.reserve(n_expert);

    for (uint32_t e = 0; e < n_expert; ++e) {
        if (counts[e] <= 0) continue;
        ExpertGroup eg{};
        eg.expert_id     = static_cast<int32_t>(e);
        eg.global_offset = offsets[e];
        eg.token_count   = counts[e];
        const bool is_hot = gpu_enabled && hot_mask && (hot_mask[e] != 0);
        if (is_hot) {
            eg.target = ExpertRouteTarget::VRAM_HOT;
        } else {
            eg.target = ExpertRouteTarget::CPU_INPLACE; // refined below
            cold_indices.push_back(plan.active_experts.size());
        }
        plan.active_experts.push_back(eg);
    }

    // 3. Partition cold active experts between GPU_PCIE_SLAB and CPU_INPLACE
    //    Account for exact per-expert byte size (NCL-4 Compact vs .q4pack v2 / AoS) when mixed!
    const bool has_valid_ncl4 =
        (cold_ncl4_mask != nullptr) &&
        (ncl4_gate_expert_bytes > 0) && (ncl4_up_expert_bytes > 0) && (ncl4_down_expert_bytes > 0);
    auto expert_is_ncl4 = [&](int32_t eid) noexcept -> bool {
        return has_valid_ncl4 && (eid >= 0) && (static_cast<uint32_t>(eid) < n_expert) &&
               (cold_ncl4_mask[eid] != 0);
    };

    const uint64_t g_aligned      = align_up_u64(gate_expert_bytes, 128u);
    const uint64_t u_aligned      = align_up_u64(up_expert_bytes,   128u);
    const uint64_t d_aligned      = align_up_u64(down_expert_bytes, 128u);
    const uint64_t triple_aligned = g_aligned + u_aligned + d_aligned;
    const uint64_t triple_raw     = gate_expert_bytes + up_expert_bytes + down_expert_bytes;

    const uint64_t ng_aligned      = align_up_u64(ncl4_gate_expert_bytes, 128u);
    const uint64_t nu_aligned      = align_up_u64(ncl4_up_expert_bytes,   128u);
    const uint64_t nd_aligned      = align_up_u64(ncl4_down_expert_bytes, 128u);
    const uint64_t ntriple_aligned = ng_aligned + nu_aligned + nd_aligned;
    const uint64_t ntriple_raw     = ncl4_gate_expert_bytes + ncl4_up_expert_bytes + ncl4_down_expert_bytes;

    auto expert_raw_bytes = [&](int32_t eid) noexcept -> uint64_t {
        return expert_is_ncl4(eid) ? ntriple_raw : triple_raw;
    };

    const PrefillTcMode moe_eff_tc = resolve_effective_tc_mode(tc_mode, PrefillProjKind::HEAVY_MOE_FFN);
    const double raw_gpu_tflops = (moe_eff_tc == PrefillTcMode::BF16_TC)
                                      ? hw.gpu_bf16_tflops
                                      : ((moe_eff_tc == PrefillTcMode::SPLIT_BF16)
                                             ? (0.5 * hw.gpu_bf16_tflops)
                                             : hw.gpu_fp32_tflops);
    const double gpu_tflops = raw_gpu_tflops * hw.gpu_tc_efficiency;

    // Count VRAM-hot pairs up front because CPU co-compute runs CONCURRENTLY with BOTH
    // VRAM-hot batches AND PCIe Ping-Pong slabs (Wave 5 true GPU-shadow equilibrium!)
    uint32_t hot_pairs_total = 0;
    for (const auto& eg : plan.active_experts) {
        if (eg.target == ExpertRouteTarget::VRAM_HOT) {
            hot_pairs_total += static_cast<uint32_t>(eg.token_count);
        }
    }
    const double est_hot_gpu_ms =
        (gpu_enabled && hot_pairs_total > 0)
            ? (expert_swiglu_flops(hot_pairs_total, n_embd, n_ff_exp) / (gpu_tflops * 1e9))
            : 0.0;

    if (plan.route_mode == PrefillRouteMode::CPU_ONLY_14T) {
        // All cold experts stay on CPU in-place (DDR5 ~67 GB/s >> PCIe 12.31 GB/s)
        for (size_t idx : cold_indices) {
            plan.active_experts[idx].target = ExpertRouteTarget::CPU_INPLACE;
        }
    } else {
        // Both HYBRID_SINGLE_SLAB (40 < B < 512, floor M_e >= hybrid_me_threshold) and
        // PINGPONG_2X41M_CO_CPU (B >= 512..4096): sort cold experts by token_count ASCENDING
        // (lowest arithmetic intensity -> CPU first!) and balance CPU against full GPU shadow
        // (hot_gpu_ms + max(pcie_after_ms, gpu_slab_compute_after_ms)) so moe_cpu ≈ moe_gpu!
        std::sort(cold_indices.begin(), cold_indices.end(), [&](size_t a, size_t b) {
            const auto& ea = plan.active_experts[a];
            const auto& eb = plan.active_experts[b];
            if (ea.token_count != eb.token_count) return ea.token_count < eb.token_count;
            return ea.expert_id < eb.expert_id;
        });

        double   rem_pcie_bytes    = 0.0;
        uint32_t rem_gpu_pairs     = 0;
        for (size_t idx : cold_indices) {
            const auto& eg = plan.active_experts[idx];
            rem_pcie_bytes += static_cast<double>(expert_raw_bytes(eg.expert_id));
            rem_gpu_pairs  += static_cast<uint32_t>(eg.token_count);
        }

        double cpu_accum_ms = 0.0;
        const bool enforce_me_floor = (plan.route_mode == PrefillRouteMode::HYBRID_SINGLE_SLAB);

        for (size_t idx : cold_indices) {
            auto& eg = plan.active_experts[idx];
            const uint64_t e_bytes = expert_raw_bytes(eg.expert_id);
            const uint32_t me      = static_cast<uint32_t>(eg.token_count);
            const double   dt_cpu  = estimate_cpu_expert_ms(me, e_bytes, n_embd, n_ff_exp, hw);
            const double   pcie_after_ms = std::max(0.0, rem_pcie_bytes - static_cast<double>(e_bytes)) /
                                           (hw.pcie_h2d_gbps * 1e6);
            const uint32_t pairs_after   = (rem_gpu_pairs >= me) ? (rem_gpu_pairs - me) : 0u;
            const double   gpu_comp_after_ms =
                expert_swiglu_flops(pairs_after, n_embd, n_ff_exp) / (gpu_tflops * 1e9);
            // copy_s (si=0..S-1 PCIe H2D) runs concurrently with comp_s (hot_vram_batches + cold slabs)!
            const double   gpu_shadow_ms = std::max(pcie_after_ms, est_hot_gpu_ms + gpu_comp_after_ms);

            if ((enforce_me_floor && me < hw.hybrid_me_threshold) ||
                (cpu_accum_ms + dt_cpu <= gpu_shadow_ms)) {
                eg.target = ExpertRouteTarget::CPU_INPLACE;
                cpu_accum_ms   += dt_cpu;
                rem_pcie_bytes -= static_cast<double>(e_bytes);
                rem_gpu_pairs   = pairs_after;
            } else {
                eg.target = ExpertRouteTarget::GPU_PCIE_SLAB;
            }
        }
    }

    // 4. Materialize hot VRAM plan, <= 41.25 MiB Ping-Pong PCIe slabs, and CPU expert list
    const int32_t bm_tile = (moe_eff_tc != PrefillTcMode::FP32) ? 64 : 32;

    // 4a. CPU in-place list
    plan.cpu_rank_to_local_pair.assign(total_pairs, -1);

    // Helper to pack a list of (active_expert_idx, local_tok_begin, local_tok_len) slices into a
    // PingPongSlabPlan. Supports slicing any single ultra-heavy expert (M_e > max_slab_pairs) across
    // multiple bounded slabs so total_pairs <= max_slab_pairs holds UNCONDITIONALLY (BUG-P2-5!).
    struct SlabSliceItem {
        size_t  exp_idx   = 0;
        int32_t tok_begin = 0;
        int32_t tok_len   = 0;
    };

    auto finalize_slab = [&](PingPongSlabPlan& sp,
                             const std::vector<SlabSliceItem>& items,
                             bool is_vram_hot,
                             bool is_ncl4,
                             int32_t slab_idx) {
        sp.slab_idx           = slab_idx;
        sp.is_vram_hot        = is_vram_hot;
        sp.is_ncl4            = (!is_vram_hot && is_ncl4);
        int32_t max_item_m    = 0;
        for (const auto& item : items) {
            max_item_m = std::max(max_item_m, item.tok_len);
        }
        // Wave 5c: cold NCL-4 slabs where every expert has M_e <= 32 use dedicated BM=32, BN=64
        // (8 KiB SMEM -> up to 6 CTAs/SM, 2-pass X load, 4/4 active warps; m_tile_count==1 matches 64x64 fallback!).
        const int32_t slab_bm = (sp.is_ncl4 && moe_eff_tc == PrefillTcMode::BF16_TC && max_item_m <= 32)
                                    ? 32
                                    : bm_tile;
        sp.bm_tile            = slab_bm;
        sp.total_weight_bytes = 0;
        sp.total_pairs        = 0;
        sp.total_m_tiles      = 0;
        sp.expert_ids.clear();
        sp.gate_descs.clear();
        sp.up_descs.clear();
        sp.down_descs.clear();
        sp.pair_to_token.clear();
        sp.rank_to_local_pair.assign(total_pairs, -1);

        sp.expert_ids.reserve(items.size());
        sp.gate_descs.reserve(items.size());
        sp.up_descs.reserve(items.size());
        sp.down_descs.reserve(items.size());

        const uint64_t ga = sp.is_ncl4 ? ng_aligned : g_aligned;
        const uint64_t ua = sp.is_ncl4 ? nu_aligned : u_aligned;
        const uint64_t da = sp.is_ncl4 ? nd_aligned : d_aligned;

        uint64_t byte_cursor = 0;
        for (const auto& item : items) {
            auto& eg = plan.active_experts[item.exp_idx];
            if (!is_vram_hot && eg.slab_idx < 0) eg.slab_idx = slab_idx;

            const int32_t tok_off = sp.total_pairs;
            const int32_t m_e     = item.tok_len;
            const int32_t m_tiles = ceil_div_i32(m_e, slab_bm);

            GroupedExpertDesc dg{}, du{}, dd{};
            dg.weight_byte_offset = is_vram_hot ? 0ULL : byte_cursor;
            if (!is_vram_hot) byte_cursor += ga;
            du.weight_byte_offset = is_vram_hot ? 0ULL : byte_cursor;
            if (!is_vram_hot) byte_cursor += ua;
            dd.weight_byte_offset = is_vram_hot ? 0ULL : byte_cursor;
            if (!is_vram_hot) byte_cursor += da;

            dg.token_offset = du.token_offset = dd.token_offset = tok_off;
            dg.token_count  = du.token_count  = dd.token_count  = m_e;
            dg.m_tile_start = du.m_tile_start = dd.m_tile_start = sp.total_m_tiles;
            dg.m_tile_count = du.m_tile_count = dd.m_tile_count = m_tiles;

            sp.expert_ids.push_back(eg.expert_id);
            sp.gate_descs.push_back(dg);
            sp.up_descs.push_back(du);
            sp.down_descs.push_back(dd);

            for (int32_t k = 0; k < m_e; ++k) {
                const int32_t gp = eg.global_offset + item.tok_begin + k;
                const int32_t lp = sp.total_pairs++;
                sp.pair_to_token.push_back(plan.pair_to_token[static_cast<size_t>(gp)]);
                const int32_t br = pair_to_br[static_cast<size_t>(gp)];
                sp.rank_to_local_pair[static_cast<size_t>(br)] = lp;
            }
            sp.total_m_tiles += m_tiles;
        }
        sp.total_weight_bytes = byte_cursor;
    };

    std::vector<size_t> hot_indices;
    std::vector<size_t> gpu_slab_ncl4;
    std::vector<size_t> gpu_slab_std;
    for (size_t i = 0; i < plan.active_experts.size(); ++i) {
        const auto& eg = plan.active_experts[i];
        if (eg.target == ExpertRouteTarget::VRAM_HOT) {
            hot_indices.push_back(i);
            plan.hot_pairs += static_cast<uint32_t>(eg.token_count);
            ++plan.active_hot_experts;
        } else if (eg.target == ExpertRouteTarget::GPU_PCIE_SLAB) {
            if (expert_is_ncl4(eg.expert_id)) {
                gpu_slab_ncl4.push_back(i);
            } else {
                gpu_slab_std.push_back(i);
            }
            plan.gpu_slab_pairs += static_cast<uint32_t>(eg.token_count);
            ++plan.active_gpu_slab_experts;
        } else {
            const int32_t cpu_off = static_cast<int32_t>(plan.cpu_pair_to_token.size());
            plan.cpu_expert_ids.push_back(eg.expert_id);
            plan.cpu_expert_offsets.push_back(cpu_off);
            plan.cpu_expert_counts.push_back(eg.token_count);
            for (int32_t k = 0; k < eg.token_count; ++k) {
                const int32_t gp = eg.global_offset + k;
                const int32_t lp = static_cast<int32_t>(plan.cpu_pair_to_token.size());
                plan.cpu_pair_to_token.push_back(plan.pair_to_token[static_cast<size_t>(gp)]);
                const int32_t br = pair_to_br[static_cast<size_t>(gp)];
                plan.cpu_rank_to_local_pair[static_cast<size_t>(br)] = lp;
            }
            plan.cpu_pairs += static_cast<uint32_t>(eg.token_count);
            ++plan.active_cpu_experts;
        }
    }

    const uint32_t pair_cap = std::max<uint32_t>(1u, hw.max_slab_pairs);

    // Chunk VRAM-hot experts into batches strictly respecting max_slab_pairs (0 PCIe bytes!),
    // slicing any single collapsed expert with M_e > max_slab_pairs cleanly across batches.
    if (!hot_indices.empty()) {
        std::vector<SlabSliceItem> cur_hot;
        uint32_t cur_pairs = 0;
        for (size_t idx : hot_indices) {
            const uint32_t total_m = static_cast<uint32_t>(plan.active_experts[idx].token_count);
            uint32_t off = 0;
            while (off < total_m) {
                const uint32_t rem = total_m - off;
                const uint32_t avail = (cur_pairs < pair_cap) ? (pair_cap - cur_pairs) : 0u;
                if (!cur_hot.empty() && (avail == 0 || (rem <= pair_cap && rem > avail))) {
                    PingPongSlabPlan hp{};
                    finalize_slab(hp, cur_hot, /*is_vram_hot=*/true, /*is_ncl4=*/false, -1);
                    plan.hot_vram_batches.push_back(std::move(hp));
                    cur_hot.clear();
                    cur_pairs = 0;
                }
                const uint32_t take = std::min(rem, pair_cap - cur_pairs);
                cur_hot.push_back(SlabSliceItem{idx, static_cast<int32_t>(off), static_cast<int32_t>(take)});
                cur_pairs += take;
                off += take;
            }
        }
        if (!cur_hot.empty()) {
            PingPongSlabPlan hp{};
            finalize_slab(hp, cur_hot, /*is_vram_hot=*/true, /*is_ncl4=*/false, -1);
            plan.hot_vram_batches.push_back(std::move(hp));
        }
    }

    // Pack GPU_PCIE_SLAB experts into format-homogeneous slabs (NEVER mixing NCL-4 and .q4pack!)
    // strictly respecting slab_budget_bytes (<= 41.25 MiB) AND max_slab_pairs!
    auto pack_cold_group = [&](const std::vector<size_t>& indices, bool is_ncl4, uint64_t exp_triple_aligned) {
        if (indices.empty()) return;
        std::vector<SlabSliceItem> cur_slab;
        uint64_t cur_bytes = 0;
        uint32_t cur_pairs = 0;
        for (size_t idx : indices) {
            const uint32_t total_m = static_cast<uint32_t>(plan.active_experts[idx].token_count);
            uint32_t off = 0;
            while (off < total_m) {
                const uint32_t rem   = total_m - off;
                const uint32_t avail = (cur_pairs < pair_cap) ? (pair_cap - cur_pairs) : 0u;
                const bool would_overflow_bytes = !cur_slab.empty() && (cur_bytes + exp_triple_aligned > hw.slab_budget_bytes);
                const bool would_overflow_pairs = !cur_slab.empty() && (avail == 0 || (rem <= pair_cap && rem > avail));
                if (would_overflow_bytes || would_overflow_pairs) {
                    PingPongSlabPlan sp{};
                    finalize_slab(sp, cur_slab, /*is_vram_hot=*/false, is_ncl4,
                                  static_cast<int32_t>(plan.pcie_slabs.size()));
                    plan.pcie_bytes_planned += sp.total_weight_bytes;
                    plan.pcie_slabs.push_back(std::move(sp));
                    cur_slab.clear();
                    cur_bytes = 0;
                    cur_pairs = 0;
                }
                const uint32_t take = std::min(rem, pair_cap - cur_pairs);
                cur_slab.push_back(SlabSliceItem{idx, static_cast<int32_t>(off), static_cast<int32_t>(take)});
                cur_bytes += exp_triple_aligned;
                cur_pairs += take;
                off += take;
            }
        }
        if (!cur_slab.empty()) {
            PingPongSlabPlan sp{};
            finalize_slab(sp, cur_slab, /*is_vram_hot=*/false, is_ncl4,
                          static_cast<int32_t>(plan.pcie_slabs.size()));
            plan.pcie_bytes_planned += sp.total_weight_bytes;
            plan.pcie_slabs.push_back(std::move(sp));
        }
    };
    // Sort GPU cold experts by token_count DESCENDING before Ping-Pong slab packing:
    //   1. Heavy slabs launch first (fully hidden behind subsequent PCIe transfers);
    //   2. Smallest-M_e cold tail experts cluster into trailing slab(s) -> minimal exposed final-slab GPU tail
    //      AND enables dedicated BM=32, BN=64 (6 CTAs/SM) NCL-4 dispatch whenever max_M_e <= 32!
    auto desc_by_me = [&](size_t a, size_t b) {
        const auto& ea = plan.active_experts[a];
        const auto& eb = plan.active_experts[b];
        if (ea.token_count != eb.token_count) return ea.token_count > eb.token_count;
        return ea.expert_id < eb.expert_id;
    };
    std::sort(gpu_slab_ncl4.begin(), gpu_slab_ncl4.end(), desc_by_me);
    std::sort(gpu_slab_std.begin(),  gpu_slab_std.end(),  desc_by_me);

    pack_cold_group(gpu_slab_ncl4, /*is_ncl4=*/true,  ntriple_aligned);
    pack_cold_group(gpu_slab_std,  /*is_ncl4=*/false, triple_aligned);

    // 5. Analytical telemetry & pinned staging byte requirement
    const uint32_t total_cold_experts = plan.active_gpu_slab_experts + plan.active_cpu_experts;
    plan.cpu_cold_expert_fraction =
        (total_cold_experts > 0) ? (static_cast<double>(plan.active_cpu_experts) / static_cast<double>(total_cold_experts)) : 0.0;

    if (plan.pcie_slabs.empty()) {
        plan.pinned_host_bytes_needed = 0;
    } else if (plan.pcie_slabs.size() == 1 || plan.route_mode == PrefillRouteMode::HYBRID_SINGLE_SLAB) {
        plan.pinned_host_bytes_needed = hw.slab_budget_bytes;
    } else {
        plan.pinned_host_bytes_needed = 2ULL * hw.slab_budget_bytes; // 2 x 41.25 MiB = 82.50 MiB!
    }

    plan.est_pcie_ms = static_cast<double>(plan.pcie_bytes_planned) / (hw.pcie_h2d_gbps * 1e6);
    plan.est_cpu_ms  = 0.0;
    for (size_t i = 0; i < plan.cpu_expert_counts.size(); ++i) {
        plan.est_cpu_ms += estimate_cpu_expert_ms(
            static_cast<uint32_t>(plan.cpu_expert_counts[i]),
            expert_raw_bytes(plan.cpu_expert_ids[i]), n_embd, n_ff_exp, hw);
    }
    const double gpu_flops  = expert_swiglu_flops(plan.hot_pairs + plan.gpu_slab_pairs, n_embd, n_ff_exp);
    plan.est_gpu_compute_ms = gpu_flops / (gpu_tflops * 1e9);

    return plan;
}

bool populate_hot_vram_batch_descriptors(
    PingPongSlabPlan& hot_batch,
    const CUdeviceptr_t* hot_exp_gate,
    const CUdeviceptr_t* hot_exp_up,
    const CUdeviceptr_t* hot_exp_down,
    uint32_t n_expert,
    std::string& err)
{
    if (!hot_batch.is_vram_hot) {
        err = "populate_hot_vram_batch_descriptors called on non-hot slab";
        return false;
    }
    if (!hot_exp_gate || !hot_exp_up || !hot_exp_down) {
        err = "Null hot_exp_{gate,up,down} table for VRAM-hot grouped batch";
        return false;
    }
    const size_t n = hot_batch.expert_ids.size();
    if (hot_batch.gate_descs.size() != n || hot_batch.up_descs.size() != n || hot_batch.down_descs.size() != n) {
        err = "VRAM-hot batch descriptor array size mismatch";
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        const int32_t eid = hot_batch.expert_ids[i];
        if (eid < 0 || static_cast<uint32_t>(eid) >= n_expert) {
            err = "VRAM-hot batch expert_id out of range: " + std::to_string(eid);
            return false;
        }
        const CUdeviceptr_t pg = hot_exp_gate[eid];
        const CUdeviceptr_t pu = hot_exp_up[eid];
        const CUdeviceptr_t pd = hot_exp_down[eid];
        if (pg == 0 || pu == 0 || pd == 0) {
            err = "Null VRAM pointer for hot expert " + std::to_string(eid);
            return false;
        }
        hot_batch.gate_descs[i].weight_byte_offset = static_cast<uint64_t>(pg);
        hot_batch.up_descs[i].weight_byte_offset   = static_cast<uint64_t>(pu);
        hot_batch.down_descs[i].weight_byte_offset = static_cast<uint64_t>(pd);
    }
    return true;
}

bool verify_moe_group_plan_conservation(
    const MoEGroupPlan& plan,
    const int32_t* top_ids,
    uint64_t max_slab_bytes,
    uint32_t max_slab_pairs,
    std::string& err)
{
    const uint32_t expected_pairs = plan.batch_tokens * plan.k_used;
    if (plan.total_routed_pairs != expected_pairs) {
        err = "total_routed_pairs != B * k_used";
        return false;
    }
    if (plan.pair_to_token.size() != expected_pairs || plan.rank_to_pair.size() != expected_pairs) {
        err = "pair_to_token or rank_to_pair size mismatch";
        return false;
    }

    // 1. Sum of active expert counts == B * k_used
    uint64_t sum_counts = 0;
    for (const auto& eg : plan.active_experts) {
        if (eg.token_count <= 0) {
            err = "Active expert has non-positive token_count";
            return false;
        }
        sum_counts += static_cast<uint64_t>(eg.token_count);
    }
    if (sum_counts != expected_pairs) {
        err = "sum(active_experts.token_count) != B * k_used";
        return false;
    }
    if (plan.hot_pairs + plan.gpu_slab_pairs + plan.cpu_pairs != expected_pairs) {
        err = "hot_pairs + gpu_slab_pairs + cpu_pairs != B * k_used";
        return false;
    }

    // 2. rank_to_pair is a bijection onto [0..expected_pairs-1] and matches source token
    std::vector<uint8_t> seen_pair(expected_pairs, 0);
    for (uint32_t b = 0; b < plan.batch_tokens; ++b) {
        for (uint32_t r = 0; r < plan.k_used; ++r) {
            const uint32_t br = b * plan.k_used + r;
            const int32_t p = plan.rank_to_pair[br];
            if (p < 0 || static_cast<uint32_t>(p) >= expected_pairs) {
                err = "rank_to_pair out of range";
                return false;
            }
            if (seen_pair[static_cast<size_t>(p)] != 0) {
                err = "rank_to_pair duplicate mapping (not a bijection)";
                return false;
            }
            seen_pair[static_cast<size_t>(p)] = 1;
            if (plan.pair_to_token[static_cast<size_t>(p)] != static_cast<int32_t>(b)) {
                err = "pair_to_token[rank_to_pair[b,r]] != b";
                return false;
            }
            // Verify expert_id matches top_ids[b,r]
            if (top_ids) {
                bool found_eg = false;
                for (const auto& eg : plan.active_experts) {
                    if (p >= eg.global_offset && p < eg.global_offset + eg.token_count) {
                        if (eg.expert_id != top_ids[br]) {
                            err = "Grouped expert_id does not match top_ids[b,r]";
                            return false;
                        }
                        found_eg = true;
                        break;
                    }
                }
                if (!found_eg) {
                    err = "Pair not covered by any active_experts range";
                    return false;
                }
            }
        }
    }

    // 3. Every (b, r) is covered by EXACTLY ONE partition (VRAM_HOT batch, one PCIe slab, or CPU)
    std::vector<uint8_t> cover_count(expected_pairs, 0);
    for (const auto& hp : plan.hot_vram_batches) {
        if (max_slab_pairs > 0 && static_cast<uint32_t>(hp.total_pairs) > max_slab_pairs) {
            err = "VRAM-hot batch exceeds max_slab_pairs";
            return false;
        }
        if (hp.rank_to_local_pair.size() != expected_pairs) {
            err = "hot_vram_batch rank_to_local_pair size mismatch";
            return false;
        }
        for (uint32_t br = 0; br < expected_pairs; ++br) {
            const int32_t lp = hp.rank_to_local_pair[br];
            if (lp >= 0) {
                if (lp >= hp.total_pairs) {
                    err = "hot_vram_batch local pair out of range";
                    return false;
                }
                ++cover_count[br];
            }
        }
    }
    for (const auto& sp : plan.pcie_slabs) {
        if (sp.expert_ids.size() > 1 && sp.total_weight_bytes > max_slab_bytes) {
            err = "PCIe slab exceeds max_slab_bytes";
            return false;
        }
        if (max_slab_pairs > 0 && static_cast<uint32_t>(sp.total_pairs) > max_slab_pairs) {
            err = "PCIe slab exceeds max_slab_pairs";
            return false;
        }
        if (sp.rank_to_local_pair.size() != expected_pairs) {
            err = "PCIe slab rank_to_local_pair size mismatch";
            return false;
        }
        for (uint32_t br = 0; br < expected_pairs; ++br) {
            const int32_t lp = sp.rank_to_local_pair[br];
            if (lp >= 0) {
                if (lp >= sp.total_pairs) {
                    err = "PCIe slab local pair out of range";
                    return false;
                }
                ++cover_count[br];
            }
        }
    }
    if (plan.cpu_pairs > 0) {
        if (plan.cpu_rank_to_local_pair.size() != expected_pairs) {
            err = "CPU rank_to_local_pair size mismatch";
            return false;
        }
        for (uint32_t br = 0; br < expected_pairs; ++br) {
            const int32_t lp = plan.cpu_rank_to_local_pair[br];
            if (lp >= 0) {
                if (static_cast<uint32_t>(lp) >= plan.cpu_pairs) {
                    err = "CPU local pair out of range";
                    return false;
                }
                ++cover_count[br];
            }
        }
    }

    for (uint32_t br = 0; br < expected_pairs; ++br) {
        if (cover_count[br] != 1) {
            err = "Routed pair coverage count != 1 (lost or duplicated expert assignment!)";
            return false;
        }
    }
    return true;
}

// ============================================================================
// Chunked Causal GDN/QSA 32K..1M Prefill Planner (Strictly <= 256 MiB VRAM!)
// ============================================================================

ChunkedPrefillPlan build_chunked_prefill_plan(
    uint32_t total_prompt_tokens,
    uint32_t start_pos,
    const Qwen4Config& cfg,
    bool gpu_enabled,
    uint64_t vram_scratch_limit_bytes,
    const PrefillHardwareProfile& hw)
{
    ChunkedPrefillPlan out{};
    out.start_pos                = start_pos;
    out.total_tokens             = total_prompt_tokens;
    const uint64_t hard_cap      = std::min(vram_scratch_limit_bytes, hw.vram_scratch_limit_bytes);
    out.vram_scratch_limit_bytes = hard_cap;

    if (total_prompt_tokens == 0) return out;

    // Select largest causal chunk C in {2048, 1024, 512, 256} and slab geometry that strictly
    // satisfies peak_vram_scratch_bytes <= hard_cap (<= 256 MiB) even at 1,048,576 (1M) context!
    const uint64_t n_embd   = cfg.n_embd;   // 2048
    const uint64_t hc_dim   = cfg.hc_dim(); // 8192
    const uint64_t n_ff_exp = cfg.n_ff_exp; // 512
    const uint64_t k_used   = cfg.n_expert_used; // 8

    auto compute_moe_scratch = [&](uint32_t C, uint64_t slab_b, uint32_t max_pairs, uint32_t n_slabs) -> uint64_t {
        // Persistent layer activation + FP64 order-invariant MoE accumulator:
        // res_hc[C, 8192] F32 + x_mix[C, 2048] F32 + y_out[C, 2048] F32 + y_accum[C, 2048] F64
        const uint64_t persistent =
            static_cast<uint64_t>(C) * hc_dim * 4u +
            static_cast<uint64_t>(C) * n_embd * 4u +
            static_cast<uint64_t>(C) * n_embd * 4u +
            static_cast<uint64_t>(C) * n_embd * 8u;
        // Per-slab activation scratch: x_slab[P,2048] + gate[P,512] + up[P,512] + y_slab[P,2048] (F32)
        const uint64_t per_slab =
            static_cast<uint64_t>(max_pairs) * (2u * n_embd + 2u * n_ff_exp) * 4u;
        // Metadata: 3 slots (2 Ping-Pong + 1 VRAM-hot) of descs + pair_to_tok + rank_to_pair + top_weights (< 1 MiB)
        const uint64_t meta =
            align_up_u64(3u * (static_cast<uint64_t>(max_pairs) * 4u +
                               static_cast<uint64_t>(C) * k_used * 4u + 32768u) +
                         static_cast<uint64_t>(C) * k_used * 4u, 4096u);
        return persistent + static_cast<uint64_t>(n_slabs) * slab_b + per_slab + meta;
    };

    auto compute_attn_scratch = [&](uint32_t C, uint32_t C_attn, uint32_t C_idx, uint32_t n_pools) -> uint64_t {
        // res_hc[C, 8192] + x_mix[C, 2048] + y_out[C, 2048]
        const uint64_t persistent =
            static_cast<uint64_t>(C) * (hc_dim + 2u * n_embd) * 4u;
        // Sub-chunked GDN/QSA projections: qkvz[C_attn, 12288] + gdn_out[C_attn, 4096]
        const uint64_t proj_work =
            static_cast<uint64_t>(C_attn) * (12288u + 4096u) * 4u;
        // Micro-batched QSA Indexer score scratch: [C_idx, n_pools] F32 (strictly <= 16 MiB even at 1M!)
        const uint64_t idx_scores =
            static_cast<uint64_t>(C_idx) * static_cast<uint64_t>(std::max<uint32_t>(1u, n_pools)) * 4u;
        return persistent + proj_work + idx_scores;
    };

    // Choose chunk size C in {4096, 2048, 1024, 512, 256} and slab bounds cleanly for the configured
    // VRAM scratch cap: C=2048 default (<= 256 MiB, 16 rounds/32K), C=4096 high-headroom desktop tier
    // (<= 384-448 MiB, 8 rounds/32K -> cuts PCIe cold transfers 4x-8x vs C=512!).
    uint32_t chunk_cap      = std::min<uint32_t>(hw.max_chunk_tokens, 4096u);
    uint64_t slab_b         = hw.slab_budget_bytes; // 41.25 MiB
    uint32_t max_pairs      = std::max<uint32_t>(hw.max_slab_pairs, chunk_cap);
    uint32_t attn_subchunk  = 512u;

    if (gpu_enabled) {
        // Adapt down cleanly if caller requests tighter scratch (e.g. 160 MiB gaming or 384 MiB C=4096),
        // strictly preserving hard invariant max_pairs >= chunk_cap (BUG-P2-5!) while
        // build_moe_group_plan also slices any expert > max_slab_pairs as defense-in-depth.
        while (true) {
            const uint32_t n_slabs = (chunk_cap >= hw.b_pingpong_min) ? 2u : 1u;
            const uint64_t moe_b   = compute_moe_scratch(chunk_cap, slab_b, max_pairs, n_slabs);
            const uint64_t attn_b  = compute_attn_scratch(chunk_cap, std::min(attn_subchunk, chunk_cap), 16u, 262144u);
            if (std::max(moe_b, attn_b) <= hard_cap) break;

            // Step 1: tighten max_slab_pairs down ONLY to chunk_cap (NEVER < chunk_cap!)
            if (max_pairs > chunk_cap) {
                max_pairs = chunk_cap;
                continue;
            }
            // Step 2: tighten slab size to 20.625 MiB (16 heavy / 13 NCL-4 experts) whenever it
            // lets current chunk_cap fit inside hard_cap (e.g. C=4096 in 384 MiB) or cap < 220 MiB!
            if (slab_b > (21120ULL * 1024ULL)) {
                const uint64_t moe_half = compute_moe_scratch(chunk_cap, 21120ULL * 1024ULL, max_pairs, n_slabs);
                if (std::max(moe_half, attn_b) <= hard_cap || hard_cap < (220ULL << 20)) {
                    slab_b = 21120ULL * 1024ULL;
                    continue;
                }
            }
            // Step 3: halve chunk_cap (4096 -> 2048 -> 1024 -> 512 -> 256) while keeping max_pairs >= chunk_cap
            if (chunk_cap > 256u) {
                chunk_cap >>= 1;
                attn_subchunk = std::min(attn_subchunk, chunk_cap);
                if (max_pairs > chunk_cap) {
                    max_pairs = std::max(chunk_cap, std::min(max_pairs, chunk_cap * 2u));
                }
                continue;
            }
            if (slab_b > (10560ULL * 1024ULL)) {
                slab_b = 10560ULL * 1024ULL;
                continue;
            }
            break;
        }
        if (max_pairs < chunk_cap) {
            max_pairs = chunk_cap;
        }
    }

    uint32_t remaining = total_prompt_tokens;
    uint32_t cur_pos   = start_pos;
    uint32_t cidx      = 0;

    // Hard 16 MiB cap on QSA Indexer score scratch regardless of sequence length (32K .. 1M)!
    constexpr uint64_t INDEXER_SCRATCH_CAP = 16ULL * 1024ULL * 1024ULL;

    while (remaining > 0) {
        const uint32_t n_tok = std::min(remaining, chunk_cap);
        const uint32_t pos_end = cur_pos + n_tok;
        const uint32_t n_pools = std::max<uint32_t>(1u, pos_end / std::max<uint32_t>(1u, cfg.indexer_kpool));

        // Bound indexer_subbatch_tokens so [C_idx, n_pools] F32 <= 16 MiB (e.g. 16 tok at 1M, 512 tok at 32K)
        const uint64_t max_idx_by_mem = std::max<uint64_t>(1u, INDEXER_SCRATCH_CAP / (static_cast<uint64_t>(n_pools) * 4u));
        const uint32_t c_idx  = static_cast<uint32_t>(std::min<uint64_t>(n_tok, std::min<uint64_t>(512u, max_idx_by_mem)));
        const uint32_t c_attn = std::min(n_tok, attn_subchunk);

        CausalPrefillChunk ch{};
        ch.chunk_idx               = cidx++;
        ch.pos_begin               = cur_pos;
        ch.n_tokens                = n_tok;
        ch.attn_subchunk_tokens    = c_attn;
        ch.indexer_subbatch_tokens = c_idx;

        if (!gpu_enabled || n_tok <= hw.b_cpu_only_max) {
            ch.moe_route_mode    = PrefillRouteMode::CPU_ONLY_14T;
            ch.slab_budget_bytes = 0;
            ch.max_slab_pairs    = 0;
            ch.pinned_host_bytes = 0;
            ch.peak_attn_vram_bytes = gpu_enabled ? compute_attn_scratch(n_tok, c_attn, c_idx, n_pools) : 0;
            ch.peak_moe_vram_bytes  = gpu_enabled ? compute_moe_scratch(n_tok, 0, 0, 0) : 0;
        } else if (n_tok < hw.b_pingpong_min) {
            ch.moe_route_mode       = PrefillRouteMode::HYBRID_SINGLE_SLAB;
            ch.slab_budget_bytes    = slab_b;
            ch.max_slab_pairs       = std::min<uint32_t>(max_pairs, n_tok * static_cast<uint32_t>(k_used));
            ch.pinned_host_bytes    = slab_b;
            ch.peak_attn_vram_bytes = compute_attn_scratch(n_tok, c_attn, c_idx, n_pools);
            ch.peak_moe_vram_bytes  = compute_moe_scratch(n_tok, slab_b, ch.max_slab_pairs, 1u);
        } else {
            ch.moe_route_mode       = PrefillRouteMode::PINGPONG_2X41M_CO_CPU;
            ch.slab_budget_bytes    = slab_b;
            ch.max_slab_pairs       = max_pairs;
            ch.pinned_host_bytes    = 2ULL * slab_b;
            ch.peak_attn_vram_bytes = compute_attn_scratch(n_tok, c_attn, c_idx, n_pools);
            ch.peak_moe_vram_bytes  = compute_moe_scratch(n_tok, slab_b, max_pairs, 2u);
        }

        ch.peak_vram_scratch_bytes = std::max(ch.peak_attn_vram_bytes, ch.peak_moe_vram_bytes);
        out.peak_vram_scratch_bytes = std::max(out.peak_vram_scratch_bytes, ch.peak_vram_scratch_bytes);
        out.peak_pinned_host_bytes  = std::max(out.peak_pinned_host_bytes,  ch.pinned_host_bytes);

        out.chunks.push_back(ch);
        cur_pos   += n_tok;
        remaining -= n_tok;
    }

    return out;
}

// ============================================================================
// PrefillPingPongExecutor Implementation
// ============================================================================

PrefillPingPongExecutor::~PrefillPingPongExecutor() {
    shutdown();
}

bool PrefillPingPongExecutor::init(CudaRuntime* cuda,
                                   const Qwen4Config& cfg,
                                   PrefillTcMode tc_mode,
                                   bool is_soa,
                                   uint64_t vram_scratch_limit_bytes,
                                   bool preallocate_pingpong,
                                   std::string& err,
                                   const PrefillHardwareProfile& hw)
{
    shutdown();
    cuda_                     = cuda;
    cfg_                      = cfg;
    hw_                       = hw;
    tc_mode_                  = tc_mode;
    is_soa_                   = is_soa;
    vram_scratch_limit_bytes_ = std::min(vram_scratch_limit_bytes, hw.vram_scratch_limit_bytes);

    // Derive bounded chunk & slab parameters matching build_chunked_prefill_plan
    const ChunkedPrefillPlan probe = build_chunked_prefill_plan(
        hw.max_chunk_tokens, 0, cfg, (cuda_ && cuda_->is_ready()), vram_scratch_limit_bytes_, hw);
    if (!probe.chunks.empty()) {
        max_chunk_tokens_  = probe.chunks[0].n_tokens;
        slab_budget_bytes_ = (probe.chunks[0].slab_budget_bytes > 0)
                                 ? probe.chunks[0].slab_budget_bytes
                                 : hw.slab_budget_bytes;
        max_slab_pairs_    = (probe.chunks[0].max_slab_pairs > 0)
                                 ? probe.chunks[0].max_slab_pairs
                                 : hw.max_slab_pairs;
    } else {
        max_chunk_tokens_  = hw.max_chunk_tokens;
        slab_budget_bytes_ = hw.slab_budget_bytes;
        max_slab_pairs_    = hw.max_slab_pairs;
    }

    if (cuda_ && cuda_->is_ready() && preallocate_pingpong) {
        if (!ensure_gpu_scratch_and_pingpong(/*n_pcie_slabs_needed=*/2, err)) {
            shutdown();
            return false;
        }
    }

    initialized_ = true;
    return true;
}

void PrefillPingPongExecutor::release_pingpong_pinned() {
    if (!cuda_ || !cuda_->is_ready()) return;
    for (int s = 0; s < 2; ++s) {
        if (h_slab_pinned_[s]) {
            cuda_->free_pinned(h_slab_pinned_[s], h_slab_bytes_[s]);
            if (pinned_host_bytes_ >= h_slab_bytes_[s]) pinned_host_bytes_ -= h_slab_bytes_[s];
            h_slab_pinned_[s] = nullptr;
            h_slab_bytes_[s]  = 0;
        }
    }
    for (int s = 0; s < 3; ++s) {
        if (h_meta_pinned_[s]) {
            cuda_->free_pinned(h_meta_pinned_[s], h_meta_slot_bytes_);
            if (pinned_host_bytes_ >= h_meta_slot_bytes_) pinned_host_bytes_ -= h_meta_slot_bytes_;
            h_meta_pinned_[s] = nullptr;
        }
    }
    if (h_top_weights_pinned_) {
        cuda_->free_pinned(h_top_weights_pinned_, h_top_weights_bytes_);
        if (pinned_host_bytes_ >= h_top_weights_bytes_) pinned_host_bytes_ -= h_top_weights_bytes_;
        h_top_weights_pinned_ = nullptr;
        h_top_weights_bytes_  = 0;
    }
}

void PrefillPingPongExecutor::shutdown() {
    if (cuda_ && cuda_->is_ready()) {
        release_pingpong_pinned();
        if (ev_hot_meta_done_) { cuda_->destroy_event(ev_hot_meta_done_); ev_hot_meta_done_ = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (ev_h2d_done_[s])  { cuda_->destroy_event(ev_h2d_done_[s]);  ev_h2d_done_[s]  = nullptr; }
            if (ev_comp_done_[s]) { cuda_->destroy_event(ev_comp_done_[s]); ev_comp_done_[s] = nullptr; }
            if (d_slab_[s]) {
                cuda_->free_vram(d_slab_[s], static_cast<size_t>(slab_budget_bytes_));
                d_slab_[s] = 0;
            }
        }
        for (int s = 0; s < 3; ++s) {
            if (d_descs_gate_[s])   { cuda_->free_vram(d_descs_gate_[s],   d_descs_bytes_);        d_descs_gate_[s]   = 0; }
            if (d_descs_up_[s])     { cuda_->free_vram(d_descs_up_[s],     d_descs_bytes_);        d_descs_up_[s]     = 0; }
            if (d_descs_down_[s])   { cuda_->free_vram(d_descs_down_[s],   d_descs_bytes_);        d_descs_down_[s]   = 0; }
            if (d_pair_to_tok_[s])  { cuda_->free_vram(d_pair_to_tok_[s],  d_pair_to_tok_bytes_);  d_pair_to_tok_[s]  = 0; }
            if (d_rank_to_pair_[s]) { cuda_->free_vram(d_rank_to_pair_[s], d_rank_to_pair_bytes_); d_rank_to_pair_[s] = 0; }
        }
        if (d_x_slab_)       { cuda_->free_vram(d_x_slab_,       d_x_slab_bytes_);       d_x_slab_       = 0; }
        if (d_gate_slab_)    { cuda_->free_vram(d_gate_slab_,    d_gate_slab_bytes_);    d_gate_slab_    = 0; }
        if (d_up_slab_)      { cuda_->free_vram(d_up_slab_,      d_up_slab_bytes_);      d_up_slab_      = 0; }
        if (d_y_slab_)       { cuda_->free_vram(d_y_slab_,       d_y_slab_bytes_);       d_y_slab_       = 0; }
        if (d_y_accum_f64_)  { cuda_->free_vram(d_y_accum_f64_,  d_y_accum_f64_bytes_);  d_y_accum_f64_  = 0; }
        if (d_top_weights_)  { cuda_->free_vram(d_top_weights_,  d_top_weights_bytes_);  d_top_weights_  = 0; }
    }
    h_meta_slot_bytes_  = 0;
    vram_scratch_bytes_ = 0;
    pinned_host_bytes_  = 0;
    initialized_        = false;
    cuda_               = nullptr;
}

bool PrefillPingPongExecutor::ensure_gpu_scratch_and_pingpong(int n_pcie_slabs_needed, std::string& err) {
    if (!cuda_ || !cuda_->is_ready()) {
        err = "CudaRuntime is not ready";
        return false;
    }

    auto alloc_vram_checked = [&](CUdeviceptr_t& dst, size_t& tracked_sz, size_t nbytes, const char* tag) -> bool {
        if (dst != 0) return true;
        if (vram_scratch_bytes_ + nbytes > vram_scratch_limit_bytes_) {
            err = std::string("Prefill scratch VRAM cap (") +
                  std::to_string(vram_scratch_limit_bytes_ >> 20) + " MiB) exceeded allocating " + tag;
            return false;
        }
        CUdeviceptr_t p = cuda_->alloc_vram(nbytes);
        if (!p) {
            err = std::string("CUDA alloc_vram failed for prefill buffer: ") + tag;
            return false;
        }
        dst = p;
        tracked_sz = nbytes;
        vram_scratch_bytes_ += nbytes;
        return true;
    };

    const size_t n_embd = cfg_.n_embd;
    const size_t n_ff   = cfg_.n_ff_exp;
    const size_t k_used = cfg_.n_expert_used;
    const size_t p2t_b  = static_cast<size_t>(max_slab_pairs_) * sizeof(int32_t);
    const size_t r2p_b  = static_cast<size_t>(max_chunk_tokens_) * k_used * sizeof(int32_t);
    const size_t tw_b   = static_cast<size_t>(max_chunk_tokens_) * k_used * sizeof(float);
    const size_t desc_b = static_cast<size_t>(cfg_.n_expert) * sizeof(GroupedExpertDesc);

    if (!alloc_vram_checked(d_x_slab_,       d_x_slab_bytes_,       static_cast<size_t>(max_slab_pairs_) * n_embd * sizeof(float), "d_x_slab")) return false;
    if (!alloc_vram_checked(d_gate_slab_,    d_gate_slab_bytes_,    static_cast<size_t>(max_slab_pairs_) * n_ff   * sizeof(float), "d_gate_slab")) return false;
    if (!alloc_vram_checked(d_up_slab_,      d_up_slab_bytes_,      static_cast<size_t>(max_slab_pairs_) * n_ff   * sizeof(float), "d_up_slab")) return false;
    if (!alloc_vram_checked(d_y_slab_,       d_y_slab_bytes_,       static_cast<size_t>(max_slab_pairs_) * n_embd * sizeof(float), "d_y_slab")) return false;
    if (!alloc_vram_checked(d_y_accum_f64_,  d_y_accum_f64_bytes_,  static_cast<size_t>(max_chunk_tokens_) * n_embd * sizeof(double), "d_y_accum_f64")) return false;
    if (!alloc_vram_checked(d_top_weights_,  d_top_weights_bytes_,  tw_b, "d_top_weights")) return false;

    // Pinned host metadata layout (256 B aligned sub-regions -> ZERO >64 KiB pageable sync stalls!)
    meta_off_r2p_      = static_cast<size_t>(align_up_u64(p2t_b, 256u));
    meta_off_dg_       = static_cast<size_t>(align_up_u64(meta_off_r2p_ + r2p_b, 256u));
    meta_off_du_       = static_cast<size_t>(align_up_u64(meta_off_dg_  + desc_b, 256u));
    meta_off_dd_       = static_cast<size_t>(align_up_u64(meta_off_du_  + desc_b, 256u));
    h_meta_slot_bytes_ = static_cast<size_t>(align_up_u64(meta_off_dd_  + desc_b, 256u));

    if (!h_top_weights_pinned_) {
        void* hp = cuda_->alloc_pinned(tw_b, CudaRuntime::PINNED_PORTABLE);
        if (!hp) { err = "cuMemHostAlloc failed for pinned top_weights staging"; return false; }
        h_top_weights_pinned_ = hp;
        h_top_weights_bytes_  = tw_b;
        pinned_host_bytes_   += tw_b;
    }

    // Slot 2 is dedicated to VRAM-hot batches (enables 100% overlap of hot GPU compute with si=0 PCIe H2D!)
    {
        size_t dummy_sz = 0;
        if (!alloc_vram_checked(d_pair_to_tok_[2],  d_pair_to_tok_bytes_,  p2t_b,  "d_pair_to_tok_hot")) return false;
        if (!alloc_vram_checked(d_rank_to_pair_[2], d_rank_to_pair_bytes_, r2p_b,  "d_rank_to_pair_hot")) return false;
        if (!alloc_vram_checked(d_descs_gate_[2],   d_descs_bytes_,        desc_b, "d_descs_gate_hot")) return false;
        if (!alloc_vram_checked(d_descs_up_[2],     dummy_sz,              desc_b, "d_descs_up_hot")) return false;
        if (!alloc_vram_checked(d_descs_down_[2],   dummy_sz,              desc_b, "d_descs_down_hot")) return false;
        if (!h_meta_pinned_[2]) {
            void* hp = cuda_->alloc_pinned(h_meta_slot_bytes_, CudaRuntime::PINNED_PORTABLE);
            if (!hp) { err = "cuMemHostAlloc failed for VRAM-hot pinned metadata staging"; return false; }
            h_meta_pinned_[2]   = hp;
            pinned_host_bytes_ += h_meta_slot_bytes_;
        }
        if (!ev_hot_meta_done_) {
            ev_hot_meta_done_ = cuda_->create_event(true);
            if (!ev_hot_meta_done_) { err = "Failed to create ev_hot_meta_done_"; return false; }
        }
    }

    const int n_slots = std::clamp(n_pcie_slabs_needed, 0, 2);
    for (int s = 0; s < n_slots; ++s) {
        size_t dummy_sz = 0;
        if (!alloc_vram_checked(d_pair_to_tok_[s],  dummy_sz, p2t_b,  "d_pair_to_tok")) return false;
        if (!alloc_vram_checked(d_rank_to_pair_[s], dummy_sz, r2p_b,  "d_rank_to_pair")) return false;
        if (!alloc_vram_checked(d_descs_gate_[s],   dummy_sz, desc_b, "d_descs_gate")) return false;
        if (!alloc_vram_checked(d_descs_up_[s],     dummy_sz, desc_b, "d_descs_up")) return false;
        if (!alloc_vram_checked(d_descs_down_[s],   dummy_sz, desc_b, "d_descs_down")) return false;
        if (!d_slab_[s]) {
            if (!alloc_vram_checked(d_slab_[s], dummy_sz, static_cast<size_t>(slab_budget_bytes_), "d_slab")) return false;
        }
        if (!h_slab_pinned_[s]) {
            void* hp = cuda_->alloc_pinned(static_cast<size_t>(slab_budget_bytes_), CudaRuntime::PINNED_PORTABLE);
            if (!hp) {
                err = "cuMemHostAlloc failed for Ping-Pong PCIe staging slab";
                return false;
            }
            h_slab_pinned_[s] = hp;
            h_slab_bytes_[s]  = static_cast<size_t>(slab_budget_bytes_);
            pinned_host_bytes_ += h_slab_bytes_[s];
        }
        if (!h_meta_pinned_[s]) {
            void* hp = cuda_->alloc_pinned(h_meta_slot_bytes_, CudaRuntime::PINNED_PORTABLE);
            if (!hp) {
                err = "cuMemHostAlloc failed for Ping-Pong pinned metadata staging";
                return false;
            }
            h_meta_pinned_[s]   = hp;
            pinned_host_bytes_ += h_meta_slot_bytes_;
        }
        if (!ev_h2d_done_[s])  ev_h2d_done_[s]  = cuda_->create_event(true);
        if (!ev_comp_done_[s]) ev_comp_done_[s] = cuda_->create_event(true);
        if (!ev_h2d_done_[s] || !ev_comp_done_[s]) {
            err = "Failed to create CUDA events for Ping-Pong overlap";
            return false;
        }
    }
    return true;
}

bool PrefillPingPongExecutor::stage_and_upload_slab_meta(const PingPongSlabPlan& slab,
                                                         int meta_slot,
                                                         CUstream_t upload_stream,
                                                         std::string& err) {
    auto* base = static_cast<uint8_t*>(h_meta_pinned_[meta_slot]);
    if (!base) {
        err = "Missing pinned metadata staging buffer for slot " + std::to_string(meta_slot);
        return false;
    }
    const size_t p2t_bytes  = slab.pair_to_token.size() * sizeof(int32_t);
    const size_t r2p_bytes  = slab.rank_to_local_pair.size() * sizeof(int32_t);
    const size_t desc_bytes = slab.gate_descs.size() * sizeof(GroupedExpertDesc);

    if (p2t_bytes > 0)  std::memcpy(base + 0,             slab.pair_to_token.data(),      p2t_bytes);
    if (r2p_bytes > 0)  std::memcpy(base + meta_off_r2p_, slab.rank_to_local_pair.data(), r2p_bytes);
    if (desc_bytes > 0) {
        std::memcpy(base + meta_off_dg_, slab.gate_descs.data(), desc_bytes);
        std::memcpy(base + meta_off_du_, slab.up_descs.data(),   desc_bytes);
        std::memcpy(base + meta_off_dd_, slab.down_descs.data(), desc_bytes);
    }

    if ((p2t_bytes > 0  && !cuda_->h2d_async(d_pair_to_tok_[meta_slot],  base + 0,             p2t_bytes,  upload_stream)) ||
        (r2p_bytes > 0  && !cuda_->h2d_async(d_rank_to_pair_[meta_slot], base + meta_off_r2p_, r2p_bytes,  upload_stream)) ||
        (desc_bytes > 0 && !cuda_->h2d_async(d_descs_gate_[meta_slot],   base + meta_off_dg_,  desc_bytes, upload_stream)) ||
        (desc_bytes > 0 && !cuda_->h2d_async(d_descs_up_[meta_slot],     base + meta_off_du_,  desc_bytes, upload_stream)) ||
        (desc_bytes > 0 && !cuda_->h2d_async(d_descs_down_[meta_slot],   base + meta_off_dd_,  desc_bytes, upload_stream))) {
        err = "Pinned async H2D failed for slab metadata";
        return false;
    }
    return true;
}

bool PrefillPingPongExecutor::launch_dense_gemm(GGMLType w_type,
                                                CUdeviceptr_t d_W,
                                                CUdeviceptr_t d_X,
                                                CUdeviceptr_t d_Y,
                                                int32_t K, int32_t N, int32_t M,
                                                CUstream_t stream,
                                                std::string& err,
                                                PrefillProjKind proj)
{
    if (!cuda_ || !cuda_->is_ready()) {
        err = "CudaRuntime is not ready for dense prefill GEMM";
        return false;
    }
    if (M <= 0 || N <= 0 || K <= 0) return true;

    PrefillTcMode eff_mode = resolve_effective_tc_mode(tc_mode_, proj);
    if (hc_use_bf16tc_ && tc_mode_ == PrefillTcMode::SELECTIVE_BF16 &&
        proj == PrefillProjKind::SENSITIVE_HC) {
        eff_mode = PrefillTcMode::BF16_TC;
    }

    // Wave 5 skinny BM=32, BN=32 Q8_0 auto-dispatch: eliminates wave quantization on
    // w_down_inj [512, 260] (40 -> 144 CTAs = 6 CTAs/SM), ssm_beta_alpha, idx_k, router!
    const char* kname = nullptr;
    int32_t tile      = (eff_mode != PrefillTcMode::FP32) ? 64 : 32;
    if (is_soa_ && w_type == GGMLType::Q8_0 && eff_mode != PrefillTcMode::FP32 &&
        (ceil_div_i32(N, 64) * ceil_div_i32(M, 64) < 72)) {
        const char* skinny = prefill_skinny_q8_0_kernel_name(eff_mode);
        if (skinny && cuda_->get_kernel(skinny) != nullptr) {
            kname = skinny;
            tile  = 32;
        }
    }
    if (!kname) {
        kname = prefill_dense_kernel_name(w_type, eff_mode, is_soa_);
    }
    if (!kname) {
        // Fallback to baseline exact FP32 GEMV kernel (e.g. F32 weights)
        if (!cuda_->launch_matmul(w_type, d_W, d_X, d_Y, K, N, M, stream)) {
            err = std::string("Baseline launch_matmul failed for type ") + ggml_type_traits(w_type).name;
            return false;
        }
        return true;
    }

    CUfunction_t fn = cuda_->get_kernel(kname);
    if (!fn) {
        err = std::string("Missing WP-E kernel in loaded PTX modules: ") + kname;
        return false;
    }

    const uint32_t gx = static_cast<uint32_t>(ceil_div_i32(N, tile));
    const uint32_t gy = static_cast<uint32_t>(ceil_div_i32(M, tile));
    void* params[]    = { &d_W, &d_X, &d_Y, &K, &N, &M };

    if (!cuda_->launch_kernel(fn, gx, gy, 1, 128, 1, 1, 0, params, stream)) {
        err = std::string("CUDA launch failed for ") + kname;
        return false;
    }
    return true;
}

bool PrefillPingPongExecutor::launch_hc_up_gated_mean(GGMLType w_type,
                                                      CUdeviceptr_t d_W_up,
                                                      CUdeviceptr_t d_X_lo,
                                                      CUdeviceptr_t d_Xn,
                                                      CUdeviceptr_t d_mixed_out,
                                                      int32_t K_lo, int32_t n_embd, int32_t hc, int32_t M,
                                                      CUstream_t stream,
                                                      std::string& err)
{
    if (!cuda_ || !cuda_->is_ready()) {
        err = "CudaRuntime is not ready for fused HC w_up + gated mean";
        return false;
    }
    if (M <= 0 || n_embd <= 0 || K_lo <= 0 || hc <= 0) return true;
    if (!is_soa_ || w_type != GGMLType::Q8_0) {
        err = "Fused HC w_up + gated mean requires Q8_0 .q4pack v2 SoA weights";
        return false;
    }

    PrefillTcMode eff_mode = resolve_effective_tc_mode(tc_mode_, PrefillProjKind::SENSITIVE_HC);
    if (hc_use_bf16tc_ && tc_mode_ == PrefillTcMode::SELECTIVE_BF16) {
        eff_mode = PrefillTcMode::BF16_TC;
    }
    const char* kname = prefill_hc_up_gated_mean_kernel_name(eff_mode);
    CUfunction_t fn = cuda_->get_kernel(kname);
    if (!fn) {
        err = std::string("Missing fused HC kernel in loaded PTX module: ") + kname;
        return false;
    }

    const int32_t tile = (eff_mode != PrefillTcMode::FP32) ? 64 : 32;
    const uint32_t gx  = static_cast<uint32_t>(ceil_div_i32(n_embd, tile));
    const uint32_t gy  = static_cast<uint32_t>(ceil_div_i32(M, tile));
    void* params[]     = { &d_W_up, &d_X_lo, &d_Xn, &d_mixed_out, &K_lo, &n_embd, &hc, &M };

    if (!cuda_->launch_kernel(fn, gx, gy, 1, 128, 1, 1, 0, params, stream)) {
        err = std::string("CUDA launch failed for ") + kname;
        return false;
    }
    return true;
}

bool PrefillPingPongExecutor::run_slab_on_gpu(const PrefillMoELayerInputs& in,
                                              const PingPongSlabPlan& slab,
                                              CUdeviceptr_t d_slab_weights,
                                              int meta_slot,
                                              bool meta_preloaded,
                                              std::string& err)
{
    if (slab.total_pairs <= 0 || slab.expert_ids.empty()) return true;

    // Hard runtime bounds guards preventing any OOB VRAM scratch / descriptor write (BUG-P2-5!)
    if (static_cast<uint32_t>(slab.total_pairs) > max_slab_pairs_) {
        err = "BUG-P2-5 guard: slab.total_pairs (" + std::to_string(slab.total_pairs) +
              ") exceeds allocated max_slab_pairs_ (" + std::to_string(max_slab_pairs_) + ")";
        return false;
    }
    if (!slab.is_vram_hot && slab.total_weight_bytes > slab_budget_bytes_) {
        err = "Slab weight bytes (" + std::to_string(slab.total_weight_bytes) +
              ") exceeds allocated slab_budget_bytes_ (" + std::to_string(slab_budget_bytes_) + ")";
        return false;
    }
    if (slab.gate_descs.size() > cfg_.n_expert) {
        err = "Slab descriptor count exceeds allocated n_expert capacity";
        return false;
    }

    CUstream_t comp_s = cuda_->compute_stream();
    const int32_t B      = static_cast<int32_t>(in.batch_tokens);
    const int32_t K_emb  = static_cast<int32_t>(in.n_embd);
    const int32_t N_ff   = static_cast<int32_t>(in.n_ff_exp);
    const int32_t k_used = static_cast<int32_t>(in.k_used);
    const int32_t n_exp  = static_cast<int32_t>(slab.expert_ids.size());
    const int32_t n_pair = slab.total_pairs;

    // 1. Upload slab metadata via PINNED staging on comp_s ONLY if not already uploaded on copy_s!
    if (!meta_preloaded) {
        if (!stage_and_upload_slab_meta(slab, meta_slot, comp_s, err)) return false;
    }

    // 2. Gather chunk X[B, n_embd] -> d_x_slab[n_pair, n_embd]
    {
        CUfunction_t fn_gather = cuda_->get_kernel("q4_moe_gather_tokens_f32");
        if (!fn_gather) { err = "Missing kernel q4_moe_gather_tokens_f32"; return false; }
        CUdeviceptr_t dx = in.d_x;
        void* p[] = { &dx, &d_pair_to_tok_[meta_slot], &d_x_slab_,
                      const_cast<int32_t*>(&n_pair), const_cast<int32_t*>(&K_emb) };
        if (!cuda_->launch_kernel(fn_gather, static_cast<uint32_t>(n_pair), 1, 1, 256, 1, 1, 0, p, comp_s)) {
            err = "Launch failed for q4_moe_gather_tokens_f32";
            return false;
        }
    }

    // Unified Grouped-GEMM path (#81 + Wave 4 FmtNCL4 + Wave 5c Small-M_e BM=32x64):
    //   - VRAM-hot batches (`slab.is_vram_hot == true`, `d_slab_weights == 0`): `.q4pack` v2 via absolute 64-bit ptrs
    //   - Cold PCIe NCL-4 slabs (`slab.is_ncl4 == true`):
    //       * `slab.bm_tile == 32 && moe_eff_tc == BF16_TC` -> `q4_bf16tc_grouped_ncl4_m32_*` (8 KiB SMEM, 6 CTAs/SM!)
    //       * otherwise -> `q4_*_grouped_ncl4_*` (10.5 KiB SMEM, 4 CTAs/SM!)
    //   - Cold PCIe .q4pack/AoS slabs (`slab.is_ncl4 == false`): `q4_*_grouped_{soa,aos}_*`
    const PrefillTcMode moe_eff_tc = resolve_effective_tc_mode(tc_mode_, PrefillProjKind::HEAVY_MOE_FFN);
    const char* kg = nullptr;
    const char* ku = nullptr;
    const char* kd = nullptr;
    if (slab.is_ncl4 && slab.bm_tile == 32 && moe_eff_tc == PrefillTcMode::BF16_TC) {
        const char* kg32 = prefill_grouped_ncl4_m32_kernel_name(in.gate_type, moe_eff_tc);
        const char* ku32 = prefill_grouped_ncl4_m32_kernel_name(in.up_type,   moe_eff_tc);
        const char* kd32 = prefill_grouped_ncl4_m32_kernel_name(in.down_type, moe_eff_tc);
        if (kg32 && ku32 && kd32 &&
            cuda_->get_kernel(kg32) && cuda_->get_kernel(ku32) && cuda_->get_kernel(kd32)) {
            kg = kg32; ku = ku32; kd = kd32;
        }
    }
    if (!kg || !ku || !kd) {
        kg = slab.is_ncl4
                 ? prefill_grouped_ncl4_kernel_name(in.gate_type, moe_eff_tc)
                 : prefill_grouped_kernel_name(in.gate_type, moe_eff_tc, is_soa_);
        ku = slab.is_ncl4
                 ? prefill_grouped_ncl4_kernel_name(in.up_type, moe_eff_tc)
                 : prefill_grouped_kernel_name(in.up_type, moe_eff_tc, is_soa_);
        kd = slab.is_ncl4
                 ? prefill_grouped_ncl4_kernel_name(in.down_type, moe_eff_tc)
                 : prefill_grouped_kernel_name(in.down_type, moe_eff_tc, is_soa_);
    }
    const bool use_grouped = (kg != nullptr) && (ku != nullptr) && (kd != nullptr);

    if (use_grouped) {
        CUfunction_t fg = cuda_->get_kernel(kg);
        CUfunction_t fu = cuda_->get_kernel(ku);
        CUfunction_t fd = cuda_->get_kernel(kd);
        if (!fg || !fu || !fd) {
            err = std::string("Missing grouped GEMM kernel in loaded PTX module: ") + kg;
            return false;
        }

        const int32_t tile = (moe_eff_tc != PrefillTcMode::FP32) ? 64 : 32;
        const uint32_t gy  = static_cast<uint32_t>(slab.total_m_tiles);

        // Gate grouped GEMM: [n_pair, K_emb] -> [n_pair, N_ff]
        {
            const uint32_t gx = static_cast<uint32_t>(ceil_div_i32(N_ff, tile));
            void* p[] = { &d_slab_weights, &d_descs_gate_[meta_slot], const_cast<int32_t*>(&n_exp),
                          &d_x_slab_, &d_gate_slab_, const_cast<int32_t*>(&K_emb), const_cast<int32_t*>(&N_ff) };
            if (!cuda_->launch_kernel(fg, gx, gy, 1, 128, 1, 1, 0, p, comp_s)) {
                err = std::string("Grouped gate GEMM launch failed: ") + kg;
                return false;
            }
        }
        // Up grouped GEMM: [n_pair, K_emb] -> [n_pair, N_ff]
        {
            const uint32_t gx = static_cast<uint32_t>(ceil_div_i32(N_ff, tile));
            void* p[] = { &d_slab_weights, &d_descs_up_[meta_slot], const_cast<int32_t*>(&n_exp),
                          &d_x_slab_, &d_up_slab_, const_cast<int32_t*>(&K_emb), const_cast<int32_t*>(&N_ff) };
            if (!cuda_->launch_kernel(fu, gx, gy, 1, 128, 1, 1, 0, p, comp_s)) {
                err = std::string("Grouped up GEMM launch failed: ") + ku;
                return false;
            }
        }
        // SwiGLU activation: silu(gate) * up (ONE fused launch across all experts in slab/hot batch!)
        if (!cuda_->launch_silu_mul(d_gate_slab_, d_up_slab_, d_gate_slab_, n_pair * N_ff, comp_s)) {
            err = "launch_silu_mul failed on grouped slab";
            return false;
        }
        // Down grouped GEMM: [n_pair, N_ff] -> [n_pair, K_emb]
        {
            const uint32_t gx = static_cast<uint32_t>(ceil_div_i32(K_emb, tile));
            void* p[] = { &d_slab_weights, &d_descs_down_[meta_slot], const_cast<int32_t*>(&n_exp),
                          &d_gate_slab_, &d_y_slab_, const_cast<int32_t*>(&N_ff), const_cast<int32_t*>(&K_emb) };
            if (!cuda_->launch_kernel(fd, gx, gy, 1, 128, 1, 1, 0, p, comp_s)) {
                err = std::string("Grouped down GEMM launch failed: ") + kd;
                return false;
            }
        }
    } else if (slab.is_vram_hot) {
        // Fallback only for non-routed dense types (e.g. Q8_0/Q6_K) if ever passed as VRAM-hot experts
        for (size_t i = 0; i < slab.expert_ids.size(); ++i) {
            const int32_t eid = slab.expert_ids[i];
            const auto& dg    = slab.gate_descs[i];
            const CUdeviceptr_t dx_e = d_x_slab_    + static_cast<uint64_t>(dg.token_offset) * K_emb * sizeof(float);
            const CUdeviceptr_t dg_e = d_gate_slab_ + static_cast<uint64_t>(dg.token_offset) * N_ff  * sizeof(float);
            const CUdeviceptr_t du_e = d_up_slab_   + static_cast<uint64_t>(dg.token_offset) * N_ff  * sizeof(float);
            const CUdeviceptr_t dy_e = d_y_slab_    + static_cast<uint64_t>(dg.token_offset) * K_emb * sizeof(float);

            if (!launch_dense_gemm(in.gate_type, in.hot_exp_gate[eid], dx_e, dg_e, K_emb, N_ff, dg.token_count, comp_s, err)) return false;
            if (!launch_dense_gemm(in.up_type,   in.hot_exp_up[eid],   dx_e, du_e, K_emb, N_ff, dg.token_count, comp_s, err)) return false;
            if (!cuda_->launch_silu_mul(dg_e, du_e, dg_e, dg.token_count * N_ff, comp_s)) {
                err = "launch_silu_mul failed on VRAM hot expert";
                return false;
            }
            if (!launch_dense_gemm(in.down_type, in.hot_exp_down[eid], dg_e, dy_e, N_ff, K_emb, dg.token_count, comp_s, err)) return false;
        }
    } else {
        err = "Unsupported routed expert quantization type for grouped GEMM";
        return false;
    }

    // 3. Order-invariant FP64 slab accumulation into d_y_accum_f64_[B, K_emb] (ZERO atomics!)
    {
        CUfunction_t fn_acc = cuda_->get_kernel("q4_moe_slab_accum_f64");
        if (!fn_acc) { err = "Missing kernel q4_moe_slab_accum_f64"; return false; }
        const uint32_t gx = static_cast<uint32_t>(ceil_div_i32(K_emb, 256));
        void* p[] = { &d_y_slab_, &d_rank_to_pair_[meta_slot], &d_top_weights_, &d_y_accum_f64_,
                      const_cast<int32_t*>(&B), const_cast<int32_t*>(&K_emb), const_cast<int32_t*>(&k_used) };
        if (!cuda_->launch_kernel(fn_acc, gx, static_cast<uint32_t>(B), 1, 256, 1, 1, 0, p, comp_s)) {
            err = "Launch failed for q4_moe_slab_accum_f64";
            return false;
        }
    }
    return true;
}

void PrefillPingPongExecutor::run_cpu_experts(const PrefillMoELayerInputs& in,
                                              const MoEGroupPlan& plan,
                                              std::vector<float>& cpu_y_out) const
{
    const uint32_t n_embd = in.n_embd;
    const uint32_t n_ff   = in.n_ff_exp;
    cpu_y_out.assign(static_cast<size_t>(plan.cpu_pairs) * n_embd, 0.0f);
    if (plan.cpu_pairs == 0 || !in.h_x) return;

    const size_t n_cpu_exp = plan.cpu_expert_ids.size();
    const int n_threads    = static_cast<int>(plan.cpu_threads);

    // Wave 4 + BUG-P2-3: per-expert dispatch supporting mixed NCL-4 Compact + .q4pack v2 SoA!
    //   1. Cold expert with `cold_ncl4_mask[eid] != 0` & NCL-4 supported dims -> WP-C `cold_expert_ffn_ncl4`
    //      (0-ULP FP32 FMA default; M>=2 outlier-guarded INT16 vpmaddwd when `in.enable_cpu_i16_madd`).
    //   2. is_soa_ == true + WP-C supported SoA types -> WP-C `cold_expert_ffn_single(..., is_soa=true)`.
    //   3. Generic .q4pack v2 SoA fallback (`matmul_soa_generic_cpu`) or raw GGML AoS (`matmul_cpu`).
    const bool dims_tile32 =
        (n_embd % static_cast<uint32_t>(cpu_avx2::Q4_SOA_TILE_R) == 0u) &&
        (n_ff   % static_cast<uint32_t>(cpu_avx2::Q4_SOA_TILE_R) == 0u);
    const bool ncl4_types_ok =
        dims_tile32 &&
        (n_embd % static_cast<uint32_t>(QK_K) == 0u) &&
        (n_ff   % static_cast<uint32_t>(QK_K) == 0u) &&
        cpu_avx2::ncl4_supported_type(in.gate_type) &&
        cpu_avx2::ncl4_supported_type(in.up_type) &&
        cpu_avx2::ncl4_supported_type(in.down_type);
    const bool use_fast_avx2_soa =
        is_soa_ && dims_tile32 &&
        cpu_avx2::soa_supported_type(in.gate_type) &&
        cpu_avx2::soa_supported_type(in.up_type) &&
        cpu_avx2::soa_supported_type(in.down_type);
    const bool has_any_ncl4 = (in.cold_ncl4_mask != nullptr) && ncl4_types_ok;

    const uint64_t ncl4_gb = (in.ncl4_gate_expert_bytes > 0)
                                 ? in.ncl4_gate_expert_bytes
                                 : (ncl4_types_ok ? ncl4_compact_matrix_bytes(in.gate_type, n_embd, n_ff) : 0u);
    const uint64_t ncl4_ub = (in.ncl4_up_expert_bytes > 0)
                                 ? in.ncl4_up_expert_bytes
                                 : (ncl4_types_ok ? ncl4_compact_matrix_bytes(in.up_type, n_embd, n_ff) : 0u);
    const uint64_t ncl4_db = (in.ncl4_down_expert_bytes > 0)
                                 ? in.ncl4_down_expert_bytes
                                 : (ncl4_types_ok ? ncl4_compact_matrix_bytes(in.down_type, n_ff, n_embd) : 0u);

    if (use_fast_avx2_soa || has_any_ncl4) {
        struct CpuMicroTask {
            size_t  ei      = 0;
            int32_t m_start = 0;
            int32_t m_len   = 0;
        };
        std::vector<CpuMicroTask> tasks;
        tasks.reserve(n_cpu_exp * 2u);
        for (size_t ei = 0; ei < n_cpu_exp; ++ei) {
            const int32_t m_e = plan.cpu_expert_counts[ei];
            for (int32_t m0 = 0; m0 < m_e; m0 += cpu_avx2::Q4_MAX_MICRO_M) {
                const int32_t chunk = std::min<int32_t>(m_e - m0, cpu_avx2::Q4_MAX_MICRO_M);
                tasks.push_back(CpuMicroTask{ei, m0, chunk});
            }
        }

        auto run_task_range = [&](int64_t t0, int64_t t1) {
            cpu_avx2::CpuKernelOptions opt{};
            opt.enable_vnni     = false; // Strictly default OFF per Red-Team #42/#50!
            opt.enable_i16_madd = in.enable_cpu_i16_madd;
            for (int64_t ti = t0; ti < t1; ++ti) {
                const CpuMicroTask& t = tasks[static_cast<size_t>(ti)];
                const int32_t eid = plan.cpu_expert_ids[t.ei];
                const int32_t off = plan.cpu_expert_offsets[t.ei];
                const bool is_ncl4_e = has_any_ncl4 && (eid >= 0) &&
                                       (static_cast<uint32_t>(eid) < in.n_expert) &&
                                       (in.cold_ncl4_mask[eid] != 0);
                const uint64_t gb = is_ncl4_e ? ncl4_gb : in.gate_expert_bytes;
                const uint64_t ub = is_ncl4_e ? ncl4_ub : in.up_expert_bytes;
                const uint64_t db = is_ncl4_e ? ncl4_db : in.down_expert_bytes;
                const uint8_t* wg = resolve_cold_expert_ptr(in.h_cold_gate_ptrs, in.h_gate_exps, gb, eid);
                const uint8_t* wu = resolve_cold_expert_ptr(in.h_cold_up_ptrs,   in.h_up_exps,   ub, eid);
                const uint8_t* wd = resolve_cold_expert_ptr(in.h_cold_down_ptrs, in.h_down_exps, db, eid);
                if (!wg || !wu || !wd) continue;

                const float* x_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                float*       y_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                for (int32_t j = 0; j < t.m_len; ++j) {
                    const int32_t tok = plan.cpu_pair_to_token[static_cast<size_t>(off + t.m_start + j)];
                    x_ptrs[j] = in.h_x + static_cast<size_t>(tok) * n_embd;
                    y_ptrs[j] = cpu_y_out.data() + static_cast<size_t>(off + t.m_start + j) * n_embd;
                }
                if (is_ncl4_e) {
                    cpu_avx2::cold_expert_ffn_ncl4(
                        in.gate_type, wg, in.up_type, wu, in.down_type, wd,
                        x_ptrs, y_ptrs, t.m_len,
                        static_cast<int64_t>(n_embd), static_cast<int64_t>(n_ff), opt);
                } else {
                    cpu_avx2::cold_expert_ffn_single(
                        in.gate_type, wg, in.up_type, wu, in.down_type, wd,
                        /*is_soa=*/is_soa_, x_ptrs, y_ptrs, t.m_len,
                        static_cast<int64_t>(n_embd), static_cast<int64_t>(n_ff), opt);
                }
            }
        };

        if (n_threads <= 1 || tasks.size() <= 1) {
            run_task_range(0, static_cast<int64_t>(tasks.size()));
        } else if (het_pool_ && het_pool_->is_initialized()) {
            // Wave 5: run cold prefill experts on pinned WP-C HetThreadPool (~67 GB/s NCL-4 DDR5!):
            //   - CPU_ONLY_14T -> DECODE_14T (6P+8E, zero SMT DDR5 contention)
            //   - Concurrent with GPU Ping-Pong slabs -> DECODE_20T (18T: leaves CPUs {11,1} 100% free
            //     for CUDA launch + 2-thread non-temporal slab pack!)
            //   - Pure CPU large batch -> COMPUTE_20T (all 20 logical CPUs)
            const het::HetPoolMode pool_mode =
                (plan.route_mode == PrefillRouteMode::CPU_ONLY_14T)
                    ? het::HetPoolMode::DECODE_14T
                    : (!plan.pcie_slabs.empty() ? het::HetPoolMode::DECODE_20T
                                                : het::HetPoolMode::COMPUTE_20T);
            het_pool_->parallel_for_strips(
                static_cast<int64_t>(tasks.size()), pool_mode, /*vnni_ratio=*/false,
                het::HetSchedulePolicy::DYNAMIC_STRIDE_STEAL,
                [&](int64_t t0, int64_t t1, int /*wid*/) { run_task_range(t0, t1); });
        } else {
            PersistentThreadPool::instance().parallel_for(
                static_cast<int64_t>(tasks.size()), n_threads, run_task_range);
        }
        return;
    }

    // Generic .q4pack v2 SoA fallback OR raw GGML AoS path
    auto run_one_expert = [&](size_t ei) {
        const int32_t eid   = plan.cpu_expert_ids[ei];
        const int32_t off   = plan.cpu_expert_offsets[ei];
        const int32_t m_e   = plan.cpu_expert_counts[ei];
        const uint8_t* wg   = resolve_cold_expert_ptr(in.h_cold_gate_ptrs, in.h_gate_exps, in.gate_expert_bytes, eid);
        const uint8_t* wu   = resolve_cold_expert_ptr(in.h_cold_up_ptrs,   in.h_up_exps,   in.up_expert_bytes,   eid);
        const uint8_t* wd   = resolve_cold_expert_ptr(in.h_cold_down_ptrs, in.h_down_exps, in.down_expert_bytes, eid);
        if (!wg || !wu || !wd) return;

        std::vector<float> x_e(static_cast<size_t>(m_e) * n_embd);
        for (int32_t m = 0; m < m_e; ++m) {
            const int32_t tok = plan.cpu_pair_to_token[static_cast<size_t>(off + m)];
            std::memcpy(x_e.data() + static_cast<size_t>(m) * n_embd,
                        in.h_x + static_cast<size_t>(tok) * n_embd,
                        n_embd * sizeof(float));
        }

        std::vector<float> gate_e(static_cast<size_t>(m_e) * n_ff);
        std::vector<float> up_e(static_cast<size_t>(m_e) * n_ff);
        const int inner_nt = (n_cpu_exp < static_cast<size_t>(n_threads)) ? n_threads : 1;

        if (is_soa_) {
            matmul_soa_generic_cpu(in.gate_type, wg, x_e.data(), gate_e.data(), n_embd, n_ff, m_e, inner_nt);
            matmul_soa_generic_cpu(in.up_type,   wu, x_e.data(), up_e.data(),   n_embd, n_ff, m_e, inner_nt);
            for (size_t i = 0; i < gate_e.size(); ++i) {
                gate_e[i] = ops::silu_f32(gate_e[i]) * up_e[i];
            }
            matmul_soa_generic_cpu(in.down_type, wd, gate_e.data(),
                                   cpu_y_out.data() + static_cast<size_t>(off) * n_embd,
                                   n_ff, n_embd, m_e, inner_nt);
        } else {
            matmul_cpu(in.gate_type, wg, x_e.data(), gate_e.data(), n_embd, n_ff, m_e, inner_nt);
            matmul_cpu(in.up_type,   wu, x_e.data(), up_e.data(),   n_embd, n_ff, m_e, inner_nt);
            for (size_t i = 0; i < gate_e.size(); ++i) {
                gate_e[i] = ops::silu_f32(gate_e[i]) * up_e[i];
            }
            matmul_cpu(in.down_type, wd, gate_e.data(),
                       cpu_y_out.data() + static_cast<size_t>(off) * n_embd,
                       n_ff, n_embd, m_e, inner_nt);
        }
    };

    if (n_cpu_exp >= static_cast<size_t>(n_threads)) {
        PersistentThreadPool::instance().parallel_for(
            static_cast<int64_t>(n_cpu_exp), n_threads,
            [&](int64_t r0, int64_t r1) {
                for (int64_t i = r0; i < r1; ++i) run_one_expert(static_cast<size_t>(i));
            });
    } else {
        for (size_t i = 0; i < n_cpu_exp; ++i) run_one_expert(i);
    }
}

bool pack_pcie_slab_host(
    const PingPongSlabPlan& sp,
    const PrefillMoELayerInputs& in,
    void* dst_pinned_slab,
    uint64_t dst_capacity_bytes,
    std::string& err)
{
    if (sp.expert_ids.empty() || sp.total_weight_bytes == 0) return true;
    if (!dst_pinned_slab) {
        err = "pack_pcie_slab_host: null destination pinned slab";
        return false;
    }
    if (sp.total_weight_bytes > dst_capacity_bytes) {
        err = "pack_pcie_slab_host: slab total_weight_bytes (" + std::to_string(sp.total_weight_bytes) +
              ") exceeds capacity (" + std::to_string(dst_capacity_bytes) + ")";
        return false;
    }
    const size_t n_exp = sp.expert_ids.size();
    if (sp.gate_descs.size() != n_exp || sp.up_descs.size() != n_exp || sp.down_descs.size() != n_exp) {
        err = "pack_pcie_slab_host: descriptor vector size mismatch";
        return false;
    }

    // Resolve exact per-matrix byte sizes for this slab (NCL-4 Compact vs .q4pack v2 / AoS)
    const uint64_t slab_gb = sp.is_ncl4
                                 ? ((in.ncl4_gate_expert_bytes > 0)
                                        ? in.ncl4_gate_expert_bytes
                                        : ncl4_compact_matrix_bytes(in.gate_type, in.n_embd, in.n_ff_exp))
                                 : in.gate_expert_bytes;
    const uint64_t slab_ub = sp.is_ncl4
                                 ? ((in.ncl4_up_expert_bytes > 0)
                                        ? in.ncl4_up_expert_bytes
                                        : ncl4_compact_matrix_bytes(in.up_type, in.n_embd, in.n_ff_exp))
                                 : in.up_expert_bytes;
    const uint64_t slab_db = sp.is_ncl4
                                 ? ((in.ncl4_down_expert_bytes > 0)
                                        ? in.ncl4_down_expert_bytes
                                        : ncl4_compact_matrix_bytes(in.down_type, in.n_ff_exp, in.n_embd))
                                 : in.down_expert_bytes;

    // Validate all cold source pointers up front before starting 2-way streaming copy
    std::vector<const uint8_t*> src_g(n_exp), src_u(n_exp), src_d(n_exp);
    for (size_t ei = 0; ei < n_exp; ++ei) {
        const int32_t eid = sp.expert_ids[ei];
        if (eid < 0 || static_cast<uint32_t>(eid) >= in.n_expert) {
            err = "pack_pcie_slab_host: expert_id out of range: " + std::to_string(eid);
            return false;
        }
        src_g[ei] = resolve_cold_expert_ptr(in.h_cold_gate_ptrs, in.h_gate_exps, slab_gb, eid);
        src_u[ei] = resolve_cold_expert_ptr(in.h_cold_up_ptrs,   in.h_up_exps,   slab_ub, eid);
        src_d[ei] = resolve_cold_expert_ptr(in.h_cold_down_ptrs, in.h_down_exps, slab_db, eid);
        if (!src_g[ei] || !src_u[ei] || !src_d[ei]) {
            err = "Missing cold host weight pointer for expert " + std::to_string(eid);
            return false;
        }
    }

    auto* dst_base = static_cast<uint8_t*>(dst_pinned_slab);
    const size_t gb = static_cast<size_t>(slab_gb);
    const size_t ub = static_cast<size_t>(slab_ub);
    const size_t db = static_cast<size_t>(slab_db);

    auto copy_range = [&](size_t e0, size_t e1) {
        for (size_t ei = e0; ei < e1; ++ei) {
            memcpy_stream_to_pinned(dst_base + sp.gate_descs[ei].weight_byte_offset, src_g[ei], gb);
            memcpy_stream_to_pinned(dst_base + sp.up_descs[ei].weight_byte_offset,   src_u[ei], ub);
            memcpy_stream_to_pinned(dst_base + sp.down_descs[ei].weight_byte_offset, src_d[ei], db);
        }
        fence_stream_stores(); // Flush WC buffers globally visible before CUDA PCIe DMA!
    };

    // Split >= 2 MiB multi-expert slabs across 2 threads (dedicated worker + caller) -> 0 collision
    // with PersistentThreadPool running concurrent run_cpu_experts()!
    if (n_exp >= 2u && sp.total_weight_bytes >= (2ULL << 20)) {
        const size_t mid = n_exp / 2u;
        DedicatedSlabPackWorker::instance().run_2way(
            [&]() { copy_range(0, mid); },
            [&]() { copy_range(mid, n_exp); });
    } else {
        copy_range(0, n_exp);
    }
    return true;
}

bool PrefillPingPongExecutor::execute_moe_chunk(const PrefillMoELayerInputs& in,
                                                PrefillMoEExecStats* stats_out,
                                                std::string& err)
{
    err.clear();
    if (!initialized_) {
        err = "PrefillPingPongExecutor is not initialized";
        return false;
    }
    if (in.batch_tokens == 0) return true;
    if (in.batch_tokens > max_chunk_tokens_) {
        err = "Batch tokens exceeds executor max_chunk_tokens (" + std::to_string(max_chunk_tokens_) + ")";
        return false;
    }

    const double t0 = now_ms();
    const bool use_gpu = (cuda_ != nullptr) && cuda_->is_ready() && (in.d_x != 0) && (in.d_y != 0);

    std::vector<uint8_t> hot_mask(in.n_expert, 0);
    if (use_gpu && in.hot_exp_gate && in.hot_exp_up && in.hot_exp_down) {
        for (uint32_t e = 0; e < in.n_expert; ++e) {
            if (in.hot_exp_gate[e] != 0 && in.hot_exp_up[e] != 0 && in.hot_exp_down[e] != 0) {
                hot_mask[e] = 1;
            }
        }
    }

    PrefillHardwareProfile eff_hw = hw_;
    eff_hw.slab_budget_bytes = slab_budget_bytes_;
    eff_hw.max_slab_pairs    = max_slab_pairs_;
    eff_hw.max_chunk_tokens  = max_chunk_tokens_;

    const bool ncl4_layer_ok =
        (in.cold_ncl4_mask != nullptr) &&
        cpu_avx2::ncl4_supported_type(in.gate_type) &&
        cpu_avx2::ncl4_supported_type(in.up_type) &&
        cpu_avx2::ncl4_supported_type(in.down_type) &&
        (in.n_embd % static_cast<uint32_t>(QK_K) == 0u) &&
        (in.n_ff_exp % static_cast<uint32_t>(QK_K) == 0u) &&
        (in.n_embd % static_cast<uint32_t>(cpu_avx2::Q4_SOA_TILE_R) == 0u) &&
        (in.n_ff_exp % static_cast<uint32_t>(cpu_avx2::Q4_SOA_TILE_R) == 0u);
    const uint64_t ncl4_gb = ncl4_layer_ok
                                 ? ((in.ncl4_gate_expert_bytes > 0)
                                        ? in.ncl4_gate_expert_bytes
                                        : ncl4_compact_matrix_bytes(in.gate_type, in.n_embd, in.n_ff_exp))
                                 : 0u;
    const uint64_t ncl4_ub = ncl4_layer_ok
                                 ? ((in.ncl4_up_expert_bytes > 0)
                                        ? in.ncl4_up_expert_bytes
                                        : ncl4_compact_matrix_bytes(in.up_type, in.n_embd, in.n_ff_exp))
                                 : 0u;
    const uint64_t ncl4_db = ncl4_layer_ok
                                 ? ((in.ncl4_down_expert_bytes > 0)
                                        ? in.ncl4_down_expert_bytes
                                        : ncl4_compact_matrix_bytes(in.down_type, in.n_ff_exp, in.n_embd))
                                 : 0u;

    MoEGroupPlan plan = build_moe_group_plan(
        in.batch_tokens, in.n_expert, in.k_used, in.top_ids, hot_mask.data(),
        in.gate_expert_bytes, in.up_expert_bytes, in.down_expert_bytes,
        in.n_embd, in.n_ff_exp, tc_mode_, use_gpu, eff_hw,
        ncl4_layer_ok ? in.cold_ncl4_mask : nullptr, ncl4_gb, ncl4_ub, ncl4_db);

    // Pure CPU fallback path
    if (!use_gpu) {
        std::vector<float> cpu_y;
        const double tc0 = now_ms();
        run_cpu_experts(in, plan, cpu_y);
        const double tc_ms = now_ms() - tc0;

        if (in.h_y) {
            for (uint32_t b = 0; b < in.batch_tokens; ++b) {
                for (uint32_t i = 0; i < in.n_embd; ++i) {
                    double acc = (in.h_shared_out && in.h_shared_gate)
                                     ? (static_cast<double>(in.h_shared_gate[b]) *
                                        static_cast<double>(in.h_shared_out[static_cast<size_t>(b) * in.n_embd + i]))
                                     : 0.0;
                    for (uint32_t r = 0; r < in.k_used; ++r) {
                        const uint32_t br = b * in.k_used + r;
                        const int32_t  lp = plan.cpu_rank_to_local_pair[br];
                        if (lp >= 0) {
                            acc += static_cast<double>(in.top_weights[br]) *
                                   static_cast<double>(cpu_y[static_cast<size_t>(lp) * in.n_embd + i]);
                        }
                    }
                    in.h_y[static_cast<size_t>(b) * in.n_embd + i] = static_cast<float>(acc);
                }
            }
        }

        if (stats_out) {
            stats_out->route_mode        = plan.route_mode;
            stats_out->slabs_transferred = 0;
            stats_out->pcie_bytes_copied = 0;
            stats_out->hot_pairs         = 0;
            stats_out->gpu_slab_pairs    = 0;
            stats_out->cpu_pairs         = plan.cpu_pairs;
            stats_out->gpu_ms            = 0.0;
            stats_out->cpu_ms            = tc_ms;
            stats_out->total_ms          = now_ms() - t0;
        }
        return true;
    }

    // GPU + Ping-Pong PCIe + Concurrent CPU Co-Compute path
    const int n_pcie_slabs_needed = std::min<int>(2, static_cast<int>(plan.pcie_slabs.size()));
    if (!ensure_gpu_scratch_and_pingpong(n_pcie_slabs_needed, err)) return false;

    CUstream_t comp_s = cuda_->compute_stream();
    CUstream_t copy_s = cuda_->copy_stream();

    // Zero FP64 MoE accumulator & upload top_weights via PINNED staging (0 implicit stream sync!)
    const size_t tw_bytes = static_cast<size_t>(in.batch_tokens) * in.k_used * sizeof(float);
    std::memcpy(h_top_weights_pinned_, in.top_weights, tw_bytes);
    if (!cuda_->memset_zero_async(d_y_accum_f64_,
                                  static_cast<size_t>(in.batch_tokens) * in.n_embd * sizeof(double), comp_s) ||
        !cuda_->h2d_async(d_top_weights_, h_top_weights_pinned_, tw_bytes, comp_s)) {
        err = "Failed to initialize GPU MoE FP64 accumulator";
        return false;
    }

    // 1. Kick off CPU co-compute asynchronously so it overlaps 100% with GPU hot + PCIe Ping-Pong!
    std::vector<float> cpu_y;
    double cpu_ms_local = 0.0;
    const bool has_cpu = (plan.cpu_pairs > 0);
    if (has_cpu) {
        PersistentAsyncDispatcher::instance().launch([&]() {
            const double tc0 = now_ms();
            run_cpu_experts(in, plan, cpu_y);
            cpu_ms_local = now_ms() - tc0;
        });
    }

    const double tg0 = now_ms();
    uint64_t pcie_copied = 0;

    // 2. Overlap VRAM-hot batches (comp_s, slot 2) with si=0 PCIe pack + H2D (copy_s, slot 0):
    //    Launch hp[0] immediately with 0 host stall so GPU starts computing at t=0.05ms, THEN
    //    immediately pack & kick si=0 H2D on copy_s BEFORE launching hp[1..H-1] (eliminates
    //    copy_s idle bubble even when hot_vram_batches.size() >= 3 -> zero layer-start PCIe stall!).
    bool si0_prestarted = false;
    auto kick_si0_h2d = [&]() -> bool {
        if (si0_prestarted || plan.pcie_slabs.empty()) return true;
        const auto& sp0 = plan.pcie_slabs[0];
        if (!pack_pcie_slab_host(sp0, in, h_slab_pinned_[0], slab_budget_bytes_, err)) {
            return false;
        }
        if (!cuda_->h2d_async(d_slab_[0], h_slab_pinned_[0],
                              static_cast<size_t>(sp0.total_weight_bytes), copy_s) ||
            !stage_and_upload_slab_meta(sp0, /*meta_slot=*/0, copy_s, err) ||
            !cuda_->record_event(ev_h2d_done_[0], copy_s)) {
            err = "Early Ping-Pong si=0 async H2D / event record failed";
            return false;
        }
        pcie_copied   += sp0.total_weight_bytes;
        si0_prestarted = true;
        return true;
    };

    for (size_t hi = 0; hi < plan.hot_vram_batches.size(); ++hi) {
        auto& hp = plan.hot_vram_batches[hi];
        if (hi > 0 && !cuda_->sync_event(ev_hot_meta_done_)) {
            if (has_cpu) PersistentAsyncDispatcher::instance().wait();
            err = "CUDA sync_event failed waiting on VRAM-hot pinned metadata slot";
            return false;
        }
        if (!populate_hot_vram_batch_descriptors(hp, in.hot_exp_gate, in.hot_exp_up, in.hot_exp_down,
                                                 in.n_expert, err) ||
            !stage_and_upload_slab_meta(hp, /*meta_slot=*/2, comp_s, err) ||
            !cuda_->record_event(ev_hot_meta_done_, comp_s) ||
            !run_slab_on_gpu(in, hp, /*d_slab_weights=*/0, /*meta_slot=*/2, /*meta_preloaded=*/true, err)) {
            if (has_cpu) PersistentAsyncDispatcher::instance().wait();
            return false;
        }
        if (hi == 0 && !plan.pcie_slabs.empty()) {
            if (!kick_si0_h2d()) {
                if (has_cpu) PersistentAsyncDispatcher::instance().wait();
                return false;
            }
        }
    }

    // 3. Execute <= 41.25 MiB PCIe Ping-Pong slabs via TRUE ZERO-STALL 3-stage pipeline (#88 + Wave 5c):
    //    Stage A (CPU): waits ONLY for `ev_h2d_done_[slot]` (previous H2D finished reading pinned host!)
    //                   and packs next slab via 2-thread non-temporal AVX2 streaming stores (0 L3 thrash!).
    //    Stage B (copy_s): GPU-side `wait_event(ev_comp_done_[slot], copy_s)` (0 CPU stall!) before
    //                      ALL pinned H2D transfers (`d_slab_[slot]` + pinned meta slot `slot`) + `record_event(ev_h2d_done_)`.
    //    Stage C (comp_s): `wait_event(ev_h2d_done_[slot], comp_s)` -> `run_slab_on_gpu(meta_preloaded=true)` -> `record_event(ev_comp_done_)`.
    //    ZERO pageable >64 KiB h2d_async on comp_s -> 100% Pack || H2D || Compute || CPU overlap!
    bool slot_busy[2] = {false, false};
    for (size_t si = 0; si < plan.pcie_slabs.size(); ++si) {
        const auto& sp = plan.pcie_slabs[si];
        const int slot = static_cast<int>(si & 1u);

        if (!(si == 0 && si0_prestarted)) {
            if (slot_busy[slot]) {
                if (!cuda_->sync_event(ev_h2d_done_[slot])) {
                    if (has_cpu) PersistentAsyncDispatcher::instance().wait();
                    err = "CUDA sync_event failed waiting on Ping-Pong H2D pinned host slot";
                    return false;
                }
            }

            // Pack expert weights into 128B-aligned pinned staging buffer via 2-thread non-temporal copy
            if (!pack_pcie_slab_host(sp, in, h_slab_pinned_[slot], slab_budget_bytes_, err)) {
                if (has_cpu) PersistentAsyncDispatcher::instance().wait();
                return false;
            }

            // GPU-side synchronization: ensure compute_stream finished reading d_slab_[slot] & meta[slot] before H2D overwrites VRAM!
            if (slot_busy[slot]) {
                if (!cuda_->wait_event(ev_comp_done_[slot], copy_s)) {
                    if (has_cpu) PersistentAsyncDispatcher::instance().wait();
                    err = "Ping-Pong wait_event(ev_comp_done_, copy_s) failed";
                    return false;
                }
            }

            // Unidirectional pinned async H2D (weights + metadata) on copy_stream -> signal compute_stream!
            if (!cuda_->h2d_async(d_slab_[slot], h_slab_pinned_[slot],
                                  static_cast<size_t>(sp.total_weight_bytes), copy_s) ||
                !stage_and_upload_slab_meta(sp, slot, copy_s, err) ||
                !cuda_->record_event(ev_h2d_done_[slot], copy_s)) {
                if (has_cpu) PersistentAsyncDispatcher::instance().wait();
                err = "Ping-Pong async H2D / event record failed";
                return false;
            }
            pcie_copied += sp.total_weight_bytes;
        }

        if (!cuda_->wait_event(ev_h2d_done_[slot], comp_s) ||
            !run_slab_on_gpu(in, sp, d_slab_[slot], slot, /*meta_preloaded=*/true, err) ||
            !cuda_->record_event(ev_comp_done_[slot], comp_s)) {
            if (has_cpu) PersistentAsyncDispatcher::instance().wait();
            return false;
        }
        slot_busy[slot] = true;
    }

    // 4. Join CPU co-compute & upload CPU partial results in bounded <= max_slab_pairs chunks
    //    (Use h2d_async on comp_s using slot 2 rank_to_pair so CU_STREAM_NON_BLOCKING strictly orders!)
    std::vector<int32_t> chunk_r2p;
    if (has_cpu) {
        PersistentAsyncDispatcher::instance().wait();
        const uint32_t total_cpu = plan.cpu_pairs;
        CUfunction_t fn_acc = cuda_->get_kernel("q4_moe_slab_accum_f64");
        if (!fn_acc) { err = "Missing kernel q4_moe_slab_accum_f64"; return false; }

        const int32_t B      = static_cast<int32_t>(in.batch_tokens);
        const int32_t K_emb  = static_cast<int32_t>(in.n_embd);
        const int32_t k_used = static_cast<int32_t>(in.k_used);
        const uint32_t gx    = static_cast<uint32_t>(ceil_div_i32(K_emb, 256));

        chunk_r2p.assign(static_cast<size_t>(in.batch_tokens) * in.k_used, -1);
        for (uint32_t p0 = 0; p0 < total_cpu; p0 += max_slab_pairs_) {
            const uint32_t p1  = std::min(total_cpu, p0 + max_slab_pairs_);
            const uint32_t cnt = p1 - p0;
            std::fill(chunk_r2p.begin(), chunk_r2p.end(), -1);
            for (size_t br = 0; br < chunk_r2p.size(); ++br) {
                const int32_t lp = plan.cpu_rank_to_local_pair[br];
                if (lp >= static_cast<int32_t>(p0) && lp < static_cast<int32_t>(p1)) {
                    chunk_r2p[br] = lp - static_cast<int32_t>(p0);
                }
            }
            if (!cuda_->h2d_async(d_y_slab_, cpu_y.data() + static_cast<size_t>(p0) * in.n_embd,
                                  static_cast<size_t>(cnt) * in.n_embd * sizeof(float), comp_s) ||
                !cuda_->h2d_async(d_rank_to_pair_[2], chunk_r2p.data(),
                                  chunk_r2p.size() * sizeof(int32_t), comp_s)) {
                err = "H2D failed uploading CPU MoE partial results";
                return false;
            }
            void* p[] = { &d_y_slab_, &d_rank_to_pair_[2], &d_top_weights_, &d_y_accum_f64_,
                          const_cast<int32_t*>(&B), const_cast<int32_t*>(&K_emb), const_cast<int32_t*>(&k_used) };
            if (!cuda_->launch_kernel(fn_acc, gx, static_cast<uint32_t>(B), 1, 256, 1, 1, 0, p, comp_s)) {
                err = "Launch failed accumulating CPU MoE partial results";
                return false;
            }
            if (p1 < total_cpu) {
                if (!cuda_->sync_stream(comp_s)) {
                    err = "CUDA sync failed between multi-chunk CPU partial uploads";
                    return false;
                }
            }
        }
    }

    // 5. Finalize FP64 accumulator + gated shared expert into FP32 in.d_y[B, n_embd]
    {
        CUfunction_t fn_fin = cuda_->get_kernel("q4_moe_finalize_f64_to_f32");
        if (!fn_fin) { err = "Missing kernel q4_moe_finalize_f64_to_f32"; return false; }
        const int32_t B     = static_cast<int32_t>(in.batch_tokens);
        const int32_t K_emb = static_cast<int32_t>(in.n_embd);
        const uint32_t gx   = static_cast<uint32_t>(ceil_div_i32(K_emb, 256));
        CUdeviceptr_t d_sh  = in.d_shared_out;
        CUdeviceptr_t d_sg  = in.d_shared_gate;
        CUdeviceptr_t d_yo  = in.d_y;
        void* p[] = { &d_y_accum_f64_, &d_sh, &d_sg, &d_yo, const_cast<int32_t*>(&B), const_cast<int32_t*>(&K_emb) };
        if (!cuda_->launch_kernel(fn_fin, gx, static_cast<uint32_t>(B), 1, 256, 1, 1, 0, p, comp_s)) {
            err = "Launch failed for q4_moe_finalize_f64_to_f32";
            return false;
        }
    }

    if (!cuda_->sync_stream(comp_s)) {
        err = "CUDA sync failed at end of execute_moe_chunk";
        return false;
    }

    const double gpu_ms_local = now_ms() - tg0;
    if (stats_out) {
        stats_out->route_mode        = plan.route_mode;
        stats_out->slabs_transferred = static_cast<uint32_t>(plan.pcie_slabs.size());
        stats_out->pcie_bytes_copied = pcie_copied;
        stats_out->hot_pairs         = plan.hot_pairs;
        stats_out->gpu_slab_pairs    = plan.gpu_slab_pairs;
        stats_out->cpu_pairs         = plan.cpu_pairs;
        stats_out->gpu_ms            = gpu_ms_local;
        stats_out->cpu_ms            = cpu_ms_local;
        stats_out->total_ms          = now_ms() - t0;
    }
    return true;
}

} // namespace qwen4
