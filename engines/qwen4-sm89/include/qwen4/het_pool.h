#pragma once
// Heterogeneous 2.2 us Mapped-Doorbell + Persistent 14T (6P+8E) 2.2:1 Asymmetric Pool +
// Zero-Duplication freq/bytes Expert Placement Planner for qwen4-native.exe (WP-C).
//
// Target Hardware: RTX 4060 8 GiB Ada sm_89 WDDM / hybrid P+E CPU / 32 GiB DDR5
//   - CPU: Intel Core i5-14600KF
//     * 6 P-cores physical first-threads: {0, 2, 4, 6, 8, 10} @ 25.99 GB/s 1T (avoiding SMT DDR5 contention!)
//     * 8 E-cores:                        {12, 13, 14, 15, 16, 17, 18, 19} @ 11.72 GB/s 1T
//     * 6 P-core SMT siblings (20T mode): {1, 3, 5, 7, 9, 11} (for prefill co-compute)
//     * Measured 14T (6P+8E) DDR5-6000 peak: 74.13 GB/s NT / 65.97 GB/s Read; P:E ratio = 2.22:1
//     * Measured AVX-VNNI INT8 P:E ratio: 490.13 : 122.05 = 4.02:1
//   - GPU: RTX 4060 8 GiB Ada sm_89 (PCIe Gen4 x8, ASYNC_ENGINE_COUNT=1, mapped doorbell RTT 2.20 us)
//
// Zero external dependencies (pure C++20 + Win32 affinity/memory APIs + dynamic nvcuda.dll).
// Strictly enforces Red-Team #42/#50 Guardrails:
//   - Guardrail #2 (Coupled Eviction): VRAM hot-expert demotion invokes WP-D Tier-2 RAM KV flush callback
//     so total process RAM strictly remains <= 13.50 GiB.
//   - Guardrail #3 (Pinned Accounting): Exact pinned mapped-doorbell bytes (< 4 MiB) reported for
//     qwen4_pinned_host_bytes telemetry.
//   - Zero-Duplication Invariant: VRAM_hot U RAM_cold == all 10,240 trunk routed experts (0 duplicate bytes).
//   - 100% A/A Determinism: per-job isolated outputs + fixed Top-8 rank reduction.

#include "cuda_driver.h"
#include "ops_cpu_avx2.h"
#include "types.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace qwen4::het {

// ===========================================================================
// 1. i5-14600KF Physical Core Topology & Asymmetric Weights
// ===========================================================================

inline constexpr std::array<uint32_t, 6> TONY_P_CORE_CPUS     = {0, 2, 4, 6, 8, 10};
inline constexpr std::array<uint32_t, 8> TONY_E_CORE_CPUS     = {12, 13, 14, 15, 16, 17, 18, 19};
// Ordered so CPU 1 (SMT sibling of doorbell master CPU 0) is LAST, keeping CPU 0 uncontended in 14T/16T/18T!
inline constexpr std::array<uint32_t, 6> TONY_P_SMT_CORE_CPUS = {3, 5, 7, 9, 11, 1};

inline constexpr int WEIGHT_P_DDR5  = 22; // 25.99 GB/s 1T P-core
inline constexpr int WEIGHT_E_DDR5  = 10; // 11.72 GB/s 1T E-core (2.2:1)
inline constexpr int WEIGHT_P_VNNI  = 40; // 490.13 GOPS 1T P-core
inline constexpr int WEIGHT_E_VNNI  = 10; // 122.05 GOPS 1T E-core (4.0:1)
inline constexpr int WEIGHT_P_SMT20 = 14; // 20T FP32 prefill co-compute weight per P logical thread

enum class HetPoolMode : uint8_t {
    DECODE_14T  = 0, // 6 physical P-cores {0,2,4,6,8,10} + 8 E-cores {12..19} (78.66 GB/s DDR5; DEFAULT)
    COMPUTE_20T = 1, // All 20 logical CPUs (6P SMT + 8E) for synchronous prefill co-compute (985 GFLOPS FP32)
    CUSTOM      = 2, // User-specified thread count (clamped to pool capacity)
    DECODE_20T  = 3, // Starvation-safe 18T decode (6P+8E+4 P-SMT {3,5,7,9}; leaves CPUs {11,1} free for OS/CUDA!)
    DECODE_16T  = 4, // Starvation-safe 16T decode (6P+8E+2 P-SMT {3,5}; leaves 4 CPUs {7,9,11,1} free for OS/CUDA!)
    DECODE_6P   = 5, // 6 physical P-cores {0,2,4,6,8,10} ONLY (zero E-core wakeups/tail for small cold=1 jobs!)
};

enum class HetSchedulePolicy : uint8_t {
    STATIC_ASYMMETRIC    = 0, // Pure 2.2:1 (or 4:1 VNNI) Hamilton static partition (4P*7+2P*6+8E*3 for 64)
    DYNAMIC_STRIDE_STEAL = 1, // Atomic chunk queue: P claims 2 (or 4 VNNI), E claims 1, tail <8 -> 1 (<2% bubble!)
};

struct StripRange {
    int64_t begin = 0;
    int64_t end   = 0;
    int64_t count() const noexcept { return end > begin ? (end - begin) : 0; }
};

// Largest-Remainder (Hamilton) proportional strip partitioning over [0, total_strips).
// Example: total_strips=64 with 6P(22)+8E(10) yields exact 4P*7 + 2P*6 + 8E*3 = 64 (+5.1% max imbalance).
std::vector<StripRange> compute_asymmetric_strip_partition(
    int64_t total_strips, const std::vector<int>& weights);

// Computes theoretical max-thread tail bubble percentage over ideal continuous balance:
//   (max_t(count[t] / speed[t]) / (sum(count) / sum(speed)) - 1.0) * 100.0
double estimate_tail_bubble_pct(
    const std::vector<StripRange>& ranges, const std::vector<double>& speed_ratios) noexcept;

// Pins calling thread to logical_cpu via Win32 SetThreadAffinityMask (clamped to OS process mask).
// Returns true if pinning succeeded (no-op returning false on platforms without CPU affinity APIs).
bool pin_current_thread_to_cpu(uint32_t logical_cpu) noexcept;

// Queries live available and total physical system RAM (Win32 GlobalMemoryStatusEx).
bool query_host_memory_bytes(uint64_t& avail_bytes, uint64_t& total_bytes) noexcept;

// ===========================================================================
// 2. Persistent 14T (6P+8E) / 20T Asymmetric Thread Pool (Zero Per-Layer Spawns)
// ===========================================================================

class HetThreadPool {
public:
    struct Config {
        bool     enable_20t_capacity = true;  // allocate slots 14..19 asleep until COMPUTE_20T requested
        bool     pin_threads         = true;  // apply explicit Win32 SetThreadAffinityMask
        uint32_t custom_n_threads    = 14;    // used only when mode == HetPoolMode::CUSTOM
        uint32_t spin_before_sleep_us = 2000; // spin with _mm_pause() up to 2 ms before parking (0% idle CPU)
    };

    HetThreadPool() = default;
    ~HetThreadPool();

    HetThreadPool(const HetThreadPool&) = delete;
    HetThreadPool& operator=(const HetThreadPool&) = delete;

    // Starts persistent background workers pinned to {2,4,6,8,10, 12..19} (+ optional {1,3,5,7,9,11}).
    // Caller thread (or doorbell listener thread) acts as slot 0 (P-core CPU 0).
    void init(const Config& cfg);
    void init() { init(Config{}); }
    void shutdown();

    bool is_initialized() const noexcept { return initialized_; }
    uint32_t active_thread_count(HetPoolMode mode) const noexcept;
    bool is_p_core_slot(int slot_idx) const noexcept;
    uint32_t slot_logical_cpu(int slot_idx) const noexcept;
    const std::vector<uint32_t>& slot_cpu_map() const noexcept { return slot_cpus_; }

    // Single-phase parallel_for over [0, total_strips) with 2.2:1 (or 4:1 VNNI) asymmetric scheduling.
    // Callback receives disjoint sub-range [s_begin, s_end) and slot index `wid`.
    void parallel_for_strips(
        int64_t total_strips,
        HetPoolMode mode,
        bool vnni_ratio,
        HetSchedulePolicy policy,
        const std::function<void(int64_t s_begin, int64_t s_end, int wid)>& fn);

    // 2-phase fused dispatch with EXACTLY 2 lock-free atomic barriers per layer:
    //   Pass 1 (fn1 over [0, phase1_strips)) -> Barrier 1 -> Pass 2 (fn2 over [0, phase2_strips)) -> Barrier 2.
    // Zero OS wakeups or thread switches between Gate+Up+SiLU and Down!
    void parallel_2phase_strips(
        int64_t phase1_strips,
        int64_t phase2_strips,
        HetPoolMode mode,
        bool vnni_ratio,
        HetSchedulePolicy policy,
        const std::function<void(int64_t s_begin, int64_t s_end, int wid)>& fn1,
        const std::function<void(int64_t s_begin, int64_t s_end, int wid)>& fn2);

private:
    struct alignas(64) SpinBarrier {
        alignas(64) std::atomic<uint32_t> arrived{0};
        alignas(64) std::atomic<uint64_t> generation{0};
        void wait(uint32_t count) noexcept;
    };

    static constexpr size_t MAX_POOL_SLOTS = 20;

    struct ActiveTask {
        int64_t phase1_strips = 0;
        int64_t phase2_strips = 0;
        int64_t prefix_end1   = 0;
        int64_t prefix_end2   = 0;
        uint32_t active_nt    = 1;
        HetPoolMode mode      = HetPoolMode::DECODE_14T;
        bool vnni_ratio       = false;
        HetSchedulePolicy policy = HetSchedulePolicy::DYNAMIC_STRIDE_STEAL;
        const std::function<void(int64_t, int64_t, int)>* fn1 = nullptr;
        const std::function<void(int64_t, int64_t, int)>* fn2 = nullptr;
        // Fixed inline ranges -> ZERO per-layer heap allocation!
        std::array<StripRange, MAX_POOL_SLOTS> static_ranges1{};
        std::array<StripRange, MAX_POOL_SLOTS> static_ranges2{};
    };

    void fill_asymmetric_ranges(int64_t count, uint32_t nt, HetPoolMode mode, bool vnni_ratio,
                                std::array<StripRange, MAX_POOL_SLOTS>& out) const noexcept;
    void worker_loop(int wid);
    void run_slot_work(const ActiveTask& task, int wid);
    void run_phase(int64_t total_strips,
                   int64_t prefix_end,
                   const std::array<StripRange, MAX_POOL_SLOTS>& static_ranges,
                   std::atomic<int64_t>& dynamic_cursor,
                   HetPoolMode mode,
                   bool vnni_ratio,
                   HetSchedulePolicy policy,
                   const std::function<void(int64_t, int64_t, int)>& fn,
                   int wid);

    Config                cfg_{};
    bool                  initialized_ = false;
    std::vector<uint32_t> slot_cpus_;
    std::vector<bool>     slot_is_p_;
    std::vector<std::thread> workers_; // indices 0..N-2 correspond to slot wid = 1..N-1

    std::mutex              dispatch_mu_;
    std::mutex              sleep_mu_6p_;
    std::condition_variable sleep_cv_6p_;
    std::mutex              sleep_mu_8e_;
    std::condition_variable sleep_cv_8e_;
    std::mutex              sleep_mu_smt_;
    std::condition_variable sleep_cv_smt_;

    // Packed atomic dispatch state: bits [8..63] = monotonic epoch, bits [0..7] = active_nt (1..20).
    // Guarantees every worker observes (epoch, active_nt) as a single indivisible snapshot!
    alignas(64) std::atomic<uint64_t> dispatch_state_{0};
    // Exact per-slot sleeping bitmask (bit wid = 1 when slot wid in 1..19 is parked in cv.wait).
    // Prevents spurious CV wakeups for inactive E-cores (DECODE_6P) or reserved SMT cores (16T/18T)!
    alignas(64) std::atomic<uint32_t> sleeping_mask_{0};
    alignas(64) std::atomic<bool>     stop_{false};

    alignas(64) std::atomic<int64_t>  dyn_cursor_p1_{0};
    alignas(64) std::atomic<int64_t>  dyn_cursor_p2_{0};
    SpinBarrier                       barrier1_;
    SpinBarrier                       barrier2_;

    ActiveTask cur_task_{};

    static inline thread_local bool tls_in_het_pool_ = false;
};

// ===========================================================================
// 3. Lock-Free CU_MEMHOSTALLOC_DEVICEMAP Mapped Doorbell (< 4 MiB Pinned!)
// ===========================================================================

static constexpr uint32_t HET_MAX_BATCH_M   = 8;    // M=1..8 (MTP verify M=4 or 2-way x M=4)
static constexpr uint32_t HET_MAX_TOP_K     = 8;    // Top-8 routed experts per token
static constexpr uint32_t HET_MAX_COLD_JOBS = 64;   // M_MAX * TOP_K = 64 isolated cold partials
static constexpr uint32_t HET_N_EMBD        = 2048;
static constexpr uint32_t HET_N_FF_EXP      = 512;
static constexpr size_t   HET_MAX_DOORBELL_PINNED_BYTES = 4ULL * 1024ULL * 1024ULL; // Hard < 4 MiB cap!

struct ColdJobDesc {
    uint16_t token_m;    // 0..batch_m-1
    uint16_t rank_r;     // 0..7 (original Top-8 rank for FIXED-ORDER deterministic reduction!)
    uint16_t expert_id;  // 0..255
    uint16_t flags;      // reserved (0)
};
static_assert(sizeof(ColdJobDesc) == 8);

// Mapped zero-copy control + activation + partial-output block shared by RTX 4060 & i5-14600KF.
// Single slot is ~577 KiB; 1..4 ring slots strictly < 4 MiB pinned host memory!
struct alignas(64) HetDoorbellBlock {
    // Cacheline 0 (bytes 0..63): GPU -> CPU command doorbell
    // GPU router kernel fills jobs/x_in, runs __threadfence_system(), then stores monotonic gpu_req_seq.
    std::atomic<uint64_t> gpu_req_seq;
    uint32_t              layer_idx;     // 0..39 (or 40 for MTP)
    uint32_t              batch_m;       // 1..8 active tokens
    uint32_t              n_cold_jobs;   // 0..64 cold expert jobs
    uint32_t              shutdown_flag; // non-zero terminates background doorbell listener
    uint32_t              use_soa_flag;  // 1 = .q4pack v2 SoA, 0 = raw GGML AoS
    uint32_t              use_vnni_flag; // 0 = engine default (FP32 or i16_madd), 1 = --cpu-vnni, 2 = --cpu-i16-madd
    uint32_t              _pad0[8];

    // Cacheline 1 (bytes 64..127): CPU -> GPU completion doorbell
    // CPU master runs _mm_sfence() then stores cpu_done_seq = gpu_req_seq (release).
    std::atomic<uint64_t> cpu_done_seq;
    uint64_t              last_cpu_ns;   // telemetry: CPU wall time for this request (ns)
    uint32_t              error_code;    // 0 = OK, non-zero = error
    uint32_t              _pad1[11];

    // Cachelines 2..9 (512 B): Cold job descriptor table
    alignas(64) ColdJobDesc jobs[HET_MAX_COLD_JOBS];

    // Cachelines 10..13 (256 B): Per-token Top-8 weights (for deterministic fixed-order reduction)
    alignas(64) float top_weights[HET_MAX_BATCH_M][HET_MAX_TOP_K];

    // Input activations copied by GPU router kernel (8 KiB/token -> 64 KiB max)
    alignas(64) float x_in[HET_MAX_BATCH_M][HET_N_EMBD];

    // Output per-job partials written by CPU workers (isolated per job -> ZERO races! 512 KiB)
    alignas(64) float cold_out[HET_MAX_COLD_JOBS][HET_N_EMBD];
};
static_assert(sizeof(HetDoorbellBlock) < 1024 * 1024, "Single HetDoorbellBlock slot must stay < 1 MiB");

// Manages page-aligned (< 4 MiB) CU_MEMHOSTALLOC_DEVICEMAP mapped doorbell memory.
// Supports 4 clean ownership modes:
//   1) init_with_cuda_runtime(): allocates via CudaRuntime::alloc_pinned(DEVICEMAP|PORTABLE) +
//      get_host_device_pointer() so CudaRuntime::pinned_peak_bytes() feeds /metrics qwen4_pinned_host_bytes
//      automatically with ZERO double-counting (recommended for engine-core Wave 2+!).
//   2) init_external_mapped(): wraps caller-owned mapped buffer (zero double-counting)
//   3) init_cuda_mapped():     self-allocates via nvcuda.dll CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE
//   4) init_host_fallback():   aligned host RAM for CPU-only mode and offline unit tests
class MappedDoorbellChannel {
public:
    MappedDoorbellChannel() = default;
    ~MappedDoorbellChannel();

    MappedDoorbellChannel(const MappedDoorbellChannel&) = delete;
    MappedDoorbellChannel& operator=(const MappedDoorbellChannel&) = delete;

    // Exact 4096 B page-aligned byte size required for `ring_slots` (1..4, always < 4 MiB).
    static constexpr size_t required_bytes(size_t ring_slots = 1) noexcept {
        const size_t n = (ring_slots == 0) ? 1 : (ring_slots > 4 ? 4 : ring_slots);
        const size_t raw = n * sizeof(HetDoorbellBlock);
        return (raw + 4095u) & ~static_cast<size_t>(4095u);
    }

    bool init_with_cuda_runtime(CudaRuntime& cuda, size_t ring_slots, std::string& err);
    bool init_external_mapped(void* host_ptr, CUdeviceptr_t dev_ptr, size_t nbytes, size_t ring_slots = 1);
    bool init_cuda_mapped(size_t ring_slots, std::string& err);
    bool init_host_fallback(size_t ring_slots = 1);
    void release();

    bool              is_ready() const noexcept { return host_base_ != nullptr; }
    bool              is_cuda_mapped() const noexcept { return is_cuda_mapped_; }
    size_t            ring_slots() const noexcept { return ring_slots_; }
    uint64_t          total_mapped_bytes() const noexcept { return total_bytes_; }
    // Exact pinned host bytes owned directly by this channel (add to CudaRuntime::pinned_allocated_bytes()
    // when reporting qwen4_pinned_host_bytes; returns 0 if externally owned or host-only).
    uint64_t          owned_pinned_host_bytes() const noexcept { return owned_pinned_bytes_; }

    HetDoorbellBlock* slot_host(size_t idx = 0) noexcept {
        return host_base_ ? (host_base_ + (idx % ring_slots_)) : nullptr;
    }
    const HetDoorbellBlock* slot_host(size_t idx = 0) const noexcept {
        return host_base_ ? (host_base_ + (idx % ring_slots_)) : nullptr;
    }
    CUdeviceptr_t slot_device(size_t idx = 0) const noexcept {
        return dev_base_ ? (dev_base_ + static_cast<uint64_t>(idx % ring_slots_) * sizeof(HetDoorbellBlock)) : 0;
    }

private:
    HetDoorbellBlock* host_base_          = nullptr;
    CUdeviceptr_t     dev_base_           = 0;
    size_t            ring_slots_         = 0;
    uint64_t          total_bytes_        = 0;
    uint64_t          owned_pinned_bytes_ = 0;
    bool              is_cuda_mapped_     = false;
    bool              owns_cuda_mem_      = false;
    bool              owns_host_mem_      = false;
    CudaRuntime*      cuda_rt_            = nullptr;
    void*             cuda_lib_handle_    = nullptr;
    void*             fn_mem_free_host_   = nullptr;
};

// ===========================================================================
// 4. Cold-Expert Execution Engine (Doorbell Listener + Sync 14T 2-Barrier MoE)
// ===========================================================================

// Per-layer cold expert weight table registered with HetColdExpertEngine.
// Supports BOTH:
//   - Zero-duplication per-expert pointer arrays (hot experts == nullptr -> 0 B in RAM!)
//   - Contiguous base+stride fallback (before zero-duplication split)
struct ColdLayerExpertTable {
    GGMLType gate_type = GGMLType::IQ3_S;
    GGMLType up_type   = GGMLType::IQ3_S;
    GGMLType down_type = GGMLType::IQ3_S;
    uint32_t n_embd    = HET_N_EMBD;
    uint32_t n_ff_exp  = HET_N_FF_EXP;
    uint32_t n_expert  = 256;
    bool     is_soa    = false; // true = .q4pack v2 TILE_R=32 SoA; false = raw GGML AoS
    bool     is_ncl4   = false; // true = all cold experts in this layer are NCL-4 Compact (when expert_is_ncl4 is empty)
    size_t   gate_expert_stride = 0;
    size_t   up_expert_stride   = 0;
    size_t   down_expert_stride = 0;

    // Contiguous fallback pointers (used when gate_ptrs is empty)
    const uint8_t* gate_base = nullptr;
    const uint8_t* up_base   = nullptr;
    const uint8_t* down_base = nullptr;

    // Zero-duplication per-expert pointers (size 0 or n_expert; nullptr means resident on GPU VRAM!)
    std::vector<const uint8_t*> gate_ptrs;
    std::vector<const uint8_t*> up_ptrs;
    std::vector<const uint8_t*> down_ptrs;
    // Per-expert NCL-4 Compact residency flag (size 0 or n_expert; 1 = NCL-4 Compact, 0 = .q4pack/GGML).
    // Supports budget-capped mixed layers (e.g. Game 1M where overflow cold experts remain .q4pack v2!).
    std::vector<uint8_t>        expert_is_ncl4;

    bool is_expert_ncl4(uint32_t eid) const noexcept {
        if (!expert_is_ncl4.empty()) return (eid < expert_is_ncl4.size()) && (expert_is_ncl4[eid] != 0u);
        return is_ncl4;
    }
    void set_cold_expert_slot(uint32_t eid, const uint8_t* wg, const uint8_t* wu,
                              const uint8_t* wd, bool ncl4) noexcept {
        if (eid < gate_ptrs.size()) gate_ptrs[eid] = wg;
        if (eid < up_ptrs.size())   up_ptrs[eid]   = wu;
        if (eid < down_ptrs.size()) down_ptrs[eid] = wd;
        if (eid < expert_is_ncl4.size()) expert_is_ncl4[eid] = ncl4 ? 1u : 0u;
    }

    const uint8_t* gate_ptr(uint32_t eid) const noexcept {
        if (!gate_ptrs.empty()) return (eid < gate_ptrs.size()) ? gate_ptrs[eid] : nullptr;
        return gate_base ? (gate_base + static_cast<size_t>(eid) * gate_expert_stride) : nullptr;
    }
    const uint8_t* up_ptr(uint32_t eid) const noexcept {
        if (!up_ptrs.empty()) return (eid < up_ptrs.size()) ? up_ptrs[eid] : nullptr;
        return up_base ? (up_base + static_cast<size_t>(eid) * up_expert_stride) : nullptr;
    }
    const uint8_t* down_ptr(uint32_t eid) const noexcept {
        if (!down_ptrs.empty()) return (eid < down_ptrs.size()) ? down_ptrs[eid] : nullptr;
        return down_base ? (down_base + static_cast<size_t>(eid) * down_expert_stride) : nullptr;
    }
};

struct HetEngineStats {
    uint64_t requests_served         = 0;
    uint64_t total_cold_jobs         = 0;
    uint64_t unique_expert_groups    = 0; // < total_cold_jobs when M>1 tokens share cold experts!
    uint64_t ncl4_groups_executed    = 0; // cold expert groups served via 0-ULP NCL-4 Compact microkernels
    uint64_t small_job_6p_dispatches = 0; // requests routed to DECODE_6P (6 physical P-cores only)
    uint64_t total_cpu_ns            = 0;
    uint64_t last_cpu_ns             = 0;
    uint64_t pinned_host_bytes       = 0;
    bool     vnni_enabled            = false;
    bool     i16_madd_enabled        = false;
};

class HetColdExpertEngine {
public:
    HetColdExpertEngine() = default;
    ~HetColdExpertEngine();

    HetColdExpertEngine(const HetColdExpertEngine&) = delete;
    HetColdExpertEngine& operator=(const HetColdExpertEngine&) = delete;

    // Initialize internal thread pool + optional layer count reservation.
    void init(const HetThreadPool::Config& pool_cfg,
              const cpu_avx2::CpuKernelOptions& kernel_opt = {},
              HetSchedulePolicy schedule_policy = HetSchedulePolicy::DYNAMIC_STRIDE_STEAL);
    void shutdown();

    void register_layer_table(uint32_t layer_idx, ColdLayerExpertTable table);
    // O(1) zero-allocation cold slot pointer update for token-boundary dynamic promotion (call between requests).
    void update_cold_expert_slot(uint32_t layer_idx, uint32_t eid,
                                 const uint8_t* wg, const uint8_t* wu, const uint8_t* wd,
                                 bool is_ncl4) noexcept;
    void set_kernel_options(const cpu_avx2::CpuKernelOptions& opt) noexcept { kernel_opt_ = opt; }
    void set_schedule_policy(HetSchedulePolicy p) noexcept { schedule_policy_ = p; }
    void set_pool_mode(HetPoolMode m) noexcept { default_mode_ = m; }
    // Adaptive small-job fast path (default ON): when n_groups == 1 && n_cold_jobs <= 2 in multi-core
    // decode mode (DECODE_14T/16T/20T), run on 6 physical P-cores ONLY (DECODE_6P) to avoid E-core tail!
    void set_adaptive_small_job_6p(bool enabled) noexcept { adaptive_small_job_6p_ = enabled; }
    bool adaptive_small_job_6p() const noexcept { return adaptive_small_job_6p_; }

    HetThreadPool& pool() noexcept { return pool_; }
    const HetThreadPool& pool() const noexcept { return pool_; }
    const cpu_avx2::CpuKernelOptions& kernel_options() const noexcept { return kernel_opt_; }

    // Synchronous execution on a populated HetDoorbellBlock (14T 2.2:1, 2 barriers, M=1..4 dedup).
    // Writes all cold_out[0..n_cold_jobs-1], executes sfence, and sets cpu_done_seq = gpu_req_seq.
    bool execute_doorbell_block(HetDoorbellBlock& blk);

    // Background mapped-doorbell listener thread (pinned to P-core CPU 0):
    // Spins on channel->slot_host(slot_idx)->gpu_req_seq with _mm_pause() (< 3 us RTT),
    // executes cold experts on all 14T (6P+8E), and sets cpu_done_seq.
    bool start_doorbell_listener(MappedDoorbellChannel& channel, size_t slot_idx = 0,
                                 uint32_t idle_sleep_after_us = 2000);
    void stop_doorbell_listener();
    bool listener_running() const noexcept { return listener_running_.load(std::memory_order_acquire); }

    HetEngineStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    void listener_loop(HetDoorbellBlock* blk, uint32_t idle_sleep_after_us);

    HetThreadPool                pool_;
    cpu_avx2::CpuKernelOptions   kernel_opt_{};
    HetSchedulePolicy            schedule_policy_       = HetSchedulePolicy::DYNAMIC_STRIDE_STEAL;
    HetPoolMode                  default_mode_          = HetPoolMode::DECODE_14T;
    bool                         adaptive_small_job_6p_ = true;

    std::vector<ColdLayerExpertTable> layers_;

    // Reusable L1/L2-friendly intermediate scratch (64 jobs * 512 floats = 128 KiB, zero per-layer alloc!)
    alignas(64) std::array<std::array<float, HET_N_FF_EXP>, HET_MAX_COLD_JOBS> hidden_scratch_{};
    // Optional VNNI INT8 and exact vpmaddwd INT16 activation scratch (zero per-layer alloc!)
    std::vector<cpu_avx2::QuantX32>     qx_in_scratch_;
    std::vector<cpu_avx2::QuantX32>     qx_hi_scratch_;
    std::vector<cpu_avx2::QuantX32_I16> qx_in_i16_scratch_;
    std::vector<cpu_avx2::QuantX32_I16> qx_hi_i16_scratch_;

    std::thread       listener_thread_;
    HetDoorbellBlock* listener_blk_ = nullptr;
    std::atomic<bool> listener_running_{false};
    std::atomic<bool> listener_stop_{false};

    std::atomic<uint64_t> stat_requests_{0};
    std::atomic<uint64_t> stat_cold_jobs_{0};
    std::atomic<uint64_t> stat_unique_groups_{0};
    std::atomic<uint64_t> stat_ncl4_groups_{0};
    std::atomic<uint64_t> stat_small_job_6p_{0};
    std::atomic<uint64_t> stat_total_cpu_ns_{0};
    std::atomic<uint64_t> stat_last_cpu_ns_{0};
    uint64_t              channel_pinned_bytes_ = 0;
};

// ===========================================================================
// 5. freq/bytes Zero-Duplication Expert Placement Planner + Coupled KV Eviction
// ===========================================================================

enum class ExpertTier : uint8_t {
    RAM_COLD = 0,
    VRAM_HOT = 1,
};

enum class ColdStorageFormat : uint8_t {
    Q4PACK_SOA   = 0, // Information-theoretically compact .q4pack v2 (VRAM + overflow RAM cold)
    NCL4_COMPACT = 1, // Silicon-matched 0-ULP NCL-4 Compact (134/138 B per 256w, budget-capped RAM cold)
};

// Hard RAM cap for budget-capped NCL-4 cold conversion (13,670 MiB == 13.3496 GiB < 13.50 GiB red line!)
inline constexpr uint64_t HET_NCL4_RAM_CAP_BYTES = 13670ULL << 20;

enum class PlacementStrategy : uint8_t {
    // Default (Wall D fix): when frequencies are uniform (no prior), distribute hot VRAM evenly
    // across all 40 layers (~50-96 hot/layer) so EVERY layer achieves true GPU+CPU MoE overlap!
    // When calibrated non-uniform frequencies exist, pack globally by hit_freq / expert_bytes.
    AUTO_BALANCED_OR_FREQ = 0,
    // Always distribute hot experts evenly across all layers (picking highest-freq within each layer).
    BALANCED_PER_LAYER    = 1,
    // Pure global greedy hit_freq / expert_bytes (packs compact layers first under uniform prior).
    GLOBAL_FREQ_PER_BYTES = 2,
};

struct LayerExpertGeometry {
    uint32_t layer_idx  = 0;
    GGMLType gate_type  = GGMLType::IQ3_S;
    GGMLType up_type    = GGMLType::IQ3_S;
    GGMLType down_type  = GGMLType::IQ3_S;
    uint64_t gate_bytes = 0;
    uint64_t up_bytes   = 0;
    uint64_t down_bytes = 0;

    uint64_t triple_bytes() const noexcept { return gate_bytes + up_bytes + down_bytes; }

    uint64_t ncl4_triple_bytes(uint32_t n_embd = HET_N_EMBD, uint32_t n_ff = HET_N_FF_EXP) const noexcept {
        if (!cpu_avx2::ncl4_supported_type(gate_type) ||
            !cpu_avx2::ncl4_supported_type(up_type) ||
            !cpu_avx2::ncl4_supported_type(down_type)) {
            return triple_bytes();
        }
        return static_cast<uint64_t>(cpu_avx2::ncl4_matrix_bytes(gate_type, n_embd, n_ff)) +
               static_cast<uint64_t>(cpu_avx2::ncl4_matrix_bytes(up_type,   n_embd, n_ff)) +
               static_cast<uint64_t>(cpu_avx2::ncl4_matrix_bytes(down_type, n_ff,   n_embd));
    }

    uint64_t ncl4_delta_bytes(uint32_t n_embd = HET_N_EMBD, uint32_t n_ff = HET_N_FF_EXP) const noexcept {
        const uint64_t nb = ncl4_triple_bytes(n_embd, n_ff);
        const uint64_t qb = triple_bytes();
        return (nb > qb) ? (nb - qb) : 0ULL;
    }

    bool is_pure_iq3_layer() const noexcept {
        auto is_iq3 = [](GGMLType t) noexcept { return t == GGMLType::IQ3_S || t == GGMLType::IQ3_XXS; };
        return is_iq3(gate_type) && is_iq3(up_type) && is_iq3(down_type);
    }

    bool is_pure_iq3_s_layer() const noexcept {
        return gate_type == GGMLType::IQ3_S && up_type == GGMLType::IQ3_S && down_type == GGMLType::IQ3_S;
    }
};

struct Ncl4BudgetSummary {
    uint32_t total_ram_cold             = 0;
    uint32_t n_ncl4_experts             = 0;
    uint32_t n_q4pack_cold_experts      = 0;
    uint32_t n_iq3_cold_total           = 0;
    uint32_t n_iq3_ncl4                 = 0;
    uint32_t n_iq2_cold_total           = 0;
    uint32_t n_iq2_ncl4                 = 0;
    uint64_t ram_cold_q4pack_base_bytes = 0;
    uint64_t ncl4_extra_ram_bytes       = 0;
    uint64_t total_cold_ram_bytes       = 0;
    uint64_t projected_total_ram_bytes  = 0;
    uint64_t effective_ncl4_ram_cap     = 0;
    bool     within_ram_cap             = true;
};

struct DynamicSwapConfig {
    float    ema_decay           = 0.96f; // Fast session-level tracker (adapts within 20-50 tokens!)
    float    hysteresis_ratio    = 1.50f; // promote_score > 1.5x evict_score (anti-thrash hysteresis)
    float    min_promote_score   = 0.50f; // minimum recent hit score before promoting
    uint32_t cooldown_tokens     = 8;     // newly promoted VRAM expert protected for N tokens
    uint32_t max_swaps_per_token = 2;     // <= 2 equal-size swaps/tok (caller may override via propose_dynamic_swaps(N))
    bool     pure_iq3_s_only     = false; // Default FALSE: all 40 layers eligible for same-layer equal-size 0-frag swaps!
    bool     allow_cross_layer   = false; // When true, allows cross-layer swaps ONLY across identical-geometry layers
};

struct DynamicSwapProposal {
    uint32_t          promote_layer     = 0; // RAM_COLD -> VRAM_HOT
    uint32_t          promote_expert_id = 0;
    uint32_t          evict_layer       = 0; // VRAM_HOT -> RAM_COLD (strictly equal VRAM & RAM slot geometry!)
    uint32_t          evict_expert_id   = 0;
    uint64_t          vram_bytes        = 0;
    uint64_t          ram_ncl4_bytes    = 0;
    uint64_t          ram_slot_bytes    = 0; // Exact bytes of the recycled RAM slot (NCL4 or Q4PACK)
    ColdStorageFormat slot_cold_format  = ColdStorageFormat::NCL4_COMPACT;
    float             promote_score     = 0.0f;
    float             evict_score       = 0.0f;
    double            gain_ratio        = 0.0;
};

struct PlacementBudget {
    // VRAM envelope (Clean desktop ~5,800 MiB vs Gaming ~4,200 MiB; hard floor reserve >= 768 MiB)
    uint64_t vram_budget_cap_bytes      = 5800ULL << 20;
    uint64_t live_free_vram_bytes       = 6825ULL << 20;
    uint64_t vram_safety_reserve_bytes  = 1024ULL << 20;
    uint64_t fixed_vram_bytes           = 3479ULL << 20; // dense + MTP + GDN + Indexer + T1 KV + workspace

    // System RAM envelope (Red-Team Guardrail: total RAM <= 13.50 GiB, OS reserve >= 3.00 GiB)
    uint64_t ram_budget_cap_bytes       = 13824ULL << 20; // 13.50 GiB
    uint64_t live_avail_ram_bytes       = 17369ULL << 20;
    uint64_t ram_safety_reserve_bytes   = 3072ULL << 20;  // 3.00 GiB
    uint64_t fixed_ram_bytes            = 3208ULL << 20;  // T2 KV + PLE + tok_embd + runtime + pinned

    // Placement strategy (defaults to AUTO_BALANCED_OR_FREQ for immediate 40-layer GPU/CPU overlap!)
    PlacementStrategy strategy          = PlacementStrategy::AUTO_BALANCED_OR_FREQ;
    uint32_t          max_hot_per_layer = 0; // 0 = unlimited (n_experts_per_layer); non-zero caps per-layer hot count
};

struct PlacementSummary {
    uint32_t total_experts               = 0;
    uint32_t n_vram_hot                  = 0;
    uint32_t n_ram_cold                  = 0;
    uint64_t total_routed_bytes          = 0;
    uint64_t vram_hot_bytes              = 0;
    uint64_t ram_cold_bytes              = 0;
    uint64_t duplicate_bytes             = 0; // MUST ALWAYS BE 0!
    uint64_t effective_hot_vram_budget   = 0;
    uint64_t effective_ram_ceiling       = 0;
    uint64_t projected_total_ram_bytes   = 0;
    bool     fits_ram_ceiling            = true;
};

struct ExpertMigration {
    uint32_t   layer     = 0;
    uint32_t   expert_id = 0;
    ExpertTier from      = ExpertTier::VRAM_HOT;
    ExpertTier to        = ExpertTier::RAM_COLD;
    uint64_t   bytes     = 0;
};

struct RebalanceResult {
    uint32_t experts_demoted             = 0;
    uint64_t vram_freed_bytes            = 0;
    uint64_t ram_added_bytes             = 0;
    uint64_t kv_eviction_requested_bytes = 0;
    uint64_t kv_eviction_freed_bytes     = 0;
    bool     ram_ceiling_preserved       = true;
    std::vector<ExpertMigration> migrations;
};

// Coupled Eviction Callback (Red-Team #42 Guardrail #2 -> WP-D kv_cache_tiered::shrink_tier2_ram_bytes):
// Invoked when hot experts demote from VRAM to RAM so Tier-2 RAM KV flushes equal bytes to Tier-3 NVMe.
// Input: bytes_to_free from Tier-2 RAM KV. Returns: actual bytes freed from RAM.
using CoupledKvEvictionCallback = std::function<uint64_t(uint64_t bytes_to_free)>;

class ExpertPlacementPlanner {
public:
    ExpertPlacementPlanner() = default;

    // Initialize geometry for all trunk layers (default 40 layers x 256 experts = 10,240 experts).
    void init(const std::vector<LayerExpertGeometry>& layers, uint32_t n_experts_per_layer = 256);

    // Convenience helper returning the exact 40-layer Qwen4-35B-A3B GSQ-RCO-IQ3_XXS geometry
    // (10,240 experts, 12,108,955,648 B == 11,548.00 MiB verified from model_spec.json).
    static std::vector<LayerExpertGeometry> qwen4_35b_rco_default_geometry();

    // Register WP-D Tier-2 RAM KV shrink callback for coupled eviction on VRAM pressure.
    // When `always_couple_1to1 == true`, every VRAM->RAM demotion requests equal bytes flushed from
    // Tier-2 RAM KV (keeping net RAM delta <= 0). When false, requests only the excess over ram_ceiling.
    void set_coupled_kv_eviction_callback(CoupledKvEvictionCallback cb, bool always_couple_1to1 = true);

    // Online EMA hit-frequency update (call per layer per token with router Top-8 IDs).
    void record_layer_hits(uint32_t layer_idx, const int32_t* top_ids, uint32_t k_used, float ema_decay = 0.995f);

    // Direct prior frequency setter + binary prior load/save ("Q4EP" v1 format).
    void set_expert_frequency(uint32_t layer_idx, uint32_t expert_id, float freq);
    bool load_freq_prior(const std::string& path, std::string& err);
    bool save_freq_prior(const std::string& path, std::string& err) const;

    // Greedy freq/bytes zero-duplication partition (VRAM_hot U RAM_cold == all experts, 0 duplicates).
    PlacementSummary plan_initial(const PlacementBudget& budget);

    // Dynamic live-headroom shrink (e.g., user launches desktop game dropping VRAM from 5.8 -> 4.2 GiB).
    // Demotes lowest (hit_freq / expert_bytes) VRAM experts to RAM_COLD and triggers Coupled Eviction
    // Callback so total RAM strictly stays <= ram_ceiling_bytes (13.50 GiB).
    RebalanceResult rebalance_on_vram_shrink(uint64_t new_hot_vram_budget_bytes,
                                             uint64_t current_total_ram_bytes,
                                             uint64_t ram_ceiling_bytes = (13824ULL << 20));

    // Budget-capped NCL-4 Compact conversion planner (strictly <= min(ncl4_ram_cap_bytes, ram_ceiling_bytes)):
    //   Priority 1: 100% of pure IQ3_S/IQ3_XXS cold experts (+288 KiB/expert, highest ALU gain / byte!)
    //   Priority 2: remaining headroom -> IQ2_*/IQ1_M cold experts by (hit_freq / delta_bytes).
    //   Any overflow cold expert remains .q4pack v2 with zero degradation!
    Ncl4BudgetSummary plan_ncl4_cold_storage(uint64_t fixed_ram_bytes,
                                             uint64_t ram_ceiling_bytes = (13824ULL << 20),
                                             uint64_t ncl4_ram_cap_bytes = HET_NCL4_RAM_CAP_BYTES);
    ColdStorageFormat cold_storage_format(uint32_t layer_idx, uint32_t expert_id) const noexcept;
    Ncl4BudgetSummary ncl4_summary(uint64_t fixed_ram_bytes,
                                   uint64_t ram_ceiling_bytes = (13824ULL << 20),
                                   uint64_t ncl4_ram_cap_bytes = HET_NCL4_RAM_CAP_BYTES) const noexcept;

    // 17-Layer Pure-IQ3_S Zero-Fragmentation Session-Level Dynamic PCIe Promotion Scheduler:
    //   Tracks sliding-window session EMA + LRU victim timestamps and proposes equal-size 1:1 swaps
    //   (strictly preserving VRAM_HOT U RAM_COLD zero-duplication, 0 extra VRAM, 0 extra RAM!).
    void set_dynamic_swap_config(const DynamicSwapConfig& cfg) noexcept { dyn_cfg_ = cfg; }
    const DynamicSwapConfig& dynamic_swap_config() const noexcept { return dyn_cfg_; }
    void reset_session_tracker() noexcept;
    void begin_session_token() noexcept { ++session_token_step_; }
    uint64_t session_token_step() const noexcept { return session_token_step_; }
    void record_session_layer_hits(uint32_t layer_idx, const int32_t* top_ids, uint32_t k_used);
    std::vector<DynamicSwapProposal> propose_dynamic_swaps(uint32_t max_swaps_per_tok = 0) const;
    bool commit_dynamic_swap(const DynamicSwapProposal& swap);
    float session_score(uint32_t layer_idx, uint32_t expert_id) const noexcept;

    ExpertTier location(uint32_t layer_idx, uint32_t expert_id) const noexcept;
    float      frequency(uint32_t layer_idx, uint32_t expert_id) const noexcept;
    double     residency_score(uint32_t layer_idx, uint32_t expert_id) const noexcept;
    uint32_t   hot_count_in_layer(uint32_t layer_idx) const noexcept;
    bool       is_uniform_frequency() const noexcept;
    uint32_t   n_layers() const noexcept { return static_cast<uint32_t>(layers_.size()); }
    uint32_t   n_experts_per_layer() const noexcept { return n_experts_per_layer_; }

    PlacementSummary summary(uint64_t fixed_ram_bytes = 0,
                             uint64_t ram_ceiling_bytes = (13824ULL << 20)) const noexcept;

    // Verifies strict zero-duplication closure:
    //   n_vram_hot + n_ram_cold == n_layers * n_experts_per_layer
    //   vram_hot_bytes + ram_cold_bytes == total_routed_bytes
    //   duplicate_bytes == 0
    bool verify_zero_duplication_invariants(std::string* diag = nullptr) const;

private:
    size_t flat_idx(uint32_t l, uint32_t e) const noexcept {
        return static_cast<size_t>(l) * n_experts_per_layer_ + e;
    }

    std::vector<LayerExpertGeometry> layers_;
    uint32_t                         n_experts_per_layer_ = 256;
    std::vector<float>               ema_freq_;    // size = n_layers * n_experts_per_layer
    std::vector<ExpertTier>          tier_;        // disjoint: every expert is EITHER VRAM_HOT OR RAM_COLD
    std::vector<ColdStorageFormat>   cold_format_; // per-expert RAM storage format (Q4PACK_SOA vs NCL4_COMPACT)
    std::vector<float>               session_score_;
    std::vector<uint64_t>            last_hit_token_;
    std::vector<uint64_t>            pinned_until_token_;
    uint64_t                         session_token_step_ = 0;
    DynamicSwapConfig                dyn_cfg_{};
    uint64_t                         total_routed_bytes_ = 0;
    uint64_t                         last_hot_vram_budget_ = 0;
    PlacementStrategy                last_strategy_ = PlacementStrategy::AUTO_BALANCED_OR_FREQ;

    CoupledKvEvictionCallback        kv_evict_cb_;
    bool                             always_couple_1to1_ = true;
};

} // namespace qwen4::het
