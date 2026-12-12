#include "qwen4/het_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <new>
#include <numeric>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define Q4_HET_CUDAAPI __stdcall
#else
#include <dlfcn.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
#define Q4_HET_CUDAAPI
#endif

namespace qwen4::het {

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline void cpu_store_fence() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_sfence();
#endif
    std::atomic_thread_fence(std::memory_order_release);
}

inline uint64_t now_ns() noexcept {
    using clk = std::chrono::steady_clock;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count());
}

inline float silu_scalar(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline uint64_t sat_sub(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

using CUresult_t = int;
static constexpr CUresult_t HET_CUDA_SUCCESS = 0;
static constexpr unsigned int HET_CU_MEMHOSTALLOC_PORTABLE  = 0x01u;
static constexpr unsigned int HET_CU_MEMHOSTALLOC_DEVICEMAP = 0x02u;

using FnCuMemHostAlloc = CUresult_t (Q4_HET_CUDAAPI *)(void**, size_t, unsigned int);
using FnCuMemHostGetDevicePointer = CUresult_t (Q4_HET_CUDAAPI *)(CUdeviceptr_t*, void*, unsigned int);
using FnCuMemFreeHost = CUresult_t (Q4_HET_CUDAAPI *)(void*);

void* het_load_sym(void* lib, const char* name) noexcept {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

} // namespace

// ===========================================================================
// 1. Asymmetric Strip Partitioning & Platform Helpers
// ===========================================================================

std::vector<StripRange> compute_asymmetric_strip_partition(
    int64_t total_strips, const std::vector<int>& weights) {
    const size_t nt = weights.size();
    std::vector<StripRange> ranges(nt);
    if (nt == 0 || total_strips <= 0) return ranges;

    int64_t w_sum = 0;
    for (int w : weights) w_sum += std::max(1, w);

    std::vector<int64_t> counts(nt, 0);
    struct RemEntry {
        double rem;
        int    weight;
        size_t idx;
    };
    std::vector<RemEntry> rems(nt);

    int64_t assigned = 0;
    for (size_t i = 0; i < nt; ++i) {
        const int w = std::max(1, weights[i]);
        const double exact = static_cast<double>(total_strips) * static_cast<double>(w) / static_cast<double>(w_sum);
        const int64_t fl   = static_cast<int64_t>(std::floor(exact));
        counts[i] = fl;
        assigned += fl;
        rems[i] = {exact - static_cast<double>(fl), w, i};
    }

    int64_t leftover = total_strips - assigned;
    std::stable_sort(rems.begin(), rems.end(), [](const RemEntry& a, const RemEntry& b) {
        if (std::abs(a.rem - b.rem) > 1e-12) return a.rem > b.rem;
        if (a.weight != b.weight) return a.weight > b.weight;
        return a.idx < b.idx;
    });
    for (int64_t k = 0; k < leftover && static_cast<size_t>(k) < nt; ++k) {
        counts[rems[static_cast<size_t>(k)].idx] += 1;
    }

    int64_t cur = 0;
    for (size_t i = 0; i < nt; ++i) {
        ranges[i].begin = cur;
        ranges[i].end   = cur + counts[i];
        cur += counts[i];
    }
    return ranges;
}

double estimate_tail_bubble_pct(
    const std::vector<StripRange>& ranges, const std::vector<double>& speed_ratios) noexcept {
    if (ranges.empty() || ranges.size() != speed_ratios.size()) return 0.0;
    double total_work = 0.0;
    double total_speed = 0.0;
    double max_time = 0.0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const double c = static_cast<double>(ranges[i].count());
        const double s = std::max(1e-9, speed_ratios[i]);
        total_work  += c;
        total_speed += s;
        max_time = std::max(max_time, c / s);
    }
    if (total_work <= 0.0 || total_speed <= 0.0) return 0.0;
    const double ideal_time = total_work / total_speed;
    return (max_time / ideal_time - 1.0) * 100.0;
}

bool pin_current_thread_to_cpu(uint32_t logical_cpu) noexcept {
#ifdef _WIN32
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) || proc_mask == 0) {
        return false;
    }
    DWORD_PTR target = 0;
    if (logical_cpu < 64 && (proc_mask & (static_cast<DWORD_PTR>(1ULL) << logical_cpu))) {
        target = static_cast<DWORD_PTR>(1ULL) << logical_cpu;
    } else {
        // Fallback: map deterministically onto available logical CPUs on smaller hosts
        uint32_t avail_cpus[64];
        uint32_t n_avail = 0;
        for (uint32_t b = 0; b < 64; ++b) {
            if (proc_mask & (static_cast<DWORD_PTR>(1ULL) << b)) {
                avail_cpus[n_avail++] = b;
            }
        }
        if (n_avail == 0) return false;
        target = static_cast<DWORD_PTR>(1ULL) << avail_cpus[logical_cpu % n_avail];
    }
    return SetThreadAffinityMask(GetCurrentThread(), target) != 0;
#else
    (void)logical_cpu;
    return false;
#endif
}

bool query_host_memory_bytes(uint64_t& avail_bytes, uint64_t& total_bytes) noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    avail_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
    return true;
#elif defined(__APPLE__)
    uint64_t mem_sz = 0;
    size_t len = sizeof(mem_sz);
    if (sysctlbyname("hw.memsize", &mem_sz, &len, nullptr, 0) != 0) return false;
    total_bytes = mem_sz;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_statistics64_data_t vm{};
    vm_size_t page_sz = 4096;
    host_page_size(mach_host_self(), &page_sz);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        avail_bytes = static_cast<uint64_t>(vm.free_count + vm.inactive_count) * static_cast<uint64_t>(page_sz);
    } else {
        avail_bytes = total_bytes / 2;
    }
    return true;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long avail = sysconf(_SC_AVPHYS_PAGES);
    const long psz   = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || psz <= 0) return false;
    total_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz);
    avail_bytes = (avail > 0) ? (static_cast<uint64_t>(avail) * static_cast<uint64_t>(psz)) : (total_bytes / 2);
    return true;
#endif
}

// ===========================================================================
// 2. HetThreadPool (14T 6P+8E 2.2:1 Decode + Optional 20T Prefill Compute)
// ===========================================================================

void HetThreadPool::SpinBarrier::wait(uint32_t count) noexcept {
    if (count <= 1) return;
    const uint64_t gen = generation.load(std::memory_order_acquire);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1u == count) {
        arrived.store(0, std::memory_order_relaxed);
        generation.store(gen + 1u, std::memory_order_release);
    } else {
        uint32_t spins = 0;
        // On Alder Lake (i5-14600KF), PAUSE is ~28 ns: 8192 spins (~220 us) covers a full
        // single-layer cold=1..3 wave without premature SwitchToThread() jitter, while
        // worker_loop keeps idle SMT extra threads capped at <= 500 us.
        while (generation.load(std::memory_order_acquire) == gen) {
            cpu_relax();
            if (++spins > 8192u) {
                std::this_thread::yield();
                spins = 0;
            }
        }
    }
}

HetThreadPool::~HetThreadPool() {
    shutdown();
}

void HetThreadPool::init(const Config& cfg) {
    shutdown();
    cfg_ = cfg;

    // Build exact i5-14600KF slot -> logical CPU map:
    //   Slots  0.. 5: 6 physical P-cores {0, 2, 4, 6, 8, 10} (slot 0 = caller/doorbell master)
    //   Slots  6..13: 8 E-cores          {12, 13, 14, 15, 16, 17, 18, 19}
    //   Slots 14..19: 6 P-SMT siblings   {3, 5, 7, 9, 11, 1} (CPU 1 LAST -> CPU 0 never contends in 14T/16T/18T!)
    slot_cpus_.clear();
    slot_is_p_.clear();
    for (uint32_t c : TONY_P_CORE_CPUS) {
        slot_cpus_.push_back(c);
        slot_is_p_.push_back(true);
    }
    for (uint32_t c : TONY_E_CORE_CPUS) {
        slot_cpus_.push_back(c);
        slot_is_p_.push_back(false);
    }
    if (cfg_.enable_20t_capacity) {
        for (uint32_t c : TONY_P_SMT_CORE_CPUS) {
            slot_cpus_.push_back(c);
            slot_is_p_.push_back(true);
        }
    }

    stop_.store(false, std::memory_order_relaxed);
    dispatch_state_.store(0, std::memory_order_relaxed);
    sleeping_mask_.store(0, std::memory_order_relaxed);

    const size_t total_slots = slot_cpus_.size();
    workers_.reserve(total_slots - 1);
    for (size_t wid = 1; wid < total_slots; ++wid) {
        workers_.emplace_back([this, w = static_cast<int>(wid)]() { worker_loop(w); });
    }
    initialized_ = true;
}

void HetThreadPool::shutdown() {
    if (!initialized_ && workers_.empty()) return;
    {
        std::lock_guard<std::mutex> dlk(dispatch_mu_);
        stop_.store(true, std::memory_order_seq_cst);
        const uint64_t next_ep = (dispatch_state_.load(std::memory_order_relaxed) >> 8) + 1ULL;
        dispatch_state_.store((next_ep << 8), std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk0(sleep_mu_6p_);
        }
        sleep_cv_6p_.notify_all();
        {
            std::lock_guard<std::mutex> lk1(sleep_mu_8e_);
        }
        sleep_cv_8e_.notify_all();
        {
            std::lock_guard<std::mutex> lk2(sleep_mu_smt_);
        }
        sleep_cv_smt_.notify_all();
    }
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();
    slot_cpus_.clear();
    slot_is_p_.clear();
    initialized_ = false;
}

uint32_t HetThreadPool::active_thread_count(HetPoolMode mode) const noexcept {
    const uint32_t cap = static_cast<uint32_t>(slot_cpus_.size());
    if (cap == 0) return 1;
    switch (mode) {
        case HetPoolMode::DECODE_6P:
            return std::min<uint32_t>(6u, cap);
        case HetPoolMode::DECODE_14T:
            return std::min<uint32_t>(14u, cap);
        case HetPoolMode::DECODE_16T:
            return std::min<uint32_t>(16u, cap);
        case HetPoolMode::DECODE_20T:
            // Starvation-safe cap: leave >= 2 logical CPUs ({11, 1}, incl. doorbell master CPU 0's SMT
            // sibling!) unpinned & free for Windows scheduler + main CUDA submit thread.
            return std::min<uint32_t>(18u, cap);
        case HetPoolMode::COMPUTE_20T:
            // Synchronous prefill co-compute (main thread IS slot 0 -> no separate listener starvation).
            return std::min<uint32_t>(20u, cap);
        case HetPoolMode::CUSTOM:
            return std::clamp<uint32_t>(cfg_.custom_n_threads, 1u, cap);
        default:
            return std::min<uint32_t>(14u, cap);
    }
}

bool HetThreadPool::is_p_core_slot(int slot_idx) const noexcept {
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= slot_is_p_.size()) return true;
    return slot_is_p_[static_cast<size_t>(slot_idx)];
}

uint32_t HetThreadPool::slot_logical_cpu(int slot_idx) const noexcept {
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= slot_cpus_.size()) return 0;
    return slot_cpus_[static_cast<size_t>(slot_idx)];
}

void HetThreadPool::fill_asymmetric_ranges(
    int64_t count, uint32_t nt, HetPoolMode mode, bool vnni_ratio,
    std::array<StripRange, MAX_POOL_SLOTS>& out) const noexcept {
    out.fill(StripRange{0, 0});
    if (nt == 0 || count <= 0) return;
    const uint32_t n = std::min<uint32_t>(nt, static_cast<uint32_t>(MAX_POOL_SLOTS));

    (void)mode;
    uint32_t active_cpu_mask = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t c = slot_logical_cpu(static_cast<int>(i));
        if (c < 32u) active_cpu_mask |= (1u << c);
    }

    int weights[MAX_POOL_SLOTS];
    int64_t w_sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (is_p_core_slot(static_cast<int>(i))) {
            const uint32_t cpu = slot_logical_cpu(static_cast<int>(i));
            const bool smt_sibling_active = (cpu < 32u) && ((active_cpu_mask & (1u << (cpu ^ 1u))) != 0u);
            if (smt_sibling_active) weights[i] = WEIGHT_P_SMT20;
            else weights[i] = vnni_ratio ? WEIGHT_P_VNNI : WEIGHT_P_DDR5;
        } else {
            weights[i] = vnni_ratio ? WEIGHT_E_VNNI : WEIGHT_E_DDR5;
        }
        w_sum += weights[i];
    }

    int64_t counts[MAX_POOL_SLOTS] = {};
    struct RemEntry { double rem; int weight; uint32_t idx; };
    RemEntry rems[MAX_POOL_SLOTS];
    int64_t assigned = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double exact = static_cast<double>(count) * static_cast<double>(weights[i]) / static_cast<double>(w_sum);
        const int64_t fl = static_cast<int64_t>(std::floor(exact));
        counts[i] = fl;
        assigned += fl;
        rems[i] = {exact - static_cast<double>(fl), weights[i], i};
    }

    const int64_t leftover = count - assigned;
    std::stable_sort(rems, rems + n, [](const RemEntry& a, const RemEntry& b) {
        if (std::abs(a.rem - b.rem) > 1e-12) return a.rem > b.rem;
        if (a.weight != b.weight) return a.weight > b.weight;
        return a.idx < b.idx;
    });
    for (int64_t k = 0; k < leftover && static_cast<uint32_t>(k) < n; ++k) {
        counts[rems[k].idx] += 1;
    }

    int64_t cur = 0;
    for (uint32_t i = 0; i < n; ++i) {
        out[i].begin = cur;
        out[i].end   = cur + counts[i];
        cur += counts[i];
    }
}

void HetThreadPool::run_phase(
    int64_t total_strips,
    int64_t prefix_end,
    const std::array<StripRange, MAX_POOL_SLOTS>& static_ranges,
    std::atomic<int64_t>& dynamic_cursor,
    HetPoolMode mode,
    bool vnni_ratio,
    HetSchedulePolicy policy,
    const std::function<void(int64_t, int64_t, int)>& fn,
    int wid) {
    if (total_strips <= 0) return;

    // 1. Contiguous 2.2:1 (or 4:1 VNNI) static range:
    //    - STATIC_ASYMMETRIC: covers 100% of [0, total_strips) with ZERO atomics.
    //    - DYNAMIC_STRIDE_STEAL: covers 75% contiguous prefix [0, prefix_end) with ZERO atomics
    //      & 100% DDR5/L2 spatial locality, then steals the remaining 25% tail (< 2% bubble!).
    if (prefix_end > 0 && static_cast<size_t>(wid) < MAX_POOL_SLOTS) {
        const StripRange& r = static_ranges[static_cast<size_t>(wid)];
        if (r.begin < r.end) fn(r.begin, r.end, wid);
    }
    if (policy == HetSchedulePolicy::STATIC_ASYMMETRIC || prefix_end >= total_strips) {
        return;
    }

    // 2. Dynamic steal tail over [prefix_end, total_strips):
    //   - Decode 14T FP32 (2.2:1): P-cores claim 2 strips/pop, E-cores claim 1 strip/pop, tail < 8 -> 1
    //   - Decode 14T VNNI (4.0:1): P-cores claim 4 strips/pop (2 when <16, 1 when <8), E-cores claim 1
    //   - Compute 20T:             P-SMT claims 2 (tail < 12 -> 1), E claims 1
    const bool is_p = is_p_core_slot(wid);
    const bool fast_p_vnni = vnni_ratio && (mode == HetPoolMode::DECODE_14T || mode == HetPoolMode::DECODE_6P);
    const int64_t p_stride = fast_p_vnni ? 4 : 2;
    const int64_t tail_thresh = fast_p_vnni ? 16 : 8;

    while (true) {
        const int64_t cur_est = dynamic_cursor.load(std::memory_order_relaxed);
        if (cur_est >= total_strips) break;
        const int64_t rem = total_strips - cur_est;
        int64_t step = 1;
        if (is_p) {
            if (rem > tail_thresh) step = p_stride;
            else if (vnni_ratio && rem > 8) step = 2;
            else step = 1;
        }
        const int64_t s0 = dynamic_cursor.fetch_add(step, std::memory_order_relaxed);
        if (s0 >= total_strips) break;
        const int64_t s1 = std::min(total_strips, s0 + step);
        fn(s0, s1, wid);
    }
}

void HetThreadPool::run_slot_work(const ActiveTask& task, int wid) {
    tls_in_het_pool_ = true;
    if (task.fn1 && task.phase1_strips > 0) {
        run_phase(task.phase1_strips, task.prefix_end1, task.static_ranges1, dyn_cursor_p1_,
                  task.mode, task.vnni_ratio, task.policy, *task.fn1, wid);
    }
    barrier1_.wait(task.active_nt);
    if (task.fn2 && task.phase2_strips > 0) {
        run_phase(task.phase2_strips, task.prefix_end2, task.static_ranges2, dyn_cursor_p2_,
                  task.mode, task.vnni_ratio, task.policy, *task.fn2, wid);
    }
    barrier2_.wait(task.active_nt);
    tls_in_het_pool_ = false;
}

void HetThreadPool::worker_loop(int wid) {
    if (cfg_.pin_threads) {
        pin_current_thread_to_cpu(slot_logical_cpu(wid));
    }

    const bool is_6p        = (wid < 6);
    const bool is_smt_extra = (wid >= 14);
    const uint32_t my_bit   = 1u << static_cast<uint32_t>(wid);
    const uint64_t raw_spin_ns = static_cast<uint64_t>(cfg_.spin_before_sleep_us) * 1000ULL;
    // Cap SMT extra worker spin to <= 500 us so P-core pipelines & OS/CUDA threads are never starved!
    const uint64_t spin_ns  = is_smt_extra ? std::min<uint64_t>(raw_spin_ns, 500'000ULL) : raw_spin_ns;
    uint64_t seen_epoch = 0;
    // SMT slots (14..19) stay parked at 0% CPU during DECODE_6P/DECODE_14T, and spin briefly (<= 500 us)
    // across consecutive DECODE_16T/DECODE_20T layers right after participating in an nt>14 epoch.
    bool ran_last_epoch = false;

    auto should_wake = [&](uint64_t& out_st) noexcept -> bool {
        if (stop_.load(std::memory_order_seq_cst)) return true;
        out_st = dispatch_state_.load(std::memory_order_seq_cst);
        const uint64_t ep = out_st >> 8;
        const uint32_t nt = static_cast<uint32_t>(out_st & 0xFFu);
        if (ep == seen_epoch) return false;
        return static_cast<uint32_t>(wid) < nt;
    };

    while (true) {
        uint64_t st = 0;
        if (!should_wake(st)) {
            if ((!is_smt_extra || ran_last_epoch) && spin_ns > 0) {
                const uint64_t t_start = now_ns();
                uint32_t iter = 0;
                while (!should_wake(st)) {
                    cpu_relax();
                    if ((++iter & 255u) == 0u) {
                        if (now_ns() - t_start >= spin_ns) break;
                    }
                }
            }
            if (!should_wake(st)) {
                ran_last_epoch = false;
                std::mutex& mu = is_6p ? sleep_mu_6p_ : (is_smt_extra ? sleep_mu_smt_ : sleep_mu_8e_);
                std::condition_variable& cv = is_6p ? sleep_cv_6p_ : (is_smt_extra ? sleep_cv_smt_ : sleep_cv_8e_);
                std::unique_lock<std::mutex> lk(mu);
                // Dekker store-load ordering: publish sleeping bit BEFORE final state check!
                sleeping_mask_.fetch_or(my_bit, std::memory_order_seq_cst);
                cv.wait(lk, [&]() { return should_wake(st); });
                sleeping_mask_.fetch_and(~my_bit, std::memory_order_acq_rel);
            }
        }

        if (stop_.load(std::memory_order_seq_cst)) return;
        const uint64_t ep = st >> 8;
        const uint32_t nt = static_cast<uint32_t>(st & 0xFFu);
        if (ep == seen_epoch) continue;
        seen_epoch = ep;

        if (static_cast<uint32_t>(wid) < nt) {
            run_slot_work(cur_task_, wid);
            ran_last_epoch = true;
        } else {
            ran_last_epoch = false;
        }
    }
}

void HetThreadPool::parallel_for_strips(
    int64_t total_strips,
    HetPoolMode mode,
    bool vnni_ratio,
    HetSchedulePolicy policy,
    const std::function<void(int64_t, int64_t, int)>& fn) {
    parallel_2phase_strips(total_strips, 0, mode, vnni_ratio, policy, fn, {});
}

void HetThreadPool::parallel_2phase_strips(
    int64_t phase1_strips,
    int64_t phase2_strips,
    HetPoolMode mode,
    bool vnni_ratio,
    HetSchedulePolicy policy,
    const std::function<void(int64_t, int64_t, int)>& fn1,
    const std::function<void(int64_t, int64_t, int)>& fn2) {
    if (phase1_strips <= 0 && phase2_strips <= 0) return;

    if (!initialized_) {
        init(Config{});
    }

    const uint32_t nt = active_thread_count(mode);
    if (nt <= 1 || tls_in_het_pool_) {
        if (fn1 && phase1_strips > 0) fn1(0, phase1_strips, 0);
        if (fn2 && phase2_strips > 0) fn2(0, phase2_strips, 0);
        return;
    }

    std::lock_guard<std::mutex> dlk(dispatch_mu_);

    cur_task_.phase1_strips = phase1_strips;
    cur_task_.phase2_strips = phase2_strips;
    cur_task_.active_nt     = nt;
    cur_task_.mode          = mode;
    cur_task_.vnni_ratio    = vnni_ratio;
    cur_task_.policy        = policy;
    cur_task_.fn1           = (phase1_strips > 0 && fn1) ? &fn1 : nullptr;
    cur_task_.fn2           = (phase2_strips > 0 && fn2) ? &fn2 : nullptr;

    if (policy == HetSchedulePolicy::STATIC_ASYMMETRIC) {
        cur_task_.prefix_end1 = phase1_strips;
        cur_task_.prefix_end2 = phase2_strips;
    } else {
        // Hybrid 75% contiguous 2.2:1 static prefix + 25% atomic steal tail (when >= 2*nt strips)
        const int64_t min_for_prefix = static_cast<int64_t>(nt) * 2;
        cur_task_.prefix_end1 = (phase1_strips >= min_for_prefix) ? ((phase1_strips * 3) / 4) : 0;
        cur_task_.prefix_end2 = (phase2_strips >= min_for_prefix) ? ((phase2_strips * 3) / 4) : 0;
    }

    if (cur_task_.prefix_end1 > 0) {
        fill_asymmetric_ranges(cur_task_.prefix_end1, nt, mode, vnni_ratio, cur_task_.static_ranges1);
    }
    if (cur_task_.prefix_end2 > 0) {
        fill_asymmetric_ranges(cur_task_.prefix_end2, nt, mode, vnni_ratio, cur_task_.static_ranges2);
    }

    dyn_cursor_p1_.store(cur_task_.prefix_end1, std::memory_order_relaxed);
    dyn_cursor_p2_.store(cur_task_.prefix_end2, std::memory_order_relaxed);

    // Dekker store-load ordering: publish (epoch, active_nt) FIRST with seq_cst,
    // THEN inspect exact per-slot sleeping_mask_ -> 0% lost wakeup, 0 syscalls during hot decode,
    // and ZERO spurious wakeups for parked E-cores (DECODE_6P) or reserved SMT cores (16T/18T)!
    const uint64_t next_ep = (dispatch_state_.load(std::memory_order_relaxed) >> 8) + 1ULL;
    const uint64_t packed  = (next_ep << 8) | static_cast<uint64_t>(nt & 0xFFu);
    dispatch_state_.store(packed, std::memory_order_seq_cst);

    const uint32_t slp = sleeping_mask_.load(std::memory_order_seq_cst);
    const uint32_t active_mask = (nt >= 32u) ? ~1u : (((1u << nt) - 1u) & ~1u);
    if (slp & (active_mask & 0x0003Eu)) {
        {
            std::lock_guard<std::mutex> lk(sleep_mu_6p_);
        }
        sleep_cv_6p_.notify_all();
    }
    if (slp & (active_mask & 0x03FC0u)) {
        {
            std::lock_guard<std::mutex> lk(sleep_mu_8e_);
        }
        sleep_cv_8e_.notify_all();
    }
    if (slp & (active_mask & 0xFC000u)) {
        {
            std::lock_guard<std::mutex> lk(sleep_mu_smt_);
        }
        sleep_cv_smt_.notify_all();
    }

    // Slot 0 (caller / doorbell master) executes directly alongside slots 1..nt-1
    run_slot_work(cur_task_, 0);
}

// ===========================================================================
// 3. MappedDoorbellChannel (< 4 MiB CU_MEMHOSTALLOC_DEVICEMAP Pinned Region)
// ===========================================================================

MappedDoorbellChannel::~MappedDoorbellChannel() {
    release();
}

void MappedDoorbellChannel::release() {
    if (host_base_) {
        for (size_t i = 0; i < ring_slots_; ++i) {
            host_base_[i].~HetDoorbellBlock();
        }
        if (cuda_rt_) {
            cuda_rt_->free_pinned(host_base_, static_cast<size_t>(total_bytes_));
        } else if (owns_cuda_mem_ && fn_mem_free_host_) {
            auto fn_free = reinterpret_cast<FnCuMemFreeHost>(fn_mem_free_host_);
            fn_free(host_base_);
        } else if (owns_host_mem_) {
            ::operator delete(host_base_, std::align_val_t(64));
        }
    }
    host_base_          = nullptr;
    dev_base_           = 0;
    ring_slots_         = 0;
    total_bytes_        = 0;
    owned_pinned_bytes_ = 0;
    is_cuda_mapped_     = false;
    owns_cuda_mem_      = false;
    owns_host_mem_      = false;
    cuda_rt_            = nullptr;
    cuda_lib_handle_    = nullptr;
    fn_mem_free_host_   = nullptr;
}

bool MappedDoorbellChannel::init_with_cuda_runtime(CudaRuntime& cuda, size_t ring_slots, std::string& err) {
    release();
    if (!cuda.is_ready()) {
        err = "CudaRuntime is not initialized for MappedDoorbellChannel";
        return false;
    }
    if (ring_slots == 0 || ring_slots > 4) {
        err = "MappedDoorbellChannel ring_slots must be in [1..4] (< 4 MiB pinned limit)";
        return false;
    }
    const size_t need = required_bytes(ring_slots);
    if (need > HET_MAX_DOORBELL_PINNED_BYTES) {
        err = "MappedDoorbellChannel exceeds 4 MiB pinned host limit";
        return false;
    }
    void* hptr = cuda.alloc_pinned(need, CudaRuntime::PINNED_DEVICEMAP | CudaRuntime::PINNED_PORTABLE);
    if (!hptr) {
        err = "CudaRuntime::alloc_pinned(DEVICEMAP|PORTABLE) failed for MappedDoorbellChannel";
        return false;
    }
    CUdeviceptr_t dptr = 0;
    if (!cuda.get_host_device_pointer(hptr, dptr) || dptr == 0) {
        cuda.free_pinned(hptr, need);
        err = "CudaRuntime::get_host_device_pointer failed for MappedDoorbellChannel";
        return false;
    }
    if (!init_external_mapped(hptr, dptr, need, ring_slots)) {
        cuda.free_pinned(hptr, need);
        err = "MappedDoorbellChannel::init_external_mapped failed";
        return false;
    }
    cuda_rt_ = &cuda;
    return true;
}

bool MappedDoorbellChannel::init_external_mapped(void* host_ptr, CUdeviceptr_t dev_ptr,
                                                 size_t nbytes, size_t ring_slots) {
    release();
    if (!host_ptr || ring_slots == 0 || ring_slots > 4) return false;
    const size_t need = required_bytes(ring_slots);
    if (nbytes < need || need > HET_MAX_DOORBELL_PINNED_BYTES) return false;
    if ((reinterpret_cast<uintptr_t>(host_ptr) & 63u) != 0) return false;

    std::memset(host_ptr, 0, need);
    host_base_ = static_cast<HetDoorbellBlock*>(host_ptr);
    for (size_t i = 0; i < ring_slots; ++i) {
        new (host_base_ + i) HetDoorbellBlock{};
        host_base_[i].gpu_req_seq.store(0, std::memory_order_relaxed);
        host_base_[i].cpu_done_seq.store(0, std::memory_order_relaxed);
    }
    dev_base_           = dev_ptr;
    ring_slots_         = ring_slots;
    total_bytes_        = need;
    owned_pinned_bytes_ = 0; // Externally owned by CudaRuntime (never double-counted!)
    is_cuda_mapped_     = (dev_ptr != 0);
    owns_cuda_mem_      = false;
    owns_host_mem_      = false;
    return true;
}

bool MappedDoorbellChannel::init_cuda_mapped(size_t ring_slots, std::string& err) {
    release();
    if (ring_slots == 0 || ring_slots > 4) {
        err = "MappedDoorbellChannel ring_slots must be in [1..4] (< 4 MiB pinned limit)";
        return false;
    }
    const size_t need = required_bytes(ring_slots);
    if (need > HET_MAX_DOORBELL_PINNED_BYTES) {
        err = "MappedDoorbellChannel exceeds 4 MiB pinned host limit";
        return false;
    }

    void* lib = nullptr;
#ifdef _WIN32
    lib = static_cast<void*>(GetModuleHandleA("nvcuda.dll"));
    if (!lib) lib = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
#else
    lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) lib = dlopen("libcuda.so.1", RTLD_LAZY);
#endif
    if (!lib) {
        err = "nvcuda.dll / libcuda.so.1 not available for CU_MEMHOSTALLOC_DEVICEMAP";
        return false;
    }

    auto fn_alloc = reinterpret_cast<FnCuMemHostAlloc>(het_load_sym(lib, "cuMemHostAlloc"));
    auto fn_dptr  = reinterpret_cast<FnCuMemHostGetDevicePointer>(het_load_sym(lib, "cuMemHostGetDevicePointer_v2"));
    if (!fn_dptr) fn_dptr = reinterpret_cast<FnCuMemHostGetDevicePointer>(het_load_sym(lib, "cuMemHostGetDevicePointer"));
    auto fn_free  = reinterpret_cast<FnCuMemFreeHost>(het_load_sym(lib, "cuMemFreeHost"));
    if (!fn_alloc || !fn_dptr || !fn_free) {
        err = "Missing CUDA Driver API pinned-mapped symbols (cuMemHostAlloc / cuMemHostGetDevicePointer)";
        return false;
    }

    void* hptr = nullptr;
    const CUresult_t r1 = fn_alloc(&hptr, need, HET_CU_MEMHOSTALLOC_DEVICEMAP | HET_CU_MEMHOSTALLOC_PORTABLE);
    if (r1 != HET_CUDA_SUCCESS || !hptr) {
        err = "cuMemHostAlloc(DEVICEMAP|PORTABLE) failed with CUresult=" + std::to_string(r1);
        return false;
    }
    CUdeviceptr_t dptr = 0;
    const CUresult_t r2 = fn_dptr(&dptr, hptr, 0);
    if (r2 != HET_CUDA_SUCCESS || dptr == 0) {
        fn_free(hptr);
        err = "cuMemHostGetDevicePointer failed with CUresult=" + std::to_string(r2);
        return false;
    }

    std::memset(hptr, 0, need);
    host_base_ = static_cast<HetDoorbellBlock*>(hptr);
    for (size_t i = 0; i < ring_slots; ++i) {
        new (host_base_ + i) HetDoorbellBlock{};
        host_base_[i].gpu_req_seq.store(0, std::memory_order_relaxed);
        host_base_[i].cpu_done_seq.store(0, std::memory_order_relaxed);
    }
    dev_base_           = dptr;
    ring_slots_         = ring_slots;
    total_bytes_        = need;
    owned_pinned_bytes_ = need; // Reported to qwen4_pinned_host_bytes!
    is_cuda_mapped_     = true;
    owns_cuda_mem_      = true;
    owns_host_mem_      = false;
    cuda_lib_handle_    = lib;
    fn_mem_free_host_   = reinterpret_cast<void*>(fn_free);
    return true;
}

bool MappedDoorbellChannel::init_host_fallback(size_t ring_slots) {
    release();
    if (ring_slots == 0 || ring_slots > 4) return false;
    const size_t need = required_bytes(ring_slots);
    void* mem = ::operator new(need, std::align_val_t(64), std::nothrow);
    if (!mem) return false;
    std::memset(mem, 0, need);
    host_base_ = static_cast<HetDoorbellBlock*>(mem);
    for (size_t i = 0; i < ring_slots; ++i) {
        new (host_base_ + i) HetDoorbellBlock{};
        host_base_[i].gpu_req_seq.store(0, std::memory_order_relaxed);
        host_base_[i].cpu_done_seq.store(0, std::memory_order_relaxed);
    }
    dev_base_           = 0;
    ring_slots_         = ring_slots;
    total_bytes_        = need;
    owned_pinned_bytes_ = 0;
    is_cuda_mapped_     = false;
    owns_cuda_mem_      = false;
    owns_host_mem_      = true;
    return true;
}

// ===========================================================================
// 4. HetColdExpertEngine (2-Barrier 14T 2.2:1 + M=1..4 Expert Deduplication)
// ===========================================================================

HetColdExpertEngine::~HetColdExpertEngine() {
    shutdown();
}

void HetColdExpertEngine::init(const HetThreadPool::Config& pool_cfg,
                               const cpu_avx2::CpuKernelOptions& kernel_opt,
                               HetSchedulePolicy schedule_policy) {
    shutdown();
    kernel_opt_      = kernel_opt;
    schedule_policy_ = schedule_policy;
    pool_.init(pool_cfg);
    // Pre-allocate optional VNNI INT8 and exact vpmaddwd INT16 activation buffers (zero per-layer alloc!)
    qx_in_scratch_.resize(static_cast<size_t>(HET_MAX_BATCH_M) * (HET_N_EMBD / 32u));
    qx_hi_scratch_.resize(static_cast<size_t>(HET_MAX_COLD_JOBS) * (HET_N_FF_EXP / 32u));
    qx_in_i16_scratch_.resize(static_cast<size_t>(HET_MAX_BATCH_M) * (HET_N_EMBD / 32u));
    qx_hi_i16_scratch_.resize(static_cast<size_t>(HET_MAX_COLD_JOBS) * (HET_N_FF_EXP / 32u));
}

void HetColdExpertEngine::shutdown() {
    stop_doorbell_listener();
    pool_.shutdown();
    layers_.clear();
}

void HetColdExpertEngine::register_layer_table(uint32_t layer_idx, ColdLayerExpertTable table) {
    if (layer_idx >= layers_.size()) {
        layers_.resize(layer_idx + 1);
    }
    layers_[layer_idx] = std::move(table);
}

void HetColdExpertEngine::update_cold_expert_slot(uint32_t layer_idx, uint32_t eid,
                                                  const uint8_t* wg, const uint8_t* wu, const uint8_t* wd,
                                                  bool is_ncl4) noexcept {
    if (layer_idx >= layers_.size()) return;
    layers_[layer_idx].set_cold_expert_slot(eid, wg, wu, wd, is_ncl4);
}

bool HetColdExpertEngine::execute_doorbell_block(HetDoorbellBlock& blk) {
    const uint64_t t0  = now_ns();
    const uint64_t seq = blk.gpu_req_seq.load(std::memory_order_acquire);

    const uint32_t il     = blk.layer_idx;
    const uint32_t m_act  = blk.batch_m;
    const uint32_t n_jobs = blk.n_cold_jobs;

    if (n_jobs == 0) {
        blk.error_code  = 0;
        blk.last_cpu_ns = now_ns() - t0;
        cpu_store_fence();
        blk.cpu_done_seq.store(seq, std::memory_order_release);
        stat_requests_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (il >= layers_.size() || m_act == 0 || m_act > HET_MAX_BATCH_M || n_jobs > HET_MAX_COLD_JOBS) {
        blk.error_code = 1;
        cpu_store_fence();
        blk.cpu_done_seq.store(seq, std::memory_order_release);
        return false;
    }

    const ColdLayerExpertTable& lw = layers_[il];
    const uint32_t n_embd = lw.n_embd;
    const uint32_t n_ff   = lw.n_ff_exp;
    const bool use_soa    = (blk.use_soa_flag != 0) && lw.is_soa;
    const bool use_vnni   = (blk.use_vnni_flag == 1u) || kernel_opt_.enable_vnni;
    const bool use_i16    = !use_vnni && ((blk.use_vnni_flag == 2u) || kernel_opt_.enable_i16_madd);

    if (n_embd > HET_N_EMBD || n_ff > HET_N_FF_EXP ||
        (n_embd % cpu_avx2::Q4_SOA_TILE_R) != 0 || (n_ff % cpu_avx2::Q4_SOA_TILE_R) != 0) {
        blk.error_code = 2;
        cpu_store_fence();
        blk.cpu_done_seq.store(seq, std::memory_order_release);
        return false;
    }

    // Step 1: Group cold jobs sharing the same expert_id into micro-batches of up to M=4!
    //         During MTP verify (M=2..4) or 2-way concurrency, every shared cold expert's
    //         DDR5 bytes are read ONCE across all tokens hitting that expert!
    struct ExpertGroup {
        uint16_t       expert_id;
        uint8_t        m_cnt;
        uint8_t        is_ncl4;
        uint8_t        job_idx[cpu_avx2::Q4_MAX_MICRO_M];
        uint8_t        token_m[cpu_avx2::Q4_MAX_MICRO_M];
        const uint8_t* w_gate;
        const uint8_t* w_up;
        const uint8_t* w_down;
    };

    const bool layer_ncl4_capable =
        cpu_avx2::ncl4_supported_type(lw.gate_type) &&
        cpu_avx2::ncl4_supported_type(lw.up_type) &&
        cpu_avx2::ncl4_supported_type(lw.down_type);

    ExpertGroup groups[HET_MAX_COLD_JOBS];
    uint32_t n_groups = 0;
    uint32_t n_ncl4_groups = 0;

    for (uint32_t j = 0; j < n_jobs; ++j) {
        const ColdJobDesc& jd = blk.jobs[j];
        if (jd.token_m >= m_act || jd.expert_id >= lw.n_expert) {
            blk.error_code = 3;
            cpu_store_fence();
            blk.cpu_done_seq.store(seq, std::memory_order_release);
            return false;
        }
        bool merged = false;
        for (uint32_t g = 0; g < n_groups; ++g) {
            if (groups[g].expert_id == jd.expert_id && groups[g].m_cnt < cpu_avx2::Q4_MAX_MICRO_M) {
                const uint8_t slot = groups[g].m_cnt++;
                groups[g].job_idx[slot] = static_cast<uint8_t>(j);
                groups[g].token_m[slot] = static_cast<uint8_t>(jd.token_m);
                merged = true;
                break;
            }
        }
        if (!merged) {
            const uint8_t* wg = lw.gate_ptr(jd.expert_id);
            const uint8_t* wu = lw.up_ptr(jd.expert_id);
            const uint8_t* wd = lw.down_ptr(jd.expert_id);
            if (!wg || !wu || !wd) {
                blk.error_code = 4; // Cold expert pointer missing (e.g. VRAM/RAM table out of sync)
                cpu_store_fence();
                blk.cpu_done_seq.store(seq, std::memory_order_release);
                return false;
            }
            const bool g_ncl4 = layer_ncl4_capable && lw.is_expert_ncl4(jd.expert_id);
            ExpertGroup& eg = groups[n_groups++];
            eg.expert_id  = jd.expert_id;
            eg.m_cnt      = 1;
            eg.is_ncl4    = g_ncl4 ? 1u : 0u;
            eg.job_idx[0] = static_cast<uint8_t>(j);
            eg.token_m[0] = static_cast<uint8_t>(jd.token_m);
            eg.w_gate     = wg;
            eg.w_up       = wu;
            eg.w_down     = wd;
            if (g_ncl4) ++n_ncl4_groups;
        }
    }

    const int64_t n_gu_strips   = static_cast<int64_t>(n_ff / cpu_avx2::Q4_SOA_TILE_R);    // 16
    const int64_t n_dn_strips   = static_cast<int64_t>(n_embd / cpu_avx2::Q4_SOA_TILE_R);  // 64
    const size_t  gate_sb       = use_soa ? cpu_avx2::soa_strip_bytes(lw.gate_type, n_embd) : 0;
    const size_t  up_sb         = use_soa ? cpu_avx2::soa_strip_bytes(lw.up_type,   n_embd) : 0;
    const size_t  down_sb       = use_soa ? cpu_avx2::soa_strip_bytes(lw.down_type, n_ff)   : 0;
    const size_t  gate_ncl4_sb  = (n_ncl4_groups > 0) ? cpu_avx2::ncl4_strip_bytes(lw.gate_type, n_embd) : 0;
    const size_t  up_ncl4_sb    = (n_ncl4_groups > 0) ? cpu_avx2::ncl4_strip_bytes(lw.up_type,   n_embd) : 0;
    const size_t  down_ncl4_sb  = (n_ncl4_groups > 0) ? cpu_avx2::ncl4_strip_bytes(lw.down_type, n_ff)   : 0;

    // Optional --cpu-vnni (INT8) or --cpu-i16-madd (INT16) activation pre-quantization (BOTH DEFAULT OFF!)
    const size_t qx_in_stride = static_cast<size_t>(n_embd / 32u);
    const size_t qx_hi_stride = static_cast<size_t>(n_ff / 32u);
    if (use_vnni) {
        if (qx_in_scratch_.size() < static_cast<size_t>(m_act) * qx_in_stride) {
            qx_in_scratch_.resize(static_cast<size_t>(m_act) * qx_in_stride);
        }
        if (qx_hi_scratch_.size() < static_cast<size_t>(n_jobs) * qx_hi_stride) {
            qx_hi_scratch_.resize(static_cast<size_t>(n_jobs) * qx_hi_stride);
        }
        for (uint32_t m = 0; m < m_act; ++m) {
            cpu_avx2::quantize_x_per32_i8(blk.x_in[m], n_embd, qx_in_scratch_.data() + m * qx_in_stride);
        }
    } else if (use_i16) {
        if (qx_in_i16_scratch_.size() < static_cast<size_t>(m_act) * qx_in_stride) {
            qx_in_i16_scratch_.resize(static_cast<size_t>(m_act) * qx_in_stride);
        }
        if (qx_hi_i16_scratch_.size() < static_cast<size_t>(n_jobs) * qx_hi_stride) {
            qx_hi_i16_scratch_.resize(static_cast<size_t>(n_jobs) * qx_hi_stride);
        }
        for (uint32_t m = 0; m < m_act; ++m) {
            cpu_avx2::quantize_x_per32_i16(blk.x_in[m], n_embd, qx_in_i16_scratch_.data() + m * qx_in_stride);
        }
    }

    // Step 2: 2-Barrier Fused Execution across 14T (6P+8E) with 2.2:1 (or 4:1 VNNI) asymmetric strips!
    const int64_t total_p1 = static_cast<int64_t>(n_groups) * n_gu_strips;
    const int64_t total_p2 = static_cast<int64_t>(n_groups) * n_dn_strips;

    auto pass1_fn = [&](int64_t s_begin, int64_t s_end, int /*wid*/) {
        for (int64_t idx = s_begin; idx < s_end; ++idx) {
            const uint32_t gi = static_cast<uint32_t>(idx / n_gu_strips);
            const int64_t  st = idx % n_gu_strips;
            const ExpertGroup& eg = groups[gi];
            const int mc = static_cast<int>(eg.m_cnt);

            const float* x_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
            float*       h_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
            for (int k = 0; k < mc; ++k) {
                x_ptrs[k] = blk.x_in[eg.token_m[k]];
                h_ptrs[k] = hidden_scratch_[eg.job_idx[k]].data() + st * cpu_avx2::Q4_SOA_TILE_R;
            }

            if (eg.is_ncl4 != 0u) {
                if (use_i16) {
                    const cpu_avx2::QuantX32_I16* qx_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                    for (int k = 0; k < mc; ++k) {
                        qx_ptrs[k] = qx_in_i16_scratch_.data() + static_cast<size_t>(eg.token_m[k]) * qx_in_stride;
                    }
                    cpu_avx2::fused_gate_up_silu_strip32_ncl4_i16(
                        lw.gate_type, eg.w_gate + static_cast<size_t>(st) * gate_ncl4_sb,
                        lw.up_type,   eg.w_up   + static_cast<size_t>(st) * up_ncl4_sb,
                        qx_ptrs, x_ptrs, h_ptrs, mc, n_embd);
                    for (int k = 0; k < mc; ++k) {
                        cpu_avx2::quantize_x_per32_i16(
                            h_ptrs[k], 32,
                            qx_hi_i16_scratch_.data() + static_cast<size_t>(eg.job_idx[k]) * qx_hi_stride + static_cast<size_t>(st));
                    }
                } else {
                    cpu_avx2::fused_gate_up_silu_strip32_ncl4_f32(
                        lw.gate_type, eg.w_gate + static_cast<size_t>(st) * gate_ncl4_sb,
                        lw.up_type,   eg.w_up   + static_cast<size_t>(st) * up_ncl4_sb,
                        x_ptrs, h_ptrs, mc, n_embd);
                }
            } else if (use_vnni) {
                const cpu_avx2::QuantX32* qx_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                for (int k = 0; k < mc; ++k) {
                    qx_ptrs[k] = qx_in_scratch_.data() + static_cast<size_t>(eg.token_m[k]) * qx_in_stride;
                }
                alignas(64) float g_buf[cpu_avx2::Q4_MAX_MICRO_M][32];
                alignas(64) float u_buf[cpu_avx2::Q4_MAX_MICRO_M][32];
                float* gp[cpu_avx2::Q4_MAX_MICRO_M];
                float* up[cpu_avx2::Q4_MAX_MICRO_M];
                for (int k = 0; k < mc; ++k) { gp[k] = g_buf[k]; up[k] = u_buf[k]; }
                if (use_soa) {
                    cpu_avx2::gemm_strip32_soa_vnni(lw.gate_type, eg.w_gate + static_cast<size_t>(st) * gate_sb,
                                                    qx_ptrs, x_ptrs, gp, mc, n_embd);
                    cpu_avx2::gemm_strip32_soa_vnni(lw.up_type,   eg.w_up   + static_cast<size_t>(st) * up_sb,
                                                    qx_ptrs, x_ptrs, up, mc, n_embd);
                } else {
                    const int64_t r0 = st * 32;
                    cpu_avx2::gemm_rows_ggml_vnni(lw.gate_type, eg.w_gate, qx_ptrs, x_ptrs, gp, mc, n_embd, r0, r0 + 32);
                    cpu_avx2::gemm_rows_ggml_vnni(lw.up_type,   eg.w_up,   qx_ptrs, x_ptrs, up, mc, n_embd, r0, r0 + 32);
                }
                // Fuse SiLU*up AND quantize this exact 32-element block straight in L1d for Pass 2!
                for (int k = 0; k < mc; ++k) {
                    for (int r = 0; r < 32; ++r) {
                        h_ptrs[k][r] = silu_scalar(g_buf[k][r]) * u_buf[k][r];
                    }
                    cpu_avx2::quantize_x_per32_i8(
                        h_ptrs[k], 32,
                        qx_hi_scratch_.data() + static_cast<size_t>(eg.job_idx[k]) * qx_hi_stride + static_cast<size_t>(st));
                }
            } else if (use_i16) {
                const cpu_avx2::QuantX32_I16* qx_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                for (int k = 0; k < mc; ++k) {
                    qx_ptrs[k] = qx_in_i16_scratch_.data() + static_cast<size_t>(eg.token_m[k]) * qx_in_stride;
                }
                if (use_soa) {
                    cpu_avx2::fused_gate_up_silu_strip32_soa_i16(
                        lw.gate_type, eg.w_gate + static_cast<size_t>(st) * gate_sb,
                        lw.up_type,   eg.w_up   + static_cast<size_t>(st) * up_sb,
                        qx_ptrs, x_ptrs, h_ptrs, mc, n_embd);
                } else {
                    alignas(64) float g_buf[cpu_avx2::Q4_MAX_MICRO_M][32];
                    alignas(64) float u_buf[cpu_avx2::Q4_MAX_MICRO_M][32];
                    float* gp[cpu_avx2::Q4_MAX_MICRO_M];
                    float* up[cpu_avx2::Q4_MAX_MICRO_M];
                    for (int k = 0; k < mc; ++k) { gp[k] = g_buf[k]; up[k] = u_buf[k]; }
                    const int64_t r0 = st * 32;
                    cpu_avx2::gemm_rows_ggml_i16(lw.gate_type, eg.w_gate, qx_ptrs, x_ptrs, gp, mc, n_embd, r0, r0 + 32);
                    cpu_avx2::gemm_rows_ggml_i16(lw.up_type,   eg.w_up,   qx_ptrs, x_ptrs, up, mc, n_embd, r0, r0 + 32);
                    for (int k = 0; k < mc; ++k) {
                        for (int r = 0; r < 32; ++r) h_ptrs[k][r] = silu_scalar(g_buf[k][r]) * u_buf[k][r];
                    }
                }
                // Quantize this exact 32-element hidden block straight in L1d for Pass 2!
                for (int k = 0; k < mc; ++k) {
                    cpu_avx2::quantize_x_per32_i16(
                        h_ptrs[k], 32,
                        qx_hi_i16_scratch_.data() + static_cast<size_t>(eg.job_idx[k]) * qx_hi_stride + static_cast<size_t>(st));
                }
            } else if (use_soa) {
                cpu_avx2::fused_gate_up_silu_strip32_soa_f32(
                    lw.gate_type, eg.w_gate + static_cast<size_t>(st) * gate_sb,
                    lw.up_type,   eg.w_up   + static_cast<size_t>(st) * up_sb,
                    x_ptrs, h_ptrs, mc, n_embd);
            } else {
                const int64_t r0 = st * 32;
                cpu_avx2::fused_gate_up_silu_rows_ggml_f32(
                    lw.gate_type, eg.w_gate, lw.up_type, eg.w_up,
                    x_ptrs, h_ptrs, mc, n_embd, r0, r0 + 32);
            }
        }
    };

    auto pass2_fn = [&](int64_t s_begin, int64_t s_end, int /*wid*/) {
        for (int64_t idx = s_begin; idx < s_end; ++idx) {
            const uint32_t gi = static_cast<uint32_t>(idx / n_dn_strips);
            const int64_t  st = idx % n_dn_strips;
            const ExpertGroup& eg = groups[gi];
            const int mc = static_cast<int>(eg.m_cnt);

            const float* h_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
            float*       y_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
            for (int k = 0; k < mc; ++k) {
                h_ptrs[k] = hidden_scratch_[eg.job_idx[k]].data();
                // Each strip writes strictly disjoint 128 B cache-aligned slice -> ZERO false sharing!
                y_ptrs[k] = blk.cold_out[eg.job_idx[k]] + st * cpu_avx2::Q4_SOA_TILE_R;
            }

            if (eg.is_ncl4 != 0u) {
                if (use_i16) {
                    const cpu_avx2::QuantX32_I16* qh_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                    for (int k = 0; k < mc; ++k) {
                        qh_ptrs[k] = qx_hi_i16_scratch_.data() + static_cast<size_t>(eg.job_idx[k]) * qx_hi_stride;
                    }
                    cpu_avx2::gemm_strip32_ncl4_i16(
                        lw.down_type, eg.w_down + static_cast<size_t>(st) * down_ncl4_sb,
                        qh_ptrs, h_ptrs, y_ptrs, mc, n_ff);
                } else {
                    cpu_avx2::gemm_strip32_ncl4_f32(
                        lw.down_type, eg.w_down + static_cast<size_t>(st) * down_ncl4_sb,
                        h_ptrs, y_ptrs, mc, n_ff);
                }
            } else if (use_vnni) {
                const cpu_avx2::QuantX32* qh_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                for (int k = 0; k < mc; ++k) {
                    qh_ptrs[k] = qx_hi_scratch_.data() + static_cast<size_t>(eg.job_idx[k]) * qx_hi_stride;
                }
                if (use_soa) {
                    cpu_avx2::gemm_strip32_soa_vnni(lw.down_type, eg.w_down + static_cast<size_t>(st) * down_sb,
                                                    qh_ptrs, h_ptrs, y_ptrs, mc, n_ff);
                } else {
                    const int64_t r0 = st * 32;
                    cpu_avx2::gemm_rows_ggml_vnni(lw.down_type, eg.w_down, qh_ptrs, h_ptrs, y_ptrs, mc, n_ff, r0, r0 + 32);
                }
            } else if (use_i16) {
                const cpu_avx2::QuantX32_I16* qh_ptrs[cpu_avx2::Q4_MAX_MICRO_M];
                for (int k = 0; k < mc; ++k) {
                    qh_ptrs[k] = qx_hi_i16_scratch_.data() + static_cast<size_t>(eg.job_idx[k]) * qx_hi_stride;
                }
                if (use_soa) {
                    cpu_avx2::gemm_strip32_soa_i16(lw.down_type, eg.w_down + static_cast<size_t>(st) * down_sb,
                                                   qh_ptrs, h_ptrs, y_ptrs, mc, n_ff);
                } else {
                    const int64_t r0 = st * 32;
                    cpu_avx2::gemm_rows_ggml_i16(lw.down_type, eg.w_down, qh_ptrs, h_ptrs, y_ptrs, mc, n_ff, r0, r0 + 32);
                }
            } else if (use_soa) {
                cpu_avx2::gemm_strip32_soa_f32(
                    lw.down_type, eg.w_down + static_cast<size_t>(st) * down_sb,
                    h_ptrs, y_ptrs, mc, n_ff);
            } else {
                const int64_t r0 = st * 32;
                cpu_avx2::gemm_rows_ggml_f32(
                    lw.down_type, eg.w_down, h_ptrs, y_ptrs, mc, n_ff, r0, r0 + 32);
            }
        }
    };

    // Adaptive small-job fast path (Tony [PROF L01] cold=1 fix):
    // When only 1 unique cold expert group (<= 2 jobs, total_p1=16 strips) runs in multi-core decode
    // mode, dispatch on the 6 physical P-cores ONLY (DECODE_6P) to avoid E-core tail & barrier wait!
    HetPoolMode exec_mode = default_mode_;
    const bool use_6p_small =
        adaptive_small_job_6p_ && (n_groups == 1u) && (n_jobs <= 2u) &&
        (default_mode_ == HetPoolMode::DECODE_14T ||
         default_mode_ == HetPoolMode::DECODE_16T ||
         default_mode_ == HetPoolMode::DECODE_20T);
    if (use_6p_small) {
        exec_mode = HetPoolMode::DECODE_6P;
    }

    pool_.parallel_2phase_strips(total_p1, total_p2, exec_mode, use_vnni, schedule_policy_, pass1_fn, pass2_fn);

    const uint64_t dt_ns = now_ns() - t0;
    blk.error_code  = 0;
    blk.last_cpu_ns = dt_ns;
    cpu_store_fence();
    blk.cpu_done_seq.store(seq, std::memory_order_release);

    stat_requests_.fetch_add(1, std::memory_order_relaxed);
    stat_cold_jobs_.fetch_add(n_jobs, std::memory_order_relaxed);
    stat_unique_groups_.fetch_add(n_groups, std::memory_order_relaxed);
    if (n_ncl4_groups > 0) stat_ncl4_groups_.fetch_add(n_ncl4_groups, std::memory_order_relaxed);
    if (use_6p_small) stat_small_job_6p_.fetch_add(1, std::memory_order_relaxed);
    stat_total_cpu_ns_.fetch_add(dt_ns, std::memory_order_relaxed);
    stat_last_cpu_ns_.store(dt_ns, std::memory_order_relaxed);
    return true;
}

bool HetColdExpertEngine::start_doorbell_listener(MappedDoorbellChannel& channel, size_t slot_idx,
                                                  uint32_t idle_sleep_after_us) {
    stop_doorbell_listener();
    HetDoorbellBlock* blk = channel.slot_host(slot_idx);
    if (!blk) return false;
    if (!pool_.is_initialized()) {
        pool_.init(HetThreadPool::Config{});
    }
    channel_pinned_bytes_ = channel.owned_pinned_host_bytes();
    listener_blk_ = blk;
    blk->shutdown_flag = 0;
    listener_stop_.store(false, std::memory_order_release);
    listener_running_.store(true, std::memory_order_release);
    listener_thread_ = std::thread([this, blk, idle_sleep_after_us]() {
        listener_loop(blk, idle_sleep_after_us);
    });
    return true;
}

void HetColdExpertEngine::stop_doorbell_listener() {
    if (!listener_thread_.joinable()) {
        listener_running_.store(false, std::memory_order_release);
        return;
    }
    listener_stop_.store(true, std::memory_order_release);
    if (listener_blk_) {
        listener_blk_->shutdown_flag = 1;
        cpu_store_fence();
    }
    listener_thread_.join();
    listener_blk_ = nullptr;
    listener_running_.store(false, std::memory_order_release);
}

void HetColdExpertEngine::listener_loop(HetDoorbellBlock* blk, uint32_t idle_sleep_after_us) {
    // Pin doorbell master strictly to P-core CPU 0 (matching TONY_P_CORE_CPUS[0])
    pin_current_thread_to_cpu(TONY_P_CORE_CPUS[0]);

    uint64_t last_seq = blk->cpu_done_seq.load(std::memory_order_acquire);
    const uint64_t spin_limit_ns = static_cast<uint64_t>(idle_sleep_after_us) * 1000ULL;
    uint64_t idle_since = now_ns();
    uint32_t pause_cnt  = 0;

    while (!listener_stop_.load(std::memory_order_acquire) && blk->shutdown_flag == 0) {
        const uint64_t req = blk->gpu_req_seq.load(std::memory_order_acquire);
        if (req != last_seq && req != 0) {
            execute_doorbell_block(*blk);
            last_seq   = req;
            idle_since = now_ns();
            pause_cnt  = 0;
            continue;
        }
        cpu_relax();
        if ((++pause_cnt & 255u) == 0u) {
            if (spin_limit_ns > 0 && (now_ns() - idle_since) >= spin_limit_ns) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
    }
    listener_running_.store(false, std::memory_order_release);
}

HetEngineStats HetColdExpertEngine::stats() const noexcept {
    HetEngineStats s{};
    s.requests_served         = stat_requests_.load(std::memory_order_relaxed);
    s.total_cold_jobs         = stat_cold_jobs_.load(std::memory_order_relaxed);
    s.unique_expert_groups    = stat_unique_groups_.load(std::memory_order_relaxed);
    s.ncl4_groups_executed    = stat_ncl4_groups_.load(std::memory_order_relaxed);
    s.small_job_6p_dispatches = stat_small_job_6p_.load(std::memory_order_relaxed);
    s.total_cpu_ns            = stat_total_cpu_ns_.load(std::memory_order_relaxed);
    s.last_cpu_ns             = stat_last_cpu_ns_.load(std::memory_order_relaxed);
    s.pinned_host_bytes       = channel_pinned_bytes_;
    s.vnni_enabled            = kernel_opt_.enable_vnni;
    s.i16_madd_enabled        = kernel_opt_.enable_i16_madd;
    return s;
}

void HetColdExpertEngine::reset_stats() noexcept {
    stat_requests_.store(0, std::memory_order_relaxed);
    stat_cold_jobs_.store(0, std::memory_order_relaxed);
    stat_unique_groups_.store(0, std::memory_order_relaxed);
    stat_ncl4_groups_.store(0, std::memory_order_relaxed);
    stat_small_job_6p_.store(0, std::memory_order_relaxed);
    stat_total_cpu_ns_.store(0, std::memory_order_relaxed);
    stat_last_cpu_ns_.store(0, std::memory_order_relaxed);
}

// ===========================================================================
// 5. ExpertPlacementPlanner (Zero-Duplication freq/bytes + Coupled KV Eviction)
// ===========================================================================

void ExpertPlacementPlanner::init(const std::vector<LayerExpertGeometry>& layers, uint32_t n_experts_per_layer) {
    layers_ = layers;
    n_experts_per_layer_ = n_experts_per_layer;
    const size_t total = layers_.size() * static_cast<size_t>(n_experts_per_layer_);
    ema_freq_.assign(total, 1.0f); // Uniform prior -> initial cold placement sorts strictly by 1 / expert_bytes!
    tier_.assign(total, ExpertTier::RAM_COLD);
    cold_format_.assign(total, ColdStorageFormat::Q4PACK_SOA);
    session_score_.assign(total, 0.0f);
    last_hit_token_.assign(total, 0ULL);
    pinned_until_token_.assign(total, 0ULL);
    session_token_step_ = 0ULL;
    total_routed_bytes_ = 0;
    for (const auto& lg : layers_) {
        total_routed_bytes_ += lg.triple_bytes() * static_cast<uint64_t>(n_experts_per_layer_);
    }
    last_hot_vram_budget_ = 0;
}

std::vector<LayerExpertGeometry> ExpertPlacementPlanner::qwen4_35b_rco_default_geometry() {
    // Exact 40 trunk layers of SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-IQ3_XXS
    // Verified from model_spec.json: total = 12,108,955,648 B == 11,548.00 MiB (0 B error!)
    using T = GGMLType;
    struct RowSpec { T g; T u; T d; };
    static constexpr RowSpec kSpecs[40] = {
        {T::IQ2_XXS, T::IQ2_XXS, T::IQ3_S  }, // L00: 991,232 B
        {T::IQ1_M,   T::IQ1_M,   T::IQ2_XXS}, // L01: 729,088 B (smallest!)
        {T::IQ2_XXS, T::IQ2_XXS, T::IQ2_XS }, // L02: 843,776 B
        {T::IQ2_S,   T::IQ2_S,   T::IQ2_S  }, // L03: 1,007,616 B
        {T::IQ2_XXS, T::IQ2_XXS, T::IQ3_S  }, // L04
        {T::IQ2_XS,  T::IQ2_XS,  T::IQ3_S  }, // L05
        {T::IQ2_S,   T::IQ2_S,   T::IQ3_S  }, // L06
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L07: 1,351,680 B
        {T::IQ2_S,   T::IQ2_S,   T::IQ3_XXS}, // L08
        {T::IQ2_XXS, T::IQ2_XXS, T::IQ3_S  }, // L09
        {T::IQ2_S,   T::IQ2_S,   T::IQ3_XXS}, // L10
        {T::IQ2_S,   T::IQ2_S,   T::IQ3_S  }, // L11
        {T::IQ2_XS,  T::IQ2_XS,  T::IQ2_S  }, // L12
        {T::IQ3_XXS, T::IQ3_XXS, T::IQ3_S  }, // L13
        {T::IQ2_XXS, T::IQ2_XXS, T::IQ3_S  }, // L14
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L15
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L16
        {T::IQ2_S,   T::IQ2_S,   T::IQ3_S  }, // L17
        {T::IQ2_S,   T::IQ2_S,   T::IQ3_S  }, // L18
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L19
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L20
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L21
        {T::IQ2_XS,  T::IQ2_XS,  T::IQ3_S  }, // L22
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L23
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L24
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L25
        {T::IQ2_XS,  T::IQ2_XS,  T::IQ3_XXS}, // L26
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L27
        {T::IQ2_S,   T::IQ2_S,   T::IQ2_S  }, // L28
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L29
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L30
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L31
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L32
        {T::IQ2_S,   T::IQ2_S,   T::IQ3_S  }, // L33
        {T::IQ3_XXS, T::IQ3_XXS, T::IQ3_S  }, // L34
        {T::IQ3_S,   T::IQ3_S,   T::IQ2_S  }, // L35
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L36
        {T::IQ3_XXS, T::IQ3_XXS, T::IQ3_XXS}, // L37
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L38
        {T::IQ3_S,   T::IQ3_S,   T::IQ3_S  }, // L39
    };

    std::vector<LayerExpertGeometry> out;
    out.reserve(40);
    for (uint32_t l = 0; l < 40; ++l) {
        LayerExpertGeometry g{};
        g.layer_idx  = l;
        g.gate_type  = kSpecs[l].g;
        g.up_type    = kSpecs[l].u;
        g.down_type  = kSpecs[l].d;
        // gate & up: [K=2048, N=512]; down: [K=512, N=2048]
        g.gate_bytes = ggml_row_nbytes(g.gate_type, 2048) * 512ULL;
        g.up_bytes   = ggml_row_nbytes(g.up_type,   2048) * 512ULL;
        g.down_bytes = ggml_row_nbytes(g.down_type, 512)  * 2048ULL;
        out.push_back(g);
    }
    return out;
}

void ExpertPlacementPlanner::set_coupled_kv_eviction_callback(CoupledKvEvictionCallback cb,
                                                              bool always_couple_1to1) {
    kv_evict_cb_        = std::move(cb);
    always_couple_1to1_ = always_couple_1to1;
}

void ExpertPlacementPlanner::record_layer_hits(uint32_t layer_idx, const int32_t* top_ids,
                                               uint32_t k_used, float ema_decay) {
    if (layer_idx >= layers_.size() || !top_ids) return;
    const size_t base = static_cast<size_t>(layer_idx) * n_experts_per_layer_;
    const float alpha = 1.0f - ema_decay;
    for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
        ema_freq_[base + e] *= ema_decay;
    }
    for (uint32_t r = 0; r < k_used; ++r) {
        const int32_t eid = top_ids[r];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts_per_layer_) {
            ema_freq_[base + static_cast<size_t>(eid)] += alpha;
        }
    }
}

void ExpertPlacementPlanner::set_expert_frequency(uint32_t layer_idx, uint32_t expert_id, float freq) {
    if (layer_idx >= layers_.size() || expert_id >= n_experts_per_layer_) return;
    ema_freq_[flat_idx(layer_idx, expert_id)] = std::max(0.0f, freq);
}

bool ExpertPlacementPlanner::load_freq_prior(const std::string& path, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "Failed to open expert frequency prior file: " + path;
        return false;
    }
    struct PriorHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t n_layers;
        uint32_t n_experts;
    } hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != 0x50453451u || hdr.version != 1u) {
        err = "Invalid expert frequency prior header in: " + path;
        return false;
    }
    if (hdr.n_layers != layers_.size() || hdr.n_experts != n_experts_per_layer_) {
        err = "Expert frequency prior dimensions mismatch";
        return false;
    }
    std::vector<float> tmp(ema_freq_.size());
    ifs.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(float)));
    if (!ifs) {
        err = "Truncated expert frequency prior payload in: " + path;
        return false;
    }
    for (float& v : tmp) {
        if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
    }
    ema_freq_ = std::move(tmp);
    return true;
}

bool ExpertPlacementPlanner::save_freq_prior(const std::string& path, std::string& err) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "Failed to create expert frequency prior file: " + path;
        return false;
    }
    struct PriorHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t n_layers;
        uint32_t n_experts;
    } hdr{0x50453451u, 1u, static_cast<uint32_t>(layers_.size()), n_experts_per_layer_};
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(ema_freq_.data()),
              static_cast<std::streamsize>(ema_freq_.size() * sizeof(float)));
    if (!ofs) {
        err = "Failed writing expert frequency prior file: " + path;
        return false;
    }
    return true;
}

double ExpertPlacementPlanner::residency_score(uint32_t layer_idx, uint32_t expert_id) const noexcept {
    if (layer_idx >= layers_.size() || expert_id >= n_experts_per_layer_) return 0.0;
    const uint64_t bytes = layers_[layer_idx].triple_bytes();
    if (bytes == 0) return 0.0;
    const double freq = static_cast<double>(ema_freq_[flat_idx(layer_idx, expert_id)]) + 1e-6;
    return freq / static_cast<double>(bytes);
}

ExpertTier ExpertPlacementPlanner::location(uint32_t layer_idx, uint32_t expert_id) const noexcept {
    if (layer_idx >= layers_.size() || expert_id >= n_experts_per_layer_) return ExpertTier::RAM_COLD;
    return tier_[flat_idx(layer_idx, expert_id)];
}

float ExpertPlacementPlanner::frequency(uint32_t layer_idx, uint32_t expert_id) const noexcept {
    if (layer_idx >= layers_.size() || expert_id >= n_experts_per_layer_) return 0.0f;
    return ema_freq_[flat_idx(layer_idx, expert_id)];
}

uint32_t ExpertPlacementPlanner::hot_count_in_layer(uint32_t layer_idx) const noexcept {
    if (layer_idx >= layers_.size()) return 0;
    const size_t base = static_cast<size_t>(layer_idx) * n_experts_per_layer_;
    uint32_t cnt = 0;
    for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
        if (tier_[base + e] == ExpertTier::VRAM_HOT) ++cnt;
    }
    return cnt;
}

bool ExpertPlacementPlanner::is_uniform_frequency() const noexcept {
    if (ema_freq_.empty()) return true;
    float min_f = ema_freq_[0];
    float max_f = ema_freq_[0];
    for (float f : ema_freq_) {
        if (f < min_f) min_f = f;
        if (f > max_f) max_f = f;
    }
    return max_f <= (min_f * 1.05f + 1e-6f);
}

PlacementSummary ExpertPlacementPlanner::plan_initial(const PlacementBudget& budget) {
    // Hard floor >= 768 MiB VRAM safety reserve (Spec §3.1 / Red-Team Gate 5)
    const uint64_t min_vram_res = std::max<uint64_t>(budget.vram_safety_reserve_bytes, 768ULL << 20);
    const uint64_t vram_safe_total = std::min(
        budget.vram_budget_cap_bytes,
        sat_sub(budget.live_free_vram_bytes, min_vram_res));
    const uint64_t hot_vram_budget = sat_sub(vram_safe_total, budget.fixed_vram_bytes);
    last_hot_vram_budget_ = hot_vram_budget;
    last_strategy_        = budget.strategy;

    const uint64_t ram_ceiling = std::min(
        budget.ram_budget_cap_bytes,
        sat_sub(budget.live_avail_ram_bytes, budget.ram_safety_reserve_bytes));

    // Reset all experts to RAM_COLD & Q4PACK_SOA (strict disjoint partition invariant!)
    std::fill(tier_.begin(), tier_.end(), ExpertTier::RAM_COLD);
    std::fill(cold_format_.begin(), cold_format_.end(), ColdStorageFormat::Q4PACK_SOA);

    const uint32_t nl = static_cast<uint32_t>(layers_.size());
    if (nl == 0 || n_experts_per_layer_ == 0 || hot_vram_budget == 0) {
        return summary(budget.fixed_ram_bytes, ram_ceiling);
    }

    const uint32_t cap_per_layer = (budget.max_hot_per_layer > 0)
                                       ? std::min(budget.max_hot_per_layer, n_experts_per_layer_)
                                       : n_experts_per_layer_;

    const bool use_balanced =
        (budget.strategy == PlacementStrategy::BALANCED_PER_LAYER) ||
        (budget.strategy == PlacementStrategy::AUTO_BALANCED_OR_FREQ && is_uniform_frequency());

    if (use_balanced) {
        // Wall D Fix: distribute hot VRAM evenly across ALL layers (~50-96 hot/layer) so EVERY layer
        // overlaps GPU hot + CPU cold simultaneously (max(T_gpu, T_cpu) instead of T_gpu + T_cpu)!
        // Within each layer, pick highest-frequency experts first; across layers, visit smallest
        // triple_bytes first so the final partial round maximizes hot count on compact layers.
        std::vector<std::vector<uint32_t>> layer_order_exps(nl);
        for (uint32_t l = 0; l < nl; ++l) {
            auto& vec = layer_order_exps[l];
            vec.resize(n_experts_per_layer_);
            std::iota(vec.begin(), vec.end(), 0u);
            std::sort(vec.begin(), vec.end(), [&](uint32_t a, uint32_t b) {
                const float fa = ema_freq_[flat_idx(l, a)];
                const float fb = ema_freq_[flat_idx(l, b)];
                if (std::abs(fa - fb) > 1e-12f) return fa > fb;
                return a < b;
            });
        }

        std::vector<uint32_t> layer_seq(nl);
        std::iota(layer_seq.begin(), layer_seq.end(), 0u);
        std::sort(layer_seq.begin(), layer_seq.end(), [&](uint32_t a, uint32_t b) {
            const uint64_t ba = layers_[a].triple_bytes();
            const uint64_t bb = layers_[b].triple_bytes();
            if (ba != bb) return ba < bb;
            return a < b;
        });

        uint64_t used_vram = 0;
        for (uint32_t round = 0; round < cap_per_layer; ++round) {
            bool round_complete = true;
            for (uint32_t l : layer_seq) {
                const uint64_t b = layers_[l].triple_bytes();
                if (b == 0) continue;
                if (used_vram + b <= hot_vram_budget) {
                    tier_[flat_idx(l, layer_order_exps[l][round])] = ExpertTier::VRAM_HOT;
                    used_vram += b;
                } else {
                    // layer_seq is sorted ascending by triple_bytes, so no larger layer fits either;
                    // stop after this partial round to guarantee max_hot - min_hot <= 1 across all layers!
                    round_complete = false;
                    break;
                }
            }
            if (!round_complete) break;
        }
        return summary(budget.fixed_ram_bytes, ram_ceiling);
    }

    // Calibrated global greedy freq/bytes placement (respecting optional max_hot_per_layer cap)
    struct Candidate {
        double   score;
        uint64_t bytes;
        uint32_t layer;
        uint32_t expert;
    };
    std::vector<Candidate> cands;
    cands.reserve(static_cast<size_t>(nl) * n_experts_per_layer_);
    for (uint32_t l = 0; l < nl; ++l) {
        const uint64_t b = layers_[l].triple_bytes();
        for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
            cands.push_back({residency_score(l, e), b, l, e});
        }
    }

    // Deterministic descending order by (hit_freq / expert_bytes), tie-breaking smaller bytes -> earlier layer -> lower id
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        if (std::abs(a.score - b.score) > 1e-18) return a.score > b.score;
        if (a.bytes != b.bytes) return a.bytes < b.bytes;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    std::vector<uint32_t> layer_hot(nl, 0u);
    uint64_t used_vram = 0;
    for (const auto& c : cands) {
        if (c.bytes > 0 && layer_hot[c.layer] < cap_per_layer && used_vram + c.bytes <= hot_vram_budget) {
            tier_[flat_idx(c.layer, c.expert)] = ExpertTier::VRAM_HOT;
            used_vram += c.bytes;
            ++layer_hot[c.layer];
        }
    }

    return summary(budget.fixed_ram_bytes, ram_ceiling);
}

RebalanceResult ExpertPlacementPlanner::rebalance_on_vram_shrink(
    uint64_t new_hot_vram_budget_bytes,
    uint64_t current_total_ram_bytes,
    uint64_t ram_ceiling_bytes) {
    RebalanceResult res{};
    last_hot_vram_budget_ = new_hot_vram_budget_bytes;

    struct HotEntry {
        double   score;
        uint64_t bytes;
        uint32_t layer;
        uint32_t expert;
    };

    uint64_t cur_hot_bytes = 0;
    const uint32_t nl = static_cast<uint32_t>(layers_.size());
    std::vector<std::vector<HotEntry>> per_layer_hot(nl);
    std::vector<HotEntry> hot_list;
    for (uint32_t l = 0; l < nl; ++l) {
        const uint64_t b = layers_[l].triple_bytes();
        for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
            if (tier_[flat_idx(l, e)] == ExpertTier::VRAM_HOT) {
                HotEntry he{residency_score(l, e), b, l, e};
                per_layer_hot[l].push_back(he);
                hot_list.push_back(he);
                cur_hot_bytes += b;
            }
        }
    }

    if (cur_hot_bytes <= new_hot_vram_budget_bytes) {
        res.ram_ceiling_preserved = (current_total_ram_bytes <= ram_ceiling_bytes);
        return res;
    }

    const bool use_balanced =
        (last_strategy_ == PlacementStrategy::BALANCED_PER_LAYER) ||
        (last_strategy_ == PlacementStrategy::AUTO_BALANCED_OR_FREQ && is_uniform_frequency());

    std::vector<HotEntry> to_demote;
    uint64_t projected_hot = cur_hot_bytes;
    uint64_t total_demote_bytes = 0;

    if (use_balanced) {
        // Balanced demotion: preserve per-layer overlap across ALL 40 layers even after gaming VRAM shrink!
        // Within each layer sort ascending by score (lowest-freq / highest-id evicted first).
        std::vector<size_t> cursors(nl, 0);
        for (uint32_t l = 0; l < nl; ++l) {
            std::sort(per_layer_hot[l].begin(), per_layer_hot[l].end(), [](const HotEntry& a, const HotEntry& b) {
                if (std::abs(a.score - b.score) > 1e-18) return a.score < b.score;
                return a.expert > b.expert;
            });
        }
        while (projected_hot > new_hot_vram_budget_bytes) {
            // Choose layer with highest remaining hot count (tie-break largest triple_bytes -> deepest layer)
            uint32_t best_l = nl;
            size_t   best_rem = 0;
            uint64_t best_bytes = 0;
            for (uint32_t l = 0; l < nl; ++l) {
                const size_t rem = per_layer_hot[l].size() - cursors[l];
                if (rem == 0) continue;
                const uint64_t lb = layers_[l].triple_bytes();
                if (best_l == nl || rem > best_rem ||
                    (rem == best_rem && (lb > best_bytes || (lb == best_bytes && l > best_l)))) {
                    best_l     = l;
                    best_rem   = rem;
                    best_bytes = lb;
                }
            }
            if (best_l == nl) break;
            const HotEntry& h = per_layer_hot[best_l][cursors[best_l]++];
            to_demote.push_back(h);
            projected_hot      -= h.bytes;
            total_demote_bytes += h.bytes;
        }
    } else {
        // Demote LOWEST residency_score (hit_freq / expert_bytes) first!
        // Tie-break: larger bytes first (frees more VRAM per eviction), then deeper layer, then higher expert_id.
        std::sort(hot_list.begin(), hot_list.end(), [](const HotEntry& a, const HotEntry& b) {
            if (std::abs(a.score - b.score) > 1e-18) return a.score < b.score;
            if (a.bytes != b.bytes) return a.bytes > b.bytes;
            if (a.layer != b.layer) return a.layer > b.layer;
            return a.expert > b.expert;
        });
        for (const auto& h : hot_list) {
            if (projected_hot <= new_hot_vram_budget_bytes) break;
            to_demote.push_back(h);
            projected_hot      -= h.bytes;
            total_demote_bytes += h.bytes;
        }
    }

    // Red-Team #42 Guardrail #2: Coupled Eviction Callback BEFORE moving hot experts to RAM!
    uint64_t kv_req = 0;
    if (always_couple_1to1_) {
        kv_req = total_demote_bytes;
    } else if (current_total_ram_bytes + total_demote_bytes > ram_ceiling_bytes) {
        kv_req = (current_total_ram_bytes + total_demote_bytes) - ram_ceiling_bytes;
    }

    uint64_t kv_freed = 0;
    if (kv_req > 0 && kv_evict_cb_) {
        kv_freed = kv_evict_cb_(kv_req);
    }

    res.kv_eviction_requested_bytes = kv_req;
    res.kv_eviction_freed_bytes     = kv_freed;

    // Commit zero-duplication state transitions (VRAM_HOT -> RAM_COLD; keep Q4PACK_SOA until re-planned)
    for (const auto& h : to_demote) {
        const size_t idx = flat_idx(h.layer, h.expert);
        tier_[idx]        = ExpertTier::RAM_COLD;
        cold_format_[idx] = ColdStorageFormat::Q4PACK_SOA;
        res.migrations.push_back({h.layer, h.expert, ExpertTier::VRAM_HOT, ExpertTier::RAM_COLD, h.bytes});
        res.vram_freed_bytes += h.bytes;
        res.ram_added_bytes  += h.bytes;
        ++res.experts_demoted;
    }

    const uint64_t ram_after = (current_total_ram_bytes + res.ram_added_bytes > kv_freed)
                                   ? (current_total_ram_bytes + res.ram_added_bytes - kv_freed)
                                   : 0ULL;
    res.ram_ceiling_preserved = (ram_after <= ram_ceiling_bytes);
    return res;
}

PlacementSummary ExpertPlacementPlanner::summary(uint64_t fixed_ram_bytes,
                                                 uint64_t ram_ceiling_bytes) const noexcept {
    PlacementSummary s{};
    const uint32_t nl = static_cast<uint32_t>(layers_.size());
    s.total_experts             = nl * n_experts_per_layer_;
    s.total_routed_bytes        = total_routed_bytes_;
    s.effective_hot_vram_budget = last_hot_vram_budget_;
    s.effective_ram_ceiling     = ram_ceiling_bytes;
    s.duplicate_bytes           = 0; // Enforced structurally by single disjoint ExpertTier enum!

    for (uint32_t l = 0; l < nl; ++l) {
        const uint64_t b = layers_[l].triple_bytes();
        for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
            if (tier_[flat_idx(l, e)] == ExpertTier::VRAM_HOT) {
                ++s.n_vram_hot;
                s.vram_hot_bytes += b;
            } else {
                ++s.n_ram_cold;
                s.ram_cold_bytes += b;
            }
        }
    }

    s.projected_total_ram_bytes = fixed_ram_bytes + s.ram_cold_bytes;
    s.fits_ram_ceiling          = (s.projected_total_ram_bytes <= ram_ceiling_bytes);
    return s;
}

bool ExpertPlacementPlanner::verify_zero_duplication_invariants(std::string* diag) const {
    const auto s = summary();
    if (s.n_vram_hot + s.n_ram_cold != s.total_experts) {
        if (diag) *diag = "Expert count mismatch: n_vram_hot + n_ram_cold != total_experts";
        return false;
    }
    if (s.vram_hot_bytes + s.ram_cold_bytes != s.total_routed_bytes) {
        if (diag) *diag = "Byte conservation violation: vram_hot_bytes + ram_cold_bytes != total_routed_bytes";
        return false;
    }
    if (s.duplicate_bytes != 0) {
        if (diag) *diag = "Duplicate bytes non-zero";
        return false;
    }
    return true;
}

// ===========================================================================
// 5b. Budget-Capped NCL-4 Cold Conversion & Dynamic Equal-Size Promotion
// ===========================================================================

ColdStorageFormat ExpertPlacementPlanner::cold_storage_format(uint32_t layer_idx, uint32_t expert_id) const noexcept {
    if (layer_idx >= layers_.size() || expert_id >= n_experts_per_layer_) return ColdStorageFormat::Q4PACK_SOA;
    const size_t idx = flat_idx(layer_idx, expert_id);
    if (tier_[idx] == ExpertTier::VRAM_HOT) return ColdStorageFormat::Q4PACK_SOA;
    return cold_format_[idx];
}

Ncl4BudgetSummary ExpertPlacementPlanner::ncl4_summary(uint64_t fixed_ram_bytes,
                                                       uint64_t ram_ceiling_bytes,
                                                       uint64_t ncl4_ram_cap_bytes) const noexcept {
    Ncl4BudgetSummary s{};
    s.effective_ncl4_ram_cap = std::min(ncl4_ram_cap_bytes, ram_ceiling_bytes);
    const uint32_t nl = static_cast<uint32_t>(layers_.size());
    for (uint32_t l = 0; l < nl; ++l) {
        const uint64_t base_b  = layers_[l].triple_bytes();
        const uint64_t delta_b = layers_[l].ncl4_delta_bytes();
        const bool is_iq3      = layers_[l].is_pure_iq3_layer();
        for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
            const size_t idx = flat_idx(l, e);
            if (tier_[idx] != ExpertTier::RAM_COLD) continue;
            ++s.total_ram_cold;
            s.ram_cold_q4pack_base_bytes += base_b;
            if (is_iq3) ++s.n_iq3_cold_total;
            else        ++s.n_iq2_cold_total;
            if (cold_format_[idx] == ColdStorageFormat::NCL4_COMPACT) {
                ++s.n_ncl4_experts;
                s.ncl4_extra_ram_bytes += delta_b;
                if (is_iq3) ++s.n_iq3_ncl4;
                else        ++s.n_iq2_ncl4;
            } else {
                ++s.n_q4pack_cold_experts;
            }
        }
    }
    s.total_cold_ram_bytes      = s.ram_cold_q4pack_base_bytes + s.ncl4_extra_ram_bytes;
    s.projected_total_ram_bytes = fixed_ram_bytes + s.total_cold_ram_bytes;
    s.within_ram_cap            = (s.projected_total_ram_bytes <= s.effective_ncl4_ram_cap);
    return s;
}

Ncl4BudgetSummary ExpertPlacementPlanner::plan_ncl4_cold_storage(uint64_t fixed_ram_bytes,
                                                                 uint64_t ram_ceiling_bytes,
                                                                 uint64_t ncl4_ram_cap_bytes) {
    std::fill(cold_format_.begin(), cold_format_.end(), ColdStorageFormat::Q4PACK_SOA);
    const uint64_t eff_cap = std::min(ncl4_ram_cap_bytes, ram_ceiling_bytes);
    const uint32_t nl = static_cast<uint32_t>(layers_.size());
    if (nl == 0 || n_experts_per_layer_ == 0) {
        return ncl4_summary(fixed_ram_bytes, ram_ceiling_bytes, ncl4_ram_cap_bytes);
    }

    uint64_t base_cold_bytes = 0;
    struct Ncl4Cand {
        int      tier_prio; // 0 = pure IQ3 (IQ3_S/IQ3_XXS), 1 = mixed IQ3+IQ2, 2 = pure IQ2/IQ1_M
        double   gain_per_byte;
        uint64_t delta_bytes;
        uint32_t layer;
        uint32_t expert;
    };
    std::vector<Ncl4Cand> cands;
    cands.reserve(static_cast<size_t>(nl) * n_experts_per_layer_);

    auto is_iq3 = [](GGMLType t) noexcept { return t == GGMLType::IQ3_S || t == GGMLType::IQ3_XXS; };
    for (uint32_t l = 0; l < nl; ++l) {
        const auto& lg = layers_[l];
        const uint64_t base_b  = lg.triple_bytes();
        const uint64_t delta_b = lg.ncl4_delta_bytes();
        const bool can_ncl4 = cpu_avx2::ncl4_supported_type(lg.gate_type) &&
                              cpu_avx2::ncl4_supported_type(lg.up_type) &&
                              cpu_avx2::ncl4_supported_type(lg.down_type);
        const bool pure_iq3 = lg.is_pure_iq3_layer();
        const bool any_iq3  = is_iq3(lg.gate_type) || is_iq3(lg.up_type) || is_iq3(lg.down_type);
        const int  prio     = pure_iq3 ? 0 : (any_iq3 ? 1 : 2);

        for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
            const size_t idx = flat_idx(l, e);
            if (tier_[idx] != ExpertTier::RAM_COLD) continue;
            base_cold_bytes += base_b;
            if (!can_ncl4) continue;
            const double freq = static_cast<double>(ema_freq_[idx]) + 1e-6;
            const double gpb  = freq / static_cast<double>(std::max<uint64_t>(delta_b, 1ULL));
            cands.push_back({prio, gpb, delta_b, l, e});
        }
    }

    uint64_t cur_total_ram = fixed_ram_bytes + base_cold_bytes;
    if (cur_total_ram < eff_cap) {
        std::sort(cands.begin(), cands.end(), [](const Ncl4Cand& a, const Ncl4Cand& b) {
            if (a.tier_prio != b.tier_prio) return a.tier_prio < b.tier_prio;
            if (std::abs(a.gain_per_byte - b.gain_per_byte) > 1e-18) return a.gain_per_byte > b.gain_per_byte;
            if (a.delta_bytes != b.delta_bytes) return a.delta_bytes < b.delta_bytes;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });
        for (const auto& c : cands) {
            if (cur_total_ram + c.delta_bytes <= eff_cap) {
                cold_format_[flat_idx(c.layer, c.expert)] = ColdStorageFormat::NCL4_COMPACT;
                cur_total_ram += c.delta_bytes;
            }
        }
    }
    return ncl4_summary(fixed_ram_bytes, ram_ceiling_bytes, ncl4_ram_cap_bytes);
}

void ExpertPlacementPlanner::reset_session_tracker() noexcept {
    std::fill(session_score_.begin(), session_score_.end(), 0.0f);
    std::fill(last_hit_token_.begin(), last_hit_token_.end(), 0ULL);
    std::fill(pinned_until_token_.begin(), pinned_until_token_.end(), 0ULL);
    session_token_step_ = 0ULL;
}

void ExpertPlacementPlanner::record_session_layer_hits(uint32_t layer_idx, const int32_t* top_ids, uint32_t k_used) {
    if (layer_idx >= layers_.size() || !top_ids) return;
    const size_t base = static_cast<size_t>(layer_idx) * n_experts_per_layer_;
    const float decay = std::clamp(dyn_cfg_.ema_decay, 0.5f, 0.9999f);
    for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
        session_score_[base + e] *= decay;
    }
    const uint64_t step = (session_token_step_ > 0) ? session_token_step_ : 1ULL;
    for (uint32_t r = 0; r < k_used; ++r) {
        const int32_t eid = top_ids[r];
        if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts_per_layer_) {
            const size_t idx = base + static_cast<size_t>(eid);
            session_score_[idx] += 1.0f;
            last_hit_token_[idx] = step;
        }
    }
}

float ExpertPlacementPlanner::session_score(uint32_t layer_idx, uint32_t expert_id) const noexcept {
    if (layer_idx >= layers_.size() || expert_id >= n_experts_per_layer_) return 0.0f;
    return session_score_[flat_idx(layer_idx, expert_id)];
}

std::vector<DynamicSwapProposal> ExpertPlacementPlanner::propose_dynamic_swaps(uint32_t max_swaps_per_tok) const {
    std::vector<DynamicSwapProposal> out;
    const uint32_t nl = static_cast<uint32_t>(layers_.size());
    const uint32_t limit = (max_swaps_per_tok > 0) ? max_swaps_per_tok : dyn_cfg_.max_swaps_per_token;
    if (nl == 0 || n_experts_per_layer_ == 0 || limit == 0) return out;

    auto layer_eligible = [&](uint32_t l) noexcept -> bool {
        if (!dyn_cfg_.pure_iq3_s_only) return true;
        return layers_[l].is_pure_iq3_s_layer();
    };

    auto equal_slot_geometry = [&](uint32_t l1, uint32_t l2) noexcept -> bool {
        if (l1 == l2) return true;
        const auto& a = layers_[l1];
        const auto& b = layers_[l2];
        return a.gate_bytes == b.gate_bytes && a.up_bytes == b.up_bytes && a.down_bytes == b.down_bytes &&
               cpu_avx2::ncl4_matrix_bytes(a.gate_type, HET_N_EMBD, HET_N_FF_EXP) ==
                   cpu_avx2::ncl4_matrix_bytes(b.gate_type, HET_N_EMBD, HET_N_FF_EXP) &&
               cpu_avx2::ncl4_matrix_bytes(a.up_type, HET_N_EMBD, HET_N_FF_EXP) ==
                   cpu_avx2::ncl4_matrix_bytes(b.up_type, HET_N_EMBD, HET_N_FF_EXP) &&
               cpu_avx2::ncl4_matrix_bytes(a.down_type, HET_N_FF_EXP, HET_N_EMBD) ==
                   cpu_avx2::ncl4_matrix_bytes(b.down_type, HET_N_FF_EXP, HET_N_EMBD);
    };

    auto make_proposal = [&](uint32_t pl, uint32_t pe, float psc,
                             uint32_t el, uint32_t ee, float esc) noexcept -> DynamicSwapProposal {
        const size_t p_idx = flat_idx(pl, pe);
        const ColdStorageFormat fmt = cold_format_[p_idx];
        const uint64_t vb = layers_[pl].triple_bytes();
        const uint64_t nb = layers_[pl].ncl4_triple_bytes();
        DynamicSwapProposal p{};
        p.promote_layer     = pl;
        p.promote_expert_id = pe;
        p.evict_layer       = el;
        p.evict_expert_id   = ee;
        p.vram_bytes        = vb;
        p.ram_ncl4_bytes    = nb;
        p.slot_cold_format  = fmt;
        p.ram_slot_bytes    = (fmt == ColdStorageFormat::NCL4_COMPACT) ? nb : vb;
        p.promote_score     = psc;
        p.evict_score       = esc;
        p.gain_ratio        = static_cast<double>(psc) / std::max<double>(esc, 1e-4);
        return p;
    };

    if (dyn_cfg_.allow_cross_layer) {
        // Group eligible layers by exact per-projection (gate/up/down VRAM & NCL-4) byte equivalence class!
        // Ensures 0 B fragmentation & 0 B VRAM/RAM drift even when pairing across different layers.
        std::vector<uint8_t> visited(nl, 0u);
        std::vector<DynamicSwapProposal> all_cands;
        for (uint32_t l0 = 0; l0 < nl; ++l0) {
            if (visited[l0] || !layer_eligible(l0)) continue;
            struct Entry { uint32_t l; uint32_t e; float sc; uint64_t last_tok; };
            std::vector<Entry> hot_cands, cold_cands;
            for (uint32_t l = l0; l < nl; ++l) {
                if (visited[l] || !layer_eligible(l) || !equal_slot_geometry(l0, l)) continue;
                visited[l] = 1u;
                for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
                    const size_t idx = flat_idx(l, e);
                    if (tier_[idx] == ExpertTier::RAM_COLD) {
                        if (session_score_[idx] >= dyn_cfg_.min_promote_score) {
                            cold_cands.push_back({l, e, session_score_[idx], last_hit_token_[idx]});
                        }
                    } else {
                        if (session_token_step_ >= pinned_until_token_[idx]) {
                            hot_cands.push_back({l, e, session_score_[idx], last_hit_token_[idx]});
                        }
                    }
                }
            }
            std::sort(cold_cands.begin(), cold_cands.end(), [](const Entry& a, const Entry& b) {
                if (std::abs(a.sc - b.sc) > 1e-6f) return a.sc > b.sc;
                if (a.last_tok != b.last_tok) return a.last_tok > b.last_tok;
                if (a.l != b.l) return a.l < b.l;
                return a.e < b.e;
            });
            std::sort(hot_cands.begin(), hot_cands.end(), [](const Entry& a, const Entry& b) {
                if (std::abs(a.sc - b.sc) > 1e-6f) return a.sc < b.sc;
                if (a.last_tok != b.last_tok) return a.last_tok < b.last_tok;
                if (a.l != b.l) return a.l > b.l;
                return a.e > b.e;
            });
            const size_t n_pairs = std::min<size_t>({limit, cold_cands.size(), hot_cands.size()});
            for (size_t i = 0; i < n_pairs; ++i) {
                const auto& pc = cold_cands[i];
                const auto& ev = hot_cands[i];
                const bool passes_hyst = (ev.sc < 1e-4f) ? (pc.sc >= dyn_cfg_.min_promote_score)
                                                         : (pc.sc > dyn_cfg_.hysteresis_ratio * ev.sc);
                if (!passes_hyst) break;
                all_cands.push_back(make_proposal(pc.l, pc.e, pc.sc, ev.l, ev.e, ev.sc));
            }
        }
        std::sort(all_cands.begin(), all_cands.end(), [](const DynamicSwapProposal& a, const DynamicSwapProposal& b) {
            const float da = a.promote_score - a.evict_score;
            const float db = b.promote_score - b.evict_score;
            if (std::abs(da - db) > 1e-6f) return da > db;
            if (a.ram_slot_bytes != b.ram_slot_bytes) return a.ram_slot_bytes > b.ram_slot_bytes;
            if (a.promote_layer != b.promote_layer) return a.promote_layer < b.promote_layer;
            return a.promote_expert_id < b.promote_expert_id;
        });
        if (all_cands.size() > limit) all_cands.resize(limit);
        return all_cands;
    }

    // Default: same-layer equal-size pairing across ALL eligible layers (default: all 40 layers 0..39!).
    // Within any layer L, all 256 experts share the exact same 3D tensor quant types -> 100% equal VRAM &
    // RAM slot bytes, 0 B fragmentation, 0 B VRAM/RAM drift!
    std::vector<DynamicSwapProposal> cands;
    cands.reserve(nl);
    for (uint32_t l = 0; l < nl; ++l) {
        if (!layer_eligible(l)) continue;
        uint32_t best_cold = n_experts_per_layer_;
        float    best_cold_sc = -1.0f;
        uint64_t best_cold_tok = 0;

        uint32_t worst_hot = n_experts_per_layer_;
        float    worst_hot_sc = 1e30f;
        uint64_t worst_hot_tok = UINT64_MAX;

        for (uint32_t e = 0; e < n_experts_per_layer_; ++e) {
            const size_t idx = flat_idx(l, e);
            const float sc = session_score_[idx];
            const uint64_t lt = last_hit_token_[idx];
            if (tier_[idx] == ExpertTier::RAM_COLD) {
                if (sc >= dyn_cfg_.min_promote_score &&
                    (best_cold == n_experts_per_layer_ || sc > best_cold_sc + 1e-6f ||
                     (std::abs(sc - best_cold_sc) <= 1e-6f && lt > best_cold_tok))) {
                    best_cold     = e;
                    best_cold_sc  = sc;
                    best_cold_tok = lt;
                }
            } else {
                if (session_token_step_ < pinned_until_token_[idx]) continue;
                if (worst_hot == n_experts_per_layer_ || sc < worst_hot_sc - 1e-6f ||
                    (std::abs(sc - worst_hot_sc) <= 1e-6f && (lt < worst_hot_tok || (lt == worst_hot_tok && e > worst_hot)))) {
                    worst_hot     = e;
                    worst_hot_sc  = sc;
                    worst_hot_tok = lt;
                }
            }
        }
        if (best_cold == n_experts_per_layer_ || worst_hot == n_experts_per_layer_) continue;
        const bool passes_hyst = (worst_hot_sc < 1e-4f) ? (best_cold_sc >= dyn_cfg_.min_promote_score)
                                                        : (best_cold_sc > dyn_cfg_.hysteresis_ratio * worst_hot_sc);
        if (!passes_hyst) continue;

        cands.push_back(make_proposal(l, best_cold, best_cold_sc, l, worst_hot, worst_hot_sc));
    }

    std::sort(cands.begin(), cands.end(), [](const DynamicSwapProposal& a, const DynamicSwapProposal& b) {
        const float da = a.promote_score - a.evict_score;
        const float db = b.promote_score - b.evict_score;
        if (std::abs(da - db) > 1e-6f) return da > db;
        if (a.ram_slot_bytes != b.ram_slot_bytes) return a.ram_slot_bytes > b.ram_slot_bytes;
        if (a.promote_layer != b.promote_layer) return a.promote_layer < b.promote_layer;
        return a.promote_expert_id < b.promote_expert_id;
    });
    if (cands.size() > limit) cands.resize(limit);
    return cands;
}

bool ExpertPlacementPlanner::commit_dynamic_swap(const DynamicSwapProposal& swap) {
    if (swap.promote_layer >= layers_.size() || swap.evict_layer >= layers_.size() ||
        swap.promote_expert_id >= n_experts_per_layer_ || swap.evict_expert_id >= n_experts_per_layer_) {
        return false;
    }
    const size_t p_idx = flat_idx(swap.promote_layer, swap.promote_expert_id);
    const size_t e_idx = flat_idx(swap.evict_layer,   swap.evict_expert_id);
    if (p_idx == e_idx) return false;
    if (tier_[p_idx] != ExpertTier::RAM_COLD || tier_[e_idx] != ExpertTier::VRAM_HOT) return false;

    const auto& pa = layers_[swap.promote_layer];
    const auto& ea = layers_[swap.evict_layer];
    if (swap.promote_layer != swap.evict_layer) {
        if (pa.gate_bytes != ea.gate_bytes || pa.up_bytes != ea.up_bytes || pa.down_bytes != ea.down_bytes ||
            cpu_avx2::ncl4_matrix_bytes(pa.gate_type, HET_N_EMBD, HET_N_FF_EXP) !=
                cpu_avx2::ncl4_matrix_bytes(ea.gate_type, HET_N_EMBD, HET_N_FF_EXP) ||
            cpu_avx2::ncl4_matrix_bytes(pa.up_type, HET_N_EMBD, HET_N_FF_EXP) !=
                cpu_avx2::ncl4_matrix_bytes(ea.up_type, HET_N_EMBD, HET_N_FF_EXP) ||
            cpu_avx2::ncl4_matrix_bytes(pa.down_type, HET_N_FF_EXP, HET_N_EMBD) !=
                cpu_avx2::ncl4_matrix_bytes(ea.down_type, HET_N_FF_EXP, HET_N_EMBD)) {
            return false;
        }
    }

    const ColdStorageFormat inherited_ram_fmt = cold_format_[p_idx];
    tier_[p_idx]               = ExpertTier::VRAM_HOT;
    tier_[e_idx]               = ExpertTier::RAM_COLD;
    cold_format_[p_idx]        = ColdStorageFormat::Q4PACK_SOA;
    cold_format_[e_idx]        = inherited_ram_fmt;
    pinned_until_token_[p_idx] = session_token_step_ + static_cast<uint64_t>(dyn_cfg_.cooldown_tokens);
    return true;
}

} // namespace qwen4::het
