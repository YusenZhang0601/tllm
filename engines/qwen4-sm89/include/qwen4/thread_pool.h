#pragma once
// Lightweight zero-dependency C++20 persistent thread pool & async dispatcher.
// Eliminates Windows CreateThread thrashing (2000+ spawns/token -> 0 spawns/token) while
// preserving 100% bitwise-deterministic row/head-independent FP32 computation.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace qwen4 {

class PersistentThreadPool {
public:
    static PersistentThreadPool& instance() {
        static PersistentThreadPool pool;
        return pool;
    }

    ~PersistentThreadPool() {
        shutdown();
    }

    void ensure_workers(int n_threads) {
        if (n_threads <= 1) return;
        const int want_bg = n_threads - 1; // caller participates as worker 0
        std::lock_guard<std::mutex> lk(mu_);
        if (static_cast<int>(workers_.size()) >= want_bg) return;
        const int start_id = static_cast<int>(workers_.size()) + 1;
        for (int wid = start_id; wid <= want_bg; ++wid) {
            workers_.emplace_back([this, wid]() { worker_loop(wid); });
        }
    }

    // Blocking parallel_for over [0, total_items) using up to n_threads (including caller).
    // Safe against re-entrancy: if called from inside a worker thread, executes inline.
    template <typename Fn>
    void parallel_for(int64_t total_items, int n_threads, Fn&& fn) {
        if (total_items <= 0) return;
        if (n_threads <= 1 || total_items == 1 || tls_in_pool_) {
            fn(static_cast<int64_t>(0), total_items);
            return;
        }
        const int nt = static_cast<int>(std::min<int64_t>(n_threads, total_items));
        ensure_workers(nt);

        std::function<void(int)> job = [total_items, nt, &fn](int tid) {
            const int64_t chunk = (total_items + nt - 1) / nt;
            const int64_t r0 = static_cast<int64_t>(tid) * chunk;
            const int64_t r1 = std::min(total_items, r0 + chunk);
            if (r0 < r1) fn(r0, r1);
        };

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !busy_; });
        busy_      = true;
        active_nt_ = nt;
        cur_job_   = &job;
        remaining_.store(nt - 1, std::memory_order_release);
        ++gen_;
        lk.unlock();
        cv_work_.notify_all();

        tls_in_pool_ = true;
        job(0);
        tls_in_pool_ = false;

        int spin = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spin < 4000) {
                std::this_thread::yield();
            } else {
                std::unique_lock<std::mutex> dlk(mu_);
                cv_done_.wait(dlk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
                break;
            }
        }

        lk.lock();
        cur_job_ = nullptr;
        busy_    = false;
        lk.unlock();
        cv_done_.notify_all();
    }

private:
    PersistentThreadPool() = default;

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }

    void worker_loop(int wid) {
        uint64_t seen_gen = 0;
        while (true) {
            std::function<void(int)>* job = nullptr;
            int nt = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || (busy_ && gen_ != seen_gen); });
                if (stop_) return;
                seen_gen = gen_;
                nt       = active_nt_;
                job      = cur_job_;
            }
            if (job && wid < nt) {
                tls_in_pool_ = true;
                (*job)(wid);
                tls_in_pool_ = false;
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_all();
                }
            }
        }
    }

    std::mutex                mu_;
    std::condition_variable   cv_work_;
    std::condition_variable   cv_done_;
    std::vector<std::thread>  workers_;
    std::function<void(int)>* cur_job_   = nullptr;
    uint64_t                  gen_       = 0;
    int                       active_nt_ = 0;
    bool                      busy_      = false;
    bool                      stop_      = false;
    std::atomic<int>          remaining_{0};

    static inline thread_local bool tls_in_pool_ = false;
};

// Single persistent background dispatcher thread used by MoE to overlap CPU cold experts
// (running on PersistentThreadPool) concurrently with GPU shared + hot experts on main thread.
class PersistentAsyncDispatcher {
public:
    static PersistentAsyncDispatcher& instance() {
        static PersistentAsyncDispatcher d;
        return d;
    }

    ~PersistentAsyncDispatcher() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_start_.notify_one();
        if (th_.joinable()) th_.join();
    }

    void launch(std::function<void()> fn) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!started_) {
            started_ = true;
            th_ = std::thread([this]() { loop(); });
        }
        cv_done_.wait(lk, [&]() { return !active_; });
        task_   = std::move(fn);
        active_ = true;
        lk.unlock();
        cv_start_.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !active_; });
    }

private:
    PersistentAsyncDispatcher() = default;

    void loop() {
        while (true) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || active_; });
                if (stop_ && !active_) return;
                fn = std::move(task_);
            }
            if (fn) fn();
            {
                std::lock_guard<std::mutex> lk(mu_);
                active_ = false;
            }
            cv_done_.notify_all();
        }
    }

    std::mutex              mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::thread             th_;
    std::function<void()>   task_;
    bool                    started_ = false;
    bool                    active_  = false;
    bool                    stop_    = false;
};

} // namespace qwen4
