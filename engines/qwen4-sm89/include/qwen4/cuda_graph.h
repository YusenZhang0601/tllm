#pragma once
// Phase 2 WP-B: Segmented Static CUDA Graph Capture, In-Place Param Update & Replay Manager.
// Built directly on CudaRuntime's zero-dependency dynamic nvcuda.dll Driver API wrapper.
// Compresses WDDM launch overhead from ~7.115 us/kernel to ~0.638 us/node (< 0.5 ms/tok total)
// across Tony's RTX 4060 Ada sm_89 while respecting QSA cold-KV & MoE doorbell boundaries.

#include "cuda_driver.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class GraphSegmentKind : uint8_t {
    ATTN_GDN          = 0, // GDN attention + HC + router/doorbell
    ATTN_QSA_PRE      = 1, // QSA HC pre-mix + Indexer score + Top-512 (before async cold KV fetch)
    ATTN_QSA_POST     = 2, // QSA Q/K/V + IMRoPE/QKNorm + Sparse GQA + attn_out + FFN pre-mix + router
    MOE_GPU           = 3, // Shared expert + static indirect hot experts + doorbell wait + fixed-order accum
    HEAD_SLICE        = 4, // Output HC mix + 2/4-slice output.weight Q6_K + argmax finalize
    GDN_COMMIT_REPLAY = 5, // Single-launch 30-layer Option A GDN + PLE commit replay
    SUPER_SEGMENT     = 6, // Merged multi-layer GDN+MoE super-segment between QSA boundaries (11 launches/tok!)
    CUSTOM            = 7,
};

struct GraphSegmentKey {
    GraphSegmentKind kind           = GraphSegmentKind::CUSTOM;
    int32_t          layer_or_slice = 0; // layer index (0..40), slice index (0..3), or super-segment ID
    int32_t          batch_m        = 1; // 1..4 (decode M=1, MTP verify M=2..4, or 2-way concurrency)
    uint32_t         variant        = 0; // optional mode tag (e.g. 0=normal write_state, 1=Option A verify, 2=logits dump)

    bool operator==(const GraphSegmentKey& o) const noexcept {
        return kind == o.kind && layer_or_slice == o.layer_or_slice &&
               batch_m == o.batch_m && variant == o.variant;
    }
};

struct GraphSegmentKeyHash {
    size_t operator()(const GraphSegmentKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.kind);
        h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.layer_or_slice));
        h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.batch_m));
        h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(k.variant);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct GraphBankStats {
    uint64_t active_segments     = 0;
    uint64_t total_graph_nodes   = 0;
    uint64_t total_kernel_nodes  = 0;
    uint64_t total_captures      = 0;
    uint64_t total_launches      = 0;
    uint64_t total_param_updates = 0;
    uint64_t total_invalidations = 0;
};

// One captured & instantiated static CUDA Graph segment with O(1) in-place kernel parameter patching.
class CudaGraphSegment {
public:
    CudaGraphSegment() = default;
    ~CudaGraphSegment();

    CudaGraphSegment(const CudaGraphSegment&) = delete;
    CudaGraphSegment& operator=(const CudaGraphSegment&) = delete;

    CudaGraphSegment(CudaGraphSegment&& other) noexcept;
    CudaGraphSegment& operator=(CudaGraphSegment&& other) noexcept;

    // Capture stream operations emitted by `record_fn()` and instantiate an executable CUDA Graph.
    // Safely unwinds stream capture mode if `record_fn()` fails.
    bool capture(CudaRuntime& rt,
                 const std::string& debug_name,
                 const std::function<bool()>& record_fn,
                 std::string& err,
                 CUstream_t stream = nullptr,
                 uint32_t capture_mode = CudaRuntime::STREAM_CAPTURE_THREAD_LOCAL);

    // Launch instantiated executable graph on `stream` (nullptr -> rt->compute_stream()).
    bool launch(std::string& err, CUstream_t stream = nullptr);

    // Zero-recompile in-place parameter patching via cuGraphExecKernelNodeSetParams:
    bool update_kernel_params(size_t kernel_node_idx, const CudaKernelNodeParams& params, std::string& err);
    bool update_kernel_args(size_t kernel_node_idx, void** kernel_params, std::string& err);
    bool update_kernel_grid_and_args(size_t kernel_node_idx,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     void** kernel_params, std::string& err);

    // Locate the `occurrence`-th kernel node invoking `fn` (returns SIZE_MAX if not found).
    size_t find_kernel_node(CUfunction_t fn, size_t occurrence = 0) const noexcept;
    size_t find_kernel_node_by_name(const char* kernel_name, size_t occurrence = 0) const noexcept;

    void destroy() noexcept;

    bool is_ready() const noexcept { return exec_ != nullptr; }
    const std::string& name() const noexcept { return name_; }
    size_t total_node_count() const noexcept { return total_nodes_; }
    size_t kernel_node_count() const noexcept { return kernel_nodes_.size(); }
    const CudaKernelNodeParams& cached_kernel_params(size_t kernel_node_idx) const {
        return cached_params_.at(kernel_node_idx);
    }
    uint64_t launch_count() const noexcept { return launch_count_; }
    uint64_t param_update_count() const noexcept { return param_update_count_; }

private:
    CudaRuntime*                      rt_                 = nullptr;
    std::string                       name_;
    CUgraph_t                         graph_              = nullptr;
    CUgraphExec_t                     exec_               = nullptr;
    size_t                            total_nodes_        = 0;
    std::vector<CUgraphNode_t>        kernel_nodes_;
    std::vector<CudaKernelNodeParams> cached_params_;
    uint64_t                          launch_count_       = 0;
    uint64_t                          param_update_count_ = 0;
};

// Bank of segmented static CUDA Graphs across M in {1..4} and all 41 layers (+ head slices & replay).
class SegmentedGraphBank {
public:
    SegmentedGraphBank() = default;
    ~SegmentedGraphBank();

    SegmentedGraphBank(const SegmentedGraphBank&) = delete;
    SegmentedGraphBank& operator=(const SegmentedGraphBank&) = delete;

    void attach(CudaRuntime* rt) noexcept;
    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    bool is_enabled() const noexcept { return enabled_ && rt_ != nullptr && rt_->is_ready() && rt_->graph_available(); }

    // Lookup existing segment (nullptr if not captured yet)
    CudaGraphSegment* find(const GraphSegmentKey& key) noexcept;
    const CudaGraphSegment* find(const GraphSegmentKey& key) const noexcept;

    // Lookup or lazily capture+instantiate segment on first call, then launch it!
    // If CUDA Graphs are disabled/unavailable, executes `record_fn()` directly as zero-overhead fallback.
    // Optional `before_replay_fn` runs before every replay of an already-captured graph (e.g. to patch
    // dynamic pos/n_pools kernel params via update_kernel_args without re-capturing!).
    bool run_or_capture(const GraphSegmentKey& key,
                        const std::string& debug_name,
                        const std::function<bool()>& record_fn,
                        const std::function<bool(CudaGraphSegment&)>& before_replay_fn,
                        std::string& err,
                        CUstream_t stream = nullptr,
                        uint32_t capture_mode = CudaRuntime::STREAM_CAPTURE_THREAD_LOCAL);

    // Explicit pre-capture (without running `before_replay_fn`) for startup warm-up of M=1..4 graphs
    bool capture_segment(const GraphSegmentKey& key,
                         const std::string& debug_name,
                         const std::function<bool()>& record_fn,
                         std::string& err,
                         CUstream_t stream = nullptr,
                         uint32_t capture_mode = CudaRuntime::STREAM_CAPTURE_THREAD_LOCAL);

    // Invalidate specific segment, all segments of a given batch_m, or entire bank
    void invalidate(const GraphSegmentKey& key) noexcept;
    void invalidate_batch(int32_t batch_m) noexcept;
    void invalidate_all() noexcept;

    GraphBankStats stats() const noexcept;

private:
    CudaRuntime* rt_      = nullptr;
    bool         enabled_ = true;

    std::unordered_map<GraphSegmentKey, std::unique_ptr<CudaGraphSegment>, GraphSegmentKeyHash> segments_;
    uint64_t total_captures_      = 0;
    uint64_t total_launches_      = 0;
    uint64_t total_param_updates_ = 0;
    uint64_t total_invalidations_ = 0;
};

} // namespace qwen4
