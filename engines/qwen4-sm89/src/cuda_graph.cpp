#include "qwen4/cuda_graph.h"

#include <utility>

namespace qwen4 {

// ============================================================================
// CudaGraphSegment
// ============================================================================

CudaGraphSegment::~CudaGraphSegment() {
    destroy();
}

CudaGraphSegment::CudaGraphSegment(CudaGraphSegment&& other) noexcept
    : rt_(other.rt_),
      name_(std::move(other.name_)),
      graph_(other.graph_),
      exec_(other.exec_),
      total_nodes_(other.total_nodes_),
      kernel_nodes_(std::move(other.kernel_nodes_)),
      cached_params_(std::move(other.cached_params_)),
      launch_count_(other.launch_count_),
      param_update_count_(other.param_update_count_) {
    other.rt_          = nullptr;
    other.graph_       = nullptr;
    other.exec_        = nullptr;
    other.total_nodes_ = 0;
    other.launch_count_       = 0;
    other.param_update_count_ = 0;
}

CudaGraphSegment& CudaGraphSegment::operator=(CudaGraphSegment&& other) noexcept {
    if (this != &other) {
        destroy();
        rt_                 = other.rt_;
        name_               = std::move(other.name_);
        graph_              = other.graph_;
        exec_               = other.exec_;
        total_nodes_        = other.total_nodes_;
        kernel_nodes_       = std::move(other.kernel_nodes_);
        cached_params_      = std::move(other.cached_params_);
        launch_count_       = other.launch_count_;
        param_update_count_ = other.param_update_count_;
        other.rt_                 = nullptr;
        other.graph_              = nullptr;
        other.exec_               = nullptr;
        other.total_nodes_        = 0;
        other.launch_count_       = 0;
        other.param_update_count_ = 0;
    }
    return *this;
}

void CudaGraphSegment::destroy() noexcept {
    if (rt_ && rt_->is_ready()) {
        if (exec_) {
            rt_->graph_exec_destroy(exec_);
        }
        if (graph_) {
            rt_->graph_destroy(graph_);
        }
    }
    exec_               = nullptr;
    graph_              = nullptr;
    rt_                 = nullptr;
    total_nodes_        = 0;
    kernel_nodes_.clear();
    cached_params_.clear();
    launch_count_       = 0;
    param_update_count_ = 0;
}

bool CudaGraphSegment::capture(CudaRuntime& rt,
                               const std::string& debug_name,
                               const std::function<bool()>& record_fn,
                               std::string& err,
                               CUstream_t stream,
                               uint32_t capture_mode) {
    destroy();
    if (!rt.is_ready() || !rt.graph_available()) {
        err = "CUDA Graph API unavailable on active CudaRuntime";
        return false;
    }
    if (!record_fn) {
        err = "Null record_fn passed to CudaGraphSegment::capture";
        return false;
    }

    rt_   = &rt;
    name_ = debug_name;
    CUstream_t st = stream ? stream : rt.compute_stream();

    if (!rt.stream_begin_capture(st, capture_mode)) {
        err = "cuStreamBeginCapture failed for graph segment '" + name_ + "'";
        rt_ = nullptr;
        return false;
    }

    const bool rec_ok = record_fn();

    CUgraph_t captured_graph = nullptr;
    const bool end_ok = rt.stream_end_capture(captured_graph, st);
    if (!rec_ok || !end_ok || !captured_graph) {
        if (captured_graph) rt.graph_destroy(captured_graph);
        if (err.empty()) {
            err = "CUDA Graph capture failed for segment '" + name_ + "' (rec_ok=" +
                  std::to_string(rec_ok ? 1 : 0) + ", end_ok=" + std::to_string(end_ok ? 1 : 0) + ")";
        }
        rt_ = nullptr;
        return false;
    }

    // Enumerate all nodes and cache kernel node handles + initial params for O(1) patching
    std::vector<CUgraphNode_t> all_nodes;
    if (!rt.graph_get_nodes(captured_graph, all_nodes)) {
        rt.graph_destroy(captured_graph);
        err = "cuGraphGetNodes failed for segment '" + name_ + "'";
        rt_ = nullptr;
        return false;
    }
    total_nodes_ = all_nodes.size();
    kernel_nodes_.reserve(all_nodes.size());
    cached_params_.reserve(all_nodes.size());
    for (CUgraphNode_t node : all_nodes) {
        CudaKernelNodeParams kp{};
        if (rt.graph_kernel_node_get_params(node, kp)) {
            kernel_nodes_.push_back(node);
            cached_params_.push_back(kp);
        }
    }

    CUgraphExec_t exec = nullptr;
    if (!rt.graph_instantiate(exec, captured_graph, 0ULL) || !exec) {
        rt.graph_destroy(captured_graph);
        kernel_nodes_.clear();
        cached_params_.clear();
        total_nodes_ = 0;
        err = "cuGraphInstantiate failed for segment '" + name_ + "'";
        rt_ = nullptr;
        return false;
    }

    graph_ = captured_graph;
    exec_  = exec;
    return true;
}

bool CudaGraphSegment::launch(std::string& err, CUstream_t stream) {
    if (!rt_ || !rt_->is_ready() || !exec_) {
        err = "Cannot launch uninitialized CudaGraphSegment '" + name_ + "'";
        return false;
    }
    CUstream_t st = stream ? stream : rt_->compute_stream();
    if (!rt_->graph_launch(exec_, st)) {
        err = "cuGraphLaunch failed for segment '" + name_ + "'";
        return false;
    }
    ++launch_count_;
    return true;
}

bool CudaGraphSegment::update_kernel_params(size_t kernel_node_idx,
                                            const CudaKernelNodeParams& params,
                                            std::string& err) {
    if (!rt_ || !rt_->is_ready() || !exec_) {
        err = "Cannot update params on uninitialized CudaGraphSegment '" + name_ + "'";
        return false;
    }
    if (kernel_node_idx >= kernel_nodes_.size()) {
        err = "kernel_node_idx out of range in CudaGraphSegment '" + name_ + "'";
        return false;
    }
    if (!rt_->graph_exec_kernel_node_set_params(exec_, kernel_nodes_[kernel_node_idx], params)) {
        err = "cuGraphExecKernelNodeSetParams failed at node " + std::to_string(kernel_node_idx) +
              " in segment '" + name_ + "'";
        return false;
    }
    cached_params_[kernel_node_idx] = params;
    ++param_update_count_;
    return true;
}

bool CudaGraphSegment::update_kernel_args(size_t kernel_node_idx,
                                          void** kernel_params,
                                          std::string& err) {
    if (kernel_node_idx >= cached_params_.size()) {
        err = "kernel_node_idx out of range in CudaGraphSegment::update_kernel_args";
        return false;
    }
    CudaKernelNodeParams updated = cached_params_[kernel_node_idx];
    updated.kernelParams = kernel_params;
    updated.extra        = nullptr;
    return update_kernel_params(kernel_node_idx, updated, err);
}

bool CudaGraphSegment::update_kernel_grid_and_args(size_t kernel_node_idx,
                                                   uint32_t gx, uint32_t gy, uint32_t gz,
                                                   void** kernel_params,
                                                   std::string& err) {
    if (kernel_node_idx >= cached_params_.size()) {
        err = "kernel_node_idx out of range in CudaGraphSegment::update_kernel_grid_and_args";
        return false;
    }
    CudaKernelNodeParams updated = cached_params_[kernel_node_idx];
    updated.gridDimX     = gx;
    updated.gridDimY     = gy;
    updated.gridDimZ     = gz;
    updated.kernelParams = kernel_params;
    updated.extra        = nullptr;
    return update_kernel_params(kernel_node_idx, updated, err);
}

size_t CudaGraphSegment::find_kernel_node(CUfunction_t fn, size_t occurrence) const noexcept {
    if (!fn) return SIZE_MAX;
    size_t seen = 0;
    for (size_t i = 0; i < cached_params_.size(); ++i) {
        if (cached_params_[i].func == fn) {
            if (seen == occurrence) return i;
            ++seen;
        }
    }
    return SIZE_MAX;
}

size_t CudaGraphSegment::find_kernel_node_by_name(const char* kernel_name, size_t occurrence) const noexcept {
    if (!rt_ || !kernel_name) return SIZE_MAX;
    CUfunction_t fn = rt_->get_kernel(kernel_name);
    return find_kernel_node(fn, occurrence);
}

// ============================================================================
// SegmentedGraphBank
// ============================================================================

SegmentedGraphBank::~SegmentedGraphBank() {
    invalidate_all();
}

void SegmentedGraphBank::attach(CudaRuntime* rt) noexcept {
    if (rt_ != rt) {
        invalidate_all();
        rt_ = rt;
    }
}

CudaGraphSegment* SegmentedGraphBank::find(const GraphSegmentKey& key) noexcept {
    auto it = segments_.find(key);
    return (it == segments_.end()) ? nullptr : it->second.get();
}

const CudaGraphSegment* SegmentedGraphBank::find(const GraphSegmentKey& key) const noexcept {
    auto it = segments_.find(key);
    return (it == segments_.end()) ? nullptr : it->second.get();
}

bool SegmentedGraphBank::capture_segment(const GraphSegmentKey& key,
                                         const std::string& debug_name,
                                         const std::function<bool()>& record_fn,
                                         std::string& err,
                                         CUstream_t stream,
                                         uint32_t capture_mode) {
    if (!is_enabled()) {
        err = "SegmentedGraphBank is disabled or CUDA Graph API unavailable";
        return false;
    }
    auto seg = std::make_unique<CudaGraphSegment>();
    if (!seg->capture(*rt_, debug_name, record_fn, err, stream, capture_mode)) {
        return false;
    }
    auto it = segments_.find(key);
    if (it != segments_.end()) {
        ++total_invalidations_;
        it->second = std::move(seg);
    } else {
        segments_.emplace(key, std::move(seg));
    }
    ++total_captures_;
    return true;
}

bool SegmentedGraphBank::run_or_capture(const GraphSegmentKey& key,
                                        const std::string& debug_name,
                                        const std::function<bool()>& record_fn,
                                        const std::function<bool(CudaGraphSegment&)>& before_replay_fn,
                                        std::string& err,
                                        CUstream_t stream,
                                        uint32_t capture_mode) {
    if (!is_enabled()) {
        return record_fn ? record_fn() : false;
    }

    CudaGraphSegment* seg = find(key);
    if (!seg) {
        if (!capture_segment(key, debug_name, record_fn, err, stream, capture_mode)) {
            return false;
        }
        seg = find(key);
        if (!seg) {
            err = "Internal error: captured graph segment missing from bank";
            return false;
        }
    } else if (before_replay_fn) {
        const uint64_t before_upd = seg->param_update_count();
        if (!before_replay_fn(*seg)) {
            return false;
        }
        total_param_updates_ += (seg->param_update_count() - before_upd);
    }

    if (!seg->launch(err, stream)) {
        return false;
    }
    ++total_launches_;
    return true;
}

void SegmentedGraphBank::invalidate(const GraphSegmentKey& key) noexcept {
    auto it = segments_.find(key);
    if (it != segments_.end()) {
        segments_.erase(it);
        ++total_invalidations_;
    }
}

void SegmentedGraphBank::invalidate_batch(int32_t batch_m) noexcept {
    for (auto it = segments_.begin(); it != segments_.end(); ) {
        if (it->first.batch_m == batch_m) {
            it = segments_.erase(it);
            ++total_invalidations_;
        } else {
            ++it;
        }
    }
}

void SegmentedGraphBank::invalidate_all() noexcept {
    if (!segments_.empty()) {
        total_invalidations_ += segments_.size();
        segments_.clear();
    }
}

GraphBankStats SegmentedGraphBank::stats() const noexcept {
    GraphBankStats s{};
    s.active_segments     = segments_.size();
    s.total_captures      = total_captures_;
    s.total_launches      = total_launches_;
    s.total_param_updates = total_param_updates_;
    s.total_invalidations = total_invalidations_;
    for (const auto& kv : segments_) {
        if (kv.second) {
            s.total_graph_nodes  += kv.second->total_node_count();
            s.total_kernel_nodes += kv.second->kernel_node_count();
        }
    }
    return s;
}

} // namespace qwen4
