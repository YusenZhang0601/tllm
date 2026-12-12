#include "qwen4/cuda_driver.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define Q4_CUDAAPI __stdcall
#else
#include <dlfcn.h>
#define Q4_CUDAAPI
#endif

namespace qwen4 {

using CUresult   = int;
using CUdevice   = int;
using CUcontext  = void*;
using CUmodule   = void*;
using CUfunction = void*;
using CUstream   = void*;
using CUevent    = void*;
using CUgraph    = void*;
using CUgraphExec = void*;
using CUgraphNode = void*;

static constexpr CUresult CUDA_SUCCESS = 0;
static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
static constexpr unsigned int CU_STREAM_NON_BLOCKING  = 0x01u;
static constexpr unsigned int CU_EVENT_DISABLE_TIMING = 0x02u;

struct CudaRuntime::Api {
    // Core Driver & Context
    CUresult (Q4_CUDAAPI *cuInit)(unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuDeviceGetCount)(int*) = nullptr;
    CUresult (Q4_CUDAAPI *cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (Q4_CUDAAPI *cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (Q4_CUDAAPI *cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (Q4_CUDAAPI *cuDevicePrimaryCtxSetFlags_v2)(CUdevice, unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (Q4_CUDAAPI *cuDevicePrimaryCtxRelease_v2)(CUdevice) = nullptr;
    CUresult (Q4_CUDAAPI *cuCtxSetCurrent)(CUcontext) = nullptr;

    // Memory (VRAM, Pinned, Mapped, Transfers, Memset)
    CUresult (Q4_CUDAAPI *cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemAlloc_v2)(CUdeviceptr_t*, size_t) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemFree_v2)(CUdeviceptr_t) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemFreeHost)(void*) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemHostGetDevicePointer_v2)(CUdeviceptr_t*, void*, unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemcpyHtoD_v2)(CUdeviceptr_t, const void*, size_t) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemcpyDtoH_v2)(void*, CUdeviceptr_t, size_t) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemcpyHtoDAsync_v2)(CUdeviceptr_t, const void*, size_t, CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr_t, size_t, CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemcpyDtoDAsync_v2)(CUdeviceptr_t, CUdeviceptr_t, size_t, CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemsetD8_v2)(CUdeviceptr_t, unsigned char, size_t) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemsetD8Async)(CUdeviceptr_t, unsigned char, size_t, CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemsetD32_v2)(CUdeviceptr_t, unsigned int, size_t) = nullptr;
    CUresult (Q4_CUDAAPI *cuMemsetD32Async)(CUdeviceptr_t, unsigned int, size_t, CUstream) = nullptr;

    // Streams & Events
    CUresult (Q4_CUDAAPI *cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult (Q4_CUDAAPI *cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuEventSynchronize)(CUevent) = nullptr;

    // Modules & Kernels
    CUresult (Q4_CUDAAPI *cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (Q4_CUDAAPI *cuModuleUnload)(CUmodule) = nullptr;
    CUresult (Q4_CUDAAPI *cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (Q4_CUDAAPI *cuLaunchKernel)(CUfunction,
                                          unsigned int, unsigned int, unsigned int,
                                          unsigned int, unsigned int, unsigned int,
                                          unsigned int, CUstream, void**, void**) = nullptr;

    // CUDA Graphs (optional gracefully resolved for CUDA 10-12.x drivers)
    CUresult (Q4_CUDAAPI *cuStreamBeginCapture_v2)(CUstream, unsigned int) = nullptr;
    CUresult (Q4_CUDAAPI *cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphInstantiate_v2)(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphGetNodes)(CUgraph, CUgraphNode*, size_t*) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphKernelNodeGetParams)(CUgraphNode, CudaKernelNodeParams*) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphExecKernelNodeSetParams)(CUgraphExec, CUgraphNode, const CudaKernelNodeParams*) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphExecDestroy)(CUgraphExec) = nullptr;
    CUresult (Q4_CUDAAPI *cuGraphDestroy)(CUgraph) = nullptr;
};

namespace {

void* load_sym(void* lib, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

template <typename Fn>
bool resolve_fn(void* lib, const char* name, Fn& dst, std::string& err) {
    void* p = load_sym(lib, name);
    if (!p) {
        err = std::string("Missing CUDA Driver API symbol: ") + name;
        return false;
    }
    dst = reinterpret_cast<Fn>(p);
    return true;
}

template <typename Fn>
bool try_resolve_fn(void* lib, const char* name, Fn& dst) {
    void* p = load_sym(lib, name);
    if (!p) return false;
    dst = reinterpret_cast<Fn>(p);
    return true;
}

const char* matmul_kernel_name(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::F32:     return "q4_gemv_f32";
        case GGMLType::BF16:    return "q4_gemv_bf16";
        case GGMLType::Q8_0:    return "q4_gemv_q8_0";
        case GGMLType::Q4_K:    return "q4_gemv_q4_k";
        case GGMLType::Q5_K:    return "q4_gemv_q5_k";
        case GGMLType::Q6_K:    return "q4_gemv_q6_k";
        case GGMLType::IQ4_XS:  return "q4_gemv_iq4_xs";
        case GGMLType::IQ3_S:   return "q4_gemv_iq3_s";
        case GGMLType::IQ3_XXS: return "q4_gemv_iq3_xxs";
        case GGMLType::IQ2_S:   return "q4_gemv_iq2_s";
        case GGMLType::IQ2_XS:  return "q4_gemv_iq2_xs";
        case GGMLType::IQ2_XXS: return "q4_gemv_iq2_xxs";
        case GGMLType::IQ1_M:   return "q4_gemv_iq1_m";
        default:                return nullptr;
    }
}

} // namespace

CudaRuntime::~CudaRuntime() {
    shutdown();
}

void CudaRuntime::update_pinned_peak(uint64_t cur) noexcept {
    uint64_t prev = pinned_peak_bytes_.load(std::memory_order_relaxed);
    while (cur > prev && !pinned_peak_bytes_.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {
    }
}

void CudaRuntime::add_external_pinned_bytes(int64_t delta) noexcept {
    if (delta >= 0) {
        const uint64_t cur = pinned_allocated_bytes_.fetch_add(static_cast<uint64_t>(delta),
                                                               std::memory_order_relaxed) +
                             static_cast<uint64_t>(delta);
        update_pinned_peak(cur);
    } else {
        const uint64_t sub = static_cast<uint64_t>(-delta);
        uint64_t cur = pinned_allocated_bytes_.load(std::memory_order_relaxed);
        while (true) {
            const uint64_t next = (cur >= sub) ? (cur - sub) : 0;
            if (pinned_allocated_bytes_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
        }
    }
}

void CudaRuntime::shutdown() {
    if (api_) {
        if (cu_stream_copy_ && api_->cuStreamDestroy_v2) {
            api_->cuStreamDestroy_v2(cu_stream_copy_);
            cu_stream_copy_ = nullptr;
        }
        if (cu_stream_ && api_->cuStreamDestroy_v2) {
            api_->cuStreamDestroy_v2(cu_stream_);
            cu_stream_ = nullptr;
        }
        for (auto& kv : extra_modules_) {
            if (kv.second && api_->cuModuleUnload) {
                api_->cuModuleUnload(kv.second);
            }
        }
        extra_modules_.clear();
        if (cu_mod_ && api_->cuModuleUnload) {
            api_->cuModuleUnload(cu_mod_);
            cu_mod_ = nullptr;
        }
        if (cu_ctx_ && api_->cuDevicePrimaryCtxRelease_v2) {
            api_->cuDevicePrimaryCtxRelease_v2(0);
            cu_ctx_ = nullptr;
        }
        delete api_;
        api_ = nullptr;
    }
    kernels_.clear();
    if (lib_handle_) {
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(lib_handle_));
#else
        dlclose(lib_handle_);
#endif
        lib_handle_ = nullptr;
    }
    ready_ = false;
    vram_allocated_bytes_ = 0;
    pinned_allocated_bytes_.store(0, std::memory_order_relaxed);
    pinned_peak_bytes_.store(0, std::memory_order_relaxed);
}

bool CudaRuntime::init(uint32_t budget_mib, const std::string& ptx_or_cubin_path,
                       const char* embedded_ptx, std::string& err) {
    shutdown();

#ifdef _WIN32
    lib_handle_ = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
#else
    lib_handle_ = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!lib_handle_) lib_handle_ = dlopen("libcuda.so", RTLD_LAZY);
#endif
    if (!lib_handle_) {
        err = "Failed to load CUDA driver library (nvcuda.dll / libcuda.so.1)";
        return false;
    }

    api_ = new Api{};
    bool ok = true;
    ok = ok && resolve_fn(lib_handle_, "cuInit", api_->cuInit, err);
    ok = ok && resolve_fn(lib_handle_, "cuDeviceGetCount", api_->cuDeviceGetCount, err);
    ok = ok && resolve_fn(lib_handle_, "cuDeviceGet", api_->cuDeviceGet, err);
    ok = ok && resolve_fn(lib_handle_, "cuDeviceGetName", api_->cuDeviceGetName, err);
    ok = ok && resolve_fn(lib_handle_, "cuDeviceGetAttribute", api_->cuDeviceGetAttribute, err);
    if (!try_resolve_fn(lib_handle_, "cuDevicePrimaryCtxSetFlags_v2", api_->cuDevicePrimaryCtxSetFlags_v2)) {
        try_resolve_fn(lib_handle_, "cuDevicePrimaryCtxSetFlags", api_->cuDevicePrimaryCtxSetFlags_v2);
    }
    ok = ok && resolve_fn(lib_handle_, "cuDevicePrimaryCtxRetain", api_->cuDevicePrimaryCtxRetain, err);
    if (ok && !try_resolve_fn(lib_handle_, "cuDevicePrimaryCtxRelease_v2", api_->cuDevicePrimaryCtxRelease_v2)) {
        ok = resolve_fn(lib_handle_, "cuDevicePrimaryCtxRelease", api_->cuDevicePrimaryCtxRelease_v2, err);
    }
    ok = ok && resolve_fn(lib_handle_, "cuCtxSetCurrent", api_->cuCtxSetCurrent, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemGetInfo_v2", api_->cuMemGetInfo_v2, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemAlloc_v2", api_->cuMemAlloc_v2, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemFree_v2", api_->cuMemFree_v2, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemHostAlloc", api_->cuMemHostAlloc, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemFreeHost", api_->cuMemFreeHost, err);
    if (!try_resolve_fn(lib_handle_, "cuMemHostGetDevicePointer_v2", api_->cuMemHostGetDevicePointer_v2)) {
        try_resolve_fn(lib_handle_, "cuMemHostGetDevicePointer", api_->cuMemHostGetDevicePointer_v2);
    }
    ok = ok && resolve_fn(lib_handle_, "cuMemcpyHtoD_v2", api_->cuMemcpyHtoD_v2, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemcpyDtoH_v2", api_->cuMemcpyDtoH_v2, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemcpyHtoDAsync_v2", api_->cuMemcpyHtoDAsync_v2, err);
    ok = ok && resolve_fn(lib_handle_, "cuMemcpyDtoHAsync_v2", api_->cuMemcpyDtoHAsync_v2, err);
    if (!try_resolve_fn(lib_handle_, "cuMemcpyDtoDAsync_v2", api_->cuMemcpyDtoDAsync_v2)) {
        try_resolve_fn(lib_handle_, "cuMemcpyDtoDAsync", api_->cuMemcpyDtoDAsync_v2);
    }
    ok = ok && resolve_fn(lib_handle_, "cuMemsetD8_v2", api_->cuMemsetD8_v2, err);
    try_resolve_fn(lib_handle_, "cuMemsetD8Async", api_->cuMemsetD8Async);
    try_resolve_fn(lib_handle_, "cuMemsetD32_v2", api_->cuMemsetD32_v2);
    try_resolve_fn(lib_handle_, "cuMemsetD32Async", api_->cuMemsetD32Async);
    ok = ok && resolve_fn(lib_handle_, "cuStreamCreate", api_->cuStreamCreate, err);
    ok = ok && resolve_fn(lib_handle_, "cuStreamDestroy_v2", api_->cuStreamDestroy_v2, err);
    ok = ok && resolve_fn(lib_handle_, "cuStreamSynchronize", api_->cuStreamSynchronize, err);
    try_resolve_fn(lib_handle_, "cuStreamWaitEvent", api_->cuStreamWaitEvent);
    try_resolve_fn(lib_handle_, "cuEventCreate", api_->cuEventCreate);
    if (!try_resolve_fn(lib_handle_, "cuEventDestroy_v2", api_->cuEventDestroy_v2)) {
        try_resolve_fn(lib_handle_, "cuEventDestroy", api_->cuEventDestroy_v2);
    }
    try_resolve_fn(lib_handle_, "cuEventRecord", api_->cuEventRecord);
    try_resolve_fn(lib_handle_, "cuEventSynchronize", api_->cuEventSynchronize);

    ok = ok && resolve_fn(lib_handle_, "cuModuleLoadData", api_->cuModuleLoadData, err);
    ok = ok && resolve_fn(lib_handle_, "cuModuleUnload", api_->cuModuleUnload, err);
    ok = ok && resolve_fn(lib_handle_, "cuModuleGetFunction", api_->cuModuleGetFunction, err);
    ok = ok && resolve_fn(lib_handle_, "cuLaunchKernel", api_->cuLaunchKernel, err);

    // CUDA Graph API symbols (Driver 11.4+ / 12.x on RTX 4060 572.16)
    if (!try_resolve_fn(lib_handle_, "cuStreamBeginCapture_v2", api_->cuStreamBeginCapture_v2)) {
        try_resolve_fn(lib_handle_, "cuStreamBeginCapture", api_->cuStreamBeginCapture_v2);
    }
    try_resolve_fn(lib_handle_, "cuStreamEndCapture", api_->cuStreamEndCapture);
    try_resolve_fn(lib_handle_, "cuGraphInstantiateWithFlags", api_->cuGraphInstantiateWithFlags);
    if (!try_resolve_fn(lib_handle_, "cuGraphInstantiate_v2", api_->cuGraphInstantiate_v2)) {
        try_resolve_fn(lib_handle_, "cuGraphInstantiate", api_->cuGraphInstantiate_v2);
    }
    try_resolve_fn(lib_handle_, "cuGraphLaunch", api_->cuGraphLaunch);
    try_resolve_fn(lib_handle_, "cuGraphGetNodes", api_->cuGraphGetNodes);
    try_resolve_fn(lib_handle_, "cuGraphKernelNodeGetParams", api_->cuGraphKernelNodeGetParams);
    try_resolve_fn(lib_handle_, "cuGraphExecKernelNodeSetParams", api_->cuGraphExecKernelNodeSetParams);
    try_resolve_fn(lib_handle_, "cuGraphExecDestroy", api_->cuGraphExecDestroy);
    try_resolve_fn(lib_handle_, "cuGraphDestroy", api_->cuGraphDestroy);

    if (!ok) { shutdown(); return false; }

    if (api_->cuInit(0) != CUDA_SUCCESS) {
        err = "cuInit(0) failed";
        shutdown();
        return false;
    }
    int count = 0;
    if (api_->cuDeviceGetCount(&count) != CUDA_SUCCESS || count < 1) {
        err = "No CUDA devices found";
        shutdown();
        return false;
    }
    CUdevice dev = 0;
    api_->cuDeviceGet(&dev, 0);
    char name_buf[256] = {};
    api_->cuDeviceGetName(name_buf, sizeof(name_buf), dev);
    dev_info_.name = name_buf;
    api_->cuDeviceGetAttribute(&dev_info_.cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    api_->cuDeviceGetAttribute(&dev_info_.cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

    // CU_CTX_SCHED_YIELD (0x02) | CU_CTX_MAP_HOST (0x08): prevents cuStreamSynchronize from 100%-spinning
    // on CPU 0 and starving the pinned 14T cold-expert doorbell listener!
    if (api_->cuDevicePrimaryCtxSetFlags_v2) {
        api_->cuDevicePrimaryCtxSetFlags_v2(dev, 0x02u | 0x08u);
    }
    if (api_->cuDevicePrimaryCtxRetain(&cu_ctx_, dev) != CUDA_SUCCESS ||
        api_->cuCtxSetCurrent(cu_ctx_) != CUDA_SUCCESS) {
        err = "Failed to retain/set CUDA primary context";
        shutdown();
        return false;
    }

    size_t free_b = 0, total_b = 0;
    if (api_->cuMemGetInfo_v2(&free_b, &total_b) == CUDA_SUCCESS) {
        dev_info_.free_bytes  = free_b;
        dev_info_.total_bytes = total_b;
    }

    // Enforce Gate 5.2 hard safety floor: leave >= 1,024 MiB dedicated VRAM free for WDDM/Desktop!
    const uint64_t reserve_bytes = 1024ULL * 1024ULL * 1024ULL;
    const uint64_t safe_free = (dev_info_.free_bytes > reserve_bytes) ? (dev_info_.free_bytes - reserve_bytes) : 0;
    const uint64_t req_bytes = static_cast<uint64_t>(budget_mib) * 1024ULL * 1024ULL;
    vram_budget_bytes_ = std::min(req_bytes, safe_free);

    if (api_->cuStreamCreate(&cu_stream_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        api_->cuStreamCreate(&cu_stream_copy_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        err = "cuStreamCreate failed";
        shutdown();
        return false;
    }

    // Load primary sm_89 PTX/CUBIN module from explicit path OR embedded PTX image
    std::vector<char> mod_buf;
    const void* mod_ptr = nullptr;
    if (!ptx_or_cubin_path.empty()) {
        std::ifstream f(ptx_or_cubin_path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "Failed to open CUDA PTX/CUBIN file: " + ptx_or_cubin_path;
            shutdown();
            return false;
        }
        const size_t sz = static_cast<size_t>(f.tellg());
        f.seekg(0, std::ios::beg);
        mod_buf.resize(sz + 1, '\0');
        f.read(mod_buf.data(), static_cast<std::streamsize>(sz));
        mod_ptr = mod_buf.data();
    } else if (embedded_ptx && embedded_ptx[0] != '\0') {
        mod_ptr = embedded_ptx;
    } else {
        err = "No sm_89 PTX/CUBIN provided (pass --ptx or compile with embedded PTX via build_tony.ps1)";
        shutdown();
        return false;
    }

    const CUresult mr = api_->cuModuleLoadData(&cu_mod_, mod_ptr);
    if (mr != CUDA_SUCCESS) {
        err = "cuModuleLoadData failed with CUresult=" + std::to_string(mr);
        shutdown();
        return false;
    }

    // Resolve all required baseline kernel entrypoints upfront
    const char* req_kernels[] = {
        "q4_gemv_f32", "q4_gemv_bf16", "q4_gemv_q8_0", "q4_gemv_q4_k", "q4_gemv_q5_k",
        "q4_gemv_q6_k", "q4_gemv_iq4_xs", "q4_gemv_iq3_s", "q4_gemv_iq3_xxs",
        "q4_gemv_iq2_s", "q4_gemv_iq2_xs", "q4_gemv_iq2_xxs", "q4_gemv_iq1_m",
        "q4_grouped_rms_norm_f32", "q4_hc_pre_gated_mean_f32", "q4_hc_post_combine_f32",
        "q4_silu_mul_f32", "q4_silu_inplace_f32", "q4_qsa_indexer_score_f32"
    };
    for (const char* k : req_kernels) {
        if (!load_kernel_from_mod(cu_mod_, k, err)) {
            shutdown();
            return false;
        }
    }

    // Optional Wave 0 GPU-resident HC/GDN kernels (present in updated qwen4_sm89.cu)
    const char* opt_kernels[] = {
        "q4_hc_down_scale_silu_f32",
        "q4_broadcast_hc_f32",
        "q4_gdn_conv_silu_l2_f32",
        "q4_gdn_recurrence_f32"
    };
    for (const char* k : opt_kernels) {
        std::string ignored;
        load_kernel_from_mod(cu_mod_, k, ignored);
    }

    ready_ = true;
    return true;
}

bool CudaRuntime::ensure_context_current() const {
    return ready_ && cu_ctx_ && api_->cuCtxSetCurrent(cu_ctx_) == CUDA_SUCCESS;
}

bool CudaRuntime::load_kernel_from_mod(CUmodule_t mod, const char* name, std::string& err) {
    CUfunction fn = nullptr;
    const CUresult r = api_->cuModuleGetFunction(&fn, mod, name);
    if (r != CUDA_SUCCESS || !fn) {
        err = std::string("cuModuleGetFunction failed for ") + name + " (rc=" + std::to_string(r) + ")";
        return false;
    }
    kernels_[name] = fn;
    return true;
}

bool CudaRuntime::load_ptx_module(const std::string& mod_tag, const void* ptx_or_cubin, std::string& err) {
    if (!ready_ || !ptx_or_cubin) {
        err = "CudaRuntime not ready or null PTX payload for module " + mod_tag;
        return false;
    }
    auto it = extra_modules_.find(mod_tag);
    if (it != extra_modules_.end() && it->second) {
        api_->cuModuleUnload(it->second);
        extra_modules_.erase(it);
    }
    CUmodule mod = nullptr;
    const CUresult mr = api_->cuModuleLoadData(&mod, ptx_or_cubin);
    if (mr != CUDA_SUCCESS || !mod) {
        err = "cuModuleLoadData failed for module " + mod_tag + " (CUresult=" + std::to_string(mr) + ")";
        return false;
    }
    extra_modules_[mod_tag] = mod;
    return true;
}

bool CudaRuntime::load_ptx_module_file(const std::string& mod_tag, const std::string& path, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "Failed to open PTX/CUBIN module file: " + path;
        return false;
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(sz + 1, '\0');
    f.read(buf.data(), static_cast<std::streamsize>(sz));
    return load_ptx_module(mod_tag, buf.data(), err);
}

CUfunction_t CudaRuntime::get_kernel(const char* name) {
    if (!ready_ || !name) return nullptr;
    auto it = kernels_.find(name);
    if (it != kernels_.end()) return it->second;

    CUfunction fn = nullptr;
    if (cu_mod_ && api_->cuModuleGetFunction(&fn, cu_mod_, name) == CUDA_SUCCESS && fn) {
        kernels_[name] = fn;
        return fn;
    }
    for (const auto& kv : extra_modules_) {
        if (kv.second && api_->cuModuleGetFunction(&fn, kv.second, name) == CUDA_SUCCESS && fn) {
            kernels_[name] = fn;
            return fn;
        }
    }
    return nullptr;
}

bool CudaRuntime::query_vram(uint64_t& free_b, uint64_t& total_b) const {
    if (!ready_) return false;
    size_t f = 0, t = 0;
    if (api_->cuMemGetInfo_v2(&f, &t) != CUDA_SUCCESS) return false;
    free_b = f;
    total_b = t;
    return true;
}

CUdeviceptr_t CudaRuntime::alloc_vram(size_t nbytes) {
    if (!ready_ || nbytes == 0) return 0;
    if (vram_allocated_bytes_ + nbytes > vram_budget_bytes_) return 0; // Hard Gate 5.2 guard!
    CUdeviceptr_t ptr = 0;
    if (api_->cuMemAlloc_v2(&ptr, nbytes) != CUDA_SUCCESS) return 0;
    vram_allocated_bytes_ += nbytes;
    return ptr;
}

void CudaRuntime::free_vram(CUdeviceptr_t ptr, size_t nbytes) {
    if (!ready_ || ptr == 0) return;
    api_->cuMemFree_v2(ptr);
    if (vram_allocated_bytes_ >= nbytes) vram_allocated_bytes_ -= nbytes;
}

void* CudaRuntime::alloc_pinned(size_t nbytes, uint32_t flags) {
    if (!ready_ || nbytes == 0) return nullptr;
    void* p = nullptr;
    if (api_->cuMemHostAlloc(&p, nbytes, flags) != CUDA_SUCCESS) return nullptr;
    const uint64_t cur = pinned_allocated_bytes_.fetch_add(nbytes, std::memory_order_relaxed) + nbytes;
    update_pinned_peak(cur);
    return p;
}

void CudaRuntime::free_pinned(void* ptr, size_t nbytes) {
    if (!ready_ || !ptr) return;
    api_->cuMemFreeHost(ptr);
    if (nbytes > 0) {
        add_external_pinned_bytes(-static_cast<int64_t>(nbytes));
    }
}

bool CudaRuntime::get_host_device_pointer(void* host_ptr, CUdeviceptr_t& dev_ptr_out) const {
    if (!ready_ || !host_ptr || !api_->cuMemHostGetDevicePointer_v2) return false;
    return api_->cuMemHostGetDevicePointer_v2(&dev_ptr_out, host_ptr, 0) == CUDA_SUCCESS;
}

bool CudaRuntime::h2d(CUdeviceptr_t dst, const void* src, size_t nbytes) {
    if (!ready_) return false;
    return api_->cuMemcpyHtoDAsync_v2(dst, src, nbytes, cu_stream_) == CUDA_SUCCESS &&
           api_->cuStreamSynchronize(cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::d2h(void* dst, CUdeviceptr_t src, size_t nbytes) {
    if (!ready_) return false;
    return api_->cuMemcpyDtoHAsync_v2(dst, src, nbytes, cu_stream_) == CUDA_SUCCESS &&
           api_->cuStreamSynchronize(cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::h2d_async(CUdeviceptr_t dst, const void* src, size_t nbytes, CUstream_t stream) {
    if (!ready_) return false;
    return api_->cuMemcpyHtoDAsync_v2(dst, src, nbytes, stream ? stream : cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::d2h_async(void* dst, CUdeviceptr_t src, size_t nbytes, CUstream_t stream) {
    if (!ready_) return false;
    return api_->cuMemcpyDtoHAsync_v2(dst, src, nbytes, stream ? stream : cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::d2d_async(CUdeviceptr_t dst, CUdeviceptr_t src, size_t nbytes, CUstream_t stream) {
    if (!ready_ || !api_->cuMemcpyDtoDAsync_v2) return false;
    return api_->cuMemcpyDtoDAsync_v2(dst, src, nbytes, stream ? stream : cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::memset_zero(CUdeviceptr_t dst, size_t nbytes) {
    return ready_ && api_->cuMemsetD8_v2(dst, 0, nbytes) == CUDA_SUCCESS;
}

bool CudaRuntime::memset_zero_async(CUdeviceptr_t dst, size_t nbytes, CUstream_t stream) {
    if (!ready_) return false;
    if (api_->cuMemsetD8Async) {
        return api_->cuMemsetD8Async(dst, 0, nbytes, stream ? stream : cu_stream_) == CUDA_SUCCESS;
    }
    return api_->cuMemsetD8_v2(dst, 0, nbytes) == CUDA_SUCCESS;
}

bool CudaRuntime::memset_u32_async(CUdeviceptr_t dst, uint32_t value, size_t count, CUstream_t stream) {
    if (!ready_) return false;
    if (count == 0) return true;
    if (api_->cuMemsetD32Async) {
        return api_->cuMemsetD32Async(dst, value, count, stream ? stream : cu_stream_) == CUDA_SUCCESS;
    }
    if (api_->cuMemsetD32_v2) {
        return api_->cuMemsetD32_v2(dst, value, count) == CUDA_SUCCESS;
    }
    return false;
}

bool CudaRuntime::sync() {
    return ready_ && api_->cuStreamSynchronize(cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::sync_copy() {
    return ready_ && api_->cuStreamSynchronize(cu_stream_copy_) == CUDA_SUCCESS;
}

bool CudaRuntime::sync_stream(CUstream_t stream) {
    return ready_ && api_->cuStreamSynchronize(stream ? stream : cu_stream_) == CUDA_SUCCESS;
}

CUevent_t CudaRuntime::create_event(bool disable_timing) {
    if (!ready_ || !api_->cuEventCreate) return nullptr;
    CUevent ev = nullptr;
    const unsigned int flags = disable_timing ? CU_EVENT_DISABLE_TIMING : 0u;
    if (api_->cuEventCreate(&ev, flags) != CUDA_SUCCESS) return nullptr;
    return ev;
}

void CudaRuntime::destroy_event(CUevent_t ev) {
    if (ready_ && ev && api_->cuEventDestroy_v2) {
        api_->cuEventDestroy_v2(ev);
    }
}

bool CudaRuntime::record_event(CUevent_t ev, CUstream_t stream) {
    if (!ready_ || !ev || !api_->cuEventRecord) return false;
    return api_->cuEventRecord(ev, stream ? stream : cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::wait_event(CUevent_t ev, CUstream_t stream) {
    if (!ready_ || !ev || !api_->cuStreamWaitEvent) return false;
    return api_->cuStreamWaitEvent(stream ? stream : cu_stream_, ev, 0) == CUDA_SUCCESS;
}

bool CudaRuntime::sync_event(CUevent_t ev) {
    if (!ready_ || !ev || !api_->cuEventSynchronize) return false;
    return api_->cuEventSynchronize(ev) == CUDA_SUCCESS;
}

// ============================================================================
// CUDA Graph Driver API
// ============================================================================

bool CudaRuntime::graph_available() const noexcept {
    return ready_ && api_ &&
           api_->cuStreamBeginCapture_v2 && api_->cuStreamEndCapture &&
           (api_->cuGraphInstantiateWithFlags || api_->cuGraphInstantiate_v2) &&
           api_->cuGraphLaunch && api_->cuGraphExecDestroy && api_->cuGraphDestroy;
}

bool CudaRuntime::stream_begin_capture(CUstream_t stream, uint32_t mode) {
    if (!graph_available()) return false;
    return api_->cuStreamBeginCapture_v2(stream ? stream : cu_stream_, mode) == CUDA_SUCCESS;
}

bool CudaRuntime::stream_end_capture(CUgraph_t& graph_out, CUstream_t stream) {
    graph_out = nullptr;
    if (!graph_available()) return false;
    return api_->cuStreamEndCapture(stream ? stream : cu_stream_, &graph_out) == CUDA_SUCCESS;
}

bool CudaRuntime::graph_instantiate(CUgraphExec_t& exec_out, CUgraph_t graph, uint64_t flags) {
    exec_out = nullptr;
    if (!graph_available() || !graph) return false;
    if (api_->cuGraphInstantiateWithFlags) {
        return api_->cuGraphInstantiateWithFlags(&exec_out, graph, static_cast<unsigned long long>(flags)) == CUDA_SUCCESS;
    }
    if (api_->cuGraphInstantiate_v2) {
        return api_->cuGraphInstantiate_v2(&exec_out, graph, nullptr, nullptr, 0) == CUDA_SUCCESS;
    }
    return false;
}

bool CudaRuntime::graph_launch(CUgraphExec_t exec, CUstream_t stream) {
    if (!graph_available() || !exec) return false;
    return api_->cuGraphLaunch(exec, stream ? stream : cu_stream_) == CUDA_SUCCESS;
}

bool CudaRuntime::graph_get_nodes(CUgraph_t graph, std::vector<CUgraphNode_t>& nodes_out) const {
    nodes_out.clear();
    if (!graph_available() || !graph || !api_->cuGraphGetNodes) return false;
    size_t n = 0;
    if (api_->cuGraphGetNodes(graph, nullptr, &n) != CUDA_SUCCESS) return false;
    if (n == 0) return true;
    nodes_out.resize(n, nullptr);
    return api_->cuGraphGetNodes(graph, nodes_out.data(), &n) == CUDA_SUCCESS;
}

bool CudaRuntime::graph_kernel_node_get_params(CUgraphNode_t node, CudaKernelNodeParams& params_out) const {
    if (!graph_available() || !node || !api_->cuGraphKernelNodeGetParams) return false;
    return api_->cuGraphKernelNodeGetParams(node, &params_out) == CUDA_SUCCESS;
}

bool CudaRuntime::graph_exec_kernel_node_set_params(CUgraphExec_t exec, CUgraphNode_t node,
                                                    const CudaKernelNodeParams& params) {
    if (!graph_available() || !exec || !node || !api_->cuGraphExecKernelNodeSetParams) return false;
    return api_->cuGraphExecKernelNodeSetParams(exec, node, &params) == CUDA_SUCCESS;
}

void CudaRuntime::graph_exec_destroy(CUgraphExec_t exec) {
    if (ready_ && exec && api_ && api_->cuGraphExecDestroy) {
        api_->cuGraphExecDestroy(exec);
    }
}

void CudaRuntime::graph_destroy(CUgraph_t graph) {
    if (ready_ && graph && api_ && api_->cuGraphDestroy) {
        api_->cuGraphDestroy(graph);
    }
}

// ============================================================================
// Kernel Launches
// ============================================================================

bool CudaRuntime::launch_kernel(CUfunction_t fn,
                                uint32_t gx, uint32_t gy, uint32_t gz,
                                uint32_t bx, uint32_t by, uint32_t bz,
                                uint32_t smem_bytes, void** params,
                                CUstream_t stream) {
    if (!ready_ || !fn) return false;
    return api_->cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem_bytes,
                                stream ? stream : cu_stream_, params, nullptr) == CUDA_SUCCESS;
}

bool CudaRuntime::launch_kernel_by_name(const char* name,
                                        uint32_t gx, uint32_t gy, uint32_t gz,
                                        uint32_t bx, uint32_t by, uint32_t bz,
                                        uint32_t smem_bytes, void** params,
                                        CUstream_t stream) {
    CUfunction_t fn = get_kernel(name);
    if (!fn) return false;
    return launch_kernel(fn, gx, gy, gz, bx, by, bz, smem_bytes, params, stream);
}

bool CudaRuntime::launch_raw(const char* name, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem_bytes,
                             void** params, CUstream_t stream) {
    return launch_kernel_by_name(name, gx, gy, gz, bx, by, bz, smem_bytes, params, stream);
}

bool CudaRuntime::launch_matmul(GGMLType w_type, CUdeviceptr_t d_W, CUdeviceptr_t d_X, CUdeviceptr_t d_Y,
                                int32_t K, int32_t N, int32_t M, CUstream_t stream) {
    if (w_type == GGMLType::F32 && M >= 16 && N > 0 && K > 0 && get_kernel("q4_gemm_f32_tiled") != nullptr) {
        const uint32_t gx = (static_cast<uint32_t>(N) + 63u) / 64u;
        const uint32_t gy = (static_cast<uint32_t>(M) + 63u) / 64u;
        void* params[] = {&d_W, &d_X, &d_Y, &K, &N, &M};
        return launch_raw("q4_gemm_f32_tiled", gx, gy, 1, 16, 16, 1, 0, params, stream);
    }
    const char* kname = matmul_kernel_name(w_type);
    if (!kname || N <= 0 || M <= 0) return false;
    const uint32_t warps_per_blk = 4;
    const uint32_t gx = (static_cast<uint32_t>(N) + warps_per_blk - 1) / warps_per_blk;
    const uint32_t gy = static_cast<uint32_t>(M);
    void* params[] = {&d_W, &d_X, &d_Y, &K, &N};
    return launch_raw(kname, gx, gy, 1, 32 * warps_per_blk, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_grouped_rms_norm(CUdeviceptr_t d_x, CUdeviceptr_t d_w, CUdeviceptr_t d_y,
                                          int32_t n_embd, int32_t n_groups, int32_t w_groups, float eps,
                                          CUstream_t stream) {
    void* params[] = {&d_x, &d_w, &d_y, &n_embd, &w_groups, &eps};
    return launch_raw("q4_grouped_rms_norm_f32", static_cast<uint32_t>(n_groups), 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_down_scale_silu(CUdeviceptr_t d_lo_inj, CUdeviceptr_t d_lo_out,
                                            CUdeviceptr_t d_inject_out, int32_t n_lo, int32_t hc,
                                            int32_t has_inject, CUstream_t stream) {
    void* params[] = {&d_lo_inj, &d_lo_out, &d_inject_out, &n_lo, &hc, &has_inject};
    return launch_raw("q4_hc_down_scale_silu_f32", 1, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_pre_gated_mean(CUdeviceptr_t d_xn, CUdeviceptr_t d_gate, CUdeviceptr_t d_out,
                                           int32_t n_embd, int32_t hc, int32_t n_tokens, CUstream_t stream) {
    const uint32_t total = static_cast<uint32_t>(n_embd * n_tokens);
    const uint32_t gx = (total + 255u) / 256u;
    void* params[] = {&d_xn, &d_gate, &d_out, &n_embd, &hc, &n_tokens};
    return launch_raw("q4_hc_pre_gated_mean_f32", gx, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_post_combine(CUdeviceptr_t d_res, CUdeviceptr_t d_block_out, CUdeviceptr_t d_inject,
                                         int32_t n_embd, int32_t hc, int32_t n_tokens, CUstream_t stream) {
    const uint32_t total = static_cast<uint32_t>(n_embd * hc * n_tokens);
    const uint32_t gx = (total + 255u) / 256u;
    void* params[] = {&d_res, &d_block_out, &d_inject, &n_embd, &hc, &n_tokens};
    return launch_raw("q4_hc_post_combine_f32", gx, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_broadcast_hc(CUdeviceptr_t d_emb_2048, CUdeviceptr_t d_res_8192,
                                      int32_t n_embd, int32_t hc, CUstream_t stream) {
    const uint32_t total = static_cast<uint32_t>(n_embd * hc);
    const uint32_t gx = (total + 255u) / 256u;
    void* params[] = {&d_emb_2048, &d_res_8192, &n_embd, &hc};
    return launch_raw("q4_broadcast_hc_f32", gx, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_broadcast_hc_batch(CUdeviceptr_t d_emb, CUdeviceptr_t d_res,
                                            int32_t n_embd, int32_t hc, int32_t B, CUstream_t stream) {
    if (B <= 0) return true;
    const uint32_t total = static_cast<uint32_t>(B * n_embd * hc);
    const uint32_t gx = (total + 255u) / 256u;
    void* params[] = {&d_emb, &d_res, &n_embd, &hc, &B};
    return launch_raw("q4_broadcast_hc_batch_f32", gx, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_shared_gate_batch(CUdeviceptr_t d_x, CUdeviceptr_t d_w_shexp, CUdeviceptr_t d_out,
                                           int32_t n_embd, int32_t B, CUstream_t stream) {
    if (B <= 0) return true;
    void* params[] = {&d_x, &d_w_shexp, &d_out, &n_embd, &B};
    return launch_raw("q4_shared_gate_batch_f32", static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_mtp_eh_pack_batch(CUdeviceptr_t d_emb, CUdeviceptr_t d_h_prev,
                                           CUdeviceptr_t d_w_enorm, CUdeviceptr_t d_w_hnorm,
                                           CUdeviceptr_t d_eh_out, int32_t n_embd, int32_t hc, int32_t B,
                                           float eps, CUstream_t stream) {
    if (B <= 0) return true;
    void* params[] = {&d_emb, &d_h_prev, &d_w_enorm, &d_w_hnorm, &d_eh_out, &n_embd, &hc, &B, &eps};
    return launch_raw("q4_mtp_eh_pack_batch_f32", static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_conv_silu_l2(CUdeviceptr_t d_qkv_8192, CUdeviceptr_t d_w_conv_4x8192,
                                          CUdeviceptr_t d_conv_hist_3x8192,
                                          CUdeviceptr_t d_q_2048, CUdeviceptr_t d_k_2048, CUdeviceptr_t d_v_4096,
                                          float eps, CUstream_t stream) {
    // Phase A: conv1d + silu + shift across 8192 channels; Phase B (second launch or same): L2-norm Q/K
    void* params[] = {&d_qkv_8192, &d_w_conv_4x8192, &d_conv_hist_3x8192, &d_q_2048, &d_k_2048, &d_v_4096, &eps};
    // 64 CTAs of 128 threads = 8192 channels (head-aligned: 16 Q + 16 K + 32 V = 64 heads of 128!)
    return launch_raw("q4_gdn_conv_silu_l2_f32", 64, 1, 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_recurrence(CUdeviceptr_t d_q_2048, CUdeviceptr_t d_k_2048, CUdeviceptr_t d_v_4096,
                                        CUdeviceptr_t d_z_4096, CUdeviceptr_t d_ba_64,
                                        CUdeviceptr_t d_dt_bias_32, CUdeviceptr_t d_ssm_a_32,
                                        CUdeviceptr_t d_ssm_norm_128, CUdeviceptr_t d_S_32x128x128,
                                        CUdeviceptr_t d_out_4096, float eps, CUstream_t stream) {
    void* params[] = {
        &d_q_2048, &d_k_2048, &d_v_4096, &d_z_4096, &d_ba_64,
        &d_dt_bias_32, &d_ssm_a_32, &d_ssm_norm_128, &d_S_32x128x128, &d_out_4096, &eps
    };
    return launch_raw("q4_gdn_recurrence_f32", 32, 1, 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_silu_mul(CUdeviceptr_t d_gate, CUdeviceptr_t d_up, CUdeviceptr_t d_out, int32_t n,
                                  CUstream_t stream) {
    const uint32_t gx = (static_cast<uint32_t>(n) + 255u) / 256u;
    void* params[] = {&d_gate, &d_up, &d_out, &n};
    return launch_raw("q4_silu_mul_f32", gx, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_silu_inplace(CUdeviceptr_t d_x, int32_t n, CUstream_t stream) {
    const uint32_t gx = (static_cast<uint32_t>(n) + 255u) / 256u;
    void* params[] = {&d_x, &n};
    return launch_raw("q4_silu_inplace_f32", gx, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_indexer_score(CUdeviceptr_t d_q, CUdeviceptr_t d_k_pool_f16, CUdeviceptr_t d_scores,
                                           int32_t n_pools, int32_t n_heads, int32_t head_dim, CUstream_t stream) {
    if (n_pools <= 0) return true;
    const uint32_t warps_per_blk = 4;
    const uint32_t gx = (static_cast<uint32_t>(n_pools) + warps_per_blk - 1) / warps_per_blk;
    void* params[] = {&d_q, &d_k_pool_f16, &d_scores, &n_pools, &n_heads, &head_dim};
    return launch_raw("q4_qsa_indexer_score_f32", gx, 1, 1, 32 * warps_per_blk, 1, 1, 0, params, stream);
}

// ============================================================================
// Phase 2 WP-B SoA & Fused Kernel Launch Wrappers
// ============================================================================

namespace {

static const char* soa_fmt_slug(GGMLType t) noexcept {
    switch (t) {
        case GGMLType::IQ3_S:   return "iq3_s";
        case GGMLType::IQ2_S:   return "iq2_s";
        case GGMLType::IQ3_XXS: return "iq3_xxs";
        case GGMLType::IQ2_XXS: return "iq2_xxs";
        case GGMLType::IQ2_XS:  return "iq2_xs";
        case GGMLType::IQ1_M:   return "iq1_m";
        case GGMLType::IQ4_XS:  return "iq4_xs";
        case GGMLType::Q4_K:    return "q4_k";
        case GGMLType::Q5_K:    return "q5_k";
        case GGMLType::Q6_K:    return "q6_k";
        case GGMLType::Q8_0:    return "q8_0";
        default:                return nullptr;
    }
}

} // namespace

bool CudaRuntime::has_soa_kernels() const noexcept {
    return ready_ && extra_modules_.count("wp_b_soa") > 0;
}

bool CudaRuntime::has_fused_kernels() const noexcept {
    return ready_ && extra_modules_.count("wp_b_fused") > 0;
}

bool CudaRuntime::launch_soa_gemm(GGMLType w_type, CUdeviceptr_t d_W_soa, CUdeviceptr_t d_X, CUdeviceptr_t d_Y,
                                  int32_t K, int32_t N, int32_t M, CUstream_t stream) {
    if (M <= 0 || N <= 0) return false;
    const char* slug = soa_fmt_slug(w_type);
    if (!slug) {
        return launch_matmul(w_type, d_W_soa, d_X, d_Y, K, N, M, stream);
    }
    const int32_t mc = (M > 4) ? 4 : M;
    char kname[64];
    std::snprintf(kname, sizeof(kname), "q4_soa_gemm_%s_m%d", slug, mc);
    const uint32_t n_strips      = (static_cast<uint32_t>(N) + 31u) / 32u;
    const uint32_t warps_per_blk = (N <= 1024) ? 1u : (N <= 2048 ? 2u : 4u);
    const uint32_t gx            = (n_strips + warps_per_blk - 1u) / warps_per_blk;
    if (M <= 4) {
        void* params[] = {&d_W_soa, &d_X, &d_Y, &K, &N};
        return launch_raw(kname, gx, 1, 1, 32u * warps_per_blk, 1, 1, 0, params, stream);
    }
    // Chunk arbitrary M > 4 into tiles of 4
    int32_t off = 0;
    while (off < M) {
        const int32_t step = (M - off >= 4) ? 4 : (M - off);
        std::snprintf(kname, sizeof(kname), "q4_soa_gemm_%s_m%d", slug, step);
        CUdeviceptr_t dx = d_X + static_cast<uint64_t>(off) * static_cast<uint64_t>(K) * sizeof(float);
        CUdeviceptr_t dy = d_Y + static_cast<uint64_t>(off) * static_cast<uint64_t>(N) * sizeof(float);
        void* params[] = {&d_W_soa, &dx, &dy, &K, &N};
        if (!launch_raw(kname, gx, 1, 1, 32u * warps_per_blk, 1, 1, 0, params, stream)) return false;
        off += step;
    }
    return true;
}

bool CudaRuntime::supports_soa_splitk(GGMLType w_type) const noexcept {
    switch (w_type) {
        case GGMLType::Q8_0:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS:
            return has_soa_kernels();
        default:
            return false;
    }
}

bool CudaRuntime::launch_soa_gemm_splitk(GGMLType w_type, CUdeviceptr_t d_W_soa, CUdeviceptr_t d_X,
                                         CUdeviceptr_t d_Y_partial, int32_t K, int32_t N, int32_t M,
                                         int32_t split_k, uint32_t warps_per_blk, CUstream_t stream) {
    if (M <= 0 || M > 4 || N <= 0 || split_k <= 0 || !supports_soa_splitk(w_type)) return false;
    const char* slug = soa_fmt_slug(w_type);
    if (!slug) return false;
    char kname[64];
    std::snprintf(kname, sizeof(kname), "q4_soa_gemm_%s_splitk_m%d", slug, M);
    if (warps_per_blk == 0u) warps_per_blk = 1u;
    const uint32_t n_strips = (static_cast<uint32_t>(N) + 31u) / 32u;
    const uint32_t gx       = (n_strips + warps_per_blk - 1u) / warps_per_blk;
    void* params[] = {&d_W_soa, &d_X, &d_Y_partial, &K, &N, &split_k};
    return launch_raw(kname, gx, static_cast<uint32_t>(split_k), 1, 32u * warps_per_blk, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_soa_fused_gate_up_splitk(GGMLType w_type, CUdeviceptr_t d_Wg_soa, CUdeviceptr_t d_Wu_soa,
                                                  CUdeviceptr_t d_X, CUdeviceptr_t d_Yg_partial,
                                                  CUdeviceptr_t d_Yu_partial, int32_t K, int32_t N, int32_t M,
                                                  int32_t split_k, uint32_t warps_per_blk, CUstream_t stream) {
    if (M <= 0 || M > 4 || N <= 0 || (N & 31) != 0 || split_k <= 0) return false;
    const char* slug = (w_type == GGMLType::Q8_0) ? "q8_0" : (w_type == GGMLType::Q4_K ? "q4_k" : nullptr);
    if (!slug) return false;
    char kname[64];
    std::snprintf(kname, sizeof(kname), "q4_soa_fused_gate_up_splitk_%s_m%d", slug, M);
    if (warps_per_blk == 0u) warps_per_blk = 1u;
    const uint32_t n_strips = static_cast<uint32_t>(N) >> 5;
    const uint32_t gx       = (n_strips + warps_per_blk - 1u) / warps_per_blk;
    void* params[] = {&d_Wg_soa, &d_Wu_soa, &d_X, &d_Yg_partial, &d_Yu_partial, &K, &N, &split_k};
    return launch_raw(kname, gx, static_cast<uint32_t>(split_k), 1, 32u * warps_per_blk, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_soa_moe_hot(GGMLType w_type,
                                     CUdeviceptr_t d_hot_w_ptrs, CUdeviceptr_t d_hot_in_idx,
                                     CUdeviceptr_t d_hot_out_idx, CUdeviceptr_t d_n_hot,
                                     CUdeviceptr_t d_X, CUdeviceptr_t d_Y,
                                     int32_t K, int32_t N, int32_t max_slots,
                                     CUstream_t stream) {
    const char* slug = soa_fmt_slug(w_type);
    if (!slug || max_slots <= 0 || N <= 0) return false;
    char kname[64];
    std::snprintf(kname, sizeof(kname), "q4_soa_moe_hot_%s", slug);
    const uint32_t n_strips      = (static_cast<uint32_t>(N) + 31u) / 32u;
    const uint32_t warps_per_blk = (N <= 1024) ? 1u : 2u;
    const uint32_t gx            = (n_strips + warps_per_blk - 1u) / warps_per_blk;
    void* params[] = {&d_hot_w_ptrs, &d_hot_in_idx, &d_hot_out_idx, &d_n_hot, &d_X, &d_Y, &K, &N};
    return launch_raw(kname, gx, static_cast<uint32_t>(max_slots), 1, 32u * warps_per_blk, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_soa_moe_hot_gate_up_swiglu(GGMLType w_type,
                                                    CUdeviceptr_t d_hot_gate_ptrs, CUdeviceptr_t d_hot_up_ptrs,
                                                    CUdeviceptr_t d_hot_in_idx, CUdeviceptr_t d_hot_out_idx,
                                                    CUdeviceptr_t d_n_hot, CUdeviceptr_t d_X, CUdeviceptr_t d_Y_hidden,
                                                    int32_t K, int32_t N, int32_t max_slots,
                                                    CUstream_t stream) {
    const char* slug = soa_fmt_slug(w_type);
    if (!slug || max_slots <= 0 || N <= 0) return false;
    char kname[64];
    std::snprintf(kname, sizeof(kname), "q4_soa_moe_hot_gate_up_swiglu_%s", slug);
    const uint32_t n_strips = (static_cast<uint32_t>(N) + 31u) / 32u;
    void* params[] = {&d_hot_gate_ptrs, &d_hot_up_ptrs, &d_hot_in_idx, &d_hot_out_idx,
                      &d_n_hot, &d_X, &d_Y_hidden, &K, &N};
    return launch_raw(kname, n_strips, static_cast<uint32_t>(max_slots), 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_splitk_reduce(CUdeviceptr_t d_Y_partial, CUdeviceptr_t d_Y_out,
                                       int32_t N, int32_t split_k, int32_t M, CUstream_t stream) {
    if (N <= 0 || split_k <= 0 || M <= 0) return false;
    const uint32_t gx = (static_cast<uint32_t>(N) + 255u) / 256u;
    void* params[] = {&d_Y_partial, &d_Y_out, &N, &split_k, &M};
    return launch_raw("q4_splitk_reduce_f32", gx, static_cast<uint32_t>(M), 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_splitk_swiglu_reduce(CUdeviceptr_t d_Yg_partial, CUdeviceptr_t d_Yu_partial,
                                              CUdeviceptr_t d_Y_out, int32_t N, int32_t split_k, int32_t M,
                                              CUstream_t stream) {
    if (N <= 0 || split_k <= 0 || M <= 0) return false;
    const uint32_t gx = (static_cast<uint32_t>(N) + 255u) / 256u;
    void* params[] = {&d_Yg_partial, &d_Yu_partial, &d_Y_out, &N, &split_k, &M};
    return launch_raw("q4_splitk_swiglu_reduce_f32", gx, static_cast<uint32_t>(M), 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_output_sliced_q6k(CUdeviceptr_t d_W_soa, CUdeviceptr_t d_X, CUdeviceptr_t d_Y_logits,
                                           int32_t K, int32_t N_total, int32_t strip_start, int32_t strip_count,
                                           CUdeviceptr_t d_perm, CUdeviceptr_t d_blk_val, CUdeviceptr_t d_blk_id,
                                           int32_t block_max_stride, int32_t slice_block_offset,
                                           int32_t M, uint32_t* out_grid_x, CUstream_t stream) {
    if (M <= 0 || M > 4 || strip_count <= 0) return false;
    char kname[64];
    std::snprintf(kname, sizeof(kname), "q4_output_sliced_q6k_m%d", M);
    const uint32_t warps_per_blk = 4u;
    const uint32_t gx = (static_cast<uint32_t>(strip_count) + warps_per_blk - 1u) / warps_per_blk;
    if (out_grid_x) *out_grid_x = gx;
    void* params[] = {
        &d_W_soa, &d_X, &d_Y_logits, &K, &N_total, &strip_start, &strip_count,
        &d_perm, &d_blk_val, &d_blk_id, &block_max_stride, &slice_block_offset
    };
    return launch_raw(kname, gx, 1, 1, 32u * warps_per_blk, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_output_argmax_finalize(CUdeviceptr_t d_blk_val, CUdeviceptr_t d_blk_id,
                                                int32_t n_blocks, int32_t M,
                                                CUdeviceptr_t d_out_toks, CUdeviceptr_t d_out_vals,
                                                CUstream_t stream) {
    void* params[] = {&d_blk_val, &d_blk_id, &n_blocks, &M, &d_out_toks, &d_out_vals};
    return launch_raw("q4_output_argmax_finalize_f32", static_cast<uint32_t>(M), 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_grouped_rmsnorm(CUdeviceptr_t d_res_hc, CUdeviceptr_t d_w_norm, CUdeviceptr_t d_xn,
                                            int32_t n_embd, int32_t hc, int32_t M, float eps, CUstream_t stream) {
    void* params[] = {&d_res_hc, &d_w_norm, &d_xn, &n_embd, &hc, &M, &eps};
    return launch_raw("q4_hc_grouped_rmsnorm_f32", static_cast<uint32_t>(hc), static_cast<uint32_t>(M), 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_scale_silu_split(CUdeviceptr_t d_lo_inj, CUdeviceptr_t d_lo_out,
                                             CUdeviceptr_t d_inject_out, int32_t n_lo, int32_t hc,
                                             int32_t n_down_out, int32_t M, CUstream_t stream) {
    void* params[] = {&d_lo_inj, &d_lo_out, &d_inject_out, &n_lo, &hc, &n_down_out, &M};
    return launch_raw("q4_hc_scale_silu_split_f32", static_cast<uint32_t>(M), 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_splitk_scale_silu_split(CUdeviceptr_t d_y_partial, CUdeviceptr_t d_lo_out,
                                                    CUdeviceptr_t d_inject_out, int32_t n_lo, int32_t hc,
                                                    int32_t n_down_out, int32_t split_k, int32_t M,
                                                    CUstream_t stream) {
    void* params[] = {&d_y_partial, &d_lo_out, &d_inject_out, &n_lo, &hc, &n_down_out, &split_k, &M};
    return launch_raw("q4_hc_splitk_scale_silu_split_f32", static_cast<uint32_t>(M), 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_mix_fused_up(GGMLType w_up_type, CUdeviceptr_t d_w_up_soa, CUdeviceptr_t d_lo,
                                         CUdeviceptr_t d_xn, CUdeviceptr_t d_mixed_out,
                                         int32_t n_lo, int32_t n_embd, int32_t hc, int32_t M, CUstream_t stream) {
    if (n_lo != 256) return false; // Hard guard: fused kernel smem_lo[256] requires n_lo == 256
    const char* kname = (w_up_type == GGMLType::Q8_0) ? "q4_hc_mix_fused_up_q8_0"
                      : (w_up_type == GGMLType::Q4_K) ? "q4_hc_mix_fused_up_q4_k" : nullptr;
    if (!kname) return false;
    const uint32_t d_strips = (static_cast<uint32_t>(n_embd) + 31u) / 32u;
    const uint32_t gx = (d_strips + 3u) / 4u; // 4 warps/CTA = 128 threads
    void* params[] = {&d_w_up_soa, &d_lo, &d_xn, &d_mixed_out, &n_lo, &n_embd, &hc, &M};
    return launch_raw(kname, gx, static_cast<uint32_t>(M), 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_hc_post_add_rmsnorm(CUdeviceptr_t d_res_hc, CUdeviceptr_t d_block_out,
                                             CUdeviceptr_t d_inject, CUdeviceptr_t d_next_w_norm,
                                             CUdeviceptr_t d_next_xn, int32_t n_embd, int32_t hc,
                                             int32_t M, float eps, CUstream_t stream) {
    void* params[] = {&d_res_hc, &d_block_out, &d_inject, &d_next_w_norm, &d_next_xn, &n_embd, &hc, &M, &eps};
    return launch_raw("q4_hc_post_add_rmsnorm_fused_f32", static_cast<uint32_t>(hc), static_cast<uint32_t>(M), 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_step_fused(CUdeviceptr_t d_qkvz, CUdeviceptr_t d_ba,
                                        CUdeviceptr_t d_ssm_conv1d, CUdeviceptr_t d_ssm_dt_bias,
                                        CUdeviceptr_t d_ssm_a, CUdeviceptr_t d_ssm_norm,
                                        CUdeviceptr_t d_S, CUdeviceptr_t d_conv_hist, CUdeviceptr_t d_out,
                                        CUdeviceptr_t d_pend_k, CUdeviceptr_t d_pend_v,
                                        CUdeviceptr_t d_pend_g, CUdeviceptr_t d_pend_beta,
                                        CUdeviceptr_t d_pend_conv_in,
                                        int32_t B, int32_t qkvz_stride, CUdeviceptr_t d_z_sep,
                                        int32_t write_state, float eps, CUstream_t stream) {
    void* params[] = {
        &d_qkvz, &d_ba, &d_ssm_conv1d, &d_ssm_dt_bias, &d_ssm_a, &d_ssm_norm,
        &d_S, &d_conv_hist, &d_out,
        &d_pend_k, &d_pend_v, &d_pend_g, &d_pend_beta, &d_pend_conv_in,
        &B, &qkvz_stride, &d_z_sep, &write_state, &eps
    };
    return launch_raw("q4_gdn_step_fused", 32, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_commit_replay(CUdeviceptr_t d_S_all, CUdeviceptr_t d_conv_hist_all,
                                           CUdeviceptr_t d_pend_k_all, CUdeviceptr_t d_pend_v_all,
                                           CUdeviceptr_t d_pend_g_all, CUdeviceptr_t d_pend_beta_all,
                                           CUdeviceptr_t d_pend_conv_all,
                                           int32_t n_gdn_layers, int32_t max_B,
                                           int32_t n_accepted_scalar, CUdeviceptr_t d_n_accepted,
                                           CUstream_t stream) {
    if (n_gdn_layers <= 0) return true;
    void* params[] = {
        &d_S_all, &d_conv_hist_all, &d_pend_k_all, &d_pend_v_all,
        &d_pend_g_all, &d_pend_beta_all, &d_pend_conv_all,
        &n_gdn_layers, &max_B, &n_accepted_scalar, &d_n_accepted
    };
    return launch_raw("q4_gdn_commit_replay", 32, static_cast<uint32_t>(n_gdn_layers), 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_prefill_prep(CUdeviceptr_t d_qkvz, CUdeviceptr_t d_ba,
                                          CUdeviceptr_t d_ssm_conv1d, CUdeviceptr_t d_ssm_dt_bias,
                                          CUdeviceptr_t d_ssm_a, CUdeviceptr_t d_conv_hist,
                                          CUdeviceptr_t d_q_out, CUdeviceptr_t d_k_out,
                                          CUdeviceptr_t d_v_out, CUdeviceptr_t d_z_out,
                                          CUdeviceptr_t d_g_exp_out, CUdeviceptr_t d_beta_out,
                                          int32_t B, int32_t qkvz_stride, CUdeviceptr_t d_z_sep,
                                          int32_t write_state, float eps, CUstream_t stream) {
    if (B <= 0) return true;
    void* params[] = {
        &d_qkvz, &d_ba, &d_ssm_conv1d, &d_ssm_dt_bias, &d_ssm_a, &d_conv_hist,
        &d_q_out, &d_k_out, &d_v_out, &d_z_out, &d_g_exp_out, &d_beta_out,
        &B, &qkvz_stride, &d_z_sep, &write_state, &eps
    };
    return launch_raw("q4_gdn_prefill_prep_f32", 64, 1, 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_prefill_col(CUdeviceptr_t d_q_in, CUdeviceptr_t d_k_in,
                                         CUdeviceptr_t d_v_in, CUdeviceptr_t d_g_exp_in,
                                         CUdeviceptr_t d_beta_in, CUdeviceptr_t d_S,
                                         CUdeviceptr_t d_raw_o_out, int32_t B,
                                         int32_t write_state, CUstream_t stream) {
    if (B <= 0) return true;
    void* params[] = {
        &d_q_in, &d_k_in, &d_v_in, &d_g_exp_in, &d_beta_in, &d_S, &d_raw_o_out, &B, &write_state
    };
    return launch_raw("q4_gdn_prefill_col_f32", 16, 32, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_prefill_chunkwy(CUdeviceptr_t d_q_in, CUdeviceptr_t d_k_in,
                                             CUdeviceptr_t d_v_in, CUdeviceptr_t d_g_exp_in,
                                             CUdeviceptr_t d_beta_in, CUdeviceptr_t d_S,
                                             CUdeviceptr_t d_raw_o_out, int32_t B,
                                             int32_t write_state, CUstream_t stream) {
    if (B <= 0) return true;
    void* params[] = {
        &d_q_in, &d_k_in, &d_v_in, &d_g_exp_in, &d_beta_in, &d_S, &d_raw_o_out, &B, &write_state
    };
    return launch_raw("q4_gdn_prefill_chunkwy_f32", 4, 32, 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_gdn_prefill_norm_gate(CUdeviceptr_t d_raw_o, CUdeviceptr_t d_z_buf,
                                               CUdeviceptr_t d_ssm_norm, CUdeviceptr_t d_out,
                                               int32_t B, int32_t z_stride, int32_t z_offset,
                                               float eps, CUstream_t stream) {
    if (B <= 0) return true;
    void* params[] = {&d_raw_o, &d_z_buf, &d_ssm_norm, &d_out, &B, &z_stride, &z_offset, &eps};
    return launch_raw("q4_gdn_prefill_norm_gate_f32", 32, static_cast<uint32_t>(B), 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_sparse_gqa_prefill_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                                    CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                                    CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                                    CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                                    int32_t tail_t1_slot_next,
                                                    int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                                    int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                                    CUdeviceptr_t d_split_scratch, int32_t M_total, CUstream_t stream) {
    if (M_total <= 0) return true;
    const uint32_t gy = static_cast<uint32_t>(n_splits > 0 ? n_splits : 1);
    const uint32_t gz = static_cast<uint32_t>((M_total + 1) / 2);
    void* params[] = {
        &d_q_cur, &d_q_gate, &d_kv_pool_t1, &d_sel_blocks, &d_sel_t1_slots, &d_n_sel,
        &d_blk_to_t1, &tail_blk_id, &tail_t1_slot, &tail_t1_slot_next,
        &base_pos, &k_top_stride, &n_splits,
        &kv_layout_mode, &d_out, &d_split_scratch, &M_total
    };
    return launch_raw("q4_qsa_sparse_gqa_prefill_f16", 2, gy, gz, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_sparse_gqa_prefill_tc_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                                       CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                                       CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                                       CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                                       int32_t tail_t1_slot_next,
                                                       int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                                       int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                                       CUdeviceptr_t d_split_scratch, int32_t M_total, CUstream_t stream) {
    if (M_total <= 0) return true;
    const uint32_t gy = static_cast<uint32_t>(n_splits > 0 ? n_splits : 1);
    const uint32_t gz = static_cast<uint32_t>((M_total + 7) / 8);
    void* params[] = {
        &d_q_cur, &d_q_gate, &d_kv_pool_t1, &d_sel_blocks, &d_sel_t1_slots, &d_n_sel,
        &d_blk_to_t1, &tail_blk_id, &tail_t1_slot, &tail_t1_slot_next,
        &base_pos, &k_top_stride, &n_splits,
        &kv_layout_mode, &d_out, &d_split_scratch, &M_total
    };
    return launch_raw("q4_qsa_sparse_gqa_prefill_tc_f16", 2, gy, gz, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_sparse_gqa_prefill_tc2q_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                                         CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                                         CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                                         CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                                         int32_t tail_t1_slot_next,
                                                         int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                                         int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                                         CUdeviceptr_t d_split_scratch, int32_t M_total, CUstream_t stream) {
    if (M_total <= 0) return true;
    const uint32_t gy = static_cast<uint32_t>(n_splits > 0 ? n_splits : 1);
    const uint32_t gz = static_cast<uint32_t>((M_total + 1) / 2);
    void* params[] = {
        &d_q_cur, &d_q_gate, &d_kv_pool_t1, &d_sel_blocks, &d_sel_t1_slots, &d_n_sel,
        &d_blk_to_t1, &tail_blk_id, &tail_t1_slot, &tail_t1_slot_next,
        &base_pos, &k_top_stride, &n_splits,
        &kv_layout_mode, &d_out, &d_split_scratch, &M_total
    };
    return launch_raw("q4_qsa_sparse_gqa_prefill_tc2q_f16", 2, gy, gz, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_argmax_f32(CUdeviceptr_t d_x, int32_t n, CUdeviceptr_t d_out_id,
                                    CUdeviceptr_t d_out_val, CUstream_t stream) {
    if (n <= 0) return false;
    void* params[] = {&d_x, &n, &d_out_id, &d_out_val};
    return launch_raw("q4_argmax_f32", 1, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_output_topk_logsumexp_f32(CUdeviceptr_t d_logits, int32_t n_vocab, int32_t k_top, int32_t M,
                                                   CUdeviceptr_t d_out_top_ids, CUdeviceptr_t d_out_top_logits,
                                                   CUdeviceptr_t d_out_log_z, CUstream_t stream) {
    if (M <= 0 || k_top <= 0 || k_top > 64) return false;
    void* params[] = {&d_logits, &n_vocab, &k_top, &M, &d_out_top_ids, &d_out_top_logits, &d_out_log_z};
    return launch_raw("q4_output_topk_logsumexp_f32", static_cast<uint32_t>(M), 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_ple_inject_fused(CUdeviceptr_t d_hidden, CUdeviceptr_t d_key_8192, CUdeviceptr_t d_val_2048,
                                          CUdeviceptr_t d_norm_key, CUdeviceptr_t d_norm_query,
                                          CUdeviceptr_t d_norm_conv, CUdeviceptr_t d_conv_w,
                                          CUdeviceptr_t d_ple_hist, CUdeviceptr_t d_pend_norm_g,
                                          CUdeviceptr_t d_conv_probe, int32_t B, int32_t write_state,
                                          float eps, CUstream_t stream) {
    void* params[] = {
        &d_hidden, &d_key_8192, &d_val_2048,
        &d_norm_key, &d_norm_query, &d_norm_conv, &d_conv_w,
        &d_ple_hist, &d_pend_norm_g, &d_conv_probe,
        &B, &write_state, &eps
    };
    return launch_raw("q4_ple_inject_fused", 4, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_ple_commit_replay(CUdeviceptr_t d_ple_hist, CUdeviceptr_t d_pend_norm_g,
                                           int32_t n_accepted_scalar, CUdeviceptr_t d_n_accepted,
                                           CUstream_t stream) {
    void* params[] = {&d_ple_hist, &d_pend_norm_g, &n_accepted_scalar, &d_n_accepted};
    return launch_raw("q4_ple_commit_replay", 32, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_indexer_append_k_f16(CUdeviceptr_t d_k_raw, CUdeviceptr_t d_idx_k_norm,
                                              CUdeviceptr_t d_tail_raw_k, CUdeviceptr_t d_recent_raw_k,
                                              CUdeviceptr_t d_pooled_keys_f16,
                                              int32_t base_pos, int32_t B, int32_t n_rot,
                                              float freq_base, float eps, CUstream_t stream) {
    void* params[] = {
        &d_k_raw, &d_idx_k_norm, &d_tail_raw_k, &d_recent_raw_k, &d_pooled_keys_f16,
        &base_pos, &B, &n_rot, &freq_base, &eps
    };
    return launch_raw("q4_indexer_append_k_f16", 1, 1, 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_restore_indexer_tail(CUdeviceptr_t d_recent_raw_k, CUdeviceptr_t d_tail_raw_k,
                                                  int32_t new_len, CUstream_t stream) {
    void* params[] = {&d_recent_raw_k, &d_tail_raw_k, &new_len};
    return launch_raw("q4_qsa_restore_indexer_tail_f32", 1, 1, 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_indexer_score_f16(CUdeviceptr_t d_q_idx, CUdeviceptr_t d_k_pool_f16,
                                               CUdeviceptr_t d_scores, int32_t base_pos, int32_t scores_stride,
                                               int32_t M, CUstream_t stream) {
    if (scores_stride <= 0 || M <= 0) return true;
    const uint32_t gx = (static_cast<uint32_t>(scores_stride) + 3u) / 4u;
    void* params[] = {&d_q_idx, &d_k_pool_f16, &d_scores, &base_pos, &scores_stride, &M};
    return launch_raw("q4_qsa_indexer_score_f16", gx, static_cast<uint32_t>(M), 1, 128, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_indexer_topk_fused(CUdeviceptr_t d_scores, int32_t base_pos, int32_t scores_stride,
                                                int32_t k_top, int32_t M, CUdeviceptr_t d_out_block_ids,
                                                CUdeviceptr_t d_out_n_selected, CUstream_t stream) {
    void* params[] = {&d_scores, &base_pos, &scores_stride, &k_top, &M, &d_out_block_ids, &d_out_n_selected};
    return launch_raw("q4_qsa_indexer_topk_fused", static_cast<uint32_t>(M), 1, 1, 512, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_imrope_rmsnorm_heads(CUdeviceptr_t d_heads, CUdeviceptr_t d_w_norm,
                                              int32_t n_heads, int32_t head_dim, int32_t base_pos,
                                              int32_t n_rot, float freq_base, float eps, int32_t M,
                                              CUstream_t stream) {
    void* params[] = {&d_heads, &d_w_norm, &n_heads, &head_dim, &base_pos, &n_rot, &freq_base, &eps};
    return launch_raw("q4_imrope_rmsnorm_heads_f32", static_cast<uint32_t>(n_heads), static_cast<uint32_t>(M), 1,
                      static_cast<uint32_t>(head_dim), 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_imrope_qknorm_fused(CUdeviceptr_t d_q_full, CUdeviceptr_t d_k_in, CUdeviceptr_t d_v_in,
                                             CUdeviceptr_t d_w_q_norm, CUdeviceptr_t d_w_k_norm,
                                             CUdeviceptr_t d_q_out, CUdeviceptr_t d_gate_out, CUdeviceptr_t d_k_out,
                                             CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_blk_to_t1,
                                             int32_t kv_layout_mode, int32_t n_head, int32_t n_head_kv,
                                             int32_t head_dim, int32_t base_pos, int32_t n_rot,
                                             float freq_base, float eps, int32_t M, CUstream_t stream) {
    void* params[] = {
        &d_q_full, &d_k_in, &d_v_in, &d_w_q_norm, &d_w_k_norm,
        &d_q_out, &d_gate_out, &d_k_out, &d_kv_pool_t1, &d_blk_to_t1,
        &kv_layout_mode, &n_head, &n_head_kv, &head_dim, &base_pos, &n_rot, &freq_base, &eps
    };
    return launch_raw("q4_imrope_qknorm_fused", static_cast<uint32_t>(n_head + n_head_kv),
                      static_cast<uint32_t>(M), 1, static_cast<uint32_t>(head_dim), 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_sparse_gqa_f16(CUdeviceptr_t d_q_cur, CUdeviceptr_t d_q_gate,
                                            CUdeviceptr_t d_kv_pool_t1, CUdeviceptr_t d_sel_blocks,
                                            CUdeviceptr_t d_sel_t1_slots, CUdeviceptr_t d_n_sel,
                                            CUdeviceptr_t d_blk_to_t1, int32_t tail_blk_id, int32_t tail_t1_slot,
                                            int32_t tail_t1_slot_next,
                                            int32_t base_pos, int32_t k_top_stride, int32_t n_splits,
                                            int32_t kv_layout_mode, CUdeviceptr_t d_out,
                                            CUdeviceptr_t d_split_scratch, int32_t M, CUstream_t stream) {
    void* params[] = {
        &d_q_cur, &d_q_gate, &d_kv_pool_t1, &d_sel_blocks, &d_sel_t1_slots, &d_n_sel,
        &d_blk_to_t1, &tail_blk_id, &tail_t1_slot, &tail_t1_slot_next,
        &base_pos, &k_top_stride, &n_splits,
        &kv_layout_mode, &d_out, &d_split_scratch
    };
    return launch_raw("q4_qsa_sparse_gqa_f16", 2, static_cast<uint32_t>(n_splits), static_cast<uint32_t>(M),
                      256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_qsa_split_kv_merge(CUdeviceptr_t d_split_scratch, CUdeviceptr_t d_q_gate,
                                            CUdeviceptr_t d_out, int32_t n_splits, int32_t M, CUstream_t stream) {
    void* params[] = {&d_split_scratch, &d_q_gate, &d_out, &n_splits, &M};
    return launch_raw("q4_qsa_split_kv_merge_f32", 16, static_cast<uint32_t>(M), 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_moe_router_gemv_topk8_f32(CUdeviceptr_t d_w_router, CUdeviceptr_t d_router_logits,
                                                   CUdeviceptr_t d_arrive_counter,
                                                   int32_t n_embd, int32_t n_expert, int32_t k_used, int32_t M,
                                                   CUdeviceptr_t d_top_ids, CUdeviceptr_t d_top_w,
                                                   CUdeviceptr_t d_x_in, CUdeviceptr_t d_w_shexp_gate, CUdeviceptr_t d_shared_gate,
                                                   CUdeviceptr_t d_hot_gate_ptrs, CUdeviceptr_t d_hot_up_ptrs, CUdeviceptr_t d_hot_down_ptrs,
                                                   CUdeviceptr_t d_hot_gate_list, CUdeviceptr_t d_hot_up_list, CUdeviceptr_t d_hot_down_list,
                                                   CUdeviceptr_t d_hot_tok_list, CUdeviceptr_t d_hot_slot_list, CUdeviceptr_t d_hot_out_rank,
                                                   CUdeviceptr_t d_n_hot, CUdeviceptr_t d_slot_cold_job,
                                                   CUdeviceptr_t d_doorbell_ptr, CUdeviceptr_t d_seq_counter,
                                                   CUdeviceptr_t d_expected_done,
                                                   uint32_t layer_idx, uint32_t use_soa_flag, uint32_t use_vnni_flag,
                                                   CUstream_t stream) {
    const uint32_t gx = (d_arrive_counter != 0 && n_expert > 8)
                            ? std::min<uint32_t>(32u, (static_cast<uint32_t>(n_expert) + 7u) / 8u)
                            : 1u;
    void* params[] = {
        &d_w_router, &d_router_logits, &d_arrive_counter,
        &n_embd, &n_expert, &k_used, &M, &d_top_ids, &d_top_w,
        &d_x_in, &d_w_shexp_gate, &d_shared_gate,
        &d_hot_gate_ptrs, &d_hot_up_ptrs, &d_hot_down_ptrs,
        &d_hot_gate_list, &d_hot_up_list, &d_hot_down_list,
        &d_hot_tok_list, &d_hot_slot_list, &d_hot_out_rank,
        &d_n_hot, &d_slot_cold_job,
        &d_doorbell_ptr, &d_seq_counter, &d_expected_done,
        &layer_idx, &use_soa_flag, &use_vnni_flag
    };
    return launch_raw("q4_moe_router_gemv_topk8_f32", gx, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_moe_router_topk8(CUdeviceptr_t d_router_logits, int32_t n_expert, int32_t k_used, int32_t M,
                                          CUdeviceptr_t d_top_ids, CUdeviceptr_t d_top_w,
                                          CUdeviceptr_t d_x_in, CUdeviceptr_t d_w_shexp_gate, CUdeviceptr_t d_shared_gate,
                                          CUdeviceptr_t d_hot_gate_ptrs, CUdeviceptr_t d_hot_up_ptrs, CUdeviceptr_t d_hot_down_ptrs,
                                          CUdeviceptr_t d_hot_gate_list, CUdeviceptr_t d_hot_up_list, CUdeviceptr_t d_hot_down_list,
                                          CUdeviceptr_t d_hot_tok_list, CUdeviceptr_t d_hot_slot_list, CUdeviceptr_t d_hot_out_rank,
                                          CUdeviceptr_t d_n_hot, CUdeviceptr_t d_slot_cold_job,
                                          CUdeviceptr_t d_doorbell_ptr, CUdeviceptr_t d_seq_counter,
                                          CUdeviceptr_t d_expected_done,
                                          uint32_t layer_idx, uint32_t use_soa_flag, uint32_t use_vnni_flag,
                                          CUstream_t stream) {
    void* params[] = {
        &d_router_logits, &n_expert, &k_used, &M, &d_top_ids, &d_top_w,
        &d_x_in, &d_w_shexp_gate, &d_shared_gate,
        &d_hot_gate_ptrs, &d_hot_up_ptrs, &d_hot_down_ptrs,
        &d_hot_gate_list, &d_hot_up_list, &d_hot_down_list,
        &d_hot_tok_list, &d_hot_slot_list, &d_hot_out_rank,
        &d_n_hot, &d_slot_cold_job,
        &d_doorbell_ptr, &d_seq_counter, &d_expected_done,
        &layer_idx, &use_soa_flag, &use_vnni_flag
    };
    return launch_raw("q4_moe_router_topk8", 1, 1, 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_swiglu_indirect(CUdeviceptr_t d_gate, CUdeviceptr_t d_up, CUdeviceptr_t d_out,
                                         CUdeviceptr_t d_n_hot, int32_t n_ff, int32_t max_slots,
                                         CUstream_t stream) {
    const uint32_t gx = (static_cast<uint32_t>(n_ff) + 255u) / 256u;
    void* params[] = {&d_gate, &d_up, &d_out, &d_n_hot, &n_ff};
    return launch_raw("q4_swiglu_indirect_fused", gx, static_cast<uint32_t>(max_slots), 1, 256, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_doorbell_wait(CUdeviceptr_t d_doorbell_ptr, CUdeviceptr_t d_expected_done,
                                       uint64_t timeout_cycles, CUdeviceptr_t d_timeout_flag,
                                       CUstream_t stream) {
    void* params[] = {&d_doorbell_ptr, &d_expected_done, &timeout_cycles, &d_timeout_flag};
    return launch_raw("q4_doorbell_wait_cpu_done", 1, 1, 1, 1, 1, 1, 0, params, stream);
}

bool CudaRuntime::launch_moe_accum_fixed_order(CUdeviceptr_t d_shared_out, CUdeviceptr_t d_shared_gate,
                                               CUdeviceptr_t d_gpu_exp_outs, CUdeviceptr_t d_doorbell_ptr,
                                               CUdeviceptr_t d_slot_cold_job, CUdeviceptr_t d_top_w,
                                               CUdeviceptr_t d_out, int32_t n_embd, int32_t k_used, int32_t M,
                                               CUstream_t stream) {
    const uint32_t gx = (static_cast<uint32_t>(n_embd) + 255u) / 256u;
    void* params[] = {
        &d_shared_out, &d_shared_gate, &d_gpu_exp_outs, &d_doorbell_ptr,
        &d_slot_cold_job, &d_top_w, &d_out, &n_embd, &k_used, &M
    };
    return launch_raw("q4_moe_accum_fixed_order", gx, static_cast<uint32_t>(M), 1, 256, 1, 1, 0, params, stream);
}

} // namespace qwen4
