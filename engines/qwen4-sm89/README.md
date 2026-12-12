# `engines/qwen4-sm89` — Zero-Dependency Native C++20/CUDA Engine (Ada `sm_89`)

This directory contains the first specialized runtime in **`tLLM`**: a zero-framework-dependency single-binary C++20/CUDA engine targeting **`Qwen4-35B-A3B`** (`GSQ-RCO-IQ3_XXS` + `40.96 GB` external BF16 N-gram table + MTP) on **Windows 11 WDDM + RTX 4060 8 GiB Ada (`sm_89`) + Hybrid P+E CPU + 32 GiB DDR5 + NVMe**.

## Zero-Dependency Binary Guarantee

Compiled PE32+ imports contain only `WS2_32.dll`, `KERNEL32.dll`, and Windows UCRT (dynamically loading `nvcuda.dll` at runtime). Zero `llama.cpp`, `ggml`, `cudart`, `cuBLAS`, or Python runtime dependencies.

## Source Layout

| Directory / File | Responsibility |
|---|---|
| `kernels/qwen4_sm89*.cu` | Standalone Ada `sm_89` CUDA kernels (`0 B` SASS stack frame, `0` spill, `0` `LDC c[0x3]` LUT serialization, `2Q×8H` block-sparse attention, optional `BF16-TC` prefill) |
| `src/q4pack.cpp` | Silicon-matched `.q4pack v2` (`128 B` VRAM SoA) & `NCL-4` (`0-ULP` linear RAM nibble) repacker |
| `src/ops_cpu_avx2.cpp` | AVX2/FMA/F16C `NCL-4` & FP32-activation cold-expert microkernels (`67 GB/s` DDR5) |
| `src/het_pool.cpp` | Non-duplicate `VRAM_HOT ⊔ RAM_COLD` partitioning + deterministic epoch-boundary promotion |
| `src/kv_cache_tiered.cpp` | Native `1M` exact FP16 3-tier NVMe KV (`8.0×` lossless pooled indexer + `8 KiB` dual-sector Direct-IO) |
| `src/ple_ngram_iocp.cpp` | Win32 `FILE_FLAG_NO_BUFFERING\|OVERLAPPED` IOCP Direct-IO for `40.96 GB` external N-gram table |
| `src/prefill_sched.cpp` | Heterogeneous crossover scheduler (`B_cross ≈ 480 tok`, ping-pong PCIe streaming + CPU tail offloading) |
| `src/mtp_shortlist.cpp` | `100%` lossless greedy MTP + zero-alloc batched Leviathan unbiased stochastic MTP (`T > 0`) |
| `src/model.cpp`, `src/http_server.cpp` | Full forward/serve orchestration, 3-tier protected prefix cache (`--prefix-ckpts 6`), native HTTP/JSON API |
| `tests/test_*.cpp` | 5 offline C++20 unit test suites (`50/50` tests passing without requiring 56 GB weights) |

## Building on Windows (`llvm-mingw clang++` + WSL2 `nvcc`)

```powershell
# Compile standalone sm_89 PTX/cubin + qwen4-native.exe + all 5 C++20 test suites and run tests
powershell -NoProfile -ExecutionPolicy Bypass -File .\build_windows.ps1 -RunTests

# Fast host-code rebuild reusing previously compiled build/kernels_sm89_ptx.h
powershell -NoProfile -ExecutionPolicy Bypass -File .\build_windows.ps1 -ReusePtx -RunTests
```

## Example Server Launch (`512K` Daily Interactive Profile)

```powershell
.\build\qwen4-native.exe --serve --host 127.0.0.1 --port 18088 `
  --model .\models\Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf `
  --ple .\models\Qwen4-35B-A3B-ngram-BF16.gguf `
  --vram-budget-mb 5800 --ctx 524288 --prefix-ckpts 6 `
  --expert-prior none --dynamic-promote on `
  --prefill-tc selective_bf16 --mtp on --mtp-draft-max 2 --mtp-shortlist-k 32768
```

> **Precision Note**: For research benchmarking or `1M` context (`--ctx 1048576`), keep the strict default `--prefill-tc fp32` (see [../../knowledge/FALSIFIED_IDEAS.md](../../knowledge/FALSIFIED_IDEAS.md) item **F-05**).
