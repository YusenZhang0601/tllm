# Architecture

General-purpose inference frameworks optimize for broad model coverage. On an 8 GB consumer GPU where every megabyte of VRAM, every GB/s of DDR5, and every microsecond of Windows WDDM launch latency counts, carrying unused model layers and dynamic dispatch glue adds real overhead.

`tLLM` takes the opposite approach: **reuse code at the source level, compile lean target-specific binaries, and drive runtime policy from hot-reloadable config files**.

## 1. Modular Source, Lean Binaries

- **Shared building blocks in source**: quantization repacking (`.q4pack v2`, `NCL-4`), Win32 Direct-IO external tables, 3-tier `8 KB` dual-sector FP16 KV caching, 3-tier prefix-cache snapshots, batched Leviathan stochastic MTP, and the pure-Rust protocol gateway are kept cleanly decoupled.
- **Specialized binaries**: each model family / GPU generation links only what it executes (`engines/qwen4-sm89/` compiles to `9.6 MB` with dynamic `nvcuda.dll` only—no `cudart`, `cuBLAS`, `ggml`, or Python). Fundamentally different model architectures get their own small binary instead of turning one executable into a kitchen sink.
- **Optional modalities**: future vision/audio projectors (`mmproj`) will load as isolated sidecars so pure-text serving carries zero extra VRAM footprint.

## 2. Hot Control Plane vs. Cold Memory Layout

| Class | Examples | Reload Policy | Why |
|---|---|---|---|
| **Hot controls** | Protocol mapping, `default_max_tokens`, sampling defaults, `prefill_tc` mode, MTP depth/shortlist, dynamic promotion | **Hot-reload without restart** (`gateway.toml` polled every 1 s + `POST /admin/reload`; invalid config keeps the previous live config) | Fast iteration without evicting resident VRAM weights |
| **Cold memory layout** | VRAM expert budget (`5800M` vs `4500M`), KV context cap (`36K` / `512K` / `1M`), pinned host slab sizing, `NCL-4` RAM allocation | **Process restart** | Fixed slab layout avoids WDDM fragmentation and keeps shared-VRAM spillover at `0 MB` |

## 3. Engine Core vs. Pure-Rust Gateway

The C++20/CUDA engine speaks a small native HTTP/JSON protocol focused strictly on token execution, prefix caching, and metrics. All API compatibility lives in the model-agnostic zero-crate Rust gateway (`gateway/tri-protocol-rs/`, `603 KB`, `4.9 MB` RSS):

- OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`, 13 SSE event types + `previous_response_id`), and Anthropic Messages (`/v1/messages` + real-tokenizer `/v1/messages/count_tokens`).
- Default thinking-model budget `16,384` (auto-clamped to remaining context only when omitted; explicit client `max_tokens` is never artificially capped).
- `TCP_NODELAY`, OS-entropy random seeds, and immediate upstream inference cancel on `stop` sequences or client disconnect.

## 4. Separating Physical Limits from Engineering Waste

Before calling any kernel "fast enough," I sort bottlenecks into three buckets:

1. **Hardware limits**: `255.1 GB/s` VRAM, `74–79 GB/s` DDR5, `12.60 GB/s` PCIe 4.0×8, `7.04 GB/s` NVMe, `200 Hz` WDDM scheduling quanta. Only new silicon moves these.
2. **Model structure**: active parameters per token, KV bytes per token, router sparsity, and draft-head acceptance. Base pretraining is out of consumer scope, but smaller auxiliary modules (`0.4B` MTP drafter retraining, LoRA, quantization calibration) fit on a single `16 GB` GPU.
3. **Implementation overhead**: redundant copies, register spills, constant-cache stalls, thread starvation, prefix-cache eviction bugs, and serial I/O. Everything here can be fixed in code.
