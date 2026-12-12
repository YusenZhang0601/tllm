# Architecture Philosophy

Generic open-source inference frameworks optimize for universal model coverage. On consumer hardware where every megabyte of VRAM, every GB/s of DDR5, and every microsecond of WDDM kernel launch matters, carrying dozens of unused model architectures, dynamic dispatch layers, and heavy runtime dependencies imposes a structural tax.

**`tLLM`** takes the opposite first-principles approach: **composable source building blocks → compile-time trimmed specialized runtimes + hot-reloadable configuration**.

## 1. Source-Level Reuse × Ultra-Lean Specialized Runtimes

- **Maximize reuse in source**: Low-level primitives—silicon-matched quantization repacking (`.q4pack v2`, `NCL-4`), Win32 Direct-IO external tables, 3-tier `8 KiB` dual-sector FP16 KV caching, 3-tier protected prefix-cache snapshots, unbiased batched Leviathan stochastic MTP, zero-crate pure-Rust protocol translation, and red-team verification harnesses—are engineered as decoupled, composable modules.
- **Zero monolithic runtime bloat**: For each target model family and GPU generation, I select only the building blocks that model actually executes, add minimal silicon-specific kernels, and compile an ultra-lean single binary (e.g., `engines/qwen4-sm89/` compiles to `9.59 MiB` with dynamic `nvcuda.dll` only—zero `cudart`, `cuBLAS`, `ggml`, or Python). When a new model has a fundamentally different architecture, it compiles into its own lean binary rather than bloating existing runtimes.
- **On-demand modality isolation**: Future vision/audio extensions (e.g., `mmproj`) are planned as isolated opt-in sidecars so pure-text serving pays zero resident VRAM or launch overhead.

## 2. Config-Driven Control Plane (Hot vs. Cold Parameter Boundary)

Both the companion gateway and the inference engine separate runtime behavior cleanly into two parameter classes:

| Parameter Class | Examples | Reload Policy | Rationale |
|---|---|---|---|
| **Hot control-plane parameters** | Protocol mapping, `default_max_tokens`, sampling defaults, `prefill_tc` mode (`fp32` / `split_bf16` / `selective_bf16`), MTP depth/shortlist, dynamic promotion switch | **Zero-downtime hot-reload** (e.g., `qwen4-gateway.toml` polled every 1 s + `POST /admin/reload`; syntax/validation errors automatically retain the previous valid config) | Instant iteration without recompiling binaries or evicting resident VRAM weights |
| **Cold memory-topology parameters** | VRAM expert-cache budget (`5800M` vs `4500M`), KV physical context cap (`36K` vs `512K` vs `1M`), pinned host slab sizing, `NCL-4` RAM allocation | **Process restart required** | Static slab layout prevents WDDM VRAM fragmentation and keeps shared-VRAM spillover at `0.0 MiB` |

## 3. Clean Separation: Engine Core vs. Pure-Rust Companion Gateway

The C++20/CUDA engine exposes a lean native HTTP/JSON interface focused exclusively on deterministic token execution, prefix caching, and telemetry. All external API ergonomics live in the model-agnostic zero-crate Rust companion gateway (`gateway/tri-protocol-rs/`, `603.5 KiB`, `4.86 MiB` RSS):

- Native **OpenAI Chat Completions** (`/v1/chat/completions`), **OpenAI Responses** (`/v1/responses`, 13 typed SSE events + `previous_response_id` state chaining), and **Anthropic Messages** (`/v1/messages` + real-tokenizer `/v1/messages/count_tokens`, `thinking_delta`, `signature_delta`, `cache_read_input_tokens`);
- Default thinking-model output budget `16,384` (auto-clamped to remaining context only when omitted; never artificially capping explicit client `max_tokens`);
- `TCP_NODELAY`, OS-entropy true random seeds, and immediate upstream inference abort upon `stop` sequences or client disconnect.

## 4. Three-Tier Ceiling Accounting & Extensibility to Fine-Tuning

Before declaring any bottleneck "done," I separate every limit into three distinct tiers:

1. **Physical wall**: Silicon bandwidth (`255.1 GB/s` VRAM, `74–79 GB/s` DDR5, `12.60 GB/s` PCIe 4.0×8, `7.04 GB/s` NVMe), Tensor Core TFLOPS, and OS scheduling quanta (`200 Hz` WDDM). Movable only by changing hardware.
2. **Conditional model wall**: Active parameters per token, KV bytes per token, router sparsity, and draft-head acceptance rate. Base-model pretraining is out of consumer scope, but auxiliary modules (`0.4B` MTP drafter retraining, LoRA/QLoRA, quantization calibration) are directly movable on consumer `16 GiB+` hardware—and `tLLM`'s repository structure, hardware ledger, and precision gates are designed to expand smoothly from **inference → lightweight fine-tuning** without restructuring.
3. **Engineering waste**: Redundant copies, register spills, constant-cache serialization, thread starvation, prefix-cache eviction bugs, and serial I/O. Every one of these must be eliminated.
