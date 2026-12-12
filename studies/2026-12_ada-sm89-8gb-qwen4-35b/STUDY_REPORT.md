# Study 01: Pushing `Qwen4-35B-A3B` + `40.96 GB` N-gram + `1M` Exact FP16 Context to Silicon Limits on an 8 GiB RTX 4060 (WDDM)

- **Date**: December 11–12, 2026
- **Status**: `final_certified` (`WAVE6_FINAL_AUDIT: [APPROVE]`)
- **Testbed**: Single consumer desktop — NVIDIA RTX 4060 `8 GiB` Ada (`sm_89`, WDDM `572.16`), Intel Core i5-14600KF (`6P+8E`, 14C/20T), `32 GiB` DDR5-6000, PCIe 4.0×8 (`12.60 GB/s` single DMA), `2 TB` PCIe 4.0 NVMe (`7.04 GB/s` Direct-IO), Windows 11.
- **Target Model**: `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS` `15.54 GB` + lossless `40.96 GB` BF16 external N-gram table + official MTP speculative head).
- **Reference Baseline**: Official `llama.cpp b13171` (same weights, same 5-domain prompts, same-denominator metrics, same thermal band `|ΔT| <= 1.61 °C`).

---

## 1. Research Question

Can a **zero-framework-dependency native C++20/CUDA engine** compiled specifically for a constrained `8 GiB` consumer WDDM GPU overcome the three walls of large sparse MoE inference—(1) heterogeneous VRAM/DDR5/PCIe bandwidth mismatch, (2) Windows WDDM preemption & OS page-cache thrashing on a `40.96 GB` external lookup table, and (3) `1M`-token exact FP16 KV scaling—**without degrading numerical precision by even a single routing cliff**?

## 2. 5D Silicon Survey (Measured Physical Ceilings)

Before writing a single kernel, I measured all five hardware subsystems ([data/hardware_ledger.json](data/hardware_ledger.json)):

1. **VRAM & L2**: `255.1 GB/s` sustained read past L2 (`P2 8250 MHz`), `857–964 GB/s` inside the `24 MiB` L2 cache.
2. **Compute Ladder**: `FP32 12.59` → `BF16(F32) 27.27` → `FP8(F32) 53.13` → `FP8(F16) 105.06` TFLOPS → `INT8 107.75` TOPS (Ada `sm_89` has no native NVFP4).
3. **Hybrid CPU (`6P+8E`)**: `14T` physical-core DDR5 bandwidth `74.1–78.7 GB/s`; single P-core outperforms E-core by `2.22×`.
4. **PCIe & Storage**: `Gen4×8` with **`ASYNC_ENGINE_COUNT = 1`** (`12.60 GB/s` shared bidirectional—no full-duplex H2D+D2H); NVMe Direct-IO `4K QD=16 77.1 µs`, sequential `7.035 GB/s`.
5. **WDDM Overhead**: Single kernels `>= 2.0 ms` hit Win11 `200 Hz` desktop preemption; bare kernel launch costs `7.12 µs` vs **`0.638 µs`** inside static CUDA Graphs (`11.2×` reduction).

## 3. Core Systems & Kernel Breakthroughs

1. **Silicon-Matched 0-ULP Dual Representation (`.q4pack v2` ⊔ `NCL-4`)**:
   - In VRAM, cold-to-hot residency is limited strictly by bytes per expert; `.q4pack v2` packs weights into `128 B`-aligned SoA with `0` size inflation.
   - In RAM, `IQ3_S`'s 16-entry codebook obeys an exact `2n - 15` (`0-ULP`) linear formula. Pre-expanding cold RAM experts into `NCL-4` 4-bit nibbles replaces slow AVX2 `vgather` lookups with pure SIMD FMA, lifting effective DDR5 bandwidth from **`25.1` to `~67 GB/s`** (`2.67×`), while remaining directly readable by GPU kernels (`FmtNCL4`).
2. **Non-Duplicate `VRAM_HOT ⊔ RAM_COLD` & Deterministic Online Promotion**:
   - Eliminating redundant copies frees gigabytes of RAM for `NCL-4` and Tier-2 KV. Removing static test-domain priors (`q4ep`) and replacing them with deterministic epoch-boundary promotion (`DYN_EPOCH = 16`) raised unseen hold-out throughput **`+24.2%` E2E** while keeping greedy MTP **`100.00% BIT-EXACT`** across 16 promotion epochs.
3. **Ada `sm_89` Constant-Cache Elimination & `0`-Spill Single-Buffer Kernels**:
   - `cuobjdump --dump-sass` revealed that per-lane dequant lookup tables placed in `__constant__` compiled to `LDC c[0x3]`, causing 32-way warp serialization. Moving LUTs to `__device__` and cooperatively loading them via `LDG.E.128 → STS.128` into `__shared__` eliminated every `c[0x3]` instruction while keeping `0 B` stack frames and `0` register spills.
   - For block-sparse attention (`Top-512`), `8Q` merging inflated the sparse block union to `~1,500` blocks and `4Q` spilled `272 B` of stack; **`2Q×8H`** achieved the exact roofline optimum.
4. **Heterogeneous Crossover (`B_cross ≈ 480 tok`)**:
   - At `B <= 128` (decode / small incremental prefill), cold experts stay in DDR5 and compute in place on `14T` physical CPU cores (`2.2:1` P:E asymmetric split), crossing PCIe only with `12 KiB/layer` activations.
   - At `B >= 2,048` (large cold prefill), amortizing PCIe transfer over `64–128` tokens per expert via ping-pong double buffers into GPU `BF16-TC` runs **`~4×` faster** than CPU execution.
5. **Native `1M` Exact FP16 3-Tier NVMe KV + Unified `double fmod` IMRoPE**:
   - An `8.0×` lossless pooled sparse indexer consumes only `640 MiB` at `1M` tokens. Immutable `8 KiB` dual-sector KV blocks spill cleanly across `VRAM ↔ RAM ↔ Win32 IOCP NVMe` (`FILE_FLAG_NO_BUFFERING|OVERLAPPED`), paired with coupled VRAM-shrink eviction locking `RSS <= 13.50 GiB` and `32 MiB` Direct-IO `tok_embd`.
   - Unifying CPU and GPU IMRoPE phase computation with `double fmod` reduced `1M`-position phase error to `0.000013°`, unlocking **`1M (1,047,451 tok)` 5-needle NIAH `5/5 (100.00%)`**.
6. **Production Serving Closure (Protected Prefix Cache + Stochastic MTP + Zero-Crate Pure-Rust Gateway)**:
   - Profiling a real multi-turn `18.4K` agent workload caught a `5.42 s` TTFT regression: dense decode checkpoints (`stride = 64`) wrapped a 4-slot ring during an `875`-token reply and evicted `prefill_end`. Pinning the system anchor (`is_anchor`), protecting the latest `prefill_end` (`is_turn_start`), widening stride to `512`, and expanding to `6` slots cut TTFT to **`475 ms` (`99.9%` hit)**.
   - Replacing greedy-only MTP with zero-alloc Top-K/P + batched Leviathan rejection sampling preserved unbiased `temperature > 0` output at `94.3%` of greedy throughput (`53.5 tok/s`, `80%` MTP acceptance).
   - A companion **`603.5 KiB` zero-crate pure-Rust gateway** (`4.86 MiB` RSS) adds OpenAI Chat, OpenAI Responses (13 SSE events + `previous_response_id`), Anthropic Messages (`/count_tokens`, `thinking_delta`, `signature_delta`), `16,384` default output budget, immediate `stop`/disconnect upstream abort, and TOML hot-reload with syntax-error rollback.

## 4. Certified Summary vs. `llama.cpp b13171`

All speedups strictly observe **Guardrail A** (same-denominator `Pred Core / E2E` only) and **Guardrail B** (`--expert-prior none`, `--prefill-tc fp32` default, `|ΔT| <= 1.61 °C`). See [data/certified_benchmarks.json](data/certified_benchmarks.json) and [WAVE6_REDTEAM_AUDIT.md](WAVE6_REDTEAM_AUDIT.md) for the complete gate-by-gate breakdown.

## 5. Seven Falsified Hypotheses

Every killed optimization (`--cpu-vnni`/`INT16`, `20/20` thread spinning, `__constant__` LUTs, `smem[2]`/`4Q`/`8Q`, `selective_bf16` at `1M`, static `q4ep` prior, OS `mmap` & stripped `Pure Core` speedup inflation) is documented with failure metrics in [../../knowledge/FALSIFIED_IDEAS.md](../../knowledge/FALSIFIED_IDEAS.md).
