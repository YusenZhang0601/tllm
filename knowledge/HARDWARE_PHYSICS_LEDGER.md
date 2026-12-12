# Hardware Physics, Precision, Operator & Config-Coupling Ledger

This is **`tLLM`'s living cross-hardware scientific ledger**. Every constant, causal law, and configuration interaction below is bound to real silicon measurements and explicit validity boundaries. As I survey new hardware (`sm_120` Blackwell), new operators, or future fine-tuning workloads, new rows are appended in the format: **Measured Constants → Physical Causality → Config Coupling → Failure Boundary**.

---

## 1. Measured Hardware Physics Matrix

| Dimension | Study 01: RTX 4060 `8 GiB` Ada (`sm_89`) `[Measured]` | Study 02 (Next): RTX 5060 Ti `16 GiB` Blackwell (`sm_120`) |
|---|---|---|
| **Role** | `8 GiB` consumer extreme benchmark & daily serving reference | Next primary cross-generation R&D testbed |
| **Sustained VRAM Bandwidth (past L2)** | **`255.1 GB/s`** (P2 `8250 MHz`; inside `24 MiB` L2: `857–964 GB/s`) | *Pending Phase 0 5D survey (GDDR7)* |
| **Compute Ladder (TFLOPS / TOPS)** | `FP32 12.59` · `BF16(F32) 27.27` · `FP8(F32) 53.13` · `FP8(F16) 105.06` · **`INT8 107.75 TOPS`** (no native NVFP4) | *Pending Phase 0 survey (incl. native FP8 / NVFP4)* |
| **Host CPU & DDR5** | Intel i5-14600KF `6P+8E` (`14T` DDR5 `74.1–78.7 GB/s`, `1T_P:1T_E = 2.22×`); `32 GiB` (`<= 13.50 GiB` RSS guard) | Intel i7-14700F `8P+12E` (`28T`); `64 GiB` DDR5 (*pending*) |
| **PCIe & NVMe Direct-IO** | PCIe `Gen4×8` single DMA engine (`12.60 GB/s` shared bidirectional, no full duplex); NVMe `4K QD=16 77.1 µs`, seq **`7.035 GB/s`** | ~`1.9 TB` NVMe (*pending PCIe/Direct-IO survey*) |
| **OS / Driver Preemption Boundary** | Windows 11 WDDM (`200 Hz` desktop): single kernel `>= 2.0 ms` hits preemption cliff; bare launch `7.12 µs` vs CUDA Graph **`0.638 µs`** | Windows 11 native WDDM (*pending*) |

---

## 2. Precision × Compute × PPL/KL Causal Laws

1. **Why a single GPU has an `8×+` compute spread across precisions—and when it actually pays off**:
   - `FP32` executes on scalar CUDA cores while lower precisions execute on dedicated Tensor Cores; multiplier transistor area scales roughly quadratically with mantissa width, yielding `FP32 12.6 → BF16 27.3 → FP8 53.1/105.1 → INT8 107.8` on RTX 4060.
   - **High TFLOPS only materializes in the compute-bound regime (Prefill / large batches)**. Single-stream decode (`B = 1..4`) has arithmetic intensity `~2.9 FLOPs/byte`, completely pinned by memory bandwidth—lowering compute precision **cannot speed up decode**.
2. **Weight quantization (`W_low`) ≠ activation/accumulator precision (`A_low`)**:
   - Offline-calibrated low-bit weights (e.g., `GSQ-RCO-IQ3_XXS` at `3.25 bpw`) already sit near the model's quantization error floor, while sensitive tensors (Router/Norm `FP32`, shared experts `Q8_0`, LM Head `Q6_K`, KV/N-gram `BF16`) stay high precision.
   - Runtime activations exhibit extreme channel outliers (up to `±120,000` in the same vector), undergo `2,048`-term signed cancellation, and drive 40 layers of `256-choose-8` **discrete Top-K routing cliffs**. Quantizing activations on top of 3-bit weights injects secondary noise that flips discrete expert selection.
   - **Empirical proof on identical `IQ3_XXS` weights (`[Measured]`)**:
     - *Decode*: Full `FP32` activations beat `llama.cpp Q8_1` activations by **`-23.73%` prose PPL**; enabling `INT16` CPU shortcuts ran `-8.8%` *slower* while blowing `KL` up to **`1.59e-2`**.
     - *Prefill*: `selective_bf16` (heavy dense/MoE GEMMs on `BF16-TC`, router/head kept `FP32`) yields **`~2×` prefill speedup (`415 → 789–873 tok/s`)** with only `+1.53%` prose PPL drift (still `-22.56%` better than `llama.cpp Q8_1`), `64/64` Top-1 code match, and `5/5` NIAH at `512K`. Yet at **`1M` (256 chunks)**, 7-bit BF16 mantissa rounding accumulates across 30 non-resetting GDN layers and collapses NIAH to **`0/5`**; reverting to strict `fp32` immediately restores **`5/5 (100.00%)`**.
   - **Rule of thumb**: Enforce **`W_low × A_high`** (`FP32` decode activations; strict `fp32` default prefill for research & `1M`; opt-in `selective_bf16` strictly gated to `<= 512K` interactive serving).

---

## 3. Operator Efficiency & Heterogeneous Crossover Laws

1. **Heterogeneous MoE crossover (`B_cross ≈ 480 tok`)**:
   - At `B <= 128` (decode / small incremental prefill), cold experts stay in DDR5 and run in place on the CPU (crossing PCIe only with `12 KiB/layer` activations), never hauling gigabytes of cold weights over `12.6 GB/s` PCIe.
   - At `B >= 2,048–4,096` (large cold prefill), each cold expert is amortized over `64–128` tokens; streaming once over PCIe via ping-pong double buffers into GPU `BF16-TC` runs **`~4×` faster** than CPU execution, with the CPU offloading small-bucket experts concurrently.
2. **Silicon-matched dual representation (`.q4pack v2` ⊔ `NCL-4`)**:
   - Do not force CPU and GPU to share one quantized memory layout. VRAM wants zero-bloat `128 B` SoA (`.q4pack v2`) to maximize resident hot-expert count; RAM wants lookup-free linear nibbles (`NCL-4`, exploiting `IQ3_S`'s exact `2n - 15` 0-ULP linear codebook) to kill AVX2 `vgather` bottlenecks and lift DDR5 from `25.1` to `~67 GB/s`.
3. **Microarchitecture cliffs**:
   - On Ada `sm_89`, never put per-lane lookup tables in `__constant__` (`LDC c[0x3]` causes 32-way warp serialization); load from `__device__` via cooperative `LDG.E.128 → STS.128` into SMEM.
   - Under high register pressure, prefer **high-occupancy single buffering with `0` register spills** over naive `smem[2]` double buffering.
   - Multi-query block-sparse attention obeys a union-inflation trade-off: under Top-512 sparsity, `2Q×8H` hits peak throughput, while `8Q` bloats the block union to `~1,500` blocks and slows down.
   - On Windows WDDM with `ASYNC_ENGINE_COUNT = 1`, slice single kernels to `<= 1.0 ms` (avoiding 200 Hz preemption) and avoid overlapping heavy H2D + heavy D2H on the single DMA engine.

---

## 4. Configuration Coupling Matrix (Hidden Second-Order Effects)

| Config Change | Measured Second-Order Side Effect | Engineering Rule |
|---|---|---|
| **Raising `kv_t1` / context budget** | Directly steals VRAM slots from hot experts and RAM from `NCL-4` (`36K` profile ran `-14.8%` slower than `8K` fast profile) | Right-size context budgets to real workload; benchmark and label each profile separately |
| **Dense decode checkpoint stride (`64` tok)** | An `875`-tok reply wraps a 4-slot checkpoint ring and evicts `prefill_end`, causing `5.4 s` fallback to the system anchor on a minor `</think>` divergence | Pin system anchor (`is_anchor`) + protect latest `prefill_end` (`is_turn_start`) + `stride >= 512` + `>= 6` slots |
| **Enabling real sampling (`temperature > 0`)** | Without stochastic MTP + zero-alloc filtering, naive full-vocab `std::exp()` and disabled MTP halve throughput | Implement zero-alloc Top-K/P + batched Leviathan rejection sampling (measured `94.3%` of greedy throughput) |
| **Small gateway default output cap (`4,096`)** | Reasoning models hit truncation mid-thought, triggering client retries that mismatch prefix cache and force cold prefill | Default thinking budget `>= 16,384` (auto-clamped only when omitted); never cap explicit client `max_tokens` |
| **Using OS `mmap` for `40.96 GB` external table** | Exhausts 32 GiB Windows Standby page cache, causing desktop jitter and `112 µs` hard faults | Use `FILE_FLAG_NO_BUFFERING\|OVERLAPPED` Win32 Direct-IO + bounded user-space cache for oversized read-only tables |
| **Spinning all `20/20` logical threads** | Starves Windows scheduler and CUDA submission thread (`10×` degradation) | Schedule physical cores with asymmetric P:E chunking (`6P+8E = 14T`, `2.2:1`), reserving logical threads for OS/GPU |
| **Long-lived `--dynamic-promote on`** | Retains promoted hot-expert sets across requests (faster in serving, but narrow greedy boundary tokens can diverge from cold-boot bit order) | Enable `on` for daily serving; pass `--dynamic-promote off` when strict cross-request bit-level reproducibility is required |
| **Hot config reload vs. cold memory topology** | Hot-reloading sampling / `prefill_tc` / MTP has zero overhead; resizing VRAM/RAM slabs live fragments WDDM memory | Enforce strict hot control-plane vs. cold memory-topology boundary |

---

## 5. Planned Evolution Hooks (Not Pre-Populated Until Measured)

- **Study 02 (`sm_120` Blackwell `16 GiB`)**: GDDR7 bandwidth, native `FP8` / `NVFP4` precision×PPL curves, and cross-generation kernel portability.
- **Multimodal Sidecars (`mmproj`)**: Resident VRAM/bandwidth tax and on-demand load/unload isolation from text KV caches.
- **Lightweight Fine-Tuning**: Starting from `0.4B` MTP drafter retraining, LoRA/QLoRA, and quantization calibration—recording backward-pass VRAM peaks, optimizer-state offloading, and pre/post acceptance/PPL delta in this same ledger.
