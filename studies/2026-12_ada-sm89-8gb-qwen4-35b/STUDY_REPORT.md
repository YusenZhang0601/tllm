# Study 01: `Qwen4-35B-A3B` + `40.96 GB` N-gram + `1M` FP16 Context on an 8 GB RTX 4060

- **Date**: December 11–12, 2026
- **Hardware**: NVIDIA RTX 4060 `8 GB` Ada (`sm_89`, Win11 WDDM `572.16`), Intel Core i5-14600KF (`6P+8E`, 14C/20T), `32 GB` DDR5-6000, PCIe 4.0×8 (`12.60 GB/s` single DMA), `2 TB` PCIe 4.0 NVMe (`7.04 GB/s` Direct-IO).
- **Model**: `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS` `15.54 GB` + `40.96 GB` external BF16 N-gram table + official MTP head).
- **Baseline**: `llama.cpp b13171` (same weights, same 5-domain prompts, matched denominators, `|ΔT| <= 1.61 °C`).

---

## 1. Measured Hardware Ceilings

Before writing kernels, I profiled each subsystem on this machine ([data/hardware_ledger.json](data/hardware_ledger.json)):

- **VRAM & L2**: `255.1 GB/s` sustained past L2 (`P2 8250 MHz`); `857–964 GB/s` inside `24 MB` L2.
- **GPU Compute**: `FP32 12.59` · `BF16(F32) 27.27` · `FP8(F32) 53.13` · `FP8(F16) 105.06` TFLOPS · `INT8 107.75` TOPS (no native NVFP4 on Ada).
- **CPU & DDR5**: `14T` physical cores reach `74.1–78.7 GB/s`; one P-core is `2.22×` faster than one E-core.
- **PCIe & NVMe**: `Gen4×8` with a single DMA engine (`12.60 GB/s` total bidirectional); NVMe Direct-IO hits `77.1 µs` at `4K QD=16` and `7.035 GB/s` sequential.
- **WDDM Scheduling**: Kernels `>= 2.0 ms` hit Windows 11 `200 Hz` desktop preemption; bare launch overhead is `7.12 µs` vs `0.638 µs` inside static CUDA Graphs.

## 2. What Actually Moved the Needle

1. **Split VRAM and RAM layouts (`.q4pack v2` ⊔ `NCL-4`)**:
   - VRAM packs hot experts in `128 B` SoA (`.q4pack v2`) with zero size inflation.
   - RAM pre-expands cold `IQ3_S` experts into `NCL-4` 4-bit nibbles (exploiting `IQ3_S`'s exact `2n - 15` 0-ULP linear codebook), removing AVX2 `vgather` lookups and raising effective DDR5 bandwidth from **`25.1` to `~67 GB/s`** while staying GPU-readable (`FmtNCL4`).
2. **Non-duplicate partitioning (`VRAM_HOT ⊔ RAM_COLD`) + online epoch promotion**:
   - Dropping duplicate weight copies frees RAM for `NCL-4` and Tier-2 KV. Replacing static test-domain priors (`q4ep`) with deterministic epoch-boundary promotion (`DYN_EPOCH = 16`) gained **`+24.2%` E2E** on unseen hold-out prompts while staying `100%` bit-exact under greedy MTP across 16 epochs.
3. **Fixing Ada `sm_89` SASS bottlenecks**:
   - `cuobjdump` caught per-lane quant LUTs in `__constant__` compiling to `LDC c[0x3]` (32-way serialization). Moving LUTs to `__device__` and loading into SMEM via cooperative `LDG.E.128 → STS.128` removed every `c[0x3]` instruction with `0 B` stack frames and `0` spills.
   - For Top-512 block-sparse attention, `2Q×8H` outperformed both `4Q` (`272 B` stack spill) and `8Q` (`~1,500`-block union blowup).
4. **Heterogeneous scheduling (`B_cross ≈ 480 tok`)**:
   - Decode and small chunks (`B <= 128`) run cold experts in place on `14T` physical CPU cores (`2.2:1` P:E weighting), sending only `12 KB/layer` of activations over PCIe.
   - Large cold prefills (`B >= 2,048`) stream cold experts via ping-pong PCIe buffers into GPU `BF16-TC` (`~4×` faster than CPU).
5. **1M exact FP16 3-tier NVMe KV + `double fmod` IMRoPE**:
   - An `8×` lossless pooled sparse indexer takes `640 MB` at `1M` tokens. Immutable `8 KB` dual-sector KV blocks tier across `VRAM ↔ RAM ↔ Win32 IOCP NVMe` (`FILE_FLAG_NO_BUFFERING|OVERLAPPED`), keeping `RSS = 12.61 GB` and `wddmDelta = 0.0 MB`.
   - Unifying CPU/GPU IMRoPE with `double fmod` kept 1M phase error to `0.000013°`, giving **`5/5 (100%)`** on 1M 5-needle NIAH.
6. **Daily serving fixes (prefix cache, stochastic MTP, Rust gateway)**:
   - Profiling an `18.4K`-token agent loop caught a `5.42 s` TTFT regression: dense `stride = 64` decode snapshots wrapped a 4-slot ring and evicted `prefill_end`. Pinning the system anchor, protecting `prefill_end`, and using 6 slots with `stride = 512` brought warm TTFT down to **`475 ms` (`99.9%` hit)**.
   - Zero-alloc batched Leviathan rejection sampling enabled unbiased `temperature > 0` MTP at `94.3%` of greedy speed (`53.5 tok/s`, `80%` acceptance).
   - A `603 KB` zero-crate pure-Rust gateway (`4.9 MB` RSS) serves OpenAI Chat, OpenAI Responses, and Anthropic Messages (`/count_tokens`), defaults to `16,384` output tokens, cancels upstream immediately on `stop`/disconnect, and hot-reloads TOML configs with syntax-error rollback.

## 3. Numbers & Negative Results

- Structured numbers: [data/certified_benchmarks.json](data/certified_benchmarks.json)
- Detailed verification pass: [WAVE6_REDTEAM_AUDIT.md](WAVE6_REDTEAM_AUDIT.md)
- Ideas that failed and were removed: [../../knowledge/FALSIFIED_IDEAS.md](../../knowledge/FALSIFIED_IDEAS.md)
