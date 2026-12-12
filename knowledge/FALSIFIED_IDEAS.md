# What Didn't Work (Falsified Ideas)

Things I implemented, benchmarked on real hardware, and dropped because the numbers failed. Keeping them written down stops me from re-trying the same trap later—unless the underlying GPU or model changes (for example, moving from Ada `sm_89` to Blackwell `sm_120`).

| ID | Idea | Hardware / Model | What Happened | Why | What Replaced It |
|---|---|---|---|---|---|
| **F-01** | CPU `VNNI` / `INT16` activations for cold MoE experts | RTX 4060 + i5-14600KF, `Qwen4-35B-A3B IQ3_XXS` | `KL = 1.59e-2`, **8.8% slower** | Extreme outliers (`±120,000`) + discrete `256-choose-8` routing flipped expert selection | `FP32` decode activations (`W_low × A_high`) + `NCL-4` nibbles |
| **F-02** | Spinning all `20/20` logical threads (`DECODE_20T`) | i5-14600KF (`6P+8E`), Win11 WDDM | **10× throughput drop** | Busy-spinning every thread starved Windows scheduling and CUDA submission | `14T` physical-core pool, `2.2:1` P:E chunking |
| **F-03** | Storing per-lane dequant LUTs in `__constant__` | RTX 4060 Ada (`sm_89`) | Heavy warp stalls (`LDC c[0x3]`) | Divergent per-lane indices serialize 32-way in constant cache | `__device__` LUT + warp `LDG.E.128 → STS.128` into SMEM (`0` `c[0x3]`) |
| **F-04** | `smem[2]` double buffering & `4Q`/`8Q` sparse query merging | RTX 4060 Ada (`sm_89`) | `smem[2]` **`+8 s`**; `4Q` **`272 B` stack spill**; `8Q` slower | Register spills into local memory; `8Q` bloated Top-512 union to ~`1,500` blocks | `0`-spill single buffer + `2Q×8H` split |
| **F-05** | `selective_bf16` prefill at `1M` context | RTX 4060 `8 GB`, `1,047,451 tok` NIAH | **`0/5` NIAH collapse** at `1M` (passed `5/5` at `512K`) | 7-bit BF16 mantissa drift accumulated over 30 non-resetting GDN layers across 256 chunks | `fp32` default (restored `5/5` at `1M`); `selective_bf16` opt-in `<= 512K` |
| **F-06** | Default static expert prior (`q4ep`) | RTX 4060 `8 GB`, unseen prompts | Overfitted benchmark prompts | Static counts memorized eval topics rather than live sessions | `--expert-prior none` default + online epoch promotion (`+24.2%` on hold-out) |
| **F-07** | OS `mmap` for `40.96 GB` N-gram table & `Pure Core` speedup ratio | Win11 `32 GB` RAM, vs `llama.cpp b13171` | `112 µs` standby faults; `83.27 / 42.23 = 1.97×` overstated gain | `40.96 GB > 32 GB` RAM thrashed desktop cache; `Pure Core` excluded draft/verify/I/O | Win32 Direct-IO (`FILE_FLAG_NO_BUFFERING`) + same-denominator `Pred Core / E2E` (`1.73× / 1.77×`) |
