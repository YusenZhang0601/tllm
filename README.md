# tLLM

[![CI](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml/badge.svg)](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[简体中文](README.zh-CN.md)

**tLLM** is a standalone C++20/CUDA LLM & MoE inference engine and a pure-Rust API gateway that I wrote from scratch to push consumer GPU hardware to its measured limits.

There is no `llama.cpp`, `ggml`, `cudart`, `cuBLAS`, Python, or third-party Rust crate anywhere in the serving path. The engine compiles to a single `9.6 MB` binary that loads `nvcuda.dll` dynamically; the companion gateway compiles to `603 KB` (`4.9 MB` RSS) with zero external crates and serves OpenAI Chat, OpenAI Responses, and Anthropic Messages.

On a single **RTX 4060 8 GB** desktop (`i5-14600KF`, `32 GB` DDR5, PCIe 4.0 NVMe, Windows 11 WDDM) running **`Qwen4-35B-A3B`** (`IQ3_XXS` `15.5 GB` + `40.96 GB` external BF16 N-gram table + MTP speculative head):

- **73.0 tok/s** decode (`66.4 tok/s` end-to-end) — **1.73× / 1.77×** faster than `llama.cpp b13171`, and **2.04× / 2.06×** on math.
- **1M tokens (`1,047,451`)** in exact FP16 KV with **5/5** needle recovery on 8 GB VRAM (`llama.cpp` OOMs past 64K), zero WDDM shared-VRAM spillover, and `12.6 GB` peak RAM.
- **No precision loss**: `KL = 6.24e-10` against my exact FP32 reference, `-23.7%` lower prose perplexity than `llama.cpp` (`Q8_1` activations), and `100%` bit-exact greedy MTP.
- **475 ms TTFT** (`99.9%` prefix-cache hit, `53.5 tok/s` decode at `T > 0`) on live `18.4K`-token multi-turn agent sessions through the Rust gateway.

---

## Benchmarks (RTX 4060 8 GB WDDM vs. `llama.cpp b13171`)

Same weights, same 5-domain prompts, same-denominator timing (`Pred Core` matches `llama.cpp`'s `predicted_per_second`, including draft/verify/I/O overhead; `E2E` is full wall time), `--expert-prior none`, `fp32` prefill default, and matched GPU temperatures (`|ΔT| <= 1.6 °C`).

| Workload (`5800 MB` VRAM cap unless noted) | tLLM (`qwen4-native`) | `llama.cpp b13171` | Speedup | Notes |
|---|---:|---:|---:|---|
| 5-domain decode, MTP off | `51.40 / 47.93` tok/s | `31.62 / 28.86` tok/s | **1.63× / 1.66×** | `0` spills, `0 MB` WDDM spillover |
| 5-domain decode, MTP on (`d=3, K=32K`) | **73.04 / 66.39** tok/s | `42.23 / 37.51` tok/s | **1.73× / 1.77×** | Math: `86.34 / 77.36` (**2.04× / 2.06×**) |
| Reduced VRAM profile (`4500 MB`, MTP on) | `62.44 / 57.30` tok/s | `42.23 / 37.51` tok/s | **1.48× / 1.53×** | Leaves `2.3 GB` VRAM free for desktop/games |
| 2-way concurrent decode (E2E aggregate) | `57.55` (off) · `59.99` (on) · `62.74` (fast) | `33.78` tok/s | **1.70×–1.86×** | Wall-time closure error `<= 0.011%` |
| Cold 32K prefill (`fp32` / `split_bf16` / `selective_bf16`) | `483.8` / `687.4` / `873.5` tok/s | `395.9` tok/s | **1.22× / 1.74× / 2.21×** | `fp32` default; `selective_bf16` opt-in `<= 512K` |
| **1M exact FP16 5-needle NIAH** | **5/5 (100%)** | OOM > 64K | **16× context** | `12.61 GB` RSS, `4.70 GB` Direct-IO N-gram reads |
| Multi-turn agent (`18.4K` ctx, Rust gateway) | `727` cold → **475 ms** warm TTFT | — | **99.9% cache hit** | `53.5 tok/s` (`T > 0`), `80%` MTP accept |

Detailed measurements and verification logs: [Study 01 report](studies/2026-12_ada-sm89-8gb-qwen4-35b/STUDY_REPORT.md) · [Red-team audit](studies/2026-12_ada-sm89-8gb-qwen4-35b/WAVE6_REDTEAM_AUDIT.md) · [Raw JSON summary](studies/2026-12_ada-sm89-8gb-qwen4-35b/data/certified_benchmarks.json).

---

## How it works

```mermaid
flowchart LR
    C["OpenAI Chat / Responses<br/>Anthropic Messages"] --> GW["Pure-Rust Gateway<br/>603 KB, 0 crates, 4.9 MB RSS<br/>TOML hot-reload"]
    GW --> ENG["C++20 / CUDA Engine<br/>9.6 MB, dynamic nvcuda.dll<br/>Prefix cache + stochastic MTP"]
    ENG --> VRAM["VRAM 8 GB (255 GB/s)<br/>.q4pack v2 SoA hot experts<br/>0-spill sm_89 kernels + CUDA Graph"]
    ENG --> RAM["DDR5 32 GB (67 GB/s eff.)<br/>NCL-4 linear cold experts<br/>14T (6P+8E 2.2:1) + Tier-2 KV"]
    ENG --> NVME["NVMe Direct-IO (7.0 GB/s)<br/>40.96 GB BF16 N-gram table<br/>8 KB dual-sector Tier-3 FP16 KV"]
```

A few engineering ideas made most of the difference:

- **Different memory layouts for GPU and CPU ([q4pack.cpp](engines/qwen4-sm89/src/q4pack.cpp), [ops_cpu_avx2.cpp](engines/qwen4-sm89/src/ops_cpu_avx2.cpp))**: On an 8 GB card, VRAM capacity determines how many MoE experts stay hot, so VRAM uses a compact `128 B` SoA format (`.q4pack v2`) with zero size inflation. On the CPU side, `IQ3_S`'s 16-entry codebook happens to follow an exact linear formula (`2n - 15`, 0 ULP). Pre-expanding cold RAM experts into `NCL-4` 4-bit nibbles replaces slow AVX2 `vgather` lookups with plain SIMD FMA, pushing real DDR5 throughput from **25 GB/s to 67 GB/s**.
- **Eliminating Ada constant-cache stalls ([qwen4_sm89_soa.cu](engines/qwen4-sm89/kernels/qwen4_sm89_soa.cu), [qwen4_sm89_fused.cu](engines/qwen4-sm89/kernels/qwen4_sm89_fused.cu))**: Inspecting `cuobjdump` SASS showed that putting per-lane dequant lookup tables in `__constant__` emitted `LDC c[0x3]`, serializing warps 32-way on `sm_89`. Moving them to `__device__` and cooperatively loading into shared memory via `LDG.E.128 → STS.128` removed every `c[0x3]` instruction while keeping `0 B` stack frames and `0` register spills. For Top-512 block-sparse attention, `2Q×8H` hit the sweet spot between `4Q` stack spills and `8Q` block-union blowup.
- **CPU-vs-GPU crossover and hybrid core scheduling ([prefill_sched.cpp](engines/qwen4-sm89/src/prefill_sched.cpp), [het_pool.cpp](engines/qwen4-sm89/src/het_pool.cpp))**: Below ~480 tokens (decode and small increments), hauling cold experts across `12.6 GB/s` PCIe loses badly—keeping them in DDR5 and sending only `12 KB/layer` of activations is much faster. Above ~2,048 tokens (cold prefill), each expert serves 64–128 tokens, so ping-pong streaming over PCIe into GPU `BF16-TC` runs ~4× faster than the CPU. Hot/cold weights are partitioned with zero duplication (`VRAM_HOT ⊔ RAM_COLD`), and hot experts update deterministically at epoch boundaries (`+24.2%` E2E on unseen prompts, still bit-exact under greedy MTP).
- **1M exact FP16 KV and a 40.96 GB N-gram table in 32 GB RAM ([kv_cache_tiered.cpp](engines/qwen4-sm89/src/kv_cache_tiered.cpp), [ple_ngram_iocp.cpp](engines/qwen4-sm89/src/ple_ngram_iocp.cpp))**: Using Windows `mmap` on a 40.96 GB file trashes the OS Standby cache (`112 µs` faults). Both the N-gram table and Tier-3 KV use Win32 `FILE_FLAG_NO_BUFFERING|OVERLAPPED` Direct-IO (`8 KB` dual-sector blocks) with a `640 MB` lossless 8× pooled sparse indexer and unified `double fmod` IMRoPE (`0.000013°` phase error at 1M).
- **Making multi-turn agents fast ([model.cpp](engines/qwen4-sm89/src/model.cpp), [mtp_shortlist.cpp](engines/qwen4-sm89/src/mtp_shortlist.cpp), [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/))**: Real agent traces exposed a `5.4 s` TTFT regression caused by dense decode checkpoints evicting `prefill_end`. Pinning the system anchor, protecting the latest `prefill_end`, and using 6 slots with stride `512` brought warm TTFT down to `475 ms`. Adding zero-alloc batched Leviathan rejection sampling enabled unbiased `temperature > 0` MTP at `94.3%` of greedy speed. The Rust gateway sits in front with `16,384` default output tokens, immediate upstream cancel on `stop`/disconnect, and 1-second TOML hot-reload with syntax-error rollback.

---

## What didn't work

A short list of ideas I built, tested on the same hardware, and threw away (details in [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md)):

- **CPU `VNNI` / `INT16` activations for cold MoE experts**: Activation outliers (`±120,000`) plus discrete `256-choose-8` routing caused `KL = 1.59e-2` and actually ran `8.8%` slower. Keeping `FP32` activations on low-bit weights (`W_low × A_high`) won on both speed and perplexity.
- **Spinning all 20 threads on a 6P+8E CPU**: Starved Windows scheduling and the CUDA submission thread, dropping throughput by `10×`. Physical-core `14T` with `2.2:1` P:E chunking fixed it.
- **`__constant__` quant lookup tables & `smem[2]` double-buffering**: `__constant__` serialized warps via `LDC c[0x3]`; naive `smem[2]` spilled registers (`+8 s`); `4Q` sparse attention spilled `272 B` stack and `8Q` inflated the block union to ~`1,500` blocks.
- **`selective_bf16` prefill at 1M tokens**: Works well up to `512K` (`5/5` NIAH, `~2×` faster prefill), but 7-bit mantissa rounding across 30 non-resetting GDN layers over 256 chunks collapsed 1M NIAH to `0/5`. Switching back to `fp32` restored `5/5`.
- **Static benchmark-tuned expert priors (`q4ep`)**: Overfitted evaluation prompts. Replaced with `--expert-prior none` and online epoch promotion.
- **OS `mmap` for the 40.96 GB table & stripped `Pure Core` speedups**: `mmap` thrashed host RAM; dividing stripped internal kernel time (`83.27`) by `llama.cpp`'s full `predicted_per_second` (`42.23`) would give an artificial `1.97×`. All reported speedups use matched denominators (`1.73× / 1.77×`).

---

## Repository layout

I organize `tLLM` as composable source building blocks compiled into lean per-target binaries, paired with a cross-hardware physics ledger so future GPU studies plug in cleanly:

- [engines/qwen4-sm89/](engines/qwen4-sm89/) — C++20/CUDA engine (`include/`, `src/`, `kernels/`, `tests/`, Windows build script)
- [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/) — Model-agnostic pure-Rust gateway (`0` crates, OpenAI Chat/Responses + Anthropic Messages)
- [harness/](harness/) — Python benchmark, dual-anchor precision checker, NVML thermal guard, and unit tests
- [studies/2026-12_ada-sm89-8gb-qwen4-35b/](studies/2026-12_ada-sm89-8gb-qwen4-35b/) — Study 01 report, red-team audit, and JSON datasets
- [knowledge/](knowledge/) — [Hardware physics & config-coupling ledger](knowledge/HARDWARE_PHYSICS_LEDGER.md) · [Falsified ideas](knowledge/FALSIFIED_IDEAS.md)
- [docs/](docs/) — [Architecture notes](docs/ARCHITECTURE.md) · [Measurement methodology](docs/METHODOLOGY.md)
- [STATUS.md](STATUS.md) · [ROADMAP.md](ROADMAP.md) · [AGENTS.md](AGENTS.md) · [tools/validate_repo.py](tools/validate_repo.py)

---

## Build & test

You can run the repo checks, Python harness tests, and pure-Rust gateway build on macOS, Linux, or Windows without a GPU:

```bash
python3 tools/validate_repo.py
cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml
cargo build --release --manifest-path gateway/tri-protocol-rs/Cargo.toml
python3 -m unittest discover -s harness -v
```

For Windows + CUDA (`sm_89`) builds of `engines/qwen4-sm89/` and all `50` C++20 unit tests, see [engines/qwen4-sm89/README.md](engines/qwen4-sm89/README.md).

---

## Scope & what's next

Right now `tLLM` focuses on single-GPU consumer systems (`1–2` concurrent streams), not multi-GPU cluster serving (TP/EP/RDMA or high-concurrency continuous batching). It is a research codebase rather than a plug-and-play `Ollama` replacement.

Next up ([ROADMAP.md](ROADMAP.md)): porting the core building blocks to an **RTX 5060 Ti 16 GB (Blackwell `sm_120`)** to measure GDDR7, native FP8/NVFP4, and cross-generation scaling, followed by lightweight fine-tuning experiments (starting with retraining the 0.4B MTP draft head).

Licensed under [Apache-2.0](LICENSE).
