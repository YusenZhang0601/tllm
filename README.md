# tLLM

[![CI](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml/badge.svg)](https://github.com/YusenZhang0601/tllm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20CUDA%20(0%20Framework%20Deps)-76B900.svg)](#architecture)
[![Gateway](https://img.shields.io/badge/Gateway-Pure%20Rust%20(0%20Crates%20%7C%20603%20KiB)-DEA584.svg)](gateway/tri-protocol-rs/)
[![1M Context](https://img.shields.io/badge/1M%20FP16%20NIAH-5%2F5%20on%208%20GiB%20VRAM-brightgreen.svg)](#certified-results-study-01-rtx-4060-8-gib-wddm)
[![中文文档](https://img.shields.io/badge/文档-简体中文-red.svg)](README.zh-CN.md)

**First-principles zero-dependency C++20/CUDA LLM & MoE inference engine, 603 KiB pure-Rust tri-protocol gateway, hardware physics ledger, and adversarial red-team audit.**

I built **`tLLM`** (*Tony's Targeted LLM Inference Lab*) from scratch—with **zero `llama.cpp`, `ggml`, `cudart`, `cuBLAS`, Python, or third-party Rust crates**—to measure and push heterogeneous consumer LLM & Mixture-of-Experts (MoE) inference to real silicon limits without sacrificing numerical accuracy.

On a single **8 GiB RTX 4060 (Windows 11 WDDM) + 32 GiB DDR5** desktop running **`Qwen4-35B-A3B` (`IQ3_XXS` + `40.96 GB` external BF16 N-gram table + MTP speculative decoding)**:

- **`1.73× Core / 1.77× E2E`** faster than `llama.cpp b13171` on 5-domain decode (**`73.04 / 66.39 tok/s`**, math **`2.04× / 2.06×`**) under strict same-denominator & same-thermal-band (`|ΔT| = 0.07 °C`) verification;
- **`1M (1,047,451 tok)` exact FP16 5-needle NIAH = `5/5 (100.00%)`** on **8 GiB VRAM** (**`16×`** beyond `llama.cpp`'s 64K OOM ceiling, **`0.0 MiB`** WDDM shared-VRAM delta across `96,259` PDH samples, `RSS = 12.606 GiB`, `4.697 GB` verified Win32 Direct-IO N-gram reads);
- **Zero precision degradation**: **`KL = 6.242e-10`** against my exact FP32 master anchor, **`-23.73%` better prose PPL** than `llama.cpp Q8_1`, **`100.00% BIT-EXACT`** greedy MTP (`27/27 + 2/2` across 16 dynamic-promotion epochs), `4/4` N-gram anti-bypass canary proof, and **`0 B` SASS stack frame / `0` register spills**;
- **Daily multi-turn agent serving**: **`99.9%` prefix-cache hit**, **`475 ms` TTFT**, **`53.5 tok/s` decode** (`80%` MTP acceptance) on a real `18.4K`-token agent workload through my **`603.5 KiB` zero-crate pure-Rust gateway** (`4.86 MiB` RSS) speaking **OpenAI Chat**, **OpenAI Responses**, and **Anthropic Messages** (`/count_tokens` included).

> [!NOTE]
> **Academic-Grade Research Artifact, Not a One-Click Consumer Launcher.**
> `tLLM` is a **living systems research repository** built around composable source building blocks, compile-time specialized runtimes, measured hardware physics, reproducible red-team verification, and **honestly documented falsified dead-ends**. It is intentionally *not* a general-purpose consumer installer competing with `llama.cpp` or `Ollama`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Certified Results (Study 01: RTX 4060 8 GiB WDDM)

**Testbed**: NVIDIA RTX 4060 8 GiB Ada (`sm_89`, `255.1 GB/s` sustained VRAM, WDDM `572.16`) · Intel Core i5-14600KF (`6P+8E`, `74–79 GB/s` DDR5-6000) · 32 GiB RAM (`<= 13.50 GiB` RSS guard) · PCIe 4.0×8 (`12.60 GB/s` single DMA) · PCIe 4.0 NVMe (`7.04 GB/s` Direct-IO).  
**Model**: `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS` `15.54 GB` + lossless `40.96 GB` BF16 N-gram + official MTP).  
**Strict Measurement Guardrails**: Same-denominator comparison only (`Pred Core` vs `llama.cpp predicted_per_second`; `E2E` vs full wall time; internal stripped `Pure Core` is never divided against reference `predicted_per_second`), `--expert-prior none` default (zero test-set overfitting), `--prefill-tc fp32` default, and same-thermal-band (`|ΔT| <= 5.0 °C`).

| Benchmark (`RTX 4060 8 GiB WDDM`, `5800M` unless noted) | `tLLM` (`qwen4-native`) | `llama.cpp b13171` | Same-Denom Speedup | Verified Gate / Thermal Evidence |
|---|---:|---:|---:|---|
| 5-Domain Decode, MTP-OFF (`--expert-prior none`) | `51.40 / 47.93` tok/s | `31.62 / 28.86` tok/s | **`1.63× / 1.66×`** | `0` spill, `0.0 MiB` WDDM delta |
| 5-Domain Decode, MTP-ON (`d3 K=32K`, zero prior) | **`73.04 / 66.39`** tok/s | `42.23 / 37.51` tok/s | **`1.73× / 1.77×`** | `math 86.34 / 77.36` (**`2.04× / 2.06×`**), `ΔT = 0.07 °C` |
| Gaming-Coexistence Profile (`4500M` cap, MTP-ON) | `62.44 / 57.30` tok/s | `42.23 / 37.51` tok/s | **`1.48× / 1.53×`** | `vFree = 2,312 MiB`, `ΔT = 0.02 °C` |
| 2-Way Concurrent Throughput (`OFF / ON / fast`) | `57.55 / 59.99 / 62.74` E2E | `33.78` E2E | **`1.70×–1.86×`** | Wall-time closure error `<= 0.011%` |
| Cold-32K Prefill (`default fp32` / opt-in `split_bf16` / `selective_bf16 <=512K`) | `483.8 / 687.4 / 873.5` | `395.9` tok/s | **`1.22× / 1.74× / 2.21×`** | Exact `fp32` locked default; `selective_bf16` strictly `<=512K` |
| **`1M (1,047,451 tok)` Exact FP16 5-Needle NIAH** | **`5/5 (100.00%)`** | `64K` OOM wall | **`16×` context** | `RSS 12.606 GiB`, `vFree 1,187 MiB`, `wddmDelta 0.0 MiB` (`96,259` PDH) |
| Live Multi-Turn Agent (`18.4K` ctx via Rust Gateway) | `727` cold → **`475 ms` TTFT** | — | **`99.9%` prefix hit** | `dec 53.5 tok/s`, `mtp 80%`, `gateway RSS 4.86 MiB` |

Full study & adversarial audit: [STUDY_REPORT.md](studies/2026-12_ada-sm89-8gb-qwen4-35b/STUDY_REPORT.md) · [WAVE6_REDTEAM_AUDIT.md](studies/2026-12_ada-sm89-8gb-qwen4-35b/WAVE6_REDTEAM_AUDIT.md) · [certified_benchmarks.json](studies/2026-12_ada-sm89-8gb-qwen4-35b/data/certified_benchmarks.json).

---

## Architecture

`tLLM` follows a **composable source building blocks → compile-time trimmed specialized runtime** philosophy ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)): share reusable kernels, storage tiers, protocol gateways, and verification gates at the source level, while compiling ultra-lean per-model binaries free of generic framework tax.

```mermaid
flowchart LR
    C["Clients<br/>OpenAI Chat / Responses / Anthropic"] --> GW["Pure-Rust Gateway<br/>603.5 KiB | 0 Crates | 4.86 MiB RSS<br/>TOML Hot-Reload + Rollback"]
    GW --> ENG["Zero-Dep C++20/CUDA Engine<br/>9.59 MiB | Dynamic nvcuda.dll Only<br/>3-Tier Prefix Cache + Unbiased Stochastic MTP"]
    ENG --> VRAM["Tier 1: VRAM 8 GiB (255 GB/s)<br/>.q4pack v2 128B SoA Hot Experts<br/>0-Spill sm_89 Kernels + CUDA Graph"]
    ENG --> RAM["Tier 2: DDR5 32 GiB (67 GB/s eff.)<br/>NCL-4 0-ULP Linearized Cold Experts<br/>6P+8E Asymmetric 14T (2.2:1) + Tier-2 KV"]
    ENG --> NVME["Tier 3: NVMe Direct-IO (7.0 GB/s)<br/>40.96 GB BF16 N-gram Table (IOCP)<br/>8 KiB Dual-Sector Tier-3 FP16 KV (1M)"]
```

---

## 8 Verified First-Principles Breakthroughs

| # | Mechanism | Physical Law / Bottleneck Solved | Verified Impact | Source |
|---|---|---|---|---|
| 1 | **Silicon-Matched Dual Representation (`.q4pack v2` ⊔ `NCL-4`)** | VRAM packs `128 B` SoA (`0` bloat) for hot experts; RAM eliminates AVX2 `vgather` via `0-ULP` linear nibble expansion (`IQ3_S` `2n-15`) | DDR5 effective throughput **`25.1 → 67 GB/s`** (`2.67×`), zero-copy GPU `FmtNCL4` | [q4pack.cpp](engines/qwen4-sm89/src/q4pack.cpp), [ops_cpu_avx2.cpp](engines/qwen4-sm89/src/ops_cpu_avx2.cpp) |
| 2 | **Non-Duplicate `VRAM_HOT ⊔ RAM_COLD` + Deterministic Pipelined Promotion** | Removes dual VRAM/RAM copies and replaces static test-domain priors (`q4ep`) with deterministic epoch-boundary promotion | **`+24.2%` E2E** on unseen hold-out while preserving **`100.00%` BIT-EXACT** MTP across 16 epochs | [het_pool.cpp](engines/qwen4-sm89/src/het_pool.cpp) |
| 3 | **Zero-`LDC` Constant-Cache Elimination & 0-Spill Single-Buffer Ada Kernels** | Moves per-lane quant LUTs out of `__constant__` (`LDC c[0x3]` 32-way Ada serialization) to `__device__` + warp-cooperative `LDG.E.128 → STS.128` SMEM | `0 B` stack frame, `0` spill, `0` `c[0x3]` instructions in `cuobjdump` SASS audit | [qwen4_sm89_soa.cu](engines/qwen4-sm89/kernels/qwen4_sm89_soa.cu), [qwen4_sm89_fused.cu](engines/qwen4-sm89/kernels/qwen4_sm89_fused.cu) |
| 4 | **Block-Sparse Multi-Query Union Inflation Law (`2Q×8H`)** | `8Q` merging inflates sparse unions (`~1,500` blocks); `4Q` spills `272 B` stack; `2Q×8H` sits at the exact roofline optimum | Maximum sparse attention throughput without register spill or union blowup | [qwen4_sm89_fused.cu](engines/qwen4-sm89/kernels/qwen4_sm89_fused.cu) |
| 5 | **Heterogeneous Crossover Scheduling (`B_cross ≈ 480 tok`) + Hybrid `6P+8E` `14T`** | Decode (`B<=128`) stays in DDR5 (`12 KiB/layer` activations across PCIe); large prefill (`B>=2048`) streams cold experts via ping-pong PCIe to GPU `BF16-TC` (`~4×` faster) | Avoids PCIe decode wall & eliminates `10×` 20-thread spin starvation (`2.2:1` P:E weighting) | [prefill_sched.cpp](engines/qwen4-sm89/src/prefill_sched.cpp), [thread_pool.h](engines/qwen4-sm89/include/qwen4/thread_pool.h) |
| 6 | **WDDM-Safe `<= 1.0 ms` Chunking & Static CUDA Graph Option-A Replay** | Win11 200 Hz WDDM preempts single kernels `>= 2.0 ms`; bare launch costs `7.12 µs` vs `0.638 µs` Graph replay | Eliminates desktop preemption cliff while locking `wddmDelta = 0.0 MiB` | [cuda_graph.cpp](engines/qwen4-sm89/src/cuda_graph.cpp), [model.cpp](engines/qwen4-sm89/src/model.cpp) |
| 7 | **Native `1M` Exact FP16 3-Tier NVMe KV + `double fmod` IMRoPE** | `8.0×` lossless pooled indexer (`640 MiB` at 1M) + immutable `8 KiB` dual-sector Win32 IOCP Direct-IO + unified CPU/GPU `double fmod` phase (`0.000013°` error at 1M) | **`1M` NIAH `5/5 (100.00%)`** on `8 GiB` VRAM, `RSS <= 12.61 GiB`, zero OS `mmap` standby thrash | [kv_cache_tiered.cpp](engines/qwen4-sm89/src/kv_cache_tiered.cpp), [ple_ngram_iocp.cpp](engines/qwen4-sm89/src/ple_ngram_iocp.cpp) |
| 8 | **Protected 3-Tier Prefix Cache + Unbiased Stochastic MTP + Pure-Rust Gateway** | Pinned system anchor + `is_turn_start`-protected `prefill_end` (stride `512`, `6` slots) + zero-alloc batched Leviathan rejection sampling (`T > 0`) + zero-crate Rust tri-protocol hot-reload | **`99.9%` hit / `475 ms` TTFT** on 18.4K multi-turn agents; `94.3%` of greedy speed at `T > 0`; `603.5 KiB` gateway | [model.cpp](engines/qwen4-sm89/src/model.cpp), [mtp_shortlist.cpp](engines/qwen4-sm89/src/mtp_shortlist.cpp), [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/) |

---

## 7 Honestly Falsified Dead-Ends (What I Killed and Why)

Every idea below looked promising on paper, was built and benchmarked on real silicon, failed my zero-degradation or roofline gates, and was permanently killed. Full audit ledger: [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md).

1. **CPU low-bit activation shortcuts (`--cpu-vnni` / `INT16` madd)**: Discrete Top-K MoE routing over extreme activation outliers (`±120,000`) flips routing decisions (`KL = 1.59e-2`) and ran `-8.8%` slower on `IQ3_XXS`. **Killed → strict `W_low × A_high` (FP32 decode activations).**
2. **Spinning all `20/20` logical threads on hybrid `6P+8E` CPU**: Starved the OS scheduler and CUDA submission thread, causing a **`10×` throughput collapse**. **Killed → `14T` physical-core asymmetric `2.2:1` P:E scheduling.**
3. **Placing per-lane dequant LUTs in Ada `sm_89` `__constant__` memory**: Emitted `LDC c[0x3]` causing 32-way warp serialization. **Killed → `__device__` + cooperative `LDG.E.128 → STS.128` into SMEM.**
4. **Forced SMEM double-buffering (`smem[2]`) & `4Q`/`8Q` sparse-block merging**: `smem[2]` spilled registers (`+8 s` regression); `4Q` spilled `272 B` stack; `8Q` inflated sparse block unions. **Killed → high-occupancy `0`-spill single buffer + `2Q×8H`.**
5. **`selective_bf16` (7-bit mantissa) for `1M`-token long-horizon recurrence**: Passed `512K` NIAH `5/5`, but collapsed to **`0/5` at `1M`** due to cumulative rounding across 30 non-resetting GDN layers over 256 chunks. **Restricted to opt-in `<= 512K` interactive serving; strict `fp32` locked default & mandatory at `1M` (`5/5`).**
6. **Static test-domain expert priors (`q4ep`)**: Overfitted benchmark distributions and masked true zero-prior speed on unseen hold-out prompts. **Killed → `--expert-prior none` default + deterministic online promotion.**
7. **OS `mmap` for external `40.96 GB` N-gram table & mismatched speedup denominators**: `mmap` thrashed Windows 32 GiB Standby cache (`112 µs` faults); dividing stripped internal `Pure Core` (`83.27`) by `llama.cpp` full `predicted_per_second` (`42.23`) inflated speedups. **Banned → Win32 Direct-IO (`FILE_FLAG_NO_BUFFERING`) + strict same-denominator `Pred Core / E2E` reporting.**

---

## Living Repository Map

`tLLM` is engineered to stay maintainable and extensible across GPU generations (`sm_89` → `sm_120` Blackwell → lightweight fine-tuning):

| Path | Role |
|---|---|
| [AGENTS.md](AGENTS.md) | Thin maintenance contract & high-risk reflex arcs for human/agent contributors |
| [STATUS.md](STATUS.md) | Active hardware tracks, certified baselines, and current blocks |
| [ROADMAP.md](ROADMAP.md) | Evolution roadmap: `v0.1` Ada `sm_89` → `v0.2` Blackwell `sm_120` → lightweight fine-tuning |
| [knowledge/HARDWARE_PHYSICS_LEDGER.md](knowledge/HARDWARE_PHYSICS_LEDGER.md) | Living cross-GPU physics ledger: bandwidth/TFLOPS, precision×PPL/KL laws, operator crossovers, config coupling matrix |
| [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md) | Permanent graveyard of empirically falsified optimizations |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Dual-anchor zero-degradation gate, 4-ring N-gram anti-bypass, same-denominator & same-thermal-band rules |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Source-level modular reuse × compile-time lean specialized runtimes × hot/cold config separation |
| [studies/2026-12_ada-sm89-8gb-qwen4-35b/](studies/2026-12_ada-sm89-8gb-qwen4-35b/) | Study 01 complete report, red-team certification, and sanitized JSON measurement ledgers |
| [engines/qwen4-sm89/](engines/qwen4-sm89/) | Zero-dependency C++20/CUDA engine (`include/`, `src/`, `kernels/`, `tests/`, parameterized Windows build script) |
| [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/) | Model-agnostic zero-crate pure-Rust tri-protocol hot-reload gateway (`Cargo.toml`, `src/`, `gateway.example.toml`) |
| [harness/](harness/) | Reproducible Python benchmark, dual-anchor oracle checker, NVML thermal guard, and unit tests |
| [tools/validate_repo.py](tools/validate_repo.py) | Deterministic repo gate: link integrity, entrypoint budgets, JSON validation, and zero-leak privacy forensics |

---

## Reproducible Local Verification (Zero GPU Required)

All governance gates, static zero-leak checks, Python red-team harness tests, and pure-Rust gateway builds run offline on macOS, Linux, or Windows:

```bash
# 1. Repository hygiene, link integrity, and static zero-leak forensics
python3 tools/validate_repo.py

# 2. Pure-Rust zero-dependency tri-protocol gateway (0 external crates)
cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml
cargo build --release --manifest-path gateway/tri-protocol-rs/Cargo.toml

# 3. Red-team & benchmark harness unit tests
python3 -m unittest discover -s harness -v
```

For native Windows + Ada `sm_89` CUDA compilation of `engines/qwen4-sm89/`, see [engines/qwen4-sm89/README.md](engines/qwen4-sm89/README.md) (`build_windows.ps1` with configurable toolchain/model paths and `-RunTests` for all `50` C++20 unit tests). Model weights are acquired separately from their upstream publishers.

---

## Honest Scope & License

- **Single-GPU Consumer Scope**: Study 01 targets single-GPU consumer heterogeneous hardware (`8 GiB` VRAM + `32 GiB` DDR5 + NVMe under Windows WDDM) serving `1–2` concurrent local/agent streams. I make no claim about multi-GPU distributed parallelism (TP/EP/PD disaggregation over NVLink/RDMA) or hundreds-of-requests datacenter continuous batching.
- **Cross-Generation Portability (`v0.2` Next)**: `engines/qwen4-sm89/` is intentionally specialized for Ada `sm_89` to eliminate framework overhead; **Study 02 (`v0.2`)** will port the reusable building blocks to **RTX 5060 Ti 16 GiB Blackwell (`sm_120`)** to measure GDDR7, native FP8/NVFP4, and cross-generation scaling.
- **License**: [Apache-2.0](LICENSE). Model weights and third-party comparison baselines (`llama.cpp`) remain under their respective upstream licenses.
