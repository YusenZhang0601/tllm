# Study 01 — Wave 6 Independent Adversarial Red-Team Certification Summary

- **Audit Date**: 2026-12-12
- **Verdict**: **`[APPROVE]`** (all 7 red-team gates passed; 2 non-blocking reporting & statefulness guardrails enforced)
- **Audited Core Binary**: `qwen4-native.exe` (`9,998,336 B / 9.54 MiB`, `SHA-256 = 09d4d7e0dbd343565c2fd937dc32232546f4519ac65aa4e0a9d8264ebd5041fa`; post-Wave-6 serving update `9.59 MiB` reused the sealed `sm_89` PTX/cubin kernels unchanged via `-ReusePtx`)
- **Audited Testbed**: RTX 4060 `8 GiB` Ada (`sm_89`, WDDM `572.16`) · Intel Core i5-14600KF (`6P+8E`) · `32 GiB` DDR5-6000 · PCIe 4.0 NVMe (`2 TB`) · Windows 11.

---

## 1. Gate-by-Gate Certification Matrix

| Gate | Adversarial Verification Procedure | Verdict | Key Measured Evidence |
|---|---|---|---|
| **Gate 0 (Provenance / Zero-Dep / Unit Tests)** | PE32+ import table parse, full source SHA-256 parity check, live re-execution of all 5 C++20 unit test suites | **`[APPROVE]`** | PE32+ imports only `WS2_32.dll`, `KERNEL32.dll`, and 12 UCRT DLLs (dynamic `nvcuda.dll`; **zero `llama`/`ggml`/`cudart`/`cuBLAS`/Python**); **`50 / 50`** C++20 unit tests PASS; `0 B` SASS stack frame / `0` spill / `0` `c[0x3]` |
| **Gate 4 (Dual-Anchor Precision & 8-Bucket PPL)** | Live execution vs exact FP32 master anchor + A/A repeatability + 8-domain PPL sweep | **`[APPROVE]`** | **A/A `max_abs = 0.000000e+00`** (`bit_exact = True`); vs exact FP32 anchor **`cos = 0.999999999788`**, **`KL = 6.242e-10`**, `top1 = 1204`, `top5 = EXACT`, `0` flips; `fp32` default beats `llama.cpp Q8_1` by **`-23.73%` prose PPL**; `split_bf16`/`selective_bf16` strictly gated as opt-in `<= 512K` |
| **Gate 4.7 (`1M` Exact FP16 5-Needle NIAH)** | Full raw response verification + row-by-row recomputation of `96,264`-row NVML/PDH telemetry CSV | **`[APPROVE — 1M 5/5]`** | **`1M (1,047,451 tok)` strict `fp32` + unified `double fmod` IMRoPE**: exact verbatim recovery of all 5 high-entropy bilingual needles (`10%..90%`, **`5/5 = 100.00%`**); `pf = 109.32 tok/s`, `dec = 21.45 Core / 15.57 Pred`; `RSS = 12.606 GiB <= 13.50`, `vFree = 1,186.66 MiB >= 768`, **`wddmDelta = 0.0 MiB`** (`96,259` PDH rows), `0` throttle, Direct-IO N-gram **`4.697 GB`**, closure **`0.0008%`** (`16×` over `llama.cpp 64K` wall) |
| **Gate 4.8 (`40.96 GB` N-gram 4-Ring Anti-Bypass)** | Missing `--ple` launch + all-zero counterfactual + random single-row Head-5 canary poisoning + OS Direct-IO byte audit | **`[APPROVE]`** | Missing `--ple` hard fails (`rc = 1`); counterfactual **`KL = 2.4522`** (`top1 271 → 3648`); random 256 B single-row canary (`Head-5 row=58213893`) triggers **`KL = 4.527e-2`** (`max_abs = 3.370`); Win32 Direct-IO reads `5.71 MB` (82 tok) and `4.697 GB` (1M) |
| **Gate 4.9 (Zero-Prior MTP & Thermal Band)** | Verification of `27/27` domain trials + fresh unseen hold-out prompts spanning 16 dynamic-promotion epochs (`DYN_EPOCH = 16`) without `--expert-prior` | **`[APPROVE]`** | Zero silent `q4ep` loading verified; **`27/27`** + **`2/2`** unseen hold-out **`100.00% BIT-EXACT`** (across 192 online hot-expert swaps + `M = 4` GPU rollback); all thermal deltas **`|ΔT| = 0.02–1.61 °C <= 5.0 °C`** |
| **Gate 5 (WDDM / Host Safety / Zero Leak)** | Recomputation of 20+ sealed telemetry CSVs + full start/2-way/stop lifecycle + pinned memory leak audit | **`[APPROVE]`** | Clean `vFree >= 944.6 MiB >= 768`, Gaming `vFree >= 2,312.2 MiB >= 2,048`, `RSS <= 13.471 GiB <= 13.50`, **`wddmDelta = 0.0 MiB`**, `0` throttle, `/metrics qwen4_pinned_host_bytes = 141,300,864 B` zero drift before/after, clean port release & `0` zombie GPU processes |
| **Gate 6 (Same-Denominator & 2-Way Closure)** | Verification of 2-way `argv`, stage closure, and denominator parity across all tables | **`[APPROVE]`** *(Guardrail A)* | 2-way concurrency: `57.55` (MTP-OFF, `1.70×`, closure `<= 0.23%`), `59.99` (MTP-ON `d2 K=32K`, `1.78×`, closure `<= 0.17%`), red-team unseen `fast` **`62.74 E2E`** (`1.86×`, closure `<= 0.011%`) |

---

## 2. Two Enforced Reporting & Behavioral Guardrails

1. **Guardrail A — Strict Same-Denominator Speedups**:
   - Internal `decode_core_tok_s` (`Pure Core = 83.27 tok/s`) excludes MTP draft, verify rollback, N-gram I/O wait, and sampling, whereas `llama.cpp b13171`'s `42.23 tok/s` (`predicted_per_second`) includes them.
   - Therefore, dividing `83.27 / 42.23` (`1.97×`) is permanently banned from all headlines; all published speedups strictly use **`Pred Core`** (`73.04 / 42.23 = 1.73×`) and full **`E2E`** (`66.39 / 37.51 = 1.77×`).
2. **Guardrail B — Cross-Request Statefulness of `--dynamic-promote on`**:
   - Long-lived serving with `--dynamic-promote on` retains promoted hot-expert placements across requests, which can shift floating-point FMA accumulation order by `~1e-5` on razor-thin greedy tie tokens relative to a cold process start.
   - For strict cross-request bit-for-bit reproducibility across arbitrary request histories, pass `--dynamic-promote off` (`66.11 Pred / 60.44 E2E`).

---

## 3. Post-Wave-6 Serving & Pure-Rust Gateway Verification (`2026-12-12`)

After Wave 6 certification, I updated the engine serving wrapper (zero `.cu` kernel edits via `-ReusePtx`) and deployed the zero-crate pure-Rust tri-protocol gateway (`qwen4-gateway.exe`, `603.5 KiB`, `4.86 MiB` RSS), passing all 6 live acceptance tests:

1. OpenAI Chat (`/v1/chat/completions`): `stop` early upstream abort (`1,158 ms`), `400 context_length_exceeded` guard;
2. OpenAI Responses (`/v1/responses`): 13 typed SSE events + `previous_response_id` chain (`cached_tokens = 81/98`);
3. Anthropic Messages (`/v1/messages` + `/count_tokens = 42`): `thinking_delta`, `signature_delta`, Turn 2 `cache_read_input_tokens = 264`;
4. TOML hot-reload: `default_max_tokens 16384 → 24576 → broken TOML safely rejected keeping live config → 16384`;
5. `selective_bf16` (`512K` opt-in): `24K` cold prefill `789.3 tok/s` (`30.4 s`); `650`-tok stripped-think rollback hitting protected `prefill_end` (`97.6%`, `TTFT = 1,107 ms`);
6. Real native `18.4K` multi-turn agent dual-session: cold `727 tok/s` (`25.3 s`) → Turn 2 **`99.9%` hit / `TTFT 475 ms` / `API 1.00 s` / `dec 53.5 tok/s` (`mtp 80%`)**.
