# Measurement & Zero-Degradation Methodology

Performance numbers without precision, thermal, and denominator discipline are noise. Every claim in **`tLLM`** is governed by the adversarial verification gates below (implemented in [harness/](../harness/)).

## 1. Dual-Anchor Zero-Degradation Precision Gate (Gate 4)

Benchmarking a new engine solely against a third-party quantized reference engine is unsafe: in Study 01, I measured that `llama.cpp b13171`'s `Q8_1` quantized-activation path exhibits `KL ~ 2e-2` variance of its own. Therefore, I enforce a **dual-anchor protocol**:

1. **Primary Master Anchor (Exact FP32)**: Compare per-layer activations and logits against an exact FP32 reference pass (`max_abs`, `RMSE`, cosine similarity, Top-1/Top-5 rank flips, and KL divergence). Certified Study 01 result: **`KL = 6.242e-10`**, `cos = 0.999999999788`, **`0` Top-1/Top-5 flips**, and **`A/A max_abs = 0.000000e+00`**.
2. **Secondary Reference Anchor (Multi-Bucket PPL)**: Measure perplexity across 8 distinct domains (`prose`, `code`, `math`, `zh`, etc.) against `llama.cpp b13171`. Certified Study 01 result: default `--prefill-tc fp32` improves `prose` PPL by **`-23.73%`** relative to `llama.cpp Q8_1`.
3. **Strict Opt-In Low-Precision Boundary**: Lower-precision prefill modes (`split_bf16`, `selective_bf16`) must pass 8-bucket PPL + high-entropy NIAH (`n_predict >= 512`) within their exact declared context envelope (`<= 512K`). Any long-horizon failure (`1M` GDN `0/5` under `selective_bf16`) permanently bans that mode from being default or used at that length.

## 2. Four-Ring External Table Anti-Bypass Gate (Gate 4.8)

For models with large external lookup tables (e.g., `40.96 GB` BF16 N-gram table), silent fallback or partial bypass can fake high throughput. Passing Gate 4.8 requires all four independent proofs:

1. **Missing-file hard fail**: Launching without `--ple` must exit non-zero (`rc != 0`), never silently fall back to zeros.
2. **All-zero counterfactual**: Replacing the table with zeros must trigger a large logit shift (`KL = 2.4522`, Top-1 flip `271 → 3648`).
3. **Single-row random canary poisoning**: Corrupting a single randomly chosen 256-byte row (`Head-5 row=58213893`) must produce measurable divergence (`KL = 4.527e-2`, `max_abs = 3.370`).
4. **Verified OS I/O byte accounting**: Direct-IO counters must record non-trivial physical disk reads proportional to token traffic (`4.697 GB` verified during the `1M` NIAH run).

## 3. Lossless Speculative Decoding & Zero-Prior Gate (Gate 4.9)

- **Zero test-set prior overfitting**: Default `--expert-prior none` is mandatory; static test-calibrated expert priors (`q4ep`) are banned from default execution.
- **Greedy MTP mathematical equivalence**: With MTP enabled (`d = 2..3`, `K = 32K..248K`, across dynamic-promotion epoch boundaries), greedy outputs must be **`100.00% BIT-EXACT`** with MTP-OFF (`27/27` standard suite + `2/2` unseen hold-out across 16 epochs).
- **Stochastic MTP unbiasedness (`temperature > 0`)**: Must use exact batched Leviathan rejection sampling + residual distribution resampling—never greedy fallback or biased heuristics.

## 4. Same-Denominator, Same-Thermal-Band & WDDM Safety Gates (Gates 5 & 6)

- **Strict same-denominator speedups (Guardrail A)**:
  - Report **Core (`Pred Core`)** and **End-to-End (`E2E`)** side by side.
  - `Pred Core` divides total generated tokens by full generation wall time (including draft, verify, rollback, N-gram I/O wait, and sampling)—matching `llama.cpp`'s `predicted_per_second`.
  - Stripped internal `Pure Core` timings (which exclude draft/verify/I/O overhead) may be reported only as internal micro-diagnostics and are **never** divided by a reference engine's `predicted_per_second`.
  - Never stamp one deployment profile's speed (`fast`) onto another profile (`balanced36k` or `1m`).
- **Same-thermal-band A/B**: Collect `<= 100 ms` NVML telemetry (GPU temp, clocks, power, throttle bitmask) and require `|ΔT| <= 5.0 °C` and zero thermal throttling between compared arms.
- **WDDM shared-VRAM zero-spillover & wall-time closure**: Sample Windows PDH dedicated/shared VRAM counters (`wddmDelta == 0.0 MiB` on certified runs), enforce process RSS ceiling (`<= 13.50 GiB` on a 32 GiB host), and require disjoint stage timings to close within `<= 1%` of end-to-end wall clock (Study 01 achieved `0.0008%–0.23%`).
- **SASS kernel hygiene**: New CUDA kernels must pass `ptxas -v` (`0 B` stack frame, `0` spill stores/loads) and `cuobjdump --dump-sass` audit before merge.
