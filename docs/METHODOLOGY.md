# Measurement & Precision Methodology

Speed numbers without matched baselines, thermal checks, and precision measurements are easy to fool yourself with. The verification scripts in [harness/](../harness/) check four things on every major change:

## 1. Dual-Anchor Precision Checks

Comparing only against `llama.cpp` is noisy: on `Qwen4-35B-A3B`, `llama.cpp b13171`'s `Q8_1` quantized activations already have `KL ~ 2e-2` variance against FP32. So I check against two anchors:

1. **Exact FP32 reference pass**: compare layer dumps and logits (`max_abs`, `RMSE`, cosine similarity, Top-1/Top-5 flips, KL divergence). On Study 01: `KL = 6.242e-10`, `cos = 0.999999999788`, `0` Top-1/Top-5 flips, and `A/A max_abs = 0.0`.
2. **8-domain perplexity vs. `llama.cpp b13171`**: default `--prefill-tc fp32` gives `-23.73%` lower prose perplexity than `llama.cpp Q8_1`.
3. **Context-bounded opt-in modes**: faster prefill modes (`split_bf16`, `selective_bf16`) must pass 8-bucket PPL and `n_predict >= 512` NIAH at their target length. Because `selective_bf16` broke at `1M` (`0/5`), it stays opt-in for `<= 512K` while `fp32` stays the default.

## 2. Verifying the 40.96 GB External N-gram Table

To make sure the engine actually reads and applies the external BF16 N-gram table rather than silently skipping it:

1. Starting without `--ple` exits with `rc != 0`.
2. Swapping in an all-zero table shifts logits (`KL = 2.4522`, Top-1 flips `271 → 3648`).
3. Poisoning one random 256-byte row (`Head-5 row=58213893`) shifts logits (`KL = 4.527e-2`, `max_abs = 3.370`).
4. Win32 Direct-IO counters match physical reads (`4.697 GB` read during the `1M` NIAH run).

## 3. Lossless Speculative Decoding (MTP)

- Default `--expert-prior none` avoids overfitting benchmark prompt distributions.
- Under greedy decoding, MTP on (`d = 2..3`, `K = 32K..248K`, across dynamic-promotion epoch boundaries) must match MTP off token-for-token (`27/27` standard suite + `2/2` unseen hold-out across 16 epochs).
- At `temperature > 0`, stochastic MTP uses batched Leviathan rejection sampling + residual resampling so the output distribution stays unbiased.

## 4. Matched Denominators, Thermal Bands & WDDM Hygiene

- **Same-denominator speedups**: `Pred Core` divides output tokens by total generation time (including draft, verify, rollback, N-gram I/O, and sampling)—matching `llama.cpp`'s `predicted_per_second`. Stripped internal `Pure Core` time (`83.27 tok/s`) is kept strictly for kernel profiling and never divided by `llama.cpp`'s `42.23 tok/s`.
- **Same thermal band**: NVML polls at `<= 100 ms`; compared runs must stay within `|ΔT| <= 5.0 °C` with zero thermal throttling.
- **WDDM & wall-time closure**: Windows PDH tracks dedicated and shared VRAM (`wddmDelta = 0.0 MB` on certified runs), process RSS stays `<= 13.5 GB` on a 32 GB host, and disjoint stage timings must sum to within `1%` of wall time (`0.0008%–0.23%` in Study 01).
- **Kernel checks**: CUDA kernels are checked with `ptxas -v` (`0 B` stack frame, `0` spills) and `cuobjdump --dump-sass`.
