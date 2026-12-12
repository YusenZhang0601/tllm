# `harness/` — Red-Team Verification & Same-Denominator Benchmark Suite

Pure Python 3.10+ (standard library only) verification framework enforcing [docs/METHODOLOGY.md](../docs/METHODOLOGY.md):

- **`oracle_checker.py`**: Dual-anchor KL/PPL/Top-K comparison, tail-mass-preserving KL bounds, 4-ring external N-gram anti-bypass canary verification, and greedy tie-margin guards.
- **`corpus_and_niah.py`**: Deterministic high-entropy multi-needle NIAH generator (`4K` → `1M`, `n_predict >= 512`) and 8-bucket multi-domain PPL corpus.
- **`nvml_telemetry.py`**: `<= 100 ms` NVML thermal/clock/power/throttle sampling + Windows PDH WDDM dedicated/shared VRAM monitoring.
- **`host_guard.py`**: Configurable pre/post host-safety snapshot (WDDM driver invariant, zero lingering GPU compute PIDs, optional user-configured protected tasks/processes/files via `TLLM_PROTECTED_*` env vars).
- **`timing_collector.py` & `phase2_ablation.py`**: Same-denominator `Pred Core` / `E2E` accounting, disjoint stage wall-time closure verification, and wave-by-wave ablation report generation.
- **`test_harness.py`**: Offline unit tests verifying every red-team gate without requiring a GPU or model weights.

## Run Offline Unit Tests

```bash
python3 -m unittest discover -s harness -v
```
