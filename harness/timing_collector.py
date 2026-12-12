"""Dual-Metric Timing Collector & Stage Closure Auditor (Red-Team Gate 3.2).

Enforces strict Dual-Metric discipline from methods/measurement.md & GATE_PROTOCOL.md:
- ALWAYS pairs Core Inference Stage breakdown (prefill, decode win_ms, N-gram, MTP verify/rollback,
  sampling) with Full End-to-End Wall-Clock (E2E) time (tokenization + ingest + decode + detok/IPC).
- Decode metric MUST include `win_ms = gen_ms / max(1, emitted_tokens - accepted_draft_tokens)`,
  which is invariant to MTP acceptance rate fluctuations.
- Enforces Stage Closure Error <= 3.0% (|sum(stages) - e2e_wall_ms| / e2e_wall_ms <= 0.03).
- Provides A/A repeatability noise floor computation and ABAB interleaved comparison tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .provenance import assert_all_finite, assert_scalar_finite


@dataclass
class DualMetricRecord:
    """Single timed inference execution with mandatory core + E2E dual metrics."""

    workload_id: str
    prompt_tokens: int
    cached_tokens: int
    emitted_tokens: int
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0

    # End-to-end wall clock (ms) from client/caller perspective
    e2e_wall_ms: float = 0.0
    ttft_ms: float = 0.0

    # Stage breakdown (ms) — must close against e2e_wall_ms within <= 3.0%
    tokenize_and_ipc_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_core_ms: float = 0.0
    ngram_lookup_ms: float = 0.0  # 0.0 if folded inside prefill/decode (annotated via stage_mode)
    mtp_verify_rollback_ms: float = 0.0
    sampling_and_detok_ms: float = 0.0

    # Stage accounting mode: 'disjoint' (all stages additive) or 'folded_in_core' (llama.cpp server)
    stage_mode: str = "folded_in_core"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_metrics(self, closure_limit_pct: float = 3.0) -> dict[str, Any]:
        for fname, val in [
            ("e2e_wall_ms", self.e2e_wall_ms),
            ("ttft_ms", self.ttft_ms),
            ("tokenize_and_ipc_ms", self.tokenize_and_ipc_ms),
            ("prefill_ms", self.prefill_ms),
            ("decode_core_ms", self.decode_core_ms),
            ("ngram_lookup_ms", self.ngram_lookup_ms),
            ("mtp_verify_rollback_ms", self.mtp_verify_rollback_ms),
            ("sampling_and_detok_ms", self.sampling_and_detok_ms),
        ]:
            assert_scalar_finite(val, f"{self.workload_id}.{fname}")

        if self.e2e_wall_ms <= 0.0:
            raise ValueError(f"GATE_VETO_TIMING: e2e_wall_ms <= 0 for {self.workload_id}")

        # Number of target forward windows (immune to MTP accept-rate jitter)
        forward_windows = max(1, self.emitted_tokens - self.accepted_draft_tokens)
        if self.stage_mode == "disjoint":
            # Anti-cheat: full decode step includes N-gram IO wait + MTP draft/verify + sampling!
            # Prevents inflating decode_tok_s by shifting work out of decode_core_ms.
            total_decode_ms = (
                self.decode_core_ms
                + self.ngram_lookup_ms
                + self.mtp_verify_rollback_ms
                + self.sampling_and_detok_ms
            )
            stage_sum_ms = self.tokenize_and_ipc_ms + self.prefill_ms + total_decode_ms
        else:
            # llama-server timings fold N-gram + MTP verify + sampling inside prompt_ms/predicted_ms
            total_decode_ms = self.decode_core_ms
            stage_sum_ms = self.tokenize_and_ipc_ms + self.prefill_ms + self.decode_core_ms

        win_ms = total_decode_ms / forward_windows if self.emitted_tokens > 0 else 0.0
        core_decode_tps = (self.emitted_tokens / (total_decode_ms / 1000.0)) if total_decode_ms > 0 else 0.0
        core_prefill_tps = (self.prompt_tokens / (self.prefill_ms / 1000.0)) if self.prefill_ms > 0 else 0.0
        e2e_decode_tps = (self.emitted_tokens / (self.e2e_wall_ms / 1000.0)) if self.e2e_wall_ms > 0 else 0.0

        accept_rate = (self.accepted_draft_tokens / self.drafted_tokens) if self.drafted_tokens > 0 else 0.0
        mean_accept_len = (self.emitted_tokens / forward_windows) if self.emitted_tokens > 0 else 0.0

        residual_ms = self.e2e_wall_ms - stage_sum_ms
        closure_err_pct = abs(residual_ms) / self.e2e_wall_ms * 100.0

        return {
            "workload_id": self.workload_id,
            "tokens": {
                "prompt_evaluated": self.prompt_tokens,
                "prompt_cached": self.cached_tokens,
                "emitted": self.emitted_tokens,
                "drafted": self.drafted_tokens,
                "accepted_draft": self.accepted_draft_tokens,
                "forward_windows": forward_windows,
                "mtp_accept_rate": round(accept_rate, 6),
                "mtp_mean_accept_len": round(mean_accept_len, 4),
            },
            "core_inference": {
                "prefill_ms": round(self.prefill_ms, 3),
                "prefill_tok_s": round(core_prefill_tps, 3),
                "decode_ms": round(total_decode_ms, 3),
                "decode_core_only_ms": round(self.decode_core_ms, 3),
                "decode_win_ms": round(win_ms, 3),
                "decode_tok_s": round(core_decode_tps, 3),
                "ngram_lookup_ms": round(self.ngram_lookup_ms, 3),
                "mtp_verify_rollback_ms": round(self.mtp_verify_rollback_ms, 3),
                "sampling_and_detok_ms": round(self.sampling_and_detok_ms, 3),
                "stage_mode": self.stage_mode,
            },
            "e2e_wall": {
                "e2e_wall_ms": round(self.e2e_wall_ms, 3),
                "ttft_ms": round(self.ttft_ms, 3),
                "tokenize_and_ipc_ms": round(self.tokenize_and_ipc_ms, 3),
                "e2e_decode_tok_s": round(e2e_decode_tps, 3),
            },
            "closure": {
                "stage_sum_ms": round(stage_sum_ms, 3),
                "residual_ms": round(residual_ms, 3),
                "closure_err_pct": round(closure_err_pct, 4),
                "limit_pct": closure_limit_pct,
                "passed": closure_err_pct <= closure_limit_pct,
            },
            "extra": dict(self.extra),
        }


def from_llama_server_response(
    workload_id: str,
    response_json: Mapping[str, Any],
    e2e_wall_ms: float,
    ttft_ms: float | None = None,
    measured_tokenize_ms: float = 0.0,
    measured_ipc_ms: float = 0.0,
) -> DualMetricRecord:
    """Build a DualMetricRecord directly from llama-server OR qwen4-native /completion JSON.

    Automatically detects qwen4-native disjoint stage fields (`decode_core_ms`, `ngram_io_wait_ms`,
    `mtp_draft_ms`, `mtp_verify_rollback_ms`, `sampling_and_detok_ms`) while staying 100%
    compatible with llama-server's folded timings.
    Never fabricates or absorbs unattributed residual into tokenize_and_ipc_ms!
    """
    timings = response_json.get("timings", {})
    prompt_n = int(timings.get("prompt_n", 0))
    cache_n = int(timings.get("cache_n", 0))
    pred_n = int(timings.get("predicted_n", 0))
    draft_n = int(timings.get("draft_n", 0))
    draft_acc = int(timings.get("draft_n_accepted", 0))
    prompt_ms = float(timings.get("prompt_ms", timings.get("prefill_ms", 0.0)))

    server_tok_ms = float(timings.get("tokenize_ms", 0.0))
    # Avoid double-counting tokenization if caller already measured /tokenize separately
    eff_tok_ms = float(measured_tokenize_ms) if measured_tokenize_ms > 0.0 else server_tok_ms
    explicit_host_ms = eff_tok_ms + float(measured_ipc_ms)

    is_disjoint = "decode_core_ms" in timings
    if is_disjoint:
        decode_core_ms = float(timings.get("decode_core_ms", 0.0))
        ngram_ms = float(timings.get("ngram_io_wait_ms", 0.0))
        mtp_ms = float(timings.get("mtp_draft_ms", 0.0)) + float(timings.get("mtp_verify_rollback_ms", 0.0))
        samp_ms = float(timings.get("sampling_and_detok_ms", 0.0))
        stage_mode = "disjoint"
    else:
        decode_core_ms = float(timings.get("predicted_ms", 0.0))
        ngram_ms = 0.0
        mtp_ms = 0.0
        samp_ms = 0.0
        stage_mode = "folded_in_core"

    return DualMetricRecord(
        workload_id=workload_id,
        prompt_tokens=prompt_n,
        cached_tokens=cache_n,
        emitted_tokens=pred_n,
        drafted_tokens=draft_n,
        accepted_draft_tokens=draft_acc,
        e2e_wall_ms=e2e_wall_ms,
        ttft_ms=ttft_ms if ttft_ms is not None else (prompt_ms + explicit_host_ms),
        tokenize_and_ipc_ms=explicit_host_ms,
        prefill_ms=prompt_ms,
        decode_core_ms=decode_core_ms,
        ngram_lookup_ms=ngram_ms,
        mtp_verify_rollback_ms=mtp_ms,
        sampling_and_detok_ms=samp_ms,
        stage_mode=stage_mode,
        extra={
            "raw_timings": dict(timings),
            "measured_tokenize_ms": round(eff_tok_ms, 3),
            "measured_ipc_ms": round(measured_ipc_ms, 3),
        },
    )


from_server_response = from_llama_server_response


def summarize_repeated_trials(values: Sequence[float], name: str = "metric") -> dict[str, float]:
    """Compute robust trial summary (median, mean, min, max, stdev, cv_pct, iqr)."""
    assert_all_finite(values, name=name)
    s = sorted(float(v) for v in values)
    n = len(s)
    mean = sum(s) / n
    med = s[n // 2] if (n % 2 == 1) else 0.5 * (s[n // 2 - 1] + s[n // 2])
    var = sum((x - mean) ** 2 for x in s) / max(1, n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    q1 = s[int(0.25 * (n - 1))]
    q3 = s[int(0.75 * (n - 1))]
    return {
        "n": float(n),
        "median": round(med, 4),
        "mean": round(mean, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "stdev": round(std, 4),
        "cv_pct": round((std / abs(mean) * 100.0) if mean != 0 else 0.0, 4),
        "iqr": round(q3 - q1, 4),
    }


def evaluate_abab_delta(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    aa_noise_band: float,
    lower_is_better: bool = True,
) -> dict[str, Any]:
    """Gate 3.2 rule: claims < 15% must pass ABAB and exceed 3x A/A noise floor."""
    sa = summarize_repeated_trials(arm_a, "arm_a")
    sb = summarize_repeated_trials(arm_b, "arm_b")
    assert_scalar_finite(aa_noise_band, "aa_noise_band")

    diff = (sa["median"] - sb["median"]) if lower_is_better else (sb["median"] - sa["median"])
    rel_gain_pct = (diff / abs(sa["median"]) * 100.0) if sa["median"] != 0 else 0.0
    significant = abs(diff) > (3.0 * aa_noise_band)
    return {
        "arm_a": sa,
        "arm_b": sb,
        "delta": round(diff, 4),
        "rel_gain_pct": round(rel_gain_pct, 4),
        "aa_noise_band": aa_noise_band,
        "sigma_multiple": round(abs(diff) / max(1e-12, aa_noise_band), 2),
        "exceeds_3x_noise": significant,
        "verdict": "SIGNIFICANT" if significant else "WITHIN_NOISE",
    }
