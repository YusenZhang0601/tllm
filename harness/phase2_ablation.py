"""Phase 2 5-Domain MTP Shortlist Sweep & Wave-by-Wave Ablation Table Generator.

Implements:
1. PHASE2_KERNEL_AND_REPACK_SPEC.md §5.4 — 5-Domain MTP Shortlist Sweep:
   - Sweeps K_static in {248320 (full), 65536, 32768, 16384} x n_max in {2, 3}
     across all 5 Oracle primary domains (zh_reasoning, en_longform, code_py_cpp,
     math_multistep, tool_call_json).
   - Tracks all 6 required metrics:
       (1) Per-domain shortlist coverage P(true_draft_top1 in S_draft)
       (2) Per-domain acceptance rate alpha_domain, E[L]_domain, and delta_alpha vs 248320
       (3) Draft time (draft_ms) and verify/rollback time (verify_ms)
       (4) Dual-metric Core decode tok/s + decode_win_ms + E2E wall tok/s + closure <= 3.0%
       (5) Gate 4.9 hard check: 5/5 100.00% bit-exact greedy match vs MTP-OFF (0 diff)
       (6) Automated winner / fallback decision rule:
           - Promote K_static < 248320 ONLY if ALL hard gates pass (Gate 4.9 5/5 exact,
             Gate 5 dual WDDM + VRAM + RAM, thermal band |dT| <= 5.0 C, closure <= 3.0%)
             AND 5-domain mean E2E gain >= +8.0% AND every single domain E2E delta >= -1.0%.
           - Otherwise auto-fallback to safe positive K=65536 (if valid & >0% mean E2E &
             no domain < -1.0%) or full vocabulary K=248320.
2. Phase 2 Wave-by-Wave Ablation Comparison Table Generator:
   - Anchored directly to sealed Phase 0 oracle_baseline.json (llama.cpp b13171).
   - Reads harness artifacts (bench_suite_native.json, mtp_equiv_native.json,
     native_parity_report.json, ctx_ceiling_niah_native_f16.json, mtp_shortlist_sweep.json)
     or structured wave dicts and emits finite JSON (`phase2_ablation_summary.json`) +
     Markdown (`PHASE2_ABLATION_TABLE.md`) with cumulative speedups, incremental wave
     deltas, thermal band, dual WDDM Gate 5, and Dual-Anchor Gate 4 verdicts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .corpus_and_niah import GREEDY_PROMPTS, MASTER_SEED
from .host_guard import capture_host_snapshot, verify_host_invariants
from .native_adapter import evaluate_same_backend_mtp_equivalence
from .nvml_telemetry import check_thermal_band, resolve_wddm_baseline_mib
from .provenance import assert_scalar_finite, atomic_write_json, utc_now_iso
from .timing_collector import from_llama_server_response

FULL_VOCAB_SIZE: int = 248320
DEFAULT_SHORTLIST_KS: tuple[int, ...] = (248320, 65536, 32768, 16384)
DEFAULT_SHORTLIST_NMAX: tuple[int, ...] = (2, 3)

SHORTLIST_MIN_MEAN_E2E_GAIN_PCT: float = 8.0
SHORTLIST_MIN_SINGLE_DOMAIN_E2E_DELTA_PCT: float = -1.0

# Phase 2 §6.1 engineering targets (for transparent target-gap reporting, tagged [折算])
PHASE2_SPEC_6_1_TARGETS: dict[str, float] = {
    "decode_short_mtp_off_core_tok_s": 75.0,
    "five_domain_mtp_on_core_tok_s": 95.0,
    "cold_32k_prefill_tok_s": 1600.0,
    "max_stable_ctx_exact_fp16": 1000000.0,
    "concurrency_2way_e2e_tok_s": 125.0,
}


def _finite_opt(val: Any, name: str) -> float | None:
    if val is None:
        return None
    return assert_scalar_finite(float(val), name)


def _ratio_opt(num: float | None, den: float | None, name: str = "ratio") -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return round(assert_scalar_finite(float(num) / float(den), name), 4)


def _pct_delta_opt(new_val: float | None, old_val: float | None, name: str = "pct_delta") -> float | None:
    if new_val is None or old_val is None or old_val <= 0.0:
        return None
    return round(assert_scalar_finite(((float(new_val) - float(old_val)) / float(old_val)) * 100.0, name), 3)


def _median_opt(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    s = sorted(assert_scalar_finite(float(v), "median_elem") for v in vals)
    n = len(s)
    return s[n // 2] if (n % 2 == 1) else 0.5 * (s[n // 2 - 1] + s[n // 2])


# ---------------------------------------------------------------------------
# Part 1: 5-Domain MTP Shortlist Sweep Decision & Formatter (§5.4)
# ---------------------------------------------------------------------------

def _extract_shortlist_domain_entry(run_record: Mapping[str, Any], k_static: int) -> dict[str, Any]:
    """Extract all §5.4 metrics from one domain completion record."""
    did = str(run_record.get("id", "unknown"))
    metrics = run_record.get("metrics") or {}
    tokens = metrics.get("tokens") or {}
    core = metrics.get("core_inference") or {}
    e2e = metrics.get("e2e_wall") or {}
    closure = metrics.get("closure") or {}
    raw_timings = (metrics.get("extra") or {}).get("raw_timings") or {}

    core_tps = assert_scalar_finite(float(core.get("decode_tok_s", 0.0)), f"{did}.core_tps")
    win_ms = assert_scalar_finite(float(core.get("decode_win_ms", 0.0)), f"{did}.win_ms")
    e2e_tps = assert_scalar_finite(float(e2e.get("e2e_decode_tok_s", 0.0)), f"{did}.e2e_tps")
    alpha = assert_scalar_finite(float(tokens.get("mtp_accept_rate", 0.0)), f"{did}.alpha")
    e_l = assert_scalar_finite(float(tokens.get("mtp_mean_accept_len", 1.0)), f"{did}.e_l")
    drafted = int(tokens.get("drafted", 0))
    fwd_wins = max(1, int(tokens.get("forward_windows", 1)))

    draft_ms_raw = raw_timings.get("mtp_draft_ms")
    verify_ms_raw = raw_timings.get("mtp_verify_rollback_ms")
    draft_ms = _finite_opt(draft_ms_raw, f"{did}.draft_ms")
    verify_ms = _finite_opt(verify_ms_raw, f"{did}.verify_ms")
    if verify_ms is None and "mtp_verify_rollback_ms" in core:
        verify_ms = _finite_opt(core.get("mtp_verify_rollback_ms"), f"{did}.verify_ms_folded")

    # Shortlist coverage P(true_draft_top1 in S_draft) — never fabricated if omitted
    cov: float | None = None
    if k_static >= FULL_VOCAB_SIZE:
        cov = 1.0
    elif "mtp_shortlist_coverage" in raw_timings and raw_timings["mtp_shortlist_coverage"] is not None:
        cov = assert_scalar_finite(float(raw_timings["mtp_shortlist_coverage"]), f"{did}.shortlist_cov")
    elif raw_timings.get("mtp_shortlist_total"):
        tot = float(raw_timings["mtp_shortlist_total"])
        hits = float(raw_timings.get("mtp_shortlist_hits", 0.0))
        if tot > 0:
            cov = assert_scalar_finite(hits / tot, f"{did}.shortlist_cov_ratio")

    closure_err = assert_scalar_finite(float(closure.get("closure_err_pct", 0.0)), f"{did}.closure_err")
    closure_ok = bool(closure.get("passed", closure_err <= 3.0))

    return {
        "id": did,
        "core_tok_s": round(core_tps, 3),
        "decode_win_ms": round(win_ms, 3),
        "e2e_tok_s": round(e2e_tps, 3),
        "alpha_domain": round(alpha, 6),
        "e_l_domain": round(e_l, 4),
        "drafted_tokens": drafted,
        "forward_windows": fwd_wins,
        "draft_ms": round(draft_ms, 3) if draft_ms is not None else None,
        "draft_ms_per_draft": round(draft_ms / drafted, 3) if (draft_ms is not None and drafted > 0) else None,
        "verify_ms": round(verify_ms, 3) if verify_ms is not None else None,
        "verify_ms_per_window": round(verify_ms / fwd_wins, 3) if verify_ms is not None else None,
        "shortlist_coverage": round(cov, 6) if cov is not None else None,
        "closure_err_pct": round(closure_err, 4),
        "closure_passed": closure_ok,
    }


def decide_mtp_shortlist_winner(
    candidates: Sequence[Mapping[str, Any]],
    min_mean_e2e_gain_pct: float = SHORTLIST_MIN_MEAN_E2E_GAIN_PCT,
    min_single_domain_e2e_delta_pct: float = SHORTLIST_MIN_SINGLE_DOMAIN_E2E_DELTA_PCT,
    full_vocab_size: int = FULL_VOCAB_SIZE,
) -> dict[str, Any]:
    """Apply PHASE2_KERNEL_AND_REPACK_SPEC.md §5.4 decision & auto-fallback rule.

    Hard gates per candidate (zero exemptions):
      1. Gate 4.9 5/5 100.00% bit-exact greedy match vs MTP-OFF (`mtp_equivalence.passed == True`).
      2. Gate 5 host telemetry pass (`host_gates_pass == True`).
      3. Same thermal band (`|dT| <= 5.0 C`) vs MTP-OFF AND vs K=248320 baseline at same n_max.
      4. All 5 domains closure error <= 3.0%.

    Promotion rule for K_static < full_vocab_size:
      - Requires valid full-vocab (248320) baseline at the SAME n_max;
      - 5-domain mean E2E gain >= +8.0% vs K=248320;
      - Every single domain E2E delta >= -1.0% vs K=248320.

    Auto-fallback when no shortlist qualifies for promotion:
      1. Best valid K=65536 with mean E2E gain > 0.0% and min single-domain delta >= -1.0%;
      2. Else best valid full-vocab K=248320 by mean E2E tok/s;
      3. Else VETO_NO_VALID_MTP_CONFIG.
    """
    assert_scalar_finite(min_mean_e2e_gain_pct, "min_mean_e2e_gain_pct")
    assert_scalar_finite(min_single_domain_e2e_delta_pct, "min_single_domain_e2e_delta_pct")

    # Index valid full-vocab baselines by n_max
    full_by_nmax: dict[int, Mapping[str, Any]] = {}
    for c in candidates:
        n_max = int(c["n_max"])
        k_static = int(c["k_static"])
        if k_static >= full_vocab_size:
            full_by_nmax[n_max] = c

    evaluated: list[dict[str, Any]] = []
    promoted_pool: list[dict[str, Any]] = []
    fallback_64k_pool: list[dict[str, Any]] = []
    valid_full_pool: list[dict[str, Any]] = []

    for c in candidates:
        cid = str(c.get("config_id", f"mtp_n{c['n_max']}_k{c['k_static']}"))
        n_max = int(c["n_max"])
        k_static = int(c["k_static"])
        per_dom = list(c.get("per_domain") or [])
        eq = c.get("mtp_equivalence") or {}

        gate4_9_ok = bool(eq.get("passed", False)) and bool(eq.get("all_exact_match", False))
        host_ok = bool(c.get("host_gates_pass", False))
        tb_off = c.get("thermal_band_vs_mtp_off")
        tb_full = c.get("thermal_band_vs_full_vocab")
        thermal_off_ok = True if tb_off is None else bool(tb_off.get("passed", False))
        thermal_full_ok = True if (k_static >= full_vocab_size or tb_full is None) else bool(tb_full.get("passed", False))
        closure_ok = bool(per_dom) and all(bool(d.get("closure_passed", True)) for d in per_dom)

        reasons_rejected: list[str] = []
        if not gate4_9_ok:
            reasons_rejected.append("GATE_4_9_MTP_DIVERGENCE")
        if not host_ok:
            reasons_rejected.append("GATE_5_HOST_OR_WDDM_BREACH")
        if not thermal_off_ok:
            reasons_rejected.append("THERMAL_BAND_VS_MTP_OFF_FAIL")
        if not thermal_full_ok:
            reasons_rejected.append("THERMAL_BAND_VS_FULL_VOCAB_FAIL")
        if not closure_ok:
            reasons_rejected.append("TIMING_CLOSURE_EXCEEDS_3PCT")
        if len(per_dom) < 5:
            reasons_rejected.append(f"INCOMPLETE_DOMAINS({len(per_dom)}<5)")

        mean_core = (
            assert_scalar_finite(sum(float(d["core_tok_s"]) for d in per_dom) / len(per_dom), f"{cid}.mean_core")
            if per_dom
            else 0.0
        )
        mean_e2e = (
            assert_scalar_finite(sum(float(d["e2e_tok_s"]) for d in per_dom) / len(per_dom), f"{cid}.mean_e2e")
            if per_dom
            else 0.0
        )
        mean_alpha = (
            assert_scalar_finite(sum(float(d["alpha_domain"]) for d in per_dom) / len(per_dom), f"{cid}.mean_alpha")
            if per_dom
            else 0.0
        )
        mean_el = (
            assert_scalar_finite(sum(float(d["e_l_domain"]) for d in per_dom) / len(per_dom), f"{cid}.mean_el")
            if per_dom
            else 0.0
        )
        covs = [float(d["shortlist_coverage"]) for d in per_dom if d.get("shortlist_coverage") is not None]
        mean_cov = round(sum(covs) / len(covs), 6) if covs else None
        draft_vals = [float(d["draft_ms"]) for d in per_dom if d.get("draft_ms") is not None]
        verify_vals = [float(d["verify_ms"]) for d in per_dom if d.get("verify_ms") is not None]
        mean_draft_ms = round(sum(draft_vals) / len(draft_vals), 3) if draft_vals else None
        mean_verify_ms = round(sum(verify_vals) / len(verify_vals), 3) if verify_vals else None

        # Compare vs K=248320 baseline at the same n_max
        base = full_by_nmax.get(n_max)
        per_dom_e2e_deltas: dict[str, float] = {}
        per_dom_delta_alpha: dict[str, float] = {}
        mean_e2e_gain_pct: float | None = None
        mean_core_gain_pct: float | None = None
        mean_delta_alpha: float | None = None
        min_dom_e2e_delta_pct: float | None = None
        worst_domain: str | None = None

        if k_static >= full_vocab_size:
            mean_e2e_gain_pct = 0.0
            mean_core_gain_pct = 0.0
            mean_delta_alpha = 0.0
            min_dom_e2e_delta_pct = 0.0
            for d in per_dom:
                per_dom_e2e_deltas[str(d["id"])] = 0.0
                per_dom_delta_alpha[str(d["id"])] = 0.0
        elif base is not None:
            base_eq = base.get("mtp_equivalence") or {}
            base_valid = bool(base_eq.get("passed", False)) and bool(base.get("host_gates_pass", False))
            if not base_valid:
                reasons_rejected.append(f"FULL_VOCAB_BASELINE_INVALID_FOR_NMAX_{n_max}")
            base_dom_map = {str(d["id"]): d for d in (base.get("per_domain") or [])}
            base_e2e_list: list[float] = []
            base_core_list: list[float] = []
            base_alpha_list: list[float] = []
            for d in per_dom:
                did = str(d["id"])
                bd = base_dom_map.get(did)
                if bd is None:
                    reasons_rejected.append(f"MISSING_BASELINE_DOMAIN_{did}")
                    continue
                be = assert_scalar_finite(float(bd["e2e_tok_s"]), f"base_{did}.e2e")
                bc = assert_scalar_finite(float(bd["core_tok_s"]), f"base_{did}.core")
                ba = assert_scalar_finite(float(bd["alpha_domain"]), f"base_{did}.alpha")
                if be <= 0.0:
                    reasons_rejected.append(f"ZERO_BASELINE_E2E_{did}")
                    continue
                delta_pct = assert_scalar_finite(((float(d["e2e_tok_s"]) - be) / be) * 100.0, f"{cid}.{did}.delta_pct")
                per_dom_e2e_deltas[did] = round(delta_pct, 3)
                per_dom_delta_alpha[did] = round(float(d["alpha_domain"]) - ba, 6)
                base_e2e_list.append(be)
                base_core_list.append(bc)
                base_alpha_list.append(ba)
            if base_e2e_list and len(base_e2e_list) == len(per_dom):
                base_mean_e2e = sum(base_e2e_list) / len(base_e2e_list)
                base_mean_core = sum(base_core_list) / len(base_core_list)
                base_mean_alpha = sum(base_alpha_list) / len(base_alpha_list)
                mean_e2e_gain_pct = round(((mean_e2e - base_mean_e2e) / base_mean_e2e) * 100.0, 3)
                mean_core_gain_pct = round(((mean_core - base_mean_core) / base_mean_core) * 100.0, 3) if base_mean_core > 0 else None
                mean_delta_alpha = round(mean_alpha - base_mean_alpha, 6)
                worst_domain = min(per_dom_e2e_deltas, key=lambda k: per_dom_e2e_deltas[k])
                min_dom_e2e_delta_pct = per_dom_e2e_deltas[worst_domain]
        else:
            reasons_rejected.append(f"MISSING_FULL_VOCAB_248320_BASELINE_FOR_NMAX_{n_max}")

        hard_gates_ok = len(reasons_rejected) == 0
        meets_promotion_rule = False
        promotion_notes: list[str] = []
        if k_static < full_vocab_size and hard_gates_ok and mean_e2e_gain_pct is not None and min_dom_e2e_delta_pct is not None:
            if mean_e2e_gain_pct < min_mean_e2e_gain_pct:
                promotion_notes.append(
                    f"mean_e2e_gain={mean_e2e_gain_pct:+.2f}% < +{min_mean_e2e_gain_pct:.1f}% threshold"
                )
            if min_dom_e2e_delta_pct < min_single_domain_e2e_delta_pct:
                promotion_notes.append(
                    f"single_domain_regression: {worst_domain}={min_dom_e2e_delta_pct:+.2f}% < {min_single_domain_e2e_delta_pct:+.1f}%"
                )
            meets_promotion_rule = (
                mean_e2e_gain_pct >= min_mean_e2e_gain_pct
                and min_dom_e2e_delta_pct >= min_single_domain_e2e_delta_pct
            )

        row = {
            "config_id": cid,
            "n_max": n_max,
            "k_static": k_static,
            "is_full_vocab": k_static >= full_vocab_size,
            "hard_gates_passed": hard_gates_ok,
            "gate4_9_exact_5of5": gate4_9_ok,
            "host_gates_pass": host_ok,
            "thermal_band_ok": thermal_off_ok and thermal_full_ok,
            "closure_all_ok": closure_ok,
            "mean_core_tok_s": round(mean_core, 3),
            "mean_e2e_tok_s": round(mean_e2e, 3),
            "mean_alpha": round(mean_alpha, 6),
            "mean_e_l": round(mean_el, 4),
            "mean_delta_alpha_vs_full": mean_delta_alpha,
            "mean_shortlist_coverage": mean_cov,
            "mean_draft_ms": mean_draft_ms,
            "mean_verify_ms": mean_verify_ms,
            "mean_core_gain_pct_vs_full": mean_core_gain_pct,
            "mean_e2e_gain_pct_vs_full": mean_e2e_gain_pct,
            "min_domain_e2e_delta_pct_vs_full": min_dom_e2e_delta_pct,
            "worst_domain": worst_domain,
            "per_domain_e2e_delta_pct": per_dom_e2e_deltas,
            "per_domain_delta_alpha": per_dom_delta_alpha,
            "meets_promotion_rule": meets_promotion_rule,
            "rejection_reasons": reasons_rejected,
            "promotion_notes": promotion_notes,
        }
        evaluated.append(row)

        if hard_gates_ok:
            if k_static >= full_vocab_size:
                valid_full_pool.append(row)
            elif meets_promotion_rule:
                promoted_pool.append(row)
            elif (
                k_static == 65536
                and mean_e2e_gain_pct is not None
                and mean_e2e_gain_pct > 0.0
                and min_dom_e2e_delta_pct is not None
                and min_dom_e2e_delta_pct >= min_single_domain_e2e_delta_pct
            ):
                fallback_64k_pool.append(row)

    # Select winner by highest measured 5-domain mean E2E tok/s (tie-break: larger K_static)
    winner: dict[str, Any] | None = None
    if promoted_pool:
        winner = max(promoted_pool, key=lambda r: (float(r["mean_e2e_tok_s"]), int(r["k_static"])))
        decision = "PROMOTE_SHORTLIST"
        rationale = (
            f"Promoted {winner['config_id']} (n_max={winner['n_max']}, K_static={winner['k_static']}): "
            f"mean E2E {winner['mean_e2e_tok_s']:.2f} tok/s ({winner['mean_e2e_gain_pct_vs_full']:+.2f}% >= +{min_mean_e2e_gain_pct:.1f}%), "
            f"worst domain {winner['worst_domain']}={winner['min_domain_e2e_delta_pct_vs_full']:+.2f}% (>= {min_single_domain_e2e_delta_pct:+.1f}%), "
            f"Gate 4.9 5/5 100.00% bit-exact."
        )
    elif fallback_64k_pool:
        winner = max(fallback_64k_pool, key=lambda r: float(r["mean_e2e_tok_s"]))
        decision = "FALLBACK_65536_SAFE_POSITIVE"
        rationale = (
            f"No shortlist met >=+{min_mean_e2e_gain_pct:.1f}% with >= {min_single_domain_e2e_delta_pct:+.1f}% single-domain floor; "
            f"auto-selected safe positive K=65536 ({winner['config_id']}, mean E2E {winner['mean_e2e_tok_s']:.2f} tok/s, "
            f"{winner['mean_e2e_gain_pct_vs_full']:+.2f}% vs 248320, Gate 4.9 5/5 exact)."
        )
    elif valid_full_pool:
        winner = max(valid_full_pool, key=lambda r: float(r["mean_e2e_tok_s"]))
        decision = "FALLBACK_FULL_VOCAB_248320"
        rationale = (
            f"Shortlist candidates did not meet promotion/fallback criteria; retained full 248,320 vocab "
            f"({winner['config_id']}, mean E2E {winner['mean_e2e_tok_s']:.2f} tok/s, Gate 4.9 5/5 exact)."
        )
    else:
        decision = "VETO_NO_VALID_MTP_CONFIG"
        rationale = "Zero MTP configurations passed all hard gates (Gate 4.9 5/5 exact + Gate 5 + thermal band + closure)."

    return {
        "rule": {
            "min_mean_e2e_gain_pct": min_mean_e2e_gain_pct,
            "min_single_domain_e2e_delta_pct": min_single_domain_e2e_delta_pct,
            "full_vocab_size": full_vocab_size,
        },
        "decision": decision,
        "selected_config_id": winner["config_id"] if winner else None,
        "selected_n_max": winner["n_max"] if winner else None,
        "selected_k_static": winner["k_static"] if winner else None,
        "selected_mean_e2e_tok_s": winner["mean_e2e_tok_s"] if winner else None,
        "selected_mean_core_tok_s": winner["mean_core_tok_s"] if winner else None,
        "rationale": rationale,
        "candidates_evaluated": evaluated,
        "passed": winner is not None,
    }


def format_mtp_shortlist_markdown(sweep_report: Mapping[str, Any]) -> str:
    """Render 5-domain MTP shortlist sweep report as clean Markdown table."""
    dec = sweep_report.get("decision") or {}
    rows = dec.get("candidates_evaluated") or []
    lines: list[str] = [
        "# Phase 2 5-Domain MTP Shortlist Sweep (`PHASE2_KERNEL_AND_REPACK_SPEC.md §5.4`)",
        "",
        f"- **Timestamp (UTC)**: `{sweep_report.get('timestamp_utc', 'n/a')}`",
        f"- **Decision**: **`{dec.get('decision', 'UNKNOWN')}`** — `selected={dec.get('selected_config_id')}` (`n_max={dec.get('selected_n_max')}`, `K_static={dec.get('selected_k_static')}`)",
        f"- **Rationale**: {dec.get('rationale', '')}",
        "",
        "## Sweep Matrix (`[实测]`)",
        "",
        "| Config | `n_max` | `K_static` | Coverage | `α` (`Δα`) | `E[L]` | `draft_ms` / `verify_ms` | Core `tok/s` | E2E `tok/s` (`Δ%` vs 248K) | Worst Domain `Δ%` | Gate 4.9 | Gate 5 / Thermal | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        cov_s = f"{r['mean_shortlist_coverage']*100:.2f}%" if r.get("mean_shortlist_coverage") is not None else "n/a"
        da_s = f"{r['mean_delta_alpha_vs_full']:+.4f}" if r.get("mean_delta_alpha_vs_full") is not None else "n/a"
        dm_s = f"{r['mean_draft_ms']:.1f}" if r.get("mean_draft_ms") is not None else "n/a"
        vm_s = f"{r['mean_verify_ms']:.1f}" if r.get("mean_verify_ms") is not None else "n/a"
        eg_s = f"{r['mean_e2e_gain_pct_vs_full']:+.2f}%" if r.get("mean_e2e_gain_pct_vs_full") is not None else "n/a"
        wd_s = (
            f"{r['worst_domain']} ({r['min_domain_e2e_delta_pct_vs_full']:+.2f}%)"
            if r.get("worst_domain") is not None and r.get("min_domain_e2e_delta_pct_vs_full") is not None
            else ("0.00%" if r.get("is_full_vocab") else "n/a")
        )
        g49 = "5/5 EXACT" if r.get("gate4_9_exact_5of5") else "VETO"
        g5 = "PASS" if (r.get("host_gates_pass") and r.get("thermal_band_ok") and r.get("closure_all_ok")) else "VETO"
        verd = (
            "SELECTED"
            if r.get("config_id") == dec.get("selected_config_id")
            else ("ELIGIBLE" if r.get("meets_promotion_rule") else ("BASELINE" if r.get("is_full_vocab") and r.get("hard_gates_passed") else "REJECT"))
        )
        lines.append(
            f"| `{r['config_id']}` | {r['n_max']} | {r['k_static']} | {cov_s} | "
            f"{r['mean_alpha']:.4f} ({da_s}) | {r['mean_e_l']:.3f} | {dm_s} / {vm_s} | "
            f"{r['mean_core_tok_s']:.2f} | {r['mean_e2e_tok_s']:.2f} ({eg_s}) | {wd_s} | {g49} | {g5} | **{verd}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_mtp_shortlist_sweep(args: Any) -> dict[str, Any]:
    """Execute live 5-domain MTP shortlist sweep on Tony against `qwen4-native.exe --server`."""
    # Lazy import avoids circular dependency with bench_runner
    from .bench_runner import ManagedLlamaServer, _resolve_engine_server_cmd, thermal_warmup

    etype = getattr(args, "engine_type", "native").strip().lower()
    if etype != "native":
        raise ValueError("GATE_VETO_ENGINE_TYPE: --mode mtp-shortlist-sweep requires --engine-type native")
    resolve_wddm_baseline_mib("native", cli_baseline_mib=getattr(args, "wddm_cuda_baseline_mib", 0.0))
    resolve_wddm_baseline_mib("native", cli_baseline_mib=getattr(args, "wddm_mtp_baseline_mib", 0.0))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ks_raw = getattr(args, "shortlist_ks", "248320,65536,32768,16384")
    nmax_raw = getattr(args, "shortlist_nmax_list", "2,3")
    ks = [int(x.strip()) for x in str(ks_raw).split(",") if x.strip()]
    nmax_list = [int(x.strip()) for x in str(nmax_raw).split(",") if x.strip()]
    # Always place full vocab (248320) first so every shortlist has a same-n_max baseline
    ks_ordered = sorted(dict.fromkeys(ks), reverse=True)

    before_snap = capture_host_snapshot("mtp_shortlist_sweep_before")
    sweep_ctx = max(4096, min(int(getattr(args, "ctx_size", 8192)), 8192))

    # 1. Run MTP-OFF reference once across all 5 primary domains
    cmd_off, _ = _resolve_engine_server_cmd(
        args, ctx_size=sweep_ctx, enable_mtp=False, n_parallel=1, threads=args.threads
    )
    mtp_off_runs: list[dict[str, Any]] = []
    with ManagedLlamaServer(
        cmd=cmd_off,
        port=args.port,
        log_path=out_dir / "shortlist_mtp_off.log",
        telemetry_csv=out_dir / "shortlist_mtp_off_telem.csv",
        wddm_cuda_pinned_baseline_mib=0.0,
        engine_type="native",
    ) as srv:
        ipc_ms = srv.client.measure_ipc_ping_ms()
        thermal_warmup(srv.client, rounds=1)
        for item in GREEDY_PROMPTS[:5]:
            toks_in, tok_ms = srv.client.tokenize(item["prompt"])
            res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                prompt=toks_in,
                n_predict=item["max_tokens"],
                temperature=0.0,
                seed=MASTER_SEED,
                cache_prompt=False,
            )
            dm = from_llama_server_response(
                workload_id=f"shortlist_off_{item['id']}",
                response_json=res,
                e2e_wall_ms=tok_ms + wall_ms,
                ttft_ms=tok_ms + ttft_ms,
                measured_tokenize_ms=tok_ms,
                measured_ipc_ms=ipc_ms,
            ).to_metrics()
            mtp_off_runs.append(
                {
                    "id": item["id"],
                    "domain": item["domain"],
                    "prompt_tokens": toks_in,
                    "output_tokens": [int(t) for t in res.get("tokens", [])],
                    "metrics": dm,
                }
            )
        mtp_off_load = srv.load_verification
    mtp_off_telem = srv.telemetry_summary

    # 2. Sweep (n_max, K_static) matrix
    candidates: list[dict[str, Any]] = []
    full_telem_by_nmax: dict[int, dict[str, Any]] = {}
    for n_max in nmax_list:
        for k_static in ks_ordered:
            cid = f"mtp_n{n_max}_k{k_static}"
            cmd_on, _ = _resolve_engine_server_cmd(
                args,
                ctx_size=sweep_ctx,
                enable_mtp=True,
                n_parallel=1,
                threads=args.threads,
                mtp_n_max_override=n_max,
                mtp_shortlist_k_override=k_static,
            )
            runs_on: list[dict[str, Any]] = []
            with ManagedLlamaServer(
                cmd=cmd_on,
                port=args.port,
                log_path=out_dir / f"shortlist_{cid}.log",
                telemetry_csv=out_dir / f"shortlist_{cid}_telem.csv",
                wddm_cuda_pinned_baseline_mib=0.0,
                engine_type="native",
            ) as srv:
                ipc_ms = srv.client.measure_ipc_ping_ms()
                thermal_warmup(srv.client, rounds=1)
                for item in GREEDY_PROMPTS[:5]:
                    toks_in, tok_ms = srv.client.tokenize(item["prompt"])
                    res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                        prompt=toks_in,
                        n_predict=item["max_tokens"],
                        temperature=0.0,
                        seed=MASTER_SEED,
                        cache_prompt=False,
                    )
                    dm = from_llama_server_response(
                        workload_id=f"shortlist_{cid}_{item['id']}",
                        response_json=res,
                        e2e_wall_ms=tok_ms + wall_ms,
                        ttft_ms=tok_ms + ttft_ms,
                        measured_tokenize_ms=tok_ms,
                        measured_ipc_ms=ipc_ms,
                    ).to_metrics()
                    runs_on.append(
                        {
                            "id": item["id"],
                            "domain": item["domain"],
                            "prompt_tokens": toks_in,
                            "output_tokens": [int(t) for t in res.get("tokens", [])],
                            "metrics": dm,
                        }
                    )
                load_ver = srv.load_verification
            telem_on = srv.telemetry_summary
            if k_static >= FULL_VOCAB_SIZE:
                full_telem_by_nmax[n_max] = telem_on

            eq = evaluate_same_backend_mtp_equivalence(
                mtp_off_runs,
                runs_on,
                mtp_off_telem=mtp_off_telem,
                mtp_on_telem=telem_on,
                min_required_domains=5,
            )
            tb_vs_off = check_thermal_band(mtp_off_telem, telem_on)
            tb_vs_full = (
                check_thermal_band(full_telem_by_nmax[n_max], telem_on)
                if (k_static < FULL_VOCAB_SIZE and n_max in full_telem_by_nmax)
                else None
            )
            eq_by_id = {str(d["id"]): d for d in eq.get("per_domain", [])}
            per_dom_metrics = []
            for r_on in runs_on:
                dm_entry = _extract_shortlist_domain_entry(r_on, k_static=k_static)
                dm_entry["exact_match"] = bool((eq_by_id.get(dm_entry["id"]) or {}).get("exact_match", False))
                per_dom_metrics.append(dm_entry)

            candidates.append(
                {
                    "config_id": cid,
                    "n_max": n_max,
                    "k_static": k_static,
                    "argv": cmd_on,
                    "load_verification": load_ver,
                    "per_domain": per_dom_metrics,
                    "mtp_equivalence": eq,
                    "telemetry": telem_on,
                    "host_gates_pass": bool(telem_on["gates"]["all_host_gates_pass"]),
                    "thermal_band_vs_mtp_off": tb_vs_off,
                    "thermal_band_vs_full_vocab": tb_vs_full,
                }
            )

    decision = decide_mtp_shortlist_winner(candidates)
    after_snap = capture_host_snapshot("mtp_shortlist_sweep_after")
    host_check = verify_host_invariants(before_snap, after_snap)

    report = {
        "schema": "qwen4_phase2_mtp_shortlist_sweep_v1",
        "timestamp_utc": utc_now_iso(),
        "mtp_off_reference": {
            "argv": cmd_off,
            "load_verification": mtp_off_load,
            "telemetry": mtp_off_telem,
            "per_domain": [_extract_shortlist_domain_entry(r, FULL_VOCAB_SIZE) for r in mtp_off_runs],
        },
        "candidates": candidates,
        "decision": decision,
        "host_guard": host_check,
    }
    atomic_write_json(out_dir / "mtp_shortlist_sweep.json", report)
    (out_dir / "MTP_SHORTLIST_SWEEP.md").write_text(format_mtp_shortlist_markdown(report), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Part 2: Phase 2 Wave-by-Wave Ablation Comparison Table Generator
# ---------------------------------------------------------------------------

def load_oracle_anchor_metrics(oracle_baseline_path: str | Path) -> dict[str, Any]:
    """Extract canonical sealed Phase 0 `llama.cpp b13171` anchor metrics from `oracle_baseline.json`."""
    op = Path(oracle_baseline_path)
    oracle = json.loads(op.read_text(encoding="utf-8"))
    champs = oracle.get("champion_configs_zero_loss") or {}
    o_off = champs.get("mtp_off_champion") or {}
    o_on = champs.get("mtp_on_champion") or {}
    bench = oracle.get("benchmark_suite_5_workloads") or {}
    o_2way = bench.get("concurrency_2way") or {}
    arm_a = (oracle.get("max_context_and_niah") or {}).get("arm_a_zero_loss_f16_kv") or {}

    # 3-trial median E2E for short decode (MTP-OFF)
    off_short_trials = ((bench.get("mtp_off_workloads") or {}).get("decode_short") or {}).get("trials") or []
    short_off_e2e = _median_opt(
        [float(t["e2e_wall"]["e2e_decode_tok_s"]) for t in off_short_trials if t.get("e2e_wall")]
    )

    # Cold-32K & Cold-64K prefill speeds from arm_a records
    cold_32k_tps: float | None = None
    cold_64k_tps: float | None = None
    for rec in arm_a.get("records") or []:
        if rec.get("status") != "OK":
            continue
        csz = int(rec.get("ctx_size", 0))
        ptps = ((rec.get("metrics") or {}).get("core_inference") or {}).get("prefill_tok_s")
        if csz == 32768 and ptps is not None:
            cold_32k_tps = _finite_opt(ptps, "oracle_cold_32k_prefill_tok_s")
        elif csz == 65536 and ptps is not None:
            cold_64k_tps = _finite_opt(ptps, "oracle_cold_64k_prefill_tok_s")

    return {
        "wave_id": "phase0_oracle_llama_b13171",
        "label": "Phase 0 Oracle (llama.cpp b13171)",
        "evidence": "[实测]",
        "oracle_baseline_path": str(op),
        "oracle_release": ((oracle.get("provenance") or {}).get("llama_cpp_upstream") or {}).get("release_tag", "b13171"),
        "decode_short_mtp_off_core_tok_s": _finite_opt(o_off.get("headline_decode_short_3trial_median_core_tok_s"), "o.short_off_core"),
        "decode_short_mtp_off_win_ms": _finite_opt(o_off.get("headline_decode_short_3trial_median_win_ms"), "o.short_off_win"),
        "decode_short_mtp_off_e2e_tok_s": round(short_off_e2e, 3) if short_off_e2e is not None else None,
        "five_domain_mtp_off_core_tok_s": _finite_opt(o_off.get("headline_5domain_greedy_mean_core_tok_s"), "o.5d_off_core"),
        "five_domain_mtp_off_e2e_tok_s": _finite_opt(o_off.get("headline_5domain_greedy_mean_e2e_tok_s"), "o.5d_off_e2e"),
        "five_domain_mtp_on_core_tok_s": _finite_opt(o_on.get("headline_5domain_greedy_mean_core_tok_s"), "o.5d_on_core"),
        "five_domain_mtp_on_e2e_tok_s": _finite_opt(o_on.get("headline_5domain_greedy_mean_e2e_tok_s"), "o.5d_on_e2e"),
        "cold_32k_prefill_tok_s": cold_32k_tps,
        "cold_64k_prefill_tok_s": cold_64k_tps,
        "concurrency_2way_e2e_tok_s": _finite_opt(o_2way.get("aggregate_e2e_tok_s"), "o.2way_e2e"),
        "max_stable_ctx_exact_fp16": int(arm_a.get("max_stable_ctx_passing_host_gates_live_desktop", 65536)),
        "temp_mean_c": _finite_opt(((o_off.get("telemetry") or {}).get("temp_c") or {}).get("mean"), "o.temp_mean"),
        "temp_mtp_on_mean_c": _finite_opt(((o_on.get("telemetry") or {}).get("temp_c") or {}).get("mean"), "o.temp_on_mean"),
        "dual_anchor_gate4_verdict": "REFERENCE_ORACLE",
        "gate4_9_mtp_verdict": "5/5 EXACT",
        "gate5_host_verdict": "PASS",
    }


def extract_wave_record_from_artifacts(wave_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build a normalized wave metrics record from direct values and/or harness artifact paths.

    Supported optional artifact paths inside `wave_spec`:
      - `bench_suite_json`: output of `--mode bench-suite --engine-type native`
      - `mtp_equiv_json`: output of `--mode mtp-equiv --engine-type native`
      - `native_parity_json`: output of `--mode native-parity --engine-type native`
      - `ctx_niah_json`: output of `--mode ctx-niah --engine-type native`
      - `mtp_shortlist_json`: output of `--mode mtp-shortlist-sweep --engine-type native`
    Explicit scalar overrides in `wave_spec` take precedence when present.
    """
    rec: dict[str, Any] = {
        "wave_id": str(wave_spec.get("wave_id", "unknown_wave")),
        "label": str(wave_spec.get("label", wave_spec.get("wave_id", "Wave"))),
        "evidence": str(wave_spec.get("evidence", "[实测]")),
        "notes": str(wave_spec.get("notes", "")),
        "decode_short_mtp_off_core_tok_s": None,
        "decode_short_mtp_off_win_ms": None,
        "decode_short_mtp_off_e2e_tok_s": None,
        "five_domain_mtp_off_core_tok_s": None,
        "five_domain_mtp_off_e2e_tok_s": None,
        "five_domain_mtp_on_core_tok_s": None,
        "five_domain_mtp_on_e2e_tok_s": None,
        "cold_32k_prefill_tok_s": None,
        "cold_64k_prefill_tok_s": None,
        "concurrency_2way_e2e_tok_s": None,
        "max_stable_ctx_exact_fp16": None,
        "niah_1m_score": None,
        "temp_mean_c": None,
        "vram_min_free_mib": None,
        "wddm_shared_peak_mib": None,
        "wddm_post_init_delta_mib": None,
        "sys_ram_min_avail_mib": None,
        "closure_max_err_pct": None,
        "dual_anchor_gate4_verdict": "PENDING",
        "gate4_9_mtp_verdict": "PENDING",
        "gate5_host_verdict": "PENDING",
    }

    def _ingest_telem(t: Mapping[str, Any] | None) -> None:
        if not t:
            return
        mem = t.get("memory_mib") or {}
        gates = t.get("gates") or {}
        if rec["temp_mean_c"] is None and (t.get("temp_c") or {}).get("mean") is not None:
            rec["temp_mean_c"] = _finite_opt(t["temp_c"]["mean"], f"{rec['wave_id']}.temp_mean")
        if mem.get("vram_min_free") is not None:
            v = _finite_opt(mem["vram_min_free"], f"{rec['wave_id']}.vram_min_free")
            rec["vram_min_free_mib"] = v if rec["vram_min_free_mib"] is None else min(rec["vram_min_free_mib"], v)
        if mem.get("wddm_shared_peak") is not None:
            w = _finite_opt(mem["wddm_shared_peak"], f"{rec['wave_id']}.wddm_peak")
            rec["wddm_shared_peak_mib"] = w if rec["wddm_shared_peak_mib"] is None else max(rec["wddm_shared_peak_mib"], w)
        if mem.get("wddm_post_init_delta_mib") is not None:
            wd = _finite_opt(mem["wddm_post_init_delta_mib"], f"{rec['wave_id']}.wddm_delta")
            rec["wddm_post_init_delta_mib"] = wd if rec["wddm_post_init_delta_mib"] is None else max(rec["wddm_post_init_delta_mib"], wd)
        if mem.get("sys_ram_min_avail") is not None:
            rm = _finite_opt(mem["sys_ram_min_avail"], f"{rec['wave_id']}.ram_avail")
            rec["sys_ram_min_avail_mib"] = rm if rec["sys_ram_min_avail_mib"] is None else min(rec["sys_ram_min_avail_mib"], rm)
        if "all_host_gates_pass" in gates:
            passed = bool(gates["all_host_gates_pass"])
            if rec["gate5_host_verdict"] == "PENDING":
                rec["gate5_host_verdict"] = "PASS" if passed else "VETO"
            elif not passed:
                rec["gate5_host_verdict"] = "VETO"

    # 1. bench_suite_json
    if wave_spec.get("bench_suite_json") and Path(wave_spec["bench_suite_json"]).is_file():
        bs = json.loads(Path(wave_spec["bench_suite_json"]).read_text(encoding="utf-8"))
        off_w = (bs.get("mtp_off") or {}).get("workloads") or {}
        ds = off_w.get("decode_short") or {}
        if ds:
            rec["decode_short_mtp_off_core_tok_s"] = _finite_opt((ds.get("tok_s_summary") or {}).get("median"), "bs.short_core")
            rec["decode_short_mtp_off_win_ms"] = _finite_opt((ds.get("win_ms_summary") or {}).get("median"), "bs.short_win")
            trials = ds.get("trials") or []
            e2es = [float(t["e2e_wall"]["e2e_decode_tok_s"]) for t in trials if t.get("e2e_wall")]
            med_e2e = _median_opt(e2es)
            if med_e2e is not None:
                rec["decode_short_mtp_off_e2e_tok_s"] = round(med_e2e, 3)
            cl_errs = [float(t["closure"]["closure_err_pct"]) for t in trials if t.get("closure")]
            if cl_errs:
                rec["closure_max_err_pct"] = round(max(cl_errs), 4)
        for k, v in off_w.items():
            if k == "cold_prefill_and_decode_32768" and isinstance(v, dict):
                rec["cold_32k_prefill_tok_s"] = _finite_opt((v.get("core_inference") or {}).get("prefill_tok_s"), "bs.cold32k")
            elif k == "cold_prefill_and_decode_65536" and isinstance(v, dict):
                rec["cold_64k_prefill_tok_s"] = _finite_opt((v.get("core_inference") or {}).get("prefill_tok_s"), "bs.cold64k")
        c2 = bs.get("concurrency_2way") or {}
        if c2.get("aggregate_e2e_tok_s") is not None:
            rec["concurrency_2way_e2e_tok_s"] = _finite_opt(c2["aggregate_e2e_tok_s"], "bs.2way")
        _ingest_telem((bs.get("mtp_off") or {}).get("telemetry"))
        _ingest_telem((bs.get("mtp_on") or {}).get("telemetry"))
        _ingest_telem(c2.get("telemetry"))

    # 2. mtp_equiv_json
    if wave_spec.get("mtp_equiv_json") and Path(wave_spec["mtp_equiv_json"]).is_file():
        me = json.loads(Path(wave_spec["mtp_equiv_json"]).read_text(encoding="utf-8"))
        eq = me.get("mtp_equivalence") or {}
        rec["five_domain_mtp_off_core_tok_s"] = _finite_opt(eq.get("mean_mtp_off_core_tok_s"), "me.off_core")
        rec["five_domain_mtp_off_e2e_tok_s"] = _finite_opt(eq.get("mean_mtp_off_e2e_tok_s"), "me.off_e2e")
        rec["five_domain_mtp_on_core_tok_s"] = _finite_opt(eq.get("mean_mtp_on_core_tok_s"), "me.on_core")
        rec["five_domain_mtp_on_e2e_tok_s"] = _finite_opt(eq.get("mean_mtp_on_e2e_tok_s"), "me.on_e2e")
        rec["gate4_9_mtp_verdict"] = (
            f"{eq.get('domains_exact_match', 0)}/{eq.get('domains_total', 5)} EXACT"
            if eq.get("passed")
            else str(eq.get("verdict", "VETO"))
        )
        _ingest_telem(me.get("mtp_off_telemetry"))
        _ingest_telem(me.get("mtp_on_telemetry"))

    # 3. mtp_shortlist_json (overrides MTP-ON with selected shortlist winner if present)
    if wave_spec.get("mtp_shortlist_json") and Path(wave_spec["mtp_shortlist_json"]).is_file():
        ms = json.loads(Path(wave_spec["mtp_shortlist_json"]).read_text(encoding="utf-8"))
        dec = ms.get("decision") or {}
        if dec.get("passed"):
            rec["five_domain_mtp_on_core_tok_s"] = _finite_opt(dec.get("selected_mean_core_tok_s"), "ms.on_core")
            rec["five_domain_mtp_on_e2e_tok_s"] = _finite_opt(dec.get("selected_mean_e2e_tok_s"), "ms.on_e2e")
            rec["gate4_9_mtp_verdict"] = f"5/5 EXACT (K={dec.get('selected_k_static')})"

    # 4. native_parity_json (Dual-Anchor Gate 4 + Gate 5)
    if wave_spec.get("native_parity_json") and Path(wave_spec["native_parity_json"]).is_file():
        np_rep = json.loads(Path(wave_spec["native_parity_json"]).read_text(encoding="utf-8"))
        da = np_rep.get("dual_anchor_gate4")
        gs = np_rep.get("gate_summary") or {}
        if da is not None:
            rec["dual_anchor_gate4_verdict"] = str(da.get("verdict", "VETO"))
        elif "all_gate4_passed" in gs:
            rec["dual_anchor_gate4_verdict"] = "PASS" if gs["all_gate4_passed"] else "VETO"
        if "all_gate5_telemetry_passed" in gs and not gs["all_gate5_telemetry_passed"]:
            rec["gate5_host_verdict"] = "VETO"
        elif rec["gate5_host_verdict"] == "PENDING" and gs.get("all_gate5_telemetry_passed"):
            rec["gate5_host_verdict"] = "PASS"
        if rec["five_domain_mtp_on_core_tok_s"] is None:
            eq2 = ((np_rep.get("mtp_gate4_9_and_greedy") or {}).get("mtp_equivalence")) or {}
            if eq2:
                rec["five_domain_mtp_off_core_tok_s"] = _finite_opt(eq2.get("mean_mtp_off_core_tok_s"), "np.off_core")
                rec["five_domain_mtp_off_e2e_tok_s"] = _finite_opt(eq2.get("mean_mtp_off_e2e_tok_s"), "np.off_e2e")
                rec["five_domain_mtp_on_core_tok_s"] = _finite_opt(eq2.get("mean_mtp_on_core_tok_s"), "np.on_core")
                rec["five_domain_mtp_on_e2e_tok_s"] = _finite_opt(eq2.get("mean_mtp_on_e2e_tok_s"), "np.on_e2e")
                rec["gate4_9_mtp_verdict"] = (
                    f"{eq2.get('domains_exact_match', 0)}/{eq2.get('domains_total', 5)} EXACT"
                    if eq2.get("passed")
                    else str(eq2.get("verdict", "VETO"))
                )
        _ingest_telem(np_rep.get("teacher_forced_bucket_telemetry"))

    # 5. ctx_niah_json (Max stable exact FP16 context + Cold-32K/64K prefill + 1M NIAH)
    if wave_spec.get("ctx_niah_json") and Path(wave_spec["ctx_niah_json"]).is_file():
        cn = json.loads(Path(wave_spec["ctx_niah_json"]).read_text(encoding="utf-8"))
        if cn.get("max_stable_ctx_passing_host_gates") is not None:
            rec["max_stable_ctx_exact_fp16"] = int(cn["max_stable_ctx_passing_host_gates"])
        for r in cn.get("records") or []:
            if r.get("status") != "OK":
                continue
            csz = int(r.get("ctx_size", 0))
            ptps = ((r.get("metrics") or {}).get("core_inference") or {}).get("prefill_tok_s")
            if csz == 32768 and ptps is not None and rec["cold_32k_prefill_tok_s"] is None:
                rec["cold_32k_prefill_tok_s"] = _finite_opt(ptps, "cn.cold32k")
            if csz == 65536 and ptps is not None and rec["cold_64k_prefill_tok_s"] is None:
                rec["cold_64k_prefill_tok_s"] = _finite_opt(ptps, "cn.cold64k")
            if csz >= 1000000 and r.get("niah_score"):
                sc = r["niah_score"]
                rec["niah_1m_score"] = f"{sc.get('hits', 0)}/{sc.get('total', 5)}"
            _ingest_telem(r.get("telemetry"))

    # Apply explicit scalar overrides from wave_spec (strict isfinite check!)
    numeric_fields = (
        "decode_short_mtp_off_core_tok_s",
        "decode_short_mtp_off_win_ms",
        "decode_short_mtp_off_e2e_tok_s",
        "five_domain_mtp_off_core_tok_s",
        "five_domain_mtp_off_e2e_tok_s",
        "five_domain_mtp_on_core_tok_s",
        "five_domain_mtp_on_e2e_tok_s",
        "cold_32k_prefill_tok_s",
        "cold_64k_prefill_tok_s",
        "concurrency_2way_e2e_tok_s",
        "temp_mean_c",
        "vram_min_free_mib",
        "wddm_shared_peak_mib",
        "wddm_post_init_delta_mib",
        "sys_ram_min_avail_mib",
        "closure_max_err_pct",
    )
    for nf in numeric_fields:
        if nf in wave_spec and wave_spec[nf] is not None:
            rec[nf] = round(_finite_opt(wave_spec[nf], f"{rec['wave_id']}.{nf}"), 4)  # type: ignore[arg-type]
    if "max_stable_ctx_exact_fp16" in wave_spec and wave_spec["max_stable_ctx_exact_fp16"] is not None:
        rec["max_stable_ctx_exact_fp16"] = int(wave_spec["max_stable_ctx_exact_fp16"])
    for sf in ("niah_1m_score", "dual_anchor_gate4_verdict", "gate4_9_mtp_verdict", "gate5_host_verdict"):
        if sf in wave_spec and wave_spec[sf] is not None:
            rec[sf] = str(wave_spec[sf])

    return rec


def generate_phase2_ablation_report(
    oracle_baseline_path: str | Path,
    wave_specs: Sequence[Mapping[str, Any]],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate finite Phase 2 wave-by-wave ablation JSON + Markdown anchored to `oracle_baseline.json`."""
    oracle = load_oracle_anchor_metrics(oracle_baseline_path)
    waves_out: list[dict[str, Any]] = []
    prev_wave: dict[str, Any] | None = None

    for spec in wave_specs:
        w = extract_wave_record_from_artifacts(spec)
        vs_oracle = {
            "decode_short_mtp_off_core_x": _ratio_opt(w["decode_short_mtp_off_core_tok_s"], oracle["decode_short_mtp_off_core_tok_s"], "r.short_off"),
            "decode_short_mtp_off_e2e_x": _ratio_opt(w["decode_short_mtp_off_e2e_tok_s"], oracle["decode_short_mtp_off_e2e_tok_s"], "r.short_e2e"),
            "five_domain_mtp_off_core_x": _ratio_opt(w["five_domain_mtp_off_core_tok_s"], oracle["five_domain_mtp_off_core_tok_s"], "r.5d_off"),
            "five_domain_mtp_on_core_x": _ratio_opt(w["five_domain_mtp_on_core_tok_s"], oracle["five_domain_mtp_on_core_tok_s"], "r.5d_on_core"),
            "five_domain_mtp_on_e2e_x": _ratio_opt(w["five_domain_mtp_on_e2e_tok_s"], oracle["five_domain_mtp_on_e2e_tok_s"], "r.5d_on_e2e"),
            "cold_32k_prefill_x": _ratio_opt(w["cold_32k_prefill_tok_s"], oracle["cold_32k_prefill_tok_s"], "r.cold32k"),
            "concurrency_2way_e2e_x": _ratio_opt(w["concurrency_2way_e2e_tok_s"], oracle["concurrency_2way_e2e_tok_s"], "r.2way"),
            "max_stable_ctx_x": _ratio_opt(
                float(w["max_stable_ctx_exact_fp16"]) if w["max_stable_ctx_exact_fp16"] is not None else None,
                float(oracle["max_stable_ctx_exact_fp16"]),
                "r.ctx",
            ),
            "temp_delta_vs_oracle_c": (
                round(abs(float(w["temp_mean_c"]) - float(oracle["temp_mean_c"])), 3)
                if (w["temp_mean_c"] is not None and oracle["temp_mean_c"] is not None)
                else None
            ),
        }

        delta_vs_prev: dict[str, Any] = {}
        if prev_wave is not None:
            delta_vs_prev = {
                "prev_wave_id": prev_wave["wave_id"],
                "decode_short_mtp_off_core_pct": _pct_delta_opt(
                    w["decode_short_mtp_off_core_tok_s"], prev_wave["decode_short_mtp_off_core_tok_s"], "d.short_off"
                ),
                "decode_short_mtp_off_win_ms_delta": (
                    round(float(w["decode_short_mtp_off_win_ms"]) - float(prev_wave["decode_short_mtp_off_win_ms"]), 3)
                    if (w["decode_short_mtp_off_win_ms"] is not None and prev_wave["decode_short_mtp_off_win_ms"] is not None)
                    else None
                ),
                "five_domain_mtp_on_e2e_pct": _pct_delta_opt(
                    w["five_domain_mtp_on_e2e_tok_s"], prev_wave["five_domain_mtp_on_e2e_tok_s"], "d.5d_on_e2e"
                ),
                "cold_32k_prefill_pct": _pct_delta_opt(
                    w["cold_32k_prefill_tok_s"], prev_wave["cold_32k_prefill_tok_s"], "d.cold32k"
                ),
                "concurrency_2way_e2e_pct": _pct_delta_opt(
                    w["concurrency_2way_e2e_tok_s"], prev_wave["concurrency_2way_e2e_tok_s"], "d.2way"
                ),
                "temp_delta_vs_prev_c": (
                    round(abs(float(w["temp_mean_c"]) - float(prev_wave["temp_mean_c"])), 3)
                    if (w["temp_mean_c"] is not None and prev_wave["temp_mean_c"] is not None)
                    else None
                ),
            }

        target_attainment = {
            "short_off_meets_75": (w["decode_short_mtp_off_core_tok_s"] or 0.0) >= PHASE2_SPEC_6_1_TARGETS["decode_short_mtp_off_core_tok_s"]
            if w["decode_short_mtp_off_core_tok_s"] is not None
            else None,
            "five_domain_on_meets_95": (w["five_domain_mtp_on_core_tok_s"] or 0.0) >= PHASE2_SPEC_6_1_TARGETS["five_domain_mtp_on_core_tok_s"]
            if w["five_domain_mtp_on_core_tok_s"] is not None
            else None,
            "cold_32k_meets_1600": (w["cold_32k_prefill_tok_s"] or 0.0) >= PHASE2_SPEC_6_1_TARGETS["cold_32k_prefill_tok_s"]
            if w["cold_32k_prefill_tok_s"] is not None
            else None,
            "ctx_meets_1m": (w["max_stable_ctx_exact_fp16"] or 0) >= int(PHASE2_SPEC_6_1_TARGETS["max_stable_ctx_exact_fp16"])
            if w["max_stable_ctx_exact_fp16"] is not None
            else None,
            "concurrency_2way_meets_125": (w["concurrency_2way_e2e_tok_s"] or 0.0) >= PHASE2_SPEC_6_1_TARGETS["concurrency_2way_e2e_tok_s"]
            if w["concurrency_2way_e2e_tok_s"] is not None
            else None,
        }

        enriched = {
            **w,
            "vs_oracle": vs_oracle,
            "delta_vs_prev_wave": delta_vs_prev,
            "target_attainment_spec_6_1": target_attainment,
        }
        waves_out.append(enriched)
        prev_wave = w

    summary = {
        "schema": "qwen4_phase2_ablation_summary_v1",
        "timestamp_utc": utc_now_iso(),
        "oracle_anchor": oracle,
        "phase2_targets_spec_6_1": PHASE2_SPEC_6_1_TARGETS,
        "wave_count": len(waves_out),
        "waves": waves_out,
    }
    md_text = format_phase2_ablation_markdown(summary)

    if output_dir is not None:
        od = Path(output_dir)
        od.mkdir(parents=True, exist_ok=True)
        atomic_write_json(od / "phase2_ablation_summary.json", summary)
        (od / "PHASE2_ABLATION_TABLE.md").write_text(md_text, encoding="utf-8")

    return summary


def format_phase2_ablation_markdown(summary: Mapping[str, Any]) -> str:
    """Render clean Markdown Phase 2 wave-by-wave ablation table anchored to llama.cpp b13171."""
    o = summary["oracle_anchor"]
    waves = summary.get("waves") or []

    def _f(v: Any, fmt: str = ".2f", suffix: str = "") -> str:
        if v is None:
            return "—"
        return f"{float(v):{fmt}}{suffix}"

    def _ctx(v: Any) -> str:
        if v is None:
            return "—"
        iv = int(v)
        if iv >= 1000000:
            return f"{iv // 1000}K (1M)" if iv == 1048576 else "1M"
        if iv >= 1024 and iv % 1024 == 0:
            return f"{iv // 1024}K"
        return str(iv)

    lines: list[str] = [
        "# Qwen4-35B-A3B Phase 2 Wave-by-Wave Ablation Table (`RTX 4060 8 GiB WDDM`)",
        "",
        f"- **Generated (UTC)**: `{summary.get('timestamp_utc', 'n/a')}`",
        f"- **Sealed Phase 0 Anchor**: `llama.cpp {o.get('oracle_release', 'b13171')}` (`{o.get('oracle_baseline_path', '')}`)",
        "- **Evidence Discipline**: All speed/telemetry figures carry explicit `[实测]` / `[折算]` provenance; dual-metric Core + E2E + `win_ms` reported together.",
        "",
        "## 1. Speed & Context Scaling vs Phase 0 Oracle (`llama.cpp b13171`)",
        "",
        "| Wave / Engine | Tag | Short Decode MTP-OFF Core / E2E (`win_ms`, vs Oracle, `Δprev`) | 5-Dom MTP-ON Core / E2E (vs Oracle, `Δprev`) | Cold-32K Prefill `tok/s` (vs Oracle) | 2-Way E2E `tok/s` (vs Oracle) | Max Exact-FP16 Ctx |",
        "|---|---|---|---|---:|---:|---:|",
        (
            f"| **{o['label']}** | `{o['evidence']}` | "
            f"{_f(o['decode_short_mtp_off_core_tok_s'])} / {_f(o['decode_short_mtp_off_e2e_tok_s'])} (`{_f(o['decode_short_mtp_off_win_ms'], '.2f', ' ms')}`, `1.00×`) | "
            f"{_f(o['five_domain_mtp_on_core_tok_s'])} / {_f(o['five_domain_mtp_on_e2e_tok_s'])} (`1.00×`) | "
            f"{_f(o['cold_32k_prefill_tok_s'], '.1f')} (`1.00×`) | "
            f"{_f(o['concurrency_2way_e2e_tok_s'])} (`1.00×`) | "
            f"{_ctx(o['max_stable_ctx_exact_fp16'])} |"
        ),
    ]

    for w in waves:
        vo = w.get("vs_oracle") or {}
        dp = w.get("delta_vs_prev_wave") or {}
        short_x = f"{vo['decode_short_mtp_off_core_x']:.2f}×" if vo.get("decode_short_mtp_off_core_x") else "—"
        short_dp = f", {dp['decode_short_mtp_off_core_pct']:+.1f}%" if dp.get("decode_short_mtp_off_core_pct") is not None else ""
        on_x = f"{vo['five_domain_mtp_on_e2e_x']:.2f}×" if vo.get("five_domain_mtp_on_e2e_x") else "—"
        on_dp = f", {dp['five_domain_mtp_on_e2e_pct']:+.1f}%" if dp.get("five_domain_mtp_on_e2e_pct") is not None else ""
        c32_x = f" (`{vo['cold_32k_prefill_x']:.2f}×`)" if vo.get("cold_32k_prefill_x") else ""
        c2_x = f" (`{vo['concurrency_2way_e2e_x']:.2f}×`)" if vo.get("concurrency_2way_e2e_x") else ""
        lines.append(
            f"| **{w['label']}** | `{w['evidence']}` | "
            f"{_f(w['decode_short_mtp_off_core_tok_s'])} / {_f(w['decode_short_mtp_off_e2e_tok_s'])} (`{_f(w['decode_short_mtp_off_win_ms'], '.2f', ' ms')}`, `{short_x}{short_dp}`) | "
            f"{_f(w['five_domain_mtp_on_core_tok_s'])} / {_f(w['five_domain_mtp_on_e2e_tok_s'])} (`{on_x}{on_dp}`) | "
            f"{_f(w['cold_32k_prefill_tok_s'], '.1f')}{c32_x} | "
            f"{_f(w['concurrency_2way_e2e_tok_s'])}{c2_x} | "
            f"{_ctx(w['max_stable_ctx_exact_fp16'])} |"
        )

    tgt = summary.get("phase2_targets_spec_6_1") or PHASE2_SPEC_6_1_TARGETS
    lines.append(
        f"| *Phase 2 §6.1 Target* | `[折算]` | "
        f"`>= {tgt['decode_short_mtp_off_core_tok_s']:.0f}` core | "
        f"`>= {tgt['five_domain_mtp_on_core_tok_s']:.0f}` core | "
        f"`>= {tgt['cold_32k_prefill_tok_s']:.0f}` | "
        f"`>= {tgt['concurrency_2way_e2e_tok_s']:.0f}` | `1M` |"
    )

    lines.extend(
        [
            "",
            "## 2. Thermal, Dual WDDM Gate 5 & Dual-Anchor Gate 4 Audit Matrix",
            "",
            "| Wave | `T_mean` (`|ΔT|` vs Oracle) | VRAM min free (MiB) | WDDM peak / post-init `Δ` (MiB) | RAM min avail (MiB) | Dual-Anchor Gate 4 | Gate 4.9 MTP | Gate 5 Host |",
            "|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for w in waves:
        vo = w.get("vs_oracle") or {}
        dt_s = f" (`{vo['temp_delta_vs_oracle_c']:.2f}°C`)" if vo.get("temp_delta_vs_oracle_c") is not None else ""
        wddm_s = (
            f"{_f(w['wddm_shared_peak_mib'], '.1f')} / +{_f(w['wddm_post_init_delta_mib'], '.1f')}"
            if (w.get("wddm_shared_peak_mib") is not None or w.get("wddm_post_init_delta_mib") is not None)
            else "—"
        )
        lines.append(
            f"| `{w['wave_id']}` | {_f(w['temp_mean_c'], '.2f', '°C')}{dt_s} | "
            f"{_f(w['vram_min_free_mib'], '.1f')} | {wddm_s} | {_f(w['sys_ram_min_avail_mib'], '.1f')} | "
            f"**{w['dual_anchor_gate4_verdict']}** | **{w['gate4_9_mtp_verdict']}** | **{w['gate5_host_verdict']}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_ablation_table_mode(args: Any) -> dict[str, Any]:
    """CLI handler for `--mode ablation-table`: reads wave manifest JSON and writes summary + Markdown."""
    manifest_path = Path(args.ablation_manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing ablation manifest JSON: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    wave_specs = raw["waves"] if isinstance(raw, dict) and "waves" in raw else raw
    if not isinstance(wave_specs, list) or not wave_specs:
        raise ValueError("Ablation manifest must be a non-empty list of waves or {'waves': [...]}")
    oracle_path = args.oracle_baseline_json or (raw.get("oracle_baseline_json") if isinstance(raw, dict) else None)
    if not oracle_path or not Path(oracle_path).is_file():
        raise FileNotFoundError(f"Missing --oracle-baseline-json for ablation table: {oracle_path!r}")
    return generate_phase2_ablation_report(
        oracle_baseline_path=oracle_path,
        wave_specs=wave_specs,
        output_dir=args.output_dir,
    )
