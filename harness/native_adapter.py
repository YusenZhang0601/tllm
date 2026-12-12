"""Native Engine (`qwen4-native.exe`) Adapter, Gate 4/5 Evaluators & Oracle Diff Builder.

Implements Red-Team PHASE0_AUDIT.md §3 Phase 1/2 Mandatory Guardrails:
1. Guardrail #1 (Gate 4.9): Same-backend 5/5 100.00% bit-exact MTP-OFF vs MTP-ON greedy check.
2. Guardrail #2 (Gate 4.7): Unified NIAH output budget n_predict >= 512 (headroom >= 640).
3. Guardrail #3 (Gate 5): Strict WDDM PDH ceiling `wddm_shared_peak <= pinned_bytes + 64 MiB`
   for native engine (FORBIDS inheriting llama.cpp's 102/264 MiB subtraction baseline!).
4. Guardrail #4 (Gate 4): Zero unconditional Tier A exemptions — every backend/TC/short-vocab
   path runs the full Gate 4 logits, 11-layer .q4dump, N-gram canary, 5-domain greedy,
   and bucketed Top-64 KL/PPL suite against sealed golden oracle dumps.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .nvml_telemetry import check_thermal_band, resolve_wddm_baseline_mib
from .oracle_checker import (
    DEFAULT_BUCKETS,
    TIER_A_THRESHOLDS,
    compare_full_vocab_logits,
    compare_greedy_sequences,
    compare_tensors,
    compare_topk_logprobs_with_tail,
    read_f32_bin,
    read_q4dump,
)
from .provenance import assert_scalar_finite

# Exact 11 probe tags sealed in golden/logits/run_a1_with_ngram/
NATIVE_PROBE_LAYERS: tuple[str, ...] = (
    "model.input_embed",
    "ple_embd",
    "ple_conv_out-1",
    "l_last-0",
    "l_last-1",
    "l_last-3",
    "l_last-19",
    "l_last-39",
    "h_nextn",
    "result_norm",
    "result_output",
)

# Red-Team Phase 0 Audit Guardrail #2 mandatory minimum NIAH output budget
MIN_NIAH_N_PREDICT: int = 512
DEFAULT_NIAH_ANSWER_HEADROOM: int = 640


def parse_native_pinned_bytes(
    metrics_text: str = "",
    log_text: str = "",
) -> tuple[int, str]:
    """Extract exact runtime-reported CUDA pinned host memory (bytes) for qwen4-native.exe.

    Priority:
      1) Prometheus `/metrics`: `qwen4_pinned_bytes`, `qwen4_cuda_pinned_bytes`,
         or `qwen4_host_pinned_bytes`.
      2) Startup stderr log: `pinned_bytes=<int>` or `pinned=<float> MiB`.
      3) Fallback: strictly `0` bytes (`native_zero_baseline`) — NEVER 102/264 MiB!
    """
    if metrics_text:
        m = re.search(
            r"^(?:qwen4_pinned_host_bytes|qwen4_pinned_bytes|qwen4_cuda_pinned_bytes|qwen4_host_pinned_bytes)\s+([0-9]+(?:\.[0-9]+)?)\s*$",
            metrics_text,
            re.MULTILINE,
        )
        if m:
            val = int(round(float(m.group(1))))
            if val < 0:
                raise ValueError(f"GATE_VETO_PINNED_BYTES: negative metric value {val}")
            return val, "native_reported_pinned_bytes"

    if log_text:
        m_b = re.search(r"\bpinned_bytes\s*=\s*([0-9]+)\b", log_text, re.I)
        if m_b:
            return int(m_b.group(1)), "native_reported_pinned_bytes"
        m_mib = re.search(r"\bpinned(?:_host)?\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB\b", log_text, re.I)
        if m_mib:
            mib = assert_scalar_finite(float(m_mib.group(1)), "native_log_pinned_mib")
            if mib < 0.0:
                raise ValueError(f"GATE_VETO_PINNED_BYTES: negative log pinned MiB {mib}")
            return int(round(mib * 1024.0 * 1024.0)), "native_reported_pinned_bytes"

    return 0, "native_zero_baseline"


def verify_native_health_payload(
    health: Mapping[str, Any],
    require_ple: bool = True,
    allow_cpu_only: bool = False,
) -> dict[str, Any]:
    """Verify qwen4-native.exe GET /health JSON against silent CPU/PLE bypass."""
    if health.get("status") != "ok":
        raise RuntimeError(f"GATE_VETO_HEALTH: native /health returned {health!r}")
    cuda_ready = bool(health.get("cuda_ready", False))
    gpu_layers = int(health.get("gpu_layers", 0))
    ple_loaded = bool(health.get("ple_loaded", False))
    hot_experts = int(health.get("hot_experts", 0))

    if not allow_cpu_only and (not cuda_ready or gpu_layers <= 0):
        raise RuntimeError(
            f"GATE_VETO_SILENT_CPU_FALLBACK: native /health reports cuda_ready={cuda_ready}, "
            f"gpu_layers={gpu_layers}!"
        )
    if require_ple and not ple_loaded:
        raise RuntimeError(
            "GATE_VETO_MISSING_PLE: native /health reports ple_loaded=false when PLE is required!"
        )
    return {
        "has_cuda_device": cuda_ready,
        "layers_offloaded_gpu": gpu_layers,
        "hot_experts_loaded": hot_experts,
        "has_ple_log": ple_loaded,
    }


def build_native_cli_cmd(
    native_exe: str | Path,
    model_path: str | Path,
    ngram_path: str | Path | None,
    ctx_size: int = 4096,
    threads: int = 14,
    gpu_budget_mib: int = 5600,
    ram_budget_mib: int = 13500,
    ngram_cache_mib: int = 512,
    enable_mtp: bool = False,
    mtp_draft_max: int = 2,
    mtp_shortlist_k: int | None = None,
    prefill_tc: str | None = None,
    cpu_vnni: bool = False,
    kv_nvme_path: str | Path | None = None,
    prompt: str | None = None,
    prompt_file: str | Path | None = None,
    tokens_file: str | Path | None = None,
    max_tokens: int = 0,
    temperature: float = 0.0,
    seed: int = 20261211,
    n_probs: int = 0,
    dump_logits_path: str | Path | None = None,
    dump_layers: Sequence[str] = (),
    dump_layer_dir: str | Path | None = None,
    timing_json_path: str | Path | None = None,
    ngram_canary_spec: str | None = None,
    allow_no_ple_counterfactual: bool = False,
    cpu_only: bool = False,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct single-shot CLI command for `qwen4-native.exe`."""
    cmd: list[str] = [
        str(native_exe),
        "--model", str(model_path),
        "--ctx", str(ctx_size),
        "--threads", str(threads),
        "--gpu-budget-mib", str(gpu_budget_mib),
        "--ram-budget-mib", str(ram_budget_mib),
        "--ngram-cache-mib", str(ngram_cache_mib),
        "--mtp", "on" if enable_mtp else "off",
        "--mtp-draft-max", str(mtp_draft_max),
        "--max-tokens", str(max_tokens),
        "--temp", f"{float(temperature):.6f}",
        "--seed", str(seed),
    ]
    if ngram_path is not None and str(ngram_path):
        cmd.extend(["--ple", str(ngram_path)])
    elif allow_no_ple_counterfactual:
        cmd.append("--allow-no-ple-counterfactual")
    if kv_nvme_path is not None and str(kv_nvme_path):
        cmd.extend(["--kv-nvme", str(kv_nvme_path)])
    if mtp_shortlist_k is not None:
        if int(mtp_shortlist_k) <= 0:
            raise ValueError(f"mtp_shortlist_k must be > 0, got {mtp_shortlist_k}")
        cmd.extend(["--mtp-shortlist-k", str(int(mtp_shortlist_k))])
    if prefill_tc is not None:
        tc_val = str(prefill_tc).strip().lower()
        if tc_val not in ("fp32", "bf16"):
            raise ValueError(f"prefill_tc must be 'fp32' or 'bf16', got {prefill_tc!r}")
        cmd.extend(["--prefill-tc", tc_val])
    if cpu_vnni:
        cmd.append("--cpu-vnni")
    if tokens_file is not None:
        cmd.extend(["--tokens-file", str(tokens_file)])
    elif prompt_file is not None:
        cmd.extend(["--prompt-file", str(prompt_file)])
    elif prompt is not None:
        cmd.extend(["--prompt", str(prompt)])
    if n_probs > 0:
        cmd.extend(["--n-probs", str(n_probs)])
    if dump_logits_path is not None:
        cmd.extend(["--dump-logits", str(dump_logits_path)])
    if dump_layers:
        cmd.extend(["--dump-layer", ",".join(dump_layers)])
    if dump_layer_dir is not None:
        cmd.extend(["--dump-layer-dir", str(dump_layer_dir)])
    if timing_json_path is not None:
        cmd.extend(["--timing-json", str(timing_json_path)])
    if ngram_canary_spec:
        cmd.extend(["--ngram-canary", str(ngram_canary_spec)])
    if cpu_only:
        cmd.append("--cpu-only")
    cmd.extend(extra_args)
    return cmd


def build_native_server_cmd(
    native_exe: str | Path,
    model_path: str | Path,
    ngram_path: str | Path,
    port: int,
    ctx_size: int = 8192,
    threads: int = 14,
    gpu_budget_mib: int = 5600,
    ram_budget_mib: int = 13500,
    ngram_cache_mib: int = 512,
    enable_mtp: bool = False,
    mtp_draft_max: int = 2,
    mtp_shortlist_k: int | None = None,
    prefill_tc: str | None = None,
    cpu_vnni: bool = False,
    kv_nvme_path: str | Path | None = None,
    host: str = "127.0.0.1",
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct HTTP/1.1 + SSE server command for `qwen4-native.exe --server`."""
    cmd: list[str] = [
        str(native_exe),
        "--model", str(model_path),
        "--ple", str(ngram_path),
        "--ctx", str(ctx_size),
        "--threads", str(threads),
        "--gpu-budget-mib", str(gpu_budget_mib),
        "--ram-budget-mib", str(ram_budget_mib),
        "--ngram-cache-mib", str(ngram_cache_mib),
        "--mtp", "on" if enable_mtp else "off",
        "--mtp-draft-max", str(mtp_draft_max),
        "--server",
        "--host", str(host),
        "--port", str(port),
    ]
    if kv_nvme_path is not None and str(kv_nvme_path):
        cmd.extend(["--kv-nvme", str(kv_nvme_path)])
    if mtp_shortlist_k is not None:
        if int(mtp_shortlist_k) <= 0:
            raise ValueError(f"mtp_shortlist_k must be > 0, got {mtp_shortlist_k}")
        cmd.extend(["--mtp-shortlist-k", str(int(mtp_shortlist_k))])
    if prefill_tc is not None:
        tc_val = str(prefill_tc).strip().lower()
        if tc_val not in ("fp32", "bf16"):
            raise ValueError(f"prefill_tc must be 'fp32' or 'bf16', got {prefill_tc!r}")
        cmd.extend(["--prefill-tc", tc_val])
    if cpu_vnni:
        cmd.append("--cpu-vnni")
    cmd.extend(extra_args)
    return cmd


def _find_native_step_files(ndir: Path, tag: str) -> list[tuple[int, Path]]:
    """Find `step<int>_<tag>.f32.bin` files sorted by integer step index (never lexicographic)."""
    pat = re.compile(rf"^step(\d+)_{re.escape(tag)}\.f32\.bin$")
    found: list[tuple[int, Path]] = []
    if ndir.is_dir():
        for p in ndir.iterdir():
            if not p.is_file():
                continue
            m = pat.match(p.name)
            if m:
                found.append((int(m.group(1)), p))
    found.sort(key=lambda kv: kv[0])
    return found


def compare_native_layer_dumps_against_golden(
    golden_run_dir: str | Path,
    native_layer_dir: str | Path,
    n_prompt_tokens: int,
    tier: str = "strict_fp32",
    tags: Sequence[str] = NATIVE_PROBE_LAYERS,
) -> dict[str, Any]:
    """Compare qwen4-native `step<k>_<tag>.f32.bin` dumps vs golden `layer_<tag>.q4dump`.

    Handles both 2D (`[ne0, T]`) and 3D HC (`[2048, 4, T]` / `[2048, 4, 1]`) GGML shapes:
    - Trims trailing singleton `1`s to form `eff_shape`.
    - When `n_prompt_tokens > 1` and `len(eff_shape) >= 2` and `eff_shape[-1] == n_prompt_tokens`,
      `step_elems = prod(eff_shape[:-1])` and `n_rows = n_prompt_tokens` (e.g. `2048*4 = 8192`).
    - Otherwise treats the golden tensor as single-step (`step_elems = len(ref_vals)`, `n_rows = 1`).
    """
    if tier not in TIER_A_THRESHOLDS:
        raise ValueError(f"Unknown tier {tier!r}")
    th = TIER_A_THRESHOLDS[tier]
    gdir = Path(golden_run_dir)
    ndir = Path(native_layer_dir)
    last_step = max(0, int(n_prompt_tokens) - 1)

    per_layer: dict[str, Any] = {}
    violations: list[str] = []

    for tag in tags:
        gpath = gdir / f"layer_{tag}.q4dump"
        if not gpath.is_file():
            violations.append(f"missing golden q4dump: {gpath.name}")
            per_layer[tag] = {"passed": False, "error": f"missing golden {gpath}"}
            continue
        gd = read_q4dump(gpath)
        ref_vals = gd["values"]
        shape = [int(d) for d in gd["shape"]]

        # Trim trailing 1s to handle both 2D [2048, T] and 3D HC [2048, 4, T] / [2048, 4, 1]
        eff_shape = list(shape)
        while len(eff_shape) > 1 and eff_shape[-1] == 1:
            eff_shape.pop()

        # Native engine dumps step<int>_<tag>.f32.bin; sort strictly by parsed integer step!
        last_native_path = ndir / f"step{last_step}_{tag}.f32.bin"
        step_map: dict[int, Path] = {}
        for s_idx, sp in _find_native_step_files(ndir, tag):
            step_map[s_idx] = sp
        if not last_native_path.is_file():
            if not step_map:
                violations.append(f"missing native dump for {tag} in {ndir}")
                per_layer[tag] = {"passed": False, "error": f"missing step*_{tag}.f32.bin"}
                continue
            last_native_path = step_map[max(step_map.keys())]

        cand_last = read_f32_bin(last_native_path)

        if (
            n_prompt_tokens > 1
            and not (len(shape) == 3 and shape[2] == 1)
            and len(eff_shape) >= 2
            and eff_shape[-1] == n_prompt_tokens
            and not (len(eff_shape) == 2 and len(ref_vals) == len(cand_last))
        ):
            step_elems = math.prod(eff_shape[:-1])
            n_rows = n_prompt_tokens
        else:
            step_elems = len(ref_vals)
            n_rows = 1

        if len(cand_last) != step_elems:
            violations.append(
                f"{tag}: step_elems mismatch golden={step_elems} (shape={shape}) vs native={len(cand_last)}"
            )
            per_layer[tag] = {
                "passed": False,
                "error": f"length mismatch golden step_elems={step_elems} vs native={len(cand_last)}",
            }
            continue

        # Slice final step of golden if multi-token tensor
        ref_last = ref_vals[-step_elems:] if n_rows > 1 else ref_vals
        cmp_last = compare_tensors(ref_last, cand_last, name=f"layer:{tag}:last")

        # If multi-token golden and all native step files exist, also compare full sequence!
        full_seq_cmp: dict[str, float] | None = None
        if n_rows == n_prompt_tokens and n_rows > 1:
            if all(k in step_map for k in range(n_prompt_tokens)):
                cand_all: list[float] = []
                for k in range(n_prompt_tokens):
                    cand_all.extend(read_f32_bin(step_map[k]))
                if len(cand_all) == len(ref_vals):
                    full_seq_cmp = compare_tensors(ref_vals, cand_all, name=f"layer:{tag}:full")

        # For result_output (full-vocab logits), apply logits thresholds; otherwise layer thresholds
        if tag == "result_output":
            layer_ok = (
                cmp_last["rmse"] <= th["logits_rmse_mean_max"]
                and cmp_last["cosine_similarity"] >= th["logits_cos_mean_min"]
            )
            if not layer_ok:
                violations.append(
                    f"{tag}: rmse={cmp_last['rmse']:.6e} (> {th['logits_rmse_mean_max']}) or "
                    f"cos={cmp_last['cosine_similarity']:.6f} (< {th['logits_cos_mean_min']})"
                )
        else:
            eval_cmp = full_seq_cmp if full_seq_cmp is not None else cmp_last
            layer_ok = (
                eval_cmp["rel_rmse"] <= th["layer_rel_rmse"]
                and eval_cmp["cosine_similarity"] >= th["layer_cos_sim_min"]
            )
            if not layer_ok:
                violations.append(
                    f"{tag}: rel_rmse={eval_cmp['rel_rmse']:.6e} (> {th['layer_rel_rmse']}) or "
                    f"cos={eval_cmp['cosine_similarity']:.6f} (< {th['layer_cos_sim_min']})"
                )

        per_layer[tag] = {
            "golden_shape": shape,
            "native_file": last_native_path.name,
            "last_token_metrics": cmp_last,
            "full_sequence_metrics": full_seq_cmp,
            "passed": layer_ok,
        }

    return {
        "tier": tier,
        "layers_checked": len(tags),
        "layers_passed": sum(1 for v in per_layer.values() if v.get("passed")),
        "per_layer": per_layer,
        "violations": violations,
        "passed": len(violations) == 0,
        "verdict": "PASS" if not violations else "VETO_LAYER_PARITY",
    }


def evaluate_same_backend_mtp_equivalence(
    mtp_off_runs: Sequence[Mapping[str, Any]],
    mtp_on_runs: Sequence[Mapping[str, Any]],
    mtp_off_telem: Mapping[str, Any] | None = None,
    mtp_on_telem: Mapping[str, Any] | None = None,
    min_required_domains: int = 5,
) -> dict[str, Any]:
    """Enforce Red-Team Guardrail #1 (Gate 4.9): 5/5 100.00% bit-exact same-backend MTP parity.

    Zero tolerance for divergence (`require_exact=True`) across all 5 domains, plus checks
    same-thermal-band (`|dT| <= 5.0 C`) and aggregates dual-metric MTP-ON vs MTP-OFF speedups.
    """
    violations: list[str] = []
    if len(mtp_off_runs) != len(mtp_on_runs):
        violations.append(f"domain count mismatch: off={len(mtp_off_runs)} vs on={len(mtp_on_runs)}")
    if len(mtp_off_runs) < min_required_domains:
        violations.append(f"expected >= {min_required_domains} domains, got {len(mtp_off_runs)}")

    per_domain: list[dict[str, Any]] = []
    off_core_list: list[float] = []
    on_core_list: list[float] = []
    off_e2e_list: list[float] = []
    on_e2e_list: list[float] = []
    acc_rates: list[float] = []

    for r_off, r_on in zip(mtp_off_runs, mtp_on_runs):
        did = str(r_off.get("id", "unknown"))
        if did != str(r_on.get("id", "")):
            violations.append(f"domain id order mismatch: {did} vs {r_on.get('id')}")
        tok_off = [int(t) for t in r_off.get("output_tokens", [])]
        tok_on = [int(t) for t in r_on.get("output_tokens", [])]
        if not tok_off or not tok_on:
            violations.append(f"{did}: empty output_tokens (off={len(tok_off)}, on={len(tok_on)})")
            per_domain.append({"id": did, "passed": False, "verdict": "VETO_EMPTY_TOKENS"})
            continue

        cmp_res = compare_greedy_sequences(tok_off, tok_on, require_exact=True)
        if not cmp_res["passed"]:
            violations.append(
                f"{did}: Gate 4.9 same-backend MTP diverged at token {cmp_res['first_divergence_pos']}"
            )

        m_off = r_off.get("metrics") or {}
        m_on = r_on.get("metrics") or {}
        ci_off = m_off.get("core_inference") or {}
        ci_on = m_on.get("core_inference") or {}
        ew_off = m_off.get("e2e_wall") or {}
        ew_on = m_on.get("e2e_wall") or {}
        tk_on = m_on.get("tokens") or {}

        c_off = float(ci_off.get("decode_tok_s", 0.0))
        c_on = float(ci_on.get("decode_tok_s", 0.0))
        e_off = float(ew_off.get("e2e_decode_tok_s", 0.0))
        e_on = float(ew_on.get("e2e_decode_tok_s", 0.0))
        acc = float(tk_on.get("mtp_accept_rate", 0.0))
        if c_off > 0 and c_on > 0:
            off_core_list.append(c_off)
            on_core_list.append(c_on)
        if e_off > 0 and e_on > 0:
            off_e2e_list.append(e_off)
            on_e2e_list.append(e_on)
        acc_rates.append(acc)

        per_domain.append(
            {
                "id": did,
                **cmp_res,
                "mtp_off_core_tok_s": round(c_off, 3),
                "mtp_on_core_tok_s": round(c_on, 3),
                "mtp_off_e2e_tok_s": round(e_off, 3),
                "mtp_on_e2e_tok_s": round(e_on, 3),
                "mtp_off_win_ms": ci_off.get("decode_win_ms"),
                "mtp_on_win_ms": ci_on.get("decode_win_ms"),
                "mtp_accept_rate": round(acc, 6),
                "mtp_mean_accept_len": tk_on.get("mtp_mean_accept_len"),
            }
        )

    thermal_band: dict[str, Any] | None = None
    if mtp_off_telem is not None and mtp_on_telem is not None:
        thermal_band = check_thermal_band(mtp_off_telem, mtp_on_telem)
        if not thermal_band["passed"]:
            violations.append(
                f"thermal band fail: |dT|={thermal_band['delta_mean_c']} C "
                f"(thr_off={thermal_band['thermal_throttle_a']}, thr_on={thermal_band['thermal_throttle_b']})"
            )

    mean_off_core = sum(off_core_list) / len(off_core_list) if off_core_list else 0.0
    mean_on_core = sum(on_core_list) / len(on_core_list) if on_core_list else 0.0
    mean_off_e2e = sum(off_e2e_list) / len(off_e2e_list) if off_e2e_list else 0.0
    mean_on_e2e = sum(on_e2e_list) / len(on_e2e_list) if on_e2e_list else 0.0
    mean_acc = sum(acc_rates) / len(acc_rates) if acc_rates else 0.0

    exact_count = sum(1 for d in per_domain if d.get("exact_match"))
    return {
        "gate": "Gate 4.9 (Same-Backend MTP-ON vs MTP-OFF Lossless Equivalence)",
        "domains_total": len(per_domain),
        "domains_exact_match": exact_count,
        "all_exact_match": exact_count == len(per_domain) and len(per_domain) >= min_required_domains,
        "mean_mtp_off_core_tok_s": round(mean_off_core, 3),
        "mean_mtp_on_core_tok_s": round(mean_on_core, 3),
        "core_speedup_ratio": round(mean_on_core / mean_off_core, 4) if mean_off_core > 0 else 0.0,
        "mean_mtp_off_e2e_tok_s": round(mean_off_e2e, 3),
        "mean_mtp_on_e2e_tok_s": round(mean_on_e2e, 3),
        "e2e_speedup_ratio": round(mean_on_e2e / mean_off_e2e, 4) if mean_off_e2e > 0 else 0.0,
        "mean_mtp_accept_rate": round(mean_acc, 6),
        "thermal_band": thermal_band,
        "per_domain": per_domain,
        "violations": violations,
        "passed": len(violations) == 0,
        "verdict": "PASS" if not violations else "VETO_GATE4_9_MTP_DIVERGENCE",
    }


def build_speed_comparison_vs_oracle(
    native_bench: Mapping[str, Any],
    oracle_baseline_path: str | Path,
) -> dict[str, Any]:
    """Build dual-metric (win_ms + core tok/s + E2E tok/s) speedup table vs sealed oracle_baseline.json."""
    op = Path(oracle_baseline_path)
    oracle = json.loads(op.read_text(encoding="utf-8"))
    champs = oracle.get("champion_configs_zero_loss", {})
    o_off = champs.get("mtp_off_champion", {})
    o_on = champs.get("mtp_on_champion", {})
    o_bench = oracle.get("benchmark_suite_5_workloads", {})
    o_2way = o_bench.get("concurrency_2way", {})
    o_ctx = oracle.get("max_context_and_niah", {}).get("arm_a_zero_loss_f16_kv", {})

    def _ratio(num: float | None, den: float | None) -> float | None:
        if num is None or den is None or den <= 0.0:
            return None
        r = float(num) / float(den)
        return round(assert_scalar_finite(r, "speedup_ratio"), 4)

    rows: dict[str, Any] = {}

    # 1. Single-stream short-context decode (MTP-OFF)
    n_off_short = (((native_bench.get("mtp_off") or {}).get("workloads") or {}).get("decode_short") or {})
    if n_off_short:
        n_tok_s = (n_off_short.get("tok_s_summary") or {}).get("median")
        n_win_ms = (n_off_short.get("win_ms_summary") or {}).get("median")
        n_trials = n_off_short.get("trials") or []
        n_e2e = sorted(t["e2e_wall"]["e2e_decode_tok_s"] for t in n_trials)[len(n_trials) // 2] if n_trials else None
        o_off_trials = (((o_bench.get("mtp_off_workloads") or {}).get("decode_short") or {}).get("trials") or [])
        o_e2e = sorted(t["e2e_wall"]["e2e_decode_tok_s"] for t in o_off_trials)[len(o_off_trials) // 2] if o_off_trials else None
        rows["decode_short_mtp_off"] = {
            "oracle_core_tok_s": o_off.get("headline_decode_short_3trial_median_core_tok_s"),
            "native_core_tok_s": n_tok_s,
            "core_speedup_x": _ratio(n_tok_s, o_off.get("headline_decode_short_3trial_median_core_tok_s")),
            "oracle_win_ms": o_off.get("headline_decode_short_3trial_median_win_ms"),
            "native_win_ms": n_win_ms,
            "win_ms_speedup_x": _ratio(o_off.get("headline_decode_short_3trial_median_win_ms"), n_win_ms),
            "oracle_e2e_tok_s": o_e2e,
            "native_e2e_tok_s": n_e2e,
            "e2e_speedup_x": _ratio(n_e2e, o_e2e),
        }

    # 2. Single-stream short-context decode (MTP-ON)
    n_on_short = (((native_bench.get("mtp_on") or {}).get("workloads") or {}).get("decode_short") or {})
    if n_on_short:
        n_tok_s = (n_on_short.get("tok_s_summary") or {}).get("median")
        n_win_ms = (n_on_short.get("win_ms_summary") or {}).get("median")
        n_trials = n_on_short.get("trials") or []
        n_e2e = sorted(t["e2e_wall"]["e2e_decode_tok_s"] for t in n_trials)[len(n_trials) // 2] if n_trials else None
        o_on_trials = (((o_bench.get("mtp_on_workloads") or {}).get("decode_short") or {}).get("trials") or [])
        o_e2e = sorted(t["e2e_wall"]["e2e_decode_tok_s"] for t in o_on_trials)[len(o_on_trials) // 2] if o_on_trials else None
        rows["decode_short_mtp_on"] = {
            "oracle_core_tok_s": o_on.get("headline_decode_short_3trial_median_core_tok_s"),
            "native_core_tok_s": n_tok_s,
            "core_speedup_x": _ratio(n_tok_s, o_on.get("headline_decode_short_3trial_median_core_tok_s")),
            "oracle_win_ms": o_on.get("headline_decode_short_3trial_median_win_ms"),
            "native_win_ms": n_win_ms,
            "win_ms_speedup_x": _ratio(o_on.get("headline_decode_short_3trial_median_win_ms"), n_win_ms),
            "oracle_e2e_tok_s": o_e2e,
            "native_e2e_tok_s": n_e2e,
            "e2e_speedup_x": _ratio(n_e2e, o_e2e),
        }

    # 3. 5-Domain Greedy Mean (MTP-OFF & MTP-ON)
    n_mtp_eq = native_bench.get("mtp_equivalence") or {}
    if n_mtp_eq:
        rows["five_domain_greedy_mtp_off"] = {
            "oracle_core_tok_s": o_off.get("headline_5domain_greedy_mean_core_tok_s"),
            "native_core_tok_s": n_mtp_eq.get("mean_mtp_off_core_tok_s"),
            "core_speedup_x": _ratio(n_mtp_eq.get("mean_mtp_off_core_tok_s"), o_off.get("headline_5domain_greedy_mean_core_tok_s")),
            "oracle_e2e_tok_s": o_off.get("headline_5domain_greedy_mean_e2e_tok_s"),
            "native_e2e_tok_s": n_mtp_eq.get("mean_mtp_off_e2e_tok_s"),
            "e2e_speedup_x": _ratio(n_mtp_eq.get("mean_mtp_off_e2e_tok_s"), o_off.get("headline_5domain_greedy_mean_e2e_tok_s")),
        }
        rows["five_domain_greedy_mtp_on"] = {
            "oracle_core_tok_s": o_on.get("headline_5domain_greedy_mean_core_tok_s"),
            "native_core_tok_s": n_mtp_eq.get("mean_mtp_on_core_tok_s"),
            "core_speedup_x": _ratio(n_mtp_eq.get("mean_mtp_on_core_tok_s"), o_on.get("headline_5domain_greedy_mean_core_tok_s")),
            "oracle_e2e_tok_s": o_on.get("headline_5domain_greedy_mean_e2e_tok_s"),
            "native_e2e_tok_s": n_mtp_eq.get("mean_mtp_on_e2e_tok_s"),
            "e2e_speedup_x": _ratio(n_mtp_eq.get("mean_mtp_on_e2e_tok_s"), o_on.get("headline_5domain_greedy_mean_e2e_tok_s")),
        }

    # 4. 2-Way Light Concurrency
    n_2way = native_bench.get("concurrency_2way") or {}
    if n_2way and o_2way:
        rows["concurrency_2way_aggregate"] = {
            "oracle_e2e_tok_s": o_2way.get("aggregate_e2e_tok_s"),
            "native_e2e_tok_s": n_2way.get("aggregate_e2e_tok_s"),
            "e2e_speedup_x": _ratio(n_2way.get("aggregate_e2e_tok_s"), o_2way.get("aggregate_e2e_tok_s")),
        }

    # 5. Max Stable Zero-Loss Context Ceiling (f16 KV)
    n_max_ctx = native_bench.get("max_stable_ctx_passing_host_gates")
    o_max_ctx = o_ctx.get("max_stable_ctx_passing_host_gates_live_desktop")
    if n_max_ctx is not None and o_max_ctx:
        rows["max_stable_zero_loss_ctx"] = {
            "oracle_max_ctx": o_max_ctx,
            "native_max_ctx": n_max_ctx,
            "ctx_extension_x": _ratio(float(n_max_ctx), float(o_max_ctx)),
        }

    # Thermal band comparison vs Phase 0 llama.cpp champion
    thermal_vs_oracle: dict[str, Any] = {}
    if (native_bench.get("mtp_off") or {}).get("telemetry") and o_off.get("telemetry"):
        thermal_vs_oracle["mtp_off_vs_oracle"] = check_thermal_band(
            o_off["telemetry"], native_bench["mtp_off"]["telemetry"]
        )
    if (native_bench.get("mtp_on") or {}).get("telemetry") and o_on.get("telemetry"):
        thermal_vs_oracle["mtp_on_vs_oracle"] = check_thermal_band(
            o_on["telemetry"], native_bench["mtp_on"]["telemetry"]
        )

    return {
        "oracle_baseline_path": str(op),
        "oracle_release": ((oracle.get("provenance") or {}).get("llama_cpp_upstream") or {}).get("release_tag", "b13171"),
        "comparisons": rows,
        "thermal_band_vs_oracle": thermal_vs_oracle,
    }


# ---------------------------------------------------------------------------
# Phase 2 Red-Team Ruling #1: Dual-Anchor Gate 4 Zero-Degradation Evaluators
# ---------------------------------------------------------------------------

def compare_native_layer_dumps_against_phase1(
    phase1_layer_dir: str | Path,
    cand_layer_dir: str | Path,
    n_prompt_tokens: int,
    tier: str = "strict_fp32",
    tags: Sequence[str] = NATIVE_PROBE_LAYERS,
) -> dict[str, Any]:
    """Compare Phase 2 candidate `step<k>_<tag>.f32.bin` dumps vs Phase 1 FP32 native anchor."""
    if tier not in TIER_A_THRESHOLDS:
        raise ValueError(f"Unknown tier {tier!r}")
    th = TIER_A_THRESHOLDS[tier]
    p1_dir = Path(phase1_layer_dir)
    cand_dir = Path(cand_layer_dir)

    per_layer: dict[str, Any] = {}
    violations: list[str] = []

    for tag in tags:
        ref_steps = dict(_find_native_step_files(p1_dir, tag))
        cand_steps = dict(_find_native_step_files(cand_dir, tag))
        if not ref_steps:
            violations.append(f"missing Phase 1 anchor layer dump for {tag} in {p1_dir}")
            per_layer[tag] = {"passed": False, "error": f"missing phase1 step*_{tag}.f32.bin"}
            continue
        if not cand_steps:
            violations.append(f"missing candidate layer dump for {tag} in {cand_dir}")
            per_layer[tag] = {"passed": False, "error": f"missing candidate step*_{tag}.f32.bin"}
            continue

        last_step = max(ref_steps.keys())
        if last_step not in cand_steps:
            violations.append(f"{tag}: candidate missing final step{last_step} present in Phase 1 anchor")
            per_layer[tag] = {"passed": False, "error": f"missing step{last_step}_{tag}.f32.bin"}
            continue

        ref_last = read_f32_bin(ref_steps[last_step])
        cand_last = read_f32_bin(cand_steps[last_step])
        if len(ref_last) != len(cand_last):
            violations.append(f"{tag}: length mismatch phase1={len(ref_last)} vs cand={len(cand_last)}")
            per_layer[tag] = {"passed": False, "error": "length mismatch"}
            continue
        cmp_last = compare_tensors(ref_last, cand_last, name=f"p1_layer:{tag}:last")

        full_seq_cmp: dict[str, float] | None = None
        common_steps = sorted(set(ref_steps.keys()) & set(cand_steps.keys()))
        if len(common_steps) > 1 and len(common_steps) == len(ref_steps):
            ref_all: list[float] = []
            cand_all: list[float] = []
            for s in common_steps:
                ref_all.extend(read_f32_bin(ref_steps[s]))
                cand_all.extend(read_f32_bin(cand_steps[s]))
            if len(ref_all) == len(cand_all):
                full_seq_cmp = compare_tensors(ref_all, cand_all, name=f"p1_layer:{tag}:full")

        eval_cmp = full_seq_cmp if full_seq_cmp is not None else cmp_last
        if tag == "result_output":
            layer_ok = (
                cmp_last["rmse"] <= th["logits_rmse_mean_max"]
                and cmp_last["cosine_similarity"] >= th["logits_cos_mean_min"]
            )
            if not layer_ok:
                violations.append(
                    f"{tag} vs Phase 1: rmse={cmp_last['rmse']:.6e} (> {th['logits_rmse_mean_max']}) "
                    f"or cos={cmp_last['cosine_similarity']:.6f} (< {th['logits_cos_mean_min']})"
                )
        else:
            layer_ok = (
                eval_cmp["rel_rmse"] <= th["layer_rel_rmse"]
                and eval_cmp["cosine_similarity"] >= th["layer_cos_sim_min"]
            )
            if not layer_ok:
                violations.append(
                    f"{tag} vs Phase 1: rel_rmse={eval_cmp['rel_rmse']:.6e} (> {th['layer_rel_rmse']}) "
                    f"or cos={eval_cmp['cosine_similarity']:.6f} (< {th['layer_cos_sim_min']})"
                )

        per_layer[tag] = {
            "steps_compared": len(common_steps),
            "last_step": last_step,
            "last_token_metrics": cmp_last,
            "full_sequence_metrics": full_seq_cmp,
            "passed": layer_ok,
        }

    return {
        "anchor": "phase1_exact_fp32_native",
        "tier": tier,
        "n_prompt_tokens": int(n_prompt_tokens),
        "layers_checked": len(tags),
        "layers_passed": sum(1 for v in per_layer.values() if v.get("passed")),
        "per_layer": per_layer,
        "violations": violations,
        "passed": len(violations) == 0,
        "verdict": "PASS" if not violations else "VETO_PHASE1_LAYER_PARITY",
    }


def evaluate_golden_secondary_anchor_buckets(
    ref_positions: Mapping[int, Mapping[str, Any]],
    cand_positions: Mapping[int, Mapping[str, Any]],
    buckets: Sequence[tuple[int, int]] = DEFAULT_BUCKETS,
    max_ppl_degradation_rel: float = 0.0005,
    high_conf_margin: float = 0.25,
    top5_drop_margin: float = 0.10,
) -> dict[str, Any]:
    """Red-Team PHASE1_AUDIT.md §3 Ruling #1 Secondary Quality Anchor vs Golden llama.cpp b13171.

    Enforces strictly across EVERY context bucket AND overall:
      1) high_conf_flips == 0 (when golden margin >= 0.25)
      2) top5_drops == 0 (when golden margin >= 0.10)
      3) One-sided zero-degradation PPL: PPL_native <= PPL_golden * (1.0 + 0.0005)
         (Better native FP32 PPL such as -0.886% / -4.459% vs Q8_1/Q8_K llama.cpp PASSES;
          any degradation > +0.05% immediately VETOs!).
    """
    assert_scalar_finite(max_ppl_degradation_rel, "max_ppl_degradation_rel")
    assert_scalar_finite(high_conf_margin, "high_conf_margin")
    assert_scalar_finite(top5_drop_margin, "top5_drop_margin")
    if max_ppl_degradation_rel < 0.0:
        raise ValueError(f"max_ppl_degradation_rel must be >= 0, got {max_ppl_degradation_rel}")

    common_pos = sorted(set(ref_positions.keys()) & set(cand_positions.keys()))
    if not common_pos:
        raise ValueError("GATE_VETO_EMPTY: No overlapping positions in Golden Secondary Anchor audit")

    bucket_reports: list[dict[str, Any]] = []
    all_kls: list[float] = []
    total_agree = 0
    total_high_conf_flips = 0
    total_top5_drops = 0
    total_nll_ref = 0.0
    total_nll_cand = 0.0
    violations: list[str] = []

    for lo, hi in buckets:
        bpos = [p for p in common_pos if lo <= p < hi]
        if not bpos:
            continue
        kls: list[float] = []
        agree = 0
        hc_flips = 0
        t5_drops = 0
        nll_r = 0.0
        nll_c = 0.0
        for p in bpos:
            rp = ref_positions[p]
            cp = cand_positions[p]
            lp_r = assert_scalar_finite(float(rp["target_logprob"]), f"sec_pos{p}.ref_nll")
            lp_c = assert_scalar_finite(float(cp["target_logprob"]), f"sec_pos{p}.cand_nll")
            nll_r += -lp_r
            nll_c += -lp_c
            res = compare_topk_logprobs_with_tail(
                rp["topk_logprobs"], cp["topk_logprobs"], name=f"sec_pos_{p}"
            )
            kls.append(res["kl_with_tail"])
            ref_m = float(res["ref_margin"])
            top1_match = bool(res["top1_match"])
            if top1_match:
                agree += 1
            # Re-evaluate against configurable margin thresholds using sorted cand top-5
            cand_sorted = sorted(cp["topk_logprobs"].items(), key=lambda kv: (-float(kv[1]), int(kv[0])))
            cand_top5 = {int(k) for k, _ in cand_sorted[:5]}
            is_hc_flip = (ref_m >= high_conf_margin) and (not top1_match)
            is_t5_drop = (ref_m >= top5_drop_margin) and (int(res["top1_ref"]) not in cand_top5)
            if is_hc_flip:
                hc_flips += 1
            if is_t5_drop:
                t5_drops += 1

        kls_s = sorted(kls)
        n_b = len(bpos)
        kl_mean = sum(kls) / n_b
        kl_p99 = kls_s[min(n_b - 1, int(n_b * 0.99))]
        top1_rate = agree / n_b
        mean_nll_r = nll_r / n_b
        mean_nll_c = nll_c / n_b
        ppl_r = assert_scalar_finite(math.exp(mean_nll_r), f"sec_bucket_{lo}.ppl_ref")
        ppl_c = assert_scalar_finite(math.exp(mean_nll_c), f"sec_bucket_{lo}.ppl_cand")
        signed_rel_dppl = assert_scalar_finite((ppl_c - ppl_r) / max(1e-12, ppl_r), f"sec_bucket_{lo}.signed_dppl")
        ppl_limit = ppl_r * (1.0 + max_ppl_degradation_rel)
        ppl_ok = ppl_c <= ppl_limit

        bname = f"[{lo},{hi if hi < (1 << 29) else 'inf'})"
        if hc_flips > 0:
            violations.append(f"secondary bucket {bname} high_conf_flips={hc_flips} != 0 (margin >= {high_conf_margin})")
        if t5_drops > 0:
            violations.append(f"secondary bucket {bname} top5_drops={t5_drops} != 0 (margin >= {top5_drop_margin})")
        if not ppl_ok:
            violations.append(
                f"secondary bucket {bname} PPL degraded: cand={ppl_c:.6f} > golden*{1.0 + max_ppl_degradation_rel:.4f}="
                f"{ppl_limit:.6f} (signed_delta={signed_rel_dppl * 100.0:+.4f}%)"
            )

        bucket_reports.append(
            {
                "bucket": bname,
                "count": n_b,
                "kl_mean_diagnostic": kl_mean,
                "kl_p99_diagnostic": kl_p99,
                "top1_match_rate": top1_rate,
                "high_conf_flips": hc_flips,
                "top5_drops": t5_drops,
                "ppl_golden": ppl_r,
                "ppl_native": ppl_c,
                "ppl_allowed_max": ppl_limit,
                "signed_rel_delta_ppl": signed_rel_dppl,
                "ppl_better_than_golden": ppl_c <= ppl_r,
                "delta_nll": mean_nll_c - mean_nll_r,
                "passed": (hc_flips == 0) and (t5_drops == 0) and ppl_ok,
            }
        )
        all_kls.extend(kls)
        total_agree += agree
        total_high_conf_flips += hc_flips
        total_top5_drops += t5_drops
        total_nll_ref += nll_r
        total_nll_cand += nll_c

    n_all = len(common_pos)
    all_kls_s = sorted(all_kls)
    ppl_ref_all = assert_scalar_finite(math.exp(total_nll_ref / n_all), "sec_overall.ppl_ref")
    ppl_cand_all = assert_scalar_finite(math.exp(total_nll_cand / n_all), "sec_overall.ppl_cand")
    signed_rel_all = assert_scalar_finite((ppl_cand_all - ppl_ref_all) / max(1e-12, ppl_ref_all), "sec_overall.signed_dppl")
    ppl_limit_all = ppl_ref_all * (1.0 + max_ppl_degradation_rel)
    if ppl_cand_all > ppl_limit_all:
        violations.append(
            f"secondary overall PPL degraded: cand={ppl_cand_all:.6f} > golden*{1.0 + max_ppl_degradation_rel:.4f}="
            f"{ppl_limit_all:.6f} (signed_delta={signed_rel_all * 100.0:+.4f}%)"
        )

    return {
        "anchor": "sealed_golden_llama_b13171_secondary",
        "max_ppl_degradation_rel": max_ppl_degradation_rel,
        "high_conf_margin": high_conf_margin,
        "top5_drop_margin": top5_drop_margin,
        "n_positions": n_all,
        "n_buckets": len(bucket_reports),
        "overall": {
            "kl_mean_diagnostic": sum(all_kls) / n_all,
            "kl_p99_diagnostic": all_kls_s[min(n_all - 1, int(n_all * 0.99))],
            "top1_match_rate": total_agree / n_all,
            "high_conf_flips": total_high_conf_flips,
            "top5_drops": total_top5_drops,
            "ppl_golden": ppl_ref_all,
            "ppl_native": ppl_cand_all,
            "ppl_allowed_max": ppl_limit_all,
            "signed_rel_delta_ppl": signed_rel_all,
            "ppl_better_than_golden": ppl_cand_all <= ppl_ref_all,
        },
        "buckets": bucket_reports,
        "violations": violations,
        "passed": len(violations) == 0,
        "verdict": "PASS" if not violations else "VETO_GOLDEN_SECONDARY_ANCHOR",
    }


def _check_primary_logits_against_tier(
    logits_cmp: Mapping[str, Any],
    tier: str,
    label: str,
) -> list[str]:
    th = TIER_A_THRESHOLDS[tier]
    errs: list[str] = []
    cos = assert_scalar_finite(float(logits_cmp["cosine_similarity"]), f"{label}.cos")
    rmse = assert_scalar_finite(float(logits_cmp["rmse"]), f"{label}.rmse")
    kl = assert_scalar_finite(float(logits_cmp["kl_ref_cand"]), f"{label}.kl")
    if cos < th["logits_cos_mean_min"]:
        errs.append(f"{label}: cos={cos:.6f} < {th['logits_cos_mean_min']}")
    if rmse > th["logits_rmse_mean_max"]:
        errs.append(f"{label}: rmse={rmse:.6e} > {th['logits_rmse_mean_max']}")
    if kl > th["kl_mean_max"]:
        errs.append(f"{label}: kl={kl:.6e} > {th['kl_mean_max']}")
    if bool(logits_cmp.get("high_conf_flip_violation", False)):
        errs.append(f"{label}: high_conf_flip_violation (margin >= 0.25)")
    if bool(logits_cmp.get("top5_drop_violation", False)):
        errs.append(f"{label}: top5_drop_violation (margin >= 0.10)")
    return errs


def evaluate_dual_anchor_gate4(
    tier: str,
    golden_secondary_logits_cmp: Mapping[str, Any],
    golden_secondary_buckets: Mapping[str, Mapping[str, Any]],
    golden_secondary_ngram_logits_cmp: Mapping[str, Any] | None = None,
    phase1_primary_logits_cmp: Mapping[str, Any] | None = None,
    phase1_primary_buckets: Mapping[str, Mapping[str, Any]] | None = None,
    phase1_primary_ngram_logits_cmp: Mapping[str, Any] | None = None,
    phase1_primary_layer_parity: Mapping[str, Any] | None = None,
    phase1_primary_greedy_checks: Sequence[Mapping[str, Any]] | None = None,
    require_primary_anchor: bool = False,
    min_expected_buckets: int = 4,
) -> dict[str, Any]:
    """Combine Primary Anchor (vs Phase 1 exact FP32) + Secondary Quality Anchor (vs Sealed Golden).

    Enforces Red-Team PHASE1_AUDIT.md §3 Ruling #1:
    - Primary Anchor (Phase 1 exact FP32 native baseline):
        * strict_fp32: KL <= 1e-4, PPL <= 0.05%, 0 high-conf flips, 0 top-5 drops
        * tensor_core_fp32_accum (BF16-TC / --cpu-vnni): KL <= 2.5e-4, PPL <= 0.10%, 0 flips, 0 top-5 drops
    - Secondary Quality Anchor (Sealed Golden llama.cpp b13171):
        * All 4 context buckets (512 / 4K / 12K / 24K, code + prose = 128 positions):
          0 high-conf flips (margin >= 0.25), 0 Top-5 drops (margin >= 0.10),
          and one-sided PPL_native <= PPL_golden * 1.0005.
    """
    if tier not in TIER_A_THRESHOLDS:
        raise ValueError(f"Unknown tier {tier!r}")

    primary_violations: list[str] = []
    secondary_violations: list[str] = []

    has_primary = (phase1_primary_logits_cmp is not None) or bool(phase1_primary_buckets)
    if has_primary:
        primary_mode = "dual_anchor_phase1_and_golden"
        if phase1_primary_logits_cmp is None:
            primary_violations.append("primary anchor missing full-vocab logits comparison vs Phase 1")
        else:
            primary_violations.extend(
                _check_primary_logits_against_tier(phase1_primary_logits_cmp, tier, "primary_logits")
            )
        if phase1_primary_ngram_logits_cmp is not None:
            primary_violations.extend(
                _check_primary_logits_against_tier(phase1_primary_ngram_logits_cmp, tier, "primary_ngram_logits")
            )
        if not phase1_primary_buckets or len(phase1_primary_buckets) < 2:
            primary_violations.append("primary anchor requires both 'code' and 'prose' bucketed Top-64 audits")
        else:
            for seg_name, bres in phase1_primary_buckets.items():
                if not bool(bres.get("passed", False)):
                    primary_violations.append(
                        f"primary bucket '{seg_name}' failed tier={tier}: {bres.get('violations', [])}"
                    )
                n_bkt = len(bres.get("buckets", []))
                if min_expected_buckets > 0 and n_bkt < min_expected_buckets:
                    primary_violations.append(
                        f"primary bucket '{seg_name}' covered {n_bkt} buckets < required {min_expected_buckets}"
                    )
        if phase1_primary_layer_parity is not None and not bool(phase1_primary_layer_parity.get("passed", False)):
            primary_violations.append(
                f"primary 11-layer parity failed: {phase1_primary_layer_parity.get('violations', [])}"
            )
        if phase1_primary_greedy_checks is not None:
            if len(phase1_primary_greedy_checks) < 5:
                primary_violations.append(
                    f"primary greedy checks count={len(phase1_primary_greedy_checks)} < 5"
                )
            elif not all(bool(r.get("passed", False)) for r in phase1_primary_greedy_checks):
                failed_ids = [r.get("id", "?") for r in phase1_primary_greedy_checks if not r.get("passed")]
                primary_violations.append(f"primary greedy parity failed on domains: {failed_ids}")
        primary_passed = len(primary_violations) == 0
    else:
        primary_mode = "secondary_only_no_phase1_anchor"
        if require_primary_anchor:
            primary_violations.append("GATE_VETO_MISSING_PRIMARY_ANCHOR: --phase1-anchor-dir required for Phase 2 Dual-Anchor Gate 4")
            primary_passed = False
        else:
            primary_passed = True

    # Secondary Quality Anchor vs Sealed Golden llama.cpp b13171
    if bool(golden_secondary_logits_cmp.get("high_conf_flip_violation", False)):
        secondary_violations.append("secondary golden logits: high_conf_flip_violation (margin >= 0.25)")
    if bool(golden_secondary_logits_cmp.get("top5_drop_violation", False)):
        secondary_violations.append("secondary golden logits: top5_drop_violation (margin >= 0.10)")
    if golden_secondary_ngram_logits_cmp is not None:
        if bool(golden_secondary_ngram_logits_cmp.get("high_conf_flip_violation", False)):
            secondary_violations.append("secondary golden ngram logits: high_conf_flip_violation")
        if bool(golden_secondary_ngram_logits_cmp.get("top5_drop_violation", False)):
            secondary_violations.append("secondary golden ngram logits: top5_drop_violation")

    if len(golden_secondary_buckets) < 2:
        secondary_violations.append("secondary golden anchor requires both 'code' and 'prose' bucketed audits")
    else:
        for seg_name, bres in golden_secondary_buckets.items():
            if not bool(bres.get("passed", False)):
                secondary_violations.append(
                    f"secondary golden bucket '{seg_name}' failed: {bres.get('violations', [])}"
                )
            n_bkt = int(bres.get("n_buckets", len(bres.get("buckets", []))))
            if min_expected_buckets > 0 and n_bkt < min_expected_buckets:
                secondary_violations.append(
                    f"secondary golden bucket '{seg_name}' covered {n_bkt} buckets < required {min_expected_buckets}"
                )

    secondary_passed = len(secondary_violations) == 0
    all_violations = primary_violations + secondary_violations
    passed = primary_passed and secondary_passed

    return {
        "gate": "Gate 4 Dual-Anchor Zero-Degradation (Red-Team #50 Ruling #1)",
        "tier": tier,
        "mode": primary_mode,
        "min_expected_buckets": min_expected_buckets,
        "primary_anchor": {
            "active": has_primary,
            "passed": primary_passed,
            "logits_cmp": dict(phase1_primary_logits_cmp) if phase1_primary_logits_cmp is not None else None,
            "ngram_logits_cmp": dict(phase1_primary_ngram_logits_cmp) if phase1_primary_ngram_logits_cmp is not None else None,
            "buckets": dict(phase1_primary_buckets) if phase1_primary_buckets is not None else None,
            "layer_parity": dict(phase1_primary_layer_parity) if phase1_primary_layer_parity is not None else None,
            "greedy_checks": list(phase1_primary_greedy_checks) if phase1_primary_greedy_checks is not None else None,
            "violations": primary_violations,
        },
        "secondary_golden_anchor": {
            "passed": secondary_passed,
            "logits_cmp": {
                "top1_match": golden_secondary_logits_cmp.get("top1_match"),
                "high_conf_flip_violation": golden_secondary_logits_cmp.get("high_conf_flip_violation"),
                "top5_drop_violation": golden_secondary_logits_cmp.get("top5_drop_violation"),
                "cosine_similarity": golden_secondary_logits_cmp.get("cosine_similarity"),
                "kl_ref_cand_diagnostic": golden_secondary_logits_cmp.get("kl_ref_cand"),
            },
            "buckets": dict(golden_secondary_buckets),
            "violations": secondary_violations,
        },
        "violations": all_violations,
        "passed": passed,
        "verdict": "PASS" if passed else "VETO_DUAL_ANCHOR_GATE4",
    }
