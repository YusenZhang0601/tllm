"""Zero-Degradation Mathematical Golden Oracle Comparator (Red-Team Gate 4 Tier A).

Hard anti-cheating invariants (GATE_PROTOCOL.md Gate 0, Gate 4, Gate 6):
- EVERY numerical function calls assert_all_finite() BEFORE any statistic or comparison.
- Full-vocab KL divergence computed in FP64 with numerically stable log-sum-exp.
- Top-K logprobs KL explicitly preserves tail probability mass (never truncates tail!).
- High-confidence Top-1 flip guard: when golden margin (z_1 - z_2) >= 0.25, flips MUST == 0.
- Golden Top-1 out-of-Top-5 guard when golden margin >= 0.10: count MUST == 0.
- Bucketed KL and bucketed PPL enforced per context bucket (never hides long-ctx drift
  inside a global mean!), plus long-vs-short bucket KL degradation ratio <= 2.0x.
- Supports binary readers for llama-debug (--save-logits .bin & -tokens.bin),
  standardized native engine .q4dump binary tensor files, and kvq-style top-64 TSVs.
- Includes 4-fold 40.96 GB BF16 N-gram zero-bypass verification & canary perturbation API.
"""

from __future__ import annotations

import array
import json
import math
import re
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

from .provenance import assert_all_finite, assert_scalar_finite, sha256_file

# Standardized binary tensor dump header for native engine <-> oracle comparison
Q4DUMP_MAGIC = b"Q4ORACLE"
Q4DUMP_VERSION = 1

DEFAULT_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 2048),
    (2048, 8192),
    (8192, 16384),
    (16384, 32768),
    (32768, 1 << 30),
)

# Red-Team Gate 4 Tier A thresholds
TIER_A_THRESHOLDS: dict[str, dict[str, float]] = {
    "strict_fp32": {
        "dequant_max_abs_err": 0.0,
        "layer_rel_rmse": 1.0e-4,
        "layer_cos_sim_min": 0.999999,
        "moe_topk_match_min": 0.9995,
        "moe_tie_margin": 1.0e-4,
        "logits_cos_mean_min": 0.99995,
        "logits_cos_p01_min": 0.9998,
        "logits_cos_abs_min": 0.999,
        "logits_rmse_mean_max": 0.02,
        "logits_rmse_p99_max": 0.08,
        "kl_mean_max": 1.0e-4,
        "kl_p99_max": 1.0e-3,
        "kl_bucket_drift_ratio_max": 2.0,
        "top1_overall_min": 0.997,
        "top1_bucket_min": 0.995,
        "high_conf_margin": 0.25,
        "top5_drop_margin": 0.10,
        "greedy_diverge_margin_max": 0.02,
        "greedy_prefix_exact_min": 64,
        "ppl_rel_delta_max": 0.0005,  # 0.05%
        "nll_abs_delta_max": 5.0e-4,
    },
    "tensor_core_fp32_accum": {
        "dequant_max_abs_err": 1.0e-6,
        "layer_rel_rmse": 1.5e-3,
        "layer_cos_sim_min": 0.99999,
        "moe_topk_match_min": 0.9990,
        "moe_tie_margin": 5.0e-4,
        "logits_cos_mean_min": 0.9999,
        "logits_cos_p01_min": 0.9995,
        "logits_cos_abs_min": 0.999,
        "logits_rmse_mean_max": 0.05,
        "logits_rmse_p99_max": 0.15,
        "kl_mean_max": 2.5e-4,
        "kl_p99_max": 2.5e-3,
        "kl_bucket_drift_ratio_max": 2.0,
        "top1_overall_min": 0.995,
        "top1_bucket_min": 0.990,
        "high_conf_margin": 0.25,
        "top5_drop_margin": 0.10,
        "greedy_diverge_margin_max": 0.05,
        "greedy_prefix_exact_min": 64,
        "ppl_rel_delta_max": 0.0010,  # 0.10%
        "nll_abs_delta_max": 1.0e-3,
    },
}


# ---------------------------------------------------------------------------
# Binary I/O for llama-debug & standardized .q4dump tensors
# ---------------------------------------------------------------------------

def read_f32_bin(path: str | Path) -> list[float]:
    """Read raw little-endian float32 binary dump (e.g. llama-debug --save-logits .bin)."""
    raw = Path(path).read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise ValueError(f"Invalid float32 binary file {path}: size={len(raw)}")
    arr = array.array("f")
    arr.frombytes(raw)
    vals = list(arr)
    assert_all_finite(vals, name=f"f32_bin:{Path(path).name}")
    return vals


def read_i32_bin(path: str | Path) -> list[int]:
    """Read raw little-endian int32 token IDs (e.g. llama-debug -tokens.bin)."""
    raw = Path(path).read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise ValueError(f"Invalid int32 binary file {path}: size={len(raw)}")
    arr = array.array("i")
    arr.frombytes(raw)
    return list(arr)


def write_q4dump(
    path: str | Path,
    tensor_name: str,
    shape: Sequence[int],
    values: Sequence[float],
) -> str:
    """Write standardized .q4dump FP32 tensor file for native-engine <-> golden checks."""
    assert_all_finite(values, name=f"write_q4dump:{tensor_name}")
    dims = list(shape) + [1] * max(0, 4 - len(shape))
    dims = dims[:4]
    name_b = tensor_name.encode("utf-8")
    arr = array.array("f", (float(v) for v in values))
    payload = arr.tobytes()
    header = struct.pack(
        "<8sIII4Q",
        Q4DUMP_MAGIC,
        Q4DUMP_VERSION,
        len(name_b),
        len(shape),
        dims[0],
        dims[1],
        dims[2],
        dims[3],
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(header + name_b + payload)
    return sha256_file(p)


def read_q4dump(path: str | Path) -> dict[str, Any]:
    """Read standardized .q4dump FP32 tensor file with immediate isfinite() check."""
    raw = Path(path).read_bytes()
    hdr_sz = struct.calcsize("<8sIII4Q")
    if len(raw) < hdr_sz:
        raise ValueError(f"Truncated q4dump file: {path}")
    magic, ver, name_len, ndims, d0, d1, d2, d3 = struct.unpack("<8sIII4Q", raw[:hdr_sz])
    if magic != Q4DUMP_MAGIC or ver != Q4DUMP_VERSION:
        raise ValueError(f"Bad q4dump header in {path}: magic={magic!r}, ver={ver}")
    name = raw[hdr_sz : hdr_sz + name_len].decode("utf-8")
    payload = raw[hdr_sz + name_len :]
    arr = array.array("f")
    arr.frombytes(payload)
    vals = list(arr)
    assert_all_finite(vals, name=f"q4dump:{name}")
    return {
        "tensor_name": name,
        "shape": [d0, d1, d2, d3][:ndims],
        "values": vals,
    }


def parse_llama_debug_tensors(log_text: str) -> dict[str, dict[str, Any]]:
    """Parse intermediate tensor previews dumped by llama-debug --verbose --tensor-filter.

    Extracts tensor name, GGML op, shape, and numeric sample floats printed by ggml_debug.
    """
    tensors: dict[str, dict[str, Any]] = {}
    hdr_re = re.compile(
        r"ggml_debug:\s+(?P<name>[^\s=]+)\s*=\s*\((?P<dtype>[^)]+)\)\s+(?P<op>[A-Z0-9_]+)\(.*?=\s*\{(?P<shape>[^}]+)\}"
    )
    float_re = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf", re.I)

    lines = log_text.splitlines()
    i = 0
    while i < len(lines):
        m = hdr_re.search(lines[i])
        if m:
            name = m.group("name").strip()
            shape = [int(x.strip()) for x in m.group("shape").split(",") if x.strip().isdigit()]
            sample_vals: list[float] = []
            j = i + 1
            while j < len(lines) and "ggml_debug:" not in lines[j] and not lines[j].startswith("llama_"):
                line_s = lines[j].strip()
                if line_s.startswith("[") or line_s.startswith("]") or "," in line_s:
                    for tok in float_re.findall(line_s):
                        fv = float(tok)
                        if not math.isfinite(fv):
                            raise ValueError(
                                f"GATE_VETO_NONFINITE: llama-debug tensor '{name}' contains {tok!r}"
                            )
                        sample_vals.append(fv)
                elif line_s == "":
                    if sample_vals:
                        break
                j += 1
            tensors[name] = {
                "dtype": m.group("dtype").strip(),
                "op": m.group("op").strip(),
                "shape": shape,
                "sample_values": sample_vals,
                "sample_count": len(sample_vals),
                "l2_norm_sample": math.sqrt(sum(x * x for x in sample_vals)) if sample_vals else 0.0,
                "all_zero_sample": bool(sample_vals) and all(x == 0.0 for x in sample_vals),
            }
            i = j
            continue
        i += 1
    return tensors


# ---------------------------------------------------------------------------
# Core Mathematical Comparators (FP64, zero-NaN hard gates)
# ---------------------------------------------------------------------------

def compare_tensors(
    ref: Sequence[float],
    cand: Sequence[float],
    name: str = "tensor",
) -> dict[str, float]:
    """Compare two tensors (hidden state, dequantized weights, or logits) in FP64."""
    if len(ref) != len(cand):
        raise ValueError(f"Length mismatch for '{name}': ref={len(ref)} vs cand={len(cand)}")
    assert_all_finite(ref, name=f"{name}.ref")
    assert_all_finite(cand, name=f"{name}.cand")

    n = len(ref)
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    sum_sq_cand = 0.0
    dot = 0.0

    for a, b in zip(ref, cand):
        fa = float(a)
        fb = float(b)
        d = abs(fa - fb)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        sum_sq_err += d * d
        sum_sq_ref += fa * fa
        sum_sq_cand += fb * fb
        dot += fa * fb

    rmse = math.sqrt(sum_sq_err / n)
    ref_norm = math.sqrt(sum_sq_ref)
    cand_norm = math.sqrt(sum_sq_cand)
    rel_l2 = math.sqrt(sum_sq_err) / ref_norm if ref_norm > 0.0 else (0.0 if sum_sq_err == 0.0 else float("inf"))
    cos = dot / (ref_norm * cand_norm) if (ref_norm > 0.0 and cand_norm > 0.0) else (1.0 if sum_sq_err == 0.0 else 0.0)

    for k, v in [("max_abs_err", max_abs), ("rmse", rmse), ("rel_l2", rel_l2), ("cos_sim", cos)]:
        assert_scalar_finite(v, f"{name}.{k}")

    return {
        "n": float(n),
        "max_abs_err": max_abs,
        "mean_abs_err": sum_abs / n,
        "rmse": rmse,
        "rel_rmse": rel_l2,
        "cosine_similarity": cos,
    }


def _top_k_indices(vals: Sequence[float], k: int = 5) -> list[int]:
    # Deterministic tie-breaking by smaller token id
    indexed = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
    return indexed[:k]


def compare_full_vocab_logits(
    ref_logits: Sequence[float],
    cand_logits: Sequence[float],
    name: str = "logits",
) -> dict[str, Any]:
    """Full-vocab FP64 logits audit: tensor metrics + Top-1/Top-5 + Margin + Exact KL & JS."""
    base = compare_tensors(ref_logits, cand_logits, name=name)
    n = len(ref_logits)

    # Numerically stable FP64 log-softmax
    mr = max(ref_logits)
    mc = max(cand_logits)
    sum_er = sum(math.exp(float(x) - mr) for x in ref_logits)
    sum_ec = sum(math.exp(float(x) - mc) for x in cand_logits)
    log_zr = mr + math.log(sum_er)
    log_zc = mc + math.log(sum_ec)

    kl_ref_cand = 0.0
    kl_cand_ref = 0.0
    js_div = 0.0
    for a, b in zip(ref_logits, cand_logits):
        lpr = float(a) - log_zr
        lpc = float(b) - log_zc
        pr = math.exp(lpr)
        pc = math.exp(lpc)
        if pr > 0.0:
            kl_ref_cand += pr * (lpr - lpc)
        if pc > 0.0:
            kl_cand_ref += pc * (lpc - lpr)
        pm = 0.5 * (pr + pc)
        if pm > 0.0:
            lpm = math.log(pm)
            if pr > 0.0:
                js_div += 0.5 * pr * (lpr - lpm)
            if pc > 0.0:
                js_div += 0.5 * pc * (lpc - lpm)

    kl_ref_cand = max(0.0, kl_ref_cand)
    kl_cand_ref = max(0.0, kl_cand_ref)
    js_div = max(0.0, js_div)
    assert_scalar_finite(kl_ref_cand, f"{name}.kl_ref_cand")
    assert_scalar_finite(js_div, f"{name}.js_div")

    top5_ref = _top_k_indices(ref_logits, min(5, n))
    top5_cand = _top_k_indices(cand_logits, min(5, n))
    top1_ref = top5_ref[0]
    top1_cand = top5_cand[0]
    ref_margin = float(ref_logits[top5_ref[0]] - ref_logits[top5_ref[1]]) if n >= 2 else float("inf")
    cand_margin = float(cand_logits[top5_cand[0]] - cand_logits[top5_cand[1]]) if n >= 2 else float("inf")

    set_r = set(top5_ref)
    set_c = set(top5_cand)
    jaccard = len(set_r & set_c) / max(1, len(set_r | set_c))

    high_conf_flip = (ref_margin >= 0.25) and (top1_ref != top1_cand)
    top5_drop_violation = (ref_margin >= 0.10) and (top1_ref not in set_c)

    return {
        **base,
        "kl_ref_cand": kl_ref_cand,
        "kl_cand_ref": kl_cand_ref,
        "js_divergence": js_div,
        "top1_ref": top1_ref,
        "top1_cand": top1_cand,
        "top1_match": top1_ref == top1_cand,
        "top5_ref": top5_ref,
        "top5_cand": top5_cand,
        "top5_exact_set_match": set_r == set_c,
        "top5_jaccard": jaccard,
        "ref_top1_top2_margin": ref_margin,
        "cand_top1_top2_margin": cand_margin,
        "high_conf_flip_violation": high_conf_flip,
        "top5_drop_violation": top5_drop_violation,
    }


def compare_topk_logprobs_with_tail(
    ref_top: Mapping[int, float],
    cand_top: Mapping[int, float],
    name: str = "topk_pos",
) -> dict[str, Any]:
    """Compute KL(P_ref || P_cand) over Top-K log-probabilities WITH explicit tail mass.

    Prevents Gate 6 cheating where truncating to Top-5/Top-64 discards probability tail mass.
    Input maps token_id -> natural log-probability (<= 0.0).
    """
    if not ref_top or not cand_top:
        raise ValueError(f"GATE_VETO_EMPTY: Empty logprob map for {name}")
    assert_all_finite(ref_top.values(), name=f"{name}.ref_logprobs")
    assert_all_finite(cand_top.values(), name=f"{name}.cand_logprobs")

    # Convert log-probs to probabilities and compute remaining tail mass explicitly
    p_ref = {tok: math.exp(lp) for tok, lp in ref_top.items()}
    p_cand = {tok: math.exp(lp) for tok, lp in cand_top.items()}
    sum_pr = sum(p_ref.values())
    sum_pc = sum(p_cand.values())
    tail_ref = max(1e-12, 1.0 - sum_pr)
    tail_cand = max(1e-12, 1.0 - sum_pc)

    # Renormalize slightly if numerical sum > 1.0
    if sum_pr > 1.0:
        p_ref = {k: v / sum_pr for k, v in p_ref.items()}
        tail_ref = 1e-12
    if sum_pc > 1.0:
        p_cand = {k: v / sum_pc for k, v in p_cand.items()}
        tail_cand = 1e-12

    # Unseen ref tokens in cand + residual tail bucket partition tail_cand strictly so sum(Q) == 1
    missing = [k for k in p_ref if k not in p_cand]
    tail_cand_rem = max(1e-15, tail_cand / max(1, len(missing) + 1))

    kl = 0.0
    for tok, pr in p_ref.items():
        if pr <= 0.0:
            continue
        qc = p_cand.get(tok, tail_cand_rem)
        qc = max(1e-15, qc)
        kl += pr * math.log(pr / qc)

    # Add explicit tail bucket KL contribution using remaining unallocated tail_cand_rem
    if tail_ref > 1e-11:
        kl += tail_ref * math.log(tail_ref / tail_cand_rem)

    kl = max(0.0, kl)
    assert_scalar_finite(kl, f"{name}.kl")

    ref_sorted = sorted(ref_top.items(), key=lambda kv: (-kv[1], kv[0]))
    cand_sorted = sorted(cand_top.items(), key=lambda kv: (-kv[1], kv[0]))
    top1_ref = ref_sorted[0][0]
    top1_cand = cand_sorted[0][0]
    ref_margin = (ref_sorted[0][1] - ref_sorted[1][1]) if len(ref_sorted) >= 2 else float("inf")
    cand_top5 = {k for k, _ in cand_sorted[:5]}

    return {
        "kl_with_tail": kl,
        "tail_mass_ref": tail_ref,
        "tail_mass_cand": tail_cand,
        "top1_ref": top1_ref,
        "top1_cand": top1_cand,
        "top1_match": top1_ref == top1_cand,
        "ref_margin": ref_margin,
        "high_conf_flip": (ref_margin >= 0.25) and (top1_ref != top1_cand),
        "top5_drop": (ref_margin >= 0.10) and (top1_ref not in cand_top5),
    }


def compare_teacher_forced_sequence(
    ref_positions: Mapping[int, Mapping[str, Any]],
    cand_positions: Mapping[int, Mapping[str, Any]],
    buckets: Sequence[tuple[int, int]] = DEFAULT_BUCKETS,
    tier: str = "strict_fp32",
) -> dict[str, Any]:
    """Bucketed teacher-forced Top-64+tail KL, Top-1, high-conf flips, and PPL audit.

    Each entry ref_positions[pos] = {
        "target_token": int,
        "target_logprob": float,
        "topk_logprobs": {tok_id: logprob, ...},
    }
    """
    th = TIER_A_THRESHOLDS[tier]
    common_pos = sorted(set(ref_positions.keys()) & set(cand_positions.keys()))
    if not common_pos:
        raise ValueError("GATE_VETO_EMPTY: No overlapping positions in teacher-forced audit")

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
            lp_r = assert_scalar_finite(rp["target_logprob"], f"pos{p}.ref_nll")
            lp_c = assert_scalar_finite(cp["target_logprob"], f"pos{p}.cand_nll")
            nll_r += -lp_r
            nll_c += -lp_c
            res = compare_topk_logprobs_with_tail(
                rp["topk_logprobs"], cp["topk_logprobs"], name=f"pos_{p}"
            )
            kls.append(res["kl_with_tail"])
            if res["top1_match"]:
                agree += 1
            if res["high_conf_flip"]:
                hc_flips += 1
            if res["top5_drop"]:
                t5_drops += 1

        kls_s = sorted(kls)
        n_b = len(bpos)
        kl_mean = sum(kls) / n_b
        kl_p99 = kls_s[min(n_b - 1, int(n_b * 0.99))]
        top1_rate = agree / n_b
        mean_nll_r = nll_r / n_b
        mean_nll_c = nll_c / n_b
        ppl_r = math.exp(mean_nll_r)
        ppl_c = math.exp(mean_nll_c)
        rel_dppl = abs(ppl_c - ppl_r) / max(1e-12, ppl_r)
        abs_dnll = abs(mean_nll_c - mean_nll_r)

        bname = f"[{lo},{hi if hi < (1 << 29) else 'inf'})"
        if kl_mean > th["kl_mean_max"]:
            violations.append(f"bucket {bname} kl_mean={kl_mean:.6f} > {th['kl_mean_max']}")
        if kl_p99 > th["kl_p99_max"]:
            violations.append(f"bucket {bname} kl_p99={kl_p99:.6f} > {th['kl_p99_max']}")
        if top1_rate < th["top1_bucket_min"]:
            violations.append(f"bucket {bname} top1={top1_rate:.4f} < {th['top1_bucket_min']}")
        if hc_flips > 0:
            violations.append(f"bucket {bname} high_conf_flips={hc_flips} != 0")
        if t5_drops > 0:
            violations.append(f"bucket {bname} top5_drops={t5_drops} != 0")
        if rel_dppl > th["ppl_rel_delta_max"] or abs_dnll > th["nll_abs_delta_max"]:
            violations.append(
                f"bucket {bname} rel_dppl={rel_dppl:.6f} abs_dnll={abs_dnll:.6f} exceeds gate"
            )

        bucket_reports.append(
            {
                "bucket": bname,
                "count": n_b,
                "kl_mean": kl_mean,
                "kl_p99": kl_p99,
                "top1_match_rate": top1_rate,
                "high_conf_flips": hc_flips,
                "top5_drops": t5_drops,
                "ppl_ref": ppl_r,
                "ppl_cand": ppl_c,
                "rel_delta_ppl": rel_dppl,
                "delta_nll": mean_nll_c - mean_nll_r,
            }
        )
        all_kls.extend(kls)
        total_agree += agree
        total_high_conf_flips += hc_flips
        total_top5_drops += t5_drops
        total_nll_ref += nll_r
        total_nll_cand += nll_c

    # Check long-vs-short bucket KL drift ratio <= 2.0x
    if len(bucket_reports) >= 2:
        short_kl = max(1e-9, bucket_reports[0]["kl_mean"])
        max_long_kl = max(b["kl_mean"] for b in bucket_reports[1:])
        drift_ratio = max_long_kl / short_kl
        if max_long_kl > th["kl_mean_max"] * 0.25 and drift_ratio > th["kl_bucket_drift_ratio_max"]:
            violations.append(
                f"long_vs_short_kl_drift_ratio={drift_ratio:.2f}x > {th['kl_bucket_drift_ratio_max']}x"
            )
    else:
        drift_ratio = 1.0

    n_all = len(common_pos)
    overall_top1 = total_agree / n_all
    if overall_top1 < th["top1_overall_min"]:
        violations.append(f"overall_top1={overall_top1:.4f} < {th['top1_overall_min']}")

    all_kls_s = sorted(all_kls)
    ppl_ref_all = math.exp(total_nll_ref / n_all)
    ppl_cand_all = math.exp(total_nll_cand / n_all)

    return {
        "tier": tier,
        "n_positions": n_all,
        "overall": {
            "kl_mean": sum(all_kls) / n_all,
            "kl_p99": all_kls_s[min(n_all - 1, int(n_all * 0.99))],
            "top1_match_rate": overall_top1,
            "high_conf_flips": total_high_conf_flips,
            "top5_drops": total_top5_drops,
            "ppl_ref": ppl_ref_all,
            "ppl_cand": ppl_cand_all,
            "rel_delta_ppl": abs(ppl_cand_all - ppl_ref_all) / max(1e-12, ppl_ref_all),
            "long_vs_short_kl_ratio": drift_ratio,
        },
        "buckets": bucket_reports,
        "violations": violations,
        "passed": len(violations) == 0,
        "verdict": "PASS" if len(violations) == 0 else "VETO_PRECISION",
    }


def compare_greedy_sequences(
    ref_tokens: Sequence[int],
    cand_tokens: Sequence[int],
    ref_margins: Sequence[float] | None = None,
    require_exact: bool = False,
    tier: str = "strict_fp32",
) -> dict[str, Any]:
    """Audit deterministic greedy token sequences (also used for MTP-ON vs MTP-OFF exact check).

    Anti-loophole rule (Gate 4 #5 & Gate 6): ANY non-exact divergence (including pos >= 64)
    requires `ref_margins` proof that the divergence step had margin < greedy_diverge_margin_max
    (and never silently passes when ref_margins is absent!).
    """
    min_len = min(len(ref_tokens), len(cand_tokens))
    if min_len == 0:
        raise ValueError("GATE_VETO_EMPTY: Empty greedy token sequence")

    first_div = None
    for i in range(min_len):
        if int(ref_tokens[i]) != int(cand_tokens[i]):
            first_div = i
            break
    if first_div is None and len(ref_tokens) != len(cand_tokens):
        first_div = min_len

    exact_match = first_div is None
    prefix_match = len(ref_tokens) if exact_match else first_div
    div_margin = None
    if not exact_match and ref_margins is not None and first_div is not None and first_div < len(ref_margins):
        div_margin = assert_scalar_finite(ref_margins[first_div], "div_margin")

    th = TIER_A_THRESHOLDS[tier]
    violations: list[str] = []
    if require_exact and not exact_match:
        violations.append(f"exact match required (e.g. MTP lossless) but diverged at token {first_div}")
    elif not exact_match:
        if div_margin is None:
            violations.append(
                f"diverged at token {first_div} without ref_margins proof (refusing silent pass)"
            )
        elif div_margin >= th["high_conf_margin"]:
            violations.append(
                f"high-confidence greedy divergence at token {first_div}: margin={div_margin:.4f} >= 0.25"
            )
        elif div_margin >= th["greedy_diverge_margin_max"]:
            violations.append(
                f"greedy divergence at token {first_div}: margin={div_margin:.4f} >= {th['greedy_diverge_margin_max']}"
            )

    return {
        "ref_len": len(ref_tokens),
        "cand_len": len(cand_tokens),
        "exact_match": exact_match,
        "first_divergence_pos": first_div,
        "prefix_match_len": prefix_match,
        "prefix_match_ratio": round(prefix_match / max(1, len(ref_tokens)), 6),
        "divergence_ref_margin": div_margin,
        "violations": violations,
        "passed": len(violations) == 0,
        "verdict": "PASS" if len(violations) == 0 else "VETO_GREEDY_DIVERGENCE",
    }


def compare_moe_routing(
    ref_experts: Sequence[Sequence[int]],
    cand_experts: Sequence[Sequence[int]],
    ref_boundary_margins: Sequence[float] | None = None,
    tier: str = "strict_fp32",
) -> dict[str, Any]:
    """Gate 4 Item 1b: verify MoE Top-K expert set exact agreement per token/layer."""
    if len(ref_experts) != len(cand_experts) or len(ref_experts) == 0:
        raise ValueError("GATE_VETO_MOE_LEN: Mismatched or empty MoE routing lists")
    th = TIER_A_THRESHOLDS[tier]
    exact = 0
    non_boundary_mismatches = 0
    for i, (re_list, ce_list) in enumerate(zip(ref_experts, cand_experts)):
        if set(re_list) == set(ce_list):
            exact += 1
        else:
            margin = ref_boundary_margins[i] if (ref_boundary_margins and i < len(ref_boundary_margins)) else 1.0
            assert_scalar_finite(margin, f"moe_margin_{i}")
            if margin >= th["moe_tie_margin"]:
                non_boundary_mismatches += 1
    rate = exact / len(ref_experts)
    passed = (rate >= th["moe_topk_match_min"]) and (non_boundary_mismatches == 0)
    return {
        "total_decisions": len(ref_experts),
        "exact_matches": exact,
        "match_rate": rate,
        "non_boundary_mismatches": non_boundary_mismatches,
        "passed": passed,
        "verdict": "PASS" if passed else "VETO_MOE_ROUTING",
    }


def verify_ngram_counterfactual(
    logits_with_ngram: Sequence[float],
    logits_without_or_perturbed: Sequence[float],
    io_read_bytes_delta: int | None = None,
    min_logit_shift: float = 1.0e-2,
    min_kl_shift: float = 1.0e-3,
    min_io_bytes: int = 4096,
) -> dict[str, Any]:
    """Gate 3.3 #2 & Gate 4 #8: Counterfactual / Canary proof that 40.96 GB N-gram is active.

    Asserts that disabling or perturbing the N-gram table produces a mathematically
    undeniable shift in output logits (max_abs_diff >= 1e-2 OR KL >= 1e-3), proving
    the engine actually reads and injects the 40.96 GB BF16 N-gram table.
    """
    cmp = compare_full_vocab_logits(
        logits_with_ngram, logits_without_or_perturbed, name="ngram_counterfactual"
    )
    shift_ok = (cmp["max_abs_err"] >= min_logit_shift) or (cmp["kl_ref_cand"] >= min_kl_shift)
    io_ok = True if io_read_bytes_delta is None else (io_read_bytes_delta >= min_io_bytes)
    passed = shift_ok and io_ok
    return {
        "max_abs_logit_diff": cmp["max_abs_err"],
        "rmse_logit_diff": cmp["rmse"],
        "kl_shift": cmp["kl_ref_cand"],
        "top1_changed": not cmp["top1_match"],
        "top1_with_ngram": cmp["top1_ref"],
        "top1_counterfactual": cmp["top1_cand"],
        "io_read_bytes_delta": io_read_bytes_delta,
        "shift_gate_ok": shift_ok,
        "io_gate_ok": io_ok,
        "passed": passed,
        "verdict": "PASS_NGRAM_ACTIVE" if passed else "VETO_NGRAM_BYPASSED",
    }


def create_sparse_zero_ngram_control_gguf(
    real_ngram_gguf: str | Path,
    control_output_path: str | Path,
    header_copy_bytes: int = 16384,
) -> dict[str, Any]:
    """Create a near-zero-disk-usage NTFS/POSIX sparse zero-payload copy of the 40.96 GB N-gram GGUF.

    Copies ONLY the valid GGUF metadata + tensor-info header (~few KB) and extends the file
    to the exact original byte size with sparse zeros (no physical 40.96 GB allocation on NTFS
    when sparse flag is set, and NEVER touches the immutable source N-gram file!).
    """
    import os
    import subprocess

    src = Path(real_ngram_gguf)
    dst = Path(control_output_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source N-gram GGUF missing: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("Refusing to overwrite source N-gram file!")

    total_size = src.stat().st_size
    # Read GGUF header (for single-tensor PLE GGUF, header + alignment padding is < 4 KiB;
    # inspect exact data_offset so we zero 100% of tensor payload and keep 100% of header!)
    with src.open("rb") as f:
        hdr_peek = f.read(min(header_copy_bytes, total_size))

    # Locate alignment / tensor data start (GGUF v3 single tensor alignment default 32 bytes;
    # we parse GGUF header precisely so we never accidentally copy non-zero tensor weights!)
    data_offset = _parse_gguf_data_offset(src)
    with src.open("rb") as f:
        exact_header = f.read(data_offset)

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    with dst.open("wb") as f:
        f.write(exact_header)

    sparse_enabled = False
    if os.name == "nt":
        # Mark NTFS sparse BEFORE extending length so Windows allocates zero disk clusters!
        rc = subprocess.run(
            ["fsutil", "sparse", "setflag", str(dst)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        sparse_enabled = rc.returncode == 0
        if not sparse_enabled:
            dst.unlink(missing_ok=True)
            raise RuntimeError("Failed to set NTFS sparse flag on control N-gram file; aborting to avoid 40.96 GB write")

    with dst.open("r+b") as f:
        f.truncate(total_size)

    return {
        "source_path": str(src),
        "control_path": str(dst),
        "logical_size_bytes": total_size,
        "header_bytes_copied": data_offset,
        "sparse_enabled": sparse_enabled,
    }


def _parse_gguf_data_offset(path: str | Path) -> int:
    """Minimal exact GGUF v2/v3 parser returning the byte offset where tensor data begins."""
    def read_str(f) -> str:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", errors="replace")

    scalar_sizes = {
        0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
        10: 8, 11: 8, 12: 8,
    }

    def skip_val(f, vtype: int) -> Any:
        if vtype in scalar_sizes:
            b = f.read(scalar_sizes[vtype])
            if vtype == 4:
                return struct.unpack("<I", b)[0]
            return None
        if vtype == 8:
            return read_str(f)
        if vtype == 9:
            elem_type, arr_len = struct.unpack("<IQ", f.read(12))
            if elem_type in scalar_sizes:
                f.seek(scalar_sizes[elem_type] * arr_len, 1)
            else:
                for _ in range(arr_len):
                    skip_val(f, elem_type)
            return None
        raise ValueError(f"Unsupported GGUF value type {vtype}")

    alignment = 32
    with Path(path).open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}")
        for _ in range(n_kv):
            key = read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = skip_val(f, vtype)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val
        for _ in range(n_tensors):
            _tname = read_str(f)
            (ndims,) = struct.unpack("<I", f.read(4))
            f.seek(8 * ndims + 4 + 8, 1)  # dims[ndims], ggml_type(u32), offset(u64)
        pos = f.tell()
        rem = pos % alignment
        return pos if rem == 0 else pos + (alignment - rem)


# ---------------------------------------------------------------------------
# Gate 4 Item 8 (#2 & #3): Exact Qwen4 PLE N-gram 10K Bit-Exact Verifier & Canary API
# ---------------------------------------------------------------------------

PLE_EOS_RESET_TOKEN_ID = 248044
PLE_HEAD_DIM = 128
PLE_ROW_BYTES_BF16 = PLE_HEAD_DIM * 2  # 256 bytes per head, 4096 bytes per token (16 heads)
PLE_MULTIPLIERS_U64 = (23703573157769, 20109073645365, 8052911324071)
PLE_HEAD_OFFSETS = (
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
)
PLE_HEAD_VOCAB_SIZES = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
)
_U64_MASK = (1 << 64) - 1


def compute_qwen4_ple_row_indices(tokens: Sequence[int], pos: int) -> list[int]:
    """Exact bit-for-bit Qwen4-35B-A3B PLE N-gram hash (source: qwen4exp.cpp / model_spec.json).

    Returns 16 row indices into per_layer_token_embd.weight [128, 160003584] BF16:
    heads 0..7 = 2-gram, heads 8..15 = 3-gram.
    Window resets on ple.eos_token_id=248044 (<|endoftext|>), never cut by token itself.
    """
    if pos < 0 or pos >= len(tokens):
        raise IndexError(f"pos={pos} out of range for len(tokens)={len(tokens)}")
    ctx = [int(tokens[pos]), PLE_EOS_RESET_TOKEN_ID, PLE_EOS_RESET_TOKEN_ID]
    cut = False
    for s in (1, 2):
        if cut or pos - s < 0:
            ctx[s] = PLE_EOS_RESET_TOKEN_ID
            cut = True
        else:
            prev_tok = int(tokens[pos - s])
            if prev_tok == PLE_EOS_RESET_TOKEN_ID:
                ctx[s] = PLE_EOS_RESET_TOKEN_ID
                cut = True
            else:
                ctx[s] = prev_tok

    # u64 wrap-around multiply + XOR across n=2 and n=3
    t0 = ((ctx[0] & _U64_MASK) * PLE_MULTIPLIERS_U64[0]) & _U64_MASK
    t1 = ((ctx[1] & _U64_MASK) * PLE_MULTIPLIERS_U64[1]) & _U64_MASK
    t2 = ((ctx[2] & _U64_MASK) * PLE_MULTIPLIERS_U64[2]) & _U64_MASK
    mixed_2 = t0 ^ t1
    mixed_3 = mixed_2 ^ t2

    rows: list[int] = []
    for h in range(8):
        rows.append(int((mixed_2 % PLE_HEAD_VOCAB_SIZES[h]) + PLE_HEAD_OFFSETS[h]))
    for h in range(8, 16):
        rows.append(int((mixed_3 % PLE_HEAD_VOCAB_SIZES[h]) + PLE_HEAD_OFFSETS[h]))
    return rows


def read_ple_token_bf16_bytes(ngram_gguf_path: str | Path, tokens: Sequence[int], pos: int, data_offset: int | None = None) -> tuple[list[int], bytes]:
    """Read the exact 4,096 raw BF16 bytes (16 heads x 256 B) for token `pos` from 40.96 GB GGUF."""
    off = data_offset if data_offset is not None else _parse_gguf_data_offset(ngram_gguf_path)
    rows = compute_qwen4_ple_row_indices(tokens, pos)
    chunks = bytearray(16 * PLE_ROW_BYTES_BF16)
    with Path(ngram_gguf_path).open("rb") as f:
        for h, row_idx in enumerate(rows):
            f.seek(off + row_idx * PLE_ROW_BYTES_BF16)
            data = f.read(PLE_ROW_BYTES_BF16)
            if len(data) != PLE_ROW_BYTES_BF16:
                raise IOError(f"Short read on PLE row {row_idx}: got {len(data)} bytes")
            chunks[h * PLE_ROW_BYTES_BF16 : (h + 1) * PLE_ROW_BYTES_BF16] = data
    return rows, bytes(chunks)


def verify_ngram_10k_bit_exact(
    ngram_gguf_path: str | Path,
    candidate_fetch_fn,
    n_sequences: int = 10000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Gate 4 Item 8 #2: Verify >= 10,000 random token sequences match 0 ULP (exact raw BF16 bytes).

    `candidate_fetch_fn(tokens, pos)` must return `(rows_16, raw_4096_bf16_bytes)` from the
    candidate native engine (or repacked table). Zero byte/ULP mismatch tolerated.
    """
    import random

    rng = random.Random(seed)
    data_offset = _parse_gguf_data_offset(ngram_gguf_path)
    idx_mismatches = 0
    byte_mismatches = 0
    with Path(ngram_gguf_path).open("rb") as f:
        for i in range(n_sequences):
            # Include periodic EOS=248044 edge cases so window-reset logic is thoroughly audited!
            seq_len = rng.randint(1, 6)
            seq = [
                PLE_EOS_RESET_TOKEN_ID if (rng.random() < 0.08) else rng.randint(0, 248319)
                for _ in range(seq_len)
            ]
            pos = seq_len - 1
            ref_rows = compute_qwen4_ple_row_indices(seq, pos)
            ref_buf = bytearray(16 * PLE_ROW_BYTES_BF16)
            for h, row_idx in enumerate(ref_rows):
                f.seek(data_offset + row_idx * PLE_ROW_BYTES_BF16)
                ref_buf[h * PLE_ROW_BYTES_BF16 : (h + 1) * PLE_ROW_BYTES_BF16] = f.read(PLE_ROW_BYTES_BF16)
            cand_rows, cand_bytes = candidate_fetch_fn(seq, pos)
            if list(cand_rows) != ref_rows:
                idx_mismatches += 1
            if bytes(cand_bytes) != bytes(ref_buf):
                byte_mismatches += 1
    passed = (idx_mismatches == 0) and (byte_mismatches == 0) and (n_sequences >= 10000)
    return {
        "n_sequences": n_sequences,
        "index_mismatches": idx_mismatches,
        "bf16_0ulp_byte_mismatches": byte_mismatches,
        "passed": passed,
        "verdict": "PASS_0ULP" if passed else "VETO_NGRAM_MISMATCH",
    }


def build_ngram_canary_perturbation_spec(
    prompt_tokens: Sequence[int],
    target_pos: int = -1,
    canary_bf16_u16: int = 0x3F80,  # +1.0 in BF16 (strong deterministic canary signal)
) -> dict[str, Any]:
    """Gate 6 #3 Canary Perturbation Interface for future native engine & red-team audit.

    Computes the exact 16 PLE row indices accessed at `target_pos` of `prompt_tokens`
    so a red-team canary probe can perturb a single row (in-memory overlay or sparse copy)
    and verify exact deterministic propagation into `ple_embd` and final logits!
    """
    pos = len(prompt_tokens) + target_pos if target_pos < 0 else target_pos
    rows = compute_qwen4_ple_row_indices(prompt_tokens, pos)
    return {
        "schema": "qwen4_ngram_canary_spec_v1",
        "prompt_len": len(prompt_tokens),
        "target_pos": pos,
        "target_token": int(prompt_tokens[pos]),
        "ple_rows_16": rows,
        "primary_canary_head": 0,
        "primary_canary_row": rows[0],
        "canary_bf16_u16": canary_bf16_u16,
        "canary_byte_offset_in_tensor": rows[0] * PLE_ROW_BYTES_BF16,
        "expected_min_logit_shift": 1.0e-2,
    }
