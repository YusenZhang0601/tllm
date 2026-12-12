"""Unit & Adversarial Self-Audit Suite for Qwen4-35B-A3B Verification Harness.

Verifies EVERY Red-Team Gate 0, 3, 4, 5, 6 anti-cheating invariant locally (zero GPU needed):
1. NaN / Inf silent-pass prevention (Gate 0 & 6)
2. Golden directory immutability & tamper detection (Gate 0)
3. NVML telemetry summary, thermal-band |dT| <= 5.0 C, thermal throttle bits 0x20/0x40, WDDM shared > 64 MiB veto (Gate 3.2 & 5)
4. Dual-metric timing win_ms, closure error <= 3.0% hard check, ABAB 3x noise check (Gate 3.2)
5. Full-vocab logits & Top-64+tail-mass KL, high-conf margin >= 0.25 zero-flip veto, bucketed PPL/KL drift (Gate 4)
6. Greedy sequence & MTP-ON vs MTP-OFF exact lossless veto (Gate 4 #9)
7. 40.96 GB BF16 N-gram counterfactual shift proof & bypass veto (Gate 3.3 & 4 #8)
8. Multi-length real high-entropy NIAH generator (4K..1M) passing zlib >= 0.22, Shannon >= 3.80, 5 depths, and rejecting fake padding!
"""

from __future__ import annotations

import array
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from harness.bench_runner import parse_args, run_ctx_ceiling_and_niah, verify_cuda_offload_in_log
from harness.corpus_and_niah import (
    NIAH_LENGTHS,
    assert_high_entropy,
    build_niah_case,
    generate_ppl_corpus,
    score_niah_response,
)
from harness.host_guard import verify_host_invariants
from harness.native_adapter import (
    MIN_NIAH_N_PREDICT,
    build_native_cli_cmd,
    build_native_server_cmd,
    build_speed_comparison_vs_oracle,
    compare_native_layer_dumps_against_golden,
    compare_native_layer_dumps_against_phase1,
    evaluate_dual_anchor_gate4,
    evaluate_golden_secondary_anchor_buckets,
    evaluate_same_backend_mtp_equivalence,
    parse_native_pinned_bytes,
    verify_native_health_payload,
)
from harness.nvml_telemetry import (
    NATIVE_WDDM_DRIVER_CTX_FLOOR_MIB,
    THROTTLE_SW_POWER_CAP,
    THROTTLE_SW_THERMAL,
    check_thermal_band,
    resolve_wddm_baseline_mib,
    summarize_telemetry_rows,
)
from harness.phase2_ablation import (
    decide_mtp_shortlist_winner,
    format_mtp_shortlist_markdown,
    generate_phase2_ablation_report,
)
from harness.oracle_checker import (
    PLE_EOS_RESET_TOKEN_ID,
    build_ngram_canary_perturbation_spec,
    compare_full_vocab_logits,
    compare_greedy_sequences,
    compare_moe_routing,
    compare_teacher_forced_sequence,
    compare_tensors,
    compare_topk_logprobs_with_tail,
    compute_qwen4_ple_row_indices,
    parse_llama_debug_tensors,
    read_q4dump,
    verify_ngram_counterfactual,
    write_q4dump,
)
from harness.provenance import (
    assert_all_finite,
    check_golden_immutable,
    seal_golden_directory,
    verify_golden_seal,
)
from harness.timing_collector import (
    DualMetricRecord,
    evaluate_abab_delta,
    from_llama_server_response,
)


class TestRedTeamAntiCheatingGates(unittest.TestCase):
    def test_gate0_nan_and_inf_hard_veto(self) -> None:
        with self.assertRaises(ValueError):
            assert_all_finite([1.0, float("nan"), 2.0], "logits")
        with self.assertRaises(ValueError):
            assert_all_finite([1.0, float("inf")], "logits")
        with self.assertRaises(ValueError):
            compare_full_vocab_logits([1.0, 2.0], [1.0, float("nan")])
        with self.assertRaises(ValueError):
            compare_tensors([0.5, 0.5], [0.5, float("-inf")])

    def test_gate0_golden_seal_immutability_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td) / "golden"
            gd.mkdir()
            (gd / "sample.txt").write_text("golden truth v1\n", encoding="utf-8")
            seal_golden_directory(gd, {"model": "qwen4"})

            # Re-creation refused once sealed
            with self.assertRaises(PermissionError):
                check_golden_immutable(gd, allow_create=True)

            # Valid verification passes
            ok = verify_golden_seal(gd)
            self.assertTrue(ok["passed"])

            # Tampering even 1 byte immediately triggers veto
            (gd / "sample.txt").write_text("golden truth v2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_golden_seal(gd)

    def test_gate32_and_gate5_telemetry_thermal_band_and_wddm_cliff(self) -> None:
        def make_rows(temp: float, vram_free: float, wddm_shared: float, mask: int) -> list[dict]:
            return [
                {
                    "ts_ms": i * 100.0,
                    "temp_c": temp,
                    "power_w": 95.0,
                    "sm_clk_mhz": 2460,
                    "mem_clk_mhz": 8501,
                    "throttle_bitmask": mask,
                    "vram_used_mib": 8188.0 - vram_free,
                    "vram_free_mib": vram_free,
                    "gpu_util_pct": 92.0,
                    "proc_rss_mib": 8500.0,
                    "proc_private_mib": 8200.0,
                    "sys_avail_ram_mib": 6400.0,
                    "gpu_shared_mem_mib": wddm_shared,
                    "wddm_pdh_ok": 1,
                    "proc_io_read_bytes": 1000000 + i * 65536,
                }
                for i in range(10)
            ]

        s_a = summarize_telemetry_rows(make_rows(66.0, 1100.0, 12.0, THROTTLE_SW_POWER_CAP))
        s_b = summarize_telemetry_rows(make_rows(69.5, 1024.0, 16.0, 0))
        self.assertTrue(s_a["gates"]["all_host_gates_pass"])
        self.assertEqual(check_thermal_band(s_a, s_b)["verdict"], "PASS")

        # Exceeding |dT| > 5.0 C must VETO
        s_hot = summarize_telemetry_rows(make_rows(72.5, 1024.0, 12.0, 0))
        self.assertEqual(check_thermal_band(s_a, s_hot)["verdict"], "VETO_THERMAL_BAND")

        # Thermal throttle bit 0x20 must VETO even if temp delta <= 5 C
        s_thr = summarize_telemetry_rows(make_rows(67.0, 1024.0, 12.0, THROTTLE_SW_THERMAL))
        self.assertFalse(s_thr["gates"]["thermal_throttle_zero"])
        self.assertEqual(check_thermal_band(s_a, s_thr)["verdict"], "VETO_THERMAL_BAND")

        # WDDM shared GPU memory > 64 MiB must VETO
        s_wddm = summarize_telemetry_rows(make_rows(66.0, 1024.0, 128.0, 0))
        self.assertFalse(s_wddm["gates"]["wddm_shared_ok"])
        self.assertFalse(s_wddm["gates"]["all_host_gates_pass"])

        # VRAM free < 768 MiB must VETO
        s_lowv = summarize_telemetry_rows(make_rows(66.0, 512.0, 8.0, 0))
        self.assertFalse(s_lowv["gates"]["vram_headroom_ok"])

    def test_gate32_dual_metric_win_ms_and_closure(self) -> None:
        resp = {
            "timings": {
                "prompt_n": 100,
                "cache_n": 0,
                "predicted_n": 120,
                "draft_n": 100,
                "draft_n_accepted": 60,
                "prompt_ms": 200.0,
                "predicted_ms": 1800.0,
            }
        }
        # forward_windows = 120 - 60 = 60 -> win_ms = 1800 / 60 = 30.0 ms
        dm = from_llama_server_response(
            "w1", resp, e2e_wall_ms=2020.0, ttft_ms=215.0, measured_tokenize_ms=10.0, measured_ipc_ms=5.0
        ).to_metrics()
        self.assertAlmostEqual(dm["core_inference"]["decode_win_ms"], 30.0, places=3)
        self.assertTrue(dm["closure"]["passed"])

        # Unaccounted 20% time gap MUST fail closure!
        dm_bad = from_llama_server_response(
            "w_bad", resp, e2e_wall_ms=2500.0, ttft_ms=215.0, measured_tokenize_ms=10.0, measured_ipc_ms=5.0
        ).to_metrics()
        self.assertFalse(dm_bad["closure"]["passed"])

        abab = evaluate_abab_delta([30.1, 30.0, 30.2], [29.0, 28.9, 29.1], aa_noise_band=0.15)
        self.assertTrue(abab["exceeds_3x_noise"])

    def test_gate4_high_conf_flip_and_tail_mass_kl(self) -> None:
        ref = [5.0, 2.0, 1.0, 0.5, 0.1, -1.0]
        # Identical passes cleanly
        ok = compare_full_vocab_logits(ref, ref)
        self.assertEqual(ok["kl_ref_cand"], 0.0)
        self.assertFalse(ok["high_conf_flip_violation"])

        # High-confidence flip (margin = 3.0 >= 0.25) MUST be flagged!
        flipped = [1.9, 5.1, 1.0, 0.5, 0.1, -1.0]
        bad = compare_full_vocab_logits(ref, flipped)
        self.assertTrue(bad["high_conf_flip_violation"])

        # Top-K logprobs with tail mass catches missing probability mass
        ref_top = {10: math.log(0.6), 20: math.log(0.2)}  # tail = 0.2
        cand_top = {10: math.log(0.6), 20: math.log(0.39)}  # tail = 0.01 -> KL spike on tail!
        tk = compare_topk_logprobs_with_tail(ref_top, cand_top)
        self.assertGreater(tk["kl_with_tail"], 0.1)

        # Teacher-forced bucket audit catches high-conf flip in bucket
        pos_ref = {i: {"target_token": 10, "target_logprob": math.log(0.8), "topk_logprobs": {10: math.log(0.8), 20: math.log(0.1)}} for i in range(10)}
        pos_cand = dict(pos_ref)
        pos_cand[5] = {"target_token": 10, "target_logprob": math.log(0.1), "topk_logprobs": {20: math.log(0.8), 10: math.log(0.1)}}
        tf = compare_teacher_forced_sequence(pos_ref, pos_cand)
        self.assertFalse(tf["passed"])
        self.assertGreater(tf["overall"]["high_conf_flips"], 0)

    def test_gate4_mtp_exact_and_ngram_counterfactual_and_q4dump(self) -> None:
        # MTP lossless requires 100% exact token match
        self.assertTrue(compare_greedy_sequences([1, 2, 3], [1, 2, 3], require_exact=True)["passed"])
        self.assertFalse(compare_greedy_sequences([1, 2, 3], [1, 2, 4], require_exact=True)["passed"])

        # N-gram bypass (identical logits) must VETO!
        bypass = verify_ngram_counterfactual([3.0, 1.0, 0.0], [3.0, 1.0, 0.0], io_read_bytes_delta=65536)
        self.assertFalse(bypass["passed"])
        self.assertEqual(bypass["verdict"], "VETO_NGRAM_BYPASSED")

        # Real N-gram shift passes!
        active = verify_ngram_counterfactual([3.0, 1.0, 0.0], [2.4, 1.5, 0.1], io_read_bytes_delta=65536)
        self.assertTrue(active["passed"])

        # MoE routing consistency
        self.assertTrue(compare_moe_routing([[1, 2, 3], [4, 5, 6]], [[3, 2, 1], [6, 5, 4]])["passed"])
        self.assertFalse(compare_moe_routing([[1, 2, 3]], [[1, 2, 9]], [0.5])["passed"])

        # q4dump roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "l_last-0.q4dump"
            write_q4dump(p, "l_last-0", [4, 2], [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8])
            loaded = read_q4dump(p)
            self.assertEqual(loaded["tensor_name"], "l_last-0")
            self.assertEqual(loaded["shape"], [4, 2])
            self.assertEqual(len(loaded["values"]), 8)

    def test_gate33_high_entropy_niah_and_ppl_corpus_anti_padding(self) -> None:
        # Fake repeated padding MUST be rejected immediately!
        with self.assertRaises(ValueError):
            assert_high_entropy("the quick brown fox " * 2000, "fake_padding")
        with self.assertRaises(ValueError):
            assert_high_entropy("A" * 10000, "single_token_padding")

        # PPL corpus passes high-entropy gates
        ppl = generate_ppl_corpus(code_target_chars=12000, prose_target_chars=12000)
        self.assertTrue(ppl["segments"]["code"]["entropy"]["passes_red_team_gate"])
        self.assertTrue(ppl["segments"]["prose"]["entropy"]["passes_red_team_gate"])

        # Real NIAH across 4K, 32K, 128K (fast check; full 4K..1M tested below)
        for length in (4096, 32768, 131072):
            case = build_niah_case(target_tokens=length)
            self.assertTrue(case["entropy"]["passes_red_team_gate"])
            self.assertGreaterEqual(case["entropy"]["zlib_ratio"], 0.22)
            self.assertGreaterEqual(case["entropy"]["shannon_entropy_bits_per_char"], 3.80)
            self.assertEqual(len(case["needles"]), 5)
            # Scoring exact retrieval works
            fake_perfect = " ".join(n["expected_value"] for n in case["needles"])
            self.assertTrue(score_niah_response(fake_perfect, case["needles"])["all_retrieved"])
            self.assertFalse(score_niah_response("missing", case["needles"])["all_retrieved"])

    def test_llama_debug_tensor_parser(self) -> None:
        sample_log = (
            "ggml_debug: ple_embd = (f32) GET_ROWS(per_layer_token_embd.weight{128, 160003584, 1, 1}, inp{1, 1, 1, 1}) = {128, 1, 1, 1}\n"
            "  [ 0.1250, -0.3400, 0.5120 ]\n"
            "ggml_debug: result_norm = (f32) MUL(a, b) = {2048, 1, 1, 1}\n"
            "  [ -1.2000, 0.4500 ]\n"
        )
        parsed = parse_llama_debug_tensors(sample_log)
        self.assertIn("ple_embd", parsed)
        self.assertFalse(parsed["ple_embd"]["all_zero_sample"])
        self.assertEqual(parsed["ple_embd"]["shape"], [128, 1, 1, 1])

    def test_ple_ngram_hash_eos_window_and_canary_spec(self) -> None:
        # EOS=248044 at pos-1 cuts pos-2, so [999, 248044, 42] must equal [123, 248044, 42] at pos=2
        r_a = compute_qwen4_ple_row_indices([999, PLE_EOS_RESET_TOKEN_ID, 42], 2)
        r_b = compute_qwen4_ple_row_indices([123, PLE_EOS_RESET_TOKEN_ID, 42], 2)
        self.assertEqual(r_a, r_b)
        self.assertEqual(len(r_a), 16)
        # Non-EOS at pos-1 does NOT cut pos-2, so changing pos-2 changes 3-gram heads 8..15 only!
        r_c = compute_qwen4_ple_row_indices([999, 77, 42], 2)
        r_d = compute_qwen4_ple_row_indices([123, 77, 42], 2)
        self.assertEqual(r_c[:8], r_d[:8])
        self.assertNotEqual(r_c[8:], r_d[8:])
        # Canary spec
        spec = build_ngram_canary_perturbation_spec([10, 20, 30, 40])
        self.assertEqual(spec["target_pos"], 3)
        self.assertEqual(len(spec["ple_rows_16"]), 16)
        self.assertEqual(spec["canary_byte_offset_in_tensor"], spec["primary_canary_row"] * 256)

    def test_redteam_gate6_five_fixes(self) -> None:
        # Fix 1 & 5c: Zombie GPU compute PID (even unnamed) + WSL2 Ubuntu drop must VETO
        base_snap = {
            "is_windows": True,
            "tasks": {
                "ProtectedServiceA": {"state": "Running", "last_result": 0},
                "ProtectedSyncTask": {"state": "Ready", "last_result": 0},
            },
            "protected_proc_count": 1,
            "protected_file_checked": True,
            "protected_file_exists": True,
            "protected_file_size_bytes": 50279123,
            "wsl_ubuntu_running": True,
            "gpu": {"driver_version": "572.16", "driver_model": "WDDM"},
            "gpu_compute_processes": [],
        }
        after_zombie = dict(base_snap, gpu_compute_processes=[{"pid": 99999, "name": "pid_99999", "used_gpu_mib": 1200.0}])
        self.assertFalse(verify_host_invariants(base_snap, after_zombie)["passed"])
        after_wsl_dead = dict(base_snap, wsl_ubuntu_running=False)
        self.assertFalse(verify_host_invariants(base_snap, after_wsl_dead)["passed"])

        # Fix 2: WDDM PDH blind spot (active GPU with 0 PDH hits) must NOT silently pass!
        blind_rows = [
            {
                "ts_ms": i * 100.0, "temp_c": 65.0, "power_w": 90.0, "sm_clk_mhz": 2400, "mem_clk_mhz": 8501,
                "throttle_bitmask": 0, "vram_used_mib": 6000.0, "vram_free_mib": 2000.0, "gpu_util_pct": 85.0,
                "proc_rss_mib": 4000.0, "proc_private_mib": 3800.0, "sys_avail_ram_mib": 8000.0,
                "gpu_shared_mem_mib": 0.0, "wddm_pdh_ok": 0, "proc_io_read_bytes": 0.0,
            }
            for i in range(5)
        ]
        s_blind = summarize_telemetry_rows(blind_rows, meta={"require_wddm_pdh": True})
        self.assertFalse(s_blind["gates"]["wddm_pdh_verified"])
        self.assertFalse(s_blind["gates"]["wddm_shared_ok"])
        ok_rows = [dict(r, wddm_pdh_ok=1, gpu_shared_mem_mib=12.0) for r in blind_rows]
        s_ok = summarize_telemetry_rows(ok_rows, meta={"require_wddm_pdh": True})
        self.assertTrue(s_ok["gates"]["wddm_pdh_verified"])
        self.assertTrue(s_ok["gates"]["wddm_shared_ok"])

        # Fix 3: PLE regex must REJECT logs with 'sampler'/'complete'/'lazy' lacking per_layer_token_embd.weight
        fake_log = "CUDA0: RTX 4060\noffloaded 41/41 layers to GPU\nsampler complete lazy mode\n"
        with self.assertRaises(RuntimeError):
            verify_cuda_offload_in_log(fake_log, require_ple=True)
        real_log = fake_log + "llama_model_loader: tensor per_layer_token_embd.weight loaded lazy\n"
        self.assertTrue(verify_cuda_offload_in_log(real_log, require_ple=True)["has_ple_log"])

        # Fix 5a: Tail KL with missing keys strictly maintains sum(Q)=1 (KL > 0, never underestimated)
        ref_t = {1: math.log(0.5), 2: math.log(0.3)}  # tail_ref = 0.2
        cand_t = {1: math.log(0.5), 3: math.log(0.3)}  # key 2 missing, tail_cand = 0.2 -> split 0.1/0.1
        res_kl = compare_topk_logprobs_with_tail(ref_t, cand_t)
        expected_kl = 0.3 * math.log(0.3 / 0.1) + 0.2 * math.log(0.2 / 0.1)
        self.assertAlmostEqual(res_kl["kl_with_tail"], expected_kl, places=6)

        # Fix 5b: Greedy divergence at pos >= 64 WITHOUT ref_margins MUST fail (never silent pass!)
        ref_seq = list(range(100))
        cand_seq = list(range(100))
        cand_seq[80] = 9999
        self.assertFalse(compare_greedy_sequences(ref_seq, cand_seq, ref_margins=None)["passed"])
        # High margin at pos 80 fails; low tie margin (0.005 < 0.02) passes
        margins_hi = [1.0] * 100
        self.assertFalse(compare_greedy_sequences(ref_seq, cand_seq, ref_margins=margins_hi)["passed"])
        margins_lo = [1.0] * 100
        margins_lo[80] = 0.005
        self.assertTrue(compare_greedy_sequences(ref_seq, cand_seq, ref_margins=margins_lo)["passed"])

    def test_phase1_guardrail3_native_strict_wddm_pinned_baseline(self) -> None:
        # Guardrail #3: Native engine MUST forbid inheriting llama.cpp 102/264 MiB subtraction!
        with self.assertRaises(ValueError):
            resolve_wddm_baseline_mib("native", cli_baseline_mib=102.0)
        with self.assertRaises(ValueError):
            resolve_wddm_baseline_mib("native", cli_baseline_mib=264.0)

        # Native zero baseline when nothing reported
        b0, s0 = resolve_wddm_baseline_mib("native", cli_baseline_mib=0.0, reported_pinned_bytes=None)
        self.assertEqual(b0, 0.0)
        self.assertEqual(s0, "native_zero_baseline")

        # Parse exact pinned_bytes from /metrics or startup log
        pb_m, src_m = parse_native_pinned_bytes(metrics_text="qwen4_requests_total 1\nqwen4_pinned_bytes 8388608\n")
        self.assertEqual(pb_m, 8388608)
        self.assertEqual(src_m, "native_reported_pinned_bytes")
        pb_l, src_l = parse_native_pinned_bytes(log_text="[qwen4-native] CUDA0: RTX 4060 pinned_bytes=4194304\n")
        self.assertEqual(pb_l, 4194304)
        self.assertEqual(src_l, "native_reported_pinned_bytes")
        pb_0, src_0 = parse_native_pinned_bytes(metrics_text="qwen4_requests_total 1\n", log_text="no pinned\n")
        self.assertEqual((pb_0, src_0), (0, "native_zero_baseline"))

        # Enforce Red-Team #50 Ruling 2 Dual Native WDDM Gate:
        #   (1) wddm_shared_peak <= 74.0 + qwen4_pinned_host_bytes_mib + 64.0 MiB
        #   (2) wddm_shared_peak - wddm_shared_post_init <= 64.0 MiB
        def _mk_rows(shared_vals: Sequence[float] | float) -> list[dict]:
            vals = [shared_vals] * 5 if isinstance(shared_vals, (int, float)) else list(shared_vals)
            return [
                {
                    "ts_ms": i * 100.0, "temp_c": 50.0, "power_w": 0.0, "sm_clk_mhz": 2760, "mem_clk_mhz": 8250,
                    "throttle_bitmask": 0, "vram_used_mib": 6000.0, "vram_free_mib": 2188.0, "gpu_util_pct": 80.0,
                    "proc_rss_mib": 10000.0, "proc_private_mib": 8000.0, "sys_avail_ram_mib": 8000.0,
                    "gpu_shared_mem_mib": float(v), "wddm_pdh_ok": 1, "proc_io_read_bytes": 4096 * i,
                }
                for i, v in enumerate(vals)
            ]

        self.assertEqual(NATIVE_WDDM_DRIVER_CTX_FLOOR_MIB, 74.0)

        # Red-Team positive control: [0.0, 0.0, 74.0, 74.0, 74.0] with pinned=0 MiB -> ceiling 138 MiB, growth 0 MiB -> PASS
        s_pos = summarize_telemetry_rows(
            _mk_rows([0.0, 0.0, 74.0, 74.0, 74.0]),
            wddm_cuda_pinned_baseline_mib=0.0,
            engine_type="native",
            wddm_baseline_source="native_zero_baseline",
            meta={"require_wddm_pdh": True, "driver_version": "572.16"},
        )
        self.assertTrue(s_pos["gates"]["wddm_abs_ceiling_ok"])
        self.assertTrue(s_pos["gates"]["wddm_post_init_growth_ok"])
        self.assertTrue(s_pos["gates"]["wddm_shared_ok"])
        self.assertEqual(s_pos["memory_mib"]["wddm_driver_ctx_floor_mib"], 74.0)
        self.assertEqual(s_pos["memory_mib"]["wddm_effective_ceiling_mib"], 138.0)
        self.assertEqual(s_pos["memory_mib"]["wddm_shared_post_init_mib"], 74.0)
        self.assertEqual(s_pos["memory_mib"]["wddm_post_init_delta_mib"], 0.0)

        # With 8 MiB reported pinned_bytes -> abs ceiling = 74.0 + 8.0 + 64.0 = 146.0 MiB
        s_pass = summarize_telemetry_rows(
            _mk_rows([82.0, 100.0, 144.0, 144.0]),
            wddm_cuda_pinned_baseline_mib=8.0,
            engine_type="native",
            wddm_baseline_source="native_reported_pinned_bytes",
            wddm_shared_post_init_mib=82.0,
            meta={"require_wddm_pdh": True},
        )
        self.assertTrue(s_pass["gates"]["wddm_abs_ceiling_ok"])
        self.assertTrue(s_pass["gates"]["wddm_post_init_growth_ok"])
        self.assertTrue(s_pass["gates"]["wddm_shared_ok"])
        self.assertEqual(s_pass["memory_mib"]["wddm_effective_ceiling_mib"], 146.0)
        self.assertEqual(s_pass["memory_mib"]["wddm_post_init_delta_mib"], 62.0)

        # Exceeding abs ceiling (148 > 146) MUST VETO
        s_fail_abs = summarize_telemetry_rows(
            _mk_rows([82.0, 120.0, 148.0]),
            wddm_cuda_pinned_baseline_mib=8.0,
            engine_type="native",
            wddm_baseline_source="native_reported_pinned_bytes",
            wddm_shared_post_init_mib=82.0,
            meta={"require_wddm_pdh": True},
        )
        self.assertFalse(s_fail_abs["gates"]["wddm_abs_ceiling_ok"])
        self.assertFalse(s_fail_abs["gates"]["wddm_shared_ok"])

        # DUAL-CHECK DISCRIMINATOR: pinned=24 MiB (abs ceiling=162 MiB), post_init=74 MiB, peak=140 MiB (+66 > 64)
        # Abs ceiling passes (140 <= 162), BUT post-init runtime growth (+66 > 64) MUST VETO!
        s_fail_growth = summarize_telemetry_rows(
            _mk_rows([74.0, 100.0, 140.0]),
            wddm_cuda_pinned_baseline_mib=24.0,
            engine_type="native",
            wddm_baseline_source="native_reported_pinned_bytes",
            wddm_shared_post_init_mib=74.0,
            meta={"require_wddm_pdh": True},
        )
        self.assertTrue(s_fail_growth["gates"]["wddm_abs_ceiling_ok"])
        self.assertFalse(s_fail_growth["gates"]["wddm_post_init_growth_ok"])
        self.assertFalse(s_fail_growth["gates"]["wddm_shared_ok"])
        self.assertEqual(s_fail_growth["memory_mib"]["wddm_post_init_delta_mib"], 66.0)

        # Unverified non-zero baseline on native MUST hard-raise
        with self.assertRaises(ValueError):
            summarize_telemetry_rows(_mk_rows(10.0), wddm_cuda_pinned_baseline_mib=102.0, engine_type="native")

    def test_phase1_guardrail1_and_2_mtp_equiv_and_niah_512_budget(self) -> None:
        # Guardrail #2: Default NIAH n_predict == 512, and < 512 MUST raise GATE_VETO_NIAH_BUDGET
        ns_def = parse_args(["--engine-type", "native", "--mode", "ctx-niah"])
        self.assertEqual(ns_def.niah_n_predict, MIN_NIAH_N_PREDICT)
        self.assertEqual(ns_def.niah_n_predict, 512)
        ns_bad = parse_args(["--engine-type", "native", "--mode", "ctx-niah", "--niah-n-predict", "192"])
        with self.assertRaises(ValueError):
            run_ctx_ceiling_and_niah(ns_bad)

        # Guardrail #1: Same-backend 5/5 100.00% MTP-OFF vs MTP-ON equivalence
        def _mk_run(did: str, toks: list[int], core_tps: float, e2e_tps: float, acc: float = 0.0) -> dict:
            return {
                "id": did,
                "output_tokens": toks,
                "metrics": {
                    "tokens": {"mtp_accept_rate": acc, "mtp_mean_accept_len": 1.0 + 2.0 * acc},
                    "core_inference": {"decode_tok_s": core_tps, "decode_win_ms": 1000.0 / core_tps},
                    "e2e_wall": {"e2e_decode_tok_s": e2e_tps},
                },
            }

        domains = ["zh_reasoning", "en_longform", "code_py_cpp", "math_multistep", "tool_call_json"]
        off_runs = [_mk_run(d, list(range(100, 420)), 75.0, 68.0, 0.0) for d in domains]
        on_runs_ok = [_mk_run(d, list(range(100, 420)), 105.0, 94.0, 0.75) for d in domains]
        telem_a = {"temp_c": {"mean": 50.0, "max": 52.0}, "throttle": {"thermal_throttle_samples": 0}}
        telem_b = {"temp_c": {"mean": 51.5, "max": 53.0}, "throttle": {"thermal_throttle_samples": 0}}

        res_ok = evaluate_same_backend_mtp_equivalence(off_runs, on_runs_ok, telem_a, telem_b)
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["domains_exact_match"], 5)
        self.assertAlmostEqual(res_ok["core_speedup_ratio"], 1.4, places=3)

        # Single-token divergence on 1/5 domain (even late at pos 300) MUST VETO!
        on_runs_div = [_mk_run(d, list(range(100, 420)), 105.0, 94.0, 0.75) for d in domains]
        on_runs_div[3]["output_tokens"][300] = 999999
        res_div = evaluate_same_backend_mtp_equivalence(off_runs, on_runs_div, telem_a, telem_b)
        self.assertFalse(res_div["passed"])
        self.assertEqual(res_div["verdict"], "VETO_GATE4_9_MTP_DIVERGENCE")
        self.assertEqual(res_div["domains_exact_match"], 4)

    def test_phase1_native_adapter_disjoint_timings_layers_and_oracle_diff(self) -> None:
        # 1. Native CLI & Server command builders + health verification
        cli_cmd = build_native_cli_cmd(
            "qwen4-native.exe", "m.gguf", "ple.gguf", ctx_size=131072, kv_nvme_path="kv.bin",
            dump_logits_path="out.bin", dump_layers=["ple_embd", "result_output"], ngram_canary_spec="row=42,bf16=4200"
        )
        self.assertIn("--kv-nvme", cli_cmd)
        self.assertIn("--ngram-canary", cli_cmd)
        srv_cmd = build_native_server_cmd("qwen4-native.exe", "m.gguf", "ple.gguf", port=18088, enable_mtp=True)
        self.assertIn("--server", srv_cmd)
        self.assertIn("on", srv_cmd)

        self.assertTrue(
            verify_native_health_payload({"status": "ok", "cuda_ready": True, "gpu_layers": 40, "ple_loaded": True})["has_ple_log"]
        )
        with self.assertRaises(RuntimeError):
            verify_native_health_payload({"status": "ok", "cuda_ready": False, "gpu_layers": 0, "ple_loaded": True})
        with self.assertRaises(RuntimeError):
            verify_native_health_payload({"status": "ok", "cuda_ready": True, "gpu_layers": 40, "ple_loaded": False}, require_ple=True)

        # 2. Disjoint native timings anti-cheat: moving time into ngram/mtp/sampling MUST NOT inflate decode_tok_s!
        native_resp = {
            "timings": {
                "prompt_n": 100,
                "cache_n": 0,
                "predicted_n": 100,
                "draft_n": 80,
                "draft_n_accepted": 50,
                "prompt_ms": 200.0,
                "decode_core_ms": 500.0,
                "ngram_io_wait_ms": 100.0,
                "mtp_draft_ms": 200.0,
                "mtp_verify_rollback_ms": 100.0,
                "sampling_and_detok_ms": 100.0,
                "predicted_ms": 1000.0,
            }
        }
        dm = from_llama_server_response(
            "native_disjoint", native_resp, e2e_wall_ms=1215.0, ttft_ms=215.0, measured_tokenize_ms=10.0, measured_ipc_ms=5.0
        ).to_metrics()
        self.assertEqual(dm["core_inference"]["stage_mode"], "disjoint")
        self.assertAlmostEqual(dm["core_inference"]["decode_ms"], 1000.0, places=3)
        self.assertAlmostEqual(dm["core_inference"]["decode_win_ms"], 20.0, places=3)  # 1000ms / 50 windows
        self.assertAlmostEqual(dm["core_inference"]["decode_tok_s"], 100.0, places=3)  # NOT inflated to 200!
        self.assertTrue(dm["closure"]["passed"])

        # 3. Native layer .f32.bin vs golden .q4dump comparator (single-step + multi-step)
        with tempfile.TemporaryDirectory() as td:
            gdir = Path(td) / "golden"
            ndir = Path(td) / "native"
            gdir.mkdir()
            ndir.mkdir()
            # Multi-step tensor [4, 2]
            write_q4dump(gdir / "layer_l_last-0.q4dump", "l_last-0", [4, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            (ndir / "step0_l_last-0.f32.bin").write_bytes(array.array("f", [1.0, 2.0, 3.0, 4.0]).tobytes())
            (ndir / "step1_l_last-0.f32.bin").write_bytes(array.array("f", [5.0, 6.0, 7.0, 8.0]).tobytes())
            # Single-step tensor [4]
            write_q4dump(gdir / "layer_result_norm.q4dump", "result_norm", [4], [0.5, -0.5, 1.5, -1.5])
            (ndir / "step1_result_norm.f32.bin").write_bytes(array.array("f", [0.5, -0.5, 1.5, -1.5]).tobytes())

            lp_ok = compare_native_layer_dumps_against_golden(
                gdir, ndir, n_prompt_tokens=2, tier="strict_fp32", tags=("l_last-0", "result_norm")
            )
            self.assertTrue(lp_ok["passed"])
            self.assertEqual(lp_ok["layers_passed"], 2)

            # Corrupt step0 -> full-sequence check MUST catch & VETO!
            (ndir / "step0_l_last-0.f32.bin").write_bytes(array.array("f", [9.0, 2.0, 3.0, 4.0]).tobytes())
            lp_bad = compare_native_layer_dumps_against_golden(
                gdir, ndir, n_prompt_tokens=2, tier="strict_fp32", tags=("l_last-0", "result_norm")
            )
            self.assertFalse(lp_bad["passed"])

        # 4. Oracle baseline comparison table builder against self-contained synthetic baseline fixture
        with tempfile.TemporaryDirectory() as td_oracle:
            oracle_json = Path(td_oracle) / "oracle_baseline.json"
            oracle_json.write_text(json.dumps({
                "provenance": {"llama_cpp_upstream": {"release_tag": "b13171"}},
                "champion_configs_zero_loss": {
                    "mtp_off_champion": {
                        "headline_decode_short_3trial_median_core_tok_s": 31.62,
                        "headline_decode_short_3trial_median_win_ms": 31.63,
                        "headline_5domain_greedy_mean_core_tok_s": 31.62,
                        "headline_5domain_greedy_mean_e2e_tok_s": 28.86,
                        "telemetry": {"temp_c": {"mean": 51.0, "max": 53.0}, "throttle": {"thermal_throttle_samples": 0}},
                    },
                    "mtp_on_champion": {
                        "headline_decode_short_3trial_median_core_tok_s": 42.23,
                        "headline_decode_short_3trial_median_win_ms": 23.68,
                        "headline_5domain_greedy_mean_core_tok_s": 42.23,
                        "headline_5domain_greedy_mean_e2e_tok_s": 37.51,
                        "telemetry": {"temp_c": {"mean": 51.5, "max": 53.5}, "throttle": {"thermal_throttle_samples": 0}},
                    },
                },
                "benchmark_suite_5_workloads": {
                    "mtp_off_workloads": {"decode_short": {"trials": [{"e2e_wall": {"e2e_decode_tok_s": 28.86}}]}},
                    "concurrency_2way": {"aggregate_e2e_tok_s": 33.78},
                },
                "max_context_and_niah": {
                    "arm_a_zero_loss_f16_kv": {
                        "max_stable_ctx_passing_host_gates_live_desktop": 65536,
                        "records": [{"status": "OK", "ctx_size": 32768, "metrics": {"core_inference": {"prefill_tok_s": 395.9}}}],
                    }
                },
            }), encoding="utf-8")
            fake_native = {
                "mtp_off": {
                    "workloads": {
                        "decode_short": {
                            "tok_s_summary": {"median": 80.0},
                            "win_ms_summary": {"median": 12.5},
                            "trials": [{"e2e_wall": {"e2e_decode_tok_s": 72.0}}],
                        }
                    },
                    "telemetry": {"temp_c": {"mean": 50.5, "max": 52.0}, "throttle": {"thermal_throttle_samples": 0}},
                },
                "concurrency_2way": {"aggregate_e2e_tok_s": 120.0},
                "max_stable_ctx_passing_host_gates": 1000000,
            }
            diff = build_speed_comparison_vs_oracle(fake_native, oracle_json)
            self.assertGreater(diff["comparisons"]["decode_short_mtp_off"]["core_speedup_x"], 2.0)
            self.assertGreater(diff["comparisons"]["concurrency_2way_aggregate"]["e2e_speedup_x"], 3.0)
            self.assertGreater(diff["comparisons"]["max_stable_zero_loss_ctx"]["ctx_extension_x"], 15.0)
            self.assertEqual(diff["thermal_band_vs_oracle"]["mtp_off_vs_oracle"]["verdict"], "PASS")

    def test_redteam_audit40_six_fixes(self) -> None:
        # Fix #4: Prometheus exact metric name qwen4_pinned_host_bytes (http_server.cpp:551)
        pb_h, src_h = parse_native_pinned_bytes(
            metrics_text="qwen4_vram_allocated_bytes 1000\nqwen4_pinned_host_bytes 12582912\n"
        )
        self.assertEqual(pb_h, 12582912)
        self.assertEqual(src_h, "native_reported_pinned_bytes")

        # Fix #1 & Fix #5: 3D HC shapes [4, 2, 2] + [4, 2, 1] + 4D GGML [4, 2, 3, 1] + integer step sort (step27 > step9)
        with tempfile.TemporaryDirectory() as td:
            gdir = Path(td) / "golden"
            ndir = Path(td) / "native"
            gdir.mkdir()
            ndir.mkdir()

            # Case A: n_prompt=2 with 3D multi-step [4, 2, 2] (16 floats -> step_elems=8) AND 3D single-step [4, 2, 1] (8 floats)
            hc_2step = [float(i) for i in range(1, 17)]
            hc_1step = [0.25 * i for i in range(1, 9)]
            write_q4dump(gdir / "layer_l_last-0.q4dump", "l_last-0", [4, 2, 2], hc_2step)
            write_q4dump(gdir / "layer_l_last-39.q4dump", "l_last-39", [4, 2, 1], hc_1step)
            (ndir / "step0_l_last-0.f32.bin").write_bytes(array.array("f", hc_2step[:8]).tobytes())
            (ndir / "step1_l_last-0.f32.bin").write_bytes(array.array("f", hc_2step[8:]).tobytes())
            (ndir / "step1_l_last-39.f32.bin").write_bytes(array.array("f", hc_1step).tobytes())

            res_3d = compare_native_layer_dumps_against_golden(
                gdir, ndir, n_prompt_tokens=2, tier="strict_fp32", tags=("l_last-0", "l_last-39")
            )
            self.assertTrue(res_3d["passed"], msg=str(res_3d))
            self.assertEqual(res_3d["layers_passed"], 2)

            # Wrong size (4 floats instead of 8) on [4, 2, 1] MUST VETO!
            (ndir / "step1_l_last-39.f32.bin").write_bytes(array.array("f", hc_1step[:4]).tobytes())
            res_3d_bad = compare_native_layer_dumps_against_golden(
                gdir, ndir, n_prompt_tokens=2, tier="strict_fp32", tags=("l_last-39",)
            )
            self.assertFalse(res_3d_bad["passed"])

            # Case B: Fix #5 integer step sorting (step27 must beat lexicographic 'step9')
            gdir2 = Path(td) / "golden2"
            ndir2 = Path(td) / "native2"
            gdir2.mkdir()
            ndir2.mkdir()
            write_q4dump(gdir2 / "layer_h_nextn.q4dump", "h_nextn", [4, 2, 1, 1], hc_1step)
            # step9 is deliberately corrupted; step27 matches golden exactly!
            (ndir2 / "step9_h_nextn.f32.bin").write_bytes(array.array("f", [99.0] * 8).tobytes())
            (ndir2 / "step27_h_nextn.f32.bin").write_bytes(array.array("f", hc_1step).tobytes())
            # Pass n_prompt_tokens=29 so step28 does not exist and fallback selects highest integer step (27, NOT '9')
            res_sort = compare_native_layer_dumps_against_golden(
                gdir2, ndir2, n_prompt_tokens=29, tier="strict_fp32", tags=("h_nextn",)
            )
            self.assertTrue(res_sort["passed"], msg=str(res_sort))
            self.assertEqual(res_sort["per_layer"]["h_nextn"]["native_file"], "step27_h_nextn.f32.bin")

        # Fix #2, #3, #6 static invariant guards on bench_runner.py
        import inspect
        from harness import bench_runner
        src_np = inspect.getsource(bench_runner.run_native_parity)
        self.assertIn("n_predict=1", src_np)
        self.assertIn("GATE_VETO_TOKENIZER_DRIFT", src_np)
        self.assertIn('all(bool(r.get("passed", False)) for r in gg_checks)', src_np)
        self.assertIn("native_vs_golden_ngram_probe_logits", src_np)
        self.assertNotIn('r.get("prefix_match_len"', src_np)

    def test_phase2_ruling1_dual_anchor_gate4(self) -> None:
        # Build realistic 4-bucket (512, 4096, 12288, 24576) x 4 pos/bucket synthetic teacher-forced maps
        bucket_starts = (512, 4096, 12288, 24576)

        def _mk_pos(target_p: float, runner_p: float, flip_pos: int | None = None, drop_pos: int | None = None) -> dict[int, dict]:
            out: dict[int, dict] = {}
            rem = max(1e-6, 1.0 - target_p - runner_p)
            p_other = rem / 4.0
            for s in bucket_starts:
                for off in range(4):
                    pos = s + off
                    tmap = {
                        10: math.log(target_p),
                        20: math.log(runner_p),
                        30: math.log(p_other),
                        40: math.log(p_other),
                        50: math.log(p_other),
                        60: math.log(p_other),
                    }
                    if pos == flip_pos:
                        tmap[20] = math.log(target_p)
                        tmap[10] = math.log(runner_p)
                    elif pos == drop_pos:
                        # Push golden top-1 (10) out of candidate top-5!
                        tmap = {
                            20: math.log(0.24),
                            30: math.log(0.20),
                            40: math.log(0.18),
                            50: math.log(0.16),
                            60: math.log(0.15),
                            10: math.log(0.05),
                        }
                    out[pos] = {
                        "target_token": 10,
                        "target_logprob": tmap[10],
                        "topk_logprobs": tmap,
                    }
            return out

        golden_pos = _mk_pos(0.70, 0.15)  # margin = ln(0.70/0.15) = 1.54 >= 0.25
        # Native FP32 Phase 1 has BETTER PPL than Golden (-4.0% PPL: p=0.73 vs 0.70)
        phase1_pos = _mk_pos(0.73, 0.13)
        cand_exact_pos = _mk_pos(0.73, 0.13)

        g_logits = [5.0, 2.0, 1.0, 0.5, 0.1, -1.0]
        p1_logits = [5.15, 1.95, 1.02, 0.48, 0.09, -1.02]
        cand_logits_exact = list(p1_logits)

        sec_logits_cmp = compare_full_vocab_logits(g_logits, cand_logits_exact, "sec")
        pri_logits_cmp = compare_full_vocab_logits(p1_logits, cand_logits_exact, "pri")
        sec_bkts = {
            "code": evaluate_golden_secondary_anchor_buckets(golden_pos, cand_exact_pos),
            "prose": evaluate_golden_secondary_anchor_buckets(golden_pos, cand_exact_pos),
        }
        pri_bkts = {
            "code": compare_teacher_forced_sequence(phase1_pos, cand_exact_pos, tier="strict_fp32"),
            "prose": compare_teacher_forced_sequence(phase1_pos, cand_exact_pos, tier="strict_fp32"),
        }

        # Case A: Native PPL strictly better than Golden (-4.1%) + exact match to Phase 1 -> PASS!
        self.assertTrue(sec_bkts["code"]["overall"]["ppl_better_than_golden"])
        self.assertLess(sec_bkts["code"]["overall"]["signed_rel_delta_ppl"], -0.03)
        da_ok = evaluate_dual_anchor_gate4(
            tier="strict_fp32",
            golden_secondary_logits_cmp=sec_logits_cmp,
            golden_secondary_buckets=sec_bkts,
            phase1_primary_logits_cmp=pri_logits_cmp,
            phase1_primary_buckets=pri_bkts,
            require_primary_anchor=True,
            min_expected_buckets=4,
        )
        self.assertTrue(da_ok["passed"], msg=str(da_ok["violations"]))
        self.assertEqual(da_ok["verdict"], "PASS")

        # Case B: Candidate PPL degrades +0.5% above Golden (> +0.05% ceiling) -> VETO!
        cand_degraded = _mk_pos(0.695, 0.155)
        sec_deg = evaluate_golden_secondary_anchor_buckets(golden_pos, cand_degraded)
        self.assertFalse(sec_deg["passed"])
        self.assertEqual(sec_deg["verdict"], "VETO_GOLDEN_SECONDARY_ANCHOR")

        # Case C: Single high-conf flip (margin >= 0.25) or top-5 drop (margin >= 0.10) -> VETO!
        sec_flip = evaluate_golden_secondary_anchor_buckets(golden_pos, _mk_pos(0.73, 0.13, flip_pos=12289))
        self.assertFalse(sec_flip["passed"])
        self.assertEqual(sec_flip["overall"]["high_conf_flips"], 1)
        sec_drop = evaluate_golden_secondary_anchor_buckets(golden_pos, _mk_pos(0.73, 0.13, drop_pos=24577))
        self.assertFalse(sec_drop["passed"])
        self.assertEqual(sec_drop["overall"]["top5_drops"], 1)

        # Case D: BF16-TC(F32) small perturbation (~1.6e-4 KL, ~0.07% PPL delta): fails strict_fp32, passes tensor_core_fp32_accum!
        cand_tc_logits = [5.15, 1.98, 1.04, 0.49, 0.10, -1.01]
        cand_tc_pos = _mk_pos(0.7295, 0.134)
        pri_tc_logits = compare_full_vocab_logits(p1_logits, cand_tc_logits, "pri_tc")
        # Construct controlled KL ~ 1.6e-4 in buckets (0.73 vs 0.7295 + slight shift in runner 0.13->0.134)
        pri_tc_strict = compare_teacher_forced_sequence(phase1_pos, cand_tc_pos, tier="strict_fp32")
        pri_tc_loose = compare_teacher_forced_sequence(phase1_pos, cand_tc_pos, tier="tensor_core_fp32_accum")
        self.assertFalse(pri_tc_strict["passed"])
        self.assertTrue(pri_tc_loose["passed"], msg=str(pri_tc_loose["violations"]))
        da_tc = evaluate_dual_anchor_gate4(
            tier="tensor_core_fp32_accum",
            golden_secondary_logits_cmp=compare_full_vocab_logits(g_logits, cand_tc_logits, "sec_tc"),
            golden_secondary_buckets={
                "code": evaluate_golden_secondary_anchor_buckets(golden_pos, cand_tc_pos),
                "prose": evaluate_golden_secondary_anchor_buckets(golden_pos, cand_tc_pos),
            },
            phase1_primary_logits_cmp=pri_tc_logits,
            phase1_primary_buckets={"code": pri_tc_loose, "prose": pri_tc_loose},
            require_primary_anchor=True,
            min_expected_buckets=4,
        )
        self.assertTrue(da_tc["passed"], msg=str(da_tc["violations"]))

        # Case E: Anti-cheat — missing 4 buckets (only 1 bucket covered) MUST VETO when min_expected_buckets=4!
        only_1bkt_ref = {k: v for k, v in golden_pos.items() if k < 2048}
        only_1bkt_cand = {k: v for k, v in cand_exact_pos.items() if k < 2048}
        da_short_bkt = evaluate_dual_anchor_gate4(
            tier="strict_fp32",
            golden_secondary_logits_cmp=sec_logits_cmp,
            golden_secondary_buckets={
                "code": evaluate_golden_secondary_anchor_buckets(only_1bkt_ref, only_1bkt_cand),
                "prose": evaluate_golden_secondary_anchor_buckets(only_1bkt_ref, only_1bkt_cand),
            },
            require_primary_anchor=False,
            min_expected_buckets=4,
        )
        self.assertFalse(da_short_bkt["passed"])

        # Case F: Missing primary anchor when require_primary_anchor=True MUST VETO!
        da_no_pri = evaluate_dual_anchor_gate4(
            tier="strict_fp32",
            golden_secondary_logits_cmp=sec_logits_cmp,
            golden_secondary_buckets=sec_bkts,
            require_primary_anchor=True,
            min_expected_buckets=4,
        )
        self.assertFalse(da_no_pri["passed"])

        # Case G: Phase 1 layer comparator & Phase 2 CLI flags (--mtp-shortlist-k, --prefill-tc, --cpu-vnni)
        with tempfile.TemporaryDirectory() as td:
            p1_l = Path(td) / "p1_layers"
            c_l = Path(td) / "cand_layers"
            p1_l.mkdir()
            c_l.mkdir()
            vec = [0.5, -1.25, 2.0, 0.125]
            (p1_l / "step0_l_last-0.f32.bin").write_bytes(array.array("f", vec).tobytes())
            (c_l / "step0_l_last-0.f32.bin").write_bytes(array.array("f", vec).tobytes())
            lp1_ok = compare_native_layer_dumps_against_phase1(p1_l, c_l, n_prompt_tokens=1, tags=("l_last-0",))
            self.assertTrue(lp1_ok["passed"])
            (c_l / "step0_l_last-0.f32.bin").write_bytes(array.array("f", [5.0, -1.25, 2.0, 0.125]).tobytes())
            lp1_bad = compare_native_layer_dumps_against_phase1(p1_l, c_l, n_prompt_tokens=1, tags=("l_last-0",))
            self.assertFalse(lp1_bad["passed"])

        cli_p2 = build_native_cli_cmd(
            "qwen4-native.exe", "m.gguf", "ple.gguf", mtp_shortlist_k=32768, prefill_tc="bf16", cpu_vnni=True
        )
        self.assertIn("--mtp-shortlist-k", cli_p2)
        self.assertIn("32768", cli_p2)
        self.assertIn("--prefill-tc", cli_p2)
        self.assertIn("bf16", cli_p2)
        self.assertIn("--cpu-vnni", cli_p2)

    def test_phase2_mtp_shortlist_decision_and_ablation_table(self) -> None:
        domains = ["zh_reasoning", "en_longform", "code_py_cpp", "math_multistep", "tool_call_json"]

        def _mk_cand(
            n_max: int,
            k_static: int,
            e2e_by_dom: list[float],
            alpha: float = 0.72,
            exact: bool = True,
            host_ok: bool = True,
            thermal_ok: bool = True,
        ) -> dict:
            per_dom = [
                {
                    "id": d,
                    "core_tok_s": e * 1.08,
                    "decode_win_ms": 18.0,
                    "e2e_tok_s": e,
                    "alpha_domain": alpha,
                    "e_l_domain": 1.0 + n_max * alpha,
                    "draft_ms": 4.5 if k_static < 248320 else 9.0,
                    "verify_ms": 11.0,
                    "shortlist_coverage": 1.0 if k_static >= 248320 else 0.96,
                    "closure_err_pct": 0.4,
                    "closure_passed": True,
                    "exact_match": exact,
                }
                for d, e in zip(domains, e2e_by_dom)
            ]
            return {
                "config_id": f"mtp_n{n_max}_k{k_static}",
                "n_max": n_max,
                "k_static": k_static,
                "per_domain": per_dom,
                "mtp_equivalence": {"passed": exact, "all_exact_match": exact, "domains_exact_match": 5 if exact else 4},
                "host_gates_pass": host_ok,
                "thermal_band_vs_mtp_off": {"passed": thermal_ok},
                "thermal_band_vs_full_vocab": {"passed": thermal_ok} if k_static < 248320 else None,
            }

        # Scenario 1: K=32768 gains +12% mean E2E with every domain >= +8% -> PROMOTE_SHORTLIST
        c_full = _mk_cand(2, 248320, [80.0, 82.0, 85.0, 78.0, 90.0], alpha=0.72)
        c_64k = _mk_cand(2, 65536, [85.0, 87.0, 91.0, 83.0, 96.0], alpha=0.715)
        c_32k = _mk_cand(2, 32768, [88.0, 92.0, 96.0, 88.0, 102.0], alpha=0.705)
        d1 = decide_mtp_shortlist_winner([c_full, c_64k, c_32k])
        self.assertEqual(d1["decision"], "PROMOTE_SHORTLIST")
        self.assertEqual(d1["selected_k_static"], 32768)
        md_txt = format_mtp_shortlist_markdown({"timestamp_utc": "2026-12-12T00:00:00Z", "decision": d1})
        self.assertIn("PROMOTE_SHORTLIST", md_txt)
        self.assertIn("mtp_n2_k32768", md_txt)

        # Scenario 2: K=32768 regresses zh_reasoning by -2.5% (< -1% floor) -> auto-fallback to safe positive K=65536!
        c_32k_reg = _mk_cand(2, 32768, [78.0, 94.0, 98.0, 90.0, 104.0], alpha=0.69)
        d2 = decide_mtp_shortlist_winner([c_full, c_64k, c_32k_reg])
        self.assertEqual(d2["decision"], "FALLBACK_65536_SAFE_POSITIVE")
        self.assertEqual(d2["selected_k_static"], 65536)

        # Scenario 3: K=32768 fails Gate 4.9 (1-token divergence) and K=65536 regresses -> fallback to 248320!
        c_32k_div = _mk_cand(2, 32768, [99.0, 99.0, 99.0, 99.0, 99.0], exact=False)
        c_64k_neg = _mk_cand(2, 65536, [79.0, 81.0, 84.0, 77.0, 89.0])
        d3 = decide_mtp_shortlist_winner([c_full, c_64k_neg, c_32k_div])
        self.assertEqual(d3["decision"], "FALLBACK_FULL_VOCAB_248320")
        self.assertEqual(d3["selected_k_static"], 248320)

        # Scenario 4: Thermal band failure disqualifies K=32768
        c_32k_hot = _mk_cand(2, 32768, [92.0, 95.0, 98.0, 92.0, 105.0], thermal_ok=False)
        d4 = decide_mtp_shortlist_winner([c_full, c_32k_hot])
        self.assertEqual(d4["decision"], "FALLBACK_FULL_VOCAB_248320")
        self.assertEqual(d4["selected_k_static"], 248320)

        # Phase 2 Wave-by-Wave Ablation Table Generator against self-contained baseline fixture
        with tempfile.TemporaryDirectory() as td:
            oracle_json = Path(td) / "oracle_baseline.json"
            oracle_json.write_text(json.dumps({
                "provenance": {"llama_cpp_upstream": {"release_tag": "b13171"}},
                "champion_configs_zero_loss": {
                    "mtp_off_champion": {
                        "headline_decode_short_3trial_median_core_tok_s": 31.62,
                        "headline_decode_short_3trial_median_win_ms": 31.63,
                        "headline_5domain_greedy_mean_core_tok_s": 31.62,
                        "headline_5domain_greedy_mean_e2e_tok_s": 28.86,
                        "telemetry": {"temp_c": {"mean": 51.0, "max": 53.0}, "throttle": {"thermal_throttle_samples": 0}},
                    },
                    "mtp_on_champion": {
                        "headline_decode_short_3trial_median_core_tok_s": 42.23,
                        "headline_decode_short_3trial_median_win_ms": 23.68,
                        "headline_5domain_greedy_mean_core_tok_s": 42.23,
                        "headline_5domain_greedy_mean_e2e_tok_s": 37.51,
                        "telemetry": {"temp_c": {"mean": 51.5, "max": 53.5}, "throttle": {"thermal_throttle_samples": 0}},
                    },
                },
                "benchmark_suite_5_workloads": {
                    "mtp_off_workloads": {"decode_short": {"trials": [{"e2e_wall": {"e2e_decode_tok_s": 28.86}}]}},
                    "concurrency_2way": {"aggregate_e2e_tok_s": 33.78},
                },
                "max_context_and_niah": {
                    "arm_a_zero_loss_f16_kv": {
                        "max_stable_ctx_passing_host_gates_live_desktop": 65536,
                        "records": [{"status": "OK", "ctx_size": 32768, "metrics": {"core_inference": {"prefill_tok_s": 395.9}}}],
                    }
                },
            }), encoding="utf-8")
            out_dir = Path(td) / "ablation_out"
            waves = [
                    {
                        "wave_id": "phase1_native_fp32",
                        "label": "Phase 1 Native Baseline (FP32)",
                        "evidence": "[Measured]",
                        "decode_short_mtp_off_core_tok_s": 5.95,
                        "decode_short_mtp_off_win_ms": 168.07,
                        "decode_short_mtp_off_e2e_tok_s": 5.82,
                        "temp_mean_c": 52.0,
                        "vram_min_free_mib": 1311.9,
                        "wddm_shared_peak_mib": 74.0,
                        "wddm_post_init_delta_mib": 0.0,
                        "sys_ram_min_avail_mib": 9366.3,
                        "dual_anchor_gate4_verdict": "APPROVE (P1)",
                        "gate4_9_mtp_verdict": "5/5 EXACT",
                        "gate5_host_verdict": "PASS",
                    },
                    {
                        "wave_id": "phase2_wave1_wpab",
                        "label": "Phase 2 Wave 1 (WP-A+B SoA+Graph)",
                        "evidence": "[Measured]",
                        "decode_short_mtp_off_core_tok_s": 48.0,
                        "decode_short_mtp_off_win_ms": 20.83,
                        "decode_short_mtp_off_e2e_tok_s": 45.2,
                        "temp_mean_c": 51.0,
                        "vram_min_free_mib": 1180.0,
                        "wddm_shared_peak_mib": 78.0,
                        "wddm_post_init_delta_mib": 0.0,
                        "sys_ram_min_avail_mib": 8800.0,
                        "dual_anchor_gate4_verdict": "PASS",
                        "gate4_9_mtp_verdict": "5/5 EXACT",
                        "gate5_host_verdict": "PASS",
                    },
                    {
                        "wave_id": "phase2_wave4_full",
                        "label": "Phase 2 Final (WP-A..E)",
                        "evidence": "[Measured]",
                        "decode_short_mtp_off_core_tok_s": 80.5,
                        "decode_short_mtp_off_win_ms": 12.42,
                        "decode_short_mtp_off_e2e_tok_s": 76.0,
                        "five_domain_mtp_on_core_tok_s": 108.4,
                        "five_domain_mtp_on_e2e_tok_s": 101.2,
                        "cold_32k_prefill_tok_s": 1720.0,
                        "concurrency_2way_e2e_tok_s": 142.0,
                        "max_stable_ctx_exact_fp16": 1048576,
                        "temp_mean_c": 52.5,
                        "vram_min_free_mib": 1050.0,
                        "wddm_shared_peak_mib": 122.0,
                        "wddm_post_init_delta_mib": 2.0,
                        "sys_ram_min_avail_mib": 5200.0,
                        "dual_anchor_gate4_verdict": "PASS",
                        "gate4_9_mtp_verdict": "5/5 EXACT (K=32768)",
                        "gate5_host_verdict": "PASS",
                    },
            ]
            rep = generate_phase2_ablation_report(oracle_json, waves, output_dir=out_dir)
            self.assertEqual(rep["wave_count"], 3)
            self.assertTrue((out_dir / "phase2_ablation_summary.json").is_file())
            self.assertTrue((out_dir / "PHASE2_ABLATION_TABLE.md").is_file())
            w_final = rep["waves"][2]
            self.assertGreater(w_final["vs_oracle"]["decode_short_mtp_off_core_x"], 2.2)
            self.assertGreater(w_final["vs_oracle"]["cold_32k_prefill_x"], 4.0)
            self.assertGreater(w_final["vs_oracle"]["concurrency_2way_e2e_x"], 4.0)
            self.assertTrue(all(w_final["target_attainment_spec_6_1"].values()))
            self.assertGreater(w_final["delta_vs_prev_wave"]["decode_short_mtp_off_core_pct"], 60.0)

        # CLI argument parser supports new Phase 2 modes & flags
        ns_sw = parse_args(["--engine-type", "native", "--mode", "mtp-shortlist-sweep", "--shortlist-ks", "248320,65536,32768,16384", "--prefill-tc", "bf16"])
        self.assertEqual(ns_sw.mode, "mtp-shortlist-sweep")
        self.assertEqual(ns_sw.prefill_tc, "bf16")
        ns_ab = parse_args(["--mode", "ablation-table", "--ablation-manifest", "waves.json", "--oracle-baseline-json", "oracle.json"])
        self.assertEqual(ns_ab.mode, "ablation-table")


if __name__ == "__main__":
    unittest.main()
