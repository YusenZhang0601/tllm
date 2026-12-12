"""Stage 3: Official llama.cpp Max Stable Context Ceiling & Real 5-Needle NIAH (f16 KV + q8_0 KV)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from harness.bench_runner import (
    ManagedLlamaServer,
    build_llama_server_cmd,
)
from harness.corpus_and_niah import build_niah_case, score_niah_response
from harness.host_guard import capture_host_snapshot, verify_host_invariants
from harness.nvml_telemetry import NvmlReader
from harness.provenance import atomic_write_json, utc_now_iso
from harness.timing_collector import from_llama_server_response

SERVER_EXE = os.environ.get("TLLM_LLAMA_SERVER", "./oracle/llama.cpp/llama-server.exe")
MODEL_PATH = os.environ.get("TLLM_MODEL_PATH", "./models/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf")
NGRAM_PATH = os.environ.get("TLLM_NGRAM_PATH", "./models/Qwen4-35B-A3B-ngram-BF16.gguf")
OUT_DIR = Path(os.environ.get("TLLM_NIAH_OUT_DIR", "./runs/ctx_niah"))


def probe_kv_mode(kv_type: str, lengths: list[int]) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    before = capture_host_snapshot(f"ctx_{kv_type}_before")
    records = []
    max_stable_ctx = 0

    for ctx_len in lengths:
        # Use --moe-cache-mib 0 so KV + QSA Indexer get MAXIMUM possible dedicated VRAM (anti-strawman!)
        cmd = build_llama_server_cmd(
            server_exe=SERVER_EXE,
            model_path=MODEL_PATH,
            ngram_path=NGRAM_PATH,
            port=18088,
            ctx_size=ctx_len,
            n_parallel=1,
            threads=14,
            threads_batch=14,
            ngl=99,
            cpu_moe=True,
            n_cpu_moe=None,
            moe_cache_mib=0,
            moe_cache_cpu_share=0.0,
            flash_attn="on",
            cache_type_k=kv_type,
            cache_type_v=kv_type,
            load_mode="mmap",
            lazy_mode="on",
            enable_mtp=False,
            mtp_n_max=2,
            batch_size=2048,
            ubatch_size=512,
        )
        rec: dict = {"ctx_size": ctx_len, "kv_type": kv_type, "argv": cmd}
        log_path = OUT_DIR / f"ctx_{ctx_len}_{kv_type}.log"
        telem_csv = OUT_DIR / f"ctx_{ctx_len}_{kv_type}_telem.csv"
        try:
            with ManagedLlamaServer(
                cmd=cmd,
                port=18088,
                log_path=log_path,
                telemetry_csv=telem_csv,
                wddm_cuda_pinned_baseline_mib=102.0,
            ) as srv:
                # Immediately check live VRAM headroom right after context allocation
                nv = NvmlReader()
                snap_gpu = nv.sample()
                nv.close()
                rec["post_alloc_vram_free_mib"] = round(snap_gpu["vram_free_mib"], 2)
                rec["post_alloc_vram_used_mib"] = round(snap_gpu["vram_used_mib"], 2)
                rec["load_verification"] = srv.load_verification

                ipc_ms = srv.client.measure_ipc_ping_ms()

                if snap_gpu["vram_free_mib"] < 768.0:
                    # Context allocation ALREADY breached Gate 5 VRAM floor -> run short 256-tok probe
                    # to capture exact WDDM spillover & stop cleanly without burning 15 min!
                    probe_toks, tok_ms = srv.client.tokenize("Confirm memory ceiling probe at this context size.")
                    res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                        prompt=probe_toks, n_predict=32, temperature=0.0, cache_prompt=False
                    )
                    rec["mode"] = "allocation_breach_short_probe"
                    rec["metrics"] = from_llama_server_response(
                        f"ctx_{ctx_len}_{kv_type}_breach", res, tok_ms + wall_ms, tok_ms + ttft_ms, tok_ms, ipc_ms
                    ).to_metrics()
                else:
                    # Fits inside Gate 5 VRAM headroom -> run FULL real high-entropy 5-needle NIAH!
                    def count_toks(s: str) -> int:
                        t, _ = srv.client.tokenize(s)
                        return len(t)

                    # Red-Team Phase 0 Audit Guardrail #2: n_predict=512 (headroom=640)
                    niah = build_niah_case(
                        target_tokens=ctx_len,
                        token_counter=count_toks,
                        answer_headroom_tokens=640,
                    )
                    t0 = time.perf_counter()
                    tok_ids, _ = srv.client.tokenize(niah["prompt"])
                    tok_ms = (time.perf_counter() - t0) * 1000.0
                    res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                        prompt=tok_ids, n_predict=512, temperature=0.0, cache_prompt=False
                    )
                    dm = from_llama_server_response(
                        f"niah_{ctx_len}_{kv_type}", res, tok_ms + wall_ms, tok_ms + ttft_ms, tok_ms, ipc_ms
                    ).to_metrics()
                    score = score_niah_response(res.get("content", ""), niah["needles"])
                    rec["mode"] = "full_5needle_niah"
                    rec["niah_entropy"] = niah["entropy"]
                    rec["niah_sha256"] = niah["sha256"]
                    rec["niah_measured_tokens"] = niah["measured_tokens"]
                    rec["niah_score"] = score
                    rec["response_preview"] = res.get("content", "")[:500]
                    rec["metrics"] = dm

            rec["telemetry"] = srv.telemetry_summary
            rec["host_gates_pass"] = srv.telemetry_summary["gates"]["all_host_gates_pass"]
            if rec["host_gates_pass"] and rec.get("mode") == "full_5needle_niah":
                rec["status"] = "OK"
                max_stable_ctx = ctx_len
            else:
                rec["status"] = "VETO_HOST_GATE_BREACH"
                records.append(rec)
                print(
                    f"CTX_{kv_type}_{ctx_len}: {rec['status']} vfree={rec['telemetry']['memory_mib']['vram_min_free']} "
                    f"sh={rec['telemetry']['memory_mib']['wddm_shared_peak']} spill={rec['telemetry']['memory_mib']['wddm_spillover_mib']}",
                    flush=True,
                )
                break
            print(
                f"CTX_{kv_type}_{ctx_len}: OK niah={rec['niah_score']['hits']}/{rec['niah_score']['total']} "
                f"pp={rec['metrics']['core_inference']['prefill_tok_s']} tps={rec['metrics']['core_inference']['decode_tok_s']} "
                f"vfree={rec['telemetry']['memory_mib']['vram_min_free']} sh={rec['telemetry']['memory_mib']['wddm_shared_peak']} "
                f"T={rec['telemetry']['temp_c']['mean']}",
                flush=True,
            )
        except Exception as exc:
            rec["status"] = "FAILED_OOM_OR_ERROR"
            rec["error"] = str(exc)[:600]
            records.append(rec)
            print(f"CTX_{kv_type}_{ctx_len}: FAILED err={rec['error'][:160]}", flush=True)
            break
        records.append(rec)

    after = capture_host_snapshot(f"ctx_{kv_type}_after")
    report = {
        "schema": "qwen4_ctx_ceiling_niah_v1",
        "timestamp_utc": utc_now_iso(),
        "kv_type": kv_type,
        "max_stable_ctx_passing_host_gates": max_stable_ctx,
        "records": records,
        "host_guard": verify_host_invariants(before, after),
    }
    atomic_write_json(OUT_DIR / f"ctx_ceiling_niah_{kv_type}.json", report)
    return report


if __name__ == "__main__":
    # Arm A: Official zero-loss FP16 KV ceiling + 5-needle NIAH
    r_f16 = probe_kv_mode("f16", [4096, 32768, 65536, 131072])
    # Arm B: Exploratory q8_0 KV ceiling + 5-needle NIAH (clearly separated from zero-loss FP16!)
    r_q8 = probe_kv_mode("q8_0", [65536, 131072, 262144])
    print(
        "STAGE3_DONE:",
        json.dumps(
            {
                "f16_max_stable_ctx": r_f16["max_stable_ctx_passing_host_gates"],
                "q8_0_max_stable_ctx": r_q8["max_stable_ctx_passing_host_gates"],
                "f16_host_guard": r_f16["host_guard"]["verdict"],
                "q8_0_host_guard": r_q8["host_guard"]["verdict"],
            }
        ),
        flush=True,
    )
