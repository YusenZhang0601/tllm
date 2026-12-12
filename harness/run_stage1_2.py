"""Complete Golden Oracle seal (top64_prose + ORACLE_SUMMARY + GOLDEN_SEAL) and run official 5-workload bench-suite."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

from harness.bench_runner import (
    CANONICAL_MODEL_SHA256,
    CANONICAL_NGRAM_SHA256,
    ManagedLlamaServer,
    build_llama_server_cmd,
    run_bench_suite,
)
from harness.corpus_and_niah import MASTER_SEED, generate_ppl_corpus
from harness.host_guard import capture_host_snapshot, verify_host_invariants
from harness.oracle_checker import (
    compare_full_vocab_logits,
    compare_greedy_sequences,
    read_f32_bin,
    read_q4dump,
    verify_ngram_counterfactual,
)
from harness.provenance import (
    atomic_write_json,
    collect_run_provenance,
    seal_golden_directory,
    verify_golden_seal,
)

LLAMA_DIR = os.environ.get("TLLM_LLAMA_DIR", "./oracle/llama.cpp")
SERVER_EXE = os.environ.get("TLLM_LLAMA_SERVER", "./oracle/llama.cpp/llama-server.exe")
MODEL_PATH = os.environ.get("TLLM_MODEL_PATH", "./models/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf")
NGRAM_PATH = os.environ.get("TLLM_NGRAM_PATH", "./models/Qwen4-35B-A3B-ngram-BF16.gguf")
GOLDEN_DIR = Path(os.environ.get("TLLM_GOLDEN_DIR", "./oracle/golden"))
BENCH_DIR = Path(os.environ.get("TLLM_BENCH_DIR", "./runs/bench_suite"))


def finish_golden_oracle() -> dict:
    bdir = GOLDEN_DIR / "teacher_forced_buckets"
    bdir.mkdir(parents=True, exist_ok=True)
    before = capture_host_snapshot("seal_before")

    bstarts = [512, 4096, 12288, 24576]
    prose_file = bdir / "top64_prose.json"

    if not (GOLDEN_DIR / "GOLDEN_SEAL.json").exists():
        cmd = build_llama_server_cmd(
            server_exe=SERVER_EXE,
            model_path=MODEL_PATH,
            ngram_path=NGRAM_PATH,
            port=18088,
            ctx_size=33280,
            n_parallel=1,
            threads=10,
            threads_batch=10,
            ngl=99,
            cpu_moe=True,
            n_cpu_moe=None,
            moe_cache_mib=768,
            moe_cache_cpu_share=0.0,
            flash_attn="on",
            cache_type_k="f16",
            cache_type_v="f16",
            load_mode="mmap",
            lazy_mode="on",
            enable_mtp=False,
            mtp_n_max=2,
        )
        lc = generate_ppl_corpus(
            code_target_chars=int(32768 * 3.8),
            prose_target_chars=int(32768 * 3.8),
        )
        pos_map = {}
        with ManagedLlamaServer(
            cmd=cmd,
            port=18088,
            log_path=bdir / "bucket_prose_server.log",
            telemetry_csv=bdir / "bucket_prose_telem.csv",
            wddm_cuda_pinned_baseline_mib=102.0,
        ) as srv:
            toks, _ = srv.client.tokenize(lc["segments"]["prose"]["text"])
            for sp in bstarts:
                if sp + 16 >= len(toks):
                    continue
                for off in range(16):
                    p = sp + off
                    r, _ = srv.client.completion(
                        prompt=toks[: p + 1],
                        n_predict=4,
                        temperature=0.0,
                        seed=MASTER_SEED,
                        cache_prompt=True,
                        n_probs=64,
                        id_slot=0,
                        extra={"post_sampling_probs": False, "ignore_eos": True},
                    )
                    cp = r.get("completion_probabilities", [])
                    tm = {}
                    if cp and isinstance(cp[0], dict):
                        for e in cp[0].get("top_logprobs", cp[0].get("probs", [])):
                            tm[int(e["id"])] = (
                                float(e["logprob"])
                                if "logprob" in e
                                else math.log(max(1e-15, float(e["prob"])))
                            )
                    if len(tm) < 32:
                        raise RuntimeError(
                            f"EMPTY_TOP64 prose pos={p} len={len(tm)} stop={r.get('stop_type')} "
                            f"cprobs_len={len(cp)}"
                        )
                    fl = min(tm.values()) - 1.0
                    tn = int(toks[p + 1])
                    pos_map[str(p)] = {
                        "pos": p,
                        "target_token": tn,
                        "target_logprob": float(tm.get(tn, fl)),
                        "target_in_top64": tn in tm,
                        "topk_logprobs": {str(k): v for k, v in tm.items()},
                    }
        prose_telem = srv.telemetry_summary
        atomic_write_json(
            prose_file,
            {"segment": "prose", "bucket_starts": bstarts, "positions": pos_map},
        )

        # Assemble ORACLE_SUMMARY.json
        a1 = read_f32_bin(GOLDEN_DIR / "logits/run_a1_with_ngram/logits.bin")
        a2 = read_f32_bin(GOLDEN_DIR / "logits/run_a2_determinism/logits.bin")
        aa_l = compare_full_vocab_logits(a1, a2, "aa_determinism_logits")

        nr = read_f32_bin(GOLDEN_DIR / "logits/ngram_probe_real/logits.bin")
        nz = read_f32_bin(GOLDEN_DIR / "logits/ngram_probe_zero_control/logits.bin")
        ple_r = read_q4dump(GOLDEN_DIR / "logits/ngram_probe_real/layer_ple_embd.q4dump")["values"]
        ple_z = read_q4dump(GOLDEN_DIR / "logits/ngram_probe_zero_control/layer_ple_embd.q4dump")["values"]
        ng_cf = verify_ngram_counterfactual(nr, nz)
        ng_cf["ple_embd_max_abs_real"] = max(abs(x) for x in ple_r)
        ng_cf["ple_embd_max_abs_zero"] = max(abs(x) for x in ple_z)

        g1 = json.loads((GOLDEN_DIR / "greedy/mtp_off_a1.json").read_text(encoding="utf-8"))["runs"]
        g2 = json.loads((GOLDEN_DIR / "greedy/mtp_off_a2.json").read_text(encoding="utf-8"))["runs"]
        gm = json.loads((GOLDEN_DIR / "greedy/mtp_on.json").read_text(encoding="utf-8"))["runs"]
        aa_g = [
            {"id": r1["id"], **compare_greedy_sequences(r1["output_tokens"], r2["output_tokens"], require_exact=True)}
            for r1, r2 in zip(g1, g2)
        ]
        mtp_g = [
            {"id": r1["id"], **compare_greedy_sequences(r1["output_tokens"], rm["output_tokens"], require_exact=True)}
            for r1, rm in zip(g1, gm)
        ]

        ppl = json.loads((GOLDEN_DIR / "ppl/ppl_summary.json").read_text(encoding="utf-8"))
        tc = json.loads((bdir / "top64_code.json").read_text(encoding="utf-8"))
        a1m = json.loads((GOLDEN_DIR / "logits/run_a1_with_ngram/meta.json").read_text(encoding="utf-8"))

        after = capture_host_snapshot("seal_after")
        hg = verify_host_invariants(before, after)

        summary = {
            "schema": "qwen4_golden_oracle_summary_v1",
            "provenance": collect_run_provenance(
                argv=["oracle-dump", "finish_stage1"],
                binary_path=SERVER_EXE,
                model_path=MODEL_PATH,
                ngram_path=NGRAM_PATH,
                model_sha256=CANONICAL_MODEL_SHA256,
                ngram_sha256=CANONICAL_NGRAM_SHA256,
            ),
            "aa_logits_determinism": aa_l,
            "aa_greedy_determinism": aa_g,
            "mtp_lossless_equivalence_cross_backend": mtp_g,
            "ngram_counterfactual_proof": ng_cf,
            "probe_layers_dumped": a1m.get("dumped_layers", []),
            "ppl_results": ppl,
            "teacher_forced_buckets": {
                "code": {"n_positions": len(tc["positions"]), "bucket_starts": tc["bucket_starts"]},
                "prose": {"n_positions": len(pos_map), "bucket_starts": bstarts},
                "prose_telemetry": prose_telem,
            },
            "host_guard": hg,
        }
        atomic_write_json(GOLDEN_DIR / "ORACLE_SUMMARY.json", summary)
        seal_golden_directory(
            GOLDEN_DIR,
            {
                "model_sha256": CANONICAL_MODEL_SHA256,
                "ngram_sha256": CANONICAL_NGRAM_SHA256,
                "llama_release": "b13171",
                "llama_commit": "88405c1af",
            },
        )
    vs = verify_golden_seal(GOLDEN_DIR)
    print(f"STAGE1_SEAL_OK: verified={vs['verified_files']}/{vs['total_files']}", flush=True)
    return vs


def run_stage2_bench() -> dict:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    ns = Namespace(
        llama_dir=LLAMA_DIR,
        model=MODEL_PATH,
        ngram=NGRAM_PATH,
        output_dir=str(BENCH_DIR),
        port=18088,
        ctx_size=8192,
        threads=10,
        n_cpu_moe=None,
        moe_cache_mib=1792,
        moe_cache_cpu_share=0.0,
        mtp_n_max=2,
        mtp_threads=14,
        mtp_moe_cache_mib=1536,
        mtp_cpu_share=1.0,
        kv_type="f16",
        wddm_cuda_baseline_mib=102.0,
        wddm_mtp_baseline_mib=264.0,
    )
    res = run_bench_suite(ns)
    print(
        "STAGE2_BENCH_OK:",
        json.dumps(
            {
                "thermal_band": res["thermal_band_mtp_off_vs_on"],
                "host_guard": res["host_guard"],
                "decode_short_off": res["mtp_off"]["workloads"]["decode_short"]["tok_s_summary"],
                "decode_short_on": res["mtp_on"]["workloads"]["decode_short"]["tok_s_summary"],
                "concurrency_2way_e2e_tps": res["concurrency_2way"]["aggregate_e2e_tok_s"],
            }
        ),
        flush=True,
    )
    return res


if __name__ == "__main__":
    finish_golden_oracle()
    run_stage2_bench()
