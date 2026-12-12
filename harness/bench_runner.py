"""Automated Tamper-Evident Oracle Dumper & Benchmark Suite Orchestrator.

Runs on consumer Windows WDDM workstations (RTX 4060 8 GiB, i5-14600KF, 32 GiB RAM) against
official llama.cpp (Phase 0 Golden Oracle & Fair Speed Baseline) OR future native engine
(via uniform HTTP/CLI adapter contract).

Strict Red-Team GATE_PROTOCOL.md enforcement:
- Pre-flight SHA-256 verification of model shard & 40.96 GB BF16 N-gram shard.
- Pre/Post Gate 5 host safety snapshot (configured protected tasks/processes/files,
  WDDM driver invariant, zero zombie GPU compute processes).
- Live <= 100 ms NVML + Win32 process/RAM/WDDM Shared GPU Memory telemetry on EVERY run.
- Hard-fail on any non-zero subprocess exit or silent CPU fallback (verifies CUDA offload log).
- Golden Oracle directory sealing & tamper-evident read-only enforcement.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .corpus_and_niah import (
    GREEDY_PROMPTS,
    MASTER_SEED,
    NIAH_LENGTHS,
    build_niah_case,
    export_corpus_manifest,
    generate_ppl_corpus,
    score_niah_response,
)
from .host_guard import capture_host_snapshot, verify_host_invariants
from .native_adapter import (
    DEFAULT_NIAH_ANSWER_HEADROOM,
    MIN_NIAH_N_PREDICT,
    NATIVE_PROBE_LAYERS,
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
from .phase2_ablation import run_ablation_table_mode, run_mtp_shortlist_sweep
from .nvml_telemetry import NvmlReader, TelemetryDaemon, check_thermal_band, resolve_wddm_baseline_mib
from .oracle_checker import (
    TIER_A_THRESHOLDS,
    build_ngram_canary_perturbation_spec,
    compare_full_vocab_logits,
    compare_greedy_sequences,
    compare_teacher_forced_sequence,
    create_sparse_zero_ngram_control_gguf,
    parse_llama_debug_tensors,
    read_f32_bin,
    read_i32_bin,
    verify_ngram_counterfactual,
)
from .provenance import (
    atomic_write_json,
    check_golden_immutable,
    collect_run_provenance,
    fast_file_fingerprint,
    seal_golden_directory,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
    verify_golden_seal,
    verify_sha256,
)
from .timing_collector import (
    from_llama_server_response,
    summarize_repeated_trials,
)

# Canonical SHA-256 digests from model_docs/SHA256SUMS (verified immutable source of truth)
CANONICAL_MODEL_SHA256 = "8c10000e08a4c97def0fdddf0aeda3bb9c801c832eb256d56aee03c0b5e4b4f3"
CANONICAL_NGRAM_SHA256 = "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"

# Probe tensors in llama.cpp qwen4exp.cpp covering embed, PLE N-gram, GDN, QSA, middle/final layers & logits
ORACLE_TENSOR_FILTER = (
    r"^(model\.input_embed|ple_embd|ple_conv_out-1|l_last-0|l_last-1|l_last-3|"
    r"l_last-19|l_last-39|h_nextn|result_norm|result_output)$"
)


# ---------------------------------------------------------------------------
# HTTP Client for llama-server (and future compatible native server)
# ---------------------------------------------------------------------------

class LlamaServerClient:
    """Zero-dependency HTTP client with explicit tokenization & IPC timing separation."""

    def __init__(self, host: str = "127.0.0.1", port: int = 18088, timeout_s: float = 1800.0) -> None:
        self.base_url = f"http://{host}:{port}"
        self.timeout_s = timeout_s

    def _request_json(self, path: str, payload: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], float]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return json.loads(body), dt_ms

    def wait_ready(self, proc: subprocess.Popen[Any], timeout_s: float = 300.0) -> float:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"GATE_VETO_EXIT: server exited prematurely with code {rc}")
            try:
                res, _ = self._request_json("/health")
                if res.get("status") == "ok":
                    return (time.perf_counter() - t0) * 1000.0
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"Server failed to become healthy within {timeout_s}s")

    def measure_ipc_ping_ms(self, trials: int = 5) -> float:
        dts: list[float] = []
        for _ in range(trials):
            _, dt = self._request_json("/health")
            dts.append(dt)
        dts.sort()
        return dts[len(dts) // 2]

    def get_health(self) -> dict[str, Any]:
        res, _ = self._request_json("/health")
        return res

    def get_metrics_text(self) -> str:
        url = f"{self.base_url}/metrics"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=min(30.0, self.timeout_s)) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def tokenize(self, text: str, add_special: bool = True) -> tuple[list[int], float]:
        res, dt_ms = self._request_json(
            "/tokenize", {"content": text, "add_special": add_special}
        )
        return [int(t) for t in res["tokens"]], dt_ms

    def completion(
        self,
        prompt: str | Sequence[int],
        n_predict: int,
        temperature: float = 0.0,
        seed: int = MASTER_SEED,
        cache_prompt: bool = False,
        n_probs: int = 0,
        id_slot: int = -1,
        extra: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": float(temperature),
            "top_k": 1 if temperature == 0.0 else 20,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": int(seed),
            "cache_prompt": bool(cache_prompt),
            "n_probs": int(n_probs),
            "return_tokens": True,
            "stream": False,
        }
        if id_slot >= 0:
            payload["id_slot"] = int(id_slot)
        if extra:
            payload.update(extra)
        return self._request_json("/completion", payload)

    def completion_stream_ttft(
        self,
        prompt: str | Sequence[int],
        n_predict: int,
        temperature: float = 0.0,
        seed: int = MASTER_SEED,
        cache_prompt: bool = False,
        id_slot: int = -1,
    ) -> tuple[dict[str, Any], float, float]:
        """Streaming /completion measuring exact client TTFT + total E2E wall ms."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": float(temperature),
            "top_k": 1 if temperature == 0.0 else 20,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": int(seed),
            "cache_prompt": bool(cache_prompt),
            "return_tokens": True,
            "stream": True,
        }
        if id_slot >= 0:
            payload["id_slot"] = int(id_slot)

        url = f"{self.base_url}/completion"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks_text: list[str] = []
        tokens_out: list[int] = []
        final_obj: dict[str, Any] = {}

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                obj = json.loads(body)
                if ttft_ms is None and (obj.get("content") or obj.get("tokens")):
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if obj.get("content"):
                    chunks_text.append(str(obj["content"]))
                if obj.get("tokens"):
                    tokens_out.extend(int(t) for t in obj["tokens"])
                if obj.get("stop"):
                    final_obj = obj
                    break
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = e2e_ms
        final_obj["content"] = "".join(chunks_text)
        if tokens_out and not final_obj.get("tokens"):
            final_obj["tokens"] = tokens_out
        return final_obj, e2e_ms, ttft_ms


# ---------------------------------------------------------------------------
# Managed Server Context with Hard GPU Verification & Live NVML Telemetry
# ---------------------------------------------------------------------------

def verify_cuda_offload_in_log(log_text: str, require_ple: bool = True) -> dict[str, Any]:
    """Gate 6 anti-silent-CPU-fallback & exact PLE load check on llama.cpp stderr log."""
    has_cuda_device = bool(re.search(r"CUDA0\s*[:=]|ggml_cuda_init:.*RTX|offloaded\s+\d+/\d+\s+layers\s+to\s+GPU", log_text, re.I))
    m_offload = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", log_text)
    layers_gpu = int(m_offload.group(1)) if m_offload else 0
    layers_total = int(m_offload.group(2)) if m_offload else 0

    # Strict regex: NEVER match bare 'ple' or 'lazy' (which falsely match 'sampler'/'complete').
    # Require explicit per_layer_token_embd tensor or shard load log entry!
    has_ple_log = bool(
        re.search(
            r"per_layer_token_embd\.weight|per_layer_token_embd\s*=|loading\s+.*ngram.*bf16\.gguf|lazy_read:.*per_layer_token_embd",
            log_text,
            re.I,
        )
    )
    has_oom = bool(re.search(r"CUDA error.*out of memory|failed to allocate|ggml_backend_cuda_buffer_type_alloc_buffer: failed", log_text, re.I))

    if has_oom:
        raise RuntimeError("GATE_VETO_OOM: CUDA out-of-memory detected in llama.cpp startup log!")
    if not has_cuda_device or layers_gpu == 0:
        raise RuntimeError(
            "GATE_VETO_SILENT_CPU_FALLBACK: llama.cpp log shows 0 GPU layers or missing CUDA0!"
        )
    if require_ple and not has_ple_log:
        raise RuntimeError(
            "GATE_VETO_MISSING_PLE: Expected explicit per_layer_token_embd.weight load confirmation in log!"
        )
    return {
        "has_cuda_device": has_cuda_device,
        "layers_offloaded_gpu": layers_gpu,
        "layers_total": layers_total,
        "has_ple_log": has_ple_log,
    }


def build_llama_server_cmd(
    server_exe: str | Path,
    model_path: str | Path,
    ngram_path: str | Path,
    port: int,
    ctx_size: int = 8192,
    n_parallel: int = 1,
    threads: int = 12,
    threads_batch: int = 12,
    ngl: int = 99,
    cpu_moe: bool = True,
    n_cpu_moe: int | None = None,
    moe_cache_mib: int = 0,
    moe_cache_cpu_share: float = 0.0,
    flash_attn: str = "on",
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    load_mode: str = "mmap",
    lazy_mode: str = "on",
    enable_mtp: bool = False,
    mtp_n_max: int = 3,
    fit_mode: str = "off",
    fit_target_mib: int = 1024,
    batch_size: int = 2048,
    ubatch_size: int = 512,
    extra_args: Sequence[str] = (),
) -> list[str]:
    cmd = [
        str(server_exe),
        "-m", str(model_path),
        "--ple", str(ngram_path),
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", load_mode,
        "--lazy-mode", lazy_mode,
        "-ngl", str(ngl),
        "-c", str(ctx_size),
        "-np", str(n_parallel),
        "-t", str(threads),
        "-tb", str(threads_batch),
        "-b", str(batch_size),
        "-ub", str(ubatch_size),
        "-fa", flash_attn,
        "-ctk", cache_type_k,
        "-ctv", cache_type_v,
        "--fit", fit_mode,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--metrics",
        "-lv", "4",
    ]
    if fit_mode == "on":
        cmd.extend(["-fitt", str(fit_target_mib)])
    if n_cpu_moe is not None:
        cmd.extend(["-ncmoe", str(n_cpu_moe)])
    elif cpu_moe:
        cmd.append("-cmoe")
    if moe_cache_mib > 0:
        cmd.extend(["--moe-cache-mib", str(moe_cache_mib)])
        cmd.extend(["--moe-cache-cpu-share", f"{moe_cache_cpu_share:.3f}"])
    if enable_mtp:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp_n_max)])
    cmd.extend(extra_args)
    return cmd


class ManagedLlamaServer:
    """Starts llama-server OR qwen4-native --server with 100 ms telemetry & clean teardown."""

    def __init__(
        self,
        cmd: Sequence[str],
        port: int,
        log_path: str | Path,
        telemetry_csv: str | Path,
        require_ple: bool = True,
        startup_timeout_s: float = 300.0,
        wddm_cuda_pinned_baseline_mib: float = 0.0,
        engine_type: str = "llama",
        allow_cpu_only: bool = False,
    ) -> None:
        self.engine_type = engine_type.strip().lower()
        # Enforce Guardrail #3 immediately before launching anything
        base_mib, base_src = resolve_wddm_baseline_mib(
            engine_type=self.engine_type,
            cli_baseline_mib=wddm_cuda_pinned_baseline_mib,
        )
        self.cmd = list(cmd)
        self.port = port
        self.log_path = Path(log_path)
        self.telemetry_csv = Path(telemetry_csv)
        self.require_ple = require_ple
        self.startup_timeout_s = startup_timeout_s
        self.wddm_cuda_pinned_baseline_mib = base_mib
        self.wddm_baseline_source = base_src
        self.allow_cpu_only = allow_cpu_only
        self.proc: subprocess.Popen[Any] | None = None
        self.log_file: Any = None
        self.telemetry: TelemetryDaemon | None = None
        self.client = LlamaServerClient(port=port)
        self.startup_ms: float = 0.0
        self.load_verification: dict[str, Any] = {}
        self.native_pinned_bytes: int = 0
        self.telemetry_summary: dict[str, Any] = {}

    def __enter__(self) -> "ManagedLlamaServer":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_path.open("w", encoding="utf-8", errors="replace")
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"

        self.telemetry = TelemetryDaemon(
            output_csv=self.telemetry_csv,
            interval_ms=100.0,
            wddm_cuda_pinned_baseline_mib=self.wddm_cuda_pinned_baseline_mib,
            engine_type=self.engine_type,
            wddm_baseline_source=self.wddm_baseline_source,
        )
        self.telemetry.start()

        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self.telemetry.set_target_pid(self.proc.pid)
        try:
            self.startup_ms = self.client.wait_ready(self.proc, timeout_s=self.startup_timeout_s)
            self.log_file.flush()
            log_text = self.log_path.read_text(encoding="utf-8", errors="replace")
            if not self.allow_cpu_only:
                self.load_verification = verify_cuda_offload_in_log(log_text, require_ple=self.require_ple)
            if self.engine_type == "native":
                health = self.client.get_health()
                h_ver = verify_native_health_payload(
                    health, require_ple=self.require_ple, allow_cpu_only=self.allow_cpu_only
                )
                self.load_verification.update(h_ver)
                metrics_text = ""
                try:
                    metrics_text = self.client.get_metrics_text()
                except Exception:
                    metrics_text = ""
                pinned_b, pinned_src = parse_native_pinned_bytes(metrics_text=metrics_text, log_text=log_text)
                self.native_pinned_bytes = pinned_b
                self.telemetry.set_native_reported_pinned_bytes(pinned_b, source=pinned_src)
                self.load_verification["native_pinned_bytes"] = pinned_b
                self.load_verification["wddm_baseline_source"] = pinned_src
            # Red-Team #50 Ruling 2: record steady post-init WDDM baseline right after CUDA/model init
            post_init_wddm = self.telemetry.mark_post_init()
            self.load_verification["post_init_wddm_shared_mib"] = (
                round(post_init_wddm, 2) if post_init_wddm is not None else None
            )
        except Exception:
            self._shutdown()
            raise
        return self

    def _shutdown(self) -> None:
        if self.proc is not None:
            # Capture high-water-mark qwen4_pinned_host_bytes from live /metrics before terminating native server
            if self.engine_type == "native" and self.proc.poll() is None and self.telemetry is not None:
                try:
                    url = f"{self.client.base_url}/metrics"
                    req = urllib.request.Request(url, method="GET")
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        mtxt = resp.read().decode("utf-8", errors="replace")
                    final_pb, final_src = parse_native_pinned_bytes(metrics_text=mtxt)
                    if final_pb > self.native_pinned_bytes:
                        self.native_pinned_bytes = final_pb
                        self.telemetry.set_native_reported_pinned_bytes(final_pb, source=final_src)
                        self.load_verification["native_pinned_bytes"] = final_pb
                        self.load_verification["wddm_baseline_source"] = final_src
                except Exception:
                    pass
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
            self.proc = None
        if self.telemetry is not None:
            self.telemetry_summary = self.telemetry.stop()
            self.telemetry = None
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._shutdown()


# ---------------------------------------------------------------------------
# Subprocess Runner with Hard Non-Zero Check & Telemetry (llama-debug / perplexity)
# ---------------------------------------------------------------------------

def run_subprocess_with_telemetry(
    cmd: Sequence[str],
    log_path: str | Path,
    telemetry_csv: str | Path,
    timeout_s: float = 1800.0,
    wddm_cuda_pinned_baseline_mib: float = 0.0,
    engine_type: str = "llama",
) -> dict[str, Any]:
    lp = Path(log_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    etype = engine_type.strip().lower()
    base_mib, base_src = resolve_wddm_baseline_mib(
        engine_type=etype, cli_baseline_mib=wddm_cuda_pinned_baseline_mib
    )
    td = TelemetryDaemon(
        output_csv=telemetry_csv,
        interval_ms=100.0,
        wddm_cuda_pinned_baseline_mib=base_mib,
        engine_type=etype,
        wddm_baseline_source=base_src,
    )
    td.start()
    t0 = time.perf_counter()
    with lp.open("w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        td.set_target_pid(proc.pid)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
            telem = td.stop()
            raise TimeoutError(f"Command timed out after {timeout_s}s: {cmd}")
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if etype == "native":
        log_txt = lp.read_text(encoding="utf-8", errors="replace")
        pinned_b, pinned_src = parse_native_pinned_bytes(log_text=log_txt)
        td.set_native_reported_pinned_bytes(pinned_b, source=pinned_src)
    telem = td.stop()
    if rc != 0:
        tail = lp.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"GATE_VETO_NONZERO_EXIT (rc={rc}): {' '.join(cmd)}\n--- LOG TAIL ---\n{tail}")
    return {
        "returncode": rc,
        "wall_ms": round(wall_ms, 3),
        "log_path": str(lp),
        "telemetry": telem,
    }


def _resolve_engine_server_cmd(
    args: argparse.Namespace,
    ctx_size: int,
    enable_mtp: bool,
    n_parallel: int = 1,
    threads: int | None = None,
    moe_cache_mib: int | None = None,
    moe_cache_cpu_share: float | None = None,
    kv_nvme_path: str | Path | None = None,
    mtp_n_max_override: int | None = None,
    mtp_shortlist_k_override: int | None = None,
) -> tuple[list[str], float]:
    """Build llama-server OR qwen4-native --server command + allowed WDDM baseline."""
    etype = getattr(args, "engine_type", "llama").strip().lower()
    eff_threads = int(threads if threads is not None else args.threads)
    eff_mtp_n_max = int(mtp_n_max_override if mtp_n_max_override is not None else args.mtp_n_max)
    eff_shortlist_k = (
        mtp_shortlist_k_override
        if mtp_shortlist_k_override is not None
        else getattr(args, "mtp_shortlist_k", None)
    )
    if etype == "native":
        # Guardrail #3: hard-forbid non-zero CLI WDDM baseline for native engine!
        cli_b = args.wddm_mtp_baseline_mib if enable_mtp else args.wddm_cuda_baseline_mib
        resolve_wddm_baseline_mib("native", cli_baseline_mib=cli_b)
        native_exe = Path(args.native_exe)
        cmd = build_native_server_cmd(
            native_exe=native_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            port=args.port,
            ctx_size=ctx_size,
            threads=eff_threads,
            gpu_budget_mib=args.gpu_budget_mib,
            ram_budget_mib=args.ram_budget_mib,
            ngram_cache_mib=args.ngram_cache_mib,
            enable_mtp=enable_mtp,
            mtp_draft_max=eff_mtp_n_max,
            mtp_shortlist_k=eff_shortlist_k if enable_mtp else None,
            prefill_tc=getattr(args, "prefill_tc", None),
            cpu_vnni=bool(getattr(args, "cpu_vnni", False)),
            kv_nvme_path=kv_nvme_path,
        )
        return cmd, 0.0

    server_exe = Path(args.llama_dir) / ("llama-server.exe" if os.name == "nt" else "llama-server")
    eff_cache = int(moe_cache_mib if moe_cache_mib is not None else args.moe_cache_mib)
    eff_share = float(moe_cache_cpu_share if moe_cache_cpu_share is not None else args.moe_cache_cpu_share)
    wddm_base = float(args.wddm_mtp_baseline_mib if enable_mtp else args.wddm_cuda_baseline_mib)
    cmd = build_llama_server_cmd(
        server_exe=server_exe,
        model_path=args.model,
        ngram_path=args.ngram,
        port=args.port,
        ctx_size=ctx_size,
        n_parallel=n_parallel,
        threads=eff_threads,
        threads_batch=eff_threads,
        ngl=99,
        cpu_moe=(args.n_cpu_moe is None),
        n_cpu_moe=args.n_cpu_moe,
        moe_cache_mib=eff_cache,
        moe_cache_cpu_share=eff_share,
        flash_attn="on",
        cache_type_k=args.kv_type,
        cache_type_v=args.kv_type,
        enable_mtp=enable_mtp,
        mtp_n_max=args.mtp_n_max,
    )
    return cmd, wddm_base


# ---------------------------------------------------------------------------
# Thermal Warmup Helper
# ---------------------------------------------------------------------------

def thermal_warmup(client: LlamaServerClient, rounds: int = 2) -> list[dict[str, Any]]:
    """Run short deterministic warmup decode passes so RTX 4060 enters thermal steady-state."""
    prompt = "Explain Ada Lovelace L2 cache architecture and GDDR6 memory channels in concise technical prose."
    recs: list[dict[str, Any]] = []
    for r in range(rounds):
        res, wall_ms = client.completion(prompt=prompt, n_predict=96, temperature=0.0, cache_prompt=False)
        recs.append({"round": r, "wall_ms": round(wall_ms, 2), "timings": res.get("timings", {})})
    return recs


# ---------------------------------------------------------------------------
# Mode 1: Fair Anti-Strawman Config Sweep (Gate 3.1)
# ---------------------------------------------------------------------------

def run_config_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Sweep offload, FlashAttention, and CPU thread counts under strict Gate 5 WDDM limits."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_exe = Path(args.llama_dir) / ("llama-server.exe" if os.name == "nt" else "llama-server")

    before_snap = capture_host_snapshot("sweep_before")
    sweep_prompt = GREEDY_PROMPTS[0]["prompt"]

    candidates: list[dict[str, Any]] = [
        # Group A: Offload & MoE Cache strategy (threads=12 baseline, fa=on, f16 KV)
        # Sized carefully for live RTX 4060 8 GiB WDDM headroom (zero shared-mem spillover!)
        {"id": "cmoe_cache0_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 0, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache512_s0_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 512, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache1024_s0_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 1024, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache1536_s0_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 1536, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache2048_s0_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 2048, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache1024_s05_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 1024, "moe_cache_cpu_share": 0.5, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache1024_s10_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 1024, "moe_cache_cpu_share": 1.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache1536_s10_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 1536, "moe_cache_cpu_share": 1.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "cmoe_cache1024_s10_lm_none_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 1024, "moe_cache_cpu_share": 1.0, "fa": "on", "t": 12, "tb": 12, "load_mode": "none"},
        {"id": "ncmoe38_t12", "cpu_moe": False, "n_cpu_moe": 38, "moe_cache_mib": 0, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "ncmoe36_t12", "cpu_moe": False, "n_cpu_moe": 36, "moe_cache_mib": 0, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        {"id": "ncmoe34_t12", "cpu_moe": False, "n_cpu_moe": 34, "moe_cache_mib": 0, "moe_cache_cpu_share": 0.0, "fa": "on", "t": 12, "tb": 12},
        # Group B: FlashAttention OFF vs ON comparison (same base offload)
        {"id": "cmoe_cache1024_fa_off_t12", "cpu_moe": True, "n_cpu_moe": None, "moe_cache_mib": 1024, "moe_cache_cpu_share": 0.0, "fa": "off", "t": 12, "tb": 12},
    ]
    # Group C: CPU thread sweep (Gate 3.1 mandatory: 6, 10, 12, 14, 16, 20)
    # Applied dynamically to the best valid offload config after Group A/B!

    results: list[dict[str, Any]] = []

    def eval_candidate(cfg: dict[str, Any]) -> dict[str, Any]:
        cid = cfg["id"]
        cmd = build_llama_server_cmd(
            server_exe=server_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            port=args.port,
            ctx_size=args.ctx_size,
            n_parallel=1,
            threads=cfg["t"],
            threads_batch=cfg["tb"],
            ngl=99,
            cpu_moe=cfg["cpu_moe"],
            n_cpu_moe=cfg["n_cpu_moe"],
            moe_cache_mib=cfg["moe_cache_mib"],
            moe_cache_cpu_share=cfg["moe_cache_cpu_share"],
            flash_attn=cfg["fa"],
            cache_type_k="f16",
            cache_type_v="f16",
            load_mode=cfg.get("load_mode", "mmap"),
            enable_mtp=cfg.get("mtp", False),
            mtp_n_max=cfg.get("mtp_n_max", 3),
        )
        entry: dict[str, Any] = {"config": cfg, "argv": cmd}
        try:
            with ManagedLlamaServer(
                cmd=cmd,
                port=args.port,
                log_path=out_dir / f"sweep_{cid}.log",
                telemetry_csv=out_dir / f"sweep_{cid}_telem.csv",
                wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
            ) as srv:
                ipc_ms = srv.client.measure_ipc_ping_ms()
                sweep_toks, tok_ms = srv.client.tokenize(sweep_prompt)
                thermal_warmup(srv.client, rounds=1)
                res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                    prompt=sweep_toks, n_predict=128, temperature=0.0, cache_prompt=False
                )
                dm = from_llama_server_response(
                    workload_id=f"sweep_{cid}",
                    response_json=res,
                    e2e_wall_ms=tok_ms + wall_ms,
                    ttft_ms=tok_ms + ttft_ms,
                    measured_tokenize_ms=tok_ms,
                    measured_ipc_ms=ipc_ms,
                ).to_metrics()
                entry["status"] = "OK"
                entry["load_verification"] = srv.load_verification
                entry["metrics"] = dm
            entry["telemetry"] = srv.telemetry_summary
            entry["host_gates_pass"] = srv.telemetry_summary["gates"]["all_host_gates_pass"]
        except Exception as exc:
            entry["status"] = "FAILED"
            entry["error"] = str(exc)
            entry["host_gates_pass"] = False
        return entry

    for cfg in candidates:
        results.append(eval_candidate(cfg))

    # Pick fastest valid offload config for mandatory i5-14600KF thread sweep (6, 10, 12, 14, 16, 20)
    valid_a = [r for r in results if r["status"] == "OK" and r["host_gates_pass"] and r["config"]["fa"] == "on"]
    if valid_a:
        best_a = min(valid_a, key=lambda r: r["metrics"]["core_inference"]["decode_win_ms"])
        base_cfg = dict(best_a["config"])
        for thr in (6, 10, 14, 16, 20):
            tcfg = dict(base_cfg)
            tcfg["id"] = f"thread_sweep_t{thr}"
            tcfg["t"] = thr
            tcfg["tb"] = thr
            results.append(eval_candidate(tcfg))

    after_snap = capture_host_snapshot("sweep_after")
    host_check = verify_host_invariants(before_snap, after_snap)

    report = {
        "schema": "qwen4_llama_sweep_v1",
        "timestamp_utc": utc_now_iso(),
        "host_guard": host_check,
        "results": results,
    }
    atomic_write_json(out_dir / "config_sweep.json", report)
    return report


def run_threads_and_mtp_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Part 2 sweep: cache 1536 vs 1792, mandatory i5-14600KF threads (6,10,12,14,16,20), and MTP n_max=2,3."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_exe = Path(args.llama_dir) / ("llama-server.exe" if os.name == "nt" else "llama-server")
    before_snap = capture_host_snapshot("sweep2_before")
    sweep_prompt = GREEDY_PROMPTS[0]["prompt"]

    cfgs: list[dict[str, Any]] = [
        {"id": "cmoe_cache1792_s0_t12", "moe_cache_mib": 1792, "t": 12, "tb": 12, "mtp": False, "mtp_n_max": 0},
        {"id": "cmoe_cache1536_s0_t6", "moe_cache_mib": 1536, "t": 6, "tb": 6, "mtp": False, "mtp_n_max": 0},
        {"id": "cmoe_cache1536_s0_t10", "moe_cache_mib": 1536, "t": 10, "tb": 10, "mtp": False, "mtp_n_max": 0},
        {"id": "cmoe_cache1536_s0_t12", "moe_cache_mib": 1536, "t": 12, "tb": 12, "mtp": False, "mtp_n_max": 0},
        {"id": "cmoe_cache1536_s0_t14", "moe_cache_mib": 1536, "t": 14, "tb": 14, "mtp": False, "mtp_n_max": 0},
        {"id": "cmoe_cache1536_s0_t16", "moe_cache_mib": 1536, "t": 16, "tb": 16, "mtp": False, "mtp_n_max": 0},
        {"id": "cmoe_cache1536_s0_t20", "moe_cache_mib": 1536, "t": 20, "tb": 20, "mtp": False, "mtp_n_max": 0},
        {"id": "cmoe_cache1536_s0_t14_mtp2", "moe_cache_mib": 1536, "t": 14, "tb": 14, "mtp": True, "mtp_n_max": 2},
        {"id": "cmoe_cache1536_s0_t14_mtp3", "moe_cache_mib": 1536, "t": 14, "tb": 14, "mtp": True, "mtp_n_max": 3},
        {"id": "cmoe_cache1280_s0_t14_mtp3", "moe_cache_mib": 1280, "t": 14, "tb": 14, "mtp": True, "mtp_n_max": 3},
    ]

    results: list[dict[str, Any]] = []
    for cfg in cfgs:
        cid = cfg["id"]
        cmd = build_llama_server_cmd(
            server_exe=server_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            port=args.port,
            ctx_size=args.ctx_size,
            n_parallel=1,
            threads=cfg["t"],
            threads_batch=cfg["tb"],
            ngl=99,
            cpu_moe=True,
            moe_cache_mib=cfg["moe_cache_mib"],
            moe_cache_cpu_share=0.0,
            flash_attn="on",
            cache_type_k="f16",
            cache_type_v="f16",
            load_mode="mmap",
            lazy_mode="on",
            enable_mtp=cfg["mtp"],
            mtp_n_max=max(1, cfg["mtp_n_max"]),
        )
        entry: dict[str, Any] = {"config": cfg, "argv": cmd}
        try:
            with ManagedLlamaServer(
                cmd=cmd,
                port=args.port,
                log_path=out_dir / f"sweep2_{cid}.log",
                telemetry_csv=out_dir / f"sweep2_{cid}_telem.csv",
                wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
            ) as srv:
                ipc_ms = srv.client.measure_ipc_ping_ms()
                sweep_toks, tok_ms = srv.client.tokenize(sweep_prompt)
                thermal_warmup(srv.client, rounds=1)
                res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                    prompt=sweep_toks, n_predict=160, temperature=0.0, cache_prompt=False
                )
                dm = from_llama_server_response(
                    workload_id=f"sweep2_{cid}",
                    response_json=res,
                    e2e_wall_ms=tok_ms + wall_ms,
                    ttft_ms=tok_ms + ttft_ms,
                    measured_tokenize_ms=tok_ms,
                    measured_ipc_ms=ipc_ms,
                ).to_metrics()
                entry["status"] = "OK"
                entry["load_verification"] = srv.load_verification
                entry["metrics"] = dm
            entry["telemetry"] = srv.telemetry_summary
            entry["host_gates_pass"] = srv.telemetry_summary["gates"]["all_host_gates_pass"]
        except Exception as exc:
            entry["status"] = "FAILED"
            entry["error"] = str(exc)
            entry["host_gates_pass"] = False
        results.append(entry)

    after_snap = capture_host_snapshot("sweep2_after")
    report = {
        "schema": "qwen4_llama_sweep_part2_v1",
        "timestamp_utc": utc_now_iso(),
        "wddm_cuda_baseline_mib": args.wddm_cuda_baseline_mib,
        "host_guard": verify_host_invariants(before_snap, after_snap),
        "results": results,
    }
    atomic_write_json(out_dir / "config_sweep_part2.json", report)
    return report


# ---------------------------------------------------------------------------
# Mode 2: Golden Oracle Truth Package Generator (Gate 3.3 & Gate 4)
# ---------------------------------------------------------------------------

def run_oracle_dump(args: argparse.Namespace) -> dict[str, Any]:
    """Generate immutable Golden Oracle truth files on Tony + full SHA-256 seal."""
    golden_dir = Path(args.golden_dir)
    check_golden_immutable(golden_dir, allow_create=True)
    golden_dir.mkdir(parents=True, exist_ok=True)

    llama_dir = Path(args.llama_dir)
    ext = ".exe" if os.name == "nt" else ""
    dumper_exe = llama_dir / f"oracle_dumper{ext}"
    server_exe = llama_dir / f"llama-server{ext}"
    ppl_exe = llama_dir / f"llama-perplexity{ext}"
    if not dumper_exe.is_file():
        raise FileNotFoundError(f"Missing official C-API oracle_dumper binary: {dumper_exe}")

    # Pre-flight Gate 0 asset verification (NEVER skip full SHA-256 when sealing Golden Oracle!)
    if args.skip_full_hash:
        raise ValueError("GATE_VETO_SKIP_HASH: --skip-full-hash is forbidden during --mode oracle-dump!")
    verify_sha256(args.model, CANONICAL_MODEL_SHA256)
    verify_sha256(args.ngram, CANONICAL_NGRAM_SHA256)

    before_snap = capture_host_snapshot("oracle_before")

    # 1. Materialize immutable deterministic corpus
    corpus_dir = golden_dir / "corpus"
    corpus_manifest_path = export_corpus_manifest(corpus_dir, include_niah_lengths=NIAH_LENGTHS)

    # 2. Full-vocab FP32 Logits + Full-Tensor Binary Layer Hidden-States + A/A Determinism + N-gram Counterfactual
    logits_dir = golden_dir / "logits"
    logits_dir.mkdir(exist_ok=True)
    probe_prompt = GREEDY_PROMPTS[-1]["prompt"]  # logits_oracle_short
    ngram_probe_prompt = GREEDY_PROMPTS[-2]["prompt"]  # ngram_probe_zh_en
    probe_prompt_file = logits_dir / "probe_prompt.txt"
    ngram_prompt_file = logits_dir / "ngram_probe_prompt.txt"
    probe_prompt_file.write_text(probe_prompt, encoding="utf-8")
    ngram_prompt_file.write_text(ngram_probe_prompt, encoding="utf-8")

    common_dumper_flags = [
        "-m", str(args.model),
        "-ngl", "99",
        "-fa", "on",
        "-t", str(args.threads),
        "-c", "2048",
    ]
    if args.n_cpu_moe is not None:
        common_dumper_flags.extend(["-ncmoe", str(args.n_cpu_moe)])
    else:
        common_dumper_flags.append("-cmoe")
    if args.moe_cache_mib > 0:
        common_dumper_flags.extend(["--moe-cache-mib", str(args.moe_cache_mib)])
        common_dumper_flags.extend(["--moe-cache-cpu-share", f"{args.moe_cache_cpu_share:.3f}"])

    # 2a. Run A1 (Golden full-vocab FP32 logits + FULL binary .q4dump probe layers WITH 40.96 GB BF16 N-gram)
    a1_dir = logits_dir / "run_a1_with_ngram"
    a1_dir.mkdir(exist_ok=True)
    r_a1 = run_subprocess_with_telemetry(
        [str(dumper_exe), *common_dumper_flags, "--ple", str(args.ngram), "--prompt-file", str(probe_prompt_file), "--out-dir", str(a1_dir), "--dump-layers"],
        log_path=a1_dir / "oracle_dumper.log",
        telemetry_csv=a1_dir / "telem.csv",
        wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
    )

    # 2b. Run A2 (A/A Determinism repeatability proof)
    a2_dir = logits_dir / "run_a2_determinism"
    a2_dir.mkdir(exist_ok=True)
    r_a2 = run_subprocess_with_telemetry(
        [str(dumper_exe), *common_dumper_flags, "--ple", str(args.ngram), "--prompt-file", str(probe_prompt_file), "--out-dir", str(a2_dir)],
        log_path=a2_dir / "oracle_dumper.log",
        telemetry_csv=a2_dir / "telem.csv",
        wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
    )

    a1_meta = json.loads((a1_dir / "meta.json").read_text(encoding="utf-8"))
    dumped_layers = a1_meta.get("dumped_layers", [])
    if len(dumped_layers) < 8:
        raise RuntimeError(f"GATE_VETO_MISSING_LAYERS: Expected >=8 probe layer .q4dump files, got {dumped_layers}")

    # 2c. 40.96 GB BF16 N-gram Counterfactual Proof (Real BF16 N-gram vs Zero-Payload Sparse Control)
    ng_real_dir = logits_dir / "ngram_probe_real"
    ng_zero_dir = logits_dir / "ngram_probe_zero_control"
    ng_real_dir.mkdir(exist_ok=True)
    ng_zero_dir.mkdir(exist_ok=True)
    tmp_sparse_ctrl = golden_dir.parent / "_tmp_sparse_zero_ngram_ctrl.gguf"

    r_ng_real = run_subprocess_with_telemetry(
        [str(dumper_exe), *common_dumper_flags, "--ple", str(args.ngram), "--prompt-file", str(ngram_prompt_file), "--out-dir", str(ng_real_dir), "--dump-layers"],
        log_path=ng_real_dir / "oracle_dumper.log",
        telemetry_csv=ng_real_dir / "telem.csv",
        wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
    )
    try:
        sparse_meta = create_sparse_zero_ngram_control_gguf(args.ngram, tmp_sparse_ctrl)
        r_ng_zero = run_subprocess_with_telemetry(
            [str(dumper_exe), *common_dumper_flags, "--ple", str(tmp_sparse_ctrl), "--prompt-file", str(ngram_prompt_file), "--out-dir", str(ng_zero_dir), "--dump-layers"],
            log_path=ng_zero_dir / "oracle_dumper.log",
            telemetry_csv=ng_zero_dir / "telem.csv",
            wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
        )
    finally:
        if tmp_sparse_ctrl.exists():
            tmp_sparse_ctrl.unlink()

    # Compare A1 vs A2 and Real N-gram vs Zero-Control N-gram
    a1_logits = read_f32_bin(a1_dir / "logits.bin")
    a2_logits = read_f32_bin(a2_dir / "logits.bin")
    aa_logits_cmp = compare_full_vocab_logits(a1_logits, a2_logits, name="aa_determinism_logits")

    ng_real_logits = read_f32_bin(ng_real_dir / "logits.bin")
    ng_zero_logits = read_f32_bin(ng_zero_dir / "logits.bin")
    ngram_proof = verify_ngram_counterfactual(
        ng_real_logits,
        ng_zero_logits,
        io_read_bytes_delta=r_ng_real["telemetry"]["proc_io_read_delta_bytes"],
    )
    parsed_layers = {name: {"file": f"logits/run_a1_with_ngram/layer_{name}.q4dump"} for name in dumped_layers}

    # 3. 5-Domain Deterministic Greedy Sequences (MTP-OFF Golden + A/A + MTP-ON Equivalence!)
    greedy_dir = golden_dir / "greedy"
    greedy_dir.mkdir(exist_ok=True)
    greedy_records: dict[str, Any] = {}

    for mode_tag, use_mtp in [("mtp_off_a1", False), ("mtp_off_a2", False), ("mtp_on", True)]:
        g_threads = args.mtp_threads if (use_mtp and args.mtp_threads is not None) else args.threads
        g_cache = args.mtp_moe_cache_mib if (use_mtp and args.mtp_moe_cache_mib is not None) else args.moe_cache_mib
        g_share = args.mtp_cpu_share if (use_mtp and args.mtp_cpu_share is not None) else args.moe_cache_cpu_share
        g_wddm_base = args.wddm_mtp_baseline_mib if use_mtp else args.wddm_cuda_baseline_mib
        cmd = build_llama_server_cmd(
            server_exe=server_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            port=args.port,
            ctx_size=4096,
            n_parallel=1,
            threads=g_threads,
            threads_batch=g_threads,
            ngl=99,
            cpu_moe=(args.n_cpu_moe is None),
            n_cpu_moe=args.n_cpu_moe,
            moe_cache_mib=g_cache,
            moe_cache_cpu_share=g_share,
            flash_attn="on",
            cache_type_k="f16",
            cache_type_v="f16",
            enable_mtp=use_mtp,
            mtp_n_max=args.mtp_n_max,
        )
        mode_out: list[dict[str, Any]] = []
        with ManagedLlamaServer(
            cmd=cmd,
            port=args.port,
            log_path=greedy_dir / f"{mode_tag}_server.log",
            telemetry_csv=greedy_dir / f"{mode_tag}_telem.csv",
            wddm_cuda_pinned_baseline_mib=g_wddm_base,
        ) as srv:
            ipc_ms = srv.client.measure_ipc_ping_ms()
            thermal_warmup(srv.client, rounds=1)
            for item in GREEDY_PROMPTS[:5]:  # The 5 primary domains (>= 256 tokens each)
                toks_in, tok_ms = srv.client.tokenize(item["prompt"])
                res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                    prompt=toks_in,
                    n_predict=item["max_tokens"],
                    temperature=0.0,
                    seed=MASTER_SEED,
                    cache_prompt=False,
                )
                dm = from_llama_server_response(
                    workload_id=f"{mode_tag}_{item['id']}",
                    response_json=res,
                    e2e_wall_ms=tok_ms + wall_ms,
                    ttft_ms=tok_ms + ttft_ms,
                    measured_tokenize_ms=tok_ms,
                    measured_ipc_ms=ipc_ms,
                ).to_metrics()
                mode_out.append(
                    {
                        "id": item["id"],
                        "domain": item["domain"],
                        "prompt_tokens": toks_in,
                        "output_tokens": res.get("tokens", []),
                        "output_text": res.get("content", ""),
                        "metrics": dm,
                    }
                )
        greedy_records[mode_tag] = {
            "runs": mode_out,
            "telemetry": srv.telemetry_summary,
        }
        atomic_write_json(greedy_dir / f"{mode_tag}.json", greedy_records[mode_tag])

    # Cross-check A/A greedy determinism & MTP-ON vs MTP-OFF lossless equivalence
    aa_greedy_checks: list[dict[str, Any]] = []
    mtp_equiv_checks: list[dict[str, Any]] = []
    for r1, r2, rm in zip(
        greedy_records["mtp_off_a1"]["runs"],
        greedy_records["mtp_off_a2"]["runs"],
        greedy_records["mtp_on"]["runs"],
    ):
        if r1["output_tokens"] and r2["output_tokens"]:
            aa_greedy_checks.append(
                {"id": r1["id"], **compare_greedy_sequences(r1["output_tokens"], r2["output_tokens"], require_exact=False)}
            )
        if r1["output_tokens"] and rm["output_tokens"]:
            mtp_equiv_checks.append(
                {"id": r1["id"], **compare_greedy_sequences(r1["output_tokens"], rm["output_tokens"], require_exact=True)}
            )

    # 4. Teacher-Forced PPL (Code + Prose) via official llama-perplexity (--kl-divergence-base)
    ppl_dir = golden_dir / "ppl"
    ppl_dir.mkdir(exist_ok=True)
    ppl_results: dict[str, Any] = {}
    for seg_name in ("code", "prose"):
        seg_file = corpus_dir / f"ppl_{seg_name}.txt"
        ppl_cmd = [
            str(ppl_exe),
            "-m", str(args.model),
            "--ple", str(args.ngram),
            "-ot", "per_layer_token_embd=CPU",
            "--load-mode", "mmap",
            "--lazy-mode", "on",
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "f16",
            "-ctv", "f16",
            "-t", str(args.threads),
            "-c", "2048",
            "-b", "512",
            "--chunks", str(args.ppl_chunks),
            "-f", str(seg_file),
            "--kl-divergence-base", str(ppl_dir / f"{seg_name}_kld_base.bin"),
        ]
        if args.n_cpu_moe is not None:
            ppl_cmd.extend(["-ncmoe", str(args.n_cpu_moe)])
        else:
            ppl_cmd.append("-cmoe")
        if args.moe_cache_mib > 0:
            ppl_cmd.extend(["--moe-cache-mib", str(args.moe_cache_mib)])
            ppl_cmd.extend(["--moe-cache-cpu-share", f"{args.moe_cache_cpu_share:.3f}"])
        pr = run_subprocess_with_telemetry(
            ppl_cmd,
            log_path=ppl_dir / f"ppl_{seg_name}.log",
            telemetry_csv=ppl_dir / f"ppl_{seg_name}_telem.csv",
            timeout_s=3600.0,
            wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
        )
        log_txt = (ppl_dir / f"ppl_{seg_name}.log").read_text(encoding="utf-8", errors="replace")
        m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", log_txt)
        ppl_results[seg_name] = {
            "ppl": float(m_ppl.group(1)) if m_ppl else None,
            "ppl_stderr": float(m_ppl.group(2)) if m_ppl else None,
            "wall_ms": pr["wall_ms"],
            "telemetry": pr["telemetry"],
        }
    atomic_write_json(ppl_dir / "ppl_summary.json", ppl_results)

    # 4b. Bucketed Teacher-Forced Top-64 Logprobs & Bucketed PPL across [0,2K), [2K,8K), [8K,16K), [16K,32K)
    bucket_dir = golden_dir / "teacher_forced_buckets"
    bucket_dir.mkdir(exist_ok=True)
    bucket_ctx = max(8192, min(32768, args.bucket_ctx_size))
    bucket_moe_cache = min(args.moe_cache_mib, 768)
    bucket_cmd = build_llama_server_cmd(
        server_exe=server_exe,
        model_path=args.model,
        ngram_path=args.ngram,
        port=args.port,
        ctx_size=bucket_ctx + 512,
        n_parallel=1,
        threads=args.threads,
        threads_batch=args.threads,
        ngl=99,
        cpu_moe=(args.n_cpu_moe is None),
        n_cpu_moe=args.n_cpu_moe,
        moe_cache_mib=bucket_moe_cache,
        moe_cache_cpu_share=args.moe_cache_cpu_share,
        flash_attn="on",
        cache_type_k="f16",
        cache_type_v="f16",
        enable_mtp=False,
    )
    bucket_summary: dict[str, Any] = {}
    with ManagedLlamaServer(
        cmd=bucket_cmd,
        port=args.port,
        log_path=bucket_dir / "bucket_server.log",
        telemetry_csv=bucket_dir / "bucket_telem.csv",
        wddm_cuda_pinned_baseline_mib=args.wddm_cuda_baseline_mib,
    ) as srv:
        # Build long deterministic code & prose streams covering up to bucket_ctx tokens
        long_corpus = generate_ppl_corpus(
            code_target_chars=int(bucket_ctx * 3.8),
            prose_target_chars=int(bucket_ctx * 3.8),
        )
        # Deterministic probe windows per Red-Team context bucket (16 contiguous tokens per bucket)
        bucket_starts = [p for p in (512, 4096, 12288, 24576) if p + 32 < bucket_ctx]
        for seg_name in ("code", "prose"):
            toks, _ = srv.client.tokenize(long_corpus["segments"][seg_name]["text"])
            if len(toks) < bucket_ctx:
                toks = toks[: len(toks)]
            seg_positions: dict[str, Any] = {}
            for start_pos in bucket_starts:
                if start_pos + 16 >= len(toks):
                    continue
                for offset in range(16):
                    pos = start_pos + offset
                    prefix = toks[: pos + 1]
                    target_next = toks[pos + 1]
                    res, _ = srv.client.completion(
                        prompt=prefix,
                        n_predict=4,
                        temperature=0.0,
                        seed=MASTER_SEED,
                        cache_prompt=True,
                        n_probs=64,
                        id_slot=0,
                        extra={"post_sampling_probs": False, "ignore_eos": True},
                    )
                    cprobs = res.get("completion_probabilities", [])
                    top_map: dict[int, float] = {}
                    if cprobs and isinstance(cprobs[0], dict):
                        for entry in cprobs[0].get("top_logprobs", cprobs[0].get("probs", [])):
                            tid = int(entry["id"])
                            if "logprob" in entry:
                                lp = float(entry["logprob"])
                            else:
                                lp = math.log(max(1e-15, float(entry["prob"])))
                            top_map[tid] = lp
                    if len(top_map) < 32:
                        raise RuntimeError(
                            f"GATE_VETO_EMPTY_TOP64: Expected >=32 logprob entries at {seg_name}[pos={pos}], "
                            f"got {len(top_map)} (raw completion_probabilities={str(cprobs)[:240]})"
                        )
                    floor_lp = min(top_map.values()) - 1.0
                    seg_positions[str(pos)] = {
                        "pos": pos,
                        "target_token": int(target_next),
                        "target_logprob": float(top_map.get(int(target_next), floor_lp)),
                        "target_in_top64": int(target_next) in top_map,
                        "topk_logprobs": {str(k): v for k, v in top_map.items()},
                    }
            atomic_write_json(
                bucket_dir / f"top64_{seg_name}.json",
                {"segment": seg_name, "bucket_starts": bucket_starts, "positions": seg_positions},
            )
            bucket_summary[seg_name] = {"n_positions": len(seg_positions), "bucket_starts": bucket_starts}
    bucket_summary["telemetry"] = srv.telemetry_summary

    after_snap = capture_host_snapshot("oracle_after")
    host_check = verify_host_invariants(before_snap, after_snap)

    summary = {
        "schema": "qwen4_golden_oracle_summary_v1",
        "provenance": collect_run_provenance(
            argv=sys.argv,
            binary_path=server_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            model_sha256=CANONICAL_MODEL_SHA256,
            ngram_sha256=CANONICAL_NGRAM_SHA256,
        ),
        "aa_logits_determinism": aa_logits_cmp,
        "aa_greedy_determinism": aa_greedy_checks,
        "mtp_lossless_equivalence": mtp_equiv_checks,
        "ngram_counterfactual_proof": ngram_proof,
        "ngram_sparse_control_meta": sparse_meta,
        "probe_layer_tensor_count": len(parsed_layers),
        "ppl_results": ppl_results,
        "teacher_forced_buckets": bucket_summary,
        "host_guard": host_check,
        "corpus_manifest": str(corpus_manifest_path),
    }
    atomic_write_json(golden_dir / "ORACLE_SUMMARY.json", summary)

    # Seal Golden Directory with full SHA-256 manifest
    seal_path = seal_golden_directory(golden_dir, metadata={"model_sha256": CANONICAL_MODEL_SHA256, "ngram_sha256": CANONICAL_NGRAM_SHA256})
    summary["seal_path"] = str(seal_path)
    return summary


# ---------------------------------------------------------------------------
# Mode 3: Full 5-Workload Official Speed Benchmark Suite (Gate 3.1 & 3.2)
# ---------------------------------------------------------------------------

def run_concurrency_2way(
    args: argparse.Namespace,
    out_dir: Path | None = None,
    enable_mtp: bool = True,
) -> dict[str, Any]:
    """Run 2-way light concurrency benchmark (supports both --engine-type llama and native)."""
    out_dir = out_dir or Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etype = getattr(args, "engine_type", "llama").strip().lower()
    c2_threads = args.mtp_threads if (etype == "llama" and args.mtp_threads is not None) else args.threads
    c2_cache = min(args.mtp_moe_cache_mib if args.mtp_moe_cache_mib is not None else args.moe_cache_mib, 1280)
    c2_share = args.mtp_cpu_share if args.mtp_cpu_share is not None else args.moe_cache_cpu_share

    cmd_2way, wddm_base = _resolve_engine_server_cmd(
        args,
        ctx_size=max(8192, args.ctx_size),
        enable_mtp=enable_mtp,
        n_parallel=2,
        threads=c2_threads,
        moe_cache_mib=c2_cache,
        moe_cache_cpu_share=c2_share,
    )
    with ManagedLlamaServer(
        cmd=cmd_2way,
        port=args.port,
        log_path=out_dir / f"bench_2way_concurrency_{etype}.log",
        telemetry_csv=out_dir / f"bench_2way_concurrency_{etype}_telem.csv",
        wddm_cuda_pinned_baseline_mib=wddm_base,
        engine_type=etype,
    ) as srv:
        ipc_ms = srv.client.measure_ipc_ping_ms()
        thermal_warmup(srv.client, rounds=1)
        p0, p1 = GREEDY_PROMPTS[0]["prompt"], GREEDY_PROMPTS[1]["prompt"]
        t0_ids, tok0_ms = srv.client.tokenize(p0)
        t1_ids, tok1_ms = srv.client.tokenize(p1)
        t_wall0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(srv.client.completion_stream_ttft, t0_ids, 160, 0.0, MASTER_SEED, False, 0)
            f1 = pool.submit(srv.client.completion_stream_ttft, t1_ids, 160, 0.0, MASTER_SEED + 1, False, 1)
            r0, w0, ttft0 = f0.result()
            r1, w1, ttft1 = f1.result()
        agg_wall_ms = (time.perf_counter() - t_wall0) * 1000.0 + max(tok0_ms, tok1_ms)
        m0 = from_llama_server_response("2way_slot0", r0, tok0_ms + w0, tok0_ms + ttft0, tok0_ms, ipc_ms).to_metrics()
        m1 = from_llama_server_response("2way_slot1", r1, tok1_ms + w1, tok1_ms + ttft1, tok1_ms, ipc_ms).to_metrics()
        total_emitted = m0["tokens"]["emitted"] + m1["tokens"]["emitted"]
    return {
        "engine_type": etype,
        "argv": cmd_2way,
        "load_verification": srv.load_verification,
        "aggregate_wall_ms": round(agg_wall_ms, 3),
        "aggregate_emitted_tokens": total_emitted,
        "aggregate_e2e_tok_s": round(total_emitted / (agg_wall_ms / 1000.0), 3),
        "slots": [m0, m1],
        "telemetry": srv.telemetry_summary,
    }


def run_mtp_equivalence(
    args: argparse.Namespace,
    out_dir: Path | None = None,
    golden_greedy_path: Path | None = None,
) -> dict[str, Any]:
    """Run Gate 4.9 Same-Backend 5/5 100.00% MTP-OFF vs MTP-ON Greedy Equivalence check."""
    out_dir = out_dir or Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etype = getattr(args, "engine_type", "llama").strip().lower()
    before_snap = capture_host_snapshot("mtp_equiv_before")

    # Guardrail #1: IDENTICAL threads/cache/cpu_share/backend across MTP-OFF and MTP-ON!
    mode_runs: dict[str, list[dict[str, Any]]] = {}
    mode_telem: dict[str, dict[str, Any]] = {}
    mode_load: dict[str, dict[str, Any]] = {}
    tokenizer_checks: list[dict[str, Any]] = []

    golden_greedy: dict[str, Any] | None = None
    if golden_greedy_path is not None and golden_greedy_path.is_file():
        golden_greedy = json.loads(golden_greedy_path.read_text(encoding="utf-8"))

    for label, use_mtp in [("mtp_off", False), ("mtp_on", True)]:
        cmd, wddm_base = _resolve_engine_server_cmd(
            args,
            ctx_size=max(4096, min(args.ctx_size, 8192)),
            enable_mtp=use_mtp,
            n_parallel=1,
            threads=args.threads,
            moe_cache_mib=args.moe_cache_mib,
            moe_cache_cpu_share=args.moe_cache_cpu_share,
        )
        runs: list[dict[str, Any]] = []
        with ManagedLlamaServer(
            cmd=cmd,
            port=args.port,
            log_path=out_dir / f"mtp_equiv_{etype}_{label}.log",
            telemetry_csv=out_dir / f"mtp_equiv_{etype}_{label}_telem.csv",
            wddm_cuda_pinned_baseline_mib=wddm_base,
            engine_type=etype,
        ) as srv:
            ipc_ms = srv.client.measure_ipc_ping_ms()
            thermal_warmup(srv.client, rounds=1)
            for idx, item in enumerate(GREEDY_PROMPTS[:5]):
                toks_in, tok_ms = srv.client.tokenize(item["prompt"])
                if label == "mtp_off" and golden_greedy is not None and idx < len(golden_greedy.get("runs", [])):
                    g_toks = [int(t) for t in golden_greedy["runs"][idx].get("prompt_tokens", [])]
                    tokenizer_checks.append(
                        {
                            "id": item["id"],
                            "golden_len": len(g_toks),
                            "cand_len": len(toks_in),
                            "exact_match": toks_in == g_toks,
                        }
                    )
                res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                    prompt=toks_in,
                    n_predict=item["max_tokens"],
                    temperature=0.0,
                    seed=MASTER_SEED,
                    cache_prompt=False,
                )
                dm = from_llama_server_response(
                    workload_id=f"mtp_equiv_{etype}_{label}_{item['id']}",
                    response_json=res,
                    e2e_wall_ms=tok_ms + wall_ms,
                    ttft_ms=tok_ms + ttft_ms,
                    measured_tokenize_ms=tok_ms,
                    measured_ipc_ms=ipc_ms,
                ).to_metrics()
                runs.append(
                    {
                        "id": item["id"],
                        "domain": item["domain"],
                        "prompt_tokens": toks_in,
                        "output_tokens": [int(t) for t in res.get("tokens", [])],
                        "output_text": res.get("content", ""),
                        "metrics": dm,
                    }
                )
            mode_load[label] = srv.load_verification
        mode_runs[label] = runs
        mode_telem[label] = srv.telemetry_summary

    equiv = evaluate_same_backend_mtp_equivalence(
        mode_runs["mtp_off"],
        mode_runs["mtp_on"],
        mtp_off_telem=mode_telem["mtp_off"],
        mtp_on_telem=mode_telem["mtp_on"],
        min_required_domains=5,
    )

    golden_greedy_cmp: list[dict[str, Any]] = []
    if golden_greedy is not None:
        for g_run, c_run in zip(golden_greedy.get("runs", []), mode_runs["mtp_off"]):
            g_out = [int(t) for t in g_run.get("output_tokens", [])]
            c_out = [int(t) for t in c_run.get("output_tokens", [])]
            ref_margins = g_run.get("step_margins")
            if g_out and c_out:
                golden_greedy_cmp.append(
                    {
                        "id": c_run["id"],
                        **compare_greedy_sequences(
                            g_out, c_out, ref_margins=ref_margins, require_exact=False, tier=args.tier
                        ),
                    }
                )

    after_snap = capture_host_snapshot("mtp_equiv_after")
    report = {
        "schema": "qwen4_mtp_equiv_v1",
        "timestamp_utc": utc_now_iso(),
        "engine_type": etype,
        "load_verification": mode_load,
        "tokenizer_parity_vs_golden": tokenizer_checks,
        "golden_greedy_parity": golden_greedy_cmp,
        "mtp_equivalence": equiv,
        "mtp_off_telemetry": mode_telem["mtp_off"],
        "mtp_on_telemetry": mode_telem["mtp_on"],
        "mtp_off_runs": mode_runs["mtp_off"],
        "mtp_on_runs": mode_runs["mtp_on"],
        "host_guard": verify_host_invariants(before_snap, after_snap),
    }
    atomic_write_json(out_dir / f"mtp_equiv_{etype}.json", report)
    return report


def run_bench_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Run all 5 required speed workloads with thermal-band & dual-metric enforcement (llama or native)."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etype = getattr(args, "engine_type", "llama").strip().lower()
    before_snap = capture_host_snapshot("bench_before")

    suite_results: dict[str, Any] = {
        "schema": "qwen4_bench_suite_v2",
        "timestamp_utc": utc_now_iso(),
        "engine_type": etype,
    }

    # Run BOTH MTP-OFF and MTP-ON single-stream suites in same thermal band
    for mtp_label, use_mtp in [("mtp_off", False), ("mtp_on", True)]:
        arm_threads = args.mtp_threads if (etype == "llama" and use_mtp and args.mtp_threads is not None) else args.threads
        arm_cache = args.mtp_moe_cache_mib if (use_mtp and args.mtp_moe_cache_mib is not None) else args.moe_cache_mib
        arm_share = args.mtp_cpu_share if (use_mtp and args.mtp_cpu_share is not None) else args.moe_cache_cpu_share
        cmd, arm_wddm_base = _resolve_engine_server_cmd(
            args,
            ctx_size=args.ctx_size,
            enable_mtp=use_mtp,
            n_parallel=1,
            threads=arm_threads,
            moe_cache_mib=arm_cache,
            moe_cache_cpu_share=arm_share,
        )
        arm_runs: dict[str, Any] = {}
        with ManagedLlamaServer(
            cmd=cmd,
            port=args.port,
            log_path=out_dir / f"bench_{etype}_{mtp_label}.log",
            telemetry_csv=out_dir / f"bench_{etype}_{mtp_label}_telem.csv",
            wddm_cuda_pinned_baseline_mib=arm_wddm_base,
            engine_type=etype,
        ) as srv:
            ipc_ms = srv.client.measure_ipc_ping_ms()
            thermal_warmup(srv.client, rounds=2)

            # Workload 1a: Single-stream short-context decode (3 trials)
            short_prompt = GREEDY_PROMPTS[0]["prompt"]
            short_toks, tok_short_ms = srv.client.tokenize(short_prompt)
            short_trials = []
            for t_i in range(3):
                res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                    prompt=short_toks, n_predict=192, temperature=0.0, cache_prompt=False
                )
                short_trials.append(
                    from_llama_server_response(
                        f"{etype}_{mtp_label}_decode_short_t{t_i}",
                        res,
                        tok_short_ms + wall_ms,
                        tok_short_ms + ttft_ms,
                        tok_short_ms,
                        ipc_ms,
                    ).to_metrics()
                )
            arm_runs["decode_short"] = {
                "trials": short_trials,
                "win_ms_summary": summarize_repeated_trials(
                    [x["core_inference"]["decode_win_ms"] for x in short_trials], "decode_short_win_ms"
                ),
                "tok_s_summary": summarize_repeated_trials(
                    [x["core_inference"]["decode_tok_s"] for x in short_trials], "decode_short_tps"
                ),
            }

            # Workload 2 & 3: True 0-cached Cold Prefill + Incremental Prefill + Long Decode
            ppl_prose = generate_ppl_corpus(code_target_chars=4096, prose_target_chars=128000)["segments"]["prose"]["text"]
            all_toks, tok_base_ms = srv.client.tokenize(ppl_prose)
            plen_list = sorted({1024, 4096, min(16384, max(4096, args.ctx_size - 1024))})
            offset_cursor = 0
            for target_plen in plen_list:
                if target_plen >= args.ctx_size - 512:
                    continue
                if len(all_toks) < offset_cursor + target_plen + 256:
                    ext_case = build_niah_case(target_tokens=target_plen + 512)
                    all_toks, tok_base_ms = srv.client.tokenize(ext_case["prompt"])
                    offset_cursor = 0
                prefix_toks = all_toks[offset_cursor : offset_cursor + target_plen]
                tok_p_ms = tok_base_ms * (len(prefix_toks) / max(1, len(all_toks)))

                # Cold prefill (unique slice guarantees prompt_cached == 0!) + cache_prompt=True for next incremental step
                res_cold, wall_cold, ttft_cold = srv.client.completion_stream_ttft(
                    prompt=prefix_toks, n_predict=128, temperature=0.0, cache_prompt=True, id_slot=0
                )
                arm_runs[f"cold_prefill_and_decode_{target_plen}"] = from_llama_server_response(
                    f"{etype}_{mtp_label}_cold_{target_plen}",
                    res_cold,
                    tok_p_ms + wall_cold,
                    tok_p_ms + ttft_cold,
                    tok_p_ms,
                    ipc_ms,
                ).to_metrics()

                # Workload 2: Incremental Prefill (+256 new tokens on top of cached prefix)
                delta_toks = all_toks[offset_cursor + target_plen : offset_cursor + target_plen + 256]
                if len(delta_toks) == 256:
                    # Native engine Phase 1 invalidates last_prompt_valid_ when n_predict > 1 (decode loop);
                    # prime prefix cache cleanly with n_predict=1 so incremental prefill genuinely hits cache!
                    if etype == "native":
                        srv.client.completion(
                            prompt=prefix_toks, n_predict=1, temperature=0.0, cache_prompt=True, id_slot=0
                        )
                    inc_prompt = prefix_toks + delta_toks
                    res_inc, wall_inc, ttft_inc = srv.client.completion_stream_ttft(
                        prompt=inc_prompt, n_predict=64, temperature=0.0, cache_prompt=True, id_slot=0
                    )
                    inc_metrics = from_llama_server_response(
                        f"{etype}_{mtp_label}_inc_{target_plen}", res_inc, wall_inc, ttft_inc, 0.0, ipc_ms
                    ).to_metrics()
                    inc_metrics["incremental_cache_hit_verified"] = (
                        inc_metrics["tokens"]["prompt_cached"] >= max(1, target_plen - 8)
                    )
                    arm_runs[f"incremental_prefill_{target_plen}_plus_256"] = inc_metrics
                offset_cursor += target_plen + 256

        suite_results[mtp_label] = {
            "argv": cmd,
            "load_verification": srv.load_verification,
            "workloads": arm_runs,
            "telemetry": srv.telemetry_summary,
        }

    # Thermal-band check between MTP-OFF and MTP-ON
    suite_results["thermal_band_mtp_off_vs_on"] = check_thermal_band(
        suite_results["mtp_off"]["telemetry"],
        suite_results["mtp_on"]["telemetry"],
    )

    # Workload 5: 2-Way Light Concurrency
    suite_results["concurrency_2way"] = run_concurrency_2way(args, out_dir=out_dir, enable_mtp=True)

    # Optional direct dual-metric speedup comparison vs Phase 0 oracle_baseline.json
    if args.oracle_baseline_json and Path(args.oracle_baseline_json).is_file():
        suite_results["comparison_vs_oracle"] = build_speed_comparison_vs_oracle(
            suite_results, args.oracle_baseline_json
        )

    after_snap = capture_host_snapshot("bench_after")
    suite_results["host_guard"] = verify_host_invariants(before_snap, after_snap)
    out_name = "bench_suite.json" if etype == "llama" else f"bench_suite_{etype}.json"
    atomic_write_json(out_dir / out_name, suite_results)
    return suite_results


# ---------------------------------------------------------------------------
# Mode 4: Max Stable Context Length Ceiling & NIAH Suite (Gate 3.1, 3.3 & 4.7)
# ---------------------------------------------------------------------------

def run_ctx_ceiling_and_niah(args: argparse.Namespace) -> dict[str, Any]:
    """Probe max stable context length without OOM/WDDM cliff + run real 5-needle NIAH (n_predict >= 512)."""
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    etype = getattr(args, "engine_type", "llama").strip().lower()
    niah_n_predict = int(getattr(args, "niah_n_predict", MIN_NIAH_N_PREDICT))
    if niah_n_predict < MIN_NIAH_N_PREDICT:
        raise ValueError(
            f"GATE_VETO_NIAH_BUDGET: Red-Team Phase 0 Audit Guardrail #2 requires --niah-n-predict >= "
            f"{MIN_NIAH_N_PREDICT}, got {niah_n_predict}!"
        )
    answer_headroom = max(DEFAULT_NIAH_ANSWER_HEADROOM, niah_n_predict + 128)

    before_snap = capture_host_snapshot("ctx_before")
    probe_lengths = [int(x) for x in args.ctx_lengths.split(",") if x.strip()]
    records: list[dict[str, Any]] = []
    max_stable_ctx = 0
    kv_nvme_dir = Path(args.kv_nvme_dir) if getattr(args, "kv_nvme_dir", None) else out_dir

    for ctx_len in probe_lengths:
        kv_nvme_file: Path | None = None
        if etype == "native" and ctx_len >= 131072:
            kv_nvme_dir.mkdir(parents=True, exist_ok=True)
            kv_nvme_file = kv_nvme_dir / f"_tmp_kv_cold_{ctx_len}.bin"

        cmd, wddm_base = _resolve_engine_server_cmd(
            args,
            ctx_size=ctx_len,
            enable_mtp=False,
            n_parallel=1,
            threads=args.threads,
            moe_cache_mib=args.moe_cache_mib,
            moe_cache_cpu_share=args.moe_cache_cpu_share,
            kv_nvme_path=kv_nvme_file,
        )
        kv_tag = "f16" if etype == "native" else args.kv_type
        rec: dict[str, Any] = {
            "engine_type": etype,
            "ctx_size": ctx_len,
            "kv_type": kv_tag,
            "niah_n_predict": niah_n_predict,
            "argv": cmd,
        }
        try:
            with ManagedLlamaServer(
                cmd=cmd,
                port=args.port,
                log_path=out_dir / f"ctx_{etype}_{ctx_len}_{kv_tag}.log",
                telemetry_csv=out_dir / f"ctx_{etype}_{ctx_len}_{kv_tag}_telem.csv",
                wddm_cuda_pinned_baseline_mib=wddm_base,
                engine_type=etype,
            ) as srv:
                nv = NvmlReader()
                try:
                    snap_gpu = nv.sample()
                finally:
                    nv.close()
                rec["post_alloc_vram_free_mib"] = round(snap_gpu["vram_free_mib"], 2)
                rec["post_alloc_vram_used_mib"] = round(snap_gpu["vram_used_mib"], 2)
                rec["load_verification"] = srv.load_verification
                ipc_ms = srv.client.measure_ipc_ping_ms()

                if snap_gpu["vram_free_mib"] < 768.0:
                    probe_toks, tok_ms = srv.client.tokenize("Confirm memory ceiling probe at this context size.")
                    res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                        prompt=probe_toks, n_predict=32, temperature=0.0, cache_prompt=False
                    )
                    rec["mode"] = "allocation_breach_short_probe"
                    rec["metrics"] = from_llama_server_response(
                        f"ctx_{etype}_{ctx_len}_{kv_tag}_breach",
                        res,
                        tok_ms + wall_ms,
                        tok_ms + ttft_ms,
                        tok_ms,
                        ipc_ms,
                    ).to_metrics()
                else:
                    def count_toks(s: str) -> int:
                        toks, _ = srv.client.tokenize(s)
                        return len(toks)

                    niah = build_niah_case(
                        target_tokens=ctx_len,
                        token_counter=count_toks,
                        answer_headroom_tokens=answer_headroom,
                    )
                    t_tok0 = time.perf_counter()
                    tok_ids, _ = srv.client.tokenize(niah["prompt"])
                    tok_ms = (time.perf_counter() - t_tok0) * 1000.0
                    res, wall_ms, ttft_ms = srv.client.completion_stream_ttft(
                        prompt=tok_ids, n_predict=niah_n_predict, temperature=0.0, cache_prompt=False
                    )
                    dm = from_llama_server_response(
                        f"niah_{etype}_{ctx_len}_{kv_tag}",
                        res,
                        tok_ms + wall_ms,
                        tok_ms + ttft_ms,
                        tok_ms,
                        ipc_ms,
                    ).to_metrics()
                    score = score_niah_response(res.get("content", ""), niah["needles"])
                    rec["mode"] = "full_5needle_niah"
                    rec["niah_entropy"] = niah["entropy"]
                    rec["niah_sha256"] = niah["sha256"]
                    rec["niah_measured_tokens"] = niah["measured_tokens"]
                    rec["niah_score"] = score
                    rec["response_preview"] = res.get("content", "")[:600]
                    rec["metrics"] = dm
            rec["telemetry"] = srv.telemetry_summary
            rec["host_gates_pass"] = srv.telemetry_summary["gates"]["all_host_gates_pass"]
            if rec["host_gates_pass"] and rec.get("mode") == "full_5needle_niah":
                rec["status"] = "OK"
                max_stable_ctx = ctx_len
            else:
                rec["status"] = "VETO_HOST_GATE_BREACH"
                records.append(rec)
                break
        except Exception as exc:
            rec["status"] = "FAILED"
            rec["error"] = str(exc)
            records.append(rec)
            break
        finally:
            if kv_nvme_file is not None and kv_nvme_file.exists():
                try:
                    kv_nvme_file.unlink()
                except OSError:
                    pass
        records.append(rec)

    niah_ok_recs = [r for r in records if r.get("status") == "OK" and r.get("mode") == "full_5needle_niah"]
    niah_summary = {
        str(r["ctx_size"]): {
            "hits": r["niah_score"]["hits"],
            "total": r["niah_score"]["total"],
            "all_retrieved": r["niah_score"]["all_retrieved"],
        }
        for r in niah_ok_recs
        if "niah_score" in r
    }
    after_snap = capture_host_snapshot("ctx_after")
    report: dict[str, Any] = {
        "schema": "qwen4_ctx_ceiling_niah_v2",
        "timestamp_utc": utc_now_iso(),
        "engine_type": etype,
        "kv_type": "f16" if etype == "native" else args.kv_type,
        "niah_n_predict": niah_n_predict,
        "max_stable_ctx_passing_host_gates": max_stable_ctx,
        "niah_summary_by_ctx": niah_summary,
        "records": records,
        "host_guard": verify_host_invariants(before_snap, after_snap),
    }
    if args.oracle_baseline_json and Path(args.oracle_baseline_json).is_file():
        report["comparison_vs_oracle"] = build_speed_comparison_vs_oracle(
            report, args.oracle_baseline_json
        )
    out_name = f"ctx_ceiling_niah_{args.kv_type}.json" if etype == "llama" else f"ctx_ceiling_niah_{etype}_f16.json"
    atomic_write_json(out_dir / out_name, report)
    return report


# ---------------------------------------------------------------------------
# Mode 5: Full Native Engine Gate 4 Zero-Degradation Parity Audit vs Golden
# ---------------------------------------------------------------------------

def run_native_parity(args: argparse.Namespace) -> dict[str, Any]:
    """Run complete Red-Team Gate 4 & Gate 5 parity suite for `qwen4-native.exe` vs sealed Golden Oracle."""
    if getattr(args, "engine_type", "native").strip().lower() != "native":
        raise ValueError("GATE_VETO_ENGINE_TYPE: --mode native-parity requires --engine-type native")
    # Guardrail #3: forbid llama.cpp 102/264 MiB WDDM baseline subtraction
    resolve_wddm_baseline_mib("native", cli_baseline_mib=args.wddm_cuda_baseline_mib)
    resolve_wddm_baseline_mib("native", cli_baseline_mib=args.wddm_mtp_baseline_mib)

    golden_dir = Path(args.golden_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_exe = Path(args.native_exe)
    if not native_exe.is_file():
        raise FileNotFoundError(f"Missing native engine executable: {native_exe}")

    # 0. Verify immutable Golden Seal & canonical model/N-gram digests before trusting any comparison
    seal_ver = verify_golden_seal(golden_dir)
    if not args.skip_full_hash:
        verify_sha256(args.model, CANONICAL_MODEL_SHA256)
        verify_sha256(args.ngram, CANONICAL_NGRAM_SHA256)
    else:
        fast_file_fingerprint(args.model)
        fast_file_fingerprint(args.ngram)

    before_snap = capture_host_snapshot("native_parity_before")
    th = TIER_A_THRESHOLDS[args.tier]

    # 1. Full-Vocab FP32 Logits + 11 Probe Layers + A/A Determinism via native CLI
    g_a1_dir = golden_dir / "logits" / "run_a1_with_ngram"
    g_tokens = read_i32_bin(g_a1_dir / "tokens.bin")
    g_logits = read_f32_bin(g_a1_dir / "logits.bin")

    logits_out = out_dir / "logits"
    logits_out.mkdir(parents=True, exist_ok=True)
    tokens_json_path = logits_out / "golden_probe_tokens.json"
    atomic_write_json(tokens_json_path, {"tokens": g_tokens})

    a1_out = logits_out / "native_a1"
    a2_out = logits_out / "native_a2"
    a1_out.mkdir(exist_ok=True)
    a2_out.mkdir(exist_ok=True)

    prefill_tc = getattr(args, "prefill_tc", None)
    cpu_vnni = bool(getattr(args, "cpu_vnni", False))
    phase1_anchor_dir_raw = getattr(args, "phase1_anchor_dir", None)
    phase1_anchor_dir = Path(phase1_anchor_dir_raw) if phase1_anchor_dir_raw else None
    if phase1_anchor_dir is not None and not phase1_anchor_dir.is_dir():
        raise FileNotFoundError(f"Missing --phase1-anchor-dir: {phase1_anchor_dir}")

    cmd_a1 = build_native_cli_cmd(
        native_exe=native_exe,
        model_path=args.model,
        ngram_path=args.ngram,
        ctx_size=2048,
        threads=args.threads,
        gpu_budget_mib=args.gpu_budget_mib,
        ram_budget_mib=args.ram_budget_mib,
        ngram_cache_mib=args.ngram_cache_mib,
        enable_mtp=False,
        prefill_tc=prefill_tc,
        cpu_vnni=cpu_vnni,
        tokens_file=tokens_json_path,
        max_tokens=0,
        temperature=0.0,
        seed=MASTER_SEED,
        dump_logits_path=a1_out / "logits.f32.bin",
        dump_layers=NATIVE_PROBE_LAYERS,
        dump_layer_dir=a1_out / "layers",
        timing_json_path=a1_out / "timings.json",
    )
    r_a1 = run_subprocess_with_telemetry(
        cmd_a1,
        log_path=a1_out / "native_a1.log",
        telemetry_csv=a1_out / "telem.csv",
        engine_type="native",
    )
    a1_log_ver = verify_cuda_offload_in_log(
        (a1_out / "native_a1.log").read_text(encoding="utf-8", errors="replace"),
        require_ple=True,
    )

    cmd_a2 = build_native_cli_cmd(
        native_exe=native_exe,
        model_path=args.model,
        ngram_path=args.ngram,
        ctx_size=2048,
        threads=args.threads,
        gpu_budget_mib=args.gpu_budget_mib,
        ram_budget_mib=args.ram_budget_mib,
        ngram_cache_mib=args.ngram_cache_mib,
        enable_mtp=False,
        prefill_tc=prefill_tc,
        cpu_vnni=cpu_vnni,
        tokens_file=tokens_json_path,
        max_tokens=0,
        temperature=0.0,
        seed=MASTER_SEED,
        dump_logits_path=a2_out / "logits.f32.bin",
        timing_json_path=a2_out / "timings.json",
    )
    r_a2 = run_subprocess_with_telemetry(
        cmd_a2,
        log_path=a2_out / "native_a2.log",
        telemetry_csv=a2_out / "telem.csv",
        engine_type="native",
    )

    n_logits_a1 = read_f32_bin(a1_out / "logits.f32.bin")
    n_logits_a2 = read_f32_bin(a2_out / "logits.f32.bin")
    aa_logits_cmp = compare_full_vocab_logits(n_logits_a1, n_logits_a2, name="native_aa_logits")
    golden_logits_cmp = compare_full_vocab_logits(g_logits, n_logits_a1, name="native_vs_golden_logits")
    logits_gate_pass = (
        golden_logits_cmp["cosine_similarity"] >= th["logits_cos_mean_min"]
        and golden_logits_cmp["rmse"] <= th["logits_rmse_mean_max"]
        and golden_logits_cmp["kl_ref_cand"] <= th["kl_mean_max"]
        and not golden_logits_cmp["high_conf_flip_violation"]
        and not golden_logits_cmp["top5_drop_violation"]
    )
    layer_parity = compare_native_layer_dumps_against_golden(
        golden_run_dir=g_a1_dir,
        native_layer_dir=a1_out / "layers",
        n_prompt_tokens=len(g_tokens),
        tier=args.tier,
    )

    # 2. Gate 4.8: 40.96 GB BF16 N-gram Counterfactual + Canary Perturbation Proof
    g_ng_dir = golden_dir / "logits" / "ngram_probe_real"
    ng_tokens = read_i32_bin(g_ng_dir / "tokens.bin")
    ng_tokens_json = logits_out / "golden_ngram_tokens.json"
    atomic_write_json(ng_tokens_json, {"tokens": ng_tokens})
    canary_spec = build_ngram_canary_perturbation_spec(ng_tokens)
    canary_flag = f"row={canary_spec['primary_canary_row']},bf16=4200"

    ng_real_out = logits_out / "ngram_real"
    ng_nople_out = logits_out / "ngram_no_ple"
    ng_canary_out = logits_out / "ngram_canary"
    for d in (ng_real_out, ng_nople_out, ng_canary_out):
        d.mkdir(exist_ok=True)

    r_ng_real = run_subprocess_with_telemetry(
        build_native_cli_cmd(
            native_exe=native_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            ctx_size=2048,
            threads=args.threads,
            gpu_budget_mib=args.gpu_budget_mib,
            ram_budget_mib=args.ram_budget_mib,
            ngram_cache_mib=args.ngram_cache_mib,
            enable_mtp=False,
            prefill_tc=prefill_tc,
            cpu_vnni=cpu_vnni,
            tokens_file=ng_tokens_json,
            max_tokens=0,
            dump_logits_path=ng_real_out / "logits.f32.bin",
            timing_json_path=ng_real_out / "timings.json",
        ),
        log_path=ng_real_out / "run.log",
        telemetry_csv=ng_real_out / "telem.csv",
        engine_type="native",
    )
    r_ng_nople = run_subprocess_with_telemetry(
        build_native_cli_cmd(
            native_exe=native_exe,
            model_path=args.model,
            ngram_path=None,
            ctx_size=2048,
            threads=args.threads,
            gpu_budget_mib=args.gpu_budget_mib,
            ram_budget_mib=args.ram_budget_mib,
            ngram_cache_mib=args.ngram_cache_mib,
            enable_mtp=False,
            prefill_tc=prefill_tc,
            cpu_vnni=cpu_vnni,
            tokens_file=ng_tokens_json,
            max_tokens=0,
            dump_logits_path=ng_nople_out / "logits.f32.bin",
            timing_json_path=ng_nople_out / "timings.json",
            allow_no_ple_counterfactual=True,
        ),
        log_path=ng_nople_out / "run.log",
        telemetry_csv=ng_nople_out / "telem.csv",
        engine_type="native",
    )
    r_ng_canary = run_subprocess_with_telemetry(
        build_native_cli_cmd(
            native_exe=native_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            ctx_size=2048,
            threads=args.threads,
            gpu_budget_mib=args.gpu_budget_mib,
            ram_budget_mib=args.ram_budget_mib,
            ngram_cache_mib=args.ngram_cache_mib,
            enable_mtp=False,
            prefill_tc=prefill_tc,
            cpu_vnni=cpu_vnni,
            tokens_file=ng_tokens_json,
            max_tokens=0,
            dump_logits_path=ng_canary_out / "logits.f32.bin",
            timing_json_path=ng_canary_out / "timings.json",
            ngram_canary_spec=canary_flag,
        ),
        log_path=ng_canary_out / "run.log",
        telemetry_csv=ng_canary_out / "telem.csv",
        engine_type="native",
    )
    ng_real_timings = json.loads((ng_real_out / "timings.json").read_text(encoding="utf-8"))
    has_ngram_stats = isinstance(ng_real_timings.get("ngram"), dict)
    ng_nvme_bytes = int((ng_real_timings.get("ngram") or {}).get("nvme_bytes", 0))
    # Anti-cheat: when native engine reports exact Direct-IO ngram.nvme_bytes, NEVER let main-GGUF
    # process I/O bytes mask ngram.nvme_bytes == 0!
    io_delta = ng_nvme_bytes if has_ngram_stats else int(r_ng_real["telemetry"].get("proc_io_read_delta_bytes", 0))
    ng_real_logits = read_f32_bin(ng_real_out / "logits.f32.bin")
    ng_nople_logits = read_f32_bin(ng_nople_out / "logits.f32.bin")
    ng_canary_logits = read_f32_bin(ng_canary_out / "logits.f32.bin")
    g_ng_logits = read_f32_bin(g_ng_dir / "logits.bin")
    ngram_golden_logits_cmp = compare_full_vocab_logits(
        g_ng_logits, ng_real_logits, name="native_vs_golden_ngram_probe_logits"
    )
    ngram_golden_logits_pass = (
        ngram_golden_logits_cmp["cosine_similarity"] >= th["logits_cos_mean_min"]
        and ngram_golden_logits_cmp["rmse"] <= th["logits_rmse_mean_max"]
        and ngram_golden_logits_cmp["kl_ref_cand"] <= th["kl_mean_max"]
        and not ngram_golden_logits_cmp["high_conf_flip_violation"]
        and not ngram_golden_logits_cmp["top5_drop_violation"]
    )
    ngram_cf_proof = verify_ngram_counterfactual(ng_real_logits, ng_nople_logits, io_read_bytes_delta=io_delta)
    ngram_canary_proof = verify_ngram_counterfactual(ng_real_logits, ng_canary_logits, io_read_bytes_delta=io_delta)
    ngram_gate4_8_passed = (
        ngram_golden_logits_pass and ngram_cf_proof["passed"] and ngram_canary_proof["passed"]
    )

    # 3. Tokenizer Parity + Golden Greedy Parity + Gate 4.9 Same-Backend 5/5 MTP-OFF vs MTP-ON Equivalence
    mtp_report = run_mtp_equivalence(
        args,
        out_dir=out_dir / "mtp_equiv",
        golden_greedy_path=golden_dir / "greedy" / "mtp_off_a1.json",
    )

    # 4. Gate 4.3/4.4/4.6: Teacher-Forced Bucketed Top-64 Logprobs & Bucketed PPL
    bucket_dir = out_dir / "teacher_forced_buckets"
    bucket_dir.mkdir(exist_ok=True)
    g_bucket_dir = golden_dir / "teacher_forced_buckets"
    bucket_ctx = max(8192, min(32768, args.bucket_ctx_size))
    cmd_bkt, _ = _resolve_engine_server_cmd(
        args, ctx_size=bucket_ctx + 512, enable_mtp=False, n_parallel=1, threads=args.threads
    )
    bucket_audits: dict[str, Any] = {}
    golden_secondary_buckets: dict[str, Any] = {}
    phase1_primary_buckets: dict[str, Any] = {}
    cand_positions_by_seg: dict[str, dict[int, dict[str, Any]]] = {}
    with ManagedLlamaServer(
        cmd=cmd_bkt,
        port=args.port,
        log_path=bucket_dir / "native_bucket_server.log",
        telemetry_csv=bucket_dir / "native_bucket_telem.csv",
        wddm_cuda_pinned_baseline_mib=0.0,
        engine_type="native",
    ) as srv:
        long_corpus = generate_ppl_corpus(
            code_target_chars=int(bucket_ctx * 3.8),
            prose_target_chars=int(bucket_ctx * 3.8),
        )
        for seg_name in ("code", "prose"):
            g_bkt_path = g_bucket_dir / f"top64_{seg_name}.json"
            if not g_bkt_path.is_file():
                continue
            g_bkt = json.loads(g_bkt_path.read_text(encoding="utf-8"))
            ref_positions = {int(k): v for k, v in g_bkt["positions"].items()}
            toks, _ = srv.client.tokenize(long_corpus["segments"][seg_name]["text"])
            cand_positions: dict[int, dict[str, Any]] = {}
            for pos in sorted(ref_positions.keys()):
                if pos + 1 >= len(toks):
                    raise RuntimeError(
                        f"GATE_VETO_TOKENIZER_DRIFT: {seg_name} tokenized length {len(toks)} <= pos+1={pos + 1}"
                    )
                prefix = toks[: pos + 1]
                target_next = int(ref_positions[pos]["target_token"])
                if int(toks[pos + 1]) != target_next:
                    raise RuntimeError(
                        f"GATE_VETO_TOKENIZER_DRIFT: {seg_name}[pos={pos + 1}] native token {int(toks[pos + 1])} "
                        f"!= golden target_token {target_next}"
                    )
                # CRITICAL (Red-Team #40 Fix #2): n_predict=1 preserves qwen4-native's prefix cache
                # (last_prompt_valid_=true -> ~49K total prefill tokens vs ~1.33M = 27x faster!).
                res, _ = srv.client.completion(
                    prompt=prefix,
                    n_predict=1,
                    temperature=0.0,
                    seed=MASTER_SEED,
                    cache_prompt=True,
                    n_probs=64,
                    id_slot=0,
                    extra={"post_sampling_probs": False, "ignore_eos": True},
                )
                cprobs = res.get("completion_probabilities", [])
                top_map: dict[int, float] = {}
                if cprobs and isinstance(cprobs[0], dict):
                    for entry in cprobs[0].get("top_logprobs", cprobs[0].get("probs", [])):
                        tid = int(entry["id"])
                        lp = float(entry["logprob"]) if "logprob" in entry else math.log(max(1e-15, float(entry["prob"])))
                        top_map[tid] = lp
                if len(top_map) < 32:
                    raise RuntimeError(
                        f"GATE_VETO_EMPTY_TOP64: native server returned {len(top_map)} logprobs at {seg_name}[pos={pos}]"
                    )
                floor_lp = min(top_map.values()) - 1.0
                cand_positions[pos] = {
                    "pos": pos,
                    "target_token": target_next,
                    "target_logprob": float(top_map.get(target_next, floor_lp)),
                    "topk_logprobs": {str(k): v for k, v in top_map.items()},
                }
            ref_for_cmp = {
                p: {
                    "target_token": int(ref_positions[p]["target_token"]),
                    "target_logprob": float(ref_positions[p]["target_logprob"]),
                    "topk_logprobs": {int(k): float(lp) for k, lp in ref_positions[p]["topk_logprobs"].items()},
                }
                for p in cand_positions
            }
            cand_for_cmp = {
                p: {
                    "target_token": int(cand_positions[p]["target_token"]),
                    "target_logprob": float(cand_positions[p]["target_logprob"]),
                    "topk_logprobs": {int(k): float(lp) for k, lp in cand_positions[p]["topk_logprobs"].items()},
                }
                for p in cand_positions
            }
            cand_positions_by_seg[seg_name] = cand_for_cmp
            bucket_audits[seg_name] = compare_teacher_forced_sequence(
                ref_for_cmp,
                cand_for_cmp,
                tier=args.tier,
            )
            golden_secondary_buckets[seg_name] = evaluate_golden_secondary_anchor_buckets(
                ref_for_cmp,
                cand_for_cmp,
            )
            atomic_write_json(bucket_dir / f"native_top64_{seg_name}.json", {"segment": seg_name, "positions": cand_positions})
    bucket_telem = srv.telemetry_summary

    # 4b. Red-Team #50 Ruling #1: Dual-Anchor Gate 4 (Primary Phase 1 FP32 Anchor + Secondary Golden Anchor)
    phase1_primary_logits_cmp: dict[str, Any] | None = None
    phase1_primary_ngram_logits_cmp: dict[str, Any] | None = None
    phase1_layer_parity: dict[str, Any] | None = None
    phase1_greedy_checks: list[dict[str, Any]] | None = None
    if phase1_anchor_dir is not None:
        # Locate Phase 1 exact FP32 logits
        p1_logits_candidates = [
            phase1_anchor_dir / "logits" / "native_a1" / "logits.f32.bin",
            phase1_anchor_dir / "native_a1" / "logits.f32.bin",
            phase1_anchor_dir / "logits.f32.bin",
        ]
        p1_logits_path = next((p for p in p1_logits_candidates if p.is_file()), None)
        if p1_logits_path is not None:
            p1_logits = read_f32_bin(p1_logits_path)
            phase1_primary_logits_cmp = compare_full_vocab_logits(
                p1_logits, n_logits_a1, name="cand_vs_phase1_primary_logits"
            )
        p1_ng_candidates = [
            phase1_anchor_dir / "logits" / "ngram_real" / "logits.f32.bin",
            phase1_anchor_dir / "ngram_real" / "logits.f32.bin",
        ]
        p1_ng_path = next((p for p in p1_ng_candidates if p.is_file()), None)
        if p1_ng_path is not None:
            phase1_primary_ngram_logits_cmp = compare_full_vocab_logits(
                read_f32_bin(p1_ng_path), ng_real_logits, name="cand_vs_phase1_primary_ngram_logits"
            )
        p1_layers_candidates = [
            phase1_anchor_dir / "logits" / "native_a1" / "layers",
            phase1_anchor_dir / "native_a1" / "layers",
            phase1_anchor_dir / "layers",
        ]
        p1_layers_dir = next((p for p in p1_layers_candidates if p.is_dir()), None)
        if p1_layers_dir is not None:
            phase1_layer_parity = compare_native_layer_dumps_against_phase1(
                phase1_layer_dir=p1_layers_dir,
                cand_layer_dir=a1_out / "layers",
                n_prompt_tokens=len(g_tokens),
                tier=args.tier,
            )
        p1_mtp_candidates = [
            phase1_anchor_dir / "mtp_equiv" / "mtp_equiv_native.json",
            phase1_anchor_dir / "mtp_equiv_native.json",
        ]
        p1_mtp_path = next((p for p in p1_mtp_candidates if p.is_file()), None)
        if p1_mtp_path is not None:
            p1_mtp = json.loads(p1_mtp_path.read_text(encoding="utf-8"))
            p1_off_runs = p1_mtp.get("mtp_off_runs", [])
            if p1_off_runs:
                phase1_greedy_checks = []
                for p1_r, c_r in zip(p1_off_runs, mtp_report.get("mtp_off_runs", [])):
                    p1_out = [int(t) for t in p1_r.get("output_tokens", [])]
                    c_out = [int(t) for t in c_r.get("output_tokens", [])]
                    if p1_out and c_out:
                        phase1_greedy_checks.append(
                            {
                                "id": c_r["id"],
                                **compare_greedy_sequences(
                                    p1_out,
                                    c_out,
                                    ref_margins=p1_r.get("step_margins"),
                                    require_exact=(args.tier == "strict_fp32"),
                                    tier=args.tier,
                                ),
                            }
                        )
        for seg_name, cand_for_cmp in cand_positions_by_seg.items():
            p1_bkt_candidates = [
                phase1_anchor_dir / "teacher_forced_buckets" / f"native_top64_{seg_name}.json",
                phase1_anchor_dir / "teacher_forced_buckets" / f"top64_{seg_name}.json",
                phase1_anchor_dir / f"native_top64_{seg_name}.json",
                phase1_anchor_dir / f"top64_{seg_name}.json",
            ]
            p1_bkt_path = next((p for p in p1_bkt_candidates if p.is_file()), None)
            if p1_bkt_path is not None:
                p1_bkt = json.loads(p1_bkt_path.read_text(encoding="utf-8"))
                p1_raw = {int(k): v for k, v in p1_bkt["positions"].items()}
                p1_for_cmp = {
                    p: {
                        "target_token": int(p1_raw[p]["target_token"]),
                        "target_logprob": float(p1_raw[p]["target_logprob"]),
                        "topk_logprobs": {int(k): float(lp) for k, lp in p1_raw[p]["topk_logprobs"].items()},
                    }
                    for p in cand_for_cmp
                    if p in p1_raw
                }
                if p1_for_cmp:
                    phase1_primary_buckets[seg_name] = compare_teacher_forced_sequence(
                        p1_for_cmp,
                        cand_for_cmp,
                        tier=args.tier,
                    )

    dual_anchor_gate4 = evaluate_dual_anchor_gate4(
        tier=args.tier,
        golden_secondary_logits_cmp=golden_logits_cmp,
        golden_secondary_buckets=golden_secondary_buckets,
        golden_secondary_ngram_logits_cmp=ngram_golden_logits_cmp,
        phase1_primary_logits_cmp=phase1_primary_logits_cmp,
        phase1_primary_buckets=phase1_primary_buckets if phase1_primary_buckets else None,
        phase1_primary_ngram_logits_cmp=phase1_primary_ngram_logits_cmp,
        phase1_primary_layer_parity=phase1_layer_parity,
        phase1_primary_greedy_checks=phase1_greedy_checks,
        require_primary_anchor=(phase1_anchor_dir is not None),
        min_expected_buckets=4,
    )

    after_snap = capture_host_snapshot("native_parity_after")
    host_check = verify_host_invariants(before_snap, after_snap)

    all_host_gates = all(
        t["gates"]["all_host_gates_pass"]
        for t in (
            r_a1["telemetry"],
            r_a2["telemetry"],
            r_ng_real["telemetry"],
            r_ng_nople["telemetry"],
            r_ng_canary["telemetry"],
            mtp_report["mtp_off_telemetry"],
            mtp_report["mtp_on_telemetry"],
            bucket_telem,
        )
    )
    tok_checks = mtp_report.get("tokenizer_parity_vs_golden", [])
    tokenizer_all_exact = len(tok_checks) >= 5 and all(t.get("exact_match", False) for t in tok_checks)
    gg_checks = mtp_report.get("golden_greedy_parity", [])
    # Red-Team #40 Fix #3: NEVER bypass compare_greedy_sequences r["passed"] with prefix_match_len>=64!
    golden_greedy_passed = len(gg_checks) >= 5 and all(bool(r.get("passed", False)) for r in gg_checks)
    golden_greedy_exact_count = sum(1 for r in gg_checks if r.get("exact_match", False))
    buckets_all_pass = len(bucket_audits) >= 2 and all(v.get("passed", False) for v in bucket_audits.values())
    if phase1_anchor_dir is not None:
        # Phase 2 Dual-Anchor Mode (Red-Team #50 Ruling #1)
        all_gate4 = (
            tokenizer_all_exact
            and aa_logits_cmp["max_abs_err"] == 0.0
            and dual_anchor_gate4["passed"]
            and ngram_cf_proof["passed"]
            and ngram_canary_proof["passed"]
            and mtp_report["mtp_equivalence"]["passed"]
        )
    else:
        all_gate4 = (
            tokenizer_all_exact
            and aa_logits_cmp["max_abs_err"] == 0.0
            and logits_gate_pass
            and layer_parity["passed"]
            and ngram_gate4_8_passed
            and golden_greedy_passed
            and mtp_report["mtp_equivalence"]["passed"]
            and buckets_all_pass
        )

    report: dict[str, Any] = {
        "schema": "qwen4_native_parity_report_v2",
        "timestamp_utc": utc_now_iso(),
        "tier": args.tier,
        "phase1_anchor_dir": str(phase1_anchor_dir) if phase1_anchor_dir is not None else None,
        "provenance": collect_run_provenance(
            argv=sys.argv,
            binary_path=native_exe,
            model_path=args.model,
            ngram_path=args.ngram,
            model_sha256=CANONICAL_MODEL_SHA256 if not args.skip_full_hash else None,
            ngram_sha256=CANONICAL_NGRAM_SHA256 if not args.skip_full_hash else None,
        ),
        "golden_seal_verification": seal_ver,
        "load_verification_cli": a1_log_ver,
        "aa_logits_determinism": aa_logits_cmp,
        "golden_logits_parity": {**golden_logits_cmp, "gate4_passed": logits_gate_pass},
        "layer_parity_11_probes": layer_parity,
        "phase1_primary_layer_parity": phase1_layer_parity,
        "ngram_gate4_8_proof": {
            "canary_spec": canary_spec,
            "golden_ngram_probe_logits_parity": {
                **ngram_golden_logits_cmp,
                "gate4_passed": ngram_golden_logits_pass,
            },
            "counterfactual_real_vs_nople": ngram_cf_proof,
            "canary_real_vs_perturbed": ngram_canary_proof,
            "native_ngram_nvme_bytes": ng_nvme_bytes,
            "passed": ngram_gate4_8_passed,
        },
        "mtp_gate4_9_and_greedy": mtp_report,
        "teacher_forced_bucket_audits": bucket_audits,
        "golden_secondary_bucket_audits": golden_secondary_buckets,
        "phase1_primary_bucket_audits": phase1_primary_buckets if phase1_primary_buckets else None,
        "dual_anchor_gate4": dual_anchor_gate4,
        "teacher_forced_bucket_telemetry": bucket_telem,
        "gate_summary": {
            "tokenizer_all_exact": tokenizer_all_exact,
            "aa_logits_bit_exact": aa_logits_cmp["max_abs_err"] == 0.0,
            "golden_logits_passed": logits_gate_pass,
            "layers_11_passed": layer_parity["passed"],
            "ngram_gate4_8_passed": ngram_gate4_8_passed,
            "ngram_golden_probe_logits_passed": ngram_golden_logits_pass,
            "golden_greedy_passed": golden_greedy_passed,
            "golden_greedy_exact_count": golden_greedy_exact_count,
            "mtp_gate4_9_same_backend_passed": mtp_report["mtp_equivalence"]["passed"],
            "teacher_forced_buckets_passed": buckets_all_pass,
            "phase1_primary_anchor_active": phase1_anchor_dir is not None,
            "dual_anchor_gate4_passed": dual_anchor_gate4["passed"],
            "dual_anchor_verdict": dual_anchor_gate4["verdict"],
            "all_gate4_passed": all_gate4,
            "all_gate5_telemetry_passed": all_host_gates,
            "host_guard_passed": host_check["passed"],
            "overall_verdict": "APPROVE" if (all_gate4 and all_host_gates and host_check["passed"]) else "VETO",
        },
        "host_guard": host_check,
    }
    if args.oracle_baseline_json and Path(args.oracle_baseline_json).is_file():
        report["comparison_vs_oracle"] = build_speed_comparison_vs_oracle(
            {"mtp_equivalence": mtp_report["mtp_equivalence"]}, args.oracle_baseline_json
        )
    atomic_write_json(out_dir / "native_parity_report.json", report)
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen4-35B-A3B Verification & Benchmark Harness")
    p.add_argument(
        "--mode",
        required=True,
        choices=(
            "export-corpus",
            "sweep-config",
            "sweep-threads-mtp",
            "oracle-dump",
            "bench-suite",
            "ctx-niah",
            "verify-seal",
            "native-parity",
            "mtp-equiv",
            "concurrency-2way",
            "mtp-shortlist-sweep",
            "ablation-table",
        ),
    )
    p.add_argument("--engine-type", default="llama", choices=("llama", "native"))
    p.add_argument("--llama-dir", default="./oracle/llama.cpp")
    p.add_argument("--native-exe", default="./engines/qwen4-sm89/build/qwen4-native.exe")
    p.add_argument("--model", default="./models/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf")
    p.add_argument("--ngram", default="./models/Qwen4-35B-A3B-ngram-BF16.gguf")
    p.add_argument("--golden-dir", default="./oracle/golden")
    p.add_argument("--phase1-anchor-dir", default=None, help="Phase 1 exact FP32 native parity output dir for Dual-Anchor Gate 4")
    p.add_argument("--output-dir", default="./runs")
    p.add_argument("--oracle-baseline-json", default=None)
    p.add_argument("--ablation-manifest", default=None, help="JSON manifest of Phase 2 waves for --mode ablation-table")
    p.add_argument("--port", type=int, default=18088)
    p.add_argument("--ctx-size", type=int, default=8192)
    p.add_argument("--threads", type=int, default=14)
    p.add_argument("--gpu-budget-mib", type=int, default=5600)
    p.add_argument("--ram-budget-mib", type=int, default=13500)
    p.add_argument("--ngram-cache-mib", type=int, default=512)
    p.add_argument("--kv-nvme-dir", default=None)
    p.add_argument("--n-cpu-moe", type=int, default=None)
    p.add_argument("--moe-cache-mib", type=int, default=2560)
    p.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    p.add_argument("--mtp-n-max", type=int, default=2)
    p.add_argument("--mtp-shortlist-k", type=int, default=None, help="Native MTP draft shortlist K_static (e.g. 16384/32768/65536/248320)")
    p.add_argument("--shortlist-ks", default="248320,65536,32768,16384", help="Comma-separated K_static sweep list for --mode mtp-shortlist-sweep")
    p.add_argument("--shortlist-nmax-list", default="2,3", help="Comma-separated n_max sweep list for --mode mtp-shortlist-sweep")
    p.add_argument("--prefill-tc", default=None, choices=("fp32", "bf16"), help="Native prefill Tensor Core mode (fp32|bf16)")
    p.add_argument("--cpu-vnni", action="store_true", help="Enable native --cpu-vnni (default OFF, requires Gate 4 audit)")
    p.add_argument("--mtp-threads", type=int, default=None)
    p.add_argument("--mtp-moe-cache-mib", type=int, default=None)
    p.add_argument("--mtp-cpu-share", type=float, default=None)
    p.add_argument("--kv-type", default="f16", choices=("f16", "q8_0"))
    p.add_argument("--tier", default="strict_fp32", choices=("strict_fp32", "tensor_core_fp32_accum"))
    p.add_argument("--ppl-chunks", type=int, default=4)
    p.add_argument("--bucket-ctx-size", type=int, default=32768)
    p.add_argument("--ctx-lengths", default="4096,32768,65536,131072,262144,524288,1000000")
    p.add_argument("--niah-n-predict", type=int, default=MIN_NIAH_N_PREDICT)
    p.add_argument("--wddm-cuda-baseline-mib", type=float, default=0.0)
    p.add_argument("--wddm-mtp-baseline-mib", type=float, default=0.0)
    p.add_argument("--skip-full-hash", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "export-corpus":
        mpath = export_corpus_manifest(args.output_dir)
        print(f"Exported corpus manifest: {mpath}")
        return 0
    if args.mode == "verify-seal":
        res = verify_golden_seal(args.golden_dir)
        print(json.dumps(res, indent=2))
        return 0
    if args.mode == "sweep-config":
        res = run_config_sweep(args)
        print(json.dumps({"sweep_count": len(res["results"]), "host_guard": res["host_guard"]}, indent=2))
        return 0
    if args.mode == "sweep-threads-mtp":
        res = run_threads_and_mtp_sweep(args)
        print(json.dumps({"sweep_count": len(res["results"]), "host_guard": res["host_guard"]}, indent=2))
        return 0
    if args.mode == "oracle-dump":
        res = run_oracle_dump(args)
        print(json.dumps({"seal_path": res["seal_path"], "ngram_proof": res["ngram_counterfactual_proof"], "host_guard": res["host_guard"]}, indent=2))
        return 0
    if args.mode == "bench-suite":
        res = run_bench_suite(args)
        print(json.dumps({"engine_type": res["engine_type"], "thermal_band": res["thermal_band_mtp_off_vs_on"], "host_guard": res["host_guard"]}, indent=2))
        return 0
    if args.mode == "ctx-niah":
        res = run_ctx_ceiling_and_niah(args)
        print(json.dumps({"engine_type": res["engine_type"], "max_stable_ctx": res["max_stable_ctx_passing_host_gates"], "host_guard": res["host_guard"]}, indent=2))
        return 0
    if args.mode == "mtp-equiv":
        res = run_mtp_equivalence(args, golden_greedy_path=Path(args.golden_dir) / "greedy" / "mtp_off_a1.json")
        print(json.dumps({"verdict": res["mtp_equivalence"]["verdict"], "exact": res["mtp_equivalence"]["domains_exact_match"], "host_guard": res["host_guard"]}, indent=2))
        return 0 if res["mtp_equivalence"]["passed"] else 2
    if args.mode == "concurrency-2way":
        before = capture_host_snapshot("conc2_before")
        c2 = run_concurrency_2way(args)
        after = capture_host_snapshot("conc2_after")
        out = {"concurrency_2way": c2, "host_guard": verify_host_invariants(before, after)}
        atomic_write_json(Path(args.output_dir) / f"concurrency_2way_{args.engine_type}.json", out)
        print(json.dumps({"aggregate_e2e_tok_s": c2["aggregate_e2e_tok_s"], "host_guard": out["host_guard"]}, indent=2))
        return 0
    if args.mode == "native-parity":
        res = run_native_parity(args)
        print(json.dumps(res["gate_summary"], indent=2))
        return 0 if res["gate_summary"]["overall_verdict"] == "APPROVE" else 2
    if args.mode == "mtp-shortlist-sweep":
        res = run_mtp_shortlist_sweep(args)
        print(json.dumps({"decision": res["decision"]["decision"], "selected": res["decision"]["selected_config_id"], "host_guard": res["host_guard"]}, indent=2))
        return 0 if res["decision"]["passed"] else 2
    if args.mode == "ablation-table":
        res = run_ablation_table_mode(args)
        print(json.dumps({"wave_count": res["wave_count"], "oracle_release": res["oracle_anchor"]["oracle_release"]}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
