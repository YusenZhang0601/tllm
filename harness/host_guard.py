"""Gate 5 Host Safety Guard: Configurable Windows WDDM Before/After Snapshot.

Strictly read-only probes verifying zero interference with:
- Optional user-configured Windows ScheduledTasks (env: TLLM_PROTECTED_TASKS, comma-separated)
- Optional user-configured protected process regex (env: TLLM_PROTECTED_PROCESS_REGEX)
- Optional user-configured protected file path (env: TLLM_PROTECTED_FILE)
- WSL2 Ubuntu running state preservation (if running before benchmark)
- NVIDIA GPU driver version & WDDM mode (TCC strictly forbidden on desktop WDDM hosts)
- Zero lingering target GPU compute processes after completion.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from .nvml_telemetry import NvmlReader
from .provenance import atomic_write_json, utc_now_iso


def _default_protected_tasks() -> tuple[str, ...]:
    raw = os.environ.get("TLLM_PROTECTED_TASKS", "").strip()
    if not raw:
        return ()
    return tuple(t.strip() for t in raw.split(",") if t.strip())


def _build_ps_snapshot_script(
    protected_tasks: Sequence[str],
    protected_process_regex: str,
    protected_file_path: str,
) -> str:
    tasks_ps = ", ".join("'" + t.replace("'", "''") + "'" for t in protected_tasks)
    proc_re_ps = protected_process_regex.replace("'", "''")
    file_ps = protected_file_path.replace("'", "''")
    return f"""
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'SilentlyContinue'
$tasks = @{{}}
foreach ($name in @({tasks_ps})) {{
    if ([string]::IsNullOrWhiteSpace($name)) {{ continue }}
    $t = $null
    $info = $null
    try {{
        $t = Get-ScheduledTask -TaskName $name -ErrorAction Stop
        $info = Get-ScheduledTaskInfo -TaskName $name -ErrorAction Stop
    }} catch {{ $t = $null }}
    if ($null -ne $t) {{
        $tasks[$name] = @{{
            state = [string]$t.State
            last_result = if ($null -ne $info) {{ [int64]$info.LastTaskResult }} else {{ 0 }}
            last_run_time = if ($null -ne $info) {{ [string]$info.LastRunTime }} else {{ '' }}
            source = 'Get-ScheduledTask'
        }}
    }} else {{
        $stOut = (& schtasks.exe /Query /TN $name /FO LIST 2>$null) -join "`n"
        $rcSt = $LASTEXITCODE
        if ($rcSt -eq 0 -and $stOut.Length -gt 0) {{
            $isRunning = ($stOut -match 'Running')
            $tasks[$name] = @{{
                state = if ($isRunning) {{ 'Running' }} else {{ 'Ready' }}
                last_result = 0
                last_run_time = ''
                source = 'schtasks'
            }}
        }} else {{
            $tasks[$name] = @{{ state = 'MISSING'; last_result = -1; last_run_time = ''; source = 'none' }}
        }}
    }}
}}
$protectedProcs = @()
$procRe = '{proc_re_ps}'
if (-not [string]::IsNullOrWhiteSpace($procRe)) {{
    Get-CimInstance Win32_Process | Where-Object {{
        $_.CommandLine -match $procRe -or $_.Name -match $procRe
    }} | ForEach-Object {{
        $protectedProcs += @{{
            pid = [int]$_.ProcessId
            name = [string]$_.Name
        }}
    }}
}}
$pfPath = '{file_ps}'
$pfExists = if (-not [string]::IsNullOrWhiteSpace($pfPath)) {{ Test-Path -LiteralPath $pfPath }} else {{ $true }}
$pfSize = if (-not [string]::IsNullOrWhiteSpace($pfPath) -and $pfExists) {{ [int64](Get-Item -LiteralPath $pfPath).Length }} else {{ 0 }}

$wslRaw = (& wsl.exe -l -v 2>$null) -join "`n"
$wslClean = ($wslRaw -replace "`0", '')
$wslUbuntuRunning = [bool]($wslClean -match 'Ubuntu\\s+Running')

$gpuInfo = (& nvidia-smi --query-gpu=name,driver_version,driver_model.current,memory.used,memory.free --format=csv,noheader,nounits 2>$null) -join "`n"
$out = @{{
    tasks = $tasks
    protected_proc_count = [int]$protectedProcs.Count
    protected_pids = @($protectedProcs | ForEach-Object {{ [int]$_.pid }})
    protected_file_checked = (-not [string]::IsNullOrWhiteSpace($pfPath))
    protected_file_exists = [bool]$pfExists
    protected_file_size_bytes = [int64]$pfSize
    wsl_ubuntu_running = [bool]$wslUbuntuRunning
    wsl_list_summary = [string]($wslClean.Trim())
    nvidia_smi_line = [string]$gpuInfo
}}
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$out | ConvertTo-Json -Depth 4 -Compress
"""


def capture_host_snapshot(
    label: str = "snapshot",
    gpu_index: int = 0,
    protected_tasks: Sequence[str] | None = None,
    protected_process_regex: str | None = None,
    protected_file_path: str | None = None,
) -> dict[str, Any]:
    """Take a bounded read-only snapshot of host protected services & GPU state."""
    snap: dict[str, Any] = {
        "label": label,
        "timestamp_utc": utc_now_iso(),
        "is_windows": os.name == "nt",
    }
    if os.name != "nt":
        snap["note"] = "Non-Windows host; Windows ScheduledTask/WDDM checks skipped."
        snap["ok"] = True
        return snap

    tasks = tuple(protected_tasks) if protected_tasks is not None else _default_protected_tasks()
    proc_re = (
        protected_process_regex
        if protected_process_regex is not None
        else os.environ.get("TLLM_PROTECTED_PROCESS_REGEX", "").strip()
    )
    pf_path = (
        protected_file_path
        if protected_file_path is not None
        else os.environ.get("TLLM_PROTECTED_FILE", "").strip()
    )

    script = _build_ps_snapshot_script(tasks, proc_re, pf_path)
    enc = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    raw = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            enc,
        ],
        stderr=subprocess.DEVNULL,
        timeout=25,
    ).decode("utf-8", errors="replace").strip()

    data = json.loads(raw)
    snap.update(data)

    parts = [p.strip() for p in str(data.get("nvidia_smi_line", "")).split(",")]
    if len(parts) >= 5:
        snap["gpu"] = {
            "name": parts[0],
            "driver_version": parts[1],
            "driver_model": parts[2],
            "vram_used_mib": float(parts[3]),
            "vram_free_mib": float(parts[4]),
        }

    nv = NvmlReader(gpu_index=gpu_index)
    try:
        snap["gpu_compute_processes"] = nv.list_compute_processes()
    finally:
        nv.close()

    return snap


def verify_host_invariants(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    forbidden_lingering_names: tuple[str, ...] = (
        "llama-server",
        "llama-cli",
        "llama-debug",
        "llama-perplexity",
        "llama-completion",
        "qwen4",
    ),
) -> dict[str, Any]:
    """Compare pre/post snapshots and enforce Gate 5 zero-interference invariants."""
    if not before.get("is_windows") or not after.get("is_windows"):
        return {"passed": True, "violations": [], "note": "Non-Windows host"}

    violations: list[str] = []

    # 1. User-configured protected ScheduledTasks (any task present in before must stay healthy)
    b_tasks = before.get("tasks", {}) or {}
    a_tasks = after.get("tasks", {}) or {}
    allowed_codes = {0, 267009, 2147946720, -2147020576}
    for tname, b_t in b_tasks.items():
        a_t = a_tasks.get(tname, {})
        if a_t.get("state") == "MISSING":
            violations.append(f"Protected task {tname} is MISSING")
            continue
        if b_t.get("state") == "Running" and a_t.get("state") not in ("Running", "Ready"):
            violations.append(f"Protected task {tname} unhealthy: {a_t}")
        if int(a_t.get("last_result", -1)) not in allowed_codes:
            violations.append(f"Protected task {tname} abnormal last_result={a_t.get('last_result')}")

    # 2. Protected background processes (if present before, must still be present after)
    if int(before.get("protected_proc_count", 0)) > 0 and int(after.get("protected_proc_count", 0)) == 0:
        violations.append("Protected background process disappeared during run!")

    # 3. Protected file & WSL2 Ubuntu running state preserved
    if before.get("protected_file_checked"):
        if not after.get("protected_file_exists") or (
            after.get("protected_file_size_bytes") != before.get("protected_file_size_bytes")
        ):
            violations.append("Protected host file changed or missing!")
    if before.get("wsl_ubuntu_running") and not after.get("wsl_ubuntu_running"):
        violations.append("WSL2 Ubuntu stopped running during benchmark!")

    # 4. GPU driver & WDDM invariant
    bgpu = before.get("gpu", {})
    agpu = after.get("gpu", {})
    if bgpu.get("driver_version") != agpu.get("driver_version"):
        violations.append(f"GPU driver changed: {bgpu.get('driver_version')} -> {agpu.get('driver_version')}")
    if str(agpu.get("driver_model", "")).upper() != "WDDM":
        violations.append(f"GPU driver model is not WDDM: {agpu.get('driver_model')}")

    # 5. Zero lingering benchmark/engine GPU compute processes
    benign_wddm_desktop = {
        "dwm.exe", "explorer.exe", "shellhost.exe", "startmenuexperiencehost.exe",
        "searchhost.exe", "msedgewebview2.exe", "msedge.exe", "textinputhost.exe",
        "tabtip.exe", "shellexperiencehost.exe", "applicationframehost.exe",
        "nvidia overlay.exe", "nvcontainer.exe", "pid_4",
    }
    before_pids = {int(p.get("pid", -1)) for p in before.get("gpu_compute_processes", [])}
    for proc in after.get("gpu_compute_processes", []):
        pname = str(proc.get("name", "")).lower()
        pid = int(proc.get("pid", -1))
        if any(f in pname for f in forbidden_lingering_names):
            violations.append(f"Zombie GPU compute process lingering by name: {proc}")
        elif pid not in before_pids and pname not in benign_wddm_desktop:
            violations.append(f"New uncleaned GPU compute PID appeared after run: {proc}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "verdict": "PASS" if len(violations) == 0 else "VETO_HOST_SAFETY",
    }
