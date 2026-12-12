"""100 ms NVML + Windows Host/WDDM Telemetry Daemon & Thermal-Band Validator.

Directly binds Windows nvml.dll via ctypes (zero third-party pip packages required)
and Win32 psapi/kernel32/pdh for exact per-process RSS/Private Bytes, system available
RAM, OS I/O read bytes (N-gram read verification), and Windows WDDM Shared GPU Memory!

Strict Red-Team GATE_PROTOCOL.md compliance:
- Columns (CSV & JSONL):
  ts_ms, temp_c, power_w, sm_clk_mhz, mem_clk_mhz, throttle_bitmask,
  vram_used_mib, vram_free_mib, gpu_util_pct,
  proc_rss_mib, proc_private_mib, sys_avail_ram_mib, gpu_shared_mem_mib,
  proc_io_read_bytes
- Same-thermal-band check: |T_mean_A - T_mean_B| <= 5.0 C
- Thermal throttle bits: sw_thermal_slowdown (0x20) == 0 and hw_thermal_slowdown (0x40) == 0
- WDDM safety gates: vram_min_free_mib >= 768 MiB, gpu_shared_mem_peak_mib <= 64 MiB,
  sys_avail_ram_min_mib >= 3072 MiB.
"""

from __future__ import annotations

import csv
import ctypes
import json
import math
import os
import platform
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .provenance import assert_all_finite, assert_scalar_finite, atomic_write_json, utc_now_iso

# NVML clock throttle reason bitmask constants (nvml.h)
THROTTLE_GPU_IDLE = 0x0000000000000001
THROTTLE_APP_CLOCKS = 0x0000000000000002
THROTTLE_SW_POWER_CAP = 0x0000000000000004
THROTTLE_HW_SLOWDOWN = 0x0000000000000008
THROTTLE_SYNC_BOOST = 0x0000000000000010
THROTTLE_SW_THERMAL = 0x0000000000000020
THROTTLE_HW_THERMAL = 0x0000000000000040
THROTTLE_HW_POWER_BRAKE = 0x0000000000000080

THERMAL_THROTTLE_MASK = THROTTLE_SW_THERMAL | THROTTLE_HW_THERMAL

# Red-Team PHASE1_AUDIT.md §3 Ruling 2: empirically calibrated NVIDIA 572.16 WDDM
# cuCtxCreate + cuModuleLoadData static driver command-buffer floor at vfree=4,409 MiB
# (1,873 PDH samples, pinned_bytes=0, sh_unique=[0.0, 74.0], 0.0 MiB growth).
NATIVE_WDDM_DRIVER_CTX_FLOOR_MIB = 74.0
NATIVE_WDDM_CALIBRATED_DRIVER = "572.16"

CSV_COLUMNS = [
    "ts_ms",
    "temp_c",
    "power_w",
    "sm_clk_mhz",
    "mem_clk_mhz",
    "throttle_bitmask",
    "vram_used_mib",
    "vram_free_mib",
    "gpu_util_pct",
    "proc_rss_mib",
    "proc_private_mib",
    "sys_avail_ram_mib",
    "gpu_shared_mem_mib",
    "wddm_pdh_ok",
    "proc_io_read_bytes",
]


def decode_throttle_mask(mask: int) -> list[str]:
    flags: list[str] = []
    mapping = [
        (THROTTLE_GPU_IDLE, "gpu_idle"),
        (THROTTLE_APP_CLOCKS, "app_clocks"),
        (THROTTLE_SW_POWER_CAP, "sw_power_cap"),
        (THROTTLE_HW_SLOWDOWN, "hw_slowdown"),
        (THROTTLE_SYNC_BOOST, "sync_boost"),
        (THROTTLE_SW_THERMAL, "sw_thermal_slowdown"),
        (THROTTLE_HW_THERMAL, "hw_thermal_slowdown"),
        (THROTTLE_HW_POWER_BRAKE, "hw_power_brake"),
    ]
    for bit, name in mapping:
        if mask & bit:
            flags.append(name)
    return flags


# ---------------------------------------------------------------------------
# ctypes NVML backend (Windows nvml.dll / Linux libnvidia-ml.so.1)
# ---------------------------------------------------------------------------

class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NvmlProcessInfo(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NvmlFieldValue(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint),
        ("scopeId", ctypes.c_uint),
        ("timestamp", ctypes.c_longlong),
        ("latencyUsec", ctypes.c_longlong),
        ("valueType", ctypes.c_uint),
        ("nvmlReturn", ctypes.c_int),
        ("value_d", ctypes.c_double),  # union overlay; uiVal read via uint32 below
    ]


class _NvmlValueUnion(ctypes.Union):
    _fields_ = [
        ("dVal", ctypes.c_double),
        ("uiVal", ctypes.c_uint),
        ("ulVal", ctypes.c_ulong),
        ("ullVal", ctypes.c_ulonglong),
        ("sllVal", ctypes.c_longlong),
    ]


class _NvmlFieldValueExact(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint),
        ("scopeId", ctypes.c_uint),
        ("timestamp", ctypes.c_longlong),
        ("latencyUsec", ctypes.c_longlong),
        ("valueType", ctypes.c_uint),
        ("nvmlReturn", ctypes.c_int),
        ("value", _NvmlValueUnion),
    ]


class NvmlReader:
    """Zero-dependency ctypes NVML sampler (falls back to nvidia-smi if DLL absent)."""

    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2
    NVML_FI_DEV_POWER_AVERAGE = 185
    NVML_FI_DEV_POWER_INSTANT = 186

    def __init__(self, gpu_index: int = 0) -> None:
        self.gpu_index = gpu_index
        self._lib: Any = None
        self._handle = ctypes.c_void_p()
        self.backend = "unavailable"
        self.gpu_name = "unknown"
        self.driver_version = "unknown"
        self.vram_total_mib = 0.0
        self.power_supported = False
        self._init_nvml()

    def _init_nvml(self) -> None:
        candidates: list[str] = []
        if os.name == "nt":
            candidates = [
                r"C:\Windows\System32\nvml.dll",
                r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
                "nvml.dll",
            ]
        else:
            candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]

        for cand in candidates:
            try:
                lib = ctypes.CDLL(cand)
                if lib.nvmlInit_v2() == 0:
                    h = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(self.gpu_index), ctypes.byref(h)) == 0:
                        self._lib = lib
                        self._handle = h
                        self.backend = "nvml-ctypes"
                        self._read_static_info()
                        return
                    lib.nvmlShutdown()
            except Exception:
                continue

        # Fallback: verify nvidia-smi exists
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).decode("utf-8", errors="replace").strip()
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 3:
                self.gpu_name = parts[0]
                self.driver_version = parts[1]
                self.vram_total_mib = float(parts[2])
                self.backend = "nvidia-smi"
        except Exception:
            self.backend = "unavailable"

    def _read_static_info(self) -> None:
        buf = ctypes.create_string_buffer(128)
        if self._lib.nvmlDeviceGetName(self._handle, buf, 128) == 0:
            self.gpu_name = buf.value.decode("utf-8", errors="replace")
        dbuf = ctypes.create_string_buffer(80)
        if self._lib.nvmlSystemGetDriverVersion(dbuf, 80) == 0:
            self.driver_version = dbuf.value.decode("utf-8", errors="replace")
        mem = _NvmlMemory()
        if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
            self.vram_total_mib = mem.total / (1024.0 * 1024.0)

    def sample(self) -> dict[str, Any]:
        if self.backend == "nvml-ctypes":
            temp = ctypes.c_uint(0)
            power_mw = ctypes.c_uint(0)
            sm_clk = ctypes.c_uint(0)
            mem_clk = ctypes.c_uint(0)
            throttle = ctypes.c_ulonglong(0)
            mem = _NvmlMemory()
            util = _NvmlUtilization()

            self._lib.nvmlDeviceGetTemperature(self._handle, self.NVML_TEMPERATURE_GPU, ctypes.byref(temp))
            rc_pwr = self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(power_mw))
            pwr_w = 0.0
            if rc_pwr == 0:
                pwr_w = float(power_mw.value) / 1000.0
                self.power_supported = True
            else:
                # Some RTX 4060 VBIOSes return NVML_ERROR_NOT_SUPPORTED (rc=3) at idle;
                # probe FieldValues (instant/average) before defaulting to 0.0 (never NaN).
                try:
                    fv = (_NvmlFieldValueExact * 2)()
                    fv[0].fieldId = self.NVML_FI_DEV_POWER_INSTANT
                    fv[1].fieldId = self.NVML_FI_DEV_POWER_AVERAGE
                    if self._lib.nvmlDeviceGetFieldValues(self._handle, 2, fv) == 0:
                        for item in fv:
                            if item.nvmlReturn == 0 and item.value.uiVal > 0:
                                pwr_w = float(item.value.uiVal) / 1000.0
                                self.power_supported = True
                                break
                except Exception:
                    pass
            self._lib.nvmlDeviceGetClockInfo(self._handle, self.NVML_CLOCK_SM, ctypes.byref(sm_clk))
            self._lib.nvmlDeviceGetClockInfo(self._handle, self.NVML_CLOCK_MEM, ctypes.byref(mem_clk))
            self._lib.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle, ctypes.byref(throttle))
            self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem))
            self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util))

            return {
                "temp_c": float(temp.value),
                "power_w": pwr_w,
                "sm_clk_mhz": int(sm_clk.value),
                "mem_clk_mhz": int(mem_clk.value),
                "throttle_bitmask": int(throttle.value),
                "vram_used_mib": mem.used / (1024.0 * 1024.0),
                "vram_free_mib": mem.free / (1024.0 * 1024.0),
                "gpu_util_pct": float(util.gpu),
            }

        if self.backend == "nvidia-smi":
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,clocks_event_reasons.active,memory.used,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).decode("utf-8", errors="replace").strip()
            parts = [p.strip() for p in out.split(",")]
            mask_str = parts[4]
            mask_val = int(mask_str, 16) if mask_str.lower().startswith("0x") else int(mask_str)
            try:
                pwr_val = float(parts[1])
                if not math.isfinite(pwr_val):
                    pwr_val = 0.0
                else:
                    self.power_supported = True
            except Exception:
                pwr_val = 0.0
            return {
                "temp_c": float(parts[0]),
                "power_w": pwr_val,
                "sm_clk_mhz": int(float(parts[2])),
                "mem_clk_mhz": int(float(parts[3])),
                "throttle_bitmask": mask_val,
                "vram_used_mib": float(parts[5]),
                "vram_free_mib": float(parts[6]),
                "gpu_util_pct": float(parts[7]),
            }

        raise RuntimeError("NVML backend unavailable on this host")

    def _resolve_pid_name(self, pid: int) -> str:
        """Resolve executable name for a GPU compute PID (NVML -> Win32 QueryFullProcessImageNameW)."""
        if self._lib is not None:
            try:
                nbuf = ctypes.create_string_buffer(512)
                if self._lib.nvmlSystemGetProcessName(ctypes.c_uint(pid), nbuf, 512) == 0:
                    name = nbuf.value.decode("utf-8", errors="replace").strip()
                    if name:
                        return Path(name).name
            except Exception:
                pass
        if os.name == "nt":
            try:
                k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                hproc = k32.OpenProcess(0x1000, False, int(pid))
                if hproc:
                    try:
                        wbuf = ctypes.create_unicode_buffer(1024)
                        sz = ctypes.c_ulong(1024)
                        if k32.QueryFullProcessImageNameW(hproc, 0, wbuf, ctypes.byref(sz)):
                            return Path(wbuf.value).name
                    finally:
                        k32.CloseHandle(hproc)
            except Exception:
                pass
        return f"pid_{pid}"

    def list_compute_processes(self) -> list[dict[str, Any]]:
        """List active CUDA compute processes on this GPU (for zero-zombie Gate 5 check)."""
        if self.backend == "nvml-ctypes":
            count = ctypes.c_uint(64)
            arr = (_NvmlProcessInfo * 64)()
            rc = self._lib.nvmlDeviceGetComputeRunningProcesses_v3(
                self._handle, ctypes.byref(count), arr
            )
            if rc != 0:
                return []
            out: list[dict[str, Any]] = []
            for i in range(count.value):
                pid_i = int(arr[i].pid)
                raw_mem = int(arr[i].usedGpuMemory)
                # On Windows WDDM, NVML sets usedGpuMemory to UINT64_MAX (NVML_VALUE_NOT_AVAILABLE)
                used_mib = -1.0 if raw_mem >= (1 << 62) else (float(raw_mem) / (1024.0 * 1024.0))
                out.append(
                    {
                        "pid": pid_i,
                        "name": self._resolve_pid_name(pid_i),
                        "used_gpu_mib": used_mib,
                    }
                )
            return out
        if self.backend == "nvidia-smi":
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).decode("utf-8", errors="replace").strip()
            procs: list[dict[str, Any]] = []
            for line in out.splitlines():
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    procs.append(
                        {
                            "pid": int(parts[0]),
                            "name": parts[1],
                            "used_gpu_mib": float(parts[2]),
                        }
                    )
            return procs
        return []

    def close(self) -> None:
        if self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._lib = None


# ---------------------------------------------------------------------------
# Windows Host Memory, Process Memory, I/O Bytes & WDDM Shared GPU Memory
# ---------------------------------------------------------------------------

class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _PDH_FMT_COUNTERVALUE_DOUBLE(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_ulong),
        ("doubleValue", ctypes.c_double),
    ]


class HostProcessSampler:
    """Samples system RAM, process RSS/Private/IO bytes, and WDDM GPU Shared Memory."""

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    PDH_FMT_DOUBLE = 0x00000200

    def __init__(self, target_pid: int | None = None) -> None:
        self.target_pid = target_pid
        self._is_win = os.name == "nt"
        self._pdh: Any = None
        self._pdh_query = ctypes.c_void_p()
        self._pdh_counters: list[ctypes.c_void_p] = []
        self._pdh_last_pid: int | None = None
        self._pdh_mode: str = "uninitialized"
        self._pdh_obj_proc: str = "GPU Process Memory"
        self._pdh_obj_adapter: str = "GPU Adapter Memory"
        self._pdh_ctr_shared: str = "Shared Usage"
        if self._is_win:
            self._kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            self._psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            try:
                self._pdh = ctypes.windll.pdh  # type: ignore[attr-defined]
                self._resolve_localized_pdh_names()
            except Exception:
                self._pdh = None

    def _resolve_localized_pdh_names(self) -> None:
        """Resolve English PDH counter names to the host OS locale (safe for Chinese Windows 11)."""
        if not self._is_win or self._pdh is None:
            return
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Perflib\009",
            ) as key:
                raw_list, _ = winreg.QueryValueEx(key, "Counter")
            name_to_idx: dict[str, int] = {}
            for i in range(0, len(raw_list) - 1, 2):
                try:
                    idx = int(raw_list[i])
                    name_to_idx[str(raw_list[i + 1]).strip().lower()] = idx
                except Exception:
                    continue

            def lookup_local(en_name: str) -> str:
                idx = name_to_idx.get(en_name.lower())
                if idx is None:
                    return en_name
                buf_sz = ctypes.c_ulong(256)
                buf = ctypes.create_unicode_buffer(256)
                if self._pdh.PdhLookupPerfNameByIndexW(None, ctypes.c_ulong(idx), buf, ctypes.byref(buf_sz)) == 0:
                    return buf.value or en_name
                return en_name

            self._pdh_obj_proc = lookup_local("GPU Process Memory")
            self._pdh_obj_adapter = lookup_local("GPU Adapter Memory")
            self._pdh_ctr_shared = lookup_local("Shared Usage")
        except Exception:
            pass

    def set_pid(self, pid: int | None) -> None:
        if pid != self.target_pid:
            self.target_pid = pid
            self._close_pdh()

    def _close_pdh(self) -> None:
        if self._pdh is not None and self._pdh_query.value:
            try:
                self._pdh.PdhCloseQuery(self._pdh_query)
            except Exception:
                pass
        self._pdh_query = ctypes.c_void_p()
        self._pdh_counters = []
        self._pdh_last_pid = None
        self._pdh_mode = "uninitialized"

    def _expand_and_add_counters(self, q: ctypes.c_void_p, wildcard: str) -> list[ctypes.c_void_p]:
        buf_len = ctypes.c_ulong(0)
        self._pdh.PdhExpandWildCardPathW(None, wildcard, None, ctypes.byref(buf_len), 0)
        if buf_len.value <= 2:
            return []
        buf = ctypes.create_unicode_buffer(buf_len.value)
        if self._pdh.PdhExpandWildCardPathW(None, wildcard, buf, ctypes.byref(buf_len), 0) != 0:
            return []
        raw = ctypes.wstring_at(buf, buf_len.value)
        paths = [p for p in raw.split("\0") if p]
        counters: list[ctypes.c_void_p] = []
        for p in paths:
            ch = ctypes.c_void_p()
            if self._pdh.PdhAddCounterW(q, p, 0, ctypes.byref(ch)) == 0:
                counters.append(ch)
        return counters

    def _ensure_pdh_for_pid(self, pid: int) -> None:
        if not self._is_win or self._pdh is None:
            return
        # Always retry if counters are not yet bound (process creates GPU context after startup)
        if self._pdh_last_pid == pid and self._pdh_query.value and self._pdh_counters:
            return
        self._close_pdh()
        q = ctypes.c_void_p()
        if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)) != 0:
            return

        # Try localized & English per-PID GPU Process Memory Shared Usage first
        wildcards = [
            f"\\{self._pdh_obj_proc}(pid_{pid}_*)\\{self._pdh_ctr_shared}",
            f"\\GPU Process Memory(pid_{pid}_*)\\Shared Usage",
        ]
        counters: list[ctypes.c_void_p] = []
        for wc in dict.fromkeys(wildcards):
            counters = self._expand_and_add_counters(q, wc)
            if counters:
                self._pdh_mode = "per_pid_pdh"
                break

        if not counters:
            self._pdh.PdhCloseQuery(q)
            return
        self._pdh.PdhCollectQueryData(q)
        self._pdh_query = q
        self._pdh_counters = counters
        self._pdh_last_pid = pid

    def _sample_wddm_shared_mib(self, pid: int) -> tuple[float, bool]:
        if not self._is_win or self._pdh is None:
            return 0.0, False
        self._ensure_pdh_for_pid(pid)
        if not self._pdh_query.value or not self._pdh_counters:
            return 0.0, False
        if self._pdh.PdhCollectQueryData(self._pdh_query) != 0:
            return 0.0, False
        total_bytes = 0.0
        ok_any = False
        for ch in self._pdh_counters:
            val = _PDH_FMT_COUNTERVALUE_DOUBLE()
            if (
                self._pdh.PdhGetFormattedCounterValue(
                    ch, self.PDH_FMT_DOUBLE, None, ctypes.byref(val)
                )
                == 0
                and val.CStatus == 0
            ):
                total_bytes += max(0.0, float(val.doubleValue))
                ok_any = True
        return total_bytes / (1024.0 * 1024.0), ok_any

    def sample(self) -> dict[str, Any]:
        sys_avail_mib = 0.0
        proc_rss_mib = 0.0
        proc_priv_mib = 0.0
        gpu_shared_mib = 0.0
        wddm_pdh_ok = 0
        io_read_bytes = 0.0

        if self._is_win:
            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if self._kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                sys_avail_mib = ms.ullAvailPhys / (1024.0 * 1024.0)

            pid = self.target_pid
            if pid is not None and pid > 0:
                hproc = self._kernel32.OpenProcess(
                    self.PROCESS_QUERY_LIMITED_INFORMATION | self.PROCESS_VM_READ,
                    False,
                    int(pid),
                )
                if hproc:
                    try:
                        pmc = _PROCESS_MEMORY_COUNTERS_EX()
                        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
                        if self._psapi.GetProcessMemoryInfo(
                            hproc, ctypes.byref(pmc), pmc.cb
                        ):
                            proc_rss_mib = pmc.WorkingSetSize / (1024.0 * 1024.0)
                            proc_priv_mib = pmc.PrivateUsage / (1024.0 * 1024.0)
                        ioc = _IO_COUNTERS()
                        if self._kernel32.GetProcessIoCounters(hproc, ctypes.byref(ioc)):
                            io_read_bytes = float(ioc.ReadTransferCount)
                    finally:
                        self._kernel32.CloseHandle(hproc)
                gpu_shared_mib, ok_pdh = self._sample_wddm_shared_mib(pid)
                wddm_pdh_ok = 1 if ok_pdh else 0
        else:
            # Lightweight POSIX fallback (for local unit tests on Mac/Linux)
            try:
                page_size = os.sysconf("SC_PAGE_SIZE")
                avail_pages = os.sysconf("SC_AVPHYS_PAGES")
                sys_avail_mib = (page_size * avail_pages) / (1024.0 * 1024.0)
            except Exception:
                sys_avail_mib = 0.0

        return {
            "proc_rss_mib": proc_rss_mib,
            "proc_private_mib": proc_priv_mib,
            "sys_avail_ram_mib": sys_avail_mib,
            "gpu_shared_mem_mib": gpu_shared_mib,
            "wddm_pdh_ok": wddm_pdh_ok,
            "proc_io_read_bytes": io_read_bytes,
        }

    def close(self) -> None:
        self._close_pdh()


# ---------------------------------------------------------------------------
# Background Telemetry Daemon
# ---------------------------------------------------------------------------

def resolve_wddm_baseline_mib(
    engine_type: str,
    cli_baseline_mib: float = 0.0,
    reported_pinned_bytes: int | None = None,
) -> tuple[float, str]:
    """Enforce Red-Team Phase 0 Audit Guardrail #3 for WDDM Shared GPU Memory baseline.

    - For 'native' engines: NEVER inherit llama.cpp's 102/264 MiB subtraction baseline!
      Hard-vetoes any positive CLI override and derives the exact baseline strictly
      from runtime-reported pinned_bytes (default 0.0 MiB -> ceiling <= pinned_bytes + 64 MiB).
    - For 'llama' engines: uses explicitly calibrated baseline transparently.
    """
    etype = engine_type.strip().lower()
    cli_val = assert_scalar_finite(float(cli_baseline_mib), "cli_wddm_baseline_mib")
    if cli_val < 0.0:
        raise ValueError(f"GATE_VETO_WDDM_BASELINE: negative baseline {cli_val}")

    if etype == "native":
        if cli_val > 0.0:
            raise ValueError(
                f"GATE_VETO_NATIVE_WDDM_BASELINE: --engine-type native forbids non-zero CLI "
                f"WDDM baseline subtraction ({cli_val} MiB); Guardrail #3 requires strictly "
                f"wddm_shared_peak <= pinned_bytes + 64.0 MiB from live /metrics or startup log."
            )
        if reported_pinned_bytes is not None:
            if reported_pinned_bytes < 0:
                raise ValueError(f"GATE_VETO_PINNED_BYTES: negative pinned_bytes={reported_pinned_bytes}")
            return float(reported_pinned_bytes) / (1024.0 * 1024.0), "native_reported_pinned_bytes"
        return 0.0, "native_zero_baseline"

    if etype == "llama":
        src = "llama_calibrated_cuda_host" if cli_val > 0.0 else "zero_baseline"
        return cli_val, src

    raise ValueError(f"Unknown engine_type={engine_type!r} (expected 'llama' or 'native')")


class TelemetryDaemon:
    """Samples NVML + Win32 process/WDDM metrics at <=100 ms intervals in background."""

    def __init__(
        self,
        output_csv: str | Path,
        interval_ms: float = 100.0,
        gpu_index: int = 0,
        target_pid: int | None = None,
        nvml_reader: NvmlReader | None = None,
        wddm_cuda_pinned_baseline_mib: float = 0.0,
        engine_type: str = "llama",
        wddm_baseline_source: str | None = None,
    ) -> None:
        if interval_ms <= 0 or interval_ms > 100.0:
            raise ValueError(
                f"GATE_VETO_INTERVAL: Telemetry interval_ms must be in (0, 100.0], got {interval_ms}"
            )
        base_mib, base_src = resolve_wddm_baseline_mib(
            engine_type=engine_type,
            cli_baseline_mib=wddm_cuda_pinned_baseline_mib,
        )
        self.output_csv = Path(output_csv)
        self.interval_s = interval_ms / 1000.0
        self.gpu_index = gpu_index
        self.engine_type = engine_type.strip().lower()
        self.wddm_cuda_pinned_baseline_mib = base_mib
        self.wddm_baseline_source = wddm_baseline_source or base_src
        self._own_nvml = nvml_reader is None
        self.nvml = nvml_reader or NvmlReader(gpu_index=gpu_index)
        self.host = HostProcessSampler(target_pid=target_pid)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._rows: list[dict[str, Any]] = []
        self._t0_perf: float = 0.0
        self._start_utc: str = ""
        self._end_utc: str = ""
        self._errors: list[str] = []
        self._post_init_ts_ms: float | None = None
        self._post_init_wddm_shared_mib: float | None = None

    def set_native_reported_pinned_bytes(self, pinned_bytes: int, source: str = "native_reported_pinned_bytes") -> None:
        """Bind exact runtime-reported pinned_bytes for native engine Gate 5 WDDM check."""
        base_mib, _ = resolve_wddm_baseline_mib(
            engine_type="native", cli_baseline_mib=0.0, reported_pinned_bytes=pinned_bytes
        )
        with self._lock:
            self.wddm_cuda_pinned_baseline_mib = base_mib
            self.wddm_baseline_source = source

    def mark_post_init(self) -> float | None:
        """Record steady post-init WDDM Shared GPU Memory timestamp/value after model+CUDA load.

        Enforces Red-Team PHASE1_AUDIT.md §3 Ruling 2:
          wddm_shared_peak - wddm_shared_post_init <= 64.0 MiB (zero runtime growth).
        """
        with self._lock:
            self._post_init_ts_ms = (time.perf_counter() - self._t0_perf) * 1000.0 if self._t0_perf > 0 else 0.0
            # Prefer a live post-ready PDH sample so pre-cuCtxCreate 0.0 samples never understate post-init!
            live_val: float | None = None
            try:
                snap = self.host.sample()
                if int(snap.get("wddm_pdh_ok", 0)) > 0:
                    live_val = float(snap["gpu_shared_mem_mib"])
            except Exception:
                live_val = None
            if live_val is not None:
                self._post_init_wddm_shared_mib = live_val
            else:
                pdh_vals = [float(r["gpu_shared_mem_mib"]) for r in self._rows if int(r.get("wddm_pdh_ok", 0)) > 0]
                if pdh_vals:
                    self._post_init_wddm_shared_mib = pdh_vals[-1]
            return self._post_init_wddm_shared_mib

    def set_target_pid(self, pid: int | None) -> None:
        with self._lock:
            self.host.set_pid(pid)

    def start(self) -> None:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._rows = []
        self._errors = []
        self._t0_perf = time.perf_counter()
        self._start_utc = utc_now_iso()
        self._thread = threading.Thread(target=self._loop, name="nvml-telemetry", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        next_tick = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            ts_ms = (now - self._t0_perf) * 1000.0
            try:
                gpu = self.nvml.sample()
                with self._lock:
                    host = self.host.sample()
                row = {"ts_ms": round(ts_ms, 2), **gpu, **host}
                self._rows.append(row)
            except Exception as exc:
                self._errors.append(f"t={ts_ms:.1f}ms: {exc}")

            next_tick += self.interval_s
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0:
                self._stop.wait(sleep_s)
            else:
                next_tick = time.perf_counter()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._end_utc = utc_now_iso()
        self.host.close()
        if self._own_nvml:
            self.nvml.close()

        # Persist CSV trace
        with self.output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for r in self._rows:
                writer.writerow({k: r.get(k, "") for k in CSV_COLUMNS})

        return summarize_telemetry_rows(
            self._rows,
            wddm_cuda_pinned_baseline_mib=self.wddm_cuda_pinned_baseline_mib,
            engine_type=self.engine_type,
            wddm_baseline_source=self.wddm_baseline_source,
            wddm_shared_post_init_mib=self._post_init_wddm_shared_mib,
            meta={
                "csv_path": str(self.output_csv),
                "engine_type": self.engine_type,
                "wddm_baseline_source": self.wddm_baseline_source,
                "post_init_ts_ms": round(self._post_init_ts_ms, 2) if self._post_init_ts_ms is not None else None,
                "backend": self.nvml.backend,
                "gpu_name": self.nvml.gpu_name,
                "driver_version": self.nvml.driver_version,
                "vram_total_mib": round(self.nvml.vram_total_mib, 2),
                "power_supported": self.nvml.power_supported,
                "interval_target_ms": self.interval_s * 1000.0,
                "start_utc": self._start_utc,
                "end_utc": self._end_utc,
                "sample_errors": self._errors,
            },
        )


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Empty sequence for percentile")
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, int(math.ceil(idx)))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_telemetry_rows(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any] | None = None,
    vram_min_free_gate_mib: float = 768.0,
    wddm_shared_max_gate_mib: float = 64.0,
    wddm_cuda_pinned_baseline_mib: float = 0.0,
    sys_ram_min_avail_gate_mib: float = 3072.0,
    engine_type: str = "llama",
    wddm_baseline_source: str | None = None,
    native_driver_ctx_floor_mib: float = NATIVE_WDDM_DRIVER_CTX_FLOOR_MIB,
    wddm_shared_post_init_mib: float | None = None,
) -> dict[str, Any]:
    """Compute Gate 3.2 & Gate 5 telemetry summary with strict isfinite() guards."""
    if not rows:
        raise ValueError("GATE_VETO_NO_TELEMETRY: zero telemetry samples captured")
    etype = engine_type.strip().lower()
    if etype == "native" and wddm_baseline_source not in (
        "native_reported_pinned_bytes",
        "native_zero_baseline",
        None,
    ):
        raise ValueError(
            f"GATE_VETO_NATIVE_WDDM_BASELINE: disallowed wddm_baseline_source={wddm_baseline_source!r} for native engine"
        )
    if etype == "native" and wddm_baseline_source is None and float(wddm_cuda_pinned_baseline_mib) > 0.0:
        raise ValueError(
            f"GATE_VETO_NATIVE_WDDM_BASELINE: native telemetry cannot subtract unverified baseline "
            f"{wddm_cuda_pinned_baseline_mib} MiB without explicit native_reported_pinned_bytes source"
        )
    eff_base_source = wddm_baseline_source or (
        "native_zero_baseline" if etype == "native" else ("llama_calibrated_cuda_host" if wddm_cuda_pinned_baseline_mib > 0 else "zero_baseline")
    )

    ts = [float(r["ts_ms"]) for r in rows]
    temps = [float(r["temp_c"]) for r in rows]
    powers = [float(r["power_w"]) for r in rows]
    sm_clks = [float(r["sm_clk_mhz"]) for r in rows]
    mem_clks = [float(r["mem_clk_mhz"]) for r in rows]
    vram_used = [float(r["vram_used_mib"]) for r in rows]
    vram_free = [float(r["vram_free_mib"]) for r in rows]
    gpu_util = [float(r["gpu_util_pct"]) for r in rows]
    proc_rss = [float(r["proc_rss_mib"]) for r in rows]
    proc_priv = [float(r["proc_private_mib"]) for r in rows]
    sys_avail = [float(r["sys_avail_ram_mib"]) for r in rows]
    gpu_shared = [float(r["gpu_shared_mem_mib"]) for r in rows]
    io_reads = [float(r.get("proc_io_read_bytes", 0.0)) for r in rows]
    masks = [int(r["throttle_bitmask"]) for r in rows]

    # Gate 0: strict isfinite() BEFORE any statistics
    for name, arr in [
        ("ts_ms", ts),
        ("temp_c", temps),
        ("power_w", powers),
        ("sm_clk_mhz", sm_clks),
        ("mem_clk_mhz", mem_clks),
        ("vram_used_mib", vram_used),
        ("vram_free_mib", vram_free),
        ("gpu_util_pct", gpu_util),
        ("proc_rss_mib", proc_rss),
        ("proc_private_mib", proc_priv),
        ("sys_avail_ram_mib", sys_avail),
        ("gpu_shared_mem_mib", gpu_shared),
        ("proc_io_read_bytes", io_reads),
    ]:
        assert_all_finite(arr, name=name)

    # Trapezoidal energy integration (Joules)
    energy_j = 0.0
    dts: list[float] = []
    for i in range(1, len(ts)):
        dt_ms = ts[i] - ts[i - 1]
        if dt_ms > 0:
            dts.append(dt_ms)
            energy_j += 0.5 * (powers[i] + powers[i - 1]) * (dt_ms / 1000.0)

    temps_s = sorted(temps)
    powers_s = sorted(powers)
    dts_s = sorted(dts) if dts else [0.0]

    thermal_throttle_samples = sum(1 for m in masks if (m & THERMAL_THROTTLE_MASK) != 0)
    power_cap_samples = sum(1 for m in masks if (m & THROTTLE_SW_POWER_CAP) != 0)
    hw_slowdown_samples = sum(1 for m in masks if (m & THROTTLE_HW_SLOWDOWN) != 0)
    union_mask = 0
    for m in masks:
        union_mask |= m

    vram_min_free = min(vram_free)
    wddm_shared_peak = max(gpu_shared)
    pinned_mib = float(wddm_cuda_pinned_baseline_mib)
    driver_floor_mib = float(native_driver_ctx_floor_mib) if etype == "native" else 0.0
    assert_scalar_finite(driver_floor_mib, "driver_floor_mib")
    if driver_floor_mib < 0.0:
        raise ValueError(f"GATE_VETO_WDDM_BASELINE: negative driver_floor_mib={driver_floor_mib}")

    wddm_effective_baseline_mib = driver_floor_mib + pinned_mib
    wddm_effective_ceiling_mib = wddm_effective_baseline_mib + float(wddm_shared_max_gate_mib)
    wddm_spillover_mib = max(0.0, wddm_shared_peak - wddm_effective_baseline_mib)

    # Determine steady post-init WDDM shared memory for Ruling 2 zero-runtime-growth check:
    #   wddm_shared_peak - wddm_shared_post_init <= 64.0 MiB
    post_init_ts = (meta or {}).get("post_init_ts_ms")
    if wddm_shared_post_init_mib is not None:
        eff_post_init_mib = assert_scalar_finite(float(wddm_shared_post_init_mib), "wddm_shared_post_init_mib")
    else:
        pdh_rows = [r for r in rows if int(r.get("wddm_pdh_ok", 0)) > 0]
        src_rows = pdh_rows if pdh_rows else list(rows)
        if post_init_ts is not None:
            after_init = [float(r["gpu_shared_mem_mib"]) for r in src_rows if float(r["ts_ms"]) >= float(post_init_ts)]
            eff_post_init_mib = after_init[0] if after_init else float(src_rows[0]["gpu_shared_mem_mib"])
        else:
            # Un-marked CLI trace (no /health post-init boundary): ignore pre-cuCtxCreate 0.0 and
            # mid-init ramp before driver_floor + pinned_mib settles, while still catching >64 MiB growth.
            nonzero = [float(r["gpu_shared_mem_mib"]) for r in src_rows if float(r["gpu_shared_mem_mib"]) > 0.0]
            first_nz = nonzero[0] if nonzero else float(src_rows[0]["gpu_shared_mem_mib"])
            if etype == "native":
                eff_post_init_mib = min(wddm_shared_peak, max(first_nz, wddm_effective_baseline_mib))
            else:
                eff_post_init_mib = first_nz
    wddm_post_init_delta_mib = max(0.0, wddm_shared_peak - eff_post_init_mib)

    sys_ram_min_avail = min(sys_avail)
    io_read_delta = max(0.0, max(io_reads) - min(io_reads)) if io_reads else 0.0
    pdh_hits = sum(1 for r in rows if int(r.get("wddm_pdh_ok", 0)) > 0)
    gpu_active = max(gpu_util) > 0.0
    # Anti-blind-spot Gate 6 rule: never silently pass WDDM shared memory when GPU was active
    # on Windows (or explicit require_wddm_pdh=True) yet 0 PDH samples succeeded!
    wddm_pdh_verified = (pdh_hits > 0) or (not gpu_active)
    require_pdh = bool((meta or {}).get("require_wddm_pdh", os.name == "nt"))

    # Gate 5 safety flags:
    #   - llama: spillover above calibrated CUDA_Host baseline <= 64 MiB
    #   - native (Red-Team PHASE1_AUDIT.md §3 Ruling 2 DUAL CHECK):
    #       (1) wddm_shared_peak <= 74.0 + qwen4_pinned_host_bytes_mib + 64.0 MiB
    #       (2) wddm_shared_peak - wddm_shared_post_init <= 64.0 MiB
    gate_thermal_ok = thermal_throttle_samples == 0
    gate_vram_ok = vram_min_free >= vram_min_free_gate_mib
    gate_wddm_abs_ok = wddm_spillover_mib <= wddm_shared_max_gate_mib
    gate_wddm_growth_ok = (wddm_post_init_delta_mib <= wddm_shared_max_gate_mib) if etype == "native" else True
    gate_wddm_ok = gate_wddm_abs_ok and gate_wddm_growth_ok and (
        wddm_pdh_verified if require_pdh else True
    )
    gate_ram_ok = sys_ram_min_avail >= sys_ram_min_avail_gate_mib

    drv_str = str((meta or {}).get("driver_version", ""))
    driver_floor_match = (not drv_str) or drv_str.startswith(NATIVE_WDDM_CALIBRATED_DRIVER)

    return {
        "meta": dict(meta or {}),
        "sample_count": len(rows),
        "duration_s": round((ts[-1] - ts[0]) / 1000.0, 3) if len(ts) > 1 else 0.0,
        "dt_p50_ms": round(_percentile(dts_s, 0.50), 2),
        "dt_p95_ms": round(_percentile(dts_s, 0.95), 2),
        "temp_c": {
            "min": round(temps_s[0], 2),
            "mean": round(sum(temps) / len(temps), 2),
            "p50": round(_percentile(temps_s, 0.50), 2),
            "p95": round(_percentile(temps_s, 0.95), 2),
            "max": round(temps_s[-1], 2),
        },
        "power_w": {
            "mean": round(sum(powers) / len(powers), 2),
            "p50": round(_percentile(powers_s, 0.50), 2),
            "max": round(powers_s[-1], 2),
            "energy_j": round(energy_j, 2),
        },
        "clocks_mhz": {
            "sm_mean": round(sum(sm_clks) / len(sm_clks), 1),
            "sm_min": int(min(sm_clks)),
            "sm_max": int(max(sm_clks)),
            "mem_mean": round(sum(mem_clks) / len(mem_clks), 1),
        },
        "throttle": {
            "union_bitmask_hex": hex(union_mask),
            "union_flags": decode_throttle_mask(union_mask),
            "thermal_throttle_samples": thermal_throttle_samples,
            "power_cap_samples": power_cap_samples,
            "hw_slowdown_samples": hw_slowdown_samples,
        },
        "memory_mib": {
            "vram_peak_used": round(max(vram_used), 2),
            "vram_min_free": round(vram_min_free, 2),
            "wddm_shared_peak": round(wddm_shared_peak, 2),
            "wddm_driver_ctx_floor_mib": round(driver_floor_mib, 2),
            "wddm_driver_floor_calibrated_for": NATIVE_WDDM_CALIBRATED_DRIVER if etype == "native" else None,
            "wddm_driver_floor_driver_match": driver_floor_match,
            "wddm_cuda_pinned_baseline": round(pinned_mib, 2),
            "wddm_baseline_source": eff_base_source,
            "wddm_effective_ceiling_mib": round(wddm_effective_ceiling_mib, 2),
            "wddm_spillover_mib": round(wddm_spillover_mib, 2),
            "wddm_shared_post_init_mib": round(eff_post_init_mib, 2),
            "wddm_post_init_delta_mib": round(wddm_post_init_delta_mib, 2),
            "wddm_pdh_sample_hits": pdh_hits,
            "wddm_pdh_verified": wddm_pdh_verified,
            "proc_rss_peak": round(max(proc_rss), 2),
            "proc_private_peak": round(max(proc_priv), 2),
            "sys_ram_min_avail": round(sys_ram_min_avail, 2),
        },
        "gpu_util_mean_pct": round(sum(gpu_util) / len(gpu_util), 2),
        "proc_io_read_delta_bytes": int(io_read_delta),
        "gates": {
            "thermal_throttle_zero": gate_thermal_ok,
            "vram_headroom_ok": gate_vram_ok,
            "wddm_abs_ceiling_ok": gate_wddm_abs_ok,
            "wddm_post_init_growth_ok": gate_wddm_growth_ok,
            "wddm_shared_ok": gate_wddm_ok,
            "wddm_pdh_verified": wddm_pdh_verified,
            "sys_ram_headroom_ok": gate_ram_ok,
            "all_host_gates_pass": gate_thermal_ok and gate_vram_ok and gate_wddm_ok and gate_ram_ok,
        },
    }


def load_telemetry_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "ts_ms": float(r["ts_ms"]),
                    "temp_c": float(r["temp_c"]),
                    "power_w": float(r["power_w"]),
                    "sm_clk_mhz": float(r["sm_clk_mhz"]),
                    "mem_clk_mhz": float(r["mem_clk_mhz"]),
                    "throttle_bitmask": int(r["throttle_bitmask"], 0),
                    "vram_used_mib": float(r["vram_used_mib"]),
                    "vram_free_mib": float(r["vram_free_mib"]),
                    "gpu_util_pct": float(r["gpu_util_pct"]),
                    "proc_rss_mib": float(r["proc_rss_mib"]),
                    "proc_private_mib": float(r["proc_private_mib"]),
                    "sys_avail_ram_mib": float(r["sys_avail_ram_mib"]),
                    "gpu_shared_mem_mib": float(r["gpu_shared_mem_mib"]),
                    "wddm_pdh_ok": int(r.get("wddm_pdh_ok", 0)),
                    "proc_io_read_bytes": float(r.get("proc_io_read_bytes", 0.0)),
                }
            )
    return rows


def check_thermal_band(
    summary_a: Mapping[str, Any],
    summary_b: Mapping[str, Any],
    max_delta_c: float = 5.0,
) -> dict[str, Any]:
    """Gate 3.2 hard check: |T_mean_A - T_mean_B| <= 5.0 C and zero thermal throttle."""
    t_a = assert_scalar_finite(summary_a["temp_c"]["mean"], "temp_a_mean")
    t_b = assert_scalar_finite(summary_b["temp_c"]["mean"], "temp_b_mean")
    t_max_a = assert_scalar_finite(summary_a["temp_c"]["max"], "temp_a_max")
    t_max_b = assert_scalar_finite(summary_b["temp_c"]["max"], "temp_b_max")
    delta_mean = abs(t_a - t_b)
    delta_max = abs(t_max_a - t_max_b)

    thr_a = int(summary_a["throttle"]["thermal_throttle_samples"])
    thr_b = int(summary_b["throttle"]["thermal_throttle_samples"])

    passed = (delta_mean <= max_delta_c) and (thr_a == 0) and (thr_b == 0)
    return {
        "temp_mean_a_c": t_a,
        "temp_mean_b_c": t_b,
        "delta_mean_c": round(delta_mean, 3),
        "delta_max_c": round(delta_max, 3),
        "limit_c": max_delta_c,
        "thermal_throttle_a": thr_a,
        "thermal_throttle_b": thr_b,
        "passed": passed,
        "verdict": "PASS" if passed else "VETO_THERMAL_BAND",
    }
