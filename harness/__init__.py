"""Verification & Benchmark Harness for tLLM Native Engine (RTX 4060 Ada sm_89 WDDM).

Zero external inference dependencies (pure Python stdlib + optional numpy/ctypes).
Aligned strictly with Red-Team GATE_PROTOCOL.md (Gate 0, 3, 4, 5, 6).
"""

__version__ = "0.1.0"
__all__ = [
    "provenance",
    "nvml_telemetry",
    "host_guard",
    "corpus_and_niah",
    "oracle_checker",
    "timing_collector",
    "bench_runner",
]
