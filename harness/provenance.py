"""Gate 0 provenance, SHA-256 immutability guards, finite checks, and evidence tagging.

Hard invariants (Red-Team GATE_PROTOCOL.md Gate 0 & Gate 6):
- Every numerical check runs assert_all_finite() BEFORE any statistical aggregation.
- Golden asset directories are immutable once sealed; verification modes refuse writes.
- Every run records SHA-256 digests of binary, model shard, N-gram shard, and corpus,
  plus exact argv, relevant env vars, UTC/CST timestamps, and host/driver metadata.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

EVIDENCE_TAGS = frozenset({"[实测]", "[源码]", "[折算]", "[假设]"})
WALL_TIERS = frozenset({"物理墙", "模型墙", "工程浪费"})


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def cst_now_iso() -> str:
    tz = _dt.timezone(_dt.timedelta(hours=8))
    return _dt.datetime.now(tz).strftime("%Y-%m-%dT%H:%M:%S+08:00")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Streaming SHA-256 of any file (safe for 40.96 GB N-gram files)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def fast_file_fingerprint(path: str | Path) -> dict[str, Any]:
    """Quick structural fingerprint (size + first/mid/last 4 MiB SHA-256) for pre-check.

    NOTE: Never replaces full sha256_file() for official manifests; used when verifying
    whether a previously full-hashed 40.96 GB asset changed between adjacent runs.
    """
    p = Path(path)
    st = p.stat()
    size = st.st_size
    block = 4 * 1024 * 1024
    h = hashlib.sha256()
    with p.open("rb") as f:
        h.update(f.read(min(block, size)))
        if size > 2 * block:
            f.seek(size // 2 - block // 2)
            h.update(f.read(block))
        if size > block:
            f.seek(max(0, size - block))
            h.update(f.read(min(block, size)))
    return {
        "path": str(p),
        "size_bytes": size,
        "mtime_ns": st.st_mtime_ns,
        "sampled_sha256_12mib": h.hexdigest(),
    }


def verify_sha256(path: str | Path, expected_sha256: str) -> dict[str, Any]:
    """Verify exact full-file SHA-256; raises ValueError on mismatch."""
    expected = expected_sha256.strip().lower()
    actual = sha256_file(path)
    ok = actual == expected
    rec = {
        "path": str(path),
        "size_bytes": Path(path).stat().st_size,
        "expected_sha256": expected,
        "actual_sha256": actual,
        "match": ok,
    }
    if not ok:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return rec


def assert_all_finite(values: Iterable[float], name: str = "values") -> int:
    """Hard Gate 0/6 check: verify every element is finite (no NaN, +Inf, -Inf).

    Returns element count. Raises ValueError immediately on any non-finite element
    or empty sequence, preventing NaN > threshold -> False silent pass bugs.
    """
    count = 0
    for idx, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(
                f"GATE_VETO_NONFINITE: '{name}' contains non-finite value {v!r} at index {idx}"
            )
        count += 1
    if count == 0:
        raise ValueError(f"GATE_VETO_EMPTY: '{name}' is empty")
    return count


def assert_scalar_finite(value: float, name: str = "scalar") -> float:
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(
            f"GATE_VETO_NONFINITE: scalar '{name}' is non-finite ({value!r})"
        )
    return fv


def check_golden_immutable(golden_dir: str | Path, allow_create: bool = False) -> None:
    """Prevent accidental overwrite or mutation of a sealed Golden Oracle directory."""
    gd = Path(golden_dir)
    seal_file = gd / "GOLDEN_SEAL.json"
    if seal_file.exists():
        if allow_create:
            raise PermissionError(
                f"GATE_VETO_IMMUTABLE: Golden directory {gd} is already sealed by "
                f"{seal_file}. Refusing to overwrite locked Golden Oracle!"
            )
        return
    if not allow_create and not gd.exists():
        raise FileNotFoundError(f"Golden directory does not exist: {gd}")


def seal_golden_directory(
    golden_dir: str | Path,
    metadata: Mapping[str, Any],
    exclude_names: Sequence[str] = ("GOLDEN_SEAL.json",),
) -> Path:
    """Compute SHA-256 of every file in golden_dir and write GOLDEN_SEAL.json."""
    gd = Path(golden_dir)
    seal_path = gd / "GOLDEN_SEAL.json"
    if seal_path.exists():
        raise PermissionError(f"Golden directory {gd} is already sealed: {seal_path}")

    files: list[dict[str, Any]] = []
    for p in sorted(gd.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(gd).as_posix()
        if rel in exclude_names:
            continue
        files.append(
            {
                "rel_path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    seal = {
        "schema": "qwen4_golden_seal_v1",
        "sealed_utc": utc_now_iso(),
        "sealed_cst": cst_now_iso(),
        "file_count": len(files),
        "metadata": dict(metadata),
        "files": files,
    }
    seal["manifest_digest_sha256"] = sha256_bytes(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    seal_path.write_text(
        json.dumps(seal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return seal_path


def verify_golden_seal(golden_dir: str | Path) -> dict[str, Any]:
    """Independently re-hash every file listed in GOLDEN_SEAL.json; fail on any drift."""
    gd = Path(golden_dir)
    seal_path = gd / "GOLDEN_SEAL.json"
    if not seal_path.is_file():
        raise FileNotFoundError(f"Missing GOLDEN_SEAL.json in {gd}")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    files = seal.get("files", [])
    expected_manifest_digest = seal.get("manifest_digest_sha256")
    actual_manifest_digest = sha256_bytes(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    if expected_manifest_digest != actual_manifest_digest:
        raise ValueError(
            "GATE_VETO_SEAL_TAMPERED: GOLDEN_SEAL.json manifest_digest_sha256 mismatch!"
        )

    mismatches: list[dict[str, Any]] = []
    verified = 0
    for entry in files:
        target = gd / entry["rel_path"]
        if not target.is_file():
            mismatches.append(
                {"rel_path": entry["rel_path"], "error": "MISSING_FILE"}
            )
            continue
        actual_size = target.stat().st_size
        actual_sha = sha256_file(target)
        if actual_size != entry["size_bytes"] or actual_sha != entry["sha256"]:
            mismatches.append(
                {
                    "rel_path": entry["rel_path"],
                    "expected_size": entry["size_bytes"],
                    "actual_size": actual_size,
                    "expected_sha256": entry["sha256"],
                    "actual_sha256": actual_sha,
                }
            )
        else:
            verified += 1

    result = {
        "golden_dir": str(gd),
        "verified_files": verified,
        "total_files": len(files),
        "mismatches": mismatches,
        "passed": len(mismatches) == 0 and verified == len(files) and len(files) > 0,
    }
    if not result["passed"]:
        raise ValueError(
            f"GATE_VETO_GOLDEN_DRIFT: Golden seal verification failed: {mismatches}"
        )
    return result


def collect_run_provenance(
    argv: Sequence[str],
    binary_path: str | Path | None = None,
    model_path: str | Path | None = None,
    ngram_path: str | Path | None = None,
    model_sha256: str | None = None,
    ngram_sha256: str | None = None,
    extra_env_keys: Sequence[str] = (),
    repo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Capture Gate 0 mandatory execution provenance without ever leaking secrets."""
    safe_env_prefixes = (
        "CUDA_",
        "GGML_",
        "LLAMA_",
        "OMP_",
        "MKL_",
        "QWEN4_",
        "PYTHON",
    )
    blocked_substrings = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CRED")
    env_snapshot: dict[str, str] = {}
    for k, v in sorted(os.environ.items()):
        ku = k.upper()
        if any(b in ku for b in blocked_substrings):
            continue
        if ku.startswith(safe_env_prefixes) or k in extra_env_keys:
            env_snapshot[k] = v

    git_commit = None
    git_dirty = None
    if repo_dir is not None and Path(repo_dir).exists():
        try:
            git_commit = (
                subprocess.check_output(
                    ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                .decode("utf-8", errors="replace")
                .strip()
            )
            st = (
                subprocess.check_output(
                    ["git", "-C", str(repo_dir), "status", "--porcelain"],
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                .decode("utf-8", errors="replace")
                .strip()
            )
            git_dirty = bool(st)
        except Exception:
            pass

    rec: dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "timestamp_cst": cst_now_iso(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "argv": list(argv),
        "env": env_snapshot,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    if binary_path is not None and Path(binary_path).is_file():
        rec["binary"] = {
            "path": str(binary_path),
            "size_bytes": Path(binary_path).stat().st_size,
            "sha256": sha256_file(binary_path),
        }
    if model_path is not None and Path(model_path).is_file():
        rec["model_shard"] = {
            "path": str(model_path),
            "size_bytes": Path(model_path).stat().st_size,
            "sha256": model_sha256 or fast_file_fingerprint(model_path)["sampled_sha256_12mib"],
            "sha256_is_full": bool(model_sha256),
        }
    if ngram_path is not None and Path(ngram_path).is_file():
        rec["ngram_shard"] = {
            "path": str(ngram_path),
            "size_bytes": Path(ngram_path).stat().st_size,
            "sha256": ngram_sha256 or fast_file_fingerprint(ngram_path)["sampled_sha256_12mib"],
            "sha256_is_full": bool(ngram_sha256),
        }
    return rec


def atomic_write_json(path: str | Path, payload: Any) -> str:
    """Atomically write UTF-8 JSON and return its SHA-256 digest."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(p)
    return sha256_bytes(raw)
