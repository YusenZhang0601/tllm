#!/usr/bin/env python3
"""Deterministic repository hygiene, link integrity, and zero-leak privacy gate for tLLM."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = (
    "README.md",
    "README.zh-CN.md",
    "AGENTS.md",
    "STATUS.md",
    "ROADMAP.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "LICENSE",
    "docs/ARCHITECTURE.md",
    "docs/METHODOLOGY.md",
    "knowledge/HARDWARE_PHYSICS_LEDGER.md",
    "knowledge/FALSIFIED_IDEAS.md",
    "gateway/tri-protocol-rs/Cargo.toml",
    "engines/qwen4-sm89/README.md",
    "harness/README.md",
)

SIZE_BUDGETS = {
    "AGENTS.md": 8192,
    "STATUS.md": 12288,
    "ROADMAP.md": 16384,
}

SKIP_DIRS = {".git", "target", "build", "dist", "__pycache__", ".pytest_cache", "runs"}
TEXT_EXTS = {
    ".md", ".py", ".rs", ".toml", ".yml", ".yaml", ".json",
    ".h", ".hpp", ".c", ".cpp", ".cu", ".ps1", ".sh", ".txt",
}

# Built dynamically so this script does not trigger its own literal leak patterns
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("macos_home_path", re.compile(r"/" + r"Users/mac/")),
    ("windows_user_path", re.compile(r"C:\\" + r"Users\\ASUS", re.I)),
    ("private_drive_path", re.compile(r"[ED]:\\" + r"(?:qwen4-engine|Cold-DR-Backup|python\\)", re.I)),
    ("private_host_id", re.compile(r"personal-" + r"tony|tony-" + r"nas", re.I)),
    ("private_lan_ip", re.compile(r"192\.168\.\d+\.\d+")),
    ("private_task_or_user", re.compile(
        r"BeijingControl" + r"Tunnel|InfraTriad" + r"GitSync|OKXPaper" + r"Ops|nonono" + r"0004"
    )),
    ("private_email", re.compile(r"zhangyswx" + r"@")),
    ("secret_token", re.compile(r"(?:gho_|ghp_|sk-proj-)[A-Za-z0-9_]{12,}|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY")),
]

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def iter_repo_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            yield Path(dirpath) / fname


def check_required_and_budgets(root: Path, errors: list[str]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for rel in REQUIRED_FILES:
        p = root / rel
        if not p.is_file():
            errors.append(f"MISSING_REQUIRED: {rel}")
    for rel, limit in SIZE_BUDGETS.items():
        p = root / rel
        if p.is_file():
            sz = p.stat().st_size
            sizes[rel] = sz
            if sz > limit:
                errors.append(f"SIZE_BUDGET_EXCEEDED: {rel} is {sz}B > {limit}B")
    return sizes


def check_markdown_links(root: Path, errors: list[str]) -> int:
    link_count = 0
    for path in iter_repo_files(root):
        if path.suffix.lower() != ".md":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # Ignore fenced code blocks
        cleaned = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in MD_LINK_RE.finditer(cleaned):
            raw_target = m.group(1).strip()
            if not raw_target or raw_target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target_no_anchor = raw_target.split("#", 1)[0].strip()
            if not target_no_anchor:
                continue
            link_count += 1
            resolved = (path.parent / target_no_anchor).resolve()
            if not resolved.exists():
                rel_src = path.relative_to(root)
                errors.append(f"BROKEN_LINK: {rel_src} -> {raw_target}")
    return link_count


def check_json_files(root: Path, errors: list[str]) -> int:
    count = 0
    for path in iter_repo_files(root):
        if path.suffix.lower() != ".json":
            continue
        count += 1
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"INVALID_JSON: {path.relative_to(root)}: {exc}")
    return count


def check_zero_crate_gateway(root: Path, errors: list[str]) -> None:
    cargo_toml = root / "gateway/tri-protocol-rs/Cargo.toml"
    if not cargo_toml.is_file():
        return
    in_deps = False
    for raw_line in cargo_toml.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            in_deps = line in ("[dependencies]", "[dev-dependencies]", "[build-dependencies]")
            continue
        if in_deps:
            errors.append(f"ZERO_CRATE_VIOLATION: gateway/tri-protocol-rs/Cargo.toml has dependency: {line}")


def check_privacy_forensics(root: Path, errors: list[str]) -> int:
    scanned = 0
    for path in iter_repo_files(root):
        if path.suffix.lower() not in TEXT_EXTS:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(root)
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in FORBIDDEN_PATTERNS:
                if pat.search(line):
                    errors.append(f"PRIVACY_LEAK[{label}]: {rel}:{lineno}")
    return scanned


def validate(root: Path = ROOT) -> tuple[bool, list[str], dict[str, object]]:
    errors: list[str] = []
    sizes = check_required_and_budgets(root, errors)
    links = check_markdown_links(root, errors)
    jsons = check_json_files(root, errors)
    check_zero_crate_gateway(root, errors)
    scanned = check_privacy_forensics(root, errors)
    summary = {
        "sizes": sizes,
        "links": links,
        "json_files": jsons,
        "files_scanned": scanned,
        "errors": len(errors),
    }
    return len(errors) == 0, errors, summary


def main() -> int:
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
    ok, errors, summary = validate(target)
    if not ok:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"VALIDATE_REPO FAIL | errors={len(errors)}", file=sys.stderr)
        return 1
    sizes_str = ", ".join(f"{k}={v}B/{SIZE_BUDGETS[k]}B" for k, v in summary["sizes"].items())
    print(
        f"VALIDATE_REPO PASS | {sizes_str} | links={summary['links']} | "
        f"json={summary['json_files']} | scanned={summary['files_scanned']} | leaks=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
