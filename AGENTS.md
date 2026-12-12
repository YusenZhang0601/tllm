# AGENTS.md — Living Maintenance Contract for tLLM

This file is the thin, stable cold-start entrypoint for human and agent contributors maintaining **`tLLM`**. Keep it lean: put domain depth in `docs/`, `knowledge/`, and `studies/`, and encode repeatable checks inside `tools/validate_repo.py` rather than inflating this file.

## Cold-Start Reading Order

1. [README.md](README.md) — positioning, headline certified measurements, and repo layout.
2. [STATUS.md](STATUS.md) — active hardware tracks, certified baselines, and current blockers.
3. [ROADMAP.md](ROADMAP.md) — planned cross-generation studies (`sm_89` → `sm_120` → lightweight fine-tuning).
4. Before claiming any performance or precision result, read [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md).
5. Before adding a new engine target or modifying shared interfaces, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## High-Risk Reflex Arcs (Trigger → Hard Gate → Authority Pointer)

- **Before adding or modifying any benchmark claim or speedup number**:
  Never divide an internal stripped metric (`Pure Core`) by a reference engine's full `predicted_per_second`, never label one deployment profile with another profile's speed, and require same-thermal-band (`|ΔT| <= 5.0 °C`) + dual-anchor precision evidence. Full protocol: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
- **Before proposing an optimization or re-opening a tempting shortcut**:
  Check [knowledge/FALSIFIED_IDEAS.md](knowledge/FALSIFIED_IDEAS.md) first; never re-try an empirically falsified path unless the governing hardware or numerical assumption has changed (e.g., `sm_89` → `sm_120`).
- **Before revising a prior conclusion**:
  Correct it in place with date and new evidence while preserving the falsified record; never silently overwrite historical study artifacts under `studies/`.
- **Before any commit, release, or public push**:
  Run `python3 tools/validate_repo.py`, `cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml`, and `python3 -m unittest discover -s harness -v`. Public commits must never contain local absolute paths, private hostnames, LAN/overlay IPs, personal scheduled task names, credentials, or compiled binaries (`dist/`, `build/`, `*.exe`, `*.gguf`).

## Living Structure & Rule Metabolism

- **Skeleton stays thin**: `AGENTS.md`, `STATUS.md`, and `ROADMAP.md` hold only live direction, active tracks, and reflex arcs. Completed experiments settle under `studies/<YYYY-MM>_<slug>/` and distilled laws settle under `knowledge/`.
- **Code stays modular**: share reusable components cleanly at the source level, while compiling ultra-lean specialized runtimes per architecture/model under `engines/<target>/` and keeping protocol gateways model-agnostic under `gateway/`.
- **Rule-into-bone priority**: repeatable hygiene or link bugs belong in `tools/validate_repo.py` and `.github/workflows/ci.yml` first, not as new prose paragraphs here.
