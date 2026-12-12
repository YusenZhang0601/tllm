# Changelog

All notable certified milestones in **`tLLM`** are recorded here.

## [0.1.0] - 2026-12-12

### Added
- **Study 01 (`RTX 4060 8 GiB Ada sm_89 WDDM` / `Qwen4-35B-A3B`)**:
  - Zero-dependency C++20/CUDA inference engine (`engines/qwen4-sm89/`): `.q4pack v2 ⊔ NCL-4` silicon-matched dual representation, `VRAM_HOT ⊔ RAM_COLD` non-duplicate partitioning, deterministic epoch-boundary hot-expert promotion, 0-spill `sm_89` kernels with zero `LDC c[0x3]` serialization, `2Q×8H` block-sparse attention, WDDM-safe `<= 1.0 ms` chunking + CUDA Graph replay, native `1M` exact FP16 3-tier NVMe KV (`5/5` NIAH), protected 6-slot 3-tier prefix cache, and zero-alloc batched Leviathan unbiased stochastic MTP (`T > 0`).
  - Zero-crate pure-Rust tri-protocol hot-reload companion gateway (`gateway/tri-protocol-rs/`): `603.5 KiB` binary (`4.86 MiB` RSS), supporting OpenAI Chat, OpenAI Responses (13 SSE event types + `previous_response_id`), and Anthropic Messages (`/count_tokens`, `thinking_delta`, `signature_delta`, `cache_read_input_tokens`) with TOML hot-reload and syntax-error rollback.
  - Sanitized Python red-team & benchmark harness (`harness/`) with unit test suite.
  - Living knowledge ledgers (`knowledge/HARDWARE_PHYSICS_LEDGER.md`, `knowledge/FALSIFIED_IDEAS.md`), methodology & architecture contracts (`docs/`), Study 01 report & red-team audit (`studies/2026-12_ada-sm89-8gb-qwen4-35b/`), deterministic repo validator (`tools/validate_repo.py`), and GitHub Actions CI.
