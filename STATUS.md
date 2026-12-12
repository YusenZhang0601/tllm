# Current Status

**Last Updated**: 2026-12-12

## Active Research Tracks

| Track | Target Hardware | Current Status | Certified Deliverable / Anchor | Next Step |
|---|---|---|---|---|
| **Study 01 (`v0.1`)** | RTX 4060 `8 GiB` Ada (`sm_89`) · i5-14600KF (`6P+8E`) · 32 GiB DDR5 · PCIe 4.0 NVMe (Win11 WDDM) | **Certified & Live Daily Serving** | [STUDY_REPORT.md](studies/2026-12_ada-sm89-8gb-qwen4-35b/STUDY_REPORT.md) · [WAVE6_REDTEAM_AUDIT.md](studies/2026-12_ada-sm89-8gb-qwen4-35b/WAVE6_REDTEAM_AUDIT.md) | Maintain as the `8 GiB` consumer benchmark & daily reference |
| **Companion Gateway (`v0.1`)** | Cross-platform pure Rust (`0` external crates) | **Delivered & CI-Verified** | [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/) (`603.5 KiB`, `4.86 MiB` RSS, OpenAI Chat/Responses + Anthropic Messages + TOML hot-reload) | Keep model-agnostic; extend tests for edge SSE cases as needed |
| **Study 02 (`v0.2`)** | RTX 5060 Ti `16 GiB` Blackwell (`sm_120`) · i7-14700F (`8P+12E`) · 64 GiB DDR5 · NVMe | **Queued (Phase 0 Next)** | Placeholder row reserved in [HARDWARE_PHYSICS_LEDGER.md](knowledge/HARDWARE_PHYSICS_LEDGER.md) | 5D physical hardware survey (GDDR7, BF16/FP8/NVFP4, PCIe, Direct-IO) + cross-gen core port |
| **Future Track: Lightweight Fine-Tuning** | Consumer `16 GiB+` GPU | **Governance Hook Reserved** | Outlined in [ROADMAP.md](ROADMAP.md) & [HARDWARE_PHYSICS_LEDGER.md](knowledge/HARDWARE_PHYSICS_LEDGER.md) | Start from domain MTP drafter retraining / LoRA / quantization calibration after `v0.2` |

## Certified Headline Baselines (Study 01 — `2026-12-12`)

- **Core Zero-Dep Engine (`qwen4-native`)**: `9.54–9.59 MiB`, `50/50` C++20 unit tests PASS, `0 B` SASS stack frame, `0` spill, `0` `c[0x3]` LUT instructions; `KL = 6.242e-10` vs exact FP32 master anchor; `1.73× Core / 1.77× E2E` vs `llama.cpp b13171` (`73.04 / 66.39 tok/s`, `math 2.04× / 2.06×`); `1M (1,047,451 tok)` exact FP16 NIAH **`5/5 (100.00%)`** with `wddmDelta = 0.0 MiB`.
- **Daily Serving Loop**: Protected 6-slot prefix cache + unbiased stochastic MTP (`T > 0`) + pure-Rust tri-protocol hot-reload gateway verified at `99.9%` prefix hit, `475 ms` TTFT, `53.5 tok/s` decode (`80%` MTP acceptance) on an `18.4K`-token agent workload.
