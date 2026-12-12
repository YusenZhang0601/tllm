# Status

Updated: 2026-12-12

| Track | Hardware | State | Primary Reference | Next |
|---|---|---|---|---|
| **Study 01 (`v0.1`)** | RTX 4060 8 GB (`sm_89`, Win11 WDDM), i5-14600KF, 32 GB DDR5, NVMe | Complete & running daily | [Study 01 report](studies/2026-12_ada-sm89-8gb-qwen4-35b/STUDY_REPORT.md) | Maintain as the 8 GB baseline |
| **Pure-Rust Gateway** | Cross-platform (`0` external crates) | Complete & CI-tested | [gateway/tri-protocol-rs/](gateway/tri-protocol-rs/) | Keep model-agnostic; harden SSE edge cases as needed |
| **Study 02 (`v0.2`)** | RTX 5060 Ti 16 GB (Blackwell `sm_120`), i7-14700F, 64 GB DDR5 | Queued | [Hardware ledger](knowledge/HARDWARE_PHYSICS_LEDGER.md) | Measure GDDR7 / FP8 / NVFP4 ceilings, port core engine |
| **Lightweight Fine-Tuning** | 16 GB+ consumer GPU | Planned later | [ROADMAP.md](ROADMAP.md) | Start with 0.4B MTP draft-head retraining after `v0.2` |
