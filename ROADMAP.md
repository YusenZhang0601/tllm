# Roadmap

I prioritize work by **measured impact per unit of engineering complexity**, strictly bounded by zero quality degradation ([docs/METHODOLOGY.md](docs/METHODOLOGY.md)). Every optimization must first prove itself on the physical critical path via ablation.

## v0.1 — Ada `sm_89` 8 GiB Consumer Limit & Pure-Rust Serving (Completed, Dec 2026)

- [x] 5D physical silicon survey (L2/VRAM bandwidth, FP32/BF16/FP8/INT8 Tensor Core ladder, hybrid `6P+8E` DDR5, single-DMA PCIe, NVMe Direct-IO, WDDM 200 Hz preemption cliff).
- [x] Zero-dependency C++20/CUDA single-binary engine (`engines/qwen4-sm89/`): `.q4pack v2 ⊔ NCL-4`, `VRAM_HOT ⊔ RAM_COLD`, deterministic epoch promotion, 0-spill `sm_89` kernels, `1M` exact FP16 3-tier NVMe KV (`5/5` NIAH), 3-tier protected prefix cache, unbiased stochastic MTP (`T > 0`).
- [x] Zero-crate pure-Rust tri-protocol hot-reload companion gateway (`gateway/tri-protocol-rs/`): OpenAI Chat, OpenAI Responses, Anthropic Messages (`/count_tokens`).
- [x] Independent adversarial red-team certification (`WAVE6_FINAL_AUDIT: [APPROVE]`) and 7-item falsified-idea graveyard.

## v0.2 — Blackwell `sm_120` 16 GiB Cross-Generation Portability & High-ROI Upgrades (Next)

1. **Phase 0 Hardware Survey (`RTX 5060 Ti 16 GiB Blackwell sm_120` + `i7-14700F 8P+12E` + `64 GiB DDR5`)**:
   - Measure GDDR7 bandwidth, native `BF16` / `FP8` / `NVFP4` compute ladder, `8P+12E` asymmetric thread scaling, PCIe, and NVMe Direct-IO; populate the `sm_120` column in [knowledge/HARDWARE_PHYSICS_LEDGER.md](knowledge/HARDWARE_PHYSICS_LEDGER.md).
2. **Modular Core Extraction & `sm_120` Specialized Runtime**:
   - Extract architecture-agnostic building blocks (quantization repacking, Direct-IO tables, tiered KV, prefix-cache manager, Leviathan stochastic MTP) cleanly at the source level, and assemble an ultra-lean `sm_120` specialized runtime without bloating the binary.
   - Add engine-side hot-reloadable control-plane config (strictly separating hot runtime controls from cold static memory-pool topology).
3. **High-ROI Algorithmic Extensions for `<= 128K/256K` Consumer Budgets** (each gated by ablation & PPL/KL):
   - Multi-branch RAM/NVMe prefix anchor pool (Radix-style LRU anchors with `0` extra VRAM) to eliminate cold prefill when switching personas or agent clients.
   - Near-lossless `Q8_0` KV compaction (`8 KiB → 4.25 KiB` per 4-tok block, strictly gated by long-context PPL) to reclaim VRAM for hot experts and RAM for `NCL-4`.
   - Adaptive speculation depth (`d = 1..4`) + frequency-adaptive `Shortlist K = 8K–16K` for `output.weight`.
   - Medium-batch (`M = 8..32`) register-tiled CPU `MMQ` microkernels for `100–2,000`-token tool-return prefills.
   - Optional isolated multimodal sidecar (`mmproj`) loaded strictly on demand so pure-text runtimes carry zero vision tax.

## v0.3+ — Upstream Contributions & Lightweight Fine-Tuning Evolution

- **Targeted Upstream Contributions**: Validate applicable root-cause findings (e.g., long-context `double fmod` RoPE phase accuracy, `NCL-4` 0-ULP CPU linearization, Windows Direct-IO vs `mmap`, `sm_120` kernel edge cases) against upstream `main` of major inference engines (`llama.cpp`, `KTransformers`, `SGLang`, `vLLM`) and submit paired reproducible PRs + diagnostic issues where appropriate.
- **Fine-Tuning Extension Hook (From Inference → Lightweight Training)**:
  - Reuse the exact hardware physics ledger, CUDA/C++ building blocks, and zero-degradation validation gates to explore consumer-scale fine-tuning starting with **0.4B MTP drafter retraining** (lifting agent-workload acceptance from ~`80%` toward `85%+`), **LoRA/QLoRA**, and **quantization calibration**—extending naturally without pre-creating empty placeholder modules today.
