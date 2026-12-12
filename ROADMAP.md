# Roadmap

## v0.1 — RTX 4060 8 GB (`sm_89`) & Pure-Rust Gateway (Done)

- [x] 5D hardware measurements (VRAM/L2, FP32/BF16/FP8/INT8, hybrid 6P+8E DDR5, PCIe single DMA, NVMe Direct-IO, WDDM 200 Hz preemption).
- [x] Zero-dependency C++20/CUDA engine (`engines/qwen4-sm89/`): `.q4pack v2 ⊔ NCL-4`, `VRAM_HOT ⊔ RAM_COLD`, deterministic epoch promotion, 0-spill `sm_89` kernels, 1M exact FP16 3-tier NVMe KV (`5/5` NIAH), protected prefix cache, unbiased stochastic MTP.
- [x] Zero-crate pure-Rust tri-protocol gateway (`gateway/tri-protocol-rs/`): OpenAI Chat, OpenAI Responses, Anthropic Messages, TOML hot-reload.

## v0.2 — RTX 5060 Ti 16 GB (Blackwell `sm_120`)

1. **Hardware survey**: Measure GDDR7 bandwidth, native `BF16` / `FP8` / `NVFP4` throughput, `8P+12E` DDR5 scaling, PCIe, and Direct-IO NVMe, and fill in the `sm_120` column of [knowledge/HARDWARE_PHYSICS_LEDGER.md](knowledge/HARDWARE_PHYSICS_LEDGER.md).
2. **Core extraction & `sm_120` runtime**: Split architecture-agnostic building blocks cleanly at the source level, assemble a lean `sm_120` binary, and add hot-reloadable control-plane config to the engine itself (keeping memory-pool layout cold/restart-only).
3. **Practical upgrades for `<= 128K/256K` daily context** (each gated by ablation and PPL checks):
   - Multi-branch RAM/NVMe prefix anchor pool (LRU, zero extra VRAM) for switching agent personas/clients without cold prefills.
   - `Q8_0` KV compaction (`8 KB → 4.25 KB` per 4-token block, gated by long-context PPL) to give more VRAM back to hot experts.
   - Dynamic speculation depth (`d = 1..4`) and frequency-adaptive `Shortlist K = 8K–16K` for `output.weight`.
   - Medium-batch (`M = 8..32`) register-tiled CPU `MMQ` microkernels for `100–2,000`-token tool-return prefills.
   - Optional on-demand multimodal sidecar (`mmproj`) isolated from pure-text runtimes.

## v0.3+ — Upstream PRs & Lightweight Fine-Tuning

- **Upstream contributions**: Check applicable findings (long-context `double fmod` RoPE phase, `NCL-4` CPU linearization, Windows Direct-IO vs `mmap`, `sm_120` kernel edge cases) against upstream `main` of `llama.cpp`, `KTransformers`, `SGLang`, and `vLLM`, and submit paired PRs + diagnostic issues where useful.
- **Fine-tuning**: Reuse the hardware ledger, CUDA kernels, and precision tests to explore consumer-scale fine-tuning, starting with retraining the `0.4B` MTP draft head (pushing agent acceptance past `85%`), LoRA/QLoRA, and quantization calibration.
