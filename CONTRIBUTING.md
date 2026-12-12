# Contributing to tLLM

Thank you for your interest in **`tLLM`**.

## Positioning

I maintain `tLLM` as an **academic-grade systems research artifact**—focused on hardware roofline measurements, zero-dependency C++20/CUDA & pure-Rust implementations, rigorous zero-degradation gates, and honestly documented negative results. It is *not* a general-purpose end-user launcher or drop-in replacement for `llama.cpp` / `Ollama`.

## What Contributions Are Welcome

- **Reproducible hardware measurements**: 5D physical hardware surveys (VRAM bandwidth, Tensor Core TFLOPS ladder, CPU DDR bandwidth, PCIe, Direct-IO NVMe, OS preemption behavior) following [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
- **Verified microarchitecture & numerical fixes**: Minimal, root-cause PRs backed by unit tests, `ptxas -v` / `cuobjdump` register/spill receipts, and dual-anchor PPL/KL checks.
- **Pure-Rust gateway & harness improvements**: Protocol edge-case fixes (`OpenAI Chat`, `OpenAI Responses`, `Anthropic Messages`), zero-dependency parser hardening, and offline regression tests.
- **Counter-proofs & falsifications**: Reproducible experiments demonstrating where an optimization regresses on another GPU generation, driver, or workload.

## Required Checks Before Opening a PR

Run all three offline checks from the repository root:

```bash
python3 tools/validate_repo.py
cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml
python3 -m unittest discover -s harness -v
```

Please keep commits free of compiled binaries, model weights, local absolute paths, private hostnames/IPs, or credentials. By contributing, you agree that your contributions are licensed under [Apache-2.0](LICENSE).
