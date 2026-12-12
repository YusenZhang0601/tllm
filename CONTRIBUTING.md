# Contributing

`tLLM` is a personal systems engineering and inference research repo rather than a general-purpose user launcher. Contributions that add real measurements, clean fixes, or cross-hardware evidence are very welcome:

- **Hardware measurements**: bandwidth, compute ladder, PCIe/NVMe Direct-IO, and WDDM/Linux scheduling measurements following [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
- **Kernel & numerical fixes**: focused PRs backed by tests, `ptxas -v` / `cuobjdump` register/spill output, and precision checks.
- **Gateway & harness improvements**: protocol fixes for OpenAI Chat, OpenAI Responses, or Anthropic Messages (keeping `gateway/tri-protocol-rs` at zero external crates).
- **Counter-examples**: reproducible runs showing where an optimization fails on different GPUs, drivers, or workloads.

Before opening a PR, run the offline checks from the repository root:

```bash
python3 tools/validate_repo.py
cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml
python3 -m unittest discover -s harness -v
```

Please keep binaries, model weights, local absolute paths, private hostnames/IPs, and secrets out of commits. Contributions are licensed under [Apache-2.0](LICENSE).
