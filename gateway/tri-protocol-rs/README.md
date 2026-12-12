# `gateway/tri-protocol-rs` — Zero-Dependency Pure-Rust Tri-Protocol Hot-Reload Gateway

A model-agnostic, **zero-external-crate** (`Cargo.toml` has `0` dependencies—pure Rust `std` only) companion gateway compiling to **`603.5 KiB`** and running in **`4.86 MiB` RSS**.

## Supported Protocols & Features

- **OpenAI Chat Completions**: `POST /v1/chat/completions` (streaming SSE + non-streaming, tool calls, `reasoning_content`, `cached_tokens`, immediate upstream abort on `stop` or client disconnect).
- **OpenAI Responses API**: `POST /v1/responses` (13 typed SSE events, stateful `previous_response_id` chaining, `reasoning` + `function_call` items).
- **Anthropic Messages API**: `POST /v1/messages` + real-tokenizer `POST /v1/messages/count_tokens` (`thinking_delta`, `signature_delta`, `tool_use`, `cache_read_input_tokens`).
- **Zero-Downtime TOML Hot-Reload**: Watches the config file mtime every `1 s` (plus `POST /admin/reload`); syntax or validation errors automatically keep the previous live configuration intact.
- **Thinking-Model Safe Defaults**: Default `default_max_tokens = 16384` (auto-clamped to remaining context only when omitted; never imposes an artificial hard cap on explicit client `max_tokens`), `TCP_NODELAY`, and OS-entropy true random seeds.

## Build & Test (Cross-Platform, 100% Offline)

```bash
cargo test --manifest-path gateway/tri-protocol-rs/Cargo.toml
cargo build --release --manifest-path gateway/tri-protocol-rs/Cargo.toml
```

> **Windows GNU Toolchain Tip**: When compiling `x86_64-pc-windows-gnu`, keep Rust's self-contained GNU linker on `PATH` rather than prepending `llvm-mingw\bin` (which lacks `-lgcc`/`-lgcc_eh`).

## Running

```bash
cp gateway/tri-protocol-rs/gateway.example.toml gateway.local.toml
./gateway/tri-protocol-rs/target/release/qwen4-gateway --config gateway.local.toml
```
