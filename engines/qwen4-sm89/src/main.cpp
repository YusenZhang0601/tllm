// qwen4-native.exe — Zero-Dependency Single-Binary Native Inference Engine for Qwen4-35B-A3B
// Target: Consumer Ada sm_89 workstation (RTX 4060 8 GiB sm_89 WDDM, i5-14600KF AVX2/VNNI, 32 GiB DDR5, PCIe 4.0 NVMe).
// ZERO llama.cpp, ZERO ggml, ZERO cudart/cublas, ZERO Python runtime dependencies.

#include "qwen4/http_server.h"
#include "qwen4/model.h"
#include "qwen4/q4pack.h"

#ifdef Q4_HAS_EMBEDDED_PTX
#include "kernels_sm89_ptx.h"
#else
static const char kQwen4Sm89Ptx[]       = "";
static const char kQwen4Sm89SoaPtx[]    = "";
static const char kQwen4Sm89FusedPtx[]  = "";
static const char kQwen4Sm89Bf16TcPtx[] = "";
#endif

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

qwen4::NativeHttpServer* g_active_server = nullptr;

void signal_handler(int) {
    if (g_active_server) g_active_server->request_stop();
}

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "qwen4-native — Zero-Dependency Native Engine for Qwen4-35B-A3B (GSQ-RCO + 40.96GB PLE + MTP)\n"
        "Usage: %s --model <shard1.gguf> [options]\n\n"
        "Core Options:\n"
        "  --model, -m <path>         Shard-1 GGUF model path (required)\n"
        "  --ple <path>               40.96 GB BF16 N-gram GGUF path (Direct-IO, zero OS page-cache)\n"
        "  --ctx, -c <int>            Context length (default: 16384; supports up to 1048576)\n"
        "  --threads, -t <int>        CPU threads for cold MoE experts (default: 14 for i5-14600KF 6P+8E)\n"
        "  --gpu-budget-mib <int>     Hard VRAM cap in MiB (default: 5600; always keeps >=1024 MiB free)\n"
        "  --ram-budget-mib <int>     Host RAM budget in MiB (default: 14000; keeps >=3072 MiB free)\n"
        "  --ngram-cache-mib <int>    Bounded user-space exact BF16 PLE row cache MiB (default: 512)\n"
        "  --mtp <on|off>             Enable 2026-12-07 official blk.40 MTP lossless draft/verify (default: off)\n"
        "  --mtp-draft-max <int>      Max draft tokens per MTP step (default: 3)\n"
        "  --cpu-only                 Run strictly on CPU (explicit opt-in; default requires CUDA)\n"
        "  --ptx <path>               Override embedded sm_89 PTX with external .ptx/.cubin file\n"
        "  --kv-nvme <path>           Backing file for Tier-3 Direct-IO NVMe cold FP16 KV blocks (512K..1M)\n\n"
        "Generation & Oracle Verification Hooks:\n"
        "  --prompt, -p <text>        Prompt text\n"
        "  --prompt-file, -f <path>   Read prompt text from file\n"
        "  --tokens-file <path>       Read exact prompt token IDs (JSON array or whitespace/CSV ints)\n"
        "  --max-tokens, -n <int>     Max tokens to generate (default: 64)\n"
        "  --temp <float>             Sampling temperature (0.0 = deterministic greedy, default: 0.0)\n"
        "  --top-k <int>              Top-K sampling cutoff (default: 20)\n"
        "  --top-p <float>            Nucleus Top-P cutoff (default: 0.95)\n"
        "  --seed <uint64>            PRNG seed (default: 42)\n"
        "  --n-probs <int>            Record Top-K logprobs per generated token (default: 0)\n"
        "  --dump-logits <path>       Dump final FP32 logits (.bin) OR teacher-forced top-64 logprobs (.jsonl)\n"
        "  --dump-layer <list>        Comma-separated probe tags (embed,ple_embd,0,1,3,19,39,h_nextn,final,all)\n"
        "  --dump-layer-dir <dir>     Output directory for --dump-layer FP32 tensors (default: ./layer_dumps)\n"
        "  --timing-json <path>       Write dual-metric disjoint StageTimings JSON\n"
        "  --ngram-canary <spec>      Gate 4.8 in-memory overlay: row=<uint64>,bf16=<hex16>\n"
        "  --allow-no-ple-counterfactual  Explicit opt-in to run without --ple (default hard-fails)\n\n"
        "HTTP Server Mode (llama-server + OpenAI compatible):\n"
        "  --server                   Start native WinSock2/POSIX HTTP/1.1 + SSE server\n"
        "  --host <ip>                Bind address (default: 127.0.0.1)\n"
        "  --port <int>               Listen port (default: 8080)\n\n"
        "Phase 2 Acceleration & Tiered KV Options:\n"
        "  --pack-cache <path>        Use/auto-build .q4pack v2 SoA weight cache\n"
        "  --repack-only <path>       Offline 0-ULP repack GGUF -> .q4pack v2 and exit\n"
        "  --prefill-tc <fp32|split_bf16|selective_bf16|bf16>  Prefill GEMM precision (default: fp32)\n"
        "  --prefill-chunk <int>      Prefill chunk tokens C (1024|2048|4096, default: 2048)\n"
        "  --cpu-vnni                 Enable 8-bit AVX-VNNI cold-expert path (default: OFF)\n"
        "  --cpu-i16-madd             Enable 16-bit exact vpmaddwd cold-expert path (default: OFF)\n"
        "  --ncl4 <on|off>            Budget-capped 0-ULP NCL-4 Compact CPU cold experts (default: on)\n"
        "  --dynamic-promote <on|off> 40-layer online session hot-expert promotion (default: on for <256K ctx)\n"
        "  --expert-prior <path|none> Optional Q4EP Zipf expert frequency prior (explicit opt-in; default: none)\n"
        "  --calibrate-prior <path>   Record MoE routing frequencies and write Q4EP prior on exit\n"
        "  --mtp-shortlist-k <int>    MTP draft LM-head static shortlist K (0 = full 248320)\n"
        "  --cuda-graph <on|off>      Segmented CUDA Graph decode capture (default: on)\n"
        "  --kv-t1-mib <int>          Tier-1 VRAM hot KV block pool MiB (default: 256)\n"
        "  --kv-t2-mib <int>          Tier-2 RAM warm KV block pool MiB (default: 2560)\n"
        "  --slots <int>              Max concurrent sequence slots (default: 2)\n",
        argv0);
}

static bool parse_canary_spec(const std::string& spec, uint64_t& row_out, uint16_t& bf16_out, std::string& err) {
    // Accepts "row=12345,bf16=3F80", "row=12345,bf16=0x3F80", OR "12345:0x3F80"
    bool has_row = false;
    bf16_out = 0x3F80u;
    const size_t colon = spec.find(':');
    if (colon != std::string::npos && spec.find('=') == std::string::npos) {
        row_out  = std::strtoull(spec.substr(0, colon).c_str(), nullptr, 0);
        bf16_out = static_cast<uint16_t>(std::strtoul(spec.substr(colon + 1).c_str(), nullptr, 16));
        return true;
    }
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const size_t eq = item.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = item.substr(0, eq);
        const std::string v = item.substr(eq + 1);
        if (k == "row") {
            row_out = std::strtoull(v.c_str(), nullptr, 0);
            has_row = true;
        } else if (k == "bf16") {
            bf16_out = static_cast<uint16_t>(std::strtoul(v.c_str(), nullptr, 16));
        }
    }
    if (!has_row) {
        err = "Invalid --ngram-canary spec (expected row=<uint64>,bf16=<hex16>): " + spec;
        return false;
    }
    return true;
}

static bool read_text_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "Failed to open file: " + path; return false; }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

static bool read_tokens_file(const std::string& path, std::vector<int32_t>& out, std::string& err) {
    std::string raw;
    if (!read_text_file(path, raw, err)) return false;
    out.clear();
    // Accept JSON array [1, 2, 3], JSON object {"tokens":[...]}, OR whitespace/comma-separated ints
    size_t p = 0;
    while (p < raw.size() && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\r' || raw[p] == '\n')) ++p;
    if (p < raw.size() && (raw[p] == '[' || raw[p] == '{')) {
        qwen4::JsonVal jv;
        std::string jerr;
        if (qwen4::parse_json(raw, jv, jerr)) {
            const qwen4::JsonVal* arr = jv.is_array() ? &jv : jv.get("tokens");
            if (arr && arr->is_array()) {
                out.reserve(arr->arr.size());
                for (const auto& el : arr->arr) {
                    if (el.is_number()) out.push_back(static_cast<int32_t>(el.num));
                }
                return true;
            }
        }
    }
    // Fallback: extract signed integer tokens
    const char* cur = raw.c_str();
    while (*cur) {
        while (*cur && (*cur != '-' && (*cur < '0' || *cur > '9'))) ++cur;
        if (!*cur) break;
        char* endp = nullptr;
        long val = std::strtol(cur, &endp, 10);
        if (endp == cur) break;
        out.push_back(static_cast<int32_t>(val));
        cur = endp;
    }
    if (out.empty()) {
        err = "No integer token IDs found in --tokens-file: " + path;
        return false;
    }
    return true;
}

static bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

} // namespace

int main(int argc, char** argv) {
    qwen4::EngineOptions opts{};
    std::string err;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) {
                err = "Missing value for flag: " + arg;
                return false;
            }
            dst = argv[++i];
            return true;
        };

        std::string v;
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            if (!need_val(opts.model_path)) break;
        } else if (arg == "--ple") {
            if (!need_val(opts.ple_path)) break;
        } else if (arg == "--ctx" || arg == "-c") {
            if (!need_val(v)) break;
            opts.n_ctx = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--threads" || arg == "-t") {
            if (!need_val(v)) break;
            opts.n_threads = std::atoi(v.c_str());
        } else if (arg == "--gpu-budget-mib") {
            if (!need_val(v)) break;
            opts.gpu_budget_mib = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--ram-budget-mib") {
            if (!need_val(v)) break;
            opts.ram_budget_mib = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--ngram-cache-mib") {
            if (!need_val(v)) break;
            opts.ngram_cache_mib = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--mtp") {
            if (!need_val(v)) break;
            opts.mtp_enabled = (v == "on" || v == "1" || v == "true");
        } else if (arg == "--mtp-draft-max") {
            if (!need_val(v)) break;
            opts.mtp_draft_max = std::atoi(v.c_str());
        } else if (arg == "--cpu-only") {
            opts.cpu_only = true;
            opts.use_cuda = false;
        } else if (arg == "--ptx") {
            if (!need_val(opts.ptx_path)) break;
        } else if (arg == "--kv-nvme") {
            if (!need_val(opts.kv_nvme_path)) break;
        } else if (arg == "--prompt" || arg == "-p") {
            if (!need_val(opts.prompt)) break;
        } else if (arg == "--prompt-file" || arg == "-f") {
            if (!need_val(opts.prompt_file)) break;
        } else if (arg == "--tokens-file") {
            if (!need_val(opts.tokens_file)) break;
        } else if (arg == "--max-tokens" || arg == "-n") {
            if (!need_val(v)) break;
            opts.max_tokens = std::atoi(v.c_str());
        } else if (arg == "--temp") {
            if (!need_val(v)) break;
            opts.temperature = std::strtof(v.c_str(), nullptr);
        } else if (arg == "--top-k") {
            if (!need_val(v)) break;
            opts.top_k = std::atoi(v.c_str());
        } else if (arg == "--top-p") {
            if (!need_val(v)) break;
            opts.top_p = std::strtof(v.c_str(), nullptr);
        } else if (arg == "--seed") {
            if (!need_val(v)) break;
            opts.seed = std::strtoull(v.c_str(), nullptr, 10);
        } else if (arg == "--n-probs") {
            if (!need_val(v)) break;
            opts.n_probs = std::atoi(v.c_str());
        } else if (arg == "--dump-logits") {
            if (!need_val(opts.dump_logits_path)) break;
        } else if (arg == "--dump-layer") {
            if (!need_val(opts.dump_layer_spec)) break;
            if (opts.dump_layer_dir.empty()) opts.dump_layer_dir = "./layer_dumps";
        } else if (arg == "--dump-layer-dir") {
            if (!need_val(opts.dump_layer_dir)) break;
        } else if (arg == "--timing-json") {
            if (!need_val(opts.timing_json_path)) break;
        } else if (arg == "--ngram-canary") {
            if (!need_val(v)) break;
            opts.ngram_canary_enabled = true;
            if (!parse_canary_spec(v, opts.ngram_canary_row, opts.ngram_canary_bf16, err)) break;
        } else if (arg == "--allow-no-ple-counterfactual") {
            opts.allow_no_ple_counterfactual = true;
        } else if (arg == "--server") {
            opts.server_mode = true;
        } else if (arg == "--host") {
            if (!need_val(opts.server_host)) break;
        } else if (arg == "--port") {
            if (!need_val(v)) break;
            opts.server_port = std::atoi(v.c_str());
        } else if (arg == "--pack-cache") {
            if (!need_val(opts.pack_cache_path)) break;
        } else if (arg == "--repack-only") {
            if (!need_val(opts.repack_only_path)) break;
        } else if (arg == "--prefill-tc") {
            if (!need_val(v)) break;
            qwen4::PrefillTcMode parsed_tc = qwen4::PrefillTcMode::FP32;
            if (!qwen4::parse_prefill_tc_mode(v, parsed_tc)) {
                err = "Invalid --prefill-tc value (expected fp32, split_bf16, selective_bf16, or bf16): " + v;
                break;
            }
            opts.prefill_tc = v;
        } else if (arg == "--prefill-chunk") {
            if (!need_val(v)) break;
            opts.prefill_chunk_c = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--cpu-vnni") {
            opts.cpu_vnni = true;
        } else if (arg == "--cpu-i16-madd") {
            opts.cpu_i16_madd = true;
        } else if (arg == "--ncl4") {
            if (!need_val(v)) break;
            opts.enable_ncl4 = (v == "on" || v == "1" || v == "true");
        } else if (arg == "--dynamic-promote") {
            if (!need_val(v)) break;
            opts.dynamic_promote = (v == "on" || v == "1" || v == "true");
            opts.dynamic_promote_explicit = true;
        } else if (arg == "--expert-prior") {
            if (!need_val(opts.expert_prior_path)) break;
        } else if (arg == "--calibrate-prior") {
            if (!need_val(opts.calibrate_prior_path)) break;
        } else if (arg == "--mtp-shortlist-k") {
            if (!need_val(v)) break;
            opts.mtp_shortlist_k = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--cuda-graph") {
            if (!need_val(v)) break;
            opts.use_cuda_graph = (v == "on" || v == "1" || v == "true");
        } else if (arg == "--kv-t1-mib") {
            if (!need_val(v)) break;
            opts.kv_t1_mib = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--kv-t2-mib") {
            if (!need_val(v)) break;
            opts.kv_t2_mib = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--slots") {
            if (!need_val(v)) break;
            opts.max_slots = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        } else if (arg == "--prefix-ckpts") {
            if (!need_val(v)) break;
            opts.prefix_ckpts = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
            opts.prefix_ckpts_explicit = true;
        } else {
            err = "Unknown argument: " + arg;
            break;
        }
    }

    if (!err.empty()) {
        std::fprintf(stderr, "[qwen4-native] ERROR: %s\n", err.c_str());
        print_usage(argv[0]);
        return 2;
    }
    if (opts.model_path.empty()) {
        std::fprintf(stderr, "[qwen4-native] ERROR: --model <path> is required\n");
        print_usage(argv[0]);
        return 2;
    }
    if (opts.server_mode && !opts.prefix_ckpts_explicit) {
        opts.prefix_ckpts = 4u; // Default 4 multi-turn GDN+PLE prefix checkpoints (~252 MiB RAM) in HTTP server mode
    }

    // Mode 0: Offline 0-ULP .q4pack v2 repacker (--repack-only <out.q4pack>)
    if (!opts.repack_only_path.empty()) {
        const double tr0 = now_ms();
        qwen4::Q4PackBuildOptions bopt{};
        bopt.verify_roundtrip_memcmp = true;
        bopt.verify_dequant_0ulp     = true;
        bopt.output_default_slices   = 2;
        qwen4::Q4PackBuildStats bstats{};
        std::fprintf(stderr, "[qwen4-native] Repacking GGUF -> .q4pack v2 (0-ULP verified): %s -> %s\n",
                     opts.model_path.c_str(), opts.repack_only_path.c_str());
        if (!qwen4::build_q4pack_from_gguf(opts.model_path, opts.repack_only_path, bopt, bstats, err)) {
            std::fprintf(stderr, "[qwen4-native] FATAL REPACK ERROR: %s\n", err.c_str());
            return 1;
        }
        const double tr_ms = now_ms() - tr0;
        std::fprintf(stderr,
                     "[qwen4-native] REPACK OK: tensors=%u (tail4=%u), orig=%llu B, packed=%llu B, file=%llu B (%.1f ms)\n",
                     bstats.n_tensors_packed, bstats.tail4_tensors,
                     static_cast<unsigned long long>(bstats.total_orig_bytes),
                     static_cast<unsigned long long>(bstats.total_packed_bytes),
                     static_cast<unsigned long long>(bstats.output_file_bytes),
                     tr_ms);
        return 0;
    }

    // Load model, tokenizer, PLE Direct-IO store, CUDA Driver runtime & VRAM placement
    qwen4::EmbeddedPtxBundle ptx_bundle{};
    ptx_bundle.base   = kQwen4Sm89Ptx;
    ptx_bundle.soa    = kQwen4Sm89SoaPtx;
    ptx_bundle.fused  = kQwen4Sm89FusedPtx;
    ptx_bundle.bf16tc = kQwen4Sm89Bf16TcPtx;

    qwen4::Qwen4Engine engine;
    if (!engine.load(opts, ptx_bundle, err)) {
        std::fprintf(stderr, "[qwen4-native] FATAL LOAD ERROR: %s\n", err.c_str());
        return 1;
    }

    // Mode A: Native HTTP/1.1 + SSE Server
    if (opts.server_mode) {
        qwen4::NativeHttpServer srv(engine, opts.server_host, opts.server_port);
        g_active_server = &srv;
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);
        if (!srv.serve_forever(err)) {
            std::fprintf(stderr, "[qwen4-native] FATAL SERVER ERROR: %s\n", err.c_str());
            g_active_server = nullptr;
            return 1;
        }
        g_active_server = nullptr;
        return 0;
    }

    // Mode B: CLI Single-Shot Inference / Oracle Logits & Parity Dumper
    std::vector<int32_t> prompt_tokens;
    double tokenize_ms = 0.0;
    if (!opts.tokens_file.empty()) {
        if (!read_tokens_file(opts.tokens_file, prompt_tokens, err)) {
            std::fprintf(stderr, "[qwen4-native] ERROR: %s\n", err.c_str());
            return 2;
        }
    } else {
        std::string prompt_text = opts.prompt;
        if (!opts.prompt_file.empty()) {
            if (!read_text_file(opts.prompt_file, prompt_text, err)) {
                std::fprintf(stderr, "[qwen4-native] ERROR: %s\n", err.c_str());
                return 2;
            }
        }
        if (prompt_text.empty()) {
            prompt_text = "Hello";
        }
        const double t0 = now_ms();
        prompt_tokens = engine.tokenizer().encode(prompt_text, true);
        tokenize_ms = now_ms() - t0;
    }

    const bool dump_jsonl = !opts.dump_logits_path.empty() && ends_with(opts.dump_logits_path, ".jsonl");
    const bool dump_bin   = !opts.dump_logits_path.empty() && !dump_jsonl;

    // If --dump-logits <file.bin> is requested with --max-tokens 0 (or any run), dump exact final-prompt FP32 logits!
    if (dump_bin && opts.max_tokens == 0) {
        qwen4::StageTimings st{};
        st.tokenize_ms   = tokenize_ms;
        st.prompt_tokens = static_cast<int64_t>(prompt_tokens.size());
        std::vector<float> logits;
        const double te0 = now_ms();
        const double tp0 = now_ms();
        for (size_t i = 0; i < prompt_tokens.size(); ++i) {
            const bool is_last = (i + 1 == prompt_tokens.size());
            if (!engine.forward_trunk_token(prompt_tokens[i], static_cast<uint32_t>(i),
                                            false, is_last, logits, nullptr, st, err)) {
                std::fprintf(stderr, "[qwen4-native] FATAL FORWARD ERROR: %s\n", err.c_str());
                return 1;
            }
        }
        st.prefill_ms  = std::max(0.0, (now_ms() - tp0) - st.ngram_io_wait_ms);
        st.e2e_wall_ms = (now_ms() - te0) + tokenize_ms;

        std::ofstream ofs(opts.dump_logits_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            std::fprintf(stderr, "[qwen4-native] ERROR: cannot open %s for writing\n", opts.dump_logits_path.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(logits.data()),
                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[qwen4-native] Dumped %zu FP32 logits to %s\n",
                     logits.size(), opts.dump_logits_path.c_str());

        const std::string tjson = qwen4::stage_timings_to_json(st, true);
        if (!opts.timing_json_path.empty()) {
            std::ofstream tfs(opts.timing_json_path, std::ios::binary | std::ios::trunc);
            tfs << tjson << "\n";
        }
        std::fprintf(stderr, "[qwen4-native] TIMINGS: %s\n", tjson.c_str());
        return 0;
    }

    // Standard generation (or teacher-forced JSONL top-64 parity dump)
    qwen4::GenerationResult gr;
    auto stream_cb = [&](int32_t, const std::string& piece) {
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };

    if (!engine.generate(prompt_tokens,
                         dump_jsonl ? 0 : opts.max_tokens,
                         opts.temperature, opts.top_k, opts.top_p, opts.seed,
                         dump_jsonl ? std::max(opts.n_probs, 64) : opts.n_probs,
                         /*compute_prompt_logprobs=*/dump_jsonl,
                         /*cache_prompt=*/false,
                         gr,
                         dump_jsonl ? nullptr : std::function<void(int32_t, const std::string&)>(stream_cb),
                         err)) {
        std::fprintf(stderr, "\n[qwen4-native] FATAL GENERATE ERROR: %s\n", err.c_str());
        return 1;
    }
    gr.timings.tokenize_ms = tokenize_ms;
    gr.timings.e2e_wall_ms += tokenize_ms;
    if (!dump_jsonl) std::fprintf(stdout, "\n");

    // Dump teacher-forced JSONL matching red_team/audit_artifacts.py parity schema verbatim:
    //   {"pos": int, "target_id": int, "target_logp": float, "topk": [[id, logp], ...]}
    if (dump_jsonl) {
        std::ofstream ofs(opts.dump_logits_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            std::fprintf(stderr, "[qwen4-native] ERROR: cannot open %s for writing\n", opts.dump_logits_path.c_str());
            return 1;
        }
        ofs << std::setprecision(7);
        for (const auto& pl : gr.prompt_logprobs) {
            ofs << "{\"pos\":" << pl.pos
                << ",\"target_id\":" << pl.token_id
                << ",\"target_logp\":" << pl.target_logp
                << ",\"topk\":[";
            for (size_t j = 0; j < pl.topk.size(); ++j) {
                if (j > 0) ofs << ",";
                ofs << "[" << pl.topk[j].id << "," << pl.topk[j].logp << "]";
            }
            ofs << "]}\n";
        }
        std::fprintf(stderr, "[qwen4-native] Dumped %zu teacher-forced top-K JSONL rows to %s\n",
                     gr.prompt_logprobs.size(), opts.dump_logits_path.c_str());
    } else if (dump_bin) {
        const auto& plogits = engine.last_prompt_logits();
        if (!plogits.empty()) {
            std::ofstream ofs(opts.dump_logits_path, std::ios::binary | std::ios::trunc);
            if (ofs) {
                ofs.write(reinterpret_cast<const char*>(plogits.data()),
                          static_cast<std::streamsize>(plogits.size() * sizeof(float)));
                std::fprintf(stderr, "[qwen4-native] Dumped %zu final-prompt FP32 logits to %s\n",
                             plogits.size(), opts.dump_logits_path.c_str());
            }
        }
    }

    if (!opts.calibrate_prior_path.empty()) {
        if (!engine.save_calibrated_prior(opts.calibrate_prior_path, err)) {
            std::fprintf(stderr, "[qwen4-native] ERROR saving calibrated prior: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[qwen4-native] Saved calibrated Q4EP expert frequency prior to %s\n",
                     opts.calibrate_prior_path.c_str());
    }

    const std::string tjson = qwen4::stage_timings_to_json(gr.timings, true);
    if (!opts.timing_json_path.empty()) {
        std::ofstream tfs(opts.timing_json_path, std::ios::binary | std::ios::trunc);
        tfs << tjson << "\n";
    }
    std::fprintf(stderr, "[qwen4-native] TIMINGS: %s\n", tjson.c_str());
    return 0;
}
