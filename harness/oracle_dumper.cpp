// Official llama.cpp (b13171) C-API Golden Oracle Dumper
// Links directly against official llama.dll + ggml.dll + ggml-base.dll (ZERO custom math).
// Dumps:
//   1) Full-vocab FP32 logits (logits.bin + logits.q4dump)
//   2) Exact tokenized prompt IDs (tokens.bin)
//   3) Exact full-tensor FP32 binary .q4dump files for key qwen4exp probe layers via cb_eval!

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const std::set<std::string> kProbeTensors = {
    "model.input_embed",
    "ple_embd",
    "ple_conv_out-1",
    "l_last-0",
    "l_last-1",
    "l_last-3",
    "l_last-19",
    "l_last-39",
    "h_nextn",
    "result_norm",
    "result_output",
};

static bool write_q4dump(
    const fs::path & path,
    const std::string & tensor_name,
    const std::vector<uint64_t> & shape,
    const std::vector<float> & values) {
    uint64_t dims[4] = {1, 1, 1, 1};
    for (size_t i = 0; i < std::min<size_t>(4, shape.size()); ++i) {
        dims[i] = shape[i];
    }
    const char magic[8] = {'Q', '4', 'O', 'R', 'A', 'C', 'L', 'E'};
    uint32_t ver = 1;
    uint32_t name_len = static_cast<uint32_t>(tensor_name.size());
    uint32_t ndims = static_cast<uint32_t>(shape.size());

    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    f.write(magic, 8);
    f.write(reinterpret_cast<const char *>(&ver), 4);
    f.write(reinterpret_cast<const char *>(&name_len), 4);
    f.write(reinterpret_cast<const char *>(&ndims), 4);
    f.write(reinterpret_cast<const char *>(dims), sizeof(dims));
    f.write(tensor_name.data(), name_len);
    f.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    return f.good();
}

struct DumpCtx {
    fs::path out_dir;
    bool dump_layers = false;
    std::vector<std::string> dumped_names;
};

static std::string sanitize_filename(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == ' ') {
            c = '_';
        }
    }
    return out;
}

static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = static_cast<DumpCtx *>(user_data);
    if (!ctx || !ctx->dump_layers || !t || !t->name[0]) {
        return false;
    }
    std::string name(t->name);
    if (kProbeTensors.find(name) == kProbeTensors.end()) {
        return false;
    }
    if (ask) {
        return true; // request post-eval callback for this probe tensor
    }

    const int64_t nelem = ggml_nelements(t);
    const size_t nbytes = ggml_nbytes(t);
    if (nelem <= 0 || nbytes == 0 || !ggml_is_contiguous(t)) {
        return true;
    }

    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);

    std::vector<float> vals(static_cast<size_t>(nelem));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(vals.data(), raw.data(), nbytes);
    } else if (t->type == GGML_TYPE_F16) {
        const auto * src = reinterpret_cast<const ggml_fp16_t *>(raw.data());
        for (int64_t i = 0; i < nelem; ++i) {
            vals[static_cast<size_t>(i)] = ggml_fp16_to_fp32(src[i]);
        }
    } else if (t->type == GGML_TYPE_BF16) {
        const auto * src = reinterpret_cast<const ggml_bf16_t *>(raw.data());
        for (int64_t i = 0; i < nelem; ++i) {
            vals[static_cast<size_t>(i)] = ggml_bf16_to_fp32(src[i]);
        }
    } else {
        std::fprintf(stderr, "[oracle_dumper] skipping non-float probe tensor %s (type=%d)\n", name.c_str(), (int)t->type);
        return true;
    }

    // Gate 0: hard abort on any NaN/Inf in dumped tensor!
    for (size_t i = 0; i < vals.size(); ++i) {
        if (!std::isfinite(vals[i])) {
            std::fprintf(stderr, "[oracle_dumper] GATE_VETO_NONFINITE in tensor %s at index %zu\n", name.c_str(), i);
            std::exit(2);
        }
    }

    std::vector<uint64_t> shape;
    int nd = ggml_n_dims(t);
    for (int d = 0; d < nd; ++d) {
        shape.push_back(static_cast<uint64_t>(t->ne[d]));
    }
    fs::path p = ctx->out_dir / ("layer_" + sanitize_filename(name) + ".q4dump");
    if (!write_q4dump(p, name, shape, vals)) {
        std::fprintf(stderr, "[oracle_dumper] failed writing %s\n", p.string().c_str());
        std::exit(3);
    }
    ctx->dumped_names.push_back(name);
    std::fprintf(stderr, "[oracle_dumper] dumped %s shape=[%lld,%lld,%lld,%lld] nelem=%lld -> %s\n",
                 name.c_str(), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                 (long long)nelem, p.filename().string().c_str());
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string ple_path;
    std::string prompt;
    std::string prompt_file;
    std::string out_dir;
    int threads = 12;
    int ngl = 99;
    int n_ctx = 2048;
    int moe_cache_mib = 0;
    float moe_cache_cpu_share = 0.0f;
    bool cmoe = true;
    int ncmoe = -1;
    bool fa_on = true;
    bool dump_layers = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_path = need_val();
        else if (a == "--ple") ple_path = need_val();
        else if (a == "-p" || a == "--prompt") prompt = need_val();
        else if (a == "--prompt-file") prompt_file = need_val();
        else if (a == "--out-dir") out_dir = need_val();
        else if (a == "-t" || a == "--threads") threads = std::stoi(need_val());
        else if (a == "-ngl") ngl = std::stoi(need_val());
        else if (a == "-c") n_ctx = std::stoi(need_val());
        else if (a == "--moe-cache-mib") moe_cache_mib = std::stoi(need_val());
        else if (a == "--moe-cache-cpu-share") moe_cache_cpu_share = std::stof(need_val());
        else if (a == "-cmoe") { cmoe = true; ncmoe = -1; }
        else if (a == "-ncmoe") { cmoe = false; ncmoe = std::stoi(need_val()); }
        else if (a == "-fa") { std::string v = need_val(); fa_on = (v == "on" || v == "1" || v == "true"); }
        else if (a == "--dump-layers") dump_layers = true;
    }

    if (model_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "Usage: oracle_dumper -m <model.gguf> [--ple <ngram.gguf>] (-p <text> | --prompt-file <file>) --out-dir <dir> [--dump-layers]\n");
        return 1;
    }
    if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary);
        if (!pf) {
            std::fprintf(stderr, "Failed to open prompt file: %s\n", prompt_file.c_str());
            return 1;
        }
        prompt.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "Prompt is empty!\n");
        return 1;
    }

    fs::create_directories(out_dir);
    ggml_backend_load_all();
    llama_backend_init();

    // Build tensor buffer type overrides (per_layer_token_embd=CPU + MoE overrides)
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    std::vector<std::string> patterns;
    patterns.push_back("per_layer_token_embd");
    if (cmoe) {
        patterns.push_back("\\.ffn_(gate|up|down)_exps\\.");
    } else if (ncmoe > 0) {
        for (int il = 0; il < ncmoe; ++il) {
            patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_(gate|up|down)_exps\\.");
        }
    }
    std::vector<llama_model_tensor_buft_override> overrides;
    for (const auto & pat : patterns) {
        overrides.push_back({pat.c_str(), cpu_buft});
    }
    overrides.push_back({nullptr, nullptr});

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.tensor_buft_overrides = overrides.data();

    llama_model * model = nullptr;
    if (!ple_path.empty()) {
        const char * splits[2] = {model_path.c_str(), ple_path.c_str()};
        model = llama_model_load_from_splits(splits, 2, mparams);
    } else {
        model = llama_model_load_from_file(model_path.c_str(), mparams);
    }
    if (!model) {
        std::fprintf(stderr, "[oracle_dumper] Failed to load model!\n");
        return 1;
    }

    DumpCtx dump_ctx;
    dump_ctx.out_dir = out_dir;
    dump_ctx.dump_layers = dump_layers;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    cparams.flash_attn_type = fa_on ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.moe_cache_size = static_cast<size_t>(moe_cache_mib) * 1024ULL * 1024ULL;
    cparams.moe_cache_cpu_share = moe_cache_cpu_share;
    if (dump_layers) {
        cparams.cb_eval = eval_callback;
        cparams.cb_eval_user_data = &dump_ctx;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "[oracle_dumper] Failed to create llama_context!\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    int n_tok_est = static_cast<int>(prompt.size()) + 16;
    std::vector<llama_token> tokens(static_cast<size_t>(n_tok_est));
    int n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), add_bos, true);
    if (n_tok < 0) {
        tokens.resize(static_cast<size_t>(-n_tok));
        n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), add_bos, true);
    }
    if (n_tok <= 0) {
        std::fprintf(stderr, "[oracle_dumper] Tokenization failed (%d)\n", n_tok);
        return 1;
    }
    tokens.resize(static_cast<size_t>(n_tok));

    llama_batch batch = llama_batch_get_one(tokens.data(), n_tok);
    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "[oracle_dumper] llama_decode failed!\n");
        return 1;
    }

    const float * logits_ptr = llama_get_logits_ith(ctx, n_tok - 1);
    if (!logits_ptr) {
        logits_ptr = llama_get_logits(ctx);
    }
    if (!logits_ptr) {
        std::fprintf(stderr, "[oracle_dumper] Failed to fetch logits!\n");
        return 1;
    }

    std::vector<float> logits(logits_ptr, logits_ptr + n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[static_cast<size_t>(i)])) {
            std::fprintf(stderr, "[oracle_dumper] GATE_VETO_NONFINITE in logits at %d\n", i);
            return 2;
        }
    }

    // Write logits.bin (raw FP32), logits.q4dump, and tokens.bin (raw int32)
    {
        std::ofstream f(fs::path(out_dir) / "logits.bin", std::ios::binary);
        f.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
    }
    write_q4dump(fs::path(out_dir) / "logits.q4dump", "result_output_last", {static_cast<uint64_t>(n_vocab)}, logits);
    {
        std::ofstream f(fs::path(out_dir) / "tokens.bin", std::ios::binary);
        f.write(reinterpret_cast<const char *>(tokens.data()), tokens.size() * sizeof(int32_t));
    }

    // Compute top-5 summary for quick provenance metadata
    std::vector<int> idx(static_cast<size_t>(n_vocab));
    for (int i = 0; i < n_vocab; ++i) idx[static_cast<size_t>(i)] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) {
        return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
    });

    {
        std::ofstream mf(fs::path(out_dir) / "meta.json");
        mf << "{\n";
        mf << "  \"n_vocab\": " << n_vocab << ",\n";
        mf << "  \"n_tokens\": " << n_tok << ",\n";
        mf << "  \"top5_ids\": [" << idx[0] << ", " << idx[1] << ", " << idx[2] << ", " << idx[3] << ", " << idx[4] << "],\n";
        mf << "  \"top5_logits\": [" << logits[idx[0]] << ", " << logits[idx[1]] << ", " << logits[idx[2]] << ", " << logits[idx[3]] << ", " << logits[idx[4]] << "],\n";
        mf << "  \"dumped_layers\": [";
        for (size_t i = 0; i < dump_ctx.dumped_names.size(); ++i) {
            if (i) mf << ", ";
            mf << "\"" << dump_ctx.dumped_names[i] << "\"";
        }
        mf << "]\n}\n";
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
