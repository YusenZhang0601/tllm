#include "qwen4/gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace qwen4 {

namespace {

template <typename T>
bool read_pod(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

bool read_gguf_str(std::ifstream& f, std::string& s) {
    uint64_t len = 0;
    if (!read_pod(f, len)) return false;
    if (len > (1ULL << 28)) return false; // sanity bound 256 MiB
    s.resize(static_cast<size_t>(len));
    if (len > 0 && !f.read(s.data(), static_cast<std::streamsize>(len))) return false;
    return true;
}

size_t fixed_elem_size(GGUFValType vt) noexcept {
    switch (vt) {
        case GGUFValType::UINT8:
        case GGUFValType::INT8:
        case GGUFValType::BOOL:    return 1;
        case GGUFValType::UINT16:
        case GGUFValType::INT16:   return 2;
        case GGUFValType::UINT32:
        case GGUFValType::INT32:
        case GGUFValType::FLOAT32: return 4;
        case GGUFValType::UINT64:
        case GGUFValType::INT64:
        case GGUFValType::FLOAT64: return 8;
        default:                   return 0;
    }
}

bool read_scalar(std::ifstream& f, GGUFValType vt, GGUFValue& out) {
    out.type = vt;
    switch (vt) {
        case GGUFValType::UINT8:   { uint8_t  x; if (!read_pod(f, x)) return false; out.u64 = x; out.i64 = x; out.f64 = x; return true; }
        case GGUFValType::INT8:    { int8_t   x; if (!read_pod(f, x)) return false; out.i64 = x; out.u64 = static_cast<uint64_t>(x); out.f64 = x; return true; }
        case GGUFValType::UINT16:  { uint16_t x; if (!read_pod(f, x)) return false; out.u64 = x; out.i64 = x; out.f64 = x; return true; }
        case GGUFValType::INT16:   { int16_t  x; if (!read_pod(f, x)) return false; out.i64 = x; out.u64 = static_cast<uint64_t>(x); out.f64 = x; return true; }
        case GGUFValType::UINT32:  { uint32_t x; if (!read_pod(f, x)) return false; out.u64 = x; out.i64 = x; out.f64 = x; return true; }
        case GGUFValType::INT32:   { int32_t  x; if (!read_pod(f, x)) return false; out.i64 = x; out.u64 = static_cast<uint64_t>(x); out.f64 = x; return true; }
        case GGUFValType::UINT64:  { uint64_t x; if (!read_pod(f, x)) return false; out.u64 = x; out.i64 = static_cast<int64_t>(x); out.f64 = static_cast<double>(x); return true; }
        case GGUFValType::INT64:   { int64_t  x; if (!read_pod(f, x)) return false; out.i64 = x; out.u64 = static_cast<uint64_t>(x); out.f64 = static_cast<double>(x); return true; }
        case GGUFValType::FLOAT32: { float    x; if (!read_pod(f, x)) return false; out.f64 = x; return true; }
        case GGUFValType::FLOAT64: { double   x; if (!read_pod(f, x)) return false; out.f64 = x; return true; }
        case GGUFValType::BOOL:    { uint8_t  x; if (!read_pod(f, x)) return false; out.b = (x != 0); out.u64 = out.b ? 1 : 0; out.i64 = out.b ? 1 : 0; return true; }
        case GGUFValType::STRING:  { return read_gguf_str(f, out.str); }
        default: return false;
    }
}

bool skip_value(std::ifstream& f, GGUFValType vt) {
    const size_t fs = fixed_elem_size(vt);
    if (fs > 0) {
        f.seekg(static_cast<std::streamoff>(fs), std::ios::cur);
        return static_cast<bool>(f);
    }
    if (vt == GGUFValType::STRING) {
        uint64_t len = 0;
        if (!read_pod(f, len)) return false;
        f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        return static_cast<bool>(f);
    }
    if (vt == GGUFValType::ARRAY) {
        uint32_t at = 0;
        uint64_t al = 0;
        if (!read_pod(f, at) || !read_pod(f, al)) return false;
        const auto et = static_cast<GGUFValType>(at);
        const size_t efs = fixed_elem_size(et);
        if (efs > 0) {
            f.seekg(static_cast<std::streamoff>(al * efs), std::ios::cur);
            return static_cast<bool>(f);
        }
        for (uint64_t i = 0; i < al; ++i) {
            if (!skip_value(f, et)) return false;
        }
        return true;
    }
    return false;
}

bool read_value(std::ifstream& f, GGUFValType vt, const std::string& key,
                bool load_vocab_arrays, GGUFValue& out) {
    if (vt != GGUFValType::ARRAY) {
        return read_scalar(f, vt, out);
    }
    out.type = GGUFValType::ARRAY;
    uint32_t at = 0;
    uint64_t al = 0;
    if (!read_pod(f, at) || !read_pod(f, al)) return false;
    out.arr_type = static_cast<GGUFValType>(at);

    const bool skip_large = (!load_vocab_arrays) &&
        (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
         key == "tokenizer.ggml.token_type" || key == "tokenizer.ggml.scores");
    if (skip_large) {
        const size_t efs = fixed_elem_size(out.arr_type);
        if (efs > 0) {
            f.seekg(static_cast<std::streamoff>(al * efs), std::ios::cur);
            return static_cast<bool>(f);
        }
        for (uint64_t i = 0; i < al; ++i) {
            if (!skip_value(f, out.arr_type)) return false;
        }
        return true;
    }

    switch (out.arr_type) {
        case GGUFValType::UINT8:
        case GGUFValType::UINT16:
        case GGUFValType::UINT32:
        case GGUFValType::UINT64:
            out.arr_u64.resize(static_cast<size_t>(al));
            for (uint64_t i = 0; i < al; ++i) {
                GGUFValue elem;
                if (!read_scalar(f, out.arr_type, elem)) return false;
                out.arr_u64[static_cast<size_t>(i)] = elem.u64;
            }
            return true;
        case GGUFValType::INT8:
        case GGUFValType::INT16:
        case GGUFValType::INT32:
        case GGUFValType::INT64:
            out.arr_i64.resize(static_cast<size_t>(al));
            for (uint64_t i = 0; i < al; ++i) {
                GGUFValue elem;
                if (!read_scalar(f, out.arr_type, elem)) return false;
                out.arr_i64[static_cast<size_t>(i)] = elem.i64;
            }
            return true;
        case GGUFValType::FLOAT32:
        case GGUFValType::FLOAT64:
            out.arr_f64.resize(static_cast<size_t>(al));
            for (uint64_t i = 0; i < al; ++i) {
                GGUFValue elem;
                if (!read_scalar(f, out.arr_type, elem)) return false;
                out.arr_f64[static_cast<size_t>(i)] = elem.f64;
            }
            return true;
        case GGUFValType::BOOL:
            out.arr_bool.resize(static_cast<size_t>(al));
            for (uint64_t i = 0; i < al; ++i) {
                uint8_t x = 0;
                if (!read_pod(f, x)) return false;
                out.arr_bool[static_cast<size_t>(i)] = x ? 1 : 0;
            }
            return true;
        case GGUFValType::STRING:
            out.arr_str.resize(static_cast<size_t>(al));
            for (uint64_t i = 0; i < al; ++i) {
                if (!read_gguf_str(f, out.arr_str[static_cast<size_t>(i)])) return false;
            }
            return true;
        default:
            return false;
    }
}

// Pure FIPS 180-4 SHA-256 implementation
struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buflen = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void init() noexcept {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u; state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu; state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0; buflen = 0;
    }

    void transform(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4*i]) << 24) | (uint32_t(block[4*i+1]) << 16) |
                   (uint32_t(block[4*i+2]) << 8) | uint32_t(block[4*i+3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        bitlen += buflen * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        static constexpr char HEX[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = HEX[(state[i] >> ((7 - j) * 4)) & 0xFu];
            }
        }
        return out;
    }
};

} // namespace

bool parse_gguf_header(const std::string& path, int shard_idx, GGUFFile& out,
                       std::string& err, bool load_vocab_arrays) {
    out = GGUFFile{};
    out.path = path;

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "Failed to open GGUF file: " + path;
        return false;
    }
    const auto fsize = f.tellg();
    if (fsize < 24) {
        err = "GGUF file too small: " + path;
        return false;
    }
    out.file_size = static_cast<uint64_t>(fsize);
    f.seekg(0, std::ios::beg);

    char magic[4] = {};
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "Bad GGUF magic in: " + path;
        return false;
    }
    if (!read_pod(f, out.version) || !read_pod(f, out.tensor_count) || !read_pod(f, out.kv_count)) {
        err = "Failed reading GGUF header counts in: " + path;
        return false;
    }
    if (out.version < 2 || out.version > 3) {
        err = "Unsupported GGUF version " + std::to_string(out.version);
        return false;
    }

    out.kvs.reserve(static_cast<size_t>(out.kv_count));
    for (uint64_t i = 0; i < out.kv_count; ++i) {
        std::string key;
        uint32_t vtype_u = 0;
        if (!read_gguf_str(f, key) || !read_pod(f, vtype_u)) {
            err = "Failed reading KV entry " + std::to_string(i);
            return false;
        }
        GGUFValue val;
        if (!read_value(f, static_cast<GGUFValType>(vtype_u), key, load_vocab_arrays, val)) {
            err = "Failed reading KV value for key: " + key;
            return false;
        }
        out.kvs.emplace(std::move(key), std::move(val));
    }

    if (const auto* al = out.find_kv("general.alignment")) {
        if (al->u64 > 0) out.alignment = al->u64;
    }

    out.tensors.resize(static_cast<size_t>(out.tensor_count));
    out.tensor_index.reserve(static_cast<size_t>(out.tensor_count));
    for (uint64_t i = 0; i < out.tensor_count; ++i) {
        TensorDesc td;
        td.shard_idx = shard_idx;
        if (!read_gguf_str(f, td.name) || !read_pod(f, td.n_dims)) {
            err = "Failed reading tensor header " + std::to_string(i);
            return false;
        }
        if (td.n_dims == 0 || td.n_dims > 4) {
            err = "Invalid tensor ndims " + std::to_string(td.n_dims) + " for " + td.name;
            return false;
        }
        for (uint32_t d = 0; d < td.n_dims; ++d) {
            uint64_t dim_u = 0;
            if (!read_pod(f, dim_u)) {
                err = "Failed reading tensor dims for " + td.name;
                return false;
            }
            td.ne[d] = static_cast<int64_t>(dim_u);
        }
        uint32_t ttype_u = 0;
        if (!read_pod(f, ttype_u) || !read_pod(f, td.rel_offset)) {
            err = "Failed reading tensor type/offset for " + td.name;
            return false;
        }
        td.type = static_cast<GGMLType>(ttype_u);
        const auto tr = ggml_type_traits(td.type);
        if (tr.type_size == 0) {
            err = "Unsupported GGML type id " + std::to_string(ttype_u) + " on " + td.name;
            return false;
        }
        const int64_t ne = td.nelements();
        if (ne % tr.block_size != 0) {
            err = "Tensor nelements not divisible by block_size on " + td.name;
            return false;
        }
        td.nbytes = static_cast<uint64_t>(ne / tr.block_size) * tr.type_size;
        out.tensor_index[td.name] = static_cast<size_t>(i);
        out.tensors[static_cast<size_t>(i)] = std::move(td);
    }

    out.header_end = static_cast<uint64_t>(f.tellg());
    out.data_offset = ((out.header_end + out.alignment - 1) / out.alignment) * out.alignment;

    for (auto& td : out.tensors) {
        td.abs_offset = out.data_offset + td.rel_offset;
        if (td.abs_offset + td.nbytes > out.file_size) {
            err = "Tensor " + td.name + " extends past EOF";
            return false;
        }
    }
    return true;
}

bool populate_qwen4_config(const GGUFFile& main_gguf, Qwen4Config& cfg, std::string& err) {
    auto req_u32 = [&](const char* k, uint32_t& dst) -> bool {
        const auto* v = main_gguf.find_kv(k);
        if (!v) { err = std::string("Missing required GGUF KV: ") + k; return false; }
        dst = static_cast<uint32_t>(v->u64);
        return true;
    };
    auto opt_u32 = [&](const char* k, uint32_t& dst) {
        if (const auto* v = main_gguf.find_kv(k)) dst = static_cast<uint32_t>(v->u64);
    };
    auto opt_i32 = [&](const char* k, int32_t& dst) {
        if (const auto* v = main_gguf.find_kv(k)) dst = static_cast<int32_t>(v->i64);
    };

    if (const auto* a = main_gguf.find_kv("general.architecture")) {
        cfg.arch = a->str;
    }
    if (cfg.arch != "qwen4exp") {
        err = "Expected general.architecture == qwen4exp, got: " + cfg.arch;
        return false;
    }

    if (!req_u32("qwen4exp.block_count", cfg.block_count)) return false;
    opt_u32("qwen4exp.nextn_predict_layers", cfg.nextn_predict_layers);
    if (!req_u32("qwen4exp.context_length", cfg.context_length)) return false;
    if (!req_u32("qwen4exp.embedding_length", cfg.n_embd)) return false;
    if (!req_u32("qwen4exp.attention.head_count", cfg.n_head)) return false;
    if (!req_u32("qwen4exp.attention.head_count_kv", cfg.n_head_kv)) return false;
    if (!req_u32("qwen4exp.attention.key_length", cfg.head_dim)) return false;
    if (!req_u32("qwen4exp.rope.dimension_count", cfg.rope_n_rot)) return false;
    if (!req_u32("qwen4exp.expert_count", cfg.n_expert)) return false;
    if (!req_u32("qwen4exp.expert_used_count", cfg.n_expert_used)) return false;
    if (!req_u32("qwen4exp.expert_feed_forward_length", cfg.n_ff_exp)) return false;
    if (!req_u32("qwen4exp.expert_shared_feed_forward_length", cfg.n_ff_shexp)) return false;
    if (!req_u32("qwen4exp.ssm.conv_kernel", cfg.ssm_conv_kernel)) return false;
    if (!req_u32("qwen4exp.ssm.state_size", cfg.ssm_d_state)) return false;
    if (!req_u32("qwen4exp.ssm.group_count", cfg.ssm_n_group)) return false;
    if (!req_u32("qwen4exp.ssm.time_step_rank", cfg.ssm_dt_rank)) return false;
    if (!req_u32("qwen4exp.ssm.inner_size", cfg.ssm_d_inner)) return false;
    if (!req_u32("qwen4exp.hyper_connection.count", cfg.hc_count)) return false;
    if (!req_u32("qwen4exp.hyper_connection.low_rank", cfg.hc_low_rank)) return false;
    if (!req_u32("qwen4exp.attention.indexer.head_count", cfg.indexer_n_head)) return false;
    if (!req_u32("qwen4exp.attention.indexer.key_length", cfg.indexer_head_dim)) return false;
    if (!req_u32("qwen4exp.attention.indexer.top_k", cfg.indexer_top_k)) return false;

    if (const auto* eps = main_gguf.find_kv("qwen4exp.attention.layer_norm_rms_epsilon")) {
        cfg.rms_norm_eps = eps->as_f32();
    }
    if (const auto* fb = main_gguf.find_kv("qwen4exp.rope.freq_base")) {
        cfg.rope_freq_base = fb->as_f32();
    }
    if (const auto* rs = main_gguf.find_kv("qwen4exp.rope.dimension_sections")) {
        for (size_t i = 0; i < 4 && i < rs->arr_i64.size(); ++i) {
            cfg.rope_sections[i] = static_cast<int32_t>(rs->arr_i64[i]);
        }
        for (size_t i = 0; i < 4 && i < rs->arr_u64.size(); ++i) {
            cfg.rope_sections[i] = static_cast<int32_t>(rs->arr_u64[i]);
        }
    }

    if (const auto* te = main_gguf.find_tensor("token_embd.weight")) {
        cfg.n_vocab = static_cast<uint32_t>(te->ne[1]);
    }

    // Layer recurrence & compress ratios
    cfg.is_recurrent.assign(cfg.block_count, 0);
    if (const auto* rl = main_gguf.find_kv("qwen4exp.attention.recurrent_layers")) {
        for (size_t i = 0; i < cfg.block_count && i < rl->arr_bool.size(); ++i) {
            cfg.is_recurrent[i] = rl->arr_bool[i];
        }
    } else {
        uint32_t interval = 4;
        opt_u32("qwen4exp.full_attention_interval", interval);
        for (uint32_t i = 0; i < cfg.n_layer(); ++i) {
            cfg.is_recurrent[i] = ((i + 1) % interval != 0) ? 1 : 0;
        }
    }

    cfg.compress_ratios.assign(cfg.block_count, 0);
    if (const auto* cr = main_gguf.find_kv("qwen4exp.attention.compress_ratios")) {
        for (size_t i = 0; i < cfg.block_count; ++i) {
            uint32_t r = 0;
            if (i < cr->arr_u64.size()) r = static_cast<uint32_t>(cr->arr_u64[i]);
            else if (i < cr->arr_i64.size()) r = static_cast<uint32_t>(cr->arr_i64[i]);
            cfg.compress_ratios[i] = r;
            if (r > 0) cfg.indexer_kpool = r;
        }
    }

    // PLE (40.96 GB BF16 N-gram)
    if (const auto* pl = main_gguf.find_kv("qwen4exp.ple.layers")) {
        size_t n_ple = std::max(pl->arr_u64.size(), pl->arr_i64.size());
        if (n_ple > 0) {
            cfg.has_ple = true;
            cfg.ple_layer = !pl->arr_u64.empty() ? static_cast<int32_t>(pl->arr_u64[0])
                                                 : static_cast<int32_t>(pl->arr_i64[0]);
            if (!req_u32("qwen4exp.ple.ngram_size", cfg.ple_ngram_size)) return false;
            if (!req_u32("qwen4exp.ple.heads_per_ngram", cfg.ple_heads_per_ngram)) return false;
            if (!req_u32("qwen4exp.ple.conv_kernel", cfg.ple_conv_kernel)) return false;
            if (!req_u32("qwen4exp.embedding_length_per_layer_input", cfg.ple_head_dim)) return false;
            opt_i32("qwen4exp.ple.eos_token_id", cfg.ple_eos_token_id);
            opt_i32("qwen4exp.ple.image_token_id", cfg.ple_image_token_id);
            cfg.ple_n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram;

            const auto* mul = main_gguf.find_kv("qwen4exp.ple.layer_multipliers");
            const auto* off = main_gguf.find_kv("qwen4exp.ple.head_offsets");
            const auto* voc = main_gguf.find_kv("qwen4exp.ple.head_vocab_sizes");
            if (!mul || !off || !voc) {
                err = "Missing PLE hash constant arrays in GGUF";
                return false;
            }
            cfg.ple_multipliers.clear();
            for (auto x : mul->arr_u64) cfg.ple_multipliers.push_back(x);
            if (cfg.ple_multipliers.empty()) {
                for (auto x : mul->arr_i64) cfg.ple_multipliers.push_back(static_cast<uint64_t>(x));
            }
            cfg.ple_head_offsets.clear();
            for (auto x : off->arr_u64) cfg.ple_head_offsets.push_back(static_cast<uint32_t>(x));
            if (cfg.ple_head_offsets.empty()) {
                for (auto x : off->arr_i64) cfg.ple_head_offsets.push_back(static_cast<uint32_t>(x));
            }
            cfg.ple_head_vocab_sizes.clear();
            for (auto x : voc->arr_u64) cfg.ple_head_vocab_sizes.push_back(static_cast<uint32_t>(x));
            if (cfg.ple_head_vocab_sizes.empty()) {
                for (auto x : voc->arr_i64) cfg.ple_head_vocab_sizes.push_back(static_cast<uint32_t>(x));
            }
            if (cfg.ple_multipliers.size() < cfg.ple_ngram_size ||
                cfg.ple_head_offsets.size() < cfg.ple_n_heads ||
                cfg.ple_head_vocab_sizes.size() < cfg.ple_n_heads) {
                err = "PLE hash constant arrays shorter than required";
                return false;
            }
        }
    }

    opt_i32("tokenizer.ggml.eos_token_id", cfg.eos_token_id);
    opt_i32("tokenizer.ggml.padding_token_id", cfg.pad_token_id);
    if (const auto* ab = main_gguf.find_kv("tokenizer.ggml.add_bos_token")) cfg.add_bos_token = ab->b;
    if (const auto* ae = main_gguf.find_kv("tokenizer.ggml.add_eos_token")) cfg.add_eos_token = ae->b;

    return true;
}

std::string sha256_bytes(const uint8_t* data, size_t len) {
    Sha256Ctx ctx;
    ctx.init();
    ctx.update(data, len);
    return ctx.final_hex();
}

bool sha256_file_header(const std::string& path, size_t max_bytes, std::string& hex_out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Failed to open for sha256: " + path;
        return false;
    }
    Sha256Ctx ctx;
    ctx.init();
    std::vector<uint8_t> buf(1 << 20);
    size_t remaining = max_bytes;
    while (remaining > 0 && f) {
        const size_t want = std::min(buf.size(), remaining);
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(want));
        const size_t got = static_cast<size_t>(f.gcount());
        if (got == 0) break;
        ctx.update(buf.data(), got);
        remaining -= got;
    }
    hex_out = ctx.final_hex();
    return true;
}

bool read_tensor_bytes(const std::string& path, const TensorDesc& td, void* dst, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Failed to open shard for tensor read: " + path;
        return false;
    }
    f.seekg(static_cast<std::streamoff>(td.abs_offset), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(td.nbytes))) {
        err = "Short read on tensor " + td.name;
        return false;
    }
    return true;
}

} // namespace qwen4
