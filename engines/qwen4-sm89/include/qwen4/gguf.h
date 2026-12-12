#pragma once
// Zero-dependency GGUF v2/v3 binary header parser (multi-shard + PLE N-gram shard)
// and streaming SHA-256 provenance verifier.

#include "types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace qwen4 {

enum class GGUFValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFValue {
    GGUFValType type = GGUFValType::UINT32;
    uint64_t    u64  = 0;
    int64_t     i64  = 0;
    double      f64  = 0.0;
    bool        b    = false;
    std::string str;

    // Arrays (only one populated matching elem_type)
    GGUFValType           arr_type = GGUFValType::UINT32;
    std::vector<uint64_t> arr_u64;
    std::vector<int64_t>  arr_i64;
    std::vector<double>   arr_f64;
    std::vector<uint8_t>  arr_bool;
    std::vector<std::string> arr_str;

    uint64_t as_u64() const noexcept { return u64; }
    int64_t  as_i64() const noexcept { return i64; }
    float    as_f32() const noexcept { return static_cast<float>(f64); }
};

struct GGUFFile {
    std::string path;
    uint64_t    file_size   = 0;
    uint32_t    version     = 0;
    uint64_t    tensor_count = 0;
    uint64_t    kv_count    = 0;
    uint64_t    alignment   = 32;
    uint64_t    header_end  = 0;
    uint64_t    data_offset = 0;

    std::unordered_map<std::string, GGUFValue> kvs;
    std::vector<TensorDesc>                    tensors;
    std::unordered_map<std::string, size_t>    tensor_index;

    const GGUFValue* find_kv(const std::string& key) const noexcept {
        auto it = kvs.find(key);
        return it == kvs.end() ? nullptr : &it->second;
    }

    const TensorDesc* find_tensor(const std::string& name) const noexcept {
        auto it = tensor_index.find(name);
        return it == tensor_index.end() ? nullptr : &tensors[it->second];
    }
};

// Parse GGUF v2/v3 header only (never loads tensor payloads into RAM).
// If load_vocab_arrays == false, skips large tokenizer.ggml.{tokens,merges,token_type} arrays for fast metadata/unit checks.
bool parse_gguf_header(const std::string& path, int shard_idx, GGUFFile& out,
                       std::string& err, bool load_vocab_arrays = true);

// Populate Qwen4Config strictly from parsed Shard-1 GGUF KVs and verify invariants.
bool populate_qwen4_config(const GGUFFile& main_gguf, Qwen4Config& cfg, std::string& err);

// Pure C++20 SHA-256 (FIPS 180-4) for Gate 0 asset provenance checks.
std::string sha256_bytes(const uint8_t* data, size_t len);
bool sha256_file_header(const std::string& path, size_t max_bytes, std::string& hex_out, std::string& err);

// Bounded read of exact tensor bytes from a GGUF file (using standard binary I/O; never OS-mmaps 40.96 GB PLE).
bool read_tensor_bytes(const std::string& path, const TensorDesc& td, void* dst, std::string& err);

} // namespace qwen4
