#pragma once
// Zero-dependency Qwen4 byte-level BPE tokenizer matching llama.cpp (pre=qwen4 / QWEN35 + ignore_merges=true).
// Distinguishes special/control tokens (including ple.eos_token_id=248044 vs chat eos=248046).

#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

class Qwen4Tokenizer {
public:
    bool load_from_gguf(const GGUFFile& gguf, std::string& err);

    // Build small synthetic tokenizer for offline unit testing
    void load_synthetic(const std::vector<std::string>& vocab,
                        const std::vector<std::string>& merges,
                        const std::vector<int32_t>& token_types,
                        bool ignore_merges = true);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string          decode(const std::vector<int32_t>& tokens, bool skip_special = false) const;
    std::string          token_to_piece(int32_t id, bool special = true) const;

    size_t vocab_size() const noexcept { return id_to_token_.size(); }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }

    // Exposed for unit tests: GPT-2 byte <-> unicode piece encoding & QWEN35 pre-tokenizer split
    static std::string bytes_to_gpt2_unicode(const std::string& raw);
    static std::string gpt2_unicode_to_bytes(const std::string& encoded);
    static std::vector<std::string> pretokenize_qwen35(const std::string& text);

private:
    void bpe_encode_word(const std::string& word_utf8, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_token_;
    std::vector<int32_t>     token_type_; // 1=NORMAL, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_; // key: "a\x01b" -> rank
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    bool    ignore_merges_ = true; // qwen4 sets ignore_merges=true (llama-vocab.cpp:2588)
    int32_t eos_id_        = 248046;
    int32_t pad_id_        = 248044;
};

} // namespace qwen4
