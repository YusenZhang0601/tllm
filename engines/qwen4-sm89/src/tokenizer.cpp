#include "qwen4/tokenizer.h"

#include <algorithm>
#include <array>
#include <limits>
#include <queue>

namespace qwen4 {

namespace {

// UTF-8 decode single codepoint, returning byte length (>=1).
inline size_t utf8_decode(const char* s, size_t len, uint32_t& cp) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[0]);
    if (b0 < 0x80u) { cp = b0; return 1; }
    if ((b0 & 0xE0u) == 0xC0u && len >= 2) {
        cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[1]) & 0x3Fu);
        return 2;
    }
    if ((b0 & 0xF0u) == 0xE0u && len >= 3) {
        cp = ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[1]) & 0x3Fu) << 6) |
             (static_cast<uint8_t>(s[2]) & 0x3Fu);
        return 3;
    }
    if ((b0 & 0xF8u) == 0xF0u && len >= 4) {
        cp = ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[1]) & 0x3Fu) << 12) |
             ((static_cast<uint8_t>(s[2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[3]) & 0x3Fu);
        return 4;
    }
    cp = b0;
    return 1;
}

inline void utf8_append(uint32_t cp, std::string& out) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Standard GPT-2 byte-to-Unicode bijection table
struct Gpt2ByteMap {
    std::array<std::string, 256> b2u;
    std::unordered_map<uint32_t, uint8_t> u2b;

    Gpt2ByteMap() {
        std::array<bool, 256> direct{};
        for (int c = '!'; c <= '~'; ++c) direct[c] = true;
        for (int c = 0xA1; c <= 0xAC; ++c) direct[c] = true;
        for (int c = 0xAE; c <= 0xFF; ++c) direct[c] = true;
        uint32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : next_cp++;
            utf8_append(cp, b2u[b]);
            u2b[cp] = static_cast<uint8_t>(b);
        }
    }
};

const Gpt2ByteMap& gpt2_map() {
    static const Gpt2ByteMap m;
    return m;
}

// Unicode general category helpers covering ASCII, Latin, Greek, Cyrillic, CJK, Kana, Hangul, Arabic, Devanagari
inline bool is_unicode_whitespace(uint32_t cp) noexcept {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
           cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

inline bool is_unicode_number(uint32_t cp) noexcept {
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true; // fullwidth digits
    if (cp >= 0x0660u && cp <= 0x0669u) return true; // Arabic-Indic
    if (cp >= 0x00B2u && cp <= 0x00B3u) return true;
    if (cp == 0x00B9u || (cp >= 0x00BCu && cp <= 0x00BEu)) return true;
    return false;
}

inline bool is_unicode_mark(uint32_t cp) noexcept {
    return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

inline bool is_unicode_letter(uint32_t cp) noexcept {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    // Latin Extended, IPA, Greek, Cyrillic, Armenian, Hebrew, Arabic, Devanagari
    if ((cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) ||
        (cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x0531u && cp <= 0x0587u) ||
        (cp >= 0x05D0u && cp <= 0x06FFu && !is_unicode_number(cp)) ||
        (cp >= 0x0900u && cp <= 0x0DFFu) ||
        (cp >= 0x1E00u && cp <= 0x1FFFu)) return true;
    // Hiragana, Katakana, Bopomofo, Hangul, CJK Unified Ideographs + Extensions
    if ((cp >= 0x3041u && cp <= 0x3096u) ||
        (cp >= 0x30A1u && cp <= 0x30FAu) ||
        (cp >= 0x3105u && cp <= 0x312Fu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFF21u && cp <= 0xFF3Au) ||
        (cp >= 0xFF41u && cp <= 0xFF5Au) ||
        (cp >= 0x20000u && cp <= 0x2FA1Fu)) return true;
    return false;
}

} // namespace

std::string Qwen4Tokenizer::bytes_to_gpt2_unicode(const std::string& raw) {
    const auto& bm = gpt2_map();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out += bm.b2u[c];
    }
    return out;
}

std::string Qwen4Tokenizer::gpt2_unicode_to_bytes(const std::string& encoded) {
    const auto& bm = gpt2_map();
    std::string out;
    out.reserve(encoded.size());
    size_t i = 0;
    while (i < encoded.size()) {
        uint32_t cp = 0;
        const size_t n = utf8_decode(encoded.data() + i, encoded.size() - i, cp);
        auto it = bm.u2b.find(cp);
        if (it != bm.u2b.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(encoded.data() + i, n);
        }
        i += n;
    }
    return out;
}

// Exact procedural matcher for QWEN35/QWEN4 regex (llama-vocab.cpp:414):
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
// |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// |\p{N}
// | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// |\s*[\r\n]+
// |\s+(?!\S)
// |\s+
std::vector<std::string> Qwen4Tokenizer::pretokenize_qwen35(const std::string& text) {
    struct CpSpan { uint32_t cp; size_t pos; size_t len; };
    std::vector<CpSpan> cps;
    cps.reserve(text.size());
    for (size_t i = 0; i < text.size(); ) {
        uint32_t cp = 0;
        const size_t l = utf8_decode(text.data() + i, text.size() - i, cp);
        cps.push_back({cp, i, l});
        i += l;
    }

    std::vector<std::string> pieces;
    const size_t N = cps.size();
    size_t i = 0;
    auto eq_ci = [](uint32_t cp, char c) noexcept {
        return cp == static_cast<uint32_t>(c) || cp == static_cast<uint32_t>(c - 'a' + 'A');
    };

    while (i < N) {
        const size_t start_byte = cps[i].pos;
        size_t j = i;

        // Branch 1: English contractions 's|'t|'re|'ve|'m|'ll|'d
        if (cps[i].cp == '\'' && i + 1 < N) {
            const uint32_t c1 = cps[i + 1].cp;
            if (eq_ci(c1, 's') || eq_ci(c1, 't') || eq_ci(c1, 'm') || eq_ci(c1, 'd')) {
                j = i + 2;
            } else if (i + 2 < N) {
                const uint32_t c2 = cps[i + 2].cp;
                if ((eq_ci(c1, 'r') && eq_ci(c2, 'e')) ||
                    (eq_ci(c1, 'v') && eq_ci(c2, 'e')) ||
                    (eq_ci(c1, 'l') && eq_ci(c2, 'l'))) {
                    j = i + 3;
                }
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (j == i) {
            const uint32_t c0 = cps[i].cp;
            if (is_unicode_letter(c0) || is_unicode_mark(c0)) {
                j = i + 1;
                while (j < N && (is_unicode_letter(cps[j].cp) || is_unicode_mark(cps[j].cp))) ++j;
            } else if (c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) && i + 1 < N &&
                       (is_unicode_letter(cps[i + 1].cp) || is_unicode_mark(cps[i + 1].cp))) {
                j = i + 2;
                while (j < N && (is_unicode_letter(cps[j].cp) || is_unicode_mark(cps[j].cp))) ++j;
            }
        }

        // Branch 3: \p{N} (single digit!)
        if (j == i && is_unicode_number(cps[i].cp)) {
            j = i + 1;
        }

        // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (j == i) {
            auto is_sym = [](uint32_t cp) noexcept {
                return !is_unicode_whitespace(cp) && !is_unicode_letter(cp) &&
                       !is_unicode_mark(cp) && !is_unicode_number(cp);
            };
            size_t k = i;
            if (cps[k].cp == ' ' && k + 1 < N && is_sym(cps[k + 1].cp)) ++k;
            if (k < N && is_sym(cps[k].cp)) {
                j = k + 1;
                while (j < N && is_sym(cps[j].cp)) ++j;
                while (j < N && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
            }
        }

        // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (j == i && is_unicode_whitespace(cps[i].cp)) {
            size_t k = i;
            size_t last_nl = N;
            while (k < N && is_unicode_whitespace(cps[k].cp)) {
                if (cps[k].cp == '\r' || cps[k].cp == '\n') last_nl = k;
                ++k;
            }
            if (last_nl != N) {
                j = last_nl + 1; // \s*[\r\n]+
            } else if (k < N && k - i > 1) {
                j = k - 1; // \s+(?!\S): leave last space for next word
            } else {
                j = k; // \s+
            }
        }

        if (j == i) j = i + 1; // fallback safety
        const size_t end_byte = (j < N) ? cps[j].pos : text.size();
        pieces.emplace_back(text.data() + start_byte, end_byte - start_byte);
        i = j;
    }
    return pieces;
}

bool Qwen4Tokenizer::load_from_gguf(const GGUFFile& gguf, std::string& err) {
    const auto* kv_toks = gguf.find_kv("tokenizer.ggml.tokens");
    if (!kv_toks || kv_toks->arr_str.empty()) {
        err = "Missing tokenizer.ggml.tokens in GGUF";
        return false;
    }
    id_to_token_ = kv_toks->arr_str;
    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size() * 2);
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        token_to_id_.emplace(id_to_token_[i], static_cast<int32_t>(i));
    }

    token_type_.assign(id_to_token_.size(), 1);
    if (const auto* kv_tt = gguf.find_kv("tokenizer.ggml.token_type")) {
        for (size_t i = 0; i < token_type_.size() && i < kv_tt->arr_i64.size(); ++i) {
            token_type_[i] = static_cast<int32_t>(kv_tt->arr_i64[i]);
        }
    }

    special_tokens_.clear();
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        if ((token_type_[i] == 3 || token_type_[i] == 4) && !id_to_token_[i].empty()) {
            special_tokens_.emplace_back(id_to_token_[i], static_cast<int32_t>(i));
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    if (const auto* kv_m = gguf.find_kv("tokenizer.ggml.merges")) {
        merge_ranks_.reserve(kv_m->arr_str.size() * 2);
        for (uint32_t rank = 0; rank < kv_m->arr_str.size(); ++rank) {
            const std::string& m = kv_m->arr_str[rank];
            const size_t sp = m.find(' ');
            if (sp != std::string::npos) {
                std::string key;
                key.reserve(m.size());
                key.append(m.data(), sp);
                key.push_back('\x01');
                key.append(m.data() + sp + 1, m.size() - sp - 1);
                merge_ranks_.emplace(std::move(key), rank);
            }
        }
    }

    ignore_merges_ = true;
    if (const auto* pre = gguf.find_kv("tokenizer.ggml.pre")) {
        ignore_merges_ = (pre->str == "qwen4");
    }
    if (const auto* eos = gguf.find_kv("tokenizer.ggml.eos_token_id")) {
        eos_id_ = static_cast<int32_t>(eos->i64);
    }
    if (const auto* pad = gguf.find_kv("tokenizer.ggml.padding_token_id")) {
        pad_id_ = static_cast<int32_t>(pad->i64);
    }
    return true;
}

void Qwen4Tokenizer::load_synthetic(const std::vector<std::string>& vocab,
                                    const std::vector<std::string>& merges,
                                    const std::vector<int32_t>& token_types,
                                    bool ignore_merges) {
    id_to_token_ = vocab;
    token_type_ = token_types;
    ignore_merges_ = ignore_merges;
    token_to_id_.clear();
    special_tokens_.clear();
    for (size_t i = 0; i < vocab.size(); ++i) {
        token_to_id_.emplace(vocab[i], static_cast<int32_t>(i));
        if (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4) && !vocab[i].empty()) {
            special_tokens_.emplace_back(vocab[i], static_cast<int32_t>(i));
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    merge_ranks_.clear();
    for (uint32_t r = 0; r < merges.size(); ++r) {
        const size_t sp = merges[r].find(' ');
        if (sp != std::string::npos) {
            std::string key = merges[r].substr(0, sp) + "\x01" + merges[r].substr(sp + 1);
            merge_ranks_.emplace(std::move(key), r);
        }
    }
}

void Qwen4Tokenizer::bpe_encode_word(const std::string& word_utf8, std::vector<int32_t>& out) const {
    const std::string enc = bytes_to_gpt2_unicode(word_utf8);
    // Qwen4 ignore_merges=true (llama-vocab.cpp:740): direct exact vocab lookup first!
    if (ignore_merges_) {
        auto it = token_to_id_.find(enc);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Split into UTF-8 characters (each GPT-2 encoded byte is 1 codepoint)
    struct Sym {
        int prev = -1;
        int next = -1;
        size_t pos = 0;
        size_t len = 0;
    };
    std::vector<Sym> syms;
    for (size_t off = 0; off < enc.size(); ) {
        uint32_t cp = 0;
        const size_t cl = utf8_decode(enc.data() + off, enc.size() - off, cp);
        const int idx = static_cast<int>(syms.size());
        syms.push_back({idx - 1, -1, off, cl});
        if (idx > 0) syms[idx - 1].next = idx;
        off += cl;
    }

    struct Bigram {
        uint32_t rank;
        int left;
        int right;
        size_t size;
        bool operator>(const Bigram& o) const noexcept {
            return rank != o.rank ? (rank > o.rank) : (left > o.left);
        }
    };
    std::priority_queue<Bigram, std::vector<Bigram>, std::greater<Bigram>> pq;
    std::string key_buf;

    auto try_add = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        key_buf.clear();
        key_buf.append(enc.data() + syms[l].pos, syms[l].len);
        key_buf.push_back('\x01');
        key_buf.append(enc.data() + syms[r].pos, syms[r].len);
        auto it = merge_ranks_.find(key_buf);
        if (it != merge_ranks_.end()) {
            pq.push({it->second, l, r, syms[l].len + syms[r].len});
        }
    };

    for (int i = 0; i + 1 < static_cast<int>(syms.size()); ++i) {
        try_add(i, i + 1);
    }

    while (!pq.empty()) {
        const Bigram bg = pq.top();
        pq.pop();
        auto& L = syms[bg.left];
        auto& R = syms[bg.right];
        if (L.len == 0 || R.len == 0 || L.len + R.len != bg.size || L.next != bg.right) continue;
        L.len += R.len;
        R.len = 0;
        L.next = R.next;
        if (R.next >= 0) syms[R.next].prev = bg.left;
        try_add(L.prev, bg.left);
        try_add(bg.left, L.next);
    }

    for (int cur = 0; cur >= 0 && cur < static_cast<int>(syms.size()); cur = syms[cur].next) {
        if (syms[cur].len == 0) continue;
        std::string piece(enc.data() + syms[cur].pos, syms[cur].len);
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Byte-level fallback
            const std::string raw = gpt2_unicode_to_bytes(piece);
            for (unsigned char b : raw) {
                auto bit = token_to_id_.find(gpt2_map().b2u[b]);
                if (bit != token_to_id_.end()) out.push_back(bit->second);
            }
        }
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    size_t pos = 0;
    while (pos < text.size()) {
        if (parse_special && !special_tokens_.empty()) {
            int32_t matched_id = -1;
            size_t  matched_len = 0;
            for (const auto& [st, sid] : special_tokens_) {
                if (st.size() <= text.size() - pos &&
                    std::memcmp(text.data() + pos, st.data(), st.size()) == 0) {
                    matched_id = sid;
                    matched_len = st.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                out.push_back(matched_id);
                pos += matched_len;
                continue;
            }
        }

        // Find next earliest special token position to bound plain-text chunk
        size_t next_sp = text.size();
        if (parse_special && !special_tokens_.empty()) {
            for (const auto& [st, sid] : special_tokens_) {
                const size_t f = text.find(st, pos);
                if (f != std::string::npos && f < next_sp) next_sp = f;
            }
        }

        const std::string chunk(text.data() + pos, next_sp - pos);
        const auto words = pretokenize_qwen35(chunk);
        for (const auto& w : words) {
            bpe_encode_word(w, out);
        }
        pos = next_sp;
    }
    return out;
}

std::string Qwen4Tokenizer::token_to_piece(int32_t id, bool special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    if (token_type_[static_cast<size_t>(id)] == 3 || token_type_[static_cast<size_t>(id)] == 4) {
        return special ? id_to_token_[static_cast<size_t>(id)] : "";
    }
    return gpt2_unicode_to_bytes(id_to_token_[static_cast<size_t>(id)]);
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& tokens, bool skip_special) const {
    std::string out;
    for (int32_t id : tokens) {
        out += token_to_piece(id, !skip_special);
    }
    return out;
}

} // namespace qwen4
