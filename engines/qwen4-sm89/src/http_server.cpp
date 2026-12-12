#include "qwen4/http_server.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t INVALID_SOCK_VAL = INVALID_SOCKET;
static inline void close_sock(sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t INVALID_SOCK_VAL = -1;
static inline void close_sock(sock_t s) { if (s >= 0) ::close(s); }
#endif

namespace qwen4 {

namespace {

inline double now_ms() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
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

struct JsonParser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > s.size()) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[pos++];
            uint32_t v = 0;
            if (c >= '0' && c <= '9') v = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v = 10u + static_cast<uint32_t>(c - 'a');
            else if (c >= 'A' && c <= 'F') v = 10u + static_cast<uint32_t>(c - 'A');
            else return false;
            out = (out << 4) | v;
        }
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos >= s.size() || s[pos] != '"') { err = "Expected '\"'"; return false; }
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) { err = "Unterminated escape"; return false; }
                char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) { err = "Invalid \\uXXXX escape"; return false; }
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) { err = "Invalid UTF-16 low surrogate"; return false; }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: err = "Unknown escape sequence"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated JSON string";
        return false;
    }

    bool parse_val(JsonVal& out, std::string& err, int depth = 0) {
        if (depth > 64) { err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (pos >= s.size()) { err = "Unexpected EOF in JSON"; return false; }
        char c = s[pos];
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            return parse_string(out.str, err);
        }
        if (c == '{') {
            out.kind = JsonVal::Kind::Object;
            out.obj.clear();
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            while (pos < s.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) return false;
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') { err = "Expected ':' in JSON object"; return false; }
                ++pos;
                JsonVal v;
                if (!parse_val(v, err, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
                err = "Expected ',' or '}' in JSON object";
                return false;
            }
            err = "Unterminated JSON object";
            return false;
        }
        if (c == '[') {
            out.kind = JsonVal::Kind::Array;
            out.arr.clear();
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            while (pos < s.size()) {
                JsonVal v;
                if (!parse_val(v, err, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
                err = "Expected ',' or ']' in JSON array";
                return false;
            }
            err = "Unterminated JSON array";
            return false;
        }
        if (s.compare(pos, 4, "true") == 0)  { out.kind = JsonVal::Kind::Bool; out.b = true;  pos += 4; return true; }
        if (s.compare(pos, 5, "false") == 0) { out.kind = JsonVal::Kind::Bool; out.b = false; pos += 5; return true; }
        if (s.compare(pos, 4, "null") == 0)  { out.kind = JsonVal::Kind::Null; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = s.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start || !std::isfinite(v)) { err = "Invalid JSON number"; return false; }
            out.kind = JsonVal::Kind::Number;
            out.num  = v;
            pos = static_cast<size_t>(endp - s.c_str());
            return true;
        }
        err = std::string("Unexpected JSON token: ") + c;
        return false;
    }
};

static bool send_all(sock_t fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = ::send(fd, data + sent, static_cast<int>(std::min<size_t>(len - sent, 1 << 20)), 0);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool send_http_response(sock_t fd, int status_code, const char* status_text,
                               const char* content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n\r\n";
    const std::string hdr = oss.str();
    return send_all(fd, hdr.data(), hdr.size()) && send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(sock_t fd) {
    static const char kHdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, kHdr, sizeof(kHdr) - 1);
}

static bool recv_http_request(sock_t fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(fd, buf, sizeof(buf), 0);
#else
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > (64ULL << 20)) return false;
    }

    const std::string hdr = raw.substr(0, header_end);
    size_t line_end = hdr.find("\r\n");
    const std::string req_line = hdr.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string ver;
        iss >> method >> path >> ver;
        // Strip query string if present
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path.resize(qpos);
    }

    // Parse Content-Length (case-insensitive)
    size_t content_len = 0;
    size_t cur = (line_end == std::string::npos) ? hdr.size() : (line_end + 2);
    while (cur < hdr.size()) {
        size_t nl = hdr.find("\r\n", cur);
        if (nl == std::string::npos) nl = hdr.size();
        const std::string line = hdr.substr(cur, nl - cur);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            std::transform(k.begin(), k.end(), k.begin(), [](unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });
            if (k == "content-length") {
                content_len = static_cast<size_t>(std::strtoull(line.c_str() + col + 1, nullptr, 10));
            }
        }
        cur = nl + 2;
    }

    if (content_len > (128ULL << 20)) return false;
    body = raw.substr(header_end + 4);
    body.reserve(content_len);
    while (body.size() < content_len) {
        const size_t rem = content_len - body.size();
#ifdef _WIN32
        int n = ::recv(fd, buf, static_cast<int>(std::min<size_t>(rem, sizeof(buf))), 0);
#else
        ssize_t n = ::recv(fd, buf, std::min<size_t>(rem, sizeof(buf)), 0);
#endif
        if (n <= 0) return false;
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_len) body.resize(content_len);
    return true;
}

static bool serialize_completion_probs(const GenerationResult& gr, const Qwen4Tokenizer& tok,
                                       std::string& out_json, std::string& err) {
    std::ostringstream oss;
    oss << std::setprecision(7);
    oss << "[";
    for (size_t i = 0; i < gr.gen_logprobs.size(); ++i) {
        if (i > 0) oss << ",";
        const auto& gl = gr.gen_logprobs[i];
        if (!std::isfinite(gl.target_logp)) {
            err = "GATE_VETO_NONFINITE: non-finite target_logp at generated index " + std::to_string(i);
            return false;
        }
        oss << "{\"id\":" << gl.token_id
            << ",\"token\":\"" << json_escape(tok.token_to_piece(gl.token_id, false)) << "\""
            << ",\"logprob\":" << gl.target_logp
            << ",\"top_logprobs\":[";
        for (size_t j = 0; j < gl.topk.size(); ++j) {
            if (j > 0) oss << ",";
            const auto& e = gl.topk[j];
            if (!std::isfinite(e.logp)) {
                err = "GATE_VETO_NONFINITE: non-finite topk logprob at generated index " + std::to_string(i);
                return false;
            }
            oss << "{\"id\":" << e.id
                << ",\"token\":\"" << json_escape(tok.token_to_piece(e.id, false)) << "\""
                << ",\"logprob\":" << e.logp << "}";
        }
        oss << "]}";
    }
    oss << "]";
    out_json = oss.str();
    return true;
}

static std::string format_qwen4_chat_prompt(const JsonVal& messages) {
    std::string out;
    if (!messages.is_array()) return out;
    for (const auto& m : messages.arr) {
        if (!m.is_object()) continue;
        const std::string role = m.get_str("role", "user");
        const std::string content = m.get_str("content", "");
        out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

} // namespace

bool parse_json(const std::string& input, JsonVal& out, std::string& err) {
    JsonParser p{input, 0};
    if (!p.parse_val(out, err)) return false;
    p.skip_ws();
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string stage_timings_to_json(const StageTimings& st, bool include_llama_compat_fields) {
    const double predicted_total_ms = st.decode_core_ms + st.ngram_io_wait_ms +
                                      st.mtp_draft_ms + st.mtp_verify_rollback_ms +
                                      st.sampling_and_detok_ms;
    const double prompt_tps = (st.prefill_ms > 0.0)
                                  ? (static_cast<double>(st.prompt_tokens) / (st.prefill_ms / 1000.0)) : 0.0;
    // Gate 3.2: predicted_per_second MUST match predicted_n / (predicted_ms / 1000.0) strictly!
    const double predicted_total_tps = (predicted_total_ms > 0.0)
                                           ? (static_cast<double>(st.emitted_tokens) / (predicted_total_ms / 1000.0)) : 0.0;
    const double decode_core_tps = (st.decode_core_ms > 0.0)
                                       ? (static_cast<double>(st.emitted_tokens) / (st.decode_core_ms / 1000.0)) : 0.0;
    const double e2e_tps    = (st.e2e_wall_ms > 0.0)
                                  ? (static_cast<double>(st.emitted_tokens) / (st.e2e_wall_ms / 1000.0)) : 0.0;
    const double accept_rate = (st.drafted_tokens > 0)
                                   ? (static_cast<double>(st.accepted_draft_tokens) / static_cast<double>(st.drafted_tokens)) : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{";
    if (include_llama_compat_fields) {
        oss << "\"prompt_n\":" << st.prompt_tokens
            << ",\"cache_n\":" << st.cached_tokens
            << ",\"predicted_n\":" << st.emitted_tokens
            << ",\"draft_n\":" << st.drafted_tokens
            << ",\"draft_n_accepted\":" << st.accepted_draft_tokens
            << ",\"prompt_ms\":" << st.prefill_ms
            << ",\"predicted_ms\":" << predicted_total_ms
            << ",\"prompt_per_second\":" << prompt_tps
            << ",\"predicted_per_second\":" << predicted_total_tps << ",";
    }
    oss << "\"e2e_wall_ms\":" << st.e2e_wall_ms
        << ",\"ttft_ms\":" << st.ttft_ms
        << ",\"tokenize_ms\":" << st.tokenize_ms
        << ",\"prefill_ms\":" << st.prefill_ms
        << ",\"decode_core_ms\":" << st.decode_core_ms
        << ",\"decode_core_tok_s\":" << decode_core_tps
        << ",\"decode_win_ms\":" << st.win_ms()
        << ",\"e2e_decode_tok_s\":" << e2e_tps
        << ",\"ngram_io_wait_ms\":" << st.ngram_io_wait_ms
        << ",\"ngram_total_io_ms\":" << st.ngram_total_io_ms
        << ",\"mtp_draft_ms\":" << st.mtp_draft_ms
        << ",\"mtp_verify_rollback_ms\":" << st.mtp_verify_rollback_ms
        << ",\"mtp_accept_rate\":" << accept_rate
        << ",\"sampling_and_detok_ms\":" << st.sampling_and_detok_ms
        << ",\"disjoint_sum_ms\":" << st.disjoint_sum_ms()
        << ",\"closure_err_pct\":" << st.closure_err_pct()
        << ",\"per_family_ms\":{"
        << "\"hc\":" << st.t_hc_ms
        << ",\"gdn\":" << st.t_gdn_ms
        << ",\"qsa_indexer\":" << st.t_qsa_indexer_ms
        << ",\"qsa_attn\":" << st.t_qsa_attn_ms
        << ",\"ple_compute\":" << st.t_ple_compute_ms
        << ",\"moe_router\":" << st.t_moe_router_ms
        << ",\"moe_gpu_exp\":" << st.t_moe_gpu_exp_ms
        << ",\"moe_cpu_exp\":" << st.t_moe_cpu_exp_ms
        << ",\"moe_shared\":" << st.t_moe_shared_ms
        << ",\"lm_head\":" << st.t_lm_head_ms
        << "},\"ngram\":{"
        << "\"lookups\":" << st.ngram_lookups
        << ",\"cache_hits\":" << st.ngram_cache_hits
        << ",\"nvme_reads\":" << st.ngram_nvme_reads
        << ",\"nvme_bytes\":" << st.ngram_nvme_bytes
        << "}}";
    return oss.str();
}

NativeHttpServer::NativeHttpServer(Qwen4Engine& engine, std::string host, int port)
    : engine_(engine), host_(std::move(host)), port_(port) {}

NativeHttpServer::~NativeHttpServer() {
    request_stop();
}

void NativeHttpServer::request_stop() noexcept {
    stop_requested_.store(true, std::memory_order_release);
    const intptr_t s = listen_sock_.exchange(-1, std::memory_order_acq_rel);
    if (s != -1) {
        close_sock(static_cast<sock_t>(s));
    }
}

bool NativeHttpServer::serve_forever(std::string& err) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        err = "WSAStartup failed";
        return false;
    }
#endif

    sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == INVALID_SOCK_VAL) {
        err = "socket() failed";
#ifdef _WIN32
        WSACleanup();
#endif
        return false;
    }

    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port_));
    if (host_.empty() || host_ == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        err = "bind() failed on " + host_ + ":" + std::to_string(port_);
        close_sock(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return false;
    }
    if (::listen(srv, 32) != 0) {
        err = "listen() failed";
        close_sock(srv);
#ifdef _WIN32
        WSACleanup();
#endif
        return false;
    }

    listen_sock_.store(static_cast<intptr_t>(srv), std::memory_order_release);
    const uint32_t max_batch_slots = std::max<uint32_t>(1u, std::min<uint32_t>(engine_.options().max_slots, 2u));

    std::fprintf(stderr, "[qwen4-native] HTTP server listening on http://%s:%d (slots=%u)\n",
                 host_.c_str(), port_, max_batch_slots);
    std::fflush(stderr);

    struct PendingCompletion {
        std::vector<int32_t> prompt_tokens;
        uint32_t             cache_anchor_pos = 0;
        int                  n_predict        = 128;
        float                temp             = 0.0f;
        int                  top_k            = 1;
        float                top_p            = 1.0f;
        uint64_t             seed             = 42;
        int                  n_probs          = 0;
        bool                 cache_p          = false;
        bool                 stream           = false;
        double               tokenize_ms      = 0.0;
        std::atomic<bool>    aborted{false};
        std::function<void(int32_t, const std::string&)> token_cb;

        GenerationResult     gr;
        std::string          gerr;
        bool                 ok   = false;
        bool                 done = false;
        std::mutex           mu;
        std::condition_variable cv;

        bool is_batchable() const noexcept {
            return !cache_p && temp <= 0.0f && n_probs == 0 && !prompt_tokens.empty();
        }
    };

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<PendingCompletion>> pending_q;
    std::atomic<int> active_handlers{0};

    auto handle_client = [&](sock_t cli) {
        struct HandlerGuard {
            std::atomic<int>& cnt;
            sock_t s;
            ~HandlerGuard() { close_sock(s); cnt.fetch_sub(1, std::memory_order_acq_rel); }
        } guard{active_handlers, cli};

        std::string method, path, body;
        if (!recv_http_request(cli, method, path, body)) return;
        const uint64_t req_num = requests_served_.fetch_add(1, std::memory_order_relaxed) + 1u;

        if (method == "OPTIONS") {
            send_http_response(cli, 200, "OK", "text/plain", "");
            return;
        }

        // GET /health (lock-free, never blocked by GPU inference!)
        if (method == "GET" && path == "/health") {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"model\":\"qwen4-35b-a3b\""
                << ",\"ple_loaded\":" << (engine_.ple().is_open() ? "true" : "false")
                << ",\"cuda_ready\":" << (engine_.cuda().is_ready() ? "true" : "false")
                << ",\"gpu_layers\":" << engine_.gpu_layers_loaded()
                << ",\"hot_experts\":" << engine_.hot_experts_loaded()
                << ",\"slots\":" << max_batch_slots
                << ",\"mtp_enabled\":" << (engine_.options().mtp_enabled ? "true" : "false")
                << ",\"prefix_ckpts\":" << engine_.prefix_ckpts_count()
                << ",\"prefix_ckpts_cap\":" << engine_.prefix_ckpts_capacity()
                << ",\"live_tail_pos\":" << engine_.live_tail_pos()
                << ",\"prefix_cache_hits_total\":" << engine_.prefix_cache_hits_total()
                << ",\"prefix_cached_tokens_total\":" << engine_.prefix_cached_tokens_total()
                << "}";
            send_http_response(cli, 200, "OK", "application/json", oss.str());
            return;
        }

        // GET /metrics (lock-free Prometheus surface!)
        if (method == "GET" && path == "/metrics") {
            const auto& ps = engine_.ple().stats();
            std::ostringstream oss;
            oss << "# TYPE qwen4_requests_total counter\n"
                << "qwen4_requests_total " << req_num << "\n"
                << "qwen4_vram_allocated_bytes " << engine_.cuda().vram_allocated_bytes() << "\n"
                << "qwen4_vram_budget_bytes " << engine_.cuda().vram_budget_bytes() << "\n"
                << "qwen4_pinned_host_bytes " << engine_.cuda().pinned_peak_bytes() << "\n"
                << "qwen4_pinned_bytes " << engine_.cuda().pinned_peak_bytes() << "\n"
                << "qwen4_pinned_host_bytes_current " << engine_.cuda().pinned_allocated_bytes() << "\n"
                << "qwen4_hot_experts_loaded " << engine_.hot_experts_loaded() << "\n"
                << "qwen4_prefix_ckpts " << engine_.prefix_ckpts_count() << "\n"
                << "qwen4_prefix_ckpts_cap " << engine_.prefix_ckpts_capacity() << "\n"
                << "qwen4_live_tail_pos " << engine_.live_tail_pos() << "\n"
                << "qwen4_prefix_cache_hits_total " << engine_.prefix_cache_hits_total() << "\n"
                << "qwen4_prefix_cached_tokens_total " << engine_.prefix_cached_tokens_total() << "\n"
                << "qwen4_ple_lookups_total " << ps.total_lookups << "\n"
                << "qwen4_ple_cache_hits_total " << ps.cache_hits << "\n"
                << "qwen4_ple_nvme_reads_total " << ps.nvme_reads << "\n"
                << "qwen4_ple_nvme_bytes_total " << ps.nvme_bytes << "\n"
                << "qwen4_kv_nvme_reads_total "
                << (engine_.cache().nvme_kv_reads() + engine_.tiered_kv().stats().nvme_reads) << "\n"
                << "qwen4_kv_nvme_writes_total "
                << (engine_.cache().nvme_kv_writes() + engine_.tiered_kv().stats().nvme_writes) << "\n";
            send_http_response(cli, 200, "OK", "text/plain; version=0.0.4", oss.str());
            return;
        }

        // POST /tokenize (thread-safe read-only tokenizer!)
        if (method == "POST" && path == "/tokenize") {
            JsonVal req;
            std::string jerr;
            if (!parse_json(body, req, jerr) || !req.is_object()) {
                send_http_response(cli, 400, "Bad Request", "application/json",
                                   "{\"error\":\"" + json_escape(jerr) + "\"}");
                return;
            }
            const std::string content = req.get_str("content", "");
            const bool parse_special  = req.get_bool("parse_special", req.get_bool("add_special", true));
            const auto toks = engine_.tokenizer().encode(content, parse_special);
            std::ostringstream oss;
            oss << "{\"tokens\":[";
            for (size_t i = 0; i < toks.size(); ++i) {
                if (i > 0) oss << ",";
                oss << toks[i];
            }
            oss << "]}";
            send_http_response(cli, 200, "OK", "application/json", oss.str());
            return;
        }

        // POST /completion, /v1/completions, /v1/chat/completions
        if (method == "POST" && (path == "/completion" || path == "/v1/completions" || path == "/v1/chat/completions")) {
            JsonVal req;
            std::string jerr;
            if (!parse_json(body, req, jerr) || !req.is_object()) {
                send_http_response(cli, 400, "Bad Request", "application/json",
                                   "{\"error\":\"" + json_escape(jerr) + "\"}");
                return;
            }

            const bool is_chat = (path == "/v1/chat/completions");
            const bool is_oai  = (path == "/v1/completions" || is_chat);
            auto pc = std::make_shared<PendingCompletion>();
            pc->n_predict = static_cast<int>(req.get_i64("n_predict", req.get_i64("max_tokens", 128)));
            pc->temp      = static_cast<float>(req.get_f64("temperature", 0.0));
            pc->top_k     = static_cast<int>(req.get_i64("top_k", pc->temp <= 0.0f ? 1 : 20));
            pc->top_p     = static_cast<float>(req.get_f64("top_p", 1.0));
            pc->seed      = static_cast<uint64_t>(req.get_i64("seed", 42));
            pc->n_probs   = static_cast<int>(req.get_i64("n_probs", 0));
            pc->cache_p   = req.get_bool("cache_prompt", false);
            pc->stream    = req.get_bool("stream", false);

            const double t_tok0 = now_ms();
            if (is_chat) {
                const JsonVal* msgs = req.get("messages");
                if (!msgs || !msgs->is_array()) {
                    send_http_response(cli, 400, "Bad Request", "application/json", "{\"error\":\"Missing messages[]\"}");
                    return;
                }
                pc->prompt_tokens = engine_.tokenizer().encode(format_qwen4_chat_prompt(*msgs), true);
            } else {
                const JsonVal* pv = req.get("prompt");
                if (!pv) {
                    send_http_response(cli, 400, "Bad Request", "application/json", "{\"error\":\"Missing prompt\"}");
                    return;
                }
                if (pv->is_array()) {
                    pc->prompt_tokens.reserve(pv->arr.size());
                    for (const auto& it : pv->arr) {
                        if (it.is_number()) pc->prompt_tokens.push_back(static_cast<int32_t>(it.num));
                    }
                } else if (pv->is_string()) {
                    pc->prompt_tokens = engine_.tokenizer().encode(pv->str, true);
                }
            }
            if (pc->cache_p) {
                const std::string anchor_str = req.get_str("cache_anchor_prefix", "");
                if (!anchor_str.empty()) {
                    const auto anchor_toks = engine_.tokenizer().encode(anchor_str, true);
                    if (anchor_toks.size() <= pc->prompt_tokens.size() &&
                        std::equal(anchor_toks.begin(), anchor_toks.end(), pc->prompt_tokens.begin())) {
                        pc->cache_anchor_pos = static_cast<uint32_t>(anchor_toks.size());
                    }
                } else {
                    const int64_t anchor_n = req.get_i64("cache_anchor_tokens", 0);
                    if (anchor_n > 0 && static_cast<size_t>(anchor_n) <= pc->prompt_tokens.size()) {
                        pc->cache_anchor_pos = static_cast<uint32_t>(anchor_n);
                    }
                }
            }
            pc->tokenize_ms = now_ms() - t_tok0;

            if (pc->prompt_tokens.empty()) {
                send_http_response(cli, 400, "Bad Request", "application/json", "{\"error\":\"Empty prompt tokens\"}");
                return;
            }
            const bool clamp_n_predict = req.get_bool("clamp_n_predict", false);
            if (clamp_n_predict && pc->prompt_tokens.size() < engine_.options().n_ctx) {
                const size_t avail = engine_.options().n_ctx - pc->prompt_tokens.size();
                if (static_cast<size_t>(std::max(0, pc->n_predict)) > avail) {
                    pc->n_predict = static_cast<int>(avail);
                }
            }
            if (pc->prompt_tokens.size() + static_cast<size_t>(std::max(0, pc->n_predict)) > engine_.options().n_ctx) {
                const std::string msg = "Requested prompt (" + std::to_string(pc->prompt_tokens.size()) +
                                        ") + n_predict (" + std::to_string(pc->n_predict) +
                                        ") exceeds configured --ctx (" + std::to_string(engine_.options().n_ctx) + ")";
                send_http_response(cli, 400, "Bad Request", "application/json",
                                   "{\"error\":{\"message\":\"" + json_escape(msg) +
                                   "\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}");
                return;
            }

            if (pc->stream) {
                if (!send_sse_headers(cli)) return;
                std::weak_ptr<PendingCompletion> weak_pc = pc;
                pc->token_cb = [cli, is_chat, is_oai, weak_pc](int32_t tok_id, const std::string& piece) {
                    auto locked = weak_pc.lock();
                    if (!locked || locked->aborted.load(std::memory_order_acquire)) return;
                    std::ostringstream chunk;
                    if (is_chat) {
                        chunk << "data: {\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\","
                              << "\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                              << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
                    } else if (is_oai) {
                        chunk << "data: {\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\","
                              << "\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"text\":\""
                              << json_escape(piece) << "\",\"finish_reason\":null}]}\n\n";
                    } else {
                        chunk << "data: {\"content\":\"" << json_escape(piece)
                              << "\",\"tokens\":[" << tok_id << "],\"stop\":false}\n\n";
                    }
                    const std::string s = chunk.str();
                    if (!send_all(cli, s.data(), s.size())) {
                        locked->aborted.store(true, std::memory_order_release);
                    }
                };
            }

            {
                std::lock_guard<std::mutex> lk(q_mu);
                pending_q.push_back(pc);
            }
            q_cv.notify_one();

            {
                std::unique_lock<std::mutex> lk(pc->mu);
                pc->cv.wait(lk, [&]() { return pc->done; });
            }

            if (!pc->ok) {
                if (pc->aborted.load(std::memory_order_acquire)) return;
                if (pc->stream) {
                    const std::string ev = "data: {\"error\":\"" + json_escape(pc->gerr) + "\",\"stop\":true}\n\n";
                    send_all(cli, ev.data(), ev.size());
                } else {
                    const bool is_ctx = (pc->gerr.find("exceeds configured --ctx") != std::string::npos);
                    if (is_ctx) {
                        send_http_response(cli, 400, "Bad Request", "application/json",
                                           "{\"error\":{\"message\":\"" + json_escape(pc->gerr) +
                                           "\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}");
                    } else {
                        send_http_response(cli, 500, "Internal Server Error", "application/json",
                                           "{\"error\":\"" + json_escape(pc->gerr) + "\"}");
                    }
                }
                return;
            }
            if (pc->aborted.load(std::memory_order_acquire)) return;

            const std::string timings_json = stage_timings_to_json(pc->gr.timings, true);
            std::string probs_json;
            std::string perr;
            if (!serialize_completion_probs(pc->gr, engine_.tokenizer(), probs_json, perr)) {
                if (pc->stream) {
                    const std::string ev = "data: {\"error\":\"" + json_escape(perr) + "\",\"stop\":true}\n\n";
                    send_all(cli, ev.data(), ev.size());
                } else {
                    send_http_response(cli, 500, "Internal Server Error", "application/json",
                                       "{\"error\":\"" + json_escape(perr) + "\"}");
                }
                return;
            }

            if (pc->stream) {
                std::ostringstream fin;
                if (is_oai) {
                    fin << "data: {\"id\":\"" << (is_chat ? "chatcmpl-qwen4" : "cmpl-qwen4")
                        << "\",\"choices\":[{\"index\":0,"
                        << (is_chat ? "\"delta\":{}" : "\"text\":\"\"")
                        << ",\"finish_reason\":\"stop\"}],\"timings\":" << timings_json << "}\n\n"
                        << "data: [DONE]\n\n";
                } else {
                    fin << "data: {\"content\":\"\",\"tokens\":[],\"stop\":true"
                        << ",\"timings\":" << timings_json
                        << ",\"completion_probabilities\":" << probs_json << "}\n\n";
                }
                const std::string s = fin.str();
                send_all(cli, s.data(), s.size());
                return;
            }

            std::ostringstream resp;
            if (is_chat) {
                resp << "{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion\",\"model\":\"qwen4-35b-a3b\","
                     << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                     << json_escape(pc->gr.generated_text) << "\"},\"finish_reason\":\"stop\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << pc->gr.prompt_tokens.size()
                     << ",\"completion_tokens\":" << pc->gr.generated_tokens.size()
                     << ",\"total_tokens\":" << (pc->gr.prompt_tokens.size() + pc->gr.generated_tokens.size())
                     << ",\"prompt_tokens_details\":{\"cached_tokens\":" << pc->gr.timings.cached_tokens << "}"
                     << "},\"timings\":" << timings_json << "}";
            } else if (is_oai) {
                resp << "{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"model\":\"qwen4-35b-a3b\","
                     << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(pc->gr.generated_text)
                     << "\",\"finish_reason\":\"stop\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << pc->gr.prompt_tokens.size()
                     << ",\"completion_tokens\":" << pc->gr.generated_tokens.size()
                     << ",\"total_tokens\":" << (pc->gr.prompt_tokens.size() + pc->gr.generated_tokens.size())
                     << "},\"timings\":" << timings_json << "}";
            } else {
                resp << "{\"content\":\"" << json_escape(pc->gr.generated_text) << "\",\"tokens\":[";
                for (size_t i = 0; i < pc->gr.generated_tokens.size(); ++i) {
                    if (i > 0) resp << ",";
                    resp << pc->gr.generated_tokens[i];
                }
                resp << "],\"stop\":true"
                     << ",\"timings\":" << timings_json
                     << ",\"completion_probabilities\":" << probs_json << "}";
            }
            send_http_response(cli, 200, "OK", "application/json", resp.str());
            return;
        }

        send_http_response(cli, 404, "Not Found", "application/json", "{\"error\":\"Endpoint not found\"}");
    };

    // Background TCP acceptor thread (keeps main thread exclusively dedicated to CUDA context & batching!)
    std::thread accept_thr([&]() {
        while (!stop_requested_.load(std::memory_order_acquire)) {
            sockaddr_in cli_addr{};
#ifdef _WIN32
            int cli_len = sizeof(cli_addr);
#else
            socklen_t cli_len = sizeof(cli_addr);
#endif
            sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
            if (cli == INVALID_SOCK_VAL) {
                if (stop_requested_.load(std::memory_order_acquire)) break;
                continue;
            }
            int nodelay = 1;
            ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
            active_handlers.fetch_add(1, std::memory_order_acq_rel);
            std::thread(handle_client, cli).detach();
        }
        q_cv.notify_all();
    });

    // Main CUDA execution loop (owns original CUDA primary context, coalesces up to 2 concurrent requests!)
    while (true) {
        std::vector<std::shared_ptr<PendingCompletion>> batch;
        {
            std::unique_lock<std::mutex> lk(q_mu);
            q_cv.wait(lk, [&]() {
                return stop_requested_.load(std::memory_order_acquire) || !pending_q.empty();
            });
            if (pending_q.empty() && stop_requested_.load(std::memory_order_acquire)) break;

            // Brief 15 ms coalescing window when slots >= 2 so simultaneous 2-way requests batch immediately!
            if (max_batch_slots >= 2u && pending_q.size() < max_batch_slots && pending_q.front()->is_batchable()) {
                q_cv.wait_for(lk, std::chrono::milliseconds(15), [&]() {
                    return stop_requested_.load(std::memory_order_acquire) || pending_q.size() >= max_batch_slots;
                });
            }

            if (!pending_q.empty()) {
                auto first = pending_q.front();
                pending_q.pop_front();
                batch.push_back(first);
                if (max_batch_slots >= 2u && first->is_batchable() && !pending_q.empty() && pending_q.front()->is_batchable()) {
                    batch.push_back(pending_q.front());
                    pending_q.pop_front();
                }
            }
        }

        if (batch.empty()) continue;

        if (batch.size() == 1u) {
            auto& pc = batch[0];
            pc->ok = engine_.generate(pc->prompt_tokens, pc->n_predict, pc->temp, pc->top_k, pc->top_p,
                                      pc->seed, pc->n_probs, /*compute_prompt_logprobs=*/false, pc->cache_p,
                                      pc->gr, pc->token_cb, pc->gerr,
                                      pc->cache_anchor_pos, &pc->aborted);
            pc->gr.timings.tokenize_ms = pc->tokenize_ms;
            pc->gr.timings.e2e_wall_ms += pc->tokenize_ms;
            {
                std::lock_guard<std::mutex> lk(pc->mu);
                pc->done = true;
            }
            pc->cv.notify_one();
        } else {
            std::vector<Qwen4Engine::ConcurrentSlotRequest> slot_reqs(batch.size());
            for (size_t i = 0; i < batch.size(); ++i) {
                auto pc = batch[i];
                slot_reqs[i].prompt_tokens = pc->prompt_tokens;
                slot_reqs[i].max_tokens    = pc->n_predict;
                slot_reqs[i].temperature   = pc->temp;
                slot_reqs[i].top_k         = pc->top_k;
                slot_reqs[i].top_p         = pc->top_p;
                slot_reqs[i].seed          = pc->seed;
                slot_reqs[i].n_probs       = pc->n_probs;
                slot_reqs[i].out           = &pc->gr;
                slot_reqs[i].token_cb      = pc->token_cb;
                // Wave 6 (#152 #4): wake each HTTP slot IMMEDIATELY on completion -> zero head-of-line blocking & <0.1% closure!
                slot_reqs[i].on_done_cb    = [pc]() {
                    pc->ok = true;
                    pc->gr.timings.tokenize_ms = pc->tokenize_ms;
                    pc->gr.timings.e2e_wall_ms += pc->tokenize_ms;
                    {
                        std::lock_guard<std::mutex> lk(pc->mu);
                        pc->done = true;
                    }
                    pc->cv.notify_one();
                };
            }
            std::string berr;
            const bool bok = engine_.generate_concurrent_slots(slot_reqs, berr);
            for (auto& pc : batch) {
                bool need_notify = false;
                {
                    std::lock_guard<std::mutex> lk(pc->mu);
                    if (!pc->done) {
                        pc->ok   = bok;
                        pc->gerr = berr;
                        pc->gr.timings.tokenize_ms = pc->tokenize_ms;
                        pc->gr.timings.e2e_wall_ms += pc->tokenize_ms;
                        pc->done = true;
                        need_notify = true;
                    }
                }
                if (need_notify) pc->cv.notify_one();
            }
        }
    }

    // Wake any remaining queued requests on shutdown
    {
        std::lock_guard<std::mutex> lk(q_mu);
        while (!pending_q.empty()) {
            auto pc = pending_q.front();
            pending_q.pop_front();
            pc->ok   = false;
            pc->gerr = "Server shutting down";
            {
                std::lock_guard<std::mutex> plk(pc->mu);
                pc->done = true;
            }
            pc->cv.notify_one();
        }
    }

    request_stop();
    if (accept_thr.joinable()) accept_thr.join();
    for (int w = 0; w < 100 && active_handlers.load(std::memory_order_acquire) > 0; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
#ifdef _WIN32
    WSACleanup();
#endif
    return true;
}

} // namespace qwen4
