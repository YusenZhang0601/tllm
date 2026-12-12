#pragma once
// Zero-dependency native HTTP/1.1 + SSE server (WinSock2 on Windows, POSIX sockets fallback)
// and RFC-8259 JSON parser/serializer for qwen4-native.exe.
// Endpoints:
//   GET  /health
//   GET  /metrics
//   POST /tokenize
//   POST /completion              (exact llama-server / bench_runner.py contract, sync & SSE)
//   POST /v1/completions          (OpenAI compatible)
//   POST /v1/chat/completions     (OpenAI compatible, Qwen4 ChatML template)

#include "model.h"

#include <atomic>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace qwen4 {

struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b    = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_null()   const noexcept { return kind == Kind::Null; }
    bool is_bool()   const noexcept { return kind == Kind::Bool; }
    bool is_number() const noexcept { return kind == Kind::Number; }
    bool is_string() const noexcept { return kind == Kind::String; }
    bool is_array()  const noexcept { return kind == Kind::Array; }
    bool is_object() const noexcept { return kind == Kind::Object; }

    const JsonVal* get(const std::string& key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        const auto* v = get(key);
        return (v && v->is_string()) ? v->str : def;
    }
    int64_t get_i64(const std::string& key, int64_t def = 0) const {
        const auto* v = get(key);
        return (v && v->is_number()) ? static_cast<int64_t>(v->num) : def;
    }
    double get_f64(const std::string& key, double def = 0.0) const {
        const auto* v = get(key);
        return (v && v->is_number()) ? v->num : def;
    }
    bool get_bool(const std::string& key, bool def = false) const {
        const auto* v = get(key);
        return (v && v->is_bool()) ? v->b : def;
    }
};

// RFC-8259 JSON helpers (reused by HTTP server and CLI --timing-json / --dump-logits)
bool        parse_json(const std::string& input, JsonVal& out, std::string& err);
std::string json_escape(const std::string& s);
std::string stage_timings_to_json(const StageTimings& st, bool include_llama_compat_fields = true);

class NativeHttpServer {
public:
    NativeHttpServer(Qwen4Engine& engine, std::string host, int port);
    ~NativeHttpServer();

    // Blocking main-thread CUDA worker + background TCP acceptor supporting concurrent /health, /metrics,
    // /tokenize and Wave 2C 2-way continuous-batching /completion & /v1/* requests.
    // Returns false only on fatal bind/listen failure.
    bool serve_forever(std::string& err);
    void request_stop() noexcept;

private:
    Qwen4Engine&          engine_;
    std::string           host_;
    int                   port_ = 8080;
    std::atomic<bool>     stop_requested_{false};
    std::atomic<uint64_t> requests_served_{0};
    std::atomic<intptr_t> listen_sock_{-1};
};

} // namespace qwen4
