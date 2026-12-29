#include "zl_engine.h"
#include "zl_grammar.h"
#include "zl_scheduler.h"
#include "zl_suffix_sam.h"
#include "zl_telemetry.h"
#include "zl_tier3.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

std::atomic<bool> g_shutdown{false};
std::atomic<uint64_t> g_req_seq{1};

void on_signal(int) {
    g_shutdown.store(true);
}

inline double now_epoch_s() {
    using clk = std::chrono::system_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Fast minimal JSON field extractors (O(N), zero DOM allocation for 2M-token prompt_ids!)
void skip_ws(const std::string& s, std::size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

bool parse_json_string_at(const std::string& s, std::size_t& p, std::string& out) {
    skip_ws(s, p);
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\' && p < s.size()) {
            char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 <= s.size()) {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                        }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

void skip_json_value(const std::string& s, std::size_t& p) {
    skip_ws(s, p);
    if (p >= s.size()) return;
    char c = s[p];
    if (c == '"') {
        std::string tmp;
        parse_json_string_at(s, p, tmp);
    } else if (c == '{' || c == '[') {
        char open = c, close = (c == '{') ? '}' : ']';
        int depth = 1;
        ++p;
        while (p < s.size() && depth > 0) {
            char x = s[p++];
            if (x == '"') {
                while (p < s.size()) {
                    char y = s[p++];
                    if (y == '\\' && p < s.size()) ++p;
                    else if (y == '"') break;
                }
            } else if (x == open) ++depth;
            else if (x == close) --depth;
        }
    } else {
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
               s[p] != ' ' && s[p] != '\t' && s[p] != '\r' && s[p] != '\n') ++p;
    }
}

struct GenerateBody {
    std::string request_id;
    std::vector<int64_t> prompt_ids;
    int max_new_tokens = 256;
    std::string project_id = "default";
    std::string system_prompt;
    std::string available_tools_json;
    std::string reasoning_effort = "high";
    float temperature = 0.0f;
    float min_p = 0.005f;
    int64_t seed = 20261227;
    std::vector<int64_t> eos_token_ids = {zl::TOK_EOS};
    int think_budget = -1;
    int priority = 0;
    int grace_tokens = 2048;
    int prefix_checkpoint_tokens = 0;
    bool tier3_checkpoint = false;
    bool json_mode = false;
    std::vector<std::string> json_schema_keys;
    std::vector<int64_t> token_ids;
    bool include_gdp_health = false;
    int reserved_pages = 0;
};

std::string trim_ascii(const std::string& s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool parse_i64_strict(const std::string& raw, int64_t& out) {
    std::string tok = trim_ascii(raw);
    if (tok.empty()) return false;
    try {
        std::size_t pos = 0;
        long long v = std::stoll(tok, &pos, 10);
        if (pos != tok.size()) return false;
        out = static_cast<int64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u64_strict(const std::string& raw, uint64_t& out) {
    std::string tok = trim_ascii(raw);
    if (tok.empty() || tok[0] == '-') return false;
    try {
        std::size_t pos = 0;
        unsigned long long v = std::stoull(tok, &pos, 10);
        if (pos != tok.size()) return false;
        out = static_cast<uint64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_f32_strict(const std::string& raw, float& out) {
    std::string tok = trim_ascii(raw);
    if (tok.empty()) return false;
    try {
        std::size_t pos = 0;
        float v = std::stof(tok, &pos);
        if (pos != tok.size() || !std::isfinite(v)) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_int_array_at(const std::string& s, std::size_t& p, std::vector<int64_t>& out) {
    skip_ws(s, p);
    if (p >= s.size() || s[p] != '[') return false;
    ++p;
    out.clear();
    out.reserve(1024);
    while (p < s.size()) {
        skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        bool neg = false;
        if (p < s.size() && s[p] == '-') { neg = true; ++p; }
        if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) return false;
        uint64_t v = 0;
        const uint64_t max_mag = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                                     : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
            uint64_t d = static_cast<uint64_t>(s[p++] - '0');
            if (v > (max_mag - d) / 10ULL) return false;
            v = v * 10ULL + d;
        }
        int64_t sv = neg ? ((v == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                                ? std::numeric_limits<int64_t>::min()
                                : -static_cast<int64_t>(v))
                         : static_cast<int64_t>(v);
        out.push_back(sv);
        skip_ws(s, p);
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        return false;
    }
    return false;
}

bool parse_top_object(const std::string& body, GenerateBody& out, std::string& err) {
    std::size_t p = 0;
    skip_ws(body, p);
    if (p >= body.size() || body[p] != '{') { err = "expected JSON object"; return false; }
    ++p;
    while (p < body.size()) {
        skip_ws(body, p);
        if (p < body.size() && body[p] == '}') return true;
        std::string key;
        if (!parse_json_string_at(body, p, key)) { err = "expected string key"; return false; }
        skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') { err = "expected ':'"; return false; }
        ++p;
        skip_ws(body, p);
        if (key == "prompt_ids") {
            if (!parse_int_array_at(body, p, out.prompt_ids)) { err = "invalid prompt_ids"; return false; }
        } else if (key == "token_ids") {
            if (!parse_int_array_at(body, p, out.token_ids)) { err = "invalid token_ids"; return false; }
        } else if (key == "json_schema_keys") {
            skip_ws(body, p);
            if (p >= body.size() || body[p] != '[') { err = "invalid json_schema_keys"; return false; }
            ++p;
            while (p < body.size()) {
                skip_ws(body, p);
                if (p < body.size() && body[p] == ']') { ++p; break; }
                std::string sk;
                if (!parse_json_string_at(body, p, sk)) { err = "invalid string in json_schema_keys"; return false; }
                out.json_schema_keys.push_back(std::move(sk));
                skip_ws(body, p);
                if (p < body.size() && body[p] == ',') { ++p; continue; }
                if (p < body.size() && body[p] == ']') { ++p; break; }
                err = "expected ',' or ']' in json_schema_keys";
                return false;
            }
        } else if (key == "eos_token_ids") {
            if (!parse_int_array_at(body, p, out.eos_token_ids)) { err = "invalid eos_token_ids"; return false; }
        } else if (key == "request_id" || key == "project_id" || key == "system_prompt" ||
                   key == "available_tools_json" || key == "reasoning_effort") {
            if (p + 4 <= body.size() && body.compare(p, 4, "null") == 0) {
                p += 4;
            } else {
                std::string val;
                if (!parse_json_string_at(body, p, val)) { err = "invalid string for " + key; return false; }
                if (key == "request_id") out.request_id = std::move(val);
                else if (key == "project_id") out.project_id = std::move(val);
                else if (key == "system_prompt") out.system_prompt = std::move(val);
                else if (key == "available_tools_json") out.available_tools_json = std::move(val);
                else if (key == "reasoning_effort") out.reasoning_effort = std::move(val);
            }
        } else if (key == "max_new_tokens" || key == "seed" || key == "think_budget" ||
                   key == "reserved_pages" || key == "grace_tokens" || key == "priority" ||
                   key == "prefix_checkpoint_tokens") {
            if (p + 4 <= body.size() && body.compare(p, 4, "null") == 0) {
                p += 4;
            } else if (key == "priority" && p < body.size() && body[p] == '"') {
                std::string pval;
                if (!parse_json_string_at(body, p, pval)) { err = "invalid priority string"; return false; }
                out.priority = (pval == "high" || pval == "interactive" || pval == "1") ? 1 : ((pval == "low" || pval == "-1") ? -1 : 0);
            } else {
                std::size_t q = p;
                while (q < body.size() && body[q] != ',' && body[q] != '}' &&
                       body[q] != ' ' && body[q] != '\t' && body[q] != '\r' && body[q] != '\n') ++q;
                int64_t v = 0;
                if (!parse_i64_strict(body.substr(p, q - p), v)) { err = "invalid integer for " + key; return false; }
                p = q;
                if (key == "max_new_tokens") {
                    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
                        err = "max_new_tokens out of range";
                        return false;
                    }
                    out.max_new_tokens = static_cast<int>(v);
                } else if (key == "seed") out.seed = v;
                else if (key == "think_budget") {
                    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
                        err = "think_budget out of range";
                        return false;
                    }
                    out.think_budget = static_cast<int>(v);
                } else if (key == "grace_tokens") {
                    out.grace_tokens = static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(8192, v)));
                } else if (key == "priority") {
                    out.priority = (v > 0) ? 1 : ((v < 0) ? -1 : 0);
                } else if (key == "prefix_checkpoint_tokens") {
                    out.prefix_checkpoint_tokens = static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(2097152, v)));
                } else if (key == "reserved_pages") {
                    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
                        err = "reserved_pages out of range";
                        return false;
                    }
                    out.reserved_pages = static_cast<int>(v);
                }
            }
        } else if (key == "temperature" || key == "min_p") {
            if (p + 4 <= body.size() && body.compare(p, 4, "null") == 0) {
                p += 4;
            } else {
                std::size_t q = p;
                while (q < body.size() && body[q] != ',' && body[q] != '}' &&
                       body[q] != ' ' && body[q] != '\t' && body[q] != '\r' && body[q] != '\n') ++q;
                float v = 0.0f;
                if (!parse_f32_strict(body.substr(p, q - p), v)) { err = "invalid float for " + key; return false; }
                p = q;
                if (key == "temperature") out.temperature = v;
                else out.min_p = v;
            }
        } else if (key == "include_gdp_health") {
            if (body.compare(p, 4, "true") == 0) { out.include_gdp_health = true; p += 4; }
            else if (body.compare(p, 5, "false") == 0) { out.include_gdp_health = false; p += 5; }
            else skip_json_value(body, p);
        } else if (key == "tier3_checkpoint") {
            if (body.compare(p, 4, "true") == 0) { out.tier3_checkpoint = true; p += 4; }
            else if (body.compare(p, 5, "false") == 0) { out.tier3_checkpoint = false; p += 5; }
            else skip_json_value(body, p);
        } else if (key == "json_mode") {
            if (body.compare(p, 4, "true") == 0) { out.json_mode = true; p += 4; }
            else if (body.compare(p, 5, "false") == 0) { out.json_mode = false; p += 5; }
            else skip_json_value(body, p);
        } else {
            skip_json_value(body, p);
        }
        skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        if (p < body.size() && body[p] == '}') return true;
        err = "expected ',' or '}'";
        return false;
    }
    err = "unterminated JSON object";
    return false;
}

bool send_all(int fd, const char* data, std::size_t len) {
    std::size_t off = 0;
    while (off < len) {
        ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        off += static_cast<std::size_t>(n);
    }
    return true;
}

bool send_http(int fd, int status, const char* reason, const std::string& content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    return send_all(fd, hdr.data(), hdr.size()) && send_all(fd, body.data(), body.size());
}

enum class ReadHttpStatus { OK, EOF_OR_IO, BAD_REQUEST, NOT_IMPLEMENTED, PAYLOAD_TOO_LARGE };

ReadHttpStatus read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    constexpr std::size_t kMaxBody = 64ULL * 1024 * 1024;
    std::string buf;
    buf.reserve(4096);
    char tmp[16384];
    std::size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return ReadHttpStatus::EOF_OR_IO;
        buf.append(tmp, static_cast<std::size_t>(n));
        if (buf.size() > 65536 && buf.find("\r\n\r\n") == std::string::npos) {
            return ReadHttpStatus::BAD_REQUEST;
        }
        hdr_end = buf.find("\r\n\r\n");
    }
    std::string hdr = buf.substr(0, hdr_end);
    std::size_t line_end = hdr.find("\r\n");
    std::string req_line = hdr.substr(0, line_end);
    std::istringstream rl(req_line);
    if (!(rl >> method >> path)) return ReadHttpStatus::BAD_REQUEST;
    std::size_t qpos = path.find('?');
    if (qpos != std::string::npos) path = path.substr(0, qpos);

    std::size_t content_len = 0;
    std::size_t pos = (line_end == std::string::npos) ? hdr.size() : (line_end + 2);
    while (pos < hdr.size()) {
        std::size_t nl = hdr.find("\r\n", pos);
        std::string line = hdr.substr(pos, nl == std::string::npos ? std::string::npos : (nl - pos));
        pos = (nl == std::string::npos) ? hdr.size() : (nl + 2);
        std::size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = line.substr(0, colon);
            for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            k = trim_ascii(k);
            if (k == "content-length") {
                uint64_t parsed_len = 0;
                if (!parse_u64_strict(line.substr(colon + 1), parsed_len)) {
                    return ReadHttpStatus::BAD_REQUEST;
                }
                if (parsed_len > kMaxBody) return ReadHttpStatus::PAYLOAD_TOO_LARGE;
                content_len = static_cast<std::size_t>(parsed_len);
            } else if (k == "transfer-encoding") {
                std::string v = line.substr(colon + 1);
                for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                if (v.find("chunked") != std::string::npos) {
                    return ReadHttpStatus::NOT_IMPLEMENTED;
                }
            }
        }
    }
    body = buf.substr(hdr_end + 4);
    body.reserve(content_len);
    while (body.size() < content_len) {
        std::size_t rem = content_len - body.size();
        ssize_t n = ::recv(fd, tmp, std::min(rem, sizeof(tmp)), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return ReadHttpStatus::EOF_OR_IO;
        }
        body.append(tmp, static_cast<std::size_t>(n));
    }
    if (body.size() > content_len) body.resize(content_len);
    return ReadHttpStatus::OK;
}

struct ServerCmd {
    enum Kind { SUBMIT, CANCEL, CLEAR_PROJECT, REGISTER_PARTITION, INGEST_SUFFIX, STOP } kind;
    std::shared_ptr<zl::GenerationRequest> req;
    std::string str_arg;
    int int_arg = 0;
    bool has_target = false;
    std::weak_ptr<zl::GenerationRequest> target_req{};
    std::vector<int32_t> suffix_tokens{};
};

struct StreamEvent {
    enum Kind { TOKEN, DONE } kind;
    int64_t tok = 0;
    zl::DoneInfo done{};
};

struct StreamQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<StreamEvent> q;
    bool finished = false;
};

struct ServerState {
    zl::EngineConfig ecfg;
    int interleave_chunk_tokens = 2048;
    int decode_steps_per_chunk = 4;
    bool enable_spec = true;
    int spec_max_batch = 2;
    std::string spec_mode = "hybrid_k4";
    std::string profile = "solo";
    int soft_max_active = 8;
    double reservation_decay_s = 1800.0;
    std::string model_id = "mistral-5-nano-95b-zerolattice";
    bool allow_remote_shutdown = false;
    double started_at_s = now_epoch_s();

    std::mutex inflight_mu;
    std::unordered_map<std::string, uint64_t> inflight_ids;

    std::atomic<bool> ready{false};
    std::mutex status_mu;
    std::string stage = "initializing";
    std::string error;

    std::mutex cmd_mu;
    std::condition_variable cmd_cv;
    std::deque<ServerCmd> cmds;
    bool worker_exited = false;

    std::mutex info_mu;
    int dsa_free_pages = 0;
    int dsa_total_pages = 0;
    double prefix_host_mib = 0.0;
    bool zero_offload_ok = false;
    bool has_mtp = false;
    double weights_gib = 0.0;
    double moe_bpw = 2.1773;
    std::string kv_mode = "fp8";
    zl::SchedulerMetricsSnapshot sched_m{};
    zl::GPUSample gpu_s{};
    zl::HostMemoryInfo host_m{};
    bool tier3_enabled = false;
    zl::Tier3Metrics tier3_m{};
    std::size_t suffix_tokens = 0;
    double suffix_mib = 0.0;
    bool grammar_ready = false;

    void push_cmd(ServerCmd c) {
        {
            std::lock_guard<std::mutex> lk(cmd_mu);
            cmds.push_back(std::move(c));
        }
        cmd_cv.notify_one();
    }

    bool try_push_submit(ServerCmd c) {
        {
            std::lock_guard<std::mutex> lk(cmd_mu);
            if (worker_exited) return false;
            cmds.push_back(std::move(c));
        }
        cmd_cv.notify_one();
        return true;
    }

    std::string health_json() {
        std::string st, err;
        {
            std::lock_guard<std::mutex> lk(status_mu);
            st = stage;
            err = error;
        }
        int df, dt;
        double phm, wg, bp;
        bool zo, hm;
        std::string kvm;
        zl::SchedulerMetricsSnapshot sm;
        zl::GPUSample gs;
        zl::HostMemoryInfo hmi;
        bool t3_on;
        zl::Tier3Metrics t3m;
        std::size_t suf_tok;
        double suf_mib;
        bool gr_ok;
        {
            std::lock_guard<std::mutex> lk(info_mu);
            df = dsa_free_pages; dt = dsa_total_pages; phm = prefix_host_mib;
            wg = weights_gib; bp = moe_bpw; zo = zero_offload_ok; hm = has_mtp;
            kvm = kv_mode; sm = sched_m; gs = gpu_s; hmi = host_m;
            t3_on = tier3_enabled; t3m = tier3_m;
            suf_tok = suffix_tokens; suf_mib = suffix_mib; gr_ok = grammar_ready;
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"ready\":" << (ready.load() ? "true" : "false")
            << ",\"stage\":\"" << json_escape(st) << "\""
            << ",\"error\":" << (err.empty() ? "null" : ("\"" + json_escape(err) + "\""))
            << ",\"backend\":\"cpp\""
            << ",\"kv_mode\":\"" << json_escape(kvm) << "\""
            << ",\"model\":\"" << json_escape(model_id) << "\""
            << ",\"max_ctx\":" << ecfg.max_ctx_tokens
            << ",\"weights_gib\":" << std::setprecision(4) << wg
            << ",\"moe_bpw\":" << std::setprecision(4) << bp
            << ",\"zero_offload_ok\":" << (zo ? "true" : "false")
            << ",\"uptime_s\":" << std::setprecision(1) << (now_epoch_s() - started_at_s)
            << ",\"active_requests\":" << sm.active_requests
            << ",\"pending_requests\":" << sm.pending_requests
            << ",\"swapped_requests\":" << sm.swapped_requests
            << ",\"profile\":\"" << json_escape(profile) << "\""
            << ",\"soft_max_active\":" << soft_max_active
            << ",\"burst_max_active\":" << std::min(zl::Engine::kMaxB, ecfg.max_active_slots)
            << ",\"dsa_free_pages\":" << df
            << ",\"dsa_total_pages\":" << dt
            << ",\"prefix_host_mib\":" << std::setprecision(1) << phm
            << ",\"speculation\":{\"enabled\":" << (enable_spec ? "true" : "false")
            << ",\"mtp_loaded\":" << (hm ? "true" : "false")
            << ",\"steps_total\":" << sm.spec_steps_total
            << ",\"accepted_tokens_total\":" << sm.spec_accepted_tokens_total
            << ",\"throttled_steps_total\":" << sm.spec_throttled_steps_total << "}"
            << ",\"gpu\":{\"core_temp_c\":" << std::setprecision(1) << gs.core_temp_c
            << ",\"mem_temp_c\":" << (gs.mem_temp_supported ? std::to_string(gs.mem_temp_c) : "null")
            << ",\"mem_temp_status\":\"" << json_escape(gs.mem_temp_status) << "\""
            << ",\"power_w\":" << gs.power_w
            << ",\"power_limit_w\":" << gs.power_limit_w
            << ",\"vram_used_mib\":" << gs.vram_used_mib
            << ",\"vram_total_mib\":" << gs.vram_total_mib
            << ",\"thermal_throttle_active\":" << (gs.thermal_throttle_active ? "true" : "false") << "}"
            << ",\"host_mem\":{\"phys_total_gib\":" << std::setprecision(2) << hmi.phys_total_gib
            << ",\"phys_avail_gib\":" << hmi.phys_avail_gib
            << ",\"process_rss_mib\":" << hmi.process_rss_mib << "}"
            << ",\"tier3\":{\"enabled\":" << (t3_on ? "true" : "false")
            << ",\"hugetlb\":" << (t3m.is_hugetlb ? "true" : "false")
            << ",\"entries\":" << t3m.entry_count
            << ",\"hits\":" << t3m.hits
            << ",\"misses\":" << t3m.misses
            << ",\"saves\":" << t3m.saves
            << ",\"evictions\":" << t3m.evictions
            << ",\"last_load_ms\":" << std::setprecision(2) << t3m.last_load_ms
            << ",\"last_save_ms\":" << std::setprecision(2) << t3m.last_save_ms
            << ",\"lmdb_open_ms\":" << std::setprecision(2) << t3m.lmdb_open_ms << "}"
            << ",\"suffix_store\":{\"tokens\":" << suf_tok
            << ",\"mib\":" << std::setprecision(2) << suf_mib << "}"
            << ",\"grammar_ready\":" << (gr_ok ? "true" : "false") << "}";
        return oss.str();
    }

    std::string metrics_text() {
        zl::SchedulerMetricsSnapshot sm;
        zl::GPUSample gs;
        int df, dt;
        {
            std::lock_guard<std::mutex> lk(info_mu);
            sm = sched_m; gs = gpu_s; df = dsa_free_pages; dt = dsa_total_pages;
        }
        std::ostringstream oss;
        oss << "zerolattice_ready " << (ready.load() ? 1 : 0) << "\n"
            << "zerolattice_requests_total " << sm.requests_total << "\n"
            << "zerolattice_requests_completed_total " << sm.requests_completed << "\n"
            << "zerolattice_requests_cancelled_total " << sm.requests_cancelled << "\n"
            << "zerolattice_requests_failed_total " << sm.requests_failed << "\n"
            << "zerolattice_active_requests " << sm.active_requests << "\n"
            << "zerolattice_pending_requests " << sm.pending_requests << "\n"
            << "zerolattice_prompt_tokens_total " << sm.prompt_tokens_total << "\n"
            << "zerolattice_cached_tokens_total " << sm.cached_tokens_total << "\n"
            << "zerolattice_output_tokens_total " << sm.output_tokens_total << "\n"
            << "zerolattice_spec_steps_total " << sm.spec_steps_total << "\n"
            << "zerolattice_spec_accepted_tokens_total " << sm.spec_accepted_tokens_total << "\n"
            << "zerolattice_spec_throttled_steps_total " << sm.spec_throttled_steps_total << "\n"
            << std::fixed << std::setprecision(2)
            << "zerolattice_last_ttft_ms " << sm.last_ttft_ms << "\n"
            << "zerolattice_dsa_free_pages " << df << "\n"
            << "zerolattice_dsa_total_pages " << dt << "\n"
            << "zerolattice_gpu_core_temp_c " << gs.core_temp_c << "\n"
            << "zerolattice_gpu_power_w " << gs.power_w << "\n"
            << "zerolattice_gpu_power_limit_w " << gs.power_limit_w << "\n"
            << "zerolattice_gpu_vram_used_mib " << gs.vram_used_mib << "\n";
        return oss.str();
    }
};

void drain_pending_cmds(const std::shared_ptr<ServerState>& st, const std::string& reason, bool mark_exited) {
    std::deque<ServerCmd> leftover;
    {
        std::lock_guard<std::mutex> lk(st->cmd_mu);
        if (mark_exited) st->worker_exited = true;
        leftover.swap(st->cmds);
    }
    for (auto& c : leftover) {
        if (c.kind == ServerCmd::SUBMIT && c.req && !c.req->done) {
            c.req->done = true;
            zl::DoneInfo di{};
            di.prompt_tokens = static_cast<int>(c.req->prompt_ids.size());
            di.error = reason;
            if (c.req->on_done) c.req->on_done(di);
        }
    }
}

void pin_thread_gpu_core0() {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(0, &cs);
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cs), &cs);
}

void pin_thread_http_ccd0() {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (int c : {1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23}) CPU_SET(c, &cs);
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cs), &cs);
}

void gpu_worker_main(std::shared_ptr<ServerState> st) {
    pin_thread_gpu_core0();
    cudaError_t sf = cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    if (sf != cudaSuccess && sf != cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
    } else if (sf == cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
    }
    try {
        {
            std::lock_guard<std::mutex> lk(st->status_mu);
            st->stage = "loading_engine";
        }
        zl::Engine eng(st->ecfg);
        eng.dsa_pool().set_reservation_decay_s(st->reservation_decay_s);
        zl::ContinuousScheduler sched(
            eng,
            st->interleave_chunk_tokens,
            st->decode_steps_per_chunk,
            32,
            st->enable_spec,
            st->spec_max_batch,
            st->spec_mode,
            st->soft_max_active,
            st->profile);

        auto refresh_telemetry = [&](bool full_sample) {
            std::lock_guard<std::mutex> lk(st->info_mu);
            st->dsa_free_pages = eng.dsa_pool().free_pages_count();
            st->dsa_total_pages = eng.dsa_pool().max_pages();
            st->prefix_host_mib = static_cast<double>(eng.prefix_cache().host_bytes()) / 1048576.0;
            st->zero_offload_ok = true;
            st->has_mtp = eng.has_mtp();
            st->weights_gib = static_cast<double>(eng.model().loaded_logical_bytes()) / (1024.0 * 1024.0 * 1024.0);
            st->kv_mode = eng.kv_mode_str();
            st->sched_m = sched.metrics_snapshot();
            if (eng.tier3() != nullptr) {
                st->tier3_enabled = true;
                st->tier3_m = eng.tier3()->metrics();
            } else {
                st->tier3_enabled = false;
            }
            if (eng.repo_suffix() != nullptr) {
                st->suffix_tokens = eng.repo_suffix()->token_count();
                st->suffix_mib = static_cast<double>(eng.repo_suffix()->memory_bytes()) / 1048576.0;
            }
            st->grammar_ready = (eng.json_vocab() != nullptr && eng.json_vocab()->loaded());
            if (full_sample) {
                try { st->gpu_s = eng.guard().sample(); } catch (...) {}
                st->host_m = zl::read_linux_host_memory();
            }
        };

        refresh_telemetry(true);
        {
            std::lock_guard<std::mutex> lk(st->status_mu);
            st->stage = "ready";
        }
        st->ready.store(true);
        std::fprintf(stderr,
            "[zerolattice_server] READY kv_mode=%s max_ctx=%d pages=%d free=%d spec=%d rss=%.1f MiB vram=%.1f MiB\n",
            st->kv_mode.c_str(), st->ecfg.max_ctx_tokens,
            st->dsa_total_pages, st->dsa_free_pages,
            st->enable_spec ? 1 : 0, st->host_m.process_rss_mib, st->gpu_s.vram_used_mib);
        std::fflush(stderr);

        try {
            double last_tel_s = now_epoch_s();
            while (!g_shutdown.load()) {
                std::deque<ServerCmd> local;
                {
                    std::unique_lock<std::mutex> lk(st->cmd_mu);
                    if (st->cmds.empty() && !sched.has_work()) {
                        st->cmd_cv.wait_for(lk, std::chrono::milliseconds(50));
                    }
                    local.swap(st->cmds);
                }
                for (auto& c : local) {
                    try {
                        switch (c.kind) {
                            case ServerCmd::SUBMIT: sched.submit(std::move(c.req)); break;
                            case ServerCmd::CANCEL:
                                if (c.has_target) {
                                    if (auto sp = c.target_req.lock()) {
                                        sched.cancel_request(c.str_arg, sp.get());
                                    }
                                } else {
                                    sched.cancel_request(c.str_arg);
                                }
                                break;
                            case ServerCmd::CLEAR_PROJECT: eng.prefix_cache().clear_project(c.str_arg); break;
                            case ServerCmd::REGISTER_PARTITION:
                                eng.dsa_pool().register_partition(c.str_arg, c.int_arg);
                                break;
                            case ServerCmd::INGEST_SUFFIX:
                                if (eng.repo_suffix() != nullptr && !c.suffix_tokens.empty()) {
                                    eng.repo_suffix()->ingest(c.suffix_tokens);
                                }
                                break;
                            case ServerCmd::STOP: g_shutdown.store(true); break;
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[zerolattice_server] cmd error (kind=%d): %s\n",
                                     static_cast<int>(c.kind), e.what());
                        std::fflush(stderr);
                    }
                }
                if (!local.empty()) {
                    refresh_telemetry(false);
                }
                if (g_shutdown.load()) break;
                if (sched.has_work()) {
                    try {
                        sched.step();
                    } catch (const zl::ThermalPowerAbortError& e) {
                        std::lock_guard<std::mutex> lk(st->status_mu);
                        st->stage = "thermal_abort";
                        st->error = e.what();
                        st->ready.store(false);
                        sched.fail_all_inflight(e.what());
                        drain_pending_cmds(st, e.what(), true);
                        break;
                    }
                    refresh_telemetry(false);
                }
                double t = now_epoch_s();
                if (t - last_tel_s >= 0.5) {
                    refresh_telemetry(true);
                    last_tel_s = t;
                }
            }
            sched.fail_all_inflight("Server shutting down");
            drain_pending_cmds(st, "Server shutting down", true);
            st->ready.store(false);
            refresh_telemetry(true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[zerolattice_server] WORKER FATAL: %s\n", e.what());
            std::fflush(stderr);
            sched.fail_all_inflight(e.what());
            drain_pending_cmds(st, e.what(), true);
            std::lock_guard<std::mutex> lk(st->status_mu);
            st->stage = "error";
            st->error = e.what();
            st->ready.store(false);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[zerolattice_server] FATAL: %s\n", e.what());
        std::fflush(stderr);
        drain_pending_cmds(st, e.what(), true);
        std::lock_guard<std::mutex> lk(st->status_mu);
        st->stage = "error";
        st->error = e.what();
        st->ready.store(false);
    }
}

bool peer_is_local(int fd) {
    struct sockaddr_storage ss{};
    socklen_t sl = sizeof(ss);
    if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&ss), &sl) != 0) return false;
    if (ss.ss_family == AF_UNIX) return true;
    if (ss.ss_family == AF_INET) {
        const auto* sin = reinterpret_cast<const struct sockaddr_in*>(&ss);
        return ntohl(sin->sin_addr.s_addr) == INADDR_LOOPBACK;
    }
    return false;
}

void handle_client(int fd, std::shared_ptr<ServerState> st) {
    pin_thread_http_ccd0();
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } fg{fd};
    try {
        std::string method, path, body;
        ReadHttpStatus rs = read_http_request(fd, method, path, body);
        if (rs == ReadHttpStatus::EOF_OR_IO) return;
        if (rs == ReadHttpStatus::BAD_REQUEST) {
            send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"malformed HTTP request\"}");
            return;
        }
        if (rs == ReadHttpStatus::NOT_IMPLEMENTED) {
            send_http(fd, 501, "Not Implemented", "application/json", "{\"error\":\"chunked transfer-encoding not supported\"}");
            return;
        }
        if (rs == ReadHttpStatus::PAYLOAD_TOO_LARGE) {
            send_http(fd, 413, "Payload Too Large", "application/json", "{\"error\":\"request body exceeds 64 MiB\"}");
            return;
        }

        if (method == "GET" && path == "/health") {
            send_http(fd, 200, "OK", "application/json", st->health_json());
            return;
        }
        if (method == "GET" && path == "/metrics") {
            send_http(fd, 200, "OK", "text/plain; version=0.0.4", st->metrics_text());
            return;
        }
        if (method == "POST" && path == "/v1/shutdown") {
            if (!st->allow_remote_shutdown && !peer_is_local(fd)) {
                send_http(fd, 403, "Forbidden", "application/json", "{\"error\":\"remote shutdown forbidden\"}");
                return;
            }
            g_shutdown.store(true);
            st->push_cmd({ServerCmd::STOP, nullptr, "", 0});
            send_http(fd, 200, "OK", "application/json", "{\"ok\":true}");
            return;
        }
        if (method == "POST" && path == "/v1/cancel") {
            GenerateBody gb;
            std::string err;
            if (!parse_top_object(body, gb, err) || gb.request_id.empty()) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"missing request_id\"}");
                return;
            }
            st->push_cmd({ServerCmd::CANCEL, nullptr, gb.request_id, 0});
            send_http(fd, 200, "OK", "application/json", "{\"ok\":true}");
            return;
        }
        if (method == "POST" && path == "/v1/project/clear") {
            GenerateBody gb;
            std::string err;
            if (!parse_top_object(body, gb, err)) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"bad json\"}");
                return;
            }
            st->push_cmd({ServerCmd::CLEAR_PROJECT, nullptr, gb.project_id, 0});
            send_http(fd, 200, "OK", "application/json", "{\"ok\":true}");
            return;
        }
        if (method == "POST" && path == "/v1/project/partition") {
            GenerateBody gb;
            std::string err;
            if (!parse_top_object(body, gb, err) || gb.project_id.empty() || gb.reserved_pages < 0) {
                send_http(fd, 400, "Bad Request", "application/json",
                          "{\"error\":\"invalid project_id or reserved_pages\"}");
                return;
            }
            st->push_cmd({ServerCmd::REGISTER_PARTITION, nullptr, gb.project_id, gb.reserved_pages});
            send_http(fd, 200, "OK", "application/json", "{\"ok\":true}");
            return;
        }
        if (method == "POST" && path == "/v1/suffix/ingest") {
            GenerateBody gb;
            std::string err;
            if (!parse_top_object(body, gb, err) || gb.token_ids.empty()) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"missing token_ids\"}");
                return;
            }
            ServerCmd cmd{};
            cmd.kind = ServerCmd::INGEST_SUFFIX;
            cmd.suffix_tokens.reserve(gb.token_ids.size());
            for (int64_t tid : gb.token_ids) {
                if (tid >= 0 && tid < zl::VOCAB_SIZE) cmd.suffix_tokens.push_back(static_cast<int32_t>(tid));
            }
            std::size_t n_in = cmd.suffix_tokens.size();
            st->push_cmd(std::move(cmd));
            send_http(fd, 200, "OK", "application/json",
                      std::string("{\"ok\":true,\"ingested\":") + std::to_string(n_in) + "}");
            return;
        }
        if (method == "POST" && path == "/v1/generate") {
            if (!st->ready.load()) {
                send_http(fd, 503, "Service Unavailable", "application/json", "{\"error\":\"engine not ready\"}");
                return;
            }
            GenerateBody gb;
            std::string err;
            if (!parse_top_object(body, gb, err) || gb.prompt_ids.empty()) {
                send_http(fd, 400, "Bad Request", "application/json",
                          std::string("{\"error\":\"") + json_escape(err.empty() ? "empty prompt_ids" : err) + "\"}");
                return;
            }
            if (static_cast<int>(gb.prompt_ids.size()) + 1 > st->ecfg.max_ctx_tokens) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"prompt exceeds max_ctx_tokens\"}");
                return;
            }
            if (gb.max_new_tokens < 1) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"max_new_tokens must be >= 1\"}");
                return;
            }
            if (!std::isfinite(gb.temperature) || gb.temperature < 0.0f) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"temperature must be finite and >= 0\"}");
                return;
            }
            if (!std::isfinite(gb.min_p) || gb.min_p < 0.0f || gb.min_p > 1.0f) {
                send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"min_p must be finite and in [0, 1]\"}");
                return;
            }
            for (int64_t tid : gb.prompt_ids) {
                if (tid < 0 || tid >= zl::VOCAB_SIZE) {
                    send_http(fd, 400, "Bad Request", "application/json",
                              "{\"error\":\"prompt_ids token out of range [0, VOCAB_SIZE)\"}");
                    return;
                }
            }

            const uint64_t req_gen = g_req_seq.fetch_add(1);
            const std::string rid = gb.request_id.empty()
                ? ("req_cpp_" + std::to_string(req_gen))
                : gb.request_id;
            {
                std::lock_guard<std::mutex> lk(st->inflight_mu);
                if (!st->inflight_ids.emplace(rid, req_gen).second) {
                    send_http(fd, 409, "Conflict", "application/json", "{\"error\":\"duplicate active request_id\"}");
                    return;
                }
            }
            struct InflightGuard {
                std::shared_ptr<ServerState> s;
                std::string id;
                uint64_t gen;
                bool armed = true;
                ~InflightGuard() {
                    if (!armed) return;
                    std::lock_guard<std::mutex> lk(s->inflight_mu);
                    auto it = s->inflight_ids.find(id);
                    if (it != s->inflight_ids.end() && it->second == gen) {
                        s->inflight_ids.erase(it);
                    }
                }
            } inflight_guard{st, rid, req_gen, true};

            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(fd, hdr.data(), hdr.size())) return;

            auto sq = std::make_shared<StreamQueue>();
            auto req = std::make_shared<zl::GenerationRequest>();
            req->request_id = rid;
            req->prompt_ids = std::move(gb.prompt_ids);
            req->max_new_tokens = std::max(1, std::min(gb.max_new_tokens,
                                                       st->ecfg.max_ctx_tokens - static_cast<int>(req->prompt_ids.size())));
            req->project_id = gb.project_id.empty() ? "default" : gb.project_id;
            req->system_prompt = std::move(gb.system_prompt);
            req->available_tools_json = std::move(gb.available_tools_json);
            req->reasoning_effort = gb.reasoning_effort.empty() ? "high" : gb.reasoning_effort;
            req->temperature = gb.temperature;
            req->min_p = gb.min_p;
            req->seed = gb.seed;
            req->eos_token_ids = gb.eos_token_ids.empty() ? std::vector<int64_t>{zl::TOK_EOS} : gb.eos_token_ids;
            req->think_budget = gb.think_budget;
            req->priority = gb.priority;
            req->grace_tokens_max = gb.grace_tokens;
            req->prefix_checkpoint_tokens = gb.prefix_checkpoint_tokens;
            req->force_tier3_checkpoint = gb.tier3_checkpoint;
            req->json_mode = gb.json_mode;
            req->json_schema_keys = std::move(gb.json_schema_keys);
            req->include_gdp_health = gb.include_gdp_health;
            req->on_token = [sq](int64_t tid) {
                {
                    std::lock_guard<std::mutex> lk(sq->mu);
                    sq->q.push_back({StreamEvent::TOKEN, tid, {}});
                }
                sq->cv.notify_one();
            };
            req->on_done = [sq, st, rid, req_gen](const zl::DoneInfo& di) {
                {
                    std::lock_guard<std::mutex> lk(st->inflight_mu);
                    auto it = st->inflight_ids.find(rid);
                    if (it != st->inflight_ids.end() && it->second == req_gen) {
                        st->inflight_ids.erase(it);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(sq->mu);
                    sq->q.push_back({StreamEvent::DONE, 0, di});
                    sq->finished = true;
                }
                sq->cv.notify_one();
            };
            if (!st->try_push_submit({ServerCmd::SUBMIT, req, "", 0, false, {}})) {
                std::string err_line = "data: {\"k\":\"e\",\"err\":\"engine worker stopped\"}\n\n";
                send_all(fd, err_line.data(), err_line.size());
                return;
            }
            // Strict ownership transfer: from here on ONLY req->on_done may erase (rid, req_gen).
            inflight_guard.armed = false;

            bool done = false;
            while (!done && !g_shutdown.load()) {
                std::deque<StreamEvent> local;
                {
                    std::unique_lock<std::mutex> lk(sq->mu);
                    if (sq->q.empty() && !sq->finished) {
                        sq->cv.wait_for(lk, std::chrono::milliseconds(200));
                    }
                    local.swap(sq->q);
                }
                if (local.empty()) {
                    struct pollfd pfd{};
                    pfd.fd = fd;
                    pfd.events = POLLRDHUP | POLLHUP | POLLERR;
                    if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
                        st->push_cmd({ServerCmd::CANCEL, nullptr, rid, 0, true, req});
                        return;
                    }
                    continue;
                }
                std::string out_buf;
                out_buf.reserve(local.size() * 32 + 64);
                for (const auto& ev : local) {
                    if (ev.kind == StreamEvent::TOKEN) {
                        out_buf += "data: {\"k\":\"t\",\"id\":";
                        out_buf += std::to_string(ev.tok);
                        out_buf += "}\n\n";
                    } else {
                        const auto& d = ev.done;
                        std::ostringstream oss;
                        if (!d.error.empty()) {
                            oss << "data: {\"k\":\"e\",\"err\":\"" << json_escape(d.error) << "\"}\n\n";
                        } else {
                            oss << std::fixed << std::setprecision(2)
                                << "data: {\"k\":\"d\",\"pt\":" << d.prompt_tokens
                                << ",\"ct\":" << d.cached_tokens
                                << ",\"ot\":" << d.output_tokens
                                << ",\"ttft_ms\":" << d.ttft_ms
                                << ",\"prefill_ms\":" << d.prefill_ms
                                << ",\"decode_ms\":" << d.decode_ms
                                << ",\"spec_steps\":" << d.spec_steps
                                << ",\"cancel\":" << (d.cancelled ? "true" : "false")
                                << ",\"max\":" << (d.hit_max_tokens ? "true" : "false")
                                << ",\"thinking_truncated\":" << (d.thinking_truncated ? "true" : "false")
                                << ",\"loop_breaker\":" << (d.loop_breaker_triggered ? "true" : "false")
                                << ",\"grace_used\":" << d.grace_tokens_used;
                            if (d.has_gdp_health) {
                                oss << ",\"gdp_health\":{\"ssm_finite\":" << (d.gdp_health.ssm_finite ? "true" : "false")
                                    << ",\"ssm_rms\":" << std::setprecision(6) << d.gdp_health.ssm_rms
                                    << ",\"ssm_max_abs\":" << std::setprecision(4) << d.gdp_health.ssm_max_abs << "}";
                            }
                            oss << "}\n\n";
                        }
                        out_buf += oss.str();
                        done = true;
                        break;
                    }
                }
                if (!out_buf.empty() && !send_all(fd, out_buf.data(), out_buf.size())) {
                    if (!done) st->push_cmd({ServerCmd::CANCEL, nullptr, rid, 0, true, req});
                    return;
                }
            }
            return;
        }

        send_http(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
    } catch (const std::exception& e) {
        send_http(fd, 400, "Bad Request", "application/json",
                  std::string("{\"error\":\"") + json_escape(e.what()) + "\"}");
    } catch (...) {
        send_http(fd, 500, "Internal Server Error", "application/json", "{\"error\":\"internal server error\"}");
    }
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    auto st = std::make_shared<ServerState>();
    st->ecfg.prefill_chunk_size = 2048;
    st->interleave_chunk_tokens = 2048;
    std::string host = "127.0.0.1";
    int port = 8001;
    std::string unix_socket;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--zlbin") st->ecfg.zlbin_path = need("--zlbin");
        else if (a == "--kv-mode") {
            std::string m = need("--kv-mode");
            st->ecfg.kv_mode = (m == "zl2") ? zl::KVMode::ZL2 : zl::KVMode::FP8;
        } else if (a == "--max-ctx") st->ecfg.max_ctx_tokens = std::stoi(need("--max-ctx"));
        else if (a == "--max-slots") st->ecfg.max_active_slots = std::stoi(need("--max-slots"));
        else if (a == "--max-pages") st->ecfg.max_pages = std::stoi(need("--max-pages"));
        else if (a == "--chunk-size") {
            int cs = std::stoi(need("--chunk-size"));
            st->ecfg.prefill_chunk_size = cs;
            st->interleave_chunk_tokens = cs;
        } else if (a == "--decode-steps-per-chunk") st->decode_steps_per_chunk = std::stoi(need("--decode-steps-per-chunk"));
        else if (a == "--spec") {
            bool on = std::stoi(need("--spec")) != 0;
            st->enable_spec = on;
            st->ecfg.enable_speculative = on;
        } else if (a == "--spec-mode") st->spec_mode = need("--spec-mode");
        else if (a == "--spec-max-batch") st->spec_max_batch = std::stoi(need("--spec-max-batch"));
        else if (a == "--profile") st->profile = need("--profile");
        else if (a == "--soft-max-active") st->soft_max_active = std::stoi(need("--soft-max-active"));
        else if (a == "--reservation-decay-s") st->reservation_decay_s = std::stod(need("--reservation-decay-s"));
        else if (a == "--tier3-dir") st->ecfg.tier3_dir = need("--tier3-dir");
        else if (a == "--tier3-slab-gb") st->ecfg.tier3_slab_gb = std::stoi(need("--tier3-slab-gb"));
        else if (a == "--tier3-min-tokens") st->ecfg.tier3_min_tokens = std::stoi(need("--tier3-min-tokens"));
        else if (a == "--tokenizer-sha256") st->ecfg.tokenizer_sha256 = need("--tokenizer-sha256");
        else if (a == "--vocab-pieces") st->ecfg.vocab_pieces_path = need("--vocab-pieces");
        else if (a == "--load-shortlist") st->ecfg.load_shortlist = std::stoi(need("--load-shortlist")) != 0;
        else if (a == "--load-mtp") st->ecfg.load_mtp = std::stoi(need("--load-mtp")) != 0;
        else if (a == "--host") host = need("--host");
        else if (a == "--port") port = std::stoi(need("--port"));
        else if (a == "--unix-socket") unix_socket = need("--unix-socket");
        else if (a == "--model-id") st->model_id = need("--model-id");
        else if (a == "--allow-remote-shutdown") st->allow_remote_shutdown = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    int listen_fd = -1;
    if (!unix_socket.empty()) {
        struct sockaddr_un addr{};
        if (unix_socket.size() >= sizeof(addr.sun_path)) {
            std::fprintf(stderr, "--unix-socket path too long (%zu >= %zu)\n",
                         unix_socket.size(), sizeof(addr.sun_path));
            return 2;
        }
        ::unlink(unix_socket.c_str());
        listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd < 0) { std::perror("socket"); return 1; }
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, unix_socket.c_str(), unix_socket.size() + 1);
        if (::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
            std::perror("bind unix"); ::close(listen_fd); return 1;
        }
        if (::chmod(unix_socket.c_str(), 0600) != 0) {
            std::perror("chmod unix");
        }
    } else {
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) { std::perror("socket"); return 1; }
        int opt = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            std::fprintf(stderr, "Invalid --host IP: %s\n", host.c_str());
            ::close(listen_fd);
            return 1;
        }
        if (::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
            std::perror("bind tcp"); ::close(listen_fd); return 1;
        }
    }
    if (::listen(listen_fd, 64) < 0) {
        std::perror("listen"); ::close(listen_fd); return 1;
    }

    std::thread gpu_thr(gpu_worker_main, st);

    while (!g_shutdown.load()) {
        struct pollfd pfd{};
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        int rc = ::poll(&pfd, 1, 200);
        if (rc <= 0) continue;
        int cfd = ::accept(listen_fd, nullptr, nullptr);
        if (cfd < 0) continue;
        struct timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (unix_socket.empty()) {
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        }
        std::thread(handle_client, cfd, st).detach();
    }

    ::close(listen_fd);
    if (!unix_socket.empty()) ::unlink(unix_socket.c_str());
    st->push_cmd({ServerCmd::STOP, nullptr, "", 0});
    if (gpu_thr.joinable()) gpu_thr.join();
    return 0;
}
