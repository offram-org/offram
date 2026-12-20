#include "offram_http.hpp"

#include "offram_edition.hpp"
#include "offram_json.hpp"
#include "offram_models.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>
#include <locale>
#include <sstream>
#include <unordered_set>

namespace offram {

namespace {

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidNativeSocket = INVALID_SOCKET;

NativeSocket to_native(uintptr_t s) {
    return static_cast<NativeSocket>(s);
}

uintptr_t from_native(NativeSocket s) {
    return static_cast<uintptr_t>(s);
}

struct WsaInitGuard {
    bool ok = false;
    WsaInitGuard() {
        WSADATA wsa{};
        ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaInitGuard() {
        if (ok) {
            WSACleanup();
        }
    }
};

bool ensure_network_init() {
    static WsaInitGuard guard;
    return guard.ok;
}

void close_native_socket(NativeSocket s) {
    if (s != INVALID_SOCKET) {
        closesocket(s);
    }
}

void shutdown_native_socket(NativeSocket s) {
    if (s != INVALID_SOCKET) {
        ::shutdown(s, SD_BOTH);
    }
}

void set_socket_timeouts(NativeSocket s, int timeout_ms) {
    DWORD tv = static_cast<DWORD>(timeout_ms);
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}

void set_tcp_nodelay(NativeSocket s) {
    int yes = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&yes), sizeof(yes));
}

int sock_recv(NativeSocket s, char* buf, size_t len) {
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(std::numeric_limits<int>::max())));
    return recv(s, buf, chunk, 0);
}

int sock_send(NativeSocket s, const char* buf, size_t len) {
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(std::numeric_limits<int>::max())));
    return send(s, buf, chunk, 0);
}

long long sock_recv_deadline(NativeSocket s,
                             char* buf,
                             size_t len,
                             std::chrono::steady_clock::time_point deadline) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return -2;
    long long rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (rem_ms <= 0) rem_ms = 1;

    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(s, &rfds);
    struct timeval tv{};
    tv.tv_sec = static_cast<long>(rem_ms / 1000);
    tv.tv_usec = static_cast<long>((rem_ms % 1000) * 1000);
    const int sel = select(0, &rfds, nullptr, nullptr, &tv);
    if (sel == 0) return -2;
    if (sel < 0) return -1;
    return static_cast<long long>(sock_recv(s, buf, len));
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidNativeSocket = -1;

NativeSocket to_native(int s) {
    return s;
}

int from_native(NativeSocket s) {
    return s;
}

bool ensure_network_init() {
    static std::once_flag once;
    std::call_once(once, []() {
        std::signal(SIGPIPE, SIG_IGN);
    });
    return true;
}

void close_native_socket(NativeSocket s) {
    if (s >= 0) {
        ::close(s);
    }
}

void shutdown_native_socket(NativeSocket s) {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
    }
}

void set_socket_timeouts(NativeSocket s, int timeout_ms) {
    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void set_tcp_nodelay(NativeSocket s) {
    int yes = 1;
    ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
}

ssize_t sock_recv(NativeSocket s, char* buf, size_t len) {
    while (true) {
        ssize_t n = ::recv(s, buf, len, 0);
        if (n < 0 && errno == EINTR) continue;
        return n;
    }
}

ssize_t sock_send(NativeSocket s, const char* buf, size_t len) {
    while (true) {
        ssize_t n = ::send(s, buf, len, 0);
        if (n < 0 && errno == EINTR) continue;
        return n;
    }
}

long long sock_recv_deadline(NativeSocket s,
                             char* buf,
                             size_t len,
                             std::chrono::steady_clock::time_point deadline) {
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return -2;
        long long rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        if (rem_ms <= 0) rem_ms = 1;
        const int timeout_ms = static_cast<int>(std::min<long long>(rem_ms, std::numeric_limits<int>::max()));

        struct pollfd pfd{};
        pfd.fd = s;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) return -2;
        return static_cast<long long>(sock_recv(s, buf, len));
    }
}
#endif

constexpr size_t kMaxHeaderBytes = 64ULL * 1024ULL;
constexpr size_t kMaxBodyBytes = 16ULL * 1024ULL * 1024ULL;
constexpr int kHeaderTimeoutMs = 5000;
constexpr int kClientTimeoutMs = 30000;

std::atomic<uint64_t> g_completion_seq{1};

bool send_all(NativeSocket s, std::string_view data) {
    size_t sent = 0;
    while (sent < data.size()) {
        auto n = sock_send(s, data.data() + sent, data.size() - sent);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string trim_ws(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

const char* http_reason_phrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 507: return "Insufficient Storage";
        default:  return "Error";
    }
}

std::string build_cors_headers(std::string_view cors_origin) {
    if (cors_origin.empty()) return {};
    std::string out;
    out.reserve(cors_origin.size() + 192);
    out += "Access-Control-Allow-Origin: ";
    out.append(cors_origin);
    out += "\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    return out;
}

void send_http_response(NativeSocket s,
                        int status,
                        std::string_view content_type,
                        std::string_view body,
                        std::string_view cors_origin,
                        std::string_view extra_headers = {}) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << ' ' << http_reason_phrase(status) << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << build_cors_headers(cors_origin);
    if (!extra_headers.empty()) {
        hdr << extra_headers;
        if (extra_headers.back() != '\n') {
            hdr << "\r\n";
        }
    }
    hdr << "Connection: close\r\n"
        << "\r\n";
    const std::string hdr_str = hdr.str();
    if (!send_all(s, hdr_str)) return;
    if (!body.empty()) {
        send_all(s, body);
    }
}

void send_json_error(NativeSocket s,
                     int status,
                     std::string_view message,
                     std::string_view cors_origin,
                     std::string_view type = "invalid_request_error",
                     std::string_view extra_headers = {}) {
    std::string body = "{\"error\":{\"message\":\"" + json_escape(message) +
                       "\",\"type\":\"" + json_escape(type) + "\"}}";
    send_http_response(s, status, "application/json", body, cors_origin, extra_headers);
}

void send_anthropic_error(NativeSocket s,
                          int status,
                          std::string_view message,
                          std::string_view cors_origin,
                          std::string_view type = "invalid_request_error") {
    std::string body = "{\"type\":\"error\",\"error\":{\"type\":\"" + json_escape(type) +
                       "\",\"message\":\"" + json_escape(message) + "\"}}";
    send_http_response(s, status, "application/json", body, cors_origin);
}

std::string format_double(double v, int precision = 2) {
    if (!std::isfinite(v)) v = 0.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
    return std::string(buf);
}

std::string iso8601_utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now) != 0) {
        return "1970-01-01T00:00:00Z";
    }
#else
    if (gmtime_r(&now, &utc) == nullptr) {
        return "1970-01-01T00:00:00Z";
    }
#endif
    char buf[80]{};
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
                  utc.tm_hour, utc.tm_min, utc.tm_sec);
    return std::string(buf);
}

std::string friendly_model_alias(const GgufSummary& m) {
    const std::string fname = std::filesystem::path(m.path).filename().string();
    return fname.empty() ? m.model_name : offram::friendly_model_alias(fname);
}

std::string serialize_json(const JsonValue& v) {
    switch (v.kind) {
        case JsonValue::Kind::Null:
            return "null";
        case JsonValue::Kind::Bool:
            return v.bool_val ? "true" : "false";
        case JsonValue::Kind::Number: {
            if (!std::isfinite(v.num_val)) return "null";
            if (v.num_val == 0.0) return "0";
            if (std::floor(v.num_val) == v.num_val &&
                v.num_val >= -9007199254740992.0 && v.num_val <= 9007199254740992.0) {
                return std::to_string(static_cast<int64_t>(v.num_val));
            }
            std::ostringstream oss;
            oss.imbue(std::locale::classic());
            oss.precision(15);
            oss << v.num_val;
            return oss.str();
        }
        case JsonValue::Kind::String:
            return "\"" + json_escape(v.str_val) + "\"";
        case JsonValue::Kind::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += serialize_json(v.arr_val[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonValue::Kind::Object: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                out.push_back('"');
                out += json_escape(v.obj_val[i].first);
                out += "\":";
                out += serialize_json(v.obj_val[i].second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

struct ToolDef {
    std::string name;
    std::string schema_json;
};

enum class ToolChoiceMode {
    Auto,
    None,
    Required,
    Function,
};

struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string function_name;
};

struct ExtractedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

bool parse_tools_from_json(const JsonValue* tools_v,
                           std::vector<ToolDef>& out_tools,
                           std::string& err) {
    out_tools.clear();
    if (tools_v == nullptr || tools_v->kind == JsonValue::Kind::Null) {
        return true;
    }
    if (tools_v->kind != JsonValue::Kind::Array) {
        err = "Field 'tools' must be an array";
        return false;
    }
    out_tools.reserve(tools_v->arr_val.size());
    for (const auto& item : tools_v->arr_val) {
        if (item.kind != JsonValue::Kind::Object) {
            err = "Each entry in 'tools' must be an object";
            return false;
        }
        const JsonValue* type_v = item.find("type");
        if (type_v == nullptr || type_v->kind != JsonValue::Kind::String || type_v->str_val != "function") {
            err = "Each tool must have 'type': 'function'";
            return false;
        }
        const JsonValue* fn_v = item.find("function");
        if (fn_v == nullptr || fn_v->kind != JsonValue::Kind::Object) {
            err = "Each tool must have a 'function' object";
            return false;
        }
        const JsonValue* name_v = fn_v->find("name");
        if (name_v == nullptr || name_v->kind != JsonValue::Kind::String || name_v->str_val.empty()) {
            err = "Each tool function must have a non-empty string 'name'";
            return false;
        }
        if (const JsonValue* desc_v = fn_v->find("description");
            desc_v != nullptr && desc_v->kind != JsonValue::Kind::Null && desc_v->kind != JsonValue::Kind::String) {
            err = "Tool function 'description' must be a string";
            return false;
        }
        if (const JsonValue* params_v = fn_v->find("parameters");
            params_v != nullptr && params_v->kind != JsonValue::Kind::Null && params_v->kind != JsonValue::Kind::Object) {
            err = "Tool function 'parameters' must be an object";
            return false;
        }
        out_tools.push_back(ToolDef{name_v->str_val, serialize_json(item)});
    }
    return true;
}

bool parse_tool_choice_from_json(const JsonValue* tc_v,
                                 ToolChoice& out_tc,
                                 std::string& err) {
    out_tc = ToolChoice{};
    if (tc_v == nullptr || tc_v->kind == JsonValue::Kind::Null) {
        return true;
    }
    if (tc_v->kind == JsonValue::Kind::String) {
        if (tc_v->str_val == "auto") {
            out_tc.mode = ToolChoiceMode::Auto;
            return true;
        }
        if (tc_v->str_val == "none") {
            out_tc.mode = ToolChoiceMode::None;
            return true;
        }
        if (tc_v->str_val == "required") {
            out_tc.mode = ToolChoiceMode::Required;
            return true;
        }
        err = "Field 'tool_choice' string must be 'none', 'auto', or 'required'";
        return false;
    }
    if (tc_v->kind == JsonValue::Kind::Object) {
        const JsonValue* type_v = tc_v->find("type");
        if (type_v == nullptr || type_v->kind != JsonValue::Kind::String || type_v->str_val != "function") {
            err = "Field 'tool_choice' object must have 'type': 'function'";
            return false;
        }
        const JsonValue* fn_v = tc_v->find("function");
        if (fn_v == nullptr || fn_v->kind != JsonValue::Kind::Object) {
            err = "Field 'tool_choice' object must have a 'function' object";
            return false;
        }
        const JsonValue* name_v = fn_v->find("name");
        if (name_v == nullptr || name_v->kind != JsonValue::Kind::String || name_v->str_val.empty()) {
            err = "Field 'tool_choice.function.name' must be a non-empty string";
            return false;
        }
        out_tc.mode = ToolChoiceMode::Function;
        out_tc.function_name = name_v->str_val;
        return true;
    }
    err = "Field 'tool_choice' must be a string or function selector object";
    return false;
}

std::string build_tools_system_instruction(const std::vector<ToolDef>& tools, const ToolChoice& tc) {
    std::ostringstream oss;
    oss << "# Tools\n\n"
        << "You may call one or more functions to assist with the user query.\n\n"
        << "You are provided with function signatures within <tools></tools> XML tags:\n"
        << "<tools>\n";
    for (const auto& t : tools) {
        oss << t.schema_json << '\n';
    }
    oss << "</tools>\n\n"
        << "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        << "<tool_call>\n"
        << "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        << "</tool_call>";
    if (tc.mode == ToolChoiceMode::Required) {
        oss << "\n\nYou MUST call at least one function from <tools> in your response using <tool_call>...</tool_call>.";
    } else if (tc.mode == ToolChoiceMode::Function) {
        oss << "\n\nYou MUST call the function \"" << tc.function_name
            << "\" using <tool_call>{\"name\":\"" << json_escape(tc.function_name)
            << "\",\"arguments\":{...}}</tool_call>.";
    }
    return oss.str();
}

void inject_tools_into_messages(std::vector<ChatMessage>& messages,
                                const std::vector<ToolDef>& tools,
                                const ToolChoice& tc) {
    const std::string block = build_tools_system_instruction(tools, tc);
    for (auto& m : messages) {
        if (m.role == "system") {
            if (!m.content.empty()) m.content += "\n\n";
            m.content += block;
            return;
        }
    }
    messages.insert(messages.begin(), ChatMessage{"system", block});
}

bool try_parse_tool_call_body(std::string_view inner,
                              std::string_view call_id,
                              ExtractedToolCall& out) {
    const std::string trimmed = trim_ws(inner);
    if (trimmed.empty()) return false;
    JsonValue parsed;
    if (!parse_json(trimmed, parsed) || parsed.kind != JsonValue::Kind::Object) {
        return false;
    }
    const JsonValue* name_v = parsed.find("name");
    if (name_v == nullptr || name_v->kind != JsonValue::Kind::String || name_v->str_val.empty()) {
        return false;
    }
    std::string args_str = "{}";
    if (const JsonValue* arg_v = parsed.find("arguments");
        arg_v != nullptr && arg_v->kind != JsonValue::Kind::Null) {
        args_str = (arg_v->kind == JsonValue::Kind::String) ? arg_v->str_val : serialize_json(*arg_v);
    }
    out = ExtractedToolCall{std::string(call_id), name_v->str_val, std::move(args_str)};
    return true;
}

void extract_tool_calls(std::string_view text,
                        const std::string& id_prefix,
                        std::vector<ExtractedToolCall>& out_calls,
                        std::string& out_remaining) {
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    out_calls.clear();
    out_remaining.clear();
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t open_pos = text.find(kOpen, pos);
        if (open_pos == std::string_view::npos) {
            out_remaining.append(text.substr(pos));
            break;
        }
        const size_t body_pos = open_pos + kOpen.size();
        const size_t close_pos = text.find(kClose, body_pos);
        if (close_pos == std::string_view::npos) {
            out_remaining.append(text.substr(pos));
            break;
        }
        out_remaining.append(text.substr(pos, open_pos - pos));
        const std::string_view inner = text.substr(body_pos, close_pos - body_pos);
        const std::string call_id = id_prefix + "_" + std::to_string(out_calls.size());
        ExtractedToolCall tc;
        if (try_parse_tool_call_body(inner, call_id, tc)) {
            out_calls.push_back(std::move(tc));
        } else {
            out_remaining.append(text.substr(open_pos, (close_pos + kClose.size()) - open_pos));
        }
        pos = close_pos + kClose.size();
    }
}

std::string normalize_tool_input_json(std::string_view raw_args) {
    JsonValue parsed;
    if (parse_json(trim_ws(raw_args), parsed) && parsed.kind == JsonValue::Kind::Object) {
        return serialize_json(parsed);
    }
    return "{}";
}

struct ToolCallStreamParser {
    static constexpr std::string_view kOpen = "<tool_call>";
    static constexpr std::string_view kClose = "</tool_call>";
    static constexpr size_t kMaxToolTagBuf = 65536;

    std::string buf;
    bool in_tag = false;
    size_t tool_idx = 0;
    std::string call_id_prefix;

    template <typename EmitText, typename EmitTool>
    bool push(std::string_view delta, EmitText&& emit_text, EmitTool&& emit_tool) {
        buf.append(delta);
        while (!buf.empty()) {
            if (!in_tag) {
                const size_t open_pos = buf.find(kOpen);
                if (open_pos != std::string::npos) {
                    if (!emit_text(std::string_view(buf.data(), open_pos))) {
                        return false;
                    }
                    buf.erase(0, open_pos + kOpen.size());
                    in_tag = true;
                    continue;
                }
                size_t hold = 0;
                const size_t max_check = std::min(buf.size(), kOpen.size() - 1);
                for (size_t len = max_check; len > 0; --len) {
                    if (buf.compare(buf.size() - len, len, kOpen.data(), len) == 0) {
                        hold = len;
                        break;
                    }
                }
                const size_t safe_len = buf.size() - hold;
                if (safe_len > 0) {
                    if (!emit_text(std::string_view(buf.data(), safe_len))) {
                        return false;
                    }
                    buf.erase(0, safe_len);
                }
                break;
            } else {
                const size_t close_pos = buf.find(kClose);
                const size_t nested_open = buf.find(kOpen);
                if (nested_open != std::string::npos &&
                    (close_pos == std::string::npos || nested_open < close_pos)) {
                    std::string raw_prefix;
                    raw_prefix.reserve(kOpen.size() + nested_open);
                    raw_prefix.append(kOpen);
                    raw_prefix.append(buf, 0, nested_open);
                    if (!emit_text(raw_prefix)) {
                        return false;
                    }
                    buf.erase(0, nested_open + kOpen.size());
                    continue;
                }
                if (close_pos == std::string::npos) {
                    if (buf.size() > kMaxToolTagBuf) {
                        std::string raw_prefix;
                        raw_prefix.reserve(kOpen.size() + buf.size());
                        raw_prefix.append(kOpen);
                        raw_prefix.append(buf);
                        if (!emit_text(raw_prefix)) {
                            return false;
                        }
                        buf.clear();
                        in_tag = false;
                    }
                    break;
                }
                const std::string_view inner(buf.data(), close_pos);
                const std::string call_id = call_id_prefix + "_" + std::to_string(tool_idx);
                ExtractedToolCall tc;
                if (try_parse_tool_call_body(inner, call_id, tc)) {
                    if (!emit_tool(tool_idx, tc)) {
                        return false;
                    }
                    ++tool_idx;
                } else {
                    std::string raw_tag;
                    raw_tag.reserve(kOpen.size() + close_pos + kClose.size());
                    raw_tag.append(kOpen);
                    raw_tag.append(inner);
                    raw_tag.append(kClose);
                    if (!emit_text(raw_tag)) {
                        return false;
                    }
                }
                buf.erase(0, close_pos + kClose.size());
                in_tag = false;
            }
        }
        return true;
    }

    template <typename EmitText>
    bool flush(EmitText&& emit_text) {
        if (buf.empty() && !in_tag) {
            return true;
        }
        if (in_tag) {
            buf.insert(0, kOpen);
        }
        const bool ok = emit_text(buf);
        buf.clear();
        in_tag = false;
        return ok;
    }
};

struct StopSequenceFilter {
    std::vector<std::string> sequences;
    size_t max_len = 0;
    std::string pending;
    std::string matched;
    bool stopped = false;

    void init(std::vector<std::string> seqs) {
        sequences.clear();
        max_len = 0;
        pending.clear();
        matched.clear();
        stopped = false;
        for (auto& s : seqs) {
            if (!s.empty()) {
                max_len = std::max(max_len, s.size());
                sequences.push_back(std::move(s));
            }
        }
    }

    // Returns false if downstream emit failed OR if a stop sequence matched (check `stopped`).
    template <typename EmitFn>
    bool push(std::string_view delta, EmitFn&& emit_fn) {
        if (sequences.empty()) {
            return emit_fn(delta);
        }
        if (stopped) {
            return false;
        }
        pending.append(delta);
        size_t best_pos = std::string::npos;
        const std::string* best_seq = nullptr;
        for (const auto& s : sequences) {
            const size_t p = pending.find(s);
            if (p != std::string::npos && (p < best_pos || (p == best_pos && best_seq && s.size() > best_seq->size()))) {
                best_pos = p;
                best_seq = &s;
            }
        }
        if (best_pos != std::string::npos) {
            if (best_pos > 0) {
                if (!emit_fn(std::string_view(pending.data(), best_pos))) {
                    pending.clear();
                    return false;
                }
            }
            matched = *best_seq;
            stopped = true;
            pending.clear();
            return false;
        }
        size_t hold = 0;
        const size_t check_cap = std::min(pending.size(), max_len > 0 ? max_len - 1 : 0);
        for (size_t len = check_cap; len > 0; --len) {
            const std::string_view tail(pending.data() + pending.size() - len, len);
            bool is_prefix = false;
            for (const auto& s : sequences) {
                if (s.size() > len && s.compare(0, len, tail) == 0) {
                    is_prefix = true;
                    break;
                }
            }
            if (is_prefix) {
                hold = len;
                break;
            }
        }
        const size_t safe_len = pending.size() - hold;
        if (safe_len > 0) {
            if (!emit_fn(std::string_view(pending.data(), safe_len))) {
                pending.clear();
                return false;
            }
            pending.erase(0, safe_len);
        }
        return true;
    }

    template <typename EmitFn>
    bool flush(EmitFn&& emit_fn) {
        if (stopped || pending.empty()) {
            pending.clear();
            return true;
        }
        const bool ok = emit_fn(pending);
        pending.clear();
        return ok;
    }
};

std::string format_tool_calls_json_array(const std::vector<ExtractedToolCall>& calls) {
    std::ostringstream oss;
    oss << '[';
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) oss << ',';
        oss << "{\"id\":\"" << json_escape(calls[i].id) << "\""
            << ",\"type\":\"function\""
            << ",\"function\":{\"name\":\"" << json_escape(calls[i].name) << "\""
            << ",\"arguments\":\"" << json_escape(calls[i].arguments) << "\"}}";
    }
    oss << ']';
    return oss.str();
}

bool extract_text_blocks(const JsonValue* val,
                         std::string& out,
                         const char* field_name,
                         bool allow_string,
                         std::string& err) {
    out.clear();
    if (val == nullptr || val->kind == JsonValue::Kind::Null) {
        return true;
    }
    if (allow_string && val->kind == JsonValue::Kind::String) {
        out = val->str_val;
        return true;
    }
    if (val->kind != JsonValue::Kind::Array) {
        err = std::string("Field '") + field_name + (allow_string ? "' must be a string or array" : "' must be an array");
        return false;
    }
    for (const auto& blk : val->arr_val) {
        if (blk.kind != JsonValue::Kind::Object) {
            err = std::string("Each block in '") + field_name + "' must be an object";
            return false;
        }
        const JsonValue* type_v = blk.find("type");
        if (type_v == nullptr || type_v->kind != JsonValue::Kind::String || type_v->str_val != "text") {
            err = std::string("Each block in '") + field_name + "' must have 'type': 'text'";
            return false;
        }
        const JsonValue* text_v = blk.find("text");
        if (text_v == nullptr || text_v->kind != JsonValue::Kind::String) {
            err = std::string("Each text block in '") + field_name + "' must have a string 'text'";
            return false;
        }
        if (!out.empty()) out.push_back('\n');
        out += text_v->str_val;
    }
    return true;
}

bool parse_stop_sequences_from_json(const JsonValue* stop_v,
                                    const char* field_name,
                                    std::vector<std::string>& out,
                                    bool allow_single_string,
                                    std::string& err) {
    out.clear();
    if (stop_v == nullptr || stop_v->kind == JsonValue::Kind::Null) {
        return true;
    }
    if (allow_single_string && stop_v->kind == JsonValue::Kind::String) {
        if (!stop_v->str_val.empty()) {
            out.push_back(stop_v->str_val);
        }
        return true;
    }
    if (stop_v->kind != JsonValue::Kind::Array) {
        err = std::string("Field '") + field_name +
              (allow_single_string ? "' must be a string or an array of strings" : "' must be an array of strings");
        return false;
    }
    for (const auto& sv : stop_v->arr_val) {
        if (sv.kind != JsonValue::Kind::String) {
            err = std::string("Each entry in '") + field_name + "' must be a string";
            return false;
        }
        if (!sv.str_val.empty()) {
            out.push_back(sv.str_val);
        }
    }
    return true;
}

bool parse_messages_from_json(const JsonValue* msgs_val,
                              std::vector<ChatMessage>& messages,
                              std::string& err) {
    if (msgs_val == nullptr || msgs_val->kind != JsonValue::Kind::Array || msgs_val->arr_val.empty()) {
        err = "Field 'messages' must be a non-empty array";
        return false;
    }

    messages.clear();
    messages.reserve(msgs_val->arr_val.size());
    for (const auto& item : msgs_val->arr_val) {
        if (item.kind != JsonValue::Kind::Object) {
            err = "Each entry in 'messages' must be an object";
            return false;
        }
        const JsonValue* role_v = item.find("role");
        const JsonValue* content_v = item.find("content");
        if (role_v == nullptr || role_v->kind != JsonValue::Kind::String || role_v->str_val.empty()) {
            err = "Each message must have a non-empty string 'role'";
            return false;
        }
        const std::string& role = role_v->str_val;
        if (role == "__offram_raw_prompt__") {
            err = "Reserved message 'role'";
            return false;
        }
        const JsonValue* tc_v = item.find("tool_calls");
        const bool has_tool_calls = (tc_v != nullptr && tc_v->kind != JsonValue::Kind::Null);

        std::string content;
        if (content_v != nullptr && content_v->kind == JsonValue::Kind::String) {
            content = content_v->str_val;
        } else if (content_v != nullptr && content_v->kind == JsonValue::Kind::Array) {
            if (!extract_text_blocks(content_v, content, "content", false, err)) {
                return false;
            }
        } else if (role == "assistant" &&
                   ((content_v != nullptr && content_v->kind == JsonValue::Kind::Null) ||
                    (content_v == nullptr && has_tool_calls && tc_v->kind == JsonValue::Kind::Array))) {
            content.clear();
        } else if (role == "tool" && content_v != nullptr && content_v->kind == JsonValue::Kind::Null) {
            content.clear();
        } else {
            err = "Each message must have a string or array 'content'";
            return false;
        }

        if (role == "assistant" && has_tool_calls) {
            if (tc_v->kind != JsonValue::Kind::Array) {
                err = "Field 'tool_calls' in assistant message must be an array";
                return false;
            }
            for (const auto& tc_item : tc_v->arr_val) {
                if (tc_item.kind != JsonValue::Kind::Object) {
                    err = "Each entry in 'tool_calls' must be an object";
                    return false;
                }
                if (const JsonValue* t_v = tc_item.find("type");
                    t_v != nullptr && t_v->kind != JsonValue::Kind::Null &&
                    (t_v->kind != JsonValue::Kind::String || t_v->str_val != "function")) {
                    err = "Each tool_call must have 'type': 'function'";
                    return false;
                }
                const JsonValue* fn_v = tc_item.find("function");
                if (fn_v == nullptr || fn_v->kind != JsonValue::Kind::Object) {
                    err = "Each tool_call must have a 'function' object";
                    return false;
                }
                const JsonValue* name_v = fn_v->find("name");
                if (name_v == nullptr || name_v->kind != JsonValue::Kind::String || name_v->str_val.empty()) {
                    err = "Each tool_call function must have a non-empty string 'name'";
                    return false;
                }
                std::string args_json = "{}";
                if (const JsonValue* arg_v = fn_v->find("arguments");
                    arg_v != nullptr && arg_v->kind != JsonValue::Kind::Null) {
                    if (arg_v->kind == JsonValue::Kind::String) {
                        JsonValue parsed_args;
                        if (parse_json(arg_v->str_val, parsed_args)) {
                            args_json = serialize_json(parsed_args);
                        } else {
                            args_json = serialize_json(*arg_v);
                        }
                    } else {
                        args_json = serialize_json(*arg_v);
                    }
                }
                if (!content.empty()) content.push_back('\n');
                content += "<tool_call>\n{\"name\":\"" + json_escape(name_v->str_val) +
                           "\",\"arguments\":" + args_json + "}\n</tool_call>";
            }
        }

        if (role == "tool") {
            messages.push_back(ChatMessage{"user", "<tool_response>\n" + content + "\n</tool_response>"});
        } else {
            messages.push_back(ChatMessage{role, std::move(content)});
        }
    }
    return true;
}

bool parse_predict_limit(const JsonValue& obj,
                         const char* key,
                         bool allow_minus_one,
                         int& out_max_tokens,
                         std::string& err) {
    const JsonValue* v = obj.find(key);
    if (!v || v->kind == JsonValue::Kind::Null) {
        return true;
    }
    const bool ok_num = v->kind == JsonValue::Kind::Number && std::isfinite(v->num_val) &&
                        std::floor(v->num_val) == v->num_val;
    if (!ok_num) {
        err = allow_minus_one
            ? (std::string("Field '") + key + "' must be -1 or an integer in [0, 1048576]")
            : (std::string("Field '") + key + "' must be an integer in [0, 1048576]");
        return false;
    }
    if (allow_minus_one && v->num_val == -1.0) {
        out_max_tokens = 4096;
        return true;
    }
    if (v->num_val < 0.0 || v->num_val > 1048576.0) {
        err = allow_minus_one
            ? (std::string("Field '") + key + "' must be -1 or an integer in [0, 1048576]")
            : (std::string("Field '") + key + "' must be an integer in [0, 1048576]");
        return false;
    }
    out_max_tokens = static_cast<int>(v->num_val);
    return true;
}

bool parse_sampling_object(const JsonValue& obj,
                           bool is_top_level,
                           SamplingParams& sp,
                           std::string& err) {
    if (const JsonValue* v = obj.find("temperature"); v && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Number || !std::isfinite(v->num_val) ||
            v->num_val < 0.0 || v->num_val > 100.0) {
            err = "Field 'temperature' must be a finite number in [0.0, 100.0]";
            return false;
        }
        sp.temperature = static_cast<float>(v->num_val);
    }
    if (const JsonValue* v = obj.find("top_p"); v && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Number || !std::isfinite(v->num_val) ||
            v->num_val <= 0.0 || v->num_val > 1.0) {
            err = "Field 'top_p' must be a finite number in (0.0, 1.0]";
            return false;
        }
        const float f = static_cast<float>(v->num_val);
        if (!std::isfinite(f) || f <= 0.0f || f > 1.0f) {
            err = "Field 'top_p' must be a finite number in (0.0, 1.0]";
            return false;
        }
        sp.top_p = f;
    }
    if (const JsonValue* v = obj.find("top_k"); v && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Number || !std::isfinite(v->num_val) ||
            v->num_val < 0.0 || v->num_val > 1048576.0 || std::floor(v->num_val) != v->num_val) {
            err = "Field 'top_k' must be an integer in [0, 1048576]";
            return false;
        }
        sp.top_k = static_cast<int>(v->num_val);
    }
    if (const JsonValue* v = obj.find("repeat_penalty"); v && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Number || !std::isfinite(v->num_val) ||
            v->num_val <= 0.0 || v->num_val > 100.0) {
            err = "Field 'repeat_penalty' must be a finite number in (0.0, 100.0]";
            return false;
        }
        const float f = static_cast<float>(v->num_val);
        if (!std::isfinite(f) || f <= 0.0f) {
            err = "Field 'repeat_penalty' must be a finite number in (0.0, 100.0]";
            return false;
        }
        sp.repeat_penalty = f;
    }
    if (const JsonValue* v = obj.find("seed"); v && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Number || !std::isfinite(v->num_val) ||
            std::floor(v->num_val) != v->num_val) {
            err = "Field 'seed' must be an integer";
            return false;
        }
        const int64_t raw_seed = v->as_int(0);
        sp.seed = (raw_seed >= 0) ? static_cast<uint64_t>(raw_seed) : 0ULL;
    }
    if (!parse_predict_limit(obj, "num_predict", true, sp.max_tokens, err)) {
        return false;
    }
    if (is_top_level) {
        if (!parse_predict_limit(obj, "n_predict", true, sp.max_tokens, err)) {
            return false;
        }
        if (!parse_predict_limit(obj, "max_tokens", false, sp.max_tokens, err)) {
            return false;
        }
        if (!parse_predict_limit(obj, "max_completion_tokens", false, sp.max_tokens, err)) {
            return false;
        }
    }
    return true;
}

bool parse_sampling_from_json(const JsonValue& root, SamplingParams& sp, std::string& err) {
    if (const JsonValue* opts = root.find("options"); opts && opts->kind != JsonValue::Kind::Null) {
        if (opts->kind != JsonValue::Kind::Object) {
            err = "Field 'options' must be an object";
            return false;
        }
        if (!parse_sampling_object(*opts, false, sp, err)) {
            return false;
        }
    }
    return parse_sampling_object(root, true, sp, err);
}

std::string build_stream_headers(std::string_view content_type, std::string_view cors_origin) {
    std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: ";
    hdr.append(content_type);
    hdr += "\r\nCache-Control: no-cache\r\n";
    hdr += build_cors_headers(cors_origin);
    hdr += "Connection: close\r\n\r\n";
    return hdr;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::string credential; // Bearer token or x-api-key value, empty if absent
};

enum class ParseStatus {
    Ok,
    Closed,
    BadRequest,
    PayloadTooLarge,
    NotImplemented,
    Timeout,
};

ParseStatus read_http_request(NativeSocket s, HttpRequest& req) {
    const auto header_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kHeaderTimeoutMs);
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        const long long n = sock_recv_deadline(s, buf, sizeof(buf), header_deadline);
        if (n == 0) {
            return raw.empty() ? ParseStatus::Closed : ParseStatus::BadRequest;
        }
        if (n == -2) {
            return ParseStatus::Timeout;
        }
        if (n < 0) {
            return ParseStatus::BadRequest;
        }
        const size_t prev_len = raw.size();
        raw.append(buf, static_cast<size_t>(n));
        const size_t scan_from = (prev_len >= 3) ? (prev_len - 3) : 0;
        hdr_end = raw.find("\r\n\r\n", scan_from);
        if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) {
            return ParseStatus::BadRequest;
        }
    }

    if (hdr_end > kMaxHeaderBytes) {
        return ParseStatus::BadRequest;
    }

    const std::string_view hdr_block(raw.data(), hdr_end);
    const size_t first_crlf = hdr_block.find("\r\n");
    const std::string_view req_line = (first_crlf == std::string_view::npos)
        ? hdr_block
        : hdr_block.substr(0, first_crlf);

    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) {
        return ParseStatus::BadRequest;
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || sp2 == sp1 + 1) {
        return ParseStatus::BadRequest;
    }

    req.method = std::string(req_line.substr(0, sp1));
    std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t qpos = target.find_first_of("?#");
    if (qpos != std::string_view::npos) {
        target = target.substr(0, qpos);
    }
    req.path = std::string(target);

    bool seen_content_length = false;
    size_t content_length = 0;
    if (first_crlf != std::string_view::npos) {
        size_t pos = first_crlf + 2;
        while (pos < hdr_block.size()) {
            size_t next = hdr_block.find("\r\n", pos);
            std::string_view line = (next == std::string_view::npos)
                ? hdr_block.substr(pos)
                : hdr_block.substr(pos, next - pos);
            pos = (next == std::string_view::npos) ? hdr_block.size() : (next + 2);

            const size_t colon = line.find(':');
            if (colon == std::string_view::npos) continue;
            std::string name = detail::ascii_lower(trim_ws(line.substr(0, colon)));
            if (name == "transfer-encoding") {
                return ParseStatus::NotImplemented;
            }
            if (name == "authorization" || name == "x-api-key") {
                std::string v = trim_ws(line.substr(colon + 1));
                if (name == "authorization") {
                    if (v.size() < 7 || detail::ascii_lower(v.substr(0, 7)) != "bearer ") continue;
                    v = trim_ws(v.substr(7));
                }
                req.credential = std::move(v);
            }
            if (name == "content-length") {
                if (seen_content_length) {
                    return ParseStatus::BadRequest;
                }
                seen_content_length = true;
                std::string val = trim_ws(line.substr(colon + 1));
                if (val.empty()) return ParseStatus::BadRequest;
                for (unsigned char c : val) {
                    if (!std::isdigit(c)) return ParseStatus::BadRequest;
                }
                unsigned long long parsed = 0;
                try {
                    size_t idx = 0;
                    parsed = std::stoull(val, &idx, 10);
                    if (idx != val.size()) return ParseStatus::BadRequest;
                } catch (...) {
                    return ParseStatus::BadRequest;
                }
                if (parsed > kMaxBodyBytes) {
                    return ParseStatus::PayloadTooLarge;
                }
                content_length = static_cast<size_t>(parsed);
            }
        }
    }

    const size_t body_start = hdr_end + 4;
    req.body.assign(raw.data() + body_start, raw.size() - body_start);
    if (req.body.size() > content_length) {
        req.body.resize(content_length);
    }

    const auto body_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kClientTimeoutMs);
    while (req.body.size() < content_length) {
        const size_t remaining = content_length - req.body.size();
        const size_t to_read = std::min(remaining, sizeof(buf));
        const long long n = sock_recv_deadline(s, buf, to_read, body_deadline);
        if (n == -2) {
            return ParseStatus::Timeout;
        }
        if (n <= 0) {
            return ParseStatus::BadRequest;
        }
        req.body.append(buf, static_cast<size_t>(n));
    }

    return ParseStatus::Ok;
}

void handle_openai_completion(NativeSocket cs,
                            std::string_view body,
                            bool is_chat,
                            std::string_view cors_origin,
                            ServeEngine& engine,
                            const std::string& model_id,
                            const std::atomic<bool>& running,
                            bool& headers_sent) {
    JsonValue root;
    std::string err;
    if (!parse_json(body, root, &err) || root.kind != JsonValue::Kind::Object) {
        send_json_error(cs, 400, err.empty() ? "Invalid JSON body" : err, cors_origin);
        return;
    }

    std::vector<ChatMessage> messages;
    if (is_chat) {
        if (!parse_messages_from_json(root.find("messages"), messages, err)) {
            send_json_error(cs, 400, err, cors_origin);
            return;
        }
    } else {
        const JsonValue* prompt_v = root.find("prompt");
        if (prompt_v == nullptr || prompt_v->kind != JsonValue::Kind::String) {
            send_json_error(cs, 400, "Field 'prompt' must be a string", cors_origin);
            return;
        }
        messages.push_back(ChatMessage{"__offram_raw_prompt__", prompt_v->str_val});
    }

    std::vector<ToolDef> tools;
    ToolChoice tool_choice;
    bool tools_active = false;
    if (is_chat) {
        if (!parse_tools_from_json(root.find("tools"), tools, err)) {
            send_json_error(cs, 400, err, cors_origin);
            return;
        }
        if (!parse_tool_choice_from_json(root.find("tool_choice"), tool_choice, err)) {
            send_json_error(cs, 400, err, cors_origin);
            return;
        }
        if (tool_choice.mode == ToolChoiceMode::Required && tools.empty()) {
            send_json_error(cs, 400, "Field 'tool_choice' cannot be 'required' when 'tools' is empty", cors_origin);
            return;
        }
        if (tool_choice.mode == ToolChoiceMode::Function) {
            bool found_tool = false;
            for (const auto& t : tools) {
                if (t.name == tool_choice.function_name) {
                    found_tool = true;
                    break;
                }
            }
            if (!found_tool) {
                send_json_error(cs, 400,
                                "Field 'tool_choice.function.name' refers to unknown tool '" + tool_choice.function_name + "'",
                                cors_origin);
                return;
            }
        }
        tools_active = (!tools.empty() && tool_choice.mode != ToolChoiceMode::None);
        if (tools_active) {
            inject_tools_into_messages(messages, tools, tool_choice);
        }
    }

    SamplingParams sp;
    if (!parse_sampling_from_json(root, sp, err)) {
        send_json_error(cs, 400, err, cors_origin);
        return;
    }

    std::vector<std::string> stop_sequences;
    if (!parse_stop_sequences_from_json(root.find("stop"), "stop", stop_sequences, true, err)) {
        send_json_error(cs, 400, err, cors_origin);
        return;
    }

    bool stream = false;
    if (const JsonValue* v = root.find("stream"); v && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Bool) {
            send_json_error(cs, 400, "Field 'stream' must be a boolean", cors_origin);
            return;
        }
        stream = v->bool_val;
    }
    bool verifiable = false;
    if (const JsonValue* v = root.find("verifiable"); v && v->kind == JsonValue::Kind::Bool) {
        verifiable = v->as_bool(false);
    }

    std::string resp_model = model_id;
    if (const JsonValue* v = root.find("model"); v && v->kind == JsonValue::Kind::String && !v->str_val.empty()) {
        resp_model = v->str_val;
    }

    if (verifiable) {
        send_json_error(cs, 400, "Verifiable execution is available in OffRAM Pro (https://offram.org)", cors_origin);
        return;
    }

    const uint64_t seq = g_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const long long created_ts = static_cast<long long>(std::time(nullptr));
    const std::string cmpl_id = std::string(is_chat ? "chatcmpl-" : "cmpl-") +
                                std::to_string(created_ts) + "-" + std::to_string(seq);
    const std::string call_id_prefix = "call_" + std::to_string(created_ts) + "_" + std::to_string(seq);

    StopSequenceFilter stop_filter;
    stop_filter.init(std::move(stop_sequences));
    const bool has_stops = !stop_filter.sequences.empty();

    if (!stream) {
        std::string filtered_text;
        std::function<bool(const std::string&)> cb = [&](const std::string& delta) -> bool {
            if (!running.load(std::memory_order_acquire)) {
                return false;
            }
            if (has_stops) {
                return stop_filter.push(delta, [&](std::string_view chunk) {
                    filtered_text.append(chunk);
                    return true;
                });
            }
            return true;
        };
        const ChatCompletionResult res = engine.generate_chat(messages, sp, cb);
        if (!running.load(std::memory_order_acquire) && res.finish_reason == "abort") {
            return;
        }
        if (res.error_status != 0) {
            const std::string& msg = res.error.empty() ? std::string("Generation error") : res.error;
            send_json_error(cs, res.error_status, msg, cors_origin);
            return;
        }
        if (has_stops) {
            stop_filter.flush([&](std::string_view chunk) {
                filtered_text.append(chunk);
                return true;
            });
        }
        const std::string& out_text = has_stops ? filtered_text : res.text;

        std::string finish = stop_filter.stopped
            ? std::string("stop")
            : (res.finish_reason.empty() ? std::string("stop") : res.finish_reason);
        std::vector<ExtractedToolCall> extracted_calls;
        std::string remaining_text;
        if (is_chat && tools_active) {
            extract_tool_calls(out_text, call_id_prefix, extracted_calls, remaining_text);
            if (!extracted_calls.empty()) {
                finish = "tool_calls";
            }
        }

        const size_t total_tok = res.prompt_tokens + res.completion_tokens;
        std::ostringstream oss;
        oss << "{\"id\":\"" << json_escape(cmpl_id) << "\""
            << ",\"object\":\"" << (is_chat ? "chat.completion" : "text_completion") << "\""
            << ",\"created\":" << created_ts
            << ",\"model\":\"" << json_escape(resp_model) << "\""
            << ",\"choices\":[{\"index\":0,";
        if (is_chat) {
            if (!extracted_calls.empty()) {
                const std::string trimmed_rem = trim_ws(remaining_text);
                oss << "\"message\":{\"role\":\"assistant\",\"content\":";
                if (trimmed_rem.empty()) {
                    oss << "null";
                } else {
                    oss << "\"" << json_escape(trimmed_rem) << "\"";
                }
                oss << ",\"tool_calls\":" << format_tool_calls_json_array(extracted_calls) << "}";
            } else {
                oss << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(out_text) << "\"}";
            }
        } else {
            oss << "\"text\":\"" << json_escape(out_text) << "\"";
        }
        oss << ",\"finish_reason\":\"" << json_escape(finish) << "\"}]"
            << ",\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
            << ",\"completion_tokens\":" << res.completion_tokens
            << ",\"total_tokens\":" << total_tok << "}"
            << ",\"timings\":{\"prompt_n\":" << res.prompt_tokens
            << ",\"predicted_n\":" << res.completion_tokens
            << ",\"predicted_per_second\":" << format_double(res.tokens_per_sec, 2) << "}}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin);
        return;
    }

    const std::string sse_hdr = build_stream_headers("text/event-stream; charset=utf-8", cors_origin);
    auto ensure_sse_headers = [&]() -> bool {
        if (headers_sent) {
            return true;
        }
        headers_sent = true;
        return send_all(cs, sse_hdr);
    };

    const char* chunk_obj = is_chat ? "chat.completion.chunk" : "text_completion";
    bool client_alive = true;

    auto send_delta_content = [&](std::string_view text) -> bool {
        if (text.empty()) return true;
        if (!ensure_sse_headers()) {
            client_alive = false;
            return false;
        }
        std::ostringstream chunk;
        chunk << "data: {\"id\":\"" << json_escape(cmpl_id) << "\""
              << ",\"object\":\"" << chunk_obj << "\""
              << ",\"created\":" << created_ts
              << ",\"model\":\"" << json_escape(resp_model) << "\""
              << ",\"choices\":[{\"index\":0,";
        if (is_chat) {
            chunk << "\"delta\":{\"content\":\"" << json_escape(text) << "\"}";
        } else {
            chunk << "\"text\":\"" << json_escape(text) << "\"";
        }
        chunk << ",\"finish_reason\":null}]}\n\n";
        if (!send_all(cs, chunk.str())) {
            client_alive = false;
            return false;
        }
        return true;
    };

    auto send_delta_tool_call = [&](size_t index, const ExtractedToolCall& tc) -> bool {
        if (!ensure_sse_headers()) {
            client_alive = false;
            return false;
        }
        std::ostringstream chunk;
        chunk << "data: {\"id\":\"" << json_escape(cmpl_id) << "\""
              << ",\"object\":\"" << chunk_obj << "\""
              << ",\"created\":" << created_ts
              << ",\"model\":\"" << json_escape(resp_model) << "\""
              << ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << index
              << ",\"id\":\"" << json_escape(tc.id) << "\""
              << ",\"type\":\"function\""
              << ",\"function\":{\"name\":\"" << json_escape(tc.name) << "\""
              << ",\"arguments\":\"" << json_escape(tc.arguments) << "\"}}]},\"finish_reason\":null}]}\n\n";
        if (!send_all(cs, chunk.str())) {
            client_alive = false;
            return false;
        }
        return true;
    };

    ToolCallStreamParser tool_parser;
    tool_parser.call_id_prefix = call_id_prefix;

    auto emit_after_stop = [&](std::string_view chunk) -> bool {
        if (chunk.empty()) return true;
        if (!(is_chat && tools_active)) {
            return send_delta_content(chunk);
        }
        return tool_parser.push(chunk, send_delta_content, send_delta_tool_call);
    };

    const ChatCompletionResult res = engine.generate_chat(
        messages,
        sp,
        [&](std::string_view delta) -> bool {
            if (!running.load(std::memory_order_acquire)) {
                client_alive = false;
                return false;
            }
            if (delta.empty()) return true;
            if (has_stops) {
                return stop_filter.push(delta, emit_after_stop);
            }
            return emit_after_stop(delta);
        });

    if (!client_alive) {
        return;
    }

    if (res.error_status != 0) {
        const std::string& msg = res.error.empty() ? std::string("Generation error") : res.error;
        if (!headers_sent) {
            send_json_error(cs, res.error_status, msg, cors_origin);
        } else {
            const std::string err_ev =
                "data: {\"error\":{\"message\":\"" + json_escape(msg) +
                "\",\"type\":\"invalid_request_error\"}}\n\n";
            send_all(cs, err_ev);
            send_all(cs, "data: [DONE]\n\n");
        }
        return;
    }

    if (has_stops && !stop_filter.flush(emit_after_stop)) {
        return;
    }
    if (is_chat && tools_active) {
        if (!tool_parser.flush(send_delta_content)) {
            return;
        }
    }

    if (!ensure_sse_headers()) {
        return;
    }

    const std::string finish = stop_filter.stopped
        ? std::string("stop")
        : ((tool_parser.tool_idx > 0)
            ? std::string("tool_calls")
            : (res.finish_reason.empty() ? std::string("stop") : res.finish_reason));
    std::ostringstream final_chunk;
    final_chunk << "data: {\"id\":\"" << json_escape(cmpl_id) << "\""
                << ",\"object\":\"" << chunk_obj << "\""
                << ",\"created\":" << created_ts
                << ",\"model\":\"" << json_escape(resp_model) << "\""
                << ",\"choices\":[{\"index\":0,";
    if (is_chat) {
        final_chunk << "\"delta\":{}";
    } else {
        final_chunk << "\"text\":\"\"";
    }
    final_chunk << ",\"finish_reason\":\"" << json_escape(finish) << "\"}]}\n\n";
    if (!send_all(cs, final_chunk.str())) {
        return;
    }
    send_all(cs, "data: [DONE]\n\n");
}

void handle_ollama_generation(NativeSocket cs,
                              std::string_view body,
                              bool is_chat,
                              std::string_view cors_origin,
                              ServeEngine& engine,
                              const std::string& model_id,
                              const std::atomic<bool>& running,
                              bool& headers_sent,
                              bool& ndjson_stream) {
    JsonValue root;
    std::string err;
    if (!parse_json(body, root, &err) || root.kind != JsonValue::Kind::Object) {
        send_json_error(cs, 400, err.empty() ? "Invalid JSON body" : err, cors_origin);
        return;
    }

    std::vector<ChatMessage> messages;
    if (is_chat) {
        if (!parse_messages_from_json(root.find("messages"), messages, err)) {
            send_json_error(cs, 400, err, cors_origin);
            return;
        }
    } else {
        const JsonValue* prompt_v = root.find("prompt");
        if (prompt_v == nullptr || prompt_v->kind != JsonValue::Kind::String) {
            send_json_error(cs, 400, "Field 'prompt' must be a string", cors_origin);
            return;
        }
        bool raw_mode = false;
        if (const JsonValue* raw_v = root.find("raw"); raw_v && raw_v->kind != JsonValue::Kind::Null) {
            if (raw_v->kind != JsonValue::Kind::Bool) {
                send_json_error(cs, 400, "Field 'raw' must be a boolean", cors_origin);
                return;
            }
            raw_mode = raw_v->bool_val;
        }
        std::string sys_str;
        if (const JsonValue* sys_v = root.find("system"); sys_v && sys_v->kind != JsonValue::Kind::Null) {
            if (sys_v->kind != JsonValue::Kind::String) {
                send_json_error(cs, 400, "Field 'system' must be a string", cors_origin);
                return;
            }
            sys_str = sys_v->str_val;
        }
        if (raw_mode) {
            std::string combined = sys_str.empty()
                ? prompt_v->str_val
                : (sys_str + "\n" + prompt_v->str_val);
            messages.push_back(ChatMessage{"__offram_raw_prompt__", std::move(combined)});
        } else {
            if (!sys_str.empty()) {
                messages.push_back(ChatMessage{"system", std::move(sys_str)});
            }
            messages.push_back(ChatMessage{"user", prompt_v->str_val});
        }
    }

    SamplingParams sp;
    if (!parse_sampling_from_json(root, sp, err)) {
        send_json_error(cs, 400, err, cors_origin);
        return;
    }

    bool stream = true;
    if (const JsonValue* v = root.find("stream"); v && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Bool) {
            send_json_error(cs, 400, "Field 'stream' must be a boolean", cors_origin);
            return;
        }
        stream = v->bool_val;
    }
    bool verifiable = false;
    if (const JsonValue* v = root.find("verifiable"); v && v->kind == JsonValue::Kind::Bool) {
        verifiable = v->as_bool(false);
    }

    std::string resp_model = model_id;
    if (const JsonValue* v = root.find("model"); v && v->kind == JsonValue::Kind::String && !v->str_val.empty()) {
        resp_model = v->str_val;
    }

    if (verifiable) {
        send_json_error(cs, 400, "Verifiable execution is available in OffRAM Pro (https://offram.org)", cors_origin);
        return;
    }

    auto format_ollama_json = [&](std::string_view text, bool done, const ChatCompletionResult* final_res) {
        std::ostringstream oss;
        oss << "{\"model\":\"" << json_escape(resp_model) << "\""
            << ",\"created_at\":\"" << iso8601_utc_now() << "\"";
        if (is_chat) {
            oss << ",\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(text) << "\"}";
        } else {
            oss << ",\"response\":\"" << json_escape(text) << "\"";
        }
        oss << ",\"done\":" << (done ? "true" : "false");
        if (done && final_res != nullptr) {
            const std::string finish =
                final_res->finish_reason.empty() ? std::string("stop") : final_res->finish_reason;
            oss << ",\"done_reason\":\"" << json_escape(finish) << "\""
                << ",\"prompt_eval_count\":" << final_res->prompt_tokens
                << ",\"eval_count\":" << final_res->completion_tokens;
        }
        oss << "}";
        return oss.str();
    };

    if (!stream) {
        const ChatCompletionResult res = engine.generate_chat(
            messages,
            sp,
            [&](const std::string&) -> bool {
                return running.load(std::memory_order_acquire);
            });
        if (!running.load(std::memory_order_acquire) && res.finish_reason == "abort") {
            return;
        }
        if (res.error_status != 0) {
            const std::string& msg = res.error.empty() ? std::string("Generation error") : res.error;
            send_json_error(cs, res.error_status, msg, cors_origin);
            return;
        }
        send_http_response(cs, 200, "application/json", format_ollama_json(res.text, true, &res), cors_origin);
        return;
    }

    ndjson_stream = true;
    const std::string ndjson_hdr = build_stream_headers("application/x-ndjson", cors_origin);
    auto ensure_ndjson_headers = [&]() -> bool {
        if (headers_sent) {
            return true;
        }
        headers_sent = true;
        return send_all(cs, ndjson_hdr);
    };

    bool client_alive = true;
    const ChatCompletionResult res = engine.generate_chat(
        messages,
        sp,
        [&](std::string_view delta) -> bool {
            if (!running.load(std::memory_order_acquire)) {
                client_alive = false;
                return false;
            }
            if (delta.empty()) return true;
            if (!ensure_ndjson_headers()) {
                client_alive = false;
                return false;
            }
            std::string line = format_ollama_json(delta, false, nullptr);
            line.push_back('\n');
            if (!send_all(cs, line)) {
                client_alive = false;
                return false;
            }
            return true;
        });

    if (!client_alive) {
        return;
    }

    if (res.error_status != 0) {
        const std::string& msg = res.error.empty() ? std::string("Generation error") : res.error;
        if (!headers_sent) {
            send_json_error(cs, res.error_status, msg, cors_origin);
        } else {
            const std::string err_line = "{\"error\":\"" + json_escape(msg) + "\"}\n";
            send_all(cs, err_line);
        }
        return;
    }

    if (!ensure_ndjson_headers()) {
        return;
    }

    std::string final_line = format_ollama_json("", true, &res);
    final_line.push_back('\n');
    send_all(cs, final_line);
}

bool extract_anthropic_text_blocks(const JsonValue* val,
                                   std::string& out,
                                   const char* field_name,
                                   bool allow_string,
                                   std::string& err) {
    return extract_text_blocks(val, out, field_name, allow_string, err);
}

bool parse_anthropic_tools(const JsonValue* tools_v,
                           std::vector<ToolDef>& out_tools,
                           std::string& err) {
    out_tools.clear();
    if (tools_v == nullptr || tools_v->kind == JsonValue::Kind::Null) {
        return true;
    }
    if (tools_v->kind != JsonValue::Kind::Array) {
        err = "Field 'tools' must be an array";
        return false;
    }
    out_tools.reserve(tools_v->arr_val.size());
    for (const auto& item : tools_v->arr_val) {
        if (item.kind != JsonValue::Kind::Object) {
            err = "Each entry in 'tools' must be an object";
            return false;
        }
        const JsonValue* name_v = item.find("name");
        if (name_v == nullptr || name_v->kind != JsonValue::Kind::String || name_v->str_val.empty()) {
            err = "Each tool must have a non-empty string 'name'";
            return false;
        }
        const JsonValue* desc_v = item.find("description");
        if (desc_v != nullptr && desc_v->kind != JsonValue::Kind::Null && desc_v->kind != JsonValue::Kind::String) {
            err = "Tool 'description' must be a string";
            return false;
        }
        const JsonValue* schema_v = item.find("input_schema");
        if (schema_v != nullptr && schema_v->kind != JsonValue::Kind::Null && schema_v->kind != JsonValue::Kind::Object) {
            err = "Tool 'input_schema' must be an object";
            return false;
        }
        JsonValue fn_obj;
        fn_obj.kind = JsonValue::Kind::Object;
        fn_obj.obj_val.emplace_back("name", *name_v);
        if (desc_v != nullptr && desc_v->kind == JsonValue::Kind::String) {
            fn_obj.obj_val.emplace_back("description", *desc_v);
        }
        if (schema_v != nullptr && schema_v->kind == JsonValue::Kind::Object) {
            fn_obj.obj_val.emplace_back("parameters", *schema_v);
        }
        JsonValue tool_obj;
        tool_obj.kind = JsonValue::Kind::Object;
        JsonValue type_val;
        type_val.kind = JsonValue::Kind::String;
        type_val.str_val = "function";
        tool_obj.obj_val.emplace_back("type", std::move(type_val));
        tool_obj.obj_val.emplace_back("function", std::move(fn_obj));
        out_tools.push_back(ToolDef{name_v->str_val, serialize_json(tool_obj)});
    }
    return true;
}

bool parse_anthropic_tool_choice(const JsonValue* tc_v,
                                 ToolChoice& out_tc,
                                 std::string& err) {
    out_tc = ToolChoice{};
    if (tc_v == nullptr || tc_v->kind == JsonValue::Kind::Null) {
        return true;
    }
    if (tc_v->kind != JsonValue::Kind::Object) {
        err = "Field 'tool_choice' must be an object";
        return false;
    }
    const JsonValue* type_v = tc_v->find("type");
    if (type_v == nullptr || type_v->kind != JsonValue::Kind::String) {
        err = "Field 'tool_choice.type' must be a string";
        return false;
    }
    if (type_v->str_val == "auto") {
        out_tc.mode = ToolChoiceMode::Auto;
        return true;
    }
    if (type_v->str_val == "any") {
        out_tc.mode = ToolChoiceMode::Required;
        return true;
    }
    if (type_v->str_val == "none") {
        out_tc.mode = ToolChoiceMode::None;
        return true;
    }
    if (type_v->str_val == "tool") {
        const JsonValue* name_v = tc_v->find("name");
        if (name_v == nullptr || name_v->kind != JsonValue::Kind::String || name_v->str_val.empty()) {
            err = "Field 'tool_choice.name' must be a non-empty string";
            return false;
        }
        out_tc.mode = ToolChoiceMode::Function;
        out_tc.function_name = name_v->str_val;
        return true;
    }
    err = "Field 'tool_choice.type' must be 'auto', 'any', 'none', or 'tool'";
    return false;
}

bool parse_anthropic_messages(const JsonValue* msgs_v,
                              std::vector<ChatMessage>& out_msgs,
                              std::string& err) {
    out_msgs.clear();
    if (msgs_v == nullptr || msgs_v->kind != JsonValue::Kind::Array || msgs_v->arr_val.empty()) {
        err = "Field 'messages' must be a non-empty array";
        return false;
    }
    out_msgs.reserve(msgs_v->arr_val.size());
    for (const auto& item : msgs_v->arr_val) {
        if (item.kind != JsonValue::Kind::Object) {
            err = "Each entry in 'messages' must be an object";
            return false;
        }
        const JsonValue* role_v = item.find("role");
        if (role_v == nullptr || role_v->kind != JsonValue::Kind::String ||
            (role_v->str_val != "user" && role_v->str_val != "assistant")) {
            err = "Each message 'role' must be 'user' or 'assistant'";
            return false;
        }
        const std::string& role = role_v->str_val;
        const JsonValue* content_v = item.find("content");
        if (content_v == nullptr) {
            err = "Each message must have 'content'";
            return false;
        }
        if (content_v->kind == JsonValue::Kind::String) {
            out_msgs.push_back(ChatMessage{role, content_v->str_val});
            continue;
        }
        if (content_v->kind != JsonValue::Kind::Array) {
            err = "Message 'content' must be a string or array";
            return false;
        }
        std::string combined;
        for (const auto& blk : content_v->arr_val) {
            if (blk.kind != JsonValue::Kind::Object) {
                err = "Each content block must be an object";
                return false;
            }
            const JsonValue* btype_v = blk.find("type");
            if (btype_v == nullptr || btype_v->kind != JsonValue::Kind::String) {
                err = "Each content block must have a string 'type'";
                return false;
            }
            const std::string& btype = btype_v->str_val;
            if (btype == "text") {
                const JsonValue* text_v = blk.find("text");
                if (text_v == nullptr || text_v->kind != JsonValue::Kind::String) {
                    err = "Text content block must have a string 'text'";
                    return false;
                }
                if (!combined.empty()) combined.push_back('\n');
                combined += text_v->str_val;
            } else if (btype == "tool_use") {
                if (role != "assistant") {
                    err = "Content block 'tool_use' is only allowed in assistant messages";
                    return false;
                }
                if (const JsonValue* id_v = blk.find("id");
                    id_v != nullptr && id_v->kind != JsonValue::Kind::Null && id_v->kind != JsonValue::Kind::String) {
                    err = "Block 'tool_use.id' must be a string";
                    return false;
                }
                const JsonValue* name_v = blk.find("name");
                if (name_v == nullptr || name_v->kind != JsonValue::Kind::String || name_v->str_val.empty()) {
                    err = "Block 'tool_use.name' must be a non-empty string";
                    return false;
                }
                std::string args_json = "{}";
                if (const JsonValue* in_v = blk.find("input"); in_v != nullptr && in_v->kind != JsonValue::Kind::Null) {
                    if (in_v->kind != JsonValue::Kind::Object) {
                        err = "Block 'tool_use.input' must be an object";
                        return false;
                    }
                    args_json = serialize_json(*in_v);
                }
                if (!combined.empty()) combined.push_back('\n');
                combined += "<tool_call>\n{\"name\":\"" + json_escape(name_v->str_val) +
                            "\",\"arguments\":" + args_json + "}\n</tool_call>";
            } else if (btype == "tool_result") {
                if (role != "user") {
                    err = "Content block 'tool_result' is only allowed in user messages";
                    return false;
                }
                const JsonValue* id_v = blk.find("tool_use_id");
                if (id_v == nullptr || id_v->kind != JsonValue::Kind::String || id_v->str_val.empty()) {
                    err = "Block 'tool_result.tool_use_id' must be a non-empty string";
                    return false;
                }
                if (const JsonValue* err_v = blk.find("is_error");
                    err_v != nullptr && err_v->kind != JsonValue::Kind::Null && err_v->kind != JsonValue::Kind::Bool) {
                    err = "Block 'tool_result.is_error' must be a boolean";
                    return false;
                }
                std::string tool_text;
                if (!extract_anthropic_text_blocks(blk.find("content"), tool_text, "tool_result.content", true, err)) {
                    return false;
                }
                if (!combined.empty()) combined.push_back('\n');
                combined += "<tool_response>\n" + tool_text + "\n</tool_response>";
            } else {
                err = "Unsupported content block type '" + btype + "'";
                return false;
            }
        }
        out_msgs.push_back(ChatMessage{role, std::move(combined)});
    }
    return true;
}

void handle_anthropic_messages(NativeSocket cs,
                               std::string_view body,
                               std::string_view cors_origin,
                               ServeEngine& engine,
                               const std::string& model_id,
                               const std::atomic<bool>& running,
                               bool& headers_sent) {
    JsonValue root;
    std::string err;
    if (!parse_json(body, root, &err) || root.kind != JsonValue::Kind::Object) {
        send_anthropic_error(cs, 400, err.empty() ? "Invalid JSON body" : err, cors_origin);
        return;
    }

    std::string resp_model = model_id;
    if (const JsonValue* v = root.find("model"); v != nullptr && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::String) {
            send_anthropic_error(cs, 400, "Field 'model' must be a string", cors_origin);
            return;
        }
        if (!v->str_val.empty()) {
            resp_model = v->str_val;
        }
    }

    std::string system_prompt;
    if (!extract_anthropic_text_blocks(root.find("system"), system_prompt, "system", true, err)) {
        send_anthropic_error(cs, 400, err, cors_origin);
        return;
    }

    std::vector<ChatMessage> messages;
    if (!parse_anthropic_messages(root.find("messages"), messages, err)) {
        send_anthropic_error(cs, 400, err, cors_origin);
        return;
    }
    if (!system_prompt.empty()) {
        messages.insert(messages.begin(), ChatMessage{"system", std::move(system_prompt)});
    }

    std::vector<ToolDef> tools;
    if (!parse_anthropic_tools(root.find("tools"), tools, err)) {
        send_anthropic_error(cs, 400, err, cors_origin);
        return;
    }
    ToolChoice tool_choice;
    if (!parse_anthropic_tool_choice(root.find("tool_choice"), tool_choice, err)) {
        send_anthropic_error(cs, 400, err, cors_origin);
        return;
    }
    if (tool_choice.mode == ToolChoiceMode::Required && tools.empty()) {
        send_anthropic_error(cs, 400, "Field 'tool_choice' cannot be 'any' when 'tools' is empty", cors_origin);
        return;
    }
    if (tool_choice.mode == ToolChoiceMode::Function) {
        bool found = false;
        for (const auto& t : tools) {
            if (t.name == tool_choice.function_name) {
                found = true;
                break;
            }
        }
        if (!found) {
            send_anthropic_error(cs, 400,
                                 "Field 'tool_choice.name' refers to unknown tool '" + tool_choice.function_name + "'",
                                 cors_origin);
            return;
        }
    }
    const bool tools_active = (!tools.empty() && tool_choice.mode != ToolChoiceMode::None);
    if (tools_active) {
        inject_tools_into_messages(messages, tools, tool_choice);
    }

    SamplingParams sp;
    sp.max_tokens = 1024;
    if (!parse_sampling_object(root, false, sp, err)) {
        send_anthropic_error(cs, 400, err, cors_origin);
        return;
    }
    if (const JsonValue* mt_v = root.find("max_tokens"); mt_v != nullptr && mt_v->kind != JsonValue::Kind::Null) {
        const bool ok_num = mt_v->kind == JsonValue::Kind::Number && std::isfinite(mt_v->num_val) &&
                            std::floor(mt_v->num_val) == mt_v->num_val &&
                            mt_v->num_val >= 1.0 && mt_v->num_val <= 1048576.0;
        if (!ok_num) {
            send_anthropic_error(cs, 400, "Field 'max_tokens' must be an integer in [1, 1048576]", cors_origin);
            return;
        }
        sp.max_tokens = static_cast<int>(mt_v->num_val);
    }

    std::vector<std::string> stop_sequences;
    if (!parse_stop_sequences_from_json(root.find("stop_sequences"), "stop_sequences", stop_sequences, false, err)) {
        send_anthropic_error(cs, 400, err, cors_origin);
        return;
    }

    bool stream = false;
    if (const JsonValue* v = root.find("stream"); v != nullptr && v->kind != JsonValue::Kind::Null) {
        if (v->kind != JsonValue::Kind::Bool) {
            send_anthropic_error(cs, 400, "Field 'stream' must be a boolean", cors_origin);
            return;
        }
        stream = v->bool_val;
    }

    bool verifiable = false;
    if (const JsonValue* v = root.find("verifiable"); v != nullptr && v->kind == JsonValue::Kind::Bool) {
        verifiable = v->as_bool(false);
    }
    if (verifiable) {
        send_anthropic_error(cs, 400, "Verifiable execution is available in OffRAM Pro (https://offram.org)", cors_origin);
        return;
    }

    const uint64_t seq = g_completion_seq.fetch_add(1, std::memory_order_relaxed);
    const long long created_ts = static_cast<long long>(std::time(nullptr));
    const std::string msg_id = "msg_" + std::to_string(created_ts) + "_" + std::to_string(seq);
    const std::string tool_id_prefix = "toolu_" + std::to_string(created_ts) + "_" + std::to_string(seq);

    StopSequenceFilter stop_filter;
    stop_filter.init(std::move(stop_sequences));

    auto anthropic_err_type = [](int status) -> const char* {
        return status >= 500 ? "api_error" : "invalid_request_error";
    };

    if (!stream) {
        std::string filtered_text;
        const bool has_stops = !stop_filter.sequences.empty();
        std::function<bool(const std::string&)> cb = [&](const std::string& delta) -> bool {
            if (!running.load(std::memory_order_acquire)) {
                return false;
            }
            if (has_stops) {
                return stop_filter.push(delta, [&](std::string_view chunk) {
                    filtered_text.append(chunk);
                    return true;
                });
            }
            return true;
        };
        const ChatCompletionResult res = engine.generate_chat(messages, sp, cb);
        if (!running.load(std::memory_order_acquire) && res.finish_reason == "abort") {
            return;
        }
        if (res.error_status != 0) {
            const std::string& msg = res.error.empty() ? std::string("Generation error") : res.error;
            send_anthropic_error(cs, res.error_status, msg, cors_origin, anthropic_err_type(res.error_status));
            return;
        }
        if (has_stops) {
            stop_filter.flush([&](std::string_view chunk) {
                filtered_text.append(chunk);
                return true;
            });
        }
        const std::string& full_text = has_stops ? filtered_text : res.text;

        std::vector<ExtractedToolCall> extracted_calls;
        std::string remaining_text;
        if (tools_active) {
            extract_tool_calls(full_text, tool_id_prefix, extracted_calls, remaining_text);
        }

        const std::string stop_reason = !stop_filter.matched.empty()
            ? std::string("stop_sequence")
            : (!extracted_calls.empty()
                ? std::string("tool_use")
                : (res.finish_reason == "length" ? std::string("max_tokens") : std::string("end_turn")));

        std::ostringstream oss;
        oss << "{\"id\":\"" << json_escape(msg_id) << "\""
            << ",\"type\":\"message\""
            << ",\"role\":\"assistant\""
            << ",\"model\":\"" << json_escape(resp_model) << "\""
            << ",\"content\":[";
        bool first_blk = true;
        const std::string trimmed_rem = extracted_calls.empty() ? std::string{} : trim_ws(remaining_text);
        const std::string_view text_out = extracted_calls.empty()
            ? std::string_view(full_text)
            : std::string_view(trimmed_rem);
        if (!text_out.empty()) {
            oss << "{\"type\":\"text\",\"text\":\"" << json_escape(text_out) << "\"}";
            first_blk = false;
        }
        for (const auto& tc : extracted_calls) {
            if (!first_blk) oss << ',';
            first_blk = false;
            oss << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(tc.id) << "\""
                << ",\"name\":\"" << json_escape(tc.name) << "\""
                << ",\"input\":" << normalize_tool_input_json(tc.arguments) << "}";
        }
        oss << "]"
            << ",\"stop_reason\":\"" << stop_reason << "\""
            << ",\"stop_sequence\":";
        if (!stop_filter.matched.empty()) {
            oss << "\"" << json_escape(stop_filter.matched) << "\"";
        } else {
            oss << "null";
        }
        oss << ",\"usage\":{\"input_tokens\":" << res.prompt_tokens
            << ",\"output_tokens\":" << res.completion_tokens << "}}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin);
        return;
    }

    const std::string sse_hdr = build_stream_headers("text/event-stream; charset=utf-8", cors_origin);
    bool client_alive = true;

    auto send_sse_event = [&](std::string_view event_name, std::string_view json_data) -> bool {
        std::string frame;
        frame.reserve(event_name.size() + json_data.size() + 20);
        frame += "event: ";
        frame.append(event_name);
        frame += "\ndata: ";
        frame.append(json_data);
        frame += "\n\n";
        if (!send_all(cs, frame)) {
            client_alive = false;
            return false;
        }
        return true;
    };

    auto ensure_stream_started = [&]() -> bool {
        if (headers_sent) return true;
        headers_sent = true;
        if (!send_all(cs, sse_hdr)) {
            client_alive = false;
            return false;
        }
        std::ostringstream ms;
        ms << "{\"type\":\"message_start\",\"message\":{\"id\":\"" << json_escape(msg_id) << "\""
           << ",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" << json_escape(resp_model) << "\""
           << ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null"
           << ",\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}";
        return send_sse_event("message_start", ms.str());
    };

    size_t next_block_idx = 0;
    bool text_open = false;
    size_t text_idx = 0;

    auto close_text_block = [&]() -> bool {
        if (!text_open) return true;
        text_open = false;
        return send_sse_event(
            "content_block_stop",
            "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(text_idx) + "}");
    };

    auto emit_text_delta = [&](std::string_view text) -> bool {
        if (text.empty()) return true;
        if (!ensure_stream_started()) return false;
        if (!text_open) {
            text_idx = next_block_idx++;
            text_open = true;
            if (!send_sse_event(
                    "content_block_start",
                    "{\"type\":\"content_block_start\",\"index\":" + std::to_string(text_idx) +
                        ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}")) {
                return false;
            }
        }
        return send_sse_event(
            "content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(text_idx) +
                ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" + json_escape(text) + "\"}}");
    };

    auto emit_tool_use = [&](size_t /*tool_seq*/, const ExtractedToolCall& tc) -> bool {
        if (!ensure_stream_started()) return false;
        if (!close_text_block()) return false;
        const size_t idx = next_block_idx++;
        std::ostringstream start_ev;
        start_ev << "{\"type\":\"content_block_start\",\"index\":" << idx
                 << ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" << json_escape(tc.id) << "\""
                 << ",\"name\":\"" << json_escape(tc.name) << "\",\"input\":{}}}";
        if (!send_sse_event("content_block_start", start_ev.str())) return false;

        const std::string args_obj = normalize_tool_input_json(tc.arguments);
        std::ostringstream delta_ev;
        delta_ev << "{\"type\":\"content_block_delta\",\"index\":" << idx
                 << ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\""
                 << json_escape(args_obj) << "\"}}";
        if (!send_sse_event("content_block_delta", delta_ev.str())) return false;

        return send_sse_event(
            "content_block_stop",
            "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}");
    };

    ToolCallStreamParser tool_parser;
    tool_parser.call_id_prefix = tool_id_prefix;

    auto emit_pipeline = [&](std::string_view chunk) -> bool {
        if (chunk.empty()) return true;
        if (tools_active) {
            return tool_parser.push(chunk, emit_text_delta, emit_tool_use);
        }
        return emit_text_delta(chunk);
    };

    const ChatCompletionResult res = engine.generate_chat(
        messages,
        sp,
        [&](std::string_view delta) -> bool {
            if (!running.load(std::memory_order_acquire)) {
                client_alive = false;
                return false;
            }
            if (delta.empty()) return true;
            return stop_filter.push(delta, emit_pipeline);
        });

    if (!client_alive) {
        return;
    }

    if (res.error_status != 0) {
        const std::string& msg = res.error.empty() ? std::string("Generation error") : res.error;
        if (!headers_sent) {
            send_anthropic_error(cs, res.error_status, msg, cors_origin, anthropic_err_type(res.error_status));
        } else {
            send_sse_event(
                "error",
                "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"" +
                    json_escape(msg) + "\"}}");
        }
        return;
    }

    if (!stop_filter.flush(emit_pipeline)) {
        return;
    }
    if (tools_active && !tool_parser.flush(emit_text_delta)) {
        return;
    }
    if (!ensure_stream_started()) {
        return;
    }
    if (!close_text_block()) {
        return;
    }

    const std::string stop_reason = !stop_filter.matched.empty()
        ? std::string("stop_sequence")
        : (tool_parser.tool_idx > 0
            ? std::string("tool_use")
            : (res.finish_reason == "length" ? std::string("max_tokens") : std::string("end_turn")));

    std::ostringstream msg_delta;
    msg_delta << "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" << stop_reason << "\""
              << ",\"stop_sequence\":";
    if (!stop_filter.matched.empty()) {
        msg_delta << "\"" << json_escape(stop_filter.matched) << "\"";
    } else {
        msg_delta << "null";
    }
    msg_delta << "},\"usage\":{\"input_tokens\":" << res.prompt_tokens
              << ",\"output_tokens\":" << res.completion_tokens << "}}";
    if (!send_sse_event("message_delta", msg_delta.str())) {
        return;
    }
    send_sse_event("message_stop", "{\"type\":\"message_stop\"}");
}

} // namespace

struct OfframHttpServer::ClientWorker {
    std::thread th;
    std::atomic<bool> done{false};
    SocketHandle sock = kInvalidSocket;
    bool holding_inference_slot = false;
};

OfframHttpServer::OfframHttpServer(ServeEngine& engine,
                                   std::string model_id,
                                   std::string host,
                                   uint16_t port,
                                   std::string cors_origin,
                                   std::string api_key)
    : engine_(engine),
      model_id_(std::move(model_id)),
      host_(std::move(host)),
      requested_port_(port),
      cors_origin_(std::move(cors_origin)),
      api_key_(std::move(api_key)) {
    cors_origin_.erase(
        std::remove_if(cors_origin_.begin(), cors_origin_.end(), [](char c) {
            return c == '\r' || c == '\n';
        }),
        cors_origin_.end());
}

OfframHttpServer::~OfframHttpServer() {
    stop();
}

bool OfframHttpServer::start() {
    if (running_.load(std::memory_order_acquire)) {
        return true;
    }
    if (!ensure_network_init()) {
        return false;
    }

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    const std::string port_str = std::to_string(requested_port_);
    struct addrinfo* res = nullptr;
    const char* node = host_.empty() ? nullptr : host_.c_str();
    if (getaddrinfo(node, port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
        return false;
    }

    NativeSocket sock = kInvalidNativeSocket;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        NativeSocket cand = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (cand == kInvalidNativeSocket) continue;

        int yes = 1;
#ifdef _WIN32
        setsockopt(cand, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
        setsockopt(cand, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
#endif

        if (bind(cand, rp->ai_addr, static_cast<socklen_t>(rp->ai_addrlen)) == 0) {
            sock = cand;
            break;
        }
        close_native_socket(cand);
    }
    freeaddrinfo(res);

    if (sock == kInvalidNativeSocket) {
        return false;
    }

    if (listen(sock, 64) != 0) {
        close_native_socket(sock);
        return false;
    }

    struct sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    uint16_t actual_port = requested_port_;
    if (getsockname(sock, reinterpret_cast<struct sockaddr*>(&ss), &slen) == 0) {
        if (ss.ss_family == AF_INET) {
            const auto* sin = reinterpret_cast<const struct sockaddr_in*>(&ss);
            actual_port = ntohs(sin->sin_port);
        } else if (ss.ss_family == AF_INET6) {
            const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(&ss);
            actual_port = ntohs(sin6->sin6_port);
        }
    }

    {
        std::lock_guard<std::mutex> lk(sock_mu_);
        listen_sock_ = from_native(sock);
    }
    bound_port_.store(actual_port, std::memory_order_release);
    running_.store(true, std::memory_order_release);

    accept_thread_ = std::thread(&OfframHttpServer::accept_loop, this);
    return true;
}

void OfframHttpServer::stop() {
    const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(sock_mu_);
        if (listen_sock_ != kInvalidSocket) {
            shutdown_native_socket(to_native(listen_sock_));
        }
    }
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (const auto& w : workers_) {
            if (w && w->sock != kInvalidSocket) {
                shutdown_native_socket(to_native(w->sock));
            }
        }
    }
    clients_cv_.notify_all();

    if (accept_thread_.joinable()) {
        if (std::this_thread::get_id() != accept_thread_.get_id()) {
            accept_thread_.join();
        }
    }

    {
        std::lock_guard<std::mutex> lk(sock_mu_);
        if (listen_sock_ != kInvalidSocket) {
            close_native_socket(to_native(listen_sock_));
            listen_sock_ = kInvalidSocket;
        }
    }

    std::vector<std::unique_ptr<ClientWorker>> remaining;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (const auto& w : workers_) {
            if (w && w->sock != kInvalidSocket) {
                shutdown_native_socket(to_native(w->sock));
            }
        }
        remaining.swap(workers_);
    }
    for (auto& w : remaining) {
        if (w && w->th.joinable()) {
            w->th.join();
        }
    }

    if (was_running) {
        bound_port_.store(0, std::memory_order_release);
    }
}

uint16_t OfframHttpServer::bound_port() const {
    return bound_port_.load(std::memory_order_acquire);
}

bool OfframHttpServer::is_running() const {
    return running_.load(std::memory_order_acquire);
}

void OfframHttpServer::reap_finished_clients_locked() {
    for (auto it = workers_.begin(); it != workers_.end();) {
        if ((*it)->done.load(std::memory_order_acquire)) {
            if ((*it)->th.joinable()) {
                (*it)->th.join();
            }
            it = workers_.erase(it);
        } else {
            ++it;
        }
    }
}

void OfframHttpServer::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        {
            std::unique_lock<std::mutex> lk(clients_mu_);
            reap_finished_clients_locked();
            if (!running_.load(std::memory_order_acquire)) {
                break;
            }
        }

        NativeSocket ls = kInvalidNativeSocket;
        {
            std::lock_guard<std::mutex> lk(sock_mu_);
            if (listen_sock_ != kInvalidSocket) {
                ls = to_native(listen_sock_);
            }
        }
        if (ls == kInvalidNativeSocket) {
            break;
        }

#ifdef _WIN32
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ls, &rfds);
        struct timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 100000; // 100 ms poll timeout for fast cross-platform stop()

        int sel = select(0, &rfds, nullptr, nullptr, &tv);
        if (!running_.load(std::memory_order_acquire)) {
            break;
        }
        if (sel < 0) {
            break;
        }
        if (sel == 0 || !FD_ISSET(ls, &rfds)) {
            continue;
        }
#else
        struct pollfd pfd{};
        pfd.fd = ls;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 100); // 100 ms poll timeout for fast stop()
        if (!running_.load(std::memory_order_acquire)) {
            break;
        }
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            continue;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0) {
            break;
        }
        if ((pfd.revents & POLLIN) == 0) {
            continue;
        }
#endif

        struct sockaddr_storage client_addr{};
        socklen_t client_len = sizeof(client_addr);
        NativeSocket cs = accept(ls, reinterpret_cast<struct sockaddr*>(&client_addr), &client_len);
        if (cs == kInvalidNativeSocket) {
            continue;
        }
        set_tcp_nodelay(cs);

        const int st_slots = engine_.health_stats().max_parallel_slots;
        const size_t max_slots = static_cast<size_t>(st_slots > 0 ? st_slots : kMaxServerConcurrency);
        const size_t max_conn_workers = std::max<size_t>(32, max_slots * 4);
        bool over_limit = false;
        {
            // Reject immediately without stalling accept_thread_ so Slowloris cannot block /health or /v1/models.
            std::lock_guard<std::mutex> lk(clients_mu_);
            reap_finished_clients_locked();
            over_limit = (active_workers_ >= max_conn_workers);
        }
        if (over_limit) {
            set_socket_timeouts(cs, 50);
            send_http_response(cs, 503, "application/json",
                               "{\"error\":{\"message\":\"Server busy, retry later\",\"type\":\"server_error\"}}",
                               cors_origin_, "Retry-After: 1\r\n");
            close_native_socket(cs);
            continue;
        }

        const SocketHandle wrapped_cs = from_native(cs);
        auto worker = std::make_unique<ClientWorker>();
        worker->sock = wrapped_cs;
        ClientWorker* wp = worker.get();
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            reap_finished_clients_locked();
            ++active_workers_;
            workers_.push_back(std::move(worker));
        }

        try {
            wp->th = std::thread([this, wp, wrapped_cs]() {
                struct WorkerGuard {
                    OfframHttpServer* srv;
                    ClientWorker* w;
                    NativeSocket cs;
                    ~WorkerGuard() {
                        {
                            std::lock_guard<std::mutex> lk(srv->clients_mu_);
                            w->sock = kInvalidSocket;
                            if (srv->active_workers_ > 0) {
                                --srv->active_workers_;
                            }
                            w->done.store(true, std::memory_order_release);
                        }
                        close_native_socket(cs);
                        srv->clients_cv_.notify_all();
                    }
                } guard{this, wp, to_native(wrapped_cs)};

                handle_client(wrapped_cs);
            });
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(clients_mu_);
                if (active_workers_ > 0) {
                    --active_workers_;
                }
                for (auto it = workers_.begin(); it != workers_.end(); ++it) {
                    if (it->get() == wp) {
                        workers_.erase(it);
                        break;
                    }
                }
                clients_cv_.notify_all();
            }
            close_native_socket(cs);
            continue;
        }
    }
    running_.store(false, std::memory_order_release);
}

void OfframHttpServer::handle_client(SocketHandle client_sock) {
    NativeSocket cs = to_native(client_sock);

    bool headers_sent = false;
    bool ndjson_stream = false;
    bool is_anthropic = false;
    auto handle_exception = [&](std::string_view msg) {
        try {
            if (!headers_sent) {
                if (is_anthropic) {
                    send_anthropic_error(cs, 500, msg, cors_origin_, "api_error");
                } else {
                    send_json_error(cs, 500, msg, cors_origin_, "server_error");
                }
            } else if (ndjson_stream) {
                const std::string err_ev = "{\"error\":\"" + json_escape(msg) + "\"}\n";
                send_all(cs, err_ev);
            } else if (is_anthropic) {
                const std::string err_ev =
                    "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"" +
                    json_escape(msg) + "\"}}\n\n";
                send_all(cs, err_ev);
            } else {
                const std::string err_ev =
                    "data: {\"error\":{\"message\":\"" + json_escape(msg) +
                    "\",\"type\":\"server_error\"}}\n\n";
                send_all(cs, err_ev);
                send_all(cs, "data: [DONE]\n\n");
            }
        } catch (...) {
        }
    };

    try {
        set_socket_timeouts(cs, kHeaderTimeoutMs);

    HttpRequest req;
    const ParseStatus ps = read_http_request(cs, req);
    if (ps == ParseStatus::Closed) {
        return;
    }
    if (ps == ParseStatus::Timeout) {
        send_json_error(cs, 408, "Request timed out", cors_origin_);
        return;
    }
    if (ps == ParseStatus::PayloadTooLarge) {
        send_json_error(cs, 413, "Request body exceeds 16 MiB limit", cors_origin_);
        return;
    }
    if (ps == ParseStatus::NotImplemented) {
        send_json_error(cs, 501, "Transfer-Encoding is not supported", cors_origin_);
        return;
    }
    if (ps != ParseStatus::Ok) {
        send_json_error(cs, 400, "Malformed HTTP request", cors_origin_);
        return;
    }

    set_socket_timeouts(cs, kClientTimeoutMs);

    if (req.method == "OPTIONS") {
        send_http_response(cs, 204, "text/plain", "", cors_origin_);
        return;
    }

    if (!api_key_.empty() && !(req.method == "GET" && req.path == "/health")) {
        // Constant-time compare so response time does not leak the key.
        unsigned diff = static_cast<unsigned>(req.credential.size() ^ api_key_.size());
        for (size_t i = 0; i < api_key_.size(); ++i) {
            const char c = i < req.credential.size() ? req.credential[i] : '\0';
            diff |= static_cast<unsigned char>(c ^ api_key_[i]);
        }
        if (diff != 0) {
            send_json_error(cs, 401, "Invalid or missing API key", cors_origin_, "authentication_error",
                            "WWW-Authenticate: Bearer\r\n");
            return;
        }
    }

    if (req.method == "GET" && req.path == "/") {
        send_http_response(cs, 200, "text/plain; charset=utf-8", "OffRAM is running", cors_origin_);
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        const SessionStats st = engine_.health_stats();
        const std::string& edition = st.edition.empty() ? std::string(kEditionName) : st.edition;
        const int conc = (st.max_parallel_slots > 0) ? st.max_parallel_slots : kMaxServerConcurrency;
        const std::string compute_name =
            st.compute_backend_name.empty() ? std::string("CPU") : st.compute_backend_name;
        std::ostringstream oss;
        oss << "{\"status\":\"ok\""
            << ",\"brand\":\"" << json_escape(kBrandName) << "\""
            << ",\"url\":\"" << json_escape(kBrandUrl) << "\""
            << ",\"edition\":\"" << json_escape(edition) << "\""
            << ",\"concurrency\":" << conc
            << ",\"active_requests\":" << st.active_requests
            << ",\"model\":\"" << json_escape(model_id_) << "\""
            << ",\"compute_backend\":\"" << json_escape(compute_name) << "\""
            << ",\"io_backend\":\"" << json_escape(st.io_backend_name) << "\""
            << ",\"cache_mode\":\"" << json_escape(st.cache_mode) << "\""
            << ",\"ram_bytes\":" << st.ram_bytes
            << ",\"nvme_pages\":" << st.ssd_cold_pages
            << ",\"nvme_bytes\":" << st.ssd_bytes
            << ",\"kv_hit_rate_pct\":" << format_double(st.kv_hit_rate_pct, 2)
            << ",\"kv_prefix_hits\":" << st.kv_prefix_hits
            << ",\"kv_prefix_misses\":" << st.kv_prefix_misses
            << ",\"session_tbw_bytes\":" << st.session_tbw_bytes
            << ",\"session_tbw_limit_bytes\":" << st.session_tbw_limit_bytes
            << ",\"tokens_per_sec\":" << format_double(st.tokens_per_sec, 2)
            << "}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    if (req.method == "GET" && req.path == "/props") {
        const SessionStats st = engine_.health_stats();
        const std::string& edition = st.edition.empty() ? std::string(kEditionName) : st.edition;
        const int conc = (st.max_parallel_slots > 0) ? st.max_parallel_slots : kMaxServerConcurrency;
        const size_t n_ctx = (engine_.options().ctx_tokens > 0) ? engine_.options().ctx_tokens : 4096;
        std::ostringstream oss;
        oss << "{\"default_generation_settings\":{\"n_ctx\":" << n_ctx << "}"
            << ",\"total_slots\":" << conc
            << ",\"model_path\":\"" << json_escape(model_id_) << "\""
            << ",\"edition\":\"" << json_escape(edition) << "\""
            << ",\"brand\":\"" << json_escape(kBrandName) << "\"}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    if (req.method == "GET" && req.path == "/slots") {
        const std::vector<ServeSlotStatus> slots = engine_.slot_statuses();
        std::ostringstream oss;
        oss << '[';
        for (size_t i = 0; i < slots.size(); ++i) {
            if (i > 0) oss << ',';
            const ServeSlotStatus& sl = slots[i];
            oss << "{\"id\":" << sl.id
                << ",\"is_processing\":" << (sl.is_processing ? "true" : "false")
                << ",\"n_ctx\":" << sl.n_ctx
                << ",\"n_past\":" << sl.pos
                << ",\"prompt_tokens\":" << sl.prompt_tokens
                << ",\"generated_tokens\":" << sl.generated_tokens
                << '}';
        }
        oss << ']';
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        const long long now_ts = static_cast<long long>(std::time(nullptr));
        std::unordered_set<std::string> seen;
        std::vector<std::string> ids;
        if (!model_id_.empty() && seen.insert(model_id_).second) {
            ids.push_back(model_id_);
        }
        for (const auto& m : list_local_models()) {
            std::string name = std::filesystem::path(m.path).filename().string();
            if (name.empty()) name = m.model_name;
            if (!name.empty() && seen.insert(name).second) {
                ids.push_back(std::move(name));
            }
        }

        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) oss << ',';
            oss << "{\"id\":\"" << json_escape(ids[i]) << "\""
                << ",\"object\":\"model\""
                << ",\"created\":" << now_ts
                << ",\"owned_by\":\"offram\"}";
        }
        oss << "]}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    struct InferenceSlotGuard {
        OfframHttpServer* srv = nullptr;
        ClientWorker* worker = nullptr;
        bool acquired = false;

        ~InferenceSlotGuard() {
            if (acquired && srv && worker) {
                {
                    std::lock_guard<std::mutex> lk(srv->clients_mu_);
                    worker->holding_inference_slot = false;
                }
                srv->clients_cv_.notify_all();
            }
        }
    };

    auto acquire_inference_slot = [&](InferenceSlotGuard& slot_guard, bool anthropic_err) -> bool {
        const int st_slots = engine_.health_stats().max_parallel_slots;
        const size_t max_slots = static_cast<size_t>(st_slots > 0 ? st_slots : 1);
        std::unique_lock<std::mutex> lk(clients_mu_);
        auto count_active_inf = [this]() -> size_t {
            size_t n = 0;
            for (const auto& w : workers_) {
                if (w && w->holding_inference_slot) ++n;
            }
            return n;
        };
        const bool ok = clients_cv_.wait_for(lk, std::chrono::milliseconds(kClientTimeoutMs), [&]() {
            return !running_.load(std::memory_order_acquire) || count_active_inf() < max_slots;
        });
        if (!ok || !running_.load(std::memory_order_acquire)) {
            lk.unlock();
            if (anthropic_err) {
                send_anthropic_error(cs, 503, "Server busy, retry later", cors_origin_, "api_error");
            } else {
                send_json_error(cs, 503, "Server busy, retry later", cors_origin_, "server_error", "Retry-After: 1\r\n");
            }
            return false;
        }
        ClientWorker* self_w = nullptr;
        for (const auto& w : workers_) {
            if (w && w->sock == client_sock) {
                self_w = w.get();
                break;
            }
        }
        if (self_w == nullptr) {
            lk.unlock();
            if (anthropic_err) {
                send_anthropic_error(cs, 503, "Server busy, retry later", cors_origin_, "api_error");
            } else {
                send_json_error(cs, 503, "Server busy, retry later", cors_origin_, "server_error", "Retry-After: 1\r\n");
            }
            return false;
        }
        self_w->holding_inference_slot = true;
        slot_guard.srv = this;
        slot_guard.worker = self_w;
        slot_guard.acquired = true;
        return true;
    };

    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        InferenceSlotGuard slot_guard;
        if (!acquire_inference_slot(slot_guard, false)) return;
        handle_openai_completion(cs, req.body, true, cors_origin_, engine_, model_id_, running_, headers_sent);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/completions") {
        InferenceSlotGuard slot_guard;
        if (!acquire_inference_slot(slot_guard, false)) return;
        handle_openai_completion(cs, req.body, false, cors_origin_, engine_, model_id_, running_, headers_sent);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/messages") {
        is_anthropic = true;
        InferenceSlotGuard slot_guard;
        if (!acquire_inference_slot(slot_guard, true)) return;
        handle_anthropic_messages(cs, req.body, cors_origin_, engine_, model_id_, running_, headers_sent);
        return;
    }

    if (req.method == "GET" && req.path == "/api/version") {
        std::ostringstream oss;
        oss << "{\"version\":\"" << json_escape(kVersion) << "\"}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    if (req.method == "GET" && req.path == "/api/tags") {
        const std::vector<GgufSummary> local = list_local_models();
        const std::string now_iso = iso8601_utc_now();
        struct TagEntry {
            std::string name;
            uint64_t size = 0;
            std::string family;
            std::string quant;
        };
        std::unordered_set<std::string> seen;
        std::vector<TagEntry> tags;

        if (!model_id_.empty() && seen.insert(model_id_).second) {
            TagEntry active;
            active.name = model_id_;
            for (const auto& m : local) {
                const std::string fname = std::filesystem::path(m.path).filename().string();
                if (friendly_model_alias(m) == model_id_ || fname == model_id_ ||
                    m.path == model_id_ || m.model_name == model_id_) {
                    active.size = m.file_size_bytes;
                    active.family = m.arch;
                    active.quant = m.quant_name;
                    break;
                }
            }
            tags.push_back(std::move(active));
        }
        for (const auto& m : local) {
            std::string alias = friendly_model_alias(m);
            if (!alias.empty() && seen.insert(alias).second) {
                tags.push_back(TagEntry{std::move(alias), m.file_size_bytes, m.arch, m.quant_name});
            }
        }

        std::ostringstream oss;
        oss << "{\"models\":[";
        for (size_t i = 0; i < tags.size(); ++i) {
            if (i > 0) oss << ',';
            oss << "{\"name\":\"" << json_escape(tags[i].name) << "\""
                << ",\"model\":\"" << json_escape(tags[i].name) << "\""
                << ",\"modified_at\":\"" << now_iso << "\""
                << ",\"size\":" << tags[i].size
                << ",\"details\":{\"format\":\"gguf\""
                << ",\"family\":\"" << json_escape(tags[i].family) << "\""
                << ",\"quantization_level\":\"" << json_escape(tags[i].quant) << "\"}}";
        }
        oss << "]}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    if (req.method == "GET" && req.path == "/api/ps") {
        const SessionStats st = engine_.health_stats();
        std::ostringstream oss;
        oss << "{\"models\":[{\"name\":\"" << json_escape(model_id_) << "\""
            << ",\"model\":\"" << json_escape(model_id_) << "\""
            << ",\"size\":" << st.ram_bytes
            << ",\"size_vram\":" << st.ram_bytes
            << ",\"details\":{\"format\":\"gguf\"}}]}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    if (req.method == "POST" && req.path == "/api/show") {
        std::string show_model = model_id_;
        if (!req.body.empty()) {
            JsonValue root;
            std::string parse_err;
            if (!parse_json(req.body, root, &parse_err) || root.kind != JsonValue::Kind::Object) {
                send_json_error(cs, 400, parse_err.empty() ? "Invalid JSON body" : parse_err, cors_origin_);
                return;
            }
            if (const JsonValue* v = root.find("model"); v && v->kind == JsonValue::Kind::String && !v->str_val.empty()) {
                show_model = v->str_val;
            } else if (const JsonValue* n = root.find("name"); n && n->kind == JsonValue::Kind::String && !n->str_val.empty()) {
                show_model = n->str_val;
            }
        }
        const std::string modelfile = "# OffRAM GGUF model\nFROM " + show_model;
        constexpr const char* kDefaultParams = "temperature 0.7\ntop_p 0.9\ntop_k 40\nrepeat_penalty 1.1";
        std::ostringstream oss;
        oss << "{\"modelfile\":\"" << json_escape(modelfile) << "\""
            << ",\"parameters\":\"" << json_escape(kDefaultParams) << "\""
            << ",\"template\":\"chatml\""
            << ",\"details\":{\"format\":\"gguf\"}}";
        send_http_response(cs, 200, "application/json", oss.str(), cors_origin_);
        return;
    }

    if (req.method == "POST" && req.path == "/api/chat") {
        InferenceSlotGuard slot_guard;
        if (!acquire_inference_slot(slot_guard, false)) return;
        handle_ollama_generation(cs, req.body, true, cors_origin_, engine_, model_id_, running_, headers_sent, ndjson_stream);
        return;
    }

    if (req.method == "POST" && req.path == "/api/generate") {
        InferenceSlotGuard slot_guard;
        if (!acquire_inference_slot(slot_guard, false)) return;
        handle_ollama_generation(cs, req.body, false, cors_origin_, engine_, model_id_, running_, headers_sent, ndjson_stream);
        return;
    }

        send_json_error(cs, 404, "Endpoint not found", cors_origin_);
    } catch (const std::exception& ex) {
        const std::string msg =
            (ex.what() != nullptr && ex.what()[0] != '\0') ? std::string(ex.what()) : std::string("Internal server error");
        handle_exception(msg);
    } catch (...) {
        handle_exception("Internal server error");
    }
}

} // namespace offram
