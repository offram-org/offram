#ifndef OFFRAM_CONFIG_HPP
#define OFFRAM_CONFIG_HPP

#include "io_backend.hpp"
#include "offram_json.hpp"
#include "offram_models.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace offram {

inline std::string offram_config_path() {
    if (const char* env = std::getenv("OFFRAM_CONFIG_PATH"); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    const std::filesystem::path base =
        (home != nullptr && home[0] != '\0') ? std::filesystem::path(home) : std::filesystem::path(".");
    return (base / ".offram" / "config.json").string();
}

struct OfframConfig {
    bool loaded_from_disk = false;
    int version = 1;
    std::string storage_mode = "auto";
    std::string ssd_dir;
    bool allow_internal_ssd = false;
    double max_ssd_gb = 0.0;
    double min_free_gb = 5.0;
    double max_session_tbw_gb = 16.0;
    std::string models_dir;
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    size_t ctx_tokens = 4096;
    size_t active_ram_tokens = 1024;
    int threads = 0;
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float repeat_penalty = 1.1f;

    uint64_t max_session_tbw_bytes() const {
        if (!std::isfinite(max_session_tbw_gb) || max_session_tbw_gb <= 0.0) {
            return 0;
        }
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const double bytes = max_session_tbw_gb * kGiB;
        constexpr double kTwoPow64 = 18446744073709551616.0;
        if (!std::isfinite(bytes) || bytes >= kTwoPow64) {
            return std::numeric_limits<uint64_t>::max();
        }
        return static_cast<uint64_t>(bytes);
    }
};

namespace detail {

inline uint64_t config_current_pid() {
#ifdef _WIN32
    return static_cast<uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

inline std::string config_ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

inline bool config_has_control_chars(std::string_view s) {
    for (unsigned char c : s) {
        if (c < 0x20 || c == 0x7F) {
            return true;
        }
    }
    return false;
}

inline bool config_has_ws_or_control(std::string_view s) {
    for (unsigned char c : s) {
        if (c <= 0x20 || c == 0x7F) {
            return true;
        }
    }
    return false;
}

inline bool is_valid_storage_mode(std::string_view mode) {
    return mode == "auto" ||
           mode == "ram" ||
           mode == "external_ssd" ||
           mode == "internal_ssd" ||
           mode == "ssd";
}

inline std::string format_config_double(double v) {
    if (v == 0.0) {
        v = 0.0;
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(15) << v;
    return oss.str();
}

inline std::string format_config_float(float v) {
    if (v == 0.0f) {
        v = 0.0f;
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(7) << v;
    return oss.str();
}

inline uint64_t saturating_gb_to_bytes(double gb) {
    if (!std::isfinite(gb) || gb <= 0.0) {
        return 0;
    }
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double bytes = gb * kGiB;
    constexpr double kTwoPow64 = 18446744073709551616.0;
    if (!std::isfinite(bytes) || bytes >= kTwoPow64) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(bytes);
}

inline void validate_offram_config(const OfframConfig& cfg, const std::string& prefix) {
    if (cfg.version != 1) {
        throw std::runtime_error(prefix + "unsupported config version " + std::to_string(cfg.version) +
                                 " (expected 1)");
    }
    if (!is_valid_storage_mode(cfg.storage_mode)) {
        throw std::runtime_error(prefix + "invalid storage_mode '" + cfg.storage_mode +
                                 "' (expected auto, ram, external_ssd, internal_ssd, or ssd)");
    }
    if (config_has_control_chars(cfg.ssd_dir)) {
        throw std::runtime_error(prefix + "ssd_dir must not contain control characters");
    }
    if (!std::isfinite(cfg.max_ssd_gb) || cfg.max_ssd_gb < 0.0) {
        throw std::runtime_error(prefix + "max_ssd_gb must be finite and >= 0");
    }
    if (!std::isfinite(cfg.min_free_gb) || cfg.min_free_gb < 0.0) {
        throw std::runtime_error(prefix + "min_free_gb must be finite and >= 0");
    }
    if (!std::isfinite(cfg.max_session_tbw_gb) || cfg.max_session_tbw_gb < 0.0) {
        throw std::runtime_error(prefix + "max_session_tbw_gb must be finite and >= 0");
    }
    if (config_has_control_chars(cfg.models_dir)) {
        throw std::runtime_error(prefix + "models_dir must not contain control characters");
    }
    if (cfg.host.empty() || config_has_ws_or_control(cfg.host)) {
        throw std::runtime_error(prefix + "host must be a non-empty hostname or IP without whitespace");
    }
    if (cfg.port == 0) {
        throw std::runtime_error(prefix + "port must be in 1..65535");
    }
    if (cfg.ctx_tokens == 0) {
        throw std::runtime_error(prefix + "ctx_tokens must be >= 1");
    }
    if (cfg.active_ram_tokens == 0) {
        throw std::runtime_error(prefix + "active_ram_tokens must be >= 1");
    }
    if (cfg.threads < 0) {
        throw std::runtime_error(prefix + "threads must be >= 0");
    }
    if (!std::isfinite(cfg.temperature) || cfg.temperature < 0.0f || cfg.temperature > 10.0f) {
        throw std::runtime_error(prefix + "temperature must be in [0, 10]");
    }
    if (!std::isfinite(cfg.top_p) || cfg.top_p <= 0.0f || cfg.top_p > 1.0f) {
        throw std::runtime_error(prefix + "top_p must be in (0, 1]");
    }
    if (cfg.top_k < 0) {
        throw std::runtime_error(prefix + "top_k must be >= 0");
    }
    if (!std::isfinite(cfg.repeat_penalty) || cfg.repeat_penalty <= 0.0f || cfg.repeat_penalty > 10.0f) {
        throw std::runtime_error(prefix + "repeat_penalty must be in (0, 10]");
    }
}

inline int64_t json_int_in_range(const JsonValue& v,
                                 const std::string& path,
                                 const char* key,
                                 int64_t min_val,
                                 int64_t max_val) {
    if (v.kind != JsonValue::Kind::Number || !std::isfinite(v.num_val) ||
        std::trunc(v.num_val) != v.num_val ||
        v.num_val < static_cast<double>(min_val) ||
        v.num_val > static_cast<double>(max_val)) {
        throw std::runtime_error("Invalid config in '" + path + "': field '" + key +
                                 "' must be an integer in [" + std::to_string(min_val) + ", " +
                                 std::to_string(max_val) + "]");
    }
    return static_cast<int64_t>(v.num_val);
}

inline size_t json_size_t_in_range(const JsonValue& v,
                                   const std::string& path,
                                   const char* key,
                                   size_t min_val,
                                   size_t max_val) {
    if (v.kind != JsonValue::Kind::Number || !std::isfinite(v.num_val) ||
        std::trunc(v.num_val) != v.num_val ||
        v.num_val < static_cast<double>(min_val) ||
        v.num_val > static_cast<double>(max_val)) {
        throw std::runtime_error("Invalid config in '" + path + "': field '" + key +
                                 "' must be an integer in [" + std::to_string(min_val) + ", " +
                                 std::to_string(max_val) + "]");
    }
    return static_cast<size_t>(v.num_val);
}

inline double json_number(const JsonValue& v, const std::string& path, const char* key) {
    if (v.kind != JsonValue::Kind::Number || !std::isfinite(v.num_val)) {
        throw std::runtime_error("Invalid config in '" + path + "': field '" + key + "' must be a finite number");
    }
    return v.num_val;
}

inline std::string json_string(const JsonValue& v, const std::string& path, const char* key) {
    if (v.kind != JsonValue::Kind::String) {
        throw std::runtime_error("Invalid config in '" + path + "': field '" + key + "' must be a string");
    }
    return v.str_val;
}

inline bool json_bool(const JsonValue& v, const std::string& path, const char* key) {
    if (v.kind != JsonValue::Kind::Bool) {
        throw std::runtime_error("Invalid config in '" + path + "': field '" + key + "' must be a boolean");
    }
    return v.bool_val;
}

inline int64_t parse_strict_i64(std::string_view val, const std::string& key, int64_t min_val, int64_t max_val) {
    if (val.empty()) {
        throw std::runtime_error("Config key '" + key + "' requires an integer value");
    }
    int64_t parsed = 0;
    const char* begin = val.data();
    const char* end = val.data() + val.size();
    auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec != std::errc{} || ptr != end || parsed < min_val || parsed > max_val) {
        throw std::runtime_error("Invalid value '" + std::string(val) + "' for '" + key +
                                 "' (expected integer in [" + std::to_string(min_val) + ", " +
                                 std::to_string(max_val) + "])");
    }
    return parsed;
}

inline uint64_t parse_strict_u64(std::string_view val, const std::string& key, uint64_t min_val, uint64_t max_val) {
    if (val.empty()) {
        throw std::runtime_error("Config key '" + key + "' requires an unsigned integer value");
    }
    uint64_t parsed = 0;
    const char* begin = val.data();
    const char* end = val.data() + val.size();
    auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec != std::errc{} || ptr != end || parsed < min_val || parsed > max_val) {
        throw std::runtime_error("Invalid value '" + std::string(val) + "' for '" + key +
                                 "' (expected integer in [" + std::to_string(min_val) + ", " +
                                 std::to_string(max_val) + "])");
    }
    return parsed;
}

inline double parse_strict_double(std::string_view val, const std::string& key) {
    if (val.empty() || config_has_ws_or_control(val)) {
        throw std::runtime_error("Invalid numeric value '" + std::string(val) + "' for '" + key + "'");
    }
    double parsed = 0.0;
    const char* begin = val.data();
    const char* end = val.data() + val.size();
    auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec != std::errc{} || ptr != end || !std::isfinite(parsed)) {
        throw std::runtime_error("Invalid numeric value '" + std::string(val) + "' for '" + key + "'");
    }
    return parsed;
}

inline bool parse_strict_bool(std::string_view val, const std::string& key) {
    const std::string lower = config_ascii_lower(val);
    if (lower == "true" || lower == "1" || lower == "yes" || lower == "on") {
        return true;
    }
    if (lower == "false" || lower == "0" || lower == "no" || lower == "off") {
        return false;
    }
    throw std::runtime_error("Invalid boolean value '" + std::string(val) + "' for '" + key +
                             "' (expected true/false)");
}

inline bool is_all_ascii_digits(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    for (unsigned char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    return true;
}

inline bool parse_orphan_spill_pid(std::string_view filename, uint64_t& out_pid) {
    constexpr std::string_view kExt = ".offram";
    if (filename.size() <= kExt.size() ||
        filename.substr(filename.size() - kExt.size()) != kExt) {
        return false;
    }
    const std::string_view stem = filename.substr(0, filename.size() - kExt.size());

    static constexpr std::array<std::string_view, 3> kPrefixes = {
        "offram_kv_",
        "paged_",
        "serve_",
    };

    std::string_view rest;
    bool matched_prefix = false;
    for (std::string_view prefix : kPrefixes) {
        if (stem.size() > prefix.size() && stem.compare(0, prefix.size(), prefix) == 0) {
            rest = stem.substr(prefix.size());
            matched_prefix = true;
            break;
        }
    }
    if (!matched_prefix) {
        return false;
    }

    const size_t sep = rest.find('_');
    if (sep == std::string_view::npos) {
        return false;
    }
    const std::string_view pid_sv = rest.substr(0, sep);
    const std::string_view counter_sv = rest.substr(sep + 1);
    if (!is_all_ascii_digits(pid_sv) || !is_all_ascii_digits(counter_sv)) {
        return false;
    }

    uint64_t pid = 0;
    const char* begin = pid_sv.data();
    const char* end = pid_sv.data() + pid_sv.size();
    auto [ptr, ec] = std::from_chars(begin, end, pid);
    if (ec != std::errc{} || ptr != end || pid == 0) {
        return false;
    }
    out_pid = pid;
    return true;
}

inline bool is_pid_alive(uint64_t pid_val) {
    if (pid_val == 0) {
        return true;
    }
    if (pid_val == config_current_pid()) {
        return true;
    }
#ifdef _WIN32
    if (pid_val > static_cast<uint64_t>(std::numeric_limits<DWORD>::max())) {
        return true;
    }
    const DWORD pid = static_cast<DWORD>(pid_val);
    HANDLE proc = ::OpenProcess(SYNCHRONIZE, FALSE, pid);
    if (proc == nullptr) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_ACCESS_DENIED) {
            return true;
        }
        return false;
    }
    const DWORD wait_rc = ::WaitForSingleObject(proc, 0);
    ::CloseHandle(proc);
    return wait_rc == WAIT_TIMEOUT || wait_rc == WAIT_FAILED;
#else
    if (pid_val > static_cast<uint64_t>(std::numeric_limits<pid_t>::max())) {
        return true;
    }
    const pid_t pid = static_cast<pid_t>(pid_val);
    if (::kill(pid, 0) == 0) {
        return true;
    }
    if (errno == EPERM) {
        return true;
    }
    return errno != ESRCH;
#endif
}

#ifdef __APPLE__
inline bool is_posix_dir_writable(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::path probe = path;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        ec.clear();
        const std::filesystem::path parent = probe.parent_path();
        if (parent == probe) {
            break;
        }
        probe = parent;
    }
    if (probe.empty() || !std::filesystem::is_directory(probe, ec) || ec) {
        return false;
    }
    return ::access(probe.c_str(), W_OK | X_OK) == 0;
}
#elif !defined(_WIN32)
inline bool is_distinct_writable_mountpoint(const std::filesystem::path& mount_dir, dev_t& out_dev) {
    const std::filesystem::path parent = mount_dir.parent_path();
    if (parent.empty()) {
        return false;
    }
    struct stat st{};
    struct stat parent_st{};
    if (::stat(mount_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        return false;
    }
    if (::stat(parent.c_str(), &parent_st) != 0) {
        return false;
    }
    if (st.st_dev == parent_st.st_dev) {
        return false;
    }
    if (::access(mount_dir.c_str(), W_OK | X_OK) != 0) {
        return false;
    }
    out_dev = st.st_dev;
    return true;
}

inline bool probe_existing_ancestor_dev(const std::filesystem::path& path, dev_t& out_dev) {
    std::error_code ec;
    std::filesystem::path probe = path.empty() ? std::filesystem::current_path(ec) : path;
    if (ec) {
        return false;
    }
    if (probe.is_relative()) {
        std::filesystem::path abs_p = std::filesystem::absolute(probe, ec);
        if (!ec && !abs_p.empty()) {
            probe = std::move(abs_p);
        }
        ec.clear();
    }
    probe = probe.lexically_normal();
    while (!probe.empty()) {
        if (std::filesystem::exists(probe, ec) && !ec) {
            struct stat st{};
            if (::stat(probe.c_str(), &st) == 0) {
                out_dev = st.st_dev;
                return true;
            }
            return false;
        }
        ec.clear();
        std::filesystem::path parent = probe.parent_path();
        if (parent == probe) {
            break;
        }
        probe = std::move(parent);
    }
    return false;
}
#endif // !__APPLE__ && !_WIN32

} // namespace detail

inline std::string serialize_offram_config_json(const OfframConfig& cfg) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\n"
        << "  \"version\": " << cfg.version << ",\n"
        << "  \"storage_mode\": \"" << json_escape(cfg.storage_mode) << "\",\n"
        << "  \"ssd_dir\": \"" << json_escape(cfg.ssd_dir) << "\",\n"
        << "  \"allow_internal_ssd\": " << (cfg.allow_internal_ssd ? "true" : "false") << ",\n"
        << "  \"max_ssd_gb\": " << detail::format_config_double(cfg.max_ssd_gb) << ",\n"
        << "  \"min_free_gb\": " << detail::format_config_double(cfg.min_free_gb) << ",\n"
        << "  \"max_session_tbw_gb\": " << detail::format_config_double(cfg.max_session_tbw_gb) << ",\n"
        << "  \"models_dir\": \"" << json_escape(cfg.models_dir) << "\",\n"
        << "  \"host\": \"" << json_escape(cfg.host) << "\",\n"
        << "  \"port\": " << static_cast<unsigned>(cfg.port) << ",\n"
        << "  \"ctx_tokens\": " << cfg.ctx_tokens << ",\n"
        << "  \"active_ram_tokens\": " << cfg.active_ram_tokens << ",\n"
        << "  \"threads\": " << cfg.threads << ",\n"
        << "  \"temperature\": " << detail::format_config_float(cfg.temperature) << ",\n"
        << "  \"top_p\": " << detail::format_config_float(cfg.top_p) << ",\n"
        << "  \"top_k\": " << cfg.top_k << ",\n"
        << "  \"repeat_penalty\": " << detail::format_config_float(cfg.repeat_penalty) << "\n"
        << "}\n";
    return oss.str();
}

inline OfframConfig load_offram_config(const std::string& path) {
    OfframConfig cfg;
    std::error_code ec;
    const std::filesystem::path fs_path(path);
    const bool exists = std::filesystem::exists(fs_path, ec);
    if (ec) {
        throw std::runtime_error("Failed to inspect config file '" + path + "': " + ec.message());
    }
    if (!exists) {
        cfg.loaded_from_disk = false;
        return cfg;
    }
    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
        throw std::runtime_error("Config path '" + path + "' is not a regular file");
    }

    std::ifstream in(fs_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open config file '" + path + "'");
    }
    std::ostringstream buf;
    buf << in.rdbuf();
    if (in.bad()) {
        throw std::runtime_error("Failed to read config file '" + path + "'");
    }

    JsonValue root;
    std::string json_err;
    if (!parse_json(buf.str(), root, &json_err)) {
        throw std::runtime_error("Invalid JSON in config file '" + path + "': " + json_err);
    }
    if (root.kind != JsonValue::Kind::Object) {
        throw std::runtime_error("Config file '" + path + "' must contain a JSON object");
    }

    constexpr uint64_t kMaxTokU64 = (uint64_t{1} << 40);
    const size_t kMaxTokenCount = static_cast<size_t>(
        std::min<uint64_t>(kMaxTokU64, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
    if (const JsonValue* v = root.find("version")) {
        cfg.version = static_cast<int>(detail::json_int_in_range(*v, path, "version", 1, 1));
    }
    if (const JsonValue* v = root.find("storage_mode")) {
        cfg.storage_mode = detail::json_string(*v, path, "storage_mode");
    }
    if (const JsonValue* v = root.find("ssd_dir")) {
        cfg.ssd_dir = detail::json_string(*v, path, "ssd_dir");
    }
    if (const JsonValue* v = root.find("allow_internal_ssd")) {
        cfg.allow_internal_ssd = detail::json_bool(*v, path, "allow_internal_ssd");
    }
    if (const JsonValue* v = root.find("max_ssd_gb")) {
        cfg.max_ssd_gb = detail::json_number(*v, path, "max_ssd_gb");
    }
    if (const JsonValue* v = root.find("min_free_gb")) {
        cfg.min_free_gb = detail::json_number(*v, path, "min_free_gb");
    }
    if (const JsonValue* v = root.find("max_session_tbw_gb")) {
        cfg.max_session_tbw_gb = detail::json_number(*v, path, "max_session_tbw_gb");
    }
    if (const JsonValue* v = root.find("models_dir")) {
        cfg.models_dir = detail::json_string(*v, path, "models_dir");
    }
    if (const JsonValue* v = root.find("host")) {
        cfg.host = detail::json_string(*v, path, "host");
    }
    if (const JsonValue* v = root.find("port")) {
        cfg.port = static_cast<uint16_t>(detail::json_int_in_range(*v, path, "port", 1, 65535));
    }
    if (const JsonValue* v = root.find("ctx_tokens")) {
        cfg.ctx_tokens = detail::json_size_t_in_range(*v, path, "ctx_tokens", 1, kMaxTokenCount);
    }
    if (const JsonValue* v = root.find("active_ram_tokens")) {
        cfg.active_ram_tokens = detail::json_size_t_in_range(*v, path, "active_ram_tokens", 1, kMaxTokenCount);
    }
    if (const JsonValue* v = root.find("threads")) {
        cfg.threads = static_cast<int>(detail::json_int_in_range(
            *v, path, "threads", 0, std::numeric_limits<int>::max()));
    }
    if (const JsonValue* v = root.find("temperature")) {
        cfg.temperature = static_cast<float>(detail::json_number(*v, path, "temperature"));
    }
    if (const JsonValue* v = root.find("top_p")) {
        cfg.top_p = static_cast<float>(detail::json_number(*v, path, "top_p"));
    }
    if (const JsonValue* v = root.find("top_k")) {
        cfg.top_k = static_cast<int>(detail::json_int_in_range(
            *v, path, "top_k", 0, std::numeric_limits<int>::max()));
    }
    if (const JsonValue* v = root.find("repeat_penalty")) {
        cfg.repeat_penalty = static_cast<float>(detail::json_number(*v, path, "repeat_penalty"));
    }

    detail::validate_offram_config(cfg, "Invalid config in '" + path + "': ");
    cfg.loaded_from_disk = true;
    return cfg;
}

inline OfframConfig load_offram_config() {
    return load_offram_config(offram_config_path());
}

inline void save_offram_config(const OfframConfig& cfg, const std::string& path) {
    if (path.empty()) {
        throw std::runtime_error("Config path cannot be empty");
    }
    detail::validate_offram_config(cfg, "Invalid config for '" + path + "': ");

    const std::filesystem::path target(path);
    std::error_code ec;
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path(), ec);
        if (ec) {
            throw std::runtime_error("Failed to create config directory '" +
                                     target.parent_path().string() + "': " + ec.message());
        }
    }

    const std::string payload = serialize_offram_config_json(cfg);
    const std::filesystem::path tmp_path(path + ".tmp." + std::to_string(detail::config_current_pid()));

    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            throw std::runtime_error("Failed to create temporary config file '" + tmp_path.string() + "'");
        }
        out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        out.flush();
        if (!out) {
            out.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            throw std::runtime_error("Failed to write temporary config file '" + tmp_path.string() + "'");
        }
        out.close();
        if (out.fail()) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            throw std::runtime_error("Failed to close temporary config file '" + tmp_path.string() + "'");
        }
    }

    std::filesystem::rename(tmp_path, target, ec);
#ifdef _WIN32
    if (ec) {
        if (::MoveFileExA(tmp_path.string().c_str(),
                          target.string().c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            ec.clear();
        } else {
            const DWORD win_err = ::GetLastError();
            if (win_err != 0) {
                ec = std::error_code(static_cast<int>(win_err), std::system_category());
            }
        }
    }
#endif
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        throw std::runtime_error("Failed to save config file '" + path + "': " + ec.message());
    }
}

inline void save_offram_config(const OfframConfig& cfg) {
    save_offram_config(cfg, offram_config_path());
}

inline std::vector<std::string> list_config_keys() {
    return {
        "version",
        "storage_mode",
        "ssd_dir",
        "allow_internal_ssd",
        "max_ssd_gb",
        "min_free_gb",
        "max_session_tbw_gb",
        "models_dir",
        "host",
        "port",
        "ctx_tokens",
        "active_ram_tokens",
        "threads",
        "temperature",
        "top_p",
        "top_k",
        "repeat_penalty",
    };
}

inline std::string get_config_key(const OfframConfig& cfg, const std::string& key) {
    if (key == "version") return std::to_string(cfg.version);
    if (key == "storage_mode") return cfg.storage_mode;
    if (key == "ssd_dir") return cfg.ssd_dir;
    if (key == "allow_internal_ssd") return cfg.allow_internal_ssd ? "true" : "false";
    if (key == "max_ssd_gb") return detail::format_config_double(cfg.max_ssd_gb);
    if (key == "min_free_gb") return detail::format_config_double(cfg.min_free_gb);
    if (key == "max_session_tbw_gb") return detail::format_config_double(cfg.max_session_tbw_gb);
    if (key == "models_dir") return cfg.models_dir;
    if (key == "host") return cfg.host;
    if (key == "port") return std::to_string(static_cast<unsigned>(cfg.port));
    if (key == "ctx_tokens") return std::to_string(cfg.ctx_tokens);
    if (key == "active_ram_tokens") return std::to_string(cfg.active_ram_tokens);
    if (key == "threads") return std::to_string(cfg.threads);
    if (key == "temperature") return detail::format_config_float(cfg.temperature);
    if (key == "top_p") return detail::format_config_float(cfg.top_p);
    if (key == "top_k") return std::to_string(cfg.top_k);
    if (key == "repeat_penalty") return detail::format_config_float(cfg.repeat_penalty);
    throw std::runtime_error("Unknown config key: '" + key + "'");
}

inline void set_config_key(OfframConfig& cfg, const std::string& key, const std::string& val) {
    OfframConfig next = cfg;
    constexpr uint64_t kMaxTokU64 = (uint64_t{1} << 40);
    constexpr uint64_t kMaxTokenCount =
        std::min<uint64_t>(kMaxTokU64, static_cast<uint64_t>(std::numeric_limits<size_t>::max()));

    if (key == "version") {
        next.version = static_cast<int>(detail::parse_strict_i64(val, key, 1, 1));
    } else if (key == "storage_mode") {
        next.storage_mode = val;
    } else if (key == "ssd_dir") {
        next.ssd_dir = val;
    } else if (key == "allow_internal_ssd") {
        next.allow_internal_ssd = detail::parse_strict_bool(val, key);
    } else if (key == "max_ssd_gb") {
        next.max_ssd_gb = detail::parse_strict_double(val, key);
    } else if (key == "min_free_gb") {
        next.min_free_gb = detail::parse_strict_double(val, key);
    } else if (key == "max_session_tbw_gb") {
        next.max_session_tbw_gb = detail::parse_strict_double(val, key);
    } else if (key == "models_dir") {
        next.models_dir = val;
    } else if (key == "host") {
        next.host = val;
    } else if (key == "port") {
        next.port = static_cast<uint16_t>(detail::parse_strict_u64(val, key, 1, 65535));
    } else if (key == "ctx_tokens") {
        next.ctx_tokens = static_cast<size_t>(detail::parse_strict_u64(val, key, 1, kMaxTokenCount));
    } else if (key == "active_ram_tokens") {
        next.active_ram_tokens = static_cast<size_t>(detail::parse_strict_u64(val, key, 1, kMaxTokenCount));
    } else if (key == "threads") {
        next.threads = static_cast<int>(detail::parse_strict_i64(
            val, key, 0, std::numeric_limits<int>::max()));
    } else if (key == "temperature") {
        next.temperature = static_cast<float>(detail::parse_strict_double(val, key));
    } else if (key == "top_p") {
        next.top_p = static_cast<float>(detail::parse_strict_double(val, key));
    } else if (key == "top_k") {
        next.top_k = static_cast<int>(detail::parse_strict_i64(
            val, key, 0, std::numeric_limits<int>::max()));
    } else if (key == "repeat_penalty") {
        next.repeat_penalty = static_cast<float>(detail::parse_strict_double(val, key));
    } else {
        throw std::runtime_error("Unknown config key: '" + key + "'");
    }

    detail::validate_offram_config(next, "Invalid config value: ");
    cfg = std::move(next);
}

inline double recommended_max_ssd_gb(uint64_t available_bytes, double min_free_gb = 5.0) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double avail_gb = static_cast<double>(available_bytes) / kGiB;
    const double safe_min_free = (std::isfinite(min_free_gb) && min_free_gb > 0.0) ? min_free_gb : 0.0;
    const double usable_gb = std::max(0.0, avail_gb - safe_min_free);
    if (usable_gb < 1.0) {
        return std::max(0.0, std::floor(usable_gb * 10.0) / 10.0);
    }
    const double ten_pct = std::floor(avail_gb * 0.10);
    const double clamped = std::clamp(ten_pct, 4.0, 32.0);
    return std::min(clamped, std::floor(usable_gb));
}

inline bool probe_volume_space(const std::filesystem::path& path, std::filesystem::space_info& out) {
    out = std::filesystem::space_info{0, 0, 0};
    std::error_code ec;
    std::filesystem::path cur = path.empty() ? std::filesystem::current_path(ec) : path;
    if (ec) {
        return false;
    }
    if (cur.is_relative()) {
        std::filesystem::path abs_cur = std::filesystem::absolute(cur, ec);
        if (!ec && !abs_cur.empty()) {
            cur = std::move(abs_cur);
        }
        ec.clear();
    }
    cur = cur.lexically_normal();

    while (!cur.empty()) {
        if (std::filesystem::exists(cur, ec) && !ec) {
            const std::filesystem::space_info info = std::filesystem::space(cur, ec);
            if (!ec && info.available != static_cast<uintmax_t>(-1)) {
                out = info;
                return true;
            }
            return false;
        }
        ec.clear();
        std::filesystem::path parent = cur.parent_path();
        if (parent == cur) {
            break;
        }
        cur = std::move(parent);
    }
    return false;
}

inline uint64_t compute_effective_ssd_quota_bytes(const std::filesystem::path& dir,
                                                  double max_ssd_gb,
                                                  double min_free_gb,
                                                  uint64_t existing_file_bytes = 0) {
    std::filesystem::space_info space{};
    if (!probe_volume_space(dir, space)) {
        return 0;
    }

    const uint64_t avail = static_cast<uint64_t>(space.available);
    const uint64_t avail_with_self =
        (existing_file_bytes > std::numeric_limits<uint64_t>::max() - avail)
            ? std::numeric_limits<uint64_t>::max()
            : (avail + existing_file_bytes);

    const double safe_min_free = (std::isfinite(min_free_gb) && min_free_gb > 0.0) ? min_free_gb : 0.0;
    const uint64_t min_free_bytes = detail::saturating_gb_to_bytes(safe_min_free);
    const uint64_t free_budget = (avail_with_self > min_free_bytes) ? (avail_with_self - min_free_bytes) : 0;

    if (std::isfinite(max_ssd_gb) && max_ssd_gb > 0.0) {
        const uint64_t requested = detail::saturating_gb_to_bytes(max_ssd_gb);
        return std::min(requested, free_budget);
    }

    const double rec_gb = recommended_max_ssd_gb(avail_with_self, safe_min_free);
    const uint64_t rec_bytes = detail::saturating_gb_to_bytes(rec_gb);
    return std::min(rec_bytes, free_budget);
}

struct StorageTarget {
    std::string mode;
    std::string label;
    std::string dir;
    uint64_t free_bytes = 0;
    uint64_t capacity_bytes = 0;
    double default_quota_gb = 0.0;
    bool recommended = false;
    bool allow_internal_ssd = false;
    std::string note;
};

inline std::vector<StorageTarget> discover_storage_targets(double min_free_gb = 5.0) {
    constexpr uint64_t kMinRecommendedFreeBytes = 6ULL * 1024ULL * 1024ULL * 1024ULL;
    const double safe_min_free = (std::isfinite(min_free_gb) && min_free_gb > 0.0) ? min_free_gb : 0.0;
    std::vector<StorageTarget> targets;

#ifdef __APPLE__
    std::vector<StorageTarget> external_targets;
    std::error_code ec;
    const std::filesystem::path volumes_dir("/Volumes");
    if (std::filesystem::exists(volumes_dir, ec) && !ec &&
        std::filesystem::is_directory(volumes_dir, ec) && !ec) {
        std::filesystem::directory_iterator it(
            volumes_dir, std::filesystem::directory_options::skip_permission_denied, ec);
        if (!ec) {
            for (const auto& entry : it) {
                std::error_code entry_ec;
                if (!std::filesystem::is_directory(entry.path(), entry_ec) || entry_ec) {
                    continue;
                }
                const std::string vol_path = entry.path().string();
                if (!is_external_or_non_macos_volume(vol_path)) {
                    continue;
                }
                if (!detail::is_posix_dir_writable(entry.path())) {
                    continue;
                }
                std::filesystem::space_info space{};
                if (!probe_volume_space(entry.path(), space)) {
                    continue;
                }
                StorageTarget t;
                t.mode = "external_ssd";
                t.label = entry.path().filename().string();
                t.dir = (entry.path() / "offram-cache").string();
                t.free_bytes = static_cast<uint64_t>(space.available);
                t.capacity_bytes = static_cast<uint64_t>(space.capacity);
                t.default_quota_gb = recommended_max_ssd_gb(t.free_bytes, safe_min_free);
                t.allow_internal_ssd = false;
                external_targets.push_back(std::move(t));
            }
        }
    }

    std::sort(external_targets.begin(), external_targets.end(),
              [](const StorageTarget& a, const StorageTarget& b) { return a.dir < b.dir; });

    bool found_recommended_external = false;
    for (auto& ext : external_targets) {
        if (!found_recommended_external && ext.free_bytes >= kMinRecommendedFreeBytes) {
            ext.recommended = true;
            found_recommended_external = true;
        }
        targets.push_back(std::move(ext));
    }

    StorageTarget ram;
    ram.mode = "ram";
    ram.label = "RAM (in-memory only)";
    ram.dir = "mem://";
    ram.recommended = !found_recommended_external;
    ram.note = "Zero SSD writes; KV cache stays in RAM.";
    targets.push_back(std::move(ram));

    StorageTarget internal_ssd;
    internal_ssd.mode = "internal_ssd";
    internal_ssd.label = "Internal Mac SSD";
    internal_ssd.dir = default_cache_dir();
    {
        std::filesystem::space_info space{};
        if (probe_volume_space(internal_ssd.dir, space)) {
            internal_ssd.free_bytes = static_cast<uint64_t>(space.available);
            internal_ssd.capacity_bytes = static_cast<uint64_t>(space.capacity);
            internal_ssd.default_quota_gb = recommended_max_ssd_gb(internal_ssd.free_bytes, safe_min_free);
        }
    }
    internal_ssd.recommended = false;
    internal_ssd.allow_internal_ssd = true;
    internal_ssd.note = "Warning: writes KV spill pages to internal Apple SSD (SSD wear; explicit opt-in required).";
    targets.push_back(std::move(internal_ssd));

#elif defined(_WIN32)
    StorageTarget def_ssd;
    def_ssd.mode = "ssd";
    def_ssd.label = "Default SSD cache";
    def_ssd.dir = default_cache_dir();
    {
        std::filesystem::space_info space{};
        if (probe_volume_space(def_ssd.dir, space)) {
            def_ssd.free_bytes = static_cast<uint64_t>(space.available);
            def_ssd.capacity_bytes = static_cast<uint64_t>(space.capacity);
            def_ssd.default_quota_gb = recommended_max_ssd_gb(def_ssd.free_bytes, safe_min_free);
        }
    }
    def_ssd.recommended = true;
    targets.push_back(std::move(def_ssd));

    for (char letter = 'D'; letter <= 'Z'; ++letter) {
        const std::string root = std::string(1, letter) + ":\\";
        const UINT dtype = ::GetDriveTypeA(root.c_str());
        if (dtype != DRIVE_FIXED && dtype != DRIVE_REMOVABLE) {
            continue;
        }
        const DWORD attrs = ::GetFileAttributesA(root.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            continue;
        }
        std::error_code ec;
        const std::filesystem::space_info space = std::filesystem::space(root, ec);
        if (ec || space.available == static_cast<uintmax_t>(-1) ||
            space.available < kMinRecommendedFreeBytes) {
            continue;
        }
        StorageTarget drv;
        drv.mode = "ssd";
        drv.label = std::string("Drive ") + letter + ":";
        drv.dir = root + "offram-cache";
        drv.free_bytes = static_cast<uint64_t>(space.available);
        drv.capacity_bytes = static_cast<uint64_t>(space.capacity);
        drv.default_quota_gb = recommended_max_ssd_gb(drv.free_bytes, safe_min_free);
        drv.recommended = false;
        targets.push_back(std::move(drv));
    }

    StorageTarget ram;
    ram.mode = "ram";
    ram.label = "RAM (in-memory only)";
    ram.dir = "mem://";
    ram.recommended = false;
    ram.note = "Zero SSD writes; KV cache stays in RAM.";
    targets.push_back(std::move(ram));

#else
    std::unordered_set<dev_t> seen_devs;

    StorageTarget def_ssd;
    def_ssd.mode = "ssd";
    def_ssd.label = "Default SSD cache";
    def_ssd.dir = default_cache_dir();
    {
        std::filesystem::space_info space{};
        if (probe_volume_space(def_ssd.dir, space)) {
            def_ssd.free_bytes = static_cast<uint64_t>(space.available);
            def_ssd.capacity_bytes = static_cast<uint64_t>(space.capacity);
            def_ssd.default_quota_gb = recommended_max_ssd_gb(def_ssd.free_bytes, safe_min_free);
        }
        dev_t def_dev{};
        if (detail::probe_existing_ancestor_dev(def_ssd.dir, def_dev)) {
            seen_devs.insert(def_dev);
        }
    }
    def_ssd.recommended = true;
    targets.push_back(std::move(def_ssd));

    std::vector<StorageTarget> mount_targets;
    auto try_mount_candidate = [&](const std::filesystem::path& mount_dir) {
        dev_t dev{};
        if (!detail::is_distinct_writable_mountpoint(mount_dir, dev)) {
            return;
        }
        if (!seen_devs.insert(dev).second) {
            return;
        }
        std::filesystem::space_info space{};
        if (!probe_volume_space(mount_dir, space) || space.available < kMinRecommendedFreeBytes) {
            return;
        }
        StorageTarget t;
        t.mode = "ssd";
        t.label = mount_dir.filename().string();
        t.dir = (mount_dir / "offram-cache").string();
        t.free_bytes = static_cast<uint64_t>(space.available);
        t.capacity_bytes = static_cast<uint64_t>(space.capacity);
        t.default_quota_gb = recommended_max_ssd_gb(t.free_bytes, safe_min_free);
        t.recommended = false;
        mount_targets.push_back(std::move(t));
    };

    auto scan_one_level = [&](const std::filesystem::path& root) {
        std::error_code ec;
        if (!std::filesystem::exists(root, ec) || ec ||
            !std::filesystem::is_directory(root, ec) || ec) {
            return;
        }
        std::filesystem::directory_iterator it(
            root, std::filesystem::directory_options::skip_permission_denied, ec);
        if (ec) {
            return;
        }
        for (const auto& entry : it) {
            std::error_code entry_ec;
            if (!std::filesystem::is_directory(entry.path(), entry_ec) || entry_ec) {
                continue;
            }
            try_mount_candidate(entry.path());
        }
    };

    auto scan_two_levels = [&](const std::filesystem::path& root) {
        std::error_code ec;
        if (!std::filesystem::exists(root, ec) || ec ||
            !std::filesystem::is_directory(root, ec) || ec) {
            return;
        }
        std::filesystem::directory_iterator it(
            root, std::filesystem::directory_options::skip_permission_denied, ec);
        if (ec) {
            return;
        }
        for (const auto& user_entry : it) {
            std::error_code user_ec;
            if (!std::filesystem::is_directory(user_entry.path(), user_ec) || user_ec) {
                continue;
            }
            scan_one_level(user_entry.path());
        }
    };

    scan_one_level("/mnt");
    scan_two_levels("/media");
    scan_two_levels("/run/media");

    std::sort(mount_targets.begin(), mount_targets.end(),
              [](const StorageTarget& a, const StorageTarget& b) { return a.dir < b.dir; });
    for (auto& mt : mount_targets) {
        targets.push_back(std::move(mt));
    }

    StorageTarget ram;
    ram.mode = "ram";
    ram.label = "RAM (in-memory only)";
    ram.dir = "mem://";
    ram.recommended = false;
    ram.note = "Zero SSD writes; KV cache stays in RAM.";
    targets.push_back(std::move(ram));
#endif

    return targets;
}

struct OrphanSweepStats {
    size_t files_removed = 0;
    uint64_t bytes_freed = 0;
};

inline OrphanSweepStats sweep_orphan_spill_files(const std::filesystem::path& dir) {
    OrphanSweepStats stats{};
    if (dir.empty()) {
        return stats;
    }

    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec ||
        !std::filesystem::is_directory(dir, ec) || ec) {
        return stats;
    }

    std::filesystem::directory_iterator it(
        dir, std::filesystem::directory_options::skip_permission_denied, ec);
    if (ec) {
        return stats;
    }

    for (const auto& entry : it) {
        std::error_code entry_ec;
        if (entry.is_symlink(entry_ec) || entry_ec) {
            continue;
        }
        if (!entry.is_regular_file(entry_ec) || entry_ec) {
            continue;
        }

        const std::string filename = entry.path().filename().string();
        uint64_t pid = 0;
        if (!detail::parse_orphan_spill_pid(filename, pid)) {
            continue;
        }
        if (detail::is_pid_alive(pid)) {
            continue;
        }

        uint64_t file_bytes = std::filesystem::file_size(entry.path(), entry_ec);
        if (entry_ec) {
            file_bytes = 0;
            entry_ec.clear();
        }
        const bool removed = std::filesystem::remove(entry.path(), entry_ec);
        if (!entry_ec && removed) {
            ++stats.files_removed;
            stats.bytes_freed += file_bytes;
        }
    }

    return stats;
}

} // namespace offram

#endif // OFFRAM_CONFIG_HPP
