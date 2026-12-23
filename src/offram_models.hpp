#ifndef OFFRAM_MODELS_HPP
#define OFFRAM_MODELS_HPP

#include "gguf_model.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
#include <cstring>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace offram {

struct ModelCatalogEntry {
    const char* alias;
    const char* filename;
    const char* url;
};

inline std::vector<ModelCatalogEntry> builtin_model_catalog() {
    return {
        {"qwen2.5:3b", "qwen2.5-3b-instruct-q4_0.gguf",
         "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_0.gguf"},
        {"qwen2.5:7b", "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
         "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"},
        {"qwen2.5:0.5b", "qwen2.5-0.5b-instruct-q4_k_m.gguf",
         "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"},
        {"qwen2.5:1.5b", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
         "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"},
        {"qwen2.5", "qwen2.5-3b-instruct-q4_0.gguf",
         "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_0.gguf"},
        {"qwen2.5:latest", "qwen2.5-3b-instruct-q4_0.gguf",
         "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_0.gguf"},
        {"qwen2.5-coder:7b", "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
         "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf"},
        {"qwen2.5-coder", "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
         "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf"},
        {"llama3.2:3b", "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
         "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf"},
        {"llama3.2:1b", "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
         "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"},
        {"llama3.2", "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
         "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf"},
        {"llama3.2:latest", "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
         "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf"},
        {"qwen3:4b", "Qwen3-4B-Q4_K_M.gguf",
         "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"},
        {"qwen3:8b", "Qwen3-8B-Q4_K_M.gguf",
         "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf"},
        {"qwen3:30b-a3b", "Qwen3-30B-A3B-Q4_K_M.gguf",
         "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"},
        {"mixtral:8x7b", "mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf",
         "https://huggingface.co/TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF/resolve/main/mixtral-8x7b-instruct-v0.1.Q4_K_M.gguf"},
        {"gemma3:4b", "gemma-3-4b-it-Q4_K_M.gguf",
         "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf"},
    };
}

namespace detail {

inline std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

inline bool has_gguf_suffix(std::string_view name) {
    if (name.size() < 5) return false;
    return ascii_lower(name.substr(name.size() - 5)) == ".gguf";
}

inline bool has_valid_gguf_magic(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    uint8_t magic[4] = {};
    if (!in.read(reinterpret_cast<char*>(magic), 4)) {
        return false;
    }
    const uint32_t magic_u32 = static_cast<uint32_t>(magic[0]) |
                               (static_cast<uint32_t>(magic[1]) << 8) |
                               (static_cast<uint32_t>(magic[2]) << 16) |
                               (static_cast<uint32_t>(magic[3]) << 24);
    return magic_u32 == 0x46554747u;
}

inline bool has_control_or_ws(std::string_view s) {
    for (unsigned char c : s) {
        if (c <= 0x20 || c == 0x7F) return true;
    }
    return false;
}

inline std::string default_offram_subdir(const char* subdir) {
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    std::filesystem::path base = (home != nullptr && home[0] != '\0') ? std::filesystem::path(home) : std::filesystem::path(".");
    return (base / ".offram" / subdir).string();
}

inline std::string env_or_offram_subdir(const char* env_name, const char* subdir) {
    if (const char* env = std::getenv(env_name); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
    return default_offram_subdir(subdir);
}

inline std::string& configured_models_dir_ref() {
    static std::string dir;
    return dir;
}

inline std::string resolved_models_dir() {
    if (const char* env = std::getenv("OFFRAM_MODELS_DIR"); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
    if (const std::string& configured = configured_models_dir_ref(); !configured.empty()) {
        return configured;
    }
    return default_offram_subdir("models");
}

inline std::vector<std::filesystem::path> model_search_dirs() {
    return {
        std::filesystem::path("./models"),
        std::filesystem::path(resolved_models_dir()),
    };
}

inline bool is_path_within_dir(const std::filesystem::path& file_path, const std::filesystem::path& dir_path) {
    std::error_code ec1, ec2;
    std::filesystem::path canon_file = std::filesystem::weakly_canonical(file_path, ec1);
    std::filesystem::path canon_dir = std::filesystem::weakly_canonical(dir_path, ec2);
    if (ec1 || ec2) return false;
    std::filesystem::path parent = canon_file.parent_path();
    return parent == canon_dir;
}

inline bool allow_insecure_http() {
    const char* v = std::getenv("OFFRAM_ALLOW_INSECURE_HTTP");
    return v != nullptr && std::string_view(v) == "1";
}

inline int run_curl_download(const std::string& part_path, const std::string& url, std::string& err_msg) {
    const char* proto_val = allow_insecure_http() ? "=https,http" : "=https";
#ifdef _WIN32
    auto quote_win_arg = [](const std::string& arg) -> std::string {
        std::string quoted = "\"";
        size_t bs = 0;
        for (char c : arg) {
            if (c == '\\') {
                ++bs;
            } else if (c == '"') {
                quoted.append(bs * 2 + 1, '\\');
                quoted.push_back('"');
                bs = 0;
            } else {
                quoted.append(bs, '\\');
                quoted.push_back(c);
                bs = 0;
            }
        }
        quoted.append(bs * 2, '\\');
        quoted.push_back('"');
        return quoted;
    };

    const std::array<std::string, 14> args = {
        "curl.exe", "-fL", "-C", "-", "--progress-bar",
        "-g", "--proto", proto_val, "--proto-redir", proto_val,
        "-o", part_path, "--", url
    };
    std::string cmdline;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i].find_first_of("\r\n") != std::string::npos) {
            err_msg = "Invalid newline character in curl argument";
            return -1;
        }
        if (i > 0) cmdline.push_back(' ');
        cmdline += quote_win_arg(args[i]);
    }

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        err_msg = "CreateProcessA(curl.exe) failed with error " + std::to_string(GetLastError());
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    if (!GetExitCodeProcess(pi.hProcess, &exit_code)) {
        err_msg = "GetExitCodeProcess failed with error " + std::to_string(GetLastError());
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return -1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (exit_code != 0) {
        err_msg = "curl.exe exited with code " + std::to_string(exit_code);
    }
    return static_cast<int>(exit_code);
#else
    std::string prog = "curl";
    std::string a1 = "-fL";
    std::string a2 = "-C";
    std::string a3 = "-";
    std::string a4 = "--progress-bar";
    std::string a5 = "-g";
    std::string a6 = "--proto";
    std::string a7 = proto_val;
    std::string a8 = "--proto-redir";
    std::string a9 = proto_val;
    std::string a10 = "-o";
    std::string a11 = part_path;
    std::string a12 = "--";
    std::string a13 = url;
    char* const argv[] = {
        prog.data(), a1.data(), a2.data(), a3.data(), a4.data(),
        a5.data(), a6.data(), a7.data(), a8.data(), a9.data(),
        a10.data(), a11.data(), a12.data(), a13.data(), nullptr
    };

    pid_t pid = ::fork();
    if (pid < 0) {
        err_msg = std::string("fork() failed: ") + std::strerror(errno);
        return -1;
    }
    if (pid == 0) {
        ::execvp(prog.c_str(), argv);
        _exit(127);
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            err_msg = std::string("waitpid() failed: ") + std::strerror(errno);
            return -1;
        }
    }
    if (WIFEXITED(status)) {
        int code = WEXITSTATUS(status);
        if (code != 0) {
            err_msg = (code == 127)
                ? "Failed to execute curl (exit 127; is curl installed in PATH?)"
                : ("curl exited with code " + std::to_string(code));
        }
        return code;
    }
    if (WIFSIGNALED(status)) {
        err_msg = "curl terminated by signal " + std::to_string(WTERMSIG(status));
        return -1;
    }
    err_msg = "curl failed with unknown wait status";
    return -1;
#endif
}

} // namespace detail

inline void set_configured_models_dir(const std::string& dir) {
    detail::configured_models_dir_ref() = dir;
}

inline std::string get_configured_models_dir() {
    return detail::configured_models_dir_ref();
}

inline std::string default_models_dir() {
    return detail::resolved_models_dir();
}

inline std::string default_cache_dir() {
    return detail::env_or_offram_subdir("OFFRAM_CACHE_DIR", "cache");
}

inline std::string friendly_model_alias(std::string_view filename) {
    std::string base = std::filesystem::path(filename).filename().string();
    if (base.empty()) {
        return std::string(filename);
    }
    const std::string base_lower = detail::ascii_lower(base);
    for (const auto& entry : builtin_model_catalog()) {
        if (base_lower == detail::ascii_lower(entry.filename)) {
            return entry.alias;
        }
    }
    return base;
}

inline std::string normalize_hf_repo_arg(const std::string& repo_arg) {
    if (repo_arg.empty() ||
        repo_arg.starts_with("hf://") ||
        repo_arg.starts_with("https://") ||
        repo_arg.starts_with("http://")) {
        return repo_arg;
    }
    const size_t first_slash = repo_arg.find('/');
    if (first_slash != std::string::npos) {
        const size_t colon = repo_arg.find(':', first_slash + 1);
        if (colon != std::string::npos && colon + 1 < repo_arg.size()) {
            return "hf://" + repo_arg.substr(0, colon) + "/" + repo_arg.substr(colon + 1);
        }
        if (repo_arg.find('/', first_slash + 1) != std::string::npos) {
            return "hf://" + repo_arg;
        }
    }
    return repo_arg;
}

inline bool is_safe_model_filename(std::string_view name) {
    if (name.empty() || name == "." || name == "..") return false;
    if (name.find("..") != std::string_view::npos) return false;
    if (name.front() == '-') return false;
    if (!detail::has_gguf_suffix(name) || name.size() <= 5) return false;

    for (unsigned char c : name) {
        if (c <= 0x20 || c == 0x7F) return false;
        switch (c) {
            case '/': case '\\': case ':': case '*': case '?': case '"':
            case '<': case '>':  case '|': case ';': case '&': case '$':
            case '`': case '(':  case ')': case '{': case '}': case '[':
            case ']': case '!':  case '~': case '#': case '%': case '^':
            case '\'': case '=':
                return false;
            default:
                break;
        }
    }
    return true;
}

inline bool resolve_pull_target(const std::string& spec,
                                std::string& out_url,
                                std::string& out_filename,
                                std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };

    if (spec.empty()) {
        return fail("Model spec cannot be empty");
    }

    const std::string spec_lower = detail::ascii_lower(spec);
    for (const auto& entry : builtin_model_catalog()) {
        if (spec_lower == detail::ascii_lower(entry.alias)) {
            out_url = entry.url;
            out_filename = entry.filename;
            return true;
        }
    }

    if (detail::has_control_or_ws(spec)) {
        return fail("Model spec contains whitespace or control characters");
    }

    constexpr std::string_view kHfPrefix = "hf://";
    if (spec.size() > kHfPrefix.size() && spec.compare(0, kHfPrefix.size(), kHfPrefix) == 0) {
        std::string_view rest = std::string_view(spec).substr(kHfPrefix.size());
        if (rest.find('?') != std::string_view::npos || rest.find('#') != std::string_view::npos) {
            return fail("hf:// spec must not contain query or fragment characters");
        }
        size_t s1 = rest.find('/');
        size_t s2 = (s1 != std::string_view::npos) ? rest.find('/', s1 + 1) : std::string_view::npos;
        if (s1 == std::string_view::npos || s1 == 0 ||
            s2 == std::string_view::npos || s2 == s1 + 1 || s2 + 1 >= rest.size()) {
            return fail("Invalid hf:// spec; expected hf://org/repo/path/file.gguf");
        }
        std::string_view org = rest.substr(0, s1);
        std::string_view repo = rest.substr(s1 + 1, s2 - s1 - 1);
        std::string_view subpath = rest.substr(s2 + 1);
        auto is_valid_hf_ident = [](std::string_view sv) {
            if (sv.empty() || sv == "." || sv == "..") return false;
            for (unsigned char c : sv) {
                const bool ok = (c >= 'A' && c <= 'Z') ||
                                (c >= 'a' && c <= 'z') ||
                                (c >= '0' && c <= '9') ||
                                c == '.' || c == '_' || c == '-';
                if (!ok) return false;
            }
            return true;
        };
        if (!is_valid_hf_ident(org) || !is_valid_hf_ident(repo) ||
            subpath.find("..") != std::string_view::npos) {
            return fail("Unsafe path segment in hf:// spec");
        }
        size_t last_slash = subpath.rfind('/');
        std::string_view basename = (last_slash == std::string_view::npos) ? subpath : subpath.substr(last_slash + 1);
        if (!is_safe_model_filename(basename)) {
            return fail("Unsafe or non-.gguf filename in hf:// spec: " + std::string(basename));
        }
        out_url = "https://huggingface.co/" + std::string(org) + "/" + std::string(repo) +
                  "/resolve/main/" + std::string(subpath);
        out_filename = std::string(basename);
        return true;
    }

    constexpr std::string_view kHttps = "https://";
    constexpr std::string_view kHttp = "http://";
    size_t scheme_len = 0;
    if (spec.compare(0, kHttps.size(), kHttps) == 0) {
        scheme_len = kHttps.size();
    } else if (spec.compare(0, kHttp.size(), kHttp) == 0) {
        if (!detail::allow_insecure_http()) {
            return fail("Plaintext http:// downloads are disabled by default; use https:// or set OFFRAM_ALLOW_INSECURE_HTTP=1");
        }
        scheme_len = kHttp.size();
    } else {
        return fail("Unknown model alias or unsupported spec (expected alias, hf://, https://, or http://): " + spec);
    }

    size_t q_pos = spec.find_first_of("?#", scheme_len);
    std::string_view clean = (q_pos == std::string::npos)
        ? std::string_view(spec)
        : std::string_view(spec).substr(0, q_pos);
    size_t path_start = clean.find('/', scheme_len);
    if (path_start == std::string_view::npos || path_start == scheme_len || path_start + 1 >= clean.size()) {
        return fail("URL must include host and model filename: " + spec);
    }
    std::string_view url_path = clean.substr(path_start);
    if (url_path.find("/../") != std::string_view::npos || url_path.find("/./") != std::string_view::npos ||
        url_path.find('\\') != std::string_view::npos) {
        return fail("Unsafe path segment in URL: " + spec);
    }
    size_t last_slash = clean.rfind('/');
    std::string_view basename = clean.substr(last_slash + 1);
    if (!is_safe_model_filename(basename)) {
        return fail("Unsafe or non-.gguf filename in URL: " + std::string(basename));
    }
    out_url = spec;
    out_filename = std::string(basename);
    return true;
}

inline std::string pull_model(const std::string& spec, bool to_local_dir = false) {
    std::string url;
    std::string filename;
    std::string err;
    if (!resolve_pull_target(spec, url, filename, &err)) {
        throw std::runtime_error(err);
    }

    std::filesystem::path target_dir = to_local_dir
        ? std::filesystem::path("./models")
        : std::filesystem::path(default_models_dir());

    std::error_code ec;
    std::filesystem::create_directories(target_dir, ec);
    if (ec) {
        throw std::runtime_error("Failed to create models directory '" + target_dir.string() + "': " + ec.message());
    }

    std::filesystem::path final_path = target_dir / filename;
    std::filesystem::path part_path = target_dir / (filename + ".part");

    if (std::filesystem::is_regular_file(part_path, ec) && !ec) {
        uint64_t prev_size = std::filesystem::file_size(part_path, ec);
        if (ec || prev_size < 4 || !detail::has_valid_gguf_magic(part_path)) {
            std::filesystem::remove(part_path, ec);
        }
    }

    std::string curl_err;
    int rc = detail::run_curl_download(part_path.string(), url, curl_err);
    if (rc != 0) {
        throw std::runtime_error("Download failed for '" + spec + "': " + curl_err);
    }

    if (!std::filesystem::is_regular_file(part_path, ec) || ec) {
        throw std::runtime_error("Downloaded partial file missing: " + part_path.string());
    }
    uint64_t size = std::filesystem::file_size(part_path, ec);
    if (ec || size < 24) {
        std::filesystem::remove(part_path, ec);
        throw std::runtime_error("Downloaded file is too small to be a valid GGUF file: " + part_path.string());
    }

    if (!detail::has_valid_gguf_magic(part_path)) {
        std::filesystem::remove(part_path, ec);
        throw std::runtime_error("Downloaded file has invalid GGUF magic bytes: " + part_path.string());
    }

#ifdef _WIN32
    std::filesystem::remove(final_path, ec);
    ec.clear();
#endif
    std::filesystem::rename(part_path, final_path, ec);
    if (ec) {
        throw std::runtime_error("Failed to finalize model file '" + final_path.string() + "': " + ec.message());
    }
    return final_path.string();
}

inline std::vector<GgufSummary> list_local_models() {
    std::vector<GgufSummary> results;
    std::unordered_set<std::string> seen_canonical;

    for (const auto& dir : detail::model_search_dirs()) {
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
            continue;
        }
        std::filesystem::directory_iterator it(
            dir, std::filesystem::directory_options::skip_permission_denied, ec);
        if (ec) continue;

        for (const auto& entry : it) {
            std::error_code entry_ec;
            if (!std::filesystem::is_regular_file(entry.path(), entry_ec) || entry_ec) {
                continue;
            }
            if (!detail::has_gguf_suffix(entry.path().filename().string())) {
                continue;
            }
            std::filesystem::path canon = std::filesystem::weakly_canonical(entry.path(), entry_ec);
            std::string key = entry_ec ? entry.path().lexically_normal().string() : canon.string();
            if (!seen_canonical.insert(key).second) {
                continue;
            }
            try {
                results.push_back(GgufModel::inspect_gguf_file(entry.path().string()));
            } catch (...) {
                // Skip unreadable or corrupt GGUF files during directory listing.
            }
        }
    }

    std::sort(results.begin(), results.end(), [](const GgufSummary& a, const GgufSummary& b) {
        std::string fa = std::filesystem::path(a.path).filename().string();
        std::string fb = std::filesystem::path(b.path).filename().string();
        if (fa != fb) return fa < fb;
        return a.path < b.path;
    });
    return results;
}

inline std::string resolve_model_spec(const std::string& spec) {
    std::error_code ec;
    const auto dirs = detail::model_search_dirs();

    if (!spec.empty() &&
        detail::has_gguf_suffix(std::filesystem::path(spec).filename().string()) &&
        std::filesystem::is_regular_file(spec, ec) && !ec) {
        return spec;
    }

    if (!spec.empty()) {
        const std::string spec_lower = detail::ascii_lower(spec);
        for (const auto& entry : builtin_model_catalog()) {
            if (spec_lower == detail::ascii_lower(entry.alias)) {
                for (const auto& dir : dirs) {
                    std::filesystem::path candidate = dir / entry.filename;
                    if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
                        return candidate.string();
                    }
                }
            }
        }

        if (spec.find('/') == std::string::npos &&
            spec.find('\\') == std::string::npos &&
            spec.find("..") == std::string::npos) {
            for (const auto& dir : dirs) {
                std::filesystem::path exact = dir / spec;
                if (detail::has_gguf_suffix(exact.filename().string()) &&
                    std::filesystem::is_regular_file(exact, ec) && !ec) {
                    return exact.string();
                }
                std::filesystem::path with_ext = dir / (spec + ".gguf");
                if (std::filesystem::is_regular_file(with_ext, ec) && !ec) {
                    return with_ext.string();
                }
            }
        }

        for (const auto& dir : dirs) {
            if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
                continue;
            }
            std::vector<std::filesystem::path> matches;
            std::filesystem::directory_iterator it(
                dir, std::filesystem::directory_options::skip_permission_denied, ec);
            if (ec) continue;
            for (const auto& entry : it) {
                std::error_code entry_ec;
                if (!std::filesystem::is_regular_file(entry.path(), entry_ec) || entry_ec) continue;
                std::string fname = entry.path().filename().string();
                if (!detail::has_gguf_suffix(fname)) continue;
                std::string fname_lower = detail::ascii_lower(fname);
                std::string stem_lower = detail::ascii_lower(entry.path().stem().string());
                if (fname_lower == spec_lower || stem_lower == spec_lower) {
                    matches.push_back(entry.path());
                }
            }
            if (!matches.empty()) {
                std::sort(matches.begin(), matches.end());
                return matches.front().string();
            }
        }

        throw std::runtime_error(
            "Model '" + spec + "' not found in ./models or " + default_models_dir() +
            ". Run 'offram pull " + spec + "' or pass a valid .gguf path.");
    }

    for (const auto& dir : dirs) {
        if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
            continue;
        }
        std::vector<std::filesystem::path> ggufs;
        std::filesystem::directory_iterator it(
            dir, std::filesystem::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        for (const auto& entry : it) {
            std::error_code entry_ec;
            if (!std::filesystem::is_regular_file(entry.path(), entry_ec) || entry_ec) continue;
            if (detail::has_gguf_suffix(entry.path().filename().string())) {
                ggufs.push_back(entry.path());
            }
        }
        if (!ggufs.empty()) {
            std::sort(ggufs.begin(), ggufs.end());
            return ggufs.front().string();
        }
    }

    throw std::runtime_error(
        "No .gguf models found in ./models or " + default_models_dir() +
        ". Run 'offram pull qwen2.5:3b' or pass a .gguf path.");
}

inline std::string remove_local_model(const std::string& spec) {
    if (spec.empty()) {
        throw std::runtime_error("Model spec is required for remove");
    }

    std::string resolved = resolve_model_spec(spec);
    std::filesystem::path resolved_path(resolved);
    if (!detail::has_gguf_suffix(resolved_path.filename().string())) {
        throw std::runtime_error("Refusing to remove non-.gguf path: " + resolved);
    }

    bool in_managed_dir = false;
    for (const auto& dir : detail::model_search_dirs()) {
        if (detail::is_path_within_dir(resolved_path, dir)) {
            in_managed_dir = true;
            break;
        }
    }
    if (!in_managed_dir) {
        throw std::runtime_error("Refusing to remove unmanaged model path: " + resolved);
    }

    std::error_code ec;
    bool removed = std::filesystem::remove(resolved_path, ec);
    if (ec || !removed) {
        throw std::runtime_error("Failed to remove model '" + resolved + "': " +
                                 (ec ? ec.message() : "file not found"));
    }
    return resolved;
}

} // namespace offram

#endif // OFFRAM_MODELS_HPP
