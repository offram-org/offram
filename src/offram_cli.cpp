#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <io.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

#include "gguf_model.hpp"
#include "gpu_backend.hpp"
#include "io_backend.hpp"
#include "offram_config.hpp"
#include "offram_edition.hpp"
#include "offram_engine.hpp"
#include "offram_http.hpp"
#include "offram_json.hpp"
#include "offram_models.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace offram;

volatile std::sig_atomic_t g_serve_stop = 0;
volatile std::sig_atomic_t g_gen_interrupt = 0;

extern "C" void handle_serve_signal(int /*sig*/) {
    g_serve_stop = 1;
}

extern "C" void handle_gen_interrupt(int /*sig*/) {
    g_gen_interrupt = 1;
}

struct SigintGuard {
    using Handler = void (*)(int);
    Handler prev = SIG_DFL;
    explicit SigintGuard(Handler next) {
        g_gen_interrupt = 0;
        prev = std::signal(SIGINT, next);
    }
    ~SigintGuard() {
        std::signal(SIGINT, prev);
    }
};

bool is_stdin_tty() {
#ifdef _WIN32
    return _isatty(_fileno(stdin)) != 0;
#else
    return ::isatty(STDIN_FILENO) != 0;
#endif
}

bool is_stdout_tty() {
#ifdef _WIN32
    return _isatty(_fileno(stdout)) != 0;
#else
    return ::isatty(STDOUT_FILENO) != 0;
#endif
}

std::string format_bytes(uint64_t bytes) {
    char buf[64];
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double d = static_cast<double>(bytes);
    if (d >= kGiB) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", d / kGiB);
    } else if (d >= kMiB) {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", d / kMiB);
    } else if (d >= kKiB) {
        std::snprintf(buf, sizeof(buf), "%.1f KiB", d / kKiB);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

std::string version_line() {
    return std::string(kBrandName) + " v" + kVersion + " (" + kEditionName + ") \xE2\x80\x94 " + kBrandUrl;
}

void print_main_help() {
    std::printf(
        "%s\n\n"
        "Usage: offram <command> [options]\n"
        "       offram -m <model> [prompt] [flags]\n\n"
        "Commands:\n"
        "  pull <alias-or-hf-url> [--local]   Download a GGUF model (e.g. qwen2.5:3b, hf://...)\n"
        "  list | ls                          List locally available GGUF models\n"
        "  rm | remove | delete <model...>    Remove local GGUF model(s)\n"
        "  show <model> [--system|--parameters|--template|--modelfile]\n"
        "                                     Show model info, system, parameters, template, or modelfile\n"
        "  ps                                 Show running offram server status\n"
        "  run <model> [prompt] [flags]       Run one-shot inference or interactive chat REPL\n"
        "  serve | server | start [flags]     Start OpenAI-compatible HTTP server\n"
        "  storage [status|setup|set|clean]   Manage KV cache storage target, quota, and orphan files\n"
        "  config [show|path|get|set|reset]   Inspect or update persistent OffRAM configuration\n"
        "  doctor                             Inspect hardware, SIMD, GPU, I/O backend, and models\n\n"
        "Environment:\n"
        "  OFFRAM_HOST                        Default host[:port] for serve/ps (default: 127.0.0.1:11435)\n\n"
        "Global flags:\n"
        "  -h, --help                         Show this help message\n"
        "  -v, --version                      Show version information\n",
        version_line().c_str());
}

void print_run_help() {
    std::printf(
        "Usage: offram run <model> [prompt] [flags]\n"
        "       offram -m <model> [prompt] [flags]\n\n"
        "Flags:\n"
        "  -m, --model <spec>         Model alias, filename, or .gguf path\n"
        "  -hf, --hf-repo <repo>      Hugging Face repo[:quant] (normalized to hf://...)\n"
        "  -p, --prompt <text>        Prompt text for one-shot (or initial -i) generation\n"
        "  --raw, --raw-prompt        Send -p prompt without chat template wrapping\n"
        "  -f, --file <path>          Read prompt text from file\n"
        "  -sys, --system <text>      System prompt (alias: --system-prompt)\n"
        "  -c, --ctx <N>              Maximum context length in tokens (alias: --ctx-size)\n"
        "  -n, --n-predict <N>        Max tokens per turn (<0 = full ctx; alias: --max-tokens)\n"
        "  -t, --threads <N>          CPU compute threads\n"
        "  -s, --seed <U>             RNG seed (0 = random)\n"
        "  --temp, --temperature <F>  Sampling temperature (default: 0.7)\n"
        "  --top-p <F>                Nucleus sampling top-p (default: 0.9)\n"
        "  --top-k <N>                Top-k sampling limit (default: 40)\n"
        "  --repeat-penalty <F>       Repetition penalty (default: 1.1)\n"
        "  -i, --interactive          Enter interactive REPL (even after -p; alias: -cnv, --conversation)\n"
        "  --verbose                  Print eval timing stats to stderr\n"
        "  --in-memory                Keep KV cache in RAM only (0 disk I/O)\n"
        "  --ssd-dir <path>           Directory for cold NVMe/SSD KV spill files\n"
        "  --allow-internal-ssd       Allow macOS internal SSD spill writes (opt-in)\n"
        "  --max-ssd-gb <F>           Maximum SSD KV cache quota in GiB\n"
        "  --min-free-gb <F>          Minimum free disk reserve in GiB (default: 5.0)\n"
        "  --ram-tokens <N>           Active hot KV budget in RAM (tokens)\n"
        "  -ngl, --n-gpu-layers <N>   GPU layers to offload on macOS Metal (-1=auto, 0=CPU)\n"
        "  --jinja, -fa, --color      Accepted llama.cpp compatibility flags\n"
        "  -h, --help                 Show this help message\n");
}

void print_serve_help() {
    std::printf(
        "Usage: offram serve [flags]\n\n"
        "Flags:\n"
        "  -m, --model <model>        Model alias, filename, or .gguf path (default: auto-discover)\n"
        "  -hf, --hf-repo <repo>      Hugging Face repo[:quant] (normalized to hf://...)\n"
        "  --alias <name>             Model id advertised by HTTP API\n"
        "  --host <ip>                Bind address (default: OFFRAM_HOST or 127.0.0.1)\n"
        "  --port <port>              Listen port (default: OFFRAM_HOST or 11435)\n"
        "  --cors-origin <origin>     Allowed CORS origin: '*' or scheme://host[:port] (default: disabled)\n"
        "  --api-key <key>            Require 'Authorization: Bearer <key>' or 'x-api-key' (default: OFFRAM_API_KEY, else open)\n"
        "  --api-key-file <path>      Read API key from first line of file (keeps it out of argv/ps)\n"
        "  --in-memory                Keep KV cache in RAM only (0 disk I/O)\n"
        "  --ssd-dir <path>           Directory for cold NVMe/SSD KV spill files\n"
        "  --allow-internal-ssd       Allow macOS internal SSD spill writes (opt-in)\n"
        "  --max-ssd-gb <F>           Maximum SSD KV cache quota in GiB\n"
        "  --min-free-gb <F>          Minimum free disk reserve in GiB (default: 5.0)\n"
        "  -c, --ctx <N>              Maximum context length in tokens (alias: --ctx-size)\n"
        "  --ram-tokens <N>           Active hot KV budget in RAM (tokens)\n"
        "  -t, --threads <N>          CPU compute threads\n"
        "  -ngl, --n-gpu-layers <N>   GPU layers to offload on macOS Metal (-1=auto, 0=CPU)\n"
        "  --jinja, -fa               Accepted llama.cpp compatibility flags\n"
        "  -h, --help                 Show this help message\n");
}

const char* require_arg(int argc, char** argv, int& idx, const std::string& flag) {
    if (idx + 1 >= argc) {
        throw std::invalid_argument("Missing value for flag: " + flag);
    }
    return argv[++idx];
}

// Pro-only flags fail with a clear pointer instead of "Unknown flag".
bool reject_pro_only_flag(int argc, char** argv, int& idx, const std::string& flag) {
    if (flag == "--reasoning") {
        throw std::invalid_argument("--reasoning (reasoning KV compression) is available in OffRAM Pro (" +
                                    std::string(kBrandUrl) + ")");
    }
    if (flag == "-np" || flag == "--parallel") {
        const std::string val = require_arg(argc, argv, idx, flag);
        if (val != "1") {
            throw std::invalid_argument(flag + " " + val + ": OffRAM Community serves one request at a time; "
                                        "continuous batching is available in OffRAM Pro (" + std::string(kBrandUrl) + ")");
        }
        return true;
    }
    return false;
}

size_t parse_size_arg(const char* val_str, const std::string& flag) {
    std::string val(val_str);
    if (val.empty() || !std::isdigit(static_cast<unsigned char>(val[0]))) {
        throw std::invalid_argument("Invalid non-negative integer for " + flag + ": '" + val + "'");
    }
    size_t pos = 0;
    const unsigned long long parsed = std::stoull(val, &pos, 10);
    if (pos != val.size()) {
        throw std::invalid_argument("Invalid trailing characters for " + flag + ": '" + val + "'");
    }
    return static_cast<size_t>(parsed);
}

int parse_int_arg(const char* val_str, const std::string& flag) {
    std::string val(val_str);
    size_t pos = 0;
    const int parsed = std::stoi(val, &pos, 10);
    if (val.empty() || pos != val.size()) {
        throw std::invalid_argument("Invalid integer for " + flag + ": '" + val + "'");
    }
    return parsed;
}

float parse_float_arg(const char* val_str, const std::string& flag) {
    std::string val(val_str);
    size_t pos = 0;
    const float parsed = std::stof(val, &pos);
    if (val.empty() || pos != val.size() || !std::isfinite(parsed)) {
        throw std::invalid_argument("Invalid float for " + flag + ": '" + val + "'");
    }
    return parsed;
}

double parse_double_arg(const char* val_str, const std::string& flag) {
    std::string val(val_str);
    if (val.empty() || std::isspace(static_cast<unsigned char>(val[0])) != 0) {
        throw std::invalid_argument("Invalid number for " + flag + ": '" + val + "'");
    }
    size_t pos = 0;
    const double parsed = std::stod(val, &pos);
    if (pos != val.size() || !std::isfinite(parsed)) {
        throw std::invalid_argument("Invalid number for " + flag + ": '" + val + "'");
    }
    return parsed;
}

std::string find_executable_in_path(const char* exe_name) {
    const char* path_env = std::getenv("PATH");
    if (path_env == nullptr || path_env[0] == '\0') {
        return {};
    }
#ifdef _WIN32
    constexpr char kSep = ';';
#else
    constexpr char kSep = ':';
#endif
    std::string_view env_sv(path_env);
    size_t start = 0;
    while (start <= env_sv.size()) {
        size_t end = env_sv.find(kSep, start);
        if (end == std::string_view::npos) {
            end = env_sv.size();
        }
        std::string_view dir = env_sv.substr(start, end - start);
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::path cand = std::filesystem::path(dir) / exe_name;
            if (std::filesystem::is_regular_file(cand, ec) && !ec) {
                return cand.string();
            }
        }
        if (end == env_sv.size()) break;
        start = end + 1;
    }
    return {};
}

std::string trim_ascii_ws(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b])) != 0) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1])) != 0) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

std::string friendly_name_from_path_or_spec(std::string_view spec_or_path) {
    if (spec_or_path.empty()) return "-";
    if (detail::has_gguf_suffix(spec_or_path)) {
        const std::string fname = std::filesystem::path(spec_or_path).filename().string();
        if (!fname.empty()) {
            const std::string alias = friendly_model_alias(fname);
            return alias.empty() ? fname : alias;
        }
    }
    return std::string(spec_or_path);
}

void resolve_default_host_port(std::string& host, uint16_t& port, const OfframConfig& cfg) {
    host = cfg.host;
    port = cfg.port;
    const char* env = std::getenv("OFFRAM_HOST");
    if (env == nullptr || env[0] == '\0') {
        return;
    }
    std::string val = trim_ascii_ws(env);
    if (val.empty()) {
        return;
    }

    auto starts_with_ci = [](std::string_view s, std::string_view pfx) -> bool {
        if (s.size() < pfx.size()) return false;
        for (size_t i = 0; i < pfx.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(s[i])) !=
                std::tolower(static_cast<unsigned char>(pfx[i]))) {
                return false;
            }
        }
        return true;
    };

    if (starts_with_ci(val, "http://")) {
        val.erase(0, 7);
    } else if (starts_with_ci(val, "https://")) {
        val.erase(0, 8);
    }

    const size_t slash_pos = val.find('/');
    if (slash_pos != std::string::npos) {
        val.erase(slash_pos);
    }
    val = trim_ascii_ws(val);
    if (val.empty()) {
        return;
    }

    auto parse_port_str = [](const std::string& pstr) -> uint16_t {
        if (pstr.empty() || !std::all_of(pstr.begin(), pstr.end(), [](unsigned char c) {
                return std::isdigit(c) != 0;
            })) {
            throw std::invalid_argument("Invalid port in OFFRAM_HOST: '" + pstr + "'");
        }
        size_t pos = 0;
        const unsigned long parsed = std::stoul(pstr, &pos, 10);
        if (pos != pstr.size() || parsed > static_cast<unsigned long>(std::numeric_limits<uint16_t>::max())) {
            throw std::invalid_argument("Port out of range in OFFRAM_HOST: '" + pstr + "'");
        }
        return static_cast<uint16_t>(parsed);
    };

    if (val.front() == '[') {
        const size_t close_br = val.find(']');
        if (close_br == std::string::npos) {
            throw std::invalid_argument("Invalid IPv6 host in OFFRAM_HOST: '" + val + "'");
        }
        std::string h = val.substr(1, close_br - 1);
        if (!h.empty()) {
            host = std::move(h);
        }
        if (close_br + 1 < val.size()) {
            if (val[close_br + 1] != ':') {
                throw std::invalid_argument("Invalid OFFRAM_HOST value: '" + val + "'");
            }
            const std::string p = val.substr(close_br + 2);
            if (!p.empty()) {
                port = parse_port_str(p);
            }
        }
        return;
    }

    const size_t first_colon = val.find(':');
    const size_t last_colon = val.rfind(':');
    if (first_colon != std::string::npos && first_colon == last_colon) {
        std::string h = val.substr(0, first_colon);
        std::string p = val.substr(first_colon + 1);
        if (!h.empty()) {
            host = std::move(h);
        }
        if (!p.empty()) {
            port = parse_port_str(p);
        }
        return;
    }

    host = std::move(val);
}

OfframConfig load_and_apply_global_config() {
    OfframConfig cfg = load_offram_config();
    set_configured_models_dir(cfg.models_dir);
    return cfg;
}

void apply_config_defaults_to_run_opts(const OfframConfig& cfg, EngineOptions& opts, SamplingParams& sp) {
    opts.ctx_tokens = cfg.ctx_tokens;
    opts.active_ram_tokens = cfg.active_ram_tokens;
    if (cfg.threads > 0) {
        opts.threads = cfg.threads;
    }
    opts.max_ssd_gb = cfg.max_ssd_gb;
    opts.min_free_gb = cfg.min_free_gb;

    sp.temperature = cfg.temperature;
    sp.top_p = cfg.top_p;
    sp.top_k = cfg.top_k;
    sp.repeat_penalty = cfg.repeat_penalty;
}

void apply_storage_config(const OfframConfig& cfg,
                          EngineOptions& opts,
                          bool has_ssd_dir_cli,
                          bool has_in_memory_cli,
                          bool has_allow_internal_cli,
                          bool has_max_ssd_cli,
                          bool has_min_free_cli) {
    if (!has_max_ssd_cli) {
        opts.max_ssd_gb = cfg.max_ssd_gb;
    }
    if (!has_min_free_cli) {
        opts.min_free_gb = cfg.min_free_gb;
    }
    if (!has_allow_internal_cli &&
        (cfg.allow_internal_ssd ||
         (!has_ssd_dir_cli && !has_in_memory_cli && cfg.storage_mode == "internal_ssd" && cfg.ssd_dir.empty()))) {
        set_allow_macos_internal_ssd(true);
    }

    const char* env_cache = std::getenv("OFFRAM_CACHE_DIR");
    const bool has_cache_env = (env_cache != nullptr && env_cache[0] != '\0');

    if (!has_in_memory_cli && !has_ssd_dir_cli && !has_cache_env && cfg.storage_mode == "ram") {
        opts.in_memory = true;
    }
    if (!has_ssd_dir_cli && !has_in_memory_cli && !cfg.ssd_dir.empty() && cfg.storage_mode != "ram") {
        opts.ssd_dir = cfg.ssd_dir;
    }

#ifdef __APPLE__
    if (!has_in_memory_cli && !has_ssd_dir_cli && !has_allow_internal_cli &&
        !opts.in_memory && !get_allow_macos_internal_ssd()) {
        if (cfg.storage_mode == "external_ssd") {
            const std::string check_dir = !opts.ssd_dir.empty() ? opts.ssd_dir : default_cache_dir();
            if (!is_external_or_non_macos_volume(check_dir)) {
                throw std::runtime_error(
                    "Configured external SSD cache directory '" + check_dir +
                    "' is not mounted as a writable external volume. Connect the drive, pass --in-memory, or run 'offram storage setup'.");
            }
        } else if (!opts.ssd_dir.empty() && !is_external_or_non_macos_volume(opts.ssd_dir)) {
            throw std::runtime_error(
                "Configured SSD cache directory '" + opts.ssd_dir +
                "' is on the macOS internal SSD and allow_internal_ssd is false. "
                "Pass --allow-internal-ssd, --in-memory, or run 'offram storage setup'.");
        }
    }
#endif
}

void apply_production_tbw_limit(const OfframConfig& cfg) {
    set_session_write_limit_bytes(cfg.max_session_tbw_bytes(), /*abort_on_exceed=*/false);
}

void run_interactive_storage_wizard(OfframConfig& cfg) {
    auto read_line = [](std::string& out) -> bool {
        if (!std::getline(std::cin, out)) {
            return false;
        }
        if (!out.empty() && out.back() == '\r') {
            out.pop_back();
        }
        out = trim_ascii_ws(out);
        return true;
    };

    const std::vector<StorageTarget> targets = discover_storage_targets(cfg.min_free_gb);
    size_t rec_idx = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        if (targets[i].recommended) {
            rec_idx = i;
            break;
        }
    }
    const size_t custom_num = targets.size() + 1;
    const size_t rec_num = rec_idx + 1;

    std::fprintf(stderr,
                 "\nOffRAM KV Cache Storage Setup\n"
                 "-----------------------------\n"
                 "Choose where cold KV cache pages can be stored:\n");
    for (size_t i = 0; i < targets.size(); ++i) {
        const StorageTarget& t = targets[i];
        std::fprintf(stderr, "  [%zu] %s%s",
                     i + 1,
                     t.label.c_str(),
                     t.recommended ? " [recommended]" : "");
        if (t.mode == "ram") {
            std::fprintf(stderr, " (%s)\n", t.dir.c_str());
        } else if (t.capacity_bytes > 0) {
            std::fprintf(stderr, " (%s free / %s total) -> %s\n",
                         format_bytes(t.free_bytes).c_str(),
                         format_bytes(t.capacity_bytes).c_str(),
                         t.dir.c_str());
        } else {
            std::fprintf(stderr, " -> %s\n", t.dir.c_str());
        }
        if (!t.note.empty()) {
            std::fprintf(stderr, "      %s\n", t.note.c_str());
        }
    }
    std::fprintf(stderr, "  [%zu] Custom directory path...\n", custom_num);

    OfframConfig next = cfg;
    while (true) {
        std::fprintf(stderr, "Select option [1-%zu] (default %zu): ", custom_num, rec_num);
        std::fflush(stderr);

        std::string line;
        if (!read_line(line)) {
            throw std::runtime_error("Storage setup aborted (unexpected end of input).");
        }

        size_t choice = rec_num;
        if (!line.empty()) {
            try {
                choice = parse_size_arg(line.c_str(), "selection");
            } catch (const std::exception&) {
                std::fprintf(stderr, "Invalid selection '%s'. Enter a number from 1 to %zu.\n",
                             line.c_str(), custom_num);
                continue;
            }
            if (choice < 1 || choice > custom_num) {
                std::fprintf(stderr, "Selection out of range. Enter a number from 1 to %zu.\n", custom_num);
                continue;
            }
        }

        if (choice <= targets.size()) {
            const StorageTarget& t = targets[choice - 1];
            next.storage_mode = t.mode;
            next.ssd_dir = (t.mode == "ram") ? std::string() : t.dir;
            next.allow_internal_ssd = t.allow_internal_ssd;
            if (t.mode == "ram") {
                next.max_ssd_gb = 0.0;
            }
            break;
        }

        std::fprintf(stderr, "Enter cache directory path: ");
        std::fflush(stderr);
        std::string custom_dir;
        if (!read_line(custom_dir)) {
            throw std::runtime_error("Storage setup aborted (unexpected end of input).");
        }
        if (custom_dir.empty()) {
            std::fprintf(stderr, "Directory path cannot be empty.\n");
            continue;
        }

#ifdef __APPLE__
        if (!is_external_or_non_macos_volume(custom_dir)) {
            std::fprintf(stderr,
                         "Warning: '%s' is on the macOS internal SSD. Writing cold KV pages causes NAND wear.\n"
                         "Allow writes to macOS internal SSD? [y/N]: ",
                         custom_dir.c_str());
            std::fflush(stderr);
            std::string confirm;
            if (!read_line(confirm)) {
                throw std::runtime_error("Storage setup aborted (unexpected end of input).");
            }
            const std::string low = detail::config_ascii_lower(confirm);
            if (low != "y" && low != "yes") {
                std::fprintf(stderr, "Internal SSD writes declined. Choose another storage target.\n");
                continue;
            }
            next.storage_mode = "internal_ssd";
            next.ssd_dir = custom_dir;
            next.allow_internal_ssd = true;
        } else {
            next.storage_mode = "external_ssd";
            next.ssd_dir = custom_dir;
            next.allow_internal_ssd = false;
        }
#else
        next.storage_mode = "ssd";
        next.ssd_dir = custom_dir;
        next.allow_internal_ssd = false;
#endif
        break;
    }

    if (next.storage_mode != "ram") {
        std::filesystem::space_info space{};
        const bool probe_ok = probe_volume_space(next.ssd_dir, space);
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const double avail_gb = probe_ok ? (static_cast<double>(space.available) / kGiB) : 0.0;
        const double safe_min_free = (std::isfinite(next.min_free_gb) && next.min_free_gb > 0.0) ? next.min_free_gb : 0.0;
        const double usable_gb = std::max(0.0, avail_gb - safe_min_free);
        const double rec_gb = probe_ok
            ? recommended_max_ssd_gb(static_cast<uint64_t>(space.available), safe_min_free)
            : 8.0;

        while (true) {
            if (rec_gb > 0.0) {
                std::fprintf(stderr, "Max SSD cache quota in GiB [default: %s GB]: ",
                             detail::format_config_double(rec_gb).c_str());
            } else {
                std::fprintf(stderr,
                             "Warning: volume free space (%.2f GiB) is below min_free_gb reserve (%.1f GiB).\n"
                             "Max SSD cache quota in GiB (> 0): ",
                             avail_gb, safe_min_free);
            }
            std::fflush(stderr);

            std::string quota_line;
            if (!read_line(quota_line)) {
                throw std::runtime_error("Storage setup aborted (unexpected end of input).");
            }

            double chosen_gb = rec_gb;
            if (quota_line.empty()) {
                if (!(rec_gb > 0.0)) {
                    std::fprintf(stderr, "Please enter a positive quota in GiB.\n");
                    continue;
                }
            } else {
                try {
                    chosen_gb = parse_double_arg(quota_line.c_str(), "max_ssd_gb");
                } catch (const std::exception&) {
                    std::fprintf(stderr, "Invalid number '%s'. Enter a positive number in GiB.\n",
                                 quota_line.c_str());
                    continue;
                }
                if (!(chosen_gb > 0.0)) {
                    std::fprintf(stderr, "Quota must be > 0 GiB.\n");
                    continue;
                }
            }

            if (probe_ok && chosen_gb > usable_gb) {
                std::fprintf(stderr,
                             "Note: requested %.2f GiB exceeds current free budget (%.2f GiB after %.1f GiB min_free_gb reserve); runtime quota will be clamped.\n",
                             chosen_gb, usable_gb, safe_min_free);
            }
            next.max_ssd_gb = chosen_gb;
            break;
        }
    }

    save_offram_config(next);
    next.loaded_from_disk = true;
    cfg = std::move(next);
    std::fprintf(stderr,
                 "Saved to %s. Change anytime with 'offram storage setup' or 'offram config'.\n\n",
                 offram_config_path().c_str());
}

struct CliStorageFlags {
    bool has_ssd_dir = false;
    bool has_in_memory = false;
    bool has_allow_internal = false;
    bool has_max_ssd = false;
    bool has_min_free = false;
};

bool try_parse_storage_cli_flag(int& idx,
                                int argc,
                                char** argv,
                                const std::string& a,
                                EngineOptions& opts,
                                CliStorageFlags& flags) {
    if (a == "--in-memory") {
        opts.in_memory = true;
        flags.has_in_memory = true;
        return true;
    }
    if (a == "--ssd-dir") {
        opts.ssd_dir = require_arg(argc, argv, idx, a);
        flags.has_ssd_dir = true;
        return true;
    }
    if (a == "--allow-internal-ssd") {
        set_allow_macos_internal_ssd(true);
        flags.has_allow_internal = true;
        return true;
    }
    if (a == "--max-ssd-gb") {
        const double v = parse_double_arg(require_arg(argc, argv, idx, a), a);
        if (!(v > 0.0)) {
            throw std::invalid_argument("Invalid --max-ssd-gb: must be > 0");
        }
        opts.max_ssd_gb = v;
        flags.has_max_ssd = true;
        return true;
    }
    if (a == "--min-free-gb") {
        const double v = parse_double_arg(require_arg(argc, argv, idx, a), a);
        if (!(v >= 0.0)) {
            throw std::invalid_argument("Invalid --min-free-gb: must be >= 0");
        }
        opts.min_free_gb = v;
        flags.has_min_free = true;
        return true;
    }
    return false;
}

void resolve_and_apply_cli_storage(OfframConfig& cfg,
                                   EngineOptions& opts,
                                   const CliStorageFlags& flags) {
    const char* env_cache = std::getenv("OFFRAM_CACHE_DIR");
    const bool has_cache_env = (env_cache != nullptr && env_cache[0] != '\0');
    const bool has_explicit_storage_override =
        flags.has_in_memory || flags.has_ssd_dir || flags.has_allow_internal ||
        flags.has_max_ssd || has_cache_env;
    if (!cfg.loaded_from_disk &&
        !has_explicit_storage_override &&
        is_stdin_tty() &&
        is_stdout_tty() &&
        std::getenv("OFFRAM_NO_FIRST_RUN_SETUP") == nullptr) {
        run_interactive_storage_wizard(cfg);
    }

    apply_storage_config(cfg,
                         opts,
                         flags.has_ssd_dir,
                         flags.has_in_memory,
                         flags.has_allow_internal,
                         flags.has_max_ssd,
                         flags.has_min_free);
    apply_production_tbw_limit(cfg);
}

std::string resolve_or_autopull_model(const std::string& spec) {
    try {
        return resolve_model_spec(spec);
    } catch (const std::exception&) {
        std::string url;
        std::string fname;
        if (!spec.empty() && resolve_pull_target(spec, url, fname)) {
            std::fprintf(stderr, "pulling %s (%s)...\n", spec.c_str(), fname.c_str());
            std::fflush(stderr);
            return pull_model(spec, false);
        }
        throw;
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open prompt file: " + path);
    }
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        throw std::runtime_error("Failed to read prompt file: " + path);
    }
    return content;
}

const char* chat_template_name(ChatTemplateKind k) {
    switch (k) {
        case ChatTemplateKind::CHATML: return "chatml";
        case ChatTemplateKind::LLAMA3: return "llama3";
        case ChatTemplateKind::GEMMA: return "gemma";
        case ChatTemplateKind::MISTRAL: return "mistral";
        case ChatTemplateKind::GENERIC: return "generic";
    }
    return "generic";
}

void print_model_parameters(const SamplingParams& sp, size_t ctx_tokens) {
    std::printf(
        "  temperature     %.2f\n"
        "  top_p           %.2f\n"
        "  top_k           %d\n"
        "  repeat_penalty  %.2f\n"
        "  seed            %llu\n"
        "  num_ctx         %zu\n"
        "  num_predict     %d\n",
        sp.temperature,
        sp.top_p,
        sp.top_k,
        sp.repeat_penalty,
        static_cast<unsigned long long>(sp.seed),
        ctx_tokens,
        sp.max_tokens);
}

void print_model_template(const GgufModel& model) {
    const ModelConfig& cfg = model.config();
    if (!cfg.chat_template.empty()) {
        std::printf("%s", cfg.chat_template.c_str());
        if (cfg.chat_template.back() != '\n') {
            std::printf("\n");
        }
    } else {
        std::printf("(inferred: %s)\n", chat_template_name(model.detect_chat_template()));
    }
}

void print_model_info_block(const GgufModel& model,
                            const std::string& model_path,
                            const std::string& quant_name,
                            uint64_t file_size_bytes) {
    const ModelConfig& cfg = model.config();
    const std::string fname = std::filesystem::path(model_path).filename().string();
    std::string friendly = !fname.empty() ? friendly_model_alias(fname) : cfg.model_name;
    if (friendly.empty()) friendly = cfg.model_name.empty() ? model_path : cfg.model_name;

    std::printf(
        "  Model\n"
        "    name            %s\n"
        "    architecture    %s\n"
        "    quantization    %s\n"
        "    size            %s\n"
        "    layers          %u\n"
        "    d_model         %u\n"
        "    ffn_dim         %u\n"
        "    heads           %u (kv=%u, head_dim=%u)\n"
        "    vocab_size      %u\n"
        "    tokenizer       %s\n"
        "    template        %s\n"
        "    path            %s\n",
        friendly.c_str(),
        cfg.arch.empty() ? "unknown" : cfg.arch.c_str(),
        quant_name.empty() ? "unknown" : quant_name.c_str(),
        format_bytes(file_size_bytes).c_str(),
        cfg.n_layers,
        cfg.d_model,
        cfg.ffn_dim,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.vocab_size,
        cfg.tokenizer_model.empty() ? "unknown" : cfg.tokenizer_model.c_str(),
        chat_template_name(model.detect_chat_template()),
        model_path.c_str());
}

#ifdef _WIN32
using CliSocket = SOCKET;
constexpr CliSocket kBadCliSocket = INVALID_SOCKET;

struct WsaClientGuard {
    bool ok = false;
    WsaClientGuard() {
        WSADATA wsa{};
        ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaClientGuard() {
        if (ok) {
            WSACleanup();
        }
    }
};

void cli_close_socket(CliSocket s) {
    if (s != INVALID_SOCKET) {
        closesocket(s);
    }
}

bool cli_set_nonblocking(CliSocket s) {
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode) == 0;
}

bool cli_connect_in_progress() {
    const int err = WSAGetLastError();
    return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS;
}

bool cli_io_would_block() {
    const int err = WSAGetLastError();
    return err == WSAEWOULDBLOCK || err == WSAEINTR;
}

int cli_wait_socket(CliSocket s, bool wait_write, int timeout_ms) {
    fd_set rw_fds;
    FD_ZERO(&rw_fds);
    FD_SET(s, &rw_fds);
    fd_set efds;
    FD_ZERO(&efds);
    FD_SET(s, &efds);
    struct timeval tv{};
    tv.tv_sec = static_cast<long>(timeout_ms / 1000);
    tv.tv_usec = static_cast<long>((timeout_ms % 1000) * 1000);
    return select(0, wait_write ? nullptr : &rw_fds, wait_write ? &rw_fds : nullptr, &efds, &tv);
}

long long cli_send_some(CliSocket s, const char* buf, size_t len) {
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(std::numeric_limits<int>::max())));
    return static_cast<long long>(send(s, buf, chunk, 0));
}

long long cli_recv_some(CliSocket s, char* buf, size_t len) {
    const int chunk = static_cast<int>(std::min<size_t>(len, static_cast<size_t>(std::numeric_limits<int>::max())));
    return static_cast<long long>(recv(s, buf, chunk, 0));
}
#else
using CliSocket = int;
constexpr CliSocket kBadCliSocket = -1;

void cli_close_socket(CliSocket s) {
    if (s >= 0) {
        ::close(s);
    }
}

bool cli_set_nonblocking(CliSocket s) {
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0;
}

bool cli_connect_in_progress() {
    return errno == EINPROGRESS;
}

bool cli_io_would_block() {
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
}

int cli_wait_socket(CliSocket s, bool wait_write, int timeout_ms) {
    while (true) {
        struct pollfd pfd{};
        pfd.fd = s;
        pfd.events = wait_write ? POLLOUT : POLLIN;
        const int rc = ::poll(&pfd, 1, timeout_ms);
        if (rc < 0 && errno == EINTR) continue;
        return rc;
    }
}

long long cli_send_some(CliSocket s, const char* buf, size_t len) {
    return static_cast<long long>(::send(s, buf, len, 0));
}

long long cli_recv_some(CliSocket s, char* buf, size_t len) {
    return static_cast<long long>(::recv(s, buf, len, 0));
}
#endif

bool query_http_health(const std::string& host, uint16_t port, std::string& out_body) {
    out_body.clear();
#ifdef _WIN32
    WsaClientGuard wsa_guard;
    if (!wsa_guard.ok) {
        return false;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif
    const std::string connect_host =
        (host == "0.0.0.0") ? "127.0.0.1" : ((host == "::") ? "::1" : host);
    const std::string host_header =
        (connect_host.find(':') != std::string::npos) ? ("[" + connect_host + "]") : connect_host;
    const std::string port_str = std::to_string(port);

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo* res = nullptr;
    if (getaddrinfo(connect_host.c_str(), port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
        return false;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    auto remaining_ms = [&]() -> int {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return 0;
        const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        return static_cast<int>(std::clamp<long long>(ms, 1, 1500));
    };

    CliSocket sock = kBadCliSocket;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        CliSocket cand = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (cand == kBadCliSocket) continue;

        if (!cli_set_nonblocking(cand)) {
            cli_close_socket(cand);
            continue;
        }

        const int crc = connect(cand, rp->ai_addr, static_cast<socklen_t>(rp->ai_addrlen));
        if (crc == 0) {
            sock = cand;
            break;
        }
        if (cli_connect_in_progress()) {
            const int rem = remaining_ms();
            if (rem > 0 && cli_wait_socket(cand, true, rem) > 0) {
                int so_err = 0;
                socklen_t so_len = sizeof(so_err);
                if (getsockopt(cand, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len) == 0 &&
                    so_err == 0) {
                    sock = cand;
                    break;
                }
            }
        }
        cli_close_socket(cand);
    }
    freeaddrinfo(res);

    if (sock == kBadCliSocket) {
        return false;
    }

    struct SockGuard {
        CliSocket s;
        ~SockGuard() { cli_close_socket(s); }
    } sock_guard{sock};

    const std::string req =
        "GET /health HTTP/1.1\r\n"
        "Host: " + host_header + ":" + port_str + "\r\n"
        "Connection: close\r\n\r\n";

    size_t sent = 0;
    while (sent < req.size()) {
        const int rem = remaining_ms();
        if (rem <= 0) return false;
        const long long n = cli_send_some(sock, req.data() + sent, req.size() - sent);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && cli_io_would_block()) {
            if (cli_wait_socket(sock, true, rem) <= 0) return false;
        } else {
            return false;
        }
    }

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    constexpr size_t kMaxRespBytes = 1024ULL * 1024ULL;
    size_t hdr_end = std::string::npos;
    size_t body_start = 0;
    bool has_content_length = false;
    size_t content_length = 0;

    while (raw.size() < kMaxRespBytes) {
        const int rem = remaining_ms();
        if (rem <= 0) break;
        const int wr = cli_wait_socket(sock, false, rem);
        if (wr <= 0) break;

        const long long n = cli_recv_some(sock, buf, sizeof(buf));
        if (n > 0) {
            raw.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                const size_t crlf2 = raw.find("\r\n\r\n");
                if (crlf2 != std::string::npos) {
                    hdr_end = crlf2;
                    body_start = crlf2 + 4;
                } else {
                    const size_t lf2 = raw.find("\n\n");
                    if (lf2 != std::string::npos) {
                        hdr_end = lf2;
                        body_start = lf2 + 2;
                    }
                }
                if (hdr_end != std::string::npos) {
                    std::string hdrs = raw.substr(0, hdr_end);
                    std::string hdrs_low;
                    hdrs_low.reserve(hdrs.size());
                    for (unsigned char c : hdrs) {
                        hdrs_low.push_back(static_cast<char>(std::tolower(c)));
                    }
                    const size_t cl_pos = hdrs_low.find("content-length:");
                    if (cl_pos != std::string::npos) {
                        size_t val_pos = cl_pos + 15;
                        while (val_pos < hdrs_low.size() &&
                               (hdrs_low[val_pos] == ' ' || hdrs_low[val_pos] == '\t')) {
                            ++val_pos;
                        }
                        size_t val_end = val_pos;
                        while (val_end < hdrs_low.size() &&
                               std::isdigit(static_cast<unsigned char>(hdrs_low[val_end])) != 0) {
                            ++val_end;
                        }
                        if (val_end > val_pos) {
                            try {
                                content_length = std::stoull(hdrs_low.substr(val_pos, val_end - val_pos));
                                has_content_length = true;
                            } catch (...) {
                            }
                        }
                    }
                }
            }
            if (hdr_end != std::string::npos && has_content_length &&
                raw.size() >= body_start + content_length) {
                break;
            }
        } else if (n == 0) {
            break;
        } else if (!cli_io_would_block()) {
            return false;
        }
    }

    if (hdr_end == std::string::npos) {
        return false;
    }

    const size_t line_end = raw.find('\n');
    const std::string status_line = (line_end == std::string::npos) ? raw.substr(0, hdr_end) : raw.substr(0, line_end);
    if (status_line.find("200") == std::string::npos) {
        return false;
    }

    out_body = has_content_length
        ? raw.substr(body_start, std::min(content_length, raw.size() - body_start))
        : raw.substr(body_start);
    return !out_body.empty();
}

int cmd_pull(int argc, char** argv) {
    std::string spec;
    bool to_local = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--local") {
            to_local = true;
        } else if (a == "-h" || a == "--help") {
            std::printf("Usage: offram pull <alias-or-hf-url> [--local]\n");
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            throw std::invalid_argument("Unknown flag for pull: " + a);
        } else if (spec.empty()) {
            spec = a;
        } else {
            throw std::invalid_argument("Unexpected extra argument for pull: " + a);
        }
    }
    if (spec.empty()) {
        std::fprintf(stderr, "Usage: offram pull <alias-or-hf-url> [--local]\n");
        return 1;
    }

    (void)load_and_apply_global_config();

    const std::string saved_path = pull_model(spec, to_local);
    const GgufSummary sum = GgufModel::inspect_gguf_file(saved_path);
    std::printf("Saved model : %s\n", saved_path.c_str());
    std::printf("Summary     : arch=%s, quant=%s, size=%s, layers=%u, d_model=%u\n",
                sum.arch.empty() ? "unknown" : sum.arch.c_str(),
                sum.quant_name.empty() ? "unknown" : sum.quant_name.c_str(),
                format_bytes(sum.file_size_bytes).c_str(),
                sum.n_layers,
                sum.d_model);
    return 0;
}

int cmd_list(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("Usage: offram list\n");
            return 0;
        }
        throw std::invalid_argument("Unknown argument for list: " + a);
    }

    (void)load_and_apply_global_config();

    const std::vector<GgufSummary> models = list_local_models();
    if (models.empty()) {
        std::printf("No local models found.\nRun: offram pull qwen2.5:3b\n");
        return 0;
    }

    struct Row {
        std::string name;
        std::string arch;
        std::string quant;
        std::string size;
        std::string path;
    };
    std::vector<Row> rows;
    rows.reserve(models.size());
    size_t w_name = 4;
    size_t w_arch = 4;
    size_t w_quant = 5;
    size_t w_size = 4;
    for (const auto& m : models) {
        Row r;
        const std::string fname = std::filesystem::path(m.path).filename().string();
        if (!fname.empty()) {
            r.name = friendly_model_alias(fname);
            if (r.name.empty()) r.name = fname;
        } else {
            r.name = m.model_name.empty() ? "-" : m.model_name;
        }
        r.arch = m.arch.empty() ? "-" : m.arch;
        r.quant = m.quant_name.empty() ? "-" : m.quant_name;
        r.size = format_bytes(m.file_size_bytes);
        r.path = m.path;
        w_name = std::max(w_name, r.name.size());
        w_arch = std::max(w_arch, r.arch.size());
        w_quant = std::max(w_quant, r.quant.size());
        w_size = std::max(w_size, r.size.size());
        rows.push_back(std::move(r));
    }

    std::printf("%-*s  %-*s  %-*s  %-*s  %s\n",
                static_cast<int>(w_name), "NAME",
                static_cast<int>(w_arch), "ARCH",
                static_cast<int>(w_quant), "QUANT",
                static_cast<int>(w_size), "SIZE",
                "PATH");
    for (const auto& r : rows) {
        std::printf("%-*s  %-*s  %-*s  %-*s  %s\n",
                    static_cast<int>(w_name), r.name.c_str(),
                    static_cast<int>(w_arch), r.arch.c_str(),
                    static_cast<int>(w_quant), r.quant.c_str(),
                    static_cast<int>(w_size), r.size.c_str(),
                    r.path.c_str());
    }
    return 0;
}

int cmd_rm(int argc, char** argv) {
    std::vector<std::string> specs;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("Usage: offram rm <model> [<model2> ...]\n");
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            throw std::invalid_argument("Unknown flag for rm: " + a);
        } else {
            specs.push_back(std::move(a));
        }
    }
    if (specs.empty()) {
        std::fprintf(stderr, "Usage: offram rm <model> [<model2> ...]\n");
        return 1;
    }

    (void)load_and_apply_global_config();

    for (const auto& spec : specs) {
        remove_local_model(spec);
        std::printf("deleted '%s'\n", spec.c_str());
    }
    return 0;
}

int cmd_show(int argc, char** argv) {
    enum class ShowSection { All, System, Parameters, Template, Modelfile };
    ShowSection section = ShowSection::All;
    std::string model_spec;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("Usage: offram show <model> [--system|--parameters|--template|--modelfile]\n");
            return 0;
        } else if (a == "--system") {
            section = ShowSection::System;
        } else if (a == "--parameters") {
            section = ShowSection::Parameters;
        } else if (a == "--template") {
            section = ShowSection::Template;
        } else if (a == "--modelfile") {
            section = ShowSection::Modelfile;
        } else if (!a.empty() && a[0] == '-') {
            throw std::invalid_argument("Unknown flag for show: " + a);
        } else if (model_spec.empty()) {
            model_spec = std::move(a);
        } else {
            throw std::invalid_argument("Unexpected extra argument for show: " + a);
        }
    }
    if (model_spec.empty()) {
        std::fprintf(stderr, "Usage: offram show <model> [--system|--parameters|--template|--modelfile]\n");
        return 1;
    }

    (void)load_and_apply_global_config();

    const std::string model_path = resolve_model_spec(model_spec);
    const GgufSummary sum = GgufModel::inspect_gguf_file(model_path);
    GgufModel model;
    model.load(model_path);

    const ModelConfig& cfg = model.config();
    const SamplingParams default_sp;
    const EngineOptions default_opts;

    switch (section) {
        case ShowSection::System:
            std::printf("(none)\n");
            break;
        case ShowSection::Parameters:
            print_model_parameters(default_sp, default_opts.ctx_tokens);
            break;
        case ShowSection::Template:
            print_model_template(model);
            break;
        case ShowSection::Modelfile:
            std::printf("# Modelfile generated by offram show\n");
            std::printf("FROM %s\n", model_path.c_str());
            if (!cfg.chat_template.empty()) {
                std::printf("TEMPLATE \"\"\"%s\"\"\"\n", cfg.chat_template.c_str());
            }
            std::printf("PARAMETER temperature %.2f\n", default_sp.temperature);
            std::printf("PARAMETER top_p %.2f\n", default_sp.top_p);
            std::printf("PARAMETER top_k %d\n", default_sp.top_k);
            std::printf("PARAMETER repeat_penalty %.2f\n", default_sp.repeat_penalty);
            std::printf("PARAMETER num_ctx %zu\n", default_opts.ctx_tokens);
            break;
        case ShowSection::All:
            print_model_info_block(model, model_path, sum.quant_name, sum.file_size_bytes);
            std::printf("\n  Parameters\n");
            print_model_parameters(default_sp, default_opts.ctx_tokens);
            break;
    }
    return 0;
}

int cmd_ps(int argc, char** argv) {
    const OfframConfig cfg = load_and_apply_global_config();
    std::string host;
    uint16_t port = 11435;
    resolve_default_host_port(host, port, cfg);

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("Usage: offram ps [--host <ip>] [--port <port>]\n");
            return 0;
        } else if (a == "--host") {
            host = require_arg(argc, argv, i, a);
        } else if (a == "--port") {
            const size_t p = parse_size_arg(require_arg(argc, argv, i, a), a);
            if (p > static_cast<size_t>(std::numeric_limits<uint16_t>::max())) {
                throw std::invalid_argument("Port out of range (0..65535)");
            }
            port = static_cast<uint16_t>(p);
        } else if (!a.empty() && a[0] == '-') {
            throw std::invalid_argument("Unknown flag for ps: " + a);
        } else {
            throw std::invalid_argument("Unexpected argument for ps: " + a);
        }
    }

    std::string body;
    if (!query_http_health(host, port, body)) {
        std::printf("No running offram server at http://%s:%u\n", host.c_str(), static_cast<unsigned>(port));
        return 0;
    }

    JsonValue root;
    if (!parse_json(body, root) || root.kind != JsonValue::Kind::Object) {
        std::printf("No running offram server at http://%s:%u\n", host.c_str(), static_cast<unsigned>(port));
        return 0;
    }
    const JsonValue* status_v = root.find("status");
    if (status_v == nullptr || status_v->as_string() != "ok") {
        std::printf("No running offram server at http://%s:%u\n", host.c_str(), static_cast<unsigned>(port));
        return 0;
    }

    const std::string model_raw = root.find("model") ? root.find("model")->as_string("-") : "-";
    const std::string name = friendly_name_from_path_or_spec(model_raw);
    const std::string edition = root.find("edition") ? root.find("edition")->as_string("-") : "-";
    const std::string cache = root.find("cache_mode") ? root.find("cache_mode")->as_string("-") : "-";
    const uint64_t ram_bytes = root.find("ram_bytes")
        ? static_cast<uint64_t>(std::max<int64_t>(0, root.find("ram_bytes")->as_int(0)))
        : 0ULL;
    const uint64_t ssd_bytes = root.find("nvme_bytes")
        ? static_cast<uint64_t>(std::max<int64_t>(0, root.find("nvme_bytes")->as_int(0)))
        : 0ULL;
    const double hit_rate = root.find("kv_hit_rate_pct") ? root.find("kv_hit_rate_pct")->as_number(100.0) : 100.0;

    const std::string ram_str = format_bytes(ram_bytes);
    const std::string ssd_str = format_bytes(ssd_bytes);
    char hit_buf[32];
    std::snprintf(hit_buf, sizeof(hit_buf), "%.1f%%", std::isfinite(hit_rate) ? hit_rate : 0.0);
    const std::string hit_str(hit_buf);
    const std::string endpoint = "http://" + host + ":" + std::to_string(port);

    const size_t w_name = std::max<size_t>(4, name.size());
    const size_t w_ed = std::max<size_t>(7, edition.size());
    const size_t w_cache = std::max<size_t>(5, cache.size());
    const size_t w_ram = std::max<size_t>(6, ram_str.size());
    const size_t w_ssd = std::max<size_t>(6, ssd_str.size());
    const size_t w_hit = std::max<size_t>(8, hit_str.size());

    std::printf("%-*s  %-*s  %-*s  %-*s  %-*s  %-*s  %s\n",
                static_cast<int>(w_name), "NAME",
                static_cast<int>(w_ed), "EDITION",
                static_cast<int>(w_cache), "CACHE",
                static_cast<int>(w_ram), "RAM KV",
                static_cast<int>(w_ssd), "SSD KV",
                static_cast<int>(w_hit), "HIT RATE",
                "ENDPOINT");
    std::printf("%-*s  %-*s  %-*s  %-*s  %-*s  %-*s  %s\n",
                static_cast<int>(w_name), name.c_str(),
                static_cast<int>(w_ed), edition.c_str(),
                static_cast<int>(w_cache), cache.c_str(),
                static_cast<int>(w_ram), ram_str.c_str(),
                static_cast<int>(w_ssd), ssd_str.c_str(),
                static_cast<int>(w_hit), hit_str.c_str(),
                endpoint.c_str());
    return 0;
}

void print_session_stats(const SessionStats& st) {
    std::printf(
        "Edition       : %s\n"
        "Compute       : %s\n"
        "I/O Backend   : %s (%s)\n"
        "Tokens        : %zu total, %zu active in RAM\n"
        "RAM KV        : %s\n"
        "Cold SSD KV   : %zu pages (%s)\n"
        "I/O Wait      : %.2f%%\n"
        "Throughput    : %.2f tok/s\n"
        "Prefix Cache  : %llu hits, %llu misses (%.1f%% hit rate)\n",
        st.edition.empty() ? kEditionName : st.edition.c_str(),
        st.compute_backend_name.empty() ? "CPU" : st.compute_backend_name.c_str(),
        st.io_backend_name.c_str(),
        st.cache_mode.c_str(),
        st.total_tokens,
        st.active_ram_tokens,
        format_bytes(st.ram_bytes).c_str(),
        st.ssd_cold_pages,
        format_bytes(st.ssd_bytes).c_str(),
        st.io_wait_pct,
        st.tokens_per_sec,
        static_cast<unsigned long long>(st.kv_prefix_hits),
        static_cast<unsigned long long>(st.kv_prefix_misses),
        st.kv_hit_rate_pct);
}

bool read_repl_input(std::string& out, bool& out_multiline) {
    out.clear();
    out_multiline = false;
    std::printf(">>> ");
    std::fflush(stdout);

    std::string line;
    if (!std::getline(std::cin, line)) {
        std::printf("\n");
        return false;
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }

    if (line.size() >= 3 && line.compare(0, 3, "\"\"\"") == 0) {
        out_multiline = true;
        std::string rest = line.substr(3);
        const size_t close_same = rest.find("\"\"\"");
        if (close_same != std::string::npos) {
            out = rest.substr(0, close_same);
            return true;
        }

        std::string acc = rest;
        bool have_line = !rest.empty();
        std::string cont;
        while (true) {
            std::printf("... ");
            std::fflush(stdout);
            if (!std::getline(std::cin, cont)) {
                std::printf("\n");
                out = std::move(acc);
                return !out.empty();
            }
            if (!cont.empty() && cont.back() == '\r') {
                cont.pop_back();
            }
            const size_t close_pos = cont.find("\"\"\"");
            if (close_pos != std::string::npos) {
                if (close_pos > 0) {
                    if (have_line) acc.push_back('\n');
                    acc.append(cont, 0, close_pos);
                }
                out = std::move(acc);
                return true;
            }
            if (have_line) acc.push_back('\n');
            acc.append(cont);
            have_line = true;
        }
    }

    if (!line.empty() && line.back() == '\\') {
        out_multiline = true;
        line.pop_back();
        std::string cont;
        while (true) {
            std::printf("... ");
            std::fflush(stdout);
            if (!std::getline(std::cin, cont)) {
                std::printf("\n");
                out = std::move(line);
                return !out.empty();
            }
            if (!cont.empty() && cont.back() == '\r') {
                cont.pop_back();
            }
            const bool more = (!cont.empty() && cont.back() == '\\');
            if (more) {
                cont.pop_back();
            }
            line.push_back('\n');
            line.append(cont);
            if (!more) {
                break;
            }
        }
    }

    out = std::move(line);
    return true;
}

void print_repl_help() {
    std::printf(
        "Available Commands:\n"
        "  /set            Set session variables (/set system ..., /set verbose, /set quiet, /set <k> <v>)\n"
        "  /show           Show model info (info, system, parameters, template, stats)\n"
        "  /stats          Show session KV cache and throughput statistics\n"
        "  /clear          Clear session context and conversation history\n"
        "  /bye, /exit     Exit\n"
        "  /?, /help       Show this help message\n\n"
        "Use \"\"\" for multiline blocks (or trailing \\), and Ctrl+C to interrupt generation.\n");
}

int cmd_run_args(int start_idx, int argc, char** argv) {
    OfframConfig app_cfg = load_and_apply_global_config();
    std::string model_spec;
    std::string prompt;
    bool has_prompt = false;
    std::string system_prompt;
    bool force_interactive = false;
    bool raw_prompt = false;
    bool verbose = false;
    bool has_n_predict = false;
    int n_predict = 512;

    EngineOptions opts;
    SamplingParams sp;
    apply_config_defaults_to_run_opts(app_cfg, opts, sp);

    CliStorageFlags storage_flags;

    for (int i = start_idx; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_run_help();
            return 0;
        } else if (a == "-m" || a == "--model") {
            model_spec = require_arg(argc, argv, i, a);
        } else if (a == "-hf" || a == "--hf-repo") {
            model_spec = normalize_hf_repo_arg(require_arg(argc, argv, i, a));
        } else if (a == "-p" || a == "--prompt") {
            prompt = require_arg(argc, argv, i, a);
            has_prompt = true;
        } else if (a == "-f" || a == "--file") {
            prompt = read_text_file(require_arg(argc, argv, i, a));
            has_prompt = true;
        } else if (a == "-sys" || a == "--system" || a == "--system-prompt") {
            system_prompt = require_arg(argc, argv, i, a);
        } else if (a == "-c" || a == "--ctx" || a == "--ctx-size") {
            opts.ctx_tokens = parse_size_arg(require_arg(argc, argv, i, a), a);
        } else if (a == "-n" || a == "--n-predict" || a == "--max-tokens") {
            n_predict = parse_int_arg(require_arg(argc, argv, i, a), a);
            has_n_predict = true;
        } else if (a == "-t" || a == "--threads") {
            opts.threads = parse_int_arg(require_arg(argc, argv, i, a), a);
        } else if (a == "-s" || a == "--seed") {
            sp.seed = static_cast<uint64_t>(parse_size_arg(require_arg(argc, argv, i, a), a));
        } else if (a == "--temp" || a == "--temperature") {
            sp.temperature = parse_float_arg(require_arg(argc, argv, i, a), a);
            if (sp.temperature < 0.0f) {
                throw std::invalid_argument("Invalid --temp: must be >= 0");
            }
        } else if (a == "--top-p") {
            sp.top_p = parse_float_arg(require_arg(argc, argv, i, a), a);
            if (sp.top_p <= 0.0f || sp.top_p > 1.0f) {
                throw std::invalid_argument("Invalid --top-p: must be in (0, 1]");
            }
        } else if (a == "--top-k") {
            sp.top_k = parse_int_arg(require_arg(argc, argv, i, a), a);
        } else if (a == "--repeat-penalty") {
            sp.repeat_penalty = parse_float_arg(require_arg(argc, argv, i, a), a);
            if (sp.repeat_penalty <= 0.0f) {
                throw std::invalid_argument("Invalid --repeat-penalty: must be > 0");
            }
        } else if (a == "-i" || a == "--interactive" || a == "-cnv" || a == "--conversation") {
            force_interactive = true;
        } else if (a == "--raw" || a == "--raw-prompt") {
            raw_prompt = true;
        } else if (a == "--verbose") {
            verbose = true;
        } else if (try_parse_storage_cli_flag(i, argc, argv, a, opts, storage_flags)) {
            // Handled storage CLI flag.
        } else if (a == "--ram-tokens") {
            opts.active_ram_tokens = parse_size_arg(require_arg(argc, argv, i, a), a);
        } else if (a == "-ngl" || a == "--n-gpu-layers") {
            opts.n_gpu_layers = parse_int_arg(require_arg(argc, argv, i, a), a);
#ifndef __APPLE__
            if (opts.n_gpu_layers != 0) {
                std::fprintf(stderr, "Note: %s GPU offload is Apple Silicon Metal only; falling back to CPU.\n", a.c_str());
            }
#endif
        } else if (a == "-fa" || a == "--flash-attn") {
            std::fprintf(stderr, "Note: %s is accepted for compatibility only and ignored (OffRAM uses its built-in attention kernel).\n", a.c_str());
        } else if (a == "--jinja" || a == "--color") {
            // Accepted llama.cpp compatibility flags.
        } else if (reject_pro_only_flag(argc, argv, i, a)) {
            // -np 1 accepted for llama.cpp compatibility.
        } else if (!a.empty() && a[0] == '-') {
            throw std::invalid_argument("Unknown flag for run: " + a);
        } else if (model_spec.empty()) {
            model_spec = a;
        } else if (!has_prompt) {
            prompt = a;
            has_prompt = true;
        } else {
            prompt += " ";
            prompt += a;
        }
    }

    if (has_n_predict) {
        if (n_predict < 0) {
            sp.max_tokens = static_cast<int>(std::min<size_t>(
                opts.ctx_tokens, static_cast<size_t>(std::numeric_limits<int>::max())));
        } else {
            sp.max_tokens = n_predict;
        }
    }

    if (model_spec.empty()) {
        std::fprintf(stderr, "Usage: offram run <model> [prompt] [flags]\n");
        return 1;
    }

    if (!has_prompt && !force_interactive && !is_stdin_tty()) {
        std::string stdin_text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        while (!stdin_text.empty() && (stdin_text.back() == '\n' || stdin_text.back() == '\r')) {
            stdin_text.pop_back();
        }
        const bool only_ws = std::all_of(stdin_text.begin(), stdin_text.end(), [](unsigned char c) {
            return std::isspace(c) != 0;
        });
        if (only_ws) {
            return 0;
        }
        prompt = std::move(stdin_text);
        has_prompt = true;
    }

    if (has_prompt && prompt.empty() && !force_interactive) {
        return 0;
    }

    resolve_and_apply_cli_storage(app_cfg, opts, storage_flags);

    const std::string model_path = resolve_or_autopull_model(model_spec);
    GgufModel model;
    model.load(model_path);

    auto session = std::make_unique<ChatSession>(model, opts);
    std::vector<ChatMessage> history;
    if (!system_prompt.empty()) {
        history.push_back(ChatMessage{"system", system_prompt});
    }

    auto print_verbose_stats = [&](const ChatCompletionResult& res) {
        if (!verbose) return;
        const SessionStats st = session->stats();
        std::fprintf(stderr,
                     "[eval: prompt=%zu tokens (%.1f tok/s, %.1f ms), gen=%zu tokens (%.2f tok/s), compute=%s]\n",
                     res.prompt_tokens, res.prefill_tokens_per_sec, res.prefill_ms,
                     res.completion_tokens, res.tokens_per_sec,
                     res.compute_backend_name.empty() ? "CPU" : res.compute_backend_name.c_str());
    };

    if (has_prompt && !force_interactive) {
        if (raw_prompt && !system_prompt.empty()) {
            throw std::invalid_argument("--raw cannot be combined with --system");
        }
        history.push_back(ChatMessage{raw_prompt ? "__offram_raw_prompt__" : "user", prompt});
        const ChatCompletionResult res = session->generate_turn(
            history,
            sp,
            [](std::string_view delta) -> bool {
                std::fwrite(delta.data(), 1, delta.size(), stdout);
                std::fflush(stdout);
                return true;
            });
        std::printf("\n");
        print_verbose_stats(res);
        if (res.error_status != 0) {
            std::fprintf(stderr, "Error: %s\n", res.error.empty() ? "generation failed" : res.error.c_str());
            return 1;
        }
        return 0;
    }

    const ModelConfig& cfg = model.config();
    const std::string fname = std::filesystem::path(model_path).filename().string();
    std::string friendly_name = !fname.empty() ? friendly_model_alias(fname) : cfg.model_name;
    if (friendly_name.empty()) {
        friendly_name = !fname.empty() ? fname : model_path;
    }
    std::printf("%s v%s (%s) \xC2\xB7 %s (%s, layers=%u, ctx=%zu)\n"
                "Send a message (/? for help)\n\n",
                kBrandName,
                kVersion,
                kEditionName,
                friendly_name.c_str(),
                cfg.arch.empty() ? "unknown" : cfg.arch.c_str(),
                cfg.n_layers,
                opts.ctx_tokens);

    auto run_repl_turn = [&](const std::string& user_msg) {
        history.push_back(ChatMessage{"user", user_msg});
        std::string streamed;
        try {
            ChatCompletionResult res;
            {
                SigintGuard sig_guard(handle_gen_interrupt);
                res = session->generate_turn(
                    history,
                    sp,
                    [&](std::string_view delta) -> bool {
                        if (g_gen_interrupt != 0) {
                            return false;
                        }
                        streamed.append(delta);
                        std::fwrite(delta.data(), 1, delta.size(), stdout);
                        std::fflush(stdout);
                        return g_gen_interrupt == 0;
                    });
            }
            if (g_gen_interrupt != 0 || res.finish_reason == "abort") {
                if (!streamed.empty() && streamed.back() != '\n') {
                    std::printf("\n");
                    std::fflush(stdout);
                }
                std::fprintf(stderr, "^C\n");
                std::fflush(stderr);
                const std::string partial = res.text.empty() ? streamed : res.text;
                if (!partial.empty()) {
                    history.push_back(ChatMessage{"assistant", partial});
                } else {
                    history.pop_back();
                }
                return;
            }
            std::printf("\n");
            print_verbose_stats(res);
            if (res.error_status != 0) {
                std::fprintf(stderr, "Error: %s\n", res.error.empty() ? "generation failed" : res.error.c_str());
                history.pop_back();
                return;
            }
            history.push_back(ChatMessage{"assistant", res.text.empty() ? streamed : res.text});
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "\n[error] %s\n",
                         (ex.what() && ex.what()[0] != '\0') ? ex.what() : "generation failed");
            history.pop_back();
        }
    };

    if (has_prompt && !prompt.empty()) {
        run_repl_turn(prompt);
    }

    std::string input;
    bool was_multiline = false;
    while (read_repl_input(input, was_multiline)) {
        if (input.empty()) {
            continue;
        }
        if (!was_multiline && input[0] == '/') {
            const std::string cmd_line = trim_ascii_ws(input);
            if (cmd_line == "/?" || cmd_line == "/help") {
                print_repl_help();
                continue;
            }
            if (cmd_line == "/bye" || cmd_line == "/exit" || cmd_line == "/quit") {
                break;
            }
            if (cmd_line == "/clear") {
                session->clear();
                history.clear();
                if (!system_prompt.empty()) {
                    history.push_back(ChatMessage{"system", system_prompt});
                }
                std::printf("Session cleared.\n");
                continue;
            }
            if (cmd_line == "/stats") {
                print_session_stats(session->stats());
                continue;
            }
            if (cmd_line == "/show" || cmd_line.compare(0, 6, "/show ") == 0 || cmd_line.compare(0, 6, "/show\t") == 0) {
                const std::string sub = (cmd_line.size() > 5) ? trim_ascii_ws(cmd_line.substr(5)) : "";
                if (sub.empty() || sub == "info") {
                    const GgufSummary sum = GgufModel::inspect_gguf_file(model_path);
                    print_model_info_block(model, model_path, sum.quant_name, sum.file_size_bytes);
                    std::printf("\n  Parameters\n");
                    print_model_parameters(sp, opts.ctx_tokens);
                } else if (sub == "system") {
                    std::printf("%s\n", system_prompt.empty() ? "(none)" : system_prompt.c_str());
                } else if (sub == "parameters") {
                    print_model_parameters(sp, opts.ctx_tokens);
                } else if (sub == "template") {
                    print_model_template(model);
                } else if (sub == "stats") {
                    print_session_stats(session->stats());
                } else {
                    std::printf("Unknown /show target '%s'. Available: info, system, parameters, template, stats\n",
                                sub.c_str());
                }
                continue;
            }
            if (cmd_line == "/set" || cmd_line.compare(0, 5, "/set ") == 0 || cmd_line.compare(0, 5, "/set\t") == 0) {
                const std::string rest = (cmd_line.size() > 4) ? trim_ascii_ws(cmd_line.substr(4)) : "";
                if (rest.empty()) {
                    std::printf("Usage: /set system <text> | /set verbose | /set quiet | /set [parameter] <key> <value>\n");
                    continue;
                }
                auto next_token = [](std::string_view sv, std::string& tok, std::string& tail) {
                    size_t i = 0;
                    while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i])) == 0) {
                        ++i;
                    }
                    tok = std::string(sv.substr(0, i));
                    tail = trim_ascii_ws(sv.substr(i));
                };
                std::string sub;
                std::string tail;
                next_token(rest, sub, tail);
                if (sub == "verbose") {
                    verbose = true;
                    std::printf("Verbose output enabled.\n");
                } else if (sub == "quiet") {
                    verbose = false;
                    std::printf("Verbose output disabled.\n");
                } else if (sub == "system") {
                    if (tail.empty()) {
                        std::printf("Usage: /set system <text>\n");
                    } else {
                        system_prompt = tail;
                        if (!history.empty() && history.front().role == "system") {
                            history.front().content = system_prompt;
                        } else {
                            history.insert(history.begin(), ChatMessage{"system", system_prompt});
                        }
                        std::printf("Set system message.\n");
                    }
                } else {
                    std::string key;
                    std::string val_str;
                    if (sub == "parameter") {
                        next_token(tail, key, val_str);
                    } else {
                        key = sub;
                        val_str = tail;
                    }
                    if (key.empty() || val_str.empty()) {
                        std::printf("Usage: /set [parameter] <key> <value>\n");
                        continue;
                    }
                    try {
                        if (key == "temperature" || key == "temp") {
                            const float v = parse_float_arg(val_str.c_str(), key);
                            if (v < 0.0f) throw std::invalid_argument("temperature must be >= 0");
                            sp.temperature = v;
                            std::printf("Set %s = %.2f\n", key.c_str(), sp.temperature);
                        } else if (key == "top_p") {
                            const float v = parse_float_arg(val_str.c_str(), key);
                            if (v <= 0.0f || v > 1.0f) throw std::invalid_argument("top_p must be in (0, 1]");
                            sp.top_p = v;
                            std::printf("Set %s = %.2f\n", key.c_str(), sp.top_p);
                        } else if (key == "top_k") {
                            sp.top_k = parse_int_arg(val_str.c_str(), key);
                            std::printf("Set %s = %d\n", key.c_str(), sp.top_k);
                        } else if (key == "repeat_penalty") {
                            const float v = parse_float_arg(val_str.c_str(), key);
                            if (v <= 0.0f) throw std::invalid_argument("repeat_penalty must be > 0");
                            sp.repeat_penalty = v;
                            std::printf("Set %s = %.2f\n", key.c_str(), sp.repeat_penalty);
                        } else if (key == "seed") {
                            sp.seed = static_cast<uint64_t>(parse_size_arg(val_str.c_str(), key));
                            std::printf("Set %s = %llu\n", key.c_str(), static_cast<unsigned long long>(sp.seed));
                        } else if (key == "num_predict" || key == "max_tokens" || key == "n_predict") {
                            const int v = parse_int_arg(val_str.c_str(), key);
                            sp.max_tokens = (v < 0)
                                ? static_cast<int>(std::min<size_t>(
                                      opts.ctx_tokens, static_cast<size_t>(std::numeric_limits<int>::max())))
                                : v;
                            std::printf("Set %s = %d\n", key.c_str(), sp.max_tokens);
                        } else if (key == "num_ctx" || key == "ctx") {
                            const size_t v = parse_size_arg(val_str.c_str(), key);
                            if (v < 2) throw std::invalid_argument("ctx must be >= 2");
                            EngineOptions next_opts = opts;
                            next_opts.ctx_tokens = v;
                            auto next_session = std::make_unique<ChatSession>(model, next_opts);
                            opts.ctx_tokens = v;
                            session = std::move(next_session);
                            std::printf("Set %s = %zu\n", key.c_str(), opts.ctx_tokens);
                        } else {
                            std::printf("Unknown parameter '%s'.\n", key.c_str());
                        }
                    } catch (const std::exception& ex) {
                        std::fprintf(stderr, "Error: %s\n", ex.what());
                    }
                }
                continue;
            }
            std::printf("Unknown command '%s'. Type /? for help.\n", cmd_line.c_str());
            continue;
        }

        run_repl_turn(input);
    }
    return 0;
}

int cmd_serve(int argc, char** argv) {
    OfframConfig cfg = load_and_apply_global_config();
    std::string model_spec;
    std::string model_alias;
    std::string host;
    uint16_t port = 11435;
    resolve_default_host_port(host, port, cfg);
    std::string cors_origin;
    std::string api_key;
    auto validate_api_key = [](const std::string& key) -> const std::string& {
        for (unsigned char c : key) {
            if (c < 0x21 || c == 0x7F) {
                throw std::invalid_argument("API key must be a single token without whitespace or control chars");
            }
        }
        return key;
    };
    auto read_api_key_file = [&](const std::string& path) -> std::string {
        std::ifstream in(path);
        if (!in) {
            throw std::invalid_argument("Cannot open --api-key-file: " + path);
        }
        std::string key;
        std::getline(in, key);
        const auto not_space = [](unsigned char c) { return !std::isspace(c); };
        key.erase(key.begin(), std::find_if(key.begin(), key.end(), not_space));
        key.erase(std::find_if(key.rbegin(), key.rend(), not_space).base(), key.end());
        if (key.empty()) {
            throw std::invalid_argument("API key file is empty: " + path);
        }
        return validate_api_key(key);
    };
    if (const char* env_key = std::getenv("OFFRAM_API_KEY")) {
        if (env_key[0] != '\0') api_key = validate_api_key(env_key);
    }
    if (const char* env_key_file = std::getenv("OFFRAM_API_KEY_FILE")) {
        if (env_key_file[0] != '\0') api_key = read_api_key_file(env_key_file);
    }
    EngineOptions opts;
    SamplingParams unused_sp;
    apply_config_defaults_to_run_opts(cfg, opts, unused_sp);

    CliStorageFlags storage_flags;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_serve_help();
            return 0;
        } else if (a == "-m" || a == "--model") {
            model_spec = require_arg(argc, argv, i, a);
        } else if (a == "-hf" || a == "--hf-repo") {
            model_spec = normalize_hf_repo_arg(require_arg(argc, argv, i, a));
        } else if (a == "--alias") {
            model_alias = require_arg(argc, argv, i, a);
        } else if (a == "--host") {
            host = require_arg(argc, argv, i, a);
        } else if (a == "--port") {
            const size_t p = parse_size_arg(require_arg(argc, argv, i, a), a);
            if (p > static_cast<size_t>(std::numeric_limits<uint16_t>::max())) {
                throw std::invalid_argument("Port out of range (0..65535)");
            }
            port = static_cast<uint16_t>(p);
        } else if (a == "--cors-origin") {
            cors_origin = require_arg(argc, argv, i, a);
            const bool ok_origin = cors_origin == "*" ||
                ((cors_origin.rfind("http://", 0) == 0 || cors_origin.rfind("https://", 0) == 0) &&
                 cors_origin.find_first_of(" /", cors_origin.find("//") + 2) == std::string::npos &&
                 cors_origin.size() > cors_origin.find("//") + 2);
            if (!ok_origin) {
                throw std::invalid_argument("Invalid --cors-origin: use '*' or scheme://host[:port]");
            }
        } else if (a == "--api-key") {
            api_key = validate_api_key(require_arg(argc, argv, i, a));
            if (api_key.empty()) {
                throw std::invalid_argument("API key cannot be empty");
            }
        } else if (a == "--api-key-file") {
            api_key = read_api_key_file(require_arg(argc, argv, i, a));
        } else if (try_parse_storage_cli_flag(i, argc, argv, a, opts, storage_flags)) {
            // Handled storage CLI flag.
        } else if (a == "-c" || a == "--ctx" || a == "--ctx-size") {
            opts.ctx_tokens = parse_size_arg(require_arg(argc, argv, i, a), a);
        } else if (a == "--ram-tokens") {
            opts.active_ram_tokens = parse_size_arg(require_arg(argc, argv, i, a), a);
        } else if (a == "-t" || a == "--threads") {
            opts.threads = parse_int_arg(require_arg(argc, argv, i, a), a);
        } else if (a == "-ngl" || a == "--n-gpu-layers") {
            opts.n_gpu_layers = parse_int_arg(require_arg(argc, argv, i, a), a);
#ifndef __APPLE__
            if (opts.n_gpu_layers != 0) {
                std::fprintf(stderr, "Note: %s GPU offload is Apple Silicon Metal only; falling back to CPU.\n", a.c_str());
            }
#endif
        } else if (a == "-fa" || a == "--flash-attn") {
            std::fprintf(stderr, "Note: %s is accepted for compatibility only and ignored (OffRAM uses its built-in attention kernel).\n", a.c_str());
        } else if (a == "--jinja") {
            // Accepted llama.cpp compatibility flag.
        } else if (reject_pro_only_flag(argc, argv, i, a)) {
            // -np 1 accepted for llama.cpp compatibility.
        } else if (!a.empty() && a[0] == '-') {
            throw std::invalid_argument("Unknown flag for serve: " + a);
        } else if (model_spec.empty()) {
            model_spec = a;
        } else {
            throw std::invalid_argument("Unexpected extra argument for serve: " + a);
        }
    }

    resolve_and_apply_cli_storage(cfg, opts, storage_flags);

    const std::string model_path = resolve_or_autopull_model(model_spec);
    GgufModel model;
    model.load(model_path);

    const std::string model_id = !model_alias.empty()
        ? model_alias
        : (!model_spec.empty()
               ? model_spec
               : std::filesystem::path(model_path).filename().string());

    ServeEngine engine(model, opts);
    const bool loopback = host == "127.0.0.1" || host == "::1" || host == "localhost";
    if (api_key.empty() && !loopback) {
        std::fprintf(stderr, "WARNING: serving on %s without an API key; anyone on the network can use this server. "
                             "Set --api-key or OFFRAM_API_KEY.\n", host.c_str());
    }
    if (cors_origin == "*") {
        std::fprintf(stderr, "WARNING: --cors-origin '*' lets any web page call this server.\n");
    }
    OfframHttpServer server(engine, model_id, host, port, cors_origin, api_key);
    if (!server.start()) {
        std::fprintf(stderr, "Failed to bind HTTP server on %s:%u\n", host.c_str(), static_cast<unsigned>(port));
        return 1;
    }

    g_serve_stop = 0;
    std::signal(SIGINT, handle_serve_signal);
    std::signal(SIGTERM, handle_serve_signal);

    const SessionStats st = engine.health_stats();
    const uint16_t actual_port = server.bound_port();
    std::printf("%s\n", version_line().c_str());
    std::printf("Model       : %s (%s)\n", model_id.c_str(), model_path.c_str());
    if (!st.compute_backend_name.empty()) {
        std::printf("Compute     : %s\n", st.compute_backend_name.c_str());
    }
    std::printf("Backend     : %s (%s, concurrency=%d)\n",
                st.io_backend_name.c_str(), st.cache_mode.c_str(),
                st.max_parallel_slots > 0 ? st.max_parallel_slots : kMaxServerConcurrency);
    std::printf("Endpoints   :\n");
    std::printf("  POST http://%s:%u/v1/chat/completions\n", host.c_str(), static_cast<unsigned>(actual_port));
    std::printf("  POST http://%s:%u/v1/messages\n", host.c_str(), static_cast<unsigned>(actual_port));
    std::printf("  GET  http://%s:%u/v1/models\n", host.c_str(), static_cast<unsigned>(actual_port));
    std::printf("  GET  http://%s:%u/health\n", host.c_str(), static_cast<unsigned>(actual_port));
    std::printf("Press Ctrl+C to stop.\n");
    std::fflush(stdout);

    while (g_serve_stop == 0 && server.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::printf("\nShutting down server...\n");
    server.stop();
    return 0;
}

void print_storage_help() {
    std::printf(
        "Usage: offram storage [subcommand] [flags]\n\n"
        "Subcommands:\n"
        "  status                             Show active storage config, quota, cache files, and targets (default)\n"
        "  setup                              Run interactive storage setup wizard\n"
        "  set [flags]                        Update storage config non-interactively:\n"
        "    --dir <path>                     SSD cache directory\n"
        "    --ram | --in-memory              Use RAM-only KV cache (mem://)\n"
        "    --allow-internal-ssd             Allow macOS internal SSD spill writes\n"
        "    --max-gb <F>                     Maximum SSD cache quota in GiB (0 = auto)\n"
        "    --min-free-gb <F>                Minimum free disk reserve in GiB\n"
        "  clean                              Remove orphan .offram files left by dead processes\n\n"
        "Flags:\n"
        "  -h, --help                         Show this help message\n");
}

struct CacheDirFileStats {
    size_t active_files = 0;
    uint64_t active_bytes = 0;
    size_t orphan_files = 0;
    uint64_t orphan_bytes = 0;
};

CacheDirFileStats inspect_cache_dir_files(const std::filesystem::path& dir) {
    CacheDirFileStats st{};
    if (dir.empty()) {
        return st;
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec ||
        !std::filesystem::is_directory(dir, ec) || ec) {
        return st;
    }
    std::filesystem::directory_iterator it(
        dir, std::filesystem::directory_options::skip_permission_denied, ec);
    if (ec) {
        return st;
    }
    for (const auto& entry : it) {
        std::error_code entry_ec;
        if (entry.is_symlink(entry_ec) || entry_ec ||
            !entry.is_regular_file(entry_ec) || entry_ec) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() < 7 || fname.compare(fname.size() - 7, 7, ".offram") != 0) {
            continue;
        }
        uint64_t file_bytes = std::filesystem::file_size(entry.path(), entry_ec);
        if (entry_ec) {
            file_bytes = 0;
        }
        uint64_t pid = 0;
        if (detail::parse_orphan_spill_pid(fname, pid) && !detail::is_pid_alive(pid)) {
            ++st.orphan_files;
            st.orphan_bytes += file_bytes;
        } else {
            ++st.active_files;
            st.active_bytes += file_bytes;
        }
    }
    return st;
}

bool same_directory_path(const std::filesystem::path& a, const std::filesystem::path& b) {
    std::error_code ec1;
    std::error_code ec2;
    if (std::filesystem::exists(a, ec1) && !ec1 &&
        std::filesystem::exists(b, ec2) && !ec2) {
        std::error_code eq_ec;
        if (std::filesystem::equivalent(a, b, eq_ec) && !eq_ec) {
            return true;
        }
    }
    return a.lexically_normal() == b.lexically_normal();
}

int cmd_storage(int argc, char** argv) {
    std::string sub = "status";
    int sub_idx = 2;
    if (argc >= 3) {
        const std::string first = argv[2];
        if (first == "-h" || first == "--help") {
            print_storage_help();
            return 0;
        }
        sub = first;
        sub_idx = 3;
    }

    if (sub == "status") {
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                print_storage_help();
                return 0;
            }
            throw std::invalid_argument("Unknown argument for storage status: " + a);
        }

        const OfframConfig cfg = load_and_apply_global_config();
        const std::string cfg_path = offram_config_path();
        const char* env_cache = std::getenv("OFFRAM_CACHE_DIR");
        const bool has_cache_env = (env_cache != nullptr && env_cache[0] != '\0');

        const bool has_cfg_ssd_dir = (cfg.storage_mode != "ram" && !cfg.ssd_dir.empty());
        bool effective_ram = (cfg.storage_mode == "ram" && !has_cache_env);
        std::string effective_dir = has_cfg_ssd_dir ? cfg.ssd_dir : default_cache_dir();
#ifdef __APPLE__
        if (!effective_ram && !has_cfg_ssd_dir && !cfg.allow_internal_ssd &&
            !get_allow_macos_internal_ssd() && !is_external_or_non_macos_volume(effective_dir)) {
            effective_ram = true;
        }
#endif
        const std::string effective_mode = effective_ram
            ? "ram (in-memory)"
            : (cfg.storage_mode == "auto" ? "ssd (auto)" : cfg.storage_mode);

        std::printf("Config File   : %s (%s)\n",
                    cfg_path.c_str(),
                    cfg.loaded_from_disk ? "exists" : "not yet created - using defaults");
        std::printf("Storage Mode  : %s (configured=%s, allow_internal_ssd=%s)\n",
                    effective_mode.c_str(),
                    cfg.storage_mode.c_str(),
                    cfg.allow_internal_ssd ? "true" : "false");
        std::printf("Cache Dir     : %s\n", effective_ram ? "mem://" : effective_dir.c_str());

        if (!effective_ram) {
            std::filesystem::space_info space{};
            if (probe_volume_space(effective_dir, space)) {
                std::printf("Volume Space  : %s free / %s total\n",
                            format_bytes(static_cast<uint64_t>(space.available)).c_str(),
                            format_bytes(static_cast<uint64_t>(space.capacity)).c_str());
            } else {
                std::printf("Volume Space  : unavailable\n");
            }
            const uint64_t eff_quota =
                compute_effective_ssd_quota_bytes(effective_dir, cfg.max_ssd_gb, cfg.min_free_gb);
            if (cfg.max_ssd_gb > 0.0) {
                std::printf("SSD Quota     : %s effective (max_ssd_gb=%s, min_free_gb=%s)\n",
                            format_bytes(eff_quota).c_str(),
                            detail::format_config_double(cfg.max_ssd_gb).c_str(),
                            detail::format_config_double(cfg.min_free_gb).c_str());
            } else {
                std::printf("SSD Quota     : %s effective (auto, min_free_gb=%s)\n",
                            format_bytes(eff_quota).c_str(),
                            detail::format_config_double(cfg.min_free_gb).c_str());
            }
            const CacheDirFileStats fstats = inspect_cache_dir_files(effective_dir);
            std::printf("Cache Files   : %zu active (%s), %zu orphan (%s)\n",
                        fstats.active_files, format_bytes(fstats.active_bytes).c_str(),
                        fstats.orphan_files, format_bytes(fstats.orphan_bytes).c_str());
        }

        const std::vector<StorageTarget> targets = discover_storage_targets(cfg.min_free_gb);
        std::printf("\nDiscovered Storage Targets:\n");
        for (size_t i = 0; i < targets.size(); ++i) {
            const StorageTarget& t = targets[i];
            std::printf("  [%zu] %-12s %-22s ",
                        i + 1, t.mode.c_str(), t.label.c_str());
            if (t.mode == "ram") {
                std::printf("%-28s %s", "in-memory", t.dir.c_str());
            } else if (t.capacity_bytes > 0) {
                const std::string sp_str =
                    format_bytes(t.free_bytes) + " / " + format_bytes(t.capacity_bytes);
                std::printf("%-28s %s (default quota: %s GB)",
                            sp_str.c_str(),
                            t.dir.c_str(),
                            detail::format_config_double(t.default_quota_gb).c_str());
            } else {
                std::printf("%-28s %s", "unavailable", t.dir.c_str());
            }
            if (t.recommended) {
                std::printf(" [recommended]");
            }
            std::printf("\n");
            if (!t.note.empty()) {
                std::printf("      %s\n", t.note.c_str());
            }
        }
        return 0;
    }

    if (sub == "setup") {
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                std::printf("Usage: offram storage setup\n");
                return 0;
            }
            throw std::invalid_argument("Unknown argument for storage setup: " + a);
        }
        OfframConfig cfg = load_and_apply_global_config();
        run_interactive_storage_wizard(cfg);
        return 0;
    }

    if (sub == "set") {
        bool has_dir = false;
        std::string dir_val;
        bool want_ram = false;
        bool want_allow_internal = false;
        bool has_max_gb = false;
        double max_gb_val = 0.0;
        bool has_min_free_gb = false;
        double min_free_gb_val = 0.0;

        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                print_storage_help();
                return 0;
            } else if (a == "--dir") {
                dir_val = require_arg(argc, argv, i, a);
                has_dir = true;
            } else if (a == "--ram" || a == "--in-memory") {
                want_ram = true;
            } else if (a == "--allow-internal-ssd") {
                want_allow_internal = true;
            } else if (a == "--max-gb") {
                max_gb_val = parse_double_arg(require_arg(argc, argv, i, a), a);
                if (!(max_gb_val >= 0.0)) {
                    throw std::invalid_argument("Invalid --max-gb: must be >= 0");
                }
                has_max_gb = true;
            } else if (a == "--min-free-gb") {
                min_free_gb_val = parse_double_arg(require_arg(argc, argv, i, a), a);
                if (!(min_free_gb_val >= 0.0)) {
                    throw std::invalid_argument("Invalid --min-free-gb: must be >= 0");
                }
                has_min_free_gb = true;
            } else {
                throw std::invalid_argument("Unknown flag for storage set: " + a);
            }
        }

        if (!has_dir && !want_ram && !want_allow_internal && !has_max_gb && !has_min_free_gb) {
            throw std::invalid_argument(
                "No storage options specified. Use --dir, --ram, --allow-internal-ssd, --max-gb, or --min-free-gb.");
        }
        if (want_ram && has_dir) {
            throw std::invalid_argument("Cannot combine --ram/--in-memory with --dir");
        }
        if (has_dir && dir_val.empty()) {
            throw std::invalid_argument("--dir path cannot be empty");
        }

        const OfframConfig cfg = load_and_apply_global_config();
        OfframConfig next = cfg;
        if (want_allow_internal) {
            next.allow_internal_ssd = true;
        }
        if (want_ram) {
            next.storage_mode = "ram";
            next.ssd_dir.clear();
            next.allow_internal_ssd = false;
            next.max_ssd_gb = 0.0;
        } else if (has_dir) {
#ifdef __APPLE__
            if (is_external_or_non_macos_volume(dir_val)) {
                next.storage_mode = "external_ssd";
                next.ssd_dir = dir_val;
            } else {
                if (!next.allow_internal_ssd) {
                    throw std::runtime_error(
                        "Refusing to set macOS internal SSD directory '" + dir_val +
                        "' without --allow-internal-ssd (protects soldered NAND from wear).");
                }
                next.storage_mode = "internal_ssd";
                next.ssd_dir = dir_val;
            }
#else
            next.storage_mode = "ssd";
            next.ssd_dir = dir_val;
#endif
        } else if (want_allow_internal && next.storage_mode == "auto" && next.ssd_dir.empty()) {
#ifdef __APPLE__
            next.storage_mode = "internal_ssd";
#endif
        }

        if (has_max_gb) {
            next.max_ssd_gb = max_gb_val;
        }
        if (has_min_free_gb) {
            next.min_free_gb = min_free_gb_val;
        }

        save_offram_config(next);
        std::printf("Saved storage config to %s\n", offram_config_path().c_str());
        std::printf("  storage_mode       = %s\n", next.storage_mode.c_str());
        std::printf("  ssd_dir            = %s\n", next.ssd_dir.empty() ? "(default)" : next.ssd_dir.c_str());
        std::printf("  allow_internal_ssd = %s\n", next.allow_internal_ssd ? "true" : "false");
        std::printf("  max_ssd_gb         = %s\n", detail::format_config_double(next.max_ssd_gb).c_str());
        std::printf("  min_free_gb        = %s\n", detail::format_config_double(next.min_free_gb).c_str());
        return 0;
    }

    if (sub == "clean") {
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                std::printf("Usage: offram storage clean\n");
                return 0;
            }
            throw std::invalid_argument("Unknown argument for storage clean: " + a);
        }

        const OfframConfig cfg = load_and_apply_global_config();
        const std::filesystem::path def_dir(default_cache_dir());
        std::vector<std::filesystem::path> dirs;
        dirs.push_back(def_dir);
        if (!cfg.ssd_dir.empty()) {
            const std::filesystem::path cfg_dir(cfg.ssd_dir);
            if (!same_directory_path(cfg_dir, def_dir)) {
                dirs.push_back(cfg_dir);
            }
        }

        OrphanSweepStats total_orphans{};
        for (const auto& d : dirs) {
            const OrphanSweepStats s = sweep_orphan_spill_files(d);
            total_orphans.files_removed += s.files_removed;
            total_orphans.bytes_freed += s.bytes_freed;
        }

        std::printf("Cleaned %zu orphan cache file(s), freed %s.\n",
                    total_orphans.files_removed, format_bytes(total_orphans.bytes_freed).c_str());
        return 0;
    }

    throw std::invalid_argument("Unknown storage subcommand: " + sub);
}

void print_config_help() {
    std::printf(
        "Usage: offram config [subcommand] [args]\n\n"
        "Subcommands:\n"
        "  show [--json]                      Show config path and all settings (default)\n"
        "  path                               Print config file path\n"
        "  get <key>                          Print value for a config key\n"
        "  set <key> <value> [<k2> <v2> ...]  Update one or more config keys and save\n"
        "  reset                              Remove config file and restore defaults\n\n"
        "Flags:\n"
        "  -h, --help                         Show this help message\n");
}

int cmd_config(int argc, char** argv) {
    std::string sub = "show";
    int sub_idx = 2;
    if (argc >= 3) {
        const std::string first = argv[2];
        if (first == "-h" || first == "--help") {
            print_config_help();
            return 0;
        }
        if (first == "--json") {
            sub = "show";
            sub_idx = 2;
        } else {
            sub = first;
            sub_idx = 3;
        }
    }

    if (sub == "show") {
        bool as_json = false;
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                print_config_help();
                return 0;
            } else if (a == "--json") {
                as_json = true;
            } else {
                throw std::invalid_argument("Unknown argument for config show: " + a);
            }
        }
        const OfframConfig cfg = load_and_apply_global_config();
        if (as_json) {
            std::printf("%s", serialize_offram_config_json(cfg).c_str());
            return 0;
        }
        std::printf("Config File : %s (%s)\n",
                    offram_config_path().c_str(),
                    cfg.loaded_from_disk ? "exists" : "not yet created - using defaults");
        for (const std::string& key : list_config_keys()) {
            std::printf("  %-20s = %s\n", key.c_str(), get_config_key(cfg, key).c_str());
        }
        return 0;
    }

    if (sub == "path") {
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                std::printf("Usage: offram config path\n");
                return 0;
            }
            throw std::invalid_argument("Unexpected argument for config path: " + a);
        }
        std::printf("%s\n", offram_config_path().c_str());
        return 0;
    }

    if (sub == "get") {
        std::string key;
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                std::printf("Usage: offram config get <key>\n");
                return 0;
            }
            if (key.empty()) {
                key = a;
            } else {
                throw std::invalid_argument("Unexpected extra argument for config get: " + a);
            }
        }
        if (key.empty()) {
            throw std::invalid_argument("Usage: offram config get <key>");
        }
        const OfframConfig cfg = load_and_apply_global_config();
        std::printf("%s\n", get_config_key(cfg, key).c_str());
        return 0;
    }

    if (sub == "set") {
        std::vector<std::string> args;
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                std::printf("Usage: offram config set <key> <value> [<key2> <value2> ...]\n");
                return 0;
            }
            args.push_back(a);
        }
        if (args.empty() || (args.size() % 2) != 0) {
            throw std::invalid_argument("Usage: offram config set <key> <value> [<key2> <value2> ...]");
        }

        const OfframConfig cfg = load_and_apply_global_config();
        OfframConfig next = cfg;
        for (size_t i = 0; i < args.size(); i += 2) {
            set_config_key(next, args[i], args[i + 1]);
        }

#ifdef __APPLE__
        if (next.storage_mode != "ram" &&
            !next.ssd_dir.empty() &&
            !next.allow_internal_ssd &&
            !is_external_or_non_macos_volume(next.ssd_dir)) {
            throw std::runtime_error(
                "Refusing to set ssd_dir='" + next.ssd_dir +
                "' on macOS internal SSD while allow_internal_ssd is false. "
                "Set allow_internal_ssd true in the same command or choose an external /Volumes path.");
        }
        if (next.storage_mode == "internal_ssd" && !next.allow_internal_ssd) {
            throw std::runtime_error(
                "Refusing to set storage_mode='internal_ssd' while allow_internal_ssd is false. "
                "Set allow_internal_ssd true in the same command.");
        }
#endif

        save_offram_config(next);
        std::printf("Saved config to %s:\n", offram_config_path().c_str());
        for (size_t i = 0; i < args.size(); i += 2) {
            std::printf("  %s = %s\n", args[i].c_str(), get_config_key(next, args[i]).c_str());
        }
        return 0;
    }

    if (sub == "reset") {
        for (int i = sub_idx; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                std::printf("Usage: offram config reset\n");
                return 0;
            }
            throw std::invalid_argument("Unexpected argument for config reset: " + a);
        }
        const std::string path = offram_config_path();
        std::error_code ec;
        const bool removed = std::filesystem::remove(path, ec);
        if (ec) {
            throw std::runtime_error("Failed to remove config file '" + path + "': " + ec.message());
        }
        if (removed) {
            std::printf("Removed config file: %s (defaults restored).\n", path.c_str());
        } else {
            std::printf("No config file at %s (already using defaults).\n", path.c_str());
        }
        return 0;
    }

    throw std::invalid_argument("Unknown config subcommand: " + sub);
}

int cmd_doctor(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("Usage: offram doctor\n");
            return 0;
        }
        throw std::invalid_argument("Unknown argument for doctor: " + a);
    }

    const OfframConfig cfg = load_and_apply_global_config();

#if defined(_WIN32)
    const char* os_name = "Windows";
    const char* disk_backend = "Windows IoRing / Overlapped + FILE_FLAG_NO_BUFFERING";
#elif defined(__APPLE__)
    const char* os_name = "macOS";
    const char* disk_backend = "macOS F_NOCACHE + POSIX pread";
#elif defined(__linux__)
    const char* os_name = "Linux";
    const char* disk_backend = "Linux io_uring + O_DIRECT (POSIX pread fallback)";
#else
    const char* os_name = "POSIX";
    const char* disk_backend = "POSIX pread";
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
    const char* cpu_arch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    const char* cpu_arch = "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
    const char* cpu_arch = "x86";
#else
    const char* cpu_arch = "unknown";
#endif

#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
    const char* simd_name = "ARM NEON";
#elif defined(__AVX2__)
    const char* simd_name = "AVX2 + FMA";
#else
    const char* simd_name = "Scalar";
#endif

    std::string os_detail = os_name;
#ifndef _WIN32
    struct utsname uts{};
    if (::uname(&uts) == 0) {
        os_detail += " (" + std::string(uts.sysname) + " " + uts.release + ")";
    }
#endif

    std::string gpu_name = "Unavailable";
    try {
        auto gpu = GpuDecodeWorkload::create(4ULL * 1024 * 1024);
        if (gpu) {
            gpu_name = gpu->device_name();
        }
    } catch (const std::exception& ex) {
        gpu_name = std::string("Unavailable (") + ex.what() + ")";
    }

    std::string mem_io_name = "Unavailable";
    try {
        auto io_mem = KvIoEngine::create("mem://", 1);
        if (io_mem) {
            mem_io_name = io_mem->backend_name();
        }
    } catch (const std::exception& ex) {
        mem_io_name = std::string("Error (") + ex.what() + ")";
    }

    const char* env_offram_disable = std::getenv("OFFRAM_DISABLE_IO_URING");
    const char* env_bvkv_disable = std::getenv("BVKV_DISABLE_IO_URING");
    const bool uring_disabled = get_force_posix_pread_fallback();

#ifdef _WIN32
    const std::string curl_path = find_executable_in_path("curl.exe");
#else
    const std::string curl_path = find_executable_in_path("curl");
#endif

    const std::vector<GgufSummary> models = list_local_models();

    const std::string cfg_path = offram_config_path();
    const char* env_cache = std::getenv("OFFRAM_CACHE_DIR");
    const bool has_cache_env = (env_cache != nullptr && env_cache[0] != '\0');
    const bool effective_ram = (cfg.storage_mode == "ram" && !has_cache_env);
    const bool has_cfg_ssd_dir = (cfg.storage_mode != "ram" && !cfg.ssd_dir.empty());
    const std::string effective_ssd_dir = has_cfg_ssd_dir ? cfg.ssd_dir : default_cache_dir();

    std::string ssd_quota_desc;
    if (effective_ram) {
        ssd_quota_desc = "mem:// (in-memory only)";
    } else if (cfg.storage_mode == "external_ssd" && !is_external_or_non_macos_volume(effective_ssd_dir)) {
        ssd_quota_desc = effective_ssd_dir + " (configured external volume is not currently mounted)";
    } else {
#ifdef __APPLE__
        if (!has_cfg_ssd_dir && !cfg.allow_internal_ssd && !get_allow_macos_internal_ssd() &&
            !is_external_or_non_macos_volume(effective_ssd_dir)) {
            ssd_quota_desc = "mem:// (internal SSD protected; default_cache_dir=" + effective_ssd_dir + ")";
        } else
#endif
        {
            const uint64_t eff_quota =
                compute_effective_ssd_quota_bytes(effective_ssd_dir, cfg.max_ssd_gb, cfg.min_free_gb);
            ssd_quota_desc = effective_ssd_dir + " (effective quota: " + format_bytes(eff_quota) +
                             ", max_ssd_gb=" + detail::format_config_double(cfg.max_ssd_gb) +
                             ", min_free_gb=" + detail::format_config_double(cfg.min_free_gb) + ")";
        }
    }

    const uint64_t tbw_bytes = cfg.max_session_tbw_bytes();
    const std::string tbw_desc = (tbw_bytes == 0)
        ? std::string("unlimited (0 GiB)")
        : (format_bytes(tbw_bytes) + " (" + detail::format_config_double(cfg.max_session_tbw_gb) + " GiB)");

    std::printf("%s\n", version_line().c_str());
    std::printf("Edition       : %s (concurrency=%d)\n", kEditionName, kMaxServerConcurrency);
    std::printf("OS / Arch     : %s | %s\n", os_detail.c_str(), cpu_arch);
    std::printf("SIMD          : %s\n", simd_name);
    std::string metal_dev;
    if (MetalLlmBackend::is_hardware_available(&metal_dev)) {
        std::printf("GPU / Compute : %s (Metal Unified Memory) (Metal GPU LLM offload active by default; pass -ngl 0 for CPU %s)\n",
                    metal_dev.c_str(), simd_name);
    } else if (gpu_name.find("Metal") != std::string::npos) {
        std::printf("GPU / Compute : %s (LLM inference runs on CPU %s)\n",
                    gpu_name.c_str(), simd_name);
    } else {
        std::printf("GPU / Compute : %s (LLM inference runs on CPU %s)\n",
                    gpu_name.c_str(), simd_name);
    }
    std::printf("I/O Memory    : %s\n", mem_io_name.c_str());
    std::printf("I/O Disk      : %s\n", disk_backend);
    std::printf("io_uring Flag : force_pread=%s (OFFRAM_DISABLE_IO_URING=%s, BVKV_DISABLE_IO_URING=%s)\n",
                uring_disabled ? "true" : "false",
                (env_offram_disable && env_offram_disable[0] != '\0') ? env_offram_disable : "unset",
                (env_bvkv_disable && env_bvkv_disable[0] != '\0') ? env_bvkv_disable : "unset");
    std::printf("Config File   : %s (%s)\n",
                cfg_path.c_str(),
                cfg.loaded_from_disk ? "exists" : "not yet created");
    std::printf("Storage Mode  : %s (allow_internal_ssd=%s)\n",
                cfg.storage_mode.c_str(),
                cfg.allow_internal_ssd ? "true" : "false");
    std::printf("SSD Cache / Quota : %s\n", ssd_quota_desc.c_str());
    std::printf("Session TBW   : %s\n", tbw_desc.c_str());
    std::printf("Cache Dir     : %s\n", default_cache_dir().c_str());
    std::printf("macOS SSD Fuse: %s\n",
                (get_allow_macos_internal_ssd() || cfg.allow_internal_ssd)
                    ? "disabled (internal SSD opt-in active)"
                    : "active (internal SSD protected; use --in-memory or external /Volumes)");
    std::printf("curl          : %s\n", curl_path.empty() ? "not found in PATH" : curl_path.c_str());
    std::printf("Local Models  : %zu discovered (models dir: %s)\n",
                models.size(), default_models_dir().c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_main_help();
            return 0;
        }

        const std::string cmd = argv[1];
        if (cmd == "-h" || cmd == "--help" || cmd == "help") {
            print_main_help();
            return 0;
        }
        if (cmd == "-v" || cmd == "--version" || cmd == "version") {
            std::printf("%s\n", version_line().c_str());
            return 0;
        }
        if (!cmd.empty() && cmd[0] == '-') {
            return cmd_run_args(1, argc, argv);
        }
        if (cmd == "pull") {
            return cmd_pull(argc, argv);
        }
        if (cmd == "list" || cmd == "ls") {
            return cmd_list(argc, argv);
        }
        if (cmd == "rm" || cmd == "remove" || cmd == "delete") {
            return cmd_rm(argc, argv);
        }
        if (cmd == "show") {
            return cmd_show(argc, argv);
        }
        if (cmd == "ps") {
            return cmd_ps(argc, argv);
        }
        if (cmd == "run") {
            return cmd_run_args(2, argc, argv);
        }
        if (cmd == "serve" || cmd == "server" || cmd == "start") {
            return cmd_serve(argc, argv);
        }
        if (cmd == "storage") {
            return cmd_storage(argc, argv);
        }
        if (cmd == "config") {
            return cmd_config(argc, argv);
        }
        if (cmd == "doctor") {
            return cmd_doctor(argc, argv);
        }

        std::fprintf(stderr, "Unknown command: %s\nRun 'offram --help' for usage.\n", cmd.c_str());
        return 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error: %s\n", ex.what());
        return 1;
    }
}
