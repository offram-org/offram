#include "io_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <sys/mount.h>
#include <sys/param.h>
#endif

namespace offram {

namespace {

std::atomic<uint64_t> g_session_bytes_written{0};
std::atomic<uint64_t> g_session_write_limit_bytes{MAX_SESSION_WRITE_BYTES};
std::atomic<bool> g_session_write_abort_on_exceed{true};
std::atomic<bool> g_allow_macos_internal_ssd{false};
std::atomic<bool> g_force_posix_pread_fallback{false};

#ifdef __APPLE__
struct MacosVolumeCheck {
    bool statfs_ok = false;
    bool is_external_volume = false;
    bool is_read_only = false;
    std::string mnt;
    std::string mnt_from;
    std::string data_container;
};

// Extract BSD disk container prefix (e.g. "/dev/disk3s5" -> "/dev/disk3") to catch any APFS volume on internal SSD
std::string extract_bsd_disk_container(const char* dev) {
    std::string d(dev ? dev : "");
    if (d.rfind("/dev/disk", 0) == 0) {
        size_t pos = 9;
        while (pos < d.size() && d[pos] >= '0' && d[pos] <= '9') ++pos;
        return d.substr(0, pos);
    }
    return d;
}

MacosVolumeCheck inspect_macos_volume(const std::string& path) {
    MacosVolumeCheck res;
    std::error_code ec;
    std::filesystem::path abs_p = std::filesystem::weakly_canonical(std::filesystem::absolute(path, ec), ec);
    std::filesystem::path probe = abs_p;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        auto parent = probe.parent_path();
        if (parent == probe) break;
        probe = std::move(parent);
    }
    if (probe.empty()) probe = "/";

    struct statfs sfs{};
    struct statfs root_sfs{};
    struct statfs data_sfs{};
    if (::statfs(probe.c_str(), &sfs) != 0 || ::statfs("/", &root_sfs) != 0) {
        return res;
    }
    res.statfs_ok = true;
    const bool has_data_sfs = (::statfs("/System/Volumes/Data", &data_sfs) == 0);

    res.mnt = sfs.f_mntonname;
    res.mnt_from = sfs.f_mntfromname;
    std::string dev_c = extract_bsd_disk_container(sfs.f_mntfromname);
    std::string root_c = extract_bsd_disk_container(root_sfs.f_mntfromname);
    res.data_container = has_data_sfs ? extract_bsd_disk_container(data_sfs.f_mntfromname) : root_c;
    std::string resolved = abs_p.string();

    const bool same_as_internal_disk = (!dev_c.empty() && (dev_c == root_c || dev_c == res.data_container));
    res.is_external_volume = (res.mnt.rfind("/Volumes/", 0) == 0) &&
                             (resolved.rfind("/Volumes/", 0) == 0) &&
                             !same_as_internal_disk &&
                             ((sfs.f_flags & MNT_ROOTFS) == 0);
    res.is_read_only = ((sfs.f_flags & MNT_RDONLY) != 0);
    return res;
}
#endif

class InMemoryIoEngine final : public KvIoEngine {
public:
    explicit InMemoryIoEngine(size_t total_bytes)
        : total_pages_(std::max<size_t>(1024, total_bytes / KV_PAGE_SIZE)) {
        pool_ = static_cast<uint8_t*>(alloc_aligned_pages(total_pages_ * KV_PAGE_SIZE));
        auto* words = reinterpret_cast<uint64_t*>(pool_);
        uint64_t rng = 0xD1B54A32D192ED03ULL;
        for (size_t p = 0; p < total_pages_; ++p) {
            uint64_t* pw = words + p * (KV_PAGE_SIZE / sizeof(uint64_t));
            pw[0] = KV_MAGIC_BASE ^ p;
            for (size_t w = 1; w < KV_PAGE_SIZE / sizeof(uint64_t); ++w) {
                pw[w] = splitmix64(rng);
            }
        }
    }

    ~InMemoryIoEngine() override {
        free_aligned_pages(pool_);
    }

    void submit_batch_async(const uint64_t* page_indices, size_t count, void* aligned_dst) override {
        submit_ns_ = now_ns();
        auto* dst = static_cast<uint8_t*>(aligned_dst);
        for (size_t i = 0; i < count; ++i) {
            uint64_t idx = page_indices[i] % total_pages_;
            std::memcpy(dst + i * KV_PAGE_SIZE, pool_ + idx * KV_PAGE_SIZE, KV_PAGE_SIZE);
        }
        last_count_ = count;
        finish_ns_ = now_ns();
    }

    BatchIoResult wait_batch() override {
        return BatchIoResult{
            static_cast<double>(finish_ns_ - submit_ns_) / 1000.0,
            finish_ns_,
            last_count_ * KV_PAGE_SIZE,
        };
    }

    std::string backend_name() const override {
        return "In-Memory RAM Pool (0 disk I/O, macOS control-host safe mode)";
    }

private:
    size_t total_pages_ = 0;
    uint8_t* pool_ = nullptr;
    uint64_t submit_ns_ = 0;
    uint64_t finish_ns_ = 0;
    size_t last_count_ = 0;
};

} // namespace

uint64_t now_ns() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

LatencyStats compute_stats(std::vector<double> s) {
    LatencyStats out{};
    if (s.empty()) return out;
    std::sort(s.begin(), s.end());
    auto pct = [&](double p) -> double {
        double idx = p * static_cast<double>(s.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
        double frac = idx - static_cast<double>(lo);
        return s[lo] * (1.0 - frac) + s[hi] * frac;
    };
    out.min_us = s.front();
    out.p50_us = pct(0.50);
    out.p95_us = pct(0.95);
    out.p99_us = pct(0.99);
    out.max_us = s.back();
    double sum = std::accumulate(s.begin(), s.end(), 0.0);
    out.mean_us = sum / static_cast<double>(s.size());
    return out;
}

void* alloc_aligned_pages(size_t byte_size) {
    if (byte_size > std::numeric_limits<size_t>::max() - (HOST_BUF_ALIGN - 1)) {
        throw std::bad_alloc();
    }
    const size_t effective = (byte_size == 0) ? HOST_BUF_ALIGN : byte_size;
    size_t rounded = ((effective + HOST_BUF_ALIGN - 1) / HOST_BUF_ALIGN) * HOST_BUF_ALIGN;
#ifdef _WIN32
    void* ptr = VirtualAlloc(nullptr, rounded, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!ptr) throw std::bad_alloc();
    return ptr;
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, HOST_BUF_ALIGN, rounded) != 0 || !ptr) {
        throw std::bad_alloc();
    }
    return ptr;
#endif
}

void free_aligned_pages(void* ptr) {
    if (!ptr) return;
#ifdef _WIN32
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    std::free(ptr);
#endif
}

void set_session_write_limit_bytes(uint64_t max_bytes, bool abort_on_exceed) {
    g_session_write_limit_bytes.store(max_bytes, std::memory_order_release);
    g_session_write_abort_on_exceed.store(abort_on_exceed, std::memory_order_release);
}

uint64_t get_session_write_limit_bytes() {
    return g_session_write_limit_bytes.load(std::memory_order_acquire);
}

bool get_session_write_abort_on_exceed() {
    return g_session_write_abort_on_exceed.load(std::memory_order_acquire);
}

void reset_session_written_bytes() {
    g_session_bytes_written.store(0, std::memory_order_seq_cst);
}

void charge_session_write_bytes(size_t bytes_to_write) {
    const uint64_t add = static_cast<uint64_t>(bytes_to_write);
    const uint64_t limit = g_session_write_limit_bytes.load(std::memory_order_acquire);
    const bool abort_on_exceed = g_session_write_abort_on_exceed.load(std::memory_order_acquire);
    uint64_t prev = g_session_bytes_written.load(std::memory_order_seq_cst);
    while (true) {
        if (limit == 0) {
            const uint64_t next = (add <= std::numeric_limits<uint64_t>::max() - prev)
                                      ? (prev + add)
                                      : std::numeric_limits<uint64_t>::max();
            if (g_session_bytes_written.compare_exchange_weak(
                    prev, next, std::memory_order_seq_cst, std::memory_order_seq_cst)) {
                break;
            }
            continue;
        }
        if (add > limit || prev > limit - add) {
            const uint64_t attempted = (add <= std::numeric_limits<uint64_t>::max() - prev)
                                           ? (prev + add)
                                           : std::numeric_limits<uint64_t>::max();
            if (abort_on_exceed) {
                std::fprintf(stderr,
                             "\n[FATAL TBW FUSE] Attempted session write (%llu B) exceeds MAX_SESSION_WRITE_BYTES (%llu B). Aborting!\n",
                             static_cast<unsigned long long>(attempted),
                             static_cast<unsigned long long>(limit));
                std::fflush(stderr);
                std::abort();
            }
            throw SessionWriteLimitError(
                "Session write limit exceeded (" + std::to_string(attempted) + " B > " +
                std::to_string(limit) +
                " B). Increase max_session_tbw_gb via 'offram config' (or set to 0 for unlimited).");
        }
        if (g_session_bytes_written.compare_exchange_weak(
                prev, prev + add, std::memory_order_seq_cst, std::memory_order_seq_cst)) {
            break;
        }
    }
}

uint64_t get_session_written_bytes() {
    return g_session_bytes_written.load(std::memory_order_seq_cst);
}

void set_allow_macos_internal_ssd(bool allow) {
    g_allow_macos_internal_ssd.store(allow, std::memory_order_release);
}

bool get_allow_macos_internal_ssd() {
    return g_allow_macos_internal_ssd.load(std::memory_order_acquire);
}

void set_force_posix_pread_fallback(bool force) {
    g_force_posix_pread_fallback.store(force, std::memory_order_release);
}

bool get_force_posix_pread_fallback() {
    if (g_force_posix_pread_fallback.load(std::memory_order_acquire)) {
        return true;
    }
#ifdef _WIN32
    char buf[8] = {};
    DWORD n = GetEnvironmentVariableA("OFFRAM_DISABLE_IO_URING", buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 1 && buf[0] == '1') {
        return true;
    }
    n = GetEnvironmentVariableA("BVKV_DISABLE_IO_URING", buf, static_cast<DWORD>(sizeof(buf)));
    return (n == 1 && buf[0] == '1');
#else
    const char* v = std::getenv("OFFRAM_DISABLE_IO_URING");
    if (v != nullptr && std::strcmp(v, "1") == 0) {
        return true;
    }
    const char* legacy = std::getenv("BVKV_DISABLE_IO_URING");
    return (legacy != nullptr && std::strcmp(legacy, "1") == 0);
#endif
}

bool is_in_memory_path(const std::string& path) {
    return path == "mem://" || path == ":memory:";
}

void enforce_platform_path_safety(const std::string& path) {
    if (is_in_memory_path(path) || get_allow_macos_internal_ssd()) return;
#ifdef __APPLE__
    const MacosVolumeCheck info = inspect_macos_volume(path);
    if (!info.statfs_ok) {
        std::fprintf(stderr, "\n[FATAL MAC SAFETY FUSE] statfs failed for '%s'. Aborting to protect internal SSD!\n",
                     path.c_str());
        std::fflush(stderr);
        std::abort();
    }
    if (!info.is_external_volume) {
        std::fprintf(stderr,
                     "\n[FATAL MAC SAFETY FUSE] Refusing disk access on macOS internal SSD!\n"
                     "  Requested path : %s\n"
                     "  Resolved mount : %s (device=%s, internal_container=%s)\n"
                     "  Allowed on Mac : --in-memory (mem://) or external drive under /Volumes/<Drive>/...\n"
                     "  Aborting immediately.\n",
                     path.c_str(), info.mnt.c_str(), info.mnt_from.c_str(), info.data_container.c_str());
        std::fflush(stderr);
        std::abort();
    }
#endif
}

bool is_external_or_non_macos_volume(const std::string& path) {
    if (path.empty() || is_in_memory_path(path)) {
        return false;
    }
#ifdef __APPLE__
    const MacosVolumeCheck info = inspect_macos_volume(path);
    return info.statfs_ok && info.is_external_volume && !info.is_read_only;
#else
    return true;
#endif
}

bool verify_batch_integrity(const void* buf, const uint64_t* page_indices, size_t count) {
    const auto* base = static_cast<const uint8_t*>(buf);
    for (size_t i = 0; i < count; ++i) {
        uint64_t got = 0;
        std::memcpy(&got, base + i * KV_PAGE_SIZE, sizeof(uint64_t));
        uint64_t expected = KV_MAGIC_BASE ^ page_indices[i];
        if (got != expected) {
            return false;
        }
    }
    return true;
}

std::unique_ptr<KvIoEngine> create_in_memory_engine(size_t total_bytes) {
    return std::make_unique<InMemoryIoEngine>(total_bytes);
}

namespace {

class SharedMemoryIoEngine final : public KvIoEngine {
public:
    SharedMemoryIoEngine(const void* shared_pool, size_t total_pages)
        : pool_(static_cast<const uint8_t*>(shared_pool)), total_pages_(total_pages) {
        if (pool_ == nullptr || total_pages_ == 0) {
            throw std::invalid_argument("SharedMemoryIoEngine requires non-null pool and total_pages > 0");
        }
    }

    void submit_batch_async(const uint64_t* page_indices, size_t count, void* aligned_dst) override {
        submit_ns_ = now_ns();
        auto* dst = static_cast<uint8_t*>(aligned_dst);
        for (size_t i = 0; i < count; ++i) {
            if (page_indices[i] >= total_pages_) {
                throw std::out_of_range("SharedMemoryIoEngine page index out of bounds");
            }
            std::memcpy(dst + i * KV_PAGE_SIZE, pool_ + page_indices[i] * KV_PAGE_SIZE, KV_PAGE_SIZE);
        }
        last_count_ = count;
        finish_ns_ = now_ns();
    }

    BatchIoResult wait_batch() override {
        return BatchIoResult{
            static_cast<double>(finish_ns_ - submit_ns_) / 1000.0,
            finish_ns_,
            last_count_ * KV_PAGE_SIZE,
        };
    }

    std::string backend_name() const override {
        return "Shared In-Memory Cold Pool (0 disk I/O)";
    }

private:
    const uint8_t* pool_ = nullptr;
    size_t total_pages_ = 0;
    uint64_t submit_ns_ = 0;
    uint64_t finish_ns_ = 0;
    size_t last_count_ = 0;
};

} // namespace

std::unique_ptr<KvIoEngine> create_shared_memory_engine(const void* shared_pool, size_t total_pages) {
    return std::make_unique<SharedMemoryIoEngine>(shared_pool, total_pages);
}

DirectPageWriter::~DirectPageWriter() {
    close();
}

DirectPageWriter::DirectPageWriter(DirectPageWriter&& other) noexcept
    : path_(std::move(other.path_)), fd_(other.fd_), win_handle_(other.win_handle_) {
    other.fd_ = -1;
    other.win_handle_ = nullptr;
}

DirectPageWriter& DirectPageWriter::operator=(DirectPageWriter&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        win_handle_ = other.win_handle_;
        other.fd_ = -1;
        other.win_handle_ = nullptr;
    }
    return *this;
}

bool DirectPageWriter::is_open() const {
#ifdef _WIN32
    return win_handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
}

void DirectPageWriter::open(const std::string& path) {
    if (is_in_memory_path(path)) {
        throw std::invalid_argument("DirectPageWriter cannot open in-memory path");
    }
    close();
    enforce_platform_path_safety(path);
    std::filesystem::path fp(path);
    if (fp.has_parent_path()) {
        std::filesystem::create_directories(fp.parent_path());
    }

#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("DirectPageWriter failed to open Windows file: " + path);
    }
    win_handle_ = h;
#elif defined(__linux__)
    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_DIRECT, 0644);
    if (fd < 0 && errno == EINVAL) {
        fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    }
    if (fd < 0) {
        throw std::runtime_error("DirectPageWriter failed to open file '" + path + "': " + std::strerror(errno));
    }
    fd_ = fd;
#elif defined(__APPLE__)
    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        throw std::runtime_error("DirectPageWriter failed to open file '" + path + "': " + std::strerror(errno));
    }
    if (::fcntl(fd, F_NOCACHE, 1) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("DirectPageWriter failed to enable F_NOCACHE on '" + path + "': " + std::strerror(err));
    }
    fd_ = fd;
#else
    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        throw std::runtime_error("DirectPageWriter failed to open file '" + path + "': " + std::strerror(errno));
    }
    fd_ = fd;
#endif
    path_ = path;
}

void DirectPageWriter::pwrite_aligned(const void* aligned_buf, size_t byte_len, uint64_t offset) {
    if (!is_open()) {
        throw std::runtime_error("DirectPageWriter::pwrite_aligned called on closed writer");
    }
    if (!aligned_buf) {
        throw std::invalid_argument("DirectPageWriter::pwrite_aligned received null buffer");
    }
    if ((reinterpret_cast<uintptr_t>(aligned_buf) % KV_PAGE_SIZE) != 0 ||
        (byte_len % KV_PAGE_SIZE) != 0 || (offset % KV_PAGE_SIZE) != 0) {
        throw std::invalid_argument("DirectPageWriter::pwrite_aligned requires 4096-byte aligned buffer, size, and offset");
    }
    if (byte_len == 0) {
        return;
    }

    charge_session_write_bytes(byte_len);

    const auto* ptr = static_cast<const uint8_t*>(aligned_buf);
    size_t remaining = byte_len;
    uint64_t cur_off = offset;

#ifdef _WIN32
    constexpr size_t MAX_WIN_CHUNK = 64ULL * 1024ULL * 1024ULL;
    HANDLE h = static_cast<HANDLE>(win_handle_);
    while (remaining > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min(remaining, MAX_WIN_CHUNK));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD written = 0;
        if (!WriteFile(h, ptr, chunk, &written, &ov) || written != chunk) {
            throw std::runtime_error("DirectPageWriter Windows WriteFile failed on '" + path_ + "'");
        }
        ptr += written;
        cur_off += written;
        remaining -= written;
    }
#else
    while (remaining > 0) {
        const ssize_t n = ::pwrite(fd_, ptr, remaining, static_cast<off_t>(cur_off));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("DirectPageWriter pwrite failed on '" + path_ + "': " + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("DirectPageWriter pwrite returned 0 bytes on '" + path_ + "'");
        }
        ptr += n;
        cur_off += static_cast<uint64_t>(n);
        remaining -= static_cast<size_t>(n);
    }
#endif
}

void DirectPageWriter::flush() {
    if (!is_open()) return;
#ifdef _WIN32
    if (!FlushFileBuffers(static_cast<HANDLE>(win_handle_))) {
        throw std::runtime_error("DirectPageWriter FlushFileBuffers failed on '" + path_ + "'");
    }
#else
    while (::fsync(fd_) != 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("DirectPageWriter fsync failed on '" + path_ + "': " + std::strerror(errno));
    }
#endif
}

void DirectPageWriter::close() {
#ifdef _WIN32
    if (win_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(win_handle_));
        win_handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

void DirectPageWriter::close_and_unlink() {
    close();
    if (!path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
        path_.clear();
    }
}

ReadOnlyFileMapping::~ReadOnlyFileMapping() {
    close();
}

ReadOnlyFileMapping::ReadOnlyFileMapping(ReadOnlyFileMapping&& other) noexcept
    : fd_(other.fd_),
      map_ptr_(other.map_ptr_),
      size_(other.size_),
      is_open_(other.is_open_),
      win_file_(other.win_file_),
      win_map_(other.win_map_) {
    other.fd_ = -1;
    other.map_ptr_ = nullptr;
    other.size_ = 0;
    other.is_open_ = false;
    other.win_file_ = nullptr;
    other.win_map_ = nullptr;
}

ReadOnlyFileMapping& ReadOnlyFileMapping::operator=(ReadOnlyFileMapping&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        map_ptr_ = other.map_ptr_;
        size_ = other.size_;
        is_open_ = other.is_open_;
        win_file_ = other.win_file_;
        win_map_ = other.win_map_;
        other.fd_ = -1;
        other.map_ptr_ = nullptr;
        other.size_ = 0;
        other.is_open_ = false;
        other.win_file_ = nullptr;
        other.win_map_ = nullptr;
    }
    return *this;
}

void ReadOnlyFileMapping::open(const std::string& path, bool hint_random, bool drop_os_cache) {
    close();
#ifdef _WIN32
    (void)drop_os_cache;
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING,
                               hint_random ? FILE_FLAG_RANDOM_ACCESS : FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("ReadOnlyFileMapping failed to open Windows file: " + path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart < 0) {
        CloseHandle(hFile);
        throw std::runtime_error("ReadOnlyFileMapping GetFileSizeEx failed: " + path);
    }
    const size_t sz = static_cast<size_t>(li.QuadPart);
    if (sz == 0) {
        win_file_ = hFile;
        map_ptr_ = nullptr;
        size_ = 0;
        is_open_ = true;
        return;
    }
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        throw std::runtime_error("ReadOnlyFileMapping CreateFileMappingA failed: " + path);
    }
    void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("ReadOnlyFileMapping MapViewOfFile failed: " + path);
    }
    win_file_ = hFile;
    win_map_ = hMap;
    map_ptr_ = view;
    size_ = sz;
    is_open_ = true;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("ReadOnlyFileMapping open failed '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("ReadOnlyFileMapping fstat failed '" + path + "': " + std::strerror(err));
    }
    const size_t sz = static_cast<size_t>(st.st_size);
    if (sz == 0) {
        fd_ = fd;
        map_ptr_ = nullptr;
        size_ = 0;
        is_open_ = true;
        return;
    }
    if (drop_os_cache) {
#ifdef __linux__
        (void)::posix_fadvise(fd, 0, static_cast<off_t>(sz), POSIX_FADV_DONTNEED);
#endif
    }
    void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("ReadOnlyFileMapping mmap failed '" + path + "': " + std::strerror(err));
    }
    if (hint_random) {
        (void)::madvise(ptr, sz, MADV_RANDOM);
    }
    fd_ = fd;
    map_ptr_ = ptr;
    size_ = sz;
    is_open_ = true;
#endif
}

void ReadOnlyFileMapping::close() {
#ifdef _WIN32
    if (map_ptr_ != nullptr) {
        UnmapViewOfFile(map_ptr_);
        map_ptr_ = nullptr;
    }
    if (win_map_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(win_map_));
        win_map_ = nullptr;
    }
    if (win_file_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(win_file_));
        win_file_ = nullptr;
    }
#else
    if (map_ptr_ != nullptr && size_ > 0) {
        ::munmap(map_ptr_, size_);
    }
    map_ptr_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
    is_open_ = false;
}

size_t ensure_uncompressible_pool_file(const std::string& path, size_t total_bytes, bool& created_now) {
    if (is_in_memory_path(path)) {
        created_now = false;
        return std::max<size_t>(1024, total_bytes / KV_PAGE_SIZE);
    }
    if (total_bytes == 0 || (total_bytes % KV_PAGE_SIZE) != 0) {
        throw std::invalid_argument("Pool size must be a positive multiple of 4096 bytes");
    }
    const size_t total_pages = total_bytes / KV_PAGE_SIZE;
    created_now = false;

    struct AlignedBufGuard {
        void* ptr = nullptr;
        ~AlignedBufGuard() { free_aligned_pages(ptr); }
    };

#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &fad)) {
        const uint64_t sz = (static_cast<uint64_t>(fad.nFileSizeHigh) << 32) | fad.nFileSizeLow;
        if (sz == static_cast<uint64_t>(total_bytes)) {
            HANDLE h = CreateFileA(path.c_str(), GENERIC_READ,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                struct WinHandleGuard {
                    HANDLE h;
                    ~WinHandleGuard() { CloseHandle(h); }
                } h_guard{h};
                AlignedBufGuard tmp{alloc_aligned_pages(KV_PAGE_SIZE)};
                auto read_exact = [&](uint64_t off) -> bool {
                    LARGE_INTEGER li{};
                    li.QuadPart = static_cast<LONGLONG>(off);
                    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
                    size_t got_total = 0;
                    auto* dst = static_cast<uint8_t*>(tmp.ptr);
                    while (got_total < KV_PAGE_SIZE) {
                        DWORD got = 0;
                        if (!ReadFile(h, dst + got_total, static_cast<DWORD>(KV_PAGE_SIZE - got_total), &got, nullptr) ||
                            got == 0) {
                            return false;
                        }
                        got_total += static_cast<size_t>(got);
                    }
                    return true;
                };
                const uint64_t first_idx = 0;
                const uint64_t last_idx = static_cast<uint64_t>(total_pages - 1);
                const bool ok = read_exact(0) &&
                                verify_batch_integrity(tmp.ptr, &first_idx, 1) &&
                                read_exact(last_idx * KV_PAGE_SIZE) &&
                                verify_batch_integrity(tmp.ptr, &last_idx, 1);
                if (ok) return total_pages;
            }
        }
    }
#else
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && st.st_size >= 0 &&
        static_cast<uint64_t>(st.st_size) == static_cast<uint64_t>(total_bytes)) {
#ifdef __linux__
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0 && errno == EINVAL) {
            fd = ::open(path.c_str(), O_RDONLY);
        }
#else
        int fd = ::open(path.c_str(), O_RDONLY);
#endif
        if (fd >= 0) {
            struct FdGuard {
                int fd;
                ~FdGuard() { ::close(fd); }
            } fd_guard{fd};
#ifdef __APPLE__
            (void)::fcntl(fd, F_NOCACHE, 1);
#endif
            AlignedBufGuard tmp{alloc_aligned_pages(KV_PAGE_SIZE)};
            auto pread_exact = [&](uint64_t off) -> bool {
                size_t got = 0;
                auto* dst = static_cast<uint8_t*>(tmp.ptr);
                while (got < KV_PAGE_SIZE) {
                    const ssize_t n = ::pread(fd, dst + got, KV_PAGE_SIZE - got,
                                              static_cast<off_t>(off + got));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        return false;
                    }
                    if (n == 0) return false;
                    got += static_cast<size_t>(n);
                }
                return true;
            };
            const uint64_t first_idx = 0;
            const uint64_t last_idx = static_cast<uint64_t>(total_pages - 1);
            const bool ok = pread_exact(0) &&
                            verify_batch_integrity(tmp.ptr, &first_idx, 1) &&
                            pread_exact(last_idx * KV_PAGE_SIZE) &&
                            verify_batch_integrity(tmp.ptr, &last_idx, 1);
            if (ok) return total_pages;
        }
    }
#endif

    enforce_platform_path_safety(path);

    constexpr size_t CHUNK_PAGES = 256; // 1 MiB aligned chunk
    AlignedBufGuard chunk_guard{alloc_aligned_pages(CHUNK_PAGES * KV_PAGE_SIZE)};
    auto* words = static_cast<uint64_t*>(chunk_guard.ptr);
    uint64_t rng = 0xD1B54A32D192ED03ULL;

    DirectPageWriter writer;
    try {
        writer.open(path);
        for (size_t written = 0; written < total_pages;) {
            const size_t batch = std::min(CHUNK_PAGES, total_pages - written);
            for (size_t p = 0; p < batch; ++p) {
                const uint64_t idx = written + p;
                uint64_t* pw = words + p * (KV_PAGE_SIZE / sizeof(uint64_t));
                pw[0] = KV_MAGIC_BASE ^ idx;
                for (size_t w = 1; w < KV_PAGE_SIZE / sizeof(uint64_t); ++w) {
                    pw[w] = splitmix64(rng);
                }
            }
            writer.pwrite_aligned(chunk_guard.ptr, batch * KV_PAGE_SIZE,
                                  static_cast<uint64_t>(written) * KV_PAGE_SIZE);
            written += batch;
        }
        writer.flush();
        writer.close();
    } catch (...) {
        writer.close_and_unlink();
        throw;
    }
    created_now = true;
    return total_pages;
}

} // namespace offram
