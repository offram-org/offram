#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace offram {

constexpr size_t KV_PAGE_SIZE = 4096; // Physical 4 KiB page
#ifdef __APPLE__
constexpr size_t HOST_BUF_ALIGN = 16384; // Satisfies Apple Silicon 16 KiB VM page & 4 KiB block
#else
constexpr size_t HOST_BUF_ALIGN = 4096;  // Exact 4 KiB alignment for Linux O_DIRECT & Windows NO_BUFFERING
#endif

constexpr uint64_t KV_MAGIC_BASE = 0x464C4153484B5631ULL; // "FLASHKV1"
constexpr uint64_t MAX_SESSION_WRITE_BYTES = 4ULL * 1024ULL * 1024ULL * 1024ULL; // Hard 4 GiB TBW fuse

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct BatchIoResult {
    double elapsed_us = 0.0;
    uint64_t finish_ns = 0;
    size_t bytes_read = 0;
};

struct LatencyStats {
    double min_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
    double mean_us = 0.0;
};

uint64_t now_ns();
LatencyStats compute_stats(std::vector<double> samples_us);

void* alloc_aligned_pages(size_t byte_size);
void free_aligned_pages(void* ptr);

// Atomic TBW safety fuse: aborts immediately if total bytes written in this process would exceed 4 GiB.
class SessionWriteLimitError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void set_session_write_limit_bytes(uint64_t max_bytes, bool abort_on_exceed = true);
uint64_t get_session_write_limit_bytes();
bool get_session_write_abort_on_exceed();
void reset_session_written_bytes();
void charge_session_write_bytes(size_t bytes_to_write);
uint64_t get_session_written_bytes();

// Hard safety check: on macOS, aborts immediately if `path` resides on internal SSD (anything other than "mem://" or external "/Volumes/..." unless opted in).
void enforce_platform_path_safety(const std::string& path);
bool is_external_or_non_macos_volume(const std::string& path);

void set_allow_macos_internal_ssd(bool allow);
bool get_allow_macos_internal_ssd();

void set_force_posix_pread_fallback(bool force);
bool get_force_posix_pread_fallback();

bool is_in_memory_path(const std::string& path);

// Cross-platform 4 KiB-aligned page writer (O_DIRECT on Linux with EINVAL fallback, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING on Windows).
class DirectPageWriter {
public:
    DirectPageWriter() = default;
    ~DirectPageWriter();

    DirectPageWriter(const DirectPageWriter&) = delete;
    DirectPageWriter& operator=(const DirectPageWriter&) = delete;
    DirectPageWriter(DirectPageWriter&& other) noexcept;
    DirectPageWriter& operator=(DirectPageWriter&& other) noexcept;

    void open(const std::string& path);
    void pwrite_aligned(const void* aligned_buf, size_t byte_len, uint64_t offset);
    void flush();
    void close();
    void close_and_unlink();

    bool is_open() const;
    const std::string& path() const { return path_; }

private:
    std::string path_;
    int fd_ = -1;
    void* win_handle_ = nullptr;
};

// Cross-platform read-only file mapping (mmap on POSIX, MapViewOfFile on Windows).
class ReadOnlyFileMapping {
public:
    ReadOnlyFileMapping() = default;
    ~ReadOnlyFileMapping();

    ReadOnlyFileMapping(const ReadOnlyFileMapping&) = delete;
    ReadOnlyFileMapping& operator=(const ReadOnlyFileMapping&) = delete;
    ReadOnlyFileMapping(ReadOnlyFileMapping&& other) noexcept;
    ReadOnlyFileMapping& operator=(ReadOnlyFileMapping&& other) noexcept;

    void open(const std::string& path, bool hint_random = false, bool drop_os_cache = false);
    void close();

    const void* data() const { return map_ptr_; }
    const uint8_t* bytes() const { return static_cast<const uint8_t*>(map_ptr_); }
    size_t size() const { return size_; }
    bool is_open() const { return is_open_; }

private:
    int fd_ = -1;
    void* map_ptr_ = nullptr;
    size_t size_ = 0;
    bool is_open_ = false;
    void* win_file_ = nullptr;
    void* win_map_ = nullptr;
};

// Creates fixed-size uncompressible pool file ONCE if missing; never overwrites existing valid file.
size_t ensure_uncompressible_pool_file(const std::string& path, size_t total_bytes, bool& created_now);

// Verifies magic header embedded in each 4 KiB page.
bool verify_batch_integrity(const void* buf, const uint64_t* page_indices, size_t count);

class KvIoEngine {
public:
    virtual ~KvIoEngine() = default;
    virtual void submit_batch_async(const uint64_t* page_indices, size_t count, void* aligned_dst) = 0;
    virtual BatchIoResult wait_batch() = 0;
    virtual std::string backend_name() const = 0;

    static std::unique_ptr<KvIoEngine> create(const std::string& path, size_t queue_depth, size_t mem_pool_bytes = 0);
};

std::unique_ptr<KvIoEngine> create_in_memory_engine(size_t total_bytes);

// Creates an In-Memory KvIoEngine backed by an externally managed aligned RAM pool (0 disk I/O).
std::unique_ptr<KvIoEngine> create_shared_memory_engine(const void* shared_pool, size_t total_pages);

} // namespace offram
