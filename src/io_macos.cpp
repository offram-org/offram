#ifdef __APPLE__

#include "io_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace offram {

class MacOsNocacheEngine final : public KvIoEngine {
public:
    MacOsNocacheEngine(const std::string& path, size_t queue_depth)
        : num_workers_(std::clamp<size_t>(queue_depth, 1, 16)) {
        enforce_platform_path_safety(path);
        fds_.resize(num_workers_, -1);
        for (size_t i = 0; i < num_workers_; ++i) {
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) {
                cleanup_fds();
                throw std::runtime_error("Failed to open external pool file O_RDONLY: " + path);
            }
            if (::fcntl(fd, F_NOCACHE, 1) != 0) {
                ::close(fd);
                cleanup_fds();
                throw std::runtime_error("fcntl(F_NOCACHE, 1) failed");
            }
            ::fcntl(fd, F_RDAHEAD, 0);
            fds_[i] = fd;
        }
        workers_.resize(num_workers_);
        size_t spawned = 0;
        try {
            for (size_t i = 0; i < num_workers_; ++i) {
                auto* ctx = new WorkerCtx{this, i};
                pthread_attr_t attr;
                pthread_attr_init(&attr);
                pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
                int rc = pthread_create(&workers_[i], &attr, &MacOsNocacheEngine::worker_entry, ctx);
                pthread_attr_destroy(&attr);
                if (rc != 0) {
                    delete ctx;
                    throw std::runtime_error("Failed to spawn I/O worker");
                }
                ++spawned;
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (size_t j = 0; j < spawned; ++j) {
                pthread_join(workers_[j], nullptr);
            }
            cleanup_fds();
            throw;
        }
    }

    ~MacOsNocacheEngine() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (pthread_t th : workers_) pthread_join(th, nullptr);
        cleanup_fds();
    }

    void submit_batch_async(const uint64_t* page_indices, size_t count, void* aligned_dst) override {
        submit_ns_ = now_ns();
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_indices_ = page_indices;
            cur_count_ = count;
            cur_dst_ = static_cast<uint8_t*>(aligned_dst);
            next_item_.store(0, std::memory_order_relaxed);
            active_workers_ = std::min(num_workers_, std::max<size_t>(1, count));
            remaining_workers_.store(active_workers_, std::memory_order_release);
            error_flag_.store(false, std::memory_order_relaxed);
            batch_done_ = false;
            ++epoch_;
        }
        cv_start_.notify_all();
    }

    BatchIoResult wait_batch() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return batch_done_; });
        if (error_flag_.load(std::memory_order_relaxed)) {
            throw std::runtime_error("pread failed during F_NOCACHE batch");
        }
        return BatchIoResult{
            static_cast<double>(finish_ns_ - submit_ns_) / 1000.0,
            finish_ns_,
            cur_count_ * KV_PAGE_SIZE,
        };
    }

    std::string backend_name() const override {
        return "macOS External Volume F_NOCACHE pread pool (QD=" + std::to_string(num_workers_) + ")";
    }

private:
    struct WorkerCtx {
        MacOsNocacheEngine* self;
        size_t worker_id;
    };

    static void* worker_entry(void* arg) {
        std::unique_ptr<WorkerCtx> ctx(static_cast<WorkerCtx*>(arg));
        ctx->self->worker_loop(ctx->worker_id);
        return nullptr;
    }

    void worker_loop(size_t wid) {
        uint64_t seen_epoch = 0;
        const int fd = fds_[wid];
        while (true) {
            size_t active_limit = 0;
            const uint64_t* indices = nullptr;
            size_t count = 0;
            uint8_t* dst = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&] { return epoch_ != seen_epoch || stop_; });
                if (stop_) return;
                seen_epoch = epoch_;
                active_limit = active_workers_;
                indices = cur_indices_;
                count = cur_count_;
                dst = cur_dst_;
            }
            if (wid >= active_limit) continue;
            while (true) {
                size_t idx = next_item_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                uint8_t* page_dst = dst + idx * KV_PAGE_SIZE;
                off_t offset = static_cast<off_t>(indices[idx] * KV_PAGE_SIZE);
                size_t got = 0;
                bool read_ok = true;
                while (got < KV_PAGE_SIZE) {
                    ssize_t n = ::pread(fd, page_dst + got, KV_PAGE_SIZE - got,
                                        offset + static_cast<off_t>(got));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        read_ok = false;
                        break;
                    }
                    if (n == 0) {
                        read_ok = false;
                        break;
                    }
                    got += static_cast<size_t>(n);
                }
                if (!read_ok) {
                    error_flag_.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                uint64_t end_t = now_ns();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    finish_ns_ = end_t;
                    batch_done_ = true;
                }
                cv_done_.notify_one();
            }
        }
    }

    void cleanup_fds() {
        for (int& fd : fds_) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
    }

    size_t num_workers_ = 1;
    std::vector<int> fds_;
    std::vector<pthread_t> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    bool batch_done_ = false;
    const uint64_t* cur_indices_ = nullptr;
    size_t cur_count_ = 0;
    uint8_t* cur_dst_ = nullptr;
    size_t active_workers_ = 0;
    std::atomic<size_t> next_item_{0};
    std::atomic<size_t> remaining_workers_{0};
    std::atomic<bool> error_flag_{false};
    uint64_t submit_ns_ = 0;
    uint64_t finish_ns_ = 0;
};

std::unique_ptr<KvIoEngine> KvIoEngine::create(const std::string& path, size_t queue_depth, size_t mem_pool_bytes) {
    if (is_in_memory_path(path)) {
        return create_in_memory_engine(mem_pool_bytes);
    }
    enforce_platform_path_safety(path);
    return std::make_unique<MacOsNocacheEngine>(path, queue_depth);
}

} // namespace offram

#endif // __APPLE__
