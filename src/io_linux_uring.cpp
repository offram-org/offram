#ifdef __linux__

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "io_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace offram {

namespace {

int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p));
}

int sys_io_uring_enter(int ring_fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return static_cast<int>(
        ::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, static_cast<size_t>(0)));
}

class IoUringUnavailableError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

bool is_uring_unavailable_setup_errno(int err) {
    return err == EPERM || err == EACCES || err == ENOSYS ||
           err == ENOMEM || err == EOPNOTSUPP || err == EINVAL;
}

bool is_uring_unavailable_mmap_errno(int err) {
    return err == EPERM || err == ENOMEM;
}

} // namespace

// Zero-dependency direct kernel io_uring + O_DIRECT engine with dedicated sleeping CQE harvester
// so NVMe completion timestamps and sliding-window submissions progress truly asynchronously during compute.
class LinuxRawIoUringEngine final : public KvIoEngine {
public:
    LinuxRawIoUringEngine(const std::string& path, size_t queue_depth)
        : max_inflight_(std::min<size_t>(1024, std::max<size_t>(1, queue_depth))) {
        try {
            fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd_ < 0 && errno == EINVAL) {
                fd_ = ::open(path.c_str(), O_RDONLY);
            }
            if (fd_ < 0) {
                throw std::runtime_error("open(O_RDONLY) failed: " + std::string(std::strerror(errno)));
            }

            std::memset(&params_, 0, sizeof(params_));
            ring_fd_ = sys_io_uring_setup(1024, &params_);
            if (ring_fd_ < 0) {
                const int err = errno;
                const std::string msg = "io_uring_setup syscall failed: " + std::string(std::strerror(err));
                if (is_uring_unavailable_setup_errno(err)) {
                    throw IoUringUnavailableError(msg);
                }
                throw std::runtime_error(msg);
            }

            sq_ring_sz_ = params_.sq_off.array + params_.sq_entries * sizeof(unsigned);
            cq_ring_sz_ = params_.cq_off.cqes + params_.cq_entries * sizeof(io_uring_cqe);
            if (params_.features & IORING_FEAT_SINGLE_MMAP) {
                sq_ring_sz_ = std::max(sq_ring_sz_, cq_ring_sz_);
                cq_ring_sz_ = sq_ring_sz_;
            }

            sq_ring_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                                  ring_fd_, IORING_OFF_SQ_RING);
            if (sq_ring_ptr_ == MAP_FAILED) {
                const int err = errno;
                sq_ring_ptr_ = nullptr;
                if (is_uring_unavailable_mmap_errno(err)) {
                    throw IoUringUnavailableError("mmap SQ ring failed: " + std::string(std::strerror(err)));
                }
                throw std::runtime_error("mmap SQ ring failed: " + std::string(std::strerror(err)));
            }

            if (params_.features & IORING_FEAT_SINGLE_MMAP) {
                cq_ring_ptr_ = sq_ring_ptr_;
            } else {
                cq_ring_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                                      ring_fd_, IORING_OFF_CQ_RING);
                if (cq_ring_ptr_ == MAP_FAILED) {
                    const int err = errno;
                    cq_ring_ptr_ = nullptr;
                    if (is_uring_unavailable_mmap_errno(err)) {
                        throw IoUringUnavailableError("mmap CQ ring failed: " + std::string(std::strerror(err)));
                    }
                    throw std::runtime_error("mmap CQ ring failed: " + std::string(std::strerror(err)));
                }
            }

            sqes_sz_ = params_.sq_entries * sizeof(io_uring_sqe);
            sqes_ = static_cast<io_uring_sqe*>(::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                                                      MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
            if (sqes_ == MAP_FAILED) {
                const int err = errno;
                sqes_ = nullptr;
                if (is_uring_unavailable_mmap_errno(err)) {
                    throw IoUringUnavailableError("mmap SQEs failed: " + std::string(std::strerror(err)));
                }
                throw std::runtime_error("mmap SQEs failed: " + std::string(std::strerror(err)));
            }

            auto* sqb = static_cast<uint8_t*>(sq_ring_ptr_);
            sq_head_ = reinterpret_cast<unsigned*>(sqb + params_.sq_off.head);
            sq_tail_ = reinterpret_cast<unsigned*>(sqb + params_.sq_off.tail);
            sq_mask_ = *reinterpret_cast<unsigned*>(sqb + params_.sq_off.ring_mask);
            sq_entries_ = params_.sq_entries;
            sq_array_ = reinterpret_cast<unsigned*>(sqb + params_.sq_off.array);

            auto* cqb = static_cast<uint8_t*>(cq_ring_ptr_);
            cq_head_ = reinterpret_cast<unsigned*>(cqb + params_.cq_off.head);
            cq_tail_ = reinterpret_cast<unsigned*>(cqb + params_.cq_off.tail);
            cq_mask_ = *reinterpret_cast<unsigned*>(cqb + params_.cq_off.ring_mask);
            cqes_ = reinterpret_cast<io_uring_cqe*>(cqb + params_.cq_off.cqes);

            harvester_ = std::thread([this] { harvester_loop(); });
        } catch (...) {
            if (harvester_.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stop_ = true;
                    ++epoch_;
                }
                cv_kick_.notify_one();
                harvester_.join();
            }
            cleanup_rings();
            throw;
        }
    }

    ~LinuxRawIoUringEngine() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_kick_.notify_one();
        if (harvester_.joinable()) harvester_.join();
        cleanup_rings();
    }

    void submit_batch_async(const uint64_t* page_indices, size_t count, void* aligned_dst) override {
        submit_ns_ = now_ns();
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch_indices_ = page_indices;
            batch_total_ = count;
            batch_dst_ = static_cast<uint8_t*>(aligned_dst);
            submitted_so_far_ = 0;
            completed_so_far_ = 0;
            err_msg_.clear();
            done_ = false;
            if (count == 0) {
                finish_ns_ = submit_ns_;
                done_ = true;
                cv_done_.notify_one();
                return;
            }

            // Submit initial window immediately on caller thread so NVMe DMA starts before returning!
            size_t initial = std::min(count, max_inflight_);
            issue_sqes_locked(initial);
            ++epoch_;
        }
        cv_kick_.notify_one();
    }

    BatchIoResult wait_batch() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_; });
        if (!err_msg_.empty()) {
            throw std::runtime_error(err_msg_);
        }
        return BatchIoResult{
            static_cast<double>(finish_ns_ - submit_ns_) / 1000.0,
            finish_ns_,
            batch_total_ * KV_PAGE_SIZE,
        };
    }

    std::string backend_name() const override {
        return "Linux Kernel io_uring + O_DIRECT + posix_memalign(4096) (qd=" +
               std::to_string(max_inflight_) + ")";
    }

private:
    void harvester_loop() {
        uint64_t seen_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_kick_.wait(lk, [&] { return epoch_ != seen_epoch || stop_; });
                if (stop_) return;
                seen_epoch = epoch_;
            }

            while (true) {
                unsigned wait_n = 0;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    const bool draining_error = !err_msg_.empty();
                    if ((!draining_error && completed_so_far_ >= batch_total_) ||
                        (draining_error && completed_so_far_ >= submitted_so_far_)) {
                        if (!done_) {
                            finish_ns_ = now_ns();
                            done_ = true;
                            cv_done_.notify_one();
                        }
                        break;
                    }
                    size_t inflight = submitted_so_far_ - completed_so_far_;
                    wait_n = (draining_error || submitted_so_far_ == batch_total_)
                                 ? static_cast<unsigned>(inflight)
                                 : 1u;
                    if (wait_n == 0) {
                        done_ = true;
                        cv_done_.notify_one();
                        break;
                    }
                }

                unsigned head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
                unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                if (head == tail) {
                    int ret = sys_io_uring_enter(ring_fd_, 0, wait_n, IORING_ENTER_GETEVENTS);
                    if (ret < 0 && errno != EINTR) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (err_msg_.empty()) {
                            err_msg_ = "io_uring_enter wait failed: " + std::string(std::strerror(errno));
                        }
                        done_ = true;
                        cv_done_.notify_one();
                        break;
                    }
                    tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                }

                size_t newly_done = 0;
                bool had_error = false;
                int32_t bad_res = 0;
                while (head != tail) {
                    const io_uring_cqe& cqe = cqes_[head & cq_mask_];
                    if (!had_error && cqe.res != static_cast<int32_t>(KV_PAGE_SIZE)) {
                        had_error = true;
                        bad_res = cqe.res;
                    }
                    ++head;
                    ++newly_done;
                }
                __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);

                {
                    std::lock_guard<std::mutex> lk(mu_);
                    completed_so_far_ += newly_done;
                    if (had_error && err_msg_.empty()) {
                        err_msg_ = "io_uring O_DIRECT short/error read: res=" + std::to_string(bad_res);
                    }
                    if (err_msg_.empty() && submitted_so_far_ < batch_total_) {
                        size_t inflight = submitted_so_far_ - completed_so_far_;
                        size_t room = (max_inflight_ > inflight) ? (max_inflight_ - inflight) : 0;
                        size_t more = std::min(room, batch_total_ - submitted_so_far_);
                        if (more > 0) {
                            try {
                                issue_sqes_locked(more);
                            } catch (const std::exception& e) {
                                if (err_msg_.empty()) err_msg_ = e.what();
                            }
                        }
                    }
                    if ((!err_msg_.empty() && completed_so_far_ >= submitted_so_far_) ||
                        (err_msg_.empty() && completed_so_far_ >= batch_total_)) {
                        finish_ns_ = now_ns();
                        done_ = true;
                        cv_done_.notify_one();
                        break;
                    }
                }
            }
        }
    }

    void issue_sqes_locked(size_t n) {
        if (n == 0) return;
        unsigned tail = *sq_tail_;
        unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        size_t avail = (sq_entries_ > (tail - head)) ? static_cast<size_t>(sq_entries_ - (tail - head)) : 0;
        if (avail == 0) {
            throw std::runtime_error("io_uring SQ ring full (avail == 0)");
        }
        n = std::min(n, avail);
        for (size_t i = 0; i < n; ++i) {
            size_t item = submitted_so_far_ + i;
            unsigned idx = tail & sq_mask_;
            io_uring_sqe& sqe = sqes_[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_READ;
            sqe.fd = fd_;
            sqe.off = batch_indices_[item] * KV_PAGE_SIZE;
            sqe.addr = reinterpret_cast<uint64_t>(batch_dst_ + item * KV_PAGE_SIZE);
            sqe.len = static_cast<uint32_t>(KV_PAGE_SIZE);
            sqe.user_data = item;
            sq_array_[idx] = idx;
            ++tail;
        }
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
        unsigned remaining = static_cast<unsigned>(n);
        while (remaining > 0) {
            int ret = sys_io_uring_enter(ring_fd_, remaining, 0, 0);
            if (ret < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("io_uring_enter submit failed: " + std::string(std::strerror(errno)));
            }
            if (ret == 0) {
                throw std::runtime_error("io_uring_enter submitted 0 SQEs unexpectedly");
            }
            submitted_so_far_ += static_cast<size_t>(ret);
            remaining -= static_cast<unsigned>(ret);
        }
    }

    void cleanup_rings() {
        if (sqes_ && sqes_ != MAP_FAILED) ::munmap(sqes_, sqes_sz_);
        if (cq_ring_ptr_ && cq_ring_ptr_ != sq_ring_ptr_ && cq_ring_ptr_ != MAP_FAILED) {
            ::munmap(cq_ring_ptr_, cq_ring_sz_);
        }
        if (sq_ring_ptr_ && sq_ring_ptr_ != MAP_FAILED) ::munmap(sq_ring_ptr_, sq_ring_sz_);
        if (ring_fd_ >= 0) ::close(ring_fd_);
        if (fd_ >= 0) ::close(fd_);
        sqes_ = nullptr;
        cq_ring_ptr_ = nullptr;
        sq_ring_ptr_ = nullptr;
        ring_fd_ = -1;
        fd_ = -1;
    }

    int fd_ = -1;
    int ring_fd_ = -1;
    size_t max_inflight_ = 64;
    io_uring_params params_{};

    void* sq_ring_ptr_ = nullptr;
    void* cq_ring_ptr_ = nullptr;
    size_t sq_ring_sz_ = 0;
    size_t cq_ring_sz_ = 0;
    io_uring_sqe* sqes_ = nullptr;
    size_t sqes_sz_ = 0;

    unsigned* sq_head_ = nullptr;
    unsigned* sq_tail_ = nullptr;
    unsigned sq_mask_ = 0;
    unsigned sq_entries_ = 0;
    unsigned* sq_array_ = nullptr;

    unsigned* cq_head_ = nullptr;
    unsigned* cq_tail_ = nullptr;
    unsigned cq_mask_ = 0;
    io_uring_cqe* cqes_ = nullptr;

    std::thread harvester_;
    std::mutex mu_;
    std::condition_variable cv_kick_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    bool done_ = false;
    std::string err_msg_;

    const uint64_t* batch_indices_ = nullptr;
    uint8_t* batch_dst_ = nullptr;
    size_t batch_total_ = 0;
    size_t submitted_so_far_ = 0;
    size_t completed_so_far_ = 0;
    uint64_t submit_ns_ = 0;
    uint64_t finish_ns_ = 0;
};

class LinuxPosixPreadPoolEngine final : public KvIoEngine {
public:
    LinuxPosixPreadPoolEngine(const std::string& path, size_t queue_depth)
        : num_threads_(std::clamp<size_t>(queue_depth, 1, 8)) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_ < 0 && errno == EINVAL) {
            fd_ = ::open(path.c_str(), O_RDONLY);
        }
        if (fd_ < 0) {
            throw std::runtime_error("LinuxPosixPreadPoolEngine open(O_RDONLY) failed: " +
                                     std::string(std::strerror(errno)));
        }
        try {
            workers_.reserve(num_threads_);
            for (size_t i = 0; i < num_threads_; ++i) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++epoch_;
            }
            cv_kick_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            if (fd_ >= 0) {
                ::close(fd_);
                fd_ = -1;
            }
            throw;
        }
    }

    ~LinuxPosixPreadPoolEngine() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_kick_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    void submit_batch_async(const uint64_t* page_indices, size_t count, void* aligned_dst) override {
        const uint64_t t0 = now_ns();
        auto b = std::make_shared<Batch>();
        b->indices = page_indices;
        b->dst = static_cast<uint8_t*>(aligned_dst);
        b->total = count;
        b->submit_ns = t0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (count == 0) {
                b->finish_ns = now_ns();
                b->done = true;
                current_batch_ = std::move(b);
                return;
            }
            current_batch_ = std::move(b);
            ++epoch_;
        }
        cv_kick_.notify_all();
    }

    BatchIoResult wait_batch() override {
        std::shared_ptr<Batch> b;
        std::unique_lock<std::mutex> lk(mu_);
        b = current_batch_;
        if (!b) {
            return BatchIoResult{};
        }
        cv_done_.wait(lk, [&] { return b->done; });
        if (!b->err_msg.empty()) {
            throw std::runtime_error(b->err_msg);
        }
        return BatchIoResult{
            static_cast<double>(b->finish_ns - b->submit_ns) / 1000.0,
            b->finish_ns,
            b->total * KV_PAGE_SIZE,
        };
    }

    std::string backend_name() const override {
        return "Linux POSIX pread Thread-Pool (io_uring fallback, threads=" +
               std::to_string(num_threads_) + ")";
    }

private:
    struct Batch {
        const uint64_t* indices = nullptr;
        uint8_t* dst = nullptr;
        size_t total = 0;
        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> completed{0};
        uint64_t submit_ns = 0;
        uint64_t finish_ns = 0;
        std::string err_msg;
        bool done = false;
    };

    void worker_loop() {
        uint64_t seen_epoch = 0;
        while (true) {
            std::shared_ptr<Batch> b;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_kick_.wait(lk, [&] { return epoch_ != seen_epoch || stop_; });
                if (stop_) return;
                seen_epoch = epoch_;
                b = current_batch_;
            }
            if (!b) continue;

            while (true) {
                const size_t idx = b->next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= b->total) break;

                uint8_t* page_dst = b->dst + idx * KV_PAGE_SIZE;
                off_t off = static_cast<off_t>(b->indices[idx] * KV_PAGE_SIZE);
                size_t got = 0;
                std::string local_err;
                while (got < KV_PAGE_SIZE) {
                    const ssize_t n = ::pread(fd_, page_dst + got, KV_PAGE_SIZE - got,
                                              off + static_cast<off_t>(got));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        local_err = "LinuxPosixPreadPoolEngine pread failed: " + std::string(std::strerror(errno));
                        break;
                    }
                    if (n == 0) {
                        local_err = "LinuxPosixPreadPoolEngine pread hit unexpected EOF";
                        break;
                    }
                    got += static_cast<size_t>(n);
                }

                if (!local_err.empty()) {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (b->err_msg.empty()) b->err_msg = std::move(local_err);
                }

                if (b->completed.fetch_add(1, std::memory_order_acq_rel) + 1 == b->total) {
                    std::lock_guard<std::mutex> lk(mu_);
                    b->finish_ns = now_ns();
                    b->done = true;
                    cv_done_.notify_one();
                }
            }
        }
    }

    int fd_ = -1;
    size_t num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_kick_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    std::shared_ptr<Batch> current_batch_;
};

std::unique_ptr<KvIoEngine> KvIoEngine::create(const std::string& path, size_t queue_depth, size_t mem_pool_bytes) {
    if (is_in_memory_path(path)) {
        return create_in_memory_engine(mem_pool_bytes);
    }
    if (get_force_posix_pread_fallback()) {
        return std::make_unique<LinuxPosixPreadPoolEngine>(path, queue_depth);
    }
    try {
        return std::make_unique<LinuxRawIoUringEngine>(path, queue_depth);
    } catch (const IoUringUnavailableError&) {
        return std::make_unique<LinuxPosixPreadPoolEngine>(path, queue_depth);
    }
}

} // namespace offram

#endif // __linux__
