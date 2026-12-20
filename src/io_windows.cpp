#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "io_backend.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace offram {

namespace {

using DynHIORING = void*;
enum DynIoRingVersion { DYN_IORING_VERSION_3 = 300 };
struct DynIoRingCreateFlags { uint32_t Required; uint32_t Advisory; };
enum DynIoRingRefKind { DYN_REF_RAW = 0 };
struct DynIoRingHandleRef {
    DynIoRingRefKind Kind;
    HANDLE Handle;
};
struct DynIoRingBufferRef {
    DynIoRingRefKind Kind;
    void* Address;
};
struct DynIoRingCqe {
    UINT_PTR UserData;
    HRESULT ResultCode;
    ULONG_PTR Information;
};

using PFN_CreateIoRing = HRESULT(WINAPI*)(DynIoRingVersion, DynIoRingCreateFlags, uint32_t, uint32_t, DynHIORING*);
using PFN_BuildIoRingReadFile = HRESULT(WINAPI*)(DynHIORING, DynIoRingHandleRef, DynIoRingBufferRef, uint32_t, uint64_t, UINT_PTR, uint32_t);
using PFN_SubmitIoRing = HRESULT(WINAPI*)(DynHIORING, uint32_t, uint32_t, uint32_t*);
using PFN_PopIoRingCompletion = HRESULT(WINAPI*)(DynHIORING, DynIoRingCqe*);
using PFN_CloseIoRing = HRESULT(WINAPI*)(DynHIORING);

struct WinIoRingApi {
    PFN_CreateIoRing CreateIoRing = nullptr;
    PFN_BuildIoRingReadFile BuildIoRingReadFile = nullptr;
    PFN_SubmitIoRing SubmitIoRing = nullptr;
    PFN_PopIoRingCompletion PopIoRingCompletion = nullptr;
    PFN_CloseIoRing CloseIoRing = nullptr;

    template <typename Fn>
    static Fn resolve(HMODULE mod, const char* sym) {
        return reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(mod, sym)));
    }

    static WinIoRingApi load() {
        WinIoRingApi api;
        HMODULE kb = GetModuleHandleA("KernelBase.dll");
        if (!kb) return api;
        api.CreateIoRing = resolve<PFN_CreateIoRing>(kb, "CreateIoRing");
        api.BuildIoRingReadFile = resolve<PFN_BuildIoRingReadFile>(kb, "BuildIoRingReadFile");
        api.SubmitIoRing = resolve<PFN_SubmitIoRing>(kb, "SubmitIoRing");
        api.PopIoRingCompletion = resolve<PFN_PopIoRingCompletion>(kb, "PopIoRingCompletion");
        api.CloseIoRing = resolve<PFN_CloseIoRing>(kb, "CloseIoRing");
        return api;
    }
    bool available() const {
        return CreateIoRing && BuildIoRingReadFile && SubmitIoRing && PopIoRingCompletion && CloseIoRing;
    }
};

} // namespace

class WinNoBufferingEngine final : public KvIoEngine {
public:
    WinNoBufferingEngine(const std::string& path, size_t queue_depth)
        : max_qd_(std::min<size_t>(1024, std::max<size_t>(1, queue_depth))), api_(WinIoRingApi::load()) {
        try {
            file_ = CreateFileA(path.c_str(), GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING,
                                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("CreateFileA GENERIC_READ failed");

            if (api_.available()) {
                DynIoRingCreateFlags flags{0, 0};
                if (SUCCEEDED(api_.CreateIoRing(DYN_IORING_VERSION_3, flags, 1024, 2048, &ioring_))) {
                    use_ioring_ = true;
                }
            }
            if (!use_ioring_) {
                iocp_ = CreateIoCompletionPort(file_, nullptr, 0, 1);
                if (!iocp_) {
                    throw std::runtime_error("CreateIoCompletionPort failed");
                }
            }
            harvester_ = std::thread([this] { harvester_loop(); });
        } catch (...) {
            if (harvester_.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stop_ = true;
                    ++epoch_;
                }
                if (file_ != INVALID_HANDLE_VALUE) {
                    CancelIoEx(file_, nullptr);
                }
                cv_kick_.notify_one();
                harvester_.join();
            }
            cleanup_handles();
            throw;
        }
    }

    ~WinNoBufferingEngine() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CancelIoEx(file_, nullptr);
        }
        cv_kick_.notify_one();
        if (harvester_.joinable()) harvester_.join();
        cleanup_handles();
    }

    void submit_batch_async(const uint64_t* page_indices, size_t count, void* aligned_dst) override {
        submit_ns_ = now_ns();
        {
            std::lock_guard<std::mutex> lk(mu_);
            indices_ = page_indices;
            total_ = count;
            dst_ = static_cast<uint8_t*>(aligned_dst);
            submitted_ = 0;
            completed_ = 0;
            done_ = false;
            err_msg_.clear();
            if (count == 0) {
                finish_ns_ = submit_ns_;
                done_ = true;
                cv_done_.notify_one();
                return;
            }

            size_t initial = std::min(count, max_qd_);
            if (use_ioring_) {
                issue_ioring_locked(initial);
            } else {
                ov_.assign(count, OVERLAPPED{});
                entries_.resize(count);
                issue_overlapped_locked(initial);
            }
            ++epoch_;
        }
        cv_kick_.notify_one();
    }

    BatchIoResult wait_batch() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_; });
        if (!err_msg_.empty()) throw std::runtime_error(err_msg_);
        return BatchIoResult{
            static_cast<double>(finish_ns_ - submit_ns_) / 1000.0,
            finish_ns_,
            total_ * KV_PAGE_SIZE,
        };
    }

    std::string backend_name() const override {
        if (use_ioring_) {
            return "Windows 11 IoRing + FILE_FLAG_NO_BUFFERING + VirtualAlloc(4096) (qd=" +
                   std::to_string(max_qd_) + ")";
        }
        return "Windows Overlapped IOCP + FILE_FLAG_NO_BUFFERING + VirtualAlloc(4096) (qd=" +
               std::to_string(max_qd_) + ")";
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

            if (use_ioring_) {
                while (true) {
                    uint32_t wait_n = 0;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        DynIoRingCqe cqe{};
                        while (api_.PopIoRingCompletion(ioring_, &cqe) == S_OK) {
                            if ((FAILED(cqe.ResultCode) || cqe.Information != KV_PAGE_SIZE) && err_msg_.empty()) {
                                err_msg_ = "Windows IoRing read error";
                            }
                            ++completed_;
                        }
                        if (err_msg_.empty() && submitted_ < total_) {
                            size_t inflight = submitted_ - completed_;
                            size_t more = std::min((max_qd_ > inflight) ? (max_qd_ - inflight) : 0, total_ - submitted_);
                            if (more > 0) {
                                try {
                                    issue_ioring_locked(more);
                                } catch (const std::exception& e) {
                                    if (err_msg_.empty()) err_msg_ = e.what();
                                }
                            }
                        }
                        if ((!err_msg_.empty() && completed_ >= submitted_) ||
                            (err_msg_.empty() && completed_ >= total_)) {
                            finish_ns_ = now_ns();
                            done_ = true;
                            cv_done_.notify_one();
                            break;
                        }
                        wait_n = (!err_msg_.empty() || submitted_ == total_)
                                     ? static_cast<uint32_t>(submitted_ - completed_)
                                     : 1u;
                        if (wait_n == 0) {
                            done_ = true;
                            cv_done_.notify_one();
                            break;
                        }
                    }
                    uint32_t sub = 0;
                    if (FAILED(api_.SubmitIoRing(ioring_, wait_n, INFINITE, &sub))) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (err_msg_.empty()) err_msg_ = "SubmitIoRing wait failed";
                        done_ = true;
                        cv_done_.notify_one();
                        break;
                    }
                }
            } else {
                while (true) {
                    ULONG max_pop = 0;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if ((!err_msg_.empty() && completed_ >= submitted_) ||
                            (err_msg_.empty() && completed_ >= total_)) {
                            finish_ns_ = now_ns();
                            done_ = true;
                            cv_done_.notify_one();
                            break;
                        }
                        max_pop = static_cast<ULONG>(submitted_ - completed_);
                        if (max_pop == 0) {
                            done_ = true;
                            cv_done_.notify_one();
                            break;
                        }
                    }
                    ULONG got = 0;
                    if (!GetQueuedCompletionStatusEx(iocp_, entries_.data(), max_pop, &got, INFINITE, FALSE)) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (err_msg_.empty()) err_msg_ = "GetQueuedCompletionStatusEx failed";
                        done_ = true;
                        cv_done_.notify_one();
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        for (ULONG i = 0; i < got; ++i) {
                            if ((entries_[i].Internal != 0 || entries_[i].dwNumberOfBytesTransferred != KV_PAGE_SIZE) &&
                                err_msg_.empty()) {
                                err_msg_ = "Windows IOCP ReadFile error/short read";
                            }
                        }
                        completed_ += got;
                        if (err_msg_.empty() && submitted_ < total_) {
                            size_t inflight = submitted_ - completed_;
                            size_t more = std::min((max_qd_ > inflight) ? (max_qd_ - inflight) : 0, total_ - submitted_);
                            if (more > 0) {
                                try {
                                    issue_overlapped_locked(more);
                                } catch (const std::exception& e) {
                                    if (err_msg_.empty()) err_msg_ = e.what();
                                }
                            }
                        }
                        if ((!err_msg_.empty() && completed_ >= submitted_) ||
                            (err_msg_.empty() && completed_ >= total_)) {
                            finish_ns_ = now_ns();
                            done_ = true;
                            cv_done_.notify_one();
                            break;
                        }
                    }
                }
            }
        }
    }

    void issue_ioring_locked(size_t n) {
        DynIoRingHandleRef href{};
        href.Kind = DYN_REF_RAW;
        href.Handle = file_;
        for (size_t i = 0; i < n; ++i) {
            size_t item = submitted_ + i;
            DynIoRingBufferRef bref{};
            bref.Kind = DYN_REF_RAW;
            bref.Address = dst_ + item * KV_PAGE_SIZE;
            HRESULT hr = api_.BuildIoRingReadFile(ioring_, href, bref, KV_PAGE_SIZE,
                                                  indices_[item] * KV_PAGE_SIZE, item, 0);
            if (FAILED(hr)) throw std::runtime_error("BuildIoRingReadFile failed");
        }
        uint32_t sub = 0;
        if (FAILED(api_.SubmitIoRing(ioring_, 0, 0, &sub))) {
            throw std::runtime_error("SubmitIoRing async kick failed");
        }
        submitted_ += n;
    }

    void issue_overlapped_locked(size_t n) {
        for (size_t i = 0; i < n; ++i) {
            size_t item = submitted_;
            uint64_t off = indices_[item] * KV_PAGE_SIZE;
            ov_[item].Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
            ov_[item].OffsetHigh = static_cast<DWORD>(off >> 32);
            BOOL ok = ReadFile(file_, dst_ + item * KV_PAGE_SIZE, KV_PAGE_SIZE, nullptr, &ov_[item]);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                throw std::runtime_error("Overlapped ReadFile failed");
            }
            ++submitted_;
        }
    }

    void cleanup_handles() {
        if (use_ioring_ && ioring_) {
            api_.CloseIoRing(ioring_);
            ioring_ = nullptr;
            use_ioring_ = false;
        }
        if (iocp_) {
            CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
    }

    size_t max_qd_ = 64;
    WinIoRingApi api_;
    bool use_ioring_ = false;
    DynHIORING ioring_{nullptr};
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_ = nullptr;

    std::thread harvester_;
    std::mutex mu_;
    std::condition_variable cv_kick_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    bool done_ = false;
    std::string err_msg_;

    const uint64_t* indices_ = nullptr;
    uint8_t* dst_ = nullptr;
    size_t total_ = 0;
    size_t submitted_ = 0;
    size_t completed_ = 0;
    std::vector<OVERLAPPED> ov_;
    std::vector<OVERLAPPED_ENTRY> entries_;
    uint64_t submit_ns_ = 0;
    uint64_t finish_ns_ = 0;
};

std::unique_ptr<KvIoEngine> KvIoEngine::create(const std::string& path, size_t queue_depth, size_t mem_pool_bytes) {
    if (is_in_memory_path(path)) {
        return create_in_memory_engine(mem_pool_bytes);
    }
    return std::make_unique<WinNoBufferingEngine>(path, queue_depth);
}

} // namespace offram

#endif // _WIN32
