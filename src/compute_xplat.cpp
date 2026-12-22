#if !defined(__APPLE__) || defined(OFFRAM_NO_METAL)

#include "gpu_backend.hpp"
#include "io_backend.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace offram {

namespace {

// Quantized INT8 GEMV row dot product: 1 row = 4096 INT8 weights (4 KiB) * 4096 INT8 activations.
inline float dot_int8_row_4096(const int8_t* w, const int8_t* x) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i < 4096; i += 32) {
        const __m128i w_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
        const __m128i w_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 16));
        const __m128i x_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i x_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16));
        // Widen int8 [-128..127] -> int16 so _mm256_madd_epi16 sums directly in int32 without -128 overflow
        const __m256i p32_lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_lo), _mm256_cvtepi8_epi16(x_lo));
        const __m256i p32_hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_hi), _mm256_cvtepi8_epi16(x_hi));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(p32_lo, p32_hi));
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    int32_t sum = lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
    return static_cast<float>(sum) * 0.0001f;
#elif defined(__ARM_NEON)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (size_t i = 0; i < 4096; i += 32) {
        const int8x16_t w0 = vld1q_s8(w + i);
        const int8x16_t x0 = vld1q_s8(x + i);
        const int8x16_t w1 = vld1q_s8(w + i + 16);
        const int8x16_t x1 = vld1q_s8(x + i + 16);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
        acc0 = vpadalq_s16(acc0, vmull_high_s8(w0, x0));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
        acc1 = vpadalq_s16(acc1, vmull_high_s8(w1, x1));
    }
    const int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
    return static_cast<float>(sum) * 0.0001f;
#else
    int32_t sum = 0;
    for (size_t i = 0; i < 4096; ++i) {
        sum += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    }
    return static_cast<float>(sum) * 0.0001f;
#endif
}

} // namespace

// Multi-core SIMD INT8/Q8 GEMV 2-Layer Transformer Decode Engine for Linux & Windows commodity nodes.
// Streams real weights across all DRAM channels with strict Layer N -> Layer N+1 activation dependency.
class SimdDecodeWorkload final : public GpuDecodeWorkload {
public:
    explicit SimdDecodeWorkload(size_t max_two_layer_bytes)
        : max_bytes_(((max_two_layer_bytes + 8192 - 1) / 8192) * 8192) {
        unsigned hw = std::thread::hardware_concurrency();
        // Reserve 1 logical thread for async io_uring / IoRing submission & OS interrupt handling
        num_threads_ = (hw > 2) ? static_cast<size_t>(hw - 1) : std::max<size_t>(1, hw);

        try {
            weights_ = static_cast<int8_t*>(alloc_aligned_pages(max_bytes_));
            act_x0_ = static_cast<int8_t*>(alloc_aligned_pages(4096));
            act_mid_ = static_cast<int8_t*>(alloc_aligned_pages(4096));
            act_out_ = static_cast<float*>(alloc_aligned_pages(4096 * sizeof(float)));

            uint64_t rng = 0xA5A5F00D12345678ULL;
            auto* w64 = reinterpret_cast<uint64_t*>(weights_);
            for (size_t i = 0; i < max_bytes_ / sizeof(uint64_t); ++i) {
                w64[i] = splitmix64(rng);
            }
            for (size_t i = 0; i < 4096; ++i) {
                act_x0_[i] = static_cast<int8_t>((splitmix64(rng) & 0x3F) - 32);
                act_mid_[i] = 1;
                act_out_[i] = 0.0f;
            }

            workers_.reserve(num_threads_);
            for (size_t tid = 0; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid] { worker_loop(tid); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
            free_aligned_pages(weights_);
            free_aligned_pages(act_x0_);
            free_aligned_pages(act_mid_);
            free_aligned_pages(act_out_);
            weights_ = nullptr;
            act_x0_ = nullptr;
            act_mid_ = nullptr;
            act_out_ = nullptr;
            throw;
        }
    }

    ~SimdDecodeWorkload() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        free_aligned_pages(weights_);
        free_aligned_pages(act_x0_);
        free_aligned_pages(act_mid_);
        free_aligned_pages(act_out_);
    }

    bool register_zero_copy_staging(void* aligned_ptr, size_t byte_len) override {
        return aligned_ptr != nullptr && (reinterpret_cast<uintptr_t>(aligned_ptr) % 4096 == 0) && byte_len > 0;
    }

    void submit_two_layers_async(size_t bytes_per_layer) override {
        constexpr size_t ROW_BYTES = 4096;
        size_t aligned_layer = (bytes_per_layer / ROW_BYTES) * ROW_BYTES;
        if (aligned_layer * 2 > max_bytes_) {
            throw std::invalid_argument("2 * bytes_per_layer exceeds allocated decode weights buffer");
        }
        submit_ns_ = now_ns();
        {
            std::lock_guard<std::mutex> lk(mu_);
            rows_per_layer_ = aligned_layer / ROW_BYTES;
            layer_offset_bytes_ = aligned_layer;
            cur_streamed_bytes_ = aligned_layer * 2;
            layer1_remaining_.store(num_threads_, std::memory_order_release);
            layer1_gate_.store(0, std::memory_order_release);
            layer2_remaining_.store(num_threads_, std::memory_order_release);
            done_ = false;
            ++epoch_;
        }
        cv_start_.notify_all();
    }

    GpuRunResult wait_two_layers() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_; });
        double us = static_cast<double>(finish_ns_ - submit_ns_) / 1000.0;
        return GpuRunResult{
            us,
            us,
            finish_ns_,
            cur_streamed_bytes_,
        };
    }

    float last_output_sample() const override {
        return act_out_[0];
    }

    std::string device_name() const override {
#if defined(__AVX2__)
        const char* isa = "AVX2 INT8 GEMV";
#elif defined(__ARM_NEON)
        const char* isa = "NEON INT8 GEMV";
#else
        const char* isa = "SIMD INT8 GEMV";
#endif
        return std::string(isa) + " (" + std::to_string(num_threads_) + " worker threads, unified DRAM)";
    }

private:
    void worker_loop(size_t tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            size_t rows = 0;
            size_t l2_off = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&] { return epoch_ != seen_epoch || stop_; });
                if (stop_) return;
                seen_epoch = epoch_;
                rows = rows_per_layer_;
                l2_off = layer_offset_bytes_;
            }

            const size_t r_begin = (rows * tid) / num_threads_;
            const size_t r_end = (rows * (tid + 1)) / num_threads_;

            // Layer N: act_mid = W_N * act_x0
            for (size_t r = r_begin; r < r_end; ++r) {
                float v = dot_int8_row_4096(weights_ + r * 4096, act_x0_);
                if (r < 4096) {
                    int iv = static_cast<int>(v);
                    act_mid_[r] = static_cast<int8_t>(std::clamp(iv, -127, 127));
                }
            }

            // Lock-free barrier between Layer N and Layer N+1
            if (layer1_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                layer1_gate_.store(1, std::memory_order_release);
            } else {
                while (layer1_gate_.load(std::memory_order_acquire) == 0) {
                    std::this_thread::yield();
                }
            }

            // Layer N+1: act_out = W_{N+1} * act_mid
            const int8_t* w2_base = weights_ + l2_off;
            for (size_t r = r_begin; r < r_end; ++r) {
                float v = dot_int8_row_4096(w2_base + r * 4096, act_mid_);
                if (r < 4096) {
                    act_out_[r] = v;
                }
            }

            if (layer2_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                uint64_t t_end = now_ns();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    finish_ns_ = t_end;
                    done_ = true;
                }
                cv_done_.notify_one();
            }
        }
    }

    size_t max_bytes_ = 0;
    size_t num_threads_ = 1;
    int8_t* weights_ = nullptr;
    int8_t* act_x0_ = nullptr;
    int8_t* act_mid_ = nullptr;
    float* act_out_ = nullptr;

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    bool done_ = false;

    size_t rows_per_layer_ = 0;
    size_t layer_offset_bytes_ = 0;
    size_t cur_streamed_bytes_ = 0;
    std::atomic<size_t> layer1_remaining_{0};
    std::atomic<int> layer1_gate_{0};
    std::atomic<size_t> layer2_remaining_{0};
    uint64_t submit_ns_ = 0;
    uint64_t finish_ns_ = 0;
};

std::unique_ptr<GpuDecodeWorkload> GpuDecodeWorkload::create(size_t max_two_layer_bytes) {
    return std::make_unique<SimdDecodeWorkload>(max_two_layer_bytes);
}

} // namespace offram

#endif // !defined(__APPLE__) || defined(OFFRAM_NO_METAL)
