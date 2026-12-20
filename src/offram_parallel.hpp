#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#elif defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace offram {

inline size_t parallel_worker_count(size_t count, int threads) {
    if (count <= 1 || threads <= 1) return 1;
    return std::min<size_t>(static_cast<size_t>(threads), count);
}

template <typename Fn>
inline size_t parallel_for_chunks(size_t count, int threads, Fn&& fn) {
    if (count == 0) return 0;
    const size_t n_workers = parallel_worker_count(count, threads);
    if (n_workers <= 1) {
        fn(size_t{0}, size_t{0}, count);
        return 1;
    }
    const size_t chunk = (count + n_workers - 1) / n_workers;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static, 1) num_threads(static_cast<int>(n_workers))
    for (std::ptrdiff_t tid_s = 0; tid_s < static_cast<std::ptrdiff_t>(n_workers); ++tid_s) {
        const size_t tid = static_cast<size_t>(tid_s);
        const size_t beg = std::min(count, tid * chunk);
        const size_t end = std::min(count, beg + chunk);
        fn(tid, beg, end);
    }
#elif defined(__APPLE__)
    struct Ctx {
        decltype(&fn) fn_ptr;
        size_t count;
        size_t chunk;
    } ctx{&fn, count, chunk};
    dispatch_apply_f(n_workers, DISPATCH_APPLY_AUTO, &ctx, [](void* p, size_t tid) {
        auto* c = static_cast<Ctx*>(p);
        const size_t beg = std::min(c->count, tid * c->chunk);
        const size_t end = std::min(c->count, beg + c->chunk);
        (*c->fn_ptr)(tid, beg, end);
    });
#else
    std::vector<std::thread> workers;
    workers.reserve(n_workers - 1);
    std::vector<std::exception_ptr> worker_errors(n_workers);
    for (size_t tid = 1; tid < n_workers; ++tid) {
        workers.emplace_back([&, tid]() {
            try {
                const size_t beg = std::min(count, tid * chunk);
                const size_t end = std::min(count, beg + chunk);
                fn(tid, beg, end);
            } catch (...) {
                worker_errors[tid] = std::current_exception();
            }
        });
    }
    try {
        const size_t end0 = std::min(count, chunk);
        fn(size_t{0}, size_t{0}, end0);
    } catch (...) {
        worker_errors[0] = std::current_exception();
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    for (const auto& ep : worker_errors) {
        if (ep) std::rethrow_exception(ep);
    }
#endif
    return n_workers;
}

} // namespace offram
