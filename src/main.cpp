#include "gpu_backend.hpp"
#include "io_backend.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace offram;

struct Config {
    std::string pool_path = "data/kv_pool_1g.bin";
    size_t pool_mib = 1024; // 1 GiB default (1-2 GiB spec, protects SSD TBW)
#ifdef __APPLE__
    size_t qd = 16;
#else
    size_t qd = 64;         // Native NVMe / io_uring / IoRing queue depth
#endif
    size_t iters_io = 250;
    size_t iters_gpu = 150;
    size_t iters_overlap = 150;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --in-memory              Use aligned RAM pool (mem://, 0 disk I/O)\n"
        "  --allow-internal-ssd     Allow macOS internal SSD disk writes (opt-in)\n"
        "  --pool <path>            NVMe pool file path (default: data/kv_pool_1g.bin)\n"
        "  --pool-mib <N>           Pool size in MiB (default: 1024)\n"
        "  --qd <N>                 I/O queue depth\n"
        "  --iters <N>              Benchmark iterations\n"
        "  -h, --help               Show this help message\n",
        prog);
}

Config parse_args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in-memory") {
            c.pool_path = "mem://";
            c.pool_mib = 128;
        } else if (a == "--allow-internal-ssd") {
            set_allow_macos_internal_ssd(true);
        } else if (a == "--pool" && i + 1 < argc) {
            c.pool_path = argv[++i];
        } else if (a == "--pool-mib" && i + 1 < argc) {
            c.pool_mib = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (a == "--qd" && i + 1 < argc) {
            c.qd = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (a == "--iters" && i + 1 < argc) {
            size_t n = static_cast<size_t>(std::stoul(argv[++i]));
            c.iters_io = n;
            c.iters_gpu = n;
            c.iters_overlap = n;
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        }
    }
    if (c.pool_mib < 2) {
        throw std::invalid_argument("--pool-mib must be >= 2");
    }
    if (c.qd < 1) {
        throw std::invalid_argument("--qd must be >= 1");
    }
    if (c.iters_io < 1) {
        throw std::invalid_argument("--iters must be >= 1");
    }
    return c;
}

std::vector<uint64_t> make_random_batches(size_t total_pages, size_t K, size_t iters, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint64_t> dist(0, total_pages - 1);
    std::vector<uint64_t> all(iters * K);
    for (size_t it = 0; it < iters; ++it) {
        uint64_t* row = all.data() + it * K;
        for (size_t j = 0; j < K; ++j) {
            uint64_t cand = 0;
            bool dup = false;
            do {
                cand = dist(rng);
                dup = false;
                for (size_t prev = 0; prev < j; ++prev) {
                    if (row[prev] == cand) {
                        dup = true;
                        break;
                    }
                }
            } while (dup);
            row[j] = cand;
        }
    }
    return all;
}

void run_cache_bypass_proof(const std::string& pool_path, size_t total_pages, size_t pool_bytes) {
    std::printf("\n=== [CHECK 0] Adversarial OS Page-Cache Bypass & 4 KiB Alignment Proof ===\n");
    auto io1 = KvIoEngine::create(pool_path, 1, pool_bytes);
    std::unique_ptr<void, decltype(&free_aligned_pages)> buf_guard(alloc_aligned_pages(KV_PAGE_SIZE), free_aligned_pages);
    void* buf = buf_guard.get();

    constexpr size_t N = 200;
    std::mt19937_64 rng(0xCAFEBABE1234ULL);
    std::uniform_int_distribution<uint64_t> dist(0, (total_pages / 4) - 2);
    std::vector<uint64_t> indices(N);
    for (size_t i = 0; i < N; ++i) {
        indices[i] = dist(rng) * 4 + (1 + (i % 3)); // non-16KiB-aligned 4 KiB offsets
    }

    std::vector<double> pass1_us(N), pass2_us(N);
    for (size_t i = 0; i < N; ++i) {
        io1->submit_batch_async(&indices[i], 1, buf);
        auto r = io1->wait_batch();
        if (!verify_batch_integrity(buf, &indices[i], 1)) {
            throw std::runtime_error("Page magic integrity check FAILED on pass 1!");
        }
        pass1_us[i] = r.elapsed_us;
    }
    for (size_t i = 0; i < N; ++i) {
        io1->submit_batch_async(&indices[i], 1, buf);
        auto r = io1->wait_batch();
        if (!verify_batch_integrity(buf, &indices[i], 1)) {
            throw std::runtime_error("Page magic integrity check FAILED on pass 2!");
        }
        pass2_us[i] = r.elapsed_us;
    }

    buf_guard.reset();
    auto s1 = compute_stats(pass1_us);
    auto s2 = compute_stats(pass2_us);

    std::printf("  QD=1 Cold 4 KiB read       : p50 = %6.1f us | p95 = %6.1f us | p99 = %6.1f us\n",
                s1.p50_us, s1.p95_us, s1.p99_us);
    std::printf("  QD=1 Immediate Re-read     : p50 = %6.1f us | p95 = %6.1f us | p99 = %6.1f us\n",
                s2.p50_us, s2.p95_us, s2.p99_us);
    if (!is_in_memory_path(pool_path)) {
        if (s2.p50_us < 12.0) {
            std::printf("  [FAIL] Re-read p50 < 12 us indicates OS RAM cache leakage!\n");
            std::exit(2);
        }
        std::printf("  [PASS] True physical SSD latency preserved on immediate re-read + 4 KiB magic verified.\n");
    } else {
        std::printf("  [PASS] In-memory RAM mode integrity verified (0 disk touches).\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);
        enforce_platform_path_safety(cfg.pool_path);

        const size_t pool_bytes = cfg.pool_mib * 1024ULL * 1024ULL;

        std::printf("================================================================================\n");
        std::printf(" OffRAM — Stage 1: Hardware Roofline & SSD/Compute Overlap Probe (`offram-probe`)\n");
        std::printf("================================================================================\n");

        bool created_now = false;
        size_t total_pages = ensure_uncompressible_pool_file(cfg.pool_path, pool_bytes, created_now);
        std::printf("Pool target : %s (%zu MiB = %zu x 4 KiB pages) [%s]\n",
                    cfg.pool_path.c_str(), cfg.pool_mib, total_pages,
                    is_in_memory_path(cfg.pool_path)
                        ? "IN-MEMORY RAM ONLY"
                        : (created_now ? "CREATED ONCE WITH HIGH-ENTROPY DATA" : "REUSED EXISTING (0 B TBW WRITTEN)"));
        std::printf("TBW Fuse    : %.1f MiB written this session / %.1f MiB hard abort ceiling\n",
                    static_cast<double>(get_session_written_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(MAX_SESSION_WRITE_BYTES) / (1024.0 * 1024.0));

        run_cache_bypass_proof(cfg.pool_path, total_pages, pool_bytes);

        const std::vector<size_t> k_list = {16, 64, 128, 256, 384, 512};
        const size_t max_k = 512;
        std::unique_ptr<void, decltype(&free_aligned_pages)> staging_guard(
            alloc_aligned_pages(max_k * KV_PAGE_SIZE), free_aligned_pages);
        void* staging_buf = staging_guard.get();

        auto io = KvIoEngine::create(cfg.pool_path, cfg.qd, pool_bytes);
        std::printf("\n=== [MODE A] Pure Random Batched 4 KiB Read (OS Cache Bypassed) ===\n");
        std::printf("Backend   : %s\n", io->backend_name().c_str());
        std::printf("Iters     : %zu per batch size K\n\n", cfg.iters_io);
        std::printf("  %-6s | %-9s | %-8s | %-8s | %-8s | %-8s | %-11s | %-11s\n",
                    "K", "Payload", "p50 (us)", "p95 (us)", "p99 (us)", "Mean(us)", "BW@p50 GB/s", "BW@mean GB/s");
        std::printf("  -------+-----------+----------+----------+----------+----------+-------------+-------------\n");

        for (size_t K : k_list) {
            auto batches = make_random_batches(total_pages, K, cfg.iters_io + 10, 0x10000ULL + K);
            for (size_t w = 0; w < 10; ++w) {
                io->submit_batch_async(batches.data() + w * K, K, staging_buf);
                io->wait_batch();
            }
            std::vector<double> lat_us(cfg.iters_io);
            for (size_t it = 0; it < cfg.iters_io; ++it) {
                const uint64_t* idx_ptr = batches.data() + (it + 10) * K;
                io->submit_batch_async(idx_ptr, K, staging_buf);
                auto res = io->wait_batch();
                lat_us[it] = res.elapsed_us;
                if (it == 0 && !verify_batch_integrity(staging_buf, idx_ptr, K)) {
                    throw std::runtime_error("Integrity verification failed in Mode A");
                }
            }
            auto st = compute_stats(lat_us);
            double bytes = static_cast<double>(K * KV_PAGE_SIZE);
            double bw_p50 = (bytes / (st.p50_us * 1e-6)) / 1e9;
            double bw_mean = (bytes / (st.mean_us * 1e-6)) / 1e9;
            std::printf("  %-6zu | %6zu KiB | %8.1f | %8.1f | %8.1f | %8.1f | %8.3f    | %8.3f\n",
                        K, (K * KV_PAGE_SIZE) / 1024, st.p50_us, st.p95_us, st.p99_us, st.mean_us, bw_p50, bw_mean);
        }

        struct ModelProfile {
            const char* label;
            size_t layer_mib;
        };
#ifdef __APPLE__
        const std::vector<ModelProfile> profiles = {
            {"14B-Q4 (48L, ~168 MiB/layer -> 336 MiB / 2 layers)", 168},
            {"32B-Q4 (64L, ~280 MiB/layer -> 560 MiB / 2 layers)", 280},
        };
        constexpr size_t MAX_TWO_LAYER_BYTES = 560ULL * 1024ULL * 1024ULL;
#else
        // 16 GB RAM commodity laptop/desktop target models:
        const std::vector<ModelProfile> profiles = {
            {"30B-A3B-MoE / 3B-Q4 (48L, ~36 MiB active/layer -> 72 MiB / 2 layers)", 36},
            {"8B-Q4 Dense (32L, ~140 MiB/layer -> 280 MiB / 2 layers)", 140},
        };
        constexpr size_t MAX_TWO_LAYER_BYTES = 280ULL * 1024ULL * 1024ULL;
#endif

        auto gpu = GpuDecodeWorkload::create(MAX_TWO_LAYER_BYTES);
        bool zc_ok = gpu->register_zero_copy_staging(staging_buf, max_k * KV_PAGE_SIZE);

        std::printf("\n=== [MODE B] Pure 2-Layer Transformer Decode Compute Window ===\n");
        std::printf("Compute   : %s\n", gpu->device_name().c_str());
        std::printf("Alignment : %s (4 KiB page-aligned zero-copy staging)\n\n",
                    zc_ok ? "VERIFIED" : "FALLBACK");

        std::vector<LatencyStats> solo_gpu_wall(profiles.size());

        for (size_t pi = 0; pi < profiles.size(); ++pi) {
            size_t layer_bytes = profiles[pi].layer_mib * 1024ULL * 1024ULL;
            for (int w = 0; w < 15; ++w) {
                gpu->submit_two_layers_async(layer_bytes);
                gpu->wait_two_layers();
            }
            std::vector<double> wall_us(cfg.iters_gpu);
            for (size_t it = 0; it < cfg.iters_gpu; ++it) {
                gpu->submit_two_layers_async(layer_bytes);
                auto r = gpu->wait_two_layers();
                wall_us[it] = r.wall_us;
            }
            solo_gpu_wall[pi] = compute_stats(wall_us);
            double two_layer_bytes = static_cast<double>(layer_bytes * 2);
            double bw_wall = (two_layer_bytes / (solo_gpu_wall[pi].p50_us * 1e-6)) / 1e9;

            std::printf("  Profile : %s\n", profiles[pi].label);
            std::printf("    2-Layer Window : p50 = %7.1f us | p95 = %7.1f us | p99 = %7.1f us | Mean = %7.1f us (%.1f GB/s, chk=%.4f)\n\n",
                        solo_gpu_wall[pi].p50_us, solo_gpu_wall[pi].p95_us, solo_gpu_wall[pi].p99_us,
                        solo_gpu_wall[pi].mean_us, bw_wall, gpu->last_output_sample());
        }

        std::printf("=== [MODE C] Simultaneous Overlap: Compute [N, N+1] || Async SSD Prefetch [N+2] ===\n");
        std::printf("Backend   : %s\n", io->backend_name().c_str());

        for (size_t pi = 0; pi < profiles.size(); ++pi) {
            size_t layer_bytes = profiles[pi].layer_mib * 1024ULL * 1024ULL;
            const double baseline_p50 = solo_gpu_wall[pi].p50_us;
            const double baseline_mean = solo_gpu_wall[pi].mean_us;

            std::printf("\n  --- Target Window: %s (Solo p50 = %.1f us, mean = %.1f us) ---\n",
                        profiles[pi].label, baseline_p50, baseline_mean);
            std::printf("  %-5s | %-8s | %-8s | %-8s | %-9s | %-8s | %-10s | %-11s | %-9s\n",
                        "K", "Step p50", "Step p95", "Step p99", "Comp p50", "IO p50",
                        "IO Wait %", "Net Stall %", "Overrun%");
            std::printf("  ------+----------+----------+----------+-----------+----------+------------+-------------+----------\n");

            for (size_t K : k_list) {
                auto batches = make_random_batches(total_pages, K, cfg.iters_overlap + 10, 0x90000ULL + pi * 1000 + K);

                for (size_t w = 0; w < 10; ++w) {
                    io->submit_batch_async(batches.data() + w * K, K, staging_buf);
                    gpu->submit_two_layers_async(layer_bytes);
                    gpu->wait_two_layers();
                    io->wait_batch();
                }

                std::vector<double> step_us(cfg.iters_overlap);
                std::vector<double> gpu_ov_us(cfg.iters_overlap);
                std::vector<double> io_ov_us(cfg.iters_overlap);
                double sum_step = 0.0;
                double sum_io_wait = 0.0;
                size_t overrun_count = 0;

                for (size_t it = 0; it < cfg.iters_overlap; ++it) {
                    const uint64_t* idx_ptr = batches.data() + (it + 10) * K;
                    uint64_t t0 = now_ns();
                    io->submit_batch_async(idx_ptr, K, staging_buf);
                    gpu->submit_two_layers_async(layer_bytes);

                    auto g_res = gpu->wait_two_layers();
                    auto i_res = io->wait_batch();

                    uint64_t end_ns = std::max(g_res.finish_ns, i_res.finish_ns);
                    double total_u = static_cast<double>(end_ns - t0) / 1000.0;
                    double g_done_u = static_cast<double>(g_res.finish_ns - t0) / 1000.0;
                    double i_done_u = static_cast<double>(i_res.finish_ns - t0) / 1000.0;

                    step_us[it] = total_u;
                    gpu_ov_us[it] = g_done_u;
                    io_ov_us[it] = i_done_u;

                    sum_step += total_u;
                    if (i_res.finish_ns > g_res.finish_ns) {
                        sum_io_wait += static_cast<double>(i_res.finish_ns - g_res.finish_ns) / 1000.0;
                        ++overrun_count;
                    }
                    if (it == 0 && !verify_batch_integrity(staging_buf, idx_ptr, K)) {
                        throw std::runtime_error("Integrity verification failed in Mode C overlap");
                    }
                }

                auto st_step = compute_stats(step_us);
                auto st_gpu = compute_stats(gpu_ov_us);
                auto st_io = compute_stats(io_ov_us);

                double io_wait_pct = (sum_io_wait / sum_step) * 100.0;
                double net_stall_p50_pct = ((st_step.p50_us - baseline_p50) / baseline_p50) * 100.0;
                double overrun_pct = (static_cast<double>(overrun_count) / static_cast<double>(cfg.iters_overlap)) * 100.0;

                std::printf("  %-5zu | %8.1f | %8.1f | %8.1f | %9.1f | %8.1f | %8.2f %% | %+9.2f %% | %6.1f %%\n",
                            K, st_step.p50_us, st_step.p95_us, st_step.p99_us,
                            st_gpu.p50_us, st_io.p50_us,
                            io_wait_pct, net_stall_p50_pct, overrun_pct);
            }
        }

        staging_guard.reset();
        std::printf("\nFinal Session TBW Written: %.3f MiB ( benchmark loops ran strictly O_RDONLY / GENERIC_READ )\n",
                    static_cast<double>(get_session_written_bytes()) / (1024.0 * 1024.0));
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
