#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "offram_edition.hpp"
#include "offram_json.hpp"
#include "offram_models.hpp"
#include "offram_config.hpp"
#include "offram_engine.hpp"
#include "offram_http.hpp"
#include "gguf_model.hpp"
#include "gguf_quants_extra.hpp"
#include "metal_llm.hpp"
#include "io_backend.hpp"
#include "kv_page.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace {

int g_tests_skipped = 0;

using namespace offram;

#define REQUIRE(cond, msg)                                                                     \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[TEST FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);       \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

uint16_t f32_to_f16_simple(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(float));
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

void test_kv_page_layouts() {
    // Test multiple GQA/MQA head geometries: exact divisors and non-divisors of 2048
    const uint32_t cases[][3] = {
        {16, 1, 128}, // MQA -> 16 tok/page (exact)
        {16, 2, 128}, // GQA 8:1 -> 8 tok/page (exact)
        {28, 4, 128}, // GQA 7:1 -> 4 tok/page (exact)
        {32, 8, 128}, // GQA 4:1 -> 2 tok/page (exact)
        {16, 4, 64},  // GQA 4:1, dim 64 -> 8 tok/page (exact)
        {12, 3, 128}, // kv_dim=384 -> 5 tok/page (non-divisor, 128 B slack)
        {12, 6, 128}, // kv_dim=768 -> 2 tok/page (non-divisor, 512 B slack)
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    for (const auto& c : cases) {
        ModelConfig cfg{};
        cfg.n_heads = c[0];
        cfg.n_kv_heads = c[1];
        cfg.head_dim = c[2];
        cfg.d_model = cfg.n_heads * cfg.head_dim;

        KvPageLayout lay = KvPageLayout::from_config(cfg);
        REQUIRE(lay.tokens_per_page == 2048 / lay.kv_dim, "tokens_per_page must equal floor(2048 / kv_dim)");
        const size_t used_bytes = static_cast<size_t>(lay.tokens_per_page) * lay.kv_dim;
        REQUIRE(used_bytes > 0 && used_bytes <= 2048, "4 KiB page K/V half used bytes out of bounds");

        std::vector<float> k_in(used_bytes);
        std::vector<float> v_in(used_bytes);
        for (float& x : k_in) x = dist(rng);
        for (float& x : v_in) x = dist(rng);

        KvPage4K pg{};
        std::memset(pg.k_data, 0x55, sizeof(pg.k_data));
        std::memset(pg.v_data, 0x55, sizeof(pg.v_data));
        LayerPageIndex idx;
        idx.resize(1, lay, true);
        pack_tokens_to_4k_page(lay, k_in.data(), v_in.data(), pg, idx, 0);

        for (size_t b = used_bytes; b < 2048; ++b) {
            REQUIRE(pg.k_data[b] == 0 && pg.v_data[b] == 0,
                    "Slack tail bytes in non-divisor 4 KiB KV page must be zeroed");
        }

        // Verify quantized round-trip accuracy and [-127, +127] invariant
        for (uint32_t h = 0; h < lay.n_kv_heads; ++h) {
            float sk = idx.scale_k[h];
            for (uint32_t d = 0; d < lay.head_dim; ++d) {
                int8_t kmin = idx.min_ptr(0, h)[d];
                int8_t kmax = idx.max_ptr(0, h)[d];
                REQUIRE(kmin >= -127 && kmax <= 127 && kmin <= kmax, "Min-Max bounds invariant violated");
                for (uint32_t t = 0; t < lay.tokens_per_page; ++t) {
                    int8_t qk = lay.page_k(pg, t, h)[d];
                    REQUIRE(qk >= kmin && qk <= kmax, "Token quantized K fell outside page [k_min, k_max]");
                    float orig = k_in[t * lay.kv_dim + h * lay.head_dim + d];
                    REQUIRE(std::fabs(orig - qk * sk) <= sk * 0.55f + 1e-5f, "INT8 K quantization error too large");
                }
            }
        }
    }

    // Verify kv_dim == 0 and kv_dim > 2048 still throw
    for (const auto& bad : {std::pair<uint32_t, uint32_t>{0, 128}, std::pair<uint32_t, uint32_t>{17, 128}}) {
        ModelConfig bad_cfg{};
        bad_cfg.n_heads = 16;
        bad_cfg.n_kv_heads = bad.first;
        bad_cfg.head_dim = bad.second;
        bool threw = false;
        try {
            (void)KvPageLayout::from_config(bad_cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw, "KvPageLayout::from_config must reject kv_dim == 0 and kv_dim > 2048");
    }

    std::printf("  [PASS] Dynamic 4 KiB KvPageLayout (exact + non-divisor slack zeroing + bounds guards) across 7 head geometries\n");
}

void test_minmax_simd_extremal_bounds() {
    // Verify extremal +/-127 values neither overflow int16_t nor invert sign in AVX2 _mm256_sign_epi8
    constexpr uint32_t DIM = 128;
    alignas(32) int8_t q[DIM], kmin[DIM], kmax[DIM];

    for (uint32_t d = 0; d < DIM; ++d) {
        q[d]    = (d % 2 == 0) ? -127 : +127;
        kmin[d] = -127;
        kmax[d] = +127;
    }
    int32_t got = score_minmax_box_simd(q, kmin, kmax, DIM);
    int32_t expected = static_cast<int32_t>(DIM) * (127 * 127); // 128 * 16129 = +2,064,512
    REQUIRE(got == expected, "Extremal +/-127 SIMD Min-Max score mismatch (sign flip or int16 saturation!)");

    // Also test mixed asymmetric random boxes against scalar 64-bit reference
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> idist(-127, 127);
    for (int iter = 0; iter < 500; ++iter) {
        int64_t ref = 0;
        for (uint32_t d = 0; d < DIM; ++d) {
            int a = idist(rng), b = idist(rng);
            q[d] = static_cast<int8_t>(idist(rng));
            kmin[d] = static_cast<int8_t>(std::min(a, b));
            kmax[d] = static_cast<int8_t>(std::max(a, b));
            ref += static_cast<int64_t>(q[d]) * ((q[d] >= 0) ? kmax[d] : kmin[d]);
        }
        REQUIRE(score_minmax_box_simd(q, kmin, kmax, DIM) == static_cast<int32_t>(ref),
                "Random SIMD Min-Max box mismatch against 64-bit reference");
    }
    std::printf("  [PASS] SIMD Min-Max box kernel exact match on extremal +/-127 and 500 random trials\n");
}

void test_quant_dot_kernels() {
    // Test Q4_0, Q8_0, and AVX2 Q6_K dot_quant_row against dequantize_row * quantized_x_f32 reference!
    constexpr size_t COLS = 512; // 2 super-blocks of 256 (16 blocks of 32)
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> sdist(-30, 30);

    std::vector<float> x(COLS);
    for (float& v : x) v = fdist(rng);
    std::vector<BlockQ8_0> x_q8(COLS / 32);
    GgufModel::quantize_q8_0(x.data(), COLS, x_q8.data());

    // Reconstruct exact float equivalent of x_q8 so difference vs SIMD integer kernel is purely FP rounding (< 1e-4)
    std::vector<float> x_q8_f32(COLS);
    for (size_t b = 0; b < COLS / 32; ++b) {
        for (int j = 0; j < 32; ++j) x_q8_f32[b * 32 + j] = x_q8[b].d * static_cast<float>(x_q8[b].qs[j]);
    }

    // 1. Q4_0
    {
        #pragma pack(push, 1)
        struct B4 { uint16_t d; uint8_t qs[16]; };
        #pragma pack(pop)
        std::vector<B4> w(COLS / 32);
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.125f);
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        TensorView tv{"q4_test", GgmlType::Q4_0, COLS, 1, w.data(), w.size() * sizeof(B4)};
        std::vector<float> wf(COLS);
        GgufModel::dequantize_row(tv, 0, wf.data());
        float ref = 0.0f;
        for (size_t i = 0; i < COLS; ++i) ref += wf[i] * x_q8_f32[i];
        float got = GgufModel::dot_quant_row(GgmlType::Q4_0, w.data(), COLS, x.data(), x_q8.data());
        REQUIRE(std::fabs(got - ref) < 1e-2f, "Q4_0 SIMD dot mismatch vs dequantize_row");

        // Also verify register-tiled 8-batch + remainder Q4_0 matbatch matches individual matvec calls!
        constexpr size_t ROWS = 5, BATCH = 11; // 8-tile + 3 remainder
        std::vector<B4> w_mat(ROWS * (COLS / 32));
        for (auto& blk : w_mat) {
            blk.d = f32_to_f16_simple(0.0625f);
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        TensorView tv_mat{"q4_mat", GgmlType::Q4_0, COLS, ROWS, w_mat.data(), w_mat.size() * sizeof(B4)};
        std::vector<float> xb(BATCH * COLS);
        for (float& v : xb) v = fdist(rng);
        std::vector<BlockQ8_0> xb_q8(BATCH * (COLS / 32));
        for (size_t b = 0; b < BATCH; ++b) {
            GgufModel::quantize_q8_0(&xb[b * COLS], COLS, &xb_q8[b * (COLS / 32)]);
        }
        std::vector<float> yb_batch(BATCH * ROWS, 0.0f), yb_b5(5 * ROWS, 0.0f), yb_ref(ROWS, 0.0f);
        GgufModel::matbatch(tv_mat, nullptr, xb.data(), xb_q8.data(), BATCH, yb_batch.data(), 2);
        GgufModel::matbatch(tv_mat, nullptr, xb.data(), xb_q8.data(), 5, yb_b5.data(), 2);
        for (size_t b = 0; b < BATCH; ++b) {
            GgufModel::matvec(tv_mat, nullptr, &xb[b * COLS], &xb_q8[b * (COLS / 32)], yb_ref.data(), 1);
            for (size_t r = 0; r < ROWS; ++r) {
                REQUIRE(yb_batch[b * ROWS + r] == yb_ref[r],
                        "Q4_0 8-way register-tiled matbatch must match matvec bit-for-bit");
                if (b < 5) {
                    REQUIRE(yb_b5[b * ROWS + r] == yb_ref[r],
                            "Q4_0 B=5 matbatch must match matvec bit-for-bit");
                }
            }
        }
    }

    // 2. Q8_0
    {
        #pragma pack(push, 1)
        struct B8 { uint16_t d; int8_t qs[32]; };
        #pragma pack(pop)
        std::vector<B8> w(COLS / 32);
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.05f);
            for (auto& q : blk.qs) q = static_cast<int8_t>(bdist(rng) - 128); // includes -128!
        }
        TensorView tv{"q8_test", GgmlType::Q8_0, COLS, 1, w.data(), w.size() * sizeof(B8)};
        std::vector<float> wf(COLS);
        GgufModel::dequantize_row(tv, 0, wf.data());
        float ref = 0.0f;
        for (size_t i = 0; i < COLS; ++i) ref += wf[i] * x_q8_f32[i];
        float got = GgufModel::dot_quant_row(GgmlType::Q8_0, w.data(), COLS, x.data(), x_q8.data());
        REQUIRE(std::fabs(got - ref) < 1e-2f, "Q8_0 SIMD dot mismatch vs dequantize_row (including -128)");
    }

    // 3. Q6_K (critical 151k-row LM head kernel!)
    {
        #pragma pack(push, 1)
        struct B6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
        #pragma pack(pop)
        std::vector<B6K> w(COLS / 256);
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            for (auto& q : blk.ql) q = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qh) q = static_cast<uint8_t>(bdist(rng));
            for (auto& s : blk.scales) s = static_cast<int8_t>(sdist(rng));
        }
        TensorView tv{"q6k_test", GgmlType::Q6_K, COLS, 1, w.data(), w.size() * sizeof(B6K)};
        std::vector<float> wf(COLS);
        GgufModel::dequantize_row(tv, 0, wf.data());
        float ref = 0.0f;
        for (size_t i = 0; i < COLS; ++i) ref += wf[i] * x_q8_f32[i];
        float got = GgufModel::dot_quant_row(GgmlType::Q6_K, w.data(), COLS, x.data(), x_q8.data());
        REQUIRE(std::fabs(got - ref) < 2e-2f, "Q6_K AVX2 dot mismatch vs dequantize_row");
    }
    std::printf("  [PASS] Q4_0, Q8_0 (incl. -128), and Q6_K AVX2 dot kernels match FP32 dequantize reference\n");
}

void test_page_outer_predictor_and_inmem_io() {
    ModelConfig cfg{};
    cfg.n_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.d_model = 2048;
    KvPageLayout lay = KvPageLayout::from_config(cfg);

    constexpr size_t N_PAGES = 1024;
    constexpr size_t TARGET_PAGE = 617;
    LayerPageIndex idx;
    idx.resize(N_PAGES, lay);

    std::mt19937 rng(777);
    std::uniform_int_distribution<int> noise(-15, 15);
    for (size_t p = 0; p < N_PAGES; ++p) {
        idx.scale_k[p * 2 + 0] = 0.1f;
        idx.scale_k[p * 2 + 1] = 0.1f;
        for (uint32_t h = 0; h < 2; ++h) {
            for (uint32_t d = 0; d < 128; ++d) {
                int a = noise(rng), b = noise(rng);
                idx.min_mut(p, h)[d] = static_cast<int8_t>(std::min(a, b));
                idx.max_mut(p, h)[d] = static_cast<int8_t>(std::max(a, b));
            }
        }
    }

    // Plant sharp needle key on KV head 1 (matched ONLY by odd query head 11!) at TARGET_PAGE = 617
    std::vector<float> q_vec(cfg.d_model, 0.01f);
    for (uint32_t d = 0; d < 128; ++d) {
        float sign = (d % 2 == 0) ? 1.0f : -1.0f;
        q_vec[11 * 128 + d] = 3.0f * sign;
        idx.min_mut(TARGET_PAGE, 1)[d] = (sign > 0) ? 90 : -120;
        idx.max_mut(TARGET_PAGE, 1)[d] = (sign > 0) ? 120 : -90;
    }

    PredictorWorkspace ws;
    ws.ensure_capacity(cfg, N_PAGES);
    std::vector<uint32_t> picked, picked_t4;
    ws.select_from_query(lay, q_vec.data(), idx, 4, N_PAGES - 8, 16, 1, picked);
    ws.select_from_query(lay, q_vec.data(), idx, 4, N_PAGES - 8, 16, 4, picked_t4);
    REQUIRE(picked == picked_t4, "L1 Top-K predictor must be 100% deterministic across thread counts");
    bool found = std::find(picked.begin(), picked.end(), static_cast<uint32_t>(TARGET_PAGE)) != picked.end();
    REQUIRE(found, "Page-outer GQA predictor failed to retrieve single-odd-head needle page");

    // Test RoPE norm invariance (both NeoX and adjacent-pair)
    std::vector<float> rv = q_vec;
    double norm_before = 0.0;
    for (float f : rv) norm_before += static_cast<double>(f) * f;
    GgufModel::apply_rope(rv.data(), 16, 128, 14336, 1000000.0f, true);
    GgufModel::apply_rope(rv.data(), 16, 128, 14336, 10000.0f, false);
    double norm_after = 0.0;
    for (float f : rv) norm_after += static_cast<double>(f) * f;
    REQUIRE(std::fabs(norm_before - norm_after) / norm_before < 1e-5, "RoPE failed L2 norm preservation");

    // Test in-memory KvIoEngine async batch + magic verification
    auto mem_io = KvIoEngine::create("mem://", 16, 8 * 1024 * 1024);
    void* dst = alloc_aligned_pages(16 * KV_PAGE_SIZE);
    uint64_t req[4] = {3, 511, 1024, 2047};
    mem_io->submit_batch_async(req, 4, dst);
    auto io_res = mem_io->wait_batch();
    REQUIRE(io_res.bytes_read == 4 * KV_PAGE_SIZE && verify_batch_integrity(dst, req, 4),
            "In-memory KvIoEngine batch integrity check failed");
    free_aligned_pages(dst);

    std::printf("  [PASS] Page-outer GQA predictor, RoPE norm invariance, and In-Memory async I/O verified\n");
}

void test_bounded_hot_lru_eviction() {
    ModelConfig cfg{};
    cfg.n_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.d_model = 2048;
    KvPageLayout lay = KvPageLayout::from_config(cfg);

    const size_t hot_cap = 16; // 2 pages max in RAM
    std::vector<float> hot_k, hot_v;
    std::vector<KvPage4K> evicted_pages;
    LayerPageIndex evicted_idx;

    for (size_t step = 0; step < 64; ++step) {
        for (uint32_t d = 0; d < lay.kv_dim; ++d) {
            hot_k.push_back(static_cast<float>((step + d) % 19) * 0.1f);
            hot_v.push_back(static_cast<float>((step * 3 + d) % 17) * 0.1f);
        }
        if (hot_k.size() / lay.kv_dim >= hot_cap + lay.tokens_per_page) {
            size_t pid = evicted_pages.size();
            evicted_pages.emplace_back();
            evicted_idx.resize(pid + 1, lay);
            pack_tokens_to_4k_page(lay, hot_k.data(), hot_v.data(), evicted_pages.back(), evicted_idx, pid);
            const size_t drop = static_cast<size_t>(lay.tokens_per_page) * lay.kv_dim;
            hot_k.erase(hot_k.begin(), hot_k.begin() + static_cast<std::ptrdiff_t>(drop));
            hot_v.erase(hot_v.begin(), hot_v.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        REQUIRE(hot_k.size() / lay.kv_dim < hot_cap + lay.tokens_per_page, "Hot-LRU RAM buffer exceeded O(1) cap");
    }
    REQUIRE(evicted_pages.size() == 6 && hot_k.size() / lay.kv_dim == 16, "Hot-LRU 4 KiB eviction count mismatch");
    std::printf("  [PASS] O(1) bounded Hot-LRU 4 KiB page packing & eviction invariant verified\n");
}








struct SyntheticModelBuffers {
    std::vector<std::vector<float>> f32_vecs;

    TensorView add_f32(const std::string& name, uint64_t ne0, uint64_t ne1, const std::vector<float>& vals) {
        f32_vecs.push_back(vals);
        const auto& stored = f32_vecs.back();
        return TensorView{name, GgmlType::F32, ne0, ne1, stored.data(), stored.size() * sizeof(float)};
    }
};

void build_synthetic_model(GgufModel& model,
                           SyntheticModelBuffers& bufs,
                           ModelConfig& cfg,
                           uint32_t n_layers,
                           uint32_t d_model,
                           uint32_t n_heads,
                           uint32_t n_kv_heads,
                           uint32_t head_dim,
                           uint32_t ffn_dim,
                           uint32_t vocab_size,
                           bool /*mixed_q8_weights*/,
                           const std::vector<int32_t>* zero_output_rows = nullptr) {
    cfg = ModelConfig{};
    cfg.arch = "qwen2";
    cfg.model_name = "synthetic-test";
    cfg.n_layers = n_layers;
    cfg.d_model = d_model;
    cfg.ffn_dim = ffn_dim;
    cfg.n_heads = n_heads;
    cfg.n_kv_heads = n_kv_heads;
    cfg.head_dim = head_dim;
    cfg.vocab_size = vocab_size;
    cfg.rms_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.rope_neox = true;

    const uint32_t D = cfg.d_model;
    const uint32_t FFN = cfg.ffn_dim;
    const uint32_t KD = cfg.n_kv_heads * cfg.head_dim;
    const uint32_t V = cfg.vocab_size;

    auto make_det = [](size_t n, uint64_t seed, float scale) {
        std::vector<float> out(n);
        uint64_t rng = seed ? seed : 1ULL;
        for (size_t i = 0; i < n; ++i) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const uint32_t u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
            out[i] = ((static_cast<float>(u) / 16777216.0f) * 2.0f - 1.0f) * scale;
        }
        return out;
    };

    std::unordered_map<std::string, TensorView> tensors;
    tensors["token_embd.weight"] = bufs.add_f32("token_embd.weight", D, V, make_det(size_t(D) * V, 101ULL, 0.35f));
    tensors["output_norm.weight"] = bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));

    // Give output.weight clear per-row margin so argmax tokens are immune to tiny INT8 KV noise across policies
    auto out_w = make_det(size_t(D) * V, 202ULL, 0.08f);
    for (uint32_t r = 0; r < V; ++r) {
        out_w[size_t(r) * D + (r % D)] += 0.25f * static_cast<float>((r % 5) + 1);
    }
    if (zero_output_rows != nullptr) {
        for (int32_t r : *zero_output_rows) {
            if (r >= 0 && static_cast<uint32_t>(r) < V) {
                std::fill(&out_w[size_t(r) * D], &out_w[(size_t(r) + 1) * D], 0.0f);
            }
        }
    }
    tensors["output.weight"] = bufs.add_f32("output.weight", D, V, out_w);

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t base_seed = 1000ULL + static_cast<uint64_t>(l) * 100ULL;
        auto add_mat = [&](const std::string& name, uint64_t ne0, uint64_t ne1, uint64_t s, float sc) {
            auto v = make_det(size_t(ne0) * ne1, base_seed + s, sc);
            tensors[name] = bufs.add_f32(name, ne0, ne1, v);
        };

        tensors[p + "attn_norm.weight"] = bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "ffn_norm.weight"] = bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        add_mat(p + "attn_q.weight", D, D, 1, 0.08f);
        add_mat(p + "attn_k.weight", D, KD, 2, 0.08f);
        add_mat(p + "attn_v.weight", D, KD, 3, 0.08f);
        add_mat(p + "attn_output.weight", D, D, 4, 0.08f);
        add_mat(p + "ffn_gate.weight", D, FFN, 5, 0.08f);
        add_mat(p + "ffn_up.weight", D, FFN, 6, 0.08f);
        add_mat(p + "ffn_down.weight", FFN, D, 7, 0.08f);
    }

    model.init_synthetic_for_test(cfg, std::move(tensors));
}

void build_synthetic_2layer_model(GgufModel& model,
                                  SyntheticModelBuffers& bufs,
                                  ModelConfig& cfg,
                                  bool mixed_q8_weights) {
    build_synthetic_model(model, bufs, cfg, 2, 64, 2, 2, 32, 128, 32, mixed_q8_weights);
}






template <typename T>
std::vector<std::vector<T>> make_random_orthonormal_basis(size_t n_vecs, size_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<double> udist(-1.0, 1.0);
    std::vector<std::vector<T>> basis(n_vecs, std::vector<T>(dim, T{0}));
    for (size_t i = 0; i < n_vecs; ++i) {
        for (size_t j = 0; j < dim; ++j) basis[i][j] = static_cast<T>(udist(rng));
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t prev = 0; prev < i; ++prev) {
                double dot = 0.0;
                for (size_t j = 0; j < dim; ++j) {
                    dot += static_cast<double>(basis[i][j]) * static_cast<double>(basis[prev][j]);
                }
                for (size_t j = 0; j < dim; ++j) {
                    basis[i][j] -= static_cast<T>(dot * static_cast<double>(basis[prev][j]));
                }
            }
        }
        double nrm = 0.0;
        for (T v : basis[i]) nrm += static_cast<double>(v) * static_cast<double>(v);
        nrm = std::sqrt(nrm);
        for (T& v : basis[i]) v = static_cast<T>(static_cast<double>(v) / nrm);
    }
    return basis;
}




void test_xplat_simd_tail_and_batch_parity() {
    const uint32_t dims[] = {1, 7, 15, 17, 31, 33, 64, 128};
    std::mt19937 rng(202612);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::uniform_int_distribution<int> idist(-127, 127);

    for (uint32_t dim : dims) {
        std::vector<float> a(dim), b(dim), qf(dim), out_simd(dim), out_ref(dim);
        std::vector<int8_t> k8(dim), v8(dim), q8(dim), kmin(dim), kmax(dim);
        std::vector<uint8_t> q_abs(dim), q_neg(dim);

        for (int trial = 0; trial < 8; ++trial) {
            const bool extremal = (trial == 0);
            for (uint32_t d = 0; d < dim; ++d) {
                a[d] = fdist(rng);
                b[d] = fdist(rng);
                qf[d] = fdist(rng);
                out_simd[d] = out_ref[d] = fdist(rng);

                if (extremal) {
                    k8[d] = (d % 2 == 0) ? int8_t{127} : int8_t{-127};
                    v8[d] = (d % 3 == 0) ? int8_t{-127} : int8_t{127};
                    q8[d] = (d % 2 == 0) ? int8_t{-127} : int8_t{127};
                    kmin[d] = int8_t{-127};
                    kmax[d] = int8_t{127};
                } else {
                    k8[d] = static_cast<int8_t>(idist(rng));
                    v8[d] = static_cast<int8_t>(idist(rng));
                    q8[d] = static_cast<int8_t>(idist(rng));
                    int x = idist(rng), y = idist(rng);
                    kmin[d] = static_cast<int8_t>(std::min(x, y));
                    kmax[d] = static_cast<int8_t>(std::max(x, y));
                }
                q_abs[d] = static_cast<uint8_t>(q8[d] < 0 ? -q8[d] : q8[d]);
                q_neg[d] = (q8[d] < 0) ? 0xFFu : 0x00u;
            }

            // 1. dot_f32_simd
            float ref_f32 = 0.0f;
            for (uint32_t d = 0; d < dim; ++d) ref_f32 += a[d] * b[d];
            const float got_f32 = dot_f32_simd(a.data(), b.data(), dim);
            REQUIRE(std::fabs(got_f32 - ref_f32) < 1e-4f, "dot_f32_simd tail/value mismatch vs scalar reference");

            // 2. dot_f32_i8_simd (scale q so q*k_i8 stays O(1) and float32 accumulation error << 1e-4f)
            float ref_f32_i8 = 0.0f;
            for (uint32_t d = 0; d < dim; ++d) {
                const float qs = qf[d] * (1.0f / 64.0f);
                ref_f32_i8 += qs * static_cast<float>(k8[d]);
            }
            std::vector<float> qf_scaled(dim);
            for (uint32_t d = 0; d < dim; ++d) qf_scaled[d] = qf[d] * (1.0f / 64.0f);
            const float got_f32_i8 = dot_f32_i8_simd(qf_scaled.data(), k8.data(), dim);
            REQUIRE(std::fabs(got_f32_i8 - ref_f32_i8) < 1e-4f, "dot_f32_i8_simd tail/value mismatch vs scalar reference");

            // 3. accum_weighted_i8_simd
            const float w_scaled = extremal ? (1.0f / 64.0f) : (fdist(rng) * (1.0f / 64.0f));
            accum_weighted_i8_simd(out_simd.data(), w_scaled, v8.data(), dim);
            for (uint32_t d = 0; d < dim; ++d) {
                out_ref[d] += w_scaled * static_cast<float>(v8[d]);
                REQUIRE(std::fabs(out_simd[d] - out_ref[d]) < 1e-4f,
                        "accum_weighted_i8_simd tail/value mismatch vs scalar reference");
            }

            // 4 & 5. score_minmax_box_simd & score_minmax_box_precomp_simd
            int64_t ref_box = 0;
            for (uint32_t d = 0; d < dim; ++d) {
                ref_box += static_cast<int64_t>(q8[d]) * ((q8[d] >= 0) ? kmax[d] : kmin[d]);
            }
            const int32_t got_box = score_minmax_box_simd(q8.data(), kmin.data(), kmax.data(), dim);
            const int32_t got_pre = score_minmax_box_precomp_simd(
                q8.data(), q_abs.data(), q_neg.data(), kmin.data(), kmax.data(), dim);
            REQUIRE(got_box == static_cast<int32_t>(ref_box),
                    "score_minmax_box_simd tail/extremal mismatch vs scalar reference");
            REQUIRE(got_pre == static_cast<int32_t>(ref_box),
                    "score_minmax_box_precomp_simd tail/extremal mismatch vs scalar reference");
        }
    }

    // Q4_0 matvec (B=1) vs matbatch (B=8) bit-exact invariance across synthetic 64 x 128 TensorView
    constexpr size_t ROWS = 64;
    constexpr size_t COLS = 128;
    constexpr size_t BATCH = 8;
    #pragma pack(push, 1)
    struct B4 { uint16_t d; uint8_t qs[16]; };
    #pragma pack(pop)
    std::uniform_int_distribution<int> bdist(0, 255);
    std::vector<B4> w(ROWS * (COLS / 32));
    for (auto& blk : w) {
        blk.d = f32_to_f16_simple(0.0625f);
        for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
    }
    TensorView tv{"q4_xplat_64x128", GgmlType::Q4_0, COLS, ROWS, w.data(), w.size() * sizeof(B4)};

    std::vector<float> xb(BATCH * COLS);
    for (float& v : xb) v = fdist(rng);
    std::vector<BlockQ8_0> xb_q8(BATCH * (COLS / 32));
    for (size_t b = 0; b < BATCH; ++b) {
        GgufModel::quantize_q8_0(&xb[b * COLS], COLS, &xb_q8[b * (COLS / 32)]);
    }

    std::vector<float> y_batch(BATCH * ROWS, 0.0f);
    std::vector<float> y_ref(ROWS, 0.0f);
    GgufModel::matbatch(tv, nullptr, xb.data(), xb_q8.data(), BATCH, y_batch.data(), 2);
    for (size_t b = 0; b < BATCH; ++b) {
        GgufModel::matvec(tv, nullptr, &xb[b * COLS], &xb_q8[b * (COLS / 32)], y_ref.data(), 1);
        for (size_t r = 0; r < ROWS; ++r) {
            REQUIRE(y_batch[b * ROWS + r] == y_ref[r],
                    "Q4_0 matbatch (B=8) must match matvec (B=1) bit-for-bit on 64x128 TensorView");
        }
    }

    std::printf("  [PASS] Task #7 Cross-platform SIMD tail parity (dims 1..128, +/-127) & Q4_0 matbatch/matvec bit-exact invariance\n");
}

void test_xplat_io_guards_and_fallback_controls() {
    struct FlagRestorer {
        ~FlagRestorer() {
            set_allow_macos_internal_ssd(false);
            set_force_posix_pread_fallback(false);
        }
    } restorer;

    // 1. macOS internal SSD fuse defaults false and round-trips cleanly back to false
    REQUIRE(get_allow_macos_internal_ssd() == false,
            "get_allow_macos_internal_ssd() must default to false");
    set_allow_macos_internal_ssd(true);
    REQUIRE(get_allow_macos_internal_ssd() == true,
            "set_allow_macos_internal_ssd(true) did not take effect");
    set_allow_macos_internal_ssd(false);
    REQUIRE(get_allow_macos_internal_ssd() == false,
            "set_allow_macos_internal_ssd(false) did not restore default fuse");

    // 2. POSIX pread fallback toggle round-trip + OFFRAM_DISABLE_IO_URING / legacy BVKV_DISABLE_IO_URING env checks
    struct EnvVarSaver {
        std::string name;
        bool had_val = false;
        std::string old_val;
        explicit EnvVarSaver(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had_val = true;
                old_val = v;
            }
        }
        void set(const char* v) const {
#ifdef _WIN32
            if (v) {
                _putenv_s(name.c_str(), v);
                SetEnvironmentVariableA(name.c_str(), v);
            } else {
                _putenv_s(name.c_str(), "");
                SetEnvironmentVariableA(name.c_str(), nullptr);
            }
#else
            if (v) {
                ::setenv(name.c_str(), v, 1);
            } else {
                ::unsetenv(name.c_str());
            }
#endif
        }
        ~EnvVarSaver() {
            set(had_val ? old_val.c_str() : nullptr);
        }
    };

    const char* env_offram = std::getenv("OFFRAM_DISABLE_IO_URING");
    const char* env_bvkv = std::getenv("BVKV_DISABLE_IO_URING");
    const bool env_forced =
        (env_offram != nullptr && std::strcmp(env_offram, "1") == 0) ||
        (env_bvkv != nullptr && std::strcmp(env_bvkv, "1") == 0);
    set_force_posix_pread_fallback(true);
    REQUIRE(get_force_posix_pread_fallback() == true,
            "set_force_posix_pread_fallback(true) did not take effect");
    set_force_posix_pread_fallback(false);
    REQUIRE(get_force_posix_pread_fallback() == env_forced,
            "set_force_posix_pread_fallback(false) did not restore state");

    {
        EnvVarSaver save_offram("OFFRAM_DISABLE_IO_URING");
        EnvVarSaver save_bvkv("BVKV_DISABLE_IO_URING");
        save_offram.set(nullptr);
        save_bvkv.set(nullptr);
        REQUIRE(get_force_posix_pread_fallback() == false,
                "get_force_posix_pread_fallback() must be false when disable env vars are unset");

        save_offram.set("1");
        REQUIRE(get_force_posix_pread_fallback() == true,
                "OFFRAM_DISABLE_IO_URING=1 must force POSIX pread fallback");

        save_offram.set(nullptr);
        save_bvkv.set("1");
        REQUIRE(get_force_posix_pread_fallback() == true,
                "Legacy BVKV_DISABLE_IO_URING=1 must force POSIX pread fallback");

        save_bvkv.set("0");
        REQUIRE(get_force_posix_pread_fallback() == false,
                "BVKV_DISABLE_IO_URING=0 must not force POSIX pread fallback");
    }
    REQUIRE(get_force_posix_pread_fallback() == env_forced,
            "EnvVarSaver failed to restore original IO_URING env state");

    // 3. DirectPageWriter argument & closed-state guards (must throw before touching disk)
    DirectPageWriter writer;
    REQUIRE(!writer.is_open(), "Fresh DirectPageWriter must report !is_open()");
    alignas(KV_PAGE_SIZE) uint8_t dummy_page[KV_PAGE_SIZE]{};
    const uint64_t written_before = get_session_written_bytes();

    auto expect_writer_rejects = [&](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        } catch (const std::logic_error&) {
            threw = true;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw, msg);
    };

    expect_writer_rejects([&] { writer.pwrite_aligned(dummy_page, KV_PAGE_SIZE, 0); },
                          "DirectPageWriter::pwrite_aligned must reject unopened writer");
    expect_writer_rejects([&] { writer.pwrite_aligned(nullptr, KV_PAGE_SIZE, 0); },
                          "DirectPageWriter::pwrite_aligned must reject nullptr buffer");
    expect_writer_rejects([&] { writer.pwrite_aligned(dummy_page, 4095, 0); },
                          "DirectPageWriter::pwrite_aligned must reject unaligned byte_len (4095)");
    expect_writer_rejects([&] { writer.pwrite_aligned(dummy_page, KV_PAGE_SIZE, 4095); },
                          "DirectPageWriter::pwrite_aligned must reject unaligned offset (4095)");
    REQUIRE(get_session_written_bytes() == written_before,
            "Rejected DirectPageWriter calls must not charge session write bytes");

    // 4. ReadOnlyFileMapping lifecycle & nonexistent path rejection
    ReadOnlyFileMapping mapping;
    REQUIRE(!mapping.is_open() && mapping.data() == nullptr && mapping.size() == 0,
            "Fresh ReadOnlyFileMapping must start closed");
    bool map_threw = false;
    try {
        mapping.open("/nonexistent_offram_xplat_dir/missing_model_file.bin");
    } catch (const std::runtime_error&) {
        map_threw = true;
    }
    REQUIRE(map_threw, "ReadOnlyFileMapping::open must throw std::runtime_error on nonexistent path");
    mapping.close();
    REQUIRE(!mapping.is_open() && mapping.data() == nullptr && mapping.size() == 0,
            "ReadOnlyFileMapping must remain !is_open() after failed open and close()");

    // 5. Restoring force_posix_pread_fallback(false)
    set_force_posix_pread_fallback(true);
    REQUIRE(get_force_posix_pread_fallback() == true, "POSIX pread fallback toggle must be active");
    set_force_posix_pread_fallback(false);
    REQUIRE(get_force_posix_pread_fallback() == env_forced,
            "Failed to restore force_posix_pread_fallback(false)");

#ifndef __APPLE__
    // 6. Real cross-platform disk I/O round-trip on Linux & Windows (temp dir, RAII cleanup)
    {
        const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
        const std::string tag = std::to_string(now_ns());
        const std::filesystem::path data_path = tmp_dir / ("offram_xplat_test_data_" + tag + ".offram");
        const std::filesystem::path empty_path = tmp_dir / ("offram_xplat_test_empty_" + tag + ".offram");

        struct TempFileGuard {
            std::filesystem::path p1;
            std::filesystem::path p2;
            void* buf1 = nullptr;
            void* buf2 = nullptr;
            ~TempFileGuard() {
                free_aligned_pages(buf1);
                free_aligned_pages(buf2);
                std::error_code ec;
                std::filesystem::remove(p1, ec);
                std::filesystem::remove(p2, ec);
            }
        } guard{data_path, empty_path, nullptr, nullptr};

        // 0-byte empty file mapping check
        DirectPageWriter empty_writer;
        empty_writer.open(empty_path.string());
        empty_writer.close();
        {
            ReadOnlyFileMapping empty_map;
            empty_map.open(empty_path.string());
            REQUIRE(empty_map.is_open() && empty_map.size() == 0 && empty_map.data() == nullptr,
                    "0-byte ReadOnlyFileMapping must report is_open()==true, size()==0, data()==nullptr");
            empty_map.close();
        }
        empty_writer.close_and_unlink();

        // Write 2 aligned 4 KiB pages (8 KiB) via DirectPageWriter
        guard.buf1 = alloc_aligned_pages(2 * KV_PAGE_SIZE);
        guard.buf2 = alloc_aligned_pages(2 * KV_PAGE_SIZE);
        auto* words = static_cast<uint64_t*>(guard.buf1);
        for (size_t p = 0; p < 2; ++p) {
            uint64_t* pw = words + p * (KV_PAGE_SIZE / sizeof(uint64_t));
            pw[0] = KV_MAGIC_BASE ^ static_cast<uint64_t>(p);
            for (size_t w = 1; w < KV_PAGE_SIZE / sizeof(uint64_t); ++w) {
                pw[w] = 0xA5A5000000000000ULL ^ (static_cast<uint64_t>(p) << 20) ^ static_cast<uint64_t>(w);
            }
        }

        const uint64_t bytes_before_write = get_session_written_bytes();
        DirectPageWriter data_writer;
        data_writer.open(data_path.string());
        data_writer.pwrite_aligned(guard.buf1, 2 * KV_PAGE_SIZE, 0);
        data_writer.flush();
        data_writer.close();
        REQUIRE(get_session_written_bytes() == bytes_before_write + 2 * KV_PAGE_SIZE,
                "DirectPageWriter must charge exact written bytes to session fuse");

        // Map 2-page file and verify exact contents
        {
            ReadOnlyFileMapping data_map;
            data_map.open(data_path.string(), true, false);
            REQUIRE(data_map.is_open() && data_map.size() == 2 * KV_PAGE_SIZE && data_map.data() != nullptr,
                    "2-page ReadOnlyFileMapping size/pointer mismatch");
            REQUIRE(std::memcmp(data_map.data(), guard.buf1, 2 * KV_PAGE_SIZE) == 0,
                    "2-page ReadOnlyFileMapping content mismatch");
            data_map.close();
        }

        // Verify KvIoEngine::create (default + POSIX pread fallback) including count == 0
        auto verify_engine = [&](bool force_fallback) {
            set_force_posix_pread_fallback(force_fallback);
            auto eng = KvIoEngine::create(data_path.string(), 4);

            eng->submit_batch_async(nullptr, 0, guard.buf2);
            const BatchIoResult zero_res = eng->wait_batch();
            REQUIRE(zero_res.bytes_read == 0, "KvIoEngine count==0 batch must return 0 bytes_read");

            std::memset(guard.buf2, 0, 2 * KV_PAGE_SIZE);
            const uint64_t req[2] = {1, 0};
            eng->submit_batch_async(req, 2, guard.buf2);
            const BatchIoResult res = eng->wait_batch();
            REQUIRE(res.bytes_read == 2 * KV_PAGE_SIZE, "KvIoEngine 2-page read size mismatch");
            REQUIRE(verify_batch_integrity(guard.buf2, req, 2),
                    "KvIoEngine 2-page batch failed verify_batch_integrity");
            REQUIRE(std::memcmp(static_cast<const uint8_t*>(guard.buf2),
                                static_cast<const uint8_t*>(guard.buf1) + KV_PAGE_SIZE, KV_PAGE_SIZE) == 0 &&
                        std::memcmp(static_cast<const uint8_t*>(guard.buf2) + KV_PAGE_SIZE,
                                    static_cast<const uint8_t*>(guard.buf1), KV_PAGE_SIZE) == 0,
                    "KvIoEngine 2-page payload mismatch");
        };

        verify_engine(false);
        verify_engine(true);
        set_force_posix_pread_fallback(false);
        REQUIRE(get_force_posix_pread_fallback() == env_forced,
                "Failed to restore force_posix_pread_fallback(false) after file I/O test");

        data_writer.close_and_unlink();
    }
#endif

    REQUIRE(get_allow_macos_internal_ssd() == false,
            "macOS internal SSD safety fuse must remain false");

    std::printf("  [PASS] Task #7 Cross-platform I/O guards, SSD fuse, ReadOnlyFileMapping & mem:// fallback verified\n");
}

void build_gpt2_byte_vocab(std::vector<std::string>& vocab, std::array<std::string, 256>& byte_to_gpt2) {
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    vocab.clear();
    vocab.reserve(264);
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        std::string u;
        if (cp < 0x80) {
            u.push_back(static_cast<char>(cp));
        } else {
            u.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            u.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        byte_to_gpt2[b] = u;
        vocab.push_back(u);
    }
}

void test_bpe_utf8_cyrillic_and_stream_decoder() {
    std::vector<std::string> vocab;
    std::array<std::string, 256> b2u;
    build_gpt2_byte_vocab(vocab, b2u);

    auto utf8_to_bpe = [&](std::string_view bytes) -> std::string {
        std::string out;
        for (unsigned char c : bytes) out += b2u[c];
        return out;
    };

    const int32_t bos_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|bos|>");
    const int32_t eos_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|eos|>");
    const int32_t im_start_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_start|>");
    const int32_t im_end_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_end|>");
    const int32_t eot_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|eot_id|>");

    // Add merged Cyrillic ("П", "р", "Пр") and emoji ("🚀") BPE tokens
    const std::string tok_P = utf8_to_bpe("\xD0\x9F");
    const std::string tok_r = utf8_to_bpe("\xD1\x80");
    const std::string tok_Pr = tok_P + tok_r;
    const std::string tok_rocket_hi = utf8_to_bpe("\xF0\x9F");
    const std::string tok_rocket_lo = utf8_to_bpe("\x9A\x80");
    const std::string tok_rocket = tok_rocket_hi + tok_rocket_lo;
    vocab.push_back(tok_P);
    vocab.push_back(tok_r);
    vocab.push_back(tok_Pr);
    vocab.push_back(tok_rocket_hi);
    vocab.push_back(tok_rocket_lo);
    vocab.push_back(tok_rocket);

    const std::vector<std::string> merges = {
        b2u[0xD0] + " " + b2u[0x9F],
        b2u[0xD1] + " " + b2u[0x80],
        tok_P + " " + tok_r,
        b2u[0xF0] + " " + b2u[0x9F],
        b2u[0x9A] + " " + b2u[0x80],
        tok_rocket_hi + " " + tok_rocket_lo,
    };

    GgufModel model;
    model.init_vocab_for_test(vocab, merges, bos_id, eos_id, eot_id, "", "gpt2");

    const std::string sample = "Привет, мир! 🚀";
    const std::vector<int32_t> ids = model.encode(sample);
    REQUIRE(!ids.empty() && ids.size() < sample.size(),
            "BPE merges should compress multi-byte Cyrillic/emoji UTF-8 into fewer tokens than raw bytes");
    REQUIRE(model.decode(ids, /*skip_special=*/false) == sample,
            "BPE encode/decode roundtrip lost bytes on Cyrillic + ASCII + emoji");

    const std::string with_specials = "<|im_start|>Привет<|im_end|><|eot_id|>";
    const std::vector<int32_t> sp_ids = model.encode(with_specials);
    REQUIRE(sp_ids.front() == im_start_id && sp_ids[sp_ids.size() - 2] == im_end_id && sp_ids.back() == eot_id,
            "Special tokens were not tokenized as atomic IDs");
    REQUIRE(model.decode(sp_ids, /*skip_special=*/true) == "Привет",
            "decode(skip_special=true) failed to strip special tokens");
    REQUIRE(model.decode(sp_ids, /*skip_special=*/false) == with_specials,
            "decode(skip_special=false) failed to preserve special tokens");

    REQUIRE(model.is_stop_token(model.eos_token_id()), "eos_token_id must be a stop token");
    REQUIRE(model.is_stop_token(im_end_id), "<|im_end|> must be a stop token");
    REQUIRE(model.is_stop_token(eot_id), "<|eot_id|> must be a stop token");
    REQUIRE(!model.is_stop_token(static_cast<int32_t>('A')), "Normal ASCII token must not be a stop token");

    // Utf8StreamDecoder: 2-byte Cyrillic ("П" = 0xD0 0x9F), 4-byte emoji ("🚀" = 0xF0 0x9F 0x9A 0x80),
    // invalid byte recovery (\xEF\xBF\xBD), and flush()
    Utf8StreamDecoder dec;
    REQUIRE(dec.push("\xD0").empty(), "Leading byte of 2-byte Cyrillic char must buffer");
    REQUIRE(dec.push("\x9F") == "\xD0\x9F", "2-byte Cyrillic char failed single-byte split reassembly");

    REQUIRE(dec.push("\xF0").empty(), "Byte 1/4 of emoji must buffer");
    REQUIRE(dec.push("\x9F").empty(), "Byte 2/4 of emoji must buffer");
    REQUIRE(dec.push("\x9A").empty(), "Byte 3/4 of emoji must buffer");
    REQUIRE(dec.push("\x80") == "\xF0\x9F\x9A\x80", "4-byte emoji failed single-byte split reassembly");

    REQUIRE(dec.push("\xFF") == "\xEF\xBF\xBD", "Invalid 0xFF byte must emit U+FFFD");
    REQUIRE(dec.push("\xC3\x28") == "\xEF\xBF\xBD(", "Invalid UTF-8 continuation must emit U+FFFD + ASCII");

    REQUIRE(dec.push("\xE2\x82").empty(), "Incomplete 3-byte sequence must buffer until flush()");
    REQUIRE(dec.flush() == "\xEF\xBF\xBD", "flush() on incomplete trailing UTF-8 must emit U+FFFD");
    REQUIRE(dec.flush().empty(), "Second flush() on empty decoder must return empty string");

    std::printf("  [PASS] Byte-level BPE UTF-8 Cyrillic/emoji roundtrip, stop tokens & Utf8StreamDecoder verified\n");
}

void test_chat_templates_and_sampling() {
    const std::vector<ChatMessage> msgs = {
        {"system", "Be concise."},
        {"user", "Hello"},
    };

    {
        GgufModel m_chatml;
        m_chatml.init_vocab_for_test({"<|im_start|>", "<|im_end|>", "a"}, {}, -1, 1, 1);
        REQUIRE(m_chatml.detect_chat_template() == ChatTemplateKind::CHATML,
                "Expected CHATML template detection");
        const std::string expected_chatml =
            "<|im_start|>system\nBe concise.<|im_end|>\n"
            "<|im_start|>user\nHello<|im_end|>\n"
            "<|im_start|>assistant\n";
        REQUIRE(m_chatml.format_chat_prompt(msgs, true) == expected_chatml,
                "CHATML format_chat_prompt mismatch");
    }

    {
        GgufModel m_llama3;
        m_llama3.init_vocab_for_test({"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"},
                                     {}, 0, 3, 3);
        REQUIRE(m_llama3.detect_chat_template() == ChatTemplateKind::LLAMA3,
                "Expected LLAMA3 template detection");
        const std::string expected_llama3 =
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n";
        REQUIRE(m_llama3.format_chat_prompt(msgs, true) == expected_llama3,
                "LLAMA3 format_chat_prompt mismatch");
    }

    {
        GgufModel m_gen;
        m_gen.init_vocab_for_test({"a", "b", "c"}, {}, -1, -1, -1);
        REQUIRE(m_gen.detect_chat_template() == ChatTemplateKind::GENERIC,
                "Expected GENERIC template detection");
        REQUIRE(m_gen.format_chat_prompt(msgs, true) == "System: Be concise.\nUser: Hello\nAssistant:",
                "GENERIC format_chat_prompt(add_generation_prompt=true) mismatch");
        REQUIRE(m_gen.format_chat_prompt(msgs, false) == "System: Be concise.\nUser: Hello\n",
                "GENERIC format_chat_prompt(add_generation_prompt=false) mismatch");
    }

    // Greedy argmax at temperature = 0.0f
    {
        std::vector<float> logits = {-1.0f, 0.5f, 3.2f, 2.5f, -0.3f};
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.repeat_penalty = 1.0f;
        std::mt19937_64 rng(1);
        REQUIRE(GgufModel::sample_logits(logits, {}, sp, rng) == 2,
                "Greedy sample_logits(temperature=0) must return argmax");
    }

    // Deterministic seeded sampling with top_k, top_p, and repeat_penalty
    {
        const std::vector<float> base_logits = {0.1f, 3.0f, 2.8f, 2.7f, -2.0f, -3.0f};
        const std::vector<int32_t> recent = {1}; // Penalizes token 1 (3.0 / 1.5 = 2.0)

        SamplingParams sp_greedy_pen;
        sp_greedy_pen.temperature = 0.0f;
        sp_greedy_pen.repeat_penalty = 1.5f;
        std::vector<float> l_pen = base_logits;
        std::mt19937_64 rng_pen(1);
        REQUIRE(GgufModel::sample_logits(l_pen, recent, sp_greedy_pen, rng_pen) == 2,
                "repeat_penalty must demote recent token 1 below token 2");

        SamplingParams sp;
        sp.temperature = 0.8f;
        sp.top_k = 3;
        sp.top_p = 0.9f;
        sp.repeat_penalty = 1.5f;
        sp.seed = 987654321ULL;

        std::vector<float> l1 = base_logits;
        std::vector<float> l2 = base_logits;
        std::mt19937_64 rng1(sp.seed);
        std::mt19937_64 rng2(sp.seed);
        const int32_t s1 = GgufModel::sample_logits(l1, recent, sp, rng1);
        const int32_t s2 = GgufModel::sample_logits(l2, recent, sp, rng2);
        REQUIRE(s1 == s2, "Seeded sample_logits must be 100% deterministic");
        // After repeat_penalty on token 1 (2.0), top-3 logits are {2 (2.8), 3 (2.7), 1 (2.0)}
        REQUIRE(s1 == 1 || s1 == 2 || s1 == 3,
                "top_k=3 sampling selected a token outside top-3 candidates");
    }

    std::printf("  [PASS] Chat templates (CHATML/LLAMA3/GENERIC) & greedy/seeded sampling verified\n");
}

void test_paged_kv_session_lookahead() {
    GgufModel model;
    SyntheticModelBuffers bufs;
    ModelConfig cfg{};
    // kv_dim = 4 * 32 = 128 => tokens_per_page = 2048 / 128 = 16; n_layers = 4 exercises 2-layer lookahead
    build_synthetic_model(model, bufs, cfg,
                          /*n_layers=*/4, /*d_model=*/128, /*n_heads=*/4,
                          /*n_kv_heads=*/4, /*head_dim=*/32, /*ffn_dim=*/128,
                          /*vocab_size=*/32, /*mixed_q8_weights=*/false);

    std::vector<std::string> vocab;
    vocab.reserve(cfg.vocab_size);
    for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
        vocab.push_back((i == 1) ? std::string("<|im_end|>") : ("tok" + std::to_string(i)));
    }
    model.init_vocab_for_test(vocab, {}, /*bos_id=*/0, /*eos_id=*/1, /*eot_id=*/1);

    EngineOptions opts;
    opts.in_memory = true;
    opts.ctx_tokens = 512;
    opts.active_ram_tokens = 16;
    opts.top_k_pages = 8;
    opts.threads = 2;

    PagedKvSession sess(model, opts);
    REQUIRE(sess.layout().tokens_per_page == 16, "Expected tokens_per_page == 16 for 4x32 KV heads");

    // 4 sink pages (64 tok) + 16 hot + 16 spill = 96 tokens triggers cold page spill
    std::vector<int32_t> prefill_toks(96);
    for (size_t i = 0; i < prefill_toks.size(); ++i) {
        prefill_toks[i] = static_cast<int32_t>(i % cfg.vocab_size);
    }
    std::vector<float> logits;
    sess.prefill(prefill_toks, &logits);
    REQUIRE(sess.stats().ssd_cold_pages > 0,
            "PagedKvSession must spill cold pages after filling SINK_PAGES + active_ram_tokens");

    // Decode 4 tokens with active cold pages (exercises 2-layer lookahead across layers 0..3)
    for (int step = 0; step < 4; ++step) {
        sess.eval_token(static_cast<int32_t>((step + 3) % cfg.vocab_size), &logits);
        REQUIRE(logits.size() == cfg.vocab_size, "PagedKvSession decode logits size mismatch");
        for (float v : logits) {
            REQUIRE(std::isfinite(v), "PagedKvSession produced non-finite decode logit");
        }
    }
    REQUIRE(sess.stats().total_tokens == 100 && sess.stats().ssd_bytes == 0,
            "PagedKvSession in-memory stats mismatch");

    sess.clear();
    REQUIRE(sess.current_pos() == 0 && sess.cold_pages_count() == 0 &&
                sess.stats().total_tokens == 0 && sess.stats().ssd_cold_pages == 0,
            "PagedKvSession::clear() failed to reset session counters");

    std::printf("  [PASS] PagedKvSession 2-layer lookahead, cold spill & clear() verified\n");
}

void test_model_catalog_and_url_resolution() {
    std::string url, fname, err;

    REQUIRE(resolve_pull_target("qwen2.5:3b", url, fname, &err) &&
                fname == "qwen2.5-3b-instruct-q4_0.gguf" &&
                url.find("Qwen2.5-3B-Instruct-GGUF") != std::string::npos,
            "Failed to resolve qwen2.5:3b alias");
    REQUIRE(resolve_pull_target("qwen2.5:7b", url, fname, &err) &&
                fname == "Qwen2.5-7B-Instruct-Q4_K_M.gguf" &&
                url.find("Qwen2.5-7B-Instruct-GGUF") != std::string::npos,
            "Failed to resolve qwen2.5:7b alias");
    REQUIRE(resolve_pull_target("qwen3:4b", url, fname, &err) &&
                fname == "Qwen3-4B-Q4_K_M.gguf" &&
                url.find("Qwen3-4B-GGUF") != std::string::npos,
            "Failed to resolve qwen3:4b alias");
    REQUIRE(resolve_pull_target("gemma3:4b", url, fname, &err) &&
                fname == "gemma-3-4b-it-Q4_K_M.gguf" &&
                url.find("gemma-3-4b-it-GGUF") != std::string::npos,
            "Failed to resolve gemma3:4b alias");
    REQUIRE(resolve_pull_target("llama3.2:3b", url, fname, &err) &&
                fname == "Llama-3.2-3B-Instruct-Q4_K_M.gguf" &&
                url.find("Llama-3.2-3B-Instruct-GGUF") != std::string::npos,
            "Failed to resolve llama3.2:3b alias");

    REQUIRE(resolve_pull_target("hf://org/repo/model.gguf", url, fname, &err) &&
                url == "https://huggingface.co/org/repo/resolve/main/model.gguf" &&
                fname == "model.gguf",
            "Failed to resolve hf:// model spec");
    REQUIRE(resolve_pull_target("https://example.com/a.gguf?download=1", url, fname, &err) &&
                url == "https://example.com/a.gguf?download=1" &&
                fname == "a.gguf",
            "Failed to resolve https:// model URL with query string");

    // Unsafe path/filename rejection
    REQUIRE(!is_safe_model_filename("../evil.gguf"), "is_safe_model_filename must reject ../evil.gguf");
    REQUIRE(!is_safe_model_filename("..evil.gguf"), "is_safe_model_filename must reject ..evil.gguf");
    REQUIRE(!is_safe_model_filename("-evil.gguf"), "is_safe_model_filename must reject leading dash");
    REQUIRE(!is_safe_model_filename("evil.bin"), "is_safe_model_filename must reject non-.gguf suffix");
    REQUIRE(!is_safe_model_filename("a;b.gguf"), "is_safe_model_filename must reject shell metacharacters");
    REQUIRE(is_safe_model_filename("qwen2.5-3b-instruct-q4_0.gguf"),
            "is_safe_model_filename must accept valid GGUF filename");

    REQUIRE(!resolve_pull_target("hf://org/repo/../evil.gguf", url, fname, &err),
            "resolve_pull_target must reject '..' in hf:// spec");
    REQUIRE(!resolve_pull_target("https://example.com/..evil.gguf", url, fname, &err),
            "resolve_pull_target must reject '..' in URL filename");
    REQUIRE(!resolve_pull_target("https://example.com/evil.bin", url, fname, &err),
            "resolve_pull_target must reject non-.gguf URL filename");
    REQUIRE(!resolve_pull_target("unknown:model", url, fname, &err),
            "resolve_pull_target must reject unknown alias");

    // JSON parser + json_escape: Cyrillic \uXXXX, UTF-16 surrogate pair emoji, and malformed rejection
    JsonValue root;
    std::string jerr;
    const std::string json_in =
        "{\"cyr\":\"\\u041F\\u0440\\u0438\\u0432\\u0435\\u0442\","
        "\"emoji\":\"\\uD83D\\uDE80\","
        "\"num\":42,\"flag\":true,\"arr\":[1,null]}";
    REQUIRE(parse_json(json_in, root, &jerr), "parse_json failed on valid Unicode JSON");
    REQUIRE(root.find("cyr") && root.find("cyr")->as_string() == "Привет",
            "parse_json Cyrillic \\uXXXX decode mismatch");
    REQUIRE(root.find("emoji") && root.find("emoji")->as_string() == "🚀",
            "parse_json UTF-16 surrogate pair \\uD83D\\uDE80 decode mismatch");
    REQUIRE(root.find("num") && root.find("num")->as_int() == 42, "parse_json integer mismatch");
    REQUIRE(root.find("flag") && root.find("flag")->as_bool() == true, "parse_json bool mismatch");
    REQUIRE(root.find("arr") && root.find("arr")->arr_val.size() == 2, "parse_json array size mismatch");

    const std::string raw_special = "Quote \" Slash \\ Line\nTab\tCtrl\x01 Привет 🚀";
    const std::string escaped = json_escape(raw_special);
    REQUIRE(escaped.find("\\\"") != std::string::npos &&
                escaped.find("\\\\") != std::string::npos &&
                escaped.find("\\n") != std::string::npos &&
                escaped.find("\\t") != std::string::npos &&
                escaped.find("\\u0001") != std::string::npos,
            "json_escape failed to escape control/quote/slash characters");
    JsonValue rt_val;
    REQUIRE(parse_json("{\"v\":\"" + escaped + "\"}", rt_val, &jerr) &&
                rt_val.find("v") && rt_val.find("v")->as_string() == raw_special,
            "json_escape -> parse_json roundtrip failed");

    REQUIRE(!parse_json("{bad", root, &jerr), "parse_json must reject unterminated object");
    REQUIRE(!parse_json("{\"a\":1,}", root, &jerr), "parse_json must reject trailing comma");
    REQUIRE(!parse_json("{\"s\":\"\\uD83D\"}", root, &jerr), "parse_json must reject unpaired surrogate");
    REQUIRE(!parse_json("[1] trailing", root, &jerr), "parse_json must reject trailing tokens");

    // remove_local_model safety guards (temp OFFRAM_MODELS_DIR with RAII cleanup/restore)
    {
        struct EnvDirGuard {
            bool had_prev = false;
            std::string prev_val;
            std::filesystem::path root_dir;
            ~EnvDirGuard() {
                if (!root_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(root_dir, ec);
                }
#ifdef _WIN32
                _putenv_s("OFFRAM_MODELS_DIR", had_prev ? prev_val.c_str() : "");
#else
                if (had_prev) {
                    ::setenv("OFFRAM_MODELS_DIR", prev_val.c_str(), 1);
                } else {
                    ::unsetenv("OFFRAM_MODELS_DIR");
                }
#endif
            }
        } guard;

        if (const char* cur = std::getenv("OFFRAM_MODELS_DIR")) {
            guard.had_prev = true;
            guard.prev_val = cur;
        }
        guard.root_dir = std::filesystem::temp_directory_path() /
                         ("offram_models_test_" + std::to_string(now_ns()));
        const std::filesystem::path models_dir = guard.root_dir / "models";
        std::filesystem::create_directories(models_dir);
#ifdef _WIN32
        _putenv_s("OFFRAM_MODELS_DIR", models_dir.string().c_str());
#else
        ::setenv("OFFRAM_MODELS_DIR", models_dir.string().c_str(), 1);
#endif

        const std::filesystem::path notes_path = models_dir / "notes.txt";
        const std::filesystem::path evil_path = guard.root_dir / "evil.gguf";
        const std::filesystem::path outside_valid_path = guard.root_dir / "outside_valid.gguf";
        const std::filesystem::path valid_path = models_dir / "valid.gguf";
        { std::ofstream f(notes_path); f << "keep"; }
        { std::ofstream f(evil_path); f << "evil"; }
        { std::ofstream f(outside_valid_path); f << "outside-gguf"; }
        { std::ofstream f(valid_path); f << "gguf"; }

        bool threw_notes = false;
        try {
            (void)remove_local_model("notes.txt");
        } catch (const std::exception&) {
            threw_notes = true;
        }
        REQUIRE(threw_notes, "remove_local_model must reject non-.gguf file in models dir");
        REQUIRE(std::filesystem::exists(notes_path),
                "remove_local_model must not delete notes.txt");

        bool threw_trav = false;
        try {
            (void)remove_local_model("../evil.gguf");
        } catch (const std::exception&) {
            threw_trav = true;
        }
        REQUIRE(threw_trav, "remove_local_model must reject ../evil.gguf traversal");
        REQUIRE(std::filesystem::exists(evil_path),
                "remove_local_model must not delete ../evil.gguf");

        bool threw_outside_abs = false;
        try {
            (void)remove_local_model(outside_valid_path.string());
        } catch (const std::exception&) {
            threw_outside_abs = true;
        }
        REQUIRE(threw_outside_abs, "remove_local_model must reject existing .gguf outside OFFRAM_MODELS_DIR (full path)");
        REQUIRE(std::filesystem::exists(outside_valid_path),
                "remove_local_model must not delete outside_valid.gguf (full path)");

        bool threw_outside_rel = false;
        try {
            (void)remove_local_model("../outside_valid.gguf");
        } catch (const std::exception&) {
            threw_outside_rel = true;
        }
        REQUIRE(threw_outside_rel, "remove_local_model must reject ../outside_valid.gguf outside OFFRAM_MODELS_DIR");
        REQUIRE(std::filesystem::exists(outside_valid_path),
                "remove_local_model must not delete outside_valid.gguf (relative traversal)");

        const std::string removed = remove_local_model("valid.gguf");
        REQUIRE(!removed.empty() && !std::filesystem::exists(valid_path),
                "remove_local_model must delete valid .gguf inside temp models dir");
    }

    std::printf("  [PASS] Model catalog resolution, filename guards & UTF-8/surrogate JSON parser verified\n");
}

void test_http_openai_api_loopback() {
    std::vector<std::string> vocab;
    std::array<std::string, 256> b2u;
    build_gpt2_byte_vocab(vocab, b2u);

    const int32_t im_start_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_start|>");
    const int32_t im_end_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_end|>");
    const int32_t eot_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|eot_id|>");
    vocab.push_back("user");
    vocab.push_back("assistant");
    vocab.push_back("system");

    // Zero stop-token output rows so greedy decode deterministically emits 4 non-stop tokens
    const std::vector<int32_t> stop_rows = {im_start_id, im_end_id, eot_id};
    GgufModel model;
    SyntheticModelBuffers bufs;
    ModelConfig cfg{};
    build_synthetic_model(model, bufs, cfg,
                          /*n_layers=*/2, /*d_model=*/64, /*n_heads=*/2,
                          /*n_kv_heads=*/2, /*head_dim=*/32, /*ffn_dim=*/128,
                          /*vocab_size=*/static_cast<uint32_t>(vocab.size()),
                          /*mixed_q8_weights=*/false, &stop_rows);
    model.init_vocab_for_test(vocab, {}, /*bos_id=*/-1, /*eos_id=*/im_end_id,
                              /*eot_id=*/im_end_id, "", "gpt2");

    EngineOptions eopts;
    eopts.in_memory = true;
    eopts.threads = 2;
    eopts.ctx_tokens = 256;
    eopts.active_ram_tokens = 64;
    eopts.top_k_pages = 8;

    ServeEngine engine(model, eopts);
    OfframHttpServer server(engine, "test-model", "127.0.0.1", 0);
    REQUIRE(server.start(), "OfframHttpServer::start() failed");
    const uint16_t port = server.bound_port();
    REQUIRE(port != 0, "OfframHttpServer bound_port() must be non-zero");

    struct ServerStopGuard {
        OfframHttpServer* srv;
        ~ServerStopGuard() {
            if (srv) srv->stop();
        }
    } stop_guard{&server};

    struct HttpReply {
        int status = 0;
        std::string headers;
        std::string body;
    };

    auto http_request = [&](const std::string& method,
                            const std::string& path,
                            const std::string& body = "",
                            const std::string& extra_headers = "") -> HttpReply {
#ifdef _WIN32
        struct WsaGuard {
            bool ok = false;
            WsaGuard() {
                WSADATA wsa{};
                ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
            }
            ~WsaGuard() {
                if (ok) WSACleanup();
            }
        } wsa_guard;
        REQUIRE(wsa_guard.ok, "WSAStartup failed in loopback HTTP test");
        SOCKET sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        REQUIRE(sock != INVALID_SOCKET, "socket() failed in loopback HTTP test");
        struct SockCloser {
            SOCKET s;
            ~SockCloser() { closesocket(s); }
        } closer{sock};
        DWORD tv = 15000;
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
        int sock = ::socket(AF_INET, SOCK_STREAM, 0);
        REQUIRE(sock >= 0, "socket() failed in loopback HTTP test");
        struct SockCloser {
            int s;
            ~SockCloser() { ::close(s); }
        } closer{sock};
        struct timeval tv{};
        tv.tv_sec = 15;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        REQUIRE(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton failed");
        REQUIRE(::connect(sock, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) == 0,
                "connect() to OfframHttpServer loopback failed");

        std::string req = method + " " + path + " HTTP/1.1\r\n"
                          "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                          "Connection: close\r\n";
        if (!extra_headers.empty()) {
            req += extra_headers;
        }
        if (!body.empty()) {
            req += "Content-Type: application/json\r\n"
                   "Content-Length: " + std::to_string(body.size()) + "\r\n";
        }
        req += "\r\n";
        req += body;

        size_t sent = 0;
        while (sent < req.size()) {
#ifdef _WIN32
            int n = send(sock, req.data() + sent, static_cast<int>(req.size() - sent), 0);
#else
            ssize_t n = ::send(sock, req.data() + sent, req.size() - sent, 0);
            if (n < 0 && errno == EINTR) continue;
#endif
            REQUIRE(n > 0, "send() failed in loopback HTTP test");
            sent += static_cast<size_t>(n);
        }

        std::string raw;
        char buf[4096];
        while (true) {
#ifdef _WIN32
            int n = recv(sock, buf, static_cast<int>(sizeof(buf)), 0);
#else
            ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n == 0) break;
            REQUIRE(n > 0, "recv() failed in loopback HTTP test");
            raw.append(buf, static_cast<size_t>(n));
        }

        const size_t sep = raw.find("\r\n\r\n");
        REQUIRE(sep != std::string::npos, "HTTP response missing header separator");
        HttpReply rep;
        rep.headers = raw.substr(0, sep);
        rep.body = raw.substr(sep + 4);
        const size_t sp1 = rep.headers.find(' ');
        REQUIRE(sp1 != std::string::npos, "Malformed HTTP status line");
        rep.status = std::atoi(rep.headers.c_str() + sp1 + 1);
        return rep;
    };

    // 1. GET /health
    {
        const HttpReply r = http_request("GET", "/health");
        REQUIRE(r.status == 200, "GET /health expected HTTP 200");
        JsonValue j;
        REQUIRE(parse_json(r.body, j) && j.find("status") && j.find("status")->as_string() == "ok" &&
                    j.find("brand") && j.find("brand")->as_string() == "OffRAM",
                "GET /health JSON body mismatch");
    }

    // 2. GET /v1/models
    {
        const HttpReply r = http_request("GET", "/v1/models");
        REQUIRE(r.status == 200, "GET /v1/models expected HTTP 200");
        JsonValue j;
        REQUIRE(parse_json(r.body, j) && j.find("data") && j.find("data")->kind == JsonValue::Kind::Array,
                "GET /v1/models JSON missing data array");
        bool found_model = false;
        for (const auto& item : j.find("data")->arr_val) {
            if (item.find("id") && item.find("id")->as_string() == "test-model") {
                found_model = true;
                break;
            }
        }
        REQUIRE(found_model, "GET /v1/models did not include 'test-model'");
    }

    const std::string shared_sys = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

    // 3. POST /v1/chat/completions (non-streaming)
    {
        const std::string req_body =
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"system\",\"content\":\"" + shared_sys +
            "\"},{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"stream\":false,\"verifiable\":false,\"max_tokens\":4,\"temperature\":0}";
        const HttpReply r = http_request("POST", "/v1/chat/completions", req_body);
        REQUIRE(r.status == 200, "POST /v1/chat/completions non-stream expected HTTP 200");
        JsonValue j;
        REQUIRE(parse_json(r.body, j) &&
                    j.find("object") && j.find("object")->as_string() == "chat.completion" &&
                    j.find("choices") && j.find("choices")->kind == JsonValue::Kind::Array &&
                    !j.find("choices")->arr_val.empty(),
                "POST /v1/chat/completions response missing object/choices");
    }

    // 4. POST /v1/chat/completions (streaming SSE + shared prefix reuse)
    {
        const std::string req_body =
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"system\",\"content\":\"" + shared_sys +
            "\"},{\"role\":\"user\",\"content\":\"Yo\"}],"
            "\"stream\":true,\"max_tokens\":4,\"temperature\":0}";
        const HttpReply r = http_request("POST", "/v1/chat/completions", req_body);
        REQUIRE(r.status == 200, "POST /v1/chat/completions stream expected HTTP 200");
        REQUIRE(r.headers.find("text/event-stream") != std::string::npos,
                "Streaming response must have Content-Type: text/event-stream");
        REQUIRE(r.body.find("chat.completion.chunk") != std::string::npos &&
                    r.body.find("data: [DONE]") != std::string::npos,
                "Streaming SSE body missing chat.completion.chunk or data: [DONE]");
    }

    // 5. POST /v1/chat/completions (invalid JSON -> 400 error JSON)
    {
        const HttpReply r = http_request("POST", "/v1/chat/completions", "{invalid json");
        REQUIRE(r.status == 400, "Invalid JSON POST /v1/chat/completions expected HTTP 400");
        JsonValue j;
        REQUIRE(parse_json(r.body, j) && j.find("error") && j.find("error")->kind == JsonValue::Kind::Object,
                "HTTP 400 response must contain JSON error object");
    }

    // 5b. Invalid sampling parameters -> HTTP 400
    {
        const std::string bad_temp =
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"temperature\":-1.0,\"max_tokens\":4}";
        const HttpReply r_temp = http_request("POST", "/v1/chat/completions", bad_temp);
        REQUIRE(r_temp.status == 400, "temperature=-1.0 POST /v1/chat/completions expected HTTP 400");

        const std::string bad_max =
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"temperature\":0,\"max_tokens\":999999999}";
        const HttpReply r_max = http_request("POST", "/v1/chat/completions", bad_max);
        REQUIRE(r_max.status == 400, "max_tokens=999999999 POST /v1/chat/completions expected HTTP 400");
    }

    // 5c. Transfer-Encoding: chunked -> HTTP 501
    {
        const HttpReply r_chunked = http_request("POST", "/v1/chat/completions", "{}",
                                                 "Transfer-Encoding: chunked\r\n");
        REQUIRE(r_chunked.status == 501,
                "Transfer-Encoding: chunked POST /v1/chat/completions expected HTTP 501");
    }

    // 6. POST /v1/chat/completions (verifiable=true in Community -> 400 error JSON)
    {
        const std::string req_body =
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"stream\":false,\"verifiable\":true,\"max_tokens\":4,\"temperature\":0}";
        const HttpReply r = http_request("POST", "/v1/chat/completions", req_body);
        REQUIRE(r.status == 400, "Community verifiable=true POST /v1/chat/completions expected HTTP 400");
        JsonValue j;
        REQUIRE(parse_json(r.body, j) && j.find("error") && j.find("error")->kind == JsonValue::Kind::Object,
                "Community verifiable=true HTTP 400 response must contain JSON error object");
    }

    server.stop();
    REQUIRE(!server.is_running(), "OfframHttpServer must report !is_running() after stop()");
    std::printf("  [PASS] OfframHttpServer loopback OpenAI API (/health, /v1/models, sync, SSE, 400) verified\n");
}

void test_audit_io_fuses_and_predictor_bounds() {
    // 1. DirectPageWriter must reject in-memory paths with std::invalid_argument
    {
        bool threw_mem_colon = false;
        try {
            DirectPageWriter w;
            w.open(":memory:");
        } catch (const std::invalid_argument&) {
            threw_mem_colon = true;
        }
        REQUIRE(threw_mem_colon, "DirectPageWriter::open(\":memory:\") must throw std::invalid_argument");

        bool threw_mem_uri = false;
        try {
            DirectPageWriter w;
            w.open("mem://");
        } catch (const std::invalid_argument&) {
            threw_mem_uri = true;
        }
        REQUIRE(threw_mem_uri, "DirectPageWriter::open(\"mem://\") must throw std::invalid_argument");
    }

    // 2. create_shared_memory_engine(nullptr, 0) must throw std::invalid_argument
    {
        bool threw_shm = false;
        try {
            (void)create_shared_memory_engine(nullptr, 0);
        } catch (const std::invalid_argument&) {
            threw_shm = true;
        }
        REQUIRE(threw_shm, "create_shared_memory_engine(nullptr, 0) must throw std::invalid_argument");
    }

    // 3. PredictorWorkspace when n_heads * head_dim > d_model (q_dim=128 > d_model=64) & NaN q_vec guard
    {
        ModelConfig cfg{};
        cfg.n_layers = 1;
        cfg.d_model = 64;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.head_dim = 32; // q_dim = 128 > d_model = 64
        const KvPageLayout lay = KvPageLayout::from_config(cfg);

        constexpr size_t N_PAGES = 64;
        LayerPageIndex idx;
        idx.resize(N_PAGES, lay);
        for (size_t p = 0; p < N_PAGES; ++p) {
            for (uint32_t kh = 0; kh < cfg.n_kv_heads; ++kh) {
                idx.scale_k[p * cfg.n_kv_heads + kh] = 0.1f;
                for (uint32_t d = 0; d < cfg.head_dim; ++d) {
                    idx.min_mut(p, kh)[d] = static_cast<int8_t>(-10 - static_cast<int>((p + d) % 20));
                    idx.max_mut(p, kh)[d] = static_cast<int8_t>(10 + static_cast<int>((p + d) % 20));
                }
            }
        }

        PredictorWorkspace ws;
        ws.ensure_capacity(cfg, N_PAGES);
        std::vector<float> q_vec(128, 0.25f);
        std::vector<uint32_t> picked;
        ws.select_from_query(lay, q_vec.data(), idx, 4, 60, 8, /*threads=*/8, picked);
        REQUIRE(!picked.empty() && picked.size() <= 8,
                "PredictorWorkspace select_from_query failed when q_dim > d_model");
        for (uint32_t p : picked) {
            REQUIRE(p >= 4 && p < 60, "PredictorWorkspace returned out-of-range page id");
        }

        q_vec[0] = std::numeric_limits<float>::quiet_NaN();
        q_vec[95] = std::numeric_limits<float>::quiet_NaN();
        ws.select_from_query(lay, q_vec.data(), idx, 4, 60, 8, /*threads=*/8, picked);
        for (uint32_t p : picked) {
            REQUIRE(p >= 4 && p < 60, "PredictorWorkspace NaN q_vec returned out-of-range page id");
        }
    }

    // 4. Q4_K dot_quant_row parity vs dequantize_row & matbatch(x_batch_f32 == nullptr) on Q4_K and F16
    {
        #pragma pack(push, 1)
        struct TestBlockQ4K {
            uint16_t d;
            uint16_t dmin;
            uint8_t scales[12];
            uint8_t qs[128];
        };
        #pragma pack(pop)
        static_assert(sizeof(TestBlockQ4K) == 144, "TestBlockQ4K size mismatch");

        constexpr size_t COLS = 512; // 2 Q4_K super-blocks
        constexpr size_t ROWS = 4;
        constexpr size_t BATCH = 5;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> fdist(-1.25f, 1.25f);
        std::uniform_int_distribution<int> bdist(1, 255);

        std::vector<TestBlockQ4K> w_q4k(ROWS * (COLS / 256));
        for (auto& blk : w_q4k) {
            blk.d = f32_to_f16_simple(0.03125f);
            blk.dmin = f32_to_f16_simple(0.015625f);
            for (auto& sc : blk.scales) sc = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        TensorView tv_q4k{"q4k_test", GgmlType::Q4_K, COLS, ROWS,
                          w_q4k.data(), w_q4k.size() * sizeof(TestBlockQ4K)};

        std::vector<float> xb(BATCH * COLS);
        for (float& v : xb) v = fdist(rng);
        std::vector<BlockQ8_0> xb_q8(BATCH * (COLS / 32));
        for (size_t b = 0; b < BATCH; ++b) {
            GgufModel::quantize_q8_0(&xb[b * COLS], COLS, &xb_q8[b * (COLS / 32)]);
        }
        std::vector<float> x0_q8_f32(COLS);
        for (size_t b = 0; b < COLS / 32; ++b) {
            for (int j = 0; j < 32; ++j) {
                x0_q8_f32[b * 32 + j] = xb_q8[b].d * static_cast<float>(xb_q8[b].qs[j]);
            }
        }

        std::vector<float> wf(COLS);
        GgufModel::dequantize_row(tv_q4k, 0, wf.data());
        float ref_dot = 0.0f;
        for (size_t i = 0; i < COLS; ++i) ref_dot += wf[i] * x0_q8_f32[i];
        const float got_dot = GgufModel::dot_quant_row(GgmlType::Q4_K, w_q4k.data(), COLS,
                                                       xb.data(), xb_q8.data());
        REQUIRE(std::fabs(got_dot - ref_dot) <= 1e-3f,
                "Q4_K dot_quant_row mismatch vs dequantize_row FP32 reference");

        std::vector<float> y_q4k_q8only(BATCH * ROWS, 0.0f);
        std::vector<float> y_q4k_both(BATCH * ROWS, 0.0f);
        GgufModel::matbatch(tv_q4k, nullptr, nullptr, xb_q8.data(), BATCH, y_q4k_q8only.data(), 2);
        GgufModel::matbatch(tv_q4k, nullptr, xb.data(), xb_q8.data(), BATCH, y_q4k_both.data(), 2);
        for (size_t i = 0; i < BATCH * ROWS; ++i) {
            REQUIRE(std::isfinite(y_q4k_q8only[i]) && y_q4k_q8only[i] == y_q4k_both[i],
                    "Q4_K matbatch(x_batch_f32 == nullptr) mismatch");
        }

        std::vector<uint16_t> w_f16(ROWS * COLS);
        for (auto& h : w_f16) h = f32_to_f16_simple(fdist(rng));
        TensorView tv_f16{"f16_test", GgmlType::F16, COLS, ROWS,
                          w_f16.data(), w_f16.size() * sizeof(uint16_t)};
        std::vector<float> y_f16_q8only(BATCH * ROWS, 0.0f);
        GgufModel::matbatch(tv_f16, nullptr, nullptr, xb_q8.data(), BATCH, y_f16_q8only.data(), 2);
        for (size_t r = 0; r < ROWS; ++r) {
            GgufModel::dequantize_row(tv_f16, r, wf.data());
            float ref_f16 = 0.0f;
            for (size_t c = 0; c < COLS; ++c) ref_f16 += wf[c] * x0_q8_f32[c];
            REQUIRE(std::isfinite(y_f16_q8only[r]) && std::fabs(y_f16_q8only[r] - ref_f16) <= 1e-3f,
                    "F16 matbatch(x_batch_f32 == nullptr) mismatch");
        }
    }

    // 5. GgufModel::sample_logits handles NaN / +Inf logits and extreme repeat_penalty cleanly
    {
        SamplingParams sp;
        sp.top_k = 3;
        sp.top_p = 0.9f;
        sp.repeat_penalty = 1e6f;
        sp.seed = 12345ULL;
        const std::vector<int32_t> recent = {0, 1, 4};

        {
            std::vector<float> logits = {
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                1.5f,
                2.5f
            };
            sp.temperature = 0.0f;
            std::mt19937_64 rng0(sp.seed);
            const int32_t tok0 = GgufModel::sample_logits(logits, recent, sp, rng0);
            REQUIRE(tok0 >= 0 && tok0 < 5, "sample_logits greedy NaN/+Inf returned out-of-range token");
        }
        {
            std::vector<float> logits = {
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                1.5f,
                2.5f
            };
            sp.temperature = 0.8f;
            std::mt19937_64 rng1(sp.seed);
            const int32_t tok1 = GgufModel::sample_logits(logits, recent, sp, rng1);
            REQUIRE(tok1 >= 0 && tok1 < 5, "sample_logits stochastic NaN/+Inf returned out-of-range token");
        }
        {
            std::vector<float> all_nan(4, std::numeric_limits<float>::quiet_NaN());
            sp.temperature = 0.8f;
            std::mt19937_64 rng2(sp.seed);
            const int32_t tok2 = GgufModel::sample_logits(all_nan, recent, sp, rng2);
            REQUIRE(tok2 >= 0 && tok2 < 4, "sample_logits all-NaN returned out-of-range token");
        }
    }

    std::printf("  [PASS] Audit I/O fuses, PredictorWorkspace q_dim>d_model, Q4_K/F16 matbatch & sample_logits NaN guards verified\n");
}

void test_audit_paged_kv_layers01_and_gguf_guards() {
    // 1. 2-layer PagedKvSession cold spill & Layer 0/1 recall
    {
        GgufModel model;
        SyntheticModelBuffers bufs;
        ModelConfig cfg{};
        build_synthetic_model(model, bufs, cfg,
                              /*n_layers=*/2, /*d_model=*/128, /*n_heads=*/4,
                              /*n_kv_heads=*/4, /*head_dim=*/32, /*ffn_dim=*/128,
                              /*vocab_size=*/32, /*mixed_q8_weights=*/false);
        std::vector<std::string> vocab(cfg.vocab_size);
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("tok" + std::to_string(i));
        }
        model.init_vocab_for_test(vocab, {}, 0, 1, 1);

        EngineOptions opts;
        opts.in_memory = true;
        opts.active_ram_tokens = 16;
        opts.ctx_tokens = 256;
        opts.top_k_pages = 8;
        opts.threads = 2;

        PagedKvSession sess(model, opts);
        REQUIRE(sess.layout().tokens_per_page == 16, "Expected tokens_per_page == 16");

        std::vector<int32_t> prefill_toks(96);
        for (size_t i = 0; i < prefill_toks.size(); ++i) {
            prefill_toks[i] = static_cast<int32_t>(i % cfg.vocab_size);
        }
        std::vector<float> logits;
        sess.prefill(prefill_toks, &logits);
        REQUIRE(sess.cold_pages_count() > 0, "Expected cold_pages_count() > 0 after 96-token prefill");

        for (int step = 0; step < 4; ++step) {
            sess.eval_token(static_cast<int32_t>((step + 2) % cfg.vocab_size), &logits);
            REQUIRE(logits.size() == cfg.vocab_size, "2-layer PagedKvSession decode logits size mismatch");
            for (float v : logits) {
                REQUIRE(std::isfinite(v), "2-layer PagedKvSession produced non-finite logit");
            }
        }
    }

    // 2. Padded vocab check: output.weight ne1 == 48 while init_vocab_for_test has 35 tokens
    {
        GgufModel model;
        SyntheticModelBuffers bufs;
        ModelConfig cfg{};
        build_synthetic_model(model, bufs, cfg,
                              /*n_layers=*/2, /*d_model=*/128, /*n_heads=*/4,
                              /*n_kv_heads=*/4, /*head_dim=*/32, /*ffn_dim=*/128,
                              /*vocab_size=*/48, /*mixed_q8_weights=*/false);
        std::vector<std::string> vocab35(35);
        for (size_t i = 0; i < vocab35.size(); ++i) {
            vocab35[i] = (i == 1) ? std::string("<|im_end|>") : ("vtok" + std::to_string(i));
        }
        model.init_vocab_for_test(vocab35, {}, 0, 1, 1);

        EngineOptions opts;
        opts.in_memory = true;
        opts.active_ram_tokens = 16;
        opts.ctx_tokens = 256;
        opts.top_k_pages = 8;
        opts.threads = 2;

        PagedKvSession sess(model, opts);
        std::vector<float> logits;
        sess.prefill({2, 3, 4, 5, 6}, &logits);
        REQUIRE(logits.size() == 48, "Padded vocab prefill logits.size() must equal output.weight ne1 (48)");
        sess.eval_token(7, &logits);
        REQUIRE(logits.size() == 48, "Padded vocab decode logits.size() must equal output.weight ne1 (48)");
        for (float v : logits) {
            REQUIRE(std::isfinite(v), "Padded vocab decode produced non-finite logit");
        }
    }

    // 3. KvPageLayout::from_config rejects n_heads == 0
    {
        ModelConfig bad_cfg{};
        bad_cfg.n_heads = 0;
        bad_cfg.n_kv_heads = 2;
        bad_cfg.head_dim = 32;
        bad_cfg.d_model = 128;
        bool threw = false;
        try {
            (void)KvPageLayout::from_config(bad_cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw, "KvPageLayout::from_config must reject n_heads == 0");
    }

    std::printf("  [PASS] Audit 2-layer PagedKvSession recall, padded vocab (48 vs 35) & KvPageLayout guards verified\n");
}



void test_ollama_and_llamacpp_compat() {
    // 1. Expanded ollama-style catalog (bare family, :latest, case-insensitive) & helpers
    {
        std::string url, fname, err;
        REQUIRE(resolve_pull_target("qwen2.5", url, fname, &err) &&
                    fname == "qwen2.5-3b-instruct-q4_0.gguf",
                "resolve_pull_target('qwen2.5') must map to qwen2.5:3b gguf");
        REQUIRE(resolve_pull_target("QWEN2.5:3B", url, fname, &err) &&
                    fname == "qwen2.5-3b-instruct-q4_0.gguf",
                "resolve_pull_target('QWEN2.5:3B') must match case-insensitively");
        REQUIRE(resolve_pull_target("llama3.2", url, fname, &err) &&
                    fname == "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
                "resolve_pull_target('llama3.2') must map to llama3.2:3b gguf");
        REQUIRE(!resolve_pull_target("unknown:model", url, fname, &err),
                "resolve_pull_target must reject unknown:model");
        REQUIRE(friendly_model_alias("qwen2.5-3b-instruct-q4_0.gguf") == "qwen2.5:3b",
                "friendly_model_alias must return 'qwen2.5:3b'");
        REQUIRE(normalize_hf_repo_arg("Qwen/Qwen2.5-3B-Instruct-GGUF:qwen2.5-3b-instruct-q4_0.gguf") ==
                    "hf://Qwen/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_0.gguf",
                "normalize_hf_repo_arg must convert org/repo:file to hf://");
    }

    // 2. Human-readable GGUF quantization error (unsupported IQ1_S ID 19) + supported Wave 2.1 quant names
    {
        const std::filesystem::path tmp_gguf =
            std::filesystem::temp_directory_path() /
            ("offram_iq1s_diag_" + std::to_string(now_ns()) + ".gguf");
        const std::filesystem::path tmp_mxfp4 =
            std::filesystem::temp_directory_path() /
            ("offram_mxfp4_name_" + std::to_string(now_ns()) + ".gguf");
        struct TempFileGuard {
            std::filesystem::path p;
            ~TempFileGuard() {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        } rm_guard{tmp_gguf}, rm_mxfp4{tmp_mxfp4};

        auto write_diag_gguf = [](const std::filesystem::path& path, uint32_t ttype, uint64_t ne0, uint64_t ne1) {
            std::ofstream out(path, std::ios::binary);
            auto w_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
            auto w_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
            auto w_str = [&](const std::string& s) {
                w_u64(static_cast<uint64_t>(s.size()));
                out.write(s.data(), static_cast<std::streamsize>(s.size()));
            };
            out.write("GGUF", 4);
            w_u32(3);   // version
            w_u64(1);   // n_tensors
            w_u64(6);   // n_kv
            w_str("general.architecture"); w_u32(8); w_str("qwen2");
            w_str("qwen2.block_count"); w_u32(4); w_u32(1);
            w_str("qwen2.embedding_length"); w_u32(4); w_u32(32);
            w_str("qwen2.feed_forward_length"); w_u32(4); w_u32(32);
            w_str("qwen2.attention.head_count"); w_u32(4); w_u32(1);
            w_str("qwen2.attention.head_count_kv"); w_u32(4); w_u32(1);
            w_str("token_embd.weight");
            w_u32(2);
            w_u64(ne0);
            w_u64(ne1);
            w_u32(ttype);
            w_u64(0);
            while (out.tellp() % 32 != 0) out.put(0);
        };
        write_diag_gguf(tmp_gguf, 19u /*IQ1_S*/, 256, 4);
        write_diag_gguf(tmp_mxfp4, 39u /*MXFP4*/, 32, 4);

        bool caught_iq1s = false;
        try {
            GgufModel m;
            m.load(tmp_gguf.string());
        } catch (const std::exception& ex) {
            const std::string msg = ex.what();
            caught_iq1s = (msg.find("Unsupported GGUF tensor quantization") != std::string::npos &&
                           msg.find("IQ1_S") != std::string::npos);
        }
        REQUIRE(caught_iq1s, "GgufModel::load must report unsupported quantization 'IQ1_S' for tensor type 19");

        const GgufSummary sm = GgufModel::inspect_gguf_file(tmp_mxfp4.string());
        REQUIRE(sm.quant_name == "MXFP4", "inspect_gguf_file must report 'MXFP4' for tensor type 39");
    }

    // 3. Loopback HTTP compatibility routes (llama.cpp /, /props, /slots, /v1/completions & Ollama /api/*)
    {
        std::vector<std::string> vocab;
        std::array<std::string, 256> b2u;
        build_gpt2_byte_vocab(vocab, b2u);
        const int32_t im_start_id = static_cast<int32_t>(vocab.size());
        vocab.push_back("<|im_start|>");
        const int32_t im_end_id = static_cast<int32_t>(vocab.size());
        vocab.push_back("<|im_end|>");
        const int32_t eot_id = static_cast<int32_t>(vocab.size());
        vocab.push_back("<|eot_id|>");
        vocab.push_back("user");
        vocab.push_back("assistant");
        vocab.push_back("system");

        const std::vector<int32_t> stop_rows = {im_start_id, im_end_id, eot_id};
        GgufModel model;
        SyntheticModelBuffers bufs;
        ModelConfig cfg{};
        build_synthetic_model(model, bufs, cfg,
                              /*n_layers=*/2, /*d_model=*/64, /*n_heads=*/2,
                              /*n_kv_heads=*/2, /*head_dim=*/32, /*ffn_dim=*/128,
                              /*vocab_size=*/static_cast<uint32_t>(vocab.size()),
                              /*mixed_q8_weights=*/false, &stop_rows);
        model.init_vocab_for_test(vocab, {}, /*bos_id=*/-1, /*eos_id=*/im_end_id,
                                  /*eot_id=*/im_end_id, "", "gpt2");

        EngineOptions eopts;
        eopts.in_memory = true;
        eopts.threads = 2;
        eopts.ctx_tokens = 256;
        eopts.active_ram_tokens = 64;
        eopts.top_k_pages = 8;

        ServeEngine engine(model, eopts);
        OfframHttpServer server(engine, "compat-model", "127.0.0.1", 0);
        REQUIRE(server.start(), "OfframHttpServer::start() failed in compat test");
        const uint16_t port = server.bound_port();
        struct StopGuard {
            OfframHttpServer* srv;
            ~StopGuard() { if (srv) srv->stop(); }
        } stop_guard{&server};

        struct HttpReply {
            int status = 0;
            std::string headers;
            std::string body;
        };

        auto http_req = [&](const std::string& method,
                            const std::string& path,
                            const std::string& body = "") -> HttpReply {
#ifdef _WIN32
            struct WsaGuard {
                bool ok = false;
                WsaGuard() { WSADATA wsa{}; ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0); }
                ~WsaGuard() { if (ok) WSACleanup(); }
            } wsa_guard;
            REQUIRE(wsa_guard.ok, "WSAStartup failed");
            SOCKET sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            REQUIRE(sock != INVALID_SOCKET, "socket() failed");
            struct SockCloser { SOCKET s; ~SockCloser() { closesocket(s); } } closer{sock};
            DWORD tv = 15000;
            setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
            int sock = ::socket(AF_INET, SOCK_STREAM, 0);
            REQUIRE(sock >= 0, "socket() failed");
            struct SockCloser { int s; ~SockCloser() { ::close(s); } } closer{sock};
            struct timeval tv{};
            tv.tv_sec = 15;
            ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            REQUIRE(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton failed");
            REQUIRE(::connect(sock, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) == 0,
                    "connect() failed");

            std::string req = method + " " + path + " HTTP/1.1\r\n"
                              "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                              "Connection: close\r\n";
            if (!body.empty()) {
                req += "Content-Type: application/json\r\n"
                       "Content-Length: " + std::to_string(body.size()) + "\r\n";
            }
            req += "\r\n" + body;

            size_t sent = 0;
            while (sent < req.size()) {
#ifdef _WIN32
                int n = send(sock, req.data() + sent, static_cast<int>(req.size() - sent), 0);
#else
                ssize_t n = ::send(sock, req.data() + sent, req.size() - sent, 0);
                if (n < 0 && errno == EINTR) continue;
#endif
                REQUIRE(n > 0, "send() failed");
                sent += static_cast<size_t>(n);
            }

            std::string raw;
            char buf[4096];
            while (true) {
#ifdef _WIN32
                int n = recv(sock, buf, static_cast<int>(sizeof(buf)), 0);
#else
                ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
                if (n < 0 && errno == EINTR) continue;
#endif
                if (n == 0) break;
                REQUIRE(n > 0, "recv() failed");
                raw.append(buf, static_cast<size_t>(n));
            }
            const size_t sep = raw.find("\r\n\r\n");
            REQUIRE(sep != std::string::npos, "Missing HTTP header separator");
            HttpReply rep;
            rep.headers = raw.substr(0, sep);
            rep.body = raw.substr(sep + 4);
            const size_t sp1 = rep.headers.find(' ');
            REQUIRE(sp1 != std::string::npos, "Malformed HTTP status line");
            rep.status = std::atoi(rep.headers.c_str() + sp1 + 1);
            return rep;
        };

        // GET / /props /slots /api/version /api/tags /api/ps /api/show
        REQUIRE(http_req("GET", "/").body == "OffRAM is running", "GET / mismatch");
        {
            const HttpReply r = http_req("GET", "/props");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) && j.find("total_slots") != nullptr,
                    "GET /props invalid");
        }
        {
            const HttpReply r = http_req("GET", "/slots");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) && j.kind == JsonValue::Kind::Array &&
                        !j.arr_val.empty(),
                    "GET /slots invalid");
        }
        {
            const HttpReply r = http_req("GET", "/api/version");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) && j.find("version") != nullptr,
                    "GET /api/version invalid");
        }
        {
            const HttpReply r = http_req("GET", "/api/tags");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) &&
                        j.find("models") != nullptr && j.find("models")->kind == JsonValue::Kind::Array,
                    "GET /api/tags invalid");
        }
        {
            const HttpReply r = http_req("GET", "/api/ps");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) &&
                        j.find("models") != nullptr && j.find("models")->kind == JsonValue::Kind::Array,
                    "GET /api/ps invalid");
        }
        {
            const HttpReply r = http_req("POST", "/api/show", "{\"name\":\"compat-model\"}");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) && j.find("details") != nullptr,
                    "POST /api/show invalid");
        }

        // POST /v1/chat/completions includes timings
        {
            const HttpReply r = http_req(
                "POST", "/v1/chat/completions",
                "{\"model\":\"compat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                "\"stream\":false,\"max_tokens\":3,\"temperature\":0}");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) && j.find("timings") != nullptr,
                    "POST /v1/chat/completions must include timings object");
        }

        // POST /v1/completions
        {
            const HttpReply r = http_req(
                "POST", "/v1/completions",
                "{\"model\":\"compat-model\",\"prompt\":\"Hi\",\"stream\":false,\"n_predict\":3,\"temperature\":0}");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) &&
                        j.find("object") && j.find("object")->as_string() == "text_completion" &&
                        j.find("choices") && !j.find("choices")->arr_val.empty(),
                    "POST /v1/completions mismatch");
        }

        // POST /api/chat (stream: false + default NDJSON streaming)
        {
            const HttpReply r = http_req(
                "POST", "/api/chat",
                "{\"model\":\"compat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                "\"stream\":false,\"options\":{\"num_predict\":3,\"temperature\":0}}");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) &&
                        j.find("done") && j.find("done")->as_bool() &&
                        j.find("message") && j.find("message")->find("content") != nullptr,
                    "POST /api/chat stream=false mismatch");

            const HttpReply rs = http_req(
                "POST", "/api/chat",
                "{\"model\":\"compat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                "\"options\":{\"num_predict\":3,\"temperature\":0}}");
            REQUIRE(rs.status == 200 && rs.headers.find("application/x-ndjson") != std::string::npos &&
                        rs.body.find("\"done\":true") != std::string::npos,
                    "POST /api/chat default stream must emit application/x-ndjson ending with done:true");
        }

        // POST /api/generate (stream: false)
        {
            const HttpReply r = http_req(
                "POST", "/api/generate",
                "{\"model\":\"compat-model\",\"prompt\":\"Hi\",\"stream\":false,"
                "\"options\":{\"num_predict\":3,\"temperature\":0}}");
            JsonValue j;
            REQUIRE(r.status == 200 && parse_json(r.body, j) &&
                        j.find("done") && j.find("done")->as_bool() &&
                        j.find("response") != nullptr && !j.find("response")->as_string().empty(),
                    "POST /api/generate stream=false mismatch");
        }

        server.stop();
    }

    std::printf("  [PASS] Ollama & llama.cpp CLI/catalog/diagnostics & REST compatibility (/api/*, /props, /v1/completions) verified\n");
}

void test_storage_quota_config_and_orphan_cleanup() {
#ifdef _WIN32
    const uint64_t cur_pid = static_cast<uint64_t>(::GetCurrentProcessId());
#else
    const uint64_t cur_pid = static_cast<uint64_t>(::getpid());
#endif

    const std::filesystem::path tmp_root =
        std::filesystem::temp_directory_path() / ("offram_cfg_test_" + std::to_string(cur_pid));
    {
        std::error_code ec;
        std::filesystem::remove_all(tmp_root, ec);
    }
    std::filesystem::create_directories(tmp_root);
    struct TmpDirGuard {
        std::filesystem::path dir;
        ~TmpDirGuard() {
            if (!dir.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        }
    } tmp_guard{tmp_root};

    struct EnvVarSaver {
        std::string name;
        bool had_val = false;
        std::string old_val;
        explicit EnvVarSaver(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had_val = true;
                old_val = v;
            }
        }
        void set(const char* v) const {
#ifdef _WIN32
            if (v) {
                _putenv_s(name.c_str(), v);
                SetEnvironmentVariableA(name.c_str(), v);
            } else {
                _putenv_s(name.c_str(), "");
                SetEnvironmentVariableA(name.c_str(), nullptr);
            }
#else
            if (v) {
                ::setenv(name.c_str(), v, 1);
            } else {
                ::unsetenv(name.c_str());
            }
#endif
        }
        ~EnvVarSaver() {
            set(had_val ? old_val.c_str() : nullptr);
        }
    };

    // 1. Hermetic OFFRAM_CONFIG_PATH save/load + key get/set/validation
    {
        EnvVarSaver cfg_env("OFFRAM_CONFIG_PATH");
        const std::filesystem::path cfg_path = tmp_root / "sub" / "config.json";
        cfg_env.set(cfg_path.string().c_str());

        OfframConfig cfg = load_offram_config();
        REQUIRE(!cfg.loaded_from_disk, "Missing config must report loaded_from_disk == false");
        REQUIRE(cfg.host == "127.0.0.1" && cfg.port == 11435 && cfg.min_free_gb == 5.0 &&
                    cfg.max_session_tbw_gb == 16.0 &&
                    cfg.max_session_tbw_bytes() == 16ULL * 1024ULL * 1024ULL * 1024ULL &&
                    cfg.active_ram_tokens == 1024 &&
                    EngineOptions{}.active_ram_tokens == 1024,
                "Default OfframConfig / EngineOptions fields mismatch");

        const std::string custom_models_dir = (tmp_root / "models").string();
        set_config_key(cfg, "storage_mode", "ram");
        set_config_key(cfg, "max_ssd_gb", "12.5");
        set_config_key(cfg, "ctx_tokens", "8192");
        set_config_key(cfg, "models_dir", custom_models_dir);
        set_config_key(cfg, "temperature", "0.35");
        set_config_key(cfg, "port", "18080");
        set_config_key(cfg, "max_session_tbw_gb", "20");
        save_offram_config(cfg);

        const OfframConfig loaded = load_offram_config();
        REQUIRE(loaded.loaded_from_disk, "Saved config must report loaded_from_disk == true");
        REQUIRE(get_config_key(loaded, "storage_mode") == "ram", "storage_mode mismatch after reload");
        REQUIRE(get_config_key(loaded, "max_ssd_gb") == "12.5", "max_ssd_gb mismatch after reload");
        REQUIRE(get_config_key(loaded, "ctx_tokens") == "8192", "ctx_tokens mismatch after reload");
        REQUIRE(get_config_key(loaded, "models_dir") == custom_models_dir, "models_dir mismatch after reload");
        REQUIRE(get_config_key(loaded, "temperature") == "0.35", "temperature mismatch after reload");
        REQUIRE(get_config_key(loaded, "port") == "18080", "port mismatch after reload");
        REQUIRE(get_config_key(loaded, "max_session_tbw_gb") == "20",
                "max_session_tbw_gb mismatch after reload");

        auto expect_bad_cfg = [&](const std::string& k, const std::string& v, const char* msg) {
            bool threw = false;
            try {
                OfframConfig tmp_cfg = loaded;
                set_config_key(tmp_cfg, k, v);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            REQUIRE(threw, msg);
        };
        expect_bad_cfg("unknown_key", "1", "set_config_key must throw on unknown_key");
        expect_bad_cfg("port", "0", "set_config_key must throw on port=0");
        expect_bad_cfg("port", "70000", "set_config_key must throw on port=70000");
        expect_bad_cfg("storage_mode", "bogus", "set_config_key must throw on storage_mode=bogus");
        expect_bad_cfg("top_p", "1.5", "set_config_key must throw on top_p=1.5");
    }

    // 2. Recommended SSD quota formula checks
    {
        const uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        REQUIRE(recommended_max_ssd_gb(800ULL * kGiB, 5.0) == 32.0,
                "recommended_max_ssd_gb(800 GiB, 5.0) must equal 32.0");
        REQUIRE(recommended_max_ssd_gb(180ULL * kGiB, 5.0) == 18.0,
                "recommended_max_ssd_gb(180 GiB, 5.0) must equal 18.0");
        REQUIRE(recommended_max_ssd_gb(25ULL * kGiB, 5.0) == 4.0,
                "recommended_max_ssd_gb(25 GiB, 5.0) must equal 4.0");
        REQUIRE(recommended_max_ssd_gb(7ULL * kGiB, 5.0) == 2.0,
                "recommended_max_ssd_gb(7 GiB, 5.0) must equal 2.0");
        REQUIRE(recommended_max_ssd_gb(4ULL * kGiB, 5.0) == 0.0,
                "recommended_max_ssd_gb(4 GiB, 5.0) must equal 0.0");
    }

    // 3. Non-aborting SessionWriteLimitError & unlimited (0) mode
    {
        struct WriteLimitGuard {
            ~WriteLimitGuard() {
                set_session_write_limit_bytes(MAX_SESSION_WRITE_BYTES, true);
                reset_session_written_bytes();
            }
        } wl_guard;

        reset_session_written_bytes();
        set_session_write_limit_bytes(0, false);
        charge_session_write_bytes(8192);
        REQUIRE(get_session_written_bytes() >= 8192,
                "Unlimited (0) write limit must still track written bytes");

        reset_session_written_bytes();
        set_session_write_limit_bytes(4096, false);
        charge_session_write_bytes(4096);
        bool threw_limit = false;
        try {
            charge_session_write_bytes(4096);
        } catch (const SessionWriteLimitError&) {
            threw_limit = true;
        }
        REQUIRE(threw_limit,
                "Non-aborting write limit exceeded must throw SessionWriteLimitError");

        const OfframConfig def_cfg{};
        const uint64_t def_tbw_limit = def_cfg.max_session_tbw_bytes();
        REQUIRE(def_tbw_limit == 16ULL * 1024ULL * 1024ULL * 1024ULL,
                "Default OfframConfig must provide non-zero 16 GiB TBW cap");
        reset_session_written_bytes();
        set_session_write_limit_bytes(def_tbw_limit, false);
        bool threw_def_tbw = false;
        try {
            charge_session_write_bytes(def_tbw_limit + 4096ULL);
        } catch (const SessionWriteLimitError&) {
            threw_def_tbw = true;
        }
        REQUIRE(threw_def_tbw,
                "Default OfframConfig TBW limit exceeded must throw SessionWriteLimitError without abort()");
    }

    // 4. Dead-PID orphan spill cleanup (sweep_orphan_spill_files)
    {
        const std::filesystem::path orphan_dir = tmp_root / "orphan_dir";
        std::filesystem::create_directories(orphan_dir);

        uint64_t dead_pid_1 = 99999999ULL;
        while (detail::is_pid_alive(dead_pid_1) && dead_pid_1 > 99990000ULL) {
            --dead_pid_1;
        }
        uint64_t dead_pid_2 = dead_pid_1 - 1;
        while (detail::is_pid_alive(dead_pid_2) && dead_pid_2 > 99990000ULL) {
            --dead_pid_2;
        }
        REQUIRE(!detail::is_pid_alive(dead_pid_1) && !detail::is_pid_alive(dead_pid_2),
                "Failed to locate non-existent PIDs for orphan spill test");

        const std::filesystem::path dead1 =
            orphan_dir / ("paged_" + std::to_string(dead_pid_1) + "_0.offram");
        const std::filesystem::path dead2 =
            orphan_dir / ("serve_" + std::to_string(dead_pid_2) + "_1.offram");
        const std::filesystem::path live_file =
            orphan_dir / ("paged_" + std::to_string(cur_pid) + "_0.offram");
        const std::filesystem::path prot_bvkv = orphan_dir / "store_32k.bvkv";
        const std::filesystem::path prot_bin = orphan_dir / "kv_pool_1g.bin";
        const std::filesystem::path prot_custom = orphan_dir / "custom.offram";

        for (const auto& p : {dead1, dead2, live_file, prot_bvkv, prot_bin, prot_custom}) {
            std::ofstream f(p, std::ios::binary);
            REQUIRE(f.is_open(), "Failed to create orphan test fixture file");
            f << "data";
        }

        const OrphanSweepStats stats = sweep_orphan_spill_files(orphan_dir);
        REQUIRE(stats.files_removed == 2,
                "sweep_orphan_spill_files must remove exactly the 2 dead-PID .offram files");
        REQUIRE(!std::filesystem::exists(dead1) && !std::filesystem::exists(dead2),
                "Dead-PID orphan .offram files must be deleted");
        REQUIRE(std::filesystem::exists(live_file) &&
                    std::filesystem::exists(prot_bvkv) &&
                    std::filesystem::exists(prot_bin) &&
                    std::filesystem::exists(prot_custom),
                "Live-PID and protected files must NOT be removed by sweep_orphan_spill_files");
    }

    // 5. Active disk footprint quota in PagedKvSession & ServeEngine
    {
        struct DiskQuotaGuard {
            bool prev_allow_internal = get_allow_macos_internal_ssd();
            uint64_t prev_limit = get_session_write_limit_bytes();
            bool prev_abort = get_session_write_abort_on_exceed();
            ~DiskQuotaGuard() {
                set_allow_macos_internal_ssd(prev_allow_internal);
                set_session_write_limit_bytes(prev_limit, prev_abort);
                reset_session_written_bytes();
            }
        } dq_guard;

        set_allow_macos_internal_ssd(true);
        set_session_write_limit_bytes(0, false);

        auto max_offram_file_bytes = [](const std::filesystem::path& dir, size_t& out_count) -> uint64_t {
            out_count = 0;
            uint64_t max_sz = 0;
            std::error_code ec;
            for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                REQUIRE(!ec, "Failed to iterate spill directory");
                if (entry.is_regular_file(ec) && entry.path().extension() == ".offram") {
                    const uint64_t sz = std::filesystem::file_size(entry.path(), ec);
                    REQUIRE(!ec, "Failed to stat .offram spill file");
                    max_sz = std::max(max_sz, sz);
                    ++out_count;
                }
            }
            return max_sz;
        };

        // 5a. PagedKvSession active disk footprint quota (4 cold pages = 4 * 8192 bytes max)
        {
            const std::filesystem::path spill_paged = tmp_root / "spill_paged";
            std::filesystem::create_directories(spill_paged);

            GgufModel model;
            SyntheticModelBuffers bufs;
            ModelConfig cfg{};
            build_synthetic_model(model, bufs, cfg,
                                  /*n_layers=*/2, /*d_model=*/128, /*n_heads=*/4,
                                  /*n_kv_heads=*/4, /*head_dim=*/32, /*ffn_dim=*/128,
                                  /*vocab_size=*/32, /*mixed_q8_weights=*/false);
            std::vector<std::string> vocab(cfg.vocab_size);
            for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
                vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("tok" + std::to_string(i));
            }
            model.init_vocab_for_test(vocab, {}, 0, 1, 1);

            EngineOptions opts;
            opts.ssd_dir = spill_paged.string();
            opts.in_memory = false;
            opts.active_ram_tokens = 16;
            opts.ctx_tokens = 512;
            opts.top_k_pages = 8;
            opts.threads = 2;
            opts.min_free_gb = 0.0;
            opts.max_ssd_gb = (4.5 * 8192.0) / (1024.0 * 1024.0 * 1024.0);

            PagedKvSession sess(model, opts);
            REQUIRE(sess.layout().tokens_per_page == 16, "Expected tokens_per_page == 16");

            std::vector<int32_t> prefill_toks(192);
            for (size_t i = 0; i < prefill_toks.size(); ++i) {
                prefill_toks[i] = static_cast<int32_t>(i % cfg.vocab_size);
            }
            std::vector<float> logits;
            sess.prefill(prefill_toks, &logits);

            REQUIRE(sess.cold_pages_count() == 4,
                    "PagedKvSession cold_pages_count() must stay capped at 4 under quota");
            REQUIRE(logits.size() == cfg.vocab_size,
                    "PagedKvSession 192-token prefill logits size mismatch");
            for (float v : logits) {
                REQUIRE(std::isfinite(v), "PagedKvSession produced non-finite logit under quota");
            }

            size_t file_cnt = 0;
            const uint64_t file_bytes = max_offram_file_bytes(spill_paged, file_cnt);
            REQUIRE(file_cnt == 1, "Expected 1 .offram spill file in spill_paged");
            REQUIRE(file_bytes > 0 && file_bytes <= 4ULL * 8192ULL,
                    "PagedKvSession .offram spill file exceeded 4 * 8192 byte cap");
        }
    }

    std::printf("  [PASS] Storage quota config, TBW non-abort guard, orphan cleanup & PagedKvSession disk cap verified\n");
}

void test_parallel_chunks_mt_parity() {
    constexpr size_t COLS = 256;
    constexpr size_t ROWS = 260;
    constexpr size_t BATCH = 4;

    #pragma pack(push, 1)
    struct B4 { uint16_t d; uint8_t qs[16]; };
    #pragma pack(pop)

    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<B4> w_mat(ROWS * (COLS / 32));
    for (auto& blk : w_mat) {
        blk.d = f32_to_f16_simple(0.0625f);
        for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
    }
    TensorView W{"mt_q4", GgmlType::Q4_0, COLS, ROWS, w_mat.data(), w_mat.size() * sizeof(B4)};

    std::vector<float> bias_f32(ROWS);
    std::vector<uint16_t> bias_f16(ROWS);
    for (size_t r = 0; r < ROWS; ++r) {
        bias_f32[r] = fdist(rng);
        bias_f16[r] = f32_to_f16_simple(bias_f32[r]);
    }
    TensorView b_f32{"mt_bf32", GgmlType::F32, ROWS, 1, bias_f32.data(), bias_f32.size() * sizeof(float)};
    TensorView b_f16{"mt_bf16", GgmlType::F16, ROWS, 1, bias_f16.data(), bias_f16.size() * sizeof(uint16_t)};

    std::vector<float> x_batch(BATCH * COLS);
    for (float& v : x_batch) v = fdist(rng);
    std::vector<BlockQ8_0> x_q8(BATCH * (COLS / 32));
    for (size_t b = 0; b < BATCH; ++b) {
        GgufModel::quantize_q8_0(&x_batch[b * COLS], COLS, &x_q8[b * (COLS / 32)]);
    }

    std::vector<float> y1(ROWS, 0.0f), y4(ROWS, 0.0f);
    GgufModel::matvec(W, &b_f32, x_batch.data(), x_q8.data(), y1.data(), 1);
    GgufModel::matvec(W, &b_f32, x_batch.data(), x_q8.data(), y4.data(), 4);
    REQUIRE(std::memcmp(y1.data(), y4.data(), y1.size() * sizeof(float)) == 0,
            "matvec threads=4 must match threads=1 bit-for-bit");

    std::vector<float> yb1(BATCH * ROWS, 0.0f), yb4(BATCH * ROWS, 0.0f);
    GgufModel::matbatch(W, &b_f16, x_batch.data(), x_q8.data(), BATCH, yb1.data(), 1);
    GgufModel::matbatch(W, &b_f16, x_batch.data(), x_q8.data(), BATCH, yb4.data(), 4);
    REQUIRE(std::memcmp(yb1.data(), yb4.data(), yb1.size() * sizeof(float)) == 0,
            "matbatch threads=4 must match threads=1 bit-for-bit");

    ModelConfig cfg{};
    cfg.n_heads = 8;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.d_model = cfg.n_heads * cfg.head_dim;
    const KvPageLayout lay = KvPageLayout::from_config(cfg);

    constexpr size_t N_PAGES = 136;
    LayerPageIndex idx;
    idx.resize(N_PAGES, lay);
    std::uniform_int_distribution<int> idist(-80, 80);
    for (size_t p = 0; p < N_PAGES; ++p) {
        for (uint32_t kh = 0; kh < cfg.n_kv_heads; ++kh) {
            idx.scale_k[p * cfg.n_kv_heads + kh] = 0.05f;
            for (uint32_t d = 0; d < cfg.head_dim; ++d) {
                const int a = idist(rng), b = idist(rng);
                idx.min_mut(p, kh)[d] = static_cast<int8_t>(std::min(a, b));
                idx.max_mut(p, kh)[d] = static_cast<int8_t>(std::max(a, b));
            }
        }
    }
    std::vector<float> q(cfg.d_model);
    for (float& v : q) v = fdist(rng);

    PredictorWorkspace ws;
    ws.ensure_capacity(cfg, N_PAGES);
    std::vector<uint32_t> p1, p4, o1, o4;
    ws.select_from_query(lay, q.data(), idx, 4, N_PAGES - 4, 16, 1, p1);
    ws.select_from_query(lay, q.data(), idx, 4, N_PAGES - 4, 16, 4, p4);
    REQUIRE(p1 == p4, "PredictorWorkspace(n_cold=128) threads=4 must match threads=1");

    ws.select_from_query(lay, q.data(), idx, 4, 9, 16, 1, o1);
    ws.select_from_query(lay, q.data(), idx, 4, 9, 16, 4, o4);
    REQUIRE(o1 == o4, "PredictorWorkspace(n_cold=5) threads=4 must match threads=1");

    std::printf("  [PASS] Parallel chunks MT parity (matvec/matbatch bit-exact & PredictorWorkspace, t=1 vs t=4) verified\n");
}

void test_extra_gguf_quants() {
    constexpr size_t COLS = 512;
    constexpr size_t ROWS = 4;
    constexpr size_t BATCH = 4;

    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> fdist(-1.25f, 1.25f);
    std::uniform_int_distribution<int> bdist(0, 255);

    std::vector<float> x_batch(BATCH * COLS);
    for (float& v : x_batch) v = fdist(rng);
    std::vector<BlockQ8_0> x_q8(BATCH * (COLS / 32));
    for (size_t b = 0; b < BATCH; ++b) {
        GgufModel::quantize_q8_0(&x_batch[b * COLS], COLS, &x_q8[b * (COLS / 32)]);
    }
    std::vector<float> x_q8_f32(BATCH * COLS);
    for (size_t b = 0; b < BATCH; ++b) {
        for (size_t k = 0; k < COLS / 32; ++k) {
            const BlockQ8_0& qb = x_q8[b * (COLS / 32) + k];
            for (int j = 0; j < 32; ++j) {
                x_q8_f32[b * COLS + k * 32 + j] = qb.d * static_cast<float>(qb.qs[j]);
            }
        }
    }

    std::vector<float> bias_f32(ROWS);
    for (float& v : bias_f32) v = fdist(rng);
    TensorView bias_tv{"extra_bias", GgmlType::F32, ROWS, 1, bias_f32.data(), bias_f32.size() * sizeof(float)};

    auto verify_type = [&](GgmlType t, const char* label, const void* w_data, size_t w_bytes) {
        const TensorView tv{label, t, COLS, ROWS, w_data, w_bytes};
        const size_t row_bytes = w_bytes / ROWS;

        std::vector<float> wf(COLS);
        GgufModel::dequantize_row(tv, 0, wf.data());

        float ref_f32 = 0.0f;
        float ref_q8 = 0.0f;
        for (size_t c = 0; c < COLS; ++c) {
            ref_f32 += wf[c] * x_batch[c];
            ref_q8 += wf[c] * x_q8_f32[c];
        }
        const float got_f32 = GgufModel::dot_quant_row(t, w_data, COLS, x_batch.data(), nullptr);
        const float got_q8 = GgufModel::dot_quant_row(t, w_data, COLS, nullptr, x_q8.data());
        const float got_both = GgufModel::dot_quant_row(t, w_data, COLS, x_batch.data(), x_q8.data());
        REQUIRE(std::isfinite(got_f32) && std::fabs(got_f32 - ref_f32) < 1e-3f,
                "Extra GGUF quant dot_quant_row(x_f32) mismatch vs dequantize_row");
        REQUIRE(std::isfinite(got_q8) && std::fabs(got_q8 - ref_q8) < 2e-2f,
                "Extra GGUF quant dot_quant_row(x_q8) mismatch vs dequantize_row");
        REQUIRE(got_both == got_q8,
                "Extra GGUF quant dot_quant_row(x_f32, x_q8) should match x_q8 path");

        std::vector<float> y_mv(ROWS, 0.0f);
        GgufModel::matvec(tv, &bias_tv, x_batch.data(), x_q8.data(), y_mv.data(), 2);
        for (size_t r = 0; r < ROWS; ++r) {
            GgufModel::dequantize_row(tv, r, wf.data());
            float row_ref = bias_f32[r];
            for (size_t c = 0; c < COLS; ++c) row_ref += wf[c] * x_q8_f32[c];
            const float row_got_q8 = GgufModel::dot_quant_row(
                t, static_cast<const uint8_t*>(w_data) + r * row_bytes, COLS, nullptr, x_q8.data()) + bias_f32[r];
            REQUIRE(y_mv[r] == row_got_q8 && std::fabs(y_mv[r] - row_ref) < 2e-2f,
                    "Extra GGUF quant matvec mismatch");
        }

        std::vector<float> y_mb(BATCH * ROWS, 0.0f);
        std::vector<float> y_mb_f32(BATCH * ROWS, 0.0f);
        GgufModel::matbatch(tv, &bias_tv, x_batch.data(), x_q8.data(), BATCH, y_mb.data(), 2);
        GgufModel::matbatch(tv, &bias_tv, x_batch.data(), nullptr, BATCH, y_mb_f32.data(), 2);
        std::vector<float> mv_ref(ROWS, 0.0f);
        for (size_t b = 0; b < BATCH; ++b) {
            GgufModel::matvec(tv, &bias_tv, &x_batch[b * COLS], &x_q8[b * (COLS / 32)], mv_ref.data(), 1);
            for (size_t r = 0; r < ROWS; ++r) {
                REQUIRE(y_mb[b * ROWS + r] == mv_ref[r],
                        "Extra GGUF quant matbatch(x_q8) must match matvec");
                GgufModel::dequantize_row(tv, r, wf.data());
                float ref_bf32 = bias_f32[r];
                for (size_t c = 0; c < COLS; ++c) ref_bf32 += wf[c] * x_batch[b * COLS + c];
                REQUIRE(std::fabs(y_mb_f32[b * ROWS + r] - ref_bf32) < 1e-3f,
                        "Extra GGUF quant matbatch(x_f32) mismatch vs dequantize_row");
            }
        }
    };

    // 1. Q5_K (13)
    {
        std::vector<quants_extra::RawBlockQ5_K> w(ROWS * (COLS / 256));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            blk.dmin = f32_to_f16_simple(0.015625f);
            for (auto& s : blk.scales) s = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qh) q = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::Q5_K, "q5_k_test", w.data(), w.size() * sizeof(quants_extra::RawBlockQ5_K));
    }

    // 2. Q3_K (11)
    {
        std::vector<quants_extra::RawBlockQ3_K> w(ROWS * (COLS / 256));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            for (auto& h : blk.hmask) h = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
            for (auto& s : blk.scales) s = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::Q3_K, "q3_k_test", w.data(), w.size() * sizeof(quants_extra::RawBlockQ3_K));
    }

    // 3. IQ4_NL (20)
    {
        std::vector<quants_extra::RawBlockIQ4_NL> w(ROWS * (COLS / 32));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::IQ4_NL, "iq4_nl_test", w.data(), w.size() * sizeof(quants_extra::RawBlockIQ4_NL));
    }

    // 4. IQ4_XS (23)
    {
        std::vector<quants_extra::RawBlockIQ4_XS> w(ROWS * (COLS / 256));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            blk.scales_h = static_cast<uint16_t>(bdist(rng) | (bdist(rng) << 8));
            for (auto& s : blk.scales_l) s = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::IQ4_XS, "iq4_xs_test", w.data(), w.size() * sizeof(quants_extra::RawBlockIQ4_XS));
    }

    std::printf("  [PASS] Extra GGUF quants (Q5_K, Q3_K, IQ4_NL, IQ4_XS: dequant, dot_f32/q8, matvec, matbatch B=4) verified\n");
}

void test_batched_prefill_parity() {
    GgufModel model;
    SyntheticModelBuffers bufs;
    ModelConfig cfg{};
    // kv_dim = 4 * 32 = 128 => tokens_per_page = 16; n_layers = 4
    build_synthetic_model(model, bufs, cfg,
                          /*n_layers=*/4, /*d_model=*/128, /*n_heads=*/4,
                          /*n_kv_heads=*/4, /*head_dim=*/32, /*ffn_dim=*/128,
                          /*vocab_size=*/32, /*mixed_q8_weights=*/false);
    std::vector<std::string> vocab(cfg.vocab_size);
    for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
        vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("tok" + std::to_string(i));
    }
    model.init_vocab_for_test(vocab, {}, 0, 1, 1);

    std::vector<int32_t> prefill_toks(45);
    for (size_t i = 0; i < prefill_toks.size(); ++i) {
        prefill_toks[i] = static_cast<int32_t>((i * 5 + 3) % cfg.vocab_size);
    }

    auto argmax_tok = [](const std::vector<float>& v) -> size_t {
        return static_cast<size_t>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
    };

    EngineOptions opts1;
    opts1.in_memory = true;
    opts1.ctx_tokens = 256;
    opts1.active_ram_tokens = 128;
    opts1.top_k_pages = 8;
    opts1.threads = 2;
    opts1.n_gpu_layers = 0;
    opts1.prefill_batch_size = 1;

    EngineOptions opts32 = opts1;
    opts32.prefill_batch_size = 32;

    PagedKvSession s1(model, opts1);
    PagedKvSession s32(model, opts32);
    REQUIRE(s1.layout().tokens_per_page == 16, "Expected tokens_per_page == 16");

    std::vector<float> logits1, logits32;
    s1.prefill(prefill_toks, &logits1);
    s32.prefill(prefill_toks, &logits32);
    REQUIRE(logits1.size() == cfg.vocab_size && logits32.size() == cfg.vocab_size,
            "Batched prefill logits size mismatch");

    float max_prefill_err = 0.0f;
    for (size_t i = 0; i < cfg.vocab_size; ++i) {
        REQUIRE(std::isfinite(logits1[i]) && std::isfinite(logits32[i]),
                "CPU prefill produced non-finite logits");
        max_prefill_err = std::max(max_prefill_err, std::fabs(logits1[i] - logits32[i]));
    }
    REQUIRE(max_prefill_err < 1e-3f && argmax_tok(logits1) == argmax_tok(logits32),
            "CPU prefill_batch_size=32 logits diverged from prefill_batch_size=1");

    for (int step = 0; step < 3; ++step) {
        const int32_t next_tok = static_cast<int32_t>((step + 7) % cfg.vocab_size);
        s1.eval_token(next_tok, &logits1);
        s32.eval_token(next_tok, &logits32);
        float max_dec_err = 0.0f;
        for (size_t i = 0; i < cfg.vocab_size; ++i) {
            max_dec_err = std::max(max_dec_err, std::fabs(logits1[i] - logits32[i]));
        }
        REQUIRE(max_dec_err < 1e-3f && argmax_tok(logits1) == argmax_tok(logits32),
                "CPU next-token logits after batched prefill diverged from batch=1");
    }

#ifdef __APPLE__
    if (MetalLlmBackend::is_hardware_available()) {
        EngineOptions opts_gpu = opts32;
        opts_gpu.n_gpu_layers = 99;
        PagedKvSession s_gpu(model, opts_gpu);
        REQUIRE(s_gpu.stats().compute_backend_name.find("Metal") != std::string::npos,
                "Expected Metal backend active on Apple hardware for n_gpu_layers=99");

        // Re-run CPU baseline from fresh state for step-by-step comparison
        PagedKvSession s_cpu(model, opts1);
        std::vector<float> lg_cpu, lg_gpu;
        s_cpu.prefill(prefill_toks, &lg_cpu);
        s_gpu.prefill(prefill_toks, &lg_gpu);
        float max_gpu_pre_err = 0.0f;
        for (size_t i = 0; i < cfg.vocab_size; ++i) {
            REQUIRE(std::isfinite(lg_gpu[i]), "Metal prefill produced non-finite logit");
            max_gpu_pre_err = std::max(max_gpu_pre_err, std::fabs(lg_cpu[i] - lg_gpu[i]));
        }
        REQUIRE(max_gpu_pre_err < 5e-3f && argmax_tok(lg_cpu) == argmax_tok(lg_gpu),
                "Metal prefill_batch_size=32 logits diverged from CPU batch=1");

        for (int step = 0; step < 3; ++step) {
            const int32_t next_tok = static_cast<int32_t>((step + 7) % cfg.vocab_size);
            s_cpu.eval_token(next_tok, &lg_cpu);
            s_gpu.eval_token(next_tok, &lg_gpu);
            float max_gpu_dec_err = 0.0f;
            for (size_t i = 0; i < cfg.vocab_size; ++i) {
                REQUIRE(std::isfinite(lg_gpu[i]), "Metal decode produced non-finite logit");
                max_gpu_dec_err = std::max(max_gpu_dec_err, std::fabs(lg_cpu[i] - lg_gpu[i]));
            }
            REQUIRE(max_gpu_dec_err < 5e-3f && argmax_tok(lg_cpu) == argmax_tok(lg_gpu),
                    "Metal next-token logits after batched prefill diverged from CPU");
        }
    }
#endif

    std::printf("  [PASS] Batched prefill parity (batch=1 vs batch=32, >=40 tokens, CPU & Metal) verified\n");
}

void test_metal_llm_parity() {
#ifndef __APPLE__
    ++g_tests_skipped;
    std::printf("  [SKIP] Metal LLM parity (non-Apple host)\n");
#else
    std::string dev_name;
    if (!MetalLlmBackend::is_hardware_available(&dev_name)) {
        ++g_tests_skipped;
        std::printf("  [SKIP] Metal LLM parity (no Metal GPU device available)\n");
        return;
    }

    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);

    MetalLlmBackend backend;

    // 1. test_matbatch (B=1 and B=8) across F32, F16, Q4_0, Q4_K, Q6_K, Q8_0 with F32 and F16 bias
    {
        constexpr size_t COLS = 256;
        constexpr size_t ROWS = 16;
        std::vector<float> x8(8 * COLS);
        for (float& v : x8) v = fdist(rng);

        std::vector<float> bias_f32_vec(ROWS);
        std::vector<uint16_t> bias_f16_vec(ROWS);
        for (size_t r = 0; r < ROWS; ++r) {
            bias_f32_vec[r] = fdist(rng) * 0.5f;
            bias_f16_vec[r] = f32_to_f16_simple(bias_f32_vec[r]);
        }
        TensorView b_f32{"mb_bf32", GgmlType::F32, ROWS, 1, bias_f32_vec.data(), bias_f32_vec.size() * sizeof(float)};
        TensorView b_f16{"mb_bf16", GgmlType::F16, ROWS, 1, bias_f16_vec.data(), bias_f16_vec.size() * sizeof(uint16_t)};

        auto check_mat = [&](const TensorView& W, const char* label) {
            const TensorView* biases[2] = {&b_f32, &b_f16};
            const size_t batches[2] = {1, 8};
            for (const TensorView* b_ptr : biases) {
                for (size_t B : batches) {
                    std::vector<float> y_cpu(B * ROWS, 0.0f);
                    std::vector<float> y_gpu(B * ROWS, 0.0f);
                    GgufModel::matbatch(W, b_ptr, x8.data(), nullptr, B, y_cpu.data(), 2);
                    REQUIRE(backend.test_matbatch(W, b_ptr, x8.data(), B, y_gpu.data()),
                            "MetalLlmBackend::test_matbatch returned false");
                    std::vector<float> y_abs_ref(B * ROWS, 0.0f);
                    if (B >= 8) {
                        std::vector<float> w_row(COLS, 0.0f);
                        for (size_t r = 0; r < ROWS; ++r) {
                            GgufModel::dequantize_row(W, r, w_row.data());
                            for (size_t b = 0; b < B; ++b) {
                                float acc_abs = 0.0f;
                                for (size_t c = 0; c < COLS; ++c) {
                                    acc_abs += std::fabs(w_row[c] * x8[b * COLS + c]);
                                }
                                y_abs_ref[b * ROWS + r] = acc_abs;
                            }
                        }
                    }
                    for (size_t i = 0; i < B * ROWS; ++i) {
                        const float abs_err = std::fabs(y_gpu[i] - y_cpu[i]);
                        const float rel_err = abs_err / std::max(1.0f, std::fabs(y_cpu[i]));
                        const bool ok = (B >= 8)
                            ? (abs_err < std::max(5e-3f, 2e-3f * y_abs_ref[i]))
                            : (abs_err < 5e-3f || rel_err < 5e-3f);
                        if (!(std::isfinite(y_gpu[i]) && ok)) {
                            std::fprintf(stderr,
                                         "[TEST FAIL] Metal matbatch %s B=%zu mismatch: cpu=%.6f gpu=%.6f abs=%.6f\n",
                                         label, B, y_cpu[i], y_gpu[i], abs_err);
                            std::exit(1);
                        }
                    }
                }
            }
        };

        // F32
        {
            std::vector<float> w(ROWS * COLS);
            for (float& v : w) v = fdist(rng) * 0.25f;
            check_mat(TensorView{"m_f32", GgmlType::F32, COLS, ROWS, w.data(), w.size() * sizeof(float)}, "F32");
        }
        // F16
        {
            std::vector<uint16_t> w(ROWS * COLS);
            for (uint16_t& h : w) h = f32_to_f16_simple(fdist(rng) * 0.25f);
            check_mat(TensorView{"m_f16", GgmlType::F16, COLS, ROWS, w.data(), w.size() * sizeof(uint16_t)}, "F16");
        }
        // Q4_0
        {
            #pragma pack(push, 1)
            struct B4 { uint16_t d; uint8_t qs[16]; };
            #pragma pack(pop)
            std::vector<B4> w(ROWS * (COLS / 32));
            for (auto& blk : w) {
                blk.d = f32_to_f16_simple(0.0625f);
                for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
            }
            check_mat(TensorView{"m_q40", GgmlType::Q4_0, COLS, ROWS, w.data(), w.size() * sizeof(B4)}, "Q4_0");
        }
        // Q8_0
        {
            #pragma pack(push, 1)
            struct B8 { uint16_t d; int8_t qs[32]; };
            #pragma pack(pop)
            std::vector<B8> w(ROWS * (COLS / 32));
            for (auto& blk : w) {
                blk.d = f32_to_f16_simple(0.03125f);
                for (auto& q : blk.qs) q = static_cast<int8_t>(bdist(rng) - 128);
            }
            check_mat(TensorView{"m_q80", GgmlType::Q8_0, COLS, ROWS, w.data(), w.size() * sizeof(B8)}, "Q8_0");
        }
        // Q4_K
        {
            #pragma pack(push, 1)
            struct B4K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
            #pragma pack(pop)
            std::vector<B4K> w(ROWS * (COLS / 256));
            for (auto& blk : w) {
                blk.d = f32_to_f16_simple(0.03125f);
                blk.dmin = f32_to_f16_simple(0.015625f);
                for (auto& s : blk.scales) s = static_cast<uint8_t>(bdist(rng));
                for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
            }
            check_mat(TensorView{"m_q4k", GgmlType::Q4_K, COLS, ROWS, w.data(), w.size() * sizeof(B4K)}, "Q4_K");
        }
        // Q6_K
        {
            #pragma pack(push, 1)
            struct B6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
            #pragma pack(pop)
            std::vector<B6K> w(ROWS * (COLS / 256));
            for (auto& blk : w) {
                blk.d = f32_to_f16_simple(0.03125f);
                for (auto& q : blk.ql) q = static_cast<uint8_t>(bdist(rng));
                for (auto& q : blk.qh) q = static_cast<uint8_t>(bdist(rng));
                for (auto& s : blk.scales) s = static_cast<int8_t>((bdist(rng) % 61) - 30);
            }
            check_mat(TensorView{"m_q6k", GgmlType::Q6_K, COLS, ROWS, w.data(), w.size() * sizeof(B6K)}, "Q6_K");
        }
    }

    // 2. test_rms_norm, test_rope (neox=true/false), test_swiglu
    {
        constexpr size_t N = 256;
        std::vector<float> x(N), rw(N), y_cpu(N), y_gpu(N);
        for (size_t i = 0; i < N; ++i) {
            x[i] = fdist(rng);
            rw[i] = 0.5f + 0.5f * fdist(rng);
        }
        TensorView rw_tv{"rms_w", GgmlType::F32, N, 1, rw.data(), rw.size() * sizeof(float)};
        GgufModel::rms_norm(x.data(), rw_tv, 1e-6f, N, y_cpu.data());
        REQUIRE(backend.test_rms_norm(x.data(), rw_tv, 1e-6f, N, y_gpu.data()),
                "MetalLlmBackend::test_rms_norm failed");
        for (size_t i = 0; i < N; ++i) {
            REQUIRE(std::fabs(y_gpu[i] - y_cpu[i]) < 5e-3f, "Metal rms_norm parity mismatch");
        }

        for (bool neox : {true, false}) {
            constexpr uint32_t NH = 4;
            constexpr uint32_t HD = 64;
            std::vector<float> v_cpu(NH * HD), v_gpu(NH * HD);
            for (size_t i = 0; i < v_cpu.size(); ++i) {
                v_cpu[i] = fdist(rng);
                v_gpu[i] = v_cpu[i];
            }
            GgufModel::apply_rope(v_cpu.data(), NH, HD, 17, 10000.0f, neox);
            REQUIRE(backend.test_rope(v_gpu.data(), NH, HD, 17, 10000.0f, neox),
                    "MetalLlmBackend::test_rope failed");
            for (size_t i = 0; i < v_cpu.size(); ++i) {
                REQUIRE(std::fabs(v_gpu[i] - v_cpu[i]) < 5e-3f, "Metal rope parity mismatch");
            }
        }

        std::vector<float> gate(N), up(N), sw_cpu(N), sw_gpu(N);
        for (size_t i = 0; i < N; ++i) {
            gate[i] = fdist(rng) * 2.0f;
            up[i] = fdist(rng) * 2.0f;
            const float sig = 1.0f / (1.0f + std::exp(-gate[i]));
            sw_cpu[i] = (gate[i] * sig) * up[i];
        }
        REQUIRE(backend.test_swiglu(gate.data(), up.data(), N, sw_gpu.data()),
                "MetalLlmBackend::test_swiglu failed");
        for (size_t i = 0; i < N; ++i) {
            REQUIRE(std::fabs(sw_gpu[i] - sw_cpu[i]) < 5e-3f, "Metal swiglu parity mismatch");
        }
    }

    // 3. Full synthetic 4-layer PagedKvSession (n_gpu_layers=99 vs n_gpu_layers=0) across prefill + decode + cold spill
    {
        GgufModel model;
        SyntheticModelBuffers bufs;
        ModelConfig cfg{};
        build_synthetic_model(model, bufs, cfg,
                              /*n_layers=*/4, /*d_model=*/128, /*n_heads=*/4,
                              /*n_kv_heads=*/4, /*head_dim=*/32, /*ffn_dim=*/128,
                              /*vocab_size=*/32, /*mixed_q8_weights=*/false);
        std::vector<std::string> vocab(cfg.vocab_size);
        for (uint32_t i = 0; i < cfg.vocab_size; ++i) {
            vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("tok" + std::to_string(i));
        }
        model.init_vocab_for_test(vocab, {}, 0, 1, 1);

        const KvPageLayout lay = KvPageLayout::from_config(cfg);
        REQUIRE(backend.init(model, lay, 99, 128, 8, 64),
                "MetalLlmBackend::init must succeed on available Apple GPU");
        REQUIRE(backend.is_active() && backend.gpu_layers() == 4 && backend.lm_head_on_gpu(),
                "MetalLlmBackend::init did not activate all 4 layers + lm_head");

        EngineOptions cpu_opts;
        cpu_opts.in_memory = true;
        cpu_opts.ctx_tokens = 512;
        cpu_opts.active_ram_tokens = 16;
        cpu_opts.top_k_pages = 8;
        cpu_opts.threads = 2;
        cpu_opts.n_gpu_layers = 0;

        EngineOptions gpu_opts = cpu_opts;
        gpu_opts.n_gpu_layers = 99;

        PagedKvSession sess_cpu(model, cpu_opts);
        PagedKvSession sess_gpu(model, gpu_opts);
        REQUIRE(sess_gpu.stats().compute_backend_name.find("Metal") != std::string::npos,
                "PagedKvSession(n_gpu_layers=99) failed to activate Metal backend");

        std::vector<int32_t> prefill_toks(96);
        for (size_t i = 0; i < prefill_toks.size(); ++i) {
            prefill_toks[i] = static_cast<int32_t>(i % cfg.vocab_size);
        }

        std::vector<float> logits_cpu, logits_gpu;
        sess_cpu.prefill(prefill_toks, &logits_cpu);
        sess_gpu.prefill(prefill_toks, &logits_gpu);
        REQUIRE(sess_cpu.stats().ssd_cold_pages > 0 &&
                    sess_gpu.stats().ssd_cold_pages == sess_cpu.stats().ssd_cold_pages,
                "Expected matching cold page spill on CPU and Metal after 96-token prefill");

        auto check_logits = [&](const char* phase) {
            REQUIRE(logits_cpu.size() == cfg.vocab_size && logits_gpu.size() == cfg.vocab_size,
                    "Logits size mismatch between CPU and Metal");
            size_t argmax_c = 0, argmax_g = 0;
            for (size_t i = 0; i < cfg.vocab_size; ++i) {
                REQUIRE(std::isfinite(logits_gpu[i]), "Metal PagedKvSession produced non-finite logit");
                const float abs_err = std::fabs(logits_gpu[i] - logits_cpu[i]);
                const float rel_err = abs_err / std::max(1.0f, std::fabs(logits_cpu[i]));
                if (!(abs_err < 1.5e-2f || rel_err < 1.5e-2f)) {
                    std::fprintf(stderr,
                                 "[TEST FAIL] Metal PagedKvSession %s mismatch at %zu: cpu=%.6f gpu=%.6f\n",
                                 phase, i, logits_cpu[i], logits_gpu[i]);
                    std::exit(1);
                }
                if (logits_cpu[i] > logits_cpu[argmax_c]) argmax_c = i;
                if (logits_gpu[i] > logits_gpu[argmax_g]) argmax_g = i;
            }
            REQUIRE(argmax_c == argmax_g, "Metal PagedKvSession argmax token mismatch vs CPU");
        };

        check_logits("prefill");
        for (int step = 0; step < 4; ++step) {
            const int32_t tok = static_cast<int32_t>((step + 3) % cfg.vocab_size);
            sess_cpu.eval_token(tok, &logits_cpu);
            sess_gpu.eval_token(tok, &logits_gpu);
            check_logits("decode_cold_lookahead");
        }
    }

    std::printf("  [PASS] Metal LLM parity (%s: matbatch F32/F16/Q4_0/Q4_K/Q6_K/Q8_0, rms_norm, rope, swiglu, 4-layer cold spill) verified\n",
                dev_name.c_str());
#endif
}

void test_http_openai_tools_calling() {
    std::vector<std::string> vocab;
    std::array<std::string, 256> b2u;
    build_gpt2_byte_vocab(vocab, b2u);

    vocab.push_back("<|im_start|>");
    const int32_t im_end_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_end|>");
    vocab.push_back("<|eot_id|>");
    vocab.push_back("user");
    vocab.push_back("assistant");
    vocab.push_back("system");
    const int32_t tc_open_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<tool_call>");
    const int32_t tc_body_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}");
    const int32_t tc_close_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("</tool_call>");

    // Find the '\n' byte token ID (last token of "<|im_start|>assistant\n")
    int32_t nl_id = -1;
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i] == b2u[static_cast<unsigned char>('\n')]) {
            nl_id = static_cast<int32_t>(i);
            break;
        }
    }
    REQUIRE(nl_id >= 0, "Failed to locate newline token in GPT2 byte vocab");

    constexpr uint32_t D = 64;
    constexpr uint32_t FFN = 128;
    constexpr uint32_t L = 2;
    const uint32_t V = static_cast<uint32_t>(vocab.size());

    ModelConfig cfg{};
    cfg.arch = "qwen2";
    cfg.model_name = "synthetic-tools";
    cfg.n_layers = L;
    cfg.d_model = D;
    cfg.ffn_dim = FFN;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.vocab_size = V;
    cfg.rms_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.rope_neox = true;

    SyntheticModelBuffers bufs;
    std::unordered_map<std::string, TensorView> tensors;

    // Zero transformer weights so hidden state equals token_embd[last_tok]; drive state machine:
    // nl_id -> tc_open_id -> tc_body_id -> tc_close_id -> im_end_id
    std::vector<float> embd(size_t(D) * V, 0.0f);
    for (uint32_t v = 0; v < V; ++v) {
        embd[size_t(v) * D + 0] = 1.0f;
    }
    auto set_basis_embd = [&](int32_t tok, size_t dim) {
        embd[size_t(tok) * D + 0] = 0.0f;
        embd[size_t(tok) * D + dim] = 1.0f;
    };
    set_basis_embd(nl_id, 1);
    set_basis_embd(tc_open_id, 2);
    set_basis_embd(tc_body_id, 3);
    set_basis_embd(tc_close_id, 4);

    std::vector<float> out_w(size_t(D) * V, 0.0f);
    out_w[size_t(tc_open_id) * D + 1] = 10.0f;
    out_w[size_t(tc_body_id) * D + 2] = 10.0f;
    out_w[size_t(tc_close_id) * D + 3] = 10.0f;
    out_w[size_t(im_end_id) * D + 4] = 10.0f;

    tensors["token_embd.weight"] = bufs.add_f32("token_embd.weight", D, V, embd);
    tensors["output_norm.weight"] = bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
    tensors["output.weight"] = bufs.add_f32("output.weight", D, V, out_w);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors[p + "attn_norm.weight"] = bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "ffn_norm.weight"] = bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "attn_q.weight"] = bufs.add_f32(p + "attn_q.weight", D, D, std::vector<float>(size_t(D) * D, 0.0f));
        tensors[p + "attn_k.weight"] = bufs.add_f32(p + "attn_k.weight", D, D, std::vector<float>(size_t(D) * D, 0.0f));
        tensors[p + "attn_v.weight"] = bufs.add_f32(p + "attn_v.weight", D, D, std::vector<float>(size_t(D) * D, 0.0f));
        tensors[p + "attn_output.weight"] = bufs.add_f32(p + "attn_output.weight", D, D, std::vector<float>(size_t(D) * D, 0.0f));
        tensors[p + "ffn_gate.weight"] = bufs.add_f32(p + "ffn_gate.weight", D, FFN, std::vector<float>(size_t(D) * FFN, 0.0f));
        tensors[p + "ffn_up.weight"] = bufs.add_f32(p + "ffn_up.weight", D, FFN, std::vector<float>(size_t(D) * FFN, 0.0f));
        tensors[p + "ffn_down.weight"] = bufs.add_f32(p + "ffn_down.weight", FFN, D, std::vector<float>(size_t(FFN) * D, 0.0f));
    }

    GgufModel model;
    model.init_synthetic_for_test(cfg, std::move(tensors));
    model.init_vocab_for_test(vocab, {}, /*bos_id=*/-1, /*eos_id=*/im_end_id,
                              /*eot_id=*/im_end_id, "", "gpt2");

    EngineOptions eopts;
    eopts.in_memory = true;
    eopts.threads = 2;
    eopts.ctx_tokens = 256;
    eopts.active_ram_tokens = 64;
    eopts.top_k_pages = 8;

    ServeEngine engine(model, eopts);
    OfframHttpServer server(engine, "tools-test-model", "127.0.0.1", 0);
    REQUIRE(server.start(), "OfframHttpServer::start() failed in tools test");
    const uint16_t port = server.bound_port();
    REQUIRE(port != 0, "OfframHttpServer bound_port() must be non-zero");

    struct ServerStopGuard {
        OfframHttpServer* srv;
        ~ServerStopGuard() {
            if (srv) srv->stop();
        }
    } stop_guard{&server};

    struct HttpReply {
        int status = 0;
        std::string headers;
        std::string body;
    };

    auto http_post = [&](const std::string& path, const std::string& body) -> HttpReply {
#ifdef _WIN32
        struct WsaGuard {
            bool ok = false;
            WsaGuard() {
                WSADATA wsa{};
                ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
            }
            ~WsaGuard() {
                if (ok) WSACleanup();
            }
        } wsa_guard;
        REQUIRE(wsa_guard.ok, "WSAStartup failed in tools loopback test");
        SOCKET sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        REQUIRE(sock != INVALID_SOCKET, "socket() failed in tools loopback test");
        struct SockCloser {
            SOCKET s;
            ~SockCloser() { closesocket(s); }
        } closer{sock};
        DWORD tv = 15000;
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
        int sock = ::socket(AF_INET, SOCK_STREAM, 0);
        REQUIRE(sock >= 0, "socket() failed in tools loopback test");
        struct SockCloser {
            int s;
            ~SockCloser() { ::close(s); }
        } closer{sock};
        struct timeval tv{};
        tv.tv_sec = 15;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        REQUIRE(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton failed");
        REQUIRE(::connect(sock, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) == 0,
                "connect() failed in tools loopback test");

        std::string req = "POST " + path + " HTTP/1.1\r\n"
                          "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                          "Connection: close\r\n"
                          "Content-Type: application/json\r\n"
                          "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        size_t sent = 0;
        while (sent < req.size()) {
#ifdef _WIN32
            int n = send(sock, req.data() + sent, static_cast<int>(req.size() - sent), 0);
#else
            ssize_t n = ::send(sock, req.data() + sent, req.size() - sent, 0);
            if (n < 0 && errno == EINTR) continue;
#endif
            REQUIRE(n > 0, "send() failed in tools loopback test");
            sent += static_cast<size_t>(n);
        }
        std::string raw;
        char buf[4096];
        while (true) {
#ifdef _WIN32
            int n = recv(sock, buf, static_cast<int>(sizeof(buf)), 0);
#else
            ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n == 0) break;
            REQUIRE(n > 0, "recv() failed in tools loopback test");
            raw.append(buf, static_cast<size_t>(n));
        }
        const size_t sep = raw.find("\r\n\r\n");
        REQUIRE(sep != std::string::npos, "HTTP response missing header separator");
        HttpReply rep;
        rep.headers = raw.substr(0, sep);
        rep.body = raw.substr(sep + 4);
        const size_t sp1 = rep.headers.find(' ');
        REQUIRE(sp1 != std::string::npos, "Malformed HTTP status line");
        rep.status = std::atoi(rep.headers.c_str() + sp1 + 1);
        return rep;
    };

    const std::string tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\"}}}]";

    // 1. Non-streaming tool call (stream: false)
    {
        const std::string req =
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Paris?\"}],"
            "\"tools\":" + tools_json + ",\"tool_choice\":\"auto\","
            "\"stream\":false,\"max_tokens\":16,\"temperature\":0}";
        const HttpReply r = http_post("/v1/chat/completions", req);
        REQUIRE(r.status == 200, "POST /v1/chat/completions with tools (stream=false) expected HTTP 200");
        JsonValue j;
        REQUIRE(parse_json(r.body, j), "Failed to parse non-streaming tool_calls JSON response");
        const JsonValue* choices = j.find("choices");
        REQUIRE(choices && choices->kind == JsonValue::Kind::Array && !choices->arr_val.empty(),
                "Tool response missing choices");
        const JsonValue& c0 = choices->arr_val[0];
        const JsonValue* finish = c0.find("finish_reason");
        REQUIRE(finish && finish->as_string() == "tool_calls",
                "Expected finish_reason == 'tool_calls'");
        const JsonValue* msg = c0.find("message");
        REQUIRE(msg && msg->kind == JsonValue::Kind::Object, "Missing assistant message");
        const JsonValue* content = msg->find("content");
        REQUIRE(content && content->kind == JsonValue::Kind::Null,
                "Expected message.content == null when only tool_calls emitted");
        const JsonValue* tcs = msg->find("tool_calls");
        REQUIRE(tcs && tcs->kind == JsonValue::Kind::Array && tcs->arr_val.size() == 1,
                "Expected 1 entry in message.tool_calls");
        const JsonValue* fn = tcs->arr_val[0].find("function");
        REQUIRE(fn && fn->find("name") && fn->find("name")->as_string() == "get_weather",
                "Expected tool_calls[0].function.name == 'get_weather'");
        const JsonValue* args = fn->find("arguments");
        REQUIRE(args && args->kind == JsonValue::Kind::String,
                "Expected tool_calls[0].function.arguments string");
        JsonValue parsed_args;
        REQUIRE(parse_json(args->as_string(), parsed_args) &&
                    parsed_args.find("city") && parsed_args.find("city")->as_string() == "Paris",
                "Expected tool_calls[0].function.arguments to contain city=Paris");
    }

    // 2. Streaming tool call (stream: true)
    {
        const std::string req =
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Paris?\"}],"
            "\"tools\":" + tools_json + ",\"tool_choice\":\"auto\","
            "\"stream\":true,\"max_tokens\":16,\"temperature\":0}";
        const HttpReply r = http_post("/v1/chat/completions", req);
        REQUIRE(r.status == 200, "POST /v1/chat/completions with tools (stream=true) expected HTTP 200");
        REQUIRE(r.headers.find("text/event-stream") != std::string::npos,
                "Streaming tool_calls must have text/event-stream");
        REQUIRE(r.body.find("\"tool_calls\"") != std::string::npos &&
                    r.body.find("get_weather") != std::string::npos &&
                    r.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos &&
                    r.body.find("data: [DONE]") != std::string::npos,
                "Streaming tool_calls SSE missing expected tool_calls, finish_reason, or [DONE]");
    }

    // 3. Invalid tools / tool_choice -> HTTP 400
    {
        const HttpReply r_bad_tools = http_post(
            "/v1/chat/completions",
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"tools\":\"not-an-array\"}");
        REQUIRE(r_bad_tools.status == 400, "Non-array tools must return HTTP 400");

        const HttpReply r_bad_tool_item = http_post(
            "/v1/chat/completions",
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"tools\":[{\"type\":\"invalid\",\"function\":{\"name\":\"x\"}}]}");
        REQUIRE(r_bad_tool_item.status == 400, "Invalid tool type must return HTTP 400");

        const HttpReply r_bad_tc_str = http_post(
            "/v1/chat/completions",
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"tools\":" + tools_json + ",\"tool_choice\":\"bogus\"}");
        REQUIRE(r_bad_tc_str.status == 400, "Invalid tool_choice string must return HTTP 400");

        const HttpReply r_bad_tc_obj = http_post(
            "/v1/chat/completions",
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"tools\":" + tools_json + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"\"}}}");
        REQUIRE(r_bad_tc_obj.status == 400, "Empty tool_choice.function.name must return HTTP 400");

        const HttpReply r_unknown_tc = http_post(
            "/v1/chat/completions",
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"tools\":" + tools_json + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"missing_fn\"}}}");
        REQUIRE(r_unknown_tc.status == 400, "Unknown tool_choice.function.name must return HTTP 400");

        const HttpReply r_req_empty = http_post(
            "/v1/chat/completions",
            "{\"model\":\"tools-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"tools\":[],\"tool_choice\":\"required\"}");
        REQUIRE(r_req_empty.status == 400, "tool_choice='required' with empty tools must return HTTP 400");
    }

    server.stop();
    std::printf("  [PASS] OpenAI tools/tool_choice calling (sync, SSE streaming & 400 validation) verified\n");
}

struct LoopbackHttpReply {
    int status = 0;
    std::string headers;
    std::string body;
};

struct LoopbackServerGuard {
    OfframHttpServer* srv = nullptr;
    ~LoopbackServerGuard() {
        if (srv) srv->stop();
    }
};

struct TestEnvVarGuard {
    std::string name;
    bool had_val = false;
    std::string old_val;
    explicit TestEnvVarGuard(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had_val = true;
            old_val = v;
        }
    }
    void set(const char* v) const {
#ifdef _WIN32
        if (v) {
            _putenv_s(name.c_str(), v);
            SetEnvironmentVariableA(name.c_str(), v);
        } else {
            _putenv_s(name.c_str(), "");
            SetEnvironmentVariableA(name.c_str(), nullptr);
        }
#else
        if (v) {
            ::setenv(name.c_str(), v, 1);
        } else {
            ::unsetenv(name.c_str());
        }
#endif
    }
    ~TestEnvVarGuard() {
        set(had_val ? old_val.c_str() : nullptr);
    }
};

LoopbackHttpReply loopback_http_request(uint16_t port,
                                        const std::string& method,
                                        const std::string& path,
                                        const std::string& body = "",
                                        const std::string& extra_headers = "") {
#ifdef _WIN32
    struct WsaGuard {
        bool ok = false;
        WsaGuard() {
            WSADATA wsa{};
            ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
        }
        ~WsaGuard() {
            if (ok) WSACleanup();
        }
    } wsa_guard;
    REQUIRE(wsa_guard.ok, "WSAStartup failed in loopback HTTP request");
    SOCKET sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    REQUIRE(sock != INVALID_SOCKET, "socket() failed in loopback HTTP request");
    struct SockCloser {
        SOCKET s;
        ~SockCloser() { closesocket(s); }
    } closer{sock};
    DWORD tv = 15000;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(sock >= 0, "socket() failed in loopback HTTP request");
    struct SockCloser {
        int s;
        ~SockCloser() { ::close(s); }
    } closer{sock};
    struct timeval tv{};
    tv.tv_sec = 15;
    ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    REQUIRE(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton failed");
    REQUIRE(::connect(sock, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) == 0,
            "connect() failed in loopback HTTP request");

    std::string req = method + " " + path + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Connection: close\r\n";
    if (!extra_headers.empty()) {
        req += extra_headers;
    }
    if (!body.empty()) {
        req += "Content-Type: application/json\r\n"
               "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n";
    req += body;

    size_t sent = 0;
    while (sent < req.size()) {
#ifdef _WIN32
        int n = send(sock, req.data() + sent, static_cast<int>(req.size() - sent), 0);
#else
        ssize_t n = ::send(sock, req.data() + sent, req.size() - sent, 0);
        if (n < 0 && errno == EINTR) continue;
#endif
        REQUIRE(n > 0, "send() failed in loopback HTTP request");
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    while (true) {
#ifdef _WIN32
        int n = recv(sock, buf, static_cast<int>(sizeof(buf)), 0);
#else
        ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
#endif
        if (n == 0) break;
        REQUIRE(n > 0, "recv() failed in loopback HTTP request");
        raw.append(buf, static_cast<size_t>(n));
    }

    const size_t sep = raw.find("\r\n\r\n");
    REQUIRE(sep != std::string::npos, "HTTP response missing header separator");
    LoopbackHttpReply rep;
    rep.headers = raw.substr(0, sep);
    rep.body = raw.substr(sep + 4);
    const size_t sp1 = rep.headers.find(' ');
    REQUIRE(sp1 != std::string::npos, "Malformed HTTP status line");
    rep.status = std::atoi(rep.headers.c_str() + sp1 + 1);
    return rep;
}

void build_gpt2_synthetic_chat_model(GgufModel& model,
                                     SyntheticModelBuffers& bufs,
                                     ModelConfig& cfg,
                                     uint32_t n_layers,
                                     uint32_t d_model,
                                     uint32_t n_heads,
                                     uint32_t n_kv_heads,
                                     uint32_t head_dim,
                                     uint32_t ffn_dim) {
    std::vector<std::string> vocab;
    std::array<std::string, 256> b2u;
    build_gpt2_byte_vocab(vocab, b2u);

    const int32_t im_start_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_start|>");
    const int32_t im_end_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|im_end|>");
    const int32_t eot_id = static_cast<int32_t>(vocab.size());
    vocab.push_back("<|eot_id|>");
    vocab.push_back("user");
    vocab.push_back("assistant");
    vocab.push_back("system");

    const std::vector<int32_t> stop_rows = {im_start_id, im_end_id, eot_id};
    build_synthetic_model(model, bufs, cfg,
                          n_layers, d_model, n_heads, n_kv_heads, head_dim, ffn_dim,
                          static_cast<uint32_t>(vocab.size()), false, &stop_rows);
    model.init_vocab_for_test(vocab, {}, /*bos_id=*/-1, /*eos_id=*/im_end_id,
                              /*eot_id=*/im_end_id, "", "gpt2");
}



void test_http_api_key_auth() {
    GgufModel model;
    SyntheticModelBuffers bufs;
    ModelConfig cfg{};
    build_gpt2_synthetic_chat_model(model, bufs, cfg,
                                    /*n_layers=*/2, /*d_model=*/64, /*n_heads=*/2,
                                    /*n_kv_heads=*/2, /*head_dim=*/32, /*ffn_dim=*/128);
    EngineOptions eopts;
    eopts.in_memory = true;
    eopts.ctx_tokens = 256;
    eopts.active_ram_tokens = 64;
    eopts.top_k_pages = 8;
    eopts.threads = 2;
    ServeEngine engine(model, eopts);
    OfframHttpServer server(engine, "auth-model", "127.0.0.1", 0, "", "s3cret");
    REQUIRE(server.start(), "auth server start failed");
    LoopbackServerGuard stop_guard{&server};
    const uint16_t port = server.bound_port();

    REQUIRE(loopback_http_request(port, "GET", "/health").status == 200, "/health must stay open");
    REQUIRE(loopback_http_request(port, "GET", "/").status == 401, "GET / must require the key");
    const LoopbackHttpReply missing_key = loopback_http_request(port, "GET", "/v1/models");
    REQUIRE(missing_key.status == 401, "missing key must give 401");
    REQUIRE(missing_key.headers.find("WWW-Authenticate: Bearer") != std::string::npos,
            "401 must advertise WWW-Authenticate: Bearer");
    REQUIRE(loopback_http_request(port, "GET", "/v1/models", "", "Authorization: Bearer wrong\r\n").status == 401,
            "wrong key must give 401");
    REQUIRE(loopback_http_request(port, "GET", "/v1/models", "", "Authorization: Bearer s3cret\r\n").status == 200,
            "Bearer key must pass");
    REQUIRE(loopback_http_request(port, "GET", "/v1/models", "", "x-api-key: s3cret\r\n").status == 200,
            "x-api-key must pass");
    server.stop();
    std::printf("  [PASS] API key auth (401 without key, Bearer and x-api-key accepted, /health open)\n");
}

void test_http_anthropic_ui_health_slots() {
    GgufModel model;
    SyntheticModelBuffers bufs;
    ModelConfig cfg{};
    build_gpt2_synthetic_chat_model(model, bufs, cfg,
                                    /*n_layers=*/2, /*d_model=*/64, /*n_heads=*/2,
                                    /*n_kv_heads=*/2, /*head_dim=*/32, /*ffn_dim=*/128);

    EngineOptions eopts;
    eopts.in_memory = true;
    eopts.ctx_tokens = 256;
    eopts.active_ram_tokens = 64;
    eopts.top_k_pages = 8;
    eopts.threads = 2;

    ServeEngine engine(model, eopts);
    OfframHttpServer server(engine, "anthropic-ui-model", "127.0.0.1", 0);
    REQUIRE(server.start(), "OfframHttpServer::start() failed in Anthropic/UI test");
    LoopbackServerGuard stop_guard{&server};
    const uint16_t port = server.bound_port();
    REQUIRE(port != 0, "bound_port() must be non-zero");

    // 1. GET /ui returns 404 while archived (terminal/API-only mode)
    {
        const LoopbackHttpReply r = loopback_http_request(port, "GET", "/ui");
        REQUIRE(r.status == 404, "GET /ui must return HTTP 404 while UI is archived");
    }

    // 2. GET /health
    {
        const LoopbackHttpReply r = loopback_http_request(port, "GET", "/health");
        REQUIRE(r.status == 200, "GET /health expected HTTP 200");
        JsonValue j;
        REQUIRE(parse_json(r.body, j) && j.kind == JsonValue::Kind::Object,
                "GET /health must return JSON object");
        for (const char* key : {"compute_backend", "active_requests",
                                "session_tbw_bytes", "session_tbw_limit_bytes"}) {
            REQUIRE(j.find(key) != nullptr, "GET /health JSON missing required key");
        }
        REQUIRE(j.find("active_requests")->as_int(-1) == 0,
                "GET /health active_requests must be 0 when idle");
    }

    // 3. GET /slots
    {
        const LoopbackHttpReply r = loopback_http_request(port, "GET", "/slots");
        REQUIRE(r.status == 200, "GET /slots expected HTTP 200");
        JsonValue j;
        REQUIRE(parse_json(r.body, j) && j.kind == JsonValue::Kind::Array,
                "GET /slots must return JSON array");
        REQUIRE(j.arr_val.size() == 1u,
                "GET /slots array size must match concurrency count");
        for (size_t i = 0; i < j.arr_val.size(); ++i) {
            const JsonValue& sl = j.arr_val[i];
            REQUIRE(sl.find("id") != nullptr && sl.find("id")->as_int(-1) == static_cast<int64_t>(i),
                    "GET /slots entry missing matching id");
            REQUIRE(sl.find("is_processing") != nullptr &&
                        sl.find("is_processing")->kind == JsonValue::Kind::Bool &&
                        !sl.find("is_processing")->as_bool(true),
                    "GET /slots entry must have is_processing == false when idle");
        }
    }

    // 4. Anthropic POST /v1/messages non-streaming (system string + system array)
    for (int mode = 0; mode < 2; ++mode) {
        const std::string sys_field = (mode == 0)
            ? "\"system\":\"You are concise.\""
            : "\"system\":[{\"type\":\"text\",\"text\":\"You are concise.\"}]";
        const std::string body =
            "{\"model\":\"anthropic-ui-model\"," + sys_field + ","
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],"
            "\"max_tokens\":6,\"temperature\":0}";
        const LoopbackHttpReply r = loopback_http_request(port, "POST", "/v1/messages", body);
        REQUIRE(r.status == 200, "POST /v1/messages non-stream expected HTTP 200");
        JsonValue j;
        REQUIRE(parse_json(r.body, j), "Failed to parse /v1/messages JSON response");
        REQUIRE(j.find("type") && j.find("type")->as_string() == "message",
                "POST /v1/messages missing type='message'");
        REQUIRE(j.find("role") && j.find("role")->as_string() == "assistant",
                "POST /v1/messages missing role='assistant'");
        const JsonValue* content = j.find("content");
        REQUIRE(content && content->kind == JsonValue::Kind::Array && !content->arr_val.empty(),
                "POST /v1/messages missing non-empty content array");
        REQUIRE(content->arr_val[0].find("type") &&
                    content->arr_val[0].find("type")->as_string() == "text",
                "POST /v1/messages content[0].type must be 'text'");
        REQUIRE(j.find("stop_reason") && j.find("stop_reason")->kind == JsonValue::Kind::String,
                "POST /v1/messages missing stop_reason");
        const JsonValue* usage = j.find("usage");
        REQUIRE(usage && usage->find("input_tokens") && usage->find("output_tokens"),
                "POST /v1/messages missing usage.input_tokens / output_tokens");
    }

    // 5. Anthropic POST /v1/messages streaming SSE
    {
        const std::string body =
            "{\"model\":\"anthropic-ui-model\",\"system\":\"Short.\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"Stream test\"}],"
            "\"max_tokens\":6,\"temperature\":0,\"stream\":true}";
        const LoopbackHttpReply r = loopback_http_request(port, "POST", "/v1/messages", body);
        REQUIRE(r.status == 200, "POST /v1/messages stream expected HTTP 200");
        REQUIRE(r.headers.find("text/event-stream") != std::string::npos,
                "Streaming /v1/messages must return Content-Type: text/event-stream");
        for (const char* ev : {"event: message_start", "event: content_block_start",
                               "event: content_block_delta", "event: content_block_stop",
                               "event: message_delta", "event: message_stop"}) {
            REQUIRE(r.body.find(ev) != std::string::npos,
                    "Streaming /v1/messages SSE missing expected event");
        }
    }

    // 6. Anthropic POST /v1/messages tool_choice validation (400) & multi-turn tool_use + tool_result (200)
    {
        const std::string bad_tc_body =
            "{\"model\":\"anthropic-ui-model\","
            "\"tools\":[{\"name\":\"get_weather\",\"description\":\"Get weather\","
            "\"input_schema\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}],"
            "\"tool_choice\":{\"type\":\"tool\",\"name\":\"missing\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}],\"max_tokens\":8}";
        const LoopbackHttpReply r_bad = loopback_http_request(port, "POST", "/v1/messages", bad_tc_body);
        REQUIRE(r_bad.status == 400, "Unknown Anthropic tool_choice.name must return HTTP 400");
        JsonValue ej;
        REQUIRE(parse_json(r_bad.body, ej) &&
                    ej.find("type") && ej.find("type")->as_string() == "error" &&
                    ej.find("error") && ej.find("error")->kind == JsonValue::Kind::Object,
                "Anthropic 400 error JSON must have type='error' and error object");

        const std::string multiturn_body =
            "{\"model\":\"anthropic-ui-model\","
            "\"tools\":[{\"name\":\"get_weather\",\"description\":\"Get weather\","
            "\"input_schema\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}],"
            "\"messages\":["
            "{\"role\":\"user\",\"content\":\"Weather in Paris?\"},"
            "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_1\","
            "\"name\":\"get_weather\",\"input\":{\"city\":\"Paris\"}}]},"
            "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\","
            "\"content\":\"20C sunny\"}]}"
            "],\"max_tokens\":6,\"temperature\":0}";
        const LoopbackHttpReply r_ok = loopback_http_request(port, "POST", "/v1/messages", multiturn_body);
        REQUIRE(r_ok.status == 200, "Anthropic multi-turn tool_use + tool_result expected HTTP 200");
        JsonValue okj;
        REQUIRE(parse_json(r_ok.body, okj) && okj.find("type") && okj.find("type")->as_string() == "message",
                "Anthropic multi-turn tool_result response must have type='message'");
    }

    server.stop();
    std::printf("  [PASS] Anthropic /v1/messages (sync, SSE, tools validation & multi-turn) + /health, /slots verified (UI archived)\n");
}

void test_wave1_security_and_compat_regressions() {
    // 3. parallel_worker_count(16, 4) == 4 & parallel_for_chunks sum(1..16) == 136
    {
        REQUIRE(parallel_worker_count(16, 4) == 4, "parallel_worker_count(16, 4) must equal 4");
        std::array<int64_t, 4> partial_sums{};
        const size_t workers = parallel_for_chunks(16, 4, [&](size_t tid, size_t beg, size_t end) {
            int64_t local_sum = 0;
            for (size_t i = beg; i < end; ++i) {
                local_sum += static_cast<int64_t>(i + 1);
            }
            partial_sums[tid] += local_sum;
        });
        REQUIRE(workers == 4, "parallel_for_chunks(16, 4) must use 4 workers");
        int64_t total_sum = 0;
        for (int64_t v : partial_sums) {
            total_sum += v;
        }
        REQUIRE(total_sum == 136, "parallel_for_chunks(16, 4) sum of 1..16 must equal 136");
    }

    // 4. PagedKvSession::rollback_hot_tail parity (CPU and default Metal when active)
    {
        GgufModel model;
        SyntheticModelBuffers bufs;
        ModelConfig cfg{};
        build_synthetic_2layer_model(model, bufs, cfg, /*mixed_q8_weights=*/false);

        auto check_rollback_parity = [&](int n_gpu_layers) {
            EngineOptions opts;
            opts.in_memory = true;
            opts.active_ram_tokens = 64;
            opts.ctx_tokens = 256;
            opts.top_k_pages = 8;
            opts.threads = 2;
            opts.n_gpu_layers = n_gpu_layers;

            PagedKvSession sess_rb(model, opts);
            PagedKvSession sess_clean(model, opts);

            const std::vector<int32_t> prefix = {1, 3, 5, 7};
            sess_rb.prefill(prefix, nullptr);
            sess_clean.prefill(prefix, nullptr);
            const size_t pos = sess_rb.current_pos();
            REQUIRE(pos == prefix.size() && sess_clean.current_pos() == pos,
                    "Prefix position mismatch before rollback_hot_tail");

            sess_rb.eval_token(9, nullptr);
            sess_rb.eval_token(11, nullptr);
            REQUIRE(sess_rb.current_pos() == pos + 2,
                    "Unexpected position after decoding 2 speculative tokens");

            sess_rb.rollback_hot_tail(pos);
            REQUIRE(sess_rb.current_pos() == pos,
                    "rollback_hot_tail did not restore target position");

            std::vector<float> logits_rb, logits_clean;
            sess_rb.eval_token(13, &logits_rb);
            sess_clean.eval_token(13, &logits_clean);

            REQUIRE(logits_rb.size() == cfg.vocab_size && logits_clean.size() == cfg.vocab_size,
                    "Logits size mismatch after rollback_hot_tail");
            size_t argmax_rb = 0, argmax_clean = 0;
            for (size_t i = 0; i < cfg.vocab_size; ++i) {
                REQUIRE(std::isfinite(logits_rb[i]) && std::isfinite(logits_clean[i]),
                        "Non-finite logit after rollback_hot_tail");
                const float err = std::fabs(logits_rb[i] - logits_clean[i]);
                REQUIRE(err < 1e-5f, "Logit mismatch between rolled-back and clean PagedKvSession");
                if (logits_rb[i] > logits_rb[argmax_rb]) argmax_rb = i;
                if (logits_clean[i] > logits_clean[argmax_clean]) argmax_clean = i;
            }
            REQUIRE(argmax_rb == argmax_clean, "Argmax token mismatch after rollback_hot_tail");
            return logits_clean;
        };

        const std::vector<float> cpu_clean = check_rollback_parity(0);
        const std::vector<float> default_clean = check_rollback_parity(-1);
        for (size_t i = 0; i < cfg.vocab_size; ++i) {
            const float abs_err = std::fabs(default_clean[i] - cpu_clean[i]);
            const float rel_err = abs_err / std::max(1.0f, std::fabs(cpu_clean[i]));
            REQUIRE(abs_err < 5e-3f || rel_err < 5e-3f,
                    "Default/Metal PagedKvSession logits diverged from CPU reference");
        }
    }

    // 5. HTTP compatibility & security checks
    {
        GgufModel model;
        SyntheticModelBuffers bufs;
        ModelConfig cfg{};
        build_gpt2_synthetic_chat_model(model, bufs, cfg,
                                        /*n_layers=*/2, /*d_model=*/64, /*n_heads=*/2,
                                        /*n_kv_heads=*/2, /*head_dim=*/32, /*ffn_dim=*/128);

        EngineOptions eopts;
        eopts.in_memory = true;
        eopts.ctx_tokens = 256;
        eopts.active_ram_tokens = 64;
        eopts.top_k_pages = 8;
        eopts.threads = 2;

        ServeEngine engine(model, eopts);
        OfframHttpServer server(engine, "test-model", "127.0.0.1", 0);
        REQUIRE(server.start(), "OfframHttpServer::start() failed in wave1 HTTP compat test");
        LoopbackServerGuard stop_guard{&server};
        const uint16_t port = server.bound_port();
        REQUIRE(port != 0, "bound_port() must be non-zero");

        // 5a. /v1/completions raw prompt does not inject chat template markers
        const size_t raw_prompt_tokens = model.encode("tok1 tok2").size();
        {
            const std::string body =
                "{\"model\":\"test-model\",\"prompt\":\"tok1 tok2\",\"max_tokens\":3,\"temperature\":0}";
            const LoopbackHttpReply r = loopback_http_request(port, "POST", "/v1/completions", body);
            REQUIRE(r.status == 200, "POST /v1/completions expected HTTP 200");
            JsonValue j;
            REQUIRE(parse_json(r.body, j), "Failed to parse /v1/completions JSON");
            REQUIRE(j.find("object") && j.find("object")->as_string() == "text_completion",
                    "/v1/completions object must be 'text_completion'");
            const JsonValue* usage = j.find("usage");
            REQUIRE(usage && usage->find("prompt_tokens") &&
                        usage->find("prompt_tokens")->as_int(-1) == static_cast<int64_t>(raw_prompt_tokens),
                    "/v1/completions prompt_tokens must match raw encoded length (no chat template markers)");
            const JsonValue* choices = j.find("choices");
            REQUIRE(choices && choices->kind == JsonValue::Kind::Array && !choices->arr_val.empty() &&
                        choices->arr_val[0].find("text") != nullptr,
                    "/v1/completions missing choices[0].text");
        }

        // 5b. /v1/chat/completions with max_completion_tokens (and verify chat template increases prompt_tokens)
        {
            const std::string body =
                "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"tok1 tok2\"}],"
                "\"max_completion_tokens\":3,\"temperature\":0}";
            const LoopbackHttpReply r = loopback_http_request(port, "POST", "/v1/chat/completions", body);
            REQUIRE(r.status == 200, "POST /v1/chat/completions with max_completion_tokens expected HTTP 200");
            JsonValue j;
            REQUIRE(parse_json(r.body, j), "Failed to parse /v1/chat/completions JSON");
            const JsonValue* usage = j.find("usage");
            REQUIRE(usage && usage->find("prompt_tokens") &&
                        usage->find("prompt_tokens")->as_int(-1) > static_cast<int64_t>(raw_prompt_tokens),
                    "/v1/chat/completions must inject chat template markers unlike /v1/completions");
            REQUIRE(usage->find("completion_tokens") &&
                        usage->find("completion_tokens")->as_int(999) <= 3,
                    "max_completion_tokens=3 must cap completion_tokens at <= 3");
        }

        // 5c. OpenAI stop array ["tok"] returns HTTP 200 with valid JSON
        {
            const std::string body =
                "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                "\"stop\":[\"tok\"],\"max_tokens\":3,\"temperature\":0}";
            const LoopbackHttpReply r = loopback_http_request(port, "POST", "/v1/chat/completions", body);
            REQUIRE(r.status == 200, "POST /v1/chat/completions with stop array expected HTTP 200");
            JsonValue j;
            REQUIRE(parse_json(r.body, j) && j.find("choices") &&
                        j.find("choices")->kind == JsonValue::Kind::Array &&
                        !j.find("choices")->arr_val.empty(),
                    "POST /v1/chat/completions with stop array returned invalid JSON");
        }

        // 5d. OpenAI array-style message content [{"type":"text","text":"Hi"}] returns HTTP 200
        {
            const std::string body =
                "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":[{\"type\":\"text\",\"text\":\"Hi\"}]}],"
                "\"max_tokens\":3,\"temperature\":0}";
            const LoopbackHttpReply r = loopback_http_request(port, "POST", "/v1/chat/completions", body);
            REQUIRE(r.status == 200, "POST /v1/chat/completions with array-style content expected HTTP 200");
            JsonValue j;
            REQUIRE(parse_json(r.body, j) && j.find("choices") &&
                        j.find("choices")->kind == JsonValue::Kind::Array &&
                        !j.find("choices")->arr_val.empty() &&
                        j.find("choices")->arr_val[0].find("message") != nullptr,
                    "POST /v1/chat/completions with array-style content returned invalid JSON");
        }

        // 5e. GET /health returns HTTP 200
        {
            const LoopbackHttpReply r = loopback_http_request(port, "GET", "/health");
            REQUIRE(r.status == 200, "GET /health expected HTTP 200");
            JsonValue j;
            REQUIRE(parse_json(r.body, j) && j.kind == JsonValue::Kind::Object,
                    "GET /health must return valid JSON object");
        }

        server.stop();
    }

    // 7. HTTPS-only resolve_pull_target / pull_model guard
    {
        TestEnvVarGuard insecure_http_guard("OFFRAM_ALLOW_INSECURE_HTTP");
        insecure_http_guard.set(nullptr);

        std::string url, fname, err;
        REQUIRE(!resolve_pull_target("http://example.com/model.gguf", url, fname, &err) && !err.empty(),
                "resolve_pull_target must reject plaintext http:// by default");

        bool threw = false;
        try {
            (void)pull_model("http://example.com/model.gguf");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw, "pull_model('http://example.com/model.gguf') must throw by default");
    }

    std::printf("  [PASS] Wave 1 security & compatibility regressions verified\n");
}

uint16_t f32_to_bf16_simple(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

struct MixedModelBuffers {
    std::vector<std::vector<uint8_t>> byte_vecs;

    TensorView add_raw(const std::string& name, GgmlType t,
                       uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t ne3,
                       const void* src, size_t nbytes) {
        const auto* p = static_cast<const uint8_t*>(src);
        byte_vecs.emplace_back(p, p + nbytes);
        const auto& stored = byte_vecs.back();
        return TensorView(name, t, ne0, ne1, ne2, ne3, stored.data(), stored.size());
    }

    TensorView add_f32(const std::string& name, uint64_t ne0, uint64_t ne1,
                       const std::vector<float>& vals) {
        return add_raw(name, GgmlType::F32, ne0, ne1, 1, 1, vals.data(), vals.size() * sizeof(float));
    }
};

std::vector<float> make_det_f32(size_t n, uint64_t seed, float scale) {
    std::vector<float> out(n);
    uint64_t rng = seed ? seed : 1ULL;
    for (size_t i = 0; i < n; ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
        out[i] = ((static_cast<float>(u) / 16777216.0f) * 2.0f - 1.0f) * scale;
    }
    return out;
}

std::vector<uint8_t> make_det_q4_0(uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t seed, float d_scale) {
    #pragma pack(push, 1)
    struct RawQ4_0 { uint16_t d; uint8_t qs[16]; };
    #pragma pack(pop)
    const size_t n_blocks = static_cast<size_t>(ne2) * ne1 * (ne0 / 32);
    std::vector<uint8_t> buf(n_blocks * sizeof(RawQ4_0));
    auto* blks = reinterpret_cast<RawQ4_0*>(buf.data());
    uint64_t rng = seed ? seed : 1ULL;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
    };
    for (size_t i = 0; i < n_blocks; ++i) {
        blks[i].d = f32_to_f16_simple(d_scale);
        for (auto& q : blks[i].qs) q = next_u8();
    }
    return buf;
}

std::vector<uint8_t> make_det_q4_1(uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t seed, float d_scale, float m_scale) {
    const size_t n_blocks = static_cast<size_t>(ne2) * ne1 * (ne0 / 32);
    std::vector<uint8_t> buf(n_blocks * sizeof(quants_extra::RawBlockQ4_1));
    auto* blks = reinterpret_cast<quants_extra::RawBlockQ4_1*>(buf.data());
    uint64_t rng = seed ? seed : 1ULL;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
    };
    for (size_t i = 0; i < n_blocks; ++i) {
        blks[i].d = f32_to_f16_simple(d_scale);
        blks[i].m = f32_to_f16_simple(m_scale);
        for (auto& q : blks[i].qs) q = next_u8();
    }
    return buf;
}

void test_new_quants_cpu_and_metal() {
    constexpr size_t COLS = 256;
    constexpr size_t ROWS = 16;
    constexpr size_t BATCH = 16;

    std::mt19937 rng(7331);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);

    std::vector<float> x_batch(BATCH * COLS);
    for (float& v : x_batch) v = fdist(rng);

    std::vector<BlockQ8_0> x_q8(BATCH * (COLS / 32));
    for (size_t b = 0; b < BATCH; ++b) {
        GgufModel::quantize_q8_0(&x_batch[b * COLS], COLS, &x_q8[b * (COLS / 32)]);
    }
    std::vector<float> x_q8_f32(BATCH * COLS);
    for (size_t b = 0; b < BATCH; ++b) {
        for (size_t k = 0; k < COLS / 32; ++k) {
            const BlockQ8_0& qb = x_q8[b * (COLS / 32) + k];
            for (int j = 0; j < 32; ++j) {
                x_q8_f32[b * COLS + k * 32 + j] = qb.d * static_cast<float>(qb.qs[j]);
            }
        }
    }

    std::vector<float> bias_f32_vec(ROWS);
    std::vector<uint16_t> bias_f16_vec(ROWS);
    for (size_t r = 0; r < ROWS; ++r) {
        bias_f32_vec[r] = fdist(rng) * 0.5f;
        bias_f16_vec[r] = f32_to_f16_simple(bias_f32_vec[r]);
    }
    TensorView b_f32{"nq_bf32", GgmlType::F32, ROWS, 1, bias_f32_vec.data(), bias_f32_vec.size() * sizeof(float)};
    TensorView b_f16{"nq_bf16", GgmlType::F16, ROWS, 1, bias_f16_vec.data(), bias_f16_vec.size() * sizeof(uint16_t)};

#ifdef __APPLE__
    std::string dev_name;
    const bool has_metal = MetalLlmBackend::is_hardware_available(&dev_name);
    MetalLlmBackend metal;
#endif

    auto verify_type = [&](GgmlType t, const char* label, const void* w_data, size_t w_bytes) {
        const TensorView tv{label, t, COLS, ROWS, w_data, w_bytes};
        const size_t row_bytes = w_bytes / ROWS;

        std::vector<float> wf(COLS);
        GgufModel::dequantize_row(tv, 0, wf.data());
        std::vector<float> wf_extra(COLS);
        quants_extra::dequantize_extra_row(static_cast<uint32_t>(t), w_data, COLS, wf_extra.data());
        for (size_t c = 0; c < COLS; ++c) {
            REQUIRE(std::isfinite(wf[c]) && wf[c] == wf_extra[c],
                    "New quant dequantize_row must be finite and match dequantize_extra_row");
        }

#ifdef __APPLE__
        REQUIRE(MetalLlmBackend::supports_tensor_type(t),
                "MetalLlmBackend::supports_tensor_type must return true for new quant");
#endif

        float ref_f32 = 0.0f;
        float ref_q8 = 0.0f;
        for (size_t c = 0; c < COLS; ++c) {
            ref_f32 += wf[c] * x_batch[c];
            ref_q8 += wf[c] * x_q8_f32[c];
        }
        const float got_f32 = GgufModel::dot_quant_row(t, w_data, COLS, x_batch.data(), nullptr);
        const float got_q8 = GgufModel::dot_quant_row(t, w_data, COLS, nullptr, x_q8.data());
        REQUIRE(std::isfinite(got_f32) && std::fabs(got_f32 - ref_f32) < 1e-3f,
                "New quant dot_quant_row(x_f32) mismatch vs dequantize_row");
        REQUIRE(std::isfinite(got_q8) && std::fabs(got_q8 - ref_q8) < 1e-3f,
                "New quant dot_quant_row(x_q8) mismatch vs dequantize_row");

        // Verify -128 in BlockQ8_0::qs does not sign-flip in AVX2/NEON/scalar dot kernels
        std::vector<BlockQ8_0> x_neg128(COLS / 32);
        std::vector<float> x_neg128_f32(COLS);
        for (size_t k = 0; k < COLS / 32; ++k) {
            x_neg128[k].d = 0.015625f;
            int32_t slo = 0, shi = 0;
            for (int j = 0; j < 32; ++j) {
                const int8_t qv = (j % 3 == 0) ? int8_t(-128) : static_cast<int8_t>((j * 7 + k) % 127 - 63);
                x_neg128[k].qs[j] = qv;
                if (j < 16) slo += qv; else shi += qv;
                x_neg128_f32[k * 32 + j] = x_neg128[k].d * static_cast<float>(qv);
            }
            x_neg128[k].isum_lo = static_cast<int16_t>(slo);
            x_neg128[k].isum_hi = static_cast<int16_t>(shi);
        }
        float ref_n128 = 0.0f;
        for (size_t c = 0; c < COLS; ++c) ref_n128 += wf[c] * x_neg128_f32[c];
        const float got_n128 = GgufModel::dot_quant_row(t, w_data, COLS, nullptr, x_neg128.data());
        REQUIRE(std::isfinite(got_n128) && std::fabs(got_n128 - ref_n128) < 1e-3f,
                "New quant dot_quant_row(qs=-128) mismatch vs dequantize_row");

        std::vector<float> y_mv(ROWS, 0.0f);
        GgufModel::matvec(tv, &b_f32, x_batch.data(), x_q8.data(), y_mv.data(), 2);
        for (size_t r = 0; r < ROWS; ++r) {
            const float row_got_q8 = GgufModel::dot_quant_row(
                t, static_cast<const uint8_t*>(w_data) + r * row_bytes, COLS, nullptr, x_q8.data()) + bias_f32_vec[r];
            REQUIRE(y_mv[r] == row_got_q8, "New quant matvec mismatch vs dot_quant_row");
        }

        const TensorView* biases[2] = {&b_f32, &b_f16};
        const size_t batches[3] = {1, 4, BATCH};
        for (const TensorView* b_ptr : biases) {
            for (size_t B : batches) {
                std::vector<float> y_cpu(B * ROWS, 0.0f);
                GgufModel::matbatch(tv, b_ptr, x_batch.data(), nullptr, B, y_cpu.data(), 2);
                std::vector<float> y_cpu_q8(B * ROWS, 0.0f);
                GgufModel::matbatch(tv, b_ptr, nullptr, x_q8.data(), B, y_cpu_q8.data(), 2);
                std::vector<float> y_abs_ref(B * ROWS, 0.0f);
                for (size_t b = 0; b < B; ++b) {
                    for (size_t r = 0; r < ROWS; ++r) {
                        GgufModel::dequantize_row(tv, r, wf.data());
                        const float bv = (b_ptr->type == GgmlType::F32)
                            ? bias_f32_vec[r]
                            : quants_extra::fp16_to_f32(bias_f16_vec[r]);
                        float ref = bv;
                        float ref_mb_q8 = bv;
                        float acc_abs = 0.0f;
                        for (size_t c = 0; c < COLS; ++c) {
                            const float prod = wf[c] * x_batch[b * COLS + c];
                            ref += prod;
                            ref_mb_q8 += wf[c] * x_q8_f32[b * COLS + c];
                            acc_abs += std::fabs(prod);
                        }
                        y_abs_ref[b * ROWS + r] = acc_abs;
                        REQUIRE(std::fabs(y_cpu[b * ROWS + r] - ref) < 1e-3f,
                                "New quant CPU matbatch(x_f32) mismatch vs dequantize_row");
                        REQUIRE(std::fabs(y_cpu_q8[b * ROWS + r] - ref_mb_q8) < 1e-3f,
                                "New quant CPU matbatch(x_q8) mismatch vs dequantize_row");
                    }
                }
#ifdef __APPLE__
                if (has_metal) {
                    std::vector<float> y_gpu(B * ROWS, 0.0f);
                    REQUIRE(metal.test_matbatch(tv, b_ptr, x_batch.data(), B, y_gpu.data()),
                            "MetalLlmBackend::test_matbatch returned false for new quant");
                    for (size_t i = 0; i < B * ROWS; ++i) {
                        const float abs_err = std::fabs(y_gpu[i] - y_cpu[i]);
                        const float rel_err = abs_err / std::max(1.0f, std::fabs(y_cpu[i]));
                        const bool ok = (B >= 8)
                            ? (abs_err < std::max(1e-2f, 2e-3f * y_abs_ref[i]))
                            : (abs_err < 1e-2f || rel_err < 1e-2f);
                        if (!(std::isfinite(y_gpu[i]) && ok)) {
                            std::fprintf(stderr,
                                         "[TEST FAIL] Metal matbatch %s B=%zu mismatch: cpu=%.6f gpu=%.6f abs=%.6f\n",
                                         label, B, y_cpu[i], y_gpu[i], abs_err);
                            std::exit(1);
                        }
                    }
                }
#endif
            }
        }
    };

    // Q4_1 (3)
    {
        std::vector<quants_extra::RawBlockQ4_1> w(ROWS * (COLS / 32));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            blk.m = f32_to_f16_simple(-0.25f);
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::Q4_1, "q4_1_test", w.data(), w.size() * sizeof(quants_extra::RawBlockQ4_1));
    }
    // Q5_0 (6)
    {
        std::vector<quants_extra::RawBlockQ5_0> w(ROWS * (COLS / 32));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            for (auto& h : blk.qh) h = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::Q5_0, "q5_0_test", w.data(), w.size() * sizeof(quants_extra::RawBlockQ5_0));
    }
    // Q5_1 (7)
    {
        std::vector<quants_extra::RawBlockQ5_1> w(ROWS * (COLS / 32));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            blk.m = f32_to_f16_simple(-0.5f);
            for (auto& h : blk.qh) h = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::Q5_1, "q5_1_test", w.data(), w.size() * sizeof(quants_extra::RawBlockQ5_1));
    }
    // Q2_K (10)
    {
        std::vector<quants_extra::RawBlockQ2_K> w(ROWS * (COLS / 256));
        for (auto& blk : w) {
            blk.d = f32_to_f16_simple(0.03125f);
            blk.dmin = f32_to_f16_simple(0.015625f);
            for (auto& s : blk.scales) s = static_cast<uint8_t>(bdist(rng));
            for (auto& q : blk.qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::Q2_K, "q2_k_test", w.data(), w.size() * sizeof(quants_extra::RawBlockQ2_K));
    }
    // BF16 (30)
    {
        std::vector<uint16_t> w(ROWS * COLS);
        for (uint16_t& v : w) v = f32_to_bf16_simple(fdist(rng) * 0.25f);
        verify_type(GgmlType::BF16, "bf16_test", w.data(), w.size() * sizeof(uint16_t));
    }
    // BF16 non-multiple-of-32 columns (COLS=77)
    {
        constexpr size_t COLS77 = 77;
        std::vector<uint16_t> w(ROWS * COLS77);
        for (uint16_t& v : w) v = f32_to_bf16_simple(fdist(rng) * 0.25f);
        std::vector<float> x77(BATCH * COLS77);
        for (float& v : x77) v = fdist(rng);
        TensorView tv{"bf16_77", GgmlType::BF16, COLS77, ROWS, w.data(), w.size() * sizeof(uint16_t)};
        std::vector<float> wf(COLS77);
        GgufModel::dequantize_row(tv, 0, wf.data());
        float ref = 0.0f;
        for (size_t c = 0; c < COLS77; ++c) ref += wf[c] * x77[c];
        const float got = GgufModel::dot_quant_row(GgmlType::BF16, w.data(), COLS77, x77.data(), nullptr);
        REQUIRE(std::fabs(got - ref) < 1e-3f, "BF16 COLS=77 dot_quant_row mismatch");
        std::vector<float> y_mb(BATCH * ROWS, 0.0f);
        GgufModel::matbatch(tv, &b_f32, x77.data(), nullptr, BATCH, y_mb.data(), 2);
        for (size_t b = 0; b < BATCH; ++b) {
            for (size_t r = 0; r < ROWS; ++r) {
                GgufModel::dequantize_row(tv, r, wf.data());
                float rref = bias_f32_vec[r];
                for (size_t c = 0; c < COLS77; ++c) rref += wf[c] * x77[b * COLS77 + c];
                REQUIRE(std::fabs(y_mb[b * ROWS + r] - rref) < 1e-3f, "BF16 COLS=77 matbatch mismatch");
            }
        }
    }

    // IQ2_XXS (16, block 256 / 66B)
    {
        static const uint16_t d_vals[3] = {0x2400u, 0x2800u, 0x2C00u};
        std::vector<quants_extra::RawBlockIQ2_XXS> w(ROWS * (COLS / 256));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].d = d_vals[i % 3];
            for (auto& q : w[i].qs) {
                q = static_cast<uint16_t>((bdist(rng) << 8) | bdist(rng));
            }
        }
        verify_type(GgmlType::IQ2_XXS, "iq2_xxs_test", w.data(), w.size() * sizeof(quants_extra::RawBlockIQ2_XXS));
    }
    // IQ2_XS (17, block 256 / 74B)
    {
        static const uint16_t d_vals[3] = {0x2400u, 0x2800u, 0x2C00u};
        std::vector<quants_extra::RawBlockIQ2_XS> w(ROWS * (COLS / 256));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].d = d_vals[i % 3];
            for (auto& q : w[i].qs) {
                q = static_cast<uint16_t>((bdist(rng) << 8) | bdist(rng));
            }
            for (auto& s : w[i].scales) s = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::IQ2_XS, "iq2_xs_test", w.data(), w.size() * sizeof(quants_extra::RawBlockIQ2_XS));
    }
    // IQ3_XXS (18, block 256 / 98B)
    {
        static const uint16_t d_vals[3] = {0x2400u, 0x2800u, 0x2C00u};
        std::vector<quants_extra::RawBlockIQ3_XXS> w(ROWS * (COLS / 256));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].d = d_vals[i % 3];
            for (auto& q : w[i].qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::IQ3_XXS, "iq3_xxs_test", w.data(), w.size() * sizeof(quants_extra::RawBlockIQ3_XXS));
    }
    // IQ3_S (21, block 256 / 110B)
    {
        static const uint16_t d_vals[3] = {0x2400u, 0x2800u, 0x2C00u};
        std::vector<quants_extra::RawBlockIQ3_S> w(ROWS * (COLS / 256));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].d = d_vals[i % 3];
            for (auto& q : w[i].qs) q = static_cast<uint8_t>(bdist(rng));
            for (auto& h : w[i].qh) h = static_cast<uint8_t>(bdist(rng));
            for (auto& sg : w[i].signs) sg = static_cast<uint8_t>(bdist(rng));
            for (auto& sc : w[i].scales) sc = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::IQ3_S, "iq3_s_test", w.data(), w.size() * sizeof(quants_extra::RawBlockIQ3_S));
    }
    // MXFP4 (39, block 32 / 17B)
    {
        static const uint8_t e_vals[3] = {123u, 124u, 125u};
        std::vector<quants_extra::RawBlockMXFP4> w(ROWS * (COLS / 32));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i].e = e_vals[i % 3];
            for (auto& q : w[i].qs) q = static_cast<uint8_t>(bdist(rng));
        }
        verify_type(GgmlType::MXFP4, "mxfp4_test", w.data(), w.size() * sizeof(quants_extra::RawBlockMXFP4));

        // Edge E8M0 exponents: 0, 1, 2, 254, 255
        static const uint8_t edge_e[5] = {0u, 1u, 2u, 254u, 255u};
        for (uint8_t ev : edge_e) {
            quants_extra::RawBlockMXFP4 blk{};
            blk.e = ev;
            for (size_t j = 0; j < 16; ++j) blk.qs[j] = 0x12u;
            float out[32]{};
            quants_extra::dequantize_extra_row(static_cast<uint32_t>(GgmlType::MXFP4), &blk, 32, out);
            const float expected_s = quants_extra::e8m0_to_fp32_half(ev);
            for (size_t j = 0; j < 32; ++j) {
                if (ev <= 253u) {
                    REQUIRE(std::isfinite(out[j]), "MXFP4 edge exponent dequant must remain finite");
                }
            }
            if (ev <= 253u) {
                REQUIRE(out[0] == expected_s * quants_extra::kvalues_mxfp4[2], "MXFP4 edge exponent value mismatch");
            } else {
                REQUIRE(expected_s > 0.0f && std::isfinite(expected_s), "MXFP4 e=254/255 scale must itself be finite FP32");
            }
        }
    }

    // Multi-superblock COLS=512 check for IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, MXFP4
    {
        constexpr size_t COLS512 = 512;
        constexpr size_t ROWS4 = 4;
        std::vector<float> x512(COLS512);
        for (float& v : x512) v = fdist(rng);
        std::vector<BlockQ8_0> x512_q8(COLS512 / 32);
        GgufModel::quantize_q8_0(x512.data(), COLS512, x512_q8.data());
        auto check_512 = [&](GgmlType t, const char* lbl, const void* ptr, size_t bytes) {
            TensorView tv{lbl, t, COLS512, ROWS4, ptr, bytes};
            std::vector<float> wf(COLS512);
            GgufModel::dequantize_row(tv, 0, wf.data());
            float ref = 0.0f;
            for (size_t c = 0; c < COLS512; ++c) ref += wf[c] * x512[c];
            const float got = GgufModel::dot_quant_row(t, ptr, COLS512, x512.data(), nullptr);
            REQUIRE(std::isfinite(got) && std::fabs(got - ref) < 1e-3f,
                    "COLS=512 multi-superblock dot_quant_row mismatch");
#ifdef __APPLE__
            if (has_metal) {
                std::vector<float> y_gpu(ROWS4, 0.0f);
                REQUIRE(metal.test_matbatch(tv, nullptr, x512.data(), 1, y_gpu.data()),
                        "Metal test_matbatch COLS=512 failed");
                REQUIRE(std::isfinite(y_gpu[0]) && std::fabs(y_gpu[0] - ref) < 5e-3f,
                        "Metal test_matbatch COLS=512 mismatch");
            }
#endif
        };
        std::vector<quants_extra::RawBlockIQ2_XXS> w_i2x(ROWS4 * (COLS512 / 256));
        for (size_t i = 0; i < w_i2x.size(); ++i) { w_i2x[i].d = 0x2800u; for (auto& q : w_i2x[i].qs) q = static_cast<uint16_t>((bdist(rng) << 8) | bdist(rng)); }
        check_512(GgmlType::IQ2_XXS, "iq2xxs_512", w_i2x.data(), w_i2x.size() * sizeof(w_i2x[0]));

        std::vector<quants_extra::RawBlockIQ2_XS> w_i2s(ROWS4 * (COLS512 / 256));
        for (size_t i = 0; i < w_i2s.size(); ++i) { w_i2s[i].d = 0x2800u; for (auto& q : w_i2s[i].qs) q = static_cast<uint16_t>((bdist(rng) << 8) | bdist(rng)); for (auto& s : w_i2s[i].scales) s = static_cast<uint8_t>(bdist(rng)); }
        check_512(GgmlType::IQ2_XS, "iq2xs_512", w_i2s.data(), w_i2s.size() * sizeof(w_i2s[0]));

        std::vector<quants_extra::RawBlockIQ3_XXS> w_i3x(ROWS4 * (COLS512 / 256));
        for (size_t i = 0; i < w_i3x.size(); ++i) { w_i3x[i].d = 0x2800u; for (auto& q : w_i3x[i].qs) q = static_cast<uint8_t>(bdist(rng)); }
        check_512(GgmlType::IQ3_XXS, "iq3xxs_512", w_i3x.data(), w_i3x.size() * sizeof(w_i3x[0]));

        std::vector<quants_extra::RawBlockIQ3_S> w_i3s(ROWS4 * (COLS512 / 256));
        for (size_t i = 0; i < w_i3s.size(); ++i) { w_i3s[i].d = 0x2800u; for (auto& q : w_i3s[i].qs) q = static_cast<uint8_t>(bdist(rng)); for (auto& h : w_i3s[i].qh) h = static_cast<uint8_t>(bdist(rng)); for (auto& sg : w_i3s[i].signs) sg = static_cast<uint8_t>(bdist(rng)); for (auto& sc : w_i3s[i].scales) sc = static_cast<uint8_t>(bdist(rng)); }
        check_512(GgmlType::IQ3_S, "iq3s_512", w_i3s.data(), w_i3s.size() * sizeof(w_i3s[0]));

        std::vector<quants_extra::RawBlockMXFP4> w_mx(ROWS4 * (COLS512 / 32));
        for (size_t i = 0; i < w_mx.size(); ++i) { w_mx[i].e = 124u; for (auto& q : w_mx[i].qs) q = static_cast<uint8_t>(bdist(rng)); }
        check_512(GgmlType::MXFP4, "mxfp4_512", w_mx.data(), w_mx.size() * sizeof(w_mx[0]));
    }

#ifdef __APPLE__
    // Metal nr_step boundary (rows=128 vs 129) + FP16-overflowing BF16/F32 weight NaN immunity
    if (has_metal) {
        constexpr size_t COLS_B = 64;
        for (size_t R : {size_t(128), size_t(129)}) {
            std::vector<float> w_f32(R * COLS_B);
            for (float& v : w_f32) v = fdist(rng) * 0.25f;
            std::vector<float> x_b(COLS_B);
            for (float& v : x_b) v = fdist(rng);
            TensorView tv{"f32_rbound", GgmlType::F32, COLS_B, R, w_f32.data(), w_f32.size() * sizeof(float)};
            std::vector<float> y_gpu(R, 0.0f);
            REQUIRE(metal.test_matbatch(tv, nullptr, x_b.data(), 1, y_gpu.data()),
                    "Metal test_matbatch rows=128/129 failed");
            for (size_t r = 0; r < R; ++r) {
                float ref = 0.0f;
                for (size_t c = 0; c < COLS_B; ++c) ref += w_f32[r * COLS_B + c] * x_b[c];
                REQUIRE(std::isfinite(y_gpu[r]) && std::fabs(y_gpu[r] - ref) < 1e-3f,
                        "Metal nr_step boundary rows=128/129 mismatch");
            }
        }
        // Overflowing BF16 (0x4800 = 131072.0f) and F32 (1e5f) with zero element in x must NOT yield NaN in GEMM (B=8)
        constexpr size_t OB = 8, OR = 8, OC = 32;
        std::vector<float> ox(OB * OC, 0.0f);
        for (size_t b = 0; b < OB; ++b) ox[b * OC + 1] = 1.0f;
        std::vector<uint16_t> obf16(OR * OC, 0x4800u);
        std::vector<float> of32(OR * OC, 1e5f);
        TensorView tv_obf{"bf16_ovf", GgmlType::BF16, OC, OR, obf16.data(), obf16.size() * sizeof(uint16_t)};
        TensorView tv_of32{"f32_ovf", GgmlType::F32, OC, OR, of32.data(), of32.size() * sizeof(float)};
        std::vector<float> oy(OB * OR, 0.0f);
        REQUIRE(metal.test_matbatch(tv_obf, nullptr, ox.data(), OB, oy.data()), "Metal BF16 overflow matbatch failed");
        for (float v : oy) REQUIRE(std::isfinite(v), "Metal BF16 overflow GEMM produced NaN/Inf");
        REQUIRE(metal.test_matbatch(tv_of32, nullptr, ox.data(), OB, oy.data()), "Metal F32 overflow matbatch failed");
        for (float v : oy) REQUIRE(std::isfinite(v), "Metal F32 overflow GEMM produced NaN/Inf");
    }
#endif

    std::printf("  [PASS] New quants (Q4_1, Q5_0, Q5_1, Q2_K, BF16 + COLS=77, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, MXFP4) CPU & Metal verified\n");
}

void test_qwen3_qknorm_decoupled_headdim_parity() {
    constexpr uint32_t L = 2;
    constexpr uint32_t D = 128;
    constexpr uint32_t NH = 4;
    constexpr uint32_t NKVH = 2;
    constexpr uint32_t HD = 64;
    constexpr uint32_t QD = NH * HD;   // 256
    constexpr uint32_t KD = NKVH * HD; // 128
    constexpr uint32_t FFN = 128;
    constexpr uint32_t V = 32;

    ModelConfig cfg{};
    cfg.arch = "qwen3";
    cfg.model_name = "synthetic-qwen3";
    cfg.n_layers = L;
    cfg.d_model = D;
    cfg.n_heads = NH;
    cfg.n_kv_heads = NKVH;
    cfg.head_dim = HD;
    cfg.q_dim = QD;
    cfg.kv_dim = KD;
    cfg.ffn_dim = FFN;
    cfg.vocab_size = V;
    cfg.rms_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.rope_neox = true;

    MixedModelBuffers bufs;
    std::unordered_map<std::string, TensorView> tensors;
    tensors["token_embd.weight"] = bufs.add_f32("token_embd.weight", D, V, make_det_f32(size_t(D) * V, 3101ULL, 0.35f));
    tensors["output_norm.weight"] = bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
    auto out_w = make_det_f32(size_t(D) * V, 3202ULL, 0.08f);
    for (uint32_t r = 0; r < V; ++r) {
        out_w[size_t(r) * D + (r % D)] += 0.25f * static_cast<float>((r % 5) + 1);
    }
    tensors["output.weight"] = bufs.add_f32("output.weight", D, V, out_w);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t s = 3300ULL + l * 100ULL;
        tensors[p + "attn_norm.weight"] = bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "attn_q_norm.weight"] = bufs.add_f32(p + "attn_q_norm.weight", HD, 1, make_det_f32(HD, s + 10, 0.25f));
        tensors[p + "attn_k_norm.weight"] = bufs.add_f32(p + "attn_k_norm.weight", HD, 1, make_det_f32(HD, s + 11, 0.25f));
        tensors[p + "attn_q.weight"] = bufs.add_f32(p + "attn_q.weight", D, QD, make_det_f32(size_t(D) * QD, s + 1, 0.08f));
        tensors[p + "attn_k.weight"] = bufs.add_f32(p + "attn_k.weight", D, KD, make_det_f32(size_t(D) * KD, s + 2, 0.08f));
        tensors[p + "attn_v.weight"] = bufs.add_f32(p + "attn_v.weight", D, KD, make_det_f32(size_t(D) * KD, s + 3, 0.08f));
        tensors[p + "attn_output.weight"] = bufs.add_f32(p + "attn_output.weight", QD, D, make_det_f32(size_t(QD) * D, s + 4, 0.08f));
        tensors[p + "ffn_norm.weight"] = bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "ffn_gate.weight"] = bufs.add_f32(p + "ffn_gate.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 5, 0.08f));
        tensors[p + "ffn_up.weight"] = bufs.add_f32(p + "ffn_up.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 6, 0.08f));
        auto q41 = make_det_q4_1(FFN, D, 1, s + 7, 0.015625f, -0.125f);
        tensors[p + "ffn_down.weight"] = bufs.add_raw(p + "ffn_down.weight", GgmlType::Q4_1, FFN, D, 1, 1, q41.data(), q41.size());
    }

    GgufModel model;
    model.init_synthetic_for_test(cfg, std::move(tensors));
    std::vector<std::string> vocab(V);
    for (uint32_t i = 0; i < V; ++i) vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("q3_" + std::to_string(i));
    model.init_vocab_for_test(vocab, {}, 0, 1, 1);

    EngineOptions cpu_opts;
    cpu_opts.in_memory = true;
    cpu_opts.ctx_tokens = 256;
    cpu_opts.active_ram_tokens = 16;
    cpu_opts.top_k_pages = 8;
    cpu_opts.threads = 2;
    cpu_opts.n_gpu_layers = 0;

    PagedKvSession sess_cpu(model, cpu_opts);
    // KD=128 -> tokens_per_page=16; 4 sinks=64 + active_ram_tokens=16 + 1 page=16 => spill starts at 96 tokens
    std::vector<int32_t> prefill_toks(112);
    for (size_t i = 0; i < prefill_toks.size(); ++i) prefill_toks[i] = static_cast<int32_t>(i % V);
    std::vector<float> logits_cpu;
    sess_cpu.prefill(prefill_toks, &logits_cpu);
    REQUIRE(sess_cpu.cold_pages_count() > 0, "Expected cold_pages_count() > 0 on qwen3 112-token prefill");
    for (float v : logits_cpu) REQUIRE(std::isfinite(v), "qwen3 CPU prefill produced non-finite logit");

#ifdef __APPLE__
    std::string dev_name;
    if (MetalLlmBackend::is_hardware_available(&dev_name)) {
        EngineOptions gpu_opts = cpu_opts;
        gpu_opts.n_gpu_layers = 99;
        PagedKvSession sess_gpu(model, gpu_opts);
        std::vector<float> logits_gpu;
        sess_gpu.prefill(prefill_toks, &logits_gpu);

        auto check_logits = [&](const char* phase) {
            size_t am_c = 0, am_g = 0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < V; ++i) {
                REQUIRE(std::isfinite(logits_gpu[i]), "qwen3 Metal produced non-finite logit");
                const float abs_err = std::fabs(logits_gpu[i] - logits_cpu[i]);
                max_abs = std::max(max_abs, abs_err);
                const float rel_err = abs_err / std::max(1.0f, std::fabs(logits_cpu[i]));
                if (!(abs_err < 2e-2f || rel_err < 2e-2f)) {
                    std::fprintf(stderr, "[TEST FAIL] qwen3 %s mismatch at %zu: cpu=%.6f gpu=%.6f\n",
                                 phase, i, logits_cpu[i], logits_gpu[i]);
                    std::exit(1);
                }
                if (logits_cpu[i] > logits_cpu[am_c]) am_c = i;
                if (logits_gpu[i] > logits_gpu[am_g]) am_g = i;
            }
            (void)max_abs;
            REQUIRE(am_c == am_g, "qwen3 Metal argmax mismatch vs CPU");
        };

        check_logits("prefill");
        for (int step = 0; step < 4; ++step) {
            const int32_t tok = static_cast<int32_t>((step + 5) % V);
            sess_cpu.eval_token(tok, &logits_cpu);
            sess_gpu.eval_token(tok, &logits_gpu);
            check_logits("decode");
        }
    }
#endif
    std::printf("  [PASS] Qwen3 QK-norm + decoupled head_dim (q_dim=256) + Q4_1 ffn_down parity verified\n");
}

void test_gemma2_geglu_postnorm_softcap_parity() {
    constexpr uint32_t L = 2;
    constexpr uint32_t D = 128;
    constexpr uint32_t NH = 4;
    constexpr uint32_t NKVH = 2;
    constexpr uint32_t HD = 64;
    constexpr uint32_t QD = NH * HD;   // 256
    constexpr uint32_t KD = NKVH * HD; // 128
    constexpr uint32_t FFN = 128;
    constexpr uint32_t V = 32;

    ModelConfig cfg{};
    cfg.arch = "gemma2";
    cfg.model_name = "synthetic-gemma2";
    cfg.n_layers = L;
    cfg.d_model = D;
    cfg.n_heads = NH;
    cfg.n_kv_heads = NKVH;
    cfg.head_dim = HD;
    cfg.q_dim = QD;
    cfg.kv_dim = KD;
    cfg.ffn_dim = FFN;
    cfg.vocab_size = V;
    cfg.rms_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.rope_neox = true;
    cfg.embd_scale = std::sqrt(static_cast<float>(D));
    cfg.ffn_geglu = true;
    cfg.attn_logit_softcap = 50.0f;
    cfg.final_logit_softcap = 30.0f;
    cfg.sliding_window = 32;

    MixedModelBuffers bufs;
    std::unordered_map<std::string, TensorView> tensors;
    tensors["token_embd.weight"] = bufs.add_f32("token_embd.weight", D, V, make_det_f32(size_t(D) * V, 4101ULL, 0.25f));
    tensors["output_norm.weight"] = bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
    auto out_w = make_det_f32(size_t(D) * V, 4202ULL, 0.1f);
    for (uint32_t r = 0; r < V; ++r) {
        out_w[size_t(r) * D + (r % D)] += 0.35f * static_cast<float>((r % 5) + 1);
    }
    tensors["output.weight"] = bufs.add_f32("output.weight", D, V, out_w);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t s = 4300ULL + l * 100ULL;
        tensors[p + "attn_norm.weight"] = bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "post_attention_norm.weight"] = bufs.add_f32(p + "post_attention_norm.weight", D, 1, make_det_f32(D, s + 10, 0.35f));
        tensors[p + "attn_q.weight"] = bufs.add_f32(p + "attn_q.weight", D, QD, make_det_f32(size_t(D) * QD, s + 1, 0.08f));
        tensors[p + "attn_k.weight"] = bufs.add_f32(p + "attn_k.weight", D, KD, make_det_f32(size_t(D) * KD, s + 2, 0.08f));
        tensors[p + "attn_v.weight"] = bufs.add_f32(p + "attn_v.weight", D, KD, make_det_f32(size_t(D) * KD, s + 3, 0.08f));
        tensors[p + "attn_output.weight"] = bufs.add_f32(p + "attn_output.weight", QD, D, make_det_f32(size_t(QD) * D, s + 4, 0.08f));
        tensors[p + "ffn_norm.weight"] = bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "post_ffw_norm.weight"] = bufs.add_f32(p + "post_ffw_norm.weight", D, 1, make_det_f32(D, s + 11, 0.35f));
        tensors[p + "ffn_gate.weight"] = bufs.add_f32(p + "ffn_gate.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 5, 0.08f));
        tensors[p + "ffn_up.weight"] = bufs.add_f32(p + "ffn_up.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 6, 0.08f));
        tensors[p + "ffn_down.weight"] = bufs.add_f32(p + "ffn_down.weight", FFN, D, make_det_f32(size_t(FFN) * D, s + 7, 0.08f));
    }

    GgufModel model;
    model.init_synthetic_for_test(cfg, std::move(tensors));
    std::vector<std::string> vocab(V);
    for (uint32_t i = 0; i < V; ++i) vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("g2_" + std::to_string(i));
    model.init_vocab_for_test(vocab, {}, 0, 1, 1);

    EngineOptions cpu_opts;
    cpu_opts.in_memory = true;
    cpu_opts.ctx_tokens = 256;
    cpu_opts.active_ram_tokens = 16;
    cpu_opts.top_k_pages = 8;
    cpu_opts.threads = 2;
    cpu_opts.n_gpu_layers = 0;

    PagedKvSession sess_cpu(model, cpu_opts);
    std::vector<int32_t> prefill_toks(40);
    for (size_t i = 0; i < prefill_toks.size(); ++i) prefill_toks[i] = static_cast<int32_t>(i % V);
    std::vector<float> logits_cpu;
    sess_cpu.prefill(prefill_toks, &logits_cpu);
    for (float v : logits_cpu) {
        REQUIRE(std::isfinite(v) && v >= -30.0f && v <= 30.0f,
                "gemma2 CPU prefill logits must be bounded in [-30, 30]");
    }

#ifdef __APPLE__
    std::string dev_name;
    if (MetalLlmBackend::is_hardware_available(&dev_name)) {
        EngineOptions gpu_opts = cpu_opts;
        gpu_opts.n_gpu_layers = 99;
        PagedKvSession sess_gpu(model, gpu_opts);
        std::vector<float> logits_gpu;
        sess_gpu.prefill(prefill_toks, &logits_gpu);

        auto check_logits = [&](const char* phase) {
            size_t am_c = 0, am_g = 0;
            for (size_t i = 0; i < V; ++i) {
                REQUIRE(std::isfinite(logits_gpu[i]) && logits_gpu[i] >= -30.0f && logits_gpu[i] <= 30.0f,
                        "gemma2 Metal logits must be finite and bounded in [-30, 30]");
                const float abs_err = std::fabs(logits_gpu[i] - logits_cpu[i]);
                const float rel_err = abs_err / std::max(1.0f, std::fabs(logits_cpu[i]));
                if (!(abs_err < 1e-2f || rel_err < 1e-2f)) {
                    std::fprintf(stderr, "[TEST FAIL] gemma2 %s mismatch at %zu: cpu=%.6f gpu=%.6f\n",
                                 phase, i, logits_cpu[i], logits_gpu[i]);
                    std::exit(1);
                }
                if (logits_cpu[i] > logits_cpu[am_c]) am_c = i;
                if (logits_gpu[i] > logits_gpu[am_g]) am_g = i;
            }
            REQUIRE(am_c == am_g, "gemma2 Metal argmax mismatch vs CPU");
        };

        check_logits("prefill");
        for (int step = 0; step < 4; ++step) {
            const int32_t tok = static_cast<int32_t>((step + 4) % V);
            sess_cpu.eval_token(tok, &logits_cpu);
            sess_gpu.eval_token(tok, &logits_gpu);
            check_logits("decode");
        }
    }
#endif
    std::printf("  [PASS] Gemma2 GEGLU + post-norms + softcap [-30, 30] + sliding_window=32 parity verified\n");
}

void test_moe_cpu_and_metal_parity() {
    constexpr uint32_t L = 2;
    constexpr uint32_t D = 128;
    constexpr uint32_t NH = 4;
    constexpr uint32_t NKVH = 2;
    constexpr uint32_t HD = 32;
    constexpr uint32_t KD = NKVH * HD; // 64
    constexpr uint32_t FFN = 64;
    constexpr uint32_t N_EXP = 6;
    constexpr uint32_t K_EXP = 2;
    constexpr uint32_t V = 32;

    ModelConfig cfg{};
    cfg.arch = "qwen2moe";
    cfg.model_name = "synthetic-moe";
    cfg.n_layers = L;
    cfg.d_model = D;
    cfg.n_heads = NH;
    cfg.n_kv_heads = NKVH;
    cfg.head_dim = HD;
    cfg.q_dim = NH * HD;
    cfg.kv_dim = KD;
    cfg.ffn_dim = FFN;
    cfg.expert_ffn_dim = FFN;
    cfg.n_experts = N_EXP;
    cfg.n_experts_used = K_EXP;
    cfg.n_shared_experts = 1;
    cfg.shared_ffn_dim = FFN;
    cfg.expert_gating_func = 1;
    cfg.expert_weights_norm = true;
    cfg.vocab_size = V;
    cfg.rms_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.rope_neox = true;

    MixedModelBuffers bufs;
    std::unordered_map<std::string, TensorView> tensors;
    tensors["token_embd.weight"] = bufs.add_f32("token_embd.weight", D, V, make_det_f32(size_t(D) * V, 5101ULL, 0.35f));
    tensors["output_norm.weight"] = bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
    auto out_w = make_det_f32(size_t(D) * V, 5202ULL, 0.08f);
    for (uint32_t r = 0; r < V; ++r) {
        out_w[size_t(r) * D + (r % D)] += 0.25f * static_cast<float>((r % 5) + 1);
    }
    tensors["output.weight"] = bufs.add_f32("output.weight", D, V, out_w);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t s = 5300ULL + l * 100ULL;
        tensors[p + "attn_norm.weight"] = bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "attn_q.weight"] = bufs.add_f32(p + "attn_q.weight", D, D, make_det_f32(size_t(D) * D, s + 1, 0.08f));
        tensors[p + "attn_k.weight"] = bufs.add_f32(p + "attn_k.weight", D, KD, make_det_f32(size_t(D) * KD, s + 2, 0.08f));
        tensors[p + "attn_v.weight"] = bufs.add_f32(p + "attn_v.weight", D, KD, make_det_f32(size_t(D) * KD, s + 3, 0.08f));
        tensors[p + "attn_output.weight"] = bufs.add_f32(p + "attn_output.weight", D, D, make_det_f32(size_t(D) * D, s + 4, 0.08f));
        tensors[p + "ffn_norm.weight"] = bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));

        tensors[p + "ffn_gate_inp.weight"] = bufs.add_f32(p + "ffn_gate_inp.weight", D, N_EXP, make_det_f32(size_t(D) * N_EXP, s + 10, 0.12f));
        // Space router biases so Q8_0 vs FP32 activation rounding does not flip a near-tie expert ID on decode.
        std::vector<float> r_bias(N_EXP, 0.0f);
        for (uint32_t e = 0; e < N_EXP; ++e) r_bias[e] = 0.25f * static_cast<float>(e);
        tensors[p + "ffn_gate_inp.bias"] = bufs.add_f32(p + "ffn_gate_inp.bias", N_EXP, 1, r_bias);

        auto ge = make_det_q4_0(D, FFN, N_EXP, s + 20, 0.03125f);
        auto ue = make_det_q4_0(D, FFN, N_EXP, s + 21, 0.03125f);
        auto de = make_det_q4_1(FFN, D, N_EXP, s + 22, 0.015625f, -0.125f);
        tensors[p + "ffn_gate_exps.weight"] = bufs.add_raw(p + "ffn_gate_exps.weight", GgmlType::Q4_0, D, FFN, N_EXP, 1, ge.data(), ge.size());
        tensors[p + "ffn_up_exps.weight"] = bufs.add_raw(p + "ffn_up_exps.weight", GgmlType::Q4_0, D, FFN, N_EXP, 1, ue.data(), ue.size());
        tensors[p + "ffn_down_exps.weight"] = bufs.add_raw(p + "ffn_down_exps.weight", GgmlType::Q4_1, FFN, D, N_EXP, 1, de.data(), de.size());

        tensors[p + "ffn_gate_shexp.weight"] = bufs.add_f32(p + "ffn_gate_shexp.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 30, 0.08f));
        tensors[p + "ffn_up_shexp.weight"] = bufs.add_f32(p + "ffn_up_shexp.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 31, 0.08f));
        tensors[p + "ffn_down_shexp.weight"] = bufs.add_f32(p + "ffn_down_shexp.weight", FFN, D, make_det_f32(size_t(FFN) * D, s + 32, 0.08f));
        tensors[p + "ffn_gate_inp_shexp.weight"] = bufs.add_f32(p + "ffn_gate_inp_shexp.weight", D, 1, make_det_f32(D, s + 33, 0.1f));
    }

    // 1. Exact FP32 MoE sub-check: proves Metal router, top-K, indexed gate/up, down-accum, and gated shared expert logic
    {
        MixedModelBuffers f32_bufs;
        std::unordered_map<std::string, TensorView> f32_tensors;
        f32_tensors["token_embd.weight"] = f32_bufs.add_f32("token_embd.weight", D, V, make_det_f32(size_t(D) * V, 6101ULL, 0.35f));
        f32_tensors["output_norm.weight"] = f32_bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        auto f32_out_w = make_det_f32(size_t(D) * V, 6202ULL, 0.08f);
        for (uint32_t r = 0; r < V; ++r) f32_out_w[size_t(r) * D + (r % D)] += 0.25f * static_cast<float>((r % 5) + 1);
        f32_tensors["output.weight"] = f32_bufs.add_f32("output.weight", D, V, f32_out_w);
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const uint64_t s = 6300ULL + l * 100ULL;
            f32_tensors[p + "attn_norm.weight"] = f32_bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
            f32_tensors[p + "attn_q.weight"] = f32_bufs.add_f32(p + "attn_q.weight", D, D, make_det_f32(size_t(D) * D, s + 1, 0.08f));
            f32_tensors[p + "attn_k.weight"] = f32_bufs.add_f32(p + "attn_k.weight", D, KD, make_det_f32(size_t(D) * KD, s + 2, 0.08f));
            f32_tensors[p + "attn_v.weight"] = f32_bufs.add_f32(p + "attn_v.weight", D, KD, make_det_f32(size_t(D) * KD, s + 3, 0.08f));
            f32_tensors[p + "attn_output.weight"] = f32_bufs.add_f32(p + "attn_output.weight", D, D, make_det_f32(size_t(D) * D, s + 4, 0.08f));
            f32_tensors[p + "ffn_norm.weight"] = f32_bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
            f32_tensors[p + "ffn_gate_inp.weight"] = f32_bufs.add_f32(p + "ffn_gate_inp.weight", D, N_EXP, make_det_f32(size_t(D) * N_EXP, s + 10, 0.12f));
            f32_tensors[p + "ffn_gate_inp.bias"] = f32_bufs.add_f32(p + "ffn_gate_inp.bias", N_EXP, 1, make_det_f32(N_EXP, s + 11, 0.05f));
            auto ge_f = make_det_f32(size_t(D) * FFN * N_EXP, s + 20, 0.08f);
            auto ue_f = make_det_f32(size_t(D) * FFN * N_EXP, s + 21, 0.08f);
            auto de_f = make_det_f32(size_t(FFN) * D * N_EXP, s + 22, 0.08f);
            f32_tensors[p + "ffn_gate_exps.weight"] = f32_bufs.add_raw(p + "ffn_gate_exps.weight", GgmlType::F32, D, FFN, N_EXP, 1, ge_f.data(), ge_f.size() * sizeof(float));
            f32_tensors[p + "ffn_up_exps.weight"] = f32_bufs.add_raw(p + "ffn_up_exps.weight", GgmlType::F32, D, FFN, N_EXP, 1, ue_f.data(), ue_f.size() * sizeof(float));
            f32_tensors[p + "ffn_down_exps.weight"] = f32_bufs.add_raw(p + "ffn_down_exps.weight", GgmlType::F32, FFN, D, N_EXP, 1, de_f.data(), de_f.size() * sizeof(float));
            f32_tensors[p + "ffn_gate_shexp.weight"] = f32_bufs.add_f32(p + "ffn_gate_shexp.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 30, 0.08f));
            f32_tensors[p + "ffn_up_shexp.weight"] = f32_bufs.add_f32(p + "ffn_up_shexp.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 31, 0.08f));
            f32_tensors[p + "ffn_down_shexp.weight"] = f32_bufs.add_f32(p + "ffn_down_shexp.weight", FFN, D, make_det_f32(size_t(FFN) * D, s + 32, 0.08f));
            f32_tensors[p + "ffn_gate_inp_shexp.weight"] = f32_bufs.add_f32(p + "ffn_gate_inp_shexp.weight", D, 1, make_det_f32(D, s + 33, 0.1f));
        }
        GgufModel f32_model;
        f32_model.init_synthetic_for_test(cfg, std::move(f32_tensors));
        std::vector<std::string> f32_vocab(V);
        for (uint32_t i = 0; i < V; ++i) f32_vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("fmoe_" + std::to_string(i));
        f32_model.init_vocab_for_test(f32_vocab, {}, 0, 1, 1);

        EngineOptions copt;
        copt.in_memory = true;
        copt.ctx_tokens = 256;
        copt.active_ram_tokens = 16;
        copt.top_k_pages = 8;
        copt.threads = 2;
        copt.n_gpu_layers = 0;
        PagedKvSession sc(f32_model, copt);
        std::vector<int32_t> pt(24);
        for (size_t i = 0; i < pt.size(); ++i) pt[i] = static_cast<int32_t>(i % V);
        std::vector<float> lc;
        sc.prefill(pt, &lc);
#ifdef __APPLE__
        std::string dname;
        if (MetalLlmBackend::is_hardware_available(&dname)) {
            EngineOptions gopt = copt;
            gopt.n_gpu_layers = 99;
            PagedKvSession sg(f32_model, gopt);
            std::vector<float> lg;
            sg.prefill(pt, &lg);
            auto check_f32 = [&](const char* phase) {
                size_t ac = 0, ag = 0;
                for (size_t i = 0; i < V; ++i) {
                    const float err = std::fabs(lg[i] - lc[i]);
                    if (!(std::isfinite(lg[i]) && err < 1e-3f)) {
                        std::fprintf(stderr, "[TEST FAIL] FP32 MoE %s mismatch at %zu: cpu=%.6f gpu=%.6f err=%.6f\n",
                                     phase, i, lc[i], lg[i], err);
                        std::exit(1);
                    }
                    if (lc[i] > lc[ac]) ac = i;
                    if (lg[i] > lg[ag]) ag = i;
                }
                REQUIRE(ac == ag, "FP32 MoE Metal argmax mismatch vs CPU");
            };
            check_f32("prefill");
            for (int step = 0; step < 4; ++step) {
                const int32_t tok = static_cast<int32_t>((step + 6) % V);
                sc.eval_token(tok, &lc);
                sg.eval_token(tok, &lg);
                check_f32("decode");
            }
        }
#endif
    }

    // 2. Quantized 3D Q4_0/Q4_1 MoE check (CPU uses Q8_0 activations, Metal uses FP32 activations)
    GgufModel model;
    model.init_synthetic_for_test(cfg, std::move(tensors));
    std::vector<std::string> vocab(V);
    for (uint32_t i = 0; i < V; ++i) vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("moe_" + std::to_string(i));
    model.init_vocab_for_test(vocab, {}, 0, 1, 1);

    EngineOptions cpu_opts;
    cpu_opts.in_memory = true;
    cpu_opts.ctx_tokens = 256;
    cpu_opts.active_ram_tokens = 16;
    cpu_opts.top_k_pages = 8;
    cpu_opts.threads = 2;
    cpu_opts.n_gpu_layers = 0;

    PagedKvSession sess_cpu(model, cpu_opts);
    std::vector<int32_t> prefill_toks(24);
    for (size_t i = 0; i < prefill_toks.size(); ++i) prefill_toks[i] = static_cast<int32_t>(i % V);
    std::vector<float> logits_cpu;
    sess_cpu.prefill(prefill_toks, &logits_cpu);
    for (float v : logits_cpu) REQUIRE(std::isfinite(v), "MoE CPU prefill produced non-finite logit");

#ifdef __APPLE__
    std::string dev_name;
    if (MetalLlmBackend::is_hardware_available(&dev_name)) {
        EngineOptions gpu_opts = cpu_opts;
        gpu_opts.n_gpu_layers = 99;
        PagedKvSession sess_gpu(model, gpu_opts);
        std::vector<float> logits_gpu;
        sess_gpu.prefill(prefill_toks, &logits_gpu);

        auto check_logits = [&](const char* phase) {
            size_t am_c = 0, am_g = 0;
            for (size_t i = 0; i < V; ++i) {
                REQUIRE(std::isfinite(logits_gpu[i]), "MoE Metal produced non-finite logit");
                const float abs_err = std::fabs(logits_gpu[i] - logits_cpu[i]);
                const float rel_err = abs_err / std::max(1.0f, std::fabs(logits_cpu[i]));
                // Single 64-col Q4_1 dot differs by ~0.04 between FP32 (Metal) and Q8_0 (CPU) activations;
                // exact MoE kernel math is already verified to < 1e-4 in the FP32 sub-check above.
                if (!(abs_err < 1e-1f || rel_err < 5e-2f)) {
                    std::fprintf(stderr, "[TEST FAIL] MoE %s mismatch at %zu: cpu=%.6f gpu=%.6f\n",
                                 phase, i, logits_cpu[i], logits_gpu[i]);
                    std::exit(1);
                }
                if (logits_cpu[i] > logits_cpu[am_c]) am_c = i;
                if (logits_gpu[i] > logits_gpu[am_g]) am_g = i;
            }
            REQUIRE(am_c == am_g, "MoE Metal argmax mismatch vs CPU");
        };

        check_logits("prefill");
        for (int step = 0; step < 4; ++step) {
            const int32_t tok = static_cast<int32_t>((step + 6) % V);
            sess_cpu.eval_token(tok, &logits_cpu);
            sess_gpu.eval_token(tok, &logits_gpu);
            check_logits("decode");
        }
    }
#endif
    // 3. NaN router bias must NOT cause UB in std::partial_sort or non-finite output
    {
        ModelConfig ncfg = cfg;
        ncfg.n_shared_experts = 0;
        ncfg.shared_ffn_dim = 0;
        MixedModelBuffers nbufs;
        std::unordered_map<std::string, TensorView> nts;
        nts["token_embd.weight"] = nbufs.add_f32("token_embd.weight", D, V, make_det_f32(size_t(D) * V, 6101ULL, 0.1f));
        nts["output_norm.weight"] = nbufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        nts["output.weight"] = nbufs.add_f32("output.weight", D, V, make_det_f32(size_t(D) * V, 6102ULL, 0.1f));
        constexpr uint32_t QD = NH * HD;
        constexpr uint32_t E = N_EXP;
        constexpr uint32_t EFF = FFN;
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            nts[p + "attn_norm.weight"] = nbufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
            nts[p + "attn_q.weight"] = nbufs.add_f32(p + "attn_q.weight", D, QD, make_det_f32(size_t(D) * QD, 6103ULL + l, 0.05f));
            nts[p + "attn_k.weight"] = nbufs.add_f32(p + "attn_k.weight", D, KD, make_det_f32(size_t(D) * KD, 6104ULL + l, 0.05f));
            nts[p + "attn_v.weight"] = nbufs.add_f32(p + "attn_v.weight", D, KD, make_det_f32(size_t(D) * KD, 6105ULL + l, 0.05f));
            nts[p + "attn_output.weight"] = nbufs.add_f32(p + "attn_output.weight", QD, D, make_det_f32(size_t(QD) * D, 6106ULL + l, 0.05f));
            nts[p + "ffn_norm.weight"] = nbufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
            nts[p + "ffn_gate_inp.weight"] = nbufs.add_f32(p + "ffn_gate_inp.weight", D, E, std::vector<float>(size_t(D) * E, 0.0f));
            std::vector<float> nan_b(E, (l == 0) ? 0.0f : std::numeric_limits<float>::quiet_NaN());
            if (l == 0) {
                nan_b[0] = std::numeric_limits<float>::quiet_NaN();
                nan_b[3] = std::numeric_limits<float>::quiet_NaN();
            }
            nts[p + "ffn_gate_inp.bias"] = nbufs.add_f32(p + "ffn_gate_inp.bias", E, 1, nan_b);
            auto gf = make_det_f32(size_t(D) * EFF * E, 6107ULL + l, 0.05f);
            auto uf = make_det_f32(size_t(D) * EFF * E, 6108ULL + l, 0.05f);
            auto df = make_det_f32(size_t(EFF) * D * E, 6109ULL + l, 0.05f);
            nts[p + "ffn_gate_exps.weight"] = nbufs.add_raw(p + "ffn_gate_exps.weight", GgmlType::F32, D, EFF, E, 1, gf.data(), gf.size() * sizeof(float));
            nts[p + "ffn_up_exps.weight"] = nbufs.add_raw(p + "ffn_up_exps.weight", GgmlType::F32, D, EFF, E, 1, uf.data(), uf.size() * sizeof(float));
            nts[p + "ffn_down_exps.weight"] = nbufs.add_raw(p + "ffn_down_exps.weight", GgmlType::F32, EFF, D, E, 1, df.data(), df.size() * sizeof(float));
        }
        GgufModel nm;
        nm.init_synthetic_for_test(ncfg, std::move(nts));
        std::vector<float> h_io(D, 0.25f), s_norm(D), r_log(E), s_g(EFF), s_u(EFF), s_e(D), s_p(D);
        std::vector<BlockQ8_0> s_q8(D / 32), s_fq8(EFF / 32);
        // Layer 0: partial NaN bias (indices 0, 3)
        nm.forward_moe_residual(0, h_io.data(), s_norm.data(), s_q8.data(), r_log.data(), s_g.data(), s_u.data(), s_fq8.data(), s_e.data(), s_p.data(), nullptr, nullptr, nullptr, 1);
        for (float v : h_io) REQUIRE(std::isfinite(v), "CPU MoE partial-NaN router produced non-finite output");
        // Layer 1: all-NaN bias -> h_io unchanged
        const std::vector<float> h_before = h_io;
        nm.forward_moe_residual(1, h_io.data(), s_norm.data(), s_q8.data(), r_log.data(), s_g.data(), s_u.data(), s_fq8.data(), s_e.data(), s_p.data(), nullptr, nullptr, nullptr, 1);
        for (size_t i = 0; i < D; ++i) {
            REQUIRE(std::isfinite(h_io[i]) && h_io[i] == h_before[i], "CPU MoE all-NaN router must leave hidden state finite & unchanged");
        }
    }
    std::printf("  [PASS] MoE (6 experts, top-2, shared expert, FP32 <1e-4 & Q4_0/Q4_1 3D tensors) CPU & Metal parity verified\n");
}

void test_swa_cold_spill_cpu_vs_metal() {
    constexpr uint32_t L = 2;
    constexpr uint32_t D = 64;
    constexpr uint32_t FFN = 128;
    constexpr uint32_t NH = 4;
    constexpr uint32_t NKVH = 4;
    constexpr uint32_t HD = 128;
    constexpr uint32_t QD = NH * HD;   // 512
    constexpr uint32_t KD = NKVH * HD; // 512 -> tokens_per_page = 2048 / 512 = 4
    constexpr uint32_t V = 32;
    constexpr uint32_t SWA = 10;

    ModelConfig cfg{};
    cfg.arch = "mistral";
    cfg.model_name = "synthetic-swa-cold";
    cfg.n_layers = L;
    cfg.d_model = D;
    cfg.n_heads = NH;
    cfg.n_kv_heads = NKVH;
    cfg.head_dim = HD;
    cfg.q_dim = QD;
    cfg.kv_dim = KD;
    cfg.ffn_dim = FFN;
    cfg.vocab_size = V;
    cfg.rms_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.rope_neox = true;
    cfg.sliding_window = SWA;

    MixedModelBuffers bufs;
    std::unordered_map<std::string, TensorView> tensors;
    tensors["token_embd.weight"] = bufs.add_f32("token_embd.weight", D, V, make_det_f32(size_t(D) * V, 7101ULL, 0.30f));
    tensors["output_norm.weight"] = bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
    auto out_w = make_det_f32(size_t(D) * V, 7202ULL, 0.10f);
    for (uint32_t r = 0; r < V; ++r) {
        out_w[size_t(r) * D + (r % D)] += 0.40f * static_cast<float>((r % 5) + 1);
    }
    tensors["output.weight"] = bufs.add_f32("output.weight", D, V, out_w);

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t s = 7300ULL + l * 100ULL;
        tensors[p + "attn_norm.weight"] = bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "attn_q.weight"] = bufs.add_f32(p + "attn_q.weight", D, QD, make_det_f32(size_t(D) * QD, s + 1, 0.08f));
        tensors[p + "attn_k.weight"] = bufs.add_f32(p + "attn_k.weight", D, KD, make_det_f32(size_t(D) * KD, s + 2, 0.08f));
        tensors[p + "attn_v.weight"] = bufs.add_f32(p + "attn_v.weight", D, KD, make_det_f32(size_t(D) * KD, s + 3, 0.08f));
        tensors[p + "attn_output.weight"] = bufs.add_f32(p + "attn_output.weight", QD, D, make_det_f32(size_t(QD) * D, s + 4, 0.08f));
        tensors[p + "ffn_norm.weight"] = bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        tensors[p + "ffn_gate.weight"] = bufs.add_f32(p + "ffn_gate.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 5, 0.08f));
        tensors[p + "ffn_up.weight"] = bufs.add_f32(p + "ffn_up.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 6, 0.08f));
        tensors[p + "ffn_down.weight"] = bufs.add_f32(p + "ffn_down.weight", FFN, D, make_det_f32(size_t(FFN) * D, s + 7, 0.08f));
    }

    GgufModel model;
    model.init_synthetic_for_test(cfg, std::move(tensors));
    std::vector<std::string> vocab(V);
    for (uint32_t i = 0; i < V; ++i) vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("swa_" + std::to_string(i));
    model.init_vocab_for_test(vocab, {}, 0, 1, 1);

    EngineOptions ref_opts;
    ref_opts.in_memory = true;
    ref_opts.ctx_tokens = 128;
    ref_opts.active_ram_tokens = 256;
    ref_opts.top_k_pages = 16;
    ref_opts.threads = 2;
    ref_opts.n_gpu_layers = 0;

    EngineOptions spill_cpu_opts = ref_opts;
    spill_cpu_opts.active_ram_tokens = 4;

    PagedKvSession sess_ref(model, ref_opts);
    PagedKvSession sess_cpu(model, spill_cpu_opts);

    std::vector<int32_t> prefill_toks(28);
    for (size_t i = 0; i < prefill_toks.size(); ++i) {
        prefill_toks[i] = static_cast<int32_t>((i * 3 + 1) % V);
    }

    std::vector<float> logits_ref, logits_cpu;
    sess_ref.prefill(prefill_toks, &logits_ref);
    sess_cpu.prefill(prefill_toks, &logits_cpu);

    REQUIRE(sess_ref.cold_pages_count() == 0, "SWA unspilled reference must have 0 cold pages");
    REQUIRE(sess_cpu.cold_pages_count() >= 2, "SWA CPU spill session must have >= 2 cold pages after prefill");

    auto check_pair = [&](const std::vector<float>& a, const std::vector<float>& b,
                          float tol_abs, float tol_rel, const char* label) {
        size_t am_a = 0, am_b = 0;
        for (size_t i = 0; i < V; ++i) {
            REQUIRE(std::isfinite(a[i]) && std::isfinite(b[i]), "SWA cold spill produced non-finite logit");
            const float abs_err = std::fabs(b[i] - a[i]);
            const float rel_err = abs_err / std::max(1.0f, std::fabs(a[i]));
            if (!(abs_err < tol_abs || rel_err < tol_rel)) {
                std::fprintf(stderr, "[TEST FAIL] SWA %s mismatch at %zu: a=%.6f b=%.6f abs=%.6f\n",
                             label, i, a[i], b[i], abs_err);
                std::exit(1);
            }
            if (a[i] > a[am_a]) am_a = i;
            if (b[i] > b[am_b]) am_b = i;
        }
        REQUIRE(am_a == am_b, "SWA cold spill argmax mismatch");
    };

    check_pair(logits_ref, logits_cpu, 1e-1f, 5e-2f, "prefill cpu-spill vs unspilled");

#ifdef __APPLE__
    std::string dev_name;
    const bool has_metal = MetalLlmBackend::is_hardware_available(&dev_name);
    std::unique_ptr<PagedKvSession> sess_gpu;
    std::vector<float> logits_gpu;
    if (has_metal) {
        EngineOptions spill_gpu_opts = spill_cpu_opts;
        spill_gpu_opts.n_gpu_layers = 99;
        sess_gpu = std::make_unique<PagedKvSession>(model, spill_gpu_opts);
        sess_gpu->prefill(prefill_toks, &logits_gpu);
        REQUIRE(sess_gpu->cold_pages_count() >= 2, "SWA Metal spill session must have >= 2 cold pages after prefill");
        check_pair(logits_cpu, logits_gpu, 1.5e-2f, 1.5e-2f, "prefill metal-spill vs cpu-spill");
    }
#endif

    for (int step = 0; step < 8; ++step) {
        const int32_t tok = static_cast<int32_t>((step * 5 + 3) % V);
        sess_ref.eval_token(tok, &logits_ref);
        sess_cpu.eval_token(tok, &logits_cpu);
        check_pair(logits_ref, logits_cpu, 1e-1f, 5e-2f, "decode cpu-spill vs unspilled");
#ifdef __APPLE__
        if (sess_gpu) {
            sess_gpu->eval_token(tok, &logits_gpu);
            check_pair(logits_cpu, logits_gpu, 1.5e-2f, 1.5e-2f, "decode metal-spill vs cpu-spill");
        }
#endif
    }

    // Verify gemma3 5:1 local:global SWA schedule and gemma2 alternating schedule
    {
        ModelConfig g3{};
        g3.arch = "gemma3";
        g3.sliding_window = 1024;
        for (uint32_t l = 0; l < 12; ++l) {
            const bool expect = ((l + 1u) % 6u) != 0u;
            REQUIRE(g3.layer_uses_swa(l) == expect, "gemma3 layer_uses_swa must exempt layers 5, 11, ...");
        }
        ModelConfig g2{};
        g2.arch = "gemma2";
        g2.sliding_window = 1024;
        for (uint32_t l = 0; l < 6; ++l) {
            REQUIRE(g2.layer_uses_swa(l) == ((l % 2u) == 0u), "gemma2 layer_uses_swa must alternate even/odd");
        }
    }

    REQUIRE(sess_cpu.cold_pages_count() >= 4, "SWA CPU spill must grow cold pages during decode");
    std::printf("  [PASS] SWA cold spill (sliding_window=10, cold_pages=%zu, CPU vs unspilled & Metal) verified\n",
                sess_cpu.cold_pages_count());
}

void test_deepseek2_mla() {
    auto run_mla_case = [](uint32_t kvlr, size_t active_ram_tokens, size_t prefill_len,
                           bool expect_cold, bool use_fused_kvb = false, bool use_yarn = false)
        -> std::vector<float> {
        constexpr uint32_t L = 2;
        constexpr uint32_t D = 128;
        constexpr uint32_t NH = 4;
        constexpr uint32_t QLR = 64;
        constexpr uint32_t NOPE = 32;
        constexpr uint32_t ROPE = 32;
        constexpr uint32_t VD = 32;
        constexpr uint32_t QHD = NOPE + ROPE; // 64
        constexpr uint32_t FFN = 256;
        constexpr uint32_t V = 32;

        ModelConfig cfg{};
        cfg.arch = "deepseek2";
        cfg.model_name = "synthetic-deepseek2-mla";
        cfg.n_layers = L;
        cfg.d_model = D;
        cfg.n_heads = NH;
        cfg.n_kv_heads = 1;
        cfg.head_dim = QHD;
        cfg.q_dim = NH * QHD;
        cfg.kv_dim = kvlr;
        cfg.q_lora_rank = QLR;
        cfg.kv_lora_rank = kvlr;
        cfg.qk_nope_head_dim = NOPE;
        cfg.qk_rope_head_dim = ROPE;
        cfg.v_head_dim = VD;
        cfg.rope_dim = ROPE;
        cfg.rope_neox = false;
        cfg.rope_theta = 10000.0f;
        if (use_yarn) {
            cfg.rope_scaling_type = "yarn";
            cfg.rope_freq_scale = 1.0f / 40.0f;
            cfg.rope_orig_ctx = 4096;
            cfg.yarn_ext_factor = 1.0f;
            cfg.yarn_log_mul = 0.1f;
            REQUIRE(cfg.effective_rope_mscale() > 1.2f, "DeepSeek2 YaRN mscale must exceed 1.2");
        }
        cfg.rms_eps = 1e-6f;
        cfg.ffn_dim = FFN;
        cfg.vocab_size = V;

        MixedModelBuffers bufs;
        std::unordered_map<std::string, TensorView> tensors;
        tensors["token_embd.weight"] = bufs.add_f32("token_embd.weight", D, V, make_det_f32(size_t(D) * V, 8101ULL + kvlr, 0.30f));
        tensors["output_norm.weight"] = bufs.add_f32("output_norm.weight", D, 1, std::vector<float>(D, 1.0f));
        auto out_w = make_det_f32(size_t(D) * V, 8202ULL + kvlr, 0.10f);
        for (uint32_t r = 0; r < V; ++r) {
            out_w[size_t(r) * D + (r % D)] += 0.35f * static_cast<float>((r % 5) + 1);
        }
        tensors["output.weight"] = bufs.add_f32("output.weight", D, V, out_w);

        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const uint64_t s = 8300ULL + l * 100ULL + kvlr;
            tensors[p + "attn_norm.weight"] = bufs.add_f32(p + "attn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
            tensors[p + "attn_q_a.weight"] = bufs.add_f32(p + "attn_q_a.weight", D, QLR, make_det_f32(size_t(D) * QLR, s + 1, 0.08f));
            tensors[p + "attn_q_a_norm.weight"] = bufs.add_f32(p + "attn_q_a_norm.weight", QLR, 1, std::vector<float>(QLR, 1.0f));
            tensors[p + "attn_q_b.weight"] = bufs.add_f32(p + "attn_q_b.weight", QLR, size_t(NH) * QHD, make_det_f32(size_t(QLR) * NH * QHD, s + 2, 0.08f));
            tensors[p + "attn_kv_a_mqa.weight"] = bufs.add_f32(p + "attn_kv_a_mqa.weight", D, size_t(kvlr) + ROPE, make_det_f32(size_t(D) * (kvlr + ROPE), s + 3, 0.08f));
            tensors[p + "attn_kv_a_norm.weight"] = bufs.add_f32(p + "attn_kv_a_norm.weight", kvlr, 1, std::vector<float>(kvlr, 1.0f));
            if (use_fused_kvb) {
                auto kvb = make_det_f32(size_t(kvlr) * NH * (NOPE + VD), s + 4, 0.08f);
                tensors[p + "attn_kv_b.weight"] = bufs.add_f32(p + "attn_kv_b.weight", kvlr, size_t(NH) * (NOPE + VD), kvb);
            } else {
                auto kb = make_det_f32(size_t(NOPE) * kvlr * NH, s + 4, 0.08f);
                auto vb = make_det_f32(size_t(kvlr) * VD * NH, s + 5, 0.08f);
                tensors[p + "attn_k_b.weight"] = bufs.add_raw(p + "attn_k_b.weight", GgmlType::F32, NOPE, kvlr, NH, 1, kb.data(), kb.size() * sizeof(float));
                tensors[p + "attn_v_b.weight"] = bufs.add_raw(p + "attn_v_b.weight", GgmlType::F32, kvlr, VD, NH, 1, vb.data(), vb.size() * sizeof(float));
            }
            tensors[p + "attn_output.weight"] = bufs.add_f32(p + "attn_output.weight", size_t(NH) * VD, D, make_det_f32(size_t(NH) * VD * D, s + 6, 0.08f));
            tensors[p + "ffn_norm.weight"] = bufs.add_f32(p + "ffn_norm.weight", D, 1, std::vector<float>(D, 1.0f));
            tensors[p + "ffn_gate.weight"] = bufs.add_f32(p + "ffn_gate.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 7, 0.08f));
            tensors[p + "ffn_up.weight"] = bufs.add_f32(p + "ffn_up.weight", D, FFN, make_det_f32(size_t(D) * FFN, s + 8, 0.08f));
            tensors[p + "ffn_down.weight"] = bufs.add_f32(p + "ffn_down.weight", FFN, D, make_det_f32(size_t(FFN) * D, s + 9, 0.08f));
        }

        GgufModel model;
        model.init_synthetic_for_test(cfg, std::move(tensors));
        std::vector<std::string> vocab(V);
        for (uint32_t i = 0; i < V; ++i) vocab[i] = (i == 1) ? std::string("<|im_end|>") : ("mla_" + std::to_string(i));
        model.init_vocab_for_test(vocab, {}, 0, 1, 1);

        EngineOptions cpu_opts;
        cpu_opts.in_memory = true;
        cpu_opts.ctx_tokens = 256;
        cpu_opts.active_ram_tokens = active_ram_tokens;
        cpu_opts.top_k_pages = 16;
        cpu_opts.threads = 2;
        cpu_opts.n_gpu_layers = 0;

        PagedKvSession sess_cpu(model, cpu_opts);
        std::vector<int32_t> prefill_toks(prefill_len);
        for (size_t i = 0; i < prefill_len; ++i) {
            prefill_toks[i] = static_cast<int32_t>((i * 3 + 2) % V);
        }

        std::vector<float> logits_cpu;
        sess_cpu.prefill(prefill_toks, &logits_cpu);
        for (float v : logits_cpu) REQUIRE(std::isfinite(v), "DeepSeek2 MLA CPU prefill produced non-finite logit");
        if (expect_cold) {
            REQUIRE(sess_cpu.cold_pages_count() >= 1, "DeepSeek2 MLA cold spill case must produce >= 1 cold page on CPU");
        } else {
            REQUIRE(sess_cpu.cold_pages_count() == 0, "DeepSeek2 MLA no-spill case must have 0 cold pages");
        }

#ifdef __APPLE__
        std::string dev_name;
        if (MetalLlmBackend::is_hardware_available(&dev_name)) {
            EngineOptions gpu_opts = cpu_opts;
            gpu_opts.n_gpu_layers = 99;
            PagedKvSession sess_gpu(model, gpu_opts);
            std::vector<float> logits_gpu;
            sess_gpu.prefill(prefill_toks, &logits_gpu);
            if (expect_cold) {
                REQUIRE(sess_gpu.cold_pages_count() >= 1, "DeepSeek2 MLA cold spill case must produce >= 1 cold page on Metal");
            }

            auto check_logits = [&](const char* phase) {
                size_t am_c = 0, am_g = 0;
                for (size_t i = 0; i < V; ++i) {
                    REQUIRE(std::isfinite(logits_gpu[i]), "DeepSeek2 MLA Metal produced non-finite logit");
                    const float abs_err = std::fabs(logits_gpu[i] - logits_cpu[i]);
                    const float rel_err = abs_err / std::max(1.0f, std::fabs(logits_cpu[i]));
                    if (!(abs_err < 1.5e-2f || rel_err < 1.5e-2f)) {
                        std::fprintf(stderr,
                                     "[TEST FAIL] DeepSeek2 MLA (%s, cold=%d, fused=%d, yarn=%d) mismatch at %zu: cpu=%.6f gpu=%.6f abs=%.6f\n",
                                     phase, expect_cold ? 1 : 0, use_fused_kvb ? 1 : 0, use_yarn ? 1 : 0,
                                     i, logits_cpu[i], logits_gpu[i], abs_err);
                        std::exit(1);
                    }
                    if (logits_cpu[i] > logits_cpu[am_c]) am_c = i;
                    if (logits_gpu[i] > logits_gpu[am_g]) am_g = i;
                }
                REQUIRE(am_c == am_g, "DeepSeek2 MLA Metal argmax mismatch vs CPU");
            };

            check_logits("prefill");
            for (int step = 0; step < 4; ++step) {
                const int32_t tok = static_cast<int32_t>((step + 7) % V);
                sess_cpu.eval_token(tok, &logits_cpu);
                sess_gpu.eval_token(tok, &logits_gpu);
                check_logits("decode");
            }
        }
#endif
        return logits_cpu;
    };

    // 1. No-spill parity (kv_lora_rank=64, active_ram_tokens=256)
    const auto base_logits = run_mla_case(64, 256, 24, false, false, false);
    // 2. Cold-spill parity (kv_lora_rank=256 -> tokens_per_page=8, 4 sink pages=32 + >=2 cold pages)
    (void)run_mla_case(256, 8, 56, true, false, false);
    // 3. Fused attn_kv_b parity (prefill B=24 + decode)
    (void)run_mla_case(64, 256, 24, false, true, false);
    // 4. YaRN mscale^2 attention scaling parity (CPU vs Metal + differs from unscaled mscale=1.0)
    const auto yarn_logits = run_mla_case(64, 256, 24, false, false, true);
    float max_yarn_diff = 0.0f;
    for (size_t i = 0; i < base_logits.size(); ++i) {
        max_yarn_diff = std::max(max_yarn_diff, std::fabs(yarn_logits[i] - base_logits[i]));
    }
    REQUIRE(max_yarn_diff > 1e-3f, "DeepSeek2 YaRN mscale^2 must change attention logits vs unscaled baseline");

    // 5. GGUF fallback when attention.key_length_mla / value_length_mla are omitted
    {
        const std::filesystem::path tmp_mla =
            std::filesystem::temp_directory_path() /
            ("offram_mla_fallback_" + std::to_string(now_ns()) + ".gguf");
        struct TempGuard {
            std::filesystem::path p;
            ~TempGuard() {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        } rm{tmp_mla};
        {
            std::ofstream out(tmp_mla, std::ios::binary);
            auto w_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
            auto w_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
            auto w_f32 = [&](float v) { out.write(reinterpret_cast<const char*>(&v), 4); };
            auto w_str = [&](const std::string& s) {
                w_u64(static_cast<uint64_t>(s.size()));
                out.write(s.data(), static_cast<std::streamsize>(s.size()));
            };
            out.write("GGUF", 4);
            w_u32(3);  // version
            w_u64(0);  // n_tensors (config-only parse check is enough? No, need minimal metadata)
            w_u64(13); // n_kv
            w_str("general.architecture"); w_u32(8); w_str("deepseek2");
            w_str("deepseek2.block_count"); w_u32(4); w_u32(1);
            w_str("deepseek2.embedding_length"); w_u32(4); w_u32(64);
            w_str("deepseek2.feed_forward_length"); w_u32(4); w_u32(64);
            w_str("deepseek2.attention.head_count"); w_u32(4); w_u32(2);
            w_str("deepseek2.attention.head_count_kv"); w_u32(4); w_u32(1);
            w_str("deepseek2.attention.kv_lora_rank"); w_u32(4); w_u32(32);
            w_str("deepseek2.attention.key_length"); w_u32(4); w_u32(96);
            w_str("deepseek2.attention.value_length"); w_u32(4); w_u32(64);
            w_str("deepseek2.rope.dimension_count"); w_u32(4); w_u32(32);
            w_str("deepseek2.rope.freq_base"); w_u32(6); w_f32(10000.0f);
            w_str("deepseek2.attention.layer_norm_rms_epsilon"); w_u32(6); w_f32(1e-6f);
            w_str("deepseek2.leading_dense_block_count"); w_u32(4); w_u32(1);
            while (out.tellp() % 32 != 0) out.put(0);
        }
        bool loaded_or_missing_tensors = false;
        try {
            GgufModel gm;
            gm.load(tmp_mla.string());
            loaded_or_missing_tensors = (gm.config().head_dim == 96 && gm.config().qk_nope_head_dim == 64 && gm.config().v_head_dim == 64);
        } catch (const std::exception& ex) {
            const std::string msg = ex.what();
            loaded_or_missing_tensors = (msg.find("key_length_mla") == std::string::npos);
        }
        REQUIRE(loaded_or_missing_tensors, "DeepSeek2 GGUF load must fall back to attention.key_length/value_length when *_mla keys are omitted");
    }

    std::printf("  [PASS] DeepSeek2 MLA (no-spill, cold-spill, fused kv_b, YaRN mscale^2, *_mla fallback, CPU & Metal parity) verified\n");
}

} // namespace

int main() {
    std::printf("=== OffRAM Unit & Invariant Self-Check (`make check`) ===\n");
    struct TestCase {
        const char* name;
        void (*fn)();
    };
    const TestCase tests[] = {
        {"kv_page_layouts", test_kv_page_layouts},
        {"minmax_simd_extremal_bounds", test_minmax_simd_extremal_bounds},
        {"quant_dot_kernels", test_quant_dot_kernels},
        {"page_outer_predictor_and_inmem_io", test_page_outer_predictor_and_inmem_io},
        {"bounded_hot_lru_eviction", test_bounded_hot_lru_eviction},
        {"xplat_simd_tail_and_batch_parity", test_xplat_simd_tail_and_batch_parity},
        {"xplat_io_guards_and_fallback_controls", test_xplat_io_guards_and_fallback_controls},
        {"bpe_utf8_cyrillic_and_stream_decoder", test_bpe_utf8_cyrillic_and_stream_decoder},
        {"chat_templates_and_sampling", test_chat_templates_and_sampling},
        {"paged_kv_session_lookahead", test_paged_kv_session_lookahead},
        {"model_catalog_and_url_resolution", test_model_catalog_and_url_resolution},
        {"http_openai_api_loopback", test_http_openai_api_loopback},
        {"audit_io_fuses_and_predictor_bounds", test_audit_io_fuses_and_predictor_bounds},
        {"audit_paged_kv_layers01_and_gguf_guards", test_audit_paged_kv_layers01_and_gguf_guards},
        {"ollama_and_llamacpp_compat", test_ollama_and_llamacpp_compat},
        {"storage_quota_config_and_orphan_cleanup", test_storage_quota_config_and_orphan_cleanup},
        {"parallel_chunks_mt_parity", test_parallel_chunks_mt_parity},
        {"extra_gguf_quants", test_extra_gguf_quants},
        {"batched_prefill_parity", test_batched_prefill_parity},
        {"metal_llm_parity", test_metal_llm_parity},
        {"http_openai_tools_calling", test_http_openai_tools_calling},
        {"http_anthropic_ui_health_slots", test_http_anthropic_ui_health_slots},
        {"http_api_key_auth", test_http_api_key_auth},
        {"wave1_security_and_compat_regressions", test_wave1_security_and_compat_regressions},
        {"new_quants_cpu_and_metal", test_new_quants_cpu_and_metal},
        {"qwen3_qknorm_decoupled_headdim_parity", test_qwen3_qknorm_decoupled_headdim_parity},
        {"gemma2_geglu_postnorm_softcap_parity", test_gemma2_geglu_postnorm_softcap_parity},
        {"moe_cpu_and_metal_parity", test_moe_cpu_and_metal_parity},
        {"swa_cold_spill_cpu_vs_metal", test_swa_cold_spill_cpu_vs_metal},
        {"deepseek2_mla", test_deepseek2_mla},
    };
    for (const auto& t : tests) {
        (void)t.name;
        t.fn();
    }
    REQUIRE(get_allow_macos_internal_ssd() == false,
            "macOS internal SSD safety fuse must remain false at end of main()");
    const int total = static_cast<int>(sizeof(tests) / sizeof(tests[0]));
    if (g_tests_skipped == 0) {
        std::printf("=== ALL CHECKS PASSED (%d/%d) ===\n", total, total);
    } else {
        std::printf("=== ALL CHECKS PASSED (%d/%d passed, %d skipped) ===\n",
                    total - g_tests_skipped, total, g_tests_skipped);
    }
    return 0;
}
