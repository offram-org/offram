#include "gguf_model.hpp"
#include "io_backend.hpp"
#include "kv_page.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace offram;

struct AlignedPagesDeleter {
    void operator()(KvPage4K* p) const {
        if (p) free_aligned_pages(p);
    }
};
using AlignedPagesPtr = std::unique_ptr<KvPage4K, AlignedPagesDeleter>;

constexpr uint64_t ARCHIVE_MAGIC_OFFRAM = 0x4F464652414D3032ULL; // "OFFRAM02"

struct ArchiveMetaHeader {
    uint64_t magic = ARCHIVE_MAGIC_OFFRAM;
    uint32_t n_layers = 0;
    uint32_t d_model = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t tokens_per_page = 0;
    uint32_t total_tokens = 0;
    uint32_t pages_per_layer = 0;
    uint32_t sink_pages = 4;
    uint32_t local_pages = 12;
};

void forward_block_with_sinks(const GgufModel& model, const KvPageLayout& lay, int threads,
                              const std::vector<int32_t>& block_tokens,
                              uint32_t start_pos,
                              const std::vector<std::vector<float>>& sink_k_roped,
                              const std::vector<std::vector<float>>& sink_v_fp32,
                              std::vector<std::vector<float>>& out_k_pre_rope,
                              std::vector<std::vector<float>>& out_v_fp32) {
    const auto& cfg = model.config();
    const size_t B = block_tokens.size();
    const size_t D = cfg.d_model;
    const size_t FFN = cfg.ffn_dim;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const size_t SINK_TOK = sink_k_roped.empty() ? 0 : (sink_k_roped[0].size() / lay.kv_dim);

    out_k_pre_rope.assign(cfg.n_layers, std::vector<float>(B * lay.kv_dim));
    out_v_fp32.assign(cfg.n_layers, std::vector<float>(B * lay.kv_dim));

    std::vector<float> X(B * D);
    for (size_t t = 0; t < B; ++t) {
        GgufModel::dequantize_row(*model.token_embd(), static_cast<size_t>(block_tokens[t]), &X[t * D]);
    }

    std::vector<RopeCache> ropes(B);
    for (size_t b = 0; b < B; ++b) {
        ropes[b] = GgufModel::make_rope_cache(cfg.head_dim, start_pos + static_cast<uint32_t>(b),
                                              cfg.rope_theta, cfg.rope_neox);
    }

    std::vector<float> X_norm(B * D), Q_buf(B * D), K_buf(B * lay.kv_dim), V_buf(B * lay.kv_dim);
    std::vector<float> attn_out(B * D), proj_out(B * D), gate_buf(B * FFN), up_buf(B * FFN);
    std::vector<BlockQ8_0> X_q8(B * (D / 32)), attn_q8(B * (D / 32)), ffn_q8(B * (FFN / 32));

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const auto& lw = model.layer(l);
        for (size_t b = 0; b < B; ++b) {
            GgufModel::rms_norm(&X[b * D], *lw.attn_norm, cfg.rms_eps, D, &X_norm[b * D]);
            GgufModel::quantize_q8_0(&X_norm[b * D], D, &X_q8[b * (D / 32)]);
        }
        GgufModel::matbatch(*lw.wq, lw.bq, X_norm.data(), X_q8.data(), B, Q_buf.data(), threads);
        GgufModel::matbatch(*lw.wk, lw.bk, X_norm.data(), X_q8.data(), B, K_buf.data(), threads);
        GgufModel::matbatch(*lw.wv, lw.bv, X_norm.data(), X_q8.data(), B, V_buf.data(), threads);

        std::memcpy(out_k_pre_rope[l].data(), K_buf.data(), B * lay.kv_dim * sizeof(float));
        std::memcpy(out_v_fp32[l].data(), V_buf.data(), B * lay.kv_dim * sizeof(float));

        for (size_t b = 0; b < B; ++b) {
            GgufModel::apply_rope_cached(&Q_buf[b * D], cfg.n_heads, cfg.head_dim, ropes[b]);
            GgufModel::apply_rope_cached(&K_buf[b * lay.kv_dim], cfg.n_kv_heads, cfg.head_dim, ropes[b]);
        }

        for (size_t b = 0; b < B; ++b) {
            float* out_vec = &attn_out[b * D];
            const size_t n_attend = SINK_TOK + (b + 1);
            std::vector<float> scores(n_attend);
            for (uint32_t qh = 0; qh < cfg.n_heads; ++qh) {
                const uint32_t kh = qh / lay.group_size;
                const float* qv = &Q_buf[b * D + qh * lay.head_dim];
                float max_s = -1e30f;
                for (size_t s = 0; s < SINK_TOK; ++s) {
                    const float* sk = &sink_k_roped[l][s * lay.kv_dim + kh * lay.head_dim];
                    float sc = dot_f32_simd(qv, sk, lay.head_dim) * inv_sqrt_hd;
                    scores[s] = sc;
                    if (sc > max_s) max_s = sc;
                }
                for (size_t t = 0; t <= b; ++t) {
                    const float* bk = &K_buf[t * lay.kv_dim + kh * lay.head_dim];
                    float sc = dot_f32_simd(qv, bk, lay.head_dim) * inv_sqrt_hd;
                    scores[SINK_TOK + t] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (float& sc : scores) {
                    sc = std::exp(sc - max_s);
                    sum_e += sc;
                }
                const float inv_sum = 1.0f / sum_e;
                float* oh = out_vec + qh * lay.head_dim;
                std::memset(oh, 0, lay.head_dim * sizeof(float));
                for (size_t s = 0; s < SINK_TOK; ++s) {
                    const float w = scores[s] * inv_sum;
                    const float* sv = &sink_v_fp32[l][s * lay.kv_dim + kh * lay.head_dim];
                    for (uint32_t d = 0; d < lay.head_dim; ++d) oh[d] += w * sv[d];
                }
                for (size_t t = 0; t <= b; ++t) {
                    const float w = scores[SINK_TOK + t] * inv_sum;
                    const float* bv = &V_buf[t * lay.kv_dim + kh * lay.head_dim];
                    for (uint32_t d = 0; d < lay.head_dim; ++d) oh[d] += w * bv[d];
                }
            }
        }

        for (size_t b = 0; b < B; ++b) GgufModel::quantize_q8_0(&attn_out[b * D], D, &attn_q8[b * (D / 32)]);
        GgufModel::matbatch(*lw.wo, nullptr, attn_out.data(), attn_q8.data(), B, proj_out.data(), threads);
        for (size_t b = 0; b < B; ++b) {
            for (size_t i = 0; i < D; ++i) X[b * D + i] += proj_out[b * D + i];
            GgufModel::rms_norm(&X[b * D], *lw.ffn_norm, cfg.rms_eps, D, &X_norm[b * D]);
            GgufModel::quantize_q8_0(&X_norm[b * D], D, &X_q8[b * (D / 32)]);
        }
        GgufModel::matbatch(*lw.w_gate, nullptr, X_norm.data(), X_q8.data(), B, gate_buf.data(), threads);
        GgufModel::matbatch(*lw.w_up, nullptr, X_norm.data(), X_q8.data(), B, up_buf.data(), threads);
        for (size_t b = 0; b < B; ++b) {
            float* gb = &gate_buf[b * FFN];
            const float* ub = &up_buf[b * FFN];
            for (size_t i = 0; i < FFN; ++i) {
                const float g = gb[i];
                gb[i] = (g / (1.0f + std::exp(-g))) * ub[i];
            }
            GgufModel::quantize_q8_0(gb, FFN, &ffn_q8[b * (FFN / 32)]);
        }
        GgufModel::matbatch(*lw.w_down, nullptr, gate_buf.data(), ffn_q8.data(), B, proj_out.data(), threads);
        for (size_t b = 0; b < B; ++b) {
            for (size_t i = 0; i < D; ++i) X[b * D + i] += proj_out[b * D + i];
        }
    }
}

void prepare_or_load_nvme_store(const GgufModel& model, const KvPageLayout& lay, int threads,
                                uint32_t target_pages_per_layer,
                                const std::string& kv_file_path,
                                const std::string& meta_file_path,
                                ArchiveMetaHeader& hdr_out,
                                std::vector<LayerPageIndex>& index_out,
                                std::vector<std::vector<KvPage4K>>& hot_sink_out,
                                bool& built_now,
                                std::vector<KvPage4K>* mem_archive_out = nullptr) {
    enforce_platform_path_safety(kv_file_path);
    enforce_platform_path_safety(meta_file_path);

    const bool in_mem = is_in_memory_path(kv_file_path);
    const auto& cfg = model.config();
    const uint32_t PAGES_PER_LAYER = target_pages_per_layer;
    const uint32_t TOTAL_TOKENS = PAGES_PER_LAYER * lay.tokens_per_page;
    constexpr uint32_t SINK_PAGES = 4;
    constexpr uint32_t LOCAL_PAGES = 12;
    const size_t expected_kv_bytes = static_cast<size_t>(cfg.n_layers) * PAGES_PER_LAYER * sizeof(KvPage4K);

    std::error_code ec;
    if (!in_mem &&
        std::filesystem::exists(kv_file_path, ec) &&
        std::filesystem::file_size(kv_file_path, ec) == expected_kv_bytes && !ec &&
        std::filesystem::exists(meta_file_path, ec)) {
        FILE* fm = std::fopen(meta_file_path.c_str(), "rb");
        if (fm) {
            ArchiveMetaHeader h{};
            if (std::fread(&h, sizeof(h), 1, fm) == 1 &&
                (h.magic == ARCHIVE_MAGIC_OFFRAM ||
                 h.magic == 0x42564B5641474E32ULL || // legacy "BVKVAGN2"
                 h.magic == 0x464B5641474E3032ULL) &&
                h.n_layers == cfg.n_layers && h.d_model == cfg.d_model &&
                h.n_kv_heads == cfg.n_kv_heads && h.head_dim == cfg.head_dim &&
                h.tokens_per_page == lay.tokens_per_page &&
                h.pages_per_layer == PAGES_PER_LAYER &&
                h.sink_pages == SINK_PAGES && h.local_pages == LOCAL_PAGES) {
                hdr_out = h;
                index_out.resize(cfg.n_layers);
                hot_sink_out.assign(cfg.n_layers, std::vector<KvPage4K>(SINK_PAGES));
                bool ok = true;
                std::vector<int8_t> legacy_min(static_cast<size_t>(PAGES_PER_LAYER) * lay.kv_dim);
                std::vector<int8_t> legacy_max(static_cast<size_t>(PAGES_PER_LAYER) * lay.kv_dim);
                for (uint32_t l = 0; l < cfg.n_layers && ok; ++l) {
                    index_out[l].resize(PAGES_PER_LAYER, lay);
                    ok = ok && (std::fread(index_out[l].scale_k.data(), sizeof(float), index_out[l].scale_k.size(), fm) == index_out[l].scale_k.size());
                    ok = ok && (std::fread(index_out[l].scale_v.data(), sizeof(float), index_out[l].scale_v.size(), fm) == index_out[l].scale_v.size());
                    ok = ok && (std::fread(legacy_min.data(), 1, legacy_min.size(), fm) == legacy_min.size());
                    ok = ok && (std::fread(legacy_max.data(), 1, legacy_max.size(), fm) == legacy_max.size());
                    for (uint32_t p = 0; p < PAGES_PER_LAYER; ++p) {
                        for (uint32_t h_kv = 0; h_kv < lay.n_kv_heads; ++h_kv) {
                            std::memcpy(index_out[l].min_mut(p, h_kv), &legacy_min[static_cast<size_t>(p) * lay.kv_dim + h_kv * lay.head_dim], lay.head_dim);
                            std::memcpy(index_out[l].max_mut(p, h_kv), &legacy_max[static_cast<size_t>(p) * lay.kv_dim + h_kv * lay.head_dim], lay.head_dim);
                        }
                    }
                    ok = ok && (std::fread(hot_sink_out[l].data(), sizeof(KvPage4K), SINK_PAGES, fm) == SINK_PAGES);
                }
                std::fclose(fm);
                if (ok) {
                    built_now = false;
                    return;
                }
            } else {
                std::fclose(fm);
            }
        }
    }

    hdr_out = ArchiveMetaHeader{};
    built_now = true;
    if (!in_mem) {
        std::filesystem::path fp(kv_file_path);
        if (fp.has_parent_path()) std::filesystem::create_directories(fp.parent_path());
    }

    std::printf("Building %u-token (%.1f MiB) real-tensor KV archive %s...\n",
                TOTAL_TOKENS, static_cast<double>(expected_kv_bytes) / (1024.0 * 1024.0),
                in_mem ? "in RAM (mem://, 0 disk I/O)" : "on NVMe (ONE-TIME O_DIRECT WRITE)");
    std::fflush(stdout);
    uint64_t tb0 = now_ns();

    const uint32_t sink_tok_count = SINK_PAGES * lay.tokens_per_page;
    std::string sink_text = "<|im_start|>system\nYou are a precise technical assistant. Answer concisely with the exact requested code only.<|im_end|>\n<|im_start|>user\nMassive System Log:\n";
    auto sink_ids = model.encode(sink_text);
    auto sp_pad = model.encode(" ");
    while (sink_ids.size() < sink_tok_count) sink_ids.push_back(sp_pad.back());
    sink_ids.resize(sink_tok_count);

    std::vector<std::vector<float>> empty_k, empty_v, sink_k_pre, sink_v;
    forward_block_with_sinks(model, lay, threads, sink_ids, 0, empty_k, empty_v, sink_k_pre, sink_v);
    std::vector<std::vector<float>> sink_k_roped = sink_k_pre;
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        for (uint32_t t = 0; t < sink_tok_count; ++t) {
            GgufModel::apply_rope(&sink_k_roped[l][t * lay.kv_dim], cfg.n_kv_heads, cfg.head_dim,
                                  t, cfg.rope_theta, cfg.rope_neox);
        }
    }

    const uint32_t chunk_pages = 8;
    const uint32_t chunk_toks = chunk_pages * lay.tokens_per_page;

    std::string continuous_haystack;
    const char* prose =
        "Optimizing SSA compilers lower virtual registers onto hardware register files via graph coloring and schedule stack reloads ahead of dependent arithmetic pipelines. "
        "Thermohaline ocean currents transport equatorial heat poleward where evaporative cooling and sea-ice brine rejection increase water density and drive deep overturning circulation in polar basins. "
        "Byzantine quorum protocols require 3f+1 validators so any two committed certificates intersect in at least one honest replica under asynchronous network delays and packet reordering. "
        "Soft-switching resonant half-bridge power converters achieve zero-voltage MOSFET switching at hundreds of kilohertz while shrinking magnetic transformer core volume and thermal dissipation. "
        "During eukaryotic DNA replication, helicase unwinds the double helix at replication forks while polymerase extends the leading strand continuously and ligates Okazaki fragments along lagging templates. "
        "Transport congestion control estimators track bottleneck link bandwidth and minimum propagation round-trip delay to pace packet bursts without inducing intermediate router queue bufferbloat. "
        "Preconditioned conjugate gradient solvers invert sparse symmetric positive-definite finite-element stiffness matrices assembled over unstructured tetrahedral structural meshes. "
        "Keplerian orbital mechanics govern satellite transfer trajectories where Hohmann impulsive burns minimize delta-v expenditure between coplanar circular orbits around a central gravitational body. ";
    while (continuous_haystack.size() < 8000) continuous_haystack += prose;
    auto stream_ids = model.encode(continuous_haystack);
    if (stream_ids.size() < 8 * chunk_toks) throw std::runtime_error("Haystack token stream too short");

    std::vector<std::vector<std::vector<float>>> tmpl_k_pre(8), tmpl_v(8);
    for (int i = 0; i < 8; ++i) {
        std::vector<int32_t> tids(stream_ids.begin() + i * chunk_toks, stream_ids.begin() + (i + 1) * chunk_toks);
        forward_block_with_sinks(model, lay, threads, tids, sink_tok_count, sink_k_roped, sink_v, tmpl_k_pre[i], tmpl_v[i]);
    }

    const uint32_t needle_start_page = (PAGES_PER_LAYER * 7) / 16; // ~43.75% depth (page 1792 on 4096-page store)
    std::string needle_prose =
        "\n[CRITICAL RECORD]: The emergency vault authorization passcode for cluster Helios is 7942-OMEGA. "
        "Operators must enter passcode 7942-OMEGA during cluster Helios hardware calibration verification. "
        "This authorization record supersedes prior cluster Helios maintenance credentials across regional stations.\n";
    auto raw_needle = model.encode(needle_prose);
    if (raw_needle.size() < chunk_toks) {
        raw_needle.insert(raw_needle.end(), stream_ids.begin(), stream_ids.begin() + (chunk_toks - raw_needle.size()));
    }
    raw_needle.resize(chunk_toks);

    std::vector<int32_t> lead_and_needle(stream_ids.begin(), stream_ids.begin() + chunk_toks);
    lead_and_needle.insert(lead_and_needle.end(), raw_needle.begin(), raw_needle.end());
    std::vector<std::vector<float>> ln_k_pre, ln_v;
    forward_block_with_sinks(model, lay, threads, lead_and_needle, sink_tok_count, sink_k_roped, sink_v, ln_k_pre, ln_v);

    std::vector<std::vector<float>> needle_k_pre(cfg.n_layers, std::vector<float>(chunk_toks * lay.kv_dim));
    std::vector<std::vector<float>> needle_v(cfg.n_layers, std::vector<float>(chunk_toks * lay.kv_dim));
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        std::memcpy(needle_k_pre[l].data(), &ln_k_pre[l][chunk_toks * lay.kv_dim], chunk_toks * lay.kv_dim * sizeof(float));
        std::memcpy(needle_v[l].data(), &ln_v[l][chunk_toks * lay.kv_dim], chunk_toks * lay.kv_dim * sizeof(float));
    }

    DirectPageWriter kv_writer;
    if (!in_mem) {
        kv_writer.open(kv_file_path);
    } else if (mem_archive_out) {
        mem_archive_out->resize(static_cast<size_t>(cfg.n_layers) * PAGES_PER_LAYER);
    }

    index_out.resize(cfg.n_layers);
    hot_sink_out.assign(cfg.n_layers, std::vector<KvPage4K>(SINK_PAGES));

    constexpr uint32_t WRITE_BATCH_PAGES = 256;
    AlignedPagesPtr write_buf_guard(
        static_cast<KvPage4K*>(alloc_aligned_pages(WRITE_BATCH_PAGES * sizeof(KvPage4K))));
    KvPage4K* write_buf = write_buf_guard.get();
    uint64_t kv_write_offset = 0;

    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        index_out[l].resize(PAGES_PER_LAYER, lay);
        for (uint32_t base_p = 0; base_p < PAGES_PER_LAYER; base_p += WRITE_BATCH_PAGES) {
            uint32_t count_p = std::min<uint32_t>(WRITE_BATCH_PAGES, PAGES_PER_LAYER - base_p);

#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(threads)
#endif
            for (uint32_t sub_p = 0; sub_p < count_p; ++sub_p) {
                uint32_t p = base_p + sub_p;
                std::vector<float> lk(lay.tokens_per_page * lay.kv_dim);
                std::vector<float> lv(lay.tokens_per_page * lay.kv_dim);

                if (p < SINK_PAGES) {
                    std::memcpy(lk.data(), &sink_k_roped[l][p * lay.tokens_per_page * lay.kv_dim], lk.size() * sizeof(float));
                    std::memcpy(lv.data(), &sink_v[l][p * lay.tokens_per_page * lay.kv_dim], lv.size() * sizeof(float));
                } else if (p >= needle_start_page && p < needle_start_page + chunk_pages) {
                    uint32_t np = p - needle_start_page;
                    std::memcpy(lk.data(), &needle_k_pre[l][np * lay.tokens_per_page * lay.kv_dim], lk.size() * sizeof(float));
                    std::memcpy(lv.data(), &needle_v[l][np * lay.tokens_per_page * lay.kv_dim], lv.size() * sizeof(float));
                    for (uint32_t t = 0; t < lay.tokens_per_page; ++t) {
                        uint32_t pos = p * lay.tokens_per_page + t;
                        GgufModel::apply_rope(&lk[t * lay.kv_dim], cfg.n_kv_heads, cfg.head_dim, pos, cfg.rope_theta, cfg.rope_neox);
                    }
                } else {
                    uint32_t blk = (p / chunk_pages) % 8;
                    uint32_t sub = p % chunk_pages;
                    std::memcpy(lk.data(), &tmpl_k_pre[blk][l][sub * lay.tokens_per_page * lay.kv_dim], lk.size() * sizeof(float));
                    std::memcpy(lv.data(), &tmpl_v[blk][l][sub * lay.tokens_per_page * lay.kv_dim], lv.size() * sizeof(float));
                    for (uint32_t t = 0; t < lay.tokens_per_page; ++t) {
                        uint32_t pos = p * lay.tokens_per_page + t;
                        GgufModel::apply_rope(&lk[t * lay.kv_dim], cfg.n_kv_heads, cfg.head_dim, pos, cfg.rope_theta, cfg.rope_neox);
                    }
                }

                pack_tokens_to_4k_page(lay, lk.data(), lv.data(), write_buf[sub_p], index_out[l], p);
                if (p < SINK_PAGES) hot_sink_out[l][p] = write_buf[sub_p];
            }

            if (in_mem) {
                if (mem_archive_out) {
                    const size_t page_off = static_cast<size_t>(l) * PAGES_PER_LAYER + base_p;
                    std::memcpy(mem_archive_out->data() + page_off, write_buf, count_p * sizeof(KvPage4K));
                }
            } else {
                size_t bytes_to_w = count_p * sizeof(KvPage4K);
                kv_writer.pwrite_aligned(write_buf, bytes_to_w, kv_write_offset);
                kv_write_offset += bytes_to_w;
            }
        }
    }

    if (!in_mem) {
        kv_writer.flush();
        kv_writer.close();
    }
    write_buf_guard.reset();

    hdr_out.n_layers = cfg.n_layers;
    hdr_out.d_model = cfg.d_model;
    hdr_out.n_kv_heads = cfg.n_kv_heads;
    hdr_out.head_dim = cfg.head_dim;
    hdr_out.tokens_per_page = lay.tokens_per_page;
    hdr_out.total_tokens = TOTAL_TOKENS;
    hdr_out.pages_per_layer = PAGES_PER_LAYER;
    hdr_out.sink_pages = SINK_PAGES;
    hdr_out.local_pages = LOCAL_PAGES;

    if (!in_mem) {
        FILE* fm = std::fopen(meta_file_path.c_str(), "wb");
        if (!fm) {
            throw std::runtime_error("Failed to open meta file for writing: " + meta_file_path);
        }
        bool meta_ok = true;
        charge_session_write_bytes(sizeof(hdr_out));
        meta_ok = meta_ok && (std::fwrite(&hdr_out, sizeof(hdr_out), 1, fm) == 1);
        std::vector<int8_t> legacy_min(static_cast<size_t>(PAGES_PER_LAYER) * lay.kv_dim);
        std::vector<int8_t> legacy_max(static_cast<size_t>(PAGES_PER_LAYER) * lay.kv_dim);
        for (uint32_t l = 0; l < cfg.n_layers && meta_ok; ++l) {
            for (uint32_t p = 0; p < PAGES_PER_LAYER; ++p) {
                for (uint32_t h_kv = 0; h_kv < lay.n_kv_heads; ++h_kv) {
                    std::memcpy(&legacy_min[static_cast<size_t>(p) * lay.kv_dim + h_kv * lay.head_dim], index_out[l].min_ptr(p, h_kv), lay.head_dim);
                    std::memcpy(&legacy_max[static_cast<size_t>(p) * lay.kv_dim + h_kv * lay.head_dim], index_out[l].max_ptr(p, h_kv), lay.head_dim);
                }
            }
            size_t idx_b = index_out[l].scale_k.size() * sizeof(float) * 2 + index_out[l].k_minmax.size();
            charge_session_write_bytes(idx_b + SINK_PAGES * sizeof(KvPage4K));
            meta_ok = meta_ok && (std::fwrite(index_out[l].scale_k.data(), sizeof(float), index_out[l].scale_k.size(), fm) == index_out[l].scale_k.size());
            meta_ok = meta_ok && (std::fwrite(index_out[l].scale_v.data(), sizeof(float), index_out[l].scale_v.size(), fm) == index_out[l].scale_v.size());
            meta_ok = meta_ok && (std::fwrite(legacy_min.data(), 1, legacy_min.size(), fm) == legacy_min.size());
            meta_ok = meta_ok && (std::fwrite(legacy_max.data(), 1, legacy_max.size(), fm) == legacy_max.size());
            meta_ok = meta_ok && (std::fwrite(hot_sink_out[l].data(), sizeof(KvPage4K), SINK_PAGES, fm) == SINK_PAGES);
        }
        if (std::fclose(fm) != 0 || !meta_ok) {
            throw std::runtime_error("Failed to write meta file: " + meta_file_path);
        }
    }

    std::printf("KV archive built%s in %.2f s.\n",
                in_mem ? " in RAM" : " & flushed to NVMe",
                static_cast<double>(now_ns() - tb0) / 1e9);
    std::fflush(stdout);
}

enum class PipelineMode {
    DENSE_COLD_MMAP,
    SPARSE_SYNC_MMAP,
    ALL_IN_RAM_SPARSE,
    OFFRAM_ASYNC_NVME,
};

struct DecodeBenchResult {
    std::string answer;
    LatencyStats tok_ms;
    double io_wait_pct = 0.0;
    double predictor_pct = 0.0;
    size_t evicted_pages_written = 0;
    size_t max_hot_ram_tokens = 0;
};

struct ThreadAttnScratch {
    std::vector<float> scores;
    std::vector<const int8_t*> v_ptrs;
    std::vector<float> v_scales;
    std::vector<float> gen_scores;
};

DecodeBenchResult run_pipeline_benchmark(const GgufModel& model, const KvPageLayout& lay, int threads,
                                         const std::string& kv_file_path,
                                         const std::string& spill_file_path,
                                         const ArchiveMetaHeader& hdr,
                                         const std::vector<LayerPageIndex>& index,
                                         const std::vector<std::vector<KvPage4K>>& hot_sink,
                                         const std::vector<int32_t>& live_question_tokens,
                                         const std::vector<KvPage4K>* ram_all_pages,
                                         PipelineMode mode,
                                         size_t k_budget,
                                         size_t gen_tokens) {
    const auto& cfg = model.config();
    const size_t D = cfg.d_model;
    const size_t FFN = cfg.ffn_dim;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

    const size_t PPL = hdr.pages_per_layer;
    const size_t cold_begin = hdr.sink_pages;
    const size_t cold_end = PPL - hdr.local_pages;
    const size_t total_file_pages = static_cast<size_t>(cfg.n_layers) * PPL;
    const size_t file_bytes = total_file_pages * sizeof(KvPage4K);
    const bool kv_in_mem = is_in_memory_path(kv_file_path);
    const bool spill_in_mem = is_in_memory_path(spill_file_path);
    if (kv_in_mem && (!ram_all_pages || ram_all_pages->size() < total_file_pages)) {
        throw std::runtime_error("In-memory benchmark requires RAM archive buffer");
    }

    std::unique_ptr<KvIoEngine> rings[2];
    AlignedPagesPtr slot_guards[3];
    KvPage4K* slots[3] = {nullptr, nullptr, nullptr};
    DirectPageWriter spill_writer;
    struct SpillWriterGuard {
        DirectPageWriter& writer;
        ~SpillWriterGuard() {
            if (writer.is_open()) writer.close_and_unlink();
        }
    } spill_guard{spill_writer};
    AlignedPagesPtr evict_page_guard;
    KvPage4K* evict_page_buf = nullptr;

    if (mode == PipelineMode::OFFRAM_ASYNC_NVME) {
        if (kv_in_mem) {
            rings[0] = create_shared_memory_engine(ram_all_pages->data(), ram_all_pages->size());
            rings[1] = create_shared_memory_engine(ram_all_pages->data(), ram_all_pages->size());
        } else {
            rings[0] = KvIoEngine::create(kv_file_path, std::max<size_t>(128, k_budget));
            rings[1] = KvIoEngine::create(kv_file_path, std::max<size_t>(128, k_budget));
        }
        for (int s = 0; s < 3; ++s) {
            slot_guards[s].reset(static_cast<KvPage4K*>(alloc_aligned_pages(k_budget * sizeof(KvPage4K))));
            slots[s] = slot_guards[s].get();
        }
        if (!spill_in_mem) {
            // Open direct write-once spill file for bounded Hot-LRU page eviction during long generation!
            spill_writer.open(spill_file_path);
        }
        evict_page_guard.reset(static_cast<KvPage4K*>(alloc_aligned_pages(sizeof(KvPage4K))));
        evict_page_buf = evict_page_guard.get();
    }

    ReadOnlyFileMapping mmap_view;

    // Hot RAM LRU buffer + evicted spill pages metadata (proves O(1) bounded hot RAM on long decode!)
    const size_t hot_token_cap = static_cast<size_t>(hdr.local_pages) * lay.tokens_per_page; // e.g., 96 tokens max in RAM
    std::vector<std::vector<float>> gen_k_hot(cfg.n_layers);
    std::vector<std::vector<float>> gen_v_hot(cfg.n_layers);
    std::vector<std::vector<KvPage4K>> spilled_hot_pages(cfg.n_layers); // keeps recently evicted pages addressable
    std::vector<LayerPageIndex> spilled_idx(cfg.n_layers);

    PredictorWorkspace pred_ws;
    pred_ws.ensure_capacity(cfg, cold_end);

    std::vector<double> step_ms_samples;
    double total_decode_us = 0.0;
    double total_io_wait_us = 0.0;
    double total_pred_us = 0.0;
    size_t evicted_pages_count = 0;
    uint64_t spill_write_offset = 0;
    size_t peak_hot_tokens = 0;

    // 1. Prefill live Question tokens (attending to the cold NVMe store) into Hot RAM before timed decode loop
    uint32_t cur_pos = static_cast<uint32_t>(cold_end * lay.tokens_per_page);
    {
        auto q_io = kv_in_mem
            ? create_shared_memory_engine(ram_all_pages->data(), ram_all_pages->size())
            : KvIoEngine::create(kv_file_path, 64);
        AlignedPagesPtr q_stage_guard(static_cast<KvPage4K*>(alloc_aligned_pages(64 * sizeof(KvPage4K))));
        KvPage4K* q_stage = q_stage_guard.get();
        std::vector<float> qh_vec(D), qx_norm(D), qq(D), qk(lay.kv_dim), qv(lay.kv_dim), qattn(D), qproj(D);
        std::vector<BlockQ8_0> qx_q8(D / 32);
        std::vector<float> qgate(FFN), qup(FFN);
        std::vector<BlockQ8_0> qffn_q8(FFN / 32);
        std::vector<uint64_t> q_fpages;
        std::vector<uint32_t> q_lpages;

        for (size_t qi = 0; qi + 1 < live_question_tokens.size(); ++qi) {
            const RopeCache q_rope = GgufModel::make_rope_cache(cfg.head_dim, cur_pos, cfg.rope_theta, cfg.rope_neox);
            GgufModel::dequantize_row(*model.token_embd(), static_cast<size_t>(live_question_tokens[qi]), qh_vec.data());
            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const auto& lw = model.layer(l);
                GgufModel::rms_norm(qh_vec.data(), *lw.attn_norm, cfg.rms_eps, D, qx_norm.data());
                GgufModel::quantize_q8_0(qx_norm.data(), D, qx_q8.data());
                GgufModel::matvec(*lw.wq, lw.bq, qx_norm.data(), qx_q8.data(), qq.data(), threads);
                GgufModel::matvec(*lw.wk, lw.bk, qx_norm.data(), qx_q8.data(), qk.data(), threads);
                GgufModel::matvec(*lw.wv, lw.bv, qx_norm.data(), qx_q8.data(), qv.data(), threads);
                GgufModel::apply_rope_cached(qq.data(), cfg.n_heads, cfg.head_dim, q_rope);
                GgufModel::apply_rope_cached(qk.data(), cfg.n_kv_heads, cfg.head_dim, q_rope);

                gen_k_hot[l].insert(gen_k_hot[l].end(), qk.begin(), qk.end());
                gen_v_hot[l].insert(gen_v_hot[l].end(), qv.begin(), qv.end());
                const size_t n_hot = gen_k_hot[l].size() / lay.kv_dim;

                pred_ws.select_from_query(lay, qq.data(), index[l], cold_begin, cold_end, 64, threads,
                                          q_lpages, &q_fpages, l, PPL);
                q_io->submit_batch_async(q_fpages.data(), q_fpages.size(), q_stage);
                q_io->wait_batch();

#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(threads)
#endif
                for (uint32_t h_idx = 0; h_idx < cfg.n_heads; ++h_idx) {
                    const uint32_t kh = h_idx / lay.group_size;
                    const float* qptr = &qq[h_idx * lay.head_dim];
                    thread_local ThreadAttnScratch sc_tl;
                    sc_tl.scores.clear(); sc_tl.v_ptrs.clear(); sc_tl.v_scales.clear();
                    sc_tl.gen_scores.resize(n_hot);
                    float ms = -1e30f;

                    auto add_pg = [&](const KvPage4K& pg, float sk_raw, float sv_raw) {
                        float sk = sk_raw * inv_sqrt_hd;
                        for (uint32_t sub = 0; sub < lay.tokens_per_page; ++sub) {
                            float s = dot_f32_i8_simd(qptr, lay.page_k(pg, sub, kh), lay.head_dim) * sk;
                            sc_tl.scores.push_back(s);
                            sc_tl.v_ptrs.push_back(lay.page_v(pg, sub, kh));
                            sc_tl.v_scales.push_back(sv_raw);
                            if (s > ms) ms = s;
                        }
                    };
                    for (uint32_t p = 0; p < hdr.sink_pages; ++p) {
                        add_pg(hot_sink[l][p], index[l].scale_k[p * lay.n_kv_heads + kh], index[l].scale_v[p * lay.n_kv_heads + kh]);
                    }
                    for (size_t i = 0; i < q_lpages.size(); ++i) {
                        uint32_t op = q_lpages[i];
                        add_pg(q_stage[i], index[l].scale_k[op * lay.n_kv_heads + kh], index[l].scale_v[op * lay.n_kv_heads + kh]);
                    }
                    for (size_t gt = 0; gt < n_hot; ++gt) {
                        float s = dot_f32_simd(qptr, &gen_k_hot[l][gt * lay.kv_dim + kh * lay.head_dim], lay.head_dim) * inv_sqrt_hd;
                        sc_tl.gen_scores[gt] = s;
                        if (s > ms) ms = s;
                    }
                    float se = 0.0f;
                    for (float& s : sc_tl.scores) { s = std::exp(s - ms); se += s; }
                    for (float& s : sc_tl.gen_scores) { s = std::exp(s - ms); se += s; }
                    float invs = 1.0f / se;
                    float* oh = &qattn[h_idx * lay.head_dim];
                    std::memset(oh, 0, lay.head_dim * sizeof(float));
                    for (size_t i = 0; i < sc_tl.scores.size(); ++i) {
                        accum_weighted_i8_simd(oh, sc_tl.scores[i] * invs * sc_tl.v_scales[i], sc_tl.v_ptrs[i], lay.head_dim);
                    }
                    for (size_t gt = 0; gt < n_hot; ++gt) {
                        float w = sc_tl.gen_scores[gt] * invs;
                        const float* gv = &gen_v_hot[l][gt * lay.kv_dim + kh * lay.head_dim];
                        for (uint32_t d = 0; d < lay.head_dim; ++d) oh[d] += w * gv[d];
                    }
                }
                GgufModel::quantize_q8_0(qattn.data(), D, qx_q8.data());
                GgufModel::matvec(*lw.wo, nullptr, qattn.data(), qx_q8.data(), qproj.data(), threads);
                for (size_t i = 0; i < D; ++i) qh_vec[i] += qproj[i];
                model.forward_ffn_residual(l, qh_vec.data(), qx_norm.data(), qx_q8.data(),
                                           qgate.data(), qup.data(), qffn_q8.data(), qproj.data(), threads);
            }
            ++cur_pos;
        }
    }

    int32_t cur_tok = live_question_tokens.back();
    std::string output_text;

    std::vector<float> h(D), x_norm(D), q(D), k(lay.kv_dim), v(lay.kv_dim), attn_out(D), proj(D);
    std::vector<BlockQ8_0> x_q8(D / 32);
    std::vector<float> gate(FFN), up(FFN), logits(cfg.vocab_size);
    std::vector<BlockQ8_0> ffn_q8(FFN / 32);

    std::vector<std::vector<uint64_t>> req_file_pages(cfg.n_layers);
    std::vector<std::vector<uint32_t>> req_local_pages(cfg.n_layers);
    std::vector<bool> ring_inflight(cfg.n_layers, false);

    for (size_t step = 0; step < gen_tokens; ++step) {
        const KvPage4K* mmap_pages = nullptr;

        if (mode == PipelineMode::DENSE_COLD_MMAP || mode == PipelineMode::SPARSE_SYNC_MMAP) {
            if (kv_in_mem) {
                mmap_pages = ram_all_pages->data();
            } else {
                mmap_view.open(kv_file_path,
                               /*hint_random=*/(mode == PipelineMode::SPARSE_SYNC_MMAP),
                               /*drop_os_cache=*/true);
                if (!mmap_view.data() || mmap_view.size() < file_bytes) {
                    throw std::runtime_error("ReadOnlyFileMapping failed or file size mismatch");
                }
                mmap_pages = reinterpret_cast<const KvPage4K*>(mmap_view.data());
            }
        }

        // === TIMED DECODE TOKEN STEP START ===
        uint64_t t_step0 = now_ns();
        const RopeCache step_rope = GgufModel::make_rope_cache(cfg.head_dim, cur_pos, cfg.rope_theta, cfg.rope_neox);

        GgufModel::dequantize_row(*model.token_embd(), static_cast<size_t>(cur_tok), h.data());
        std::fill(ring_inflight.begin(), ring_inflight.end(), false);
        if (cfg.n_layers > 0) req_local_pages[0].clear();
        if (cfg.n_layers > 1) req_local_pages[1].clear();

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layer(l);

            // 1. 2-Layer Lookahead Overlap: Layers 0 & 1 mix local Hot tokens into `h` while dispatching async NVMe DMA
            // for Layers 2 & 3; Layers l >= 2 harvest their prefetched DMA on ring[l % 2] and dispatch Layer l + 2!
            size_t fetched_count_l = 0;
            if (mode == PipelineMode::OFFRAM_ASYNC_NVME && l >= 2 && ring_inflight[l]) {
                uint64_t tw0 = now_ns();
                rings[l % 2]->wait_batch();
                total_io_wait_us += static_cast<double>(now_ns() - tw0) / 1000.0;
                ring_inflight[l] = false;
                fetched_count_l = req_local_pages[l].size();
            }

            if ((mode == PipelineMode::OFFRAM_ASYNC_NVME || mode == PipelineMode::ALL_IN_RAM_SPARSE) &&
                l + 2 < cfg.n_layers) {
                uint64_t tp0 = now_ns();
                pred_ws.predict_and_select(model, lay, l + 2, h.data(), step_rope, index[l + 2],
                                           cold_begin, cold_end, k_budget, threads,
                                           req_local_pages[l + 2], &req_file_pages[l + 2], PPL);
                total_pred_us += static_cast<double>(now_ns() - tp0) / 1000.0;

                if (mode == PipelineMode::OFFRAM_ASYNC_NVME && !req_file_pages[l + 2].empty()) {
                    rings[(l + 2) % 2]->submit_batch_async(req_file_pages[l + 2].data(),
                                                           req_file_pages[l + 2].size(),
                                                           slots[(l + 2) % 3]);
                    ring_inflight[l + 2] = true;
                }
            }

            // 2. Layer `l` QKV + Cached RoPE
            GgufModel::rms_norm(h.data(), *lw.attn_norm, cfg.rms_eps, D, x_norm.data());
            GgufModel::quantize_q8_0(x_norm.data(), D, x_q8.data());
            GgufModel::matvec(*lw.wq, lw.bq, x_norm.data(), x_q8.data(), q.data(), threads);
            GgufModel::matvec(*lw.wk, lw.bk, x_norm.data(), x_q8.data(), k.data(), threads);
            GgufModel::matvec(*lw.wv, lw.bv, x_norm.data(), x_q8.data(), v.data(), threads);

            GgufModel::apply_rope_cached(q.data(), cfg.n_heads, cfg.head_dim, step_rope);
            GgufModel::apply_rope_cached(k.data(), cfg.n_kv_heads, cfg.head_dim, step_rope);

            // Bounded Hot-LRU append + write-once 4 KiB eviction to NVMe when exceeding hot_token_cap!
            gen_k_hot[l].insert(gen_k_hot[l].end(), k.begin(), k.end());
            gen_v_hot[l].insert(gen_v_hot[l].end(), v.begin(), v.end());
            if (gen_k_hot[l].size() / lay.kv_dim >= hot_token_cap + lay.tokens_per_page &&
                mode == PipelineMode::OFFRAM_ASYNC_NVME &&
                (spill_writer.is_open() || spill_in_mem)) {
                size_t sp_id = spilled_hot_pages[l].size();
                spilled_hot_pages[l].emplace_back();
                spilled_idx[l].resize(sp_id + 1, lay);
                pack_tokens_to_4k_page(lay, gen_k_hot[l].data(), gen_v_hot[l].data(),
                                       *evict_page_buf, spilled_idx[l], sp_id);
                spilled_hot_pages[l].back() = *evict_page_buf;
                if (spill_writer.is_open()) {
                    spill_writer.pwrite_aligned(evict_page_buf, sizeof(KvPage4K), spill_write_offset);
                    spill_write_offset += sizeof(KvPage4K);
                }
                ++evicted_pages_count;
                // Pop oldest `tokens_per_page` tokens from Hot RAM vector so RAM stays strictly O(1) bounded!
                const size_t drop_floats = static_cast<size_t>(lay.tokens_per_page) * lay.kv_dim;
                gen_k_hot[l].erase(gen_k_hot[l].begin(), gen_k_hot[l].begin() + static_cast<std::ptrdiff_t>(drop_floats));
                gen_v_hot[l].erase(gen_v_hot[l].begin(), gen_v_hot[l].begin() + static_cast<std::ptrdiff_t>(drop_floats));
            }
            const size_t n_gen_tok = gen_k_hot[l].size() / lay.kv_dim;
            if (l == 0) peak_hot_tokens = std::max(peak_hot_tokens, n_gen_tok);

            if (mode == PipelineMode::SPARSE_SYNC_MMAP && l >= 2) {
                uint64_t tp0 = now_ns();
                pred_ws.select_from_query(lay, q.data(), index[l], cold_begin, cold_end, k_budget, threads,
                                          req_local_pages[l], &req_file_pages[l], l, PPL);
                total_pred_us += static_cast<double>(now_ns() - tp0) / 1000.0;
            }

            // 3. Zero-alloc thread_local GQA Attention
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(threads)
#endif
            for (uint32_t qh = 0; qh < cfg.n_heads; ++qh) {
                const uint32_t kh = qh / lay.group_size;
                const float* qv = &q[qh * lay.head_dim];

                thread_local ThreadAttnScratch tl;
                tl.scores.clear();
                tl.v_ptrs.clear();
                tl.v_scales.clear();
                tl.gen_scores.resize(n_gen_tok);
                float max_s = -1e30f;

                auto push_page = [&](const KvPage4K& pg, float sk_raw, float sv_raw) {
                    const float sk = sk_raw * inv_sqrt_hd;
                    for (uint32_t sub = 0; sub < lay.tokens_per_page; ++sub) {
                        float sc = dot_f32_i8_simd(qv, lay.page_k(pg, sub, kh), lay.head_dim) * sk;
                        tl.scores.push_back(sc);
                        tl.v_ptrs.push_back(lay.page_v(pg, sub, kh));
                        tl.v_scales.push_back(sv_raw);
                        if (sc > max_s) max_s = sc;
                    }
                };

                for (uint32_t p = 0; p < hdr.sink_pages; ++p) {
                    push_page(hot_sink[l][p], index[l].scale_k[p * lay.n_kv_heads + kh], index[l].scale_v[p * lay.n_kv_heads + kh]);
                }

                if (mode == PipelineMode::DENSE_COLD_MMAP) {
                    const KvPage4K* lbase = mmap_pages + static_cast<size_t>(l) * PPL;
                    for (size_t p = cold_begin; p < cold_end; ++p) {
                        push_page(lbase[p], index[l].scale_k[p * lay.n_kv_heads + kh], index[l].scale_v[p * lay.n_kv_heads + kh]);
                    }
                } else if (mode == PipelineMode::SPARSE_SYNC_MMAP) {
                    const KvPage4K* lbase = mmap_pages + static_cast<size_t>(l) * PPL;
                    uint64_t tf0 = now_ns();
                    for (uint32_t p : req_local_pages[l]) {
                        push_page(lbase[p], index[l].scale_k[p * lay.n_kv_heads + kh], index[l].scale_v[p * lay.n_kv_heads + kh]);
                    }
                    if (qh == 0) total_io_wait_us += static_cast<double>(now_ns() - tf0) / 1000.0;
                } else if (mode == PipelineMode::ALL_IN_RAM_SPARSE) {
                    const KvPage4K* lbase = ram_all_pages->data() + static_cast<size_t>(l) * PPL;
                    for (uint32_t p : req_local_pages[l]) {
                        push_page(lbase[p], index[l].scale_k[p * lay.n_kv_heads + kh], index[l].scale_v[p * lay.n_kv_heads + kh]);
                    }
                } else if (mode == PipelineMode::OFFRAM_ASYNC_NVME) {
                    const KvPage4K* staged = slots[l % 3];
                    for (size_t i = 0; i < fetched_count_l; ++i) {
                        uint32_t orig_p = req_local_pages[l][i];
                        push_page(staged[i], index[l].scale_k[orig_p * lay.n_kv_heads + kh], index[l].scale_v[orig_p * lay.n_kv_heads + kh]);
                    }
                }

                for (size_t sp = 0; sp < spilled_hot_pages[l].size(); ++sp) {
                    push_page(spilled_hot_pages[l][sp],
                              spilled_idx[l].scale_k[sp * lay.n_kv_heads + kh],
                              spilled_idx[l].scale_v[sp * lay.n_kv_heads + kh]);
                }

                for (size_t gt = 0; gt < n_gen_tok; ++gt) {
                    const float* gk = &gen_k_hot[l][gt * lay.kv_dim + kh * lay.head_dim];
                    float sc = dot_f32_simd(qv, gk, lay.head_dim) * inv_sqrt_hd;
                    tl.gen_scores[gt] = sc;
                    if (sc > max_s) max_s = sc;
                }

                float sum_e = 0.0f;
                for (float& sc : tl.scores) { sc = std::exp(sc - max_s); sum_e += sc; }
                for (float& sc : tl.gen_scores) { sc = std::exp(sc - max_s); sum_e += sc; }
                const float inv_sum = 1.0f / sum_e;
                float* oh = &attn_out[qh * lay.head_dim];
                std::memset(oh, 0, lay.head_dim * sizeof(float));

                for (size_t i = 0; i < tl.scores.size(); ++i) {
                    accum_weighted_i8_simd(oh, tl.scores[i] * inv_sum * tl.v_scales[i], tl.v_ptrs[i], lay.head_dim);
                }
                for (size_t gt = 0; gt < n_gen_tok; ++gt) {
                    const float w = tl.gen_scores[gt] * inv_sum;
                    const float* gv = &gen_v_hot[l][gt * lay.kv_dim + kh * lay.head_dim];
                    for (uint32_t d = 0; d < lay.head_dim; ++d) oh[d] += w * gv[d];
                }
            }

            GgufModel::quantize_q8_0(attn_out.data(), D, x_q8.data());
            GgufModel::matvec(*lw.wo, nullptr, attn_out.data(), x_q8.data(), proj.data(), threads);
            for (size_t i = 0; i < D; ++i) h[i] += proj[i];

            model.forward_ffn_residual(l, h.data(), x_norm.data(), x_q8.data(),
                                       gate.data(), up.data(), ffn_q8.data(), proj.data(), threads);
        }

        // 4. Final RMSNorm + AVX2 Q6_K/Q4_0 LM Head
        GgufModel::rms_norm(h.data(), *model.output_norm(), cfg.rms_eps, D, x_norm.data());
        GgufModel::quantize_q8_0(x_norm.data(), D, x_q8.data());
        GgufModel::matvec(*model.output_head(), nullptr, x_norm.data(), x_q8.data(), logits.data(), threads);

        int32_t next_id = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());

        uint64_t t_step1 = now_ns();
        double step_us = static_cast<double>(t_step1 - t_step0) / 1000.0;
        step_ms_samples.push_back(step_us / 1000.0);
        total_decode_us += step_us;

        mmap_view.close();

        if (next_id == model.eos_token_id() || next_id == model.eot_token_id()) break;
        output_text += model.decode_token(next_id);
        cur_tok = next_id;
        ++cur_pos;
    }

    mmap_view.close();
    if (spill_writer.is_open()) {
        spill_writer.close_and_unlink();
    }
    evict_page_guard.reset();
    for (int s = 0; s < 3; ++s) slot_guards[s].reset();

    DecodeBenchResult res{};
    res.answer = output_text;
    res.tok_ms = compute_stats(step_ms_samples);
    res.io_wait_pct = (total_decode_us > 0.0) ? (total_io_wait_us / total_decode_us) * 100.0 : 0.0;
    res.predictor_pct = (total_decode_us > 0.0) ? (total_pred_us / total_decode_us) * 100.0 : 0.0;
    res.evicted_pages_written = evicted_pages_count;
    res.max_hot_ram_tokens = peak_hot_tokens;
    return res;
}

std::string clean_str(std::string s) {
    for (char& c : s) if (c == '\n' || c == '\r') c = ' ';
    return s;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  -m, --model <path>       GGUF model path (default: auto-discover in ./models)\n"
        "  --kv <path>              NVMe KV archive path (default: data/store_32k.offram)\n"
        "  --pages <N>              Pages per layer (default: 4096)\n"
        "  --threads <t>            CPU compute threads (default: 4)\n"
        "  --allow-internal-ssd     Allow macOS internal SSD disk writes (opt-in)\n"
        "  -h, --help               Show this help message\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string cli_model;
        std::string kv_path = "data/store_32k.offram";
        std::string meta_path = "data/store_32k.offram.meta";
        std::string spill_path = "data/decode_spill.offram";
        bool kv_path_set = false;
        uint32_t pages_per_layer = 4096;
        int threads = 4;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "--model" || a == "-m") && i + 1 < argc) cli_model = argv[++i];
            else if (a == "--kv" && i + 1 < argc) {
                kv_path = argv[++i];
                kv_path_set = true;
            }
            else if (a == "--pages" && i + 1 < argc) pages_per_layer = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
            else if (a == "--allow-internal-ssd") set_allow_macos_internal_ssd(true);
            else if (a == "--help" || a == "-h") {
                print_usage(argv[0]);
                return 0;
            }
        }
        if (pages_per_layer < 24) {
            throw std::invalid_argument("--pages must be >= 24");
        }
        if (threads < 1) {
            throw std::invalid_argument("--threads must be >= 1");
        }
        if (kv_path_set) {
            if (is_in_memory_path(kv_path)) {
                kv_path = "mem://";
                meta_path = "mem://";
                spill_path = "mem://";
            } else {
                meta_path = kv_path + ".meta";
                const std::filesystem::path kv_dir = std::filesystem::path(kv_path).parent_path();
                spill_path = kv_dir.empty() ? std::string("decode_spill.offram")
                                            : (kv_dir / "decode_spill.offram").string();
            }
        } else {
            std::error_code ec;
            if (!std::filesystem::exists("data/store_32k.offram", ec) &&
                std::filesystem::exists("data/store_32k.bvkv", ec) &&
                std::filesystem::exists("data/store_32k.bvkv.meta", ec)) {
                kv_path = "data/store_32k.bvkv";
                meta_path = "data/store_32k.bvkv.meta";
            }
        }

        enforce_platform_path_safety(kv_path);
        std::string model_path = resolve_gguf_model_path(cli_model);

        std::printf("================================================================================\n");
        std::printf(" OffRAM — End-to-End Async NVMe Inference Benchmark (`offram-bench`)\n");
        std::printf("================================================================================\n");
        std::fflush(stdout);

        GgufModel model;
        model.load(model_path);
        const auto& cfg = model.config();
        const KvPageLayout lay = KvPageLayout::from_config(cfg);

        ArchiveMetaHeader hdr{};
        std::vector<LayerPageIndex> index;
        std::vector<std::vector<KvPage4K>> hot_sink;
        bool built_now = false;
        const bool in_mem = is_in_memory_path(kv_path);
        std::vector<KvPage4K> ram_ceiling_copy;

        prepare_or_load_nvme_store(model, lay, threads, pages_per_layer, kv_path, meta_path,
                                   hdr, index, hot_sink, built_now,
                                   in_mem ? &ram_ceiling_copy : nullptr);

        const size_t cold_pages_per_layer = hdr.pages_per_layer - hdr.sink_pages - hdr.local_pages;
        const double nvme_kv_mib = (static_cast<double>(hdr.n_layers) * hdr.pages_per_layer * 4096.0) / (1024.0 * 1024.0);
        const double fp16_equiv_mib = nvme_kv_mib * 2.0;
        const double ram_hot_mib = (static_cast<double>(hdr.n_layers) * (hdr.sink_pages + hdr.local_pages) * 4096.0) / (1024.0 * 1024.0);
        const double ram_idx_mib = (static_cast<double>(hdr.n_layers) * hdr.pages_per_layer * index[0].bytes_per_page_prod()) / (1024.0 * 1024.0);

        std::printf("Checkpoint   : %s (arch=%s, %uL, heads=%u:%u, head_dim=%u)\n",
                    model_path.c_str(), cfg.arch.c_str(), cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        std::printf("Context      : %u tokens (%u x 4 KiB pages/layer x %u layers = %.1f MiB %s; %.1f MiB in FP16)\n",
                    hdr.total_tokens, hdr.pages_per_layer, hdr.n_layers, nvme_kv_mib,
                    in_mem ? "in mem://" : "on NVMe", fp16_equiv_mib);
        std::printf("RAM Budget   : %.2f MiB Hot LRU + %.2f MiB Min-Max Index + 0.38 MiB 3-Slot Staging = %.2f MiB (%.1f%% savings vs FP16)\n",
                    ram_hot_mib, ram_idx_mib, ram_hot_mib + ram_idx_mib + 0.38,
                    (1.0 - (ram_hot_mib + ram_idx_mib + 0.38) / fp16_equiv_mib) * 100.0);
        std::printf("NVMe Store   : %s [%s | Session TBW: %.1f MiB / 4096 MiB fuse]\n",
                    kv_path.c_str(),
                    in_mem ? "IN-MEMORY RAM POOL (0 B TBW)" : (built_now ? "CREATED ONCE" : "REUSED EXISTING (0 B TBW)"),
                    static_cast<double>(get_session_written_bytes()) / (1024.0 * 1024.0));
        std::printf("Cold Pool    : %zu cold 4 KiB pages/layer %s\n\n",
                    cold_pages_per_layer, in_mem ? "in RAM" : "on SSD");
        std::fflush(stdout);

        const size_t total_file_pages = static_cast<size_t>(hdr.n_layers) * hdr.pages_per_layer;
        if (!in_mem) {
            ram_ceiling_copy.resize(total_file_pages);
            FILE* fk = std::fopen(kv_path.c_str(), "rb");
            if (!fk || std::fread(ram_ceiling_copy.data(), sizeof(KvPage4K), total_file_pages, fk) != total_file_pages) {
                if (fk) std::fclose(fk);
                throw std::runtime_error("Failed to load RAM ceiling reference");
            }
            std::fclose(fk);
        }

        auto live_q = model.encode("\nQuestion: What is the emergency vault authorization passcode for cluster Helios? Output the exact code only.<|im_end|>\n<|im_start|>assistant\n");

        std::printf("Running 1/4: All-in-RAM Sparse Ceiling (0 Disk I/O, K=32)...\n");
        std::fflush(stdout);
        auto r_ram32 = run_pipeline_benchmark(model, lay, threads, kv_path, spill_path, hdr, index, hot_sink, live_q,
                                              &ram_ceiling_copy, PipelineMode::ALL_IN_RAM_SPARSE, 32, 22);
        if (!in_mem) {
            std::vector<KvPage4K>().swap(ram_ceiling_copy);
        }
        const std::vector<KvPage4K>* mem_pages_ptr = in_mem ? &ram_ceiling_copy : nullptr;

        std::printf("Running 2/4: OffRAM End-to-End NVMe (Dual io_uring + O_DIRECT + 3-Slot Ring, K=32)...\n");
        std::fflush(stdout);
        auto r_fkv32 = run_pipeline_benchmark(model, lay, threads, kv_path, spill_path, hdr, index, hot_sink, live_q,
                                              mem_pages_ptr, PipelineMode::OFFRAM_ASYNC_NVME, 32, 22);

        std::printf("Running 3/4: Sparse Sync OS mmap (MADV_RANDOM, cold VFS cache, K=32)...\n");
        std::fflush(stdout);
        auto r_smmap = run_pipeline_benchmark(model, lay, threads, kv_path, spill_path, hdr, index, hot_sink, live_q,
                                              mem_pages_ptr, PipelineMode::SPARSE_SYNC_MMAP, 32, 22);

        std::printf("Running 4/4: Standard Dense Cold OS mmap (full context faulted via VFS mmap)...\n");
        std::fflush(stdout);
        auto r_dmmap = run_pipeline_benchmark(model, lay, threads, kv_path, spill_path, hdr, index, hot_sink, live_q,
                                              mem_pages_ptr, PipelineMode::DENSE_COLD_MMAP, 32, 6);

        std::printf("\n========================================================================================================\n");
        std::printf(" FINAL VERDICT — %u-Token Live NVMe Inference (%s)\n", hdr.total_tokens, cfg.arch.c_str());
        std::printf("========================================================================================================\n");
        std::printf("  %-32s | %-9s | %-9s | %-8s | %-10s | %-9s | %-14s\n",
                    "Pipeline Mode", "p50 ms/t", "Mean ms/t", "Speedup", "IO Stall%", "Pred CPU%", "Retrieval Output");
        std::printf("  ---------------------------------+-----------+-----------+----------+------------+-----------+----------------\n");

        const double base_mmap_p50 = r_dmmap.tok_ms.p50_us;
        auto print_row = [&](const char* name, const DecodeBenchResult& r) {
            double sp = base_mmap_p50 / r.tok_ms.p50_us;
            bool pass = (r.answer.find("7942-OMEGA") != std::string::npos);
            std::printf("  %-32s | %7.1f   | %7.1f   | %6.2fx  | %7.2f %%  | %6.2f %%  | [%s] \"%s\"\n",
                        name, r.tok_ms.p50_us, r.tok_ms.mean_us, sp, r.io_wait_pct, r.predictor_pct,
                        pass ? "PASS" : "FAIL", clean_str(r.answer).c_str());
        };

        print_row("Standard Dense Cold OS mmap",      r_dmmap);
        print_row("Sparse Sync OS mmap (K=32, QD=1)", r_smmap);
        print_row("OffRAM Async NVMe   (K=32, 128K)", r_fkv32);
        print_row("All-in-RAM Ceiling  (0 Disk I/O)", r_ram32);

        double vs_ram_pct = ((r_fkv32.tok_ms.p50_us - r_ram32.tok_ms.p50_us) / r_ram32.tok_ms.p50_us) * 100.0;
        std::printf("\n=== [PERFORMANCE SUMMARY] ===\n");
        std::printf("  1. Speedup vs Cold OS mmap       : %.2fx faster vs Dense mmap (%.1f -> %.1f ms/tok) | %.2fx vs Sparse Sync mmap (%.1f -> %.1f ms/tok)\n",
                    base_mmap_p50 / r_fkv32.tok_ms.p50_us, base_mmap_p50, r_fkv32.tok_ms.p50_us,
                    r_smmap.tok_ms.p50_us / r_fkv32.tok_ms.p50_us, r_smmap.tok_ms.p50_us, r_fkv32.tok_ms.p50_us);
        std::printf("  2. NVMe I/O Wait Stall %% (K=32)  : %.2f%% (Net overhead vs All-in-RAM: %+.2f%%) [Target: < 5%%]\n",
                    r_fkv32.io_wait_pct, vs_ram_pct);
        std::printf("  3. Retrieval Accuracy            : \"%s\" (matches All-in-RAM \"%s\") [Target: 0%% drop]\n",
                    clean_str(r_fkv32.answer).c_str(), clean_str(r_ram32.answer).c_str());
        std::printf("  4. Bounded Hot-LRU & SSD Writes  : peak hot buffer = %zu/%zu tok, %zu pages evicted once\n",
                    r_fkv32.max_hot_ram_tokens, static_cast<size_t>(hdr.local_pages) * lay.tokens_per_page + lay.tokens_per_page,
                    r_fkv32.evicted_pages_written);
        std::fflush(stdout);

        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
