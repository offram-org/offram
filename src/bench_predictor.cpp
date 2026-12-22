#include "gguf_model.hpp"
#include "io_backend.hpp"
#include "kv_page.hpp"
#include "offram_parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace offram;

enum class EvalMode {
    FULL_FP32,
    FULL_4K_INT8,
    HOT_ONLY_NO_SSD,
    NAIVE_LOOKAHEAD_2L,
    OFFRAM_LOOKAHEAD_2L,
    ORACLE_0L,
};

struct RecallStats {
    double mass_recall_sum = 0.0;
    double topk_overlap_sum = 0.0;
    double predictor_us_sum = 0.0;
    size_t predictor_calls = 0;
    size_t count = 0;

    double avg_mass_recall_pct() const { return count ? (mass_recall_sum / count) * 100.0 : 0.0; }
    double avg_overlap_pct() const { return count ? (topk_overlap_sum / count) * 100.0 : 0.0; }
    double avg_predictor_us() const { return predictor_calls ? (predictor_us_sum / predictor_calls) : 0.0; }
};

struct LayerKvStore {
    std::vector<float> k_fp32;
    std::vector<float> v_fp32;
    std::vector<KvPage4K> pages;
    LayerPageIndex index;
};

void select_naive_centroid(const KvPageLayout& lay, const float* q_raw,
                           const LayerPageIndex& idx, size_t cold_begin, size_t cold_end,
                           size_t k_budget, std::vector<uint32_t>& out_pages) {
    out_pages.clear();
    if (cold_end <= cold_begin || k_budget == 0) return;
    const size_t n_cold = cold_end - cold_begin;
    std::vector<std::pair<float, uint32_t>> scores(n_cold);
    for (size_t i = 0; i < n_cold; ++i) {
        uint32_t p = static_cast<uint32_t>(cold_begin + i);
        float total = 0.0f;
        for (uint32_t qh = 0; qh < lay.n_heads; ++qh) {
            uint32_t kh = qh / lay.group_size;
            const float* qv = q_raw + qh * lay.head_dim;
            const int8_t* km = &idx.k_mean[static_cast<size_t>(p) * lay.kv_dim + kh * lay.head_dim];
            float sk = idx.scale_k[static_cast<size_t>(p) * lay.n_kv_heads + kh];
            total += dot_f32_i8_simd(qv, km, lay.head_dim) * sk;
        }
        scores[i] = {total, p};
    }
    size_t keep = std::min(k_budget, n_cold);
    std::nth_element(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(keep), scores.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    out_pages.reserve(keep);
    for (size_t i = 0; i < keep; ++i) out_pages.push_back(scores[i].second);
}

class LookaheadPredictorRunner {
public:
    LookaheadPredictorRunner(const GgufModel& m, int threads)
        : m_(m), cfg_(m.config()), lay_(KvPageLayout::from_config(m.config())), threads_(threads) {
        kv_.resize(cfg_.n_layers);
    }

    const KvPageLayout& layout() const { return lay_; }

    void prefill_range(const std::vector<int32_t>& tokens, size_t start_pos, bool freeze_as_base) {
        const size_t B_TOTAL = tokens.size();
        const size_t END_POS = start_pos + B_TOTAL;
        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            kv_[l].k_fp32.resize(END_POS * lay_.kv_dim);
            kv_[l].v_fp32.resize(END_POS * lay_.kv_dim);
        }

        const size_t D = cfg_.d_model;
        const size_t FFN = cfg_.ffn_dim;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

        std::vector<float> X(B_TOTAL * D);
        for (size_t t = 0; t < B_TOTAL; ++t) {
            GgufModel::dequantize_row(*m_.token_embd(), static_cast<size_t>(tokens[t]), &X[t * D]);
        }

        constexpr size_t CHUNK = 64;
        std::vector<float> X_norm(CHUNK * D), Q_buf(CHUNK * D);
        std::vector<float> K_buf(CHUNK * lay_.kv_dim), V_buf(CHUNK * lay_.kv_dim);
        std::vector<float> attn_out(CHUNK * D), proj_out(CHUNK * D);
        std::vector<float> gate_buf(CHUNK * FFN), up_buf(CHUNK * FFN);
        std::vector<BlockQ8_0> X_q8(CHUNK * (D / 32)), attn_q8(CHUNK * (D / 32)), ffn_q8(CHUNK * (FFN / 32));

        std::vector<RopeCache> ropes(B_TOTAL);
        for (size_t t = 0; t < B_TOTAL; ++t) {
            ropes[t] = GgufModel::make_rope_cache(cfg_.head_dim, static_cast<uint32_t>(start_pos + t),
                                                  cfg_.rope_theta, cfg_.rope_neox);
        }

        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = m_.layer(l);
            for (size_t base = 0; base < B_TOTAL; base += CHUNK) {
                const size_t B = std::min(CHUNK, B_TOTAL - base);
                for (size_t b = 0; b < B; ++b) {
                    GgufModel::rms_norm(&X[(base + b) * D], *lw.attn_norm, cfg_.rms_eps, D, &X_norm[b * D]);
                    GgufModel::quantize_q8_0(&X_norm[b * D], D, &X_q8[b * (D / 32)]);
                }
                GgufModel::matbatch(*lw.wq, lw.bq, X_norm.data(), X_q8.data(), B, Q_buf.data(), threads_);
                GgufModel::matbatch(*lw.wk, lw.bk, X_norm.data(), X_q8.data(), B, K_buf.data(), threads_);
                GgufModel::matbatch(*lw.wv, lw.bv, X_norm.data(), X_q8.data(), B, V_buf.data(), threads_);

                for (size_t b = 0; b < B; ++b) {
                    const size_t pos = start_pos + base + b;
                    GgufModel::apply_rope_cached(&Q_buf[b * D], cfg_.n_heads, cfg_.head_dim, ropes[base + b]);
                    GgufModel::apply_rope_cached(&K_buf[b * lay_.kv_dim], cfg_.n_kv_heads, cfg_.head_dim, ropes[base + b]);
                    std::memcpy(&kv_[l].k_fp32[pos * lay_.kv_dim], &K_buf[b * lay_.kv_dim], lay_.kv_dim * sizeof(float));
                    std::memcpy(&kv_[l].v_fp32[pos * lay_.kv_dim], &V_buf[b * lay_.kv_dim], lay_.kv_dim * sizeof(float));
                }

                parallel_for_chunks(B, threads_, [&](size_t /*tid*/, size_t b_beg, size_t b_end) {
                    thread_local std::vector<float> scores;
                    for (size_t b = b_beg; b < b_end; ++b) {
                        const size_t pos = start_pos + base + b;
                        float* out_vec = &attn_out[b * D];
                        scores.resize(pos + 1);
                        for (uint32_t qh = 0; qh < cfg_.n_heads; ++qh) {
                            const uint32_t kh = qh / lay_.group_size;
                            const float* qv = &Q_buf[b * D + qh * lay_.head_dim];
                            float max_s = -1e30f;
                            for (size_t t = 0; t <= pos; ++t) {
                                const float* kv = &kv_[l].k_fp32[t * lay_.kv_dim + kh * lay_.head_dim];
                                float s = dot_f32_simd(qv, kv, lay_.head_dim) * inv_sqrt_hd;
                                scores[t] = s;
                                if (s > max_s) max_s = s;
                            }
                            float sum_e = 0.0f;
                            for (size_t t = 0; t <= pos; ++t) {
                                scores[t] = std::exp(scores[t] - max_s);
                                sum_e += scores[t];
                            }
                            const float inv_sum = 1.0f / sum_e;
                            float* oh = out_vec + qh * lay_.head_dim;
                            std::memset(oh, 0, lay_.head_dim * sizeof(float));
                            for (size_t t = 0; t <= pos; ++t) {
                                const float w = scores[t] * inv_sum;
                                const float* vv = &kv_[l].v_fp32[t * lay_.kv_dim + kh * lay_.head_dim];
                                for (uint32_t d = 0; d < lay_.head_dim; ++d) oh[d] += w * vv[d];
                            }
                        }
                    }
                });

                for (size_t b = 0; b < B; ++b) GgufModel::quantize_q8_0(&attn_out[b * D], D, &attn_q8[b * (D / 32)]);
                GgufModel::matbatch(*lw.wo, nullptr, attn_out.data(), attn_q8.data(), B, proj_out.data(), threads_);
                for (size_t b = 0; b < B; ++b) {
                    for (size_t i = 0; i < D; ++i) X[(base + b) * D + i] += proj_out[b * D + i];
                    GgufModel::rms_norm(&X[(base + b) * D], *lw.ffn_norm, cfg_.rms_eps, D, &X_norm[b * D]);
                    GgufModel::quantize_q8_0(&X_norm[b * D], D, &X_q8[b * (D / 32)]);
                }
                GgufModel::matbatch(*lw.w_gate, nullptr, X_norm.data(), X_q8.data(), B, gate_buf.data(), threads_);
                GgufModel::matbatch(*lw.w_up, nullptr, X_norm.data(), X_q8.data(), B, up_buf.data(), threads_);
                for (size_t b = 0; b < B; ++b) {
                    float* gb = &gate_buf[b * FFN];
                    const float* ub = &up_buf[b * FFN];
                    for (size_t i = 0; i < FFN; ++i) {
                        const float g = gb[i];
                        gb[i] = (g / (1.0f + std::exp(-g))) * ub[i];
                    }
                    GgufModel::quantize_q8_0(gb, FFN, &ffn_q8[b * (FFN / 32)]);
                }
                GgufModel::matbatch(*lw.w_down, nullptr, gate_buf.data(), ffn_q8.data(), B, proj_out.data(), threads_);
                for (size_t b = 0; b < B; ++b) {
                    for (size_t i = 0; i < D; ++i) X[(base + b) * D + i] += proj_out[b * D + i];
                }
            }

            const size_t n_pages = END_POS / lay_.tokens_per_page;
            kv_[l].pages.resize(n_pages);
            kv_[l].index.resize(n_pages, lay_, true);
            for (size_t p = 0; p < n_pages; ++p) {
                pack_tokens_to_4k_page(lay_,
                                       &kv_[l].k_fp32[p * lay_.tokens_per_page * lay_.kv_dim],
                                       &kv_[l].v_fp32[p * lay_.tokens_per_page * lay_.kv_dim],
                                       kv_[l].pages[p], kv_[l].index, p);
            }
        }

        prefill_len_ = END_POS;
        if (freeze_as_base) base_corpus_len_ = END_POS;
    }

    size_t base_corpus_len() const { return base_corpus_len_; }
    size_t prefill_len() const { return prefill_len_; }

    void reset_to_prefill() {
        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            kv_[l].k_fp32.resize(prefill_len_ * lay_.kv_dim);
            kv_[l].v_fp32.resize(prefill_len_ * lay_.kv_dim);
        }
    }

    std::vector<float> decode_step(int32_t token_id, uint32_t pos, EvalMode mode,
                                   size_t k_budget, size_t sink_pages, size_t local_pages,
                                   RecallStats* recall_out) {
        const size_t D = cfg_.d_model;
        const size_t FFN = cfg_.ffn_dim;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
        const RopeCache rope = GgufModel::make_rope_cache(cfg_.head_dim, pos, cfg_.rope_theta, cfg_.rope_neox);

        std::vector<float> h(D);
        GgufModel::dequantize_row(*m_.token_embd(), static_cast<size_t>(token_id), h.data());

        std::vector<std::vector<uint32_t>> scheduled_pages(cfg_.n_layers);
        const size_t total_pages = prefill_len_ / lay_.tokens_per_page;
        const size_t cold_begin = std::min(sink_pages, total_pages);
        const size_t cold_end = (total_pages > local_pages) ? std::max(cold_begin, total_pages - local_pages) : cold_begin;

        std::vector<float> x_norm(D), q(D), k(lay_.kv_dim), v(lay_.kv_dim), attn_out(D), proj(D);
        std::vector<BlockQ8_0> x_q8(D / 32);
        std::vector<float> gate(FFN), up(FFN);
        std::vector<BlockQ8_0> ffn_q8(FFN / 32);

        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = m_.layer(l);

            if (mode == EvalMode::OFFRAM_LOOKAHEAD_2L && l + 2 < cfg_.n_layers && cold_end > cold_begin) {
                uint64_t t_p0 = now_ns();
                pred_ws_.predict_and_select(m_, lay_, l + 2, h.data(), rope, kv_[l + 2].index,
                                            cold_begin, cold_end, k_budget, threads_, scheduled_pages[l + 2]);
                uint64_t t_p1 = now_ns();
                if (recall_out) {
                    recall_out->predictor_us_sum += static_cast<double>(t_p1 - t_p0) / 1000.0;
                    recall_out->predictor_calls += 1;
                }
            }

            GgufModel::rms_norm(h.data(), *lw.attn_norm, cfg_.rms_eps, D, x_norm.data());
            GgufModel::quantize_q8_0(x_norm.data(), D, x_q8.data());
            GgufModel::matvec(*lw.wq, lw.bq, x_norm.data(), x_q8.data(), q.data(), threads_);
            GgufModel::matvec(*lw.wk, lw.bk, x_norm.data(), x_q8.data(), k.data(), threads_);
            GgufModel::matvec(*lw.wv, lw.bv, x_norm.data(), x_q8.data(), v.data(), threads_);

            GgufModel::apply_rope_cached(q.data(), cfg_.n_heads, cfg_.head_dim, rope);
            GgufModel::apply_rope_cached(k.data(), cfg_.n_kv_heads, cfg_.head_dim, rope);

            if (mode == EvalMode::NAIVE_LOOKAHEAD_2L && l + 2 < cfg_.n_layers && cold_end > cold_begin) {
                select_naive_centroid(lay_, q.data(), kv_[l + 2].index, cold_begin, cold_end, k_budget, scheduled_pages[l + 2]);
            }
            if (mode == EvalMode::ORACLE_0L && l >= 2 && cold_end > cold_begin) {
                pred_ws_.select_from_query(lay_, q.data(), kv_[l].index, cold_begin, cold_end, k_budget, threads_, scheduled_pages[l]);
            }

            if (kv_[l].k_fp32.size() < (pos + 1) * lay_.kv_dim) {
                kv_[l].k_fp32.resize((pos + 1) * lay_.kv_dim);
                kv_[l].v_fp32.resize((pos + 1) * lay_.kv_dim);
            }
            std::memcpy(&kv_[l].k_fp32[pos * lay_.kv_dim], k.data(), lay_.kv_dim * sizeof(float));
            std::memcpy(&kv_[l].v_fp32[pos * lay_.kv_dim], v.data(), lay_.kv_dim * sizeof(float));

            std::vector<uint8_t> page_active(total_pages, 1);
            if ((mode == EvalMode::HOT_ONLY_NO_SSD || mode == EvalMode::NAIVE_LOOKAHEAD_2L ||
                 mode == EvalMode::OFFRAM_LOOKAHEAD_2L || mode == EvalMode::ORACLE_0L) &&
                l >= 2 && cold_end > cold_begin) {
                for (size_t p = cold_begin; p < cold_end; ++p) page_active[p] = 0;
                if (mode != EvalMode::HOT_ONLY_NO_SSD) {
                    for (uint32_t p : scheduled_pages[l]) {
                        if (p < total_pages) page_active[p] = 1;
                    }
                }
            }

            if (recall_out && l >= 2 && cold_end > cold_begin && mode != EvalMode::FULL_FP32 && mode != EvalMode::FULL_4K_INT8) {
                double layer_mass_recall = 0.0;
                std::vector<double> cold_page_mass(cold_end - cold_begin, 0.0);

                for (uint32_t qh = 0; qh < cfg_.n_heads; ++qh) {
                    const uint32_t kh = qh / lay_.group_size;
                    const float* qv = &q[qh * lay_.head_dim];
                    thread_local std::vector<float> full_s;
                    full_s.resize(pos + 1);
                    float max_s = -1e30f;
                    for (size_t t = 0; t <= pos; ++t) {
                        const float* kf = &kv_[l].k_fp32[t * lay_.kv_dim + kh * lay_.head_dim];
                        full_s[t] = dot_f32_simd(qv, kf, lay_.head_dim) * inv_sqrt_hd;
                        if (full_s[t] > max_s) max_s = full_s[t];
                    }
                    double sum_all = 0.0, sum_kept = 0.0;
                    for (size_t t = 0; t <= pos; ++t) {
                        double w = std::exp(static_cast<double>(full_s[t] - max_s));
                        sum_all += w;
                        size_t pg = t / lay_.tokens_per_page;
                        if (pg >= total_pages || page_active[pg] != 0) sum_kept += w;
                        if (pg >= cold_begin && pg < cold_end) cold_page_mass[pg - cold_begin] += w;
                    }
                    layer_mass_recall += (sum_kept / sum_all);
                }
                recall_out->mass_recall_sum += (layer_mass_recall / cfg_.n_heads);

                size_t eff_k = std::min(k_budget, cold_end - cold_begin);
                if (eff_k > 0) {
                    std::vector<std::pair<double, size_t>> true_rank(cold_end - cold_begin);
                    for (size_t i = 0; i < cold_end - cold_begin; ++i) true_rank[i] = {cold_page_mass[i], cold_begin + i};
                    std::nth_element(true_rank.begin(), true_rank.begin() + static_cast<std::ptrdiff_t>(eff_k), true_rank.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    size_t hits = 0;
                    for (size_t i = 0; i < eff_k; ++i) {
                        if (page_active[true_rank[i].second]) ++hits;
                    }
                    recall_out->topk_overlap_sum += static_cast<double>(hits) / static_cast<double>(eff_k);
                }
                recall_out->count += 1;
            }

            const bool use_4k_int8 = (mode != EvalMode::FULL_FP32);
            parallel_for_chunks(cfg_.n_heads, threads_, [&](size_t /*tid*/, size_t qh_beg, size_t qh_end) {
              thread_local std::vector<float> scores;
              thread_local std::vector<uint32_t> tok_ids;
              for (size_t qh_i = qh_beg; qh_i < qh_end; ++qh_i) {
                const uint32_t qh = static_cast<uint32_t>(qh_i);
                const uint32_t kh = qh / lay_.group_size;
                const float* qv = &q[qh * lay_.head_dim];
                scores.clear();
                tok_ids.clear();
                scores.reserve(pos + 1);
                tok_ids.reserve(pos + 1);
                float max_s = -1e30f;

                for (size_t p = 0; p < total_pages; ++p) {
                    if (!page_active[p]) continue;
                    if (use_4k_int8) {
                        const KvPage4K& pg = kv_[l].pages[p];
                        const float sk = kv_[l].index.scale_k[p * lay_.n_kv_heads + kh] * inv_sqrt_hd;
                        for (uint32_t sub = 0; sub < lay_.tokens_per_page; ++sub) {
                            float s = dot_f32_i8_simd(qv, lay_.page_k(pg, sub, kh), lay_.head_dim) * sk;
                            scores.push_back(s);
                            tok_ids.push_back(static_cast<uint32_t>(p * lay_.tokens_per_page + sub));
                            if (s > max_s) max_s = s;
                        }
                    } else {
                        for (uint32_t sub = 0; sub < lay_.tokens_per_page; ++sub) {
                            size_t t = p * lay_.tokens_per_page + sub;
                            const float* kf = &kv_[l].k_fp32[t * lay_.kv_dim + kh * lay_.head_dim];
                            float s = dot_f32_simd(qv, kf, lay_.head_dim) * inv_sqrt_hd;
                            scores.push_back(s);
                            tok_ids.push_back(static_cast<uint32_t>(t));
                            if (s > max_s) max_s = s;
                        }
                    }
                }

                for (size_t t = total_pages * lay_.tokens_per_page; t <= pos; ++t) {
                    const float* kf = &kv_[l].k_fp32[t * lay_.kv_dim + kh * lay_.head_dim];
                    float s = dot_f32_simd(qv, kf, lay_.head_dim) * inv_sqrt_hd;
                    scores.push_back(s);
                    tok_ids.push_back(static_cast<uint32_t>(t));
                    if (s > max_s) max_s = s;
                }

                float sum_e = 0.0f;
                for (float& s : scores) {
                    s = std::exp(s - max_s);
                    sum_e += s;
                }
                const float inv_sum = 1.0f / sum_e;
                float* oh = &attn_out[qh * lay_.head_dim];
                std::memset(oh, 0, lay_.head_dim * sizeof(float));

                for (size_t idx = 0; idx < scores.size(); ++idx) {
                    const float w = scores[idx] * inv_sum;
                    const uint32_t t = tok_ids[idx];
                    const size_t pg_id = t / lay_.tokens_per_page;
                    if (use_4k_int8 && pg_id < total_pages) {
                        const uint32_t sub = t % lay_.tokens_per_page;
                        const float ws = w * kv_[l].index.scale_v[pg_id * lay_.n_kv_heads + kh];
                        accum_weighted_i8_simd(oh, ws, lay_.page_v(kv_[l].pages[pg_id], sub, kh), lay_.head_dim);
                    } else {
                        const float* vf = &kv_[l].v_fp32[t * lay_.kv_dim + kh * lay_.head_dim];
                        for (uint32_t d = 0; d < lay_.head_dim; ++d) oh[d] += w * vf[d];
                    }
                }
              }
            });

            GgufModel::quantize_q8_0(attn_out.data(), D, x_q8.data());
            GgufModel::matvec(*lw.wo, nullptr, attn_out.data(), x_q8.data(), proj.data(), threads_);
            for (size_t i = 0; i < D; ++i) h[i] += proj[i];

            m_.forward_ffn_residual(l, h.data(), x_norm.data(), x_q8.data(),
                                    gate.data(), up.data(), ffn_q8.data(), proj.data(), threads_);
        }

        GgufModel::rms_norm(h.data(), *m_.output_norm(), cfg_.rms_eps, D, x_norm.data());
        GgufModel::quantize_q8_0(x_norm.data(), D, x_q8.data());
        std::vector<float> logits(cfg_.vocab_size);
        GgufModel::matvec(*m_.output_head(), nullptr, x_norm.data(), x_q8.data(), logits.data(), threads_);
        return logits;
    }

    std::string generate_answer(int32_t last_prompt_tok, size_t max_new_tokens,
                                EvalMode mode, size_t k_budget,
                                size_t sink_pages, size_t local_pages,
                                RecallStats* recall_out) {
        reset_to_prefill();
        uint32_t cur_pos = static_cast<uint32_t>(prefill_len_);
        std::vector<float> logits = decode_step(last_prompt_tok, cur_pos++, mode, k_budget, sink_pages, local_pages, recall_out);

        std::string out;
        for (size_t step = 0; step < max_new_tokens; ++step) {
            int32_t next_id = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (next_id == m_.eos_token_id() || next_id == m_.eot_token_id()) break;
            out += m_.decode_token(next_id);
            if (step + 1 < max_new_tokens) {
                logits = decode_step(next_id, cur_pos++, mode, k_budget, sink_pages, local_pages, nullptr);
            }
        }
        return out;
    }

private:
    const GgufModel& m_;
    ModelConfig cfg_;
    KvPageLayout lay_;
    int threads_ = 4;
    size_t base_corpus_len_ = 0;
    size_t prefill_len_ = 0;
    std::vector<LayerKvStore> kv_;
    PredictorWorkspace pred_ws_;
};

std::string build_unified_haystack_prefix() {
    static const char* paragraphs[] = {
        "In distributed storage engines, write amplification arises when logical block updates trigger garbage collection across erase blocks in NAND flash arrays. Modern controllers maintain an SRAM-backed Flash Translation Layer table mapping logical block addresses to physical die, plane, block, and page coordinates.\n",
        "Compiler register allocation lowers SSA virtual registers onto finite architectural register files through graph coloring or linear scan intervals. When live ranges exceed physical registers, spill slots are allocated on the stack frame with reload instructions scheduled ahead of dependent arithmetic.\n",
        "Oceanic thermohaline circulation transports heat from equatorial surface waters toward polar latitudes, where evaporative cooling and sea-ice brine rejection increase salinity and density, driving deepwater formation in the North Atlantic and Southern Ocean basins.\n",
        "Byzantine fault-tolerant consensus protocols require at least 3f+1 replicas to guarantee safety and liveness under asynchronous network delays when up to f nodes exhibit arbitrary equivocation. Quorum intersection ensures any two committed certificates share at least one honest validator.\n",
        "High-frequency transformer power converters employ soft-switching resonant topologies such as LLC half-bridges to achieve zero-voltage switching across primary MOSFETs, minimizing switching losses at hundreds of kilohertz while shrinking magnetic core volume.\n",
        "During eukaryotic DNA replication, helicase unwinds the double helix at replication forks while DNA polymerase synthesizes the leading strand continuously in the 5-prime to 3-prime direction and assembles Okazaki fragments along the lagging template.\n",
        "TCP congestion control algorithms estimate bottleneck bandwidth and minimum round-trip propagation delay to pace packet transmissions near Kleinrock's optimal operating point without filling intermediate router buffers and inducing bufferbloat.\n",
        "Finite-element structural solvers discretize partial differential equations over tetrahedral meshes using piecewise polynomial basis functions, assembling sparse symmetric positive-definite stiffness matrices solved via preconditioned conjugate gradients.\n",
    };

    constexpr int TOTAL_BLOCKS = 32;
    std::string body = "<|im_start|>system\nYou are a precise technical assistant. Reply concisely with the exact requested value or code only.<|im_end|>\n<|im_start|>user\nReference Technical Log:\n";
    for (int i = 0; i < TOTAL_BLOCKS; ++i) {
        if (i == 4)  body += "\n[RECORD A]: The emergency vault authorization passcode for cluster Helios is 7942-OMEGA.\n\n";
        if (i == 7)  body += "\n[RECORD B]: Subsystem Alpha produces a base oscillator frequency of 310 Hz.\n\n";
        if (i == 15) body += "\n[RECORD C]: Project Borealis measured a critical superconducting transition at 138.4 Kelvin.\n\n";
        if (i == 23) body += "\n[RECORD D]: Subsystem Beta applies an exact frequency multiplier of 3 to Subsystem Alpha.\n\n";
        if (i == 26) body += "\n[RECORD E]: Chief engineer Lin assigned primary telemetry port 49182 to the Poseidon transponder.\n\n";
        body += "[Section " + std::to_string(100 + i) + "] ";
        body += paragraphs[i % 8];
    }
    return body;
}

std::string trim_newlines(std::string s) {
    for (char& c : s) if (c == '\n' || c == '\r') c = ' ';
    return s;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string cli_model;
        int threads = 4;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "--model" || a == "-m") && i + 1 < argc) cli_model = argv[++i];
            else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        }
        if (threads < 1) {
            throw std::invalid_argument("--threads must be >= 1");
        }

        std::string model_path = resolve_gguf_model_path(cli_model);

        std::printf("================================================================================\n");
        std::printf(" OffRAM — Two-Layer Bounding-Volume KV Predictor Benchmark (`offram-predict`)\n");
        std::printf("================================================================================\n");
        std::fflush(stdout);

        GgufModel model;
        uint64_t t0 = now_ns();
        model.load(model_path);
        double load_ms = static_cast<double>(now_ns() - t0) / 1e6;

        const auto& cfg = model.config();
        LookaheadPredictorRunner runner(model, threads);
        const auto& lay = runner.layout();
        LayerPageIndex sample_idx;
        sample_idx.resize(1, lay);

        std::printf("Checkpoint  : %s (arch=%s, loaded in %.1f ms)\n", model_path.c_str(), cfg.arch.c_str(), load_ms);
        std::printf("Dimensions  : %u layers, d_model=%u, heads=%u:%u GQA, head_dim=%u, vocab=%u\n",
                    cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab_size);
        std::printf("4 KiB Page  : %zu B (%u tokens/page x %u KV heads x %u dim x INT8 K,V)\n",
                    sizeof(KvPage4K), lay.tokens_per_page, lay.n_kv_heads, lay.head_dim);
        std::printf("RAM Index   : %zu B/page (%.1f%% of 4 KiB page -> %.1fx RAM savings)\n",
                    sample_idx.bytes_per_page_prod(),
                    (static_cast<double>(sample_idx.bytes_per_page_prod()) / 4096.0) * 100.0,
                    4096.0 / static_cast<double>(sample_idx.bytes_per_page_prod()));
        std::fflush(stdout);

        constexpr size_t SINK_PAGES = 4;
        constexpr size_t LOCAL_PAGES = 10;
        constexpr size_t K_BUDGET = 64;

        auto base_ids = model.encode(build_unified_haystack_prefix());
        std::printf("\nPrefilling unified cold corpus (%zu tokens = %zu x 4 KiB pages)...\n",
                    base_ids.size(), base_ids.size() / lay.tokens_per_page);
        std::fflush(stdout);

        uint64_t tp0 = now_ns();
        runner.prefill_range(base_ids, 0, true);
        std::printf("Prefilled in %.2f s.\n", static_cast<double>(now_ns() - tp0) / 1e9);
        std::fflush(stdout);

        struct QueryTask {
            const char* label;
            const char* question;
            const char* expected;
            size_t max_tok;
        };
        const std::vector<QueryTask> tasks = {
            {"NIAH Depth 12% (Early Cold)",
             "\nQuestion: What is the emergency vault authorization passcode for cluster Helios? Output the code only.<|im_end|>\n<|im_start|>assistant\n",
             "7942-OMEGA", 14},
            {"NIAH Depth 47% (Mid Cold)",
             "\nQuestion: At what temperature in Kelvin did Project Borealis measure the superconducting transition? Output only the number and unit.<|im_end|>\n<|im_start|>assistant\n",
             "138.4", 20},
            {"NIAH Depth 81% (Late Cold)",
             "\nQuestion: Which primary telemetry port number was assigned to the Poseidon transponder? Output only the port number.<|im_end|>\n<|im_start|>assistant\n",
             "49182", 14},
        };

        RecallStats agg_fk64{};

        for (const auto& qt : tasks) {
            auto q_ids = model.encode(qt.question);
            int32_t last_tok = q_ids.back();
            q_ids.pop_back();
            runner.prefill_range(q_ids, runner.base_corpus_len(), false);
            std::printf("\n  Task: %s\n", qt.label);
            auto run_one = [&](const char* tag, EvalMode m, size_t k, RecallStats* rs) {
                std::string ans = runner.generate_answer(last_tok, qt.max_tok, m, k, SINK_PAGES, LOCAL_PAGES, rs);
                bool ok = (ans.find(qt.expected) != std::string::npos);
                std::printf("    %-28s : [%s] \"%s\"\n", tag, ok ? "PASS" : "FAIL", trim_newlines(ans).c_str());
                std::fflush(stdout);
            };
            run_one("Full-FP32 (RAM ref)",        EvalMode::FULL_FP32,            K_BUDGET, nullptr);
            run_one("Full-4KiB-INT8 (0-amp fmt)", EvalMode::FULL_4K_INT8,         K_BUDGET, nullptr);
            run_one("Hot-RAM-Only (K=0, no SSD)", EvalMode::HOT_ONLY_NO_SSD,      0,        nullptr);
            run_one("Naive 2-Layer (raw Q_N)",    EvalMode::NAIVE_LOOKAHEAD_2L,   K_BUDGET, nullptr);
            run_one("OffRAM 2-Layer  (K=32)",     EvalMode::OFFRAM_LOOKAHEAD_2L, 32,       nullptr);
            run_one("OffRAM 2-Layer  (K=64)",     EvalMode::OFFRAM_LOOKAHEAD_2L, K_BUDGET, &agg_fk64);
            run_one("Oracle 0-Layer  (K=64)",     EvalMode::ORACLE_0L,            K_BUDGET, nullptr);
        }

        std::printf("\n  Predictor CPU Latency per Layer (page-outer SIMD, %d threads): %.1f us\n",
                    threads, agg_fk64.avg_predictor_us());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
