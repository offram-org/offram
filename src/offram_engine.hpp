#ifndef OFFRAM_ENGINE_HPP
#define OFFRAM_ENGINE_HPP

#include "offram_edition.hpp"
#include "gguf_model.hpp"
#include "kv_page.hpp"
#include "io_backend.hpp"
#include "offram_config.hpp"
#include "offram_models.hpp"
#include "metal_llm.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace offram {

struct EngineOptions {
    size_t ctx_tokens = 4096;
    size_t active_ram_tokens = 1024;
    size_t top_k_pages = 32;
    int threads = 4;
    bool in_memory = false;
    std::string ssd_dir;
    double max_ssd_gb = 0.0;
    double min_free_gb = 5.0;
#ifdef __APPLE__
    int n_gpu_layers = -1;
#else
    int n_gpu_layers = 0;
#endif
    size_t prefill_batch_size = 512;
};

namespace engine_detail {

inline int resolve_threads(int threads) {
    if (threads > 0) return threads;
    const unsigned hc = std::thread::hardware_concurrency();
    return static_cast<int>(hc > 0 ? hc : 1u);
}

inline unsigned long current_pid() {
#ifdef _WIN32
    return static_cast<unsigned long>(_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

inline size_t resolve_disk_slot_cap(const std::string& spill_path,
                                    uint32_t n_layers,
                                    double max_ssd_gb,
                                    double min_free_gb) {
    if (is_in_memory_path(spill_path)) return 0;
    const size_t bundle_bytes = static_cast<size_t>(n_layers) * sizeof(KvPage4K);
    const uint64_t quota_bytes = compute_effective_ssd_quota_bytes(
        std::filesystem::path(spill_path).parent_path(), max_ssd_gb, min_free_gb);
    const size_t slots = static_cast<size_t>(quota_bytes / bundle_bytes);
    if (slots == 0) {
        throw std::runtime_error(
            "Insufficient free disk space above min_free_gb reserve on target SSD volume for '" +
            spill_path + "'; run 'offram storage' to configure storage or pass --in-memory");
    }
    return slots;
}

inline void apply_repeat_penalty_and_clamp(float* logits,
                                           size_t vocab,
                                           const std::vector<int32_t>& recent_tokens,
                                           const SamplingParams& params) {
    if (!logits || vocab == 0) return;
    for (size_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) logits[i] = -1e30f;
    }
    const float repeat_penalty = (std::isfinite(params.repeat_penalty) && params.repeat_penalty > 0.0f)
                                     ? params.repeat_penalty
                                     : 1.0f;
    if (repeat_penalty != 1.0f && !recent_tokens.empty()) {
        std::array<int32_t, 64> window{};
        const size_t n_recent = std::min<size_t>(recent_tokens.size(), window.size());
        const size_t start = recent_tokens.size() - n_recent;
        for (size_t i = 0; i < n_recent; ++i) window[i] = recent_tokens[start + i];
        std::sort(window.begin(), window.begin() + static_cast<std::ptrdiff_t>(n_recent));
        const size_t n_unique = static_cast<size_t>(
            std::unique(window.begin(), window.begin() + static_cast<std::ptrdiff_t>(n_recent)) - window.begin());
        for (size_t i = 0; i < n_unique; ++i) {
            const int32_t tok = window[i];
            if (tok >= 0 && static_cast<size_t>(tok) < vocab) {
                float& lv = logits[static_cast<size_t>(tok)];
                if (lv > 0.0f) {
                    lv /= repeat_penalty;
                } else {
                    lv *= repeat_penalty;
                }
                if (!std::isfinite(lv)) {
                    lv = std::isnan(lv) ? -1e30f : ((lv > 0.0f) ? 1e30f : -1e30f);
                }
            }
        }
    }
}

inline void logits_to_probs(const float* logits,
                            size_t vocab,
                            const SamplingParams& params,
                            float* probs_out) {
    if (!logits || !probs_out || vocab == 0) return;
    std::fill(probs_out, probs_out + vocab, 0.0f);
    const float temperature = std::isfinite(params.temperature) ? params.temperature : 1.0f;
    float top_p = std::isfinite(params.top_p) ? params.top_p : 1.0f;
    if (top_p <= 0.0f) top_p = 1e-6f;
    else if (top_p > 1.0f) top_p = 1.0f;

    const float inv_temp = 1.0f / temperature;
    std::vector<std::pair<float, int32_t>> candidates;
    candidates.reserve(vocab);
    for (size_t i = 0; i < vocab; ++i) {
        float scaled = logits[i] * inv_temp;
        if (!std::isfinite(scaled)) {
            scaled = std::isnan(scaled) ? -1e30f : ((scaled > 0.0f) ? 1e30f : -1e30f);
        }
        candidates.emplace_back(scaled, static_cast<int32_t>(i));
    }

    const size_t k = (params.top_k > 0 && static_cast<size_t>(params.top_k) < candidates.size())
                         ? static_cast<size_t>(params.top_k)
                         : candidates.size();
    auto by_logit_desc = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first;
    };
    if (k < candidates.size()) {
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(k),
                          candidates.end(),
                          by_logit_desc);
        candidates.resize(k);
    } else if (top_p < 1.0f) {
        std::sort(candidates.begin(), candidates.end(), by_logit_desc);
    }

    float max_val = candidates[0].first;
    if (k == vocab && top_p >= 1.0f) {
        for (const auto& c : candidates) {
            if (c.first > max_val) max_val = c.first;
        }
    }

    std::vector<double> probs(candidates.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const double p = std::exp(static_cast<double>(candidates[i].first - max_val));
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        probs_out[candidates[0].second] = 1.0f;
        return;
    }
    for (double& p : probs) p /= sum;

    size_t cutoff = probs.size();
    double kept_sum = 1.0;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        cutoff = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            cutoff = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
        }
        if (cutoff == 0) cutoff = 1;
        kept_sum = cum;
    }
    const double inv_kept = (kept_sum > 0.0) ? (1.0 / kept_sum) : 1.0;
    for (size_t i = 0; i < cutoff; ++i) {
        probs_out[candidates[i].second] = static_cast<float>(probs[i] * inv_kept);
    }
}

} // namespace engine_detail

inline std::string resolve_kv_spill_path(const EngineOptions& opts, const std::string& prefix) {
    if (opts.in_memory) {
        return "mem://";
    }

    static std::atomic<uint64_t> counter{0};
    const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
    const std::string tag = prefix.empty() ? std::string("offram_kv") : prefix;
    const std::string filename =
        tag + "_" + std::to_string(engine_detail::current_pid()) + "_" + std::to_string(id) + ".offram";

#ifdef __APPLE__
    if (opts.ssd_dir.empty() && !get_allow_macos_internal_ssd()) {
        return "mem://";
    }
#endif

    const std::filesystem::path dir = !opts.ssd_dir.empty()
                                          ? std::filesystem::path(opts.ssd_dir)
                                          : std::filesystem::path(default_cache_dir());
    const std::string p = (dir / filename).lexically_normal().string();
    enforce_platform_path_safety(p);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        throw std::runtime_error("Failed to create KV spill directory '" + dir.string() + "': " + ec.message());
    }
    (void)sweep_orphan_spill_files(dir);
    return p;
}

struct SessionStats {
    size_t total_tokens = 0;
    size_t active_ram_tokens = 0;
    size_t ram_bytes = 0;
    size_t ssd_cold_pages = 0;
    size_t ssd_bytes = 0;
    double io_wait_pct = 0.0;
    double tokens_per_sec = 0.0;
    uint64_t kv_prefix_hits = 0;
    uint64_t kv_prefix_misses = 0;
    double kv_hit_rate_pct = 100.0;
    uint64_t session_tbw_bytes = 0;
    uint64_t session_tbw_limit_bytes = 0;
    size_t active_requests = 0;
    int max_parallel_slots = 1;
    std::string io_backend_name;
    std::string cache_mode;
    std::string compute_backend_name;
    std::string edition;
};

struct ServeSlotStatus {
    int id = 0;
    bool is_processing = false;
    uint32_t seq_id = 0;
    size_t n_ctx = 0;
    size_t pos = 0;
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
};

struct ChatCompletionResult {
    std::string text;
    std::string finish_reason = "stop";
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    double tokens_per_sec = 0.0;
    double prefill_ms = 0.0;
    double prefill_tokens_per_sec = 0.0;
    std::string compute_backend_name;
    std::string error;
    int error_status = 0;
};

class PagedKvSession {
public:
    static constexpr size_t SINK_PAGES = 4;

    explicit PagedKvSession(const GgufModel& model, EngineOptions opts = {})
        : model_(model),
          cfg_(model.config()),
          lay_(KvPageLayout::from_config(cfg_)),
          opts_(std::move(opts)),
          threads_(engine_detail::resolve_threads(opts_.threads)) {
        if (cfg_.n_layers == 0) {
            throw std::invalid_argument("PagedKvSession requires n_layers > 0");
        }
        if (static_cast<size_t>(cfg_.n_layers) > std::numeric_limits<size_t>::max() / sizeof(KvPage4K)) {
            throw std::overflow_error("PagedKvSession n_layers byte size overflow");
        }

        hot_cap_tokens_ = std::max<size_t>(lay_.tokens_per_page, opts_.active_ram_tokens);
        max_cold_pages_ = std::max<size_t>(
            256, (opts_.ctx_tokens + lay_.tokens_per_page - 1) / lay_.tokens_per_page);
        top_k_pages_ = std::max<size_t>(1, opts_.top_k_pages);
        spill_path_ = resolve_kv_spill_path(opts_, "paged");
        in_mem_ = is_in_memory_path(spill_path_);
        if (!in_mem_) {
            const size_t disk_max = engine_detail::resolve_disk_slot_cap(
                spill_path_, cfg_.n_layers, opts_.max_ssd_gb, opts_.min_free_gb);
            effective_cold_cap_ = std::min(max_cold_pages_, disk_max);
        } else {
            effective_cold_cap_ = max_cold_pages_;
        }

        try {
            write_batch_buf_ = static_cast<KvPage4K*>(
                alloc_aligned_pages(static_cast<size_t>(cfg_.n_layers) * sizeof(KvPage4K)));
            for (int s = 0; s < 3; ++s) {
                slots_[s] = static_cast<KvPage4K*>(
                    alloc_aligned_pages(top_k_pages_ * sizeof(KvPage4K)));
            }

            if (in_mem_) {
                if (max_cold_pages_ >
                    std::numeric_limits<size_t>::max() /
                        (static_cast<size_t>(cfg_.n_layers) * sizeof(KvPage4K))) {
                    throw std::overflow_error("PagedKvSession memory pool size overflow");
                }
                mem_cap_pages_ = max_cold_pages_ * static_cast<size_t>(cfg_.n_layers);
                mem_pool_ = static_cast<uint8_t*>(
                    alloc_aligned_pages(mem_cap_pages_ * sizeof(KvPage4K)));
                rings_[0] = create_shared_memory_engine(mem_pool_, mem_cap_pages_);
                rings_[1] = create_shared_memory_engine(mem_pool_, mem_cap_pages_);
            } else {
                writer_.open(spill_path_);
                const size_t qd = std::max<size_t>(64, top_k_pages_);
                rings_[0] = KvIoEngine::create(spill_path_, qd);
                rings_[1] = KvIoEngine::create(spill_path_, qd);
            }

            allocate_workspace();
            const size_t metal_hot_cap =
                hot_cap_tokens_ +
                static_cast<size_t>(lay_.tokens_per_page) * (SINK_PAGES + 4) +
                std::max<size_t>(1, opts_.prefill_batch_size);
            for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
                hot_k_[l].reserve(metal_hot_cap * static_cast<size_t>(lay_.kv_dim));
                hot_v_[l].reserve(metal_hot_cap * static_cast<size_t>(lay_.kv_dim));
            }
            const size_t init_prefill_batch = std::min<size_t>(
                std::max<size_t>(1, opts_.prefill_batch_size),
                std::min<size_t>(std::max<size_t>(opts_.ctx_tokens, 64), 512));
            if (metal_.init(model_, lay_, opts_.n_gpu_layers, metal_hot_cap, top_k_pages_,
                            init_prefill_batch,
                            model_.mapped_base(), model_.mapped_size())) {
                const KvPage4K* slot_ptrs[3] = {slots_[0], slots_[1], slots_[2]};
                (void)metal_.register_cold_slots(slot_ptrs, 3, top_k_pages_ * sizeof(KvPage4K));
            }
            if (metal_.is_active() && metal_.gpu_layers() == cfg_.n_layers) {
                batch_h_.resize(init_prefill_batch * static_cast<size_t>(cfg_.d_model));
            } else if (init_prefill_batch > 1) {
                ensure_prefill_scratch(init_prefill_batch);
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~PagedKvSession() {
        cleanup();
    }

    PagedKvSession(const PagedKvSession&) = delete;
    PagedKvSession& operator=(const PagedKvSession&) = delete;

    size_t current_pos() const { return cur_pos_; }
    size_t cold_pages_count() const { return cold_pages_; }
    bool is_metal_active() const { return metal_.is_active(); }
    uint32_t metal_gpu_layers() const { return metal_.is_active() ? metal_.gpu_layers() : 0; }
    const KvPageLayout& layout() const { return lay_; }
    const EngineOptions& options() const { return opts_; }

    size_t hot_capacity_until_pack() const {
        if (hot_k_.empty() || lay_.kv_dim == 0) return 0;
        const uint32_t T = lay_.tokens_per_page;
        const size_t n_hot = (hot_k_[0].size() / lay_.kv_dim) - hot_head_tok_;
        if (hot_sink_[0].size() < SINK_PAGES) {
            return (T > n_hot) ? (T - n_hot) : 1;
        }
        const size_t thresh = hot_cap_tokens_ + T;
        return (thresh > n_hot) ? (thresh - n_hot) : 1;
    }

    void rollback_hot_tail(size_t new_pos) {
        const uint32_t KD = lay_.kv_dim;
        const size_t n_hot_unpacked =
            (hot_k_.empty() || KD == 0) ? 0 : ((hot_k_[0].size() / KD) - hot_head_tok_);
        if (new_pos > cur_pos_ || (cur_pos_ - new_pos) > n_hot_unpacked) {
            throw std::logic_error("PagedKvSession::rollback_hot_tail target position is packed or out of range");
        }
        if (new_pos == cur_pos_) {
            return;
        }
        const size_t drop_tok = cur_pos_ - new_pos;
        const size_t drop_elems = drop_tok * KD;
        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            hot_k_[l].resize(hot_k_[l].size() - drop_elems);
            hot_v_[l].resize(hot_v_[l].size() - drop_elems);
        }
        if (metal_.is_active()) {
            metal_.rollback_hot_tail(drop_tok);
        }
        cur_pos_ = new_pos;
    }

    void pack_if_needed() {
        const size_t prev_sinks = hot_sink_[0].size();
        const size_t prev_cold = cold_pages_;
        const size_t prev_n_hot = (hot_k_[0].size() / lay_.kv_dim) - hot_head_tok_;
        pack_oldest_if_needed();
        sync_metal_if_changed(prev_sinks, prev_cold, prev_n_hot);
    }

    void eval_batch_all_logits(const std::vector<int32_t>& tokens,
                               std::vector<float>& out_logits_batch,
                               bool defer_pack = false) {
        if (tokens.empty()) {
            out_logits_batch.clear();
            return;
        }
        if (cur_pos_ + tokens.size() > opts_.ctx_tokens) {
            throw std::runtime_error("PagedKvSession exceeded ctx_tokens limit");
        }
        for (int32_t tid : tokens) {
            if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.vocab_size) {
                throw std::out_of_range("PagedKvSession token_id out of vocab range");
            }
        }
        const size_t B = tokens.size();
        const uint32_t V = cfg_.vocab_size;
        out_logits_batch.resize(B * V);

        if (B == 1 || cold_pages_ > 0 || metal_.is_active()) {
            std::vector<float> step_logits;
            for (size_t b = 0; b < B; ++b) {
                eval_token(tokens[b], &step_logits);
                std::memcpy(out_logits_batch.data() + b * V, step_logits.data(),
                            static_cast<size_t>(V) * sizeof(float));
            }
            return;
        }

        const uint32_t D = cfg_.d_model;
        const uint32_t KD = lay_.kv_dim;
        const uint64_t t_batch0 = now_ns();
        ensure_prefill_scratch(B);
        for (size_t b = 0; b < B; ++b) {
            GgufModel::dequantize_row(*model_.token_embd(), static_cast<size_t>(tokens[b]),
                                      &batch_h_[b * D]);
            if (cfg_.embd_scale != 1.0f) {
                for (uint32_t i = 0; i < D; ++i) batch_h_[b * D + i] *= cfg_.embd_scale;
            }
        }

        const uint32_t base_hot = static_cast<uint32_t>((hot_k_[0].size() / KD) - hot_head_tok_);
        cpu_prefill_layer_range(0, cfg_.n_layers, static_cast<uint32_t>(cur_pos_), B, base_hot);

        for (size_t b = 0; b < B; ++b) {
            GgufModel::rms_norm(&batch_h_[b * D], *model_.output_norm(), cfg_.rms_eps, D,
                                &batch_h_norm_[b * D]);
            GgufModel::quantize_q8_0(&batch_h_norm_[b * D], D, &batch_q8_d_[b * (D / 32)]);
        }
        GgufModel::matbatch(*model_.output_head(), nullptr, batch_h_norm_.data(),
                            batch_q8_d_.data(), B, out_logits_batch.data(), threads_);
        if (cfg_.final_logit_softcap > 0.0f) {
            const float cap = cfg_.final_logit_softcap;
            const float inv_cap = 1.0f / cap;
            for (float& lv : out_logits_batch) lv = cap * std::tanh(lv * inv_cap);
        }

        cur_pos_ += B;
        eval_tokens_ += B;
        total_decode_ns_ += (now_ns() - t_batch0);
        if (!defer_pack) {
            pack_if_needed();
        }
    }

    void set_prefix_counters(uint64_t hits, uint64_t misses) {
        prefix_hits_ = hits;
        prefix_misses_ = misses;
    }

    void eval_token(int32_t token_id, std::vector<float>* out_logits) {
        if (cur_pos_ >= opts_.ctx_tokens) {
            throw std::runtime_error("PagedKvSession exceeded ctx_tokens limit");
        }
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= cfg_.vocab_size) {
            throw std::out_of_range("PagedKvSession token_id out of vocab range");
        }

        const uint64_t t_tok0 = now_ns();
        const uint32_t NKH = lay_.n_kv_heads;

        GgufModel::dequantize_row(*model_.token_embd(), static_cast<size_t>(token_id), h_.data());
        if (cfg_.embd_scale != 1.0f) {
            for (float& hv : h_) hv *= cfg_.embd_scale;
        }

        if (metal_.is_active() && cold_pages_ == 0) {
            float* gpu_logits = nullptr;
            if (out_logits != nullptr) {
                out_logits->resize(cfg_.vocab_size);
                if (metal_.lm_head_on_gpu()) {
                    gpu_logits = out_logits->data();
                }
            }
            metal_.eval_decode_no_cold(static_cast<uint32_t>(cur_pos_), h_.data(),
                                       hot_k_, hot_v_, hot_head_tok_, gpu_logits);
            const uint32_t gpu_L = metal_.gpu_layers();
            if (gpu_L < cfg_.n_layers) {
                const RopeCache rope = GgufModel::make_rope_cache_for_model(
                    cfg_, model_.rope_freqs(), static_cast<uint32_t>(cur_pos_));
                for (uint32_t l = gpu_L; l < cfg_.n_layers; ++l) {
                    cpu_eval_layer_single(l, rope, 0);
                }
            }
            if (out_logits != nullptr && !metal_.lm_head_on_gpu()) {
                cpu_eval_lm_head(out_logits->data());
            }

            const size_t prev_sinks = hot_sink_[0].size();
            const size_t prev_cold = cold_pages_;
            const size_t prev_n_hot = (hot_k_[0].size() / lay_.kv_dim) - hot_head_tok_;
            ++cur_pos_;
            pack_oldest_if_needed();
            sync_metal_if_changed(prev_sinks, prev_cold, prev_n_hot);

            total_decode_ns_ += (now_ns() - t_tok0);
            ++eval_tokens_;
            return;
        }

        const size_t n_layers = cfg_.n_layers;
        const RopeCache rope = GgufModel::make_rope_cache_for_model(
            cfg_, model_.rope_freqs(), static_cast<uint32_t>(cur_pos_));

        for (uint32_t l = 0; l < n_layers; ++l) {
            req_local_pages_[l].clear();
            req_phys_pages_[l].clear();
            ring_inflight_[l] = false;
        }

        // Wait on any in-flight I/O rings and async Metal layer if an exception unwinds mid-layer-loop.
        struct InflightRingGuard {
            PagedKvSession* self = nullptr;
            ~InflightRingGuard() {
                if (!self) return;
                for (uint32_t k = 0; k < self->cfg_.n_layers; ++k) {
                    if (self->ring_inflight_[k]) {
                        try {
                            self->rings_[k % 2]->wait_batch();
                        } catch (...) {
                        }
                        self->ring_inflight_[k] = false;
                    }
                }
            }
        } inflight_guard{this};

        struct AsyncMetalGuard {
            MetalLlmBackend* metal = nullptr;
            bool pending = false;
            ~AsyncMetalGuard() {
                if (pending && metal) {
                    try {
                        metal->eval_layer_wait(nullptr);
                    } catch (...) {
                    }
                }
            }
        } metal_guard{&metal_, false};

        auto submit_cold_layer = [&](uint32_t tl) {
            const bool use_swa = layer_uses_swa(tl);
            const uint32_t swa = cfg_.sliding_window;
            const uint32_t T = lay_.tokens_per_page;
            if (use_swa) {
                std::vector<uint32_t> in_win;
                for (size_t i = 0; i < cold_pages_; ++i) {
                    const size_t p_end = static_cast<size_t>(cold_index_[tl].page_start_pos[i]) + T;
                    if (cur_pos_ < p_end - 1 + swa) {
                        in_win.push_back(static_cast<uint32_t>(i));
                    }
                }
                const size_t k_budget = std::min(top_k_pages_, in_win.size());
                if (in_win.size() <= top_k_pages_) {
                    req_local_pages_[tl] = std::move(in_win);
                } else {
                    std::partial_sort(in_win.begin(), in_win.begin() + static_cast<std::ptrdiff_t>(k_budget), in_win.end(),
                                      [&](uint32_t a, uint32_t b) {
                                          return cold_index_[tl].page_start_pos[a] > cold_index_[tl].page_start_pos[b];
                                      });
                    req_local_pages_[tl].assign(in_win.begin(), in_win.begin() + static_cast<std::ptrdiff_t>(k_budget));
                }
            } else {
                const size_t k_budget = std::min(top_k_pages_, cold_pages_);
                if (cold_pages_ <= top_k_pages_) {
                    req_local_pages_[tl].resize(k_budget);
                    for (size_t i = 0; i < k_budget; ++i) {
                        req_local_pages_[tl][i] = static_cast<uint32_t>(i);
                    }
                } else if (cfg_.is_mla()) {
                    std::vector<uint32_t> order(cold_pages_);
                    for (size_t i = 0; i < cold_pages_; ++i) order[i] = static_cast<uint32_t>(i);
                    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_budget), order.end(),
                                      [&](uint32_t a, uint32_t b) {
                                          return cold_index_[tl].page_start_pos[a] > cold_index_[tl].page_start_pos[b];
                                      });
                    req_local_pages_[tl].assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_budget));
                } else {
                    pred_ws_.predict_and_select(model_, lay_, tl, h_.data(), rope,
                                                 cold_index_[tl], 0, cold_pages_, k_budget, threads_,
                                                 req_local_pages_[tl], nullptr, 0, true);
                }
            }
            if (!req_local_pages_[tl].empty()) {
                req_phys_pages_[tl].resize(req_local_pages_[tl].size());
                for (size_t i = 0; i < req_local_pages_[tl].size(); ++i) {
                    req_phys_pages_[tl][i] =
                        static_cast<uint64_t>(req_local_pages_[tl][i]) * n_layers + tl;
                }
                rings_[tl % 2]->submit_batch_async(req_phys_pages_[tl].data(),
                                                   req_phys_pages_[tl].size(),
                                                   slots_[tl % 3]);
                ring_inflight_[tl] = true;
            }
        };

        auto wait_cold_layer = [&](uint32_t tl) -> size_t {
            if (!ring_inflight_[tl]) return req_local_pages_[tl].size();
            const uint64_t tw0 = now_ns();
            rings_[tl % 2]->wait_batch();
            total_io_wait_ns_ += (now_ns() - tw0);
            ring_inflight_[tl] = false;
            return req_local_pages_[tl].size();
        };

        auto gather_cold_scales = [&](uint32_t tl, size_t fetched) {
            gathered_sk_.resize(fetched * NKH);
            gathered_sv_.resize(fetched * NKH);
            gathered_cold_pos_.resize(fetched);
            for (size_t ci = 0; ci < fetched; ++ci) {
                const uint32_t cid = req_local_pages_[tl][ci];
                std::memcpy(&gathered_sk_[ci * NKH],
                            &cold_index_[tl].scale_k[static_cast<size_t>(cid) * NKH],
                            NKH * sizeof(float));
                std::memcpy(&gathered_sv_[ci * NKH],
                            &cold_index_[tl].scale_v[static_cast<size_t>(cid) * NKH],
                            NKH * sizeof(float));
                gathered_cold_pos_[ci] = cold_index_[tl].page_start_pos[cid];
            }
        };

        if (cold_pages_ > 0) {
            submit_cold_layer(0);
            if (n_layers > 1) {
                submit_cold_layer(1);
            }
        }

        const bool metal_active = metal_.is_active();
        const uint32_t gpu_layers = metal_active ? metal_.gpu_layers() : 0;

        size_t prefetched_next = 0;
        bool has_prefetched_next = false;

        for (uint32_t l = 0; l < n_layers; ++l) {
            size_t fetched = has_prefetched_next ? prefetched_next : wait_cold_layer(l);
            has_prefetched_next = false;

            if (metal_active && l < gpu_layers) {
                if (l == 0 || gpu_layers == 1) {
                    gather_cold_scales(l, fetched);
                }
                metal_.eval_layer_async(l, static_cast<uint32_t>(cur_pos_),
                                        (l == 0) ? h_.data() : nullptr,
                                        slots_[l % 3], gathered_sk_.data(), gathered_sv_.data(),
                                        fetched, hot_k_[l], hot_v_[l], hot_head_tok_,
                                        fetched ? gathered_cold_pos_.data() : nullptr);
                metal_guard.pending = true;

                if (cold_pages_ > 0 && l + 2 < n_layers) {
                    submit_cold_layer(l + 2);
                }

                if (l + 1 < n_layers) {
                    prefetched_next = wait_cold_layer(l + 1);
                    has_prefetched_next = true;
                    if (l + 1 < gpu_layers) {
                        gather_cold_scales(l + 1, prefetched_next);
                    }
                }

                metal_.eval_layer_wait(h_.data());
                metal_guard.pending = false;
            } else {
                if (cold_pages_ > 0 && l + 2 < n_layers) {
                    submit_cold_layer(l + 2);
                }
                cpu_eval_layer_single(l, rope, fetched);
            }
        }

        const size_t prev_sinks = hot_sink_[0].size();
        const size_t prev_cold = cold_pages_;
        const size_t prev_n_hot = (hot_k_[0].size() / lay_.kv_dim) - hot_head_tok_;
        ++cur_pos_;
        pack_oldest_if_needed();
        sync_metal_if_changed(prev_sinks, prev_cold, prev_n_hot);

        if (out_logits != nullptr) {
            out_logits->resize(cfg_.vocab_size);
            if (metal_active && metal_.lm_head_on_gpu()) {
                metal_.eval_lm_head(h_.data(), out_logits->data());
            } else {
                cpu_eval_lm_head(out_logits->data());
            }
        }

        total_decode_ns_ += (now_ns() - t_tok0);
        ++eval_tokens_;
    }

    void prefill(const std::vector<int32_t>& tokens, std::vector<float>* out_last_logits) {
        if (tokens.empty()) return;
        if (cur_pos_ + tokens.size() > opts_.ctx_tokens) {
            throw std::runtime_error("PagedKvSession exceeded ctx_tokens limit");
        }
        for (int32_t tid : tokens) {
            if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.vocab_size) {
                throw std::out_of_range("PagedKvSession token_id out of vocab range");
            }
        }
        if (opts_.prefill_batch_size <= 1) {
            for (size_t i = 0; i < tokens.size(); ++i) {
                const bool want = (out_last_logits != nullptr) && (i + 1 == tokens.size());
                eval_token(tokens[i], want ? out_last_logits : nullptr);
            }
            return;
        }

        const uint32_t D = cfg_.d_model;
        const uint32_t KD = lay_.kv_dim;
        const uint32_t T = lay_.tokens_per_page;

        size_t cursor = 0;
        while (cursor < tokens.size()) {
            if (tokens.size() - cursor == 1) {
                const bool want = (out_last_logits != nullptr) && (cursor + 1 == tokens.size());
                eval_token(tokens[cursor], want ? out_last_logits : nullptr);
                ++cursor;
                continue;
            }

            const size_t n_hot = (hot_k_[0].size() / KD) - hot_head_tok_;
            size_t cap_until_pack = 1;
            if (!metal_.is_active() && hot_sink_[0].size() < SINK_PAGES) {
                cap_until_pack = (T > n_hot) ? (T - n_hot) : 1;
            } else {
                const size_t rem_sink_toks =
                    (hot_sink_[0].size() < SINK_PAGES)
                        ? ((SINK_PAGES - hot_sink_[0].size()) * T)
                        : 0;
                const size_t thresh = rem_sink_toks + hot_cap_tokens_ + T;
                cap_until_pack = (thresh > n_hot) ? (thresh - n_hot) : 1;
            }

            const size_t B = std::min({opts_.prefill_batch_size, tokens.size() - cursor, cap_until_pack});
            if (B <= 1) {
                const bool want = (out_last_logits != nullptr) && (cursor + 1 == tokens.size());
                eval_token(tokens[cursor], want ? out_last_logits : nullptr);
                ++cursor;
                continue;
            }

            const uint64_t t_batch0 = now_ns();
            if (cold_pages_ == 0 && metal_.is_active() && metal_.gpu_layers() == cfg_.n_layers) {
                if (batch_h_.size() < B * static_cast<size_t>(D)) {
                    batch_h_.resize(B * static_cast<size_t>(D));
                }
            } else {
                ensure_prefill_scratch(B);
            }
            for (size_t b = 0; b < B; ++b) {
                GgufModel::dequantize_row(*model_.token_embd(),
                                          static_cast<size_t>(tokens[cursor + b]),
                                          &batch_h_[b * D]);
                if (cfg_.embd_scale != 1.0f) {
                    for (uint32_t i = 0; i < D; ++i) batch_h_[b * D + i] *= cfg_.embd_scale;
                }
            }

            const bool want_final_logits = (out_last_logits != nullptr) && (cursor + B == tokens.size());
            if (want_final_logits) {
                out_last_logits->resize(cfg_.vocab_size);
            }

            const uint32_t base_hot = static_cast<uint32_t>((hot_k_[0].size() / KD) - hot_head_tok_);
            if (cold_pages_ == 0) {
                if (metal_.is_active()) {
                    float* gpu_logits = (want_final_logits && metal_.lm_head_on_gpu())
                                            ? out_last_logits->data()
                                            : nullptr;
                    metal_.eval_batch_prefill(static_cast<uint32_t>(cur_pos_), B, batch_h_.data(),
                                              hot_k_, hot_v_, hot_head_tok_, gpu_logits);
                    const uint32_t gpu_L = metal_.gpu_layers();
                    if (gpu_L < cfg_.n_layers) {
                        cpu_prefill_layer_range(gpu_L, cfg_.n_layers,
                                                static_cast<uint32_t>(cur_pos_), B, base_hot);
                    }
                    if (want_final_logits && !metal_.lm_head_on_gpu()) {
                        cpu_eval_lm_head_from(&batch_h_[(B - 1) * D], out_last_logits->data());
                    }
                } else {
                    cpu_prefill_layer_range(0, cfg_.n_layers,
                                            static_cast<uint32_t>(cur_pos_), B, base_hot);
                    if (want_final_logits) {
                        cpu_eval_lm_head_from(&batch_h_[(B - 1) * D], out_last_logits->data());
                    }
                }
            } else {
                const uint32_t n_layers = cfg_.n_layers;
                const uint32_t NKH = lay_.n_kv_heads;
                for (size_t b = 0; b < B; ++b) {
                    batch_ropes_[b] = GgufModel::make_rope_cache_for_model(
                        cfg_, model_.rope_freqs(), static_cast<uint32_t>(cur_pos_ + b));
                }
                for (uint32_t l = 0; l < n_layers; ++l) {
                    req_local_pages_[l].clear();
                    req_phys_pages_[l].clear();
                    ring_inflight_[l] = false;
                }
                struct PrefillInflightGuard {
                    PagedKvSession* self = nullptr;
                    ~PrefillInflightGuard() {
                        if (!self) return;
                        for (uint32_t k = 0; k < self->cfg_.n_layers; ++k) {
                            if (self->ring_inflight_[k]) {
                                try {
                                    self->rings_[k % 2]->wait_batch();
                                } catch (...) {
                                }
                                self->ring_inflight_[k] = false;
                            }
                        }
                    }
                } inflight_guard{this};

                auto submit_cold_batch = [&](uint32_t tl) {
                    const bool use_swa = layer_uses_swa(tl);
                    const uint32_t swa = cfg_.sliding_window;
                    if (use_swa) {
                        std::vector<uint32_t> in_win;
                        for (size_t i = 0; i < cold_pages_; ++i) {
                            const size_t p_end = static_cast<size_t>(cold_index_[tl].page_start_pos[i]) + T;
                            if (cur_pos_ < p_end - 1 + swa) {
                                in_win.push_back(static_cast<uint32_t>(i));
                            }
                        }
                        const size_t k_budget = std::min(top_k_pages_, in_win.size());
                        if (in_win.size() <= top_k_pages_) {
                            req_local_pages_[tl] = std::move(in_win);
                        } else {
                            std::partial_sort(in_win.begin(), in_win.begin() + static_cast<std::ptrdiff_t>(k_budget), in_win.end(),
                                              [&](uint32_t a, uint32_t b) {
                                                  return cold_index_[tl].page_start_pos[a] > cold_index_[tl].page_start_pos[b];
                                              });
                            req_local_pages_[tl].assign(in_win.begin(), in_win.begin() + static_cast<std::ptrdiff_t>(k_budget));
                        }
                    } else {
                        const size_t k_budget = std::min(top_k_pages_, cold_pages_);
                        if (cold_pages_ <= top_k_pages_) {
                            req_local_pages_[tl].resize(k_budget);
                            for (size_t i = 0; i < k_budget; ++i) {
                                req_local_pages_[tl][i] = static_cast<uint32_t>(i);
                            }
                        } else if (cfg_.is_mla()) {
                            std::vector<uint32_t> order(cold_pages_);
                            for (size_t i = 0; i < cold_pages_; ++i) order[i] = static_cast<uint32_t>(i);
                            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_budget), order.end(),
                                              [&](uint32_t a, uint32_t b) {
                                                  return cold_index_[tl].page_start_pos[a] > cold_index_[tl].page_start_pos[b];
                                              });
                            req_local_pages_[tl].assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_budget));
                        } else {
                            pred_ws_.predict_and_select(model_, lay_, tl, &batch_h_[(B - 1) * D],
                                                         batch_ropes_[B - 1], cold_index_[tl], 0,
                                                         cold_pages_, k_budget, threads_,
                                                         batch_pred_last_, nullptr, 0, false);
                            pred_ws_.predict_and_select(model_, lay_, tl, &batch_h_[0],
                                                         batch_ropes_[0], cold_index_[tl], 0,
                                                         cold_pages_, k_budget, threads_,
                                                         batch_pred_first_, nullptr, 0, false);
                            req_local_pages_[tl].clear();
                            req_local_pages_[tl].reserve(k_budget);
                            std::memset(pred_ws_.picked_bitmap.data(), 0, cold_pages_);
                            const size_t max_len = std::max(batch_pred_last_.size(), batch_pred_first_.size());
                            for (size_t i = 0; i < max_len && req_local_pages_[tl].size() < k_budget; ++i) {
                                if (i < batch_pred_last_.size()) {
                                    const uint32_t p = batch_pred_last_[i];
                                    if (!pred_ws_.picked_bitmap[p]) {
                                        pred_ws_.picked_bitmap[p] = 1;
                                        req_local_pages_[tl].push_back(p);
                                    }
                                }
                                if (req_local_pages_[tl].size() < k_budget && i < batch_pred_first_.size()) {
                                    const uint32_t p = batch_pred_first_[i];
                                    if (!pred_ws_.picked_bitmap[p]) {
                                        pred_ws_.picked_bitmap[p] = 1;
                                        req_local_pages_[tl].push_back(p);
                                    }
                                }
                            }
                            std::sort(req_local_pages_[tl].begin(), req_local_pages_[tl].end());
                        }
                    }
                    if (!req_local_pages_[tl].empty()) {
                        req_phys_pages_[tl].resize(req_local_pages_[tl].size());
                        for (size_t i = 0; i < req_local_pages_[tl].size(); ++i) {
                            req_phys_pages_[tl][i] =
                                static_cast<uint64_t>(req_local_pages_[tl][i]) * n_layers + tl;
                        }
                        rings_[tl % 2]->submit_batch_async(req_phys_pages_[tl].data(),
                                                           req_phys_pages_[tl].size(),
                                                           slots_[tl % 3]);
                        ring_inflight_[tl] = true;
                    }
                };

                submit_cold_batch(0);
                if (n_layers > 1) {
                    submit_cold_batch(1);
                }

                const bool metal_active = metal_.is_active();
                const uint32_t gpu_L = metal_active ? metal_.gpu_layers() : 0;

                for (uint32_t l = 0; l < n_layers; ++l) {
                    size_t fetched = req_local_pages_[l].size();
                    if (ring_inflight_[l]) {
                        const uint64_t tw0 = now_ns();
                        rings_[l % 2]->wait_batch();
                        total_io_wait_ns_ += (now_ns() - tw0);
                        ring_inflight_[l] = false;
                        fetched = req_local_pages_[l].size();
                    }
                    if (l + 2 < n_layers) {
                        submit_cold_batch(l + 2);
                    }
                    if (metal_active && l < gpu_L) {
                        gathered_sk_.resize(fetched * NKH);
                        gathered_sv_.resize(fetched * NKH);
                        gathered_cold_pos_.resize(fetched);
                        for (size_t ci = 0; ci < fetched; ++ci) {
                            const uint32_t cid = req_local_pages_[l][ci];
                            std::memcpy(&gathered_sk_[ci * NKH],
                                        &cold_index_[l].scale_k[static_cast<size_t>(cid) * NKH],
                                        NKH * sizeof(float));
                            std::memcpy(&gathered_sv_[ci * NKH],
                                        &cold_index_[l].scale_v[static_cast<size_t>(cid) * NKH],
                                        NKH * sizeof(float));
                            gathered_cold_pos_[ci] = cold_index_[l].page_start_pos[cid];
                        }
                        metal_.eval_layer_batch(l, static_cast<uint32_t>(cur_pos_), B, batch_h_.data(),
                                                slots_[l % 3], gathered_sk_.data(), gathered_sv_.data(),
                                                fetched, nullptr, hot_k_[l], hot_v_[l], hot_head_tok_,
                                                fetched ? gathered_cold_pos_.data() : nullptr);
                    } else {
                        cpu_prefill_layer_single(l, B, base_hot, fetched);
                    }
                }

                if (want_final_logits) {
                    if (metal_active && metal_.lm_head_on_gpu()) {
                        metal_.eval_lm_head(&batch_h_[(B - 1) * D], out_last_logits->data());
                    } else {
                        cpu_eval_lm_head_from(&batch_h_[(B - 1) * D], out_last_logits->data());
                    }
                }
            }

            const size_t prev_sinks = hot_sink_[0].size();
            const size_t prev_cold = cold_pages_;
            const size_t prev_n_hot = (hot_k_[0].size() / KD) - hot_head_tok_;
            cur_pos_ += B;
            eval_tokens_ += B;
            cursor += B;
            total_decode_ns_ += (now_ns() - t_batch0);
            pack_oldest_if_needed();
            sync_metal_if_changed(prev_sinks, prev_cold, prev_n_hot);
        }
    }

    void clear() {
        cur_pos_ = 0;
        cold_pages_ = 0;
        cold_ring_cursor_ = 0;
        hot_head_tok_ = 0;
        total_decode_ns_ = 0;
        total_io_wait_ns_ = 0;
        eval_tokens_ = 0;
        prefix_hits_ = 0;
        prefix_misses_ = 0;

        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            hot_sink_[l].clear();
            sink_scale_k_[l].clear();
            sink_scale_v_[l].clear();
            hot_k_[l].clear();
            hot_v_[l].clear();
            cold_index_[l].resize(0, lay_);
            req_local_pages_[l].clear();
            req_phys_pages_[l].clear();
            ring_inflight_[l] = false;
        }

        if (metal_.is_active()) {
            metal_.reset_kv();
        }
        if (!in_mem_) {
            rings_[0].reset();
            rings_[1].reset();
            writer_.close();
            writer_.open(spill_path_);
            const size_t qd = std::max<size_t>(64, top_k_pages_);
            rings_[0] = KvIoEngine::create(spill_path_, qd);
            rings_[1] = KvIoEngine::create(spill_path_, qd);
        }
    }

    SessionStats stats() const {
        SessionStats s;
        s.total_tokens = cur_pos_;
        const size_t sink_cnt = hot_sink_.empty() ? 0 : hot_sink_[0].size();
        const size_t hot_toks =
            (hot_k_.empty() || lay_.kv_dim == 0) ? 0 : ((hot_k_[0].size() / lay_.kv_dim) - hot_head_tok_);
        s.active_ram_tokens = sink_cnt * lay_.tokens_per_page + hot_toks;

        const size_t sink_bytes =
            static_cast<size_t>(cfg_.n_layers) * sink_cnt * sizeof(KvPage4K);
        const size_t hot_bytes =
            2 * static_cast<size_t>(cfg_.n_layers) * hot_toks * lay_.kv_dim * sizeof(float);
        const size_t idx_bytes =
            cold_pages_ * static_cast<size_t>(cfg_.n_layers) *
            (2 * static_cast<size_t>(lay_.n_kv_heads) * sizeof(float) +
             2 * static_cast<size_t>(lay_.kv_dim));
        const size_t pool_bytes =
            in_mem_ ? (cold_pages_ * static_cast<size_t>(cfg_.n_layers) * sizeof(KvPage4K)) : 0;
        s.ram_bytes = sink_bytes + hot_bytes + idx_bytes + pool_bytes;

        s.ssd_cold_pages = cold_pages_;
        s.ssd_bytes =
            in_mem_ ? 0 : (cold_pages_ * static_cast<size_t>(cfg_.n_layers) * sizeof(KvPage4K));
        s.io_wait_pct =
            (total_decode_ns_ > 0)
                ? (100.0 * static_cast<double>(total_io_wait_ns_) / static_cast<double>(total_decode_ns_))
                : 0.0;
        s.tokens_per_sec =
            (total_decode_ns_ > 0)
                ? (static_cast<double>(eval_tokens_) * 1e9 / static_cast<double>(total_decode_ns_))
                : 0.0;
        s.kv_prefix_hits = prefix_hits_;
        s.kv_prefix_misses = prefix_misses_;
        const uint64_t tot_q = prefix_hits_ + prefix_misses_;
        s.kv_hit_rate_pct =
            tot_q ? (100.0 * static_cast<double>(prefix_hits_) / static_cast<double>(tot_q)) : 100.0;
        s.io_backend_name = rings_[0] ? rings_[0]->backend_name() : (in_mem_ ? "in-memory" : "disk");
        s.cache_mode = "paged_kv_lookahead";
        if (metal_.is_active()) {
            s.compute_backend_name = "Metal (" + metal_.device_name() + ", " +
                                     std::to_string(metal_.gpu_layers()) + "/" +
                                     std::to_string(cfg_.n_layers) + " layers" +
                                     (metal_.uses_zero_copy_weights() ? ", zero-copy" : "") + ")";
        } else {
            s.compute_backend_name = "CPU";
        }
        s.edition = kEditionName;
        return s;
    }

private:
    void sync_metal_if_changed(size_t prev_sinks, size_t prev_cold, size_t prev_n_hot) {
        if (!metal_.is_active()) return;
        const size_t cur_n_hot = (hot_k_[0].size() / lay_.kv_dim) - hot_head_tok_;
        const bool sinks_changed = (hot_sink_[0].size() != prev_sinks);
        const bool cold_changed = (cold_pages_ != prev_cold);
        const bool hot_evicted = (prev_n_hot > cur_n_hot);
        if (!sinks_changed && !cold_changed && !hot_evicted) return;
        if (prev_n_hot >= cur_n_hot) {
            const size_t evicted_toks = prev_n_hot - cur_n_hot;
            if (metal_.sync_kv_delta(hot_sink_, sink_scale_k_, sink_scale_v_, prev_sinks, evicted_toks)) {
                return;
            }
        }
        metal_.sync_kv_cache(hot_sink_, sink_scale_k_, sink_scale_v_, hot_k_, hot_v_, hot_head_tok_);
    }

    void cpu_eval_lm_head(float* logits_out) {
        cpu_eval_lm_head_from(h_.data(), logits_out);
    }

    void cpu_eval_lm_head_from(const float* h_in, float* logits_out) {
        const uint32_t D = cfg_.d_model;
        GgufModel::rms_norm(h_in, *model_.output_norm(), cfg_.rms_eps, D, h_norm_.data());
        GgufModel::quantize_q8_0(h_norm_.data(), D, h_q8_.data());
        GgufModel::matvec(*model_.output_head(), nullptr, h_norm_.data(), h_q8_.data(), logits_out, threads_);
        if (cfg_.final_logit_softcap > 0.0f) {
            const float cap = cfg_.final_logit_softcap;
            const float inv_cap = 1.0f / cap;
            for (uint32_t i = 0; i < cfg_.vocab_size; ++i) {
                logits_out[i] = cap * std::tanh(logits_out[i] * inv_cap);
            }
        }
    }

    bool layer_uses_swa(uint32_t l) const {
        return cfg_.layer_uses_swa(l);
    }

    // DeepSeek MLA single-token layer forward (matrix-absorbed, packs c_kv in hot_k_/k_data and k_pe in hot_v_/v_data).
    void cpu_eval_mla_token(uint32_t l, float* h_tok, uint32_t tok_pos, size_t n_cold_fetched,
                            const KvPage4K* cold_pages_ptr) {
        const auto& lw = model_.layer(l);
        const uint32_t D = cfg_.d_model;
        const uint32_t NH = cfg_.n_heads;
        const uint32_t QLR = cfg_.q_lora_rank;
        const uint32_t KVLR = cfg_.kv_lora_rank;
        const uint32_t NOPE = cfg_.qk_nope_head_dim;
        const uint32_t ROPE = cfg_.qk_rope_head_dim;
        const uint32_t VD = cfg_.v_head_dim;
        const uint32_t QHD = NOPE + ROPE; // key_length_mla
        const uint32_t KD = lay_.kv_dim;  // max(KVLR, ROPE)
        const uint32_t T = lay_.tokens_per_page;
        const float mla_mscale = cfg_.effective_rope_mscale();
        const float attn_scale = (mla_mscale * mla_mscale) / std::sqrt(static_cast<float>(QHD));

        // Decoupled adjacent-pair RoPE cache for qk_rope_head_dim (rope_neox=false, preserves scaling/YaRN).
        ModelConfig mla_rope_cfg = cfg_;
        mla_rope_cfg.head_dim = ROPE;
        mla_rope_cfg.rope_dim = ROPE;
        mla_rope_cfg.rope_neox = false;
        const RopeCache rope_pe = GgufModel::make_rope_cache_for_model(mla_rope_cfg, model_.rope_freqs(), tok_pos);

        GgufModel::rms_norm(h_tok, *lw.attn_norm, cfg_.rms_eps, D, h_norm_.data());
        GgufModel::quantize_q8_0(h_norm_.data(), D, h_q8_.data());

        const size_t q_all_elems = static_cast<size_t>(NH) * QHD;
        if (mla_q_all_.size() < q_all_elems) mla_q_all_.resize(q_all_elems);
        if (QLR > 0 && lw.attn_q_a && lw.attn_q_a_norm && lw.attn_q_b) {
            if (mla_q_lat_.size() < QLR) mla_q_lat_.resize(QLR);
            const size_t ql_q8_n = (QLR + 31) / 32;
            if (mla_q_lat_q8_.size() < ql_q8_n) mla_q_lat_q8_.resize(ql_q8_n);
            GgufModel::matvec(*lw.attn_q_a, nullptr, h_norm_.data(), h_q8_.data(), mla_q_lat_.data(), threads_);
            GgufModel::rms_norm(mla_q_lat_.data(), *lw.attn_q_a_norm, cfg_.rms_eps, QLR, mla_q_lat_.data());
            GgufModel::quantize_q8_0(mla_q_lat_.data(), QLR, mla_q_lat_q8_.data());
            GgufModel::matvec(*lw.attn_q_b, nullptr, mla_q_lat_.data(), mla_q_lat_q8_.data(), mla_q_all_.data(), threads_);
        } else {
            GgufModel::matvec(*lw.wq, lw.bq, h_norm_.data(), h_q8_.data(), mla_q_all_.data(), threads_);
        }
        // Apply decoupled RoPE to tail slice [NOPE .. NOPE+ROPE) of each head
        for (uint32_t h = 0; h < NH; ++h) {
            GgufModel::apply_rope_cached(mla_q_all_.data() + static_cast<size_t>(h) * QHD + NOPE, 1, ROPE, rope_pe);
        }

        // Compressed KV projection: [c_kv_raw(KVLR), k_pe_raw(ROPE)]
        const size_t kva_elems = static_cast<size_t>(KVLR) + ROPE;
        if (mla_kv_a_.size() < kva_elems) mla_kv_a_.resize(kva_elems);
        if (mla_c_kv_pad_.size() < KD) mla_c_kv_pad_.resize(KD);
        if (mla_k_pe_pad_.size() < KD) mla_k_pe_pad_.resize(KD);
        GgufModel::matvec(*lw.attn_kv_a_mqa, nullptr, h_norm_.data(), h_q8_.data(), mla_kv_a_.data(), threads_);
        GgufModel::rms_norm(mla_kv_a_.data(), *lw.attn_kv_a_norm, cfg_.rms_eps, KVLR, mla_c_kv_pad_.data());
        if (KVLR < KD) std::fill(mla_c_kv_pad_.begin() + KVLR, mla_c_kv_pad_.begin() + KD, 0.0f);
        std::memcpy(mla_k_pe_pad_.data(), mla_kv_a_.data() + KVLR, ROPE * sizeof(float));
        if (ROPE < KD) std::fill(mla_k_pe_pad_.begin() + ROPE, mla_k_pe_pad_.begin() + KD, 0.0f);
        GgufModel::apply_rope_cached(mla_k_pe_pad_.data(), 1, ROPE, rope_pe);

        hot_k_[l].insert(hot_k_[l].end(), mla_c_kv_pad_.begin(), mla_c_kv_pad_.begin() + KD);
        hot_v_[l].insert(hot_v_[l].end(), mla_k_pe_pad_.begin(), mla_k_pe_pad_.begin() + KD);

        // Absorb attn_k_b [ne0=NOPE, ne1=KVLR, ne2=NH] into q_nope and compute latent attention
        const size_t n_sinks = hot_sink_[l].size();
        const size_t n_hot = (hot_k_[l].size() / KD) - hot_head_tok_;
        const float* hot_ckv_base = hot_k_[l].data() + hot_head_tok_ * KD;
        const float* hot_kpe_base = hot_v_[l].data() + hot_head_tok_ * KD;

        const bool use_split_kb_vb = (lw.attn_k_b != nullptr && lw.attn_v_b != nullptr);
        const size_t attn_out_dim = static_cast<size_t>(NH) * VD;
        if (mla_out_.size() < attn_out_dim) mla_out_.resize(attn_out_dim);
        const size_t total_tok = n_sinks * T + n_cold_fetched * T + n_hot;

        parallel_for_chunks(NH, threads_, [&](size_t /*tid*/, size_t h_beg, size_t h_end) {
            thread_local std::vector<float> q_abs;
            thread_local std::vector<float> o_lat;
            thread_local std::vector<float> kb_row;
            thread_local std::vector<float> vb_row;
            thread_local std::vector<float> kvb_row;
            thread_local std::vector<float> scores;
            if (q_abs.size() < KVLR) q_abs.resize(KVLR);
            if (o_lat.size() < KVLR) o_lat.resize(KVLR);
            if (kb_row.size() < NOPE) kb_row.resize(NOPE);
            if (vb_row.size() < KVLR) vb_row.resize(KVLR);
            if (kvb_row.size() < KVLR) kvb_row.resize(KVLR);
            if (scores.size() < total_tok) scores.resize(total_tok);

            for (size_t h_sz = h_beg; h_sz < h_end; ++h_sz) {
                const uint32_t h = static_cast<uint32_t>(h_sz);
                const float* q_nope = mla_q_all_.data() + static_cast<size_t>(h) * QHD;
                const float* q_pe = q_nope + NOPE;
                if (use_split_kb_vb) {
                    for (uint32_t j = 0; j < KVLR; ++j) {
                        const size_t r = static_cast<size_t>(h) * KVLR + j;
                        GgufModel::dequantize_row(*lw.attn_k_b, r, kb_row.data());
                        q_abs[j] = dot_f32_simd(kb_row.data(), q_nope, NOPE);
                    }
                } else {
                    // Combined attn_kv_b [KVLR, NH * (NOPE + VD)]
                    std::fill(q_abs.begin(), q_abs.begin() + KVLR, 0.0f);
                    const size_t h_off = static_cast<size_t>(h) * (NOPE + VD);
                    for (uint32_t i = 0; i < NOPE; ++i) {
                        GgufModel::dequantize_row(*lw.attn_kv_b, h_off + i, kvb_row.data());
                        const float qi = q_nope[i];
                        for (uint32_t j = 0; j < KVLR; ++j) q_abs[j] += kvb_row[j] * qi;
                    }
                }

                size_t si = 0;
                float max_s = -std::numeric_limits<float>::infinity();
                for (size_t sp = 0; sp < n_sinks; ++sp) {
                    const KvPage4K& pg = hot_sink_[l][sp];
                    const float sk = sink_scale_k_[l][sp];
                    const float sv = sink_scale_v_[l][sp];
                    for (uint32_t t = 0; t < T; ++t) {
                        const float s1 = dot_f32_i8_simd(q_abs.data(), lay_.page_k(pg, t, 0), KVLR) * sk;
                        const float s2 = dot_f32_i8_simd(q_pe, lay_.page_v(pg, t, 0), ROPE) * sv;
                        const float sc = (s1 + s2) * attn_scale;
                        scores[si++] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                }
                for (size_t ci = 0; ci < n_cold_fetched; ++ci) {
                    const uint32_t cid = req_local_pages_[l][ci];
                    const KvPage4K& pg = cold_pages_ptr[ci];
                    const float sk = cold_index_[l].scale_k[cid];
                    const float sv = cold_index_[l].scale_v[cid];
                    for (uint32_t t = 0; t < T; ++t) {
                        const float s1 = dot_f32_i8_simd(q_abs.data(), lay_.page_k(pg, t, 0), KVLR) * sk;
                        const float s2 = dot_f32_i8_simd(q_pe, lay_.page_v(pg, t, 0), ROPE) * sv;
                        const float sc = (s1 + s2) * attn_scale;
                        scores[si++] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                }
                for (size_t ht = 0; ht < n_hot; ++ht) {
                    const float s1 = dot_f32_simd(q_abs.data(), hot_ckv_base + ht * KD, KVLR);
                    const float s2 = dot_f32_simd(q_pe, hot_kpe_base + ht * KD, ROPE);
                    const float sc = (s1 + s2) * attn_scale;
                    scores[si++] = sc;
                    if (sc > max_s) max_s = sc;
                }

                float sum_e = 0.0f;
                if (std::isfinite(max_s)) {
                    for (size_t i = 0; i < si; ++i) {
                        scores[i] = std::isfinite(scores[i]) ? std::exp(scores[i] - max_s) : 0.0f;
                        sum_e += scores[i];
                    }
                } else {
                    std::fill(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(si), 0.0f);
                }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                std::fill(o_lat.begin(), o_lat.begin() + KVLR, 0.0f);

                size_t wi = 0;
                for (size_t sp = 0; sp < n_sinks; ++sp) {
                    const KvPage4K& pg = hot_sink_[l][sp];
                    const float sk = sink_scale_k_[l][sp];
                    for (uint32_t t = 0; t < T; ++t) {
                        const float w = scores[wi++] * inv_sum;
                        if (w != 0.0f) accum_weighted_i8_simd(o_lat.data(), w * sk, lay_.page_k(pg, t, 0), KVLR);
                    }
                }
                for (size_t ci = 0; ci < n_cold_fetched; ++ci) {
                    const uint32_t cid = req_local_pages_[l][ci];
                    const KvPage4K& pg = cold_pages_ptr[ci];
                    const float sk = cold_index_[l].scale_k[cid];
                    for (uint32_t t = 0; t < T; ++t) {
                        const float w = scores[wi++] * inv_sum;
                        if (w != 0.0f) accum_weighted_i8_simd(o_lat.data(), w * sk, lay_.page_k(pg, t, 0), KVLR);
                    }
                }
                for (size_t ht = 0; ht < n_hot; ++ht) {
                    const float w = scores[wi++] * inv_sum;
                    if (w != 0.0f) {
                        const float* ck = hot_ckv_base + ht * KD;
                        for (uint32_t j = 0; j < KVLR; ++j) o_lat[j] += w * ck[j];
                    }
                }

                float* oh = mla_out_.data() + static_cast<size_t>(h) * VD;
                if (use_split_kb_vb) {
                    for (uint32_t d = 0; d < VD; ++d) {
                        const size_t r = static_cast<size_t>(h) * VD + d;
                        GgufModel::dequantize_row(*lw.attn_v_b, r, vb_row.data());
                        oh[d] = dot_f32_simd(vb_row.data(), o_lat.data(), KVLR);
                    }
                } else {
                    const size_t v_off = static_cast<size_t>(h) * (NOPE + VD) + NOPE;
                    for (uint32_t d = 0; d < VD; ++d) {
                        GgufModel::dequantize_row(*lw.attn_kv_b, v_off + d, vb_row.data());
                        oh[d] = dot_f32_simd(vb_row.data(), o_lat.data(), KVLR);
                    }
                }
            }
        });

        const size_t out_q8_n = (attn_out_dim + 31) / 32;
        if (mla_out_q8_.size() < out_q8_n) mla_out_q8_.resize(out_q8_n);
        GgufModel::quantize_q8_0(mla_out_.data(), attn_out_dim, mla_out_q8_.data());
        GgufModel::matvec(*lw.wo, nullptr, mla_out_.data(), mla_out_q8_.data(), proj_out_.data(), threads_);
        if (lw.attn_post_norm) {
            GgufModel::rms_norm(proj_out_.data(), *lw.attn_post_norm, cfg_.rms_eps, D, proj_out_.data());
        }
        for (uint32_t i = 0; i < D; ++i) h_tok[i] += proj_out_[i];
        if (lw.is_moe()) {
            model_.forward_moe_residual(l, h_tok, h_norm_.data(), h_q8_.data(),
                                        router_logits_.data(), gate_buf_.data(), up_buf_.data(),
                                        ffn_q8_.data(), moe_exp_out_.data(), proj_out_.data(),
                                        shexp_gate_.data(), shexp_up_.data(), shexp_q8_.data(),
                                        threads_);
        } else {
            model_.forward_ffn_residual(l, h_tok, h_norm_.data(), h_q8_.data(),
                                        gate_buf_.data(), up_buf_.data(), ffn_q8_.data(),
                                        proj_out_.data(), threads_);
        }
    }

    void cpu_eval_layer_single(uint32_t l, const RopeCache& rope, size_t fetched) {
        if (cfg_.is_mla()) {
            cpu_eval_mla_token(l, h_.data(), static_cast<uint32_t>(cur_pos_), fetched, slots_[l % 3]);
            return;
        }
        const uint32_t D = cfg_.d_model;
        const uint32_t NH = lay_.n_heads;
        const uint32_t NKH = lay_.n_kv_heads;
        const uint32_t HD = lay_.head_dim;
        const uint32_t QD = NH * HD;
        const uint32_t KD = lay_.kv_dim;
        const uint32_t T = lay_.tokens_per_page;
        const uint32_t GS = lay_.group_size;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
        const float attn_cap = cfg_.attn_logit_softcap;
        const float inv_attn_cap = (attn_cap > 0.0f) ? (1.0f / attn_cap) : 0.0f;
        const bool use_swa = layer_uses_swa(l);
        const uint32_t swa = cfg_.sliding_window;

        const auto& lw = model_.layer(l);
        GgufModel::rms_norm(h_.data(), *lw.attn_norm, cfg_.rms_eps, D, h_norm_.data());
        GgufModel::quantize_q8_0(h_norm_.data(), D, h_q8_.data());
        GgufModel::matvec(*lw.wq, lw.bq, h_norm_.data(), h_q8_.data(), q_.data(), threads_);
        GgufModel::matvec(*lw.wk, lw.bk, h_norm_.data(), h_q8_.data(), k_.data(), threads_);
        GgufModel::matvec(*lw.wv, lw.bv, h_norm_.data(), h_q8_.data(), v_.data(), threads_);
        if (lw.attn_q_norm) {
            GgufModel::apply_qk_norm(q_.data(), lw.attn_q_norm, cfg_.rms_eps, NH, HD);
        }
        if (lw.attn_k_norm) {
            GgufModel::apply_qk_norm(k_.data(), lw.attn_k_norm, cfg_.rms_eps, NKH, HD);
        }
        GgufModel::apply_rope_cached(q_.data(), NH, HD, rope);
        GgufModel::apply_rope_cached(k_.data(), NKH, HD, rope);

        hot_k_[l].insert(hot_k_[l].end(), k_.begin(), k_.begin() + KD);
        hot_v_[l].insert(hot_v_[l].end(), v_.begin(), v_.begin() + KD);

        const size_t n_sinks = hot_sink_[l].size();
        const size_t n_cold_fetched = fetched;
        const size_t n_hot = (hot_k_[l].size() / KD) - hot_head_tok_;
        const float* hot_k_base = hot_k_[l].data() + hot_head_tok_ * KD;
        const float* hot_v_base = hot_v_[l].data() + hot_head_tok_ * KD;
        const size_t hot_pos0 = (cur_pos_ + 1 >= n_hot) ? (cur_pos_ + 1 - n_hot) : 0;

        parallel_for_chunks(NH, threads_, [&](size_t /*tid*/, size_t qh_beg, size_t qh_end) {
            thread_local std::vector<float> s_sink;
            thread_local std::vector<float> s_cold;
            thread_local std::vector<float> s_hot;
            for (size_t qh_i = qh_beg; qh_i < qh_end; ++qh_i) {
                const uint32_t qh = static_cast<uint32_t>(qh_i);
                const uint32_t kh = qh / GS;
                const float* qv = &q_[qh * HD];

                s_sink.resize(n_sinks * T);
                s_cold.resize(n_cold_fetched * T);
                s_hot.resize(n_hot);

                float max_s = -1e30f;

                for (size_t sp = 0; sp < n_sinks; ++sp) {
                    const KvPage4K& pg = hot_sink_[l][sp];
                    const float sk = sink_scale_k_[l][sp * NKH + kh] * inv_sqrt_hd;
                    for (uint32_t t = 0; t < T; ++t) {
                        const size_t tok_pos = sp * T + t;
                        if (use_swa && cur_pos_ >= tok_pos + swa) {
                            s_sink[sp * T + t] = -1e30f;
                            continue;
                        }
                        float sc = dot_f32_i8_simd(qv, lay_.page_k(pg, t, kh), HD) * sk;
                        if (attn_cap > 0.0f) sc = attn_cap * std::tanh(sc * inv_attn_cap);
                        s_sink[sp * T + t] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                }

                for (size_t ci = 0; ci < n_cold_fetched; ++ci) {
                    const uint32_t cid = req_local_pages_[l][ci];
                    const KvPage4K& pg = slots_[l % 3][ci];
                    const size_t pg_pos0 = cold_index_[l].page_start_pos[cid];
                    const float sk = cold_index_[l].scale_k[static_cast<size_t>(cid) * NKH + kh] * inv_sqrt_hd;
                    for (uint32_t t = 0; t < T; ++t) {
                        if (use_swa && cur_pos_ >= (pg_pos0 + t) + swa) {
                            s_cold[ci * T + t] = -1e30f;
                            continue;
                        }
                        float sc = dot_f32_i8_simd(qv, lay_.page_k(pg, t, kh), HD) * sk;
                        if (attn_cap > 0.0f) sc = attn_cap * std::tanh(sc * inv_attn_cap);
                        s_cold[ci * T + t] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                }

                for (size_t ht = 0; ht < n_hot; ++ht) {
                    const size_t tok_pos = hot_pos0 + ht;
                    if (use_swa && cur_pos_ >= tok_pos + swa) {
                        s_hot[ht] = -1e30f;
                        continue;
                    }
                    const float* hk = hot_k_base + ht * KD + kh * HD;
                    float sc = dot_f32_simd(qv, hk, HD) * inv_sqrt_hd;
                    if (attn_cap > 0.0f) sc = attn_cap * std::tanh(sc * inv_attn_cap);
                    s_hot[ht] = sc;
                    if (sc > max_s) max_s = sc;
                }

                float sum_e = 0.0f;
                for (float& sc : s_sink) { sc = (sc <= -1e29f) ? 0.0f : std::exp(sc - max_s); sum_e += sc; }
                for (float& sc : s_cold) { sc = (sc <= -1e29f) ? 0.0f : std::exp(sc - max_s); sum_e += sc; }
                for (float& sc : s_hot)  { sc = (sc <= -1e29f) ? 0.0f : std::exp(sc - max_s); sum_e += sc; }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

                float* out_head = &attn_out_[qh * HD];
                std::memset(out_head, 0, HD * sizeof(float));

                for (size_t sp = 0; sp < n_sinks; ++sp) {
                    const KvPage4K& pg = hot_sink_[l][sp];
                    const float sv = sink_scale_v_[l][sp * NKH + kh];
                    for (uint32_t t = 0; t < T; ++t) {
                        const float w = s_sink[sp * T + t] * inv_sum;
                        if (w == 0.0f) continue;
                        accum_weighted_i8_simd(out_head, w * sv, lay_.page_v(pg, t, kh), HD);
                    }
                }

                for (size_t ci = 0; ci < n_cold_fetched; ++ci) {
                    const uint32_t cid = req_local_pages_[l][ci];
                    const KvPage4K& pg = slots_[l % 3][ci];
                    const float sv = cold_index_[l].scale_v[static_cast<size_t>(cid) * NKH + kh];
                    for (uint32_t t = 0; t < T; ++t) {
                        const float w = s_cold[ci * T + t] * inv_sum;
                        if (w == 0.0f) continue;
                        accum_weighted_i8_simd(out_head, w * sv, lay_.page_v(pg, t, kh), HD);
                    }
                }

                for (size_t ht = 0; ht < n_hot; ++ht) {
                    const float w = s_hot[ht] * inv_sum;
                    if (w == 0.0f) continue;
                    const float* hv = hot_v_base + ht * KD + kh * HD;
                    for (uint32_t d = 0; d < HD; ++d) {
                        out_head[d] += w * hv[d];
                    }
                }
            }
        });

        GgufModel::quantize_q8_0(attn_out_.data(), QD, h_q8_.data());
        GgufModel::matvec(*lw.wo, nullptr, attn_out_.data(), h_q8_.data(), proj_out_.data(), threads_);
        if (lw.attn_post_norm) {
            GgufModel::rms_norm(proj_out_.data(), *lw.attn_post_norm, cfg_.rms_eps, D, proj_out_.data());
        }
        for (uint32_t i = 0; i < D; ++i) {
            h_[i] += proj_out_[i];
        }
        if (lw.is_moe()) {
            model_.forward_moe_residual(l, h_.data(), h_norm_.data(), h_q8_.data(),
                                        router_logits_.data(), gate_buf_.data(), up_buf_.data(),
                                        ffn_q8_.data(), moe_exp_out_.data(), proj_out_.data(),
                                        shexp_gate_.data(), shexp_up_.data(), shexp_q8_.data(),
                                        threads_);
        } else {
            model_.forward_ffn_residual(l, h_.data(), h_norm_.data(), h_q8_.data(),
                                        gate_buf_.data(), up_buf_.data(), ffn_q8_.data(),
                                        proj_out_.data(), threads_);
        }
    }

    void ensure_prefill_scratch(size_t B) {
        if (B <= prefill_batch_cap_) return;
        prefill_batch_cap_ = B;
        const size_t D = cfg_.d_model;
        if (cfg_.is_mla()) {
            batch_h_.resize(B * D);
            batch_h_norm_.resize(B * D);
            batch_q8_d_.resize(B * (D / 32));
            batch_ropes_.resize(B);
            return;
        }
        const size_t QD = static_cast<size_t>(lay_.n_heads) * lay_.head_dim;
        const size_t max_ffn = std::max({static_cast<size_t>(cfg_.ffn_dim),
                                         static_cast<size_t>(cfg_.expert_ffn_dim),
                                         static_cast<size_t>(cfg_.shared_ffn_dim)});
        const size_t KD = lay_.kv_dim;
        batch_h_.resize(B * D);
        batch_h_norm_.resize(B * D);
        batch_q_.resize(B * QD);
        batch_k_.resize(B * KD);
        batch_v_.resize(B * KD);
        batch_attn_out_.resize(B * QD);
        batch_proj_out_.resize(B * D);
        batch_gate_.resize(B * max_ffn);
        batch_up_.resize(B * max_ffn);
        batch_q8_d_.resize(B * (D / 32));
        batch_q8_wo_.resize(B * (QD / 32));
        batch_q8_ffn_.resize(B * (max_ffn / 32));
        batch_ropes_.resize(B);
    }

    void cpu_prefill_layer_single(uint32_t l, size_t B, uint32_t base_hot, size_t n_cold_fetched) {
        if (cfg_.is_mla()) {
            const uint32_t D = cfg_.d_model;
            for (size_t b = 0; b < B; ++b) {
                cpu_eval_mla_token(l, &batch_h_[b * D], static_cast<uint32_t>(cur_pos_ + b),
                                   n_cold_fetched, slots_[l % 3]);
            }
            return;
        }
        const uint32_t D = cfg_.d_model;
        const uint32_t FFN = cfg_.ffn_dim;
        const uint32_t NH = lay_.n_heads;
        const uint32_t NKH = lay_.n_kv_heads;
        const uint32_t HD = lay_.head_dim;
        const uint32_t QD = NH * HD;
        const uint32_t KD = lay_.kv_dim;
        const uint32_t T = lay_.tokens_per_page;
        const uint32_t GS = lay_.group_size;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
        const float attn_cap = cfg_.attn_logit_softcap;
        const float inv_attn_cap = (attn_cap > 0.0f) ? (1.0f / attn_cap) : 0.0f;
        const bool use_swa = layer_uses_swa(l);
        const uint32_t swa = cfg_.sliding_window;

        const auto& lw = model_.layer(l);
        for (size_t b = 0; b < B; ++b) {
            GgufModel::rms_norm(&batch_h_[b * D], *lw.attn_norm, cfg_.rms_eps, D, &batch_h_norm_[b * D]);
            GgufModel::quantize_q8_0(&batch_h_norm_[b * D], D, &batch_q8_d_[b * (D / 32)]);
        }
        GgufModel::matbatch(*lw.wq, lw.bq, batch_h_norm_.data(), batch_q8_d_.data(), B, batch_q_.data(), threads_);
        GgufModel::matbatch(*lw.wk, lw.bk, batch_h_norm_.data(), batch_q8_d_.data(), B, batch_k_.data(), threads_);
        GgufModel::matbatch(*lw.wv, lw.bv, batch_h_norm_.data(), batch_q8_d_.data(), B, batch_v_.data(), threads_);

        for (size_t b = 0; b < B; ++b) {
            if (lw.attn_q_norm) {
                GgufModel::apply_qk_norm(&batch_q_[b * QD], lw.attn_q_norm, cfg_.rms_eps, NH, HD);
            }
            if (lw.attn_k_norm) {
                GgufModel::apply_qk_norm(&batch_k_[b * KD], lw.attn_k_norm, cfg_.rms_eps, NKH, HD);
            }
            GgufModel::apply_rope_cached(&batch_q_[b * QD], NH, HD, batch_ropes_[b]);
            GgufModel::apply_rope_cached(&batch_k_[b * KD], NKH, HD, batch_ropes_[b]);
        }

        hot_k_[l].insert(hot_k_[l].end(), batch_k_.begin(), batch_k_.begin() + static_cast<std::ptrdiff_t>(B * KD));
        hot_v_[l].insert(hot_v_[l].end(), batch_v_.begin(), batch_v_.begin() + static_cast<std::ptrdiff_t>(B * KD));

        const size_t n_sinks = hot_sink_[l].size();
        const float* hot_k_base = hot_k_[l].data() + hot_head_tok_ * KD;
        const float* hot_v_base = hot_v_[l].data() + hot_head_tok_ * KD;
        const size_t hot_pos0 = (cur_pos_ >= base_hot) ? (cur_pos_ - base_hot) : 0;

        parallel_for_chunks(NH, threads_, [&](size_t /*tid*/, size_t qh_beg, size_t qh_end) {
            thread_local std::vector<float> s_sink;
            thread_local std::vector<float> s_cold;
            thread_local std::vector<float> s_hot;
            s_sink.resize(n_sinks * T);
            s_cold.resize(n_cold_fetched * T);
            s_hot.resize(base_hot + B);
            for (size_t qh_i = qh_beg; qh_i < qh_end; ++qh_i) {
                const uint32_t qh = static_cast<uint32_t>(qh_i);
                const uint32_t kh = qh / GS;
                for (size_t b = 0; b < B; ++b) {
                    const float* qv = &batch_q_[b * QD + qh * HD];
                    const size_t q_pos = cur_pos_ + b;
                    const size_t n_hot_causal = static_cast<size_t>(base_hot) + b + 1;
                    float max_s = -1e30f;

                    for (size_t sp = 0; sp < n_sinks; ++sp) {
                        const KvPage4K& pg = hot_sink_[l][sp];
                        const float sk = sink_scale_k_[l][sp * NKH + kh] * inv_sqrt_hd;
                        for (uint32_t t = 0; t < T; ++t) {
                            const size_t tok_pos = sp * T + t;
                            if (use_swa && q_pos >= tok_pos + swa) {
                                s_sink[sp * T + t] = -1e30f;
                                continue;
                            }
                            float sc = dot_f32_i8_simd(qv, lay_.page_k(pg, t, kh), HD) * sk;
                            if (attn_cap > 0.0f) sc = attn_cap * std::tanh(sc * inv_attn_cap);
                            s_sink[sp * T + t] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                    }
                    for (size_t ci = 0; ci < n_cold_fetched; ++ci) {
                        const uint32_t cid = req_local_pages_[l][ci];
                        const KvPage4K& pg = slots_[l % 3][ci];
                        const size_t pg_pos0 = cold_index_[l].page_start_pos[cid];
                        const float sk = cold_index_[l].scale_k[static_cast<size_t>(cid) * NKH + kh] * inv_sqrt_hd;
                        for (uint32_t t = 0; t < T; ++t) {
                            if (use_swa && q_pos >= (pg_pos0 + t) + swa) {
                                s_cold[ci * T + t] = -1e30f;
                                continue;
                            }
                            float sc = dot_f32_i8_simd(qv, lay_.page_k(pg, t, kh), HD) * sk;
                            if (attn_cap > 0.0f) sc = attn_cap * std::tanh(sc * inv_attn_cap);
                            s_cold[ci * T + t] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                    }
                    for (size_t ht = 0; ht < n_hot_causal; ++ht) {
                        const size_t tok_pos = hot_pos0 + ht;
                        if (use_swa && q_pos >= tok_pos + swa) {
                            s_hot[ht] = -1e30f;
                            continue;
                        }
                        const float* hk = hot_k_base + ht * KD + kh * HD;
                        float sc = dot_f32_simd(qv, hk, HD) * inv_sqrt_hd;
                        if (attn_cap > 0.0f) sc = attn_cap * std::tanh(sc * inv_attn_cap);
                        s_hot[ht] = sc;
                        if (sc > max_s) max_s = sc;
                    }

                    float sum_e = 0.0f;
                    for (size_t i = 0; i < n_sinks * T; ++i) {
                        s_sink[i] = (s_sink[i] <= -1e29f) ? 0.0f : std::exp(s_sink[i] - max_s);
                        sum_e += s_sink[i];
                    }
                    for (size_t i = 0; i < n_cold_fetched * T; ++i) {
                        s_cold[i] = (s_cold[i] <= -1e29f) ? 0.0f : std::exp(s_cold[i] - max_s);
                        sum_e += s_cold[i];
                    }
                    for (size_t ht = 0; ht < n_hot_causal; ++ht) {
                        s_hot[ht] = (s_hot[ht] <= -1e29f) ? 0.0f : std::exp(s_hot[ht] - max_s);
                        sum_e += s_hot[ht];
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

                    float* out_head = &batch_attn_out_[b * QD + qh * HD];
                    std::memset(out_head, 0, HD * sizeof(float));

                    for (size_t sp = 0; sp < n_sinks; ++sp) {
                        const KvPage4K& pg = hot_sink_[l][sp];
                        const float sv = sink_scale_v_[l][sp * NKH + kh];
                        for (uint32_t t = 0; t < T; ++t) {
                            const float w = s_sink[sp * T + t] * inv_sum;
                            if (w == 0.0f) continue;
                            accum_weighted_i8_simd(out_head, w * sv, lay_.page_v(pg, t, kh), HD);
                        }
                    }
                    for (size_t ci = 0; ci < n_cold_fetched; ++ci) {
                        const uint32_t cid = req_local_pages_[l][ci];
                        const KvPage4K& pg = slots_[l % 3][ci];
                        const float sv = cold_index_[l].scale_v[static_cast<size_t>(cid) * NKH + kh];
                        for (uint32_t t = 0; t < T; ++t) {
                            const float w = s_cold[ci * T + t] * inv_sum;
                            if (w == 0.0f) continue;
                            accum_weighted_i8_simd(out_head, w * sv, lay_.page_v(pg, t, kh), HD);
                        }
                    }
                    for (size_t ht = 0; ht < n_hot_causal; ++ht) {
                        const float w = s_hot[ht] * inv_sum;
                        if (w == 0.0f) continue;
                        const float* hv = hot_v_base + ht * KD + kh * HD;
                        for (uint32_t d = 0; d < HD; ++d) {
                            out_head[d] += w * hv[d];
                        }
                    }
                }
            }
        });

        for (size_t b = 0; b < B; ++b) {
            GgufModel::quantize_q8_0(&batch_attn_out_[b * QD], QD, &batch_q8_wo_[b * (QD / 32)]);
        }
        GgufModel::matbatch(*lw.wo, nullptr, batch_attn_out_.data(), batch_q8_wo_.data(), B, batch_proj_out_.data(), threads_);
        for (size_t b = 0; b < B; ++b) {
            if (lw.attn_post_norm) {
                GgufModel::rms_norm(&batch_proj_out_[b * D], *lw.attn_post_norm, cfg_.rms_eps, D, &batch_proj_out_[b * D]);
            }
            for (uint32_t i = 0; i < D; ++i) batch_h_[b * D + i] += batch_proj_out_[b * D + i];
        }
        if (lw.is_moe()) {
            for (size_t b = 0; b < B; ++b) {
                model_.forward_moe_residual(l, &batch_h_[b * D], h_norm_.data(), h_q8_.data(),
                                            router_logits_.data(), gate_buf_.data(), up_buf_.data(),
                                            ffn_q8_.data(), moe_exp_out_.data(), proj_out_.data(),
                                            shexp_gate_.data(), shexp_up_.data(), shexp_q8_.data(),
                                            threads_);
            }
        } else {
            for (size_t b = 0; b < B; ++b) {
                GgufModel::rms_norm(&batch_h_[b * D], *lw.ffn_norm, cfg_.rms_eps, D, &batch_h_norm_[b * D]);
                GgufModel::quantize_q8_0(&batch_h_norm_[b * D], D, &batch_q8_d_[b * (D / 32)]);
            }
            GgufModel::matbatch(*lw.w_gate, nullptr, batch_h_norm_.data(), batch_q8_d_.data(), B, batch_gate_.data(), threads_);
            GgufModel::matbatch(*lw.w_up, nullptr, batch_h_norm_.data(), batch_q8_d_.data(), B, batch_up_.data(), threads_);
            for (size_t b = 0; b < B; ++b) {
                float* gb = &batch_gate_[b * FFN];
                const float* ub = &batch_up_[b * FFN];
                if (cfg_.ffn_geglu) {
                    for (uint32_t i = 0; i < FFN; ++i) {
                        const float g = gb[i];
                        const float t = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                        gb[i] = 0.5f * g * (1.0f + std::tanh(t)) * ub[i];
                    }
                } else {
                    for (uint32_t i = 0; i < FFN; ++i) {
                        const float g = gb[i];
                        gb[i] = (g / (1.0f + std::exp(-g))) * ub[i];
                    }
                }
                GgufModel::quantize_q8_0(gb, FFN, &batch_q8_ffn_[b * (FFN / 32)]);
            }
            GgufModel::matbatch(*lw.w_down, nullptr, batch_gate_.data(), batch_q8_ffn_.data(), B, batch_proj_out_.data(), threads_);
            for (size_t b = 0; b < B; ++b) {
                if (lw.ffn_post_norm) {
                    GgufModel::rms_norm(&batch_proj_out_[b * D], *lw.ffn_post_norm, cfg_.rms_eps, D, &batch_proj_out_[b * D]);
                }
                for (uint32_t i = 0; i < D; ++i) batch_h_[b * D + i] += batch_proj_out_[b * D + i];
            }
        }
    }

    void cpu_prefill_layer_range(uint32_t l_beg, uint32_t l_end, uint32_t start_pos, size_t B, uint32_t base_hot) {
        if (l_beg >= l_end || B == 0) return;
        for (size_t b = 0; b < B; ++b) {
            batch_ropes_[b] = GgufModel::make_rope_cache_for_model(
                cfg_, model_.rope_freqs(), start_pos + static_cast<uint32_t>(b));
        }
        for (uint32_t l = l_beg; l < l_end; ++l) {
            cpu_prefill_layer_single(l, B, base_hot, 0);
        }
    }
    void allocate_workspace() {
        const uint32_t D = cfg_.d_model;
        const uint32_t QD = lay_.n_heads * lay_.head_dim;
        const uint32_t max_ffn = std::max({cfg_.ffn_dim, cfg_.expert_ffn_dim, cfg_.shared_ffn_dim});
        const uint32_t KD = lay_.kv_dim;

        h_.resize(D);
        h_norm_.resize(D);
        q_.resize(QD);
        k_.resize(KD);
        v_.resize(KD);
        attn_out_.resize(QD);
        proj_out_.resize(D);
        gate_buf_.resize(max_ffn);
        up_buf_.resize(max_ffn);
        h_q8_.resize(std::max({D, QD, lay_.n_heads * std::max(lay_.head_dim, cfg_.v_head_dim)}) / 32);
        ffn_q8_.resize(max_ffn / 32);
        if (cfg_.n_experts > 0) {
            router_logits_.resize(cfg_.n_experts);
            moe_exp_out_.resize(D);
            shexp_gate_.resize(cfg_.shared_ffn_dim);
            shexp_up_.resize(cfg_.shared_ffn_dim);
            shexp_q8_.resize(cfg_.shared_ffn_dim / 32);
        }

        tmp_idx_.resize(1, lay_);
        stage_idx_.resize(cfg_.n_layers, lay_);

        hot_sink_.resize(cfg_.n_layers);
        sink_scale_k_.resize(cfg_.n_layers);
        sink_scale_v_.resize(cfg_.n_layers);
        hot_k_.resize(cfg_.n_layers);
        hot_v_.resize(cfg_.n_layers);
        cold_index_.resize(cfg_.n_layers);
        req_local_pages_.resize(cfg_.n_layers);
        req_phys_pages_.resize(cfg_.n_layers);
        ring_inflight_.assign(cfg_.n_layers, false);

        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            cold_index_[l].resize(0, lay_);
        }
        pred_ws_.ensure_capacity(cfg_, max_cold_pages_);
    }

    void pack_oldest_if_needed() {
        const uint32_t T = lay_.tokens_per_page;
        const uint32_t KD = lay_.kv_dim;
        auto n_hot_tok = [&]() -> size_t {
            return (hot_k_[0].size() / KD) - hot_head_tok_;
        };

        while (hot_sink_[0].size() < SINK_PAGES && n_hot_tok() >= T) {
            const size_t head_off = hot_head_tok_ * KD;
            for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
                KvPage4K pg{};
                pack_tokens_to_4k_page(lay_, hot_k_[l].data() + head_off,
                                       hot_v_[l].data() + head_off, pg, tmp_idx_, 0);
                hot_sink_[l].push_back(pg);
                sink_scale_k_[l].insert(
                    sink_scale_k_[l].end(), tmp_idx_.scale_k.begin(), tmp_idx_.scale_k.end());
                sink_scale_v_[l].insert(
                    sink_scale_v_[l].end(), tmp_idx_.scale_v.begin(), tmp_idx_.scale_v.end());
            }
            hot_head_tok_ += T;
        }

        while (hot_sink_[0].size() >= SINK_PAGES &&
               n_hot_tok() >= hot_cap_tokens_ + T) {
            size_t cid = 0;
            bool recycled = false;
            if (cold_pages_ >= effective_cold_cap_) {
                if (in_mem_) {
                    throw std::runtime_error("PagedKvSession exceeded preallocated cold page capacity");
                }
                cid = cold_ring_cursor_ % effective_cold_cap_;
                recycled = true;
            } else {
                cid = cold_pages_;
            }

            const size_t head_off = hot_head_tok_ * KD;
            const uint32_t page_pos0 = static_cast<uint32_t>(cur_pos_ - n_hot_tok());
            for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
                pack_tokens_to_4k_page(lay_, hot_k_[l].data() + head_off,
                                       hot_v_[l].data() + head_off,
                                       write_batch_buf_[l], stage_idx_, l);
            }

            const size_t bytes = static_cast<size_t>(cfg_.n_layers) * sizeof(KvPage4K);
            const uint64_t phys_base = static_cast<uint64_t>(cid) * cfg_.n_layers;
            if (in_mem_) {
                std::memcpy(mem_pool_ + phys_base * sizeof(KvPage4K), write_batch_buf_, bytes);
            } else {
                writer_.pwrite_aligned(write_batch_buf_, bytes, phys_base * sizeof(KvPage4K));
            }

            const size_t NKH = lay_.n_kv_heads;
            const size_t MM_STRIDE = static_cast<size_t>(KD) * 2;
            for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
                if (cold_index_[l].n_pages <= cid) {
                    cold_index_[l].resize(cid + 1, lay_);
                }
                std::memcpy(&cold_index_[l].scale_k[cid * NKH],
                            &stage_idx_.scale_k[static_cast<size_t>(l) * NKH],
                            NKH * sizeof(float));
                std::memcpy(&cold_index_[l].scale_v[cid * NKH],
                            &stage_idx_.scale_v[static_cast<size_t>(l) * NKH],
                            NKH * sizeof(float));
                cold_index_[l].page_start_pos[cid] = page_pos0;
                std::memcpy(&cold_index_[l].k_minmax[cid * MM_STRIDE],
                            &stage_idx_.k_minmax[static_cast<size_t>(l) * MM_STRIDE],
                            MM_STRIDE * sizeof(int8_t));
            }
            if (recycled) {
                ++cold_ring_cursor_;
            } else {
                ++cold_pages_;
            }
            hot_head_tok_ += T;
        }

        const size_t compact_thresh = std::max<size_t>(256, hot_cap_tokens_);
        if (hot_head_tok_ >= compact_thresh) {
            const size_t drop_elems = hot_head_tok_ * KD;
            for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
                hot_k_[l].erase(hot_k_[l].begin(),
                                hot_k_[l].begin() + static_cast<std::ptrdiff_t>(drop_elems));
                hot_v_[l].erase(hot_v_[l].begin(),
                                hot_v_[l].begin() + static_cast<std::ptrdiff_t>(drop_elems));
            }
            hot_head_tok_ = 0;
        }
    }

    void cleanup() {
        rings_[0].reset();
        rings_[1].reset();
        if (metal_.is_active()) {
            metal_.unregister_cold_slots();
            metal_.reset_kv();
        }
        if (!in_mem_) {
            writer_.close_and_unlink();
            if (!spill_path_.empty()) {
                std::error_code ec;
                std::filesystem::remove(spill_path_, ec);
            }
        } else {
            writer_.close();
        }
        free_aligned_pages(write_batch_buf_);
        write_batch_buf_ = nullptr;
        for (int s = 0; s < 3; ++s) {
            free_aligned_pages(slots_[s]);
            slots_[s] = nullptr;
        }
        free_aligned_pages(mem_pool_);
        mem_pool_ = nullptr;
    }

    const GgufModel& model_;
    ModelConfig cfg_{};
    KvPageLayout lay_{};
    EngineOptions opts_{};
    int threads_ = 4;

    size_t hot_cap_tokens_ = 256;
    size_t max_cold_pages_ = 256;
    size_t effective_cold_cap_ = 0;
    size_t cold_ring_cursor_ = 0;
    size_t top_k_pages_ = 32;
    std::string spill_path_;
    bool in_mem_ = false;

    DirectPageWriter writer_;
    uint8_t* mem_pool_ = nullptr;
    size_t mem_cap_pages_ = 0;
    KvPage4K* write_batch_buf_ = nullptr;
    KvPage4K* slots_[3] = {nullptr, nullptr, nullptr};
    std::unique_ptr<KvIoEngine> rings_[2];

    PredictorWorkspace pred_ws_;
    LayerPageIndex tmp_idx_;
    LayerPageIndex stage_idx_;
    std::vector<std::vector<KvPage4K>> hot_sink_;
    std::vector<std::vector<float>> sink_scale_k_;
    std::vector<std::vector<float>> sink_scale_v_;
    std::vector<std::vector<float>> hot_k_;
    std::vector<std::vector<float>> hot_v_;
    std::vector<LayerPageIndex> cold_index_;

    std::vector<std::vector<uint32_t>> req_local_pages_;
    std::vector<std::vector<uint64_t>> req_phys_pages_;
    std::vector<bool> ring_inflight_;

    std::vector<float> h_;
    std::vector<float> h_norm_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> proj_out_;
    std::vector<float> gate_buf_;
    std::vector<float> up_buf_;
    std::vector<BlockQ8_0> h_q8_;
    std::vector<BlockQ8_0> ffn_q8_;
    std::vector<float> router_logits_;
    std::vector<float> moe_exp_out_;
    std::vector<float> shexp_gate_;
    std::vector<float> shexp_up_;
    std::vector<BlockQ8_0> shexp_q8_;

    MetalLlmBackend metal_;
    std::vector<float> gathered_sk_;
    std::vector<float> gathered_sv_;
    std::vector<uint32_t> gathered_cold_pos_;

    size_t prefill_batch_cap_ = 0;
    std::vector<float> batch_h_;
    std::vector<float> batch_h_norm_;
    std::vector<float> batch_q_;
    std::vector<float> batch_k_;
    std::vector<float> batch_v_;
    std::vector<float> batch_attn_out_;
    std::vector<float> batch_proj_out_;
    std::vector<float> batch_gate_;
    std::vector<float> batch_up_;
    std::vector<BlockQ8_0> batch_q8_d_;
    std::vector<BlockQ8_0> batch_q8_wo_;
    std::vector<BlockQ8_0> batch_q8_ffn_;
    std::vector<RopeCache> batch_ropes_;
    std::vector<uint32_t> batch_pred_last_;
    std::vector<uint32_t> batch_pred_first_;
    std::vector<float> mla_q_all_;
    std::vector<float> mla_q_lat_;
    std::vector<BlockQ8_0> mla_q_lat_q8_;
    std::vector<float> mla_kv_a_;
    std::vector<float> mla_c_kv_pad_;
    std::vector<float> mla_k_pe_pad_;
    std::vector<float> mla_out_;
    std::vector<BlockQ8_0> mla_out_q8_;

    size_t cur_pos_ = 0;
    size_t cold_pages_ = 0;
    size_t hot_head_tok_ = 0;
    uint64_t total_decode_ns_ = 0;
    uint64_t total_io_wait_ns_ = 0;
    size_t eval_tokens_ = 0;
    uint64_t prefix_hits_ = 0;
    uint64_t prefix_misses_ = 0;
};

class ChatSession {
public:
    explicit ChatSession(const GgufModel& model, EngineOptions opts = {})
        : model_(model),
          opts_(std::move(opts)),
          paged_(std::make_unique<PagedKvSession>(model_, opts_)) {}

    ~ChatSession() = default;

    ChatSession(const ChatSession&) = delete;
    ChatSession& operator=(const ChatSession&) = delete;

    ChatCompletionResult generate_turn(const std::vector<ChatMessage>& messages,
                                       const SamplingParams& sp = {},
                                       const std::function<bool(const std::string&)>& on_delta = nullptr) {
        ChatCompletionResult res;
        if (opts_.ctx_tokens <= 1) {
            res.error = "ctx_tokens must be > 1";
            res.error_status = 400;
            return res;
        }

        const std::string prompt = model_.format_chat_prompt(messages, true);
        std::vector<int32_t> prompt_tokens = model_.encode(prompt);
        if (prompt_tokens.empty()) {
            if (model_.bos_token_id() >= 0) {
                prompt_tokens.push_back(model_.bos_token_id());
            } else if (model_.config().vocab_size > 0) {
                prompt_tokens.push_back(0);
            } else {
                res.error = "Empty prompt and empty vocabulary";
                res.error_status = 400;
                return res;
            }
        }

        if (prompt_tokens.size() >= opts_.ctx_tokens) {
            const size_t keep = (opts_.ctx_tokens > 16)
                                    ? (opts_.ctx_tokens - 16)
                                    : std::max<size_t>(1, opts_.ctx_tokens / 2);
            prompt_tokens.erase(
                prompt_tokens.begin(),
                prompt_tokens.end() - static_cast<std::ptrdiff_t>(keep));
        }

        std::vector<int32_t> suffix;
        if (!cached_tokens_.empty() &&
            prompt_tokens.size() > cached_tokens_.size() &&
            std::equal(cached_tokens_.begin(), cached_tokens_.end(), prompt_tokens.begin())) {
            suffix.assign(
                prompt_tokens.begin() + static_cast<std::ptrdiff_t>(cached_tokens_.size()),
                prompt_tokens.end());
            prefix_hits_ += cached_tokens_.size();
            prefix_misses_ += suffix.size();
        } else {
            clear();
            suffix = prompt_tokens;
            prefix_misses_ += prompt_tokens.size();
        }

        struct TurnRollbackGuard {
            ChatSession* self = nullptr;
            bool committed = false;
            ~TurnRollbackGuard() {
                if (!committed && self) {
                    try {
                        self->clear();
                    } catch (...) {
                    }
                }
            }
        } rollback_guard{this};

        const uint64_t t_pf0 = now_ns();
        std::vector<float> logits;
        paged_->set_prefix_counters(prefix_hits_, prefix_misses_);
        paged_->prefill(suffix, &logits);
        const uint64_t pf_ns = now_ns() - t_pf0;
        res.prefill_ms = static_cast<double>(pf_ns) / 1e6;
        res.prefill_tokens_per_sec =
            (pf_ns > 0 && !suffix.empty())
                ? (static_cast<double>(suffix.size()) * 1e9 / static_cast<double>(pf_ns))
                : 0.0;
        res.compute_backend_name = stats().compute_backend_name;

        res.prompt_tokens = prompt_tokens.size();
        res.finish_reason = "stop";

        const size_t cur_pos = paged_->current_pos();
        const size_t avail_ctx = (opts_.ctx_tokens > cur_pos) ? (opts_.ctx_tokens - cur_pos) : 0;
        const size_t max_gen = (sp.max_tokens > 0)
                                   ? std::min<size_t>(static_cast<size_t>(sp.max_tokens), avail_ctx)
                                   : 0;

        std::mt19937_64 rng(sp.seed != 0 ? sp.seed : std::random_device{}());
        Utf8StreamDecoder utf8;
        std::vector<int32_t> recent_tokens = prompt_tokens;
        std::vector<int32_t> generated_tokens;
        size_t evaluated_gen_tokens = 0;

        const uint64_t t_gen0 = now_ns();
        while (generated_tokens.size() < max_gen) {
            const int32_t next_tok = GgufModel::sample_logits(logits, recent_tokens, sp, rng);
            if (next_tok < 0 || model_.is_stop_token(next_tok)) {
                res.finish_reason = "stop";
                break;
            }

            generated_tokens.push_back(next_tok);
            recent_tokens.push_back(next_tok);

            const std::string piece = model_.decode_token(next_tok, /*skip_special=*/true);
            const std::string chunk = utf8.push(piece);
            if (!chunk.empty()) {
                res.text += chunk;
                if (on_delta && !on_delta(chunk)) {
                    res.finish_reason = "abort";
                    break;
                }
            }

            if (generated_tokens.size() >= max_gen) {
                res.finish_reason = "length";
                break;
            }

            paged_->eval_token(next_tok, &logits);
            evaluated_gen_tokens = generated_tokens.size();
        }

        const std::string tail = utf8.flush();
        if (!tail.empty()) {
            res.text += tail;
            if (on_delta && res.finish_reason != "abort") {
                if (!on_delta(tail)) {
                    res.finish_reason = "abort";
                }
            }
        }

        const uint64_t gen_ns = now_ns() - t_gen0;
        total_gen_tokens_ += generated_tokens.size();
        total_gen_ns_ += gen_ns;

        res.completion_tokens = generated_tokens.size();
        res.tokens_per_sec =
            (gen_ns > 0)
                ? (static_cast<double>(generated_tokens.size()) * 1e9 / static_cast<double>(gen_ns))
                : 0.0;

        cached_tokens_ = prompt_tokens;
        cached_tokens_.insert(
            cached_tokens_.end(),
            generated_tokens.begin(),
            generated_tokens.begin() + static_cast<std::ptrdiff_t>(evaluated_gen_tokens));
        rollback_guard.committed = true;

        paged_->set_prefix_counters(prefix_hits_, prefix_misses_);
        return res;
    }

    void clear() {
        cached_tokens_.clear();
        paged_->clear();
    }

    SessionStats stats() const {
        SessionStats s = paged_->stats();
        s.kv_prefix_hits = prefix_hits_;
        s.kv_prefix_misses = prefix_misses_;
        const uint64_t tot = prefix_hits_ + prefix_misses_;
        s.kv_hit_rate_pct =
            tot ? (100.0 * static_cast<double>(prefix_hits_) / static_cast<double>(tot)) : 100.0;
        return s;
    }

    const EngineOptions& options() const { return opts_; }

private:
    const GgufModel& model_;
    EngineOptions opts_{};
    std::unique_ptr<PagedKvSession> paged_;
    std::vector<int32_t> cached_tokens_;
    uint64_t prefix_hits_ = 0;
    uint64_t prefix_misses_ = 0;
    uint64_t total_gen_tokens_ = 0;
    uint64_t total_gen_ns_ = 0;
};

class ServeEngine {
public:
    explicit ServeEngine(const GgufModel& model, EngineOptions opts = {})
        : opts_(std::move(opts)),
          chat_(std::make_unique<ChatSession>(model, opts_)) {
        const SessionStats init_cs = chat_->stats();
        io_backend_name_ = init_cs.io_backend_name;
        cache_mode_ = init_cs.cache_mode;
        compute_backend_name_ = init_cs.compute_backend_name;
        publish_health_stats_locked();
    }

    ~ServeEngine() = default;

    ServeEngine(const ServeEngine&) = delete;
    ServeEngine& operator=(const ServeEngine&) = delete;

    ChatCompletionResult generate_chat(
        const std::vector<ChatMessage>& messages,
        const SamplingParams& sp = {},
        const std::function<bool(const std::string&)>& on_delta = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        c_slot_busy_.store(true, std::memory_order_release);
        h_active_requests_.store(1, std::memory_order_release);
        struct HealthPublishGuard {
            ServeEngine* self;
            ~HealthPublishGuard() {
                self->c_slot_busy_.store(false, std::memory_order_release);
                self->h_active_requests_.store(0, std::memory_order_release);
                self->publish_health_stats_locked();
            }
        } pub_guard{this};
        try {
            ChatCompletionResult r = chat_->generate_turn(messages, sp, on_delta);
            c_slot_prompt_.store(r.prompt_tokens, std::memory_order_relaxed);
            c_slot_gen_.store(r.completion_tokens, std::memory_order_relaxed);
            c_slot_pos_.store(r.prompt_tokens + r.completion_tokens, std::memory_order_relaxed);
            return r;
        } catch (const SessionWriteLimitError& ex) {
            ChatCompletionResult err;
            err.error = ex.what();
            err.error_status = 507;
            return err;
        } catch (const std::exception& ex) {
            ChatCompletionResult err;
            err.error = ex.what();
            const std::string_view msg(err.error);
            const bool storage_err =
                msg.find("quota") != std::string_view::npos ||
                msg.find("Insufficient free disk space") != std::string_view::npos;
            err.error_status = storage_err ? 507 : 500;
            return err;
        }
    }

    SessionStats health_stats() const {
        SessionStats s;
        s.total_tokens = h_total_tokens_.load(std::memory_order_relaxed);
        s.active_ram_tokens = h_active_ram_tokens_.load(std::memory_order_relaxed);
        s.ram_bytes = h_ram_bytes_.load(std::memory_order_relaxed);
        s.ssd_cold_pages = h_nvme_pages_.load(std::memory_order_relaxed);
        s.ssd_bytes = h_nvme_bytes_.load(std::memory_order_relaxed);
        s.io_wait_pct = h_io_wait_pct_.load(std::memory_order_relaxed);
        s.tokens_per_sec = h_tps_.load(std::memory_order_relaxed);
        s.kv_prefix_hits = h_prefix_hits_.load(std::memory_order_relaxed);
        s.kv_prefix_misses = h_prefix_misses_.load(std::memory_order_relaxed);
        s.kv_hit_rate_pct = h_hit_rate_.load(std::memory_order_relaxed);
        s.session_tbw_bytes = get_session_written_bytes();
        s.session_tbw_limit_bytes = get_session_write_limit_bytes();
        s.active_requests = h_active_requests_.load(std::memory_order_relaxed);
        s.max_parallel_slots = 1;
        s.io_backend_name = io_backend_name_;
        s.cache_mode = cache_mode_;
        s.compute_backend_name = compute_backend_name_;
        s.edition = kEditionName;
        return s;
    }

    std::vector<ServeSlotStatus> slot_statuses() const {
        ServeSlotStatus st;
        st.id = 0;
        st.is_processing = c_slot_busy_.load(std::memory_order_acquire);
        st.seq_id = 0;
        st.n_ctx = opts_.ctx_tokens;
        st.pos = c_slot_pos_.load(std::memory_order_relaxed);
        st.prompt_tokens = c_slot_prompt_.load(std::memory_order_relaxed);
        st.generated_tokens = c_slot_gen_.load(std::memory_order_relaxed);
        return {st};
    }

    const EngineOptions& options() const { return opts_; }

private:
    void publish_health_stats_locked() {
        const SessionStats cs = chat_->stats();
        h_total_tokens_.store(cs.total_tokens, std::memory_order_relaxed);
        h_active_ram_tokens_.store(cs.active_ram_tokens, std::memory_order_relaxed);
        h_ram_bytes_.store(cs.ram_bytes, std::memory_order_relaxed);
        h_nvme_pages_.store(cs.ssd_cold_pages, std::memory_order_relaxed);
        h_nvme_bytes_.store(cs.ssd_bytes, std::memory_order_relaxed);
        h_io_wait_pct_.store(cs.io_wait_pct, std::memory_order_relaxed);
        h_tps_.store(cs.tokens_per_sec, std::memory_order_relaxed);
        h_prefix_hits_.store(cs.kv_prefix_hits, std::memory_order_relaxed);
        h_prefix_misses_.store(cs.kv_prefix_misses, std::memory_order_relaxed);
        h_hit_rate_.store(cs.kv_hit_rate_pct, std::memory_order_relaxed);
    }

    EngineOptions opts_{};
    std::string io_backend_name_;
    std::string cache_mode_;
    std::string compute_backend_name_;
    std::atomic<size_t> h_total_tokens_{0};
    std::atomic<size_t> h_active_ram_tokens_{0};
    std::atomic<size_t> h_ram_bytes_{0};
    std::atomic<size_t> h_nvme_pages_{0};
    std::atomic<size_t> h_nvme_bytes_{0};
    std::atomic<uint64_t> h_prefix_hits_{0};
    std::atomic<uint64_t> h_prefix_misses_{0};
    std::atomic<size_t> h_active_requests_{0};
    std::atomic<double> h_io_wait_pct_{0.0};
    std::atomic<double> h_tps_{0.0};
    std::atomic<double> h_hit_rate_{100.0};

    mutable std::mutex mu_;
    std::unique_ptr<ChatSession> chat_;
    std::atomic<bool> c_slot_busy_{false};
    std::atomic<size_t> c_slot_pos_{0};
    std::atomic<size_t> c_slot_prompt_{0};
    std::atomic<size_t> c_slot_gen_{0};
};

} // namespace offram

#endif // OFFRAM_ENGINE_HPP
