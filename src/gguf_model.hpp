#pragma once

#include "offram_parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace offram {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ4_XS  = 23,
    BF16    = 30,
    MXFP4   = 39,
};

struct TensorView {
    std::string name;
    GgmlType type = GgmlType::F32;
    uint64_t ne0 = 1; // Innermost contiguous dimension (in_features)
    uint64_t ne1 = 1; // Outer dimension (out_features per expert if ne2 > 1)
    uint64_t ne2 = 1; // Expert count for 3D stacked MoE tensors
    uint64_t ne3 = 1;
    const void* data = nullptr;
    size_t byte_size = 0;

    TensorView() = default;
    TensorView(std::string n, GgmlType t, uint64_t d0, uint64_t d1,
               const void* ptr, size_t bytes)
        : name(std::move(n)), type(t), ne0(d0), ne1(d1), ne2(1), ne3(1),
          data(ptr), byte_size(bytes) {}
    TensorView(std::string n, GgmlType t, uint64_t d0, uint64_t d1,
               uint64_t d2, uint64_t d3, const void* ptr, size_t bytes)
        : name(std::move(n)), type(t), ne0(d0), ne1(d1), ne2(d2), ne3(d3),
          data(ptr), byte_size(bytes) {}

    TensorView slice_2d(uint64_t idx2, size_t row_bytes) const {
        const size_t expert_bytes = static_cast<size_t>(ne1) * row_bytes;
        return TensorView(name, type, ne0, ne1, 1, 1,
                          static_cast<const uint8_t*>(data) + idx2 * expert_bytes,
                          expert_bytes);
    }
};

struct ModelConfig {
    std::string arch;
    std::string model_name;
    std::string chat_template;
    std::string tokenizer_model;
    uint32_t file_type = 0;
    uint64_t file_size_bytes = 0;
    uint32_t n_layers = 0;
    uint32_t d_model = 0;
    uint32_t ffn_dim = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t q_dim = 0;
    uint32_t kv_dim = 0;
    uint32_t vocab_size = 0;
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool rope_neox = true; // true: half-split [i, i+half]; false: adjacent pairs [2*i, 2*i+1]
    uint32_t rope_dim = 0; // <arch>.rope.dimension_count (defaults to head_dim)
    float rope_freq_scale = 1.0f;
    float rope_attn_factor = 1.0f;
    uint32_t rope_orig_ctx = 0;
    std::string rope_scaling_type; // "", "none", "linear", "yarn", "llama3"
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_ext_factor = -1.0f;
    float yarn_log_mul = 0.0f;
    uint32_t sliding_window = 0;
    float embd_scale = 1.0f;
    bool ffn_geglu = false;
    float attn_logit_softcap = 0.0f;
    float final_logit_softcap = 0.0f;
    // MoE parameters (0 when purely dense)
    uint32_t n_experts = 0;
    uint32_t n_experts_used = 0;
    uint32_t expert_ffn_dim = 0;
    uint32_t n_shared_experts = 0;
    uint32_t shared_ffn_dim = 0;
    uint32_t expert_gating_func = 1; // 1 = softmax, 2 = sigmoid
    bool expert_weights_norm = false;
    float expert_weights_scale = 1.0f;
    // DeepSeek MLA parameters (active when kv_lora_rank > 0)
    uint32_t kv_lora_rank = 0;
    uint32_t q_lora_rank = 0;
    uint32_t qk_nope_head_dim = 0;
    uint32_t qk_rope_head_dim = 0;
    uint32_t v_head_dim = 0;
    uint32_t leading_dense_block_count = 0;

    bool is_mla() const { return kv_lora_rank > 0; }

    bool layer_uses_swa(uint32_t l) const {
        if (sliding_window == 0) return false;
        if (arch == "gemma2") return (l % 2u) == 0u;
        if (arch == "gemma3" || arch == "gemma3n") return ((l + 1u) % 6u) != 0u;
        return true;
    }

    float effective_rope_mscale() const {
        const bool use_yarn = (rope_scaling_type == "yarn" && rope_orig_ctx > 0 &&
                               rope_theta > 1.0f &&
                               rope_freq_scale > 0.0f && rope_freq_scale < 1.0f);
        float mscale = rope_attn_factor;
        if (use_yarn) {
            const float scale = 1.0f / rope_freq_scale;
            const float ext = (yarn_ext_factor >= 0.0f) ? yarn_ext_factor : 1.0f;
            const float log_mul = (yarn_log_mul != 0.0f) ? yarn_log_mul : 0.1f;
            mscale *= (1.0f + log_mul * std::log(scale)) * ext + (1.0f - ext);
        }
        return mscale;
    }
};

struct GgufSummary {
    std::string path;
    std::string arch;
    std::string model_name;
    std::string quant_name;
    uint64_t file_size_bytes = 0;
    uint32_t n_layers = 0;
    uint32_t d_model = 0;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

enum class ChatTemplateKind {
    CHATML,
    LLAMA3,
    GEMMA,
    MISTRAL,
    GENERIC,
};

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float repeat_penalty = 1.1f;
    uint64_t seed = 0;
    int max_tokens = 512;
};

class Utf8StreamDecoder {
public:
    std::string push(std::string_view raw_bytes) {
        buf_.append(raw_bytes);
        std::string out;
        out.reserve(buf_.size());
        size_t i = 0;
        const size_t n = buf_.size();
        while (i < n) {
            const unsigned char b0 = static_cast<unsigned char>(buf_[i]);
            if (b0 < 0x80) {
                out.push_back(static_cast<char>(b0));
                ++i;
            } else if (b0 >= 0xC2 && b0 <= 0xDF) {
                if (i + 2 > n) break;
                const unsigned char b1 = static_cast<unsigned char>(buf_[i + 1]);
                if ((b1 & 0xC0) == 0x80) {
                    out.append(buf_, i, 2);
                    i += 2;
                } else {
                    out.append("\xEF\xBF\xBD");
                    ++i;
                }
            } else if (b0 >= 0xE0 && b0 <= 0xEF) {
                if (i + 1 < n) {
                    const unsigned char b1 = static_cast<unsigned char>(buf_[i + 1]);
                    const bool valid_b1 = (b0 == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                                        : (b0 == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                                       : ((b1 & 0xC0) == 0x80);
                    if (!valid_b1) {
                        out.append("\xEF\xBF\xBD");
                        ++i;
                        continue;
                    }
                }
                if (i + 3 > n) break;
                const unsigned char b2 = static_cast<unsigned char>(buf_[i + 2]);
                if ((b2 & 0xC0) == 0x80) {
                    out.append(buf_, i, 3);
                    i += 3;
                } else {
                    out.append("\xEF\xBF\xBD");
                    i += 2;
                }
            } else if (b0 >= 0xF0 && b0 <= 0xF4) {
                if (i + 1 < n) {
                    const unsigned char b1 = static_cast<unsigned char>(buf_[i + 1]);
                    const bool valid_b1 = (b0 == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                                        : (b0 == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                                                       : ((b1 & 0xC0) == 0x80);
                    if (!valid_b1) {
                        out.append("\xEF\xBF\xBD");
                        ++i;
                        continue;
                    }
                }
                if (i + 2 < n) {
                    const unsigned char b2 = static_cast<unsigned char>(buf_[i + 2]);
                    if ((b2 & 0xC0) != 0x80) {
                        out.append("\xEF\xBF\xBD");
                        i += 2;
                        continue;
                    }
                }
                if (i + 4 > n) break;
                const unsigned char b3 = static_cast<unsigned char>(buf_[i + 3]);
                if ((b3 & 0xC0) == 0x80) {
                    out.append(buf_, i, 4);
                    i += 4;
                } else {
                    out.append("\xEF\xBF\xBD");
                    i += 3;
                }
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
        }
        buf_.erase(0, i);
        return out;
    }

    std::string flush() {
        if (buf_.empty()) return {};
        buf_.clear();
        return "\xEF\xBF\xBD";
    }

private:
    std::string buf_;
};

struct LayerWeights {
    const TensorView* attn_norm = nullptr;
    const TensorView* attn_q_norm = nullptr;
    const TensorView* attn_k_norm = nullptr;
    const TensorView* attn_post_norm = nullptr;
    const TensorView* wq = nullptr;
    const TensorView* bq = nullptr;
    const TensorView* wk = nullptr;
    const TensorView* bk = nullptr;
    const TensorView* wv = nullptr;
    const TensorView* bv = nullptr;
    const TensorView* wo = nullptr;
    // DeepSeek MLA weights (active when attn_kv_a_mqa != nullptr)
    const TensorView* attn_q_a = nullptr;
    const TensorView* attn_q_a_norm = nullptr;
    const TensorView* attn_q_b = nullptr;
    const TensorView* attn_kv_a_mqa = nullptr;
    const TensorView* attn_kv_a_norm = nullptr;
    const TensorView* attn_kv_b = nullptr;
    const TensorView* attn_k_b = nullptr;
    const TensorView* attn_v_b = nullptr;
    const TensorView* ffn_norm = nullptr;
    const TensorView* ffn_post_norm = nullptr;
    const TensorView* w_gate = nullptr;
    const TensorView* w_up = nullptr;
    const TensorView* w_down = nullptr;
    // MoE router & experts (active when ffn_gate_inp != nullptr)
    const TensorView* ffn_gate_inp = nullptr;
    const TensorView* ffn_gate_inp_b = nullptr;
    const TensorView* ffn_gate_exps = nullptr;
    const TensorView* ffn_up_exps = nullptr;
    const TensorView* ffn_down_exps = nullptr;
    std::vector<const TensorView*> ffn_gate_split;
    std::vector<const TensorView*> ffn_up_split;
    std::vector<const TensorView*> ffn_down_split;
    const TensorView* ffn_gate_shexp = nullptr;
    const TensorView* ffn_up_shexp = nullptr;
    const TensorView* ffn_down_shexp = nullptr;
    const TensorView* ffn_gate_inp_shexp = nullptr;

    bool is_moe() const { return ffn_gate_inp != nullptr; }
};

// Pre-quantized Q8_0 activation block with split 16-element sums for fast AVX2 Q4_0, Q8_0, and Q6_K kernels
struct BlockQ8_0 {
    float d;
    int16_t isum_lo; // sum(qs[0..15])
    int16_t isum_hi; // sum(qs[16..31])
    int8_t qs[32];

    int32_t isum() const { return static_cast<int32_t>(isum_lo) + static_cast<int32_t>(isum_hi); }
};

// Precomputed RoPE (cos, sin) table for a single token position (avoids recomputing pow/sin/cos across all layers)
struct RopeCache {
    std::vector<float> cos_val;
    std::vector<float> sin_val;
    bool neox = true;
};

// Auto-discovers first `*.gguf` file in `./models` if `cli_path` is empty.
std::string resolve_gguf_model_path(const std::string& cli_path);

class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel();

    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;

    void load(const std::string& gguf_path);
    static GgufSummary inspect_gguf_file(const std::string& path);

    void init_vocab_for_test(std::vector<std::string> vocab,
                             std::vector<std::string> merges,
                             int32_t bos_id = -1,
                             int32_t eos_id = -1,
                             int32_t eot_id = -1,
                             std::string chat_template = "",
                             std::string tokenizer_model = "gpt2");

    // Zero-disk-I/O test initializer for in-RAM unit checks (`make check` on macOS).
    void init_synthetic_for_test(const ModelConfig& cfg,
                                 std::unordered_map<std::string, TensorView> tensors) {
        cfg_ = cfg;
        if (cfg_.head_dim == 0 && cfg_.n_heads > 0) cfg_.head_dim = cfg_.d_model / cfg_.n_heads;
        if (cfg_.q_dim == 0) cfg_.q_dim = cfg_.n_heads * cfg_.head_dim;
        if (cfg_.kv_dim == 0) cfg_.kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
        if (cfg_.rope_dim == 0) cfg_.rope_dim = cfg_.head_dim;
        tensors_ = std::move(tensors);
        auto get_opt = [&](const std::string& name) -> const TensorView* {
            auto it = tensors_.find(name);
            return (it != tensors_.end()) ? &it->second : nullptr;
        };
        token_embd_ = get_opt("token_embd.weight");
        output_norm_ = get_opt("output_norm.weight");
        output_head_ = get_opt("output.weight");
        if (!output_head_) output_head_ = token_embd_;
        rope_freqs_ = get_opt("rope_freqs.weight");
        real_vocab_size_ = vocab_.empty() ? static_cast<size_t>(cfg_.vocab_size) : vocab_.size();
        layers_.assign(cfg_.n_layers, LayerWeights{});
        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerWeights& lw = layers_[l];
            lw.attn_norm = get_opt(p + "attn_norm.weight");
            lw.attn_q_norm = get_opt(p + "attn_q_norm.weight");
            lw.attn_k_norm = get_opt(p + "attn_k_norm.weight");
            lw.attn_post_norm = get_opt(p + "post_attention_norm.weight");
            if (!lw.attn_post_norm) lw.attn_post_norm = get_opt(p + "attn_post_norm.weight");
            lw.wq = get_opt(p + "attn_q.weight");
            lw.bq = get_opt(p + "attn_q.bias");
            lw.wk = get_opt(p + "attn_k.weight");
            lw.bk = get_opt(p + "attn_k.bias");
            lw.wv = get_opt(p + "attn_v.weight");
            lw.bv = get_opt(p + "attn_v.bias");
            lw.wo = get_opt(p + "attn_output.weight");
            lw.attn_q_a = get_opt(p + "attn_q_a.weight");
            lw.attn_q_a_norm = get_opt(p + "attn_q_a_norm.weight");
            lw.attn_q_b = get_opt(p + "attn_q_b.weight");
            lw.attn_kv_a_mqa = get_opt(p + "attn_kv_a_mqa.weight");
            lw.attn_kv_a_norm = get_opt(p + "attn_kv_a_norm.weight");
            lw.attn_kv_b = get_opt(p + "attn_kv_b.weight");
            lw.attn_k_b = get_opt(p + "attn_k_b.weight");
            lw.attn_v_b = get_opt(p + "attn_v_b.weight");
            lw.ffn_norm = get_opt(p + "ffn_norm.weight");
            lw.ffn_post_norm = get_opt(p + "post_ffw_norm.weight");
            if (!lw.ffn_post_norm) lw.ffn_post_norm = get_opt(p + "ffn_post_norm.weight");
            lw.w_gate = get_opt(p + "ffn_gate.weight");
            lw.w_up = get_opt(p + "ffn_up.weight");
            lw.w_down = get_opt(p + "ffn_down.weight");
            lw.ffn_gate_inp = get_opt(p + "ffn_gate_inp.weight");
            lw.ffn_gate_inp_b = get_opt(p + "ffn_gate_inp.bias");
            if (!lw.ffn_gate_inp_b) lw.ffn_gate_inp_b = get_opt(p + "exp_probs_b.bias");
            lw.ffn_gate_exps = get_opt(p + "ffn_gate_exps.weight");
            lw.ffn_up_exps = get_opt(p + "ffn_up_exps.weight");
            lw.ffn_down_exps = get_opt(p + "ffn_down_exps.weight");
            lw.ffn_gate_shexp = get_opt(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp = get_opt(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp = get_opt(p + "ffn_down_shexp.weight");
            lw.ffn_gate_inp_shexp = get_opt(p + "ffn_gate_inp_shexp.weight");
        }
    }

    const ModelConfig& config() const { return cfg_; }
    size_t vocab_token_count() const { return real_vocab_size_; }
    const LayerWeights& layer(size_t l) const { return layers_.at(l); }
    const TensorView* token_embd() const { return token_embd_; }
    const TensorView* output_norm() const { return output_norm_; }
    const TensorView* output_head() const { return output_head_; }
    const TensorView* rope_freqs() const { return rope_freqs_; }
    const void* mapped_base() const { return mmap_ptr_; }
    size_t mapped_size() const { return mmap_size_; }

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode_token(int32_t token_id, bool skip_special = false) const;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = true) const;
    int32_t bos_token_id() const { return bos_id_; }
    int32_t eos_token_id() const { return eos_id_; }
    int32_t eot_token_id() const { return eot_id_; }
    bool is_stop_token(int32_t id) const { return stop_token_ids_.count(id) > 0; }
    bool is_special_token(int32_t id) const { return special_token_ids_.count(id) > 0; }

    ChatTemplateKind detect_chat_template() const;
    std::string format_chat_prompt(const std::vector<ChatMessage>& messages,
                                   bool add_generation_prompt = true) const;
    static int32_t sample_logits(std::vector<float>& logits,
                                 const std::vector<int32_t>& recent_tokens,
                                 const SamplingParams& params,
                                 std::mt19937_64& rng);

    static void dequantize_row(const TensorView& t, size_t row_idx, float* dst_f32);
    static void quantize_q8_0(const float* x, size_t n, BlockQ8_0* out_blocks);

    // Exposed single-row dot product for unit testing (`make check`) and matvec
    static float dot_quant_row(GgmlType type, const void* row_ptr, size_t cols,
                               const float* x_f32, const BlockQ8_0* x_q8);

    static void matvec(const TensorView& W, const TensorView* bias,
                       const float* x_f32, const BlockQ8_0* x_q8,
                       float* y_out, int num_threads);

    static void matbatch(const TensorView& W, const TensorView* bias,
                         const float* x_batch_f32, const BlockQ8_0* x_batch_q8,
                         size_t batch_size, float* y_batch_out, int num_threads);

    static size_t tensor_row_bytes(GgmlType type, uint64_t ne0);
    static void rms_norm(const float* x, const TensorView& weight, float eps, size_t n, float* y);
    static void apply_qk_norm(float* x, const TensorView* weight, float eps, uint32_t n_heads, uint32_t head_dim);

    static RopeCache make_rope_cache(uint32_t head_dim, uint32_t pos, float theta, bool neox);
    static RopeCache make_rope_cache_for_model(const ModelConfig& cfg, const TensorView* rope_freqs, uint32_t pos);
    static void apply_rope_cached(float* v, uint32_t n_heads, uint32_t head_dim, const RopeCache& rc);
    static void apply_rope(float* v, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta, bool neox);

    // Shared SwiGLU/GEGLU FFN + Residual block: h += PostNorm(W_down * (Act(W_gate * Norm(h)) * (W_up * Norm(h))))
    void forward_ffn_residual(uint32_t layer_idx, float* h_inout,
                              float* scratch_norm, BlockQ8_0* scratch_q8,
                              float* scratch_gate, float* scratch_up,
                              BlockQ8_0* scratch_ffn_q8, float* scratch_proj,
                              int num_threads) const;

    // Shared MoE FFN + Residual block (routed experts + optional shared experts + optional post-norm)
    void forward_moe_residual(uint32_t layer_idx, float* h_inout,
                              float* scratch_norm, BlockQ8_0* scratch_q8,
                              float* router_logits,
                              float* scratch_gate, float* scratch_up,
                              BlockQ8_0* scratch_ffn_q8,
                              float* scratch_exp_out, float* scratch_proj,
                              float* shexp_gate, float* shexp_up,
                              BlockQ8_0* shexp_q8,
                              int num_threads) const;

private:
    void cleanup_mapping();
    void finalize_vocab_metadata(const std::vector<int32_t>& token_types, bool preserve_explicit_eot);

#ifdef _WIN32
    void* win_file_ = nullptr;
    void* win_map_ = nullptr;
#else
    int fd_ = -1;
#endif
    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;

    ModelConfig cfg_{};
    std::unordered_map<std::string, TensorView> tensors_;
    std::vector<LayerWeights> layers_;
    const TensorView* token_embd_ = nullptr;
    const TensorView* output_norm_ = nullptr;
    const TensorView* output_head_ = nullptr;
    const TensorView* rope_freqs_ = nullptr;

    std::vector<std::string> vocab_;
    std::vector<std::string> special_tokens_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> bpe_ranks_;
    std::unordered_set<int32_t> special_token_ids_;
    std::unordered_set<int32_t> stop_token_ids_;
    size_t max_vocab_token_len_ = 0;
    size_t real_vocab_size_ = 0;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t eot_id_ = -1;
};

} // namespace offram
