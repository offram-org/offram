#pragma once

#include "gguf_model.hpp"
#include "kv_page.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace offram {

class MetalLlmBackend {
public:
    MetalLlmBackend();
    ~MetalLlmBackend();

    MetalLlmBackend(const MetalLlmBackend&) = delete;
    MetalLlmBackend& operator=(const MetalLlmBackend&) = delete;
    MetalLlmBackend(MetalLlmBackend&&) noexcept;
    MetalLlmBackend& operator=(MetalLlmBackend&&) noexcept;

    static bool is_hardware_available(std::string* out_device_name = nullptr);
    static bool supports_tensor_type(GgmlType t);

    bool init(const GgufModel& model,
              const KvPageLayout& lay,
              int n_gpu_layers,
              size_t max_hot_tokens,
              size_t top_k_pages,
              size_t max_batch_size = 64,
              const void* mmap_base = nullptr,
              size_t mmap_size = 0);

    bool is_active() const;
    uint32_t gpu_layers() const;
    bool lm_head_on_gpu() const;
    std::string device_name() const;
    bool uses_zero_copy_weights() const;

    void reset_kv();
    void sync_kv_cache(const std::vector<std::vector<KvPage4K>>& hot_sink,
                       const std::vector<std::vector<float>>& sink_scale_k,
                       const std::vector<std::vector<float>>& sink_scale_v,
                       const std::vector<std::vector<float>>& hot_k,
                       const std::vector<std::vector<float>>& hot_v,
                       size_t hot_head_tok);
    bool sync_kv_delta(const std::vector<std::vector<KvPage4K>>& hot_sink,
                       const std::vector<std::vector<float>>& sink_scale_k,
                       const std::vector<std::vector<float>>& sink_scale_v,
                       size_t prev_sinks,
                       size_t evicted_hot_tokens);
    void rollback_hot_tail(size_t drop_tokens);
    bool register_cold_slots(const KvPage4K* const* slot_ptrs, size_t n_slots, size_t bytes_per_slot);
    void unregister_cold_slots();

    void eval_decode_no_cold(uint32_t pos,
                             float* h_inout,
                             std::vector<std::vector<float>>& hot_k,
                             std::vector<std::vector<float>>& hot_v,
                             size_t hot_head_tok,
                             float* logits_out_opt);

    void eval_layer(uint32_t layer_idx,
                    uint32_t pos,
                    float* h_inout,
                    const KvPage4K* cold_slot_pages,
                    const float* cold_scale_k,
                    const float* cold_scale_v,
                    size_t n_cold_fetched,
                    std::vector<float>& layer_hot_k,
                    std::vector<float>& layer_hot_v,
                    size_t hot_head_tok,
                    const uint32_t* cold_page_pos = nullptr);

    void eval_batch_prefill(uint32_t start_pos,
                            size_t B,
                            float* h_batch_inout,
                            std::vector<std::vector<float>>& hot_k,
                            std::vector<std::vector<float>>& hot_v,
                            size_t hot_head_tok,
                            float* last_logits_out_opt,
                            float* all_logits_out_opt = nullptr);

    void eval_layer_batch(uint32_t layer_idx,
                          uint32_t start_pos,
                          size_t B,
                          float* h_batch_inout,
                          const KvPage4K* cold_slot_pages,
                          const float* cold_scale_k,
                          const float* cold_scale_v,
                          size_t n_cold_fetched,
                          const uint32_t* row_cold_mask,
                          std::vector<float>& layer_hot_k,
                          std::vector<float>& layer_hot_v,
                          size_t hot_head_tok,
                          const uint32_t* cold_page_pos = nullptr);

    void eval_layer_async(uint32_t layer_idx,
                          uint32_t pos,
                          const float* h_in_opt,
                          const KvPage4K* cold_slot_pages,
                          const float* cold_scale_k,
                          const float* cold_scale_v,
                          size_t n_cold_fetched,
                          std::vector<float>& layer_hot_k,
                          std::vector<float>& layer_hot_v,
                          size_t hot_head_tok,
                          const uint32_t* cold_page_pos = nullptr);
    void eval_layer_wait(float* h_out_opt);

    void eval_lm_head(const float* h_in, float* logits_out);

    void eval_qkv_rope_batch(uint32_t layer_idx,
                             const float* x_in,
                             const uint32_t* positions,
                             size_t B,
                             float* q_out,
                             float* k_out,
                             float* v_out);

    void eval_wo_ffn_batch(uint32_t layer_idx,
                           const float* attn_out,
                           float* x_inout,
                           size_t B);

    bool test_matbatch(const TensorView& W,
                       const TensorView* bias,
                       const float* x_batch,
                       size_t B,
                       float* y_out,
                       int force_mode = 0);

    bool test_rms_norm(const float* x,
                       const TensorView& weight,
                       float eps,
                       size_t n,
                       float* y_out);

    bool test_rope(float* v_inout,
                   uint32_t n_heads,
                   uint32_t head_dim,
                   uint32_t pos,
                   float theta,
                   bool neox);

    bool test_swiglu(const float* gate,
                     const float* up,
                     size_t n,
                     float* out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#if !defined(__APPLE__) || defined(OFFRAM_NO_METAL)

struct MetalLlmBackend::Impl {};

inline MetalLlmBackend::MetalLlmBackend() = default;
inline MetalLlmBackend::~MetalLlmBackend() = default;
inline MetalLlmBackend::MetalLlmBackend(MetalLlmBackend&&) noexcept = default;
inline MetalLlmBackend& MetalLlmBackend::operator=(MetalLlmBackend&&) noexcept = default;

inline bool MetalLlmBackend::is_hardware_available(std::string*) { return false; }

inline bool MetalLlmBackend::supports_tensor_type(GgmlType t) {
    switch (static_cast<uint32_t>(t)) {
        case 0:
        case 1:
        case 2:
        case 3:
        case 6:
        case 7:
        case 8:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 16:
        case 17:
        case 18:
        case 20:
        case 21:
        case 23:
        case 30:
        case 39:
            return true;
        default:
            return false;
    }
}

inline bool MetalLlmBackend::init(const GgufModel&, const KvPageLayout&, int, size_t, size_t, size_t, const void*, size_t) {
    return false;
}
inline bool MetalLlmBackend::is_active() const { return false; }
inline uint32_t MetalLlmBackend::gpu_layers() const { return 0; }
inline bool MetalLlmBackend::lm_head_on_gpu() const { return false; }
inline std::string MetalLlmBackend::device_name() const { return ""; }
inline bool MetalLlmBackend::uses_zero_copy_weights() const { return false; }
inline void MetalLlmBackend::reset_kv() {}
inline void MetalLlmBackend::sync_kv_cache(const std::vector<std::vector<KvPage4K>>&,
                                           const std::vector<std::vector<float>>&,
                                           const std::vector<std::vector<float>>&,
                                           const std::vector<std::vector<float>>&,
                                           const std::vector<std::vector<float>>&,
                                           size_t) {}
inline bool MetalLlmBackend::sync_kv_delta(const std::vector<std::vector<KvPage4K>>&,
                                           const std::vector<std::vector<float>>&,
                                           const std::vector<std::vector<float>>&,
                                           size_t,
                                           size_t) { return true; }
inline void MetalLlmBackend::rollback_hot_tail(size_t) {}
inline bool MetalLlmBackend::register_cold_slots(const KvPage4K* const*, size_t, size_t) { return false; }
inline void MetalLlmBackend::unregister_cold_slots() {}
inline void MetalLlmBackend::eval_decode_no_cold(uint32_t, float*, std::vector<std::vector<float>>&,
                                                 std::vector<std::vector<float>>&, size_t, float*) {}
inline void MetalLlmBackend::eval_layer(uint32_t, uint32_t, float*, const KvPage4K*, const float*,
                                        const float*, size_t, std::vector<float>&, std::vector<float>&, size_t,
                                        const uint32_t*) {}
inline void MetalLlmBackend::eval_batch_prefill(uint32_t, size_t, float*, std::vector<std::vector<float>>&,
                                                std::vector<std::vector<float>>&, size_t, float*, float*) {}
inline void MetalLlmBackend::eval_layer_batch(uint32_t, uint32_t, size_t, float*, const KvPage4K*, const float*,
                                              const float*, size_t, const uint32_t*, std::vector<float>&,
                                              std::vector<float>&, size_t, const uint32_t*) {}
inline void MetalLlmBackend::eval_layer_async(uint32_t, uint32_t, const float*, const KvPage4K*, const float*,
                                              const float*, size_t, std::vector<float>&, std::vector<float>&, size_t,
                                              const uint32_t*) {}
inline void MetalLlmBackend::eval_layer_wait(float*) {}
inline void MetalLlmBackend::eval_lm_head(const float*, float*) {}
inline void MetalLlmBackend::eval_qkv_rope_batch(uint32_t, const float*, const uint32_t*, size_t,
                                                 float*, float*, float*) {}
inline void MetalLlmBackend::eval_wo_ffn_batch(uint32_t, const float*, float*, size_t) {}
inline bool MetalLlmBackend::test_matbatch(const TensorView&, const TensorView*, const float*, size_t, float*, int) {
    return false;
}
inline bool MetalLlmBackend::test_rms_norm(const float*, const TensorView&, float, size_t, float*) {
    return false;
}
inline bool MetalLlmBackend::test_rope(float*, uint32_t, uint32_t, uint32_t, float, bool) {
    return false;
}
inline bool MetalLlmBackend::test_swiglu(const float*, const float*, size_t, float*) {
    return false;
}

#endif // !__APPLE__

} // namespace offram
