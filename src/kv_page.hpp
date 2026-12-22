#pragma once

#include "gguf_model.hpp"
#include "io_backend.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace offram {

// Strictly 4096-byte (4 KiB) physical NVMe KV page: 2048 B quantized K + 2048 B quantized V.
// Works dynamically for ANY GQA/MQA model architecture: tokens_per_page = 2048 / (n_kv_heads * head_dim).
struct alignas(4096) KvPage4K {
    int8_t k_data[2048];
    int8_t v_data[2048];
};
static_assert(sizeof(KvPage4K) == 4096, "KvPage4K must be strictly 4096 bytes (zero read amplification)");

struct KvPageLayout {
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t kv_dim = 0;
    uint32_t tokens_per_page = 0;
    uint32_t group_size = 0;
    bool is_mla = false;
    uint32_t mla_kv_lora_rank = 0;
    uint32_t mla_rope_dim = 0;

    static KvPageLayout from_config(const ModelConfig& cfg) {
        KvPageLayout l{};
        if (cfg.is_mla()) {
            l.is_mla = true;
            l.n_heads = cfg.n_heads;
            l.n_kv_heads = 1;
            l.mla_kv_lora_rank = cfg.kv_lora_rank;
            l.mla_rope_dim = cfg.qk_rope_head_dim;
            const uint32_t max_d = std::max(l.mla_kv_lora_rank, l.mla_rope_dim);
            if (l.mla_kv_lora_rank == 0 || l.mla_rope_dim == 0 || max_d > 2048) {
                throw std::invalid_argument("MLA kv_lora_rank and qk_rope_head_dim must be in [1, 2048]");
            }
            if ((l.mla_kv_lora_rank % 32) != 0 || (l.mla_rope_dim % 32) != 0) {
                throw std::invalid_argument("MLA kv_lora_rank and qk_rope_head_dim must be multiples of 32");
            }
            if (l.n_heads == 0) {
                throw std::invalid_argument("n_heads must be > 0");
            }
            // In MLA, k_data holds compressed latent c_kv (dim=mla_kv_lora_rank) and
            // v_data holds decoupled RoPE key k_pe (dim=mla_rope_dim).
            // head_dim = max_d ensures kv_dim/hot_k/hot_v stride is uniform across pack/unpack.
            l.head_dim = max_d;
            l.kv_dim = max_d;
            l.tokens_per_page = 2048 / max_d;
            l.group_size = l.n_heads;
            return l;
        }
        l.n_heads = cfg.n_heads;
        l.n_kv_heads = cfg.n_kv_heads;
        l.head_dim = cfg.head_dim;
        l.kv_dim = cfg.n_kv_heads * cfg.head_dim;
        if (l.kv_dim == 0 || l.kv_dim > 2048) {
            throw std::invalid_argument("kv_dim (n_kv_heads * head_dim) must be in [1, 2048] to pack 4 KiB pages");
        }
        if ((l.head_dim % 32) != 0) {
            throw std::invalid_argument("head_dim must be a multiple of 32 for SIMD kernels");
        }
        if (l.n_heads == 0 || l.n_heads % l.n_kv_heads != 0) {
            throw std::invalid_argument("n_heads must be > 0 and divisible by n_kv_heads");
        }
        l.tokens_per_page = 2048 / l.kv_dim;
        l.group_size = l.n_heads / l.n_kv_heads;
        return l;
    }

    const int8_t* page_k(const KvPage4K& pg, uint32_t tok_in_page, uint32_t kh) const {
        return pg.k_data + (tok_in_page * kv_dim + kh * head_dim);
    }
    const int8_t* page_v(const KvPage4K& pg, uint32_t tok_in_page, uint32_t kh) const {
        return pg.v_data + (tok_in_page * kv_dim + kh * head_dim);
    }
    int8_t* page_k_mut(KvPage4K& pg, uint32_t tok_in_page, uint32_t kh) const {
        return pg.k_data + (tok_in_page * kv_dim + kh * head_dim);
    }
    int8_t* page_v_mut(KvPage4K& pg, uint32_t tok_in_page, uint32_t kh) const {
        return pg.v_data + (tok_in_page * kv_dim + kh * head_dim);
    }
};

// Flat contiguous RAM index for 1 transformer layer: interleaves [k_min(HD), k_max(HD)] per (page, kv_head)
// into a single linear prefetcher stream with zero 2^20 (1 MiB) cache-set or DRAM bank aliasing.
struct LayerPageIndex {
    uint32_t n_pages = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t kv_dim = 0;

    std::vector<float> scale_k;   // [n_pages * n_kv_heads]
    std::vector<float> scale_v;   // [n_pages * n_kv_heads]
    std::vector<uint32_t> page_start_pos; // [n_pages] starting token position of each cold page
    std::vector<int8_t> k_minmax; // [n_pages * n_kv_heads * (2 * head_dim)] -> [min(HD), max(HD)] adjacent!
    std::vector<int8_t> k_mean;   // [n_pages * kv_dim] (optional, used only when comparing centroid baseline)

    void resize(size_t pages, const KvPageLayout& lay, bool with_mean = false) {
        n_pages = static_cast<uint32_t>(pages);
        n_kv_heads = lay.n_kv_heads;
        head_dim = lay.head_dim;
        kv_dim = lay.kv_dim;
        scale_k.resize(pages * n_kv_heads);
        scale_v.resize(pages * n_kv_heads);
        page_start_pos.resize(pages, 0);
        k_minmax.resize(pages * kv_dim * 2);
        if (with_mean) k_mean.resize(pages * kv_dim);
    }

    const int8_t* min_ptr(size_t page, uint32_t kh) const {
        return &k_minmax[(page * n_kv_heads + kh) * (2 * static_cast<size_t>(head_dim))];
    }
    const int8_t* max_ptr(size_t page, uint32_t kh) const {
        return min_ptr(page, kh) + head_dim;
    }
    int8_t* min_mut(size_t page, uint32_t kh) {
        return &k_minmax[(page * n_kv_heads + kh) * (2 * static_cast<size_t>(head_dim))];
    }
    int8_t* max_mut(size_t page, uint32_t kh) {
        return min_mut(page, kh) + head_dim;
    }

    size_t bytes_per_page_prod() const {
        return static_cast<size_t>(n_kv_heads) * 2 * sizeof(float) + static_cast<size_t>(kv_dim) * 2;
    }
};

#if defined(__AVX2__)
inline float kv_hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    sum128 = _mm_add_ss(sum128, _mm_movehdup_ps(sum128));
    return _mm_cvtss_f32(sum128);
}

inline int32_t kv_hsum256_epi32(__m256i v) {
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum128);
}

inline __m256 kv_fmadd256_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
#endif

inline float dot_f32_simd(const float* a, const float* b, uint32_t dim) {
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    uint32_t d = 0;
    for (; d + 16 <= dim; d += 16) {
        s0 = kv_fmadd256_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), s0);
        s1 = kv_fmadd256_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), s1);
    }
    float s = kv_hsum256_ps(_mm256_add_ps(s0, s1));
    for (; d < dim; ++d) s += a[d] * b[d];
    return s;
#elif defined(__ARM_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    uint32_t d = 0;
    for (; d + 8 <= dim; d += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d), vld1q_f32(b + d));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; d < dim; ++d) s += a[d] * b[d];
    return s;
#else
    float s = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) s += a[d] * b[d];
    return s;
#endif
}

inline float dot_f32_i8_simd(const float* q, const int8_t* k, uint32_t dim) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t d = 0;
    for (; d + 16 <= dim; d += 16) {
        __m128i ki = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d));
        __m256 kf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ki));
        __m256 kf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ki, 8)));
        acc0 = kv_fmadd256_ps(_mm256_loadu_ps(q + d), kf0, acc0);
        acc1 = kv_fmadd256_ps(_mm256_loadu_ps(q + d + 8), kf1, acc1);
    }
    float s = kv_hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; d < dim; ++d) s += q[d] * static_cast<float>(k[d]);
    return s;
#elif defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    uint32_t d = 0;
    for (; d + 16 <= dim; d += 16) {
        int8x16_t ki = vld1q_s8(k + d);
        int16x8_t k16_lo = vmovl_s8(vget_low_s8(ki));
        int16x8_t k16_hi = vmovl_high_s8(ki);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(k16_lo))));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d +  4), vcvtq_f32_s32(vmovl_high_s16(k16_lo)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(q + d +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(k16_hi))));
        acc3 = vfmaq_f32(acc3, vld1q_f32(q + d + 12), vcvtq_f32_s32(vmovl_high_s16(k16_hi)));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; d < dim; ++d) s += q[d] * static_cast<float>(k[d]);
    return s;
#else
    float s = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) s += q[d] * static_cast<float>(k[d]);
    return s;
#endif
}

inline void accum_weighted_i8_simd(float* out, float w_scaled, const int8_t* v, uint32_t dim) {
#if defined(__AVX2__)
    __m256 vw = _mm256_set1_ps(w_scaled);
    uint32_t d = 0;
    for (; d + 16 <= dim; d += 16) {
        __m128i vi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d));
        __m256 vf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi));
        __m256 vf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi, 8)));
        _mm256_storeu_ps(out + d, kv_fmadd256_ps(vw, vf0, _mm256_loadu_ps(out + d)));
        _mm256_storeu_ps(out + d + 8, kv_fmadd256_ps(vw, vf1, _mm256_loadu_ps(out + d + 8)));
    }
    for (; d < dim; ++d) out[d] += w_scaled * static_cast<float>(v[d]);
#elif defined(__ARM_NEON)
    float32x4_t vw = vdupq_n_f32(w_scaled);
    uint32_t d = 0;
    for (; d + 16 <= dim; d += 16) {
        int8x16_t vi = vld1q_s8(v + d);
        int16x8_t v16_lo = vmovl_s8(vget_low_s8(vi));
        int16x8_t v16_hi = vmovl_high_s8(vi);
        float32x4_t vf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo)));
        float32x4_t vf1 = vcvtq_f32_s32(vmovl_high_s16(v16_lo));
        float32x4_t vf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi)));
        float32x4_t vf3 = vcvtq_f32_s32(vmovl_high_s16(v16_hi));
        vst1q_f32(out + d +  0, vfmaq_f32(vld1q_f32(out + d +  0), vw, vf0));
        vst1q_f32(out + d +  4, vfmaq_f32(vld1q_f32(out + d +  4), vw, vf1));
        vst1q_f32(out + d +  8, vfmaq_f32(vld1q_f32(out + d +  8), vw, vf2));
        vst1q_f32(out + d + 12, vfmaq_f32(vld1q_f32(out + d + 12), vw, vf3));
    }
    for (; d < dim; ++d) out[d] += w_scaled * static_cast<float>(v[d]);
#else
    for (uint32_t d = 0; d < dim; ++d) out[d] += w_scaled * static_cast<float>(v[d]);
#endif
}

// INVARIANT: All inputs q_i8, kmin, kmax MUST lie in [-127, +127] (never -128).
// Under [-127, +127]: _mm256_sign_epi8 never wraps -(-128), and max pair sum 127*127*2 = 32258 <= INT16_MAX (32767).
inline int32_t score_minmax_box_simd(const int8_t* q_i8, const int8_t* kmin, const int8_t* kmax, uint32_t dim) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    uint32_t d = 0;
    for (; d + 32 <= dim; d += 32) {
        __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_i8 + d));
        __m256i vmin = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kmin + d));
        __m256i vmax = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kmax + d));
        __m256i neg_mask = _mm256_cmpgt_epi8(zero, vq);
        __m256i vbest = _mm256_blendv_epi8(vmax, vmin, neg_mask);
        __m256i aq = _mm256_abs_epi8(vq);
        __m256i sbest = _mm256_sign_epi8(vbest, vq);
        __m256i p16 = _mm256_maddubs_epi16(aq, sbest);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
    int32_t s = kv_hsum256_epi32(acc);
    for (; d < dim; ++d) {
        int q = q_i8[d];
        assert(q >= -127 && q <= 127);
        int b = (q >= 0) ? kmax[d] : kmin[d];
        assert(b >= -127 && b <= 127);
        s += q * b;
    }
    return s;
#elif defined(__ARM_NEON)
    const int8x16_t vzero = vdupq_n_s8(0);
    int32x4_t acc = vdupq_n_s32(0);
    uint32_t d = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; d + 16 <= dim; d += 16) {
        int8x16_t vq = vld1q_s8(q_i8 + d);
        int8x16_t vmin = vld1q_s8(kmin + d);
        int8x16_t vmax = vld1q_s8(kmax + d);
        int8x16_t vbest = vbslq_s8(vcgeq_s8(vq, vzero), vmax, vmin);
        acc = vdotq_s32(acc, vq, vbest);
    }
#else
    for (; d + 16 <= dim; d += 16) {
        int8x16_t vq = vld1q_s8(q_i8 + d);
        int8x16_t vmin = vld1q_s8(kmin + d);
        int8x16_t vmax = vld1q_s8(kmax + d);
        int8x16_t vbest = vbslq_s8(vcgeq_s8(vq, vzero), vmax, vmin);
        int16x8_t p_lo = vmull_s8(vget_low_s8(vq), vget_low_s8(vbest));
        int16x8_t p_hi = vmull_high_s8(vq, vbest);
        acc = vaddq_s32(acc, vpaddlq_s16(p_lo));
        acc = vpadalq_s16(acc, p_hi);
    }
#endif
    int32_t s = vaddvq_s32(acc);
    for (; d < dim; ++d) {
        int q = q_i8[d];
        assert(q >= -127 && q <= 127);
        int b = (q >= 0) ? kmax[d] : kmin[d];
        assert(b >= -127 && b <= 127);
        s += q * b;
    }
    return s;
#else
    int32_t s = 0;
    for (uint32_t d = 0; d < dim; ++d) {
        int q = q_i8[d];
        assert(q >= -127 && q <= 127);
        int b = (q >= 0) ? kmax[d] : kmin[d];
        assert(b >= -127 && b <= 127);
        s += q * b;
    }
    return s;
#endif
}

inline int32_t score_minmax_box_precomp_simd(const int8_t* q_i8, const uint8_t* q_abs, const uint8_t* q_neg,
                                             const int8_t* kmin, const int8_t* kmax, uint32_t dim) {
#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    uint32_t d = 0;
    for (; d + 32 <= dim; d += 32) {
        __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_i8 + d));
        __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_abs + d));
        __m256i neg_mask = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_neg + d));
        __m256i vmin = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kmin + d));
        __m256i vmax = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kmax + d));
        __m256i vbest = _mm256_blendv_epi8(vmax, vmin, neg_mask);
        __m256i sbest = _mm256_sign_epi8(vbest, vq);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aq, sbest), ones16));
    }
    int32_t s = kv_hsum256_epi32(acc);
    for (; d < dim; ++d) {
        int q = q_i8[d];
        assert(q >= -127 && q <= 127);
        int b = (q >= 0) ? kmax[d] : kmin[d];
        assert(b >= -127 && b <= 127);
        s += q * b;
    }
    return s;
#elif defined(__ARM_NEON)
    (void)q_abs;
    (void)q_neg;
    return score_minmax_box_simd(q_i8, kmin, kmax, dim);
#else
    (void)q_abs;
    (void)q_neg;
    int32_t s = 0;
    for (uint32_t d = 0; d < dim; ++d) {
        int q = q_i8[d];
        assert(q >= -127 && q <= 127);
        int b = (q >= 0) ? kmax[d] : kmin[d];
        assert(b >= -127 && b <= 127);
        s += q * b;
    }
    return s;
#endif
}

inline void pack_tokens_to_4k_page(const KvPageLayout& lay,
                                   const float* k_src, const float* v_src,
                                   KvPage4K& pg, LayerPageIndex& idx, size_t page_id) {
    const uint32_t T = lay.tokens_per_page;
    const uint32_t HD = lay.head_dim;
    const uint32_t KD = lay.kv_dim;
    const bool has_mean = !idx.k_mean.empty();

    for (uint32_t h = 0; h < lay.n_kv_heads; ++h) {
        float max_ak = 0.0f, max_av = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const float* kf = k_src + t * KD + h * HD;
            const float* vf = v_src + t * KD + h * HD;
            for (uint32_t d = 0; d < HD; ++d) {
                const float fk = std::isfinite(kf[d]) ? kf[d] : 0.0f;
                const float fv = std::isfinite(vf[d]) ? vf[d] : 0.0f;
                max_ak = std::max(max_ak, std::fabs(fk));
                max_av = std::max(max_av, std::fabs(fv));
            }
        }
        const float sk = (max_ak > 0.0f) ? (max_ak / 127.0f) : 1.0f;
        const float sv = (max_av > 0.0f) ? (max_av / 127.0f) : 1.0f;
        const float isk = (max_ak > 0.0f) ? (127.0f / max_ak) : 0.0f;
        const float isv = (max_av > 0.0f) ? (127.0f / max_av) : 0.0f;
        idx.scale_k[page_id * lay.n_kv_heads + h] = sk;
        idx.scale_v[page_id * lay.n_kv_heads + h] = sv;

        int8_t* dst_min = idx.min_mut(page_id, h);
        int8_t* dst_max = idx.max_mut(page_id, h);
        int8_t* dst_mean = has_mean ? &idx.k_mean[page_id * KD + h * HD] : nullptr;

        for (uint32_t d = 0; d < HD; ++d) {
            int min_q = 127, max_q = -127, sum_q = 0;
            for (uint32_t t = 0; t < T; ++t) {
                const float* kf = k_src + t * KD + h * HD;
                const float* vf = v_src + t * KD + h * HD;
                const float fk = std::isfinite(kf[d]) ? kf[d] : 0.0f;
                const float fv = std::isfinite(vf[d]) ? vf[d] : 0.0f;
                // Strictly clamp to [-127, +127] to uphold score_minmax_box_simd sign/overflow invariant!
                int qk = std::clamp(static_cast<int>(std::lrintf(fk * isk)), -127, 127);
                int qv = std::clamp(static_cast<int>(std::lrintf(fv * isv)), -127, 127);
                lay.page_k_mut(pg, t, h)[d] = static_cast<int8_t>(qk);
                lay.page_v_mut(pg, t, h)[d] = static_cast<int8_t>(qv);
                min_q = std::min(min_q, qk);
                max_q = std::max(max_q, qk);
                sum_q += qk;
            }
            dst_min[d] = static_cast<int8_t>(min_q);
            dst_max[d] = static_cast<int8_t>(max_q);
            if (dst_mean) dst_mean[d] = static_cast<int8_t>(sum_q / static_cast<int>(T));
        }
    }
    const size_t used_bytes = static_cast<size_t>(T) * KD;
    if (used_bytes < sizeof(pg.k_data)) {
        std::memset(pg.k_data + used_bytes, 0, sizeof(pg.k_data) - used_bytes);
        std::memset(pg.v_data + used_bytes, 0, sizeof(pg.v_data) - used_bytes);
    }
}

// Preallocated zero-malloc workspace for GQA Page-Outer Lookahead Prediction:
// Reads each page's [k_min, k_max] from RAM ONCE per KV head and evaluates all sharing GQA query heads in L1 registers!
struct PredictorWorkspace {
    using ScorePage = std::pair<float, uint32_t>;
    std::vector<float> h_norm;
    std::vector<BlockQ8_0> h_q8;
    std::vector<float> q_proj;
    std::vector<int8_t> q_i8;
    std::vector<uint8_t> q_abs;
    std::vector<uint8_t> q_neg;
    std::vector<float> q_scale;
    std::vector<ScorePage> thread_topk;
    std::vector<uint32_t> thread_counts;
    std::vector<ScorePage> thread_worst_val;
    std::vector<uint32_t> thread_worst_pos;
    std::vector<ScorePage> head_top; // [n_heads * eff_k]
    std::vector<ScorePage> merge_buf;
    std::vector<uint8_t> picked_bitmap;
    std::vector<size_t> cursors;

    static inline bool better_sp(const ScorePage& a, const ScorePage& b) {
        const bool a_fin = std::isfinite(a.first);
        const bool b_fin = std::isfinite(b.first);
        if (a_fin != b_fin) return a_fin;
        if (!a_fin) return a.second < b.second;
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    }

    void ensure_capacity(const ModelConfig& cfg, size_t total_pages) {
        const size_t q_dim = std::max<size_t>(cfg.d_model, static_cast<size_t>(cfg.n_heads) * cfg.head_dim);
        const size_t q8_blocks = (cfg.d_model + 31) / 32;
        if (h_norm.size() < cfg.d_model) h_norm.resize(cfg.d_model);
        if (h_q8.size() < q8_blocks) h_q8.resize(q8_blocks);
        if (q_proj.size() < q_dim) q_proj.resize(q_dim);
        if (q_i8.size() < q_dim) q_i8.resize(q_dim);
        if (q_abs.size() < q_dim) q_abs.resize(q_dim);
        if (q_neg.size() < q_dim) q_neg.resize(q_dim);
        if (q_scale.size() < cfg.n_heads) q_scale.resize(cfg.n_heads);
        if (cursors.size() < cfg.n_heads) cursors.resize(cfg.n_heads);
        if (picked_bitmap.size() < total_pages) {
            picked_bitmap.resize(total_pages);
        }
    }

    // Projects `h_cur` into `target_layer`'s query space and selects top `k_budget` cold pages.
    void predict_and_select(const GgufModel& model, const KvPageLayout& lay,
                            uint32_t target_layer, const float* h_cur,
                            const RopeCache& rope_cache,
                            const LayerPageIndex& idx,
                            size_t cold_begin, size_t cold_end,
                            size_t k_budget, int threads,
                            std::vector<uint32_t>& out_local_pages,
                            std::vector<uint64_t>* out_global_file_pages = nullptr,
                            size_t pages_per_layer_in_file = 0,
                            bool sort_for_lba = true) {
        out_local_pages.clear();
        if (out_global_file_pages) out_global_file_pages->clear();
        if (cold_end <= cold_begin || k_budget == 0) return;

        const auto& cfg = model.config();
        const auto& tlw = model.layer(target_layer);
        ensure_capacity(cfg, cold_end);

        GgufModel::rms_norm(h_cur, *tlw.attn_norm, cfg.rms_eps, cfg.d_model, h_norm.data());
        GgufModel::quantize_q8_0(h_norm.data(), cfg.d_model, h_q8.data());
        GgufModel::matvec(*tlw.wq, tlw.bq, h_norm.data(), h_q8.data(), q_proj.data(), threads);
        if (tlw.attn_q_norm) {
            GgufModel::apply_qk_norm(q_proj.data(), tlw.attn_q_norm, cfg.rms_eps, cfg.n_heads, cfg.head_dim);
        }
        GgufModel::apply_rope_cached(q_proj.data(), cfg.n_heads, cfg.head_dim, rope_cache);

        select_from_query(lay, q_proj.data(), idx, cold_begin, cold_end, k_budget, threads,
                          out_local_pages, out_global_file_pages, target_layer, pages_per_layer_in_file, sort_for_lba);
    }

    // Scores `q_vec` (already in target layer's RoPE query space) against `idx` using L1-resident thread-local Top-K filters.
    void select_from_query(const KvPageLayout& lay, const float* q_vec,
                           const LayerPageIndex& idx,
                           size_t cold_begin, size_t cold_end,
                           size_t k_budget, int threads,
                           std::vector<uint32_t>& out_local_pages,
                           std::vector<uint64_t>* out_global_file_pages = nullptr,
                           uint32_t target_layer = 0,
                           size_t pages_per_layer_in_file = 0,
                           bool sort_for_lba = true) {
        out_local_pages.clear();
        if (out_global_file_pages) out_global_file_pages->clear();
        if (cold_end <= cold_begin || k_budget == 0) return;

        const size_t n_cold = cold_end - cold_begin;
        const uint32_t NH = lay.n_heads;
        const uint32_t NKH = lay.n_kv_heads;
        const uint32_t HD = lay.head_dim;
        const uint32_t GS = lay.group_size;

        const size_t q_dim = static_cast<size_t>(NH) * HD;
        if (q_i8.size() < q_dim) q_i8.resize(q_dim);
        if (q_abs.size() < q_dim) q_abs.resize(q_dim);
        if (q_neg.size() < q_dim) q_neg.resize(q_dim);
        if (q_scale.size() < NH) q_scale.resize(NH);
        if (cursors.size() < NH) cursors.resize(NH);
        if (picked_bitmap.size() < cold_end) picked_bitmap.resize(cold_end);

        if (k_budget >= n_cold) {
            out_local_pages.resize(n_cold);
            for (size_t i = 0; i < n_cold; ++i) out_local_pages[i] = static_cast<uint32_t>(cold_begin + i);
            if (out_global_file_pages) {
                out_global_file_pages->resize(n_cold);
                uint64_t base = static_cast<uint64_t>(target_layer) * pages_per_layer_in_file;
                for (size_t i = 0; i < n_cold; ++i) (*out_global_file_pages)[i] = base + out_local_pages[i];
            }
            return;
        }

        // Quantize all NH queries to [-127, +127] INT8 + precompute abs & negative sign mask ONCE per layer
        for (uint32_t qh = 0; qh < NH; ++qh) {
            const float* qf = q_vec + qh * HD;
            float amax = 0.0f;
            for (uint32_t d = 0; d < HD; ++d) {
                const float qf_val = std::isfinite(qf[d]) ? qf[d] : 0.0f;
                amax = std::max(amax, std::fabs(qf_val));
            }
            q_scale[qh] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t* dst_q = &q_i8[qh * HD];
            uint8_t* dst_a = &q_abs[qh * HD];
            uint8_t* dst_n = &q_neg[qh * HD];
            for (uint32_t d = 0; d < HD; ++d) {
                const float qf_val = std::isfinite(qf[d]) ? qf[d] : 0.0f;
                int qv = std::clamp(static_cast<int>(std::lrintf(qf_val * inv)), -127, 127);
                dst_q[d] = static_cast<int8_t>(qv);
                dst_a[d] = static_cast<uint8_t>(qv < 0 ? -qv : qv);
                dst_n[d] = (qv < 0) ? 0xFFu : 0x00u;
            }
        }

        const size_t eff_k = std::min(k_budget, n_cold);
        const size_t num_t = std::max<size_t>(1, parallel_worker_count(n_cold, threads));
        const size_t t_stride = static_cast<size_t>(NH) * eff_k + 8; // +64B padding prevents false sharing
        if (thread_topk.size() < num_t * t_stride) {
            thread_topk.resize(num_t * t_stride);
        }
        const size_t t_head_slots = num_t * (NH + 16);
        if (thread_counts.size() < t_head_slots) {
            thread_counts.resize(t_head_slots);
            thread_worst_val.resize(t_head_slots);
            thread_worst_pos.resize(t_head_slots);
        }

        // PAGE-OUTER L1 TOP-K FILTER: Zero heap allocations inside parallel loop, zero Zen+ store-to-load stalls!
        const size_t actual_t = parallel_for_chunks(n_cold, threads, [&](size_t tid, size_t i_beg, size_t i_end) {
            ScorePage* my_top = thread_topk.data() + tid * t_stride;
            const size_t hs_off = tid * (NH + 16);
            uint32_t* my_cnt = thread_counts.data() + hs_off;
            ScorePage* worst_val = thread_worst_val.data() + hs_off;
            uint32_t* worst_pos = thread_worst_pos.data() + hs_off;
            for (uint32_t qh = 0; qh < NH; ++qh) {
                my_cnt[qh] = 0;
                worst_val[qh] = {-1e30f, 0xFFFFFFFFu};
                worst_pos[qh] = 0;
            }

            for (size_t i = i_beg; i < i_end; ++i) {
                const uint32_t p = static_cast<uint32_t>(cold_begin + i);
                for (uint32_t kh = 0; kh < NKH; ++kh) {
                    const int8_t* p_min = idx.min_ptr(p, kh);
                    const int8_t* p_max = idx.max_ptr(p, kh);
                    const float sk_raw = idx.scale_k[static_cast<size_t>(p) * NKH + kh];
                    const float sk = std::isfinite(sk_raw) ? sk_raw : 0.0f;

                    for (uint32_t g = 0; g < GS; ++g) {
                        const uint32_t qh = kh * GS + g;
                        const int32_t isc = score_minmax_box_precomp_simd(
                            &q_i8[qh * HD], &q_abs[qh * HD], &q_neg[qh * HD], p_min, p_max, HD);
                        float score = static_cast<float>(isc) * (q_scale[qh] * sk);
                        if (!std::isfinite(score)) score = 0.0f;
                        const ScorePage cand{score, p};
                        uint32_t& c = my_cnt[qh];
                        if (c < eff_k) {
                            ScorePage* hb = my_top + static_cast<size_t>(qh) * eff_k;
                            hb[c++] = cand;
                            if (c == eff_k) {
                                ScorePage wv = hb[0];
                                uint32_t wp = 0;
                                for (uint32_t k = 1; k < eff_k; ++k) {
                                    if (better_sp(wv, hb[k])) { wv = hb[k]; wp = k; }
                                }
                                worst_val[qh] = wv;
                                worst_pos[qh] = wp;
                            }
                        } else if (better_sp(cand, worst_val[qh])) {
                            ScorePage* hb = my_top + static_cast<size_t>(qh) * eff_k;
                            hb[worst_pos[qh]] = cand;
                            ScorePage wv = hb[0];
                            uint32_t wp = 0;
                            for (uint32_t k = 1; k < eff_k; ++k) {
                                if (better_sp(wv, hb[k])) { wv = hb[k]; wp = k; }
                            }
                            worst_val[qh] = wv;
                            worst_pos[qh] = wp;
                        }
                    }
                }
            }
        });

        // Merge tiny per-thread top-K lists (<= actual_t * eff_k items per head, ~128 items -> <10 us total!)
        if (head_top.size() < static_cast<size_t>(NH) * eff_k) head_top.resize(static_cast<size_t>(NH) * eff_k);
        merge_buf.reserve(actual_t * eff_k);

        for (uint32_t qh = 0; qh < NH; ++qh) {
            merge_buf.clear();
            for (size_t tid = 0; tid < actual_t; ++tid) {
                const uint32_t c = thread_counts[tid * (NH + 16) + qh];
                const ScorePage* hb = thread_topk.data() + tid * t_stride + static_cast<size_t>(qh) * eff_k;
                merge_buf.insert(merge_buf.end(), hb, hb + c);
            }
            const size_t take = std::min(eff_k, merge_buf.size());
            std::partial_sort(merge_buf.begin(), merge_buf.begin() + static_cast<std::ptrdiff_t>(take), merge_buf.end(), better_sp);
            std::copy_n(merge_buf.data(), take, head_top.data() + static_cast<size_t>(qh) * eff_k);
        }

        std::memset(picked_bitmap.data() + cold_begin, 0, n_cold);
        std::fill(cursors.begin(), cursors.end(), 0);
        out_local_pages.reserve(eff_k);

        while (out_local_pages.size() < eff_k) {
            bool prog = false;
            for (uint32_t qh = 0; qh < NH && out_local_pages.size() < eff_k; ++qh) {
                const ScorePage* h_beg = head_top.data() + static_cast<size_t>(qh) * eff_k;
                while (cursors[qh] < eff_k) {
                    uint32_t cand = h_beg[cursors[qh]++].second;
                    if (!picked_bitmap[cand]) {
                        picked_bitmap[cand] = 1;
                        out_local_pages.push_back(cand);
                        prog = true;
                        break;
                    }
                }
            }
            if (!prog) break;
        }

        if (sort_for_lba) {
            std::sort(out_local_pages.begin(), out_local_pages.end());
        }
        if (out_global_file_pages) {
            out_global_file_pages->resize(out_local_pages.size());
            const uint64_t base = static_cast<uint64_t>(target_layer) * pages_per_layer_in_file;
            for (size_t i = 0; i < out_local_pages.size(); ++i) {
                (*out_global_file_pages)[i] = base + out_local_pages[i];
            }
        }
    }
};

} // namespace offram
