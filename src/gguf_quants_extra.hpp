#pragma once

#include "gguf_model.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace offram::quants_extra {

inline constexpr uint32_t kTypeQ3_K = 11;
inline constexpr uint32_t kTypeQ5_K = 13;
inline constexpr uint32_t kTypeIQ4_NL = 20;
inline constexpr uint32_t kTypeIQ4_XS = 23;

#pragma pack(push, 1)
struct RawBlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};

struct RawBlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct RawBlockIQ4_NL {
    uint16_t d;
    uint8_t qs[16];
};

struct RawBlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(RawBlockQ3_K) == 110, "RawBlockQ3_K must be 110 bytes");
static_assert(sizeof(RawBlockQ5_K) == 176, "RawBlockQ5_K must be 176 bytes");
static_assert(sizeof(RawBlockIQ4_NL) == 18, "RawBlockIQ4_NL must be 18 bytes");
static_assert(sizeof(RawBlockIQ4_XS) == 136, "RawBlockIQ4_XS must be 136 bytes");

inline constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#elif defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || (defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE))
    __fp16 fh;
    std::memcpy(&fh, &h, sizeof(h));
    return static_cast<float>(fh);
#elif defined(__ARM_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
    uint16x4_t v = vdup_n_u16(h);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(v)), 0);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

inline bool is_extra_quant(uint32_t t) {
    return t == kTypeQ3_K || t == kTypeQ5_K || t == kTypeIQ4_NL || t == kTypeIQ4_XS;
}

inline size_t checked_mul_size_extra(uint64_t a, uint64_t b, const char* ctx) {
    if (a != 0 && b > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / a) {
        throw std::runtime_error(std::string("Integer overflow computing ") + ctx);
    }
    return static_cast<size_t>(a * b);
}

inline size_t extra_row_bytes(uint32_t t, uint64_t ne0) {
    if (ne0 == 0) {
        throw std::runtime_error("GGML tensor ne0 must be > 0");
    }
    switch (t) {
        case kTypeQ3_K:
            if (ne0 % 256 != 0) throw std::runtime_error("GGML Q3_K ne0 must be multiple of 256");
            return checked_mul_size_extra(ne0 / 256, sizeof(RawBlockQ3_K), "row_bytes(Q3_K)");
        case kTypeQ5_K:
            if (ne0 % 256 != 0) throw std::runtime_error("GGML Q5_K ne0 must be multiple of 256");
            return checked_mul_size_extra(ne0 / 256, sizeof(RawBlockQ5_K), "row_bytes(Q5_K)");
        case kTypeIQ4_NL:
            if (ne0 % 32 != 0) throw std::runtime_error("GGML IQ4_NL ne0 must be multiple of 32");
            return checked_mul_size_extra(ne0 / 32, sizeof(RawBlockIQ4_NL), "row_bytes(IQ4_NL)");
        case kTypeIQ4_XS:
            if (ne0 % 256 != 0) throw std::runtime_error("GGML IQ4_XS ne0 must be multiple of 256");
            return checked_mul_size_extra(ne0 / 256, sizeof(RawBlockIQ4_XS), "row_bytes(IQ4_XS)");
        default:
            throw std::runtime_error("Unsupported extra GGML quantization type=" + std::to_string(t));
    }
}

namespace detail {

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void unpack_q3_k_scales(const uint8_t* raw_scales, int8_t out_scales[16]) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4]{};
    std::memcpy(aux, raw_scales, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    std::memcpy(out_scales, aux, 16);
}

inline void dequant_q3_k_block(const RawBlockQ3_K& blk, float* y) {
    const float d_all = fp16_to_f32(blk.d);
    int8_t scales[16]{};
    unpack_q3_k_scales(blk.scales, scales);
    const uint8_t* q = blk.qs;
    const uint8_t* hm = blk.hmask;
    uint16_t m = 1;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            const float dl0 = d_all * static_cast<float>(static_cast<int32_t>(scales[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int qv = static_cast<int>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                *y++ = dl0 * static_cast<float>(qv);
            }
            const float dl1 = d_all * static_cast<float>(static_cast<int32_t>(scales[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int qv = static_cast<int>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                *y++ = dl1 * static_cast<float>(qv);
            }
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

inline void dequant_q5_k_block(const RawBlockQ5_K& blk, float* y) {
    const float d = fp16_to_f32(blk.d);
    const float dmin = fp16_to_f32(blk.dmin);
    const uint8_t* ql = blk.qs;
    const uint8_t* qh = blk.qh;
    int is = 0;
    uint16_t u1 = 1;
    uint16_t u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc1 = 0, m1_u = 0, sc2 = 0, m2_u = 0;
        get_scale_min_k4(is + 0, blk.scales, sc1, m1_u);
        get_scale_min_k4(is + 1, blk.scales, sc2, m2_u);
        const float d1 = d * static_cast<float>(sc1);
        const float min1 = dmin * static_cast<float>(m1_u);
        const float d2 = d * static_cast<float>(sc2);
        const float min2 = dmin * static_cast<float>(m2_u);
        for (int l = 0; l < 32; ++l) {
            const int qv = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
            y[j + l] = d1 * static_cast<float>(qv) - min1;
        }
        for (int l = 0; l < 32; ++l) {
            const int qv = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
            y[j + 32 + l] = d2 * static_cast<float>(qv) - min2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

inline void dequant_iq4_nl_block(const RawBlockIQ4_NL& blk, float* y) {
    const float d = fp16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        y[j + 0] = d * static_cast<float>(kvalues_iq4nl[blk.qs[j] & 0x0Fu]);
        y[j + 16] = d * static_cast<float>(kvalues_iq4nl[blk.qs[j] >> 4]);
    }
}

inline void dequant_iq4_xs_block(const RawBlockIQ4_XS& blk, float* y) {
    const float d = fp16_to_f32(blk.d);
    const uint8_t* qs = blk.qs;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                       (((blk.scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0Fu]);
            y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
        }
        y += 32;
        qs += 16;
    }
}

#if defined(__ARM_NEON) && defined(__aarch64__)
inline int32_t neon_dot16_s8(int8x16_t wq, const int8_t* xp) {
    const int8x16_t vx = vld1q_s8(xp);
    int32x4_t acc = vpaddlq_s16(vmull_s8(vget_low_s8(wq), vget_low_s8(vx)));
    acc = vpadalq_s16(acc, vmull_high_s8(wq, vx));
    return vaddvq_s32(acc);
}
#endif

} // namespace detail

inline void dequantize_extra_row(uint32_t t, const void* src, size_t cols, float* dst) {
    (void)extra_row_bytes(t, cols);
    switch (t) {
        case kTypeQ3_K: {
            const auto* b = static_cast<const RawBlockQ3_K*>(src);
            const size_t nb = cols / 256;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_q3_k_block(b[i], dst + i * 256);
            }
            return;
        }
        case kTypeQ5_K: {
            const auto* b = static_cast<const RawBlockQ5_K*>(src);
            const size_t nb = cols / 256;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_q5_k_block(b[i], dst + i * 256);
            }
            return;
        }
        case kTypeIQ4_NL: {
            const auto* b = static_cast<const RawBlockIQ4_NL*>(src);
            const size_t nb = cols / 32;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_iq4_nl_block(b[i], dst + i * 32);
            }
            return;
        }
        case kTypeIQ4_XS: {
            const auto* b = static_cast<const RawBlockIQ4_XS*>(src);
            const size_t nb = cols / 256;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_iq4_xs_block(b[i], dst + i * 256);
            }
            return;
        }
        default:
            throw std::runtime_error("Unsupported extra GGML quantization type=" + std::to_string(t));
    }
}

inline float dot_extra_row_q8_0(uint32_t t, const void* row_ptr, size_t cols, const BlockQ8_0* x_q8) {
    (void)extra_row_bytes(t, cols);
    if (!x_q8) {
        throw std::invalid_argument("dot_extra_row_q8_0 requires non-null x_q8");
    }

    switch (t) {
        case kTypeQ3_K: {
            const auto* w = static_cast<const RawBlockQ3_K*>(row_ptr);
            const size_t nb = cols / 256;
            float sumf = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD)
            const uint8x16_t mask_03 = vdupq_n_u8(0x03u);
            const uint8x16_t mask_04 = vdupq_n_u8(0x04u);
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < nb; ++i) {
                const float d_all = fp16_to_f32(w[i].d);
                int8_t scales[16]{};
                detail::unpack_q3_k_scales(w[i].scales, scales);
                const uint8_t* q = w[i].qs;
                const uint8x16_t hm0 = vld1q_u8(w[i].hmask + 0);
                const uint8x16_t hm1 = vld1q_u8(w[i].hmask + 16);
                const BlockQ8_0* xb = x_q8 + i * 8;
                uint16_t m = 1;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8x16_t q0 = vld1q_u8(q + 0);
                    const uint8x16_t q1 = vld1q_u8(q + 16);
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(m));
                        const int8x16_t vsh = vdupq_n_s8(static_cast<int8_t>(-shift));
                        const uint8x16_t a0 = vandq_u8(vshlq_u8(q0, vsh), mask_03);
                        const uint8x16_t a1 = vandq_u8(vshlq_u8(q1, vsh), mask_03);
                        const uint8x16_t s0 = vandq_u8(vmvnq_u8(vtstq_u8(hm0, vm)), mask_04);
                        const uint8x16_t s1 = vandq_u8(vmvnq_u8(vtstq_u8(hm1, vm)), mask_04);
                        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(a0), vreinterpretq_s8_u8(s0));
                        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(a1), vreinterpretq_s8_u8(s1));

                        const BlockQ8_0& xb_j = xb[n * 4 + j];
                        const int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb_j.qs + 0));
                        const int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(xb_j.qs + 16));
                        const int32_t sc0 = static_cast<int32_t>(scales[is + 0]) - 32;
                        const int32_t sc1 = static_cast<int32_t>(scales[is + 1]) - 32;
                        int32x4_t ps = vmulq_n_s32(p0, sc0);
                        ps = vmlaq_n_s32(ps, p1, sc1);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(ps), vdupq_n_f32(d_all * xb_j.d));
                        shift += 2;
                        m <<= 1;
                        is += 2;
                    }
                    q += 32;
                }
            }
            sumf = vaddvq_f32(acc);
#elif defined(__ARM_NEON) && defined(__aarch64__)
            const uint8x16_t mask_03 = vdupq_n_u8(0x03u);
            const uint8x16_t mask_04 = vdupq_n_u8(0x04u);
            for (size_t i = 0; i < nb; ++i) {
                const float d_all = fp16_to_f32(w[i].d);
                int8_t scales[16]{};
                detail::unpack_q3_k_scales(w[i].scales, scales);
                const uint8_t* q = w[i].qs;
                const uint8x16_t hm0 = vld1q_u8(w[i].hmask + 0);
                const uint8x16_t hm1 = vld1q_u8(w[i].hmask + 16);
                const BlockQ8_0* xb = x_q8 + i * 8;
                uint16_t m = 1;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    const uint8x16_t q0 = vld1q_u8(q + 0);
                    const uint8x16_t q1 = vld1q_u8(q + 16);
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(m));
                        const int8x16_t vsh = vdupq_n_s8(static_cast<int8_t>(-shift));
                        const uint8x16_t a0 = vandq_u8(vshlq_u8(q0, vsh), mask_03);
                        const uint8x16_t a1 = vandq_u8(vshlq_u8(q1, vsh), mask_03);
                        const uint8x16_t s0 = vandq_u8(vmvnq_u8(vtstq_u8(hm0, vm)), mask_04);
                        const uint8x16_t s1 = vandq_u8(vmvnq_u8(vtstq_u8(hm1, vm)), mask_04);
                        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(a0), vreinterpretq_s8_u8(s0));
                        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(a1), vreinterpretq_s8_u8(s1));

                        const BlockQ8_0& xb_j = xb[n * 4 + j];
                        const int32_t isum0 = detail::neon_dot16_s8(w0, xb_j.qs + 0);
                        const int32_t isum1 = detail::neon_dot16_s8(w1, xb_j.qs + 16);
                        const int32_t sc0 = static_cast<int32_t>(scales[is + 0]) - 32;
                        const int32_t sc1 = static_cast<int32_t>(scales[is + 1]) - 32;
                        sumf += d_all * xb_j.d * static_cast<float>(sc0 * isum0 + sc1 * isum1);
                        shift += 2;
                        m <<= 1;
                        is += 2;
                    }
                    q += 32;
                }
            }
#else
            for (size_t i = 0; i < nb; ++i) {
                const float d_all = fp16_to_f32(w[i].d);
                int8_t scales[16]{};
                detail::unpack_q3_k_scales(w[i].scales, scales);
                const uint8_t* q = w[i].qs;
                const uint8_t* hm = w[i].hmask;
                const BlockQ8_0* xb = x_q8 + i * 8;
                uint16_t m = 1;
                int is = 0;
                for (int n = 0; n < 2; ++n) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        const BlockQ8_0& xb_j = xb[n * 4 + j];
                        int32_t isum0 = 0;
                        int32_t isum1 = 0;
                        for (int l = 0; l < 16; ++l) {
                            const int32_t q0 = static_cast<int32_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                            const int32_t q1 = static_cast<int32_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                            isum0 += q0 * xb_j.qs[l];
                            isum1 += q1 * xb_j.qs[l + 16];
                        }
                        const int32_t sc0 = static_cast<int32_t>(scales[is + 0]) - 32;
                        const int32_t sc1 = static_cast<int32_t>(scales[is + 1]) - 32;
                        sumf += d_all * xb_j.d * static_cast<float>(sc0 * isum0 + sc1 * isum1);
                        shift += 2;
                        m <<= 1;
                        is += 2;
                    }
                    q += 32;
                }
            }
#endif
            return sumf;
        }
        case kTypeQ5_K: {
            const auto* w = static_cast<const RawBlockQ5_K*>(row_ptr);
            const size_t nb = cols / 256;
            float sumf = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD)
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            const uint8x16_t v16 = vdupq_n_u8(16u);
            float32x4_t acc_pos = vdupq_n_f32(0.0f);
            float min_total = 0.0f;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_f32(w[i].d);
                const float dmin = fp16_to_f32(w[i].dmin);
                const uint8_t* ql = w[i].qs;
                const uint8x16_t qha = vld1q_u8(w[i].qh + 0);
                const uint8x16_t qhb = vld1q_u8(w[i].qh + 16);
                const BlockQ8_0* xb = x_q8 + i * 8;
                int is = 0;
                uint16_t u1 = 1;
                uint16_t u2 = 2;
                for (int il = 0; il < 4; ++il) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    detail::get_scale_min_k4(is + 0, w[i].scales, sc1, m1);
                    detail::get_scale_min_k4(is + 1, w[i].scales, sc2, m2);

                    const uint8x16_t qa = vld1q_u8(ql + 0);
                    const uint8x16_t qb = vld1q_u8(ql + 16);
                    const uint8x16_t vu1 = vdupq_n_u8(static_cast<uint8_t>(u1));
                    const uint8x16_t vu2 = vdupq_n_u8(static_cast<uint8_t>(u2));

                    const int8x16_t q_lo_a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qa, mask_0f), vandq_u8(vtstq_u8(qha, vu1), v16)));
                    const int8x16_t q_lo_b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb, mask_0f), vandq_u8(vtstq_u8(qhb, vu1), v16)));
                    const int8x16_t q_hi_a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qa, 4), vandq_u8(vtstq_u8(qha, vu2), v16)));
                    const int8x16_t q_hi_b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb, 4), vandq_u8(vtstq_u8(qhb, vu2), v16)));

                    const BlockQ8_0& xb0 = xb[il * 2 + 0];
                    const BlockQ8_0& xb1 = xb[il * 2 + 1];
                    int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), q_lo_a, vld1q_s8(xb0.qs));
                    p0 = vdotq_s32(p0, q_lo_b, vld1q_s8(xb0.qs + 16));
                    int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), q_hi_a, vld1q_s8(xb1.qs));
                    p1 = vdotq_s32(p1, q_hi_b, vld1q_s8(xb1.qs + 16));

                    acc_pos = vfmaq_f32(acc_pos, vcvtq_f32_s32(p0), vdupq_n_f32(d * xb0.d * static_cast<float>(sc1)));
                    acc_pos = vfmaq_f32(acc_pos, vcvtq_f32_s32(p1), vdupq_n_f32(d * xb1.d * static_cast<float>(sc2)));
                    min_total += dmin * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                                         xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            sumf = vaddvq_f32(acc_pos) - min_total;
#elif defined(__ARM_NEON) && defined(__aarch64__)
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            const uint8x16_t v16 = vdupq_n_u8(16u);
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_f32(w[i].d);
                const float dmin = fp16_to_f32(w[i].dmin);
                const uint8_t* ql = w[i].qs;
                const uint8x16_t qha = vld1q_u8(w[i].qh + 0);
                const uint8x16_t qhb = vld1q_u8(w[i].qh + 16);
                const BlockQ8_0* xb = x_q8 + i * 8;
                int is = 0;
                uint16_t u1 = 1;
                uint16_t u2 = 2;
                for (int il = 0; il < 4; ++il) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    detail::get_scale_min_k4(is + 0, w[i].scales, sc1, m1);
                    detail::get_scale_min_k4(is + 1, w[i].scales, sc2, m2);

                    const uint8x16_t qa = vld1q_u8(ql + 0);
                    const uint8x16_t qb = vld1q_u8(ql + 16);
                    const uint8x16_t vu1 = vdupq_n_u8(static_cast<uint8_t>(u1));
                    const uint8x16_t vu2 = vdupq_n_u8(static_cast<uint8_t>(u2));

                    const int8x16_t q_lo_a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qa, mask_0f), vandq_u8(vtstq_u8(qha, vu1), v16)));
                    const int8x16_t q_lo_b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb, mask_0f), vandq_u8(vtstq_u8(qhb, vu1), v16)));
                    const int8x16_t q_hi_a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qa, 4), vandq_u8(vtstq_u8(qha, vu2), v16)));
                    const int8x16_t q_hi_b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb, 4), vandq_u8(vtstq_u8(qhb, vu2), v16)));

                    const BlockQ8_0& xb0 = xb[il * 2 + 0];
                    const BlockQ8_0& xb1 = xb[il * 2 + 1];
                    const int32_t isum0 = detail::neon_dot16_s8(q_lo_a, xb0.qs) + detail::neon_dot16_s8(q_lo_b, xb0.qs + 16);
                    const int32_t isum1 = detail::neon_dot16_s8(q_hi_a, xb1.qs) + detail::neon_dot16_s8(q_hi_b, xb1.qs + 16);

                    sumf += d * (xb0.d * static_cast<float>(static_cast<int32_t>(sc1) * isum0) +
                                 xb1.d * static_cast<float>(static_cast<int32_t>(sc2) * isum1))
                          - dmin * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                                    xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
#else
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_f32(w[i].d);
                const float dmin = fp16_to_f32(w[i].dmin);
                const uint8_t* ql = w[i].qs;
                const uint8_t* qh = w[i].qh;
                const BlockQ8_0* xb = x_q8 + i * 8;
                int is = 0;
                uint16_t u1 = 1;
                uint16_t u2 = 2;
                for (int il = 0; il < 4; ++il) {
                    uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                    detail::get_scale_min_k4(is + 0, w[i].scales, sc1, m1);
                    detail::get_scale_min_k4(is + 1, w[i].scales, sc2, m2);

                    const BlockQ8_0& xb0 = xb[il * 2 + 0];
                    const BlockQ8_0& xb1 = xb[il * 2 + 1];
                    int32_t isum0 = 0;
                    int32_t isum1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        const int32_t q0 = static_cast<int32_t>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        const int32_t q1 = static_cast<int32_t>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        isum0 += q0 * xb0.qs[l];
                        isum1 += q1 * xb1.qs[l];
                    }
                    sumf += d * (xb0.d * static_cast<float>(static_cast<int32_t>(sc1) * isum0) +
                                 xb1.d * static_cast<float>(static_cast<int32_t>(sc2) * isum1))
                          - dmin * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                                    xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
#endif
            return sumf;
        }
        case kTypeIQ4_NL: {
            const auto* w = static_cast<const RawBlockIQ4_NL*>(row_ptr);
            const size_t nb = cols / 32;
            float sumf = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD)
            const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < nb; ++i) {
                const uint8x16_t qa = vld1q_u8(w[i].qs);
                const int8x16_t q_lo = vqtbl1q_s8(lut, vandq_u8(qa, mask_0f));
                const int8x16_t q_hi = vqtbl1q_s8(lut, vshrq_n_u8(qa, 4));
                int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), q_lo, vld1q_s8(x_q8[i].qs));
                p32 = vdotq_s32(p32, q_hi, vld1q_s8(x_q8[i].qs + 16));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(fp16_to_f32(w[i].d) * x_q8[i].d));
            }
            sumf = vaddvq_f32(acc);
#elif defined(__ARM_NEON) && defined(__aarch64__)
            const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            for (size_t i = 0; i < nb; ++i) {
                const uint8x16_t qa = vld1q_u8(w[i].qs);
                const int8x16_t q_lo = vqtbl1q_s8(lut, vandq_u8(qa, mask_0f));
                const int8x16_t q_hi = vqtbl1q_s8(lut, vshrq_n_u8(qa, 4));
                const int32_t isum = detail::neon_dot16_s8(q_lo, x_q8[i].qs) +
                                     detail::neon_dot16_s8(q_hi, x_q8[i].qs + 16);
                sumf += fp16_to_f32(w[i].d) * x_q8[i].d * static_cast<float>(isum);
            }
#else
            for (size_t i = 0; i < nb; ++i) {
                int32_t isum = 0;
                for (int j = 0; j < 16; ++j) {
                    isum += static_cast<int32_t>(kvalues_iq4nl[w[i].qs[j] & 0x0Fu]) * x_q8[i].qs[j] +
                            static_cast<int32_t>(kvalues_iq4nl[w[i].qs[j] >> 4]) * x_q8[i].qs[j + 16];
                }
                sumf += fp16_to_f32(w[i].d) * x_q8[i].d * static_cast<float>(isum);
            }
#endif
            return sumf;
        }
        case kTypeIQ4_XS: {
            const auto* w = static_cast<const RawBlockIQ4_XS*>(row_ptr);
            const size_t nb = cols / 256;
            float sumf = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD)
            const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_f32(w[i].d);
                const uint8_t* qs = w[i].qs;
                const BlockQ8_0* xb = x_q8 + i * 8;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((w[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((w[i].scales_h >> (2 * ib)) & 3) << 4);
                    const uint8x16_t qa = vld1q_u8(qs);
                    const int8x16_t q_lo = vqtbl1q_s8(lut, vandq_u8(qa, mask_0f));
                    const int8x16_t q_hi = vqtbl1q_s8(lut, vshrq_n_u8(qa, 4));
                    int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), q_lo, vld1q_s8(xb[ib].qs));
                    p32 = vdotq_s32(p32, q_hi, vld1q_s8(xb[ib].qs + 16));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(d * xb[ib].d * static_cast<float>(ls - 32)));
                    qs += 16;
                }
            }
            sumf = vaddvq_f32(acc);
#elif defined(__ARM_NEON) && defined(__aarch64__)
            const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_f32(w[i].d);
                const uint8_t* qs = w[i].qs;
                const BlockQ8_0* xb = x_q8 + i * 8;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((w[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((w[i].scales_h >> (2 * ib)) & 3) << 4);
                    const uint8x16_t qa = vld1q_u8(qs);
                    const int8x16_t q_lo = vqtbl1q_s8(lut, vandq_u8(qa, mask_0f));
                    const int8x16_t q_hi = vqtbl1q_s8(lut, vshrq_n_u8(qa, 4));
                    const int32_t isum = detail::neon_dot16_s8(q_lo, xb[ib].qs) +
                                         detail::neon_dot16_s8(q_hi, xb[ib].qs + 16);
                    sumf += d * xb[ib].d * static_cast<float>((ls - 32) * isum);
                    qs += 16;
                }
            }
#else
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_f32(w[i].d);
                const uint8_t* qs = w[i].qs;
                const BlockQ8_0* xb = x_q8 + i * 8;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((w[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                   (((w[i].scales_h >> (2 * ib)) & 3) << 4);
                    int32_t isum = 0;
                    for (int j = 0; j < 16; ++j) {
                        isum += static_cast<int32_t>(kvalues_iq4nl[qs[j] & 0x0Fu]) * xb[ib].qs[j] +
                                static_cast<int32_t>(kvalues_iq4nl[qs[j] >> 4]) * xb[ib].qs[j + 16];
                    }
                    sumf += d * xb[ib].d * static_cast<float>((ls - 32) * isum);
                    qs += 16;
                }
            }
#endif
            return sumf;
        }
        default:
            throw std::runtime_error("Unsupported extra GGML quantization type=" + std::to_string(t));
    }
}

inline float dot_extra_row_f32(uint32_t t, const void* row_ptr, size_t cols, const float* x_f32) {
    (void)extra_row_bytes(t, cols);
    if (!x_f32) {
        throw std::invalid_argument("dot_extra_row_f32 requires non-null x_f32");
    }

    float buf[256]{};
    float sum = 0.0f;
    switch (t) {
        case kTypeQ3_K: {
            const auto* b = static_cast<const RawBlockQ3_K*>(row_ptr);
            const size_t nb = cols / 256;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_q3_k_block(b[i], buf);
                const float* xp = x_f32 + i * 256;
                for (int k = 0; k < 256; ++k) sum += buf[k] * xp[k];
            }
            return sum;
        }
        case kTypeQ5_K: {
            const auto* b = static_cast<const RawBlockQ5_K*>(row_ptr);
            const size_t nb = cols / 256;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_q5_k_block(b[i], buf);
                const float* xp = x_f32 + i * 256;
                for (int k = 0; k < 256; ++k) sum += buf[k] * xp[k];
            }
            return sum;
        }
        case kTypeIQ4_NL: {
            const auto* b = static_cast<const RawBlockIQ4_NL*>(row_ptr);
            const size_t nb = cols / 32;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_iq4_nl_block(b[i], buf);
                const float* xp = x_f32 + i * 32;
                for (int k = 0; k < 32; ++k) sum += buf[k] * xp[k];
            }
            return sum;
        }
        case kTypeIQ4_XS: {
            const auto* b = static_cast<const RawBlockIQ4_XS*>(row_ptr);
            const size_t nb = cols / 256;
            for (size_t i = 0; i < nb; ++i) {
                detail::dequant_iq4_xs_block(b[i], buf);
                const float* xp = x_f32 + i * 256;
                for (int k = 0; k < 256; ++k) sum += buf[k] * xp[k];
            }
            return sum;
        }
        default:
            throw std::runtime_error("Unsupported extra GGML quantization type=" + std::to_string(t));
    }
}

} // namespace offram::quants_extra
