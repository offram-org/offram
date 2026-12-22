#include "gguf_model.hpp"
#include "gguf_quants_extra.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread.h>
#include <sys/sysctl.h>
#endif
#endif

#if defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <emmintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace offram {

namespace {

#if defined(__F16C__)
inline float fp16_to_fp32(uint16_t h) {
    return _cvtsh_ss(h);
}
#elif defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || (defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE))
inline float fp16_to_fp32(uint16_t h) {
    __fp16 fh;
    std::memcpy(&fh, &h, sizeof(h));
    return static_cast<float>(fh);
}
#elif defined(__ARM_NEON) && (defined(__ARM_FP16_FORMAT_IEEE) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
inline float fp16_to_fp32(uint16_t h) {
    uint16x4_t v = vdup_n_u16(h);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(v)), 0);
}
#else
struct Fp16Lut {
    float table[65536];
    Fp16Lut() {
        for (uint32_t i = 0; i < 65536; ++i) {
            uint32_t sign = (i & 0x8000u) << 16;
            uint32_t exp = (i >> 10) & 0x1Fu;
            uint32_t mant = i & 0x03FFu;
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
                    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
                }
            } else if (exp == 31) {
                bits = sign | 0x7F800000u | (mant << 13);
            } else {
                bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            table[i] = f;
        }
    }
};
const Fp16Lut g_fp16_lut{};
inline float fp16_to_fp32(uint16_t h) {
    return g_fp16_lut.table[h];
}
#endif

#pragma pack(push, 1)
struct RawBlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct RawBlockQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
};
struct RawBlockQ5_0 {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct RawBlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct RawBlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct RawBlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct RawBlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
#pragma pack(pop)

inline size_t checked_mul_size(uint64_t a, uint64_t b, const char* ctx) {
    if (a != 0 && b > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / a) {
        throw std::runtime_error(std::string("Integer overflow computing ") + ctx);
    }
    return static_cast<size_t>(a * b);
}

inline uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* ctx) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::runtime_error(std::string("Integer overflow computing ") + ctx);
    }
    return a * b;
}

inline std::string ggml_type_label(GgmlType t) {
    switch (static_cast<uint32_t>(t)) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 39: return "MXFP4";
        default: return "type=" + std::to_string(static_cast<uint32_t>(t));
    }
}

size_t ggml_row_bytes(GgmlType t, uint64_t ne0) {
    if (ne0 == 0) {
        throw std::runtime_error("GGML tensor ne0 must be > 0");
    }
    switch (t) {
        case GgmlType::F32:  return checked_mul_size(ne0, 4, "row_bytes(F32)");
        case GgmlType::F16:  return checked_mul_size(ne0, 2, "row_bytes(F16)");
        case GgmlType::Q4_0:
            if (ne0 % 32 != 0) throw std::runtime_error("GGML Q4_0 ne0 must be multiple of 32");
            return checked_mul_size(ne0 / 32, sizeof(RawBlockQ4_0), "row_bytes(Q4_0)");
        case GgmlType::Q4_1:
            if (ne0 % 32 != 0) throw std::runtime_error("GGML Q4_1 ne0 must be multiple of 32");
            return checked_mul_size(ne0 / 32, sizeof(RawBlockQ4_1), "row_bytes(Q4_1)");
        case GgmlType::Q5_0:
            if (ne0 % 32 != 0) throw std::runtime_error("GGML Q5_0 ne0 must be multiple of 32");
            return checked_mul_size(ne0 / 32, sizeof(RawBlockQ5_0), "row_bytes(Q5_0)");
        case GgmlType::Q5_1:
            if (ne0 % 32 != 0) throw std::runtime_error("GGML Q5_1 ne0 must be multiple of 32");
            return checked_mul_size(ne0 / 32, sizeof(RawBlockQ5_1), "row_bytes(Q5_1)");
        case GgmlType::Q8_0:
            if (ne0 % 32 != 0) throw std::runtime_error("GGML Q8_0 ne0 must be multiple of 32");
            return checked_mul_size(ne0 / 32, sizeof(RawBlockQ8_0), "row_bytes(Q8_0)");
        case GgmlType::Q4_K:
            if (ne0 % 256 != 0) throw std::runtime_error("GGML Q4_K ne0 must be multiple of 256");
            return checked_mul_size(ne0 / 256, sizeof(RawBlockQ4_K), "row_bytes(Q4_K)");
        case GgmlType::Q6_K:
            if (ne0 % 256 != 0) throw std::runtime_error("GGML Q6_K ne0 must be multiple of 256");
            return checked_mul_size(ne0 / 256, sizeof(RawBlockQ6_K), "row_bytes(Q6_K)");
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q5_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ4_NL:
        case GgmlType::IQ4_XS:
        case GgmlType::BF16:
        case GgmlType::MXFP4:
            return quants_extra::extra_row_bytes(static_cast<uint32_t>(t), ne0);
        default:
            throw std::runtime_error("Unsupported GGUF tensor quantization '" + ggml_type_label(t) + "' (ID " + std::to_string(static_cast<uint32_t>(t)) + "; supported: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, BF16, MXFP4)");
    }
}

inline uint64_t gguf_scalar_elem_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

template <typename Cursor>
void skip_gguf_value(Cursor& cur, uint32_t vtype, int depth = 0) {
    if (depth > 32) {
        throw std::runtime_error("GGUF nested array depth exceeded");
    }
    switch (vtype) {
        case 0: case 1: case 7: cur.skip_bytes(1); break;
        case 2: case 3: cur.skip_bytes(2); break;
        case 4: case 5: case 6: cur.skip_bytes(4); break;
        case 10: case 11: case 12: cur.skip_bytes(8); break;
        case 8: {
            const uint64_t len = cur.template read<uint64_t>();
            cur.skip_bytes(len);
            break;
        }
        case 9: {
            const uint32_t elem_type = cur.template read<uint32_t>();
            const uint64_t n = cur.template read<uint64_t>();
            const uint64_t elem_size = gguf_scalar_elem_size(elem_type);
            if (elem_size > 0) {
                if (n > cur.remaining() / elem_size) {
                    throw std::runtime_error("GGUF array exceeds file size");
                }
                cur.skip_bytes(n * elem_size);
            } else {
                if (n > cur.remaining()) {
                    throw std::runtime_error("GGUF array exceeds file size");
                }
                for (uint64_t i = 0; i < n; ++i) skip_gguf_value(cur, elem_type, depth + 1);
            }
            break;
        }
        default:
            throw std::runtime_error("Unknown GGUF metadata type: " + std::to_string(vtype));
    }
}

struct BinaryCursor {
    const uint8_t* base = nullptr;
    size_t size = 0;
    size_t pos = 0;

    uint64_t remaining() const {
        return (pos <= size) ? static_cast<uint64_t>(size - pos) : 0;
    }

    template <typename T>
    T read() {
        if (pos > size || sizeof(T) > size - pos) throw std::runtime_error("GGUF unexpected EOF");
        T val{};
        std::memcpy(&val, base + pos, sizeof(T));
        pos += sizeof(T);
        return val;
    }

    void skip_bytes(uint64_t n) {
        if (pos > size || n > static_cast<uint64_t>(size - pos)) {
            throw std::runtime_error("GGUF unexpected EOF");
        }
        pos += static_cast<size_t>(n);
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (pos > size || len > static_cast<uint64_t>(size - pos)) throw std::runtime_error("GGUF string EOF");
        std::string s(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return s;
    }
};

struct StreamCursor {
    FILE* fp = nullptr;
    uint64_t file_size = 0;
    uint64_t pos = 0;

    uint64_t remaining() const {
        return (pos <= file_size) ? (file_size - pos) : 0;
    }

    template <typename T>
    T read() {
        if (pos > file_size || sizeof(T) > file_size - pos) throw std::runtime_error("GGUF unexpected EOF");
        T val{};
        if (std::fread(&val, sizeof(T), 1, fp) != 1) throw std::runtime_error("GGUF read failed");
        pos += sizeof(T);
        return val;
    }

    void skip_bytes(uint64_t n) {
        if (pos > file_size || n > file_size - pos) throw std::runtime_error("GGUF unexpected EOF");
        if (n == 0) return;
#ifdef _WIN32
        if (_fseeki64(fp, static_cast<long long>(n), SEEK_CUR) != 0) {
            throw std::runtime_error("GGUF seek failed");
        }
#else
        if (fseeko(fp, static_cast<off_t>(n), SEEK_CUR) != 0) {
            throw std::runtime_error("GGUF seek failed");
        }
#endif
        pos += n;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (pos > file_size || len > file_size - pos) throw std::runtime_error("GGUF string EOF");
        if (len > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            throw std::runtime_error("GGUF string too large");
        }
        std::string s(static_cast<size_t>(len), '\0');
        if (len > 0 && std::fread(s.data(), static_cast<size_t>(len), 1, fp) != 1) {
            throw std::runtime_error("GGUF string read failed");
        }
        pos += len;
        return s;
    }
};

template <typename Cursor>
uint32_t read_u32_meta(Cursor& cur, uint32_t vtype, const std::string& key) {
    if (vtype == 4) return cur.template read<uint32_t>();
    if (vtype == 5) return static_cast<uint32_t>(cur.template read<int32_t>());
    if (vtype == 10) {
        const uint64_t v = cur.template read<uint64_t>();
        if (v > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Integer metadata overflow for " + key);
        }
        return static_cast<uint32_t>(v);
    }
    throw std::runtime_error("Unexpected int metadata type for " + key);
}

template <typename Cursor>
float read_f32_meta(Cursor& cur, uint32_t vtype, const std::string& key) {
    if (vtype == 6) return cur.template read<float>();
    if (vtype == 12) return static_cast<float>(cur.template read<double>());
    throw std::runtime_error("Unexpected float metadata type for " + key);
}

std::string file_type_to_quant_name(uint32_t ft) {
    switch (ft) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 4:  return "Q4_1";
        case 7:  return "Q8_0";
        case 8:  return "Q5_0";
        case 9:  return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        case 38: return "MXFP4_MOE";
        default: return "";
    }
}

std::string ggml_type_to_quant_name(uint32_t t) {
    switch (t) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 6:  return "Q5_0";
        case 7:  return "Q5_1";
        case 8:  return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 23: return "IQ4_XS";
        case 30: return "BF16";
        case 39: return "MXFP4";
        default: return "TYPE_" + std::to_string(t);
    }
}

std::string format_byte_hex_token(unsigned char b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned int>(b));
    return std::string(buf);
}

std::string replace_sentencepiece_spaces(std::string s) {
    static constexpr const char kSpSpace[] = "\xE2\x96\x81";
    size_t pos = 0;
    while ((pos = s.find(kSpSpace, pos)) != std::string::npos) {
        s.replace(pos, 3, 1, ' ');
        ++pos;
    }
    return s;
}

struct Gpt2ByteCodec {
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    Gpt2ByteCodec() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;

        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
            std::string u;
            if (cp < 0x80) {
                u.push_back(static_cast<char>(cp));
            } else {
                u.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                u.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = static_cast<uint8_t>(b);
        }
    }

    static const Gpt2ByteCodec& instance() {
        static const Gpt2ByteCodec inst;
        return inst;
    }
};

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    sum128 = _mm_add_ss(sum128, _mm_movehdup_ps(sum128));
    return _mm_cvtss_f32(sum128);
}
#endif

inline float dot_row_q4_0_q8_0(const RawBlockQ4_0* w_row, const BlockQ8_0* x_row, size_t n_blocks) {
#if defined(__AVX2__)
    // Single accumulator matches dot_row_q4_0_q8_0_batch8 bit-for-bit across B=1..8
    __m256 acc0 = _mm256_setzero_ps();
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float bias0 = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        bias0 += d * static_cast<float>(8 * x_row[b].isum());
        __m128i q4_128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row[b].qs));
        __m256i nibbles = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q4_128, 4), q4_128), low_mask);
        __m256i prod32 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(nibbles, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_row[b].qs))),
            ones16);
        acc0 = quants_extra::detail::avx2_fmadd_ps(_mm256_cvtepi32_ps(prod32), _mm256_set1_ps(d), acc0);
    }
    return hsum256_ps(acc0) - bias0;
#elif defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(8);
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t b = 0;
    for (; b + 4 <= n_blocks; b += 4) {
        uint16x4_t h4 = vdup_n_u16(w_row[b].d);
        h4 = vset_lane_u16(w_row[b + 1].d, h4, 1);
        h4 = vset_lane_u16(w_row[b + 2].d, h4, 2);
        h4 = vset_lane_u16(w_row[b + 3].d, h4, 3);
        const float32x4_t wd = vcvt_f32_f16(vreinterpret_f16_u16(h4));
        const float32x4_t xd = { x_row[b].d, x_row[b + 1].d, x_row[b + 2].d, x_row[b + 3].d };
        const float32x4_t df = vmulq_f32(wd, xd);
        auto step_lane = [&](auto lane_tag) {
            constexpr int k = decltype(lane_tag)::value;
            const uint8x16_t q4 = vld1q_u8(w_row[b + k].qs);
            const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask_0f)), bias_8);
            const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), bias_8);
            int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x_row[b + k].qs));
            p32 = vdotq_s32(p32, w_hi, vld1q_s8(x_row[b + k].qs + 16));
            acc = vfmaq_laneq_f32(acc, vcvtq_f32_s32(p32), df, k);
        };
        step_lane(std::integral_constant<int, 0>{});
        step_lane(std::integral_constant<int, 1>{});
        step_lane(std::integral_constant<int, 2>{});
        step_lane(std::integral_constant<int, 3>{});
    }
    for (; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        const uint8x16_t q4 = vld1q_u8(w_row[b].qs);
        const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask_0f)), bias_8);
        const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), bias_8);
        int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x_row[b].qs));
        p32 = vdotq_s32(p32, w_hi, vld1q_s8(x_row[b].qs + 16));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(d));
    }
    return vaddvq_f32(acc);
#elif defined(__ARM_NEON)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(8);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        const uint8x16_t q4 = vld1q_u8(w_row[b].qs);
        const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask_0f)), bias_8);
        const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), bias_8);
        const int8x16_t x_lo = vld1q_s8(x_row[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_row[b].qs + 16);
        const int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
        const int16x8_t p1 = vmull_high_s8(w_lo, x_lo);
        const int16x8_t p2 = vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi));
        const int16x8_t p3 = vmull_high_s8(w_hi, x_hi);
        const int16x8_t p_sum16 = vaddq_s16(vaddq_s16(p0, p1), vaddq_s16(p2, p3));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vpaddlq_s16(p_sum16)), vdupq_n_f32(d));
    }
    return vaddvq_f32(acc);
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            int v0 = (w_row[b].qs[j] & 0x0F) - 8;
            int v1 = (w_row[b].qs[j] >> 4) - 8;
            isum += v0 * x_row[b].qs[j] + v1 * x_row[b].qs[j + 16];
        }
        total += static_cast<float>(isum) * d;
    }
    return total;
#endif
}

#if defined(__AVX2__)
// Register-tiled 8-batch Q4_0 * Q8_0 kernel: unpacks each 18B Q4_0 block ONCE across 8 batch tokens
// and pipelines 8 independent FMA accumulators (eliminates Zen+ 5-cycle FMA stalls and 7/8 of nibble unpacks!).
inline void dot_row_q4_0_q8_0_batch8(const RawBlockQ4_0* w_row, const BlockQ8_0* x_batch,
                                     size_t nb_q8, float bval, size_t out_stride, float* y_col) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (size_t blk = 0; blk < nb_q8; ++blk) {
        const float wd = fp16_to_fp32(w_row[blk].d);
        __m128i q4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row[blk].qs));
        __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q4, 4), q4), low_mask);

        #define STEP_B8(IDX, ACC, CORR)                                                                         \
            do {                                                                                                \
                const BlockQ8_0& xb = x_batch[(IDX) * nb_q8 + blk];                                             \
                const float d = wd * xb.d;                                                                      \
                (CORR) += d * static_cast<float>(8 * xb.isum());                                                \
                __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));                       \
                __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(nib, q8), ones16);                         \
                (ACC) = quants_extra::detail::avx2_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), (ACC));              \
            } while (0)

        STEP_B8(0, a0, c0); STEP_B8(1, a1, c1); STEP_B8(2, a2, c2); STEP_B8(3, a3, c3);
        STEP_B8(4, a4, c4); STEP_B8(5, a5, c5); STEP_B8(6, a6, c6); STEP_B8(7, a7, c7);
        #undef STEP_B8
    }

    y_col[0 * out_stride] = hsum256_ps(a0) - c0 + bval;
    y_col[1 * out_stride] = hsum256_ps(a1) - c1 + bval;
    y_col[2 * out_stride] = hsum256_ps(a2) - c2 + bval;
    y_col[3 * out_stride] = hsum256_ps(a3) - c3 + bval;
    y_col[4 * out_stride] = hsum256_ps(a4) - c4 + bval;
    y_col[5 * out_stride] = hsum256_ps(a5) - c5 + bval;
    y_col[6 * out_stride] = hsum256_ps(a6) - c6 + bval;
    y_col[7 * out_stride] = hsum256_ps(a7) - c7 + bval;
}
#endif

inline float dot_row_q8_0_q8_0(const RawBlockQ8_0* w_row, const BlockQ8_0* x_row, size_t n_blocks) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        const __m128i w_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row[b].qs));
        const __m128i w_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row[b].qs + 16));
        const __m128i x_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_row[b].qs));
        const __m128i x_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_row[b].qs + 16));
        // Widen int8 [-128..127] -> int16 so _mm256_madd_epi16 sums directly in int32 without int16 saturation
        const __m256i p32_lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_lo), _mm256_cvtepi8_epi16(x_lo));
        const __m256i p32_hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_hi), _mm256_cvtepi8_epi16(x_hi));
        const __m256i p32 = _mm256_add_epi32(p32_lo, p32_hi);
        acc = quants_extra::detail::avx2_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(d), acc);
    }
    return hsum256_ps(acc);
#elif defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        const int8x16_t w_lo = vld1q_s8(w_row[b].qs);
        const int8x16_t w_hi = vld1q_s8(w_row[b].qs + 16);
        const int8x16_t x_lo = vld1q_s8(x_row[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_row[b].qs + 16);
        int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo);
        p32 = vdotq_s32(p32, w_hi, x_hi);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(d));
    }
    return vaddvq_f32(acc);
#elif defined(__ARM_NEON)
    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        const int8x16_t w_lo = vld1q_s8(w_row[b].qs);
        const int8x16_t w_hi = vld1q_s8(w_row[b].qs + 16);
        const int8x16_t x_lo = vld1q_s8(x_row[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_row[b].qs + 16);
        int32x4_t acc = vpaddlq_s16(vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo)));
        acc = vpadalq_s16(acc, vmull_high_s8(w_lo, x_lo));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi)));
        acc = vpadalq_s16(acc, vmull_high_s8(w_hi, x_hi));
        vacc = vfmaq_f32(vacc, vcvtq_f32_s32(acc), vdupq_n_f32(d));
    }
    return vaddvq_f32(vacc);
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float d = fp16_to_fp32(w_row[b].d) * x_row[b].d;
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(w_row[b].qs[j]) * x_row[b].qs[j];
        total += static_cast<float>(isum) * d;
    }
    return total;
#endif
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Fused Q4_K * Q8_0 dot product matching dequantize_row(Q4_K):
// w[j] = d * sc * (q_u4) - dmin * m  =>  dot = d * sum(sc * sum(q_u4 * x)) - dmin * sum(m * xb.isum())
inline float dot_row_q4_K_q8_0(const RawBlockQ4_K* w_row, const BlockQ8_0* x_row, size_t n_blocks_256) {
#if defined(__AVX2__)
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc_f = _mm256_setzero_ps();
    float min_total = 0.0f;

    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d = fp16_to_fp32(w_row[i].d);
        const float dmin = fp16_to_fp32(w_row[i].dmin);
        const uint8_t* q = w_row[i].qs;
        const BlockQ8_0* xb = x_row + i * 8;
        int is = 0;
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_row[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w_row[i].scales, sc2, m2);

            __m256i q4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
            __m256i q_lo = _mm256_and_si256(q4, low_mask);
            __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(q4, 4), low_mask);

            const BlockQ8_0& xb0 = xb[il * 2 + 0];
            const BlockQ8_0& xb1 = xb[il * 2 + 1];

            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs));
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs));

            __m256i p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x0), ones16);
            __m256i p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x1), ones16);

            const float s0 = d * xb0.d * static_cast<float>(sc1);
            const float s1 = d * xb1.d * static_cast<float>(sc2);
            acc_f = quants_extra::detail::avx2_fmadd_ps(_mm256_cvtepi32_ps(p32_0), _mm256_set1_ps(s0), acc_f);
            acc_f = quants_extra::detail::avx2_fmadd_ps(_mm256_cvtepi32_ps(p32_1), _mm256_set1_ps(s1), acc_f);

            min_total += dmin * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                                 xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
            q += 32;
            is += 2;
        }
    }
    return hsum256_ps(acc_f) - min_total;
#elif defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    float32x4_t acc = vdupq_n_f32(0.0f);
    float min_total = 0.0f;
    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d = fp16_to_fp32(w_row[i].d);
        const float dmin = fp16_to_fp32(w_row[i].dmin);
        const uint8_t* q = w_row[i].qs;
        const BlockQ8_0* xb = x_row + i * 8;
        int is = 0;
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_row[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w_row[i].scales, sc2, m2);

            const uint8x16_t qa = vld1q_u8(q + 0);
            const uint8x16_t qb = vld1q_u8(q + 16);
            const int8x16_t q_lo_a = vreinterpretq_s8_u8(vandq_u8(qa, mask_0f));
            const int8x16_t q_lo_b = vreinterpretq_s8_u8(vandq_u8(qb, mask_0f));
            const int8x16_t q_hi_a = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
            const int8x16_t q_hi_b = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));

            const BlockQ8_0& xb0 = xb[il * 2 + 0];
            const BlockQ8_0& xb1 = xb[il * 2 + 1];

            int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), q_lo_a, vld1q_s8(xb0.qs));
            p0 = vdotq_s32(p0, q_lo_b, vld1q_s8(xb0.qs + 16));
            int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), q_hi_a, vld1q_s8(xb1.qs));
            p1 = vdotq_s32(p1, q_hi_b, vld1q_s8(xb1.qs + 16));

            acc = vfmaq_f32(acc, vcvtq_f32_s32(p0), vdupq_n_f32(d * xb0.d * static_cast<float>(sc1)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(p1), vdupq_n_f32(d * xb1.d * static_cast<float>(sc2)));
            min_total += dmin * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                                 xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
            q += 32;
            is += 2;
        }
    }
    return vaddvq_f32(acc) - min_total;
#elif defined(__ARM_NEON)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    auto dot16_s8 = [](int8x16_t wq, const int8_t* xp) -> int32_t {
        const int8x16_t vx = vld1q_s8(xp);
        int32x4_t acc = vpaddlq_s16(vmull_s8(vget_low_s8(wq), vget_low_s8(vx)));
        acc = vpadalq_s16(acc, vmull_high_s8(wq, vx));
        return vaddvq_s32(acc);
    };

    float sumf = 0.0f;
    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d = fp16_to_fp32(w_row[i].d);
        const float dmin = fp16_to_fp32(w_row[i].dmin);
        const uint8_t* q = w_row[i].qs;
        const BlockQ8_0* xb = x_row + i * 8;
        int is = 0;
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_row[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w_row[i].scales, sc2, m2);

            const uint8x16_t qa = vld1q_u8(q + 0);
            const uint8x16_t qb = vld1q_u8(q + 16);
            const int8x16_t q_lo_a = vreinterpretq_s8_u8(vandq_u8(qa, mask_0f));
            const int8x16_t q_lo_b = vreinterpretq_s8_u8(vandq_u8(qb, mask_0f));
            const int8x16_t q_hi_a = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
            const int8x16_t q_hi_b = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));

            const BlockQ8_0& xb0 = xb[il * 2 + 0];
            const BlockQ8_0& xb1 = xb[il * 2 + 1];

            const int32_t isum0 = dot16_s8(q_lo_a, xb0.qs) + dot16_s8(q_lo_b, xb0.qs + 16);
            const int32_t isum1 = dot16_s8(q_hi_a, xb1.qs) + dot16_s8(q_hi_b, xb1.qs + 16);

            sumf += d * (xb0.d * static_cast<float>(static_cast<int32_t>(sc1) * isum0) +
                         xb1.d * static_cast<float>(static_cast<int32_t>(sc2) * isum1))
                  - dmin * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                            xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
            q += 32;
            is += 2;
        }
    }
    return sumf;
#else
    float sumf = 0.0f;
    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d = fp16_to_fp32(w_row[i].d);
        const float dmin = fp16_to_fp32(w_row[i].dmin);
        const uint8_t* q = w_row[i].qs;
        const BlockQ8_0* xb = x_row + i * 8;
        int is = 0;
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, w_row[i].scales, sc1, m1);
            get_scale_min_k4(is + 1, w_row[i].scales, sc2, m2);

            const BlockQ8_0& xb0 = xb[il * 2 + 0];
            const BlockQ8_0& xb1 = xb[il * 2 + 1];

            int32_t isum0 = 0, isum1 = 0;
            for (int l = 0; l < 32; ++l) {
                isum0 += static_cast<int32_t>(q[l] & 0xF) * xb0.qs[l];
                isum1 += static_cast<int32_t>(q[l] >> 4)  * xb1.qs[l];
            }

            sumf += d * (xb0.d * static_cast<float>(static_cast<int32_t>(sc1) * isum0) +
                         xb1.d * static_cast<float>(static_cast<int32_t>(sc2) * isum1))
                  - dmin * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                            xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
            q += 32;
            is += 2;
        }
    }
    return sumf;
#endif
}

// Vectorized AVX2 Q6_K * Q8_0 dot product (~3.5x faster 151k-row LM head projection)
inline float dot_row_q6_K_q8_0(const RawBlockQ6_K* w_row, const BlockQ8_0* x_row, size_t n_blocks_256) {
#if defined(__AVX2__)
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0c = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    __m256 acc_f = _mm256_setzero_ps();
    float bias_total = 0.0f;

    auto scaled_dot32 = [](__m256i u6, const BlockQ8_0& xb, int8_t sc0, int8_t sc1, float d_all,
                           __m256& acc, float& bsum) {
        __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
        // u6 is in [0..63]; max pair product = 63*127*2 = 16002 (never overflows int16_t!)
        __m256i p16 = _mm256_maddubs_epi16(u6, vx);
        __m256i vsc = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
        __m256i p32 = _mm256_madd_epi16(p16, vsc);
        const float scale = d_all * xb.d;
        acc = quants_extra::detail::avx2_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(scale), acc);
        bsum += scale * static_cast<float>(32 * (static_cast<int32_t>(sc0) * xb.isum_lo +
                                                 static_cast<int32_t>(sc1) * xb.isum_hi));
    };

    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d_all = fp16_to_fp32(w_row[i].d);
        const uint8_t* ql = w_row[i].ql;
        const uint8_t* qh = w_row[i].qh;
        const int8_t* sc = w_row[i].scales;
        const BlockQ8_0* xb = x_row + i * 8;

        for (int n = 0; n < 2; ++n) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            __m256i vqh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 0));

            __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(vqh, m03), 4));
            __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                                         _mm256_slli_epi16(_mm256_and_si256(vqh, m0c), 2));
            __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                                         _mm256_and_si256(vqh, m30));
            __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                                         _mm256_and_si256(_mm256_srli_epi16(vqh, 2), m30));

            scaled_dot32(u1, xb[n * 4 + 0], sc[0], sc[1], d_all, acc_f, bias_total);
            scaled_dot32(u2, xb[n * 4 + 1], sc[2], sc[3], d_all, acc_f, bias_total);
            scaled_dot32(u3, xb[n * 4 + 2], sc[4], sc[5], d_all, acc_f, bias_total);
            scaled_dot32(u4, xb[n * 4 + 3], sc[6], sc[7], d_all, acc_f, bias_total);

            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return hsum256_ps(acc_f) - bias_total;
#elif defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0c = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    float32x4_t acc = vdupq_n_f32(0.0f);
    float corr = 0.0f;

    auto dot32_scaled = [&](int8x16_t qa, int8x16_t qb, const BlockQ8_0& xb, int8_t sc0, int8_t sc1, float d_all) {
        int32x4_t pa = vdotq_s32(vdupq_n_s32(0), qa, vld1q_s8(xb.qs));
        int32x4_t pb = vdotq_s32(vdupq_n_s32(0), qb, vld1q_s8(xb.qs + 16));
        int32x4_t ps = vmulq_n_s32(pa, static_cast<int32_t>(sc0));
        ps = vmlaq_n_s32(ps, pb, static_cast<int32_t>(sc1));
        const float scale = d_all * xb.d;
        acc = vfmaq_f32(acc, vcvtq_f32_s32(ps), vdupq_n_f32(scale));
        const int32_t isum_bias = 32 * (static_cast<int32_t>(sc0) * xb.isum_lo +
                                        static_cast<int32_t>(sc1) * xb.isum_hi);
        corr = std::fmaf(scale, static_cast<float>(isum_bias), corr);
    };

    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d_all = fp16_to_fp32(w_row[i].d);
        const uint8_t* ql = w_row[i].ql;
        const uint8_t* qh = w_row[i].qh;
        const int8_t* sc = w_row[i].scales;
        const BlockQ8_0* xb = x_row + i * 8;

        for (int n = 0; n < 2; ++n) {
            const uint8x16_t ql0a = vld1q_u8(ql + 0);
            const uint8x16_t ql0b = vld1q_u8(ql + 16);
            const uint8x16_t ql1a = vld1q_u8(ql + 32);
            const uint8x16_t ql1b = vld1q_u8(ql + 48);
            const uint8x16_t qha  = vld1q_u8(qh + 0);
            const uint8x16_t qhb  = vld1q_u8(qh + 16);

            const int8x16_t q1a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, m0f), vshlq_n_u8(vandq_u8(qha, m03), 4)));
            const int8x16_t q1b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, m0f), vshlq_n_u8(vandq_u8(qhb, m03), 4)));
            const int8x16_t q2a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, m0f), vshlq_n_u8(vandq_u8(qha, m0c), 2)));
            const int8x16_t q2b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, m0f), vshlq_n_u8(vandq_u8(qhb, m0c), 2)));
            const int8x16_t q3a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vandq_u8(qha, m30)));
            const int8x16_t q3b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vandq_u8(qhb, m30)));
            const int8x16_t q4a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vandq_u8(vshrq_n_u8(qha, 2), m30)));
            const int8x16_t q4b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vandq_u8(vshrq_n_u8(qhb, 2), m30)));

            dot32_scaled(q1a, q1b, xb[n * 4 + 0], sc[0], sc[1], d_all);
            dot32_scaled(q2a, q2b, xb[n * 4 + 1], sc[2], sc[3], d_all);
            dot32_scaled(q3a, q3b, xb[n * 4 + 2], sc[4], sc[5], d_all);
            dot32_scaled(q4a, q4b, xb[n * 4 + 3], sc[6], sc[7], d_all);

            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return vaddvq_f32(acc) - corr;
#elif defined(__ARM_NEON)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0c = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const int8x16_t v32 = vdupq_n_s8(32);

    auto dot16_s8 = [](int8x16_t q, const int8_t* xp) -> int32_t {
        const int8x16_t vx = vld1q_s8(xp);
        int32x4_t acc = vpaddlq_s16(vmull_s8(vget_low_s8(q), vget_low_s8(vx)));
        acc = vpadalq_s16(acc, vmull_high_s8(q, vx));
        return vaddvq_s32(acc);
    };

    float sumf = 0.0f;
    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d_all = fp16_to_fp32(w_row[i].d);
        const uint8_t* ql = w_row[i].ql;
        const uint8_t* qh = w_row[i].qh;
        const int8_t* sc = w_row[i].scales;
        const BlockQ8_0* xb = x_row + i * 8;

        for (int n = 0; n < 2; ++n) {
            const uint8x16_t ql0a = vld1q_u8(ql + 0);
            const uint8x16_t ql0b = vld1q_u8(ql + 16);
            const uint8x16_t ql1a = vld1q_u8(ql + 32);
            const uint8x16_t ql1b = vld1q_u8(ql + 48);
            const uint8x16_t qha  = vld1q_u8(qh + 0);
            const uint8x16_t qhb  = vld1q_u8(qh + 16);

            const int8x16_t q1a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, m0f), vshlq_n_u8(vandq_u8(qha, m03), 4))), v32);
            const int8x16_t q1b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, m0f), vshlq_n_u8(vandq_u8(qhb, m03), 4))), v32);
            const int8x16_t q2a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, m0f), vshlq_n_u8(vandq_u8(qha, m0c), 2))), v32);
            const int8x16_t q2b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, m0f), vshlq_n_u8(vandq_u8(qhb, m0c), 2))), v32);
            const int8x16_t q3a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vandq_u8(qha, m30))), v32);
            const int8x16_t q3b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vandq_u8(qhb, m30))), v32);
            const int8x16_t q4a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vandq_u8(vshrq_n_u8(qha, 2), m30))), v32);
            const int8x16_t q4b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vandq_u8(vshrq_n_u8(qhb, 2), m30))), v32);

            const int32_t isum0 = dot16_s8(q1a, xb[n * 4 + 0].qs);
            const int32_t isum1 = dot16_s8(q1b, xb[n * 4 + 0].qs + 16);
            const int32_t isum2 = dot16_s8(q2a, xb[n * 4 + 1].qs);
            const int32_t isum3 = dot16_s8(q2b, xb[n * 4 + 1].qs + 16);
            const int32_t isum4 = dot16_s8(q3a, xb[n * 4 + 2].qs);
            const int32_t isum5 = dot16_s8(q3b, xb[n * 4 + 2].qs + 16);
            const int32_t isum6 = dot16_s8(q4a, xb[n * 4 + 3].qs);
            const int32_t isum7 = dot16_s8(q4b, xb[n * 4 + 3].qs + 16);

            sumf += d_all * (
                xb[n * 4 + 0].d * static_cast<float>(sc[0] * isum0 + sc[1] * isum1) +
                xb[n * 4 + 1].d * static_cast<float>(sc[2] * isum2 + sc[3] * isum3) +
                xb[n * 4 + 2].d * static_cast<float>(sc[4] * isum4 + sc[5] * isum5) +
                xb[n * 4 + 3].d * static_cast<float>(sc[6] * isum6 + sc[7] * isum7));
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return sumf;
#else
    float sumf = 0.0f;
    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float d_all = fp16_to_fp32(w_row[i].d);
        const uint8_t* ql = w_row[i].ql;
        const uint8_t* qh = w_row[i].qh;
        const int8_t* sc = w_row[i].scales;
        const BlockQ8_0* xb = x_row + i * 8;

        for (int n = 0; n < 2; ++n) {
            int32_t isum0 = 0, isum1 = 0, isum2 = 0, isum3 = 0;
            int32_t isum4 = 0, isum5 = 0, isum6 = 0, isum7 = 0;
            const int8_t* x0 = xb[n * 4 + 0].qs;
            const int8_t* x1 = xb[n * 4 + 1].qs;
            const int8_t* x2 = xb[n * 4 + 2].qs;
            const int8_t* x3 = xb[n * 4 + 3].qs;
            for (int l = 0; l < 16; ++l) {
                const int q1a = ((ql[l +  0] & 0xF) | (((qh[l +  0] >> 0) & 3) << 4)) - 32;
                const int q2a = ((ql[l + 32] & 0xF) | (((qh[l +  0] >> 2) & 3) << 4)) - 32;
                const int q3a = ((ql[l +  0]  >> 4) | (((qh[l +  0] >> 4) & 3) << 4)) - 32;
                const int q4a = ((ql[l + 32]  >> 4) | (((qh[l +  0] >> 6) & 3) << 4)) - 32;
                isum0 += q1a * x0[l];
                isum2 += q2a * x1[l];
                isum4 += q3a * x2[l];
                isum6 += q4a * x3[l];

                const int q1b = ((ql[l + 16] & 0xF) | (((qh[l + 16] >> 0) & 3) << 4)) - 32;
                const int q2b = ((ql[l + 48] & 0xF) | (((qh[l + 16] >> 2) & 3) << 4)) - 32;
                const int q3b = ((ql[l + 16]  >> 4) | (((qh[l + 16] >> 4) & 3) << 4)) - 32;
                const int q4b = ((ql[l + 48]  >> 4) | (((qh[l + 16] >> 6) & 3) << 4)) - 32;
                isum1 += q1b * x0[l + 16];
                isum3 += q2b * x1[l + 16];
                isum5 += q3b * x2[l + 16];
                isum7 += q4b * x3[l + 16];
            }
            sumf += d_all * (
                xb[n * 4 + 0].d * static_cast<float>(sc[0] * isum0 + sc[1] * isum1) +
                xb[n * 4 + 1].d * static_cast<float>(sc[2] * isum2 + sc[3] * isum3) +
                xb[n * 4 + 2].d * static_cast<float>(sc[4] * isum4 + sc[5] * isum5) +
                xb[n * 4 + 3].d * static_cast<float>(sc[6] * isum6 + sc[7] * isum7));
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return sumf;
#endif
}

inline float read_bias_row(const TensorView* bias, size_t r) {
    if (!bias) return 0.0f;
    return (bias->type == GgmlType::F32)
               ? static_cast<const float*>(bias->data)[r]
               : fp16_to_fp32(static_cast<const uint16_t*>(bias->data)[r]);
}

#if defined(__ARM_FEATURE_DOTPROD)

inline void dot_4rows_q4_0_q8_0(const RawBlockQ4_0* const w[4], const BlockQ8_0* x_row,
                                size_t n_blocks, const float bvals[4], float* y_out) {
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(8);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);

    size_t b = 0;
    for (; b + 4 <= n_blocks; b += 4) {
        const float32x4_t vxd = { x_row[b].d, x_row[b + 1].d, x_row[b + 2].d, x_row[b + 3].d };
        const int8x16_t xl[4] = {
            vld1q_s8(x_row[b].qs), vld1q_s8(x_row[b + 1].qs),
            vld1q_s8(x_row[b + 2].qs), vld1q_s8(x_row[b + 3].qs)
        };
        const int8x16_t xh[4] = {
            vld1q_s8(x_row[b].qs + 16), vld1q_s8(x_row[b + 1].qs + 16),
            vld1q_s8(x_row[b + 2].qs + 16), vld1q_s8(x_row[b + 3].qs + 16)
        };
        auto step4 = [&](const RawBlockQ4_0* wr, float32x4_t& acc) {
            uint16x4_t h = vdup_n_u16(wr[b].d);
            h = vset_lane_u16(wr[b + 1].d, h, 1);
            h = vset_lane_u16(wr[b + 2].d, h, 2);
            h = vset_lane_u16(wr[b + 3].d, h, 3);
            const float32x4_t df = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(h)), vxd);
            auto lane_step = [&](auto k_tag) {
                constexpr int k = decltype(k_tag)::value;
                const uint8x16_t q = vld1q_u8(wr[b + k].qs);
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask_0f)), bias_8), xl[k]);
                p = vdotq_s32(p, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), bias_8), xh[k]);
                acc = vfmaq_laneq_f32(acc, vcvtq_f32_s32(p), df, k);
            };
            lane_step(std::integral_constant<int, 0>{});
            lane_step(std::integral_constant<int, 1>{});
            lane_step(std::integral_constant<int, 2>{});
            lane_step(std::integral_constant<int, 3>{});
        };
        step4(w[0], acc0);
        step4(w[1], acc1);
        step4(w[2], acc2);
        step4(w[3], acc3);
    }
    for (; b < n_blocks; ++b) {
        const float xd = x_row[b].d;
        const int8x16_t x_lo = vld1q_s8(x_row[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_row[b].qs + 16);
        auto tail = [&](const RawBlockQ4_0& wb, float32x4_t& acc) {
            const uint8x16_t q4 = vld1q_u8(wb.qs);
            int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask_0f)), bias_8), x_lo);
            p32 = vdotq_s32(p32, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), bias_8), x_hi);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(fp16_to_fp32(wb.d) * xd));
        };
        tail(w[0][b], acc0);
        tail(w[1][b], acc1);
        tail(w[2][b], acc2);
        tail(w[3][b], acc3);
    }
    y_out[0] = vaddvq_f32(acc0) + bvals[0];
    y_out[1] = vaddvq_f32(acc1) + bvals[1];
    y_out[2] = vaddvq_f32(acc2) + bvals[2];
    y_out[3] = vaddvq_f32(acc3) + bvals[3];
}

inline void dot_4x4_q4_0_q8_0(const RawBlockQ4_0* const w[4], const BlockQ8_0* x_batch,
                              size_t nb_q8, const float bvals[4], size_t out_stride, float* y_base) {
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const int8x16_t bias_8 = vdupq_n_s8(8);
    float32x4_t acc[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < 4; ++t) acc[r][t] = vdupq_n_f32(0.0f);
    }
    const BlockQ8_0* xt[4] = {
        x_batch + 0 * nb_q8, x_batch + 1 * nb_q8,
        x_batch + 2 * nb_q8, x_batch + 3 * nb_q8
    };
    for (size_t b = 0; b < nb_q8; ++b) {
        const float32x4_t xd_vec = { xt[0][b].d, xt[1][b].d, xt[2][b].d, xt[3][b].d };
        const int8x16_t x_lo[4] = {
            vld1q_s8(xt[0][b].qs), vld1q_s8(xt[1][b].qs),
            vld1q_s8(xt[2][b].qs), vld1q_s8(xt[3][b].qs)
        };
        const int8x16_t x_hi[4] = {
            vld1q_s8(xt[0][b].qs + 16), vld1q_s8(xt[1][b].qs + 16),
            vld1q_s8(xt[2][b].qs + 16), vld1q_s8(xt[3][b].qs + 16)
        };
        uint16x4_t h4 = vdup_n_u16(w[0][b].d);
        h4 = vset_lane_u16(w[1][b].d, h4, 1);
        h4 = vset_lane_u16(w[2][b].d, h4, 2);
        h4 = vset_lane_u16(w[3][b].d, h4, 3);
        const float32x4_t wd_vec = vcvt_f32_f16(vreinterpret_f16_u16(h4));
        auto step_row = [&](auto r_tag) {
            constexpr int r = decltype(r_tag)::value;
            const float32x4_t d_vec = vmulq_laneq_f32(xd_vec, wd_vec, r);
            const uint8x16_t q4 = vld1q_u8(w[r][b].qs);
            const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask_0f)), bias_8);
            const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), bias_8);
            int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo[0]);
            p0 = vdotq_s32(p0, w_hi, x_hi[0]);
            acc[r][0] = vfmaq_laneq_f32(acc[r][0], vcvtq_f32_s32(p0), d_vec, 0);
            int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo[1]);
            p1 = vdotq_s32(p1, w_hi, x_hi[1]);
            acc[r][1] = vfmaq_laneq_f32(acc[r][1], vcvtq_f32_s32(p1), d_vec, 1);
            int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo[2]);
            p2 = vdotq_s32(p2, w_hi, x_hi[2]);
            acc[r][2] = vfmaq_laneq_f32(acc[r][2], vcvtq_f32_s32(p2), d_vec, 2);
            int32x4_t p3 = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo[3]);
            p3 = vdotq_s32(p3, w_hi, x_hi[3]);
            acc[r][3] = vfmaq_laneq_f32(acc[r][3], vcvtq_f32_s32(p3), d_vec, 3);
        };
        step_row(std::integral_constant<int, 0>{});
        step_row(std::integral_constant<int, 1>{});
        step_row(std::integral_constant<int, 2>{});
        step_row(std::integral_constant<int, 3>{});
    }
    for (int t = 0; t < 4; ++t) {
        float* y_col = y_base + static_cast<size_t>(t) * out_stride;
        for (int r = 0; r < 4; ++r) {
            y_col[r] = vaddvq_f32(acc[r][t]) + bvals[r];
        }
    }
}

inline void dot_4rows_q8_0_q8_0(const RawBlockQ8_0* const w[4], const BlockQ8_0* x_row,
                                size_t n_blocks, const float bvals[4], float* y_out) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    for (size_t b = 0; b < n_blocks; ++b) {
        const float xd = x_row[b].d;
        const int8x16_t x_lo = vld1q_s8(x_row[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_row[b].qs + 16);
        auto step = [&](const RawBlockQ8_0& wb, float32x4_t& acc) {
            const float d = fp16_to_fp32(wb.d) * xd;
            int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wb.qs), x_lo);
            p32 = vdotq_s32(p32, vld1q_s8(wb.qs + 16), x_hi);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(d));
        };
        step(w[0][b], acc0);
        step(w[1][b], acc1);
        step(w[2][b], acc2);
        step(w[3][b], acc3);
    }
    y_out[0] = vaddvq_f32(acc0) + bvals[0];
    y_out[1] = vaddvq_f32(acc1) + bvals[1];
    y_out[2] = vaddvq_f32(acc2) + bvals[2];
    y_out[3] = vaddvq_f32(acc3) + bvals[3];
}

inline void dot_4x4_q8_0_q8_0(const RawBlockQ8_0* const w[4], const BlockQ8_0* x_batch,
                              size_t nb_q8, const float bvals[4], size_t out_stride, float* y_base) {
    float32x4_t acc[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < 4; ++t) acc[r][t] = vdupq_n_f32(0.0f);
    }
    const BlockQ8_0* xt[4] = {
        x_batch + 0 * nb_q8, x_batch + 1 * nb_q8,
        x_batch + 2 * nb_q8, x_batch + 3 * nb_q8
    };
    for (size_t b = 0; b < nb_q8; ++b) {
        const float xd[4] = { xt[0][b].d, xt[1][b].d, xt[2][b].d, xt[3][b].d };
        const int8x16_t x_lo[4] = {
            vld1q_s8(xt[0][b].qs), vld1q_s8(xt[1][b].qs),
            vld1q_s8(xt[2][b].qs), vld1q_s8(xt[3][b].qs)
        };
        const int8x16_t x_hi[4] = {
            vld1q_s8(xt[0][b].qs + 16), vld1q_s8(xt[1][b].qs + 16),
            vld1q_s8(xt[2][b].qs + 16), vld1q_s8(xt[3][b].qs + 16)
        };
        for (int r = 0; r < 4; ++r) {
            const float wd = fp16_to_fp32(w[r][b].d);
            const int8x16_t w_lo = vld1q_s8(w[r][b].qs);
            const int8x16_t w_hi = vld1q_s8(w[r][b].qs + 16);
            for (int t = 0; t < 4; ++t) {
                int32x4_t p32 = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo[t]);
                p32 = vdotq_s32(p32, w_hi, x_hi[t]);
                acc[r][t] = vfmaq_f32(acc[r][t], vcvtq_f32_s32(p32), vdupq_n_f32(wd * xd[t]));
            }
        }
    }
    for (int t = 0; t < 4; ++t) {
        float* y_col = y_base + static_cast<size_t>(t) * out_stride;
        for (int r = 0; r < 4; ++r) {
            y_col[r] = vaddvq_f32(acc[r][t]) + bvals[r];
        }
    }
}

inline void dot_4rows_q4_K_q8_0(const RawBlockQ4_K* const w[4], const BlockQ8_0* x_row,
                                size_t n_blocks_256, const float bvals[4], float* y_out) {
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    float32x4_t acc[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    float min_total[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float wd[4] = {
            fp16_to_fp32(w[0][i].d), fp16_to_fp32(w[1][i].d),
            fp16_to_fp32(w[2][i].d), fp16_to_fp32(w[3][i].d)
        };
        const float wdmin[4] = {
            fp16_to_fp32(w[0][i].dmin), fp16_to_fp32(w[1][i].dmin),
            fp16_to_fp32(w[2][i].dmin), fp16_to_fp32(w[3][i].dmin)
        };
        const BlockQ8_0* xb = x_row + i * 8;
        int is = 0;
        for (int il = 0; il < 4; ++il) {
            const BlockQ8_0& xb0 = xb[il * 2 + 0];
            const BlockQ8_0& xb1 = xb[il * 2 + 1];
            const int8x16_t x0a = vld1q_s8(xb0.qs);
            const int8x16_t x0b = vld1q_s8(xb0.qs + 16);
            const int8x16_t x1a = vld1q_s8(xb1.qs);
            const int8x16_t x1b = vld1q_s8(xb1.qs + 16);
            const int off = il * 32;
            for (int r = 0; r < 4; ++r) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, w[r][i].scales, sc1, m1);
                get_scale_min_k4(is + 1, w[r][i].scales, sc2, m2);
                const uint8x16_t qa = vld1q_u8(w[r][i].qs + off + 0);
                const uint8x16_t qb = vld1q_u8(w[r][i].qs + off + 16);
                const int8x16_t q_lo_a = vreinterpretq_s8_u8(vandq_u8(qa, mask_0f));
                const int8x16_t q_lo_b = vreinterpretq_s8_u8(vandq_u8(qb, mask_0f));
                const int8x16_t q_hi_a = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                const int8x16_t q_hi_b = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
                int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), q_lo_a, x0a);
                p0 = vdotq_s32(p0, q_lo_b, x0b);
                int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), q_hi_a, x1a);
                p1 = vdotq_s32(p1, q_hi_b, x1b);
                acc[r] = vfmaq_f32(acc[r], vcvtq_f32_s32(p0), vdupq_n_f32(wd[r] * xb0.d * static_cast<float>(sc1)));
                acc[r] = vfmaq_f32(acc[r], vcvtq_f32_s32(p1), vdupq_n_f32(wd[r] * xb1.d * static_cast<float>(sc2)));
                min_total[r] += wdmin[r] * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                                            xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
            }
            is += 2;
        }
    }
    for (int r = 0; r < 4; ++r) {
        y_out[r] = (vaddvq_f32(acc[r]) - min_total[r]) + bvals[r];
    }
}

inline void dot_4x4_q4_K_q8_0(const RawBlockQ4_K* const w[4], const BlockQ8_0* x_batch,
                              size_t nb_q8, size_t n_blocks_256, const float bvals[4],
                              size_t out_stride, float* y_base) {
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    float32x4_t acc[4][4];
    float min_total[4][4]{};
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < 4; ++t) acc[r][t] = vdupq_n_f32(0.0f);
    }
    const BlockQ8_0* xt[4] = {
        x_batch + 0 * nb_q8, x_batch + 1 * nb_q8,
        x_batch + 2 * nb_q8, x_batch + 3 * nb_q8
    };
    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float wd[4] = {
            fp16_to_fp32(w[0][i].d), fp16_to_fp32(w[1][i].d),
            fp16_to_fp32(w[2][i].d), fp16_to_fp32(w[3][i].d)
        };
        const float wdmin[4] = {
            fp16_to_fp32(w[0][i].dmin), fp16_to_fp32(w[1][i].dmin),
            fp16_to_fp32(w[2][i].dmin), fp16_to_fp32(w[3][i].dmin)
        };
        int is = 0;
        for (int il = 0; il < 4; ++il) {
            const int off = il * 32;
            for (int r = 0; r < 4; ++r) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, w[r][i].scales, sc1, m1);
                get_scale_min_k4(is + 1, w[r][i].scales, sc2, m2);
                const uint8x16_t qa = vld1q_u8(w[r][i].qs + off + 0);
                const uint8x16_t qb = vld1q_u8(w[r][i].qs + off + 16);
                const int8x16_t q_lo_a = vreinterpretq_s8_u8(vandq_u8(qa, mask_0f));
                const int8x16_t q_lo_b = vreinterpretq_s8_u8(vandq_u8(qb, mask_0f));
                const int8x16_t q_hi_a = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                const int8x16_t q_hi_b = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
                for (int t = 0; t < 4; ++t) {
                    const BlockQ8_0& xb0 = xt[t][i * 8 + il * 2 + 0];
                    const BlockQ8_0& xb1 = xt[t][i * 8 + il * 2 + 1];
                    int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), q_lo_a, vld1q_s8(xb0.qs));
                    p0 = vdotq_s32(p0, q_lo_b, vld1q_s8(xb0.qs + 16));
                    int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), q_hi_a, vld1q_s8(xb1.qs));
                    p1 = vdotq_s32(p1, q_hi_b, vld1q_s8(xb1.qs + 16));
                    acc[r][t] = vfmaq_f32(acc[r][t], vcvtq_f32_s32(p0), vdupq_n_f32(wd[r] * xb0.d * static_cast<float>(sc1)));
                    acc[r][t] = vfmaq_f32(acc[r][t], vcvtq_f32_s32(p1), vdupq_n_f32(wd[r] * xb1.d * static_cast<float>(sc2)));
                    min_total[r][t] += wdmin[r] * (xb0.d * static_cast<float>(static_cast<int32_t>(m1) * xb0.isum()) +
                                                   xb1.d * static_cast<float>(static_cast<int32_t>(m2) * xb1.isum()));
                }
            }
            is += 2;
        }
    }
    for (int t = 0; t < 4; ++t) {
        float* y_col = y_base + static_cast<size_t>(t) * out_stride;
        for (int r = 0; r < 4; ++r) {
            y_col[r] = (vaddvq_f32(acc[r][t]) - min_total[r][t]) + bvals[r];
        }
    }
}

inline void dot_4rows_q6_K_q8_0(const RawBlockQ6_K* const w[4], const BlockQ8_0* x_row,
                                size_t n_blocks_256, const float bvals[4], float* y_out) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0c = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    float32x4_t acc[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    float corr[4]{};

    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float wd[4] = {
            fp16_to_fp32(w[0][i].d), fp16_to_fp32(w[1][i].d),
            fp16_to_fp32(w[2][i].d), fp16_to_fp32(w[3][i].d)
        };
        const BlockQ8_0* xb = x_row + i * 8;
        for (int n = 0; n < 2; ++n) {
            const int ql_off = n * 64;
            const int qh_off = n * 32;
            const int sc_off = n * 8;
            const int8x16_t xa[4] = {
                vld1q_s8(xb[n * 4 + 0].qs), vld1q_s8(xb[n * 4 + 1].qs),
                vld1q_s8(xb[n * 4 + 2].qs), vld1q_s8(xb[n * 4 + 3].qs)
            };
            const int8x16_t xb_hi[4] = {
                vld1q_s8(xb[n * 4 + 0].qs + 16), vld1q_s8(xb[n * 4 + 1].qs + 16),
                vld1q_s8(xb[n * 4 + 2].qs + 16), vld1q_s8(xb[n * 4 + 3].qs + 16)
            };
            const float x_d[4] = {
                xb[n * 4 + 0].d, xb[n * 4 + 1].d, xb[n * 4 + 2].d, xb[n * 4 + 3].d
            };
            const int32_t x_lo[4] = {
                xb[n * 4 + 0].isum_lo, xb[n * 4 + 1].isum_lo, xb[n * 4 + 2].isum_lo, xb[n * 4 + 3].isum_lo
            };
            const int32_t x_hi[4] = {
                xb[n * 4 + 0].isum_hi, xb[n * 4 + 1].isum_hi, xb[n * 4 + 2].isum_hi, xb[n * 4 + 3].isum_hi
            };
            for (int r = 0; r < 4; ++r) {
                const uint8_t* ql = w[r][i].ql + ql_off;
                const uint8_t* qh = w[r][i].qh + qh_off;
                const int8_t* sc = w[r][i].scales + sc_off;
                const uint8x16_t ql0a = vld1q_u8(ql + 0);
                const uint8x16_t ql0b = vld1q_u8(ql + 16);
                const uint8x16_t ql1a = vld1q_u8(ql + 32);
                const uint8x16_t ql1b = vld1q_u8(ql + 48);
                const uint8x16_t qha  = vld1q_u8(qh + 0);
                const uint8x16_t qhb  = vld1q_u8(qh + 16);

                auto sub = [&](int8x16_t qa, int8x16_t qb, int k) {
                    int32x4_t pa = vdotq_s32(vdupq_n_s32(0), qa, xa[k]);
                    int32x4_t pb = vdotq_s32(vdupq_n_s32(0), qb, xb_hi[k]);
                    int32x4_t ps = vmulq_n_s32(pa, static_cast<int32_t>(sc[2 * k]));
                    ps = vmlaq_n_s32(ps, pb, static_cast<int32_t>(sc[2 * k + 1]));
                    const float scale = wd[r] * x_d[k];
                    acc[r] = vfmaq_f32(acc[r], vcvtq_f32_s32(ps), vdupq_n_f32(scale));
                    const int32_t isum_bias = 32 * (static_cast<int32_t>(sc[2 * k]) * x_lo[k] +
                                                    static_cast<int32_t>(sc[2 * k + 1]) * x_hi[k]);
                    corr[r] = std::fmaf(scale, static_cast<float>(isum_bias), corr[r]);
                };

                sub(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, m0f), vshlq_n_u8(vandq_u8(qha, m03), 4))),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, m0f), vshlq_n_u8(vandq_u8(qhb, m03), 4))), 0);
                sub(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, m0f), vshlq_n_u8(vandq_u8(qha, m0c), 2))),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, m0f), vshlq_n_u8(vandq_u8(qhb, m0c), 2))), 1);
                sub(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vandq_u8(qha, m30))),
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vandq_u8(qhb, m30))), 2);
                sub(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vandq_u8(vshrq_n_u8(qha, 2), m30))),
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vandq_u8(vshrq_n_u8(qhb, 2), m30))), 3);
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        y_out[r] = (vaddvq_f32(acc[r]) - corr[r]) + bvals[r];
    }
}

inline void dot_4x4_q6_K_q8_0(const RawBlockQ6_K* const w[4], const BlockQ8_0* x_batch,
                              size_t nb_q8, size_t n_blocks_256, const float bvals[4],
                              size_t out_stride, float* y_base) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0c = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    float32x4_t acc[4][4];
    float corr[4][4]{};
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < 4; ++t) acc[r][t] = vdupq_n_f32(0.0f);
    }
    const BlockQ8_0* xt[4] = {
        x_batch + 0 * nb_q8, x_batch + 1 * nb_q8,
        x_batch + 2 * nb_q8, x_batch + 3 * nb_q8
    };
    for (size_t i = 0; i < n_blocks_256; ++i) {
        const float wd[4] = {
            fp16_to_fp32(w[0][i].d), fp16_to_fp32(w[1][i].d),
            fp16_to_fp32(w[2][i].d), fp16_to_fp32(w[3][i].d)
        };
        for (int n = 0; n < 2; ++n) {
            const int ql_off = n * 64;
            const int qh_off = n * 32;
            const int sc_off = n * 8;
            for (int r = 0; r < 4; ++r) {
                const uint8_t* ql = w[r][i].ql + ql_off;
                const uint8_t* qh = w[r][i].qh + qh_off;
                const int8_t* sc = w[r][i].scales + sc_off;
                const uint8x16_t ql0a = vld1q_u8(ql + 0);
                const uint8x16_t ql0b = vld1q_u8(ql + 16);
                const uint8x16_t ql1a = vld1q_u8(ql + 32);
                const uint8x16_t ql1b = vld1q_u8(ql + 48);
                const uint8x16_t qha  = vld1q_u8(qh + 0);
                const uint8x16_t qhb  = vld1q_u8(qh + 16);

                const int8x16_t q1a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0a, m0f), vshlq_n_u8(vandq_u8(qha, m03), 4)));
                const int8x16_t q1b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0b, m0f), vshlq_n_u8(vandq_u8(qhb, m03), 4)));
                const int8x16_t q2a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1a, m0f), vshlq_n_u8(vandq_u8(qha, m0c), 2)));
                const int8x16_t q2b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1b, m0f), vshlq_n_u8(vandq_u8(qhb, m0c), 2)));
                const int8x16_t q3a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0a, 4), vandq_u8(qha, m30)));
                const int8x16_t q3b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0b, 4), vandq_u8(qhb, m30)));
                const int8x16_t q4a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1a, 4), vandq_u8(vshrq_n_u8(qha, 2), m30)));
                const int8x16_t q4b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1b, 4), vandq_u8(vshrq_n_u8(qhb, 2), m30)));

                for (int t = 0; t < 4; ++t) {
                    const BlockQ8_0* xb = xt[t] + i * 8 + n * 4;
                    auto sub = [&](int8x16_t qa, int8x16_t qb, int k) {
                        int32x4_t pa = vdotq_s32(vdupq_n_s32(0), qa, vld1q_s8(xb[k].qs));
                        int32x4_t pb = vdotq_s32(vdupq_n_s32(0), qb, vld1q_s8(xb[k].qs + 16));
                        int32x4_t ps = vmulq_n_s32(pa, static_cast<int32_t>(sc[2 * k]));
                        ps = vmlaq_n_s32(ps, pb, static_cast<int32_t>(sc[2 * k + 1]));
                        const float scale = wd[r] * xb[k].d;
                        acc[r][t] = vfmaq_f32(acc[r][t], vcvtq_f32_s32(ps), vdupq_n_f32(scale));
                        const int32_t isum_bias = 32 * (static_cast<int32_t>(sc[2 * k]) * xb[k].isum_lo +
                                                        static_cast<int32_t>(sc[2 * k + 1]) * xb[k].isum_hi);
                        corr[r][t] = std::fmaf(scale, static_cast<float>(isum_bias), corr[r][t]);
                    };
                    sub(q1a, q1b, 0);
                    sub(q2a, q2b, 1);
                    sub(q3a, q3b, 2);
                    sub(q4a, q4b, 3);
                }
            }
        }
    }
    for (int t = 0; t < 4; ++t) {
        float* y_col = y_base + static_cast<size_t>(t) * out_stride;
        for (int r = 0; r < 4; ++r) {
            y_col[r] = (vaddvq_f32(acc[r][t]) - corr[r][t]) + bvals[r];
        }
    }
}

#endif // __ARM_FEATURE_DOTPROD

inline int effective_apple_pcore_cap(int threads) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (threads > 1) {
        static const int p_cores = []() {
            int val = 0;
            size_t len = sizeof(val);
            if (::sysctlbyname("hw.perflevel0.physicalcpu", &val, &len, nullptr, 0) == 0 && val > 0) {
                return val;
            }
            return 0;
        }();
        // Leave 2 P-cores for macOS/Metal scheduler to avoid spin-pool preemption stalls.
        if (p_cores >= 8 && threads > p_cores - 2) {
            return p_cores - 2;
        }
    }
#endif
    return threads;
}

class CpuWorkerPool {
public:
    static CpuWorkerPool& instance() {
        static CpuWorkerPool pool;
        return pool;
    }

    template <typename Fn>
    void run_chunks(size_t count, int threads, Fn&& fn) {
        if (count == 0) return;
        const size_t n_workers = parallel_worker_count(count, threads);
        if (n_workers <= 1) {
            fn(size_t{0}, size_t{0}, count);
            return;
        }
        std::unique_lock<std::mutex> run_lk(run_mu_, std::try_to_lock);
        if (!run_lk.owns_lock() || n_workers > workers_.size() + 1) {
            parallel_for_chunks(count, threads, std::forward<Fn>(fn));
            return;
        }
        ensure_workers(n_workers - 1);
        const size_t chunk = (count + n_workers - 1) / n_workers;
        struct Dispatch {
            Fn* fn_ptr;
            size_t count;
            size_t chunk;
        } disp{&fn, count, chunk};
        auto trampoline = [](void* p, size_t tid) {
            auto* d = static_cast<Dispatch*>(p);
            const size_t beg = std::min(d->count, tid * d->chunk);
            const size_t end = std::min(d->count, beg + d->chunk);
            (*d->fn_ptr)(tid, beg, end);
        };

        const uint64_t next_ep = ++epoch_;
        for (size_t i = 0; i < n_workers - 1; ++i) {
            WorkerSlot& w = *workers_[i];
            w.fn = trampoline;
            w.ctx = &disp;
            w.err = nullptr;
            w.req_epoch.store(next_ep, std::memory_order_seq_cst);
            if (w.sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(w.mu);
                w.cv.notify_one();
            }
        }
        std::exception_ptr first_err;
        try {
            trampoline(&disp, 0);
        } catch (...) {
            first_err = std::current_exception();
        }
        for (size_t i = 0; i < n_workers - 1; ++i) {
            WorkerSlot& w = *workers_[i];
            while (w.ack_epoch.load(std::memory_order_acquire) != next_ep) {
                cpu_yield();
            }
            if (!first_err && w.err) {
                first_err = w.err;
            }
            w.err = nullptr;
        }
        if (first_err) {
            std::rethrow_exception(first_err);
        }
    }

private:
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t> req_epoch{0};
        std::atomic<uint64_t> ack_epoch{0};
        std::atomic<bool> sleeping{false};
        std::mutex mu;
        std::condition_variable cv;
        void (*fn)(void*, size_t) = nullptr;
        void* ctx = nullptr;
        std::exception_ptr err;
        std::thread thread;
    };

    CpuWorkerPool() {
        const unsigned hc = std::thread::hardware_concurrency();
        const size_t max_w = std::min<size_t>(std::max<size_t>(1, hc), 32);
        workers_.resize(max_w > 1 ? max_w - 1 : 0);
    }

    ~CpuWorkerPool() {
        stop_.store(true, std::memory_order_seq_cst);
        for (auto& ptr : workers_) {
            if (!ptr) continue;
            {
                std::lock_guard<std::mutex> lk(ptr->mu);
                ptr->cv.notify_one();
            }
            if (ptr->thread.joinable()) ptr->thread.join();
        }
    }

    static inline void cpu_yield() {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#elif defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void ensure_workers(size_t needed) {
        for (size_t i = 0; i < needed; ++i) {
            if (workers_[i]) continue;
            workers_[i] = std::make_unique<WorkerSlot>();
            WorkerSlot* w = workers_[i].get();
            const size_t tid = i + 1;
            w->thread = std::thread([this, w, tid]() { worker_loop(*w, tid); });
        }
    }

    void worker_loop(WorkerSlot& w, size_t tid) {
#if defined(__APPLE__)
        ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
#if defined(__aarch64__)
        static const uint64_t spin_ticks = []() {
            uint64_t freq = 0;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
            return freq ? (freq / 2000u) : 12000u;
        }();
#endif
        uint64_t seen = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            bool got = false;
#if defined(__aarch64__)
            uint64_t start_t = 0;
            __asm__ volatile("mrs %0, cntvct_el0" : "=r"(start_t));
            for (;;) {
                for (int s = 0; s < 256; ++s) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    if (w.req_epoch.load(std::memory_order_acquire) != seen) { got = true; break; }
                    cpu_yield();
                }
                if (got) break;
                uint64_t now_t = 0;
                __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now_t));
                if (now_t - start_t >= spin_ticks) break;
            }
#else
            for (int s = 0; s < 8192; ++s) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (w.req_epoch.load(std::memory_order_acquire) != seen) { got = true; break; }
                cpu_yield();
            }
#endif
            if (!got) {
                std::unique_lock<std::mutex> lk(w.mu);
                w.sleeping.store(true, std::memory_order_seq_cst);
                w.cv.wait(lk, [&] {
                    return stop_.load(std::memory_order_acquire) ||
                           w.req_epoch.load(std::memory_order_acquire) != seen;
                });
                w.sleeping.store(false, std::memory_order_seq_cst);
            }
            if (stop_.load(std::memory_order_acquire)) break;
            const uint64_t e = w.req_epoch.load(std::memory_order_acquire);
            if (e != seen) {
                seen = e;
                w.err = nullptr;
                try {
                    w.fn(w.ctx, tid);
                } catch (...) {
                    w.err = std::current_exception();
                }
                w.ack_epoch.store(e, std::memory_order_release);
            }
        }
    }

    std::mutex run_mu_;
    std::atomic<bool> stop_{false};
    uint64_t epoch_ = 0;
    std::vector<std::unique_ptr<WorkerSlot>> workers_;
};

template <typename Fn>
inline void parallel_compute_chunks(size_t count, int threads, Fn&& fn) {
    CpuWorkerPool::instance().run_chunks(count, threads, std::forward<Fn>(fn));
}

} // namespace

std::string resolve_gguf_model_path(const std::string& cli_path) {
    if (!cli_path.empty()) return cli_path;
    std::error_code ec;
    if (std::filesystem::exists("models", ec)) {
        for (const auto& entry : std::filesystem::directory_iterator("models", ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") {
                return entry.path().string();
            }
        }
    }
    throw std::runtime_error("No GGUF model specified. Pass --model <file.gguf> or place a .gguf checkpoint in ./models/");
}

void GgufModel::cleanup_mapping() {
#ifdef _WIN32
    if (mmap_ptr_) {
        ::UnmapViewOfFile(mmap_ptr_);
        mmap_ptr_ = nullptr;
    }
    if (win_map_) {
        ::CloseHandle(static_cast<HANDLE>(win_map_));
        win_map_ = nullptr;
    }
    if (win_file_) {
        ::CloseHandle(static_cast<HANDLE>(win_file_));
        win_file_ = nullptr;
    }
    mmap_size_ = 0;
#else
    if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED) {
        ::munmap(mmap_ptr_, mmap_size_);
    }
    mmap_ptr_ = nullptr;
    mmap_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

GgufModel::~GgufModel() {
    cleanup_mapping();
}

void GgufModel::finalize_vocab_metadata(const std::vector<int32_t>& token_types,
                                        bool preserve_explicit_eot) {
    max_vocab_token_len_ = 0;
    for (const auto& tok : vocab_) {
        if (tok.size() > max_vocab_token_len_) max_vocab_token_len_ = tok.size();
    }

    special_tokens_.clear();
    if (token_types.size() == vocab_.size()) {
        for (size_t t = 0; t < vocab_.size(); ++t) {
            if ((token_types[t] == 3 || token_types[t] == 4) && !vocab_[t].empty()) {
                special_tokens_.push_back(vocab_[t]);
            }
        }
    }
    if (special_tokens_.empty()) {
        for (const auto& s : vocab_) {
            if ((s.size() >= 5 && s.rfind("<|", 0) == 0 && s.substr(s.size() - 2) == "|>" &&
                 s.find(' ') == std::string::npos) ||
                s == "<s>" || s == "</s>" || s == "<bos>" || s == "<eos>") {
                special_tokens_.push_back(s);
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const std::string& a, const std::string& b) {
                  return (a.size() != b.size()) ? (a.size() > b.size()) : (a < b);
              });
    special_tokens_.erase(std::unique(special_tokens_.begin(), special_tokens_.end()),
                          special_tokens_.end());

    special_token_ids_.clear();
    for (const auto& sp : special_tokens_) {
        auto it = token_to_id_.find(sp);
        if (it != token_to_id_.end()) special_token_ids_.insert(it->second);
    }

    if (!preserve_explicit_eot || eot_id_ < 0) {
        auto im_it = token_to_id_.find("<|im_end|>");
        auto eot_it = token_to_id_.find("<|eot_id|>");
        if (im_it != token_to_id_.end()) eot_id_ = im_it->second;
        else if (eot_it != token_to_id_.end()) eot_id_ = eot_it->second;
        else eot_id_ = eos_id_;
    }

    stop_token_ids_.clear();
    if (eos_id_ >= 0) stop_token_ids_.insert(eos_id_);
    if (eot_id_ >= 0) stop_token_ids_.insert(eot_id_);
    for (const char* stop_tok : {"<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>"}) {
        auto it = token_to_id_.find(stop_tok);
        if (it != token_to_id_.end()) stop_token_ids_.insert(it->second);
    }
}

void GgufModel::init_vocab_for_test(std::vector<std::string> vocab,
                                    std::vector<std::string> merges,
                                    int32_t bos_id,
                                    int32_t eos_id,
                                    int32_t eot_id,
                                    std::string chat_template,
                                    std::string tokenizer_model) {
    vocab_ = std::move(vocab);
    if (output_head_ && output_head_->ne1 > vocab_.size()) {
        cfg_.vocab_size = static_cast<uint32_t>(output_head_->ne1);
    } else {
        cfg_.vocab_size = static_cast<uint32_t>(vocab_.size());
    }
    real_vocab_size_ = vocab_.size();
    cfg_.chat_template = std::move(chat_template);
    cfg_.tokenizer_model = std::move(tokenizer_model);

    token_to_id_.clear();
    token_to_id_.reserve(vocab_.size());
    for (size_t i = 0; i < vocab_.size(); ++i) {
        token_to_id_[vocab_[i]] = static_cast<int32_t>(i);
    }

    bpe_ranks_.clear();
    bpe_ranks_.reserve(merges.size());
    for (size_t m = 0; m < merges.size(); ++m) {
        bpe_ranks_[merges[m]] = static_cast<uint32_t>(m);
    }

    bos_id_ = bos_id;
    eos_id_ = eos_id;
    eot_id_ = eot_id;
    finalize_vocab_metadata({}, /*preserve_explicit_eot=*/true);
}

GgufSummary GgufModel::inspect_gguf_file(const std::string& path) {
    GgufSummary summary;
    summary.path = path;

    struct FileCloser {
        void operator()(FILE* f) const noexcept {
            if (f) std::fclose(f);
        }
    };
#ifdef _WIN32
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        throw std::runtime_error("GGUF path is not a regular file: " + path);
    }
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size == 0) {
        throw std::runtime_error("Failed to stat GGUF file: " + path);
    }
    summary.file_size_bytes = file_size;
    std::unique_ptr<FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
    if (!fp) {
        throw std::runtime_error("Failed to open GGUF file: " + path);
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
        throw std::runtime_error("Failed to open GGUF file: " + path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("Failed to stat GGUF file: " + path);
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error("GGUF path is not a regular file: " + path);
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > std::numeric_limits<size_t>::max()) {
        ::close(fd);
        throw std::runtime_error("Invalid GGUF file size: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    summary.file_size_bytes = file_size;
    std::unique_ptr<FILE, FileCloser> fp(::fdopen(fd, "rb"));
    if (!fp) {
        ::close(fd);
        throw std::runtime_error("Failed to open GGUF file: " + path);
    }
#endif

    StreamCursor cur{fp.get(), file_size, 0};
    const uint32_t magic = cur.read<uint32_t>();
    if (magic != 0x46554747u) throw std::runtime_error("Invalid GGUF magic");
    const uint32_t version = cur.read<uint32_t>();
    if (version < 2 || version > 3) {
        throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));
    }

    const uint64_t n_tensors = cur.read<uint64_t>();
    const uint64_t n_kv = cur.read<uint64_t>();
    if (n_tensors > cur.remaining() / 24) {
        throw std::runtime_error("GGUF n_tensors exceeds file size");
    }
    if (n_kv > cur.remaining() / 12) {
        throw std::runtime_error("GGUF n_kv exceeds file size");
    }
    bool has_file_type = false;
    uint32_t file_type = 0;
    std::vector<std::pair<std::string, uint32_t>> arch_u32_kvs;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = cur.read_str();
        const uint32_t vtype = cur.read<uint32_t>();
        if (key == "general.architecture" && vtype == 8) {
            summary.arch = cur.read_str();
        } else if (key == "general.name" && vtype == 8) {
            summary.model_name = cur.read_str();
        } else if (key == "general.file_type") {
            file_type = read_u32_meta(cur, vtype, key);
            has_file_type = true;
        } else if ((vtype == 4 || vtype == 5 || vtype == 10) &&
                   (key.ends_with(".block_count") || key.ends_with(".embedding_length"))) {
            const uint32_t val = read_u32_meta(cur, vtype, key);
            arch_u32_kvs.emplace_back(std::move(key), val);
        } else {
            skip_gguf_value(cur, vtype);
        }
    }

    if (!summary.arch.empty()) {
        const std::string k_layers = summary.arch + ".block_count";
        const std::string k_dmodel = summary.arch + ".embedding_length";
        for (const auto& [k, v] : arch_u32_kvs) {
            if (k == k_layers) summary.n_layers = v;
            else if (k == k_dmodel) summary.d_model = v;
        }
    } else {
        for (const auto& [k, v] : arch_u32_kvs) {
            if (k.ends_with(".block_count")) summary.n_layers = v;
            else if (k.ends_with(".embedding_length")) summary.d_model = v;
        }
    }

    if (has_file_type) {
        summary.quant_name = file_type_to_quant_name(file_type);
    }

    if (summary.quant_name.empty() && n_tensors > 0) {
        bool have_first = false;
        uint32_t first_type = 0;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            (void)cur.read_str();
            const uint32_t n_dims = cur.read<uint32_t>();
            if (n_dims == 0 || n_dims > 4) {
                throw std::runtime_error("Invalid tensor rank in GGUF summary: " + std::to_string(n_dims));
            }
            cur.skip_bytes(static_cast<uint64_t>(n_dims) * sizeof(uint64_t));
            const uint32_t ttype = cur.read<uint32_t>();
            cur.skip_bytes(sizeof(uint64_t));
            if (!have_first) {
                first_type = ttype;
                have_first = true;
            }
            if (ttype >= 2) {
                summary.quant_name = ggml_type_to_quant_name(ttype);
                break;
            }
        }
        if (summary.quant_name.empty() && have_first) {
            summary.quant_name = ggml_type_to_quant_name(first_type);
        }
    }

    return summary;
}

void GgufModel::load(const std::string& gguf_path) {
    cleanup_mapping();
    cfg_ = ModelConfig{};
    tensors_.clear();
    layers_.clear();
    token_embd_ = nullptr;
    output_norm_ = nullptr;
    output_head_ = nullptr;
    rope_freqs_ = nullptr;
    vocab_.clear();
    special_tokens_.clear();
    token_to_id_.clear();
    bpe_ranks_.clear();
    special_token_ids_.clear();
    stop_token_ids_.clear();
    max_vocab_token_len_ = 0;
    real_vocab_size_ = 0;
    bos_id_ = -1;
    eos_id_ = -1;
    eot_id_ = -1;

    struct LoadGuard {
        GgufModel* self;
        bool armed = true;
        ~LoadGuard() { if (armed) self->cleanup_mapping(); }
    } guard{this};

#ifdef _WIN32
    HANDLE hFile = ::CreateFileA(gguf_path.c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                 nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open GGUF file: " + gguf_path);
    }
    win_file_ = static_cast<void*>(hFile);

    LARGE_INTEGER file_size{};
    if (!::GetFileSizeEx(hFile, &file_size) || file_size.QuadPart < 0) {
        throw std::runtime_error("GetFileSizeEx failed on GGUF");
    }
    if (file_size.QuadPart == 0) {
        throw std::runtime_error("Empty GGUF file");
    }
    if (static_cast<uint64_t>(file_size.QuadPart) > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("GGUF file exceeds address space");
    }
    mmap_size_ = static_cast<size_t>(file_size.QuadPart);

    HANDLE hMap = ::CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        throw std::runtime_error("CreateFileMappingA failed on GGUF");
    }
    win_map_ = static_cast<void*>(hMap);

    mmap_ptr_ = ::MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!mmap_ptr_) {
        throw std::runtime_error("MapViewOfFile failed on GGUF");
    }
#else
    fd_ = ::open(gguf_path.c_str(), O_RDONLY | O_NONBLOCK);
    if (fd_ < 0) throw std::runtime_error("Failed to open GGUF file: " + gguf_path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed on GGUF");
    if (!S_ISREG(st.st_mode)) throw std::runtime_error("GGUF path is not a regular file: " + gguf_path);
    if (st.st_size <= 0) throw std::runtime_error("Empty GGUF file");
    if (static_cast<uint64_t>(st.st_size) > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("GGUF file exceeds address space");
    }
    mmap_size_ = static_cast<size_t>(st.st_size);
#ifdef __APPLE__
    mmap_ptr_ = ::mmap(nullptr, mmap_size_, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd_, 0);
    if (mmap_ptr_ == MAP_FAILED) {
        mmap_ptr_ = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    }
#else
    mmap_ptr_ = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
#endif
    if (mmap_ptr_ == MAP_FAILED) throw std::runtime_error("mmap failed on GGUF");
#endif

    cfg_.file_size_bytes = static_cast<uint64_t>(mmap_size_);

    BinaryCursor cur{static_cast<const uint8_t*>(mmap_ptr_), mmap_size_, 0};
    uint32_t magic = cur.read<uint32_t>();
    if (magic != 0x46554747u) throw std::runtime_error("Invalid GGUF magic");
    uint32_t version = cur.read<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));

    uint64_t n_tensors = cur.read<uint64_t>();
    uint64_t n_kv = cur.read<uint64_t>();
    if (n_tensors > cur.remaining() / 24) {
        throw std::runtime_error("GGUF n_tensors exceeds file size");
    }
    if (n_kv > cur.remaining() / 12) {
        throw std::runtime_error("GGUF n_kv exceeds file size");
    }
    uint64_t alignment = 32;
    std::vector<int32_t> token_types;
    std::vector<std::pair<std::string, uint32_t>> arch_u32_kvs;
    std::vector<std::pair<std::string, float>> arch_f32_kvs;
    std::vector<std::pair<std::string, bool>> arch_bool_kvs;
    std::vector<std::pair<std::string, std::string>> arch_str_kvs;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = cur.read_str();
        uint32_t vtype = cur.read<uint32_t>();

        if (key == "general.alignment") {
            alignment = read_u32_meta(cur, vtype, key);
            if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > (1ULL << 20)) {
                throw std::runtime_error("Invalid GGUF alignment: " + std::to_string(alignment));
            }
        } else if (key == "general.architecture" && vtype == 8) {
            cfg_.arch = cur.read_str();
        } else if (key == "general.name" && vtype == 8) {
            cfg_.model_name = cur.read_str();
        } else if (key == "general.file_type") {
            cfg_.file_type = read_u32_meta(cur, vtype, key);
        } else if (key == "tokenizer.chat_template" && vtype == 8) {
            cfg_.chat_template = cur.read_str();
        } else if (key == "tokenizer.ggml.model" && vtype == 8) {
            cfg_.tokenizer_model = cur.read_str();
        } else if (key == "tokenizer.ggml.bos_token_id") {
            bos_id_ = static_cast<int32_t>(read_u32_meta(cur, vtype, key));
        } else if (key == "tokenizer.ggml.eos_token_id") {
            eos_id_ = static_cast<int32_t>(read_u32_meta(cur, vtype, key));
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t et = cur.read<uint32_t>();
            uint64_t n = cur.read<uint64_t>();
            if (et != 8) throw std::runtime_error("tokenizer.ggml.tokens not string array");
            if (n > cur.remaining() / 8 || n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                throw std::runtime_error("GGUF tokens array exceeds bounds");
            }
            vocab_.resize(static_cast<size_t>(n));
            token_to_id_.reserve(static_cast<size_t>(n));
            for (uint64_t t = 0; t < n; ++t) {
                vocab_[t] = cur.read_str();
                token_to_id_[vocab_[t]] = static_cast<int32_t>(t);
            }
            cfg_.vocab_size = static_cast<uint32_t>(n);
        } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
            uint32_t et = cur.read<uint32_t>();
            uint64_t n = cur.read<uint64_t>();
            if (et == 4 || et == 5) {
                if (n > cur.remaining() / 4) {
                    throw std::runtime_error("GGUF token_type array exceeds bounds");
                }
                token_types.resize(static_cast<size_t>(n));
                for (uint64_t t = 0; t < n; ++t) token_types[t] = cur.read<int32_t>();
            } else {
                const uint64_t elem_size = gguf_scalar_elem_size(et);
                if (elem_size > 0) {
                    if (n > cur.remaining() / elem_size) {
                        throw std::runtime_error("GGUF token_type array exceeds bounds");
                    }
                    cur.skip_bytes(n * elem_size);
                } else {
                    if (n > cur.remaining()) {
                        throw std::runtime_error("GGUF token_type array exceeds bounds");
                    }
                    for (uint64_t t = 0; t < n; ++t) skip_gguf_value(cur, et);
                }
            }
        } else if (key == "tokenizer.ggml.merges" && vtype == 9) {
            uint32_t et = cur.read<uint32_t>();
            uint64_t n = cur.read<uint64_t>();
            if (et != 8) throw std::runtime_error("tokenizer.ggml.merges not string array");
            if (n > cur.remaining() / 8 || n > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("GGUF merges array exceeds bounds");
            }
            bpe_ranks_.reserve(static_cast<size_t>(n));
            for (uint64_t m = 0; m < n; ++m) {
                bpe_ranks_[cur.read_str()] = static_cast<uint32_t>(m);
            }
        } else if ((vtype == 4 || vtype == 5 || vtype == 10) &&
                   (key.ends_with(".block_count") ||
                    key.ends_with(".embedding_length") ||
                    key.ends_with(".feed_forward_length") ||
                    key.ends_with(".attention.head_count") ||
                    key.ends_with(".attention.head_count_kv") ||
                    key.ends_with(".attention.key_length") ||
                    key.ends_with(".attention.value_length") ||
                    key.ends_with(".attention.key_length_mla") ||
                    key.ends_with(".attention.value_length_mla") ||
                    key.ends_with(".attention.kv_lora_rank") ||
                    key.ends_with(".attention.q_lora_rank") ||
                    key.ends_with(".leading_dense_block_count") ||
                    key.ends_with(".attention.sliding_window") ||
                    key.ends_with(".rope.dimension_count") ||
                    key.ends_with(".rope.scaling.original_context_length") ||
                    key.ends_with(".expert_count") ||
                    key.ends_with(".expert_used_count") ||
                    key.ends_with(".expert_feed_forward_length") ||
                    key.ends_with(".expert_shared_count") ||
                    key.ends_with(".expert_shared_feed_forward_length") ||
                    key.ends_with(".expert_gating_func") ||
                    key.ends_with(".expert_weights_norm"))) {
            const uint32_t val = read_u32_meta(cur, vtype, key);
            arch_u32_kvs.emplace_back(std::move(key), val);
        } else if ((vtype == 6 || vtype == 12) &&
                   (key.ends_with(".attention.layer_norm_rms_epsilon") ||
                    key.ends_with(".rope.freq_base") ||
                    key.ends_with(".rope.scaling.factor") ||
                    key.ends_with(".rope.scaling.attn_factor") ||
                    key.ends_with(".rope.scaling.yarn_beta_fast") ||
                    key.ends_with(".rope.scaling.yarn_beta_slow") ||
                    key.ends_with(".rope.scaling.yarn_ext_factor") ||
                    key.ends_with(".rope.scaling.yarn_log_multiplier") ||
                    key.ends_with(".attn_logit_softcapping") ||
                    key.ends_with(".final_logit_softcapping") ||
                    key.ends_with(".expert_weights_scale"))) {
            const float val = read_f32_meta(cur, vtype, key);
            arch_f32_kvs.emplace_back(std::move(key), val);
        } else if (vtype == 7 && key.ends_with(".expert_weights_norm")) {
            const bool val = (cur.read<uint8_t>() != 0);
            arch_bool_kvs.emplace_back(std::move(key), val);
        } else if (vtype == 8 &&
                   (key.ends_with(".rope.scaling.type") ||
                    key.ends_with(".expert_gating_func"))) {
            std::string val = cur.read_str();
            arch_str_kvs.emplace_back(std::move(key), std::move(val));
        } else {
            skip_gguf_value(cur, vtype);
        }
    }

    uint32_t key_length = 0;
    uint32_t value_length = 0;
    uint32_t key_length_mla = 0;
    uint32_t value_length_mla = 0;
    float rope_scaling_factor = 0.0f;
    bool has_explicit_exp_norm = false;
    auto resolve_u32 = [&](const char* suffix, uint32_t& dst) {
        if (!cfg_.arch.empty()) {
            const std::string full = cfg_.arch + suffix;
            for (const auto& [k, v] : arch_u32_kvs) {
                if (k == full) dst = v;
            }
        } else {
            for (const auto& [k, v] : arch_u32_kvs) {
                if (k.ends_with(suffix)) dst = v;
            }
        }
    };
    auto resolve_f32 = [&](const char* suffix, float& dst) {
        if (!cfg_.arch.empty()) {
            const std::string full = cfg_.arch + suffix;
            for (const auto& [k, v] : arch_f32_kvs) {
                if (k == full) dst = v;
            }
        } else {
            for (const auto& [k, v] : arch_f32_kvs) {
                if (k.ends_with(suffix)) dst = v;
            }
        }
    };
    auto resolve_str = [&](const char* suffix, std::string& dst) {
        if (!cfg_.arch.empty()) {
            const std::string full = cfg_.arch + suffix;
            for (const auto& [k, v] : arch_str_kvs) {
                if (k == full) dst = v;
            }
        } else {
            for (const auto& [k, v] : arch_str_kvs) {
                if (k.ends_with(suffix)) dst = v;
            }
        }
    };

    resolve_u32(".block_count", cfg_.n_layers);
    resolve_u32(".embedding_length", cfg_.d_model);
    resolve_u32(".feed_forward_length", cfg_.ffn_dim);
    resolve_u32(".attention.head_count", cfg_.n_heads);
    resolve_u32(".attention.head_count_kv", cfg_.n_kv_heads);
    resolve_u32(".attention.key_length", key_length);
    resolve_u32(".attention.value_length", value_length);
    resolve_u32(".attention.key_length_mla", key_length_mla);
    resolve_u32(".attention.value_length_mla", value_length_mla);
    resolve_u32(".attention.kv_lora_rank", cfg_.kv_lora_rank);
    resolve_u32(".attention.q_lora_rank", cfg_.q_lora_rank);
    resolve_u32(".leading_dense_block_count", cfg_.leading_dense_block_count);
    resolve_u32(".attention.sliding_window", cfg_.sliding_window);
    resolve_u32(".rope.dimension_count", cfg_.rope_dim);
    resolve_u32(".rope.scaling.original_context_length", cfg_.rope_orig_ctx);
    resolve_u32(".expert_count", cfg_.n_experts);
    resolve_u32(".expert_used_count", cfg_.n_experts_used);
    resolve_u32(".expert_feed_forward_length", cfg_.expert_ffn_dim);
    resolve_u32(".expert_shared_count", cfg_.n_shared_experts);
    resolve_u32(".expert_shared_feed_forward_length", cfg_.shared_ffn_dim);
    resolve_u32(".expert_gating_func", cfg_.expert_gating_func);
    {
        uint32_t exp_norm_u32 = 0;
        const std::string norm_key = cfg_.arch + ".expert_weights_norm";
        for (const auto& [k, v] : arch_bool_kvs) {
            if (cfg_.arch.empty() ? k.ends_with(".expert_weights_norm") : (k == norm_key)) {
                cfg_.expert_weights_norm = v;
                has_explicit_exp_norm = true;
            }
        }
        for (const auto& [k, v] : arch_u32_kvs) {
            if (cfg_.arch.empty() ? k.ends_with(".expert_weights_norm") : (k == norm_key)) {
                exp_norm_u32 = v;
                cfg_.expert_weights_norm = (exp_norm_u32 != 0);
                has_explicit_exp_norm = true;
            }
        }
    }
    resolve_f32(".attention.layer_norm_rms_epsilon", cfg_.rms_eps);
    resolve_f32(".rope.freq_base", cfg_.rope_theta);
    resolve_f32(".rope.scaling.factor", rope_scaling_factor);
    resolve_f32(".rope.scaling.attn_factor", cfg_.rope_attn_factor);
    resolve_f32(".rope.scaling.yarn_beta_fast", cfg_.yarn_beta_fast);
    resolve_f32(".rope.scaling.yarn_beta_slow", cfg_.yarn_beta_slow);
    resolve_f32(".rope.scaling.yarn_ext_factor", cfg_.yarn_ext_factor);
    resolve_f32(".rope.scaling.yarn_log_multiplier", cfg_.yarn_log_mul);
    resolve_f32(".attn_logit_softcapping", cfg_.attn_logit_softcap);
    resolve_f32(".final_logit_softcapping", cfg_.final_logit_softcap);
    resolve_f32(".expert_weights_scale", cfg_.expert_weights_scale);
    resolve_str(".rope.scaling.type", cfg_.rope_scaling_type);
    {
        std::string gating_str;
        resolve_str(".expert_gating_func", gating_str);
        if (gating_str == "softmax") cfg_.expert_gating_func = 1;
        else if (gating_str == "sigmoid") cfg_.expert_gating_func = 2;
    }
    if (rope_scaling_factor > 0.0f && cfg_.rope_scaling_type == "linear") {
        cfg_.rope_freq_scale = 1.0f / rope_scaling_factor;
    } else if (rope_scaling_factor > 0.0f && cfg_.rope_scaling_type == "yarn") {
        cfg_.rope_freq_scale = 1.0f / rope_scaling_factor;
        if (cfg_.yarn_ext_factor < 0.0f) cfg_.yarn_ext_factor = 1.0f;
    }
    if (!has_explicit_exp_norm && cfg_.n_experts > 0) {
        cfg_.expert_weights_norm = (cfg_.arch == "mixtral" || cfg_.arch == "qwen3moe" ||
                                    cfg_.arch == "deepseek2" || cfg_.arch == "llama");
    }
    if (cfg_.expert_gating_func == 0) cfg_.expert_gating_func = 1;
    if (cfg_.expert_weights_scale == 0.0f) cfg_.expert_weights_scale = 1.0f;
    if (cfg_.ffn_dim == 0 && cfg_.expert_ffn_dim > 0) {
        cfg_.ffn_dim = cfg_.expert_ffn_dim;
    }

    if (cfg_.n_layers == 0 || cfg_.d_model == 0 || cfg_.n_heads == 0 ||
        (cfg_.ffn_dim == 0 && cfg_.expert_ffn_dim == 0)) {
        if (!cfg_.arch.empty()) {
            throw std::runtime_error(
                "Unsupported GGUF architecture '" + cfg_.arch +
                "' (GGUF missing core transformer dimensions; supported: llama, mistral, internlm2, qwen2, qwen3, gemma/gemma2/gemma3, mixtral, qwen2moe, qwen3moe, olmoe, phimoe, deepseek2)");
        }
        throw std::runtime_error("GGUF missing core transformer dimensions");
    }
    if (cfg_.arch == "gemma3n") {
        // shortcut: AltUp, LAuReL and per-layer embeddings are not implemented; fail loudly instead of wrong tokens.
        throw std::runtime_error("Unsupported GGUF architecture 'gemma3n' (AltUp/LAuReL/per-layer embeddings not implemented yet); use gemma3");
    }
    if (cfg_.n_kv_heads == 0) cfg_.n_kv_heads = cfg_.n_heads;
    if (cfg_.is_mla()) {
        // Verified against llama.cpp build 12977:
        // key_length = kv_lora_rank + qk_rope_head_dim (cache row width)
        // key_length_mla = qk_nope_head_dim + qk_rope_head_dim (q_b output per head)
        // value_length_mla = v_head_dim
        cfg_.qk_rope_head_dim = (cfg_.rope_dim > 0) ? cfg_.rope_dim : 64u;
        if (key_length_mla == 0 && key_length > 0 &&
            key_length != cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) {
            key_length_mla = key_length;
        }
        if (value_length_mla == 0 && value_length > 0 &&
            value_length != cfg_.kv_lora_rank) {
            value_length_mla = value_length;
        }
        if (key_length_mla > cfg_.qk_rope_head_dim) {
            cfg_.qk_nope_head_dim = key_length_mla - cfg_.qk_rope_head_dim;
        } else if (key_length_mla > 0) {
            cfg_.qk_nope_head_dim = key_length_mla;
            key_length_mla = cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim;
        } else {
            throw std::runtime_error("deepseek2 MLA requires attention.key_length_mla");
        }
        cfg_.v_head_dim = (value_length_mla > 0) ? value_length_mla : cfg_.qk_nope_head_dim;
        cfg_.head_dim = key_length_mla; // qk_nope + qk_rope (also drives softmax scale 1/sqrt(head_dim))
        cfg_.rope_dim = cfg_.qk_rope_head_dim;
        cfg_.q_dim = cfg_.n_heads * cfg_.head_dim;
        cfg_.kv_dim = cfg_.kv_lora_rank; // compressed latent dim stored per token
        cfg_.n_kv_heads = 1;
        if (cfg_.d_model % 32 != 0 || cfg_.kv_lora_rank % 32 != 0 || cfg_.qk_rope_head_dim % 32 != 0 ||
            (cfg_.ffn_dim > 0 && cfg_.ffn_dim % 32 != 0) ||
            (cfg_.expert_ffn_dim > 0 && cfg_.expert_ffn_dim % 32 != 0)) {
            throw std::runtime_error("MLA GGUF dimensions must be multiples of 32");
        }
    } else {
        if (key_length > 0) {
            if (value_length > 0 && value_length != key_length) {
                throw std::runtime_error("Unsupported asymmetric attention key_length != value_length");
            }
            cfg_.head_dim = key_length;
        } else {
            if (cfg_.d_model % cfg_.n_heads != 0) {
                throw std::runtime_error("GGUF d_model must be divisible by n_heads when attention.key_length is absent");
            }
            cfg_.head_dim = cfg_.d_model / cfg_.n_heads;
        }
        cfg_.q_dim = cfg_.n_heads * cfg_.head_dim;
        cfg_.kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
        if (cfg_.rope_dim == 0) cfg_.rope_dim = cfg_.head_dim;
        if (cfg_.d_model % 32 != 0 || cfg_.head_dim % 32 != 0 ||
            (cfg_.ffn_dim > 0 && cfg_.ffn_dim % 32 != 0) ||
            (cfg_.expert_ffn_dim > 0 && cfg_.expert_ffn_dim % 32 != 0)) {
            throw std::runtime_error("GGUF transformer dimensions must be multiples of 32");
        }
    }
    const bool is_gemma = (cfg_.arch == "gemma" || cfg_.arch == "gemma2" ||
                           cfg_.arch == "gemma3" || cfg_.arch == "gemma3n");
    if (is_gemma) {
        cfg_.embd_scale = std::sqrt(static_cast<float>(cfg_.d_model));
        cfg_.ffn_geglu = true;
    }
    // Standard adjacent-pair RoPE on llama/mistral/mixtral/deepseek; NeoX half-split RoPE on qwen2/qwen3/gemma/olmoe/phimoe
    cfg_.rope_neox = !(cfg_.arch == "llama" || cfg_.arch == "mistral" || cfg_.arch == "mixtral" ||
                       cfg_.arch == "deepseek" || cfg_.arch == "deepseek2" || cfg_.arch == "internlm2");

    finalize_vocab_metadata(token_types, /*preserve_explicit_eot=*/false);

    if (n_tensors > cur.remaining() / 24) {
        throw std::runtime_error("GGUF n_tensors exceeds remaining file size");
    }
    struct RawInfo {
        TensorView tv;
        uint64_t rel_off = 0;
    };
    std::vector<RawInfo> infos(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorView tv;
        tv.name = cur.read_str();
        uint32_t n_dims = cur.read<uint32_t>();
        if (n_dims == 0 || n_dims > 4) {
            throw std::runtime_error("Invalid GGUF tensor n_dims for " + tv.name);
        }
        uint64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = cur.read<uint64_t>();
            if (dim == 0) {
                throw std::runtime_error("Zero GGUF tensor dimension for " + tv.name);
            }
            ne[d] = dim;
        }
        tv.ne0 = ne[0];
        tv.ne1 = ne[1];
        tv.ne2 = ne[2];
        tv.ne3 = ne[3];
        uint64_t total_rows = checked_mul_u64(ne[1], ne[2], "tensor total_rows");
        total_rows = checked_mul_u64(total_rows, ne[3], "tensor total_rows");
        tv.type = static_cast<GgmlType>(cur.read<uint32_t>());
        uint64_t rel_off = cur.read<uint64_t>();
        const size_t row_bytes = ggml_row_bytes(tv.type, tv.ne0);
        tv.byte_size = checked_mul_size(static_cast<uint64_t>(row_bytes), total_rows, "tensor byte_size");
        infos[i] = RawInfo{tv, rel_off};
    }

    const uint64_t aligned_pos = ((static_cast<uint64_t>(cur.pos) + alignment - 1) / alignment) * alignment;
    if (aligned_pos > mmap_size_) {
        throw std::runtime_error("GGUF tensor data start exceeds file size");
    }
    const size_t data_start = static_cast<size_t>(aligned_pos);
    for (auto& ri : infos) {
        if (data_start > mmap_size_ ||
            ri.rel_off > mmap_size_ - data_start ||
            ri.tv.byte_size > (mmap_size_ - data_start) - ri.rel_off) {
            throw std::runtime_error("Tensor exceeds GGUF file bounds: " + ri.tv.name);
        }
        ri.tv.data = static_cast<const uint8_t*>(mmap_ptr_) + data_start + ri.rel_off;
        tensors_[ri.tv.name] = ri.tv;
    }

    auto req = [&](const std::string& name) -> const TensorView* {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("Missing required GGUF tensor: " + name);
        return &it->second;
    };
    auto opt = [&](const std::string& name) -> const TensorView* {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    };

    token_embd_ = req("token_embd.weight");
    output_norm_ = req("output_norm.weight");
    output_head_ = opt("output.weight");
    if (!output_head_) output_head_ = token_embd_;
    rope_freqs_ = opt("rope_freqs.weight");

    if (token_embd_->ne0 != cfg_.d_model) {
        throw std::runtime_error("Invalid token_embd.weight ne0");
    }
    if (output_norm_->ne0 != cfg_.d_model) {
        throw std::runtime_error("Invalid output_norm.weight ne0");
    }
    if (output_head_->ne0 != cfg_.d_model || output_head_->ne1 == 0) {
        throw std::runtime_error("Invalid output.weight shape");
    }
    if (output_head_->ne1 > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("output.weight ne1 exceeds uint32_t");
    }
    if (token_embd_->ne1 < output_head_->ne1) {
        throw std::runtime_error("token_embd.weight ne1 smaller than output.weight ne1");
    }
    cfg_.vocab_size = static_cast<uint32_t>(output_head_->ne1);
    real_vocab_size_ = vocab_.empty() ? static_cast<size_t>(cfg_.vocab_size) : vocab_.size();

    const uint64_t q_dim = static_cast<uint64_t>(cfg_.q_dim);
    const uint64_t kv_dim = static_cast<uint64_t>(cfg_.kv_dim);
    auto check_shape = [](const TensorView* tv, uint64_t exp_ne0, uint64_t exp_ne1, const std::string& name) {
        if (tv->ne0 != exp_ne0 || tv->ne1 != exp_ne1) {
            throw std::runtime_error("Invalid GGUF tensor shape for " + name);
        }
    };

    layers_.assign(cfg_.n_layers, LayerWeights{});
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[l];
        lw.attn_norm = req(p + "attn_norm.weight");
        if (lw.attn_norm->ne0 != cfg_.d_model) {
            throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_norm.weight");
        }
        lw.attn_q_norm = opt(p + "attn_q_norm.weight");
        if (lw.attn_q_norm && lw.attn_q_norm->ne0 != cfg_.head_dim && lw.attn_q_norm->ne0 != q_dim) {
            throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_q_norm.weight");
        }
        lw.attn_k_norm = opt(p + "attn_k_norm.weight");
        if (lw.attn_k_norm && lw.attn_k_norm->ne0 != cfg_.head_dim && lw.attn_k_norm->ne0 != kv_dim) {
            throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_k_norm.weight");
        }
        lw.attn_post_norm = opt(p + "post_attention_norm.weight");
        if (!lw.attn_post_norm) lw.attn_post_norm = opt(p + "attn_post_norm.weight");
        if (lw.attn_post_norm && lw.attn_post_norm->ne0 != cfg_.d_model) {
            throw std::runtime_error("Invalid GGUF tensor shape for " + p + "post_attention_norm.weight");
        }
        if (cfg_.is_mla()) {
            if (cfg_.q_lora_rank > 0) {
                lw.attn_q_a = req(p + "attn_q_a.weight");
                check_shape(lw.attn_q_a, cfg_.d_model, cfg_.q_lora_rank, p + "attn_q_a.weight");
                lw.attn_q_a_norm = req(p + "attn_q_a_norm.weight");
                if (lw.attn_q_a_norm->ne0 != cfg_.q_lora_rank) {
                    throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_q_a_norm.weight");
                }
                lw.attn_q_b = req(p + "attn_q_b.weight");
                check_shape(lw.attn_q_b, cfg_.q_lora_rank, q_dim, p + "attn_q_b.weight");
            } else {
                lw.wq = req(p + "attn_q.weight");
                check_shape(lw.wq, cfg_.d_model, q_dim, p + "attn_q.weight");
            }
            lw.attn_kv_a_mqa = req(p + "attn_kv_a_mqa.weight");
            check_shape(lw.attn_kv_a_mqa, cfg_.d_model,
                        static_cast<uint64_t>(cfg_.kv_lora_rank) + cfg_.qk_rope_head_dim,
                        p + "attn_kv_a_mqa.weight");
            lw.attn_kv_a_norm = req(p + "attn_kv_a_norm.weight");
            if (lw.attn_kv_a_norm->ne0 != cfg_.kv_lora_rank) {
                throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_kv_a_norm.weight");
            }
            lw.attn_k_b = opt(p + "attn_k_b.weight");
            lw.attn_v_b = opt(p + "attn_v_b.weight");
            lw.attn_kv_b = opt(p + "attn_kv_b.weight");
            if (lw.attn_k_b && lw.attn_v_b) {
                if (lw.attn_k_b->ne0 != cfg_.qk_nope_head_dim ||
                    lw.attn_k_b->ne1 != cfg_.kv_lora_rank ||
                    lw.attn_k_b->ne2 != cfg_.n_heads) {
                    throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_k_b.weight");
                }
                if (lw.attn_v_b->ne0 != cfg_.kv_lora_rank ||
                    lw.attn_v_b->ne1 != cfg_.v_head_dim ||
                    lw.attn_v_b->ne2 != cfg_.n_heads) {
                    throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_v_b.weight");
                }
            } else if (lw.attn_kv_b) {
                check_shape(lw.attn_kv_b, cfg_.kv_lora_rank,
                            static_cast<uint64_t>(cfg_.n_heads) * (cfg_.qk_nope_head_dim + cfg_.v_head_dim),
                            p + "attn_kv_b.weight");
            } else {
                throw std::runtime_error("Missing MLA attn_k_b/attn_v_b or attn_kv_b in " + p);
            }
            lw.wo = req(p + "attn_output.weight");
            check_shape(lw.wo, static_cast<uint64_t>(cfg_.n_heads) * cfg_.v_head_dim,
                        cfg_.d_model, p + "attn_output.weight");
        } else {
            lw.wq = req(p + "attn_q.weight");
            check_shape(lw.wq, cfg_.d_model, q_dim, p + "attn_q.weight");
            lw.bq = opt(p + "attn_q.bias");
            if (lw.bq && lw.bq->ne0 != q_dim) {
                throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_q.bias");
            }
            lw.wk = req(p + "attn_k.weight");
            check_shape(lw.wk, cfg_.d_model, kv_dim, p + "attn_k.weight");
            lw.bk = opt(p + "attn_k.bias");
            if (lw.bk && lw.bk->ne0 != kv_dim) {
                throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_k.bias");
            }
            lw.wv = req(p + "attn_v.weight");
            check_shape(lw.wv, cfg_.d_model, kv_dim, p + "attn_v.weight");
            lw.bv = opt(p + "attn_v.bias");
            if (lw.bv && lw.bv->ne0 != kv_dim) {
                throw std::runtime_error("Invalid GGUF tensor shape for " + p + "attn_v.bias");
            }
            lw.wo = req(p + "attn_output.weight");
            check_shape(lw.wo, q_dim, cfg_.d_model, p + "attn_output.weight");
        }
        lw.ffn_norm = req(p + "ffn_norm.weight");
        if (lw.ffn_norm->ne0 != cfg_.d_model) {
            throw std::runtime_error("Invalid GGUF tensor shape for " + p + "ffn_norm.weight");
        }
        lw.ffn_post_norm = opt(p + "post_ffw_norm.weight");
        if (!lw.ffn_post_norm) lw.ffn_post_norm = opt(p + "ffn_post_norm.weight");
        if (lw.ffn_post_norm && lw.ffn_post_norm->ne0 != cfg_.d_model) {
            throw std::runtime_error("Invalid GGUF tensor shape for " + p + "post_ffw_norm.weight");
        }

        lw.ffn_gate_inp = opt(p + "ffn_gate_inp.weight");
        if (lw.ffn_gate_inp) {
            if (lw.ffn_gate_inp->ne1 > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("MoE ffn_gate_inp ne1 exceeds uint32_t in " + p);
            }
            if (cfg_.n_experts == 0) cfg_.n_experts = static_cast<uint32_t>(lw.ffn_gate_inp->ne1);
            check_shape(lw.ffn_gate_inp, cfg_.d_model, cfg_.n_experts, p + "ffn_gate_inp.weight");
            if (cfg_.n_experts_used == 0 || cfg_.n_experts_used > cfg_.n_experts) {
                throw std::runtime_error("Invalid expert_used_count for MoE layer " + p);
            }
            lw.ffn_gate_inp_b = opt(p + "ffn_gate_inp.bias");
            if (!lw.ffn_gate_inp_b) lw.ffn_gate_inp_b = opt(p + "exp_probs_b.bias");
            if (lw.ffn_gate_inp_b && lw.ffn_gate_inp_b->ne0 < cfg_.n_experts) {
                throw std::runtime_error("Invalid GGUF router bias shape for " + p);
            }

            lw.ffn_gate_exps = opt(p + "ffn_gate_exps.weight");
            lw.ffn_up_exps = opt(p + "ffn_up_exps.weight");
            lw.ffn_down_exps = opt(p + "ffn_down_exps.weight");
            if (lw.ffn_gate_exps && lw.ffn_up_exps && lw.ffn_down_exps) {
                if (lw.ffn_gate_exps->ne1 > std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("MoE expert_ffn_dim exceeds uint32_t in " + p);
                }
                if (cfg_.expert_ffn_dim == 0) cfg_.expert_ffn_dim = static_cast<uint32_t>(lw.ffn_gate_exps->ne1);
                if (cfg_.expert_ffn_dim == 0 || cfg_.expert_ffn_dim % 32 != 0) {
                    throw std::runtime_error("MoE expert_ffn_dim must be positive multiple of 32");
                }
                auto check_3d = [](const TensorView* tv, uint64_t e0, uint64_t e1, uint64_t e2, const std::string& nm) {
                    if (tv->ne0 != e0 || tv->ne1 != e1 || tv->ne2 != e2 || tv->ne3 != 1) {
                        throw std::runtime_error("Invalid 3D MoE tensor shape for " + nm);
                    }
                };
                check_3d(lw.ffn_gate_exps, cfg_.d_model, cfg_.expert_ffn_dim, cfg_.n_experts, p + "ffn_gate_exps.weight");
                check_3d(lw.ffn_up_exps, cfg_.d_model, cfg_.expert_ffn_dim, cfg_.n_experts, p + "ffn_up_exps.weight");
                check_3d(lw.ffn_down_exps, cfg_.expert_ffn_dim, cfg_.d_model, cfg_.n_experts, p + "ffn_down_exps.weight");
            } else {
                lw.ffn_gate_split.resize(cfg_.n_experts, nullptr);
                lw.ffn_up_split.resize(cfg_.n_experts, nullptr);
                lw.ffn_down_split.resize(cfg_.n_experts, nullptr);
                auto check_2d = [&](const TensorView* tv, uint64_t e0, uint64_t e1, const std::string& nm) {
                    if (tv->ne0 != e0 || tv->ne1 != e1 || tv->ne2 != 1 || tv->ne3 != 1) {
                        throw std::runtime_error("Invalid 2D split MoE tensor shape for " + nm);
                    }
                };
                for (uint32_t e = 0; e < cfg_.n_experts; ++e) {
                    const std::string es = std::to_string(e);
                    const TensorView* ge = req(p + "ffn_gate." + es + ".weight");
                    const TensorView* ue = req(p + "ffn_up." + es + ".weight");
                    const TensorView* de = req(p + "ffn_down." + es + ".weight");
                    if (ge->ne1 > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("MoE split expert_ffn_dim exceeds uint32_t in " + p);
                    }
                    if (cfg_.expert_ffn_dim == 0) cfg_.expert_ffn_dim = static_cast<uint32_t>(ge->ne1);
                    if (cfg_.expert_ffn_dim == 0 || cfg_.expert_ffn_dim % 32 != 0) {
                        throw std::runtime_error("MoE expert_ffn_dim must be positive multiple of 32");
                    }
                    check_2d(ge, cfg_.d_model, cfg_.expert_ffn_dim, p + "ffn_gate." + es + ".weight");
                    check_2d(ue, cfg_.d_model, cfg_.expert_ffn_dim, p + "ffn_up." + es + ".weight");
                    check_2d(de, cfg_.expert_ffn_dim, cfg_.d_model, p + "ffn_down." + es + ".weight");
                    lw.ffn_gate_split[e] = ge;
                    lw.ffn_up_split[e] = ue;
                    lw.ffn_down_split[e] = de;
                }
            }

            lw.ffn_gate_shexp = opt(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp = opt(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp = opt(p + "ffn_down_shexp.weight");
            lw.ffn_gate_inp_shexp = opt(p + "ffn_gate_inp_shexp.weight");
            if (lw.ffn_gate_shexp || lw.ffn_up_shexp || lw.ffn_down_shexp) {
                if (!lw.ffn_gate_shexp || !lw.ffn_up_shexp || !lw.ffn_down_shexp) {
                    throw std::runtime_error("Incomplete shared expert tensors in " + p);
                }
                if (lw.ffn_gate_shexp->ne1 > std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("Shared expert ffn_dim exceeds uint32_t in " + p);
                }
                const uint32_t sh_dim = static_cast<uint32_t>(lw.ffn_gate_shexp->ne1);
                if (sh_dim == 0 || sh_dim % 32 != 0) {
                    throw std::runtime_error("Shared expert ffn_dim must be positive multiple of 32 in " + p);
                }
                cfg_.shared_ffn_dim = std::max(cfg_.shared_ffn_dim, sh_dim);
                check_shape(lw.ffn_gate_shexp, cfg_.d_model, sh_dim, p + "ffn_gate_shexp.weight");
                check_shape(lw.ffn_up_shexp, cfg_.d_model, sh_dim, p + "ffn_up_shexp.weight");
                check_shape(lw.ffn_down_shexp, sh_dim, cfg_.d_model, p + "ffn_down_shexp.weight");
            }
            if (lw.ffn_gate_inp_shexp &&
                (lw.ffn_gate_inp_shexp->ne0 != cfg_.d_model ||
                 lw.ffn_gate_inp_shexp->ne1 != 1 ||
                 lw.ffn_gate_inp_shexp->ne2 != 1 ||
                 lw.ffn_gate_inp_shexp->ne3 != 1)) {
                throw std::runtime_error("Invalid GGUF tensor shape for " + p + "ffn_gate_inp_shexp.weight");
            }
        } else {
            lw.w_gate = req(p + "ffn_gate.weight");
            check_shape(lw.w_gate, cfg_.d_model, cfg_.ffn_dim, p + "ffn_gate.weight");
            lw.w_up = req(p + "ffn_up.weight");
            check_shape(lw.w_up, cfg_.d_model, cfg_.ffn_dim, p + "ffn_up.weight");
            lw.w_down = req(p + "ffn_down.weight");
            check_shape(lw.w_down, cfg_.ffn_dim, cfg_.d_model, p + "ffn_down.weight");
        }
    }
    guard.armed = false;
}

std::vector<int32_t> GgufModel::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    const bool use_sentencepiece = (cfg_.tokenizer_model == "llama" && bpe_ranks_.empty());

    std::vector<size_t> next_pos(special_tokens_.size(), std::string::npos);
    for (size_t s = 0; s < special_tokens_.size(); ++s) {
        next_pos[s] = text.find(special_tokens_[s], 0);
    }

    size_t cursor = 0;
    while (cursor < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_sp_idx = std::string::npos;
        for (size_t s = 0; s < special_tokens_.size(); ++s) {
            if (next_pos[s] != std::string::npos && next_pos[s] < cursor) {
                next_pos[s] = text.find(special_tokens_[s], cursor);
            }
            const size_t p = next_pos[s];
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
                best_sp_idx = s;
            }
        }
        size_t chunk_end = (best_pos == std::string::npos) ? text.size() : best_pos;
        if (chunk_end > cursor) {
            const std::string sub = text.substr(cursor, chunk_end - cursor);
            if (use_sentencepiece) {
                std::string sp_text;
                sp_text.reserve(sub.size() + 16);
                for (char ch : sub) {
                    if (ch == ' ') sp_text.append("\xE2\x96\x81");
                    else sp_text.push_back(ch);
                }
                const size_t max_len = std::max<size_t>(max_vocab_token_len_, 1);
                size_t pos = 0;
                while (pos < sp_text.size()) {
                    const size_t try_max = std::min(max_len, sp_text.size() - pos);
                    bool matched = false;
                    for (size_t len = try_max; len >= 1; --len) {
                        auto it = token_to_id_.find(sp_text.substr(pos, len));
                        if (it != token_to_id_.end()) {
                            out.push_back(it->second);
                            pos += len;
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        const auto byte_tok = format_byte_hex_token(static_cast<unsigned char>(sp_text[pos]));
                        auto it = token_to_id_.find(byte_tok);
                        if (it != token_to_id_.end()) out.push_back(it->second);
                        ++pos;
                    }
                }
            } else {
                auto is_letter_or_utf8 = [](unsigned char ch) {
                    return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch >= 0x80;
                };
                std::vector<std::string> pieces;
                size_t i = 0;
                while (i < sub.size()) {
                    unsigned char c = static_cast<unsigned char>(sub[i]);
                    if (c >= '0' && c <= '9') {
                        pieces.emplace_back(1, static_cast<char>(c));
                        ++i;
                    } else if (c == '\r' || c == '\n') {
                        size_t j = i;
                        while (j < sub.size() && (sub[j] == '\r' || sub[j] == '\n')) ++j;
                        pieces.push_back(sub.substr(i, j - i));
                        i = j;
                    } else if (c == '\t' || c == '\v' || c == '\f') {
                        size_t j = i;
                        while (j < sub.size() && (sub[j] == '\t' || sub[j] == '\v' || sub[j] == '\f')) ++j;
                        pieces.push_back(sub.substr(i, j - i));
                        i = j;
                    } else {
                        size_t j = i;
                        if (sub[j] == ' ') ++j;
                        if (j < sub.size()) {
                            unsigned char c2 = static_cast<unsigned char>(sub[j]);
                            if (is_letter_or_utf8(c2)) {
                                while (j < sub.size() && is_letter_or_utf8(static_cast<unsigned char>(sub[j]))) ++j;
                            } else if (c2 >= '0' && c2 <= '9') {
                                if (j == i) ++j;
                            } else if (c2 != ' ' && c2 != '\r' && c2 != '\n' &&
                                       c2 != '\t' && c2 != '\v' && c2 != '\f') {
                                while (j < sub.size()) {
                                    unsigned char cj = static_cast<unsigned char>(sub[j]);
                                    if (cj != ' ' && cj != '\r' && cj != '\n' &&
                                        cj != '\t' && cj != '\v' && cj != '\f' &&
                                        !is_letter_or_utf8(cj) && !(cj >= '0' && cj <= '9')) {
                                        ++j;
                                    } else {
                                        break;
                                    }
                                }
                            } else {
                                while (j < sub.size() && sub[j] == ' ') {
                                    if (j + 1 < sub.size() && sub[j + 1] != ' ' &&
                                        sub[j + 1] != '\r' && sub[j + 1] != '\n' &&
                                        sub[j + 1] != '\t' && sub[j + 1] != '\v' && sub[j + 1] != '\f') {
                                        break;
                                    }
                                    ++j;
                                }
                            }
                        }
                        pieces.push_back(sub.substr(i, j - i));
                        i = j;
                    }
                }

                const auto& codec = Gpt2ByteCodec::instance();
                std::string key_buf;
                key_buf.reserve(64);
                struct BpeSym {
                    std::string text;
                    size_t off = 0;
                    size_t len = 0;
                };
                for (const auto& piece : pieces) {
                    size_t chunk_start = 0;
                    while (chunk_start < piece.size()) {
                        size_t piece_end = std::min(piece.size(), chunk_start + 256);
                        if (piece_end < piece.size()) {
                            while (piece_end > chunk_start &&
                                   (static_cast<unsigned char>(piece[piece_end]) & 0xC0) == 0x80) {
                                --piece_end;
                            }
                            if (piece_end == chunk_start) {
                                piece_end = std::min(piece.size(), chunk_start + 256);
                            }
                        }
                        const std::string_view chunk(piece.data() + chunk_start, piece_end - chunk_start);
                        chunk_start = piece_end;

                        std::vector<BpeSym> syms;
                        syms.reserve(chunk.size());
                        for (size_t idx = 0; idx < chunk.size(); ++idx) {
                            unsigned char b = static_cast<unsigned char>(chunk[idx]);
                            syms.push_back(BpeSym{codec.byte_to_utf8[b], idx, 1});
                        }
                        while (syms.size() > 1) {
                            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                            size_t best_idx = std::string::npos;
                            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                                key_buf.assign(syms[k].text);
                                key_buf.push_back(' ');
                                key_buf.append(syms[k + 1].text);
                                auto it = bpe_ranks_.find(key_buf);
                                if (it != bpe_ranks_.end() && it->second < best_rank) {
                                    best_rank = it->second;
                                    best_idx = k;
                                }
                            }
                            if (best_idx == std::string::npos) break;
                            syms[best_idx].text += syms[best_idx + 1].text;
                            syms[best_idx].len += syms[best_idx + 1].len;
                            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
                        }
                        for (const auto& s : syms) {
                            auto it = token_to_id_.find(s.text);
                            if (it != token_to_id_.end()) {
                                out.push_back(it->second);
                                continue;
                            }
                            for (size_t k = 0; k < s.len; ++k) {
                                unsigned char b = static_cast<unsigned char>(chunk[s.off + k]);
                                auto bit = token_to_id_.find(codec.byte_to_utf8[b]);
                                if (bit != token_to_id_.end()) {
                                    out.push_back(bit->second);
                                } else {
                                    auto xit = token_to_id_.find(format_byte_hex_token(b));
                                    if (xit != token_to_id_.end()) out.push_back(xit->second);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (best_pos != std::string::npos) {
            const std::string& best_sp = special_tokens_[best_sp_idx];
            auto it = token_to_id_.find(best_sp);
            if (it != token_to_id_.end()) out.push_back(it->second);
            cursor = best_pos + best_sp.size();
        } else {
            break;
        }
    }
    return out;
}

std::string GgufModel::decode_token(int32_t token_id, bool skip_special) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_.size()) return "";
    const std::string& raw = vocab_[static_cast<size_t>(token_id)];
    if (special_token_ids_.count(token_id)) {
        return skip_special ? std::string{} : raw;
    }

    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>' &&
        std::isxdigit(static_cast<unsigned char>(raw[3])) &&
        std::isxdigit(static_cast<unsigned char>(raw[4]))) {
        auto hex_val = [](char ch) -> uint8_t {
            if (ch >= '0' && ch <= '9') return static_cast<uint8_t>(ch - '0');
            if (ch >= 'a' && ch <= 'f') return static_cast<uint8_t>(10 + ch - 'a');
            return static_cast<uint8_t>(10 + ch - 'A');
        };
        const char byte_ch = static_cast<char>((hex_val(raw[3]) << 4) | hex_val(raw[4]));
        return std::string(1, byte_ch);
    }

    if (cfg_.tokenizer_model == "llama" && bpe_ranks_.empty()) {
        return replace_sentencepiece_spaces(raw);
    }

    const auto& codec = Gpt2ByteCodec::instance();
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        unsigned char c = static_cast<unsigned char>(raw[i]);
        size_t clen = (c < 0x80) ? 1
                    : ((c & 0xE0) == 0xC0 ? 2
                    : ((c & 0xF0) == 0xE0 ? 3
                    : ((c & 0xF8) == 0xF0 ? 4 : 1)));
        if (i + clen > raw.size()) {
            out.push_back(raw[i]);
            ++i;
            continue;
        }
        std::string ch = raw.substr(i, clen);
        auto it = codec.utf8_to_byte.find(ch);
        if (it != codec.utf8_to_byte.end()) out.push_back(static_cast<char>(it->second));
        else out += ch;
        i += clen;
    }
    if (cfg_.tokenizer_model == "llama") {
        out = replace_sentencepiece_spaces(std::move(out));
    }
    return out;
}

std::string GgufModel::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string out;
    for (int32_t id : token_ids) {
        out += decode_token(id, skip_special);
    }
    return out;
}

ChatTemplateKind GgufModel::detect_chat_template() const {
    if (cfg_.chat_template.find("<|im_start|>") != std::string::npos ||
        token_to_id_.count("<|im_start|>")) {
        return ChatTemplateKind::CHATML;
    }
    if (cfg_.chat_template.find("<|start_header_id|>") != std::string::npos ||
        cfg_.chat_template.find("<|eot_id|>") != std::string::npos ||
        token_to_id_.count("<|start_header_id|>") ||
        token_to_id_.count("<|eot_id|>")) {
        return ChatTemplateKind::LLAMA3;
    }
    if (cfg_.chat_template.find("<start_of_turn>") != std::string::npos ||
        token_to_id_.count("<start_of_turn>")) {
        return ChatTemplateKind::GEMMA;
    }
    if (cfg_.chat_template.find("[INST]") != std::string::npos) {
        return ChatTemplateKind::MISTRAL;
    }
    return ChatTemplateKind::GENERIC;
}

std::string GgufModel::format_chat_prompt(const std::vector<ChatMessage>& messages,
                                          bool add_generation_prompt) const {
    if (messages.size() == 1 && messages[0].role == "__offram_raw_prompt__") {
        return messages[0].content;
    }
    const ChatTemplateKind kind = detect_chat_template();
    std::string out;
    if (kind == ChatTemplateKind::CHATML) {
        for (const auto& m : messages) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        if (add_generation_prompt) out += "<|im_start|>assistant\n";
    } else if (kind == ChatTemplateKind::LLAMA3) {
        out += "<|begin_of_text|>";
        for (const auto& m : messages) {
            out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
        }
        if (add_generation_prompt) out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    } else if (kind == ChatTemplateKind::GEMMA) {
        for (const auto& m : messages) {
            const std::string role = (m.role == "assistant") ? "model" : m.role;
            out += "<start_of_turn>" + role + "\n" + m.content + "<end_of_turn>\n";
        }
        if (add_generation_prompt) out += "<start_of_turn>model\n";
    } else if (kind == ChatTemplateKind::MISTRAL) {
        for (const auto& m : messages) {
            if (m.role == "user") out += "[INST] " + m.content + " [/INST]";
            else out += m.content;
        }
    } else {
        for (const auto& m : messages) {
            std::string label = m.role;
            if (!label.empty()) {
                label[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(label[0])));
            }
            out += label + ": " + m.content + "\n";
        }
        if (add_generation_prompt) out += "Assistant:";
    }
    return out;
}

int32_t GgufModel::sample_logits(std::vector<float>& logits,
                                 const std::vector<int32_t>& recent_tokens,
                                 const SamplingParams& params,
                                 std::mt19937_64& rng) {
    if (logits.empty()) return -1;

    for (float& v : logits) {
        if (!std::isfinite(v)) v = -1e30f;
    }

    const float repeat_penalty = (std::isfinite(params.repeat_penalty) && params.repeat_penalty > 0.0f)
                                     ? params.repeat_penalty
                                     : 1.0f;
    const float temperature = std::isfinite(params.temperature) ? params.temperature : 1.0f;
    float top_p = std::isfinite(params.top_p) ? params.top_p : 1.0f;
    if (top_p <= 0.0f) top_p = 1e-6f;
    else if (top_p > 1.0f) top_p = 1.0f;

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
            if (tok >= 0 && static_cast<size_t>(tok) < logits.size()) {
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

    if (temperature <= 1e-6f) {
        auto max_it = std::max_element(logits.begin(), logits.end());
        return static_cast<int32_t>(std::distance(logits.begin(), max_it));
    }

    const float inv_temp = 1.0f / temperature;
    thread_local std::vector<std::pair<float, int32_t>> candidates;
    candidates.clear();
    if (candidates.capacity() < logits.size()) {
        candidates.reserve(logits.size());
    }
    for (size_t i = 0; i < logits.size(); ++i) {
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
    if (k == logits.size() && top_p >= 1.0f) {
        for (const auto& c : candidates) {
            if (c.first > max_val) max_val = c.first;
        }
    }

    thread_local std::vector<double> probs;
    probs.resize(candidates.size());
    double sum = 0.0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const double p = std::exp(static_cast<double>(candidates[i].first - max_val));
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        return candidates[0].second;
    }
    for (double& p : probs) p /= sum;

    size_t cutoff = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        cutoff = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            cutoff = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
        }
        if (cutoff == 0) cutoff = 1;
    }

    std::discrete_distribution<size_t> dist(probs.begin(),
                                            probs.begin() + static_cast<std::ptrdiff_t>(cutoff));
    return candidates[dist(rng)].second;
}

void GgufModel::dequantize_row(const TensorView& t, size_t row_idx, float* dst) {
    const uint64_t total_rows = t.ne1 * std::max<uint64_t>(t.ne2, 1) * std::max<uint64_t>(t.ne3, 1);
    if (row_idx >= total_rows) {
        throw std::out_of_range("dequantize_row index out of bounds for tensor " + t.name);
    }
    const size_t row_bytes = ggml_row_bytes(t.type, t.ne0);
    const uint8_t* src = static_cast<const uint8_t*>(t.data) + row_idx * row_bytes;

    switch (t.type) {
        case GgmlType::F32:
            std::memcpy(dst, src, t.ne0 * sizeof(float));
            return;
        case GgmlType::F16: {
            const auto* h = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < t.ne0; ++i) dst[i] = fp16_to_fp32(h[i]);
            return;
        }
        case GgmlType::Q4_0: {
            const auto* b = reinterpret_cast<const RawBlockQ4_0*>(src);
            size_t nb = t.ne0 / 32;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = static_cast<float>((b[i].qs[j] & 0x0F) - 8) * d;
                    dst[i * 32 + j + 16] = static_cast<float>((b[i].qs[j] >> 4) - 8) * d;
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const auto* b = reinterpret_cast<const RawBlockQ4_1*>(src);
            size_t nb = t.ne0 / 32;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                float m = fp16_to_fp32(b[i].m);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = static_cast<float>(b[i].qs[j] & 0x0F) * d + m;
                    dst[i * 32 + j + 16] = static_cast<float>(b[i].qs[j] >> 4) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const auto* b = reinterpret_cast<const RawBlockQ5_0*>(src);
            size_t nb = t.ne0 / 32;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                uint32_t qh = 0;
                std::memcpy(&qh, b[i].qh, sizeof(uint32_t));
                for (int j = 0; j < 16; ++j) {
                    uint8_t xh_0 = ((qh >> j) & 1u) << 4;
                    uint8_t xh_1 = ((qh >> (j + 16)) & 1u) << 4;
                    dst[i * 32 + j]      = static_cast<float>(((b[i].qs[j] & 0x0F) | xh_0) - 16) * d;
                    dst[i * 32 + j + 16] = static_cast<float>(((b[i].qs[j] >> 4) | xh_1) - 16) * d;
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const auto* b = reinterpret_cast<const RawBlockQ5_1*>(src);
            size_t nb = t.ne0 / 32;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                float m = fp16_to_fp32(b[i].m);
                uint32_t qh = 0;
                std::memcpy(&qh, b[i].qh, sizeof(uint32_t));
                for (int j = 0; j < 16; ++j) {
                    uint8_t xh_0 = ((qh >> j) & 1u) << 4;
                    uint8_t xh_1 = ((qh >> (j + 16)) & 1u) << 4;
                    dst[i * 32 + j]      = static_cast<float>((b[i].qs[j] & 0x0F) | xh_0) * d + m;
                    dst[i * 32 + j + 16] = static_cast<float>((b[i].qs[j] >> 4) | xh_1) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q8_0: {
            const auto* b = reinterpret_cast<const RawBlockQ8_0*>(src);
            size_t nb = t.ne0 / 32;
            for (size_t i = 0; i < nb; ++i) {
                float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < 32; ++j) dst[i * 32 + j] = static_cast<float>(b[i].qs[j]) * d;
            }
            return;
        }
        case GgmlType::Q4_K: {
            const auto* b = reinterpret_cast<const RawBlockQ4_K*>(src);
            size_t nb = t.ne0 / 256;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                const float min = fp16_to_fp32(b[i].dmin);
                const uint8_t* q = b[i].qs;
                float* y = dst + i * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, b[i].scales, sc1, m1);
                    get_scale_min_k4(is + 1, b[i].scales, sc2, m2);
                    const float d1 = d * sc1, min1 = min * m1;
                    const float d2 = d * sc2, min2 = min * m2;
                    for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (q[l] & 0xF) - min1;
                    for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4)  - min2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const auto* b = reinterpret_cast<const RawBlockQ6_K*>(src);
            size_t nb = t.ne0 / 256;
            for (size_t i = 0; i < nb; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                const uint8_t* ql = b[i].ql;
                const uint8_t* qh = b[i].qh;
                const int8_t* sc = b[i].scales;
                float* y = dst + i * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q5_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ4_NL:
        case GgmlType::IQ4_XS:
        case GgmlType::BF16:
        case GgmlType::MXFP4:
            quants_extra::dequantize_extra_row(static_cast<uint32_t>(t.type), src, t.ne0, dst);
            return;
    }
}

void GgufModel::quantize_q8_0(const float* x, size_t n, BlockQ8_0* out) {
    const size_t nb = n / 32;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const int8x16_t min_q = vdupq_n_s8(-127);
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        const float32x4_t v0 = vld1q_f32(xb + 0);
        const float32x4_t v1 = vld1q_f32(xb + 4);
        const float32x4_t v2 = vld1q_f32(xb + 8);
        const float32x4_t v3 = vld1q_f32(xb + 12);
        const float32x4_t v4 = vld1q_f32(xb + 16);
        const float32x4_t v5 = vld1q_f32(xb + 20);
        const float32x4_t v6 = vld1q_f32(xb + 24);
        const float32x4_t v7 = vld1q_f32(xb + 28);

        const float32x4_t m0 = vmaxnmq_f32(vabsq_f32(v0), vabsq_f32(v1));
        const float32x4_t m1 = vmaxnmq_f32(vabsq_f32(v2), vabsq_f32(v3));
        const float32x4_t m2 = vmaxnmq_f32(vabsq_f32(v4), vabsq_f32(v5));
        const float32x4_t m3 = vmaxnmq_f32(vabsq_f32(v6), vabsq_f32(v7));
        const float amax = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3)));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        out[b].d = d;

        const float32x4_t vid = vdupq_n_f32(id);
        auto quant16 = [&](float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3) -> int8x16_t {
            const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(a0, vid));
            const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(a1, vid));
            const int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(a2, vid));
            const int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(a3, vid));
            const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            return vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), min_q);
        };
        const int8x16_t q_lo = quant16(v0, v1, v2, v3);
        const int8x16_t q_hi = quant16(v4, v5, v6, v7);
        vst1q_s8(out[b].qs, q_lo);
        vst1q_s8(out[b].qs + 16, q_hi);
        out[b].isum_lo = vaddlvq_s8(q_lo);
        out[b].isum_hi = vaddlvq_s8(q_hi);
    }
#else
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (std::isfinite(xb[j])) amax = std::max(amax, std::fabs(xb[j]));
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        out[b].d = d;
        int32_t s_lo = 0, s_hi = 0;
        for (int j = 0; j < 16; ++j) {
            const float v = std::isfinite(xb[j]) ? xb[j] * id : 0.0f;
            int8_t q = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v)), -127, 127));
            out[b].qs[j] = q;
            s_lo += q;
        }
        for (int j = 16; j < 32; ++j) {
            const float v = std::isfinite(xb[j]) ? xb[j] * id : 0.0f;
            int8_t q = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v)), -127, 127));
            out[b].qs[j] = q;
            s_hi += q;
        }
        out[b].isum_lo = static_cast<int16_t>(s_lo);
        out[b].isum_hi = static_cast<int16_t>(s_hi);
    }
#endif
}

float GgufModel::dot_quant_row(GgmlType type, const void* row_ptr, size_t cols,
                               const float* x_f32, const BlockQ8_0* x_q8) {
    if (type == GgmlType::Q4_0 && x_q8) {
        return dot_row_q4_0_q8_0(static_cast<const RawBlockQ4_0*>(row_ptr), x_q8, cols / 32);
    }
    if (type == GgmlType::Q8_0 && x_q8) {
        return dot_row_q8_0_q8_0(static_cast<const RawBlockQ8_0*>(row_ptr), x_q8, cols / 32);
    }
    if (type == GgmlType::Q4_K && x_q8) {
        return dot_row_q4_K_q8_0(static_cast<const RawBlockQ4_K*>(row_ptr), x_q8, cols / 256);
    }
    if (type == GgmlType::Q6_K && x_q8) {
        return dot_row_q6_K_q8_0(static_cast<const RawBlockQ6_K*>(row_ptr), x_q8, cols / 256);
    }
    if (quants_extra::is_fast_q8_extra_quant(static_cast<uint32_t>(type))) {
        if (x_q8 && (type != GgmlType::BF16 || (cols % 32 == 0))) {
            return quants_extra::dot_extra_row_q8_0(static_cast<uint32_t>(type), row_ptr, cols, x_q8);
        }
        if (x_f32) {
            return quants_extra::dot_extra_row_f32(static_cast<uint32_t>(type), row_ptr, cols, x_f32);
        }
        throw std::invalid_argument("dot_quant_row requires x_f32 for BF16 when cols is not a multiple of 32");
    }
    const float* xf = x_f32;
    thread_local std::vector<float> tmp_x;
    if (!xf) {
        if (!x_q8) throw std::invalid_argument("dot_quant_row requires x_f32 or x_q8");
        if (tmp_x.size() < cols) tmp_x.resize(cols);
        const size_t nb = cols / 32;
        for (size_t b = 0; b < nb; ++b) {
            const float d = x_q8[b].d;
            for (int j = 0; j < 32; ++j) tmp_x[b * 32 + j] = static_cast<float>(x_q8[b].qs[j]) * d;
        }
        xf = tmp_x.data();
    }
    TensorView tv{"tmp", type, cols, 1, row_ptr, ggml_row_bytes(type, cols)};
    thread_local std::vector<float> tmp;
    if (tmp.size() < cols) tmp.resize(cols);
    dequantize_row(tv, 0, tmp.data());
    float sum = 0.0f;
    for (size_t c = 0; c < cols; ++c) sum += tmp[c] * xf[c];
    return sum;
}

void GgufModel::matvec(const TensorView& W, const TensorView* bias,
                       const float* x_f32, const BlockQ8_0* x_q8,
                       float* y_out, int num_threads) {
    const size_t rows = static_cast<size_t>(W.ne1);
    const size_t cols = static_cast<size_t>(W.ne0);
    const size_t row_bytes = ggml_row_bytes(W.type, cols);
    const auto* base = static_cast<const uint8_t*>(W.data);
    if (bias) {
        if (bias->ne0 < rows) {
            throw std::runtime_error("Bias tensor ne0 smaller than matvec rows");
        }
        if (bias->type != GgmlType::F32 && bias->type != GgmlType::F16) {
            throw std::runtime_error("Unsupported bias tensor type");
        }
    }

    const size_t total_bytes = rows * row_bytes;
    int eff_threads = effective_apple_pcore_cap(num_threads);
    if (eff_threads > 1) {
        if (total_bytes < (512u << 10)) eff_threads = std::min(eff_threads, 4);
    }

    parallel_compute_chunks(rows, eff_threads, [&](size_t /*tid*/, size_t r_beg, size_t r_end) {
        size_t r = r_beg;
#if defined(__ARM_FEATURE_DOTPROD)
        if (x_q8 != nullptr &&
            (W.type == GgmlType::Q4_0 || W.type == GgmlType::Q8_0 ||
             W.type == GgmlType::Q4_K || W.type == GgmlType::Q6_K)) {
            const size_t nb_q8 = cols / 32;
            const size_t nb_256 = cols / 256;
            for (; r + 4 <= r_end; r += 4) {
                const float bvals[4] = {
                    read_bias_row(bias, r + 0), read_bias_row(bias, r + 1),
                    read_bias_row(bias, r + 2), read_bias_row(bias, r + 3)
                };
                switch (W.type) {
                    case GgmlType::Q4_0: {
                        const RawBlockQ4_0* const w[4] = {
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 3) * row_bytes)
                        };
                        dot_4rows_q4_0_q8_0(w, x_q8, nb_q8, bvals, &y_out[r]);
                        break;
                    }
                    case GgmlType::Q8_0: {
                        const RawBlockQ8_0* const w[4] = {
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 3) * row_bytes)
                        };
                        dot_4rows_q8_0_q8_0(w, x_q8, nb_q8, bvals, &y_out[r]);
                        break;
                    }
                    case GgmlType::Q4_K: {
                        const RawBlockQ4_K* const w[4] = {
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 3) * row_bytes)
                        };
                        dot_4rows_q4_K_q8_0(w, x_q8, nb_256, bvals, &y_out[r]);
                        break;
                    }
                    case GgmlType::Q6_K: {
                        const RawBlockQ6_K* const w[4] = {
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 3) * row_bytes)
                        };
                        dot_4rows_q6_K_q8_0(w, x_q8, nb_256, bvals, &y_out[r]);
                        break;
                    }
                    default:
                        break;
                }
            }
        }
#endif
        for (; r < r_end; ++r) {
            y_out[r] = dot_quant_row(W.type, base + r * row_bytes, cols, x_f32, x_q8) + read_bias_row(bias, r);
        }
    });
}

void GgufModel::matbatch(const TensorView& W, const TensorView* bias,
                         const float* x_batch_f32, const BlockQ8_0* x_batch_q8,
                         size_t batch_size, float* y_batch_out, int num_threads) {
    if (batch_size == 0) return;
    if (batch_size == 1) {
        matvec(W, bias, x_batch_f32, x_batch_q8, y_batch_out, num_threads);
        return;
    }
    const size_t rows = static_cast<size_t>(W.ne1);
    const size_t cols = static_cast<size_t>(W.ne0);
    const size_t nb_q8 = cols / 32;
    const size_t row_bytes = ggml_row_bytes(W.type, cols);
    const auto* base = static_cast<const uint8_t*>(W.data);
    if (bias) {
        if (bias->ne0 < rows) {
            throw std::runtime_error("Bias tensor ne0 smaller than matbatch rows");
        }
        if (bias->type != GgmlType::F32 && bias->type != GgmlType::F16) {
            throw std::runtime_error("Unsupported bias tensor type");
        }
    }

    const bool use_fused = (x_batch_q8 != nullptr) &&
                           (W.type == GgmlType::Q4_0 || W.type == GgmlType::Q8_0 ||
                            W.type == GgmlType::Q4_K || W.type == GgmlType::Q6_K ||
                            (quants_extra::is_fast_q8_extra_quant(static_cast<uint32_t>(W.type)) &&
                             (W.type != GgmlType::BF16 || (cols % 32 == 0))));

    std::vector<float> x_scratch;
    const float* xf_base = x_batch_f32;
    if (!use_fused && !xf_base) {
        if (!x_batch_q8) throw std::invalid_argument("matbatch requires x_batch_f32 or x_batch_q8");
        x_scratch.resize(batch_size * cols);
        for (size_t b = 0; b < batch_size; ++b) {
            const BlockQ8_0* xb = x_batch_q8 + b * nb_q8;
            float* dst = x_scratch.data() + b * cols;
            for (size_t k = 0; k < nb_q8; ++k) {
                const float d = xb[k].d;
                for (int j = 0; j < 32; ++j) dst[k * 32 + j] = static_cast<float>(xb[k].qs[j]) * d;
            }
        }
        xf_base = x_scratch.data();
    }

    const int eff_threads = effective_apple_pcore_cap(num_threads);
    parallel_compute_chunks(rows, eff_threads, [&](size_t /*tid*/, size_t r_beg, size_t r_end) {
        size_t r = r_beg;
#if defined(__ARM_FEATURE_DOTPROD)
        if (use_fused &&
            (W.type == GgmlType::Q4_0 || W.type == GgmlType::Q8_0 ||
             W.type == GgmlType::Q4_K || W.type == GgmlType::Q6_K)) {
            const size_t nb_256 = cols / 256;
            for (; r + 4 <= r_end; r += 4) {
                const float bvals[4] = {
                    read_bias_row(bias, r + 0), read_bias_row(bias, r + 1),
                    read_bias_row(bias, r + 2), read_bias_row(bias, r + 3)
                };
                switch (W.type) {
                    case GgmlType::Q4_0: {
                        const RawBlockQ4_0* const w[4] = {
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_0*>(base + (r + 3) * row_bytes)
                        };
                        size_t b = 0;
                        for (; b + 4 <= batch_size; b += 4) {
                            dot_4x4_q4_0_q8_0(w, x_batch_q8 + b * nb_q8, nb_q8, bvals, rows, &y_batch_out[b * rows + r]);
                        }
                        for (; b < batch_size; ++b) {
                            dot_4rows_q4_0_q8_0(w, x_batch_q8 + b * nb_q8, nb_q8, bvals, &y_batch_out[b * rows + r]);
                        }
                        break;
                    }
                    case GgmlType::Q8_0: {
                        const RawBlockQ8_0* const w[4] = {
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ8_0*>(base + (r + 3) * row_bytes)
                        };
                        size_t b = 0;
                        for (; b + 4 <= batch_size; b += 4) {
                            dot_4x4_q8_0_q8_0(w, x_batch_q8 + b * nb_q8, nb_q8, bvals, rows, &y_batch_out[b * rows + r]);
                        }
                        for (; b < batch_size; ++b) {
                            dot_4rows_q8_0_q8_0(w, x_batch_q8 + b * nb_q8, nb_q8, bvals, &y_batch_out[b * rows + r]);
                        }
                        break;
                    }
                    case GgmlType::Q4_K: {
                        const RawBlockQ4_K* const w[4] = {
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ4_K*>(base + (r + 3) * row_bytes)
                        };
                        size_t b = 0;
                        for (; b + 4 <= batch_size; b += 4) {
                            dot_4x4_q4_K_q8_0(w, x_batch_q8 + b * nb_q8, nb_q8, nb_256, bvals, rows, &y_batch_out[b * rows + r]);
                        }
                        for (; b < batch_size; ++b) {
                            dot_4rows_q4_K_q8_0(w, x_batch_q8 + b * nb_q8, nb_256, bvals, &y_batch_out[b * rows + r]);
                        }
                        break;
                    }
                    case GgmlType::Q6_K: {
                        const RawBlockQ6_K* const w[4] = {
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 0) * row_bytes),
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 1) * row_bytes),
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 2) * row_bytes),
                            reinterpret_cast<const RawBlockQ6_K*>(base + (r + 3) * row_bytes)
                        };
                        size_t b = 0;
                        for (; b + 4 <= batch_size; b += 4) {
                            dot_4x4_q6_K_q8_0(w, x_batch_q8 + b * nb_q8, nb_q8, nb_256, bvals, rows, &y_batch_out[b * rows + r]);
                        }
                        for (; b < batch_size; ++b) {
                            dot_4rows_q6_K_q8_0(w, x_batch_q8 + b * nb_q8, nb_256, bvals, &y_batch_out[b * rows + r]);
                        }
                        break;
                    }
                    default:
                        break;
                }
            }
        }
#endif
        for (; r < r_end; ++r) {
            const uint8_t* rptr = base + r * row_bytes;
            const float bval = read_bias_row(bias, r);

            if (use_fused) {
                switch (W.type) {
                    case GgmlType::Q4_0: {
                        const auto* w_q4 = reinterpret_cast<const RawBlockQ4_0*>(rptr);
                        size_t b = 0;
#if defined(__AVX2__)
                        for (; b + 8 <= batch_size; b += 8) {
                            dot_row_q4_0_q8_0_batch8(w_q4, x_batch_q8 + b * nb_q8, nb_q8, bval, rows, &y_batch_out[b * rows + r]);
                        }
#endif
                        for (; b < batch_size; ++b) {
                            y_batch_out[b * rows + r] = dot_row_q4_0_q8_0(w_q4, x_batch_q8 + b * nb_q8, nb_q8) + bval;
                        }
                        break;
                    }
                    case GgmlType::Q8_0: {
                        const auto* w_q8 = reinterpret_cast<const RawBlockQ8_0*>(rptr);
                        for (size_t b = 0; b < batch_size; ++b) {
                            y_batch_out[b * rows + r] = dot_row_q8_0_q8_0(w_q8, x_batch_q8 + b * nb_q8, nb_q8) + bval;
                        }
                        break;
                    }
                    case GgmlType::Q4_K: {
                        const auto* w_q4k = reinterpret_cast<const RawBlockQ4_K*>(rptr);
                        const size_t nb_256 = cols / 256;
                        for (size_t b = 0; b < batch_size; ++b) {
                            y_batch_out[b * rows + r] = dot_row_q4_K_q8_0(w_q4k, x_batch_q8 + b * nb_q8, nb_256) + bval;
                        }
                        break;
                    }
                    case GgmlType::Q6_K: {
                        const auto* w_q6k = reinterpret_cast<const RawBlockQ6_K*>(rptr);
                        const size_t nb_256 = cols / 256;
                        for (size_t b = 0; b < batch_size; ++b) {
                            y_batch_out[b * rows + r] = dot_row_q6_K_q8_0(w_q6k, x_batch_q8 + b * nb_q8, nb_256) + bval;
                        }
                        break;
                    }
                    case GgmlType::Q4_1:
                    case GgmlType::Q5_0:
                    case GgmlType::Q5_1:
                    case GgmlType::Q2_K:
                    case GgmlType::Q3_K:
                    case GgmlType::Q5_K:
                    case GgmlType::IQ2_XXS:
                    case GgmlType::IQ2_XS:
                    case GgmlType::IQ3_XXS:
                    case GgmlType::IQ3_S:
                    case GgmlType::IQ4_NL:
                    case GgmlType::IQ4_XS:
                    case GgmlType::BF16:
                    case GgmlType::MXFP4: {
                        const uint32_t qt = static_cast<uint32_t>(W.type);
                        for (size_t b = 0; b < batch_size; ++b) {
                            y_batch_out[b * rows + r] = quants_extra::dot_extra_row_q8_0(qt, rptr, cols, x_batch_q8 + b * nb_q8) + bval;
                        }
                        break;
                    }
                    default:
                        break;
                }
            } else {
                const float* w_f32 = nullptr;
                thread_local std::vector<float> w_row_buf;
                if (W.type == GgmlType::F32) {
                    w_f32 = reinterpret_cast<const float*>(rptr);
                } else {
                    if (w_row_buf.size() < cols) w_row_buf.resize(cols);
                    dequantize_row(W, r, w_row_buf.data());
                    w_f32 = w_row_buf.data();
                }
                for (size_t b = 0; b < batch_size; ++b) {
                    const float* xb = xf_base + b * cols;
                    float sum = 0.0f;
                    for (size_t c = 0; c < cols; ++c) sum += w_f32[c] * xb[c];
                    y_batch_out[b * rows + r] = sum + bval;
                }
            }
        }
    });
}

size_t GgufModel::tensor_row_bytes(GgmlType type, uint64_t ne0) {
    return ggml_row_bytes(type, ne0);
}

void GgufModel::rms_norm(const float* x, const TensorView& weight, float eps, size_t n, float* y) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    if (weight.type == GgmlType::F32) {
        const auto* w = static_cast<const float*>(weight.data);
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        std::vector<float> wf(n);
        dequantize_row(weight, 0, wf.data());
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * wf[i];
    }
}

void GgufModel::apply_qk_norm(float* x, const TensorView* weight, float eps, uint32_t n_heads, uint32_t head_dim) {
    if (!weight || !x || n_heads == 0 || head_dim == 0) return;
    if (weight->ne0 == head_dim) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* hx = x + static_cast<size_t>(h) * head_dim;
            rms_norm(hx, *weight, eps, head_dim, hx);
        }
    } else {
        const size_t full = static_cast<size_t>(n_heads) * head_dim;
        if (weight->ne0 >= full) {
            rms_norm(x, *weight, eps, full, x);
        }
    }
}

RopeCache GgufModel::make_rope_cache(uint32_t head_dim, uint32_t pos, float theta, bool neox) {
    const uint32_t half = head_dim / 2;
    RopeCache rc;
    rc.cos_val.resize(half);
    rc.sin_val.resize(half);
    rc.neox = neox;
    for (uint32_t i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(pos) * freq;
        rc.cos_val[i] = std::cos(ang);
        rc.sin_val[i] = std::sin(ang);
    }
    return rc;
}

RopeCache GgufModel::make_rope_cache_for_model(const ModelConfig& cfg, const TensorView* rope_freqs, uint32_t pos) {
    const uint32_t head_dim = cfg.head_dim;
    const uint32_t rope_dim = (cfg.rope_dim > 0 && cfg.rope_dim <= head_dim) ? cfg.rope_dim : head_dim;
    const uint32_t half = head_dim / 2;
    const uint32_t rope_half = rope_dim / 2;
    RopeCache rc;
    rc.cos_val.assign(half, 1.0f);
    rc.sin_val.assign(half, 0.0f);
    rc.neox = cfg.rope_neox;

    std::vector<float> freq_factors;
    if (rope_freqs && rope_freqs->ne0 >= rope_half) {
        freq_factors.resize(rope_freqs->ne0);
        dequantize_row(*rope_freqs, 0, freq_factors.data());
    }

    const bool use_yarn = (cfg.rope_scaling_type == "yarn" && cfg.rope_orig_ctx > 0 &&
                           cfg.rope_theta > 1.0f &&
                           cfg.rope_freq_scale > 0.0f && cfg.rope_freq_scale < 1.0f);
    const float mscale = cfg.effective_rope_mscale();
    const float rope_scale = cfg.is_mla() ? 1.0f : mscale;
    float low = 0.0f, high = 0.0f;
    if (use_yarn) {
        auto find_dim = [&](float n_rot) -> float {
            return static_cast<float>(rope_dim) *
                   std::log(static_cast<float>(cfg.rope_orig_ctx) / (n_rot * 2.0f * 3.14159265358979323846f)) /
                   (2.0f * std::log(cfg.rope_theta));
        };
        low = std::max(0.0f, std::floor(find_dim(cfg.yarn_beta_fast)));
        high = std::min(static_cast<float>(rope_dim - 1), std::ceil(find_dim(cfg.yarn_beta_slow)));
    }

    for (uint32_t i = 0; i < rope_half; ++i) {
        float freq = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        if (!freq_factors.empty()) {
            freq /= freq_factors[i];
        }
        if (use_yarn) {
            const float denom = std::max(high - low, 0.001f);
            const float ramp = std::clamp((static_cast<float>(i) - low) / denom, 0.0f, 1.0f);
            const float interp = freq * cfg.rope_freq_scale;
            const float ext = (cfg.yarn_ext_factor >= 0.0f) ? cfg.yarn_ext_factor : 1.0f;
            const float y_mix = (1.0f - ramp) * ext;
            freq = interp * (1.0f - y_mix) + freq * y_mix;
        } else {
            freq *= cfg.rope_freq_scale;
        }
        const float ang = static_cast<float>(pos) * freq;
        rc.cos_val[i] = std::cos(ang) * rope_scale;
        rc.sin_val[i] = std::sin(ang) * rope_scale;
    }
    return rc;
}

void GgufModel::apply_rope_cached(float* v, uint32_t n_heads, uint32_t head_dim, const RopeCache& rc) {
    const uint32_t half = head_dim / 2;
    if (rc.neox) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* hv = v + h * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float v0 = hv[i];
                const float v1 = hv[i + half];
                hv[i]        = v0 * rc.cos_val[i] - v1 * rc.sin_val[i];
                hv[i + half] = v0 * rc.sin_val[i] + v1 * rc.cos_val[i];
            }
        }
    } else {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* hv = v + h * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float v0 = hv[2 * i];
                const float v1 = hv[2 * i + 1];
                hv[2 * i]     = v0 * rc.cos_val[i] - v1 * rc.sin_val[i];
                hv[2 * i + 1] = v0 * rc.sin_val[i] + v1 * rc.cos_val[i];
            }
        }
    }
}

void GgufModel::apply_rope(float* v, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta, bool neox) {
    apply_rope_cached(v, n_heads, head_dim, make_rope_cache(head_dim, pos, theta, neox));
}

void GgufModel::forward_ffn_residual(uint32_t layer_idx, float* h_inout,
                                     float* scratch_norm, BlockQ8_0* scratch_q8,
                                     float* scratch_gate, float* scratch_up,
                                     BlockQ8_0* scratch_ffn_q8, float* scratch_proj,
                                     int num_threads) const {
    const auto& lw = layers_.at(layer_idx);
    const size_t D = cfg_.d_model;
    const size_t FFN = cfg_.ffn_dim;

    rms_norm(h_inout, *lw.ffn_norm, cfg_.rms_eps, D, scratch_norm);
    quantize_q8_0(scratch_norm, D, scratch_q8);
    matvec(*lw.w_gate, nullptr, scratch_norm, scratch_q8, scratch_gate, num_threads);
    matvec(*lw.w_up, nullptr, scratch_norm, scratch_q8, scratch_up, num_threads);
    if (cfg_.ffn_geglu) {
        for (size_t i = 0; i < FFN; ++i) {
            const float g = scratch_gate[i];
            const float t = 0.7978845608028654f * (g + 0.044715f * g * g * g);
            scratch_gate[i] = 0.5f * g * (1.0f + std::tanh(t)) * scratch_up[i];
        }
    } else {
        for (size_t i = 0; i < FFN; ++i) {
            const float g = scratch_gate[i];
            scratch_gate[i] = (g / (1.0f + std::exp(-g))) * scratch_up[i];
        }
    }
    quantize_q8_0(scratch_gate, FFN, scratch_ffn_q8);
    matvec(*lw.w_down, nullptr, scratch_gate, scratch_ffn_q8, scratch_proj, num_threads);
    if (lw.ffn_post_norm) {
        rms_norm(scratch_proj, *lw.ffn_post_norm, cfg_.rms_eps, D, scratch_proj);
    }
    for (size_t i = 0; i < D; ++i) h_inout[i] += scratch_proj[i];
}

void GgufModel::forward_moe_residual(uint32_t layer_idx, float* h_inout,
                                     float* scratch_norm, BlockQ8_0* scratch_q8,
                                     float* router_logits,
                                     float* scratch_gate, float* scratch_up,
                                     BlockQ8_0* scratch_ffn_q8,
                                     float* scratch_exp_out, float* scratch_proj,
                                     float* shexp_gate, float* shexp_up,
                                     BlockQ8_0* shexp_q8,
                                     int num_threads) const {
    const auto& lw = layers_.at(layer_idx);
    const size_t D = cfg_.d_model;
    const uint32_t E = cfg_.n_experts;
    const uint32_t K = cfg_.n_experts_used;
    const size_t EFF = cfg_.expert_ffn_dim;

    rms_norm(h_inout, *lw.ffn_norm, cfg_.rms_eps, D, scratch_norm);
    quantize_q8_0(scratch_norm, D, scratch_q8);
    matvec(*lw.ffn_gate_inp, lw.ffn_gate_inp_b, scratch_norm, scratch_q8, router_logits, num_threads);

    std::vector<float> probs(E, 0.0f);
    if (cfg_.expert_gating_func == 2) {
        for (uint32_t e = 0; e < E; ++e) {
            probs[e] = std::isfinite(router_logits[e])
                ? (1.0f / (1.0f + std::exp(-router_logits[e])))
                : 0.0f;
        }
    } else {
        float max_l = -std::numeric_limits<float>::infinity();
        for (uint32_t e = 0; e < E; ++e) {
            if (std::isfinite(router_logits[e])) {
                max_l = std::max(max_l, router_logits[e]);
            }
        }
        if (std::isfinite(max_l)) {
            float sum_e = 0.0f;
            for (uint32_t e = 0; e < E; ++e) {
                probs[e] = std::isfinite(router_logits[e]) ? std::exp(router_logits[e] - max_l) : 0.0f;
                sum_e += probs[e];
            }
            const float inv = (sum_e > 0.0f && std::isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
            for (uint32_t e = 0; e < E; ++e) probs[e] *= inv;
        }
    }

    std::vector<std::pair<float, uint32_t>> topk;
    topk.reserve(E);
    for (uint32_t e = 0; e < E; ++e) {
        const float p = std::isfinite(probs[e]) ? probs[e] : 0.0f;
        topk.emplace_back(p, e);
    }
    auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    const uint32_t k_eff = std::min(K, E);
    std::partial_sort(topk.begin(), topk.begin() + static_cast<std::ptrdiff_t>(k_eff), topk.end(), cmp);
    topk.resize(k_eff);

    if (cfg_.expert_weights_norm) {
        float sum_w = 0.0f;
        for (const auto& kw : topk) sum_w += kw.first;
        const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        for (auto& kw : topk) kw.first *= inv_w;
    }
    if (cfg_.expert_weights_scale != 1.0f) {
        for (auto& kw : topk) kw.first *= cfg_.expert_weights_scale;
    }

    std::memset(scratch_proj, 0, D * sizeof(float));
    auto activate_inplace = [&](float* g_buf, const float* u_buf, size_t n) {
        if (cfg_.ffn_geglu) {
            for (size_t i = 0; i < n; ++i) {
                const float g = g_buf[i];
                const float t = 0.7978845608028654f * (g + 0.044715f * g * g * g);
                g_buf[i] = 0.5f * g * (1.0f + std::tanh(t)) * u_buf[i];
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                const float g = g_buf[i];
                g_buf[i] = (g / (1.0f + std::exp(-g))) * u_buf[i];
            }
        }
    };

    const bool stacked = (lw.ffn_gate_exps && lw.ffn_up_exps && lw.ffn_down_exps);
    const size_t g_rb = stacked ? ggml_row_bytes(lw.ffn_gate_exps->type, lw.ffn_gate_exps->ne0) : 0;
    const size_t u_rb = stacked ? ggml_row_bytes(lw.ffn_up_exps->type, lw.ffn_up_exps->ne0) : 0;
    const size_t d_rb = stacked ? ggml_row_bytes(lw.ffn_down_exps->type, lw.ffn_down_exps->ne0) : 0;

    for (const auto& [w_exp, exp_id] : topk) {
        const TensorView wg = stacked ? lw.ffn_gate_exps->slice_2d(exp_id, g_rb) : *lw.ffn_gate_split.at(exp_id);
        const TensorView wu = stacked ? lw.ffn_up_exps->slice_2d(exp_id, u_rb) : *lw.ffn_up_split.at(exp_id);
        const TensorView wd = stacked ? lw.ffn_down_exps->slice_2d(exp_id, d_rb) : *lw.ffn_down_split.at(exp_id);

        matvec(wg, nullptr, scratch_norm, scratch_q8, scratch_gate, num_threads);
        matvec(wu, nullptr, scratch_norm, scratch_q8, scratch_up, num_threads);
        activate_inplace(scratch_gate, scratch_up, EFF);
        quantize_q8_0(scratch_gate, EFF, scratch_ffn_q8);
        matvec(wd, nullptr, scratch_gate, scratch_ffn_q8, scratch_exp_out, num_threads);
        for (size_t i = 0; i < D; ++i) scratch_proj[i] += w_exp * scratch_exp_out[i];
    }

    if (lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp) {
        const size_t SFF = static_cast<size_t>(lw.ffn_gate_shexp->ne1);
        matvec(*lw.ffn_gate_shexp, nullptr, scratch_norm, scratch_q8, shexp_gate, num_threads);
        matvec(*lw.ffn_up_shexp, nullptr, scratch_norm, scratch_q8, shexp_up, num_threads);
        activate_inplace(shexp_gate, shexp_up, SFF);
        quantize_q8_0(shexp_gate, SFF, shexp_q8);
        matvec(*lw.ffn_down_shexp, nullptr, shexp_gate, shexp_q8, scratch_exp_out, num_threads);
        float alpha = 1.0f;
        if (lw.ffn_gate_inp_shexp) {
            float dot = 0.0f;
            matvec(*lw.ffn_gate_inp_shexp, nullptr, scratch_norm, scratch_q8, &dot, 1);
            alpha = 1.0f / (1.0f + std::exp(-dot));
        }
        for (size_t i = 0; i < D; ++i) scratch_proj[i] += alpha * scratch_exp_out[i];
    }

    if (lw.ffn_post_norm) {
        rms_norm(scratch_proj, *lw.ffn_post_norm, cfg_.rms_eps, D, scratch_proj);
    }
    for (size_t i = 0; i < D; ++i) h_inout[i] += scratch_proj[i];
}

} // namespace offram
