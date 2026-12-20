#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_llm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unistd.h>

namespace offram {

namespace {

static NSString* const kMetalLlmSource = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint kWType [[function_constant(0)]];
constant uint kUpType [[function_constant(1)]];

inline float read_f16_val(ushort h) {
    return float(as_type<half>(h));
}

inline float read_half(device const uchar* p) {
    ushort h = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(h));
}

inline float read_f32(device const uchar* p) {
    uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    return as_type<float>(u);
}

inline void get_scale_min_k4(uint j, device const uchar* q, thread uint& d, thread uint& m) {
    if (j < 4u) {
        d = q[j] & 63u;
        m = q[j + 4u] & 63u;
    } else {
        d = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

constant int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline int get_q3_k_scale(device const uchar* sc, uint is) {
    uint k = is & 3u;
    uint g = is >> 2;
    uchar lo = ((g & 1u) == 0u) ? sc[k] : sc[4u + k];
    uint low4 = (g < 2u) ? (lo & 0xFu) : (lo >> 4);
    uint hi2 = (sc[8u + k] >> (g * 2u)) & 3u;
    return int(low4 | (hi2 << 4)) - 32;
}

inline float dequant_elem(device const uchar* base, uint w_type, uint idx) {
    if (w_type == 0u) {
        return read_f32(base + ulong(idx) * 4ul);
    } else if (w_type == 1u) {
        return read_half(base + ulong(idx) * 2ul);
    } else if (w_type == 2u) {
        uint blk = idx >> 5;
        uint j = idx & 31u;
        device const uchar* bp = base + ulong(blk) * 18ul;
        float d = read_half(bp);
        uchar q = bp[2u + (j & 15u)];
        int qi = (j < 16u) ? (int(q & 0xFu) - 8) : (int(q >> 4) - 8);
        return float(qi) * d;
    } else if (w_type == 8u) {
        uint blk = idx >> 5;
        uint j = idx & 31u;
        device const uchar* bp = base + ulong(blk) * 34ul;
        float d = read_half(bp);
        return float(as_type<int8_t>(bp[2u + j])) * d;
    } else if (w_type == 12u) {
        uint blk = idx >> 8;
        uint rem = idx & 255u;
        device const uchar* bp = base + ulong(blk) * 144ul;
        float d = read_half(bp);
        float dmin = read_half(bp + 2u);
        uint il = rem >> 6;
        uint sub = (rem >> 5) & 1u;
        uint l = rem & 31u;
        uint sc = 0u, m = 0u;
        get_scale_min_k4(il * 2u + sub, bp + 4u, sc, m);
        uchar q = bp[16u + il * 32u + l];
        uint nib = (sub == 0u) ? (q & 0xFu) : (q >> 4);
        return d * float(sc) * float(nib) - dmin * float(m);
    } else if (w_type == 14u) {
        uint blk = idx >> 8;
        uint rem = idx & 255u;
        device const uchar* bp = base + ulong(blk) * 210ul;
        uint n = rem >> 7;
        uint r128 = rem & 127u;
        uint grp = r128 >> 5;
        uint l = r128 & 31u;
        uint is = l >> 4;
        device const uchar* ql = bp + n * 64u;
        device const uchar* qh = bp + 128u + n * 32u;
        device const int8_t* sc = reinterpret_cast<device const int8_t*>(bp + 192u + n * 8u);
        int q = 0;
        int8_t s = 0;
        if (grp == 0u) {
            q = int((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            s = sc[is + 0u];
        } else if (grp == 1u) {
            q = int((ql[32u + l] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            s = sc[is + 2u];
        } else if (grp == 2u) {
            q = int((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            s = sc[is + 4u];
        } else {
            q = int((ql[32u + l] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            s = sc[is + 6u];
        }
        float d = read_half(bp + 208u);
        return d * float(s) * float(q);
    } else if (w_type == 11u) {
        uint blk = idx >> 8;
        uint rem = idx & 255u;
        device const uchar* bp = base + ulong(blk) * 110ul;
        float d_all = read_half(bp + 108u);
        uint n = rem >> 7;
        uint r128 = rem & 127u;
        uint j = r128 >> 5;
        uint r32 = r128 & 31u;
        uint half16 = r32 >> 4;
        uint l = r32 & 15u;
        uint is = n * 8u + j * 2u + half16;
        int sc = get_q3_k_scale(bp + 96u, is);
        uint shift = j * 2u;
        uint m_mask = 1u << (n * 4u + j);
        uchar q = bp[32u + n * 32u + half16 * 16u + l];
        uchar hm = bp[half16 * 16u + l];
        int qv = int((q >> shift) & 3u) - ((hm & m_mask) ? 0 : 4);
        return d_all * float(sc) * float(qv);
    } else if (w_type == 13u) {
        uint blk = idx >> 8;
        uint rem = idx & 255u;
        device const uchar* bp = base + ulong(blk) * 176ul;
        float d = read_half(bp);
        float dmin = read_half(bp + 2u);
        uint il = rem >> 6;
        uint sub = (rem >> 5) & 1u;
        uint l = rem & 31u;
        uint sc = 0u, m = 0u;
        get_scale_min_k4(il * 2u + sub, bp + 4u, sc, m);
        uchar q = bp[48u + il * 32u + l];
        uchar qh = bp[16u + l];
        uint u_bit = 1u << (il * 2u + sub);
        uint qv = ((sub == 0u) ? (q & 0xFu) : (q >> 4)) + ((qh & u_bit) ? 16u : 0u);
        return d * float(sc) * float(qv) - dmin * float(m);
    } else if (w_type == 20u) {
        uint blk = idx >> 5;
        uint j = idx & 31u;
        device const uchar* bp = base + ulong(blk) * 18ul;
        float d = read_half(bp);
        uchar q = bp[2u + (j & 15u)];
        uint nib = (j < 16u) ? (q & 0xFu) : (q >> 4);
        return float(kvalues_iq4nl[nib]) * d;
    } else if (w_type == 23u) {
        uint blk = idx >> 8;
        uint rem = idx & 255u;
        device const uchar* bp = base + ulong(blk) * 136ul;
        float d = read_half(bp);
        ushort scales_h = ushort(bp[2u]) | (ushort(bp[3u]) << 8);
        uint ib = rem >> 5;
        uint j = rem & 31u;
        uint ls = ((bp[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu) | (((scales_h >> (2u * ib)) & 3u) << 4);
        float dl = d * float(int(ls) - 32);
        uchar q = bp[8u + ib * 16u + (j & 15u)];
        uint nib = (j < 16u) ? (q & 0xFu) : (q >> 4);
        return dl * float(kvalues_iq4nl[nib]);
    }
    return 0.0f;
}

struct RmsNormParams {
    uint n;
    float eps;
    uint w_type;
    ulong w_byte_offset;
    uint in_offset;
    uint out_offset;
};

kernel void rms_norm_kernel(
    device const float* x            [[buffer(0)]],
    device const uchar* weights      [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    constant RmsNormParams& p        [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]])
{
    device const float* x_tok = x + ulong(p.in_offset) + ulong(tg_id) * p.n;
    device float* y_tok = y + ulong(p.out_offset) + ulong(tg_id) * p.n;
    device const uchar* w_base = weights + p.w_byte_offset;

    float local_ss = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = x_tok[i];
        local_ss = fma(v, v, local_ss);
    }
    float sg_ss = simd_sum(local_ss);

    threadgroup float tg_sums[8];
    if (lane == 0u) {
        tg_sums[sg_id] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_inv;
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) {
            tg_inv = rsqrt(total / float(p.n) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = tg_inv;
    if (p.w_type == 0u) {
        for (uint i = tid; i < p.n; i += 256u) {
            y_tok[i] = x_tok[i] * inv * read_f32(w_base + ulong(i) * 4ul);
        }
    } else if (p.w_type == 1u) {
        for (uint i = tid; i < p.n; i += 256u) {
            y_tok[i] = x_tok[i] * inv * read_half(w_base + ulong(i) * 2ul);
        }
    } else {
        for (uint i = tid; i < p.n; i += 256u) {
            y_tok[i] = x_tok[i] * inv * dequant_elem(w_base, p.w_type, i);
        }
    }
}

struct FusedAddRmsParams {
    uint n;
    float eps;
    uint w_type;
    ulong w_byte_offset;
    uint x_offset;
    uint res_offset;
    uint out_offset;
};

kernel void fused_add_rms_norm_kernel(
    device float*       x            [[buffer(0)]],
    device const float* res          [[buffer(1)]],
    device const uchar* weights      [[buffer(2)]],
    device float*       y            [[buffer(3)]],
    constant FusedAddRmsParams& p    [[buffer(4)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]])
{
    device float* x_tok = x + ulong(p.x_offset) + ulong(tg_id) * p.n;
    device const float* r_tok = res + ulong(p.res_offset) + ulong(tg_id) * p.n;
    device float* y_tok = y + ulong(p.out_offset) + ulong(tg_id) * p.n;
    device const uchar* w_base = weights + p.w_byte_offset;

    float local_ss = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) {
        float v = x_tok[i] + r_tok[i];
        x_tok[i] = v;
        local_ss = fma(v, v, local_ss);
    }
    float sg_ss = simd_sum(local_ss);

    threadgroup float tg_sums[8];
    if (lane == 0u) {
        tg_sums[sg_id] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_inv;
    if (sg_id == 0u) {
        float v = (lane < 8u) ? tg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) {
            tg_inv = rsqrt(total / float(p.n) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = tg_inv;
    if (p.w_type == 0u) {
        for (uint i = tid; i < p.n; i += 256u) {
            y_tok[i] = x_tok[i] * inv * read_f32(w_base + ulong(i) * 4ul);
        }
    } else if (p.w_type == 1u) {
        for (uint i = tid; i < p.n; i += 256u) {
            y_tok[i] = x_tok[i] * inv * read_half(w_base + ulong(i) * 2ul);
        }
    } else {
        for (uint i = tid; i < p.n; i += 256u) {
            y_tok[i] = x_tok[i] * inv * dequant_elem(w_base, p.w_type, i);
        }
    }
}

struct MatParams {
    ulong w_byte_offset;
    ulong bias_byte_offset;
    uint w_type;
    uint rows;
    uint cols;
    uint row_bytes;
    uint has_bias;
    uint bias_type;
    uint batch_size;
    uint x_offset;
    uint y_offset;
};

// Multi-row vectorized GEMV: NR=4 output rows per simdgroup, 2 simdgroups per threadgroup (64 threads).
// Loads activation tile into registers once and reuses across all NR=4 rows.
kernel void gemv_kernel(
    device const uchar* weights      [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    device const uchar* bias_buf     [[buffer(3)]],
    constant MatParams& p            [[buffer(4)]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]])
{
    constexpr uint NR = 4u;
    uint row0 = (tg_id * 2u + sg_id) * NR;
    if (row0 >= p.rows) return;
    uint n_valid = min(NR, p.rows - row0);

    device const uchar* w_rows[NR];
    for (uint r = 0u; r < NR; ++r) {
        uint rr = (r < n_valid) ? (row0 + r) : row0;
        w_rows[r] = weights + p.w_byte_offset + ulong(rr) * ulong(p.row_bytes);
    }
    device const float* xv = x + ulong(p.x_offset);

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (kWType == 0u) {
        uint c_vec_end = p.cols & ~3u;
        for (uint c = lane * 4u; c < c_vec_end; c += 128u) {
            float4 xv4 = *(device const packed_float4*)(xv + c);
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    float4 wv4 = *(device const packed_float4*)(w_rows[r] + ulong(c) * 4ul);
                    acc[r] += dot(wv4, xv4);
                }
            }
        }
        for (uint c = c_vec_end + lane; c < p.cols; c += 32u) {
            float xval = xv[c];
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    acc[r] = fma(read_f32(w_rows[r] + ulong(c) * 4ul), xval, acc[r]);
                }
            }
        }
    } else if (kWType == 1u) {
        uint c_vec_end = p.cols & ~3u;
        for (uint c = lane * 4u; c < c_vec_end; c += 128u) {
            float4 xv4 = *(device const packed_float4*)(xv + c);
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const half* wh = reinterpret_cast<device const half*>(w_rows[r] + ulong(c) * 2ul);
                    float4 wv4 = float4(float(wh[0]), float(wh[1]), float(wh[2]), float(wh[3]));
                    acc[r] += dot(wv4, xv4);
                }
            }
        }
        for (uint c = c_vec_end + lane; c < p.cols; c += 32u) {
            float xval = xv[c];
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    acc[r] = fma(read_half(w_rows[r] + ulong(c) * 2ul), xval, acc[r]);
                }
            }
        }
    } else if (kWType == 2u) {
        // Q4_0: 2 threads per 32-weight block -> 16 blocks (512 weights) per simdgroup step, 16 weights/thread/iter.
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 1;
        uint half_blk = lane & 1u;
        uint q_off = 2u + half_blk * 8u;
        uint x_lo_off = half_blk * 8u;
        uint x_hi_off = x_lo_off + 16u;

        uint blk_base = 0u;
        for (; blk_base + 16u <= nb; blk_base += 16u) {
            uint blk = blk_base + blk_in_step;
            device const float* xp = xv + blk * 32u;
            float4 x_lo0 = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_lo1 = *(device const packed_float4*)(xp + x_lo_off + 4u);
            float4 x_hi0 = *(device const packed_float4*)(xp + x_hi_off);
            float4 x_hi1 = *(device const packed_float4*)(xp + x_hi_off + 4u);
            ulong b_off = ulong(blk) * 18ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)bp);
                    packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
                    packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
                    float4 w_lo0 = float4(int(q0.x & 0xFu) - 8, int(q0.y & 0xFu) - 8, int(q0.z & 0xFu) - 8, int(q0.w & 0xFu) - 8);
                    float4 w_lo1 = float4(int(q1.x & 0xFu) - 8, int(q1.y & 0xFu) - 8, int(q1.z & 0xFu) - 8, int(q1.w & 0xFu) - 8);
                    float4 w_hi0 = float4(int(q0.x >> 4) - 8, int(q0.y >> 4) - 8, int(q0.z >> 4) - 8, int(q0.w >> 4) - 8);
                    float4 w_hi1 = float4(int(q1.x >> 4) - 8, int(q1.y >> 4) - 8, int(q1.z >> 4) - 8, int(q1.w >> 4) - 8);
                    float s = dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1) + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1);
                    acc[r] = fma(d, s, acc[r]);
                }
            }
        }
        if (blk_base < nb) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                device const float* xp = xv + blk * 32u;
                float4 x_lo0 = *(device const packed_float4*)(xp + x_lo_off);
                float4 x_lo1 = *(device const packed_float4*)(xp + x_lo_off + 4u);
                float4 x_hi0 = *(device const packed_float4*)(xp + x_hi_off);
                float4 x_hi1 = *(device const packed_float4*)(xp + x_hi_off + 4u);
                ulong b_off = ulong(blk) * 18ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bp = w_rows[r] + b_off;
                        float d = read_f16_val(*(device const ushort*)bp);
                        packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
                        packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
                        float4 w_lo0 = float4(int(q0.x & 0xFu) - 8, int(q0.y & 0xFu) - 8, int(q0.z & 0xFu) - 8, int(q0.w & 0xFu) - 8);
                        float4 w_lo1 = float4(int(q1.x & 0xFu) - 8, int(q1.y & 0xFu) - 8, int(q1.z & 0xFu) - 8, int(q1.w & 0xFu) - 8);
                        float4 w_hi0 = float4(int(q0.x >> 4) - 8, int(q0.y >> 4) - 8, int(q0.z >> 4) - 8, int(q0.w >> 4) - 8);
                        float4 w_hi1 = float4(int(q1.x >> 4) - 8, int(q1.y >> 4) - 8, int(q1.z >> 4) - 8, int(q1.w >> 4) - 8);
                        float s = dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1) + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1);
                        acc[r] = fma(d, s, acc[r]);
                    }
                }
            }
        }
    } else if (kWType == 8u) {
        // Q8_0: 4 threads per 32-weight block -> 8 blocks (256 weights) per simdgroup step, char4 loads.
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 2;
        uint q_idx = lane & 3u;
        uint q_off = 2u + q_idx * 8u;
        uint x_off = q_idx * 8u;

        uint blk_base = 0u;
        for (; blk_base + 8u <= nb; blk_base += 8u) {
            uint blk = blk_base + blk_in_step;
            device const float* xp = xv + blk * 32u + x_off;
            float4 x0 = *(device const packed_float4*)(xp);
            float4 x1 = *(device const packed_float4*)(xp + 4u);
            ulong b_off = ulong(blk) * 34ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)bp);
                    packed_char4 c0 = *(device const packed_char4*)(bp + q_off);
                    packed_char4 c1 = *(device const packed_char4*)(bp + q_off + 4u);
                    float4 w0 = float4(c0.x, c0.y, c0.z, c0.w);
                    float4 w1 = float4(c1.x, c1.y, c1.z, c1.w);
                    acc[r] = fma(d, dot(w0, x0) + dot(w1, x1), acc[r]);
                }
            }
        }
        if (blk_base < nb) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                device const float* xp = xv + blk * 32u + x_off;
                float4 x0 = *(device const packed_float4*)(xp);
                float4 x1 = *(device const packed_float4*)(xp + 4u);
                ulong b_off = ulong(blk) * 34ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bp = w_rows[r] + b_off;
                        float d = read_f16_val(*(device const ushort*)bp);
                        packed_char4 c0 = *(device const packed_char4*)(bp + q_off);
                        packed_char4 c1 = *(device const packed_char4*)(bp + q_off + 4u);
                        float4 w0 = float4(c0.x, c0.y, c0.z, c0.w);
                        float4 w1 = float4(c1.x, c1.y, c1.z, c1.w);
                        acc[r] = fma(d, dot(w0, x0) + dot(w1, x1), acc[r]);
                    }
                }
            }
        }
    } else if (kWType == 12u) {
        // Q4_K: 32 threads process 1 256-weight block per step (coalesced 32-bit qs loads).
        uint nb = p.cols >> 8;
        uint il = lane >> 3;
        uint q_grp = lane & 7u;
        uint qs_off = 16u + il * 32u + q_grp * 4u;
        uint x_lo_off = il * 64u + q_grp * 4u;
        uint x_hi_off = x_lo_off + 32u;

        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            float sum_x_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float sum_x_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            ulong b_off = ulong(blk) * 144ul;

            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp));
                    float dmin = read_f16_val(*(device const ushort*)(bp + 2u));
                    uint sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
                    get_scale_min_k4(il * 2u + 0u, bp + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bp + 4u, sc2, m2);
                    packed_uchar4 q = *(device const packed_uchar4*)(bp + qs_off);
                    float4 ql = float4(q.x & 0xFu, q.y & 0xFu, q.z & 0xFu, q.w & 0xFu);
                    float4 qh = float4(q.x >> 4, q.y >> 4, q.z >> 4, q.w >> 4);
                    acc[r] = fma(d * float(sc1), dot(ql, x_lo), acc[r]);
                    acc[r] = fma(-dmin * float(m1), sum_x_lo, acc[r]);
                    acc[r] = fma(d * float(sc2), dot(qh, x_hi), acc[r]);
                    acc[r] = fma(-dmin * float(m2), sum_x_hi, acc[r]);
                }
            }
        }
    } else if (kWType == 14u) {
        // Q6_K: 32 threads process 1 256-weight block per step (coalesced 32-bit ql/qh loads).
        uint nb = p.cols >> 8;
        uint n = lane >> 4;
        uint grp_pair = (lane >> 3) & 1u;
        uint l_chunk = (lane & 7u) * 4u;
        uint is = l_chunk >> 4;
        uint ql_off = n * 64u + grp_pair * 32u + l_chunk;
        uint qh_off = 128u + n * 32u + l_chunk;
        uint sc_lo_off = 192u + n * 8u + grp_pair * 2u + is;
        uint sc_hi_off = sc_lo_off + 4u;
        uint sh_lo = grp_pair * 2u;
        uint sh_hi = sh_lo + 4u;
        uint x_lo_off = n * 128u + grp_pair * 32u + l_chunk;
        uint x_hi_off = x_lo_off + 64u;

        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            ulong b_off = ulong(blk) * 210ul;

            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp + 208u));
                    packed_uchar4 qlv = *(device const packed_uchar4*)(bp + ql_off);
                    packed_uchar4 qhv = *(device const packed_uchar4*)(bp + qh_off);
                    int sc_lo = int(*(device const int8_t*)(bp + sc_lo_off));
                    int sc_hi = int(*(device const int8_t*)(bp + sc_hi_off));
                    float4 q_lo = float4(
                        int((qlv.x & 0xFu) | (((qhv.x >> sh_lo) & 3u) << 4)) - 32,
                        int((qlv.y & 0xFu) | (((qhv.y >> sh_lo) & 3u) << 4)) - 32,
                        int((qlv.z & 0xFu) | (((qhv.z >> sh_lo) & 3u) << 4)) - 32,
                        int((qlv.w & 0xFu) | (((qhv.w >> sh_lo) & 3u) << 4)) - 32);
                    float4 q_hi = float4(
                        int((qlv.x >> 4) | (((qhv.x >> sh_hi) & 3u) << 4)) - 32,
                        int((qlv.y >> 4) | (((qhv.y >> sh_hi) & 3u) << 4)) - 32,
                        int((qlv.z >> 4) | (((qhv.z >> sh_hi) & 3u) << 4)) - 32,
                        int((qlv.w >> 4) | (((qhv.w >> sh_hi) & 3u) << 4)) - 32);
                    acc[r] = fma(d * float(sc_lo), dot(q_lo, x_lo), acc[r]);
                    acc[r] = fma(d * float(sc_hi), dot(q_hi, x_hi), acc[r]);
                }
            }
        }
    } else if (kWType == 11u) {
        uint nb = p.cols >> 8;
        uint is = lane >> 1;
        uint l0 = (lane & 1u) * 8u;
        uint n = is >> 3;
        uint j = (is >> 1) & 3u;
        uint half16 = is & 1u;
        uint shift = j * 2u;
        uint m_mask = 1u << (n * 4u + j);
        uint q_off = 32u + n * 32u + half16 * 16u + l0;
        uint hm_off = half16 * 16u + l0;
        uint x_off = is * 16u + l0;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u + x_off;
            float4 x0 = *(device const packed_float4*)(xp);
            float4 x1 = *(device const packed_float4*)(xp + 4u);
            ulong b_off = ulong(blk) * 110ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d_all = read_f16_val(*(device const ushort*)(bp + 108u));
                    float dl = d_all * float(get_q3_k_scale(bp + 96u, is));
                    packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
                    packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
                    packed_uchar4 hm0 = *(device const packed_uchar4*)(bp + hm_off);
                    packed_uchar4 hm1 = *(device const packed_uchar4*)(bp + hm_off + 4u);
                    float4 w0 = float4(
                        int((q0.x >> shift) & 3u) - ((hm0.x & m_mask) ? 0 : 4),
                        int((q0.y >> shift) & 3u) - ((hm0.y & m_mask) ? 0 : 4),
                        int((q0.z >> shift) & 3u) - ((hm0.z & m_mask) ? 0 : 4),
                        int((q0.w >> shift) & 3u) - ((hm0.w & m_mask) ? 0 : 4));
                    float4 w1 = float4(
                        int((q1.x >> shift) & 3u) - ((hm1.x & m_mask) ? 0 : 4),
                        int((q1.y >> shift) & 3u) - ((hm1.y & m_mask) ? 0 : 4),
                        int((q1.z >> shift) & 3u) - ((hm1.z & m_mask) ? 0 : 4),
                        int((q1.w >> shift) & 3u) - ((hm1.w & m_mask) ? 0 : 4));
                    acc[r] = fma(dl, dot(w0, x0) + dot(w1, x1), acc[r]);
                }
            }
        }
    } else if (kWType == 13u) {
        uint nb = p.cols >> 8;
        uint il = lane >> 3;
        uint q_grp = lane & 7u;
        uint u1 = 1u << (il * 2u);
        uint u2 = u1 << 1;
        uint qs_off = 48u + il * 32u + q_grp * 4u;
        uint qh_off = 16u + q_grp * 4u;
        uint x_lo_off = il * 64u + q_grp * 4u;
        uint x_hi_off = x_lo_off + 32u;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            float sum_x_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float sum_x_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            ulong b_off = ulong(blk) * 176ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp));
                    float dmin = read_f16_val(*(device const ushort*)(bp + 2u));
                    uint sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
                    get_scale_min_k4(il * 2u + 0u, bp + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bp + 4u, sc2, m2);
                    packed_uchar4 q = *(device const packed_uchar4*)(bp + qs_off);
                    packed_uchar4 qh = *(device const packed_uchar4*)(bp + qh_off);
                    float4 ql = float4((q.x & 0xFu) + ((qh.x & u1) ? 16u : 0u),
                                       (q.y & 0xFu) + ((qh.y & u1) ? 16u : 0u),
                                       (q.z & 0xFu) + ((qh.z & u1) ? 16u : 0u),
                                       (q.w & 0xFu) + ((qh.w & u1) ? 16u : 0u));
                    float4 qhi = float4((q.x >> 4) + ((qh.x & u2) ? 16u : 0u),
                                        (q.y >> 4) + ((qh.y & u2) ? 16u : 0u),
                                        (q.z >> 4) + ((qh.z & u2) ? 16u : 0u),
                                        (q.w >> 4) + ((qh.w & u2) ? 16u : 0u));
                    acc[r] = fma(d * float(sc1), dot(ql, x_lo), acc[r]);
                    acc[r] = fma(-dmin * float(m1), sum_x_lo, acc[r]);
                    acc[r] = fma(d * float(sc2), dot(qhi, x_hi), acc[r]);
                    acc[r] = fma(-dmin * float(m2), sum_x_hi, acc[r]);
                }
            }
        }
    } else if (kWType == 20u) {
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 1;
        uint half_blk = lane & 1u;
        uint q_off = 2u + half_blk * 8u;
        uint x_lo_off = half_blk * 8u;
        uint x_hi_off = x_lo_off + 16u;
        for (uint blk_base = 0u; blk_base < nb; blk_base += 16u) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                device const float* xp = xv + blk * 32u;
                float4 x_lo0 = *(device const packed_float4*)(xp + x_lo_off);
                float4 x_lo1 = *(device const packed_float4*)(xp + x_lo_off + 4u);
                float4 x_hi0 = *(device const packed_float4*)(xp + x_hi_off);
                float4 x_hi1 = *(device const packed_float4*)(xp + x_hi_off + 4u);
                ulong b_off = ulong(blk) * 18ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bp = w_rows[r] + b_off;
                        float d = read_f16_val(*(device const ushort*)bp);
                        packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
                        packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
                        float4 w_lo0 = float4(kvalues_iq4nl[q0.x & 0xFu], kvalues_iq4nl[q0.y & 0xFu], kvalues_iq4nl[q0.z & 0xFu], kvalues_iq4nl[q0.w & 0xFu]);
                        float4 w_lo1 = float4(kvalues_iq4nl[q1.x & 0xFu], kvalues_iq4nl[q1.y & 0xFu], kvalues_iq4nl[q1.z & 0xFu], kvalues_iq4nl[q1.w & 0xFu]);
                        float4 w_hi0 = float4(kvalues_iq4nl[q0.x >> 4], kvalues_iq4nl[q0.y >> 4], kvalues_iq4nl[q0.z >> 4], kvalues_iq4nl[q0.w >> 4]);
                        float4 w_hi1 = float4(kvalues_iq4nl[q1.x >> 4], kvalues_iq4nl[q1.y >> 4], kvalues_iq4nl[q1.z >> 4], kvalues_iq4nl[q1.w >> 4]);
                        float s = dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1) + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1);
                        acc[r] = fma(d, s, acc[r]);
                    }
                }
            }
        }
    } else if (kWType == 23u) {
        uint nb = p.cols >> 8;
        uint ib = lane >> 2;
        uint q_idx = lane & 3u;
        uint q_off = 8u + ib * 16u + q_idx * 4u;
        uint x_lo_off = ib * 32u + q_idx * 4u;
        uint x_hi_off = x_lo_off + 16u;
        uint sc_l_off = 4u + (ib >> 1);
        uint sc_l_sh = 4u * (ib & 1u);
        uint sc_h_sh = 2u * ib;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            ulong b_off = ulong(blk) * 136ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp));
                    ushort scales_h = *(device const ushort*)(bp + 2u);
                    uint ls = ((bp[sc_l_off] >> sc_l_sh) & 0xFu) | (((scales_h >> sc_h_sh) & 3u) << 4);
                    float dl = d * float(int(ls) - 32);
                    packed_uchar4 q = *(device const packed_uchar4*)(bp + q_off);
                    float4 w_lo = float4(kvalues_iq4nl[q.x & 0xFu], kvalues_iq4nl[q.y & 0xFu], kvalues_iq4nl[q.z & 0xFu], kvalues_iq4nl[q.w & 0xFu]);
                    float4 w_hi = float4(kvalues_iq4nl[q.x >> 4], kvalues_iq4nl[q.y >> 4], kvalues_iq4nl[q.z >> 4], kvalues_iq4nl[q.w >> 4]);
                    acc[r] = fma(dl, dot(w_lo, x_lo) + dot(w_hi, x_hi), acc[r]);
                }
            }
        }
    }

    for (uint r = 0u; r < NR; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u && r < n_valid) {
            uint row = row0 + r;
            if (p.has_bias != 0u) {
                device const uchar* bp = bias_buf + p.bias_byte_offset;
                sum += (p.bias_type == 0u) ? read_f32(bp + ulong(row) * 4ul)
                                           : read_half(bp + ulong(row) * 2ul);
            }
            y[ulong(p.y_offset) + ulong(row)] = sum;
        }
    }
}

// Multi-row vectorized small-batch GEMV (B = 2..7): NR=4 rows per simdgroup, 2 simdgroups per TG.
// Reads each weight block once across all B tokens.
kernel void gemv_small_batch_kernel(
    device const uchar* weights      [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    device const uchar* bias_buf     [[buffer(3)]],
    constant MatParams& p            [[buffer(4)]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]])
{
    constexpr uint NR = 4u;
    constexpr uint MAX_B = 7u;
    uint row0 = (tg_id * 2u + sg_id) * NR;
    if (row0 >= p.rows) return;
    uint n_valid = min(NR, p.rows - row0);
    uint B = min(p.batch_size, MAX_B);

    device const uchar* w_rows[NR];
    for (uint r = 0u; r < NR; ++r) {
        uint rr = (r < n_valid) ? (row0 + r) : row0;
        w_rows[r] = weights + p.w_byte_offset + ulong(rr) * ulong(p.row_bytes);
    }
    device const float* x_base = x + ulong(p.x_offset);

    float acc[NR][MAX_B];
    for (uint r = 0u; r < NR; ++r) {
        for (uint k = 0u; k < MAX_B; ++k) acc[r][k] = 0.0f;
    }

    if (kWType == 0u) {
        uint c_vec_end = p.cols & ~3u;
        for (uint c = lane * 4u; c < c_vec_end; c += 128u) {
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    float4 wv4 = *(device const packed_float4*)(w_rows[r] + ulong(c) * 4ul);
                    for (uint k = 0u; k < B; ++k) {
                        float4 xv4 = *(device const packed_float4*)(x_base + ulong(k) * p.cols + c);
                        acc[r][k] += dot(wv4, xv4);
                    }
                }
            }
        }
        for (uint c = c_vec_end + lane; c < p.cols; c += 32u) {
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    float wv = read_f32(w_rows[r] + ulong(c) * 4ul);
                    for (uint k = 0u; k < B; ++k) {
                        acc[r][k] = fma(wv, x_base[ulong(k) * p.cols + c], acc[r][k]);
                    }
                }
            }
        }
    } else if (kWType == 1u) {
        uint c_vec_end = p.cols & ~3u;
        for (uint c = lane * 4u; c < c_vec_end; c += 128u) {
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const half* wh = reinterpret_cast<device const half*>(w_rows[r] + ulong(c) * 2ul);
                    float4 wv4 = float4(float(wh[0]), float(wh[1]), float(wh[2]), float(wh[3]));
                    for (uint k = 0u; k < B; ++k) {
                        float4 xv4 = *(device const packed_float4*)(x_base + ulong(k) * p.cols + c);
                        acc[r][k] += dot(wv4, xv4);
                    }
                }
            }
        }
        for (uint c = c_vec_end + lane; c < p.cols; c += 32u) {
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    float wv = read_half(w_rows[r] + ulong(c) * 2ul);
                    for (uint k = 0u; k < B; ++k) {
                        acc[r][k] = fma(wv, x_base[ulong(k) * p.cols + c], acc[r][k]);
                    }
                }
            }
        }
    } else if (kWType == 2u) {
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 1;
        uint half_blk = lane & 1u;
        uint q_off = 2u + half_blk * 8u;
        uint x_lo_off = half_blk * 8u;
        uint x_hi_off = x_lo_off + 16u;
        for (uint blk_base = 0u; blk_base < nb; blk_base += 16u) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                ulong b_off = ulong(blk) * 18ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bp = w_rows[r] + b_off;
                        float d = read_f16_val(*(device const ushort*)bp);
                        packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
                        packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
                        float4 w_lo0 = float4(int(q0.x & 0xFu) - 8, int(q0.y & 0xFu) - 8, int(q0.z & 0xFu) - 8, int(q0.w & 0xFu) - 8) * d;
                        float4 w_lo1 = float4(int(q1.x & 0xFu) - 8, int(q1.y & 0xFu) - 8, int(q1.z & 0xFu) - 8, int(q1.w & 0xFu) - 8) * d;
                        float4 w_hi0 = float4(int(q0.x >> 4) - 8, int(q0.y >> 4) - 8, int(q0.z >> 4) - 8, int(q0.w >> 4) - 8) * d;
                        float4 w_hi1 = float4(int(q1.x >> 4) - 8, int(q1.y >> 4) - 8, int(q1.z >> 4) - 8, int(q1.w >> 4) - 8) * d;
                        for (uint k = 0u; k < B; ++k) {
                            device const float* xp = x_base + ulong(k) * p.cols + blk * 32u;
                            float4 x_lo0 = *(device const packed_float4*)(xp + x_lo_off);
                            float4 x_lo1 = *(device const packed_float4*)(xp + x_lo_off + 4u);
                            float4 x_hi0 = *(device const packed_float4*)(xp + x_hi_off);
                            float4 x_hi1 = *(device const packed_float4*)(xp + x_hi_off + 4u);
                            acc[r][k] += dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1) + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1);
                        }
                    }
                }
            }
        }
    } else if (kWType == 8u) {
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 2;
        uint q_idx = lane & 3u;
        uint q_off = 2u + q_idx * 8u;
        uint x_off = q_idx * 8u;
        for (uint blk_base = 0u; blk_base < nb; blk_base += 8u) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                ulong b_off = ulong(blk) * 34ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bp = w_rows[r] + b_off;
                        float d = read_f16_val(*(device const ushort*)bp);
                        packed_char4 c0 = *(device const packed_char4*)(bp + q_off);
                        packed_char4 c1 = *(device const packed_char4*)(bp + q_off + 4u);
                        float4 w0 = float4(c0.x, c0.y, c0.z, c0.w) * d;
                        float4 w1 = float4(c1.x, c1.y, c1.z, c1.w) * d;
                        for (uint k = 0u; k < B; ++k) {
                            device const float* xp = x_base + ulong(k) * p.cols + blk * 32u + x_off;
                            float4 x0 = *(device const packed_float4*)(xp);
                            float4 x1 = *(device const packed_float4*)(xp + 4u);
                            acc[r][k] += dot(w0, x0) + dot(w1, x1);
                        }
                    }
                }
            }
        }
    } else if (kWType == 12u) {
        uint nb = p.cols >> 8;
        uint il = lane >> 3;
        uint q_grp = lane & 7u;
        uint qs_off = 16u + il * 32u + q_grp * 4u;
        uint x_lo_off = il * 64u + q_grp * 4u;
        uint x_hi_off = x_lo_off + 32u;
        for (uint blk = 0u; blk < nb; ++blk) {
            ulong b_off = ulong(blk) * 144ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp));
                    float dmin = read_f16_val(*(device const ushort*)(bp + 2u));
                    uint sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
                    get_scale_min_k4(il * 2u + 0u, bp + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bp + 4u, sc2, m2);
                    float d1 = d * float(sc1), min1 = dmin * float(m1);
                    float d2 = d * float(sc2), min2 = dmin * float(m2);
                    packed_uchar4 q = *(device const packed_uchar4*)(bp + qs_off);
                    float4 w_lo = float4(q.x & 0xFu, q.y & 0xFu, q.z & 0xFu, q.w & 0xFu) * d1 - min1;
                    float4 w_hi = float4(q.x >> 4, q.y >> 4, q.z >> 4, q.w >> 4) * d2 - min2;
                    for (uint k = 0u; k < B; ++k) {
                        device const float* xp = x_base + ulong(k) * p.cols + blk * 256u;
                        float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
                        float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
                        acc[r][k] += dot(w_lo, x_lo) + dot(w_hi, x_hi);
                    }
                }
            }
        }
    } else if (kWType == 11u) {
        uint nb = p.cols >> 8;
        uint is = lane >> 1;
        uint l0 = (lane & 1u) * 8u;
        uint n = is >> 3;
        uint j = (is >> 1) & 3u;
        uint half16 = is & 1u;
        uint shift = j * 2u;
        uint m_mask = 1u << (n * 4u + j);
        uint q_off = 32u + n * 32u + half16 * 16u + l0;
        uint hm_off = half16 * 16u + l0;
        uint x_off = is * 16u + l0;
        for (uint blk = 0u; blk < nb; ++blk) {
            ulong b_off = ulong(blk) * 110ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d_all = read_f16_val(*(device const ushort*)(bp + 108u));
                    float dl = d_all * float(get_q3_k_scale(bp + 96u, is));
                    packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
                    packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
                    packed_uchar4 hm0 = *(device const packed_uchar4*)(bp + hm_off);
                    packed_uchar4 hm1 = *(device const packed_uchar4*)(bp + hm_off + 4u);
                    float4 w0 = float4(
                        int((q0.x >> shift) & 3u) - ((hm0.x & m_mask) ? 0 : 4),
                        int((q0.y >> shift) & 3u) - ((hm0.y & m_mask) ? 0 : 4),
                        int((q0.z >> shift) & 3u) - ((hm0.z & m_mask) ? 0 : 4),
                        int((q0.w >> shift) & 3u) - ((hm0.w & m_mask) ? 0 : 4)) * dl;
                    float4 w1 = float4(
                        int((q1.x >> shift) & 3u) - ((hm1.x & m_mask) ? 0 : 4),
                        int((q1.y >> shift) & 3u) - ((hm1.y & m_mask) ? 0 : 4),
                        int((q1.z >> shift) & 3u) - ((hm1.z & m_mask) ? 0 : 4),
                        int((q1.w >> shift) & 3u) - ((hm1.w & m_mask) ? 0 : 4)) * dl;
                    for (uint k = 0u; k < B; ++k) {
                        device const float* xp = x_base + ulong(k) * p.cols + blk * 256u + x_off;
                        float4 x0 = *(device const packed_float4*)(xp);
                        float4 x1 = *(device const packed_float4*)(xp + 4u);
                        acc[r][k] += dot(w0, x0) + dot(w1, x1);
                    }
                }
            }
        }
    } else if (kWType == 13u) {
        uint nb = p.cols >> 8;
        uint il = lane >> 3;
        uint q_grp = lane & 7u;
        uint u1 = 1u << (il * 2u);
        uint u2 = u1 << 1;
        uint qs_off = 48u + il * 32u + q_grp * 4u;
        uint qh_off = 16u + q_grp * 4u;
        uint x_lo_off = il * 64u + q_grp * 4u;
        uint x_hi_off = x_lo_off + 32u;
        for (uint blk = 0u; blk < nb; ++blk) {
            ulong b_off = ulong(blk) * 176ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp));
                    float dmin = read_f16_val(*(device const ushort*)(bp + 2u));
                    uint sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
                    get_scale_min_k4(il * 2u + 0u, bp + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bp + 4u, sc2, m2);
                    float d1 = d * float(sc1), min1 = dmin * float(m1);
                    float d2 = d * float(sc2), min2 = dmin * float(m2);
                    packed_uchar4 q = *(device const packed_uchar4*)(bp + qs_off);
                    packed_uchar4 qh = *(device const packed_uchar4*)(bp + qh_off);
                    float4 w_lo = float4((q.x & 0xFu) + ((qh.x & u1) ? 16u : 0u),
                                         (q.y & 0xFu) + ((qh.y & u1) ? 16u : 0u),
                                         (q.z & 0xFu) + ((qh.z & u1) ? 16u : 0u),
                                         (q.w & 0xFu) + ((qh.w & u1) ? 16u : 0u)) * d1 - min1;
                    float4 w_hi = float4((q.x >> 4) + ((qh.x & u2) ? 16u : 0u),
                                         (q.y >> 4) + ((qh.y & u2) ? 16u : 0u),
                                         (q.z >> 4) + ((qh.z & u2) ? 16u : 0u),
                                         (q.w >> 4) + ((qh.w & u2) ? 16u : 0u)) * d2 - min2;
                    for (uint k = 0u; k < B; ++k) {
                        device const float* xp = x_base + ulong(k) * p.cols + blk * 256u;
                        float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
                        float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
                        acc[r][k] += dot(w_lo, x_lo) + dot(w_hi, x_hi);
                    }
                }
            }
        }
    } else if (kWType == 20u) {
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 1;
        uint half_blk = lane & 1u;
        uint q_off = 2u + half_blk * 8u;
        uint x_lo_off = half_blk * 8u;
        uint x_hi_off = x_lo_off + 16u;
        for (uint blk_base = 0u; blk_base < nb; blk_base += 16u) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                ulong b_off = ulong(blk) * 18ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bp = w_rows[r] + b_off;
                        float d = read_f16_val(*(device const ushort*)bp);
                        packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
                        packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
                        float4 w_lo0 = float4(kvalues_iq4nl[q0.x & 0xFu], kvalues_iq4nl[q0.y & 0xFu], kvalues_iq4nl[q0.z & 0xFu], kvalues_iq4nl[q0.w & 0xFu]) * d;
                        float4 w_lo1 = float4(kvalues_iq4nl[q1.x & 0xFu], kvalues_iq4nl[q1.y & 0xFu], kvalues_iq4nl[q1.z & 0xFu], kvalues_iq4nl[q1.w & 0xFu]) * d;
                        float4 w_hi0 = float4(kvalues_iq4nl[q0.x >> 4], kvalues_iq4nl[q0.y >> 4], kvalues_iq4nl[q0.z >> 4], kvalues_iq4nl[q0.w >> 4]) * d;
                        float4 w_hi1 = float4(kvalues_iq4nl[q1.x >> 4], kvalues_iq4nl[q1.y >> 4], kvalues_iq4nl[q1.z >> 4], kvalues_iq4nl[q1.w >> 4]) * d;
                        for (uint k = 0u; k < B; ++k) {
                            device const float* xp = x_base + ulong(k) * p.cols + blk * 32u;
                            float4 x_lo0 = *(device const packed_float4*)(xp + x_lo_off);
                            float4 x_lo1 = *(device const packed_float4*)(xp + x_lo_off + 4u);
                            float4 x_hi0 = *(device const packed_float4*)(xp + x_hi_off);
                            float4 x_hi1 = *(device const packed_float4*)(xp + x_hi_off + 4u);
                            acc[r][k] += dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1) + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1);
                        }
                    }
                }
            }
        }
    } else if (kWType == 23u) {
        uint nb = p.cols >> 8;
        uint ib = lane >> 2;
        uint q_idx = lane & 3u;
        uint q_off = 8u + ib * 16u + q_idx * 4u;
        uint x_lo_off = ib * 32u + q_idx * 4u;
        uint x_hi_off = x_lo_off + 16u;
        uint sc_l_off = 4u + (ib >> 1);
        uint sc_l_sh = 4u * (ib & 1u);
        uint sc_h_sh = 2u * ib;
        for (uint blk = 0u; blk < nb; ++blk) {
            ulong b_off = ulong(blk) * 136ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp));
                    ushort scales_h = *(device const ushort*)(bp + 2u);
                    uint ls = ((bp[sc_l_off] >> sc_l_sh) & 0xFu) | (((scales_h >> sc_h_sh) & 3u) << 4);
                    float dl = d * float(int(ls) - 32);
                    packed_uchar4 q = *(device const packed_uchar4*)(bp + q_off);
                    float4 w_lo = float4(kvalues_iq4nl[q.x & 0xFu], kvalues_iq4nl[q.y & 0xFu], kvalues_iq4nl[q.z & 0xFu], kvalues_iq4nl[q.w & 0xFu]) * dl;
                    float4 w_hi = float4(kvalues_iq4nl[q.x >> 4], kvalues_iq4nl[q.y >> 4], kvalues_iq4nl[q.z >> 4], kvalues_iq4nl[q.w >> 4]) * dl;
                    for (uint k = 0u; k < B; ++k) {
                        device const float* xp = x_base + ulong(k) * p.cols + blk * 256u;
                        float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
                        float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
                        acc[r][k] += dot(w_lo, x_lo) + dot(w_hi, x_hi);
                    }
                }
            }
        }
    } else if (kWType == 14u) {
        uint nb = p.cols >> 8;
        uint n = lane >> 4;
        uint grp_pair = (lane >> 3) & 1u;
        uint l_chunk = (lane & 7u) * 4u;
        uint is = l_chunk >> 4;
        uint ql_off = n * 64u + grp_pair * 32u + l_chunk;
        uint qh_off = 128u + n * 32u + l_chunk;
        uint sc_lo_off = 192u + n * 8u + grp_pair * 2u + is;
        uint sc_hi_off = sc_lo_off + 4u;
        uint sh_lo = grp_pair * 2u;
        uint sh_hi = sh_lo + 4u;
        uint x_lo_off = n * 128u + grp_pair * 32u + l_chunk;
        uint x_hi_off = x_lo_off + 64u;
        for (uint blk = 0u; blk < nb; ++blk) {
            ulong b_off = ulong(blk) * 210ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bp = w_rows[r] + b_off;
                    float d = read_f16_val(*(device const ushort*)(bp + 208u));
                    packed_uchar4 qlv = *(device const packed_uchar4*)(bp + ql_off);
                    packed_uchar4 qhv = *(device const packed_uchar4*)(bp + qh_off);
                    float d_lo = d * float(*(device const int8_t*)(bp + sc_lo_off));
                    float d_hi = d * float(*(device const int8_t*)(bp + sc_hi_off));
                    float4 w_lo = float4(
                        int((qlv.x & 0xFu) | (((qhv.x >> sh_lo) & 3u) << 4)) - 32,
                        int((qlv.y & 0xFu) | (((qhv.y >> sh_lo) & 3u) << 4)) - 32,
                        int((qlv.z & 0xFu) | (((qhv.z >> sh_lo) & 3u) << 4)) - 32,
                        int((qlv.w & 0xFu) | (((qhv.w >> sh_lo) & 3u) << 4)) - 32) * d_lo;
                    float4 w_hi = float4(
                        int((qlv.x >> 4) | (((qhv.x >> sh_hi) & 3u) << 4)) - 32,
                        int((qlv.y >> 4) | (((qhv.y >> sh_hi) & 3u) << 4)) - 32,
                        int((qlv.z >> 4) | (((qhv.z >> sh_hi) & 3u) << 4)) - 32,
                        int((qlv.w >> 4) | (((qhv.w >> sh_hi) & 3u) << 4)) - 32) * d_hi;
                    for (uint k = 0u; k < B; ++k) {
                        device const float* xp = x_base + ulong(k) * p.cols + blk * 256u;
                        float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
                        float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
                        acc[r][k] += dot(w_lo, x_lo) + dot(w_hi, x_hi);
                    }
                }
            }
        }
    }

    for (uint r = 0u; r < NR; ++r) {
        if (r >= n_valid) continue;
        uint row = row0 + r;
        float bval = 0.0f;
        if (p.has_bias != 0u && lane == 0u) {
            device const uchar* bp = bias_buf + p.bias_byte_offset;
            bval = (p.bias_type == 0u) ? read_f32(bp + ulong(row) * 4ul)
                                       : read_half(bp + ulong(row) * 2ul);
        }
        for (uint k = 0u; k < B; ++k) {
            float sum = simd_sum(acc[r][k]);
            if (lane == 0u) {
                y[ulong(p.y_offset) + ulong(k) * ulong(p.rows) + ulong(row)] = sum + bval;
            }
        }
    }
}

// Shared tile dequantizer for GEMM (64 rows x 32 cols -> smem_w[k_loc * W_STRIDE + wr_loc])
inline void dequant_tile_to_smem(
    device const uchar* w_row,
    bool w_valid,
    uint w_type,
    uint cols,
    uint k_base,
    uint wr_loc,
    uint wt,
    uint W_STRIDE,
    threadgroup float* smem_w)
{
    if (!w_valid) {
        uint k0 = wt * 16u;
        for (uint j = 0u; j < 16u; ++j) {
            smem_w[(k0 + j) * W_STRIDE + wr_loc] = 0.0f;
        }
    } else if (w_type == 0u) {
        uint k0 = wt * 16u;
        uint kg0 = k_base + k0;
        if (kg0 + 16u <= cols) {
            for (uint c = 0u; c < 4u; ++c) {
                float4 wv = *(device const packed_float4*)(w_row + ulong(kg0 + c * 4u) * 4ul);
                uint kl = k0 + c * 4u;
                smem_w[(kl + 0u) * W_STRIDE + wr_loc] = wv.x;
                smem_w[(kl + 1u) * W_STRIDE + wr_loc] = wv.y;
                smem_w[(kl + 2u) * W_STRIDE + wr_loc] = wv.z;
                smem_w[(kl + 3u) * W_STRIDE + wr_loc] = wv.w;
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                uint kg = kg0 + j;
                smem_w[(k0 + j) * W_STRIDE + wr_loc] =
                    (kg < cols) ? read_f32(w_row + ulong(kg) * 4ul) : 0.0f;
            }
        }
    } else if (w_type == 1u) {
        uint k0 = wt * 16u;
        uint kg0 = k_base + k0;
        if (kg0 + 16u <= cols) {
            device const half* wh = reinterpret_cast<device const half*>(w_row + ulong(kg0) * 2ul);
            for (uint j = 0u; j < 16u; ++j) {
                smem_w[(k0 + j) * W_STRIDE + wr_loc] = float(wh[j]);
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                uint kg = kg0 + j;
                smem_w[(k0 + j) * W_STRIDE + wr_loc] =
                    (kg < cols) ? read_half(w_row + ulong(kg) * 2ul) : 0.0f;
            }
        }
    } else if (w_type == 2u) {
        uint blk = k_base >> 5;
        device const uchar* bp = w_row + ulong(blk) * 18ul;
        float d = read_f16_val(*(device const ushort*)bp);
        uint q_off = 2u + wt * 8u;
        packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
        packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
        uint k_lo = wt * 8u;
        uint k_hi = k_lo + 16u;
        smem_w[(k_lo + 0u) * W_STRIDE + wr_loc] = float(int(q0.x & 0xFu) - 8) * d;
        smem_w[(k_lo + 1u) * W_STRIDE + wr_loc] = float(int(q0.y & 0xFu) - 8) * d;
        smem_w[(k_lo + 2u) * W_STRIDE + wr_loc] = float(int(q0.z & 0xFu) - 8) * d;
        smem_w[(k_lo + 3u) * W_STRIDE + wr_loc] = float(int(q0.w & 0xFu) - 8) * d;
        smem_w[(k_lo + 4u) * W_STRIDE + wr_loc] = float(int(q1.x & 0xFu) - 8) * d;
        smem_w[(k_lo + 5u) * W_STRIDE + wr_loc] = float(int(q1.y & 0xFu) - 8) * d;
        smem_w[(k_lo + 6u) * W_STRIDE + wr_loc] = float(int(q1.z & 0xFu) - 8) * d;
        smem_w[(k_lo + 7u) * W_STRIDE + wr_loc] = float(int(q1.w & 0xFu) - 8) * d;
        smem_w[(k_hi + 0u) * W_STRIDE + wr_loc] = float(int(q0.x >> 4) - 8) * d;
        smem_w[(k_hi + 1u) * W_STRIDE + wr_loc] = float(int(q0.y >> 4) - 8) * d;
        smem_w[(k_hi + 2u) * W_STRIDE + wr_loc] = float(int(q0.z >> 4) - 8) * d;
        smem_w[(k_hi + 3u) * W_STRIDE + wr_loc] = float(int(q0.w >> 4) - 8) * d;
        smem_w[(k_hi + 4u) * W_STRIDE + wr_loc] = float(int(q1.x >> 4) - 8) * d;
        smem_w[(k_hi + 5u) * W_STRIDE + wr_loc] = float(int(q1.y >> 4) - 8) * d;
        smem_w[(k_hi + 6u) * W_STRIDE + wr_loc] = float(int(q1.z >> 4) - 8) * d;
        smem_w[(k_hi + 7u) * W_STRIDE + wr_loc] = float(int(q1.w >> 4) - 8) * d;
    } else if (w_type == 8u) {
        uint blk = k_base >> 5;
        device const uchar* bp = w_row + ulong(blk) * 34ul;
        float d = read_f16_val(*(device const ushort*)bp);
        uint k0 = wt * 16u;
        for (uint c = 0u; c < 4u; ++c) {
            packed_char4 cv = *(device const packed_char4*)(bp + 2u + k0 + c * 4u);
            uint kl = k0 + c * 4u;
            smem_w[(kl + 0u) * W_STRIDE + wr_loc] = float(cv.x) * d;
            smem_w[(kl + 1u) * W_STRIDE + wr_loc] = float(cv.y) * d;
            smem_w[(kl + 2u) * W_STRIDE + wr_loc] = float(cv.z) * d;
            smem_w[(kl + 3u) * W_STRIDE + wr_loc] = float(cv.w) * d;
        }
    } else if (w_type == 12u) {
        uint blk = k_base >> 8;
        uint rem = k_base & 255u;
        uint il = rem >> 6;
        uint sub = (rem >> 5) & 1u;
        device const uchar* bp = w_row + ulong(blk) * 144ul;
        float d = read_f16_val(*(device const ushort*)(bp));
        float dmin = read_f16_val(*(device const ushort*)(bp + 2u));
        uint sc = 0u, m = 0u;
        get_scale_min_k4(il * 2u + sub, bp + 4u, sc, m);
        float d_sc = d * float(sc);
        float dm = dmin * float(m);
        uint k0 = wt * 16u;
        for (uint c = 0u; c < 4u; ++c) {
            packed_uchar4 q = *(device const packed_uchar4*)(bp + 16u + il * 32u + k0 + c * 4u);
            uint4 nib = (sub == 0u) ? uint4(q.x & 0xFu, q.y & 0xFu, q.z & 0xFu, q.w & 0xFu)
                                    : uint4(q.x >> 4, q.y >> 4, q.z >> 4, q.w >> 4);
            uint kl = k0 + c * 4u;
            smem_w[(kl + 0u) * W_STRIDE + wr_loc] = d_sc * float(nib.x) - dm;
            smem_w[(kl + 1u) * W_STRIDE + wr_loc] = d_sc * float(nib.y) - dm;
            smem_w[(kl + 2u) * W_STRIDE + wr_loc] = d_sc * float(nib.z) - dm;
            smem_w[(kl + 3u) * W_STRIDE + wr_loc] = d_sc * float(nib.w) - dm;
        }
    } else if (w_type == 14u) {
        uint blk = k_base >> 8;
        uint rem = k_base & 255u;
        uint n = rem >> 7;
        uint grp = (rem >> 5) & 3u;
        device const uchar* bp = w_row + ulong(blk) * 210ul;
        float d = read_f16_val(*(device const ushort*)(bp + 208u));
        uint ql_off = n * 64u + (grp & 1u) * 32u;
        uint qh_off = 128u + n * 32u;
        uint qh_sh = grp * 2u;
        bool hi_nib = (grp >= 2u);
        float sc_val = float(*(device const int8_t*)(bp + 192u + n * 8u + grp * 2u + wt));
        float ds = d * sc_val;
        uint k0 = wt * 16u;
        for (uint c = 0u; c < 4u; ++c) {
            packed_uchar4 qlv = *(device const packed_uchar4*)(bp + ql_off + k0 + c * 4u);
            packed_uchar4 qhv = *(device const packed_uchar4*)(bp + qh_off + k0 + c * 4u);
            uint4 qn = hi_nib ? uint4(qlv.x >> 4, qlv.y >> 4, qlv.z >> 4, qlv.w >> 4)
                              : uint4(qlv.x & 0xFu, qlv.y & 0xFu, qlv.z & 0xFu, qlv.w & 0xFu);
            int4 q6 = int4(qn.x | (((qhv.x >> qh_sh) & 3u) << 4),
                           qn.y | (((qhv.y >> qh_sh) & 3u) << 4),
                           qn.z | (((qhv.z >> qh_sh) & 3u) << 4),
                           qn.w | (((qhv.w >> qh_sh) & 3u) << 4)) - 32;
            uint kl = k0 + c * 4u;
            smem_w[(kl + 0u) * W_STRIDE + wr_loc] = ds * float(q6.x);
            smem_w[(kl + 1u) * W_STRIDE + wr_loc] = ds * float(q6.y);
            smem_w[(kl + 2u) * W_STRIDE + wr_loc] = ds * float(q6.z);
            smem_w[(kl + 3u) * W_STRIDE + wr_loc] = ds * float(q6.w);
        }
    } else if (w_type == 11u) {
        uint blk = k_base >> 8;
        uint rem = k_base & 255u;
        uint n = rem >> 7;
        uint j = (rem >> 5) & 3u;
        uint is = n * 8u + j * 2u + wt;
        device const uchar* bp = w_row + ulong(blk) * 110ul;
        float d_all = read_f16_val(*(device const ushort*)(bp + 108u));
        float dl = d_all * float(get_q3_k_scale(bp + 96u, is));
        uint shift = j * 2u;
        uint m_mask = 1u << (n * 4u + j);
        uint q_off = 32u + n * 32u + wt * 16u;
        uint hm_off = wt * 16u;
        uint k0 = wt * 16u;
        for (uint c = 0u; c < 4u; ++c) {
            packed_uchar4 q = *(device const packed_uchar4*)(bp + q_off + c * 4u);
            packed_uchar4 hm = *(device const packed_uchar4*)(bp + hm_off + c * 4u);
            int4 qv = int4(
                int((q.x >> shift) & 3u) - ((hm.x & m_mask) ? 0 : 4),
                int((q.y >> shift) & 3u) - ((hm.y & m_mask) ? 0 : 4),
                int((q.z >> shift) & 3u) - ((hm.z & m_mask) ? 0 : 4),
                int((q.w >> shift) & 3u) - ((hm.w & m_mask) ? 0 : 4));
            uint kl = k0 + c * 4u;
            smem_w[(kl + 0u) * W_STRIDE + wr_loc] = dl * float(qv.x);
            smem_w[(kl + 1u) * W_STRIDE + wr_loc] = dl * float(qv.y);
            smem_w[(kl + 2u) * W_STRIDE + wr_loc] = dl * float(qv.z);
            smem_w[(kl + 3u) * W_STRIDE + wr_loc] = dl * float(qv.w);
        }
    } else if (w_type == 13u) {
        uint blk = k_base >> 8;
        uint rem = k_base & 255u;
        uint il = rem >> 6;
        uint sub = (rem >> 5) & 1u;
        uint u_bit = 1u << (il * 2u + sub);
        device const uchar* bp = w_row + ulong(blk) * 176ul;
        float d = read_f16_val(*(device const ushort*)(bp));
        float dmin = read_f16_val(*(device const ushort*)(bp + 2u));
        uint sc = 0u, m = 0u;
        get_scale_min_k4(il * 2u + sub, bp + 4u, sc, m);
        float d_sc = d * float(sc);
        float dm = dmin * float(m);
        uint k0 = wt * 16u;
        for (uint c = 0u; c < 4u; ++c) {
            packed_uchar4 q = *(device const packed_uchar4*)(bp + 48u + il * 32u + k0 + c * 4u);
            packed_uchar4 qh = *(device const packed_uchar4*)(bp + 16u + k0 + c * 4u);
            uint4 nib = (sub == 0u) ? uint4(q.x & 0xFu, q.y & 0xFu, q.z & 0xFu, q.w & 0xFu)
                                    : uint4(q.x >> 4, q.y >> 4, q.z >> 4, q.w >> 4);
            uint4 qv = uint4(nib.x + ((qh.x & u_bit) ? 16u : 0u),
                             nib.y + ((qh.y & u_bit) ? 16u : 0u),
                             nib.z + ((qh.z & u_bit) ? 16u : 0u),
                             nib.w + ((qh.w & u_bit) ? 16u : 0u));
            uint kl = k0 + c * 4u;
            smem_w[(kl + 0u) * W_STRIDE + wr_loc] = d_sc * float(qv.x) - dm;
            smem_w[(kl + 1u) * W_STRIDE + wr_loc] = d_sc * float(qv.y) - dm;
            smem_w[(kl + 2u) * W_STRIDE + wr_loc] = d_sc * float(qv.z) - dm;
            smem_w[(kl + 3u) * W_STRIDE + wr_loc] = d_sc * float(qv.w) - dm;
        }
    } else if (w_type == 20u) {
        uint blk = k_base >> 5;
        device const uchar* bp = w_row + ulong(blk) * 18ul;
        float d = read_f16_val(*(device const ushort*)bp);
        uint q_off = 2u + wt * 8u;
        packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
        packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
        uint k_lo = wt * 8u;
        uint k_hi = k_lo + 16u;
        smem_w[(k_lo + 0u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.x & 0xFu]) * d;
        smem_w[(k_lo + 1u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.y & 0xFu]) * d;
        smem_w[(k_lo + 2u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.z & 0xFu]) * d;
        smem_w[(k_lo + 3u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.w & 0xFu]) * d;
        smem_w[(k_lo + 4u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.x & 0xFu]) * d;
        smem_w[(k_lo + 5u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.y & 0xFu]) * d;
        smem_w[(k_lo + 6u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.z & 0xFu]) * d;
        smem_w[(k_lo + 7u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.w & 0xFu]) * d;
        smem_w[(k_hi + 0u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.x >> 4]) * d;
        smem_w[(k_hi + 1u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.y >> 4]) * d;
        smem_w[(k_hi + 2u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.z >> 4]) * d;
        smem_w[(k_hi + 3u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.w >> 4]) * d;
        smem_w[(k_hi + 4u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.x >> 4]) * d;
        smem_w[(k_hi + 5u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.y >> 4]) * d;
        smem_w[(k_hi + 6u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.z >> 4]) * d;
        smem_w[(k_hi + 7u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.w >> 4]) * d;
    } else if (w_type == 23u) {
        uint blk = k_base >> 8;
        uint rem = k_base & 255u;
        uint ib = rem >> 5;
        device const uchar* bp = w_row + ulong(blk) * 136ul;
        float d = read_f16_val(*(device const ushort*)(bp));
        ushort scales_h = *(device const ushort*)(bp + 2u);
        uint ls = ((bp[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu) | (((scales_h >> (2u * ib)) & 3u) << 4);
        float dl = d * float(int(ls) - 32);
        uint q_off = 8u + ib * 16u + wt * 8u;
        packed_uchar4 q0 = *(device const packed_uchar4*)(bp + q_off);
        packed_uchar4 q1 = *(device const packed_uchar4*)(bp + q_off + 4u);
        uint k_lo = wt * 8u;
        uint k_hi = k_lo + 16u;
        smem_w[(k_lo + 0u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.x & 0xFu]) * dl;
        smem_w[(k_lo + 1u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.y & 0xFu]) * dl;
        smem_w[(k_lo + 2u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.z & 0xFu]) * dl;
        smem_w[(k_lo + 3u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.w & 0xFu]) * dl;
        smem_w[(k_lo + 4u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.x & 0xFu]) * dl;
        smem_w[(k_lo + 5u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.y & 0xFu]) * dl;
        smem_w[(k_lo + 6u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.z & 0xFu]) * dl;
        smem_w[(k_lo + 7u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.w & 0xFu]) * dl;
        smem_w[(k_hi + 0u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.x >> 4]) * dl;
        smem_w[(k_hi + 1u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.y >> 4]) * dl;
        smem_w[(k_hi + 2u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.z >> 4]) * dl;
        smem_w[(k_hi + 3u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q0.w >> 4]) * dl;
        smem_w[(k_hi + 4u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.x >> 4]) * dl;
        smem_w[(k_hi + 5u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.y >> 4]) * dl;
        smem_w[(k_hi + 6u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.z >> 4]) * dl;
        smem_w[(k_hi + 7u) * W_STRIDE + wr_loc] = float(kvalues_iq4nl[q1.w >> 4]) * dl;
    }
}

// Tiled simdgroup_matrix GEMM for B >= 8 (also supports any B >= 1 when forced).
// Computes Y[B, rows] = X[B, cols] * W[rows, cols]^T + bias[rows].
// Tile: BM=32 (batch), BN=64 (rows), BK=32 (cols), 4 simdgroups (128 threads) per TG.
kernel void matbatch_kernel(
    device const uchar* weights      [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y            [[buffer(2)]],
    device const uchar* bias_buf     [[buffer(3)]],
    constant MatParams& p            [[buffer(4)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint X_STRIDE = 34u;
    constexpr uint W_STRIDE = 66u;

    uint r_base = tg_pos.x * BN;
    uint b_base = tg_pos.y * BM;
    if (r_base >= p.rows || b_base >= p.batch_size) return;

    threadgroup float smem_buf[BM * X_STRIDE + BK * W_STRIDE];
    threadgroup float* smem_x = smem_buf;
    threadgroup float* smem_w = smem_buf + BM * X_STRIDE;
    threadgroup float* smem_c = smem_buf;

    simdgroup_float8x8 acc[2][4];
    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint ri = 0u; ri < 4u; ++ri) {
            acc[bi][ri] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const float* x_base_ptr = x + ulong(p.x_offset);

    uint xb_loc = tid >> 2;
    uint xk_grp = (tid & 3u) * 8u;
    uint xb_glob = b_base + xb_loc;

    uint wr_loc = tid >> 1;
    uint wt = tid & 1u;
    uint wr_glob = r_base + wr_loc;
    bool w_valid = (wr_glob < p.rows);
    device const uchar* w_row = w_valid ? (weights + p.w_byte_offset + ulong(wr_glob) * ulong(p.row_bytes))
                                        : weights;

    uint sg_b = sg_id >> 1;
    uint sg_r = sg_id & 1u;

    for (uint k_base = 0u; k_base < p.cols; k_base += BK) {
        uint xk_glob = k_base + xk_grp;
        threadgroup float* dst_x = smem_x + xb_loc * X_STRIDE + xk_grp;
        if (xb_glob < p.batch_size && xk_glob + 8u <= p.cols) {
            device const float* xp = x_base_ptr + ulong(xb_glob) * ulong(p.cols) + xk_glob;
            float4 f0 = *(device const packed_float4*)(xp);
            float4 f1 = *(device const packed_float4*)(xp + 4u);
            dst_x[0] = f0.x; dst_x[1] = f0.y; dst_x[2] = f0.z; dst_x[3] = f0.w;
            dst_x[4] = f1.x; dst_x[5] = f1.y; dst_x[6] = f1.z; dst_x[7] = f1.w;
        } else if (xb_glob < p.batch_size) {
            device const float* xp = x_base_ptr + ulong(xb_glob) * ulong(p.cols);
            for (uint j = 0u; j < 8u; ++j) {
                uint kg = xk_glob + j;
                dst_x[j] = (kg < p.cols) ? xp[kg] : 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) dst_x[j] = 0.0f;
        }

        dequant_tile_to_smem(w_row, w_valid, kWType, p.cols, k_base, wr_loc, wt, W_STRIDE, smem_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_sub = 0u; k_sub < 4u; ++k_sub) {
            simdgroup_float8x8 a_frag[2];
            simdgroup_load(a_frag[0], smem_x + (sg_b * 16u + 0u) * X_STRIDE + k_sub * 8u, X_STRIDE);
            simdgroup_load(a_frag[1], smem_x + (sg_b * 16u + 8u) * X_STRIDE + k_sub * 8u, X_STRIDE);

            simdgroup_float8x8 b_frag[4];
            for (uint ri = 0u; ri < 4u; ++ri) {
                simdgroup_load(b_frag[ri], smem_w + (k_sub * 8u) * W_STRIDE + (sg_r * 32u + ri * 8u), W_STRIDE);
            }

            for (uint bi = 0u; bi < 2u; ++bi) {
                for (uint ri = 0u; ri < 4u; ++ri) {
                    simdgroup_multiply_accumulate(acc[bi][ri], a_frag[bi], b_frag[ri], acc[bi][ri]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint ri = 0u; ri < 4u; ++ri) {
            simdgroup_store(acc[bi][ri],
                            smem_c + (sg_b * 16u + bi * 8u) * BN + (sg_r * 32u + ri * 8u),
                            BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_out_loc = tid & 63u;
    uint r_out_glob = r_base + r_out_loc;
    if (r_out_glob >= p.rows) return;

    float bval = 0.0f;
    if (p.has_bias != 0u) {
        device const uchar* bp = bias_buf + p.bias_byte_offset;
        bval = (p.bias_type == 0u) ? read_f32(bp + ulong(r_out_glob) * 4ul)
                                   : read_half(bp + ulong(r_out_glob) * 2ul);
    }

    uint b_start = tid >> 6;
    for (uint bi = b_start; bi < BM; bi += 2u) {
        uint b_glob = b_base + bi;
        if (b_glob < p.batch_size) {
            y[ulong(p.y_offset) + ulong(b_glob) * ulong(p.rows) + ulong(r_out_glob)] =
                smem_c[bi * BN + r_out_loc] + bval;
        }
    }
}

struct GateUpParams {
    ulong gate_byte_offset;
    ulong up_byte_offset;
    uint gate_type;
    uint up_type;
    uint rows;
    uint cols;
    uint gate_row_bytes;
    uint up_row_bytes;
    uint batch_size;
    uint x_offset;
    uint y_offset;
};

// Fused Gate + Up + SwiGLU GEMV for B=1 (NR=4 rows per simdgroup, 2 simdgroups/TG).
// Requires gate_type == up_type; reads activation x once for both projections.
kernel void gemv_gate_up_swiglu_kernel(
    device const uchar* weights      [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y_out        [[buffer(2)]],
    constant GateUpParams& p         [[buffer(3)]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]])
{
    constexpr uint NR = 2u;
    uint row0 = (tg_id * 2u + sg_id) * NR;
    if (row0 >= p.rows) return;
    uint n_valid = min(NR, p.rows - row0);

    device const uchar* wg_rows[NR];
    device const uchar* wu_rows[NR];
    for (uint r = 0u; r < NR; ++r) {
        uint rr = (r < n_valid) ? (row0 + r) : row0;
        wg_rows[r] = weights + p.gate_byte_offset + ulong(rr) * ulong(p.gate_row_bytes);
        wu_rows[r] = weights + p.up_byte_offset + ulong(rr) * ulong(p.up_row_bytes);
    }
    device const float* xv = x + ulong(p.x_offset);

    float acc_g[NR] = {0.0f, 0.0f};
    float acc_u[NR] = {0.0f, 0.0f};

    if (kWType == 0u) {
        uint c_vec_end = p.cols & ~3u;
        for (uint c = lane * 4u; c < c_vec_end; c += 128u) {
            float4 xv4 = *(device const packed_float4*)(xv + c);
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    float4 wg4 = *(device const packed_float4*)(wg_rows[r] + ulong(c) * 4ul);
                    float4 wu4 = *(device const packed_float4*)(wu_rows[r] + ulong(c) * 4ul);
                    acc_g[r] += dot(wg4, xv4);
                    acc_u[r] += dot(wu4, xv4);
                }
            }
        }
        for (uint c = c_vec_end + lane; c < p.cols; c += 32u) {
            float xval = xv[c];
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    acc_g[r] = fma(read_f32(wg_rows[r] + ulong(c) * 4ul), xval, acc_g[r]);
                    acc_u[r] = fma(read_f32(wu_rows[r] + ulong(c) * 4ul), xval, acc_u[r]);
                }
            }
        }
    } else if (kWType == 1u) {
        uint c_vec_end = p.cols & ~3u;
        for (uint c = lane * 4u; c < c_vec_end; c += 128u) {
            float4 xv4 = *(device const packed_float4*)(xv + c);
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const half* gh = reinterpret_cast<device const half*>(wg_rows[r] + ulong(c) * 2ul);
                    device const half* uh = reinterpret_cast<device const half*>(wu_rows[r] + ulong(c) * 2ul);
                    float4 wg4 = float4(float(gh[0]), float(gh[1]), float(gh[2]), float(gh[3]));
                    float4 wu4 = float4(float(uh[0]), float(uh[1]), float(uh[2]), float(uh[3]));
                    acc_g[r] += dot(wg4, xv4);
                    acc_u[r] += dot(wu4, xv4);
                }
            }
        }
        for (uint c = c_vec_end + lane; c < p.cols; c += 32u) {
            float xval = xv[c];
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    acc_g[r] = fma(read_half(wg_rows[r] + ulong(c) * 2ul), xval, acc_g[r]);
                    acc_u[r] = fma(read_half(wu_rows[r] + ulong(c) * 2ul), xval, acc_u[r]);
                }
            }
        }
    } else if (kWType == 2u) {
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 1;
        uint half_blk = lane & 1u;
        uint q_off = 2u + half_blk * 8u;
        uint x_lo_off = half_blk * 8u;
        uint x_hi_off = x_lo_off + 16u;
        for (uint blk_base = 0u; blk_base < nb; blk_base += 16u) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                device const float* xp = xv + blk * 32u;
                float4 x_lo0 = *(device const packed_float4*)(xp + x_lo_off);
                float4 x_lo1 = *(device const packed_float4*)(xp + x_lo_off + 4u);
                float4 x_hi0 = *(device const packed_float4*)(xp + x_hi_off);
                float4 x_hi1 = *(device const packed_float4*)(xp + x_hi_off + 4u);
                ulong b_off = ulong(blk) * 18ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bpg = wg_rows[r] + b_off;
                        float dg = read_f16_val(*(device const ushort*)bpg);
                        packed_uchar4 g0 = *(device const packed_uchar4*)(bpg + q_off);
                        packed_uchar4 g1 = *(device const packed_uchar4*)(bpg + q_off + 4u);
                        float sg = dot(float4(int(g0.x & 0xFu) - 8, int(g0.y & 0xFu) - 8, int(g0.z & 0xFu) - 8, int(g0.w & 0xFu) - 8), x_lo0)
                                 + dot(float4(int(g1.x & 0xFu) - 8, int(g1.y & 0xFu) - 8, int(g1.z & 0xFu) - 8, int(g1.w & 0xFu) - 8), x_lo1)
                                 + dot(float4(int(g0.x >> 4) - 8, int(g0.y >> 4) - 8, int(g0.z >> 4) - 8, int(g0.w >> 4) - 8), x_hi0)
                                 + dot(float4(int(g1.x >> 4) - 8, int(g1.y >> 4) - 8, int(g1.z >> 4) - 8, int(g1.w >> 4) - 8), x_hi1);
                        acc_g[r] = fma(dg, sg, acc_g[r]);

                        device const uchar* bpu = wu_rows[r] + b_off;
                        float du = read_f16_val(*(device const ushort*)bpu);
                        packed_uchar4 u0 = *(device const packed_uchar4*)(bpu + q_off);
                        packed_uchar4 u1 = *(device const packed_uchar4*)(bpu + q_off + 4u);
                        float su = dot(float4(int(u0.x & 0xFu) - 8, int(u0.y & 0xFu) - 8, int(u0.z & 0xFu) - 8, int(u0.w & 0xFu) - 8), x_lo0)
                                 + dot(float4(int(u1.x & 0xFu) - 8, int(u1.y & 0xFu) - 8, int(u1.z & 0xFu) - 8, int(u1.w & 0xFu) - 8), x_lo1)
                                 + dot(float4(int(u0.x >> 4) - 8, int(u0.y >> 4) - 8, int(u0.z >> 4) - 8, int(u0.w >> 4) - 8), x_hi0)
                                 + dot(float4(int(u1.x >> 4) - 8, int(u1.y >> 4) - 8, int(u1.z >> 4) - 8, int(u1.w >> 4) - 8), x_hi1);
                        acc_u[r] = fma(du, su, acc_u[r]);
                    }
                }
            }
        }
    } else if (kWType == 8u) {
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 2;
        uint q_idx = lane & 3u;
        uint q_off = 2u + q_idx * 8u;
        uint x_off = q_idx * 8u;
        for (uint blk_base = 0u; blk_base < nb; blk_base += 8u) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                device const float* xp = xv + blk * 32u + x_off;
                float4 x0 = *(device const packed_float4*)(xp);
                float4 x1 = *(device const packed_float4*)(xp + 4u);
                ulong b_off = ulong(blk) * 34ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bpg = wg_rows[r] + b_off;
                        float dg = read_f16_val(*(device const ushort*)bpg);
                        packed_char4 cg0 = *(device const packed_char4*)(bpg + q_off);
                        packed_char4 cg1 = *(device const packed_char4*)(bpg + q_off + 4u);
                        acc_g[r] = fma(dg, dot(float4(cg0.x, cg0.y, cg0.z, cg0.w), x0) + dot(float4(cg1.x, cg1.y, cg1.z, cg1.w), x1), acc_g[r]);

                        device const uchar* bpu = wu_rows[r] + b_off;
                        float du = read_f16_val(*(device const ushort*)bpu);
                        packed_char4 cu0 = *(device const packed_char4*)(bpu + q_off);
                        packed_char4 cu1 = *(device const packed_char4*)(bpu + q_off + 4u);
                        acc_u[r] = fma(du, dot(float4(cu0.x, cu0.y, cu0.z, cu0.w), x0) + dot(float4(cu1.x, cu1.y, cu1.z, cu1.w), x1), acc_u[r]);
                    }
                }
            }
        }
    } else if (kWType == 12u) {
        uint nb = p.cols >> 8;
        uint il = lane >> 3;
        uint q_grp = lane & 7u;
        uint qs_off = 16u + il * 32u + q_grp * 4u;
        uint x_lo_off = il * 64u + q_grp * 4u;
        uint x_hi_off = x_lo_off + 32u;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            float sum_x_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float sum_x_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            ulong b_off = ulong(blk) * 144ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bpg = wg_rows[r] + b_off;
                    float dg = read_f16_val(*(device const ushort*)(bpg));
                    float dming = read_f16_val(*(device const ushort*)(bpg + 2u));
                    uint sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
                    get_scale_min_k4(il * 2u + 0u, bpg + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bpg + 4u, sc2, m2);
                    packed_uchar4 qg = *(device const packed_uchar4*)(bpg + qs_off);
                    acc_g[r] = fma(dg * float(sc1), dot(float4(qg.x & 0xFu, qg.y & 0xFu, qg.z & 0xFu, qg.w & 0xFu), x_lo), acc_g[r]);
                    acc_g[r] = fma(-dming * float(m1), sum_x_lo, acc_g[r]);
                    acc_g[r] = fma(dg * float(sc2), dot(float4(qg.x >> 4, qg.y >> 4, qg.z >> 4, qg.w >> 4), x_hi), acc_g[r]);
                    acc_g[r] = fma(-dming * float(m2), sum_x_hi, acc_g[r]);

                    device const uchar* bpu = wu_rows[r] + b_off;
                    float du = read_f16_val(*(device const ushort*)(bpu));
                    float dminu = read_f16_val(*(device const ushort*)(bpu + 2u));
                    get_scale_min_k4(il * 2u + 0u, bpu + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bpu + 4u, sc2, m2);
                    packed_uchar4 qu = *(device const packed_uchar4*)(bpu + qs_off);
                    acc_u[r] = fma(du * float(sc1), dot(float4(qu.x & 0xFu, qu.y & 0xFu, qu.z & 0xFu, qu.w & 0xFu), x_lo), acc_u[r]);
                    acc_u[r] = fma(-dminu * float(m1), sum_x_lo, acc_u[r]);
                    acc_u[r] = fma(du * float(sc2), dot(float4(qu.x >> 4, qu.y >> 4, qu.z >> 4, qu.w >> 4), x_hi), acc_u[r]);
                    acc_u[r] = fma(-dminu * float(m2), sum_x_hi, acc_u[r]);
                }
            }
        }
    } else if (kWType == 14u) {
        uint nb = p.cols >> 8;
        uint n = lane >> 4;
        uint grp_pair = (lane >> 3) & 1u;
        uint l_chunk = (lane & 7u) * 4u;
        uint is = l_chunk >> 4;
        uint ql_off = n * 64u + grp_pair * 32u + l_chunk;
        uint qh_off = 128u + n * 32u + l_chunk;
        uint sc_lo_off = 192u + n * 8u + grp_pair * 2u + is;
        uint sc_hi_off = sc_lo_off + 4u;
        uint sh_lo = grp_pair * 2u;
        uint sh_hi = sh_lo + 4u;
        uint x_lo_off = n * 128u + grp_pair * 32u + l_chunk;
        uint x_hi_off = x_lo_off + 64u;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            ulong b_off = ulong(blk) * 210ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bpg = wg_rows[r] + b_off;
                    float dg = read_f16_val(*(device const ushort*)(bpg + 208u));
                    packed_uchar4 qlg = *(device const packed_uchar4*)(bpg + ql_off);
                    packed_uchar4 qhg = *(device const packed_uchar4*)(bpg + qh_off);
                    float4 qg_lo = float4(
                        int((qlg.x & 0xFu) | (((qhg.x >> sh_lo) & 3u) << 4)) - 32,
                        int((qlg.y & 0xFu) | (((qhg.y >> sh_lo) & 3u) << 4)) - 32,
                        int((qlg.z & 0xFu) | (((qhg.z >> sh_lo) & 3u) << 4)) - 32,
                        int((qlg.w & 0xFu) | (((qhg.w >> sh_lo) & 3u) << 4)) - 32);
                    float4 qg_hi = float4(
                        int((qlg.x >> 4) | (((qhg.x >> sh_hi) & 3u) << 4)) - 32,
                        int((qlg.y >> 4) | (((qhg.y >> sh_hi) & 3u) << 4)) - 32,
                        int((qlg.z >> 4) | (((qhg.z >> sh_hi) & 3u) << 4)) - 32,
                        int((qlg.w >> 4) | (((qhg.w >> sh_hi) & 3u) << 4)) - 32);
                    acc_g[r] = fma(dg * float(*(device const int8_t*)(bpg + sc_lo_off)), dot(qg_lo, x_lo), acc_g[r]);
                    acc_g[r] = fma(dg * float(*(device const int8_t*)(bpg + sc_hi_off)), dot(qg_hi, x_hi), acc_g[r]);

                    device const uchar* bpu = wu_rows[r] + b_off;
                    float du = read_f16_val(*(device const ushort*)(bpu + 208u));
                    packed_uchar4 qlu = *(device const packed_uchar4*)(bpu + ql_off);
                    packed_uchar4 qhu = *(device const packed_uchar4*)(bpu + qh_off);
                    float4 qu_lo = float4(
                        int((qlu.x & 0xFu) | (((qhu.x >> sh_lo) & 3u) << 4)) - 32,
                        int((qlu.y & 0xFu) | (((qhu.y >> sh_lo) & 3u) << 4)) - 32,
                        int((qlu.z & 0xFu) | (((qhu.z >> sh_lo) & 3u) << 4)) - 32,
                        int((qlu.w & 0xFu) | (((qhu.w >> sh_lo) & 3u) << 4)) - 32);
                    float4 qu_hi = float4(
                        int((qlu.x >> 4) | (((qhu.x >> sh_hi) & 3u) << 4)) - 32,
                        int((qlu.y >> 4) | (((qhu.y >> sh_hi) & 3u) << 4)) - 32,
                        int((qlu.z >> 4) | (((qhu.z >> sh_hi) & 3u) << 4)) - 32,
                        int((qlu.w >> 4) | (((qhu.w >> sh_hi) & 3u) << 4)) - 32);
                    acc_u[r] = fma(du * float(*(device const int8_t*)(bpu + sc_lo_off)), dot(qu_lo, x_lo), acc_u[r]);
                    acc_u[r] = fma(du * float(*(device const int8_t*)(bpu + sc_hi_off)), dot(qu_hi, x_hi), acc_u[r]);
                }
            }
        }
    } else if (kWType == 11u) {
        uint nb = p.cols >> 8;
        uint is = lane >> 1;
        uint l0 = (lane & 1u) * 8u;
        uint n = is >> 3;
        uint j = (is >> 1) & 3u;
        uint half16 = is & 1u;
        uint shift = j * 2u;
        uint m_mask = 1u << (n * 4u + j);
        uint q_off = 32u + n * 32u + half16 * 16u + l0;
        uint hm_off = half16 * 16u + l0;
        uint x_off = is * 16u + l0;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u + x_off;
            float4 x0 = *(device const packed_float4*)(xp);
            float4 x1 = *(device const packed_float4*)(xp + 4u);
            ulong b_off = ulong(blk) * 110ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bpg = wg_rows[r] + b_off;
                    float dlg = read_f16_val(*(device const ushort*)(bpg + 108u)) * float(get_q3_k_scale(bpg + 96u, is));
                    packed_uchar4 qg0 = *(device const packed_uchar4*)(bpg + q_off);
                    packed_uchar4 qg1 = *(device const packed_uchar4*)(bpg + q_off + 4u);
                    packed_uchar4 hmg0 = *(device const packed_uchar4*)(bpg + hm_off);
                    packed_uchar4 hmg1 = *(device const packed_uchar4*)(bpg + hm_off + 4u);
                    float4 wg0 = float4(
                        int((qg0.x >> shift) & 3u) - ((hmg0.x & m_mask) ? 0 : 4),
                        int((qg0.y >> shift) & 3u) - ((hmg0.y & m_mask) ? 0 : 4),
                        int((qg0.z >> shift) & 3u) - ((hmg0.z & m_mask) ? 0 : 4),
                        int((qg0.w >> shift) & 3u) - ((hmg0.w & m_mask) ? 0 : 4));
                    float4 wg1 = float4(
                        int((qg1.x >> shift) & 3u) - ((hmg1.x & m_mask) ? 0 : 4),
                        int((qg1.y >> shift) & 3u) - ((hmg1.y & m_mask) ? 0 : 4),
                        int((qg1.z >> shift) & 3u) - ((hmg1.z & m_mask) ? 0 : 4),
                        int((qg1.w >> shift) & 3u) - ((hmg1.w & m_mask) ? 0 : 4));
                    acc_g[r] = fma(dlg, dot(wg0, x0) + dot(wg1, x1), acc_g[r]);

                    device const uchar* bpu = wu_rows[r] + b_off;
                    float dlu = read_f16_val(*(device const ushort*)(bpu + 108u)) * float(get_q3_k_scale(bpu + 96u, is));
                    packed_uchar4 qu0 = *(device const packed_uchar4*)(bpu + q_off);
                    packed_uchar4 qu1 = *(device const packed_uchar4*)(bpu + q_off + 4u);
                    packed_uchar4 hmu0 = *(device const packed_uchar4*)(bpu + hm_off);
                    packed_uchar4 hmu1 = *(device const packed_uchar4*)(bpu + hm_off + 4u);
                    float4 wu0 = float4(
                        int((qu0.x >> shift) & 3u) - ((hmu0.x & m_mask) ? 0 : 4),
                        int((qu0.y >> shift) & 3u) - ((hmu0.y & m_mask) ? 0 : 4),
                        int((qu0.z >> shift) & 3u) - ((hmu0.z & m_mask) ? 0 : 4),
                        int((qu0.w >> shift) & 3u) - ((hmu0.w & m_mask) ? 0 : 4));
                    float4 wu1 = float4(
                        int((qu1.x >> shift) & 3u) - ((hmu1.x & m_mask) ? 0 : 4),
                        int((qu1.y >> shift) & 3u) - ((hmu1.y & m_mask) ? 0 : 4),
                        int((qu1.z >> shift) & 3u) - ((hmu1.z & m_mask) ? 0 : 4),
                        int((qu1.w >> shift) & 3u) - ((hmu1.w & m_mask) ? 0 : 4));
                    acc_u[r] = fma(dlu, dot(wu0, x0) + dot(wu1, x1), acc_u[r]);
                }
            }
        }
    } else if (kWType == 13u) {
        uint nb = p.cols >> 8;
        uint il = lane >> 3;
        uint q_grp = lane & 7u;
        uint u1 = 1u << (il * 2u);
        uint u2 = u1 << 1;
        uint qs_off = 48u + il * 32u + q_grp * 4u;
        uint qh_off = 16u + q_grp * 4u;
        uint x_lo_off = il * 64u + q_grp * 4u;
        uint x_hi_off = x_lo_off + 32u;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            float sum_x_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
            float sum_x_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
            ulong b_off = ulong(blk) * 176ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bpg = wg_rows[r] + b_off;
                    float dg = read_f16_val(*(device const ushort*)(bpg));
                    float dming = read_f16_val(*(device const ushort*)(bpg + 2u));
                    uint sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
                    get_scale_min_k4(il * 2u + 0u, bpg + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bpg + 4u, sc2, m2);
                    packed_uchar4 qg = *(device const packed_uchar4*)(bpg + qs_off);
                    packed_uchar4 qhg = *(device const packed_uchar4*)(bpg + qh_off);
                    float4 qlg = float4((qg.x & 0xFu) + ((qhg.x & u1) ? 16u : 0u),
                                        (qg.y & 0xFu) + ((qhg.y & u1) ? 16u : 0u),
                                        (qg.z & 0xFu) + ((qhg.z & u1) ? 16u : 0u),
                                        (qg.w & 0xFu) + ((qhg.w & u1) ? 16u : 0u));
                    float4 qhig = float4((qg.x >> 4) + ((qhg.x & u2) ? 16u : 0u),
                                         (qg.y >> 4) + ((qhg.y & u2) ? 16u : 0u),
                                         (qg.z >> 4) + ((qhg.z & u2) ? 16u : 0u),
                                         (qg.w >> 4) + ((qhg.w & u2) ? 16u : 0u));
                    acc_g[r] = fma(dg * float(sc1), dot(qlg, x_lo), acc_g[r]);
                    acc_g[r] = fma(-dming * float(m1), sum_x_lo, acc_g[r]);
                    acc_g[r] = fma(dg * float(sc2), dot(qhig, x_hi), acc_g[r]);
                    acc_g[r] = fma(-dming * float(m2), sum_x_hi, acc_g[r]);

                    device const uchar* bpu = wu_rows[r] + b_off;
                    float du = read_f16_val(*(device const ushort*)(bpu));
                    float dminu = read_f16_val(*(device const ushort*)(bpu + 2u));
                    get_scale_min_k4(il * 2u + 0u, bpu + 4u, sc1, m1);
                    get_scale_min_k4(il * 2u + 1u, bpu + 4u, sc2, m2);
                    packed_uchar4 qu = *(device const packed_uchar4*)(bpu + qs_off);
                    packed_uchar4 qhu = *(device const packed_uchar4*)(bpu + qh_off);
                    float4 qlu = float4((qu.x & 0xFu) + ((qhu.x & u1) ? 16u : 0u),
                                        (qu.y & 0xFu) + ((qhu.y & u1) ? 16u : 0u),
                                        (qu.z & 0xFu) + ((qhu.z & u1) ? 16u : 0u),
                                        (qu.w & 0xFu) + ((qhu.w & u1) ? 16u : 0u));
                    float4 qhiu = float4((qu.x >> 4) + ((qhu.x & u2) ? 16u : 0u),
                                         (qu.y >> 4) + ((qhu.y & u2) ? 16u : 0u),
                                         (qu.z >> 4) + ((qhu.z & u2) ? 16u : 0u),
                                         (qu.w >> 4) + ((qhu.w & u2) ? 16u : 0u));
                    acc_u[r] = fma(du * float(sc1), dot(qlu, x_lo), acc_u[r]);
                    acc_u[r] = fma(-dminu * float(m1), sum_x_lo, acc_u[r]);
                    acc_u[r] = fma(du * float(sc2), dot(qhiu, x_hi), acc_u[r]);
                    acc_u[r] = fma(-dminu * float(m2), sum_x_hi, acc_u[r]);
                }
            }
        }
    } else if (kWType == 20u) {
        uint nb = p.cols >> 5;
        uint blk_in_step = lane >> 1;
        uint half_blk = lane & 1u;
        uint q_off = 2u + half_blk * 8u;
        uint x_lo_off = half_blk * 8u;
        uint x_hi_off = x_lo_off + 16u;
        for (uint blk_base = 0u; blk_base < nb; blk_base += 16u) {
            uint blk = blk_base + blk_in_step;
            if (blk < nb) {
                device const float* xp = xv + blk * 32u;
                float4 x_lo0 = *(device const packed_float4*)(xp + x_lo_off);
                float4 x_lo1 = *(device const packed_float4*)(xp + x_lo_off + 4u);
                float4 x_hi0 = *(device const packed_float4*)(xp + x_hi_off);
                float4 x_hi1 = *(device const packed_float4*)(xp + x_hi_off + 4u);
                ulong b_off = ulong(blk) * 18ul;
                for (uint r = 0u; r < NR; ++r) {
                    if (r < n_valid) {
                        device const uchar* bpg = wg_rows[r] + b_off;
                        float dg = read_f16_val(*(device const ushort*)bpg);
                        packed_uchar4 g0 = *(device const packed_uchar4*)(bpg + q_off);
                        packed_uchar4 g1 = *(device const packed_uchar4*)(bpg + q_off + 4u);
                        float sg = dot(float4(kvalues_iq4nl[g0.x & 0xFu], kvalues_iq4nl[g0.y & 0xFu], kvalues_iq4nl[g0.z & 0xFu], kvalues_iq4nl[g0.w & 0xFu]), x_lo0)
                                 + dot(float4(kvalues_iq4nl[g1.x & 0xFu], kvalues_iq4nl[g1.y & 0xFu], kvalues_iq4nl[g1.z & 0xFu], kvalues_iq4nl[g1.w & 0xFu]), x_lo1)
                                 + dot(float4(kvalues_iq4nl[g0.x >> 4], kvalues_iq4nl[g0.y >> 4], kvalues_iq4nl[g0.z >> 4], kvalues_iq4nl[g0.w >> 4]), x_hi0)
                                 + dot(float4(kvalues_iq4nl[g1.x >> 4], kvalues_iq4nl[g1.y >> 4], kvalues_iq4nl[g1.z >> 4], kvalues_iq4nl[g1.w >> 4]), x_hi1);
                        acc_g[r] = fma(dg, sg, acc_g[r]);

                        device const uchar* bpu = wu_rows[r] + b_off;
                        float du = read_f16_val(*(device const ushort*)bpu);
                        packed_uchar4 u0 = *(device const packed_uchar4*)(bpu + q_off);
                        packed_uchar4 u1 = *(device const packed_uchar4*)(bpu + q_off + 4u);
                        float su = dot(float4(kvalues_iq4nl[u0.x & 0xFu], kvalues_iq4nl[u0.y & 0xFu], kvalues_iq4nl[u0.z & 0xFu], kvalues_iq4nl[u0.w & 0xFu]), x_lo0)
                                 + dot(float4(kvalues_iq4nl[u1.x & 0xFu], kvalues_iq4nl[u1.y & 0xFu], kvalues_iq4nl[u1.z & 0xFu], kvalues_iq4nl[u1.w & 0xFu]), x_lo1)
                                 + dot(float4(kvalues_iq4nl[u0.x >> 4], kvalues_iq4nl[u0.y >> 4], kvalues_iq4nl[u0.z >> 4], kvalues_iq4nl[u0.w >> 4]), x_hi0)
                                 + dot(float4(kvalues_iq4nl[u1.x >> 4], kvalues_iq4nl[u1.y >> 4], kvalues_iq4nl[u1.z >> 4], kvalues_iq4nl[u1.w >> 4]), x_hi1);
                        acc_u[r] = fma(du, su, acc_u[r]);
                    }
                }
            }
        }
    } else if (kWType == 23u) {
        uint nb = p.cols >> 8;
        uint ib = lane >> 2;
        uint q_idx = lane & 3u;
        uint q_off = 8u + ib * 16u + q_idx * 4u;
        uint x_lo_off = ib * 32u + q_idx * 4u;
        uint x_hi_off = x_lo_off + 16u;
        uint sc_l_off = 4u + (ib >> 1);
        uint sc_l_sh = 4u * (ib & 1u);
        uint sc_h_sh = 2u * ib;
        for (uint blk = 0u; blk < nb; ++blk) {
            device const float* xp = xv + blk * 256u;
            float4 x_lo = *(device const packed_float4*)(xp + x_lo_off);
            float4 x_hi = *(device const packed_float4*)(xp + x_hi_off);
            ulong b_off = ulong(blk) * 136ul;
            for (uint r = 0u; r < NR; ++r) {
                if (r < n_valid) {
                    device const uchar* bpg = wg_rows[r] + b_off;
                    float dg = read_f16_val(*(device const ushort*)(bpg));
                    ushort hg = *(device const ushort*)(bpg + 2u);
                    uint lsg = ((bpg[sc_l_off] >> sc_l_sh) & 0xFu) | (((hg >> sc_h_sh) & 3u) << 4);
                    float dlg = dg * float(int(lsg) - 32);
                    packed_uchar4 qg = *(device const packed_uchar4*)(bpg + q_off);
                    float4 wg_lo = float4(kvalues_iq4nl[qg.x & 0xFu], kvalues_iq4nl[qg.y & 0xFu], kvalues_iq4nl[qg.z & 0xFu], kvalues_iq4nl[qg.w & 0xFu]);
                    float4 wg_hi = float4(kvalues_iq4nl[qg.x >> 4], kvalues_iq4nl[qg.y >> 4], kvalues_iq4nl[qg.z >> 4], kvalues_iq4nl[qg.w >> 4]);
                    acc_g[r] = fma(dlg, dot(wg_lo, x_lo) + dot(wg_hi, x_hi), acc_g[r]);

                    device const uchar* bpu = wu_rows[r] + b_off;
                    float du = read_f16_val(*(device const ushort*)(bpu));
                    ushort hu = *(device const ushort*)(bpu + 2u);
                    uint lsu = ((bpu[sc_l_off] >> sc_l_sh) & 0xFu) | (((hu >> sc_h_sh) & 3u) << 4);
                    float dlu = du * float(int(lsu) - 32);
                    packed_uchar4 qu = *(device const packed_uchar4*)(bpu + q_off);
                    float4 wu_lo = float4(kvalues_iq4nl[qu.x & 0xFu], kvalues_iq4nl[qu.y & 0xFu], kvalues_iq4nl[qu.z & 0xFu], kvalues_iq4nl[qu.w & 0xFu]);
                    float4 wu_hi = float4(kvalues_iq4nl[qu.x >> 4], kvalues_iq4nl[qu.y >> 4], kvalues_iq4nl[qu.z >> 4], kvalues_iq4nl[qu.w >> 4]);
                    acc_u[r] = fma(dlu, dot(wu_lo, x_lo) + dot(wu_hi, x_hi), acc_u[r]);
                }
            }
        }
    }

    for (uint r = 0u; r < NR; ++r) {
        float sg = simd_sum(acc_g[r]);
        float su = simd_sum(acc_u[r]);
        if (lane == 0u && r < n_valid) {
            y_out[ulong(p.y_offset) + ulong(row0 + r)] = (sg / (1.0f + exp(-sg))) * su;
        }
    }
}

// Fused Gate + Up + SwiGLU GEMM for B >= 8 using simdgroup_matrix.
// Loads X tile once into threadgroup memory and applies silu(gate) * up in epilogue.
kernel void gemm_gate_up_swiglu_kernel(
    device const uchar* weights      [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device float*       y_out        [[buffer(2)]],
    constant GateUpParams& p         [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint X_STRIDE = 34u;
    constexpr uint W_STRIDE = 66u;

    uint r_base = tg_pos.x * BN;
    uint b_base = tg_pos.y * BM;
    if (r_base >= p.rows || b_base >= p.batch_size) return;

    threadgroup float smem_buf[BM * X_STRIDE + BK * W_STRIDE];
    threadgroup float* smem_x = smem_buf;
    threadgroup float* smem_w = smem_buf + BM * X_STRIDE;
    threadgroup float* smem_c = smem_buf;

    simdgroup_float8x8 acc_g[2][4];
    simdgroup_float8x8 acc_u[2][4];
    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint ri = 0u; ri < 4u; ++ri) {
            acc_g[bi][ri] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[bi][ri] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    device const float* x_base_ptr = x + ulong(p.x_offset);

    uint xb_loc = tid >> 2;
    uint xk_grp = (tid & 3u) * 8u;
    uint xb_glob = b_base + xb_loc;

    uint wr_loc = tid >> 1;
    uint wt = tid & 1u;
    uint wr_glob = r_base + wr_loc;
    bool w_valid = (wr_glob < p.rows);
    device const uchar* wg_row = w_valid ? (weights + p.gate_byte_offset + ulong(wr_glob) * ulong(p.gate_row_bytes))
                                         : weights;
    device const uchar* wu_row = w_valid ? (weights + p.up_byte_offset + ulong(wr_glob) * ulong(p.up_row_bytes))
                                         : weights;

    uint sg_b = sg_id >> 1;
    uint sg_r = sg_id & 1u;

    for (uint k_base = 0u; k_base < p.cols; k_base += BK) {
        uint xk_glob = k_base + xk_grp;
        threadgroup float* dst_x = smem_x + xb_loc * X_STRIDE + xk_grp;
        if (xb_glob < p.batch_size && xk_glob + 8u <= p.cols) {
            device const float* xp = x_base_ptr + ulong(xb_glob) * ulong(p.cols) + xk_glob;
            float4 f0 = *(device const packed_float4*)(xp);
            float4 f1 = *(device const packed_float4*)(xp + 4u);
            dst_x[0] = f0.x; dst_x[1] = f0.y; dst_x[2] = f0.z; dst_x[3] = f0.w;
            dst_x[4] = f1.x; dst_x[5] = f1.y; dst_x[6] = f1.z; dst_x[7] = f1.w;
        } else if (xb_glob < p.batch_size) {
            device const float* xp = x_base_ptr + ulong(xb_glob) * ulong(p.cols);
            for (uint j = 0u; j < 8u; ++j) {
                uint kg = xk_glob + j;
                dst_x[j] = (kg < p.cols) ? xp[kg] : 0.0f;
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) dst_x[j] = 0.0f;
        }

        dequant_tile_to_smem(wg_row, w_valid, kWType, p.cols, k_base, wr_loc, wt, W_STRIDE, smem_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 a_frag[2];
        for (uint k_sub = 0u; k_sub < 4u; ++k_sub) {
            simdgroup_load(a_frag[0], smem_x + (sg_b * 16u + 0u) * X_STRIDE + k_sub * 8u, X_STRIDE);
            simdgroup_load(a_frag[1], smem_x + (sg_b * 16u + 8u) * X_STRIDE + k_sub * 8u, X_STRIDE);
            simdgroup_float8x8 b_frag[4];
            for (uint ri = 0u; ri < 4u; ++ri) {
                simdgroup_load(b_frag[ri], smem_w + (k_sub * 8u) * W_STRIDE + (sg_r * 32u + ri * 8u), W_STRIDE);
            }
            for (uint bi = 0u; bi < 2u; ++bi) {
                for (uint ri = 0u; ri < 4u; ++ri) {
                    simdgroup_multiply_accumulate(acc_g[bi][ri], a_frag[bi], b_frag[ri], acc_g[bi][ri]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_tile_to_smem(wu_row, w_valid, kUpType, p.cols, k_base, wr_loc, wt, W_STRIDE, smem_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_sub = 0u; k_sub < 4u; ++k_sub) {
            simdgroup_float8x8 a_frag[2];
            simdgroup_load(a_frag[0], smem_x + (sg_b * 16u + 0u) * X_STRIDE + k_sub * 8u, X_STRIDE);
            simdgroup_load(a_frag[1], smem_x + (sg_b * 16u + 8u) * X_STRIDE + k_sub * 8u, X_STRIDE);
            simdgroup_float8x8 b_frag[4];
            for (uint ri = 0u; ri < 4u; ++ri) {
                simdgroup_load(b_frag[ri], smem_w + (k_sub * 8u) * W_STRIDE + (sg_r * 32u + ri * 8u), W_STRIDE);
            }
            for (uint bi = 0u; bi < 2u; ++bi) {
                for (uint ri = 0u; ri < 4u; ++ri) {
                    simdgroup_multiply_accumulate(acc_u[bi][ri], a_frag[bi], b_frag[ri], acc_u[bi][ri]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint ri = 0u; ri < 4u; ++ri) {
            simdgroup_store(acc_g[bi][ri],
                            smem_c + (sg_b * 16u + bi * 8u) * BN + (sg_r * 32u + ri * 8u),
                            BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r_out_loc = tid & 63u;
    uint r_out_glob = r_base + r_out_loc;
    uint b_start = tid >> 6;
    float g_vals[16];
    for (uint i = 0u; i < 16u; ++i) {
        uint bi = b_start + i * 2u;
        g_vals[i] = smem_c[bi * BN + r_out_loc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bi = 0u; bi < 2u; ++bi) {
        for (uint ri = 0u; ri < 4u; ++ri) {
            simdgroup_store(acc_u[bi][ri],
                            smem_c + (sg_b * 16u + bi * 8u) * BN + (sg_r * 32u + ri * 8u),
                            BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_out_glob >= p.rows) return;
    for (uint i = 0u; i < 16u; ++i) {
        uint bi = b_start + i * 2u;
        uint b_glob = b_base + bi;
        if (b_glob < p.batch_size) {
            float g = g_vals[i];
            float u = smem_c[bi * BN + r_out_loc];
            y_out[ulong(p.y_offset) + ulong(b_glob) * ulong(p.rows) + ulong(r_out_glob)] =
                (g / (1.0f + exp(-g))) * u;
        }
    }
}

struct RopeParams {
    uint n_heads;
    uint head_dim;
    uint batch_size;
    uint start_pos;
    uint use_pos_buf;
    float theta;
    uint neox;
    uint v_offset;
};

kernel void rope_batch_kernel(
    device float*       v            [[buffer(0)]],
    device const uint*  pos_buf      [[buffer(1)]],
    constant RopeParams& p           [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    uint half_dim = p.head_dim >> 1;
    uint per_tok = p.n_heads * half_dim;
    uint total = p.batch_size * per_tok;
    if (gid >= total) return;

    uint b = gid / per_tok;
    uint rem = gid - b * per_tok;
    uint h = rem / half_dim;
    uint i = rem - h * half_dim;

    uint pos = (p.use_pos_buf != 0u) ? pos_buf[b] : (p.start_pos + b);
    float freq = 1.0f / pow(p.theta, float(2u * i) / float(p.head_dim));
    float ang = float(pos) * freq;
    float c = cos(ang);
    float s = sin(ang);

    ulong head_base = ulong(p.v_offset) + ulong(b * p.n_heads + h) * ulong(p.head_dim);
    ulong idx0 = (p.neox != 0u) ? (head_base + i) : (head_base + 2u * i);
    ulong idx1 = (p.neox != 0u) ? (head_base + i + half_dim) : (head_base + 2u * i + 1u);

    float v0 = v[idx0];
    float v1 = v[idx1];
    v[idx0] = v0 * c - v1 * s;
    v[idx1] = v0 * s + v1 * c;
}

struct SwiGluParams {
    uint n;
};

kernel void swiglu_kernel(
    device const float* gate         [[buffer(0)]],
    device const float* up           [[buffer(1)]],
    device float*       out          [[buffer(2)]],
    constant SwiGluParams& p         [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

struct VecAddParams {
    uint n;
    uint dst_offset;
    uint src_offset;
};

kernel void vec_add_kernel(
    device float*       dst          [[buffer(0)]],
    device const float* src          [[buffer(1)]],
    constant VecAddParams& p         [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    dst[ulong(p.dst_offset) + gid] += src[ulong(p.src_offset) + gid];
}

struct GqaAttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_dim;
    uint group_size;
    uint tokens_per_page;
    uint n_sinks;
    uint n_cold;
    uint n_hot_base;
    uint batch_size;
    uint causal_prefill;
    float inv_sqrt_hd;
    uint use_cold_mask;
    uint cold_mask_words;
    uint hot_head;
    uint hot_cap;
    uint n_splits;
};

kernel void gqa_attention_kernel(
    device const float*   q_buf        [[buffer(0)]],
    device const int8_t*  sink_pages   [[buffer(1)]],
    device const float*   sink_scale_k [[buffer(2)]],
    device const float*   sink_scale_v [[buffer(3)]],
    device const int8_t*  cold_pages   [[buffer(4)]],
    device const float*   cold_scale_k [[buffer(5)]],
    device const float*   cold_scale_v [[buffer(6)]],
    device const float*   hot_k        [[buffer(7)]],
    device const float*   hot_v        [[buffer(8)]],
    device float*         attn_out     [[buffer(9)]],
    constant GqaAttnParams& p          [[buffer(10)]],
    device const uint*    cold_mask    [[buffer(11)]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]])
{
    uint qh = tg_pos.x;
    uint b = tg_pos.y;
    if (qh >= p.n_heads || b >= p.batch_size) return;

    uint kh = qh / p.group_size;
    uint d_per_lane = p.head_dim >> 5;
    device const float* qv = q_buf + ulong(b * p.n_heads + qh) * ulong(p.head_dim);

    float q_reg[8];
    float acc_reg[8];
    for (uint j = 0u; j < d_per_lane; ++j) {
        q_reg[j] = qv[lane + j * 32u];
        acc_reg[j] = 0.0f;
    }

    uint n_sink_toks = p.n_sinks * p.tokens_per_page;
    uint n_cold_toks = p.n_cold * p.tokens_per_page;
    uint n_hot_for_b = (p.causal_prefill != 0u) ? (p.n_hot_base + b + 1u) : p.n_hot_base;
    uint total_kv = n_sink_toks + n_cold_toks + n_hot_for_b;

    float m_local = 0.0f;
    float l_local = 0.0f;

    for (uint idx = sg_id; idx < total_kv; idx += 4u) {
        float k_reg[8];
        float v_reg[8];
        float k_scale = p.inv_sqrt_hd;
        float v_scale = 1.0f;

        if (idx < n_sink_toks) {
            uint sp = idx / p.tokens_per_page;
            uint t = idx - sp * p.tokens_per_page;
            ulong page_off = ulong(sp) * 4096ul + ulong(t * p.kv_dim + kh * p.head_dim);
            device const int8_t* kp = sink_pages + page_off;
            device const int8_t* vp = sink_pages + page_off + 2048ul;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = float(kp[d]);
                v_reg[j] = float(vp[d]);
            }
            ulong sc_idx = ulong(sp) * p.n_kv_heads + kh;
            k_scale = sink_scale_k[sc_idx] * p.inv_sqrt_hd;
            v_scale = sink_scale_v[sc_idx];
        } else if (idx < n_sink_toks + n_cold_toks) {
            uint cidx = idx - n_sink_toks;
            uint ci = cidx / p.tokens_per_page;
            if (p.use_cold_mask != 0u) {
                uint w = cold_mask[ulong(b) * ulong(p.cold_mask_words) + (ci >> 5)];
                if ((w & (1u << (ci & 31u))) == 0u) continue;
            }
            uint t = cidx - ci * p.tokens_per_page;
            ulong page_off = ulong(ci) * 4096ul + ulong(t * p.kv_dim + kh * p.head_dim);
            device const int8_t* kp = cold_pages + page_off;
            device const int8_t* vp = cold_pages + page_off + 2048ul;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = float(kp[d]);
                v_reg[j] = float(vp[d]);
            }
            ulong sc_idx = ulong(ci) * p.n_kv_heads + kh;
            k_scale = cold_scale_k[sc_idx] * p.inv_sqrt_hd;
            v_scale = cold_scale_v[sc_idx];
        } else {
            uint ht = idx - n_sink_toks - n_cold_toks;
            uint ring_ht = p.hot_head + ht;
            if (ring_ht >= p.hot_cap) ring_ht -= p.hot_cap;
            ulong h_off = ulong(ring_ht) * p.kv_dim + ulong(kh) * p.head_dim;
            device const float* kp = hot_k + h_off;
            device const float* vp = hot_v + h_off;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = kp[d];
                v_reg[j] = vp[d];
            }
        }

        float partial = 0.0f;
        for (uint j = 0u; j < d_per_lane; ++j) {
            partial = fma(q_reg[j], k_reg[j], partial);
        }
        float dot = simd_sum(partial) * k_scale;

        if (l_local == 0.0f) {
            m_local = dot;
            l_local = 1.0f;
            for (uint j = 0u; j < d_per_lane; ++j) {
                acc_reg[j] = v_scale * v_reg[j];
            }
        } else {
            float m_new = max(m_local, dot);
            float alpha = exp(m_local - m_new);
            float beta = exp(dot - m_new);
            l_local = l_local * alpha + beta;
            m_local = m_new;
            float vs = beta * v_scale;
            for (uint j = 0u; j < d_per_lane; ++j) {
                acc_reg[j] = acc_reg[j] * alpha + vs * v_reg[j];
            }
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 256];

    if (lane == 0u) {
        tg_m[sg_id] = m_local;
        tg_l[sg_id] = l_local;
    }
    for (uint j = 0u; j < d_per_lane; ++j) {
        tg_acc[sg_id * 256u + lane + j * 32u] = acc_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -1e30f;
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                m_all = max(m_all, tg_m[s]);
            }
        }
        float l_all = 0.0f;
        float w_s[4];
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - m_all);
                w_s[s] = w;
                l_all += tg_l[s] * w;
            } else {
                w_s[s] = 0.0f;
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        device float* out_head = attn_out + ulong(b * p.n_heads + qh) * ulong(p.head_dim);
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + j * 32u;
            float out_v = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                out_v = fma(tg_acc[s * 256u + d], w_s[s], out_v);
            }
            out_head[d] = out_v * inv_l;
        }
    }
}

kernel void gqa_split_kv_group_kernel(
    device const float*   q_buf        [[buffer(0)]],
    device const int8_t*  sink_pages   [[buffer(1)]],
    device const float*   sink_scale_k [[buffer(2)]],
    device const float*   sink_scale_v [[buffer(3)]],
    device const int8_t*  cold_pages   [[buffer(4)]],
    device const float*   cold_scale_k [[buffer(5)]],
    device const float*   cold_scale_v [[buffer(6)]],
    device const float*   hot_k        [[buffer(7)]],
    device const float*   hot_v        [[buffer(8)]],
    device float*         partial_ml   [[buffer(9)]],
    device float*         partial_out  [[buffer(10)]],
    constant GqaAttnParams& p          [[buffer(11)]],
    device const uint*    cold_mask    [[buffer(12)]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]])
{
    uint kh = tg_pos.x;
    uint sp_id = tg_pos.y;
    if (kh >= p.n_kv_heads || sp_id >= p.n_splits) return;

    uint d_per_lane = p.head_dim >> 5;
    uint n_sink_toks = p.n_sinks * p.tokens_per_page;
    uint n_cold_toks = p.n_cold * p.tokens_per_page;
    uint total_kv = n_sink_toks + n_cold_toks + p.n_hot_base;
    uint kv_beg = (total_kv * sp_id) / p.n_splits;
    uint kv_end = (total_kv * (sp_id + 1u)) / p.n_splits;

    float q_reg[8][4];
    float acc_reg[8][4];
    float m_local[8];
    float l_local[8];

    for (uint g = 0u; g < p.group_size; ++g) {
        uint qh = kh * p.group_size + g;
        device const float* qv = q_buf + ulong(qh) * ulong(p.head_dim);
        for (uint j = 0u; j < d_per_lane; ++j) {
            q_reg[g][j] = qv[lane + j * 32u];
            acc_reg[g][j] = 0.0f;
        }
        m_local[g] = 0.0f;
        l_local[g] = 0.0f;
    }

    for (uint idx = kv_beg + sg_id; idx < kv_end; idx += 4u) {
        float k_reg[4];
        float v_reg[4];
        float k_scale = p.inv_sqrt_hd;
        float v_scale = 1.0f;

        if (idx < n_sink_toks) {
            uint sp = idx / p.tokens_per_page;
            uint t = idx - sp * p.tokens_per_page;
            ulong page_off = ulong(sp) * 4096ul + ulong(t * p.kv_dim + kh * p.head_dim);
            device const int8_t* kp = sink_pages + page_off;
            device const int8_t* vp = sink_pages + page_off + 2048ul;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = float(kp[d]);
                v_reg[j] = float(vp[d]);
            }
            ulong sc_idx = ulong(sp) * p.n_kv_heads + kh;
            k_scale = sink_scale_k[sc_idx] * p.inv_sqrt_hd;
            v_scale = sink_scale_v[sc_idx];
        } else if (idx < n_sink_toks + n_cold_toks) {
            uint cidx = idx - n_sink_toks;
            uint ci = cidx / p.tokens_per_page;
            if (p.use_cold_mask != 0u) {
                uint w = cold_mask[ci >> 5];
                if ((w & (1u << (ci & 31u))) == 0u) continue;
            }
            uint t = cidx - ci * p.tokens_per_page;
            ulong page_off = ulong(ci) * 4096ul + ulong(t * p.kv_dim + kh * p.head_dim);
            device const int8_t* kp = cold_pages + page_off;
            device const int8_t* vp = cold_pages + page_off + 2048ul;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = float(kp[d]);
                v_reg[j] = float(vp[d]);
            }
            ulong sc_idx = ulong(ci) * p.n_kv_heads + kh;
            k_scale = cold_scale_k[sc_idx] * p.inv_sqrt_hd;
            v_scale = cold_scale_v[sc_idx];
        } else {
            uint ht = idx - n_sink_toks - n_cold_toks;
            uint ring_ht = p.hot_head + ht;
            if (ring_ht >= p.hot_cap) ring_ht -= p.hot_cap;
            ulong h_off = ulong(ring_ht) * p.kv_dim + ulong(kh) * p.head_dim;
            device const float* kp = hot_k + h_off;
            device const float* vp = hot_v + h_off;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = kp[d];
                v_reg[j] = vp[d];
            }
        }

        for (uint g = 0u; g < p.group_size; ++g) {
            float partial = 0.0f;
            for (uint j = 0u; j < d_per_lane; ++j) {
                partial = fma(q_reg[g][j], k_reg[j], partial);
            }
            float dot = simd_sum(partial) * k_scale;

            if (l_local[g] == 0.0f) {
                m_local[g] = dot;
                l_local[g] = 1.0f;
                for (uint j = 0u; j < d_per_lane; ++j) {
                    acc_reg[g][j] = v_scale * v_reg[j];
                }
            } else {
                float m_new = max(m_local[g], dot);
                float alpha = exp(m_local[g] - m_new);
                float beta = exp(dot - m_new);
                l_local[g] = l_local[g] * alpha + beta;
                m_local[g] = m_new;
                float vs = beta * v_scale;
                for (uint j = 0u; j < d_per_lane; ++j) {
                    acc_reg[g][j] = acc_reg[g][j] * alpha + vs * v_reg[j];
                }
            }
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 128];

    for (uint g = 0u; g < p.group_size; ++g) {
        if (lane == 0u) {
            tg_m[sg_id] = m_local[g];
            tg_l[sg_id] = l_local[g];
        }
        for (uint j = 0u; j < d_per_lane; ++j) {
            tg_acc[sg_id * 128u + lane + j * 32u] = acc_reg[g][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_all = -1e30f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_l[s] > 0.0f) {
                    m_all = max(m_all, tg_m[s]);
                }
            }
            float l_all = 0.0f;
            float w_s[4];
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_l[s] > 0.0f) {
                    float w = exp(tg_m[s] - m_all);
                    w_s[s] = w;
                    l_all += tg_l[s] * w;
                } else {
                    w_s[s] = 0.0f;
                }
            }
            uint qh = kh * p.group_size + g;
            ulong slot = ulong(qh) * ulong(p.n_splits) + ulong(sp_id);
            if (lane == 0u) {
                partial_ml[slot * 2ul + 0ul] = m_all;
                partial_ml[slot * 2ul + 1ul] = l_all;
            }
            device float* dst = partial_out + slot * ulong(p.head_dim);
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                float out_v = 0.0f;
                for (uint s = 0u; s < 4u; ++s) {
                    out_v = fma(tg_acc[s * 128u + d], w_s[s], out_v);
                }
                dst[d] = out_v;
            }
        }
        if (g + 1u < p.group_size) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gqa_split_kv_kernel(
    device const float*   q_buf        [[buffer(0)]],
    device const int8_t*  sink_pages   [[buffer(1)]],
    device const float*   sink_scale_k [[buffer(2)]],
    device const float*   sink_scale_v [[buffer(3)]],
    device const int8_t*  cold_pages   [[buffer(4)]],
    device const float*   cold_scale_k [[buffer(5)]],
    device const float*   cold_scale_v [[buffer(6)]],
    device const float*   hot_k        [[buffer(7)]],
    device const float*   hot_v        [[buffer(8)]],
    device float*         partial_ml   [[buffer(9)]],
    device float*         partial_out  [[buffer(10)]],
    constant GqaAttnParams& p          [[buffer(11)]],
    device const uint*    cold_mask    [[buffer(12)]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint2 tg_pos                       [[threadgroup_position_in_grid]])
{
    uint qh = tg_pos.x;
    uint sp_id = tg_pos.y;
    if (qh >= p.n_heads || sp_id >= p.n_splits) return;

    uint kh = qh / p.group_size;
    uint d_per_lane = p.head_dim >> 5;
    device const float* qv = q_buf + ulong(qh) * ulong(p.head_dim);

    float q_reg[8];
    float acc_reg[8];
    for (uint j = 0u; j < d_per_lane; ++j) {
        q_reg[j] = qv[lane + j * 32u];
        acc_reg[j] = 0.0f;
    }

    uint n_sink_toks = p.n_sinks * p.tokens_per_page;
    uint n_cold_toks = p.n_cold * p.tokens_per_page;
    uint total_kv = n_sink_toks + n_cold_toks + p.n_hot_base;
    uint kv_beg = (total_kv * sp_id) / p.n_splits;
    uint kv_end = (total_kv * (sp_id + 1u)) / p.n_splits;

    float m_local = 0.0f;
    float l_local = 0.0f;

    for (uint idx = kv_beg + sg_id; idx < kv_end; idx += 4u) {
        float k_reg[8];
        float v_reg[8];
        float k_scale = p.inv_sqrt_hd;
        float v_scale = 1.0f;

        if (idx < n_sink_toks) {
            uint sp = idx / p.tokens_per_page;
            uint t = idx - sp * p.tokens_per_page;
            ulong page_off = ulong(sp) * 4096ul + ulong(t * p.kv_dim + kh * p.head_dim);
            device const int8_t* kp = sink_pages + page_off;
            device const int8_t* vp = sink_pages + page_off + 2048ul;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = float(kp[d]);
                v_reg[j] = float(vp[d]);
            }
            ulong sc_idx = ulong(sp) * p.n_kv_heads + kh;
            k_scale = sink_scale_k[sc_idx] * p.inv_sqrt_hd;
            v_scale = sink_scale_v[sc_idx];
        } else if (idx < n_sink_toks + n_cold_toks) {
            uint cidx = idx - n_sink_toks;
            uint ci = cidx / p.tokens_per_page;
            if (p.use_cold_mask != 0u) {
                uint w = cold_mask[ci >> 5];
                if ((w & (1u << (ci & 31u))) == 0u) continue;
            }
            uint t = cidx - ci * p.tokens_per_page;
            ulong page_off = ulong(ci) * 4096ul + ulong(t * p.kv_dim + kh * p.head_dim);
            device const int8_t* kp = cold_pages + page_off;
            device const int8_t* vp = cold_pages + page_off + 2048ul;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = float(kp[d]);
                v_reg[j] = float(vp[d]);
            }
            ulong sc_idx = ulong(ci) * p.n_kv_heads + kh;
            k_scale = cold_scale_k[sc_idx] * p.inv_sqrt_hd;
            v_scale = cold_scale_v[sc_idx];
        } else {
            uint ht = idx - n_sink_toks - n_cold_toks;
            uint ring_ht = p.hot_head + ht;
            if (ring_ht >= p.hot_cap) ring_ht -= p.hot_cap;
            ulong h_off = ulong(ring_ht) * p.kv_dim + ulong(kh) * p.head_dim;
            device const float* kp = hot_k + h_off;
            device const float* vp = hot_v + h_off;
            for (uint j = 0u; j < d_per_lane; ++j) {
                uint d = lane + j * 32u;
                k_reg[j] = kp[d];
                v_reg[j] = vp[d];
            }
        }

        float partial = 0.0f;
        for (uint j = 0u; j < d_per_lane; ++j) {
            partial = fma(q_reg[j], k_reg[j], partial);
        }
        float dot = simd_sum(partial) * k_scale;

        if (l_local == 0.0f) {
            m_local = dot;
            l_local = 1.0f;
            for (uint j = 0u; j < d_per_lane; ++j) {
                acc_reg[j] = v_scale * v_reg[j];
            }
        } else {
            float m_new = max(m_local, dot);
            float alpha = exp(m_local - m_new);
            float beta = exp(dot - m_new);
            l_local = l_local * alpha + beta;
            m_local = m_new;
            float vs = beta * v_scale;
            for (uint j = 0u; j < d_per_lane; ++j) {
                acc_reg[j] = acc_reg[j] * alpha + vs * v_reg[j];
            }
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 256];

    if (lane == 0u) {
        tg_m[sg_id] = m_local;
        tg_l[sg_id] = l_local;
    }
    for (uint j = 0u; j < d_per_lane; ++j) {
        tg_acc[sg_id * 256u + lane + j * 32u] = acc_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -1e30f;
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                m_all = max(m_all, tg_m[s]);
            }
        }
        float l_all = 0.0f;
        float w_s[4];
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - m_all);
                w_s[s] = w;
                l_all += tg_l[s] * w;
            } else {
                w_s[s] = 0.0f;
            }
        }
        ulong slot = ulong(qh) * ulong(p.n_splits) + ulong(sp_id);
        if (lane == 0u) {
            partial_ml[slot * 2ul + 0ul] = m_all;
            partial_ml[slot * 2ul + 1ul] = l_all;
        }
        device float* dst = partial_out + slot * ulong(p.head_dim);
        for (uint j = 0u; j < d_per_lane; ++j) {
            uint d = lane + j * 32u;
            float out_v = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                out_v = fma(tg_acc[s * 256u + d], w_s[s], out_v);
            }
            dst[d] = out_v;
        }
    }
}

kernel void gqa_split_reduce_kernel(
    device const float*   partial_ml   [[buffer(0)]],
    device const float*   partial_out  [[buffer(1)]],
    device float*         attn_out     [[buffer(2)]],
    constant GqaAttnParams& p          [[buffer(3)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint tg_id                         [[threadgroup_position_in_grid]])
{
    uint qh = tg_id;
    if (qh >= p.n_heads) return;

    uint d_per_lane = p.head_dim >> 5;
    float m_all = -1e30f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        ulong slot = ulong(qh) * ulong(p.n_splits) + ulong(s);
        float l_s = partial_ml[slot * 2ul + 1ul];
        if (l_s > 0.0f) {
            m_all = max(m_all, partial_ml[slot * 2ul + 0ul]);
        }
    }

    float l_all = 0.0f;
    float w_s[32];
    for (uint s = 0u; s < p.n_splits; ++s) {
        ulong slot = ulong(qh) * ulong(p.n_splits) + ulong(s);
        float l_s = partial_ml[slot * 2ul + 1ul];
        if (l_s > 0.0f) {
            float w = exp(partial_ml[slot * 2ul + 0ul] - m_all);
            w_s[s] = w;
            l_all += l_s * w;
        } else {
            w_s[s] = 0.0f;
        }
    }

    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    device float* out_head = attn_out + ulong(qh) * ulong(p.head_dim);
    for (uint j = 0u; j < d_per_lane; ++j) {
        uint d = lane + j * 32u;
        float out_v = 0.0f;
        for (uint s = 0u; s < p.n_splits; ++s) {
            if (w_s[s] > 0.0f) {
                ulong slot = ulong(qh) * ulong(p.n_splits) + ulong(s);
                out_v = fma(partial_out[slot * ulong(p.head_dim) + d], w_s[s], out_v);
            }
        }
        out_head[d] = out_v * inv_l;
    }
}
)";

struct RmsNormParams {
    uint32_t n;
    float eps;
    uint32_t w_type;
    uint64_t w_byte_offset;
    uint32_t in_offset;
    uint32_t out_offset;
};

struct FusedAddRmsParams {
    uint32_t n;
    float eps;
    uint32_t w_type;
    uint64_t w_byte_offset;
    uint32_t x_offset;
    uint32_t res_offset;
    uint32_t out_offset;
};

struct GateUpParams {
    uint64_t gate_byte_offset;
    uint64_t up_byte_offset;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t rows;
    uint32_t cols;
    uint32_t gate_row_bytes;
    uint32_t up_row_bytes;
    uint32_t batch_size;
    uint32_t x_offset;
    uint32_t y_offset;
};

struct MatParams {
    uint64_t w_byte_offset;
    uint64_t bias_byte_offset;
    uint32_t w_type;
    uint32_t rows;
    uint32_t cols;
    uint32_t row_bytes;
    uint32_t has_bias;
    uint32_t bias_type;
    uint32_t batch_size;
    uint32_t x_offset;
    uint32_t y_offset;
};

struct RopeParams {
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t batch_size;
    uint32_t start_pos;
    uint32_t use_pos_buf;
    float theta;
    uint32_t neox;
    uint32_t v_offset;
};

struct SwiGluParams {
    uint32_t n;
};

struct VecAddParams {
    uint32_t n;
    uint32_t dst_offset;
    uint32_t src_offset;
};

struct GqaAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t kv_dim;
    uint32_t group_size;
    uint32_t tokens_per_page;
    uint32_t n_sinks;
    uint32_t n_cold;
    uint32_t n_hot_base;
    uint32_t batch_size;
    uint32_t causal_prefill;
    float inv_sqrt_hd;
    uint32_t use_cold_mask;
    uint32_t cold_mask_words;
    uint32_t hot_head;
    uint32_t hot_cap;
    uint32_t n_splits;
};

struct GpuTensorRef {
    bool valid = false;
    uint64_t byte_offset = 0;
    uint32_t type = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t row_bytes = 0;
};

struct GpuLayerRefs {
    GpuTensorRef attn_norm;
    GpuTensorRef wq, bq;
    GpuTensorRef wk, bk;
    GpuTensorRef wv, bv;
    GpuTensorRef wo;
    GpuTensorRef ffn_norm;
    GpuTensorRef w_gate;
    GpuTensorRef w_up;
    GpuTensorRef w_down;
};

inline bool is_supported_type_id(uint32_t t) {
    switch (t) {
        case 0:
        case 1:
        case 2:
        case 8:
        case 11:
        case 12:
        case 13:
        case 14:
        case 20:
        case 23:
            return true;
        default:
            return false;
    }
}

inline bool compute_row_bytes(GgmlType t, uint64_t ne0, uint32_t* out_row_bytes) {
    if (ne0 == 0) return false;
    uint64_t rb = 0;
    switch (static_cast<uint32_t>(t)) {
        case 0:
            rb = ne0 * 4ULL;
            break;
        case 1:
            rb = ne0 * 2ULL;
            break;
        case 2:
        case 20:
            if (ne0 % 32ULL != 0) return false;
            rb = (ne0 / 32ULL) * 18ULL;
            break;
        case 8:
            if (ne0 % 32ULL != 0) return false;
            rb = (ne0 / 32ULL) * 34ULL;
            break;
        case 11:
            if (ne0 % 256ULL != 0) return false;
            rb = (ne0 / 256ULL) * 110ULL;
            break;
        case 12:
            if (ne0 % 256ULL != 0) return false;
            rb = (ne0 / 256ULL) * 144ULL;
            break;
        case 13:
            if (ne0 % 256ULL != 0) return false;
            rb = (ne0 / 256ULL) * 176ULL;
            break;
        case 14:
            if (ne0 % 256ULL != 0) return false;
            rb = (ne0 / 256ULL) * 210ULL;
            break;
        case 23:
            if (ne0 % 256ULL != 0) return false;
            rb = (ne0 / 256ULL) * 136ULL;
            break;
        default:
            return false;
    }
    if (rb > std::numeric_limits<uint32_t>::max()) return false;
    *out_row_bytes = static_cast<uint32_t>(rb);
    return true;
}

inline size_t align_up(size_t val, size_t align) {
    return ((val + align - 1) / align) * align;
}

} // namespace

struct MetalLlmBackend::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> shader_lib = nil;
    id<MTLComputePipelineState> pso_rms_norm = nil;
    id<MTLComputePipelineState> pso_fused_add_rms = nil;
    std::unordered_map<uint32_t, id<MTLComputePipelineState>> pso_gemv;
    std::unordered_map<uint32_t, id<MTLComputePipelineState>> pso_gemv_small;
    std::unordered_map<uint32_t, id<MTLComputePipelineState>> pso_matbatch;
    std::unordered_map<uint32_t, id<MTLComputePipelineState>> pso_gemv_gate_up_swiglu;
    std::unordered_map<uint64_t, id<MTLComputePipelineState>> pso_gemm_gate_up_swiglu;
    id<MTLComputePipelineState> pso_rope = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_vec_add = nil;
    id<MTLComputePipelineState> pso_gqa_attn = nil;
    id<MTLComputePipelineState> pso_gqa_split_kv = nil;
    id<MTLComputePipelineState> pso_gqa_split_kv_group = nil;
    id<MTLComputePipelineState> pso_gqa_split_reduce = nil;
    id<MTLCommandBuffer> active_cmd = nil;

    bool async_pending = false;
    uint32_t async_layer = 0;
    size_t async_hot_before = 0;
    size_t async_write_idx = 0;
    std::vector<float>* async_hot_k = nullptr;
    std::vector<float>* async_hot_v = nullptr;

    bool active = false;
    bool zero_copy_weights = false;
    bool lm_head_gpu = false;
    std::string dev_name;

    ModelConfig cfg{};
    KvPageLayout lay{};
    uint32_t n_gpu_layers = 0;
    uint32_t q_dim = 0;
    float inv_sqrt_hd = 0.0f;

    id<MTLBuffer> weights_buf = nil;
    id<MTLBuffer> dummy_buf = nil;
    std::vector<GpuLayerRefs> layers;
    GpuTensorRef token_embd_ref{};
    GpuTensorRef output_norm_ref{};
    GpuTensorRef output_head_ref{};

    // Per-layer KV cache GPU buffers
    std::vector<id<MTLBuffer>> sink_pages_buf;
    std::vector<id<MTLBuffer>> sink_scale_k_buf;
    std::vector<id<MTLBuffer>> sink_scale_v_buf;
    std::vector<size_t> sink_cap;
    std::vector<size_t> gpu_sink_count;

    std::vector<id<MTLBuffer>> hot_k_buf;
    std::vector<id<MTLBuffer>> hot_v_buf;
    std::vector<size_t> hot_cap;
    std::vector<size_t> gpu_hot_head;
    std::vector<size_t> gpu_hot_count;

    // Cold staging buffers + optional zero-copy registered slots
    id<MTLBuffer> cold_pages_buf = nil;
    id<MTLBuffer> cold_scale_k_buf = nil;
    id<MTLBuffer> cold_scale_v_buf = nil;
    size_t cold_cap = 0;
    std::vector<id<MTLBuffer>> registered_cold_bufs;
    std::vector<const KvPage4K*> registered_cold_ptrs;
    size_t registered_cold_bytes = 0;

    // Split-KV FlashDecoding scratch buffers
    static constexpr uint32_t kMaxAttentionSplits = 32u;
    id<MTLBuffer> attn_split_ml_buf = nil;
    id<MTLBuffer> attn_split_out_buf = nil;
    size_t attn_split_cap_heads = 0;

    // Activation scratch buffers
    id<MTLBuffer> h_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> q_buf = nil;
    id<MTLBuffer> k_tmp_buf = nil;
    id<MTLBuffer> v_tmp_buf = nil;
    id<MTLBuffer> attn_out_buf = nil;
    id<MTLBuffer> proj_buf = nil;
    id<MTLBuffer> gate_buf = nil;
    id<MTLBuffer> up_buf = nil;
    id<MTLBuffer> positions_buf = nil;
    id<MTLBuffer> logits_buf = nil;
    size_t batch_cap = 0;
    size_t logits_batch_cap = 0;

    id<MTLBuffer> cold_mask_buf = nil;
    size_t cold_mask_cap_words = 0;

    static uint64_t pair_key(uint32_t a, uint32_t b) {
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    }

    id<MTLComputePipelineState> build_specialized_pso(NSString* name,
                                                      uint32_t w_type,
                                                      bool has_up = false,
                                                      uint32_t up_type = 0) {
        if (!device || !shader_lib) return nil;
        @autoreleasepool {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            [cv setConstantValue:&w_type type:MTLDataTypeUInt atIndex:0];
            uint32_t up_val = has_up ? up_type : w_type;
            [cv setConstantValue:&up_val type:MTLDataTypeUInt atIndex:1];
            NSError* err = nil;
            id<MTLFunction> fn = [shader_lib newFunctionWithName:name constantValues:cv error:&err];
            if (!fn) return nil;
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso || [pso threadExecutionWidth] != 32) return nil;
            return pso;
        }
    }

    id<MTLComputePipelineState> get_gemv_pso(uint32_t w_type) {
        auto it = pso_gemv.find(w_type);
        if (it != pso_gemv.end()) return it->second;
        id<MTLComputePipelineState> pso = build_specialized_pso(@"gemv_kernel", w_type);
        if (pso) pso_gemv.emplace(w_type, pso);
        return pso;
    }

    id<MTLComputePipelineState> get_gemv_small_pso(uint32_t w_type) {
        auto it = pso_gemv_small.find(w_type);
        if (it != pso_gemv_small.end()) return it->second;
        id<MTLComputePipelineState> pso = build_specialized_pso(@"gemv_small_batch_kernel", w_type);
        if (pso) pso_gemv_small.emplace(w_type, pso);
        return pso;
    }

    id<MTLComputePipelineState> get_matbatch_pso(uint32_t w_type) {
        auto it = pso_matbatch.find(w_type);
        if (it != pso_matbatch.end()) return it->second;
        id<MTLComputePipelineState> pso = build_specialized_pso(@"matbatch_kernel", w_type);
        if (pso) pso_matbatch.emplace(w_type, pso);
        return pso;
    }

    id<MTLComputePipelineState> get_gemv_gate_up_pso(uint32_t w_type) {
        auto it = pso_gemv_gate_up_swiglu.find(w_type);
        if (it != pso_gemv_gate_up_swiglu.end()) return it->second;
        id<MTLComputePipelineState> pso = build_specialized_pso(@"gemv_gate_up_swiglu_kernel", w_type);
        if (pso) pso_gemv_gate_up_swiglu.emplace(w_type, pso);
        return pso;
    }

    id<MTLComputePipelineState> get_gemm_gate_up_pso(uint32_t gate_type, uint32_t up_type) {
        const uint64_t k = pair_key(gate_type, up_type);
        auto it = pso_gemm_gate_up_swiglu.find(k);
        if (it != pso_gemm_gate_up_swiglu.end()) return it->second;
        id<MTLComputePipelineState> pso = build_specialized_pso(@"gemm_gate_up_swiglu_kernel", gate_type, true, up_type);
        if (pso) pso_gemm_gate_up_swiglu.emplace(k, pso);
        return pso;
    }

    bool ensure_context() {
        if (device && queue && shader_lib && pso_rms_norm && pso_fused_add_rms &&
            pso_rope && pso_swiglu && pso_vec_add &&
            pso_gqa_attn && pso_gqa_split_kv && pso_gqa_split_kv_group && pso_gqa_split_reduce &&
            dummy_buf) {
            return true;
        }
        @autoreleasepool {
            if (!device) {
                device = MTLCreateSystemDefaultDevice();
                if (!device) return false;
                dev_name = std::string([[device name] UTF8String]);
            }
            if (!queue) {
                queue = [device newCommandQueue];
                if (!queue) return false;
            }
            if (!dummy_buf) {
                dummy_buf = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                if (!dummy_buf) return false;
                std::memset([dummy_buf contents], 0, 4096);
            }
            if (!shader_lib || !pso_rms_norm) {
                NSError* err = nil;
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                shader_lib = [device newLibraryWithSource:kMetalLlmSource options:opts error:&err];
                if (!shader_lib) return false;

                auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [shader_lib newFunctionWithName:name];
                    if (!fn) return nil;
                    NSError* perr = nil;
                    return [device newComputePipelineStateWithFunction:fn error:&perr];
                };

                pso_rms_norm = make_pso(@"rms_norm_kernel");
                pso_fused_add_rms = make_pso(@"fused_add_rms_norm_kernel");
                pso_rope     = make_pso(@"rope_batch_kernel");
                pso_swiglu   = make_pso(@"swiglu_kernel");
                pso_vec_add  = make_pso(@"vec_add_kernel");
                pso_gqa_attn = make_pso(@"gqa_attention_kernel");
                pso_gqa_split_kv = make_pso(@"gqa_split_kv_kernel");
                pso_gqa_split_kv_group = make_pso(@"gqa_split_kv_group_kernel");
                pso_gqa_split_reduce = make_pso(@"gqa_split_reduce_kernel");
                if (!pso_rms_norm || !pso_fused_add_rms ||
                    !pso_rope || !pso_swiglu || !pso_vec_add || !pso_gqa_attn ||
                    !pso_gqa_split_kv || !pso_gqa_split_kv_group || !pso_gqa_split_reduce) {
                    shutdown();
                    return false;
                }
                if ([pso_rms_norm threadExecutionWidth] != 32 ||
                    [pso_fused_add_rms threadExecutionWidth] != 32 ||
                    [pso_rope threadExecutionWidth] != 32 ||
                    [pso_swiglu threadExecutionWidth] != 32 ||
                    [pso_vec_add threadExecutionWidth] != 32 ||
                    [pso_gqa_attn threadExecutionWidth] != 32 ||
                    [pso_gqa_split_kv threadExecutionWidth] != 32 ||
                    [pso_gqa_split_kv_group threadExecutionWidth] != 32 ||
                    [pso_gqa_split_reduce threadExecutionWidth] != 32) {
                    shutdown();
                    return false;
                }
            }
            return true;
        }
    }

    ~Impl() { shutdown(); }

    void wait_active_cmd() {
        if (active_cmd) {
            [active_cmd waitUntilCompleted];
            active_cmd = nil;
        }
        async_pending = false;
        async_hot_k = nullptr;
        async_hot_v = nullptr;
    }

    void reset_model_buffers() {
        wait_active_cmd();
        active = false;
        zero_copy_weights = false;
        lm_head_gpu = false;
        n_gpu_layers = 0;
        weights_buf = nil;
        layers.clear();
        token_embd_ref = GpuTensorRef{};
        output_norm_ref = GpuTensorRef{};
        output_head_ref = GpuTensorRef{};
        sink_pages_buf.clear();
        sink_scale_k_buf.clear();
        sink_scale_v_buf.clear();
        sink_cap.clear();
        gpu_sink_count.clear();
        hot_k_buf.clear();
        hot_v_buf.clear();
        hot_cap.clear();
        gpu_hot_head.clear();
        gpu_hot_count.clear();
        cold_pages_buf = nil;
        cold_scale_k_buf = nil;
        cold_scale_v_buf = nil;
        cold_cap = 0;
        registered_cold_bufs.clear();
        registered_cold_ptrs.clear();
        registered_cold_bytes = 0;
        attn_split_ml_buf = nil;
        attn_split_out_buf = nil;
        attn_split_cap_heads = 0;
        cold_mask_buf = nil;
        cold_mask_cap_words = 0;
        h_buf = nil;
        norm_buf = nil;
        q_buf = nil;
        k_tmp_buf = nil;
        v_tmp_buf = nil;
        attn_out_buf = nil;
        proj_buf = nil;
        gate_buf = nil;
        up_buf = nil;
        positions_buf = nil;
        logits_buf = nil;
        batch_cap = 0;
        logits_batch_cap = 0;
    }

    void shutdown() {
        reset_model_buffers();
        dummy_buf = nil;
        pso_rms_norm = nil;
        pso_fused_add_rms = nil;
        pso_gemv.clear();
        pso_gemv_small.clear();
        pso_matbatch.clear();
        pso_gemv_gate_up_swiglu.clear();
        pso_gemm_gate_up_swiglu.clear();
        pso_rope = nil;
        pso_swiglu = nil;
        pso_vec_add = nil;
        pso_gqa_attn = nil;
        pso_gqa_split_kv = nil;
        pso_gqa_split_kv_group = nil;
        pso_gqa_split_reduce = nil;
        shader_lib = nil;
        queue = nil;
        device = nil;
    }

    bool ensure_logits_capacity(size_t B) {
        if (B <= logits_batch_cap && logits_buf) return true;
        if (!lm_head_gpu || cfg.vocab_size == 0) return false;
        const size_t new_cap = std::max(B, std::max<size_t>(logits_batch_cap * 2, 1));
        @autoreleasepool {
            const size_t lbytes = std::max<size_t>(new_cap * static_cast<size_t>(cfg.vocab_size) * sizeof(float), 256);
            id<MTLBuffer> lb = [device newBufferWithLength:lbytes options:MTLResourceStorageModeShared];
            if (!lb) return false;
            logits_buf = lb;
            logits_batch_cap = new_cap;
            return true;
        }
    }

    bool ensure_cold_mask_capacity(size_t words) {
        if (words <= cold_mask_cap_words && cold_mask_buf) return true;
        const size_t new_cap = std::max<size_t>(words, std::max<size_t>(cold_mask_cap_words * 2, 64));
        @autoreleasepool {
            id<MTLBuffer> mb = [device newBufferWithLength:new_cap * sizeof(uint32_t)
                                                   options:MTLResourceStorageModeShared];
            if (!mb) return false;
            cold_mask_buf = mb;
            cold_mask_cap_words = new_cap;
            return true;
        }
    }

    bool ensure_attn_split_capacity() {
        const size_t nh = lay.n_heads;
        if (nh == 0) return false;
        if (nh <= attn_split_cap_heads && attn_split_ml_buf && attn_split_out_buf) return true;
        @autoreleasepool {
            const size_t ml_bytes = std::max<size_t>(nh * kMaxAttentionSplits * 2u * sizeof(float), 256);
            const size_t out_bytes = std::max<size_t>(nh * kMaxAttentionSplits * lay.head_dim * sizeof(float), 256);
            id<MTLBuffer> ml = [device newBufferWithLength:ml_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> out = [device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
            if (!ml || !out) return false;
            attn_split_ml_buf = ml;
            attn_split_out_buf = out;
            attn_split_cap_heads = nh;
            return true;
        }
    }

    id<MTLBuffer> find_registered_cold_buf(const KvPage4K* ptr, size_t n_cold_pages) const {
        if (!ptr || n_cold_pages == 0) return nil;
        const size_t need_bytes = n_cold_pages * sizeof(KvPage4K);
        if (need_bytes > registered_cold_bytes) return nil;
        for (size_t i = 0; i < registered_cold_ptrs.size(); ++i) {
            if (registered_cold_ptrs[i] == ptr) {
                return registered_cold_bufs[i];
            }
        }
        return nil;
    }

    bool ensure_batch_buffers(size_t B) {
        if (B <= batch_cap && h_buf) return true;
        const size_t new_cap = std::max(B, std::max<size_t>(batch_cap * 2, 1));
        @autoreleasepool {
            auto alloc_f = [&](size_t elems) -> id<MTLBuffer> {
                const size_t bytes = std::max<size_t>(elems * sizeof(float), 256);
                return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            };
            id<MTLBuffer> nh = alloc_f(new_cap * cfg.d_model);
            id<MTLBuffer> nn = alloc_f(new_cap * cfg.d_model);
            id<MTLBuffer> nq = alloc_f(new_cap * q_dim);
            id<MTLBuffer> nk = alloc_f(new_cap * lay.kv_dim);
            id<MTLBuffer> nv = alloc_f(new_cap * lay.kv_dim);
            id<MTLBuffer> na = alloc_f(new_cap * q_dim);
            id<MTLBuffer> np = alloc_f(new_cap * cfg.d_model);
            id<MTLBuffer> ng = alloc_f(new_cap * cfg.ffn_dim);
            id<MTLBuffer> nu = alloc_f(new_cap * cfg.ffn_dim);
            id<MTLBuffer> npos = [device newBufferWithLength:std::max<size_t>(new_cap * sizeof(uint32_t), 256)
                                                   options:MTLResourceStorageModeShared];
            if (!nh || !nn || !nq || !nk || !nv || !na || !np || !ng || !nu || !npos) {
                return false;
            }
            h_buf = nh;
            norm_buf = nn;
            q_buf = nq;
            k_tmp_buf = nk;
            v_tmp_buf = nv;
            attn_out_buf = na;
            proj_buf = np;
            gate_buf = ng;
            up_buf = nu;
            positions_buf = npos;
            batch_cap = new_cap;
            return true;
        }
    }

    void ensure_sink_capacity(uint32_t l, size_t n_sinks) {
        if (n_sinks <= sink_cap[l] && sink_pages_buf[l]) return;
        const size_t new_cap = std::max<size_t>(n_sinks, std::max<size_t>(sink_cap[l] * 2, 4));
        @autoreleasepool {
            id<MTLBuffer> np = [device newBufferWithLength:new_cap * sizeof(KvPage4K)
                                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> nsk = [device newBufferWithLength:new_cap * lay.n_kv_heads * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> nsv = [device newBufferWithLength:new_cap * lay.n_kv_heads * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
            if (!np || !nsk || !nsv) {
                throw std::runtime_error("Metal failed to allocate sink KV buffers");
            }
            if (gpu_sink_count[l] > 0 && sink_pages_buf[l]) {
                std::memcpy([np contents], [sink_pages_buf[l] contents], gpu_sink_count[l] * sizeof(KvPage4K));
                std::memcpy([nsk contents], [sink_scale_k_buf[l] contents], gpu_sink_count[l] * lay.n_kv_heads * sizeof(float));
                std::memcpy([nsv contents], [sink_scale_v_buf[l] contents], gpu_sink_count[l] * lay.n_kv_heads * sizeof(float));
            }
            sink_pages_buf[l] = np;
            sink_scale_k_buf[l] = nsk;
            sink_scale_v_buf[l] = nsv;
            sink_cap[l] = new_cap;
        }
    }

    void ensure_hot_capacity(uint32_t l, size_t needed_tokens) {
        if (needed_tokens <= hot_cap[l] && hot_k_buf[l]) return;
        const size_t new_cap = std::max<size_t>(needed_tokens, std::max<size_t>(hot_cap[l] * 2, 64));
        const size_t KD = lay.kv_dim;
        const size_t bytes = new_cap * KD * sizeof(float);
        @autoreleasepool {
            id<MTLBuffer> nk = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> nv = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!nk || !nv) {
                throw std::runtime_error("Metal failed to allocate hot KV buffers");
            }
            if (gpu_hot_count[l] > 0 && hot_k_buf[l]) {
                const size_t old_cap = hot_cap[l];
                const size_t head = gpu_hot_head[l];
                const size_t cnt = gpu_hot_count[l];
                const size_t first_toks = std::min(cnt, old_cap - head);
                const size_t second_toks = cnt - first_toks;
                float* dst_k = static_cast<float*>([nk contents]);
                float* dst_v = static_cast<float*>([nv contents]);
                const float* src_k = static_cast<const float*>([hot_k_buf[l] contents]);
                const float* src_v = static_cast<const float*>([hot_v_buf[l] contents]);
                std::memcpy(dst_k, src_k + head * KD, first_toks * KD * sizeof(float));
                std::memcpy(dst_v, src_v + head * KD, first_toks * KD * sizeof(float));
                if (second_toks > 0) {
                    std::memcpy(dst_k + first_toks * KD, src_k, second_toks * KD * sizeof(float));
                    std::memcpy(dst_v + first_toks * KD, src_v, second_toks * KD * sizeof(float));
                }
            }
            hot_k_buf[l] = nk;
            hot_v_buf[l] = nv;
            hot_cap[l] = new_cap;
            gpu_hot_head[l] = 0;
        }
    }

    void ensure_cold_capacity(size_t n_cold) {
        if (n_cold <= cold_cap && cold_pages_buf) return;
        const size_t new_cap = std::max<size_t>(n_cold, std::max<size_t>(cold_cap * 2, 1));
        @autoreleasepool {
            id<MTLBuffer> np = [device newBufferWithLength:new_cap * sizeof(KvPage4K)
                                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> nsk = [device newBufferWithLength:new_cap * lay.n_kv_heads * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> nsv = [device newBufferWithLength:new_cap * lay.n_kv_heads * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
            if (!np || !nsk || !nsv) {
                throw std::runtime_error("Metal failed to allocate cold staging buffers");
            }
            cold_pages_buf = np;
            cold_scale_k_buf = nsk;
            cold_scale_v_buf = nsv;
            cold_cap = new_cap;
        }
    }

    void sync_layer_hot_if_needed(uint32_t l,
                                  const std::vector<float>& layer_hot_k,
                                  const std::vector<float>& layer_hot_v,
                                  size_t hot_head_tok,
                                  size_t extra_tokens) {
        const size_t total_toks = layer_hot_k.size() / lay.kv_dim;
        if (hot_head_tok > total_toks || layer_hot_v.size() != layer_hot_k.size()) {
            throw std::invalid_argument("Invalid hot KV vector sizes for Metal sync");
        }
        const size_t n_hot = total_toks - hot_head_tok;
        ensure_hot_capacity(l, n_hot + extra_tokens);
        if (gpu_hot_count[l] != n_hot) {
            if (n_hot > 0) {
                const size_t off = hot_head_tok * lay.kv_dim;
                const size_t bytes = n_hot * lay.kv_dim * sizeof(float);
                std::memcpy([hot_k_buf[l] contents], layer_hot_k.data() + off, bytes);
                std::memcpy([hot_v_buf[l] contents], layer_hot_v.data() + off, bytes);
            }
            gpu_hot_count[l] = n_hot;
            gpu_hot_head[l] = 0;
        }
    }

    size_t prepare_hot_write(uint32_t l,
                             const std::vector<float>& layer_hot_k,
                             const std::vector<float>& layer_hot_v,
                             size_t hot_head_tok,
                             size_t write_tokens) {
        sync_layer_hot_if_needed(l, layer_hot_k, layer_hot_v, hot_head_tok, write_tokens);
        const size_t cap = hot_cap[l];
        const size_t n_hot = gpu_hot_count[l];
        size_t write_idx = (gpu_hot_head[l] + n_hot) % cap;
        if (write_tokens > 1 && write_idx + write_tokens > cap) {
            // Since n_hot + write_tokens <= cap and write_idx + write_tokens > cap,
            // gpu_hot_head[l] + n_hot < cap, so existing tokens are contiguous.
            if (n_hot > 0) {
                const size_t KD = lay.kv_dim;
                float* k_ptr = static_cast<float*>([hot_k_buf[l] contents]);
                float* v_ptr = static_cast<float*>([hot_v_buf[l] contents]);
                std::memmove(k_ptr, k_ptr + gpu_hot_head[l] * KD, n_hot * KD * sizeof(float));
                std::memmove(v_ptr, v_ptr + gpu_hot_head[l] * KD, n_hot * KD * sizeof(float));
            }
            gpu_hot_head[l] = 0;
            write_idx = n_hot;
        }
        return write_idx;
    }

    void encode_rms_norm(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x_b, uint32_t in_off,
                         const GpuTensorRef& w,
                         id<MTLBuffer> y_b, uint32_t out_off,
                         uint32_t B, uint32_t n) {
        RmsNormParams p{n, cfg.rms_eps, w.type, w.byte_offset, in_off, out_off};
        [enc setComputePipelineState:pso_rms_norm];
        [enc setBuffer:x_b offset:0 atIndex:0];
        [enc setBuffer:weights_buf offset:0 atIndex:1];
        [enc setBuffer:y_b offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_fused_add_rms_norm(id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> x_b, uint32_t x_off,
                                   id<MTLBuffer> res_b, uint32_t res_off,
                                   const GpuTensorRef& w,
                                   id<MTLBuffer> y_b, uint32_t out_off,
                                   uint32_t B, uint32_t n) {
        FusedAddRmsParams p{n, cfg.rms_eps, w.type, w.byte_offset, x_off, res_off, out_off};
        [enc setComputePipelineState:pso_fused_add_rms];
        [enc setBuffer:x_b offset:0 atIndex:0];
        [enc setBuffer:res_b offset:0 atIndex:1];
        [enc setBuffer:weights_buf offset:0 atIndex:2];
        [enc setBuffer:y_b offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_ffn_gate_up_swiglu(id<MTLComputeCommandEncoder> enc,
                                   const GpuTensorRef& w_gate,
                                   const GpuTensorRef& w_up,
                                   id<MTLBuffer> x_b, uint32_t x_off,
                                   uint32_t B,
                                   id<MTLBuffer> gate_out_b, uint32_t out_off,
                                   id<MTLBuffer> up_scratch_b,
                                   bool concurrent = false) {
        if (B == 1u && w_gate.type == w_up.type) {
            id<MTLComputePipelineState> pso = get_gemv_gate_up_pso(w_gate.type);
            if (!pso) throw std::runtime_error("Metal gemv_gate_up_swiglu PSO failed");
            GateUpParams p{w_gate.byte_offset, w_up.byte_offset, w_gate.type, w_up.type,
                           w_gate.rows, w_gate.cols, w_gate.row_bytes, w_up.row_bytes,
                           1u, x_off, out_off};
            [enc setComputePipelineState:pso];
            [enc setBuffer:weights_buf offset:0 atIndex:0];
            [enc setBuffer:x_b offset:0 atIndex:1];
            [enc setBuffer:gate_out_b offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (B >= 8u) {
            id<MTLComputePipelineState> pso = get_gemm_gate_up_pso(w_gate.type, w_up.type);
            if (!pso) throw std::runtime_error("Metal gemm_gate_up_swiglu PSO failed");
            GateUpParams p{w_gate.byte_offset, w_up.byte_offset, w_gate.type, w_up.type,
                           w_gate.rows, w_gate.cols, w_gate.row_bytes, w_up.row_bytes,
                           B, x_off, out_off};
            [enc setComputePipelineState:pso];
            [enc setBuffer:weights_buf offset:0 atIndex:0];
            [enc setBuffer:x_b offset:0 atIndex:1];
            [enc setBuffer:gate_out_b offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + 63u) / 64u, (B + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_matmul(enc, w_gate, nullptr, x_b, x_off, B, gate_out_b, out_off);
            encode_matmul(enc, w_up, nullptr, x_b, x_off, B, up_scratch_b, 0);
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_swiglu(enc, gate_out_b, up_scratch_b, gate_out_b, B * w_gate.rows);
        }
    }

    void encode_matmul(id<MTLComputeCommandEncoder> enc,
                       const GpuTensorRef& w, const GpuTensorRef* b,
                       id<MTLBuffer> x_b, uint32_t x_off,
                       uint32_t batch_size,
                       id<MTLBuffer> y_b, uint32_t y_off) {
        MatParams p{};
        p.w_byte_offset = w.byte_offset;
        p.bias_byte_offset = (b && b->valid) ? b->byte_offset : 0;
        p.w_type = w.type;
        p.rows = w.rows;
        p.cols = w.cols;
        p.row_bytes = w.row_bytes;
        p.has_bias = (b && b->valid) ? 1u : 0u;
        p.bias_type = (b && b->valid) ? b->type : 0u;
        p.batch_size = batch_size;
        p.x_offset = x_off;
        p.y_offset = y_off;

        id<MTLBuffer> bbuf = (b && b->valid) ? weights_buf : dummy_buf;
        if (batch_size == 1u) {
            id<MTLComputePipelineState> pso = get_gemv_pso(w.type);
            if (!pso) throw std::runtime_error("Metal gemv PSO failed");
            [enc setComputePipelineState:pso];
            [enc setBuffer:weights_buf offset:0 atIndex:0];
            [enc setBuffer:x_b offset:0 atIndex:1];
            [enc setBuffer:y_b offset:0 atIndex:2];
            [enc setBuffer:bbuf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (batch_size <= 7u) {
            id<MTLComputePipelineState> pso = get_gemv_small_pso(w.type);
            if (!pso) throw std::runtime_error("Metal gemv_small PSO failed");
            [enc setComputePipelineState:pso];
            [enc setBuffer:weights_buf offset:0 atIndex:0];
            [enc setBuffer:x_b offset:0 atIndex:1];
            [enc setBuffer:y_b offset:0 atIndex:2];
            [enc setBuffer:bbuf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso = get_matbatch_pso(w.type);
            if (!pso) throw std::runtime_error("Metal matbatch PSO failed");
            [enc setComputePipelineState:pso];
            [enc setBuffer:weights_buf offset:0 atIndex:0];
            [enc setBuffer:x_b offset:0 atIndex:1];
            [enc setBuffer:y_b offset:0 atIndex:2];
            [enc setBuffer:bbuf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63u) / 64u, (batch_size + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_rope(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> v_b, uint32_t v_off,
                     uint32_t B, uint32_t n_heads, uint32_t head_dim,
                     uint32_t start_pos, bool use_pos_buf) {
        RopeParams p{n_heads, head_dim, B, start_pos, use_pos_buf ? 1u : 0u,
                     cfg.rope_theta, cfg.rope_neox ? 1u : 0u, v_off};
        const uint32_t total = B * n_heads * (head_dim / 2u);
        [enc setComputePipelineState:pso_rope];
        [enc setBuffer:v_b offset:0 atIndex:0];
        [enc setBuffer:(use_pos_buf ? positions_buf : dummy_buf) offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_swiglu(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> g_b, id<MTLBuffer> u_b, id<MTLBuffer> out_b, uint32_t n) {
        SwiGluParams p{n};
        [enc setComputePipelineState:pso_swiglu];
        [enc setBuffer:g_b offset:0 atIndex:0];
        [enc setBuffer:u_b offset:0 atIndex:1];
        [enc setBuffer:out_b offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_vec_add(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> dst_b, uint32_t dst_off,
                        id<MTLBuffer> src_b, uint32_t src_off, uint32_t n) {
        VecAddParams p{n, dst_off, src_off};
        [enc setComputePipelineState:pso_vec_add];
        [enc setBuffer:dst_b offset:0 atIndex:0];
        [enc setBuffer:src_b offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_gqa_attention(id<MTLComputeCommandEncoder> enc,
                              uint32_t l,
                              id<MTLBuffer> q_b,
                              size_t n_cold,
                              id<MTLBuffer> c_pages, id<MTLBuffer> c_sk, id<MTLBuffer> c_sv,
                              size_t n_hot_base,
                              uint32_t B,
                              bool causal_prefill,
                              id<MTLBuffer> out_b,
                              id<MTLBuffer> c_mask = nil,
                              uint32_t cold_mask_words = 0u,
                              bool concurrent = false) {
        GqaAttnParams p{};
        p.n_heads = lay.n_heads;
        p.n_kv_heads = lay.n_kv_heads;
        p.head_dim = lay.head_dim;
        p.kv_dim = lay.kv_dim;
        p.group_size = lay.group_size;
        p.tokens_per_page = lay.tokens_per_page;
        p.n_sinks = static_cast<uint32_t>(gpu_sink_count[l]);
        p.n_cold = static_cast<uint32_t>(n_cold);
        p.n_hot_base = static_cast<uint32_t>(n_hot_base);
        p.batch_size = B;
        p.causal_prefill = causal_prefill ? 1u : 0u;
        p.inv_sqrt_hd = inv_sqrt_hd;
        p.use_cold_mask = (c_mask != nil && cold_mask_words > 0u) ? 1u : 0u;
        p.cold_mask_words = cold_mask_words;
        p.hot_head = static_cast<uint32_t>(gpu_hot_head[l]);
        p.hot_cap = static_cast<uint32_t>(std::max<size_t>(hot_cap[l], 1));
        p.n_splits = 1u;

        const bool has_sinks = gpu_sink_count[l] > 0 && sink_pages_buf[l] != nil;
        const bool has_cold = n_cold > 0 && c_pages != nil;
        const size_t total_kv =
            static_cast<size_t>(p.n_sinks) * lay.tokens_per_page +
            n_cold * lay.tokens_per_page +
            n_hot_base;

        if (B == 1u && total_kv >= 256u && ensure_attn_split_capacity()) {
            const bool use_group = (lay.head_dim <= 128u && lay.group_size <= 8u);
            uint32_t target_splits = use_group
                ? std::max<uint32_t>(4u, (64u + lay.n_kv_heads - 1u) / lay.n_kv_heads)
                : std::max<uint32_t>(4u, (128u + lay.n_heads - 1u) / lay.n_heads);
            const uint32_t min_toks_per_split = use_group ? 16u : 32u;
            const uint32_t max_by_len = std::max<uint32_t>(
                1u, static_cast<uint32_t>(total_kv / min_toks_per_split));
            const uint32_t n_splits = std::min<uint32_t>({kMaxAttentionSplits, target_splits, max_by_len});
            if (n_splits >= 2u) {
                p.n_splits = n_splits;
                [enc setComputePipelineState:(use_group ? pso_gqa_split_kv_group : pso_gqa_split_kv)];
                [enc setBuffer:q_b offset:0 atIndex:0];
                [enc setBuffer:(has_sinks ? sink_pages_buf[l] : dummy_buf) offset:0 atIndex:1];
                [enc setBuffer:(has_sinks ? sink_scale_k_buf[l] : dummy_buf) offset:0 atIndex:2];
                [enc setBuffer:(has_sinks ? sink_scale_v_buf[l] : dummy_buf) offset:0 atIndex:3];
                [enc setBuffer:(has_cold ? c_pages : dummy_buf) offset:0 atIndex:4];
                [enc setBuffer:(has_cold ? c_sk : dummy_buf) offset:0 atIndex:5];
                [enc setBuffer:(has_cold ? c_sv : dummy_buf) offset:0 atIndex:6];
                [enc setBuffer:(hot_k_buf[l] ? hot_k_buf[l] : dummy_buf) offset:0 atIndex:7];
                [enc setBuffer:(hot_v_buf[l] ? hot_v_buf[l] : dummy_buf) offset:0 atIndex:8];
                [enc setBuffer:attn_split_ml_buf offset:0 atIndex:9];
                [enc setBuffer:attn_split_out_buf offset:0 atIndex:10];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc setBuffer:(p.use_cold_mask ? c_mask : dummy_buf) offset:0 atIndex:12];
                const uint32_t grid_x = use_group ? lay.n_kv_heads : lay.n_heads;
                [enc dispatchThreadgroups:MTLSizeMake(grid_x, n_splits, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:pso_gqa_split_reduce];
                [enc setBuffer:attn_split_ml_buf offset:0 atIndex:0];
                [enc setBuffer:attn_split_out_buf offset:0 atIndex:1];
                [enc setBuffer:out_b offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(lay.n_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                return;
            }
        }

        [enc setComputePipelineState:pso_gqa_attn];
        [enc setBuffer:q_b offset:0 atIndex:0];
        [enc setBuffer:(has_sinks ? sink_pages_buf[l] : dummy_buf) offset:0 atIndex:1];
        [enc setBuffer:(has_sinks ? sink_scale_k_buf[l] : dummy_buf) offset:0 atIndex:2];
        [enc setBuffer:(has_sinks ? sink_scale_v_buf[l] : dummy_buf) offset:0 atIndex:3];
        [enc setBuffer:(has_cold ? c_pages : dummy_buf) offset:0 atIndex:4];
        [enc setBuffer:(has_cold ? c_sk : dummy_buf) offset:0 atIndex:5];
        [enc setBuffer:(has_cold ? c_sv : dummy_buf) offset:0 atIndex:6];
        [enc setBuffer:(hot_k_buf[l] ? hot_k_buf[l] : dummy_buf) offset:0 atIndex:7];
        [enc setBuffer:(hot_v_buf[l] ? hot_v_buf[l] : dummy_buf) offset:0 atIndex:8];
        [enc setBuffer:out_b offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc setBuffer:(p.use_cold_mask ? c_mask : dummy_buf) offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(lay.n_heads, B, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_transformer_layer(id<MTLComputeCommandEncoder> enc,
                                  uint32_t l,
                                  uint32_t B,
                                  uint32_t pos,
                                  bool causal_prefill,
                                  size_t n_cold,
                                  id<MTLBuffer> c_pages, id<MTLBuffer> c_sk, id<MTLBuffer> c_sv,
                                  size_t n_hot_before,
                                  bool norm_already_computed = false,
                                  const GpuTensorRef* next_norm_ref = nullptr,
                                  id<MTLBuffer> c_mask = nil,
                                  uint32_t cold_mask_words = 0u,
                                  bool concurrent = false) {
        const GpuLayerRefs& lr = layers[l];
        const size_t cap = std::max<size_t>(hot_cap[l], 1);
        const uint32_t write_idx = static_cast<uint32_t>((gpu_hot_head[l] + n_hot_before) % cap);
        const uint32_t kv_off = write_idx * lay.kv_dim;
        const size_t n_hot_attn = causal_prefill ? n_hot_before : (n_hot_before + 1);

        if (!norm_already_computed) {
            encode_rms_norm(enc, h_buf, 0, lr.attn_norm, norm_buf, 0, B, cfg.d_model);
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        encode_matmul(enc, lr.wq, lr.bq.valid ? &lr.bq : nullptr, norm_buf, 0, B, q_buf, 0);
        encode_matmul(enc, lr.wk, lr.bk.valid ? &lr.bk : nullptr, norm_buf, 0, B, hot_k_buf[l], kv_off);
        encode_matmul(enc, lr.wv, lr.bv.valid ? &lr.bv : nullptr, norm_buf, 0, B, hot_v_buf[l], kv_off);
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_rope(enc, q_buf, 0, B, lay.n_heads, lay.head_dim, pos, false);
        encode_rope(enc, hot_k_buf[l], kv_off, B, lay.n_kv_heads, lay.head_dim, pos, false);
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_gqa_attention(enc, l, q_buf, n_cold, c_pages, c_sk, c_sv, n_hot_attn, B,
                             causal_prefill, attn_out_buf, c_mask, cold_mask_words, concurrent);
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_matmul(enc, lr.wo, nullptr, attn_out_buf, 0, B, proj_buf, 0);
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_fused_add_rms_norm(enc, h_buf, 0, proj_buf, 0, lr.ffn_norm, norm_buf, 0, B, cfg.d_model);
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_ffn_gate_up_swiglu(enc, lr.w_gate, lr.w_up, norm_buf, 0, B, gate_buf, 0, up_buf, concurrent);
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_matmul(enc, lr.w_down, nullptr, gate_buf, 0, B, proj_buf, 0);
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (next_norm_ref != nullptr) {
            encode_fused_add_rms_norm(enc, h_buf, 0, proj_buf, 0, *next_norm_ref, norm_buf, 0, B, cfg.d_model);
        } else {
            encode_vec_add(enc, h_buf, 0, proj_buf, 0, B * cfg.d_model);
        }
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void commit_and_wait(id<MTLCommandBuffer> cmd) {
        active_cmd = cmd;
        [cmd commit];
        [cmd waitUntilCompleted];
        active_cmd = nil;
        if ([cmd status] == MTLCommandBufferStatusError) {
            std::string msg = [cmd error] ? [[[cmd error] localizedDescription] UTF8String] : "unknown Metal error";
            throw std::runtime_error("Metal command buffer error: " + msg);
        }
    }
};

MetalLlmBackend::MetalLlmBackend() : impl_(std::make_unique<Impl>()) {}

MetalLlmBackend::~MetalLlmBackend() {
    if (impl_) {
        @autoreleasepool {
            impl_->shutdown();
            impl_.reset();
        }
    }
}

MetalLlmBackend::MetalLlmBackend(MetalLlmBackend&&) noexcept = default;
MetalLlmBackend& MetalLlmBackend::operator=(MetalLlmBackend&&) noexcept = default;

bool MetalLlmBackend::is_hardware_available(std::string* out_device_name) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        if (out_device_name) {
            *out_device_name = std::string([[dev name] UTF8String]);
        }
        return true;
    }
}

bool MetalLlmBackend::supports_tensor_type(GgmlType t) {
    return is_supported_type_id(static_cast<uint32_t>(t));
}

bool MetalLlmBackend::init(const GgufModel& model,
                           const KvPageLayout& lay,
                           int n_gpu_layers,
                           size_t max_hot_tokens,
                           size_t top_k_pages,
                           size_t max_batch_size,
                           const void* mmap_base,
                           size_t mmap_size) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    impl_->reset_model_buffers();
    if (n_gpu_layers == 0) return false;

    const ModelConfig& cfg = model.config();
    if (cfg.n_layers == 0 || cfg.d_model == 0 || cfg.ffn_dim == 0 ||
        lay.n_heads == 0 || lay.n_kv_heads == 0 || lay.head_dim == 0 ||
        lay.tokens_per_page == 0 || lay.kv_dim > 2048 ||
        (lay.head_dim % 32) != 0 || lay.head_dim > 256) {
        return false;
    }

    if (!impl_->ensure_context()) return false;

    uint32_t target_layers = (n_gpu_layers < 0)
                                 ? cfg.n_layers
                                 : std::min<uint32_t>(static_cast<uint32_t>(n_gpu_layers), cfg.n_layers);

    auto valid_weight = [](const TensorView* tv) -> bool {
        uint32_t rb = 0;
        if (tv == nullptr || tv->data == nullptr || tv->ne0 == 0 || tv->ne1 == 0 ||
            tv->ne1 > std::numeric_limits<uint32_t>::max() ||
            !supports_tensor_type(tv->type) || !compute_row_bytes(tv->type, tv->ne0, &rb)) {
            return false;
        }
        const uint64_t need = static_cast<uint64_t>(rb) * tv->ne1;
        return tv->byte_size >= need;
    };
    auto valid_bias = [](const TensorView* tv) -> bool {
        if (!tv) return true;
        const uint32_t t = static_cast<uint32_t>(tv->type);
        uint32_t rb = 0;
        if ((t != 0u && t != 1u) || tv->data == nullptr || tv->ne0 == 0 ||
            tv->ne0 > std::numeric_limits<uint32_t>::max() ||
            !compute_row_bytes(tv->type, tv->ne0, &rb)) {
            return false;
        }
        return tv->byte_size >= rb;
    };

    uint32_t supported_prefix = 0;
    for (uint32_t l = 0; l < target_layers; ++l) {
        const LayerWeights& lw = model.layer(l);
        if (!valid_weight(lw.attn_norm) || !valid_weight(lw.wq) || !valid_bias(lw.bq) ||
            !valid_weight(lw.wk) || !valid_bias(lw.bk) || !valid_weight(lw.wv) || !valid_bias(lw.bv) ||
            !valid_weight(lw.wo) || !valid_weight(lw.ffn_norm) ||
            !valid_weight(lw.w_gate) || !valid_weight(lw.w_up) || !valid_weight(lw.w_down)) {
            break;
        }
        ++supported_prefix;
    }
    if (supported_prefix == 0) return false;
    target_layers = supported_prefix;

    const TensorView* tok_embd = model.token_embd();
    const bool use_tok_embd = valid_weight(tok_embd);
    const TensorView* out_norm = model.output_norm();
    const TensorView* out_head = model.output_head();
    const bool use_lm_head = (target_layers == cfg.n_layers &&
                              valid_weight(out_norm) && valid_weight(out_head) &&
                              cfg.vocab_size > 0);

    // Collect all needed tensors
    std::vector<const TensorView*> needed;
    needed.reserve(static_cast<size_t>(target_layers) * 12 + 3);
    for (uint32_t l = 0; l < target_layers; ++l) {
        const LayerWeights& lw = model.layer(l);
        needed.push_back(lw.attn_norm);
        needed.push_back(lw.wq);
        if (lw.bq) needed.push_back(lw.bq);
        needed.push_back(lw.wk);
        if (lw.bk) needed.push_back(lw.bk);
        needed.push_back(lw.wv);
        if (lw.bv) needed.push_back(lw.bv);
        needed.push_back(lw.wo);
        needed.push_back(lw.ffn_norm);
        needed.push_back(lw.w_gate);
        needed.push_back(lw.w_up);
        needed.push_back(lw.w_down);
    }
    if (use_tok_embd) {
        needed.push_back(tok_embd);
    }
    if (use_lm_head) {
        needed.push_back(out_norm);
        needed.push_back(out_head);
    }

    std::unordered_map<const void*, uint64_t> data_offsets;
    bool using_zero_copy = false;
    id<MTLBuffer> wbuf = nil;

    @autoreleasepool {
        const size_t page_size = static_cast<size_t>(::getpagesize());
        if (mmap_base != nullptr && mmap_size > 0 && page_size > 0 &&
            (reinterpret_cast<uintptr_t>(mmap_base) % page_size) == 0) {
            const uint8_t* m_beg = static_cast<const uint8_t*>(mmap_base);
            const uint8_t* m_end = m_beg + mmap_size;
            bool all_in_range = true;
            for (const TensorView* tv : needed) {
                const uint8_t* p = static_cast<const uint8_t*>(tv->data);
                if (p < m_beg || static_cast<size_t>(m_end - p) < tv->byte_size) {
                    all_in_range = false;
                    break;
                }
            }
            const size_t aligned_len = align_up(mmap_size, page_size);
            if (all_in_range && aligned_len <= [impl_->device maxBufferLength]) {
                wbuf = [impl_->device newBufferWithBytesNoCopy:const_cast<void*>(mmap_base)
                                                        length:aligned_len
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
                if (wbuf != nil) {
                    using_zero_copy = true;
                    for (const TensorView* tv : needed) {
                        const uint8_t* p = static_cast<const uint8_t*>(tv->data);
                        data_offsets[tv->data] = static_cast<uint64_t>(p - m_beg);
                    }
                }
            }
        }

        if (!using_zero_copy) {
            size_t total_packed = 0;
            std::vector<const TensorView*> unique_tensors;
            unique_tensors.reserve(needed.size());
            for (const TensorView* tv : needed) {
                if (data_offsets.find(tv->data) == data_offsets.end()) {
                    data_offsets[tv->data] = static_cast<uint64_t>(total_packed);
                    unique_tensors.push_back(tv);
                    total_packed = align_up(total_packed + tv->byte_size, 256);
                }
            }
            if (total_packed == 0 || total_packed > [impl_->device maxBufferLength]) {
                return false;
            }
            wbuf = [impl_->device newBufferWithLength:total_packed options:MTLResourceStorageModeShared];
            if (!wbuf) return false;
            uint8_t* dst_base = static_cast<uint8_t*>([wbuf contents]);
            for (const TensorView* tv : unique_tensors) {
                std::memcpy(dst_base + data_offsets[tv->data], tv->data, tv->byte_size);
            }
        }
    }

    auto make_ref = [&](const TensorView* tv) -> GpuTensorRef {
        GpuTensorRef r{};
        if (!tv) return r;
        r.valid = true;
        r.byte_offset = data_offsets.at(tv->data);
        r.type = static_cast<uint32_t>(tv->type);
        r.rows = static_cast<uint32_t>(tv->ne1);
        r.cols = static_cast<uint32_t>(tv->ne0);
        compute_row_bytes(tv->type, tv->ne0, &r.row_bytes);
        return r;
    };

    impl_->cfg = cfg;
    impl_->lay = lay;
    impl_->n_gpu_layers = target_layers;
    impl_->q_dim = lay.n_heads * lay.head_dim;
    impl_->inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(lay.head_dim));
    impl_->weights_buf = wbuf;
    impl_->zero_copy_weights = using_zero_copy;
    impl_->lm_head_gpu = use_lm_head;

    impl_->layers.resize(target_layers);
    for (uint32_t l = 0; l < target_layers; ++l) {
        const LayerWeights& lw = model.layer(l);
        impl_->layers[l] = GpuLayerRefs{
            make_ref(lw.attn_norm),
            make_ref(lw.wq), make_ref(lw.bq),
            make_ref(lw.wk), make_ref(lw.bk),
            make_ref(lw.wv), make_ref(lw.bv),
            make_ref(lw.wo),
            make_ref(lw.ffn_norm),
            make_ref(lw.w_gate),
            make_ref(lw.w_up),
            make_ref(lw.w_down)
        };
    }
    if (use_tok_embd) {
        impl_->token_embd_ref = make_ref(tok_embd);
    }
    if (use_lm_head) {
        impl_->output_norm_ref = make_ref(out_norm);
        impl_->output_head_ref = make_ref(out_head);
        if (!impl_->ensure_logits_capacity(1)) {
            impl_->reset_model_buffers();
            return false;
        }
    }

    const size_t init_batch = std::max<size_t>(max_batch_size, 1);
    if (!impl_->ensure_batch_buffers(init_batch)) {
        impl_->reset_model_buffers();
        return false;
    }

    const size_t init_hot = std::max<size_t>(max_hot_tokens, lay.tokens_per_page) + lay.tokens_per_page + init_batch;
    impl_->sink_pages_buf.assign(target_layers, nil);
    impl_->sink_scale_k_buf.assign(target_layers, nil);
    impl_->sink_scale_v_buf.assign(target_layers, nil);
    impl_->sink_cap.assign(target_layers, 0);
    impl_->gpu_sink_count.assign(target_layers, 0);
    impl_->hot_k_buf.assign(target_layers, nil);
    impl_->hot_v_buf.assign(target_layers, nil);
    impl_->hot_cap.assign(target_layers, 0);
    impl_->gpu_hot_head.assign(target_layers, 0);
    impl_->gpu_hot_count.assign(target_layers, 0);

    try {
        for (uint32_t l = 0; l < target_layers; ++l) {
            impl_->ensure_sink_capacity(l, 4);
            impl_->ensure_hot_capacity(l, init_hot);
        }
        impl_->ensure_cold_capacity(std::max<size_t>(top_k_pages, 1));
        if (!impl_->ensure_attn_split_capacity()) {
            impl_->reset_model_buffers();
            return false;
        }
    } catch (...) {
        impl_->reset_model_buffers();
        return false;
    }

    impl_->active = true;
    return true;
}

bool MetalLlmBackend::is_active() const { return impl_ && impl_->active; }
uint32_t MetalLlmBackend::gpu_layers() const { return impl_ ? impl_->n_gpu_layers : 0; }
bool MetalLlmBackend::lm_head_on_gpu() const { return impl_ && impl_->lm_head_gpu; }
std::string MetalLlmBackend::device_name() const { return impl_ ? impl_->dev_name : std::string{}; }
bool MetalLlmBackend::uses_zero_copy_weights() const { return impl_ && impl_->zero_copy_weights; }

void MetalLlmBackend::reset_kv() {
    if (!impl_ || !impl_->active) return;
    impl_->wait_active_cmd();
    for (uint32_t l = 0; l < impl_->n_gpu_layers; ++l) {
        impl_->gpu_sink_count[l] = 0;
        impl_->gpu_hot_head[l] = 0;
        impl_->gpu_hot_count[l] = 0;
    }
}

void MetalLlmBackend::sync_kv_cache(const std::vector<std::vector<KvPage4K>>& hot_sink,
                                    const std::vector<std::vector<float>>& sink_scale_k,
                                    const std::vector<std::vector<float>>& sink_scale_v,
                                    const std::vector<std::vector<float>>& hot_k,
                                    const std::vector<std::vector<float>>& hot_v,
                                    size_t hot_head_tok) {
    if (!impl_ || !impl_->active) return;
    impl_->wait_active_cmd();

    const uint32_t L = impl_->n_gpu_layers;
    const size_t NKH = impl_->lay.n_kv_heads;
    const size_t KD = impl_->lay.kv_dim;

    for (uint32_t l = 0; l < L; ++l) {
        const size_t n_sinks = (l < hot_sink.size()) ? hot_sink[l].size() : 0;
        impl_->ensure_sink_capacity(l, std::max<size_t>(n_sinks, 1));
        if (n_sinks > 0) {
            std::memcpy([impl_->sink_pages_buf[l] contents], hot_sink[l].data(), n_sinks * sizeof(KvPage4K));
            if (l < sink_scale_k.size() && sink_scale_k[l].size() >= n_sinks * NKH) {
                std::memcpy([impl_->sink_scale_k_buf[l] contents], sink_scale_k[l].data(), n_sinks * NKH * sizeof(float));
            }
            if (l < sink_scale_v.size() && sink_scale_v[l].size() >= n_sinks * NKH) {
                std::memcpy([impl_->sink_scale_v_buf[l] contents], sink_scale_v[l].data(), n_sinks * NKH * sizeof(float));
            }
        }
        impl_->gpu_sink_count[l] = n_sinks;

        if (l < hot_k.size() && l < hot_v.size()) {
            const size_t total_toks = hot_k[l].size() / KD;
            const size_t n_hot = (total_toks > hot_head_tok) ? (total_toks - hot_head_tok) : 0;
            impl_->ensure_hot_capacity(l, std::max<size_t>(n_hot, 1));
            if (n_hot > 0) {
                const size_t off = hot_head_tok * KD;
                const size_t bytes = n_hot * KD * sizeof(float);
                std::memcpy([impl_->hot_k_buf[l] contents], hot_k[l].data() + off, bytes);
                std::memcpy([impl_->hot_v_buf[l] contents], hot_v[l].data() + off, bytes);
            }
            impl_->gpu_hot_head[l] = 0;
            impl_->gpu_hot_count[l] = n_hot;
        } else {
            impl_->gpu_hot_head[l] = 0;
            impl_->gpu_hot_count[l] = 0;
        }
    }
}

bool MetalLlmBackend::sync_kv_delta(const std::vector<std::vector<KvPage4K>>& hot_sink,
                                    const std::vector<std::vector<float>>& sink_scale_k,
                                    const std::vector<std::vector<float>>& sink_scale_v,
                                    size_t prev_sinks,
                                    size_t evicted_hot_tokens) {
    if (!impl_ || !impl_->active) return true;
    impl_->wait_active_cmd();

    const uint32_t L = impl_->n_gpu_layers;
    const size_t NKH = impl_->lay.n_kv_heads;
    if (hot_sink.size() < L || sink_scale_k.size() < L || sink_scale_v.size() < L) {
        return false;
    }
    for (uint32_t l = 0; l < L; ++l) {
        if (impl_->gpu_sink_count[l] != prev_sinks ||
            hot_sink[l].size() < prev_sinks ||
            evicted_hot_tokens > impl_->gpu_hot_count[l]) {
            return false;
        }
        const size_t new_sinks = hot_sink[l].size();
        if (sink_scale_k[l].size() < new_sinks * NKH || sink_scale_v[l].size() < new_sinks * NKH) {
            return false;
        }
    }

    for (uint32_t l = 0; l < L; ++l) {
        const size_t new_sinks = hot_sink[l].size();
        if (new_sinks > prev_sinks) {
            const size_t add_sinks = new_sinks - prev_sinks;
            impl_->ensure_sink_capacity(l, new_sinks);
            std::memcpy(static_cast<KvPage4K*>([impl_->sink_pages_buf[l] contents]) + prev_sinks,
                        hot_sink[l].data() + prev_sinks,
                        add_sinks * sizeof(KvPage4K));
            std::memcpy(static_cast<float*>([impl_->sink_scale_k_buf[l] contents]) + prev_sinks * NKH,
                        sink_scale_k[l].data() + prev_sinks * NKH,
                        add_sinks * NKH * sizeof(float));
            std::memcpy(static_cast<float*>([impl_->sink_scale_v_buf[l] contents]) + prev_sinks * NKH,
                        sink_scale_v[l].data() + prev_sinks * NKH,
                        add_sinks * NKH * sizeof(float));
            impl_->gpu_sink_count[l] = new_sinks;
        }
        if (evicted_hot_tokens > 0) {
            const size_t cap = std::max<size_t>(impl_->hot_cap[l], 1);
            impl_->gpu_hot_count[l] -= evicted_hot_tokens;
            if (impl_->gpu_hot_count[l] == 0) {
                impl_->gpu_hot_head[l] = 0;
            } else {
                impl_->gpu_hot_head[l] = (impl_->gpu_hot_head[l] + evicted_hot_tokens) % cap;
            }
        }
    }
    return true;
}

void MetalLlmBackend::rollback_hot_tail(size_t drop_tokens) {
    if (!impl_ || !impl_->active || drop_tokens == 0) return;
    impl_->wait_active_cmd();
    for (uint32_t l = 0; l < impl_->n_gpu_layers; ++l) {
        if (drop_tokens < impl_->gpu_hot_count[l]) {
            impl_->gpu_hot_count[l] -= drop_tokens;
        } else {
            impl_->gpu_hot_count[l] = 0;
            impl_->gpu_hot_head[l] = 0;
        }
    }
}

bool MetalLlmBackend::register_cold_slots(const KvPage4K* const* slot_ptrs, size_t n_slots, size_t bytes_per_slot) {
    unregister_cold_slots();
    if (!impl_ || !impl_->active || !slot_ptrs || n_slots == 0 || bytes_per_slot == 0) {
        return false;
    }
    const size_t page_size = static_cast<size_t>(::getpagesize());
    if (page_size == 0) return false;
    const size_t aligned_len = align_up(bytes_per_slot, page_size);
    if (aligned_len > [impl_->device maxBufferLength]) {
        return false;
    }
    @autoreleasepool {
        std::vector<id<MTLBuffer>> bufs;
        std::vector<const KvPage4K*> ptrs;
        bufs.reserve(n_slots);
        ptrs.reserve(n_slots);
        for (size_t s = 0; s < n_slots; ++s) {
            const KvPage4K* p = slot_ptrs[s];
            if (!p || (reinterpret_cast<uintptr_t>(p) % page_size) != 0) {
                return false;
            }
            id<MTLBuffer> b = [impl_->device newBufferWithBytesNoCopy:const_cast<KvPage4K*>(p)
                                                              length:aligned_len
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil];
            if (!b) return false;
            bufs.push_back(b);
            ptrs.push_back(p);
        }
        impl_->registered_cold_bufs = std::move(bufs);
        impl_->registered_cold_ptrs = std::move(ptrs);
        impl_->registered_cold_bytes = bytes_per_slot;
        return true;
    }
}

void MetalLlmBackend::unregister_cold_slots() {
    if (!impl_) return;
    impl_->wait_active_cmd();
    impl_->registered_cold_bufs.clear();
    impl_->registered_cold_ptrs.clear();
    impl_->registered_cold_bytes = 0;
}

void MetalLlmBackend::eval_decode_no_cold(uint32_t pos,
                                          float* h_inout,
                                          std::vector<std::vector<float>>& hot_k,
                                          std::vector<std::vector<float>>& hot_v,
                                          size_t hot_head_tok,
                                          float* logits_out_opt) {
    if (!impl_ || !impl_->active) {
        throw std::runtime_error("MetalLlmBackend::eval_decode_no_cold called while inactive");
    }
    impl_->wait_active_cmd();
    const uint32_t L = impl_->n_gpu_layers;
    const uint32_t D = impl_->cfg.d_model;
    const uint32_t KD = impl_->lay.kv_dim;
    if (hot_k.size() < L || hot_v.size() < L) {
        throw std::invalid_argument("hot_k/hot_v layer count smaller than gpu_layers");
    }

    std::vector<size_t> n_hot_before(L, 0);
    std::vector<size_t> write_idx(L, 0);
    for (uint32_t l = 0; l < L; ++l) {
        write_idx[l] = impl_->prepare_hot_write(l, hot_k[l], hot_v[l], hot_head_tok, 1);
        n_hot_before[l] = impl_->gpu_hot_count[l];
    }

    std::memcpy([impl_->h_buf contents], h_inout, static_cast<size_t>(D) * sizeof(float));
    const bool do_lm = (logits_out_opt != nullptr && impl_->lm_head_gpu);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) throw std::runtime_error("Failed to create Metal commandBuffer");
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) throw std::runtime_error("Failed to create Metal computeCommandEncoder");

        for (uint32_t l = 0; l < L; ++l) {
            const GpuTensorRef* next_norm = (l + 1 < L)
                ? &impl_->layers[l + 1].attn_norm
                : (do_lm ? &impl_->output_norm_ref : nullptr);
            impl_->encode_transformer_layer(enc, l, 1, pos, false, 0, nil, nil, nil,
                                            n_hot_before[l], (l > 0), next_norm, nil, 0u, true);
        }
        if (do_lm) {
            impl_->encode_matmul(enc, impl_->output_head_ref, nullptr, impl_->norm_buf, 0, 1, impl_->logits_buf, 0);
        }

        [enc endEncoding];
        impl_->commit_and_wait(cmd);
    }

    std::memcpy(h_inout, [impl_->h_buf contents], static_cast<size_t>(D) * sizeof(float));
    if (do_lm) {
        std::memcpy(logits_out_opt, [impl_->logits_buf contents],
                    static_cast<size_t>(impl_->cfg.vocab_size) * sizeof(float));
    }

    for (uint32_t l = 0; l < L; ++l) {
        const size_t off = write_idx[l] * KD;
        const float* kp = static_cast<const float*>([impl_->hot_k_buf[l] contents]) + off;
        const float* vp = static_cast<const float*>([impl_->hot_v_buf[l] contents]) + off;
        hot_k[l].insert(hot_k[l].end(), kp, kp + KD);
        hot_v[l].insert(hot_v[l].end(), vp, vp + KD);
        impl_->gpu_hot_count[l] = n_hot_before[l] + 1;
    }
}

void MetalLlmBackend::eval_layer(uint32_t layer_idx,
                                 uint32_t pos,
                                 float* h_inout,
                                 const KvPage4K* cold_slot_pages,
                                 const float* cold_scale_k,
                                 const float* cold_scale_v,
                                 size_t n_cold_fetched,
                                 std::vector<float>& layer_hot_k,
                                 std::vector<float>& layer_hot_v,
                                 size_t hot_head_tok) {
    eval_layer_async(layer_idx, pos, h_inout, cold_slot_pages, cold_scale_k, cold_scale_v,
                     n_cold_fetched, layer_hot_k, layer_hot_v, hot_head_tok);
    eval_layer_wait(h_inout);
}

void MetalLlmBackend::eval_layer_async(uint32_t layer_idx,
                                       uint32_t pos,
                                       const float* h_in_opt,
                                       const KvPage4K* cold_slot_pages,
                                       const float* cold_scale_k,
                                       const float* cold_scale_v,
                                       size_t n_cold_fetched,
                                       std::vector<float>& layer_hot_k,
                                       std::vector<float>& layer_hot_v,
                                       size_t hot_head_tok) {
    if (!impl_ || !impl_->active) {
        throw std::runtime_error("MetalLlmBackend::eval_layer_async called while inactive");
    }
    if (layer_idx >= impl_->n_gpu_layers) {
        throw std::out_of_range("MetalLlmBackend::eval_layer_async layer_idx out of range");
    }
    if (impl_->async_pending) {
        eval_layer_wait(nullptr);
    }

    const uint32_t D = impl_->cfg.d_model;
    const uint32_t NKH = impl_->lay.n_kv_heads;

    const size_t write_idx = impl_->prepare_hot_write(layer_idx, layer_hot_k, layer_hot_v, hot_head_tok, 1);
    const size_t n_hot_before = impl_->gpu_hot_count[layer_idx];

    id<MTLBuffer> cold_buf = nil;
    if (n_cold_fetched > 0) {
        impl_->ensure_cold_capacity(n_cold_fetched);
        cold_buf = impl_->find_registered_cold_buf(cold_slot_pages, n_cold_fetched);
        if (!cold_buf) {
            std::memcpy([impl_->cold_pages_buf contents], cold_slot_pages, n_cold_fetched * sizeof(KvPage4K));
            cold_buf = impl_->cold_pages_buf;
        }
        std::memcpy([impl_->cold_scale_k_buf contents], cold_scale_k, n_cold_fetched * NKH * sizeof(float));
        std::memcpy([impl_->cold_scale_v_buf contents], cold_scale_v, n_cold_fetched * NKH * sizeof(float));
    }

    if (h_in_opt != nullptr) {
        std::memcpy([impl_->h_buf contents], h_in_opt, static_cast<size_t>(D) * sizeof(float));
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) throw std::runtime_error("Failed to create Metal commandBuffer");
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) throw std::runtime_error("Failed to create Metal computeCommandEncoder");

        impl_->encode_transformer_layer(
            enc, layer_idx, 1, pos, false, n_cold_fetched,
            n_cold_fetched ? cold_buf : nil,
            n_cold_fetched ? impl_->cold_scale_k_buf : nil,
            n_cold_fetched ? impl_->cold_scale_v_buf : nil,
            n_hot_before, false, nullptr, nil, 0u, true);

        [enc endEncoding];
        impl_->active_cmd = cmd;
        impl_->async_layer = layer_idx;
        impl_->async_hot_before = n_hot_before;
        impl_->async_write_idx = write_idx;
        impl_->async_hot_k = &layer_hot_k;
        impl_->async_hot_v = &layer_hot_v;
        impl_->async_pending = true;
        [cmd commit];
    }
}

void MetalLlmBackend::eval_layer_wait(float* h_out_opt) {
    if (!impl_ || !impl_->async_pending) return;

    id<MTLCommandBuffer> cmd = impl_->active_cmd;
    const uint32_t layer_idx = impl_->async_layer;
    const size_t n_hot_before = impl_->async_hot_before;
    const size_t write_idx = impl_->async_write_idx;
    std::vector<float>* hk = impl_->async_hot_k;
    std::vector<float>* hv = impl_->async_hot_v;

    if (cmd) {
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
            impl_->active_cmd = nil;
            impl_->async_pending = false;
            impl_->async_hot_k = nullptr;
            impl_->async_hot_v = nullptr;
            std::string msg = [cmd error] ? [[[cmd error] localizedDescription] UTF8String] : "unknown Metal error";
            throw std::runtime_error("Metal command buffer error: " + msg);
        }
    }
    impl_->active_cmd = nil;
    impl_->async_pending = false;
    impl_->async_hot_k = nullptr;
    impl_->async_hot_v = nullptr;

    const uint32_t D = impl_->cfg.d_model;
    const uint32_t KD = impl_->lay.kv_dim;
    if (h_out_opt != nullptr) {
        std::memcpy(h_out_opt, [impl_->h_buf contents], static_cast<size_t>(D) * sizeof(float));
    }
    if (hk != nullptr && hv != nullptr) {
        const size_t off = write_idx * KD;
        const float* kp = static_cast<const float*>([impl_->hot_k_buf[layer_idx] contents]) + off;
        const float* vp = static_cast<const float*>([impl_->hot_v_buf[layer_idx] contents]) + off;
        hk->insert(hk->end(), kp, kp + KD);
        hv->insert(hv->end(), vp, vp + KD);
    }
    impl_->gpu_hot_count[layer_idx] = n_hot_before + 1;
}

void MetalLlmBackend::eval_layer_batch(uint32_t layer_idx,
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
                                       size_t hot_head_tok) {
    if (B == 0) return;
    if (!impl_ || !impl_->active) {
        throw std::runtime_error("MetalLlmBackend::eval_layer_batch called while inactive");
    }
    if (layer_idx >= impl_->n_gpu_layers) {
        throw std::out_of_range("MetalLlmBackend::eval_layer_batch layer_idx out of range");
    }
    impl_->wait_active_cmd();
    if (!impl_->ensure_batch_buffers(B)) {
        throw std::runtime_error("Failed to grow Metal batch buffers");
    }

    const uint32_t D = impl_->cfg.d_model;
    const uint32_t KD = impl_->lay.kv_dim;
    const uint32_t NKH = impl_->lay.n_kv_heads;
    const uint32_t B_u32 = static_cast<uint32_t>(B);

    const size_t write_idx = impl_->prepare_hot_write(layer_idx, layer_hot_k, layer_hot_v, hot_head_tok, B);
    const size_t n_hot_before = impl_->gpu_hot_count[layer_idx];

    uint32_t mask_words = 0;
    id<MTLBuffer> mask_buf = nil;
    id<MTLBuffer> cold_buf = nil;
    if (n_cold_fetched > 0) {
        impl_->ensure_cold_capacity(n_cold_fetched);
        cold_buf = impl_->find_registered_cold_buf(cold_slot_pages, n_cold_fetched);
        if (!cold_buf) {
            std::memcpy([impl_->cold_pages_buf contents], cold_slot_pages, n_cold_fetched * sizeof(KvPage4K));
            cold_buf = impl_->cold_pages_buf;
        }
        std::memcpy([impl_->cold_scale_k_buf contents], cold_scale_k, n_cold_fetched * NKH * sizeof(float));
        std::memcpy([impl_->cold_scale_v_buf contents], cold_scale_v, n_cold_fetched * NKH * sizeof(float));
        if (row_cold_mask != nullptr) {
            mask_words = static_cast<uint32_t>((n_cold_fetched + 31) / 32);
            const size_t total_words = B * static_cast<size_t>(mask_words);
            if (!impl_->ensure_cold_mask_capacity(total_words)) {
                throw std::runtime_error("Metal failed to allocate cold mask buffer");
            }
            std::memcpy([impl_->cold_mask_buf contents], row_cold_mask, total_words * sizeof(uint32_t));
            mask_buf = impl_->cold_mask_buf;
        }
    }

    std::memcpy([impl_->h_buf contents], h_batch_inout, B * static_cast<size_t>(D) * sizeof(float));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) throw std::runtime_error("Failed to create Metal commandBuffer");
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) throw std::runtime_error("Failed to create Metal computeCommandEncoder");

        impl_->encode_transformer_layer(
            enc, layer_idx, B_u32, start_pos, true, n_cold_fetched,
            n_cold_fetched ? cold_buf : nil,
            n_cold_fetched ? impl_->cold_scale_k_buf : nil,
            n_cold_fetched ? impl_->cold_scale_v_buf : nil,
            n_hot_before, false, nullptr, mask_buf, mask_words, true);

        [enc endEncoding];
        impl_->commit_and_wait(cmd);
    }

    std::memcpy(h_batch_inout, [impl_->h_buf contents], B * static_cast<size_t>(D) * sizeof(float));

    const size_t new_kv_floats = B * KD;
    const size_t off = write_idx * KD;
    const float* kp = static_cast<const float*>([impl_->hot_k_buf[layer_idx] contents]) + off;
    const float* vp = static_cast<const float*>([impl_->hot_v_buf[layer_idx] contents]) + off;
    layer_hot_k.insert(layer_hot_k.end(), kp, kp + new_kv_floats);
    layer_hot_v.insert(layer_hot_v.end(), vp, vp + new_kv_floats);
    impl_->gpu_hot_count[layer_idx] = n_hot_before + B;
}

void MetalLlmBackend::eval_batch_prefill(uint32_t start_pos,
                                         size_t B,
                                         float* h_batch_inout,
                                         std::vector<std::vector<float>>& hot_k,
                                         std::vector<std::vector<float>>& hot_v,
                                         size_t hot_head_tok,
                                         float* last_logits_out_opt,
                                         float* all_logits_out_opt) {
    if (B == 0) return;
    if (B == 1) {
        float* single_logits = last_logits_out_opt ? last_logits_out_opt : all_logits_out_opt;
        eval_decode_no_cold(start_pos, h_batch_inout, hot_k, hot_v, hot_head_tok, single_logits);
        if (last_logits_out_opt && all_logits_out_opt && impl_ && impl_->lm_head_gpu) {
            std::memcpy(all_logits_out_opt, last_logits_out_opt,
                        static_cast<size_t>(impl_->cfg.vocab_size) * sizeof(float));
        }
        return;
    }
    if (!impl_ || !impl_->active) {
        throw std::runtime_error("MetalLlmBackend::eval_batch_prefill called while inactive");
    }

    const uint32_t L = impl_->n_gpu_layers;
    const uint32_t D = impl_->cfg.d_model;
    const uint32_t KD = impl_->lay.kv_dim;
    if (hot_k.size() < L || hot_v.size() < L) {
        throw std::invalid_argument("hot_k/hot_v layer count smaller than gpu_layers");
    }
    impl_->wait_active_cmd();
    if (!impl_->ensure_batch_buffers(B)) {
        throw std::runtime_error("Failed to grow Metal batch buffers");
    }

    const bool do_all_lm = (all_logits_out_opt != nullptr && impl_->lm_head_gpu);
    const bool do_last_lm = (last_logits_out_opt != nullptr && impl_->lm_head_gpu);
    const bool do_lm = do_all_lm || do_last_lm;
    if (do_lm && !impl_->ensure_logits_capacity(do_all_lm ? B : 1)) {
        throw std::runtime_error("Failed to grow Metal logits buffer");
    }

    std::vector<size_t> n_hot_before(L, 0);
    std::vector<size_t> write_idx(L, 0);
    for (uint32_t l = 0; l < L; ++l) {
        write_idx[l] = impl_->prepare_hot_write(l, hot_k[l], hot_v[l], hot_head_tok, B);
        n_hot_before[l] = impl_->gpu_hot_count[l];
    }

    std::memcpy([impl_->h_buf contents], h_batch_inout, B * static_cast<size_t>(D) * sizeof(float));
    const uint32_t B_u32 = static_cast<uint32_t>(B);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) throw std::runtime_error("Failed to create Metal commandBuffer");
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) throw std::runtime_error("Failed to create Metal computeCommandEncoder");

        for (uint32_t l = 0; l < L; ++l) {
            const GpuTensorRef* next_norm = (l + 1 < L)
                ? &impl_->layers[l + 1].attn_norm
                : (do_lm ? &impl_->output_norm_ref : nullptr);
            impl_->encode_transformer_layer(enc, l, B_u32, start_pos, true, 0, nil, nil, nil,
                                            n_hot_before[l], (l > 0), next_norm, nil, 0u, true);
        }
        if (do_all_lm) {
            impl_->encode_matmul(enc, impl_->output_head_ref, nullptr, impl_->norm_buf, 0, B_u32,
                                 impl_->logits_buf, 0);
        } else if (do_last_lm) {
            impl_->encode_matmul(enc, impl_->output_head_ref, nullptr, impl_->norm_buf, (B_u32 - 1u) * D, 1,
                                 impl_->logits_buf, 0);
        }

        [enc endEncoding];
        impl_->commit_and_wait(cmd);
    }

    std::memcpy(h_batch_inout, [impl_->h_buf contents], B * static_cast<size_t>(D) * sizeof(float));
    const size_t V = static_cast<size_t>(impl_->cfg.vocab_size);
    if (do_all_lm) {
        std::memcpy(all_logits_out_opt, [impl_->logits_buf contents], B * V * sizeof(float));
        if (do_last_lm) {
            std::memcpy(last_logits_out_opt, all_logits_out_opt + (B - 1) * V, V * sizeof(float));
        }
    } else if (do_last_lm) {
        std::memcpy(last_logits_out_opt, [impl_->logits_buf contents], V * sizeof(float));
    }

    const size_t new_kv_floats = B * KD;
    for (uint32_t l = 0; l < L; ++l) {
        const size_t off = write_idx[l] * KD;
        const float* kp = static_cast<const float*>([impl_->hot_k_buf[l] contents]) + off;
        const float* vp = static_cast<const float*>([impl_->hot_v_buf[l] contents]) + off;
        hot_k[l].insert(hot_k[l].end(), kp, kp + new_kv_floats);
        hot_v[l].insert(hot_v[l].end(), vp, vp + new_kv_floats);
        impl_->gpu_hot_count[l] = n_hot_before[l] + B;
    }
}

void MetalLlmBackend::eval_lm_head(const float* h_in, float* logits_out) {
    if (!impl_ || !impl_->active || !impl_->lm_head_gpu) {
        throw std::runtime_error("MetalLlmBackend::eval_lm_head unavailable");
    }
    impl_->wait_active_cmd();
    const uint32_t D = impl_->cfg.d_model;
    std::memcpy([impl_->h_buf contents], h_in, static_cast<size_t>(D) * sizeof(float));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) throw std::runtime_error("Failed to create Metal commandBuffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) throw std::runtime_error("Failed to create Metal computeCommandEncoder");

        impl_->encode_rms_norm(enc, impl_->h_buf, 0, impl_->output_norm_ref, impl_->norm_buf, 0, 1, D);
        impl_->encode_matmul(enc, impl_->output_head_ref, nullptr, impl_->norm_buf, 0, 1, impl_->logits_buf, 0);

        [enc endEncoding];
        impl_->commit_and_wait(cmd);
    }

    std::memcpy(logits_out, [impl_->logits_buf contents],
                static_cast<size_t>(impl_->cfg.vocab_size) * sizeof(float));
}

void MetalLlmBackend::eval_qkv_rope_batch(uint32_t layer_idx,
                                          const float* x_in,
                                          const uint32_t* positions,
                                          size_t B,
                                          float* q_out,
                                          float* k_out,
                                          float* v_out) {
    if (B == 0) return;
    if (!impl_ || !impl_->active) {
        throw std::runtime_error("MetalLlmBackend::eval_qkv_rope_batch called while inactive");
    }
    if (layer_idx >= impl_->n_gpu_layers) {
        throw std::out_of_range("MetalLlmBackend::eval_qkv_rope_batch layer_idx out of range");
    }
    impl_->wait_active_cmd();
    if (!impl_->ensure_batch_buffers(B)) {
        throw std::runtime_error("Failed to grow Metal batch buffers");
    }

    const uint32_t D = impl_->cfg.d_model;
    const uint32_t QD = impl_->q_dim;
    const uint32_t KD = impl_->lay.kv_dim;
    const uint32_t B_u32 = static_cast<uint32_t>(B);
    const GpuLayerRefs& lr = impl_->layers[layer_idx];

    std::memcpy([impl_->h_buf contents], x_in, B * D * sizeof(float));
    std::memcpy([impl_->positions_buf contents], positions, B * sizeof(uint32_t));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) throw std::runtime_error("Failed to create Metal commandBuffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) throw std::runtime_error("Failed to create Metal computeCommandEncoder");

        impl_->encode_rms_norm(enc, impl_->h_buf, 0, lr.attn_norm, impl_->norm_buf, 0, B_u32, D);
        impl_->encode_matmul(enc, lr.wq, lr.bq.valid ? &lr.bq : nullptr, impl_->norm_buf, 0, B_u32, impl_->q_buf, 0);
        impl_->encode_matmul(enc, lr.wk, lr.bk.valid ? &lr.bk : nullptr, impl_->norm_buf, 0, B_u32, impl_->k_tmp_buf, 0);
        impl_->encode_matmul(enc, lr.wv, lr.bv.valid ? &lr.bv : nullptr, impl_->norm_buf, 0, B_u32, impl_->v_tmp_buf, 0);
        impl_->encode_rope(enc, impl_->q_buf, 0, B_u32, impl_->lay.n_heads, impl_->lay.head_dim, 0, true);
        impl_->encode_rope(enc, impl_->k_tmp_buf, 0, B_u32, impl_->lay.n_kv_heads, impl_->lay.head_dim, 0, true);

        [enc endEncoding];
        impl_->commit_and_wait(cmd);
    }

    std::memcpy(q_out, [impl_->q_buf contents], B * QD * sizeof(float));
    std::memcpy(k_out, [impl_->k_tmp_buf contents], B * KD * sizeof(float));
    std::memcpy(v_out, [impl_->v_tmp_buf contents], B * KD * sizeof(float));
}

void MetalLlmBackend::eval_wo_ffn_batch(uint32_t layer_idx,
                                        const float* attn_out,
                                        float* x_inout,
                                        size_t B) {
    if (B == 0) return;
    if (!impl_ || !impl_->active) {
        throw std::runtime_error("MetalLlmBackend::eval_wo_ffn_batch called while inactive");
    }
    if (layer_idx >= impl_->n_gpu_layers) {
        throw std::out_of_range("MetalLlmBackend::eval_wo_ffn_batch layer_idx out of range");
    }
    impl_->wait_active_cmd();
    if (!impl_->ensure_batch_buffers(B)) {
        throw std::runtime_error("Failed to grow Metal batch buffers");
    }

    const uint32_t D = impl_->cfg.d_model;
    const uint32_t QD = impl_->q_dim;
    const uint32_t B_u32 = static_cast<uint32_t>(B);
    const GpuLayerRefs& lr = impl_->layers[layer_idx];

    std::memcpy([impl_->attn_out_buf contents], attn_out, B * QD * sizeof(float));
    std::memcpy([impl_->h_buf contents], x_inout, B * D * sizeof(float));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) throw std::runtime_error("Failed to create Metal commandBuffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) throw std::runtime_error("Failed to create Metal computeCommandEncoder");

        impl_->encode_matmul(enc, lr.wo, nullptr, impl_->attn_out_buf, 0, B_u32, impl_->proj_buf, 0);
        impl_->encode_fused_add_rms_norm(enc, impl_->h_buf, 0, impl_->proj_buf, 0, lr.ffn_norm,
                                         impl_->norm_buf, 0, B_u32, D);
        impl_->encode_ffn_gate_up_swiglu(enc, lr.w_gate, lr.w_up, impl_->norm_buf, 0, B_u32,
                                         impl_->gate_buf, 0, impl_->up_buf);
        impl_->encode_matmul(enc, lr.w_down, nullptr, impl_->gate_buf, 0, B_u32, impl_->proj_buf, 0);
        impl_->encode_vec_add(enc, impl_->h_buf, 0, impl_->proj_buf, 0, B_u32 * D);

        [enc endEncoding];
        impl_->commit_and_wait(cmd);
    }

    std::memcpy(x_inout, [impl_->h_buf contents], B * D * sizeof(float));
}

bool MetalLlmBackend::test_matbatch(const TensorView& W,
                                    const TensorView* bias,
                                    const float* x_batch,
                                    size_t B,
                                    float* y_out,
                                    int force_mode) {
    if (B == 0) return true;
    uint32_t row_bytes = 0;
    if (!W.data || W.ne0 == 0 || W.ne1 == 0 || W.ne1 > std::numeric_limits<uint32_t>::max() ||
        !x_batch || !y_out || !supports_tensor_type(W.type) ||
        !compute_row_bytes(W.type, W.ne0, &row_bytes)) {
        return false;
    }
    const size_t w_bytes = static_cast<size_t>(row_bytes) * static_cast<size_t>(W.ne1);
    if (W.byte_size < w_bytes) {
        return false;
    }
    size_t bias_bytes = 0;
    uint32_t bias_type = 0;
    if (bias) {
        bias_type = static_cast<uint32_t>(bias->type);
        if (!bias->data || bias->ne0 < W.ne1 || (bias_type != 0u && bias_type != 1u)) {
            return false;
        }
        bias_bytes = static_cast<size_t>(W.ne1) * (bias_type == 0u ? 4u : 2u);
        if (bias->byte_size < bias_bytes) {
            return false;
        }
    }

    if (!impl_) impl_ = std::make_unique<Impl>();
    if (!impl_->ensure_context()) return false;

    @autoreleasepool {
        id<MTLBuffer> wb = [impl_->device newBufferWithBytes:W.data
                                                      length:w_bytes
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> xb = [impl_->device newBufferWithBytes:x_batch
                                                      length:B * static_cast<size_t>(W.ne0) * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [impl_->device newBufferWithLength:B * static_cast<size_t>(W.ne1) * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = bias
            ? [impl_->device newBufferWithBytes:bias->data length:bias_bytes options:MTLResourceStorageModeShared]
            : impl_->dummy_buf;
        if (!wb || !xb || !yb || !bb) return false;

        MatParams p{};
        p.w_type = static_cast<uint32_t>(W.type);
        p.rows = static_cast<uint32_t>(W.ne1);
        p.cols = static_cast<uint32_t>(W.ne0);
        p.row_bytes = row_bytes;
        p.has_bias = bias ? 1u : 0u;
        p.bias_type = bias_type;
        p.batch_size = static_cast<uint32_t>(B);

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) return false;

        const bool use_gemm = (force_mode == 2) || (force_mode == 0 && B >= 8);
        if (!use_gemm) {
            if (B == 1) {
                id<MTLComputePipelineState> pso = impl_->get_gemv_pso(p.w_type);
                if (!pso) { [enc endEncoding]; return false; }
                [enc setComputePipelineState:pso];
                [enc setBuffer:wb offset:0 atIndex:0];
                [enc setBuffer:xb offset:0 atIndex:1];
                [enc setBuffer:yb offset:0 atIndex:2];
                [enc setBuffer:bb offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((p.rows + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                id<MTLComputePipelineState> pso1 = impl_->get_gemv_pso(p.w_type);
                id<MTLComputePipelineState> psos = impl_->get_gemv_small_pso(p.w_type);
                if (!pso1 || !psos) { [enc endEncoding]; return false; }
                for (size_t b0 = 0; b0 < B; b0 += 7) {
                    const size_t chunk = std::min<size_t>(7, B - b0);
                    MatParams cp = p;
                    cp.batch_size = static_cast<uint32_t>(chunk);
                    cp.x_offset = static_cast<uint32_t>(b0 * p.cols);
                    cp.y_offset = static_cast<uint32_t>(b0 * p.rows);
                    [enc setComputePipelineState:(chunk == 1 ? pso1 : psos)];
                    [enc setBuffer:wb offset:0 atIndex:0];
                    [enc setBuffer:xb offset:0 atIndex:1];
                    [enc setBuffer:yb offset:0 atIndex:2];
                    [enc setBuffer:bb offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((p.rows + 7u) / 8u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        } else {
            id<MTLComputePipelineState> pso = impl_->get_matbatch_pso(p.w_type);
            if (!pso) { [enc endEncoding]; return false; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:wb offset:0 atIndex:0];
            [enc setBuffer:xb offset:0 atIndex:1];
            [enc setBuffer:yb offset:0 atIndex:2];
            [enc setBuffer:bb offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((p.rows + 63u) / 64u, (p.batch_size + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc endEncoding];
        impl_->commit_and_wait(cmd);

        std::memcpy(y_out, [yb contents], B * static_cast<size_t>(W.ne1) * sizeof(float));
        return true;
    }
}

bool MetalLlmBackend::test_rms_norm(const float* x,
                                    const TensorView& weight,
                                    float eps,
                                    size_t n,
                                    float* y_out) {
    uint32_t rb = 0;
    if (!x || !y_out || n == 0 || n > std::numeric_limits<uint32_t>::max() ||
        !weight.data || weight.ne0 < n || !supports_tensor_type(weight.type) ||
        !compute_row_bytes(weight.type, weight.ne0, &rb) || weight.byte_size < rb) {
        return false;
    }
    if (!impl_) impl_ = std::make_unique<Impl>();
    if (!impl_->ensure_context()) return false;

    @autoreleasepool {
        id<MTLBuffer> xb = [impl_->device newBufferWithBytes:x
                                                      length:n * sizeof(float)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> wb = [impl_->device newBufferWithBytes:weight.data
                                                      length:rb
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [impl_->device newBufferWithLength:n * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (!xb || !wb || !yb) return false;

        RmsNormParams p{static_cast<uint32_t>(n), eps, static_cast<uint32_t>(weight.type), 0, 0, 0};
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) return false;

        [enc setComputePipelineState:impl_->pso_rms_norm];
        [enc setBuffer:xb offset:0 atIndex:0];
        [enc setBuffer:wb offset:0 atIndex:1];
        [enc setBuffer:yb offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        impl_->commit_and_wait(cmd);

        std::memcpy(y_out, [yb contents], n * sizeof(float));
        return true;
    }
}

bool MetalLlmBackend::test_rope(float* v_inout,
                                uint32_t n_heads,
                                uint32_t head_dim,
                                uint32_t pos,
                                float theta,
                                bool neox) {
    if (!v_inout || n_heads == 0 || head_dim == 0 || (head_dim % 2u) != 0) return false;
    if (!impl_) impl_ = std::make_unique<Impl>();
    if (!impl_->ensure_context()) return false;

    const size_t bytes = static_cast<size_t>(n_heads) * head_dim * sizeof(float);
    @autoreleasepool {
        id<MTLBuffer> vb = [impl_->device newBufferWithBytes:v_inout
                                                      length:bytes
                                                     options:MTLResourceStorageModeShared];
        if (!vb) return false;

        RopeParams p{n_heads, head_dim, 1u, pos, 0u, theta, neox ? 1u : 0u, 0u};
        const uint32_t total = n_heads * (head_dim / 2u);
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) return false;

        [enc setComputePipelineState:impl_->pso_rope];
        [enc setBuffer:vb offset:0 atIndex:0];
        [enc setBuffer:impl_->dummy_buf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        impl_->commit_and_wait(cmd);

        std::memcpy(v_inout, [vb contents], bytes);
        return true;
    }
}

bool MetalLlmBackend::test_swiglu(const float* gate,
                                  const float* up,
                                  size_t n,
                                  float* out) {
    if (!gate || !up || !out || n == 0) return false;
    if (!impl_) impl_ = std::make_unique<Impl>();
    if (!impl_->ensure_context()) return false;

    const size_t bytes = n * sizeof(float);
    @autoreleasepool {
        id<MTLBuffer> gb = [impl_->device newBufferWithBytes:gate length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ub = [impl_->device newBufferWithBytes:up length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!gb || !ub || !ob) return false;

        SwiGluParams p{static_cast<uint32_t>(n)};
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) return false;

        [enc setComputePipelineState:impl_->pso_swiglu];
        [enc setBuffer:gb offset:0 atIndex:0];
        [enc setBuffer:ub offset:0 atIndex:1];
        [enc setBuffer:ob offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((p.n + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        impl_->commit_and_wait(cmd);

        std::memcpy(out, [ob contents], bytes);
        return true;
    }
}

} // namespace offram

#endif // __APPLE__
