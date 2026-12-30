/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include <faiss/utils/popcount.h>
#include <faiss/utils/quantize_lut.h>
#include <faiss/utils/simd_levels.h>

namespace faiss::rabitq {

/// SIMD levels with RaBitQ query/LUT quantization implementations.
constexpr int RABITQ_QUANTIZATION_SIMD_LEVELS = (1 << int(SIMDLevel::NONE)) |
        (1 << int(SIMDLevel::AVX2)) | (1 << int(SIMDLevel::AVX512));

struct BitwiseAndDotProductResult {
    uint64_t dot_product;
    uint64_t popcount;
};

/**
 * Compute dot product between query and binary data using popcount on AND.
 *
 * @param query   Pointer to rearranged rotated query data
 * @param data    Pointer to binary data
 * @param size    Size in bytes
 * @param qb      Number of quantization bits
 * @return        Unsigned integer dot product
 */
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
uint64_t bitwise_and_dot_product(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);

/**
 * Compute bitwise_and_dot_product(query, data, size, qb) and popcount(data,
 * size) in one pass over data.
 */
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);

/// Four independent AND-dot-product/popcount pairs for a four-plane query.
/// Query contains 4 * size bytes; each data pointer contains `size` bytes.
/// Byte-aligned buffers and arbitrary byte counts are supported.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void bitwise_q4_batch_4(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results) {
    for (size_t i = 0; i < 4; ++i) {
        results[i] = bitwise_and_dot_product_with_popcount<SL>(
                query, data[i], size, 4);
    }
}

template <>
void bitwise_q4_batch_4<SIMDLevel::AVX2>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results);

template <>
void bitwise_q4_batch_4<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results);

template <>
void bitwise_q4_batch_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results);

/// Contiguous Stage-1 4-bit-plane AND-dot-product scan over `list_size`
/// compact 64B-padded sign-bit vectors (omits per-vector popcount(x), which
/// the caller precomputes once per inverted list).
/// `query_planes` holds 4 * sign_stride bytes; `compact_signs` holds
/// `list_size * sign_stride` bytes (each zero-padded past `(d + 7) / 8`).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void bitwise_q4_dots_compact(
        const uint8_t* query_planes,
        const uint8_t* compact_signs,
        size_t sign_stride,
        size_t list_size,
        uint32_t* dots_out) {
    for (size_t j = 0; j < list_size; ++j) {
        dots_out[j] = static_cast<uint32_t>(bitwise_and_dot_product<SL>(
                query_planes, compact_signs + j * sign_stride, sign_stride, 4));
    }
}

template <>
void bitwise_q4_dots_compact<SIMDLevel::AVX2>(
        const uint8_t* query_planes,
        const uint8_t* compact_signs,
        size_t sign_stride,
        size_t list_size,
        uint32_t* dots_out);

template <>
void bitwise_q4_dots_compact<SIMDLevel::AVX512>(
        const uint8_t* query_planes,
        const uint8_t* compact_signs,
        size_t sign_stride,
        size_t list_size,
        uint32_t* dots_out);

template <>
void bitwise_q4_dots_compact<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query_planes,
        const uint8_t* compact_signs,
        size_t sign_stride,
        size_t list_size,
        uint32_t* dots_out);

/// Zero-copy strided Stage-1 lower/upper-bound scanner for 4-bit RaBitQ
/// (`qb == 4, !centered`). Reads sign bits and `SignBitFactorsWithError`
/// directly from strided inverted-list codes (zero memcpy, zero extract_list),
/// evaluates Stage-1 bounds in-register, and appends indices `j` requiring
/// Stage-2 refinement into `ref_out`.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline size_t scan_stage1_strided_q4(
        const uint8_t* query_planes,
        const uint8_t* codes,
        size_t code_size,
        size_t sign_bytes,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* ref_out) {
    size_t nref = 0;
    for (size_t j = 0; j < list_size; ++j) {
        const uint8_t* c = codes + j * code_size;
        const auto res = bitwise_and_dot_product_with_popcount<SL>(
                query_planes, c, sign_bytes, 4);
        const float* fac = reinterpret_cast<const float*>(c + sign_bytes);
        const float f_l2 = fac[0];
        const float f_dp = fac[1];
        const float f_err = fac[2];
        const float final_dot = c1 * static_cast<float>(res.dot_product) +
                c2 * static_cast<float>(res.popcount) - c34;
        const float pre = f_l2 + qr_l2 - 2.0f * f_dp * final_dot;
        if (is_l2) {
            const float est = std::max(0.0f, pre);
            const float lb = std::max(0.0f, est - f_err * g_error);
            if (lb < thresh) {
                ref_out[nref++] = static_cast<uint32_t>(j);
            }
        } else {
            const float est = -0.5f * (pre - qr_norm_ip);
            const float ub = est + f_err * g_error;
            if (ub > thresh) {
                ref_out[nref++] = static_cast<uint32_t>(j);
            }
        }
    }
    return nref;
}

template <>
size_t scan_stage1_strided_q4<SIMDLevel::AVX2>(
        const uint8_t* query_planes,
        const uint8_t* codes,
        size_t code_size,
        size_t sign_bytes,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* ref_out);

template <>
size_t scan_stage1_strided_q4<SIMDLevel::AVX512>(
        const uint8_t* query_planes,
        const uint8_t* codes,
        size_t code_size,
        size_t sign_bytes,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* ref_out);

template <>
size_t scan_stage1_strided_q4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query_planes,
        const uint8_t* codes,
        size_t code_size,
        size_t sign_bytes,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* ref_out);

/// Fused residual + L2sqr + min/max for query-centroid preparation.
/// Computes out[i] = query[i] - centroid[i] (if centroid != nullptr),
/// l2sqr = sum(out[i]^2), and optionally min/max of out[0..d-1].
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void subtract_centroid_l2_minmax(
        const float* query,
        const float* centroid,
        size_t d,
        float* out,
        bool compute_minmax,
        float& l2sqr,
        float& mn,
        float& mx) {
    float s = 0.0f;
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    if (centroid != nullptr) {
        for (size_t i = 0; i < d; ++i) {
            float v = query[i] - centroid[i];
            out[i] = v;
            s += v * v;
            if (compute_minmax) {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
    } else {
        const bool aliased = (query == out);
        for (size_t i = 0; i < d; ++i) {
            float v = query[i];
            if (!aliased) {
                out[i] = v;
            }
            s += v * v;
            if (compute_minmax) {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
    }
    l2sqr = s;
    if (compute_minmax) {
        mn = lo;
        mx = hi;
    }
}

template <>
void subtract_centroid_l2_minmax<SIMDLevel::AVX2>(
        const float* query,
        const float* centroid,
        size_t d,
        float* out,
        bool compute_minmax,
        float& l2sqr,
        float& mn,
        float& mx);

template <>
void subtract_centroid_l2_minmax<SIMDLevel::AVX512>(
        const float* query,
        const float* centroid,
        size_t d,
        float* out,
        bool compute_minmax,
        float& l2sqr,
        float& mn,
        float& mx);

/// Fused out[i] = pre[i] + bf * ip[i] (16 floats) + min/max in registers.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void fvec_madd_minmax_16(
        const float* pre,
        const float* ip,
        float bf,
        float* out,
        float& mn,
        float& mx) {
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    for (size_t i = 0; i < 16; ++i) {
        float v = pre[i] + bf * ip[i];
        out[i] = v;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    mn = lo;
    mx = hi;
}

template <>
void fvec_madd_minmax_16<SIMDLevel::AVX2>(
        const float* pre,
        const float* ip,
        float bf,
        float* out,
        float& mn,
        float& mx);

template <>
void fvec_madd_minmax_16<SIMDLevel::AVX512>(
        const float* pre,
        const float* ip,
        float bf,
        float* out,
        float& mn,
        float& mx);

/// Direct closed-form RaBitQ FastScan subset-sum LUT quantization to uint8
/// without materializing an intermediate float LUT table.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void rabitq_fs_build_lut_u8(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float a,
        uint8_t* out) {
    const float sc1 = a * c1;
    const float sc2 = a * c2;
    for (size_t m = 0; m < M; ++m) {
        const size_t ds = m * 4;
        const float sv0 = (ds + 0 < d) ? (sc1 * rqq[ds + 0] + sc2) : 0.0f;
        const float sv1 = (ds + 1 < d) ? (sc1 * rqq[ds + 1] + sc2) : 0.0f;
        const float sv2 = (ds + 2 < d) ? (sc1 * rqq[ds + 2] + sc2) : 0.0f;
        const float sv3 = (ds + 3 < d) ? (sc1 * rqq[ds + 3] + sc2) : 0.0f;
        const float base = -(std::min(0.0f, sv0) + std::min(0.0f, sv1) +
                             std::min(0.0f, sv2) + std::min(0.0f, sv3));
        float tmp[16];
        tmp[0] = base;
        tmp[1] = base + sv0;
        tmp[2] = base + sv1;
        tmp[3] = base + sv0 + sv1;
        tmp[4] = base + sv2;
        tmp[5] = base + sv0 + sv2;
        tmp[6] = base + sv1 + sv2;
        tmp[7] = base + sv0 + sv1 + sv2;
        tmp[8] = base + sv3;
        tmp[9] = base + sv0 + sv3;
        tmp[10] = base + sv1 + sv3;
        tmp[11] = base + sv0 + sv1 + sv3;
        tmp[12] = base + sv2 + sv3;
        tmp[13] = base + sv0 + sv2 + sv3;
        tmp[14] = base + sv1 + sv2 + sv3;
        tmp[15] = base + sv0 + sv1 + sv2 + sv3;
        uint8_t* dst = out + m * 16;
        for (size_t k = 0; k < 16; ++k) {
            int iv = static_cast<int>(tmp[k] + 0.5f);
            dst[k] = static_cast<uint8_t>(std::max(0, std::min(255, iv)));
        }
    }
}

template <>
void rabitq_fs_build_lut_u8<SIMDLevel::AVX2>(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float a,
        uint8_t* out);

template <>
void rabitq_fs_build_lut_u8<SIMDLevel::AVX512>(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float a,
        uint8_t* out);

/// Compute closed-form RaBitQ FastScan subset-sum bias, total span, and max
/// 4-dim subquantizer span directly from quantized query bytes `rqq[0..d-1]`.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void rabitq_fs_minmax_span(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float& b_out,
        float& span_out,
        float& max_span_out) {
    float b_j = 0.0f;
    float span_j = 0.0f;
    float max_sp = -std::numeric_limits<float>::infinity();
    const size_t full_M = d / 4;
    for (size_t m = 0; m < full_M; ++m) {
        const uint8_t* rp = rqq + m * 4;
        const float v0 = c1 * rp[0] + c2;
        const float v1 = c1 * rp[1] + c2;
        const float v2 = c1 * rp[2] + c2;
        const float v3 = c1 * rp[3] + c2;
        const float mn = std::min(0.0f, v0) + std::min(0.0f, v1) +
                std::min(0.0f, v2) + std::min(0.0f, v3);
        const float sp =
                std::abs(v0) + std::abs(v1) + std::abs(v2) + std::abs(v3);
        if (sp > max_sp) {
            max_sp = sp;
        }
        b_j += mn;
        span_j += sp;
    }
    for (size_t m = full_M; m < M; ++m) {
        const size_t ds = m * 4;
        float mn = 0.0f;
        float sp = 0.0f;
        for (size_t k = 0; k < 4 && ds + k < d; ++k) {
            const float vk = c1 * rqq[ds + k] + c2;
            mn += std::min(0.0f, vk);
            sp += std::abs(vk);
        }
        if (sp > max_sp) {
            max_sp = sp;
        }
        b_j += mn;
        span_j += sp;
    }
    b_out = b_j;
    span_out = span_j;
    max_span_out = max_sp;
}

template <>
void rabitq_fs_minmax_span<SIMDLevel::AVX2>(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float& b_out,
        float& span_out,
        float& max_span_out);

template <>
void rabitq_fs_minmax_span<SIMDLevel::AVX512>(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float& b_out,
        float& span_out,
        float& max_span_out);

/// Fused single-pass non-centered RaBitQFastScan query quantization + subset-sum
/// min/span computation (reads rq[0..d-1] once, writes rqq[0..d-1], returns
/// sum_qq, b_out, span_out, and max_span_out).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void quantize_and_minmax_span_fs(
        const float* rq,
        size_t d,
        size_t M,
        float v_min,
        float inv_delta,
        uint8_t max_code,
        float c1,
        float c2,
        uint8_t* rqq,
        size_t& sum_qq,
        float& b_out,
        float& span_out,
        float& max_span_out) {
    size_t sq = 0;
    const float max_f = static_cast<float>(max_code);
    for (size_t i = 0; i < d; ++i) {
        float sc = (rq[i] - v_min) * inv_delta;
        if (sc < 0.0f) {
            sc = 0.0f;
        } else if (sc > max_f) {
            sc = max_f;
        }
        uint8_t qv = static_cast<uint8_t>(static_cast<int>(sc + 0.5f));
        rqq[i] = qv;
        sq += qv;
    }
    sum_qq = sq;
    rabitq_fs_minmax_span<SL>(
            rqq, d, M, c1, c2, b_out, span_out, max_span_out);
}

template <>
void quantize_and_minmax_span_fs<SIMDLevel::AVX2>(
        const float* rq,
        size_t d,
        size_t M,
        float v_min,
        float inv_delta,
        uint8_t max_code,
        float c1,
        float c2,
        uint8_t* rqq,
        size_t& sum_qq,
        float& b_out,
        float& span_out,
        float& max_span_out);

template <>
void quantize_and_minmax_span_fs<SIMDLevel::AVX512>(
        const float* rq,
        size_t d,
        size_t M,
        float v_min,
        float inv_delta,
        uint8_t max_code,
        float c1,
        float c2,
        uint8_t* rqq,
        size_t& sum_qq,
        float& b_out,
        float& span_out,
        float& max_span_out);

/// Fused single-pass non-centered qb==4 RaBitQ quantization + bitplane
/// rearrangement (reads rq[0..d-1] once, writes 4 bitplanes directly into
/// rearranged_out[4 * ((d+7)/8)] without intermediate rqq buffer).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void quantize_and_rearrange_q4(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* rearranged_out,
        size_t& sum_qq) {
    const size_t offset = (d + 7) / 8;
    std::memset(rearranged_out, 0, offset * 4);
    size_t acc = 0;
    for (size_t i = 0; i < d; ++i) {
        float scaled = (rq[i] - v_min) * inv_delta;
        if (scaled < 0.0f) {
            scaled = 0.0f;
        } else if (scaled > 15.0f) {
            scaled = 15.0f;
        }
        uint8_t qv = static_cast<uint8_t>(static_cast<int>(scaled + 0.5f));
        acc += qv;
        const size_t bi = i >> 3;
        const uint8_t bit = static_cast<uint8_t>(1u << (i & 7));
        if (qv & 1u) {
            rearranged_out[0 * offset + bi] |= bit;
        }
        if (qv & 2u) {
            rearranged_out[1 * offset + bi] |= bit;
        }
        if (qv & 4u) {
            rearranged_out[2 * offset + bi] |= bit;
        }
        if (qv & 8u) {
            rearranged_out[3 * offset + bi] |= bit;
        }
    }
    sum_qq = acc;
}

template <>
void quantize_and_rearrange_q4<SIMDLevel::AVX2>(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* rearranged_out,
        size_t& sum_qq);

template <>
void quantize_and_rearrange_q4<SIMDLevel::AVX512>(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* rearranged_out,
        size_t& sum_qq);

/// Evaluate up to 32 1-bit RaBitQFastScan L2 distances from uint16 FastScan
/// sums and packed SignBitFactors ({or_minus_c_l2sqr, dp_multiplier}),
/// returning only lanes strictly below `thresh`.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline int rabitq_fs_eval_32_l2(
        const uint16_t* d32tab,
        const uint8_t* aux_base,
        size_t max_pos,
        float one_a,
        float bias,
        float c34,
        float qr_to_c,
        float thresh,
        float* out_dis,
        uint8_t* out_idx) {
    int nhits = 0;
    const float* facs = reinterpret_cast<const float*>(aux_base);
    for (size_t j = 0; j < max_pos; ++j) {
        const float norm_d = d32tab[j] * one_a + bias;
        const float final_dot = norm_d - c34;
        const float o_l2 = facs[2 * j];
        const float dp_m = facs[2 * j + 1];
        const float adj =
                std::max(0.0f, o_l2 + qr_to_c - 2.0f * dp_m * final_dot);
        if (adj < thresh) {
            out_dis[nhits] = adj;
            out_idx[nhits] = static_cast<uint8_t>(j);
            nhits++;
        }
    }
    return nhits;
}

template <>
int rabitq_fs_eval_32_l2<SIMDLevel::AVX2>(
        const uint16_t* d32tab,
        const uint8_t* aux_base,
        size_t max_pos,
        float one_a,
        float bias,
        float c34,
        float qr_to_c,
        float thresh,
        float* out_dis,
        uint8_t* out_idx);

template <>
int rabitq_fs_eval_32_l2<SIMDLevel::AVX512>(
        const uint16_t* d32tab,
        const uint8_t* aux_base,
        size_t max_pos,
        float one_a,
        float bias,
        float c34,
        float qr_to_c,
        float thresh,
        float* out_dis,
        uint8_t* out_idx);

/// Compute a single query's 4-bit PQ L2 uint8 LUT (ksub == 16) in one SIMD pass:
/// computes all M*16 subquantizer L2 distances, min/max spans, scale `a_out`,
/// bias `b_out`, and quantizes directly to `out_i` (zero-padding M..M2).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void pq_compute_lut_u8_l2_16(
        const float* xi,
        const float* centroids,
        size_t M,
        size_t M2,
        size_t dsub,
        float* lut_q,
        float* mins,
        uint8_t* out_i,
        float& a_out,
        float& b_out) {
    float max_span_LUT = -std::numeric_limits<float>::infinity();
    float max_span_dis = 0.0f;
    float b = 0.0f;
    for (size_t m = 0; m < M; ++m) {
        const float* qm = xi + m * dsub;
        const float* cm = centroids + m * 16 * dsub;
        float* tab = lut_q + m * 16;
        float mn = std::numeric_limits<float>::infinity();
        float mx = -std::numeric_limits<float>::infinity();
        for (size_t c = 0; c < 16; ++c) {
            const float* cp = cm + c * dsub;
            float sum = 0.0f;
            for (size_t j = 0; j < dsub; ++j) {
                const float diff = qm[j] - cp[j];
                sum += diff * diff;
            }
            tab[c] = sum;
            if (sum < mn) {
                mn = sum;
            }
            if (sum > mx) {
                mx = sum;
            }
        }
        mins[m] = mn;
        const float span = mx - mn;
        if (span > max_span_LUT) {
            max_span_LUT = span;
        }
        max_span_dis += span;
        b += mn;
    }
    const float a =
            quantize_lut::fastscan_lut_scale(max_span_LUT, max_span_dis, M);
    a_out = a;
    b_out = b;
    for (size_t m = 0; m < M; ++m) {
        const float* tab = lut_q + m * 16;
        const float mn = mins[m];
        uint8_t* dst = out_i + m * 16;
        for (size_t c = 0; c < 16; ++c) {
            const float x = a * (tab[c] - mn);
            if (x <= 0.0f) {
                dst[c] = 0;
            } else if (x >= 255.0f) {
                dst[c] = 255;
            } else {
                dst[c] = static_cast<uint8_t>(static_cast<int>(x + 0.5f));
            }
        }
    }
    if (M2 > M) {
        std::memset(out_i + M * 16, 0, (M2 - M) * 16);
    }
}

template <>
void pq_compute_lut_u8_l2_16<SIMDLevel::AVX2>(
        const float* xi,
        const float* centroids,
        size_t M,
        size_t M2,
        size_t dsub,
        float* lut_q,
        float* mins,
        uint8_t* out_i,
        float& a_out,
        float& b_out);

template <>
void pq_compute_lut_u8_l2_16<SIMDLevel::AVX512>(
        const float* xi,
        const float* centroids,
        size_t M,
        size_t M2,
        size_t dsub,
        float* lut_q,
        float* mins,
        uint8_t* out_i,
        float& a_out,
        float& b_out);

/**
 * Compute dot product between query and binary data using popcount on XOR.
 *
 * @param query   Pointer to rearranged rotated query data
 * @param data    Pointer to binary data
 * @param size    Size in bytes
 * @param qb      Number of quantization bits
 * @return        Unsigned integer dot product
 */
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
uint64_t bitwise_xor_dot_product(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);

/**
 * Count total set bits in data.
 *
 * @param data    Pointer to binary data
 * @param size    Size in bytes
 * @return        Total popcount
 */
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
uint64_t popcount(const uint8_t* data, size_t size);

/**
 * Rearrange per-dimension quantized query codes into bit-plane layout.
 *
 * @p rotated_qq holds one qb-bit code per dimension (one byte each, value in
 * [0, 2^qb)). @p out receives qb bit-planes of ((d + 7) / 8) bytes each:
 * bit-plane j packs bit j of code i into bit (i % 8) of byte (i / 8). @p out
 * must have room for qb * ((d + 7) / 8) bytes and is fully overwritten.
 *
 * @param rotated_qq  per-dimension codes (d bytes)
 * @param d           dimensionality
 * @param qb          quantization bits per dimension (1..8)
 * @param out         bit-plane output buffer (qb * ((d + 7) / 8) bytes)
 */
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
void rearrange_bit_planes(
        const uint8_t* rotated_qq,
        size_t d,
        size_t qb,
        uint8_t* out);

/// Find min/max of one 16-entry FastScan LUT row.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
void lut_minmax_16(const float* tab, float& mn, float& mx);

/// Find min/max of an arbitrary-length float vector. For n == 0, mn and mx
/// are left unchanged.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
void minmax_values(const float* values, size_t n, float& mn, float& mx);

/// Quantize one 16-entry FastScan LUT row with non-negative half-up rounding.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
void lut_quantize_16_to_uint8(
        const float* tab,
        float mn,
        float a,
        uint8_t* out);

/// Quantize rotated query values and accumulate query correction terms.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
void quantize_query_values(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t max_code,
        bool centered,
        uint8_t* rqq,
        size_t& sum_qq,
        int64_t& sum2_signed_odd_int);

// NONE specializations — scalar fallbacks

template <>
inline uint64_t bitwise_and_dot_product<SIMDLevel::NONE>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;
    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        for (size_t j = 0; j < qb; j++) {
            uint64_t qv;
            std::memcpy(&qv, query + j * size + offset, sizeof(qv));
            sum += popcount64(qv & yv) << j;
        }
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            sum += popcount32(qv & yv) << j;
        }
    }
    return sum;
}

template <>
inline BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount<
        SIMDLevel::NONE>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t dot_product = 0;
    uint64_t popcount_sum = 0;
    size_t offset = 0;
    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        popcount_sum += popcount64(yv);
        for (size_t j = 0; j < qb; j++) {
            uint64_t qv;
            std::memcpy(&qv, query + j * size + offset, sizeof(qv));
            dot_product += popcount64(qv & yv) << j;
        }
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        popcount_sum += popcount32(yv);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            dot_product += popcount32(qv & yv) << j;
        }
    }
    return {dot_product, popcount_sum};
}

template <>
inline uint64_t bitwise_xor_dot_product<SIMDLevel::NONE>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;
    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        for (size_t j = 0; j < qb; j++) {
            uint64_t qv;
            std::memcpy(&qv, query + j * size + offset, sizeof(qv));
            sum += popcount64(qv ^ yv) << j;
        }
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            sum += popcount32(qv ^ yv) << j;
        }
    }
    return sum;
}

template <>
inline uint64_t popcount<SIMDLevel::NONE>(const uint8_t* data, size_t size) {
    uint64_t sum = 0;
    size_t offset = 0;
    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        sum += popcount64(yv);
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        sum += popcount32(yv);
    }
    return sum;
}

template <>
inline void rearrange_bit_planes<SIMDLevel::NONE>(
        const uint8_t* rotated_qq,
        size_t d,
        size_t qb,
        uint8_t* out) {
    const size_t offset = (d + 7) / 8;
    memset(out, 0, offset * qb);
    for (size_t idim = 0; idim < d; idim++) {
        for (size_t iv = 0; iv < qb; iv++) {
            const bool bit = ((rotated_qq[idim] & (1 << iv)) != 0);
            out[iv * offset + idim / 8] |= bit ? (1 << (idim % 8)) : 0;
        }
    }
}

inline uint8_t round_clamped_byte_scalar(float x, uint8_t max_code) {
    if (x <= 0.0f) {
        return 0;
    }
    if (x >= max_code) {
        return max_code;
    }
    return static_cast<uint8_t>(static_cast<int>(x + 0.5f));
}

inline uint8_t round_nonnegative_byte_scalar(float x) {
    return round_clamped_byte_scalar(x, 255);
}

template <>
inline void lut_minmax_16<SIMDLevel::NONE>(
        const float* tab,
        float& mn,
        float& mx) {
    mn = tab[0];
    mx = tab[0];
    for (size_t s = 1; s < 16; s++) {
        mn = std::min(mn, tab[s]);
        mx = std::max(mx, tab[s]);
    }
}

template <>
inline void minmax_values<SIMDLevel::NONE>(
        const float* values,
        size_t n,
        float& mn,
        float& mx) {
    if (n == 0) {
        return;
    }
    mn = values[0];
    mx = values[0];
    for (size_t i = 1; i < n; i++) {
        mn = std::min(mn, values[i]);
        mx = std::max(mx, values[i]);
    }
}

template <>
inline void lut_quantize_16_to_uint8<SIMDLevel::NONE>(
        const float* tab,
        float mn,
        float a,
        uint8_t* out) {
    for (size_t s = 0; s < 16; s++) {
        out[s] = round_nonnegative_byte_scalar(a * (tab[s] - mn));
    }
}

template <>
inline void quantize_query_values<SIMDLevel::NONE>(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t max_code,
        bool centered,
        uint8_t* rqq,
        size_t& sum_qq,
        int64_t& sum2_signed_odd_int) {
    if (centered) {
        for (size_t i = 0; i < d; i++) {
            const uint8_t v_qq = round_clamped_byte_scalar(
                    (rq[i] - v_min) * inv_delta, max_code);
            rqq[i] = v_qq;
            sum_qq += v_qq;

            const int64_t signed_odd_int = int64_t(v_qq) * 2 - max_code;
            sum2_signed_odd_int += signed_odd_int * signed_odd_int;
        }
    } else {
        for (size_t i = 0; i < d; i++) {
            const uint8_t v_qq = round_clamped_byte_scalar(
                    (rq[i] - v_min) * inv_delta, max_code);
            rqq[i] = v_qq;
            sum_qq += v_qq;
        }
    }
}

} // namespace faiss::rabitq

/*********************************************************
 * Multi-bit RaBitQ inner product kernels.
 *
 * Score = sum_i rotated_q[i] * ((sign_i << ex_bits) + ex_i + cb)
 *
 * ex_bits == 1: bits map straight to floats. No extraction.
 * ex_bits 2..7: BMI2 PEXT extracts each bit plane.
 * ex_bits == 8: whole bytes. No extraction and no BMI2.
 * Fallback:     scalar math reads one code at a time.
 *********************************************************/
namespace faiss::rabitq::multibit {

/// Scalar inner product for multi-bit RaBitQ.
/// Extracts each code value in O(1) via 64-bit window read + shift + mask.
/// Also serves as the tail handler for SIMD kernels via the @p start parameter.
inline float ip_scalar(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t start,
        size_t d,
        size_t ex_bits,
        float cb) {
    float result = 0.0f;
    if (ex_bits == 8) {
        // RBQ9 is byte-aligned, including the last dimension. Do not require
        // trailing factor bytes for the scalar reference or SIMD tail.
        for (size_t i = start; i < d; ++i) {
            const int sb = (sign_bits[i / 8] >> (i % 8)) & 1;
            result += rotated_q[i] *
                    (static_cast<float>((sb << 8) + ex_code[i]) + cb);
        }
        return result;
    }
    const int sign_shift = static_cast<int>(ex_bits);
    const uint64_t code_mask = (1ULL << ex_bits) - 1;
    for (size_t i = start; i < d; i++) {
        int sb = (sign_bits[i / 8] >> (i % 8)) & 1;
        size_t bit_pos = i * ex_bits;
        size_t byte_idx = bit_pos / 8;
        size_t bit_offset = bit_pos % 8;
        uint64_t raw = 0;
        memcpy(&raw, ex_code + byte_idx, sizeof(uint64_t));
        int ex_val = static_cast<int>((raw >> bit_offset) & code_mask);
        result += rotated_q[i] *
                (static_cast<float>((sb << sign_shift) + ex_val) + cb);
    }
    return result;
}

/**
 * Dispatch to the best available kernel for the given ex_bits.
 *
 * @param sign_bits  packed sign bits (1 bit/dim, standard byte packing)
 * @param ex_code    packed extra-bit codes (ex_bits bits/dim)
 * @param rotated_q  rotated query vector (float[d])
 * @param d          dimensionality
 * @param ex_bits    number of extra bits per dimension (nb_bits - 1)
 * @param cb         constant bias: -(2^ex_bits - 0.5)
 * @return           inner product value
 */
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
float compute_inner_product(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb);

// NONE specialization — pure scalar
template <>
inline float compute_inner_product<SIMDLevel::NONE>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    return ip_scalar(sign_bits, ex_code, rotated_q, 0, d, ex_bits, cb);
}

/// Batch-4 inner product for ex_bits == 3 (4-bit RaBitQ): reuses `rotated_q`
/// loads across 4 surviving Stage-2 candidates and unpacks 3-bit codes with
/// pure SIMD shifts (zero _pdep_u64).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void compute_ip_3exbit_batch_4(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out) {
    for (int u = 0; u < 4; ++u) {
        out[u] = compute_inner_product<SL>(
                sign_ptrs[u], ex_ptrs[u], rotated_q, d, 3, cb);
    }
}

template <>
void compute_ip_3exbit_batch_4<SIMDLevel::AVX2>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out);

template <>
void compute_ip_3exbit_batch_4<SIMDLevel::AVX512>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out);

template <>
void compute_ip_3exbit_batch_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out);

/// Zen 5 AVX-512 VBMI (vpermb) + VNNI (vpdpbusd) 64-dim-per-iter integer
/// Stage-2 screener for 4-bit RaBitQ (sign + 3 ex-bits). Caller must verify
/// x86_isa_caps::has_avx512_vbmi() && x86_isa_caps::has_avx512_vnni().
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void dot_3exbit_u8i8_vbmi_vnni_4(
        const uint8_t* const*,
        const uint8_t* const*,
        const int8_t*,
        size_t,
        int32_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
}

template <>
void dot_3exbit_u8i8_vbmi_vnni_4<SIMDLevel::AVX512>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const int8_t* __restrict q_i8,
        size_t d,
        int32_t out[4]);

template <>
void dot_3exbit_u8i8_vbmi_vnni_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const int8_t* __restrict q_i8,
        size_t d,
        int32_t out[4]);

/// SIMD quantization of rotated query vector to int8 for 4-bit RaBitQ
/// Stage-2 VBMI+VNNI screening. Returns true if quantization is valid.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline bool quantize_rotated_q_i8(
        const float*,
        size_t,
        float,
        int8_t*,
        float&,
        float&,
        float&) {
    return false;
}

template <>
bool quantize_rotated_q_i8<SIMDLevel::AVX512>(
        const float* __restrict rq,
        size_t d,
        float s2_err_scale,
        int8_t* __restrict qi8,
        float& scale_out,
        float& ip_err_out,
        float& bias_out);

template <>
bool quantize_rotated_q_i8<SIMDLevel::AVX512_VPOPCNT>(
        const float* __restrict rq,
        size_t d,
        float s2_err_scale,
        int8_t* __restrict qi8,
        float& scale_out,
        float& ip_err_out,
        float& bias_out);

template <>
bool quantize_rotated_q_i8<SIMDLevel::AVX2>(
        const float* __restrict rq,
        size_t d,
        float s2_err_scale,
        int8_t* __restrict qi8,
        float& scale_out,
        float& ip_err_out,
        float& bias_out);

/// Unpack a 4-bit RaBitQ code (sign_bits + 3-bit packed ex_code) into uint8[d]
/// values in [0, 15].
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void unpack_4bit_code_u8(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        size_t d,
        uint8_t* __restrict out_u8) {
    for (size_t k = 0; k < d; ++k) {
        const size_t bp = k * 3;
        const size_t bi = bp >> 3;
        const size_t bo = bp & 7;
        unsigned raw = ex_code[bi];
        if (bo + 3 > 8) {
            raw |= static_cast<unsigned>(ex_code[bi + 1]) << 8;
        }
        const uint8_t ex_v = static_cast<uint8_t>((raw >> bo) & 7u);
        const uint8_t sb = static_cast<uint8_t>(
                (sign_bits[k >> 3] >> (k & 7)) & 1u);
        out_u8[k] = static_cast<uint8_t>((sb << 3) | ex_v);
    }
}

template <>
void unpack_4bit_code_u8<SIMDLevel::AVX2>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        size_t d,
        uint8_t* __restrict out_u8);

template <>
void unpack_4bit_code_u8<SIMDLevel::AVX512>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        size_t d,
        uint8_t* __restrict out_u8);

template <>
void unpack_4bit_code_u8<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        size_t d,
        uint8_t* __restrict out_u8);

/// 4-way integer dot product between unpacked uint8[d_pad] RaBitQ4 codes and
/// int8[d_pad] quantized query. Caller must zero-pad both to d_pad (multiple of 64).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void dot_u8_i8_unpacked_4(
        const uint8_t* const* u8_ptrs,
        const int8_t* __restrict q_i8,
        size_t d_pad,
        int32_t out[4]) {
    for (int u = 0; u < 4; ++u) {
        int32_t s = 0;
        const uint8_t* p = u8_ptrs[u];
        for (size_t i = 0; i < d_pad; ++i) {
            s += static_cast<int32_t>(p[i]) * static_cast<int32_t>(q_i8[i]);
        }
        out[u] = s;
    }
}

template <>
void dot_u8_i8_unpacked_4<SIMDLevel::AVX2>(
        const uint8_t* const* u8_ptrs,
        const int8_t* __restrict q_i8,
        size_t d_pad,
        int32_t out[4]);

template <>
void dot_u8_i8_unpacked_4<SIMDLevel::AVX512>(
        const uint8_t* const* u8_ptrs,
        const int8_t* __restrict q_i8,
        size_t d_pad,
        int32_t out[4]);

template <>
void dot_u8_i8_unpacked_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* const* u8_ptrs,
        const int8_t* __restrict q_i8,
        size_t d_pad,
        int32_t out[4]);

/// 4-way FP32 inner product between unpacked uint8[d] RaBitQ4 codes and
/// float[d] rotated query plus constant bias term cb * sum(rotated_q).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void compute_ip_u8_batch_4(
        const uint8_t* const* u8_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float out[4]) {
    float qsum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (size_t i = 0; i < d; ++i) {
        const float q = rotated_q[i];
        qsum += q;
        a0 += q * static_cast<float>(u8_ptrs[0][i]);
        a1 += q * static_cast<float>(u8_ptrs[1][i]);
        a2 += q * static_cast<float>(u8_ptrs[2][i]);
        a3 += q * static_cast<float>(u8_ptrs[3][i]);
    }
    const float bias = cb * qsum;
    out[0] = a0 + bias;
    out[1] = a1 + bias;
    out[2] = a2 + bias;
    out[3] = a3 + bias;
}

template <>
void compute_ip_u8_batch_4<SIMDLevel::AVX2>(
        const uint8_t* const* u8_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float out[4]);

template <>
void compute_ip_u8_batch_4<SIMDLevel::AVX512>(
        const uint8_t* const* u8_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float out[4]);

template <>
void compute_ip_u8_batch_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* const* u8_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float out[4]);

} // namespace faiss::rabitq::multibit

namespace faiss::rabitq {

/// Build 16-byte vpshufb lookup tables per 4-dim group for list-major 4-bit
/// RaBitQ Stage-1 scanning (lut_out has size (d/4) * 16 bytes).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void build_q4_nibble_lut(
        const float* __restrict rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* __restrict lut_out,
        size_t& sum_qq) {
    const float v_min_inv = v_min * inv_delta;
    size_t sq = 0;
    const size_t m_nib = d >> 2;
    for (size_t g = 0; g < m_nib; ++g) {
        uint8_t qv[4];
        for (int u = 0; u < 4; ++u) {
            float sc = rq[g * 4 + u] * inv_delta - v_min_inv;
            if (sc < 0.0f) {
                sc = 0.0f;
            } else if (sc > 15.0f) {
                sc = 15.0f;
            }
            qv[u] = static_cast<uint8_t>(static_cast<int>(sc + 0.5f));
            sq += qv[u];
        }
        uint8_t* dst = lut_out + g * 16;
        for (uint8_t b = 0; b < 16; ++b) {
            dst[b] = static_cast<uint8_t>(
                    ((b & 1) ? qv[0] : 0) + ((b & 2) ? qv[1] : 0) +
                    ((b & 4) ? qv[2] : 0) + ((b & 8) ? qv[3] : 0));
        }
    }
    sum_qq = sq;
}

template <>
void build_q4_nibble_lut<SIMDLevel::AVX2>(
        const float* __restrict rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* __restrict lut_out,
        size_t& sum_qq);

template <>
void build_q4_nibble_lut<SIMDLevel::AVX512>(
        const float* __restrict rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* __restrict lut_out,
        size_t& sum_qq);

template <>
void build_q4_nibble_lut<SIMDLevel::AVX512_VPOPCNT>(
        const float* __restrict rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* __restrict lut_out,
        size_t& sum_qq);

/// Scan list-major transposed nibble-packed sign bits against 16-byte LUTs
/// with SoA factors (AVX2 kBlk=32, AVX512 kBlk=64). Writes surviving vector
/// indices into ref_out and returns their count.
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline size_t scan_stage1_nibble_lut(
        const uint8_t* __restrict lut,
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* __restrict ref_out) {
    (void)lut;
    (void)nib_pack;
    (void)pop;
    (void)fac0;
    (void)fac1;
    (void)fac2;
    (void)m_nib;
    (void)list_size;
    (void)is_l2;
    (void)qr_l2;
    (void)c1;
    (void)c2;
    (void)c34;
    (void)g_error;
    (void)qr_norm_ip;
    (void)thresh;
    (void)ref_out;
    return 0;
}

template <>
size_t scan_stage1_nibble_lut<SIMDLevel::AVX2>(
        const uint8_t* __restrict lut,
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* __restrict ref_out);

template <>
size_t scan_stage1_nibble_lut<SIMDLevel::AVX512>(
        const uint8_t* __restrict lut,
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* __restrict ref_out);

template <>
size_t scan_stage1_nibble_lut<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* __restrict lut,
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* __restrict ref_out);

/// 4-query batched nibble-LUT Stage-1 scan: loads nib_pack and SoA factors
/// ONCE for 4 queries simultaneously (4x less memory traffic on Stage-1!).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline void scan_stage1_nibble_lut_4q(
        const uint8_t* const lut[4],
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        const float qr_l2[4],
        const float c1[4],
        const float c2[4],
        const float c34[4],
        const float g_error[4],
        const float qr_norm_ip[4],
        const float thresh[4],
        uint32_t* ref_out[4],
        size_t nref_out[4]) {
    for (int u = 0; u < 4; ++u) {
        nref_out[u] = scan_stage1_nibble_lut<SL>(
                lut[u],
                nib_pack,
                pop,
                fac0,
                fac1,
                fac2,
                m_nib,
                list_size,
                is_l2,
                qr_l2[u],
                c1[u],
                c2[u],
                c34[u],
                g_error[u],
                qr_norm_ip[u],
                thresh[u],
                ref_out[u]);
    }
}

template <>
void scan_stage1_nibble_lut_4q<SIMDLevel::AVX2>(
        const uint8_t* const lut[4],
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        const float qr_l2[4],
        const float c1[4],
        const float c2[4],
        const float c34[4],
        const float g_error[4],
        const float qr_norm_ip[4],
        const float thresh[4],
        uint32_t* ref_out[4],
        size_t nref_out[4]);

template <>
void scan_stage1_nibble_lut_4q<SIMDLevel::AVX512>(
        const uint8_t* const lut[4],
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        const float qr_l2[4],
        const float c1[4],
        const float c2[4],
        const float c34[4],
        const float g_error[4],
        const float qr_norm_ip[4],
        const float thresh[4],
        uint32_t* ref_out[4],
        size_t nref_out[4]);

template <>
void scan_stage1_nibble_lut_4q<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* const lut[4],
        const uint8_t* __restrict nib_pack,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t m_nib,
        size_t list_size,
        bool is_l2,
        const float qr_l2[4],
        const float c1[4],
        const float c2[4],
        const float c34[4],
        const float g_error[4],
        const float qr_norm_ip[4],
        const float thresh[4],
        uint32_t* ref_out[4],
        size_t nref_out[4]);

/// Scan compact 64B-padded sign bits with precomputed SoA popcounts/factors
/// against 4 padded query bit-planes (AVX-512 VPOPCNTDQ list-major Stage-1).
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
inline size_t scan_stage1_compact_q4(
        const uint8_t* __restrict query_planes_padded,
        const uint8_t* __restrict compact_signs,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t sign_stride,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* __restrict ref_out) {
    (void)query_planes_padded;
    (void)compact_signs;
    (void)pop;
    (void)fac0;
    (void)fac1;
    (void)fac2;
    (void)sign_stride;
    (void)list_size;
    (void)is_l2;
    (void)qr_l2;
    (void)c1;
    (void)c2;
    (void)c34;
    (void)g_error;
    (void)qr_norm_ip;
    (void)thresh;
    (void)ref_out;
    return 0;
}

template <>
size_t scan_stage1_compact_q4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* __restrict query_planes_padded,
        const uint8_t* __restrict compact_signs,
        const float* __restrict pop,
        const float* __restrict fac0,
        const float* __restrict fac1,
        const float* __restrict fac2,
        size_t sign_stride,
        size_t list_size,
        bool is_l2,
        float qr_l2,
        float c1,
        float c2,
        float c34,
        float g_error,
        float qr_norm_ip,
        float thresh,
        uint32_t* __restrict ref_out);

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

/**
 * compute_inner_product with the sign term supplied by the caller:
 *
 *   (1 << ex_bits) * sign_ip + sum_i rotated_q[i] * ex_i + cb * q_sum
 *
 * With sign_ip = fvec_masked_sum(rotated_q, sign_bits, d) and
 * q_sum = sum_i rotated_q[i], this equals
 * compute_inner_product(sign_bits, ex_code, rotated_q, d, ex_bits, cb) up to
 * float rounding. It serves codes whose sign bits are not stored next to
 * ex_code, e.g. split between memory and disk: the caller accumulates the
 * sign term piece by piece with fvec_masked_sum. q_sum depends on the
 * query only, so it can be computed once per query.
 *
 * Unlike compute_inner_product, this reads only the (d * ex_bits + 7) / 8
 * bytes of ex_code and never the bytes after them.
 *
 * @param ex_code    packed extra-bit codes (ex_bits bits/dim); may be null
 *                   when ex_bits == 0
 * @param rotated_q  rotated query vector (float[d])
 * @param d          dimensionality
 * @param ex_bits    number of extra bits per dimension, in [0, 8]
 * @param cb         constant bias: -(2^ex_bits - 0.5)
 * @param sign_ip    sum_i rotated_q[i] * sign_i
 * @param q_sum      sum_i rotated_q[i]
 * @return           inner product value
 */
template <SIMDLevel SL = SINGLE_SIMD_LEVEL>
float compute_inner_product_with_sign_ip(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb,
        float sign_ip,
        float q_sum);

/// SIMD levels with a split inner-product kernel.
constexpr int RABITQ_SPLIT_IP_SIMD_LEVELS = (1 << int(SIMDLevel::NONE)) |
        (1 << int(SIMDLevel::AVX2)) | (1 << int(SIMDLevel::AVX512));

/// Load the code bytes at ex_code + offset into the low bytes of a uint64,
/// reading 8 bytes when they all lie within the first total_bytes bytes of
/// ex_code and only the remaining ones otherwise.
static inline uint64_t load_ex_code_window(
        const uint8_t* ex_code,
        size_t offset,
        size_t total_bytes) {
    uint64_t window = 0;
    if (offset + sizeof(window) <= total_bytes) {
        memcpy(&window, ex_code + offset, sizeof(window));
    } else {
        memcpy(&window, ex_code + offset, total_bytes - offset);
    }
    return window;
}

/// Scalar sum over [start, d) of rotated_q[i] * ex_i, for ex_bits in [1, 8].
/// Reads only the (d * ex_bits + 7) / 8 bytes of ex_code. Also serves as the
/// tail handler of the SIMD kernels.
static inline float ex_ip_scalar(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t start,
        size_t d,
        size_t ex_bits) {
    float result = 0.0f;
    if (ex_bits == 8) {
        for (size_t i = start; i < d; ++i) {
            result += rotated_q[i] * static_cast<float>(ex_code[i]);
        }
        return result;
    }
    const unsigned code_mask = (1u << ex_bits) - 1;
    for (size_t i = start; i < d; i++) {
        const size_t bit_pos = i * ex_bits;
        const size_t byte_idx = bit_pos / 8;
        const size_t bit_offset = bit_pos % 8;
        // With ex_bits <= 8 a code spans at most two bytes.
        unsigned raw = ex_code[byte_idx];
        if (bit_offset + ex_bits > 8) {
            raw |= static_cast<unsigned>(ex_code[byte_idx + 1]) << 8;
        }
        const unsigned ex_val = (raw >> bit_offset) & code_mask;
        result += rotated_q[i] * static_cast<float>(ex_val);
    }
    return result;
}

/// The terms compute_inner_product_with_sign_ip adds to the extra-bit inner
/// product ex_ip.
static inline float add_sign_and_bias_terms(
        float ex_ip,
        size_t ex_bits,
        float cb,
        float sign_ip,
        float q_sum) {
    return static_cast<float>(1u << ex_bits) * sign_ip + ex_ip + cb * q_sum;
}

template <>
inline float compute_inner_product_with_sign_ip<SIMDLevel::NONE>(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb,
        float sign_ip,
        float q_sum) {
    const float ex_ip = ex_bits == 0
            ? 0.0f
            : ex_ip_scalar(ex_code, rotated_q, 0, d, ex_bits);
    return add_sign_and_bias_terms(ex_ip, ex_bits, cb, sign_ip, q_sum);
}

} // namespace faiss::rabitq::multibit
