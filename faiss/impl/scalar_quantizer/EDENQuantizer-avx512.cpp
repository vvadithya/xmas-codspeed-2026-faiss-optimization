/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/EDENQuantizer.h>
#include <faiss/impl/simdlib/simdlib_avx2.h>
#include <faiss/impl/simdlib/simdlib_avx512.h>
#include <faiss/utils/simd_impl/gemm_vnni_inl.h>

#include <immintrin.h>

namespace faiss {

namespace eden_distance {

namespace {

constexpr int kCodeDotLUTKindHalfByte = 2;

inline __m512i load_byte_indexes_16(const uint8_t* const code[16], size_t i) {
    return _mm512_set_epi32(
            code[15][i],
            code[14][i],
            code[13][i],
            code[12][i],
            code[11][i],
            code[10][i],
            code[9][i],
            code[8][i],
            code[7][i],
            code[6][i],
            code[5][i],
            code[4][i],
            code[3][i],
            code[2][i],
            code[1][i],
            code[0][i]);
}

inline __m512i load_low_half_byte_indexes_16(
        const uint8_t* const code[16],
        size_t i) {
    return _mm512_set_epi32(
            code[15][i] & 0x0f,
            code[14][i] & 0x0f,
            code[13][i] & 0x0f,
            code[12][i] & 0x0f,
            code[11][i] & 0x0f,
            code[10][i] & 0x0f,
            code[9][i] & 0x0f,
            code[8][i] & 0x0f,
            code[7][i] & 0x0f,
            code[6][i] & 0x0f,
            code[5][i] & 0x0f,
            code[4][i] & 0x0f,
            code[3][i] & 0x0f,
            code[2][i] & 0x0f,
            code[1][i] & 0x0f,
            code[0][i] & 0x0f);
}

inline __m512i load_high_half_byte_indexes_16(
        const uint8_t* const code[16],
        size_t i) {
    return _mm512_set_epi32(
            16 + (code[15][i] >> 4),
            16 + (code[14][i] >> 4),
            16 + (code[13][i] >> 4),
            16 + (code[12][i] >> 4),
            16 + (code[11][i] >> 4),
            16 + (code[10][i] >> 4),
            16 + (code[9][i] >> 4),
            16 + (code[8][i] >> 4),
            16 + (code[7][i] >> 4),
            16 + (code[6][i] >> 4),
            16 + (code[5][i] >> 4),
            16 + (code[4][i] >> 4),
            16 + (code[3][i] >> 4),
            16 + (code[2][i] >> 4),
            16 + (code[1][i] >> 4),
            16 + (code[0][i] >> 4));
}

inline __m512i load_byte_indexes_8(const uint8_t* const code[8], size_t i) {
    const __m256i indexes = _mm256_setr_epi32(
            code[0][i],
            code[1][i],
            code[2][i],
            code[3][i],
            code[4][i],
            code[5][i],
            code[6][i],
            code[7][i]);
    return _mm512_castsi256_si512(indexes);
}

inline __m512 gather_lower_8_lanes(const float* table, __m512i indexes) {
    constexpr __mmask16 active_lanes = 0x00ff;
    return _mm512_mask_i32gather_ps(
            _mm512_setzero_ps(), active_lanes, indexes, table, 4);
}

inline __m512i load_half_byte_indexes_8(
        const uint8_t* const code[8],
        size_t i) {
    return _mm512_set_epi32(
            16 + (code[7][i] >> 4),
            16 + (code[6][i] >> 4),
            16 + (code[5][i] >> 4),
            16 + (code[4][i] >> 4),
            16 + (code[3][i] >> 4),
            16 + (code[2][i] >> 4),
            16 + (code[1][i] >> 4),
            16 + (code[0][i] >> 4),
            code[7][i] & 0x0f,
            code[6][i] & 0x0f,
            code[5][i] & 0x0f,
            code[4][i] & 0x0f,
            code[3][i] & 0x0f,
            code[2][i] & 0x0f,
            code[1][i] & 0x0f,
            code[0][i] & 0x0f);
}

inline __m512i load_byte_pair_indexes_8(
        const uint8_t* const code[8],
        size_t i) {
    return _mm512_set_epi32(
            256 + code[7][i + 1],
            256 + code[6][i + 1],
            256 + code[5][i + 1],
            256 + code[4][i + 1],
            256 + code[3][i + 1],
            256 + code[2][i + 1],
            256 + code[1][i + 1],
            256 + code[0][i + 1],
            code[7][i],
            code[6][i],
            code[5][i],
            code[4][i],
            code[3][i],
            code[2][i],
            code[1][i],
            code[0][i]);
}

} // namespace

void compute_code_dot_lut_batch_8_avx512(
        const uint8_t* const code[8],
        const float* lut,
        int lut_kind,
        size_t packed_size,
        float dots[8]) {
    __m512 acc = _mm512_setzero_ps();

    if (lut_kind == kCodeDotLUTKindHalfByte) {
        for (size_t i = 0; i < packed_size; i++) {
            acc = _mm512_add_ps(
                    acc,
                    _mm512_i32gather_ps(
                            load_half_byte_indexes_8(code, i), lut, 4));
            lut += 32;
        }
    } else {
        size_t i = 0;
        for (; i + 1 < packed_size; i += 2) {
            acc = _mm512_add_ps(
                    acc,
                    _mm512_i32gather_ps(
                            load_byte_pair_indexes_8(code, i), lut, 4));
            lut += 512;
        }
        if (i < packed_size) {
            acc = _mm512_add_ps(
                    acc,
                    gather_lower_8_lanes(lut, load_byte_indexes_8(code, i)));
        }
    }

    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, acc);
    for (size_t i = 0; i < 8; i++) {
        dots[i] = lanes[i] + lanes[i + 8];
    }
}

void compute_code_dot_lut_batch_16_avx512(
        const uint8_t* const code[16],
        const float* lut,
        int lut_kind,
        size_t packed_size,
        float dots[16]) {
    __m512 acc = _mm512_setzero_ps();

    if (lut_kind == kCodeDotLUTKindHalfByte) {
        const __m512i mask_lo = _mm512_set1_epi32(0x0f);
        for (size_t i = 0; i < packed_size; i++) {
            const __m512i bytes = load_byte_indexes_16(code, i);
            const __m512i lo = _mm512_and_si512(bytes, mask_lo);
            const __m512i hi = _mm512_srli_epi32(bytes, 4);
            const __m512 lut_lo = _mm512_loadu_ps(lut);
            const __m512 lut_hi = _mm512_loadu_ps(lut + 16);
            acc = _mm512_add_ps(acc, _mm512_permutexvar_ps(lo, lut_lo));
            acc = _mm512_add_ps(acc, _mm512_permutexvar_ps(hi, lut_hi));
            lut += 32;
        }
    } else {
        for (size_t i = 0; i < packed_size; i++) {
            acc = _mm512_add_ps(
                    acc,
                    _mm512_i32gather_ps(load_byte_indexes_16(code, i), lut, 4));
            lut += 256;
        }
    }

    _mm512_storeu_ps(dots, acc);
}

static inline __m512 decode_16_nibbles_avx512(
        const uint8_t* code_ptr,
        __m512 sc,
        __m128i mask_0f) {
    __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code_ptr));
    __m128i lo = _mm_and_si128(raw8, mask_0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f);
    __m128i nibs16 = _mm_unpacklo_epi8(lo, hi);
    __m512i idx16 = _mm512_cvtepu8_epi32(nibs16);
    return _mm512_permutexvar_ps(idx16, sc);
}

static inline float exact_4bit_dot_avx512(
        const float* __restrict q,
        const uint8_t* __restrict c,
        const float* __restrict scalar_centroids,
        size_t d) {
    const __m512 sc = _mm512_loadu_ps(scalar_centroids);
    const __m128i mask_0f = _mm_set1_epi8(0x0f);
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    size_t dim = 0;
    for (; dim + 32 <= d; dim += 32) {
        a0 = _mm512_fmadd_ps(
                _mm512_loadu_ps(q + dim),
                decode_16_nibbles_avx512(c + (dim >> 1), sc, mask_0f),
                a0);
        a1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(q + dim + 16),
                decode_16_nibbles_avx512(c + ((dim + 16) >> 1), sc, mask_0f),
                a1);
    }
    for (; dim + 16 <= d; dim += 16) {
        a0 = _mm512_fmadd_ps(
                _mm512_loadu_ps(q + dim),
                decode_16_nibbles_avx512(c + (dim >> 1), sc, mask_0f),
                a0);
    }
    float dot = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; dim < d; ++dim) {
        dot += q[dim] * scalar_centroids[(c[dim >> 1] >> ((dim & 1) * 4)) & 0x0f];
    }
    return dot;
}

bool scan_4bit_multi_query_vnni_avx512(
        size_t nq,
        const float* dot_queries,
        const float* query_bases,
        const float* scalar_centroids,
        size_t d,
        size_t code_size,
        size_t packed_size,
        bool is_l2,
        size_t list_size,
        const uint8_t* codes,
        const idx_t* ids,
        InvertedListScanner::MultiQueryHits* hits) {
#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
    if (!x86_isa_caps::has_avx512_vnni() || d < 16 || d > 32768 ||
        list_size < 8 || nq < 4) {
        return false;
    }

    float c_min = scalar_centroids[0];
    float c_max = scalar_centroids[0];
    for (int t = 1; t < 16; ++t) {
        c_min = std::min(c_min, scalar_centroids[t]);
        c_max = std::max(c_max, scalar_centroids[t]);
    }
    const float c_span = c_max - c_min;
    if (!(c_span > 0.0f) || !std::isfinite(c_span)) {
        return false;
    }
    const float s_c = c_span / 255.0f;
    const float inv_sc = 255.0f / c_span;
    alignas(16) uint8_t u8_lut_arr[16];
    float max_err_c = 0.0f;
    for (int t = 0; t < 16; ++t) {
        int v = static_cast<int>(std::lrintf((scalar_centroids[t] - c_min) * inv_sc));
        v = std::max(0, std::min(255, v));
        u8_lut_arr[t] = static_cast<uint8_t>(v);
        float err = std::abs(scalar_centroids[t] - (c_min + s_c * static_cast<float>(v)));
        if (err > max_err_c) {
            max_err_c = err;
        }
    }
    const float err_c_norm = max_err_c * std::sqrt(static_cast<float>(d));

    const size_t k4 = (d + 3) >> 2;
    const size_t d_pad = k4 << 2;
    constexpr size_t kNR = 32;

    static thread_local std::vector<uint32_t> s_wq;
    static thread_local std::vector<float> s_qsum;
    static thread_local std::vector<float> s_qnorm;
    static thread_local std::vector<float> s_qscale;
    static thread_local std::vector<float> s_qerr;
    static thread_local std::vector<float> s_lthr;
    static thread_local std::vector<uint8_t> s_hbuilt;
    static thread_local std::vector<uint32_t> s_tmp_u8;
    static thread_local std::vector<uint32_t> s_bpack;

    if (s_wq.size() < nq * k4) {
        s_wq.resize(nq * k4);
    }
    if (s_qsum.size() < nq) {
        s_qsum.resize(nq);
        s_qnorm.resize(nq);
        s_qscale.resize(nq);
        s_qerr.resize(nq);
        s_lthr.resize(nq);
        s_hbuilt.resize(nq);
    }
    if (s_tmp_u8.size() < kNR * k4) {
        s_tmp_u8.resize(kNR * k4);
    }
    if (s_bpack.size() < k4 * kNR + 16) {
        s_bpack.resize(k4 * kNR + 16);
    }
    uint32_t* b_panel = reinterpret_cast<uint32_t*>(
            (reinterpret_cast<uintptr_t>(s_bpack.data()) + 63) & ~uintptr_t(63));

    constexpr float qmax_f = 127.0f;
    constexpr int32_t qmax_i = 127;
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));

    for (size_t q = 0; q < nq; ++q) {
        s_lthr[q] = hits[q].threshold;
        s_hbuilt[q] = 0;
        const float* qx = dot_queries + q * d;
        __m512 vsum0 = _mm512_setzero_ps(), vsum1 = _mm512_setzero_ps();
        __m512 vn0 = _mm512_setzero_ps(), vn1 = _mm512_setzero_ps();
        __m512 vmax = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 32 <= d; i += 32) {
            __m512 x0 = _mm512_loadu_ps(qx + i);
            __m512 x1 = _mm512_loadu_ps(qx + i + 16);
            vsum0 = _mm512_add_ps(vsum0, x0);
            vsum1 = _mm512_add_ps(vsum1, x1);
            vn0 = _mm512_fmadd_ps(x0, x0, vn0);
            vn1 = _mm512_fmadd_ps(x1, x1, vn1);
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(x0, sign_mask));
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(x1, sign_mask));
        }
        for (; i + 16 <= d; i += 16) {
            __m512 x0 = _mm512_loadu_ps(qx + i);
            vsum0 = _mm512_add_ps(vsum0, x0);
            vn0 = _mm512_fmadd_ps(x0, x0, vn0);
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(x0, sign_mask));
        }
        if (i < d) {
            __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
            __m512 x0 = _mm512_maskz_loadu_ps(m, qx + i);
            vsum0 = _mm512_add_ps(vsum0, x0);
            vn0 = _mm512_fmadd_ps(x0, x0, vn0);
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(x0, sign_mask));
        }
        s_qsum[q] = _mm512_reduce_add_ps(_mm512_add_ps(vsum0, vsum1));
        s_qnorm[q] = std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(vn0, vn1)));
        const float max_abs = _mm512_reduce_max_ps(vmax);

        int8_t* wqi = reinterpret_cast<int8_t*>(s_wq.data() + q * k4);
        if (d < d_pad) {
            s_wq[q * k4 + k4 - 1] = 0;
        }
        if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
            std::memset(wqi, 0, d_pad);
            s_qscale[q] = 0.0f;
            s_qerr[q] = std::isfinite(max_abs)
                    ? 0.0f
                    : std::numeric_limits<float>::infinity();
        } else {
            const float scale = max_abs / qmax_f;
            const float inv_scale = qmax_f / max_abs;
            const __m512 v_inv = _mm512_set1_ps(inv_scale);
            const __m512 v_sc = _mm512_set1_ps(scale);
            const __m512i v_lo = _mm512_set1_epi32(-qmax_i);
            const __m512i v_hi = _mm512_set1_epi32(qmax_i);
            __m512 err_acc = _mm512_setzero_ps();
            size_t k = 0;
            for (; k + 16 <= d; k += 16) {
                __m512 x0 = _mm512_loadu_ps(qx + k);
                __m512i qi32 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, v_inv));
                qi32 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, qi32));
                _mm_storeu_si128(
                        reinterpret_cast<__m128i*>(wqi + k),
                        _mm512_cvtepi32_epi8(qi32));
                __m512 diff = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(qi32), v_sc, x0);
                err_acc = _mm512_fmadd_ps(diff, diff, err_acc);
            }
            float err2 = _mm512_reduce_add_ps(err_acc);
            for (; k < d; ++k) {
                int qi32 = static_cast<int>(std::lrintf(qx[k] * inv_scale));
                qi32 = std::max(-qmax_i, std::min(qmax_i, qi32));
                wqi[k] = static_cast<int8_t>(qi32);
                float diff = qx[k] - scale * static_cast<float>(qi32);
                err2 += diff * diff;
            }
            s_qscale[q] = scale;
            s_qerr[q] = std::sqrt(err2);
        }
    }

    const __m256i v_lut256 = _mm256_broadcastsi128_si256(
            _mm_load_si128(reinterpret_cast<const __m128i*>(u8_lut_arr)));
    const __m128i v_lut128 = _mm_load_si128(
            reinterpret_cast<const __m128i*>(u8_lut_arr));
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0f);
    const __m256i mask_0f_256 = _mm256_set1_epi8(0x0f);

    alignas(64) float f_scale[kNR];
    alignas(64) float f_abs_scale[kNR];
    alignas(64) float f_l2term[kNR];
    alignas(64) float u_norm[kNR];
    alignas(64) int32_t dot_out[12][kNR];
    const float eps_rel = std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);

    for (size_t j0 = 0; j0 < list_size; j0 += kNR) {
        const size_t nr = std::min(kNR, list_size - j0);

        // Decode nr 4-bit codes ONCE into u8 via vpshufb + compute u_norm!
        for (size_t r = 0; r < nr; ++r) {
            const uint8_t* cj = codes + (j0 + r) * code_size;
            const auto* fj = reinterpret_cast<const EDENCodeFactors*>(
                    cj + packed_size);
            f_scale[r] = fj->scale;
            f_abs_scale[r] = std::abs(fj->scale);
            f_l2term[r] = fj->l2_norm_term;

            uint8_t* dst = reinterpret_cast<uint8_t*>(s_tmp_u8.data() + r * k4);
            if (d < d_pad) {
                s_tmp_u8[r * k4 + k4 - 1] = 0;
            }
            __m512i usq = _mm512_setzero_si512();
            size_t dim = 0;
            for (; dim + 32 <= d; dim += 32) {
                // 16 bytes -> 32 nibbles -> 32 u8 via vpshufb
                const __m128i raw16 = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(cj + (dim >> 1)));
                const __m128i lo = _mm_and_si128(raw16, mask_0f_128);
                const __m128i hi =
                        _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f_128);
                const __m128i n0 = _mm_unpacklo_epi8(lo, hi);
                const __m128i n1 = _mm_unpackhi_epi8(lo, hi);
                const __m256i nibs32 = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(n0), n1, 1);
                const __m256i u32 = _mm256_shuffle_epi8(v_lut256, nibs32);
                _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(dst + dim), u32);
                const __m512i u16 = _mm512_cvtepu8_epi16(u32);
                usq = _mm512_add_epi32(usq, _mm512_madd_epi16(u16, u16));
            }
            int32_t usum = _mm512_reduce_add_epi32(usq);
            for (; dim + 16 <= d; dim += 16) {
                const __m128i raw8 = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i*>(cj + (dim >> 1)));
                const __m128i lo = _mm_and_si128(raw8, mask_0f_128);
                const __m128i hi =
                        _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f_128);
                const __m128i nibs16 = _mm_unpacklo_epi8(lo, hi);
                const __m128i u16b = _mm_shuffle_epi8(v_lut128, nibs16);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + dim), u16b);
                const __m256i u16 = _mm256_cvtepu8_epi16(u16b);
                const __m256i sq = _mm256_madd_epi16(u16, u16);
                __m128i s128 = _mm_add_epi32(
                        _mm256_castsi256_si128(sq),
                        _mm256_extracti128_si256(sq, 1));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
                usum += _mm_cvtsi128_si32(s128);
            }
            for (; dim < d; ++dim) {
                uint8_t u = u8_lut_arr[(cj[dim >> 1] >> ((dim & 1) * 4)) & 0x0f];
                dst[dim] = u;
                usum += int32_t(u) * int32_t(u);
            }
            u_norm[r] = std::sqrt(static_cast<float>(usum));
        }

        gemm_vnni_detail::pack_rows_k4_u32<kNR>(
                s_tmp_u8.data(), k4, nr, b_panel);

        const uint32_t* wq_u32 = s_wq.data();
        for (size_t qi = 0; qi < nq; qi += 12) {
            const size_t m_cnt = std::min<size_t>(12, nq - qi);
            const uint32_t* qs[12];
            for (size_t u = 0; u < m_cnt; ++u) {
                qs[u] = wq_u32 + (qi + u) * k4;
            }
            for (size_t u = m_cnt; u < 12; ++u) {
                qs[u] = qs[0];
            }
            gemm_vnni_detail::micro_mx32_vnni_avx512(
                    m_cnt, qs, b_panel, k4, dot_out);

            for (size_t u = 0; u < m_cnt; ++u) {
                const size_t q = qi + u;
                auto& hq = hits[q];
                float local_thr = s_lthr[q];
                bool hb = (s_hbuilt[q] != 0);
                const float* qx = dot_queries + q * d;
                const float qbase = query_bases[q];
                const float cmin_qsum = c_min * s_qsum[q];
                const float sc_qs = s_c * s_qscale[q];
                const float sc_qe = s_c * s_qerr[q];
                const float qn_ec = s_qnorm[q] * err_c_norm;
                const int32_t* dq = dot_out[u];

                const __m512 v_qbase = _mm512_set1_ps(qbase);
                const __m512 v_cmin_qs = _mm512_set1_ps(cmin_qsum);
                const __m512 v_sc_qs = _mm512_set1_ps(sc_qs);
                const __m512 v_sc_qe = _mm512_set1_ps(sc_qe);
                const __m512 v_qn_ec = _mm512_set1_ps(qn_ec);
                const __m512 v_eps = _mm512_set1_ps(eps_rel);
                const __m512 v_zero = _mm512_setzero_ps();
                const __m512 v_neg2 = _mm512_set1_ps(-2.0f);
                const __m512 v_two = _mm512_set1_ps(2.0f);
                __m512 v_tq = _mm512_set1_ps(local_thr);

                size_t r = 0;
                for (; r + 16 <= nr; r += 16) {
                    const __m512 v_dot = _mm512_fmadd_ps(
                            v_sc_qs,
                            _mm512_cvtepi32_ps(_mm512_load_si512(
                                    reinterpret_cast<const __m512i*>(dq + r))),
                            v_cmin_qs);
                    const __m512 v_un = _mm512_load_ps(u_norm + r);
                    const __m512 v_fsc = _mm512_load_ps(f_scale + r);
                    const __m512 v_afsc = _mm512_load_ps(f_abs_scale + r);
                    const __m512 v_derr =
                            _mm512_fmadd_ps(v_sc_qe, v_un, v_qn_ec);

                    uint32_t mask = 0;
                    if (is_l2) {
                        const __m512 v_l2t = _mm512_load_ps(f_l2term + r);
                        const __m512 v_nsum = _mm512_add_ps(v_qbase, v_l2t);
                        const __m512 v_est = _mm512_fmadd_ps(
                                _mm512_mul_ps(v_neg2, v_fsc), v_dot, v_nsum);
                        const __m512 v_err = _mm512_fmadd_ps(
                                _mm512_mul_ps(v_two, v_afsc),
                                v_derr,
                                _mm512_mul_ps(v_nsum, v_eps));
                        const __m512 v_lb = _mm512_max_ps(
                                v_zero, _mm512_sub_ps(v_est, v_err));
                        mask = static_cast<uint32_t>(
                                _mm512_cmp_ps_mask(v_lb, v_tq, _CMP_NGE_UQ));
                    } else {
                        const __m512 v_est =
                                _mm512_fmadd_ps(v_fsc, v_dot, v_qbase);
                        const __m512 v_err = _mm512_fmadd_ps(
                                v_afsc,
                                v_derr,
                                _mm512_mul_ps(
                                        _mm512_add_ps(
                                                _mm512_and_ps(v_est, sign_mask),
                                                _mm512_set1_ps(1.0f)),
                                        v_eps));
                        const __m512 v_ub = _mm512_add_ps(v_est, v_err);
                        mask = static_cast<uint32_t>(
                                _mm512_cmp_ps_mask(v_ub, v_tq, _CMP_NLE_UQ));
                    }

                    while (mask) {
                        const size_t idx_r = r + __builtin_ctz(mask);
                        mask &= mask - 1;
                        const uint8_t* cr = codes + (j0 + idx_r) * code_size;
                        const float exact_dot = exact_4bit_dot_avx512(
                                qx, cr, scalar_centroids, d);
                        if (is_l2) {
                            float dis = qbase + f_l2term[idx_r] -
                                    2.0f * f_scale[idx_r] * exact_dot;
                            if (dis < 0.0f) {
                                dis = 0.0f;
                            }
                            if (dis < local_thr) {
                                gemm_vnni_detail::push_ivf_hit_bounded_dir<false>(
                                        hq, dis, ids[j0 + idx_r], hb, local_thr);
                                v_tq = _mm512_set1_ps(local_thr);
                            }
                        } else {
                            float dis = qbase + f_scale[idx_r] * exact_dot;
                            if (dis > local_thr) {
                                gemm_vnni_detail::push_ivf_hit_bounded_dir<true>(
                                        hq, dis, ids[j0 + idx_r], hb, local_thr);
                                v_tq = _mm512_set1_ps(local_thr);
                            }
                        }
                    }
                }
                for (; r < nr; ++r) {
                    const float dot_est =
                            cmin_qsum + sc_qs * static_cast<float>(dq[r]);
                    const float derr = sc_qe * u_norm[r] + qn_ec;
                    if (is_l2) {
                        const float nsum = qbase + f_l2term[r];
                        const float est = nsum - 2.0f * f_scale[r] * dot_est;
                        const float err =
                                2.0f * f_abs_scale[r] * derr + nsum * eps_rel;
                        const float lb = std::max(0.0f, est - err);
                        if (!(lb >= local_thr)) {
                            const uint8_t* cr = codes + (j0 + r) * code_size;
                            float dis = nsum -
                                    2.0f * f_scale[r] *
                                            exact_4bit_dot_avx512(
                                                    qx, cr, scalar_centroids, d);
                            if (dis < 0.0f) {
                                dis = 0.0f;
                            }
                            if (dis < local_thr) {
                                gemm_vnni_detail::push_ivf_hit_bounded_dir<false>(
                                        hq, dis, ids[j0 + r], hb, local_thr);
                            }
                        }
                    } else {
                        const float est = qbase + f_scale[r] * dot_est;
                        const float err = f_abs_scale[r] * derr +
                                (std::abs(est) + 1.0f) * eps_rel;
                        if (!(est + err <= local_thr)) {
                            const uint8_t* cr = codes + (j0 + r) * code_size;
                            float dis = qbase +
                                    f_scale[r] *
                                            exact_4bit_dot_avx512(
                                                    qx, cr, scalar_centroids, d);
                            if (dis > local_thr) {
                                gemm_vnni_detail::push_ivf_hit_bounded_dir<true>(
                                        hq, dis, ids[j0 + r], hb, local_thr);
                            }
                        }
                    }
                }
                s_lthr[q] = local_thr;
                s_hbuilt[q] = hb ? 1 : 0;
            }
        }
    }
    return true;
#else
    (void)nq; (void)dot_queries; (void)query_bases; (void)scalar_centroids;
    (void)d; (void)code_size; (void)packed_size; (void)is_l2;
    (void)list_size; (void)codes; (void)ids; (void)hits;
    return false;
#endif
}

void compute_4bit_dots_8x3_avx512(
        const float* __restrict q0,
        const float* __restrict q1,
        const float* __restrict q2,
        const float* __restrict q3,
        const float* __restrict q4,
        const float* __restrict q5,
        const float* __restrict q6,
        const float* __restrict q7,
        const uint8_t* __restrict c0,
        const uint8_t* __restrict c1,
        const uint8_t* __restrict c2,
        const float* __restrict scalar_centroids,
        size_t d,
        float out[24]) {
    const __m512 sc = _mm512_loadu_ps(scalar_centroids);
    const __m128i mask_0f = _mm_set1_epi8(0x0f);

    // 8 queries x 3 codes = 24 ZMM accumulators + 1 sc + 3 vc + 1 vq = 29 ZMM (zero spills!)
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps(), a42 = _mm512_setzero_ps();
    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps(), a52 = _mm512_setzero_ps();
    __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps(), a62 = _mm512_setzero_ps();
    __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps(), a72 = _mm512_setzero_ps();

    size_t dim = 0;
    for (; dim + 16 <= d; dim += 16) {
        const size_t boff = dim >> 1;
        __m512 vc0 = decode_16_nibbles_avx512(c0 + boff, sc, mask_0f);
        __m512 vc1 = decode_16_nibbles_avx512(c1 + boff, sc, mask_0f);
        __m512 vc2 = decode_16_nibbles_avx512(c2 + boff, sc, mask_0f);

        __m512 vq = _mm512_loadu_ps(q0 + dim);
        a00 = _mm512_fmadd_ps(vq, vc0, a00);
        a01 = _mm512_fmadd_ps(vq, vc1, a01);
        a02 = _mm512_fmadd_ps(vq, vc2, a02);

        vq = _mm512_loadu_ps(q1 + dim);
        a10 = _mm512_fmadd_ps(vq, vc0, a10);
        a11 = _mm512_fmadd_ps(vq, vc1, a11);
        a12 = _mm512_fmadd_ps(vq, vc2, a12);

        vq = _mm512_loadu_ps(q2 + dim);
        a20 = _mm512_fmadd_ps(vq, vc0, a20);
        a21 = _mm512_fmadd_ps(vq, vc1, a21);
        a22 = _mm512_fmadd_ps(vq, vc2, a22);

        vq = _mm512_loadu_ps(q3 + dim);
        a30 = _mm512_fmadd_ps(vq, vc0, a30);
        a31 = _mm512_fmadd_ps(vq, vc1, a31);
        a32 = _mm512_fmadd_ps(vq, vc2, a32);

        vq = _mm512_loadu_ps(q4 + dim);
        a40 = _mm512_fmadd_ps(vq, vc0, a40);
        a41 = _mm512_fmadd_ps(vq, vc1, a41);
        a42 = _mm512_fmadd_ps(vq, vc2, a42);

        vq = _mm512_loadu_ps(q5 + dim);
        a50 = _mm512_fmadd_ps(vq, vc0, a50);
        a51 = _mm512_fmadd_ps(vq, vc1, a51);
        a52 = _mm512_fmadd_ps(vq, vc2, a52);

        vq = _mm512_loadu_ps(q6 + dim);
        a60 = _mm512_fmadd_ps(vq, vc0, a60);
        a61 = _mm512_fmadd_ps(vq, vc1, a61);
        a62 = _mm512_fmadd_ps(vq, vc2, a62);

        vq = _mm512_loadu_ps(q7 + dim);
        a70 = _mm512_fmadd_ps(vq, vc0, a70);
        a71 = _mm512_fmadd_ps(vq, vc1, a71);
        a72 = _mm512_fmadd_ps(vq, vc2, a72);
    }

    out[0] = _mm512_reduce_add_ps(a00);  out[1] = _mm512_reduce_add_ps(a01);  out[2] = _mm512_reduce_add_ps(a02);
    out[3] = _mm512_reduce_add_ps(a10);  out[4] = _mm512_reduce_add_ps(a11);  out[5] = _mm512_reduce_add_ps(a12);
    out[6] = _mm512_reduce_add_ps(a20);  out[7] = _mm512_reduce_add_ps(a21);  out[8] = _mm512_reduce_add_ps(a22);
    out[9] = _mm512_reduce_add_ps(a30);  out[10] = _mm512_reduce_add_ps(a31); out[11] = _mm512_reduce_add_ps(a32);
    out[12] = _mm512_reduce_add_ps(a40); out[13] = _mm512_reduce_add_ps(a41); out[14] = _mm512_reduce_add_ps(a42);
    out[15] = _mm512_reduce_add_ps(a50); out[16] = _mm512_reduce_add_ps(a51); out[17] = _mm512_reduce_add_ps(a52);
    out[18] = _mm512_reduce_add_ps(a60); out[19] = _mm512_reduce_add_ps(a61); out[20] = _mm512_reduce_add_ps(a62);
    out[21] = _mm512_reduce_add_ps(a70); out[22] = _mm512_reduce_add_ps(a71); out[23] = _mm512_reduce_add_ps(a72);

    const float* qs[8] = {q0, q1, q2, q3, q4, q5, q6, q7};
    for (; dim < d; ++dim) {
        const size_t bi = dim >> 1;
        const int sh = static_cast<int>((dim & 1) * 4);
        float cv0 = scalar_centroids[(c0[bi] >> sh) & 0x0f];
        float cv1 = scalar_centroids[(c1[bi] >> sh) & 0x0f];
        float cv2 = scalar_centroids[(c2[bi] >> sh) & 0x0f];
        for (int q = 0; q < 8; ++q) {
            float qv = qs[q][dim];
            out[q * 3 + 0] += qv * cv0;
            out[q * 3 + 1] += qv * cv1;
            out[q * 3 + 2] += qv * cv2;
        }
    }
}

void compute_4bit_dots_8x2_avx512(
        const float* __restrict q0,
        const float* __restrict q1,
        const float* __restrict q2,
        const float* __restrict q3,
        const float* __restrict q4,
        const float* __restrict q5,
        const float* __restrict q6,
        const float* __restrict q7,
        const uint8_t* __restrict c0,
        const uint8_t* __restrict c1,
        const float* __restrict scalar_centroids,
        size_t d,
        float out[16]) {
    const __m512 sc = _mm512_loadu_ps(scalar_centroids);
    const __m128i mask_0f = _mm_set1_epi8(0x0f);

    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps();
    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps();
    __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps();
    __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps();

    size_t dim = 0;
    for (; dim + 16 <= d; dim += 16) {
        const size_t boff = dim >> 1;
        __m512 vc0 = decode_16_nibbles_avx512(c0 + boff, sc, mask_0f);
        __m512 vc1 = decode_16_nibbles_avx512(c1 + boff, sc, mask_0f);

        __m512 vq = _mm512_loadu_ps(q0 + dim);
        a00 = _mm512_fmadd_ps(vq, vc0, a00);
        a01 = _mm512_fmadd_ps(vq, vc1, a01);

        vq = _mm512_loadu_ps(q1 + dim);
        a10 = _mm512_fmadd_ps(vq, vc0, a10);
        a11 = _mm512_fmadd_ps(vq, vc1, a11);

        vq = _mm512_loadu_ps(q2 + dim);
        a20 = _mm512_fmadd_ps(vq, vc0, a20);
        a21 = _mm512_fmadd_ps(vq, vc1, a21);

        vq = _mm512_loadu_ps(q3 + dim);
        a30 = _mm512_fmadd_ps(vq, vc0, a30);
        a31 = _mm512_fmadd_ps(vq, vc1, a31);

        vq = _mm512_loadu_ps(q4 + dim);
        a40 = _mm512_fmadd_ps(vq, vc0, a40);
        a41 = _mm512_fmadd_ps(vq, vc1, a41);

        vq = _mm512_loadu_ps(q5 + dim);
        a50 = _mm512_fmadd_ps(vq, vc0, a50);
        a51 = _mm512_fmadd_ps(vq, vc1, a51);

        vq = _mm512_loadu_ps(q6 + dim);
        a60 = _mm512_fmadd_ps(vq, vc0, a60);
        a61 = _mm512_fmadd_ps(vq, vc1, a61);

        vq = _mm512_loadu_ps(q7 + dim);
        a70 = _mm512_fmadd_ps(vq, vc0, a70);
        a71 = _mm512_fmadd_ps(vq, vc1, a71);
    }

    out[0] = _mm512_reduce_add_ps(a00);  out[1] = _mm512_reduce_add_ps(a01);
    out[2] = _mm512_reduce_add_ps(a10);  out[3] = _mm512_reduce_add_ps(a11);
    out[4] = _mm512_reduce_add_ps(a20);  out[5] = _mm512_reduce_add_ps(a21);
    out[6] = _mm512_reduce_add_ps(a30);  out[7] = _mm512_reduce_add_ps(a31);
    out[8] = _mm512_reduce_add_ps(a40);  out[9] = _mm512_reduce_add_ps(a41);
    out[10] = _mm512_reduce_add_ps(a50); out[11] = _mm512_reduce_add_ps(a51);
    out[12] = _mm512_reduce_add_ps(a60); out[13] = _mm512_reduce_add_ps(a61);
    out[14] = _mm512_reduce_add_ps(a70); out[15] = _mm512_reduce_add_ps(a71);

    const float* qs[8] = {q0, q1, q2, q3, q4, q5, q6, q7};
    for (; dim < d; ++dim) {
        const size_t bi = dim >> 1;
        const int sh = static_cast<int>((dim & 1) * 4);
        float cv0 = scalar_centroids[(c0[bi] >> sh) & 0x0f];
        float cv1 = scalar_centroids[(c1[bi] >> sh) & 0x0f];
        for (int q = 0; q < 8; ++q) {
            float qv = qs[q][dim];
            out[q * 2 + 0] += qv * cv0;
            out[q * 2 + 1] += qv * cv1;
        }
    }
}

void compute_4bit_dots_1x4_avx512(
        const float* __restrict q0,
        const uint8_t* __restrict c0,
        const uint8_t* __restrict c1,
        const uint8_t* __restrict c2,
        const uint8_t* __restrict c3,
        const float* __restrict scalar_centroids,
        size_t d,
        float out[4]) {
    const __m512 sc = _mm512_loadu_ps(scalar_centroids);
    const __m128i mask_0f = _mm_set1_epi8(0x0f);

    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps();

    size_t dim = 0;
    for (; dim + 16 <= d; dim += 16) {
        const size_t boff = dim >> 1;
        __m512 vq = _mm512_loadu_ps(q0 + dim);
        a0 = _mm512_fmadd_ps(
                vq, decode_16_nibbles_avx512(c0 + boff, sc, mask_0f), a0);
        a1 = _mm512_fmadd_ps(
                vq, decode_16_nibbles_avx512(c1 + boff, sc, mask_0f), a1);
        a2 = _mm512_fmadd_ps(
                vq, decode_16_nibbles_avx512(c2 + boff, sc, mask_0f), a2);
        a3 = _mm512_fmadd_ps(
                vq, decode_16_nibbles_avx512(c3 + boff, sc, mask_0f), a3);
    }

    out[0] = _mm512_reduce_add_ps(a0);
    out[1] = _mm512_reduce_add_ps(a1);
    out[2] = _mm512_reduce_add_ps(a2);
    out[3] = _mm512_reduce_add_ps(a3);

    const uint8_t* cs[4] = {c0, c1, c2, c3};
    for (; dim < d; ++dim) {
        const size_t byte_i = dim >> 1;
        const int shift = static_cast<int>((dim & 1) * 4);
        float qv = q0[dim];
        for (int v = 0; v < 4; ++v) {
            out[v] += qv * scalar_centroids[(cs[v][byte_i] >> shift) & 0x0f];
        }
    }
}

} // namespace eden_distance

} // namespace faiss
