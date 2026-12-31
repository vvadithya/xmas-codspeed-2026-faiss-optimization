/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/EDENQuantizer.h>
#include <faiss/impl/simdlib/simdlib_avx2.h>
#include <faiss/utils/simd_impl/gemm_vnni_inl.h>

#include <cstring>
#include <immintrin.h>

namespace faiss {

namespace eden_distance {

namespace {

constexpr int kCodeDotLUTKindHalfByte = 2;

inline __m256i load_code_bytes_8(const uint8_t* const code[8], size_t i) {
    return _mm256_setr_epi32(
            code[0][i],
            code[1][i],
            code[2][i],
            code[3][i],
            code[4][i],
            code[5][i],
            code[6][i],
            code[7][i]);
}

} // namespace

void compute_code_dot_lut_batch_8_avx2(
        const uint8_t* const code[8],
        const float* lut,
        int lut_kind,
        size_t packed_size,
        float dots[8]) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i low_mask = _mm256_set1_epi32(0x0f);
    const __m256i high_offset = _mm256_set1_epi32(16);

    if (lut_kind == kCodeDotLUTKindHalfByte) {
        for (size_t i = 0; i < packed_size; i++) {
            const __m256i bytes = load_code_bytes_8(code, i);
            const __m256i low = _mm256_and_si256(bytes, low_mask);
            const __m256i high =
                    _mm256_add_epi32(_mm256_srli_epi32(bytes, 4), high_offset);
            acc = _mm256_add_ps(acc, _mm256_i32gather_ps(lut, low, 4));
            acc = _mm256_add_ps(acc, _mm256_i32gather_ps(lut, high, 4));
            lut += 32;
        }
    } else {
        for (size_t i = 0; i < packed_size; i++) {
            const __m256i bytes = load_code_bytes_8(code, i);
            acc = _mm256_add_ps(acc, _mm256_i32gather_ps(lut, bytes, 4));
            lut += 256;
        }
    }

    _mm256_storeu_ps(dots, acc);
}

static inline __m256 decode_8_nibbles_avx2(
        const uint8_t* code_ptr,
        __m256 sc0,
        __m256 sc1,
        __m128i mask_0f) {
    uint32_t raw4;
    std::memcpy(&raw4, code_ptr, 4);
    __m128i v4 = _mm_cvtsi32_si128(static_cast<int>(raw4));
    __m128i lo = _mm_and_si128(v4, mask_0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v4, 4), mask_0f);
    __m128i nibs8 = _mm_unpacklo_epi8(lo, hi);
    __m256i idx8 = _mm256_cvtepu8_epi32(nibs8);
    __m256 vlo = _mm256_permutevar8x32_ps(sc0, idx8);
    __m256 vhi = _mm256_permutevar8x32_ps(sc1, idx8);
    __m256 mask = _mm256_castsi256_ps(_mm256_slli_epi32(idx8, 28));
    return _mm256_blendv_ps(vlo, vhi, mask);
}

static inline float hsum8_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

void compute_4bit_dots_8x1_avx2(
        const float* __restrict q0,
        const float* __restrict q1,
        const float* __restrict q2,
        const float* __restrict q3,
        const float* __restrict q4,
        const float* __restrict q5,
        const float* __restrict q6,
        const float* __restrict q7,
        const uint8_t* __restrict c0,
        const float* __restrict scalar_centroids,
        size_t d,
        float out[8]) {
    const __m256 sc0 = _mm256_loadu_ps(scalar_centroids);
    const __m256 sc1 = _mm256_loadu_ps(scalar_centroids + 8);
    const __m128i mask_0f = _mm_set1_epi8(0x0f);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

    size_t dim = 0;
    for (; dim + 16 <= d; dim += 16) {
        __m128i raw8 = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(c0 + (dim >> 1)));
        __m128i lo = _mm_and_si128(raw8, mask_0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask_0f);
        __m128i nibs16 = _mm_unpacklo_epi8(lo, hi);

        // Low 8 dims
        __m256i idx0 = _mm256_cvtepu8_epi32(nibs16);
        __m256 vc = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(sc0, idx0),
                _mm256_permutevar8x32_ps(sc1, idx0),
                _mm256_castsi256_ps(_mm256_slli_epi32(idx0, 28)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + dim), vc, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + dim), vc, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + dim), vc, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + dim), vc, a3);
        a4 = _mm256_fmadd_ps(_mm256_loadu_ps(q4 + dim), vc, a4);
        a5 = _mm256_fmadd_ps(_mm256_loadu_ps(q5 + dim), vc, a5);
        a6 = _mm256_fmadd_ps(_mm256_loadu_ps(q6 + dim), vc, a6);
        a7 = _mm256_fmadd_ps(_mm256_loadu_ps(q7 + dim), vc, a7);

        // High 8 dims
        __m256i idx1 = _mm256_cvtepu8_epi32(_mm_srli_si128(nibs16, 8));
        vc = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(sc0, idx1),
                _mm256_permutevar8x32_ps(sc1, idx1),
                _mm256_castsi256_ps(_mm256_slli_epi32(idx1, 28)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + dim + 8), vc, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + dim + 8), vc, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + dim + 8), vc, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + dim + 8), vc, a3);
        a4 = _mm256_fmadd_ps(_mm256_loadu_ps(q4 + dim + 8), vc, a4);
        a5 = _mm256_fmadd_ps(_mm256_loadu_ps(q5 + dim + 8), vc, a5);
        a6 = _mm256_fmadd_ps(_mm256_loadu_ps(q6 + dim + 8), vc, a6);
        a7 = _mm256_fmadd_ps(_mm256_loadu_ps(q7 + dim + 8), vc, a7);
    }

    out[0] = hsum8_avx2(a0);
    out[1] = hsum8_avx2(a1);
    out[2] = hsum8_avx2(a2);
    out[3] = hsum8_avx2(a3);
    out[4] = hsum8_avx2(a4);
    out[5] = hsum8_avx2(a5);
    out[6] = hsum8_avx2(a6);
    out[7] = hsum8_avx2(a7);

    const float* qs[8] = {q0, q1, q2, q3, q4, q5, q6, q7};
    for (; dim < d; ++dim) {
        float cv = scalar_centroids[(c0[dim >> 1] >> ((dim & 1) * 4)) & 0x0f];
        for (int q = 0; q < 8; ++q) {
            out[q] += qs[q][dim] * cv;
        }
    }
}

void compute_4bit_dots_1x4_avx2(
        const float* __restrict q0,
        const uint8_t* __restrict c0,
        const uint8_t* __restrict c1,
        const uint8_t* __restrict c2,
        const uint8_t* __restrict c3,
        const float* __restrict scalar_centroids,
        size_t d,
        float out[4]) {
    const __m256 sc0 = _mm256_loadu_ps(scalar_centroids);
    const __m256 sc1 = _mm256_loadu_ps(scalar_centroids + 8);
    const __m128i mask_0f = _mm_set1_epi8(0x0f);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    size_t dim = 0;
    for (; dim + 8 <= d; dim += 8) {
        const size_t boff = dim >> 1;
        __m256 vq = _mm256_loadu_ps(q0 + dim);
        a0 = _mm256_fmadd_ps(
                vq, decode_8_nibbles_avx2(c0 + boff, sc0, sc1, mask_0f), a0);
        a1 = _mm256_fmadd_ps(
                vq, decode_8_nibbles_avx2(c1 + boff, sc0, sc1, mask_0f), a1);
        a2 = _mm256_fmadd_ps(
                vq, decode_8_nibbles_avx2(c2 + boff, sc0, sc1, mask_0f), a2);
        a3 = _mm256_fmadd_ps(
                vq, decode_8_nibbles_avx2(c3 + boff, sc0, sc1, mask_0f), a3);
    }

    out[0] = hsum8_avx2(a0);
    out[1] = hsum8_avx2(a1);
    out[2] = hsum8_avx2(a2);
    out[3] = hsum8_avx2(a3);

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

static inline float exact_4bit_dot_avx2(
        const float* __restrict q,
        const uint8_t* __restrict c,
        const float* __restrict scalar_centroids,
        size_t d) {
    const __m256 sc0 = _mm256_loadu_ps(scalar_centroids);
    const __m256 sc1 = _mm256_loadu_ps(scalar_centroids + 8);
    const __m128i mask_0f = _mm_set1_epi8(0x0f);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    size_t dim = 0;
    for (; dim + 16 <= d; dim += 16) {
        a0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(q + dim),
                decode_8_nibbles_avx2(c + (dim >> 1), sc0, sc1, mask_0f),
                a0);
        a1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(q + dim + 8),
                decode_8_nibbles_avx2(c + ((dim + 8) >> 1), sc0, sc1, mask_0f),
                a1);
    }
    for (; dim + 8 <= d; dim += 8) {
        a0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(q + dim),
                decode_8_nibbles_avx2(c + (dim >> 1), sc0, sc1, mask_0f),
                a0);
    }
    float dot = hsum8_avx2(_mm256_add_ps(a0, a1));
    for (; dim < d; ++dim) {
        dot += q[dim] * scalar_centroids[(c[dim >> 1] >> ((dim & 1) * 4)) & 0x0f];
    }
    return dot;
}

bool scan_4bit_multi_query_u8i8_avx2(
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
    if (d < 16 || d > 32768 || list_size < 8 || nq < 4) {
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
    constexpr size_t kNR = 16;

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

    constexpr float qmax_f = 63.0f;
    constexpr int32_t qmax_i = 63;
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));

    for (size_t q = 0; q < nq; ++q) {
        s_lthr[q] = hits[q].threshold;
        s_hbuilt[q] = 0;
        const float* qx = dot_queries + q * d;
        __m256 vsum0 = _mm256_setzero_ps(), vsum1 = _mm256_setzero_ps();
        __m256 vn0 = _mm256_setzero_ps(), vn1 = _mm256_setzero_ps();
        __m256 vmax = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 16 <= d; i += 16) {
            __m256 x0 = _mm256_loadu_ps(qx + i);
            __m256 x1 = _mm256_loadu_ps(qx + i + 8);
            vsum0 = _mm256_add_ps(vsum0, x0);
            vsum1 = _mm256_add_ps(vsum1, x1);
            vn0 = _mm256_fmadd_ps(x0, x0, vn0);
            vn1 = _mm256_fmadd_ps(x1, x1, vn1);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(x0, sign_mask));
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(x1, sign_mask));
        }
        for (; i + 8 <= d; i += 8) {
            __m256 x0 = _mm256_loadu_ps(qx + i);
            vsum0 = _mm256_add_ps(vsum0, x0);
            vn0 = _mm256_fmadd_ps(x0, x0, vn0);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(x0, sign_mask));
        }
        float qs_val = hsum8_avx2(_mm256_add_ps(vsum0, vsum1));
        float qn2_val = hsum8_avx2(_mm256_add_ps(vn0, vn1));
        __m128 vm128 = _mm_max_ps(
                _mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
        vm128 = _mm_max_ss(
                vm128, _mm_shuffle_ps(vm128, vm128, _MM_SHUFFLE(1, 1, 1, 1)));
        float max_abs = _mm_cvtss_f32(vm128);
        for (; i < d; ++i) {
            float v = qx[i];
            qs_val += v;
            qn2_val += v * v;
            float av = std::abs(v);
            if (av > max_abs) {
                max_abs = av;
            }
        }
        s_qsum[q] = qs_val;
        s_qnorm[q] = std::sqrt(qn2_val);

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
            const __m256 v_inv = _mm256_set1_ps(inv_scale);
            const __m256 v_sc = _mm256_set1_ps(scale);
            const __m256i v_lo = _mm256_set1_epi32(-qmax_i);
            const __m256i v_hi = _mm256_set1_epi32(qmax_i);
            __m256 err_acc = _mm256_setzero_ps();
            alignas(32) int32_t tmp8[8];
            size_t k = 0;
            for (; k + 8 <= d; k += 8) {
                __m256 x0 = _mm256_loadu_ps(qx + k);
                __m256i qi32 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
                qi32 = _mm256_max_epi32(v_lo, _mm256_min_epi32(v_hi, qi32));
                _mm256_store_si256(reinterpret_cast<__m256i*>(tmp8), qi32);
                for (int t = 0; t < 8; ++t) {
                    wqi[k + t] = static_cast<int8_t>(tmp8[t]);
                }
                __m256 diff = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(qi32), v_sc, x0);
                err_acc = _mm256_fmadd_ps(diff, diff, err_acc);
            }
            float err2 = hsum8_avx2(err_acc);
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

    const __m128i v_lut128 = _mm_load_si128(
            reinterpret_cast<const __m128i*>(u8_lut_arr));
    const __m256i v_lut256 = _mm256_broadcastsi128_si256(v_lut128);
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0f);

    alignas(64) float f_scale[kNR];
    alignas(64) float f_abs_scale[kNR];
    alignas(64) float f_l2term[kNR];
    alignas(64) float u_norm[kNR];
    alignas(64) int32_t dot_out[4][kNR];
    const float eps_rel = std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);

    for (size_t j0 = 0; j0 < list_size; j0 += kNR) {
        const size_t nr = std::min(kNR, list_size - j0);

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
            __m256i usq = _mm256_setzero_si256();
            size_t dim = 0;
            for (; dim + 32 <= d; dim += 32) {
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
                const __m256i u16a = _mm256_cvtepu8_epi16(
                        _mm256_castsi256_si128(u32));
                const __m256i u16b = _mm256_cvtepu8_epi16(
                        _mm256_extracti128_si256(u32, 1));
                usq = _mm256_add_epi32(usq, _mm256_madd_epi16(u16a, u16a));
                usq = _mm256_add_epi32(usq, _mm256_madd_epi16(u16b, u16b));
            }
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
                usq = _mm256_add_epi32(usq, _mm256_madd_epi16(u16, u16));
            }
            __m128i s128 = _mm_add_epi32(
                    _mm256_castsi256_si128(usq),
                    _mm256_extracti128_si256(usq, 1));
            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xB1));
            int32_t usum = _mm_cvtsi128_si32(s128);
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
        for (size_t qi = 0; qi < nq; qi += 4) {
            const size_t m_cnt = std::min<size_t>(4, nq - qi);
            const uint32_t* qs[4];
            for (size_t u = 0; u < m_cnt; ++u) {
                qs[u] = wq_u32 + (qi + u) * k4;
            }
            for (size_t u = m_cnt; u < 4; ++u) {
                qs[u] = qs[0];
            }
            gemm_vnni_detail::micro_4x16_u8i8_avx2(qs, b_panel, k4, dot_out);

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

                const __m256 v_qbase = _mm256_set1_ps(qbase);
                const __m256 v_cmin_qs = _mm256_set1_ps(cmin_qsum);
                const __m256 v_sc_qs = _mm256_set1_ps(sc_qs);
                const __m256 v_sc_qe = _mm256_set1_ps(sc_qe);
                const __m256 v_qn_ec = _mm256_set1_ps(qn_ec);
                const __m256 v_eps = _mm256_set1_ps(eps_rel);
                const __m256 v_zero = _mm256_setzero_ps();
                const __m256 v_neg2 = _mm256_set1_ps(-2.0f);
                const __m256 v_two = _mm256_set1_ps(2.0f);
                __m256 v_tq = _mm256_set1_ps(local_thr);

                size_t r = 0;
                for (; r + 8 <= nr; r += 8) {
                    const __m256 v_dot = _mm256_fmadd_ps(
                            v_sc_qs,
                            _mm256_cvtepi32_ps(_mm256_load_si256(
                                    reinterpret_cast<const __m256i*>(dq + r))),
                            v_cmin_qs);
                    const __m256 v_un = _mm256_load_ps(u_norm + r);
                    const __m256 v_fsc = _mm256_load_ps(f_scale + r);
                    const __m256 v_afsc = _mm256_load_ps(f_abs_scale + r);
                    const __m256 v_derr =
                            _mm256_fmadd_ps(v_sc_qe, v_un, v_qn_ec);

                    int mask = 0;
                    if (is_l2) {
                        const __m256 v_l2t = _mm256_load_ps(f_l2term + r);
                        const __m256 v_nsum = _mm256_add_ps(v_qbase, v_l2t);
                        const __m256 v_est = _mm256_fmadd_ps(
                                _mm256_mul_ps(v_neg2, v_fsc), v_dot, v_nsum);
                        const __m256 v_err = _mm256_fmadd_ps(
                                _mm256_mul_ps(v_two, v_afsc),
                                v_derr,
                                _mm256_mul_ps(v_nsum, v_eps));
                        const __m256 v_lb = _mm256_max_ps(
                                v_zero, _mm256_sub_ps(v_est, v_err));
                        mask = _mm256_movemask_ps(
                                _mm256_cmp_ps(v_lb, v_tq, _CMP_NGE_UQ));
                    } else {
                        const __m256 v_est =
                                _mm256_fmadd_ps(v_fsc, v_dot, v_qbase);
                        const __m256 v_err = _mm256_fmadd_ps(
                                v_afsc,
                                v_derr,
                                _mm256_mul_ps(
                                        _mm256_add_ps(
                                                _mm256_and_ps(v_est, sign_mask),
                                                _mm256_set1_ps(1.0f)),
                                        v_eps));
                        const __m256 v_ub = _mm256_add_ps(v_est, v_err);
                        mask = _mm256_movemask_ps(
                                _mm256_cmp_ps(v_ub, v_tq, _CMP_NLE_UQ));
                    }

                    while (mask) {
                        const size_t idx_r = r + __builtin_ctz(mask);
                        mask &= mask - 1;
                        const uint8_t* cr = codes + (j0 + idx_r) * code_size;
                        const float exact_dot = exact_4bit_dot_avx2(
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
                                v_tq = _mm256_set1_ps(local_thr);
                            }
                        } else {
                            float dis = qbase + f_scale[idx_r] * exact_dot;
                            if (dis > local_thr) {
                                gemm_vnni_detail::push_ivf_hit_bounded_dir<true>(
                                        hq, dis, ids[j0 + idx_r], hb, local_thr);
                                v_tq = _mm256_set1_ps(local_thr);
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
                                            exact_4bit_dot_avx2(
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
                                            exact_4bit_dot_avx2(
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
}

} // namespace eden_distance

} // namespace faiss
