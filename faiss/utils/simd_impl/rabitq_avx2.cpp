/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/distances.h>
#include <faiss/utils/rabitq_simd.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace faiss::rabitq {

namespace {

inline __m256i get_lookup_256() {
    return _mm256_setr_epi8(
            /* 0 */ 0,
            /* 1 */ 1,
            /* 2 */ 1,
            /* 3 */ 2,
            /* 4 */ 1,
            /* 5 */ 2,
            /* 6 */ 2,
            /* 7 */ 3,
            /* 8 */ 1,
            /* 9 */ 2,
            /* a */ 2,
            /* b */ 3,
            /* c */ 2,
            /* d */ 3,
            /* e */ 3,
            /* f */ 4,
            /* 0 */ 0,
            /* 1 */ 1,
            /* 2 */ 1,
            /* 3 */ 2,
            /* 4 */ 1,
            /* 5 */ 2,
            /* 6 */ 2,
            /* 7 */ 3,
            /* 8 */ 1,
            /* 9 */ 2,
            /* a */ 2,
            /* b */ 3,
            /* c */ 2,
            /* d */ 3,
            /* e */ 3,
            /* f */ 4);
}

inline __m256i popcount_256(__m256i v) {
    const __m256i lookup = get_lookup_256();
    const __m256i low_mask = _mm256_set1_epi8(0x0f);

    const __m256i lo = _mm256_and_si256(v, low_mask);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
    const __m256i popcnt_lo = _mm256_shuffle_epi8(lookup, lo);
    const __m256i popcnt_hi = _mm256_shuffle_epi8(lookup, hi);
    const __m256i popcnt = _mm256_add_epi8(popcnt_lo, popcnt_hi);
    return _mm256_sad_epu8(_mm256_setzero_si256(), popcnt);
}

inline uint64_t reduce_add_256(__m256i v) {
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256((__m256i*)lanes, v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

inline __m128i popcount_128(__m128i v) {
    uint64_t lane0 = _mm_extract_epi64(v, 0);
    uint64_t lane1 = _mm_extract_epi64(v, 1);
    uint64_t pop0 = popcount64(lane0);
    uint64_t pop1 = popcount64(lane1);
    return _mm_set_epi64x(pop1, pop0);
}

inline uint64_t reduce_add_128(__m128i v) {
    alignas(16) uint64_t lanes[2];
    _mm_store_si128((__m128i*)lanes, v);
    return lanes[0] + lanes[1];
}

inline float reduce_min_256(__m256 v) {
    __m128 x =
            _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_min_ps(x, _mm_movehl_ps(x, x));
    x = _mm_min_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}

inline float reduce_max_256(__m256 v) {
    __m128 x =
            _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_max_ps(x, _mm_movehl_ps(x, x));
    x = _mm_max_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}

inline __m256i round_nonnegative_ps_to_i32(__m256 x) {
    return _mm256_cvttps_epi32(_mm256_add_ps(x, _mm256_set1_ps(0.5f)));
}

inline void store_i32_as_u8_8(__m256i values, uint8_t* out) {
    const __m128i packed16 = _mm_packus_epi32(
            _mm256_castsi256_si128(values),
            _mm256_extracti128_si256(values, 1));
    const __m128i packed8 = _mm_packus_epi16(packed16, _mm_setzero_si128());
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out), packed8);
}

inline void accumulate_i32_as_i64(
        __m256i values,
        __m256i& low_acc,
        __m256i& high_acc) {
    low_acc = _mm256_add_epi64(
            low_acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(values)));
    high_acc = _mm256_add_epi64(
            high_acc,
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(values, 1)));
}

} // namespace

template <>
void lut_minmax_16<SIMDLevel::AVX2>(const float* tab, float& mn, float& mx) {
    const __m256 lo = _mm256_loadu_ps(tab);
    const __m256 hi = _mm256_loadu_ps(tab + 8);
    const __m256 min_vec = _mm256_min_ps(lo, hi);
    const __m256 max_vec = _mm256_max_ps(lo, hi);
    mn = reduce_min_256(min_vec);
    mx = reduce_max_256(max_vec);
}

template <>
void minmax_values<SIMDLevel::AVX2>(
        const float* values,
        size_t n,
        float& mn,
        float& mx) {
    if (n == 0) {
        return;
    }

    size_t i = 0;
    __m256 min_vec = _mm256_set1_ps(std::numeric_limits<float>::max());
    __m256 max_vec = _mm256_set1_ps(std::numeric_limits<float>::lowest());
    for (; i + 8 <= n; i += 8) {
        const __m256 values_vec = _mm256_loadu_ps(values + i);
        min_vec = _mm256_min_ps(min_vec, values_vec);
        max_vec = _mm256_max_ps(max_vec, values_vec);
    }

    mn = reduce_min_256(min_vec);
    mx = reduce_max_256(max_vec);
    for (; i < n; i++) {
        mn = std::min(mn, values[i]);
        mx = std::max(mx, values[i]);
    }
}

template <>
void lut_quantize_16_to_uint8<SIMDLevel::AVX2>(
        const float* tab,
        float mn,
        float a,
        uint8_t* out) {
    const __m256 a_vec = _mm256_set1_ps(a);
    const __m256 mn_times_a_vec = _mm256_set1_ps(mn * a);
    const __m256i zero = _mm256_setzero_si256();
    for (size_t i = 0; i < 16; i += 8) {
        const __m256 values = _mm256_loadu_ps(tab + i);
        const __m256 scaled = _mm256_fmsub_ps(values, a_vec, mn_times_a_vec);
        const __m256i rounded =
                _mm256_max_epi32(round_nonnegative_ps_to_i32(scaled), zero);
        store_i32_as_u8_8(rounded, out + i);
    }
}

template <>
void quantize_query_values<SIMDLevel::AVX2>(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t max_code,
        bool centered,
        uint8_t* rqq,
        size_t& sum_qq,
        int64_t& sum2_signed_odd_int) {
    const __m256 inv_delta_vec = _mm256_set1_ps(inv_delta);
    const __m256 v_min_times_inv_delta_vec = _mm256_set1_ps(v_min * inv_delta);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 max_code_ps = _mm256_set1_ps(max_code);
    const __m256i max_code_i32 = _mm256_set1_epi32(max_code);
    const __m256i two = _mm256_set1_epi32(2);
    __m256i sum_acc_lo = _mm256_setzero_si256();
    __m256i sum_acc_hi = _mm256_setzero_si256();
    __m256i sq_acc_lo = _mm256_setzero_si256();
    __m256i sq_acc_hi = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 values = _mm256_loadu_ps(rq + i);
        __m256 scaled = _mm256_fmsub_ps(
                values, inv_delta_vec, v_min_times_inv_delta_vec);
        scaled = _mm256_min_ps(_mm256_max_ps(scaled, zero), max_code_ps);
        const __m256i rounded = round_nonnegative_ps_to_i32(scaled);
        accumulate_i32_as_i64(rounded, sum_acc_lo, sum_acc_hi);

        if (centered) {
            const __m256i signed_odd = _mm256_sub_epi32(
                    _mm256_mullo_epi32(rounded, two), max_code_i32);
            const __m256i signed_odd_sqr =
                    _mm256_mullo_epi32(signed_odd, signed_odd);
            accumulate_i32_as_i64(signed_odd_sqr, sq_acc_lo, sq_acc_hi);
        }
        store_i32_as_u8_8(rounded, rqq + i);
    }

    sum_qq += reduce_add_256(sum_acc_lo) + reduce_add_256(sum_acc_hi);
    if (centered) {
        sum2_signed_odd_int +=
                reduce_add_256(sq_acc_lo) + reduce_add_256(sq_acc_hi);
    }

    for (; i < d; i++) {
        const uint8_t v_qq = round_clamped_byte_scalar(
                (rq[i] - v_min) * inv_delta, max_code);
        rqq[i] = v_qq;
        sum_qq += v_qq;
        if (centered) {
            const int64_t signed_odd_int = int64_t(v_qq) * 2 - max_code;
            sum2_signed_odd_int += signed_odd_int * signed_odd_int;
        }
    }
}

template <>
uint64_t bitwise_and_dot_product<SIMDLevel::AVX2>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;
    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256((const __m256i*)(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        (const __m256i*)(query + j * size + offset));
                __m256i v_and = _mm256_and_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256(v_and);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                sum_256 = _mm256_add_epi64(sum_256, v_shifted);
            }
        }
        sum += reduce_add_256(sum_256);
    }
    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128((const __m128i*)(data + offset));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    (const __m128i*)(query + j * size + offset));
            __m128i v_and = _mm_and_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128(v_and);
            __m128i v_shifted = _mm_slli_epi64(v_popcnt, j);
            sum_128 = _mm_add_epi64(sum_128, v_shifted);
        }
    }
    sum += reduce_add_128(sum_128);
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
        const uint8_t yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const uint8_t qv = *(query + j * size + offset);
            sum += popcount32(qv & yv) << j;
        }
    }
    return sum;
}

template <>
BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount<
        SIMDLevel::AVX2>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t dot_product = 0;
    uint64_t popcount_sum = 0;
    size_t offset = 0;
    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i dot_256 = _mm256_setzero_si256();
        __m256i pop_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256((const __m256i*)(data + offset));
            pop_256 = _mm256_add_epi64(pop_256, popcount_256(v_x));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        (const __m256i*)(query + j * size + offset));
                __m256i v_and = _mm256_and_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256(v_and);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                dot_256 = _mm256_add_epi64(dot_256, v_shifted);
            }
        }
        dot_product += reduce_add_256(dot_256);
        popcount_sum += reduce_add_256(pop_256);
    }
    __m128i dot_128 = _mm_setzero_si128();
    __m128i pop_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128((const __m128i*)(data + offset));
        pop_128 = _mm_add_epi64(pop_128, popcount_128(v_x));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    (const __m128i*)(query + j * size + offset));
            __m128i v_and = _mm_and_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128(v_and);
            __m128i v_shifted = _mm_slli_epi64(v_popcnt, j);
            dot_128 = _mm_add_epi64(dot_128, v_shifted);
        }
    }
    dot_product += reduce_add_128(dot_128);
    popcount_sum += reduce_add_128(pop_128);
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
        const uint8_t yv = *(data + offset);
        popcount_sum += popcount32(yv);
        for (size_t j = 0; j < qb; j++) {
            const uint8_t qv = *(query + j * size + offset);
            dot_product += popcount32(qv & yv) << j;
        }
    }
    return {dot_product, popcount_sum};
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
        float& mx) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 vmin = _mm256_set1_ps(std::numeric_limits<float>::max());
    __m256 vmax = _mm256_set1_ps(std::numeric_limits<float>::lowest());
    size_t i = 0;
    if (centroid != nullptr) {
        for (; i + 16 <= d; i += 16) {
            __m256 v0 = _mm256_sub_ps(
                    _mm256_loadu_ps(query + i), _mm256_loadu_ps(centroid + i));
            __m256 v1 = _mm256_sub_ps(
                    _mm256_loadu_ps(query + i + 8),
                    _mm256_loadu_ps(centroid + i + 8));
            _mm256_storeu_ps(out + i, v0);
            _mm256_storeu_ps(out + i + 8, v1);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            if (compute_minmax) {
                vmin = _mm256_min_ps(vmin, _mm256_min_ps(v0, v1));
                vmax = _mm256_max_ps(vmax, _mm256_max_ps(v0, v1));
            }
        }
        for (; i + 8 <= d; i += 8) {
            __m256 v0 = _mm256_sub_ps(
                    _mm256_loadu_ps(query + i), _mm256_loadu_ps(centroid + i));
            _mm256_storeu_ps(out + i, v0);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            if (compute_minmax) {
                vmin = _mm256_min_ps(vmin, v0);
                vmax = _mm256_max_ps(vmax, v0);
            }
        }
    } else {
        const bool aliased = (query == out);
        for (; i + 16 <= d; i += 16) {
            __m256 v0 = _mm256_loadu_ps(query + i);
            __m256 v1 = _mm256_loadu_ps(query + i + 8);
            if (!aliased) {
                _mm256_storeu_ps(out + i, v0);
                _mm256_storeu_ps(out + i + 8, v1);
            }
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            if (compute_minmax) {
                vmin = _mm256_min_ps(vmin, _mm256_min_ps(v0, v1));
                vmax = _mm256_max_ps(vmax, _mm256_max_ps(v0, v1));
            }
        }
        for (; i + 8 <= d; i += 8) {
            __m256 v0 = _mm256_loadu_ps(query + i);
            if (!aliased) {
                _mm256_storeu_ps(out + i, v0);
            }
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            if (compute_minmax) {
                vmin = _mm256_min_ps(vmin, v0);
                vmax = _mm256_max_ps(vmax, v0);
            }
        }
    }
    __m256 sum256 = _mm256_add_ps(acc0, acc1);
    __m128 sum128 = _mm_add_ps(
            _mm256_castps256_ps128(sum256), _mm256_extractf128_ps(sum256, 1));
    sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    sum128 = _mm_add_ss(sum128, _mm_shuffle_ps(sum128, sum128, 1));
    float s = _mm_cvtss_f32(sum128);
    float lo = compute_minmax ? reduce_min_256(vmin) : 0.0f;
    float hi = compute_minmax ? reduce_max_256(vmax) : 0.0f;
    for (; i < d; ++i) {
        float v = centroid ? (query[i] - centroid[i]) : query[i];
        if (centroid || query != out) {
            out[i] = v;
        }
        s += v * v;
        if (compute_minmax) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    l2sqr = s;
    if (compute_minmax) {
        mn = lo;
        mx = hi;
    }
}

template <>
void fvec_madd_minmax_16<SIMDLevel::AVX2>(
        const float* pre,
        const float* ip,
        float bf,
        float* out,
        float& mn,
        float& mx) {
    const __m256 vbf = _mm256_set1_ps(bf);
    const __m256 v0 =
            _mm256_fmadd_ps(vbf, _mm256_loadu_ps(ip), _mm256_loadu_ps(pre));
    const __m256 v1 = _mm256_fmadd_ps(
            vbf, _mm256_loadu_ps(ip + 8), _mm256_loadu_ps(pre + 8));
    _mm256_storeu_ps(out, v0);
    _mm256_storeu_ps(out + 8, v1);
    mn = reduce_min_256(_mm256_min_ps(v0, v1));
    mx = reduce_max_256(_mm256_max_ps(v0, v1));
}

template <>
void rabitq_fs_build_lut_u8<SIMDLevel::AVX2>(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float a,
        uint8_t* out) {
    const float sc1 = a * c1;
    const float sc2 = a * c2;
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256i zero = _mm256_setzero_si256();
    const size_t full_M = d / 4;
    for (size_t m = 0; m < M; ++m) {
        float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
        if (m < full_M) {
            const uint8_t* rp = rqq + m * 4;
            sv0 = sc1 * rp[0] + sc2;
            sv1 = sc1 * rp[1] + sc2;
            sv2 = sc1 * rp[2] + sc2;
            sv3 = sc1 * rp[3] + sc2;
        } else {
            const size_t ds = m * 4;
            if (ds + 0 < d) {
                sv0 = sc1 * rqq[ds + 0] + sc2;
            }
            if (ds + 1 < d) {
                sv1 = sc1 * rqq[ds + 1] + sc2;
            }
            if (ds + 2 < d) {
                sv2 = sc1 * rqq[ds + 2] + sc2;
            }
            if (ds + 3 < d) {
                sv3 = sc1 * rqq[ds + 3] + sc2;
            }
        }
        const float base = -(std::min(0.0f, sv0) + std::min(0.0f, sv1) +
                             std::min(0.0f, sv2) + std::min(0.0f, sv3));
        const float b0 = base;
        const float b1 = base + sv0;
        const float b2 = base + sv1;
        const float b3 = b1 + sv1;
        const __m128 v01 = _mm_setr_ps(b0, b1, b2, b3);
        const __m128 v012 = _mm_add_ps(v01, _mm_set1_ps(sv2));
        const __m256 lo = _mm256_insertf128_ps(_mm256_castps128_ps256(v01), v012, 1);
        const __m256 hi = _mm256_add_ps(lo, _mm256_set1_ps(sv3));
        const __m256i i_lo = _mm256_max_epi32(
                _mm256_cvttps_epi32(_mm256_add_ps(lo, half)), zero);
        const __m256i i_hi = _mm256_max_epi32(
                _mm256_cvttps_epi32(_mm256_add_ps(hi, half)), zero);
        const __m128i p16_lo = _mm_packus_epi32(
                _mm256_castsi256_si128(i_lo),
                _mm256_extracti128_si256(i_lo, 1));
        const __m128i p16_hi = _mm_packus_epi32(
                _mm256_castsi256_si128(i_hi),
                _mm256_extracti128_si256(i_hi, 1));
        _mm_storeu_si128(
                reinterpret_cast<__m128i*>(out + m * 16),
                _mm_packus_epi16(p16_lo, p16_hi));
    }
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
        float& max_span_out) {
    const __m256 vc1 = _mm256_set1_ps(c1);
    const __m256 vc2 = _mm256_set1_ps(c2);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_sign = _mm256_set1_ps(-0.0f);
    __m256 v_b = _mm256_setzero_ps();
    __m256 v_span = _mm256_setzero_ps();
    __m256 v_max_span =
            _mm256_set1_ps(-std::numeric_limits<float>::infinity());

    const size_t full_M = d / 4;
    const size_t d8 = (full_M / 2) * 8;
    size_t i = 0;
    for (; i < d8; i += 8) {
        const __m128i b8 =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rqq + i));
        const __m256 f8 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
        const __m256 v = _mm256_fmadd_ps(vc1, f8, vc2);
        v_b = _mm256_add_ps(v_b, _mm256_min_ps(v_zero, v));
        const __m256 av = _mm256_andnot_ps(v_sign, v);
        v_span = _mm256_add_ps(v_span, av);
        const __m256 s2 = _mm256_add_ps(
                av, _mm256_shuffle_ps(av, av, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m256 s4 = _mm256_add_ps(
                s2, _mm256_shuffle_ps(s2, s2, _MM_SHUFFLE(2, 3, 0, 1)));
        v_max_span = _mm256_max_ps(v_max_span, s4);
    }

    auto hsum256 = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };

    float b_j = hsum256(v_b);
    float span_j = hsum256(v_span);
    float max_sp = reduce_max_256(v_max_span);

    for (size_t m = i / 4; m < M; ++m) {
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
        float& max_span_out) {
    const __m256 inv_delta_vec = _mm256_set1_ps(inv_delta);
    const __m256 v_min_inv = _mm256_set1_ps(v_min * inv_delta);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 max_code_ps = _mm256_set1_ps(static_cast<float>(max_code));
    const __m256 vc1 = _mm256_set1_ps(c1);
    const __m256 vc2 = _mm256_set1_ps(c2);
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7fffffff);

    __m256i v_sum = _mm256_setzero_si256();
    __m256 v_b = _mm256_setzero_ps();
    __m256 v_span = _mm256_setzero_ps();
    __m256 v_max_span =
            _mm256_set1_ps(-std::numeric_limits<float>::infinity());

    const size_t full_M = d / 4;
    const size_t d8 = (full_M / 2) * 8;
    size_t i = 0;
    for (; i < d8; i += 8) {
        const __m256 vals = _mm256_loadu_ps(rq + i);
        __m256 scaled = _mm256_fmsub_ps(vals, inv_delta_vec, v_min_inv);
        scaled = _mm256_min_ps(_mm256_max_ps(scaled, v_zero), max_code_ps);
        const __m256i rounded = round_nonnegative_ps_to_i32(scaled);
        v_sum = _mm256_add_epi32(v_sum, rounded);
        store_i32_as_u8_8(rounded, rqq + i);

        const __m256 f8 = _mm256_cvtepi32_ps(rounded);
        const __m256 v = _mm256_fmadd_ps(vc1, f8, vc2);
        v_b = _mm256_add_ps(v_b, _mm256_min_ps(v_zero, v));
        const __m256 av = _mm256_castsi256_ps(
                _mm256_and_si256(_mm256_castps_si256(v), v_abs_mask));
        v_span = _mm256_add_ps(v_span, av);
        const __m256 s2 = _mm256_add_ps(
                av, _mm256_shuffle_ps(av, av, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m256 s4 = _mm256_add_ps(
                s2, _mm256_shuffle_ps(s2, s2, _MM_SHUFFLE(2, 3, 0, 1)));
        v_max_span = _mm256_max_ps(v_max_span, s4);
    }

    alignas(32) int32_t sum_lanes[8];
    alignas(32) float b_lanes[8], sp_lanes[8], mx_lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sum_lanes), v_sum);
    _mm256_store_ps(b_lanes, v_b);
    _mm256_store_ps(sp_lanes, v_span);
    _mm256_store_ps(mx_lanes, v_max_span);
    size_t sq = 0;
    float b_j = 0.0f, span_j = 0.0f;
    float max_sp = -std::numeric_limits<float>::infinity();
    for (int l = 0; l < 8; ++l) {
        sq += static_cast<size_t>(sum_lanes[l]);
        b_j += b_lanes[l];
        span_j += sp_lanes[l];
        if (mx_lanes[l] > max_sp) {
            max_sp = mx_lanes[l];
        }
    }

    for (size_t k = i; k < d; ++k) {
        float sc = (rq[k] - v_min) * inv_delta;
        if (sc < 0.0f) {
            sc = 0.0f;
        } else if (sc > static_cast<float>(max_code)) {
            sc = static_cast<float>(max_code);
        }
        uint8_t qv = static_cast<uint8_t>(static_cast<int>(sc + 0.5f));
        rqq[k] = qv;
        sq += qv;
    }
    for (size_t m = i / 4; m < M; ++m) {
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

    sum_qq = sq;
    b_out = b_j;
    span_out = span_j;
    max_span_out = max_sp;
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
        float& b_out) {
    float max_span_LUT = -std::numeric_limits<float>::infinity();
    float max_span_dis = 0.0f;
    float b = 0.0f;

    if (dsub == 4) {
        const __m256i perm8 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (size_t m = 0; m < M; ++m) {
            const __m256 qv = _mm256_broadcast_ps(
                    reinterpret_cast<const __m128*>(xi + m * 4));
            const float* cm = centroids + m * 64;

            auto eval8 = [&](const float* c8) -> __m256 {
                __m256 d0 = _mm256_sub_ps(qv, _mm256_loadu_ps(c8 + 0));
                __m256 d1 = _mm256_sub_ps(qv, _mm256_loadu_ps(c8 + 8));
                __m256 d2 = _mm256_sub_ps(qv, _mm256_loadu_ps(c8 + 16));
                __m256 d3 = _mm256_sub_ps(qv, _mm256_loadu_ps(c8 + 24));
                d0 = _mm256_mul_ps(d0, d0);
                d1 = _mm256_mul_ps(d1, d1);
                d2 = _mm256_mul_ps(d2, d2);
                d3 = _mm256_mul_ps(d3, d3);
                const __m256 s01 = _mm256_add_ps(
                        _mm256_unpacklo_ps(d0, d1), _mm256_unpackhi_ps(d0, d1));
                const __m256 s23 = _mm256_add_ps(
                        _mm256_unpacklo_ps(d2, d3), _mm256_unpackhi_ps(d2, d3));
                const __m256 ev = _mm256_shuffle_ps(s01, s23, 0x44);
                const __m256 od = _mm256_shuffle_ps(s01, s23, 0xEE);
                return _mm256_permutevar8x32_ps(_mm256_add_ps(ev, od), perm8);
            };

            const __m256 lo = eval8(cm);
            const __m256 hi = eval8(cm + 32);
            _mm256_storeu_ps(lut_q + m * 16, lo);
            _mm256_storeu_ps(lut_q + m * 16 + 8, hi);
            const float mn = reduce_min_256(_mm256_min_ps(lo, hi));
            const float mx = reduce_max_256(_mm256_max_ps(lo, hi));
            mins[m] = mn;
            const float span = mx - mn;
            if (span > max_span_LUT) {
                max_span_LUT = span;
            }
            max_span_dis += span;
            b += mn;
        }
    } else {
        for (size_t m = 0; m < M; ++m) {
            float* tab = lut_q + m * 16;
            fvec_L2sqr_ny<SIMDLevel::AVX2>(
                    tab, xi + m * dsub, centroids + m * 16 * dsub, dsub, 16);
            const __m256 lo = _mm256_loadu_ps(tab);
            const __m256 hi = _mm256_loadu_ps(tab + 8);
            const float mn = reduce_min_256(_mm256_min_ps(lo, hi));
            const float mx = reduce_max_256(_mm256_max_ps(lo, hi));
            mins[m] = mn;
            const float span = mx - mn;
            if (span > max_span_LUT) {
                max_span_LUT = span;
            }
            max_span_dis += span;
            b += mn;
        }
    }

    const float a =
            quantize_lut::fastscan_lut_scale(max_span_LUT, max_span_dis, M);
    a_out = a;
    b_out = b;

    const __m256 a_vec = _mm256_set1_ps(a);
    const __m256i zero = _mm256_setzero_si256();
    for (size_t m = 0; m < M; ++m) {
        const __m256 mn_a = _mm256_set1_ps(mins[m] * a);
        const float* tab = lut_q + m * 16;
        uint8_t* dst = out_i + m * 16;
        const __m256 sc0 = _mm256_fmsub_ps(_mm256_loadu_ps(tab), a_vec, mn_a);
        const __m256 sc1 =
                _mm256_fmsub_ps(_mm256_loadu_ps(tab + 8), a_vec, mn_a);
        store_i32_as_u8_8(
                _mm256_max_epi32(round_nonnegative_ps_to_i32(sc0), zero), dst);
        store_i32_as_u8_8(
                _mm256_max_epi32(round_nonnegative_ps_to_i32(sc1), zero),
                dst + 8);
    }
    if (M2 > M) {
        std::memset(out_i + M * 16, 0, (M2 - M) * 16);
    }
}

template <>
void quantize_and_rearrange_q4<SIMDLevel::AVX2>(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* rearranged_out,
        size_t& sum_qq) {
    const size_t offset = (d + 7) / 8;
    const __m256 inv_delta_vec = _mm256_set1_ps(inv_delta);
    const __m256 v_min_inv = _mm256_set1_ps(v_min * inv_delta);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 max_code_ps = _mm256_set1_ps(15.0f);
    const __m256i shuf_u8 = _mm256_setr_epi8(
            0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);

    __m256i v_sum = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        auto quant8_to_u64 = [&](size_t off) -> uint64_t {
            __m256 sc = _mm256_fmsub_ps(
                    _mm256_loadu_ps(rq + off), inv_delta_vec, v_min_inv);
            sc = _mm256_min_ps(_mm256_max_ps(sc, v_zero), max_code_ps);
            __m256i r = round_nonnegative_ps_to_i32(sc);
            v_sum = _mm256_add_epi32(v_sum, r);
            __m256i b = _mm256_shuffle_epi8(r, shuf_u8);
            uint32_t lo = static_cast<uint32_t>(
                    _mm_cvtsi128_si32(_mm256_castsi256_si128(b)));
            uint32_t hi = static_cast<uint32_t>(
                    _mm_cvtsi128_si32(_mm256_extracti128_si256(b, 1)));
            return static_cast<uint64_t>(lo) |
                    (static_cast<uint64_t>(hi) << 32);
        };
        uint64_t w0 = quant8_to_u64(i + 0);
        uint64_t w1 = quant8_to_u64(i + 8);
        uint64_t w2 = quant8_to_u64(i + 16);
        uint64_t w3 = quant8_to_u64(i + 24);
        __m256i vals = _mm256_set_epi64x(
                static_cast<long long>(w3),
                static_cast<long long>(w2),
                static_cast<long long>(w1),
                static_cast<long long>(w0));
        const size_t boff = i >> 3;
        uint32_t p0 = static_cast<uint32_t>(
                _mm256_movemask_epi8(_mm256_slli_epi16(vals, 7)));
        uint32_t p1 = static_cast<uint32_t>(
                _mm256_movemask_epi8(_mm256_slli_epi16(vals, 6)));
        uint32_t p2 = static_cast<uint32_t>(
                _mm256_movemask_epi8(_mm256_slli_epi16(vals, 5)));
        uint32_t p3 = static_cast<uint32_t>(
                _mm256_movemask_epi8(_mm256_slli_epi16(vals, 4)));
        std::memcpy(rearranged_out + 0 * offset + boff, &p0, 4);
        std::memcpy(rearranged_out + 1 * offset + boff, &p1, 4);
        std::memcpy(rearranged_out + 2 * offset + boff, &p2, 4);
        std::memcpy(rearranged_out + 3 * offset + boff, &p3, 4);
    }

    alignas(32) int32_t sum_lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sum_lanes), v_sum);
    size_t sq = 0;
    for (int l = 0; l < 8; ++l) {
        sq += static_cast<size_t>(sum_lanes[l]);
    }
    if (i < d) {
        const size_t rem_bytes = offset - (i >> 3);
        for (size_t bp = 0; bp < 4; ++bp) {
            std::memset(rearranged_out + bp * offset + (i >> 3), 0, rem_bytes);
        }
        for (; i < d; ++i) {
            float sc = (rq[i] - v_min) * inv_delta;
            if (sc < 0.0f) {
                sc = 0.0f;
            } else if (sc > 15.0f) {
                sc = 15.0f;
            }
            uint8_t qv = static_cast<uint8_t>(static_cast<int>(sc + 0.5f));
            sq += qv;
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
    }
    sum_qq = sq;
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
        uint8_t* out_idx) {
    const __m256 v_one_a = _mm256_set1_ps(one_a);
    const __m256 v_bias = _mm256_set1_ps(bias);
    const __m256 v_c34 = _mm256_set1_ps(c34);
    const __m256 v_qr = _mm256_set1_ps(qr_to_c);
    const __m256 v_neg2 = _mm256_set1_ps(-2.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_thr = _mm256_set1_ps(thresh);
    const float* facs = reinterpret_cast<const float*>(aux_base);

    int nhits = 0;
    size_t j = 0;
    for (; j + 8 <= max_pos; j += 8) {
        const __m128i d8_u16 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(d32tab + j));
        const __m256 d8 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(d8_u16));
        const __m256 norm_d = _mm256_fmadd_ps(d8, v_one_a, v_bias);
        const __m256 fdot = _mm256_sub_ps(norm_d, v_c34);

        const __m256 p0 = _mm256_loadu_ps(facs + 2 * j);
        const __m256 p1 = _mm256_loadu_ps(facs + 2 * j + 8);
        const __m256 ev = _mm256_shuffle_ps(p0, p1, _MM_SHUFFLE(2, 0, 2, 0));
        const __m256 od = _mm256_shuffle_ps(p0, p1, _MM_SHUFFLE(3, 1, 3, 1));
        const __m256 o_l2 = _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(ev), 0xD8));
        const __m256 dp_m = _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(od), 0xD8));

        const __m256 pre = _mm256_fmadd_ps(
                _mm256_mul_ps(v_neg2, dp_m), fdot, _mm256_add_ps(o_l2, v_qr));
        const __m256 adj = _mm256_max_ps(v_zero, pre);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(adj, v_thr, _CMP_LT_OQ));
        if (mask != 0) {
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, adj);
            while (mask != 0) {
                int bit = __builtin_ctz(mask);
                out_dis[nhits] = tmp[bit];
                out_idx[nhits] = static_cast<uint8_t>(j + bit);
                nhits++;
                mask &= mask - 1;
            }
        }
    }
    for (; j < max_pos; ++j) {
        const float norm_d = d32tab[j] * one_a + bias;
        const float final_dot = norm_d - c34;
        const float adj = std::max(
                0.0f,
                facs[2 * j] + qr_to_c - 2.0f * facs[2 * j + 1] * final_dot);
        if (adj < thresh) {
            out_dis[nhits] = adj;
            out_idx[nhits] = static_cast<uint8_t>(j);
            nhits++;
        }
    }
    return nhits;
}

template <>
void bitwise_q4_batch_4<SIMDLevel::AVX2>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results) {
    const __m256i lookup = get_lookup_256();
    const __m256i low_mask = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();

    auto pop_bytes = [&](__m256i v) -> __m256i {
        const __m256i lo = _mm256_and_si256(v, low_mask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        return _mm256_add_epi8(
                _mm256_shuffle_epi8(lookup, lo),
                _mm256_shuffle_epi8(lookup, hi));
    };

    uint64_t dots[4] = {0, 0, 0, 0};
    uint64_t pops[4] = {0, 0, 0, 0};
    size_t offset = 0;
    if (offset + 32 <= size) {
        __m256i acc[4] = {zero, zero, zero, zero};
        __m256i pacc[4] = {zero, zero, zero, zero};
        for (; offset + 32 <= size; offset += 32) {
            const __m256i q3 =
                    _mm256_loadu_si256((const __m256i*)(query + 3 * size + offset));
            const __m256i q2 =
                    _mm256_loadu_si256((const __m256i*)(query + 2 * size + offset));
            const __m256i q1 =
                    _mm256_loadu_si256((const __m256i*)(query + 1 * size + offset));
            const __m256i q0 =
                    _mm256_loadu_si256((const __m256i*)(query + 0 * size + offset));
            for (int i = 0; i < 4; ++i) {
                const __m256i vx =
                        _mm256_loadu_si256((const __m256i*)(data[i] + offset));
                pacc[i] = _mm256_add_epi64(
                        pacc[i], _mm256_sad_epu8(zero, pop_bytes(vx)));
                __m256i acc8 = pop_bytes(_mm256_and_si256(q3, vx));
                acc8 = _mm256_add_epi8(
                        _mm256_add_epi8(acc8, acc8),
                        pop_bytes(_mm256_and_si256(q2, vx)));
                acc8 = _mm256_add_epi8(
                        _mm256_add_epi8(acc8, acc8),
                        pop_bytes(_mm256_and_si256(q1, vx)));
                acc8 = _mm256_add_epi8(
                        _mm256_add_epi8(acc8, acc8),
                        pop_bytes(_mm256_and_si256(q0, vx)));
                acc[i] = _mm256_add_epi64(acc[i], _mm256_sad_epu8(zero, acc8));
            }
        }
        for (int i = 0; i < 4; ++i) {
            dots[i] += reduce_add_256(acc[i]);
            pops[i] += reduce_add_256(pacc[i]);
        }
    }
    for (; offset + 8 <= size; offset += 8) {
        uint64_t q0, q1, q2, q3;
        std::memcpy(&q0, query + 0 * size + offset, sizeof(uint64_t));
        std::memcpy(&q1, query + 1 * size + offset, sizeof(uint64_t));
        std::memcpy(&q2, query + 2 * size + offset, sizeof(uint64_t));
        std::memcpy(&q3, query + 3 * size + offset, sizeof(uint64_t));
        for (int i = 0; i < 4; ++i) {
            uint64_t xv;
            std::memcpy(&xv, data[i] + offset, sizeof(uint64_t));
            pops[i] += popcount64(xv);
            dots[i] += popcount64(q0 & xv) + (popcount64(q1 & xv) << 1) +
                    (popcount64(q2 & xv) << 2) + (popcount64(q3 & xv) << 3);
        }
    }
    for (; offset < size; ++offset) {
        const uint32_t q0 = query[0 * size + offset];
        const uint32_t q1 = query[1 * size + offset];
        const uint32_t q2 = query[2 * size + offset];
        const uint32_t q3 = query[3 * size + offset];
        for (int i = 0; i < 4; ++i) {
            const uint32_t xv = data[i][offset];
            pops[i] += popcount32(xv);
            dots[i] += popcount32(q0 & xv) + (popcount32(q1 & xv) << 1) +
                    (popcount32(q2 & xv) << 2) + (popcount32(q3 & xv) << 3);
        }
    }
    for (int i = 0; i < 4; ++i) {
        results[i] = {dots[i], pops[i]};
    }
}

template <>
uint64_t bitwise_xor_dot_product<SIMDLevel::AVX2>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;
    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256((const __m256i*)(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        (const __m256i*)(query + j * size + offset));
                __m256i v_xor = _mm256_xor_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256(v_xor);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                sum_256 = _mm256_add_epi64(sum_256, v_shifted);
            }
        }
        sum += reduce_add_256(sum_256);
    }
    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128((const __m128i*)(data + offset));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    (const __m128i*)(query + j * size + offset));
            __m128i v_xor = _mm_xor_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128(v_xor);
            __m128i v_shifted = _mm_slli_epi64(v_popcnt, j);
            sum_128 = _mm_add_epi64(sum_128, v_shifted);
        }
    }
    sum += reduce_add_128(sum_128);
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
uint64_t popcount<SIMDLevel::AVX2>(const uint8_t* data, size_t size) {
    uint64_t sum = 0;
    size_t offset = 0;
    if (offset + 256 / 8 <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (size_t end; (end = offset + 256 / 8) <= size; offset = end) {
            __m256i v_x = _mm256_loadu_si256((const __m256i*)(data + offset));
            __m256i v_popcnt = popcount_256(v_x);
            sum_256 = _mm256_add_epi64(sum_256, v_popcnt);
        }
        sum += reduce_add_256(sum_256);
    }
    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128((const __m128i*)(data + offset));
        sum_128 = _mm_add_epi64(sum_128, popcount_128(v_x));
    }
    sum += reduce_add_128(sum_128);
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
void rearrange_bit_planes<SIMDLevel::AVX2>(
        const uint8_t* rotated_qq,
        size_t d,
        size_t qb,
        uint8_t* out) {
    const size_t offset = (d + 7) / 8;
    memset(out, 0, offset * qb);
    const size_t nchunks = d / 32;
    for (size_t chunk = 0; chunk < nchunks; chunk++) {
        __m256i vals =
                _mm256_loadu_si256((const __m256i*)(rotated_qq + chunk * 32));
        for (size_t iv = 0; iv < qb; iv++) {
            __m256i mask = _mm256_set1_epi8(static_cast<char>(1 << iv));
            __m256i bits =
                    _mm256_cmpeq_epi8(_mm256_and_si256(vals, mask), mask);
            uint32_t packed = static_cast<uint32_t>(_mm256_movemask_epi8(bits));
            memcpy(&out[iv * offset + chunk * 4], &packed, 4);
        }
    }
    for (size_t idim = nchunks * 32; idim < d; idim++) {
        for (size_t iv = 0; iv < qb; iv++) {
            const bool bit = ((rotated_qq[idim] & (1 << iv)) != 0);
            out[iv * offset + idim / 8] |= bit ? (1 << (idim % 8)) : 0;
        }
    }
}

template <>
void bitwise_q4_dots_compact<SIMDLevel::AVX2>(
        const uint8_t* query_planes,
        const uint8_t* compact_signs,
        size_t sign_stride,
        size_t list_size,
        uint32_t* dots_out) {
    const __m256i lookup = get_lookup_256();
    const __m256i low_mask = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();
    auto popcnt_bytes = [&](__m256i v) -> __m256i {
        const __m256i lo = _mm256_and_si256(v, low_mask);
        const __m256i hi =
                _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        return _mm256_add_epi8(
                _mm256_shuffle_epi8(lookup, lo),
                _mm256_shuffle_epi8(lookup, hi));
    };

    if (sign_stride == 64) {
        const __m256i q0_lo = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 0));
        const __m256i q0_hi = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 32));
        const __m256i q1_lo = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 64));
        const __m256i q1_hi = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 96));
        const __m256i q2_lo = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 128));
        const __m256i q2_hi = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 160));
        const __m256i q3_lo = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 192));
        const __m256i q3_hi = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(query_planes + 224));

        for (size_t j = 0; j < list_size; ++j) {
            const uint8_t* xp = compact_signs + j * 64;
            const __m256i xl = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xp));
            const __m256i xh = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xp + 32));

            // Max weighted byte value per 32B half is 8*(1+2+4+8) = 120;
            // sum of both halves <= 240 <= 255 -> ONE vpsadbw per 64B vector!
            __m256i wl = popcnt_bytes(_mm256_and_si256(q3_lo, xl));
            wl = _mm256_add_epi8(
                    _mm256_add_epi8(wl, wl),
                    popcnt_bytes(_mm256_and_si256(q2_lo, xl)));
            wl = _mm256_add_epi8(
                    _mm256_add_epi8(wl, wl),
                    popcnt_bytes(_mm256_and_si256(q1_lo, xl)));
            wl = _mm256_add_epi8(
                    _mm256_add_epi8(wl, wl),
                    popcnt_bytes(_mm256_and_si256(q0_lo, xl)));

            __m256i wh = popcnt_bytes(_mm256_and_si256(q3_hi, xh));
            wh = _mm256_add_epi8(
                    _mm256_add_epi8(wh, wh),
                    popcnt_bytes(_mm256_and_si256(q2_hi, xh)));
            wh = _mm256_add_epi8(
                    _mm256_add_epi8(wh, wh),
                    popcnt_bytes(_mm256_and_si256(q1_hi, xh)));
            wh = _mm256_add_epi8(
                    _mm256_add_epi8(wh, wh),
                    popcnt_bytes(_mm256_and_si256(q0_hi, xh)));

            const __m256i sad = _mm256_sad_epu8(_mm256_add_epi8(wl, wh), zero);
            dots_out[j] = static_cast<uint32_t>(reduce_add_256(sad));
        }
        return;
    }

    for (size_t j = 0; j < list_size; ++j) {
        const uint8_t* xp = compact_signs + j * sign_stride;
        __m256i acc = _mm256_setzero_si256();
        for (size_t off = 0; off < sign_stride; off += 32) {
            const __m256i x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xp + off));
            const __m256i q0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                            query_planes + 0 * sign_stride + off));
            const __m256i q1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                            query_planes + 1 * sign_stride + off));
            const __m256i q2 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                            query_planes + 2 * sign_stride + off));
            const __m256i q3 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                            query_planes + 3 * sign_stride + off));
            __m256i w = popcnt_bytes(_mm256_and_si256(q3, x));
            w = _mm256_add_epi8(
                    _mm256_add_epi8(w, w),
                    popcnt_bytes(_mm256_and_si256(q2, x)));
            w = _mm256_add_epi8(
                    _mm256_add_epi8(w, w),
                    popcnt_bytes(_mm256_and_si256(q1, x)));
            w = _mm256_add_epi8(
                    _mm256_add_epi8(w, w),
                    popcnt_bytes(_mm256_and_si256(q0, x)));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(w, zero));
        }
        dots_out[j] = static_cast<uint32_t>(reduce_add_256(acc));
    }
}

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

namespace {

inline float hsum_avx2(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    return _mm_cvtss_f32(_mm_add_ss(lo, shuf));
}

inline float ip_1exbit_avx2(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        float cb) {
    __m256 acc = _mm256_setzero_ps();
    const __m256 v_cb = _mm256_set1_ps(cb);
    const __m256 v_two = _mm256_set1_ps(2.0f);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256i bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i zero = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        uint8_t sb = sign_bits[i / 8];
        uint8_t eb = ex_code[i / 8];

        __m256i sb_cmp = _mm256_cmpgt_epi32(
                _mm256_and_si256(_mm256_set1_epi32(sb), bit_pos), zero);
        __m256 sb_f = _mm256_and_ps(_mm256_castsi256_ps(sb_cmp), v_one);

        __m256i eb_cmp = _mm256_cmpgt_epi32(
                _mm256_and_si256(_mm256_set1_epi32(eb), bit_pos), zero);
        __m256 eb_f = _mm256_and_ps(_mm256_castsi256_ps(eb_cmp), v_one);

        __m256 recon = _mm256_add_ps(_mm256_fmadd_ps(sb_f, v_two, eb_f), v_cb);
        __m256 rq = _mm256_loadu_ps(rotated_q + i);
        acc = _mm256_fmadd_ps(rq, recon, acc);
    }

    float result = hsum_avx2(acc);
    result += ip_scalar(sign_bits, ex_code, rotated_q, i, d, 1, cb);
    return result;
}

/// Extra-bit decoding for ex_bits in [2, 7]: _pdep_u64(codes, code_mask)
/// moves each of the 8 codes packed in a uint64 into its own byte.
struct BitplaneTablesAVX2 {
    uint64_t code_mask;
    __m256 sign_weight; ///< 2^ex_bits, for the sign bit

    explicit BitplaneTablesAVX2(size_t ex_bits)
            : code_mask(((1ULL << ex_bits) - 1) * 0x0101010101010101ULL),
              sign_weight(_mm256_set1_ps(static_cast<float>(1u << ex_bits))) {}
};

/// recon plus the extra-bit values of the 8 codes packed in ex64
inline __m256 add_bitplanes_avx2(
        __m256 recon,
        uint64_t ex64,
        const BitplaneTablesAVX2& t) {
    const uint64_t codes = _pdep_u64(ex64, t.code_mask);
    const __m256i ex = _mm256_cvtepu8_epi32(
            _mm_cvtsi64_si128(static_cast<long long>(codes)));
    return _mm256_add_ps(recon, _mm256_cvtepi32_ps(ex));
}

inline float ip_bitplane_avx2(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m256i bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i zero = _mm256_setzero_si256();
    const __m256 v_cb = _mm256_set1_ps(cb);
    const BitplaneTablesAVX2 tables(ex_bits);
    const __m256 v_cb_sw = _mm256_add_ps(v_cb, tables.sign_weight);

    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256i sb_cmp0 = _mm256_cmpgt_epi32(
                _mm256_and_si256(_mm256_set1_epi32(sign_bits[i / 8]), bit_pos),
                zero);
        __m256i sb_cmp1 = _mm256_cmpgt_epi32(
                _mm256_and_si256(
                        _mm256_set1_epi32(sign_bits[i / 8 + 1]), bit_pos),
                zero);
        __m256 base0 =
                _mm256_blendv_ps(v_cb, v_cb_sw, _mm256_castsi256_ps(sb_cmp0));
        __m256 base1 =
                _mm256_blendv_ps(v_cb, v_cb_sw, _mm256_castsi256_ps(sb_cmp1));

        uint64_t ex0 = 0, ex1 = 0;
        memcpy(&ex0, ex_code + (i / 8) * ex_bits, sizeof(uint64_t));
        memcpy(&ex1, ex_code + ((i / 8) + 1) * ex_bits, sizeof(uint64_t));
        __m256 recon0 = add_bitplanes_avx2(base0, ex0, tables);
        __m256 recon1 = add_bitplanes_avx2(base1, ex1, tables);

        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(rotated_q + i), recon0, acc0);
        acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rotated_q + i + 8), recon1, acc1);
    }
    for (; i + 8 <= d; i += 8) {
        __m256i sb_cmp = _mm256_cmpgt_epi32(
                _mm256_and_si256(_mm256_set1_epi32(sign_bits[i / 8]), bit_pos),
                zero);
        __m256 base =
                _mm256_blendv_ps(v_cb, v_cb_sw, _mm256_castsi256_ps(sb_cmp));

        uint64_t ex64 = 0;
        memcpy(&ex64, ex_code + (i / 8) * ex_bits, sizeof(uint64_t));
        __m256 recon = add_bitplanes_avx2(base, ex64, tables);

        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(rotated_q + i), recon, acc0);
    }

    float result = hsum_avx2(_mm256_add_ps(acc0, acc1));
    result += ip_scalar(sign_bits, ex_code, rotated_q, i, d, ex_bits, cb);
    return result;
}

// sum_i rotated_q[i] * ex_code[i] for one-byte extra codes.
inline float ex_ip_8bit_avx2(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m128i bytes =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ex_code + i));
        acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rotated_q + i),
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
                acc0);
        acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rotated_q + i + 8),
                _mm256_cvtepi32_ps(
                        _mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8))),
                acc1);
    }
    for (; i + 8 <= d; i += 8) {
        const __m128i bytes =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ex_code + i));
        acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rotated_q + i),
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
                acc0);
    }
    return hsum_avx2(_mm256_add_ps(acc0, acc1)) +
            ex_ip_scalar(ex_code, rotated_q, i, d, 8);
}

// sum_i rotated_q[i] * ex_i for ex_bits in [2, 7]: ip_bitplane_avx2 without
// the sign bits, and without reading past the codes.
inline float ex_ip_bitplane_avx2(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits) {
    __m256 acc = _mm256_setzero_ps();
    const BitplaneTablesAVX2 tables(ex_bits);

    const size_t total_bytes = (d * ex_bits + 7) / 8;
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const uint64_t ex64 =
                load_ex_code_window(ex_code, (i / 8) * ex_bits, total_bytes);
        const __m256 recon =
                add_bitplanes_avx2(_mm256_setzero_ps(), ex64, tables);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(rotated_q + i), recon, acc);
    }

    return hsum_avx2(acc) + ex_ip_scalar(ex_code, rotated_q, i, d, ex_bits);
}

} // namespace

template <>
float compute_inner_product<SIMDLevel::AVX2>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    if (ex_bits == 8) {
        // Eight byte-aligned extra codes, plus their independent sign bits.
        // One sign-word broadcast serves 32 dims, to save shuffle-port uops.
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        const __m256 weight = _mm256_set1_ps(256.f);
        const __m256 offset = _mm256_set1_ps(cb);
        const __m256i positions =
                _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        // cmpeq, not cmpgt: bit 31 of the shifted positions is a sign bit.
        auto step = [&](__m256& acc, size_t i, __m256i signs, __m256i pos) {
            const __m128i bytes = _mm_loadl_epi64(
                    reinterpret_cast<const __m128i*>(ex_code + i));
            const __m256 extra =
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
            const __m256i mask =
                    _mm256_cmpeq_epi32(_mm256_and_si256(signs, pos), pos);
            const __m256 recon = _mm256_add_ps(
                    extra, _mm256_and_ps(_mm256_castsi256_ps(mask), weight));
            acc = _mm256_fmadd_ps(
                    _mm256_loadu_ps(rotated_q + i),
                    _mm256_add_ps(recon, offset),
                    acc);
        };
        size_t i = 0;
        for (; i + 32 <= d; i += 32) {
            uint32_t word;
            memcpy(&word, sign_bits + i / 8, sizeof(word));
            const __m256i signs = _mm256_set1_epi32(static_cast<int>(word));
            step(acc0, i, signs, positions);
            step(acc1, i + 8, signs, _mm256_slli_epi32(positions, 8));
            step(acc0, i + 16, signs, _mm256_slli_epi32(positions, 16));
            step(acc1, i + 24, signs, _mm256_slli_epi32(positions, 24));
        }
        for (; i + 8 <= d; i += 8) {
            step(acc0, i, _mm256_set1_epi32(sign_bits[i / 8]), positions);
        }
        return hsum_avx2(_mm256_add_ps(acc0, acc1)) +
                ip_scalar(sign_bits, ex_code, rotated_q, i, d, ex_bits, cb);
    }
    if (ex_bits == 1) {
        return ip_1exbit_avx2(sign_bits, ex_code, rotated_q, d, cb);
    }
    if (ex_bits == 3) {
        // Pure-SIMD 3-bit unpack (zero _pdep_u64).
        const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const __m256i bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        const __m256i mask7 = _mm256_set1_epi32(7);
        const __m256i eight = _mm256_set1_epi32(8);
        const __m256 v_cb = _mm256_set1_ps(cb);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        auto load_u32 = [](const uint8_t* p) -> int {
            uint32_t v;
            memcpy(&v, p, sizeof(v));
            return static_cast<int>(v);
        };
        auto unpack8 = [&](uint8_t sb, const uint8_t* ep) -> __m256 {
            const __m256i raw = _mm256_set1_epi32(load_u32(ep));
            const __m256i ex =
                    _mm256_and_si256(_mm256_srlv_epi32(raw, shifts), mask7);
            const __m256i sb_eq = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(sb), bit_pos), bit_pos);
            const __m256i code =
                    _mm256_or_si256(ex, _mm256_and_si256(sb_eq, eight));
            return _mm256_add_ps(_mm256_cvtepi32_ps(code), v_cb);
        };

        size_t i = 0;
        for (; i + 16 <= d; i += 16) {
            const size_t boff = i >> 3;
            const uint8_t* ep = ex_code + boff * 3;
            acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(rotated_q + i),
                    unpack8(sign_bits[boff], ep),
                    acc0);
            acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(rotated_q + i + 8),
                    unpack8(sign_bits[boff + 1], ep + 3),
                    acc1);
        }
        for (; i + 8 <= d; i += 8) {
            const size_t boff = i >> 3;
            acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(rotated_q + i),
                    unpack8(sign_bits[boff], ex_code + boff * 3),
                    acc0);
        }
        return hsum_avx2(_mm256_add_ps(acc0, acc1)) +
                ip_scalar(sign_bits, ex_code, rotated_q, i, d, 3, cb);
    }

    if (ex_bits <= 7) {
        return ip_bitplane_avx2(sign_bits, ex_code, rotated_q, d, ex_bits, cb);
    }
    return ip_scalar(sign_bits, ex_code, rotated_q, 0, d, ex_bits, cb);
}

template <>
void compute_ip_3exbit_batch_4<SIMDLevel::AVX2>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out) {
    const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i bit_pos = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i mask7 = _mm256_set1_epi32(7);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 q_sum_v = _mm256_setzero_ps();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    auto load_u32 = [](const uint8_t* p) -> int {
        uint32_t v;
        memcpy(&v, p, sizeof(v));
        return static_cast<int>(v);
    };
    auto unpack8 = [&](uint8_t sb, const uint8_t* ep) -> __m256 {
        const __m256i raw = _mm256_set1_epi32(load_u32(ep));
        const __m256i ex =
                _mm256_and_si256(_mm256_srlv_epi32(raw, shifts), mask7);
        const __m256i sb_eq = _mm256_cmpeq_epi32(
                _mm256_and_si256(_mm256_set1_epi32(sb), bit_pos), bit_pos);
        const __m256i code =
                _mm256_or_si256(ex, _mm256_and_si256(sb_eq, eight));
        return _mm256_cvtepi32_ps(code);
    };

    const uint8_t* s0 = sign_ptrs[0];
    const uint8_t* s1 = sign_ptrs[1];
    const uint8_t* s2 = sign_ptrs[2];
    const uint8_t* s3 = sign_ptrs[3];
    const uint8_t* e0 = ex_ptrs[0];
    const uint8_t* e1 = ex_ptrs[1];
    const uint8_t* e2 = ex_ptrs[2];
    const uint8_t* e3 = ex_ptrs[3];

    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 rq = _mm256_loadu_ps(rotated_q + i);
        q_sum_v = _mm256_add_ps(q_sum_v, rq);
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        acc0 = _mm256_fmadd_ps(rq, unpack8(s0[boff], e0 + eoff), acc0);
        acc1 = _mm256_fmadd_ps(rq, unpack8(s1[boff], e1 + eoff), acc1);
        acc2 = _mm256_fmadd_ps(rq, unpack8(s2[boff], e2 + eoff), acc2);
        acc3 = _mm256_fmadd_ps(rq, unpack8(s3[boff], e3 + eoff), acc3);
    }

    const float bias = cb * hsum_avx2(q_sum_v);
    out[0] = hsum_avx2(acc0) + bias;
    out[1] = hsum_avx2(acc1) + bias;
    out[2] = hsum_avx2(acc2) + bias;
    out[3] = hsum_avx2(acc3) + bias;
    if (i < d) {
        for (int u = 0; u < 4; ++u) {
            out[u] += ip_scalar(sign_ptrs[u], ex_ptrs[u], rotated_q, i, d, 3, cb);
        }
    }
}

template <>
float compute_inner_product_with_sign_ip<SIMDLevel::AVX2>(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb,
        float sign_ip,
        float q_sum) {
    float ex_ip = 0.0f;
    if (ex_bits == 8) {
        ex_ip = ex_ip_8bit_avx2(ex_code, rotated_q, d);
    } else if (ex_bits == 1) {
        // One extra bit per dim has the sign-bit layout.
        ex_ip = fvec_masked_sum<SIMDLevel::AVX2>(rotated_q, ex_code, d);
    } else if (ex_bits >= 2 && ex_bits <= 7) {
        ex_ip = ex_ip_bitplane_avx2(ex_code, rotated_q, d, ex_bits);
    }
    return add_sign_and_bias_terms(ex_ip, ex_bits, cb, sign_ip, q_sum);
}

} // namespace faiss::rabitq::multibit

namespace faiss::rabitq {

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
        uint32_t* ref_out) {
    size_t nref = 0;

    // Fast path for sign_bytes == 48 (d = 384): 6 uint64_t words per code.
    // Hardware POPCNT runs 1/cycle on integer ports (30 POPCNTs = ~15-20 cyc),
    // zero memcpy, zero extract_list, single 64B cache line covers 48B signs +
    // 12B SignBitFactorsWithError!
    if (sign_bytes == 48) {
        uint64_t q0[6], q1[6], q2[6], q3[6];
        std::memcpy(q0, query_planes + 0 * 48, 48);
        std::memcpy(q1, query_planes + 1 * 48, 48);
        std::memcpy(q2, query_planes + 2 * 48, 48);
        std::memcpy(q3, query_planes + 3 * 48, 48);

        for (size_t j = 0; j < list_size; ++j) {
            if (j + 4 < list_size) {
                _mm_prefetch(
                        reinterpret_cast<const char*>(
                                codes + (j + 4) * code_size),
                        _MM_HINT_T0);
            }
            const uint8_t* c = codes + j * code_size;
            uint64_t x0, x1, x2, x3, x4, x5;
            std::memcpy(&x0, c + 0, 8);
            std::memcpy(&x1, c + 8, 8);
            std::memcpy(&x2, c + 16, 8);
            std::memcpy(&x3, c + 24, 8);
            std::memcpy(&x4, c + 32, 8);
            std::memcpy(&x5, c + 40, 8);

            const uint64_t pop = popcount64(x0) + popcount64(x1) +
                    popcount64(x2) + popcount64(x3) + popcount64(x4) +
                    popcount64(x5);
            const uint64_t d0 = popcount64(x0 & q0[0]) +
                    popcount64(x1 & q0[1]) + popcount64(x2 & q0[2]) +
                    popcount64(x3 & q0[3]) + popcount64(x4 & q0[4]) +
                    popcount64(x5 & q0[5]);
            const uint64_t d1 = popcount64(x0 & q1[0]) +
                    popcount64(x1 & q1[1]) + popcount64(x2 & q1[2]) +
                    popcount64(x3 & q1[3]) + popcount64(x4 & q1[4]) +
                    popcount64(x5 & q1[5]);
            const uint64_t d2 = popcount64(x0 & q2[0]) +
                    popcount64(x1 & q2[1]) + popcount64(x2 & q2[2]) +
                    popcount64(x3 & q2[3]) + popcount64(x4 & q2[4]) +
                    popcount64(x5 & q2[5]);
            const uint64_t d3 = popcount64(x0 & q3[0]) +
                    popcount64(x1 & q3[1]) + popcount64(x2 & q3[2]) +
                    popcount64(x3 & q3[3]) + popcount64(x4 & q3[4]) +
                    popcount64(x5 & q3[5]);
            const uint64_t dot = d0 + (d1 << 1) + (d2 << 2) + (d3 << 3);

            const float* fac = reinterpret_cast<const float*>(c + 48);
            const float final_dot = c1 * static_cast<float>(dot) +
                    c2 * static_cast<float>(pop) - c34;
            const float pre = fac[0] + qr_l2 - 2.0f * fac[1] * final_dot;
            if (is_l2) {
                const float est = std::max(0.0f, pre);
                const float lb = std::max(0.0f, est - fac[2] * g_error);
                if (lb < thresh) {
                    ref_out[nref++] = static_cast<uint32_t>(j);
                }
            } else {
                const float est = -0.5f * (pre - qr_norm_ip);
                const float ub = est + fac[2] * g_error;
                if (ub > thresh) {
                    ref_out[nref++] = static_cast<uint32_t>(j);
                }
            }
        }
        return nref;
    }

    // General sign_bytes: 4-code AVX2 batch_4.
    size_t j = 0;
    for (; j + 4 <= list_size; j += 4) {
        const uint8_t* ptrs[4] = {
                codes + (j + 0) * code_size,
                codes + (j + 1) * code_size,
                codes + (j + 2) * code_size,
                codes + (j + 3) * code_size};
        BitwiseAndDotProductResult res[4];
        bitwise_q4_batch_4<SIMDLevel::AVX2>(query_planes, ptrs, sign_bytes, res);
        for (int u = 0; u < 4; ++u) {
            const float* fac =
                    reinterpret_cast<const float*>(ptrs[u] + sign_bytes);
            const float final_dot =
                    c1 * static_cast<float>(res[u].dot_product) +
                    c2 * static_cast<float>(res[u].popcount) - c34;
            const float pre = fac[0] + qr_l2 - 2.0f * fac[1] * final_dot;
            if (is_l2) {
                const float est = std::max(0.0f, pre);
                const float lb = std::max(0.0f, est - fac[2] * g_error);
                if (lb < thresh) {
                    ref_out[nref++] = static_cast<uint32_t>(j + u);
                }
            } else {
                const float est = -0.5f * (pre - qr_norm_ip);
                const float ub = est + fac[2] * g_error;
                if (ub > thresh) {
                    ref_out[nref++] = static_cast<uint32_t>(j + u);
                }
            }
        }
    }
    for (; j < list_size; ++j) {
        const uint8_t* c = codes + j * code_size;
        const auto res = bitwise_and_dot_product_with_popcount<SIMDLevel::AVX2>(
                query_planes, c, sign_bytes, 4);
        const float* fac = reinterpret_cast<const float*>(c + sign_bytes);
        const float final_dot = c1 * static_cast<float>(res.dot_product) +
                c2 * static_cast<float>(res.popcount) - c34;
        const float pre = fac[0] + qr_l2 - 2.0f * fac[1] * final_dot;
        if (is_l2) {
            const float est = std::max(0.0f, pre);
            const float lb = std::max(0.0f, est - fac[2] * g_error);
            if (lb < thresh) {
                ref_out[nref++] = static_cast<uint32_t>(j);
            }
        } else {
            const float est = -0.5f * (pre - qr_norm_ip);
            const float ub = est + fac[2] * g_error;
            if (ub > thresh) {
                ref_out[nref++] = static_cast<uint32_t>(j);
            }
        }
    }
    return nref;
}

template <>
void build_q4_nibble_lut<SIMDLevel::AVX2>(
        const float* __restrict rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* __restrict lut_out,
        size_t& sum_qq) {
    const __m256 inv_delta_vec = _mm256_set1_ps(inv_delta);
    const __m256 v_min_inv = _mm256_set1_ps(v_min * inv_delta);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 max_code_ps = _mm256_set1_ps(15.0f);
    __m256i v_sum = _mm256_setzero_si256();
    alignas(32) int32_t qbuf[8];
    auto write_group = [&](int a, int b, int c, int e, uint8_t* dst) {
        const uint8_t ab = static_cast<uint8_t>(a + b);
        const uint8_t ac = static_cast<uint8_t>(a + c);
        const uint8_t bc = static_cast<uint8_t>(b + c);
        const uint8_t abc = static_cast<uint8_t>(ab + c);
        const __m128i lo = _mm_setr_epi8(
                0,
                static_cast<char>(a),
                static_cast<char>(b),
                static_cast<char>(ab),
                static_cast<char>(c),
                static_cast<char>(ac),
                static_cast<char>(bc),
                static_cast<char>(abc),
                0,
                static_cast<char>(a),
                static_cast<char>(b),
                static_cast<char>(ab),
                static_cast<char>(c),
                static_cast<char>(ac),
                static_cast<char>(bc),
                static_cast<char>(abc));
        const __m128i add_e = _mm_set_epi64x(
                static_cast<long long>(static_cast<uint8_t>(e) * 0x0101010101010101ULL),
                0LL);
        _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst), _mm_add_epi8(lo, add_e));
    };

    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 sc = _mm256_fmsub_ps(
                _mm256_loadu_ps(rq + i), inv_delta_vec, v_min_inv);
        sc = _mm256_min_ps(_mm256_max_ps(sc, v_zero), max_code_ps);
        __m256i r = round_nonnegative_ps_to_i32(sc);
        v_sum = _mm256_add_epi32(v_sum, r);
        _mm256_store_si256(reinterpret_cast<__m256i*>(qbuf), r);
        const size_t g = i >> 2;
        write_group(qbuf[0], qbuf[1], qbuf[2], qbuf[3], lut_out + g * 16);
        write_group(qbuf[4], qbuf[5], qbuf[6], qbuf[7], lut_out + (g + 1) * 16);
    }
    alignas(32) int32_t sl[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sl), v_sum);
    size_t sq = 0;
    for (int l = 0; l < 8; ++l) {
        sq += static_cast<size_t>(sl[l]);
    }
    if (i + 4 <= d) {
        uint8_t qv[4];
        const float vmin_i = v_min * inv_delta;
        for (int u = 0; u < 4; ++u) {
            float sc = rq[i + u] * inv_delta - vmin_i;
            sc = std::max(0.0f, std::min(15.0f, sc));
            qv[u] = static_cast<uint8_t>(static_cast<int>(sc + 0.5f));
            sq += qv[u];
        }
        write_group(qv[0], qv[1], qv[2], qv[3], lut_out + (i >> 2) * 16);
    }
    sum_qq = sq;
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
        uint32_t* __restrict ref_out) {
    constexpr size_t kBlk = 32;
    const __m256 vc1 = _mm256_set1_ps(c1);
    const __m256 vc2 = _mm256_set1_ps(c2);
    const __m256 vc34 = _mm256_set1_ps(c34);
    const __m256 vqrl2 = _mm256_set1_ps(qr_l2);
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    const __m256 vgerr = _mm256_set1_ps(g_error);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vthr = _mm256_set1_ps(thresh);
    const __m256 vqrnip = _mm256_set1_ps(qr_norm_ip);
    const __m256 vnhalf = _mm256_set1_ps(-0.5f);

    size_t nref = 0;
    const size_t blk_bytes = m_nib * kBlk;
    for (size_t j0 = 0; j0 < list_size; j0 += kBlk) {
        const uint8_t* bp = nib_pack + (j0 / kBlk) * blk_bytes;
        __m256i acc_lo = _mm256_setzero_si256();
        __m256i acc_hi = _mm256_setzero_si256();

        size_t g = 0;
        for (; g + 4 <= m_nib; g += 4) {
            const __m256i l0 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 0) * 16)));
            const __m256i l1 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 1) * 16)));
            const __m256i l2 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 2) * 16)));
            const __m256i l3 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 3) * 16)));
            const __m256i s0 = _mm256_shuffle_epi8(
                    l0,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                            bp + (g + 0) * kBlk)));
            const __m256i s1 = _mm256_shuffle_epi8(
                    l1,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                            bp + (g + 1) * kBlk)));
            const __m256i s2 = _mm256_shuffle_epi8(
                    l2,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                            bp + (g + 2) * kBlk)));
            const __m256i s3 = _mm256_shuffle_epi8(
                    l3,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                            bp + (g + 3) * kBlk)));
            const __m256i s8 = _mm256_add_epi8(
                    _mm256_add_epi8(s0, s1), _mm256_add_epi8(s2, s3));
            acc_lo = _mm256_add_epi16(
                    acc_lo,
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s8)));
            acc_hi = _mm256_add_epi16(
                    acc_hi,
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256(s8, 1)));
        }
        if (g < m_nib) {
            __m256i s8 = _mm256_setzero_si256();
            for (; g < m_nib; ++g) {
                const __m256i lg = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(lut + g * 16)));
                const __m256i sg = _mm256_shuffle_epi8(
                        lg,
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                bp + g * kBlk)));
                s8 = _mm256_add_epi8(s8, sg);
            }
            acc_lo = _mm256_add_epi16(
                    acc_lo,
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s8)));
            acc_hi = _mm256_add_epi16(
                    acc_hi,
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256(s8, 1)));
        }

        const __m128i u8_parts[4] = {
                _mm256_castsi256_si128(acc_lo),
                _mm256_extracti128_si256(acc_lo, 1),
                _mm256_castsi256_si128(acc_hi),
                _mm256_extracti128_si256(acc_hi, 1)};
        const size_t valid_blk = std::min<size_t>(kBlk, list_size - j0);
        for (size_t c = 0; c < 4; ++c) {
            const size_t base = j0 + c * 8;
            if (base >= list_size) {
                break;
            }
            const __m256 vdot =
                    _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(u8_parts[c]));
            const __m256 vpop = _mm256_loadu_ps(pop + base);
            const __m256 fl2 = _mm256_loadu_ps(fac0 + base);
            const __m256 fdp = _mm256_loadu_ps(fac1 + base);
            const __m256 ferr = _mm256_loadu_ps(fac2 + base);
            const __m256 fdot = _mm256_sub_ps(
                    _mm256_fmadd_ps(vc1, vdot, _mm256_mul_ps(vc2, vpop)), vc34);
            const __m256 pre = _mm256_fmadd_ps(
                    _mm256_mul_ps(vneg2, fdp), fdot, _mm256_add_ps(fl2, vqrl2));
            int m;
            if (is_l2) {
                const __m256 est = _mm256_max_ps(vzero, pre);
                const __m256 lb =
                        _mm256_max_ps(vzero, _mm256_fnmadd_ps(ferr, vgerr, est));
                m = _mm256_movemask_ps(_mm256_cmp_ps(lb, vthr, _CMP_LT_OQ));
            } else {
                const __m256 est =
                        _mm256_mul_ps(vnhalf, _mm256_sub_ps(pre, vqrnip));
                const __m256 ub = _mm256_fmadd_ps(ferr, vgerr, est);
                m = _mm256_movemask_ps(_mm256_cmp_ps(ub, vthr, _CMP_GT_OQ));
            }
            const size_t rem = std::min<size_t>(8, valid_blk - c * 8);
            if (rem < 8) {
                m &= (1 << rem) - 1;
            }
            while (m) {
                int b = __builtin_ctz(m);
                m &= m - 1;
                ref_out[nref++] = static_cast<uint32_t>(base + b);
            }
        }
    }
    return nref;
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
        size_t nref_out[4]) {
    constexpr size_t kBlk = 32;
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vnhalf = _mm256_set1_ps(-0.5f);
    __m256 vc1[4], vc2[4], vc34[4], vqrl2[4], vgerr[4], vthr[4], vqrnip[4];
    for (int u = 0; u < 4; ++u) {
        vc1[u] = _mm256_set1_ps(c1[u]);
        vc2[u] = _mm256_set1_ps(c2[u]);
        vc34[u] = _mm256_set1_ps(c34[u]);
        vqrl2[u] = _mm256_set1_ps(qr_l2[u]);
        vgerr[u] = _mm256_set1_ps(g_error[u]);
        vthr[u] = _mm256_set1_ps(thresh[u]);
        vqrnip[u] = _mm256_set1_ps(qr_norm_ip[u]);
        nref_out[u] = 0;
    }

    const size_t blk_bytes = m_nib * kBlk;
    for (size_t j0 = 0; j0 < list_size; j0 += kBlk) {
        const uint8_t* bp = nib_pack + (j0 / kBlk) * blk_bytes;
        __m256i acc_lo[4] = {
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
                _mm256_setzero_si256()};
        __m256i acc_hi[4] = {
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
                _mm256_setzero_si256()};

        size_t g = 0;
        for (; g + 4 <= m_nib; g += 4) {
            const __m256i n0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(bp + (g + 0) * kBlk));
            const __m256i n1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(bp + (g + 1) * kBlk));
            const __m256i n2 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(bp + (g + 2) * kBlk));
            const __m256i n3 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(bp + (g + 3) * kBlk));
            for (int u = 0; u < 4; ++u) {
                const uint8_t* lu = lut[u] + g * 16;
                const __m256i l0 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 0)));
                const __m256i l1 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 16)));
                const __m256i l2 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 32)));
                const __m256i l3 = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 48)));
                const __m256i s8 = _mm256_add_epi8(
                        _mm256_add_epi8(
                                _mm256_shuffle_epi8(l0, n0),
                                _mm256_shuffle_epi8(l1, n1)),
                        _mm256_add_epi8(
                                _mm256_shuffle_epi8(l2, n2),
                                _mm256_shuffle_epi8(l3, n3)));
                acc_lo[u] = _mm256_add_epi16(
                        acc_lo[u],
                        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s8)));
                acc_hi[u] = _mm256_add_epi16(
                        acc_hi[u],
                        _mm256_cvtepu8_epi16(_mm256_extracti128_si256(s8, 1)));
            }
        }
        if (g < m_nib) {
            __m256i s8[4] = {
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256()};
            for (; g < m_nib; ++g) {
                const __m256i ng = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(bp + g * kBlk));
                for (int u = 0; u < 4; ++u) {
                    const __m256i lg = _mm256_broadcastsi128_si256(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                                    lut[u] + g * 16)));
                    s8[u] = _mm256_add_epi8(
                            s8[u], _mm256_shuffle_epi8(lg, ng));
                }
            }
            for (int u = 0; u < 4; ++u) {
                acc_lo[u] = _mm256_add_epi16(
                        acc_lo[u],
                        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s8[u])));
                acc_hi[u] = _mm256_add_epi16(
                        acc_hi[u],
                        _mm256_cvtepu8_epi16(
                                _mm256_extracti128_si256(s8[u], 1)));
            }
        }

        const size_t valid_blk = std::min<size_t>(kBlk, list_size - j0);
        for (size_t c = 0; c < 4; ++c) {
            const size_t base = j0 + c * 8;
            if (base >= list_size) {
                break;
            }
            const __m256 vpop = _mm256_loadu_ps(pop + base);
            const __m256 fl2 = _mm256_loadu_ps(fac0 + base);
            const __m256 fdp = _mm256_loadu_ps(fac1 + base);
            const __m256 ferr = _mm256_loadu_ps(fac2 + base);
            const __m256 vneg2_fdp = _mm256_mul_ps(vneg2, fdp);
            const size_t rem = std::min<size_t>(8, valid_blk - c * 8);
            const int rem_mask = (rem < 8) ? ((1 << rem) - 1) : 0xff;
            for (int u = 0; u < 4; ++u) {
                const __m128i part = (c < 2)
                        ? ((c == 0) ? _mm256_castsi256_si128(acc_lo[u])
                                    : _mm256_extracti128_si256(acc_lo[u], 1))
                        : ((c == 2) ? _mm256_castsi256_si128(acc_hi[u])
                                    : _mm256_extracti128_si256(acc_hi[u], 1));
                const __m256 vdot =
                        _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(part));
                const __m256 fdot = _mm256_sub_ps(
                        _mm256_fmadd_ps(
                                vc1[u], vdot, _mm256_mul_ps(vc2[u], vpop)),
                        vc34[u]);
                const __m256 pre = _mm256_fmadd_ps(
                        vneg2_fdp, fdot, _mm256_add_ps(fl2, vqrl2[u]));
                int m;
                if (is_l2) {
                    const __m256 est = _mm256_max_ps(vzero, pre);
                    const __m256 lb = _mm256_max_ps(
                            vzero, _mm256_fnmadd_ps(ferr, vgerr[u], est));
                    m = _mm256_movemask_ps(
                            _mm256_cmp_ps(lb, vthr[u], _CMP_LT_OQ));
                } else {
                    const __m256 est = _mm256_mul_ps(
                            vnhalf, _mm256_sub_ps(pre, vqrnip[u]));
                    const __m256 ub = _mm256_fmadd_ps(ferr, vgerr[u], est);
                    m = _mm256_movemask_ps(
                            _mm256_cmp_ps(ub, vthr[u], _CMP_GT_OQ));
                }
                m &= rem_mask;
                uint32_t* ro = ref_out[u];
                size_t nr = nref_out[u];
                while (m) {
                    int b = __builtin_ctz(m);
                    m &= m - 1;
                    ro[nr++] = static_cast<uint32_t>(base + b);
                }
                nref_out[u] = nr;
            }
        }
    }
}

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

template <>
bool quantize_rotated_q_i8<SIMDLevel::AVX2>(
        const float* __restrict rq,
        size_t d,
        float s2_err_scale,
        int8_t* __restrict qi8,
        float& scale_out,
        float& ip_err_out,
        float& bias_out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 v = _mm256_loadu_ps(rq + i);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
    }
    float max_abs = reduce_max_256(vmax);
    for (; i < d; ++i) {
        max_abs = std::max(max_abs, std::fabs(rq[i]));
    }
    if (!(max_abs > 0.0f && std::isfinite(max_abs))) {
        return false;
    }

    const float scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vinv = _mm256_set1_ps(inv_scale);
    const __m256i vneg127 = _mm256_set1_epi32(-127);
    const __m256i vpos127 = _mm256_set1_epi32(127);
    __m256i vsum = _mm256_setzero_si256();
    __m256 verr2 = _mm256_setzero_ps();

    i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 v = _mm256_loadu_ps(rq + i);
        __m256i qv = _mm256_cvtps_epi32(_mm256_mul_ps(v, vinv));
        qv = _mm256_max_epi32(vneg127, _mm256_min_epi32(vpos127, qv));
        vsum = _mm256_add_epi32(vsum, qv);
        const __m256 df = _mm256_fnmadd_ps(vscale, _mm256_cvtepi32_ps(qv), v);
        verr2 = _mm256_fmadd_ps(df, df, verr2);
        const __m128i lo = _mm256_castsi256_si128(qv);
        const __m128i hi = _mm256_extracti128_si256(qv, 1);
        const __m128i p16 = _mm_packs_epi32(lo, hi);
        const __m128i p8 = _mm_packs_epi16(p16, p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(qi8 + i), p8);
    }

    alignas(32) int32_t sl[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sl), vsum);
    int32_t sum_qi = 0;
    for (int l = 0; l < 8; ++l) {
        sum_qi += sl[l];
    }
    alignas(32) float el[8];
    _mm256_store_ps(el, verr2);
    float err2 = 0.0f;
    for (int l = 0; l < 8; ++l) {
        err2 += el[l];
    }
    for (; i < d; ++i) {
        int qv = static_cast<int>(std::lrintf(rq[i] * inv_scale));
        qv = std::max(-127, std::min(127, qv));
        qi8[i] = static_cast<int8_t>(qv);
        sum_qi += qv;
        const float df = rq[i] - scale * static_cast<float>(qv);
        err2 += df * df;
    }

    scale_out = scale;
    ip_err_out = std::sqrt(std::max(0.0f, err2)) * s2_err_scale;
    bias_out = -7.5f * static_cast<float>(sum_qi);
    return true;
}

template <>
void unpack_4bit_code_u8<SIMDLevel::AVX2>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        size_t d,
        uint8_t* __restrict out_u8) {
    const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i mask7 = _mm256_set1_epi32(7);
    const __m256i bit_masks =
            _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i eight = _mm256_set1_epi32(8);

    auto load_u32 = [](const uint8_t* p) -> int {
        uint32_t v;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int>(v);
    };

    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        const __m256i raw = _mm256_set1_epi32(load_u32(ex_code + eoff));
        const __m256i ex =
                _mm256_and_si256(_mm256_srlv_epi32(raw, shifts), mask7);
        const __m256i sbv = _mm256_set1_epi32(static_cast<int>(sign_bits[boff]));
        const __m256i sm = _mm256_andnot_si256(
                _mm256_cmpeq_epi32(_mm256_and_si256(sbv, bit_masks), zero),
                eight);
        const __m256i code = _mm256_or_si256(ex, sm);
        const __m128i lo = _mm256_castsi256_si128(code);
        const __m128i hi = _mm256_extracti128_si256(code, 1);
        const __m128i p16 = _mm_packus_epi32(lo, hi);
        const __m128i p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out_u8 + i), p8);
    }
    for (; i < d; ++i) {
        const size_t bp = i * 3;
        const size_t bi = bp >> 3;
        const size_t bo = bp & 7;
        unsigned raw = ex_code[bi];
        if (bo + 3 > 8) {
            raw |= static_cast<unsigned>(ex_code[bi + 1]) << 8;
        }
        const uint8_t ex_v = static_cast<uint8_t>((raw >> bo) & 7u);
        const uint8_t sb = static_cast<uint8_t>(
                (sign_bits[i >> 3] >> (i & 7)) & 1u);
        out_u8[i] = static_cast<uint8_t>((sb << 3) | ex_v);
    }
}

template <>
void dot_u8_i8_unpacked_4<SIMDLevel::AVX2>(
        const uint8_t* const* u8_ptrs,
        const int8_t* __restrict q_i8,
        size_t d_pad,
        int32_t out[4]) {
    const __m256i ones = _mm256_set1_epi16(1);
    const uint8_t* p0 = u8_ptrs[0];
    const uint8_t* p1 = u8_ptrs[1];
    const uint8_t* p2 = u8_ptrs[2];
    const uint8_t* p3 = u8_ptrs[3];
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();

    for (size_t i = 0; i < d_pad; i += 32) {
        const __m256i q =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_i8 + i));
        a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(
                                                p0 + i)),
                                q),
                        ones));
        a1 = _mm256_add_epi32(
                a1,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(
                                                p1 + i)),
                                q),
                        ones));
        a2 = _mm256_add_epi32(
                a2,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(
                                                p2 + i)),
                                q),
                        ones));
        a3 = _mm256_add_epi32(
                a3,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(
                                                p3 + i)),
                                q),
                        ones));
    }
    auto hsum_i32 = [](__m256i v) -> int32_t {
        __m128i s = _mm_add_epi32(
                _mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 1, 0, 1)));
        return _mm_cvtsi128_si32(s);
    };
    out[0] = hsum_i32(a0);
    out[1] = hsum_i32(a1);
    out[2] = hsum_i32(a2);
    out[3] = hsum_i32(a3);
}

template <>
void compute_ip_u8_batch_4<SIMDLevel::AVX2>(
        const uint8_t* const* u8_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float out[4]) {
    const uint8_t* p0 = u8_ptrs[0];
    const uint8_t* p1 = u8_ptrs[1];
    const uint8_t* p2 = u8_ptrs[2];
    const uint8_t* p3 = u8_ptrs[3];
    __m256 qsum = _mm256_setzero_ps();
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 q = _mm256_loadu_ps(rotated_q + i);
        qsum = _mm256_add_ps(qsum, q);
        a0 = _mm256_fmadd_ps(
                q,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(
                                reinterpret_cast<const __m128i*>(p0 + i)))),
                a0);
        a1 = _mm256_fmadd_ps(
                q,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(
                                reinterpret_cast<const __m128i*>(p1 + i)))),
                a1);
        a2 = _mm256_fmadd_ps(
                q,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(
                                reinterpret_cast<const __m128i*>(p2 + i)))),
                a2);
        a3 = _mm256_fmadd_ps(
                q,
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(
                                reinterpret_cast<const __m128i*>(p3 + i)))),
                a3);
    }
    auto hsum_ps = [](__m256 v) -> float {
        __m128 s = _mm_add_ps(
                _mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        return _mm_cvtss_f32(s);
    };
    float sq = hsum_ps(qsum);
    float r0 = hsum_ps(a0), r1 = hsum_ps(a1), r2 = hsum_ps(a2), r3 = hsum_ps(a3);
    for (; i < d; ++i) {
        const float q = rotated_q[i];
        sq += q;
        r0 += q * static_cast<float>(p0[i]);
        r1 += q * static_cast<float>(p1[i]);
        r2 += q * static_cast<float>(p2[i]);
        r3 += q * static_cast<float>(p3[i]);
    }
    const float bias = cb * sq;
    out[0] = r0 + bias;
    out[1] = r1 + bias;
    out[2] = r2 + bias;
    out[3] = r3 + bias;
}

} // namespace faiss::rabitq::multibit

namespace faiss::rabitq {

} // namespace faiss::rabitq
