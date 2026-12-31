/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/distances.h>
#include <faiss/utils/rabitq_simd.h>
#include <faiss/utils/simd_impl/x86_isa_caps.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace faiss::rabitq {

namespace {

inline __m512i get_lookup_512() {
    return _mm512_set_epi8(
            /* f */ 4,
            /* e */ 3,
            /* d */ 3,
            /* c */ 2,
            /* b */ 3,
            /* a */ 2,
            /* 9 */ 2,
            /* 8 */ 1,
            /* 7 */ 3,
            /* 6 */ 2,
            /* 5 */ 2,
            /* 4 */ 1,
            /* 3 */ 2,
            /* 2 */ 1,
            /* 1 */ 1,
            /* 0 */ 0,
            /* f */ 4,
            /* e */ 3,
            /* d */ 3,
            /* c */ 2,
            /* b */ 3,
            /* a */ 2,
            /* 9 */ 2,
            /* 8 */ 1,
            /* 7 */ 3,
            /* 6 */ 2,
            /* 5 */ 2,
            /* 4 */ 1,
            /* 3 */ 2,
            /* 2 */ 1,
            /* 1 */ 1,
            /* 0 */ 0,
            /* f */ 4,
            /* e */ 3,
            /* d */ 3,
            /* c */ 2,
            /* b */ 3,
            /* a */ 2,
            /* 9 */ 2,
            /* 8 */ 1,
            /* 7 */ 3,
            /* 6 */ 2,
            /* 5 */ 2,
            /* 4 */ 1,
            /* 3 */ 2,
            /* 2 */ 1,
            /* 1 */ 1,
            /* 0 */ 0,
            /* f */ 4,
            /* e */ 3,
            /* d */ 3,
            /* c */ 2,
            /* b */ 3,
            /* a */ 2,
            /* 9 */ 2,
            /* 8 */ 1,
            /* 7 */ 3,
            /* 6 */ 2,
            /* 5 */ 2,
            /* 4 */ 1,
            /* 3 */ 2,
            /* 2 */ 1,
            /* 1 */ 1,
            /* 0 */ 0);
}

inline __m512i popcount_512(__m512i v) {
#if defined(__AVX512VPOPCNTDQ__)
    return _mm512_popcnt_epi64(v);
#else
    const __m512i lookup = get_lookup_512();
    const __m512i low_mask = _mm512_set1_epi8(0x0f);

    const __m512i lo = _mm512_and_si512(v, low_mask);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), low_mask);
    const __m512i popcnt_lo = _mm512_shuffle_epi8(lookup, lo);
    const __m512i popcnt_hi = _mm512_shuffle_epi8(lookup, hi);
    const __m512i popcnt = _mm512_add_epi8(popcnt_lo, popcnt_hi);
    return _mm512_sad_epu8(_mm512_setzero_si512(), popcnt);
#endif
}

// AVX2 helpers needed for AVX512 fallback paths (compute_inner_product)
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

inline __m512i round_nonnegative_ps_to_i32(__m512 x) {
    return _mm512_cvttps_epi32(_mm512_add_ps(x, _mm512_set1_ps(0.5f)));
}

inline void store_i32_as_u8_16(__m512i values, uint8_t* out) {
    const __m128i packed = _mm512_cvtusepi32_epi8(values);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), packed);
}

} // namespace

template <>
void lut_minmax_16<SIMDLevel::AVX512>(const float* tab, float& mn, float& mx) {
    const __m512 v = _mm512_loadu_ps(tab);
    mn = _mm512_reduce_min_ps(v);
    mx = _mm512_reduce_max_ps(v);
}

template <>
void minmax_values<SIMDLevel::AVX512>(
        const float* values,
        size_t n,
        float& mn,
        float& mx) {
    if (n == 0) {
        return;
    }

    size_t i = 0;
    __m512 mn_vec = _mm512_set1_ps(std::numeric_limits<float>::max());
    __m512 mx_vec = _mm512_set1_ps(std::numeric_limits<float>::lowest());
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(values + i);
        mn_vec = _mm512_min_ps(mn_vec, v);
        mx_vec = _mm512_max_ps(mx_vec, v);
    }

    if (i < n) {
        const __mmask16 mask =
                static_cast<__mmask16>((uint32_t(1) << (n - i)) - 1);
        const __m512 v = _mm512_maskz_loadu_ps(mask, values + i);
        mn_vec = _mm512_mask_min_ps(mn_vec, mask, mn_vec, v);
        mx_vec = _mm512_mask_max_ps(mx_vec, mask, mx_vec, v);
    }

    mn = _mm512_reduce_min_ps(mn_vec);
    mx = _mm512_reduce_max_ps(mx_vec);
}

template <>
void lut_quantize_16_to_uint8<SIMDLevel::AVX512>(
        const float* tab,
        float mn,
        float a,
        uint8_t* out) {
    const __m512 values = _mm512_loadu_ps(tab);
    const __m512 a_vec = _mm512_set1_ps(a);
    const __m512 scaled =
            _mm512_fmsub_ps(values, a_vec, _mm512_set1_ps(mn * a));
    __m512i rounded = round_nonnegative_ps_to_i32(scaled);
    rounded = _mm512_max_epi32(rounded, _mm512_setzero_si512());
    store_i32_as_u8_16(rounded, out);
}

template <>
void quantize_query_values<SIMDLevel::AVX512>(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t max_code,
        bool centered,
        uint8_t* rqq,
        size_t& sum_qq,
        int64_t& sum2_signed_odd_int) {
    const __m512 inv_delta_vec = _mm512_set1_ps(inv_delta);
    const __m512 v_min_times_inv_delta_vec = _mm512_set1_ps(v_min * inv_delta);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 max_code_ps = _mm512_set1_ps(static_cast<float>(max_code));
    const __m512i max_code_i32 = _mm512_set1_epi32(max_code);
    const __m512i two = _mm512_set1_epi32(2);

    size_t i = 0;
    if (centered) {
        __m512i sum_acc_lo = _mm512_setzero_si512();
        __m512i sum_acc_hi = _mm512_setzero_si512();
        __m512i sq_acc_lo = _mm512_setzero_si512();
        __m512i sq_acc_hi = _mm512_setzero_si512();
        for (; i + 16 <= d; i += 16) {
            const __m512 values = _mm512_loadu_ps(rq + i);
            __m512 scaled = _mm512_fmsub_ps(
                    values, inv_delta_vec, v_min_times_inv_delta_vec);
            scaled = _mm512_min_ps(_mm512_max_ps(scaled, zero), max_code_ps);
            __m512i rounded = round_nonnegative_ps_to_i32(scaled);

            sum_acc_lo = _mm512_add_epi64(
                    sum_acc_lo,
                    _mm512_cvtepi32_epi64(_mm512_castsi512_si256(rounded)));
            sum_acc_hi = _mm512_add_epi64(
                    sum_acc_hi,
                    _mm512_cvtepi32_epi64(
                            _mm512_extracti64x4_epi64(rounded, 1)));
            const __m512i signed_odd = _mm512_sub_epi32(
                    _mm512_mullo_epi32(rounded, two), max_code_i32);
            const __m512i signed_odd_sqr =
                    _mm512_mullo_epi32(signed_odd, signed_odd);
            sq_acc_lo = _mm512_add_epi64(
                    sq_acc_lo,
                    _mm512_cvtepi32_epi64(
                            _mm512_castsi512_si256(signed_odd_sqr)));
            sq_acc_hi = _mm512_add_epi64(
                    sq_acc_hi,
                    _mm512_cvtepi32_epi64(
                            _mm512_extracti64x4_epi64(signed_odd_sqr, 1)));
            store_i32_as_u8_16(rounded, rqq + i);
        }
        sum_qq += static_cast<uint64_t>(
                _mm512_reduce_add_epi64(sum_acc_lo) +
                _mm512_reduce_add_epi64(sum_acc_hi));
        sum2_signed_odd_int += _mm512_reduce_add_epi64(sq_acc_lo);
        sum2_signed_odd_int += _mm512_reduce_add_epi64(sq_acc_hi);
    } else {
        __m512i sum_acc_lo = _mm512_setzero_si512();
        __m512i sum_acc_hi = _mm512_setzero_si512();
        for (; i + 16 <= d; i += 16) {
            const __m512 values = _mm512_loadu_ps(rq + i);
            __m512 scaled = _mm512_fmsub_ps(
                    values, inv_delta_vec, v_min_times_inv_delta_vec);
            scaled = _mm512_min_ps(_mm512_max_ps(scaled, zero), max_code_ps);
            __m512i rounded = round_nonnegative_ps_to_i32(scaled);

            sum_acc_lo = _mm512_add_epi64(
                    sum_acc_lo,
                    _mm512_cvtepi32_epi64(_mm512_castsi512_si256(rounded)));
            sum_acc_hi = _mm512_add_epi64(
                    sum_acc_hi,
                    _mm512_cvtepi32_epi64(
                            _mm512_extracti64x4_epi64(rounded, 1)));
            store_i32_as_u8_16(rounded, rqq + i);
        }
        sum_qq += static_cast<uint64_t>(
                _mm512_reduce_add_epi64(sum_acc_lo) +
                _mm512_reduce_add_epi64(sum_acc_hi));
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
uint64_t bitwise_and_dot_product<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;
    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512((const __m512i*)(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        (const __m512i*)(query + j * size + offset));
                __m512i v_and = _mm512_and_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512(v_and);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                sum_512 = _mm512_add_epi64(sum_512, v_shifted);
            }
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }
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
        const auto yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            sum += popcount32(qv & yv) << j;
        }
    }
    return sum;
}

template <>
BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount<
        SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t dot_product = 0;
    uint64_t popcount_sum = 0;
    size_t offset = 0;
    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i dot_512 = _mm512_setzero_si512();
        __m512i pop_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512((const __m512i*)(data + offset));
            pop_512 = _mm512_add_epi64(pop_512, popcount_512(v_x));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        (const __m512i*)(query + j * size + offset));
                __m512i v_and = _mm512_and_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512(v_and);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                dot_512 = _mm512_add_epi64(dot_512, v_shifted);
            }
        }
        dot_product += _mm512_reduce_add_epi64(dot_512);
        popcount_sum += _mm512_reduce_add_epi64(pop_512);
    }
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
void bitwise_q4_batch_4<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results) {
    const __m512i lookup = get_lookup_512();
    const __m512i low_mask = _mm512_set1_epi8(0x0f);
    const __m512i zero = _mm512_setzero_si512();

    auto pop_bytes = [&](__m512i v) -> __m512i {
        const __m512i lo = _mm512_and_si512(v, low_mask);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), low_mask);
        return _mm512_add_epi8(
                _mm512_shuffle_epi8(lookup, lo),
                _mm512_shuffle_epi8(lookup, hi));
    };

    __m512i dots[4] = {zero, zero, zero, zero};
    __m512i pops[4] = {zero, zero, zero, zero};
    for (size_t off = 0; off < size; off += 64) {
        const size_t count = std::min(size - off, size_t(64));
        const __mmask64 mask =
                count == 64 ? ~__mmask64(0) : (__mmask64(1) << count) - 1;
        __m512i x[4];
        for (int i = 0; i < 4; ++i) {
            x[i] = _mm512_maskz_loadu_epi8(mask, data[i] + off);
            pops[i] = _mm512_add_epi64(
                    pops[i], _mm512_sad_epu8(zero, pop_bytes(x[i])));
        }
        __m512i q3 = _mm512_maskz_loadu_epi8(mask, query + 3 * size + off);
        __m512i q2 = _mm512_maskz_loadu_epi8(mask, query + 2 * size + off);
        __m512i q1 = _mm512_maskz_loadu_epi8(mask, query + 1 * size + off);
        __m512i q0 = _mm512_maskz_loadu_epi8(mask, query + 0 * size + off);
        for (int i = 0; i < 4; ++i) {
            __m512i acc8 = pop_bytes(_mm512_and_si512(q3, x[i]));
            acc8 = _mm512_add_epi8(
                    _mm512_add_epi8(acc8, acc8),
                    pop_bytes(_mm512_and_si512(q2, x[i])));
            acc8 = _mm512_add_epi8(
                    _mm512_add_epi8(acc8, acc8),
                    pop_bytes(_mm512_and_si512(q1, x[i])));
            acc8 = _mm512_add_epi8(
                    _mm512_add_epi8(acc8, acc8),
                    pop_bytes(_mm512_and_si512(q0, x[i])));
            dots[i] = _mm512_add_epi64(dots[i], _mm512_sad_epu8(zero, acc8));
        }
    }
    for (int i = 0; i < 4; ++i) {
        results[i] = {
                static_cast<uint64_t>(_mm512_reduce_add_epi64(dots[i])),
                static_cast<uint64_t>(_mm512_reduce_add_epi64(pops[i]))};
    }
}

template <>
void subtract_centroid_l2_minmax<SIMDLevel::AVX512>(
        const float* query,
        const float* centroid,
        size_t d,
        float* out,
        bool compute_minmax,
        float& l2sqr,
        float& mn,
        float& mx) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 vmin = _mm512_set1_ps(std::numeric_limits<float>::max());
    __m512 vmax = _mm512_set1_ps(std::numeric_limits<float>::lowest());
    size_t i = 0;
    if (centroid != nullptr) {
        for (; i + 32 <= d; i += 32) {
            __m512 v0 = _mm512_sub_ps(
                    _mm512_loadu_ps(query + i), _mm512_loadu_ps(centroid + i));
            __m512 v1 = _mm512_sub_ps(
                    _mm512_loadu_ps(query + i + 16),
                    _mm512_loadu_ps(centroid + i + 16));
            _mm512_storeu_ps(out + i, v0);
            _mm512_storeu_ps(out + i + 16, v1);
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            acc1 = _mm512_fmadd_ps(v1, v1, acc1);
            if (compute_minmax) {
                vmin = _mm512_min_ps(vmin, _mm512_min_ps(v0, v1));
                vmax = _mm512_max_ps(vmax, _mm512_max_ps(v0, v1));
            }
        }
        for (; i + 16 <= d; i += 16) {
            __m512 v0 = _mm512_sub_ps(
                    _mm512_loadu_ps(query + i), _mm512_loadu_ps(centroid + i));
            _mm512_storeu_ps(out + i, v0);
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            if (compute_minmax) {
                vmin = _mm512_min_ps(vmin, v0);
                vmax = _mm512_max_ps(vmax, v0);
            }
        }
    } else {
        const bool aliased = (query == out);
        for (; i + 32 <= d; i += 32) {
            __m512 v0 = _mm512_loadu_ps(query + i);
            __m512 v1 = _mm512_loadu_ps(query + i + 16);
            if (!aliased) {
                _mm512_storeu_ps(out + i, v0);
                _mm512_storeu_ps(out + i + 16, v1);
            }
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            acc1 = _mm512_fmadd_ps(v1, v1, acc1);
            if (compute_minmax) {
                vmin = _mm512_min_ps(vmin, _mm512_min_ps(v0, v1));
                vmax = _mm512_max_ps(vmax, _mm512_max_ps(v0, v1));
            }
        }
        for (; i + 16 <= d; i += 16) {
            __m512 v0 = _mm512_loadu_ps(query + i);
            if (!aliased) {
                _mm512_storeu_ps(out + i, v0);
            }
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            if (compute_minmax) {
                vmin = _mm512_min_ps(vmin, v0);
                vmax = _mm512_max_ps(vmax, v0);
            }
        }
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    float lo = compute_minmax ? _mm512_reduce_min_ps(vmin) : 0.0f;
    float hi = compute_minmax ? _mm512_reduce_max_ps(vmax) : 0.0f;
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
void fvec_madd_minmax_16<SIMDLevel::AVX512>(
        const float* pre,
        const float* ip,
        float bf,
        float* out,
        float& mn,
        float& mx) {
    const __m512 v = _mm512_fmadd_ps(
            _mm512_set1_ps(bf), _mm512_loadu_ps(ip), _mm512_loadu_ps(pre));
    _mm512_storeu_ps(out, v);
    mn = _mm512_reduce_min_ps(v);
    mx = _mm512_reduce_max_ps(v);
}

template <>
void rabitq_fs_build_lut_u8<SIMDLevel::AVX512>(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float a,
        uint8_t* out) {
    const float sc1 = a * c1;
    const float sc2 = a * c2;
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512i zero = _mm512_setzero_si512();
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
        __m512 s = _mm512_set1_ps(base);
        s = _mm512_mask_add_ps(
                s, static_cast<__mmask16>(0xAAAAu), s, _mm512_set1_ps(sv0));
        s = _mm512_mask_add_ps(
                s, static_cast<__mmask16>(0xCCCCu), s, _mm512_set1_ps(sv1));
        s = _mm512_mask_add_ps(
                s, static_cast<__mmask16>(0xF0F0u), s, _mm512_set1_ps(sv2));
        s = _mm512_mask_add_ps(
                s, static_cast<__mmask16>(0xFF00u), s, _mm512_set1_ps(sv3));
        const __m512i rounded = _mm512_max_epi32(
                _mm512_cvttps_epi32(_mm512_add_ps(s, half)), zero);
        _mm_storeu_si128(
                reinterpret_cast<__m128i*>(out + m * 16),
                _mm512_cvtusepi32_epi8(rounded));
    }
}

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
        uint8_t* out_idx) {
    const __m512 v_one_a = _mm512_set1_ps(one_a);
    const __m512 v_bias = _mm512_set1_ps(bias);
    const __m512 v_c34 = _mm512_set1_ps(c34);
    const __m512 v_qr = _mm512_set1_ps(qr_to_c);
    const __m512 v_neg2 = _mm512_set1_ps(-2.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_thr = _mm512_set1_ps(thresh);
    const __m512i idx_even = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd = _mm512_setr_epi32(
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const float* facs = reinterpret_cast<const float*>(aux_base);

    int nhits = 0;
    size_t j = 0;
    for (; j + 16 <= max_pos; j += 16) {
        const __m256i d16_u16 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d32tab + j));
        const __m512 d16 = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(d16_u16));
        const __m512 norm_d = _mm512_fmadd_ps(d16, v_one_a, v_bias);
        const __m512 fdot = _mm512_sub_ps(norm_d, v_c34);

        const __m512 p0 = _mm512_loadu_ps(facs + 2 * j);
        const __m512 p1 = _mm512_loadu_ps(facs + 2 * j + 16);
        const __m512 o_l2 = _mm512_permutex2var_ps(p0, idx_even, p1);
        const __m512 dp_m = _mm512_permutex2var_ps(p0, idx_odd, p1);

        const __m512 pre = _mm512_fmadd_ps(
                _mm512_mul_ps(v_neg2, dp_m), fdot, _mm512_add_ps(o_l2, v_qr));
        const __m512 adj = _mm512_max_ps(v_zero, pre);
        uint32_t mask = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(adj, v_thr, _CMP_LT_OQ));
        if (mask != 0) {
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, adj);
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
void rabitq_fs_minmax_span<SIMDLevel::AVX512>(
        const uint8_t* rqq,
        size_t d,
        size_t M,
        float c1,
        float c2,
        float& b_out,
        float& span_out,
        float& max_span_out) {
    const __m512 vc1 = _mm512_set1_ps(c1);
    const __m512 vc2 = _mm512_set1_ps(c2);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7fffffff);
    __m512 v_b = _mm512_setzero_ps();
    __m512 v_span = _mm512_setzero_ps();
    __m512 v_max_span =
            _mm512_set1_ps(-std::numeric_limits<float>::infinity());

    const size_t full_M = d / 4;
    const size_t d16 = (full_M / 4) * 16;
    size_t i = 0;
    for (; i < d16; i += 16) {
        const __m128i b16 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(rqq + i));
        const __m512 f16 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b16));
        const __m512 v = _mm512_fmadd_ps(vc1, f16, vc2);
        v_b = _mm512_add_ps(v_b, _mm512_min_ps(v_zero, v));
        const __m512 av = _mm512_castsi512_ps(
                _mm512_and_si512(_mm512_castps_si512(v), v_abs_mask));
        v_span = _mm512_add_ps(v_span, av);
        const __m512 s2 = _mm512_add_ps(
                av, _mm512_shuffle_ps(av, av, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m512 s4 = _mm512_add_ps(
                s2, _mm512_shuffle_ps(s2, s2, _MM_SHUFFLE(2, 3, 0, 1)));
        v_max_span = _mm512_max_ps(v_max_span, s4);
    }

    float b_j = _mm512_reduce_add_ps(v_b);
    float span_j = _mm512_reduce_add_ps(v_span);
    float max_sp = _mm512_reduce_max_ps(v_max_span);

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
        float& b_out) {
    float max_span_LUT = -std::numeric_limits<float>::infinity();
    float max_span_dis = 0.0f;
    float b = 0.0f;

    if (dsub == 4) {
        const __m512i idx_transpose = _mm512_setr_epi32(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        for (size_t m = 0; m < M; ++m) {
            const __m512 qv = _mm512_broadcast_f32x4(_mm_loadu_ps(xi + m * 4));
            const float* cm = centroids + m * 64;
            __m512 d0 = _mm512_sub_ps(qv, _mm512_loadu_ps(cm + 0));
            __m512 d1 = _mm512_sub_ps(qv, _mm512_loadu_ps(cm + 16));
            __m512 d2 = _mm512_sub_ps(qv, _mm512_loadu_ps(cm + 32));
            __m512 d3 = _mm512_sub_ps(qv, _mm512_loadu_ps(cm + 48));
            d0 = _mm512_mul_ps(d0, d0);
            d1 = _mm512_mul_ps(d1, d1);
            d2 = _mm512_mul_ps(d2, d2);
            d3 = _mm512_mul_ps(d3, d3);

            const __m512 s01 = _mm512_add_ps(
                    _mm512_unpacklo_ps(d0, d1), _mm512_unpackhi_ps(d0, d1));
            const __m512 s23 = _mm512_add_ps(
                    _mm512_unpacklo_ps(d2, d3), _mm512_unpackhi_ps(d2, d3));
            const __m512 ev = _mm512_shuffle_ps(s01, s23, 0x44);
            const __m512 od = _mm512_shuffle_ps(s01, s23, 0xEE);
            const __m512 tab16 = _mm512_permutexvar_ps(
                    idx_transpose, _mm512_add_ps(ev, od));

            _mm512_storeu_ps(lut_q + m * 16, tab16);
            const float mn = _mm512_reduce_min_ps(tab16);
            const float mx = _mm512_reduce_max_ps(tab16);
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
            fvec_L2sqr_ny<SIMDLevel::AVX512>(
                    tab, xi + m * dsub, centroids + m * 16 * dsub, dsub, 16);
            const __m512 tab16 = _mm512_loadu_ps(tab);
            const float mn = _mm512_reduce_min_ps(tab16);
            const float mx = _mm512_reduce_max_ps(tab16);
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

    const __m512 a_vec = _mm512_set1_ps(a);
    const __m512i zero = _mm512_setzero_si512();
    for (size_t m = 0; m < M; ++m) {
        const __m512 values = _mm512_loadu_ps(lut_q + m * 16);
        const __m512 scaled =
                _mm512_fmsub_ps(values, a_vec, _mm512_set1_ps(mins[m] * a));
        const __m512i rounded =
                _mm512_max_epi32(round_nonnegative_ps_to_i32(scaled), zero);
        store_i32_as_u8_16(rounded, out_i + m * 16);
    }
    if (M2 > M) {
        std::memset(out_i + M * 16, 0, (M2 - M) * 16);
    }
}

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
        float& max_span_out) {
    const __m512 inv_delta_vec = _mm512_set1_ps(inv_delta);
    const __m512 v_min_inv = _mm512_set1_ps(v_min * inv_delta);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 max_code_ps = _mm512_set1_ps(static_cast<float>(max_code));
    const __m512 vc1 = _mm512_set1_ps(c1);
    const __m512 vc2 = _mm512_set1_ps(c2);
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7fffffff);

    __m512i v_sum = _mm512_setzero_si512();
    __m512 v_b = _mm512_setzero_ps();
    __m512 v_span = _mm512_setzero_ps();
    __m512 v_max_span =
            _mm512_set1_ps(-std::numeric_limits<float>::infinity());

    const size_t full_M = d / 4;
    const size_t d16 = (full_M / 4) * 16;
    size_t i = 0;
    for (; i < d16; i += 16) {
        const __m512 vals = _mm512_loadu_ps(rq + i);
        __m512 scaled = _mm512_fmsub_ps(vals, inv_delta_vec, v_min_inv);
        scaled = _mm512_min_ps(_mm512_max_ps(scaled, v_zero), max_code_ps);
        const __m512i rounded = round_nonnegative_ps_to_i32(scaled);
        v_sum = _mm512_add_epi32(v_sum, rounded);
        store_i32_as_u8_16(rounded, rqq + i);

        const __m512 f16 = _mm512_cvtepi32_ps(rounded);
        const __m512 v = _mm512_fmadd_ps(vc1, f16, vc2);
        v_b = _mm512_add_ps(v_b, _mm512_min_ps(v_zero, v));
        const __m512 av = _mm512_castsi512_ps(
                _mm512_and_si512(_mm512_castps_si512(v), v_abs_mask));
        v_span = _mm512_add_ps(v_span, av);
        const __m512 s2 = _mm512_add_ps(
                av, _mm512_shuffle_ps(av, av, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m512 s4 = _mm512_add_ps(
                s2, _mm512_shuffle_ps(s2, s2, _MM_SHUFFLE(2, 3, 0, 1)));
        v_max_span = _mm512_max_ps(v_max_span, s4);
    }

    size_t sq = static_cast<size_t>(_mm512_reduce_add_epi32(v_sum));
    float b_j = _mm512_reduce_add_ps(v_b);
    float span_j = _mm512_reduce_add_ps(v_span);
    float max_sp = _mm512_reduce_max_ps(v_max_span);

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
void quantize_and_rearrange_q4<SIMDLevel::AVX512>(
        const float* rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* rearranged_out,
        size_t& sum_qq) {
    const size_t offset = (d + 7) / 8;
    const __m512 inv_delta_vec = _mm512_set1_ps(inv_delta);
    const __m512 v_min_inv = _mm512_set1_ps(v_min * inv_delta);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 max_code_ps = _mm512_set1_ps(15.0f);
    const __m512i m0 = _mm512_set1_epi8(1);
    const __m512i m1 = _mm512_set1_epi8(2);
    const __m512i m2 = _mm512_set1_epi8(4);
    const __m512i m3 = _mm512_set1_epi8(8);

    __m512i v_sum = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        auto quant16 = [&](size_t off) -> __m128i {
            __m512 sc = _mm512_fmsub_ps(
                    _mm512_loadu_ps(rq + off), inv_delta_vec, v_min_inv);
            sc = _mm512_min_ps(_mm512_max_ps(sc, v_zero), max_code_ps);
            __m512i r = round_nonnegative_ps_to_i32(sc);
            v_sum = _mm512_add_epi32(v_sum, r);
            return _mm512_cvtusepi32_epi8(r);
        };
        __m128i b0 = quant16(i + 0);
        __m128i b1 = quant16(i + 16);
        __m128i b2 = quant16(i + 32);
        __m128i b3 = quant16(i + 48);
        __m512i vals = _mm512_inserti32x4(
                _mm512_inserti32x4(
                        _mm512_inserti32x4(_mm512_castsi128_si512(b0), b1, 1),
                        b2,
                        2),
                b3,
                3);
        const size_t boff = i >> 3;
        __mmask64 p0 = _mm512_test_epi8_mask(vals, m0);
        __mmask64 p1 = _mm512_test_epi8_mask(vals, m1);
        __mmask64 p2 = _mm512_test_epi8_mask(vals, m2);
        __mmask64 p3 = _mm512_test_epi8_mask(vals, m3);
        std::memcpy(rearranged_out + 0 * offset + boff, &p0, 8);
        std::memcpy(rearranged_out + 1 * offset + boff, &p1, 8);
        std::memcpy(rearranged_out + 2 * offset + boff, &p2, 8);
        std::memcpy(rearranged_out + 3 * offset + boff, &p3, 8);
    }

    size_t sq = static_cast<size_t>(_mm512_reduce_add_epi32(v_sum));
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
uint64_t bitwise_xor_dot_product<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;
    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512((const __m512i*)(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        (const __m512i*)(query + j * size + offset));
                __m512i v_xor = _mm512_xor_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512(v_xor);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                sum_512 = _mm512_add_epi64(sum_512, v_shifted);
            }
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }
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
uint64_t popcount<SIMDLevel::AVX512>(const uint8_t* data, size_t size) {
    uint64_t sum = 0;
    size_t offset = 0;
    if (offset + 512 / 8 <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (size_t end; (end = offset + 512 / 8) <= size; offset = end) {
            __m512i v_x = _mm512_loadu_si512((const __m512i*)(data + offset));
            __m512i v_popcnt = popcount_512(v_x);
            sum_512 = _mm512_add_epi64(sum_512, v_popcnt);
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }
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
void rearrange_bit_planes<SIMDLevel::AVX512>(
        const uint8_t* rotated_qq,
        size_t d,
        size_t qb,
        uint8_t* out) {
    const size_t offset = (d + 7) / 8;
    memset(out, 0, offset * qb);
    size_t idim = 0;
    for (; idim + 64 <= d; idim += 64) {
        __m512i vals = _mm512_loadu_si512((const __m512i*)(rotated_qq + idim));
        for (size_t iv = 0; iv < qb; iv++) {
            __m512i mask = _mm512_set1_epi8(static_cast<char>(1 << iv));
            __mmask64 bits = _mm512_test_epi8_mask(vals, mask);
            memcpy(&out[iv * offset + idim / 8], &bits, 8);
        }
    }
    for (; idim + 32 <= d; idim += 32) {
        __m256i vals = _mm256_loadu_si256((const __m256i*)(rotated_qq + idim));
        for (size_t iv = 0; iv < qb; iv++) {
            __m256i mask = _mm256_set1_epi8(static_cast<char>(1 << iv));
            __m256i bits =
                    _mm256_cmpeq_epi8(_mm256_and_si256(vals, mask), mask);
            uint32_t packed = static_cast<uint32_t>(_mm256_movemask_epi8(bits));
            memcpy(&out[iv * offset + idim / 8], &packed, 4);
        }
    }
    for (; idim < d; idim++) {
        for (size_t iv = 0; iv < qb; iv++) {
            const bool bit = ((rotated_qq[idim] & (1 << iv)) != 0);
            out[iv * offset + idim / 8] |= bit ? (1 << (idim % 8)) : 0;
        }
    }
}

template <>
void bitwise_q4_dots_compact<SIMDLevel::AVX512>(
        const uint8_t* query_planes,
        const uint8_t* compact_signs,
        size_t sign_stride,
        size_t list_size,
        uint32_t* dots_out) {
    const __m512i lookup = get_lookup_512();
    const __m512i low_mask = _mm512_set1_epi8(0x0f);
    const __m512i zero = _mm512_setzero_si512();
    auto popcnt_bytes = [&](__m512i v) -> __m512i {
        const __m512i lo = _mm512_and_si512(v, low_mask);
        const __m512i hi =
                _mm512_and_si512(_mm512_srli_epi16(v, 4), low_mask);
        return _mm512_add_epi8(
                _mm512_shuffle_epi8(lookup, lo),
                _mm512_shuffle_epi8(lookup, hi));
    };

    if (sign_stride == 64) {
        const __m512i q0 = _mm512_loadu_si512(query_planes + 0);
        const __m512i q1 = _mm512_loadu_si512(query_planes + 64);
        const __m512i q2 = _mm512_loadu_si512(query_planes + 128);
        const __m512i q3 = _mm512_loadu_si512(query_planes + 192);
        for (size_t j = 0; j < list_size; ++j) {
            const __m512i x = _mm512_loadu_si512(compact_signs + j * 64);
            __m512i w = popcnt_bytes(_mm512_and_si512(q3, x));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q2, x)));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q1, x)));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q0, x)));
            dots_out[j] = static_cast<uint32_t>(
                    _mm512_reduce_add_epi64(_mm512_sad_epu8(w, zero)));
        }
        return;
    }

    for (size_t j = 0; j < list_size; ++j) {
        const uint8_t* xp = compact_signs + j * sign_stride;
        __m512i acc = _mm512_setzero_si512();
        for (size_t off = 0; off < sign_stride; off += 64) {
            const __m512i x = _mm512_loadu_si512(xp + off);
            const __m512i q0 =
                    _mm512_loadu_si512(query_planes + 0 * sign_stride + off);
            const __m512i q1 =
                    _mm512_loadu_si512(query_planes + 1 * sign_stride + off);
            const __m512i q2 =
                    _mm512_loadu_si512(query_planes + 2 * sign_stride + off);
            const __m512i q3 =
                    _mm512_loadu_si512(query_planes + 3 * sign_stride + off);
            __m512i w = popcnt_bytes(_mm512_and_si512(q3, x));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q2, x)));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q1, x)));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q0, x)));
            acc = _mm512_add_epi64(acc, _mm512_sad_epu8(w, zero));
        }
        dots_out[j] = static_cast<uint32_t>(_mm512_reduce_add_epi64(acc));
    }
}

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

namespace {

inline float ip_1exbit_avx512(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        float cb) {
    __m512 acc = _mm512_setzero_ps();
    const __m512 v_cb = _mm512_set1_ps(cb);
    const __m512 v_two = _mm512_set1_ps(2.0f);
    const __m512 v_one = _mm512_set1_ps(1.0f);

    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        uint16_t sb16;
        memcpy(&sb16, sign_bits + i / 8, sizeof(uint16_t));
        uint16_t eb16;
        memcpy(&eb16, ex_code + i / 8, sizeof(uint16_t));

        __m512 sb_f = _mm512_maskz_mov_ps(_cvtu32_mask16(sb16), v_one);
        __m512 eb_f = _mm512_maskz_mov_ps(_cvtu32_mask16(eb16), v_one);

        __m512 recon = _mm512_add_ps(_mm512_fmadd_ps(sb_f, v_two, eb_f), v_cb);
        __m512 rq = _mm512_loadu_ps(rotated_q + i);
        acc = _mm512_fmadd_ps(rq, recon, acc);
    }

    float result = _mm512_reduce_add_ps(acc);
    result += ip_scalar(sign_bits, ex_code, rotated_q, i, d, 1, cb);
    return result;
}

/// Extra-bit decoding for ex_bits in [2, 7]: _pdep_u64(codes, code_mask)
/// moves each of the 8 codes packed in a uint64 into its own byte.
struct BitplaneTablesAVX512 {
    uint64_t code_mask;
    __m512 sign_weight; ///< 2^ex_bits, for the sign bit

    explicit BitplaneTablesAVX512(size_t ex_bits)
            : code_mask(((1ULL << ex_bits) - 1) * 0x0101010101010101ULL),
              sign_weight(_mm512_set1_ps(static_cast<float>(1u << ex_bits))) {}
};

/// recon plus the extra-bit values of 16 codes, the first 8 packed in lo64
/// and the next 8 in hi64
inline __m512 add_bitplanes_avx512(
        __m512 recon,
        uint64_t lo64,
        uint64_t hi64,
        const BitplaneTablesAVX512& t) {
    const __m128i codes = _mm_insert_epi64(
            _mm_cvtsi64_si128(
                    static_cast<long long>(_pdep_u64(lo64, t.code_mask))),
            static_cast<long long>(_pdep_u64(hi64, t.code_mask)),
            1);
    return _mm512_add_ps(
            recon, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes)));
}

// Kernel for ex_bits in [2, 7]. It scores 16 dims per pass, and decodes
// the 16 extra-bit codes with two _pdep_u64. Reads can run
// past the codes into the row tail, which stays in bounds.
inline float ip_bitplane_avx512(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    const __m512 v_cb = _mm512_set1_ps(cb);
    const BitplaneTablesAVX512 tables(ex_bits);
    const __m512 v_cb_sw = _mm512_add_ps(v_cb, tables.sign_weight);

    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        uint32_t sb32 = 0;
        memcpy(&sb32, sign_bits + (i / 8), sizeof(uint32_t));
        __m512 base0 = _mm512_mask_mov_ps(
                v_cb, static_cast<__mmask16>(sb32 & 0xffffu), v_cb_sw);
        __m512 base1 = _mm512_mask_mov_ps(
                v_cb, static_cast<__mmask16>(sb32 >> 16), v_cb_sw);

        uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        memcpy(&lo0, ex_code + (i / 8) * ex_bits, sizeof(uint64_t));
        memcpy(&hi0, ex_code + ((i / 8) + 1) * ex_bits, sizeof(uint64_t));
        memcpy(&lo1, ex_code + ((i / 8) + 2) * ex_bits, sizeof(uint64_t));
        memcpy(&hi1, ex_code + ((i / 8) + 3) * ex_bits, sizeof(uint64_t));
        __m512 recon0 = add_bitplanes_avx512(base0, lo0, hi0, tables);
        __m512 recon1 = add_bitplanes_avx512(base1, lo1, hi1, tables);

        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(rotated_q + i), recon0, acc0);
        acc1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(rotated_q + i + 16), recon1, acc1);
    }
    for (; i + 16 <= d; i += 16) {
        uint16_t sb = 0;
        memcpy(&sb, sign_bits + (i / 8), sizeof(uint16_t));
        __m512 base = _mm512_mask_mov_ps(
                v_cb, static_cast<__mmask16>(sb), v_cb_sw);

        uint64_t lo64 = 0;
        uint64_t hi64 = 0;
        memcpy(&lo64, ex_code + (i / 8) * ex_bits, sizeof(uint64_t));
        memcpy(&hi64, ex_code + ((i / 8) + 1) * ex_bits, sizeof(uint64_t));
        __m512 recon = add_bitplanes_avx512(base, lo64, hi64, tables);

        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(rotated_q + i), recon, acc0);
    }

    // Half-width step: keeps the scalar tail under 8 dims when d is a multiple
    // of 8 but not of 16 (e.g. 200, 1000). The upper 8 lanes are masked off
    // throughout, and rotated_q is loaded masked so nothing is read past the
    // end.
    if (i + 8 <= d) {
        const __mmask16 low8 = static_cast<__mmask16>(0x00ff);
        __m512 base = _mm512_mask_mov_ps(
                v_cb, static_cast<__mmask16>(sign_bits[i / 8]), v_cb_sw);

        uint64_t lo64 = 0;
        memcpy(&lo64, ex_code + (i / 8) * ex_bits, sizeof(uint64_t));
        __m512 recon = add_bitplanes_avx512(base, lo64, 0, tables);

        __m512 rq = _mm512_maskz_loadu_ps(low8, rotated_q + i);
        acc0 = _mm512_fmadd_ps(rq, recon, acc0);
        i += 8;
    }

    float result = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    result += ip_scalar(sign_bits, ex_code, rotated_q, i, d, ex_bits, cb);
    return result;
}

// sum_i rotated_q[i] * ex_code[i] for one-byte extra codes. Two accumulators,
// so that consecutive FMAs do not wait on each other.
inline float ex_ip_8bit_avx512(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    auto step = [&](__m512& acc, size_t i) {
        const __m128i bytes =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ex_code + i));
        acc = _mm512_fmadd_ps(
                _mm512_loadu_ps(rotated_q + i),
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)),
                acc);
    };
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        step(acc0, i);
        step(acc1, i + 16);
    }
    if (i + 16 <= d) {
        step(acc0, i);
        i += 16;
    }
    // Half-width step: the upper 8 lanes see zero codes and a masked load.
    if (i + 8 <= d) {
        const __m128i bytes =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ex_code + i));
        acc1 = _mm512_fmadd_ps(
                _mm512_maskz_loadu_ps(0x00ff, rotated_q + i),
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)),
                acc1);
        i += 8;
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) +
            ex_ip_scalar(ex_code, rotated_q, i, d, 8);
}

// sum_i rotated_q[i] * ex_i for ex_bits in [2, 7]: ip_bitplane_avx512
// without the sign bits, and without reading past the codes.
inline float ex_ip_bitplane_avx512(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits) {
    __m512 acc = _mm512_setzero_ps();
    const BitplaneTablesAVX512 tables(ex_bits);

    const size_t total_bytes = (d * ex_bits + 7) / 8;
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const uint64_t lo64 =
                load_ex_code_window(ex_code, (i / 8) * ex_bits, total_bytes);
        const uint64_t hi64 = load_ex_code_window(
                ex_code, ((i / 8) + 1) * ex_bits, total_bytes);
        const __m512 recon =
                add_bitplanes_avx512(_mm512_setzero_ps(), lo64, hi64, tables);
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(rotated_q + i), recon, acc);
    }

    // Half-width step, as in ip_bitplane_avx512.
    if (i + 8 <= d) {
        const uint64_t lo64 =
                load_ex_code_window(ex_code, (i / 8) * ex_bits, total_bytes);
        const __m512 recon =
                add_bitplanes_avx512(_mm512_setzero_ps(), lo64, 0, tables);
        acc = _mm512_fmadd_ps(
                _mm512_maskz_loadu_ps(0x00ff, rotated_q + i), recon, acc);
        i += 8;
    }

    return _mm512_reduce_add_ps(acc) +
            ex_ip_scalar(ex_code, rotated_q, i, d, ex_bits);
}

} // namespace

template <>
float compute_inner_product<SIMDLevel::AVX512>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    if (ex_bits == 8) {
        // RBQ9 has one byte per extra code: no bit-plane extraction or BMI2.
        __m512 acc = _mm512_setzero_ps();
        const __m512 weight = _mm512_set1_ps(256.f);
        const __m512 offset = _mm512_set1_ps(cb);
        size_t i = 0;
        for (; i + 16 <= d; i += 16) {
            uint16_t signs;
            memcpy(&signs, sign_bits + i / 8, sizeof(signs));
            const __m128i bytes = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(ex_code + i));
            __m512 recon = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
            recon = _mm512_mask_add_ps(recon, signs, recon, weight);
            acc = _mm512_fmadd_ps(
                    _mm512_loadu_ps(rotated_q + i),
                    _mm512_add_ps(recon, offset),
                    acc);
        }
        return _mm512_reduce_add_ps(acc) +
                ip_scalar(sign_bits, ex_code, rotated_q, i, d, ex_bits, cb);
    }
    if (ex_bits == 1) {
        return ip_1exbit_avx512(sign_bits, ex_code, rotated_q, d, cb);
    }
    if (ex_bits == 3) {
        // Pure-SIMD 3-bit unpack (zero _pdep_u64, zero GPR-to-vector stalls).
        const __m512i shifts = _mm512_setr_epi32(
                0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21);
        const __m512i mask7 = _mm512_set1_epi32(7);
        const __m512i eight = _mm512_set1_epi32(8);
        const __m512 v_cb = _mm512_set1_ps(cb);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();

        auto load_u32 = [](const uint8_t* p) -> int {
            uint32_t v;
            memcpy(&v, p, sizeof(v));
            return static_cast<int>(v);
        };
        auto unpack16 = [&](const uint8_t* p, __mmask16 sb16) -> __m512 {
            const __m256i vlo = _mm256_set1_epi32(load_u32(p));
            const __m256i vhi = _mm256_set1_epi32(load_u32(p + 3));
            const __m512i raw =
                    _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
            const __m512i ex =
                    _mm512_and_si512(_mm512_srlv_epi32(raw, shifts), mask7);
            const __m512i code = _mm512_mask_or_epi32(ex, sb16, ex, eight);
            return _mm512_add_ps(_mm512_cvtepi32_ps(code), v_cb);
        };

        size_t i = 0;
        for (; i + 32 <= d; i += 32) {
            uint32_t sb32;
            memcpy(&sb32, sign_bits + (i >> 3), sizeof(sb32));
            const uint8_t* ep = ex_code + (i >> 3) * 3;
            const __m512 r0 =
                    unpack16(ep, static_cast<__mmask16>(sb32 & 0xffffu));
            const __m512 r1 = unpack16(ep + 6, static_cast<__mmask16>(sb32 >> 16));
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(rotated_q + i), r0, acc0);
            acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(rotated_q + i + 16), r1, acc1);
        }
        for (; i + 16 <= d; i += 16) {
            uint16_t sb16;
            memcpy(&sb16, sign_bits + (i >> 3), sizeof(sb16));
            const __m512 r0 = unpack16(
                    ex_code + (i >> 3) * 3, static_cast<__mmask16>(sb16));
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(rotated_q + i), r0, acc0);
        }
        if (i + 8 <= d) {
            const __mmask16 low8 = static_cast<__mmask16>(0x00ff);
            const __m512i raw = _mm512_castsi256_si512(
                    _mm256_set1_epi32(load_u32(ex_code + (i >> 3) * 3)));
            const __m512i ex =
                    _mm512_and_si512(_mm512_srlv_epi32(raw, shifts), mask7);
            const __m512i code = _mm512_mask_or_epi32(
                    ex, static_cast<__mmask16>(sign_bits[i >> 3]), ex, eight);
            const __m512 r0 = _mm512_add_ps(_mm512_cvtepi32_ps(code), v_cb);
            acc0 = _mm512_fmadd_ps(
                    _mm512_maskz_loadu_ps(low8, rotated_q + i), r0, acc0);
            i += 8;
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) +
                ip_scalar(sign_bits, ex_code, rotated_q, i, d, 3, cb);
    }

    if (ex_bits <= 7) {
        return ip_bitplane_avx512(
                sign_bits, ex_code, rotated_q, d, ex_bits, cb);
    }
    return ip_scalar(sign_bits, ex_code, rotated_q, 0, d, ex_bits, cb);
}

template <>
void compute_ip_3exbit_batch_4<SIMDLevel::AVX512>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out) {
    const __m512i shifts = _mm512_setr_epi32(
            0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21);
    const __m512i mask7 = _mm512_set1_epi32(7);
    const __m512i eight = _mm512_set1_epi32(8);
    __m512 q_sum_v = _mm512_setzero_ps();
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    auto load_u32 = [](const uint8_t* p) -> int {
        uint32_t v;
        memcpy(&v, p, sizeof(v));
        return static_cast<int>(v);
    };
    auto unpack16 = [&](const uint8_t* sptr,
                        const uint8_t* eptr,
                        size_t byte_off,
                        size_t ex_off) -> __m512 {
        uint16_t sb16;
        memcpy(&sb16, sptr + byte_off, sizeof(sb16));
        const uint8_t* p = eptr + ex_off;
        const __m256i vlo = _mm256_set1_epi32(load_u32(p));
        const __m256i vhi = _mm256_set1_epi32(load_u32(p + 3));
        const __m512i raw =
                _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
        const __m512i ex =
                _mm512_and_si512(_mm512_srlv_epi32(raw, shifts), mask7);
        const __m512i code = _mm512_mask_or_epi32(
                ex, static_cast<__mmask16>(sb16), ex, eight);
        return _mm512_cvtepi32_ps(code);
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
    for (; i + 16 <= d; i += 16) {
        const __m512 rq = _mm512_loadu_ps(rotated_q + i);
        q_sum_v = _mm512_add_ps(q_sum_v, rq);
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        acc0 = _mm512_fmadd_ps(rq, unpack16(s0, e0, boff, eoff), acc0);
        acc1 = _mm512_fmadd_ps(rq, unpack16(s1, e1, boff, eoff), acc1);
        acc2 = _mm512_fmadd_ps(rq, unpack16(s2, e2, boff, eoff), acc2);
        acc3 = _mm512_fmadd_ps(rq, unpack16(s3, e3, boff, eoff), acc3);
    }

    const float bias = cb * _mm512_reduce_add_ps(q_sum_v);
    out[0] = _mm512_reduce_add_ps(acc0) + bias;
    out[1] = _mm512_reduce_add_ps(acc1) + bias;
    out[2] = _mm512_reduce_add_ps(acc2) + bias;
    out[3] = _mm512_reduce_add_ps(acc3) + bias;
    if (i < d) {
        for (int u = 0; u < 4; ++u) {
            out[u] += ip_scalar(sign_ptrs[u], ex_ptrs[u], rotated_q, i, d, 3, cb);
        }
    }
}

template <>
float compute_inner_product_with_sign_ip<SIMDLevel::AVX512>(
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb,
        float sign_ip,
        float q_sum) {
    float ex_ip = 0.0f;
    if (ex_bits == 8) {
        ex_ip = ex_ip_8bit_avx512(ex_code, rotated_q, d);
    } else if (ex_bits == 1) {
        // One extra bit per dim has the sign-bit layout.
        ex_ip = fvec_masked_sum<SIMDLevel::AVX512>(rotated_q, ex_code, d);
    } else if (ex_bits >= 2 && ex_bits <= 7) {
        ex_ip = ex_ip_bitplane_avx512(ex_code, rotated_q, d, ex_bits);
    }
    return add_sign_and_bias_terms(ex_ip, ex_bits, cb, sign_ip, q_sum);
}

} // namespace faiss::rabitq::multibit

namespace faiss::rabitq {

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
        uint32_t* ref_out) {
    size_t nref = 0;
    const __m512i lookup = get_lookup_512();
    const __m512i low_mask = _mm512_set1_epi8(0x0f);
    const __m512i zero = _mm512_setzero_si512();
    auto popcnt_bytes = [&](__m512i v) -> __m512i {
        const __m512i lo = _mm512_and_si512(v, low_mask);
        const __m512i hi =
                _mm512_and_si512(_mm512_srli_epi16(v, 4), low_mask);
        return _mm512_add_epi8(
                _mm512_shuffle_epi8(lookup, lo),
                _mm512_shuffle_epi8(lookup, hi));
    };

    if (sign_bytes <= 64) {
        const __mmask64 smask = (sign_bytes == 64)
                ? ~__mmask64(0)
                : ((__mmask64(1) << sign_bytes) - 1);
        const __m512i q0 =
                _mm512_maskz_loadu_epi8(smask, query_planes + 0 * sign_bytes);
        const __m512i q1 =
                _mm512_maskz_loadu_epi8(smask, query_planes + 1 * sign_bytes);
        const __m512i q2 =
                _mm512_maskz_loadu_epi8(smask, query_planes + 2 * sign_bytes);
        const __m512i q3 =
                _mm512_maskz_loadu_epi8(smask, query_planes + 3 * sign_bytes);
        for (size_t j = 0; j < list_size; ++j) {
            if (j + 4 < list_size) {
                _mm_prefetch(
                        reinterpret_cast<const char*>(
                                codes + (j + 4) * code_size),
                        _MM_HINT_T0);
            }
            const uint8_t* c = codes + j * code_size;
            const __m512i x = _mm512_maskz_loadu_epi8(smask, c);
            const uint64_t pop = static_cast<uint64_t>(_mm512_reduce_add_epi64(
                    _mm512_sad_epu8(popcnt_bytes(x), zero)));
            __m512i w = popcnt_bytes(_mm512_and_si512(q3, x));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q2, x)));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q1, x)));
            w = _mm512_add_epi8(
                    _mm512_add_epi8(w, w),
                    popcnt_bytes(_mm512_and_si512(q0, x)));
            const uint64_t dot = static_cast<uint64_t>(
                    _mm512_reduce_add_epi64(_mm512_sad_epu8(w, zero)));
            const float* fac = reinterpret_cast<const float*>(c + sign_bytes);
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

    for (size_t j = 0; j < list_size; ++j) {
        const uint8_t* c = codes + j * code_size;
        const auto res =
                bitwise_and_dot_product_with_popcount<SIMDLevel::AVX512>(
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
void build_q4_nibble_lut<SIMDLevel::AVX512>(
        const float* __restrict rq,
        size_t d,
        float v_min,
        float inv_delta,
        uint8_t* __restrict lut_out,
        size_t& sum_qq) {
    const __m512 inv_delta_vec = _mm512_set1_ps(inv_delta);
    const __m512 v_min_inv = _mm512_set1_ps(v_min * inv_delta);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 max_code_ps = _mm512_set1_ps(15.0f);
    __m512i v_sum = _mm512_setzero_si512();
    alignas(64) int32_t qbuf[16];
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
    for (; i + 16 <= d; i += 16) {
        __m512 sc = _mm512_fmsub_ps(
                _mm512_loadu_ps(rq + i), inv_delta_vec, v_min_inv);
        sc = _mm512_min_ps(_mm512_max_ps(sc, v_zero), max_code_ps);
        __m512i r = round_nonnegative_ps_to_i32(sc);
        v_sum = _mm512_add_epi32(v_sum, r);
        _mm512_store_si512(reinterpret_cast<__m512i*>(qbuf), r);
        const size_t g = i >> 2;
        write_group(qbuf[0], qbuf[1], qbuf[2], qbuf[3], lut_out + (g + 0) * 16);
        write_group(qbuf[4], qbuf[5], qbuf[6], qbuf[7], lut_out + (g + 1) * 16);
        write_group(qbuf[8], qbuf[9], qbuf[10], qbuf[11], lut_out + (g + 2) * 16);
        write_group(qbuf[12], qbuf[13], qbuf[14], qbuf[15], lut_out + (g + 3) * 16);
    }
    size_t sq = static_cast<size_t>(_mm512_reduce_add_epi32(v_sum));
    const float vmin_i = v_min * inv_delta;
    for (; i + 4 <= d; i += 4) {
        uint8_t qv[4];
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
        uint32_t* __restrict ref_out) {
    constexpr size_t kBlk = 64;
    const __m512 vc1 = _mm512_set1_ps(c1);
    const __m512 vc2 = _mm512_set1_ps(c2);
    const __m512 vc34 = _mm512_set1_ps(c34);
    const __m512 vqrl2 = _mm512_set1_ps(qr_l2);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 vgerr = _mm512_set1_ps(g_error);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vthr = _mm512_set1_ps(thresh);
    const __m512 vqrnip = _mm512_set1_ps(qr_norm_ip);
    const __m512 vnhalf = _mm512_set1_ps(-0.5f);

    size_t nref = 0;
    const size_t blk_bytes = m_nib * kBlk;
    for (size_t j0 = 0; j0 < list_size; j0 += kBlk) {
        const uint8_t* bp = nib_pack + (j0 / kBlk) * blk_bytes;
        __m512i acc_lo = _mm512_setzero_si512();
        __m512i acc_hi = _mm512_setzero_si512();

        size_t g = 0;
        for (; g + 4 <= m_nib; g += 4) {
            const __m512i l0 = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 0) * 16)));
            const __m512i l1 = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 1) * 16)));
            const __m512i l2 = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 2) * 16)));
            const __m512i l3 = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                            lut + (g + 3) * 16)));
            const __m512i s0 = _mm512_shuffle_epi8(
                    l0,
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(
                            bp + (g + 0) * kBlk)));
            const __m512i s1 = _mm512_shuffle_epi8(
                    l1,
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(
                            bp + (g + 1) * kBlk)));
            const __m512i s2 = _mm512_shuffle_epi8(
                    l2,
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(
                            bp + (g + 2) * kBlk)));
            const __m512i s3 = _mm512_shuffle_epi8(
                    l3,
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(
                            bp + (g + 3) * kBlk)));
            const __m512i s8 = _mm512_add_epi8(
                    _mm512_add_epi8(s0, s1), _mm512_add_epi8(s2, s3));
            acc_lo = _mm512_add_epi16(
                    acc_lo,
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(s8)));
            acc_hi = _mm512_add_epi16(
                    acc_hi,
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(s8, 1)));
        }
        if (g < m_nib) {
            __m512i s8 = _mm512_setzero_si512();
            for (; g < m_nib; ++g) {
                const __m512i lg = _mm512_broadcast_i32x4(
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(lut + g * 16)));
                const __m512i sg = _mm512_shuffle_epi8(
                        lg,
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(
                                bp + g * kBlk)));
                s8 = _mm512_add_epi8(s8, sg);
            }
            acc_lo = _mm512_add_epi16(
                    acc_lo,
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(s8)));
            acc_hi = _mm512_add_epi16(
                    acc_hi,
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(s8, 1)));
        }

        const __m256i u16_parts[4] = {
                _mm512_castsi512_si256(acc_lo),
                _mm512_extracti64x4_epi64(acc_lo, 1),
                _mm512_castsi512_si256(acc_hi),
                _mm512_extracti64x4_epi64(acc_hi, 1)};
        const size_t valid_blk = std::min<size_t>(kBlk, list_size - j0);
        for (size_t c = 0; c < 4; ++c) {
            const size_t base = j0 + c * 16;
            if (base >= list_size) {
                break;
            }
            const __m512 vdot =
                    _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(u16_parts[c]));
            const __m512 vpop = _mm512_loadu_ps(pop + base);
            const __m512 fl2 = _mm512_loadu_ps(fac0 + base);
            const __m512 fdp = _mm512_loadu_ps(fac1 + base);
            const __m512 ferr = _mm512_loadu_ps(fac2 + base);
            const __m512 fdot = _mm512_sub_ps(
                    _mm512_fmadd_ps(vc1, vdot, _mm512_mul_ps(vc2, vpop)), vc34);
            const __m512 pre = _mm512_fmadd_ps(
                    _mm512_mul_ps(vneg2, fdp), fdot, _mm512_add_ps(fl2, vqrl2));
            uint32_t m;
            if (is_l2) {
                const __m512 est = _mm512_max_ps(vzero, pre);
                const __m512 lb =
                        _mm512_max_ps(vzero, _mm512_fnmadd_ps(ferr, vgerr, est));
                m = static_cast<uint32_t>(
                        _mm512_cmp_ps_mask(lb, vthr, _CMP_LT_OQ));
            } else {
                const __m512 est =
                        _mm512_mul_ps(vnhalf, _mm512_sub_ps(pre, vqrnip));
                const __m512 ub = _mm512_fmadd_ps(ferr, vgerr, est);
                m = static_cast<uint32_t>(
                        _mm512_cmp_ps_mask(ub, vthr, _CMP_GT_OQ));
            }
            const size_t rem = std::min<size_t>(16, valid_blk - c * 16);
            if (rem < 16) {
                m &= (uint32_t(1) << rem) - 1u;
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
        size_t nref_out[4]) {
    constexpr size_t kBlk = 64;
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vnhalf = _mm512_set1_ps(-0.5f);
    __m512 vc1[4], vc2[4], vc34[4], vqrl2[4], vgerr[4], vthr[4], vqrnip[4];
    for (int u = 0; u < 4; ++u) {
        vc1[u] = _mm512_set1_ps(c1[u]);
        vc2[u] = _mm512_set1_ps(c2[u]);
        vc34[u] = _mm512_set1_ps(c34[u]);
        vqrl2[u] = _mm512_set1_ps(qr_l2[u]);
        vgerr[u] = _mm512_set1_ps(g_error[u]);
        vthr[u] = _mm512_set1_ps(thresh[u]);
        vqrnip[u] = _mm512_set1_ps(qr_norm_ip[u]);
        nref_out[u] = 0;
    }

    const size_t blk_bytes = m_nib * kBlk;
    for (size_t j0 = 0; j0 < list_size; j0 += kBlk) {
        const uint8_t* bp = nib_pack + (j0 / kBlk) * blk_bytes;
        __m512i acc_lo[4] = {
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512()};
        __m512i acc_hi[4] = {
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512()};

        size_t g = 0;
        for (; g + 4 <= m_nib; g += 4) {
            const __m512i n0 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(bp + (g + 0) * kBlk));
            const __m512i n1 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(bp + (g + 1) * kBlk));
            const __m512i n2 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(bp + (g + 2) * kBlk));
            const __m512i n3 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(bp + (g + 3) * kBlk));
            for (int u = 0; u < 4; ++u) {
                const uint8_t* lu = lut[u] + g * 16;
                const __m512i l0 = _mm512_broadcast_i32x4(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 0)));
                const __m512i l1 = _mm512_broadcast_i32x4(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 16)));
                const __m512i l2 = _mm512_broadcast_i32x4(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 32)));
                const __m512i l3 = _mm512_broadcast_i32x4(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(lu + 48)));
                const __m512i s8 = _mm512_add_epi8(
                        _mm512_add_epi8(
                                _mm512_shuffle_epi8(l0, n0),
                                _mm512_shuffle_epi8(l1, n1)),
                        _mm512_add_epi8(
                                _mm512_shuffle_epi8(l2, n2),
                                _mm512_shuffle_epi8(l3, n3)));
                acc_lo[u] = _mm512_add_epi16(
                        acc_lo[u],
                        _mm512_cvtepu8_epi16(_mm512_castsi512_si256(s8)));
                acc_hi[u] = _mm512_add_epi16(
                        acc_hi[u],
                        _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(s8, 1)));
            }
        }
        if (g < m_nib) {
            __m512i s8[4] = {
                    _mm512_setzero_si512(),
                    _mm512_setzero_si512(),
                    _mm512_setzero_si512(),
                    _mm512_setzero_si512()};
            for (; g < m_nib; ++g) {
                const __m512i ng = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(bp + g * kBlk));
                for (int u = 0; u < 4; ++u) {
                    const __m512i lg = _mm512_broadcast_i32x4(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                                    lut[u] + g * 16)));
                    s8[u] = _mm512_add_epi8(
                            s8[u], _mm512_shuffle_epi8(lg, ng));
                }
            }
            for (int u = 0; u < 4; ++u) {
                acc_lo[u] = _mm512_add_epi16(
                        acc_lo[u],
                        _mm512_cvtepu8_epi16(_mm512_castsi512_si256(s8[u])));
                acc_hi[u] = _mm512_add_epi16(
                        acc_hi[u],
                        _mm512_cvtepu8_epi16(
                                _mm512_extracti64x4_epi64(s8[u], 1)));
            }
        }

        const size_t valid_blk = std::min<size_t>(kBlk, list_size - j0);
        for (size_t c = 0; c < 4; ++c) {
            const size_t base = j0 + c * 16;
            if (base >= list_size) {
                break;
            }
            const __m512 vpop = _mm512_loadu_ps(pop + base);
            const __m512 fl2 = _mm512_loadu_ps(fac0 + base);
            const __m512 fdp = _mm512_loadu_ps(fac1 + base);
            const __m512 ferr = _mm512_loadu_ps(fac2 + base);
            const __m512 vneg2_fdp = _mm512_mul_ps(vneg2, fdp);
            const size_t rem = std::min<size_t>(16, valid_blk - c * 16);
            const uint32_t rem_mask =
                    (rem < 16) ? ((uint32_t(1) << rem) - 1u) : 0xffffu;
            for (int u = 0; u < 4; ++u) {
                const __m256i part = (c < 2)
                        ? ((c == 0) ? _mm512_castsi512_si256(acc_lo[u])
                                    : _mm512_extracti64x4_epi64(acc_lo[u], 1))
                        : ((c == 2) ? _mm512_castsi512_si256(acc_hi[u])
                                    : _mm512_extracti64x4_epi64(acc_hi[u], 1));
                const __m512 vdot =
                        _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(part));
                const __m512 fdot = _mm512_sub_ps(
                        _mm512_fmadd_ps(
                                vc1[u], vdot, _mm512_mul_ps(vc2[u], vpop)),
                        vc34[u]);
                const __m512 pre = _mm512_fmadd_ps(
                        vneg2_fdp, fdot, _mm512_add_ps(fl2, vqrl2[u]));
                uint32_t m;
                if (is_l2) {
                    const __m512 est = _mm512_max_ps(vzero, pre);
                    const __m512 lb = _mm512_max_ps(
                            vzero, _mm512_fnmadd_ps(ferr, vgerr[u], est));
                    m = static_cast<uint32_t>(
                            _mm512_cmp_ps_mask(lb, vthr[u], _CMP_LT_OQ));
                } else {
                    const __m512 est = _mm512_mul_ps(
                            vnhalf, _mm512_sub_ps(pre, vqrnip[u]));
                    const __m512 ub = _mm512_fmadd_ps(ferr, vgerr[u], est);
                    m = static_cast<uint32_t>(
                            _mm512_cmp_ps_mask(ub, vthr[u], _CMP_GT_OQ));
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

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
template <>
__attribute__((target("avx512vbmi,avx512vnni,avx512bw,avx512vl,avx512f"))) void
dot_3exbit_u8i8_vbmi_vnni_4<SIMDLevel::AVX512>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const int8_t* __restrict q_i8,
        size_t d,
        int32_t out[4]) {
    // Map 12 bytes (32 x 3-bit codes) -> 32 uint16 byte-pairs for vpsrlvw.
    alignas(64) static constexpr uint8_t kIdx64[64] = {
            0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3,
            3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 6, 5, 6,
            6, 7, 6, 7, 6, 7, 7, 8, 7, 8, 7, 8, 8, 9, 8, 9,
            9, 10, 9, 10, 9, 10, 10, 11, 10, 11, 10, 11, 11, 12, 11, 12};
    alignas(64) static constexpr uint16_t kShifts32[32] = {
            0, 3, 6, 1, 4, 7, 2, 5, 0, 3, 6, 1, 4, 7, 2, 5,
            0, 3, 6, 1, 4, 7, 2, 5, 0, 3, 6, 1, 4, 7, 2, 5};
    const __m512i idx64 =
            _mm512_load_si512(reinterpret_cast<const __m512i*>(kIdx64));
    const __m512i shifts32 =
            _mm512_load_si512(reinterpret_cast<const __m512i*>(kShifts32));
    const __m512i mask7 = _mm512_set1_epi16(7);
    const __m512i eight = _mm512_set1_epi8(8);

    const uint8_t* sptrs_loc[4] = {
            sign_ptrs[0], sign_ptrs[1], sign_ptrs[2], sign_ptrs[3]};
    const uint8_t* eptrs_loc[4] = {
            ex_ptrs[0], ex_ptrs[1], ex_ptrs[2], ex_ptrs[3]};
    __m512i accs[4] = {
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_setzero_si512()};

    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        const __m512i q64 =
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_i8 + i));
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        for (int u = 0; u < 4; ++u) {
            const uint8_t* ep = eptrs_loc[u] + eoff;
            const __m512i rlo = _mm512_castsi128_si512(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep)));
            const __m512i rhi = _mm512_castsi128_si512(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep + 12)));
            const __m256i ex_lo = _mm512_cvtepi16_epi8(_mm512_and_si512(
                    _mm512_srlv_epi16(
                            _mm512_permutexvar_epi8(idx64, rlo), shifts32),
                    mask7));
            const __m256i ex_hi = _mm512_cvtepi16_epi8(_mm512_and_si512(
                    _mm512_srlv_epi16(
                            _mm512_permutexvar_epi8(idx64, rhi), shifts32),
                    mask7));
            const __m512i ex64 =
                    _mm512_inserti64x4(_mm512_castsi256_si512(ex_lo), ex_hi, 1);
            uint64_t sb64;
            std::memcpy(&sb64, sptrs_loc[u] + boff, sizeof(sb64));
            const __m512i code64 = _mm512_or_si512(
                    ex64,
                    _mm512_maskz_mov_epi8(static_cast<__mmask64>(sb64), eight));
            accs[u] = _mm512_dpbusd_epi32(accs[u], code64, q64);
        }
    }

    if (i + 32 <= d) {
        const __m256i q32 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_i8 + i));
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        for (int u = 0; u < 4; ++u) {
            const uint8_t* ep = eptrs_loc[u] + eoff;
            const __m512i rlo = _mm512_castsi128_si512(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep)));
            const __m256i ex_lo = _mm512_cvtepi16_epi8(_mm512_and_si512(
                    _mm512_srlv_epi16(
                            _mm512_permutexvar_epi8(idx64, rlo), shifts32),
                    mask7));
            uint32_t sb32;
            std::memcpy(&sb32, sptrs_loc[u] + boff, sizeof(sb32));
            const __m256i code32 = _mm256_or_si256(
                    ex_lo,
                    _mm256_maskz_mov_epi8(
                            static_cast<__mmask32>(sb32),
                            _mm256_set1_epi8(8)));
            accs[u] = _mm512_add_epi32(
                    accs[u],
                    _mm512_castsi256_si512(_mm256_dpbusd_epi32(
                            _mm256_setzero_si256(), code32, q32)));
        }
        i += 32;
    }

    int32_t r0 = _mm512_reduce_add_epi32(accs[0]);
    int32_t r1 = _mm512_reduce_add_epi32(accs[1]);
    int32_t r2 = _mm512_reduce_add_epi32(accs[2]);
    int32_t r3 = _mm512_reduce_add_epi32(accs[3]);

    if (i < d) {
        int32_t* rs[4] = {&r0, &r1, &r2, &r3};
        for (int u = 0; u < 4; ++u) {
            for (size_t k = i; k < d; ++k) {
                const size_t bp = k * 3;
                const size_t bi = bp >> 3;
                const size_t bo = bp & 7;
                unsigned raw = ex_ptrs[u][bi];
                if (bo + 3 > 8) {
                    raw |= static_cast<unsigned>(ex_ptrs[u][bi + 1]) << 8;
                }
                const int ex_v = static_cast<int>((raw >> bo) & 7u);
                const int sb = (sign_ptrs[u][k >> 3] >> (k & 7)) & 1;
                *rs[u] += ((sb << 3) | ex_v) * static_cast<int>(q_i8[k]);
            }
        }
    }
    out[0] = r0;
    out[1] = r1;
    out[2] = r2;
    out[3] = r3;
}

template <>
__attribute__((target("avx512bw,avx512vl,avx512f"))) bool
quantize_rotated_q_i8<SIMDLevel::AVX512>(
        const float* __restrict rq,
        size_t d,
        float s2_err_scale,
        int8_t* __restrict qi8,
        float& scale_out,
        float& ip_err_out,
        float& bias_out) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    __m512 vmax = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m512 v = _mm512_loadu_ps(rq + i);
        vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(sign_mask, v));
    }
    if (i < d) {
        const __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
        const __m512 v = _mm512_maskz_loadu_ps(m, rq + i);
        vmax = _mm512_max_ps(vmax, _mm512_andnot_ps(sign_mask, v));
    }
    const float max_abs = _mm512_reduce_max_ps(vmax);
    if (!(max_abs > 0.0f && std::isfinite(max_abs))) {
        return false;
    }

    const float scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
    const __m512 vscale = _mm512_set1_ps(scale);
    const __m512 vinv = _mm512_set1_ps(inv_scale);
    const __m512i vneg127 = _mm512_set1_epi32(-127);
    const __m512i vpos127 = _mm512_set1_epi32(127);
    __m512i vsum = _mm512_setzero_si512();
    __m512 verr2 = _mm512_setzero_ps();

    i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m512 v = _mm512_loadu_ps(rq + i);
        __m512i qv = _mm512_cvtps_epi32(_mm512_mul_ps(v, vinv));
        qv = _mm512_max_epi32(vneg127, _mm512_min_epi32(vpos127, qv));
        vsum = _mm512_add_epi32(vsum, qv);
        const __m512 df = _mm512_fnmadd_ps(vscale, _mm512_cvtepi32_ps(qv), v);
        verr2 = _mm512_fmadd_ps(df, df, verr2);
        const __m128i packed = _mm512_cvtsepi32_epi8(qv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(qi8 + i), packed);
    }
    if (i < d) {
        const size_t rem = d - i;
        const __mmask16 m = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512 v = _mm512_maskz_loadu_ps(m, rq + i);
        __m512i qv = _mm512_cvtps_epi32(_mm512_mul_ps(v, vinv));
        qv = _mm512_max_epi32(vneg127, _mm512_min_epi32(vpos127, qv));
        qv = _mm512_maskz_mov_epi32(m, qv);
        vsum = _mm512_add_epi32(vsum, qv);
        const __m512 df = _mm512_maskz_fnmadd_ps(
                m, vscale, _mm512_cvtepi32_ps(qv), v);
        verr2 = _mm512_fmadd_ps(df, df, verr2);
        alignas(16) int8_t tmp[16];
        _mm_store_si128(
                reinterpret_cast<__m128i*>(tmp), _mm512_cvtsepi32_epi8(qv));
        for (size_t u = 0; u < rem; ++u) {
            qi8[i + u] = tmp[u];
        }
    }

    const int32_t sum_qi = _mm512_reduce_add_epi32(vsum);
    const float err2 = _mm512_reduce_add_ps(verr2);
    scale_out = scale;
    ip_err_out = std::sqrt(std::max(0.0f, err2)) * s2_err_scale;
    bias_out = -7.5f * static_cast<float>(sum_qi);
    return true;
}

namespace {

__attribute__((target("avx512vbmi,avx512bw,avx512vl,avx512f"))) void
unpack_4bit_code_u8_vbmi(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        size_t d,
        uint8_t* __restrict out_u8) {
    alignas(64) static constexpr uint8_t kIdx64[64] = {
            0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3,
            3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 6, 5, 6,
            6, 7, 6, 7, 6, 7, 7, 8, 7, 8, 7, 8, 8, 9, 8, 9,
            9, 10, 9, 10, 9, 10, 10, 11, 10, 11, 10, 11, 11, 12, 11, 12};
    alignas(64) static constexpr uint16_t kShifts32[32] = {
            0, 3, 6, 1, 4, 7, 2, 5, 0, 3, 6, 1, 4, 7, 2, 5,
            0, 3, 6, 1, 4, 7, 2, 5, 0, 3, 6, 1, 4, 7, 2, 5};
    const __m512i idx64 =
            _mm512_load_si512(reinterpret_cast<const __m512i*>(kIdx64));
    const __m512i shifts32 =
            _mm512_load_si512(reinterpret_cast<const __m512i*>(kShifts32));
    const __m512i mask7 = _mm512_set1_epi16(7);
    const __m512i eight = _mm512_set1_epi8(8);

    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        const uint8_t* ep = ex_code + eoff;
        const __m512i rlo = _mm512_castsi128_si512(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep)));
        const __m512i rhi = _mm512_castsi128_si512(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep + 12)));
        const __m256i ex_lo = _mm512_cvtepi16_epi8(_mm512_and_si512(
                _mm512_srlv_epi16(
                        _mm512_permutexvar_epi8(idx64, rlo), shifts32),
                mask7));
        const __m256i ex_hi = _mm512_cvtepi16_epi8(_mm512_and_si512(
                _mm512_srlv_epi16(
                        _mm512_permutexvar_epi8(idx64, rhi), shifts32),
                mask7));
        const __m512i ex64 =
                _mm512_inserti64x4(_mm512_castsi256_si512(ex_lo), ex_hi, 1);
        uint64_t sb64;
        std::memcpy(&sb64, sign_bits + boff, sizeof(sb64));
        const __m512i code64 = _mm512_or_si512(
                ex64,
                _mm512_maskz_mov_epi8(static_cast<__mmask64>(sb64), eight));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(out_u8 + i), code64);
    }
    if (i + 32 <= d) {
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        const uint8_t* ep = ex_code + eoff;
        const __m512i rlo = _mm512_castsi128_si512(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep)));
        const __m256i ex_lo = _mm512_cvtepi16_epi8(_mm512_and_si512(
                _mm512_srlv_epi16(
                        _mm512_permutexvar_epi8(idx64, rlo), shifts32),
                mask7));
        uint32_t sb32;
        std::memcpy(&sb32, sign_bits + boff, sizeof(sb32));
        const __m256i code32 = _mm256_or_si256(
                ex_lo,
                _mm256_maskz_mov_epi8(
                        static_cast<__mmask32>(sb32), _mm256_set1_epi8(8)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_u8 + i), code32);
        i += 32;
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

__attribute__((target("avx512vnni,avx512bw,avx512vl,avx512f"))) void
dot_u8_i8_unpacked_4_vnni(
        const uint8_t* const* u8_ptrs,
        const int8_t* __restrict q_i8,
        size_t d_pad,
        int32_t out[4]) {
    const uint8_t* p0 = u8_ptrs[0];
    const uint8_t* p1 = u8_ptrs[1];
    const uint8_t* p2 = u8_ptrs[2];
    const uint8_t* p3 = u8_ptrs[3];
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    for (size_t i = 0; i < d_pad; i += 64) {
        const __m512i q =
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_i8 + i));
        a0 = _mm512_dpbusd_epi32(
                a0,
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + i)),
                q);
        a1 = _mm512_dpbusd_epi32(
                a1,
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + i)),
                q);
        a2 = _mm512_dpbusd_epi32(
                a2,
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p2 + i)),
                q);
        a3 = _mm512_dpbusd_epi32(
                a3,
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p3 + i)),
                q);
    }
    out[0] = _mm512_reduce_add_epi32(a0);
    out[1] = _mm512_reduce_add_epi32(a1);
    out[2] = _mm512_reduce_add_epi32(a2);
    out[3] = _mm512_reduce_add_epi32(a3);
}

} // namespace

template <>
void unpack_4bit_code_u8<SIMDLevel::AVX512>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        size_t d,
        uint8_t* __restrict out_u8) {
    if (x86_isa_caps::has_avx512_vbmi() && d >= 32) {
        unpack_4bit_code_u8_vbmi(sign_bits, ex_code, d, out_u8);
        return;
    }
    const __m512i shifts = _mm512_setr_epi32(
            0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21);
    const __m512i mask7 = _mm512_set1_epi32(7);
    const __m512i eight = _mm512_set1_epi32(8);
    auto load_u32 = [](const uint8_t* p) -> int {
        uint32_t v;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int>(v);
    };
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        const uint8_t* p = ex_code + eoff;
        const __m256i vlo = _mm256_set1_epi32(load_u32(p));
        const __m256i vhi = _mm256_set1_epi32(load_u32(p + 3));
        const __m512i raw =
                _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
        const __m512i ex =
                _mm512_and_si512(_mm512_srlv_epi32(raw, shifts), mask7);
        uint16_t sb16;
        std::memcpy(&sb16, sign_bits + boff, sizeof(sb16));
        const __m512i code = _mm512_mask_or_epi32(
                ex, static_cast<__mmask16>(sb16), ex, eight);
        _mm_storeu_si128(
                reinterpret_cast<__m128i*>(out_u8 + i),
                _mm512_cvtusepi32_epi8(code));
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
void dot_u8_i8_unpacked_4<SIMDLevel::AVX512>(
        const uint8_t* const* u8_ptrs,
        const int8_t* __restrict q_i8,
        size_t d_pad,
        int32_t out[4]) {
    if (x86_isa_caps::has_avx512_vnni()) {
        dot_u8_i8_unpacked_4_vnni(u8_ptrs, q_i8, d_pad, out);
        return;
    }
    const __m512i ones = _mm512_set1_epi16(1);
    const uint8_t* p0 = u8_ptrs[0];
    const uint8_t* p1 = u8_ptrs[1];
    const uint8_t* p2 = u8_ptrs[2];
    const uint8_t* p3 = u8_ptrs[3];
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    for (size_t i = 0; i < d_pad; i += 64) {
        const __m512i q =
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_i8 + i));
        a0 = _mm512_add_epi32(
                a0,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_loadu_si512(
                                        reinterpret_cast<const __m512i*>(
                                                p0 + i)),
                                q),
                        ones));
        a1 = _mm512_add_epi32(
                a1,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_loadu_si512(
                                        reinterpret_cast<const __m512i*>(
                                                p1 + i)),
                                q),
                        ones));
        a2 = _mm512_add_epi32(
                a2,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_loadu_si512(
                                        reinterpret_cast<const __m512i*>(
                                                p2 + i)),
                                q),
                        ones));
        a3 = _mm512_add_epi32(
                a3,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_loadu_si512(
                                        reinterpret_cast<const __m512i*>(
                                                p3 + i)),
                                q),
                        ones));
    }
    out[0] = _mm512_reduce_add_epi32(a0);
    out[1] = _mm512_reduce_add_epi32(a1);
    out[2] = _mm512_reduce_add_epi32(a2);
    out[3] = _mm512_reduce_add_epi32(a3);
}

template <>
void compute_ip_u8_batch_4<SIMDLevel::AVX512>(
        const uint8_t* const* u8_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float out[4]) {
    const uint8_t* p0 = u8_ptrs[0];
    const uint8_t* p1 = u8_ptrs[1];
    const uint8_t* p2 = u8_ptrs[2];
    const uint8_t* p3 = u8_ptrs[3];
    __m512 qsum = _mm512_setzero_ps();
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m512 q = _mm512_loadu_ps(rotated_q + i);
        qsum = _mm512_add_ps(qsum, q);
        a0 = _mm512_fmadd_ps(
                q,
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(p0 + i)))),
                a0);
        a1 = _mm512_fmadd_ps(
                q,
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(p1 + i)))),
                a1);
        a2 = _mm512_fmadd_ps(
                q,
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(p2 + i)))),
                a2);
        a3 = _mm512_fmadd_ps(
                q,
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i*>(p3 + i)))),
                a3);
    }
    float sq = _mm512_reduce_add_ps(qsum);
    float r0 = _mm512_reduce_add_ps(a0);
    float r1 = _mm512_reduce_add_ps(a1);
    float r2 = _mm512_reduce_add_ps(a2);
    float r3 = _mm512_reduce_add_ps(a3);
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
#endif

} // namespace faiss::rabitq::multibit
