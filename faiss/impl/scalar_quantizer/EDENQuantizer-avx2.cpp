/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/EDENQuantizer.h>
#include <faiss/impl/simdlib/simdlib_avx2.h>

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

} // namespace eden_distance

} // namespace faiss
