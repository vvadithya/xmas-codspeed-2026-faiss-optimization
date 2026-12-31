/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/EDENQuantizer.h>
#include <faiss/impl/simdlib/simdlib_avx2.h>
#include <faiss/impl/simdlib/simdlib_avx512.h>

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
