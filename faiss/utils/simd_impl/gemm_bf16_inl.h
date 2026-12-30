/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/simd_impl/x86_isa_caps.h>

namespace faiss {

namespace gemm_bf16_detail {

// Shared 8x8 transpose of 32-bit words (used for BF16 K2-pairs and INT8 K4-quads).
FAISS_ALWAYS_INLINE void transpose_8x8_u32_strided(
        const uint32_t* __restrict src,
        size_t src_stride_u32,
        size_t k0,
        uint32_t* __restrict dst,
        size_t dst_stride_u32,
        size_t col_off) {
    __m256 r0 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 0 * src_stride_u32 + k0));
    __m256 r1 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 1 * src_stride_u32 + k0));
    __m256 r2 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 2 * src_stride_u32 + k0));
    __m256 r3 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 3 * src_stride_u32 + k0));
    __m256 r4 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 4 * src_stride_u32 + k0));
    __m256 r5 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 5 * src_stride_u32 + k0));
    __m256 r6 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 6 * src_stride_u32 + k0));
    __m256 r7 = _mm256_loadu_ps(
            reinterpret_cast<const float*>(src + 7 * src_stride_u32 + k0));

    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 0 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 1 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 2 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 3 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 4 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 5 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 6 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(
            reinterpret_cast<float*>(dst + 7 * dst_stride_u32 + col_off),
            _mm256_permute2f128_ps(s3, s7, 0x31));
}

struct LbCand {
    float lb;
    uint32_t j;
};

FAISS_ALWAYS_INLINE void maxheap_replace_top_val(
        size_t k,
        float* __restrict hd,
        float val) {
    size_t i = 0;
    for (;;) {
        const size_t l = 2 * i + 1;
        if (l >= k) {
            break;
        }
        const size_t r = l + 1;
        const size_t child = (r < k && hd[r] > hd[l]) ? r : l;
        if (!(hd[child] > val)) {
            break;
        }
        hd[i] = hd[child];
        i = child;
    }
    hd[i] = val;
}

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))

// Convert a single FP32 vector of length d into K2 = (d + 1) / 2 uint32_t pairs
// of BF16 values (zero-padding an odd tail element), simultaneously returning
// exact FP32 ||v||^2.
__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static float
convert_vec_f32_to_bf16_norm2(
        const float* __restrict src,
        size_t d,
        uint32_t* __restrict dst_u32) {
    __m512 n0 = _mm512_setzero_ps();
    __m512 n1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m512 v1 = _mm512_loadu_ps(src + i + 16);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        n1 = _mm512_fmadd_ps(v1, v1, n1);
        // Note: _mm512_cvtne2ps_pbh(hi, lo) puts lo in low 16 lanes, hi in high 16.
        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512(
                reinterpret_cast<__m512i*>(dst_u32 + (i >> 1)),
                reinterpret_cast<__m512i>(bh));
    }
    if (i + 16 <= d) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        __m256bh bh = _mm512_cvtneps_pbh(v0);
        _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst_u32 + (i >> 1)),
                reinterpret_cast<__m256i>(bh));
        i += 16;
    }
    if (i < d) {
        const size_t rem = d - i;
        __mmask16 m = static_cast<__mmask16>((1u << rem) - 1u);
        __m512 v0 = _mm512_maskz_loadu_ps(m, src + i);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        __m256bh bh = _mm512_cvtneps_pbh(v0);
        alignas(32) uint32_t tmp[8];
        _mm256_store_si256(
                reinterpret_cast<__m256i*>(tmp), reinterpret_cast<__m256i>(bh));
        const size_t rem_u32 = (rem + 1) >> 1;
        std::memcpy(dst_u32 + (i >> 1), tmp, rem_u32 * sizeof(uint32_t));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(n0, n1));
}

// Convert a single FP32 vector of length d into K2 = (d + 1) / 2 uint32_t pairs
// of BF16 values (zero-padding an odd tail element), simultaneously returning
// exact FP32 ||v||^2 and exact L2 rounding error ||v - bf16(v)||_2.
__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static float
convert_vec_f32_to_bf16_norm2_err(
        const float* __restrict src,
        size_t d,
        uint32_t* __restrict dst_u32,
        float& err_out) {
    __m512 n0 = _mm512_setzero_ps();
    __m512 n1 = _mm512_setzero_ps();
    __m512 e0 = _mm512_setzero_ps();
    __m512 e1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        const __m512 v0 = _mm512_loadu_ps(src + i);
        const __m512 v1 = _mm512_loadu_ps(src + i + 16);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        n1 = _mm512_fmadd_ps(v1, v1, n1);
        const __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        const __m512i bhi = reinterpret_cast<__m512i>(bh);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_u32 + (i >> 1)), bhi);
        const __m512 r0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm512_castsi512_si256(bhi)), 16));
        const __m512 r1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(bhi, 1)), 16));
        const __m512 d0 = _mm512_sub_ps(v0, r0);
        const __m512 d1 = _mm512_sub_ps(v1, r1);
        e0 = _mm512_fmadd_ps(d0, d0, e0);
        e1 = _mm512_fmadd_ps(d1, d1, e1);
    }
    if (i + 16 <= d) {
        const __m512 v0 = _mm512_loadu_ps(src + i);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        const __m256bh bh = _mm512_cvtneps_pbh(v0);
        const __m256i bhi = reinterpret_cast<__m256i>(bh);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_u32 + (i >> 1)), bhi);
        const __m512 r0 = _mm512_castsi512_ps(
                _mm512_slli_epi32(_mm512_cvtepu16_epi32(bhi), 16));
        const __m512 d0 = _mm512_sub_ps(v0, r0);
        e0 = _mm512_fmadd_ps(d0, d0, e0);
        i += 16;
    }
    if (i < d) {
        const size_t rem = d - i;
        const __mmask16 m = static_cast<__mmask16>((1u << rem) - 1u);
        const __m512 v0 = _mm512_maskz_loadu_ps(m, src + i);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        const __m256bh bh = _mm512_cvtneps_pbh(v0);
        const __m256i bhi = reinterpret_cast<__m256i>(bh);
        alignas(32) uint32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), bhi);
        const size_t rem_u32 = (rem + 1) >> 1;
        std::memcpy(dst_u32 + (i >> 1), tmp, rem_u32 * sizeof(uint32_t));
        const __m512 r0 = _mm512_castsi512_ps(
                _mm512_slli_epi32(_mm512_cvtepu16_epi32(bhi), 16));
        const __m512 d0 = _mm512_sub_ps(v0, r0);
        e0 = _mm512_fmadd_ps(d0, d0, e0);
    }
    const float n2 = _mm512_reduce_add_ps(_mm512_add_ps(n0, n1));
    const float err2 = _mm512_reduce_add_ps(_mm512_add_ps(e0, e1));
    err_out = (std::isfinite(n2) && std::isfinite(err2))
            ? std::sqrt(std::max(0.0f, err2))
            : std::numeric_limits<float>::infinity();
    return n2;
}

// Pack nr <= 32 FP32 DB vectors (length d) into K2-interleaved BF16 panel
// b_pack[k2][32] (uint32_t), computing exact FP32 y_norms^2, ||y||_2, and
// ||y - bf16(y)||_2 in the same register pass.
__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
pack_b_panel_bf16_32_err(
        const float* __restrict y,
        size_t d,
        size_t nr,
        uint32_t* __restrict b_pack,
        float* __restrict yn2_out,
        float* __restrict ynorm_out,
        float* __restrict yerr_out,
        uint32_t* __restrict tmp_rows /* 32 * k2 scratch */) {
    const size_t k2 = (d + 1) >> 1;
    for (size_t r = 0; r < nr; ++r) {
        float err = 0.0f;
        float n2 = convert_vec_f32_to_bf16_norm2_err(
                y + r * d, d, tmp_rows + r * k2, err);
        yn2_out[r] = n2;
        ynorm_out[r] = std::sqrt(std::max(0.0f, n2));
        yerr_out[r] = err;
    }
    for (size_t r = nr; r < 32; ++r) {
        std::memset(tmp_rows + r * k2, 0, k2 * sizeof(uint32_t));
    }

    size_t k = 0;
    for (; k + 8 <= k2; k += 8) {
        for (size_t r = 0; r < 32; r += 8) {
            transpose_8x8_u32_strided(
                    tmp_rows + r * k2, k2, k, b_pack + k * 32, 32, r);
        }
    }
    for (; k < k2; ++k) {
        uint32_t* dst = b_pack + k * 32;
        for (size_t r = 0; r < 32; ++r) {
            dst[r] = tmp_rows[r * k2 + k];
        }
    }
}

// Pack nr <= 32 FP32 DB vectors (length d) into K2-interleaved BF16 panel
// b_pack[k2][32] (uint32_t), computing exact FP32 y_norms[0..nr-1] if requested.
__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
pack_b_panel_bf16_32(
        const float* __restrict y,
        size_t d,
        size_t nr,
        uint32_t* __restrict b_pack,
        float* __restrict yn_out,
        uint32_t* __restrict tmp_rows /* 32 * k2 scratch */) {
    const size_t k2 = (d + 1) >> 1;
    for (size_t r = 0; r < nr; ++r) {
        float n2 = convert_vec_f32_to_bf16_norm2(
                y + r * d, d, tmp_rows + r * k2);
        if (yn_out) {
            yn_out[r] = n2;
        }
    }
    for (size_t r = nr; r < 32; ++r) {
        std::memset(tmp_rows + r * k2, 0, k2 * sizeof(uint32_t));
    }

    size_t k = 0;
    for (; k + 8 <= k2; k += 8) {
        for (size_t r = 0; r < 32; r += 8) {
            transpose_8x8_u32_strided(
                    tmp_rows + r * k2, k2, k, b_pack + k * 32, 32, r);
        }
    }
    for (; k < k2; ++k) {
        uint32_t* dst = b_pack + k * 32;
        for (size_t r = 0; r < 32; ++r) {
            dst[r] = tmp_rows[r * k2 + k];
        }
    }
}

// 12 queries x 32 K2-packed BF16 DB vectors = 24 ZMM vdpbf16ps accumulators!
// Zero spills, zero horizontal reductions, 128 FLOP/cycle peak on Zen 5.
__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
micro_12x32_bf16_avx512(
        const uint32_t* const qs[12],
        const uint32_t* __restrict b_pack,
        size_t k2,
        float out[12][32]) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
    __m512 c80 = _mm512_setzero_ps(), c81 = _mm512_setzero_ps();
    __m512 c90 = _mm512_setzero_ps(), c91 = _mm512_setzero_ps();
    __m512 cA0 = _mm512_setzero_ps(), cA1 = _mm512_setzero_ps();
    __m512 cB0 = _mm512_setzero_ps(), cB1 = _mm512_setzero_ps();

    const uint32_t* q0 = qs[0];
    const uint32_t* q1 = qs[1];
    const uint32_t* q2 = qs[2];
    const uint32_t* q3 = qs[3];
    const uint32_t* q4 = qs[4];
    const uint32_t* q5 = qs[5];
    const uint32_t* q6 = qs[6];
    const uint32_t* q7 = qs[7];
    const uint32_t* q8 = qs[8];
    const uint32_t* q9 = qs[9];
    const uint32_t* qA = qs[10];
    const uint32_t* qB = qs[11];

    for (size_t k = 0; k < k2; ++k) {
        const uint32_t* bp = b_pack + k * 32;
        const __m512bh b0 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 0)));
        const __m512bh b1 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 16)));

        __m512bh a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q0[k]));
        c00 = _mm512_dpbf16_ps(c00, a, b0); c01 = _mm512_dpbf16_ps(c01, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q1[k]));
        c10 = _mm512_dpbf16_ps(c10, a, b0); c11 = _mm512_dpbf16_ps(c11, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q2[k]));
        c20 = _mm512_dpbf16_ps(c20, a, b0); c21 = _mm512_dpbf16_ps(c21, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q3[k]));
        c30 = _mm512_dpbf16_ps(c30, a, b0); c31 = _mm512_dpbf16_ps(c31, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q4[k]));
        c40 = _mm512_dpbf16_ps(c40, a, b0); c41 = _mm512_dpbf16_ps(c41, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q5[k]));
        c50 = _mm512_dpbf16_ps(c50, a, b0); c51 = _mm512_dpbf16_ps(c51, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q6[k]));
        c60 = _mm512_dpbf16_ps(c60, a, b0); c61 = _mm512_dpbf16_ps(c61, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q7[k]));
        c70 = _mm512_dpbf16_ps(c70, a, b0); c71 = _mm512_dpbf16_ps(c71, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q8[k]));
        c80 = _mm512_dpbf16_ps(c80, a, b0); c81 = _mm512_dpbf16_ps(c81, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q9[k]));
        c90 = _mm512_dpbf16_ps(c90, a, b0); c91 = _mm512_dpbf16_ps(c91, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(qA[k]));
        cA0 = _mm512_dpbf16_ps(cA0, a, b0); cA1 = _mm512_dpbf16_ps(cA1, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(qB[k]));
        cB0 = _mm512_dpbf16_ps(cB0, a, b0); cB1 = _mm512_dpbf16_ps(cB1, a, b1);
    }

    _mm512_store_ps(out[0] + 0, c00);  _mm512_store_ps(out[0] + 16, c01);
    _mm512_store_ps(out[1] + 0, c10);  _mm512_store_ps(out[1] + 16, c11);
    _mm512_store_ps(out[2] + 0, c20);  _mm512_store_ps(out[2] + 16, c21);
    _mm512_store_ps(out[3] + 0, c30);  _mm512_store_ps(out[3] + 16, c31);
    _mm512_store_ps(out[4] + 0, c40);  _mm512_store_ps(out[4] + 16, c41);
    _mm512_store_ps(out[5] + 0, c50);  _mm512_store_ps(out[5] + 16, c51);
    _mm512_store_ps(out[6] + 0, c60);  _mm512_store_ps(out[6] + 16, c61);
    _mm512_store_ps(out[7] + 0, c70);  _mm512_store_ps(out[7] + 16, c71);
    _mm512_store_ps(out[8] + 0, c80);  _mm512_store_ps(out[8] + 16, c81);
    _mm512_store_ps(out[9] + 0, c90);  _mm512_store_ps(out[9] + 16, c91);
    _mm512_store_ps(out[10] + 0, cA0); _mm512_store_ps(out[10] + 16, cA1);
    _mm512_store_ps(out[11] + 0, cB0); _mm512_store_ps(out[11] + 16, cB1);
}

__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
micro_4x32_bf16_avx512(
        const uint32_t* const qs[4],
        const uint32_t* __restrict b_pack,
        size_t k2,
        float out[4][32]) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();

    const uint32_t* q0 = qs[0];
    const uint32_t* q1 = qs[1];
    const uint32_t* q2 = qs[2];
    const uint32_t* q3 = qs[3];

    size_t k = 0;
    for (; k + 2 <= k2; k += 2) {
        const uint32_t* bp0 = b_pack + k * 32;
        const __m512bh b00 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp0 + 0)));
        const __m512bh b01 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp0 + 16)));
        __m512bh a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q0[k]));
        c00 = _mm512_dpbf16_ps(c00, a, b00); c01 = _mm512_dpbf16_ps(c01, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q1[k]));
        c10 = _mm512_dpbf16_ps(c10, a, b00); c11 = _mm512_dpbf16_ps(c11, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q2[k]));
        c20 = _mm512_dpbf16_ps(c20, a, b00); c21 = _mm512_dpbf16_ps(c21, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q3[k]));
        c30 = _mm512_dpbf16_ps(c30, a, b00); c31 = _mm512_dpbf16_ps(c31, a, b01);

        const uint32_t* bp1 = bp0 + 32;
        const __m512bh b10 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp1 + 0)));
        const __m512bh b11 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp1 + 16)));
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q0[k + 1]));
        c00 = _mm512_dpbf16_ps(c00, a, b10); c01 = _mm512_dpbf16_ps(c01, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q1[k + 1]));
        c10 = _mm512_dpbf16_ps(c10, a, b10); c11 = _mm512_dpbf16_ps(c11, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q2[k + 1]));
        c20 = _mm512_dpbf16_ps(c20, a, b10); c21 = _mm512_dpbf16_ps(c21, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q3[k + 1]));
        c30 = _mm512_dpbf16_ps(c30, a, b10); c31 = _mm512_dpbf16_ps(c31, a, b11);
    }
    if (k < k2) {
        const uint32_t* bp = b_pack + k * 32;
        const __m512bh b0 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 0)));
        const __m512bh b1 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 16)));
        __m512bh a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q0[k]));
        c00 = _mm512_dpbf16_ps(c00, a, b0); c01 = _mm512_dpbf16_ps(c01, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q1[k]));
        c10 = _mm512_dpbf16_ps(c10, a, b0); c11 = _mm512_dpbf16_ps(c11, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q2[k]));
        c20 = _mm512_dpbf16_ps(c20, a, b0); c21 = _mm512_dpbf16_ps(c21, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q3[k]));
        c30 = _mm512_dpbf16_ps(c30, a, b0); c31 = _mm512_dpbf16_ps(c31, a, b1);
    }

    _mm512_store_ps(out[0] + 0, c00); _mm512_store_ps(out[0] + 16, c01);
    _mm512_store_ps(out[1] + 0, c10); _mm512_store_ps(out[1] + 16, c11);
    _mm512_store_ps(out[2] + 0, c20); _mm512_store_ps(out[2] + 16, c21);
    _mm512_store_ps(out[3] + 0, c30); _mm512_store_ps(out[3] + 16, c31);
}

__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
micro_8x32_bf16_avx512(
        const uint32_t* const qs[8],
        const uint32_t* __restrict b_pack,
        size_t k2,
        float out[8][32]) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

    const uint32_t* q0 = qs[0];
    const uint32_t* q1 = qs[1];
    const uint32_t* q2 = qs[2];
    const uint32_t* q3 = qs[3];
    const uint32_t* q4 = qs[4];
    const uint32_t* q5 = qs[5];
    const uint32_t* q6 = qs[6];
    const uint32_t* q7 = qs[7];

    size_t k = 0;
    for (; k + 2 <= k2; k += 2) {
        const uint32_t* bp0 = b_pack + k * 32;
        const __m512bh b00 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp0 + 0)));
        const __m512bh b01 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp0 + 16)));
        __m512bh a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q0[k]));
        c00 = _mm512_dpbf16_ps(c00, a, b00); c01 = _mm512_dpbf16_ps(c01, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q1[k]));
        c10 = _mm512_dpbf16_ps(c10, a, b00); c11 = _mm512_dpbf16_ps(c11, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q2[k]));
        c20 = _mm512_dpbf16_ps(c20, a, b00); c21 = _mm512_dpbf16_ps(c21, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q3[k]));
        c30 = _mm512_dpbf16_ps(c30, a, b00); c31 = _mm512_dpbf16_ps(c31, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q4[k]));
        c40 = _mm512_dpbf16_ps(c40, a, b00); c41 = _mm512_dpbf16_ps(c41, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q5[k]));
        c50 = _mm512_dpbf16_ps(c50, a, b00); c51 = _mm512_dpbf16_ps(c51, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q6[k]));
        c60 = _mm512_dpbf16_ps(c60, a, b00); c61 = _mm512_dpbf16_ps(c61, a, b01);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q7[k]));
        c70 = _mm512_dpbf16_ps(c70, a, b00); c71 = _mm512_dpbf16_ps(c71, a, b01);

        const uint32_t* bp1 = bp0 + 32;
        const __m512bh b10 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp1 + 0)));
        const __m512bh b11 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp1 + 16)));
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q0[k + 1]));
        c00 = _mm512_dpbf16_ps(c00, a, b10); c01 = _mm512_dpbf16_ps(c01, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q1[k + 1]));
        c10 = _mm512_dpbf16_ps(c10, a, b10); c11 = _mm512_dpbf16_ps(c11, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q2[k + 1]));
        c20 = _mm512_dpbf16_ps(c20, a, b10); c21 = _mm512_dpbf16_ps(c21, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q3[k + 1]));
        c30 = _mm512_dpbf16_ps(c30, a, b10); c31 = _mm512_dpbf16_ps(c31, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q4[k + 1]));
        c40 = _mm512_dpbf16_ps(c40, a, b10); c41 = _mm512_dpbf16_ps(c41, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q5[k + 1]));
        c50 = _mm512_dpbf16_ps(c50, a, b10); c51 = _mm512_dpbf16_ps(c51, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q6[k + 1]));
        c60 = _mm512_dpbf16_ps(c60, a, b10); c61 = _mm512_dpbf16_ps(c61, a, b11);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q7[k + 1]));
        c70 = _mm512_dpbf16_ps(c70, a, b10); c71 = _mm512_dpbf16_ps(c71, a, b11);
    }
    if (k < k2) {
        const uint32_t* bp = b_pack + k * 32;
        const __m512bh b0 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 0)));
        const __m512bh b1 = reinterpret_cast<__m512bh>(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 16)));
        __m512bh a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q0[k]));
        c00 = _mm512_dpbf16_ps(c00, a, b0); c01 = _mm512_dpbf16_ps(c01, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q1[k]));
        c10 = _mm512_dpbf16_ps(c10, a, b0); c11 = _mm512_dpbf16_ps(c11, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q2[k]));
        c20 = _mm512_dpbf16_ps(c20, a, b0); c21 = _mm512_dpbf16_ps(c21, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q3[k]));
        c30 = _mm512_dpbf16_ps(c30, a, b0); c31 = _mm512_dpbf16_ps(c31, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q4[k]));
        c40 = _mm512_dpbf16_ps(c40, a, b0); c41 = _mm512_dpbf16_ps(c41, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q5[k]));
        c50 = _mm512_dpbf16_ps(c50, a, b0); c51 = _mm512_dpbf16_ps(c51, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q6[k]));
        c60 = _mm512_dpbf16_ps(c60, a, b0); c61 = _mm512_dpbf16_ps(c61, a, b1);
        a = reinterpret_cast<__m512bh>(_mm512_set1_epi32(q7[k]));
        c70 = _mm512_dpbf16_ps(c70, a, b0); c71 = _mm512_dpbf16_ps(c71, a, b1);
    }

    _mm512_store_ps(out[0] + 0, c00); _mm512_store_ps(out[0] + 16, c01);
    _mm512_store_ps(out[1] + 0, c10); _mm512_store_ps(out[1] + 16, c11);
    _mm512_store_ps(out[2] + 0, c20); _mm512_store_ps(out[2] + 16, c21);
    _mm512_store_ps(out[3] + 0, c30); _mm512_store_ps(out[3] + 16, c31);
    _mm512_store_ps(out[4] + 0, c40); _mm512_store_ps(out[4] + 16, c41);
    _mm512_store_ps(out[5] + 0, c50); _mm512_store_ps(out[5] + 16, c51);
    _mm512_store_ps(out[6] + 0, c60); _mm512_store_ps(out[6] + 16, c61);
    _mm512_store_ps(out[7] + 0, c70); _mm512_store_ps(out[7] + 16, c71);
}

inline void micro_mx32_bf16_avx512(
        size_t m_cnt,
        const uint32_t* const qs[12],
        const uint32_t* __restrict b_pack,
        size_t k2,
        float out[12][32]) {
    if (m_cnt <= 4) {
        micro_4x32_bf16_avx512(qs, b_pack, k2, out);
    } else if (m_cnt <= 8) {
        micro_8x32_bf16_avx512(qs, b_pack, k2, out);
    } else {
        micro_12x32_bf16_avx512(qs, b_pack, k2, out);
    }
}

// Fast 4-way horizontal sum of 4 __m512 accumulators (avoids 4 separate reduces).
FAISS_ALWAYS_INLINE __m128 reduce_4x16_ps(
        __m512 a0,
        __m512 a1,
        __m512 a2,
        __m512 a3) {
    __m256 b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
    __m256 b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
    __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
    __m256 b3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));

    __m128 c0 = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1));
    __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps(b1, 1));
    __m128 c2 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
    __m128 c3 = _mm_add_ps(_mm256_castps256_ps128(b3), _mm256_extractf128_ps(b3, 1));

    __m128 t0 = _mm_unpacklo_ps(c0, c1);
    __m128 t1 = _mm_unpackhi_ps(c0, c1);
    __m128 t2 = _mm_unpacklo_ps(c2, c3);
    __m128 t3 = _mm_unpackhi_ps(c2, c3);
    __m128 s0 = _mm_add_ps(t0, t1);
    __m128 s1 = _mm_add_ps(t2, t3);
    __m128 lo = _mm_movelh_ps(s0, s1);
    __m128 hi = _mm_movehl_ps(s1, s0);
    return _mm_add_ps(lo, hi);
}

// Zero-pack direct-stream 8 queries x 3 DB vectors in AVX512_BF16!
// Streams y linearly from RAM/L3 ONCE, converts y to BF16 in registers via
// _mm512_cvtne2ps_pbh (zero memory writeback!), computes exact y_norm2 in the
// same pass, and executes 24 vdpbf16ps per 32 dims.
__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
direct_8x3_bf16_avx512(
        const uint32_t* const qs[8],
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        size_t d,
        bool compute_yn,
        float yn_out[3],
        float ip_out[8][3]) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps(), a42 = _mm512_setzero_ps();
    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps(), a52 = _mm512_setzero_ps();
    __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps(), a62 = _mm512_setzero_ps();
    __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps(), a72 = _mm512_setzero_ps();
    __m512 ny0 = _mm512_setzero_ps(), ny1 = _mm512_setzero_ps(), ny2 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        const size_t k2 = i >> 1;
        __m512 f0a = _mm512_loadu_ps(y0 + i);
        __m512 f0b = _mm512_loadu_ps(y0 + i + 16);
        __m512bh b0 = _mm512_cvtne2ps_pbh(f0b, f0a);

        __m512 f1a = _mm512_loadu_ps(y1 + i);
        __m512 f1b = _mm512_loadu_ps(y1 + i + 16);
        __m512bh b1 = _mm512_cvtne2ps_pbh(f1b, f1a);

        __m512 f2a = _mm512_loadu_ps(y2 + i);
        __m512 f2b = _mm512_loadu_ps(y2 + i + 16);
        __m512bh b2 = _mm512_cvtne2ps_pbh(f2b, f2a);

        if (compute_yn) {
            ny0 = _mm512_fmadd_ps(f0a, f0a, ny0);
            ny0 = _mm512_fmadd_ps(f0b, f0b, ny0);
            ny1 = _mm512_fmadd_ps(f1a, f1a, ny1);
            ny1 = _mm512_fmadd_ps(f1b, f1b, ny1);
            ny2 = _mm512_fmadd_ps(f2a, f2a, ny2);
            ny2 = _mm512_fmadd_ps(f2b, f2b, ny2);
        }

        __m512bh q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[0] + k2)));
        a00 = _mm512_dpbf16_ps(a00, q, b0);
        a01 = _mm512_dpbf16_ps(a01, q, b1);
        a02 = _mm512_dpbf16_ps(a02, q, b2);

        q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[1] + k2)));
        a10 = _mm512_dpbf16_ps(a10, q, b0);
        a11 = _mm512_dpbf16_ps(a11, q, b1);
        a12 = _mm512_dpbf16_ps(a12, q, b2);

        q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[2] + k2)));
        a20 = _mm512_dpbf16_ps(a20, q, b0);
        a21 = _mm512_dpbf16_ps(a21, q, b1);
        a22 = _mm512_dpbf16_ps(a22, q, b2);

        q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[3] + k2)));
        a30 = _mm512_dpbf16_ps(a30, q, b0);
        a31 = _mm512_dpbf16_ps(a31, q, b1);
        a32 = _mm512_dpbf16_ps(a32, q, b2);

        q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[4] + k2)));
        a40 = _mm512_dpbf16_ps(a40, q, b0);
        a41 = _mm512_dpbf16_ps(a41, q, b1);
        a42 = _mm512_dpbf16_ps(a42, q, b2);

        q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[5] + k2)));
        a50 = _mm512_dpbf16_ps(a50, q, b0);
        a51 = _mm512_dpbf16_ps(a51, q, b1);
        a52 = _mm512_dpbf16_ps(a52, q, b2);

        q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[6] + k2)));
        a60 = _mm512_dpbf16_ps(a60, q, b0);
        a61 = _mm512_dpbf16_ps(a61, q, b1);
        a62 = _mm512_dpbf16_ps(a62, q, b2);

        q = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[7] + k2)));
        a70 = _mm512_dpbf16_ps(a70, q, b0);
        a71 = _mm512_dpbf16_ps(a71, q, b1);
        a72 = _mm512_dpbf16_ps(a72, q, b2);
    }
    if (i < d) {
        const size_t rem = d - i;
        const size_t k2 = i >> 1;
        const __mmask16 m0 =
                (rem >= 16) ? __mmask16(0xffffu) : static_cast<__mmask16>((1u << rem) - 1u);
        const __mmask16 m1 =
                (rem > 16) ? static_cast<__mmask16>((1u << (rem - 16)) - 1u) : __mmask16(0);
        const size_t rem_u32 = (rem + 1) >> 1;
        const __mmask16 mq =
                (rem_u32 >= 16) ? __mmask16(0xffffu) : static_cast<__mmask16>((1u << rem_u32) - 1u);

        __m512 f0a = _mm512_maskz_loadu_ps(m0, y0 + i);
        __m512 f0b = _mm512_maskz_loadu_ps(m1, y0 + i + 16);
        __m512bh b0 = _mm512_cvtne2ps_pbh(f0b, f0a);

        __m512 f1a = _mm512_maskz_loadu_ps(m0, y1 + i);
        __m512 f1b = _mm512_maskz_loadu_ps(m1, y1 + i + 16);
        __m512bh b1 = _mm512_cvtne2ps_pbh(f1b, f1a);

        __m512 f2a = _mm512_maskz_loadu_ps(m0, y2 + i);
        __m512 f2b = _mm512_maskz_loadu_ps(m1, y2 + i + 16);
        __m512bh b2 = _mm512_cvtne2ps_pbh(f2b, f2a);

        if (compute_yn) {
            ny0 = _mm512_fmadd_ps(f0a, f0a, ny0);
            ny0 = _mm512_fmadd_ps(f0b, f0b, ny0);
            ny1 = _mm512_fmadd_ps(f1a, f1a, ny1);
            ny1 = _mm512_fmadd_ps(f1b, f1b, ny1);
            ny2 = _mm512_fmadd_ps(f2a, f2a, ny2);
            ny2 = _mm512_fmadd_ps(f2b, f2b, ny2);
        }

        __m512bh q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[0] + k2));
        a00 = _mm512_dpbf16_ps(a00, q, b0); a01 = _mm512_dpbf16_ps(a01, q, b1); a02 = _mm512_dpbf16_ps(a02, q, b2);
        q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[1] + k2));
        a10 = _mm512_dpbf16_ps(a10, q, b0); a11 = _mm512_dpbf16_ps(a11, q, b1); a12 = _mm512_dpbf16_ps(a12, q, b2);
        q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[2] + k2));
        a20 = _mm512_dpbf16_ps(a20, q, b0); a21 = _mm512_dpbf16_ps(a21, q, b1); a22 = _mm512_dpbf16_ps(a22, q, b2);
        q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[3] + k2));
        a30 = _mm512_dpbf16_ps(a30, q, b0); a31 = _mm512_dpbf16_ps(a31, q, b1); a32 = _mm512_dpbf16_ps(a32, q, b2);
        q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[4] + k2));
        a40 = _mm512_dpbf16_ps(a40, q, b0); a41 = _mm512_dpbf16_ps(a41, q, b1); a42 = _mm512_dpbf16_ps(a42, q, b2);
        q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[5] + k2));
        a50 = _mm512_dpbf16_ps(a50, q, b0); a51 = _mm512_dpbf16_ps(a51, q, b1); a52 = _mm512_dpbf16_ps(a52, q, b2);
        q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[6] + k2));
        a60 = _mm512_dpbf16_ps(a60, q, b0); a61 = _mm512_dpbf16_ps(a61, q, b1); a62 = _mm512_dpbf16_ps(a62, q, b2);
        q = reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[7] + k2));
        a70 = _mm512_dpbf16_ps(a70, q, b0); a71 = _mm512_dpbf16_ps(a71, q, b1); a72 = _mm512_dpbf16_ps(a72, q, b2);
    }

    alignas(16) float r0[4], r1[4], r2[4], r3[4], r4[4], r5[4];
    _mm_store_ps(r0, reduce_4x16_ps(a00, a10, a20, a30));
    _mm_store_ps(r1, reduce_4x16_ps(a40, a50, a60, a70));
    _mm_store_ps(r2, reduce_4x16_ps(a01, a11, a21, a31));
    _mm_store_ps(r3, reduce_4x16_ps(a41, a51, a61, a71));
    _mm_store_ps(r4, reduce_4x16_ps(a02, a12, a22, a32));
    _mm_store_ps(r5, reduce_4x16_ps(a42, a52, a62, a72));

    for (int u = 0; u < 4; ++u) {
        ip_out[u][0] = r0[u];
        ip_out[u + 4][0] = r1[u];
        ip_out[u][1] = r2[u];
        ip_out[u + 4][1] = r3[u];
        ip_out[u][2] = r4[u];
        ip_out[u + 4][2] = r5[u];
    }
    if (compute_yn) {
        alignas(16) float rn[4];
        _mm_store_ps(rn, reduce_4x16_ps(ny0, ny1, ny2, _mm512_setzero_ps()));
        yn_out[0] = rn[0];
        yn_out[1] = rn[1];
        yn_out[2] = rn[2];
    }
}

// Single-pass 16 queries x 1 DB vector in AVX512_BF16: converts each DB vector
// to BF16 ONCE in registers (zero second load/convert when 8 < nx <= 16).
__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
direct_16x1_bf16_avx512(
        const uint32_t* const qs[16],
        const float* __restrict y0,
        size_t d,
        bool compute_yn,
        float& yn_out,
        float ip_out[16]) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
    __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
    __m512 a8 = _mm512_setzero_ps(), a9 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    __m512 a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    __m512 a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
    __m512 ny0 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        const size_t k2 = i >> 1;
        const __m512 f0a = _mm512_loadu_ps(y0 + i);
        const __m512 f0b = _mm512_loadu_ps(y0 + i + 16);
        const __m512bh b0 = _mm512_cvtne2ps_pbh(f0b, f0a);
        if (compute_yn) {
            ny0 = _mm512_fmadd_ps(f0a, f0a, ny0);
            ny0 = _mm512_fmadd_ps(f0b, f0b, ny0);
        }
        a0 = _mm512_dpbf16_ps(a0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[0] + k2))), b0);
        a1 = _mm512_dpbf16_ps(a1, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[1] + k2))), b0);
        a2 = _mm512_dpbf16_ps(a2, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[2] + k2))), b0);
        a3 = _mm512_dpbf16_ps(a3, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[3] + k2))), b0);
        a4 = _mm512_dpbf16_ps(a4, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[4] + k2))), b0);
        a5 = _mm512_dpbf16_ps(a5, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[5] + k2))), b0);
        a6 = _mm512_dpbf16_ps(a6, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[6] + k2))), b0);
        a7 = _mm512_dpbf16_ps(a7, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[7] + k2))), b0);
        a8 = _mm512_dpbf16_ps(a8, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[8] + k2))), b0);
        a9 = _mm512_dpbf16_ps(a9, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[9] + k2))), b0);
        a10 = _mm512_dpbf16_ps(a10, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[10] + k2))), b0);
        a11 = _mm512_dpbf16_ps(a11, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[11] + k2))), b0);
        a12 = _mm512_dpbf16_ps(a12, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[12] + k2))), b0);
        a13 = _mm512_dpbf16_ps(a13, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[13] + k2))), b0);
        a14 = _mm512_dpbf16_ps(a14, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[14] + k2))), b0);
        a15 = _mm512_dpbf16_ps(a15, reinterpret_cast<__m512bh>(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(qs[15] + k2))), b0);
    }
    if (i < d) {
        const size_t rem = d - i;
        const size_t k2 = i >> 1;
        const __mmask16 m0 = (rem >= 16)
                ? __mmask16(0xffffu)
                : static_cast<__mmask16>((1u << rem) - 1u);
        const __mmask16 m1 = (rem > 16)
                ? static_cast<__mmask16>((1u << (rem - 16)) - 1u)
                : __mmask16(0);
        const size_t rem_u32 = (rem + 1) >> 1;
        const __mmask16 mq = (rem_u32 >= 16)
                ? __mmask16(0xffffu)
                : static_cast<__mmask16>((1u << rem_u32) - 1u);
        const __m512 f0a = _mm512_maskz_loadu_ps(m0, y0 + i);
        const __m512 f0b = _mm512_maskz_loadu_ps(m1, y0 + i + 16);
        const __m512bh b0 = _mm512_cvtne2ps_pbh(f0b, f0a);
        if (compute_yn) {
            ny0 = _mm512_fmadd_ps(f0a, f0a, ny0);
            ny0 = _mm512_fmadd_ps(f0b, f0b, ny0);
        }
        a0 = _mm512_dpbf16_ps(a0, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[0] + k2)), b0);
        a1 = _mm512_dpbf16_ps(a1, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[1] + k2)), b0);
        a2 = _mm512_dpbf16_ps(a2, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[2] + k2)), b0);
        a3 = _mm512_dpbf16_ps(a3, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[3] + k2)), b0);
        a4 = _mm512_dpbf16_ps(a4, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[4] + k2)), b0);
        a5 = _mm512_dpbf16_ps(a5, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[5] + k2)), b0);
        a6 = _mm512_dpbf16_ps(a6, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[6] + k2)), b0);
        a7 = _mm512_dpbf16_ps(a7, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[7] + k2)), b0);
        a8 = _mm512_dpbf16_ps(a8, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[8] + k2)), b0);
        a9 = _mm512_dpbf16_ps(a9, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[9] + k2)), b0);
        a10 = _mm512_dpbf16_ps(a10, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[10] + k2)), b0);
        a11 = _mm512_dpbf16_ps(a11, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[11] + k2)), b0);
        a12 = _mm512_dpbf16_ps(a12, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[12] + k2)), b0);
        a13 = _mm512_dpbf16_ps(a13, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[13] + k2)), b0);
        a14 = _mm512_dpbf16_ps(a14, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[14] + k2)), b0);
        a15 = _mm512_dpbf16_ps(a15, reinterpret_cast<__m512bh>(_mm512_maskz_loadu_epi32(mq, qs[15] + k2)), b0);
    }

    _mm_storeu_ps(ip_out + 0, reduce_4x16_ps(a0, a1, a2, a3));
    _mm_storeu_ps(ip_out + 4, reduce_4x16_ps(a4, a5, a6, a7));
    _mm_storeu_ps(ip_out + 8, reduce_4x16_ps(a8, a9, a10, a11));
    _mm_storeu_ps(ip_out + 12, reduce_4x16_ps(a12, a13, a14, a15));
    if (compute_yn) {
        yn_out = _mm512_reduce_add_ps(ny0);
    }
}

// Deferred exact rescore collector for Zen 5 BF16 (16-wide SIMD).
// Collects (lb, j) candidates passing lb < ub_d[0] while maintaining an exact
// upper-bound max-heap ub_d[0..k-1] with ZERO fvec_L2sqr calls during GEMM!
FAISS_ALWAYS_INLINE void collect_panel_knn_bf16_cs_avx512(
        const float* yn2_panel,
        const float* ynorm_panel,
        const float* yerr_panel,
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq2,
        float xnorm_q,
        float xerr_q,
        float eps_margin,
        float* ub_d,
        std::vector<LbCand>& cands) {
    float tq = ub_d[0];
    const __m512 vxnq = _mm512_set1_ps(xnq2);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 veq2 = _mm512_set1_ps(2.0f * xerr_q);
    const __m512 vqpe2 = _mm512_set1_ps(2.0f * (xnorm_q + xerr_q));
    const __m512 veps = _mm512_set1_ps(eps_margin);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        const __m512 vnsum = _mm512_add_ps(vxnq, _mm512_loadu_ps(yn2_panel + c));
        const __m512 vraw =
                _mm512_fmadd_ps(vneg2, _mm512_load_ps(ip_row + c), vnsum);
        const __m512 vcs = _mm512_fmadd_ps(
                veq2,
                _mm512_loadu_ps(ynorm_panel + c),
                _mm512_mul_ps(vqpe2, _mm512_loadu_ps(yerr_panel + c)));
        const __m512 vmarg = _mm512_fmadd_ps(veps, vnsum, vcs);
        const __m512 vlb = _mm512_sub_ps(vraw, vmarg);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vlb, vtq, _CMP_NGT_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq2 + yn2_panel[cc];
            const float raw = nsum - 2.0f * ip_row[cc];
            const float marg = 2.0f *
                            (xerr_q * ynorm_panel[cc] +
                             (xnorm_q + xerr_q) * yerr_panel[cc]) +
                    nsum * eps_margin;
            const float lb = raw - marg;
            if (!(lb > tq) || nsum < 1e-30f) {
                cands.push_back({nsum < 1e-30f
                                         ? -std::numeric_limits<float>::infinity()
                                         : lb,
                                 static_cast<uint32_t>(j)});
                const float ub = raw + marg;
                if (nsum >= 1e-30f && std::isfinite(ub) && ub < tq) {
                    maxheap_replace_top_val(k, ub_d, ub);
                    tq = ub_d[0];
                    vtq = _mm512_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq2 + yn2_panel[c];
        const float raw = nsum - 2.0f * ip_row[c];
        const float marg = 2.0f *
                        (xerr_q * ynorm_panel[c] +
                         (xnorm_q + xerr_q) * yerr_panel[c]) +
                nsum * eps_margin;
        const float lb = raw - marg;
        if (!(lb > tq) || nsum < 1e-30f) {
            cands.push_back({nsum < 1e-30f
                                     ? -std::numeric_limits<float>::infinity()
                                     : lb,
                             static_cast<uint32_t>(j)});
            const float ub = raw + marg;
            if (nsum >= 1e-30f && std::isfinite(ub) && ub < tq) {
                maxheap_replace_top_val(k, ub_d, ub);
                tq = ub_d[0];
            }
        }
    }
}

// Exact per-vector Cauchy-Schwarz BF16 lower-bound screening for knn (16-wide).
// Guarantee: 2*|<q,y> - <bf16(q),bf16(y)>| <= 2*(eq*||y|| + (||q||+eq)*ey)
// ~3-4x tighter than the worst-case 0.0082*(||q||^2+||y||^2) bound!
// Uses _CMP_NGE_UQ so NaN/Inf/subnormal always rescore exactly.
FAISS_ALWAYS_INLINE void filter_panel_knn_bf16_cs_avx512(
        const float* xq,
        const float* y,
        const float* yn2_panel,
        const float* ynorm_panel,
        const float* yerr_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq2,
        float xnorm_q,
        float xerr_q,
        float eps_margin,
        float* hd,
        int64_t* hi) {
    float tq = hd[0];
    const __m512 vxnq = _mm512_set1_ps(xnq2);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 veq2 = _mm512_set1_ps(2.0f * xerr_q);
    const __m512 vqpe2 = _mm512_set1_ps(2.0f * (xnorm_q + xerr_q));
    const __m512 veps = _mm512_set1_ps(eps_margin);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        const __m512 vnsum = _mm512_add_ps(vxnq, _mm512_loadu_ps(yn2_panel + c));
        const __m512 vraw =
                _mm512_fmadd_ps(vneg2, _mm512_load_ps(ip_row + c), vnsum);
        const __m512 vcs = _mm512_fmadd_ps(
                veq2,
                _mm512_loadu_ps(ynorm_panel + c),
                _mm512_mul_ps(vqpe2, _mm512_loadu_ps(yerr_panel + c)));
        const __m512 vmarg = _mm512_fmadd_ps(veps, vnsum, vcs);
        const __m512 vlb = _mm512_sub_ps(vraw, vmarg);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vlb, vtq, _CMP_NGE_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq2 + yn2_panel[cc];
            const float marg = 2.0f *
                            (xerr_q * ynorm_panel[cc] +
                             (xnorm_q + xerr_q) * yerr_panel[cc]) +
                    nsum * eps_margin;
            const float lb = nsum - 2.0f * ip_row[cc] - marg;
            if (!(lb >= tq) || nsum < 1e-30f) {
                const float exact =
                        fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact < tq) {
                    maxheap_replace_top(k, hd, hi, exact, int64_t(j));
                    tq = hd[0];
                    vtq = _mm512_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq2 + yn2_panel[c];
        const float marg = 2.0f *
                        (xerr_q * ynorm_panel[c] +
                         (xnorm_q + xerr_q) * yerr_panel[c]) +
                nsum * eps_margin;
        const float lb = nsum - 2.0f * ip_row[c] - marg;
        if (!(lb >= tq) || nsum < 1e-30f) {
            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact < tq) {
                maxheap_replace_top(k, hd, hi, exact, int64_t(j));
                tq = hd[0];
            }
        }
    }
}

// Exact Cauchy-Schwarz BF16 lower-bound screening for knn (16-wide SIMD).
// Guarantee: for all finite floats, 2*|<q,y> - <bf16(q),bf16(y)>|
// <= (2^-7 + 2^-16) * (||q||^2 + ||y||^2) < 0.00783 * (||q||^2 + ||y||^2).
// Uses _CMP_NGE_UQ so NaN/Inf/subnormal edge cases always rescore exactly.
FAISS_ALWAYS_INLINE void filter_panel_knn_bf16_avx512(
        const float* xq,
        const float* y,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float bf16_margin,
        float* hd,
        int64_t* hi) {
    float tq = hd[0];
    const __m512 vxnq = _mm512_set1_ps(xnq);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 vmarg = _mm512_set1_ps(bf16_margin);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        __m512 vnsum = _mm512_add_ps(vxnq, _mm512_loadu_ps(yn_panel + c));
        __m512 vraw = _mm512_fmadd_ps(vneg2, _mm512_load_ps(ip_row + c), vnsum);
        __m512 vlb = _mm512_fnmadd_ps(vmarg, vnsum, vraw);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vlb, vtq, _CMP_NGE_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float lb = nsum - 2.0f * ip_row[cc] - nsum * bf16_margin;
            if (!(lb >= tq) || nsum < 1e-30f) {
                const float exact =
                        fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact < tq) {
                    maxheap_replace_top(k, hd, hi, exact, int64_t(j));
                    tq = hd[0];
                    vtq = _mm512_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float lb = nsum - 2.0f * ip_row[c] - nsum * bf16_margin;
        if (!(lb >= tq) || nsum < 1e-30f) {
            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact < tq) {
                maxheap_replace_top(k, hd, hi, exact, int64_t(j));
                tq = hd[0];
            }
        }
    }
}

// Exact Cauchy-Schwarz BF16 upper-bound screening for knn_inner_product
// (16-wide SIMD, CMin min-heap maximizing <q, y>).
// Guarantee: for all finite floats, |<q,y> - <bf16(q),bf16(y)>|
// <= (2^-7 + 2^-16) * ||q|| * ||y|| < 0.00783 * ||q|| * ||y||.
// Uses _CMP_NLE_UQ so NaN/Inf/subnormal edge cases always rescore exactly.
FAISS_ALWAYS_INLINE void filter_panel_knn_ip_bf16_avx512(
        const float* xq,
        const float* y,
        const float* ynorm_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        size_t k,
        float xnorm_q,
        float bf16_ip_margin,
        float* hd,
        int64_t* hi) {
    float tq = hd[0];
    const __m512 vxn = _mm512_set1_ps(xnorm_q);
    const __m512 vmarg = _mm512_set1_ps(bf16_ip_margin);
    const __m512 vmin_prod = _mm512_set1_ps(1e-25f);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        __m512 vprod = _mm512_max_ps(
                _mm512_mul_ps(vxn, _mm512_loadu_ps(ynorm_panel + c)),
                vmin_prod);
        __m512 vub = _mm512_fmadd_ps(vmarg, vprod, _mm512_load_ps(ip_row + c));
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vub, vtq, _CMP_NLE_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float prod = std::max(xnorm_q * ynorm_panel[cc], 1e-25f);
            const float ub = ip_row[cc] + prod * bf16_ip_margin;
            if (!(ub <= tq)) {
                const float exact =
                        fvec_inner_product<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact > tq) {
                    minheap_replace_top(k, hd, hi, exact, int64_t(j));
                    tq = hd[0];
                    vtq = _mm512_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float prod = std::max(xnorm_q * ynorm_panel[c], 1e-25f);
        const float ub = ip_row[c] + prod * bf16_ip_margin;
        if (!(ub <= tq)) {
            const float exact =
                    fvec_inner_product<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact > tq) {
                minheap_replace_top(k, hd, hi, exact, int64_t(j));
                tq = hd[0];
            }
        }
    }
}

#endif // __AVX512F__

} // namespace gemm_bf16_detail

} // namespace faiss
