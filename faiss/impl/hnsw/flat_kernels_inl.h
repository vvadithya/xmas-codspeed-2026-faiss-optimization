/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/impl/hnsw/flat_kernels.h>

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/prefetch.h>
#include <faiss/utils/random.h>
#include <faiss/utils/simd_impl/gemm_bf16_inl.h>
#include <faiss/utils/utils.h>

namespace faiss {

namespace {
namespace hnsw_flat_detail {

using storage_idx_t = HNSW::storage_idx_t;

#if defined(__AVX512F__)

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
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

__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static void
simd_dot_bf16_4_avx512(
        const uint32_t* __restrict q,
        const uint32_t* __restrict y0,
        const uint32_t* __restrict y1,
        const uint32_t* __restrict y2,
        const uint32_t* __restrict y3,
        size_t k2_pad,
        float out[4]) {
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps();
    for (size_t i = 0; i < k2_pad; i += 16) {
        const __m512bh vq = reinterpret_cast<__m512bh>(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q + i)));
        a0 = _mm512_dpbf16_ps(
                a0,
                vq,
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(y0 + i))));
        a1 = _mm512_dpbf16_ps(
                a1,
                vq,
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(y1 + i))));
        a2 = _mm512_dpbf16_ps(
                a2,
                vq,
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(y2 + i))));
        a3 = _mm512_dpbf16_ps(
                a3,
                vq,
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(y3 + i))));
    }
    out[0] = _mm512_reduce_add_ps(a0);
    out[1] = _mm512_reduce_add_ps(a1);
    out[2] = _mm512_reduce_add_ps(a2);
    out[3] = _mm512_reduce_add_ps(a3);
}

__attribute__((target("avx512bf16,avx512vl,avx512bw,avx512f"))) static float
simd_dot_bf16_1_avx512(
        const uint32_t* __restrict q,
        const uint32_t* __restrict y0,
        size_t k2_pad) {
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= k2_pad; i += 32) {
        a0 = _mm512_dpbf16_ps(
                a0,
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(q + i))),
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(y0 + i))));
        a1 = _mm512_dpbf16_ps(
                a1,
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(q + i + 16))),
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(y0 + i + 16))));
    }
    for (; i < k2_pad; i += 16) {
        a0 = _mm512_dpbf16_ps(
                a0,
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(q + i))),
                reinterpret_cast<__m512bh>(_mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(y0 + i))));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}
#endif

inline bool hnsw_cpu_has_avx512_vnni() {
#if defined(__AVX512VNNI__)
    return true;
#elif (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
    static const bool has_vnni = []() {
        unsigned int eax = 7, ebx = 0, ecx = 0, edx = 0;
        asm volatile("cpuid"
                     : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                     : "a"(7), "c"(0));
        return (ecx & (1u << 11)) != 0;
    }();
    return has_vnni;
#else
    return false;
#endif
}

FAISS_ALWAYS_INLINE float simd_l2_1(
        const float* __restrict x,
        const float* __restrict y,
        size_t d) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i));
        __m512 d1 = _mm512_sub_ps(
                _mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    s0 = _mm512_add_ps(s0, s1);
    for (; i + 16 <= d; i += 16) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
    }
    if (i < d) {
        __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
        __m512 d0 = _mm512_sub_ps(
                _mm512_maskz_loadu_ps(m, x + i),
                _mm512_maskz_loadu_ps(m, y + i));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
    }
    return _mm512_reduce_add_ps(s0);
}

FAISS_ALWAYS_INLINE void simd_l2_4(
        const float* __restrict x,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        size_t d,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
    __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 t0 = _mm512_sub_ps(vx, _mm512_loadu_ps(y0 + i));
        __m512 t1 = _mm512_sub_ps(vx, _mm512_loadu_ps(y1 + i));
        __m512 t2 = _mm512_sub_ps(vx, _mm512_loadu_ps(y2 + i));
        __m512 t3 = _mm512_sub_ps(vx, _mm512_loadu_ps(y3 + i));
        a0 = _mm512_fmadd_ps(t0, t0, a0);
        a1 = _mm512_fmadd_ps(t1, t1, a1);
        a2 = _mm512_fmadd_ps(t2, t2, a2);
        a3 = _mm512_fmadd_ps(t3, t3, a3);

        vx = _mm512_loadu_ps(x + i + 16);
        t0 = _mm512_sub_ps(vx, _mm512_loadu_ps(y0 + i + 16));
        t1 = _mm512_sub_ps(vx, _mm512_loadu_ps(y1 + i + 16));
        t2 = _mm512_sub_ps(vx, _mm512_loadu_ps(y2 + i + 16));
        t3 = _mm512_sub_ps(vx, _mm512_loadu_ps(y3 + i + 16));
        b0 = _mm512_fmadd_ps(t0, t0, b0);
        b1 = _mm512_fmadd_ps(t1, t1, b1);
        b2 = _mm512_fmadd_ps(t2, t2, b2);
        b3 = _mm512_fmadd_ps(t3, t3, b3);
    }
    a0 = _mm512_add_ps(a0, b0);
    a1 = _mm512_add_ps(a1, b1);
    a2 = _mm512_add_ps(a2, b2);
    a3 = _mm512_add_ps(a3, b3);
    for (; i + 16 <= d; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 t0 = _mm512_sub_ps(vx, _mm512_loadu_ps(y0 + i));
        __m512 t1 = _mm512_sub_ps(vx, _mm512_loadu_ps(y1 + i));
        __m512 t2 = _mm512_sub_ps(vx, _mm512_loadu_ps(y2 + i));
        __m512 t3 = _mm512_sub_ps(vx, _mm512_loadu_ps(y3 + i));
        a0 = _mm512_fmadd_ps(t0, t0, a0);
        a1 = _mm512_fmadd_ps(t1, t1, a1);
        a2 = _mm512_fmadd_ps(t2, t2, a2);
        a3 = _mm512_fmadd_ps(t3, t3, a3);
    }
    if (i < d) {
        __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
        __m512 vx = _mm512_maskz_loadu_ps(m, x + i);
        __m512 t0 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(m, y0 + i));
        __m512 t1 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(m, y1 + i));
        __m512 t2 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(m, y2 + i));
        __m512 t3 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(m, y3 + i));
        a0 = _mm512_fmadd_ps(t0, t0, a0);
        a1 = _mm512_fmadd_ps(t1, t1, a1);
        a2 = _mm512_fmadd_ps(t2, t2, a2);
        a3 = _mm512_fmadd_ps(t3, t3, a3);
    }
    d0 = _mm512_reduce_add_ps(a0);
    d1 = _mm512_reduce_add_ps(a1);
    d2 = _mm512_reduce_add_ps(a2);
    d3 = _mm512_reduce_add_ps(a3);
}

FAISS_ALWAYS_INLINE float simd_ip_1(
        const float* __restrict x,
        const float* __restrict y,
        size_t d) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i), s0);
        s1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16), s1);
    }
    s0 = _mm512_add_ps(s0, s1);
    for (; i + 16 <= d; i += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i), s0);
    }
    if (i < d) {
        __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
        s0 = _mm512_fmadd_ps(
                _mm512_maskz_loadu_ps(m, x + i),
                _mm512_maskz_loadu_ps(m, y + i),
                s0);
    }
    return _mm512_reduce_add_ps(s0);
}

FAISS_ALWAYS_INLINE void simd_ip_4(
        const float* __restrict x,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        size_t d,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
    __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512 vx = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y0 + i), a0);
        a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y1 + i), a1);
        a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y2 + i), a2);
        a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y3 + i), a3);

        vx = _mm512_loadu_ps(x + i + 16);
        b0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y0 + i + 16), b0);
        b1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y1 + i + 16), b1);
        b2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y2 + i + 16), b2);
        b3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y3 + i + 16), b3);
    }
    a0 = _mm512_add_ps(a0, b0);
    a1 = _mm512_add_ps(a1, b1);
    a2 = _mm512_add_ps(a2, b2);
    a3 = _mm512_add_ps(a3, b3);
    for (; i + 16 <= d; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y0 + i), a0);
        a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y1 + i), a1);
        a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y2 + i), a2);
        a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(y3 + i), a3);
    }
    if (i < d) {
        __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
        __m512 vx = _mm512_maskz_loadu_ps(m, x + i);
        a0 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(m, y0 + i), a0);
        a1 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(m, y1 + i), a1);
        a2 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(m, y2 + i), a2);
        a3 = _mm512_fmadd_ps(vx, _mm512_maskz_loadu_ps(m, y3 + i), a3);
    }
    d0 = _mm512_reduce_add_ps(a0);
    d1 = _mm512_reduce_add_ps(a1);
    d2 = _mm512_reduce_add_ps(a2);
    d3 = _mm512_reduce_add_ps(a3);
}

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
simd_dot_u8_i8_4_vnni(
        const int8_t* __restrict q,
        const uint8_t* __restrict y0,
        const uint8_t* __restrict y1,
        const uint8_t* __restrict y2,
        const uint8_t* __restrict y3,
        size_t d,
        int32_t out[4]) {
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        const __m512i vq = _mm512_loadu_si512(q + i);
        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(y0 + i), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(y1 + i), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(y2 + i), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(y3 + i), vq);
    }
    if (i < d) {
        const __mmask64 m = (~__mmask64(0)) >> (64 - (d - i));
        const __m512i vq = _mm512_maskz_loadu_epi8(m, q + i);
        a0 = _mm512_dpbusd_epi32(a0, _mm512_maskz_loadu_epi8(m, y0 + i), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_maskz_loadu_epi8(m, y1 + i), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_maskz_loadu_epi8(m, y2 + i), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_maskz_loadu_epi8(m, y3 + i), vq);
    }
    out[0] = _mm512_reduce_add_epi32(a0);
    out[1] = _mm512_reduce_add_epi32(a1);
    out[2] = _mm512_reduce_add_epi32(a2);
    out[3] = _mm512_reduce_add_epi32(a3);
}

__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static int32_t
simd_dot_u8_i8_1_vnni(
        const int8_t* __restrict q,
        const uint8_t* __restrict y0,
        size_t d) {
    __m512i a0 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        a0 = _mm512_dpbusd_epi32(
                a0, _mm512_loadu_si512(y0 + i), _mm512_loadu_si512(q + i));
    }
    if (i < d) {
        const __mmask64 m = (~__mmask64(0)) >> (64 - (d - i));
        a0 = _mm512_dpbusd_epi32(
                a0,
                _mm512_maskz_loadu_epi8(m, y0 + i),
                _mm512_maskz_loadu_epi8(m, q + i));
    }
    return _mm512_reduce_add_epi32(a0);
}
#endif

FAISS_ALWAYS_INLINE void simd_dot_u8_i8_4_fallback(
        const int8_t* __restrict q,
        const uint8_t* __restrict y0,
        const uint8_t* __restrict y1,
        const uint8_t* __restrict y2,
        const uint8_t* __restrict y3,
        size_t d,
        int32_t out[4]) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        const __m512i vq = _mm512_loadu_si512(q + i);
        a0 = _mm512_add_epi32(
                a0,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_loadu_si512(y0 + i), vq),
                        ones));
        a1 = _mm512_add_epi32(
                a1,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_loadu_si512(y1 + i), vq),
                        ones));
        a2 = _mm512_add_epi32(
                a2,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_loadu_si512(y2 + i), vq),
                        ones));
        a3 = _mm512_add_epi32(
                a3,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_loadu_si512(y3 + i), vq),
                        ones));
    }
    if (i < d) {
        const __mmask64 m = (~__mmask64(0)) >> (64 - (d - i));
        const __m512i vq = _mm512_maskz_loadu_epi8(m, q + i);
        a0 = _mm512_add_epi32(
                a0,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_maskz_loadu_epi8(m, y0 + i), vq),
                        ones));
        a1 = _mm512_add_epi32(
                a1,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_maskz_loadu_epi8(m, y1 + i), vq),
                        ones));
        a2 = _mm512_add_epi32(
                a2,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_maskz_loadu_epi8(m, y2 + i), vq),
                        ones));
        a3 = _mm512_add_epi32(
                a3,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_maskz_loadu_epi8(m, y3 + i), vq),
                        ones));
    }
    out[0] = _mm512_reduce_add_epi32(a0);
    out[1] = _mm512_reduce_add_epi32(a1);
    out[2] = _mm512_reduce_add_epi32(a2);
    out[3] = _mm512_reduce_add_epi32(a3);
}

FAISS_ALWAYS_INLINE int32_t simd_dot_u8_i8_1_fallback(
        const int8_t* __restrict q,
        const uint8_t* __restrict y0,
        size_t d) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i a0 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        a0 = _mm512_add_epi32(
                a0,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_loadu_si512(y0 + i),
                                _mm512_loadu_si512(q + i)),
                        ones));
    }
    if (i < d) {
        const __mmask64 m = (~__mmask64(0)) >> (64 - (d - i));
        a0 = _mm512_add_epi32(
                a0,
                _mm512_madd_epi16(
                        _mm512_maddubs_epi16(
                                _mm512_maskz_loadu_epi8(m, y0 + i),
                                _mm512_maskz_loadu_epi8(m, q + i)),
                        ones));
    }
    return _mm512_reduce_add_epi32(a0);
}

#elif defined(__AVX2__)

FAISS_ALWAYS_INLINE float hsum8_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

FAISS_ALWAYS_INLINE int32_t hsum8_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

FAISS_ALWAYS_INLINE float simd_l2_1(
        const float* __restrict x,
        const float* __restrict y,
        size_t d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i));
        __m256 d1 = _mm256_sub_ps(
                _mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 8 <= d; i += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
    }
    float res = hsum8_avx2(s0);
    for (; i < d; ++i) {
        float t = x[i] - y[i];
        res += t * t;
    }
    return res;
}

FAISS_ALWAYS_INLINE void simd_l2_4(
        const float* __restrict x,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        size_t d,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 t0 = _mm256_sub_ps(vx, _mm256_loadu_ps(y0 + i));
        __m256 t1 = _mm256_sub_ps(vx, _mm256_loadu_ps(y1 + i));
        a0 = _mm256_fmadd_ps(t0, t0, a0);
        a1 = _mm256_fmadd_ps(t1, t1, a1);
        t0 = _mm256_sub_ps(vx, _mm256_loadu_ps(y2 + i));
        t1 = _mm256_sub_ps(vx, _mm256_loadu_ps(y3 + i));
        a2 = _mm256_fmadd_ps(t0, t0, a2);
        a3 = _mm256_fmadd_ps(t1, t1, a3);

        vx = _mm256_loadu_ps(x + i + 8);
        t0 = _mm256_sub_ps(vx, _mm256_loadu_ps(y0 + i + 8));
        t1 = _mm256_sub_ps(vx, _mm256_loadu_ps(y1 + i + 8));
        b0 = _mm256_fmadd_ps(t0, t0, b0);
        b1 = _mm256_fmadd_ps(t1, t1, b1);
        t0 = _mm256_sub_ps(vx, _mm256_loadu_ps(y2 + i + 8));
        t1 = _mm256_sub_ps(vx, _mm256_loadu_ps(y3 + i + 8));
        b2 = _mm256_fmadd_ps(t0, t0, b2);
        b3 = _mm256_fmadd_ps(t1, t1, b3);
    }
    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    a2 = _mm256_add_ps(a2, b2);
    a3 = _mm256_add_ps(a3, b3);
    for (; i + 8 <= d; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 t0 = _mm256_sub_ps(vx, _mm256_loadu_ps(y0 + i));
        __m256 t1 = _mm256_sub_ps(vx, _mm256_loadu_ps(y1 + i));
        a0 = _mm256_fmadd_ps(t0, t0, a0);
        a1 = _mm256_fmadd_ps(t1, t1, a1);
        t0 = _mm256_sub_ps(vx, _mm256_loadu_ps(y2 + i));
        t1 = _mm256_sub_ps(vx, _mm256_loadu_ps(y3 + i));
        a2 = _mm256_fmadd_ps(t0, t0, a2);
        a3 = _mm256_fmadd_ps(t1, t1, a3);
    }
    float s0 = hsum8_avx2(a0), s1 = hsum8_avx2(a1);
    float s2 = hsum8_avx2(a2), s3 = hsum8_avx2(a3);
    for (; i < d; ++i) {
        float fx = x[i];
        float q0 = fx - y0[i]; s0 += q0 * q0;
        float q1 = fx - y1[i]; s1 += q1 * q1;
        float q2 = fx - y2[i]; s2 += q2 * q2;
        float q3 = fx - y3[i]; s3 += q3 * q3;
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}

FAISS_ALWAYS_INLINE float simd_ip_1(
        const float* __restrict x,
        const float* __restrict y,
        size_t d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), s0);
        s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 8 <= d; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), s0);
    }
    float res = hsum8_avx2(s0);
    for (; i < d; ++i) {
        res += x[i] * y[i];
    }
    return res;
}

FAISS_ALWAYS_INLINE void simd_ip_4(
        const float* __restrict x,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        size_t d,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
    __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256 vx = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y0 + i), a0);
        a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y1 + i), a1);
        a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y2 + i), a2);
        a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y3 + i), a3);

        vx = _mm256_loadu_ps(x + i + 8);
        b0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y0 + i + 8), b0);
        b1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y1 + i + 8), b1);
        b2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y2 + i + 8), b2);
        b3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y3 + i + 8), b3);
    }
    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    a2 = _mm256_add_ps(a2, b2);
    a3 = _mm256_add_ps(a3, b3);
    for (; i + 8 <= d; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y0 + i), a0);
        a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y1 + i), a1);
        a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y2 + i), a2);
        a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(y3 + i), a3);
    }
    float s0 = hsum8_avx2(a0), s1 = hsum8_avx2(a1);
    float s2 = hsum8_avx2(a2), s3 = hsum8_avx2(a3);
    for (; i < d; ++i) {
        float fx = x[i];
        s0 += fx * y0[i];
        s1 += fx * y1[i];
        s2 += fx * y2[i];
        s3 += fx * y3[i];
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}

FAISS_ALWAYS_INLINE void simd_dot_u8_i8_4_fallback(
        const int8_t* __restrict q,
        const uint8_t* __restrict y0,
        const uint8_t* __restrict y1,
        const uint8_t* __restrict y2,
        const uint8_t* __restrict y3,
        size_t d,
        int32_t out[4]) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        const __m256i vq = _mm256_loadu_si256((const __m256i*)(q + i));
        a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256((const __m256i*)(y0 + i)),
                                vq),
                        ones));
        a1 = _mm256_add_epi32(
                a1,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256((const __m256i*)(y1 + i)),
                                vq),
                        ones));
        a2 = _mm256_add_epi32(
                a2,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256((const __m256i*)(y2 + i)),
                                vq),
                        ones));
        a3 = _mm256_add_epi32(
                a3,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256((const __m256i*)(y3 + i)),
                                vq),
                        ones));
    }
    int32_t r0 = hsum8_epi32_avx2(a0), r1 = hsum8_epi32_avx2(a1);
    int32_t r2 = hsum8_epi32_avx2(a2), r3 = hsum8_epi32_avx2(a3);
    for (; i < d; ++i) {
        int32_t qi = q[i];
        r0 += int32_t(y0[i]) * qi;
        r1 += int32_t(y1[i]) * qi;
        r2 += int32_t(y2[i]) * qi;
        r3 += int32_t(y3[i]) * qi;
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

FAISS_ALWAYS_INLINE int32_t simd_dot_u8_i8_1_fallback(
        const int8_t* __restrict q,
        const uint8_t* __restrict y0,
        size_t d) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                                _mm256_loadu_si256((const __m256i*)(y0 + i)),
                                _mm256_loadu_si256((const __m256i*)(q + i))),
                        ones));
    }
    int32_t r = hsum8_epi32_avx2(a0);
    for (; i < d; ++i) {
        r += int32_t(y0[i]) * int32_t(q[i]);
    }
    return r;
}
#endif

// Temporary build-only int8 screening tables (freed before add() returns).
FAISS_ALWAYS_INLINE bool simd_l2_1_lt(
        const float* __restrict a,
        const float* __restrict b,
        size_t d,
        float thr) {
    if (d >= 128) {
        const size_t d1 = (d / 4) & ~size_t(15);
        float acc = simd_l2_1(a, b, d1);
        if (acc >= thr) {
            return false;
        }
        const size_t d2 = (d / 2) & ~size_t(15);
        acc += simd_l2_1(a + d1, b + d1, d2 - d1);
        if (acc >= thr) {
            return false;
        }
        acc += simd_l2_1(a + d2, b + d2, d - d2);
        return acc < thr;
    }
    return simd_l2_1(a, b, d) < thr;
}
// Each vector v is quantized symmetrically:
//   x_v[i] = scale_v * (u8_v[i] - 128) + r_v[i],  ||r_v||_2 = err_v
// And query q is quantized to i8 in [-qmax, qmax]:
//   x_q[i] = q_scale * w_q[i] + r_q[i],  ||r_q||_2 = q_err,  ||q_scale*w_q||_2 = q_wnorm
// Exact Cauchy-Schwarz lower bound:
//   ||x_q - x_v||^2 >= norm2_q + norm2_v
//                      - 2 * q_scale * scale_v * (dot(w_q, u8_v) - 128 * sum_wq)
//                      - 2 * (q_err * norm_v + q_wnorm * err_v)
//                      - (norm2_q + norm2_v) * eps_margin.
struct BuildInt8Scratch {
    size_t d = 0;
    size_t stride = 0; // padded to 64B multiple
    size_t k2_pad = 0;
    bool use_bf16 = false;
    bool use_int8 = false;
    bool use_vnni = false;
    float eps_margin = 0.0f;
    float bf16_margin = 0.0f;
    std::vector<uint32_t> bf16_codes;
    std::vector<float> err_bf16;
    std::vector<uint8_t> u8_codes;
    std::vector<int8_t> i8_codes;
    std::vector<float> norm2;
    std::vector<float> norm;
    std::vector<float> scale_u8;
    std::vector<float> err_u8;
    std::vector<float> scale_i8;
    std::vector<float> err_i8;
    std::vector<float> wnorm_i8;
    std::vector<int32_t> sum_i8;

    void init(const float* xb, size_t ntotal, size_t d_in) {
        d = d_in;
        stride = (d + 63) & ~size_t(63);
        eps_margin = std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        // Prefer 1-byte AVX512_VNNI int8 (384B/vec, 64 MACs/inst) over BF16
        // (768B/vec, 32 FMAs/inst) on Zen 5 alongside nb_slots + incremental shrink.
        if (false && x86_isa_caps::has_avx512_bf16() && d >= 32) {
            use_bf16 = true;
            use_int8 = false;
            use_vnni = false;
            const size_t k2 = (d + 1) >> 1;
            k2_pad = (k2 + 15) & ~size_t(15);
            bf16_margin = 0.0082f + eps_margin;
            bf16_codes.assign(ntotal * k2_pad, 0);
            err_bf16.resize(ntotal);
            norm2.resize(ntotal);
            norm.resize(ntotal);
#pragma omp parallel for schedule(static) if (ntotal >= 256)
            for (int64_t idx = 0; idx < static_cast<int64_t>(ntotal); ++idx) {
                const float* x = xb + static_cast<size_t>(idx) * d;
                uint32_t* dst =
                        bf16_codes.data() + static_cast<size_t>(idx) * k2_pad;
                float eb = 0.0f;
                const float n2 =
                        convert_vec_f32_to_bf16_norm2_err(x, d, dst, eb);
                norm2[idx] = n2;
                norm[idx] = std::sqrt(std::max(0.0f, n2));
                err_bf16[idx] = eb;
            }
            return;
        }
        use_vnni = hnsw_cpu_has_avx512_vnni();
#else
        use_vnni = false;
#endif
        use_int8 = (d >= 64);
        if (!use_int8) {
            norm.resize(ntotal);
#pragma omp parallel for schedule(static) if (ntotal >= 256)
            for (int64_t idx = 0; idx < static_cast<int64_t>(ntotal); ++idx) {
                const float* x = xb + static_cast<size_t>(idx) * d;
                float n2 = 0.0f;
                for (size_t i = 0; i < d; ++i) {
                    n2 += x[i] * x[i];
                }
                norm[idx] = std::sqrt(n2);
            }
            return;
        }
        eps_margin = std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);
        u8_codes.assign(ntotal * stride, 128);
        i8_codes.assign(ntotal * stride, 0);
        norm2.resize(ntotal);
        norm.resize(ntotal);
        scale_u8.resize(ntotal);
        err_u8.resize(ntotal);
        scale_i8.resize(ntotal);
        err_i8.resize(ntotal);
        wnorm_i8.resize(ntotal);
        sum_i8.resize(ntotal);

        const float qmax_i8_f = use_vnni ? 127.0f : 63.0f;
        const int qmax_i8_i = use_vnni ? 127 : 63;

        // Compute sample mean mu[d] so int8 quantization centers around the
        // data cloud (L2 is translation-invariant: ||x-y||^2 = ||(x-mu)-(y-mu)||^2).
        std::vector<float> mu(d, 0.0f);
        const size_t ns_mu = std::min<size_t>(ntotal, 256);
        if (ns_mu >= 16) {
            for (size_t s = 0; s < ns_mu; ++s) {
                const float* xs = xb + s * d;
                for (size_t i = 0; i < d; ++i) {
                    mu[i] += xs[i];
                }
            }
            const float inv_ns = 1.0f / static_cast<float>(ns_mu);
            for (size_t i = 0; i < d; ++i) {
                mu[i] *= inv_ns;
            }
        }

#pragma omp parallel for schedule(static) if (ntotal >= 256)
        for (int64_t idx = 0; idx < static_cast<int64_t>(ntotal); ++idx) {
            const float* x_raw = xb + static_cast<size_t>(idx) * d;
            static thread_local std::vector<float> tls_xc;
            if (tls_xc.size() < d) {
                tls_xc.resize(d);
            }
            const float* x = x_raw;
            if (ns_mu >= 16) {
                for (size_t i = 0; i < d; ++i) {
                    tls_xc[i] = x_raw[i] - mu[i];
                }
                x = tls_xc.data();
            }
            float n2 = 0.0f;
            float max_abs = 0.0f;
            size_t i = 0;
#if defined(__AVX512F__)
            {
                const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
                __m512 vn2 = _mm512_setzero_ps();
                __m512 vmx = _mm512_setzero_ps();
                for (; i + 16 <= d; i += 16) {
                    const __m512 vx = _mm512_loadu_ps(x + i);
                    vn2 = _mm512_fmadd_ps(vx, vx, vn2);
                    const __m512 ax = _mm512_castsi512_ps(
                            _mm512_and_si512(_mm512_castps_si512(vx), abs_mask));
                    vmx = _mm512_max_ps(vmx, ax);
                }
                n2 = _mm512_reduce_add_ps(vn2);
                max_abs = _mm512_reduce_max_ps(vmx);
            }
#elif defined(__AVX2__)
            {
                const __m256 abs_mask = _mm256_castsi256_ps(
                        _mm256_set1_epi32(0x7fffffff));
                __m256 vn2 = _mm256_setzero_ps();
                __m256 vmx = _mm256_setzero_ps();
                for (; i + 8 <= d; i += 8) {
                    const __m256 vx = _mm256_loadu_ps(x + i);
                    vn2 = _mm256_fmadd_ps(vx, vx, vn2);
                    vmx = _mm256_max_ps(vmx, _mm256_and_ps(vx, abs_mask));
                }
                n2 = hsum8_avx2(vn2);
                __m128 m128 = _mm_max_ps(
                        _mm256_castps256_ps128(vmx),
                        _mm256_extractf128_ps(vmx, 1));
                m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
                max_abs = _mm_cvtss_f32(m128);
            }
#endif
            for (; i < d; ++i) {
                float v = x[i];
                n2 += v * v;
                float av = std::abs(v);
                if (av > max_abs) {
                    max_abs = av;
                }
            }
            norm2[idx] = n2;
            norm[idx] = std::sqrt(n2);

            uint8_t* u8 = u8_codes.data() + static_cast<size_t>(idx) * stride;
            int8_t* i8 = i8_codes.data() + static_cast<size_t>(idx) * stride;

            if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
                scale_u8[idx] = 0.0f;
                err_u8[idx] = std::isfinite(max_abs)
                        ? 0.0f
                        : std::numeric_limits<float>::infinity();
                scale_i8[idx] = 0.0f;
                err_i8[idx] = err_u8[idx];
                wnorm_i8[idx] = 0.0f;
                sum_i8[idx] = 0;
                continue;
            }

            // Symmetric u8 quantization in [1..255] representing [-127..127] + 128
            const float su = max_abs / 127.0f;
            const float inv_su = 127.0f / max_abs;
            float eu2 = 0.0f;
            int32_t sw_u8 = 0;
            float wn2_u8 = 0.0f;
            i = 0;
#if defined(__AVX512F__)
            {
                const __m512 v_inv = _mm512_set1_ps(inv_su);
                const __m512 v_su = _mm512_set1_ps(su);
                const __m512 v_lo = _mm512_set1_ps(-127.0f);
                const __m512 v_hi = _mm512_set1_ps(127.0f);
                const __m512i v_128 = _mm512_set1_epi32(128);
                __m512 v_eu2 = _mm512_setzero_ps();
                __m512 v_wn2 = _mm512_setzero_ps();
                __m512i v_sw = _mm512_setzero_si512();
                for (; i + 16 <= d; i += 16) {
                    const __m512 vx = _mm512_loadu_ps(x + i);
                    const __m512 sc = _mm512_min_ps(
                            _mm512_max_ps(_mm512_mul_ps(vx, v_inv), v_lo), v_hi);
                    const __m512i qi = _mm512_cvtps_epi32(sc);
                    const __m512 fq = _mm512_cvtepi32_ps(qi);
                    const __m512 diff = _mm512_fnmadd_ps(v_su, fq, vx);
                    v_eu2 = _mm512_fmadd_ps(diff, diff, v_eu2);
                    const __m128i b_u8 =
                            _mm512_cvtusepi32_epi8(_mm512_add_epi32(qi, v_128));
                    _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(u8 + i), b_u8);
                    if (use_vnni) {
                        const __m128i b_i8 = _mm512_cvtsepi32_epi8(qi);
                        _mm_storeu_si128(
                                reinterpret_cast<__m128i*>(i8 + i), b_i8);
                        v_sw = _mm512_add_epi32(v_sw, qi);
                        v_wn2 = _mm512_fmadd_ps(fq, fq, v_wn2);
                    }
                }
                eu2 = _mm512_reduce_add_ps(v_eu2);
                if (use_vnni) {
                    sw_u8 = _mm512_reduce_add_epi32(v_sw);
                    wn2_u8 = _mm512_reduce_add_ps(v_wn2);
                }
            }
#elif defined(__AVX2__)
            {
                const __m256 v_inv = _mm256_set1_ps(inv_su);
                const __m256 v_su = _mm256_set1_ps(su);
                const __m256 v_lo = _mm256_set1_ps(-127.0f);
                const __m256 v_hi = _mm256_set1_ps(127.0f);
                const __m256i v_128 = _mm256_set1_epi32(128);
                __m256 v_eu2 = _mm256_setzero_ps();
                for (; i + 8 <= d; i += 8) {
                    const __m256 vx = _mm256_loadu_ps(x + i);
                    const __m256 sc = _mm256_min_ps(
                            _mm256_max_ps(_mm256_mul_ps(vx, v_inv), v_lo), v_hi);
                    const __m256i qi = _mm256_cvtps_epi32(sc);
                    const __m256 fq = _mm256_cvtepi32_ps(qi);
                    const __m256 diff = _mm256_fnmadd_ps(v_su, fq, vx);
                    v_eu2 = _mm256_fmadd_ps(diff, diff, v_eu2);
                    const __m256i qu = _mm256_add_epi32(qi, v_128);
                    const __m128i lo = _mm256_castsi256_si128(qu);
                    const __m128i hi = _mm256_extracti128_si256(qu, 1);
                    const __m128i p16 = _mm_packus_epi32(lo, hi);
                    const __m128i p8 = _mm_packus_epi16(p16, p16);
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(u8 + i), p8);
                }
                eu2 = hsum8_avx2(v_eu2);
            }
#endif
            for (; i < d; ++i) {
                int q = static_cast<int>(std::lrintf(x[i] * inv_su));
                q = std::max(-127, std::min(127, q));
                u8[i] = static_cast<uint8_t>(q + 128);
                float fq = static_cast<float>(q);
                float diff = x[i] - su * fq;
                eu2 += diff * diff;
                if (use_vnni) {
                    i8[i] = static_cast<int8_t>(q);
                    sw_u8 += q;
                    wn2_u8 += fq * fq;
                }
            }
            scale_u8[idx] = su;
            err_u8[idx] = std::sqrt(eu2);

            if (use_vnni) {
                scale_i8[idx] = su;
                err_i8[idx] = err_u8[idx];
                wnorm_i8[idx] = su * std::sqrt(wn2_u8);
                sum_i8[idx] = sw_u8;
            } else {
                const float si = max_abs / qmax_i8_f;
                const float inv_si = qmax_i8_f / max_abs;
                float ei2 = 0.0f, wn2 = 0.0f;
                int32_t sw = 0;
                size_t j = 0;
#if defined(__AVX512F__)
                {
                    const __m512 v_inv = _mm512_set1_ps(inv_si);
                    const __m512 v_si = _mm512_set1_ps(si);
                    const __m512 v_lo = _mm512_set1_ps(-qmax_i8_f);
                    const __m512 v_hi = _mm512_set1_ps(qmax_i8_f);
                    __m512 v_ei2 = _mm512_setzero_ps();
                    __m512 v_wn2 = _mm512_setzero_ps();
                    __m512i v_sw = _mm512_setzero_si512();
                    for (; j + 16 <= d; j += 16) {
                        const __m512 vx = _mm512_loadu_ps(x + j);
                        const __m512 sc = _mm512_min_ps(
                                _mm512_max_ps(_mm512_mul_ps(vx, v_inv), v_lo),
                                v_hi);
                        const __m512i qi = _mm512_cvtps_epi32(sc);
                        const __m512 fq = _mm512_cvtepi32_ps(qi);
                        const __m512 diff = _mm512_fnmadd_ps(v_si, fq, vx);
                        v_ei2 = _mm512_fmadd_ps(diff, diff, v_ei2);
                        v_wn2 = _mm512_fmadd_ps(fq, fq, v_wn2);
                        v_sw = _mm512_add_epi32(v_sw, qi);
                        _mm_storeu_si128(
                                reinterpret_cast<__m128i*>(i8 + j),
                                _mm512_cvtsepi32_epi8(qi));
                    }
                    ei2 = _mm512_reduce_add_ps(v_ei2);
                    wn2 = _mm512_reduce_add_ps(v_wn2);
                    sw = _mm512_reduce_add_epi32(v_sw);
                }
#elif defined(__AVX2__)
                {
                    const __m256 v_inv = _mm256_set1_ps(inv_si);
                    const __m256 v_si = _mm256_set1_ps(si);
                    const __m256 v_lo = _mm256_set1_ps(-qmax_i8_f);
                    const __m256 v_hi = _mm256_set1_ps(qmax_i8_f);
                    __m256 v_ei2 = _mm256_setzero_ps();
                    __m256 v_wn2 = _mm256_setzero_ps();
                    __m256i v_sw = _mm256_setzero_si256();
                    for (; j + 8 <= d; j += 8) {
                        const __m256 vx = _mm256_loadu_ps(x + j);
                        const __m256 sc = _mm256_min_ps(
                                _mm256_max_ps(_mm256_mul_ps(vx, v_inv), v_lo),
                                v_hi);
                        const __m256i qi = _mm256_cvtps_epi32(sc);
                        const __m256 fq = _mm256_cvtepi32_ps(qi);
                        const __m256 diff = _mm256_fnmadd_ps(v_si, fq, vx);
                        v_ei2 = _mm256_fmadd_ps(diff, diff, v_ei2);
                        v_wn2 = _mm256_fmadd_ps(fq, fq, v_wn2);
                        v_sw = _mm256_add_epi32(v_sw, qi);
                        const __m128i lo = _mm256_castsi256_si128(qi);
                        const __m128i hi = _mm256_extracti128_si256(qi, 1);
                        const __m128i p16 = _mm_packs_epi32(lo, hi);
                        const __m128i p8 = _mm_packs_epi16(p16, p16);
                        _mm_storel_epi64(
                                reinterpret_cast<__m128i*>(i8 + j), p8);
                    }
                    ei2 = hsum8_avx2(v_ei2);
                    wn2 = hsum8_avx2(v_wn2);
                    sw = hsum8_epi32_avx2(v_sw);
                }
#endif
                for (; j < d; ++j) {
                    int q = static_cast<int>(std::lrintf(x[j] * inv_si));
                    q = std::max(-qmax_i8_i, std::min(qmax_i8_i, q));
                    i8[j] = static_cast<int8_t>(q);
                    sw += q;
                    float fq = static_cast<float>(q);
                    wn2 += fq * fq;
                    float diff = x[j] - si * fq;
                    ei2 += diff * diff;
                }
                scale_i8[idx] = si;
                err_i8[idx] = std::sqrt(ei2);
                wnorm_i8[idx] = si * std::sqrt(wn2);
                sum_i8[idx] = sw;
            }
        }
    }

    FAISS_ALWAYS_INLINE void dot4(
            const int8_t* q,
            storage_idx_t v0,
            storage_idx_t v1,
            storage_idx_t v2,
            storage_idx_t v3,
            int32_t out[4]) const {
        const uint8_t* y0 = u8_codes.data() + static_cast<size_t>(v0) * stride;
        const uint8_t* y1 = u8_codes.data() + static_cast<size_t>(v1) * stride;
        const uint8_t* y2 = u8_codes.data() + static_cast<size_t>(v2) * stride;
        const uint8_t* y3 = u8_codes.data() + static_cast<size_t>(v3) * stride;
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        if (use_vnni) {
            simd_dot_u8_i8_4_vnni(q, y0, y1, y2, y3, d, out);
            return;
        }
#endif
        simd_dot_u8_i8_4_fallback(q, y0, y1, y2, y3, d, out);
    }

    FAISS_ALWAYS_INLINE int32_t dot1(const int8_t* q, storage_idx_t v0) const {
        const uint8_t* y0 = u8_codes.data() + static_cast<size_t>(v0) * stride;
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        if (use_vnni) {
            return simd_dot_u8_i8_1_vnni(q, y0, d);
        }
#endif
        return simd_dot_u8_i8_1_fallback(q, y0, d);
    }

    FAISS_ALWAYS_INLINE float lower_bound(
            storage_idx_t qid,
            storage_idx_t vid,
            int32_t raw_dot) const {
        const float nsum = norm2[qid] + norm2[vid];
        const float dot_centered =
                static_cast<float>(raw_dot - 128 * sum_i8[qid]);
        const float approx =
                nsum - 2.0f * scale_i8[qid] * scale_u8[vid] * dot_centered;
        const float err = 2.0f *
                (err_i8[qid] * norm[vid] + wnorm_i8[qid] * err_u8[vid]);
        return approx - err - nsum * eps_margin;
    }

    FAISS_ALWAYS_INLINE void bounds(
            storage_idx_t qid,
            storage_idx_t vid,
            int32_t raw_dot,
            float& lb,
            float& ub) const {
        const float nsum = norm2[qid] + norm2[vid];
        const float dot_centered =
                static_cast<float>(raw_dot - 128 * sum_i8[qid]);
        const float approx =
                nsum - 2.0f * scale_i8[qid] * scale_u8[vid] * dot_centered;
        const float margin = 2.0f *
                        (err_i8[qid] * norm[vid] +
                         wnorm_i8[qid] * err_u8[vid]) +
                nsum * eps_margin;
        lb = approx - margin;
        ub = approx + margin;
    }

    FAISS_ALWAYS_INLINE void prefetch_u8(storage_idx_t id) const {
        const uint8_t* p = u8_codes.data() + static_cast<size_t>(id) * stride;
        const size_t lim = std::min<size_t>(d, 384);
        for (size_t off = 0; off < lim; off += 64) {
            prefetch_L1(p + off);
        }
    }

    FAISS_ALWAYS_INLINE void prefetch_bf16(storage_idx_t id) const {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(
                bf16_codes.data() + static_cast<size_t>(id) * k2_pad);
        const size_t lim = std::min<size_t>(k2_pad * 4, 768);
        for (size_t off = 0; off < lim; off += 64) {
            prefetch_L1(p + off);
        }
    }

    FAISS_ALWAYS_INLINE void bf16_dot4(
            const uint32_t* q,
            storage_idx_t v0,
            storage_idx_t v1,
            storage_idx_t v2,
            storage_idx_t v3,
            float out[4]) const {
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        simd_dot_bf16_4_avx512(
                q,
                bf16_codes.data() + static_cast<size_t>(v0) * k2_pad,
                bf16_codes.data() + static_cast<size_t>(v1) * k2_pad,
                bf16_codes.data() + static_cast<size_t>(v2) * k2_pad,
                bf16_codes.data() + static_cast<size_t>(v3) * k2_pad,
                k2_pad,
                out);
#else
        (void)q;
        (void)v0;
        (void)v1;
        (void)v2;
        (void)v3;
        out[0] = out[1] = out[2] = out[3] = 0.0f;
#endif
    }

    FAISS_ALWAYS_INLINE float bf16_dot1(const uint32_t* q, storage_idx_t v0)
            const {
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        return simd_dot_bf16_1_avx512(
                q, bf16_codes.data() + static_cast<size_t>(v0) * k2_pad, k2_pad);
#else
        (void)q;
        (void)v0;
        return 0.0f;
#endif
    }

    FAISS_ALWAYS_INLINE float bf16_lower_bound(
            storage_idx_t qid,
            storage_idx_t vid,
            float dot_bf) const {
        const float nsum = norm2[qid] + norm2[vid];
        const float eq = err_bf16[qid];
        const float ev = err_bf16[vid];
        const float margin =
                2.0f * (eq * norm[vid] + (norm[qid] + eq) * ev) +
                nsum * eps_margin;
        return nsum - 2.0f * dot_bf - margin;
    }

    FAISS_ALWAYS_INLINE void bf16_bounds(
            storage_idx_t qid,
            storage_idx_t vid,
            float dot_bf,
            float& lb,
            float& ub) const {
        const float nsum = norm2[qid] + norm2[vid];
        const float approx = nsum - 2.0f * dot_bf;
        const float eq = err_bf16[qid];
        const float ev = err_bf16[vid];
        const float margin =
                2.0f * (eq * norm[vid] + (norm[qid] + eq) * ev) +
                nsum * eps_margin;
        lb = approx - margin;
        ub = approx + margin;
    }
};

struct BuildCand {
    float dist;
    storage_idx_t id;
    uint8_t pruned;
};

struct BuildSlot {
    float dist = -1.0f;
    uint8_t pruned = 0;
};

struct BuildBitset {
    std::vector<uint64_t> words;
    std::vector<uint32_t> touched;

    void ensure(size_t n) {
        size_t nw = (n + 63) >> 6;
        if (words.size() < nw) {
            words.assign(nw, 0);
            touched.clear();
        }
    }

    FAISS_ALWAYS_INLINE void clear() {
        for (uint32_t w : touched) {
            words[w] = 0;
        }
        touched.clear();
    }

    FAISS_ALWAYS_INLINE bool set(storage_idx_t id) {
        const uint32_t w = static_cast<uint32_t>(id) >> 6;
        const uint64_t bit = uint64_t(1) << (id & 63);
        const uint64_t prev = words[w];
        if (prev & bit) {
            return false;
        }
        if (prev == 0) {
            touched.push_back(w);
        }
        words[w] = prev | bit;
        return true;
    }
};

struct BuildPool {
    struct Entry {
        float dis;
        storage_idx_t id;
        bool checked;
    };
    std::vector<Entry> data;
    int cap = 0;
    int sz = 0;
    int cur = 0;

    void reset(int ef) {
        cap = ef;
        if (static_cast<int>(data.size()) < ef + 1) {
            data.resize(ef + 1);
        }
        sz = 0;
        cur = 0;
    }

    FAISS_ALWAYS_INLINE float worst() const {
        return data[sz - 1].dis;
    }

    FAISS_ALWAYS_INLINE void push(storage_idx_t id, float d) {
        if (sz == cap && d >= data[sz - 1].dis) {
            return;
        }
        int lo = 0, hi = sz;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (data[mid].dis < d) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (sz < cap) {
            ++sz;
        }
        for (int i = sz - 1; i > lo; --i) {
            data[i] = data[i - 1];
        }
        data[lo] = {d, id, false};
        if (lo < cur) {
            cur = lo;
        }
    }

    FAISS_ALWAYS_INLINE int pop_best(storage_idx_t& id_out, float& d_out) {
        while (cur < sz && data[cur].checked) {
            ++cur;
        }
        if (cur >= sz) {
            return 0;
        }
        data[cur].checked = true;
        id_out = data[cur].id;
        d_out = data[cur].dis;
        ++cur;
        return 1;
    }
};

// Devirtualized exact L2 heuristic pruning using BF16/int8/VNNI Cauchy-Schwarz
// screening + exact FP32 L2 rescoring + incremental diversity skip for
// previously pruned pairs (100% identical pruning decisions).
static void shrink_neighbors_flat_l2(
        const float* __restrict xb,
        const BuildInt8Scratch& sc,
        size_t d,
        const std::vector<BuildCand>& arr,
        size_t max_size,
        size_t pruned_size,
        bool keep_max_size_level0,
        std::vector<BuildCand>& kept,
        std::vector<BuildCand>& outsiders,
        std::vector<storage_idx_t>& kept_new) {
    kept.clear();
    outsiders.clear();
    kept_new.clear();

    for (const auto& cand : arr) {
        const float dist_v1_q = cand.dist;
        const storage_idx_t cid = cand.id;
        const float* x_cand = xb + static_cast<size_t>(cid) * d;
        const uint32_t* q_bf16 = sc.use_bf16
                ? (sc.bf16_codes.data() + static_cast<size_t>(cid) * sc.k2_pad)
                : nullptr;
        const int8_t* q_cand = sc.use_int8
                ? (sc.i8_codes.data() + static_cast<size_t>(cid) * sc.stride)
                : nullptr;
        const float nc = sc.norm[cid];

        bool good = true;
        const bool only_new = (cand.pruned != 0);
        const size_t nk = only_new ? kept_new.size() : kept.size();
        storage_idx_t batch[4];
        int nb = 0;
        for (size_t j = 0; j < nk; ++j) {
            const storage_idx_t kid = only_new ? kept_new[j] : kept[j].id;
            const float dn = nc - sc.norm[kid];
            if (dn * dn >= dist_v1_q) {
                continue;
            }
            batch[nb++] = kid;
            if (nb == 4) {
                if (sc.use_bf16) {
                    float dots[4];
                    sc.bf16_dot4(
                            q_bf16, batch[0], batch[1], batch[2], batch[3], dots);
                    for (int b = 0; b < 4; ++b) {
                        float lb, ub;
                        sc.bf16_bounds(cid, batch[b], dots[b], lb, ub);
                        if (ub < dist_v1_q) {
                            good = false;
                            break;
                        }
                        if (lb < dist_v1_q) {
                            if (simd_l2_1_lt(
                                        x_cand,
                                        xb + static_cast<size_t>(batch[b]) * d,
                                        d,
                                        dist_v1_q)) {
                                good = false;
                                break;
                            }
                        }
                    }
                } else if (sc.use_int8) {
                    int32_t dots[4];
                    sc.dot4(q_cand, batch[0], batch[1], batch[2], batch[3], dots);
                    for (int b = 0; b < 4; ++b) {
                        float lb, ub;
                        sc.bounds(cid, batch[b], dots[b], lb, ub);
                        if (ub < dist_v1_q) {
                            good = false;
                            break;
                        }
                        if (lb < dist_v1_q) {
                            if (simd_l2_1_lt(
                                        x_cand,
                                        xb + static_cast<size_t>(batch[b]) * d,
                                        d,
                                        dist_v1_q)) {
                                good = false;
                                break;
                            }
                        }
                    }
                } else {
                    float d0, d1, d2, d3;
                    simd_l2_4(
                            x_cand,
                            xb + static_cast<size_t>(batch[0]) * d,
                            xb + static_cast<size_t>(batch[1]) * d,
                            xb + static_cast<size_t>(batch[2]) * d,
                            xb + static_cast<size_t>(batch[3]) * d,
                            d,
                            d0,
                            d1,
                            d2,
                            d3);
                    if (d0 < dist_v1_q || d1 < dist_v1_q || d2 < dist_v1_q ||
                        d3 < dist_v1_q) {
                        good = false;
                    }
                }
                if (!good) {
                    break;
                }
                nb = 0;
            }
        }
        if (good && nb > 0) {
            for (int b = 0; b < nb; ++b) {
                if (sc.use_bf16) {
                    const float dot = sc.bf16_dot1(q_bf16, batch[b]);
                    float lb, ub;
                    sc.bf16_bounds(cid, batch[b], dot, lb, ub);
                    if (ub < dist_v1_q) {
                        good = false;
                        break;
                    }
                    if (lb >= dist_v1_q) {
                        continue;
                    }
                } else if (sc.use_int8) {
                    int32_t dot = sc.dot1(q_cand, batch[b]);
                    float lb, ub;
                    sc.bounds(cid, batch[b], dot, lb, ub);
                    if (ub < dist_v1_q) {
                        good = false;
                        break;
                    }
                    if (lb >= dist_v1_q) {
                        continue;
                    }
                }
                if (simd_l2_1_lt(
                            x_cand,
                            xb + static_cast<size_t>(batch[b]) * d,
                            d,
                            dist_v1_q)) {
                    good = false;
                    break;
                }
            }
        }
        if (good) {
            kept.push_back({dist_v1_q, cid, 1});
            if (cand.pruned == 0) {
                kept_new.push_back(cid);
            }
            if (kept.size() >= pruned_size) {
                break;
            }
        } else if (keep_max_size_level0) {
            outsiders.push_back({dist_v1_q, cid, 0});
        }
    }
    for (size_t idx = 0;
         keep_max_size_level0 && kept.size() < max_size && idx < outsiders.size();
         ++idx) {
        kept.push_back(outsiders[idx]);
    }
}

static void greedy_descent_flat_l2(
        const HNSW& hnsw,
        const float* __restrict xb,
        const BuildInt8Scratch& sc,
        size_t d,
        storage_idx_t pt_id,
        int level,
        storage_idx_t& nearest,
        float& d_nearest) {
    const float* xq = xb + static_cast<size_t>(pt_id) * d;
    const uint32_t* q_bf16 = sc.use_bf16
            ? (sc.bf16_codes.data() + static_cast<size_t>(pt_id) * sc.k2_pad)
            : nullptr;
    const int8_t* q_i8 = sc.use_int8
            ? (sc.i8_codes.data() + static_cast<size_t>(pt_id) * sc.stride)
            : nullptr;
    for (;;) {
        storage_idx_t prev_nearest = nearest;
        size_t begin, end;
        hnsw.neighbor_range(nearest, level, &begin, &end);

        storage_idx_t buf[4];
        int nb = 0;
        for (size_t j = begin; j < end; ++j) {
            storage_idx_t v = hnsw.neighbors[j];
            if (v < 0) {
                break;
            }
            buf[nb++] = v;
            if (nb == 4) {
                if (sc.use_bf16) {
                    float dots[4];
                    sc.bf16_dot4(q_bf16, buf[0], buf[1], buf[2], buf[3], dots);
                    for (int k = 0; k < 4; ++k) {
                        if (sc.bf16_lower_bound(pt_id, buf[k], dots[k]) <
                            d_nearest) {
                            float dk = simd_l2_1(
                                    xq, xb + static_cast<size_t>(buf[k]) * d, d);
                            if (dk < d_nearest) {
                                d_nearest = dk;
                                nearest = buf[k];
                            }
                        }
                    }
                } else if (sc.use_int8) {
                    int32_t dots[4];
                    sc.dot4(q_i8, buf[0], buf[1], buf[2], buf[3], dots);
                    for (int k = 0; k < 4; ++k) {
                        if (sc.lower_bound(pt_id, buf[k], dots[k]) < d_nearest) {
                            float dk = simd_l2_1(
                                    xq, xb + static_cast<size_t>(buf[k]) * d, d);
                            if (dk < d_nearest) {
                                d_nearest = dk;
                                nearest = buf[k];
                            }
                        }
                    }
                } else {
                    float ds[4];
                    simd_l2_4(
                            xq,
                            xb + static_cast<size_t>(buf[0]) * d,
                            xb + static_cast<size_t>(buf[1]) * d,
                            xb + static_cast<size_t>(buf[2]) * d,
                            xb + static_cast<size_t>(buf[3]) * d,
                            d,
                            ds[0],
                            ds[1],
                            ds[2],
                            ds[3]);
                    for (int k = 0; k < 4; ++k) {
                        if (ds[k] < d_nearest) {
                            d_nearest = ds[k];
                            nearest = buf[k];
                        }
                    }
                }
                nb = 0;
            }
        }
        for (int k = 0; k < nb; ++k) {
            if (sc.use_bf16) {
                const float dot = sc.bf16_dot1(q_bf16, buf[k]);
                if (sc.bf16_lower_bound(pt_id, buf[k], dot) >= d_nearest) {
                    continue;
                }
            } else if (sc.use_int8) {
                int32_t dot = sc.dot1(q_i8, buf[k]);
                if (sc.lower_bound(pt_id, buf[k], dot) >= d_nearest) {
                    continue;
                }
            }
            float dk = simd_l2_1(xq, xb + static_cast<size_t>(buf[k]) * d, d);
            if (dk < d_nearest) {
                d_nearest = dk;
                nearest = buf[k];
            }
        }
        if (nearest == prev_nearest) {
            return;
        }
    }
}

static void search_level_flat_l2(
        const HNSW& hnsw,
        const float* __restrict xb,
        const BuildInt8Scratch& sc,
        size_t d,
        storage_idx_t pt_id,
        storage_idx_t entry_point,
        float d_entry_point,
        int level,
        BuildBitset& vt,
        BuildPool& pool,
        std::vector<storage_idx_t>& unvis) {
    const int efC = hnsw.efConstruction;
    const float* xq = xb + static_cast<size_t>(pt_id) * d;
    const uint32_t* q_bf16 = sc.use_bf16
            ? (sc.bf16_codes.data() + static_cast<size_t>(pt_id) * sc.k2_pad)
            : nullptr;
    const int8_t* q_i8 = sc.use_int8
            ? (sc.i8_codes.data() + static_cast<size_t>(pt_id) * sc.stride)
            : nullptr;
    auto prefetch_fp32 = [&](storage_idx_t id) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(
                xb + static_cast<size_t>(id) * d);
        const size_t lim = std::min<size_t>(d * sizeof(float), 384);
        for (size_t off = 0; off < lim; off += 64) {
            prefetch_L1(p + off);
        }
    };
    pool.reset(efC);
    vt.clear();

    pool.push(entry_point, d_entry_point);
    vt.set(entry_point);

    storage_idx_t curr;
    float curr_d;
    while (pool.pop_best(curr, curr_d)) {
        size_t begin, end;
        hnsw.neighbor_range(curr, level, &begin, &end);
        unvis.clear();
        for (size_t j = begin; j < end; ++j) {
            storage_idx_t v = hnsw.neighbors[j];
            if (v < 0) {
                break;
            }
            if (vt.set(v)) {
                unvis.push_back(v);
                if (unvis.size() <= 4) {
                    if (sc.use_bf16) {
                        sc.prefetch_bf16(v);
                    } else if (sc.use_int8) {
                        sc.prefetch_u8(v);
                    } else {
                        prefetch_fp32(v);
                    }
                }
            }
        }
        const size_t nu = unvis.size();
        size_t u = 0;
        for (; u + 4 <= nu; u += 4) {
            const size_t pe = std::min(u + 8, nu);
            for (size_t p = u + 4; p < pe; ++p) {
                if (sc.use_bf16) {
                    sc.prefetch_bf16(unvis[p]);
                } else if (sc.use_int8) {
                    sc.prefetch_u8(unvis[p]);
                } else {
                    prefetch_fp32(unvis[p]);
                }
            }
            const storage_idx_t v0 = unvis[u + 0];
            const storage_idx_t v1 = unvis[u + 1];
            const storage_idx_t v2 = unvis[u + 2];
            const storage_idx_t v3 = unvis[u + 3];
            if (sc.use_bf16 && pool.sz == efC) {
                float dots[4];
                sc.bf16_dot4(q_bf16, v0, v1, v2, v3, dots);
                const float thr = pool.worst();
                const storage_idx_t vs[4] = {v0, v1, v2, v3};
                storage_idx_t surv[4];
                int ns = 0;
                for (int b = 0; b < 4; ++b) {
                    if (sc.bf16_lower_bound(pt_id, vs[b], dots[b]) < thr) {
                        surv[ns++] = vs[b];
                    }
                }
                if (ns == 4) {
                    float d0, d1, d2, d3;
                    simd_l2_4(
                            xq,
                            xb + static_cast<size_t>(v0) * d,
                            xb + static_cast<size_t>(v1) * d,
                            xb + static_cast<size_t>(v2) * d,
                            xb + static_cast<size_t>(v3) * d,
                            d,
                            d0,
                            d1,
                            d2,
                            d3);
                    pool.push(v0, d0);
                    pool.push(v1, d1);
                    pool.push(v2, d2);
                    pool.push(v3, d3);
                } else {
                    for (int b = 0; b < ns; ++b) {
                        const float exact = simd_l2_1(
                                xq, xb + static_cast<size_t>(surv[b]) * d, d);
                        pool.push(surv[b], exact);
                    }
                }
            } else if (sc.use_int8 && pool.sz == efC) {
                int32_t dots[4];
                sc.dot4(q_i8, v0, v1, v2, v3, dots);
                const float thr = pool.worst();
                const storage_idx_t vs[4] = {v0, v1, v2, v3};
                storage_idx_t surv[4];
                int ns = 0;
                for (int b = 0; b < 4; ++b) {
                    if (sc.lower_bound(pt_id, vs[b], dots[b]) < thr) {
                        surv[ns++] = vs[b];
                    }
                }
                if (ns == 4) {
                    float d0, d1, d2, d3;
                    simd_l2_4(
                            xq,
                            xb + static_cast<size_t>(v0) * d,
                            xb + static_cast<size_t>(v1) * d,
                            xb + static_cast<size_t>(v2) * d,
                            xb + static_cast<size_t>(v3) * d,
                            d,
                            d0,
                            d1,
                            d2,
                            d3);
                    pool.push(v0, d0);
                    pool.push(v1, d1);
                    pool.push(v2, d2);
                    pool.push(v3, d3);
                } else {
                    for (int b = 0; b < ns; ++b) {
                        const float exact = simd_l2_1(
                                xq, xb + static_cast<size_t>(surv[b]) * d, d);
                        pool.push(surv[b], exact);
                    }
                }
            } else {
                float d0, d1, d2, d3;
                simd_l2_4(
                        xq,
                        xb + static_cast<size_t>(v0) * d,
                        xb + static_cast<size_t>(v1) * d,
                        xb + static_cast<size_t>(v2) * d,
                        xb + static_cast<size_t>(v3) * d,
                        d,
                        d0,
                        d1,
                        d2,
                        d3);
                pool.push(v0, d0);
                pool.push(v1, d1);
                pool.push(v2, d2);
                pool.push(v3, d3);
            }
        }
        for (; u < nu; ++u) {
            const storage_idx_t vu = unvis[u];
            if (sc.use_bf16 && pool.sz == efC) {
                const float dot = sc.bf16_dot1(q_bf16, vu);
                if (sc.bf16_lower_bound(pt_id, vu, dot) < pool.worst()) {
                    const float exact = simd_l2_1(
                            xq, xb + static_cast<size_t>(vu) * d, d);
                    pool.push(vu, exact);
                }
            } else if (sc.use_int8 && pool.sz == efC) {
                const int32_t dot = sc.dot1(q_i8, vu);
                if (sc.lower_bound(pt_id, vu, dot) < pool.worst()) {
                    const float exact = simd_l2_1(
                            xq, xb + static_cast<size_t>(vu) * d, d);
                    pool.push(vu, exact);
                }
            } else {
                pool.push(
                        vu,
                        simd_l2_1(xq, xb + static_cast<size_t>(vu) * d, d));
            }
        }
    }
}

static void hnsw_flat_add_l2_core(
        HNSW& hnsw,
        const float* xb,
        size_t n0,
        size_t n,
        size_t d,
        bool init_level0,
        bool keep_max_size_level0,
        bool preset_levels,
        bool verbose) {
    double t0 = getmillisecs();
    const size_t ntotal = n0 + n;
    if (n == 0) {
        return;
    }

    const int min_bucket_level = init_level0 ? 0 : 1;
    int max_level = hnsw.prepare_level_tab(n, preset_levels);
    if (verbose) {
        printf("  max_level = %d\n", max_level);
    }

    // Build temporary BF16/int8 screening scratch & neighbor slot metadata
    // (freed when this function returns — zero persistent memory).
    BuildInt8Scratch sc;
    sc.init(xb, ntotal, d);
    std::vector<BuildSlot> nb_slots(hnsw.neighbors.size());

    std::vector<int> hist;
    std::vector<int> order(n);
    {
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = static_cast<storage_idx_t>(i + n0);
            int pt_level = hnsw.levels[pt_id] - 1;
            while (pt_level >= static_cast<int>(hist.size())) {
                hist.push_back(0);
            }
            hist[pt_level]++;
        }
        std::vector<int> offsets(hist.size() + 1, 0);
        for (size_t i = 0; i < hist.size() - 1; i++) {
            offsets[i + 1] = offsets[i] + hist[i];
        }
        for (size_t i = 0; i < n; i++) {
            storage_idx_t pt_id = static_cast<storage_idx_t>(i + n0);
            int pt_level = hnsw.levels[pt_id] - 1;
            order[offsets[pt_level]++] = pt_id;
        }
    }

    // Exact ParlayANN batch limit (Rule #5: never raise theta).
    const size_t theta =
            std::max<size_t>(1, static_cast<size_t>(0.02 * ntotal));

    const idx_t check_period = InterruptCallback::get_period_hint(
            max_level * d * hnsw.efConstruction);

    struct Edge {
        int level;
        storage_idx_t dest;
        storage_idx_t src;
        float dist;
    };

    RandomGenerator rng2(789);
    constexpr int kBucketBits = 6;
    constexpr uint32_t kNumBuckets = 1u << kBucketBits;
    constexpr uint32_t kBucketMask = kNumBuckets - 1;

    // Pre-shuffle each level bucket deterministically before entering the
    // single persistent OpenMP parallel region.
    {
        size_t i1_tmp = n;
        for (int pt_level = static_cast<int>(hist.size()) - 1;
             pt_level >= min_bucket_level;
             pt_level--) {
            const size_t i0_tmp = i1_tmp - hist[pt_level];
            for (size_t j = i0_tmp; j < i1_tmp; j++) {
                std::swap(
                        order[j],
                        order[j + rng2.rand_int(static_cast<int>(i1_tmp - j))]);
            }
            i1_tmp = i0_tmp;
        }
    }

    struct alignas(64) ThreadBuckets {
        uint64_t touched = 0;
        std::vector<Edge> b[kNumBuckets];
    };

    std::atomic<bool> interrupt{false};
    bool raise_entry_point = false;

    const bool use_par = (n >= 4 && omp_get_max_threads() > 1);
    const int nt_max = use_par ? omp_get_max_threads() : 1;
    std::vector<ThreadBuckets> thr_buckets(static_cast<size_t>(nt_max));

#pragma omp parallel num_threads(nt_max) if (use_par)
    {
        const int tid = use_par ? omp_get_thread_num() : 0;
        const int nt_cur = use_par ? omp_get_num_threads() : 1;
        ThreadBuckets& my_tb = thr_buckets[static_cast<size_t>(tid)];
        std::vector<Edge> bucket_edges;
        bucket_edges.reserve(128);

        // Allocated ONCE per thread across all levels & theta batches!
        BuildBitset vt;
        vt.ensure(ntotal);
        BuildPool pool;
        std::vector<storage_idx_t> unvis;
        unvis.reserve(128);
        std::vector<BuildCand> arr, kept, outsiders;
        arr.reserve(128);
        kept.reserve(128);
        outsiders.reserve(128);
        std::vector<storage_idx_t> kept_new, cands;
        kept_new.reserve(128);
        cands.reserve(128);
        std::vector<BuildSlot> ex_slots;
        ex_slots.reserve(128);
        std::vector<std::pair<storage_idx_t, float>> incoming;
        incoming.reserve(64);
        struct LocalRevEdge {
            storage_idx_t dest;
            int level;
            float dist;
        };
        std::vector<LocalRevEdge> pt_reverse_edges;
        pt_reverse_edges.reserve(128);
        size_t counter = 0;

        auto compute_point_forward = [&](storage_idx_t pt_id) {
            const int lvl = hnsw.levels[pt_id] - 1;
            const float* xq = xb + static_cast<size_t>(pt_id) * d;

            storage_idx_t nearest = hnsw.entry_point;
            float d_nearest =
                    simd_l2_1(xq, xb + static_cast<size_t>(nearest) * d, d);

            int level = hnsw.max_level;
            for (; level > lvl; level--) {
                greedy_descent_flat_l2(
                        hnsw, xb, sc, d, pt_id, level, nearest, d_nearest);
            }

            pt_reverse_edges.clear();
            for (; level >= 0; level--) {
                search_level_flat_l2(
                        hnsw,
                        xb,
                        sc,
                        d,
                        pt_id,
                        nearest,
                        d_nearest,
                        level,
                        vt,
                        pool,
                        unvis);

                const size_t M = static_cast<size_t>(hnsw.nb_neighbors(level));
                size_t begin, end;
                hnsw.neighbor_range(pt_id, level, &begin, &end);

                if (static_cast<size_t>(pool.sz) <= M) {
                    size_t w = begin;
                    for (int p = 0; p < pool.sz; ++p) {
                        storage_idx_t oid = pool.data[p].id;
                        if (oid == pt_id) {
                            continue;
                        }
                        hnsw.neighbors[w] = oid;
                        nb_slots[w] = {pool.data[p].dis, 0};
                        ++w;
                        pt_reverse_edges.push_back(
                                {oid, level, pool.data[p].dis});
                    }
                    while (w < end) {
                        hnsw.neighbors[w] = -1;
                        nb_slots[w] = {-1.0f, 0};
                        ++w;
                    }
                } else {
                    arr.clear();
                    for (int p = 0; p < pool.sz; ++p) {
                        arr.push_back({pool.data[p].dis, pool.data[p].id, 0});
                    }
                    shrink_neighbors_flat_l2(
                            xb,
                            sc,
                            d,
                            arr,
                            M,
                            M,
                            keep_max_size_level0 && (level == 0),
                            kept,
                            outsiders,
                            kept_new);
                    size_t w = begin;
                    for (const auto& kc : kept) {
                        if (kc.id == pt_id) {
                            continue;
                        }
                        hnsw.neighbors[w] = kc.id;
                        nb_slots[w] = {kc.dist, kc.pruned};
                        ++w;
                        pt_reverse_edges.push_back({kc.id, level, kc.dist});
                    }
                    while (w < end) {
                        hnsw.neighbors[w] = -1;
                        nb_slots[w] = {-1.0f, 0};
                        ++w;
                    }
                }
            }
        };

        auto merge_group = [&](Edge* p, size_t m) {
            std::sort(p, p + m, [](const Edge& a, const Edge& c) {
                if (a.level != c.level) {
                    return a.level < c.level;
                }
                return a.dest < c.dest;
            });
            size_t g = 0;
            while (g < m) {
                size_t h = g + 1;
                while (h < m && p[h].level == p[g].level &&
                       p[h].dest == p[g].dest) {
                    h++;
                }
                const storage_idx_t node = p[g].dest;
                const int level = p[g].level;
                size_t begin, end;
                hnsw.neighbor_range(node, level, &begin, &end);
                const size_t max_size = end - begin;

                cands.clear();
                ex_slots.clear();
                for (size_t ii = begin; ii < end; ii++) {
                    if (hnsw.neighbors[ii] < 0) {
                        break;
                    }
                    cands.push_back(hnsw.neighbors[ii]);
                    ex_slots.push_back(nb_slots[ii]);
                }
                const size_t n_existing = cands.size();

                incoming.clear();
                for (size_t kk = g; kk < h; kk++) {
                    incoming.emplace_back(p[kk].src, p[kk].dist);
                }
                std::sort(
                        incoming.begin(),
                        incoming.end(),
                        [](const auto& a, const auto& c) {
                            return a.first < c.first;
                        });
                incoming.erase(
                        std::unique(
                                incoming.begin(),
                                incoming.end(),
                                [](const auto& a, const auto& c) {
                                    return a.first == c.first;
                                }),
                        incoming.end());

                size_t n_new_inc = 0;
                for (const auto& iv : incoming) {
                    const storage_idx_t v = iv.first;
                    if (v == node) {
                        continue;
                    }
                    bool present = false;
                    for (size_t ii = 0; ii < n_existing; ii++) {
                        if (cands[ii] == v) {
                            present = true;
                            break;
                        }
                    }
                    if (!present) {
                        cands.push_back(v);
                        incoming[n_new_inc++] = iv;
                    }
                }

                if (cands.size() <= max_size) {
                    size_t w = begin + n_existing;
                    for (size_t ii = 0; ii < n_new_inc; ++ii) {
                        hnsw.neighbors[w] = incoming[ii].first;
                        nb_slots[w] = {incoming[ii].second, 0};
                        ++w;
                    }
                    while (w < end) {
                        hnsw.neighbors[w] = -1;
                        nb_slots[w] = {-1.0f, 0};
                        ++w;
                    }
                } else {
                    const float* x_node = xb + static_cast<size_t>(node) * d;
                    arr.resize(n_existing + n_new_inc);
                    for (size_t ci = 0; ci < n_existing; ++ci) {
                        if (ex_slots[ci].dist >= 0.0f) {
                            arr[ci] = {
                                    ex_slots[ci].dist,
                                    cands[ci],
                                    ex_slots[ci].pruned};
                        } else {
                            arr[ci] = {
                                    simd_l2_1(
                                            x_node,
                                            xb +
                                                    static_cast<size_t>(
                                                            cands[ci]) *
                                                            d,
                                            d),
                                    cands[ci],
                                    0};
                        }
                    }
                    for (size_t ii = 0; ii < n_new_inc; ++ii) {
                        arr[n_existing + ii] = {
                                incoming[ii].second, incoming[ii].first, 0};
                    }
                    std::sort(
                            arr.begin(),
                            arr.end(),
                            [](const BuildCand& a, const BuildCand& c) {
                                if (a.dist != c.dist) {
                                    return a.dist < c.dist;
                                }
                                return a.id < c.id;
                            });

                    size_t pruned_size = static_cast<size_t>(
                            max_size -
                            max_size *
                                    std::clamp(
                                            hnsw.prune_headroom, 0.0f, 0.5f));
                    if (pruned_size < 1) {
                        pruned_size = 1;
                    }
                    shrink_neighbors_flat_l2(
                            xb,
                            sc,
                            d,
                            arr,
                            max_size,
                            pruned_size,
                            keep_max_size_level0 && (level == 0),
                            kept,
                            outsiders,
                            kept_new);
                    size_t w = begin;
                    for (const auto& kc : kept) {
                        hnsw.neighbors[w] = kc.id;
                        nb_slots[w] = {kc.dist, kc.pruned};
                        ++w;
                    }
                    while (w < end) {
                        hnsw.neighbors[w] = -1;
                        nb_slots[w] = {-1.0f, 0};
                        ++w;
                    }
                }
                g = h;
            }
        };

        size_t i1 = n;
        for (int pt_level = static_cast<int>(hist.size()) - 1;
             pt_level >= min_bucket_level;
             pt_level--) {
            const size_t i0 = i1 - hist[pt_level];
            if (i0 == i1) {
                continue;
            }

#pragma omp single
            {
                raise_entry_point = false;
                if (hnsw.entry_point == -1) {
                    hnsw.max_level = pt_level;
                    hnsw.entry_point = order[i0];
                } else if (pt_level > hnsw.max_level) {
                    raise_entry_point = true;
                }
            }

            size_t s = i0;
            while (s < i1) {
                const size_t done = s - i0;
                const size_t grow = std::min(done == 0 ? size_t(1) : done, theta);
                const size_t e = std::min(i1, s + grow);

                // Fast single-point bootstrap path (1 barrier instead of 5).
                if (e - s == 1) {
                    if (tid == 0 && !interrupt.load(std::memory_order_relaxed)) {
                        const storage_idx_t pt_id = order[s];
                        compute_point_forward(pt_id);
                        if (!pt_reverse_edges.empty()) {
                            bucket_edges.clear();
                            for (const auto& re : pt_reverse_edges) {
                                bucket_edges.push_back(
                                        {re.level, re.dest, pt_id, re.dist});
                            }
                            merge_group(
                                    bucket_edges.data(), bucket_edges.size());
                        }
                        if (counter++ % check_period == 0 &&
                            InterruptCallback::is_interrupted()) {
                            interrupt.store(true, std::memory_order_relaxed);
                        }
                        if (raise_entry_point) {
                            hnsw.max_level = pt_level;
                            hnsw.entry_point = order[i0];
                            raise_entry_point = false;
                        }
                    }
#pragma omp barrier
                    s = e;
                    continue;
                }

                // Clear this thread's touched buckets from the previous batch
                // (race-free: Phase B ended with an implicit barrier).
                if (my_tb.touched) {
                    uint64_t tm = my_tb.touched;
                    while (tm) {
                        const int b = __builtin_ctzll(tm);
                        tm &= tm - 1;
                        my_tb.b[b].clear();
                    }
                    my_tb.touched = 0;
                }

                // Phase A: parallel forward search -> thread-local buckets.
                // ZERO atomics, ZERO contention!
                if (!interrupt.load(std::memory_order_relaxed)) {
#pragma omp for schedule(guided, 1)
                    for (int64_t i = static_cast<int64_t>(s);
                         i < static_cast<int64_t>(e);
                         i++) {
                        if (interrupt.load(std::memory_order_relaxed)) {
                            continue;
                        }
                        const storage_idx_t pt_id = order[i];
                        compute_point_forward(pt_id);
                        for (const auto& re : pt_reverse_edges) {
                            const uint32_t b =
                                    static_cast<uint32_t>(re.dest) &
                                    kBucketMask;
                            my_tb.b[b].push_back(
                                    {re.level, re.dest, pt_id, re.dist});
                            my_tb.touched |= (uint64_t(1) << b);
                        }
                        if (counter++ % check_period == 0 &&
                            InterruptCallback::is_interrupted()) {
                            interrupt.store(true, std::memory_order_relaxed);
                        }
                    }
                }

                // Phase B: parallel reverse-edge merge per bucket (2 barriers/batch total!).
                if (!interrupt.load(std::memory_order_relaxed)) {
#pragma omp for schedule(dynamic, 1)
                    for (int64_t b = 0; b < static_cast<int64_t>(kNumBuckets);
                         b++) {
                        bucket_edges.clear();
                        const uint64_t bbit = uint64_t(1) << b;
                        for (int t = 0; t < nt_cur; ++t) {
                            const ThreadBuckets& tb =
                                    thr_buckets[static_cast<size_t>(t)];
                            if (tb.touched & bbit) {
                                const auto& vec = tb.b[b];
                                bucket_edges.insert(
                                        bucket_edges.end(),
                                        vec.begin(),
                                        vec.end());
                            }
                        }
                        if (!bucket_edges.empty()) {
                            merge_group(
                                    bucket_edges.data(), bucket_edges.size());
                        }
                    }
                }

                if (raise_entry_point) {
#pragma omp single
                    {
                        hnsw.max_level = pt_level;
                        hnsw.entry_point = order[i0];
                        raise_entry_point = false;
                    }
                }
                s = e;
            }
            i1 = i0;
        }
    }
    if (interrupt.load(std::memory_order_relaxed)) {
        FAISS_THROW_MSG("computation interrupted");
    }
    InterruptCallback::check();

    if (verbose) {
        printf("Done in %.3f ms\n", getmillisecs() - t0);
    }
}

/**************************************************************
 * SIMD-TU HNSW Flat Search (AMAC + progressive exact L2 pruning)
 **************************************************************/

template <bool IsL2>
struct SearchCandidatePool {
    struct Entry {
        float dis;
        storage_idx_t id; // non-negative = unexpanded, ~id (<0) = expanded
    };

    std::vector<Entry> entries;
    int sz = 0;
    int cap = 0;
    int cursor = 0;

    static constexpr float worst_val() {
        return IsL2 ? std::numeric_limits<float>::infinity()
                    : -std::numeric_limits<float>::infinity();
    }

    static FAISS_ALWAYS_INLINE bool better(float a, float b) {
        if constexpr (IsL2) {
            return a < b;
        } else {
            return a > b;
        }
    }

    void reset(int ef) {
        cap = ef;
        sz = 0;
        cursor = 0;
        if (static_cast<int>(entries.size()) < ef) {
            entries.resize(ef);
        }
    }

    FAISS_ALWAYS_INLINE void push(storage_idx_t id, float d) {
        if (std::isnan(d)) {
            d = worst_val();
        }
        Entry* __restrict arr = entries.data();
        if (sz == cap && !better(d, arr[cap - 1].dis)) {
            return;
        }
        int lo = 0;
        int hi = sz;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (better(d, arr[mid].dis)) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        const int move_end = (sz < cap) ? sz : (cap - 1);
        if (move_end > lo) {
            std::memmove(
                    arr + lo + 1,
                    arr + lo,
                    static_cast<size_t>(move_end - lo) * sizeof(Entry));
        }
        arr[lo] = {d, id};
        if (sz < cap) {
            ++sz;
        }
        if (lo < cursor) {
            cursor = lo;
        }
    }

    FAISS_ALWAYS_INLINE storage_idx_t pop_min(float& d0, int& pop_idx) {
        Entry* __restrict arr = entries.data();
        while (cursor < sz && arr[cursor].id < 0) {
            ++cursor;
        }
        if (cursor >= sz) {
            return -1;
        }
        pop_idx = cursor;
        storage_idx_t v0 = arr[cursor].id;
        d0 = arr[cursor].dis;
        arr[cursor].id = ~v0;
        ++cursor;
        return v0;
    }

    FAISS_ALWAYS_INLINE bool has_unexpanded() const {
        const Entry* __restrict arr = entries.data();
        for (int i = cursor; i < sz; ++i) {
            if (arr[i].id >= 0) {
                return true;
            }
        }
        return false;
    }

    FAISS_ALWAYS_INLINE bool count_below_at_least(
            float d0,
            int pop_idx,
            int efSearch) const {
        if (pop_idx < efSearch) {
            return false;
        }
        return better(entries[efSearch - 1].dis, d0);
    }
};

struct SearchVisitedBitset {
    std::vector<uint64_t> words;
    std::vector<uint32_t> touched;

    void init(size_t ntotal) {
        size_t nwords = (ntotal + 63) >> 6;
        if (words.size() < nwords) {
            words.assign(nwords, 0);
            touched.clear();
        }
        if (touched.capacity() < 512) {
            touched.reserve(512);
        }
    }

    FAISS_ALWAYS_INLINE void clear(size_t nwords) {
        if (touched.size() * 4 < nwords) {
            uint64_t* __restrict w = words.data();
            for (uint32_t idx : touched) {
                w[idx] = 0;
            }
        } else {
            std::memset(words.data(), 0, nwords * sizeof(uint64_t));
        }
        touched.clear();
    }

    FAISS_ALWAYS_INLINE bool set(storage_idx_t id) {
        const uint32_t w = static_cast<uint32_t>(id) >> 6;
        const uint64_t mask = uint64_t(1) << (id & 63);
        const uint64_t prev = words[w];
        if (prev & mask) {
            return false;
        }
        if (prev == 0) {
            touched.push_back(w);
        }
        words[w] = prev | mask;
        return true;
    }
};

FAISS_ALWAYS_INLINE void search_prefetch_vec(
        const float* p,
        size_t d,
        size_t max_bytes) {
    const char* cp = reinterpret_cast<const char*>(p);
    const size_t bytes = std::min<size_t>(d * sizeof(float), max_bytes);
    for (size_t off = 0; off < bytes; off += 64) {
        prefetch_L1(cp + off);
    }
}

template <SIMDLevel SL, bool IsL2>
FAISS_ALWAYS_INLINE float search_dist_1(
        const float* __restrict q,
        const float* __restrict y,
        size_t d) {
    if constexpr (IsL2) {
        return fvec_L2sqr<SL>(q, y, d);
    } else {
        return fvec_inner_product<SL>(q, y, d);
    }
}

template <bool IsL2>
FAISS_ALWAYS_INLINE void search_dist_4(
        const float* __restrict q,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        size_t d,
        float& d0,
        float& d1,
        float& d2,
        float& d3) {
    if constexpr (IsL2) {
        simd_l2_4(q, y0, y1, y2, y3, d, d0, d1, d2, d3);
    } else {
        simd_ip_4(q, y0, y1, y2, y3, d, d0, d1, d2, d3);
    }
}

/// Exact 3-stage monotonic progressive L2 evaluation for 4 candidates:
/// Stage 1: [0, d1), Stage 2: [d1, d2), Stage 3: [d2, d).
/// Prunes lanes >= prune_thr after Stage 1 and Stage 2 before reading
/// remaining cache lines from memory. Zero recall loss (exact squared L2).
FAISS_ALWAYS_INLINE uint32_t simd_l2_4_progressive3(
        const float* __restrict q,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        size_t d,
        size_t d1,
        size_t d2,
        float prune_thr,
        float out[4]) {
    float p[4];
    simd_l2_4(q, y0, y1, y2, y3, d1, p[0], p[1], p[2], p[3]);
    uint32_t mask = (static_cast<uint32_t>(p[0] < prune_thr) << 0) |
            (static_cast<uint32_t>(p[1] < prune_thr) << 1) |
            (static_cast<uint32_t>(p[2] < prune_thr) << 2) |
            (static_cast<uint32_t>(p[3] < prune_thr) << 3);
    if (mask == 0) {
        return 0;
    }
    const float* ys[4] = {y0, y1, y2, y3};
    const size_t seg2 = d2 - d1;
    if (mask == 15u) {
        float t[4];
        simd_l2_4(
                q + d1,
                y0 + d1,
                y1 + d1,
                y2 + d1,
                y3 + d1,
                seg2,
                t[0],
                t[1],
                t[2],
                t[3]);
        p[0] += t[0];
        p[1] += t[1];
        p[2] += t[2];
        p[3] += t[3];
        mask = (static_cast<uint32_t>(p[0] < prune_thr) << 0) |
                (static_cast<uint32_t>(p[1] < prune_thr) << 1) |
                (static_cast<uint32_t>(p[2] < prune_thr) << 2) |
                (static_cast<uint32_t>(p[3] < prune_thr) << 3);
    } else {
        uint32_t m = mask;
        uint32_t next_mask = 0;
        while (m) {
            int j = __builtin_ctz(m);
            m &= m - 1;
            p[j] += simd_l2_1(q + d1, ys[j] + d1, seg2);
            if (p[j] < prune_thr) {
                next_mask |= (1u << j);
            }
        }
        mask = next_mask;
    }
    if (mask == 0) {
        return 0;
    }
    const size_t seg3 = d - d2;
    if (mask == 15u) {
        float t[4];
        simd_l2_4(
                q + d2,
                y0 + d2,
                y1 + d2,
                y2 + d2,
                y3 + d2,
                seg3,
                t[0],
                t[1],
                t[2],
                t[3]);
        out[0] = p[0] + t[0];
        out[1] = p[1] + t[1];
        out[2] = p[2] + t[2];
        out[3] = p[3] + t[3];
        return 15u;
    }
    uint32_t m = mask;
    while (m) {
        int j = __builtin_ctz(m);
        m &= m - 1;
        out[j] = p[j] + simd_l2_1(q + d2, ys[j] + d2, seg3);
    }
    return mask;
}

// Transient per-call symmetric int8 scratch for batched L2 HNSW search.
// Allocated on entry to hnsw_flat_search_core and freed on return (zero
// persistent index memory). Stores ONE uint8 matrix (u8_codes) plus exact
// per-vector Cauchy-Schwarz metadata; every surviving candidate is rescored
// with exact FP32 L2sqr before entering the pool.
struct SearchInt8Scratch {
    size_t d = 0;
    size_t stride = 0;
    float eps_margin = 1e-4f;
    bool use_vnni = false;
    std::vector<float> mu;
    std::unique_ptr<uint8_t[]> u8_codes;
    std::unique_ptr<float[]> norm2;
    std::unique_ptr<float[]> norm;
    std::unique_ptr<float[]> scale_u8;
    std::unique_ptr<float[]> err_u8;

    void init(const float* xb, size_t ntotal, size_t d_in) {
        d = d_in;
        stride = (d + 63) & ~size_t(63);
        eps_margin = std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        use_vnni = hnsw_cpu_has_avx512_vnni();
#else
        use_vnni = false;
#endif
        mu.assign(d, 0.0f);
        const size_t ns_mu = std::min<size_t>(ntotal, 256);
        if (ns_mu >= 16) {
            for (size_t s = 0; s < ns_mu; ++s) {
                const float* xs = xb + s * d;
                for (size_t i = 0; i < d; ++i) {
                    mu[i] += xs[i];
                }
            }
            const float inv_ns = 1.0f / static_cast<float>(ns_mu);
            for (size_t i = 0; i < d; ++i) {
                mu[i] *= inv_ns;
            }
        }
        const bool has_mu = (ns_mu >= 16);

        u8_codes.reset(new uint8_t[ntotal * stride]);
        norm2.reset(new float[ntotal]);
        norm.reset(new float[ntotal]);
        scale_u8.reset(new float[ntotal]);
        err_u8.reset(new float[ntotal]);

        const float* mu_ptr = mu.data();
        uint8_t* codes_ptr = u8_codes.get();
        float* n2_ptr = norm2.get();
        float* n_ptr = norm.get();
        float* su_ptr = scale_u8.get();
        float* eu_ptr = err_u8.get();

#pragma omp parallel for schedule(static) if (ntotal >= 512)
        for (int64_t idx = 0; idx < static_cast<int64_t>(ntotal); ++idx) {
            const float* x_raw = xb + static_cast<size_t>(idx) * d;
            static thread_local std::vector<float> tls_xc;
            if (tls_xc.size() < d) {
                tls_xc.resize(d);
            }
            const float* x = x_raw;
            if (has_mu) {
                size_t i = 0;
#if defined(__AVX512F__)
                for (; i + 16 <= d; i += 16) {
                    _mm512_storeu_ps(
                            tls_xc.data() + i,
                            _mm512_sub_ps(
                                    _mm512_loadu_ps(x_raw + i),
                                    _mm512_loadu_ps(mu_ptr + i)));
                }
#elif defined(__AVX2__)
                for (; i + 8 <= d; i += 8) {
                    _mm256_storeu_ps(
                            tls_xc.data() + i,
                            _mm256_sub_ps(
                                    _mm256_loadu_ps(x_raw + i),
                                    _mm256_loadu_ps(mu_ptr + i)));
                }
#endif
                for (; i < d; ++i) {
                    tls_xc[i] = x_raw[i] - mu_ptr[i];
                }
                x = tls_xc.data();
            }

            float n2 = 0.0f;
            float max_abs = 0.0f;
            size_t i = 0;
#if defined(__AVX512F__)
            {
                const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
                __m512 vn2 = _mm512_setzero_ps();
                __m512 vmx = _mm512_setzero_ps();
                for (; i + 16 <= d; i += 16) {
                    const __m512 vx = _mm512_loadu_ps(x + i);
                    vn2 = _mm512_fmadd_ps(vx, vx, vn2);
                    const __m512 ax = _mm512_castsi512_ps(
                            _mm512_and_si512(_mm512_castps_si512(vx), abs_mask));
                    vmx = _mm512_max_ps(vmx, ax);
                }
                n2 = _mm512_reduce_add_ps(vn2);
                max_abs = _mm512_reduce_max_ps(vmx);
            }
#elif defined(__AVX2__)
            {
                const __m256 abs_mask = _mm256_castsi256_ps(
                        _mm256_set1_epi32(0x7fffffff));
                __m256 vn2 = _mm256_setzero_ps();
                __m256 vmx = _mm256_setzero_ps();
                for (; i + 8 <= d; i += 8) {
                    const __m256 vx = _mm256_loadu_ps(x + i);
                    vn2 = _mm256_fmadd_ps(vx, vx, vn2);
                    vmx = _mm256_max_ps(vmx, _mm256_and_ps(vx, abs_mask));
                }
                n2 = hsum8_avx2(vn2);
                __m128 m128 = _mm_max_ps(
                        _mm256_castps256_ps128(vmx),
                        _mm256_extractf128_ps(vmx, 1));
                m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
                max_abs = _mm_cvtss_f32(m128);
            }
#endif
            for (; i < d; ++i) {
                const float v = x[i];
                n2 += v * v;
                const float av = std::abs(v);
                if (av > max_abs) {
                    max_abs = av;
                }
            }
            n2_ptr[idx] = n2;
            n_ptr[idx] = std::sqrt(n2);

            uint8_t* u8 = codes_ptr + static_cast<size_t>(idx) * stride;
            if (d < stride) {
                std::memset(u8 + d, 128, stride - d);
            }
            if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
                std::memset(u8, 128, d);
                su_ptr[idx] = 0.0f;
                eu_ptr[idx] = std::isfinite(max_abs)
                        ? 0.0f
                        : std::numeric_limits<float>::infinity();
                continue;
            }

            const float su = max_abs / 127.0f;
            const float inv_su = 127.0f / max_abs;
            float eu2 = 0.0f;
            i = 0;
#if defined(__AVX512F__)
            {
                const __m512 v_inv = _mm512_set1_ps(inv_su);
                const __m512 v_su = _mm512_set1_ps(su);
                const __m512 v_lo = _mm512_set1_ps(-127.0f);
                const __m512 v_hi = _mm512_set1_ps(127.0f);
                const __m512i v_128 = _mm512_set1_epi32(128);
                __m512 v_eu2 = _mm512_setzero_ps();
                for (; i + 16 <= d; i += 16) {
                    const __m512 vx = _mm512_loadu_ps(x + i);
                    const __m512 sc = _mm512_min_ps(
                            _mm512_max_ps(_mm512_mul_ps(vx, v_inv), v_lo), v_hi);
                    const __m512i qi = _mm512_cvtps_epi32(sc);
                    const __m512 fq = _mm512_cvtepi32_ps(qi);
                    const __m512 diff = _mm512_fnmadd_ps(v_su, fq, vx);
                    v_eu2 = _mm512_fmadd_ps(diff, diff, v_eu2);
                    const __m128i b_u8 =
                            _mm512_cvtusepi32_epi8(_mm512_add_epi32(qi, v_128));
                    _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(u8 + i), b_u8);
                }
                eu2 = _mm512_reduce_add_ps(v_eu2);
            }
#elif defined(__AVX2__)
            {
                const __m256 v_inv = _mm256_set1_ps(inv_su);
                const __m256 v_su = _mm256_set1_ps(su);
                const __m256 v_lo = _mm256_set1_ps(-127.0f);
                const __m256 v_hi = _mm256_set1_ps(127.0f);
                const __m256i v_128 = _mm256_set1_epi32(128);
                __m256 v_eu2 = _mm256_setzero_ps();
                for (; i + 8 <= d; i += 8) {
                    const __m256 vx = _mm256_loadu_ps(x + i);
                    const __m256 sc = _mm256_min_ps(
                            _mm256_max_ps(_mm256_mul_ps(vx, v_inv), v_lo), v_hi);
                    const __m256i qi = _mm256_cvtps_epi32(sc);
                    const __m256 fq = _mm256_cvtepi32_ps(qi);
                    const __m256 diff = _mm256_fnmadd_ps(v_su, fq, vx);
                    v_eu2 = _mm256_fmadd_ps(diff, diff, v_eu2);
                    const __m256i qu = _mm256_add_epi32(qi, v_128);
                    const __m128i lo = _mm256_castsi256_si128(qu);
                    const __m128i hi = _mm256_extracti128_si256(qu, 1);
                    const __m128i p16 = _mm_packus_epi32(lo, hi);
                    const __m128i p8 = _mm_packus_epi16(p16, p16);
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(u8 + i), p8);
                }
                eu2 = hsum8_avx2(v_eu2);
            }
#endif
            for (; i < d; ++i) {
                int q = static_cast<int>(std::lrintf(x[i] * inv_su));
                q = std::max(-127, std::min(127, q));
                u8[i] = static_cast<uint8_t>(q + 128);
                const float diff = x[i] - su * static_cast<float>(q);
                eu2 += diff * diff;
            }
            su_ptr[idx] = su;
            eu_ptr[idx] = std::sqrt(eu2);
        }
    }

    void quantize_query(
            const float* __restrict q_raw,
            float* __restrict xc_buf,
            int8_t* __restrict q_i8,
            float& q_norm2,
            float& q_scale,
            float& q_err,
            float& q_wnorm,
            int32_t& q_sum) const {
        const float* mu_ptr = mu.data();
        float n2 = 0.0f;
        float max_abs = 0.0f;
        size_t i = 0;
#if defined(__AVX512F__)
        {
            const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
            __m512 vn2 = _mm512_setzero_ps();
            __m512 vmx = _mm512_setzero_ps();
            for (; i + 16 <= d; i += 16) {
                const __m512 vx = _mm512_sub_ps(
                        _mm512_loadu_ps(q_raw + i),
                        _mm512_loadu_ps(mu_ptr + i));
                _mm512_storeu_ps(xc_buf + i, vx);
                vn2 = _mm512_fmadd_ps(vx, vx, vn2);
                const __m512 ax = _mm512_castsi512_ps(
                        _mm512_and_si512(_mm512_castps_si512(vx), abs_mask));
                vmx = _mm512_max_ps(vmx, ax);
            }
            n2 = _mm512_reduce_add_ps(vn2);
            max_abs = _mm512_reduce_max_ps(vmx);
        }
#elif defined(__AVX2__)
        {
            const __m256 abs_mask = _mm256_castsi256_ps(
                    _mm256_set1_epi32(0x7fffffff));
            __m256 vn2 = _mm256_setzero_ps();
            __m256 vmx = _mm256_setzero_ps();
            for (; i + 8 <= d; i += 8) {
                const __m256 vx = _mm256_sub_ps(
                        _mm256_loadu_ps(q_raw + i),
                        _mm256_loadu_ps(mu_ptr + i));
                _mm256_storeu_ps(xc_buf + i, vx);
                vn2 = _mm256_fmadd_ps(vx, vx, vn2);
                vmx = _mm256_max_ps(vmx, _mm256_and_ps(vx, abs_mask));
            }
            n2 = hsum8_avx2(vn2);
            __m128 m128 = _mm_max_ps(
                    _mm256_castps256_ps128(vmx),
                    _mm256_extractf128_ps(vmx, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            max_abs = _mm_cvtss_f32(m128);
        }
#endif
        for (; i < d; ++i) {
            const float v = q_raw[i] - mu_ptr[i];
            xc_buf[i] = v;
            n2 += v * v;
            const float av = std::abs(v);
            if (av > max_abs) {
                max_abs = av;
            }
        }
        q_norm2 = n2;
        if (d < stride) {
            std::memset(q_i8 + d, 0, stride - d);
        }
        if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
            std::memset(q_i8, 0, d);
            q_scale = 0.0f;
            q_err = std::isfinite(max_abs)
                    ? 0.0f
                    : std::numeric_limits<float>::infinity();
            q_wnorm = 0.0f;
            q_sum = 0;
            return;
        }
        const float qmax_f = use_vnni ? 127.0f : 63.0f;
        const int qmax_i = use_vnni ? 127 : 63;
        const float si = max_abs / qmax_f;
        const float inv_si = qmax_f / max_abs;
        float ei2 = 0.0f, wn2 = 0.0f;
        int32_t sw = 0;
        size_t j = 0;
#if defined(__AVX512F__)
        {
            const __m512 v_inv = _mm512_set1_ps(inv_si);
            const __m512 v_si = _mm512_set1_ps(si);
            const __m512 v_lo = _mm512_set1_ps(-qmax_f);
            const __m512 v_hi = _mm512_set1_ps(qmax_f);
            __m512 v_ei2 = _mm512_setzero_ps();
            __m512 v_wn2 = _mm512_setzero_ps();
            __m512i v_sw = _mm512_setzero_si512();
            for (; j + 16 <= d; j += 16) {
                const __m512 vx = _mm512_loadu_ps(xc_buf + j);
                const __m512 sc = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(vx, v_inv), v_lo), v_hi);
                const __m512i qi = _mm512_cvtps_epi32(sc);
                const __m512 fq = _mm512_cvtepi32_ps(qi);
                const __m512 diff = _mm512_fnmadd_ps(v_si, fq, vx);
                v_ei2 = _mm512_fmadd_ps(diff, diff, v_ei2);
                v_wn2 = _mm512_fmadd_ps(fq, fq, v_wn2);
                v_sw = _mm512_add_epi32(v_sw, qi);
                _mm_storeu_si128(
                        reinterpret_cast<__m128i*>(q_i8 + j),
                        _mm512_cvtsepi32_epi8(qi));
            }
            ei2 = _mm512_reduce_add_ps(v_ei2);
            wn2 = _mm512_reduce_add_ps(v_wn2);
            sw = _mm512_reduce_add_epi32(v_sw);
        }
#elif defined(__AVX2__)
        {
            const __m256 v_inv = _mm256_set1_ps(inv_si);
            const __m256 v_si = _mm256_set1_ps(si);
            const __m256 v_lo = _mm256_set1_ps(-qmax_f);
            const __m256 v_hi = _mm256_set1_ps(qmax_f);
            __m256 v_ei2 = _mm256_setzero_ps();
            __m256 v_wn2 = _mm256_setzero_ps();
            __m256i v_sw = _mm256_setzero_si256();
            for (; j + 8 <= d; j += 8) {
                const __m256 vx = _mm256_loadu_ps(xc_buf + j);
                const __m256 sc = _mm256_min_ps(
                        _mm256_max_ps(_mm256_mul_ps(vx, v_inv), v_lo), v_hi);
                const __m256i qi = _mm256_cvtps_epi32(sc);
                const __m256 fq = _mm256_cvtepi32_ps(qi);
                const __m256 diff = _mm256_fnmadd_ps(v_si, fq, vx);
                v_ei2 = _mm256_fmadd_ps(diff, diff, v_ei2);
                v_wn2 = _mm256_fmadd_ps(fq, fq, v_wn2);
                v_sw = _mm256_add_epi32(v_sw, qi);
                const __m128i lo = _mm256_castsi256_si128(qi);
                const __m128i hi = _mm256_extracti128_si256(qi, 1);
                const __m128i p16 = _mm_packs_epi32(lo, hi);
                const __m128i p8 = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(q_i8 + j), p8);
            }
            ei2 = hsum8_avx2(v_ei2);
            wn2 = hsum8_avx2(v_wn2);
            sw = hsum8_epi32_avx2(v_sw);
        }
#endif
        for (; j < d; ++j) {
            int q = static_cast<int>(std::lrintf(xc_buf[j] * inv_si));
            q = std::max(-qmax_i, std::min(qmax_i, q));
            q_i8[j] = static_cast<int8_t>(q);
            sw += q;
            const float fq = static_cast<float>(q);
            wn2 += fq * fq;
            const float diff = xc_buf[j] - si * fq;
            ei2 += diff * diff;
        }
        q_scale = si;
        q_err = std::sqrt(ei2);
        q_wnorm = si * std::sqrt(wn2);
        q_sum = sw;
    }

    FAISS_ALWAYS_INLINE void dot4_u8i8(
            const int8_t* q_i8,
            storage_idx_t v0,
            storage_idx_t v1,
            storage_idx_t v2,
            storage_idx_t v3,
            int32_t out[4]) const {
        const uint8_t* y0 = u8_codes.get() + static_cast<size_t>(v0) * stride;
        const uint8_t* y1 = u8_codes.get() + static_cast<size_t>(v1) * stride;
        const uint8_t* y2 = u8_codes.get() + static_cast<size_t>(v2) * stride;
        const uint8_t* y3 = u8_codes.get() + static_cast<size_t>(v3) * stride;
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        if (use_vnni) {
            simd_dot_u8_i8_4_vnni(q_i8, y0, y1, y2, y3, d, out);
            return;
        }
#endif
        simd_dot_u8_i8_4_fallback(q_i8, y0, y1, y2, y3, d, out);
    }

    FAISS_ALWAYS_INLINE int32_t
    dot1_u8i8(const int8_t* q_i8, storage_idx_t v0) const {
        const uint8_t* y0 = u8_codes.get() + static_cast<size_t>(v0) * stride;
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        if (use_vnni) {
            return simd_dot_u8_i8_1_vnni(q_i8, y0, d);
        }
#endif
        return simd_dot_u8_i8_1_fallback(q_i8, y0, d);
    }

    FAISS_ALWAYS_INLINE float lower_bound(
            float q_norm2,
            float q_scale,
            float q_err,
            float q_wnorm,
            int32_t q_sum,
            storage_idx_t vid,
            int32_t raw_dot) const {
        const float nsum = q_norm2 + norm2[vid];
        if (nsum < 1e-30f || !std::isfinite(nsum)) {
            return -std::numeric_limits<float>::infinity();
        }
        const float dot_hat = q_scale * scale_u8[vid] *
                static_cast<float>(raw_dot - 128 * q_sum);
        const float margin =
                2.0f * (q_err * norm[vid] + q_wnorm * err_u8[vid]) +
                eps_margin * nsum;
        const float lb = nsum - 2.0f * dot_hat - margin;
        return std::isfinite(lb) ? lb : -std::numeric_limits<float>::infinity();
    }
};

template <SIMDLevel SL, bool IsL2>
void hnsw_flat_search_core(
        const HNSW& hnsw,
        const float* xb,
        size_t ntotal,
        size_t d,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int efSearch,
        bool do_dis_check) {
    const int ef = std::max<int>(efSearch, static_cast<int>(k));
    const storage_idx_t* __restrict neigh_base = hnsw.neighbors.data();
    const size_t* __restrict offsets = hnsw.offsets.data();
    const size_t M0 = hnsw.cum_nneighbor_per_level[1];
    const size_t M0_bytes = M0 * sizeof(storage_idx_t);
    const size_t nwords = (ntotal + 63) >> 6;

    // 3-stage exact monotonic L2 early-exit boundaries (multiples of 32 floats)
    const bool use_search_i8 = IsL2 && d >= 64 && n >= 128 &&
            static_cast<uint64_t>(n) * static_cast<uint64_t>(ef) >=
                    4 * ntotal &&
            ntotal * d <= (64ULL << 20);
    SearchInt8Scratch si8;
    if (use_search_i8) {
        si8.init(xb, ntotal, d);
    }
    const uint8_t* __restrict si8_codes =
            use_search_i8 ? si8.u8_codes.get() : nullptr;
    const size_t si8_stride = use_search_i8 ? si8.stride : 0;

    const bool use_prog3 = IsL2 && !use_search_i8 && d >= 192;
    const size_t d1 = use_prog3 ? ((d / 3) & ~size_t(31)) : d;
    const size_t d2 = use_prog3 ? (((2 * d) / 3) & ~size_t(31)) : d;
    const size_t pref_bytes = use_prog3 ? (d1 * sizeof(float)) : size_t(512);
    const size_t full_pref_bytes = std::min<size_t>(d * sizeof(float), size_t(2048));

    size_t n1 = 0, n2 = 0, ndis_tot = 0, nhops_tot = 0;

    idx_t check_period = InterruptCallback::get_period_hint(
            hnsw.max_level * static_cast<int>(d) * efSearch);
    check_period *= omp_get_max_threads();

    constexpr int Q = 4;

    enum class SlotState : uint8_t {
        SCAN_VT,
        EVAL_BATCH,
        DONE,
    };

    struct QuerySlot {
        idx_t qidx = 0;
        const float* q = nullptr;
        SearchCandidatePool<IsL2> pool;
        SearchVisitedBitset vt;
        std::vector<storage_idx_t> unvis;
        std::vector<int8_t> q_i8;
        float q_norm2 = 0.0f;
        float q_scale = 0.0f;
        float q_err = 0.0f;
        float q_wnorm = 0.0f;
        int32_t q_sum = 0;
        const storage_idx_t* nb_ptr = nullptr;
        int n_unvis = 0;
        int u_pos = 0;
        int nstep = 0;
        uint16_t prog_tested = 0;
        uint16_t prog_pruned = 0;
        uint8_t prog_active = 0;
        SlotState state = SlotState::DONE;
    };

    struct ThreadScratch {
        QuerySlot slots[Q];
        std::vector<float> q_xc;
    };

    std::vector<storage_idx_t> p1_nearest;
    std::vector<float> p1_dnearest;
    std::vector<idx_t> q_order;
    std::vector<int8_t> all_q_i8;
    std::vector<float> all_q_norm2, all_q_scale, all_q_err, all_q_wnorm;
    std::vector<int32_t> all_q_sum;
    if (use_search_i8) {
        all_q_i8.resize(static_cast<size_t>(n) * si8_stride);
        all_q_norm2.resize(static_cast<size_t>(n));
        all_q_scale.resize(static_cast<size_t>(n));
        all_q_err.resize(static_cast<size_t>(n));
        all_q_wnorm.resize(static_cast<size_t>(n));
        all_q_sum.resize(static_cast<size_t>(n));
        int8_t* aq_i8 = all_q_i8.data();
        float* aq_n2 = all_q_norm2.data();
        float* aq_sc = all_q_scale.data();
        float* aq_er = all_q_err.data();
        float* aq_wn = all_q_wnorm.data();
        int32_t* aq_sm = all_q_sum.data();
#pragma omp parallel for schedule(static) if (n >= 64)
        for (int64_t qi = 0; qi < n; ++qi) {
            static thread_local std::vector<float> tls_qxc;
            if (tls_qxc.size() < d) {
                tls_qxc.resize(d);
            }
            si8.quantize_query(
                    x + static_cast<size_t>(qi) * d,
                    tls_qxc.data(),
                    aq_i8 + static_cast<size_t>(qi) * si8_stride,
                    aq_n2[qi],
                    aq_sc[qi],
                    aq_er[qi],
                    aq_wn[qi],
                    aq_sm[qi]);
        }
    }
    const int8_t* __restrict all_q_i8_ptr =
            use_search_i8 ? all_q_i8.data() : nullptr;

    for (idx_t i0 = 0; i0 < n; i0 += check_period) {
        const idx_t i1 = std::min(i0 + check_period, n);
        const idx_t n_sub = i1 - i0;
        const idx_t n_batches = (n_sub + Q - 1) / Q;
        const bool do_l0_sort = (n_sub >= 32 && hnsw.max_level >= 1);
        if (do_l0_sort) {
            p1_nearest.resize(static_cast<size_t>(n_sub));
            p1_dnearest.resize(static_cast<size_t>(n_sub));
            q_order.resize(static_cast<size_t>(n_sub));
        }

#pragma omp parallel if (n_sub > 1)
        {
            static thread_local ThreadScratch tls;
            QuerySlot* slots = tls.slots;
            for (int s = 0; s < Q; ++s) {
                slots[s].pool.reset(ef);
                slots[s].vt.init(ntotal);
                if (slots[s].unvis.size() < M0 + 1) {
                    slots[s].unvis.resize(M0 + 1);
                }
            }

            size_t loc_n1 = 0, loc_n2 = 0, loc_ndis = 0, loc_nhops = 0;

            auto upper_descent = [&](idx_t qidx,
                                     const float* q_ptr,
                                     storage_idx_t& nearest,
                                     float& d_nearest) {
                nearest = hnsw.entry_point;
                d_nearest = search_dist_1<SL, IsL2>(
                        q_ptr, xb + static_cast<size_t>(nearest) * d, d);
                const int8_t* qi8 = use_search_i8
                        ? (all_q_i8_ptr + static_cast<size_t>(qidx) * si8_stride)
                        : nullptr;
                const float qn2 = use_search_i8 ? all_q_norm2[qidx] : 0.0f;
                const float qsc = use_search_i8 ? all_q_scale[qidx] : 0.0f;
                const float qer = use_search_i8 ? all_q_err[qidx] : 0.0f;
                const float qwn = use_search_i8 ? all_q_wnorm[qidx] : 0.0f;
                const int32_t qsm = use_search_i8 ? all_q_sum[qidx] : 0;
                for (int level = hnsw.max_level; level >= 1; --level) {
                    for (;;) {
                        storage_idx_t prev_nearest = nearest;
                        size_t begin, end;
                        hnsw.neighbor_range(nearest, level, &begin, &end);

                        size_t ndis_lvl = 0;
                        storage_idx_t buf[4];
                        int nb_cnt = 0;
                        for (size_t j = begin; j < end; ++j) {
                            storage_idx_t v = neigh_base[j];
                            if (v < 0) {
                                break;
                            }
                            ++ndis_lvl;
                            buf[nb_cnt++] = v;
                            if (nb_cnt == 4) {
                                if constexpr (IsL2) {
                                    if (use_search_i8) {
                                        int32_t dots[4];
                                        si8.dot4_u8i8(
                                                qi8,
                                                buf[0],
                                                buf[1],
                                                buf[2],
                                                buf[3],
                                                dots);
                                        for (int u = 0; u < 4; ++u) {
                                            const float lb = si8.lower_bound(
                                                    qn2,
                                                    qsc,
                                                    qer,
                                                    qwn,
                                                    qsm,
                                                    buf[u],
                                                    dots[u]);
                                            if (!(lb >= d_nearest)) {
                                                const float dis = simd_l2_1(
                                                        q_ptr,
                                                        xb +
                                                                static_cast<
                                                                        size_t>(
                                                                        buf[u]) *
                                                                        d,
                                                        d);
                                                if (dis < d_nearest) {
                                                    nearest = buf[u];
                                                    d_nearest = dis;
                                                }
                                            }
                                        }
                                        nb_cnt = 0;
                                        continue;
                                    }
                                }
                                float ds[4];
                                search_dist_4<IsL2>(
                                        q_ptr,
                                        xb + static_cast<size_t>(buf[0]) * d,
                                        xb + static_cast<size_t>(buf[1]) * d,
                                        xb + static_cast<size_t>(buf[2]) * d,
                                        xb + static_cast<size_t>(buf[3]) * d,
                                        d,
                                        ds[0],
                                        ds[1],
                                        ds[2],
                                        ds[3]);
                                for (int u = 0; u < 4; ++u) {
                                    if (SearchCandidatePool<IsL2>::better(
                                                ds[u], d_nearest)) {
                                        nearest = buf[u];
                                        d_nearest = ds[u];
                                    }
                                }
                                nb_cnt = 0;
                            }
                        }
                        for (int u = 0; u < nb_cnt; ++u) {
                            if constexpr (IsL2) {
                                if (use_search_i8) {
                                    const int32_t dot =
                                            si8.dot1_u8i8(qi8, buf[u]);
                                    const float lb = si8.lower_bound(
                                            qn2,
                                            qsc,
                                            qer,
                                            qwn,
                                            qsm,
                                            buf[u],
                                            dot);
                                    if (lb >= d_nearest) {
                                        continue;
                                    }
                                }
                            }
                            float dis = search_dist_1<SL, IsL2>(
                                    q_ptr,
                                    xb + static_cast<size_t>(buf[u]) * d,
                                    d);
                            if (SearchCandidatePool<IsL2>::better(
                                        dis, d_nearest)) {
                                nearest = buf[u];
                                d_nearest = dis;
                            }
                        }

                        loc_ndis += ndis_lvl;
                        loc_nhops += 1;
                        if (nearest == prev_nearest) {
                            break;
                        }
                    }
                }
            };

            if (do_l0_sort) {
                // Phase 1: upper-level greedy descent for all queries in chunk
#pragma omp for schedule(static)
                for (idx_t qi = 0; qi < n_sub; ++qi) {
                    storage_idx_t near_id = 0;
                    float near_d = 0.0f;
                    upper_descent(
                            i0 + qi,
                            x + static_cast<size_t>(i0 + qi) * d,
                            near_id,
                            near_d);
                    p1_nearest[static_cast<size_t>(qi)] = near_id;
                    p1_dnearest[static_cast<size_t>(qi)] = near_d;
                    q_order[static_cast<size_t>(qi)] = qi;
                }
#pragma omp single
                {
                    // Sort queries by Level-0 entry node for L2/L3 locality
                    std::sort(
                            q_order.begin(),
                            q_order.end(),
                            [&](idx_t a, idx_t b) {
                                return p1_nearest[static_cast<size_t>(a)] <
                                        p1_nearest[static_cast<size_t>(b)];
                            });
                }
            }

            auto write_slot_results = [&](const QuerySlot& slot) {
                float* __restrict d_out = distances + slot.qidx * k;
                idx_t* __restrict l_out = labels + slot.qidx * k;
                const int ncopy =
                        std::min<int>(static_cast<int>(k), slot.pool.sz);
                for (int j = 0; j < ncopy; ++j) {
                    d_out[j] = slot.pool.entries[j].dis;
                    const storage_idx_t raw_id = slot.pool.entries[j].id;
                    l_out[j] = (raw_id < 0) ? static_cast<idx_t>(~raw_id)
                                            : static_cast<idx_t>(raw_id);
                }
                for (int j = ncopy; j < k; ++j) {
                    d_out[j] = SearchCandidatePool<IsL2>::worst_val();
                    l_out[j] = -1;
                }
            };

            auto pop_and_prefetch_nb = [&](QuerySlot& slot) -> bool {
                float d0 = 0.0f;
                int pop_idx = 0;
                const storage_idx_t v0 = slot.pool.pop_min(d0, pop_idx);
                if (v0 < 0) {
                    loc_n1 += 1;
                    loc_n2 += 1;
                    loc_nhops += slot.nstep;
                    write_slot_results(slot);
                    slot.state = SlotState::DONE;
                    return false;
                }
                if (do_dis_check && slot.pool.sz > efSearch &&
                    slot.pool.count_below_at_least(d0, pop_idx, efSearch)) {
                    loc_n1 += 1;
                    if (!slot.pool.has_unexpanded()) {
                        loc_n2 += 1;
                    }
                    loc_nhops += slot.nstep;
                    write_slot_results(slot);
                    slot.state = SlotState::DONE;
                    return false;
                }
                const storage_idx_t* nb =
                        neigh_base + offsets[static_cast<size_t>(v0)];
                slot.nb_ptr = nb;
                const char* nbp = reinterpret_cast<const char*>(nb);
                for (size_t off = 0; off < M0_bytes; off += 64) {
                    prefetch_L1(nbp + off);
                }
                slot.state = SlotState::SCAN_VT;
                return true;
            };

            auto finish_hop = [&](QuerySlot& slot, int& active) {
                slot.nstep += 1;
                if (!do_dis_check && slot.nstep > efSearch) {
                    loc_n1 += 1;
                    if (!slot.pool.has_unexpanded()) {
                        loc_n2 += 1;
                    }
                    loc_nhops += slot.nstep;
                    write_slot_results(slot);
                    slot.state = SlotState::DONE;
                    --active;
                } else if (!pop_and_prefetch_nb(slot)) {
                    --active;
                }
            };

#pragma omp for schedule(dynamic, 1) nowait
            for (idx_t b = 0; b < n_batches; ++b) {
                const idx_t pos0 = b * Q;
                const int bsize =
                        static_cast<int>(std::min<idx_t>(Q, n_sub - pos0));

                int active = 0;
                for (int s = 0; s < bsize; ++s) {
                    QuerySlot& slot = slots[s];
                    const idx_t local_qi = do_l0_sort
                            ? q_order[static_cast<size_t>(pos0 + s)]
                            : (pos0 + s);
                    slot.qidx = i0 + local_qi;
                    slot.q = x + static_cast<size_t>(slot.qidx) * d;
                    if (use_search_i8) {
                        slot.q_norm2 = all_q_norm2[slot.qidx];
                        slot.q_scale = all_q_scale[slot.qidx];
                        slot.q_err = all_q_err[slot.qidx];
                        slot.q_wnorm = all_q_wnorm[slot.qidx];
                        slot.q_sum = all_q_sum[slot.qidx];
                    }
                    slot.pool.reset(ef);
                    slot.vt.clear(nwords);
                    slot.n_unvis = 0;
                    slot.u_pos = 0;
                    slot.nstep = 0;
                    slot.prog_tested = 0;
                    slot.prog_pruned = 0;
                    slot.prog_active = use_prog3 ? 1 : 0;

                    storage_idx_t nearest = 0;
                    float d_nearest = 0.0f;
                    if (do_l0_sort) {
                        nearest = p1_nearest[static_cast<size_t>(local_qi)];
                        d_nearest = p1_dnearest[static_cast<size_t>(local_qi)];
                    } else {
                        upper_descent(slot.qidx, slot.q, nearest, d_nearest);
                    }

                    slot.pool.push(nearest, d_nearest);
                    slot.vt.set(nearest);
                    if (pop_and_prefetch_nb(slot)) {
                        ++active;
                    }
                }

                while (active > 0) {
                    for (int s = 0; s < bsize; ++s) {
                        QuerySlot& slot = slots[s];
                        if (slot.state == SlotState::DONE) {
                            continue;
                        }
                        if (slot.state == SlotState::SCAN_VT) {
                            const storage_idx_t* __restrict nb = slot.nb_ptr;
                            storage_idx_t* __restrict unvis = slot.unvis.data();
                            uint64_t* __restrict words = slot.vt.words.data();
                            auto& touched = slot.vt.touched;
                            int nu = 0;
                            for (size_t j = 0; j < M0; ++j) {
                                const storage_idx_t v1 = nb[j];
                                if (v1 < 0) {
                                    break;
                                }
                                const uint32_t w =
                                        static_cast<uint32_t>(v1) >> 6;
                                const uint64_t mask = uint64_t(1) << (v1 & 63);
                                const uint64_t prev = words[w];
                                if ((prev & mask) == 0) {
                                    if (prev == 0) {
                                        touched.push_back(w);
                                    }
                                    words[w] = prev | mask;
                                    unvis[nu++] = v1;
                                }
                            }
                            if (nu == 0) {
                                finish_hop(slot, active);
                            } else {
                                slot.n_unvis = nu;
                                slot.u_pos = 0;
                                const bool slot_use_prog =
                                        (slot.prog_active != 0) &&
                                        (slot.pool.sz == ef);
                                const size_t slot_pref_bytes = slot_use_prog
                                        ? pref_bytes
                                        : full_pref_bytes;
                                const int npref = std::min(4, nu);
                                if (use_search_i8) {
                                    for (int p = 0; p < npref; ++p) {
                                        const char* cp = reinterpret_cast<
                                                const char*>(
                                                si8_codes +
                                                static_cast<size_t>(unvis[p]) *
                                                        si8_stride);
                                        for (size_t off = 0; off < si8_stride;
                                             off += 64) {
                                            prefetch_L1(cp + off);
                                        }
                                    }
                                } else {
                                    for (int p = 0; p < npref; ++p) {
                                        search_prefetch_vec(
                                                xb +
                                                        static_cast<size_t>(
                                                                unvis[p]) *
                                                                d,
                                                d,
                                                slot_pref_bytes);
                                    }
                                }
                                slot.state = SlotState::EVAL_BATCH;
                            }
                        } else {
                            // State::EVAL_BATCH
                            const storage_idx_t* __restrict ids =
                                    slot.unvis.data();
                            const int total = slot.n_unvis;
                            const int u = slot.u_pos;
                            const int rem = total - u;
                            const int cnt = std::min(4, rem);
                            const bool slot_use_prog =
                                    (slot.prog_active != 0) &&
                                    (slot.pool.sz == ef);
                            const size_t slot_pref_bytes = slot_use_prog
                                    ? pref_bytes
                                    : full_pref_bytes;

                            if (u + 4 < total) {
                                const int p_end = std::min(u + 8, total);
                                if (use_search_i8) {
                                    for (int p = u + 4; p < p_end; ++p) {
                                        const char* cp = reinterpret_cast<
                                                const char*>(
                                                si8_codes +
                                                static_cast<size_t>(ids[p]) *
                                                        si8_stride);
                                        for (size_t off = 0; off < si8_stride;
                                             off += 64) {
                                            prefetch_L1(cp + off);
                                        }
                                    }
                                } else {
                                    for (int p = u + 4; p < p_end; ++p) {
                                        search_prefetch_vec(
                                                xb +
                                                        static_cast<size_t>(
                                                                ids[p]) *
                                                                d,
                                                d,
                                                slot_pref_bytes);
                                    }
                                }
                            }

                            if constexpr (IsL2) {
                                if (use_search_i8 && slot.pool.sz == ef) {
                                    const float thr =
                                            slot.pool.entries[ef - 1].dis;
                                    const int8_t* qi8 = all_q_i8_ptr +
                                            static_cast<size_t>(slot.qidx) *
                                                    si8_stride;
                                    if (cnt == 4) {
                                        int32_t dots[4];
                                        si8.dot4_u8i8(
                                                qi8,
                                                ids[u],
                                                ids[u + 1],
                                                ids[u + 2],
                                                ids[u + 3],
                                                dots);
                                        storage_idx_t pass[4];
                                        int np = 0;
                                        for (int j = 0; j < 4; ++j) {
                                            const float lb = si8.lower_bound(
                                                    slot.q_norm2,
                                                    slot.q_scale,
                                                    slot.q_err,
                                                    slot.q_wnorm,
                                                    slot.q_sum,
                                                    ids[u + j],
                                                    dots[j]);
                                            if (!(lb >= thr)) {
                                                pass[np++] = ids[u + j];
                                            }
                                        }
                                        if (np == 4) {
                                            float ds[4];
                                            simd_l2_4(
                                                    slot.q,
                                                    xb +
                                                            static_cast<size_t>(
                                                                    pass[0]) *
                                                                    d,
                                                    xb +
                                                            static_cast<size_t>(
                                                                    pass[1]) *
                                                                    d,
                                                    xb +
                                                            static_cast<size_t>(
                                                                    pass[2]) *
                                                                    d,
                                                    xb +
                                                            static_cast<size_t>(
                                                                    pass[3]) *
                                                                    d,
                                                    d,
                                                    ds[0],
                                                    ds[1],
                                                    ds[2],
                                                    ds[3]);
                                            for (int j = 0; j < 4; ++j) {
                                                slot.pool.push(pass[j], ds[j]);
                                            }
                                        } else {
                                            for (int j = 0; j < np; ++j) {
                                                const float dis = simd_l2_1(
                                                        slot.q,
                                                        xb +
                                                                static_cast<
                                                                        size_t>(
                                                                        pass[j]) *
                                                                        d,
                                                        d);
                                                slot.pool.push(pass[j], dis);
                                            }
                                        }
                                    } else {
                                        for (int j = 0; j < cnt; ++j) {
                                            const storage_idx_t vid =
                                                    ids[u + j];
                                            const int32_t dot =
                                                    si8.dot1_u8i8(qi8, vid);
                                            const float lb = si8.lower_bound(
                                                    slot.q_norm2,
                                                    slot.q_scale,
                                                    slot.q_err,
                                                    slot.q_wnorm,
                                                    slot.q_sum,
                                                    vid,
                                                    dot);
                                            if (!(lb >= thr)) {
                                                const float dis = simd_l2_1(
                                                        slot.q,
                                                        xb +
                                                                static_cast<
                                                                        size_t>(
                                                                        vid) *
                                                                        d,
                                                        d);
                                                slot.pool.push(vid, dis);
                                            }
                                        }
                                    }
                                    loc_ndis += static_cast<size_t>(cnt);
                                    slot.u_pos = u + cnt;
                                    if (slot.u_pos >= total) {
                                        finish_hop(slot, active);
                                    }
                                    continue;
                                }
                                const bool can_prog = slot_use_prog;
                                const float prune_thr = can_prog
                                        ? slot.pool.entries[ef - 1].dis *
                                                (1.0f + 1e-5f)
                                        : std::numeric_limits<float>::infinity();
                                if (cnt == 4) {
                                    if (can_prog) {
                                        float ds[4];
                                        uint32_t m = simd_l2_4_progressive3(
                                                slot.q,
                                                xb + static_cast<size_t>(ids[u]) *
                                                                d,
                                                xb + static_cast<size_t>(
                                                                ids[u + 1]) *
                                                                d,
                                                xb + static_cast<size_t>(
                                                                ids[u + 2]) *
                                                                d,
                                                xb + static_cast<size_t>(
                                                                ids[u + 3]) *
                                                                d,
                                                d,
                                                d1,
                                                d2,
                                                prune_thr,
                                                ds);
                                        if (slot.prog_tested < 32) {
                                            slot.prog_tested += 4;
                                            slot.prog_pruned += static_cast<
                                                    uint16_t>(
                                                    4 - __builtin_popcount(m));
                                            if (slot.prog_tested >= 32 &&
                                                slot.prog_pruned * 5 <
                                                        slot.prog_tested) {
                                                slot.prog_active = 0;
                                            }
                                        }
                                        while (m) {
                                            int j = __builtin_ctz(m);
                                            m &= m - 1;
                                            slot.pool.push(ids[u + j], ds[j]);
                                        }
                                    } else {
                                        float ds[4];
                                        simd_l2_4(
                                                slot.q,
                                                xb + static_cast<size_t>(ids[u]) *
                                                                d,
                                                xb + static_cast<size_t>(
                                                                ids[u + 1]) *
                                                                d,
                                                xb + static_cast<size_t>(
                                                                ids[u + 2]) *
                                                                d,
                                                xb + static_cast<size_t>(
                                                                ids[u + 3]) *
                                                                d,
                                                d,
                                                ds[0],
                                                ds[1],
                                                ds[2],
                                                ds[3]);
                                        for (int j = 0; j < 4; ++j) {
                                            slot.pool.push(ids[u + j], ds[j]);
                                        }
                                    }
                                } else {
                                    for (int j = 0; j < cnt; ++j) {
                                        const float* yj = xb +
                                                static_cast<size_t>(ids[u + j]) *
                                                        d;
                                        if (can_prog) {
                                            float pd = simd_l2_1(slot.q, yj, d1);
                                            if (pd < prune_thr) {
                                                pd += simd_l2_1(
                                                        slot.q + d1,
                                                        yj + d1,
                                                        d2 - d1);
                                                if (pd < prune_thr) {
                                                    pd += simd_l2_1(
                                                            slot.q + d2,
                                                            yj + d2,
                                                            d - d2);
                                                    slot.pool.push(
                                                            ids[u + j], pd);
                                                }
                                            }
                                        } else {
                                            float dis = search_dist_1<SL, true>(
                                                    slot.q, yj, d);
                                            slot.pool.push(ids[u + j], dis);
                                        }
                                    }
                                }
                            } else {
                                if (cnt == 4) {
                                    float ds[4];
                                    simd_ip_4(
                                            slot.q,
                                            xb + static_cast<size_t>(ids[u]) * d,
                                            xb + static_cast<size_t>(ids[u + 1]) *
                                                            d,
                                            xb + static_cast<size_t>(ids[u + 2]) *
                                                            d,
                                            xb + static_cast<size_t>(ids[u + 3]) *
                                                            d,
                                            d,
                                            ds[0],
                                            ds[1],
                                            ds[2],
                                            ds[3]);
                                    for (int j = 0; j < 4; ++j) {
                                        slot.pool.push(ids[u + j], ds[j]);
                                    }
                                } else {
                                    for (int j = 0; j < cnt; ++j) {
                                        float dis = search_dist_1<SL, false>(
                                                slot.q,
                                                xb + static_cast<size_t>(
                                                                ids[u + j]) *
                                                                d,
                                                d);
                                        slot.pool.push(ids[u + j], dis);
                                    }
                                }
                            }

                            loc_ndis += static_cast<size_t>(cnt);
                            slot.u_pos = u + cnt;

                            if (slot.u_pos >= total) {
                                finish_hop(slot, active);
                            }
                        }
                    }
                }
            }

            if (get_search_stats_enabled()) {
#pragma omp atomic
                n1 += loc_n1;
#pragma omp atomic
                n2 += loc_n2;
#pragma omp atomic
                ndis_tot += loc_ndis;
#pragma omp atomic
                nhops_tot += loc_nhops;
            }
        }
        InterruptCallback::check();
    }

    if (get_search_stats_enabled()) {
        hnsw_stats.combine_atomic({n1, n2, ndis_tot, nhops_tot});
    }
}

} // namespace hnsw_flat_detail
} // namespace

} // namespace faiss
