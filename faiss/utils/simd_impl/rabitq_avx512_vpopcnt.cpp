/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file rabitq_avx512_vpopcnt.cpp
 *
 * RaBitQ SIMD kernels specialized for SIMDLevel::AVX512_VPOPCNT.
 *
 * AVX-512 VPOPCNTDQ performs a per-lane 64-bit popcount in a single
 * instruction. It is available on CPUs including Ice Lake, Zen 4, and
 * Sapphire Rapids, independently of the other SPR-only extensions. This
 * replaces the multi-step shuffle-based popcount used by the generic
 * AVX-512 specialization in rabitq_avx512.cpp.
 *
 * Build / dispatch behavior:
 *   - faiss_avx512 (AVX-512 only, no SPR features): NOT compiled.
 *     The existing AVX512 specialization in rabitq_avx512.cpp is used.
 *   - faiss_avx512_spr: compiled alongside the full SPR specialization and
 *     selected through the SPR -> VPOPCNT fallback.
 *   - faiss with FAISS_OPT_LEVEL=dd (dynamic dispatch): compiled with
 *     -mavx512vpopcntdq as a per-file flag. Selected at runtime when
 *     the CPU exposes AVX512_VPOPCNTDQ.
 *
 * The floating-point multi-bit inner-product kernel does not benefit
 * from VPOPCNTDQ, so this TU forwards compute_inner_product<VPOPCNT> to
 * the AVX512 implementation to avoid duplicating that code path.
 */

#include <faiss/utils/popcount.h>
#include <faiss/utils/rabitq_simd.h>
#include <faiss/utils/simd_impl/x86_isa_caps.h>
#include <immintrin.h>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace faiss::rabitq {

// Forward declarations for the AVX512 specializations defined in
// rabitq_avx512.cpp. They live in the same TU group in supported builds, so
// we can reuse them as a tail handler / fallback. Declaring rather
// than redefining avoids ODR risk and keeps a single source of truth
// for the floating-point kernel.
template <>
uint64_t bitwise_and_dot_product<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);
template <>
uint64_t bitwise_xor_dot_product<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);
template <>
uint64_t popcount<SIMDLevel::AVX512>(const uint8_t* data, size_t size);
template <>
BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount<
        SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);

template <>
void bitwise_q4_batch_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results) {
    __m512i dots[4], pops[4];
    for (int i = 0; i < 4; ++i) {
        dots[i] = pops[i] = _mm512_setzero_si512();
    }
    for (size_t off = 0; off < size; off += 64) {
        const size_t count = std::min(size - off, size_t(64));
        const __mmask64 mask =
                count == 64 ? ~__mmask64(0) : (__mmask64(1) << count) - 1;
        __m512i x[4];
        for (int i = 0; i < 4; ++i) {
            x[i] = _mm512_maskz_loadu_epi8(mask, data[i] + off);
            pops[i] = _mm512_add_epi64(pops[i], _mm512_popcnt_epi64(x[i]));
        }
        for (int bit = 0; bit < 4; ++bit) {
            // Load each query plane once for four independent database codes.
            const __m512i q =
                    _mm512_maskz_loadu_epi8(mask, query + bit * size + off);
            for (int i = 0; i < 4; ++i) {
                const __m512i p =
                        _mm512_popcnt_epi64(_mm512_and_si512(q, x[i]));
                dots[i] = _mm512_add_epi64(dots[i], _mm512_slli_epi64(p, bit));
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        results[i] = {
                static_cast<uint64_t>(_mm512_reduce_add_epi64(dots[i])),
                static_cast<uint64_t>(_mm512_reduce_add_epi64(pops[i]))};
    }
}

template <>
void bitwise_q4_dots_compact<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query_planes,
        const uint8_t* compact_signs,
        size_t sign_stride,
        size_t list_size,
        uint32_t* dots_out) {
    if (sign_stride == 64) {
        const __m512i q0 = _mm512_loadu_si512(query_planes + 0);
        const __m512i q1 = _mm512_loadu_si512(query_planes + 64);
        const __m512i q2 = _mm512_loadu_si512(query_planes + 128);
        const __m512i q3 = _mm512_loadu_si512(query_planes + 192);
        size_t j = 0;
        for (; j + 4 <= list_size; j += 4) {
            const __m512i x0 = _mm512_loadu_si512(compact_signs + (j + 0) * 64);
            const __m512i x1 = _mm512_loadu_si512(compact_signs + (j + 1) * 64);
            const __m512i x2 = _mm512_loadu_si512(compact_signs + (j + 2) * 64);
            const __m512i x3 = _mm512_loadu_si512(compact_signs + (j + 3) * 64);

            __m512i s0 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x0));
            __m512i s1 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x1));
            __m512i s2 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x2));
            __m512i s3 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x3));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x0)), 1));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x1)), 1));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x2)), 1));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x3)), 1));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x0)), 2));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x1)), 2));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x2)), 2));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x3)), 2));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x0)), 3));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x1)), 3));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x2)), 3));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x3)), 3));

            dots_out[j + 0] = static_cast<uint32_t>(_mm512_reduce_add_epi64(s0));
            dots_out[j + 1] = static_cast<uint32_t>(_mm512_reduce_add_epi64(s1));
            dots_out[j + 2] = static_cast<uint32_t>(_mm512_reduce_add_epi64(s2));
            dots_out[j + 3] = static_cast<uint32_t>(_mm512_reduce_add_epi64(s3));
        }
        for (; j < list_size; ++j) {
            const __m512i x = _mm512_loadu_si512(compact_signs + j * 64);
            __m512i s = _mm512_popcnt_epi64(_mm512_and_si512(q0, x));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x)), 1));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x)), 2));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x)), 3));
            dots_out[j] = static_cast<uint32_t>(_mm512_reduce_add_epi64(s));
        }
        return;
    }

    for (size_t j = 0; j < list_size; ++j) {
        const uint8_t* xp = compact_signs + j * sign_stride;
        __m512i s = _mm512_setzero_si512();
        for (size_t off = 0; off < sign_stride; off += 64) {
            const __m512i x = _mm512_loadu_si512(xp + off);
            s = _mm512_add_epi64(
                    s,
                    _mm512_popcnt_epi64(_mm512_and_si512(
                            _mm512_loadu_si512(
                                    query_planes + 0 * sign_stride + off),
                            x)));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(
                                    _mm512_loadu_si512(
                                            query_planes + 1 * sign_stride +
                                            off),
                                    x)),
                            1));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(
                                    _mm512_loadu_si512(
                                            query_planes + 2 * sign_stride +
                                            off),
                                    x)),
                            2));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(
                                    _mm512_loadu_si512(
                                            query_planes + 3 * sign_stride +
                                            off),
                                    x)),
                            3));
        }
        dots_out[j] = static_cast<uint32_t>(_mm512_reduce_add_epi64(s));
    }
}

static inline __m128 hsum4_epi64_to_ps(
        __m512i a0,
        __m512i a1,
        __m512i a2,
        __m512i a3) {
    const __m256i r0 = _mm256_add_epi64(
            _mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
    const __m256i r1 = _mm256_add_epi64(
            _mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
    const __m256i r2 = _mm256_add_epi64(
            _mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
    const __m256i r3 = _mm256_add_epi64(
            _mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));
    const __m256i t01 = _mm256_add_epi64(
            _mm256_unpacklo_epi64(r0, r1), _mm256_unpackhi_epi64(r0, r1));
    const __m256i t23 = _mm256_add_epi64(
            _mm256_unpacklo_epi64(r2, r3), _mm256_unpackhi_epi64(r2, r3));
    const __m128i s01 = _mm_add_epi64(
            _mm256_castsi256_si128(t01), _mm256_extracti128_si256(t01, 1));
    const __m128i s23 = _mm_add_epi64(
            _mm256_castsi256_si128(t23), _mm256_extracti128_si256(t23, 1));
    const __m128 packed = _mm_shuffle_ps(
            _mm_castsi128_ps(s01),
            _mm_castsi128_ps(s23),
            _MM_SHUFFLE(2, 0, 2, 0));
    return _mm_cvtepi32_ps(_mm_castps_si128(packed));
}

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
        uint32_t* ref_out) {
    size_t nref = 0;
    const __m128 vc1 = _mm_set1_ps(c1);
    const __m128 vc2 = _mm_set1_ps(c2);
    const __m128 vc34 = _mm_set1_ps(c34);
    const __m128 vqrl2 = _mm_set1_ps(qr_l2);
    const __m128 vneg2 = _mm_set1_ps(-2.0f);
    const __m128 vgerr = _mm_set1_ps(g_error);
    const __m128 vzero = _mm_setzero_ps();
    const __m128 vthr = _mm_set1_ps(thresh);
    const __m128 vqrnip = _mm_set1_ps(qr_norm_ip);
    const __m128 vnhalf = _mm_set1_ps(-0.5f);

    auto eval_4 = [&](size_t j,
                      const float* f0,
                      const float* f1,
                      const float* f2,
                      const float* f3,
                      __m128 vdot,
                      __m128 vpop) {
        const __m128 fl2 = _mm_setr_ps(f0[0], f1[0], f2[0], f3[0]);
        const __m128 fdp = _mm_setr_ps(f0[1], f1[1], f2[1], f3[1]);
        const __m128 ferr = _mm_setr_ps(f0[2], f1[2], f2[2], f3[2]);
        const __m128 fdot =
                _mm_sub_ps(_mm_fmadd_ps(vc1, vdot, _mm_mul_ps(vc2, vpop)), vc34);
        const __m128 pre = _mm_fmadd_ps(
                _mm_mul_ps(vneg2, fdp), fdot, _mm_add_ps(fl2, vqrl2));
        int m;
        if (is_l2) {
            const __m128 est = _mm_max_ps(vzero, pre);
            const __m128 lb = _mm_max_ps(vzero, _mm_fnmadd_ps(ferr, vgerr, est));
            m = _mm_movemask_ps(_mm_cmplt_ps(lb, vthr));
        } else {
            const __m128 est = _mm_mul_ps(vnhalf, _mm_sub_ps(pre, vqrnip));
            const __m128 ub = _mm_fmadd_ps(ferr, vgerr, est);
            m = _mm_movemask_ps(_mm_cmpgt_ps(ub, vthr));
        }
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            ref_out[nref++] = static_cast<uint32_t>(j + static_cast<size_t>(b));
        }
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

        size_t j = 0;
        for (; j + 4 <= list_size; j += 4) {
            if (j + 8 <= list_size) {
                _mm_prefetch(
                        reinterpret_cast<const char*>(
                                codes + (j + 4) * code_size),
                        _MM_HINT_T0);
                _mm_prefetch(
                        reinterpret_cast<const char*>(
                                codes + (j + 5) * code_size),
                        _MM_HINT_T0);
                _mm_prefetch(
                        reinterpret_cast<const char*>(
                                codes + (j + 6) * code_size),
                        _MM_HINT_T0);
                _mm_prefetch(
                        reinterpret_cast<const char*>(
                                codes + (j + 7) * code_size),
                        _MM_HINT_T0);
            }
            const uint8_t* c0 = codes + (j + 0) * code_size;
            const uint8_t* c1p = codes + (j + 1) * code_size;
            const uint8_t* c2p = codes + (j + 2) * code_size;
            const uint8_t* c3p = codes + (j + 3) * code_size;

            const __m512i x0 = _mm512_maskz_loadu_epi8(smask, c0);
            const __m512i x1 = _mm512_maskz_loadu_epi8(smask, c1p);
            const __m512i x2 = _mm512_maskz_loadu_epi8(smask, c2p);
            const __m512i x3 = _mm512_maskz_loadu_epi8(smask, c3p);

            const __m512i p0 = _mm512_popcnt_epi64(x0);
            const __m512i p1 = _mm512_popcnt_epi64(x1);
            const __m512i p2 = _mm512_popcnt_epi64(x2);
            const __m512i p3 = _mm512_popcnt_epi64(x3);

            __m512i s0 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x0));
            __m512i s1 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x1));
            __m512i s2 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x2));
            __m512i s3 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x3));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x0)), 1));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x1)), 1));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x2)), 1));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x3)), 1));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x0)), 2));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x1)), 2));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x2)), 2));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x3)), 2));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x0)), 3));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x1)), 3));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x2)), 3));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x3)), 3));

            const __m128 vdot = hsum4_epi64_to_ps(s0, s1, s2, s3);
            const __m128 vpop = hsum4_epi64_to_ps(p0, p1, p2, p3);
            eval_4(j,
                   reinterpret_cast<const float*>(c0 + sign_bytes),
                   reinterpret_cast<const float*>(c1p + sign_bytes),
                   reinterpret_cast<const float*>(c2p + sign_bytes),
                   reinterpret_cast<const float*>(c3p + sign_bytes),
                   vdot,
                   vpop);
        }
        for (; j < list_size; ++j) {
            const uint8_t* c = codes + j * code_size;
            const __m512i x = _mm512_maskz_loadu_epi8(smask, c);
            const uint64_t pop =
                    static_cast<uint64_t>(_mm512_reduce_add_epi64(
                            _mm512_popcnt_epi64(x)));
            __m512i s = _mm512_popcnt_epi64(_mm512_and_si512(q0, x));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x)), 1));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x)), 2));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x)), 3));
            const uint64_t dot =
                    static_cast<uint64_t>(_mm512_reduce_add_epi64(s));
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

    // General sign_bytes > 64: chunked 64B VPOPCNTDQ, 4 codes at a time.
    size_t j = 0;
    for (; j + 4 <= list_size; j += 4) {
        const uint8_t* ptrs[4] = {
                codes + (j + 0) * code_size,
                codes + (j + 1) * code_size,
                codes + (j + 2) * code_size,
                codes + (j + 3) * code_size};
        BitwiseAndDotProductResult res[4];
        bitwise_q4_batch_4<SIMDLevel::AVX512_VPOPCNT>(
                query_planes, ptrs, sign_bytes, res);
        const __m128 vdot = _mm_setr_ps(
                static_cast<float>(res[0].dot_product),
                static_cast<float>(res[1].dot_product),
                static_cast<float>(res[2].dot_product),
                static_cast<float>(res[3].dot_product));
        const __m128 vpop = _mm_setr_ps(
                static_cast<float>(res[0].popcount),
                static_cast<float>(res[1].popcount),
                static_cast<float>(res[2].popcount),
                static_cast<float>(res[3].popcount));
        eval_4(j,
               reinterpret_cast<const float*>(ptrs[0] + sign_bytes),
               reinterpret_cast<const float*>(ptrs[1] + sign_bytes),
               reinterpret_cast<const float*>(ptrs[2] + sign_bytes),
               reinterpret_cast<const float*>(ptrs[3] + sign_bytes),
               vdot,
               vpop);
    }
    for (; j < list_size; ++j) {
        const uint8_t* c = codes + j * code_size;
        const auto res = bitwise_and_dot_product_with_popcount<
                SIMDLevel::AVX512_VPOPCNT>(query_planes, c, sign_bytes, 4);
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

namespace {

// 512-bit popcount using AVX-512 VPOPCNTDQ (vpopcntq).
// Single-instruction per-lane popcount on 8x uint64 lanes.
inline __m512i popcount_512_vpopcntdq(__m512i v) {
    return _mm512_popcnt_epi64(v);
}

// 256-bit popcount using AVX-512VL VPOPCNTDQ.
// Baseline AVX-512 includes AVX512VL, so VPOPCNTDQ is also available on
// 256-bit registers via _mm256_popcnt_epi64.
inline __m256i popcount_256_vpopcntdq(__m256i v) {
    return _mm256_popcnt_epi64(v);
}

// 128-bit popcount using AVX-512VL VPOPCNTDQ.
inline __m128i popcount_128_vpopcntdq(__m128i v) {
    return _mm_popcnt_epi64(v);
}

inline uint64_t reduce_add_256(__m256i v) {
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

inline uint64_t reduce_add_128(__m128i v) {
    alignas(16) uint64_t lanes[2];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), v);
    return lanes[0] + lanes[1];
}

} // namespace

template <>
uint64_t bitwise_and_dot_product<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;

    // 512-bit main loop: vpopcntq replaces the shuffle-based popcount,
    // halving the instruction count per iteration relative to AVX512.
    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(
                                query + j * size + offset));
                __m512i v_and = _mm512_and_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512_vpopcntdq(v_and);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                sum_512 = _mm512_add_epi64(sum_512, v_shifted);
            }
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }

    // 256-bit tail.
    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                                query + j * size + offset));
                __m256i v_and = _mm256_and_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256_vpopcntdq(v_and);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                sum_256 = _mm256_add_epi64(sum_256, v_shifted);
            }
        }
        sum += reduce_add_256(sum_256);
    }

    // 128-bit tail.
    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(
                            query + j * size + offset));
            __m128i v_and = _mm_and_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128_vpopcntdq(v_and);
            __m128i v_shifted = _mm_slli_epi64(v_popcnt, j);
            sum_128 = _mm_add_epi64(sum_128, v_shifted);
        }
    }
    sum += reduce_add_128(sum_128);

    // 64-bit scalar tail.
    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        for (size_t j = 0; j < qb; j++) {
            uint64_t qv;
            std::memcpy(&qv, query + j * size + offset, sizeof(qv));
            sum += static_cast<uint64_t>(popcount64(qv & yv)) << j;
        }
    }
    // Byte tail.
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            sum += static_cast<uint64_t>(popcount32(qv & yv)) << j;
        }
    }
    return sum;
}

template <>
BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount<
        SIMDLevel::AVX512_VPOPCNT>(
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
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            pop_512 = _mm512_add_epi64(pop_512, popcount_512_vpopcntdq(v_x));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(
                                query + j * size + offset));
                __m512i v_and = _mm512_and_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512_vpopcntdq(v_and);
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
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            pop_256 = _mm256_add_epi64(pop_256, popcount_256_vpopcntdq(v_x));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                                query + j * size + offset));
                __m256i v_and = _mm256_and_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256_vpopcntdq(v_and);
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
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        pop_128 = _mm_add_epi64(pop_128, popcount_128_vpopcntdq(v_x));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(
                            query + j * size + offset));
            __m128i v_and = _mm_and_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128_vpopcntdq(v_and);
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
            dot_product += static_cast<uint64_t>(popcount64(qv & yv)) << j;
        }
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        popcount_sum += popcount32(yv);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            dot_product += static_cast<uint64_t>(popcount32(qv & yv)) << j;
        }
    }
    return {dot_product, popcount_sum};
}

template <>
uint64_t bitwise_xor_dot_product<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;

    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(
                                query + j * size + offset));
                __m512i v_xor = _mm512_xor_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512_vpopcntdq(v_xor);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                sum_512 = _mm512_add_epi64(sum_512, v_shifted);
            }
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }

    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                                query + j * size + offset));
                __m256i v_xor = _mm256_xor_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256_vpopcntdq(v_xor);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                sum_256 = _mm256_add_epi64(sum_256, v_shifted);
            }
        }
        sum += reduce_add_256(sum_256);
    }

    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(
                            query + j * size + offset));
            __m128i v_xor = _mm_xor_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128_vpopcntdq(v_xor);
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
            sum += static_cast<uint64_t>(popcount64(qv ^ yv)) << j;
        }
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            sum += static_cast<uint64_t>(popcount32(qv ^ yv)) << j;
        }
    }
    return sum;
}

template <>
uint64_t popcount<SIMDLevel::AVX512_VPOPCNT>(const uint8_t* data, size_t size) {
    uint64_t sum = 0;
    size_t offset = 0;

    if (offset + 512 / 8 <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (size_t end; (end = offset + 512 / 8) <= size; offset = end) {
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            __m512i v_popcnt = popcount_512_vpopcntdq(v_x);
            sum_512 = _mm512_add_epi64(sum_512, v_popcnt);
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }

    if (offset + 256 / 8 <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (size_t end; (end = offset + 256 / 8) <= size; offset = end) {
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            __m256i v_popcnt = popcount_256_vpopcntdq(v_x);
            sum_256 = _mm256_add_epi64(sum_256, v_popcnt);
        }
        sum += reduce_add_256(sum_256);
    }

    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        sum_128 = _mm_add_epi64(sum_128, popcount_128_vpopcntdq(v_x));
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

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

// Forward-declare the AVX512 floating-point inner-product kernel.
// VPOPCNTDQ does not help this kernel (it operates on FP32), so we
// reuse the AVX512 implementation rather than duplicate it.
template <>
float compute_inner_product<SIMDLevel::AVX512>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb);

template <>
float compute_inner_product<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    return compute_inner_product<SIMDLevel::AVX512>(
            sign_bits, ex_code, rotated_q, d, ex_bits, cb);
}

template <>
void compute_ip_3exbit_batch_4<SIMDLevel::AVX512>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out);

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx512vbmi,avx512bw,avx512vl,avx512f"))) void
compute_ip_3exbit_batch_4_vbmi(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out) {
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
    const __m512i eight = _mm512_set1_epi16(8);

    const uint8_t* sptrs_loc[4] = {
            sign_ptrs[0], sign_ptrs[1], sign_ptrs[2], sign_ptrs[3]};
    const uint8_t* eptrs_loc[4] = {
            ex_ptrs[0], ex_ptrs[1], ex_ptrs[2], ex_ptrs[3]};

    __m512 q_sum_v = _mm512_setzero_ps();
    __m512 accs[4] = {
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps()};

    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        const __m512 rq_lo = _mm512_loadu_ps(rotated_q + i);
        const __m512 rq_hi = _mm512_loadu_ps(rotated_q + i + 16);
        q_sum_v = _mm512_add_ps(q_sum_v, _mm512_add_ps(rq_lo, rq_hi));
        const size_t boff = i >> 3;
        const size_t eoff = boff * 3;
        const bool safe16 = (i + 32 < d);
        for (int u = 0; u < 4; ++u) {
            const uint8_t* ep = eptrs_loc[u] + eoff;
            __m128i load12;
            if (safe16) {
                load12 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep));
            } else {
                alignas(16) uint8_t tmp[16] = {};
                std::memcpy(tmp, ep, 12);
                load12 = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
            }
            const __m512i raw = _mm512_castsi128_si512(load12);
            const __m512i ex16 = _mm512_and_si512(
                    _mm512_srlv_epi16(
                            _mm512_permutexvar_epi8(idx64, raw), shifts32),
                    mask7);
            uint32_t sb32;
            std::memcpy(&sb32, sptrs_loc[u] + boff, sizeof(sb32));
            const __m512i code16 = _mm512_or_si512(
                    ex16,
                    _mm512_maskz_mov_epi16(static_cast<__mmask32>(sb32), eight));
            const __m512 f_lo = _mm512_cvtepi32_ps(
                    _mm512_cvtepu16_epi32(_mm512_castsi512_si256(code16)));
            const __m512 f_hi = _mm512_cvtepi32_ps(
                    _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(code16, 1)));
            accs[u] = _mm512_fmadd_ps(rq_lo, f_lo, accs[u]);
            accs[u] = _mm512_fmadd_ps(rq_hi, f_hi, accs[u]);
        }
    }

    float q_sum = _mm512_reduce_add_ps(q_sum_v);
    float res[4] = {
            _mm512_reduce_add_ps(accs[0]),
            _mm512_reduce_add_ps(accs[1]),
            _mm512_reduce_add_ps(accs[2]),
            _mm512_reduce_add_ps(accs[3])};

    if (i < d) {
        const size_t ex_bytes = ((d + 7) >> 3) * 3;
        for (size_t j = i; j < d; ++j) {
            q_sum += rotated_q[j];
        }
        for (int u = 0; u < 4; ++u) {
            const uint8_t* sp = sptrs_loc[u];
            const uint8_t* ep = eptrs_loc[u];
            for (size_t j = i; j < d; ++j) {
                const uint32_t sign = (sp[j >> 3] >> (j & 7)) & 1u;
                const size_t bit_pos = (j & 7) * 3;
                const size_t bi = (j >> 3) * 3 + (bit_pos >> 3);
                uint32_t w = ep[bi];
                if (bi + 1 < ex_bytes) {
                    w |= uint32_t(ep[bi + 1]) << 8;
                }
                const uint32_t code = ((w >> (bit_pos & 7)) & 7u) | (sign << 3);
                res[u] += rotated_q[j] * static_cast<float>(code);
            }
        }
    }

    const float bias = cb * q_sum;
    out[0] = res[0] + bias;
    out[1] = res[1] + bias;
    out[2] = res[2] + bias;
    out[3] = res[3] + bias;
}
#endif

} // namespace

template <>
void compute_ip_3exbit_batch_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* const* sign_ptrs,
        const uint8_t* const* ex_ptrs,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float* out) {
#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
    if (d >= 32 && x86_isa_caps::has_avx512_vbmi()) {
        compute_ip_3exbit_batch_4_vbmi(
                sign_ptrs, ex_ptrs, rotated_q, d, cb, out);
        return;
    }
#endif
    compute_ip_3exbit_batch_4<SIMDLevel::AVX512>(
            sign_ptrs, ex_ptrs, rotated_q, d, cb, out);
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
        int32_t out[4]) {
    dot_3exbit_u8i8_vbmi_vnni_4<SIMDLevel::AVX512>(
            sign_ptrs, ex_ptrs, q_i8, d, out);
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
        float& bias_out) {
    return quantize_rotated_q_i8<SIMDLevel::AVX512>(
            rq, d, s2_err_scale, qi8, scale_out, ip_err_out, bias_out);
}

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
        uint8_t* __restrict out_u8) {
    unpack_4bit_code_u8<SIMDLevel::AVX512>(sign_bits, ex_code, d, out_u8);
}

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
        int32_t out[4]) {
    dot_u8_i8_unpacked_4<SIMDLevel::AVX512>(u8_ptrs, q_i8, d_pad, out);
}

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
        float out[4]) {
    compute_ip_u8_batch_4<SIMDLevel::AVX512>(u8_ptrs, rotated_q, d, cb, out);
}

} // namespace faiss::rabitq::multibit

namespace faiss::rabitq {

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
        size_t& sum_qq) {
    build_q4_nibble_lut<SIMDLevel::AVX512>(
            rq, d, v_min, inv_delta, lut_out, sum_qq);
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
        uint32_t* __restrict ref_out) {
    return scan_stage1_nibble_lut<SIMDLevel::AVX512>(
            lut,
            nib_pack,
            pop,
            fac0,
            fac1,
            fac2,
            m_nib,
            list_size,
            is_l2,
            qr_l2,
            c1,
            c2,
            c34,
            g_error,
            qr_norm_ip,
            thresh,
            ref_out);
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
        size_t nref_out[4]) {
    scan_stage1_nibble_lut_4q<SIMDLevel::AVX512>(
            lut,
            nib_pack,
            pop,
            fac0,
            fac1,
            fac2,
            m_nib,
            list_size,
            is_l2,
            qr_l2,
            c1,
            c2,
            c34,
            g_error,
            qr_norm_ip,
            thresh,
            ref_out,
            nref_out);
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
        uint32_t* __restrict ref_out) {
    size_t nref = 0;
    const __m128 vc1 = _mm_set1_ps(c1);
    const __m128 vc2 = _mm_set1_ps(c2);
    const __m128 vc34 = _mm_set1_ps(c34);
    const __m128 vqr = _mm_set1_ps(qr_l2);
    const __m128 vgerr = _mm_set1_ps(g_error);
    const __m128 vnip = _mm_set1_ps(qr_norm_ip);
    const __m128 vthr = _mm_set1_ps(thresh);
    const __m128 vzero = _mm_setzero_ps();
    const __m128 vneg2 = _mm_set1_ps(-2.0f);
    const __m128 vnegh = _mm_set1_ps(-0.5f);

    auto eval_4 = [&](size_t j, __m128 vdot, __m128 vpop) {
        const __m128 f0 = _mm_loadu_ps(fac0 + j);
        const __m128 f1 = _mm_loadu_ps(fac1 + j);
        const __m128 f2 = _mm_loadu_ps(fac2 + j);
        const __m128 final_dot =
                _mm_sub_ps(_mm_fmadd_ps(vc1, vdot, _mm_mul_ps(vc2, vpop)), vc34);
        const __m128 pre = _mm_fmadd_ps(
                vneg2, _mm_mul_ps(f1, final_dot), _mm_add_ps(f0, vqr));
        int mask;
        if (is_l2) {
            const __m128 est = _mm_max_ps(vzero, pre);
            const __m128 lb = _mm_max_ps(vzero, _mm_fnmadd_ps(f2, vgerr, est));
            mask = _mm_movemask_ps(_mm_cmp_ps(lb, vthr, _CMP_LT_OQ));
        } else {
            const __m128 est = _mm_mul_ps(vnegh, _mm_sub_ps(pre, vnip));
            const __m128 ub = _mm_fmadd_ps(f2, vgerr, est);
            mask = _mm_movemask_ps(_mm_cmp_ps(ub, vthr, _CMP_GT_OQ));
        }
        while (mask) {
            const int b = __builtin_ctz(mask);
            mask &= mask - 1;
            ref_out[nref++] = static_cast<uint32_t>(j + static_cast<size_t>(b));
        }
    };

    if (sign_stride == 64) {
        const __m512i q0 = _mm512_loadu_si512(query_planes_padded + 0);
        const __m512i q1 = _mm512_loadu_si512(query_planes_padded + 64);
        const __m512i q2 = _mm512_loadu_si512(query_planes_padded + 128);
        const __m512i q3 = _mm512_loadu_si512(query_planes_padded + 192);
        size_t j = 0;
        for (; j + 4 <= list_size; j += 4) {
            const uint8_t* xp = compact_signs + j * 64;
            const __m512i x0 = _mm512_loadu_si512(xp + 0);
            const __m512i x1 = _mm512_loadu_si512(xp + 64);
            const __m512i x2 = _mm512_loadu_si512(xp + 128);
            const __m512i x3 = _mm512_loadu_si512(xp + 192);

            __m512i s0 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x0));
            __m512i s1 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x1));
            __m512i s2 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x2));
            __m512i s3 = _mm512_popcnt_epi64(_mm512_and_si512(q0, x3));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x0)), 1));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x1)), 1));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x2)), 1));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x3)), 1));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x0)), 2));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x1)), 2));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x2)), 2));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x3)), 2));

            s0 = _mm512_add_epi64(
                    s0,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x0)), 3));
            s1 = _mm512_add_epi64(
                    s1,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x1)), 3));
            s2 = _mm512_add_epi64(
                    s2,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x2)), 3));
            s3 = _mm512_add_epi64(
                    s3,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x3)), 3));

            eval_4(j, hsum4_epi64_to_ps(s0, s1, s2, s3), _mm_loadu_ps(pop + j));
        }
        for (; j < list_size; ++j) {
            const __m512i x = _mm512_loadu_si512(compact_signs + j * 64);
            __m512i s = _mm512_popcnt_epi64(_mm512_and_si512(q0, x));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q1, x)), 1));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q2, x)), 2));
            s = _mm512_add_epi64(
                    s,
                    _mm512_slli_epi64(
                            _mm512_popcnt_epi64(_mm512_and_si512(q3, x)), 3));
            const float final_dot =
                    c1 * static_cast<float>(_mm512_reduce_add_epi64(s)) +
                    c2 * pop[j] - c34;
            const float pre = fac0[j] + qr_l2 - 2.0f * fac1[j] * final_dot;
            if (is_l2) {
                const float est = std::max(0.0f, pre);
                const float lb = std::max(0.0f, est - fac2[j] * g_error);
                if (lb < thresh) {
                    ref_out[nref++] = static_cast<uint32_t>(j);
                }
            } else {
                const float est = -0.5f * (pre - qr_norm_ip);
                const float ub = est + fac2[j] * g_error;
                if (ub > thresh) {
                    ref_out[nref++] = static_cast<uint32_t>(j);
                }
            }
        }
        return nref;
    }

    // General sign_stride > 64 (multiple of 64 bytes)
    size_t j = 0;
    for (; j + 4 <= list_size; j += 4) {
        __m512i s0 = _mm512_setzero_si512();
        __m512i s1 = _mm512_setzero_si512();
        __m512i s2 = _mm512_setzero_si512();
        __m512i s3 = _mm512_setzero_si512();
        const uint8_t* p0 = compact_signs + (j + 0) * sign_stride;
        const uint8_t* p1 = compact_signs + (j + 1) * sign_stride;
        const uint8_t* p2 = compact_signs + (j + 2) * sign_stride;
        const uint8_t* p3 = compact_signs + (j + 3) * sign_stride;
        for (size_t off = 0; off < sign_stride; off += 64) {
            const __m512i x0 = _mm512_loadu_si512(p0 + off);
            const __m512i x1 = _mm512_loadu_si512(p1 + off);
            const __m512i x2 = _mm512_loadu_si512(p2 + off);
            const __m512i x3 = _mm512_loadu_si512(p3 + off);
            for (int bit = 0; bit < 4; ++bit) {
                const __m512i q = _mm512_loadu_si512(
                        query_planes_padded + bit * sign_stride + off);
                s0 = _mm512_add_epi64(
                        s0,
                        _mm512_slli_epi64(
                                _mm512_popcnt_epi64(_mm512_and_si512(q, x0)),
                                bit));
                s1 = _mm512_add_epi64(
                        s1,
                        _mm512_slli_epi64(
                                _mm512_popcnt_epi64(_mm512_and_si512(q, x1)),
                                bit));
                s2 = _mm512_add_epi64(
                        s2,
                        _mm512_slli_epi64(
                                _mm512_popcnt_epi64(_mm512_and_si512(q, x2)),
                                bit));
                s3 = _mm512_add_epi64(
                        s3,
                        _mm512_slli_epi64(
                                _mm512_popcnt_epi64(_mm512_and_si512(q, x3)),
                                bit));
            }
        }
        eval_4(j, hsum4_epi64_to_ps(s0, s1, s2, s3), _mm_loadu_ps(pop + j));
    }
    for (; j < list_size; ++j) {
        const uint8_t* xp = compact_signs + j * sign_stride;
        __m512i s = _mm512_setzero_si512();
        for (size_t off = 0; off < sign_stride; off += 64) {
            const __m512i x = _mm512_loadu_si512(xp + off);
            for (int bit = 0; bit < 4; ++bit) {
                const __m512i q = _mm512_loadu_si512(
                        query_planes_padded + bit * sign_stride + off);
                s = _mm512_add_epi64(
                        s,
                        _mm512_slli_epi64(
                                _mm512_popcnt_epi64(_mm512_and_si512(q, x)),
                                bit));
            }
        }
        const float final_dot =
                c1 * static_cast<float>(_mm512_reduce_add_epi64(s)) +
                c2 * pop[j] - c34;
        const float pre = fac0[j] + qr_l2 - 2.0f * fac1[j] * final_dot;
        if (is_l2) {
            const float est = std::max(0.0f, pre);
            const float lb = std::max(0.0f, est - fac2[j] * g_error);
            if (lb < thresh) {
                ref_out[nref++] = static_cast<uint32_t>(j);
            }
        } else {
            const float est = -0.5f * (pre - qr_norm_ip);
            const float ub = est + fac2[j] * g_error;
            if (ub > thresh) {
                ref_out[nref++] = static_cast<uint32_t>(j);
            }
        }
    }
    return nref;
}

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

} // namespace faiss::rabitq::multibit
