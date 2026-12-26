/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/distances.h>
#include <faiss/utils/simd_impl/masked_sum-avx512.h>

#include <immintrin.h>

#include <memory>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/utils/distances_fused/distances_fused.h>
#include <faiss/utils/simd_impl/exhaustive_L2sqr_blas_cmax.h>

#ifndef FINTEGER
#define FINTEGER long
#endif

extern "C" {

int sgemm_(
        const char* transa,
        const char* transb,
        FINTEGER* m,
        FINTEGER* n,
        FINTEGER* k,
        const float* alpha,
        const float* a,
        FINTEGER* lda,
        const float* b,
        FINTEGER* ldb,
        float* beta,
        float* c,
        FINTEGER* ldc);
}

#define THE_SIMD_LEVEL SIMDLevel::AVX512
#define FAISS_CUSTOM_L2SQR_BATCH_4
#include <faiss/utils/simd_impl/distances_autovec-inl.h>

namespace faiss {

template <>
void fvec_L2sqr_batch_4<SIMDLevel::AVX512>(
        const float* __restrict x,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        const size_t d,
        float& dis0,
        float& dis1,
        float& dis2,
        float& dis3) {
    __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512 vx_a = _mm512_loadu_ps(x + i);
        __m512 vx_b = _mm512_loadu_ps(x + i + 16);

        __m512 t0 = _mm512_sub_ps(vx_a, _mm512_loadu_ps(y0 + i));
        __m512 t1 = _mm512_sub_ps(vx_a, _mm512_loadu_ps(y1 + i));
        __m512 t2 = _mm512_sub_ps(vx_a, _mm512_loadu_ps(y2 + i));
        __m512 t3 = _mm512_sub_ps(vx_a, _mm512_loadu_ps(y3 + i));
        a0 = _mm512_fmadd_ps(t0, t0, a0);
        a1 = _mm512_fmadd_ps(t1, t1, a1);
        a2 = _mm512_fmadd_ps(t2, t2, a2);
        a3 = _mm512_fmadd_ps(t3, t3, a3);

        t0 = _mm512_sub_ps(vx_b, _mm512_loadu_ps(y0 + i + 16));
        t1 = _mm512_sub_ps(vx_b, _mm512_loadu_ps(y1 + i + 16));
        t2 = _mm512_sub_ps(vx_b, _mm512_loadu_ps(y2 + i + 16));
        t3 = _mm512_sub_ps(vx_b, _mm512_loadu_ps(y3 + i + 16));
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
        __mmask16 mask = static_cast<__mmask16>((1u << (d - i)) - 1u);
        __m512 vx = _mm512_maskz_loadu_ps(mask, x + i);
        __m512 t0 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(mask, y0 + i));
        __m512 t1 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(mask, y1 + i));
        __m512 t2 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(mask, y2 + i));
        __m512 t3 = _mm512_sub_ps(vx, _mm512_maskz_loadu_ps(mask, y3 + i));
        a0 = _mm512_fmadd_ps(t0, t0, a0);
        a1 = _mm512_fmadd_ps(t1, t1, a1);
        a2 = _mm512_fmadd_ps(t2, t2, a2);
        a3 = _mm512_fmadd_ps(t3, t3, a3);
    }

    dis0 = _mm512_reduce_add_ps(a0);
    dis1 = _mm512_reduce_add_ps(a1);
    dis2 = _mm512_reduce_add_ps(a2);
    dis3 = _mm512_reduce_add_ps(a3);
}

} // namespace faiss

// NOLINTNEXTLINE(facebook-hte-InlineHeader)
#include <faiss/utils/simd_impl/IVFFlatScanner-inl.h>

#include <faiss/utils/simd_impl/distances_sse-inl.h>
#include <faiss/utils/transpose/transpose-avx512-inl.h>

namespace faiss {

template <>
void fvec_madd<SIMDLevel::AVX512>(
        const size_t n,
        const float* a,
        const float bf,
        const float* b,
        float* c) {
    const size_t n16 = n / 16;
    const size_t n_for_masking = n % 16;

    const __m512 bfmm = _mm512_set1_ps(bf);

    size_t idx = 0;
    for (idx = 0; idx < n16 * 16; idx += 16) {
        const __m512 ax = _mm512_loadu_ps(a + idx);
        const __m512 bx = _mm512_loadu_ps(b + idx);
        const __m512 abmul = _mm512_fmadd_ps(bfmm, bx, ax);
        _mm512_storeu_ps(c + idx, abmul);
    }

    if (n_for_masking > 0) {
        const __mmask16 mask = (1 << n_for_masking) - 1;

        const __m512 ax = _mm512_maskz_loadu_ps(mask, a + idx);
        const __m512 bx = _mm512_maskz_loadu_ps(mask, b + idx);
        const __m512 abmul = _mm512_fmadd_ps(bfmm, bx, ax);
        _mm512_mask_storeu_ps(c + idx, mask, abmul);
    }
}

template <>
float fvec_masked_sum<SIMDLevel::AVX512>(
        const float* x,
        const uint8_t* bits,
        size_t d) {
    return masked_sum<SIMDLevel::AVX512>(x, bits, d);
}

// Internal linkage: the same template is compiled with other -m flags in
// the other per-SIMD distances TU, and a shared symbol would let the linker
// hand one level the other's code.
namespace {

template <size_t DIM>
void fvec_L2sqr_ny_y_transposed_D(
        float* distances,
        const float* x,
        const float* y,
        const float* y_sqlen,
        const size_t d_offset,
        size_t ny) {
    // current index being processed
    size_t i = 0;

    // squared length of x
    float x_sqlen = 0;
    for (size_t j = 0; j < DIM; j++) {
        x_sqlen += x[j] * x[j];
    }

    // process 16 vectors per loop
    const size_t ny16 = ny / 16;

    if (ny16 > 0) {
        // m[i] = (2 * x[i], ... 2 * x[i])
        __m512 m[DIM];
        for (size_t j = 0; j < DIM; j++) {
            m[j] = _mm512_set1_ps(x[j]);
            m[j] = _mm512_add_ps(m[j], m[j]); // m[j] = 2 * x[j]
        }

        __m512 x_sqlen_ymm = _mm512_set1_ps(x_sqlen);

        for (; i < ny16 * 16; i += 16) {
            // Load vectors for 16 dimensions
            __m512 v[DIM];
            for (size_t j = 0; j < DIM; j++) {
                v[j] = _mm512_loadu_ps(y + j * d_offset);
            }

            // Compute dot products
            __m512 dp = _mm512_fnmadd_ps(m[0], v[0], x_sqlen_ymm);
            for (size_t j = 1; j < DIM; j++) {
                dp = _mm512_fnmadd_ps(m[j], v[j], dp);
            }

            // Compute y^2 - (2 * x, y) + x^2
            __m512 distances_v = _mm512_add_ps(_mm512_loadu_ps(y_sqlen), dp);

            _mm512_storeu_ps(distances + i, distances_v);

            // Scroll y and y_sqlen forward
            y += 16;
            y_sqlen += 16;
        }
    }

    if (i < ny) {
        // Process leftovers
        for (; i < ny; i++) {
            float dp = 0;
            for (size_t j = 0; j < DIM; j++) {
                dp += x[j] * y[j * d_offset];
            }

            // Compute y^2 - 2 * (x, y), which is sufficient for looking for the
            // lowest distance.
            const float distance = y_sqlen[0] - 2 * dp + x_sqlen;
            distances[i] = distance;

            y += 1;
            y_sqlen += 1;
        }
    }
}

template <typename LambdaType>
inline auto with_transposed_kernel_dim(size_t d, LambdaType&& action) {
    switch (d) {
        case 1:
            return action.template operator()<1>();
        case 2:
            return action.template operator()<2>();
        case 3:
            return action.template operator()<3>();
        case 4:
            return action.template operator()<4>();
        case 6:
            return action.template operator()<6>();
        case 8:
            return action.template operator()<8>();
        case 12:
            return action.template operator()<12>();
        case 16:
            return action.template operator()<16>();
        default:
            return action.template operator()<0>();
    }
}

} // namespace

template <>
void fvec_L2sqr_ny_transposed<SIMDLevel::AVX512>(
        float* dis,
        const float* x,
        const float* y,
        const float* y_sqlen,
        size_t d,
        size_t d_offset,
        size_t ny) {
    // optimized for a few special cases
    with_transposed_kernel_dim(d, [&]<size_t DIM>() {
        if constexpr (DIM != 0) {
            fvec_L2sqr_ny_y_transposed_D<DIM>(dis, x, y, y_sqlen, d_offset, ny);
        } else {
            fvec_L2sqr_ny_transposed<SIMDLevel::NONE>(
                    dis, x, y, y_sqlen, d, d_offset, ny);
        }
    });
}

template <>
bool fvec_L2sqr_ny_transposed_has_kernel<SIMDLevel::AVX512>(size_t d) {
    return with_transposed_kernel_dim(d, []<size_t DIM>() { return DIM != 0; });
}

struct AVX512ElementOpIP : public ElementOpIP {
    using ElementOpIP::op;
    static __m512 op(__m512 x, __m512 y) {
        return _mm512_mul_ps(x, y);
    }
    static __m256 op(__m256 x, __m256 y) {
        return _mm256_mul_ps(x, y);
    }
};

struct AVX512ElementOpL2 : public ElementOpL2 {
    using ElementOpL2::op;
    static __m512 op(__m512 x, __m512 y) {
        __m512 tmp = _mm512_sub_ps(x, y);
        return _mm512_mul_ps(tmp, tmp);
    }
    static __m256 op(__m256 x, __m256 y) {
        __m256 tmp = _mm256_sub_ps(x, y);
        return _mm256_mul_ps(tmp, tmp);
    }
};

/// helper function for AVX512
inline float horizontal_sum(const __m512 v) {
    // performs better than adding the high and low parts
    return _mm512_reduce_add_ps(v);
}

inline float horizontal_sum(const __m256 v) {
    // add high and low parts
    const __m128 v0 =
            _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    // perform horizontal sum on v0
    return horizontal_sum(v0);
}

template <>
void fvec_op_ny_D2<AVX512ElementOpIP>(
        float* dis,
        const float* x,
        const float* y,
        size_t ny) {
    const size_t ny16 = ny / 16;
    size_t i = 0;

    if (ny16 > 0) {
        // process 16 D2-vectors per loop.
        _mm_prefetch((const char*)y, _MM_HINT_T0);
        _mm_prefetch((const char*)(y + 32), _MM_HINT_T0);

        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);

        for (i = 0; i < ny16 * 16; i += 16) {
            _mm_prefetch((const char*)(y + 64), _MM_HINT_T0);

            // load 16x2 matrix and transpose it in registers.
            // the typical bottleneck is memory access, so
            // let's trade instructions for the bandwidth.

            __m512 v0;
            __m512 v1;

            transpose_16x2(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    v0,
                    v1);

            // compute distances (dot product)
            __m512 distances = _mm512_mul_ps(m0, v0);
            distances = _mm512_fmadd_ps(m1, v1, distances);

            // store
            _mm512_storeu_ps(dis + i, distances);

            y += 32; // move to the next set of 16x2 elements
        }
    }

    if (i < ny) {
        // process leftovers
        float x0 = x[0];
        float x1 = x[1];

        for (; i < ny; i++) {
            float distance = x0 * y[0] + x1 * y[1];
            y += 2;
            dis[i] = distance;
        }
    }
}

template <>
void fvec_op_ny_D2<AVX512ElementOpL2>(
        float* dis,
        const float* x,
        const float* y,
        size_t ny) {
    const size_t ny16 = ny / 16;
    size_t i = 0;

    if (ny16 > 0) {
        // process 16 D2-vectors per loop.
        _mm_prefetch((const char*)y, _MM_HINT_T0);
        _mm_prefetch((const char*)(y + 32), _MM_HINT_T0);

        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);

        for (i = 0; i < ny16 * 16; i += 16) {
            _mm_prefetch((const char*)(y + 64), _MM_HINT_T0);

            // load 16x2 matrix and transpose it in registers.
            // the typical bottleneck is memory access, so
            // let's trade instructions for the bandwidth.

            __m512 v0;
            __m512 v1;

            transpose_16x2(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    v0,
                    v1);

            // compute differences
            const __m512 d0 = _mm512_sub_ps(m0, v0);
            const __m512 d1 = _mm512_sub_ps(m1, v1);

            // compute squares of differences
            __m512 distances = _mm512_mul_ps(d0, d0);
            distances = _mm512_fmadd_ps(d1, d1, distances);

            // store
            _mm512_storeu_ps(dis + i, distances);

            y += 32; // move to the next set of 16x2 elements
        }
    }

    if (i < ny) {
        // process leftovers
        float x0 = x[0];
        float x1 = x[1];

        for (; i < ny; i++) {
            float sub0 = x0 - y[0];
            float sub1 = x1 - y[1];
            float distance = sub0 * sub0 + sub1 * sub1;

            y += 2;
            dis[i] = distance;
        }
    }
}

template <>
void fvec_op_ny_D4<AVX512ElementOpIP>(
        float* dis,
        const float* x,
        const float* y,
        size_t ny) {
    const size_t ny16 = ny / 16;
    size_t i = 0;

    if (ny16 > 0) {
        // process 16 D4-vectors per loop.
        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);
        const __m512 m2 = _mm512_set1_ps(x[2]);
        const __m512 m3 = _mm512_set1_ps(x[3]);

        for (i = 0; i < ny16 * 16; i += 16) {
            // load 16x4 matrix and transpose it in registers.
            // the typical bottleneck is memory access, so
            // let's trade instructions for the bandwidth.

            __m512 v0;
            __m512 v1;
            __m512 v2;
            __m512 v3;

            transpose_16x4(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    _mm512_loadu_ps(y + 2 * 16),
                    _mm512_loadu_ps(y + 3 * 16),
                    v0,
                    v1,
                    v2,
                    v3);

            // compute distances
            __m512 distances = _mm512_mul_ps(m0, v0);
            distances = _mm512_fmadd_ps(m1, v1, distances);
            distances = _mm512_fmadd_ps(m2, v2, distances);
            distances = _mm512_fmadd_ps(m3, v3, distances);

            // store
            _mm512_storeu_ps(dis + i, distances);

            y += 64; // move to the next set of 16x4 elements
        }
    }

    if (i < ny) {
        // process leftovers
        __m128 x0 = _mm_loadu_ps(x);

        for (; i < ny; i++) {
            __m128 accu = AVX512ElementOpIP::op(x0, _mm_loadu_ps(y));
            y += 4;
            dis[i] = horizontal_sum(accu);
        }
    }
}

template <>
void fvec_op_ny_D4<AVX512ElementOpL2>(
        float* dis,
        const float* x,
        const float* y,
        size_t ny) {
    const size_t ny16 = ny / 16;
    size_t i = 0;

    if (ny16 > 0) {
        // process 16 D4-vectors per loop.
        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);
        const __m512 m2 = _mm512_set1_ps(x[2]);
        const __m512 m3 = _mm512_set1_ps(x[3]);

        for (i = 0; i < ny16 * 16; i += 16) {
            // load 16x4 matrix and transpose it in registers.
            // the typical bottleneck is memory access, so
            // let's trade instructions for the bandwidth.

            __m512 v0;
            __m512 v1;
            __m512 v2;
            __m512 v3;

            transpose_16x4(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    _mm512_loadu_ps(y + 2 * 16),
                    _mm512_loadu_ps(y + 3 * 16),
                    v0,
                    v1,
                    v2,
                    v3);

            // compute differences
            const __m512 d0 = _mm512_sub_ps(m0, v0);
            const __m512 d1 = _mm512_sub_ps(m1, v1);
            const __m512 d2 = _mm512_sub_ps(m2, v2);
            const __m512 d3 = _mm512_sub_ps(m3, v3);

            // compute squares of differences
            __m512 distances = _mm512_mul_ps(d0, d0);
            distances = _mm512_fmadd_ps(d1, d1, distances);
            distances = _mm512_fmadd_ps(d2, d2, distances);
            distances = _mm512_fmadd_ps(d3, d3, distances);

            // store
            _mm512_storeu_ps(dis + i, distances);

            y += 64; // move to the next set of 16x4 elements
        }
    }

    if (i < ny) {
        // process leftovers
        __m128 x0 = _mm_loadu_ps(x);

        for (; i < ny; i++) {
            __m128 accu = AVX512ElementOpL2::op(x0, _mm_loadu_ps(y));
            y += 4;
            dis[i] = horizontal_sum(accu);
        }
    }
}

template <>
void fvec_op_ny_D8<AVX512ElementOpIP>(
        float* dis,
        const float* x,
        const float* y,
        size_t ny) {
    const size_t ny16 = ny / 16;
    size_t i = 0;

    if (ny16 > 0) {
        // process 16 D16-vectors per loop.
        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);
        const __m512 m2 = _mm512_set1_ps(x[2]);
        const __m512 m3 = _mm512_set1_ps(x[3]);
        const __m512 m4 = _mm512_set1_ps(x[4]);
        const __m512 m5 = _mm512_set1_ps(x[5]);
        const __m512 m6 = _mm512_set1_ps(x[6]);
        const __m512 m7 = _mm512_set1_ps(x[7]);

        for (i = 0; i < ny16 * 16; i += 16) {
            // load 16x8 matrix and transpose it in registers.
            // the typical bottleneck is memory access, so
            // let's trade instructions for the bandwidth.

            __m512 v0;
            __m512 v1;
            __m512 v2;
            __m512 v3;
            __m512 v4;
            __m512 v5;
            __m512 v6;
            __m512 v7;

            transpose_16x8(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    _mm512_loadu_ps(y + 2 * 16),
                    _mm512_loadu_ps(y + 3 * 16),
                    _mm512_loadu_ps(y + 4 * 16),
                    _mm512_loadu_ps(y + 5 * 16),
                    _mm512_loadu_ps(y + 6 * 16),
                    _mm512_loadu_ps(y + 7 * 16),
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7);

            // compute distances
            __m512 distances = _mm512_mul_ps(m0, v0);
            distances = _mm512_fmadd_ps(m1, v1, distances);
            distances = _mm512_fmadd_ps(m2, v2, distances);
            distances = _mm512_fmadd_ps(m3, v3, distances);
            distances = _mm512_fmadd_ps(m4, v4, distances);
            distances = _mm512_fmadd_ps(m5, v5, distances);
            distances = _mm512_fmadd_ps(m6, v6, distances);
            distances = _mm512_fmadd_ps(m7, v7, distances);

            // store
            _mm512_storeu_ps(dis + i, distances);

            y += 128; // 16 floats * 8 rows
        }
    }

    if (i < ny) {
        // process leftovers
        __m256 x0 = _mm256_loadu_ps(x);

        for (; i < ny; i++) {
            __m256 accu = AVX512ElementOpIP::op(x0, _mm256_loadu_ps(y));
            y += 8;
            dis[i] = horizontal_sum(accu);
        }
    }
}

template <>
void fvec_op_ny_D8<AVX512ElementOpL2>(
        float* dis,
        const float* x,
        const float* y,
        size_t ny) {
    const size_t ny16 = ny / 16;
    size_t i = 0;

    if (ny16 > 0) {
        // process 16 D16-vectors per loop.
        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);
        const __m512 m2 = _mm512_set1_ps(x[2]);
        const __m512 m3 = _mm512_set1_ps(x[3]);
        const __m512 m4 = _mm512_set1_ps(x[4]);
        const __m512 m5 = _mm512_set1_ps(x[5]);
        const __m512 m6 = _mm512_set1_ps(x[6]);
        const __m512 m7 = _mm512_set1_ps(x[7]);

        for (i = 0; i < ny16 * 16; i += 16) {
            // load 16x8 matrix and transpose it in registers.
            // the typical bottleneck is memory access, so
            // let's trade instructions for the bandwidth.

            __m512 v0;
            __m512 v1;
            __m512 v2;
            __m512 v3;
            __m512 v4;
            __m512 v5;
            __m512 v6;
            __m512 v7;

            transpose_16x8(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    _mm512_loadu_ps(y + 2 * 16),
                    _mm512_loadu_ps(y + 3 * 16),
                    _mm512_loadu_ps(y + 4 * 16),
                    _mm512_loadu_ps(y + 5 * 16),
                    _mm512_loadu_ps(y + 6 * 16),
                    _mm512_loadu_ps(y + 7 * 16),
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7);

            // compute differences
            const __m512 d0 = _mm512_sub_ps(m0, v0);
            const __m512 d1 = _mm512_sub_ps(m1, v1);
            const __m512 d2 = _mm512_sub_ps(m2, v2);
            const __m512 d3 = _mm512_sub_ps(m3, v3);
            const __m512 d4 = _mm512_sub_ps(m4, v4);
            const __m512 d5 = _mm512_sub_ps(m5, v5);
            const __m512 d6 = _mm512_sub_ps(m6, v6);
            const __m512 d7 = _mm512_sub_ps(m7, v7);

            // compute squares of differences
            __m512 distances = _mm512_mul_ps(d0, d0);
            distances = _mm512_fmadd_ps(d1, d1, distances);
            distances = _mm512_fmadd_ps(d2, d2, distances);
            distances = _mm512_fmadd_ps(d3, d3, distances);
            distances = _mm512_fmadd_ps(d4, d4, distances);
            distances = _mm512_fmadd_ps(d5, d5, distances);
            distances = _mm512_fmadd_ps(d6, d6, distances);
            distances = _mm512_fmadd_ps(d7, d7, distances);

            // store
            _mm512_storeu_ps(dis + i, distances);

            y += 128; // 16 floats * 8 rows
        }
    }

    if (i < ny) {
        // process leftovers
        __m256 x0 = _mm256_loadu_ps(x);

        for (; i < ny; i++) {
            __m256 accu = AVX512ElementOpL2::op(x0, _mm256_loadu_ps(y));
            y += 8;
            dis[i] = horizontal_sum(accu);
        }
    }
}

template <>
void fvec_inner_products_ny<SIMDLevel::AVX512>(
        float* ip, /* output inner product */
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_inner_products_ny_ref<AVX512ElementOpIP>(ip, x, y, d, ny);
}

template <>
void fvec_L2sqr_ny<SIMDLevel::AVX512>(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_L2sqr_ny_ref<AVX512ElementOpL2>(dis, x, y, d, ny);
}

template <>
size_t fvec_L2sqr_ny_nearest_D2<SIMDLevel::AVX512>(
        float* /*distances_tmp_buffer*/,
        const float* x,
        const float* y,
        size_t ny) {
    // this implementation does not use distances_tmp_buffer.

    size_t i = 0;
    float current_min_distance = HUGE_VALF;
    size_t current_min_index = 0;

    const size_t ny16 = ny / 16;
    if (ny16 > 0) {
        _mm_prefetch((const char*)y, _MM_HINT_T0);
        _mm_prefetch((const char*)(y + 32), _MM_HINT_T0);

        __m512 min_distances = _mm512_set1_ps(HUGE_VALF);
        __m512i min_indices = _mm512_set1_epi32(0);

        __m512i current_indices = _mm512_setr_epi32(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i indices_increment = _mm512_set1_epi32(16);

        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);

        for (; i < ny16 * 16; i += 16) {
            _mm_prefetch((const char*)(y + 64), _MM_HINT_T0);

            __m512 v0;
            __m512 v1;

            transpose_16x2(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    v0,
                    v1);

            const __m512 d0 = _mm512_sub_ps(m0, v0);
            const __m512 d1 = _mm512_sub_ps(m1, v1);

            __m512 distances = _mm512_mul_ps(d0, d0);
            distances = _mm512_fmadd_ps(d1, d1, distances);

            __mmask16 comparison =
                    _mm512_cmp_ps_mask(distances, min_distances, _CMP_LT_OS);

            min_distances = _mm512_min_ps(distances, min_distances);
            min_indices = _mm512_mask_blend_epi32(
                    comparison, min_indices, current_indices);

            current_indices =
                    _mm512_add_epi32(current_indices, indices_increment);

            y += 32;
        }

        alignas(64) float min_distances_scalar[16];
        alignas(64) uint32_t min_indices_scalar[16];
        _mm512_store_ps(min_distances_scalar, min_distances);
        _mm512_store_epi32(min_indices_scalar, min_indices);

        for (size_t j = 0; j < 16; j++) {
            if (current_min_distance > min_distances_scalar[j]) {
                current_min_distance = min_distances_scalar[j];
                current_min_index = min_indices_scalar[j];
            }
        }
    }

    if (i < ny) {
        float x0 = x[0];
        float x1 = x[1];

        for (; i < ny; i++) {
            float sub0 = x0 - y[0];
            float sub1 = x1 - y[1];
            float distance = sub0 * sub0 + sub1 * sub1;

            y += 2;

            if (current_min_distance > distance) {
                current_min_distance = distance;
                current_min_index = i;
            }
        }
    }

    return current_min_index;
}

template <>
size_t fvec_L2sqr_ny_nearest_D4<SIMDLevel::AVX512>(
        float* /*distances_tmp_buffer*/,
        const float* x,
        const float* y,
        size_t ny) {
    // this implementation does not use distances_tmp_buffer.

    size_t i = 0;
    float current_min_distance = HUGE_VALF;
    size_t current_min_index = 0;

    const size_t ny16 = ny / 16;

    if (ny16 > 0) {
        __m512 min_distances = _mm512_set1_ps(HUGE_VALF);
        __m512i min_indices = _mm512_set1_epi32(0);

        __m512i current_indices = _mm512_setr_epi32(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i indices_increment = _mm512_set1_epi32(16);

        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);
        const __m512 m2 = _mm512_set1_ps(x[2]);
        const __m512 m3 = _mm512_set1_ps(x[3]);

        for (; i < ny16 * 16; i += 16) {
            __m512 v0;
            __m512 v1;
            __m512 v2;
            __m512 v3;

            transpose_16x4(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    _mm512_loadu_ps(y + 2 * 16),
                    _mm512_loadu_ps(y + 3 * 16),
                    v0,
                    v1,
                    v2,
                    v3);

            const __m512 d0 = _mm512_sub_ps(m0, v0);
            const __m512 d1 = _mm512_sub_ps(m1, v1);
            const __m512 d2 = _mm512_sub_ps(m2, v2);
            const __m512 d3 = _mm512_sub_ps(m3, v3);

            __m512 distances = _mm512_mul_ps(d0, d0);
            distances = _mm512_fmadd_ps(d1, d1, distances);
            distances = _mm512_fmadd_ps(d2, d2, distances);
            distances = _mm512_fmadd_ps(d3, d3, distances);

            __mmask16 comparison =
                    _mm512_cmp_ps_mask(distances, min_distances, _CMP_LT_OS);

            min_distances = _mm512_min_ps(distances, min_distances);
            min_indices = _mm512_mask_blend_epi32(
                    comparison, min_indices, current_indices);

            current_indices =
                    _mm512_add_epi32(current_indices, indices_increment);

            y += 64;
        }

        alignas(64) float min_distances_scalar[16];
        alignas(64) uint32_t min_indices_scalar[16];
        _mm512_store_ps(min_distances_scalar, min_distances);
        _mm512_store_epi32(min_indices_scalar, min_indices);

        for (size_t j = 0; j < 16; j++) {
            if (current_min_distance > min_distances_scalar[j]) {
                current_min_distance = min_distances_scalar[j];
                current_min_index = min_indices_scalar[j];
            }
        }
    }

    if (i < ny) {
        __m128 x0 = _mm_loadu_ps(x);

        for (; i < ny; i++) {
            __m128 accu = ElementOpL2::op(x0, _mm_loadu_ps(y));
            y += 4;
            const float distance = horizontal_sum(accu);

            if (current_min_distance > distance) {
                current_min_distance = distance;
                current_min_index = i;
            }
        }
    }

    return current_min_index;
}

template <>
size_t fvec_L2sqr_ny_nearest_D8<SIMDLevel::AVX512>(
        float* /*distances_tmp_buffer*/,
        const float* x,
        const float* y,
        size_t ny) {
    // this implementation does not use distances_tmp_buffer.

    size_t i = 0;
    float current_min_distance = HUGE_VALF;
    size_t current_min_index = 0;

    const size_t ny16 = ny / 16;
    if (ny16 > 0) {
        __m512 min_distances = _mm512_set1_ps(HUGE_VALF);
        __m512i min_indices = _mm512_set1_epi32(0);

        __m512i current_indices = _mm512_setr_epi32(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i indices_increment = _mm512_set1_epi32(16);

        const __m512 m0 = _mm512_set1_ps(x[0]);
        const __m512 m1 = _mm512_set1_ps(x[1]);
        const __m512 m2 = _mm512_set1_ps(x[2]);
        const __m512 m3 = _mm512_set1_ps(x[3]);

        const __m512 m4 = _mm512_set1_ps(x[4]);
        const __m512 m5 = _mm512_set1_ps(x[5]);
        const __m512 m6 = _mm512_set1_ps(x[6]);
        const __m512 m7 = _mm512_set1_ps(x[7]);

        for (; i < ny16 * 16; i += 16) {
            __m512 v0;
            __m512 v1;
            __m512 v2;
            __m512 v3;
            __m512 v4;
            __m512 v5;
            __m512 v6;
            __m512 v7;

            transpose_16x8(
                    _mm512_loadu_ps(y + 0 * 16),
                    _mm512_loadu_ps(y + 1 * 16),
                    _mm512_loadu_ps(y + 2 * 16),
                    _mm512_loadu_ps(y + 3 * 16),
                    _mm512_loadu_ps(y + 4 * 16),
                    _mm512_loadu_ps(y + 5 * 16),
                    _mm512_loadu_ps(y + 6 * 16),
                    _mm512_loadu_ps(y + 7 * 16),
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7);

            const __m512 d0 = _mm512_sub_ps(m0, v0);
            const __m512 d1 = _mm512_sub_ps(m1, v1);
            const __m512 d2 = _mm512_sub_ps(m2, v2);
            const __m512 d3 = _mm512_sub_ps(m3, v3);
            const __m512 d4 = _mm512_sub_ps(m4, v4);
            const __m512 d5 = _mm512_sub_ps(m5, v5);
            const __m512 d6 = _mm512_sub_ps(m6, v6);
            const __m512 d7 = _mm512_sub_ps(m7, v7);

            __m512 distances = _mm512_mul_ps(d0, d0);
            distances = _mm512_fmadd_ps(d1, d1, distances);
            distances = _mm512_fmadd_ps(d2, d2, distances);
            distances = _mm512_fmadd_ps(d3, d3, distances);
            distances = _mm512_fmadd_ps(d4, d4, distances);
            distances = _mm512_fmadd_ps(d5, d5, distances);
            distances = _mm512_fmadd_ps(d6, d6, distances);
            distances = _mm512_fmadd_ps(d7, d7, distances);

            __mmask16 comparison =
                    _mm512_cmp_ps_mask(distances, min_distances, _CMP_LT_OS);

            min_distances = _mm512_min_ps(distances, min_distances);
            min_indices = _mm512_mask_blend_epi32(
                    comparison, min_indices, current_indices);

            current_indices =
                    _mm512_add_epi32(current_indices, indices_increment);

            y += 128;
        }

        alignas(64) float min_distances_scalar[16];
        alignas(64) uint32_t min_indices_scalar[16];
        _mm512_store_ps(min_distances_scalar, min_distances);
        _mm512_store_epi32(min_indices_scalar, min_indices);

        for (size_t j = 0; j < 16; j++) {
            if (current_min_distance > min_distances_scalar[j]) {
                current_min_distance = min_distances_scalar[j];
                current_min_index = min_indices_scalar[j];
            }
        }
    }

    if (i < ny) {
        __m256 x0 = _mm256_loadu_ps(x);

        for (; i < ny; i++) {
            __m256 accu = AVX512ElementOpL2::op(x0, _mm256_loadu_ps(y));
            y += 8;
            const float distance = horizontal_sum(accu);

            if (current_min_distance > distance) {
                current_min_distance = distance;
                current_min_index = i;
            }
        }
    }

    return current_min_index;
}

template <>
size_t fvec_L2sqr_ny_nearest<SIMDLevel::AVX512>(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    return fvec_L2sqr_ny_nearest_x86<SIMDLevel::AVX512>(
            distances_tmp_buffer,
            x,
            y,
            d,
            ny,
            &fvec_L2sqr_ny_nearest_D2<SIMDLevel::AVX512>,
            &fvec_L2sqr_ny_nearest_D4<SIMDLevel::AVX512>,
            &fvec_L2sqr_ny_nearest_D8<SIMDLevel::AVX512>);
}

// Internal linkage: the same template is compiled with other -m flags in
// the other per-SIMD distances TU, and a shared symbol would let the linker
// hand one level the other's code.
namespace {

template <size_t DIM>
size_t fvec_L2sqr_ny_nearest_y_transposed_D(
        float* /* distances_tmp_buffer */,
        const float* x,
        const float* y,
        const float* y_sqlen,
        const size_t d_offset,
        size_t ny) {
    // This implementation does not use distances_tmp_buffer.

    // Current index being processed
    size_t i = 0;

    // Min distance and the index of the closest vector so far
    float current_min_distance = HUGE_VALF;
    size_t current_min_index = 0;

    // Process 16 vectors per loop
    const size_t ny16 = ny / 16;

    if (ny16 > 0) {
        // Track min distance and the closest vector independently
        // for each of 16 AVX-512 components.
        __m512 min_distances = _mm512_set1_ps(HUGE_VALF);
        __m512i min_indices = _mm512_set1_epi32(0);

        __m512i current_indices = _mm512_setr_epi32(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i indices_increment = _mm512_set1_epi32(16);

        // m[i] = (2 * x[i], ... 2 * x[i])
        __m512 m[DIM];
        for (size_t j = 0; j < DIM; j++) {
            m[j] = _mm512_set1_ps(x[j]);
            m[j] = _mm512_add_ps(m[j], m[j]);
        }

        for (; i < ny16 * 16; i += 16) {
            // Compute dot products
            const __m512 v0 = _mm512_loadu_ps(y + 0 * d_offset);
            __m512 dp = _mm512_mul_ps(m[0], v0);
            for (size_t j = 1; j < DIM; j++) {
                const __m512 vj = _mm512_loadu_ps(y + j * d_offset);
                dp = _mm512_fmadd_ps(m[j], vj, dp);
            }

            // Compute y^2 - (2 * x, y), which is sufficient for looking for the
            // lowest distance.
            // x^2 is the constant that can be avoided.
            const __m512 distances =
                    _mm512_sub_ps(_mm512_loadu_ps(y_sqlen), dp);

            // Compare the new distances to the min distances
            __mmask16 comparison =
                    _mm512_cmp_ps_mask(min_distances, distances, _CMP_LT_OS);

            // Update min distances and indices with closest vectors if needed
            min_distances =
                    _mm512_mask_blend_ps(comparison, distances, min_distances);
            min_indices = _mm512_castps_si512(_mm512_mask_blend_ps(
                    comparison,
                    _mm512_castsi512_ps(current_indices),
                    _mm512_castsi512_ps(min_indices)));

            // Update current indices values. Basically, +16 to each of the 16
            // AVX-512 components.
            current_indices =
                    _mm512_add_epi32(current_indices, indices_increment);

            // Scroll y and y_sqlen forward.
            y += 16;
            y_sqlen += 16;
        }

        // Dump values and find the minimum distance / minimum index
        float min_distances_scalar[16];
        uint32_t min_indices_scalar[16];
        _mm512_storeu_ps(min_distances_scalar, min_distances);
        _mm512_storeu_si512((__m512i*)(min_indices_scalar), min_indices);

        for (size_t j = 0; j < 16; j++) {
            if (current_min_distance > min_distances_scalar[j]) {
                current_min_distance = min_distances_scalar[j];
                current_min_index = min_indices_scalar[j];
            }
        }
    }

    if (i < ny) {
        // Process leftovers
        for (; i < ny; i++) {
            float dp = 0;
            for (size_t j = 0; j < DIM; j++) {
                dp += x[j] * y[j * d_offset];
            }

            // Compute y^2 - 2 * (x, y), which is sufficient for looking for the
            // lowest distance.
            const float distance = y_sqlen[0] - 2 * dp;

            if (current_min_distance > distance) {
                current_min_distance = distance;
                current_min_index = i;
            }

            y += 1;
            y_sqlen += 1;
        }
    }

    return current_min_index;
}

} // namespace

template <>
size_t fvec_L2sqr_ny_nearest_y_transposed<SIMDLevel::AVX512>(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        const float* y_sqlen,
        size_t d,
        size_t d_offset,
        size_t ny) {
    // optimized for a few special cases
#define DISPATCH(dval)                                     \
    case dval:                                             \
        return fvec_L2sqr_ny_nearest_y_transposed_D<dval>( \
                distances_tmp_buffer, x, y, y_sqlen, d_offset, ny);

    switch (d) {
        DISPATCH(1)
        DISPATCH(2)
        DISPATCH(4)
        DISPATCH(8)
        default:
            return fvec_L2sqr_ny_nearest_y_transposed<SIMDLevel::NONE>(
                    distances_tmp_buffer, x, y, y_sqlen, d, d_offset, ny);
    }
#undef DISPATCH
}

template <>
int fvec_madd_and_argmin<SIMDLevel::AVX512>(
        size_t n,
        const float* a,
        float bf,
        const float* b,
        float* c) {
    return fvec_madd_and_argmin_sse(n, a, bf, b, c);
}

namespace {

template <class QueryTiles>
void exhaustive_L2sqr_blas_cmax_avx512(
        QueryTiles& queries,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms,
        size_t bs_x,
        size_t bs_y) {
    // BLAS does not like empty matrices
    if (nx == 0 || ny == 0) {
        return;
    }

    std::unique_ptr<float[]> ip_block(new float[bs_x * bs_y]);
    std::unique_ptr<float[]> x_norms(new float[nx]);
    std::unique_ptr<float[]> del2;

    queries.prepare_norms(nx, x_norms.get());

    if (!y_norms) {
        float* y_norms2 = new float[ny];
        del2.reset(y_norms2);
        fvec_norms_L2sqr(y_norms2, y, d, ny);
        y_norms = y_norms2;
    }

    for (size_t i0 = 0; i0 < nx; i0 += bs_x) {
        size_t i1 = i0 + bs_x;
        if (i1 > nx) {
            i1 = nx;
        }

        const float* xt = queries.tile(i0, i1, x_norms.get());

        res.begin_multiple(i0, i1);

        for (size_t j0 = 0; j0 < ny; j0 += bs_y) {
            size_t j1 = j0 + bs_y;
            if (j1 > ny) {
                j1 = ny;
            }
            /* compute the actual dot products */
            {
                float one = 1, zero = 0;
                FINTEGER nyi = j1 - j0, nxi = i1 - i0, di = d;
                sgemm_("Transpose",
                       "Not transpose",
                       &nyi,
                       &nxi,
                       &di,
                       &one,
                       y + j0 * d,
                       &di,
                       xt,
                       &di,
                       &zero,
                       ip_block.get(),
                       &nyi);
            }
#pragma omp parallel for schedule(static) if ((i1 - i0) >= 16)
            for (int64_t i = static_cast<int64_t>(i0);
                 i < static_cast<int64_t>(i1);
                 i++) {
                float* ip_line = ip_block.get() + (i - i0) * (j1 - j0);

                _mm_prefetch((const char*)ip_line, _MM_HINT_NTA);
                _mm_prefetch((const char*)(ip_line + 16), _MM_HINT_NTA);

                // constant
                const __m512 mul_minus2 = _mm512_set1_ps(-2);

                // Track 16 min distances + 16 min indices.
                // All the distances tracked do not take x_norms[i]
                // into account in order to get rid of extra
                // _mm512_add_ps(x_norms[i], ...) instructions
                // in distance computations.
                __m512 min_distances =
                        _mm512_set1_ps(res.dis_tab[i] - x_norms[i]);

                // these indices are local and are relative to j0.
                // so, value 0 means j0.
                __m512i min_indices = _mm512_set1_epi32(0);

                __m512i current_indices = _mm512_setr_epi32(
                        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                const __m512i indices_delta = _mm512_set1_epi32(16);

                // current j index
                size_t idx_j = 0;
                size_t count = j1 - j0;

                // process 32 elements per loop
                for (; idx_j < (count / 32) * 32; idx_j += 32, ip_line += 32) {
                    _mm_prefetch((const char*)(ip_line + 32), _MM_HINT_NTA);
                    _mm_prefetch((const char*)(ip_line + 48), _MM_HINT_NTA);

                    // load values for norms
                    const __m512 y_norm_0 =
                            _mm512_loadu_ps(y_norms + idx_j + j0 + 0);
                    const __m512 y_norm_1 =
                            _mm512_loadu_ps(y_norms + idx_j + j0 + 16);

                    // load values for dot products
                    const __m512 ip_0 = _mm512_loadu_ps(ip_line + 0);
                    const __m512 ip_1 = _mm512_loadu_ps(ip_line + 16);

                    // compute dis = y_norm[j] - 2 * dot(x_norm[i], y_norm[j]).
                    // x_norm[i] was dropped off because it is a constant for a
                    // given i.
                    __m512 distances_0 =
                            _mm512_fmadd_ps(ip_0, mul_minus2, y_norm_0);
                    __m512 distances_1 =
                            _mm512_fmadd_ps(ip_1, mul_minus2, y_norm_1);

                    // compare the new distances to the min distances
                    // for each of the first group of 16 AVX512 components.
                    const __mmask16 comparison_0 = _mm512_cmp_ps_mask(
                            min_distances, distances_0, _CMP_LE_OS);

                    // update min distances and indices with closest vectors if
                    // needed.
                    min_distances = _mm512_mask_blend_ps(
                            comparison_0, distances_0, min_distances);
                    min_indices = _mm512_mask_blend_epi32(
                            comparison_0, current_indices, min_indices);
                    current_indices =
                            _mm512_add_epi32(current_indices, indices_delta);

                    // compare the new distances to the min distances
                    // for each of the second group of 16 AVX512 components.
                    const __mmask16 comparison_1 = _mm512_cmp_ps_mask(
                            min_distances, distances_1, _CMP_LE_OS);

                    // update min distances and indices with closest vectors if
                    // needed.
                    min_distances = _mm512_mask_blend_ps(
                            comparison_1, distances_1, min_distances);
                    min_indices = _mm512_mask_blend_epi32(
                            comparison_1, current_indices, min_indices);
                    current_indices =
                            _mm512_add_epi32(current_indices, indices_delta);
                }

                // dump values and find the minimum distance / minimum index
                float min_distances_scalar[16];
                uint32_t min_indices_scalar[16];
                _mm512_storeu_ps(min_distances_scalar, min_distances);
                _mm512_storeu_si512(
                        (__m512i*)(min_indices_scalar), min_indices);

                float current_min_distance = res.dis_tab[i];
                uint32_t current_min_index = res.ids_tab[i];

                // if two indices are represented with equal distance values,
                // then the index with the min value is returned.
                for (size_t jv = 0; jv < 16; jv++) {
                    // add missing x_norms[i]
                    float distance_candidate =
                            min_distances_scalar[jv] + x_norms[i];

                    // negative values can occur for identical vectors
                    //    due to roundoff errors.
                    if (distance_candidate < 0) {
                        distance_candidate = 0;
                    }

                    int64_t index_candidate = min_indices_scalar[jv] + j0;

                    if (current_min_distance > distance_candidate) {
                        current_min_distance = distance_candidate;
                        current_min_index = index_candidate;
                    } else if (
                            current_min_distance == distance_candidate &&
                            current_min_index > index_candidate) {
                        current_min_index = index_candidate;
                    }
                }

                // process leftovers
                for (; idx_j < count; idx_j++, ip_line++) {
                    float ip = *ip_line;
                    float dis = x_norms[i] + y_norms[idx_j + j0] - 2 * ip;
                    // negative values can occur for identical vectors
                    //    due to roundoff errors.
                    if (dis < 0) {
                        dis = 0;
                    }

                    if (current_min_distance > dis) {
                        current_min_distance = dis;
                        current_min_index = idx_j + j0;
                    }
                }

                //
                res.add_result(i, current_min_distance, current_min_index);
            }
        }
        // Does nothing for SingleBestResultHandler, but
        // keeping the call for the consistency.
        res.end_multiple();
        InterruptCallback::check();
    }
}

} // namespace

template <>
void exhaustive_L2sqr_blas_cmax<SIMDLevel::AVX512>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms,
        size_t query_block_size,
        size_t database_block_size) {
    Fp32QueryTiles queries{x, d};
    exhaustive_L2sqr_blas_cmax_avx512(
            queries,
            y,
            d,
            nx,
            ny,
            res,
            y_norms,
            query_block_size,
            database_block_size);
}

template <>
void exhaustive_L2sqr_blas_cmax<SIMDLevel::AVX512>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms) {
    exhaustive_L2sqr_blas_cmax<SIMDLevel::AVX512>(
            x,
            y,
            d,
            nx,
            ny,
            res,
            y_norms,
            distance_compute_blas_query_bs,
            distance_compute_blas_database_bs);
}

template <>
void exhaustive_L2sqr_blas_cmax_fp16<SIMDLevel::AVX512>(
        const uint16_t* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms) {
    Fp16QueryTiles queries(x, d, nx);
    exhaustive_L2sqr_blas_cmax_avx512(
            queries,
            y,
            d,
            nx,
            ny,
            res,
            y_norms,
            distance_compute_blas_query_bs,
            distance_compute_blas_database_bs);
}

template <>
void fvec_L2sqr_batch_4x4<SIMDLevel::AVX512>(
        const float* __restrict x0,
        const float* __restrict x1,
        const float* __restrict x2,
        const float* __restrict x3,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        const float* __restrict y3,
        size_t d,
        float out[16]) {
    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
    __m512 a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    __m512 a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
    __m512 a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
    __m512 a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m512 vx0 = _mm512_loadu_ps(x0 + i);
        __m512 vx1 = _mm512_loadu_ps(x1 + i);
        __m512 vx2 = _mm512_loadu_ps(x2 + i);
        __m512 vx3 = _mm512_loadu_ps(x3 + i);

        __m512 vy = _mm512_loadu_ps(y0 + i);
        __m512 t0 = _mm512_sub_ps(vx0, vy);
        __m512 t1 = _mm512_sub_ps(vx1, vy);
        __m512 t2 = _mm512_sub_ps(vx2, vy);
        __m512 t3 = _mm512_sub_ps(vx3, vy);
        a00 = _mm512_fmadd_ps(t0, t0, a00);
        a10 = _mm512_fmadd_ps(t1, t1, a10);
        a20 = _mm512_fmadd_ps(t2, t2, a20);
        a30 = _mm512_fmadd_ps(t3, t3, a30);

        vy = _mm512_loadu_ps(y1 + i);
        t0 = _mm512_sub_ps(vx0, vy);
        t1 = _mm512_sub_ps(vx1, vy);
        t2 = _mm512_sub_ps(vx2, vy);
        t3 = _mm512_sub_ps(vx3, vy);
        a01 = _mm512_fmadd_ps(t0, t0, a01);
        a11 = _mm512_fmadd_ps(t1, t1, a11);
        a21 = _mm512_fmadd_ps(t2, t2, a21);
        a31 = _mm512_fmadd_ps(t3, t3, a31);

        vy = _mm512_loadu_ps(y2 + i);
        t0 = _mm512_sub_ps(vx0, vy);
        t1 = _mm512_sub_ps(vx1, vy);
        t2 = _mm512_sub_ps(vx2, vy);
        t3 = _mm512_sub_ps(vx3, vy);
        a02 = _mm512_fmadd_ps(t0, t0, a02);
        a12 = _mm512_fmadd_ps(t1, t1, a12);
        a22 = _mm512_fmadd_ps(t2, t2, a22);
        a32 = _mm512_fmadd_ps(t3, t3, a32);

        vy = _mm512_loadu_ps(y3 + i);
        t0 = _mm512_sub_ps(vx0, vy);
        t1 = _mm512_sub_ps(vx1, vy);
        t2 = _mm512_sub_ps(vx2, vy);
        t3 = _mm512_sub_ps(vx3, vy);
        a03 = _mm512_fmadd_ps(t0, t0, a03);
        a13 = _mm512_fmadd_ps(t1, t1, a13);
        a23 = _mm512_fmadd_ps(t2, t2, a23);
        a33 = _mm512_fmadd_ps(t3, t3, a33);
    }

    if (i < d) {
        __mmask16 mask = static_cast<__mmask16>((1u << (d - i)) - 1u);
        __m512 vx0 = _mm512_maskz_loadu_ps(mask, x0 + i);
        __m512 vx1 = _mm512_maskz_loadu_ps(mask, x1 + i);
        __m512 vx2 = _mm512_maskz_loadu_ps(mask, x2 + i);
        __m512 vx3 = _mm512_maskz_loadu_ps(mask, x3 + i);

        __m512 vy = _mm512_maskz_loadu_ps(mask, y0 + i);
        __m512 t0 = _mm512_sub_ps(vx0, vy);
        __m512 t1 = _mm512_sub_ps(vx1, vy);
        __m512 t2 = _mm512_sub_ps(vx2, vy);
        __m512 t3 = _mm512_sub_ps(vx3, vy);
        a00 = _mm512_fmadd_ps(t0, t0, a00);
        a10 = _mm512_fmadd_ps(t1, t1, a10);
        a20 = _mm512_fmadd_ps(t2, t2, a20);
        a30 = _mm512_fmadd_ps(t3, t3, a30);

        vy = _mm512_maskz_loadu_ps(mask, y1 + i);
        t0 = _mm512_sub_ps(vx0, vy);
        t1 = _mm512_sub_ps(vx1, vy);
        t2 = _mm512_sub_ps(vx2, vy);
        t3 = _mm512_sub_ps(vx3, vy);
        a01 = _mm512_fmadd_ps(t0, t0, a01);
        a11 = _mm512_fmadd_ps(t1, t1, a11);
        a21 = _mm512_fmadd_ps(t2, t2, a21);
        a31 = _mm512_fmadd_ps(t3, t3, a31);

        vy = _mm512_maskz_loadu_ps(mask, y2 + i);
        t0 = _mm512_sub_ps(vx0, vy);
        t1 = _mm512_sub_ps(vx1, vy);
        t2 = _mm512_sub_ps(vx2, vy);
        t3 = _mm512_sub_ps(vx3, vy);
        a02 = _mm512_fmadd_ps(t0, t0, a02);
        a12 = _mm512_fmadd_ps(t1, t1, a12);
        a22 = _mm512_fmadd_ps(t2, t2, a22);
        a32 = _mm512_fmadd_ps(t3, t3, a32);

        vy = _mm512_maskz_loadu_ps(mask, y3 + i);
        t0 = _mm512_sub_ps(vx0, vy);
        t1 = _mm512_sub_ps(vx1, vy);
        t2 = _mm512_sub_ps(vx2, vy);
        t3 = _mm512_sub_ps(vx3, vy);
        a03 = _mm512_fmadd_ps(t0, t0, a03);
        a13 = _mm512_fmadd_ps(t1, t1, a13);
        a23 = _mm512_fmadd_ps(t2, t2, a23);
        a33 = _mm512_fmadd_ps(t3, t3, a33);
    }

    out[0] = _mm512_reduce_add_ps(a00);
    out[1] = _mm512_reduce_add_ps(a01);
    out[2] = _mm512_reduce_add_ps(a02);
    out[3] = _mm512_reduce_add_ps(a03);
    out[4] = _mm512_reduce_add_ps(a10);
    out[5] = _mm512_reduce_add_ps(a11);
    out[6] = _mm512_reduce_add_ps(a12);
    out[7] = _mm512_reduce_add_ps(a13);
    out[8] = _mm512_reduce_add_ps(a20);
    out[9] = _mm512_reduce_add_ps(a21);
    out[10] = _mm512_reduce_add_ps(a22);
    out[11] = _mm512_reduce_add_ps(a23);
    out[12] = _mm512_reduce_add_ps(a30);
    out[13] = _mm512_reduce_add_ps(a31);
    out[14] = _mm512_reduce_add_ps(a32);
    out[15] = _mm512_reduce_add_ps(a33);
}

template <>
void fvec_ip_4q_block<SIMDLevel::AVX512>(
        const float* __restrict x0,
        const float* __restrict x1,
        const float* __restrict x2,
        const float* __restrict x3,
        const float* __restrict y,
        size_t d,
        size_t block_ny,
        float* __restrict ip) {
    float* ip0 = ip + 0 * block_ny;
    float* ip1 = ip + 1 * block_ny;
    float* ip2 = ip + 2 * block_ny;
    float* ip3 = ip + 3 * block_ny;

    size_t j = 0;
    // 4 queries x 6 DB vectors = 24 ZMM accumulators + 4 query + 1 DB = 29 ZMM (zero spills!)
    for (; j + 6 <= block_ny; j += 6) {
        const float* y0 = y + (j + 0) * d;
        const float* y1 = y + (j + 1) * d;
        const float* y2 = y + (j + 2) * d;
        const float* y3 = y + (j + 3) * d;
        const float* y4 = y + (j + 4) * d;
        const float* y5 = y + (j + 5) * d;

        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps();
        __m512 a03 = _mm512_setzero_ps(), a04 = _mm512_setzero_ps(), a05 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps();
        __m512 a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps();
        __m512 a23 = _mm512_setzero_ps(), a24 = _mm512_setzero_ps(), a25 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps();
        __m512 a33 = _mm512_setzero_ps(), a34 = _mm512_setzero_ps(), a35 = _mm512_setzero_ps();

        size_t i = 0;
        for (; i + 16 <= d; i += 16) {
            __m512 vx0 = _mm512_loadu_ps(x0 + i);
            __m512 vx1 = _mm512_loadu_ps(x1 + i);
            __m512 vx2 = _mm512_loadu_ps(x2 + i);
            __m512 vx3 = _mm512_loadu_ps(x3 + i);

            __m512 vy = _mm512_loadu_ps(y0 + i);
            a00 = _mm512_fmadd_ps(vx0, vy, a00);
            a10 = _mm512_fmadd_ps(vx1, vy, a10);
            a20 = _mm512_fmadd_ps(vx2, vy, a20);
            a30 = _mm512_fmadd_ps(vx3, vy, a30);

            vy = _mm512_loadu_ps(y1 + i);
            a01 = _mm512_fmadd_ps(vx0, vy, a01);
            a11 = _mm512_fmadd_ps(vx1, vy, a11);
            a21 = _mm512_fmadd_ps(vx2, vy, a21);
            a31 = _mm512_fmadd_ps(vx3, vy, a31);

            vy = _mm512_loadu_ps(y2 + i);
            a02 = _mm512_fmadd_ps(vx0, vy, a02);
            a12 = _mm512_fmadd_ps(vx1, vy, a12);
            a22 = _mm512_fmadd_ps(vx2, vy, a22);
            a32 = _mm512_fmadd_ps(vx3, vy, a32);

            vy = _mm512_loadu_ps(y3 + i);
            a03 = _mm512_fmadd_ps(vx0, vy, a03);
            a13 = _mm512_fmadd_ps(vx1, vy, a13);
            a23 = _mm512_fmadd_ps(vx2, vy, a23);
            a33 = _mm512_fmadd_ps(vx3, vy, a33);

            vy = _mm512_loadu_ps(y4 + i);
            a04 = _mm512_fmadd_ps(vx0, vy, a04);
            a14 = _mm512_fmadd_ps(vx1, vy, a14);
            a24 = _mm512_fmadd_ps(vx2, vy, a24);
            a34 = _mm512_fmadd_ps(vx3, vy, a34);

            vy = _mm512_loadu_ps(y5 + i);
            a05 = _mm512_fmadd_ps(vx0, vy, a05);
            a15 = _mm512_fmadd_ps(vx1, vy, a15);
            a25 = _mm512_fmadd_ps(vx2, vy, a25);
            a35 = _mm512_fmadd_ps(vx3, vy, a35);
        }

        if (i < d) {
            __mmask16 mask = static_cast<__mmask16>((1u << (d - i)) - 1u);
            __m512 vx0 = _mm512_maskz_loadu_ps(mask, x0 + i);
            __m512 vx1 = _mm512_maskz_loadu_ps(mask, x1 + i);
            __m512 vx2 = _mm512_maskz_loadu_ps(mask, x2 + i);
            __m512 vx3 = _mm512_maskz_loadu_ps(mask, x3 + i);

            __m512 vy = _mm512_maskz_loadu_ps(mask, y0 + i);
            a00 = _mm512_fmadd_ps(vx0, vy, a00); a10 = _mm512_fmadd_ps(vx1, vy, a10);
            a20 = _mm512_fmadd_ps(vx2, vy, a20); a30 = _mm512_fmadd_ps(vx3, vy, a30);
            vy = _mm512_maskz_loadu_ps(mask, y1 + i);
            a01 = _mm512_fmadd_ps(vx0, vy, a01); a11 = _mm512_fmadd_ps(vx1, vy, a11);
            a21 = _mm512_fmadd_ps(vx2, vy, a21); a31 = _mm512_fmadd_ps(vx3, vy, a31);
            vy = _mm512_maskz_loadu_ps(mask, y2 + i);
            a02 = _mm512_fmadd_ps(vx0, vy, a02); a12 = _mm512_fmadd_ps(vx1, vy, a12);
            a22 = _mm512_fmadd_ps(vx2, vy, a22); a32 = _mm512_fmadd_ps(vx3, vy, a32);
            vy = _mm512_maskz_loadu_ps(mask, y3 + i);
            a03 = _mm512_fmadd_ps(vx0, vy, a03); a13 = _mm512_fmadd_ps(vx1, vy, a13);
            a23 = _mm512_fmadd_ps(vx2, vy, a23); a33 = _mm512_fmadd_ps(vx3, vy, a33);
            vy = _mm512_maskz_loadu_ps(mask, y4 + i);
            a04 = _mm512_fmadd_ps(vx0, vy, a04); a14 = _mm512_fmadd_ps(vx1, vy, a14);
            a24 = _mm512_fmadd_ps(vx2, vy, a24); a34 = _mm512_fmadd_ps(vx3, vy, a34);
            vy = _mm512_maskz_loadu_ps(mask, y5 + i);
            a05 = _mm512_fmadd_ps(vx0, vy, a05); a15 = _mm512_fmadd_ps(vx1, vy, a15);
            a25 = _mm512_fmadd_ps(vx2, vy, a25); a35 = _mm512_fmadd_ps(vx3, vy, a35);
        }

        ip0[j + 0] = _mm512_reduce_add_ps(a00); ip0[j + 1] = _mm512_reduce_add_ps(a01);
        ip0[j + 2] = _mm512_reduce_add_ps(a02); ip0[j + 3] = _mm512_reduce_add_ps(a03);
        ip0[j + 4] = _mm512_reduce_add_ps(a04); ip0[j + 5] = _mm512_reduce_add_ps(a05);

        ip1[j + 0] = _mm512_reduce_add_ps(a10); ip1[j + 1] = _mm512_reduce_add_ps(a11);
        ip1[j + 2] = _mm512_reduce_add_ps(a12); ip1[j + 3] = _mm512_reduce_add_ps(a13);
        ip1[j + 4] = _mm512_reduce_add_ps(a14); ip1[j + 5] = _mm512_reduce_add_ps(a15);

        ip2[j + 0] = _mm512_reduce_add_ps(a20); ip2[j + 1] = _mm512_reduce_add_ps(a21);
        ip2[j + 2] = _mm512_reduce_add_ps(a22); ip2[j + 3] = _mm512_reduce_add_ps(a23);
        ip2[j + 4] = _mm512_reduce_add_ps(a24); ip2[j + 5] = _mm512_reduce_add_ps(a25);

        ip3[j + 0] = _mm512_reduce_add_ps(a30); ip3[j + 1] = _mm512_reduce_add_ps(a31);
        ip3[j + 2] = _mm512_reduce_add_ps(a32); ip3[j + 3] = _mm512_reduce_add_ps(a33);
        ip3[j + 4] = _mm512_reduce_add_ps(a34); ip3[j + 5] = _mm512_reduce_add_ps(a35);
    }

    for (; j < block_ny; ++j) {
        const float* yj = y + j * d;
        ip0[j] = fvec_inner_product<SIMDLevel::AVX512>(x0, yj, d);
        ip1[j] = fvec_inner_product<SIMDLevel::AVX512>(x1, yj, d);
        ip2[j] = fvec_inner_product<SIMDLevel::AVX512>(x2, yj, d);
        ip3[j] = fvec_inner_product<SIMDLevel::AVX512>(x3, yj, d);
    }
}

} // namespace faiss

#include <faiss/utils/simd_impl/gemm_packed_inl.h>

namespace faiss {

template <>
void knn_L2sqr_packed_impl<SIMDLevel::AVX512>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2) {
    gemm_packed_detail::knn_L2sqr_packed_core<SIMDLevel::AVX512>(
            x, y, d, nx, ny, k, vals, ids, y_norm2);
}

template <>
size_t ivf_flat_scan_packed_l2<SIMDLevel::AVX512>(
        size_t nq,
        const float* const* queries,
        size_t list_size,
        const float* y,
        const idx_t* ids,
        size_t d,
        InvertedListScanner::MultiQueryHits* hits) {
    return gemm_packed_detail::ivf_flat_scan_packed_l2_core<SIMDLevel::AVX512>(
            nq, queries, list_size, y, ids, d, hits);
}

template <>
void knn_inner_product_packed_impl<SIMDLevel::AVX512>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids) {
    gemm_packed_detail::knn_inner_product_packed_core<SIMDLevel::AVX512>(
            x, y, d, nx, ny, k, vals, ids);
}

template <>
size_t ivf_flat_scan_packed_ip<SIMDLevel::AVX512>(
        size_t nq,
        const float* const* queries,
        size_t list_size,
        const float* y,
        const idx_t* ids,
        size_t d,
        InvertedListScanner::MultiQueryHits* hits) {
    return gemm_packed_detail::ivf_flat_scan_packed_ip_core<SIMDLevel::AVX512>(
            nq, queries, list_size, y, ids, d, hits);
}

} // namespace faiss
