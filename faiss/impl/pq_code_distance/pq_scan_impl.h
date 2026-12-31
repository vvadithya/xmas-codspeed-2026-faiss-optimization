/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#ifndef THE_SIMD_LEVEL
#error "THE_SIMD_LEVEL must be defined before including pq_scan_impl.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include <faiss/impl/pq_code_distance/pq_code_distance-inl.h>
#include <faiss/utils/Heap.h>

namespace faiss {
namespace pq_code_distance {

namespace {

template <class C, class PQCodeDist>
void pq_scan_8bit_at_level(
        size_t M,
        const float* dis_table,
        const uint8_t* codes,
        size_t ncodes,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids) {
    const size_t code_size = M;

    size_t j = 0;
    for (; j + 3 < ncodes; j += 4) {
        float d0, d1, d2, d3;
        PQCodeDist::distance_four_codes(
                M,
                8,
                dis_table,
                codes + j * code_size,
                codes + (j + 1) * code_size,
                codes + (j + 2) * code_size,
                codes + (j + 3) * code_size,
                d0,
                d1,
                d2,
                d3);

        if (C::cmp(heap_dis[0], d0)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, d0, j);
        }
        if (C::cmp(heap_dis[0], d1)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, d1, j + 1);
        }
        if (C::cmp(heap_dis[0], d2)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, d2, j + 2);
        }
        if (C::cmp(heap_dis[0], d3)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, d3, j + 3);
        }
    }

    for (; j < ncodes; j++) {
        float dis = PQCodeDist::distance_single_code(
                M, 8, dis_table, codes + j * code_size);
        if (C::cmp(heap_dis[0], dis)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, dis, j);
        }
    }
}

void pq_distances_8bit_blocked_l1(
        size_t M,
        const float* dis_table,
        const float* code_bias,
        float dis0,
        const uint8_t* codes,
        size_t ncodes,
        float* out_dis) {
    constexpr size_t kBlock = 64;
    constexpr size_t ksub = 256;
    for (size_t j0 = 0; j0 < ncodes; j0 += kBlock) {
        const size_t nb = std::min(kBlock, ncodes - j0);
        const uint8_t* block = codes + j0 * M;
        float* acc = out_dis + j0;
        if (code_bias != nullptr) {
            for (size_t b = 0; b < nb; ++b) {
                acc[b] = code_bias[j0 + b] + dis0;
            }
        } else {
            std::fill(acc, acc + nb, dis0);
        }
        const float* tab = dis_table;
        size_t m = 0;
        for (; m + 4 <= M; m += 4, tab += 4 * ksub) {
            const uint8_t* c = block + m;
            size_t b = 0;
            for (; b + 4 <= nb; b += 4) {
                uint32_t w0, w1, w2, w3;
                std::memcpy(&w0, c + (b + 0) * M, sizeof(w0));
                std::memcpy(&w1, c + (b + 1) * M, sizeof(w1));
                std::memcpy(&w2, c + (b + 2) * M, sizeof(w2));
                std::memcpy(&w3, c + (b + 3) * M, sizeof(w3));
                acc[b + 0] += (tab[w0 & 255] + tab[ksub + ((w0 >> 8) & 255)]) +
                        (tab[2 * ksub + ((w0 >> 16) & 255)] +
                         tab[3 * ksub + (w0 >> 24)]);
                acc[b + 1] += (tab[w1 & 255] + tab[ksub + ((w1 >> 8) & 255)]) +
                        (tab[2 * ksub + ((w1 >> 16) & 255)] +
                         tab[3 * ksub + (w1 >> 24)]);
                acc[b + 2] += (tab[w2 & 255] + tab[ksub + ((w2 >> 8) & 255)]) +
                        (tab[2 * ksub + ((w2 >> 16) & 255)] +
                         tab[3 * ksub + (w2 >> 24)]);
                acc[b + 3] += (tab[w3 & 255] + tab[ksub + ((w3 >> 8) & 255)]) +
                        (tab[2 * ksub + ((w3 >> 16) & 255)] +
                         tab[3 * ksub + (w3 >> 24)]);
            }
            for (; b < nb; ++b) {
                uint32_t w0;
                std::memcpy(&w0, c + b * M, sizeof(w0));
                acc[b] += (tab[w0 & 255] + tab[ksub + ((w0 >> 8) & 255)]) +
                        (tab[2 * ksub + ((w0 >> 16) & 255)] +
                         tab[3 * ksub + (w0 >> 24)]);
            }
        }
        for (; m < M; ++m, tab += ksub) {
            const uint8_t* c = block + m;
            for (size_t b = 0; b < nb; ++b) {
                acc[b] += tab[c[b * M]];
            }
        }
    }
}

} // anonymous namespace

template <SIMDLevel SL>
void pq_scan_8bit_impl(
        size_t M,
        const float* dis_table,
        const uint8_t* codes,
        size_t ncodes,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids,
        bool max_heap);

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization,facebook-modularize-issue-check)
template <>
void pq_scan_8bit_impl<THE_SIMD_LEVEL>(
        size_t M,
        const float* dis_table,
        const uint8_t* codes,
        size_t ncodes,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids,
        bool max_heap) {
    auto scan = [&]<class PQCodeDist>() {
        if (max_heap) {
            pq_scan_8bit_at_level<CMax<float, int64_t>, PQCodeDist>(
                    M, dis_table, codes, ncodes, k, heap_dis, heap_ids);
        } else {
            pq_scan_8bit_at_level<CMin<float, int64_t>, PQCodeDist>(
                    M, dis_table, codes, ncodes, k, heap_dis, heap_ids);
        }
    };
    if constexpr (has_scalar_8bit_kernel<THE_SIMD_LEVEL>()) {
        if (use_scalar_8bit_kernel<THE_SIMD_LEVEL>(M)) {
            scan.template
            operator()<PQCodeDistanceScalar8Dist<THE_SIMD_LEVEL>>();
            return;
        }
    }
    scan.template operator()<PQCodeDistance<PQDecoder8, THE_SIMD_LEVEL>>();
}

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization,facebook-modularize-issue-check)
template <>
void pq_distances_8bit_impl<THE_SIMD_LEVEL>(
        size_t M,
        const float* dis_table,
        const uint8_t* codes,
        size_t ncodes,
        float* out_dis) {
    if constexpr (has_scalar_8bit_kernel<THE_SIMD_LEVEL>()) {
        if (use_scalar_8bit_kernel<THE_SIMD_LEVEL>(M)) {
            pq_distances_8bit_blocked_l1(
                    M, dis_table, nullptr, 0.0f, codes, ncodes, out_dis);
            return;
        }
    }
    using PQCodeDist = PQCodeDistance<PQDecoder8, THE_SIMD_LEVEL>;
    size_t j = 0;
    for (; j + 4 <= ncodes; j += 4) {
        PQCodeDist::distance_four_codes(
                M,
                8,
                dis_table,
                codes + (j + 0) * M,
                codes + (j + 1) * M,
                codes + (j + 2) * M,
                codes + (j + 3) * M,
                out_dis[j + 0],
                out_dis[j + 1],
                out_dis[j + 2],
                out_dis[j + 3]);
    }
    for (; j < ncodes; ++j) {
        out_dis[j] =
                PQCodeDist::distance_single_code(M, 8, dis_table, codes + j * M);
    }
}

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization,facebook-modularize-issue-check)
template <>
size_t pq_scan_8bit_with_bias_impl<THE_SIMD_LEVEL>(
        size_t M,
        const float* dis_table,
        const float* code_bias,
        float dis0,
        const uint8_t* codes,
        const int64_t* ids,
        size_t ncodes,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids) {
    size_t nheap = 0;
    float thresh = heap_dis[0];
    if constexpr (has_scalar_8bit_kernel<THE_SIMD_LEVEL>()) {
        if (use_scalar_8bit_kernel<THE_SIMD_LEVEL>(M)) {
            constexpr size_t kBlock = 64;
            alignas(64) float acc[kBlock];
            for (size_t j0 = 0; j0 < ncodes; j0 += kBlock) {
                const size_t nb = std::min(kBlock, ncodes - j0);
                pq_distances_8bit_blocked_l1(
                        M,
                        dis_table,
                        code_bias + j0,
                        dis0,
                        codes + j0 * M,
                        nb,
                        acc);
                for (size_t b = 0; b < nb; ++b) {
                    if (acc[b] < thresh) {
                        maxheap_replace_top(
                                k, heap_dis, heap_ids, acc[b], ids[j0 + b]);
                        thresh = heap_dis[0];
                        nheap++;
                    }
                }
            }
            return nheap;
        }
    }
    using PQCodeDist = PQCodeDistance<PQDecoder8, THE_SIMD_LEVEL>;
    size_t j = 0;
    for (; j + 4 <= ncodes; j += 4) {
        float d0, d1, d2, d3;
        PQCodeDist::distance_four_codes(
                M,
                8,
                dis_table,
                codes + (j + 0) * M,
                codes + (j + 1) * M,
                codes + (j + 2) * M,
                codes + (j + 3) * M,
                d0,
                d1,
                d2,
                d3);
        d0 += code_bias[j + 0] + dis0;
        d1 += code_bias[j + 1] + dis0;
        d2 += code_bias[j + 2] + dis0;
        d3 += code_bias[j + 3] + dis0;
        if (d0 < thresh) {
            maxheap_replace_top(k, heap_dis, heap_ids, d0, ids[j + 0]);
            thresh = heap_dis[0];
            nheap++;
        }
        if (d1 < thresh) {
            maxheap_replace_top(k, heap_dis, heap_ids, d1, ids[j + 1]);
            thresh = heap_dis[0];
            nheap++;
        }
        if (d2 < thresh) {
            maxheap_replace_top(k, heap_dis, heap_ids, d2, ids[j + 2]);
            thresh = heap_dis[0];
            nheap++;
        }
        if (d3 < thresh) {
            maxheap_replace_top(k, heap_dis, heap_ids, d3, ids[j + 3]);
            thresh = heap_dis[0];
            nheap++;
        }
    }
    for (; j < ncodes; ++j) {
        float dis = PQCodeDist::distance_single_code(
                            M, 8, dis_table, codes + j * M) +
                code_bias[j] + dis0;
        if (dis < thresh) {
            maxheap_replace_top(k, heap_dis, heap_ids, dis, ids[j]);
            thresh = heap_dis[0];
            nheap++;
        }
    }
    return nheap;
}

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization,facebook-modularize-issue-check)
template <>
void pq_compute_neg2_ip_table_impl<THE_SIMD_LEVEL>(
        size_t M,
        size_t dsub,
        const float* __restrict centroids,
        const float* __restrict xq,
        float* __restrict neg2_tab) {
    constexpr size_t ksub = 256;
#if defined(__AVX512F__)
    if (dsub == 8) {
        const __m512 v_m2 = _mm512_set1_ps(-2.0f);
        for (size_t m = 0; m < M; ++m) {
            const __m256 q8 = _mm256_loadu_ps(xq + m * 8);
            const __m512 q16 = _mm512_mul_ps(
                    _mm512_insertf32x8(_mm512_castps256_ps512(q8), q8, 1),
                    v_m2);
            const float* cm = centroids + m * (ksub * 8);
            float* out = neg2_tab + m * ksub;
            for (size_t c = 0; c < ksub; c += 4) {
                const __m512 p01 =
                        _mm512_mul_ps(q16, _mm512_loadu_ps(cm + (c + 0) * 8));
                const __m512 p23 =
                        _mm512_mul_ps(q16, _mm512_loadu_ps(cm + (c + 2) * 8));
                const __m256 p0 = _mm512_castps512_ps256(p01);
                const __m256 p1 = _mm512_extractf32x8_ps(p01, 1);
                const __m256 p2 = _mm512_castps512_ps256(p23);
                const __m256 p3 = _mm512_extractf32x8_ps(p23, 1);
                const __m256 h01 = _mm256_hadd_ps(p0, p1);
                const __m256 h23 = _mm256_hadd_ps(p2, p3);
                const __m256 h0123 = _mm256_hadd_ps(h01, h23);
                const __m128 res = _mm_add_ps(
                        _mm256_castps256_ps128(h0123),
                        _mm256_extractf128_ps(h0123, 1));
                _mm_storeu_ps(out + c, res);
            }
        }
        return;
    }
#elif defined(__AVX2__)
    if (dsub == 8) {
        const __m256 v_m2 = _mm256_set1_ps(-2.0f);
        for (size_t m = 0; m < M; ++m) {
            const __m256 q =
                    _mm256_mul_ps(_mm256_loadu_ps(xq + m * 8), v_m2);
            const float* cm = centroids + m * (ksub * 8);
            float* out = neg2_tab + m * ksub;
            for (size_t c = 0; c < ksub; c += 4) {
                const __m256 p0 =
                        _mm256_mul_ps(q, _mm256_loadu_ps(cm + (c + 0) * 8));
                const __m256 p1 =
                        _mm256_mul_ps(q, _mm256_loadu_ps(cm + (c + 1) * 8));
                const __m256 p2 =
                        _mm256_mul_ps(q, _mm256_loadu_ps(cm + (c + 2) * 8));
                const __m256 p3 =
                        _mm256_mul_ps(q, _mm256_loadu_ps(cm + (c + 3) * 8));
                const __m256 h01 = _mm256_hadd_ps(p0, p1);
                const __m256 h23 = _mm256_hadd_ps(p2, p3);
                const __m256 h0123 = _mm256_hadd_ps(h01, h23);
                const __m128 res = _mm_add_ps(
                        _mm256_castps256_ps128(h0123),
                        _mm256_extractf128_ps(h0123, 1));
                _mm_storeu_ps(out + c, res);
            }
        }
        return;
    }
#endif
    for (size_t m = 0; m < M; ++m) {
        const float* xm = xq + m * dsub;
        const float* cm = centroids + m * (ksub * dsub);
        float* out = neg2_tab + m * ksub;
        for (size_t c = 0; c < ksub; ++c) {
            const float* y = cm + c * dsub;
            float s = 0.0f;
            for (size_t j = 0; j < dsub; ++j) {
                s += xm[j] * y[j];
            }
            out[c] = -2.0f * s;
        }
    }
}

} // namespace pq_code_distance
} // namespace faiss
