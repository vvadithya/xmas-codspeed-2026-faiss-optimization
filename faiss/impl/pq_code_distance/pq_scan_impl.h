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
#include <vector>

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
    if (M >= 16) {
        pq_distances_8bit_blocked_l1(
                M, dis_table, nullptr, 0.0f, codes, ncodes, out_dis);
        return;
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
    bool use_blocked_l1 = false;
    if constexpr (has_scalar_8bit_kernel<THE_SIMD_LEVEL>()) {
        use_blocked_l1 = use_scalar_8bit_kernel<THE_SIMD_LEVEL>(M);
    } else if constexpr (
            THE_SIMD_LEVEL == SIMDLevel::AVX2 ||
            THE_SIMD_LEVEL == SIMDLevel::AVX512) {
        use_blocked_l1 = (M >= 16);
    }
    if (use_blocked_l1) {
        constexpr size_t kBlock = 64;
        alignas(64) float acc[kBlock];
        for (size_t j0 = 0; j0 < ncodes; j0 += kBlock) {
            const size_t nb = std::min(kBlock, ncodes - j0);
            if (j0 + kBlock < ncodes) {
                const uint8_t* pc = codes + (j0 + kBlock) * M;
                const float* pb = code_bias + j0 + kBlock;
                const size_t next_nb = std::min(kBlock, ncodes - (j0 + kBlock));
                const size_t pbytes = std::min<size_t>(next_nb * M, 1024);
                for (size_t off = 0; off < pbytes; off += 64) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(pc + off, 0, 1);
#endif
                }
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(pb, 0, 1);
#endif
            }
            pq_distances_8bit_blocked_l1(
                    M,
                    dis_table,
                    code_bias + j0,
                    dis0,
                    codes + j0 * M,
                    nb,
                    acc);
            size_t b = 0;
#if defined(__AVX512F__)
            __m512 v_thr = _mm512_set1_ps(thresh);
            for (; b + 16 <= nb; b += 16) {
                uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(
                        _mm512_load_ps(acc + b), v_thr, _CMP_LT_OQ));
                while (m) {
                    const int bit = __builtin_ctz(m);
                    m &= m - 1;
                    const size_t idx_b = b + static_cast<size_t>(bit);
                    if (acc[idx_b] < thresh) {
                        maxheap_replace_top(
                                k,
                                heap_dis,
                                heap_ids,
                                acc[idx_b],
                                ids[j0 + idx_b]);
                        thresh = heap_dis[0];
                        v_thr = _mm512_set1_ps(thresh);
                        nheap++;
                    }
                }
            }
#elif defined(__AVX2__)
            __m256 v_thr = _mm256_set1_ps(thresh);
            for (; b + 8 <= nb; b += 8) {
                int m = _mm256_movemask_ps(_mm256_cmp_ps(
                        _mm256_load_ps(acc + b), v_thr, _CMP_LT_OQ));
                while (m) {
                    const int bit = __builtin_ctz(m);
                    m &= m - 1;
                    const size_t idx_b = b + static_cast<size_t>(bit);
                    if (acc[idx_b] < thresh) {
                        maxheap_replace_top(
                                k,
                                heap_dis,
                                heap_ids,
                                acc[idx_b],
                                ids[j0 + idx_b]);
                        thresh = heap_dis[0];
                        v_thr = _mm256_set1_ps(thresh);
                        nheap++;
                    }
                }
            }
#endif
            for (; b < nb; ++b) {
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

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization,facebook-modularize-issue-check)
template <>
void pq_compute_neg2_ip_table_group_impl<THE_SIMD_LEVEL>(
        size_t M,
        size_t dsub,
        const float* __restrict centroids,
        size_t nq_g,
        const float* const* qs,
        float* __restrict T_out) {
    constexpr size_t ksub = 256;
    constexpr size_t W = pq_group_width<THE_SIMD_LEVEL>();
#if defined(__AVX512F__)
    if constexpr (W == 16) {
        alignas(64) float q_t[64 * 16];
        std::vector<float> q_t_heap;
        float* qt = q_t;
        if (dsub > 64) {
            q_t_heap.resize(dsub * 16);
            qt = q_t_heap.data();
        }
        for (size_t m = 0; m < M; ++m) {
            const size_t dim0 = m * dsub;
            for (size_t j = 0; j < dsub; ++j) {
                float* dst = qt + j * 16;
                for (size_t u = 0; u < nq_g; ++u) {
                    dst[u] = -2.0f * qs[u][dim0 + j];
                }
                for (size_t u = nq_g; u < 16; ++u) {
                    dst[u] = 0.0f;
                }
            }
            const float* cm = centroids + m * (ksub * dsub);
            float* out_m = T_out + m * (ksub * 16);
            if (dsub == 8) {
                const __m512 r0 = _mm512_load_ps(qt + 0 * 16);
                const __m512 r1 = _mm512_load_ps(qt + 1 * 16);
                const __m512 r2 = _mm512_load_ps(qt + 2 * 16);
                const __m512 r3 = _mm512_load_ps(qt + 3 * 16);
                const __m512 r4 = _mm512_load_ps(qt + 4 * 16);
                const __m512 r5 = _mm512_load_ps(qt + 5 * 16);
                const __m512 r6 = _mm512_load_ps(qt + 6 * 16);
                const __m512 r7 = _mm512_load_ps(qt + 7 * 16);
                for (size_t c = 0; c < ksub; c += 4) {
                    const float* y0 = cm + (c + 0) * 8;
                    const float* y1 = cm + (c + 1) * 8;
                    const float* y2 = cm + (c + 2) * 8;
                    const float* y3 = cm + (c + 3) * 8;
                    __m512 a0 = _mm512_mul_ps(r0, _mm512_set1_ps(y0[0]));
                    __m512 a1 = _mm512_mul_ps(r0, _mm512_set1_ps(y1[0]));
                    __m512 a2 = _mm512_mul_ps(r0, _mm512_set1_ps(y2[0]));
                    __m512 a3 = _mm512_mul_ps(r0, _mm512_set1_ps(y3[0]));
                    a0 = _mm512_fmadd_ps(r1, _mm512_set1_ps(y0[1]), a0);
                    a1 = _mm512_fmadd_ps(r1, _mm512_set1_ps(y1[1]), a1);
                    a2 = _mm512_fmadd_ps(r1, _mm512_set1_ps(y2[1]), a2);
                    a3 = _mm512_fmadd_ps(r1, _mm512_set1_ps(y3[1]), a3);
                    a0 = _mm512_fmadd_ps(r2, _mm512_set1_ps(y0[2]), a0);
                    a1 = _mm512_fmadd_ps(r2, _mm512_set1_ps(y1[2]), a1);
                    a2 = _mm512_fmadd_ps(r2, _mm512_set1_ps(y2[2]), a2);
                    a3 = _mm512_fmadd_ps(r2, _mm512_set1_ps(y3[2]), a3);
                    a0 = _mm512_fmadd_ps(r3, _mm512_set1_ps(y0[3]), a0);
                    a1 = _mm512_fmadd_ps(r3, _mm512_set1_ps(y1[3]), a1);
                    a2 = _mm512_fmadd_ps(r3, _mm512_set1_ps(y2[3]), a2);
                    a3 = _mm512_fmadd_ps(r3, _mm512_set1_ps(y3[3]), a3);
                    a0 = _mm512_fmadd_ps(r4, _mm512_set1_ps(y0[4]), a0);
                    a1 = _mm512_fmadd_ps(r4, _mm512_set1_ps(y1[4]), a1);
                    a2 = _mm512_fmadd_ps(r4, _mm512_set1_ps(y2[4]), a2);
                    a3 = _mm512_fmadd_ps(r4, _mm512_set1_ps(y3[4]), a3);
                    a0 = _mm512_fmadd_ps(r5, _mm512_set1_ps(y0[5]), a0);
                    a1 = _mm512_fmadd_ps(r5, _mm512_set1_ps(y1[5]), a1);
                    a2 = _mm512_fmadd_ps(r5, _mm512_set1_ps(y2[5]), a2);
                    a3 = _mm512_fmadd_ps(r5, _mm512_set1_ps(y3[5]), a3);
                    a0 = _mm512_fmadd_ps(r6, _mm512_set1_ps(y0[6]), a0);
                    a1 = _mm512_fmadd_ps(r6, _mm512_set1_ps(y1[6]), a1);
                    a2 = _mm512_fmadd_ps(r6, _mm512_set1_ps(y2[6]), a2);
                    a3 = _mm512_fmadd_ps(r6, _mm512_set1_ps(y3[6]), a3);
                    a0 = _mm512_fmadd_ps(r7, _mm512_set1_ps(y0[7]), a0);
                    a1 = _mm512_fmadd_ps(r7, _mm512_set1_ps(y1[7]), a1);
                    a2 = _mm512_fmadd_ps(r7, _mm512_set1_ps(y2[7]), a2);
                    a3 = _mm512_fmadd_ps(r7, _mm512_set1_ps(y3[7]), a3);
                    _mm512_store_ps(out_m + (c + 0) * 16, a0);
                    _mm512_store_ps(out_m + (c + 1) * 16, a1);
                    _mm512_store_ps(out_m + (c + 2) * 16, a2);
                    _mm512_store_ps(out_m + (c + 3) * 16, a3);
                }
            } else {
                for (size_t c = 0; c < ksub; c += 4) {
                    const float* y0 = cm + (c + 0) * dsub;
                    const float* y1 = cm + (c + 1) * dsub;
                    const float* y2 = cm + (c + 2) * dsub;
                    const float* y3 = cm + (c + 3) * dsub;
                    __m512 a0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps();
                    __m512 a3 = _mm512_setzero_ps();
                    for (size_t j = 0; j < dsub; ++j) {
                        const __m512 qj = _mm512_loadu_ps(qt + j * 16);
                        a0 = _mm512_fmadd_ps(qj, _mm512_set1_ps(y0[j]), a0);
                        a1 = _mm512_fmadd_ps(qj, _mm512_set1_ps(y1[j]), a1);
                        a2 = _mm512_fmadd_ps(qj, _mm512_set1_ps(y2[j]), a2);
                        a3 = _mm512_fmadd_ps(qj, _mm512_set1_ps(y3[j]), a3);
                    }
                    _mm512_store_ps(out_m + (c + 0) * 16, a0);
                    _mm512_store_ps(out_m + (c + 1) * 16, a1);
                    _mm512_store_ps(out_m + (c + 2) * 16, a2);
                    _mm512_store_ps(out_m + (c + 3) * 16, a3);
                }
            }
        }
        return;
    }
#elif defined(__AVX2__)
    if constexpr (W == 8) {
        alignas(32) float q_t[64 * 8];
        std::vector<float> q_t_heap;
        float* qt = q_t;
        if (dsub > 64) {
            q_t_heap.resize(dsub * 8);
            qt = q_t_heap.data();
        }
        for (size_t m = 0; m < M; ++m) {
            const size_t dim0 = m * dsub;
            for (size_t j = 0; j < dsub; ++j) {
                float* dst = qt + j * 8;
                for (size_t u = 0; u < nq_g; ++u) {
                    dst[u] = -2.0f * qs[u][dim0 + j];
                }
                for (size_t u = nq_g; u < 8; ++u) {
                    dst[u] = 0.0f;
                }
            }
            const float* cm = centroids + m * (ksub * dsub);
            float* out_m = T_out + m * (ksub * 8);
            if (dsub == 8) {
                const __m256 r0 = _mm256_load_ps(qt + 0 * 8);
                const __m256 r1 = _mm256_load_ps(qt + 1 * 8);
                const __m256 r2 = _mm256_load_ps(qt + 2 * 8);
                const __m256 r3 = _mm256_load_ps(qt + 3 * 8);
                const __m256 r4 = _mm256_load_ps(qt + 4 * 8);
                const __m256 r5 = _mm256_load_ps(qt + 5 * 8);
                const __m256 r6 = _mm256_load_ps(qt + 6 * 8);
                const __m256 r7 = _mm256_load_ps(qt + 7 * 8);
                for (size_t c = 0; c < ksub; c += 4) {
                    const float* y0 = cm + (c + 0) * 8;
                    const float* y1 = cm + (c + 1) * 8;
                    const float* y2 = cm + (c + 2) * 8;
                    const float* y3 = cm + (c + 3) * 8;
                    __m256 a0 = _mm256_mul_ps(r0, _mm256_broadcast_ss(y0 + 0));
                    __m256 a1 = _mm256_mul_ps(r0, _mm256_broadcast_ss(y1 + 0));
                    __m256 a2 = _mm256_mul_ps(r0, _mm256_broadcast_ss(y2 + 0));
                    __m256 a3 = _mm256_mul_ps(r0, _mm256_broadcast_ss(y3 + 0));
                    a0 = _mm256_fmadd_ps(r1, _mm256_broadcast_ss(y0 + 1), a0);
                    a1 = _mm256_fmadd_ps(r1, _mm256_broadcast_ss(y1 + 1), a1);
                    a2 = _mm256_fmadd_ps(r1, _mm256_broadcast_ss(y2 + 1), a2);
                    a3 = _mm256_fmadd_ps(r1, _mm256_broadcast_ss(y3 + 1), a3);
                    a0 = _mm256_fmadd_ps(r2, _mm256_broadcast_ss(y0 + 2), a0);
                    a1 = _mm256_fmadd_ps(r2, _mm256_broadcast_ss(y1 + 2), a1);
                    a2 = _mm256_fmadd_ps(r2, _mm256_broadcast_ss(y2 + 2), a2);
                    a3 = _mm256_fmadd_ps(r2, _mm256_broadcast_ss(y3 + 2), a3);
                    a0 = _mm256_fmadd_ps(r3, _mm256_broadcast_ss(y0 + 3), a0);
                    a1 = _mm256_fmadd_ps(r3, _mm256_broadcast_ss(y1 + 3), a1);
                    a2 = _mm256_fmadd_ps(r3, _mm256_broadcast_ss(y2 + 3), a2);
                    a3 = _mm256_fmadd_ps(r3, _mm256_broadcast_ss(y3 + 3), a3);
                    a0 = _mm256_fmadd_ps(r4, _mm256_broadcast_ss(y0 + 4), a0);
                    a1 = _mm256_fmadd_ps(r4, _mm256_broadcast_ss(y1 + 4), a1);
                    a2 = _mm256_fmadd_ps(r4, _mm256_broadcast_ss(y2 + 4), a2);
                    a3 = _mm256_fmadd_ps(r4, _mm256_broadcast_ss(y3 + 4), a3);
                    a0 = _mm256_fmadd_ps(r5, _mm256_broadcast_ss(y0 + 5), a0);
                    a1 = _mm256_fmadd_ps(r5, _mm256_broadcast_ss(y1 + 5), a1);
                    a2 = _mm256_fmadd_ps(r5, _mm256_broadcast_ss(y2 + 5), a2);
                    a3 = _mm256_fmadd_ps(r5, _mm256_broadcast_ss(y3 + 5), a3);
                    a0 = _mm256_fmadd_ps(r6, _mm256_broadcast_ss(y0 + 6), a0);
                    a1 = _mm256_fmadd_ps(r6, _mm256_broadcast_ss(y1 + 6), a1);
                    a2 = _mm256_fmadd_ps(r6, _mm256_broadcast_ss(y2 + 6), a2);
                    a3 = _mm256_fmadd_ps(r6, _mm256_broadcast_ss(y3 + 6), a3);
                    a0 = _mm256_fmadd_ps(r7, _mm256_broadcast_ss(y0 + 7), a0);
                    a1 = _mm256_fmadd_ps(r7, _mm256_broadcast_ss(y1 + 7), a1);
                    a2 = _mm256_fmadd_ps(r7, _mm256_broadcast_ss(y2 + 7), a2);
                    a3 = _mm256_fmadd_ps(r7, _mm256_broadcast_ss(y3 + 7), a3);
                    _mm256_store_ps(out_m + (c + 0) * 8, a0);
                    _mm256_store_ps(out_m + (c + 1) * 8, a1);
                    _mm256_store_ps(out_m + (c + 2) * 8, a2);
                    _mm256_store_ps(out_m + (c + 3) * 8, a3);
                }
            } else {
                for (size_t c = 0; c < ksub; c += 4) {
                    const float* y0 = cm + (c + 0) * dsub;
                    const float* y1 = cm + (c + 1) * dsub;
                    const float* y2 = cm + (c + 2) * dsub;
                    const float* y3 = cm + (c + 3) * dsub;
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    for (size_t j = 0; j < dsub; ++j) {
                        const __m256 qj = _mm256_loadu_ps(qt + j * 8);
                        a0 = _mm256_fmadd_ps(qj, _mm256_broadcast_ss(y0 + j), a0);
                        a1 = _mm256_fmadd_ps(qj, _mm256_broadcast_ss(y1 + j), a1);
                        a2 = _mm256_fmadd_ps(qj, _mm256_broadcast_ss(y2 + j), a2);
                        a3 = _mm256_fmadd_ps(qj, _mm256_broadcast_ss(y3 + j), a3);
                    }
                    _mm256_store_ps(out_m + (c + 0) * 8, a0);
                    _mm256_store_ps(out_m + (c + 1) * 8, a1);
                    _mm256_store_ps(out_m + (c + 2) * 8, a2);
                    _mm256_store_ps(out_m + (c + 3) * 8, a3);
                }
            }
        }
        return;
    }
#endif
    for (size_t m = 0; m < M; ++m) {
        const float* cm = centroids + m * (ksub * dsub);
        float* out_m = T_out + m * (ksub * W);
        for (size_t c = 0; c < ksub; ++c) {
            const float* y = cm + c * dsub;
            for (size_t u = 0; u < nq_g; ++u) {
                const float* xm = qs[u] + m * dsub;
                float s = 0.0f;
                for (size_t j = 0; j < dsub; ++j) {
                    s += xm[j] * y[j];
                }
                out_m[c * W + u] = -2.0f * s;
            }
            for (size_t u = nq_g; u < W; ++u) {
                out_m[c * W + u] = 0.0f;
            }
        }
    }
}

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization,facebook-modularize-issue-check)
template <>
size_t pq_scan_8bit_group_with_bias_impl<THE_SIMD_LEVEL>(
        size_t M,
        const float* __restrict T_lut,
        const float* __restrict code_bias,
        const float* __restrict cdis_vec,
        uint32_t qmask,
        const uint8_t* __restrict codes,
        const int64_t* __restrict ids,
        size_t ncodes,
        size_t k,
        float* const* heap_dis_ptrs,
        int64_t* const* heap_ids_ptrs) {
    constexpr size_t ksub = 256;
    constexpr size_t W = pq_group_width<THE_SIMD_LEVEL>();
    size_t nheap = 0;
#if defined(__AVX512F__)
    if constexpr (W == 16) {
        const int pop = __builtin_popcount(qmask);
        if (pop >= 3) {
            alignas(64) float thr[16];
            for (size_t u = 0; u < 16; ++u) {
                thr[u] = (qmask & (1u << u))
                        ? heap_dis_ptrs[u][0]
                        : -std::numeric_limits<float>::infinity();
            }
            const __m512 v_cdis = _mm512_loadu_ps(cdis_vec);
            __m512 v_thr = _mm512_load_ps(thr);
            const __mmask16 kmask = static_cast<__mmask16>(qmask);
            alignas(64) float dis_arr[16];

            if (ncodes >= 16 && M >= 8) {
                constexpr size_t kJBlk = 64;
                alignas(64) float acc[kJBlk * 16];
                const size_t m_end_mid = M - ((M & 1) ? 1 : 2);
                for (size_t j0 = 0; j0 < ncodes; j0 += kJBlk) {
                    const size_t nj = std::min(kJBlk, ncodes - j0);
                    const uint8_t* cbase = codes + j0 * M;
                    const float* bbase = code_bias + j0;

                    // Tile 0: m = 0, 1 (32 KB T_lut, L1D-hot on Zen 5)
                    {
                        const float* Tm0 = T_lut;
                        const float* Tm1 = T_lut + ksub * 16;
                        for (size_t jj = 0; jj < nj; ++jj) {
                            const uint8_t* c = cbase + jj * M;
                            __m512 a = _mm512_add_ps(
                                    _mm512_set1_ps(bbase[jj]), v_cdis);
                            a = _mm512_add_ps(
                                    a, _mm512_load_ps(Tm0 + size_t(c[0]) * 16));
                            a = _mm512_add_ps(
                                    a, _mm512_load_ps(Tm1 + size_t(c[1]) * 16));
                            _mm512_store_ps(acc + jj * 16, a);
                        }
                    }

                    // Middle tiles: m = 2 .. m_end_mid-1 (step 2)
                    for (size_t m = 2; m < m_end_mid; m += 2) {
                        const float* Tm0 = T_lut + m * ksub * 16;
                        const float* Tm1 = Tm0 + ksub * 16;
                        for (size_t jj = 0; jj < nj; ++jj) {
                            const uint8_t* c = cbase + jj * M + m;
                            __m512 a = _mm512_load_ps(acc + jj * 16);
                            a = _mm512_add_ps(
                                    a, _mm512_load_ps(Tm0 + size_t(c[0]) * 16));
                            a = _mm512_add_ps(
                                    a, _mm512_load_ps(Tm1 + size_t(c[1]) * 16));
                            _mm512_store_ps(acc + jj * 16, a);
                        }
                    }

                    // Final tile: remaining 1 or 2 subquantizers + heap update
                    {
                        const bool has_two = (M - m_end_mid) == 2;
                        const float* Tm0 = T_lut + m_end_mid * ksub * 16;
                        const float* Tm1 = Tm0 + ksub * 16;
                        for (size_t jj = 0; jj < nj; ++jj) {
                            const uint8_t* c = cbase + jj * M + m_end_mid;
                            __m512 v_dis = _mm512_load_ps(acc + jj * 16);
                            v_dis = _mm512_add_ps(
                                    v_dis,
                                    _mm512_load_ps(Tm0 + size_t(c[0]) * 16));
                            if (has_two) {
                                v_dis = _mm512_add_ps(
                                        v_dis,
                                        _mm512_load_ps(
                                                Tm1 + size_t(c[1]) * 16));
                            }
                            uint32_t hit = static_cast<uint32_t>(
                                    _mm512_mask_cmp_ps_mask(
                                            kmask, v_dis, v_thr, _CMP_LT_OQ));
                            if (hit) {
                                _mm512_store_ps(dis_arr, v_dis);
                                const int64_t idj = ids[j0 + jj];
                                while (hit) {
                                    const int u = __builtin_ctz(hit);
                                    hit &= hit - 1;
                                    maxheap_replace_top(
                                            k,
                                            heap_dis_ptrs[u],
                                            heap_ids_ptrs[u],
                                            dis_arr[u],
                                            idj);
                                    thr[u] = heap_dis_ptrs[u][0];
                                    nheap++;
                                }
                                v_thr = _mm512_load_ps(thr);
                            }
                        }
                    }
                }
                return nheap;
            }

            for (size_t j = 0; j < ncodes; ++j) {
                const uint8_t* c = codes + j * M;
                __m512 a0 = _mm512_add_ps(_mm512_set1_ps(code_bias[j]), v_cdis);
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                const float* Tm = T_lut;
                size_t m = 0;
                for (; m + 4 <= M; m += 4, Tm += 4 * ksub * 16) {
                    a0 = _mm512_add_ps(
                            a0, _mm512_load_ps(Tm + size_t(c[m + 0]) * 16));
                    a1 = _mm512_add_ps(
                            a1,
                            _mm512_load_ps(
                                    Tm + (1 * ksub + size_t(c[m + 1])) * 16));
                    a2 = _mm512_add_ps(
                            a2,
                            _mm512_load_ps(
                                    Tm + (2 * ksub + size_t(c[m + 2])) * 16));
                    a3 = _mm512_add_ps(
                            a3,
                            _mm512_load_ps(
                                    Tm + (3 * ksub + size_t(c[m + 3])) * 16));
                }
                for (; m < M; ++m, Tm += ksub * 16) {
                    a0 = _mm512_add_ps(
                            a0, _mm512_load_ps(Tm + size_t(c[m]) * 16));
                }
                const __m512 v_dis = _mm512_add_ps(
                        _mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
                uint32_t hit = static_cast<uint32_t>(
                        _mm512_mask_cmp_ps_mask(kmask, v_dis, v_thr, _CMP_LT_OQ));
                if (hit) {
                    _mm512_store_ps(dis_arr, v_dis);
                    const int64_t idj = ids[j];
                    while (hit) {
                        const int u = __builtin_ctz(hit);
                        hit &= hit - 1;
                        maxheap_replace_top(
                                k,
                                heap_dis_ptrs[u],
                                heap_ids_ptrs[u],
                                dis_arr[u],
                                idj);
                        thr[u] = heap_dis_ptrs[u][0];
                        nheap++;
                    }
                    v_thr = _mm512_load_ps(thr);
                }
            }
            return nheap;
        }
        uint32_t rem = qmask;
        while (rem) {
            const int u = __builtin_ctz(rem);
            rem &= rem - 1;
            float* hd = heap_dis_ptrs[u];
            int64_t* hi = heap_ids_ptrs[u];
            float th = hd[0];
            const float cdis_u = cdis_vec[u];
            for (size_t j = 0; j < ncodes; ++j) {
                const uint8_t* c = codes + j * M;
                float s0 = code_bias[j] + cdis_u, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                const float* Tm = T_lut + u;
                size_t m = 0;
                for (; m + 4 <= M; m += 4, Tm += 4 * ksub * 16) {
                    s0 += Tm[size_t(c[m + 0]) * 16];
                    s1 += Tm[(1 * ksub + size_t(c[m + 1])) * 16];
                    s2 += Tm[(2 * ksub + size_t(c[m + 2])) * 16];
                    s3 += Tm[(3 * ksub + size_t(c[m + 3])) * 16];
                }
                for (; m < M; ++m, Tm += ksub * 16) {
                    s0 += Tm[size_t(c[m]) * 16];
                }
                const float dis = (s0 + s1) + (s2 + s3);
                if (dis < th) {
                    maxheap_replace_top(k, hd, hi, dis, ids[j]);
                    th = hd[0];
                    nheap++;
                }
            }
        }
        return nheap;
    }
#elif defined(__AVX2__)
    if constexpr (W == 8) {
        const int pop = __builtin_popcount(qmask);
        if (pop >= 2) {
            alignas(32) float thr[8];
            for (size_t u = 0; u < 8; ++u) {
                thr[u] = (qmask & (1u << u))
                        ? heap_dis_ptrs[u][0]
                        : -std::numeric_limits<float>::infinity();
            }
            const __m256 v_cdis = _mm256_loadu_ps(cdis_vec);
            __m256 v_thr = _mm256_load_ps(thr);
            alignas(32) float dis_arr[8];

            for (size_t j = 0; j < ncodes; ++j) {
                const uint8_t* c = codes + j * M;
                __m256 a0 = _mm256_add_ps(_mm256_set1_ps(code_bias[j]), v_cdis);
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                const float* Tm = T_lut;
                size_t m = 0;
                for (; m + 4 <= M; m += 4, Tm += 4 * ksub * 8) {
                    a0 = _mm256_add_ps(
                            a0, _mm256_load_ps(Tm + size_t(c[m + 0]) * 8));
                    a1 = _mm256_add_ps(
                            a1,
                            _mm256_load_ps(
                                    Tm + (1 * ksub + size_t(c[m + 1])) * 8));
                    a2 = _mm256_add_ps(
                            a2,
                            _mm256_load_ps(
                                    Tm + (2 * ksub + size_t(c[m + 2])) * 8));
                    a3 = _mm256_add_ps(
                            a3,
                            _mm256_load_ps(
                                    Tm + (3 * ksub + size_t(c[m + 3])) * 8));
                }
                for (; m < M; ++m, Tm += ksub * 8) {
                    a0 = _mm256_add_ps(
                            a0, _mm256_load_ps(Tm + size_t(c[m]) * 8));
                }
                const __m256 v_dis = _mm256_add_ps(
                        _mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
                int hit = _mm256_movemask_ps(
                                  _mm256_cmp_ps(v_dis, v_thr, _CMP_LT_OQ)) &
                        static_cast<int>(qmask);
                if (hit) {
                    _mm256_store_ps(dis_arr, v_dis);
                    const int64_t idj = ids[j];
                    while (hit) {
                        const int u = __builtin_ctz(hit);
                        hit &= hit - 1;
                        maxheap_replace_top(
                                k,
                                heap_dis_ptrs[u],
                                heap_ids_ptrs[u],
                                dis_arr[u],
                                idj);
                        thr[u] = heap_dis_ptrs[u][0];
                        nheap++;
                    }
                    v_thr = _mm256_load_ps(thr);
                }
            }
            return nheap;
        }
        const int u = __builtin_ctz(qmask);
        float* hd = heap_dis_ptrs[u];
        int64_t* hi = heap_ids_ptrs[u];
        float th = hd[0];
        const float cdis_u = cdis_vec[u];
        for (size_t j = 0; j < ncodes; ++j) {
            const uint8_t* c = codes + j * M;
            float s0 = code_bias[j] + cdis_u, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const float* Tm = T_lut + u;
            size_t m = 0;
            for (; m + 4 <= M; m += 4, Tm += 4 * ksub * 8) {
                s0 += Tm[size_t(c[m + 0]) * 8];
                s1 += Tm[(1 * ksub + size_t(c[m + 1])) * 8];
                s2 += Tm[(2 * ksub + size_t(c[m + 2])) * 8];
                s3 += Tm[(3 * ksub + size_t(c[m + 3])) * 8];
            }
            for (; m < M; ++m, Tm += ksub * 8) {
                s0 += Tm[size_t(c[m]) * 8];
            }
            const float dis = (s0 + s1) + (s2 + s3);
            if (dis < th) {
                maxheap_replace_top(k, hd, hi, dis, ids[j]);
                th = hd[0];
                nheap++;
            }
        }
        return nheap;
    }
#endif
    uint32_t rem = qmask;
    while (rem) {
        const int u = __builtin_ctz(rem);
        rem &= rem - 1;
        float* hd = heap_dis_ptrs[u];
        int64_t* hi = heap_ids_ptrs[u];
        float th = hd[0];
        const float cdis_u = cdis_vec[u];
        for (size_t j = 0; j < ncodes; ++j) {
            const uint8_t* c = codes + j * M;
            float dis = code_bias[j] + cdis_u;
            const float* Tm = T_lut + u;
            for (size_t m = 0; m < M; ++m, Tm += ksub * W) {
                dis += Tm[size_t(c[m]) * W];
            }
            if (dis < th) {
                maxheap_replace_top(k, hd, hi, dis, ids[j]);
                th = hd[0];
                nheap++;
            }
        }
    }
    return nheap;
}

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization,facebook-modularize-issue-check)
template <>
void pq_scan_8bit_group_flat_impl<THE_SIMD_LEVEL>(
        size_t M,
        const float* __restrict T_lut,
        size_t nq_g,
        const uint8_t* __restrict codes,
        size_t ncodes,
        int64_t id_offset,
        size_t k,
        float* const* heap_dis_ptrs,
        int64_t* const* heap_ids_ptrs,
        bool max_heap) {
    constexpr size_t ksub = 256;
    constexpr size_t W = pq_group_width<THE_SIMD_LEVEL>();
    const uint32_t qmask = (nq_g >= 32) ? ~uint32_t(0)
                                        : ((uint32_t(1) << nq_g) - uint32_t(1));
#if defined(__AVX512F__)
    if constexpr (W == 16) {
        alignas(64) float thr[16];
        for (size_t u = 0; u < 16; ++u) {
            thr[u] = (u < nq_g) ? heap_dis_ptrs[u][0]
                                : (max_heap ? -std::numeric_limits<float>::infinity()
                                            : std::numeric_limits<float>::infinity());
        }
        __m512 v_thr = _mm512_load_ps(thr);
        const __mmask16 kmask = static_cast<__mmask16>(qmask);
        alignas(64) float dis_arr[16];

        for (size_t j = 0; j < ncodes; ++j) {
            const uint8_t* c = codes + j * M;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            const float* Tm = T_lut;
            size_t m = 0;
            for (; m + 4 <= M; m += 4, Tm += 4 * ksub * 16) {
                a0 = _mm512_add_ps(
                        a0, _mm512_load_ps(Tm + size_t(c[m + 0]) * 16));
                a1 = _mm512_add_ps(
                        a1,
                        _mm512_load_ps(
                                Tm + (1 * ksub + size_t(c[m + 1])) * 16));
                a2 = _mm512_add_ps(
                        a2,
                        _mm512_load_ps(
                                Tm + (2 * ksub + size_t(c[m + 2])) * 16));
                a3 = _mm512_add_ps(
                        a3,
                        _mm512_load_ps(
                                Tm + (3 * ksub + size_t(c[m + 3])) * 16));
            }
            for (; m < M; ++m, Tm += ksub * 16) {
                a0 = _mm512_add_ps(a0, _mm512_load_ps(Tm + size_t(c[m]) * 16));
            }
            const __m512 v_dis = _mm512_add_ps(
                    _mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            uint32_t hit = max_heap
                    ? static_cast<uint32_t>(_mm512_mask_cmp_ps_mask(
                              kmask, v_dis, v_thr, _CMP_LT_OQ))
                    : static_cast<uint32_t>(_mm512_mask_cmp_ps_mask(
                              kmask, v_dis, v_thr, _CMP_GT_OQ));
            if (hit) {
                _mm512_store_ps(dis_arr, v_dis);
                const int64_t idj = id_offset + static_cast<int64_t>(j);
                while (hit) {
                    const int u = __builtin_ctz(hit);
                    hit &= hit - 1;
                    if (max_heap) {
                        maxheap_replace_top(
                                k,
                                heap_dis_ptrs[u],
                                heap_ids_ptrs[u],
                                dis_arr[u],
                                idj);
                    } else {
                        minheap_replace_top(
                                k,
                                heap_dis_ptrs[u],
                                heap_ids_ptrs[u],
                                dis_arr[u],
                                idj);
                    }
                    thr[u] = heap_dis_ptrs[u][0];
                }
                v_thr = _mm512_load_ps(thr);
            }
        }
        return;
    }
#elif defined(__AVX2__)
    if constexpr (W == 8) {
        alignas(32) float thr[8];
        for (size_t u = 0; u < 8; ++u) {
            thr[u] = (u < nq_g) ? heap_dis_ptrs[u][0]
                                : (max_heap ? -std::numeric_limits<float>::infinity()
                                            : std::numeric_limits<float>::infinity());
        }
        __m256 v_thr = _mm256_load_ps(thr);
        alignas(32) float dis_arr[8];

        for (size_t j = 0; j < ncodes; ++j) {
            const uint8_t* c = codes + j * M;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            const float* Tm = T_lut;
            size_t m = 0;
            for (; m + 4 <= M; m += 4, Tm += 4 * ksub * 8) {
                a0 = _mm256_add_ps(
                        a0, _mm256_load_ps(Tm + size_t(c[m + 0]) * 8));
                a1 = _mm256_add_ps(
                        a1,
                        _mm256_load_ps(Tm + (1 * ksub + size_t(c[m + 1])) * 8));
                a2 = _mm256_add_ps(
                        a2,
                        _mm256_load_ps(Tm + (2 * ksub + size_t(c[m + 2])) * 8));
                a3 = _mm256_add_ps(
                        a3,
                        _mm256_load_ps(Tm + (3 * ksub + size_t(c[m + 3])) * 8));
            }
            for (; m < M; ++m, Tm += ksub * 8) {
                a0 = _mm256_add_ps(a0, _mm256_load_ps(Tm + size_t(c[m]) * 8));
            }
            const __m256 v_dis = _mm256_add_ps(
                    _mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            int hit = (max_heap
                               ? _mm256_movemask_ps(
                                         _mm256_cmp_ps(v_dis, v_thr, _CMP_LT_OQ))
                               : _mm256_movemask_ps(
                                         _mm256_cmp_ps(v_dis, v_thr, _CMP_GT_OQ))) &
                    static_cast<int>(qmask);
            if (hit) {
                _mm256_store_ps(dis_arr, v_dis);
                const int64_t idj = id_offset + static_cast<int64_t>(j);
                while (hit) {
                    const int u = __builtin_ctz(hit);
                    hit &= hit - 1;
                    if (max_heap) {
                        maxheap_replace_top(
                                k,
                                heap_dis_ptrs[u],
                                heap_ids_ptrs[u],
                                dis_arr[u],
                                idj);
                    } else {
                        minheap_replace_top(
                                k,
                                heap_dis_ptrs[u],
                                heap_ids_ptrs[u],
                                dis_arr[u],
                                idj);
                    }
                    thr[u] = heap_dis_ptrs[u][0];
                }
                v_thr = _mm256_load_ps(thr);
            }
        }
        return;
    }
#endif
    for (size_t u = 0; u < nq_g; ++u) {
        float* hd = heap_dis_ptrs[u];
        int64_t* hi = heap_ids_ptrs[u];
        float th = hd[0];
        for (size_t j = 0; j < ncodes; ++j) {
            const uint8_t* c = codes + j * M;
            float dis = 0.0f;
            const float* Tm = T_lut + u;
            for (size_t m = 0; m < M; ++m, Tm += ksub * W) {
                dis += Tm[size_t(c[m]) * W];
            }
            if (max_heap ? (dis < th) : (dis > th)) {
                if (max_heap) {
                    maxheap_replace_top(
                            k, hd, hi, dis, id_offset + static_cast<int64_t>(j));
                } else {
                    minheap_replace_top(
                            k, hd, hi, dis, id_offset + static_cast<int64_t>(j));
                }
                th = hd[0];
            }
        }
    }
}

} // namespace pq_code_distance
} // namespace faiss
