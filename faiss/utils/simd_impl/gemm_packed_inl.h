/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/utils/simd_impl/gemm_packed.h>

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
#include <faiss/utils/simd_impl/gemm_bf16_inl.h>

namespace faiss {

namespace gemm_packed_detail {

// 8x8 transpose storing into destination with row stride `dst_stride`.
// Uses only AVX2 instructions so it compiles cleanly in both AVX2 and AVX-512
// translation units.
FAISS_ALWAYS_INLINE void transpose_8x8_strided(
        const float* __restrict y,
        size_t d,
        size_t k0,
        float* __restrict dst,
        size_t dst_stride,
        size_t col_off) {
    __m256 r0 = _mm256_loadu_ps(y + 0 * d + k0);
    __m256 r1 = _mm256_loadu_ps(y + 1 * d + k0);
    __m256 r2 = _mm256_loadu_ps(y + 2 * d + k0);
    __m256 r3 = _mm256_loadu_ps(y + 3 * d + k0);
    __m256 r4 = _mm256_loadu_ps(y + 4 * d + k0);
    __m256 r5 = _mm256_loadu_ps(y + 5 * d + k0);
    __m256 r6 = _mm256_loadu_ps(y + 6 * d + k0);
    __m256 r7 = _mm256_loadu_ps(y + 7 * d + k0);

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
            dst + 0 * dst_stride + col_off, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(
            dst + 1 * dst_stride + col_off, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(
            dst + 2 * dst_stride + col_off, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(
            dst + 3 * dst_stride + col_off, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(
            dst + 4 * dst_stride + col_off, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(
            dst + 5 * dst_stride + col_off, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(
            dst + 6 * dst_stride + col_off, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(
            dst + 7 * dst_stride + col_off, _mm256_permute2f128_ps(s3, s7, 0x31));
}

template <size_t NR>
FAISS_ALWAYS_INLINE void pack_b_panel(
        const float* __restrict y,
        size_t d,
        size_t nr,
        size_t k0,
        size_t kc,
        float* __restrict b_pack) {
    if (nr == NR) {
        size_t k = 0;
        for (; k + 8 <= kc; k += 8) {
            for (size_t r = 0; r < NR; r += 8) {
                transpose_8x8_strided(
                        y + r * d, d, k0 + k, b_pack + k * NR, NR, r);
            }
        }
        for (; k < kc; ++k) {
            float* dst = b_pack + k * NR;
            const size_t kk = k0 + k;
            for (size_t r = 0; r < NR; ++r) {
                dst[r] = y[r * d + kk];
            }
        }
    } else {
        size_t r_full = nr & ~size_t(7);
        size_t k = 0;
        if (r_full > 0) {
            for (; k + 8 <= kc; k += 8) {
                for (size_t r = 0; r < r_full; r += 8) {
                    transpose_8x8_strided(
                            y + r * d, d, k0 + k, b_pack + k * NR, NR, r);
                }
                for (size_t kk = 0; kk < 8; ++kk) {
                    float* dst = b_pack + (k + kk) * NR;
                    for (size_t r = r_full; r < nr; ++r) {
                        dst[r] = y[r * d + k0 + k + kk];
                    }
                    for (size_t r = nr; r < NR; ++r) {
                        dst[r] = 0.0f;
                    }
                }
            }
        }
        for (; k < kc; ++k) {
            float* dst = b_pack + k * NR;
            const size_t kk = k0 + k;
            for (size_t r = 0; r < nr; ++r) {
                dst[r] = y[r * d + kk];
            }
            for (size_t r = nr; r < NR; ++r) {
                dst[r] = 0.0f;
            }
        }
    }
}

template <SIMDLevel SL>
static void rescore_topk_exact(
        const float* xq,
        const float* y,
        size_t d,
        size_t k,
        float* hd,
        int64_t* hi,
        bool do_sort) {
    size_t valid_pos[64];
    std::vector<size_t> valid_vec;
    size_t* vpos = valid_pos;
    if (k > 64) {
        valid_vec.resize(k);
        vpos = valid_vec.data();
    }
    size_t nv = 0;
    for (size_t r = 0; r < k; ++r) {
        if (hi[r] >= 0) {
            vpos[nv++] = r;
        }
    }
    size_t r = 0;
    for (; r + 4 <= nv; r += 4) {
        float d0, d1, d2, d3;
        fvec_L2sqr_batch_4<SL>(
                xq,
                y + static_cast<size_t>(hi[vpos[r + 0]]) * d,
                y + static_cast<size_t>(hi[vpos[r + 1]]) * d,
                y + static_cast<size_t>(hi[vpos[r + 2]]) * d,
                y + static_cast<size_t>(hi[vpos[r + 3]]) * d,
                d,
                d0,
                d1,
                d2,
                d3);
        hd[vpos[r + 0]] = d0;
        hd[vpos[r + 1]] = d1;
        hd[vpos[r + 2]] = d2;
        hd[vpos[r + 3]] = d3;
    }
    for (; r < nv; ++r) {
        hd[vpos[r]] = fvec_L2sqr<SL>(
                xq, y + static_cast<size_t>(hi[vpos[r]]) * d, d);
    }
    if (do_sort) {
        struct Pair {
            float d;
            int64_t id;
        };
        Pair pstack[64];
        std::vector<Pair> pvec;
        Pair* parr = pstack;
        if (k > 64) {
            pvec.resize(k);
            parr = pvec.data();
        }
        for (size_t i = 0; i < k; ++i) {
            parr[i] = {hd[i], hi[i]};
        }
        std::sort(parr, parr + k, [](const Pair& a, const Pair& b) {
            if ((a.id < 0) != (b.id < 0)) {
                return a.id >= 0;
            }
            return a.d < b.d;
        });
        for (size_t i = 0; i < k; ++i) {
            hd[i] = parr[i].d;
            hi[i] = parr[i].id;
        }
    }
}

// Local max-heap helper for IVFFlatScanner when initial threshold == +INF:
// keeps at most k exact winners in hq.dis / hq.ids and tightens local_thr.
FAISS_ALWAYS_INLINE void push_ivf_hit_bounded(
        InvertedListScanner::MultiQueryHits& hq,
        float exact,
        idx_t id,
        bool& heap_built,
        float& local_thr) {
    const size_t k = hq.k;
    if (k == 0 || !std::isinf(hq.threshold)) {
        hq.dis.push_back(exact);
        hq.ids.push_back(id);
        return;
    }
    if (!heap_built) {
        hq.dis.push_back(exact);
        hq.ids.push_back(id);
        if (hq.dis.size() == k) {
            // Build 1-based Faiss CMax max-heap in-place on hq.dis / hq.ids.
            float* d_arr = hq.dis.data() - 1;
            idx_t* i_arr = hq.ids.data() - 1;
            for (size_t start = k >> 1; start >= 1; --start) {
                size_t pos = start;
                float val = d_arr[pos];
                idx_t vid = i_arr[pos];
                for (;;) {
                    size_t child = pos << 1;
                    if (child > k) {
                        break;
                    }
                    if (child + 1 <= k && d_arr[child + 1] > d_arr[child]) {
                        child++;
                    }
                    if (val >= d_arr[child]) {
                        break;
                    }
                    d_arr[pos] = d_arr[child];
                    i_arr[pos] = i_arr[child];
                    pos = child;
                }
                d_arr[pos] = val;
                i_arr[pos] = vid;
            }
            heap_built = true;
            local_thr = hq.dis[0];
        }
    } else if (exact < local_thr) {
        maxheap_replace_top(k, hq.dis.data(), hq.ids.data(), exact, id);
        local_thr = hq.dis[0];
    }
}

// Local min-heap helper for IVFFlatScanner IP when initial threshold == -INF:
// keeps at most k exact winners in hq.dis / hq.ids and tightens local_thr.
FAISS_ALWAYS_INLINE void push_ivf_hit_bounded_ip(
        InvertedListScanner::MultiQueryHits& hq,
        float exact,
        idx_t id,
        bool& heap_built,
        float& local_thr) {
    const size_t k = hq.k;
    if (k == 0 || !std::isinf(hq.threshold)) {
        hq.dis.push_back(exact);
        hq.ids.push_back(id);
        return;
    }
    if (!heap_built) {
        hq.dis.push_back(exact);
        hq.ids.push_back(id);
        if (hq.dis.size() == k) {
            // Build 1-based Faiss CMin min-heap in-place on hq.dis / hq.ids.
            float* d_arr = hq.dis.data() - 1;
            idx_t* i_arr = hq.ids.data() - 1;
            for (size_t start = k >> 1; start >= 1; --start) {
                size_t pos = start;
                float val = d_arr[pos];
                idx_t vid = i_arr[pos];
                for (;;) {
                    size_t child = pos << 1;
                    if (child > k) {
                        break;
                    }
                    if (child + 1 <= k && d_arr[child + 1] < d_arr[child]) {
                        child++;
                    }
                    if (val <= d_arr[child]) {
                        break;
                    }
                    d_arr[pos] = d_arr[child];
                    i_arr[pos] = i_arr[child];
                    pos = child;
                }
                d_arr[pos] = val;
                i_arr[pos] = vid;
            }
            heap_built = true;
            local_thr = hq.dis[0];
        }
    } else if (exact > local_thr) {
        minheap_replace_top(k, hq.dis.data(), hq.ids.data(), exact, id);
        local_thr = hq.dis[0];
    }
}

#if defined(__AVX512F__)

static constexpr size_t kMR = 12;
static constexpr size_t kNR = 32;

// 12 queries x 32 packed DB vectors = 24 ZMM accumulators (zero spills!)
FAISS_ALWAYS_INLINE void micro_12x32_avx512(
        const float* const qs[12],
        const float* __restrict b_pack,
        size_t k0,
        size_t kc,
        float out[12][32],
        bool accumulate) {
    __m512 c00, c01, c10, c11, c20, c21, c30, c31;
    __m512 c40, c41, c50, c51, c60, c61, c70, c71;
    __m512 c80, c81, c90, c91, cA0, cA1, cB0, cB1;
    if (accumulate) {
        c00 = _mm512_load_ps(out[0] + 0);  c01 = _mm512_load_ps(out[0] + 16);
        c10 = _mm512_load_ps(out[1] + 0);  c11 = _mm512_load_ps(out[1] + 16);
        c20 = _mm512_load_ps(out[2] + 0);  c21 = _mm512_load_ps(out[2] + 16);
        c30 = _mm512_load_ps(out[3] + 0);  c31 = _mm512_load_ps(out[3] + 16);
        c40 = _mm512_load_ps(out[4] + 0);  c41 = _mm512_load_ps(out[4] + 16);
        c50 = _mm512_load_ps(out[5] + 0);  c51 = _mm512_load_ps(out[5] + 16);
        c60 = _mm512_load_ps(out[6] + 0);  c61 = _mm512_load_ps(out[6] + 16);
        c70 = _mm512_load_ps(out[7] + 0);  c71 = _mm512_load_ps(out[7] + 16);
        c80 = _mm512_load_ps(out[8] + 0);  c81 = _mm512_load_ps(out[8] + 16);
        c90 = _mm512_load_ps(out[9] + 0);  c91 = _mm512_load_ps(out[9] + 16);
        cA0 = _mm512_load_ps(out[10] + 0); cA1 = _mm512_load_ps(out[10] + 16);
        cB0 = _mm512_load_ps(out[11] + 0); cB1 = _mm512_load_ps(out[11] + 16);
    } else {
        c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
        c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
        c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
        c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
        c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
        c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
        c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
        c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
        c80 = _mm512_setzero_ps(); c81 = _mm512_setzero_ps();
        c90 = _mm512_setzero_ps(); c91 = _mm512_setzero_ps();
        cA0 = _mm512_setzero_ps(); cA1 = _mm512_setzero_ps();
        cB0 = _mm512_setzero_ps(); cB1 = _mm512_setzero_ps();
    }

    const float* q0 = qs[0] + k0;
    const float* q1 = qs[1] + k0;
    const float* q2 = qs[2] + k0;
    const float* q3 = qs[3] + k0;
    const float* q4 = qs[4] + k0;
    const float* q5 = qs[5] + k0;
    const float* q6 = qs[6] + k0;
    const float* q7 = qs[7] + k0;
    const float* q8 = qs[8] + k0;
    const float* q9 = qs[9] + k0;
    const float* qA = qs[10] + k0;
    const float* qB = qs[11] + k0;

    for (size_t k = 0; k < kc; ++k) {
        const float* bp = b_pack + k * 32;
        __m512 b0 = _mm512_load_ps(bp + 0);
        __m512 b1 = _mm512_load_ps(bp + 16);

        __m512 a = _mm512_set1_ps(q0[k]);
        c00 = _mm512_fmadd_ps(a, b0, c00); c01 = _mm512_fmadd_ps(a, b1, c01);
        a = _mm512_set1_ps(q1[k]);
        c10 = _mm512_fmadd_ps(a, b0, c10); c11 = _mm512_fmadd_ps(a, b1, c11);
        a = _mm512_set1_ps(q2[k]);
        c20 = _mm512_fmadd_ps(a, b0, c20); c21 = _mm512_fmadd_ps(a, b1, c21);
        a = _mm512_set1_ps(q3[k]);
        c30 = _mm512_fmadd_ps(a, b0, c30); c31 = _mm512_fmadd_ps(a, b1, c31);
        a = _mm512_set1_ps(q4[k]);
        c40 = _mm512_fmadd_ps(a, b0, c40); c41 = _mm512_fmadd_ps(a, b1, c41);
        a = _mm512_set1_ps(q5[k]);
        c50 = _mm512_fmadd_ps(a, b0, c50); c51 = _mm512_fmadd_ps(a, b1, c51);
        a = _mm512_set1_ps(q6[k]);
        c60 = _mm512_fmadd_ps(a, b0, c60); c61 = _mm512_fmadd_ps(a, b1, c61);
        a = _mm512_set1_ps(q7[k]);
        c70 = _mm512_fmadd_ps(a, b0, c70); c71 = _mm512_fmadd_ps(a, b1, c71);
        a = _mm512_set1_ps(q8[k]);
        c80 = _mm512_fmadd_ps(a, b0, c80); c81 = _mm512_fmadd_ps(a, b1, c81);
        a = _mm512_set1_ps(q9[k]);
        c90 = _mm512_fmadd_ps(a, b0, c90); c91 = _mm512_fmadd_ps(a, b1, c91);
        a = _mm512_set1_ps(qA[k]);
        cA0 = _mm512_fmadd_ps(a, b0, cA0); cA1 = _mm512_fmadd_ps(a, b1, cA1);
        a = _mm512_set1_ps(qB[k]);
        cB0 = _mm512_fmadd_ps(a, b0, cB0); cB1 = _mm512_fmadd_ps(a, b1, cB1);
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

FAISS_ALWAYS_INLINE void filter_panel_knn_avx512(
        const float* xq,
        const float* y,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* hd,
        int64_t* hi) {
    float tq = hd[0];
    const float two_eps = 2.0f * eps_margin;
    const __m512 vxnq = _mm512_set1_ps(xnq);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 v2eps = _mm512_set1_ps(two_eps);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        __m512 vnsum = _mm512_add_ps(vxnq, _mm512_loadu_ps(yn_panel + c));
        __m512 vraw = _mm512_fmadd_ps(vneg2, _mm512_load_ps(ip_row + c), vnsum);
        __m512 vlb = _mm512_fnmadd_ps(v2eps, vnsum, vraw);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vlb, vtq, _CMP_LT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float raw = nsum - 2.0f * ip_row[cc];
            const float err = nsum * eps_margin;
            if (raw - 2.0f * err < tq) {
                float cand_d;
                if (raw <= nsum * 1e-2f || raw + 2.0f * err >= tq) {
                    cand_d = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
                } else {
                    cand_d = raw;
                }
                if (cand_d < tq) {
                    maxheap_replace_top(k, hd, hi, cand_d, int64_t(j));
                    tq = hd[0];
                    vtq = _mm512_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float raw = nsum - 2.0f * ip_row[c];
        const float err = nsum * eps_margin;
        if (raw - 2.0f * err < tq) {
            float cand_d;
            if (raw <= nsum * 1e-2f || raw + 2.0f * err >= tq) {
                cand_d = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            } else {
                cand_d = raw;
            }
            if (cand_d < tq) {
                maxheap_replace_top(k, hd, hi, cand_d, int64_t(j));
                tq = hd[0];
            }
        }
    }
}

FAISS_ALWAYS_INLINE void filter_panel_ivf_avx512(
        const float* xq,
        const float* y,
        const idx_t* ids,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        float xnq,
        float eps_margin,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    const __m512 vxnq = _mm512_set1_ps(xnq);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 veps = _mm512_set1_ps(eps_margin);
    __m512 vtq = _mm512_set1_ps(local_thr);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        __m512 vnsum = _mm512_add_ps(vxnq, _mm512_loadu_ps(yn_panel + c));
        __m512 vraw = _mm512_fmadd_ps(vneg2, _mm512_load_ps(ip_row + c), vnsum);
        __m512 vlb = _mm512_fnmadd_ps(veps, vnsum, vraw);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vlb, vtq, _CMP_LT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float lb = nsum - 2.0f * ip_row[cc] - nsum * eps_margin;
            if (lb < local_thr) {
                const float exact =
                        fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact < local_thr) {
                    push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
                    vtq = _mm512_set1_ps(local_thr);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float lb = nsum - 2.0f * ip_row[c] - nsum * eps_margin;
        if (lb < local_thr) {
            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact < local_thr) {
                push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
            }
        }
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
// Exact per-vector Cauchy-Schwarz BF16 lower-bound screening for IVF-Flat.
FAISS_ALWAYS_INLINE void filter_panel_ivf_bf16_cs_avx512(
        const float* xq,
        const float* y,
        const idx_t* ids,
        const float* yn2_panel,
        const float* ynorm_panel,
        const float* yerr_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        float xnq2,
        float xnorm_q,
        float xerr_q,
        float eps_margin,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    const __m512 vxnq = _mm512_set1_ps(xnq2);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 veq2 = _mm512_set1_ps(2.0f * xerr_q);
    const __m512 vqpe2 = _mm512_set1_ps(2.0f * (xnorm_q + xerr_q));
    const __m512 veps = _mm512_set1_ps(eps_margin);
    __m512 vtq = _mm512_set1_ps(local_thr);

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
            if (!(lb >= local_thr) || nsum < 1e-30f) {
                const float exact =
                        fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact < local_thr) {
                    push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
                    vtq = _mm512_set1_ps(local_thr);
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
        if (!(lb >= local_thr) || nsum < 1e-30f) {
            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact < local_thr) {
                push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
            }
        }
    }
}

FAISS_ALWAYS_INLINE void filter_panel_ivf_bf16_avx512(
        const float* xq,
        const float* y,
        const idx_t* ids,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        float xnq,
        float bf16_margin,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    const __m512 vxnq = _mm512_set1_ps(xnq);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 vmarg = _mm512_set1_ps(bf16_margin);
    __m512 vtq = _mm512_set1_ps(local_thr);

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
            if (!(lb >= local_thr) || nsum < 1e-30f) {
                const float exact =
                        fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact < local_thr) {
                    push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
                    vtq = _mm512_set1_ps(local_thr);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float lb = nsum - 2.0f * ip_row[c] - nsum * bf16_margin;
        if (!(lb >= local_thr) || nsum < 1e-30f) {
            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact < local_thr) {
                push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
            }
        }
    }
}

FAISS_ALWAYS_INLINE void filter_panel_ivf_ip_bf16_avx512(
        const float* xq,
        const float* y,
        const idx_t* ids,
        const float* ynorm_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        float xnorm_q,
        float bf16_ip_margin,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    const __m512 vxn = _mm512_set1_ps(xnorm_q);
    const __m512 vmarg = _mm512_set1_ps(bf16_ip_margin);
    const __m512 vmin_prod = _mm512_set1_ps(1e-25f);
    __m512 vtq = _mm512_set1_ps(local_thr);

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
            if (!(ub <= local_thr)) {
                const float exact =
                        fvec_inner_product<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact > local_thr) {
                    push_ivf_hit_bounded_ip(
                            hq, exact, ids[j], heap_built, local_thr);
                    vtq = _mm512_set1_ps(local_thr);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float prod = std::max(xnorm_q * ynorm_panel[c], 1e-25f);
        const float ub = ip_row[c] + prod * bf16_ip_margin;
        if (!(ub <= local_thr)) {
            const float exact =
                    fvec_inner_product<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact > local_thr) {
                push_ivf_hit_bounded_ip(
                        hq, exact, ids[j], heap_built, local_thr);
            }
        }
    }
}
#endif

FAISS_ALWAYS_INLINE void filter_panel_knn_ip_avx512(
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float* hd,
        int64_t* hi) {
    float tq = hd[0];
    __m512 vtq = _mm512_set1_ps(tq);
    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        __m512 vip = _mm512_load_ps(ip_row + c);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vip, vtq, _CMP_GT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const float v = ip_row[cc];
            if (v > tq) {
                minheap_replace_top(k, hd, hi, v, int64_t(j0 + cc));
                tq = hd[0];
                vtq = _mm512_set1_ps(tq);
            }
        }
    }
    for (; c < nr; ++c) {
        const float v = ip_row[c];
        if (v > tq) {
            minheap_replace_top(k, hd, hi, v, int64_t(j0 + c));
            tq = hd[0];
        }
    }
}

FAISS_ALWAYS_INLINE void filter_panel_ivf_ip_avx512(
        const idx_t* ids,
        const float* ip_row,
        size_t j0,
        size_t nr,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    __m512 vtq = _mm512_set1_ps(local_thr);
    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        __m512 vip = _mm512_load_ps(ip_row + c);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vip, vtq, _CMP_GT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const float v = ip_row[cc];
            if (v > local_thr) {
                push_ivf_hit_bounded_ip(
                        hq, v, ids[j0 + cc], heap_built, local_thr);
                vtq = _mm512_set1_ps(local_thr);
            }
        }
    }
    for (; c < nr; ++c) {
        const float v = ip_row[c];
        if (v > local_thr) {
            push_ivf_hit_bounded_ip(hq, v, ids[j0 + c], heap_built, local_thr);
        }
    }
}

#elif defined(__AVX2__)

FAISS_ALWAYS_INLINE __m128 hsum_4x8_avx2(
        __m256 a0,
        __m256 a1,
        __m256 a2,
        __m256 a3) {
    __m128 b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    __m128 t0 = _mm_unpacklo_ps(b0, b1);
    __m128 t1 = _mm_unpackhi_ps(b0, b1);
    __m128 t2 = _mm_unpacklo_ps(b2, b3);
    __m128 t3 = _mm_unpackhi_ps(b2, b3);
    __m128 s0 = _mm_add_ps(t0, t1);
    __m128 s1 = _mm_add_ps(t2, t3);
    return _mm_add_ps(_mm_movelh_ps(s0, s1), _mm_movehl_ps(s1, s0));
}

// Zero-pack direct-stream 4 queries x 3 DB vectors in AVX2 (12 YMM dot accs
// + 3 YMM norm accs + 1 YMM vy = 16/16 YMMs, zero spills, zero b_pack!).
FAISS_ALWAYS_INLINE void direct_4x3_avx2(
        const float* __restrict q0,
        const float* __restrict q1,
        const float* __restrict q2,
        const float* __restrict q3,
        const float* __restrict y0,
        const float* __restrict y1,
        const float* __restrict y2,
        size_t d,
        bool compute_yn,
        float yn_out[3],
        float ip_out[4][3]) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps();
    __m256 n0 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps(), n2 = _mm256_setzero_ps();

    size_t i = 0;
    if (compute_yn) {
        for (; i + 8 <= d; i += 8) {
            __m256 vy = _mm256_loadu_ps(y0 + i);
            n0 = _mm256_fmadd_ps(vy, vy, n0);
            c00 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q0 + i), c00);
            c10 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q1 + i), c10);
            c20 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q2 + i), c20);
            c30 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q3 + i), c30);

            vy = _mm256_loadu_ps(y1 + i);
            n1 = _mm256_fmadd_ps(vy, vy, n1);
            c01 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q0 + i), c01);
            c11 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q1 + i), c11);
            c21 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q2 + i), c21);
            c31 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q3 + i), c31);

            vy = _mm256_loadu_ps(y2 + i);
            n2 = _mm256_fmadd_ps(vy, vy, n2);
            c02 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q0 + i), c02);
            c12 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q1 + i), c12);
            c22 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q2 + i), c22);
            c32 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q3 + i), c32);
        }
    } else {
        for (; i + 8 <= d; i += 8) {
            __m256 vy = _mm256_loadu_ps(y0 + i);
            c00 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q0 + i), c00);
            c10 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q1 + i), c10);
            c20 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q2 + i), c20);
            c30 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q3 + i), c30);

            vy = _mm256_loadu_ps(y1 + i);
            c01 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q0 + i), c01);
            c11 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q1 + i), c11);
            c21 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q2 + i), c21);
            c31 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q3 + i), c31);

            vy = _mm256_loadu_ps(y2 + i);
            c02 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q0 + i), c02);
            c12 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q1 + i), c12);
            c22 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q2 + i), c22);
            c32 = _mm256_fmadd_ps(vy, _mm256_loadu_ps(q3 + i), c32);
        }
    }

    alignas(16) float r0[4], r1[4], r2[4];
    _mm_store_ps(r0, hsum_4x8_avx2(c00, c10, c20, c30));
    _mm_store_ps(r1, hsum_4x8_avx2(c01, c11, c21, c31));
    _mm_store_ps(r2, hsum_4x8_avx2(c02, c12, c22, c32));
    float s_n0 = 0.0f, s_n1 = 0.0f, s_n2 = 0.0f;
    if (compute_yn) {
        alignas(16) float rn[4];
        _mm_store_ps(rn, hsum_4x8_avx2(n0, n1, n2, _mm256_setzero_ps()));
        s_n0 = rn[0]; s_n1 = rn[1]; s_n2 = rn[2];
    }
    for (; i < d; ++i) {
        float v0 = y0[i], v1 = y1[i], v2 = y2[i];
        if (compute_yn) {
            s_n0 += v0 * v0; s_n1 += v1 * v1; s_n2 += v2 * v2;
        }
        float fq0 = q0[i], fq1 = q1[i], fq2 = q2[i], fq3 = q3[i];
        r0[0] += v0 * fq0; r0[1] += v0 * fq1; r0[2] += v0 * fq2; r0[3] += v0 * fq3;
        r1[0] += v1 * fq0; r1[1] += v1 * fq1; r1[2] += v1 * fq2; r1[3] += v1 * fq3;
        r2[0] += v2 * fq0; r2[1] += v2 * fq1; r2[2] += v2 * fq2; r2[3] += v2 * fq3;
    }
    for (int u = 0; u < 4; ++u) {
        ip_out[u][0] = r0[u];
        ip_out[u][1] = r1[u];
        ip_out[u][2] = r2[u];
    }
    if (compute_yn) {
        yn_out[0] = s_n0;
        yn_out[1] = s_n1;
        yn_out[2] = s_n2;
    }
}

static constexpr size_t kMR = 4;
static constexpr size_t kNR = 24;

// 4 queries x 24 packed DB vectors = 12 YMM accumulators (zero spills!)
FAISS_ALWAYS_INLINE void micro_4x24_avx2(
        const float* const qs[4],
        const float* __restrict b_pack,
        size_t k0,
        size_t kc,
        float out[4][24],
        bool accumulate) {
    __m256 c00, c01, c02, c10, c11, c12, c20, c21, c22, c30, c31, c32;
    if (accumulate) {
        c00 = _mm256_load_ps(out[0] + 0); c01 = _mm256_load_ps(out[0] + 8); c02 = _mm256_load_ps(out[0] + 16);
        c10 = _mm256_load_ps(out[1] + 0); c11 = _mm256_load_ps(out[1] + 8); c12 = _mm256_load_ps(out[1] + 16);
        c20 = _mm256_load_ps(out[2] + 0); c21 = _mm256_load_ps(out[2] + 8); c22 = _mm256_load_ps(out[2] + 16);
        c30 = _mm256_load_ps(out[3] + 0); c31 = _mm256_load_ps(out[3] + 8); c32 = _mm256_load_ps(out[3] + 16);
    } else {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps(); c02 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps(); c12 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps(); c22 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps(); c32 = _mm256_setzero_ps();
    }

    const float* q0 = qs[0] + k0;
    const float* q1 = qs[1] + k0;
    const float* q2 = qs[2] + k0;
    const float* q3 = qs[3] + k0;

    for (size_t k = 0; k < kc; ++k) {
        const float* bp = b_pack + k * 24;
        __m256 b0 = _mm256_load_ps(bp + 0);
        __m256 b1 = _mm256_load_ps(bp + 8);
        __m256 b2 = _mm256_load_ps(bp + 16);

        __m256 a = _mm256_broadcast_ss(q0 + k);
        c00 = _mm256_fmadd_ps(a, b0, c00);
        c01 = _mm256_fmadd_ps(a, b1, c01);
        c02 = _mm256_fmadd_ps(a, b2, c02);

        a = _mm256_broadcast_ss(q1 + k);
        c10 = _mm256_fmadd_ps(a, b0, c10);
        c11 = _mm256_fmadd_ps(a, b1, c11);
        c12 = _mm256_fmadd_ps(a, b2, c12);

        a = _mm256_broadcast_ss(q2 + k);
        c20 = _mm256_fmadd_ps(a, b0, c20);
        c21 = _mm256_fmadd_ps(a, b1, c21);
        c22 = _mm256_fmadd_ps(a, b2, c22);

        a = _mm256_broadcast_ss(q3 + k);
        c30 = _mm256_fmadd_ps(a, b0, c30);
        c31 = _mm256_fmadd_ps(a, b1, c31);
        c32 = _mm256_fmadd_ps(a, b2, c32);
    }

    _mm256_store_ps(out[0] + 0, c00); _mm256_store_ps(out[0] + 8, c01); _mm256_store_ps(out[0] + 16, c02);
    _mm256_store_ps(out[1] + 0, c10); _mm256_store_ps(out[1] + 8, c11); _mm256_store_ps(out[1] + 16, c12);
    _mm256_store_ps(out[2] + 0, c20); _mm256_store_ps(out[2] + 8, c21); _mm256_store_ps(out[2] + 16, c22);
    _mm256_store_ps(out[3] + 0, c30); _mm256_store_ps(out[3] + 8, c31); _mm256_store_ps(out[3] + 16, c32);
}

FAISS_ALWAYS_INLINE void filter_panel_knn_avx2(
        const float* xq,
        const float* y,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* hd,
        int64_t* hi) {
    float tq = hd[0];
    const float two_eps = 2.0f * eps_margin;
    const __m256 vxnq = _mm256_set1_ps(xnq);
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    const __m256 v2eps = _mm256_set1_ps(two_eps);
    __m256 vtq = _mm256_set1_ps(tq);

    size_t c = 0;
    for (; c + 8 <= nr; c += 8) {
        __m256 vnsum = _mm256_add_ps(vxnq, _mm256_loadu_ps(yn_panel + c));
        __m256 vraw = _mm256_fmadd_ps(vneg2, _mm256_load_ps(ip_row + c), vnsum);
        __m256 vlb = _mm256_fnmadd_ps(v2eps, vnsum, vraw);
        int m = _mm256_movemask_ps(_mm256_cmp_ps(vlb, vtq, _CMP_LT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float raw = nsum - 2.0f * ip_row[cc];
            const float err = nsum * eps_margin;
            if (raw - 2.0f * err < tq) {
                float cand_d;
                if (raw <= nsum * 1e-2f || raw + 2.0f * err >= tq) {
                    cand_d = fvec_L2sqr<SIMDLevel::AVX2>(xq, y + j * d, d);
                } else {
                    cand_d = raw;
                }
                if (cand_d < tq) {
                    maxheap_replace_top(k, hd, hi, cand_d, int64_t(j));
                    tq = hd[0];
                    vtq = _mm256_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float raw = nsum - 2.0f * ip_row[c];
        const float err = nsum * eps_margin;
        if (raw - 2.0f * err < tq) {
            float cand_d;
            if (raw <= nsum * 1e-2f || raw + 2.0f * err >= tq) {
                cand_d = fvec_L2sqr<SIMDLevel::AVX2>(xq, y + j * d, d);
            } else {
                cand_d = raw;
            }
            if (cand_d < tq) {
                maxheap_replace_top(k, hd, hi, cand_d, int64_t(j));
                tq = hd[0];
            }
        }
    }
}

FAISS_ALWAYS_INLINE void filter_panel_ivf_avx2(
        const float* xq,
        const float* y,
        const idx_t* ids,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        float xnq,
        float eps_margin,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    const __m256 vxnq = _mm256_set1_ps(xnq);
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    const __m256 veps = _mm256_set1_ps(eps_margin);
    __m256 vtq = _mm256_set1_ps(local_thr);

    size_t c = 0;
    for (; c + 8 <= nr; c += 8) {
        __m256 vnsum = _mm256_add_ps(vxnq, _mm256_loadu_ps(yn_panel + c));
        __m256 vraw = _mm256_fmadd_ps(vneg2, _mm256_load_ps(ip_row + c), vnsum);
        __m256 vlb = _mm256_fnmadd_ps(veps, vnsum, vraw);
        int m = _mm256_movemask_ps(_mm256_cmp_ps(vlb, vtq, _CMP_LT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float lb = nsum - 2.0f * ip_row[cc] - nsum * eps_margin;
            if (lb < local_thr) {
                const float exact = fvec_L2sqr<SIMDLevel::AVX2>(xq, y + j * d, d);
                if (exact < local_thr) {
                    push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
                    vtq = _mm256_set1_ps(local_thr);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float lb = nsum - 2.0f * ip_row[c] - nsum * eps_margin;
        if (lb < local_thr) {
            const float exact = fvec_L2sqr<SIMDLevel::AVX2>(xq, y + j * d, d);
            if (exact < local_thr) {
                push_ivf_hit_bounded(hq, exact, ids[j], heap_built, local_thr);
            }
        }
    }
}

FAISS_ALWAYS_INLINE void filter_panel_knn_ip_avx2(
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float* hd,
        int64_t* hi) {
    float tq = hd[0];
    __m256 vtq = _mm256_set1_ps(tq);
    size_t c = 0;
    for (; c + 8 <= nr; c += 8) {
        __m256 vip = _mm256_load_ps(ip_row + c);
        int m = _mm256_movemask_ps(_mm256_cmp_ps(vip, vtq, _CMP_GT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const float v = ip_row[cc];
            if (v > tq) {
                minheap_replace_top(k, hd, hi, v, int64_t(j0 + cc));
                tq = hd[0];
                vtq = _mm256_set1_ps(tq);
            }
        }
    }
    for (; c < nr; ++c) {
        const float v = ip_row[c];
        if (v > tq) {
            minheap_replace_top(k, hd, hi, v, int64_t(j0 + c));
            tq = hd[0];
        }
    }
}

FAISS_ALWAYS_INLINE void filter_panel_ivf_ip_avx2(
        const idx_t* ids,
        const float* ip_row,
        size_t j0,
        size_t nr,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    __m256 vtq = _mm256_set1_ps(local_thr);
    size_t c = 0;
    for (; c + 8 <= nr; c += 8) {
        __m256 vip = _mm256_load_ps(ip_row + c);
        int m = _mm256_movemask_ps(_mm256_cmp_ps(vip, vtq, _CMP_GT_OQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const float v = ip_row[cc];
            if (v > local_thr) {
                push_ivf_hit_bounded_ip(
                        hq, v, ids[j0 + cc], heap_built, local_thr);
                vtq = _mm256_set1_ps(local_thr);
            }
        }
    }
    for (; c < nr; ++c) {
        const float v = ip_row[c];
        if (v > local_thr) {
            push_ivf_hit_bounded_ip(hq, v, ids[j0 + c], heap_built, local_thr);
        }
    }
}

#endif

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void run_micro_kernel(
        const float* const qs[kMR],
        const float* b_pack,
        size_t k0,
        size_t kc,
        float out[kMR][kNR],
        bool accumulate) {
#if defined(__AVX512F__)
    micro_12x32_avx512(qs, b_pack, k0, kc, out, accumulate);
#elif defined(__AVX2__)
    micro_4x24_avx2(qs, b_pack, k0, kc, out, accumulate);
#endif
}

#if defined(__AVX512F__)
FAISS_ALWAYS_INLINE void collect_panel_knn_fp32_avx512(
        const float* yn_panel,
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* ub_d,
        std::vector<gemm_bf16_detail::LbCand>& cands) {
    float tq = ub_d[0];
    const float two_eps = 2.0f * eps_margin;
    const __m512 vxnq = _mm512_set1_ps(xnq);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 v2eps = _mm512_set1_ps(two_eps);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        const __m512 vnsum = _mm512_add_ps(vxnq, _mm512_loadu_ps(yn_panel + c));
        const __m512 vraw =
                _mm512_fmadd_ps(vneg2, _mm512_load_ps(ip_row + c), vnsum);
        const __m512 vlb = _mm512_fnmadd_ps(v2eps, vnsum, vraw);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vlb, vtq, _CMP_NGT_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float raw = nsum - 2.0f * ip_row[cc];
            const float marg = two_eps * nsum;
            const float lb = raw - marg;
            if (!(lb > tq) || nsum < 1e-30f) {
                cands.push_back({nsum < 1e-30f
                                         ? -std::numeric_limits<float>::infinity()
                                         : lb,
                                 static_cast<uint32_t>(j)});
                const float ub = raw + marg;
                if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                    std::isfinite(ub) && ub < tq) {
                    gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                    tq = ub_d[0];
                    vtq = _mm512_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float raw = nsum - 2.0f * ip_row[c];
        const float marg = two_eps * nsum;
        const float lb = raw - marg;
        if (!(lb > tq) || nsum < 1e-30f) {
            cands.push_back({nsum < 1e-30f
                                     ? -std::numeric_limits<float>::infinity()
                                     : lb,
                             static_cast<uint32_t>(j)});
            const float ub = raw + marg;
            if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                std::isfinite(ub) && ub < tq) {
                gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                tq = ub_d[0];
            }
        }
    }
}
#elif defined(__AVX2__)
FAISS_ALWAYS_INLINE void collect_panel_knn_fp32_avx2(
        const float* yn_panel,
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* ub_d,
        std::vector<gemm_bf16_detail::LbCand>& cands) {
    float tq = ub_d[0];
    const float two_eps = 2.0f * eps_margin;
    const __m256 vxnq = _mm256_set1_ps(xnq);
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    const __m256 v2eps = _mm256_set1_ps(two_eps);
    __m256 vtq = _mm256_set1_ps(tq);

    size_t c = 0;
    for (; c + 8 <= nr; c += 8) {
        const __m256 vnsum = _mm256_add_ps(vxnq, _mm256_loadu_ps(yn_panel + c));
        const __m256 vraw =
                _mm256_fmadd_ps(vneg2, _mm256_load_ps(ip_row + c), vnsum);
        const __m256 vlb = _mm256_fnmadd_ps(v2eps, vnsum, vraw);
        int m = _mm256_movemask_ps(_mm256_cmp_ps(vlb, vtq, _CMP_NGT_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float raw = nsum - 2.0f * ip_row[cc];
            const float marg = two_eps * nsum;
            const float lb = raw - marg;
            if (!(lb > tq) || nsum < 1e-30f) {
                cands.push_back({nsum < 1e-30f
                                         ? -std::numeric_limits<float>::infinity()
                                         : lb,
                                 static_cast<uint32_t>(j)});
                const float ub = raw + marg;
                if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                    std::isfinite(ub) && ub < tq) {
                    gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                    tq = ub_d[0];
                    vtq = _mm256_set1_ps(tq);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float raw = nsum - 2.0f * ip_row[c];
        const float marg = two_eps * nsum;
        const float lb = raw - marg;
        if (!(lb > tq) || nsum < 1e-30f) {
            cands.push_back({nsum < 1e-30f
                                     ? -std::numeric_limits<float>::infinity()
                                     : lb,
                             static_cast<uint32_t>(j)});
            const float ub = raw + marg;
            if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                std::isfinite(ub) && ub < tq) {
                gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                tq = ub_d[0];
            }
        }
    }
}
#endif

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void run_collect_knn_fp32(
        const float* yn_panel,
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* ub_d,
        std::vector<gemm_bf16_detail::LbCand>& cands) {
#if defined(__AVX512F__)
    collect_panel_knn_fp32_avx512(
            yn_panel, ip_row, j0, nr, k, xnq, eps_margin, ub_d, cands);
#elif defined(__AVX2__)
    collect_panel_knn_fp32_avx2(
            yn_panel, ip_row, j0, nr, k, xnq, eps_margin, ub_d, cands);
#endif
}

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void rescore_deferred_knn_batch4(
        const float* xq,
        const float* y,
        size_t d,
        size_t k,
        float final_ub_thr,
        const std::vector<gemm_bf16_detail::LbCand>& cands,
        std::vector<uint32_t>& pass_ids,
        float* hd,
        int64_t* hi) {
    using C = CMax<float, int64_t>;
    pass_ids.clear();
    for (const auto& c : cands) {
        if (!(c.lb > final_ub_thr)) {
            pass_ids.push_back(c.j);
        }
    }
    heap_heapify<C>(k, hd, hi);
    const size_t np = pass_ids.size();
    size_t i = 0;
    for (; i + 4 <= np; i += 4) {
        if (i + 8 <= np) {
            const size_t pbytes = std::min<size_t>(d * sizeof(float), 512);
            for (int u = 4; u < 8; ++u) {
                const char* pp = reinterpret_cast<const char*>(
                        y + static_cast<size_t>(pass_ids[i + u]) * d);
                for (size_t off = 0; off < pbytes; off += 64) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(pp + off, 0, 1);
#endif
                }
            }
        }
        float d0, d1, d2, d3;
        fvec_L2sqr_batch_4<SL>(
                xq,
                y + static_cast<size_t>(pass_ids[i + 0]) * d,
                y + static_cast<size_t>(pass_ids[i + 1]) * d,
                y + static_cast<size_t>(pass_ids[i + 2]) * d,
                y + static_cast<size_t>(pass_ids[i + 3]) * d,
                d,
                d0,
                d1,
                d2,
                d3);
        if (d0 < hd[0]) {
            maxheap_replace_top(k, hd, hi, d0, int64_t(pass_ids[i + 0]));
        }
        if (d1 < hd[0]) {
            maxheap_replace_top(k, hd, hi, d1, int64_t(pass_ids[i + 1]));
        }
        if (d2 < hd[0]) {
            maxheap_replace_top(k, hd, hi, d2, int64_t(pass_ids[i + 2]));
        }
        if (d3 < hd[0]) {
            maxheap_replace_top(k, hd, hi, d3, int64_t(pass_ids[i + 3]));
        }
    }
    for (; i < np; ++i) {
        const size_t j = pass_ids[i];
        const float dj = fvec_L2sqr<SL>(xq, y + j * d, d);
        if (dj < hd[0]) {
            maxheap_replace_top(k, hd, hi, dj, int64_t(j));
        }
    }
    heap_reorder<C>(k, hd, hi);
}

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
// Deferred exact rescore collector for IVF-Flat BF16 CS (16-wide SIMD).
// If ub_d != nullptr (initial threshold == +INF, 0 < k <= 256), maintains
// an exact upper-bound max-heap ub_d[0..k-1] with ZERO fvec_L2sqr calls
// inside the GEMM loop.
FAISS_ALWAYS_INLINE void collect_panel_ivf_bf16_cs_avx512(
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
        float& ub_thr,
        std::vector<gemm_bf16_detail::LbCand>& cands) {
    float tq = ub_thr;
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
                if (ub_d) {
                    const float ub = raw + marg;
                    if (nsum >= 1e-30f && std::isfinite(ub) && ub < tq) {
                        gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                        tq = ub_d[0];
                        vtq = _mm512_set1_ps(tq);
                    }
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
            if (ub_d) {
                const float ub = raw + marg;
                if (nsum >= 1e-30f && std::isfinite(ub) && ub < tq) {
                    gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                    tq = ub_d[0];
                }
            }
        }
    }
    ub_thr = tq;
}
#endif

#if defined(__AVX512F__)
FAISS_ALWAYS_INLINE void collect_panel_ivf_fp32_avx512(
        const float* yn_panel,
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* ub_d,
        float& ub_thr,
        std::vector<gemm_bf16_detail::LbCand>& cands) {
    float tq = ub_thr;
    const __m512 vxnq = _mm512_set1_ps(xnq);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 veps = _mm512_set1_ps(eps_margin);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        const __m512 vnsum = _mm512_add_ps(vxnq, _mm512_loadu_ps(yn_panel + c));
        const __m512 vraw =
                _mm512_fmadd_ps(vneg2, _mm512_load_ps(ip_row + c), vnsum);
        const __m512 vlb = _mm512_fnmadd_ps(veps, vnsum, vraw);
        uint32_t m = static_cast<uint32_t>(
                _mm512_cmp_ps_mask(vlb, vtq, _CMP_NGT_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float raw = nsum - 2.0f * ip_row[cc];
            const float marg = eps_margin * nsum;
            const float lb = raw - marg;
            if (!(lb > tq) || nsum < 1e-30f) {
                cands.push_back({nsum < 1e-30f
                                         ? -std::numeric_limits<float>::infinity()
                                         : lb,
                                 static_cast<uint32_t>(j)});
                if (ub_d) {
                    const float ub = raw + marg;
                    if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                        std::isfinite(ub) && ub < tq) {
                        gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                        tq = ub_d[0];
                        vtq = _mm512_set1_ps(tq);
                    }
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float raw = nsum - 2.0f * ip_row[c];
        const float marg = eps_margin * nsum;
        const float lb = raw - marg;
        if (!(lb > tq) || nsum < 1e-30f) {
            cands.push_back({nsum < 1e-30f
                                     ? -std::numeric_limits<float>::infinity()
                                     : lb,
                             static_cast<uint32_t>(j)});
            if (ub_d) {
                const float ub = raw + marg;
                if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                    std::isfinite(ub) && ub < tq) {
                    gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                    tq = ub_d[0];
                }
            }
        }
    }
    ub_thr = tq;
}
#elif defined(__AVX2__)
FAISS_ALWAYS_INLINE void collect_panel_ivf_fp32_avx2(
        const float* yn_panel,
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* ub_d,
        float& ub_thr,
        std::vector<gemm_bf16_detail::LbCand>& cands) {
    float tq = ub_thr;
    const __m256 vxnq = _mm256_set1_ps(xnq);
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    const __m256 veps = _mm256_set1_ps(eps_margin);
    __m256 vtq = _mm256_set1_ps(tq);

    size_t c = 0;
    for (; c + 8 <= nr; c += 8) {
        const __m256 vnsum = _mm256_add_ps(vxnq, _mm256_loadu_ps(yn_panel + c));
        const __m256 vraw =
                _mm256_fmadd_ps(vneg2, _mm256_load_ps(ip_row + c), vnsum);
        const __m256 vlb = _mm256_fnmadd_ps(veps, vnsum, vraw);
        int m = _mm256_movemask_ps(_mm256_cmp_ps(vlb, vtq, _CMP_NGT_UQ));
        while (m) {
            int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const size_t j = j0 + cc;
            const float nsum = xnq + yn_panel[cc];
            const float raw = nsum - 2.0f * ip_row[cc];
            const float marg = eps_margin * nsum;
            const float lb = raw - marg;
            if (!(lb > tq) || nsum < 1e-30f) {
                cands.push_back({nsum < 1e-30f
                                         ? -std::numeric_limits<float>::infinity()
                                         : lb,
                                 static_cast<uint32_t>(j)});
                if (ub_d) {
                    const float ub = raw + marg;
                    if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                        std::isfinite(ub) && ub < tq) {
                        gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                        tq = ub_d[0];
                        vtq = _mm256_set1_ps(tq);
                    }
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const size_t j = j0 + c;
        const float nsum = xnq + yn_panel[c];
        const float raw = nsum - 2.0f * ip_row[c];
        const float marg = eps_margin * nsum;
        const float lb = raw - marg;
        if (!(lb > tq) || nsum < 1e-30f) {
            cands.push_back({nsum < 1e-30f
                                     ? -std::numeric_limits<float>::infinity()
                                     : lb,
                             static_cast<uint32_t>(j)});
            if (ub_d) {
                const float ub = raw + marg;
                if (nsum >= 1e-30f && raw > nsum * 1e-2f &&
                    std::isfinite(ub) && ub < tq) {
                    gemm_bf16_detail::maxheap_replace_top_val(k, ub_d, ub);
                    tq = ub_d[0];
                }
            }
        }
    }
    ub_thr = tq;
}
#endif

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void run_collect_ivf_fp32(
        const float* yn_panel,
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* ub_d,
        float& ub_thr,
        std::vector<gemm_bf16_detail::LbCand>& cands) {
#if defined(__AVX512F__)
    collect_panel_ivf_fp32_avx512(
            yn_panel, ip_row, j0, nr, k, xnq, eps_margin, ub_d, ub_thr, cands);
#elif defined(__AVX2__)
    collect_panel_ivf_fp32_avx2(
            yn_panel, ip_row, j0, nr, k, xnq, eps_margin, ub_d, ub_thr, cands);
#endif
}

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void rescore_deferred_ivf_batch4(
        const float* xq,
        const float* y,
        const idx_t* ids,
        size_t d,
        float final_ub_thr,
        const std::vector<gemm_bf16_detail::LbCand>& cands,
        std::vector<uint32_t>& pass_ids,
        InvertedListScanner::MultiQueryHits& hq) {
    pass_ids.clear();
    for (const auto& c : cands) {
        if (!(c.lb > final_ub_thr)) {
            pass_ids.push_back(c.j);
        }
    }
    bool heap_built = false;
    float local_thr = hq.threshold;
    const size_t np = pass_ids.size();
    size_t i = 0;
    for (; i + 4 <= np; i += 4) {
        if (i + 8 <= np) {
            const size_t pbytes = std::min<size_t>(d * sizeof(float), 512);
            for (int u = 4; u < 8; ++u) {
                const char* pp = reinterpret_cast<const char*>(
                        y + static_cast<size_t>(pass_ids[i + u]) * d);
                for (size_t off = 0; off < pbytes; off += 64) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(pp + off, 0, 1);
#endif
                }
            }
        }
        float d0, d1, d2, d3;
        fvec_L2sqr_batch_4<SL>(
                xq,
                y + static_cast<size_t>(pass_ids[i + 0]) * d,
                y + static_cast<size_t>(pass_ids[i + 1]) * d,
                y + static_cast<size_t>(pass_ids[i + 2]) * d,
                y + static_cast<size_t>(pass_ids[i + 3]) * d,
                d,
                d0,
                d1,
                d2,
                d3);
        if (d0 < local_thr) {
            push_ivf_hit_bounded(
                    hq, d0, ids[pass_ids[i + 0]], heap_built, local_thr);
        }
        if (d1 < local_thr) {
            push_ivf_hit_bounded(
                    hq, d1, ids[pass_ids[i + 1]], heap_built, local_thr);
        }
        if (d2 < local_thr) {
            push_ivf_hit_bounded(
                    hq, d2, ids[pass_ids[i + 2]], heap_built, local_thr);
        }
        if (d3 < local_thr) {
            push_ivf_hit_bounded(
                    hq, d3, ids[pass_ids[i + 3]], heap_built, local_thr);
        }
    }
    for (; i < np; ++i) {
        const size_t j = pass_ids[i];
        const float dj = fvec_L2sqr<SL>(xq, y + j * d, d);
        if (dj < local_thr) {
            push_ivf_hit_bounded(hq, dj, ids[j], heap_built, local_thr);
        }
    }
}

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void run_filter_knn(
        const float* xq,
        const float* y,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        size_t k,
        float xnq,
        float eps_margin,
        float* hd,
        int64_t* hi) {
#if defined(__AVX512F__)
    filter_panel_knn_avx512(
            xq, y, yn_panel, ip_row, d, j0, nr, k, xnq, eps_margin, hd, hi);
#elif defined(__AVX2__)
    filter_panel_knn_avx2(
            xq, y, yn_panel, ip_row, d, j0, nr, k, xnq, eps_margin, hd, hi);
#endif
}

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void run_filter_ivf(
        const float* xq,
        const float* y,
        const idx_t* ids,
        const float* yn_panel,
        const float* ip_row,
        size_t d,
        size_t j0,
        size_t nr,
        float xnq,
        float eps_margin,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
#if defined(__AVX512F__)
    filter_panel_ivf_avx512(
            xq,
            y,
            ids,
            yn_panel,
            ip_row,
            d,
            j0,
            nr,
            xnq,
            eps_margin,
            hq,
            heap_built,
            local_thr);
#elif defined(__AVX2__)
    filter_panel_ivf_avx2(
            xq,
            y,
            ids,
            yn_panel,
            ip_row,
            d,
            j0,
            nr,
            xnq,
            eps_margin,
            hq,
            heap_built,
            local_thr);
#endif
}

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void run_filter_knn_ip(
        const float* ip_row,
        size_t j0,
        size_t nr,
        size_t k,
        float* hd,
        int64_t* hi) {
#if defined(__AVX512F__)
    filter_panel_knn_ip_avx512(ip_row, j0, nr, k, hd, hi);
#elif defined(__AVX2__)
    filter_panel_knn_ip_avx2(ip_row, j0, nr, k, hd, hi);
#endif
}

template <SIMDLevel SL>
FAISS_ALWAYS_INLINE void run_filter_ivf_ip(
        const idx_t* ids,
        const float* ip_row,
        size_t j0,
        size_t nr,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
#if defined(__AVX512F__)
    filter_panel_ivf_ip_avx512(ids, ip_row, j0, nr, hq, heap_built, local_thr);
#elif defined(__AVX2__)
    filter_panel_ivf_ip_avx2(ids, ip_row, j0, nr, hq, heap_built, local_thr);
#endif
}

template <SIMDLevel SL>
void knn_L2sqr_packed_core(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2) {
    using C = CMax<float, int64_t>;
    const float eps_margin =
            std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);

    const bool in_omp = (omp_in_parallel() != 0);
    const size_t nt = in_omp
            ? size_t(1)
            : static_cast<size_t>(std::max(1, omp_get_max_threads()));

    // Single-query fast path (nx == 1): DB-parallel exact FP32 batch-4 scan.
    // Memory-bandwidth bound (~0.5 FLOP/byte), so direct exact FP32 saturates
    // DRAM/L3 bandwidth across all cores with zero packing/rescoring overhead.
    if (nx == 1) {
        const size_t n_tiles = std::min<size_t>(
                std::min<size_t>(nt, size_t(32)),
                std::max<size_t>(1, ny / size_t(1024)));
        const size_t tile_stride = std::max<size_t>(k, size_t(16));
        std::vector<float> t_dis;
        std::vector<int64_t> t_ids;
        if (n_tiles > 1) {
            t_dis.resize(n_tiles * tile_stride);
            t_ids.resize(n_tiles * tile_stride);
        }
#pragma omp parallel num_threads(static_cast<int>(n_tiles)) if (n_tiles > 1)
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            const size_t j_begin = tid * ny / n_tiles;
            const size_t j_end = (tid + 1) * ny / n_tiles;
            float* hd = (n_tiles == 1) ? vals : (t_dis.data() + tid * tile_stride);
            int64_t* hi = (n_tiles == 1) ? ids : (t_ids.data() + tid * tile_stride);
            heap_heapify<C>(k, hd, hi);
            float tq = hd[0];
            size_t j = j_begin;
            for (; j + 4 <= j_end; j += 4) {
                float d0, d1, d2, d3;
                fvec_L2sqr_batch_4<SL>(
                        x,
                        y + (j + 0) * d,
                        y + (j + 1) * d,
                        y + (j + 2) * d,
                        y + (j + 3) * d,
                        d,
                        d0,
                        d1,
                        d2,
                        d3);
                if (d0 < tq) {
                    maxheap_replace_top(k, hd, hi, d0, int64_t(j + 0));
                    tq = hd[0];
                }
                if (d1 < tq) {
                    maxheap_replace_top(k, hd, hi, d1, int64_t(j + 1));
                    tq = hd[0];
                }
                if (d2 < tq) {
                    maxheap_replace_top(k, hd, hi, d2, int64_t(j + 2));
                    tq = hd[0];
                }
                if (d3 < tq) {
                    maxheap_replace_top(k, hd, hi, d3, int64_t(j + 3));
                    tq = hd[0];
                }
            }
            for (; j < j_end; ++j) {
                float dj = fvec_L2sqr<SL>(x, y + j * d, d);
                if (dj < tq) {
                    maxheap_replace_top(k, hd, hi, dj, int64_t(j));
                    tq = hd[0];
                }
            }
            if (n_tiles == 1) {
                heap_reorder<C>(k, hd, hi);
            }
        }
        if (n_tiles > 1) {
            heap_heapify<C>(k, vals, ids);
            for (size_t t = 0; t < n_tiles; ++t) {
                const float* td = t_dis.data() + t * tile_stride;
                const int64_t* ti = t_ids.data() + t * tile_stride;
                for (size_t r = 0; r < k; ++r) {
                    if (ti[r] >= 0 && td[r] < vals[0]) {
                        maxheap_replace_top(k, vals, ids, td[r], ti[r]);
                    }
                }
            }
            heap_reorder<C>(k, vals, ids);
        }
        return;
    }

    // Single-threaded fast path: OpenBLAS tiled sgemm (zero OMP spinlock
    // clash when nt == 1; outperforms custom BF16/INT8 GEMMs on Zen 5!)
    // + single-pass SIMD top-k extraction + exact rescore.
    if (nt == 1 && nx >= 64 && ny >= 64) {
        static thread_local std::vector<float> s_xn;
        static thread_local std::vector<float> s_yn;
        static thread_local std::vector<float> s_ip;
        if (s_xn.size() < nx) {
            s_xn.resize(nx);
        }
        for (size_t i = 0; i < nx; ++i) {
            s_xn[i] = fvec_norm_L2sqr<SL>(x + i * d, d);
        }
        const float* yn_all = y_norm2;
        if (!yn_all) {
            if (s_yn.size() < ny) {
                s_yn.resize(ny);
            }
            for (size_t j = 0; j < ny; ++j) {
                s_yn[j] = fvec_norm_L2sqr<SL>(y + j * d, d);
            }
            yn_all = s_yn.data();
        }

        const size_t bx = std::min<size_t>(nx, 256);
        const size_t by = std::min<size_t>(ny, 4096);
        if (s_ip.size() < bx * by + 16) {
            s_ip.resize(bx * by + 16);
        }
        float* ip_buf = reinterpret_cast<float*>(
                (reinterpret_cast<uintptr_t>(s_ip.data()) + 63) &
                ~uintptr_t(63));

        for (size_t i0 = 0; i0 < nx; i0 += bx) {
            const size_t cur_nx = std::min(bx, nx - i0);
            for (size_t ii = 0; ii < cur_nx; ++ii) {
                heap_heapify<C>(k, vals + (i0 + ii) * k, ids + (i0 + ii) * k);
            }
            for (size_t j0 = 0; j0 < ny; j0 += by) {
                const size_t cur_ny = std::min(by, ny - j0);
                FINTEGER m = static_cast<FINTEGER>(cur_ny);
                FINTEGER n = static_cast<FINTEGER>(cur_nx);
                FINTEGER kk = static_cast<FINTEGER>(d);
                float alpha = 1.0f;
                float beta = 0.0f;
                sgemm_("T",
                       "N",
                       &m,
                       &n,
                       &kk,
                       &alpha,
                       y + j0 * d,
                       &kk,
                       x + i0 * d,
                       &kk,
                       &beta,
                       ip_buf,
                       &m);
                const float* yn_blk = yn_all + j0;
                for (size_t ii = 0; ii < cur_nx; ++ii) {
                    const size_t qi = i0 + ii;
                    float* hd = vals + qi * k;
                    int64_t* hi = ids + qi * k;
                    const float* ip_row = ip_buf + ii * cur_ny;
                    const float xnq = s_xn[qi];
                    const float* xq = x + qi * d;
                    float tq = hd[0];
                    const float two_eps = 2.0f * eps_margin;
                    size_t j = 0;
#if defined(__AVX512F__)
                    const __m512 vxnq = _mm512_set1_ps(xnq);
                    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
                    const __m512 v2eps = _mm512_set1_ps(two_eps);
                    __m512 vtq = _mm512_set1_ps(tq);
                    for (; j + 16 <= cur_ny; j += 16) {
                        __m512 vnsum = _mm512_add_ps(
                                vxnq, _mm512_loadu_ps(yn_blk + j));
                        __m512 vraw = _mm512_fmadd_ps(
                                vneg2, _mm512_loadu_ps(ip_row + j), vnsum);
                        __m512 vlb = _mm512_fnmadd_ps(v2eps, vnsum, vraw);
                        uint32_t mask = static_cast<uint32_t>(
                                _mm512_cmp_ps_mask(vlb, vtq, _CMP_LT_OQ));
                        while (mask) {
                            int b = __builtin_ctz(mask);
                            mask &= mask - 1;
                            const size_t jj = j + static_cast<size_t>(b);
                            const float nsum = xnq + yn_blk[jj];
                            const float raw = nsum - 2.0f * ip_row[jj];
                            const float err = nsum * eps_margin;
                            if (raw - 2.0f * err < tq) {
                                const size_t gj = j0 + jj;
                                float cand_d = (raw <= nsum * 1e-2f ||
                                                raw + 2.0f * err >= tq)
                                        ? fvec_L2sqr<SL>(xq, y + gj * d, d)
                                        : raw;
                                if (cand_d < tq) {
                                    maxheap_replace_top(
                                            k, hd, hi, cand_d, int64_t(gj));
                                    tq = hd[0];
                                    vtq = _mm512_set1_ps(tq);
                                }
                            }
                        }
                    }
#elif defined(__AVX2__)
                    const __m256 vxnq = _mm256_set1_ps(xnq);
                    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
                    const __m256 v2eps = _mm256_set1_ps(two_eps);
                    __m256 vtq = _mm256_set1_ps(tq);
                    for (; j + 8 <= cur_ny; j += 8) {
                        __m256 vnsum = _mm256_add_ps(
                                vxnq, _mm256_loadu_ps(yn_blk + j));
                        __m256 vraw = _mm256_fmadd_ps(
                                vneg2, _mm256_loadu_ps(ip_row + j), vnsum);
                        __m256 vlb = _mm256_fnmadd_ps(v2eps, vnsum, vraw);
                        int mask = _mm256_movemask_ps(
                                _mm256_cmp_ps(vlb, vtq, _CMP_LT_OQ));
                        while (mask) {
                            int b = __builtin_ctz(mask);
                            mask &= mask - 1;
                            const size_t jj = j + static_cast<size_t>(b);
                            const float nsum = xnq + yn_blk[jj];
                            const float raw = nsum - 2.0f * ip_row[jj];
                            const float err = nsum * eps_margin;
                            if (raw - 2.0f * err < tq) {
                                const size_t gj = j0 + jj;
                                float cand_d = (raw <= nsum * 1e-2f ||
                                                raw + 2.0f * err >= tq)
                                        ? fvec_L2sqr<SL>(xq, y + gj * d, d)
                                        : raw;
                                if (cand_d < tq) {
                                    maxheap_replace_top(
                                            k, hd, hi, cand_d, int64_t(gj));
                                    tq = hd[0];
                                    vtq = _mm256_set1_ps(tq);
                                }
                            }
                        }
                    }
#endif
                    for (; j < cur_ny; ++j) {
                        const float nsum = xnq + yn_blk[j];
                        const float raw = nsum - 2.0f * ip_row[j];
                        const float err = nsum * eps_margin;
                        if (raw - 2.0f * err < tq) {
                            const size_t gj = j0 + j;
                            float cand_d = (raw <= nsum * 1e-2f ||
                                            raw + 2.0f * err >= tq)
                                    ? fvec_L2sqr<SL>(xq, y + gj * d, d)
                                    : raw;
                            if (cand_d < tq) {
                                maxheap_replace_top(
                                        k, hd, hi, cand_d, int64_t(gj));
                                tq = hd[0];
                            }
                        }
                    }
                }
            }
            for (size_t ii = 0; ii < cur_nx; ++ii) {
                const size_t qi = i0 + ii;
                rescore_topk_exact<SL>(
                        x + qi * d, y, d, k, vals + qi * k, ids + qi * k, true);
            }
        }
        return;
    }

    // Small-nx regime (e.g., flat_l2_k10: nx=2..24, arbitrary ny):
    // Zero-pack direct-stream kernel (no B-pack transpose, fused y_norm2,
    // up to 32 DB-parallel threads for large ny).
    if (nx <= 24) {
#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        // Direct zero-pack exact FP32 6x4 AVX-512 kernel for small-nx L2:
        // zero packing, zero sqrt, zero Cauchy-Schwarz rescore, zero barrier.
        // 24 ZMM accumulators + 4 y + 1 x = 29 ZMMs (zero register spills).
        if (ny >= 512 && d >= 32 && k > 0 && k <= 256) {
            auto micro_mx4_l2_avx512 = [](size_t m_cnt,
                                          const float* const* xs,
                                          const float* y0,
                                          const float* y1,
                                          const float* y2,
                                          const float* y3,
                                          size_t dim,
                                          float out[6][4]) {
                auto run_m = [&]<size_t M>() {
                    __m512 acc[M][4];
                    for (size_t i = 0; i < M; ++i) {
                        for (size_t j = 0; j < 4; ++j) {
                            acc[i][j] = _mm512_setzero_ps();
                        }
                    }
                    size_t col = 0;
                    for (; col + 16 <= dim; col += 16) {
                        const __m512 vy0 = _mm512_loadu_ps(y0 + col);
                        const __m512 vy1 = _mm512_loadu_ps(y1 + col);
                        const __m512 vy2 = _mm512_loadu_ps(y2 + col);
                        const __m512 vy3 = _mm512_loadu_ps(y3 + col);
                        for (size_t i = 0; i < M; ++i) {
                            const __m512 vx = _mm512_loadu_ps(xs[i] + col);
                            const __m512 d0 = _mm512_sub_ps(vx, vy0);
                            const __m512 d1 = _mm512_sub_ps(vx, vy1);
                            const __m512 d2 = _mm512_sub_ps(vx, vy2);
                            const __m512 d3 = _mm512_sub_ps(vx, vy3);
                            acc[i][0] = _mm512_fmadd_ps(d0, d0, acc[i][0]);
                            acc[i][1] = _mm512_fmadd_ps(d1, d1, acc[i][1]);
                            acc[i][2] = _mm512_fmadd_ps(d2, d2, acc[i][2]);
                            acc[i][3] = _mm512_fmadd_ps(d3, d3, acc[i][3]);
                        }
                    }
                    if (col < dim) {
                        const __mmask16 mk = static_cast<__mmask16>(
                                (1u << (dim - col)) - 1u);
                        const __m512 vy0 = _mm512_maskz_loadu_ps(mk, y0 + col);
                        const __m512 vy1 = _mm512_maskz_loadu_ps(mk, y1 + col);
                        const __m512 vy2 = _mm512_maskz_loadu_ps(mk, y2 + col);
                        const __m512 vy3 = _mm512_maskz_loadu_ps(mk, y3 + col);
                        for (size_t i = 0; i < M; ++i) {
                            const __m512 vx =
                                    _mm512_maskz_loadu_ps(mk, xs[i] + col);
                            const __m512 d0 = _mm512_sub_ps(vx, vy0);
                            const __m512 d1 = _mm512_sub_ps(vx, vy1);
                            const __m512 d2 = _mm512_sub_ps(vx, vy2);
                            const __m512 d3 = _mm512_sub_ps(vx, vy3);
                            acc[i][0] = _mm512_fmadd_ps(d0, d0, acc[i][0]);
                            acc[i][1] = _mm512_fmadd_ps(d1, d1, acc[i][1]);
                            acc[i][2] = _mm512_fmadd_ps(d2, d2, acc[i][2]);
                            acc[i][3] = _mm512_fmadd_ps(d3, d3, acc[i][3]);
                        }
                    }
                    for (size_t i = 0; i < M; ++i) {
                        out[i][0] = _mm512_reduce_add_ps(acc[i][0]);
                        out[i][1] = _mm512_reduce_add_ps(acc[i][1]);
                        out[i][2] = _mm512_reduce_add_ps(acc[i][2]);
                        out[i][3] = _mm512_reduce_add_ps(acc[i][3]);
                    }
                };
                switch (m_cnt) {
                    case 6: run_m.template operator()<6>(); break;
                    case 5: run_m.template operator()<5>(); break;
                    case 4: run_m.template operator()<4>(); break;
                    case 3: run_m.template operator()<3>(); break;
                    case 2: run_m.template operator()<2>(); break;
                    default: run_m.template operator()<1>(); break;
                }
            };

            const size_t min_per_thr_512 = 256;
            const size_t max_tiles_512 = std::min<size_t>(nt, size_t(32));
            const size_t n_tiles_512 = std::min<size_t>(
                    max_tiles_512,
                    std::max<size_t>(1, ny / min_per_thr_512));
            const size_t tile_stride_512 = std::max<size_t>(k, 16);
            static thread_local std::vector<float> s_tdis_512;
            static thread_local std::vector<int64_t> s_tids_512;
            if (n_tiles_512 > 1) {
                const size_t need = n_tiles_512 * nx * tile_stride_512;
                if (s_tdis_512.size() < need) {
                    s_tdis_512.resize(need);
                    s_tids_512.resize(need);
                }
            }
            float* tdis_ptr = (n_tiles_512 > 1) ? s_tdis_512.data() : nullptr;
            int64_t* tids_ptr = (n_tiles_512 > 1) ? s_tids_512.data() : nullptr;

#pragma omp parallel num_threads(static_cast<int>(n_tiles_512)) \
        if (n_tiles_512 > 1)
            {
                const size_t tid = static_cast<size_t>(omp_get_thread_num());
                const size_t j_begin = tid * ny / n_tiles_512;
                const size_t j_end = (tid + 1) * ny / n_tiles_512;
                float* my_dis = (n_tiles_512 == 1)
                        ? vals
                        : (tdis_ptr + tid * nx * tile_stride_512);
                int64_t* my_ids = (n_tiles_512 == 1)
                        ? ids
                        : (tids_ptr + tid * nx * tile_stride_512);
                const size_t my_stride =
                        (n_tiles_512 == 1) ? k : tile_stride_512;

                for (size_t i = 0; i < nx; ++i) {
                    heap_heapify<C>(
                            k, my_dis + i * my_stride, my_ids + i * my_stride);
                }

                size_t j = j_begin;
                for (; j + 4 <= j_end; j += 4) {
                    const float* y0 = y + (j + 0) * d;
                    const float* y1 = y + (j + 1) * d;
                    const float* y2 = y + (j + 2) * d;
                    const float* y3 = y + (j + 3) * d;
                    for (size_t q0 = 0; q0 < nx; q0 += 6) {
                        const size_t m_cnt = std::min<size_t>(6, nx - q0);
                        const float* xs[6];
                        for (size_t u = 0; u < m_cnt; ++u) {
                            xs[u] = x + (q0 + u) * d;
                        }
                        alignas(64) float out[6][4];
                        micro_mx4_l2_avx512(m_cnt, xs, y0, y1, y2, y3, d, out);
                        for (size_t u = 0; u < m_cnt; ++u) {
                            float* hd = my_dis + (q0 + u) * my_stride;
                            int64_t* hi = my_ids + (q0 + u) * my_stride;
                            for (size_t v = 0; v < 4; ++v) {
                                if (out[u][v] < hd[0]) {
                                    maxheap_replace_top(
                                            k,
                                            hd,
                                            hi,
                                            out[u][v],
                                            static_cast<int64_t>(j + v));
                                }
                            }
                        }
                    }
                }
                for (; j < j_end; ++j) {
                    const float* yj = y + j * d;
                    for (size_t i = 0; i < nx; ++i) {
                        const float exact = fvec_L2sqr<SL>(x + i * d, yj, d);
                        float* hd = my_dis + i * my_stride;
                        int64_t* hi = my_ids + i * my_stride;
                        if (exact < hd[0]) {
                            maxheap_replace_top(
                                    k, hd, hi, exact, static_cast<int64_t>(j));
                        }
                    }
                }
            }

            if (n_tiles_512 > 1) {
                for (size_t i = 0; i < nx; ++i) {
                    float* out_d = vals + i * k;
                    int64_t* out_i = ids + i * k;
                    heap_heapify<C>(k, out_d, out_i);
                    for (size_t t = 0; t < n_tiles_512; ++t) {
                        const float* td =
                                tdis_ptr + (t * nx + i) * tile_stride_512;
                        const int64_t* ti =
                                tids_ptr + (t * nx + i) * tile_stride_512;
                        for (size_t r = 0; r < k; ++r) {
                            if (ti[r] >= 0 && td[r] < out_d[0]) {
                                maxheap_replace_top(
                                        k, out_d, out_i, td[r], ti[r]);
                            }
                        }
                    }
                    heap_reorder<C>(k, out_d, out_i);
                }
            } else {
                for (size_t i = 0; i < nx; ++i) {
                    heap_reorder<C>(k, vals + i * k, ids + i * k);
                }
            }
            return;
        }
#endif
        constexpr size_t kMaxStackTiles = 8;
        constexpr size_t kMaxStackK = 64;
        const size_t min_per_thr = 1024;
        const size_t max_tiles = std::min<size_t>(nt, size_t(32));
        const size_t n_tiles = std::min<size_t>(
                max_tiles,
                std::max<size_t>(1, ny / min_per_thr));
        const size_t tile_stride = std::max<size_t>(k, 16);

        alignas(64) float stack_dis[kMaxStackTiles * 24 * kMaxStackK];
        alignas(64) int64_t stack_ids[kMaxStackTiles * 24 * kMaxStackK];
        static thread_local std::vector<float> s_heap_dis;
        static thread_local std::vector<int64_t> s_heap_ids;
        float* tile_dis_ptr = stack_dis;
        int64_t* tile_ids_ptr = stack_ids;
        if (n_tiles > 1 &&
            (n_tiles > kMaxStackTiles || tile_stride > kMaxStackK)) {
            const size_t need = n_tiles * nx * tile_stride;
            if (s_heap_dis.size() < need) {
                s_heap_dis.resize(need);
                s_heap_ids.resize(need);
            }
            tile_dis_ptr = s_heap_dis.data();
            tile_ids_ptr = s_heap_ids.data();
        }

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        if (x86_isa_caps::has_avx512_bf16() && d >= 32) {
            const size_t k2 = (d + 1) >> 1;
            if (nx >= 9 && k > 0 && k <= 256) {
                // Single-pack BF16 CS path for nx=9..24 (e.g., flat_l2_k10
                // nx=16, ny=4096): packs each DB panel of 32 ONCE instead of
                // converting FP32->BF16 twice per vector, and uses deferred
                // exact batch-4 rescore with all 16 cores on Zen 5.
                alignas(64) float x_norms[24];
                alignas(64) float x_norm[24];
                alignas(64) float x_err[24];
                static thread_local std::vector<uint32_t> s_qbf16_sp;
                if (s_qbf16_sp.size() < 24 * k2 + 16) {
                    s_qbf16_sp.resize(24 * k2 + 16);
                }
                uint32_t* q_bf16 = reinterpret_cast<uint32_t*>(
                        (reinterpret_cast<uintptr_t>(s_qbf16_sp.data()) + 63) &
                        ~uintptr_t(63));
                for (size_t i = 0; i < nx; ++i) {
                    float eq = 0.0f;
                    const float n2 =
                            gemm_bf16_detail::convert_vec_f32_to_bf16_norm2_err(
                                    x + i * d, d, q_bf16 + i * k2, eq);
                    x_norms[i] = n2;
                    x_norm[i] = std::sqrt(std::max(0.0f, n2));
                    x_err[i] = eq;
                }

#pragma omp parallel num_threads(static_cast<int>(n_tiles)) if (n_tiles > 1)
                {
                    const size_t tid = static_cast<size_t>(omp_get_thread_num());
                    const size_t j_begin = tid * ny / n_tiles;
                    const size_t j_end = (tid + 1) * ny / n_tiles;

                    float* my_dis = (n_tiles == 1)
                            ? vals
                            : (tile_dis_ptr + tid * nx * tile_stride);
                    int64_t* my_ids = (n_tiles == 1)
                            ? ids
                            : (tile_ids_ptr + tid * nx * tile_stride);
                    const size_t my_stride = (n_tiles == 1) ? k : tile_stride;

                    static thread_local std::vector<uint32_t> s_bp;
                    static thread_local std::vector<uint32_t> s_tmp;
                    static thread_local std::vector<float> s_ub_d;
                    static thread_local std::vector<
                            std::vector<gemm_bf16_detail::LbCand>>
                            s_q_cands;
                    static thread_local std::vector<uint32_t> s_pass_ids;
                    if (s_bp.size() < k2 * 32 + 16) {
                        s_bp.resize(k2 * 32 + 16);
                    }
                    if (s_tmp.size() < 32 * k2) {
                        s_tmp.resize(32 * k2);
                    }
                    if (s_ub_d.size() < nx * k) {
                        s_ub_d.resize(nx * k);
                    }
                    if (s_q_cands.size() < nx) {
                        s_q_cands.resize(nx);
                    }
                    const float inf_f =
                            std::numeric_limits<float>::infinity();
                    std::fill(s_ub_d.data(), s_ub_d.data() + nx * k, inf_f);
                    for (size_t i = 0; i < nx; ++i) {
                        s_q_cands[i].clear();
                    }

                    uint32_t* b_panel = reinterpret_cast<uint32_t*>(
                            (reinterpret_cast<uintptr_t>(s_bp.data()) + 63) &
                            ~uintptr_t(63));
                    alignas(64) float yn_panel[32];
                    alignas(64) float ynorm_panel[32];
                    alignas(64) float yerr_panel[32];
                    alignas(64) float out[12][32];

                    for (size_t j0 = j_begin; j0 < j_end; j0 += 32) {
                        const size_t nr = std::min<size_t>(32, j_end - j0);
                        gemm_bf16_detail::pack_b_panel_bf16_32_err(
                                y + j0 * d,
                                d,
                                nr,
                                b_panel,
                                yn_panel,
                                ynorm_panel,
                                yerr_panel,
                                s_tmp.data());
                        for (size_t q0 = 0; q0 < nx; q0 += 12) {
                            const size_t m_cnt = std::min<size_t>(12, nx - q0);
                            const uint32_t* qs[12];
                            for (size_t u = 0; u < m_cnt; ++u) {
                                qs[u] = q_bf16 + (q0 + u) * k2;
                            }
                            for (size_t u = m_cnt; u < 12; ++u) {
                                qs[u] = qs[0];
                            }
                            gemm_bf16_detail::micro_mx32_bf16_avx512(
                                    m_cnt, qs, b_panel, k2, out);
                            for (size_t u = 0; u < m_cnt; ++u) {
                                const size_t qi = q0 + u;
                                gemm_bf16_detail::collect_panel_knn_bf16_cs_avx512(
                                        yn_panel,
                                        ynorm_panel,
                                        yerr_panel,
                                        out[u],
                                        j0,
                                        nr,
                                        k,
                                        x_norms[qi],
                                        x_norm[qi],
                                        x_err[qi],
                                        eps_margin,
                                        s_ub_d.data() + qi * k,
                                        s_q_cands[qi]);
                            }
                        }
                    }

                    for (size_t i = 0; i < nx; ++i) {
                        rescore_deferred_knn_batch4<SL>(
                                x + i * d,
                                y,
                                d,
                                k,
                                s_ub_d[i * k],
                                s_q_cands[i],
                                s_pass_ids,
                                my_dis + i * my_stride,
                                my_ids + i * my_stride);
                    }
                }

                if (n_tiles > 1) {
                    for (size_t i = 0; i < nx; ++i) {
                        float* out_d = vals + i * k;
                        int64_t* out_i = ids + i * k;
                        heap_heapify<C>(k, out_d, out_i);
                        for (size_t t = 0; t < n_tiles; ++t) {
                            const float* td =
                                    tile_dis_ptr + (t * nx + i) * tile_stride;
                            const int64_t* ti =
                                    tile_ids_ptr + (t * nx + i) * tile_stride;
                            for (size_t r = 0; r < k; ++r) {
                                if (ti[r] >= 0 && td[r] < out_d[0]) {
                                    maxheap_replace_top(
                                            k, out_d, out_i, td[r], ti[r]);
                                }
                            }
                        }
                        heap_reorder<C>(k, out_d, out_i);
                    }
                }
                return;
            }
            const size_t k2_pad = (k2 + 15) & ~size_t(15);
            const float bf16_margin = 0.0082f + eps_margin;
            alignas(64) float x_norms[24];
            static thread_local std::vector<uint32_t> s_qbf16;
            if (s_qbf16.size() < 24 * k2_pad + 16) {
                s_qbf16.resize(24 * k2_pad + 16);
            }
            uint32_t* q_bf16 = reinterpret_cast<uint32_t*>(
                    (reinterpret_cast<uintptr_t>(s_qbf16.data()) + 63) &
                    ~uintptr_t(63));
            for (size_t i = 0; i < nx; ++i) {
                uint32_t* dst = q_bf16 + i * k2_pad;
                x_norms[i] = gemm_bf16_detail::convert_vec_f32_to_bf16_norm2(
                        x + i * d, d, dst);
                if (k2 < k2_pad) {
                    std::memset(dst + k2, 0, (k2_pad - k2) * sizeof(uint32_t));
                }
            }

#pragma omp parallel num_threads(static_cast<int>(n_tiles)) if (n_tiles > 1)
            {
                const size_t tid = static_cast<size_t>(omp_get_thread_num());
                const size_t j_begin = tid * ny / n_tiles;
                const size_t j_end = (tid + 1) * ny / n_tiles;

                float* my_dis = (n_tiles == 1)
                        ? vals
                        : (tile_dis_ptr + tid * nx * tile_stride);
                int64_t* my_ids = (n_tiles == 1)
                        ? ids
                        : (tile_ids_ptr + tid * nx * tile_stride);
                const size_t my_stride = (n_tiles == 1) ? k : tile_stride;

                for (size_t i = 0; i < nx; ++i) {
                    heap_heapify<C>(
                            k, my_dis + i * my_stride, my_ids + i * my_stride);
                }

                constexpr size_t kBlk = 48; // 16 x 3 vectors (multiple of 16)
                alignas(64) float yn_buf[kBlk];
                alignas(64) float ip_buf[24][kBlk];

                for (size_t j0 = j_begin; j0 < j_end; j0 += kBlk) {
                    const size_t nr = std::min<size_t>(kBlk, j_end - j0);
                    const float* yn_ptr = y_norm2 ? (y_norm2 + j0) : yn_buf;
                    size_t b = 0;
                    for (; b + 3 <= nr; b += 3) {
                        const float* y0 = y + (j0 + b + 0) * d;
                        const float* y1 = y + (j0 + b + 1) * d;
                        const float* y2 = y + (j0 + b + 2) * d;
                        for (size_t q0 = 0; q0 < nx; q0 += 8) {
                            const size_t qcnt = std::min<size_t>(8, nx - q0);
                            const uint32_t* qs[8];
                            for (size_t u = 0; u < qcnt; ++u) {
                                qs[u] = q_bf16 + (q0 + u) * k2_pad;
                            }
                            for (size_t u = qcnt; u < 8; ++u) {
                                qs[u] = qs[0];
                            }
                            float ip3[8][3];
                            gemm_bf16_detail::direct_8x3_bf16_avx512(
                                    qs,
                                    y0,
                                    y1,
                                    y2,
                                    d,
                                    (!y_norm2 && q0 == 0),
                                    yn_buf + b,
                                    ip3);
                            for (size_t u = 0; u < qcnt; ++u) {
                                ip_buf[q0 + u][b + 0] = ip3[u][0];
                                ip_buf[q0 + u][b + 1] = ip3[u][1];
                                ip_buf[q0 + u][b + 2] = ip3[u][2];
                            }
                        }
                    }
                    if (b < nr) {
                        for (size_t r = b; r < nr; ++r) {
                            const float* yr = y + (j0 + r) * d;
                            for (size_t i = 0; i < nx; ++i) {
                                const float exact = fvec_L2sqr<SL>(
                                        x + i * d, yr, d);
                                float* hd = my_dis + i * my_stride;
                                int64_t* hi = my_ids + i * my_stride;
                                if (exact < hd[0]) {
                                    maxheap_replace_top(
                                            k, hd, hi, exact, int64_t(j0 + r));
                                }
                            }
                        }
                    }
                    if (b > 0) {
                        for (size_t i = 0; i < nx; ++i) {
                            gemm_bf16_detail::filter_panel_knn_bf16_avx512(
                                    x + i * d,
                                    y,
                                    yn_ptr,
                                    ip_buf[i],
                                    d,
                                    j0,
                                    b,
                                    k,
                                    x_norms[i],
                                    bf16_margin,
                                    my_dis + i * my_stride,
                                    my_ids + i * my_stride);
                        }
                    }
                }
                if (n_tiles == 1) {
                    for (size_t i = 0; i < nx; ++i) {
                        heap_reorder<C>(k, vals + i * k, ids + i * k);
                    }
                }
            }

            if (n_tiles > 1) {
                for (size_t i = 0; i < nx; ++i) {
                    float* out_d = vals + i * k;
                    int64_t* out_i = ids + i * k;
                    heap_heapify<C>(k, out_d, out_i);
                    for (size_t t = 0; t < n_tiles; ++t) {
                        const float* td =
                                tile_dis_ptr + (t * nx + i) * tile_stride;
                        const int64_t* ti =
                                tile_ids_ptr + (t * nx + i) * tile_stride;
                        for (size_t r = 0; r < k; ++r) {
                            if (ti[r] >= 0 && td[r] < out_d[0]) {
                                maxheap_replace_top(
                                        k, out_d, out_i, td[r], ti[r]);
                            }
                        }
                    }
                    heap_reorder<C>(k, out_d, out_i);
                }
            }
            return;
        }
#endif

        alignas(64) float x_norms[24];
        for (size_t i = 0; i < nx; ++i) {
            x_norms[i] = fvec_norm_L2sqr<SL>(x + i * d, d);
        }

#pragma omp parallel num_threads(static_cast<int>(n_tiles)) if (n_tiles > 1)
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            const size_t j_begin = tid * ny / n_tiles;
            const size_t j_end = (tid + 1) * ny / n_tiles;

            float* my_dis = (n_tiles == 1)
                    ? vals
                    : (tile_dis_ptr + tid * nx * tile_stride);
            int64_t* my_ids = (n_tiles == 1)
                    ? ids
                    : (tile_ids_ptr + tid * nx * tile_stride);
            const size_t my_stride = (n_tiles == 1) ? k : tile_stride;

            for (size_t i = 0; i < nx; ++i) {
                heap_heapify<C>(k, my_dis + i * my_stride, my_ids + i * my_stride);
            }

#if defined(__AVX2__) && !defined(__AVX512F__)
            constexpr size_t kBlk = 24; // 8 x 3 vectors (multiple of 8)
            alignas(64) float yn_buf[kBlk];
            alignas(64) float ip_buf[24][kBlk];

            for (size_t j0 = j_begin; j0 < j_end; j0 += kBlk) {
                const size_t nr = std::min<size_t>(kBlk, j_end - j0);
                const float* yn_ptr = y_norm2 ? (y_norm2 + j0) : yn_buf;
                size_t b = 0;
                for (; b + 3 <= nr; b += 3) {
                    const float* y0 = y + (j0 + b + 0) * d;
                    const float* y1 = y + (j0 + b + 1) * d;
                    const float* y2 = y + (j0 + b + 2) * d;
                    for (size_t q0 = 0; q0 < nx; q0 += 4) {
                        const size_t qcnt = std::min<size_t>(4, nx - q0);
                        const float* qs[4];
                        for (size_t u = 0; u < qcnt; ++u) {
                            qs[u] = x + (q0 + u) * d;
                        }
                        for (size_t u = qcnt; u < 4; ++u) {
                            qs[u] = qs[0];
                        }
                        float ip3[4][3];
                        direct_4x3_avx2(
                                qs[0],
                                qs[1],
                                qs[2],
                                qs[3],
                                y0,
                                y1,
                                y2,
                                d,
                                (!y_norm2 && q0 == 0),
                                yn_buf + b,
                                ip3);
                        for (size_t u = 0; u < qcnt; ++u) {
                            ip_buf[q0 + u][b + 0] = ip3[u][0];
                            ip_buf[q0 + u][b + 1] = ip3[u][1];
                            ip_buf[q0 + u][b + 2] = ip3[u][2];
                        }
                    }
                }
                if (b < nr) {
                    for (size_t r = b; r < nr; ++r) {
                        const float* yr = y + (j0 + r) * d;
                        for (size_t i = 0; i < nx; ++i) {
                            const float exact =
                                    fvec_L2sqr<SL>(x + i * d, yr, d);
                            float* hd = my_dis + i * my_stride;
                            int64_t* hi = my_ids + i * my_stride;
                            if (exact < hd[0]) {
                                maxheap_replace_top(
                                        k, hd, hi, exact, int64_t(j0 + r));
                            }
                        }
                    }
                }
                if (b > 0) {
                    for (size_t i = 0; i < nx; ++i) {
                        run_filter_knn<SL>(
                                x + i * d,
                                y,
                                yn_ptr,
                                ip_buf[i],
                                d,
                                j0,
                                b,
                                k,
                                x_norms[i],
                                eps_margin,
                                my_dis + i * my_stride,
                                my_ids + i * my_stride);
                    }
                }
            }
#else
            constexpr size_t kKc = 128;
            alignas(64) float b_tile[kKc * kNR];
            alignas(64) float yn_loc[kNR];
            alignas(64) float out_all[24][kNR];

            for (size_t j0 = j_begin; j0 < j_end; j0 += kNR) {
                const size_t nr = std::min<size_t>(kNR, j_end - j0);
                const float* yn_ptr = y_norm2 ? (y_norm2 + j0) : yn_loc;
                if (!y_norm2) {
                    for (size_t r = 0; r < nr; ++r) {
                        yn_loc[r] = fvec_norm_L2sqr<SL>(y + (j0 + r) * d, d);
                    }
                }
                for (size_t k0 = 0; k0 < d; k0 += kKc) {
                    const size_t kc = std::min(kKc, d - k0);
                    pack_b_panel<kNR>(y + j0 * d, d, nr, k0, kc, b_tile);
                    const bool accum = (k0 > 0);
                    for (size_t q0 = 0; q0 < nx; q0 += kMR) {
                        const size_t qcnt = std::min(kMR, nx - q0);
                        const float* qs[kMR];
                        for (size_t u = 0; u < qcnt; ++u) {
                            qs[u] = x + (q0 + u) * d;
                        }
                        for (size_t u = qcnt; u < kMR; ++u) {
                            qs[u] = qs[0];
                        }
                        alignas(64) float out_blk[kMR][kNR];
                        if (accum) {
                            for (size_t u = 0; u < qcnt; ++u) {
                                std::memcpy(
                                        out_blk[u],
                                        out_all[q0 + u],
                                        sizeof(float) * kNR);
                            }
                        }
                        run_micro_kernel<SL>(qs, b_tile, k0, kc, out_blk, accum);
                        for (size_t u = 0; u < qcnt; ++u) {
                            std::memcpy(
                                    out_all[q0 + u],
                                    out_blk[u],
                                    sizeof(float) * kNR);
                        }
                    }
                }
                for (size_t i = 0; i < nx; ++i) {
                    run_filter_knn<SL>(
                            x + i * d,
                            y,
                            yn_ptr,
                            out_all[i],
                            d,
                            j0,
                            nr,
                            k,
                            x_norms[i],
                            eps_margin,
                            my_dis + i * my_stride,
                            my_ids + i * my_stride);
                }
            }
#endif
            if (n_tiles == 1) {
                for (size_t i = 0; i < nx; ++i) {
                    rescore_topk_exact<SL>(
                            x + i * d, y, d, k, vals + i * k, ids + i * k, true);
                }
            }
        }

        if (n_tiles > 1) {
            for (size_t i = 0; i < nx; ++i) {
                float* out_d = vals + i * k;
                int64_t* out_i = ids + i * k;
                heap_heapify<C>(k, out_d, out_i);
                for (size_t t = 0; t < n_tiles; ++t) {
                    const float* td =
                            tile_dis_ptr + (t * nx + i) * tile_stride;
                    const int64_t* ti =
                            tile_ids_ptr + (t * nx + i) * tile_stride;
                    for (size_t r = 0; r < k; ++r) {
                        if (ti[r] >= 0 && td[r] < out_d[0]) {
                            maxheap_replace_top(k, out_d, out_i, td[r], ti[r]);
                        }
                    }
                }
                rescore_topk_exact<SL>(x + i * d, y, d, k, out_d, out_i, true);
            }
        }
        return;
    }

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
    // Zen 5 / SPR AVX512_BF16 large-nx regime (e.g., coarse_q 1000 x 1024 OR
    // arbitrary IndexFlatL2 ny = 10k..1M):
    // L3-tiled kYBlk (<= 1.5 MB BF16 B-pack; single tile when ny <= 4096),
    // 12x32 vdpbf16ps runs at 128 FLOP/cycle (2x FP32) with exact Cauchy-Schwarz
    // lower-bound guard and exact FP32 L2 rescoring of passing candidates.
    if (x86_isa_caps::has_avx512_bf16() && d >= 32) {
        const size_t k2 = (d + 1) >> 1;
        const size_t kYBlk = (ny <= 4096)
                ? ny
                : std::max<size_t>(
                          256,
                          ((1536ULL * 1024) / std::max<size_t>(k2 * 4, 1)) &
                                  ~size_t(31));
        const size_t max_panels = (kYBlk + 31) >> 5;

        static thread_local std::vector<uint32_t> s_bpack_bf16;
        static thread_local std::vector<uint32_t> s_qpack_bf16;
        static thread_local std::vector<float> s_x_norms;
        static thread_local std::vector<float> s_x_norm;
        static thread_local std::vector<float> s_x_err;
        static thread_local std::vector<float> s_y_norms_blk;
        static thread_local std::vector<float> s_y_norm_blk;
        static thread_local std::vector<float> s_y_err_blk;
        const size_t b_u32 = max_panels * k2 * 32 + 16;
        const size_t q_u32 = nx * k2 + 16;
        if (s_bpack_bf16.size() < b_u32) {
            s_bpack_bf16.resize(b_u32);
        }
        if (s_qpack_bf16.size() < q_u32) {
            s_qpack_bf16.resize(q_u32);
        }
        if (s_x_norms.size() < nx) {
            s_x_norms.resize(nx);
            s_x_norm.resize(nx);
            s_x_err.resize(nx);
        }
        if (s_y_norms_blk.size() < kYBlk) {
            s_y_norms_blk.resize(kYBlk);
            s_y_norm_blk.resize(kYBlk);
            s_y_err_blk.resize(kYBlk);
        }
        uint32_t* b_base = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_bpack_bf16.data()) + 63) &
                ~uintptr_t(63));
        uint32_t* q_base = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_qpack_bf16.data()) + 63) &
                ~uintptr_t(63));
        float* x_norms = s_x_norms.data();
        float* x_norm = s_x_norm.data();
        float* x_err = s_x_err.data();
        float* yn_blk = s_y_norms_blk.data();
        float* ynorm_blk = s_y_norm_blk.data();
        float* yerr_blk = s_y_err_blk.data();

        const size_t n_mrgroups = (nx + 11) / 12;
        const size_t groups_per_blk = (ny <= 4096)
                ? size_t(1)
                : std::clamp<size_t>(
                          n_mrgroups / std::max<size_t>(nt * 2, 1), 1, 4);
        const size_t kQBlk = groups_per_blk * 12;
        const size_t n_qblks = (nx + kQBlk - 1) / kQBlk;
        const size_t use_nt = std::min(nt, std::max(n_qblks, size_t(1)));
        const bool multi_ytile = (kYBlk < ny);

#pragma omp parallel num_threads(static_cast<int>(use_nt)) if (use_nt > 1)
        {
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < static_cast<int64_t>(nx); ++i) {
                float eq = 0.0f;
                const float n2 =
                        gemm_bf16_detail::convert_vec_f32_to_bf16_norm2_err(
                                x + static_cast<size_t>(i) * d,
                                d,
                                q_base + static_cast<size_t>(i) * k2,
                                eq);
                x_norms[i] = n2;
                x_norm[i] = std::sqrt(std::max(0.0f, n2));
                x_err[i] = eq;
            }
            if (multi_ytile) {
#pragma omp for schedule(static)
                for (int64_t i = 0; i < static_cast<int64_t>(nx); ++i) {
                    heap_heapify<C>(
                            k,
                            vals + static_cast<size_t>(i) * k,
                            ids + static_cast<size_t>(i) * k);
                }
            }

            static thread_local std::vector<uint32_t> tmp_rows;
            static thread_local std::vector<float> loc_d;
            static thread_local std::vector<int64_t> loc_i;
            if (tmp_rows.size() < 32 * k2) {
                tmp_rows.resize(32 * k2);
            }
            if (loc_d.size() < kQBlk * k) {
                loc_d.resize(kQBlk * k);
                loc_i.resize(kQBlk * k);
            }
            alignas(64) float out[12][32];

            for (size_t yb0 = 0; yb0 < ny; yb0 += kYBlk) {
                const size_t yb1 = std::min(ny, yb0 + kYBlk);
                const size_t blk_ny = yb1 - yb0;
                const size_t blk_panels = (blk_ny + 31) >> 5;

#pragma omp for schedule(static)
                for (int64_t p = 0; p < static_cast<int64_t>(blk_panels); ++p) {
                    const size_t local_j0 = static_cast<size_t>(p) * 32;
                    const size_t nr = std::min<size_t>(32, blk_ny - local_j0);
                    gemm_bf16_detail::pack_b_panel_bf16_32_err(
                            y + (yb0 + local_j0) * d,
                            d,
                            nr,
                            b_base + static_cast<size_t>(p) * k2 * 32,
                            yn_blk + local_j0,
                            ynorm_blk + local_j0,
                            yerr_blk + local_j0,
                            tmp_rows.data());
                }

#pragma omp for schedule(dynamic, 1)
                for (int64_t qb = 0; qb < static_cast<int64_t>(n_qblks); ++qb) {
                    const size_t q_start = static_cast<size_t>(qb) * kQBlk;
                    const size_t q_cnt = std::min(kQBlk, nx - q_start);
                    const bool use_deferred =
                            (!multi_ytile && k > 0 && k <= 256);
                    static thread_local std::vector<float> ub_d;
                    static thread_local std::vector<
                            std::vector<gemm_bf16_detail::LbCand>>
                            q_cands;
                    static thread_local std::vector<uint32_t> pass_ids;
                    if (use_deferred) {
                        if (ub_d.size() < q_cnt * k) {
                            ub_d.resize(q_cnt * k);
                        }
                        if (q_cands.size() < q_cnt) {
                            q_cands.resize(q_cnt);
                        }
                        const float inf_f =
                                std::numeric_limits<float>::infinity();
                        std::fill(ub_d.data(), ub_d.data() + q_cnt * k, inf_f);
                        for (size_t q = 0; q < q_cnt; ++q) {
                            q_cands[q].clear();
                        }
                    } else if (multi_ytile) {
                        std::memcpy(
                                loc_d.data(),
                                vals + q_start * k,
                                sizeof(float) * q_cnt * k);
                        std::memcpy(
                                loc_i.data(),
                                ids + q_start * k,
                                sizeof(int64_t) * q_cnt * k);
                    } else {
                        for (size_t q = 0; q < q_cnt; ++q) {
                            heap_heapify<C>(
                                    k,
                                    loc_d.data() + q * k,
                                    loc_i.data() + q * k);
                        }
                    }

                    for (size_t p = 0; p < blk_panels; ++p) {
                        const size_t local_j0 = p * 32;
                        const size_t j0 = yb0 + local_j0;
                        const size_t nr = std::min<size_t>(32, blk_ny - local_j0);
                        const uint32_t* b_panel = b_base + p * k2 * 32;
                        const float* yn_panel = yn_blk + local_j0;
                        const float* ynorm_panel = ynorm_blk + local_j0;
                        const float* yerr_panel = yerr_blk + local_j0;

                        for (size_t q_off = 0; q_off < q_cnt; q_off += 12) {
                            const size_t m_cnt =
                                    std::min<size_t>(12, q_cnt - q_off);
                            const uint32_t* qs[12];
                            for (size_t u = 0; u < m_cnt; ++u) {
                                qs[u] = q_base + (q_start + q_off + u) * k2;
                            }
                            for (size_t u = m_cnt; u < 12; ++u) {
                                qs[u] = qs[0];
                            }
                            gemm_bf16_detail::micro_mx32_bf16_avx512(
                                    m_cnt, qs, b_panel, k2, out);
                            if (use_deferred) {
                                for (size_t u = 0; u < m_cnt; ++u) {
                                    const size_t lq = q_off + u;
                                    const size_t qi = q_start + lq;
                                    gemm_bf16_detail::
                                            collect_panel_knn_bf16_cs_avx512(
                                                    yn_panel,
                                                    ynorm_panel,
                                                    yerr_panel,
                                                    out[u],
                                                    j0,
                                                    nr,
                                                    k,
                                                    x_norms[qi],
                                                    x_norm[qi],
                                                    x_err[qi],
                                                    eps_margin,
                                                    ub_d.data() + lq * k,
                                                    q_cands[lq]);
                                }
                            } else {
                                for (size_t u = 0; u < m_cnt; ++u) {
                                    const size_t lq = q_off + u;
                                    const size_t qi = q_start + lq;
                                    gemm_bf16_detail::
                                            filter_panel_knn_bf16_cs_avx512(
                                                    x + qi * d,
                                                    y,
                                                    yn_panel,
                                                    ynorm_panel,
                                                    yerr_panel,
                                                    out[u],
                                                    d,
                                                    j0,
                                                    nr,
                                                    k,
                                                    x_norms[qi],
                                                    x_norm[qi],
                                                    x_err[qi],
                                                    eps_margin,
                                                    loc_d.data() + lq * k,
                                                    loc_i.data() + lq * k);
                                }
                            }
                        }
                    }

                    if (use_deferred) {
                        for (size_t q = 0; q < q_cnt; ++q) {
                            rescore_deferred_knn_batch4<SL>(
                                    x + (q_start + q) * d,
                                    y,
                                    d,
                                    k,
                                    ub_d[q * k],
                                    q_cands[q],
                                    pass_ids,
                                    loc_d.data() + q * k,
                                    loc_i.data() + q * k);
                        }
                    } else if (yb1 == ny) {
                        for (size_t q = 0; q < q_cnt; ++q) {
                            heap_reorder<C>(
                                    k,
                                    loc_d.data() + q * k,
                                    loc_i.data() + q * k);
                        }
                    }
                    std::memcpy(
                            vals + q_start * k,
                            loc_d.data(),
                            sizeof(float) * q_cnt * k);
                    std::memcpy(
                            ids + q_start * k,
                            loc_i.data(),
                            sizeof(int64_t) * q_cnt * k);
                }
            }
        }
        return;
    }
#endif

    // Large-nx multi-threaded FP32 regime (L3-tiled kYBlk):
    const size_t kYBlk = (ny <= 4096)
            ? ny
            : std::max<size_t>(
                      kNR * 8,
                      ((1536ULL * 1024) / std::max<size_t>(d * 4, 1)) / kNR *
                              kNR);
    const size_t max_panels = (kYBlk + kNR - 1) / kNR;
    static thread_local std::vector<float> s_bpack;
    const size_t b_floats = max_panels * d * kNR + 16;
    if (s_bpack.size() < b_floats) {
        s_bpack.resize(b_floats);
    }
    float* b_base = reinterpret_cast<float*>(
            (reinterpret_cast<uintptr_t>(s_bpack.data()) + 63) & ~uintptr_t(63));

    static thread_local std::vector<float> s_fp32_x_norms;
    static thread_local std::vector<float> s_fp32_y_norms_blk;
    if (s_fp32_x_norms.size() < nx) {
        s_fp32_x_norms.resize(nx);
    }
    float* x_norms = s_fp32_x_norms.data();
    float* yn_blk_owned = nullptr;
    if (!y_norm2) {
        if (s_fp32_y_norms_blk.size() < kYBlk) {
            s_fp32_y_norms_blk.resize(kYBlk);
        }
        yn_blk_owned = s_fp32_y_norms_blk.data();
    }

    const size_t n_mrgroups = (nx + kMR - 1) / kMR;
    const size_t groups_per_blk =
            std::clamp<size_t>(n_mrgroups / std::max<size_t>(nt * 2, 1), 1, 4);
    const size_t kQBlk = groups_per_blk * kMR;
    const size_t n_qblks = (nx + kQBlk - 1) / kQBlk;
    const size_t use_nt = std::min(nt, std::max(n_qblks, size_t(1)));
    const bool multi_ytile = (kYBlk < ny);

#pragma omp parallel num_threads(static_cast<int>(use_nt)) if (use_nt > 1)
    {
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < static_cast<int64_t>(nx); ++i) {
            x_norms[i] = fvec_norm_L2sqr<SL>(x + static_cast<size_t>(i) * d, d);
        }
        if (multi_ytile) {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(nx); ++i) {
                heap_heapify<C>(
                        k,
                        vals + static_cast<size_t>(i) * k,
                        ids + static_cast<size_t>(i) * k);
            }
        }

        alignas(64) float out[kMR][kNR];
        static thread_local std::vector<float> loc_d;
        static thread_local std::vector<int64_t> loc_i;
        if (loc_d.size() < kQBlk * k) {
            loc_d.resize(kQBlk * k);
            loc_i.resize(kQBlk * k);
        }

        for (size_t yb0 = 0; yb0 < ny; yb0 += kYBlk) {
            const size_t yb1 = std::min(ny, yb0 + kYBlk);
            const size_t blk_ny = yb1 - yb0;
            const size_t blk_panels = (blk_ny + kNR - 1) / kNR;
            const float* yn_tile = y_norm2 ? (y_norm2 + yb0) : yn_blk_owned;

            if (yn_blk_owned) {
#pragma omp for schedule(static) nowait
                for (int64_t j = 0; j < static_cast<int64_t>(blk_ny); ++j) {
                    yn_blk_owned[j] = fvec_norm_L2sqr<SL>(
                            y + (yb0 + static_cast<size_t>(j)) * d, d);
                }
            }
#pragma omp for schedule(static)
            for (int64_t p = 0; p < static_cast<int64_t>(blk_panels); ++p) {
                const size_t local_j0 = static_cast<size_t>(p) * kNR;
                const size_t nr = std::min<size_t>(kNR, blk_ny - local_j0);
                pack_b_panel<kNR>(
                        y + (yb0 + local_j0) * d,
                        d,
                        nr,
                        0,
                        d,
                        b_base + static_cast<size_t>(p) * d * kNR);
            }

#pragma omp for schedule(dynamic, 1)
            for (int64_t qb = 0; qb < static_cast<int64_t>(n_qblks); ++qb) {
                const size_t q_start = static_cast<size_t>(qb) * kQBlk;
                const size_t q_cnt = std::min(kQBlk, nx - q_start);
                const bool use_deferred = (!multi_ytile && k > 0 && k <= 256);
                static thread_local std::vector<float> ub_d;
                static thread_local std::vector<
                        std::vector<gemm_bf16_detail::LbCand>>
                        q_cands;
                static thread_local std::vector<uint32_t> pass_ids;
                if (use_deferred) {
                    if (ub_d.size() < q_cnt * k) {
                        ub_d.resize(q_cnt * k);
                    }
                    if (q_cands.size() < q_cnt) {
                        q_cands.resize(q_cnt);
                    }
                    const float inf_f =
                            std::numeric_limits<float>::infinity();
                    std::fill(ub_d.data(), ub_d.data() + q_cnt * k, inf_f);
                    for (size_t q = 0; q < q_cnt; ++q) {
                        q_cands[q].clear();
                    }
                } else if (multi_ytile) {
                    std::memcpy(
                            loc_d.data(),
                            vals + q_start * k,
                            sizeof(float) * q_cnt * k);
                    std::memcpy(
                            loc_i.data(),
                            ids + q_start * k,
                            sizeof(int64_t) * q_cnt * k);
                } else {
                    for (size_t q = 0; q < q_cnt; ++q) {
                        heap_heapify<C>(
                                k,
                                loc_d.data() + q * k,
                                loc_i.data() + q * k);
                    }
                }

                for (size_t p = 0; p < blk_panels; ++p) {
                    const size_t local_j0 = p * kNR;
                    const size_t j0 = yb0 + local_j0;
                    const size_t nr = std::min<size_t>(kNR, blk_ny - local_j0);
                    const float* b_panel = b_base + p * d * kNR;
                    const float* yn_panel = yn_tile + local_j0;

                    for (size_t q_off = 0; q_off < q_cnt; q_off += kMR) {
                        const size_t m_cnt = std::min(kMR, q_cnt - q_off);
                        const float* qs[kMR];
                        for (size_t u = 0; u < m_cnt; ++u) {
                            qs[u] = x + (q_start + q_off + u) * d;
                        }
                        for (size_t u = m_cnt; u < kMR; ++u) {
                            qs[u] = qs[0];
                        }
                        run_micro_kernel<SL>(qs, b_panel, 0, d, out, false);
                        if (use_deferred) {
                            for (size_t u = 0; u < m_cnt; ++u) {
                                const size_t lq = q_off + u;
                                run_collect_knn_fp32<SL>(
                                        yn_panel,
                                        out[u],
                                        j0,
                                        nr,
                                        k,
                                        x_norms[q_start + lq],
                                        eps_margin,
                                        ub_d.data() + lq * k,
                                        q_cands[lq]);
                            }
                        } else {
                            for (size_t u = 0; u < m_cnt; ++u) {
                                const size_t lq = q_off + u;
                                run_filter_knn<SL>(
                                        qs[u],
                                        y,
                                        yn_panel,
                                        out[u],
                                        d,
                                        j0,
                                        nr,
                                        k,
                                        x_norms[q_start + lq],
                                        eps_margin,
                                        loc_d.data() + lq * k,
                                        loc_i.data() + lq * k);
                            }
                        }
                    }
                }

                if (use_deferred) {
                    for (size_t q = 0; q < q_cnt; ++q) {
                        rescore_deferred_knn_batch4<SL>(
                                x + (q_start + q) * d,
                                y,
                                d,
                                k,
                                ub_d[q * k],
                                q_cands[q],
                                pass_ids,
                                loc_d.data() + q * k,
                                loc_i.data() + q * k);
                    }
                } else if (yb1 == ny) {
                    for (size_t q = 0; q < q_cnt; ++q) {
                        rescore_topk_exact<SL>(
                                x + (q_start + q) * d,
                                y,
                                d,
                                k,
                                loc_d.data() + q * k,
                                loc_i.data() + q * k,
                                true);
                    }
                }
                std::memcpy(
                        vals + q_start * k,
                        loc_d.data(),
                        sizeof(float) * q_cnt * k);
                std::memcpy(
                        ids + q_start * k,
                        loc_i.data(),
                        sizeof(int64_t) * q_cnt * k);
            }
        }
    }
}

template <SIMDLevel SL>
size_t ivf_flat_scan_packed_l2_core(
        size_t nq,
        const float* const* queries,
        size_t list_size,
        const float* y,
        const idx_t* ids,
        size_t d,
        InvertedListScanner::MultiQueryHits* hits) {
    if (nq == 0 || list_size == 0) {
        return 0;
    }

    const float eps_margin =
            std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
    if (x86_isa_caps::has_avx512_bf16() && d >= 32) {
        const size_t k2 = (d + 1) >> 1;

        static thread_local std::vector<float> s_ynorms_bf;
        static thread_local std::vector<float> s_ynorm_panel_bf;
        static thread_local std::vector<float> s_yerr_panel_bf;
        static thread_local std::vector<uint32_t> s_bpack_bf;
        static thread_local std::vector<uint32_t> s_tmp_bf;
        static thread_local std::vector<uint32_t> s_qpack_bf;
        static thread_local std::vector<float> s_qnorms_bf;
        static thread_local std::vector<float> s_qnorm_bf;
        static thread_local std::vector<float> s_qerr_bf;
        static thread_local std::vector<float> s_lthr_bf;
        static thread_local std::vector<uint8_t> s_hbuilt_bf;
        static thread_local std::vector<float> s_ub_d_bf;
        static thread_local std::vector<uint8_t> s_use_ub_bf;
        static thread_local std::vector<
                std::vector<gemm_bf16_detail::LbCand>>
                s_q_cands_bf;
        static thread_local std::vector<uint32_t> s_pass_ids_bf;

        if (s_ynorms_bf.size() < list_size) {
            s_ynorms_bf.resize(list_size);
        }
        if (s_ynorm_panel_bf.size() < 32) {
            s_ynorm_panel_bf.resize(32);
            s_yerr_panel_bf.resize(32);
        }
        if (s_qnorms_bf.size() < nq) {
            s_qnorms_bf.resize(nq);
            s_qnorm_bf.resize(nq);
            s_qerr_bf.resize(nq);
            s_lthr_bf.resize(nq);
            s_hbuilt_bf.resize(nq);
            s_use_ub_bf.resize(nq);
        }
        if (s_q_cands_bf.size() < nq) {
            s_q_cands_bf.resize(nq);
        }
        if (s_qpack_bf.size() < nq * k2 + 16) {
            s_qpack_bf.resize(nq * k2 + 16);
        }
        if (s_bpack_bf.size() < k2 * 32 + 16) {
            s_bpack_bf.resize(k2 * 32 + 16);
        }
        if (s_tmp_bf.size() < 32 * k2) {
            s_tmp_bf.resize(32 * k2);
        }

        uint32_t* q_base = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_qpack_bf.data()) + 63) &
                ~uintptr_t(63));
        uint32_t* b_panel = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_bpack_bf.data()) + 63) &
                ~uintptr_t(63));

        size_t max_ub_k = 0;
        bool any_fallback = false;
        for (size_t q = 0; q < nq; ++q) {
            float eq = 0.0f;
            const float n2 =
                    gemm_bf16_detail::convert_vec_f32_to_bf16_norm2_err(
                            queries[q], d, q_base + q * k2, eq);
            s_qnorms_bf[q] = n2;
            s_qnorm_bf[q] = std::sqrt(std::max(0.0f, n2));
            s_qerr_bf[q] = eq;
            s_lthr_bf[q] = hits[q].threshold;
            s_hbuilt_bf[q] = 0;
            const bool is_inf_k =
                    std::isinf(hits[q].threshold) && hits[q].k > 0;
            if (is_inf_k && hits[q].k <= 256) {
                s_use_ub_bf[q] = 1;
                max_ub_k = std::max(max_ub_k, hits[q].k);
            } else if (is_inf_k) {
                s_use_ub_bf[q] = 0;
                any_fallback = true;
            } else {
                s_use_ub_bf[q] = 0;
            }
            s_q_cands_bf[q].clear();
        }
        const bool use_deferred_ivf = !any_fallback;
        if (use_deferred_ivf && max_ub_k > 0) {
            const size_t need = nq * max_ub_k;
            if (s_ub_d_bf.size() < need) {
                s_ub_d_bf.resize(need);
            }
            const float inf_f = std::numeric_limits<float>::infinity();
            for (size_t q = 0; q < nq; ++q) {
                if (s_use_ub_bf[q]) {
                    std::fill(
                            s_ub_d_bf.data() + q * max_ub_k,
                            s_ub_d_bf.data() + q * max_ub_k + hits[q].k,
                            inf_f);
                }
            }
        }

        const size_t npanels = (list_size + 31) >> 5;
        alignas(64) float out[12][32];

        for (size_t p = 0; p < npanels; ++p) {
            const size_t j0 = p * 32;
            const size_t nr = std::min<size_t>(32, list_size - j0);
            float* yn_panel = s_ynorms_bf.data() + j0;
            gemm_bf16_detail::pack_b_panel_bf16_32_err(
                    y + j0 * d,
                    d,
                    nr,
                    b_panel,
                    yn_panel,
                    s_ynorm_panel_bf.data(),
                    s_yerr_panel_bf.data(),
                    s_tmp_bf.data());

            for (size_t qi = 0; qi < nq; qi += 12) {
                const size_t m_cnt = std::min<size_t>(12, nq - qi);
                const uint32_t* qs[12];
                for (size_t u = 0; u < m_cnt; ++u) {
                    qs[u] = q_base + (qi + u) * k2;
                }
                for (size_t u = m_cnt; u < 12; ++u) {
                    qs[u] = qs[0];
                }
                gemm_bf16_detail::micro_mx32_bf16_avx512(
                        m_cnt, qs, b_panel, k2, out);
                if (use_deferred_ivf) {
                    for (size_t u = 0; u < m_cnt; ++u) {
                        const size_t q = qi + u;
                        float* ub_ptr = s_use_ub_bf[q]
                                ? (s_ub_d_bf.data() + q * max_ub_k)
                                : nullptr;
                        collect_panel_ivf_bf16_cs_avx512(
                                yn_panel,
                                s_ynorm_panel_bf.data(),
                                s_yerr_panel_bf.data(),
                                out[u],
                                j0,
                                nr,
                                hits[q].k,
                                s_qnorms_bf[q],
                                s_qnorm_bf[q],
                                s_qerr_bf[q],
                                eps_margin,
                                ub_ptr,
                                s_lthr_bf[q],
                                s_q_cands_bf[q]);
                    }
                } else {
                    for (size_t u = 0; u < m_cnt; ++u) {
                        const size_t q = qi + u;
                        bool hb = (s_hbuilt_bf[q] != 0);
                        filter_panel_ivf_bf16_cs_avx512(
                                queries[q],
                                y,
                                ids,
                                yn_panel,
                                s_ynorm_panel_bf.data(),
                                s_yerr_panel_bf.data(),
                                out[u],
                                d,
                                j0,
                                nr,
                                s_qnorms_bf[q],
                                s_qnorm_bf[q],
                                s_qerr_bf[q],
                                eps_margin,
                                hits[q],
                                hb,
                                s_lthr_bf[q]);
                        s_hbuilt_bf[q] = hb ? 1 : 0;
                    }
                }
            }
        }
        if (use_deferred_ivf) {
            for (size_t q = 0; q < nq; ++q) {
                rescore_deferred_ivf_batch4<SL>(
                        queries[q],
                        y,
                        ids,
                        d,
                        s_lthr_bf[q],
                        s_q_cands_bf[q],
                        s_pass_ids_bf,
                        hits[q]);
            }
        }
        return nq * list_size;
    }
#endif

    static thread_local std::vector<float> s_ynorms;
    static thread_local std::vector<float> s_bpack;
    static thread_local std::vector<float> s_qnorms;
    static thread_local std::vector<float> s_lthr;
    static thread_local std::vector<uint8_t> s_hbuilt;
    static thread_local std::vector<float> s_ub_d_fp;
    static thread_local std::vector<uint8_t> s_use_ub_fp;
    static thread_local std::vector<std::vector<gemm_bf16_detail::LbCand>>
            s_q_cands_fp;
    static thread_local std::vector<uint32_t> s_pass_ids_fp;

    if (s_ynorms.size() < list_size) {
        s_ynorms.resize(list_size);
    }
    if (s_qnorms.size() < nq) {
        s_qnorms.resize(nq);
        s_lthr.resize(nq);
        s_hbuilt.resize(nq);
        s_use_ub_fp.resize(nq);
    }
    if (s_q_cands_fp.size() < nq) {
        s_q_cands_fp.resize(nq);
    }

    size_t max_ub_k = 0;
    bool any_fallback = false;
    for (size_t q = 0; q < nq; ++q) {
        s_qnorms[q] = fvec_norm_L2sqr<SL>(queries[q], d);
        s_lthr[q] = hits[q].threshold;
        s_hbuilt[q] = 0;
        const bool is_inf_k = std::isinf(hits[q].threshold) && hits[q].k > 0;
        if (is_inf_k && hits[q].k <= 256) {
            s_use_ub_fp[q] = 1;
            max_ub_k = std::max(max_ub_k, hits[q].k);
        } else if (is_inf_k) {
            s_use_ub_fp[q] = 0;
            any_fallback = true;
        } else {
            s_use_ub_fp[q] = 0;
        }
        s_q_cands_fp[q].clear();
    }
    const bool use_deferred_ivf = !any_fallback;
    if (use_deferred_ivf && max_ub_k > 0) {
        const size_t need = nq * max_ub_k;
        if (s_ub_d_fp.size() < need) {
            s_ub_d_fp.resize(need);
        }
        const float inf_f = std::numeric_limits<float>::infinity();
        for (size_t q = 0; q < nq; ++q) {
            if (s_use_ub_fp[q]) {
                std::fill(
                        s_ub_d_fp.data() + q * max_ub_k,
                        s_ub_d_fp.data() + q * max_ub_k + hits[q].k,
                        inf_f);
            }
        }
    }

    const size_t npanels = (list_size + kNR - 1) / kNR;
    const size_t b_floats = d * kNR + 16;
    if (s_bpack.size() < b_floats) {
        s_bpack.resize(b_floats);
    }
    float* b_panel = reinterpret_cast<float*>(
            (reinterpret_cast<uintptr_t>(s_bpack.data()) + 63) & ~uintptr_t(63));

    alignas(64) float out[kMR][kNR];

    // Panel-outer loop: pack one panel of kNR vectors (36-48 KB) into L1/L2,
    // compute its norms, and immediately evaluate all nq queries against it!
    for (size_t p = 0; p < npanels; ++p) {
        const size_t j0 = p * kNR;
        const size_t nr = std::min<size_t>(kNR, list_size - j0);
        float* yn_panel = s_ynorms.data() + j0;
        for (size_t r = 0; r < nr; ++r) {
            yn_panel[r] = fvec_norm_L2sqr<SL>(y + (j0 + r) * d, d);
        }
        pack_b_panel<kNR>(y + j0 * d, d, nr, 0, d, b_panel);

        for (size_t qi = 0; qi < nq; qi += kMR) {
            const size_t m_cnt = std::min(kMR, nq - qi);
            const float* qs[kMR];
            for (size_t u = 0; u < m_cnt; ++u) {
                qs[u] = queries[qi + u];
            }
            for (size_t u = m_cnt; u < kMR; ++u) {
                qs[u] = qs[0];
            }
            run_micro_kernel<SL>(qs, b_panel, 0, d, out, false);
            if (use_deferred_ivf) {
                for (size_t u = 0; u < m_cnt; ++u) {
                    const size_t q = qi + u;
                    float* ub_ptr = s_use_ub_fp[q]
                            ? (s_ub_d_fp.data() + q * max_ub_k)
                            : nullptr;
                    run_collect_ivf_fp32<SL>(
                            yn_panel,
                            out[u],
                            j0,
                            nr,
                            hits[q].k,
                            s_qnorms[q],
                            eps_margin,
                            ub_ptr,
                            s_lthr[q],
                            s_q_cands_fp[q]);
                }
            } else {
                for (size_t u = 0; u < m_cnt; ++u) {
                    const size_t q = qi + u;
                    bool hb = (s_hbuilt[q] != 0);
                    run_filter_ivf<SL>(
                            qs[u],
                            y,
                            ids,
                            yn_panel,
                            out[u],
                            d,
                            j0,
                            nr,
                            s_qnorms[q],
                            eps_margin,
                            hits[q],
                            hb,
                            s_lthr[q]);
                    s_hbuilt[q] = hb ? 1 : 0;
                }
            }
        }
    }
    if (use_deferred_ivf) {
        for (size_t q = 0; q < nq; ++q) {
            rescore_deferred_ivf_batch4<SL>(
                    queries[q],
                    y,
                    ids,
                    d,
                    s_lthr[q],
                    s_q_cands_fp[q],
                    s_pass_ids_fp,
                    hits[q]);
        }
    }

    return nq * list_size;
}

template <SIMDLevel SL>
void knn_inner_product_packed_core(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids) {
    using C = CMin<float, int64_t>;
    const float eps_margin =
            std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);

    const bool in_omp = (omp_in_parallel() != 0);
    const size_t nt = in_omp
            ? size_t(1)
            : static_cast<size_t>(std::max(1, omp_get_max_threads()));

    // Single-query fast path (nx == 1): DB-parallel exact FP32 batch-4 IP.
    if (nx == 1) {
        const size_t n_tiles = std::min<size_t>(
                std::min<size_t>(nt, size_t(32)),
                std::max<size_t>(1, ny / size_t(1024)));
        const size_t tile_stride = std::max<size_t>(k, size_t(16));
        std::vector<float> t_dis;
        std::vector<int64_t> t_ids;
        if (n_tiles > 1) {
            t_dis.resize(n_tiles * tile_stride);
            t_ids.resize(n_tiles * tile_stride);
        }
#pragma omp parallel num_threads(static_cast<int>(n_tiles)) if (n_tiles > 1)
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            const size_t j_begin = tid * ny / n_tiles;
            const size_t j_end = (tid + 1) * ny / n_tiles;
            float* hd = (n_tiles == 1) ? vals : (t_dis.data() + tid * tile_stride);
            int64_t* hi = (n_tiles == 1) ? ids : (t_ids.data() + tid * tile_stride);
            heap_heapify<C>(k, hd, hi);
            float tq = hd[0];
            size_t j = j_begin;
            for (; j + 4 <= j_end; j += 4) {
                float d0, d1, d2, d3;
                fvec_inner_product_batch_4<SL>(
                        x,
                        y + (j + 0) * d,
                        y + (j + 1) * d,
                        y + (j + 2) * d,
                        y + (j + 3) * d,
                        d,
                        d0,
                        d1,
                        d2,
                        d3);
                if (d0 > tq) {
                    minheap_replace_top(k, hd, hi, d0, int64_t(j + 0));
                    tq = hd[0];
                }
                if (d1 > tq) {
                    minheap_replace_top(k, hd, hi, d1, int64_t(j + 1));
                    tq = hd[0];
                }
                if (d2 > tq) {
                    minheap_replace_top(k, hd, hi, d2, int64_t(j + 2));
                    tq = hd[0];
                }
                if (d3 > tq) {
                    minheap_replace_top(k, hd, hi, d3, int64_t(j + 3));
                    tq = hd[0];
                }
            }
            for (; j < j_end; ++j) {
                float dj = fvec_inner_product<SL>(x, y + j * d, d);
                if (dj > tq) {
                    minheap_replace_top(k, hd, hi, dj, int64_t(j));
                    tq = hd[0];
                }
            }
            if (n_tiles == 1) {
                heap_reorder<C>(k, hd, hi);
            }
        }
        if (n_tiles > 1) {
            heap_heapify<C>(k, vals, ids);
            for (size_t t = 0; t < n_tiles; ++t) {
                const float* td = t_dis.data() + t * tile_stride;
                const int64_t* ti = t_ids.data() + t * tile_stride;
                for (size_t r = 0; r < k; ++r) {
                    if (ti[r] >= 0 && td[r] > vals[0]) {
                        minheap_replace_top(k, vals, ids, td[r], ti[r]);
                    }
                }
            }
            heap_reorder<C>(k, vals, ids);
        }
        return;
    }

    // Single-threaded large-nx fast path: tiled BLAS sgemm + SIMD minheap.
    if (nt == 1 && nx >= 64 && ny >= 64) {
        static thread_local std::vector<float> s_ip;
        const size_t bx = std::min<size_t>(nx, 256);
        const size_t by = std::min<size_t>(ny, 4096);
        if (s_ip.size() < bx * by + 16) {
            s_ip.resize(bx * by + 16);
        }
        float* ip_buf = reinterpret_cast<float*>(
                (reinterpret_cast<uintptr_t>(s_ip.data()) + 63) &
                ~uintptr_t(63));
        for (size_t i0 = 0; i0 < nx; i0 += bx) {
            const size_t cur_nx = std::min(bx, nx - i0);
            for (size_t ii = 0; ii < cur_nx; ++ii) {
                heap_heapify<C>(k, vals + (i0 + ii) * k, ids + (i0 + ii) * k);
            }
            for (size_t j0 = 0; j0 < ny; j0 += by) {
                const size_t cur_ny = std::min(by, ny - j0);
                FINTEGER m = static_cast<FINTEGER>(cur_ny);
                FINTEGER n = static_cast<FINTEGER>(cur_nx);
                FINTEGER kk = static_cast<FINTEGER>(d);
                float alpha = 1.0f;
                float beta = 0.0f;
                sgemm_("T",
                       "N",
                       &m,
                       &n,
                       &kk,
                       &alpha,
                       y + j0 * d,
                       &kk,
                       x + i0 * d,
                       &kk,
                       &beta,
                       ip_buf,
                       &m);
                for (size_t ii = 0; ii < cur_nx; ++ii) {
                    const size_t qi = i0 + ii;
                    float* hd = vals + qi * k;
                    int64_t* hi = ids + qi * k;
                    const float* ip_row = ip_buf + ii * cur_ny;
                    float tq = hd[0];
                    size_t j = 0;
#if defined(__AVX512F__)
                    __m512 vtq = _mm512_set1_ps(tq);
                    for (; j + 16 <= cur_ny; j += 16) {
                        uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(
                                _mm512_loadu_ps(ip_row + j), vtq, _CMP_GT_OQ));
                        while (mask) {
                            int b = __builtin_ctz(mask);
                            mask &= mask - 1;
                            const size_t jj = j + static_cast<size_t>(b);
                            if (ip_row[jj] > tq) {
                                minheap_replace_top(
                                        k, hd, hi, ip_row[jj], int64_t(j0 + jj));
                                tq = hd[0];
                                vtq = _mm512_set1_ps(tq);
                            }
                        }
                    }
#elif defined(__AVX2__)
                    __m256 vtq = _mm256_set1_ps(tq);
                    for (; j + 8 <= cur_ny; j += 8) {
                        int mask = _mm256_movemask_ps(_mm256_cmp_ps(
                                _mm256_loadu_ps(ip_row + j), vtq, _CMP_GT_OQ));
                        while (mask) {
                            int b = __builtin_ctz(mask);
                            mask &= mask - 1;
                            const size_t jj = j + static_cast<size_t>(b);
                            if (ip_row[jj] > tq) {
                                minheap_replace_top(
                                        k, hd, hi, ip_row[jj], int64_t(j0 + jj));
                                tq = hd[0];
                                vtq = _mm256_set1_ps(tq);
                            }
                        }
                    }
#endif
                    for (; j < cur_ny; ++j) {
                        if (ip_row[j] > tq) {
                            minheap_replace_top(
                                    k, hd, hi, ip_row[j], int64_t(j0 + j));
                            tq = hd[0];
                        }
                    }
                }
            }
            for (size_t ii = 0; ii < cur_nx; ++ii) {
                heap_reorder<C>(k, vals + (i0 + ii) * k, ids + (i0 + ii) * k);
            }
        }
        return;
    }

    // Small-nx regime (nx = 2..24, arbitrary ny): zero-pack direct-stream.
    if (nx <= 24) {
        constexpr size_t kMaxStackTiles = 8;
        constexpr size_t kMaxStackK = 64;
        const size_t min_per_thr = 1024;
        const size_t max_tiles = (ny <= 4096) ? kMaxStackTiles : size_t(32);
        const size_t n_tiles = std::min<size_t>(
                std::min<size_t>(nt, max_tiles),
                std::max<size_t>(1, ny / min_per_thr));
        const size_t tile_stride = std::max<size_t>(k, 16);

        alignas(64) float stack_dis[kMaxStackTiles * 24 * kMaxStackK];
        alignas(64) int64_t stack_ids[kMaxStackTiles * 24 * kMaxStackK];
        std::vector<float> heap_dis;
        std::vector<int64_t> heap_ids;
        float* tile_dis_ptr = stack_dis;
        int64_t* tile_ids_ptr = stack_ids;
        if (n_tiles > 1 &&
            (n_tiles > kMaxStackTiles || tile_stride > kMaxStackK)) {
            heap_dis.resize(n_tiles * nx * tile_stride);
            heap_ids.resize(n_tiles * nx * tile_stride);
            tile_dis_ptr = heap_dis.data();
            tile_ids_ptr = heap_ids.data();
        }

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        if (x86_isa_caps::has_avx512_bf16() && d >= 32) {
            const size_t k2 = (d + 1) >> 1;
            const size_t k2_pad = (k2 + 15) & ~size_t(15);
            const float bf16_ip_margin = 0.0082f + eps_margin;
            alignas(64) float x_norms[24];
            static thread_local std::vector<uint32_t> s_qbf16;
            if (s_qbf16.size() < 24 * k2_pad + 16) {
                s_qbf16.resize(24 * k2_pad + 16);
            }
            uint32_t* q_bf16 = reinterpret_cast<uint32_t*>(
                    (reinterpret_cast<uintptr_t>(s_qbf16.data()) + 63) &
                    ~uintptr_t(63));
            for (size_t i = 0; i < nx; ++i) {
                uint32_t* dst = q_bf16 + i * k2_pad;
                x_norms[i] = std::sqrt(
                        gemm_bf16_detail::convert_vec_f32_to_bf16_norm2(
                                x + i * d, d, dst));
                if (k2 < k2_pad) {
                    std::memset(dst + k2, 0, (k2_pad - k2) * sizeof(uint32_t));
                }
            }

#pragma omp parallel num_threads(static_cast<int>(n_tiles)) if (n_tiles > 1)
            {
                const size_t tid = static_cast<size_t>(omp_get_thread_num());
                const size_t j_begin = tid * ny / n_tiles;
                const size_t j_end = (tid + 1) * ny / n_tiles;

                float* my_dis = (n_tiles == 1)
                        ? vals
                        : (tile_dis_ptr + tid * nx * tile_stride);
                int64_t* my_ids = (n_tiles == 1)
                        ? ids
                        : (tile_ids_ptr + tid * nx * tile_stride);
                const size_t my_stride = (n_tiles == 1) ? k : tile_stride;

                for (size_t i = 0; i < nx; ++i) {
                    heap_heapify<C>(
                            k, my_dis + i * my_stride, my_ids + i * my_stride);
                }

                constexpr size_t kBlk = 48;
                alignas(64) float yn_buf[kBlk];
                alignas(64) float ip_buf[24][kBlk];

                for (size_t j0 = j_begin; j0 < j_end; j0 += kBlk) {
                    const size_t nr = std::min<size_t>(kBlk, j_end - j0);
                    size_t b = 0;
                    for (; b + 3 <= nr; b += 3) {
                        const float* y0 = y + (j0 + b + 0) * d;
                        const float* y1 = y + (j0 + b + 1) * d;
                        const float* y2 = y + (j0 + b + 2) * d;
                        for (size_t q0 = 0; q0 < nx; q0 += 8) {
                            const size_t qcnt = std::min<size_t>(8, nx - q0);
                            const uint32_t* qs[8];
                            for (size_t u = 0; u < qcnt; ++u) {
                                qs[u] = q_bf16 + (q0 + u) * k2_pad;
                            }
                            for (size_t u = qcnt; u < 8; ++u) {
                                qs[u] = qs[0];
                            }
                            float ip3[8][3];
                            gemm_bf16_detail::direct_8x3_bf16_avx512(
                                    qs,
                                    y0,
                                    y1,
                                    y2,
                                    d,
                                    (q0 == 0),
                                    yn_buf + b,
                                    ip3);
                            for (size_t u = 0; u < qcnt; ++u) {
                                ip_buf[q0 + u][b + 0] = ip3[u][0];
                                ip_buf[q0 + u][b + 1] = ip3[u][1];
                                ip_buf[q0 + u][b + 2] = ip3[u][2];
                            }
                        }
                    }
                    // Convert squared norms to norms via SIMD sqrt
                    for (size_t c = 0; c < b; c += 16) {
                        if (c + 16 <= b) {
                            _mm512_store_ps(
                                    yn_buf + c,
                                    _mm512_sqrt_ps(_mm512_load_ps(yn_buf + c)));
                        } else {
                            for (size_t cc = c; cc < b; ++cc) {
                                yn_buf[cc] = std::sqrt(yn_buf[cc]);
                            }
                        }
                    }
                    if (b < nr) {
                        for (size_t r = b; r < nr; ++r) {
                            const float* yr = y + (j0 + r) * d;
                            for (size_t i = 0; i < nx; ++i) {
                                const float exact = fvec_inner_product<SL>(
                                        x + i * d, yr, d);
                                float* hd = my_dis + i * my_stride;
                                int64_t* hi = my_ids + i * my_stride;
                                if (exact > hd[0]) {
                                    minheap_replace_top(
                                            k, hd, hi, exact, int64_t(j0 + r));
                                }
                            }
                        }
                    }
                    if (b > 0) {
                        for (size_t i = 0; i < nx; ++i) {
                            gemm_bf16_detail::filter_panel_knn_ip_bf16_avx512(
                                    x + i * d,
                                    y,
                                    yn_buf,
                                    ip_buf[i],
                                    d,
                                    j0,
                                    b,
                                    k,
                                    x_norms[i],
                                    bf16_ip_margin,
                                    my_dis + i * my_stride,
                                    my_ids + i * my_stride);
                        }
                    }
                }
                if (n_tiles == 1) {
                    for (size_t i = 0; i < nx; ++i) {
                        heap_reorder<C>(k, vals + i * k, ids + i * k);
                    }
                }
            }

            if (n_tiles > 1) {
                for (size_t i = 0; i < nx; ++i) {
                    float* out_d = vals + i * k;
                    int64_t* out_i = ids + i * k;
                    heap_heapify<C>(k, out_d, out_i);
                    for (size_t t = 0; t < n_tiles; ++t) {
                        const float* td =
                                tile_dis_ptr + (t * nx + i) * tile_stride;
                        const int64_t* ti =
                                tile_ids_ptr + (t * nx + i) * tile_stride;
                        for (size_t r = 0; r < k; ++r) {
                            if (ti[r] >= 0 && td[r] > out_d[0]) {
                                minheap_replace_top(
                                        k, out_d, out_i, td[r], ti[r]);
                            }
                        }
                    }
                    heap_reorder<C>(k, out_d, out_i);
                }
            }
            return;
        }
#endif

#pragma omp parallel num_threads(static_cast<int>(n_tiles)) if (n_tiles > 1)
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            const size_t j_begin = tid * ny / n_tiles;
            const size_t j_end = (tid + 1) * ny / n_tiles;

            float* my_dis = (n_tiles == 1)
                    ? vals
                    : (tile_dis_ptr + tid * nx * tile_stride);
            int64_t* my_ids = (n_tiles == 1)
                    ? ids
                    : (tile_ids_ptr + tid * nx * tile_stride);
            const size_t my_stride = (n_tiles == 1) ? k : tile_stride;

            for (size_t i = 0; i < nx; ++i) {
                heap_heapify<C>(
                        k, my_dis + i * my_stride, my_ids + i * my_stride);
            }

#if defined(__AVX2__) && !defined(__AVX512F__)
            constexpr size_t kBlk = 24;
            alignas(64) float ip_buf[24][kBlk];
            float dummy_yn[3];

            for (size_t j0 = j_begin; j0 < j_end; j0 += kBlk) {
                const size_t nr = std::min<size_t>(kBlk, j_end - j0);
                size_t b = 0;
                for (; b + 3 <= nr; b += 3) {
                    const float* y0 = y + (j0 + b + 0) * d;
                    const float* y1 = y + (j0 + b + 1) * d;
                    const float* y2 = y + (j0 + b + 2) * d;
                    for (size_t q0 = 0; q0 < nx; q0 += 4) {
                        const size_t qcnt = std::min<size_t>(4, nx - q0);
                        const float* qs[4];
                        for (size_t u = 0; u < qcnt; ++u) {
                            qs[u] = x + (q0 + u) * d;
                        }
                        for (size_t u = qcnt; u < 4; ++u) {
                            qs[u] = qs[0];
                        }
                        float ip3[4][3];
                        direct_4x3_avx2(
                                qs[0],
                                qs[1],
                                qs[2],
                                qs[3],
                                y0,
                                y1,
                                y2,
                                d,
                                false,
                                dummy_yn,
                                ip3);
                        for (size_t u = 0; u < qcnt; ++u) {
                            ip_buf[q0 + u][b + 0] = ip3[u][0];
                            ip_buf[q0 + u][b + 1] = ip3[u][1];
                            ip_buf[q0 + u][b + 2] = ip3[u][2];
                        }
                    }
                }
                if (b < nr) {
                    for (size_t r = b; r < nr; ++r) {
                        const float* yr = y + (j0 + r) * d;
                        for (size_t i = 0; i < nx; ++i) {
                            const float exact =
                                    fvec_inner_product<SL>(x + i * d, yr, d);
                            float* hd = my_dis + i * my_stride;
                            int64_t* hi = my_ids + i * my_stride;
                            if (exact > hd[0]) {
                                minheap_replace_top(
                                        k, hd, hi, exact, int64_t(j0 + r));
                            }
                        }
                    }
                }
                if (b > 0) {
                    for (size_t i = 0; i < nx; ++i) {
                        run_filter_knn_ip<SL>(
                                ip_buf[i],
                                j0,
                                b,
                                k,
                                my_dis + i * my_stride,
                                my_ids + i * my_stride);
                    }
                }
            }
#else
            constexpr size_t kKc = 128;
            alignas(64) float b_tile[kKc * kNR];
            alignas(64) float out_all[24][kNR];

            for (size_t j0 = j_begin; j0 < j_end; j0 += kNR) {
                const size_t nr = std::min<size_t>(kNR, j_end - j0);
                for (size_t k0 = 0; k0 < d; k0 += kKc) {
                    const size_t kc = std::min(kKc, d - k0);
                    pack_b_panel<kNR>(y + j0 * d, d, nr, k0, kc, b_tile);
                    const bool accum = (k0 > 0);
                    for (size_t q0 = 0; q0 < nx; q0 += kMR) {
                        const size_t qcnt = std::min(kMR, nx - q0);
                        const float* qs[kMR];
                        for (size_t u = 0; u < qcnt; ++u) {
                            qs[u] = x + (q0 + u) * d;
                        }
                        for (size_t u = qcnt; u < kMR; ++u) {
                            qs[u] = qs[0];
                        }
                        alignas(64) float out_blk[kMR][kNR];
                        if (accum) {
                            for (size_t u = 0; u < qcnt; ++u) {
                                std::memcpy(
                                        out_blk[u],
                                        out_all[q0 + u],
                                        sizeof(float) * kNR);
                            }
                        }
                        run_micro_kernel<SL>(qs, b_tile, k0, kc, out_blk, accum);
                        for (size_t u = 0; u < qcnt; ++u) {
                            std::memcpy(
                                    out_all[q0 + u],
                                    out_blk[u],
                                    sizeof(float) * kNR);
                        }
                    }
                }
                for (size_t i = 0; i < nx; ++i) {
                    run_filter_knn_ip<SL>(
                            out_all[i],
                            j0,
                            nr,
                            k,
                            my_dis + i * my_stride,
                            my_ids + i * my_stride);
                }
            }
#endif
            if (n_tiles == 1) {
                for (size_t i = 0; i < nx; ++i) {
                    heap_reorder<C>(k, vals + i * k, ids + i * k);
                }
            }
        }

        if (n_tiles > 1) {
            for (size_t i = 0; i < nx; ++i) {
                float* out_d = vals + i * k;
                int64_t* out_i = ids + i * k;
                heap_heapify<C>(k, out_d, out_i);
                for (size_t t = 0; t < n_tiles; ++t) {
                    const float* td =
                            tile_dis_ptr + (t * nx + i) * tile_stride;
                    const int64_t* ti =
                            tile_ids_ptr + (t * nx + i) * tile_stride;
                    for (size_t r = 0; r < k; ++r) {
                        if (ti[r] >= 0 && td[r] > out_d[0]) {
                            minheap_replace_top(k, out_d, out_i, td[r], ti[r]);
                        }
                    }
                }
                heap_reorder<C>(k, out_d, out_i);
            }
        }
        return;
    }

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
    // Zen 5 / SPR AVX512_BF16 large-nx IP regime (L3-tiled kYBlk).
    if (x86_isa_caps::has_avx512_bf16() && d >= 32) {
        const size_t k2 = (d + 1) >> 1;
        const size_t kYBlk = (ny <= 4096)
                ? ny
                : std::max<size_t>(
                          256,
                          ((1536ULL * 1024) / std::max<size_t>(k2 * 4, 1)) &
                                  ~size_t(31));
        const size_t max_panels = (kYBlk + 31) >> 5;
        const float bf16_ip_margin = 0.0082f + eps_margin;

        static thread_local std::vector<uint32_t> s_bpack_bf16;
        static thread_local std::vector<uint32_t> s_qpack_bf16;
        const size_t b_u32 = max_panels * k2 * 32 + 16;
        const size_t q_u32 = nx * k2 + 16;
        if (s_bpack_bf16.size() < b_u32) {
            s_bpack_bf16.resize(b_u32);
        }
        if (s_qpack_bf16.size() < q_u32) {
            s_qpack_bf16.resize(q_u32);
        }
        uint32_t* b_base = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_bpack_bf16.data()) + 63) &
                ~uintptr_t(63));
        uint32_t* q_base = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_qpack_bf16.data()) + 63) &
                ~uintptr_t(63));

        std::vector<float> x_norms(nx);
        std::vector<float> y_norms_blk(kYBlk);

        const size_t n_mrgroups = (nx + 11) / 12;
        const size_t groups_per_blk = (ny <= 4096)
                ? size_t(1)
                : std::clamp<size_t>(
                          n_mrgroups / std::max<size_t>(nt * 2, 1), 1, 4);
        const size_t kQBlk = groups_per_blk * 12;
        const size_t n_qblks = (nx + kQBlk - 1) / kQBlk;
        const size_t use_nt = std::min(nt, std::max(n_qblks, size_t(1)));
        const bool multi_ytile = (kYBlk < ny);

#pragma omp parallel num_threads(static_cast<int>(use_nt)) if (use_nt > 1)
        {
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < static_cast<int64_t>(nx); ++i) {
                x_norms[i] = std::sqrt(
                        gemm_bf16_detail::convert_vec_f32_to_bf16_norm2(
                                x + static_cast<size_t>(i) * d,
                                d,
                                q_base + static_cast<size_t>(i) * k2));
            }
            if (multi_ytile) {
#pragma omp for schedule(static)
                for (int64_t i = 0; i < static_cast<int64_t>(nx); ++i) {
                    heap_heapify<C>(
                            k,
                            vals + static_cast<size_t>(i) * k,
                            ids + static_cast<size_t>(i) * k);
                }
            }

            std::vector<uint32_t> tmp_rows(32 * k2);
            alignas(64) float out[12][32];
            std::vector<float> loc_d(kQBlk * k);
            std::vector<int64_t> loc_i(kQBlk * k);

            for (size_t yb0 = 0; yb0 < ny; yb0 += kYBlk) {
                const size_t yb1 = std::min(ny, yb0 + kYBlk);
                const size_t blk_ny = yb1 - yb0;
                const size_t blk_panels = (blk_ny + 31) >> 5;

#pragma omp for schedule(static)
                for (int64_t p = 0; p < static_cast<int64_t>(blk_panels); ++p) {
                    const size_t local_j0 = static_cast<size_t>(p) * 32;
                    const size_t nr = std::min<size_t>(32, blk_ny - local_j0);
                    float* ynp = y_norms_blk.data() + local_j0;
                    gemm_bf16_detail::pack_b_panel_bf16_32(
                            y + (yb0 + local_j0) * d,
                            d,
                            nr,
                            b_base + static_cast<size_t>(p) * k2 * 32,
                            ynp,
                            tmp_rows.data());
                    for (size_t r = 0; r < nr; ++r) {
                        ynp[r] = std::sqrt(ynp[r]);
                    }
                }

#pragma omp for schedule(dynamic, 1)
                for (int64_t qb = 0; qb < static_cast<int64_t>(n_qblks); ++qb) {
                    const size_t q_start = static_cast<size_t>(qb) * kQBlk;
                    const size_t q_cnt = std::min(kQBlk, nx - q_start);
                    if (multi_ytile) {
                        std::memcpy(
                                loc_d.data(),
                                vals + q_start * k,
                                sizeof(float) * q_cnt * k);
                        std::memcpy(
                                loc_i.data(),
                                ids + q_start * k,
                                sizeof(int64_t) * q_cnt * k);
                    } else {
                        for (size_t q = 0; q < q_cnt; ++q) {
                            heap_heapify<C>(
                                    k,
                                    loc_d.data() + q * k,
                                    loc_i.data() + q * k);
                        }
                    }

                    for (size_t p = 0; p < blk_panels; ++p) {
                        const size_t local_j0 = p * 32;
                        const size_t j0 = yb0 + local_j0;
                        const size_t nr = std::min<size_t>(32, blk_ny - local_j0);
                        const uint32_t* b_panel = b_base + p * k2 * 32;
                        const float* yn_panel = y_norms_blk.data() + local_j0;

                        for (size_t q_off = 0; q_off < q_cnt; q_off += 12) {
                            const size_t m_cnt =
                                    std::min<size_t>(12, q_cnt - q_off);
                            const uint32_t* qs[12];
                            for (size_t u = 0; u < m_cnt; ++u) {
                                qs[u] = q_base + (q_start + q_off + u) * k2;
                            }
                            for (size_t u = m_cnt; u < 12; ++u) {
                                qs[u] = qs[0];
                            }
                            gemm_bf16_detail::micro_mx32_bf16_avx512(
                                    m_cnt, qs, b_panel, k2, out);
                            for (size_t u = 0; u < m_cnt; ++u) {
                                const size_t lq = q_off + u;
                                gemm_bf16_detail::filter_panel_knn_ip_bf16_avx512(
                                        x + (q_start + lq) * d,
                                        y,
                                        yn_panel,
                                        out[u],
                                        d,
                                        j0,
                                        nr,
                                        k,
                                        x_norms[q_start + lq],
                                        bf16_ip_margin,
                                        loc_d.data() + lq * k,
                                        loc_i.data() + lq * k);
                            }
                        }
                    }

                    if (yb1 == ny) {
                        for (size_t q = 0; q < q_cnt; ++q) {
                            heap_reorder<C>(
                                    k,
                                    loc_d.data() + q * k,
                                    loc_i.data() + q * k);
                        }
                    }
                    std::memcpy(
                            vals + q_start * k,
                            loc_d.data(),
                            sizeof(float) * q_cnt * k);
                    std::memcpy(
                            ids + q_start * k,
                            loc_i.data(),
                            sizeof(int64_t) * q_cnt * k);
                }
            }
        }
        return;
    }
#endif

    // Large-nx multi-threaded FP32 IP regime (L3-tiled kYBlk, zero norms!).
    const size_t kYBlk = (ny <= 4096)
            ? ny
            : std::max<size_t>(
                      kNR * 8,
                      ((1536ULL * 1024) / std::max<size_t>(d * 4, 1)) / kNR *
                              kNR);
    const size_t max_panels = (kYBlk + kNR - 1) / kNR;
    static thread_local std::vector<float> s_bpack;
    const size_t b_floats = max_panels * d * kNR + 16;
    if (s_bpack.size() < b_floats) {
        s_bpack.resize(b_floats);
    }
    float* b_base = reinterpret_cast<float*>(
            (reinterpret_cast<uintptr_t>(s_bpack.data()) + 63) & ~uintptr_t(63));

    const size_t n_mrgroups = (nx + kMR - 1) / kMR;
    const size_t groups_per_blk =
            std::clamp<size_t>(n_mrgroups / std::max<size_t>(nt * 2, 1), 1, 4);
    const size_t kQBlk = groups_per_blk * kMR;
    const size_t n_qblks = (nx + kQBlk - 1) / kQBlk;
    const size_t use_nt = std::min(nt, std::max(n_qblks, size_t(1)));
    const bool multi_ytile = (kYBlk < ny);

#pragma omp parallel num_threads(static_cast<int>(use_nt)) if (use_nt > 1)
    {
        if (multi_ytile) {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(nx); ++i) {
                heap_heapify<C>(
                        k,
                        vals + static_cast<size_t>(i) * k,
                        ids + static_cast<size_t>(i) * k);
            }
        }

        alignas(64) float out[kMR][kNR];
        std::vector<float> loc_d(kQBlk * k);
        std::vector<int64_t> loc_i(kQBlk * k);

        for (size_t yb0 = 0; yb0 < ny; yb0 += kYBlk) {
            const size_t yb1 = std::min(ny, yb0 + kYBlk);
            const size_t blk_ny = yb1 - yb0;
            const size_t blk_panels = (blk_ny + kNR - 1) / kNR;

#pragma omp for schedule(static)
            for (int64_t p = 0; p < static_cast<int64_t>(blk_panels); ++p) {
                const size_t local_j0 = static_cast<size_t>(p) * kNR;
                const size_t nr = std::min<size_t>(kNR, blk_ny - local_j0);
                pack_b_panel<kNR>(
                        y + (yb0 + local_j0) * d,
                        d,
                        nr,
                        0,
                        d,
                        b_base + static_cast<size_t>(p) * d * kNR);
            }

#pragma omp for schedule(dynamic, 1)
            for (int64_t qb = 0; qb < static_cast<int64_t>(n_qblks); ++qb) {
                const size_t q_start = static_cast<size_t>(qb) * kQBlk;
                const size_t q_cnt = std::min(kQBlk, nx - q_start);
                if (multi_ytile) {
                    std::memcpy(
                            loc_d.data(),
                            vals + q_start * k,
                            sizeof(float) * q_cnt * k);
                    std::memcpy(
                            loc_i.data(),
                            ids + q_start * k,
                            sizeof(int64_t) * q_cnt * k);
                } else {
                    for (size_t q = 0; q < q_cnt; ++q) {
                        heap_heapify<C>(
                                k,
                                loc_d.data() + q * k,
                                loc_i.data() + q * k);
                    }
                }

                for (size_t p = 0; p < blk_panels; ++p) {
                    const size_t local_j0 = p * kNR;
                    const size_t j0 = yb0 + local_j0;
                    const size_t nr = std::min<size_t>(kNR, blk_ny - local_j0);
                    const float* b_panel = b_base + p * d * kNR;

                    for (size_t q_off = 0; q_off < q_cnt; q_off += kMR) {
                        const size_t m_cnt = std::min(kMR, q_cnt - q_off);
                        const float* qs[kMR];
                        for (size_t u = 0; u < m_cnt; ++u) {
                            qs[u] = x + (q_start + q_off + u) * d;
                        }
                        for (size_t u = m_cnt; u < kMR; ++u) {
                            qs[u] = qs[0];
                        }
                        run_micro_kernel<SL>(qs, b_panel, 0, d, out, false);
                        for (size_t u = 0; u < m_cnt; ++u) {
                            const size_t lq = q_off + u;
                            run_filter_knn_ip<SL>(
                                    out[u],
                                    j0,
                                    nr,
                                    k,
                                    loc_d.data() + lq * k,
                                    loc_i.data() + lq * k);
                        }
                    }
                }

                if (yb1 == ny) {
                    for (size_t q = 0; q < q_cnt; ++q) {
                        heap_reorder<C>(
                                k,
                                loc_d.data() + q * k,
                                loc_i.data() + q * k);
                    }
                }
                std::memcpy(
                        vals + q_start * k,
                        loc_d.data(),
                        sizeof(float) * q_cnt * k);
                std::memcpy(
                        ids + q_start * k,
                        loc_i.data(),
                        sizeof(int64_t) * q_cnt * k);
            }
        }
    }
}

template <SIMDLevel SL>
size_t ivf_flat_scan_packed_ip_core(
        size_t nq,
        const float* const* queries,
        size_t list_size,
        const float* y,
        const idx_t* ids,
        size_t d,
        InvertedListScanner::MultiQueryHits* hits) {
    if (nq == 0 || list_size == 0) {
        return 0;
    }

    const float eps_margin =
            std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
    if (x86_isa_caps::has_avx512_bf16() && d >= 32) {
        const size_t k2 = (d + 1) >> 1;
        const float bf16_ip_margin = 0.0082f + eps_margin;

        static thread_local std::vector<float> s_ynorms_bf;
        static thread_local std::vector<uint32_t> s_bpack_bf;
        static thread_local std::vector<uint32_t> s_tmp_bf;
        static thread_local std::vector<uint32_t> s_qpack_bf;
        static thread_local std::vector<float> s_qnorms_bf;
        static thread_local std::vector<float> s_lthr_bf;
        static thread_local std::vector<uint8_t> s_hbuilt_bf;

        if (s_ynorms_bf.size() < list_size) {
            s_ynorms_bf.resize(list_size);
        }
        if (s_qnorms_bf.size() < nq) {
            s_qnorms_bf.resize(nq);
            s_lthr_bf.resize(nq);
            s_hbuilt_bf.resize(nq);
        }
        if (s_qpack_bf.size() < nq * k2 + 16) {
            s_qpack_bf.resize(nq * k2 + 16);
        }
        if (s_bpack_bf.size() < k2 * 32 + 16) {
            s_bpack_bf.resize(k2 * 32 + 16);
        }
        if (s_tmp_bf.size() < 32 * k2) {
            s_tmp_bf.resize(32 * k2);
        }

        uint32_t* q_base = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_qpack_bf.data()) + 63) &
                ~uintptr_t(63));
        uint32_t* b_panel = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(s_bpack_bf.data()) + 63) &
                ~uintptr_t(63));

        for (size_t q = 0; q < nq; ++q) {
            s_qnorms_bf[q] = std::sqrt(
                    gemm_bf16_detail::convert_vec_f32_to_bf16_norm2(
                            queries[q], d, q_base + q * k2));
            s_lthr_bf[q] = hits[q].threshold;
            s_hbuilt_bf[q] = 0;
        }

        const size_t npanels = (list_size + 31) >> 5;
        alignas(64) float out[12][32];

        for (size_t p = 0; p < npanels; ++p) {
            const size_t j0 = p * 32;
            const size_t nr = std::min<size_t>(32, list_size - j0);
            float* yn_panel = s_ynorms_bf.data() + j0;
            gemm_bf16_detail::pack_b_panel_bf16_32(
                    y + j0 * d, d, nr, b_panel, yn_panel, s_tmp_bf.data());
            for (size_t r = 0; r < nr; ++r) {
                yn_panel[r] = std::sqrt(yn_panel[r]);
            }

            for (size_t qi = 0; qi < nq; qi += 12) {
                const size_t m_cnt = std::min<size_t>(12, nq - qi);
                const uint32_t* qs[12];
                for (size_t u = 0; u < m_cnt; ++u) {
                    qs[u] = q_base + (qi + u) * k2;
                }
                for (size_t u = m_cnt; u < 12; ++u) {
                    qs[u] = qs[0];
                }
                gemm_bf16_detail::micro_mx32_bf16_avx512(
                        m_cnt, qs, b_panel, k2, out);
                for (size_t u = 0; u < m_cnt; ++u) {
                    const size_t q = qi + u;
                    bool hb = (s_hbuilt_bf[q] != 0);
                    filter_panel_ivf_ip_bf16_avx512(
                            queries[q],
                            y,
                            ids,
                            yn_panel,
                            out[u],
                            d,
                            j0,
                            nr,
                            s_qnorms_bf[q],
                            bf16_ip_margin,
                            hits[q],
                            hb,
                            s_lthr_bf[q]);
                    s_hbuilt_bf[q] = hb ? 1 : 0;
                }
            }
        }
        return nq * list_size;
    }
#endif

    static thread_local std::vector<float> s_bpack;
    static thread_local std::vector<float> s_lthr;
    static thread_local std::vector<uint8_t> s_hbuilt;

    if (s_lthr.size() < nq) {
        s_lthr.resize(nq);
        s_hbuilt.resize(nq);
    }
    for (size_t q = 0; q < nq; ++q) {
        s_lthr[q] = hits[q].threshold;
        s_hbuilt[q] = 0;
    }

    const size_t npanels = (list_size + kNR - 1) / kNR;
    const size_t b_floats = d * kNR + 16;
    if (s_bpack.size() < b_floats) {
        s_bpack.resize(b_floats);
    }
    float* b_panel = reinterpret_cast<float*>(
            (reinterpret_cast<uintptr_t>(s_bpack.data()) + 63) & ~uintptr_t(63));

    alignas(64) float out[kMR][kNR];

    for (size_t p = 0; p < npanels; ++p) {
        const size_t j0 = p * kNR;
        const size_t nr = std::min<size_t>(kNR, list_size - j0);
        pack_b_panel<kNR>(y + j0 * d, d, nr, 0, d, b_panel);

        for (size_t qi = 0; qi < nq; qi += kMR) {
            const size_t m_cnt = std::min(kMR, nq - qi);
            const float* qs[kMR];
            for (size_t u = 0; u < m_cnt; ++u) {
                qs[u] = queries[qi + u];
            }
            for (size_t u = m_cnt; u < kMR; ++u) {
                qs[u] = qs[0];
            }
            run_micro_kernel<SL>(qs, b_panel, 0, d, out, false);
            for (size_t u = 0; u < m_cnt; ++u) {
                const size_t q = qi + u;
                bool hb = (s_hbuilt[q] != 0);
                run_filter_ivf_ip<SL>(
                        ids, out[u], j0, nr, hits[q], hb, s_lthr[q]);
                s_hbuilt[q] = hb ? 1 : 0;
            }
        }
    }
    return nq * list_size;
}

} // namespace gemm_packed_detail

} // namespace faiss
