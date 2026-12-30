/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <faiss/IndexIVF.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/simd_impl/gemm_bf16_inl.h>
#include <faiss/utils/simd_impl/x86_isa_caps.h>

namespace faiss {

namespace gemm_vnni_detail {

// Bounded local top-k heap helper for list-major IVF scanners when the
// incoming query threshold is still +INF (L2) or -INF (IP).
// Keeps at most k best winners in hq.dis/hq.ids and immediately tightens
// local_thr to prevent list-#1 rescore storms.
template <bool IsMax /* true for IP (keep max), false for L2 (keep min) */>
FAISS_ALWAYS_INLINE void push_ivf_hit_bounded_dir(
        InvertedListScanner::MultiQueryHits& hq,
        float exact,
        idx_t id,
        bool& heap_built,
        float& local_thr) {
    const size_t k = hq.k;
    const bool is_unbounded = IsMax ? (hq.threshold == -std::numeric_limits<float>::infinity())
                                    : (hq.threshold == std::numeric_limits<float>::infinity());
    if (k == 0 || !is_unbounded) {
        hq.dis.push_back(exact);
        hq.ids.push_back(id);
        return;
    }
    if (!heap_built) {
        hq.dis.push_back(exact);
        hq.ids.push_back(id);
        if (hq.dis.size() == k) {
            if constexpr (IsMax) {
                // Min-heap so hq.dis[0] is the smallest (worst) of top-k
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
            } else {
                // Max-heap so hq.dis[0] is the largest (worst) of top-k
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
            }
            heap_built = true;
            local_thr = hq.dis[0];
        }
    } else if constexpr (IsMax) {
        if (exact > local_thr) {
            minheap_replace_top(k, hq.dis.data(), hq.ids.data(), exact, id);
            local_thr = hq.dis[0];
        }
    } else {
        if (exact < local_thr) {
            maxheap_replace_top(k, hq.dis.data(), hq.ids.data(), exact, id);
            local_thr = hq.dis[0];
        }
    }
}

// Pack nr <= NR rows of u8 codes (stride_u32 = k4 = (d + 3) / 4 uint32_t per
// row, padded tail bytes zeroed in src_rows) into K4-interleaved layout
// b_pack[k4][NR] (uint32_t). Reuses the shared 8x8 u32 transpose!
template <size_t NR>
FAISS_ALWAYS_INLINE void pack_rows_k4_u32(
        const uint32_t* __restrict src_rows,
        size_t k4,
        size_t nr,
        uint32_t* __restrict b_pack) {
    static_assert(NR % 8 == 0, "NR must be a multiple of 8");
    if (nr == NR) {
        size_t k = 0;
        for (; k + 8 <= k4; k += 8) {
            for (size_t r = 0; r < NR; r += 8) {
                gemm_bf16_detail::transpose_8x8_u32_strided(
                        src_rows + r * k4, k4, k, b_pack + k * NR, NR, r);
            }
        }
        for (; k < k4; ++k) {
            uint32_t* dst = b_pack + k * NR;
            for (size_t r = 0; r < NR; ++r) {
                dst[r] = src_rows[r * k4 + k];
            }
        }
    } else {
        const size_t r_full = nr & ~size_t(7);
        size_t k = 0;
        if (r_full > 0) {
            for (; k + 8 <= k4; k += 8) {
                for (size_t r = 0; r < r_full; r += 8) {
                    gemm_bf16_detail::transpose_8x8_u32_strided(
                            src_rows + r * k4, k4, k, b_pack + k * NR, NR, r);
                }
                for (size_t kk = 0; kk < 8; ++kk) {
                    uint32_t* dst = b_pack + (k + kk) * NR;
                    for (size_t r = r_full; r < nr; ++r) {
                        dst[r] = src_rows[r * k4 + k + kk];
                    }
                    for (size_t r = nr; r < NR; ++r) {
                        dst[r] = 0;
                    }
                }
            }
        }
        for (; k < k4; ++k) {
            uint32_t* dst = b_pack + k * NR;
            for (size_t r = 0; r < nr; ++r) {
                dst[r] = src_rows[r * k4 + k];
            }
            for (size_t r = nr; r < NR; ++r) {
                dst[r] = 0;
            }
        }
    }
}

// Pack nr <= NR contiguous raw uint8 DB codes (row stride == d, d % 4 == 0)
// directly without an intermediate copy!
template <size_t NR>
FAISS_ALWAYS_INLINE void pack_u8_direct_k4(
        const uint8_t* __restrict codes,
        size_t d,
        size_t nr,
        uint32_t* __restrict b_pack) {
    const size_t k4 = d >> 2;
    pack_rows_k4_u32<NR>(
            reinterpret_cast<const uint32_t*>(codes), k4, nr, b_pack);
}

#if defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))

// 4 queries x 32 K4-packed DB codes = 8 ZMM vpdpbusd accumulators (k+=2).
// Zero spills, high ILP on Zen 5.
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
micro_4x32_vnni_avx512(
        const uint32_t* const qs[4],
        const uint32_t* __restrict b_pack,
        size_t k4,
        int32_t out[4][32]) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();

    const uint32_t* q0 = qs[0];
    const uint32_t* q1 = qs[1];
    const uint32_t* q2 = qs[2];
    const uint32_t* q3 = qs[3];

    for (size_t k = 0; k < k4; ++k) {
        const uint32_t* bp = b_pack + k * 32;
        const __m512i b0 =
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 0));
        const __m512i b1 =
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 16));
        __m512i a = _mm512_set1_epi32(static_cast<int>(q0[k]));
        c00 = _mm512_dpbusd_epi32(c00, b0, a); c01 = _mm512_dpbusd_epi32(c01, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q1[k]));
        c10 = _mm512_dpbusd_epi32(c10, b0, a); c11 = _mm512_dpbusd_epi32(c11, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q2[k]));
        c20 = _mm512_dpbusd_epi32(c20, b0, a); c21 = _mm512_dpbusd_epi32(c21, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q3[k]));
        c30 = _mm512_dpbusd_epi32(c30, b0, a); c31 = _mm512_dpbusd_epi32(c31, b1, a);
    }

    _mm512_store_si512(reinterpret_cast<__m512i*>(out[0] + 0), c00);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[0] + 16), c01);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[1] + 0), c10);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[1] + 16), c11);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[2] + 0), c20);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[2] + 16), c21);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[3] + 0), c30);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[3] + 16), c31);
}

// 8 queries x 32 K4-packed DB codes = 16 ZMM vpdpbusd accumulators (k+=2).
// Zero spills (fits cleanly in 32 ZMMs + GPRs), replaces spilling 12x32!
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
micro_8x32_vnni_avx512(
        const uint32_t* const qs[8],
        const uint32_t* __restrict b_pack,
        size_t k4,
        int32_t out[8][32]) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    const uint32_t* q0 = qs[0];
    const uint32_t* q1 = qs[1];
    const uint32_t* q2 = qs[2];
    const uint32_t* q3 = qs[3];
    const uint32_t* q4 = qs[4];
    const uint32_t* q5 = qs[5];
    const uint32_t* q6 = qs[6];
    const uint32_t* q7 = qs[7];

    for (size_t k = 0; k < k4; ++k) {
        const uint32_t* bp = b_pack + k * 32;
        const __m512i b0 =
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 0));
        const __m512i b1 =
                _mm512_load_si512(reinterpret_cast<const __m512i*>(bp + 16));
        __m512i a = _mm512_set1_epi32(static_cast<int>(q0[k]));
        c00 = _mm512_dpbusd_epi32(c00, b0, a); c01 = _mm512_dpbusd_epi32(c01, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q1[k]));
        c10 = _mm512_dpbusd_epi32(c10, b0, a); c11 = _mm512_dpbusd_epi32(c11, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q2[k]));
        c20 = _mm512_dpbusd_epi32(c20, b0, a); c21 = _mm512_dpbusd_epi32(c21, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q3[k]));
        c30 = _mm512_dpbusd_epi32(c30, b0, a); c31 = _mm512_dpbusd_epi32(c31, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q4[k]));
        c40 = _mm512_dpbusd_epi32(c40, b0, a); c41 = _mm512_dpbusd_epi32(c41, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q5[k]));
        c50 = _mm512_dpbusd_epi32(c50, b0, a); c51 = _mm512_dpbusd_epi32(c51, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q6[k]));
        c60 = _mm512_dpbusd_epi32(c60, b0, a); c61 = _mm512_dpbusd_epi32(c61, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q7[k]));
        c70 = _mm512_dpbusd_epi32(c70, b0, a); c71 = _mm512_dpbusd_epi32(c71, b1, a);
    }

    _mm512_store_si512(reinterpret_cast<__m512i*>(out[0] + 0), c00);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[0] + 16), c01);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[1] + 0), c10);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[1] + 16), c11);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[2] + 0), c20);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[2] + 16), c21);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[3] + 0), c30);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[3] + 16), c31);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[4] + 0), c40);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[4] + 16), c41);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[5] + 0), c50);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[5] + 16), c51);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[6] + 0), c60);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[6] + 16), c61);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[7] + 0), c70);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[7] + 16), c71);
}

// Dispatches zero-spill 8x32 + 4x32 VNNI micro-kernels (eliminates the 18 ZMM
// stack spills/iter seen in monolithic 12x32 under llvm-mca -mcpu=znver5).
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
micro_12x32_vnni_avx512(
        const uint32_t* const qs[12],
        const uint32_t* __restrict b_pack,
        size_t k4,
        int32_t out[12][32]) {
    micro_8x32_vnni_avx512(qs, b_pack, k4, out);
    micro_4x32_vnni_avx512(qs + 8, b_pack, k4, out + 8);
}

FAISS_ALWAYS_INLINE void micro_mx32_vnni_avx512(
        size_t m_cnt,
        const uint32_t* const qs[12],
        const uint32_t* __restrict b_pack,
        size_t k4,
        int32_t out[12][32]) {
    if (m_cnt <= 4) {
        micro_4x32_vnni_avx512(qs, b_pack, k4, out);
    } else if (m_cnt <= 8) {
        micro_8x32_vnni_avx512(qs, b_pack, k4, out);
    } else {
        micro_8x32_vnni_avx512(qs, b_pack, k4, out);
        micro_4x32_vnni_avx512(qs + 8, b_pack, k4, out + 8);
    }
}

#endif // __AVX512F__

#if defined(__AVX2__)

// 4 queries (i8 in [-63, 63], packed as u32) x 16 K4-packed DB codes (u8 in
// [0, 255], packed as u32) = 8 YMM int32 accumulators (13/16 YMMs, zero spills,
// ZERO horizontal reductions!).
// Note: |255 * 63 * 2| = 32,130 < 32,767, so vpmaddubsw NEVER overflows int16!
FAISS_ALWAYS_INLINE void micro_4x16_u8i8_avx2(
        const uint32_t* const qs[4],
        const uint32_t* __restrict b_pack,
        size_t k4,
        int32_t out[4][16]) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();

    const uint32_t* q0 = qs[0];
    const uint32_t* q1 = qs[1];
    const uint32_t* q2 = qs[2];
    const uint32_t* q3 = qs[3];

    for (size_t k = 0; k < k4; ++k) {
        const uint32_t* bp = b_pack + k * 16;
        const __m256i b0 =
                _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + 0));
        const __m256i b1 =
                _mm256_load_si256(reinterpret_cast<const __m256i*>(bp + 8));

        __m256i a = _mm256_set1_epi32(static_cast<int>(q0[k]));
        c00 = _mm256_add_epi32(
                c00, _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a), ones));
        c01 = _mm256_add_epi32(
                c01, _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a), ones));

        a = _mm256_set1_epi32(static_cast<int>(q1[k]));
        c10 = _mm256_add_epi32(
                c10, _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a), ones));
        c11 = _mm256_add_epi32(
                c11, _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a), ones));

        a = _mm256_set1_epi32(static_cast<int>(q2[k]));
        c20 = _mm256_add_epi32(
                c20, _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a), ones));
        c21 = _mm256_add_epi32(
                c21, _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a), ones));

        a = _mm256_set1_epi32(static_cast<int>(q3[k]));
        c30 = _mm256_add_epi32(
                c30, _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a), ones));
        c31 = _mm256_add_epi32(
                c31, _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a), ones));
    }

    _mm256_store_si256(reinterpret_cast<__m256i*>(out[0] + 0), c00);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out[0] + 8), c01);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out[1] + 0), c10);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out[1] + 8), c11);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out[2] + 0), c20);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out[2] + 8), c21);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out[3] + 0), c30);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out[3] + 8), c31);
}

#endif // __AVX2__

} // namespace gemm_vnni_detail

} // namespace faiss
