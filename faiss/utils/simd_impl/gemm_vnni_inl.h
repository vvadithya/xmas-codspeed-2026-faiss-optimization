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

// 12 queries (i8, packed as u32) x 32 K4-packed DB codes (u8, packed as u32)
// = 24 ZMM vpdpbusd accumulators! ZERO spills, ZERO horizontal reductions!
// Computes 12 * 32 * 4 = 1,536 MACs (3,072 OPS) per k4 iteration (~12 cycles
// on Zen 5 = 256 OPS/cycle peak!).
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
micro_12x32_vnni_avx512(
        const uint32_t* const qs[12],
        const uint32_t* __restrict b_pack,
        size_t k4,
        int32_t out[12][32]) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();
    __m512i c80 = _mm512_setzero_si512(), c81 = _mm512_setzero_si512();
    __m512i c90 = _mm512_setzero_si512(), c91 = _mm512_setzero_si512();
    __m512i cA0 = _mm512_setzero_si512(), cA1 = _mm512_setzero_si512();
    __m512i cB0 = _mm512_setzero_si512(), cB1 = _mm512_setzero_si512();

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
        a = _mm512_set1_epi32(static_cast<int>(q8[k]));
        c80 = _mm512_dpbusd_epi32(c80, b0, a); c81 = _mm512_dpbusd_epi32(c81, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(q9[k]));
        c90 = _mm512_dpbusd_epi32(c90, b0, a); c91 = _mm512_dpbusd_epi32(c91, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(qA[k]));
        cA0 = _mm512_dpbusd_epi32(cA0, b0, a); cA1 = _mm512_dpbusd_epi32(cA1, b1, a);
        a = _mm512_set1_epi32(static_cast<int>(qB[k]));
        cB0 = _mm512_dpbusd_epi32(cB0, b0, a); cB1 = _mm512_dpbusd_epi32(cB1, b1, a);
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
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[8] + 0), c80);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[8] + 16), c81);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[9] + 0), c90);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[9] + 16), c91);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[10] + 0), cA0);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[10] + 16), cA1);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[11] + 0), cB0);
    _mm512_store_si512(reinterpret_cast<__m512i*>(out[11] + 16), cB1);
}

struct Int8QueryMeta {
    float norm2 = 0.0f;
    float scale = 0.0f;
    float err = 0.0f;
    float qnorm = 0.0f;
    int32_t sum_q = 0;
};

// Quantize one FP32 query vector x[0..d-1] into int8 [-127, 127] padded to
// k4*4 bytes, returning exact FP32 norm2, scale, exact residual L2 norm err,
// exact quantized L2 norm qnorm, and integer sum_q.
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
quantize_f32_to_i8_avx512(
        const float* __restrict x,
        size_t d,
        size_t k4,
        int8_t* __restrict dst_i8,
        Int8QueryMeta& meta) {
    const __m512 sign_mask =
            _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    __m512 n0 = _mm512_setzero_ps();
    __m512 n1 = _mm512_setzero_ps();
    __m512 vmax = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        n1 = _mm512_fmadd_ps(v1, v1, n1);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v0, sign_mask));
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v1, sign_mask));
    }
    if (i + 16 <= d) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v0, sign_mask));
        i += 16;
    }
    if (i < d) {
        const __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
        const __m512 v0 = _mm512_maskz_loadu_ps(m, x + i);
        n0 = _mm512_fmadd_ps(v0, v0, n0);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(v0, sign_mask));
    }
    meta.norm2 = _mm512_reduce_add_ps(_mm512_add_ps(n0, n1));
    const float max_abs = _mm512_reduce_max_ps(vmax);
    const size_t pad_bytes = k4 * 4;
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        std::memset(dst_i8, 0, pad_bytes);
        meta.scale = 0.0f;
        meta.qnorm = 0.0f;
        meta.sum_q = 0;
        meta.err = std::isfinite(max_abs)
                ? 0.0f
                : std::numeric_limits<float>::infinity();
        return;
    }
    const float scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
    const __m512 v_inv = _mm512_set1_ps(inv_scale);
    const __m512 v_sc = _mm512_set1_ps(scale);
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    __m512 err_acc = _mm512_setzero_ps();
    __m512 qn_acc = _mm512_setzero_ps();
    __m512i sum_acc = _mm512_setzero_si512();
    i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(v, v_inv));
        qi = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, qi));
        sum_acc = _mm512_add_epi32(sum_acc, qi);
        _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst_i8 + i),
                _mm512_cvtepi32_epi8(qi));
        const __m512 fq = _mm512_cvtepi32_ps(qi);
        qn_acc = _mm512_fmadd_ps(fq, fq, qn_acc);
        const __m512 diff = _mm512_fnmadd_ps(v_sc, fq, v);
        err_acc = _mm512_fmadd_ps(diff, diff, err_acc);
    }
    if (i < d) {
        const __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
        const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
        __m512i qi = _mm512_maskz_cvtps_epi32(m, _mm512_mul_ps(v, v_inv));
        qi = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, qi));
        sum_acc = _mm512_add_epi32(sum_acc, qi);
        alignas(16) int8_t tail_q[16];
        _mm_store_si128(
                reinterpret_cast<__m128i*>(tail_q), _mm512_cvtepi32_epi8(qi));
        const size_t rem = d - i;
        std::memcpy(dst_i8 + i, tail_q, rem);
        const __m512 fq = _mm512_cvtepi32_ps(qi);
        qn_acc = _mm512_fmadd_ps(fq, fq, qn_acc);
        const __m512 diff = _mm512_maskz_fnmadd_ps(m, v_sc, fq, v);
        err_acc = _mm512_fmadd_ps(diff, diff, err_acc);
    }
    if (d < pad_bytes) {
        std::memset(dst_i8 + d, 0, pad_bytes - d);
    }
    meta.scale = scale;
    meta.err = std::sqrt(_mm512_reduce_add_ps(err_acc));
    meta.qnorm = scale * std::sqrt(_mm512_reduce_add_ps(qn_acc));
    meta.sum_q = _mm512_reduce_add_epi32(sum_acc);
}

// Quantize nr <= 32 FP32 DB vectors y[0..nr-1] into uint8 [1, 255] (q + 128)
// and pack into K4-interleaved layout b_pack[k4][32], outputting exact
// y_norm2, y_norm, y_scale, and exact residual norm y_err.
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
pack_b_panel_f32_to_u8_k4_avx512(
        const float* __restrict y,
        size_t d,
        size_t k4,
        size_t nr,
        uint32_t* __restrict b_pack,
        const float* __restrict y_norm2_in,
        float* __restrict yn2_out,
        float* __restrict yn_out,
        float* __restrict sy_out,
        float* __restrict ey_out,
        uint32_t* __restrict tmp_u32 /* 32 * k4 scratch */) {
    const __m512 sign_mask =
            _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);
    const __m512i v_128 = _mm512_set1_epi32(128);
    const size_t pad_bytes = k4 * 4;

    for (size_t r = 0; r < nr; ++r) {
        const float* yr = y + r * d;
        uint8_t* dst = reinterpret_cast<uint8_t*>(tmp_u32 + r * k4);
        __m512 n0 = _mm512_setzero_ps();
        __m512 n1 = _mm512_setzero_ps();
        __m512 vmax = _mm512_setzero_ps();
        size_t i = 0;
        if (y_norm2_in) {
            for (; i + 32 <= d; i += 32) {
                vmax = _mm512_max_ps(
                        vmax, _mm512_and_ps(_mm512_loadu_ps(yr + i), sign_mask));
                vmax = _mm512_max_ps(
                        vmax,
                        _mm512_and_ps(_mm512_loadu_ps(yr + i + 16), sign_mask));
            }
            if (i + 16 <= d) {
                vmax = _mm512_max_ps(
                        vmax, _mm512_and_ps(_mm512_loadu_ps(yr + i), sign_mask));
                i += 16;
            }
            if (i < d) {
                const __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
                vmax = _mm512_max_ps(
                        vmax,
                        _mm512_and_ps(
                                _mm512_maskz_loadu_ps(m, yr + i), sign_mask));
            }
            yn2_out[r] = y_norm2_in[r];
        } else {
            for (; i + 32 <= d; i += 32) {
                const __m512 v0 = _mm512_loadu_ps(yr + i);
                const __m512 v1 = _mm512_loadu_ps(yr + i + 16);
                n0 = _mm512_fmadd_ps(v0, v0, n0);
                n1 = _mm512_fmadd_ps(v1, v1, n1);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v0, sign_mask));
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v1, sign_mask));
            }
            if (i + 16 <= d) {
                const __m512 v0 = _mm512_loadu_ps(yr + i);
                n0 = _mm512_fmadd_ps(v0, v0, n0);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v0, sign_mask));
                i += 16;
            }
            if (i < d) {
                const __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
                const __m512 v0 = _mm512_maskz_loadu_ps(m, yr + i);
                n0 = _mm512_fmadd_ps(v0, v0, n0);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v0, sign_mask));
            }
            yn2_out[r] = _mm512_reduce_add_ps(_mm512_add_ps(n0, n1));
        }
        yn_out[r] = std::sqrt(std::max(0.0f, yn2_out[r]));
        const float max_abs = _mm512_reduce_max_ps(vmax);
        if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
            std::memset(dst, 128, pad_bytes);
            sy_out[r] = 0.0f;
            ey_out[r] = std::isfinite(max_abs)
                    ? 0.0f
                    : std::numeric_limits<float>::infinity();
            continue;
        }
        const float scale = max_abs / 127.0f;
        const float inv_scale = 127.0f / max_abs;
        const __m512 v_inv = _mm512_set1_ps(inv_scale);
        const __m512 v_sc = _mm512_set1_ps(scale);
        __m512 err_acc = _mm512_setzero_ps();
        i = 0;
        for (; i + 16 <= d; i += 16) {
            const __m512 v = _mm512_loadu_ps(yr + i);
            __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(v, v_inv));
            qi = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, qi));
            const __m512i ui = _mm512_add_epi32(qi, v_128);
            _mm_storeu_si128(
                    reinterpret_cast<__m128i*>(dst + i),
                    _mm512_cvtepi32_epi8(ui));
            const __m512 fq = _mm512_cvtepi32_ps(qi);
            const __m512 diff = _mm512_fnmadd_ps(v_sc, fq, v);
            err_acc = _mm512_fmadd_ps(diff, diff, err_acc);
        }
        if (i < d) {
            const __mmask16 m = static_cast<__mmask16>((1u << (d - i)) - 1u);
            const __m512 v = _mm512_maskz_loadu_ps(m, yr + i);
            __m512i qi = _mm512_maskz_cvtps_epi32(m, _mm512_mul_ps(v, v_inv));
            qi = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, qi));
            const __m512i ui = _mm512_add_epi32(qi, v_128);
            alignas(16) uint8_t tail_u[16];
            _mm_store_si128(
                    reinterpret_cast<__m128i*>(tail_u),
                    _mm512_cvtepi32_epi8(ui));
            std::memcpy(dst + i, tail_u, d - i);
            const __m512 fq = _mm512_cvtepi32_ps(qi);
            const __m512 diff = _mm512_maskz_fnmadd_ps(m, v_sc, fq, v);
            err_acc = _mm512_fmadd_ps(diff, diff, err_acc);
        }
        if (d < pad_bytes) {
            std::memset(dst + d, 128, pad_bytes - d);
        }
        sy_out[r] = scale;
        ey_out[r] = std::sqrt(_mm512_reduce_add_ps(err_acc));
    }
    pack_rows_k4_u32<32>(tmp_u32, k4, nr, b_pack);
}

// Exact Cauchy-Schwarz lower-bound screening on 32 VNNI int32 dot products
// with immediate exact FP32 L2 rescore of surviving candidates (k-NN heap).
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
filter_panel_knn_vnni_avx512(
        const float* __restrict xq,
        const float* __restrict y,
        const float* __restrict yn2,
        const float* __restrict yn,
        const float* __restrict sy,
        const float* __restrict ey,
        const int32_t* __restrict dot_row,
        size_t d,
        size_t j0,
        size_t nr,
        size_t k,
        const Int8QueryMeta& qm,
        float eps_margin,
        float* __restrict hd,
        int64_t* __restrict hi) {
    float tq = hd[0];
    const float m2_sx = -2.0f * qm.scale;
    const float c_off = 256.0f * qm.scale * static_cast<float>(qm.sum_q);
    const float m2_ex = 2.0f * qm.err;
    const float m2_qn = 2.0f * qm.qnorm;

    const __m512 vxnq = _mm512_set1_ps(qm.norm2);
    const __m512 vm2sx = _mm512_set1_ps(m2_sx);
    const __m512 vcoff = _mm512_set1_ps(c_off);
    const __m512 vm2ex = _mm512_set1_ps(m2_ex);
    const __m512 vm2qn = _mm512_set1_ps(m2_qn);
    const __m512 veps = _mm512_set1_ps(eps_margin);
    __m512 vtq = _mm512_set1_ps(tq);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        const __m512 vyn2 = _mm512_loadu_ps(yn2 + c);
        const __m512 vyn = _mm512_loadu_ps(yn + c);
        const __m512 vsy = _mm512_loadu_ps(sy + c);
        const __m512 vey = _mm512_loadu_ps(ey + c);
        const __m512 vdot = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(dot_row + c)));
        const __m512 vnsum = _mm512_add_ps(vxnq, vyn2);
        __m512 vlb = _mm512_fmadd_ps(vcoff, vsy, vnsum);
        vlb = _mm512_fmadd_ps(_mm512_mul_ps(vm2sx, vsy), vdot, vlb);
        vlb = _mm512_fnmadd_ps(vm2ex, vyn, vlb);
        vlb = _mm512_fnmadd_ps(vm2qn, vey, vlb);
        vlb = _mm512_fnmadd_ps(veps, vnsum, vlb);
        uint32_t m =
                static_cast<uint32_t>(_mm512_cmp_ps_mask(vlb, vtq, _CMP_NGE_UQ));
        while (m) {
            const int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const float nsum = qm.norm2 + yn2[cc];
            const float lb = nsum + c_off * sy[cc] +
                    (m2_sx * sy[cc]) * static_cast<float>(dot_row[cc]) -
                    m2_ex * yn[cc] - m2_qn * ey[cc] - nsum * eps_margin;
            if (!(lb >= tq)) {
                const size_t j = j0 + cc;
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
        const float nsum = qm.norm2 + yn2[c];
        const float lb = nsum + c_off * sy[c] +
                (m2_sx * sy[c]) * static_cast<float>(dot_row[c]) -
                m2_ex * yn[c] - m2_qn * ey[c] - nsum * eps_margin;
        if (!(lb >= tq)) {
            const size_t j = j0 + c;
            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact < tq) {
                maxheap_replace_top(k, hd, hi, exact, int64_t(j));
                tq = hd[0];
            }
        }
    }
}

// Exact Cauchy-Schwarz lower-bound screening on 32 VNNI int32 dot products
// with immediate exact FP32 L2 rescore for IVF-Flat list-major search.
__attribute__((target("avx512vnni,avx512vl,avx512bw,avx512f"))) static void
filter_panel_ivf_vnni_avx512(
        const float* __restrict xq,
        const float* __restrict y,
        const idx_t* __restrict ids,
        const float* __restrict yn2,
        const float* __restrict yn,
        const float* __restrict sy,
        const float* __restrict ey,
        const int32_t* __restrict dot_row,
        size_t d,
        size_t j0,
        size_t nr,
        const Int8QueryMeta& qm,
        float eps_margin,
        InvertedListScanner::MultiQueryHits& hq,
        bool& heap_built,
        float& local_thr) {
    const float m2_sx = -2.0f * qm.scale;
    const float c_off = 256.0f * qm.scale * static_cast<float>(qm.sum_q);
    const float m2_ex = 2.0f * qm.err;
    const float m2_qn = 2.0f * qm.qnorm;

    const __m512 vxnq = _mm512_set1_ps(qm.norm2);
    const __m512 vm2sx = _mm512_set1_ps(m2_sx);
    const __m512 vcoff = _mm512_set1_ps(c_off);
    const __m512 vm2ex = _mm512_set1_ps(m2_ex);
    const __m512 vm2qn = _mm512_set1_ps(m2_qn);
    const __m512 veps = _mm512_set1_ps(eps_margin);
    __m512 vtq = _mm512_set1_ps(local_thr);

    size_t c = 0;
    for (; c + 16 <= nr; c += 16) {
        const __m512 vyn2 = _mm512_loadu_ps(yn2 + c);
        const __m512 vyn = _mm512_loadu_ps(yn + c);
        const __m512 vsy = _mm512_loadu_ps(sy + c);
        const __m512 vey = _mm512_loadu_ps(ey + c);
        const __m512 vdot = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(dot_row + c)));
        const __m512 vnsum = _mm512_add_ps(vxnq, vyn2);
        __m512 vlb = _mm512_fmadd_ps(vcoff, vsy, vnsum);
        vlb = _mm512_fmadd_ps(_mm512_mul_ps(vm2sx, vsy), vdot, vlb);
        vlb = _mm512_fnmadd_ps(vm2ex, vyn, vlb);
        vlb = _mm512_fnmadd_ps(vm2qn, vey, vlb);
        vlb = _mm512_fnmadd_ps(veps, vnsum, vlb);
        uint32_t m =
                static_cast<uint32_t>(_mm512_cmp_ps_mask(vlb, vtq, _CMP_NGE_UQ));
        while (m) {
            const int b = __builtin_ctz(m);
            m &= m - 1;
            const size_t cc = c + static_cast<size_t>(b);
            const float nsum = qm.norm2 + yn2[cc];
            const float lb = nsum + c_off * sy[cc] +
                    (m2_sx * sy[cc]) * static_cast<float>(dot_row[cc]) -
                    m2_ex * yn[cc] - m2_qn * ey[cc] - nsum * eps_margin;
            if (!(lb >= local_thr)) {
                const size_t j = j0 + cc;
                const float exact =
                        fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
                if (exact < local_thr) {
                    push_ivf_hit_bounded_dir<false>(
                            hq, exact, ids[j], heap_built, local_thr);
                    vtq = _mm512_set1_ps(local_thr);
                }
            }
        }
    }
    for (; c < nr; ++c) {
        const float nsum = qm.norm2 + yn2[c];
        const float lb = nsum + c_off * sy[c] +
                (m2_sx * sy[c]) * static_cast<float>(dot_row[c]) -
                m2_ex * yn[c] - m2_qn * ey[c] - nsum * eps_margin;
        if (!(lb >= local_thr)) {
            const size_t j = j0 + c;
            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(xq, y + j * d, d);
            if (exact < local_thr) {
                push_ivf_hit_bounded_dir<false>(
                        hq, exact, ids[j], heap_built, local_thr);
            }
        }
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
