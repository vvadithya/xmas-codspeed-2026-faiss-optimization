/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Portions Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/**
 * @file dispatching.h
 * @brief Per-SIMD TU dispatch template for fast scan.
 *
 * This header is included once per SIMD TU with THE_LEVEL_TO_DISPATCH
 * set to the desired SIMDLevel. It provides:
 *   - ScannerMixIn: wraps a handler + calls kernel at the TU's SIMD level
 *   - make_fast_scan_scanner_impl<SL>: factory specialization
 *
 * Usage (in a per-SIMD .cpp file):
 *   #define THE_LEVEL_TO_DISPATCH SIMDLevel::AVX2
 *   #include <faiss/impl/fast_scan/dispatching.h>
 *
 * Kernel helpers come from accumulate_loops.h (search_1 multi-BB path and
 * SIMD-level-selected QBS path) and accumulate_loops_512.h (QBS 512-bit path,
 * AVX512 TU only).
 */

#ifndef THE_LEVEL_TO_DISPATCH
#error "Define THE_LEVEL_TO_DISPATCH before including this header"
#endif

#include <algorithm>
#include <bit>
#include <memory>
#include <type_traits>

#include <faiss/impl/fast_scan/accumulate_loops.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/rabitq_simd.h>
#include <faiss/utils/simd_levels.h>

#if FAISS_SIMD_TU(AVX512)
#include <faiss/impl/fast_scan/accumulate_loops_512.h>
#endif

namespace faiss {

using namespace simd_result_handlers;

/***************************************************************
 * ScannerMixIn: wraps a concrete handler + calls accumulation
 * kernels. Lives behind the virtual FastScanCodeScanner interface
 * so callers don't need to know the handler type.
 ***************************************************************/

// SIMDLevel SL = THE_LEVEL_TO_DISPATCH added to make the mangled
// symbol name unique per translation unit.
template <class Handler, SIMDLevel SL = THE_LEVEL_TO_DISPATCH>
struct ScannerMixIn : FastScanCodeScanner {
    Handler handler_;

    template <typename... Args>
    explicit ScannerMixIn(Args&&... args)
            : handler_(std::forward<Args>(args)...) {}

    SIMDResultHandlerToFloat* handler() override {
        return &handler_;
    }

    void accumulate_loop(
            int nq,
            size_t nb,
            int bbs,
            int nsq,
            const uint8_t* codes,
            const uint8_t* LUT,
            int pq2x4_scale,
            size_t block_stride) override {
        if (pq2x4_scale) {
            NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
            pq4_accumulate_loop_fixed_scaler<THE_LEVEL_TO_DISPATCH>(
                    nq,
                    nb,
                    bbs,
                    nsq,
                    codes,
                    LUT,
                    handler_,
                    scaler,
                    block_stride);
        } else {
            DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
            pq4_accumulate_loop_fixed_scaler<THE_LEVEL_TO_DISPATCH>(
                    nq,
                    nb,
                    bbs,
                    nsq,
                    codes,
                    LUT,
                    handler_,
                    dummy,
                    block_stride);
        }
    }

    void accumulate_loop_qbs(
            int qbs,
            size_t nb,
            int nsq,
            const uint8_t* codes,
            const uint8_t* LUT,
            int pq2x4_scale,
            size_t block_stride) override {
#if FAISS_SIMD_TU(AVX512)
        constexpr bool use_avx512_qbs =
                (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
                 THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR);
#else
        constexpr bool use_avx512_qbs = false;
#endif
        if constexpr (use_avx512_qbs) {
            // Zen 4 runs 512-bit ops on a 256-bit datapath, so the 512-bit QBS
            // kernel is slower there; use the AVX2 kernel.
            if (SIMDConfig::avx512_split) {
                // THE_LEVEL_TO_DISPATCH scalers give these AVX2-loop
                // instantiations symbol names that the AVX2 TU does not emit.
                if (pq2x4_scale) {
                    NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
                    pq4_accumulate_loop_qbs_fixed_scaler_simd<SIMDLevel::AVX2>(
                            qbs,
                            nb,
                            nsq,
                            codes,
                            LUT,
                            handler_,
                            scaler,
                            block_stride);
                } else {
                    DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
                    pq4_accumulate_loop_qbs_fixed_scaler_simd<SIMDLevel::AVX2>(
                            qbs,
                            nb,
                            nsq,
                            codes,
                            LUT,
                            handler_,
                            dummy,
                            block_stride);
                }
            } else if (pq2x4_scale) {
                // Use 512-bit QBS kernels with properly-leveled scalers.
                NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
                pq4_accumulate_loop_qbs_fixed_scaler_512(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        scaler,
                        block_stride);
            } else {
                DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
                pq4_accumulate_loop_qbs_fixed_scaler_512(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        dummy,
                        block_stride);
            }
        } else {
            if (pq2x4_scale) {
                NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
                pq4_accumulate_loop_qbs_fixed_scaler_simd<
                        THE_LEVEL_TO_DISPATCH>(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        scaler,
                        block_stride);
            } else {
                DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
                pq4_accumulate_loop_qbs_fixed_scaler_simd<
                        THE_LEVEL_TO_DISPATCH>(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        dummy,
                        block_stride);
            }
        }
    }
};

/***************************************************************
 * Factory specialization for this SIMD level.
 *
 * Combinatorial dispatch: is_max × with_id_map × handler type
 *   k == 1:  SingleResultHandler
 *   impl even: HeapHandler
 *   impl odd:  ReservoirHandler (capacity = 2*k)
 ***************************************************************/

template <>
std::unique_ptr<FastScanCodeScanner> make_fast_scan_scanner_impl<
        THE_LEVEL_TO_DISPATCH>(
        bool is_max,
        int impl,
        size_t nq,
        size_t ntotal,
        int64_t k,
        float* distances,
        int64_t* ids,
        const IDSelector* sel,
        bool with_id_map) {
    // Helper lambda: given comparator C and with_id_map W, select handler
    auto make = [&]<class C, bool W>() -> std::unique_ptr<FastScanCodeScanner> {
        if (k == 1) {
            using H = SingleResultHandler<C, W, THE_LEVEL_TO_DISPATCH>;
            return std::make_unique<ScannerMixIn<H>>(
                    nq, ntotal, distances, ids, sel);
        } else if (impl % 2 == 0) {
            using H = HeapHandler<C, W, THE_LEVEL_TO_DISPATCH>;
            return std::make_unique<ScannerMixIn<H>>(
                    nq, ntotal, k, distances, ids, sel);
        } else {
            using H = ReservoirHandler<C, W, THE_LEVEL_TO_DISPATCH>;
            return std::make_unique<ScannerMixIn<H>>(
                    nq, ntotal, size_t(k), size_t(2 * k), distances, ids, sel);
        }
    };

    if (is_max) {
        if (with_id_map) {
            return make.template operator()<CMax<uint16_t, int64_t>, true>();
        } else {
            return make.template operator()<CMax<uint16_t, int>, false>();
        }
    } else {
        if (with_id_map) {
            return make.template operator()<CMin<uint16_t, int64_t>, true>();
        } else {
            return make.template operator()<CMin<uint16_t, int>, false>();
        }
    }
}

/***************************************************************
 * Range search scanner factories.
 ***************************************************************/

template <>
std::unique_ptr<FastScanCodeScanner> make_range_scanner_impl<
        THE_LEVEL_TO_DISPATCH>(
        bool is_max,
        RangeSearchResult& rres,
        float radius,
        size_t ntotal,
        const IDSelector* sel) {
    if (is_max) {
        using C = CMax<uint16_t, int64_t>;
        return std::make_unique<
                ScannerMixIn<RangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                rres, radius, ntotal, sel);
    } else {
        using C = CMin<uint16_t, int64_t>;
        return std::make_unique<
                ScannerMixIn<RangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                rres, radius, ntotal, sel);
    }
}

template <>
std::unique_ptr<FastScanCodeScanner> make_partial_range_scanner_impl<
        THE_LEVEL_TO_DISPATCH>(
        bool is_max,
        RangeSearchPartialResult& pres,
        float radius,
        size_t ntotal,
        size_t q0,
        size_t q1,
        const IDSelector* sel) {
    if (is_max) {
        using C = CMax<uint16_t, int64_t>;
        return std::make_unique<ScannerMixIn<
                PartialRangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                pres, radius, ntotal, q0, q1, sel);
    } else {
        using C = CMin<uint16_t, int64_t>;
        return std::make_unique<ScannerMixIn<
                PartialRangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                pres, radius, ntotal, q0, q1, sel);
    }
}

/***************************************************************
 * Zero-allocation list-major FastScan kernels (bbs == 32).
 ***************************************************************/

namespace {

template <bool IsMax>
struct SingleQueryDirectU16Handler {
    size_t ntotal = 0;
    size_t j0 = 0;
    const int64_t* ids_ptr = nullptr;
    int k = 0;
    uint16_t* h_dis = nullptr;
    int64_t* h_ids = nullptr;

    void set_block_origin(size_t /*i0*/, size_t j0_in) {
        j0 = j0_in;
    }

    template <typename Simd16>
    void handle(size_t /*q*/, size_t b, Simd16 d0, Simd16 d1) {
        const Simd16 thr16(h_dis[0]);
        uint32_t mask = IsMax ? ~cmp_ge32(d0, d1, thr16)
                              : ~cmp_le32(d0, d1, thr16);
        if (mask == 0) {
            return;
        }
        const uint64_t idx = j0 + b * 32;
        if (idx + 32 > ntotal) {
            if (idx >= ntotal) {
                return;
            }
            const int nbit = static_cast<int>(ntotal - idx);
            mask &= (uint32_t(1) << nbit) - 1;
            if (mask == 0) {
                return;
            }
        }
        ALIGNED(32) uint16_t d32tab[32];
        d0.store(d32tab);
        d1.store(d32tab + 16);

        using C = std::conditional_t<
                IsMax,
                CMax<uint16_t, int64_t>,
                CMin<uint16_t, int64_t>>;
        if (k == 1) {
            uint16_t best_d = h_dis[0];
            int64_t best_id = h_ids[0];
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint16_t d = d32tab[j];
                if (C::cmp(best_d, d)) {
                    best_d = d;
                    best_id = ids_ptr[idx + j];
                }
            }
            h_dis[0] = best_d;
            h_ids[0] = best_id;
        } else {
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint16_t d = d32tab[j];
                if (C::cmp(h_dis[0], d)) {
                    heap_replace_top<C>(
                            k, h_dis, h_ids, d, ids_ptr[idx + j]);
                }
            }
        }
    }
};

template <bool IsMax>
struct ListMajorU16Handler {
    size_t ntotal = 0;
    size_t j0 = 0;
    const uint16_t* dbias = nullptr;
    int k = 0;
    uint16_t* local_heap_dis = nullptr;
    uint32_t* local_heap_pos = nullptr;
    uint32_t* local_n_pushed = nullptr;

    void set_block_origin(size_t /*i0*/, size_t j0_in) {
        j0 = j0_in;
    }

    template <typename Simd16>
    void handle(size_t q, size_t b, Simd16 d0, Simd16 d1) {
        if (dbias) {
            Simd16 b16(dbias[q]);
            d0 += b16;
            d1 += b16;
        }
        uint16_t* const h_dis = local_heap_dis + q * static_cast<size_t>(k);
        const Simd16 thr16(h_dis[0]);
        uint32_t mask = IsMax ? ~cmp_ge32(d0, d1, thr16)
                              : ~cmp_le32(d0, d1, thr16);
        if (mask == 0) {
            return;
        }
        const uint64_t idx = j0 + b * 32;
        if (idx + 32 > ntotal) {
            if (idx >= ntotal) {
                return;
            }
            const int nbit = static_cast<int>(ntotal - idx);
            mask &= (uint32_t(1) << nbit) - 1;
            if (mask == 0) {
                return;
            }
        }
        ALIGNED(32) uint16_t d32tab[32];
        d0.store(d32tab);
        d1.store(d32tab + 16);

        uint32_t* const h_pos = local_heap_pos + q * static_cast<size_t>(k);
        using C = std::conditional_t<
                IsMax,
                CMax<uint16_t, uint32_t>,
                CMin<uint16_t, uint32_t>>;
        if (k == 1) {
            uint16_t best_d = h_dis[0];
            uint32_t best_p = h_pos[0];
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint16_t d = d32tab[j];
                if (C::cmp(best_d, d)) {
                    best_d = d;
                    best_p = static_cast<uint32_t>(idx + j);
                    local_n_pushed[q] = 1;
                }
            }
            h_dis[0] = best_d;
            h_pos[0] = best_p;
        } else {
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint16_t d = d32tab[j];
                if (C::cmp(h_dis[0], d)) {
                    if (local_n_pushed[q] == 0) {
                        std::fill_n(h_dis + 1, k - 1, h_dis[0]);
                        std::fill_n(
                                h_pos, k, std::numeric_limits<uint32_t>::max());
                    }
                    heap_replace_top<C>(
                            k,
                            h_dis,
                            h_pos,
                            d,
                            static_cast<uint32_t>(idx + j));
                    local_n_pushed[q]++;
                }
            }
        }
    }
};

template <SIMDLevel EvalSL>
struct ListMajorRaBitQ1L2Handler {
    size_t ntotal = 0;
    size_t j0 = 0;
    const uint8_t* list_codes_ptr = nullptr;
    size_t packed_block_size = 0;
    size_t full_block_size = 0;
    const float* one_a = nullptr;
    const float* bias = nullptr;
    const float* c34 = nullptr;
    const float* qr_to_c = nullptr;
    int k = 0;
    float* local_heap_dis = nullptr;
    uint32_t* local_heap_pos = nullptr;
    uint32_t* local_n_pushed = nullptr;
    const float* flat_aux = nullptr;

    void set_block_origin(size_t /*i0*/, size_t j0_in) {
        j0 = j0_in;
    }

    template <typename Simd16>
    void handle(size_t q, size_t b, Simd16 d0, Simd16 d1) {
        const uint64_t idx_base = j0 + b * 32;
        if (idx_base >= ntotal) {
            return;
        }
        const size_t max_pos = std::min<size_t>(32, ntotal - idx_base);
        ALIGNED(32) uint16_t d32tab[32];
        d0.store(d32tab);
        d1.store(d32tab + 16);

        const uint8_t* aux_base = flat_aux
                ? reinterpret_cast<const uint8_t*>(flat_aux + 2 * idx_base)
                : (list_codes_ptr + (idx_base / 32) * full_block_size +
                   packed_block_size);
        float* const h_dis = local_heap_dis + q * static_cast<size_t>(k);
        float hit_dis[32];
        uint8_t hit_idx[32];
        const int nhits = rabitq::rabitq_fs_eval_32_l2<EvalSL>(
                d32tab,
                aux_base,
                max_pos,
                one_a[q],
                bias[q],
                c34[q],
                qr_to_c[q],
                h_dis[0],
                hit_dis,
                hit_idx);
        if (nhits == 0) {
            return;
        }
        uint32_t* const h_pos = local_heap_pos + q * static_cast<size_t>(k);
        if (k == 1) {
            float best_d = h_dis[0];
            uint32_t best_p = h_pos[0];
            for (int h = 0; h < nhits; ++h) {
                if (hit_dis[h] < best_d) {
                    best_d = hit_dis[h];
                    best_p = static_cast<uint32_t>(idx_base + hit_idx[h]);
                    local_n_pushed[q] = 1;
                }
            }
            h_dis[0] = best_d;
            h_pos[0] = best_p;
        } else {
            for (int h = 0; h < nhits; ++h) {
                const float ad = hit_dis[h];
                if (ad < h_dis[0]) {
                    if (local_n_pushed[q] == 0) {
                        std::fill_n(h_dis + 1, k - 1, h_dis[0]);
                        std::fill_n(
                                h_pos, k, std::numeric_limits<uint32_t>::max());
                    }
                    heap_replace_top<CMax<float, uint32_t>>(
                            k,
                            h_dis,
                            h_pos,
                            ad,
                            static_cast<uint32_t>(idx_base + hit_idx[h]));
                    local_n_pushed[q]++;
                }
            }
        }
    }
};

template <class Handler>
void run_qbs_list_major(
        int qbs,
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        int pq2x4_scale,
        size_t block_stride,
        Handler& handler) {
#if FAISS_SIMD_TU(AVX512)
    constexpr bool use_avx512_qbs =
            (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
             THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR);
#else
    constexpr bool use_avx512_qbs = false;
#endif
    if constexpr (use_avx512_qbs) {
        if (SIMDConfig::avx512_split) {
            if (pq2x4_scale) {
                NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
                pq4_accumulate_loop_qbs_fixed_scaler_simd<SIMDLevel::AVX2>(
                        qbs, nb, nsq, codes, LUT, handler, scaler, block_stride);
            } else {
                DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
                pq4_accumulate_loop_qbs_fixed_scaler_simd<SIMDLevel::AVX2>(
                        qbs, nb, nsq, codes, LUT, handler, dummy, block_stride);
            }
        } else if (pq2x4_scale) {
            NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
            pq4_accumulate_loop_qbs_fixed_scaler_512(
                    qbs, nb, nsq, codes, LUT, handler, scaler, block_stride);
        } else {
#if FAISS_SIMD_TU(AVX512)
            // Zen 5 NQ<=6 64B single-load path: repack LUT chunks into 64B
            // (4-SQ) contiguous blocks per query in L1D, then scan up to 6
            // queries per pass (2x fewer codes reads + 3x fewer LUT load uops).
            if ((nsq & 3) == 0 && nb >= 64) {
                int chunks[8];
                int nchunks = 0;
                int nq_tot = 0;
                int qi = qbs;
                while (qi && nchunks < 8) {
                    int c = qi & 15;
                    qi >>= 4;
                    chunks[nchunks++] = c;
                    nq_tot += c;
                }
                if (qi == 0 && nq_tot >= 2 && nq_tot <= 12) {
                    const int nsq4 = nsq >> 2;
                    static thread_local std::vector<uint8_t> tls_lut64;
                    const size_t need =
                            static_cast<size_t>(nq_tot) * nsq * 16 + 64;
                    if (tls_lut64.size() < need) {
                        tls_lut64.resize(need);
                    }
                    uint8_t* lut64_base = reinterpret_cast<uint8_t*>(
                            (reinterpret_cast<uintptr_t>(tls_lut64.data()) +
                             63) &
                            ~uintptr_t(63));

                    // Build per-query pointers into the 32B-packed input LUT.
                    const uint8_t* q_chunk_base[12];
                    int q_chunk_nq[12];
                    int q_in_chunk[12];
                    int q_cur = 0;
                    const uint8_t* lut_ptr = LUT;
                    for (int ci = 0; ci < nchunks; ++ci) {
                        const int nc = chunks[ci];
                        for (int u = 0; u < nc; ++u) {
                            q_chunk_base[q_cur] = lut_ptr;
                            q_chunk_nq[q_cur] = nc;
                            q_in_chunk[q_cur] = u;
                            q_cur++;
                        }
                        lut_ptr += static_cast<size_t>(nc) * nsq * 16;
                    }

                    const int g0 = std::min(6, nq_tot);
                    const int g1 = nq_tot - g0;
                    auto pack_group = [&](int q_start, int g, uint8_t* dst) {
                        for (int s4 = 0; s4 < nsq4; ++s4) {
                            const size_t s2_a = static_cast<size_t>(s4) * 2;
                            const size_t s2_b = s2_a + 1;
                            uint8_t* d_grp =
                                    dst + static_cast<size_t>(s4) * g * 64;
                            for (int u = 0; u < g; ++u) {
                                const int qid = q_start + u;
                                const uint8_t* cb = q_chunk_base[qid];
                                const size_t stride32 =
                                        static_cast<size_t>(q_chunk_nq[qid]) *
                                        32;
                                const size_t qoff32 =
                                        static_cast<size_t>(q_in_chunk[qid]) *
                                        32;
                                memcpy(d_grp + u * 64,
                                       cb + s2_a * stride32 + qoff32,
                                       32);
                                memcpy(d_grp + u * 64 + 32,
                                       cb + s2_b * stride32 + qoff32,
                                       32);
                            }
                        }
                    };

                    uint8_t* lut64_0 = lut64_base;
                    uint8_t* lut64_1 =
                            lut64_base + static_cast<size_t>(g0) * nsq * 16;
                    pack_group(0, g0, lut64_0);
                    if (g1 > 0) {
                        pack_group(g0, g1, lut64_1);
                    }

                    auto dispatch_64b = [&](int g,
                                            const uint8_t* block_codes,
                                            const uint8_t* lut_g,
                                            size_t q_off) {
                        switch (g) {
                            case 1:
                                kernel_accumulate_block_avx512_64b<1>(
                                        nsq, block_codes, lut_g, q_off, handler);
                                break;
                            case 2:
                                kernel_accumulate_block_avx512_64b<2>(
                                        nsq, block_codes, lut_g, q_off, handler);
                                break;
                            case 3:
                                kernel_accumulate_block_avx512_64b<3>(
                                        nsq, block_codes, lut_g, q_off, handler);
                                break;
                            case 4:
                                kernel_accumulate_block_avx512_64b<4>(
                                        nsq, block_codes, lut_g, q_off, handler);
                                break;
                            case 5:
                                kernel_accumulate_block_avx512_64b<5>(
                                        nsq, block_codes, lut_g, q_off, handler);
                                break;
                            case 6:
                                kernel_accumulate_block_avx512_64b<6>(
                                        nsq, block_codes, lut_g, q_off, handler);
                                break;
                        }
                    };

                    const uint8_t* c_ptr = codes;
                    for (size_t j0 = 0; j0 < nb; j0 += 32) {
                        handler.set_block_origin(0, j0);
                        dispatch_64b(g0, c_ptr, lut64_0, 0);
                        if (g1 > 0) {
                            dispatch_64b(
                                    g1, c_ptr, lut64_1, static_cast<size_t>(g0));
                        }
                        c_ptr += block_stride;
                    }
                    return;
                }
            }
#endif
            DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
            pq4_accumulate_loop_qbs_fixed_scaler_512(
                    qbs, nb, nsq, codes, LUT, handler, dummy, block_stride);
        }
    } else {
        if (pq2x4_scale) {
            NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
            pq4_accumulate_loop_qbs_fixed_scaler_simd<THE_LEVEL_TO_DISPATCH>(
                    qbs, nb, nsq, codes, LUT, handler, scaler, block_stride);
        } else {
            DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
            pq4_accumulate_loop_qbs_fixed_scaler_simd<THE_LEVEL_TO_DISPATCH>(
                    qbs, nb, nsq, codes, LUT, handler, dummy, block_stride);
        }
    }
}

} // namespace

template <>
void pq4_scan_list_major_u16_impl<THE_LEVEL_TO_DISPATCH>(
        int qbs,
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        int pq2x4_scale,
        size_t block_stride,
        bool is_max,
        const uint16_t* dbias,
        int k,
        uint16_t* local_heap_dis,
        uint32_t* local_heap_pos,
        uint32_t* local_n_pushed) {
    if (is_max) {
        ListMajorU16Handler<true> handler{
                nb,
                0,
                dbias,
                k,
                local_heap_dis,
                local_heap_pos,
                local_n_pushed};
        run_qbs_list_major(
                qbs, nb, nsq, codes, LUT, pq2x4_scale, block_stride, handler);
    } else {
        ListMajorU16Handler<false> handler{
                nb,
                0,
                dbias,
                k,
                local_heap_dis,
                local_heap_pos,
                local_n_pushed};
        run_qbs_list_major(
                qbs, nb, nsq, codes, LUT, pq2x4_scale, block_stride, handler);
    }
}

template <>
void pq4_scan_list_major_rabitq1_l2_impl<THE_LEVEL_TO_DISPATCH>(
        int qbs,
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        size_t packed_block_size,
        size_t block_stride,
        const float* one_a,
        const float* bias,
        const float* c34,
        const float* qr_to_c,
        int k,
        float* local_heap_dis,
        uint32_t* local_heap_pos,
        uint32_t* local_n_pushed) {
    constexpr SIMDLevel eval_sl =
            (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
             THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR)
            ? SIMDLevel::AVX512
            : (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX2 ? SIMDLevel::AVX2
                                                        : SIMDLevel::NONE);
    ListMajorRaBitQ1L2Handler<eval_sl> handler{
            nb,
            0,
            codes,
            packed_block_size,
            block_stride,
            one_a,
            bias,
            c34,
            qr_to_c,
            k,
            local_heap_dis,
            local_heap_pos,
            local_n_pushed};
    run_qbs_list_major(
            qbs, nb, nsq, codes, LUT, 0, block_stride, handler);
}

namespace {

#if FAISS_SIMD_TU(AVX2) || FAISS_SIMD_TU(AVX512)
// Zero-pack 256-bit (AVX2) 32B direct-pointer kernel (NQ = 1..3):
// reads 2 contiguous subquantizers (32B) directly from q_luts[q] + off,
// completely eliminating pq4_pack_LUT_qbs_q_map memory traffic!
FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <int NQ, class ResultHandler>
void kernel_accumulate_block_avx2_32b_ptrs(
        int nsq,
        const uint8_t* codes,
        const uint8_t* const* q_luts,
        size_t q_offset,
        ResultHandler& res) {
    using simd16uint16 = simd16uint16_tpl<SIMDLevel::AVX2>;
    using simd32uint8 = simd32uint8_tpl<SIMDLevel::AVX2>;

    static_assert(NQ >= 1 && NQ <= 3, "NQ must be in 1..3");
    simd16uint16 accu[NQ][4];
    const uint8_t* lp[NQ];
    for (int q = 0; q < NQ; q++) {
        accu[q][0].clear();
        accu[q][1].clear();
        accu[q][2].clear();
        accu[q][3].clear();
        lp[q] = q_luts[q];
    }

    const simd32uint8 mask(0xf);
    const size_t total_bytes = static_cast<size_t>(nsq) * 16;
    for (size_t off = 0; off < total_bytes; off += 32) {
        simd32uint8 c(codes);
        codes += 32;

        simd32uint8 clo = c & mask;
        simd32uint8 chi = simd32uint8(simd16uint16(c) >> 4) & mask;

        for (int q = 0; q < NQ; q++) {
            simd32uint8 lut(lp[q] + off);

            simd32uint8 res0 = lut.lookup_2_lanes(clo);
            simd32uint8 res1 = lut.lookup_2_lanes(chi);

            accu[q][0] += simd16uint16(res0);
            accu[q][1] += simd16uint16(res0) >> 8;
            accu[q][2] += simd16uint16(res1);
            accu[q][3] += simd16uint16(res1) >> 8;
        }
    }

    for (int q = 0; q < NQ; q++) {
        accu[q][0] -= accu[q][1] << 8;
        simd16uint16 dis0 = combine2x2(accu[q][0], accu[q][1]);
        accu[q][2] -= accu[q][3] << 8;
        simd16uint16 dis1 = combine2x2(accu[q][2], accu[q][3]);
        res.handle(q_offset + static_cast<size_t>(q), 0, dis0, dis1);
    }
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END
#endif

template <class Handler>
void run_ptrs_list_major(
        int nq,
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const uint8_t* const* q_luts,
        int pq2x4_scale,
        size_t block_stride,
        Handler& handler) {
    if (nq <= 0 || nb == 0) {
        return;
    }
#if FAISS_SIMD_TU(AVX512)
    constexpr bool use_avx512 =
            (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
             THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR);
    if constexpr (use_avx512) {
        if (!SIMDConfig::avx512_split && pq2x4_scale == 0 && (nsq & 3) == 0) {
            auto dispatch_64b = [&](int g,
                                    const uint8_t* block_codes,
                                    const uint8_t* const* luts_g,
                                    size_t q_off) {
                switch (g) {
                    case 1:
                        kernel_accumulate_block_avx512_64b_ptrs<1>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                    case 2:
                        kernel_accumulate_block_avx512_64b_ptrs<2>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                    case 3:
                        kernel_accumulate_block_avx512_64b_ptrs<3>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                    case 4:
                        kernel_accumulate_block_avx512_64b_ptrs<4>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                    case 5:
                        kernel_accumulate_block_avx512_64b_ptrs<5>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                    case 6:
                        kernel_accumulate_block_avx512_64b_ptrs<6>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                }
            };
            const uint8_t* c_ptr = codes;
            if (nq == 1) {
                const uint8_t* const lut0 = q_luts[0];
                size_t j0 = 0;
                for (; j0 + 32 < nb; j0 += 64) {
                    handler.set_block_origin(0, j0);
                    kernel_accumulate_2blocks_avx512_64b_1q(
                            nsq, c_ptr, c_ptr + block_stride, lut0, 0, handler);
                    c_ptr += 2 * block_stride;
                }
                if (j0 < nb) {
                    handler.set_block_origin(0, j0);
                    kernel_accumulate_block_avx512_64b_ptrs<1>(
                            nsq, c_ptr, q_luts, 0, handler);
                }
                return;
            }
            for (size_t j0 = 0; j0 < nb; j0 += 32) {
                handler.set_block_origin(0, j0);
                for (int q0 = 0; q0 < nq; q0 += 6) {
                    const int g = std::min(6, nq - q0);
                    dispatch_64b(g, c_ptr, q_luts + q0, static_cast<size_t>(q0));
                }
                c_ptr += block_stride;
            }
            return;
        }
    }
#endif
#if FAISS_SIMD_TU(AVX2) || FAISS_SIMD_TU(AVX512)
    constexpr bool use_avx2 =
            (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX2 ||
             THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
             THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR);
    if constexpr (use_avx2) {
        if (pq2x4_scale == 0 && (nsq & 1) == 0) {
            auto dispatch_32b = [&](int g,
                                    const uint8_t* block_codes,
                                    const uint8_t* const* luts_g,
                                    size_t q_off) {
                switch (g) {
                    case 1:
                        kernel_accumulate_block_avx2_32b_ptrs<1>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                    case 2:
                        kernel_accumulate_block_avx2_32b_ptrs<2>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                    case 3:
                        kernel_accumulate_block_avx2_32b_ptrs<3>(
                                nsq, block_codes, luts_g, q_off, handler);
                        break;
                }
            };
            const uint8_t* c_ptr = codes;
            for (size_t j0 = 0; j0 < nb; j0 += 32) {
                handler.set_block_origin(0, j0);
                for (int q0 = 0; q0 < nq; q0 += 3) {
                    const int g = std::min(3, nq - q0);
                    dispatch_32b(g, c_ptr, q_luts + q0, static_cast<size_t>(q0));
                }
                c_ptr += block_stride;
            }
            return;
        }
    }
#endif
    // Fallback for pq2x4_scale != 0 or non-x86 SIMD levels: pack into TLS LUT.
    static thread_local AlignedTable<uint8_t> tls_unpacked;
    static thread_local AlignedTable<uint8_t> tls_packed;
    const size_t dim12 = static_cast<size_t>(nsq) * 16;
    tls_unpacked.keep_capacity = true;
    tls_unpacked.resize(static_cast<size_t>(nq) * dim12);
    tls_packed.keep_capacity = true;
    tls_packed.resize(static_cast<size_t>(nq) * dim12);
    for (int q = 0; q < nq; ++q) {
        memcpy(tls_unpacked.get() + static_cast<size_t>(q) * dim12,
               q_luts[q],
               dim12);
    }
    const int qbs = pq4_preferred_qbs(nq);
    pq4_pack_LUT_qbs(qbs, nsq, tls_unpacked.get(), tls_packed.get());
    run_qbs_list_major(
            qbs, nb, nsq, codes, tls_packed.get(), pq2x4_scale, block_stride, handler);
}

} // namespace

template <>
void pq4_scan_list_major_u16_ptrs_impl<THE_LEVEL_TO_DISPATCH>(
        int nq,
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const uint8_t* const* q_luts,
        int pq2x4_scale,
        size_t block_stride,
        bool is_max,
        const uint16_t* dbias,
        int k,
        uint16_t* local_heap_dis,
        uint32_t* local_heap_pos,
        uint32_t* local_n_pushed) {
    if (is_max) {
        ListMajorU16Handler<true> handler{
                nb,
                0,
                dbias,
                k,
                local_heap_dis,
                local_heap_pos,
                local_n_pushed};
        run_ptrs_list_major(
                nq, nb, nsq, codes, q_luts, pq2x4_scale, block_stride, handler);
    } else {
        ListMajorU16Handler<false> handler{
                nb,
                0,
                dbias,
                k,
                local_heap_dis,
                local_heap_pos,
                local_n_pushed};
        run_ptrs_list_major(
                nq, nb, nsq, codes, q_luts, pq2x4_scale, block_stride, handler);
    }
}

template <>
void pq4_scan_list_major_rabitq1_l2_ptrs_impl<THE_LEVEL_TO_DISPATCH>(
        int nq,
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const uint8_t* const* q_luts,
        size_t packed_block_size,
        size_t block_stride,
        const float* one_a,
        const float* bias,
        const float* c34,
        const float* qr_to_c,
        int k,
        float* local_heap_dis,
        uint32_t* local_heap_pos,
        uint32_t* local_n_pushed,
        const float* flat_aux) {
    constexpr SIMDLevel eval_sl =
            (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
             THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR)
            ? SIMDLevel::AVX512
            : (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX2 ? SIMDLevel::AVX2
                                                        : SIMDLevel::NONE);
    ListMajorRaBitQ1L2Handler<eval_sl> handler{
            nb,
            0,
            codes,
            packed_block_size,
            block_stride,
            one_a,
            bias,
            c34,
            qr_to_c,
            k,
            local_heap_dis,
            local_heap_pos,
            local_n_pushed,
            flat_aux};
    run_ptrs_list_major(
            nq, nb, nsq, codes, q_luts, 0, block_stride, handler);
}

struct FlatU16OutHandler {
    size_t ntotal = 0;
    size_t j0 = 0;
    uint16_t* out = nullptr;

    void set_block_origin(size_t /*i0*/, size_t j0_in) {
        j0 = j0_in;
    }

    template <typename Simd16>
    void handle(size_t /*q*/, size_t b, Simd16 d0, Simd16 d1) {
        const uint64_t idx = j0 + b * 32;
        if (idx >= ntotal) {
            return;
        }
        ALIGNED(32) uint16_t tmp[32];
        d0.store(tmp);
        d1.store(tmp + 16);
        const size_t cnt = std::min<size_t>(32, ntotal - idx);
        std::memcpy(out + idx, tmp, cnt * sizeof(uint16_t));
    }
};

template <>
void pq4_scan_1q_u16_list_impl<THE_LEVEL_TO_DISPATCH>(
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const uint8_t* lut,
        size_t block_stride,
        uint16_t* u16_out) {
    FlatU16OutHandler handler{nb, 0, u16_out};
    run_ptrs_list_major(1, nb, nsq, codes, &lut, 0, block_stride, handler);
}

template <>
void pq4_scan_single_query_u16_impl<THE_LEVEL_TO_DISPATCH>(
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const int64_t* ids_ptr,
        const uint8_t* lut,
        int pq2x4_scale,
        size_t block_stride,
        bool is_max,
        int k,
        uint16_t* h_dis,
        int64_t* h_ids) {
    if (is_max) {
        SingleQueryDirectU16Handler<true> handler{
                nb, 0, ids_ptr, k, h_dis, h_ids};
        run_ptrs_list_major(
                1, nb, nsq, codes, &lut, pq2x4_scale, block_stride, handler);
    } else {
        SingleQueryDirectU16Handler<false> handler{
                nb, 0, ids_ptr, k, h_dis, h_ids};
        run_ptrs_list_major(
                1, nb, nsq, codes, &lut, pq2x4_scale, block_stride, handler);
    }
}

namespace {

template <SIMDLevel EvalSL>
struct SingleQueryDirectRaBitQ1L2Handler {
    size_t ntotal = 0;
    size_t j0 = 0;
    const uint8_t* list_codes_ptr = nullptr;
    const int64_t* ids_ptr = nullptr;
    size_t packed_block_size = 0;
    size_t full_block_size = 0;
    float one_a = 0.0f;
    float bias = 0.0f;
    float c34 = 0.0f;
    float qr_to_c = 0.0f;
    int k = 0;
    float* h_dis = nullptr;
    int64_t* h_ids = nullptr;
    const float* flat_aux = nullptr;

    void set_block_origin(size_t /*i0*/, size_t j0_in) {
        j0 = j0_in;
    }

    template <typename Simd16>
    void handle(size_t /*q*/, size_t b, Simd16 d0, Simd16 d1) {
        const uint64_t idx_base = j0 + b * 32;
        if (idx_base >= ntotal) {
            return;
        }
        const size_t max_pos = std::min<size_t>(32, ntotal - idx_base);
        ALIGNED(32) uint16_t d32tab[32];
        d0.store(d32tab);
        d1.store(d32tab + 16);

        const uint8_t* aux_base = flat_aux
                ? reinterpret_cast<const uint8_t*>(flat_aux + 2 * idx_base)
                : (list_codes_ptr + (idx_base / 32) * full_block_size +
                   packed_block_size);
        float hit_dis[32];
        uint8_t hit_idx[32];
        const int nhits = rabitq::rabitq_fs_eval_32_l2<EvalSL>(
                d32tab,
                aux_base,
                max_pos,
                one_a,
                bias,
                c34,
                qr_to_c,
                h_dis[0],
                hit_dis,
                hit_idx);
        if (nhits == 0) {
            return;
        }
        if (k == 1) {
            float best_d = h_dis[0];
            int64_t best_id = h_ids[0];
            for (int h = 0; h < nhits; ++h) {
                if (hit_dis[h] < best_d) {
                    const int64_t rid = ids_ptr[idx_base + hit_idx[h]];
                    if (rid >= 0) {
                        best_d = hit_dis[h];
                        best_id = rid;
                    }
                }
            }
            h_dis[0] = best_d;
            h_ids[0] = best_id;
        } else {
            for (int h = 0; h < nhits; ++h) {
                const float ad = hit_dis[h];
                if (ad < h_dis[0]) {
                    const int64_t rid = ids_ptr[idx_base + hit_idx[h]];
                    if (rid >= 0) {
                        heap_replace_top<CMax<float, int64_t>>(
                                k, h_dis, h_ids, ad, rid);
                    }
                }
            }
        }
    }
};

} // namespace

template <>
void pq4_scan_single_query_rabitq1_l2_impl<THE_LEVEL_TO_DISPATCH>(
        size_t nb,
        int nsq,
        const uint8_t* codes,
        const int64_t* ids_ptr,
        const uint8_t* lut,
        size_t packed_block_size,
        size_t block_stride,
        float one_a,
        float bias,
        float c34,
        float qr_to_c,
        int k,
        float* h_dis,
        int64_t* h_ids,
        const float* flat_aux) {
    constexpr SIMDLevel eval_sl =
            (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
             THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR)
            ? SIMDLevel::AVX512
            : (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX2 ? SIMDLevel::AVX2
                                                        : SIMDLevel::NONE);
    SingleQueryDirectRaBitQ1L2Handler<eval_sl> handler{
            nb,
            0,
            codes,
            ids_ptr,
            packed_block_size,
            block_stride,
            one_a,
            bias,
            c34,
            qr_to_c,
            k,
            h_dis,
            h_ids,
            flat_aux};
    run_ptrs_list_major(1, nb, nsq, codes, &lut, 0, block_stride, handler);
}

} // namespace faiss
