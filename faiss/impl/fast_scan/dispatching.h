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

        const uint8_t* aux_base = list_codes_ptr +
                (idx_base / 32) * full_block_size + packed_block_size;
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

} // namespace faiss
