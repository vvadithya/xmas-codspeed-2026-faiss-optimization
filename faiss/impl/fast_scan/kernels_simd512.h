/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/impl/platform_macros.h>
#include <faiss/impl/simdlib/simdlib_dispatch.h>
#include <faiss/utils/simd_levels.h>

#if FAISS_SIMD_TU(AVX512)

namespace faiss {

// NQ=1 specialization: processes 512-bit chunks aggressively.
// a special version for NQ=1.
// Despite the function being large in the text form, it compiles to a very
//    compact assembler code.
FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <class ResultHandler, class Scaler>
void kernel_accumulate_block_avx512_nq1(
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        ResultHandler& res,
        const Scaler& scaler) {
    // Explicit SIMD levels for DD mode where bare aliases resolve to NONE
    // (512-bit NONE types don't exist — empty primary templates).
    using simd32uint16 = simd32uint16_tpl<SIMDLevel::AVX512>;
    using simd64uint8 = simd64uint8_tpl<SIMDLevel::AVX512>;
    using simd16uint16 = simd16uint16_tpl<SIMDLevel::AVX2>;
    using simd32uint8 = simd32uint8_tpl<SIMDLevel::AVX2>;

    // NQ is kept in order to match the similarity to baseline function
    constexpr int NQ = 1;
    // distance accumulators. We can accept more for NQ=1
    // layout: accu[q][b]: distance accumulator for vectors 32*b..32*b+15
    simd32uint16 accu[NQ][4];
    // layout: accu[q][b]: distance accumulator for vectors 32*b+16..32*b+31
    simd32uint16 accu1[NQ][4];

    for (int q = 0; q < NQ; q++) {
        for (int b = 0; b < 4; b++) {
            accu[q][b].clear();
            accu1[q][b].clear();
        }
    }

    // process "nsq - scaler.nscale" part
    const int nsq_minus_nscale = nsq - scaler.nscale;
    const int nsq_minus_nscale_8 = (nsq_minus_nscale / 8) * 8;
    const int nsq_minus_nscale_4 = (nsq_minus_nscale / 4) * 4;

    // process in chunks of 8
    for (int sq = 0; sq < nsq_minus_nscale_8; sq += 8) {
        // prefetch
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 c1(codes);
        codes += 64;

        simd64uint8 mask(0xf);
        // shift op does not exist for int8...
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;
        simd64uint8 clo = c & mask;

        simd64uint8 c1hi = simd64uint8(simd32uint16(c1) >> 4) & mask;
        simd64uint8 c1lo = c1 & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd64uint8 lut(LUT);
            LUT += 64;

            {
                simd64uint8 res0 = lut.lookup_4_lanes(clo);
                simd64uint8 res1 = lut.lookup_4_lanes(chi);

                accu[q][0] += simd32uint16(res0);
                accu[q][1] += simd32uint16(res0) >> 8;

                accu[q][2] += simd32uint16(res1);
                accu[q][3] += simd32uint16(res1) >> 8;
            }
        }

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd64uint8 lut(LUT);
            LUT += 64;

            {
                simd64uint8 res0 = lut.lookup_4_lanes(c1lo);
                simd64uint8 res1 = lut.lookup_4_lanes(c1hi);

                accu1[q][0] += simd32uint16(res0);
                accu1[q][1] += simd32uint16(res0) >> 8;

                accu1[q][2] += simd32uint16(res1);
                accu1[q][3] += simd32uint16(res1) >> 8;
            }
        }
    }

    // process leftovers: a single chunk of size 4
    if (nsq_minus_nscale_8 != nsq_minus_nscale_4) {
        // prefetch
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 mask(0xf);
        // shift op does not exist for int8...
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;
        simd64uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd64uint8 lut(LUT);
            LUT += 64;

            simd64uint8 res0 = lut.lookup_4_lanes(clo);
            simd64uint8 res1 = lut.lookup_4_lanes(chi);

            accu[q][0] += simd32uint16(res0);
            accu[q][1] += simd32uint16(res0) >> 8;

            accu[q][2] += simd32uint16(res1);
            accu[q][3] += simd32uint16(res1) >> 8;
        }
    }

    // process leftovers: a single chunk of size 2
    if (nsq_minus_nscale_4 != nsq_minus_nscale) {
        // prefetch
        simd32uint8 c(codes);
        codes += 32;

        simd32uint8 mask(0xf);
        // shift op does not exist for int8...
        simd32uint8 chi = simd32uint8(simd16uint16(c) >> 4) & mask;
        simd32uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 2 quantizers
            simd32uint8 lut(LUT);
            LUT += 32;

            simd32uint8 res0 = lut.lookup_2_lanes(clo);
            simd32uint8 res1 = lut.lookup_2_lanes(chi);

            accu[q][0] += simd32uint16(simd16uint16(res0));
            accu[q][1] += simd32uint16(simd16uint16(res0) >> 8);

            accu[q][2] += simd32uint16(simd16uint16(res1));
            accu[q][3] += simd32uint16(simd16uint16(res1) >> 8);
        }
    }

    // process "sq" part
    const int nscale = scaler.nscale;
    const int nscale_8 = (nscale / 8) * 8;
    const int nscale_4 = (nscale / 4) * 4;

    // process in chunks of 8
    for (int sq = 0; sq < nscale_8; sq += 8) {
        // prefetch
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 c1(codes);
        codes += 64;

        simd64uint8 mask(0xf);
        // shift op does not exist for int8...
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;
        simd64uint8 clo = c & mask;

        simd64uint8 c1hi = simd64uint8(simd32uint16(c1) >> 4) & mask;
        simd64uint8 c1lo = c1 & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd64uint8 lut(LUT);
            LUT += 64;

            {
                simd64uint8 res0 = scaler.lookup(lut, clo);
                accu[q][0] += scaler.scale_lo(res0); // handle vectors 0..15
                accu[q][1] += scaler.scale_hi(res0); // handle vectors 16..31

                simd64uint8 res1 = scaler.lookup(lut, chi);
                accu[q][2] += scaler.scale_lo(res1); // handle vectors 32..47
                accu[q][3] += scaler.scale_hi(res1); //  handle vectors 48..63
            }
        }

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd64uint8 lut(LUT);
            LUT += 64;

            {
                simd64uint8 res0 = scaler.lookup(lut, c1lo);
                accu1[q][0] += scaler.scale_lo(res0); // handle vectors 0..7
                accu1[q][1] += scaler.scale_hi(res0); // handle vectors 8..15

                simd64uint8 res1 = scaler.lookup(lut, c1hi);
                accu1[q][2] += scaler.scale_lo(res1); // handle vectors 16..23
                accu1[q][3] += scaler.scale_hi(res1); //  handle vectors 24..31
            }
        }
    }

    // process leftovers: a single chunk of size 4
    if (nscale_8 != nscale_4) {
        // prefetch
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 mask(0xf);
        // shift op does not exist for int8...
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;
        simd64uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd64uint8 lut(LUT);
            LUT += 64;

            simd64uint8 res0 = scaler.lookup(lut, clo);
            accu[q][0] += scaler.scale_lo(res0); // handle vectors 0..15
            accu[q][1] += scaler.scale_hi(res0); // handle vectors 16..31

            simd64uint8 res1 = scaler.lookup(lut, chi);
            accu[q][2] += scaler.scale_lo(res1); // handle vectors 32..47
            accu[q][3] += scaler.scale_hi(res1); //  handle vectors 48..63
        }
    }

    // process leftovers: a single chunk of size 2
    if (nscale_4 != nscale) {
        // prefetch
        simd32uint8 c(codes);
        codes += 32;

        simd32uint8 mask(0xf);
        // shift op does not exist for int8...
        simd32uint8 chi = simd32uint8(simd16uint16(c) >> 4) & mask;
        simd32uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 2 quantizers
            simd32uint8 lut(LUT);
            LUT += 32;

            simd32uint8 res0 = scaler.lookup(lut, clo);
            accu[q][0] +=
                    simd32uint16(scaler.scale_lo(res0)); // handle vectors 0..7
            accu[q][1] +=
                    simd32uint16(scaler.scale_hi(res0)); // handle vectors 8..15

            simd32uint8 res1 = scaler.lookup(lut, chi);
            accu[q][2] += simd32uint16(
                    scaler.scale_lo(res1)); // handle vectors 16..23
            accu[q][3] += simd32uint16(
                    scaler.scale_hi(res1)); //  handle vectors 24..31
        }
    }

    for (int q = 0; q < NQ; q++) {
        for (int b = 0; b < 4; b++) {
            accu[q][b] += accu1[q][b];
        }
    }

    for (int q = 0; q < NQ; q++) {
        accu[q][0] -= accu[q][1] << 8;
        simd16uint16 dis0 = combine4x2(accu[q][0], accu[q][1]);
        accu[q][2] -= accu[q][3] << 8;
        simd16uint16 dis1 = combine4x2(accu[q][2], accu[q][3]);
        res.handle(q, 0, dis0, dis1);
    }
}

// general-purpose case
FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <int NQ, class ResultHandler, class Scaler>
void kernel_accumulate_block_avx512_nqx(
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        ResultHandler& res,
        const Scaler& scaler) {
    // Explicit SIMD levels for DD mode (see nq1 variant for explanation).
    using simd32uint16 = simd32uint16_tpl<SIMDLevel::AVX512>;
    using simd64uint8 = simd64uint8_tpl<SIMDLevel::AVX512>;
    using simd16uint16 = simd16uint16_tpl<SIMDLevel::AVX2>;
    using simd32uint8 = simd32uint8_tpl<SIMDLevel::AVX2>;

    // dummy alloc to keep the windows compiler happy
    constexpr int NQA = NQ > 0 ? NQ : 1;
    // distance accumulators
    // layout: accu[q][b]: distance accumulator for vectors 8*b..8*b+7
    simd32uint16 accu[NQA][4];

    for (int q = 0; q < NQ; q++) {
        for (int b = 0; b < 4; b++) {
            accu[q][b].clear();
        }
    }

    // process "nsq - scaler.nscale" part
    const int nsq_minus_nscale = nsq - scaler.nscale;
    const int nsq_minus_nscale_4 = (nsq_minus_nscale / 4) * 4;

    // process in chunks of 8
    for (int sq = 0; sq < nsq_minus_nscale_4; sq += 4) {
        // prefetch
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 mask(0xf);
        // shift op does not exist for int8...
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;
        simd64uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd32uint8 lut_a(LUT);
            simd32uint8 lut_b(LUT + NQ * 32);

            simd64uint8 lut(lut_a, lut_b);
            LUT += 32;

            {
                simd64uint8 res0 = lut.lookup_4_lanes(clo);
                simd64uint8 res1 = lut.lookup_4_lanes(chi);

                accu[q][0] += simd32uint16(res0);
                accu[q][1] += simd32uint16(res0) >> 8;

                accu[q][2] += simd32uint16(res1);
                accu[q][3] += simd32uint16(res1) >> 8;
            }
        }

        LUT += NQ * 32;
    }

    // process leftovers: a single chunk of size 2
    if (nsq_minus_nscale_4 != nsq_minus_nscale) {
        // prefetch
        simd32uint8 c(codes);
        codes += 32;

        simd32uint8 mask(0xf);
        // shift op does not exist for int8...
        simd32uint8 chi = simd32uint8(simd16uint16(c) >> 4) & mask;
        simd32uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 2 quantizers
            simd32uint8 lut(LUT);
            LUT += 32;

            simd32uint8 res0 = lut.lookup_2_lanes(clo);
            simd32uint8 res1 = lut.lookup_2_lanes(chi);

            accu[q][0] += simd32uint16(simd16uint16(res0));
            accu[q][1] += simd32uint16(simd16uint16(res0) >> 8);

            accu[q][2] += simd32uint16(simd16uint16(res1));
            accu[q][3] += simd32uint16(simd16uint16(res1) >> 8);
        }
    }

    // process "sq" part
    const int nscale = scaler.nscale;
    const int nscale_4 = (nscale / 4) * 4;

    // process in chunks of 4
    for (int sq = 0; sq < nscale_4; sq += 4) {
        // prefetch
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 mask(0xf);
        // shift op does not exist for int8...
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;
        simd64uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 4 quantizers
            simd32uint8 lut_a(LUT);
            simd32uint8 lut_b(LUT + NQ * 32);

            simd64uint8 lut(lut_a, lut_b);
            LUT += 32;

            {
                simd64uint8 res0 = scaler.lookup(lut, clo);
                accu[q][0] += scaler.scale_lo(res0); // handle vectors 0..7
                accu[q][1] += scaler.scale_hi(res0); // handle vectors 8..15

                simd64uint8 res1 = scaler.lookup(lut, chi);
                accu[q][2] += scaler.scale_lo(res1); // handle vectors 16..23
                accu[q][3] += scaler.scale_hi(res1); //  handle vectors 24..31
            }
        }

        LUT += NQ * 32;
    }

    // process leftovers: a single chunk of size 2
    if (nscale_4 != nscale) {
        // prefetch
        simd32uint8 c(codes);
        codes += 32;

        simd32uint8 mask(0xf);
        // shift op does not exist for int8...
        simd32uint8 chi = simd32uint8(simd16uint16(c) >> 4) & mask;
        simd32uint8 clo = c & mask;

        for (int q = 0; q < NQ; q++) {
            // load LUTs for 2 quantizers
            simd32uint8 lut(LUT);
            LUT += 32;

            simd32uint8 res0 = scaler.lookup(lut, clo);
            accu[q][0] +=
                    simd32uint16(scaler.scale_lo(res0)); // handle vectors 0..7
            accu[q][1] +=
                    simd32uint16(scaler.scale_hi(res0)); // handle vectors 8..15

            simd32uint8 res1 = scaler.lookup(lut, chi);
            accu[q][2] += simd32uint16(
                    scaler.scale_lo(res1)); // handle vectors 16..23
            accu[q][3] += simd32uint16(
                    scaler.scale_hi(res1)); //  handle vectors 24..31
        }
    }

    for (int q = 0; q < NQ; q++) {
        accu[q][0] -= accu[q][1] << 8;
        simd16uint16 dis0 = combine4x2(accu[q][0], accu[q][1]);
        accu[q][2] -= accu[q][3] << 8;
        simd16uint16 dis1 = combine4x2(accu[q][2], accu[q][3]);
        res.handle(q, 0, dis0, dis1);
    }
}

// Dispatcher: selects NQ=1 vs general case.
template <int NQ, class ResultHandler, class Scaler>
void pq4_kernel_qbs_512(
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        ResultHandler& res,
        const Scaler& scaler) {
    if constexpr (NQ == 1) {
        kernel_accumulate_block_avx512_nq1<ResultHandler, Scaler>(
                nsq, codes, LUT, res, scaler);
    } else {
        kernel_accumulate_block_avx512_nqx<NQ, ResultHandler, Scaler>(
                nsq, codes, LUT, res, scaler);
    }
}

// Zen 5 64-byte single-load AVX-512 FastScan kernel (NQ = 1..6, nsq % 4 == 0,
// DummyScaler). Packs 4 subquantizers (64B) contiguously per query in LUT64:
//   LUT64[(sq/4) * NQ * 64 + q * 64 + 0..63]
// Uses ONE vmovdqu64 per query per 4-SQ (3x fewer load/combine uops than the
// 2x32B+vinserti64x4 layout) and NQ=6 (24 accumulators + 7 temps = 31/32 ZMMs,
// zero spills, 2x fewer passes over codes for 12 queries!).
FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <int NQ, class ResultHandler>
void kernel_accumulate_block_avx512_64b(
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT64,
        size_t q_offset,
        ResultHandler& res) {
    using simd32uint16 = simd32uint16_tpl<SIMDLevel::AVX512>;
    using simd64uint8 = simd64uint8_tpl<SIMDLevel::AVX512>;
    using simd16uint16 = simd16uint16_tpl<SIMDLevel::AVX2>;

    static_assert(NQ >= 1 && NQ <= 6, "NQ must be in 1..6");
    simd32uint16 accu[NQ][4];
    for (int q = 0; q < NQ; q++) {
        accu[q][0].clear();
        accu[q][1].clear();
        accu[q][2].clear();
        accu[q][3].clear();
    }

    const simd64uint8 mask(0xf);
    for (int sq = 0; sq < nsq; sq += 4) {
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 clo = c & mask;
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;

        for (int q = 0; q < NQ; q++) {
            simd64uint8 lut(LUT64);
            LUT64 += 64;

            simd64uint8 res0 = lut.lookup_4_lanes(clo);
            simd64uint8 res1 = lut.lookup_4_lanes(chi);

            accu[q][0] += simd32uint16(res0);
            accu[q][1] += simd32uint16(res0) >> 8;
            accu[q][2] += simd32uint16(res1);
            accu[q][3] += simd32uint16(res1) >> 8;
        }
    }

    for (int q = 0; q < NQ; q++) {
        accu[q][0] -= accu[q][1] << 8;
        simd16uint16 dis0 = combine4x2(accu[q][0], accu[q][1]);
        accu[q][2] -= accu[q][3] << 8;
        simd16uint16 dis1 = combine4x2(accu[q][2], accu[q][3]);
        res.handle(q_offset + static_cast<size_t>(q), 0, dis0, dis1);
    }
}

// Zero-pack Zen 5 AVX-512 64B single-load kernel: reads directly from each
// query's unpacked nsq*16 LUT via q_luts[q] + sq*16 (eliminating ALL LUT
// repacking — 4 consecutive subquantizers are already contiguous in 64 bytes!).
template <int NQ, class ResultHandler>
void kernel_accumulate_block_avx512_64b_ptrs(
        int nsq,
        const uint8_t* codes,
        const uint8_t* const* q_luts,
        size_t q_offset,
        ResultHandler& res) {
    using simd32uint16 = simd32uint16_tpl<SIMDLevel::AVX512>;
    using simd64uint8 = simd64uint8_tpl<SIMDLevel::AVX512>;
    using simd16uint16 = simd16uint16_tpl<SIMDLevel::AVX2>;

    static_assert(NQ >= 1 && NQ <= 6, "NQ must be in 1..6");
    simd32uint16 accu[NQ][4];
    const uint8_t* lp[NQ];
    for (int q = 0; q < NQ; q++) {
        accu[q][0].clear();
        accu[q][1].clear();
        accu[q][2].clear();
        accu[q][3].clear();
        lp[q] = q_luts[q];
    }

    const simd64uint8 mask(0xf);
    const size_t total_bytes = static_cast<size_t>(nsq) * 16;
    for (size_t off = 0; off < total_bytes; off += 64) {
        simd64uint8 c(codes);
        codes += 64;

        simd64uint8 clo = c & mask;
        simd64uint8 chi = simd64uint8(simd32uint16(c) >> 4) & mask;

        for (int q = 0; q < NQ; q++) {
            simd64uint8 lut(lp[q] + off);

            simd64uint8 res0 = lut.lookup_4_lanes(clo);
            simd64uint8 res1 = lut.lookup_4_lanes(chi);

            accu[q][0] += simd32uint16(res0);
            accu[q][1] += simd32uint16(res0) >> 8;
            accu[q][2] += simd32uint16(res1);
            accu[q][3] += simd32uint16(res1) >> 8;
        }
    }

    for (int q = 0; q < NQ; q++) {
        accu[q][0] -= accu[q][1] << 8;
        simd16uint16 dis0 = combine4x2(accu[q][0], accu[q][1]);
        accu[q][2] -= accu[q][3] << 8;
        simd16uint16 dis1 = combine4x2(accu[q][2], accu[q][3]);
        res.handle(q_offset + static_cast<size_t>(q), 0, dis0, dis1);
    }
}

// 2-block (64-vector) NQ=1 Zen 5 AVX-512 64B kernel: loads each 64B LUT chunk
// once for both 32-vector blocks, doubling shuffle ILP and halving LUT loads.
template <class ResultHandler>
void kernel_accumulate_2blocks_avx512_64b_1q(
        int nsq,
        const uint8_t* codes0,
        const uint8_t* codes1,
        const uint8_t* lut_ptr,
        size_t q_offset,
        ResultHandler& res) {
    using simd32uint16 = simd32uint16_tpl<SIMDLevel::AVX512>;
    using simd64uint8 = simd64uint8_tpl<SIMDLevel::AVX512>;
    using simd16uint16 = simd16uint16_tpl<SIMDLevel::AVX2>;

    simd32uint16 acc0[4];
    simd32uint16 acc1[4];
    for (int i = 0; i < 4; i++) {
        acc0[i].clear();
        acc1[i].clear();
    }

    const simd64uint8 mask(0xf);
    const size_t total_bytes = static_cast<size_t>(nsq) * 16;
    for (size_t off = 0; off < total_bytes; off += 64) {
        simd64uint8 lut(lut_ptr + off);

        simd64uint8 c0(codes0 + off);
        simd64uint8 c1(codes1 + off);

        simd64uint8 c0_lo = c0 & mask;
        simd64uint8 c0_hi = simd64uint8(simd32uint16(c0) >> 4) & mask;
        simd64uint8 c1_lo = c1 & mask;
        simd64uint8 c1_hi = simd64uint8(simd32uint16(c1) >> 4) & mask;

        simd64uint8 r0_lo = lut.lookup_4_lanes(c0_lo);
        simd64uint8 r0_hi = lut.lookup_4_lanes(c0_hi);
        simd64uint8 r1_lo = lut.lookup_4_lanes(c1_lo);
        simd64uint8 r1_hi = lut.lookup_4_lanes(c1_hi);

        acc0[0] += simd32uint16(r0_lo);
        acc0[1] += simd32uint16(r0_lo) >> 8;
        acc0[2] += simd32uint16(r0_hi);
        acc0[3] += simd32uint16(r0_hi) >> 8;

        acc1[0] += simd32uint16(r1_lo);
        acc1[1] += simd32uint16(r1_lo) >> 8;
        acc1[2] += simd32uint16(r1_hi);
        acc1[3] += simd32uint16(r1_hi) >> 8;
    }

    acc0[0] -= acc0[1] << 8;
    simd16uint16 dis00 = combine4x2(acc0[0], acc0[1]);
    acc0[2] -= acc0[3] << 8;
    simd16uint16 dis01 = combine4x2(acc0[2], acc0[3]);
    res.handle(q_offset, 0, dis00, dis01);

    acc1[0] -= acc1[1] << 8;
    simd16uint16 dis10 = combine4x2(acc1[0], acc1[1]);
    acc1[2] -= acc1[3] << 8;
    simd16uint16 dis11 = combine4x2(acc1[2], acc1[3]);
    res.handle(q_offset, 1, dis10, dis11);
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

} // namespace faiss

#endif // FAISS_SIMD_TU(AVX512)
