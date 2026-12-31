/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexIVFFlat.h>
#include <faiss/impl/expanded_scanners.h>

#ifndef THE_SIMD_LEVEL
#error "THE_SIMD_LEVEL not defined"
#endif

namespace faiss {

constexpr faiss::SIMDLevel THE_SL = THE_SIMD_LEVEL;

#define DEFINE_IVFFLAT_SCANNER_METHODS(mt)                                     \
    template <>                                                                \
    float IVFFlatScanner<VectorDistance<mt, THE_SL>>::distance_to_code(        \
            const uint8_t* code) const {                                       \
        const float* yj = (float*)code;                                        \
        return vd(xi, yj);                                                     \
    }                                                                          \
    template <>                                                                \
    size_t IVFFlatScanner<VectorDistance<mt, THE_SL>>::scan_codes(             \
            size_t list_size,                                                  \
            const uint8_t* codes,                                              \
            const idx_t* ids,                                                  \
            ResultHandler& handler) const {                                    \
        return run_scan_codes_fix_C<C>(*this, list_size, codes, ids, handler); \
    }                                                                          \
    template <>                                                                \
    size_t IVFFlatScanner<VectorDistance<mt, THE_SL>>::scan_codes_multi_query( \
            size_t nq,                                                         \
            const float* const* queries,                                       \
            const float* coarse_dis,                                           \
            idx_t list_no_in,                                                  \
            size_t list_size,                                                  \
            const uint8_t* codes,                                              \
            const idx_t* ids,                                                  \
            MultiQueryHits* hits) {                                            \
        if constexpr (mt == METRIC_L2) {                                       \
            if (!sel && !store_pairs && list_size > 0) {                       \
                constexpr SIMDLevel L2_4X4_SL =                                \
                        (THE_SL == SIMDLevel::AVX2 ||                          \
                         THE_SL == SIMDLevel::AVX512)                          \
                        ? THE_SL                                               \
                        : SIMDLevel::NONE;                                     \
                const size_t d = vd.d;                                         \
                const float* y = reinterpret_cast<const float*>(codes);        \
                size_t qi = 0;                                                 \
                for (; qi + 4 <= nq; qi += 4) {                                \
                    const float* q0 = queries[qi];                             \
                    const float* q1 = queries[qi + 1];                         \
                    const float* q2 = queries[qi + 2];                         \
                    const float* q3 = queries[qi + 3];                         \
                    MultiQueryHits& h0 = hits[qi];                             \
                    MultiQueryHits& h1 = hits[qi + 1];                         \
                    MultiQueryHits& h2 = hits[qi + 2];                         \
                    MultiQueryHits& h3 = hits[qi + 3];                         \
                    const float t0 = h0.threshold;                             \
                    const float t1 = h1.threshold;                             \
                    const float t2 = h2.threshold;                             \
                    const float t3 = h3.threshold;                             \
                    size_t j = 0;                                              \
                    for (; j + 4 <= list_size; j += 4) {                       \
                        float out[16];                                         \
                        fvec_L2sqr_batch_4x4<L2_4X4_SL>(                       \
                                q0,                                            \
                                q1,                                            \
                                q2,                                            \
                                q3,                                            \
                                y + (j + 0) * d,                               \
                                y + (j + 1) * d,                               \
                                y + (j + 2) * d,                               \
                                y + (j + 3) * d,                               \
                                d,                                             \
                                out);                                          \
                        for (size_t v = 0; v < 4; ++v) {                       \
                            idx_t id = ids[j + v];                             \
                            if (out[0 + v] < t0) {                             \
                                h0.dis.push_back(out[0 + v]);                  \
                                h0.ids.push_back(id);                          \
                            }                                                  \
                            if (out[4 + v] < t1) {                             \
                                h1.dis.push_back(out[4 + v]);                  \
                                h1.ids.push_back(id);                          \
                            }                                                  \
                            if (out[8 + v] < t2) {                             \
                                h2.dis.push_back(out[8 + v]);                  \
                                h2.ids.push_back(id);                          \
                            }                                                  \
                            if (out[12 + v] < t3) {                            \
                                h3.dis.push_back(out[12 + v]);                 \
                                h3.ids.push_back(id);                          \
                            }                                                  \
                        }                                                      \
                    }                                                          \
                    for (; j < list_size; ++j) {                               \
                        const float* yj = y + j * d;                           \
                        idx_t id = ids[j];                                     \
                        float d0 = vd(q0, yj);                                 \
                        if (d0 < t0) {                                         \
                            h0.dis.push_back(d0);                              \
                            h0.ids.push_back(id);                              \
                        }                                                      \
                        float d1 = vd(q1, yj);                                 \
                        if (d1 < t1) {                                         \
                            h1.dis.push_back(d1);                              \
                            h1.ids.push_back(id);                              \
                        }                                                      \
                        float d2 = vd(q2, yj);                                 \
                        if (d2 < t2) {                                         \
                            h2.dis.push_back(d2);                              \
                            h2.ids.push_back(id);                              \
                        }                                                      \
                        float d3 = vd(q3, yj);                                 \
                        if (d3 < t3) {                                         \
                            h3.dis.push_back(d3);                              \
                            h3.ids.push_back(id);                              \
                        }                                                      \
                    }                                                          \
                }                                                              \
                for (; qi < nq; ++qi) {                                        \
                    const float* q0 = queries[qi];                             \
                    MultiQueryHits& h0 = hits[qi];                             \
                    const float t0 = h0.threshold;                             \
                    size_t j = 0;                                              \
                    for (; j + 4 <= list_size; j += 4) {                       \
                        float d0, d1, d2, d3;                                  \
                        fvec_L2sqr_batch_4<THE_SL>(                            \
                                q0,                                            \
                                y + (j + 0) * d,                               \
                                y + (j + 1) * d,                               \
                                y + (j + 2) * d,                               \
                                y + (j + 3) * d,                               \
                                d,                                             \
                                d0,                                            \
                                d1,                                            \
                                d2,                                            \
                                d3);                                           \
                        if (d0 < t0) {                                         \
                            h0.dis.push_back(d0);                              \
                            h0.ids.push_back(ids[j + 0]);                      \
                        }                                                      \
                        if (d1 < t0) {                                         \
                            h0.dis.push_back(d1);                              \
                            h0.ids.push_back(ids[j + 1]);                      \
                        }                                                      \
                        if (d2 < t0) {                                         \
                            h0.dis.push_back(d2);                              \
                            h0.ids.push_back(ids[j + 2]);                      \
                        }                                                      \
                        if (d3 < t0) {                                         \
                            h0.dis.push_back(d3);                              \
                            h0.ids.push_back(ids[j + 3]);                      \
                        }                                                      \
                    }                                                          \
                    for (; j < list_size; ++j) {                               \
                        float dj = vd(q0, y + j * d);                          \
                        if (dj < t0) {                                         \
                            h0.dis.push_back(dj);                              \
                            h0.ids.push_back(ids[j]);                          \
                        }                                                      \
                    }                                                          \
                }                                                              \
                return nq * list_size;                                         \
            }                                                                  \
        }                                                                      \
        return InvertedListScanner::scan_codes_multi_query(                    \
                nq,                                                            \
                queries,                                                       \
                coarse_dis,                                                    \
                list_no_in,                                                    \
                list_size,                                                     \
                codes,                                                         \
                ids,                                                           \
                hits);                                                         \
    }

DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_L2)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_INNER_PRODUCT)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_L1)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_Linf)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_Lp)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_Canberra)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_BrayCurtis)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_JensenShannon)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_Jaccard)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_NaNEuclidean)
DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_GOWER)

#undef DEFINE_IVFFLAT_SCANNER_METHODS

} // namespace faiss
