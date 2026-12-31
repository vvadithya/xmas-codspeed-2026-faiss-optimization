/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexIVFFlat.h>
#include <faiss/impl/expanded_scanners.h>
#include <faiss/utils/simd_impl/gemm_packed.h>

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
    bool IVFFlatScanner<VectorDistance<mt, THE_SL>>::supports_list_major()     \
            const {                                                            \
        return !sel && !store_pairs &&                                         \
                (mt == METRIC_L2 || mt == METRIC_INNER_PRODUCT);               \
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
        if constexpr (mt == METRIC_INNER_PRODUCT) {                            \
            if (!sel && !store_pairs && list_size > 0) {                       \
                if constexpr (                                                 \
                        THE_SL == SIMDLevel::AVX512 ||                         \
                        THE_SL == SIMDLevel::AVX2) {                           \
                    if (nq >= 4 && list_size >= 16 && vd.d >= 32) {            \
                        return ivf_flat_scan_packed_ip<THE_SL>(                \
                                nq,                                            \
                                queries,                                       \
                                list_size,                                     \
                                reinterpret_cast<const float*>(codes),         \
                                ids,                                           \
                                vd.d,                                          \
                                hits);                                         \
                    }                                                          \
                }                                                              \
                const size_t d = vd.d;                                         \
                const float* y = reinterpret_cast<const float*>(codes);        \
                for (size_t qi = 0; qi < nq; ++qi) {                           \
                    const float* q0 = queries[qi];                             \
                    MultiQueryHits& h0 = hits[qi];                             \
                    const float t0 = h0.threshold;                             \
                    size_t j = 0;                                              \
                    for (; j + 4 <= list_size; j += 4) {                       \
                        float d0, d1, d2, d3;                                  \
                        fvec_inner_product_batch_4<THE_SL>(                    \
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
                        if (d0 > t0) {                                         \
                            h0.dis.push_back(d0);                              \
                            h0.ids.push_back(ids[j + 0]);                      \
                        }                                                      \
                        if (d1 > t0) {                                         \
                            h0.dis.push_back(d1);                              \
                            h0.ids.push_back(ids[j + 1]);                      \
                        }                                                      \
                        if (d2 > t0) {                                         \
                            h0.dis.push_back(d2);                              \
                            h0.ids.push_back(ids[j + 2]);                      \
                        }                                                      \
                        if (d3 > t0) {                                         \
                            h0.dis.push_back(d3);                              \
                            h0.ids.push_back(ids[j + 3]);                      \
                        }                                                      \
                    }                                                          \
                    for (; j < list_size; ++j) {                               \
                        float dj = vd(q0, y + j * d);                          \
                        if (dj > t0) {                                         \
                            h0.dis.push_back(dj);                              \
                            h0.ids.push_back(ids[j]);                          \
                        }                                                      \
                    }                                                          \
                }                                                              \
                return nq * list_size;                                         \
            }                                                                  \
        }                                                                      \
        if constexpr (mt == METRIC_L2) {                                       \
            if (!sel && !store_pairs && list_size > 0) {                       \
                if constexpr (                                                 \
                        THE_SL == SIMDLevel::AVX512 ||                         \
                        THE_SL == SIMDLevel::AVX2) {                           \
                    if (nq >= 4 && list_size >= 16 && vd.d >= 32) {            \
                        return ivf_flat_scan_packed_l2<THE_SL>(                \
                                nq,                                            \
                                queries,                                       \
                                list_size,                                     \
                                reinterpret_cast<const float*>(codes),         \
                                ids,                                           \
                                vd.d,                                          \
                                hits);                                         \
                    }                                                          \
                }                                                              \
                constexpr SIMDLevel L2_4X4_SL =                                \
                        (THE_SL == SIMDLevel::AVX2 ||                          \
                         THE_SL == SIMDLevel::AVX512)                          \
                        ? THE_SL                                               \
                        : SIMDLevel::NONE;                                     \
                const size_t d = vd.d;                                         \
                const float* y = reinterpret_cast<const float*>(codes);        \
                const float eps_margin = std::min(                             \
                        1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);         \
                std::vector<float> y_norms(list_size);                         \
                for (size_t j = 0; j < list_size; ++j) {                       \
                    y_norms[j] = fvec_norm_L2sqr<THE_SL>(y + j * d, d);        \
                }                                                              \
                constexpr size_t kBlockY = 256;                                \
                alignas(64) float ip_buf[4 * kBlockY];                         \
                size_t qi = 0;                                                 \
                for (; qi + 4 <= nq; qi += 4) {                                \
                    const float* q0 = queries[qi];                             \
                    const float* q1 = queries[qi + 1];                         \
                    const float* q2 = queries[qi + 2];                         \
                    const float* q3 = queries[qi + 3];                         \
                    const float* qs[4] = {q0, q1, q2, q3};                     \
                    const float xn[4] = {                                      \
                            fvec_norm_L2sqr<THE_SL>(q0, d),                    \
                            fvec_norm_L2sqr<THE_SL>(q1, d),                    \
                            fvec_norm_L2sqr<THE_SL>(q2, d),                    \
                            fvec_norm_L2sqr<THE_SL>(q3, d)};                   \
                    for (size_t j0 = 0; j0 < list_size; j0 += kBlockY) {       \
                        const size_t bny = std::min(kBlockY, list_size - j0);  \
                        fvec_ip_4q_block<L2_4X4_SL>(                           \
                                q0, q1, q2, q3, y + j0 * d, d, bny, ip_buf);   \
                        const float* yn_blk = y_norms.data() + j0;             \
                        for (size_t q = 0; q < 4; ++q) {                       \
                            MultiQueryHits& hq = hits[qi + q];                 \
                            const float tq = hq.threshold;                     \
                            const float xnq = xn[q];                           \
                            const float* ip_q = ip_buf + q * bny;              \
                            for (size_t jj = 0; jj < bny; ++jj) {              \
                                float nsum = xnq + yn_blk[jj];                 \
                                float lb = nsum - 2.0f * ip_q[jj] -            \
                                        nsum * eps_margin;                     \
                                if (lb < tq) {                                 \
                                    size_t j = j0 + jj;                        \
                                    float exact = vd(qs[q], y + j * d);        \
                                    if (exact < tq) {                          \
                                        hq.dis.push_back(exact);               \
                                        hq.ids.push_back(ids[j]);              \
                                    }                                          \
                                }                                              \
                            }                                                  \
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
