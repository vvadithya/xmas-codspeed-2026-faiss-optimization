/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <faiss/IndexIVF.h>
#include <faiss/utils/simd_levels.h>

namespace faiss {

/// Single-team packed outer-product micro-GEMM for exact L2 top-k search
/// (12x32 on AVX-512, 4x24 on AVX2) with in-register SIMD threshold filtering
/// and Rule #4 precision-guarded exact fvec_L2sqr rescoring.
template <SIMDLevel SL>
void knn_L2sqr_packed_impl(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2);

/// Packed outer-product multi-query L2 inverted-list scanner for IVFFlat
/// (12x32 on AVX-512, 4x24 on AVX2) with in-register SIMD lower-bound pruning,
/// local top-k threshold tightening, and exact L2 evaluation of survivors.
template <SIMDLevel SL>
size_t ivf_flat_scan_packed_l2(
        size_t nq,
        const float* const* queries,
        size_t list_size,
        const float* y,
        const idx_t* ids,
        size_t d,
        InvertedListScanner::MultiQueryHits* hits);

#ifdef COMPILE_SIMD_AVX2
template <>
void knn_L2sqr_packed_impl<SIMDLevel::AVX2>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2);

template <>
size_t ivf_flat_scan_packed_l2<SIMDLevel::AVX2>(
        size_t nq,
        const float* const* queries,
        size_t list_size,
        const float* y,
        const idx_t* ids,
        size_t d,
        InvertedListScanner::MultiQueryHits* hits);
#endif

#ifdef COMPILE_SIMD_AVX512
template <>
void knn_L2sqr_packed_impl<SIMDLevel::AVX512>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2);

template <>
size_t ivf_flat_scan_packed_l2<SIMDLevel::AVX512>(
        size_t nq,
        const float* const* queries,
        size_t list_size,
        const float* y,
        const idx_t* ids,
        size_t d,
        InvertedListScanner::MultiQueryHits* hits);
#endif

} // namespace faiss
