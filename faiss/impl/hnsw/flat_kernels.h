/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>

#include <faiss/impl/HNSW.h>
#include <faiss/utils/simd_levels.h>

namespace faiss {

/// Devirtualized SIMD-TU HNSW deterministic build for flat L2 float storage.
/// Preserves the exact ParlayANN batch schedule (theta = 0.02 * ntotal),
/// level assignment, random permutation, and tie-breaking of
/// hnsw_add_vertices_deterministic.
template <SIMDLevel SL>
void hnsw_flat_add_l2_impl(
        HNSW& hnsw,
        const float* xb,
        size_t n0,
        size_t n,
        size_t d,
        bool init_level0,
        bool keep_max_size_level0,
        bool preset_levels,
        bool verbose);

template <SIMDLevel SL, bool IsL2>
void hnsw_flat_search_impl(
        const HNSW& hnsw,
        const float* xb,
        size_t ntotal,
        size_t d,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int efSearch,
        bool do_dis_check);

#ifdef COMPILE_SIMD_AVX2
template <>
void hnsw_flat_add_l2_impl<SIMDLevel::AVX2>(
        HNSW& hnsw,
        const float* xb,
        size_t n0,
        size_t n,
        size_t d,
        bool init_level0,
        bool keep_max_size_level0,
        bool preset_levels,
        bool verbose);

template <>
void hnsw_flat_search_impl<SIMDLevel::AVX2, true>(
        const HNSW& hnsw,
        const float* xb,
        size_t ntotal,
        size_t d,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int efSearch,
        bool do_dis_check);

template <>
void hnsw_flat_search_impl<SIMDLevel::AVX2, false>(
        const HNSW& hnsw,
        const float* xb,
        size_t ntotal,
        size_t d,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int efSearch,
        bool do_dis_check);
#endif

#ifdef COMPILE_SIMD_AVX512
template <>
void hnsw_flat_add_l2_impl<SIMDLevel::AVX512>(
        HNSW& hnsw,
        const float* xb,
        size_t n0,
        size_t n,
        size_t d,
        bool init_level0,
        bool keep_max_size_level0,
        bool preset_levels,
        bool verbose);

template <>
void hnsw_flat_search_impl<SIMDLevel::AVX512, true>(
        const HNSW& hnsw,
        const float* xb,
        size_t ntotal,
        size_t d,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int efSearch,
        bool do_dis_check);

template <>
void hnsw_flat_search_impl<SIMDLevel::AVX512, false>(
        const HNSW& hnsw,
        const float* xb,
        size_t ntotal,
        size_t d,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int efSearch,
        bool do_dis_check);
#endif

} // namespace faiss
