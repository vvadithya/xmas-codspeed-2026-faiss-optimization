/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/impl/ProductQuantizer.h>

#include <omp.h>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <type_traits>

#include <algorithm>
#include <atomic>

#include <faiss/IndexFlat.h>
#include <faiss/VectorTransform.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/FaissException.h>
// NOLINTNEXTLINE(facebook-hte-InlineHeader)
#include <faiss/impl/pq_code_distance/pq_code_distance-inl.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/distances.h>

extern "C" {

/* declare BLAS functions, see http://www.netlib.org/clapack/cblas/ */

int sgemm_(
        const char* transa,
        const char* transb,
        FINTEGER* m,
        FINTEGER* n,
        FINTEGER* k,
        const float* alpha,
        const float* a,
        FINTEGER* lda,
        const float* b,
        FINTEGER* ldb,
        float* beta,
        float* c,
        FINTEGER* ldc);
}

namespace faiss {

/*********************************************
 * PQ implementation
 *********************************************/

ProductQuantizer::ProductQuantizer(size_t d_in, size_t M_in, size_t nbits_in)
        : Quantizer(d_in, 0), M(M_in), nbits(nbits_in), assign_index(nullptr) {
    set_derived_values();
}

ProductQuantizer::ProductQuantizer() : ProductQuantizer(0, 1, 0) {}

void ProductQuantizer::set_derived_values() {
    // quite a few derived values
    FAISS_THROW_IF_NOT_MSG(M > 0, "M must be > 0");
    FAISS_THROW_IF_NOT_MSG(
            d % M == 0,
            "The dimension of the vector (d) should be a multiple of the number of subquantizers (M)");
    dsub = d / M;
    FAISS_THROW_IF_MSG(nbits > 24, "nbits larger than 24 is not practical.");
    code_size = (nbits * M + 7) / 8;
    ksub = 1 << nbits;
    centroids.resize(mul_no_overflow(d, (size_t)ksub, "PQ centroids"));
    verbose = false;
    train_type = Train_default;
}

void ProductQuantizer::set_params(const float* centroids_, int m) {
    memcpy(get_centroids(m, 0),
           centroids_,
           ksub * dsub * sizeof(centroids_[0]));
}

static void init_hypercube(
        int d,
        int nbits,
        int n,
        const float* x,
        float* centroids) {
    std::vector<float> mean(d);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++)
            mean[j] += x[i * d + j];

    float maxm = 0;
    for (int j = 0; j < d; j++) {
        mean[j] /= n;
        if (fabs(mean[j]) > maxm)
            maxm = fabs(mean[j]);
    }

    for (int i = 0; i < (1 << nbits); i++) {
        float* cent = centroids + i * d;
        for (int j = 0; j < nbits; j++)
            cent[j] = mean[j] + (((i >> j) & 1) ? 1 : -1) * maxm;
        for (int j = nbits; j < d; j++)
            cent[j] = mean[j];
    }
}

static void init_hypercube_pca(
        int d,
        int nbits,
        int n,
        const float* x,
        float* centroids) {
    PCAMatrix pca(d, nbits);
    pca.train(n, x);

    for (int i = 0; i < (1 << nbits); i++) {
        float* cent = centroids + i * d;
        for (int j = 0; j < d; j++) {
            cent[j] = pca.mean[j];
            float f = 1.0;
            for (int k = 0; k < nbits; k++)
                cent[j] += f * sqrt(pca.eigenvalues[k]) *
                        (((i >> k) & 1) ? 1 : -1) * pca.PCAMat[j + k * d];
        }
    }
}

void ProductQuantizer::train(size_t n, const float* x) {
    if (train_type != Train_shared) {
        train_type_t final_train_type;
        final_train_type = train_type;
        if (train_type == Train_hypercube ||
            train_type == Train_hypercube_pca) {
            if (dsub < nbits) {
                final_train_type = Train_default;
                printf("cannot train hypercube: nbits=%zd > log2(d=%zd)\n",
                       nbits,
                       dsub);
            }
        }

        const auto train_slice = [&](size_t m) {
            std::unique_ptr<float[]> xslice(new float[n * dsub]);
            for (size_t j = 0; j < n; j++)
                memcpy(xslice.get() + j * dsub,
                       x + j * d + m * dsub,
                       dsub * sizeof(float));

            Clustering clus(dsub, ksub, cp);

            if (final_train_type != Train_default) {
                clus.centroids.resize(dsub * ksub);
            }

            switch (final_train_type) {
                case Train_hypercube:
                    init_hypercube(
                            dsub,
                            nbits,
                            n,
                            xslice.get(),
                            clus.centroids.data());
                    break;
                case Train_hypercube_pca:
                    init_hypercube_pca(
                            dsub,
                            nbits,
                            n,
                            xslice.get(),
                            clus.centroids.data());
                    break;
                case Train_hot_start:
                    memcpy(clus.centroids.data(),
                           get_centroids(m, 0),
                           dsub * ksub * sizeof(float));
                    break;
                default:;
            }

            if (verbose) {
                clus.verbose = true;
                printf("Training PQ slice %zd/%zd\n", m, M);
            }
            IndexFlatL2 index(dsub);
            clus.train(n, xslice.get(), assign_index ? *assign_index : index);
            set_params(clus.centroids.data(), m);
        };

        if (!assign_index && x != centroids.data() && M > 1 &&
            M * 8 >= static_cast<size_t>(omp_get_max_threads())) {
            std::exception_ptr ex;
            std::atomic<bool> failed{false};
#pragma omp parallel for
            for (int64_t m = 0; m < static_cast<int64_t>(M); m++) {
                if (failed) {
                    continue;
                }
                try {
                    train_slice(m);
                } catch (...) {
                    omp_capture_exception(ex, [&] { failed = true; });
                }
            }
            omp_rethrow_if_exception(ex);
        } else {
            for (size_t m = 0; m < M; m++) {
                train_slice(m);
            }
        }

    } else {
        Clustering clus(dsub, ksub, cp);

        if (verbose) {
            clus.verbose = true;
            printf("Training all PQ slices at once\n");
        }

        IndexFlatL2 index(dsub);

        clus.train(n * M, x, assign_index ? *assign_index : index);
        for (size_t m = 0; m < M; m++) {
            set_params(clus.centroids.data(), m);
        }
    }
}

namespace {

template <class PQEncoder, SIMDLevel SL>
void compute_1_code(const ProductQuantizer& pq, const float* x, uint8_t* code) {
    std::vector<float> distances(pq.ksub);

    // It seems to be meaningless to allocate std::vector<float> distances.
    // But it is done in order to cope the ineffectiveness of the way
    // the compiler generates the code. Basically, doing something like
    //
    //     size_t min_distance = HUGE_VALF;
    //     size_t idxm = 0;
    //     for (size_t i = 0; i < N; i++) {
    //         const float distance = compute_distance(x, y + i * d, d);
    //         if (distance < min_distance) {
    //            min_distance = distance;
    //            idxm = i;
    //         }
    //     }
    //
    // generates significantly more CPU instructions than the baseline
    //
    //     std::vector<float> distances_cached(N);
    //     for (size_t i = 0; i < N; i++) {
    //         distances_cached[i] = compute_distance(x, y + i * d, d);
    //     }
    //     size_t min_distance = HUGE_VALF;
    //     size_t idxm = 0;
    //     for (size_t i = 0; i < N; i++) {
    //         const float distance = distances_cached[i];
    //         if (distance < min_distance) {
    //            min_distance = distance;
    //            idxm = i;
    //         }
    //     }
    //
    // So, the baseline is faster. This is because of the vectorization.
    // I suppose that the branch predictor might affect the performance as well.
    // So, the buffer is allocated, but it might be unused in
    // manually optimized code. Let's hope that the compiler is smart enough to
    // get rid of std::vector allocation in such a case.

    PQEncoder encoder(code, pq.nbits);
    for (size_t m = 0; m < pq.M; m++) {
        const float* xsub = x + m * pq.dsub;

        uint64_t idxm = 0;
        if (pq.transposed_centroids.empty()) {
            // the regular version
            idxm = fvec_L2sqr_ny_nearest<SL>(
                    distances.data(),
                    xsub,
                    pq.get_centroids(m, 0),
                    pq.dsub,
                    pq.ksub);
        } else {
            // transposed centroids are available, use'em
            idxm = fvec_L2sqr_ny_nearest_y_transposed<SL>(
                    distances.data(),
                    xsub,
                    pq.transposed_centroids.data() + m * pq.ksub,
                    pq.centroids_sq_lengths.data() + m * pq.ksub,
                    pq.dsub,
                    pq.M * pq.ksub,
                    pq.ksub);
        }

        encoder.encode(idxm);
    }
}

} // namespace

void ProductQuantizer::compute_code(const float* x, uint8_t* code) const {
    with_simd_level_with_sve([&]<SIMDLevel SL>() {
        switch (nbits) {
            case 8:
                compute_1_code<PQEncoder8, SL>(*this, x, code);
                break;

            case 16:
                compute_1_code<PQEncoder16, SL>(*this, x, code);
                break;

            default:
                compute_1_code<PQEncoderGeneric, SL>(*this, x, code);
                break;
        }
    }); // with_simd_level_with_sve
}

template <class PQDecoder>
void decode(const ProductQuantizer& pq, const uint8_t* code, float* x) {
    PQDecoder decoder(code, pq.nbits);
    for (size_t m = 0; m < pq.M; m++) {
        uint64_t c = decoder.decode();
        memcpy(x + m * pq.dsub,
               pq.get_centroids(m, c),
               sizeof(float) * pq.dsub);
    }
}

void ProductQuantizer::decode(const uint8_t* code, float* x) const {
    switch (nbits) {
        case 8:
            faiss::decode<PQDecoder8>(*this, code, x);
            break;

        case 16:
            faiss::decode<PQDecoder16>(*this, code, x);
            break;

        default:
            faiss::decode<PQDecoderGeneric>(*this, code, x);
            break;
    }
}

void ProductQuantizer::decode(const uint8_t* code, float* x, size_t n) const {
    int64_t n_signed = n;
#pragma omp parallel for if (n > 100)
    for (int64_t i = 0; i < n_signed; i++) {
        this->decode(code + code_size * i, x + d * i);
    }
}

void ProductQuantizer::compute_code_from_distance_table(
        const float* tab,
        uint8_t* code) const {
    PQEncoderGeneric encoder(code, nbits);
    for (size_t m = 0; m < M; m++) {
        float mindis = 1e20;
        uint64_t idxm = 0;

        /* Find best centroid */
        for (size_t j = 0; j < ksub; j++) {
            float dis = *tab++;
            if (dis < mindis) {
                mindis = dis;
                idxm = j;
            }
        }

        encoder.encode(idxm);
    }
}

void ProductQuantizer::compute_codes_with_assign_index(
        const float* x,
        uint8_t* codes,
        size_t n) {
    FAISS_THROW_IF_NOT(
            assign_index && static_cast<size_t>(assign_index->d) == dsub);

    for (size_t m = 0; m < M; m++) {
        assign_index->reset();
        assign_index->add(ksub, get_centroids(m, 0));
        size_t bs = 65536;

        std::unique_ptr<float[]> xslice(new float[bs * dsub]);
        std::unique_ptr<idx_t[]> assign(new idx_t[bs]);

        for (size_t i0 = 0; i0 < n; i0 += bs) {
            size_t i1 = std::min(i0 + bs, n);

            for (size_t i = i0; i < i1; i++) {
                memcpy(xslice.get() + (i - i0) * dsub,
                       x + i * d + m * dsub,
                       dsub * sizeof(float));
            }

            assign_index->assign(i1 - i0, xslice.get(), assign.get());

            if (nbits == 8) {
                uint8_t* c = codes + code_size * i0 + m;
                for (size_t i = i0; i < i1; i++) {
                    *c = assign[i - i0];
                    c += M;
                }
            } else if (nbits == 16) {
                uint16_t* c = (uint16_t*)(codes + code_size * i0 + m * 2);
                for (size_t i = i0; i < i1; i++) {
                    *c = assign[i - i0];
                    c += M;
                }
            } else {
                for (size_t i = i0; i < i1; ++i) {
                    uint8_t* c = codes + code_size * i + ((m * nbits) / 8);
                    uint8_t offset = (m * nbits) % 8;
                    uint64_t ass = assign[i - i0];

                    PQEncoderGeneric encoder(c, nbits, offset);
                    encoder.encode(ass);
                }
            }
        }
    }
}

// block size used in ProductQuantizer::compute_codes
int product_quantizer_compute_codes_bs = 256 * 1024;

void ProductQuantizer::compute_codes(const float* x, uint8_t* codes, size_t n)
        const {
    // process by blocks to avoid using too much RAM
    size_t bs = product_quantizer_compute_codes_bs;
    if (n > bs) {
        for (size_t i0 = 0; i0 < n; i0 += bs) {
            size_t i1 = std::min(i0 + bs, n);
            compute_codes(x + d * i0, codes + code_size * i0, i1 - i0);
        }
        return;
    }

    int64_t n_signed = n;
    if (dsub < 16) { // simple direct computation
        std::exception_ptr ex;
        std::atomic<bool> interrupt{false};

#pragma omp parallel for
        for (int64_t i = 0; i < n_signed; i++) {
            if (interrupt.load(std::memory_order_relaxed)) {
                continue;
            }
            try {
                compute_code(x + i * d, codes + i * code_size);
            } catch (...) {
                omp_capture_exception(ex, [&] { interrupt = true; });
            }
        }
        omp_rethrow_if_exception(ex);

    } else { // worthwhile to use BLAS
        std::unique_ptr<float[]> dis_tables(new float[n * ksub * M]);
        compute_distance_tables(n, x, dis_tables.get());

#pragma omp parallel for
        for (int64_t i = 0; i < n_signed; i++) {
            uint8_t* code = codes + i * code_size;
            const float* tab = dis_tables.get() + i * ksub * M;
            compute_code_from_distance_table(tab, code);
        }
    }
}

void ProductQuantizer::compute_distance_table(const float* x, float* dis_table)
        const {
    with_simd_level_with_sve([&]<SIMDLevel SL>() {
        if (transposed_centroids.empty() ||
            !fvec_L2sqr_ny_transposed_has_kernel<SL>(dsub)) {
            // use regular version
            for (size_t m = 0; m < M; m++) {
                fvec_L2sqr_ny<SL>(
                        dis_table + m * ksub,
                        x + m * dsub,
                        get_centroids(m, 0),
                        dsub,
                        ksub);
            }
        } else {
            // transposed centroids are available, use'em
            for (size_t m = 0; m < M; m++) {
                fvec_L2sqr_ny_transposed<SL>(
                        dis_table + m * ksub,
                        x + m * dsub,
                        transposed_centroids.data() + m * ksub,
                        centroids_sq_lengths.data() + m * ksub,
                        dsub,
                        M * ksub,
                        ksub);
            }
        }
    });
}

void ProductQuantizer::compute_inner_prod_table(
        const float* x,
        float* dis_table) const {
    with_simd_level([&]<SIMDLevel SL>() {
        for (size_t m = 0; m < M; m++) {
            fvec_inner_products_ny<SL>(
                    dis_table + m * ksub,
                    x + m * dsub,
                    get_centroids(m, 0),
                    dsub,
                    ksub);
        }
    });
}

void ProductQuantizer::compute_distance_tables(
        size_t nx,
        const float* x,
        float* dis_tables) const {
    int64_t nx_signed = nx;
#if defined(COMPILE_SIMD_AVX2) || defined(COMPILE_SIMD_ARM_NEON) || \
        defined(COMPILE_SIMD_RISCV_RVV)
    // The dsub2 kernels help for a narrow range of settings. They require
    // ksub = 1 << nbits to be a multiple of 8. Therefore nbits must be 3 or
    // more.
    if (dsub == 2 && nbits >= 3 && nbits < 8) {
        compute_PQ_dis_tables_dsub2(
                d, ksub, centroids.data(), nx, x, false, dis_tables);
    } else
#endif
            if (dsub < 16) {

#pragma omp parallel for if (nx > 1)
        for (int64_t i = 0; i < nx_signed; i++) {
            compute_distance_table(x + i * d, dis_tables + i * ksub * M);
        }

    } else { // use BLAS

        for (size_t m = 0; m < M; m++) {
            pairwise_L2sqr(
                    dsub,
                    nx,
                    x + dsub * m,
                    ksub,
                    centroids.data() + m * dsub * ksub,
                    dis_tables + ksub * m,
                    d,
                    dsub,
                    ksub * M);
        }
    }
}

void ProductQuantizer::compute_inner_prod_tables(
        size_t nx,
        const float* x,
        float* dis_tables) const {
    int64_t nx_signed = nx;
#if defined(COMPILE_SIMD_AVX2) || defined(COMPILE_SIMD_ARM_NEON) || \
        defined(COMPILE_SIMD_RISCV_RVV)
    if (dsub == 2 && nbits >= 3 && nbits < 8) {
        compute_PQ_dis_tables_dsub2(
                d, ksub, centroids.data(), nx, x, true, dis_tables);
    } else
#endif
            if (dsub < 16) {

#pragma omp parallel for if (nx > 1)
        for (int64_t i = 0; i < nx_signed; i++) {
            compute_inner_prod_table(x + i * d, dis_tables + i * ksub * M);
        }

    } else { // use BLAS

        // compute distance tables
        for (size_t m = 0; m < M; m++) {
            FINTEGER ldc = ksub * M, nxi = nx, ksubi = ksub, dsubi = dsub,
                     di = d;
            float one = 1.0, zero = 0;

            sgemm_("Transposed",
                   "Not transposed",
                   &ksubi,
                   &nxi,
                   &dsubi,
                   &one,
                   &centroids[m * dsub * ksub],
                   &dsubi,
                   x + dsub * m,
                   &di,
                   &zero,
                   dis_tables + ksub * m,
                   &ldc);
        }
    }
}

/**********************************************
 * Templatized search functions
 * The template class C indicates whether to keep the highest or smallest values
 **********************************************/

namespace {

/* compute an estimator using look-up tables for typical values of M */
template <typename CT, class C>
void pq_estimators_from_tables_Mmul4(
        int M,
        const CT* codes,
        size_t ncodes,
        const float* __restrict dis_table,
        size_t ksub,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids) {
    for (size_t j = 0; j < ncodes; j++) {
        float dis = 0;
        const float* dt = dis_table;

        for (int m = 0; m < M; m += 4) {
            float dism = 0;
            dism = dt[*codes++];
            dt += ksub;
            dism += dt[*codes++];
            dt += ksub;
            dism += dt[*codes++];
            dt += ksub;
            dism += dt[*codes++];
            dt += ksub;
            dis += dism;
        }

        if (C::cmp(heap_dis[0], dis)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, dis, j);
        }
    }
}

template <typename CT, class C>
void pq_estimators_from_tables_M4(
        const CT* codes,
        size_t ncodes,
        const float* __restrict dis_table,
        size_t ksub,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids) {
    for (size_t j = 0; j < ncodes; j++) {
        float dis = 0;
        const float* dt = dis_table;
        dis = dt[*codes++];
        dt += ksub;
        dis += dt[*codes++];
        dt += ksub;
        dis += dt[*codes++];
        dt += ksub;
        dis += dt[*codes++];

        if (C::cmp(heap_dis[0], dis)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, dis, j);
        }
    }
}

template <typename CT, class C>
void pq_estimators_from_tables(
        const ProductQuantizer& pq,
        const CT* codes,
        size_t ncodes,
        const float* dis_table,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids) {
    if (pq.M == 4) {
        pq_estimators_from_tables_M4<CT, C>(
                codes, ncodes, dis_table, pq.ksub, k, heap_dis, heap_ids);
        return;
    }

    if (pq.M % 4 == 0) {
        pq_estimators_from_tables_Mmul4<CT, C>(
                pq.M, codes, ncodes, dis_table, pq.ksub, k, heap_dis, heap_ids);
        return;
    }

    /* Default is relatively slow */
    const size_t M = pq.M;
    const size_t ksub = pq.ksub;
    for (size_t j = 0; j < ncodes; j++) {
        float dis = 0;
        const float* __restrict dt = dis_table;
        for (size_t m = 0; m < M; m++) {
            dis += dt[*codes++];
            dt += ksub;
        }
        if (C::cmp(heap_dis[0], dis)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, dis, j);
        }
    }
}

template <class C>
void pq_estimators_from_tables_generic(
        const ProductQuantizer& pq,
        size_t nbits,
        const uint8_t* codes,
        size_t ncodes,
        const float* dis_table,
        size_t k,
        float* heap_dis,
        int64_t* heap_ids) {
    const size_t M = pq.M;
    const size_t ksub = pq.ksub;
    for (size_t j = 0; j < ncodes; ++j) {
        PQDecoderGeneric decoder(codes + j * pq.code_size, nbits);
        float dis = 0;
        const float* __restrict dt = dis_table;
        for (size_t m = 0; m < M; m++) {
            uint64_t c = decoder.decode();
            dis += dt[c];
            dt += ksub;
        }

        if (C::cmp(heap_dis[0], dis)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, dis, j);
        }
    }
}

template <class C>
void pq_knn_search_with_tables(
        const ProductQuantizer& pq,
        size_t nbits,
        const float* dis_tables,
        const uint8_t* codes,
        const size_t ncodes,
        HeapArray<C>* res,
        bool init_finalize_heap) {
    size_t k = res->k, nx = res->nh;
    int64_t nx_signed = nx;
    size_t ksub = pq.ksub, M = pq.M;

    if (nx == 0) {
        return;
    }

    // Fast transposed W-wide SIMD + DB-parallel path for 8-bit PQ (L2 & IP).
    if (nbits == 8 && ksub == 256 && M >= 4 && ncodes > 0) {
        constexpr bool max_heap = std::is_same_v<C, CMax<float, int64_t>>;
        const size_t nt =
                static_cast<size_t>(std::max(1, omp_get_max_threads()));

        bool handled = false;
        with_simd_level([&]<SIMDLevel SL>() {
            constexpr size_t W = pq_code_distance::pq_group_width<SL>();
            if constexpr (W >= 8) {
                if (nx >= 4 && M * ksub * W * sizeof(float) <= (4ULL << 20)) {
                    const size_t n_groups = (nx + W - 1) / W;
                    const size_t min_codes_per_tile = 2048;
                    const size_t dtiles =
                            (nt > 1 && n_groups < nt && ncodes >= 4096)
                            ? std::min<size_t>(
                                      (nt + n_groups - 1) / n_groups,
                                      std::max<size_t>(
                                              1, ncodes / min_codes_per_tile))
                            : size_t(1);

                    if (dtiles == 1) {
#pragma omp parallel if (nt > 1 && n_groups > 1)
                        {
                            std::vector<float> T_buf(M * ksub * W + 16);
                            float* T_lut = reinterpret_cast<float*>(
                                    (reinterpret_cast<uintptr_t>(T_buf.data()) +
                                     63) &
                                    ~uintptr_t(63));
                            float* hd_ptrs[W];
                            int64_t* hi_ptrs[W];

#pragma omp for schedule(dynamic, 1)
                            for (int64_t g = 0;
                                 g < static_cast<int64_t>(n_groups);
                                 ++g) {
                                const size_t q0 = static_cast<size_t>(g) * W;
                                const size_t nq_g = std::min(W, nx - q0);
                                for (size_t u = 0; u < nq_g; ++u) {
                                    hd_ptrs[u] = res->val + (q0 + u) * k;
                                    hi_ptrs[u] = res->ids + (q0 + u) * k;
                                    if (init_finalize_heap) {
                                        heap_heapify<C>(
                                                k, hd_ptrs[u], hi_ptrs[u]);
                                    }
                                }
                                // Transpose dis_tables[q0..q0+nq_g-1][M][256] -> T[M][256][W]
                                for (size_t m = 0; m < M; ++m) {
                                    float* Tm = T_lut + m * ksub * W;
                                    for (size_t u = 0; u < nq_g; ++u) {
                                        const float* src = dis_tables +
                                                (q0 + u) * M * ksub + m * ksub;
                                        for (size_t c = 0; c < ksub; ++c) {
                                            Tm[c * W + u] = src[c];
                                        }
                                    }
                                }
                                pq_code_distance::pq_scan_8bit_group_flat_impl<SL>(
                                        M,
                                        T_lut,
                                        nq_g,
                                        codes,
                                        ncodes,
                                        0,
                                        k,
                                        hd_ptrs,
                                        hi_ptrs,
                                        max_heap);
                                if (init_finalize_heap) {
                                    for (size_t u = 0; u < nq_g; ++u) {
                                        heap_reorder<C>(
                                                k, hd_ptrs[u], hi_ptrs[u]);
                                    }
                                }
                            }
                        }
                    } else {
                        // Pre-transpose T_lut per group, then parallelize across (group, dtile)
                        std::vector<std::vector<float>> T_storage(n_groups);
                        std::vector<float*> T_ptrs(n_groups);
                        for (size_t g = 0; g < n_groups; ++g) {
                            const size_t q0 = g * W;
                            const size_t nq_g = std::min(W, nx - q0);
                            T_storage[g].resize(M * ksub * W + 16);
                            float* T_lut = reinterpret_cast<float*>(
                                    (reinterpret_cast<uintptr_t>(
                                             T_storage[g].data()) +
                                     63) &
                                    ~uintptr_t(63));
                            T_ptrs[g] = T_lut;
                            for (size_t m = 0; m < M; ++m) {
                                float* Tm = T_lut + m * ksub * W;
                                for (size_t u = 0; u < nq_g; ++u) {
                                    const float* src = dis_tables +
                                            (q0 + u) * M * ksub + m * ksub;
                                    for (size_t c = 0; c < ksub; ++c) {
                                        Tm[c * W + u] = src[c];
                                    }
                                }
                            }
                        }

                        std::vector<float> t_dis(dtiles * nx * k);
                        std::vector<int64_t> t_ids(dtiles * nx * k);
                        const size_t n_tasks = n_groups * dtiles;

#pragma omp parallel for schedule(static) num_threads(std::min<int>(static_cast<int>(nt), static_cast<int>(n_tasks)))
                        for (int64_t tid = 0;
                             tid < static_cast<int64_t>(n_tasks);
                             ++tid) {
                            const size_t g = static_cast<size_t>(tid) / dtiles;
                            const size_t dt = static_cast<size_t>(tid) % dtiles;
                            const size_t q0 = g * W;
                            const size_t nq_g = std::min(W, nx - q0);
                            const size_t j0 = dt * ncodes / dtiles;
                            const size_t j1 = (dt + 1) * ncodes / dtiles;
                            float* hd_ptrs[W];
                            int64_t* hi_ptrs[W];
                            for (size_t u = 0; u < nq_g; ++u) {
                                hd_ptrs[u] = t_dis.data() +
                                        (dt * nx + q0 + u) * k;
                                hi_ptrs[u] = t_ids.data() +
                                        (dt * nx + q0 + u) * k;
                                heap_heapify<C>(k, hd_ptrs[u], hi_ptrs[u]);
                            }
                            if (j1 > j0) {
                                pq_code_distance::pq_scan_8bit_group_flat_impl<SL>(
                                        M,
                                        T_ptrs[g],
                                        nq_g,
                                        codes + j0 * M,
                                        j1 - j0,
                                        static_cast<int64_t>(j0),
                                        k,
                                        hd_ptrs,
                                        hi_ptrs,
                                        max_heap);
                            }
                        }

                        for (size_t q = 0; q < nx; ++q) {
                            float* out_d = res->val + q * k;
                            int64_t* out_i = res->ids + q * k;
                            if (init_finalize_heap) {
                                heap_heapify<C>(k, out_d, out_i);
                            }
                            for (size_t dt = 0; dt < dtiles; ++dt) {
                                const float* td =
                                        t_dis.data() + (dt * nx + q) * k;
                                const int64_t* ti =
                                        t_ids.data() + (dt * nx + q) * k;
                                for (size_t r = 0; r < k; ++r) {
                                    if (ti[r] >= 0 && C::cmp(out_d[0], td[r])) {
                                        heap_replace_top<C>(
                                                k, out_d, out_i, td[r], ti[r]);
                                    }
                                }
                            }
                            if (init_finalize_heap) {
                                heap_reorder<C>(k, out_d, out_i);
                            }
                        }
                    }
                    handled = true;
                }
            }
        });
        if (handled) {
            return;
        }

        // Single/tiny query DB-parallel path (nx = 1..3, ncodes >= 4096)
        if (nt > 1 && nx < nt && ncodes >= 4096 && nx * k <= (1ULL << 16)) {
            const size_t dtiles = std::min<size_t>(
                    nt, std::max<size_t>(1, ncodes / 2048));
            std::vector<float> t_dis(dtiles * nx * k);
            std::vector<int64_t> t_ids(dtiles * nx * k);
#pragma omp parallel for schedule(static) num_threads(static_cast<int>(dtiles))
            for (int64_t dt = 0; dt < static_cast<int64_t>(dtiles); ++dt) {
                const size_t j0 = static_cast<size_t>(dt) * ncodes / dtiles;
                const size_t j1 = static_cast<size_t>(dt + 1) * ncodes / dtiles;
                for (size_t i = 0; i < nx; ++i) {
                    float* hd = t_dis.data() +
                            (static_cast<size_t>(dt) * nx + i) * k;
                    int64_t* hi = t_ids.data() +
                            (static_cast<size_t>(dt) * nx + i) * k;
                    heap_heapify<C>(k, hd, hi);
                    if (j1 > j0) {
                        pq_code_distance::pq_scan_8bit(
                                M,
                                dis_tables + i * ksub * M,
                                codes + j0 * M,
                                j1 - j0,
                                k,
                                hd,
                                hi,
                                max_heap);
                        for (size_t r = 0; r < k; ++r) {
                            if (hi[r] >= 0) {
                                hi[r] += static_cast<int64_t>(j0);
                            }
                        }
                    }
                }
            }
            for (size_t i = 0; i < nx; ++i) {
                float* out_d = res->val + i * k;
                int64_t* out_i = res->ids + i * k;
                if (init_finalize_heap) {
                    heap_heapify<C>(k, out_d, out_i);
                }
                for (size_t dt = 0; dt < dtiles; ++dt) {
                    const float* td = t_dis.data() + (dt * nx + i) * k;
                    const int64_t* ti = t_ids.data() + (dt * nx + i) * k;
                    for (size_t r = 0; r < k; ++r) {
                        if (ti[r] >= 0 && C::cmp(out_d[0], td[r])) {
                            heap_replace_top<C>(k, out_d, out_i, td[r], ti[r]);
                        }
                    }
                }
                if (init_finalize_heap) {
                    heap_reorder<C>(k, out_d, out_i);
                }
            }
            return;
        }
    }

#pragma omp parallel for if (nx > 1)
    for (int64_t i = 0; i < nx_signed; i++) {
        /* query preparation for asymmetric search: compute look-up tables */
        const float* dis_table = dis_tables + i * ksub * M;

        /* Compute distances and keep smallest values */
        int64_t* __restrict heap_ids = res->ids + i * k;
        float* __restrict heap_dis = res->val + i * k;

        if (init_finalize_heap) {
            heap_heapify<C>(k, heap_dis, heap_ids);
        }

        switch (nbits) {
            case 8:
                if (ksub == 256) {
                    constexpr bool max_heap =
                            std::is_same_v<C, CMax<float, int64_t>>;
                    pq_code_distance::pq_scan_8bit(
                            M,
                            dis_table,
                            codes,
                            ncodes,
                            k,
                            heap_dis,
                            heap_ids,
                            max_heap);
                } else {
                    pq_estimators_from_tables<uint8_t, C>(
                            pq,
                            codes,
                            ncodes,
                            dis_table,
                            k,
                            heap_dis,
                            heap_ids);
                }
                break;

            case 16:
                pq_estimators_from_tables<uint16_t, C>(
                        pq,
                        (uint16_t*)codes,
                        ncodes,
                        dis_table,
                        k,
                        heap_dis,
                        heap_ids);
                break;

            default:
                pq_estimators_from_tables_generic<C>(
                        pq,
                        nbits,
                        codes,
                        ncodes,
                        dis_table,
                        k,
                        heap_dis,
                        heap_ids);
                break;
        }

        if (init_finalize_heap) {
            heap_reorder<C>(k, heap_dis, heap_ids);
        }
    }
}

} // anonymous namespace

void ProductQuantizer::search(
        const float* __restrict x,
        size_t nx,
        const uint8_t* codes,
        const size_t ncodes,
        float_maxheap_array_t* res,
        bool init_finalize_heap) const {
    FAISS_THROW_IF_NOT(nx == res->nh);
    std::unique_ptr<float[]> dis_tables(new float[nx * ksub * M]);
    compute_distance_tables(nx, x, dis_tables.get());

    pq_knn_search_with_tables<CMax<float, int64_t>>(
            *this,
            nbits,
            dis_tables.get(),
            codes,
            ncodes,
            res,
            init_finalize_heap);
}

void ProductQuantizer::search_ip(
        const float* __restrict x,
        size_t nx,
        const uint8_t* codes,
        const size_t ncodes,
        float_minheap_array_t* res,
        bool init_finalize_heap) const {
    FAISS_THROW_IF_NOT(nx == res->nh);
    std::unique_ptr<float[]> dis_tables(new float[nx * ksub * M]);
    compute_inner_prod_tables(nx, x, dis_tables.get());

    pq_knn_search_with_tables<CMin<float, int64_t>>(
            *this,
            nbits,
            dis_tables.get(),
            codes,
            ncodes,
            res,
            init_finalize_heap);
}

void ProductQuantizer::compute_sdc_table() {
    sdc_table.resize(M * ksub * ksub);

    if (dsub < 4) {
        with_simd_level_with_sve([&]<SIMDLevel SL>() {
#pragma omp parallel for
            for (int64_t mk = 0; mk < static_cast<int64_t>(M * ksub); mk++) {
                // allow omp to schedule in a more fine-grained way
                // `collapse` is not supported in OpenMP 2.x
                int m = mk / ksub;
                int k = mk % ksub;
                const float* cents = centroids.data() + m * ksub * dsub;
                const float* centi = cents + k * dsub;
                float* dis_tab = sdc_table.data() + m * ksub * ksub;
                fvec_L2sqr_ny<SL>(dis_tab + k * ksub, centi, cents, dsub, ksub);
            }
        });
    } else {
        // NOTE: it would disable the omp loop in pairwise_L2sqr
        // but still accelerate especially when M >= 4
#pragma omp parallel for
        for (int64_t m = 0; m < static_cast<int64_t>(M); m++) {
            const float* cents = centroids.data() + m * ksub * dsub;
            float* dis_tab = sdc_table.data() + m * ksub * ksub;
            pairwise_L2sqr(
                    dsub, ksub, cents, ksub, cents, dis_tab, dsub, dsub, ksub);
        }
    }
}

void ProductQuantizer::search_sdc(
        const uint8_t* qcodes,
        size_t nq,
        const uint8_t* bcodes,
        const size_t nb,
        float_maxheap_array_t* res,
        bool init_finalize_heap) const {
    FAISS_THROW_IF_NOT(sdc_table.size() == M * ksub * ksub);
    FAISS_THROW_IF_NOT(nbits == 8);
    size_t k = res->k;
    int64_t nq_signed = nq;

#pragma omp parallel
    {
        // One allocation per OMP thread instead of one per query.
        std::vector<const float*> q_row(M);
#pragma omp for
        for (int64_t i = 0; i < nq_signed; i++) {
            idx_t* heap_ids = res->ids + i * k;
            float* heap_dis = res->val + i * k;
            const uint8_t* qcode = qcodes + i * code_size;

            if (init_finalize_heap) {
                maxheap_heapify(k, heap_dis, heap_ids);
            }

            // Precompute per-subquantizer row pointers: q_row[m] points to
            // sdc_table[m*ksub^2 + qcode[m]*ksub], eliminating M
            // multiplications and M pointer advances per database vector in the
            // j-loop.
            const float* sdc = sdc_table.data();
            for (size_t m = 0; m < M; m++) {
                q_row[m] = sdc + m * (size_t)(ksub * ksub) +
                        (size_t)qcode[m] * ksub;
            }

            const uint8_t* bcode = bcodes;
            for (size_t j = 0; j < nb; j++) {
                float dis = 0;
                for (size_t m = 0; m < M; m++) {
                    dis += q_row[m][bcode[m]];
                }
                if (dis < heap_dis[0]) {
                    maxheap_replace_top(k, heap_dis, heap_ids, dis, j);
                }
                bcode += code_size;
            }

            if (init_finalize_heap) {
                maxheap_reorder(k, heap_dis, heap_ids);
            }
        }
    }
}

void ProductQuantizer::sync_transposed_centroids() {
    transposed_centroids.resize(d * ksub);
    centroids_sq_lengths.resize(ksub * M);

    for (size_t mi = 0; mi < M; mi++) {
        for (size_t ki = 0; ki < ksub; ki++) {
            float sqlen = 0;

            for (size_t di = 0; di < dsub; di++) {
                const float q = centroids[(mi * ksub + ki) * dsub + di];

                transposed_centroids[(di * M + mi) * ksub + ki] = q;
                sqlen += q * q;
            }

            centroids_sq_lengths[mi * ksub + ki] = sqlen;
        }
    }
}

void ProductQuantizer::clear_transposed_centroids() {
    transposed_centroids.clear();
    transposed_centroids.shrink_to_fit();

    centroids_sq_lengths.clear();
    centroids_sq_lengths.shrink_to_fit();
}

} // namespace faiss
