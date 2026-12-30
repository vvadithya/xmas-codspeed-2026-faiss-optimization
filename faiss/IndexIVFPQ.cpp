/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFPQ.h>

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstring>

#include <faiss/utils/distances_dispatch.h>
#include <faiss/utils/utils.h>

#include <faiss/Clustering.h>

#include <faiss/utils/hamming.h>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ProductQuantizer.h>
#include <faiss/impl/ResultHandler.h>
// NOLINTNEXTLINE(facebook-hte-InlineHeader,facebook-unused-include-check)
#include <faiss/impl/pq_code_distance/pq_code_distance-generic.h>
#include <faiss/impl/simd_dispatch.h>

// Scalar (NONE) fallback for dynamic dispatch
#define THE_SIMD_LEVEL SIMDLevel::NONE
// NOLINTNEXTLINE(facebook-hte-InlineHeader)
#include <faiss/impl/pq_code_distance/IVFPQScanner_impl.h>
#undef THE_SIMD_LEVEL

namespace faiss {

/*****************************************
 * IndexIVFPQ implementation
 ******************************************/

IndexIVFPQ::IndexIVFPQ(
        Index* quantizer_in,
        size_t d_in,
        size_t nlist_in,
        size_t M,
        size_t nbits_per_idx,
        MetricType metric,
        bool own_invlists_in)
        : IndexIVF(quantizer_in, d_in, nlist_in, 0, metric, own_invlists_in),
          pq(d_in, M, nbits_per_idx) {
    code_size = pq.code_size;
    if (own_invlists_in) {
        invlists->code_size = code_size;
    }
    is_trained = false;
    by_residual = true;
    use_precomputed_table = 0;
    scan_table_threshold = 0;

    polysemous_training = nullptr;
    do_polysemous_training = false;
    polysemous_ht = 0;
}

/****************************************************************
 * training                                                     */

void IndexIVFPQ::train_encoder(
        idx_t n,
        const float* x,
        const idx_t* /*assign*/) {
    pq.train(n, x);

    if (do_polysemous_training) {
        if (verbose) {
            printf("doing polysemous training for PQ\n");
        }
        PolysemousTraining default_pt;
        PolysemousTraining* pt =
                polysemous_training ? polysemous_training : &default_pt;
        pt->optimize_pq_for_hamming(pq, n, x);
    }

    if (by_residual) {
        precompute_table();
    }
}

idx_t IndexIVFPQ::train_encoder_num_vectors() const {
    return pq.cp.max_points_per_centroid * pq.ksub;
}

/****************************************************************
 * IVFPQ as codec                                               */

/* produce a binary signature based on the residual vector */
void IndexIVFPQ::encode(idx_t key, const float* x, uint8_t* code) const {
    if (by_residual) {
        std::vector<float> residual_vec(d);
        quantizer->compute_residual(x, residual_vec.data(), key);
        pq.compute_code(residual_vec.data(), code);
    } else {
        pq.compute_code(x, code);
    }
}

void IndexIVFPQ::encode_multiple(
        size_t n,
        idx_t* keys,
        const float* x,
        uint8_t* xcodes,
        bool compute_keys) const {
    if (compute_keys) {
        quantizer->assign(n, x, keys);
    }

    encode_vectors(n, x, keys, xcodes);
}

void IndexIVFPQ::decode_multiple(
        size_t n,
        const idx_t* keys,
        const uint8_t* xcodes,
        float* x) const {
    pq.decode(xcodes, x, n);
    if (by_residual) {
        std::vector<float> centroid(d);
        for (size_t i = 0; i < n; i++) {
            quantizer->reconstruct(keys[i], centroid.data());
            float* xi = x + i * d;
            for (int j = 0; j < d; j++) {
                xi[j] += centroid[j];
            }
        }
    }
}

/****************************************************************
 * add                                                          */

void IndexIVFPQ::add_core(
        idx_t n,
        const float* x,
        const idx_t* xids,
        const idx_t* coarse_idx,
        void* inverted_list_context) {
    add_core_o(n, x, xids, nullptr, coarse_idx, inverted_list_context);
}

static std::unique_ptr<float[]> compute_residuals(
        const Index* quantizer,
        idx_t n,
        const float* x,
        const idx_t* list_nos) {
    size_t d = quantizer->d;
    std::unique_ptr<float[]> residuals(new float[n * d]);
    // Parallelize with OpenMP (each iteration is independent)
#pragma omp parallel for if (n > 1000)
    for (idx_t i = 0; i < n; i++) {
        if (list_nos[i] < 0) {
            memset(residuals.get() + i * d, 0, sizeof(float) * d);
        } else {
            quantizer->compute_residual(
                    x + i * d, residuals.get() + i * d, list_nos[i]);
        }
    }
    return residuals;
}

void IndexIVFPQ::encode_vectors(
        idx_t n,
        const float* x,
        const idx_t* list_nos,
        uint8_t* codes,
        bool include_listnos) const {
    if (by_residual) {
        std::unique_ptr<float[]> to_encode =
                compute_residuals(quantizer, n, x, list_nos);
        pq.compute_codes(to_encode.get(), codes, n);
    } else {
        pq.compute_codes(x, codes, n);
    }

    if (include_listnos) {
        size_t coarse_size = coarse_code_size();
        for (idx_t i = n - 1; i >= 0; i--) {
            uint8_t* code = codes + i * (coarse_size + code_size);
            memmove(code + coarse_size, codes + i * code_size, code_size);
            encode_listno(list_nos[i], code);
        }
    }
}

void IndexIVFPQ::decode_vectors(
        idx_t n,
        const uint8_t* codes,
        const idx_t* listnos,
        float* x) const {
    return decode_multiple(n, listnos, codes, x);
}

void IndexIVFPQ::sa_decode(idx_t n, const uint8_t* codes, float* x) const {
    size_t coarse_size = coarse_code_size();

#pragma omp parallel
    {
        std::vector<float> residual(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            const uint8_t* code = codes + i * (code_size + coarse_size);
            int64_t list_no = decode_listno(code);
            float* xi = x + i * d;
            pq.decode(code + coarse_size, xi);
            if (by_residual) {
                quantizer->reconstruct(list_no, residual.data());
                for (int j = 0; j < d; j++) {
                    xi[j] += residual[j];
                }
            }
        }
    }
}

// block size used in IndexIVFPQ::add_core_o
int index_ivfpq_add_core_o_bs = 32768;

void IndexIVFPQ::add_core_o(
        idx_t n,
        const float* x,
        const idx_t* xids,
        float* residuals_2,
        const idx_t* precomputed_idx,
        void* inverted_list_context) {
    idx_t bs = index_ivfpq_add_core_o_bs;
    if (n > bs) {
        for (idx_t i0 = 0; i0 < n; i0 += bs) {
            idx_t i1 = std::min(i0 + bs, n);
            if (verbose) {
                printf("IndexIVFPQ::add_core_o: adding %" PRId64 ":%" PRId64
                       " / %" PRId64 "\n",
                       i0,
                       i1,
                       n);
            }
            add_core_o(
                    i1 - i0,
                    x + i0 * d,
                    xids ? xids + i0 : nullptr,
                    residuals_2 ? residuals_2 + i0 * d : nullptr,
                    precomputed_idx ? precomputed_idx + i0 : nullptr,
                    inverted_list_context);
        }
        return;
    }

    InterruptCallback::check();

    direct_map.check_can_add(xids);

    FAISS_THROW_IF_NOT(is_trained);
    double t0 = getmillisecs();
    const idx_t* idx;
    std::unique_ptr<idx_t[]> del_idx;

    if (precomputed_idx) {
        idx = precomputed_idx;
    } else {
        idx_t* idx0 = new idx_t[n];
        del_idx.reset(idx0);
        quantizer->assign(n, x, idx0);
        idx = idx0;
    }

    double t1 = getmillisecs();
    std::unique_ptr<uint8_t[]> xcodes(new uint8_t[n * code_size]);

    const float* to_encode = nullptr;
    std::unique_ptr<const float[]> del_to_encode;

    if (by_residual) {
        del_to_encode = compute_residuals(quantizer, n, x, idx);
        to_encode = del_to_encode.get();
    } else {
        to_encode = x;
    }
    pq.compute_codes(to_encode, xcodes.get(), n);

    double t2 = getmillisecs();
    size_t n_ignore = 0;
    DirectMapAdd dm_adder(direct_map, n, xids);

#pragma omp parallel reduction(+ : n_ignore)
    {
        int nt = omp_get_num_threads();
        int rank = omp_get_thread_num();

        // each thread takes care of a subset of lists
        for (idx_t i = 0; i < n; i++) {
            idx_t key = idx[i];
            if (key < 0) {
                if (rank == 0) {
                    dm_adder.add(i, -1, 0);
                    n_ignore++;
                    if (residuals_2) {
                        memset(residuals_2 + i * d,
                               0,
                               sizeof(*residuals_2) * d);
                    }
                }
                continue;
            }
            if (key % nt != rank) {
                continue;
            }

            idx_t id = xids ? xids[i] : ntotal + i;
            uint8_t* code = xcodes.get() + i * code_size;
            size_t offset =
                    invlists->add_entry(key, id, code, inverted_list_context);

            if (residuals_2) {
                float* res2 = residuals_2 + i * d;
                const float* xi = to_encode + i * d;
                pq.decode(code, res2);
                for (int j = 0; j < d; j++) {
                    res2[j] = xi[j] - res2[j];
                }
            }

            dm_adder.add(i, key, offset);
        }
    }

    double t3 = getmillisecs();
    if (verbose) {
        char comment[100] = {0};
        if (n_ignore > 0) {
            snprintf(comment, 100, "(%zd vectors ignored)", n_ignore);
        }
        printf(" add_core times: %.3f %.3f %.3f %s\n",
               t1 - t0,
               t2 - t1,
               t3 - t2,
               comment);
    }
    ntotal += n;
}

void IndexIVFPQ::reconstruct_from_offset(
        int64_t list_no,
        int64_t offset,
        float* recons) const {
    InvertedLists::ScopedCodes sc(invlists, list_no, offset);
    pq.decode(sc.get(), recons);
    if (by_residual) {
        std::vector<float> centroid(d);
        quantizer->reconstruct(list_no, centroid.data());

        for (int i = 0; i < d; ++i) {
            recons[i] += centroid[i];
        }
    }
}

/// 2G by default, accommodates tables up to PQ32 w/ 65536 centroids
size_t precomputed_table_max_bytes = ((size_t)1) << 31;

/** Precomputed tables for residuals
 *
 * During IVFPQ search with by_residual, we compute
 *
 *     d = || x - y_C - y_R ||^2
 *
 * where x is the query vector, y_C the coarse centroid, y_R the
 * refined PQ centroid. The expression can be decomposed as:
 *
 *    d = || x - y_C ||^2 + || y_R ||^2 + 2 * (y_C|y_R) - 2 * (x|y_R)
 *        ---------------   ---------------------------       -------
 *             term 1                 term 2                   term 3
 *
 * When using multiprobe, we use the following decomposition:
 * - term 1 is the distance to the coarse centroid, that is computed
 *   during the 1st stage search.
 * - term 2 can be precomputed, as it does not involve x. However,
 *   because of the PQ, it needs nlist * M * ksub storage. This is why
 *   use_precomputed_table is off by default
 * - term 3 is the classical non-residual distance table.
 *
 * Since y_R defined by a product quantizer, it is split across
 * subvectors and stored separately for each subvector. If the coarse
 * quantizer is a MultiIndexQuantizer then the table can be stored
 * more compactly.
 *
 * At search time, the tables for term 2 and term 3 are added up. This
 * is faster when the length of the lists is > ksub * M.
 */

void initialize_IVFPQ_precomputed_table(
        int& use_precomputed_table,
        const Index* quantizer,
        const ProductQuantizer& pq,
        AlignedTable<float>& precomputed_table,
        bool by_residual,
        bool verbose) {
    FAISS_THROW_IF_NOT_MSG(quantizer, "IVF quantizer must not be null");
    size_t nlist = quantizer->ntotal;
    size_t d = quantizer->d;
    FAISS_THROW_IF_NOT(d == pq.d);

    if (use_precomputed_table == -1) {
        precomputed_table.resize(0);
        return;
    }

    const size_t m_ksub =
            mul_no_overflow(pq.M, pq.ksub, "IVFPQ precomputed_table");

    if (use_precomputed_table == 0) { // then choose the type of table
        if (!(quantizer->metric_type == METRIC_L2 && by_residual)) {
            if (verbose) {
                printf("IndexIVFPQ::precompute_table: precomputed "
                       "tables needed only for L2 metric and by_residual is enabled\n");
            }
            precomputed_table.resize(0);
            return;
        }
        const MultiIndexQuantizer* miq =
                dynamic_cast<const MultiIndexQuantizer*>(quantizer);
        if (miq && pq.M % miq->pq.M == 0) {
            use_precomputed_table = 2;
        } else {
            size_t table_size = mul_no_overflow(
                    mul_no_overflow(m_ksub, nlist, "IVFPQ precomputed_table"),
                    sizeof(float),
                    "IVFPQ precomputed_table");
            if (table_size > precomputed_table_max_bytes) {
                if (verbose) {
                    printf("IndexIVFPQ::precompute_table: not precomputing table, "
                           "it would be too big: %zd bytes (max %zd)\n",
                           table_size,
                           precomputed_table_max_bytes);
                    use_precomputed_table = 0;
                }
                return;
            }
            use_precomputed_table = 1;
        }
    } // otherwise assume user has set appropriate flag on input

    if (verbose) {
        printf("precomputing IVFPQ tables type %d\n", use_precomputed_table);
    }

    // squared norms of the PQ centroids
    std::vector<float> r_norms(m_ksub, NAN);
    for (size_t m = 0; m < pq.M; m++) {
        for (size_t j = 0; j < pq.ksub; j++) {
            r_norms[m * pq.ksub + j] =
                    fvec_norm_L2sqr_dispatch(pq.get_centroids(m, j), pq.dsub);
        }
    }

    if (use_precomputed_table == 1) {
        precomputed_table.resize(
                mul_no_overflow(nlist, m_ksub, "IVFPQ precomputed_table"));
        std::vector<float> centroid(d);

        for (size_t i = 0; i < nlist; i++) {
            quantizer->reconstruct(i, centroid.data());

            float* tab = &precomputed_table[i * m_ksub];
            pq.compute_inner_prod_table(centroid.data(), tab);
            fvec_madd_dispatch(m_ksub, r_norms.data(), 2.0, tab, tab);
        }
    } else if (use_precomputed_table == 2) {
        const MultiIndexQuantizer* miq =
                dynamic_cast<const MultiIndexQuantizer*>(quantizer);
        FAISS_THROW_IF_NOT(miq);
        const ProductQuantizer& cpq = miq->pq;
        FAISS_THROW_IF_NOT(pq.M % cpq.M == 0);

        precomputed_table.resize(
                mul_no_overflow(cpq.ksub, m_ksub, "IVFPQ precomputed_table"));

        // reorder PQ centroid table
        std::vector<float> centroids(d * cpq.ksub, NAN);

        for (size_t m = 0; m < cpq.M; m++) {
            for (size_t i = 0; i < cpq.ksub; i++) {
                memcpy(centroids.data() + i * d + m * cpq.dsub,
                       cpq.get_centroids(m, i),
                       sizeof(*centroids.data()) * cpq.dsub);
            }
        }

        pq.compute_inner_prod_tables(
                cpq.ksub, centroids.data(), precomputed_table.data());

        for (size_t i = 0; i < cpq.ksub; i++) {
            float* tab = &precomputed_table[i * m_ksub];
            fvec_madd_dispatch(m_ksub, r_norms.data(), 2.0, tab, tab);
        }
    }
}

void IndexIVFPQ::precompute_table() {
    initialize_IVFPQ_precomputed_table(
            use_precomputed_table,
            quantizer,
            pq,
            precomputed_table,
            by_residual,
            verbose);
}

void IndexIVFPQ::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params_in) const {
    if (n == 0) {
        return;
    }
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(
                params, "IndexIVFPQ params have incorrect type");
    }
    const size_t cur_nprobe =
            std::min(nlist, params ? params->nprobe : this->nprobe);
    const idx_t cur_max_codes = params ? params->max_codes : this->max_codes;
    const bool ensure_topk_full = params ? params->ensure_topk_full : false;
    const IDSelector* sel = params ? params->sel : nullptr;
    int eff_polysemous_ht = polysemous_ht;
    if (auto ivfpq_params =
                dynamic_cast<const IVFPQSearchParameters*>(params)) {
        eff_polysemous_ht = ivfpq_params->polysemous_ht;
    }

    // Fast path for L2 + by_residual + precomputed_table type 1 + 8-bit PQ:
    // Algebraically separate each code's list-dependent bias
    //   list_bias[L, j] = sum_m precomputed_table[L, m, c[j, m]]
    // (computed ONCE per active list across all queries, ~400 KB for 100k vecs)
    // from the query-dependent table -2 * <q, c_pq> (49 KB, stays hot in each
    // core's private L2 across all nprobe lists, scanned in L1-hot 8-subquantizer
    // blocks with zero per-list sim_table synthesis).
    const bool eligible = is_trained && metric_type == METRIC_L2 &&
            by_residual && use_precomputed_table == 1 && pq.nbits == 8 &&
            pq.M >= 4 && !invlists->use_iterator &&
            (parallel_mode & ~PARALLEL_MODE_NO_HEAP_INIT) == 0 && n >= 8 &&
            k > 0 && cur_nprobe > 0 && cur_max_codes == 0 &&
            !ensure_topk_full && sel == nullptr && eff_polysemous_ht == 0 &&
            nlist > 0 && precomputed_table.size() >= nlist * pq.M * 256 &&
            static_cast<size_t>(n) * cur_nprobe >= 2 * nlist;

    if (!eligible) {
        IndexIVF::search(n, x, k, distances, labels, params_in);
        return;
    }

    const size_t M = pq.M;
    constexpr size_t ksub = 256;
    const bool do_heap_init = !(parallel_mode & PARALLEL_MODE_NO_HEAP_INIT);
    void* inverted_list_context =
            params ? params->inverted_list_context : nullptr;

    std::unique_ptr<idx_t[]> idx(new idx_t[static_cast<size_t>(n) * cur_nprobe]);
    std::unique_ptr<float[]> coarse_dis(
            new float[static_cast<size_t>(n) * cur_nprobe]);

    double t0 = getmillisecs();
    // Stage 1: For Flat L2/IP coarse quantizers, run a single-team parallel
    // Zen 5 BF16 / AVX2 micro-GEMM once (zero OpenBLAS contention).
    const bool flat_fast_q =
            (quantizer->metric_type == METRIC_L2 ||
             quantizer->metric_type == METRIC_INNER_PRODUCT) &&
            quantizer->ntotal >= 256 && d >= 32 &&
            dynamic_cast<const IndexFlat*>(quantizer) != nullptr;
    if (flat_fast_q) {
        quantizer->search(
                n,
                x,
                cur_nprobe,
                coarse_dis.get(),
                idx.get(),
                params ? params->quantizer_params : nullptr);
    } else {
        constexpr idx_t kCoarseChunk = 16;
        const idx_t nchunks = (n + kCoarseChunk - 1) / kCoarseChunk;
        std::exception_ptr ex;
#pragma omp parallel for schedule(dynamic, 1) if (nchunks > 1)
        for (idx_t c = 0; c < nchunks; ++c) {
            try {
                idx_t i0 = c * kCoarseChunk;
                idx_t i1 = std::min(n, i0 + kCoarseChunk);
                quantizer->search(
                        i1 - i0,
                        x + static_cast<size_t>(i0) * d,
                        cur_nprobe,
                        coarse_dis.get() +
                                static_cast<size_t>(i0) * cur_nprobe,
                        idx.get() + static_cast<size_t>(i0) * cur_nprobe,
                        params ? params->quantizer_params : nullptr);
            } catch (...) {
                omp_capture_exception(ex);
            }
        }
        omp_rethrow_if_exception(ex);
    }
    double t1 = getmillisecs();

    // Stage 2: Identify active lists and compute list_bias ONCE per active
    // code (reading precomputed_table once sequentially instead of nprobe*n
    // times randomly).
    static thread_local std::vector<uint8_t> active;
    active.assign(nlist, 0);
    const size_t total_probes = static_cast<size_t>(n) * cur_nprobe;
    for (size_t p = 0; p < total_probes; ++p) {
        idx_t key = idx[p];
        if (key >= 0) {
            FAISS_THROW_IF_NOT_FMT(
                    key < static_cast<idx_t>(nlist),
                    "Invalid key=%" PRId64 " nlist=%zd\n",
                    key,
                    nlist);
            active[key] = 1;
        }
    }

    static thread_local std::vector<size_t> list_ofs;
    list_ofs.assign(nlist + 1, 0);
    static thread_local std::vector<idx_t> active_lists;
    active_lists.clear();
    if (active_lists.capacity() < nlist) {
        active_lists.reserve(nlist);
    }
    size_t total_active_codes = 0;
    for (size_t l = 0; l < nlist; ++l) {
        list_ofs[l] = total_active_codes;
        if (active[l] && !invlists->is_empty(l, inverted_list_context)) {
            size_t ls = invlists->list_size(l);
            if (ls > 0) {
                active_lists.push_back(static_cast<idx_t>(l));
                total_active_codes += ls;
            }
        }
    }
    list_ofs[nlist] = total_active_codes;

    // Memory safety guard for huge indexes (>64 MB of bias floats).
    if (total_active_codes > (16ULL << 20)) {
        search_preassigned(
                n,
                x,
                k,
                idx.get(),
                coarse_dis.get(),
                distances,
                labels,
                false,
                params);
        return;
    }

    static thread_local std::vector<float> all_list_bias;
    if (all_list_bias.size() < total_active_codes) {
        all_list_bias.resize(total_active_codes);
    }
    const idx_t* active_lists_ptr = active_lists.data();
    const size_t n_active_lists = active_lists.size();
    const size_t* list_ofs_ptr = list_ofs.data();
    float* all_list_bias_ptr = all_list_bias.data();
    const float* pre_base = precomputed_table.data();
    const size_t pre_list_stride = M * ksub;

    size_t nlistv = 0, ndis = 0, nheap = 0;
    std::exception_ptr ex;
    std::atomic<bool> interrupt{false};

    with_simd_level([&]<SIMDLevel SL>() {
        constexpr size_t W = pq_code_distance::pq_group_width<SL>();
        const bool can_transpose =
                (W >= 8 && static_cast<size_t>(n) >= W &&
                 M * ksub * W * sizeof(float) <= (4ULL << 20));
        bool use_transposed_groups = false;
        static thread_local std::vector<uint32_t> cnt;
        static thread_local std::vector<idx_t> q_ord;
        if (can_transpose) {
            cnt.assign(nlist + 2, 0);
            for (idx_t q = 0; q < n; ++q) {
                idx_t c0 = idx[static_cast<size_t>(q) * cur_nprobe];
                size_t b = (c0 >= 0 && c0 < static_cast<idx_t>(nlist))
                        ? static_cast<size_t>(c0) + 1
                        : 0;
                cnt[b + 1]++;
            }
            size_t n_unique_c0 = 0;
            for (size_t b = 1; b <= nlist; ++b) {
                if (cnt[b + 1] > 0) {
                    n_unique_c0++;
                }
            }
            // Only use W-wide transposed groups when queries share primary
            // centroids; on uniform/isotropic data most W lanes are wasted and
            // L2 thrashes on the transposed LUT.
            use_transposed_groups =
                    (n_unique_c0 > 0 && static_cast<size_t>(n) * 2 >= n_unique_c0 * 5);
        }

        // Sort queries by primary coarse centroid idx[q, 0] (tie-broken by
        // idx[q, 1]) so consecutive groups of W queries share 70-95% of their
        // nprobe lists, turning scalar 4-byte gathers into aligned W-wide
        // SIMD vaddps (16 queries/instruction on AVX-512, 8 on AVX2)!
        if (use_transposed_groups) {
            if (q_ord.size() < static_cast<size_t>(n)) {
                q_ord.resize(n);
            }
            for (size_t b = 0; b <= nlist; ++b) {
                cnt[b + 1] += cnt[b];
            }
            static thread_local std::vector<uint32_t> pos;
            pos.assign(cnt.begin(), cnt.begin() + nlist + 1);
            for (idx_t q = 0; q < n; ++q) {
                idx_t c0 = idx[static_cast<size_t>(q) * cur_nprobe];
                size_t b = (c0 >= 0 && c0 < static_cast<idx_t>(nlist))
                        ? static_cast<size_t>(c0) + 1
                        : 0;
                q_ord[pos[b]++] = q;
            }
            if (cur_nprobe >= 2) {
                for (size_t b = 1; b <= nlist; ++b) {
                    const uint32_t s = cnt[b], e = cnt[b + 1];
                    if (e - s > 1) {
                        std::sort(
                                q_ord.begin() + s,
                                q_ord.begin() + e,
                                [&](idx_t a, idx_t c) {
                                    return idx[static_cast<size_t>(a) *
                                                       cur_nprobe +
                                               1] <
                                            idx[static_cast<size_t>(c) *
                                                        cur_nprobe +
                                                1];
                                });
                    }
                }
            }
        }

        const idx_t* q_ord_ptr = q_ord.data();

        // Single OpenMP parallel region fusing Stage 2 (list_bias) and Stage 3
        // (centroid-clustered W-wide transposed SIMD scan).
#pragma omp parallel reduction(+ : nlistv, ndis, nheap)
        {
#pragma omp for schedule(dynamic, 16)
            for (int64_t ai = 0; ai < static_cast<int64_t>(n_active_lists);
                 ++ai) {
                const idx_t l = active_lists_ptr[ai];
                const size_t ls = invlists->list_size(l);
                InvertedLists::ScopedCodes scodes(invlists, l);
                pq_code_distance::pq_distances_8bit_impl<SL>(
                        M,
                        pre_base + static_cast<size_t>(l) * pre_list_stride,
                        scodes.get(),
                        ls,
                        all_list_bias_ptr + list_ofs_ptr[l]);
            }

            if (use_transposed_groups) {
                struct GroupList {
                    idx_t l;
                    uint32_t qmask;
                    float cdis[W];
                };
                static thread_local std::vector<float> tls_T_lut;
                const size_t lut_floats = M * ksub * W + 16;
                if (tls_T_lut.size() < lut_floats) {
                    tls_T_lut.resize(lut_floats);
                }
                float* T_lut = reinterpret_cast<float*>(
                        (reinterpret_cast<uintptr_t>(tls_T_lut.data()) + 63) &
                        ~uintptr_t(63));

                std::vector<float> local_dis(W * k);
                std::vector<idx_t> local_ids(W * k);
                std::vector<int32_t> list_to_slot(nlist, -1);
                std::vector<GroupList> glists;
                glists.reserve(W * cur_nprobe);

                const idx_t n_groups =
                        (n + static_cast<idx_t>(W) - 1) / static_cast<idx_t>(W);

#pragma omp for schedule(guided, 1)
                for (idx_t g = 0; g < n_groups; ++g) {
                    if (interrupt.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    try {
                        const size_t g_start = static_cast<size_t>(g) * W;
                        const size_t nq_g =
                                std::min<size_t>(W, static_cast<size_t>(n) - g_start);
                        const float* qs[W];
                        float* hd_ptrs[W];
                        int64_t* hi_ptrs[W];
                        idx_t qids[W];

                        for (size_t u = 0; u < nq_g; ++u) {
                            const idx_t q = q_ord_ptr[g_start + u];
                            qids[u] = q;
                            qs[u] = x + static_cast<size_t>(q) * d;
                            hd_ptrs[u] = local_dis.data() + u * k;
                            hi_ptrs[u] = local_ids.data() + u * k;
                            if (do_heap_init) {
                                heap_heapify<CMax<float, idx_t>>(
                                        k, hd_ptrs[u], hi_ptrs[u]);
                            } else {
                                std::memcpy(
                                        hd_ptrs[u],
                                        distances + static_cast<size_t>(q) * k,
                                        sizeof(float) * k);
                                std::memcpy(
                                        hi_ptrs[u],
                                        labels + static_cast<size_t>(q) * k,
                                        sizeof(idx_t) * k);
                            }
                        }

                        // Fused GEMM directly into L2-hot T_lut[M][256][W].
                        pq_code_distance::pq_compute_neg2_ip_table_group_impl<
                                SL>(
                                M, pq.dsub, pq.centroids.data(), nq_g, qs, T_lut);

                        // Deduplicate union of probed lists for this W-query group.
                        glists.clear();
                        for (size_t u = 0; u < nq_g; ++u) {
                            const idx_t q = qids[u];
                            const idx_t* q_keys =
                                    idx.get() + static_cast<size_t>(q) * cur_nprobe;
                            const float* q_cdis = coarse_dis.get() +
                                    static_cast<size_t>(q) * cur_nprobe;
                            const uint32_t bit = uint32_t(1) << u;
                            for (size_t ik = 0; ik < cur_nprobe; ++ik) {
                                const idx_t l = q_keys[ik];
                                if (l < 0 ||
                                    invlists->is_empty(
                                            l, inverted_list_context)) {
                                    continue;
                                }
                                int32_t slot = list_to_slot[l];
                                if (slot < 0) {
                                    slot = static_cast<int32_t>(glists.size());
                                    list_to_slot[l] = slot;
                                    GroupList gl;
                                    gl.l = l;
                                    gl.qmask = bit;
                                    std::memset(gl.cdis, 0, sizeof(gl.cdis));
                                    gl.cdis[u] = q_cdis[ik];
                                    glists.push_back(gl);
                                } else if ((glists[slot].qmask & bit) == 0) {
                                    glists[slot].qmask |= bit;
                                    glists[slot].cdis[u] = q_cdis[ik];
                                } else {
                                    // Duplicate probe by same query: separate entry.
                                    GroupList gl;
                                    gl.l = l;
                                    gl.qmask = bit;
                                    std::memset(gl.cdis, 0, sizeof(gl.cdis));
                                    gl.cdis[u] = q_cdis[ik];
                                    glists.push_back(gl);
                                }
                            }
                        }

                        for (const auto& gl : glists) {
                            list_to_slot[gl.l] = -1;
                        }

                        // Scan primary shared lists first so all W query
                        // thresholds tighten before sparse lists.
                        std::sort(
                                glists.begin(),
                                glists.end(),
                                [](const GroupList& a, const GroupList& b) {
                                    return __builtin_popcount(a.qmask) >
                                            __builtin_popcount(b.qmask);
                                });

                        for (const auto& gl : glists) {
                            const size_t ls = invlists->list_size(gl.l);
                            if (ls == 0) {
                                continue;
                            }
                            const size_t pop =
                                    static_cast<size_t>(__builtin_popcount(gl.qmask));
                            nlistv += pop;
                            ndis += ls * pop;

                            InvertedLists::ScopedCodes scodes(invlists, gl.l);
                            InvertedLists::ScopedIds sids(invlists, gl.l);
                            nheap += pq_code_distance::
                                    pq_scan_8bit_group_with_bias_impl<SL>(
                                            M,
                                            T_lut,
                                            all_list_bias_ptr +
                                                    list_ofs_ptr[gl.l],
                                            gl.cdis,
                                            gl.qmask,
                                            scodes.get(),
                                            sids.get(),
                                            ls,
                                            k,
                                            hd_ptrs,
                                            hi_ptrs);
                        }

                        for (size_t u = 0; u < nq_g; ++u) {
                            const idx_t q = qids[u];
                            if (do_heap_init) {
                                heap_reorder<CMax<float, idx_t>>(
                                        k, hd_ptrs[u], hi_ptrs[u]);
                            }
                            std::memcpy(
                                    distances + static_cast<size_t>(q) * k,
                                    hd_ptrs[u],
                                    sizeof(float) * k);
                            std::memcpy(
                                    labels + static_cast<size_t>(q) * k,
                                    hi_ptrs[u],
                                    sizeof(idx_t) * k);
                        }
                        InterruptCallback::check();
                    } catch (...) {
                        omp_capture_exception(ex, [&] { interrupt = true; });
                    }
                }
            } else {
                static thread_local std::vector<float> neg2_tab;
                static thread_local std::vector<float> local_dis;
                static thread_local std::vector<idx_t> local_ids;
                if (neg2_tab.size() < M * ksub) {
                    neg2_tab.resize(M * ksub);
                }
                if (local_dis.size() < static_cast<size_t>(k)) {
                    local_dis.resize(k);
                    local_ids.resize(k);
                }

#pragma omp for schedule(guided, 4)
                for (idx_t q = 0; q < n; ++q) {
                    if (interrupt.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    try {
                        float* out_dis = distances + static_cast<size_t>(q) * k;
                        idx_t* out_ids = labels + static_cast<size_t>(q) * k;
                        float* simi = local_dis.data();
                        idx_t* idxi = local_ids.data();
                        if (do_heap_init) {
                            heap_heapify<CMax<float, idx_t>>(k, simi, idxi);
                        } else {
                            std::memcpy(simi, out_dis, sizeof(float) * k);
                            std::memcpy(idxi, out_ids, sizeof(idx_t) * k);
                        }

                        const float* xq = x + static_cast<size_t>(q) * d;
                        pq_code_distance::pq_compute_neg2_ip_table_impl<SL>(
                                M, pq.dsub, pq.centroids.data(), xq, neg2_tab.data());

                        const idx_t* q_keys =
                                idx.get() + static_cast<size_t>(q) * cur_nprobe;
                        const float* q_cdis = coarse_dis.get() +
                                static_cast<size_t>(q) * cur_nprobe;

                        for (size_t ik = 0; ik < cur_nprobe; ++ik) {
                            const idx_t l = q_keys[ik];
                            if (l < 0 ||
                                invlists->is_empty(l, inverted_list_context)) {
                                continue;
                            }
                            const size_t ls = invlists->list_size(l);
                            if (ls == 0) {
                                continue;
                            }
                            nlistv++;
                            ndis += ls;

                            InvertedLists::ScopedCodes scodes(invlists, l);
                            InvertedLists::ScopedIds sids(invlists, l);
                            nheap += pq_code_distance::
                                    pq_scan_8bit_with_bias_impl<SL>(
                                            M,
                                            neg2_tab.data(),
                                            all_list_bias_ptr + list_ofs_ptr[l],
                                            q_cdis[ik],
                                            scodes.get(),
                                            sids.get(),
                                            ls,
                                            k,
                                            simi,
                                            idxi);
                        }

                        if (do_heap_init) {
                            heap_reorder<CMax<float, idx_t>>(k, simi, idxi);
                        }
                        std::memcpy(out_dis, simi, sizeof(float) * k);
                        std::memcpy(out_ids, idxi, sizeof(idx_t) * k);
                        InterruptCallback::check();
                    } catch (...) {
                        omp_capture_exception(ex, [&] { interrupt = true; });
                    }
                }
            }
        }
    });
    omp_rethrow_if_exception(ex);

    double t2 = getmillisecs();
    IndexIVFStats search_stats;
    search_stats.nq = n;
    search_stats.nlist = nlistv;
    search_stats.ndis = ndis;
    search_stats.nheap_updates = nheap;
    search_stats.quantization_time = t1 - t0;
    search_stats.search_time = t2 - t0;
    indexIVF_stats.add(search_stats);
}

InvertedListScanner* IndexIVFPQ::get_InvertedListScanner(
        bool store_pairs,
        const IDSelector* sel,
        const IVFSearchParameters*) const {
    return get_InvertedListScanner(
            store_pairs, sel, IndexIVFPQ::ScannerMode::Precomputed);
}

InvertedListScanner* IndexIVFPQ::get_InvertedListScanner(
        bool store_pairs,
        const IDSelector* sel,
        IndexIVFPQ::ScannerMode mode) const {
    return with_simd_level([&]<SIMDLevel SL>() -> InvertedListScanner* {
        return pq_code_distance::make_IVFPQInvertedListScanner<SL>(
                *this, store_pairs, sel, mode);
    });
}

IndexIVFPQStats indexIVFPQ_stats;

void IndexIVFPQStats::reset() {
    memset(this, 0, sizeof(*this));
}

IndexIVFPQ::IndexIVFPQ() {
    // initialize some runtime values
    use_precomputed_table = 0;
    scan_table_threshold = 0;
    do_polysemous_training = false;
    polysemous_ht = 0;
    polysemous_training = nullptr;
}

struct CodeCmp {
    const uint8_t* tab;
    size_t code_size;
    bool operator()(int a, int b) const {
        return cmp(a, b) > 0;
    }
    int cmp(int a, int b) const {
        return memcmp(tab + a * code_size, tab + b * code_size, code_size);
    }
};

size_t IndexIVFPQ::find_duplicates(idx_t* dup_ids, size_t* lims) const {
    size_t ngroup = 0;
    lims[0] = 0;
    for (size_t list_no = 0; list_no < nlist; list_no++) {
        size_t n = invlists->list_size(list_no);
        std::vector<int> ord(n);
        for (size_t i = 0; i < n; i++) {
            ord[i] = static_cast<int>(i);
        }
        InvertedLists::ScopedCodes codes(invlists, list_no);
        CodeCmp cs = {codes.get(), code_size};
        std::sort(ord.begin(), ord.end(), cs);

        InvertedLists::ScopedIds list_ids(invlists, list_no);
        int prev = -1; // all elements from prev to i-1 are equal
        for (size_t i = 0; i < n; i++) {
            if (prev >= 0 && cs.cmp(ord[prev], ord[i]) == 0) {
                // same as previous => remember
                if (static_cast<size_t>(prev + 1) == i) { // start new group
                    ngroup++;
                    lims[ngroup] = lims[ngroup - 1];
                    dup_ids[lims[ngroup]++] = list_ids[ord[prev]];
                }
                dup_ids[lims[ngroup]++] = list_ids[ord[i]];
            } else { // not same as previous.
                prev = static_cast<int>(i);
            }
        }
    }
    return ngroup;
}

} // namespace faiss
