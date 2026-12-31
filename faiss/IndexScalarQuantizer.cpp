/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/IndexScalarQuantizer.h>

#include <algorithm>
#include <cstdio>

#include <omp.h>

#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/expanded_scanners.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ScalarQuantizer.h>
#include <faiss/utils/utils.h>

namespace faiss {

/*******************************************************************
 * IndexScalarQuantizer implementation
 ********************************************************************/

IndexScalarQuantizer::IndexScalarQuantizer(
        int d_in,
        ScalarQuantizer::QuantizerType qtype,
        MetricType metric)
        : IndexFlatCodes(0, d_in, metric), sq(d_in, qtype) {
    is_trained = qtype == ScalarQuantizer::QT_fp16 ||
            qtype == ScalarQuantizer::QT_8bit_direct ||
            qtype == ScalarQuantizer::QT_bf16 ||
            qtype == ScalarQuantizer::QT_8bit_direct_signed;
    code_size = sq.code_size;
}

IndexScalarQuantizer::IndexScalarQuantizer()
        : IndexScalarQuantizer(0, ScalarQuantizer::QT_8bit) {}

void IndexScalarQuantizer::train(idx_t n, const float* x) {
    sq.train(n, x);
    is_trained = true;
}

void IndexScalarQuantizer::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    const IDSelector* sel = params ? params->sel : nullptr;

    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT(
            metric_type == METRIC_L2 || metric_type == METRIC_INNER_PRODUCT);

    if (n == 0) {
        return;
    }

    const bool is_sim = (metric_type == METRIC_INNER_PRODUCT);
    const int max_nt = omp_get_max_threads();

    // Fast Path 1: Multi-query K4-packed VNNI (AVX-512) / u8*i8 (AVX2)
    // micro-GEMM for QT_8bit (both L2 and IP!) via our list-major SQ8 scanner.
    // Avoids reading the entire code matrix n times from DRAM!
    if (!sel && n >= 4 && ntotal >= 64) {
        std::unique_ptr<InvertedListScanner> probe_scanner(
                sq.select_InvertedListScanner(
                        metric_type, nullptr, false, nullptr));
        if (probe_scanner && probe_scanner->supports_list_major()) {
            const size_t n_sz = static_cast<size_t>(n);
            const size_t k_sz = static_cast<size_t>(k);
            const size_t nt_sz = static_cast<size_t>(ntotal);
            constexpr size_t kTile = 2048;
            constexpr size_t kQChunk = 48;

            const bool use_db_par =
                    (max_nt > 1 && n_sz <= 64 && nt_sz >= 2048);
            if (use_db_par) {
                const int use_nt = std::min<int>(
                        max_nt,
                        std::max<int>(1, static_cast<int>(nt_sz / 1024)));
                std::vector<float> thr_dis(
                        static_cast<size_t>(use_nt) * n_sz * k_sz);
                std::vector<idx_t> thr_ids(
                        static_cast<size_t>(use_nt) * n_sz * k_sz);

#pragma omp parallel num_threads(use_nt)
                {
                    const int tid = omp_get_thread_num();
                    const size_t j_begin =
                            static_cast<size_t>(tid) * nt_sz / use_nt;
                    const size_t j_end =
                            static_cast<size_t>(tid + 1) * nt_sz / use_nt;
                    float* my_dis =
                            thr_dis.data() + static_cast<size_t>(tid) * n_sz * k_sz;
                    idx_t* my_ids =
                            thr_ids.data() + static_cast<size_t>(tid) * n_sz * k_sz;
                    for (size_t q = 0; q < n_sz; ++q) {
                        if (is_sim) {
                            minheap_heapify(k_sz, my_dis + q * k_sz, my_ids + q * k_sz);
                        } else {
                            maxheap_heapify(k_sz, my_dis + q * k_sz, my_ids + q * k_sz);
                        }
                    }

                    std::unique_ptr<InvertedListScanner> scanner(
                            sq.select_InvertedListScanner(
                                    metric_type, nullptr, false, nullptr));
                    std::vector<const float*> q_ptrs(kQChunk);
                    std::vector<float> q_cdis(kQChunk, 0.0f);
                    std::vector<InvertedListScanner::MultiQueryHits> hits(kQChunk);
                    std::vector<idx_t> tile_ids(kTile);

                    for (size_t j0 = j_begin; j0 < j_end; j0 += kTile) {
                        const size_t bny = std::min(kTile, j_end - j0);
                        for (size_t r = 0; r < bny; ++r) {
                            tile_ids[r] = static_cast<idx_t>(j0 + r);
                        }
                        const uint8_t* tile_codes =
                                codes.data() + j0 * code_size;
                        for (size_t q0 = 0; q0 < n_sz; q0 += kQChunk) {
                            const size_t chunk = std::min(kQChunk, n_sz - q0);
                            for (size_t u = 0; u < chunk; ++u) {
                                q_ptrs[u] = x + (q0 + u) * d;
                                hits[u].reset(my_dis[(q0 + u) * k_sz], k_sz);
                            }
                            scanner->scan_codes_multi_query(
                                    chunk,
                                    q_ptrs.data(),
                                    q_cdis.data(),
                                    0,
                                    bny,
                                    tile_codes,
                                    tile_ids.data(),
                                    hits.data());
                            for (size_t u = 0; u < chunk; ++u) {
                                const size_t nh = hits[u].ids.size();
                                if (nh == 0) {
                                    continue;
                                }
                                float* hd = my_dis + (q0 + u) * k_sz;
                                idx_t* hi = my_ids + (q0 + u) * k_sz;
                                const float* src_d = hits[u].dis.data();
                                const idx_t* src_i = hits[u].ids.data();
                                if (is_sim) {
                                    for (size_t r = 0; r < nh; ++r) {
                                        if (src_d[r] > hd[0]) {
                                            minheap_replace_top(
                                                    k_sz, hd, hi, src_d[r], src_i[r]);
                                        }
                                    }
                                } else {
                                    for (size_t r = 0; r < nh; ++r) {
                                        if (src_d[r] < hd[0]) {
                                            maxheap_replace_top(
                                                    k_sz, hd, hi, src_d[r], src_i[r]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for (size_t q = 0; q < n_sz; ++q) {
                    float* D = distances + q * k_sz;
                    idx_t* I = labels + q * k_sz;
                    if (is_sim) {
                        minheap_heapify(k_sz, D, I);
                    } else {
                        maxheap_heapify(k_sz, D, I);
                    }
                    for (int t = 0; t < use_nt; ++t) {
                        const float* td =
                                thr_dis.data() + (static_cast<size_t>(t) * n_sz + q) * k_sz;
                        const idx_t* ti =
                                thr_ids.data() + (static_cast<size_t>(t) * n_sz + q) * k_sz;
                        if (is_sim) {
                            for (size_t r = 0; r < k_sz; ++r) {
                                if (ti[r] >= 0 && td[r] > D[0]) {
                                    minheap_replace_top(k_sz, D, I, td[r], ti[r]);
                                }
                            }
                        } else {
                            for (size_t r = 0; r < k_sz; ++r) {
                                if (ti[r] >= 0 && td[r] < D[0]) {
                                    maxheap_replace_top(k_sz, D, I, td[r], ti[r]);
                                }
                            }
                        }
                    }
                    if (is_sim) {
                        minheap_reorder(k_sz, D, I);
                    } else {
                        maxheap_reorder(k_sz, D, I);
                    }
                }
            } else {
                const size_t n_qchunks = (n_sz + kQChunk - 1) / kQChunk;
#pragma omp parallel if (max_nt > 1 && n_qchunks > 1)
                {
                    std::unique_ptr<InvertedListScanner> scanner(
                            sq.select_InvertedListScanner(
                                    metric_type, nullptr, false, nullptr));
                    std::vector<const float*> q_ptrs(kQChunk);
                    std::vector<float> q_cdis(kQChunk, 0.0f);
                    std::vector<InvertedListScanner::MultiQueryHits> hits(kQChunk);
                    std::vector<idx_t> tile_ids(kTile);

#pragma omp for schedule(dynamic, 1)
                    for (int64_t qc = 0;
                         qc < static_cast<int64_t>(n_qchunks);
                         ++qc) {
                        const size_t q0 = static_cast<size_t>(qc) * kQChunk;
                        const size_t chunk = std::min(kQChunk, n_sz - q0);
                        for (size_t u = 0; u < chunk; ++u) {
                            if (is_sim) {
                                minheap_heapify(
                                        k_sz,
                                        distances + (q0 + u) * k_sz,
                                        labels + (q0 + u) * k_sz);
                            } else {
                                maxheap_heapify(
                                        k_sz,
                                        distances + (q0 + u) * k_sz,
                                        labels + (q0 + u) * k_sz);
                            }
                            q_ptrs[u] = x + (q0 + u) * d;
                        }
                        for (size_t j0 = 0; j0 < nt_sz; j0 += kTile) {
                            const size_t bny = std::min(kTile, nt_sz - j0);
                            for (size_t r = 0; r < bny; ++r) {
                                tile_ids[r] = static_cast<idx_t>(j0 + r);
                            }
                            for (size_t u = 0; u < chunk; ++u) {
                                hits[u].reset(
                                        distances[(q0 + u) * k_sz], k_sz);
                            }
                            scanner->scan_codes_multi_query(
                                    chunk,
                                    q_ptrs.data(),
                                    q_cdis.data(),
                                    0,
                                    bny,
                                    codes.data() + j0 * code_size,
                                    tile_ids.data(),
                                    hits.data());
                            for (size_t u = 0; u < chunk; ++u) {
                                const size_t nh = hits[u].ids.size();
                                if (nh == 0) {
                                    continue;
                                }
                                float* hd = distances + (q0 + u) * k_sz;
                                idx_t* hi = labels + (q0 + u) * k_sz;
                                const float* src_d = hits[u].dis.data();
                                const idx_t* src_i = hits[u].ids.data();
                                if (is_sim) {
                                    for (size_t r = 0; r < nh; ++r) {
                                        if (src_d[r] > hd[0]) {
                                            minheap_replace_top(
                                                    k_sz, hd, hi, src_d[r], src_i[r]);
                                        }
                                    }
                                } else {
                                    for (size_t r = 0; r < nh; ++r) {
                                        if (src_d[r] < hd[0]) {
                                            maxheap_replace_top(
                                                    k_sz, hd, hi, src_d[r], src_i[r]);
                                        }
                                    }
                                }
                            }
                        }
                        for (size_t u = 0; u < chunk; ++u) {
                            if (is_sim) {
                                minheap_reorder(
                                        k_sz,
                                        distances + (q0 + u) * k_sz,
                                        labels + (q0 + u) * k_sz);
                            } else {
                                maxheap_reorder(
                                        k_sz,
                                        distances + (q0 + u) * k_sz,
                                        labels + (q0 + u) * k_sz);
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // Fast Path 2: DB-parallel scan for small n < max_threads across ALL
    // ScalarQuantizer types (SQ8, SQ4, SQ6, SQfp16, SQbf16, SQ8_uniform, etc.)
    if (!sel && max_nt > 1 && n < max_nt && ntotal >= 2048 &&
        static_cast<size_t>(n) * static_cast<size_t>(k) <= (1ULL << 16)) {
        const size_t n_sz = static_cast<size_t>(n);
        const size_t k_sz = static_cast<size_t>(k);
        const size_t nt_sz = static_cast<size_t>(ntotal);
        const int use_nt = std::min<int>(
                max_nt, std::max<int>(1, static_cast<int>(nt_sz / 1024)));
        std::vector<float> thr_dis(static_cast<size_t>(use_nt) * n_sz * k_sz);
        std::vector<idx_t> thr_ids(static_cast<size_t>(use_nt) * n_sz * k_sz);

#pragma omp parallel num_threads(use_nt)
        {
            const int tid = omp_get_thread_num();
            const size_t j_begin = static_cast<size_t>(tid) * nt_sz / use_nt;
            const size_t j_end = static_cast<size_t>(tid + 1) * nt_sz / use_nt;
            const size_t local_n = j_end - j_begin;
            float* my_dis =
                    thr_dis.data() + static_cast<size_t>(tid) * n_sz * k_sz;
            idx_t* my_ids =
                    thr_ids.data() + static_cast<size_t>(tid) * n_sz * k_sz;

            std::unique_ptr<InvertedListScanner> scanner(
                    sq.select_InvertedListScanner(
                            metric_type, nullptr, true, nullptr));
            scanner->list_no = 0;
            for (size_t q = 0; q < n_sz; ++q) {
                float* D = my_dis + q * k_sz;
                idx_t* I = my_ids + q * k_sz;
                if (is_sim) {
                    minheap_heapify(k_sz, D, I);
                } else {
                    maxheap_heapify(k_sz, D, I);
                }
                if (local_n > 0) {
                    scanner->set_query(x + q * d);
                    scanner->scan_codes(
                            local_n,
                            codes.data() + j_begin * code_size,
                            nullptr,
                            D,
                            I,
                            k_sz);
                    for (size_t r = 0; r < k_sz; ++r) {
                        if (I[r] >= 0) {
                            I[r] += static_cast<idx_t>(j_begin);
                        }
                    }
                }
            }
        }

        for (size_t q = 0; q < n_sz; ++q) {
            float* D = distances + q * k_sz;
            idx_t* I = labels + q * k_sz;
            if (is_sim) {
                minheap_heapify(k_sz, D, I);
            } else {
                maxheap_heapify(k_sz, D, I);
            }
            for (int t = 0; t < use_nt; ++t) {
                const float* td =
                        thr_dis.data() + (static_cast<size_t>(t) * n_sz + q) * k_sz;
                const idx_t* ti =
                        thr_ids.data() + (static_cast<size_t>(t) * n_sz + q) * k_sz;
                if (is_sim) {
                    for (size_t r = 0; r < k_sz; ++r) {
                        if (ti[r] >= 0 && td[r] > D[0]) {
                            minheap_replace_top(k_sz, D, I, td[r], ti[r]);
                        }
                    }
                } else {
                    for (size_t r = 0; r < k_sz; ++r) {
                        if (ti[r] >= 0 && td[r] < D[0]) {
                            maxheap_replace_top(k_sz, D, I, td[r], ti[r]);
                        }
                    }
                }
            }
            if (is_sim) {
                minheap_reorder(k_sz, D, I);
            } else {
                maxheap_reorder(k_sz, D, I);
            }
        }
        return;
    }

#pragma omp parallel
    {
        std::unique_ptr<InvertedListScanner> scanner(
                sq.select_InvertedListScanner(metric_type, nullptr, true, sel));

        scanner->list_no = 0; // directly the list number

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            float* D = distances + k * i;
            idx_t* I = labels + k * i;
            // re-order heap
            if (metric_type == METRIC_L2) {
                maxheap_heapify(k, D, I);
            } else {
                minheap_heapify(k, D, I);
            }
            scanner->set_query(x + i * d);
            scanner->scan_codes(ntotal, codes.data(), nullptr, D, I, k);

            // re-order heap
            if (metric_type == METRIC_L2) {
                maxheap_reorder(k, D, I);
            } else {
                minheap_reorder(k, D, I);
            }
        }
    }
}

FlatCodesDistanceComputer* IndexScalarQuantizer::get_FlatCodesDistanceComputer()
        const {
    ScalarQuantizer::SQDistanceComputer* dc =
            sq.get_distance_computer(metric_type);
    dc->code_size = sq.code_size;
    dc->codes = codes.data();
    return dc;
}

/* Codec interface */

void IndexScalarQuantizer::sa_encode(idx_t n, const float* x, uint8_t* bytes)
        const {
    FAISS_THROW_IF_NOT(is_trained);
    sq.compute_codes(x, bytes, n);
}

void IndexScalarQuantizer::sa_decode(idx_t n, const uint8_t* bytes, float* x)
        const {
    FAISS_THROW_IF_NOT(is_trained);
    sq.decode(bytes, x, n);
}

/*******************************************************************
 * IndexIVFScalarQuantizer implementation
 ********************************************************************/

IndexIVFScalarQuantizer::IndexIVFScalarQuantizer(
        Index* quantizer_,
        size_t d_,
        size_t nlist_,
        ScalarQuantizer::QuantizerType qtype,
        MetricType metric,
        bool by_residual_,
        bool own_invlists_)
        : IndexIVF(quantizer_, d_, nlist_, 0, metric, own_invlists_),
          sq(d_, qtype) {
    code_size = sq.code_size;
    this->by_residual = by_residual_;
    if (invlists) {
        // was not known at construction time
        invlists->code_size = code_size;
    }
    is_trained = false;
    if (qtype == ScalarQuantizer::QT_0bit) {
        by_residual = false;
        is_trained = true; // no training needed
    }
    if (ScalarQuantizer::TurboQuantRefine::is_turboq_full(qtype)) {
        by_residual = false;
    }
}

IndexIVFScalarQuantizer::IndexIVFScalarQuantizer() : IndexIVF() {
    by_residual = true;
}

void IndexIVFScalarQuantizer::train_encoder(
        idx_t n,
        const float* x,
        const idx_t* /*assign*/) {
    sq.train(n, x);
}

idx_t IndexIVFScalarQuantizer::train_encoder_num_vectors() const {
    return 100000;
}

void IndexIVFScalarQuantizer::encode_vectors(
        idx_t n,
        const float* x,
        const idx_t* list_nos,
        uint8_t* codes,
        bool include_listnos) const {
    if (sq.code_size == 0) {
        // QT_0bit: nothing to encode, but handle coarse codes if needed
        if (include_listnos) {
            size_t coarse_size = coarse_code_size();
            for (idx_t i = 0; i < n; i++) {
                int64_t list_no = list_nos[i];
                if (list_no >= 0) {
                    encode_listno(list_no, codes + i * coarse_size);
                }
            }
        }
        return;
    }
    std::unique_ptr<ScalarQuantizer::SQuantizer> squant(sq.select_quantizer());
    size_t coarse_size = include_listnos ? coarse_code_size() : 0;
    memset(codes, 0, (code_size + coarse_size) * n);

#pragma omp parallel if (n > 1000)
    {
        std::vector<float> residual(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            int64_t list_no = list_nos[i];
            if (list_no >= 0) {
                const float* xi = x + i * d;
                uint8_t* code = codes + i * (code_size + coarse_size);
                if (by_residual) {
                    quantizer->compute_residual(xi, residual.data(), list_no);
                    xi = residual.data();
                }
                if (coarse_size) {
                    encode_listno(list_no, code);
                }
                squant->encode_vector(xi, code + coarse_size);
            }
        }
    }
}

void IndexIVFScalarQuantizer::decode_vectors(
        idx_t n,
        const uint8_t* codes,
        const idx_t* list_nos,
        float* x) const {
    if (sq.code_size == 0 && list_nos) {
        // QT_0bit: reconstruct centroids if list_nos provided
        for (idx_t i = 0; i < n; i++) {
            quantizer->reconstruct(list_nos[i], x + i * d);
        }
        return;
    }
    FAISS_THROW_IF_NOT(is_trained);
    sq.decode(codes, x, n);
    if (by_residual) {
        FAISS_THROW_IF_NOT_MSG(
                list_nos, "decode_vectors with by_residual requires list_nos");
#pragma omp parallel for if (n > 1000)
        for (idx_t i = 0; i < n; i++) {
            std::vector<float> centroid(d);
            quantizer->reconstruct(list_nos[i], centroid.data());
            for (size_t j = 0; j < static_cast<size_t>(d); j++) {
                x[i * d + j] += centroid[j];
            }
        }
    }
}

void IndexIVFScalarQuantizer::sa_decode(idx_t n, const uint8_t* codes, float* x)
        const {
    if (sq.code_size == 0) {
        size_t coarse_size = coarse_code_size();
        for (idx_t i = 0; i < n; i++) {
            const uint8_t* code = codes + i * coarse_size;
            int64_t list_no = decode_listno(code);
            quantizer->reconstruct(list_no, x + i * d);
        }
        return;
    }
    std::unique_ptr<ScalarQuantizer::SQuantizer> squant(sq.select_quantizer());
    size_t coarse_size = coarse_code_size();

#pragma omp parallel if (n > 1000)
    {
        std::vector<float> residual(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            const uint8_t* code = codes + i * (code_size + coarse_size);
            int64_t list_no = decode_listno(code);
            float* xi = x + i * d;
            squant->decode_vector(code + coarse_size, xi);
            if (by_residual) {
                quantizer->reconstruct(list_no, residual.data());
                for (size_t j = 0; j < static_cast<size_t>(d); j++) {
                    xi[j] += residual[j];
                }
            }
        }
    }
}

void IndexIVFScalarQuantizer::add_core(
        idx_t n,
        const float* x,
        const idx_t* xids,
        const idx_t* coarse_idx,
        void* inverted_list_context) {
    FAISS_THROW_IF_NOT(is_trained);
    if (sq.code_size == 0) {
        // QT_0bit: just add IDs with empty codes
        uint8_t dummy_code = 0;
        DirectMapAdd dm_add(direct_map, n, xids);
        for (idx_t i = 0; i < n; i++) {
            int64_t list_no = coarse_idx[i];
            if (list_no >= 0) {
                int64_t id = xids ? xids[i] : ntotal + i;
                size_t ofs = invlists->add_entry(list_no, id, &dummy_code);
                dm_add.add(i, list_no, ofs);
            } else {
                dm_add.add(i, -1, 0);
            }
        }
        ntotal += n;
        return;
    }

    std::unique_ptr<ScalarQuantizer::SQuantizer> squant(sq.select_quantizer());

    DirectMapAdd dm_add(direct_map, n, xids);

#pragma omp parallel
    {
        std::vector<float> residual(d);
        std::vector<uint8_t> one_code(code_size);
        int nt = omp_get_num_threads();
        int rank = omp_get_thread_num();

        // each thread takes care of a subset of lists
        for (idx_t i = 0; i < n; i++) {
            int64_t list_no = coarse_idx[i];
            if (list_no >= 0 && list_no % nt == rank) {
                int64_t id = xids ? xids[i] : ntotal + i;

                const float* xi = x + i * d;
                if (by_residual) {
                    quantizer->compute_residual(xi, residual.data(), list_no);
                    xi = residual.data();
                }

                memset(one_code.data(), 0, code_size);
                squant->encode_vector(xi, one_code.data());

                size_t ofs = invlists->add_entry(
                        list_no, id, one_code.data(), inverted_list_context);

                dm_add.add(i, list_no, ofs);

            } else if (rank == 0 && list_no == -1) {
                dm_add.add(i, -1, 0);
            }
        }
    }

    ntotal += n;
}

InvertedListScanner* IndexIVFScalarQuantizer::get_InvertedListScanner(
        bool store_pairs,
        const IDSelector* sel,
        const IVFSearchParameters* search_params) const {
    if (!ScalarQuantizer::TurboQuantRefine::is_turboq_full(sq.qtype)) {
        return sq.select_InvertedListScanner(
                metric_type, quantizer, store_pairs, sel, by_residual);
    }

    // TurboQ full types: create a TQ-specific scanner that supports
    // search params (qb, int_qjl) and pre-screening.
    uint8_t tq_qb = 0;
    bool tq_int_qjl = false;
    if (auto* tp = dynamic_cast<const IVFSQTurboQSearchParameters*>(
                search_params)) {
        tq_qb = tp->qb;
        tq_int_qjl = tp->int_qjl;
    }
    using TurboQDC = ScalarQuantizer::TurboQuantRefine::DistanceComputer;
    auto* dc = static_cast<TurboQDC*>(sq.get_distance_computer(metric_type));
    dc->configure(tq_qb, tq_int_qjl);

    struct TQScanner : InvertedListScanner {
        std::unique_ptr<TurboQDC> dc;

        explicit TQScanner(
                TurboQDC* dc_in,
                bool store_pairs_in,
                const IDSelector* sel_in,
                bool keep_max_in)
                : InvertedListScanner(store_pairs_in, sel_in), dc(dc_in) {
            this->keep_max = keep_max_in;
        }

        void set_query(const float* query) override {
            dc->set_query(query);
        }

        void set_list(idx_t list_no_in, float) override {
            this->list_no = list_no_in;
        }

        float distance_to_code(const uint8_t* code) const final {
            return dc->distance_to_code(code);
        }

        size_t scan_codes(
                size_t list_size,
                const uint8_t* codes,
                const idx_t* ids,
                ResultHandler& handler) const override {
            dc->set_prescreen_threshold(&handler.threshold, !keep_max);
            size_t nup = run_scan_codes(*this, list_size, codes, ids, handler);
            dc->clear_prescreen_threshold();
            return nup;
        }
    };

    auto* scanner = new TQScanner(
            dc, store_pairs, sel, is_similarity_metric(metric_type));
    scanner->code_size = code_size;
    return scanner;
}

void IndexIVFScalarQuantizer::reconstruct_from_offset(
        int64_t list_no,
        int64_t offset,
        float* recons) const {
    if (sq.code_size == 0) {
        // QT_0bit: reconstruct from centroid
        quantizer->reconstruct(list_no, recons);
        return;
    }
    InvertedLists::ScopedCodes sc(invlists, list_no, offset);

    if (by_residual) {
        std::vector<float> centroid(d);
        quantizer->reconstruct(list_no, centroid.data());

        sq.decode(sc.get(), recons, 1);
        for (int i = 0; i < d; ++i) {
            recons[i] += centroid[i];
        }
    } else {
        sq.decode(sc.get(), recons, 1);
    }
}

} // namespace faiss
