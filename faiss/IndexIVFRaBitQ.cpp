/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexIVFRaBitQ.h>

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/RaBitQuantizer.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/expanded_scanners.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/rabitq_simd.h>

namespace faiss {

using rabitq_utils::SignBitFactorsWithError;

IndexIVFRaBitQ::IndexIVFRaBitQ(
        Index* quantizer_in,
        const size_t d_in,
        const size_t nlist_in,
        MetricType metric,
        bool own_invlists_in,
        uint8_t nb_bits_in)
        : IndexIVF(quantizer_in, d_in, nlist_in, 0, metric, own_invlists_in),
          rabitq(d_in, metric, nb_bits_in) {
    code_size = rabitq.code_size;
    if (own_invlists_in) {
        invlists->code_size = code_size;
    }
    is_trained = false;

    by_residual = true;
}

IndexIVFRaBitQ::IndexIVFRaBitQ() {
    by_residual = true;
}

void IndexIVFRaBitQ::train_encoder(
        idx_t n,
        const float* x,
        const idx_t* /*assign*/) {
    rabitq.train(n, x);
}

void IndexIVFRaBitQ::encode_vectors(
        idx_t n,
        const float* x,
        const idx_t* list_nos,
        uint8_t* codes,
        bool include_listnos) const {
    size_t coarse_size = include_listnos ? coarse_code_size() : 0;
    memset(codes, 0, (code_size + coarse_size) * n);

#pragma omp parallel if (n > 1000)
    {
        std::vector<float> centroid(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            int64_t list_no = list_nos[i];
            if (list_no >= 0) {
                const float* xi = x + i * d;
                uint8_t* code = codes + i * (code_size + coarse_size);

                // both by_residual and !by_residual lead to the same code
                quantizer->reconstruct(list_no, centroid.data());
                rabitq.compute_codes_core(
                        xi, code + coarse_size, 1, centroid.data());

                if (coarse_size) {
                    encode_listno(list_no, code);
                }
            }
        }
    }
}

void IndexIVFRaBitQ::decode_vectors(
        idx_t n,
        const uint8_t* codes,
        const idx_t* listnos,
        float* x) const {
#pragma omp parallel
    {
        std::vector<float> centroid(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            const uint8_t* code = codes + i * code_size;
            int64_t list_no = listnos[i];
            float* xi = x + i * d;

            quantizer->reconstruct(list_no, centroid.data());
            rabitq.decode_core(code, xi, 1, centroid.data());
        }
    }
}

void IndexIVFRaBitQ::add_core(
        idx_t n,
        const float* x,
        const idx_t* xids,
        const idx_t* precomputed_idx,
        void* inverted_list_context) {
    FAISS_THROW_IF_NOT(is_trained);

    DirectMapAdd dm_add(direct_map, n, xids);

#pragma omp parallel
    {
        std::vector<uint8_t> one_code(code_size);
        std::vector<float> centroid(d);

        int nt = omp_get_num_threads();
        int rank = omp_get_thread_num();

        // each thread takes care of a subset of lists
        for (idx_t i = 0; i < n; i++) {
            int64_t list_no = precomputed_idx[i];
            if (list_no >= 0 && list_no % nt == rank) {
                int64_t id = xids ? xids[i] : ntotal + i;

                const float* xi = x + i * d;

                // both by_residual and !by_residual lead to the same code
                quantizer->reconstruct(list_no, centroid.data());
                rabitq.compute_codes_core(
                        xi, one_code.data(), 1, centroid.data());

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

namespace {

struct RaBitInvertedListScanner : InvertedListScanner {
    using InvertedListScanner::scan_codes;
    const IndexIVFRaBitQ& ivf_rabitq;
    const IndexFlat* flat_quantizer = nullptr;

    std::vector<float> reconstructed_centroid;
    const float* centroid_ptr = nullptr;
    const float* query_ptr = nullptr;
    mutable bool dc_dirty = false;

    mutable std::unique_ptr<FlatCodesDistanceComputer> dc;
    mutable RaBitQDistanceComputer* rabitq_dc = nullptr;

    uint8_t qb = 0;
    bool centered = false;

    explicit RaBitInvertedListScanner(
            const IndexIVFRaBitQ& ivf_rabitq_in,
            bool store_pairs_in = false,
            const IDSelector* sel_in = nullptr,
            uint8_t qb_in = 0,
            bool centered_in = false)
            : InvertedListScanner(store_pairs_in, sel_in),
              ivf_rabitq{ivf_rabitq_in},
              flat_quantizer(
                      dynamic_cast<const IndexFlat*>(ivf_rabitq_in.quantizer)),
              qb{qb_in},
              centered(centered_in) {
        keep_max = is_similarity_metric(ivf_rabitq.metric_type);
        code_size = ivf_rabitq.code_size;
    }

    /// from now on we handle this query.
    void set_query(const float* query_vector_in) override {
        query_ptr = query_vector_in;
        dc_dirty = true;
    }

    /// following codes come from this inverted list
    void set_list(idx_t list_no_in, float /*coarse_dis*/) override {
        this->list_no = list_no_in;

        if (flat_quantizer != nullptr) {
            centroid_ptr = flat_quantizer->get_xb() +
                    static_cast<size_t>(list_no_in) * ivf_rabitq.d;
        } else {
            reconstructed_centroid.resize(ivf_rabitq.d);
            ivf_rabitq.quantizer->reconstruct(
                    list_no_in, reconstructed_centroid.data());
            centroid_ptr = reconstructed_centroid.data();
        }
        dc_dirty = true;
    }

    /// compute a single query-to-code distance
    float distance_to_code(const uint8_t* code) const final {
        ensure_dc_ready();
        return dc->distance_to_code(code);
    }

    size_t scan_codes(
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            ResultHandler& handler) const override {
        ensure_dc_ready();
        if (qb == 0 && ivf_rabitq.rabitq.nb_bits == 1) {
            return run_scan_codes(*this, list_size, codes, ids, handler);
        }

        return rabitq_dc->scan_codes_multibit(
                list_size,
                codes,
                ids,
                code_size,
                list_no,
                store_pairs,
                sel,
                keep_max,
                handler);
    }

    void ensure_dc_ready() const {
        if (!dc_dirty) {
            return;
        }
        if (query_ptr != nullptr && centroid_ptr != nullptr) {
            if (!dc) {
                dc.reset(ivf_rabitq.rabitq.get_distance_computer(
                        qb, nullptr, centered));
                rabitq_dc = dynamic_cast<RaBitQDistanceComputer*>(dc.get());
                FAISS_THROW_IF_NOT(rabitq_dc);
            }
            rabitq_dc->set_centroid(centroid_ptr);
            dc->set_query(query_ptr);
            dc_dirty = false;
        }
    }
};

} // namespace

InvertedListScanner* IndexIVFRaBitQ::get_InvertedListScanner(
        bool store_pairs,
        const IDSelector* sel,
        const IVFSearchParameters* search_params_in) const {
    uint8_t used_qb = qb;
    bool centered = false;
    if (auto params = dynamic_cast<const IVFRaBitQSearchParameters*>(
                search_params_in)) {
        used_qb = params->qb;
        centered = params->centered;
    }

    return new RaBitInvertedListScanner(
            *this, store_pairs, sel, used_qb, centered);
}

void IndexIVFRaBitQ::search_preassigned(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* assign,
        const float* centroid_dis,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* stats) const {
    const size_t cur_nprobe = params ? params->nprobe : this->nprobe;
    const IDSelector* sel = params ? params->sel : nullptr;
    const size_t max_codes = params ? params->max_codes : 0;
    uint8_t used_qb = qb;
    bool used_centered = false;
    if (auto rparams =
                dynamic_cast<const IVFRaBitQSearchParameters*>(params)) {
        used_qb = rparams->qb;
        used_centered = rparams->centered;
    }

    const bool do_heap_init = !(parallel_mode & PARALLEL_MODE_NO_HEAP_INIT);
    const int pmode = parallel_mode & ~PARALLEL_MODE_NO_HEAP_INIT;
    const bool any_early = params &&
            (params->max_lists_num != 0 || params->ensure_topk_full ||
             params->max_empty_result_buckets != 0);

    // Two-phase list-major pure-SIMD engine for 4-bit RaBitQ (nb_bits=4, qb=4):
    // Phase 1 scans every query's rank-0 (closest) list FIRST (lock-free) so
    // every query enters Phase 2 with a tight top-k threshold, preserving >95%
    // Stage-1 pruning while scanning each inverted list ONCE across queries
    // with 64B-aligned L1D sign bits, 1x precomputed popcount(x), and pure-SIMD
    // batch-4 Stage-2 (zero _pdep_u64).
    if (!(rabitq.nb_bits == 4 && used_qb == 4 && !used_centered &&
          !store_pairs && sel == nullptr && max_codes == 0 && !any_early &&
          do_heap_init && pmode == 0 && k > 0 && n >= 16 && cur_nprobe >= 2 &&
          (metric_type == MetricType::METRIC_L2 ||
           metric_type == MetricType::METRIC_INNER_PRODUCT))) {
        IndexIVF::search_preassigned(
                n,
                x,
                k,
                assign,
                centroid_dis,
                distances,
                labels,
                store_pairs,
                params,
                stats);
        return;
    }

    const size_t n_sz = static_cast<size_t>(n);
    const size_t k_sz = static_cast<size_t>(k);
    const size_t d_sz = static_cast<size_t>(d);
    const size_t code_size_base = (d_sz + 7) / 8;
    const size_t sign_stride = ((code_size_base + 63) / 64) * 64;
    const size_t pad_bytes = sign_stride - code_size_base;
    const size_t ex_offset = code_size_base + sizeof(SignBitFactorsWithError);
    const size_t ex_fac_offset = ex_offset + (d_sz * 3 + 7) / 8;
    const float inv_d_sqrt = 1.0f / std::sqrt(static_cast<float>(d_sz));
    const bool is_l2 = (metric_type == MetricType::METRIC_L2);
    constexpr float kCb3 = -7.5f;
    const IndexFlat* flat_q = dynamic_cast<const IndexFlat*>(quantizer);

    // Build Phase 1 CSR (rank 0 only) and Phase 2 CSR (ranks 1..nprobe-1)
    std::vector<uint32_t> p1_cnt(nlist, 0);
    std::vector<uint32_t> p2_cnt(nlist, 0);
    size_t p1_tot = 0;
    size_t p2_tot = 0;
    for (size_t q = 0; q < n_sz; ++q) {
        const idx_t* q_ids = assign + q * cur_nprobe;
        const idx_t l0 = q_ids[0];
        if (l0 >= 0 && static_cast<size_t>(l0) < nlist) {
            p1_cnt[static_cast<size_t>(l0)]++;
            p1_tot++;
        }
        for (size_t r = 1; r < cur_nprobe; ++r) {
            const idx_t lr = q_ids[r];
            if (lr >= 0 && static_cast<size_t>(lr) < nlist) {
                p2_cnt[static_cast<size_t>(lr)]++;
                p2_tot++;
            }
        }
    }

    std::vector<uint32_t> p1_off(nlist + 1, 0);
    std::vector<uint32_t> p2_off(nlist + 1, 0);
    for (size_t l = 0; l < nlist; ++l) {
        p1_off[l + 1] = p1_off[l] + p1_cnt[l];
        p2_off[l + 1] = p2_off[l] + p2_cnt[l];
    }
    std::vector<int> p1_qnos(p1_tot);
    std::vector<int> p2_qnos(p2_tot);
    std::vector<uint32_t> w1 = p1_off;
    std::vector<uint32_t> w2 = p2_off;
    for (size_t q = 0; q < n_sz; ++q) {
        const idx_t* q_ids = assign + q * cur_nprobe;
        const idx_t l0 = q_ids[0];
        if (l0 >= 0 && static_cast<size_t>(l0) < nlist) {
            p1_qnos[w1[static_cast<size_t>(l0)]++] = static_cast<int>(q);
        }
        for (size_t r = 1; r < cur_nprobe; ++r) {
            const idx_t lr = q_ids[r];
            if (lr >= 0 && static_cast<size_t>(lr) < nlist) {
                p2_qnos[w2[static_cast<size_t>(lr)]++] = static_cast<int>(q);
            }
        }
    }

    struct ListTask {
        size_t list_no;
        size_t list_size;
        uint32_t start;
        uint32_t end;
        uint64_t work;
    };
    std::vector<ListTask> p1_tasks;
    std::vector<ListTask> p2_tasks;
    p1_tasks.reserve(nlist);
    p2_tasks.reserve(nlist);
    constexpr uint32_t kMaxQPerTask = 32;
    for (size_t l = 0; l < nlist; ++l) {
        const uint32_t s1 = p1_off[l], e1 = p1_off[l + 1];
        const uint32_t s2 = p2_off[l], e2 = p2_off[l + 1];
        if (s1 == e1 && s2 == e2) {
            continue;
        }
        const size_t ls = invlists->list_size(l);
        if (ls == 0) {
            continue;
        }
        if (s1 < e1) {
            for (uint32_t p = s1; p < e1; p += kMaxQPerTask) {
                const uint32_t pe = std::min(e1, p + kMaxQPerTask);
                p1_tasks.push_back(
                        {l, ls, p, pe, static_cast<uint64_t>(pe - p) * ls});
            }
        }
        if (s2 < e2) {
            for (uint32_t p = s2; p < e2; p += kMaxQPerTask) {
                const uint32_t pe = std::min(e2, p + kMaxQPerTask);
                p2_tasks.push_back(
                        {l, ls, p, pe, static_cast<uint64_t>(pe - p) * ls});
            }
        }
    }
    auto by_work_desc = [](const ListTask& a, const ListTask& b) {
        return a.work > b.work;
    };
    std::sort(p1_tasks.begin(), p1_tasks.end(), by_work_desc);
    std::sort(p2_tasks.begin(), p2_tasks.end(), by_work_desc);

    const float neutral_f = is_l2 ? CMax<float, idx_t>::neutral()
                                  : CMin<float, idx_t>::neutral();
    struct alignas(64) QuerySync {
        std::atomic<uint8_t> lock{0};
        std::atomic<float> thr{0.0f};
    };
    std::vector<QuerySync> qsync(n_sz);
    const bool use_omp = (omp_get_max_threads() > 1);
    size_t ndis = 0;
    size_t nlist_visited = 0;
    size_t nheap_updates = 0;

#pragma omp parallel if (use_omp) \
        reduction(+ : ndis, nlist_visited, nheap_updates)
    {
        std::vector<float> tls_centroid(d_sz);
        std::vector<uint8_t> tls_compact_signs;
        std::vector<float> tls_x_popcnt;
        std::vector<float> tls_fac_l2;
        std::vector<float> tls_fac_neg2dp;
        std::vector<float> tls_fac_ferr;
        std::vector<uint32_t> tls_dots;
        std::vector<uint32_t> tls_ref_list;
        std::vector<float> tls_rotated_q(d_sz);
        std::vector<uint8_t> tls_rearranged_raw(code_size_base * 4);
        std::vector<uint8_t> tls_rearranged_pad(sign_stride * 4);
        std::vector<std::pair<float, idx_t>> tls_hits;

#pragma omp for schedule(static)
        for (int64_t q = 0; q < n; ++q) {
            float* g_dis = distances + q * k_sz;
            idx_t* g_ids = labels + q * k_sz;
            std::fill(g_dis, g_dis + k_sz, neutral_f);
            std::fill(g_ids, g_ids + k_sz, idx_t(-1));
            qsync[q].thr.store(neutral_f, std::memory_order_relaxed);
        }

        with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_VPOPCNT>(
                [&]<SIMDLevel SL>() {
                    auto extract_list = [&](size_t ls, const uint8_t* codes) {
                        tls_compact_signs.resize(ls * sign_stride);
                        tls_x_popcnt.resize(ls);
                        tls_fac_l2.resize(ls);
                        tls_fac_neg2dp.resize(ls);
                        tls_fac_ferr.resize(ls);
                        tls_dots.resize(ls);
                        for (size_t j = 0; j < ls; ++j) {
                            const uint8_t* c = codes + j * code_size;
                            uint8_t* dst =
                                    tls_compact_signs.data() + j * sign_stride;
                            std::memcpy(dst, c, code_size_base);
                            if (pad_bytes > 0) {
                                std::memset(dst + code_size_base, 0, pad_bytes);
                            }
                            uint32_t pc = 0;
                            size_t b = 0;
                            for (; b + 8 <= code_size_base; b += 8) {
                                uint64_t w;
                                std::memcpy(&w, dst + b, 8);
                                pc += static_cast<uint32_t>(std::popcount(w));
                            }
                            for (; b < code_size_base; ++b) {
                                pc += static_cast<uint32_t>(
                                        std::popcount(dst[b]));
                            }
                            tls_x_popcnt[j] = static_cast<float>(pc);
                            const auto* base_fac = reinterpret_cast<
                                    const SignBitFactorsWithError*>(
                                    c + code_size_base);
                            tls_fac_l2[j] = base_fac->or_minus_c_l2sqr;
                            tls_fac_neg2dp[j] =
                                    -2.0f * base_fac->dp_multiplier;
                            tls_fac_ferr[j] = base_fac->f_error;
                        }
                    };

                    auto prep_query = [&](const float* xq,
                                          const float* c_ptr,
                                          float& qr_l2,
                                          float& c1,
                                          float& c2,
                                          float& c34,
                                          float& g_error,
                                          float& qr_norm_ip,
                                          float& qr_base) {
                        float v_min = 0.0f;
                        float v_max = 0.0f;
                        size_t sum_qq = 0;
                        with_selected_simd_levels<
                                rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                                [&]<SIMDLevel QSL>() {
                                    rabitq::subtract_centroid_l2_minmax<QSL>(
                                            xq,
                                            c_ptr,
                                            d_sz,
                                            tls_rotated_q.data(),
                                            true,
                                            qr_l2,
                                            v_min,
                                            v_max);
                                    const float delta =
                                            (v_max - v_min) / 15.0f;
                                    if (delta <= 0.0f) {
                                        std::memset(
                                                tls_rearranged_raw.data(),
                                                0,
                                                code_size_base * 4);
                                    } else {
                                        rabitq::quantize_and_rearrange_q4<QSL>(
                                                tls_rotated_q.data(),
                                                d_sz,
                                                v_min,
                                                1.0f / delta,
                                                tls_rearranged_raw.data(),
                                                sum_qq);
                                    }
                                });
                        if (pad_bytes == 0) {
                            std::memcpy(
                                    tls_rearranged_pad.data(),
                                    tls_rearranged_raw.data(),
                                    sign_stride * 4);
                        } else {
                            for (size_t bp = 0; bp < 4; ++bp) {
                                uint8_t* dp = tls_rearranged_pad.data() +
                                        bp * sign_stride;
                                std::memcpy(
                                        dp,
                                        tls_rearranged_raw.data() +
                                                bp * code_size_base,
                                        code_size_base);
                                std::memset(dp + code_size_base, 0, pad_bytes);
                            }
                        }
                        const float delta = (v_max - v_min) / 15.0f;
                        c1 = 2.0f * delta * inv_d_sqrt;
                        c2 = 2.0f * v_min * inv_d_sqrt;
                        c34 = inv_d_sqrt * (delta * sum_qq + d_sz * v_min);
                        g_error = std::sqrt(qr_l2);
                        qr_norm_ip = is_l2 ? 0.0f : fvec_norm_L2sqr(xq, d_sz);
                        qr_base = is_l2 ? qr_l2
                                        : fvec_inner_product(xq, c_ptr, d_sz);
                    };

                    // PHASE 1: rank-0 lists only (lock-free, tightens every
                    // query's top-k threshold before Phase 2!)
#pragma omp for schedule(dynamic, 1)
                    for (int64_t ti = 0;
                         ti < static_cast<int64_t>(p1_tasks.size());
                         ++ti) {
                        const ListTask& task =
                                p1_tasks[static_cast<size_t>(ti)];
                        const size_t ls = task.list_size;
                        InvertedLists::ScopedCodes sc(invlists, task.list_no);
                        InvertedLists::ScopedIds si(invlists, task.list_no);
                        const uint8_t* codes = sc.get();
                        const idx_t* ids = si.get();
                        const float* c_ptr = flat_q
                                ? (flat_q->get_xb() + task.list_no * d_sz)
                                : (quantizer->reconstruct(
                                           task.list_no, tls_centroid.data()),
                                   tls_centroid.data());

                        extract_list(ls, codes);
                        nlist_visited += (task.end - task.start);
                        ndis += static_cast<size_t>(task.end - task.start) * ls;

                        const float* pop_arr = tls_x_popcnt.data();
                        const float* l2_arr = tls_fac_l2.data();
                        const float* n2dp_arr = tls_fac_neg2dp.data();
                        const float* ferr_arr = tls_fac_ferr.data();
                        uint32_t* dots_arr = tls_dots.data();

                        for (uint32_t p = task.start; p < task.end; ++p) {
                            const int qno = p1_qnos[p];
                            float qr_l2, c1, c2, c34, g_error, qr_norm_ip,
                                    qr_base;
                            prep_query(
                                    x + static_cast<size_t>(qno) * d_sz,
                                    c_ptr,
                                    qr_l2,
                                    c1,
                                    c2,
                                    c34,
                                    g_error,
                                    qr_norm_ip,
                                    qr_base);

                            rabitq::bitwise_q4_dots_compact<SL>(
                                    tls_rearranged_pad.data(),
                                    tls_compact_signs.data(),
                                    sign_stride,
                                    ls,
                                    dots_arr);

                            float* g_dis = distances + qno * k_sz;
                            idx_t* g_ids = labels + qno * k_sz;
                            size_t ref_idx[4];
                            int n_ref = 0;

                            auto flush_p1 = [&]() {
                                if (n_ref == 0) {
                                    return;
                                }
                                float ips[4];
                                if (n_ref == 4) {
                                    const uint8_t* sptrs[4];
                                    const uint8_t* eptrs[4];
                                    for (int u = 0; u < 4; ++u) {
                                        const uint8_t* c =
                                                codes + ref_idx[u] * code_size;
                                        sptrs[u] = c;
                                        eptrs[u] = c + ex_offset;
                                    }
                                    rabitq::multibit::compute_ip_3exbit_batch_4<
                                            SL>(
                                            sptrs,
                                            eptrs,
                                            tls_rotated_q.data(),
                                            d_sz,
                                            kCb3,
                                            ips);
                                } else {
                                    for (int u = 0; u < n_ref; ++u) {
                                        const uint8_t* c =
                                                codes + ref_idx[u] * code_size;
                                        ips[u] = rabitq::multibit::
                                                compute_inner_product<SL>(
                                                        c,
                                                        c + ex_offset,
                                                        tls_rotated_q.data(),
                                                        d_sz,
                                                        3,
                                                        kCb3);
                                    }
                                }
                                for (int u = 0; u < n_ref; ++u) {
                                    const size_t jj = ref_idx[u];
                                    const auto* ex_fac = reinterpret_cast<
                                            const rabitq_utils::
                                                    ExtraBitsFactors*>(
                                            codes + jj * code_size +
                                            ex_fac_offset);
                                    float dist = qr_base + ex_fac->f_add_ex +
                                            ex_fac->f_rescale_ex * ips[u];
                                    if (is_l2) {
                                        dist = std::max(0.0f, dist);
                                        if (dist < g_dis[0]) {
                                            heap_replace_top<
                                                    CMax<float, idx_t>>(
                                                    k_sz,
                                                    g_dis,
                                                    g_ids,
                                                    dist,
                                                    ids[jj]);
                                            nheap_updates++;
                                        }
                                    } else {
                                        if (dist > g_dis[0]) {
                                            heap_replace_top<
                                                    CMin<float, idx_t>>(
                                                    k_sz,
                                                    g_dis,
                                                    g_ids,
                                                    dist,
                                                    ids[jj]);
                                            nheap_updates++;
                                        }
                                    }
                                }
                                n_ref = 0;
                            };

                            if (is_l2) {
                                for (size_t j = 0; j < ls; ++j) {
                                    const float final_dot = c1 *
                                                    static_cast<float>(
                                                            dots_arr[j]) +
                                            c2 * pop_arr[j] - c34;
                                    const float est = std::max(
                                            0.0f,
                                            l2_arr[j] + qr_l2 +
                                                    n2dp_arr[j] * final_dot);
                                    const float lb = std::max(
                                            0.0f, est - ferr_arr[j] * g_error);
                                    if (lb < g_dis[0]) {
                                        ref_idx[n_ref++] = j;
                                        if (n_ref == 4) {
                                            flush_p1();
                                        }
                                    }
                                }
                            } else {
                                for (size_t j = 0; j < ls; ++j) {
                                    const float final_dot = c1 *
                                                    static_cast<float>(
                                                            dots_arr[j]) +
                                            c2 * pop_arr[j] - c34;
                                    const float pre = l2_arr[j] + qr_l2 +
                                            n2dp_arr[j] * final_dot;
                                    const float est =
                                            -0.5f * (pre - qr_norm_ip);
                                    const float ub =
                                            est + ferr_arr[j] * g_error;
                                    if (ub > g_dis[0]) {
                                        ref_idx[n_ref++] = j;
                                        if (n_ref == 4) {
                                            flush_p1();
                                        }
                                    }
                                }
                            }
                            flush_p1();
                            qsync[qno].thr.store(
                                    g_dis[0], std::memory_order_relaxed);
                        }
                    }

                    // Implicit barrier at end of Phase 1 omp for ensures every
                    // query now has its tight rank-0 threshold!

                    // PHASE 2: ranks 1..nprobe-1 list-major with tight
                    // thresholds (>95% Stage-1 pruning)
#pragma omp for schedule(dynamic, 1)
                    for (int64_t ti = 0;
                         ti < static_cast<int64_t>(p2_tasks.size());
                         ++ti) {
                        const ListTask& task =
                                p2_tasks[static_cast<size_t>(ti)];
                        const size_t ls = task.list_size;
                        InvertedLists::ScopedCodes sc(invlists, task.list_no);
                        InvertedLists::ScopedIds si(invlists, task.list_no);
                        const uint8_t* codes = sc.get();
                        const idx_t* ids = si.get();
                        const float* c_ptr = flat_q
                                ? (flat_q->get_xb() + task.list_no * d_sz)
                                : (quantizer->reconstruct(
                                           task.list_no, tls_centroid.data()),
                                   tls_centroid.data());

                        extract_list(ls, codes);
                        nlist_visited += (task.end - task.start);
                        ndis += static_cast<size_t>(task.end - task.start) * ls;

                        const float* pop_arr = tls_x_popcnt.data();
                        const float* l2_arr = tls_fac_l2.data();
                        const float* n2dp_arr = tls_fac_neg2dp.data();
                        const float* ferr_arr = tls_fac_ferr.data();
                        uint32_t* dots_arr = tls_dots.data();

                        for (uint32_t p = task.start; p < task.end; ++p) {
                            const int qno = p2_qnos[p];
                            float qr_l2, c1, c2, c34, g_error, qr_norm_ip,
                                    qr_base;
                            prep_query(
                                    x + static_cast<size_t>(qno) * d_sz,
                                    c_ptr,
                                    qr_l2,
                                    c1,
                                    c2,
                                    c34,
                                    g_error,
                                    qr_norm_ip,
                                    qr_base);

                            rabitq::bitwise_q4_dots_compact<SL>(
                                    tls_rearranged_pad.data(),
                                    tls_compact_signs.data(),
                                    sign_stride,
                                    ls,
                                    dots_arr);

                            const float thr = qsync[qno].thr.load(
                                    std::memory_order_relaxed);
                            tls_ref_list.clear();
                            if (is_l2) {
                                for (size_t j = 0; j < ls; ++j) {
                                    const float final_dot = c1 *
                                                    static_cast<float>(
                                                            dots_arr[j]) +
                                            c2 * pop_arr[j] - c34;
                                    const float est = std::max(
                                            0.0f,
                                            l2_arr[j] + qr_l2 +
                                                    n2dp_arr[j] * final_dot);
                                    const float lb = std::max(
                                            0.0f, est - ferr_arr[j] * g_error);
                                    if (lb < thr) {
                                        tls_ref_list.push_back(
                                                static_cast<uint32_t>(j));
                                    }
                                }
                            } else {
                                for (size_t j = 0; j < ls; ++j) {
                                    const float final_dot = c1 *
                                                    static_cast<float>(
                                                            dots_arr[j]) +
                                            c2 * pop_arr[j] - c34;
                                    const float pre = l2_arr[j] + qr_l2 +
                                            n2dp_arr[j] * final_dot;
                                    const float est =
                                            -0.5f * (pre - qr_norm_ip);
                                    const float ub =
                                            est + ferr_arr[j] * g_error;
                                    if (ub > thr) {
                                        tls_ref_list.push_back(
                                                static_cast<uint32_t>(j));
                                    }
                                }
                            }

                            const size_t nref = tls_ref_list.size();
                            if (nref == 0) {
                                continue;
                            }
                            tls_hits.clear();
                            size_t r = 0;
                            for (; r + 4 <= nref; r += 4) {
                                const uint8_t* sptrs[4];
                                const uint8_t* eptrs[4];
                                for (int u = 0; u < 4; ++u) {
                                    const uint8_t* c = codes +
                                            tls_ref_list[r + u] * code_size;
                                    sptrs[u] = c;
                                    eptrs[u] = c + ex_offset;
                                }
                                float ips[4];
                                rabitq::multibit::compute_ip_3exbit_batch_4<SL>(
                                        sptrs,
                                        eptrs,
                                        tls_rotated_q.data(),
                                        d_sz,
                                        kCb3,
                                        ips);
                                for (int u = 0; u < 4; ++u) {
                                    const size_t jj = tls_ref_list[r + u];
                                    const auto* ex_fac = reinterpret_cast<
                                            const rabitq_utils::
                                                    ExtraBitsFactors*>(
                                            codes + jj * code_size +
                                            ex_fac_offset);
                                    float dist = qr_base + ex_fac->f_add_ex +
                                            ex_fac->f_rescale_ex * ips[u];
                                    if (is_l2) {
                                        dist = std::max(0.0f, dist);
                                        if (dist < thr) {
                                            tls_hits.push_back({dist, ids[jj]});
                                        }
                                    } else if (dist > thr) {
                                        tls_hits.push_back({dist, ids[jj]});
                                    }
                                }
                            }
                            for (; r < nref; ++r) {
                                const size_t jj = tls_ref_list[r];
                                const uint8_t* c = codes + jj * code_size;
                                const auto* ex_fac = reinterpret_cast<
                                        const rabitq_utils::ExtraBitsFactors*>(
                                        c + ex_fac_offset);
                                const float ip = rabitq::multibit::
                                        compute_inner_product<SL>(
                                                c,
                                                c + ex_offset,
                                                tls_rotated_q.data(),
                                                d_sz,
                                                3,
                                                kCb3);
                                float dist = qr_base + ex_fac->f_add_ex +
                                        ex_fac->f_rescale_ex * ip;
                                if (is_l2) {
                                    dist = std::max(0.0f, dist);
                                    if (dist < thr) {
                                        tls_hits.push_back({dist, ids[jj]});
                                    }
                                } else if (dist > thr) {
                                    tls_hits.push_back({dist, ids[jj]});
                                }
                            }
                            if (tls_hits.empty()) {
                                continue;
                            }

                            float* g_dis = distances + qno * k_sz;
                            idx_t* g_ids = labels + qno * k_sz;
                            if (use_omp) {
                                auto& lk = qsync[qno].lock;
                                while (lk.exchange(
                                               1, std::memory_order_acquire) !=
                                       0) {
                                    while (lk.load(std::memory_order_relaxed) !=
                                           0) {
#if defined(__x86_64__) || defined(_M_X64)
                                        __builtin_ia32_pause();
#endif
                                    }
                                }
                            }
                            for (const auto& h : tls_hits) {
                                if (is_l2) {
                                    if (h.first < g_dis[0]) {
                                        heap_replace_top<CMax<float, idx_t>>(
                                                k_sz,
                                                g_dis,
                                                g_ids,
                                                h.first,
                                                h.second);
                                        nheap_updates++;
                                    }
                                } else {
                                    if (h.first > g_dis[0]) {
                                        heap_replace_top<CMin<float, idx_t>>(
                                                k_sz,
                                                g_dis,
                                                g_ids,
                                                h.first,
                                                h.second);
                                        nheap_updates++;
                                    }
                                }
                            }
                            qsync[qno].thr.store(
                                    g_dis[0], std::memory_order_relaxed);
                            if (use_omp) {
                                qsync[qno].lock.store(
                                        0, std::memory_order_release);
                            }
                        }
                    }
                });

#pragma omp for schedule(static)
        for (int64_t q = 0; q < n; ++q) {
            if (is_l2) {
                heap_reorder<CMax<float, idx_t>>(
                        k_sz, distances + q * k_sz, labels + q * k_sz);
            } else {
                heap_reorder<CMin<float, idx_t>>(
                        k_sz, distances + q * k_sz, labels + q * k_sz);
            }
        }
    }
    add_search_stats(n, nlist_visited, ndis, nheap_updates, stats);
}

void IndexIVFRaBitQ::reconstruct_from_offset(
        int64_t list_no,
        int64_t offset,
        float* recons) const {
    InvertedLists::ScopedCodes sc(invlists, list_no, offset);

    std::vector<float> centroid(d);
    quantizer->reconstruct(list_no, centroid.data());

    rabitq.decode_core(sc.get(), recons, 1, centroid.data());
}

void IndexIVFRaBitQ::sa_decode(idx_t n, const uint8_t* codes, float* x) const {
    size_t coarse_size = coarse_code_size();

#pragma omp parallel
    {
        std::vector<float> centroid(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            const uint8_t* code = codes + i * (code_size + coarse_size);
            int64_t list_no = decode_listno(code);
            float* xi = x + i * d;

            quantizer->reconstruct(list_no, centroid.data());
            rabitq.decode_core(code + coarse_size, xi, 1, centroid.data());
        }
    }
}

struct IVFRaBitDistanceComputer : DistanceComputer {
    const float* q = nullptr;
    const IndexIVFRaBitQ* parent = nullptr;

    void set_query(const float* x) override;

    float operator()(idx_t i) override;

    float symmetric_dis(idx_t i, idx_t j) override;
};

void IVFRaBitDistanceComputer::set_query(const float* x) {
    q = x;
}

float IVFRaBitDistanceComputer::operator()(idx_t i) {
    // find the appropriate list
    idx_t lo = parent->direct_map.get(i);
    uint64_t list_no = lo_listno(lo);
    uint64_t offset = lo_offset(lo);

    InvertedLists::ScopedCodes sc(parent->invlists, list_no, offset);

    // ok, we know the appropriate cluster that we need
    std::vector<float> centroid(parent->d);
    parent->quantizer->reconstruct(list_no, centroid.data());

    std::unique_ptr<FlatCodesDistanceComputer> dc(
            parent->rabitq.get_distance_computer(
                    parent->qb, centroid.data(), /*centered=*/false));
    dc->set_query(q);
    return dc->distance_to_code(sc.get());
}

float IVFRaBitDistanceComputer::symmetric_dis(idx_t /*i*/, idx_t /*j*/) {
    FAISS_THROW_MSG("Not implemented");
}

DistanceComputer* IndexIVFRaBitQ::get_distance_computer() const {
    IVFRaBitDistanceComputer* dc = new IVFRaBitDistanceComputer;
    dc->parent = this;
    return dc;
}

} // namespace faiss
