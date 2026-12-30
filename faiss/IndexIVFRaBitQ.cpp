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
#include <faiss/invlists/InvertedLists.h>
#include <faiss/utils/utils.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/rabitq_simd.h>
#include <faiss/utils/simd_impl/x86_isa_caps.h>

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

void IndexIVFRaBitQ::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params_in) const {
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT_MSG(quantizer, "IVF quantizer must not be null");
    FAISS_THROW_IF_NOT_MSG(is_trained, "IVF index is not trained");
    FAISS_THROW_IF_NOT_MSG(invlists, "IVF index has no inverted lists");
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "IndexIVF params have incorrect type");
    }
    const size_t cur_nprobe =
            std::min(nlist, params ? params->nprobe : this->nprobe);
    FAISS_THROW_IF_NOT(cur_nprobe > 0);

    const bool eligible = rabitq.nb_bits > 1 && rabitq.nb_bits <= 4 &&
            (parallel_mode & ~PARALLEL_MODE_NO_HEAP_INIT) == 0 &&
            !(parallel_mode & PARALLEL_MODE_NO_HEAP_INIT) && n >= 16 &&
            cur_nprobe >= 3 && d >= 32 && d <= 4096 && (d % 8) == 0 &&
            !invlists->use_iterator &&
            (!params ||
             (params->sel == nullptr && params->max_codes == 0 &&
              !params->ensure_topk_full)) &&
            static_cast<size_t>(n) * cur_nprobe >= 2 * nlist;
    if (!eligible) {
        IndexIVF::search(n, x, k, distances, labels, params_in);
        return;
    }

    static thread_local std::vector<idx_t> assign_buf;
    static thread_local std::vector<float> coarse_dis_buf;
    const size_t need = static_cast<size_t>(n) * cur_nprobe;
    if (assign_buf.size() < need) {
        assign_buf.resize(need);
        coarse_dis_buf.resize(need);
    }

    const double t0 = getmillisecs();
    quantizer->search(
            n,
            x,
            cur_nprobe,
            coarse_dis_buf.data(),
            assign_buf.data(),
            params ? params->quantizer_params : nullptr);
    const double t1 = getmillisecs();

    IndexIVFStats search_stats;
    search_preassigned(
            n,
            x,
            k,
            assign_buf.data(),
            coarse_dis_buf.data(),
            distances,
            labels,
            false,
            params,
            &search_stats);
    const double t2 = getmillisecs();
    search_stats.nq = n;
    search_stats.quantization_time += t1 - t0;
    search_stats.search_time += t2 - t0;
    indexIVF_stats.add(search_stats);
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

    // Zero-copy in-register query-major SIMD engine for 4-bit RaBitQ
    // (nb_bits=4, qb=4): walks each query's probed lists in exact sorted
    // coarse_dis order (rank 0..nprobe-1) for tightest Stage-1 threshold
    // pruning, scans strided sign bits + factors directly in-register (zero
    // memcpy, zero extract_list, zero spinlocks, zero barriers), and refines
    // surviving candidates with pure-SIMD batch-4 Stage-2 (zero _pdep_u64).
    if (!(rabitq.nb_bits == 4 && used_qb == 4 && !used_centered &&
          !store_pairs && sel == nullptr && max_codes == 0 && !any_early &&
          do_heap_init && pmode == 0 && k > 0 && n >= 1 && cur_nprobe >= 1 &&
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

    const size_t k_sz = static_cast<size_t>(k);
    const size_t d_sz = static_cast<size_t>(d);
    const size_t code_size_base = (d_sz + 7) / 8;
    const size_t ex_offset = code_size_base + sizeof(SignBitFactorsWithError);
    const size_t ex_fac_offset = ex_offset + (d_sz * 3 + 7) / 8;
    const float inv_d_sqrt = 1.0f / std::sqrt(static_cast<float>(d_sz));
    const bool is_l2 = (metric_type == MetricType::METRIC_L2);
    constexpr float kCb3 = -7.5f;
    const IndexFlat* flat_q = dynamic_cast<const IndexFlat*>(quantizer);
    const float neutral_f = is_l2 ? CMax<float, idx_t>::neutral()
                                  : CMin<float, idx_t>::neutral();
    const bool use_omp =
            (!omp_in_parallel() && omp_get_max_threads() > 1 && n > 1);
    const bool use_vbmi_vnni_s2 = x86_isa_caps::has_avx512_vbmi() &&
            x86_isa_caps::has_avx512_vnni() && d_sz >= 32 && (d_sz % 32) == 0;
    const float s2_err_scale = 7.5f * std::sqrt(static_cast<float>(d_sz));

    const size_t n_sz = static_cast<size_t>(n);
    const bool use_list_major =
            (n >= 16 && cur_nprobe >= 3 && d_sz >= 32 && d_sz <= 4096 &&
             (d_sz % 8) == 0 &&
             n_sz * cur_nprobe >= 2 * nlist &&
             (SIMDConfig::level == SIMDLevel::AVX2 ||
              SIMDConfig::level == SIMDLevel::AVX512 ||
              SIMDConfig::level == SIMDLevel::AVX512_VPOPCNT));

    if (use_list_major) {
        const size_t m_nib = d_sz >> 2;
        const size_t d_pad = (d_sz + 63) & ~size_t(63);
        const size_t sign_stride = (code_size_base + 63) & ~size_t(63);
        const size_t stride = (k_sz + 15) & ~size_t(15);
        const size_t p1_ranks = (k_sz > 32 && cur_nprobe >= 6) ? 3 : 2;
        const auto* ail = dynamic_cast<const ArrayInvertedLists*>(invlists);

        static thread_local std::vector<float> work_dis;
        static thread_local std::vector<idx_t> work_ids;
        if (work_dis.size() < n_sz * stride) {
            work_dis.resize(n_sz * stride);
            work_ids.resize(n_sz * stride);
        }
        float* work_dis_ptr = work_dis.data();
        idx_t* work_ids_ptr = work_ids.data();
        struct alignas(64) QuerySlotSync {
            std::atomic_flag flag = ATOMIC_FLAG_INIT;
            std::atomic<float> thr{0.0f};
        };
        std::unique_ptr<QuerySlotSync[]> q_locks(
                use_omp ? new QuerySlotSync[n_sz] : nullptr);

        // Build Phase-2 CSR (ranks r = p1_ranks..cur_nprobe-1) mapping list_no -> queries.
        static thread_local std::vector<uint32_t> l_counts;
        l_counts.assign(nlist + 1, 0);
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t* q_assign = assign + q * cur_nprobe;
            for (size_t r = p1_ranks; r < cur_nprobe; ++r) {
                const idx_t lno = q_assign[r];
                if (lno >= 0 && static_cast<size_t>(lno) < nlist) {
                    l_counts[static_cast<size_t>(lno) + 1]++;
                }
            }
        }
        static thread_local std::vector<idx_t> active_lists;
        active_lists.clear();
        if (active_lists.capacity() < nlist) {
            active_lists.reserve(nlist);
        }
        for (size_t l = 0; l < nlist; ++l) {
            const size_t ls_l =
                    ail ? ail->list_size(l) : invlists->list_size(l);
            if (l_counts[l + 1] > 0 && ls_l > 0) {
                active_lists.push_back(static_cast<idx_t>(l));
            }
            l_counts[l + 1] += l_counts[l];
        }
        static thread_local std::vector<uint32_t> l_pos;
        l_pos.assign(l_counts.begin(), l_counts.begin() + nlist);
        static thread_local std::vector<uint32_t> l_queries;
        if (l_queries.size() < l_counts[nlist]) {
            l_queries.resize(l_counts[nlist]);
        }
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t* q_assign = assign + q * cur_nprobe;
            for (size_t r = p1_ranks; r < cur_nprobe; ++r) {
                const idx_t lno = q_assign[r];
                if (lno >= 0 && static_cast<size_t>(lno) < nlist) {
                    l_queries[l_pos[static_cast<size_t>(lno)]++] =
                            static_cast<uint32_t>(q);
                }
            }
        }
        // LPT load balancing for skewed IVF lists.
        std::sort(
                active_lists.begin(),
                active_lists.end(),
                [&](idx_t a, idx_t b) {
                    const size_t ma = l_counts[a + 1] - l_counts[a];
                    const size_t mb = l_counts[b + 1] - l_counts[b];
                    const size_t la =
                            ail ? ail->list_size(a) : invlists->list_size(a);
                    const size_t lb =
                            ail ? ail->list_size(b) : invlists->list_size(b);
                    return ma * la > mb * lb;
                });

        // Order Phase-1 queries by primary centroid for L1D/L2 locality.
        static thread_local std::vector<idx_t> q_ord;
        const bool use_q_ord = use_omp && n >= 32 && nlist > 0 &&
                nlist <= (1ULL << 20);
        if (use_q_ord) {
            if (q_ord.size() < n_sz) {
                q_ord.resize(n_sz);
            }
            static thread_local std::vector<uint32_t> cnt;
            cnt.assign(nlist + 2, 0);
            for (size_t q = 0; q < n_sz; ++q) {
                const idx_t c0 = assign[q * cur_nprobe];
                const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
                        ? static_cast<size_t>(c0) + 1
                        : 0;
                cnt[b + 1]++;
            }
            for (size_t b = 0; b <= nlist; ++b) {
                cnt[b + 1] += cnt[b];
            }
            static thread_local std::vector<uint32_t> pos;
            pos.assign(cnt.begin(), cnt.begin() + nlist + 1);
            for (size_t q = 0; q < n_sz; ++q) {
                const idx_t c0 = assign[q * cur_nprobe];
                const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
                        ? static_cast<size_t>(c0) + 1
                        : 0;
                q_ord[pos[b]++] = static_cast<idx_t>(q);
            }
        }
        const uint32_t* l_counts_ptr = l_counts.data();
        const idx_t* active_lists_ptr = active_lists.data();
        const size_t n_active_lists = active_lists.size();
        const uint32_t* l_queries_ptr = l_queries.data();
        const idx_t* q_ord_ptr = q_ord.data();

        size_t ndis = 0;
        size_t nlist_visited = 0;
        size_t nheap_updates = 0;

#pragma omp parallel if (use_omp) \
        reduction(+ : ndis, nlist_visited, nheap_updates)
        {
            static thread_local std::vector<float> tls_centroid;
            static thread_local std::vector<float> tls_rotated_q;
            static thread_local std::vector<uint8_t> tls_rearranged_raw;
            static thread_local std::vector<uint8_t> tls_lut;
            static thread_local std::vector<float> tls_rot4;
            static thread_local std::vector<uint8_t> tls_lut4;
            static thread_local std::vector<uint32_t> tls_ref4;
            static thread_local std::vector<int8_t> tls_q_i8;
            static thread_local std::vector<uint32_t> tls_ref_list;
            static thread_local std::vector<uint32_t> tls_exact_ids;
            static thread_local std::vector<uint8_t> tls_nib_pack;
            static thread_local std::vector<uint8_t> tls_compact_signs;
            static thread_local std::vector<uint8_t> tls_q_planes;
            static thread_local std::vector<float> tls_pop;
            static thread_local std::vector<float> tls_fac0;
            static thread_local std::vector<float> tls_fac1;
            static thread_local std::vector<float> tls_fac2;
            static thread_local std::vector<uint8_t> tls_unpacked;
            static thread_local std::vector<uint8_t> tls_code_u8;
            static thread_local std::vector<float> tls_ex_add;
            static thread_local std::vector<float> tls_ex_rescale;
            static thread_local std::vector<float> tls_hit_dis;
            static thread_local std::vector<idx_t> tls_hit_ids;
            if (tls_centroid.size() < d_sz) {
                tls_centroid.resize(d_sz);
            }
            if (tls_rotated_q.size() < d_sz) {
                tls_rotated_q.resize(d_sz);
            }
            if (tls_rearranged_raw.size() < code_size_base * 4) {
                tls_rearranged_raw.resize(code_size_base * 4);
            }
            if (tls_q_planes.size() < sign_stride * 4) {
                tls_q_planes.assign(sign_stride * 4, 0);
            }
            if (tls_lut.size() < m_nib * 16) {
                tls_lut.resize(m_nib * 16);
            }
            if (tls_rot4.size() < 4 * d_sz) {
                tls_rot4.resize(4 * d_sz);
            }
            if (tls_lut4.size() < 4 * m_nib * 16) {
                tls_lut4.resize(4 * m_nib * 16);
            }
            if (tls_q_i8.size() < d_pad) {
                tls_q_i8.resize(d_pad, 0);
            }
            if (tls_ref_list.capacity() < 1024) {
                tls_ref_list.reserve(1024);
            }
            if (tls_exact_ids.capacity() < 1024) {
                tls_exact_ids.reserve(1024);
            }
            if (tls_hit_dis.capacity() < 256) {
                tls_hit_dis.reserve(256);
                tls_hit_ids.reserve(256);
            }

            with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_VPOPCNT>(
                    [&]<SIMDLevel SL>() {
                        constexpr size_t kBlk =
                                (SL == SIMDLevel::AVX512 ||
                                 SL == SIMDLevel::AVX512_VPOPCNT)
                                ? 64
                                : 32;
                        with_selected_simd_levels<
                                rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                                [&]<SIMDLevel QSL>() {
                                    // Phase 1: lock-free scan of ranks 0..p1_ranks-1.
#pragma omp for schedule(guided, 4)
                                    for (int64_t qi = 0; qi < n; ++qi) {
                                        const int64_t q =
                                                use_q_ord ? q_ord_ptr[qi] : qi;
                                        const float* xq =
                                                x + static_cast<size_t>(q) * d_sz;
                                        const idx_t* q_assign = assign +
                                                static_cast<size_t>(q) *
                                                        cur_nprobe;
                                        const float qr_norm_ip = is_l2
                                                ? 0.0f
                                                : fvec_norm_L2sqr(xq, d_sz);
                                        float* g_dis = work_dis_ptr +
                                                static_cast<size_t>(q) * stride;
                                        idx_t* g_ids = work_ids_ptr +
                                                static_cast<size_t>(q) * stride;
                                        std::fill(
                                                g_dis, g_dis + k_sz, neutral_f);
                                        std::fill(
                                                g_ids, g_ids + k_sz, idx_t(-1));

                                        for (size_t r = 0; r < p1_ranks; ++r) {
                                            const idx_t list_no = q_assign[r];
                                            if (list_no < 0 ||
                                                static_cast<size_t>(list_no) >=
                                                        nlist) {
                                                continue;
                                            }
                                            const size_t ls = ail
                                                    ? ail->list_size(list_no)
                                                    : invlists->list_size(
                                                              list_no);
                                            if (ls == 0) {
                                                continue;
                                            }
                                            const uint8_t* codes = ail
                                                    ? ail->codes[list_no].data()
                                                    : invlists->get_codes(
                                                              list_no);
                                            const idx_t* ids = ail
                                                    ? ail->ids[list_no].data()
                                                    : invlists->get_ids(
                                                              list_no);
                                            struct P1ListGuard {
                                                const InvertedLists* il;
                                                size_t l;
                                                const uint8_t* c;
                                                const idx_t* i;
                                                ~P1ListGuard() {
                                                    if (il) {
                                                        il->release_codes(l, c);
                                                        il->release_ids(l, i);
                                                    }
                                                }
                                            } list_guard{
                                                    ail ? nullptr : invlists,
                                                    static_cast<size_t>(
                                                            list_no),
                                                    codes,
                                                    ids};
                                            const float* c_ptr = flat_q
                                                    ? (flat_q->get_xb() +
                                                       static_cast<size_t>(
                                                               list_no) *
                                                               d_sz)
                                                    : (quantizer->reconstruct(
                                                               list_no,
                                                               tls_centroid
                                                                       .data()),
                                                       tls_centroid.data());
                                            float qr_l2 = 0.0f;
                                            float v_min = 0.0f;
                                            float v_max = 0.0f;
                                            size_t sum_qq = 0;
                                            rabitq::subtract_centroid_l2_minmax<
                                                    QSL>(
                                                    xq,
                                                    c_ptr,
                                                    d_sz,
                                                    tls_rotated_q.data(),
                                                    true,
                                                    qr_l2,
                                                    v_min,
                                                    v_max);
                                            const float delta_q =
                                                    (v_max - v_min) / 15.0f;
                                            if (delta_q <= 0.0f) {
                                                std::memset(
                                                        tls_rearranged_raw
                                                                .data(),
                                                        0,
                                                        code_size_base * 4);
                                            } else {
                                                rabitq::quantize_and_rearrange_q4<
                                                        QSL>(
                                                        tls_rotated_q.data(),
                                                        d_sz,
                                                        v_min,
                                                        1.0f / delta_q,
                                                        tls_rearranged_raw
                                                                .data(),
                                                        sum_qq);
                                            }
                                            const float delta =
                                                    (v_max - v_min) / 15.0f;
                                            const float c1 =
                                                    2.0f * delta * inv_d_sqrt;
                                            const float c2 =
                                                    2.0f * v_min * inv_d_sqrt;
                                            const float c34 = inv_d_sqrt *
                                                    (delta * sum_qq +
                                                     d_sz * v_min);
                                            const float g_error =
                                                    std::sqrt(qr_l2);
                                            const float qr_base = is_l2
                                                    ? qr_l2
                                                    : fvec_inner_product(
                                                              xq, c_ptr, d_sz);

                                            constexpr size_t kTile = 32;
                                            if (tls_ref_list.size() < kTile) {
                                                tls_ref_list.resize(kTile);
                                            }
                                            if constexpr (
                                                    SL == SIMDLevel::AVX512 ||
                                                    SL == SIMDLevel::
                                                                    AVX512_VPOPCNT) {
                                                if (use_vbmi_vnni_s2 &&
                                                    tls_exact_ids.size() <
                                                            kTile) {
                                                    tls_exact_ids.resize(kTile);
                                                }
                                            }
                                            bool q_i8_ready = false;
                                            bool q_i8_valid = false;
                                            float q_i8_scale = 0.0f;
                                            float q_i8_ip_err = 0.0f;
                                            float q_i8_bias = 0.0f;

                                            nlist_visited++;
                                            for (size_t j0 = 0; j0 < ls;
                                                 j0 += kTile) {
                                                const size_t ntile =
                                                        std::min<size_t>(
                                                                kTile, ls - j0);
                                                const uint8_t* t_codes = codes +
                                                        j0 * code_size;
                                                const idx_t* t_ids = ids + j0;
                                                const size_t nref = rabitq::
                                                        scan_stage1_strided_q4<
                                                                SL>(
                                                                tls_rearranged_raw
                                                                        .data(),
                                                                t_codes,
                                                                code_size,
                                                                code_size_base,
                                                                ntile,
                                                                is_l2,
                                                                qr_l2,
                                                                c1,
                                                                c2,
                                                                c34,
                                                                g_error,
                                                                qr_norm_ip,
                                                                g_dis[0],
                                                                tls_ref_list
                                                                        .data());
                                                if (nref == 0) {
                                                    continue;
                                                }
                                                ndis += nref;
                                                const uint32_t* eval_ids =
                                                        tls_ref_list.data();
                                                size_t n_eval = nref;

                                                if constexpr (
                                                        SL == SIMDLevel::
                                                                        AVX512 ||
                                                        SL == SIMDLevel::
                                                                        AVX512_VPOPCNT) {
                                                    if (use_vbmi_vnni_s2 &&
                                                        nref >= 2) {
                                                        if (!q_i8_ready) {
                                                            q_i8_ready = true;
                                                            q_i8_valid = rabitq::
                                                                    multibit::quantize_rotated_q_i8<
                                                                            SL>(
                                                                            tls_rotated_q
                                                                                    .data(),
                                                                            d_sz,
                                                                            s2_err_scale,
                                                                            tls_q_i8.data(),
                                                                            q_i8_scale,
                                                                            q_i8_ip_err,
                                                                            q_i8_bias);
                                                        }
                                                        if (q_i8_valid) {
                                                            const float thr =
                                                                    g_dis[0];
                                                            size_t ne = 0;
                                                            for (size_t sp = 0;
                                                                 sp < nref;
                                                                 sp += 4) {
                                                                const size_t rem = std::min<
                                                                        size_t>(
                                                                        4,
                                                                        nref - sp);
                                                                const uint8_t*
                                                                        sptrs[4];
                                                                const uint8_t*
                                                                        eptrs[4];
                                                                for (size_t u =
                                                                             0;
                                                                     u < rem;
                                                                     ++u) {
                                                                    const uint8_t* c = t_codes +
                                                                            tls_ref_list[sp + u] *
                                                                                    code_size;
                                                                    sptrs[u] =
                                                                            c;
                                                                    eptrs[u] = c +
                                                                            ex_offset;
                                                                }
                                                                for (size_t u =
                                                                             rem;
                                                                     u < 4;
                                                                     ++u) {
                                                                    sptrs[u] =
                                                                            sptrs[0];
                                                                    eptrs[u] =
                                                                            eptrs[0];
                                                                }
                                                                int32_t dots[4];
                                                                rabitq::multibit::
                                                                        dot_3exbit_u8i8_vbmi_vnni_4<
                                                                                SL>(
                                                                                sptrs,
                                                                                eptrs,
                                                                                tls_q_i8.data(),
                                                                                d_sz,
                                                                                dots);
                                                                for (size_t u =
                                                                             0;
                                                                     u < rem;
                                                                     ++u) {
                                                                    const uint32_t jj =
                                                                            tls_ref_list
                                                                                    [sp +
                                                                                     u];
                                                                    const auto* ex_fac = reinterpret_cast<
                                                                            const rabitq_utils::
                                                                                    ExtraBitsFactors*>(
                                                                            t_codes +
                                                                            jj * code_size +
                                                                            ex_fac_offset);
                                                                    const float ip_approx =
                                                                            q_i8_scale *
                                                                            (static_cast<float>(
                                                                                     dots[u]) +
                                                                             q_i8_bias);
                                                                    const float term =
                                                                            ex_fac->f_rescale_ex *
                                                                            ip_approx;
                                                                    const float margin =
                                                                            std::fabs(
                                                                                    ex_fac->f_rescale_ex) *
                                                                                    q_i8_ip_err +
                                                                            1e-4f * (std::fabs(qr_base) +
                                                                                     std::fabs(ex_fac->f_add_ex) +
                                                                                     std::fabs(term));
                                                                    if (is_l2) {
                                                                        const float lb = std::max(
                                                                                0.0f,
                                                                                qr_base +
                                                                                        ex_fac->f_add_ex +
                                                                                        term -
                                                                                        margin);
                                                                        if (!(lb >=
                                                                              thr)) {
                                                                            tls_exact_ids[ne++] =
                                                                                    jj;
                                                                        }
                                                                    } else {
                                                                        const float ub = qr_base +
                                                                                ex_fac->f_add_ex +
                                                                                term +
                                                                                margin;
                                                                        if (!(ub <=
                                                                              thr)) {
                                                                            tls_exact_ids[ne++] =
                                                                                    jj;
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                            eval_ids =
                                                                    tls_exact_ids
                                                                            .data();
                                                            n_eval = ne;
                                                        }
                                                    }
                                                }
                                                for (size_t ri = 0; ri < n_eval;
                                                     ri += 4) {
                                                    const size_t rem = std::min<
                                                            size_t>(
                                                            4, n_eval - ri);
                                                    const uint8_t* sptrs[4];
                                                    const uint8_t* eptrs[4];
                                                    for (size_t u = 0; u < rem;
                                                         ++u) {
                                                        const uint8_t* c = t_codes +
                                                                eval_ids[ri + u] *
                                                                        code_size;
                                                        sptrs[u] = c;
                                                        eptrs[u] =
                                                                c + ex_offset;
                                                    }
                                                    for (size_t u = rem; u < 4;
                                                         ++u) {
                                                        sptrs[u] = sptrs[0];
                                                        eptrs[u] = eptrs[0];
                                                    }
                                                    float ips[4];
                                                    rabitq::multibit::
                                                            compute_ip_3exbit_batch_4<
                                                                    SL>(
                                                                    sptrs,
                                                                    eptrs,
                                                                    tls_rotated_q
                                                                            .data(),
                                                                    d_sz,
                                                                    kCb3,
                                                                    ips);
                                                    for (size_t u = 0; u < rem;
                                                         ++u) {
                                                        const size_t jj =
                                                                eval_ids
                                                                        [ri +
                                                                         u];
                                                        const auto* ex_fac = reinterpret_cast<
                                                                const rabitq_utils::
                                                                        ExtraBitsFactors*>(
                                                                t_codes +
                                                                jj * code_size +
                                                                ex_fac_offset);
                                                        float dist = qr_base +
                                                                ex_fac->f_add_ex +
                                                                ex_fac->f_rescale_ex *
                                                                        ips[u];
                                                        if (is_l2) {
                                                            dist = std::max(
                                                                    0.0f, dist);
                                                            if (dist <
                                                                g_dis[0]) {
                                                                heap_replace_top<
                                                                        CMax<float,
                                                                             idx_t>>(
                                                                        k_sz,
                                                                        g_dis,
                                                                        g_ids,
                                                                        dist,
                                                                        t_ids[jj]);
                                                                nheap_updates++;
                                                            }
                                                        } else if (
                                                                dist >
                                                                g_dis[0]) {
                                                            heap_replace_top<
                                                                    CMin<float,
                                                                         idx_t>>(
                                                                    k_sz,
                                                                    g_dis,
                                                                    g_ids,
                                                                    dist,
                                                                    t_ids[jj]);
                                                            nheap_updates++;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (q_locks) {
                                            q_locks[q].thr.store(
                                                    g_dis[0],
                                                    std::memory_order_relaxed);
                                        }
                                    }

                                    // Phase 2: list-major Stage-1 (VPOPCNTDQ compact
                                    // on Zen 5, nibble-LUT on AVX2/AVX512) +
                                    // lazy unpacked u8 Stage-2 with VNNI screen.
                                    constexpr bool use_vpopcnt_compact =
                                            (SL == SIMDLevel::AVX512_VPOPCNT);
#pragma omp for schedule(dynamic, 1)
                                    for (int64_t ai = 0; ai <
                                         static_cast<int64_t>(n_active_lists);
                                         ++ai) {
                                        const idx_t list_no =
                                                active_lists_ptr[ai];
                                        const size_t ls = ail
                                                ? ail->list_size(list_no)
                                                : invlists->list_size(list_no);
                                        const uint32_t beg =
                                                l_counts_ptr[list_no];
                                        const uint32_t end =
                                                l_counts_ptr[list_no + 1];
                                        if (ls == 0 || beg == end) {
                                            continue;
                                        }
                                        const uint8_t* codes = ail
                                                ? ail->codes[list_no].data()
                                                : invlists->get_codes(list_no);
                                        const idx_t* ids = ail
                                                ? ail->ids[list_no].data()
                                                : invlists->get_ids(list_no);
                                        struct P2ListGuard {
                                            const InvertedLists* il;
                                            size_t l;
                                            const uint8_t* c;
                                            const idx_t* i;
                                            ~P2ListGuard() {
                                                if (il) {
                                                    il->release_codes(l, c);
                                                    il->release_ids(l, i);
                                                }
                                            }
                                        } list_guard{
                                                ail ? nullptr : invlists,
                                                static_cast<size_t>(list_no),
                                                codes,
                                                ids};
                                        const float* c_ptr = flat_q
                                                ? (flat_q->get_xb() +
                                                   static_cast<size_t>(
                                                           list_no) *
                                                           d_sz)
                                                : (quantizer->reconstruct(
                                                           list_no,
                                                           tls_centroid.data()),
                                                   tls_centroid.data());

                                        // Pack list ONCE into compact signs (VPOPCNT)
                                        // or transposed nibble blocks (AVX2/AVX512)
                                        // + SoA factors.
                                        const size_t nblks =
                                                (ls + kBlk - 1) / kBlk;
                                        const size_t ls_pad = nblks * kBlk;
                                        if (tls_pop.size() < ls_pad) {
                                            tls_pop.resize(ls_pad);
                                            tls_fac0.resize(ls_pad);
                                            tls_fac1.resize(ls_pad);
                                            tls_fac2.resize(ls_pad);
                                        }
                                        if constexpr (use_vpopcnt_compact) {
                                            const size_t cs_bytes =
                                                    ls_pad * sign_stride;
                                            if (tls_compact_signs.size() <
                                                cs_bytes) {
                                                tls_compact_signs.resize(
                                                        cs_bytes);
                                            }
                                            for (size_t j = 0; j < ls; ++j) {
                                                const uint8_t* cj =
                                                        codes + j * code_size;
                                                uint8_t* dst =
                                                        tls_compact_signs.data() +
                                                        j * sign_stride;
                                                std::memcpy(
                                                        dst, cj, code_size_base);
                                                if (sign_stride >
                                                    code_size_base) {
                                                    std::memset(
                                                            dst + code_size_base,
                                                            0,
                                                            sign_stride -
                                                                    code_size_base);
                                                }
                                                size_t pop_j = 0;
                                                size_t sb = 0;
                                                for (; sb + 8 <= code_size_base;
                                                     sb += 8) {
                                                    uint64_t w;
                                                    std::memcpy(
                                                            &w,
                                                            cj + sb,
                                                            sizeof(w));
                                                    pop_j += static_cast<size_t>(
                                                            __builtin_popcountll(
                                                                    w));
                                                }
                                                for (; sb < code_size_base;
                                                     ++sb) {
                                                    pop_j += static_cast<size_t>(
                                                            __builtin_popcount(
                                                                    cj[sb]));
                                                }
                                                tls_pop[j] =
                                                        static_cast<float>(
                                                                pop_j);
                                                const float* fac =
                                                        reinterpret_cast<
                                                                const float*>(
                                                                cj +
                                                                code_size_base);
                                                tls_fac0[j] = fac[0];
                                                tls_fac1[j] = fac[1];
                                                tls_fac2[j] = fac[2];
                                            }
                                            if (ls_pad > ls) {
                                                std::fill(
                                                        tls_pop.data() + ls,
                                                        tls_pop.data() + ls_pad,
                                                        0.0f);
                                                std::fill(
                                                        tls_fac0.data() + ls,
                                                        tls_fac0.data() + ls_pad,
                                                        0.0f);
                                                std::fill(
                                                        tls_fac1.data() + ls,
                                                        tls_fac1.data() + ls_pad,
                                                        0.0f);
                                                std::fill(
                                                        tls_fac2.data() + ls,
                                                        tls_fac2.data() + ls_pad,
                                                        0.0f);
                                            }
                                        } else {
                                            const size_t nib_bytes =
                                                    nblks * m_nib * kBlk;
                                            if (tls_nib_pack.size() <
                                                nib_bytes) {
                                                tls_nib_pack.resize(nib_bytes);
                                            }
                                            if (ls_pad > ls) {
                                                const size_t last_blk_off =
                                                        (nblks - 1) * m_nib *
                                                        kBlk;
                                                std::memset(
                                                        tls_nib_pack.data() +
                                                                last_blk_off,
                                                        0,
                                                        m_nib * kBlk);
                                                std::fill(
                                                        tls_pop.data() + ls,
                                                        tls_pop.data() + ls_pad,
                                                        0.0f);
                                                std::fill(
                                                        tls_fac0.data() + ls,
                                                        tls_fac0.data() + ls_pad,
                                                        0.0f);
                                                std::fill(
                                                        tls_fac1.data() + ls,
                                                        tls_fac1.data() + ls_pad,
                                                        0.0f);
                                                std::fill(
                                                        tls_fac2.data() + ls,
                                                        tls_fac2.data() + ls_pad,
                                                        0.0f);
                                            }
                                            for (size_t j = 0; j < ls; ++j) {
                                                const size_t blk = j / kBlk;
                                                const size_t lane = j % kBlk;
                                                uint8_t* blk_ptr =
                                                        tls_nib_pack.data() +
                                                        blk * (m_nib * kBlk) +
                                                        lane;
                                                const uint8_t* cj =
                                                        codes + j * code_size;
                                                size_t pop_j = 0;
                                                size_t sb = 0;
                                                for (; sb + 8 <= code_size_base;
                                                     sb += 8) {
                                                    uint64_t w;
                                                    std::memcpy(
                                                            &w,
                                                            cj + sb,
                                                            sizeof(w));
                                                    pop_j += static_cast<size_t>(
                                                            __builtin_popcountll(
                                                                    w));
                                                    for (size_t b = 0; b < 8;
                                                         ++b) {
                                                        const uint8_t byte =
                                                                cj[sb + b];
                                                        blk_ptr[(2 * (sb + b) +
                                                                 0) *
                                                                kBlk] =
                                                                byte & 0x0Fu;
                                                        blk_ptr[(2 * (sb + b) +
                                                                 1) *
                                                                kBlk] =
                                                                (byte >> 4) &
                                                                0x0Fu;
                                                    }
                                                }
                                                for (; sb < code_size_base;
                                                     ++sb) {
                                                    const uint8_t byte = cj[sb];
                                                    pop_j += static_cast<size_t>(
                                                            __builtin_popcount(
                                                                    byte));
                                                    blk_ptr[(2 * sb + 0) * kBlk] =
                                                            byte & 0x0Fu;
                                                    blk_ptr[(2 * sb + 1) * kBlk] =
                                                            (byte >> 4) & 0x0Fu;
                                                }
                                                tls_pop[j] =
                                                        static_cast<float>(
                                                                pop_j);
                                                const float* fac =
                                                        reinterpret_cast<
                                                                const float*>(
                                                                cj +
                                                                code_size_base);
                                                tls_fac0[j] = fac[0];
                                                tls_fac1[j] = fac[1];
                                                tls_fac2[j] = fac[2];
                                            }
                                        }

                                        if (tls_ref_list.size() < ls) {
                                            tls_ref_list.resize(ls);
                                        }
                                        if (tls_ref4.size() < 4 * ls) {
                                            tls_ref4.resize(4 * ls);
                                        }
                                        if (tls_exact_ids.size() < ls) {
                                            tls_exact_ids.resize(ls);
                                        }
                                        tls_unpacked.assign(ls, 0);
                                        if (tls_code_u8.size() < ls * d_pad) {
                                            tls_code_u8.resize(ls * d_pad);
                                        }
                                        if (tls_ex_add.size() < ls) {
                                            tls_ex_add.resize(ls);
                                            tls_ex_rescale.resize(ls);
                                        }

                                        auto run_stage2_for_q =
                                                [&](size_t q,
                                                    const float* rot_q,
                                                    float qr_base,
                                                    float thr,
                                                    const uint32_t* ref_ptr,
                                                    size_t nref) {
                                                    if (nref == 0) {
                                                        return;
                                                    }
                                                    ndis += nref;
                                                    float* g_dis =
                                                            work_dis_ptr +
                                                            q * stride;
                                                    idx_t* g_ids =
                                                            work_ids_ptr +
                                                            q * stride;

                                                    // Lazily unpack Stage-1 survivors once per list.
                                                    for (size_t sp = 0;
                                                         sp < nref;
                                                         ++sp) {
                                                        const uint32_t jj =
                                                                ref_ptr[sp];
                                                        if (!tls_unpacked[jj]) {
                                                            const uint8_t* cj =
                                                                    codes +
                                                                    jj * code_size;
                                                            uint8_t* dst =
                                                                    tls_code_u8
                                                                            .data() +
                                                                    static_cast<
                                                                            size_t>(
                                                                            jj) *
                                                                            d_pad;
                                                            rabitq::multibit::
                                                                    unpack_4bit_code_u8<
                                                                            SL>(
                                                                            cj,
                                                                            cj + ex_offset,
                                                                            d_sz,
                                                                            dst);
                                                            if (d_pad > d_sz) {
                                                                std::memset(
                                                                        dst + d_sz,
                                                                        0,
                                                                        d_pad - d_sz);
                                                            }
                                                            const auto* ex_fac = reinterpret_cast<
                                                                    const rabitq_utils::
                                                                            ExtraBitsFactors*>(
                                                                    cj +
                                                                    ex_fac_offset);
                                                            tls_ex_add[jj] =
                                                                    ex_fac->f_add_ex;
                                                            tls_ex_rescale[jj] =
                                                                    ex_fac->f_rescale_ex;
                                                            tls_unpacked[jj] =
                                                                    1;
                                                        }
                                                    }

                                                    const uint32_t* eval_ids =
                                                            ref_ptr;
                                                    size_t n_eval = nref;

                                                    if (nref >= 2) {
                                                        float q_scale = 0.0f;
                                                        float q_ip_err = 0.0f;
                                                        float q_bias = 0.0f;
                                                        const bool q_valid = rabitq::
                                                                multibit::quantize_rotated_q_i8<
                                                                        SL>(
                                                                        rot_q,
                                                                        d_sz,
                                                                        s2_err_scale,
                                                                        tls_q_i8.data(),
                                                                        q_scale,
                                                                        q_ip_err,
                                                                        q_bias);
                                                        if (q_valid) {
                                                            if (d_pad > d_sz) {
                                                                std::memset(
                                                                        tls_q_i8.data() +
                                                                                d_sz,
                                                                        0,
                                                                        d_pad - d_sz);
                                                            }
                                                            size_t ne = 0;
                                                            for (size_t sp = 0;
                                                                 sp < nref;
                                                                 sp += 4) {
                                                                const size_t rem =
                                                                        std::min<
                                                                                size_t>(
                                                                                4,
                                                                                nref - sp);
                                                                const uint8_t*
                                                                        uptrs[4];
                                                                for (size_t u =
                                                                             0;
                                                                     u < rem;
                                                                     ++u) {
                                                                    uptrs[u] =
                                                                            tls_code_u8
                                                                                    .data() +
                                                                            static_cast<
                                                                                    size_t>(
                                                                                    ref_ptr[sp +
                                                                                            u]) *
                                                                                    d_pad;
                                                                }
                                                                for (size_t u =
                                                                             rem;
                                                                     u < 4;
                                                                     ++u) {
                                                                    uptrs[u] =
                                                                            uptrs[0];
                                                                }
                                                                int32_t dots[4];
                                                                rabitq::multibit::
                                                                        dot_u8_i8_unpacked_4<
                                                                                SL>(
                                                                                uptrs,
                                                                                tls_q_i8.data(),
                                                                                d_pad,
                                                                                dots);
                                                                for (size_t u =
                                                                             0;
                                                                     u < rem;
                                                                     ++u) {
                                                                    const uint32_t jj =
                                                                            ref_ptr[sp +
                                                                                    u];
                                                                    const float
                                                                            f_add =
                                                                                    tls_ex_add
                                                                                            [jj];
                                                                    const float
                                                                            f_rsc =
                                                                                    tls_ex_rescale
                                                                                            [jj];
                                                                    const float ip_approx =
                                                                            q_scale *
                                                                            (static_cast<float>(
                                                                                     dots[u]) +
                                                                             q_bias);
                                                                    const float term =
                                                                            f_rsc *
                                                                            ip_approx;
                                                                    const float margin =
                                                                            std::fabs(
                                                                                    f_rsc) *
                                                                                    q_ip_err +
                                                                            1e-4f * (std::fabs(qr_base) +
                                                                                     std::fabs(f_add) +
                                                                                     std::fabs(term));
                                                                    if (is_l2) {
                                                                        const float lb = std::max(
                                                                                0.0f,
                                                                                qr_base +
                                                                                        f_add +
                                                                                        term -
                                                                                        margin);
                                                                        if (!(lb >=
                                                                              thr)) {
                                                                            tls_exact_ids[ne++] =
                                                                                    jj;
                                                                        }
                                                                    } else {
                                                                        const float ub = qr_base +
                                                                                f_add +
                                                                                term +
                                                                                margin;
                                                                        if (!(ub <=
                                                                              thr)) {
                                                                            tls_exact_ids[ne++] =
                                                                                    jj;
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                            eval_ids =
                                                                    tls_exact_ids
                                                                            .data();
                                                            n_eval = ne;
                                                        }
                                                    }
                                                    if (n_eval == 0) {
                                                        return;
                                                    }

                                                    tls_hit_dis.clear();
                                                    tls_hit_ids.clear();
                                                    for (size_t ri = 0;
                                                         ri < n_eval;
                                                         ri += 4) {
                                                        const size_t rem =
                                                                std::min<
                                                                        size_t>(
                                                                        4,
                                                                        n_eval - ri);
                                                        const uint8_t* uptrs[4];
                                                        for (size_t u = 0;
                                                             u < rem;
                                                             ++u) {
                                                            uptrs[u] =
                                                                    tls_code_u8
                                                                            .data() +
                                                                    static_cast<
                                                                            size_t>(
                                                                            eval_ids
                                                                                    [ri +
                                                                                     u]) *
                                                                            d_pad;
                                                        }
                                                        for (size_t u = rem;
                                                             u < 4;
                                                             ++u) {
                                                            uptrs[u] = uptrs[0];
                                                        }
                                                        float ips[4];
                                                        rabitq::multibit::
                                                                compute_ip_u8_batch_4<
                                                                        SL>(
                                                                        uptrs,
                                                                        rot_q,
                                                                        d_sz,
                                                                        kCb3,
                                                                        ips);
                                                        for (size_t u = 0;
                                                             u < rem;
                                                             ++u) {
                                                            const uint32_t jj =
                                                                    eval_ids
                                                                            [ri +
                                                                             u];
                                                            float dist =
                                                                    qr_base +
                                                                    tls_ex_add
                                                                            [jj] +
                                                                    tls_ex_rescale
                                                                            [jj] *
                                                                            ips[u];
                                                            if (is_l2) {
                                                                dist = std::max(
                                                                        0.0f,
                                                                        dist);
                                                                if (dist <
                                                                    thr) {
                                                                    tls_hit_dis
                                                                            .push_back(
                                                                                    dist);
                                                                    tls_hit_ids
                                                                            .push_back(
                                                                                    ids[jj]);
                                                                }
                                                            } else if (
                                                                    dist >
                                                                    thr) {
                                                                tls_hit_dis
                                                                        .push_back(
                                                                                dist);
                                                                tls_hit_ids
                                                                        .push_back(
                                                                                ids[jj]);
                                                            }
                                                        }
                                                    }
                                                    const size_t nh =
                                                            tls_hit_ids.size();
                                                    if (nh == 0) {
                                                        return;
                                                    }
                                                    if (q_locks) {
                                                        const float cur_thr =
                                                                q_locks[q]
                                                                        .thr
                                                                        .load(std::memory_order_relaxed);
                                                        bool any_hit = false;
                                                        if (is_l2) {
                                                            for (size_t h = 0;
                                                                 h < nh;
                                                                 ++h) {
                                                                if (tls_hit_dis
                                                                            [h] <
                                                                    cur_thr) {
                                                                    any_hit =
                                                                            true;
                                                                    break;
                                                                }
                                                            }
                                                        } else {
                                                            for (size_t h = 0;
                                                                 h < nh;
                                                                 ++h) {
                                                                if (tls_hit_dis
                                                                            [h] >
                                                                    cur_thr) {
                                                                    any_hit =
                                                                            true;
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                        if (!any_hit) {
                                                            return;
                                                        }
                                                        while (q_locks[q]
                                                                       .flag
                                                                       .test_and_set(
                                                                               std::memory_order_acquire)) {
                                                            while (q_locks[q]
                                                                           .flag
                                                                           .test(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
                                                                __builtin_ia32_pause();
#endif
                                                            }
                                                        }
                                                    }
                                                    if (is_l2) {
                                                        for (size_t h = 0;
                                                             h < nh;
                                                             ++h) {
                                                            if (tls_hit_dis[h] <
                                                                g_dis[0]) {
                                                                heap_replace_top<
                                                                        CMax<float,
                                                                             idx_t>>(
                                                                        k_sz,
                                                                        g_dis,
                                                                        g_ids,
                                                                        tls_hit_dis
                                                                                [h],
                                                                        tls_hit_ids
                                                                                [h]);
                                                                nheap_updates++;
                                                            }
                                                        }
                                                    } else {
                                                        for (size_t h = 0;
                                                             h < nh;
                                                             ++h) {
                                                            if (tls_hit_dis[h] >
                                                                g_dis[0]) {
                                                                heap_replace_top<
                                                                        CMin<float,
                                                                             idx_t>>(
                                                                        k_sz,
                                                                        g_dis,
                                                                        g_ids,
                                                                        tls_hit_dis
                                                                                [h],
                                                                        tls_hit_ids
                                                                                [h]);
                                                                nheap_updates++;
                                                            }
                                                        }
                                                    }
                                                    if (q_locks) {
                                                        q_locks[q].thr.store(
                                                                g_dis[0],
                                                                std::memory_order_relaxed);
                                                        q_locks[q].flag.clear(
                                                                std::memory_order_release);
                                                    }
                                                };

                                        uint32_t qp = beg;
                                        if constexpr (use_vpopcnt_compact) {
                                            for (; qp < end; ++qp) {
                                                const size_t q =
                                                        l_queries_ptr[qp];
                                                const float* xq = x + q * d_sz;
                                                const float thr = q_locks
                                                        ? q_locks[q].thr.load(
                                                                  std::memory_order_relaxed)
                                                        : work_dis_ptr[q *
                                                                       stride];
                                                const float qr_norm_ip = is_l2
                                                        ? 0.0f
                                                        : fvec_norm_L2sqr(
                                                                  xq, d_sz);
                                                float qr_l2 = 0.0f;
                                                float v_min = 0.0f;
                                                float v_max = 0.0f;
                                                size_t sum_qq = 0;
                                                rabitq::subtract_centroid_l2_minmax<
                                                        QSL>(
                                                        xq,
                                                        c_ptr,
                                                        d_sz,
                                                        tls_rotated_q.data(),
                                                        true,
                                                        qr_l2,
                                                        v_min,
                                                        v_max);
                                                const float delta_q =
                                                        (v_max - v_min) / 15.0f;
                                                if (delta_q <= 0.0f) {
                                                    std::memset(
                                                            tls_q_planes.data(),
                                                            0,
                                                            sign_stride * 4);
                                                } else {
                                                    rabitq::quantize_and_rearrange_q4<
                                                            QSL>(
                                                            tls_rotated_q.data(),
                                                            d_sz,
                                                            v_min,
                                                            1.0f / delta_q,
                                                            tls_rearranged_raw
                                                                    .data(),
                                                            sum_qq);
                                                    for (size_t bit = 0;
                                                         bit < 4;
                                                         ++bit) {
                                                        std::memcpy(
                                                                tls_q_planes
                                                                        .data() +
                                                                        bit * sign_stride,
                                                                tls_rearranged_raw
                                                                        .data() +
                                                                        bit * code_size_base,
                                                                code_size_base);
                                                    }
                                                }
                                                const float c1 = 2.0f *
                                                        delta_q * inv_d_sqrt;
                                                const float c2 = 2.0f * v_min *
                                                        inv_d_sqrt;
                                                const float c34 = inv_d_sqrt *
                                                        (delta_q * sum_qq +
                                                         d_sz * v_min);
                                                const float g_error =
                                                        std::sqrt(qr_l2);
                                                const float qr_base = is_l2
                                                        ? qr_l2
                                                        : fvec_inner_product(
                                                                  xq,
                                                                  c_ptr,
                                                                  d_sz);
                                                nlist_visited++;
                                                const size_t nref = rabitq::
                                                        scan_stage1_compact_q4<
                                                                SL>(
                                                                tls_q_planes
                                                                        .data(),
                                                                tls_compact_signs
                                                                        .data(),
                                                                tls_pop.data(),
                                                                tls_fac0.data(),
                                                                tls_fac1.data(),
                                                                tls_fac2.data(),
                                                                sign_stride,
                                                                ls,
                                                                is_l2,
                                                                qr_l2,
                                                                c1,
                                                                c2,
                                                                c34,
                                                                g_error,
                                                                qr_norm_ip,
                                                                thr,
                                                                tls_ref_list
                                                                        .data());
                                                run_stage2_for_q(
                                                        q,
                                                        tls_rotated_q.data(),
                                                        qr_base,
                                                        thr,
                                                        tls_ref_list.data(),
                                                        nref);
                                            }
                                            continue;
                                        }
                                        for (; qp + 4 <= end; qp += 4) {
                                            size_t qs4[4];
                                            const uint8_t* lut4_p[4];
                                            uint32_t* ref4_p[4];
                                            float qr_l2_4[4], c1_4[4], c2_4[4],
                                                    c34_4[4], g_err_4[4],
                                                    qr_nip_4[4], thr_4[4],
                                                    qr_base_4[4];
                                            size_t nref_4[4];
                                            for (int u = 0; u < 4; ++u) {
                                                const size_t q =
                                                        l_queries_ptr[qp + u];
                                                qs4[u] = q;
                                                const float* xq = x + q * d_sz;
                                                thr_4[u] = q_locks
                                                        ? q_locks[q].thr.load(
                                                                  std::memory_order_relaxed)
                                                        : work_dis_ptr[q *
                                                                       stride];
                                                qr_nip_4[u] = is_l2
                                                        ? 0.0f
                                                        : fvec_norm_L2sqr(
                                                                  xq, d_sz);
                                                float* rot_u =
                                                        tls_rot4.data() +
                                                        u * d_sz;
                                                uint8_t* lut_u =
                                                        tls_lut4.data() +
                                                        u * m_nib * 16;
                                                float v_min = 0.0f,
                                                      v_max = 0.0f;
                                                size_t sum_qq = 0;
                                                rabitq::subtract_centroid_l2_minmax<
                                                        QSL>(
                                                        xq,
                                                        c_ptr,
                                                        d_sz,
                                                        rot_u,
                                                        true,
                                                        qr_l2_4[u],
                                                        v_min,
                                                        v_max);
                                                const float delta_q =
                                                        (v_max - v_min) / 15.0f;
                                                if (delta_q <= 0.0f) {
                                                    std::memset(
                                                            lut_u,
                                                            0,
                                                            m_nib * 16);
                                                } else {
                                                    rabitq::build_q4_nibble_lut<
                                                            QSL>(
                                                            rot_u,
                                                            d_sz,
                                                            v_min,
                                                            1.0f / delta_q,
                                                            lut_u,
                                                            sum_qq);
                                                }
                                                c1_4[u] = 2.0f * delta_q *
                                                        inv_d_sqrt;
                                                c2_4[u] = 2.0f * v_min *
                                                        inv_d_sqrt;
                                                c34_4[u] = inv_d_sqrt *
                                                        (delta_q * sum_qq +
                                                         d_sz * v_min);
                                                g_err_4[u] =
                                                        std::sqrt(qr_l2_4[u]);
                                                qr_base_4[u] = is_l2
                                                        ? qr_l2_4[u]
                                                        : fvec_inner_product(
                                                                  xq,
                                                                  c_ptr,
                                                                  d_sz);
                                                lut4_p[u] = lut_u;
                                                ref4_p[u] =
                                                        tls_ref4.data() +
                                                        u * ls;
                                            }
                                            nlist_visited += 4;
                                            rabitq::scan_stage1_nibble_lut_4q<
                                                    SL>(
                                                    lut4_p,
                                                    tls_nib_pack.data(),
                                                    tls_pop.data(),
                                                    tls_fac0.data(),
                                                    tls_fac1.data(),
                                                    tls_fac2.data(),
                                                    m_nib,
                                                    ls,
                                                    is_l2,
                                                    qr_l2_4,
                                                    c1_4,
                                                    c2_4,
                                                    c34_4,
                                                    g_err_4,
                                                    qr_nip_4,
                                                    thr_4,
                                                    ref4_p,
                                                    nref_4);
                                            for (int u = 0; u < 4; ++u) {
                                                run_stage2_for_q(
                                                        qs4[u],
                                                        tls_rot4.data() +
                                                                u * d_sz,
                                                        qr_base_4[u],
                                                        thr_4[u],
                                                        ref4_p[u],
                                                        nref_4[u]);
                                            }
                                        }
                                        for (; qp < end; ++qp) {
                                            const size_t q = l_queries_ptr[qp];
                                            const float* xq = x + q * d_sz;
                                            const float thr = q_locks
                                                    ? q_locks[q].thr.load(
                                                              std::memory_order_relaxed)
                                                    : work_dis_ptr[q * stride];
                                            const float qr_norm_ip = is_l2
                                                    ? 0.0f
                                                    : fvec_norm_L2sqr(xq, d_sz);
                                            float qr_l2 = 0.0f;
                                            float v_min = 0.0f;
                                            float v_max = 0.0f;
                                            size_t sum_qq = 0;
                                            rabitq::subtract_centroid_l2_minmax<
                                                    QSL>(
                                                    xq,
                                                    c_ptr,
                                                    d_sz,
                                                    tls_rotated_q.data(),
                                                    true,
                                                    qr_l2,
                                                    v_min,
                                                    v_max);
                                            const float delta_q =
                                                    (v_max - v_min) / 15.0f;
                                            if (delta_q <= 0.0f) {
                                                std::memset(
                                                        tls_lut.data(),
                                                        0,
                                                        m_nib * 16);
                                            } else {
                                                rabitq::build_q4_nibble_lut<
                                                        QSL>(
                                                        tls_rotated_q.data(),
                                                        d_sz,
                                                        v_min,
                                                        1.0f / delta_q,
                                                        tls_lut.data(),
                                                        sum_qq);
                                            }
                                            const float c1 =
                                                    2.0f * delta_q * inv_d_sqrt;
                                            const float c2 =
                                                    2.0f * v_min * inv_d_sqrt;
                                            const float c34 = inv_d_sqrt *
                                                    (delta_q * sum_qq +
                                                     d_sz * v_min);
                                            const float g_error =
                                                    std::sqrt(qr_l2);
                                            const float qr_base = is_l2
                                                    ? qr_l2
                                                    : fvec_inner_product(
                                                              xq, c_ptr, d_sz);

                                            nlist_visited++;
                                            const size_t nref = rabitq::
                                                    scan_stage1_nibble_lut<SL>(
                                                            tls_lut.data(),
                                                            tls_nib_pack.data(),
                                                            tls_pop.data(),
                                                            tls_fac0.data(),
                                                            tls_fac1.data(),
                                                            tls_fac2.data(),
                                                            m_nib,
                                                            ls,
                                                            is_l2,
                                                            qr_l2,
                                                            c1,
                                                            c2,
                                                            c34,
                                                            g_error,
                                                            qr_norm_ip,
                                                            thr,
                                                            tls_ref_list
                                                                    .data());
                                            run_stage2_for_q(
                                                    q,
                                                    tls_rotated_q.data(),
                                                    qr_base,
                                                    thr,
                                                    tls_ref_list.data(),
                                                    nref);
                                        }
                                    }

                                    // Phase 3: reorder heaps and copy outputs.
#pragma omp for schedule(static)
                                    for (int64_t q = 0; q < n; ++q) {
                                        float* g_dis = work_dis_ptr +
                                                static_cast<size_t>(q) * stride;
                                        idx_t* g_ids = work_ids_ptr +
                                                static_cast<size_t>(q) * stride;
                                        if (is_l2) {
                                            heap_reorder<CMax<float, idx_t>>(
                                                    k_sz, g_dis, g_ids);
                                        } else {
                                            heap_reorder<CMin<float, idx_t>>(
                                                    k_sz, g_dis, g_ids);
                                        }
                                        std::memcpy(
                                                distances +
                                                        static_cast<size_t>(q) *
                                                                k_sz,
                                                g_dis,
                                                sizeof(float) * k_sz);
                                        std::memcpy(
                                                labels +
                                                        static_cast<size_t>(q) *
                                                                k_sz,
                                                g_ids,
                                                sizeof(idx_t) * k_sz);
                                    }
                                });
                    });
        }
        add_search_stats(n, nlist_visited, ndis, nheap_updates, stats);
        return;
    }

    // Order queries by primary coarse centroid only when primary centroids
    // are shared (clustered data), so isotropic skips the serial counting sort.
    std::vector<idx_t> q_ord;
    bool use_q_ord = false;
    if (use_omp && cur_nprobe >= 1 && n >= 32 && nlist > 0 &&
        nlist <= (1ULL << 20)) {
        const size_t n_sz = static_cast<size_t>(n);
        static thread_local std::vector<uint32_t> cnt;
        cnt.assign(nlist + 2, 0);
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t c0 = assign[q * cur_nprobe];
            const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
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
        if (n_unique_c0 > 0 && n_sz * 2 >= n_unique_c0 * 5) {
            use_q_ord = true;
            q_ord.resize(n_sz);
            for (size_t b = 0; b <= nlist; ++b) {
                cnt[b + 1] += cnt[b];
            }
            static thread_local std::vector<uint32_t> pos;
            pos.assign(cnt.begin(), cnt.begin() + nlist + 1);
            for (size_t q = 0; q < n_sz; ++q) {
                const idx_t c0 = assign[q * cur_nprobe];
                const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
                        ? static_cast<size_t>(c0) + 1
                        : 0;
                q_ord[pos[b]++] = static_cast<idx_t>(q);
            }
        }
    }
    const idx_t* q_ord_ptr = q_ord.data();
    const auto* ail = dynamic_cast<const ArrayInvertedLists*>(invlists);

    size_t ndis = 0;
    size_t nlist_visited = 0;
    size_t nheap_updates = 0;

#pragma omp parallel if (use_omp) \
        reduction(+ : ndis, nlist_visited, nheap_updates)
    {
        static thread_local std::vector<float> tls_centroid;
        static thread_local std::vector<float> tls_rotated_q;
        static thread_local std::vector<uint8_t> tls_rearranged_raw;
        static thread_local std::vector<uint32_t> tls_ref_list;
        static thread_local std::vector<int8_t> tls_q_i8;
        static thread_local std::vector<uint32_t> tls_exact_ids;
        static thread_local std::vector<float> loc_dis;
        static thread_local std::vector<idx_t> loc_ids;
        if (tls_centroid.size() < d_sz) {
            tls_centroid.resize(d_sz);
        }
        if (tls_rotated_q.size() < d_sz) {
            tls_rotated_q.resize(d_sz);
        }
        if (tls_rearranged_raw.size() < code_size_base * 4) {
            tls_rearranged_raw.resize(code_size_base * 4);
        }
        if (tls_ref_list.capacity() < 1024) {
            tls_ref_list.reserve(1024);
        }
        if (use_vbmi_vnni_s2) {
            if (tls_q_i8.size() < d_sz) {
                tls_q_i8.resize(d_sz);
            }
            if (tls_exact_ids.capacity() < 1024) {
                tls_exact_ids.reserve(1024);
            }
        }
        if (loc_dis.size() < k_sz) {
            loc_dis.resize(k_sz);
            loc_ids.resize(k_sz);
        }

        with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_VPOPCNT>(
                [&]<SIMDLevel SL>() {
                    with_selected_simd_levels<
                            rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                            [&]<SIMDLevel QSL>() {
#pragma omp for schedule(dynamic, 4)
                    for (int64_t qi = 0; qi < n; ++qi) {
                        const int64_t q = use_q_ord ? q_ord_ptr[qi] : qi;
                        const float* xq = x + static_cast<size_t>(q) * d_sz;
                        const idx_t* q_assign =
                                assign + static_cast<size_t>(q) * cur_nprobe;
                        const float qr_norm_ip =
                                is_l2 ? 0.0f : fvec_norm_L2sqr(xq, d_sz);

                        float* g_dis = loc_dis.data();
                        idx_t* g_ids = loc_ids.data();
                        std::fill(g_dis, g_dis + k_sz, neutral_f);
                        std::fill(g_ids, g_ids + k_sz, idx_t(-1));

                        for (size_t r = 0; r < cur_nprobe; ++r) {
                            const idx_t list_no = q_assign[r];
                            if (list_no < 0 ||
                                static_cast<size_t>(list_no) >= nlist) {
                                continue;
                            }
                            const size_t ls = ail
                                    ? ail->list_size(list_no)
                                    : invlists->list_size(list_no);
                            if (ls == 0) {
                                continue;
                            }
                            const uint8_t* codes = ail
                                    ? ail->codes[list_no].data()
                                    : invlists->get_codes(list_no);
                            const idx_t* ids = ail
                                    ? ail->ids[list_no].data()
                                    : invlists->get_ids(list_no);
                            struct ListGuard {
                                const InvertedLists* il;
                                size_t l;
                                const uint8_t* c;
                                const idx_t* i;
                                ~ListGuard() {
                                    if (il) {
                                        il->release_codes(l, c);
                                        il->release_ids(l, i);
                                    }
                                }
                            } list_guard{
                                    ail ? nullptr : invlists,
                                    static_cast<size_t>(list_no),
                                    codes,
                                    ids};
                            const float* c_ptr = flat_q
                                    ? (flat_q->get_xb() +
                                       static_cast<size_t>(list_no) * d_sz)
                                    : (quantizer->reconstruct(
                                               list_no, tls_centroid.data()),
                                       tls_centroid.data());

                            float qr_l2 = 0.0f;
                            float v_min = 0.0f;
                            float v_max = 0.0f;
                            size_t sum_qq = 0;
                            rabitq::subtract_centroid_l2_minmax<QSL>(
                                    xq,
                                    c_ptr,
                                    d_sz,
                                    tls_rotated_q.data(),
                                    true,
                                    qr_l2,
                                    v_min,
                                    v_max);
                            const float delta_q = (v_max - v_min) / 15.0f;
                            if (delta_q <= 0.0f) {
                                std::memset(
                                        tls_rearranged_raw.data(),
                                        0,
                                        code_size_base * 4);
                            } else {
                                rabitq::quantize_and_rearrange_q4<QSL>(
                                        tls_rotated_q.data(),
                                        d_sz,
                                        v_min,
                                        1.0f / delta_q,
                                        tls_rearranged_raw.data(),
                                        sum_qq);
                            }

                            const float delta = (v_max - v_min) / 15.0f;
                            const float c1 = 2.0f * delta * inv_d_sqrt;
                            const float c2 = 2.0f * v_min * inv_d_sqrt;
                            const float c34 = inv_d_sqrt *
                                    (delta * sum_qq + d_sz * v_min);
                            const float g_error = std::sqrt(qr_l2);
                            const float qr_base = is_l2
                                    ? qr_l2
                                    : fvec_inner_product(xq, c_ptr, d_sz);

                            constexpr size_t kTile = 32;
                            if (tls_ref_list.size() < kTile) {
                                tls_ref_list.resize(kTile);
                            }
                            if constexpr (
                                    SL == SIMDLevel::AVX512 ||
                                    SL == SIMDLevel::AVX512_VPOPCNT) {
                                if (use_vbmi_vnni_s2 &&
                                    tls_exact_ids.size() < kTile) {
                                    tls_exact_ids.resize(kTile);
                                }
                            }
                            // Lazily quantize rotated_q once per list for Zen 5
                            // VBMI+VNNI Stage-2 screening.
                            bool q_i8_ready = false;
                            bool q_i8_valid = false;
                            float q_i8_scale = 0.0f;
                            float q_i8_ip_err = 0.0f;
                            float q_i8_bias = 0.0f;

                            nlist_visited++;
                            for (size_t j0 = 0; j0 < ls; j0 += kTile) {
                                const size_t ntile =
                                        std::min<size_t>(kTile, ls - j0);
                                const uint8_t* t_codes = codes + j0 * code_size;
                                const idx_t* t_ids = ids + j0;
                                const size_t nref =
                                        rabitq::scan_stage1_strided_q4<SL>(
                                                tls_rearranged_raw.data(),
                                                t_codes,
                                                code_size,
                                                code_size_base,
                                                ntile,
                                                is_l2,
                                                qr_l2,
                                                c1,
                                                c2,
                                                c34,
                                                g_error,
                                                qr_norm_ip,
                                                g_dis[0],
                                                tls_ref_list.data());
                                if (nref == 0) {
                                    continue;
                                }
                                ndis += nref;

                                const uint32_t* eval_ids = tls_ref_list.data();
                                size_t n_eval = nref;

                                if constexpr (
                                        SL == SIMDLevel::AVX512 ||
                                        SL == SIMDLevel::AVX512_VPOPCNT) {
                                    if (use_vbmi_vnni_s2 && nref >= 2) {
                                        if (!q_i8_ready) {
                                            q_i8_ready = true;
                                            q_i8_valid = rabitq::multibit::
                                                    quantize_rotated_q_i8<SL>(
                                                            tls_rotated_q.data(),
                                                            d_sz,
                                                            s2_err_scale,
                                                            tls_q_i8.data(),
                                                            q_i8_scale,
                                                            q_i8_ip_err,
                                                            q_i8_bias);
                                        }
                                        if (q_i8_valid) {
                                            const float scale = q_i8_scale;
                                            const float ip_err = q_i8_ip_err;
                                            const float bias_q = q_i8_bias;
                                            const int8_t* qi8 = tls_q_i8.data();
                                            const float thr = g_dis[0];
                                            size_t ne = 0;
                                            size_t si_pos = 0;
                                            for (; si_pos < nref; si_pos += 4) {
                                                const size_t rem = std::min<
                                                        size_t>(
                                                        4, nref - si_pos);
                                                if (rem == 4 &&
                                                    si_pos + 8 <= nref) {
                                                    for (int u = 4; u < 8;
                                                         ++u) {
                                                        const uint8_t* ep =
                                                                t_codes +
                                                                tls_ref_list
                                                                        [si_pos +
                                                                         u] *
                                                                        code_size +
                                                                ex_offset;
                                                        __builtin_prefetch(
                                                                ep, 0, 3);
                                                        __builtin_prefetch(
                                                                ep + 64, 0, 3);
                                                    }
                                                }
                                                const uint8_t* sptrs[4];
                                                const uint8_t* eptrs[4];
                                                for (size_t u = 0; u < rem;
                                                     ++u) {
                                                    const uint8_t* c = t_codes +
                                                            tls_ref_list
                                                                    [si_pos +
                                                                     u] *
                                                                    code_size;
                                                    sptrs[u] = c;
                                                    eptrs[u] = c + ex_offset;
                                                }
                                                for (size_t u = rem; u < 4;
                                                     ++u) {
                                                    sptrs[u] = sptrs[0];
                                                    eptrs[u] = eptrs[0];
                                                }
                                                int32_t dots[4];
                                                rabitq::multibit::
                                                        dot_3exbit_u8i8_vbmi_vnni_4<
                                                                SL>(
                                                                sptrs,
                                                                eptrs,
                                                                qi8,
                                                                d_sz,
                                                                dots);
                                                for (size_t u = 0; u < rem;
                                                     ++u) {
                                                    const uint32_t jj =
                                                            tls_ref_list
                                                                    [si_pos +
                                                                     u];
                                                    const auto* ex_fac = reinterpret_cast<
                                                            const rabitq_utils::
                                                                    ExtraBitsFactors*>(
                                                            t_codes +
                                                            jj * code_size +
                                                            ex_fac_offset);
                                                    const float ip_approx =
                                                            scale *
                                                            (static_cast<float>(
                                                                     dots[u]) +
                                                             bias_q);
                                                    const float term =
                                                            ex_fac->f_rescale_ex *
                                                            ip_approx;
                                                    const float margin =
                                                            std::fabs(
                                                                    ex_fac->f_rescale_ex) *
                                                                    ip_err +
                                                            1e-4f *
                                                                    (std::fabs(
                                                                             qr_base) +
                                                                     std::fabs(
                                                                             ex_fac->f_add_ex) +
                                                                     std::fabs(
                                                                             term));
                                                    if (is_l2) {
                                                        const float lb = std::max(
                                                                0.0f,
                                                                qr_base +
                                                                        ex_fac->f_add_ex +
                                                                        term -
                                                                        margin);
                                                        if (!(lb >= thr)) {
                                                            tls_exact_ids[ne++] =
                                                                    jj;
                                                        }
                                                    } else {
                                                        const float ub = qr_base +
                                                                ex_fac->f_add_ex +
                                                                term + margin;
                                                        if (!(ub <= thr)) {
                                                            tls_exact_ids[ne++] =
                                                                    jj;
                                                        }
                                                    }
                                                }
                                            }
                                            eval_ids = tls_exact_ids.data();
                                            n_eval = ne;
                                        }
                                    }
                                }

                                size_t ri = 0;
                                for (; ri + 4 <= n_eval; ri += 4) {
                                    if (ri + 8 <= n_eval) {
                                        for (int u = 4; u < 8; ++u) {
                                            const uint8_t* ep = t_codes +
                                                    eval_ids[ri + u] *
                                                            code_size +
                                                    ex_offset;
                                            __builtin_prefetch(ep, 0, 3);
                                            __builtin_prefetch(ep + 64, 0, 3);
                                        }
                                    }
                                    const uint8_t* sptrs[4];
                                    const uint8_t* eptrs[4];
                                    for (int u = 0; u < 4; ++u) {
                                        const uint8_t* c = t_codes +
                                                eval_ids[ri + u] * code_size;
                                        sptrs[u] = c;
                                        eptrs[u] = c + ex_offset;
                                    }
                                    float ips[4];
                                    rabitq::multibit::compute_ip_3exbit_batch_4<
                                            SL>(
                                            sptrs,
                                            eptrs,
                                            tls_rotated_q.data(),
                                            d_sz,
                                            kCb3,
                                            ips);
                                    for (int u = 0; u < 4; ++u) {
                                        const size_t jj = eval_ids[ri + u];
                                        const auto* ex_fac = reinterpret_cast<
                                                const rabitq_utils::
                                                        ExtraBitsFactors*>(
                                                t_codes + jj * code_size +
                                                ex_fac_offset);
                                        float dist = qr_base +
                                                ex_fac->f_add_ex +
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
                                                        t_ids[jj]);
                                                nheap_updates++;
                                            }
                                        } else if (dist > g_dis[0]) {
                                            heap_replace_top<
                                                    CMin<float, idx_t>>(
                                                    k_sz,
                                                    g_dis,
                                                    g_ids,
                                                    dist,
                                                    t_ids[jj]);
                                            nheap_updates++;
                                        }
                                    }
                                }
                                for (; ri < n_eval; ++ri) {
                                    const size_t jj = eval_ids[ri];
                                    const uint8_t* c = t_codes + jj * code_size;
                                    const auto* ex_fac = reinterpret_cast<
                                            const rabitq_utils::
                                                    ExtraBitsFactors*>(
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
                                        if (dist < g_dis[0]) {
                                            heap_replace_top<
                                                    CMax<float, idx_t>>(
                                                    k_sz,
                                                    g_dis,
                                                    g_ids,
                                                    dist,
                                                    t_ids[jj]);
                                            nheap_updates++;
                                        }
                                    } else if (dist > g_dis[0]) {
                                        heap_replace_top<CMin<float, idx_t>>(
                                                k_sz,
                                                g_dis,
                                                g_ids,
                                                dist,
                                                t_ids[jj]);
                                        nheap_updates++;
                                    }
                                }
                            }
                        }

                        if (is_l2) {
                            heap_reorder<CMax<float, idx_t>>(
                                    k_sz, g_dis, g_ids);
                        } else {
                            heap_reorder<CMin<float, idx_t>>(
                                    k_sz, g_dis, g_ids);
                        }
                        std::memcpy(
                                distances + static_cast<size_t>(q) * k_sz,
                                g_dis,
                                sizeof(float) * k_sz);
                        std::memcpy(
                                labels + static_cast<size_t>(q) * k_sz,
                                g_ids,
                                sizeof(idx_t) * k_sz);
                    }
                            });
                });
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
