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
    const bool use_omp = (omp_get_max_threads() > 1 && n > 1);
    const bool use_vbmi_vnni_s2 = x86_isa_caps::has_avx512_vbmi() &&
            x86_isa_caps::has_avx512_vnni() && d_sz >= 32 && (d_sz % 32) == 0;
    const float s2_err_scale = 7.5f * std::sqrt(static_cast<float>(d_sz));

    // Order queries by primary coarse centroid so consecutive queries on the
    // same core reuse L1D/L2 inverted lists (lock-free, zero contention).
    std::vector<idx_t> q_ord;
    const bool use_q_ord = use_omp && cur_nprobe >= 1 && n >= 32 &&
            nlist > 0 && nlist <= (1ULL << 20);
    if (use_q_ord) {
        const size_t n_sz = static_cast<size_t>(n);
        q_ord.resize(n_sz);
        std::vector<uint32_t> cnt(nlist + 2, 0);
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
        std::vector<uint32_t> pos(cnt.begin(), cnt.begin() + nlist + 1);
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t c0 = assign[q * cur_nprobe];
            const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
                    ? static_cast<size_t>(c0) + 1
                    : 0;
            q_ord[pos[b]++] = static_cast<idx_t>(q);
        }
    }

    size_t ndis = 0;
    size_t nlist_visited = 0;
    size_t nheap_updates = 0;

#pragma omp parallel if (use_omp) \
        reduction(+ : ndis, nlist_visited, nheap_updates)
    {
        std::vector<float> tls_centroid(d_sz);
        std::vector<float> tls_rotated_q(d_sz);
        std::vector<uint8_t> tls_rearranged_raw(code_size_base * 4);
        std::vector<uint32_t> tls_ref_list;
        tls_ref_list.reserve(1024);
        std::vector<int8_t> tls_q_i8(use_vbmi_vnni_s2 ? d_sz : 0);
        std::vector<uint32_t> tls_exact_ids;
        if (use_vbmi_vnni_s2) {
            tls_exact_ids.reserve(1024);
        }
        std::vector<float> loc_dis(k_sz);
        std::vector<idx_t> loc_ids(k_sz);

        with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_VPOPCNT>(
                [&]<SIMDLevel SL>() {
                    with_selected_simd_levels<
                            rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                            [&]<SIMDLevel QSL>() {
#pragma omp for schedule(guided, 4)
                    for (int64_t qi = 0; qi < n; ++qi) {
                        const int64_t q = use_q_ord ? q_ord[qi] : qi;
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
                            const size_t ls = invlists->list_size(list_no);
                            if (ls == 0) {
                                continue;
                            }
                            InvertedLists::ScopedCodes sc(invlists, list_no);
                            InvertedLists::ScopedIds si(invlists, list_no);
                            const uint8_t* codes = sc.get();
                            const idx_t* ids = si.get();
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
                                    if (use_vbmi_vnni_s2 && nref >= 4) {
                                        if (!q_i8_ready) {
                                            q_i8_ready = true;
                                            const float* rq =
                                                    tls_rotated_q.data();
                                            float max_abs = 0.0f;
                                            for (size_t i = 0; i < d_sz; ++i) {
                                                max_abs = std::max(
                                                        max_abs,
                                                        std::fabs(rq[i]));
                                            }
                                            if (max_abs > 0.0f &&
                                                std::isfinite(max_abs)) {
                                                q_i8_valid = true;
                                                q_i8_scale = max_abs / 127.0f;
                                                const float inv_scale =
                                                        127.0f / max_abs;
                                                int8_t* qi8 = tls_q_i8.data();
                                                int32_t sum_qi = 0;
                                                float err2 = 0.0f;
                                                for (size_t i = 0; i < d_sz;
                                                     ++i) {
                                                    int qv = static_cast<int>(
                                                            std::lrintf(
                                                                    rq[i] *
                                                                    inv_scale));
                                                    qv = std::max(
                                                            -127,
                                                            std::min(127, qv));
                                                    qi8[i] =
                                                            static_cast<int8_t>(
                                                                    qv);
                                                    sum_qi += qv;
                                                    const float df = rq[i] -
                                                            q_i8_scale *
                                                                    static_cast<
                                                                            float>(
                                                                            qv);
                                                    err2 += df * df;
                                                }
                                                q_i8_ip_err = std::sqrt(err2) *
                                                        s2_err_scale;
                                                q_i8_bias = -7.5f *
                                                        static_cast<float>(
                                                                sum_qi);
                                            }
                                        }
                                        if (q_i8_valid) {
                                            const float scale = q_i8_scale;
                                            const float ip_err = q_i8_ip_err;
                                            const float bias_q = q_i8_bias;
                                            const int8_t* qi8 = tls_q_i8.data();
                                            const float thr = g_dis[0];
                                            size_t ne = 0;
                                            size_t si_pos = 0;
                                            for (; si_pos + 4 <= nref;
                                                 si_pos += 4) {
                                                if (si_pos + 8 <= nref) {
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
                                                for (int u = 0; u < 4; ++u) {
                                                    const uint8_t* c = t_codes +
                                                            tls_ref_list
                                                                    [si_pos +
                                                                     u] *
                                                                    code_size;
                                                    sptrs[u] = c;
                                                    eptrs[u] = c + ex_offset;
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
                                                for (int u = 0; u < 4; ++u) {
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
                                            for (; si_pos < nref; ++si_pos) {
                                                tls_exact_ids[ne++] =
                                                        tls_ref_list[si_pos];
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
