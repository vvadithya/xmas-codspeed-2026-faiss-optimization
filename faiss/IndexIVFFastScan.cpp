/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexIVFFastScan.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <set>

#include <omp.h>

#include <memory>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/fast_scan/FastScanDistancePostProcessing.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/impl/fast_scan/simd_result_handlers.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/invlists/BlockInvertedLists.h>
#include <faiss/utils/hamming.h>
#include <faiss/utils/quantize_lut.h>
#include <faiss/utils/utils.h>

namespace faiss {

inline size_t roundup(size_t a, size_t b) {
    return (a + b - 1) / b * b;
}

IndexIVFFastScan::IndexIVFFastScan(
        Index* quantizer_in,
        size_t d_in,
        size_t nlist_in,
        size_t code_size_in,
        MetricType metric,
        bool own_invlists_in)
        : IndexIVF(
                  quantizer_in,
                  d_in,
                  nlist_in,
                  code_size_in,
                  metric,
                  own_invlists_in) {
    // unlike other indexes, we prefer no residuals for performance reasons.
    by_residual = false;
    FAISS_THROW_IF_NOT(metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT);
}

IndexIVFFastScan::IndexIVFFastScan() {
    bbs = 0;
    M2 = 0;
    is_trained = false;
    by_residual = false;
}

void IndexIVFFastScan::init_fastscan(
        Quantizer* fine_quantizer_in,
        size_t M_in,
        size_t nbits_init,
        size_t nlist_in,
        MetricType /* metric */,
        int bbs_2,
        bool own_invlists_in) {
    FAISS_THROW_IF_NOT(bbs_2 % 32 == 0);
    FAISS_THROW_IF_NOT(nbits_init == 4);
    FAISS_THROW_IF_NOT(fine_quantizer_in->d == static_cast<size_t>(d));

    this->fine_quantizer = fine_quantizer_in;
    this->M = M_in;
    this->nbits = nbits_init;
    this->bbs = bbs_2;
    ksub = (1 << nbits_init);
    M2 = roundup(M_in, 2);
    code_size = M2 / 2;
    FAISS_THROW_IF_NOT(code_size == fine_quantizer_in->code_size);

    is_trained = false;
    if (own_invlists_in) {
        replace_invlists(
                new BlockInvertedLists(nlist_in, get_CodePacker()), true);
    }
}

void IndexIVFFastScan::init_code_packer() {
    auto bil = dynamic_cast<BlockInvertedLists*>(invlists);
    if (!bil) {
        // invlists is not block-packed (e.g., when own_invlists=false).
        // Nothing to do — the caller manages inverted lists externally.
        return;
    }
    delete bil->packer; // in case there was one before
    bil->packer = get_CodePacker();
}

IndexIVFFastScan::~IndexIVFFastScan() = default;

/*********************************************************
 * Code management functions
 *********************************************************/

size_t IndexIVFFastScan::code_packing_stride() const {
    // Default: use standard M-byte stride
    return 0;
}

size_t IndexIVFFastScan::get_block_stride() const {
    std::unique_ptr<CodePacker> packer(get_CodePacker());
    FAISS_THROW_IF_NOT_MSG(
            packer->nvec == static_cast<size_t>(bbs),
            "CodePacker must pack bbs vectors per block for fast-scan");
    return packer->block_size;
}

void IndexIVFFastScan::add_with_ids(
        idx_t n,
        const float* x,
        const idx_t* xids) {
    FAISS_THROW_IF_NOT(is_trained);

    // do some blocking to avoid excessive allocs
    constexpr idx_t bs = 65536;
    if (n > bs) {
        double t0 = getmillisecs();
        for (idx_t i0 = 0; i0 < n; i0 += bs) {
            idx_t i1 = std::min(n, i0 + bs);
            if (verbose) {
                double t1 = getmillisecs();
                double elapsed_time = (t1 - t0) / 1000;
                double total_time = 0;
                if (i0 != 0) {
                    total_time = elapsed_time / i0 * n;
                }
                size_t mem = get_mem_usage_kb() / (1 << 10);

                printf("IndexIVFFastScan::add_with_ids %zd/%zd, time %.2f/%.2f, RSS %zdMB\n",
                       size_t(i1),
                       size_t(n),
                       elapsed_time,
                       total_time,
                       mem);
            }
            add_with_ids(i1 - i0, x + i0 * d, xids ? xids + i0 : nullptr);
        }
        return;
    }
    InterruptCallback::check();

    direct_map.check_can_add(xids);
    std::unique_ptr<idx_t[]> idx(new idx_t[n]);
    quantizer->assign(n, x, idx.get());

    AlignedTable<uint8_t> flat_codes(n * code_size);
    encode_vectors(n, x, idx.get(), flat_codes.get());

    DirectMapAdd dm_adder(direct_map, n, xids);
    BlockInvertedLists* bil = dynamic_cast<BlockInvertedLists*>(invlists);
    FAISS_THROW_IF_NOT_MSG(bil, "only block inverted lists supported");

    // prepare batches
    std::vector<idx_t> order(n);
    for (idx_t i = 0; i < n; i++) {
        order[i] = i;
    }

    // TODO should not need stable
    std::stable_sort(order.begin(), order.end(), [&idx](idx_t a, idx_t b) {
        return idx[a] < idx[b];
    });

    // Get stride for packing codes with potential embedded metadata
    size_t pack_stride = code_packing_stride();

    // TODO parallelize
    idx_t i0 = 0;
    while (i0 < n) {
        idx_t list_no = idx[order[i0]];
        idx_t i1 = i0 + 1;
        while (i1 < n && idx[order[i1]] == list_no) {
            i1++;
        }

        if (list_no == -1) {
            i0 = i1;
            continue;
        }

        // make linear array
        AlignedTable<uint8_t> list_codes((i1 - i0) * code_size);
        size_t list_size = bil->list_size(list_no);

        bil->resize(list_no, list_size + i1 - i0);

        for (idx_t i = i0; i < i1; i++) {
            size_t ofs = list_size + i - i0;
            idx_t id = xids ? xids[order[i]] : ntotal + order[i];
            dm_adder.add(order[i], list_no, ofs);
            bil->ids[list_no][ofs] = id;
            memcpy(list_codes.data() + (i - i0) * code_size,
                   flat_codes.data() + order[i] * code_size,
                   code_size);
        }
        pq4_pack_codes_range(
                list_codes.data(),
                M,
                list_size,
                list_size + i1 - i0,
                bbs,
                M2,
                bil->codes[list_no].data(),
                pack_stride,
                get_block_stride());

        postprocess_packed_codes(
                list_no, list_size, i1 - i0, list_codes.data());

        i0 = i1;
    }

    ntotal += n;
}

CodePacker* IndexIVFFastScan::get_CodePacker() const {
    return new CodePackerPQ4(M, bbs);
}

/*********************************************************
 * search
 *********************************************************/

namespace {

template <class C, typename dis_t>
void estimators_from_tables_generic(
        const IndexIVFFastScan& index,
        const uint8_t* codes,
        size_t ncodes,
        const dis_t* dis_table,
        const int64_t* ids,
        float bias,
        size_t k,
        typename C::T* heap_dis,
        int64_t* heap_ids,
        const FastScanDistancePostProcessing& context) {
    using accu_t = typename C::T;
    size_t nscale = context.pq2x4_scale ? 2 : 0;
    for (size_t j = 0; j < ncodes; ++j) {
        BitstringReader bsr(codes + j * index.code_size, index.code_size);
        accu_t dis = bias;
        const dis_t* __restrict dt = dis_table;

        for (size_t m = 0; m < index.M - nscale; m++) {
            uint64_t c = bsr.read(static_cast<int>(index.nbits));
            dis += dt[c];
            dt += index.ksub;
        }

        if (nscale) {
            for (size_t m = 0; m < nscale; m++) {
                uint64_t c = bsr.read(static_cast<int>(index.nbits));
                dis += dt[c] * context.pq2x4_scale;
                dt += index.ksub;
            }
        }

        if (C::cmp(heap_dis[0], dis)) {
            heap_pop<C>(k, heap_dis, heap_ids);
            heap_push<C>(k, heap_dis, heap_ids, dis, ids[j]);
        }
    }
}

} // anonymous namespace

/*********************************************************
 * Look-Up Table functions
 *********************************************************/
using namespace quantize_lut;

void IndexIVFFastScan::compute_LUT_uint8(
        size_t n,
        const float* x,
        const CoarseQuantized& cq,
        AlignedTable<uint8_t>& dis_tables,
        AlignedTable<uint16_t>& biases,
        float* normalizers,
        const FastScanDistancePostProcessing& context) const {
    AlignedTable<float> dis_tables_float;
    AlignedTable<float> biases_float;

    compute_LUT(n, x, cq, dis_tables_float, biases_float, context);
    size_t cur_nprobe = cq.nprobe;
    bool lut_is_3d = lookup_table_is_3d();
    size_t dim123 = ksub * M;
    size_t dim123_2 = ksub * M2;
    if (lut_is_3d) {
        dim123 *= cur_nprobe;
        dim123_2 *= cur_nprobe;
    }
    dis_tables.resize(n * dim123_2);
    if (biases_float.get()) {
        biases.resize(n * cur_nprobe);
    }

    // OMP for MSVC requires i to have signed integral type
#pragma omp parallel for if (n > 100)
    for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
        const float* t_in = dis_tables_float.get() + i * dim123;
        const float* b_in = nullptr;
        uint8_t* t_out = dis_tables.get() + i * dim123_2;
        uint16_t* b_out = nullptr;
        if (biases_float.get()) {
            b_in = biases_float.get() + i * cur_nprobe;
            b_out = biases.get() + i * cur_nprobe;
        }

        quantize_LUT_and_bias(
                cur_nprobe,
                M,
                ksub,
                lut_is_3d,
                t_in,
                b_in,
                t_out,
                M2,
                b_out,
                normalizers + 2 * i,
                normalizers + 2 * i + 1);
    }
}

/*********************************************************
 * Search functions
 *********************************************************/

void IndexIVFFastScan::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params_in) const {
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(
                params, "IndexIVFFastScan params have incorrect type");
    }

    search_preassigned(
            n, x, k, nullptr, nullptr, distances, labels, false, params);
}

void IndexIVFFastScan::search_preassigned(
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
    size_t cur_nprobe = this->nprobe;
    if (params) {
        // Range-search-only option.
        FAISS_THROW_IF_NOT_MSG(
                params->max_empty_result_buckets == 0,
                "max_empty_result_buckets is a range-search knob and is "
                "not honored by fastscan knn search");
        cur_nprobe = params->nprobe;
    }

    FAISS_THROW_IF_MSG(store_pairs, "store_pairs not supported for this index");
    FAISS_THROW_IF_MSG(stats, "stats not supported for this index");
    FAISS_THROW_IF_NOT(k > 0);
    FastScanDistancePostProcessing empty_context{};

    const CoarseQuantized cq = {cur_nprobe, centroid_dis, assign};
    search_dispatch_implem(
            n, x, k, distances, labels, cq, empty_context, params);
}

void IndexIVFFastScan::range_search(
        idx_t n,
        const float* x,
        float radius,
        RangeSearchResult* result,
        const SearchParameters* params_in) const {
    size_t cur_nprobe = this->nprobe;
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(
                params, "IndexIVFFastScan params have incorrect type");
        // k-NN-only options.
        FAISS_THROW_IF_NOT_MSG(
                params->max_lists_num == 0,
                "max_lists_num is a knn knob and is not honored by "
                "fastscan range search");
        FAISS_THROW_IF_MSG(
                params->ensure_topk_full,
                "ensure_topk_full is a knn knob and is not honored by "
                "fastscan range search");
        FAISS_THROW_IF_NOT_MSG(
                params->max_codes == 0,
                "max_codes is not honored by fastscan range search");
        cur_nprobe = params->nprobe;
    }
    FastScanDistancePostProcessing empty_context{};

    const CoarseQuantized cq = {cur_nprobe, nullptr, nullptr};
    range_search_dispatch_implem(
            n, x, radius, *result, cq, empty_context, params);
}

namespace {

using CoarseQuantized = IndexIVFFastScan::CoarseQuantized;

struct CoarseQuantizedWithBuffer : CoarseQuantized {
    explicit CoarseQuantizedWithBuffer(const CoarseQuantized& cq)
            : CoarseQuantized(cq) {}

    bool done() const {
        return ids != nullptr;
    }

    std::vector<idx_t> ids_buffer;
    std::vector<float> dis_buffer;

    void quantize(
            const Index* quantizer,
            idx_t n,
            const float* x,
            const SearchParameters* quantizer_params) {
        dis_buffer.resize(nprobe * n);
        ids_buffer.resize(nprobe * n);
        quantizer->search(
                n,
                x,
                nprobe,
                dis_buffer.data(),
                ids_buffer.data(),
                quantizer_params);
        dis = dis_buffer.data();
        ids = ids_buffer.data();
    }
};

struct CoarseQuantizedSlice : CoarseQuantizedWithBuffer {
    const size_t i0, i1;
    CoarseQuantizedSlice(const CoarseQuantized& cq, size_t i0_in, size_t i1_in)
            : CoarseQuantizedWithBuffer(cq), i0(i0_in), i1(i1_in) {
        if (done()) {
            dis += nprobe * i0;
            ids += nprobe * i0;
        }
    }

    void quantize_slice(
            const Index* quantizer,
            const float* x,
            const SearchParameters* quantizer_params) {
        quantize(quantizer, i1 - i0, x + quantizer->d * i0, quantizer_params);
    }
};

int compute_search_nslice(
        const IndexIVFFastScan* index,
        size_t n,
        size_t cur_nprobe) {
    int nslice;
    if (n <= static_cast<size_t>(omp_get_max_threads())) {
        nslice = static_cast<int>(n);
    } else if (index->lookup_table_is_3d()) {
        // make sure we don't make too big LUT tables
        size_t lut_size_per_query = index->M * index->ksub * cur_nprobe *
                (sizeof(float) + sizeof(uint8_t));

        size_t max_lut_size = precomputed_table_max_bytes;
        // how many queries we can handle within mem budget
        size_t nq_ok = std::max(max_lut_size / lut_size_per_query, size_t(1));
        nslice = static_cast<int>(roundup(
                std::max(size_t(n / nq_ok), size_t(1)), omp_get_max_threads()));
    } else {
        // LUTs unlikely to be a limiting factor
        nslice = omp_get_max_threads();
    }
    return nslice;
}

} // namespace

std::unique_ptr<FastScanCodeScanner> IndexIVFFastScan::make_knn_scanner(
        bool is_max,
        idx_t n,
        idx_t k,
        float* distances,
        idx_t* labels,
        const IDSelector* sel,
        int impl,
        const FastScanDistancePostProcessing&) const {
    return make_fast_scan_knn_scanner(
            is_max,
            impl,
            n,
            0,
            k,
            distances,
            labels,
            sel,
            /*with_id_map=*/true);
}

void IndexIVFFastScan::search_dispatch_implem(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq_in,
        const FastScanDistancePostProcessing& context,
        const IVFSearchParameters* params) const {
    const idx_t cur_nprobe = params ? params->nprobe : this->nprobe;
    const IDSelector* sel = (params) ? params->sel : nullptr;
    const SearchParameters* quantizer_params =
            params ? params->quantizer_params : nullptr;

    bool is_max = !is_similarity_metric(metric_type);

    if (n == 0) {
        return;
    }

    // actual implementation used
    int impl = implem;

    // Early-stop k-NN options require the per-query implementations.
    const bool any_early_term_knob = params &&
            (params->max_codes != 0 || params->max_lists_num != 0 ||
             params->ensure_topk_full);

    if (impl == 0) {
        // Auto-select the per-query path when early-stop budgets are used.
        if (bbs == 32 && !any_early_term_knob) {
            impl = 12;
        } else {
            impl = 10;
        }
        if (k > 20) { // use reservoir rather than heap
            impl++;
        }
    }

    bool multiple_threads =
            n > 1 && impl >= 10 && impl <= 13 && omp_get_max_threads() > 1;
    if (impl >= 100) {
        multiple_threads = false;
        impl -= 100;
    }

    if (any_early_term_knob) {
        FAISS_THROW_IF_NOT_MSG(
                impl == 10 || impl == 11,
                "max_codes / max_lists_num / ensure_topk_full are only "
                "supported by IndexIVFFastScan implem 10/11; set "
                "index.implem = 10 (or 11 for k>20) explicitly, or leave it "
                "at the default 0");
    }

    CoarseQuantizedWithBuffer cq(cq_in);
    cq.nprobe = cur_nprobe;

    // Zero-allocation list-major FastScan path (implem == 0, bbs == 32):
    // scans each inverted list ONCE across up to 12 queries at a time (QBS
    // 0x3333 on Zen 5 AVX-512 / AVX2) with cache-line-padded global uint16_t
    // heaps and TTAS spinlocks, avoiding the per-thread query slicing that
    // re-reads every inverted list nthreads times.
    const bool lut_fits_budget = !lookup_table_is_3d() ||
            (static_cast<size_t>(n) * static_cast<size_t>(cur_nprobe) * ksub *
                     M2 <=
             precomputed_table_max_bytes);
    const size_t est_scan_codes = static_cast<size_t>(n) *
            static_cast<size_t>(cur_nprobe) *
            (ntotal / std::max<size_t>(nlist, 1));
    const bool small_n_list_par = omp_get_max_threads() > 1 &&
            n < omp_get_max_threads() &&
            static_cast<size_t>(n) * static_cast<size_t>(cur_nprobe) >= 4 &&
            est_scan_codes >= 32768;
    if (this->implem == 0 && bbs == 32 && !any_early_term_knob &&
        sel == nullptr && (skip & 16) == 0 && k > 0 && k <= 256 && n >= 1 &&
        (small_n_list_par ||
         (n >= 16 &&
          static_cast<size_t>(n) * static_cast<size_t>(cur_nprobe) >= 128)) &&
        ntotal < (size_t(1) << 32) && lut_fits_budget &&
        context.query_factors == nullptr && context.rotated_q == nullptr &&
        context.qb == 0) {
        if (!cq.done()) {
            cq.quantize(quantizer, n, x, quantizer_params);
        }

        const size_t n_sz = static_cast<size_t>(n);
        const size_t k_sz = static_cast<size_t>(k);
        const size_t nprobe_sz = static_cast<size_t>(cur_nprobe);
        const size_t dim12 = ksub * M2;
        const bool single_LUT = !lookup_table_is_3d();
        const size_t block_stride = get_block_stride();
        const int max_nt = omp_get_max_threads();
        const int max_qbs_batch =
                (this->qbs2 > 0 && this->qbs2 <= 12) ? static_cast<int>(this->qbs2)
                                                     : 12;
        const uint16_t neutral_u16 = is_max ? CMax<uint16_t, idx_t>::neutral()
                                            : CMin<uint16_t, idx_t>::neutral();
        const size_t est_code_bytes = (ntotal / 32 + nlist) * block_stride;

        // Check primary-centroid sharing before allocating DRAM dis_tables or
        // launching a separate compute_LUT_uint8 OpenMP region.
        bool high_centroid_sharing = false;
        std::vector<uint32_t> cnt;
        if (max_nt > 1 && single_LUT && n_sz >= static_cast<size_t>(max_nt) * 2 &&
            est_code_bytes <= (32ULL << 20)) {
            cnt.assign(nlist + 2, 0);
            for (size_t q = 0; q < n_sz; ++q) {
                const idx_t c0 = cq.ids[q * nprobe_sz];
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
            high_centroid_sharing =
                    (n_unique_c0 > 0 && n_sz * 2 >= n_unique_c0 * 5);
        }

        // Lock-free fused per-query FastScan path when centroid sharing is low
        // (or single-threaded): eliminates the DRAM dis_tables allocation,
        // the separate compute_LUT_uint8 OpenMP region, global CSR sorting,
        // qsync spinlocks, and local_h_pos/resolved_hits indirection.
        // On native AVX-512 with enough queries & low sharing, use a 2-phase
        // lock-skipping list-major 6-query path (6x fewer code block loads).
        if (single_LUT && supports_single_query_LUT_uint8() &&
            (!high_centroid_sharing || max_nt == 1) &&
            est_code_bytes <= (64ULL << 20)) {
            const auto* bil =
                    dynamic_cast<const BlockInvertedLists*>(invlists);
            size_t ndis = 0;
            size_t nlist_visited = 0;
            const bool use_omp_q = (max_nt > 1 && n_sz > 1);
            with_simd_level([&]<SIMDLevel SL>() {
                constexpr bool is_avx512_fs =
                        (SL == SIMDLevel::AVX512 ||
                         SL == SIMDLevel::AVX512_SPR);
                if constexpr (is_avx512_fs) {
                    if (!SIMDConfig::avx512_split &&
                        context.pq2x4_scale == 0 && (M2 & 3) == 0 &&
                        max_nt > 1 && n_sz >= 64 && nprobe_sz >= 3 &&
                        n_sz * nprobe_sz >= 4 * nlist &&
                        est_code_bytes <= (32ULL << 20) && k_sz <= 256) {
                        static thread_local AlignedTable<uint8_t> tls_all_luts;
                        static thread_local std::vector<float> tls_norm2;
                        static thread_local std::vector<uint16_t> tls_work_dis;
                        static thread_local std::vector<idx_t> tls_work_ids;
                        static thread_local std::vector<uint32_t> tls_l_counts;
                        static thread_local std::vector<uint32_t> tls_l_pos;
                        static thread_local std::vector<uint32_t> tls_l_queries;
                        static thread_local std::vector<idx_t> tls_active;
                        tls_all_luts.keep_capacity = true;
                        tls_all_luts.resize(n_sz * dim12);
                        if (tls_norm2.size() < 2 * n_sz) {
                            tls_norm2.resize(2 * n_sz);
                        }
                        if (tls_work_dis.size() < n_sz * k_sz) {
                            tls_work_dis.resize(n_sz * k_sz);
                            tls_work_ids.resize(n_sz * k_sz);
                        }
                        tls_l_counts.assign(nlist + 1, 0);
                        tls_active.clear();
                        if (tls_active.capacity() < nlist) {
                            tls_active.reserve(nlist);
                        }
                        struct alignas(64) QSync512 {
                            std::atomic<uint8_t> lock{0};
                            std::atomic<uint16_t> thr{0};
                        };
                        std::unique_ptr<QSync512[]> qsync(new QSync512[n_sz]);
                        uint8_t* all_luts_ptr = tls_all_luts.get();
                        float* norm2_ptr = tls_norm2.data();
                        uint16_t* work_dis_ptr = tls_work_dis.data();
                        idx_t* work_ids_ptr = tls_work_ids.data();
                        uint32_t* lc_ptr = tls_l_counts.data();
                        uint32_t* lp_ptr = nullptr;
                        uint32_t* lq_ptr = nullptr;
                        idx_t* active_ptr = nullptr;
                        size_t n_active = 0;

#pragma omp parallel num_threads(max_nt) reduction(+ : ndis, nlist_visited)
                        {
                            // Phase 1: build query LUTs & prewarm ranks 0..1
#pragma omp for schedule(dynamic, 4)
                            for (int64_t q = 0; q < static_cast<int64_t>(n_sz);
                                 ++q) {
                                const size_t qu = static_cast<size_t>(q);
                                uint8_t* lut_ptr = all_luts_ptr + qu * dim12;
                                float* n2 = norm2_ptr + 2 * qu;
                                n2[0] = 1.0f;
                                n2[1] = 0.0f;
                                compute_single_query_LUT_uint8(
                                        x + qu * d, lut_ptr, n2);
                                uint16_t* h_dis = work_dis_ptr + qu * k_sz;
                                idx_t* h_ids = work_ids_ptr + qu * k_sz;
                                std::fill_n(h_dis, k_sz, neutral_u16);
                                std::fill_n(h_ids, k_sz, idx_t(-1));
                                const idx_t* q_ids = cq.ids + qu * nprobe_sz;
                                for (size_t r = 0; r < 2; ++r) {
                                    const idx_t lno = q_ids[r];
                                    if (lno < 0 ||
                                        static_cast<size_t>(lno) >= nlist) {
                                        continue;
                                    }
                                    const size_t ls = bil
                                            ? bil->ids[lno].size()
                                            : invlists->list_size(lno);
                                    if (ls == 0) {
                                        continue;
                                    }
                                    const uint8_t* c_ptr = bil
                                            ? bil->codes[lno].get()
                                            : invlists->get_codes(lno);
                                    const idx_t* i_ptr = bil
                                            ? bil->ids[lno].data()
                                            : invlists->get_ids(lno);
                                    struct P1Guard {
                                        const InvertedLists* il;
                                        size_t l;
                                        const uint8_t* c;
                                        const idx_t* i;
                                        ~P1Guard() {
                                            if (il) {
                                                il->release_codes(l, c);
                                                il->release_ids(l, i);
                                            }
                                        }
                                    } g{bil ? nullptr : invlists,
                                        static_cast<size_t>(lno),
                                        c_ptr,
                                        i_ptr};
                                    nlist_visited++;
                                    ndis += ls;
                                    pq4_scan_single_query_u16_impl<SL>(
                                            ls,
                                            static_cast<int>(M2),
                                            c_ptr,
                                            i_ptr,
                                            lut_ptr,
                                            0,
                                            block_stride,
                                            is_max,
                                            static_cast<int>(k),
                                            h_dis,
                                            h_ids);
                                }
                                qsync[qu].thr.store(
                                        h_dis[0], std::memory_order_relaxed);
                            }

#pragma omp single
                            {
                                for (size_t q = 0; q < n_sz; ++q) {
                                    const idx_t* q_ids = cq.ids + q * nprobe_sz;
                                    for (size_t r = 2; r < nprobe_sz; ++r) {
                                        const idx_t lno = q_ids[r];
                                        if (lno >= 0 &&
                                            static_cast<size_t>(lno) < nlist) {
                                            lc_ptr[static_cast<size_t>(lno) +
                                                   1]++;
                                        }
                                    }
                                }
                                for (size_t l = 0; l < nlist; ++l) {
                                    const size_t ls = bil
                                            ? bil->ids[l].size()
                                            : invlists->list_size(l);
                                    if (lc_ptr[l + 1] > 0 && ls > 0) {
                                        tls_active.push_back(
                                                static_cast<idx_t>(l));
                                    }
                                    lc_ptr[l + 1] += lc_ptr[l];
                                }
                                tls_l_pos.assign(
                                        tls_l_counts.begin(),
                                        tls_l_counts.begin() + nlist);
                                if (tls_l_queries.size() < lc_ptr[nlist]) {
                                    tls_l_queries.resize(lc_ptr[nlist]);
                                }
                                lp_ptr = tls_l_pos.data();
                                lq_ptr = tls_l_queries.data();
                                for (size_t q = 0; q < n_sz; ++q) {
                                    const idx_t* q_ids = cq.ids + q * nprobe_sz;
                                    for (size_t r = 2; r < nprobe_sz; ++r) {
                                        const idx_t lno = q_ids[r];
                                        if (lno >= 0 &&
                                            static_cast<size_t>(lno) < nlist) {
                                            lq_ptr[lp_ptr[static_cast<size_t>(
                                                                  lno)]++] =
                                                    static_cast<uint32_t>(q);
                                        }
                                    }
                                }
                                std::sort(
                                        tls_active.begin(),
                                        tls_active.end(),
                                        [&](idx_t a, idx_t b) {
                                            const size_t ma = lc_ptr[a + 1] -
                                                    lc_ptr[a];
                                            const size_t mb = lc_ptr[b + 1] -
                                                    lc_ptr[b];
                                            const size_t la = bil
                                                    ? bil->ids[a].size()
                                                    : invlists->list_size(a);
                                            const size_t lb = bil
                                                    ? bil->ids[b].size()
                                                    : invlists->list_size(b);
                                            return ma * la > mb * lb;
                                        });
                                active_ptr = tls_active.data();
                                n_active = tls_active.size();
                            }

                            // Phase 2: 6-query list-major AVX-512 scan
                            static thread_local std::vector<uint16_t> lh_dis;
                            static thread_local std::vector<uint32_t> lh_pos;
                            static thread_local std::vector<uint32_t> l_push;
                            static thread_local std::vector<
                                    std::pair<uint16_t, idx_t>>
                                    hits;
                            if (lh_dis.size() < 6 * k_sz) {
                                lh_dis.resize(6 * k_sz);
                                lh_pos.resize(6 * k_sz);
                            }
                            if (l_push.size() < 6) {
                                l_push.resize(6);
                            }
                            if (hits.size() < k_sz) {
                                hits.resize(k_sz);
                            }
                            const uint8_t* q_luts[6];
                            uint32_t q_map[6];

#pragma omp for schedule(dynamic, 1)
                            for (int64_t ai = 0;
                                 ai < static_cast<int64_t>(n_active);
                                 ++ai) {
                                const idx_t lno = active_ptr[ai];
                                const size_t ls = bil
                                        ? bil->ids[lno].size()
                                        : invlists->list_size(lno);
                                const uint32_t beg = lc_ptr[lno];
                                const uint32_t end = lc_ptr[lno + 1];
                                if (ls == 0 || beg == end) {
                                    continue;
                                }
                                const uint8_t* c_ptr = bil
                                        ? bil->codes[lno].get()
                                        : invlists->get_codes(lno);
                                const idx_t* i_ptr = bil
                                        ? bil->ids[lno].data()
                                        : invlists->get_ids(lno);
                                struct P2Guard {
                                    const InvertedLists* il;
                                    size_t l;
                                    const uint8_t* c;
                                    const idx_t* i;
                                    ~P2Guard() {
                                        if (il) {
                                            il->release_codes(l, c);
                                            il->release_ids(l, i);
                                        }
                                    }
                                } g{bil ? nullptr : invlists,
                                    static_cast<size_t>(lno),
                                    c_ptr,
                                    i_ptr};
                                nlist_visited++;
                                ndis += static_cast<size_t>(end - beg) * ls;

                                for (uint32_t p0 = beg; p0 < end; p0 += 6) {
                                    const int nc = static_cast<int>(
                                            std::min<uint32_t>(6, end - p0));
                                    for (int lq = 0; lq < nc; ++lq) {
                                        const uint32_t qno = lq_ptr[p0 + lq];
                                        q_map[lq] = qno;
                                        q_luts[lq] = all_luts_ptr +
                                                static_cast<size_t>(qno) *
                                                        dim12;
                                        lh_dis[lq * k_sz] = qsync[qno].thr.load(
                                                std::memory_order_relaxed);
                                        l_push[lq] = 0;
                                    }
                                    pq4_scan_list_major_u16_ptrs_impl<SL>(
                                            nc,
                                            ls,
                                            static_cast<int>(M2),
                                            c_ptr,
                                            q_luts,
                                            0,
                                            block_stride,
                                            is_max,
                                            nullptr,
                                            static_cast<int>(k),
                                            lh_dis.data(),
                                            lh_pos.data(),
                                            l_push.data());
                                    for (int lq = 0; lq < nc; ++lq) {
                                        if (l_push[lq] == 0) {
                                            continue;
                                        }
                                        const uint16_t* hd =
                                                lh_dis.data() + lq * k_sz;
                                        const uint32_t* hp =
                                                lh_pos.data() + lq * k_sz;
                                        size_t nr = 0;
                                        for (size_t j = 0; j < k_sz; ++j) {
                                            if (hp[j] !=
                                                std::numeric_limits<
                                                        uint32_t>::max()) {
                                                hits[nr++] = {
                                                        hd[j], i_ptr[hp[j]]};
                                            }
                                        }
                                        if (nr == 0) {
                                            continue;
                                        }
                                        const uint32_t qno = q_map[lq];
                                        uint16_t* gd =
                                                work_dis_ptr +
                                                static_cast<size_t>(qno) * k_sz;
                                        idx_t* gi =
                                                work_ids_ptr +
                                                static_cast<size_t>(qno) * k_sz;
                                        auto& lk = qsync[qno].lock;
                                        while (lk.exchange(
                                                       1,
                                                       std::memory_order_acquire) !=
                                               0) {
                                            while (lk.load(
                                                           std::memory_order_relaxed) !=
                                                   0) {
#if defined(__x86_64__) || defined(_M_X64)
                                                __builtin_ia32_pause();
#endif
                                            }
                                        }
                                        if (is_max) {
                                            using C = CMax<uint16_t, idx_t>;
                                            for (size_t j = 0; j < nr; ++j) {
                                                if (C::cmp(gd[0],
                                                           hits[j].first)) {
                                                    heap_replace_top<C>(
                                                            k_sz,
                                                            gd,
                                                            gi,
                                                            hits[j].first,
                                                            hits[j].second);
                                                }
                                            }
                                        } else {
                                            using C = CMin<uint16_t, idx_t>;
                                            for (size_t j = 0; j < nr; ++j) {
                                                if (C::cmp(gd[0],
                                                           hits[j].first)) {
                                                    heap_replace_top<C>(
                                                            k_sz,
                                                            gd,
                                                            gi,
                                                            hits[j].first,
                                                            hits[j].second);
                                                }
                                            }
                                        }
                                        qsync[qno].thr.store(
                                                gd[0],
                                                std::memory_order_relaxed);
                                        lk.store(0, std::memory_order_release);
                                    }
                                }
                            }

                            // Phase 3: reorder & dequantize
#pragma omp for schedule(static)
                            for (int64_t q = 0; q < static_cast<int64_t>(n_sz);
                                 ++q) {
                                const size_t qu = static_cast<size_t>(q);
                                uint16_t* hd = work_dis_ptr + qu * k_sz;
                                idx_t* hi = work_ids_ptr + qu * k_sz;
                                if (is_max) {
                                    heap_reorder<CMax<uint16_t, idx_t>>(
                                            k_sz, hd, hi);
                                } else {
                                    heap_reorder<CMin<uint16_t, idx_t>>(
                                            k_sz, hd, hi);
                                }
                                const float one_a = 1.0f / norm2_ptr[2 * qu];
                                const float b = norm2_ptr[2 * qu + 1];
                                float* out_d = distances + qu * k_sz;
                                idx_t* out_i = labels + qu * k_sz;
                                for (size_t j = 0; j < k_sz; ++j) {
                                    out_d[j] =
                                            b + static_cast<float>(hd[j]) * one_a;
                                    out_i[j] = hi[j];
                                }
                            }
                        }
                        add_search_stats(n, nlist_visited, ndis);
                        return;
                    }
                }

#pragma omp parallel num_threads(max_nt) if (use_omp_q) \
        reduction(+ : ndis, nlist_visited)
                {
                    static thread_local AlignedTable<uint8_t> tls_lut;
                    static thread_local std::vector<uint16_t> tls_h_dis;
                    static thread_local std::vector<idx_t> tls_h_ids;
                    tls_lut.keep_capacity = true;
                    tls_lut.resize(dim12);
                    if (tls_h_dis.size() < k_sz) {
                        tls_h_dis.resize(k_sz);
                        tls_h_ids.resize(k_sz);
                    }
                    uint8_t* lut_ptr = tls_lut.get();
                    uint16_t* h_dis = tls_h_dis.data();
                    idx_t* h_ids = tls_h_ids.data();

#pragma omp for schedule(dynamic, 4)
                    for (int64_t q = 0; q < static_cast<int64_t>(n_sz); ++q) {
                        const size_t qu = static_cast<size_t>(q);
                        float norm2[2] = {1.0f, 0.0f};
                        compute_single_query_LUT_uint8(
                                x + qu * d, lut_ptr, norm2);
                        std::fill_n(h_dis, k_sz, neutral_u16);
                        std::fill_n(h_ids, k_sz, idx_t(-1));

                        const idx_t* q_ids = cq.ids + qu * nprobe_sz;
                        for (size_t r = 0; r < nprobe_sz; ++r) {
                            const idx_t lno = q_ids[r];
                            if (lno < 0 || static_cast<size_t>(lno) >= nlist) {
                                continue;
                            }
                            const size_t ls = bil ? bil->ids[lno].size()
                                                  : invlists->list_size(lno);
                            if (ls == 0) {
                                continue;
                            }
                            const uint8_t* c_ptr = bil
                                    ? bil->codes[lno].get()
                                    : invlists->get_codes(lno);
                            const idx_t* i_ptr = bil ? bil->ids[lno].data()
                                                     : invlists->get_ids(lno);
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
                                    bil ? nullptr : invlists,
                                    static_cast<size_t>(lno),
                                    c_ptr,
                                    i_ptr};
                            nlist_visited++;
                            ndis += ls;
                            pq4_scan_single_query_u16_impl<SL>(
                                    ls,
                                    static_cast<int>(M2),
                                    c_ptr,
                                    i_ptr,
                                    lut_ptr,
                                    context.pq2x4_scale,
                                    block_stride,
                                    is_max,
                                    static_cast<int>(k),
                                    h_dis,
                                    h_ids);
                        }

                        if (is_max) {
                            heap_reorder<CMax<uint16_t, idx_t>>(
                                    k_sz, h_dis, h_ids);
                        } else {
                            heap_reorder<CMin<uint16_t, idx_t>>(
                                    k_sz, h_dis, h_ids);
                        }
                        const float one_a = 1.0f / norm2[0];
                        const float b = norm2[1];
                        float* out_d = distances + qu * k_sz;
                        idx_t* out_i = labels + qu * k_sz;
                        for (size_t j = 0; j < k_sz; ++j) {
                            out_d[j] = b + static_cast<float>(h_dis[j]) * one_a;
                            out_i[j] = h_ids[j];
                        }
                    }
                }
            });
            add_search_stats(n, nlist_visited, ndis);
            return;
        }

        AlignedTable<uint8_t> dis_tables;
        AlignedTable<uint16_t> biases;
        std::vector<float> normalizers(2 * n_sz);
        compute_LUT_uint8(
                n_sz, x, cq, dis_tables, biases, normalizers.data(), context);

        // Centroid-clustered lock-free query-sliced parallel list-major path
        // for L3-resident 2D-LUT indexes with high primary-centroid sharing
        // (zero serial CSR, zero qsync spinlocks, private L1D heaps).
        // When queries are uniformly spread across centroids, fall through to
        // global list-major so each inverted list is scanned once with full
        // batch width instead of once per query chunk.
        if (max_nt > 1 && single_LUT && biases.get() == nullptr &&
            n_sz >= static_cast<size_t>(max_nt) * 2 &&
            est_code_bytes <= (32ULL << 20)) {
            if (high_centroid_sharing) {
                std::vector<idx_t> q_ord(n_sz);
                for (size_t b = 0; b <= nlist; ++b) {
                    cnt[b + 1] += cnt[b];
                }
                std::vector<uint32_t> pos(cnt.begin(), cnt.begin() + nlist + 1);
                for (size_t q = 0; q < n_sz; ++q) {
                    const idx_t c0 = cq.ids[q * nprobe_sz];
                    const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
                            ? static_cast<size_t>(c0) + 1
                            : 0;
                    q_ord[pos[b]++] = static_cast<idx_t>(q);
                }
                if (nprobe_sz >= 2) {
                    for (size_t b = 1; b <= nlist; ++b) {
                        const uint32_t s = cnt[b];
                        const uint32_t e = cnt[b + 1];
                        if (e - s > 1) {
                            std::sort(
                                    q_ord.begin() + s,
                                    q_ord.begin() + e,
                                    [&](idx_t a, idx_t c) {
                                        return cq.ids[static_cast<size_t>(a) *
                                                              nprobe_sz +
                                                      1] <
                                                cq.ids[static_cast<size_t>(c) *
                                                               nprobe_sz +
                                                       1];
                                    });
                        }
                    }
                }

                const size_t kChunkQ = std::clamp<size_t>(
                        n_sz / (static_cast<size_t>(max_nt) * 2), 24, 64);
                const size_t n_chunks = (n_sz + kChunkQ - 1) / kChunkQ;
                size_t ndis = 0;
                size_t nlist_visited = 0;

#pragma omp parallel num_threads(max_nt) reduction(+ : ndis, nlist_visited)
                {
                    static thread_local std::vector<uint32_t> l_counts;
                    static thread_local std::vector<uint32_t> l_offsets;
                    static thread_local std::vector<uint32_t> l_write;
                    static thread_local std::vector<uint32_t> active_lids;
                    static thread_local std::vector<int> local_csr;
                    static thread_local std::vector<uint16_t> loc_u16;
                    static thread_local std::vector<idx_t> loc_ids;
                    static thread_local std::vector<uint16_t> local_h_dis;
                    static thread_local std::vector<uint32_t> local_h_pos;
                    static thread_local std::vector<uint32_t> local_n_pushed;
                    static thread_local std::vector<int> q_map;
                    static thread_local std::vector<const uint8_t*> q_luts;
                    static thread_local std::vector<std::pair<uint16_t, idx_t>>
                            resolved_hits;

                    if (l_counts.size() < nlist) {
                        l_counts.assign(nlist, 0);
                        l_offsets.resize(nlist);
                        l_write.resize(nlist);
                    }
                    if (local_h_dis.size() <
                        static_cast<size_t>(max_qbs_batch) * k_sz) {
                        local_h_dis.resize(
                                static_cast<size_t>(max_qbs_batch) * k_sz);
                        local_h_pos.resize(
                                static_cast<size_t>(max_qbs_batch) * k_sz);
                    }
                    if (local_n_pushed.size() <
                        static_cast<size_t>(max_qbs_batch)) {
                        local_n_pushed.resize(
                                static_cast<size_t>(max_qbs_batch));
                        q_map.resize(static_cast<size_t>(max_qbs_batch));
                        q_luts.resize(static_cast<size_t>(max_qbs_batch));
                    }
                    if (resolved_hits.size() < k_sz) {
                        resolved_hits.resize(k_sz);
                    }

#pragma omp for schedule(dynamic, 1)
                    for (int64_t ch = 0; ch < static_cast<int64_t>(n_chunks);
                         ++ch) {
                        const size_t q_beg = static_cast<size_t>(ch) * kChunkQ;
                        const size_t q_end = std::min(n_sz, q_beg + kChunkQ);
                        const size_t nq_c = q_end - q_beg;

                        if (loc_u16.size() < nq_c * k_sz) {
                            loc_u16.resize(nq_c * k_sz);
                            loc_ids.resize(nq_c * k_sz);
                        }
                        std::fill(
                                loc_u16.data(),
                                loc_u16.data() + nq_c * k_sz,
                                neutral_u16);
                        std::fill(
                                loc_ids.data(),
                                loc_ids.data() + nq_c * k_sz,
                                idx_t(-1));

                        active_lids.clear();
                        size_t n_valid = 0;
                        for (size_t u = 0; u < nq_c; ++u) {
                            const size_t qno =
                                    static_cast<size_t>(q_ord[q_beg + u]);
                            const idx_t* q_ids = cq.ids + qno * nprobe_sz;
                            for (size_t r = 0; r < nprobe_sz; ++r) {
                                const idx_t lno = q_ids[r];
                                if (lno >= 0 &&
                                    static_cast<size_t>(lno) < nlist) {
                                    const uint32_t lu =
                                            static_cast<uint32_t>(lno);
                                    if (l_counts[lu] == 0) {
                                        active_lids.push_back(lu);
                                    }
                                    l_counts[lu]++;
                                    n_valid++;
                                }
                            }
                        }

                        uint32_t cur_off = 0;
                        for (uint32_t lu : active_lids) {
                            l_offsets[lu] = cur_off;
                            l_write[lu] = cur_off;
                            cur_off += l_counts[lu];
                        }

                        if (local_csr.size() < n_valid) {
                            local_csr.resize(n_valid);
                        }
                        for (size_t u = 0; u < nq_c; ++u) {
                            const size_t qno =
                                    static_cast<size_t>(q_ord[q_beg + u]);
                            const idx_t* q_ids = cq.ids + qno * nprobe_sz;
                            for (size_t r = 0; r < nprobe_sz; ++r) {
                                const idx_t lno = q_ids[r];
                                if (lno >= 0 &&
                                    static_cast<size_t>(lno) < nlist) {
                                    local_csr[l_write[static_cast<size_t>(
                                            lno)]++] = static_cast<int>(u);
                                }
                            }
                        }

                        std::sort(
                                active_lids.begin(),
                                active_lids.end(),
                                [&](uint32_t a, uint32_t b) {
                                    return l_counts[a] > l_counts[b];
                                });

                        for (uint32_t lu : active_lids) {
                            const size_t ls = invlists->list_size(lu);
                            const uint32_t s = l_offsets[lu];
                            const uint32_t cnt_l = l_counts[lu];
                            l_counts[lu] = 0;
                            if (ls == 0) {
                                continue;
                            }
                            const uint32_t e = s + cnt_l;
                            InvertedLists::ScopedCodes codes(invlists, lu);
                            InvertedLists::ScopedIds ids(invlists, lu);
                            const uint8_t* codes_ptr = codes.get();
                            const idx_t* ids_ptr = ids.get();

                            nlist_visited++;
                            ndis += static_cast<size_t>(cnt_l) * ls;

                            for (uint32_t p0 = s; p0 < e;
                                 p0 += static_cast<uint32_t>(max_qbs_batch)) {
                                const uint32_t p1 = std::min(
                                        e,
                                        p0 +
                                                static_cast<uint32_t>(
                                                        max_qbs_batch));
                                const int nc = static_cast<int>(p1 - p0);
                                for (int lq = 0; lq < nc; ++lq) {
                                    const int lu_q = local_csr[p0 + lq];
                                    const size_t qno = static_cast<size_t>(
                                            q_ord[q_beg + lu_q]);
                                    q_map[lq] = lu_q;
                                    q_luts[lq] = dis_tables.get() + qno * dim12;
                                    local_h_dis[lq * k_sz] =
                                            loc_u16[static_cast<size_t>(lu_q) *
                                                    k_sz];
                                    local_n_pushed[lq] = 0;
                                }

                                pq4_scan_list_major_u16_ptrs(
                                        nc,
                                        ls,
                                        static_cast<int>(M2),
                                        codes_ptr,
                                        q_luts.data(),
                                        context.pq2x4_scale,
                                        block_stride,
                                        is_max,
                                        nullptr,
                                        static_cast<int>(k),
                                        local_h_dis.data(),
                                        local_h_pos.data(),
                                        local_n_pushed.data());

                                for (int lq = 0; lq < nc; ++lq) {
                                    if (local_n_pushed[lq] == 0) {
                                        continue;
                                    }
                                    const uint16_t* hd =
                                            local_h_dis.data() + lq * k_sz;
                                    const uint32_t* hp =
                                            local_h_pos.data() + lq * k_sz;
                                    size_t nreal = 0;
                                    for (size_t j = 0; j < k_sz; ++j) {
                                        if (hp[j] !=
                                            std::numeric_limits<
                                                    uint32_t>::max()) {
                                            resolved_hits[nreal++] = {
                                                    hd[j], ids_ptr[hp[j]]};
                                        }
                                    }
                                    if (nreal == 0) {
                                        continue;
                                    }
                                    const size_t lu_q =
                                            static_cast<size_t>(q_map[lq]);
                                    uint16_t* g_dis =
                                            loc_u16.data() + lu_q * k_sz;
                                    idx_t* g_ids = loc_ids.data() + lu_q * k_sz;
                                    if (is_max) {
                                        using C = CMax<uint16_t, idx_t>;
                                        for (size_t j = 0; j < nreal; ++j) {
                                            if (C::cmp(g_dis[0],
                                                       resolved_hits[j].first)) {
                                                heap_replace_top<C>(
                                                        k_sz,
                                                        g_dis,
                                                        g_ids,
                                                        resolved_hits[j].first,
                                                        resolved_hits[j]
                                                                .second);
                                            }
                                        }
                                    } else {
                                        using C = CMin<uint16_t, idx_t>;
                                        for (size_t j = 0; j < nreal; ++j) {
                                            if (C::cmp(g_dis[0],
                                                       resolved_hits[j].first)) {
                                                heap_replace_top<C>(
                                                        k_sz,
                                                        g_dis,
                                                        g_ids,
                                                        resolved_hits[j].first,
                                                        resolved_hits[j]
                                                                .second);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        for (size_t u = 0; u < nq_c; ++u) {
                            const size_t qno =
                                    static_cast<size_t>(q_ord[q_beg + u]);
                            uint16_t* g_dis = loc_u16.data() + u * k_sz;
                            idx_t* g_ids = loc_ids.data() + u * k_sz;
                            if (is_max) {
                                heap_reorder<CMax<uint16_t, idx_t>>(
                                        k_sz, g_dis, g_ids);
                            } else {
                                heap_reorder<CMin<uint16_t, idx_t>>(
                                        k_sz, g_dis, g_ids);
                            }
                            const float one_a = 1.0f / normalizers[2 * qno];
                            const float b = normalizers[2 * qno + 1];
                            float* out_d = distances + qno * k_sz;
                            idx_t* out_i = labels + qno * k_sz;
                            for (size_t j = 0; j < k_sz; ++j) {
                                out_d[j] = b +
                                        static_cast<float>(g_dis[j]) * one_a;
                                out_i[j] = g_ids[j];
                            }
                        }
                    }
                }
                add_search_stats(n, nlist_visited, ndis);
                return;
            }
        }

        // Counting-sort (list_no -> (qno, rank)) into CSR in O(n*nprobe + nlist)
        std::vector<uint32_t> list_counts(nlist, 0);
        size_t total_valid = 0;
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t* q_ids = cq.ids + q * nprobe_sz;
            for (size_t r = 0; r < nprobe_sz; ++r) {
                const idx_t lno = q_ids[r];
                if (lno >= 0 && static_cast<size_t>(lno) < nlist) {
                    list_counts[static_cast<size_t>(lno)]++;
                    total_valid++;
                }
            }
        }
        std::vector<uint32_t> list_offsets(nlist + 1, 0);
        for (size_t l = 0; l < nlist; ++l) {
            list_offsets[l + 1] = list_offsets[l] + list_counts[l];
        }
        struct ListQueryEntry {
            int qno;
            int rank;
        };
        std::vector<ListQueryEntry> csr_entries(total_valid);
        std::vector<uint32_t> write_pos = list_offsets;
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t* q_ids = cq.ids + q * nprobe_sz;
            for (size_t r = 0; r < nprobe_sz; ++r) {
                const idx_t lno = q_ids[r];
                if (lno >= 0 && static_cast<size_t>(lno) < nlist) {
                    csr_entries[write_pos[static_cast<size_t>(lno)]++] = {
                            static_cast<int>(q), static_cast<int>(r)};
                }
            }
        }

        // Build active list schedule (LPT-sorted by work = q_cnt * list_size
        // when multi-threaded; single-threaded keeps unsplit sequential list
        // order for hardware prefetcher locality and zero redundant reads).
        struct ActiveList {
            size_t list_no;
            size_t list_size;
            uint32_t start;
            uint32_t end;
            uint64_t work;
        };
        const bool can_omp = (omp_get_max_threads() > 1);
        std::vector<ActiveList> active_lists;
        active_lists.reserve(nlist);
        constexpr uint32_t kMaxQueriesPerTask = 24;
        for (size_t l = 0; l < nlist; ++l) {
            const uint32_t s = list_offsets[l];
            const uint32_t e = list_offsets[l + 1];
            if (s < e) {
                const size_t ls = invlists->list_size(l);
                if (ls > 0) {
                    if (can_omp) {
                        for (uint32_t p = s; p < e; p += kMaxQueriesPerTask) {
                            const uint32_t pe =
                                    std::min(e, p + kMaxQueriesPerTask);
                            active_lists.push_back(
                                    {l,
                                     ls,
                                     p,
                                     pe,
                                     static_cast<uint64_t>(pe - p) * ls});
                        }
                    } else {
                        active_lists.push_back({l, ls, s, e, 0});
                    }
                }
            }
        }
        const bool use_omp = can_omp && (active_lists.size() > 1);
        if (use_omp) {
            std::sort(
                    active_lists.begin(),
                    active_lists.end(),
                    [](const ActiveList& a, const ActiveList& b) {
                        return a.work > b.work;
                    });
        }

        std::vector<uint16_t> global_u16(n_sz * k_sz, neutral_u16);
        std::fill(labels, labels + n_sz * k_sz, idx_t(-1));

        struct alignas(64) QuerySync {
            std::atomic<uint8_t> lock{0};
            std::atomic<uint16_t> thr{0};
        };
        std::vector<QuerySync> qsync(use_omp ? n_sz : 0);
        if (use_omp) {
            for (size_t q = 0; q < n_sz; ++q) {
                qsync[q].thr.store(neutral_u16, std::memory_order_relaxed);
            }
        }

        const bool has_biases = (biases.get() != nullptr);
        size_t ndis = 0;
        size_t nlist_visited = 0;

#pragma omp parallel if (use_omp) reduction(+ : ndis, nlist_visited)
        {
            std::vector<uint16_t> local_h_dis(
                    static_cast<size_t>(max_qbs_batch) * k_sz);
            std::vector<uint32_t> local_h_pos(
                    static_cast<size_t>(max_qbs_batch) * k_sz);
            std::vector<uint32_t> local_n_pushed(max_qbs_batch);
            std::vector<int> q_map(max_qbs_batch);
            std::vector<const uint8_t*> q_luts(max_qbs_batch);
            std::vector<uint16_t> tmp_bias(has_biases ? max_qbs_batch : 0);
            std::vector<std::pair<uint16_t, idx_t>> resolved_hits(k_sz);

#pragma omp for schedule(dynamic, 1)
            for (int64_t ai = 0;
                 ai < static_cast<int64_t>(active_lists.size());
                 ++ai) {
                const ActiveList& al = active_lists[static_cast<size_t>(ai)];
                const size_t ls = al.list_size;
                InvertedLists::ScopedCodes codes(invlists, al.list_no);
                InvertedLists::ScopedIds ids(invlists, al.list_no);
                const uint8_t* codes_ptr = codes.get();
                const idx_t* ids_ptr = ids.get();

                nlist_visited++;
                ndis += static_cast<size_t>(al.end - al.start) * ls;

                for (uint32_t p0 = al.start; p0 < al.end;
                     p0 += static_cast<uint32_t>(max_qbs_batch)) {
                    const uint32_t p1 = std::min(
                            al.end, p0 + static_cast<uint32_t>(max_qbs_batch));
                    const int nc = static_cast<int>(p1 - p0);

                    for (int lq = 0; lq < nc; ++lq) {
                        const ListQueryEntry& e = csr_entries[p0 + lq];
                        q_map[lq] = e.qno;
                        const size_t ij =
                                static_cast<size_t>(e.qno) * nprobe_sz +
                                static_cast<size_t>(e.rank);
                        const size_t lut_idx =
                                single_LUT ? static_cast<size_t>(e.qno) : ij;
                        q_luts[lq] = dis_tables.get() + lut_idx * dim12;
                        if (has_biases) {
                            tmp_bias[lq] = biases[ij];
                        }
                        const uint16_t thr = use_omp
                                ? qsync[e.qno].thr.load(
                                          std::memory_order_relaxed)
                                : global_u16[e.qno * k_sz];
                        uint16_t* hd = local_h_dis.data() + lq * k_sz;
                        hd[0] = thr;
                        local_n_pushed[lq] = 0;
                    }

                    pq4_scan_list_major_u16_ptrs(
                            nc,
                            ls,
                            static_cast<int>(M2),
                            codes_ptr,
                            q_luts.data(),
                            context.pq2x4_scale,
                            block_stride,
                            is_max,
                            has_biases ? tmp_bias.data() : nullptr,
                            static_cast<int>(k),
                            local_h_dis.data(),
                            local_h_pos.data(),
                            local_n_pushed.data());

                    for (int lq = 0; lq < nc; ++lq) {
                        if (local_n_pushed[lq] == 0) {
                            continue;
                        }
                        const uint16_t* hd = local_h_dis.data() + lq * k_sz;
                        const uint32_t* hp = local_h_pos.data() + lq * k_sz;
                        size_t nreal = 0;
                        for (size_t j = 0; j < k_sz; ++j) {
                            if (hp[j] != std::numeric_limits<uint32_t>::max()) {
                                resolved_hits[nreal++] = {hd[j], ids_ptr[hp[j]]};
                            }
                        }
                        if (nreal == 0) {
                            continue;
                        }
                        const int qno = q_map[lq];
                        uint16_t* g_dis = global_u16.data() + qno * k_sz;
                        idx_t* g_ids = labels + qno * k_sz;
                        if (use_omp) {
                            auto& lk = qsync[qno].lock;
                            while (lk.exchange(1, std::memory_order_acquire) !=
                                   0) {
                                while (lk.load(std::memory_order_relaxed) != 0) {
#if defined(__x86_64__) || defined(_M_X64)
                                    __builtin_ia32_pause();
#endif
                                }
                            }
                        }
                        if (is_max) {
                            using C = CMax<uint16_t, idx_t>;
                            for (size_t j = 0; j < nreal; ++j) {
                                if (C::cmp(g_dis[0], resolved_hits[j].first)) {
                                    heap_replace_top<C>(
                                            k_sz,
                                            g_dis,
                                            g_ids,
                                            resolved_hits[j].first,
                                            resolved_hits[j].second);
                                }
                            }
                        } else {
                            using C = CMin<uint16_t, idx_t>;
                            for (size_t j = 0; j < nreal; ++j) {
                                if (C::cmp(g_dis[0], resolved_hits[j].first)) {
                                    heap_replace_top<C>(
                                            k_sz,
                                            g_dis,
                                            g_ids,
                                            resolved_hits[j].first,
                                            resolved_hits[j].second);
                                }
                            }
                        }
                        if (use_omp) {
                            qsync[qno].thr.store(
                                    g_dis[0], std::memory_order_relaxed);
                            qsync[qno].lock.store(0, std::memory_order_release);
                        }
                    }
                }
            }

#pragma omp for schedule(static)
            for (int64_t q = 0; q < n; ++q) {
                uint16_t* g_dis = global_u16.data() + q * k_sz;
                idx_t* g_ids = labels + q * k_sz;
                if (is_max) {
                    heap_reorder<CMax<uint16_t, idx_t>>(k_sz, g_dis, g_ids);
                } else {
                    heap_reorder<CMin<uint16_t, idx_t>>(k_sz, g_dis, g_ids);
                }
                const float one_a = 1.0f / normalizers[2 * q];
                const float b = normalizers[2 * q + 1];
                float* out_d = distances + q * k_sz;
                for (size_t j = 0; j < k_sz; ++j) {
                    out_d[j] = b + static_cast<float>(g_dis[j]) * one_a;
                }
            }
        }
        add_search_stats(n, nlist_visited, ndis);
        return;
    }

    if (!cq.done() && !multiple_threads) {
        // we do the coarse quantization here execpt when search is
        // sliced over threads (then it is more efficient to have each thread do
        // its own coarse quantization)
        cq.quantize(quantizer, n, x, quantizer_params);
        invlists->prefetch_lists(cq.ids, static_cast<int>(n * cq.nprobe));
    }

    if (impl == 1) {
        if (is_max) {
            search_implem_1<CMax<float, int64_t>>(
                    n, x, k, distances, labels, cq, context, params);
        } else {
            search_implem_1<CMin<float, int64_t>>(
                    n, x, k, distances, labels, cq, context, params);
        }
    } else if (impl == 2) {
        if (is_max) {
            search_implem_2<CMax<uint16_t, int64_t>>(
                    n, x, k, distances, labels, cq, context, params);
        } else {
            search_implem_2<CMin<uint16_t, int64_t>>(
                    n, x, k, distances, labels, cq, context, params);
        }
    } else if (impl >= 10 && impl <= 15) {
        size_t ndis = 0, nlist_visited = 0;

        if (!multiple_threads) {
            if (impl == 14 || impl == 15) {
                search_implem_14(
                        n, x, k, distances, labels, cq, impl, context, params);
            } else {
                auto scanner = make_knn_scanner(
                        is_max, n, k, distances, labels, sel, impl, context);
                auto* handler = scanner->handler();
                if (impl == 12 || impl == 13) {
                    search_implem_12(
                            n,
                            x,
                            *handler,
                            cq,
                            &ndis,
                            &nlist_visited,
                            context,
                            params,
                            *scanner);
                } else {
                    search_implem_10(
                            n,
                            x,
                            k,
                            *handler,
                            cq,
                            &ndis,
                            &nlist_visited,
                            context,
                            params,
                            *scanner);
                }
            }
        } else {
            // For small Flat L2 coarse quantizers, run coarse quantization
            // once across all queries (packed single-team micro-GEMM, 1x
            // y_norms) instead of repeating it per thread slice.
            if (!cq.done() && n >= 16 &&
                quantizer->metric_type == METRIC_L2 &&
                quantizer->ntotal >= 256 && quantizer->ntotal <= 4096 &&
                d >= 32 &&
                dynamic_cast<const IndexFlat*>(quantizer) != nullptr) {
                cq.quantize(quantizer, n, x, quantizer_params);
            }

            // explicitly slice over threads
            int nslice = compute_search_nslice(this, n, cq.nprobe);
            if (impl == 14 || impl == 15) {
                // this might require slicing if there are too
                // many queries (for now we keep this simple)
                search_implem_14(
                        n, x, k, distances, labels, cq, impl, context, params);
            } else {
                const size_t max_slice_n = (n + nslice - 1) / nslice;
                const size_t lut_per_query =
                        ksub * M2 * (lookup_table_is_3d() ? cur_nprobe : 1);
#pragma omp parallel reduction(+ : ndis, nlist_visited)
                {
                    static thread_local AlignedTable<uint8_t> tls_dis_tables;
                    tls_dis_tables.keep_capacity = true;
                    tls_dis_tables.resize(max_slice_n * lut_per_query);
#pragma omp for
                    for (int slice = 0; slice < nslice; slice++) {
                        AlignedTable<uint8_t>* dis_tables_buf = &tls_dis_tables;
                        idx_t i0 = n * slice / nslice;
                        idx_t i1 = n * (slice + 1) / nslice;
                        float* dis_i = distances + i0 * k;
                        idx_t* lab_i = labels + i0 * k;
                        CoarseQuantizedSlice cq_i(cq, i0, i1);
                        if (!cq_i.done()) {
                            cq_i.quantize_slice(
                                    quantizer, x, quantizer_params);
                        }

                        // Create per-thread context with adjusted
                        // query_factors pointer
                        FastScanDistancePostProcessing thread_context = context;
                        if (thread_context.query_factors != nullptr) {
                            thread_context.query_factors += i0 * cur_nprobe;
                        }
                        if (thread_context.rotated_q != nullptr) {
                            thread_context.rotated_q += i0 * cur_nprobe * d;
                        }

                        auto scanner = make_knn_scanner(
                                is_max,
                                i1 - i0,
                                k,
                                dis_i,
                                lab_i,
                                sel,
                                impl,
                                thread_context);
                        auto* handler = scanner->handler();
                        if (impl == 12 || impl == 13) {
                            search_implem_12(
                                    i1 - i0,
                                    x + i0 * d,
                                    *handler,
                                    cq_i,
                                    &ndis,
                                    &nlist_visited,
                                    thread_context,
                                    params,
                                    *scanner,
                                    dis_tables_buf);
                        } else {
                            search_implem_10(
                                    i1 - i0,
                                    x + i0 * d,
                                    k,
                                    *handler,
                                    cq_i,
                                    &ndis,
                                    &nlist_visited,
                                    thread_context,
                                    params,
                                    *scanner,
                                    dis_tables_buf);
                        }
                    }
                }
            }
        }
        add_search_stats(n, nlist_visited, ndis);
    } else {
        FAISS_THROW_FMT("implem %d does not exist", implem);
    }
}

void IndexIVFFastScan::range_search_dispatch_implem(
        idx_t n,
        const float* x,
        float radius,
        RangeSearchResult& rres,
        const CoarseQuantized& cq_in,
        const FastScanDistancePostProcessing& context,
        const IVFSearchParameters* params) const {
    // const idx_t nprobe = params ? params->nprobe : this->nprobe;
    const IDSelector* sel = (params) ? params->sel : nullptr;
    const SearchParameters* quantizer_params =
            params ? params->quantizer_params : nullptr;

    bool is_max = !is_similarity_metric(metric_type);

    if (n == 0) {
        return;
    }
    // FastScan range early-stop budget: enabled only for ordered per-query
    // scanning below.
    const bool use_empty_result_early_exit =
            params && params->max_empty_result_buckets != 0;
    const int pmode = this->parallel_mode & ~PARALLEL_MODE_NO_HEAP_INIT;
    FAISS_THROW_IF_NOT_MSG(
            !use_empty_result_early_exit || pmode == 0,
            "max_empty_result_buckets supported only for parallel_mode = 0");

    // actual implementation used
    int impl = implem;

    if (impl == 0) {
        if (use_empty_result_early_exit) {
            // Empty-bucket early stop needs per-query probe order.
            impl = 10;
        } else if (bbs == 32) {
            impl = 12;
        } else {
            impl = 10;
        }
    }

    CoarseQuantizedWithBuffer cq(cq_in);

    bool multiple_threads =
            n > 1 && impl >= 10 && impl <= 13 && omp_get_max_threads() > 1;
    if (impl >= 100) {
        multiple_threads = false;
        impl -= 100;
    }

    FAISS_THROW_IF_NOT_MSG(
            !use_empty_result_early_exit || impl == 10,
            "max_empty_result_buckets is only supported by "
            "IndexIVFFastScan range-search implem 10");

    if (!multiple_threads && !cq.done()) {
        cq.quantize(quantizer, n, x, quantizer_params);
        invlists->prefetch_lists(cq.ids, static_cast<int>(n * cq.nprobe));
    }

    size_t ndis = 0, nlist_visited = 0;

    if (!multiple_threads) { // single thread
        auto scanner = make_range_scanner(is_max, rres, radius, 0, sel);
        auto* handler = scanner->handler();
        if (impl == 12) {
            search_implem_12(
                    n,
                    x,
                    *handler,
                    cq,
                    &ndis,
                    &nlist_visited,
                    context,
                    nullptr,
                    *scanner);
        } else if (impl == 10) {
            search_implem_10(
                    n,
                    x,
                    /*k=*/0, // range search has no k
                    *handler,
                    cq,
                    &ndis,
                    &nlist_visited,
                    context,
                    params,
                    *scanner);
        } else {
            FAISS_THROW_FMT("Range search implem %d not implemented", impl);
        }
    } else {
        // explicitly slice over threads
        int nslice = compute_search_nslice(this, n, cq.nprobe);
#pragma omp parallel
        {
            RangeSearchPartialResult pres(&rres);

#pragma omp for reduction(+ : ndis, nlist_visited)
            for (int slice = 0; slice < nslice; slice++) {
                idx_t i0 = n * slice / nslice;
                idx_t i1 = n * (slice + 1) / nslice;
                CoarseQuantizedSlice cq_i(cq, i0, i1);
                if (!cq_i.done()) {
                    cq_i.quantize_slice(quantizer, x, quantizer_params);
                }
                auto scanner = make_partial_range_scanner(
                        is_max, pres, radius, 0, i0, i1, sel);
                auto* handler = scanner->handler();

                if (impl == 12 || impl == 13) {
                    search_implem_12(
                            i1 - i0,
                            x + i0 * d,
                            *handler,
                            cq_i,
                            &ndis,
                            &nlist_visited,
                            context,
                            nullptr,
                            *scanner);
                } else {
                    search_implem_10(
                            i1 - i0,
                            x + i0 * d,
                            /*k=*/0,
                            *handler,
                            cq_i,
                            &ndis,
                            &nlist_visited,
                            context,
                            params,
                            *scanner);
                }
            }
            pres.finalize();
        }
    }

    add_search_stats(n, nlist_visited, ndis);
}

template <class C>
void IndexIVFFastScan::search_implem_1(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq,
        const FastScanDistancePostProcessing& context,
        const IVFSearchParameters* /* params */) const {
    FAISS_THROW_IF_NOT(orig_invlists);

    size_t dim12 = ksub * M;
    AlignedTable<float> dis_tables;
    AlignedTable<float> biases;

    FastScanDistancePostProcessing empty_context;
    compute_LUT(n, x, cq, dis_tables, biases, empty_context);

    bool single_LUT = !lookup_table_is_3d();

    size_t ndis = 0, nlist_visited = 0;
    size_t cur_nprobe = cq.nprobe;
#pragma omp parallel for reduction(+ : ndis, nlist_visited)
    for (idx_t i = 0; i < n; i++) {
        int64_t* heap_ids = labels + i * k;
        float* heap_dis = distances + i * k;
        heap_heapify<C>(k, heap_dis, heap_ids);
        float* LUT = nullptr;

        if (single_LUT) {
            LUT = dis_tables.get() + i * dim12;
        }
        for (size_t j = 0; j < cur_nprobe; j++) {
            if (!single_LUT) {
                LUT = dis_tables.get() + (i * cur_nprobe + j) * dim12;
            }
            idx_t list_no = cq.ids[i * cur_nprobe + j];
            if (list_no < 0) {
                continue;
            }
            size_t ls = orig_invlists->list_size(list_no);
            if (ls == 0) {
                continue;
            }
            InvertedLists::ScopedCodes codes(orig_invlists, list_no);
            InvertedLists::ScopedIds ids(orig_invlists, list_no);

            float bias = biases.get() ? biases[i * cur_nprobe + j] : 0;

            estimators_from_tables_generic<C>(
                    *this,
                    codes.get(),
                    ls,
                    LUT,
                    ids.get(),
                    bias,
                    k,
                    heap_dis,
                    heap_ids,
                    context);
            nlist_visited++;
            ndis += ls;
        }
        heap_reorder<C>(k, heap_dis, heap_ids);
    }
    add_search_stats(n, nlist_visited, ndis);
}

template <class C>
void IndexIVFFastScan::search_implem_2(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq,
        const FastScanDistancePostProcessing& context,
        const IVFSearchParameters* /* params */) const {
    FAISS_THROW_IF_NOT(orig_invlists);

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> dis_tables;
    AlignedTable<uint16_t> biases;
    std::unique_ptr<float[]> normalizers(new float[2 * n]);

    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get(), context);

    bool single_LUT = !lookup_table_is_3d();

    size_t ndis = 0, nlist_visited = 0;
    size_t cur_nprobe = cq.nprobe;

#pragma omp parallel for reduction(+ : ndis, nlist_visited)
    for (idx_t i = 0; i < n; i++) {
        std::vector<uint16_t> tmp_dis(k);
        int64_t* heap_ids = labels + i * k;
        uint16_t* heap_dis = tmp_dis.data();
        heap_heapify<C>(k, heap_dis, heap_ids);
        const uint8_t* LUT = nullptr;

        if (single_LUT) {
            LUT = dis_tables.get() + i * dim12;
        }
        for (size_t j = 0; j < cur_nprobe; j++) {
            if (!single_LUT) {
                LUT = dis_tables.get() + (i * cur_nprobe + j) * dim12;
            }
            idx_t list_no = cq.ids[i * cur_nprobe + j];
            if (list_no < 0) {
                continue;
            }
            size_t ls = orig_invlists->list_size(list_no);
            if (ls == 0) {
                continue;
            }
            InvertedLists::ScopedCodes codes(orig_invlists, list_no);
            InvertedLists::ScopedIds ids(orig_invlists, list_no);

            uint16_t bias = biases.get() ? biases[i * cur_nprobe + j] : 0;

            estimators_from_tables_generic<C>(
                    *this,
                    codes.get(),
                    ls,
                    LUT,
                    ids.get(),
                    bias,
                    k,
                    heap_dis,
                    heap_ids,
                    context);

            nlist_visited++;
            ndis += ls;
        }
        heap_reorder<C>(k, heap_dis, heap_ids);
        // convert distances to float
        {
            float one_a = 1 / normalizers[2 * i], b = normalizers[2 * i + 1];
            if (skip & 16) {
                one_a = 1;
                b = 0;
            }
            float* heap_dis_float = distances + i * k;
            for (int j = 0; j < k; j++) {
                heap_dis_float[j] = b + heap_dis[j] * one_a;
            }
        }
    }
    add_search_stats(n, nlist_visited, ndis);
}

void IndexIVFFastScan::search_implem_10(
        idx_t n,
        const float* x,
        idx_t k,
        SIMDResultHandlerToFloat& handler,
        const CoarseQuantized& cq,
        size_t* ndis_out,
        size_t* nlist_out,
        const FastScanDistancePostProcessing& context,
        const IVFSearchParameters* params,
        FastScanCodeScanner& scanner,
        AlignedTable<uint8_t>* dis_tables_buf) const {
    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> local_dis_tables;
    AlignedTable<uint8_t>& dis_tables =
            dis_tables_buf ? *dis_tables_buf : local_dis_tables;
    AlignedTable<uint16_t> biases;
    std::unique_ptr<float[]> normalizers(new float[2 * n]);

    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get(), context);

    bool single_LUT = !lookup_table_is_3d();

    size_t ndis = 0, nlist_visited = 0;
    int qmap1[1];
    handler.q_map = qmap1;
    handler.begin(skip & 16 ? nullptr : normalizers.get());
    size_t cur_nprobe = cq.nprobe;

    // Per-query early-stop options from SearchParametersIVF.
    const size_t param_max_codes = params ? params->max_codes : 0;
    const size_t param_max_lists_num = params ? params->max_lists_num : 0;
    const bool ensure_topk_full = params ? params->ensure_topk_full : false;
    const size_t cur_max_codes = (param_max_codes == 0)
            ? std::numeric_limits<size_t>::max()
            : param_max_codes;
    const size_t cur_max_lists_num =
            (param_max_lists_num == 0) ? cur_nprobe : param_max_lists_num;
    // Effective budgets are the values tested in the probe loop below.
    // ensure_topk_full raises small budgets to reduce empty result slots.
    const size_t effective_max_codes = ensure_topk_full
            ? std::max(cur_max_codes, (size_t)k)
            : cur_max_codes;
    const size_t effective_max_lists_num = ensure_topk_full
            ? std::max(cur_max_lists_num, (size_t)k)
            : cur_max_lists_num;
    const bool is_range_search = k == 0;
    const size_t max_empty_result_buckets =
            (is_range_search && params) ? params->max_empty_result_buckets : 0;

    // Allocate probe_map once and reuse it
    std::vector<int> probe_map;
    probe_map.reserve(1);
    const size_t block_stride = get_block_stride();

    for (idx_t i = 0; i < n; i++) {
        const uint8_t* LUT = nullptr;
        qmap1[0] = static_cast<int>(i);

        if (single_LUT) {
            LUT = dis_tables.get() + i * dim12;
        }
        // Per-query counters. For k-NN, the handler count excludes rows
        // filtered by IDSelector.
        const size_t scan0 = handler.count_scanned_rows();
        size_t nscan_q = 0;
        size_t nlists_visited_q = 0;
        size_t nempty_result_buckets = 0;
        for (size_t j = 0; j < cur_nprobe; j++) {
            if (!is_range_search) {
                nscan_q = handler.count_scanned_rows() - scan0;
            }
            // Early-stop check: apply k-NN max_codes/max_lists_num before
            // starting the next list. nscan_q excludes IDSelector-filtered
            // rows.
            if (nscan_q >= effective_max_codes ||
                nlists_visited_q >= effective_max_lists_num) {
                break;
            }
            const size_t prev_in_range_num = handler.in_range_num;
            size_t ij = i * cur_nprobe + j;
            if (!single_LUT) {
                LUT = dis_tables.get() + ij * dim12;
            }
            if (biases.get()) {
                handler.dbias = biases.get() + ij;
            }

            idx_t list_no = cq.ids[ij];
            if (list_no < 0) {
                // Early-stop check: invalid probes count as empty range
                // buckets.
                if (max_empty_result_buckets > 0 &&
                    ++nempty_result_buckets >= max_empty_result_buckets) {
                    break;
                }
                continue;
            }
            size_t ls = invlists->list_size(list_no);
            if (ls == 0) {
                // Early-stop check: empty inverted lists count as empty range
                // buckets.
                if (max_empty_result_buckets > 0 &&
                    ++nempty_result_buckets >= max_empty_result_buckets) {
                    break;
                }
                continue;
            }

            InvertedLists::ScopedCodes codes(invlists, list_no);
            InvertedLists::ScopedIds ids(invlists, list_no);

            handler.ntotal = ls;
            handler.id_map = ids.get();

            // Set context information for handlers that need additional data
            probe_map.resize(1);
            probe_map[0] = static_cast<int>(j);
            handler.set_list_context(list_no, probe_map);

            scanner.accumulate_loop(
                    1,
                    roundup(ls, bbs),
                    bbs,
                    M2,
                    codes.get(),
                    LUT,
                    context.pq2x4_scale,
                    block_stride);

            ndis += ls;
            nlist_visited++;
            if (is_range_search) {
                nscan_q += ls;
            }
            nlists_visited_q++;

            if (max_empty_result_buckets > 0) {
                // Early-stop check: apply the range-search empty-bucket
                // budget after each visited list; any hit resets the counter.
                if (handler.in_range_num == prev_in_range_num) {
                    nempty_result_buckets++;
                    if (nempty_result_buckets >= max_empty_result_buckets) {
                        break;
                    }
                } else {
                    nempty_result_buckets = 0;
                }
            }
        }
    }

    handler.end();
    *ndis_out = ndis;
    *nlist_out = nlist_visited;
}

void IndexIVFFastScan::search_implem_12(
        idx_t n,
        const float* x,
        SIMDResultHandlerToFloat& handler,
        const CoarseQuantized& cq,
        size_t* ndis_out,
        size_t* nlist_out,
        const FastScanDistancePostProcessing& context,
        const IVFSearchParameters* /* params */,
        FastScanCodeScanner& scanner,
        AlignedTable<uint8_t>* dis_tables_buf) const {
    if (n == 0) { // does not work well with reservoir
        return;
    }
    FAISS_THROW_IF_NOT(bbs == 32);

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> local_dis_tables;
    AlignedTable<uint8_t>& dis_tables =
            dis_tables_buf ? *dis_tables_buf : local_dis_tables;
    AlignedTable<uint16_t> biases;
    std::unique_ptr<float[]> normalizers(new float[2 * n]);

    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get(), context);

    handler.begin(skip & 16 ? nullptr : normalizers.get());

    struct QC {
        int qno;     // sequence number of the query
        int list_no; // list to visit
        int rank;    // this is the rank'th result of the coarse quantizer
    };
    bool single_LUT = !lookup_table_is_3d();
    size_t cur_nprobe = cq.nprobe;

    std::vector<QC> qcs;
    qcs.reserve(n * cur_nprobe);
    {
        size_t ij = 0;
        for (idx_t i = 0; i < n; i++) {
            for (size_t j = 0; j < cur_nprobe; j++) {
                if (cq.ids[ij] >= 0) {
                    qcs.push_back(QC{int(i), int(cq.ids[ij]), int(j)});
                }
                ij++;
            }
        }
        std::sort(qcs.begin(), qcs.end(), [](const QC& a, const QC& b) {
            return a.list_no < b.list_no;
        });
    }

    // prepare the result handlers

    int actual_qbs2 = static_cast<int>(this->qbs2 ? this->qbs2 : 11);

    std::vector<uint16_t> tmp_bias;
    if (biases.get()) {
        tmp_bias.resize(actual_qbs2);
        handler.dbias = tmp_bias.data();
    }

    size_t ndis = 0, nlist_visited = 0;

    // Allocate vectors once and reuse them
    std::vector<int> probe_map;
    probe_map.reserve(actual_qbs2);
    std::vector<int> q_map(actual_qbs2), lut_entries(actual_qbs2);
    AlignedTable<uint8_t> LUT(actual_qbs2 * dim12);
    const size_t block_stride = get_block_stride();

    size_t i0 = 0;
    uint64_t t_copy_pack = 0, t_scan = 0;
    while (i0 < qcs.size()) {
        // find all queries that access this inverted list
        int list_no = qcs[i0].list_no;
        size_t i1 = i0 + 1;

        while (i1 < qcs.size() && i1 < i0 + actual_qbs2) {
            if (qcs[i1].list_no != list_no) {
                break;
            }
            i1++;
        }

        size_t list_size = invlists->list_size(list_no);

        if (list_size == 0) {
            i0 = i1;
            continue;
        }
        nlist_visited++;

        // re-organize LUTs and biases into the right order
        int nc = static_cast<int>(i1 - i0);

        int qbs_for_list = pq4_preferred_qbs(nc);

        for (size_t i = i0; i < i1; i++) {
            const QC& qc = qcs[i];
            q_map[i - i0] = qc.qno;
            int ij = static_cast<int>(qc.qno * cur_nprobe + qc.rank);
            lut_entries[i - i0] = single_LUT ? qc.qno : ij;
            if (biases.get()) {
                tmp_bias[i - i0] = biases[ij];
            }
        }
        pq4_pack_LUT_qbs_q_map(
                qbs_for_list,
                static_cast<int>(M2),
                dis_tables.get(),
                lut_entries.data(),
                LUT.get());

        // access the inverted list

        ndis += (i1 - i0) * list_size;

        InvertedLists::ScopedCodes codes(invlists, list_no);
        InvertedLists::ScopedIds ids(invlists, list_no);

        // prepare the handler

        handler.ntotal = list_size;
        handler.q_map = q_map.data();
        handler.id_map = ids.get();

        // Set context information for handlers that need additional data
        // All queries in this batch access the same list_no, but each
        // query has its own probe rank (qc.rank)
        probe_map.resize(nc);
        for (size_t i = i0; i < i1; i++) {
            const QC& qc = qcs[i];
            probe_map[i - i0] = qc.rank;
        }
        handler.set_list_context(list_no, probe_map);

        scanner.accumulate_loop_qbs(
                qbs_for_list,
                list_size,
                static_cast<int>(M2),
                codes.get(),
                LUT.get(),
                context.pq2x4_scale,
                block_stride);
        // prepare for next loop
        i0 = i1;
    }
    handler.end();

    // these stats are not thread-safe

    IVFFastScan_stats.t_copy_pack += t_copy_pack;
    IVFFastScan_stats.t_scan += t_scan;

    *ndis_out = ndis;
    *nlist_out = nlist_visited;
}

void IndexIVFFastScan::search_implem_14(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const CoarseQuantized& cq,
        int impl,
        const FastScanDistancePostProcessing& context,
        const IVFSearchParameters* params) const {
    if (n == 0) { // does not work well with reservoir
        return;
    }
    FAISS_THROW_IF_NOT(bbs == 32);

    const IDSelector* sel = params ? params->sel : nullptr;

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> dis_tables;
    AlignedTable<uint16_t> biases;
    std::unique_ptr<float[]> normalizers(new float[2 * n]);

    compute_LUT_uint8(n, x, cq, dis_tables, biases, normalizers.get(), context);

    struct QC {
        int qno;     // sequence number of the query
        int list_no; // list to visit
        int rank;    // this is the rank'th result of the coarse quantizer
    };
    bool single_LUT = !lookup_table_is_3d();
    size_t cur_nprobe = cq.nprobe;

    std::vector<QC> qcs;
    qcs.reserve(n * cur_nprobe);
    {
        size_t ij = 0;
        for (idx_t i = 0; i < n; i++) {
            for (size_t j = 0; j < cur_nprobe; j++) {
                if (cq.ids[ij] >= 0) {
                    qcs.push_back(QC{int(i), int(cq.ids[ij]), int(j)});
                }
                ij++;
            }
        }
        std::sort(qcs.begin(), qcs.end(), [](const QC& a, const QC& b) {
            return a.list_no < b.list_no;
        });
    }

    struct SE {
        size_t start; // start in the QC vector
        size_t end;   // end in the QC vector
        size_t list_size;
    };
    std::vector<SE> ses;
    size_t i0_l = 0;
    while (i0_l < qcs.size()) {
        // find all queries that access this inverted list
        int list_no = qcs[i0_l].list_no;
        size_t i1 = i0_l + 1;

        while (i1 < qcs.size() && i1 < i0_l + qbs2) {
            if (qcs[i1].list_no != list_no) {
                break;
            }
            i1++;
        }

        size_t list_size = invlists->list_size(list_no);

        if (list_size == 0) {
            i0_l = i1;
            continue;
        }
        ses.push_back(SE{i0_l, i1, list_size});
        i0_l = i1;
    }

    // function to handle the global heap
    bool is_max = !is_similarity_metric(metric_type);
    using HeapForIP = CMin<float, idx_t>;
    using HeapForL2 = CMax<float, idx_t>;
    auto init_result = [&](float* simi, idx_t* idxi) {
        if (!is_max) {
            heap_heapify<HeapForIP>(k, simi, idxi);
        } else {
            heap_heapify<HeapForL2>(k, simi, idxi);
        }
    };

    auto add_local_results = [&](const float* local_dis,
                                 const idx_t* local_idx,
                                 float* simi,
                                 idx_t* idxi) {
        if (!is_max) {
            heap_addn<HeapForIP>(k, simi, idxi, local_dis, local_idx, k);
        } else {
            heap_addn<HeapForL2>(k, simi, idxi, local_dis, local_idx, k);
        }
    };

    auto reorder_result = [&](float* simi, idx_t* idxi) {
        if (!is_max) {
            heap_reorder<HeapForIP>(k, simi, idxi);
        } else {
            heap_reorder<HeapForL2>(k, simi, idxi);
        }
    };

    size_t ndis = 0;
    size_t nlist_visited = 0;

#pragma omp parallel reduction(+ : ndis, nlist_visited)
    {
        // storage for each thread
        std::vector<idx_t> local_idx(k * n);
        std::vector<float> local_dis(k * n);

        auto scanner = make_knn_scanner(
                is_max,
                n,
                k,
                local_dis.data(),
                local_idx.data(),
                sel,
                impl,
                context);
        SIMDResultHandlerToFloat* handler_ptr = scanner->handler();
        handler_ptr->begin(normalizers.get());

        int actual_qbs2 = static_cast<int>(this->qbs2 ? this->qbs2 : 11);

        std::vector<uint16_t> tmp_bias;
        if (biases.get()) {
            tmp_bias.resize(actual_qbs2);
            handler_ptr->dbias = tmp_bias.data();
        }

        std::set<int> q_set;
        uint64_t t_copy_pack = 0, t_scan = 0;

        // Allocate probe_map once per thread and reuse it
        std::vector<int> probe_map;
        probe_map.reserve(actual_qbs2);
        std::vector<int> q_map(actual_qbs2), lut_entries(actual_qbs2);
        AlignedTable<uint8_t> LUT(actual_qbs2 * dim12);
        const size_t block_stride = get_block_stride();

#pragma omp for schedule(FAISS_OMP_DYNAMIC)
        for (idx_t cluster = 0; cluster < static_cast<idx_t>(ses.size());
             cluster++) {
            size_t i0 = ses[cluster].start;
            size_t i1 = ses[cluster].end;
            size_t list_size = ses[cluster].list_size;
            nlist_visited++;
            int list_no = qcs[i0].list_no;

            // re-organize LUTs and biases into the right order
            int nc = static_cast<int>(i1 - i0);

            memset(LUT.get(), -1, nc * dim12);
            int qbs_for_list = pq4_preferred_qbs(nc);

            for (size_t i = i0; i < i1; i++) {
                const QC& qc = qcs[i];
                q_map[i - i0] = qc.qno;
                q_set.insert(qc.qno);
                int ij = static_cast<int>(qc.qno * cur_nprobe + qc.rank);
                lut_entries[i - i0] = single_LUT ? qc.qno : ij;
                if (biases.get()) {
                    tmp_bias[i - i0] = biases[ij];
                }
            }
            pq4_pack_LUT_qbs_q_map(
                    qbs_for_list,
                    static_cast<int>(M2),
                    dis_tables.get(),
                    lut_entries.data(),
                    LUT.get());

            // access the inverted list

            ndis += (i1 - i0) * list_size;

            InvertedLists::ScopedCodes codes(invlists, list_no);
            InvertedLists::ScopedIds ids(invlists, list_no);

            // prepare the handler

            handler_ptr->ntotal = list_size;
            handler_ptr->q_map = q_map.data();
            handler_ptr->id_map = ids.get();

            // Set context information for handlers that need additional data
            // All queries in this batch access the same list_no, but each
            // query has its own probe rank (qc.rank)
            probe_map.resize(nc);
            for (size_t i = i0; i < i1; i++) {
                const QC& qc = qcs[i];
                probe_map[i - i0] = qc.rank;
            }
            handler_ptr->set_list_context(list_no, probe_map);

            scanner->accumulate_loop_qbs(
                    qbs_for_list,
                    list_size,
                    static_cast<int>(M2),
                    codes.get(),
                    LUT.get(),
                    context.pq2x4_scale,
                    block_stride);
        }

        // labels is in-place for HeapHC
        handler_ptr->end();

        // merge per-thread results
#pragma omp single
        {
            // we init the results as a heap
            for (idx_t i = 0; i < n; i++) {
                init_result(distances + i * k, labels + i * k);
            }
        }
#pragma omp barrier
#pragma omp critical
        {
            // write to global heap  #go over only the queries
            for (std::set<int>::iterator it = q_set.begin(); it != q_set.end();
                 ++it) {
                add_local_results(
                        local_dis.data() + *it * k,
                        local_idx.data() + *it * k,
                        distances + *it * k,
                        labels + *it * k);
            }

            IVFFastScan_stats.t_copy_pack += t_copy_pack;
            IVFFastScan_stats.t_scan += t_scan;
        }
#pragma omp barrier
#pragma omp single
        {
            for (idx_t i = 0; i < n; i++) {
                reorder_result(distances + i * k, labels + i * k);
            }
        }
    }

    add_search_stats(n, nlist_visited, ndis);
}

void IndexIVFFastScan::reconstruct_from_offset(
        int64_t list_no,
        int64_t offset,
        float* recons) const {
    // unpack codes
    size_t coarse_size = coarse_code_size();
    std::vector<uint8_t> code(coarse_size + code_size, 0);
    encode_listno(list_no, code.data());
    InvertedLists::ScopedCodes list_codes(invlists, list_no);
    BitstringWriter bsw(code.data() + coarse_size, code_size);

    for (size_t m = 0; m < M; m++) {
        uint8_t c =
                pq4_get_packed_element(list_codes.get(), bbs, M2, offset, m);
        bsw.write(c, static_cast<int>(nbits));
    }

    sa_decode(1, code.data(), recons);
}

void IndexIVFFastScan::reconstruct_orig_invlists() {
    FAISS_THROW_IF_NOT(orig_invlists);
    FAISS_THROW_IF_NOT(orig_invlists->list_size(0) == 0);

#pragma omp parallel for if (nlist > 100)
    for (idx_t list_no = 0; list_no < static_cast<idx_t>(nlist); list_no++) {
        InvertedLists::ScopedCodes codes(invlists, list_no);
        InvertedLists::ScopedIds ids(invlists, list_no);
        size_t list_size = invlists->list_size(list_no);
        std::vector<uint8_t> code(code_size, 0);

        for (size_t offset = 0; offset < list_size; offset++) {
            // unpack codes
            BitstringWriter bsw(code.data(), code_size);
            for (size_t m = 0; m < M; m++) {
                uint8_t c =
                        pq4_get_packed_element(codes.get(), bbs, M2, offset, m);
                bsw.write(c, static_cast<int>(nbits));
            }

            // get id
            idx_t id = ids.get()[offset];

            orig_invlists->add_entry(list_no, id, code.data());
        }
    }
}

void IndexIVFFastScan::sa_decode(idx_t n, const uint8_t* codes, float* x)
        const {
    size_t coarse_size = coarse_code_size();

#pragma omp parallel if (n > 1)
    {
        std::vector<float> residual(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            const uint8_t* code = codes + i * (code_size + coarse_size);
            int64_t list_no = decode_listno(code);
            float* xi = x + i * d;
            fine_quantizer->decode(code + coarse_size, xi, 1);
            if (by_residual) {
                quantizer->reconstruct(list_no, residual.data());
                for (int j = 0; j < d; j++) {
                    xi[j] += residual[j];
                }
            }
        }
    }
}

void IndexIVFFastScan::postprocess_packed_codes(
        idx_t /*list_no*/,
        size_t /*list_offset*/,
        size_t /*n_added*/,
        const uint8_t* /*flat_codes*/) {}

IVFFastScanStats IVFFastScan_stats;

} // namespace faiss
