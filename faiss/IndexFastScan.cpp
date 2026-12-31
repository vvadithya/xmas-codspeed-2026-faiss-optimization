/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexFastScan.h>

#include <omp.h>
#include <algorithm>
#include <cstring>
#include <memory>

#include <faiss/impl/CodePacker.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/fast_scan/FastScanDistancePostProcessing.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/impl/fast_scan/simd_result_handlers.h>
#include <faiss/utils/hamming.h>
#include <faiss/utils/quantize_lut.h>
#include <faiss/utils/utils.h>

namespace faiss {

inline size_t roundup(size_t a, size_t b) {
    return (a + b - 1) / b * b;
}

void IndexFastScan::init_fastscan(
        int d_,
        size_t M_init,
        size_t nbits_init,
        MetricType metric,
        int bbs_) {
    FAISS_THROW_IF_NOT(nbits_init == 4);
    FAISS_THROW_IF_NOT(bbs_ % 32 == 0);
    this->d = d_;
    this->M = M_init;
    this->nbits = nbits_init;
    this->metric_type = metric;
    this->bbs = bbs_;
    ksub = (1 << nbits_init);

    code_size = (M_init * nbits_init + 7) / 8;
    ntotal = ntotal2 = 0;
    M2 = roundup(M_init, 2);
    is_trained = false;
}

IndexFastScan::IndexFastScan()
        : bbs(0), M(0), code_size(0), ntotal2(0), M2(0) {}

void IndexFastScan::reset() {
    codes.resize(0);
    ntotal = ntotal2 = 0;
}

void IndexFastScan::add(idx_t n, const float* x) {
    FAISS_THROW_IF_NOT(is_trained);

    // do some blocking to avoid excessive allocs
    constexpr idx_t bs = 65536;
    if (n > bs) {
        for (idx_t i0 = 0; i0 < n; i0 += bs) {
            idx_t i1 = std::min(n, i0 + bs);
            if (verbose) {
                printf("IndexFastScan::add %zd/%zd\n", size_t(i1), size_t(n));
            }
            add(i1 - i0, x + i0 * d);
        }
        return;
    }
    InterruptCallback::check();

    AlignedTable<uint8_t> tmp_codes(n * code_size);
    compute_codes(tmp_codes.get(), n, x);

    ntotal2 = roundup(ntotal + n, bbs);
    size_t n_blocks = ntotal2 / bbs;
    size_t new_size = n_blocks * get_block_stride();
    size_t old_size = codes.size();
    if (new_size > old_size) {
        codes.resize(new_size);
        memset(codes.get() + old_size, 0, new_size - old_size);
    }

    pq4_pack_codes_range(
            tmp_codes.get(),
            M,
            ntotal,
            ntotal + n,
            bbs,
            M2,
            codes.get(),
            0,
            get_block_stride());

    ntotal += n;
}

CodePacker* IndexFastScan::get_CodePacker() const {
    return new CodePackerPQ4(M, bbs);
}

size_t IndexFastScan::get_block_stride() const {
    std::unique_ptr<CodePacker> packer(get_CodePacker());
    FAISS_THROW_IF_NOT_MSG(
            packer->nvec == static_cast<size_t>(bbs),
            "CodePacker must pack bbs vectors per block for fast-scan");
    return packer->block_size;
}

size_t IndexFastScan::remove_ids(const IDSelector& sel) {
    idx_t j = 0;
    std::vector<uint8_t> buffer(code_size);
    std::unique_ptr<CodePacker> packer(get_CodePacker());
    for (idx_t i = 0; i < ntotal; i++) {
        if (sel.is_member(i)) {
            // should be removed
        } else {
            if (i > j) {
                packer->unpack_1(codes.data(), i, buffer.data());
                packer->pack_1(buffer.data(), j, codes.data());
            }
            j++;
        }
    }
    size_t nremove = ntotal - j;
    if (nremove > 0) {
        ntotal = j;
        ntotal2 = roundup(ntotal, bbs);
        codes.resize(ntotal2 / bbs * get_block_stride());
    }
    return nremove;
}

void IndexFastScan::check_compatible_for_merge(const Index& otherIndex) const {
    const IndexFastScan* other =
            dynamic_cast<const IndexFastScan*>(&otherIndex);
    FAISS_THROW_IF_NOT(other);
    FAISS_THROW_IF_NOT(other->M == M);
    FAISS_THROW_IF_NOT(other->bbs == bbs);
    FAISS_THROW_IF_NOT(other->d == d);
    FAISS_THROW_IF_NOT(other->code_size == code_size);
    FAISS_THROW_IF_NOT_MSG(
            typeid(*this) == typeid(*other),
            "can only merge indexes of the same type");
}

void IndexFastScan::merge_from(Index& otherIndex, idx_t /*add_id*/) {
    check_compatible_for_merge(otherIndex);
    IndexFastScan* other = static_cast<IndexFastScan*>(&otherIndex);
    ntotal2 = roundup(ntotal + other->ntotal, bbs);
    codes.resize(ntotal2 / bbs * get_block_stride());
    std::vector<uint8_t> buffer(code_size);
    std::unique_ptr<CodePacker> packer(get_CodePacker());
    std::unique_ptr<CodePacker> other_packer(other->get_CodePacker());

    for (idx_t i = 0; i < other->ntotal; i++) {
        other_packer->unpack_1(other->codes.data(), i, buffer.data());
        packer->pack_1(buffer.data(), ntotal + i, codes.data());
    }
    ntotal += other->ntotal;
    other->reset();
}

namespace {

template <class C, typename dis_t>
void estimators_from_tables_generic(
        const IndexFastScan& index,
        const uint8_t* codes,
        size_t ncodes,
        const dis_t* dis_table,
        size_t k,
        typename C::T* heap_dis,
        int64_t* heap_ids,
        const FastScanDistancePostProcessing& context) {
    using accu_t = typename C::T;

    for (size_t j = 0; j < ncodes; ++j) {
        BitstringReader bsr(codes + j * index.code_size, index.code_size);
        accu_t dis = 0;
        const dis_t* dt = dis_table;
        int nscale = context.pq2x4_scale ? 2 : 0;

        for (size_t m = 0; m < index.M - nscale; m++) {
            uint64_t c = bsr.read(static_cast<int>(index.nbits));
            dis += dt[c];
            dt += index.ksub;
        }

        if (nscale) {
            for (int m = 0; m < nscale; m++) {
                uint64_t c = bsr.read(static_cast<int>(index.nbits));
                dis += dt[c] * context.pq2x4_scale;
                dt += index.ksub;
            }
        }

        if (C::cmp(heap_dis[0], dis)) {
            heap_pop<C>(k, heap_dis, heap_ids);
            heap_push<C>(k, heap_dis, heap_ids, dis, j);
        }
    }
}

} // anonymous namespace

std::unique_ptr<FastScanCodeScanner> IndexFastScan::make_knn_scanner(
        bool is_max,
        idx_t n,
        idx_t k,
        size_t ntotal_,
        float* distances,
        idx_t* labels,
        const IDSelector* sel,
        int impl,
        const FastScanDistancePostProcessing&) const {
    return make_fast_scan_knn_scanner(
            is_max, impl, n, ntotal_, k, distances, labels, sel);
}

using namespace quantize_lut;

void IndexFastScan::compute_quantized_LUT(
        idx_t n,
        const float* x,
        uint8_t* lut,
        float* normalizers,
        const FastScanDistancePostProcessing& context) const {
    size_t dim12 = ksub * M;
    std::unique_ptr<float[]> dis_tables(new float[n * dim12]);
    compute_float_LUT(dis_tables.get(), n, x, context);

    for (idx_t i = 0; i < n; i++) {
        round_uint8_per_column(
                dis_tables.get() + i * dim12,
                M,
                ksub,
                &normalizers[2 * i],
                &normalizers[2 * i + 1]);
    }

    for (idx_t i = 0; i < n; i++) {
        const float* t_in = dis_tables.get() + i * dim12;
        uint8_t* t_out = lut + i * M2 * ksub;

        for (size_t j = 0; j < dim12; j++) {
            t_out[j] = int(t_in[j]);
        }
        memset(t_out + dim12, 0, (M2 - M) * ksub);
    }
}

/******************************************************************************
 * Search driver routine
 ******************************************************************************/

void IndexFastScan::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT(k > 0);
    const IDSelector* sel = params ? params->sel : nullptr;

    FastScanDistancePostProcessing empty_context{};
    if (metric_type == METRIC_L2) {
        search_dispatch_implem<true>(
                n, x, k, distances, labels, empty_context, sel);
    } else {
        search_dispatch_implem<false>(
                n, x, k, distances, labels, empty_context, sel);
    }
}

template <bool is_max>
void IndexFastScan::search_dispatch_implem(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const FastScanDistancePostProcessing& context,
        const IDSelector* sel) const {
    using Cfloat = typename std::conditional<
            is_max,
            CMax<float, int64_t>,
            CMin<float, int64_t>>::type;

    using C = typename std::
            conditional<is_max, CMax<uint16_t, int>, CMin<uint16_t, int>>::type;

    if (n == 0) {
        return;
    }

    // actual implementation used
    int impl = implem;

    if (impl == 0) {
        if (bbs == 32) {
            impl = 12;
        } else {
            impl = 14;
        }
        if (k > 20) {
            impl++;
        }
    }

    if (implem == 1) {
        FAISS_THROW_MSG("not implemented");
    } else if (implem == 2 || implem == 3 || implem == 4) {
        FAISS_THROW_IF_NOT(orig_codes);
        FAISS_THROW_IF_MSG(
                sel,
                "IDSelector is not supported by implem 2/3/4; leave implem at "
                "0 so a selector-aware kernel is chosen");
        search_implem_234<Cfloat>(n, x, k, distances, labels, context);
    } else if (impl >= 12 && impl <= 15) {
        FAISS_THROW_IF_NOT(ntotal < INT_MAX);

        // Zero-alloc list-major / DB-parallel FastScan path (bbs == 32):
        // Uses our direct pq4_scan_list_major_u16 (Zen 5 NQ=6 64B single-load
        // kernel!) and splits ntotal across threads when n < max_threads so
        // even single-query / small-batch IndexPQFastScan saturates all cores!
        const int max_nt = omp_get_max_threads();
        const bool eligible_fast_u16 = this->implem == 0 && bbs == 32 &&
                sel == nullptr && context.query_factors == nullptr &&
                context.pq2x4_scale == 0 && (skip & 16) == 0 && k > 0 &&
                k <= 256 && ntotal >= 4096 &&
                (n >= 4 || (max_nt > 1 && n < max_nt && ntotal >= 16384));
        if (eligible_fast_u16) {
            const size_t n_sz = static_cast<size_t>(n);
            const size_t k_sz = static_cast<size_t>(k);
            const size_t dim12 = ksub * M2;
            const size_t block_stride = get_block_stride();
            const uint16_t neutral_u16 = is_max
                    ? CMax<uint16_t, int64_t>::neutral()
                    : CMin<uint16_t, int64_t>::neutral();

            const size_t q_batch = 12;
            const size_t n_qbatches = (n_sz + q_batch - 1) / q_batch;
            // Choose DB tiling when n_qbatches < max_nt to saturate all cores.
            const size_t nblocks_tot = (ntotal + 31) / 32;
            const size_t min_blocks_per_tile = 256; // 8192 vectors
            const size_t desired_dtiles = (max_nt > 1 &&
                                           n_qbatches < static_cast<size_t>(max_nt))
                    ? std::min<size_t>(
                              (static_cast<size_t>(max_nt) + n_qbatches - 1) /
                                      n_qbatches,
                              std::max<size_t>(
                                      1, nblocks_tot / min_blocks_per_tile))
                    : size_t(1);

            if (desired_dtiles == 1) {
#pragma omp parallel if (max_nt > 1 && n_qbatches > 1)
                {
                    static thread_local AlignedTable<uint8_t> tls_unpacked;
                    static thread_local AlignedTable<uint8_t> tls_lut;
                    tls_unpacked.keep_capacity = true;
                    tls_unpacked.resize(q_batch * dim12);
                    tls_lut.keep_capacity = true;
                    tls_lut.resize(q_batch * dim12);
                    std::vector<float> loc_norm(2 * q_batch);
                    std::vector<uint16_t> h_dis(q_batch * k_sz);
                    std::vector<uint32_t> h_pos(q_batch * k_sz);
                    std::vector<uint32_t> n_pushed(q_batch);

#pragma omp for schedule(dynamic, 1)
                    for (int64_t qb = 0;
                         qb < static_cast<int64_t>(n_qbatches);
                         ++qb) {
                        const size_t q0 = static_cast<size_t>(qb) * q_batch;
                        const size_t nq_b = std::min(q_batch, n_sz - q0);
                        compute_quantized_LUT(
                                static_cast<idx_t>(nq_b),
                                x + q0 * d,
                                tls_unpacked.get(),
                                loc_norm.data(),
                                context);
                        const int qbs_b = pq4_preferred_qbs(static_cast<int>(nq_b));
                        pq4_pack_LUT_qbs(
                                qbs_b, M2, tls_unpacked.get(), tls_lut.get());
                        std::fill(
                                h_dis.begin(),
                                h_dis.begin() + nq_b * k_sz,
                                neutral_u16);
                        std::fill(
                                h_pos.begin(),
                                h_pos.begin() + nq_b * k_sz,
                                uint32_t(0));
                        std::fill(
                                n_pushed.begin(),
                                n_pushed.begin() + nq_b,
                                uint32_t(0));
                        pq4_scan_list_major_u16(
                                qbs_b,
                                ntotal,
                                M2,
                                codes.data(),
                                tls_lut.get(),
                                0,
                                block_stride,
                                is_max,
                                nullptr,
                                static_cast<int>(k_sz),
                                h_dis.data(),
                                h_pos.data(),
                                n_pushed.data());
                        for (size_t u = 0; u < nq_b; ++u) {
                            const size_t q = q0 + u;
                            uint16_t* hd = h_dis.data() + u * k_sz;
                            uint32_t* hp = h_pos.data() + u * k_sz;
                            using CU32 = std::conditional_t<
                                    is_max,
                                    CMax<uint16_t, uint32_t>,
                                    CMin<uint16_t, uint32_t>>;
                            heap_reorder<CU32>(k_sz, hd, hp);
                            const float one_a = 1.0f / loc_norm[2 * u];
                            const float b = loc_norm[2 * u + 1];
                            float* out_d = distances + q * k_sz;
                            idx_t* out_i = labels + q * k_sz;
                            const size_t valid = std::min<size_t>(
                                    k_sz, static_cast<size_t>(n_pushed[u]));
                            for (size_t r = 0; r < k_sz; ++r) {
                                if (r < valid) {
                                    out_d[r] = static_cast<float>(hd[r]) * one_a + b;
                                    out_i[r] = static_cast<idx_t>(hp[r]);
                                } else {
                                    out_d[r] = Cfloat::neutral();
                                    out_i[r] = -1;
                                }
                            }
                        }
                    }
                }
            } else {
                // DB-parallel across (qbatch, dtile) tasks
                AlignedTable<uint8_t> dis_tables(n_sz * dim12);
                std::vector<float> normalizers(2 * n_sz);
#pragma omp parallel for schedule(static) if (max_nt > 1 && n_sz > 1)
                for (int64_t q = 0; q < n; ++q) {
                    compute_quantized_LUT(
                            1,
                            x + static_cast<size_t>(q) * d,
                            dis_tables.get() + static_cast<size_t>(q) * dim12,
                            normalizers.data() + static_cast<size_t>(q) * 2,
                            context);
                }
                const size_t n_tasks = n_qbatches * desired_dtiles;
                std::vector<uint16_t> tile_dis(
                        desired_dtiles * n_sz * k_sz, neutral_u16);
                std::vector<uint32_t> tile_pos(desired_dtiles * n_sz * k_sz, 0);
                std::vector<uint32_t> tile_np(desired_dtiles * n_sz, 0);

                // Pre-pack LUTs for each query batch once
                std::vector<AlignedTable<uint8_t>> packed_luts(n_qbatches);
                std::vector<int> qbs_per_batch(n_qbatches);
                for (size_t qb = 0; qb < n_qbatches; ++qb) {
                    const size_t q0 = qb * q_batch;
                    const size_t nq_b = std::min(q_batch, n_sz - q0);
                    qbs_per_batch[qb] = pq4_preferred_qbs(static_cast<int>(nq_b));
                    packed_luts[qb].resize(nq_b * dim12);
                    pq4_pack_LUT_qbs(
                            qbs_per_batch[qb],
                            M2,
                            dis_tables.get() + q0 * dim12,
                            packed_luts[qb].get());
                }

#pragma omp parallel for schedule(static) num_threads(std::min<int>(max_nt, static_cast<int>(n_tasks)))
                for (int64_t tid = 0; tid < static_cast<int64_t>(n_tasks); ++tid) {
                    const size_t qb = static_cast<size_t>(tid) / desired_dtiles;
                    const size_t dt = static_cast<size_t>(tid) % desired_dtiles;
                    const size_t q0 = qb * q_batch;
                    const size_t nq_b = std::min(q_batch, n_sz - q0);
                    const size_t blk0 = dt * nblocks_tot / desired_dtiles;
                    const size_t blk1 = (dt + 1) * nblocks_tot / desired_dtiles;
                    if (blk1 <= blk0) {
                        continue;
                    }
                    const size_t j_begin = blk0 * 32;
                    const size_t j_end = std::min<size_t>(ntotal, blk1 * 32);
                    const size_t local_nb = j_end - j_begin;
                    uint16_t* hd = tile_dis.data() + (dt * n_sz + q0) * k_sz;
                    uint32_t* hp = tile_pos.data() + (dt * n_sz + q0) * k_sz;
                    uint32_t* np = tile_np.data() + dt * n_sz + q0;
                    pq4_scan_list_major_u16(
                            qbs_per_batch[qb],
                            local_nb,
                            M2,
                            codes.data() + blk0 * block_stride,
                            packed_luts[qb].get(),
                            0,
                            block_stride,
                            is_max,
                            nullptr,
                            static_cast<int>(k_sz),
                            hd,
                            hp,
                            np);
                    for (size_t u = 0; u < nq_b; ++u) {
                        if (np[u] > 0) {
                            uint32_t* hpu = hp + u * k_sz;
                            for (size_t r = 0; r < k_sz; ++r) {
                                hpu[r] += static_cast<uint32_t>(j_begin);
                            }
                        }
                    }
                }

                // Merge dtiles per query
                using CU32 = std::conditional_t<
                        is_max,
                        CMax<uint16_t, uint32_t>,
                        CMin<uint16_t, uint32_t>>;
                std::vector<uint16_t> m_dis(k_sz);
                std::vector<uint32_t> m_pos(k_sz);
                for (size_t q = 0; q < n_sz; ++q) {
                    std::fill(m_dis.begin(), m_dis.end(), neutral_u16);
                    std::fill(m_pos.begin(), m_pos.end(), uint32_t(0));
                    size_t tot_valid = 0;
                    for (size_t dt = 0; dt < desired_dtiles; ++dt) {
                        const uint32_t np = tile_np[dt * n_sz + q];
                        if (np == 0) {
                            continue;
                        }
                        const uint16_t* td =
                                tile_dis.data() + (dt * n_sz + q) * k_sz;
                        const uint32_t* tp =
                                tile_pos.data() + (dt * n_sz + q) * k_sz;
                        for (size_t r = 0; r < k_sz; ++r) {
                            if (td[r] != neutral_u16 &&
                                CU32::cmp(m_dis[0], td[r])) {
                                heap_replace_top<CU32>(
                                        k_sz, m_dis.data(), m_pos.data(), td[r], tp[r]);
                                tot_valid++;
                            }
                        }
                    }
                    heap_reorder<CU32>(k_sz, m_dis.data(), m_pos.data());
                    const float one_a = 1.0f / normalizers[2 * q];
                    const float b = normalizers[2 * q + 1];
                    float* out_d = distances + q * k_sz;
                    idx_t* out_i = labels + q * k_sz;
                    const size_t valid = std::min(k_sz, tot_valid);
                    for (size_t r = 0; r < k_sz; ++r) {
                        if (r < valid) {
                            out_d[r] = static_cast<float>(m_dis[r]) * one_a + b;
                            out_i[r] = static_cast<idx_t>(m_pos[r]);
                        } else {
                            out_d[r] = Cfloat::neutral();
                            out_i[r] = -1;
                        }
                    }
                }
            }
            return;
        }

        int nt = std::min(omp_get_max_threads(), int(n));
        // Fall back to single-threaded implementations when parallelization not
        // beneficial:
        // - Single-core system (omp_get_max_threads() = 1)
        // - Single query (n = 1)
        // - OpenMP disabled (omp_get_max_threads() = 1)
        if (nt < 2) {
            if (impl == 12 || impl == 13) {
                search_implem_12<C>(
                        n, x, k, distances, labels, impl, context, sel);
            } else {
                search_implem_14<C>(
                        n, x, k, distances, labels, impl, context, sel);
            }
        } else {
            // explicitly slice over threads
#pragma omp parallel for num_threads(nt)
            for (int slice = 0; slice < nt; slice++) {
                idx_t i0 = n * slice / nt;
                idx_t i1 = n * (slice + 1) / nt;

                // Create per-thread context with adjusted query_factors pointer
                FastScanDistancePostProcessing thread_context = context;
                if (thread_context.query_factors != nullptr) {
                    thread_context.query_factors += i0;
                }

                float* dis_i = distances + i0 * k;
                idx_t* lab_i = labels + i0 * k;
                if (impl == 12 || impl == 13) {
                    search_implem_12<C>(
                            i1 - i0,
                            x + i0 * d,
                            k,
                            dis_i,
                            lab_i,
                            impl,
                            thread_context,
                            sel);
                } else {
                    search_implem_14<C>(
                            i1 - i0,
                            x + i0 * d,
                            k,
                            dis_i,
                            lab_i,
                            impl,
                            thread_context,
                            sel);
                }
            }
        }
    } else {
        FAISS_THROW_FMT("invalid implem %d impl=%d", implem, impl);
    }
}

template <class Cfloat>
void IndexFastScan::search_implem_234(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const FastScanDistancePostProcessing& context) const {
    FAISS_THROW_IF_NOT(implem == 2 || implem == 3 || implem == 4);

    const size_t dim12 = ksub * M;
    std::unique_ptr<float[]> dis_tables(new float[n * dim12]);
    compute_float_LUT(dis_tables.get(), n, x, context);

    std::vector<float> normalizers(n * 2);

    if (implem == 2) {
        // default float
    } else if (implem == 3 || implem == 4) {
        for (idx_t i = 0; i < n; i++) {
            round_uint8_per_column(
                    dis_tables.get() + i * dim12,
                    M,
                    ksub,
                    &normalizers[2 * i],
                    &normalizers[2 * i + 1]);
        }
    }

#pragma omp parallel for if (n > 1000)
    for (int64_t i = 0; i < n; i++) {
        int64_t* heap_ids = labels + i * k;
        float* heap_dis = distances + i * k;

        heap_heapify<Cfloat>(k, heap_dis, heap_ids);

        estimators_from_tables_generic<Cfloat>(
                *this,
                orig_codes,
                ntotal,
                dis_tables.get() + i * dim12,
                k,
                heap_dis,
                heap_ids,
                context);

        heap_reorder<Cfloat>(k, heap_dis, heap_ids);

        if (implem == 4) {
            float a = normalizers[2 * i];
            float b = normalizers[2 * i + 1];

            for (idx_t j = 0; j < k; j++) {
                heap_dis[j] = heap_dis[j] / a + b;
            }
        }
    }
}

template <class C>
void IndexFastScan::search_implem_12(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int impl,
        const FastScanDistancePostProcessing& context,
        const IDSelector* sel) const {
    FAISS_THROW_IF_NOT(bbs == 32);

    // handle qbs2 blocking by recursive call
    int64_t qbs2 = this->qbs == 0 ? 11 : pq4_qbs_to_nq(this->qbs);
    if (n > qbs2) {
        for (int64_t i0 = 0; i0 < n; i0 += qbs2) {
            int64_t i1 = std::min(i0 + qbs2, n);
            // Create sub-context with adjusted query_factors pointer
            FastScanDistancePostProcessing sub_context = context;
            if (sub_context.query_factors != nullptr) {
                sub_context.query_factors += i0;
            }
            search_implem_12<C>(
                    i1 - i0,
                    x + d * i0,
                    k,
                    distances + i0 * k,
                    labels + i0 * k,
                    impl,
                    sub_context,
                    sel);
        }
        return;
    }

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> quantized_dis_tables(n * dim12);
    std::unique_ptr<float[]> normalizers(new float[2 * n]);

    if (skip & 1) {
        quantized_dis_tables.clear();
    } else {
        compute_quantized_LUT(
                n, x, quantized_dis_tables.get(), normalizers.get(), context);
    }

    AlignedTable<uint8_t> LUT(n * dim12);

    // block sizes are encoded in qbs, 4 bits at a time

    // caution: we override an object field
    int qbs_ = this->qbs;

    if (n != pq4_qbs_to_nq(qbs_)) {
        qbs_ = pq4_preferred_qbs(static_cast<int>(n));
    }

    int LUT_nq = pq4_pack_LUT_qbs(
            qbs_, static_cast<int>(M2), quantized_dis_tables.get(), LUT.get());
    FAISS_THROW_IF_NOT(LUT_nq == n);

    auto scanner = make_knn_scanner(
            C::is_max, n, k, ntotal, distances, labels, sel, impl, context);
    auto* rh = scanner->handler();
    rh->normalizers = normalizers.get();
    // Note: skip & 2 previously set handler->disable (run kernel,
    // discard results). Through the scanner path, skip & 2 now skips
    // the kernel entirely (same as skip & 4), since disable is not
    // accessible through the SIMDResultHandlerToFloat* interface.
    if (!(skip & (2 | 4))) {
        scanner->accumulate_loop_qbs(
                qbs_,

                ntotal2,
                static_cast<int>(M2),
                codes.get(),
                LUT.get(),
                context.pq2x4_scale,
                get_block_stride());
    }
    if (!(skip & 8)) {
        rh->end();
    }
}

FastScanStats FastScan_stats;

template <class C>
void IndexFastScan::search_implem_14(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        int impl,
        const FastScanDistancePostProcessing& context,
        const IDSelector* sel) const {
    FAISS_THROW_IF_NOT(bbs % 32 == 0);

    // The accumulate loop dispatch table only instantiates certain
    // (nq, BB) pairs where BB = bbs/32.  Cap the query batch size to
    // the maximum nq instantiated for the current BB so the caller
    // doesn't have to know about internal template constraints.
    //   BB=1 → nq up to 4,  BB=2 → nq up to 2,  BB>=3 → nq=1
    int BB = bbs / 32;
    int max_qbs = BB <= 1 ? 4 : BB == 2 ? 2 : 1;
    int qbs2 = std::min(qbs == 0 ? 4 : qbs, max_qbs);

    // handle qbs2 blocking by recursive call
    if (n > qbs2) {
        for (int64_t i0 = 0; i0 < n; i0 += qbs2) {
            int64_t i1 = std::min(i0 + qbs2, n);
            // Create sub-context with adjusted query_factors pointer
            FastScanDistancePostProcessing sub_context = context;
            if (sub_context.query_factors != nullptr) {
                sub_context.query_factors += i0;
            }
            search_implem_14<C>(
                    i1 - i0,
                    x + d * i0,
                    k,
                    distances + i0 * k,
                    labels + i0 * k,
                    impl,
                    sub_context,
                    sel);
        }
        return;
    }

    size_t dim12 = ksub * M2;
    AlignedTable<uint8_t> quantized_dis_tables(n * dim12);
    std::unique_ptr<float[]> normalizers(new float[2 * n]);

    if (skip & 1) {
        quantized_dis_tables.clear();
    } else {
        compute_quantized_LUT(
                n, x, quantized_dis_tables.get(), normalizers.get(), context);
    }

    AlignedTable<uint8_t> LUT(n * dim12);
    pq4_pack_LUT(
            static_cast<int>(n),
            static_cast<int>(M2),
            quantized_dis_tables.get(),
            LUT.get());

    auto scanner = make_knn_scanner(
            C::is_max, n, k, ntotal, distances, labels, sel, impl, context);
    auto* rh = scanner->handler();
    rh->normalizers = normalizers.get();
    // Note: skip & 2 previously set handler->disable (run kernel,
    // discard results). Through the scanner path, skip & 2 now skips
    // the kernel entirely (same as skip & 4), since disable is not
    // accessible through the SIMDResultHandlerToFloat* interface.
    if (!(skip & (2 | 4))) {
        scanner->accumulate_loop(
                static_cast<int>(n),
                ntotal2,
                bbs,
                static_cast<int>(M2),
                codes.get(),
                LUT.get(),
                context.pq2x4_scale,
                get_block_stride());
    }
    if (!(skip & 8)) {
        rh->end();
    }
}

template void IndexFastScan::search_dispatch_implem<true>(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const FastScanDistancePostProcessing& context,
        const IDSelector* sel) const;

template void IndexFastScan::search_dispatch_implem<false>(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const FastScanDistancePostProcessing& context,
        const IDSelector* sel) const;

void IndexFastScan::reconstruct(idx_t key, float* recons) const {
    FAISS_THROW_IF_NOT_FMT(
            key >= 0 && key < ntotal,
            "IndexFastScan::reconstruct: key %zd out of range (ntotal=%zd)",
            (size_t)key,
            (size_t)ntotal);
    std::unique_ptr<CodePacker> packer(get_CodePacker());
    size_t block_no = (size_t)key / packer->nvec;
    FAISS_THROW_IF_NOT_MSG(
            mul_no_overflow(
                    block_no + 1, packer->block_size, "IndexFastScan codes") <=
                    codes.size(),
            "IndexFastScan::reconstruct: packed codes buffer too small");
    std::vector<uint8_t> code(std::max(code_size, packer->code_size), 0);
    packer->unpack_1(codes.data(), key, code.data());
    sa_decode(1, code.data(), recons);
}

} // namespace faiss
