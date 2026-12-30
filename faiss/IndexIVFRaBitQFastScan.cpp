/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFRaBitQFastScan.h>

#include <omp.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <limits>
#include <memory>

#include <faiss/impl/CodePackerRaBitQ.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/RaBitQuantizerMultiBit.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/fast_scan/FastScanDistancePostProcessing.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/invlists/BlockInvertedLists.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/quantize_lut.h>
#include <faiss/utils/rabitq_simd.h>
#include <faiss/utils/utils.h>

namespace faiss {

// Import shared utilities from RaBitQUtils
using rabitq_utils::ExtraBitsFactors;
using rabitq_utils::QueryFactorsData;
using rabitq_utils::round_nonnegative_to_uint16;
using rabitq_utils::SignBitFactors;
using rabitq_utils::SignBitFactorsWithError;
using rabitq_utils::write_subset_sum_lut;

inline size_t roundup(size_t a, size_t b) {
    return (a + b - 1) / b * b;
}

/*********************************************************
 * IndexIVFRaBitQFastScan implementation
 *********************************************************/

IndexIVFRaBitQFastScan::IndexIVFRaBitQFastScan() = default;

IndexIVFRaBitQFastScan::IndexIVFRaBitQFastScan(
        Index* quantizer_in,
        size_t d_in,
        size_t nlist_in,
        MetricType metric,
        int bbs_in,
        bool own_invlists_in,
        uint8_t nb_bits)
        : IndexIVFFastScan(
                  quantizer_in,
                  d_in,
                  nlist_in,
                  0,
                  metric,
                  own_invlists_in),
          rabitq(d_in, metric, nb_bits) {
    FAISS_THROW_IF_NOT_MSG(d_in > 0, "Dimension must be positive");
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT,
            "RaBitQ only supports L2 and Inner Product metrics");
    FAISS_THROW_IF_NOT_MSG(
            bbs_in > 0 && bbs_in % 32 == 0,
            "Batch size must be positive and a multiple of 32");
    FAISS_THROW_IF_MSG(quantizer_in == nullptr, "Quantizer cannot be null");

    by_residual = true;
    qb = 8; // RaBitQ quantization bits
    centered = false;

    // FastScan-specific parameters: 4 bits per sub-quantizer
    const size_t M_fastscan = (d_in + 3) / 4;
    constexpr size_t nbits_fastscan = 4;

    this->bbs = bbs_in;
    this->fine_quantizer = &rabitq;
    this->M = M_fastscan;
    this->nbits = nbits_fastscan;
    this->ksub = (1 << nbits_fastscan);
    this->M2 = roundup(M_fastscan, 2);

    // Compute code_size: bit_pattern + per-vector storage (factors/ex-codes)
    const size_t bit_pattern_size = (d + 7) / 8;
    this->code_size = bit_pattern_size + compute_per_vector_storage_size();

    is_trained = false;

    if (own_invlists) {
        replace_invlists(new BlockInvertedLists(nlist, get_CodePacker()), true);
    }
}

// Constructor that converts an existing IndexIVFRaBitQ to FastScan format.
// Like other IVF FastScan conversion constructors, this borrows orig's
// quantizer and orig_invlists; orig must outlive the converted index.
IndexIVFRaBitQFastScan::IndexIVFRaBitQFastScan(
        const IndexIVFRaBitQ& orig,
        int bbs_in)
        : IndexIVFFastScan(
                  orig.quantizer,
                  orig.d,
                  orig.nlist,
                  0,
                  orig.metric_type,
                  false),
          rabitq(orig.rabitq) {
    FAISS_THROW_IF_NOT_MSG(orig.d > 0, "Dimension must be positive");
    FAISS_THROW_IF_NOT_MSG(
            orig.metric_type == METRIC_L2 ||
                    orig.metric_type == METRIC_INNER_PRODUCT,
            "RaBitQ only supports L2 and Inner Product metrics");
    FAISS_THROW_IF_NOT_MSG(
            bbs_in > 0 && bbs_in % 32 == 0,
            "Batch size must be positive and a multiple of 32");
    FAISS_THROW_IF_NOT_MSG(orig.invlists != nullptr, "Source invlists null");

    by_residual = true;
    qb = orig.qb;
    centered = false;

    const size_t M_fastscan = (orig.d + 3) / 4;
    constexpr size_t nbits_fastscan = 4;

    this->bbs = bbs_in;
    this->fine_quantizer = &rabitq;
    this->M = M_fastscan;
    this->nbits = nbits_fastscan;
    this->ksub = (1 << nbits_fastscan);
    this->M2 = roundup(M_fastscan, 2);

    const size_t bit_pattern_size = (d + 7) / 8;
    const size_t storage_size = compute_per_vector_storage_size();
    this->code_size = bit_pattern_size + storage_size;
    FAISS_THROW_IF_NOT_MSG(
            orig.code_size == code_size,
            "Source IndexIVFRaBitQ code size is incompatible");

    ntotal = orig.ntotal;
    is_trained = orig.is_trained;
    nprobe = orig.nprobe;

    replace_invlists(new BlockInvertedLists(nlist, get_CodePacker()), true);

#pragma omp parallel for if (nlist > 100)
    for (idx_t list_no = 0; list_no < static_cast<idx_t>(nlist); list_no++) {
        const size_t nb = orig.invlists->list_size(list_no);
        if (nb == 0) {
            continue;
        }

        AlignedTable<uint8_t> flat_codes(nb * code_size);
        memset(flat_codes.get(), 0, nb * code_size);

        InvertedLists::ScopedCodes orig_codes(orig.invlists, list_no);
        for (size_t i = 0; i < nb; i++) {
            const uint8_t* orig_code = orig_codes.get() + i * orig.code_size;
            uint8_t* fs_code = flat_codes.get() + i * code_size;

            for (size_t j = 0; j < static_cast<size_t>(d); j++) {
                const size_t orig_byte_idx = j / 8;
                const size_t orig_bit_offset = j % 8;
                const bool bit_value =
                        (orig_code[orig_byte_idx] >> orig_bit_offset) & 1;
                if (bit_value) {
                    rabitq_utils::set_bit_fastscan(fs_code, j);
                }
            }

            memcpy(fs_code + bit_pattern_size,
                   orig_code + bit_pattern_size,
                   storage_size);
        }

        std::unique_ptr<CodePacker> packer(get_CodePacker());
        const size_t nb2 = roundup(nb, bbs);
        AlignedTable<uint8_t> block_codes(nb2 / bbs * packer->block_size);
        memset(block_codes.get(), 0, block_codes.size());

        for (size_t i = 0; i < nb; i++) {
            packer->pack_1(
                    flat_codes.get() + i * code_size, i, block_codes.get());
        }

        invlists->add_entries(
                list_no,
                nb,
                InvertedLists::ScopedIds(orig.invlists, list_no).get(),
                block_codes.get());
    }

    orig_invlists = orig.invlists;
}

size_t IndexIVFRaBitQFastScan::compute_per_vector_storage_size() const {
    return rabitq_utils::compute_per_vector_storage_size(rabitq.nb_bits, d);
}

size_t IndexIVFRaBitQFastScan::fast_scan_code_size() const {
    return (d + 7) / 8;
}

size_t IndexIVFRaBitQFastScan::code_packing_stride() const {
    // Use code_size as stride to skip embedded factor data during packing
    return code_size;
}

CodePacker* IndexIVFRaBitQFastScan::get_CodePacker() const {
    return new CodePackerRaBitQ(M2, bbs, compute_per_vector_storage_size());
}

/*********************************************************
 * postprocess_packed_codes: write auxiliary data into blocks
 *********************************************************/

void IndexIVFRaBitQFastScan::postprocess_packed_codes(
        idx_t list_no,
        size_t list_offset,
        size_t n_added,
        const uint8_t* flat_codes) {
    auto* bil = dynamic_cast<BlockInvertedLists*>(invlists);
    FAISS_THROW_IF_NOT(bil);

    uint8_t* block_data = bil->codes[list_no].data();
    const size_t storage_size = compute_per_vector_storage_size();
    const size_t bit_pattern_size = (d + 7) / 8;
    const size_t packed_block_size = ((M2 + 1) / 2) * bbs;
    const size_t full_block_size = get_block_stride();

    for (size_t i = 0; i < n_added; i++) {
        const uint8_t* src = flat_codes + i * code_size + bit_pattern_size;
        uint8_t* dst = rabitq_utils::get_block_aux_ptr(
                block_data,
                list_offset + i,
                bbs,
                packed_block_size,
                full_block_size,
                storage_size);
        memcpy(dst, src, storage_size);
    }
}

/*********************************************************
 * train_encoder
 *********************************************************/

void IndexIVFRaBitQFastScan::train_encoder(
        idx_t n,
        const float* x,
        const idx_t* assign) {
    FAISS_THROW_IF_NOT(n > 0);
    FAISS_THROW_IF_NOT(x);
    FAISS_THROW_IF_MSG(
            assign == nullptr && by_residual,
            "assign is required when by_residual is set");

    rabitq.train(n, x);
    is_trained = true;
    init_code_packer();
}

void IndexIVFRaBitQFastScan::encode_vectors(
        idx_t n,
        const float* x,
        const idx_t* list_nos,
        uint8_t* codes,
        bool include_listnos) const {
    FAISS_THROW_IF_NOT(n > 0);
    FAISS_THROW_IF_NOT(x);
    FAISS_THROW_IF_NOT(list_nos);
    FAISS_THROW_IF_NOT(codes);
    FAISS_THROW_IF_NOT(is_trained);

    size_t coarse_size = include_listnos ? coarse_code_size() : 0;
    size_t total_code_size = code_size + coarse_size;
    memset(codes, 0, total_code_size * n);

    const size_t ex_bits = rabitq.nb_bits - 1;

#pragma omp parallel if (n > 1000)
    {
        std::vector<float> centroid(d);

#pragma omp for
        for (idx_t i = 0; i < n; i++) {
            int64_t list_no = list_nos[i];

            if (list_no >= 0) {
                const float* xi = x + i * d;
                uint8_t* code_out = codes + i * total_code_size;
                uint8_t* fastscan_code = code_out + coarse_size;

                // Reconstruct centroid for residual computation
                quantizer->reconstruct(list_no, centroid.data());

                const size_t bit_pattern_size = (d + 7) / 8;

                // Pack sign bits directly into FastScan format (inline)
                for (size_t j = 0; j < static_cast<size_t>(d); j++) {
                    const float or_minus_c = xi[j] - centroid[j];
                    if (or_minus_c > 0.0f) {
                        rabitq_utils::set_bit_fastscan(fastscan_code, j);
                    }
                }

                // Compute factors (with or without f_error depending on mode)
                SignBitFactorsWithError factors =
                        rabitq_utils::compute_vector_factors(
                                xi,
                                d,
                                centroid.data(),
                                rabitq.metric_type,
                                ex_bits > 0);

                if (ex_bits == 0) {
                    // 1-bit: store only SignBitFactors (8 bytes)
                    memcpy(fastscan_code + bit_pattern_size,
                           &factors,
                           sizeof(SignBitFactors));
                } else {
                    // Multi-bit: store full SignBitFactorsWithError (12 bytes)
                    memcpy(fastscan_code + bit_pattern_size,
                           &factors,
                           sizeof(SignBitFactorsWithError));

                    // Compute residual (needed for quantize_ex_bits)
                    std::vector<float> residual(d);
                    for (size_t j = 0; j < static_cast<size_t>(d); j++) {
                        residual[j] = xi[j] - centroid[j];
                    }

                    // Quantize ex-bits
                    const size_t ex_code_size = (d * ex_bits + 7) / 8;
                    uint8_t* ex_code = fastscan_code + bit_pattern_size +
                            sizeof(SignBitFactorsWithError);
                    ExtraBitsFactors ex_factors_temp;

                    rabitq_multibit::quantize_ex_bits(
                            residual.data(),
                            d,
                            rabitq.nb_bits,
                            ex_code,
                            ex_factors_temp,
                            rabitq.metric_type,
                            centroid.data());

                    memcpy(ex_code + ex_code_size,
                           &ex_factors_temp,
                           sizeof(ExtraBitsFactors));
                }

                // Include coarse codes if requested
                if (include_listnos) {
                    encode_listno(list_no, code_out);
                }
            }
        }
    }
}

bool IndexIVFRaBitQFastScan::lookup_table_is_3d() const {
    return true;
}

// Computes lookup table for residual vectors in RaBitQ FastScan format
void IndexIVFRaBitQFastScan::compute_residual_LUT(
        const float* query,
        idx_t centroid_id,
        QueryFactorsData& query_factors,
        float* lut_out,
        uint8_t qb_param,
        bool centered_param,
        std::vector<float>& rotated_q,
        std::vector<float>& centroid_buf,
        std::vector<uint8_t>& rotated_qq,
        float* rotated_q_out) const {
    const size_t d_val = static_cast<size_t>(d);
    FAISS_THROW_IF_NOT(d_val > 0);
    rotated_q.resize(d_val);
    centroid_buf.resize(d_val);
    rotated_qq.resize(d_val);

    // Compute residual
    quantizer->reconstruct(centroid_id, centroid_buf.data());
    for (size_t i = 0; i < d_val; i++) {
        rotated_q[i] = query[i] - centroid_buf[i];
    }

    // Keep the caller's rotated_q capacity across the assignment below, so a
    // reused QueryFactorsData does not reallocate on every call.
    std::vector<float> rotated_q_keep = std::move(query_factors.rotated_q);
    query_factors = rabitq_utils::compute_query_factors(
            rotated_q.data(),
            d_val,
            nullptr,
            qb_param,
            centered_param,
            metric_type,
            rotated_q,
            rotated_qq);

    if (metric_type == MetricType::METRIC_INNER_PRODUCT) {
        query_factors.qr_norm_L2sqr = fvec_norm_L2sqr(query, d_val);
        query_factors.q_dot_c =
                fvec_inner_product(query, centroid_buf.data(), d_val);
    }

    if (rabitq.nb_bits > 1) {
        if (rotated_q_out != nullptr) {
            std::copy(rotated_q.begin(), rotated_q.end(), rotated_q_out);
        } else {
            rotated_q_keep.assign(rotated_q.begin(), rotated_q.end());
            query_factors.rotated_q = std::move(rotated_q_keep);
        }
    }

    // Build LUT using branchless subset-sum construction
    const size_t d_sz = d_val;

    if (centered_param) {
        const float mcv = static_cast<float>((1 << qb_param) - 1);

        for (size_t m = 0; m < M; m++) {
            const size_t ds = m * 4;
            float* out = lut_out + m * 16;

            float base = 0.0f;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (ds + 0 < d_sz) {
                float q = rotated_qq[ds + 0];
                base += q;
                v0 = mcv - 2.0f * q;
            }
            if (ds + 1 < d_sz) {
                float q = rotated_qq[ds + 1];
                base += q;
                v1 = mcv - 2.0f * q;
            }
            if (ds + 2 < d_sz) {
                float q = rotated_qq[ds + 2];
                base += q;
                v2 = mcv - 2.0f * q;
            }
            if (ds + 3 < d_sz) {
                float q = rotated_qq[ds + 3];
                base += q;
                v3 = mcv - 2.0f * q;
            }

            write_subset_sum_lut(out, base, v0, v1, v2, v3);
        }
    } else {
        const float c1 = query_factors.c1;
        const float c2 = query_factors.c2;

        for (size_t m = 0; m < M; m++) {
            const size_t ds = m * 4;
            float* out = lut_out + m * 16;

            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (ds + 0 < d_sz) {
                v0 = c1 * rotated_qq[ds + 0] + c2;
            }
            if (ds + 1 < d_sz) {
                v1 = c1 * rotated_qq[ds + 1] + c2;
            }
            if (ds + 2 < d_sz) {
                v2 = c1 * rotated_qq[ds + 2] + c2;
            }
            if (ds + 3 < d_sz) {
                v3 = c1 * rotated_qq[ds + 3] + c2;
            }

            write_subset_sum_lut(out, 0.0f, v0, v1, v2, v3);
        }
    }
}

void IndexIVFRaBitQFastScan::search_preassigned(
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
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_MSG(
            store_pairs, "store_pairs not supported for RaBitQFastScan");
    FAISS_THROW_IF_MSG(stats, "stats not supported for this index");

    size_t cur_nprobe = this->nprobe;
    uint8_t used_qb = qb;
    bool used_centered = centered;
    if (params) {
        FAISS_THROW_IF_NOT(params->max_codes == 0);
        cur_nprobe = params->nprobe;
        if (auto rparams =
                    dynamic_cast<const IVFRaBitQSearchParameters*>(params)) {
            used_qb = rparams->qb;
            used_centered = rparams->centered;
        }
    }

    // Fused L1D-streaming list-major fast path for 1-bit non-centered L2:
    // eliminates the O(n * nprobe * M2 * 16) DRAM dis_tables (~49 MB) and
    // query_factors_storage (~3 MB) allocations completely. Instead, each
    // inverted list is visited ONCE across up to 12 queries at a time:
    // centroid is loaded 1x per list, 12-query uint8 LUTs (~18 KB) are built
    // on-the-fly in L1D, and scanned with QBS 0x3333 (512-bit on Zen 5).
    const bool any_early_term = params &&
            (params->sel != nullptr || params->max_codes != 0 ||
             params->max_lists_num != 0 || params->ensure_topk_full);
    if (this->implem == 0 && rabitq.nb_bits == 1 && !used_centered &&
        metric_type == MetricType::METRIC_L2 && bbs == 32 && by_residual &&
        (skip & 16) == 0 && !any_early_term && k > 0 && k <= 256 && n >= 1 &&
        ntotal < (size_t(1) << 32) &&
        compute_per_vector_storage_size() == sizeof(SignBitFactors)) {
        const size_t n_sz = static_cast<size_t>(n);
        const size_t k_sz = static_cast<size_t>(k);
        const size_t d_sz = static_cast<size_t>(d);
        const size_t nprobe_sz = cur_nprobe;
        const size_t dim12_2 = 16 * M2;
        const size_t packed_block_size = ((M2 + 1) / 2) * bbs;
        const size_t block_stride = get_block_stride();
        const float inv_d_sqrt = 1.0f / std::sqrt(static_cast<float>(d_sz));
        const uint8_t max_code = static_cast<uint8_t>((1u << used_qb) - 1u);
        const IndexFlat* flat_q = dynamic_cast<const IndexFlat*>(quantizer);

        std::vector<idx_t> assign_buf;
        std::vector<float> cdis_buf;
        const idx_t* assign_ptr = assign;
        const float* cdis_ptr = centroid_dis;
        if (assign_ptr == nullptr) {
            assign_buf.resize(n_sz * nprobe_sz);
            cdis_buf.resize(n_sz * nprobe_sz);
            quantizer->search(
                    n,
                    x,
                    nprobe_sz,
                    cdis_buf.data(),
                    assign_buf.data(),
                    params ? params->quantizer_params : nullptr);
            assign_ptr = assign_buf.data();
            cdis_ptr = cdis_buf.data();
        }

        // Counting-sort (list_no -> (qno, cdis)) into CSR in O(n*nprobe + nlist)
        struct CsEntry {
            int qno;
            float cdis;
        };
        std::vector<uint32_t> list_counts(nlist, 0);
        size_t total_valid = 0;
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t* q_ids = assign_ptr + q * nprobe_sz;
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
        std::vector<CsEntry> csr_entries(total_valid);
        std::vector<uint32_t> write_pos = list_offsets;
        for (size_t q = 0; q < n_sz; ++q) {
            const idx_t* q_ids = assign_ptr + q * nprobe_sz;
            const float* q_cd = cdis_ptr ? (cdis_ptr + q * nprobe_sz) : nullptr;
            for (size_t r = 0; r < nprobe_sz; ++r) {
                const idx_t lno = q_ids[r];
                if (lno >= 0 && static_cast<size_t>(lno) < nlist) {
                    csr_entries[write_pos[static_cast<size_t>(lno)]++] = {
                            static_cast<int>(q), q_cd ? q_cd[r] : -1.0f};
                }
            }
        }

        struct ActiveList {
            size_t list_no;
            size_t list_size;
            uint32_t start;
            uint32_t end;
            uint64_t work;
        };
        std::vector<ActiveList> active_lists;
        active_lists.reserve(nlist);
        const uint32_t kMaxQueriesPerTask = (omp_get_max_threads() > 1)
                ? 24u
                : std::numeric_limits<uint32_t>::max();
        for (size_t l = 0; l < nlist; ++l) {
            const uint32_t s = list_offsets[l];
            const uint32_t e = list_offsets[l + 1];
            if (s < e) {
                const size_t ls = invlists->list_size(l);
                if (ls > 0) {
                    for (uint32_t p = s; p < e;
                         p = (e - p <= kMaxQueriesPerTask)
                                 ? e
                                 : (p + kMaxQueriesPerTask)) {
                        const uint32_t pe =
                                (e - p <= kMaxQueriesPerTask)
                                ? e
                                : (p + kMaxQueriesPerTask);
                        active_lists.push_back(
                                {l,
                                 ls,
                                 p,
                                 pe,
                                 static_cast<uint64_t>(pe - p) * ls});
                    }
                }
            }
        }
        std::sort(
                active_lists.begin(),
                active_lists.end(),
                [](const ActiveList& a, const ActiveList& b) {
                    return a.work > b.work;
                });

        const float neutral_f32 = CMax<float, idx_t>::neutral();
        std::fill(distances, distances + n_sz * k_sz, neutral_f32);
        std::fill(labels, labels + n_sz * k_sz, idx_t(-1));

        const bool use_omp =
                (omp_get_max_threads() > 1) && (active_lists.size() > 1);
        struct alignas(64) QuerySync {
            std::atomic<uint8_t> lock{0};
            std::atomic<float> thr{0.0f};
        };
        std::vector<QuerySync> qsync(use_omp ? n_sz : 0);
        if (use_omp) {
            for (size_t q = 0; q < n_sz; ++q) {
                qsync[q].thr.store(neutral_f32, std::memory_order_relaxed);
            }
        }

        const int max_qbs_batch =
                (this->qbs2 > 0 && this->qbs2 <= 12)
                ? static_cast<int>(this->qbs2)
                : 12;
        // Algebraic decomposition: dot(q - c_l, x_b) = dot(q, x_b) - dot(c_l, x_b)
        // Builds n query LUTs once instead of n * nprobe (32x fewer LUT builds!)
        // and folds dot(c_l, x_b) once per active list into temporary adj_aux.
        const bool use_algebraic_decomp =
                (n_sz * nprobe_sz >= 4 * nlist) && (used_qb >= 8) &&
                (d_sz >= 16);

        AlignedTable<uint8_t> all_q_luts;
        std::vector<float> all_q_one_a;
        std::vector<float> all_q_bias;
        std::vector<float> all_q_c34;
        if (use_algebraic_decomp) {
            all_q_luts.resize(n_sz * dim12_2);
            all_q_one_a.resize(n_sz);
            all_q_bias.resize(n_sz);
            all_q_c34.resize(n_sz);
        }

        // Centroid-clustered lock-free query-sliced path for multi-threaded
        // L3-resident indexes with high primary-centroid sharing (zero global
        // CSR sort, zero qsync spinlocks, private L1D heaps, 32x algebraic LUT
        // decomposition). When queries are uniformly spread, fall through to
        // global list-major so each list's centroid dot product runs ONCE.
        const int max_nt = omp_get_max_threads();
        const size_t est_code_bytes = (ntotal / 32 + nlist) * block_stride;
        bool use_cc_qslm = (max_nt > 1) && use_algebraic_decomp &&
                (n_sz >= static_cast<size_t>(max_nt) * 2) &&
                (est_code_bytes <= (32ULL << 20));
        std::vector<uint32_t> cc_cnt;
        if (use_cc_qslm) {
            cc_cnt.assign(nlist + 2, 0);
            for (size_t q = 0; q < n_sz; ++q) {
                const idx_t c0 = assign_ptr[q * nprobe_sz];
                const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
                        ? static_cast<size_t>(c0) + 1
                        : 0;
                cc_cnt[b + 1]++;
            }
            size_t n_unique_c0 = 0;
            for (size_t b = 1; b <= nlist; ++b) {
                if (cc_cnt[b + 1] > 0) {
                    n_unique_c0++;
                }
            }
            use_cc_qslm = (n_unique_c0 > 0 && n_sz * 2 >= n_unique_c0 * 5);
        }
        if (use_cc_qslm) {
            std::vector<idx_t> q_ord(n_sz);
            {
                for (size_t b = 0; b <= nlist; ++b) {
                    cc_cnt[b + 1] += cc_cnt[b];
                }
                std::vector<uint32_t> pos(
                        cc_cnt.begin(), cc_cnt.begin() + nlist + 1);
                for (size_t q = 0; q < n_sz; ++q) {
                    const idx_t c0 = assign_ptr[q * nprobe_sz];
                    const size_t b = (c0 >= 0 && static_cast<size_t>(c0) < nlist)
                            ? static_cast<size_t>(c0) + 1
                            : 0;
                    q_ord[pos[b]++] = static_cast<idx_t>(q);
                }
                if (nprobe_sz >= 2) {
                    for (size_t b = 1; b <= nlist; ++b) {
                        const uint32_t s = cc_cnt[b];
                        const uint32_t e = cc_cnt[b + 1];
                        if (e - s > 1) {
                            std::sort(
                                    q_ord.begin() + s,
                                    q_ord.begin() + e,
                                    [&](idx_t a, idx_t c) {
                                        return assign_ptr[static_cast<size_t>(
                                                                  a) *
                                                                  nprobe_sz +
                                                          1] <
                                                assign_ptr[static_cast<size_t>(
                                                                   c) *
                                                                   nprobe_sz +
                                                           1];
                                    });
                        }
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
                static thread_local std::vector<float> tls_centroid;
                static thread_local std::vector<uint8_t> tls_rqq;
                static thread_local AlignedTable<uint8_t> tls_c_lut;
                static thread_local std::vector<uint16_t> tls_c_u16;
                static thread_local std::vector<float> tls_adj_aux;
                static thread_local std::vector<uint32_t> l_counts;
                static thread_local std::vector<uint32_t> l_offsets;
                static thread_local std::vector<uint32_t> l_write;
                static thread_local std::vector<uint32_t> active_lids;
                struct LocalCsEntry {
                    int lu_q;
                    float cdis;
                };
                static thread_local std::vector<LocalCsEntry> local_csr;
                static thread_local std::vector<float> loc_dis;
                static thread_local std::vector<idx_t> loc_ids;
                static thread_local std::vector<float> local_h_dis;
                static thread_local std::vector<uint32_t> local_h_pos;
                static thread_local std::vector<uint32_t> local_n_pushed;
                static thread_local std::vector<float> batch_one_a;
                static thread_local std::vector<float> batch_bias;
                static thread_local std::vector<float> batch_c34;
                static thread_local std::vector<float> batch_qr_l2;
                static thread_local std::vector<const uint8_t*> batch_luts;
                static thread_local std::vector<std::pair<float, idx_t>>
                        resolved_hits;

                if (tls_centroid.size() < d_sz) {
                    tls_centroid.resize(d_sz);
                }
                if (tls_rqq.size() < d_sz) {
                    tls_rqq.resize(d_sz);
                }
                tls_c_lut.keep_capacity = true;
                tls_c_lut.resize(dim12_2);
                if (l_counts.size() < nlist) {
                    l_counts.assign(nlist, 0);
                    l_offsets.resize(nlist);
                    l_write.resize(nlist);
                }
                const size_t mb = static_cast<size_t>(max_qbs_batch);
                if (local_h_dis.size() < mb * k_sz) {
                    local_h_dis.resize(mb * k_sz);
                    local_h_pos.resize(mb * k_sz);
                }
                if (local_n_pushed.size() < mb) {
                    local_n_pushed.resize(mb);
                    batch_one_a.resize(mb);
                    batch_bias.resize(mb);
                    batch_c34.resize(mb);
                    batch_qr_l2.resize(mb);
                    batch_luts.resize(mb);
                }
                if (resolved_hits.size() < k_sz) {
                    resolved_hits.resize(k_sz);
                }

                with_selected_simd_levels<rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                        [&]<SIMDLevel SL>() {
                            auto build_vec_lut = [&](const float* vec,
                                                     uint8_t max_c,
                                                     uint8_t* rqq_buf,
                                                     uint8_t* lut_dst,
                                                     float& one_a_out,
                                                     float& bias_out,
                                                     float& c34_out) {
                                float v_min = vec[0];
                                float v_max = vec[0];
                                for (size_t i = 1; i < d_sz; ++i) {
                                    const float v = vec[i];
                                    if (v < v_min) {
                                        v_min = v;
                                    }
                                    if (v > v_max) {
                                        v_max = v;
                                    }
                                }
                                const float delta = (v_max - v_min) / max_c;
                                const float c1 = 2.0f * delta * inv_d_sqrt;
                                const float c2 = 2.0f * v_min * inv_d_sqrt;
                                size_t sum_qq = 0;
                                float b_j = 0.0f;
                                float span_j = 0.0f;
                                float max_sp_j = -HUGE_VAL;
                                if (delta <= 0.0f) {
                                    std::memset(rqq_buf, 0, d_sz);
                                    rabitq::rabitq_fs_minmax_span<SL>(
                                            rqq_buf,
                                            d_sz,
                                            M,
                                            c1,
                                            c2,
                                            b_j,
                                            span_j,
                                            max_sp_j);
                                } else {
                                    rabitq::quantize_and_minmax_span_fs<SL>(
                                            vec,
                                            d_sz,
                                            M,
                                            v_min,
                                            1.0f / delta,
                                            max_c,
                                            c1,
                                            c2,
                                            rqq_buf,
                                            sum_qq,
                                            b_j,
                                            span_j,
                                            max_sp_j);
                                }
                                const float a_j =
                                        quantize_lut::fastscan_lut_scale(
                                                max_sp_j, span_j, M);
                                rabitq::rabitq_fs_build_lut_u8<SL>(
                                        rqq_buf, d_sz, M, c1, c2, a_j, lut_dst);
                                if (M2 > M) {
                                    std::memset(
                                            lut_dst + M * 16,
                                            0,
                                            (M2 - M) * 16);
                                }
                                one_a_out = 1.0f / a_j;
                                bias_out = b_j;
                                c34_out = inv_d_sqrt *
                                        (delta * sum_qq + d_sz * v_min);
                            };

#pragma omp for schedule(static)
                            for (int64_t q = 0; q < n; ++q) {
                                build_vec_lut(
                                        x + static_cast<size_t>(q) * d_sz,
                                        max_code,
                                        tls_rqq.data(),
                                        all_q_luts.get() +
                                                static_cast<size_t>(q) *
                                                        dim12_2,
                                        all_q_one_a[q],
                                        all_q_bias[q],
                                        all_q_c34[q]);
                            }

#pragma omp for schedule(dynamic, 1)
                            for (int64_t ch = 0;
                                 ch < static_cast<int64_t>(n_chunks);
                                 ++ch) {
                                const size_t q_beg =
                                        static_cast<size_t>(ch) * kChunkQ;
                                const size_t q_end =
                                        std::min(n_sz, q_beg + kChunkQ);
                                const size_t nq_c = q_end - q_beg;

                                if (loc_dis.size() < nq_c * k_sz) {
                                    loc_dis.resize(nq_c * k_sz);
                                    loc_ids.resize(nq_c * k_sz);
                                }
                                std::fill(
                                        loc_dis.data(),
                                        loc_dis.data() + nq_c * k_sz,
                                        neutral_f32);
                                std::fill(
                                        loc_ids.data(),
                                        loc_ids.data() + nq_c * k_sz,
                                        idx_t(-1));

                                active_lids.clear();
                                size_t n_valid = 0;
                                for (size_t u = 0; u < nq_c; ++u) {
                                    const size_t qno = static_cast<size_t>(
                                            q_ord[q_beg + u]);
                                    const idx_t* q_ids =
                                            assign_ptr + qno * nprobe_sz;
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
                                    const size_t qno = static_cast<size_t>(
                                            q_ord[q_beg + u]);
                                    const idx_t* q_ids =
                                            assign_ptr + qno * nprobe_sz;
                                    const float* q_cd = cdis_ptr
                                            ? (cdis_ptr + qno * nprobe_sz)
                                            : nullptr;
                                    for (size_t r = 0; r < nprobe_sz; ++r) {
                                        const idx_t lno = q_ids[r];
                                        if (lno >= 0 &&
                                            static_cast<size_t>(lno) < nlist) {
                                            local_csr[l_write[static_cast<
                                                    size_t>(lno)]++] = {
                                                    static_cast<int>(u),
                                                    q_cd ? q_cd[r] : -1.0f};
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
                                    InvertedLists::ScopedCodes codes(
                                            invlists, lu);
                                    InvertedLists::ScopedIds ids(invlists, lu);
                                    const uint8_t* codes_ptr = codes.get();
                                    const idx_t* ids_ptr = ids.get();

                                    const float* c_ptr;
                                    if (flat_q != nullptr) {
                                        c_ptr = flat_q->get_xb() +
                                                static_cast<size_t>(lu) * d_sz;
                                    } else {
                                        quantizer->reconstruct(
                                                lu, tls_centroid.data());
                                        c_ptr = tls_centroid.data();
                                    }

                                    nlist_visited++;
                                    ndis += static_cast<size_t>(cnt_l) * ls;

                                    float c_one_a = 0.0f, c_bias = 0.0f,
                                          c_c34 = 0.0f;
                                    build_vec_lut(
                                            c_ptr,
                                            255,
                                            tls_rqq.data(),
                                            tls_c_lut.get(),
                                            c_one_a,
                                            c_bias,
                                            c_c34);
                                    if (tls_c_u16.size() < ls) {
                                        tls_c_u16.resize(ls);
                                    }
                                    if (tls_adj_aux.size() < 2 * ls) {
                                        tls_adj_aux.resize(2 * ls);
                                    }
                                    pq4_scan_1q_u16_list(
                                            ls,
                                            static_cast<int>(M2),
                                            codes_ptr,
                                            tls_c_lut.get(),
                                            block_stride,
                                            tls_c_u16.data());
                                    const size_t nblk = (ls + 31) / 32;
                                    for (size_t blk = 0; blk < nblk; ++blk) {
                                        const size_t j0 = blk * 32;
                                        const size_t nr =
                                                std::min<size_t>(32, ls - j0);
                                        const float* facs =
                                                reinterpret_cast<const float*>(
                                                        codes_ptr +
                                                        blk * block_stride +
                                                        packed_block_size);
                                        for (size_t jj = 0; jj < nr; ++jj) {
                                            const float c_dot =
                                                    static_cast<float>(
                                                            tls_c_u16[j0 + jj]) *
                                                            c_one_a +
                                                    c_bias - c_c34;
                                            tls_adj_aux[2 * (j0 + jj) + 0] =
                                                    facs[2 * jj + 0] +
                                                    2.0f * facs[2 * jj + 1] *
                                                            c_dot;
                                            tls_adj_aux[2 * (j0 + jj) + 1] =
                                                    facs[2 * jj + 1];
                                        }
                                    }
                                    const float* flat_aux_ptr =
                                            tls_adj_aux.data();

                                    for (uint32_t p0 = s; p0 < e;
                                         p0 += static_cast<uint32_t>(
                                                 max_qbs_batch)) {
                                        const uint32_t p1 = std::min(
                                                e,
                                                p0 +
                                                        static_cast<uint32_t>(
                                                                max_qbs_batch));
                                        const int nc =
                                                static_cast<int>(p1 - p0);
                                        for (int lq = 0; lq < nc; ++lq) {
                                            const LocalCsEntry& ce =
                                                    local_csr[p0 + lq];
                                            const size_t lu_q =
                                                    static_cast<size_t>(
                                                            ce.lu_q);
                                            const size_t qno =
                                                    static_cast<size_t>(
                                                            q_ord[q_beg +
                                                                  lu_q]);
                                            const float* xi = x + qno * d_sz;
                                            batch_luts[lq] = all_q_luts.get() +
                                                    qno * dim12_2;
                                            batch_one_a[lq] = all_q_one_a[qno];
                                            batch_bias[lq] = all_q_bias[qno];
                                            batch_c34[lq] = all_q_c34[qno];
                                            batch_qr_l2[lq] = (ce.cdis >= 0.0f)
                                                    ? ce.cdis
                                                    : fvec_L2sqr(
                                                              xi, c_ptr, d_sz);
                                            local_h_dis[lq * k_sz] =
                                                    loc_dis[lu_q * k_sz];
                                            local_n_pushed[lq] = 0;
                                        }

                                        pq4_scan_list_major_rabitq1_l2_ptrs(
                                                nc,
                                                ls,
                                                static_cast<int>(M2),
                                                codes_ptr,
                                                batch_luts.data(),
                                                packed_block_size,
                                                block_stride,
                                                batch_one_a.data(),
                                                batch_bias.data(),
                                                batch_c34.data(),
                                                batch_qr_l2.data(),
                                                static_cast<int>(k),
                                                local_h_dis.data(),
                                                local_h_pos.data(),
                                                local_n_pushed.data(),
                                                flat_aux_ptr);

                                        for (int lq = 0; lq < nc; ++lq) {
                                            if (local_n_pushed[lq] == 0) {
                                                continue;
                                            }
                                            const float* hd =
                                                    local_h_dis.data() +
                                                    lq * k_sz;
                                            const uint32_t* hp =
                                                    local_h_pos.data() +
                                                    lq * k_sz;
                                            size_t nreal = 0;
                                            for (size_t j = 0; j < k_sz; ++j) {
                                                if (hp[j] !=
                                                    std::numeric_limits<
                                                            uint32_t>::max()) {
                                                    const idx_t rid =
                                                            ids_ptr[hp[j]];
                                                    if (rid >= 0) {
                                                        resolved_hits[nreal++] =
                                                                {hd[j], rid};
                                                    }
                                                }
                                            }
                                            if (nreal == 0) {
                                                continue;
                                            }
                                            const size_t lu_q =
                                                    static_cast<size_t>(
                                                            local_csr[p0 + lq]
                                                                    .lu_q);
                                            float* g_dis =
                                                    loc_dis.data() +
                                                    lu_q * k_sz;
                                            idx_t* g_ids =
                                                    loc_ids.data() +
                                                    lu_q * k_sz;
                                            for (size_t j = 0; j < nreal; ++j) {
                                                if (resolved_hits[j].first <
                                                    g_dis[0]) {
                                                    heap_replace_top<
                                                            CMax<float, idx_t>>(
                                                            k_sz,
                                                            g_dis,
                                                            g_ids,
                                                            resolved_hits[j]
                                                                    .first,
                                                            resolved_hits[j]
                                                                    .second);
                                                }
                                            }
                                        }
                                    }
                                }

                                for (size_t u = 0; u < nq_c; ++u) {
                                    const size_t qno = static_cast<size_t>(
                                            q_ord[q_beg + u]);
                                    float* g_dis = loc_dis.data() + u * k_sz;
                                    idx_t* g_ids = loc_ids.data() + u * k_sz;
                                    heap_reorder<CMax<float, idx_t>>(
                                            k_sz, g_dis, g_ids);
                                    std::memcpy(
                                            distances + qno * k_sz,
                                            g_dis,
                                            sizeof(float) * k_sz);
                                    std::memcpy(
                                            labels + qno * k_sz,
                                            g_ids,
                                            sizeof(idx_t) * k_sz);
                                }
                            }
                        });
            }
            add_search_stats(n, nlist_visited, ndis);
            return;
        }

        // Lock-free query-major algebraic path for !high_centroid_sharing:
        // computes each query LUT and each active list's centroid adjustment
        // ONCE in a single parallel region (no duplicate build_vec_lut per
        // task, no CSR sort, no qsync spinlocks, no resolved_hits staging).
        if (use_omp && use_algebraic_decomp && ntotal <= (1ULL << 20)) {
            static thread_local std::vector<size_t> tls_list_aux_ofs;
            static thread_local std::vector<idx_t> tls_active_lids;
            static thread_local std::vector<float> tls_all_adj_aux;

            const size_t kNoList = std::numeric_limits<size_t>::max();
            const size_t kEmptyList = kNoList - 1;
            tls_list_aux_ofs.assign(nlist, kNoList);
            tls_active_lids.clear();
            size_t total_aux_vecs = 0;
            for (size_t q = 0; q < n_sz; ++q) {
                const idx_t* q_ids = assign_ptr + q * nprobe_sz;
                for (size_t r = 0; r < nprobe_sz; ++r) {
                    const idx_t l = q_ids[r];
                    if (l >= 0 && static_cast<size_t>(l) < nlist) {
                        const size_t lu = static_cast<size_t>(l);
                        if (tls_list_aux_ofs[lu] == kNoList) {
                            const size_t ls = invlists->list_size(lu);
                            if (ls > 0) {
                                tls_list_aux_ofs[lu] = total_aux_vecs;
                                tls_active_lids.push_back(l);
                                total_aux_vecs += ls;
                            } else {
                                tls_list_aux_ofs[lu] = kEmptyList;
                            }
                        }
                    }
                }
            }
            if (tls_all_adj_aux.size() < 2 * total_aux_vecs) {
                tls_all_adj_aux.resize(2 * total_aux_vecs);
            }

            // Extract raw pointers/sizes BEFORE #pragma omp parallel.
            const size_t* list_aux_ofs_ptr = tls_list_aux_ofs.data();
            const idx_t* active_lids_ptr = tls_active_lids.data();
            const size_t n_active_lids = tls_active_lids.size();
            float* all_adj_aux_ptr = tls_all_adj_aux.data();
            uint8_t* all_q_luts_ptr = all_q_luts.get();
            float* all_q_one_a_ptr = all_q_one_a.data();
            float* all_q_bias_ptr = all_q_bias.data();
            float* all_q_c34_ptr = all_q_c34.data();

            size_t ndis = 0;
            size_t nlist_visited = 0;

#pragma omp parallel num_threads(max_nt) reduction(+ : ndis, nlist_visited)
            {
                static thread_local std::vector<float> tls_centroid;
                static thread_local std::vector<uint8_t> tls_rqq;
                static thread_local AlignedTable<uint8_t> tls_c_lut;
                static thread_local std::vector<uint16_t> tls_c_u16;
                static thread_local std::vector<float> loc_dis;
                static thread_local std::vector<idx_t> loc_ids;

                if (tls_centroid.size() < d_sz) {
                    tls_centroid.resize(d_sz);
                }
                if (tls_rqq.size() < d_sz) {
                    tls_rqq.resize(d_sz);
                }
                tls_c_lut.keep_capacity = true;
                tls_c_lut.resize(dim12_2);
                if (loc_dis.size() < k_sz) {
                    loc_dis.resize(k_sz);
                    loc_ids.resize(k_sz);
                }

                with_selected_simd_levels<rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                        [&]<SIMDLevel SL>() {
                            auto build_vec_lut = [&](const float* vec,
                                                     uint8_t max_c,
                                                     uint8_t* rqq_buf,
                                                     uint8_t* lut_dst,
                                                     float& one_a_out,
                                                     float& bias_out,
                                                     float& c34_out) {
                                float v_min = vec[0];
                                float v_max = vec[0];
                                for (size_t i = 1; i < d_sz; ++i) {
                                    const float v = vec[i];
                                    if (v < v_min) {
                                        v_min = v;
                                    }
                                    if (v > v_max) {
                                        v_max = v;
                                    }
                                }
                                const float delta = (v_max - v_min) / max_c;
                                const float c1 = 2.0f * delta * inv_d_sqrt;
                                const float c2 = 2.0f * v_min * inv_d_sqrt;
                                size_t sum_qq = 0;
                                float b_j = 0.0f;
                                float span_j = 0.0f;
                                float max_sp_j = -HUGE_VAL;
                                if (delta <= 0.0f) {
                                    std::memset(rqq_buf, 0, d_sz);
                                    rabitq::rabitq_fs_minmax_span<SL>(
                                            rqq_buf,
                                            d_sz,
                                            M,
                                            c1,
                                            c2,
                                            b_j,
                                            span_j,
                                            max_sp_j);
                                } else {
                                    rabitq::quantize_and_minmax_span_fs<SL>(
                                            vec,
                                            d_sz,
                                            M,
                                            v_min,
                                            1.0f / delta,
                                            max_c,
                                            c1,
                                            c2,
                                            rqq_buf,
                                            sum_qq,
                                            b_j,
                                            span_j,
                                            max_sp_j);
                                }
                                const float a_j =
                                        quantize_lut::fastscan_lut_scale(
                                                max_sp_j, span_j, M);
                                rabitq::rabitq_fs_build_lut_u8<SL>(
                                        rqq_buf,
                                        d_sz,
                                        M,
                                        c1,
                                        c2,
                                        a_j,
                                        lut_dst);
                                if (M2 > M) {
                                    std::memset(
                                            lut_dst + M * 16,
                                            0,
                                            (M2 - M) * 16);
                                }
                                one_a_out = 1.0f / a_j;
                                bias_out = b_j;
                                c34_out = inv_d_sqrt *
                                        (delta * sum_qq + d_sz * v_min);
                            };

#pragma omp for schedule(static) nowait
                            for (int64_t q = 0; q < n; ++q) {
                                build_vec_lut(
                                        x + static_cast<size_t>(q) * d_sz,
                                        max_code,
                                        tls_rqq.data(),
                                        all_q_luts_ptr +
                                                static_cast<size_t>(q) *
                                                        dim12_2,
                                        all_q_one_a_ptr[q],
                                        all_q_bias_ptr[q],
                                        all_q_c34_ptr[q]);
                            }

#pragma omp for schedule(dynamic, 4)
                            for (int64_t ai = 0;
                                 ai < static_cast<int64_t>(n_active_lids);
                                 ++ai) {
                                const idx_t l = active_lids_ptr[ai];
                                const size_t lu = static_cast<size_t>(l);
                                const size_t ls = invlists->list_size(lu);
                                InvertedLists::ScopedCodes codes(invlists, lu);
                                const uint8_t* codes_ptr = codes.get();

                                const float* c_ptr;
                                if (flat_q != nullptr) {
                                    c_ptr = flat_q->get_xb() + lu * d_sz;
                                } else {
                                    quantizer->reconstruct(
                                            lu, tls_centroid.data());
                                    c_ptr = tls_centroid.data();
                                }

                                float c_one_a = 0.0f, c_bias = 0.0f,
                                      c_c34 = 0.0f;
                                build_vec_lut(
                                        c_ptr,
                                        255,
                                        tls_rqq.data(),
                                        tls_c_lut.get(),
                                        c_one_a,
                                        c_bias,
                                        c_c34);
                                if (tls_c_u16.size() < ls) {
                                    tls_c_u16.resize(ls);
                                }
                                pq4_scan_1q_u16_list(
                                        ls,
                                        static_cast<int>(M2),
                                        codes_ptr,
                                        tls_c_lut.get(),
                                        block_stride,
                                        tls_c_u16.data());
                                float* adj_dst = all_adj_aux_ptr +
                                        2 * list_aux_ofs_ptr[lu];
                                const size_t nblk = (ls + 31) / 32;
                                for (size_t blk = 0; blk < nblk; ++blk) {
                                    const size_t j0 = blk * 32;
                                    const size_t nr =
                                            std::min<size_t>(32, ls - j0);
                                    const float* facs =
                                            reinterpret_cast<const float*>(
                                                    codes_ptr +
                                                    blk * block_stride +
                                                    packed_block_size);
                                    for (size_t jj = 0; jj < nr; ++jj) {
                                        const float c_dot =
                                                static_cast<float>(
                                                        tls_c_u16[j0 + jj]) *
                                                        c_one_a +
                                                c_bias - c_c34;
                                        adj_dst[2 * (j0 + jj) + 0] =
                                                facs[2 * jj + 0] +
                                                2.0f * facs[2 * jj + 1] * c_dot;
                                        adj_dst[2 * (j0 + jj) + 1] =
                                                facs[2 * jj + 1];
                                    }
                                }
                                nlist_visited++;
                            }

                            const auto* bil = dynamic_cast<
                                    const BlockInvertedLists*>(invlists);
                            with_simd_level([&]<SIMDLevel FSL>() {
#pragma omp for schedule(dynamic, 4)
                                for (int64_t q = 0; q < n; ++q) {
                                    const size_t qno = static_cast<size_t>(q);
                                    const float* xi = x + qno * d_sz;
                                    const uint8_t* q_lut =
                                            all_q_luts_ptr + qno * dim12_2;
                                    const float q_one_a = all_q_one_a_ptr[qno];
                                    const float q_bias = all_q_bias_ptr[qno];
                                    const float q_c34 = all_q_c34_ptr[qno];
                                    const idx_t* q_ids =
                                            assign_ptr + qno * nprobe_sz;
                                    const float* q_cd = cdis_ptr
                                            ? (cdis_ptr + qno * nprobe_sz)
                                            : nullptr;

                                    std::fill_n(
                                            loc_dis.data(), k_sz, neutral_f32);
                                    std::fill_n(
                                            loc_ids.data(), k_sz, idx_t(-1));

                                    for (size_t r = 0; r < nprobe_sz; ++r) {
                                        const idx_t l = q_ids[r];
                                        if (l < 0 ||
                                            static_cast<size_t>(l) >= nlist) {
                                            continue;
                                        }
                                        const size_t lu =
                                                static_cast<size_t>(l);
                                        const size_t aux_ofs =
                                                list_aux_ofs_ptr[lu];
                                        if (aux_ofs >= total_aux_vecs) {
                                            continue;
                                        }
                                        const size_t ls = bil
                                                ? bil->ids[lu].size()
                                                : invlists->list_size(lu);
                                        const uint8_t* c_ptr = bil
                                                ? bil->codes[lu].get()
                                                : invlists->get_codes(lu);
                                        const idx_t* i_ptr = bil
                                                ? bil->ids[lu].data()
                                                : invlists->get_ids(lu);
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
                                                lu,
                                                c_ptr,
                                                i_ptr};
                                        float qr_l2;
                                        if (q_cd && q_cd[r] >= 0.0f) {
                                            qr_l2 = q_cd[r];
                                        } else {
                                            const float* ctr_ptr;
                                            if (flat_q != nullptr) {
                                                ctr_ptr = flat_q->get_xb() +
                                                        lu * d_sz;
                                            } else {
                                                quantizer->reconstruct(
                                                        lu,
                                                        tls_centroid.data());
                                                ctr_ptr = tls_centroid.data();
                                            }
                                            qr_l2 = fvec_L2sqr(
                                                    xi, ctr_ptr, d_sz);
                                        }
                                        pq4_scan_single_query_rabitq1_l2_impl<
                                                FSL>(
                                                ls,
                                                static_cast<int>(M2),
                                                c_ptr,
                                                i_ptr,
                                                q_lut,
                                                packed_block_size,
                                                block_stride,
                                                q_one_a,
                                                q_bias,
                                                q_c34,
                                                qr_l2,
                                                static_cast<int>(k),
                                                loc_dis.data(),
                                                loc_ids.data(),
                                                all_adj_aux_ptr + 2 * aux_ofs);
                                        ndis += ls;
                                    }

                                    heap_reorder<CMax<float, idx_t>>(
                                            k_sz,
                                            loc_dis.data(),
                                            loc_ids.data());
                                    std::memcpy(
                                            distances + qno * k_sz,
                                            loc_dis.data(),
                                            sizeof(float) * k_sz);
                                    std::memcpy(
                                            labels + qno * k_sz,
                                            loc_ids.data(),
                                            sizeof(idx_t) * k_sz);
                                }
                            });
                        });
            }
            add_search_stats(n, nlist_visited, ndis);
            return;
        }

        size_t ndis = 0;
        size_t nlist_visited = 0;

#pragma omp parallel if (use_omp) reduction(+ : ndis, nlist_visited)
        {
            static thread_local std::vector<float> tls_rotated_q;
            static thread_local std::vector<float> tls_centroid;
            static thread_local std::vector<uint8_t> tls_rqq;
            static thread_local AlignedTable<uint8_t> tls_unpacked_lut;
            static thread_local AlignedTable<uint8_t> tls_c_lut;
            static thread_local std::vector<uint16_t> tls_c_u16;
            static thread_local std::vector<float> tls_adj_aux;

            if (tls_rotated_q.size() < d_sz) {
                tls_rotated_q.resize(d_sz);
            }
            if (tls_centroid.size() < d_sz) {
                tls_centroid.resize(d_sz);
            }
            if (tls_rqq.size() < d_sz) {
                tls_rqq.resize(d_sz);
            }
            tls_unpacked_lut.keep_capacity = true;
            if (!use_algebraic_decomp) {
                tls_unpacked_lut.resize(
                        static_cast<size_t>(max_qbs_batch) * dim12_2);
            } else {
                tls_c_lut.keep_capacity = true;
                tls_c_lut.resize(dim12_2);
            }

            std::vector<float> local_h_dis(
                    static_cast<size_t>(max_qbs_batch) * k_sz);
            std::vector<uint32_t> local_h_pos(
                    static_cast<size_t>(max_qbs_batch) * k_sz);
            std::vector<uint32_t> local_n_pushed(max_qbs_batch);
            std::vector<float> batch_one_a(max_qbs_batch);
            std::vector<float> batch_bias(max_qbs_batch);
            std::vector<float> batch_c34(max_qbs_batch);
            std::vector<float> batch_qr_l2(max_qbs_batch);
            std::vector<const uint8_t*> batch_luts(max_qbs_batch);
            std::vector<std::pair<float, idx_t>> resolved_hits(k_sz);

            with_selected_simd_levels<rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                    [&]<SIMDLevel SL>() {
                        auto build_vec_lut = [&](const float* vec,
                                                 uint8_t max_c,
                                                 uint8_t* rqq_buf,
                                                 uint8_t* lut_dst,
                                                 float& one_a_out,
                                                 float& bias_out,
                                                 float& c34_out) {
                            float v_min = vec[0];
                            float v_max = vec[0];
                            for (size_t i = 1; i < d_sz; ++i) {
                                const float v = vec[i];
                                if (v < v_min) {
                                    v_min = v;
                                }
                                if (v > v_max) {
                                    v_max = v;
                                }
                            }
                            const float delta = (v_max - v_min) / max_c;
                            const float c1 = 2.0f * delta * inv_d_sqrt;
                            const float c2 = 2.0f * v_min * inv_d_sqrt;
                            size_t sum_qq = 0;
                            float b_j = 0.0f;
                            float span_j = 0.0f;
                            float max_sp_j = -HUGE_VAL;
                            if (delta <= 0.0f) {
                                std::memset(rqq_buf, 0, d_sz);
                                rabitq::rabitq_fs_minmax_span<SL>(
                                        rqq_buf,
                                        d_sz,
                                        M,
                                        c1,
                                        c2,
                                        b_j,
                                        span_j,
                                        max_sp_j);
                            } else {
                                rabitq::quantize_and_minmax_span_fs<SL>(
                                        vec,
                                        d_sz,
                                        M,
                                        v_min,
                                        1.0f / delta,
                                        max_c,
                                        c1,
                                        c2,
                                        rqq_buf,
                                        sum_qq,
                                        b_j,
                                        span_j,
                                        max_sp_j);
                            }
                            const float a_j = quantize_lut::fastscan_lut_scale(
                                    max_sp_j, span_j, M);
                            rabitq::rabitq_fs_build_lut_u8<SL>(
                                    rqq_buf, d_sz, M, c1, c2, a_j, lut_dst);
                            if (M2 > M) {
                                std::memset(
                                        lut_dst + M * 16, 0, (M2 - M) * 16);
                            }
                            one_a_out = 1.0f / a_j;
                            bias_out = b_j;
                            c34_out = inv_d_sqrt *
                                    (delta * sum_qq + d_sz * v_min);
                        };

                        if (use_algebraic_decomp) {
#pragma omp for schedule(static)
                            for (int64_t q = 0; q < n; ++q) {
                                build_vec_lut(
                                        x + static_cast<size_t>(q) * d_sz,
                                        max_code,
                                        tls_rqq.data(),
                                        all_q_luts.get() +
                                                static_cast<size_t>(q) *
                                                        dim12_2,
                                        all_q_one_a[q],
                                        all_q_bias[q],
                                        all_q_c34[q]);
                            }
                        }

#pragma omp for schedule(dynamic, 1)
                        for (int64_t ai = 0;
                             ai < static_cast<int64_t>(active_lists.size());
                             ++ai) {
                            const ActiveList& al =
                                    active_lists[static_cast<size_t>(ai)];
                            const size_t ls = al.list_size;
                            InvertedLists::ScopedCodes codes(
                                    invlists, al.list_no);
                            InvertedLists::ScopedIds ids(invlists, al.list_no);
                            const uint8_t* codes_ptr = codes.get();
                            const idx_t* ids_ptr = ids.get();

                            const float* c_ptr;
                            if (flat_q != nullptr) {
                                c_ptr = flat_q->get_xb() + al.list_no * d_sz;
                            } else {
                                quantizer->reconstruct(
                                        al.list_no, tls_centroid.data());
                                c_ptr = tls_centroid.data();
                            }

                            nlist_visited++;
                            ndis += static_cast<size_t>(al.end - al.start) * ls;

                            const float* flat_aux_ptr = nullptr;
                            if (use_algebraic_decomp) {
                                float c_one_a = 0.0f, c_bias = 0.0f,
                                      c_c34 = 0.0f;
                                build_vec_lut(
                                        c_ptr,
                                        255,
                                        tls_rqq.data(),
                                        tls_c_lut.get(),
                                        c_one_a,
                                        c_bias,
                                        c_c34);
                                if (tls_c_u16.size() < ls) {
                                    tls_c_u16.resize(ls);
                                }
                                if (tls_adj_aux.size() < 2 * ls) {
                                    tls_adj_aux.resize(2 * ls);
                                }
                                pq4_scan_1q_u16_list(
                                        ls,
                                        static_cast<int>(M2),
                                        codes_ptr,
                                        tls_c_lut.get(),
                                        block_stride,
                                        tls_c_u16.data());
                                const size_t nblk = (ls + 31) / 32;
                                for (size_t blk = 0; blk < nblk; ++blk) {
                                    const size_t j0 = blk * 32;
                                    const size_t nr =
                                            std::min<size_t>(32, ls - j0);
                                    const float* facs =
                                            reinterpret_cast<const float*>(
                                                    codes_ptr +
                                                    blk * block_stride +
                                                    packed_block_size);
                                    for (size_t jj = 0; jj < nr; ++jj) {
                                        const float c_dot =
                                                static_cast<float>(
                                                        tls_c_u16[j0 + jj]) *
                                                        c_one_a +
                                                c_bias - c_c34;
                                        tls_adj_aux[2 * (j0 + jj) + 0] =
                                                facs[2 * jj + 0] +
                                                2.0f * facs[2 * jj + 1] * c_dot;
                                        tls_adj_aux[2 * (j0 + jj) + 1] =
                                                facs[2 * jj + 1];
                                    }
                                }
                                flat_aux_ptr = tls_adj_aux.data();
                            }

                            for (uint32_t p0 = al.start; p0 < al.end;
                                 p0 += static_cast<uint32_t>(max_qbs_batch)) {
                                const uint32_t p1 = std::min(
                                        al.end,
                                        p0 +
                                                static_cast<uint32_t>(
                                                        max_qbs_batch));
                                const int nc = static_cast<int>(p1 - p0);

                                for (int lq = 0; lq < nc; ++lq) {
                                    const CsEntry& ce = csr_entries[p0 + lq];
                                    const int qno = ce.qno;
                                    const float* xi =
                                            x + static_cast<size_t>(qno) * d_sz;

                                    if (use_algebraic_decomp) {
                                        batch_luts[lq] = all_q_luts.get() +
                                                static_cast<size_t>(qno) *
                                                        dim12_2;
                                        batch_one_a[lq] = all_q_one_a[qno];
                                        batch_bias[lq] = all_q_bias[qno];
                                        batch_c34[lq] = all_q_c34[qno];
                                        batch_qr_l2[lq] = (ce.cdis >= 0.0f)
                                                ? ce.cdis
                                                : fvec_L2sqr(xi, c_ptr, d_sz);
                                    } else {
                                        float qr_l2 = 0.0f;
                                        float v_min = 0.0f;
                                        float v_max = 0.0f;
                                        rabitq::subtract_centroid_l2_minmax<SL>(
                                                xi,
                                                c_ptr,
                                                d_sz,
                                                tls_rotated_q.data(),
                                                true,
                                                qr_l2,
                                                v_min,
                                                v_max);

                                        const float delta =
                                                (v_max - v_min) / max_code;
                                        const float c1 =
                                                2.0f * delta * inv_d_sqrt;
                                        const float c2 =
                                                2.0f * v_min * inv_d_sqrt;
                                        size_t sum_qq = 0;
                                        float b_j = 0.0f;
                                        float span_j = 0.0f;
                                        float max_sp_j = -HUGE_VAL;
                                        if (delta <= 0.0f) {
                                            std::memset(
                                                    tls_rqq.data(), 0, d_sz);
                                            rabitq::rabitq_fs_minmax_span<SL>(
                                                    tls_rqq.data(),
                                                    d_sz,
                                                    M,
                                                    c1,
                                                    c2,
                                                    b_j,
                                                    span_j,
                                                    max_sp_j);
                                        } else {
                                            rabitq::quantize_and_minmax_span_fs<
                                                    SL>(
                                                    tls_rotated_q.data(),
                                                    d_sz,
                                                    M,
                                                    v_min,
                                                    1.0f / delta,
                                                    max_code,
                                                    c1,
                                                    c2,
                                                    tls_rqq.data(),
                                                    sum_qq,
                                                    b_j,
                                                    span_j,
                                                    max_sp_j);
                                        }
                                        const float a_j =
                                                quantize_lut::
                                                        fastscan_lut_scale(
                                                                max_sp_j,
                                                                span_j,
                                                                M);
                                        uint8_t* lut_dst =
                                                tls_unpacked_lut.get() +
                                                static_cast<size_t>(lq) *
                                                        dim12_2;
                                        batch_luts[lq] = lut_dst;
                                        rabitq::rabitq_fs_build_lut_u8<SL>(
                                                tls_rqq.data(),
                                                d_sz,
                                                M,
                                                c1,
                                                c2,
                                                a_j,
                                                lut_dst);
                                        if (M2 > M) {
                                            std::memset(
                                                    lut_dst + M * 16,
                                                    0,
                                                    (M2 - M) * 16);
                                        }

                                        batch_one_a[lq] = 1.0f / a_j;
                                        batch_bias[lq] = b_j;
                                        batch_c34[lq] = inv_d_sqrt *
                                                (delta * sum_qq + d_sz * v_min);
                                        batch_qr_l2[lq] = qr_l2;
                                    }

                                    const float thr = use_omp
                                            ? qsync[qno].thr.load(
                                                      std::memory_order_relaxed)
                                            : distances[qno * k_sz];
                                    float* hd = local_h_dis.data() + lq * k_sz;
                                    hd[0] = thr;
                                    local_n_pushed[lq] = 0;
                                }

                                pq4_scan_list_major_rabitq1_l2_ptrs(
                                        nc,
                                        ls,
                                        static_cast<int>(M2),
                                        codes_ptr,
                                        batch_luts.data(),
                                        packed_block_size,
                                        block_stride,
                                        batch_one_a.data(),
                                        batch_bias.data(),
                                        batch_c34.data(),
                                        batch_qr_l2.data(),
                                        static_cast<int>(k),
                                        local_h_dis.data(),
                                        local_h_pos.data(),
                                        local_n_pushed.data(),
                                        flat_aux_ptr);

                                for (int lq = 0; lq < nc; ++lq) {
                                    if (local_n_pushed[lq] == 0) {
                                        continue;
                                    }
                                    const float* hd =
                                            local_h_dis.data() + lq * k_sz;
                                    const uint32_t* hp =
                                            local_h_pos.data() + lq * k_sz;
                                    size_t nreal = 0;
                                    for (size_t j = 0; j < k_sz; ++j) {
                                        if (hp[j] !=
                                            std::numeric_limits<
                                                    uint32_t>::max()) {
                                            const idx_t rid = ids_ptr[hp[j]];
                                            if (rid >= 0) {
                                                resolved_hits[nreal++] = {
                                                        hd[j], rid};
                                            }
                                        }
                                    }
                                    if (nreal == 0) {
                                        continue;
                                    }
                                    const int qno = csr_entries[p0 + lq].qno;
                                    float* g_dis = distances + qno * k_sz;
                                    idx_t* g_ids = labels + qno * k_sz;
                                    if (use_omp) {
                                        auto& lk = qsync[qno].lock;
                                        while (lk.exchange(
                                                       1,
                                                       std::memory_order_acquire) !=
                                               0) {
                                            while (lk.load(std::memory_order_relaxed) !=
                                                   0) {
#if defined(__x86_64__) || defined(_M_X64)
                                                __builtin_ia32_pause();
#endif
                                            }
                                        }
                                    }
                                    for (size_t j = 0; j < nreal; ++j) {
                                        if (resolved_hits[j].first < g_dis[0]) {
                                            heap_replace_top<
                                                    CMax<float, idx_t>>(
                                                    k_sz,
                                                    g_dis,
                                                    g_ids,
                                                    resolved_hits[j].first,
                                                    resolved_hits[j].second);
                                        }
                                    }
                                    if (use_omp) {
                                        qsync[qno].thr.store(
                                                g_dis[0],
                                                std::memory_order_relaxed);
                                        qsync[qno].lock.store(
                                                0, std::memory_order_release);
                                    }
                                }
                            }
                        }
                    });

#pragma omp for schedule(static)
            for (int64_t q = 0; q < n; ++q) {
                heap_reorder<CMax<float, idx_t>>(
                        k_sz, distances + q * k_sz, labels + q * k_sz);
            }
        }
        add_search_stats(n, nlist_visited, ndis);
        return;
    }

    std::vector<QueryFactorsData> query_factors_storage(n * cur_nprobe);
    // One block for the multi-bit rotated queries, allocated here rather than
    // per (query, probe) on OpenMP workers: under jemalloc heap profiling on
    // aarch64, worker-thread allocations are very expensive to sample.
    // Left uninitialised; every slot read is written by compute_LUT first.
    std::unique_ptr<float[]> rotated_q_storage(
            rabitq.nb_bits > 1 ? new float[n * cur_nprobe * d] : nullptr);
    FastScanDistancePostProcessing context;
    context.query_factors = query_factors_storage.data();
    context.rotated_q = rotated_q_storage.get();
    context.nprobe = cur_nprobe;
    context.qb = used_qb;
    context.centered = used_centered;

    const CoarseQuantized cq = {cur_nprobe, centroid_dis, assign};
    search_dispatch_implem(n, x, k, distances, labels, cq, context, params);
}

void IndexIVFRaBitQFastScan::compute_LUT(
        size_t n,
        const float* x,
        const CoarseQuantized& cq,
        AlignedTable<float>& dis_tables,
        AlignedTable<float>& biases,
        const FastScanDistancePostProcessing& context) const {
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT(by_residual);
    FAISS_ASSERT(ksub == 16);

    // Use overridden qb/centered from context if provided, else index defaults
    const uint8_t used_qb = context.qb > 0 ? context.qb : qb;
    const bool used_centered = context.qb > 0 ? context.centered : centered;

    size_t cq_nprobe = cq.nprobe;

    size_t dim12 = 16 * M;

    dis_tables.resize(n * cq_nprobe * dim12);
    biases.resize(n * cq_nprobe);

    if (n * cq_nprobe > 0) {
        memset(biases.get(), 0, sizeof(float) * n * cq_nprobe);
    }
    // Use per-thread buffers instead of one O(n * nprobe * d) allocation.
    // rotated_q / centroid_buf keep their capacity across iterations so the
    // allocator is only hit once per thread.
#pragma omp parallel if (n * cq_nprobe > 1000)
    {
        std::vector<float> rotated_q(d);
        std::vector<float> centroid_buf(d);
        std::vector<uint8_t> rotated_qq(d);

#pragma omp for
        for (idx_t ij = 0; ij < static_cast<idx_t>(n * cq_nprobe); ij++) {
            idx_t i = ij / cq_nprobe;
            idx_t cij = cq.ids[ij];

            if (cij >= 0) {
                QueryFactorsData query_factors_data;

                compute_residual_LUT(
                        x + i * d,
                        cij,
                        query_factors_data,
                        dis_tables.get() + ij * dim12,
                        used_qb,
                        used_centered,
                        rotated_q,
                        centroid_buf,
                        rotated_qq,
                        context.rotated_q ? context.rotated_q + ij * d
                                          : nullptr);

                if (context.query_factors != nullptr) {
                    context.query_factors[ij] = std::move(query_factors_data);
                }

            } else {
                memset(dis_tables.get() + ij * dim12, 0, sizeof(float) * dim12);
            }
        }
    }
}

void IndexIVFRaBitQFastScan::compute_LUT_uint8(
        size_t n,
        const float* x,
        const CoarseQuantized& cq,
        AlignedTable<uint8_t>& dis_tables,
        AlignedTable<uint16_t>& biases,
        float* normalizers,
        const FastScanDistancePostProcessing& context) const {
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT(by_residual);
    FAISS_ASSERT(ksub == 16);

    const uint8_t used_qb = context.qb > 0 ? context.qb : qb;
    const bool used_centered = context.qb > 0 ? context.centered : centered;
    const size_t cur_nprobe = cq.nprobe;
    const size_t dim12 = 16 * M;
    const size_t dim12_2 = 16 * M2;

    // Allocate only the uint8 output table (no full float table)
    dis_tables.resize(n * cur_nprobe * dim12_2);
    biases.resize(n * cur_nprobe);

    // Fast closed-form path for non-centered RaBitQ FastScan:
    // avoids materializing the 196 KB/query float subset-sum LUT completely by
    // computing exact subset-sum min/span directly from quantized query bytes
    // (mn = sum min(0, v_k), span = sum |v_k|) and building uint8 LUTs directly
    // in SIMD registers.
    const IndexFlat* flat_q = dynamic_cast<const IndexFlat*>(quantizer);
    if (!used_centered) {
        const size_t d_sz = static_cast<size_t>(d);
        const float inv_d_sqrt = 1.0f / std::sqrt(static_cast<float>(d_sz));
        const uint8_t max_code = static_cast<uint8_t>((1u << used_qb) - 1u);
        const bool is_ip = (metric_type == MetricType::METRIC_INNER_PRODUCT);
        const bool is_multibit = (rabitq.nb_bits > 1);
#pragma omp parallel if (n > 1 && !omp_in_parallel())
        {
            static thread_local std::vector<float> rotated_q;
            static thread_local std::vector<float> centroid_buf;
            static thread_local std::vector<uint8_t> probe_rqq;
            static thread_local std::vector<float> probe_c1;
            static thread_local std::vector<float> probe_c2;
            static thread_local std::vector<float> probe_b;
            static thread_local std::vector<float> probe_span;
            if (rotated_q.size() < d_sz) {
                rotated_q.resize(d_sz);
            }
            if (centroid_buf.size() < d_sz) {
                centroid_buf.resize(d_sz);
            }
            if (probe_rqq.size() < cur_nprobe * d_sz) {
                probe_rqq.resize(cur_nprobe * d_sz);
            }
            if (probe_c1.size() < cur_nprobe) {
                probe_c1.resize(cur_nprobe);
                probe_c2.resize(cur_nprobe);
                probe_b.resize(cur_nprobe);
                probe_span.resize(cur_nprobe);
            }

            with_selected_simd_levels<rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                    [&]<SIMDLevel SL>() {
#pragma omp for schedule(FAISS_OMP_DYNAMIC)
                        for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
                            const float* xi = x + i * d;
                            const float q_norm_ip =
                                    is_ip ? fvec_norm_L2sqr(xi, d_sz) : 0.0f;
                            float glob_max_span = -HUGE_VAL;
                            float glob_b = HUGE_VAL;

                            for (size_t j = 0; j < cur_nprobe; j++) {
                                const size_t ij = i * cur_nprobe + j;
                                const idx_t cij = cq.ids[ij];
                                if (cij >= 0) {
                                    const float* c_ptr;
                                    if (flat_q != nullptr) {
                                        c_ptr = flat_q->get_xb() +
                                                static_cast<size_t>(cij) * d_sz;
                                    } else {
                                        quantizer->reconstruct(
                                                cij, centroid_buf.data());
                                        c_ptr = centroid_buf.data();
                                    }

                                    // Direct SIMD residual + L2 + minmax +
                                    // quantization directly into probe_rqq
                                    // (zero compute_query_factors dispatch,
                                    // zero tmp_rqq memcpy).
                                    float qr_l2 = 0.0f;
                                    float v_min = 0.0f;
                                    float v_max = 0.0f;
                                    rabitq::subtract_centroid_l2_minmax<SL>(
                                            xi,
                                            c_ptr,
                                            d_sz,
                                            rotated_q.data(),
                                            true,
                                            qr_l2,
                                            v_min,
                                            v_max);
                                    uint8_t* rqq_j =
                                            probe_rqq.data() + j * d_sz;
                                    const float delta =
                                            (v_max - v_min) / max_code;
                                    const float c1 = 2.0f * delta * inv_d_sqrt;
                                    const float c2 = 2.0f * v_min * inv_d_sqrt;
                                    size_t sum_qq = 0;
                                    float b_j = 0.0f;
                                    float span_j = 0.0f;
                                    float max_sp_j = -HUGE_VAL;
                                    if (delta <= 0.0f) {
                                        std::memset(rqq_j, 0, d_sz);
                                        rabitq::rabitq_fs_minmax_span<SL>(
                                                rqq_j,
                                                d_sz,
                                                M,
                                                c1,
                                                c2,
                                                b_j,
                                                span_j,
                                                max_sp_j);
                                    } else {
                                        rabitq::quantize_and_minmax_span_fs<SL>(
                                                rotated_q.data(),
                                                d_sz,
                                                M,
                                                v_min,
                                                1.0f / delta,
                                                max_code,
                                                c1,
                                                c2,
                                                rqq_j,
                                                sum_qq,
                                                b_j,
                                                span_j,
                                                max_sp_j);
                                    }
                                    const float c34 = inv_d_sqrt *
                                            (delta * sum_qq + d_sz * v_min);
                                    probe_c1[j] = c1;
                                    probe_c2[j] = c2;

                                    if (is_multibit &&
                                        context.rotated_q != nullptr) {
                                        std::memcpy(
                                                context.rotated_q + ij * d_sz,
                                                rotated_q.data(),
                                                d_sz * sizeof(float));
                                    }
                                    if (context.query_factors != nullptr) {
                                        auto& qf = context.query_factors[ij];
                                        qf.c1 = c1;
                                        qf.c2 = c2;
                                        qf.c34 = c34;
                                        qf.qr_to_c_L2sqr = qr_l2;
                                        qf.g_error = std::sqrt(qr_l2);
                                        qf.int_dot_scale = 1.0f;
                                        qf.qr_norm_L2sqr = q_norm_ip;
                                        qf.q_dot_c = is_ip
                                                ? fvec_inner_product(
                                                          xi, c_ptr, d_sz)
                                                : 0.0f;
                                        if (is_multibit &&
                                            context.rotated_q == nullptr) {
                                            qf.rotated_q.assign(
                                                    rotated_q.data(),
                                                    rotated_q.data() + d_sz);
                                        }
                                    }

                                    if (max_sp_j > glob_max_span) {
                                        glob_max_span = max_sp_j;
                                    }
                                    probe_b[j] = b_j;
                                    probe_span[j] = span_j;
                                    if (b_j < glob_b) {
                                        glob_b = b_j;
                                    }
                                } else {
                                    probe_c1[j] = 0.0f;
                                    probe_c2[j] = 0.0f;
                                    probe_b[j] = 0.0f;
                                    probe_span[j] = 0.0f;
                                    if (0.0f > glob_max_span) {
                                        glob_max_span = 0.0f;
                                    }
                                    if (0.0f < glob_b) {
                                        glob_b = 0.0f;
                                    }
                                }
                            }

                            float glob_max_dis = -HUGE_VAL;
                            for (size_t j2 = 0; j2 < cur_nprobe; j2++) {
                                glob_max_dis = std::max(
                                        glob_max_dis,
                                        probe_span[j2] + probe_b[j2] - glob_b);
                            }

                            const float a = quantize_lut::fastscan_lut_scale(
                                    glob_max_span, glob_max_dis, M + 1);
                            uint8_t* out_base = dis_tables.get() +
                                    i * cur_nprobe * dim12_2;
                            uint16_t* bq = biases.get() + i * cur_nprobe;
                            for (size_t j2 = 0; j2 < cur_nprobe; j2++) {
                                uint8_t* out_j = out_base + j2 * dim12_2;
                                if (cq.ids[i * cur_nprobe + j2] >= 0) {
                                    rabitq::rabitq_fs_build_lut_u8<SL>(
                                            probe_rqq.data() + j2 * d_sz,
                                            d_sz,
                                            M,
                                            probe_c1[j2],
                                            probe_c2[j2],
                                            a,
                                            out_j);
                                } else {
                                    std::memset(out_j, 0, M * ksub);
                                }
                                if (M2 > M) {
                                    std::memset(
                                            out_j + M * ksub,
                                            0,
                                            (M2 - M) * ksub);
                                }
                                bq[j2] = round_nonnegative_to_uint16(
                                        a * (probe_b[j2] - glob_b));
                            }
                            normalizers[2 * i] = a;
                            normalizers[2 * i + 1] = glob_b;
                        }
                    });
        }
        return;
    }

#pragma omp parallel if (n > 1)
    {
        // Per-thread buffers reused across queries
        AlignedTable<float> lut_float(cur_nprobe * dim12);
        std::vector<float> rotated_q(d);
        std::vector<float> centroid_buf(d);
        std::vector<uint8_t> rotated_qq(d);
        std::vector<float> all_mins(cur_nprobe * M);
        std::vector<float> probe_b(cur_nprobe);
        std::vector<float> probe_span(cur_nprobe);

#pragma omp for schedule(FAISS_OMP_DYNAMIC)
        for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
            const float* xi = x + i * d;

            // Compute float LUT for all probes using fused path
            for (size_t j = 0; j < cur_nprobe; j++) {
                const size_t ij = i * cur_nprobe + j;
                idx_t cij = cq.ids[ij];

                if (cij >= 0) {
                    QueryFactorsData qf;
                    compute_residual_LUT(
                            xi,
                            cij,
                            qf,
                            lut_float.get() + j * dim12,
                            used_qb,
                            used_centered,
                            rotated_q,
                            centroid_buf,
                            rotated_qq,
                            context.rotated_q ? context.rotated_q + ij * d
                                              : nullptr);

                    if (context.query_factors != nullptr) {
                        context.query_factors[ij] = std::move(qf);
                    }
                } else {
                    memset(lut_float.get() + j * dim12,
                           0,
                           sizeof(float) * dim12);
                }
            }

            // Quantize float LUT to uint8 inline.
            // Mirrors quantize_LUT_and_bias 3D path with zero biases.
            // Single pass: find per-sub-q mins, max span, and per-probe b.
            float glob_max_span = -HUGE_VAL;
            float glob_max_dis = -HUGE_VAL;
            float glob_b = HUGE_VAL;
            float a;
            with_selected_simd_levels<rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                    [&]<SIMDLevel SL>() {
                        for (size_t j2 = 0; j2 < cur_nprobe; j2++) {
                            float b_j = 0;
                            float span_j = 0;
                            for (size_t m = 0; m < M; m++) {
                                const float* tab =
                                        lut_float.get() + j2 * dim12 + m * ksub;
                                float mn, mx;
                                rabitq::lut_minmax_16<SL>(tab, mn, mx);
                                all_mins[j2 * M + m] = mn;
                                float span = mx - mn;
                                glob_max_span = std::max(glob_max_span, span);
                                b_j += mn;
                                span_j += span;
                            }
                            probe_b[j2] = b_j;
                            probe_span[j2] = span_j;
                            glob_b = std::min(glob_b, b_j);
                        }

                        for (size_t j2 = 0; j2 < cur_nprobe; j2++) {
                            glob_max_dis = std::max(
                                    glob_max_dis,
                                    probe_span[j2] + probe_b[j2] - glob_b);
                        }

                        a = quantize_lut::fastscan_lut_scale(
                                glob_max_span, glob_max_dis, M + 1);

                        // Second pass: quantize LUT and compute biasq.
                        uint8_t* out_base =
                                dis_tables.get() + i * cur_nprobe * dim12_2;
                        uint16_t* bq = biases.get() + i * cur_nprobe;
                        for (size_t j2 = 0; j2 < cur_nprobe; j2++) {
                            for (size_t m = 0; m < M; m++) {
                                const float* tab =
                                        lut_float.get() + j2 * dim12 + m * ksub;
                                const float mn = all_mins[j2 * M + m];
                                uint8_t* out =
                                        out_base + j2 * dim12_2 + m * ksub;
                                rabitq::lut_quantize_16_to_uint8<SL>(
                                        tab, mn, a, out);
                            }
                            memset(out_base + j2 * dim12_2 + M * ksub,
                                   0,
                                   (M2 - M) * ksub);
                            bq[j2] = round_nonnegative_to_uint16(
                                    a * (probe_b[j2] - glob_b));
                        }
                    });
            normalizers[2 * i] = a;
            normalizers[2 * i + 1] = glob_b;
        }
    }
}

namespace {

/// Decode a FastScan code to a RaBitQ residual vector of dimension d.
void decode_fastscan_to_residual(
        size_t d,
        const uint8_t* fastscan_code,
        float* residual,
        float dp_multiplier) {
    memset(residual, 0, sizeof(float) * d);

    const float inv_d_sqrt = (d == 0) ? 1.0f : (1.0f / std::sqrt((float)d));

    for (size_t j = 0; j < d; j++) {
        bool bit_value = rabitq_utils::extract_bit_fastscan(fastscan_code, j);

        float bit_as_float = bit_value ? 1.0f : 0.0f;
        residual[j] = (bit_as_float - 0.5f) * dp_multiplier * 2 * inv_d_sqrt;
    }
}

} // namespace

void IndexIVFRaBitQFastScan::reconstruct_from_offset(
        int64_t list_no,
        int64_t offset,
        float* recons) const {
    // Get centroid for this list
    std::vector<float> centroid(d);
    quantizer->reconstruct(list_no, centroid.data());

    // Unpack bit pattern from packed format
    const size_t bit_pattern_size = (d + 7) / 8;
    std::vector<uint8_t> fastscan_code(bit_pattern_size, 0);

    InvertedLists::ScopedCodes list_codes(invlists, list_no);
    for (size_t m = 0; m < M; m++) {
        uint8_t c =
                pq4_get_packed_element(list_codes.get(), bbs, M2, offset, m);

        size_t byte_idx = m / 2;
        if (m % 2 == 0) {
            fastscan_code[byte_idx] =
                    (fastscan_code[byte_idx] & 0xF0) | (c & 0x0F);
        } else {
            fastscan_code[byte_idx] =
                    (fastscan_code[byte_idx] & 0x0F) | ((c & 0x0F) << 4);
        }
    }

    const size_t storage_size = compute_per_vector_storage_size();
    const size_t packed_block_size = ((M2 + 1) / 2) * bbs;
    const size_t full_block_size = get_block_stride();

    InvertedLists::ScopedCodes list_block_codes(invlists, list_no);
    const uint8_t* aux_ptr = rabitq_utils::get_block_aux_ptr(
            list_block_codes.get(),
            offset,
            bbs,
            packed_block_size,
            full_block_size,
            storage_size);

    const auto& base_factors =
            *reinterpret_cast<const SignBitFactors*>(aux_ptr);
    const float dp_multiplier = base_factors.dp_multiplier;

    // Decode residual directly using dp_multiplier
    std::vector<float> residual(d);
    decode_fastscan_to_residual(
            d, fastscan_code.data(), residual.data(), dp_multiplier);

    // Reconstruct: x = centroid + residual
    for (size_t j = 0; j < static_cast<size_t>(d); j++) {
        recons[j] = centroid[j] + residual[j];
    }
}

void IndexIVFRaBitQFastScan::sa_decode(idx_t n, const uint8_t* bytes, float* x)
        const {
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT(n > 0);
    FAISS_THROW_IF_NOT(bytes);
    FAISS_THROW_IF_NOT(x);

    size_t coarse_size = coarse_code_size();
    size_t total_code_size = code_size + coarse_size;
    std::vector<float> centroid(d);
    std::vector<float> residual(d);
    const size_t bit_pattern_size = (d + 7) / 8;

#pragma omp parallel for if (n > 1000)
    for (idx_t i = 0; i < n; i++) {
        const uint8_t* code_i = bytes + i * total_code_size;
        float* x_i = x + i * d;

        idx_t list_no = decode_listno(code_i);

        if (list_no >= 0 && list_no < static_cast<idx_t>(nlist)) {
            quantizer->reconstruct(list_no, centroid.data());

            const uint8_t* fastscan_code = code_i + coarse_size;

            const uint8_t* factors_ptr = fastscan_code + bit_pattern_size;
            const auto& base_factors =
                    *reinterpret_cast<const SignBitFactors*>(factors_ptr);

            decode_fastscan_to_residual(
                    d,
                    fastscan_code,
                    residual.data(),
                    base_factors.dp_multiplier);

            for (size_t j = 0; j < static_cast<size_t>(d); j++) {
                x_i[j] = centroid[j] + residual[j];
            }
        } else {
            memset(x_i, 0, sizeof(float) * d);
        }
    }
}

std::unique_ptr<FastScanCodeScanner> IndexIVFRaBitQFastScan::make_knn_scanner(
        bool is_max,
        idx_t n,
        idx_t k,
        float* distances,
        idx_t* labels,
        const IDSelector* sel,
        int /*impl*/,
        const FastScanDistancePostProcessing& context) const {
    const bool is_multibit = (rabitq.nb_bits - 1) > 0;
    return rabitq_ivf_make_knn_scanner(
            is_max, this, n, k, distances, labels, sel, &context, is_multibit);
}

/*********************************************************
 * IVFRaBitQFastScanScanner implementation
 *********************************************************/

namespace {

/// Provides IVF scanner interface using FastScan's SIMD batch processing.
/// Buffers are allocated once and reused across set_list + scan_codes calls.
struct IVFRaBitQFastScanScanner : InvertedListScanner {
    using InvertedListScanner::scan_codes;
    static constexpr size_t nq = 1;

    const IndexIVFRaBitQFastScan& index;
    const uint8_t qb;
    const bool centered;

    const float* xi = nullptr;

    // Reusable buffers (allocated once in constructor)
    AlignedTable<uint8_t> dis_tables;
    AlignedTable<uint16_t> biases;
    std::array<float, 2> normalizers{};
    AlignedTable<float> lut_float;
    std::vector<float> rotated_q;
    std::vector<float> centroid_buf;
    std::vector<uint8_t> rotated_qq;
    QueryFactorsData query_factors;
    FastScanDistancePostProcessing context;
    std::vector<int> probe_map;
    std::vector<float> mins_buf;

    // Distance computer for distance_to_code (created in set_list)
    std::unique_ptr<FlatCodesDistanceComputer> dc;

    IVFRaBitQFastScanScanner(
            const IndexIVFRaBitQFastScan& index_in,
            bool store_pairs_in,
            const IDSelector* sel_in,
            uint8_t qb_in,
            bool centered_in)
            : InvertedListScanner(store_pairs_in, sel_in),
              index(index_in),
              qb(qb_in),
              centered(centered_in),
              lut_float(16 * index_in.M),
              rotated_q(index_in.d),
              centroid_buf(index_in.d),
              rotated_qq(index_in.d),
              probe_map({0}),
              mins_buf(index_in.M) {
        this->keep_max = is_similarity_metric(index_in.metric_type);
        this->code_size = index_in.code_size;

        // Pre-allocate output tables for single probe
        dis_tables.resize(16 * index_in.M2);
        biases.resize(1);

        // Set up context once
        context.query_factors = &query_factors;
        context.nprobe = 1;
        context.qb = qb;
        context.centered = centered;
    }

    void set_query(const float* query) override {
        this->xi = query;
    }

    void set_list(idx_t list_no_in, float /*coarse_dis_in*/) override {
        this->list_no = list_no_in;

        index.compute_residual_LUT(
                xi,
                list_no_in,
                query_factors,
                lut_float.get(),
                qb,
                centered,
                rotated_q,
                centroid_buf,
                rotated_qq,
                nullptr);

        // Single-probe quantization (simplified inline, no OMP, no 3D)
        const size_t M = index.M;
        const size_t M2 = index.M2;
        const size_t ksub = index.ksub;
        FAISS_ASSERT(ksub == 16);

        float max_span = -HUGE_VAL;
        float max_dis = 0;
        float b = 0;
        float* mins = mins_buf.data();

        float a;
        uint8_t* out = dis_tables.get();
        with_selected_simd_levels<rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                [&]<SIMDLevel SL>() {
                    for (size_t m = 0; m < M; m++) {
                        const float* tab = lut_float.get() + m * ksub;
                        float mn, mx;
                        rabitq::lut_minmax_16<SL>(tab, mn, mx);
                        mins[m] = mn;
                        float span = mx - mn;
                        max_span = std::max(max_span, span);
                        max_dis += span;
                        b += mn;
                    }

                    a = quantize_lut::fastscan_lut_scale(max_span, max_dis, M);
                    for (size_t m = 0; m < M; m++) {
                        const float* tab = lut_float.get() + m * ksub;
                        rabitq::lut_quantize_16_to_uint8<SL>(
                                tab, mins[m], a, out + m * ksub);
                    }
                });
        memset(out + M * ksub, 0, (M2 - M) * ksub);
        biases[0] = 0;
        normalizers[0] = a;
        normalizers[1] = b;

        // Create distance computer (reuses centroid_buf from
        // compute_residual_LUT)
        dc.reset(index.rabitq.get_distance_computer(
                qb, centroid_buf.data(), centered));
        dc->set_query(xi);
    }

    float distance_to_code(const uint8_t* code) const override {
        return dc->distance_to_code(code);
    }

    size_t scan_codes(
            size_t ntotal,
            const uint8_t* codes,
            const idx_t* ids,
            ResultHandler& result_handler) const override {
        auto scan_with_heap = [&](auto* heap_handler) -> size_t {
            const size_t k = heap_handler->k;
            if (k == 0) {
                return 0;
            }

            std::vector<float> curr_dists(k, result_handler.threshold);
            std::vector<idx_t> curr_labels(k, -1);

            auto scanner = index.make_knn_scanner(
                    !keep_max,
                    nq,
                    k,
                    curr_dists.data(),
                    curr_labels.data(),
                    sel,
                    0,
                    context);
            auto* handler = scanner->handler();

            int qmap1[1] = {0};
            handler->q_map = qmap1;
            handler->begin(&normalizers[0]);
            handler->dbias = biases.get();
            handler->ntotal = ntotal;
            handler->id_map = ids;

            handler->set_list_context(list_no, probe_map);
            if (!handler->list_codes_ptr) {
                handler->list_codes_ptr = codes;
            }

            scanner->accumulate_loop(
                    1,
                    roundup(ntotal, index.bbs),
                    index.bbs,
                    static_cast<int>(index.M2),
                    codes,
                    dis_tables.get(),
                    0,
                    index.get_block_stride());

            const size_t scan_cnt = handler->count_scanned_rows();
            handler->end();

            result_handler.stats.scan_cnt += scan_cnt;
            size_t nup = 0;
            for (size_t j = 0; j < k; j++) {
                if (curr_labels[j] < 0) {
                    continue;
                }
                if (result_handler.add_result(curr_dists[j], curr_labels[j])) {
                    result_handler.stats.nheap_updates++;
                    nup++;
                }
            }
            return nup;
        };

        if (!keep_max) {
            using C = CMax<float, idx_t>;
            if (auto* heap_handler = dynamic_cast<HeapResultHandler<C, false>*>(
                        &result_handler)) {
                return scan_with_heap(heap_handler);
            }
        } else {
            using C = CMin<float, idx_t>;
            if (auto* heap_handler = dynamic_cast<HeapResultHandler<C, false>*>(
                        &result_handler)) {
                return scan_with_heap(heap_handler);
            }
        }

        FAISS_THROW_MSG(
                "IVFRaBitQFastScanScanner::scan_codes requires "
                "HeapResultHandler; custom ResultHandler scan is not supported "
                "by this optimized scanner");
    }
};

} // anonymous namespace

InvertedListScanner* IndexIVFRaBitQFastScan::get_InvertedListScanner(
        bool store_pairs,
        const IDSelector* sel,
        const IVFSearchParameters* search_params_in) const {
    uint8_t used_qb = qb;
    bool used_centered = centered;
    if (auto params = dynamic_cast<const IVFRaBitQSearchParameters*>(
                search_params_in)) {
        used_qb = params->qb;
        used_centered = params->centered;
    }
    return new IVFRaBitQFastScanScanner(
            *this, store_pairs, sel, used_qb, used_centered);
}

} // namespace faiss
