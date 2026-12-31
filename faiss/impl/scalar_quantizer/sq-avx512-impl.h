/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexFlat.h>
#include <faiss/impl/scalar_quantizer/codecs.h>
#include <faiss/impl/scalar_quantizer/distance_computers.h>
#include <faiss/impl/scalar_quantizer/quantizers.h>
#include <faiss/impl/scalar_quantizer/scanners.h>
#include <faiss/impl/scalar_quantizer/similarities.h>
#include <faiss/impl/scalar_quantizer/sq8_coefficients.h>
#include <faiss/impl/simdlib/simdlib_avx512.h>
#include <faiss/utils/simd_impl/gemm_vnni_inl.h>
#include <cstring>

namespace faiss {

namespace scalar_quantizer {

using simd16float32 = faiss::simd16float32_tpl<SIMDLevel::AVX512>;

namespace {

FAISS_ALWAYS_INLINE uint16_t load_u16(const uint8_t* ptr) {
    uint16_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

FAISS_ALWAYS_INLINE uint32_t load_u32(const uint8_t* ptr) {
    uint32_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

FAISS_ALWAYS_INLINE uint64_t load_u64(const uint8_t* ptr) {
    uint64_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

FAISS_ALWAYS_INLINE uint32_t load_u24(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) |
            (static_cast<uint32_t>(ptr[1]) << 8) |
            (static_cast<uint32_t>(ptr[2]) << 16);
}

FAISS_ALWAYS_INLINE __m256i unpack_8x3bit_to_u32(uint32_t packed) {
    const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i indices =
            _mm256_srlv_epi32(_mm256_set1_epi32(packed), shifts);
    return _mm256_and_si256(indices, _mm256_set1_epi32(0x7));
}

FAISS_ALWAYS_INLINE __m512i unpack_16x1bit_to_u32(const uint8_t* code, int i) {
    const uint32_t packed = load_u16(code + (static_cast<size_t>(i) >> 3));
    const __m512i shifts = _mm512_setr_epi32(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i indices =
            _mm512_srlv_epi32(_mm512_set1_epi32(packed), shifts);
    return _mm512_and_si512(indices, _mm512_set1_epi32(0x1));
}

FAISS_ALWAYS_INLINE __m512i unpack_16x2bit_to_u32(const uint8_t* code, int i) {
    const uint32_t packed = load_u32(code + (static_cast<size_t>(i) >> 2));
    const __m512i shifts = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i indices =
            _mm512_srlv_epi32(_mm512_set1_epi32(packed), shifts);
    return _mm512_and_si512(indices, _mm512_set1_epi32(0x3));
}

FAISS_ALWAYS_INLINE __m512i unpack_16x3bit_to_u32(const uint8_t* code, int i) {
    const size_t byte_offset = (static_cast<size_t>(i) >> 4) * 6;
    const __m256i low = unpack_8x3bit_to_u32(load_u24(code + byte_offset));
    const __m256i high = unpack_8x3bit_to_u32(load_u24(code + byte_offset + 3));
    __m512i indices = _mm512_castsi256_si512(low);
    return _mm512_inserti32x8(indices, high, 1);
}

FAISS_ALWAYS_INLINE __m512i unpack_16x4bit_to_u32(const uint8_t* code, int i) {
    const uint64_t packed = load_u64(code + (static_cast<size_t>(i) >> 1));
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i low = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_set1_epi32((uint32_t)packed), shifts),
            _mm256_set1_epi32(0xf));
    const __m256i high = _mm256_and_si256(
            _mm256_srlv_epi32(
                    _mm256_set1_epi32((uint32_t)(packed >> 32)), shifts),
            _mm256_set1_epi32(0xf));
    __m512i indices = _mm512_castsi256_si512(low);
    return _mm512_inserti32x8(indices, high, 1);
}

} // namespace

/**********************************************************
 * Codecs
 **********************************************************/

template <>
struct Codec8bit<THE_LEVEL_TO_DISPATCH> : Codec8bit<SIMDLevel::NONE> {
    static FAISS_ALWAYS_INLINE simd16float32
    decode_16_components(const uint8_t* code, size_t i) {
        const __m128i c16 = _mm_loadu_si128((__m128i*)(code + i));
        const __m512i i32 = _mm512_cvtepu8_epi32(c16);
        const __m512 f16 = _mm512_cvtepi32_ps(i32);
        const __m512 half_one_255 = _mm512_set1_ps(0.5f / 255.f);
        const __m512 one_255 = _mm512_set1_ps(1.f / 255.f);
        return simd16float32(_mm512_fmadd_ps(f16, one_255, half_one_255));
    }
};

template <>
struct Codec4bit<THE_LEVEL_TO_DISPATCH> : Codec4bit<SIMDLevel::NONE> {
    static FAISS_ALWAYS_INLINE simd16float32
    decode_16_components(const uint8_t* code, size_t i) {
        uint64_t c8 = *(uint64_t*)(code + (i >> 1));
        uint64_t mask = 0x0f0f0f0f0f0f0f0f;
        uint64_t c8ev = c8 & mask;
        uint64_t c8od = (c8 >> 4) & mask;

        __m128i c16 =
                _mm_unpacklo_epi8(_mm_set1_epi64x(c8ev), _mm_set1_epi64x(c8od));
        __m256i c8lo = _mm256_cvtepu8_epi32(c16);
        __m256i c8hi = _mm256_cvtepu8_epi32(_mm_srli_si128(c16, 8));
        __m512i i16 = _mm512_castsi256_si512(c8lo);
        i16 = _mm512_inserti32x8(i16, c8hi, 1);
        __m512 f16 = _mm512_cvtepi32_ps(i16);
        const __m512 half_one_255 = _mm512_set1_ps(0.5f / 15.f);
        const __m512 one_255 = _mm512_set1_ps(1.f / 15.f);
        return simd16float32(_mm512_fmadd_ps(f16, one_255, half_one_255));
    }
};

template <>
struct Codec6bit<THE_LEVEL_TO_DISPATCH> : Codec6bit<SIMDLevel::NONE> {
    static FAISS_ALWAYS_INLINE simd16float32
    decode_16_components(const uint8_t* code, size_t i) {
        // pure AVX512 implementation (not necessarily the fastest).
        // see:
        // https://github.com/zilliztech/knowhere/blob/main/thirdparty/faiss/faiss/impl/ScalarQuantizerCodec_avx512.h

        // clang-format off

        // 16 components, 16x6 bit=12 bytes
        const __m128i bit_6v =
                _mm_maskz_loadu_epi8(0b0000111111111111, code + (i >> 2) * 3);
        const __m256i bit_6v_256 = _mm256_broadcast_i32x4(bit_6v);

        // 00 01 02 03 04 05 06 07 08 09 0A 0B 0C 0D 0E 0F
        // 00          01          02          03
        const __m256i shuffle_mask = _mm256_setr_epi16(
                short(0xFF00), 0x0100, 0x0201, short(0xFF02),
                short(0xFF03), 0x0403, 0x0504, short(0xFF05),
                short(0xFF06), 0x0706, 0x0807, short(0xFF08),
                short(0xFF09), 0x0A09, 0x0B0A, short(0xFF0B));
        const __m256i shuffled = _mm256_shuffle_epi8(bit_6v_256, shuffle_mask);

        // 0: xxxxxxxx xx543210
        // 1: xxxx5432 10xxxxxx
        // 2: xxxxxx54 3210xxxx
        // 3: xxxxxxxx 543210xx
        const __m256i shift_right_v = _mm256_setr_epi16(
                0x0U, 0x6U, 0x4U, 0x2U,
                0x0U, 0x6U, 0x4U, 0x2U,
                0x0U, 0x6U, 0x4U, 0x2U,
                0x0U, 0x6U, 0x4U, 0x2U);
        __m256i shuffled_shifted = _mm256_srlv_epi16(shuffled, shift_right_v);

        // remove unneeded bits
        shuffled_shifted =
                _mm256_and_si256(shuffled_shifted, _mm256_set1_epi16(0x003F));

        // scale
        const __m512 f8 =
                _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(shuffled_shifted));
        const __m512 half_one_255 = _mm512_set1_ps(0.5f / 63.f);
        const __m512 one_255 = _mm512_set1_ps(1.f / 63.f);
        return simd16float32(_mm512_fmadd_ps(f8, one_255, half_one_255));

        // clang-format on
    }
};

/**********************************************************
 * Quantizers (uniform and non-uniform)
 **********************************************************/

template <class Codec>
struct QuantizerTemplate<
        Codec,
        scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
        THE_LEVEL_TO_DISPATCH>
        : QuantizerTemplate<
                  Codec,
                  scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
                  SIMDLevel::NONE> {
    QuantizerTemplate(size_t d_in, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
                      SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m512 xi = Codec::decode_16_components(code, i).f;
        return simd16float32(_mm512_fmadd_ps(
                xi, _mm512_set1_ps(this->vdiff), _mm512_set1_ps(this->vmin)));
    }

    /// Raw codec decode without denormalization
    FAISS_ALWAYS_INLINE simd16float32
    decode_16_raw(const uint8_t* code, int i) const {
        return Codec::decode_16_components(code, i);
    }
};

template <class Codec>
struct QuantizerTemplate<
        Codec,
        scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
        THE_LEVEL_TO_DISPATCH>
        : QuantizerTemplate<
                  Codec,
                  scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
                  SIMDLevel::NONE> {
    QuantizerTemplate(size_t d_in, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
                      SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m512 xi = Codec::decode_16_components(code, i).f;
        return simd16float32(_mm512_fmadd_ps(
                xi,
                _mm512_loadu_ps(this->vdiff + i),
                _mm512_loadu_ps(this->vmin + i)));
    }
};

/**********************************************************
 * Lloyd-Max scalar quantizer
 **********************************************************/

// 1-bit Lloyd-Max AVX512: 16 comparisons → 2 bytes via mask compare.
// NLT_UQ is !(x < b), matching the scalar upper_bound tie-break.
template <>
struct QuantizerLloydMax<1, THE_LEVEL_TO_DISPATCH>
        : QuantizerLloydMaxBase<1, THE_LEVEL_TO_DISPATCH> {
    using Base = QuantizerLloydMaxBase<1, THE_LEVEL_TO_DISPATCH>;

    QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)
            : Base(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        return simd16float32(_mm512_i32gather_ps(
                unpack_16x1bit_to_u32(code, i),
                this->centroids,
                sizeof(float)));
    }

    void encode_vector(const float* x, uint8_t* code) const final {
        __m512 boundary = _mm512_set1_ps(this->boundaries[0]);
        for (size_t i = 0; i < this->d; i += 16) {
            __m512 vals = _mm512_loadu_ps(x + i);
            __mmask16 mask = _mm512_cmp_ps_mask(vals, boundary, _CMP_NLT_UQ);
            uint16_t bits = _cvtmask16_u32(mask);
            memcpy(code + i / 8, &bits, sizeof(uint16_t));
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < this->d; i += 16) {
            simd16float32 xi =
                    reconstruct_16_components(code, static_cast<int>(i));
            _mm512_storeu_ps(x + i, xi.f);
        }
    }
};

// 2-4 bit Lloyd-Max AVX512: decode via gather, encode stays scalar.
#define DEFINE_LLOYD_MAX_AVX512_MULTIBIT(NBITS, UNPACK_EXPR)                  \
    template <>                                                               \
    struct QuantizerLloydMax<NBITS, THE_LEVEL_TO_DISPATCH>                    \
            : QuantizerLloydMaxBase<NBITS, THE_LEVEL_TO_DISPATCH> {           \
        using Base = QuantizerLloydMaxBase<NBITS, THE_LEVEL_TO_DISPATCH>;     \
                                                                              \
        QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)     \
                : Base(d_in, trained) {                                       \
            assert(d_in % 16 == 0);                                           \
        }                                                                     \
                                                                              \
        FAISS_ALWAYS_INLINE simd16float32                                     \
        reconstruct_16_components(const uint8_t* code, int i) const {         \
            return simd16float32(_mm512_i32gather_ps(                         \
                    (UNPACK_EXPR), this->centroids, sizeof(float)));          \
        }                                                                     \
                                                                              \
        void decode_vector(const uint8_t* code, float* x) const final {       \
            for (size_t i = 0; i < this->d; i += 16) {                        \
                simd16float32 xi =                                            \
                        reconstruct_16_components(code, static_cast<int>(i)); \
                _mm512_storeu_ps(x + i, xi.f);                                \
            }                                                                 \
        }                                                                     \
    }

DEFINE_LLOYD_MAX_AVX512_MULTIBIT(2, unpack_16x2bit_to_u32(code, i));
DEFINE_LLOYD_MAX_AVX512_MULTIBIT(3, unpack_16x3bit_to_u32(code, i));
DEFINE_LLOYD_MAX_AVX512_MULTIBIT(4, unpack_16x4bit_to_u32(code, i));

#undef DEFINE_LLOYD_MAX_AVX512_MULTIBIT

// 8-bit Lloyd-Max AVX512
template <>
struct QuantizerLloydMax<8, THE_LEVEL_TO_DISPATCH>
        : QuantizerLloydMaxBase<8, THE_LEVEL_TO_DISPATCH> {
    using Base = QuantizerLloydMaxBase<8, THE_LEVEL_TO_DISPATCH>;

    QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)
            : Base(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        const __m128i packed = _mm_loadu_si128(
                (const __m128i*)(code + static_cast<size_t>(i)));
        const __m512i indices = _mm512_cvtepu8_epi32(packed);
        return simd16float32(
                _mm512_i32gather_ps(indices, this->centroids, sizeof(float)));
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < this->d; i += 16) {
            simd16float32 xi =
                    reconstruct_16_components(code, static_cast<int>(i));
            _mm512_storeu_ps(x + i, xi.f);
        }
    }
};

/**********************************************************
 * FP16 Quantizer
 **********************************************************/

template <>
struct QuantizerFP16<THE_LEVEL_TO_DISPATCH>
        : QuantizerFP16Base<THE_LEVEL_TO_DISPATCH> {
    using QuantizerFP16Base<THE_LEVEL_TO_DISPATCH>::QuantizerFP16Base;

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m256i codei = _mm256_loadu_si256((const __m256i*)(code + 2 * i));
        return simd16float32(_mm512_cvtph_ps(codei));
    }

    /// Components i .. i + 15 selected by mask, the others 0. Reads no byte
    /// past the selected components.
    FAISS_ALWAYS_INLINE simd16float32 reconstruct_16_components_masked(
            const uint8_t* code,
            int i,
            __mmask16 mask) const {
        __m256i codei = _mm256_maskz_loadu_epi16(mask, code + 2 * i);
        return simd16float32(_mm512_cvtph_ps(codei));
    }
};

/**********************************************************
 * BF16 Quantizer
 **********************************************************/

template <>
struct QuantizerBF16<THE_LEVEL_TO_DISPATCH>
        : QuantizerBF16Base<THE_LEVEL_TO_DISPATCH> {
    using QuantizerBF16Base<THE_LEVEL_TO_DISPATCH>::QuantizerBF16Base;

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m256i code_256i = _mm256_loadu_si256((const __m256i*)(code + 2 * i));
        return widen(code_256i);
    }

    /// Components i .. i + 15 selected by mask, the others 0. Reads no byte
    /// past the selected components.
    FAISS_ALWAYS_INLINE simd16float32 reconstruct_16_components_masked(
            const uint8_t* code,
            int i,
            __mmask16 mask) const {
        return widen(_mm256_maskz_loadu_epi16(mask, code + 2 * i));
    }

    static FAISS_ALWAYS_INLINE simd16float32 widen(__m256i code_256i) {
        __m512i code_512i = _mm512_cvtepu16_epi32(code_256i);
        code_512i = _mm512_slli_epi32(code_512i, 16);
        return simd16float32(_mm512_castsi512_ps(code_512i));
    }
};

/**********************************************************
 * 8bit Direct Quantizer
 **********************************************************/

template <>
struct Quantizer8bitDirect<THE_LEVEL_TO_DISPATCH>
        : Quantizer8bitDirectBase<THE_LEVEL_TO_DISPATCH> {
    Quantizer8bitDirect(size_t d_in, const std::vector<float>& trained)
            : Quantizer8bitDirectBase<THE_LEVEL_TO_DISPATCH>(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m128i x16 = _mm_loadu_si128((__m128i*)(code + i)); // 16 * int8
        __m512i y16 = _mm512_cvtepu8_epi32(x16);             // 16 * int32
        return simd16float32(_mm512_cvtepi32_ps(y16));       // 16 * float32
    }
};

/**********************************************************
 * 8bit Direct Signed Quantizer
 **********************************************************/

template <>
struct Quantizer8bitDirectSigned<THE_LEVEL_TO_DISPATCH>
        : Quantizer8bitDirectSignedBase<THE_LEVEL_TO_DISPATCH> {
    Quantizer8bitDirectSigned(size_t d_in, const std::vector<float>& trained)
            : Quantizer8bitDirectSignedBase<THE_LEVEL_TO_DISPATCH>(
                      d_in,
                      trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m128i x16 = _mm_loadu_si128((__m128i*)(code + i)); // 16 * int8
        __m512i y16 = _mm512_cvtepu8_epi32(x16);             // 16 * int32
        __m512i c16 = _mm512_set1_epi32(128);
        __m512i z16 = _mm512_sub_epi32(y16, c16); // subtract 128 from all lanes
        return simd16float32(_mm512_cvtepi32_ps(z16)); // 16 * float32
    }
};

/**********************************************************
 * Similarities (L2 and IP)
 **********************************************************/

template <>
struct SimilarityL2<THE_LEVEL_TO_DISPATCH> {
    static constexpr int simdwidth = 16;
    static constexpr SIMDLevel simd_level = THE_LEVEL_TO_DISPATCH;
    static constexpr MetricType metric_type = METRIC_L2;

    const float *y, *yi;

    explicit SimilarityL2(const float* y_in) : y(y_in), yi(nullptr) {}

    simd16float32 accu16;

    FAISS_ALWAYS_INLINE void begin_16() {
        accu16.clear();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_16_components(simd16float32 x) {
        simd16float32 yiv(yi);
        yi += 16;
        simd16float32 tmp = yiv - x;
        accu16 = accu16 + tmp * tmp;
    }

    FAISS_ALWAYS_INLINE void add_16_components_2(
            simd16float32 x,
            simd16float32 y_2) {
        simd16float32 tmp = y_2 - x;
        accu16 = accu16 + tmp * tmp;
    }

    FAISS_ALWAYS_INLINE void fmadd_16_components_2(
            simd16float32 x,
            simd16float32 y_2) {
        simd16float32 tmp = y_2 - x;
        accu16 = fmadd(tmp, tmp, accu16);
    }

    FAISS_ALWAYS_INLINE float result_16() {
        return horizontal_add(accu16);
    }

    static void adjust_query_for_raw_decode(
            const float* x,
            float* q_adj,
            size_t d,
            float vmin,
            float vdiff,
            float& scale_factor,
            float& bias) {
        float inv_vdiff = (vdiff != 0) ? 1.0f / vdiff : 0.0f;
        for (size_t i = 0; i < d; i++) {
            q_adj[i] = (x[i] - vmin) * inv_vdiff;
        }
        scale_factor = vdiff * vdiff;
        bias = 0;
    }
};

template <>
struct SimilarityIP<THE_LEVEL_TO_DISPATCH> {
    static constexpr int simdwidth = 16;
    static constexpr SIMDLevel simd_level = THE_LEVEL_TO_DISPATCH;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;

    const float *y, *yi;

    explicit SimilarityIP(const float* y_in) : y(y_in), yi(nullptr) {}

    simd16float32 accu16;

    FAISS_ALWAYS_INLINE void begin_16() {
        accu16.clear();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_16_components(simd16float32 x) {
        simd16float32 yiv(yi);
        yi += 16;
        accu16 = accu16 + yiv * x;
    }

    FAISS_ALWAYS_INLINE void add_16_components_2(
            simd16float32 x1,
            simd16float32 x2) {
        accu16 = accu16 + x1 * x2;
    }

    FAISS_ALWAYS_INLINE void fmadd_16_components_2(
            simd16float32 x1,
            simd16float32 x2) {
        accu16 = fmadd(x1, x2, accu16);
    }

    FAISS_ALWAYS_INLINE float result_16() {
        return horizontal_add(accu16);
    }

    static void adjust_query_for_raw_decode(
            const float* x,
            float* q_adj,
            size_t d,
            float vmin,
            float vdiff,
            float& scale_factor,
            float& bias) {
        float sum_q = 0;
        for (size_t i = 0; i < d; i++) {
            q_adj[i] = x[i];
            sum_q += x[i];
        }
        scale_factor = vdiff;
        bias = vmin * sum_q;
    }
};

/**********************************************************
 * Distance Computers
 **********************************************************/

namespace {

/// 16 lanes to 4: lanes j, j + 4, j + 8 and j + 12 summed into lane j.
FAISS_ALWAYS_INLINE __m128 reduce_16_to_4(__m512 a) {
    const __m256 hi =
            _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
    const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(a), hi);
    return _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
}

} // namespace

template <class Quantizer, class Similarity, bool four_acc>
struct DCTemplate<Quantizer, Similarity, THE_LEVEL_TO_DISPATCH, four_acc>
        : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    // Pre-adjusted query buffer for uniform quantizers
    std::vector<float> q_adj;
    float scale_factor = 0;
    float bias = 0;

    static constexpr bool has_decode_raw() {
        return requires(const Quantizer& q, const uint8_t* c, int i) {
            { q.decode_16_raw(c, i) };
        };
    }

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {
        if constexpr (has_decode_raw()) {
            q_adj.resize(d);
        }
    }

    /// The quantizer can decode a partial block, so d need not be a
    /// multiple of 16.
    static constexpr bool has_masked_tail() {
        return requires(const Quantizer& q, const uint8_t* c) {
            { q.reconstruct_16_components_masked(c, 0, __mmask16(0)) };
        };
    }

    /// Adds the partial last block, from component i, of a d that is not a
    /// multiple of 16.
    FAISS_ALWAYS_INLINE void add_tail(
            Similarity& sim,
            const float* x,
            const uint8_t* code,
            size_t i) const {
        if constexpr (has_masked_tail()) {
            if (i < quant.d) {
                const __mmask16 mask = __mmask16((1u << (quant.d - i)) - 1);
                sim.fmadd_16_components_2(
                        quant.reconstruct_16_components_masked(
                                code, static_cast<int>(i), mask),
                        simd16float32(_mm512_maskz_loadu_ps(mask, x + i)));
            }
        }
    }

    /// Similarity terms of one code with four accumulators.
    FAISS_ALWAYS_INLINE __m512
    accumulate_4(const float* x, const uint8_t* code) const {
        struct Acc : Similarity {
            Acc() : Similarity(nullptr) {}
        };
        Acc s[4];
        for (int j = 0; j < 4; j++) {
            s[j].begin_16();
        }
        const size_t d = quant.d;
        size_t i = 0;
        for (; i + 64 <= d; i += 64) {
            for (int j = 0; j < 4; j++) {
                s[j].fmadd_16_components_2(
                        quant.reconstruct_16_components(
                                code, static_cast<int>(i + 16 * j)),
                        simd16float32(x + i + 16 * j));
            }
        }
        for (; i + 16 <= d; i += 16) {
            s[0].fmadd_16_components_2(
                    quant.reconstruct_16_components(code, static_cast<int>(i)),
                    simd16float32(x + i));
        }
        add_tail(s[0], x, code, i);
        return _mm512_add_ps(
                _mm512_add_ps(s[0].accu16.f, s[1].accu16.f),
                _mm512_add_ps(s[2].accu16.f, s[3].accu16.f));
    }

    float compute_distance(const float* x, const uint8_t* code) const {
        if constexpr (four_acc) {
            return reduce_4(reduce_16_to_4(accumulate_4(x, code)));
        }
        Similarity sim(x);
        sim.begin_16();
        const size_t d16 = quant.d & ~size_t(15);
        for (size_t i = 0; i < d16; i += 16) {
            simd16float32 xi = quant.reconstruct_16_components(code, i);
            sim.add_16_components(xi);
        }
        add_tail(sim, x, code, d16);
        return sim.result_16();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_16();
        const size_t d16 = quant.d & ~size_t(15);
        for (size_t i = 0; i < d16; i += 16) {
            simd16float32 x1 = quant.reconstruct_16_components(code1, i);
            simd16float32 x2 = quant.reconstruct_16_components(code2, i);
            sim.add_16_components_2(x1, x2);
        }
        if constexpr (has_masked_tail()) {
            if (d16 < quant.d) {
                const __mmask16 mask = __mmask16((1u << (quant.d - d16)) - 1);
                const int i = static_cast<int>(d16);
                sim.add_16_components_2(
                        quant.reconstruct_16_components_masked(code1, i, mask),
                        quant.reconstruct_16_components_masked(code2, i, mask));
            }
        }
        return sim.result_16();
    }

    void set_query(const float* x) final {
        q = x;
        if constexpr (has_decode_raw()) {
            Sim::adjust_query_for_raw_decode(
                    x,
                    q_adj.data(),
                    quant.d,
                    quant.vmin,
                    quant.vdiff,
                    scale_factor,
                    bias);
        }
    }

    float query_to_code_predecoded(const uint8_t* code) const {
        Similarity sim(q_adj.data());
        sim.begin_16();
        for (size_t i = 0; i < quant.d; i += 16) {
            simd16float32 xi = quant.decode_16_raw(code, i);
            sim.add_16_components(xi);
        }
        return bias + scale_factor * sim.result_16();
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        if constexpr (has_decode_raw()) {
            return query_to_code_predecoded(code);
        } else {
            return compute_distance(q, code);
        }
    }

    void query_to_codes_batch_4(
            const uint8_t* code_0,
            const uint8_t* code_1,
            const uint8_t* code_2,
            const uint8_t* code_3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) const final {
        if constexpr (four_acc) {
            alignas(16) float dis[4];
            _mm_store_ps(
                    dis,
                    reduce_4x4(
                            reduce_16_to_4(accumulate_4(q, code_0)),
                            reduce_16_to_4(accumulate_4(q, code_1)),
                            reduce_16_to_4(accumulate_4(q, code_2)),
                            reduce_16_to_4(accumulate_4(q, code_3))));
            dis0 = dis[0];
            dis1 = dis[1];
            dis2 = dis[2];
            dis3 = dis[3];
            return;
        }
        Similarity sim0(q);
        Similarity sim1(q);
        Similarity sim2(q);
        Similarity sim3(q);

        sim0.begin_16();
        sim1.begin_16();
        sim2.begin_16();
        sim3.begin_16();

        const size_t d16 = quant.d & ~size_t(15);
        for (size_t i = 0; i < d16; i += 16) {
            simd16float32 xi0 = quant.reconstruct_16_components(code_0, i);
            simd16float32 xi1 = quant.reconstruct_16_components(code_1, i);
            simd16float32 xi2 = quant.reconstruct_16_components(code_2, i);
            simd16float32 xi3 = quant.reconstruct_16_components(code_3, i);
            sim0.add_16_components(xi0);
            sim1.add_16_components(xi1);
            sim2.add_16_components(xi2);
            sim3.add_16_components(xi3);
        }
        add_tail(sim0, q, code_0, d16);
        add_tail(sim1, q, code_1, d16);
        add_tail(sim2, q, code_2, d16);
        add_tail(sim3, q, code_3, d16);

        dis0 = sim0.result_16();
        dis1 = sim1.result_16();
        dis2 = sim2.result_16();
        dis3 = sim3.result_16();
    }
};

// QT_8bit + IP: the precomputed form of the AVX2 specialization, 16 dims per
// convert and FMA.
template <bool four_acc>
struct DCTemplate<
        QuantizerTemplate<
                Codec8bit<THE_LEVEL_TO_DISPATCH>,
                QuantizerTemplateScaling::NON_UNIFORM,
                THE_LEVEL_TO_DISPATCH>,
        SimilarityIP<THE_LEVEL_TO_DISPATCH>,
        THE_LEVEL_TO_DISPATCH,
        four_acc> : SQDistanceComputer {
    using Quantizer = QuantizerTemplate<
            Codec8bit<THE_LEVEL_TO_DISPATCH>,
            QuantizerTemplateScaling::NON_UNIFORM,
            THE_LEVEL_TO_DISPATCH>;
    using Sim = SimilarityIP<THE_LEVEL_TO_DISPATCH>;

    Quantizer quant;
    std::vector<float> a, rmin, qa;
    float bias = 0;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained), a(d), rmin(d), qa(d) {
        sq8::make_coefficients(trained.data(), d, a.data(), rmin.data());
    }

    void set_query(const float* x) final {
        q = x;
        bias = 0;
        for (size_t i = 0; i < quant.d; i++) {
            qa[i] = x[i] * a[i];
            bias += x[i] * rmin[i];
        }
    }

    static FAISS_ALWAYS_INLINE __m512 codes_16(const uint8_t* code) {
        return _mm512_cvtepi32_ps(
                _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)code)));
    }

    /// sum_i qa[i] * code[i] of N codes, in 4 lanes each. The N codes share
    /// each qa load. With four_acc, dims i + 16 * j of each 64 go to
    /// accumulator j of the code, so a code sums the same way for any N.
    template <size_t N>
    FAISS_ALWAYS_INLINE void accumulate(
            const uint8_t* const* code_ptrs,
            __m128* sums) const {
        constexpr size_t n_acc = four_acc ? 4 : 1;
        __m512 acc[N][n_acc];
        for (size_t n = 0; n < N; n++) {
            for (size_t j = 0; j < n_acc; j++) {
                acc[n][j] = _mm512_setzero_ps();
            }
        }
        const size_t d = quant.d;
        size_t i = 0;
        if constexpr (four_acc) {
            for (; i + 64 <= d; i += 64) {
                for (size_t j = 0; j < 4; j++) {
                    const __m512 qa16 = _mm512_loadu_ps(qa.data() + i + 16 * j);
                    for (size_t n = 0; n < N; n++) {
                        acc[n][j] = _mm512_fmadd_ps(
                                qa16,
                                codes_16(code_ptrs[n] + i + 16 * j),
                                acc[n][j]);
                    }
                }
            }
        }
        for (; i < d; i += 16) {
            const __m512 qa16 = _mm512_loadu_ps(qa.data() + i);
            for (size_t n = 0; n < N; n++) {
                acc[n][0] = _mm512_fmadd_ps(
                        qa16, codes_16(code_ptrs[n] + i), acc[n][0]);
            }
        }
        for (size_t n = 0; n < N; n++) {
            __m512 sum = acc[n][0];
            if constexpr (four_acc) {
                sum = _mm512_add_ps(
                        _mm512_add_ps(acc[n][0], acc[n][1]),
                        _mm512_add_ps(acc[n][2], acc[n][3]));
            }
            sums[n] = reduce_16_to_4(sum);
        }
    }

    float query_to_code(const uint8_t* code) const final {
        __m128 sum;
        accumulate<1>(&code, &sum);
        return bias + reduce_4(sum);
    }

    void query_to_codes_batch_4(
            const uint8_t* code_0,
            const uint8_t* code_1,
            const uint8_t* code_2,
            const uint8_t* code_3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) const final {
        const uint8_t* code_ptrs[4] = {code_0, code_1, code_2, code_3};
        __m128 sums[4];
        accumulate<4>(code_ptrs, sums);
        alignas(16) float dis[4];
        _mm_store_ps(dis, reduce_4x4(sums[0], sums[1], sums[2], sums[3]));
        dis0 = bias + dis[0];
        dis1 = bias + dis[1];
        dis2 = bias + dis[2];
        dis3 = bias + dis[3];
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        const uint8_t* c1 = codes + i * code_size;
        const uint8_t* c2 = codes + j * code_size;
        Sim sim(nullptr);
        sim.begin_16();
        for (size_t k = 0; k < quant.d; k += 16) {
            simd16float32 x1 = quant.reconstruct_16_components(c1, k);
            simd16float32 x2 = quant.reconstruct_16_components(c2, k);
            sim.add_16_components_2(x1, x2);
        }
        return sim.result_16();
    }
};

// Multi-query AVX-512 kernel for QT_8bit + L2 using K4-packed 12x32
// AVX-512 VNNI outer-product micro-GEMM (zero horizontal reductions!) with
// exact Cauchy-Schwarz lower-bound pruning, local top-k heap tightening, and
// exact FP32 SQ8 L2 rescoring of passing candidates.

template <bool four_acc>
struct IVFSQ8L2MultiQuery<DCTemplate<
        QuantizerTemplate<
                Codec8bit<THE_LEVEL_TO_DISPATCH>,
                QuantizerTemplateScaling::NON_UNIFORM,
                THE_LEVEL_TO_DISPATCH>,
        SimilarityL2<THE_LEVEL_TO_DISPATCH>,
        THE_LEVEL_TO_DISPATCH,
        four_acc>> {
    static constexpr bool enabled = true;

    size_t d = 0;
    std::vector<float> a;
    std::vector<float> a2;
    std::vector<float> rmin;
    std::vector<float> rmid;
    std::vector<float> centroid;
    std::vector<float> eff_mid;
    std::vector<float> e_buf;
    std::vector<float> e_norm2;
    std::vector<float> q_base;
    std::vector<float> w_tmp;
    std::vector<int8_t> wq_buf;
    std::vector<float> q_scale;
    std::vector<float> q_err;
    std::vector<float> l_thr;
    std::vector<uint8_t> h_built;
    std::vector<uint32_t> b_pack_buf;
    std::vector<float> tile_y;

    void init(size_t d_in, const std::vector<float>& trained) {
        d = d_in;
        a.resize(d);
        a2.resize(d);
        rmin.resize(d);
        rmid.resize(d);
        sq8::make_coefficients(trained.data(), d, a.data(), rmin.data());
        for (size_t i = 0; i < d; ++i) {
            a2[i] = a[i] * a[i];
            rmid[i] = rmin[i] + 128.0f * a[i];
        }
        centroid.resize(d);
        eff_mid.resize(d);
        w_tmp.resize(d);
    }

    static FAISS_ALWAYS_INLINE __m512 load_code_16(const uint8_t* code) {
        return _mm512_cvtepi32_ps(
                _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)code)));
    }

    static FAISS_ALWAYS_INLINE float exact_sq8_l2_avx512(
            const float* __restrict qx,
            const float* __restrict eff_ptr,
            const float* __restrict a_ptr,
            const uint8_t* __restrict c,
            size_t d) {
        const __m512 c128 = _mm512_set1_ps(128.0f);
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 32 <= d; i += 32) {
            __m512 eq0 = _mm512_sub_ps(
                    _mm512_loadu_ps(qx + i), _mm512_loadu_ps(eff_ptr + i));
            __m512 eq1 = _mm512_sub_ps(
                    _mm512_loadu_ps(qx + i + 16),
                    _mm512_loadu_ps(eff_ptr + i + 16));
            __m512 sc0 = _mm512_sub_ps(load_code_16(c + i), c128);
            __m512 sc1 = _mm512_sub_ps(load_code_16(c + i + 16), c128);
            __m512 d0 = _mm512_fnmadd_ps(sc0, _mm512_loadu_ps(a_ptr + i), eq0);
            __m512 d1 = _mm512_fnmadd_ps(
                    sc1, _mm512_loadu_ps(a_ptr + i + 16), eq1);
            s0 = _mm512_fmadd_ps(d0, d0, s0);
            s1 = _mm512_fmadd_ps(d1, d1, s1);
        }
        for (; i < d; i += 16) {
            __m512 eq0 = _mm512_sub_ps(
                    _mm512_loadu_ps(qx + i), _mm512_loadu_ps(eff_ptr + i));
            __m512 sc0 = _mm512_sub_ps(load_code_16(c + i), c128);
            __m512 d0 = _mm512_fnmadd_ps(sc0, _mm512_loadu_ps(a_ptr + i), eq0);
            s0 = _mm512_fmadd_ps(d0, d0, s0);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    }

    static FAISS_ALWAYS_INLINE void exact_sq8_l2_batch_4_avx512(
            const float* __restrict qx,
            const float* __restrict eff_ptr,
            const float* __restrict a_ptr,
            const uint8_t* __restrict c0,
            const uint8_t* __restrict c1,
            const uint8_t* __restrict c2,
            const uint8_t* __restrict c3,
            size_t d,
            float out[4]) {
        const __m512 c128 = _mm512_set1_ps(128.0f);
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps();
        __m512 s3 = _mm512_setzero_ps();
        for (size_t i = 0; i < d; i += 16) {
            const __m512 eq = _mm512_sub_ps(
                    _mm512_loadu_ps(qx + i), _mm512_loadu_ps(eff_ptr + i));
            const __m512 av = _mm512_loadu_ps(a_ptr + i);
            const __m512 d0 = _mm512_fnmadd_ps(
                    _mm512_sub_ps(load_code_16(c0 + i), c128), av, eq);
            const __m512 d1 = _mm512_fnmadd_ps(
                    _mm512_sub_ps(load_code_16(c1 + i), c128), av, eq);
            const __m512 d2 = _mm512_fnmadd_ps(
                    _mm512_sub_ps(load_code_16(c2 + i), c128), av, eq);
            const __m512 d3 = _mm512_fnmadd_ps(
                    _mm512_sub_ps(load_code_16(c3 + i), c128), av, eq);
            s0 = _mm512_fmadd_ps(d0, d0, s0);
            s1 = _mm512_fmadd_ps(d1, d1, s1);
            s2 = _mm512_fmadd_ps(d2, d2, s2);
            s3 = _mm512_fmadd_ps(d3, d3, s3);
        }
        out[0] = _mm512_reduce_add_ps(s0);
        out[1] = _mm512_reduce_add_ps(s1);
        out[2] = _mm512_reduce_add_ps(s2);
        out[3] = _mm512_reduce_add_ps(s3);
    }

    size_t scan_list_fp32_fallback(
            const float* eff_rmin_ptr,
            size_t nq,
            const float* const* queries,
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            InvertedListScanner::MultiQueryHits* hits) {
        if (e_buf.size() < nq * d) {
            e_buf.resize(nq * d);
        }
        if (e_norm2.size() < nq) {
            e_norm2.resize(nq);
        }
        for (size_t q = 0; q < nq; ++q) {
            const float* qx = queries[q];
            float* eq = e_buf.data() + q * d;
            __m512 nacc0 = _mm512_setzero_ps(), nacc1 = _mm512_setzero_ps();
            size_t i = 0;
            for (; i + 32 <= d; i += 32) {
                __m512 e0 = _mm512_sub_ps(
                        _mm512_loadu_ps(qx + i),
                        _mm512_loadu_ps(eff_rmin_ptr + i));
                __m512 e1 = _mm512_sub_ps(
                        _mm512_loadu_ps(qx + i + 16),
                        _mm512_loadu_ps(eff_rmin_ptr + i + 16));
                nacc0 = _mm512_fmadd_ps(e0, e0, nacc0);
                nacc1 = _mm512_fmadd_ps(e1, e1, nacc1);
                _mm512_storeu_ps(eq + i, e0);
                _mm512_storeu_ps(eq + i + 16, e1);
            }
            for (; i < d; i += 16) {
                __m512 e0 = _mm512_sub_ps(
                        _mm512_loadu_ps(qx + i),
                        _mm512_loadu_ps(eff_rmin_ptr + i));
                nacc0 = _mm512_fmadd_ps(e0, e0, nacc0);
                _mm512_storeu_ps(eq + i, e0);
            }
            e_norm2[q] = _mm512_reduce_add_ps(_mm512_add_ps(nacc0, nacc1));
        }

        constexpr size_t kTileY = 48;
        if (tile_y.size() < kTileY * d) {
            tile_y.resize(kTileY * d);
        }
        alignas(64) float y_norms[kTileY];
        alignas(64) float ip_buf[4 * kTileY];
        const float* a_ptr = a.data();
        const float eps_margin =
                std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);

        for (size_t j0 = 0; j0 < list_size; j0 += kTileY) {
            const size_t bny = std::min(kTileY, list_size - j0);
            for (size_t jj = 0; jj < bny; ++jj) {
                const uint8_t* cj = codes + (j0 + jj) * d;
                float* yj = tile_y.data() + jj * d;
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                size_t i = 0;
                for (; i + 32 <= d; i += 32) {
                    __m512 v0 = _mm512_mul_ps(
                            load_code_16(cj + i), _mm512_loadu_ps(a_ptr + i));
                    __m512 v1 = _mm512_mul_ps(
                            load_code_16(cj + i + 16),
                            _mm512_loadu_ps(a_ptr + i + 16));
                    _mm512_storeu_ps(yj + i, v0);
                    _mm512_storeu_ps(yj + i + 16, v1);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                }
                for (; i < d; i += 16) {
                    __m512 v0 = _mm512_mul_ps(
                            load_code_16(cj + i), _mm512_loadu_ps(a_ptr + i));
                    _mm512_storeu_ps(yj + i, v0);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                }
                y_norms[jj] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
            }
            size_t qi = 0;
            for (; qi + 4 <= nq; qi += 4) {
                const float* q0 = e_buf.data() + (qi + 0) * d;
                const float* q1 = e_buf.data() + (qi + 1) * d;
                const float* q2 = e_buf.data() + (qi + 2) * d;
                const float* q3 = e_buf.data() + (qi + 3) * d;
                const float* qs[4] = {q0, q1, q2, q3};
                fvec_ip_4q_block<SIMDLevel::AVX512>(
                        q0, q1, q2, q3, tile_y.data(), d, bny, ip_buf);
                for (size_t u = 0; u < 4; ++u) {
                    auto& hq = hits[qi + u];
                    const float tq = hq.threshold;
                    const float enq = e_norm2[qi + u];
                    const float* ip_q = ip_buf + u * bny;
                    for (size_t jj = 0; jj < bny; ++jj) {
                        const float nsum = enq + y_norms[jj];
                        const float lb =
                                nsum - 2.0f * ip_q[jj] - nsum * eps_margin;
                        if (lb < tq) {
                            const float exact = fvec_L2sqr<SIMDLevel::AVX512>(
                                    qs[u], tile_y.data() + jj * d, d);
                            if (exact < tq) {
                                hq.dis.push_back(exact);
                                hq.ids.push_back(ids[j0 + jj]);
                            }
                        }
                    }
                }
            }
            for (; qi < nq; ++qi) {
                const float* q0 = e_buf.data() + qi * d;
                auto& h0 = hits[qi];
                const float t0 = h0.threshold;
                for (size_t jj = 0; jj < bny; ++jj) {
                    const float dj = fvec_L2sqr<SIMDLevel::AVX512>(
                            q0, tile_y.data() + jj * d, d);
                    if (dj < t0) {
                        h0.dis.push_back(dj);
                        h0.ids.push_back(ids[j0 + jj]);
                    }
                }
            }
        }
        return nq * list_size;
    }

    size_t scan_list(
            const Index* quantizer,
            bool by_residual,
            size_t nq,
            const float* const* queries,
            idx_t list_no,
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            InvertedListScanner::MultiQueryHits* hits) {
        if (nq == 0 || list_size == 0) {
            return 0;
        }
#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        const bool use_vnni =
                x86_isa_caps::has_avx512_vnni() && d <= 65536 && (d & 3) == 0;
#else
        const bool use_vnni = false;
#endif
        if (!use_vnni) {
            const float* eff_rmin_ptr = rmin.data();
            if (by_residual) {
                quantizer->reconstruct(list_no, centroid.data());
                for (size_t i = 0; i < d; i += 16) {
                    __m512 v = _mm512_add_ps(
                            _mm512_loadu_ps(centroid.data() + i),
                            _mm512_loadu_ps(rmin.data() + i));
                    _mm512_storeu_ps(eff_mid.data() + i, v);
                }
                eff_rmin_ptr = eff_mid.data();
            }
            return scan_list_fp32_fallback(
                    eff_rmin_ptr, nq, queries, list_size, codes, ids, hits);
        }

        const float* eff_ptr = rmid.data();
        if (by_residual) {
            const auto* flat_q = dynamic_cast<const IndexFlat*>(quantizer);
            const float* c_ptr = nullptr;
            if (flat_q) {
                c_ptr = flat_q->get_xb() + static_cast<size_t>(list_no) * d;
            } else {
                quantizer->reconstruct(list_no, centroid.data());
                c_ptr = centroid.data();
            }
            for (size_t i = 0; i < d; i += 16) {
                __m512 v = _mm512_add_ps(
                        _mm512_loadu_ps(c_ptr + i),
                        _mm512_loadu_ps(rmid.data() + i));
                _mm512_storeu_ps(eff_mid.data() + i, v);
            }
            eff_ptr = eff_mid.data();
        }

        if (nq <= 2) {
            const float* a_ptr = a.data();
            for (size_t q = 0; q < nq; ++q) {
                auto& hq = hits[q];
                float local_thr = hq.threshold;
                bool hb = false;
                const float* qx = queries[q];
                size_t j = 0;
                for (; j + 4 <= list_size; j += 4) {
                    float ds[4];
                    exact_sq8_l2_batch_4_avx512(
                            qx,
                            eff_ptr,
                            a_ptr,
                            codes + (j + 0) * d,
                            codes + (j + 1) * d,
                            codes + (j + 2) * d,
                            codes + (j + 3) * d,
                            d,
                            ds);
                    for (size_t u = 0; u < 4; ++u) {
                        if (ds[u] < local_thr) {
                            gemm_vnni_detail::push_ivf_hit_bounded_dir<false>(
                                    hq, ds[u], ids[j + u], hb, local_thr);
                        }
                    }
                }
                for (; j < list_size; ++j) {
                    const float exact = exact_sq8_l2_avx512(
                            qx, eff_ptr, a_ptr, codes + j * d, d);
                    if (exact < local_thr) {
                        gemm_vnni_detail::push_ivf_hit_bounded_dir<false>(
                                hq, exact, ids[j], hb, local_thr);
                    }
                }
            }
            return nq * list_size;
        }

        if (e_norm2.size() < nq) {
            e_norm2.resize(nq);
            q_base.resize(nq);
        }
        if (wq_buf.size() < nq * d) {
            wq_buf.resize(nq * d);
        }
        if (q_scale.size() < nq) {
            q_scale.resize(nq);
            q_err.resize(nq);
            l_thr.resize(nq);
            h_built.resize(nq);
        }
        const size_t k4 = d >> 2;
        if (b_pack_buf.size() < k4 * 32 + 16) {
            b_pack_buf.resize(k4 * 32 + 16);
        }
        uint32_t* b_panel = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(b_pack_buf.data()) + 63) &
                ~uintptr_t(63));

        for (size_t q = 0; q < nq; ++q) {
            l_thr[q] = hits[q].threshold;
            h_built[q] = 0;
        }

        constexpr float qmax_f = 127.0f;
        constexpr int32_t qmax_i = 127;
        const float* a_ptr = a.data();
        const float* a2_ptr = a2.data();
        const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));

        for (size_t q = 0; q < nq; ++q) {
            const float* qx = queries[q];
            float* wt = w_tmp.data();
            __m512 nacc0 = _mm512_setzero_ps();
            __m512 nacc1 = _mm512_setzero_ps();
            __m512 vmax = _mm512_setzero_ps();
            size_t i = 0;
            for (; i + 32 <= d; i += 32) {
                __m512 e0 = _mm512_sub_ps(
                        _mm512_loadu_ps(qx + i), _mm512_loadu_ps(eff_ptr + i));
                __m512 e1 = _mm512_sub_ps(
                        _mm512_loadu_ps(qx + i + 16),
                        _mm512_loadu_ps(eff_ptr + i + 16));
                nacc0 = _mm512_fmadd_ps(e0, e0, nacc0);
                nacc1 = _mm512_fmadd_ps(e1, e1, nacc1);
                __m512 w0 = _mm512_mul_ps(e0, _mm512_loadu_ps(a_ptr + i));
                __m512 w1 = _mm512_mul_ps(e1, _mm512_loadu_ps(a_ptr + i + 16));
                _mm512_storeu_ps(wt + i, w0);
                _mm512_storeu_ps(wt + i + 16, w1);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(w0, sign_mask));
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(w1, sign_mask));
            }
            for (; i < d; i += 16) {
                __m512 e0 = _mm512_sub_ps(
                        _mm512_loadu_ps(qx + i), _mm512_loadu_ps(eff_ptr + i));
                nacc0 = _mm512_fmadd_ps(e0, e0, nacc0);
                __m512 w0 = _mm512_mul_ps(e0, _mm512_loadu_ps(a_ptr + i));
                _mm512_storeu_ps(wt + i, w0);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(w0, sign_mask));
            }
            e_norm2[q] = _mm512_reduce_add_ps(_mm512_add_ps(nacc0, nacc1));

            const float max_abs = _mm512_reduce_max_ps(vmax);
            int8_t* wqi = wq_buf.data() + q * d;
            if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
                std::memset(wqi, 0, d);
                q_scale[q] = 0.0f;
                q_base[q] = e_norm2[q];
                q_err[q] = std::isfinite(max_abs)
                        ? 0.0f
                        : std::numeric_limits<float>::infinity();
            } else {
                const float scale = max_abs / qmax_f;
                const float inv_scale = qmax_f / max_abs;
                const __m512 v_inv = _mm512_set1_ps(inv_scale);
                const __m512 v_sc = _mm512_set1_ps(scale);
                const __m512i v_lo = _mm512_set1_epi32(-qmax_i);
                const __m512i v_hi = _mm512_set1_epi32(qmax_i);
                __m512 err_acc = _mm512_setzero_ps();
                __m512i sum_qi = _mm512_setzero_si512();
                for (size_t k = 0; k < d; k += 16) {
                    __m512 w = _mm512_loadu_ps(wt + k);
                    __m512i qi32 = _mm512_cvtps_epi32(_mm512_mul_ps(w, v_inv));
                    qi32 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, qi32));
                    sum_qi = _mm512_add_epi32(sum_qi, qi32);
                    _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(wqi + k),
                            _mm512_cvtepi32_epi8(qi32));
                    __m512 rec = _mm512_mul_ps(_mm512_cvtepi32_ps(qi32), v_sc);
                    __m512 diff = _mm512_sub_ps(w, rec);
                    err_acc = _mm512_fmadd_ps(diff, diff, err_acc);
                }
                const int32_t sum_wq = _mm512_reduce_add_epi32(sum_qi);
                q_scale[q] = scale;
                q_base[q] = e_norm2[q] +
                        256.0f * scale * static_cast<float>(sum_wq);
                q_err[q] = std::sqrt(_mm512_reduce_add_ps(err_acc));
            }
        }

        // Process DB codes in L1D-hot panels of 32 vectors (12 KB at d=384)
        // using K4-packed 12x32 vpdpbusd outer-product micro-GEMM (zero
        // horizontal reductions!) + integer vpmaddwd s_norms + local top-k
        // tightening when tq == +INF.
        constexpr size_t kNR = 32;
        alignas(64) float y_norms[kNR];
        alignas(64) float s_norms[kNR];
        alignas(64) int32_t dot_out[12][kNR];
        const float eps_margin =
                std::min(1e-2f, 1e-4f + static_cast<float>(d) * 5e-7f);
        const __m512 c128_f = _mm512_set1_ps(128.0f);
        const __m512i c128_16 = _mm512_set1_epi16(128);

        for (size_t j0 = 0; j0 < list_size; j0 += kNR) {
            const size_t nr = std::min(kNR, list_size - j0);
            const uint8_t* tile_codes = codes + j0 * d;

            // Pack 32 DB u8 codes into K4-interleaved 12 KB L1D panel.
            gemm_vnni_detail::pack_u8_direct_k4<kNR>(
                    tile_codes, d, nr, b_panel);

            // Compute exact y_norms (FP32) and integer vpmaddwd s_norms.
            for (size_t jj = 0; jj < nr; ++jj) {
                const uint8_t* cj = tile_codes + jj * d;
                __m512 ys0 = _mm512_setzero_ps(), ys1 = _mm512_setzero_ps();
                __m512i cs_i = _mm512_setzero_si512();
                size_t i = 0;
                for (; i + 32 <= d; i += 32) {
                    const __m256i raw32 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(cj + i));
                    const __m512i sc16 =
                            _mm512_sub_epi16(_mm512_cvtepu8_epi16(raw32), c128_16);
                    cs_i = _mm512_add_epi32(cs_i, _mm512_madd_epi16(sc16, sc16));

                    __m512 c0 = _mm512_sub_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                                    _mm256_castsi256_si128(raw32))),
                            c128_f);
                    __m512 c1 = _mm512_sub_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                                    _mm256_extracti128_si256(raw32, 1))),
                            c128_f);
                    ys0 = _mm512_fmadd_ps(
                            _mm512_mul_ps(c0, c0), _mm512_loadu_ps(a2_ptr + i), ys0);
                    ys1 = _mm512_fmadd_ps(
                            _mm512_mul_ps(c1, c1),
                            _mm512_loadu_ps(a2_ptr + i + 16),
                            ys1);
                }
                for (; i < d; i += 16) {
                    const __m128i raw16 = _mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(cj + i));
                    const __m256i sc16 = _mm256_sub_epi16(
                            _mm256_cvtepu8_epi16(raw16), _mm256_set1_epi16(128));
                    cs_i = _mm512_add_epi32(
                            cs_i,
                            _mm512_castsi256_si512(
                                    _mm256_madd_epi16(sc16, sc16)));
                    __m512 c0 = _mm512_sub_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(raw16)),
                            c128_f);
                    ys0 = _mm512_fmadd_ps(
                            _mm512_mul_ps(c0, c0), _mm512_loadu_ps(a2_ptr + i), ys0);
                }
                y_norms[jj] = _mm512_reduce_add_ps(_mm512_add_ps(ys0, ys1));
                s_norms[jj] = std::sqrt(
                        static_cast<float>(_mm512_reduce_add_epi32(cs_i)));
            }

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
            auto screen_query_avx512 = [&](size_t q, const int32_t* dq) {
                auto& hq = hits[q];
                float local_thr = l_thr[q];
                bool hb = (h_built[q] != 0);
                const float enq = e_norm2[q];
                const float qb = q_base[q];
                const float m2_sc = -2.0f * q_scale[q];
                const float m2_err = 2.0f * q_err[q];
                const float* qx = queries[q];
                const __m512 v_enq = _mm512_set1_ps(enq);
                const __m512 v_qb = _mm512_set1_ps(qb);
                const __m512 v_m2sc = _mm512_set1_ps(m2_sc);
                const __m512 v_m2err = _mm512_set1_ps(m2_err);
                const __m512 v_eps = _mm512_set1_ps(eps_margin);
                __m512 v_tq = _mm512_set1_ps(local_thr);
                uint32_t pass[kNR];
                int np = 0;
                size_t jj = 0;
                for (; jj + 16 <= nr; jj += 16) {
                    const __m512 yn = _mm512_load_ps(y_norms + jj);
                    const __m512 sn = _mm512_load_ps(s_norms + jj);
                    const __m512 df = _mm512_cvtepi32_ps(
                            _mm512_load_si512(
                                    reinterpret_cast<const __m512i*>(dq + jj)));
                    const __m512 nsum = _mm512_add_ps(v_enq, yn);
                    __m512 lb = _mm512_fmadd_ps(
                            v_m2sc, df, _mm512_add_ps(v_qb, yn));
                    lb = _mm512_fnmadd_ps(v_m2err, sn, lb);
                    lb = _mm512_fnmadd_ps(nsum, v_eps, lb);
                    uint32_t mask = static_cast<uint32_t>(
                            _mm512_cmp_ps_mask(lb, v_tq, _CMP_NGE_UQ));
                    while (mask) {
                        pass[np++] =
                                static_cast<uint32_t>(jj + __builtin_ctz(mask));
                        mask &= mask - 1;
                    }
                }
                for (; jj < nr; ++jj) {
                    const float nsum = enq + y_norms[jj];
                    const float lb = qb + y_norms[jj] +
                            m2_sc * static_cast<float>(dq[jj]) -
                            m2_err * s_norms[jj] - nsum * eps_margin;
                    if (!(lb >= local_thr)) {
                        pass[np++] = static_cast<uint32_t>(jj);
                    }
                }
                int pi = 0;
                for (; pi + 4 <= np; pi += 4) {
                    float ds[4];
                    exact_sq8_l2_batch_4_avx512(
                            qx,
                            eff_ptr,
                            a_ptr,
                            tile_codes + pass[pi + 0] * d,
                            tile_codes + pass[pi + 1] * d,
                            tile_codes + pass[pi + 2] * d,
                            tile_codes + pass[pi + 3] * d,
                            d,
                            ds);
                    for (int u = 0; u < 4; ++u) {
                        if (ds[u] < local_thr) {
                            gemm_vnni_detail::push_ivf_hit_bounded_dir<false>(
                                    hq,
                                    ds[u],
                                    ids[j0 + pass[pi + u]],
                                    hb,
                                    local_thr);
                        }
                    }
                }
                for (; pi < np; ++pi) {
                    const uint32_t idx_j = pass[pi];
                    const float exact = exact_sq8_l2_avx512(
                            qx, eff_ptr, a_ptr, tile_codes + idx_j * d, d);
                    if (exact < local_thr) {
                        gemm_vnni_detail::push_ivf_hit_bounded_dir<false>(
                                hq, exact, ids[j0 + idx_j], hb, local_thr);
                    }
                }
                l_thr[q] = local_thr;
                h_built[q] = hb ? 1 : 0;
            };

            const uint32_t* wq_u32 =
                    reinterpret_cast<const uint32_t*>(wq_buf.data());
            for (size_t qi = 0; qi < nq; qi += 12) {
                const size_t m_cnt = std::min<size_t>(12, nq - qi);
                const uint32_t* qs[12];
                for (size_t u = 0; u < m_cnt; ++u) {
                    qs[u] = wq_u32 + (qi + u) * k4;
                }
                for (size_t u = m_cnt; u < 12; ++u) {
                    qs[u] = qs[0];
                }
                gemm_vnni_detail::micro_mx32_vnni_avx512(
                        m_cnt, qs, b_panel, k4, dot_out);
                for (size_t u = 0; u < m_cnt; ++u) {
                    screen_query_avx512(qi + u, dot_out[u]);
                }
            }
#endif
        }
        return nq * list_size;
    }
};

// Multi-query AVX-512 kernel for QT_8bit + IP using K4-packed 12x32
// AVX-512 VNNI outer-product micro-GEMM with exact Cauchy-Schwarz upper-bound
// pruning, local top-k min-heap tightening, and exact FP32 SQ8 IP rescoring.
template <bool four_acc>
struct IVFSQ8IPMultiQuery<DCTemplate<
        QuantizerTemplate<
                Codec8bit<THE_LEVEL_TO_DISPATCH>,
                QuantizerTemplateScaling::NON_UNIFORM,
                THE_LEVEL_TO_DISPATCH>,
        SimilarityIP<THE_LEVEL_TO_DISPATCH>,
        THE_LEVEL_TO_DISPATCH,
        four_acc>> {
    static constexpr bool enabled = true;

    size_t d = 0;
    std::vector<float> a;
    std::vector<float> rmin;
    std::vector<float> rmid;
    float rmid_norm = 0.0f;
    std::vector<float> q_base;
    std::vector<float> q_accu0;
    std::vector<float> q_fp_margin;
    std::vector<float> w_tmp;
    std::vector<int8_t> wq_buf;
    std::vector<float> q_scale;
    std::vector<float> q_err;
    std::vector<float> l_thr;
    std::vector<uint8_t> h_built;
    std::vector<uint32_t> b_pack_buf;
    std::vector<float> tile_y;

    void init(size_t d_in, const std::vector<float>& trained) {
        d = d_in;
        a.resize(d);
        rmin.resize(d);
        rmid.resize(d);
        sq8::make_coefficients(trained.data(), d, a.data(), rmin.data());
        double rn2 = 0.0;
        for (size_t i = 0; i < d; ++i) {
            rmid[i] = rmin[i] + 128.0f * a[i];
            rn2 += static_cast<double>(rmid[i]) * static_cast<double>(rmid[i]);
        }
        rmid_norm = static_cast<float>(std::sqrt(rn2));
        w_tmp.resize(d);
    }

    static FAISS_ALWAYS_INLINE __m512 load_code_16(const uint8_t* code) {
        return _mm512_cvtepi32_ps(
                _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)code)));
    }

    static FAISS_ALWAYS_INLINE float exact_sq8_ip_avx512(
            const float* __restrict qx,
            const float* __restrict rmid_ptr,
            const float* __restrict a_ptr,
            const uint8_t* __restrict c,
            size_t d) {
        const __m512 c128 = _mm512_set1_ps(128.0f);
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 32 <= d; i += 32) {
            __m512 y0 = _mm512_fmadd_ps(
                    _mm512_sub_ps(load_code_16(c + i), c128),
                    _mm512_loadu_ps(a_ptr + i),
                    _mm512_loadu_ps(rmid_ptr + i));
            __m512 y1 = _mm512_fmadd_ps(
                    _mm512_sub_ps(load_code_16(c + i + 16), c128),
                    _mm512_loadu_ps(a_ptr + i + 16),
                    _mm512_loadu_ps(rmid_ptr + i + 16));
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(qx + i), y0, s0);
            s1 = _mm512_fmadd_ps(_mm512_loadu_ps(qx + i + 16), y1, s1);
        }
        for (; i < d; i += 16) {
            __m512 y0 = _mm512_fmadd_ps(
                    _mm512_sub_ps(load_code_16(c + i), c128),
                    _mm512_loadu_ps(a_ptr + i),
                    _mm512_loadu_ps(rmid_ptr + i));
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(qx + i), y0, s0);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    }

    size_t scan_list(
            bool by_residual,
            size_t nq,
            const float* const* queries,
            const float* coarse_dis,
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            InvertedListScanner::MultiQueryHits* hits) {
        if (nq == 0 || list_size == 0) {
            return 0;
        }
#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
        const bool use_vnni =
                x86_isa_caps::has_avx512_vnni() && d <= 65536 && (d & 3) == 0;
#else
        const bool use_vnni = false;
#endif
        const float* a_ptr = a.data();
        const float* rmid_ptr = rmid.data();
        if (!use_vnni) {
            // FP32 decoded tile fallback
            constexpr size_t kTileY = 48;
            if (tile_y.size() < kTileY * d) {
                tile_y.resize(kTileY * d);
            }
            alignas(64) float ip_buf[4 * kTileY];
            const __m512 c128 = _mm512_set1_ps(128.0f);
            for (size_t j0 = 0; j0 < list_size; j0 += kTileY) {
                const size_t bny = std::min(kTileY, list_size - j0);
                for (size_t jj = 0; jj < bny; ++jj) {
                    const uint8_t* cj = codes + (j0 + jj) * d;
                    float* yj = tile_y.data() + jj * d;
                    for (size_t i = 0; i < d; i += 16) {
                        __m512 v = _mm512_fmadd_ps(
                                _mm512_sub_ps(load_code_16(cj + i), c128),
                                _mm512_loadu_ps(a_ptr + i),
                                _mm512_loadu_ps(rmid_ptr + i));
                        _mm512_storeu_ps(yj + i, v);
                    }
                }
                size_t qi = 0;
                for (; qi + 4 <= nq; qi += 4) {
                    fvec_ip_4q_block<SIMDLevel::AVX512>(
                            queries[qi + 0],
                            queries[qi + 1],
                            queries[qi + 2],
                            queries[qi + 3],
                            tile_y.data(),
                            d,
                            bny,
                            ip_buf);
                    for (size_t u = 0; u < 4; ++u) {
                        auto& hq = hits[qi + u];
                        const float tq = hq.threshold;
                        const float ac0 =
                                by_residual ? coarse_dis[qi + u] : 0.0f;
                        const float* ip_q = ip_buf + u * bny;
                        for (size_t jj = 0; jj < bny; ++jj) {
                            const float val = ac0 + ip_q[jj];
                            if (val > tq) {
                                hq.dis.push_back(val);
                                hq.ids.push_back(ids[j0 + jj]);
                            }
                        }
                    }
                }
                for (; qi < nq; ++qi) {
                    auto& h0 = hits[qi];
                    const float t0 = h0.threshold;
                    const float ac0 = by_residual ? coarse_dis[qi] : 0.0f;
                    for (size_t jj = 0; jj < bny; ++jj) {
                        const float val = ac0 +
                                fvec_inner_product<SIMDLevel::AVX512>(
                                        queries[qi],
                                        tile_y.data() + jj * d,
                                        d);
                        if (val > t0) {
                            h0.dis.push_back(val);
                            h0.ids.push_back(ids[j0 + jj]);
                        }
                    }
                }
            }
            return nq * list_size;
        }

        if (q_base.size() < nq) {
            q_base.resize(nq);
            q_accu0.resize(nq);
            q_fp_margin.resize(nq);
            q_scale.resize(nq);
            q_err.resize(nq);
            l_thr.resize(nq);
            h_built.resize(nq);
        }
        if (wq_buf.size() < nq * d) {
            wq_buf.resize(nq * d);
        }
        const size_t k4 = d >> 2;
        if (b_pack_buf.size() < k4 * 32 + 16) {
            b_pack_buf.resize(k4 * 32 + 16);
        }
        uint32_t* b_panel = reinterpret_cast<uint32_t*>(
                (reinterpret_cast<uintptr_t>(b_pack_buf.data()) + 63) &
                ~uintptr_t(63));

        for (size_t q = 0; q < nq; ++q) {
            l_thr[q] = hits[q].threshold;
            h_built[q] = 0;
        }

        constexpr float qmax_f = 127.0f;
        constexpr int32_t qmax_i = 127;
        const float sqrt_d_128 = 128.0f * std::sqrt(static_cast<float>(d));
        const __m512 sign_mask =
                _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));

        for (size_t q = 0; q < nq; ++q) {
            const float* qx = queries[q];
            const float ac0 = by_residual ? coarse_dis[q] : 0.0f;
            q_accu0[q] = ac0;
            float* wt = w_tmp.data();
            __m512 qn_acc = _mm512_setzero_ps();
            __m512 wn_acc = _mm512_setzero_ps();
            __m512 qr_acc = _mm512_setzero_ps();
            __m512 vmax = _mm512_setzero_ps();
            for (size_t i = 0; i < d; i += 16) {
                __m512 vq = _mm512_loadu_ps(qx + i);
                qn_acc = _mm512_fmadd_ps(vq, vq, qn_acc);
                qr_acc = _mm512_fmadd_ps(vq, _mm512_loadu_ps(rmid_ptr + i), qr_acc);
                __m512 vw = _mm512_mul_ps(vq, _mm512_loadu_ps(a_ptr + i));
                wn_acc = _mm512_fmadd_ps(vw, vw, wn_acc);
                _mm512_storeu_ps(wt + i, vw);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(vw, sign_mask));
            }
            const float q_norm = std::sqrt(_mm512_reduce_add_ps(qn_acc));
            const float w_norm = std::sqrt(_mm512_reduce_add_ps(wn_acc));
            const float q_dot_rmid = _mm512_reduce_add_ps(qr_acc);
            q_fp_margin[q] =
                    (std::abs(ac0) + q_norm * rmid_norm + w_norm * sqrt_d_128) *
                            2e-5f +
                    1e-5f;

            const float max_abs = _mm512_reduce_max_ps(vmax);
            int8_t* wqi = wq_buf.data() + q * d;
            if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
                std::memset(wqi, 0, d);
                q_scale[q] = 0.0f;
                q_base[q] = ac0 + q_dot_rmid;
                q_err[q] = std::isfinite(max_abs)
                        ? 0.0f
                        : std::numeric_limits<float>::infinity();
            } else {
                const float scale = max_abs / qmax_f;
                const float inv_scale = qmax_f / max_abs;
                const __m512 v_inv = _mm512_set1_ps(inv_scale);
                const __m512 v_sc = _mm512_set1_ps(scale);
                const __m512i v_lo = _mm512_set1_epi32(-qmax_i);
                const __m512i v_hi = _mm512_set1_epi32(qmax_i);
                __m512 err_acc = _mm512_setzero_ps();
                __m512i sum_qi = _mm512_setzero_si512();
                for (size_t k = 0; k < d; k += 16) {
                    __m512 w = _mm512_loadu_ps(wt + k);
                    __m512i qi32 = _mm512_cvtps_epi32(_mm512_mul_ps(w, v_inv));
                    qi32 = _mm512_max_epi32(v_lo, _mm512_min_epi32(v_hi, qi32));
                    sum_qi = _mm512_add_epi32(sum_qi, qi32);
                    _mm_storeu_si128(
                            reinterpret_cast<__m128i*>(wqi + k),
                            _mm512_cvtepi32_epi8(qi32));
                    __m512 rec = _mm512_mul_ps(_mm512_cvtepi32_ps(qi32), v_sc);
                    __m512 diff = _mm512_sub_ps(w, rec);
                    err_acc = _mm512_fmadd_ps(diff, diff, err_acc);
                }
                const int32_t sum_wq = _mm512_reduce_add_epi32(sum_qi);
                q_scale[q] = scale;
                q_base[q] = ac0 + q_dot_rmid -
                        128.0f * scale * static_cast<float>(sum_wq);
                q_err[q] = std::sqrt(_mm512_reduce_add_ps(err_acc));
            }
        }

        constexpr size_t kNR = 32;
        alignas(64) float s_norms[kNR];
        alignas(64) int32_t dot_out[12][kNR];
        const __m512i c128_16 = _mm512_set1_epi16(128);

        for (size_t j0 = 0; j0 < list_size; j0 += kNR) {
            const size_t nr = std::min(kNR, list_size - j0);
            const uint8_t* tile_codes = codes + j0 * d;

            gemm_vnni_detail::pack_u8_direct_k4<kNR>(
                    tile_codes, d, nr, b_panel);

            for (size_t jj = 0; jj < nr; ++jj) {
                const uint8_t* cj = tile_codes + jj * d;
                __m512i cs_i = _mm512_setzero_si512();
                size_t i = 0;
                for (; i + 32 <= d; i += 32) {
                    const __m256i raw32 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(cj + i));
                    const __m512i sc16 = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(raw32), c128_16);
                    cs_i = _mm512_add_epi32(
                            cs_i, _mm512_madd_epi16(sc16, sc16));
                }
                for (; i < d; i += 16) {
                    const __m128i raw16 = _mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(cj + i));
                    const __m256i sc16 = _mm256_sub_epi16(
                            _mm256_cvtepu8_epi16(raw16),
                            _mm256_set1_epi16(128));
                    cs_i = _mm512_add_epi32(
                            cs_i,
                            _mm512_castsi256_si512(
                                    _mm256_madd_epi16(sc16, sc16)));
                }
                s_norms[jj] = std::sqrt(
                        static_cast<float>(_mm512_reduce_add_epi32(cs_i)));
            }

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))
            const uint32_t* wq_u32 =
                    reinterpret_cast<const uint32_t*>(wq_buf.data());
            for (size_t qi = 0; qi < nq; qi += 12) {
                const size_t m_cnt = std::min<size_t>(12, nq - qi);
                const uint32_t* qs[12];
                for (size_t u = 0; u < m_cnt; ++u) {
                    qs[u] = wq_u32 + (qi + u) * k4;
                }
                for (size_t u = m_cnt; u < 12; ++u) {
                    qs[u] = qs[0];
                }
                gemm_vnni_detail::micro_mx32_vnni_avx512(
                        m_cnt, qs, b_panel, k4, dot_out);
                for (size_t u = 0; u < m_cnt; ++u) {
                    const size_t q = qi + u;
                    auto& hq = hits[q];
                    float local_thr = l_thr[q];
                    bool hb = (h_built[q] != 0);
                    const float qb_plus_m = q_base[q] + q_fp_margin[q];
                    const float sc = q_scale[q];
                    const float qerr = q_err[q];
                    const float ac0 = q_accu0[q];
                    const float* qx = queries[q];
                    const int32_t* dq = dot_out[u];

                    const __m512 v_qbm = _mm512_set1_ps(qb_plus_m);
                    const __m512 v_sc = _mm512_set1_ps(sc);
                    const __m512 v_err = _mm512_set1_ps(qerr);
                    __m512 v_tq = _mm512_set1_ps(local_thr);

                    size_t jj = 0;
                    for (; jj + 16 <= nr; jj += 16) {
                        const __m512 sn = _mm512_load_ps(s_norms + jj);
                        const __m512 df = _mm512_cvtepi32_ps(_mm512_load_si512(
                                reinterpret_cast<const __m512i*>(dq + jj)));
                        __m512 ub = _mm512_fmadd_ps(v_sc, df, v_qbm);
                        ub = _mm512_fmadd_ps(v_err, sn, ub);
                        uint32_t mask = static_cast<uint32_t>(
                                _mm512_cmp_ps_mask(ub, v_tq, _CMP_NLE_UQ));
                        while (mask) {
                            const size_t idx_j = jj + __builtin_ctz(mask);
                            mask &= mask - 1;
                            const float exact = ac0 +
                                    exact_sq8_ip_avx512(
                                            qx,
                                            rmid_ptr,
                                            a_ptr,
                                            tile_codes + idx_j * d,
                                            d);
                            if (exact > local_thr) {
                                gemm_vnni_detail::push_ivf_hit_bounded_dir<true>(
                                        hq,
                                        exact,
                                        ids[j0 + idx_j],
                                        hb,
                                        local_thr);
                                v_tq = _mm512_set1_ps(local_thr);
                            }
                        }
                    }
                    for (; jj < nr; ++jj) {
                        const float ub = qb_plus_m +
                                sc * static_cast<float>(dq[jj]) +
                                qerr * s_norms[jj];
                        if (!(ub <= local_thr)) {
                            const float exact = ac0 +
                                    exact_sq8_ip_avx512(
                                            qx,
                                            rmid_ptr,
                                            a_ptr,
                                            tile_codes + jj * d,
                                            d);
                            if (exact > local_thr) {
                                gemm_vnni_detail::push_ivf_hit_bounded_dir<true>(
                                        hq, exact, ids[j0 + jj], hb, local_thr);
                            }
                        }
                    }
                    l_thr[q] = local_thr;
                    h_built[q] = hb ? 1 : 0;
                }
            }
#endif
        }
        return nq * list_size;
    }
};

} // namespace scalar_quantizer

} // namespace faiss
