/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

namespace faiss {

namespace x86_isa_caps {

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(_M_X64))

struct Caps {
    bool avx512_vnni = false;
    bool avx512_bf16 = false;
    bool avx512_vbmi = false;
};

inline const Caps& detect() {
    static const Caps caps = []() {
        Caps c{};
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        asm volatile("cpuid"
                     : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                     : "a"(1), "c"(0));
        const bool has_osxsave = (ecx & (1u << 27)) != 0;
        if (!has_osxsave) {
            return c;
        }
        unsigned int xcr0_lo = 0, xcr0_hi = 0;
        asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        // Require XMM, YMM, opmask, ZMM_Hi256, Hi16_ZMM OS state saving.
        if ((xcr0_lo & 0xE6u) != 0xE6u) {
            return c;
        }

        unsigned int max_leaf = 0;
        asm volatile("cpuid"
                     : "=a"(max_leaf), "=b"(ebx), "=c"(ecx), "=d"(edx)
                     : "a"(0), "c"(0));
        if (max_leaf < 7) {
            return c;
        }

        unsigned int subleaf_max = 0;
        asm volatile("cpuid"
                     : "=a"(subleaf_max), "=b"(ebx), "=c"(ecx), "=d"(edx)
                     : "a"(7), "c"(0));
        const bool base_avx512 = (ebx & (1u << 16)) != 0 && // AVX512F
                (ebx & (1u << 17)) != 0 &&                  // AVX512DQ
                (ebx & (1u << 30)) != 0 &&                  // AVX512BW
                (ebx & (1u << 31)) != 0;                    // AVX512VL
        if (!base_avx512) {
            return c;
        }
        c.avx512_vnni = (ecx & (1u << 11)) != 0;
        c.avx512_vbmi = (ecx & (1u << 1)) != 0;

        if (subleaf_max >= 1) {
            asm volatile("cpuid"
                         : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                         : "a"(7), "c"(1));
            c.avx512_bf16 = (eax & (1u << 5)) != 0;
        }
        return c;
    }();
    return caps;
}

inline bool has_avx512_vnni() {
#if defined(__AVX512VNNI__)
    return true;
#else
    return detect().avx512_vnni;
#endif
}

inline bool has_avx512_bf16() {
#if defined(__AVX512BF16__)
    return true;
#else
    return detect().avx512_bf16;
#endif
}

inline bool has_avx512_vbmi() {
#if defined(__AVX512VBMI__)
    return true;
#else
    return detect().avx512_vbmi;
#endif
}

#else

inline bool has_avx512_vnni() {
    return false;
}

inline bool has_avx512_bf16() {
    return false;
}

inline bool has_avx512_vbmi() {
    return false;
}

#endif

} // namespace x86_isa_caps

} // namespace faiss
