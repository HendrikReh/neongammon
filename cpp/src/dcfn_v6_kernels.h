// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Scalar and SIMD helpers shared by dcfn_v6_*.cpp.
#pragma once

#include "bgbot/dcfn_v6_features.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(BGBOT_DCFN_AVX2) && defined(__GNUC__) && !defined(__clang__) && !defined(__AVXVNNI__)
#include <cpuid.h>
#define BGBOT_DCFN_VNNI_PRAGMA 1
#endif

namespace bgbot::dcfn_v6 {

inline bool detect_avx_vnni() {
#if defined(BGBOT_DCFN_AVX2)
#if defined(BGBOT_DCFN_VNNI_PRAGMA)
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) || eax < 1) return false;
    __cpuid_count(7, 1, eax, ebx, ecx, edx);
    return (eax & (1u << 4)) != 0;
#elif defined(__AVXVNNI__)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

inline bool has_avx_vnni_runtime() {
    static const bool s_vnni = detect_avx_vnni();
    return s_vnni;
}

inline float fp16_to_fp32_scalar(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 15 + 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            f = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

#if defined(BGBOT_DCFN_AVX2)
static inline __m256 load_fp16x8_aligned(const uint16_t* p) {
#if defined(__F16C__)
    return _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
#else
    alignas(32) float tmp[8];
    for (int i = 0; i < 8; ++i) tmp[i] = fp16_to_fp32_scalar(p[i]);
    return _mm256_load_ps(tmp);
#endif
}

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#endif
static inline __m256i dpbusd_avx2_exact(__m256i acc, __m256i a_u8, __m256i b_i8) {
    const __m128i alo = _mm256_castsi256_si128(a_u8);
    const __m128i ahi = _mm256_extracti128_si256(a_u8, 1);
    const __m128i blo = _mm256_castsi256_si128(b_i8);
    const __m128i bhi = _mm256_extracti128_si256(b_i8, 1);
    const __m256i plo = _mm256_madd_epi16(_mm256_cvtepu8_epi16(alo), _mm256_cvtepi8_epi16(blo));
    const __m256i phi = _mm256_madd_epi16(_mm256_cvtepu8_epi16(ahi), _mm256_cvtepi8_epi16(bhi));
    const __m256i h   = _mm256_hadd_epi32(plo, phi);
    return _mm256_add_epi32(acc, _mm256_permute4x64_epi64(h, _MM_SHUFFLE(3, 1, 2, 0)));
}

template <bool UseVnni>
static inline __m256i dpbusd_dispatch(__m256i acc, __m256i a_u8, __m256i b_i8) {
#if defined(__AVXVNNI__) || defined(BGBOT_DCFN_VNNI_PRAGMA)
    if constexpr (UseVnni) {
        return _mm256_dpbusd_avx_epi32(acc, a_u8, b_i8);
    }
#endif
    return dpbusd_avx2_exact(acc, a_u8, b_i8);
}
#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC pop_options
#endif

static inline float quantize_row_u8_avx2(const float* __restrict x, int K, uint8_t* __restrict u_out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        const __m256 a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k +  0));
        const __m256 a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k +  8));
        const __m256 a2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k + 16));
        const __m256 a3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k + 24));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));
    }
    for (; k < K; k += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k)));
    }
    const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    const __m128 m64  = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    const __m128 m32  = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    const float max_abs = _mm_cvtss_f32(m32);

    if (max_abs <= 1e-12f) {
        std::memset(u_out, 128, static_cast<size_t>(K));
        return 0.0f;
    }

    const float scale_x = max_abs * (1.0f / 127.0f);
    const float inv_x   = 127.0f / max_abs;
    const __m256 vinv   = _mm256_set1_ps(inv_x);
    const __m256 vlo    = _mm256_set1_ps(-127.0f);
    const __m256 vhi    = _mm256_set1_ps(127.0f);
    const __m256i v128  = _mm256_set1_epi32(128);
    const __m256i perm  = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    k = 0;
    for (; k + 32 <= K; k += 32) {
        const __m256 f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k +  0), vinv), vlo), vhi);
        const __m256 f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k +  8), vinv), vlo), vhi);
        const __m256 f2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k + 16), vinv), vlo), vhi);
        const __m256 f3 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k + 24), vinv), vlo), vhi);
        const __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(f0), v128);
        const __m256i i1 = _mm256_add_epi32(_mm256_cvtps_epi32(f1), v128);
        const __m256i i2 = _mm256_add_epi32(_mm256_cvtps_epi32(f2), v128);
        const __m256i i3 = _mm256_add_epi32(_mm256_cvtps_epi32(f3), v128);
        const __m256i p16_a = _mm256_packs_epi32(i0, i1);
        const __m256i p16_b = _mm256_packs_epi32(i2, i3);
        const __m256i p8    = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p16_a, p16_b), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(u_out + k), p8);
    }
    for (; k < K; k += 16) {
        const __m256 f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k + 0), vinv), vlo), vhi);
        const __m256 f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k + 8), vinv), vlo), vhi);
        const __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(f0), v128);
        const __m256i i1 = _mm256_add_epi32(_mm256_cvtps_epi32(f1), v128);
        const __m256i p16 = _mm256_packs_epi32(i0, i1);
        const __m256i p8  = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p16, p16), perm);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(u_out + k), _mm256_castsi256_si128(p8));
    }
    return scale_x;
}
#elif defined(BGBOT_DCFN_NEON_I8MM)
static inline void load_fp16x8_neon(const uint16_t* p, float32x4_t& lo, float32x4_t& hi) {
    const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(p));
    lo = vcvt_f32_f16(vget_low_f16(h));
    hi = vcvt_high_f32_f16(h);
}

static inline float quantize_row_u8_neon(const float* __restrict x, int K, uint8_t* __restrict u_out) {
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    float32x4_t vmax2 = vdupq_n_f32(0.0f);
    float32x4_t vmax3 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + k +  0)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + k +  4)));
        vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(x + k +  8)));
        vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(x + k + 12)));
    }
    float32x4_t vmax = vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3));
    for (; k < K; k += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + k)));
    }
    const float max_abs = vmaxvq_f32(vmax);
    if (max_abs <= 1e-12f) {
        std::memset(u_out, 128, static_cast<size_t>(K));
        return 0.0f;
    }

    const float scale_x = max_abs * (1.0f / 127.0f);
    const float inv_x = 127.0f / max_abs;
    const float32x4_t vinv = vdupq_n_f32(inv_x);
    const float32x4_t vlo = vdupq_n_f32(-127.0f);
    const float32x4_t vhi = vdupq_n_f32(127.0f);
    const int32x4_t v128 = vdupq_n_s32(128);

    k = 0;
    for (; k + 16 <= K; k += 16) {
        const float32x4_t f0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x + k +  0), vinv), vlo), vhi);
        const float32x4_t f1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x + k +  4), vinv), vlo), vhi);
        const float32x4_t f2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x + k +  8), vinv), vlo), vhi);
        const float32x4_t f3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(x + k + 12), vinv), vlo), vhi);
        const int32x4_t i0 = vaddq_s32(vcvtnq_s32_f32(f0), v128);
        const int32x4_t i1 = vaddq_s32(vcvtnq_s32_f32(f1), v128);
        const int32x4_t i2 = vaddq_s32(vcvtnq_s32_f32(f2), v128);
        const int32x4_t i3 = vaddq_s32(vcvtnq_s32_f32(f3), v128);
        const int16x8_t p16_lo = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        const int16x8_t p16_hi = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        const uint8x16_t p8 = vcombine_u8(vqmovun_s16(p16_lo), vqmovun_s16(p16_hi));
        vst1q_u8(u_out + k, p8);
    }
    return scale_x;
}
#endif

static inline float quantize_row_u8_scalar(const float* __restrict x, int K, uint8_t* __restrict u_out) {
#if defined(BGBOT_DCFN_AVX2)
    return quantize_row_u8_avx2(x, K, u_out);
#elif defined(BGBOT_DCFN_NEON_I8MM)
    return quantize_row_u8_neon(x, K, u_out);
#else
    float max_abs = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float a = std::abs(x[k]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= 1e-12f) {
        std::memset(u_out, 128, static_cast<size_t>(K));
        return 0.0f;
    }
    const float scale_x = max_abs * (1.0f / 127.0f);
    const float inv_x = 127.0f / max_abs;
    for (int k = 0; k < K; ++k) {
        const float v = std::clamp(std::nearbyint(x[k] * inv_x), -127.0f, 127.0f);
        u_out[k] = static_cast<uint8_t>(static_cast<int>(v) + 128);
    }
    return scale_x;
#endif
}

} // namespace bgbot::dcfn_v6
