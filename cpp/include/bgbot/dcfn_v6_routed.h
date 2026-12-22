// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// UnifiedDcfnV6 (.dcfn v6 / v6.3): L2-Resident Macro-Specialist Hard-Routed
// Context-Factored INT8 + FP16-Stem + Incremental BG80 Direct Cubeful Engine.
//
// Apple Silicon M2+ (ARMv8.6-A + fp16 + dotprod + i8mm):
//   - Native FP16->FP32 stem & outcome head (`vld1q_f16` + `vcvt_f32_f16`/`vcvt_high_f32_f16`)
//   - Native NEON round-to-nearest-even dynamic row quantizer (`vcvtnq_s32_f32`)
//   - Native `i8mm` INT8 matrix-multiply (`vusmmlaq_s32`, 32 MACs/instr for MR>=2)
//     and dot-product (`vusdotq_s32` + `vpaddq_s32` for MR=1 / odd rows)
//   - Native NEON ReGLU, context-gated expert readout, and Cody-Waite fast exp
//
// Modal Linux x86-64:
//   - Preserves AVX2 / F16C / AVX-VNNI kernels cleanly under BGBOT_DCFN_AVX2.
#pragma once

#include "dcfn_v6_features.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#if defined(BGBOT_DCFN_AVX2) && defined(__GNUC__) && !defined(__clang__) && !defined(__AVXVNNI__)
#include <cpuid.h>
#define BGBOT_DCFN_VNNI_PRAGMA 1
#endif

namespace bgbot {

struct DcfnV6Header {
    uint32_t magic = 0x4E464344u; // "DCFN"
    uint32_t version = 6;
    uint32_t flags = 11;          // bit0: has_outcomes78, bit1: has_cubeless6, bit2: fp16_trunks, bit3: int8_vnni_trunks
    uint32_t n_cont_specs = 12;   // Kc in {1, 8, 12, 16, 20, 32, 35}
    uint32_t n_race_specs = 2;    // Kr in {1, 2}
    uint32_t cont_S = 192;        // Contact shared stem ReGLU width (pre-gate = 2*cont_S)
    uint32_t cont_B = 96;         // Contact specialist trunk width
    uint32_t cont_M = 128;        // Contact specialist block inner ReGLU width
    uint32_t cont_L = 2;          // Contact specialist block count
    uint32_t race_S = 128;        // Race shared stem ReGLU width (pre-gate = 2*race_S)
    uint32_t race_B = 64;         // Race specialist trunk width
    uint32_t race_M = 96;         // Race specialist block inner ReGLU width
    uint32_t race_L = 2;          // Race specialist block count
    uint32_t gate_dim = 32;       // Context-Factored ReGLU interaction width G (<= MAX_G)
    uint32_t n_experts = 16;      // E in {16, 32} Phase x Context bilinear value experts
    uint32_t router_hidden = 32;  // Rh (multiple of 16, <= MAX_RH)
};
static_assert(sizeof(DcfnV6Header) == 64, "DcfnV6Header must be 64 bytes");

namespace dcfn_v6 {

static constexpr int EMB_VOCAB      = 808;
static constexpr int CONT_GLOB_DIM  = 112; // [flags3, geom4, bg80, onehot_regime20, pad5]
static constexpr int DEEP_EXTRA_DIM = 32;  // Deep-backgame-only O(1) timing/prime/escape/exit features
static constexpr int DEEP_GLOB_DIM  = CONT_GLOB_DIM + DEEP_EXTRA_DIM; // 144 (v6.3 deep stems 14..19)
static constexpr int MAX_GLOB_DIM   = DEEP_GLOB_DIM;
static constexpr int RACE_GLOB_DIM  = 24;  // [flags3, geom4, race6, race_extra8, pad3]
static constexpr int CTX_DIM        = 23;
static constexpr int PHASE_DIM      = 16;
static constexpr int ROUTER_IN      = PHASE_DIM + CTX_DIM; // 39
static constexpr int MAX_SPECS      = 48;
static constexpr int MAX_S          = 256;
static constexpr int MAX_S2         = 512;
static constexpr int MAX_B          = 192;
static constexpr int MAX_M          = 256;
static constexpr int MAX_M2         = 512;
static constexpr int MAX_L          = 4;
static constexpr int MAX_G          = 48;
static constexpr int MAX_G2         = 96;
static constexpr int MAX_E          = 32;
static constexpr int MAX_HEAD_OUT   = 144; // [p_u(G), p_v(G), e_base(E), z_cl6(6)+pad(10)] <= 144
static constexpr int MAX_RH         = 64;
static constexpr int CHUNK_V6       = 24;  // 4 full MR=6 tiles

inline bool detect_avx_vnni() {
#if defined(BGBOT_DCFN_AVX2)
#if defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 7, 1);
    return (info[0] & (1 << 4)) != 0;
#elif defined(BGBOT_DCFN_VNNI_PRAGMA)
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

inline const char* simd_backend_name() {
#if defined(BGBOT_DCFN_NEON_I8MM)
    return "neon_i8mm_fp16";
#elif defined(BGBOT_DCFN_AVX2)
    return has_avx_vnni_runtime() ? "avx_vnni" : "avx2";
#elif defined(BGBOT_DCFN_NEON)
    return "neon_scalar_int8";
#else
    return "scalar";
#endif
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
static inline __m256 load_fp16x8(const uint16_t* p) {
#if defined(_MSC_VER) || defined(__F16C__)
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
#else
    alignas(32) float tmp[8];
    for (int i = 0; i < 8; ++i) tmp[i] = fp16_to_fp32_scalar(p[i]);
    return _mm256_load_ps(tmp);
#endif
}

static inline __m256 load_fp16x8_aligned(const uint16_t* p) {
#if defined(_MSC_VER) || defined(__F16C__)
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
#if defined(_MSC_VER) || defined(__AVXVNNI__) || defined(BGBOT_DCFN_VNNI_PRAGMA)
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

// Per-Channel Symmetric INT8 Packed Linear Layer.
//   - On ARM64 M2+ (`BGBOT_DCFN_NEON_I8MM`): packed [npan][K/8][8 output-pairs × 16B]
//     where each 16B vector holds [W[8*k8..+7, m0+2q], W[8*k8..+7, m0+2q+1]] so BOTH
//     `vusmmlaq_s32` (MR>=2, 32 MACs/instr) and `vusdotq_s32` (MR=1, 16 MACs/instr)
//     operate on the exact same L2-resident layout with zero extra memory.
//   - On x86-64 / scalar: packed [npan][K/4][64B] for AVX-VNNI `dpbusd`.
struct PackedLinearInt8 {
    int K = 0;
    int M = 0;
    int K4 = 0;
    int K8 = 0;
    int npan = 0;
    AlignedBufI8  W_vnni;         // npan * K * 16 bytes
    AlignedBufI32 neg_col_sum128; // [M] = -128 * sum_{k=0}^{K-1} W_i8[k, m]
    AlignedBuf    scale_w;        // [M] FP32
    AlignedBuf    bias;           // [M] FP32

    void pack_from_i8_km(int k_in, int m_out, const int8_t* w_km_i8, const float* sw_m, const float* b_m) {
        if ((k_in % 16) != 0 || (m_out % PW) != 0) {
            throw std::runtime_error("PackedLinearInt8 requires K % 16 == 0 and M % 16 == 0");
        }
        K = k_in;
        M = m_out;
        K4 = k_in / 4;
        K8 = k_in / 8;
        npan = m_out / PW;
        W_vnni.allocate(static_cast<size_t>(npan) * static_cast<size_t>(K4) * 64u);
        neg_col_sum128.allocate(static_cast<size_t>(M));
        scale_w.allocate(static_cast<size_t>(M));
        bias.allocate(static_cast<size_t>(M));
        std::memcpy(scale_w.ptr, sw_m, static_cast<size_t>(M) * sizeof(float));
        if (b_m) std::memcpy(bias.ptr, b_m, static_cast<size_t>(M) * sizeof(float));

        for (int m = 0; m < M; ++m) {
            int32_t csum = 0;
            for (int k = 0; k < K; ++k) {
                csum += static_cast<int32_t>(w_km_i8[static_cast<size_t>(k) * M + m]);
            }
            neg_col_sum128.ptr[m] = -128 * csum;
        }

#if defined(BGBOT_DCFN_NEON_I8MM)
        for (int p = 0; p < npan; ++p) {
            int8_t* pan_dst = W_vnni.ptr + static_cast<size_t>(p) * static_cast<size_t>(K8) * 128u;
            const int m0 = p * PW;
            for (int k8 = 0; k8 < K8; ++k8) {
                int8_t* step_dst = pan_dst + static_cast<size_t>(k8) * 128u;
                for (int q = 0; q < 8; ++q) {
                    const int ma = m0 + 2 * q;
                    const int mb = ma + 1;
                    for (int j = 0; j < 8; ++j) {
                        step_dst[q * 16 + j]     = w_km_i8[static_cast<size_t>(8 * k8 + j) * M + ma];
                        step_dst[q * 16 + 8 + j] = w_km_i8[static_cast<size_t>(8 * k8 + j) * M + mb];
                    }
                }
            }
        }
#else
        for (int p = 0; p < npan; ++p) {
            int8_t* pan_dst = W_vnni.ptr + static_cast<size_t>(p) * static_cast<size_t>(K4) * 64u;
            const int m0 = p * PW;
            for (int k4 = 0; k4 < K4; ++k4) {
                int8_t* step_dst = pan_dst + static_cast<size_t>(k4) * 64u;
                for (int u = 0; u < 8; ++u) {
                    for (int j = 0; j < 4; ++j) {
                        step_dst[u * 4 + j]      = w_km_i8[static_cast<size_t>(4 * k4 + j) * M + (m0 + u)];
                        step_dst[32 + u * 4 + j] = w_km_i8[static_cast<size_t>(4 * k4 + j) * M + (m0 + 8 + u)];
                    }
                }
            }
        }
#endif
    }

    void pack_from_fp16_km(int k_in, int m_out, const uint16_t* w_km_f16, const float* b_m_f32) {
        std::vector<float> wf(static_cast<size_t>(k_in) * static_cast<size_t>(m_out));
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = fp16_to_fp32_scalar(w_km_f16[i]);
        std::vector<float> sw(static_cast<size_t>(m_out), 1.0f / 127.0f);
        std::vector<int8_t> wi8(wf.size(), 0);
        for (int m = 0; m < m_out; ++m) {
            float wmax = 1e-8f;
            for (int k = 0; k < k_in; ++k) {
                wmax = std::max(wmax, std::abs(wf[static_cast<size_t>(k) * m_out + m]));
            }
            sw[static_cast<size_t>(m)] = wmax * (1.0f / 127.0f);
            const float inv = 127.0f / wmax;
            for (int k = 0; k < k_in; ++k) {
                const float q = std::clamp(std::nearbyint(wf[static_cast<size_t>(k) * m_out + m] * inv), -127.0f, 127.0f);
                wi8[static_cast<size_t>(k) * m_out + m] = static_cast<int8_t>(static_cast<int>(q));
            }
        }
        pack_from_i8_km(k_in, m_out, wi8.data(), sw.data(), b_m_f32);
    }
};

static constexpr int k_spec32_to_h20[32] = {
    0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 2, 13, 14, 15, 16, 17, 18, 19
};

static constexpr int k_spec35_to_h20[35] = {
    0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 2, 13, 14, 15, 16,
    17, 17, // 29=cont_escaper, 30=cont_container
    18, 18, // 31=snake_trapped, 32=snake_holder
    19, 19  // 33=massive_frontrunner, 34=massive_backgamer
};

inline int classify_deep_bg_role_fast(const Board& roller_b,
                                      const Board& post_b,
                                      int h20,
                                      int rp,
                                      int op)
{
    auto p2_escaper = [](const Board& b) -> bool {
        int on_board = b[0];
        for (int i = 1; i <= 24; ++i) if (b[i] < 0) on_board -= b[i];
        if (15 - on_board < CONTAINMENT_E_OFF_MIN) return false;
        int p1_max = -1;
        for (int i = 1; i <= 25; ++i) if (b[i] > 0) p1_max = i;
        int stragglers = (p1_max > 0) ? b[0] : 0;
        for (int i = 1; i <= 18; ++i)
            if (b[i] < 0 && p1_max > i) stragglers -= b[i];
        return stragglers >= 1 && stragglers <= CONTAINMENT_STRAGGLERS_MAX;
    };
    auto p1_snake = [](const Board& b) -> bool {
        int run = 0, best = 0, best_lo = 25;
        for (int i = 13; i <= 24; ++i) {
            run = (b[i] >= 2) ? run + 1 : 0;
            if (run > best) { best = run; best_lo = i - run + 1; }
        }
        if (best < SNAKE_PRIME_MIN_POINTS) return false;
        int straggler = b[0];
        for (int i = 1; i < best_lo; ++i) if (b[i] < 0) straggler -= b[i];
        if (straggler < 1) return false;
        int home = 0;
        for (int i = 19; i <= 24; ++i) if (b[i] < 0) home -= b[i];
        return home >= SNAKE_MIN_HOME;
    };
    auto p1_massive = [](const Board& b) -> bool {
        int anchors = 0, back = b[25];
        for (int i = 19; i <= 24; ++i) {
            if (b[i] >= 2) ++anchors;
            if (b[i] > 0) back += b[i];
        }
        return anchors >= MASSIVE_MIN_ANCHORS && (anchors >= MASSIVE_ALT_ANCHORS || back >= MASSIVE_BACK_MIN);
    };

    if (h20 == 17) {
        const bool roller_esc = p2_escaper(post_b);
        const bool opp_esc = p2_escaper(roller_b);
        if (opp_esc && !roller_esc) return 1;
        if (roller_esc && !opp_esc) return 0;
        return (rp > op) ? 1 : 0;
    }
    if (h20 == 18) {
        const bool roller_snk = p1_snake(roller_b);
        const bool opp_snk = p1_snake(post_b);
        if (roller_snk && !opp_snk) return 1;
        if (opp_snk && !roller_snk) return 0;
        return (rp > op) ? 1 : 0;
    }
    if (h20 == 19) {
        const bool roller_bg = (rp > op) && p1_massive(roller_b);
        const bool opp_bg = (op > rp) && p1_massive(post_b);
        if (roller_bg && !opp_bg) return 1;
        if (opp_bg && !roller_bg) return 0;
        return (rp > op) ? 1 : 0;
    }
    return 0;
}

inline void compute_deep_bg_extra32(const Board& rb, int true_h20, float* __restrict out32) {
    int p_outer_pips = 0, o_outer_pips = 0;
    int p_home_spares = 0, o_home_spares = 0;
    int p_outer_spares = 0, o_outer_spares = 0;
    int p_buried = 0, o_buried = 0;
    int p_opp_anc = 0, o_opp_anc = 0;
    int p_deep_back = rb[25], o_deep_back = rb[0];
    int p_on = rb[25], o_on = rb[0];
    int p_home_pts = 0, o_home_pts = 0;

    for (int pt = 1; pt <= 24; ++pt) {
        const int v = rb[pt];
        if (v > 0) {
            p_on += v;
            if (pt <= 2) p_buried += v;
            if (pt >= 3 && pt <= 6 && v > 2) p_home_spares += (v - 2);
            if (pt <= 6 && v >= 2) ++p_home_pts;
            if (pt >= 7 && pt <= 18) {
                p_outer_pips += v * pt;
                p_outer_spares += (v >= 2) ? (v - 2) : v;
            }
            if (pt >= 19) {
                p_deep_back += v;
                if (v >= 2) ++p_opp_anc;
            }
        } else if (v < 0) {
            const int av = -v;
            const int opt = 25 - pt;
            o_on += av;
            if (opt <= 2) o_buried += av;
            if (opt >= 3 && opt <= 6 && av > 2) o_home_spares += (av - 2);
            if (opt <= 6 && av >= 2) ++o_home_pts;
            if (opt >= 7 && opt <= 18) {
                o_outer_pips += av * opt;
                o_outer_spares += (av >= 2) ? (av - 2) : av;
            }
            if (opt >= 19) {
                o_deep_back += av;
                if (av >= 2) ++o_opp_anc;
            }
        }
    }

    int p_far_len = 0, p_far_lo = 25, o_far_len = 0, o_far_hi = 0;
    int p_any_len = 0, o_any_len = 0;
    int r_pf = 0, r_of = 0, r_pa = 0, r_oa = 0;
    for (int pt = 1; pt <= 24; ++pt) {
        const bool pm = (rb[pt] >= 2);
        const bool om = (rb[pt] <= -2);
        r_pa = pm ? (r_pa + 1) : 0;
        if (r_pa > p_any_len) p_any_len = r_pa;
        r_oa = om ? (r_oa + 1) : 0;
        if (r_oa > o_any_len) o_any_len = r_oa;
        if (pt >= 13) {
            r_pf = pm ? (r_pf + 1) : 0;
            if (r_pf > p_far_len) { p_far_len = r_pf; p_far_lo = pt - r_pf + 1; }
        }
        if (pt <= 12) {
            r_of = om ? (r_of + 1) : 0;
            if (r_of > o_far_len) { o_far_len = r_of; o_far_hi = pt; }
        }
    }
    int o_trapped_behind_p = (p_far_len >= 4) ? rb[0] : 0;
    if (p_far_len >= 4) {
        for (int pt = 1; pt < p_far_lo; ++pt) if (rb[pt] < 0) o_trapped_behind_p -= rb[pt];
    }
    int p_trapped_behind_o = (o_far_len >= 4) ? rb[25] : 0;
    if (o_far_len >= 4) {
        for (int pt = o_far_hi + 1; pt <= 24; ++pt) if (rb[pt] > 0) p_trapped_behind_o += rb[pt];
    }

    const float p_runway = std::clamp(static_cast<float>(p_outer_pips + 6 * p_home_spares - 4 * p_buried) / 120.0f, -1.0f, 2.5f);
    const float o_runway = std::clamp(static_cast<float>(o_outer_pips + 6 * o_home_spares - 4 * o_buried) / 120.0f, -1.0f, 2.5f);

    out32[0]  = std::min(2.0f, static_cast<float>(p_outer_pips) / 150.0f);
    out32[1]  = std::min(2.0f, static_cast<float>(o_outer_pips) / 150.0f);
    out32[2]  = static_cast<float>(p_home_spares) / 10.0f;
    out32[3]  = static_cast<float>(o_home_spares) / 10.0f;
    out32[4]  = static_cast<float>(p_outer_spares) / 10.0f;
    out32[5]  = static_cast<float>(o_outer_spares) / 10.0f;
    out32[6]  = static_cast<float>(p_buried) / 10.0f;
    out32[7]  = static_cast<float>(o_buried) / 10.0f;
    out32[8]  = p_runway;
    out32[9]  = o_runway;
    out32[10] = p_runway - o_runway;
    out32[11] = (p_outer_spares == 0 && p_home_spares <= 2) ? 1.0f : 0.0f;
    out32[12] = (o_outer_spares == 0 && o_home_spares <= 2) ? 1.0f : 0.0f;
    out32[13] = static_cast<float>(p_far_len) / 6.0f;
    out32[14] = static_cast<float>(o_far_len) / 6.0f;
    out32[15] = static_cast<float>(p_any_len) / 6.0f;
    out32[16] = static_cast<float>(o_any_len) / 6.0f;
    out32[17] = (p_far_len >= 4) ? (static_cast<float>(p_far_lo) / 24.0f) : 0.0f;
    out32[18] = (o_far_len >= 4) ? (static_cast<float>(25 - o_far_hi) / 24.0f) : 0.0f;
    out32[19] = static_cast<float>(p_trapped_behind_o) / 6.0f;
    out32[20] = static_cast<float>(o_trapped_behind_p) / 6.0f;
    out32[21] = static_cast<float>(p_opp_anc) / 4.0f;
    out32[22] = static_cast<float>(o_opp_anc) / 4.0f;
    out32[23] = static_cast<float>(p_deep_back) / 10.0f;
    out32[24] = static_cast<float>(o_deep_back) / 10.0f;
    out32[25] = static_cast<float>(std::clamp(15 - p_on, 0, 15)) / 15.0f;
    out32[26] = static_cast<float>(std::clamp(15 - o_on, 0, 15)) / 15.0f;
    out32[27] = static_cast<float>(p_home_pts) / 6.0f;
    out32[28] = static_cast<float>(o_home_pts) / 6.0f;
    out32[29] = (true_h20 == 17) ? 1.0f : 0.0f;
    out32[30] = (true_h20 == 18) ? 1.0f : 0.0f;
    out32[31] = (true_h20 == 19) ? 1.0f : 0.0f;
}

inline int map_contact20_to_spec(int h20, int n_cont_specs, bool race_lead = false, bool early_stage = false, int deep_role = 0) {
    const int c20 = std::clamp(h20, 0, 19);
    if (n_cont_specs <= 1) return 0;
    if (n_cont_specs == 35) {
        if (c20 >= 17) return 29 + (c20 - 17) * 2 + (deep_role ? 1 : 0);
        static constexpr int k_h20_base35[17] = {
            0, 2, 24, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
            25, 26, 27, 28
        };
        static constexpr int k_h20_split35[17] = {
            1, 1, 0, 2, 1, 1, 2, 2, 2, 2, 1, 2, 2,
            0, 0, 0, 0
        };
        const int mode = k_h20_split35[c20];
        const int off = (mode == 1) ? (race_lead ? 1 : 0) : ((mode == 2) ? (early_stage ? 1 : 0) : 0);
        return k_h20_base35[c20] + off;
    }
    if (n_cont_specs == 32) {
        static constexpr int k_h20_base32[20] = {
            0, 2, 24, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
            25, 26, 27, 28, 29, 30, 31
        };
        static constexpr int k_h20_split32[20] = {
            1, 1, 0, 2, 1, 1, 2, 2, 2, 2, 1, 2, 2,
            0, 0, 0, 0, 0, 0, 0
        };
        const int mode = k_h20_split32[c20];
        const int off = (mode == 1) ? (race_lead ? 1 : 0) : ((mode == 2) ? (early_stage ? 1 : 0) : 0);
        return k_h20_base32[c20] + off;
    }
    if (n_cont_specs >= 20) return std::clamp(c20, 0, n_cont_specs - 1);
    if (n_cont_specs == 16) {
        static constexpr int k_h20_to_macro16[20] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
            13, 13, 13, 13, 14, 15, 15
        };
        return k_h20_to_macro16[c20];
    }
    if (n_cont_specs == 12) {
        static constexpr int k_h20_to_macro12[20] = {
            0, 1, 2, 2, 1, 3, 4, 5, 6, 4, 7, 8, 8,
            9, 9, 9, 9, 10, 11, 11
        };
        return k_h20_to_macro12[c20];
    }
    if (n_cont_specs == 8) {
        static constexpr int k_h20_to_macro8[20] = {
            0, 1, 2, 2, 1, 1, 3, 2, 3, 3, 4, 4, 4,
            5, 5, 5, 5, 6, 7, 7
        };
        return k_h20_to_macro8[c20];
    }
    return std::clamp((c20 * n_cont_specs) / 20, 0, n_cont_specs - 1);
}

inline int classify_contact_regime20_from_meta(const Board& post_b,
                                               const Board& roller_b,
                                               const ContactAux56Meta& st)
{
    const uint32_t p_made = st.p_made;
    const uint32_t o_made = st.o_made_in_p_view;
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && snake_category(post_b))
        return 18;
    if (((15 - st.o_on) >= CONTAINMENT_E_OFF_MIN || (15 - st.p_on) >= CONTAINMENT_E_OFF_MIN) &&
        containment_category(post_b))
        return 17;

    const int p_opp_anc = hnfl_detail::popcnt32(p_made >> 18);
    const int o_opp_anc = hnfl_detail::popcnt32(o_made & 0x3Fu);
    if ((p_opp_anc >= 2 && st.p_pips > st.o_pips) || (o_opp_anc >= 2 && st.o_pips > st.p_pips)) {
        if (massive_category(post_b)) return 19;
        const auto cat = backgame_category(post_b);
        if (cat != BackgameCategory::NONE) return 13 + static_cast<int>(cat);
        if (backgame_phase(post_b) == BackgamePhase::EARLY_CONTAINMENT) return 16;
    }

    const auto pgp = hnfl_detail::classify_contact_game_plan_fast(post_b, st.p_on, st.o_on, st.p_pips, st.o_pips, p_made, o_made);
    const auto ogp = hnfl_detail::classify_contact_game_plan_fast(
        roller_b, st.o_on, st.p_on, st.o_pips, st.p_pips, hnfl_detail::reverse24(o_made), hnfl_detail::reverse24(p_made));
    const int p16 = std::clamp(game_plan_pair_index(pgp, ogp), 0, 15);
    static constexpr int k_pair_to_head13[16] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 10,
        11, 12, 10, 10
    };
    return k_pair_to_head13[p16];
}

inline int classify_and_encode_v6(const Board& roller_b,
                                  const Board& post_b,
                                  bool& out_contact_free,
                                  float* __restrict out112,
                                  ridge_detail::OutcomeLimits* out_lim = nullptr,
                                  int n_cont_specs = 8,
                                  int n_race_specs = 2,
                                  const Board* mover_base = nullptr,
                                  const float* saved_aux80 = nullptr,
                                  int base_front = 0,
                                  int* out_front = nullptr,
                                  int pinned_cont_regime20 = -1,
                                  int* out_raw_regime20 = nullptr)
{
    std::memset(out112, 0, CONT_GLOB_DIM * sizeof(float));
    int p_on = roller_b[25];
    int o_on = roller_b[0];
    int rp = p_on * 25;
    int op = o_on * 25;
    int max_p_pt = (p_on > 0) ? 25 : 0;
    int min_o_pt = (o_on > 0) ? 0 : 25;

    for (int pt = 1; pt <= 24; ++pt) {
        const int v = roller_b[pt];
        if (v > 0) {
            p_on += v;
            rp += v * pt;
            if (pt > max_p_pt) max_p_pt = pt;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            op += av * (25 - pt);
            if (pt < min_o_pt) min_o_pt = pt;
        }
    }

    const bool contact_free = (max_p_pt < min_o_pt);
    out_contact_free = contact_free;
    const auto lim = ridge_detail::outcome_limits(roller_b, contact_free);
    if (out_lim) *out_lim = lim;

    out112[0] = contact_free ? 1.0f : 0.0f;
    out112[1] = (p_on & 1) ? 1.0f : 0.0f;
    out112[2] = (o_on & 1) ? 1.0f : 0.0f;
    out112[3] = 0.5f * (lim.max_win - 1.0f);
    out112[4] = 0.5f * (lim.max_loss - 1.0f);
    out112[5] = 0.01f * static_cast<float>(op - rp);
    out112[6] = 0.005f * static_cast<float>(op + rp - 200);

    if (contact_free) {
        if (out_front) *out_front = 0;
        if (out_raw_regime20) *out_raw_regime20 = -1;
        int pon_r = 0, oon_r = 0;
        hnfl_detail::compute_race6_globals(post_b, pon_r, oon_r, out112 + 7);
        compute_race_extra8_v4(post_b, out112 + 13);
        if (n_race_specs <= 1) return n_cont_specs;
        return (std::max(rp, op) <= 70) ? n_cont_specs : (n_cont_specs + 1);
    }

    ContactAux56Meta st{};
    if (mover_base && saved_aux80) {
        const uint32_t dmask = board_diff_mask24(post_b, *mover_base);
        st = compute_contact_aux_bg80_delta(post_b, *mover_base, dmask, saved_aux80, base_front, out112 + 7, false);
    } else {
        st = compute_contact_aux_bg80(post_b, out112 + 7, false);
    }
    if (out_front) *out_front = st.front_in_opp_view;

    if (pinned_cont_regime20 >= 100) {
        const int p_spec = std::clamp(pinned_cont_regime20 - 100, 0, n_cont_specs - 1);
        if (n_cont_specs == 35 && p_spec >= 29) {
            const int true_h20 = std::clamp(classify_contact_regime20_from_meta(post_b, roller_b, st), 0, 19);
            if (out_raw_regime20) *out_raw_regime20 = true_h20;
            out112[87 + true_h20] = 1.0f;
            compute_deep_bg_extra32(roller_b, true_h20, out112 + CONT_GLOB_DIM);
            return p_spec;
        }
        const int h20 = (n_cont_specs == 35) ? k_spec35_to_h20[p_spec]
                      : ((n_cont_specs == 32) ? k_spec32_to_h20[p_spec] : std::clamp(p_spec, 0, 19));
        if (out_raw_regime20) *out_raw_regime20 = h20;
        out112[87 + h20] = 1.0f;
        return p_spec;
    }
    const int h20 = (pinned_cont_regime20 >= 0 && pinned_cont_regime20 < 20)
        ? pinned_cont_regime20
        : std::clamp(classify_contact_regime20_from_meta(post_b, roller_b, st), 0, 19);
    if (out_raw_regime20) *out_raw_regime20 = h20;
    out112[87 + h20] = 1.0f;
    const int deep_role = (n_cont_specs == 35 && h20 >= 17)
        ? classify_deep_bg_role_fast(roller_b, post_b, h20, rp, op)
        : 0;
    const int spec_id = map_contact20_to_spec(h20, n_cont_specs, op >= rp, (rp + op) >= 215, deep_role);
    if (n_cont_specs == 35 && spec_id >= 29) {
        compute_deep_bg_extra32(roller_b, h20, out112 + CONT_GLOB_DIM);
    }
    return spec_id;
}

inline int classify_v6_regime(const Board& roller_b, const Board& post_b, int n_cont_specs = 8, int n_race_specs = 2) {
    int p_on = roller_b[25], o_on = roller_b[0];
    int rp = p_on * 25, op = o_on * 25;
    int max_p_pt = (p_on > 0) ? 25 : 0;
    int min_o_pt = (o_on > 0) ? 0 : 25;
    for (int pt = 1; pt <= 24; ++pt) {
        const int v = roller_b[pt];
        if (v > 0) {
            p_on += v; rp += v * pt;
            if (pt > max_p_pt) max_p_pt = pt;
        } else if (v < 0) {
            const int av = -v; o_on += av; op += av * (25 - pt);
            if (pt < min_o_pt) min_o_pt = pt;
        }
    }
    if (max_p_pt < min_o_pt) {
        if (n_race_specs <= 1) return n_cont_specs;
        return (std::max(rp, op) <= 70) ? n_cont_specs : (n_cont_specs + 1);
    }
    const int h20 = std::clamp(hnfl_detail::classify_contact_regime20(post_b), 0, 19);
    const int deep_role = (n_cont_specs == 35 && h20 >= 17)
        ? classify_deep_bg_role_fast(roller_b, post_b, h20, rp, op)
        : 0;
    return map_contact20_to_spec(h20, n_cont_specs, op >= rp, (rp + op) >= 215, deep_role);
}

struct SpecialistV6 {
    int S = 0, B = 0, M = 0, L = 0, F = 0, G = 0, E = 0, Rh = 0;
    int head_out = 0; // 2*G + E + 16

    PackedLinearInt8 proj_h0;          // [S -> B] INT8
    PackedLinearInt8 blk_up[MAX_L];    // [B -> 2*M] INT8
    PackedLinearInt8 blk_dn[MAX_L];    // [M -> B] INT8
    PackedLinearInt8 head_board;       // [S+B -> 2*G + E + 16] INT8

    AlignedBuf U_ctx_uv;               // [23][2*G] FP32
    AlignedBuf b_ctx_uv;               // [2*G] FP32
    AlignedBuf W_g2;                   // [G][2*G] FP32 (flags bit 4)
    AlignedBuf U_ctx_uv2;              // [23][2*G] FP32
    AlignedBuf b_ctx_uv2;              // [2*G] FP32
    AlignedBuf W_egate;                // [G][E] FP32
    AlignedBuf W_r1;                   // [39][Rh] FP32
    AlignedBuf b_r1;                   // [Rh] FP32
    AlignedBuf W_r2;                   // [Rh][E] FP32
    AlignedBuf b_r2;                   // [E] FP32

    AlignedBufU16 W_out78_gec;         // [G + E + 6][OUT_PADDED] FP16
    AlignedBuf W_out78_ctx;            // [23][OUT_PADDED] FP32
    AlignedBuf b_out78;                // [OUT_PADDED] FP32
};

struct BoardSummaryV6 {
    int16_t spec_id = 0;
    ridge_detail::OutcomeLimits limits{};
    alignas(32) float phase16[PHASE_DIM]{};
    alignas(32) float head_buf[MAX_HEAD_OUT]{};
};

struct CompiledSpecCtxV6 {
    alignas(32) float c_uv[MAX_G2]{};
    alignas(32) float c_uv2[MAX_G2]{};
    alignas(32) float r_ctx_b[MAX_RH]{};
    alignas(32) float out78_ctx_b[OUT_PADDED]{};
};

struct CompiledCtxV6 {
    uint64_t cache_key = 0;
    CubeInfo cached_ci{};
    bool cached_ica = false;
    bool has_mask_cache = false;
    uint64_t spec_val_mask = 0;
    uint64_t spec_out_mask = 0;
    alignas(32) float ctx23[CTX_DIM]{};
    uint8_t mask78_cache[9][OUT_PADDED]{};
    CompiledSpecCtxV6 specs[MAX_SPECS]{};
};

struct SharedStemFp16 {
    int S = 0;
    int S2 = 0;
    int glob_dim = 0;
    AlignedBufU16 E_808;       // [808][2*S] FP16
    AlignedBufU16 W_glob;      // [glob_dim][2*S] FP16
    AlignedBuf b_stem;         // [2*S] FP32

    static inline void add_fp16_row(float* __restrict dst, const uint16_t* __restrict src, int M) {
#if defined(BGBOT_DCFN_AVX2)
        int m = 0;
        for (; m + 32 <= M; m += 32) {
            _mm256_storeu_ps(dst + m +  0, _mm256_add_ps(_mm256_loadu_ps(dst + m +  0), load_fp16x8_aligned(src + m +  0)));
            _mm256_storeu_ps(dst + m +  8, _mm256_add_ps(_mm256_loadu_ps(dst + m +  8), load_fp16x8_aligned(src + m +  8)));
            _mm256_storeu_ps(dst + m + 16, _mm256_add_ps(_mm256_loadu_ps(dst + m + 16), load_fp16x8_aligned(src + m + 16)));
            _mm256_storeu_ps(dst + m + 24, _mm256_add_ps(_mm256_loadu_ps(dst + m + 24), load_fp16x8_aligned(src + m + 24)));
        }
        for (; m + 8 <= M; m += 8) {
            _mm256_storeu_ps(dst + m, _mm256_add_ps(_mm256_loadu_ps(dst + m), load_fp16x8_aligned(src + m)));
        }
        for (; m < M; ++m) dst[m] += fp16_to_fp32_scalar(src[m]);
#elif defined(BGBOT_DCFN_NEON_I8MM)
        int m = 0;
        for (; m + 16 <= M; m += 16) {
            float32x4_t s0, s1, s2, s3;
            load_fp16x8_neon(src + m + 0, s0, s1);
            load_fp16x8_neon(src + m + 8, s2, s3);
            vst1q_f32(dst + m +  0, vaddq_f32(vld1q_f32(dst + m +  0), s0));
            vst1q_f32(dst + m +  4, vaddq_f32(vld1q_f32(dst + m +  4), s1));
            vst1q_f32(dst + m +  8, vaddq_f32(vld1q_f32(dst + m +  8), s2));
            vst1q_f32(dst + m + 12, vaddq_f32(vld1q_f32(dst + m + 12), s3));
        }
        for (; m + 8 <= M; m += 8) {
            float32x4_t s0, s1;
            load_fp16x8_neon(src + m, s0, s1);
            vst1q_f32(dst + m + 0, vaddq_f32(vld1q_f32(dst + m + 0), s0));
            vst1q_f32(dst + m + 4, vaddq_f32(vld1q_f32(dst + m + 4), s1));
        }
        for (; m < M; ++m) dst[m] += fp16_to_fp32_scalar(src[m]);
#else
        for (int m = 0; m < M; ++m) dst[m] += fp16_to_fp32_scalar(src[m]);
#endif
    }

    static inline void sub_fp16_row(float* __restrict dst, const uint16_t* __restrict src, int M) {
#if defined(BGBOT_DCFN_AVX2)
        int m = 0;
        for (; m + 32 <= M; m += 32) {
            _mm256_storeu_ps(dst + m +  0, _mm256_sub_ps(_mm256_loadu_ps(dst + m +  0), load_fp16x8_aligned(src + m +  0)));
            _mm256_storeu_ps(dst + m +  8, _mm256_sub_ps(_mm256_loadu_ps(dst + m +  8), load_fp16x8_aligned(src + m +  8)));
            _mm256_storeu_ps(dst + m + 16, _mm256_sub_ps(_mm256_loadu_ps(dst + m + 16), load_fp16x8_aligned(src + m + 16)));
            _mm256_storeu_ps(dst + m + 24, _mm256_sub_ps(_mm256_loadu_ps(dst + m + 24), load_fp16x8_aligned(src + m + 24)));
        }
        for (; m + 8 <= M; m += 8) {
            _mm256_storeu_ps(dst + m, _mm256_sub_ps(_mm256_loadu_ps(dst + m), load_fp16x8_aligned(src + m)));
        }
        for (; m < M; ++m) dst[m] -= fp16_to_fp32_scalar(src[m]);
#elif defined(BGBOT_DCFN_NEON_I8MM)
        int m = 0;
        for (; m + 16 <= M; m += 16) {
            float32x4_t s0, s1, s2, s3;
            load_fp16x8_neon(src + m + 0, s0, s1);
            load_fp16x8_neon(src + m + 8, s2, s3);
            vst1q_f32(dst + m +  0, vsubq_f32(vld1q_f32(dst + m +  0), s0));
            vst1q_f32(dst + m +  4, vsubq_f32(vld1q_f32(dst + m +  4), s1));
            vst1q_f32(dst + m +  8, vsubq_f32(vld1q_f32(dst + m +  8), s2));
            vst1q_f32(dst + m + 12, vsubq_f32(vld1q_f32(dst + m + 12), s3));
        }
        for (; m + 8 <= M; m += 8) {
            float32x4_t s0, s1;
            load_fp16x8_neon(src + m, s0, s1);
            vst1q_f32(dst + m + 0, vsubq_f32(vld1q_f32(dst + m + 0), s0));
            vst1q_f32(dst + m + 4, vsubq_f32(vld1q_f32(dst + m + 4), s1));
        }
        for (; m < M; ++m) dst[m] -= fp16_to_fp32_scalar(src[m]);
#else
        for (int m = 0; m < M; ++m) dst[m] -= fp16_to_fp32_scalar(src[m]);
#endif
    }

    inline int collect_active_emb_ids(const Board& post_b, int emb_ids[28], int out_bo4[4] = nullptr) const {
        int ne = 0;
        int p_on = post_b[25], o_on = post_b[0];
        for (int pt = 0; pt < 24; ++pt) {
            const int v = post_b[pt + 1];
            if (v != 0) {
                emb_ids[ne++] = pt * 31 + (std::clamp(v, -15, 15) + 15);
                if (v > 0) p_on += v;
                else o_on -= v;
            }
        }
        const int p_bar = std::clamp(post_b[25], 0, 15);
        const int o_bar = std::clamp(post_b[0], 0, 15);
        const int p_off = std::clamp(15 - p_on, 0, 15);
        const int o_off = std::clamp(15 - o_on, 0, 15);
        if (out_bo4) {
            out_bo4[0] = p_bar;
            out_bo4[1] = o_bar;
            out_bo4[2] = p_off;
            out_bo4[3] = o_off;
        }
        if (p_bar != 0) emb_ids[ne++] = 744 + p_bar;
        if (o_bar != 0) emb_ids[ne++] = 760 + o_bar;
        if (p_off != 0) emb_ids[ne++] = 776 + p_off;
        if (o_off != 0) emb_ids[ne++] = 792 + o_off;
        return ne;
    }

    inline void compute_preact(const Board& post_b,
                               const float* __restrict glob,
                               float* __restrict p0_out,
                               int out_bo4[4] = nullptr) const
    {
        int emb_ids[28];
        const int ne = collect_active_emb_ids(post_b, emb_ids, out_bo4);
        int kl[MAX_GLOB_DIM];
        int nk = 0;
        for (int k = 0; k < glob_dim; ++k) {
            if (glob[k] != 0.0f) kl[nk++] = k;
        }
#if defined(BGBOT_DCFN_AVX2)
        int m = 0;
        for (; m + 64 <= S2; m += 64) {
            __m256 a0 = _mm256_load_ps(b_stem.ptr + m +  0);
            __m256 a1 = _mm256_load_ps(b_stem.ptr + m +  8);
            __m256 a2 = _mm256_load_ps(b_stem.ptr + m + 16);
            __m256 a3 = _mm256_load_ps(b_stem.ptr + m + 24);
            __m256 a4 = _mm256_load_ps(b_stem.ptr + m + 32);
            __m256 a5 = _mm256_load_ps(b_stem.ptr + m + 40);
            __m256 a6 = _mm256_load_ps(b_stem.ptr + m + 48);
            __m256 a7 = _mm256_load_ps(b_stem.ptr + m + 56);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* er = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                a0 = _mm256_add_ps(a0, load_fp16x8_aligned(er +  0));
                a1 = _mm256_add_ps(a1, load_fp16x8_aligned(er +  8));
                a2 = _mm256_add_ps(a2, load_fp16x8_aligned(er + 16));
                a3 = _mm256_add_ps(a3, load_fp16x8_aligned(er + 24));
                a4 = _mm256_add_ps(a4, load_fp16x8_aligned(er + 32));
                a5 = _mm256_add_ps(a5, load_fp16x8_aligned(er + 40));
                a6 = _mm256_add_ps(a6, load_fp16x8_aligned(er + 48));
                a7 = _mm256_add_ps(a7, load_fp16x8_aligned(er + 56));
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const __m256 xv = _mm256_broadcast_ss(glob + k);
                const uint16_t* w = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                a0 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w +  0), a0);
                a1 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w +  8), a1);
                a2 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w + 16), a2);
                a3 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w + 24), a3);
                a4 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w + 32), a4);
                a5 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w + 40), a5);
                a6 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w + 48), a6);
                a7 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w + 56), a7);
            }
            _mm256_storeu_ps(p0_out + m +  0, a0);
            _mm256_storeu_ps(p0_out + m +  8, a1);
            _mm256_storeu_ps(p0_out + m + 16, a2);
            _mm256_storeu_ps(p0_out + m + 24, a3);
            _mm256_storeu_ps(p0_out + m + 32, a4);
            _mm256_storeu_ps(p0_out + m + 40, a5);
            _mm256_storeu_ps(p0_out + m + 48, a6);
            _mm256_storeu_ps(p0_out + m + 56, a7);
        }
        for (; m < S2; m += 16) {
            __m256 a0 = _mm256_load_ps(b_stem.ptr + m);
            __m256 a1 = _mm256_load_ps(b_stem.ptr + m + 8);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* er = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                a0 = _mm256_add_ps(a0, load_fp16x8_aligned(er));
                a1 = _mm256_add_ps(a1, load_fp16x8_aligned(er + 8));
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const __m256 xv = _mm256_broadcast_ss(glob + k);
                const uint16_t* w = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                a0 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w),     a0);
                a1 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(w + 8), a1);
            }
            _mm256_storeu_ps(p0_out + m,     a0);
            _mm256_storeu_ps(p0_out + m + 8, a1);
        }
#elif defined(BGBOT_DCFN_NEON_I8MM)
        int m = 0;
        for (; m + 32 <= S2; m += 32) {
            float32x4_t a0 = vld1q_f32(b_stem.ptr + m +  0);
            float32x4_t a1 = vld1q_f32(b_stem.ptr + m +  4);
            float32x4_t a2 = vld1q_f32(b_stem.ptr + m +  8);
            float32x4_t a3 = vld1q_f32(b_stem.ptr + m + 12);
            float32x4_t a4 = vld1q_f32(b_stem.ptr + m + 16);
            float32x4_t a5 = vld1q_f32(b_stem.ptr + m + 20);
            float32x4_t a6 = vld1q_f32(b_stem.ptr + m + 24);
            float32x4_t a7 = vld1q_f32(b_stem.ptr + m + 28);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* er = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                float32x4_t lo, hi;
                load_fp16x8_neon(er +  0, lo, hi); a0 = vaddq_f32(a0, lo); a1 = vaddq_f32(a1, hi);
                load_fp16x8_neon(er +  8, lo, hi); a2 = vaddq_f32(a2, lo); a3 = vaddq_f32(a3, hi);
                load_fp16x8_neon(er + 16, lo, hi); a4 = vaddq_f32(a4, lo); a5 = vaddq_f32(a5, hi);
                load_fp16x8_neon(er + 24, lo, hi); a6 = vaddq_f32(a6, lo); a7 = vaddq_f32(a7, hi);
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const float32x4_t xv = vdupq_n_f32(glob[k]);
                const uint16_t* w = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                float32x4_t lo, hi;
                load_fp16x8_neon(w +  0, lo, hi); a0 = vfmaq_f32(a0, xv, lo); a1 = vfmaq_f32(a1, xv, hi);
                load_fp16x8_neon(w +  8, lo, hi); a2 = vfmaq_f32(a2, xv, lo); a3 = vfmaq_f32(a3, xv, hi);
                load_fp16x8_neon(w + 16, lo, hi); a4 = vfmaq_f32(a4, xv, lo); a5 = vfmaq_f32(a5, xv, hi);
                load_fp16x8_neon(w + 24, lo, hi); a6 = vfmaq_f32(a6, xv, lo); a7 = vfmaq_f32(a7, xv, hi);
            }
            vst1q_f32(p0_out + m +  0, a0);
            vst1q_f32(p0_out + m +  4, a1);
            vst1q_f32(p0_out + m +  8, a2);
            vst1q_f32(p0_out + m + 12, a3);
            vst1q_f32(p0_out + m + 16, a4);
            vst1q_f32(p0_out + m + 20, a5);
            vst1q_f32(p0_out + m + 24, a6);
            vst1q_f32(p0_out + m + 28, a7);
        }
        for (; m < S2; m += 16) {
            float32x4_t a0 = vld1q_f32(b_stem.ptr + m +  0);
            float32x4_t a1 = vld1q_f32(b_stem.ptr + m +  4);
            float32x4_t a2 = vld1q_f32(b_stem.ptr + m +  8);
            float32x4_t a3 = vld1q_f32(b_stem.ptr + m + 12);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* er = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                float32x4_t lo, hi;
                load_fp16x8_neon(er + 0, lo, hi); a0 = vaddq_f32(a0, lo); a1 = vaddq_f32(a1, hi);
                load_fp16x8_neon(er + 8, lo, hi); a2 = vaddq_f32(a2, lo); a3 = vaddq_f32(a3, hi);
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const float32x4_t xv = vdupq_n_f32(glob[k]);
                const uint16_t* w = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                float32x4_t lo, hi;
                load_fp16x8_neon(w + 0, lo, hi); a0 = vfmaq_f32(a0, xv, lo); a1 = vfmaq_f32(a1, xv, hi);
                load_fp16x8_neon(w + 8, lo, hi); a2 = vfmaq_f32(a2, xv, lo); a3 = vfmaq_f32(a3, xv, hi);
            }
            vst1q_f32(p0_out + m +  0, a0);
            vst1q_f32(p0_out + m +  4, a1);
            vst1q_f32(p0_out + m +  8, a2);
            vst1q_f32(p0_out + m + 12, a3);
        }
#else
        std::memcpy(p0_out, b_stem.ptr, static_cast<size_t>(S2) * sizeof(float));
        for (int e = 0; e < ne; ++e) add_fp16_row(p0_out, E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2, S2);
        for (int i = 0; i < nk; ++i) {
            const int k = kl[i];
            const float xv = glob[k];
            const uint16_t* w = W_glob.ptr + static_cast<size_t>(k) * S2;
            for (int m = 0; m < S2; ++m) p0_out[m] += xv * fp16_to_fp32_scalar(w[m]);
        }
#endif
    }

    inline void compute_h0_direct(const Board& post_b,
                                  const float* __restrict glob,
                                  float* __restrict h0_out) const
    {
#if defined(BGBOT_DCFN_AVX2)
        int emb_ids[28];
        const int ne = collect_active_emb_ids(post_b, emb_ids, nullptr);
        int kl[MAX_GLOB_DIM];
        int nk = 0;
        for (int k = 0; k < glob_dim; ++k) {
            if (glob[k] != 0.0f) kl[nk++] = k;
        }
        const __m256 zero = _mm256_setzero_ps();
        int m = 0;
        for (; m + 32 <= S; m += 32) {
            __m256 u0 = _mm256_load_ps(b_stem.ptr + m +  0);
            __m256 u1 = _mm256_load_ps(b_stem.ptr + m +  8);
            __m256 u2 = _mm256_load_ps(b_stem.ptr + m + 16);
            __m256 u3 = _mm256_load_ps(b_stem.ptr + m + 24);
            __m256 v0 = _mm256_load_ps(b_stem.ptr + S + m +  0);
            __m256 v1 = _mm256_load_ps(b_stem.ptr + S + m +  8);
            __m256 v2 = _mm256_load_ps(b_stem.ptr + S + m + 16);
            __m256 v3 = _mm256_load_ps(b_stem.ptr + S + m + 24);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                u0 = _mm256_add_ps(u0, load_fp16x8_aligned(eu +  0));
                u1 = _mm256_add_ps(u1, load_fp16x8_aligned(eu +  8));
                u2 = _mm256_add_ps(u2, load_fp16x8_aligned(eu + 16));
                u3 = _mm256_add_ps(u3, load_fp16x8_aligned(eu + 24));
                v0 = _mm256_add_ps(v0, load_fp16x8_aligned(ev +  0));
                v1 = _mm256_add_ps(v1, load_fp16x8_aligned(ev +  8));
                v2 = _mm256_add_ps(v2, load_fp16x8_aligned(ev + 16));
                v3 = _mm256_add_ps(v3, load_fp16x8_aligned(ev + 24));
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const __m256 xv = _mm256_broadcast_ss(glob + k);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                const uint16_t* wv = wu + S;
                u0 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wu +  0), u0);
                u1 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wu +  8), u1);
                u2 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wu + 16), u2);
                u3 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wu + 24), u3);
                v0 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wv +  0), v0);
                v1 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wv +  8), v1);
                v2 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wv + 16), v2);
                v3 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wv + 24), v3);
            }
            _mm256_storeu_ps(h0_out + m +  0, _mm256_mul_ps(_mm256_max_ps(u0, zero), v0));
            _mm256_storeu_ps(h0_out + m +  8, _mm256_mul_ps(_mm256_max_ps(u1, zero), v1));
            _mm256_storeu_ps(h0_out + m + 16, _mm256_mul_ps(_mm256_max_ps(u2, zero), v2));
            _mm256_storeu_ps(h0_out + m + 24, _mm256_mul_ps(_mm256_max_ps(u3, zero), v3));
        }
        for (; m < S; m += 16) {
            __m256 u0 = _mm256_load_ps(b_stem.ptr + m);
            __m256 u1 = _mm256_load_ps(b_stem.ptr + m + 8);
            __m256 v0 = _mm256_load_ps(b_stem.ptr + S + m);
            __m256 v1 = _mm256_load_ps(b_stem.ptr + S + m + 8);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                u0 = _mm256_add_ps(u0, load_fp16x8_aligned(eu));
                u1 = _mm256_add_ps(u1, load_fp16x8_aligned(eu + 8));
                v0 = _mm256_add_ps(v0, load_fp16x8_aligned(ev));
                v1 = _mm256_add_ps(v1, load_fp16x8_aligned(ev + 8));
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const __m256 xv = _mm256_broadcast_ss(glob + k);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                const uint16_t* wv = wu + S;
                u0 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wu),     u0);
                u1 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wu + 8), u1);
                v0 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wv),     v0);
                v1 = _mm256_fmadd_ps(xv, load_fp16x8_aligned(wv + 8), v1);
            }
            _mm256_storeu_ps(h0_out + m,     _mm256_mul_ps(_mm256_max_ps(u0, zero), v0));
            _mm256_storeu_ps(h0_out + m + 8, _mm256_mul_ps(_mm256_max_ps(u1, zero), v1));
        }
#elif defined(BGBOT_DCFN_NEON_I8MM)
        int emb_ids[28];
        const int ne = collect_active_emb_ids(post_b, emb_ids, nullptr);
        int kl[MAX_GLOB_DIM];
        int nk = 0;
        for (int k = 0; k < glob_dim; ++k) {
            if (glob[k] != 0.0f) kl[nk++] = k;
        }
        const float32x4_t zero = vdupq_n_f32(0.0f);
        int m = 0;
        for (; m + 32 <= S; m += 32) {
            float32x4_t u0 = vld1q_f32(b_stem.ptr + m +  0);
            float32x4_t u1 = vld1q_f32(b_stem.ptr + m +  4);
            float32x4_t u2 = vld1q_f32(b_stem.ptr + m +  8);
            float32x4_t u3 = vld1q_f32(b_stem.ptr + m + 12);
            float32x4_t u4 = vld1q_f32(b_stem.ptr + m + 16);
            float32x4_t u5 = vld1q_f32(b_stem.ptr + m + 20);
            float32x4_t u6 = vld1q_f32(b_stem.ptr + m + 24);
            float32x4_t u7 = vld1q_f32(b_stem.ptr + m + 28);
            float32x4_t v0 = vld1q_f32(b_stem.ptr + S + m +  0);
            float32x4_t v1 = vld1q_f32(b_stem.ptr + S + m +  4);
            float32x4_t v2 = vld1q_f32(b_stem.ptr + S + m +  8);
            float32x4_t v3 = vld1q_f32(b_stem.ptr + S + m + 12);
            float32x4_t v4 = vld1q_f32(b_stem.ptr + S + m + 16);
            float32x4_t v5 = vld1q_f32(b_stem.ptr + S + m + 20);
            float32x4_t v6 = vld1q_f32(b_stem.ptr + S + m + 24);
            float32x4_t v7 = vld1q_f32(b_stem.ptr + S + m + 28);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(eu +  0, lo, hi); u0 = vaddq_f32(u0, lo); u1 = vaddq_f32(u1, hi);
                load_fp16x8_neon(eu +  8, lo, hi); u2 = vaddq_f32(u2, lo); u3 = vaddq_f32(u3, hi);
                load_fp16x8_neon(eu + 16, lo, hi); u4 = vaddq_f32(u4, lo); u5 = vaddq_f32(u5, hi);
                load_fp16x8_neon(eu + 24, lo, hi); u6 = vaddq_f32(u6, lo); u7 = vaddq_f32(u7, hi);
                load_fp16x8_neon(ev +  0, lo, hi); v0 = vaddq_f32(v0, lo); v1 = vaddq_f32(v1, hi);
                load_fp16x8_neon(ev +  8, lo, hi); v2 = vaddq_f32(v2, lo); v3 = vaddq_f32(v3, hi);
                load_fp16x8_neon(ev + 16, lo, hi); v4 = vaddq_f32(v4, lo); v5 = vaddq_f32(v5, hi);
                load_fp16x8_neon(ev + 24, lo, hi); v6 = vaddq_f32(v6, lo); v7 = vaddq_f32(v7, hi);
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const float32x4_t xv = vdupq_n_f32(glob[k]);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                const uint16_t* wv = wu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(wu +  0, lo, hi); u0 = vfmaq_f32(u0, xv, lo); u1 = vfmaq_f32(u1, xv, hi);
                load_fp16x8_neon(wu +  8, lo, hi); u2 = vfmaq_f32(u2, xv, lo); u3 = vfmaq_f32(u3, xv, hi);
                load_fp16x8_neon(wu + 16, lo, hi); u4 = vfmaq_f32(u4, xv, lo); u5 = vfmaq_f32(u5, xv, hi);
                load_fp16x8_neon(wu + 24, lo, hi); u6 = vfmaq_f32(u6, xv, lo); u7 = vfmaq_f32(u7, xv, hi);
                load_fp16x8_neon(wv +  0, lo, hi); v0 = vfmaq_f32(v0, xv, lo); v1 = vfmaq_f32(v1, xv, hi);
                load_fp16x8_neon(wv +  8, lo, hi); v2 = vfmaq_f32(v2, xv, lo); v3 = vfmaq_f32(v3, xv, hi);
                load_fp16x8_neon(wv + 16, lo, hi); v4 = vfmaq_f32(v4, xv, lo); v5 = vfmaq_f32(v5, xv, hi);
                load_fp16x8_neon(wv + 24, lo, hi); v6 = vfmaq_f32(v6, xv, lo); v7 = vfmaq_f32(v7, xv, hi);
            }
            vst1q_f32(h0_out + m +  0, vmulq_f32(vmaxq_f32(u0, zero), v0));
            vst1q_f32(h0_out + m +  4, vmulq_f32(vmaxq_f32(u1, zero), v1));
            vst1q_f32(h0_out + m +  8, vmulq_f32(vmaxq_f32(u2, zero), v2));
            vst1q_f32(h0_out + m + 12, vmulq_f32(vmaxq_f32(u3, zero), v3));
            vst1q_f32(h0_out + m + 16, vmulq_f32(vmaxq_f32(u4, zero), v4));
            vst1q_f32(h0_out + m + 20, vmulq_f32(vmaxq_f32(u5, zero), v5));
            vst1q_f32(h0_out + m + 24, vmulq_f32(vmaxq_f32(u6, zero), v6));
            vst1q_f32(h0_out + m + 28, vmulq_f32(vmaxq_f32(u7, zero), v7));
        }
        for (; m < S; m += 16) {
            float32x4_t u0 = vld1q_f32(b_stem.ptr + m +  0);
            float32x4_t u1 = vld1q_f32(b_stem.ptr + m +  4);
            float32x4_t u2 = vld1q_f32(b_stem.ptr + m +  8);
            float32x4_t u3 = vld1q_f32(b_stem.ptr + m + 12);
            float32x4_t v0 = vld1q_f32(b_stem.ptr + S + m +  0);
            float32x4_t v1 = vld1q_f32(b_stem.ptr + S + m +  4);
            float32x4_t v2 = vld1q_f32(b_stem.ptr + S + m +  8);
            float32x4_t v3 = vld1q_f32(b_stem.ptr + S + m + 12);
            for (int e = 0; e < ne; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(emb_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(eu + 0, lo, hi); u0 = vaddq_f32(u0, lo); u1 = vaddq_f32(u1, hi);
                load_fp16x8_neon(eu + 8, lo, hi); u2 = vaddq_f32(u2, lo); u3 = vaddq_f32(u3, hi);
                load_fp16x8_neon(ev + 0, lo, hi); v0 = vaddq_f32(v0, lo); v1 = vaddq_f32(v1, hi);
                load_fp16x8_neon(ev + 8, lo, hi); v2 = vaddq_f32(v2, lo); v3 = vaddq_f32(v3, hi);
            }
            for (int i = 0; i < nk; ++i) {
                const int k = kl[i];
                const float32x4_t xv = vdupq_n_f32(glob[k]);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(k) * S2 + m;
                const uint16_t* wv = wu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(wu + 0, lo, hi); u0 = vfmaq_f32(u0, xv, lo); u1 = vfmaq_f32(u1, xv, hi);
                load_fp16x8_neon(wu + 8, lo, hi); u2 = vfmaq_f32(u2, xv, lo); u3 = vfmaq_f32(u3, xv, hi);
                load_fp16x8_neon(wv + 0, lo, hi); v0 = vfmaq_f32(v0, xv, lo); v1 = vfmaq_f32(v1, xv, hi);
                load_fp16x8_neon(wv + 8, lo, hi); v2 = vfmaq_f32(v2, xv, lo); v3 = vfmaq_f32(v3, xv, hi);
            }
            vst1q_f32(h0_out + m +  0, vmulq_f32(vmaxq_f32(u0, zero), v0));
            vst1q_f32(h0_out + m +  4, vmulq_f32(vmaxq_f32(u1, zero), v1));
            vst1q_f32(h0_out + m +  8, vmulq_f32(vmaxq_f32(u2, zero), v2));
            vst1q_f32(h0_out + m + 12, vmulq_f32(vmaxq_f32(u3, zero), v3));
        }
#else
        alignas(64) float p0_tmp[MAX_S2];
        compute_preact(post_b, glob, p0_tmp, nullptr);
        apply_reglu_pair(p0_tmp, S, h0_out);
#endif
    }

    inline void apply_emb_delta_only(const Board& par_post_b,
                                     const int par_bo4[4],
                                     const Board& child_post_b,
                                     float* __restrict z_work) const
    {
        uint32_t pmask = board_diff_mask24(child_post_b, par_post_b);
        while (pmask) {
            const int pt = ctz32(pmask);
            pmask &= (pmask - 1u);
            const int old_v = par_post_b[pt + 1];
            const int new_v = child_post_b[pt + 1];
            if (old_v != 0) {
                const int id_old = pt * 31 + (std::clamp(old_v, -15, 15) + 15);
                sub_fp16_row(z_work, E_808.ptr + static_cast<size_t>(id_old) * S2, S2);
            }
            if (new_v != 0) {
                const int id_new = pt * 31 + (std::clamp(new_v, -15, 15) + 15);
                add_fp16_row(z_work, E_808.ptr + static_cast<size_t>(id_new) * S2, S2);
            }
        }

        int p_on = child_post_b[25], o_on = child_post_b[0];
        for (int pt = 1; pt <= 24; ++pt) {
            const int v = child_post_b[pt];
            if (v > 0) p_on += v;
            else if (v < 0) o_on -= v;
        }
        const int c_bo[4] = {
            std::clamp(child_post_b[25], 0, 15),
            std::clamp(child_post_b[0], 0, 15),
            std::clamp(15 - p_on, 0, 15),
            std::clamp(15 - o_on, 0, 15),
        };
        static constexpr int BO_BASE[4] = {744, 760, 776, 792};
        for (int q = 0; q < 4; ++q) {
            if (c_bo[q] != par_bo4[q]) {
                if (par_bo4[q] != 0) {
                    sub_fp16_row(z_work, E_808.ptr + static_cast<size_t>(BO_BASE[q] + par_bo4[q]) * S2, S2);
                }
                if (c_bo[q] != 0) {
                    add_fp16_row(z_work, E_808.ptr + static_cast<size_t>(BO_BASE[q] + c_bo[q]) * S2, S2);
                }
            }
        }
    }

    inline void apply_full_delta_to_h0(const Board& par_post_b,
                                       const int par_bo4[4],
                                       const float* __restrict par_glob,
                                       const Board& child_post_b,
                                       const float* __restrict child_glob,
                                       const float* __restrict p0_base,
                                       float* __restrict out_h0) const
    {
#if defined(BGBOT_DCFN_AVX2) || defined(BGBOT_DCFN_NEON_I8MM)
        int sub_ids[28], add_ids[28];
        int ns = 0, na = 0;
        uint32_t pmask = board_diff_mask24(child_post_b, par_post_b);
        while (pmask) {
            const int pt = ctz32(pmask);
            pmask &= (pmask - 1u);
            const int old_v = par_post_b[pt + 1];
            const int new_v = child_post_b[pt + 1];
            if (old_v != 0) sub_ids[ns++] = pt * 31 + (std::clamp(old_v, -15, 15) + 15);
            if (new_v != 0) add_ids[na++] = pt * 31 + (std::clamp(new_v, -15, 15) + 15);
        }
        int p_on = child_post_b[25], o_on = child_post_b[0];
        for (int pt = 1; pt <= 24; ++pt) {
            const int v = child_post_b[pt];
            if (v > 0) p_on += v;
            else if (v < 0) o_on -= v;
        }
        const int c_bo[4] = {
            std::clamp(child_post_b[25], 0, 15),
            std::clamp(child_post_b[0], 0, 15),
            std::clamp(15 - p_on, 0, 15),
            std::clamp(15 - o_on, 0, 15),
        };
        static constexpr int BO_BASE[4] = {744, 760, 776, 792};
        for (int q = 0; q < 4; ++q) {
            if (c_bo[q] != par_bo4[q]) {
                if (par_bo4[q] != 0) sub_ids[ns++] = BO_BASE[q] + par_bo4[q];
                if (c_bo[q] != 0) add_ids[na++] = BO_BASE[q] + c_bo[q];
            }
        }

        int kl[MAX_GLOB_DIM];
        float dv[MAX_GLOB_DIM];
        int nd = 0;
        for (int k = 0; k < glob_dim; ++k) {
            const float d = child_glob[k] - par_glob[k];
            if (d != 0.0f) {
                kl[nd] = k;
                dv[nd] = d;
                ++nd;
            }
        }
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        int m = 0;
        for (; m + 32 <= S; m += 32) {
            __m256 u0 = _mm256_loadu_ps(p0_base + m +  0);
            __m256 u1 = _mm256_loadu_ps(p0_base + m +  8);
            __m256 u2 = _mm256_loadu_ps(p0_base + m + 16);
            __m256 u3 = _mm256_loadu_ps(p0_base + m + 24);
            __m256 v0 = _mm256_loadu_ps(p0_base + S + m +  0);
            __m256 v1 = _mm256_loadu_ps(p0_base + S + m +  8);
            __m256 v2 = _mm256_loadu_ps(p0_base + S + m + 16);
            __m256 v3 = _mm256_loadu_ps(p0_base + S + m + 24);
            for (int e = 0; e < ns; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(sub_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                u0 = _mm256_sub_ps(u0, load_fp16x8_aligned(eu +  0));
                u1 = _mm256_sub_ps(u1, load_fp16x8_aligned(eu +  8));
                u2 = _mm256_sub_ps(u2, load_fp16x8_aligned(eu + 16));
                u3 = _mm256_sub_ps(u3, load_fp16x8_aligned(eu + 24));
                v0 = _mm256_sub_ps(v0, load_fp16x8_aligned(ev +  0));
                v1 = _mm256_sub_ps(v1, load_fp16x8_aligned(ev +  8));
                v2 = _mm256_sub_ps(v2, load_fp16x8_aligned(ev + 16));
                v3 = _mm256_sub_ps(v3, load_fp16x8_aligned(ev + 24));
            }
            for (int e = 0; e < na; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(add_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                u0 = _mm256_add_ps(u0, load_fp16x8_aligned(eu +  0));
                u1 = _mm256_add_ps(u1, load_fp16x8_aligned(eu +  8));
                u2 = _mm256_add_ps(u2, load_fp16x8_aligned(eu + 16));
                u3 = _mm256_add_ps(u3, load_fp16x8_aligned(eu + 24));
                v0 = _mm256_add_ps(v0, load_fp16x8_aligned(ev +  0));
                v1 = _mm256_add_ps(v1, load_fp16x8_aligned(ev +  8));
                v2 = _mm256_add_ps(v2, load_fp16x8_aligned(ev + 16));
                v3 = _mm256_add_ps(v3, load_fp16x8_aligned(ev + 24));
            }
            for (int i = 0; i < nd; ++i) {
                const __m256 dvec = _mm256_broadcast_ss(dv + i);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(kl[i]) * S2 + m;
                const uint16_t* wv = wu + S;
                u0 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wu +  0), u0);
                u1 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wu +  8), u1);
                u2 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wu + 16), u2);
                u3 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wu + 24), u3);
                v0 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wv +  0), v0);
                v1 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wv +  8), v1);
                v2 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wv + 16), v2);
                v3 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wv + 24), v3);
            }
            _mm256_storeu_ps(out_h0 + m +  0, _mm256_mul_ps(_mm256_max_ps(u0, zero), v0));
            _mm256_storeu_ps(out_h0 + m +  8, _mm256_mul_ps(_mm256_max_ps(u1, zero), v1));
            _mm256_storeu_ps(out_h0 + m + 16, _mm256_mul_ps(_mm256_max_ps(u2, zero), v2));
            _mm256_storeu_ps(out_h0 + m + 24, _mm256_mul_ps(_mm256_max_ps(u3, zero), v3));
        }
        for (; m < S; m += 16) {
            __m256 u0 = _mm256_loadu_ps(p0_base + m);
            __m256 u1 = _mm256_loadu_ps(p0_base + m + 8);
            __m256 v0 = _mm256_loadu_ps(p0_base + S + m);
            __m256 v1 = _mm256_loadu_ps(p0_base + S + m + 8);
            for (int e = 0; e < ns; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(sub_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                u0 = _mm256_sub_ps(u0, load_fp16x8_aligned(eu));
                u1 = _mm256_sub_ps(u1, load_fp16x8_aligned(eu + 8));
                v0 = _mm256_sub_ps(v0, load_fp16x8_aligned(ev));
                v1 = _mm256_sub_ps(v1, load_fp16x8_aligned(ev + 8));
            }
            for (int e = 0; e < na; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(add_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                u0 = _mm256_add_ps(u0, load_fp16x8_aligned(eu));
                u1 = _mm256_add_ps(u1, load_fp16x8_aligned(eu + 8));
                v0 = _mm256_add_ps(v0, load_fp16x8_aligned(ev));
                v1 = _mm256_add_ps(v1, load_fp16x8_aligned(ev + 8));
            }
            for (int i = 0; i < nd; ++i) {
                const __m256 dvec = _mm256_broadcast_ss(dv + i);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(kl[i]) * S2 + m;
                const uint16_t* wv = wu + S;
                u0 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wu),     u0);
                u1 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wu + 8), u1);
                v0 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wv),     v0);
                v1 = _mm256_fmadd_ps(dvec, load_fp16x8_aligned(wv + 8), v1);
            }
            _mm256_storeu_ps(out_h0 + m,     _mm256_mul_ps(_mm256_max_ps(u0, zero), v0));
            _mm256_storeu_ps(out_h0 + m + 8, _mm256_mul_ps(_mm256_max_ps(u1, zero), v1));
        }
#else
        const float32x4_t zero = vdupq_n_f32(0.0f);
        int m = 0;
        for (; m + 32 <= S; m += 32) {
            float32x4_t u0 = vld1q_f32(p0_base + m +  0);
            float32x4_t u1 = vld1q_f32(p0_base + m +  4);
            float32x4_t u2 = vld1q_f32(p0_base + m +  8);
            float32x4_t u3 = vld1q_f32(p0_base + m + 12);
            float32x4_t u4 = vld1q_f32(p0_base + m + 16);
            float32x4_t u5 = vld1q_f32(p0_base + m + 20);
            float32x4_t u6 = vld1q_f32(p0_base + m + 24);
            float32x4_t u7 = vld1q_f32(p0_base + m + 28);
            float32x4_t v0 = vld1q_f32(p0_base + S + m +  0);
            float32x4_t v1 = vld1q_f32(p0_base + S + m +  4);
            float32x4_t v2 = vld1q_f32(p0_base + S + m +  8);
            float32x4_t v3 = vld1q_f32(p0_base + S + m + 12);
            float32x4_t v4 = vld1q_f32(p0_base + S + m + 16);
            float32x4_t v5 = vld1q_f32(p0_base + S + m + 20);
            float32x4_t v6 = vld1q_f32(p0_base + S + m + 24);
            float32x4_t v7 = vld1q_f32(p0_base + S + m + 28);
            for (int e = 0; e < ns; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(sub_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(eu +  0, lo, hi); u0 = vsubq_f32(u0, lo); u1 = vsubq_f32(u1, hi);
                load_fp16x8_neon(eu +  8, lo, hi); u2 = vsubq_f32(u2, lo); u3 = vsubq_f32(u3, hi);
                load_fp16x8_neon(eu + 16, lo, hi); u4 = vsubq_f32(u4, lo); u5 = vsubq_f32(u5, hi);
                load_fp16x8_neon(eu + 24, lo, hi); u6 = vsubq_f32(u6, lo); u7 = vsubq_f32(u7, hi);
                load_fp16x8_neon(ev +  0, lo, hi); v0 = vsubq_f32(v0, lo); v1 = vsubq_f32(v1, hi);
                load_fp16x8_neon(ev +  8, lo, hi); v2 = vsubq_f32(v2, lo); v3 = vsubq_f32(v3, hi);
                load_fp16x8_neon(ev + 16, lo, hi); v4 = vsubq_f32(v4, lo); v5 = vsubq_f32(v5, hi);
                load_fp16x8_neon(ev + 24, lo, hi); v6 = vsubq_f32(v6, lo); v7 = vsubq_f32(v7, hi);
            }
            for (int e = 0; e < na; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(add_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(eu +  0, lo, hi); u0 = vaddq_f32(u0, lo); u1 = vaddq_f32(u1, hi);
                load_fp16x8_neon(eu +  8, lo, hi); u2 = vaddq_f32(u2, lo); u3 = vaddq_f32(u3, hi);
                load_fp16x8_neon(eu + 16, lo, hi); u4 = vaddq_f32(u4, lo); u5 = vaddq_f32(u5, hi);
                load_fp16x8_neon(eu + 24, lo, hi); u6 = vaddq_f32(u6, lo); u7 = vaddq_f32(u7, hi);
                load_fp16x8_neon(ev +  0, lo, hi); v0 = vaddq_f32(v0, lo); v1 = vaddq_f32(v1, hi);
                load_fp16x8_neon(ev +  8, lo, hi); v2 = vaddq_f32(v2, lo); v3 = vaddq_f32(v3, hi);
                load_fp16x8_neon(ev + 16, lo, hi); v4 = vaddq_f32(v4, lo); v5 = vaddq_f32(v5, hi);
                load_fp16x8_neon(ev + 24, lo, hi); v6 = vaddq_f32(v6, lo); v7 = vaddq_f32(v7, hi);
            }
            for (int i = 0; i < nd; ++i) {
                const float32x4_t dvec = vdupq_n_f32(dv[i]);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(kl[i]) * S2 + m;
                const uint16_t* wv = wu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(wu +  0, lo, hi); u0 = vfmaq_f32(u0, dvec, lo); u1 = vfmaq_f32(u1, dvec, hi);
                load_fp16x8_neon(wu +  8, lo, hi); u2 = vfmaq_f32(u2, dvec, lo); u3 = vfmaq_f32(u3, dvec, hi);
                load_fp16x8_neon(wu + 16, lo, hi); u4 = vfmaq_f32(u4, dvec, lo); u5 = vfmaq_f32(u5, dvec, hi);
                load_fp16x8_neon(wu + 24, lo, hi); u6 = vfmaq_f32(u6, dvec, lo); u7 = vfmaq_f32(u7, dvec, hi);
                load_fp16x8_neon(wv +  0, lo, hi); v0 = vfmaq_f32(v0, dvec, lo); v1 = vfmaq_f32(v1, dvec, hi);
                load_fp16x8_neon(wv +  8, lo, hi); v2 = vfmaq_f32(v2, dvec, lo); v3 = vfmaq_f32(v3, dvec, hi);
                load_fp16x8_neon(wv + 16, lo, hi); v4 = vfmaq_f32(v4, dvec, lo); v5 = vfmaq_f32(v5, dvec, hi);
                load_fp16x8_neon(wv + 24, lo, hi); v6 = vfmaq_f32(v6, dvec, lo); v7 = vfmaq_f32(v7, dvec, hi);
            }
            vst1q_f32(out_h0 + m +  0, vmulq_f32(vmaxq_f32(u0, zero), v0));
            vst1q_f32(out_h0 + m +  4, vmulq_f32(vmaxq_f32(u1, zero), v1));
            vst1q_f32(out_h0 + m +  8, vmulq_f32(vmaxq_f32(u2, zero), v2));
            vst1q_f32(out_h0 + m + 12, vmulq_f32(vmaxq_f32(u3, zero), v3));
            vst1q_f32(out_h0 + m + 16, vmulq_f32(vmaxq_f32(u4, zero), v4));
            vst1q_f32(out_h0 + m + 20, vmulq_f32(vmaxq_f32(u5, zero), v5));
            vst1q_f32(out_h0 + m + 24, vmulq_f32(vmaxq_f32(u6, zero), v6));
            vst1q_f32(out_h0 + m + 28, vmulq_f32(vmaxq_f32(u7, zero), v7));
        }
        for (; m < S; m += 16) {
            float32x4_t u0 = vld1q_f32(p0_base + m +  0);
            float32x4_t u1 = vld1q_f32(p0_base + m +  4);
            float32x4_t u2 = vld1q_f32(p0_base + m +  8);
            float32x4_t u3 = vld1q_f32(p0_base + m + 12);
            float32x4_t v0 = vld1q_f32(p0_base + S + m +  0);
            float32x4_t v1 = vld1q_f32(p0_base + S + m +  4);
            float32x4_t v2 = vld1q_f32(p0_base + S + m +  8);
            float32x4_t v3 = vld1q_f32(p0_base + S + m + 12);
            for (int e = 0; e < ns; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(sub_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(eu + 0, lo, hi); u0 = vsubq_f32(u0, lo); u1 = vsubq_f32(u1, hi);
                load_fp16x8_neon(eu + 8, lo, hi); u2 = vsubq_f32(u2, lo); u3 = vsubq_f32(u3, hi);
                load_fp16x8_neon(ev + 0, lo, hi); v0 = vsubq_f32(v0, lo); v1 = vsubq_f32(v1, hi);
                load_fp16x8_neon(ev + 8, lo, hi); v2 = vsubq_f32(v2, lo); v3 = vsubq_f32(v3, hi);
            }
            for (int e = 0; e < na; ++e) {
                const uint16_t* eu = E_808.ptr + static_cast<size_t>(add_ids[e]) * S2 + m;
                const uint16_t* ev = eu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(eu + 0, lo, hi); u0 = vaddq_f32(u0, lo); u1 = vaddq_f32(u1, hi);
                load_fp16x8_neon(eu + 8, lo, hi); u2 = vaddq_f32(u2, lo); u3 = vaddq_f32(u3, hi);
                load_fp16x8_neon(ev + 0, lo, hi); v0 = vaddq_f32(v0, lo); v1 = vaddq_f32(v1, hi);
                load_fp16x8_neon(ev + 8, lo, hi); v2 = vaddq_f32(v2, lo); v3 = vaddq_f32(v3, hi);
            }
            for (int i = 0; i < nd; ++i) {
                const float32x4_t dvec = vdupq_n_f32(dv[i]);
                const uint16_t* wu = W_glob.ptr + static_cast<size_t>(kl[i]) * S2 + m;
                const uint16_t* wv = wu + S;
                float32x4_t lo, hi;
                load_fp16x8_neon(wu + 0, lo, hi); u0 = vfmaq_f32(u0, dvec, lo); u1 = vfmaq_f32(u1, dvec, hi);
                load_fp16x8_neon(wu + 8, lo, hi); u2 = vfmaq_f32(u2, dvec, lo); u3 = vfmaq_f32(u3, dvec, hi);
                load_fp16x8_neon(wv + 0, lo, hi); v0 = vfmaq_f32(v0, dvec, lo); v1 = vfmaq_f32(v1, dvec, hi);
                load_fp16x8_neon(wv + 8, lo, hi); v2 = vfmaq_f32(v2, dvec, lo); v3 = vfmaq_f32(v3, dvec, hi);
            }
            vst1q_f32(out_h0 + m +  0, vmulq_f32(vmaxq_f32(u0, zero), v0));
            vst1q_f32(out_h0 + m +  4, vmulq_f32(vmaxq_f32(u1, zero), v1));
            vst1q_f32(out_h0 + m +  8, vmulq_f32(vmaxq_f32(u2, zero), v2));
            vst1q_f32(out_h0 + m + 12, vmulq_f32(vmaxq_f32(u3, zero), v3));
        }
#endif
#else
        alignas(64) float z_work[MAX_S2];
        std::memcpy(z_work, p0_base, static_cast<size_t>(S2) * sizeof(float));
        apply_emb_delta_only(par_post_b, par_bo4, child_post_b, z_work);
        for (int k = 0; k < glob_dim; ++k) {
            const float d = child_glob[k] - par_glob[k];
            if (d != 0.0f) {
                const uint16_t* w = W_glob.ptr + static_cast<size_t>(k) * S2;
                for (int m = 0; m < S2; ++m) z_work[m] += d * fp16_to_fp32_scalar(w[m]);
            }
        }
        apply_reglu_pair(z_work, S, out_h0);
#endif
    }
};

// Fixed-size array whose copies share one block of elements.
template <class T>
class SharedArray {
public:
    void resize(size_t n) { data_.reset(new T[n]()); }
    void clear() { data_.reset(); }
    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }

private:
    std::shared_ptr<T[]> data_;
};

// A copy shares the weights and must not be written to once loaded.
struct UnifiedDcfnV6 {
    DcfnV6Header hdr{};
    bool has_outcomes78 = true;
    bool has_cubeless6 = true;
    bool has_ctx_res2 = false;
    bool has_deep_bg_v63 = false;
    bool has_deep_cube_v63 = false;
    bool use_vnni = false;
    int deep_S = 160;
    int deep_B = 96;
    int deep_M = 128;
    int deep_L = 2;
    int n_cont_specs = 8;
    int n_race_specs = 2;
    int n_cont_stems = 1;
    int n_race_stems = 1;
    int n_specs = 10;
    int total_specs = 10;
    int G = 48;
    int G2 = 96;
    int E = 32;
    int Rh = 48;
    int head_out = 144;

    SharedArray<SharedStemFp16> cont_stems;
    SharedArray<SharedStemFp16> race_stems;
    SharedArray<SharedStemFp16> deep_cube_stems;
    SharedArray<SpecialistV6> specs;

    inline int cont_stem_for_spec(int spec_id) const {
        if (n_cont_stems <= 1) return 0;
        if (n_cont_specs == 35 && n_cont_stems == 20) {
            const int s = std::clamp(spec_id, 0, 34);
            if (s >= 29) return 14 + (s - 29);
            const int h20 = k_spec35_to_h20[s];
            return map_contact20_to_spec(h20, 16);
        }
        if (n_cont_specs == 32) {
            const int h20 = k_spec32_to_h20[std::clamp(spec_id, 0, 31)];
            return map_contact20_to_spec(h20, n_cont_stems);
        }
        if (n_cont_specs == 20) return map_contact20_to_spec(spec_id, n_cont_stems);
        if (n_cont_stems == n_cont_specs) return std::clamp(spec_id, 0, n_cont_stems - 1);
        return std::clamp((spec_id * n_cont_stems) / std::max(1, n_cont_specs), 0, n_cont_stems - 1);
    }

    inline int race_stem_for_spec(int spec_id) const {
        if (n_race_stems <= 1) return 0;
        const int r_loc = spec_id - n_cont_specs;
        if (n_race_stems == n_race_specs) return std::clamp(r_loc, 0, n_race_stems - 1);
        return std::clamp((r_loc * n_race_stems) / std::max(1, n_race_specs), 0, n_race_stems - 1);
    }

    inline const SharedStemFp16& cont_stem_for(int spec_id) const {
        return cont_stems[static_cast<size_t>(cont_stem_for_spec(spec_id))];
    }

    inline const SharedStemFp16& race_stem_for(int spec_id) const {
        return race_stems[static_cast<size_t>(race_stem_for_spec(spec_id))];
    }

    void load_from_stream(std::ifstream& in, const DcfnV6Header& h) {
        hdr = h;
        use_vnni = has_avx_vnni_runtime();
        has_outcomes78    = (h.flags & 1u) != 0;
        has_cubeless6     = (h.flags & 2u) != 0;
        has_ctx_res2      = (h.flags & 16u) != 0;
        has_deep_bg_v63   = (h.flags & 32u) != 0;
        has_deep_cube_v63 = has_deep_bg_v63 && ((h.flags & 64u) != 0);
        const bool is_int8_file = (h.flags & 8u) != 0;
        const bool is_fp16_file = (h.flags & 4u) != 0;
        if (!is_int8_file && !is_fp16_file) {
            throw std::runtime_error("DCFN v6 expected INT8 (flags bit 3) or FP16 (flags bit 2) weights");
        }
        deep_S = static_cast<int>(h.cont_S);
        deep_B = static_cast<int>(h.cont_B);
        deep_M = static_cast<int>(h.cont_M);
        deep_L = static_cast<int>(h.cont_L);
        if (has_deep_bg_v63) {
            uint32_t d_dims[4]{};
            if (!in.read(reinterpret_cast<char*>(d_dims), sizeof(d_dims))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6.3 deep specialist dims");
            }
            deep_S = static_cast<int>(d_dims[0]);
            deep_B = static_cast<int>(d_dims[1]);
            deep_M = static_cast<int>(d_dims[2]);
            deep_L = static_cast<int>(d_dims[3]);
            if (deep_S <= 0 || deep_S > MAX_S || (deep_S % 16) != 0 ||
                deep_B <= 0 || deep_B > MAX_B || (deep_B % 16) != 0 ||
                deep_M <= 0 || deep_M > MAX_M || (deep_M % 16) != 0 ||
                deep_L <= 0 || deep_L > MAX_L) {
                throw std::runtime_error("Unsupported DCFN v6.3 deep specialist dimensions");
            }
        }
        n_cont_specs = static_cast<int>(h.n_cont_specs);
        n_race_specs = static_cast<int>(h.n_race_specs);
        const int hdr_cs = static_cast<int>((h.flags >> 16) & 0xFFu);
        const int hdr_rs = static_cast<int>((h.flags >> 24) & 0xFFu);
        n_cont_stems = (hdr_cs > 0) ? hdr_cs : 1;
        n_race_stems = (hdr_rs > 0) ? hdr_rs : 1;
        n_specs = n_cont_specs + n_race_specs;
        total_specs = n_specs + (has_deep_cube_v63 ? 6 : 0);
        G = static_cast<int>(h.gate_dim);
        G2 = 2 * G;
        E = static_cast<int>(h.n_experts);
        Rh = static_cast<int>(h.router_hidden);
        head_out = G2 + E + 16;

        if (n_specs <= 0 || n_specs > MAX_SPECS || G <= 0 || G > MAX_G || (G % 8) != 0 ||
            (E != 16 && E != 32) || Rh <= 0 || Rh > MAX_RH || (Rh % 16) != 0 || head_out > MAX_HEAD_OUT)
        {
            throw std::runtime_error("Unsupported DCFN v6 specialist/head dimensions");
        }
        if (h.cont_S > MAX_S || (h.cont_S % 16) != 0 || h.cont_B > MAX_B || (h.cont_B % 16) != 0 ||
            h.cont_M > MAX_M || (h.cont_M % 16) != 0 || h.cont_L == 0 || h.cont_L > MAX_L ||
            h.race_S > MAX_S || (h.race_S % 16) != 0 || h.race_B > MAX_B || (h.race_B % 16) != 0 ||
            h.race_M > MAX_M || (h.race_M % 16) != 0 || h.race_L == 0 || h.race_L > MAX_L)
        {
            throw std::runtime_error("Unsupported DCFN v6 trunk dimensions");
        }

        std::vector<uint16_t> tmp_u16;
        std::vector<int8_t> tmp_i8;
        std::vector<float> tmp_f32, tmp_sw;
        auto read_u16 = [&](std::vector<uint16_t>& buf, size_t cnt) {
            buf.resize(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(cnt * sizeof(uint16_t)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 uint16 tensor");
            }
        };
        auto read_i8 = [&](std::vector<int8_t>& buf, size_t cnt) {
            buf.resize(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(cnt * sizeof(int8_t)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 int8 tensor");
            }
        };
        auto read_f32 = [&](std::vector<float>& buf, size_t cnt) {
            buf.resize(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(cnt * sizeof(float)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 float32 tensor");
            }
        };
        auto read_aligned_u16 = [&](AlignedBufU16& dst, size_t cnt) {
            dst.allocate(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(dst.ptr), static_cast<std::streamsize>(cnt * sizeof(uint16_t)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 aligned uint16 tensor");
            }
        };
        auto read_aligned_f32 = [&](AlignedBuf& dst, size_t cnt) {
            dst.allocate(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(dst.ptr), static_cast<std::streamsize>(cnt * sizeof(float)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 aligned float32 tensor");
            }
        };
        auto read_linear_int8 = [&](PackedLinearInt8& dst, int k_in, int m_out, bool has_bias) {
            if (is_int8_file) {
                read_i8(tmp_i8, static_cast<size_t>(k_in) * static_cast<size_t>(m_out));
                read_f32(tmp_sw, static_cast<size_t>(m_out));
                if (has_bias) read_f32(tmp_f32, static_cast<size_t>(m_out));
                dst.pack_from_i8_km(k_in, m_out, tmp_i8.data(), tmp_sw.data(), has_bias ? tmp_f32.data() : nullptr);
            } else {
                read_u16(tmp_u16, static_cast<size_t>(k_in) * static_cast<size_t>(m_out));
                if (has_bias) read_f32(tmp_f32, static_cast<size_t>(m_out));
                dst.pack_from_fp16_km(k_in, m_out, tmp_u16.data(), has_bias ? tmp_f32.data() : nullptr);
            }
        };

        auto load_stem = [&](SharedStemFp16& st, int s_dim, int g_dim) {
            st.S = s_dim;
            st.S2 = 2 * s_dim;
            st.glob_dim = g_dim;
            read_aligned_u16(st.E_808, static_cast<size_t>(EMB_VOCAB) * static_cast<size_t>(st.S2));
            read_aligned_u16(st.W_glob, static_cast<size_t>(g_dim) * static_cast<size_t>(st.S2));
            read_aligned_f32(st.b_stem, static_cast<size_t>(st.S2));
        };

        cont_stems.resize(static_cast<size_t>(n_cont_stems));
        for (int i = 0; i < n_cont_stems; ++i) {
            const bool is_deep_stem = has_deep_bg_v63 && (i >= 14);
            load_stem(cont_stems[static_cast<size_t>(i)],
                      is_deep_stem ? deep_S : static_cast<int>(h.cont_S),
                      is_deep_stem ? DEEP_GLOB_DIM : CONT_GLOB_DIM);
        }
        race_stems.resize(static_cast<size_t>(n_race_stems));
        for (int i = 0; i < n_race_stems; ++i) {
            load_stem(race_stems[static_cast<size_t>(i)], static_cast<int>(h.race_S), RACE_GLOB_DIM);
        }

        const int total_loaded_specs = n_specs + (has_deep_cube_v63 ? 6 : 0);
        if (total_loaded_specs > MAX_SPECS) {
            throw std::runtime_error("DCFN v6 total specs exceed MAX_SPECS");
        }
        specs.resize(static_cast<size_t>(total_loaded_specs));
        auto load_one_spec = [&](SpecialistV6& sp, int s_dim, int b_dim, int m_dim, int l_cnt) {
            sp.S = s_dim;
            sp.B = b_dim;
            sp.M = m_dim;
            sp.L = l_cnt;
            sp.F = sp.S + sp.B;
            sp.G = G;
            sp.E = E;
            sp.Rh = Rh;
            sp.head_out = head_out;

            read_linear_int8(sp.proj_h0, sp.S, sp.B, /*has_bias=*/true);
            for (int l = 0; l < sp.L; ++l) {
                read_linear_int8(sp.blk_up[l], sp.B, 2 * sp.M, /*has_bias=*/true);
                read_linear_int8(sp.blk_dn[l], sp.M, sp.B,     /*has_bias=*/true);
            }
            read_linear_int8(sp.head_board, sp.F, head_out, /*has_bias=*/true);

            read_aligned_f32(sp.U_ctx_uv, static_cast<size_t>(CTX_DIM) * static_cast<size_t>(G2));
            read_aligned_f32(sp.b_ctx_uv, static_cast<size_t>(G2));
            if (has_ctx_res2) {
                read_aligned_f32(sp.W_g2, static_cast<size_t>(G) * static_cast<size_t>(G2));
                read_aligned_f32(sp.U_ctx_uv2, static_cast<size_t>(CTX_DIM) * static_cast<size_t>(G2));
                read_aligned_f32(sp.b_ctx_uv2, static_cast<size_t>(G2));
            }
            read_aligned_f32(sp.W_egate, static_cast<size_t>(G) * static_cast<size_t>(E));
            read_aligned_f32(sp.W_r1, static_cast<size_t>(ROUTER_IN) * static_cast<size_t>(Rh));
            read_aligned_f32(sp.b_r1, static_cast<size_t>(Rh));
            read_aligned_f32(sp.W_r2, static_cast<size_t>(Rh) * static_cast<size_t>(E));
            read_aligned_f32(sp.b_r2, static_cast<size_t>(E));

            if (has_outcomes78) {
                const int gec_dim = G + E + 6;
                read_u16(tmp_u16, static_cast<size_t>(gec_dim) * OUT_CLASSES);
                sp.W_out78_gec.allocate(static_cast<size_t>(gec_dim) * OUT_PADDED);
                for (int r = 0; r < gec_dim; ++r) {
                    std::memcpy(sp.W_out78_gec.ptr + static_cast<size_t>(r) * OUT_PADDED,
                                tmp_u16.data() + static_cast<size_t>(r) * OUT_CLASSES,
                                OUT_CLASSES * sizeof(uint16_t));
                }
                read_f32(tmp_f32, static_cast<size_t>(CTX_DIM) * OUT_CLASSES);
                sp.W_out78_ctx.allocate(static_cast<size_t>(CTX_DIM) * OUT_PADDED);
                for (int c = 0; c < CTX_DIM; ++c) {
                    std::memcpy(sp.W_out78_ctx.ptr + static_cast<size_t>(c) * OUT_PADDED,
                                tmp_f32.data() + static_cast<size_t>(c) * OUT_CLASSES,
                                OUT_CLASSES * sizeof(float));
                }
                read_f32(tmp_f32, OUT_CLASSES);
                sp.b_out78.allocate(OUT_PADDED);
                std::memcpy(sp.b_out78.ptr, tmp_f32.data(), OUT_CLASSES * sizeof(float));
            }
        };

        for (int i = 0; i < n_specs; ++i) {
            const bool is_race_sp = (i >= n_cont_specs);
            const bool is_deep_sp = has_deep_bg_v63 && (!is_race_sp) && (i >= 29);
            load_one_spec(
                specs[static_cast<size_t>(i)],
                is_race_sp ? static_cast<int>(h.race_S) : (is_deep_sp ? deep_S : static_cast<int>(h.cont_S)),
                is_race_sp ? static_cast<int>(h.race_B) : (is_deep_sp ? deep_B : static_cast<int>(h.cont_B)),
                is_race_sp ? static_cast<int>(h.race_M) : (is_deep_sp ? deep_M : static_cast<int>(h.cont_M)),
                is_race_sp ? static_cast<int>(h.race_L) : (is_deep_sp ? deep_L : static_cast<int>(h.cont_L)));
        }
        deep_cube_stems.clear();
        if (has_deep_cube_v63) {
            deep_cube_stems.resize(6);
            for (int k = 0; k < 6; ++k) {
                load_stem(deep_cube_stems[static_cast<size_t>(k)], deep_S, DEEP_GLOB_DIM);
            }
            for (int k = 0; k < 6; ++k) {
                load_one_spec(specs[static_cast<size_t>(n_specs + k)], deep_S, deep_B, deep_M, deep_L);
            }
        }
    }

    inline int deep_bg_child_pin_v63(const Board& mover_board) const {
        if (!has_deep_bg_v63) return -1;
        const Board par_opp_b = flip(mover_board);
        const int ps = classify_v6_regime(par_opp_b, mover_board, n_cont_specs, n_race_specs);
        return (ps >= 29 && ps < n_cont_specs) ? (100 + ps) : -1;
    }

    inline int classify_board_v6(const Board& roller_b,
                                 const Board& post_b,
                                 bool& out_contact_free,
                                 float* __restrict out112,
                                 ridge_detail::OutcomeLimits* out_lim = nullptr,
                                 const Board* mover_base = nullptr,
                                 const float* saved_aux80 = nullptr,
                                 int base_front = 0,
                                 int* out_front = nullptr,
                                 int pinned_cont_regime20 = -1,
                                 int* out_raw_regime20 = nullptr) const
    {
        return classify_and_encode_v6(
            roller_b, post_b, out_contact_free, out112, out_lim,
            n_cont_specs, n_race_specs, mover_base, saved_aux80, base_front, out_front,
            pinned_cont_regime20, out_raw_regime20);
    }

    inline void ensure_spec_ctx(CompiledCtxV6& cctx, int spec_id, bool need_out78) const {
        const uint64_t bit = (1ULL << static_cast<uint32_t>(spec_id));
        const auto& sp = specs[static_cast<size_t>(spec_id)];
        auto& dst = cctx.specs[spec_id];
        if ((cctx.spec_val_mask & bit) == 0ULL) {
            matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, G2, sp.U_ctx_uv.ptr, sp.b_ctx_uv.ptr, dst.c_uv);
            if (has_ctx_res2) {
                matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, G2, sp.U_ctx_uv2.ptr, sp.b_ctx_uv2.ptr, dst.c_uv2);
            }
            matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, Rh, sp.W_r1.ptr + static_cast<size_t>(PHASE_DIM) * Rh, sp.b_r1.ptr, dst.r_ctx_b);
            cctx.spec_val_mask |= bit;
        }
        if (need_out78 && has_outcomes78 && (cctx.spec_out_mask & bit) == 0ULL) {
            matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, OUT_PADDED, sp.W_out78_ctx.ptr, sp.b_out78.ptr, dst.out78_ctx_b);
            cctx.spec_out_mask |= bit;
        }
    }

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#endif
    template <int MR, bool Accum, bool UseVnni>
    static inline void run_1panel_int8(const PackedLinearInt8& L, int p,
                                       const uint8_t* __restrict U_q, int ldu,
                                       const float* __restrict row_scales,
                                       float* __restrict B_out, int ldb)
    {
        const int m0 = p * PW;
#if defined(BGBOT_DCFN_AVX2)
        const int8_t* pan_base = L.W_vnni.ptr + static_cast<size_t>(p) * static_cast<size_t>(L.K4) * 64u;
        const __m256i init_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0));
        const __m256i init_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 8));

        __m256i r0_lo = init_lo, r0_hi = init_hi;
        __m256i r1_lo, r1_hi;
        __m256i r2_lo, r2_hi;
        __m256i r3_lo, r3_hi;
        __m256i r4_lo, r4_hi;
        __m256i r5_lo, r5_hi;
        if constexpr (MR >= 2) { r1_lo = init_lo; r1_hi = init_hi; }
        if constexpr (MR >= 3) { r2_lo = init_lo; r2_hi = init_hi; }
        if constexpr (MR >= 4) { r3_lo = init_lo; r3_hi = init_hi; }
        if constexpr (MR >= 5) { r4_lo = init_lo; r4_hi = init_hi; }
        if constexpr (MR >= 6) { r5_lo = init_lo; r5_hi = init_hi; }

        const int32_t* u0 = reinterpret_cast<const int32_t*>(U_q);
        const int32_t* u1 = (MR >= 2) ? reinterpret_cast<const int32_t*>(U_q + ldu) : nullptr;
        const int32_t* u2 = (MR >= 3) ? reinterpret_cast<const int32_t*>(U_q + 2 * ldu) : nullptr;
        const int32_t* u3 = (MR >= 4) ? reinterpret_cast<const int32_t*>(U_q + 3 * ldu) : nullptr;
        const int32_t* u4 = (MR >= 5) ? reinterpret_cast<const int32_t*>(U_q + 4 * ldu) : nullptr;
        const int32_t* u5 = (MR >= 6) ? reinterpret_cast<const int32_t*>(U_q + 5 * ldu) : nullptr;

        for (int k4 = 0; k4 < L.K4; ++k4) {
            const int8_t* wp = pan_base + static_cast<size_t>(k4) * 64u;
            const __m256i wlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp));
            const __m256i whi = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 32));

            __m256i xv = _mm256_set1_epi32(u0[k4]);
            r0_lo = dpbusd_dispatch<UseVnni>(r0_lo, xv, wlo);
            r0_hi = dpbusd_dispatch<UseVnni>(r0_hi, xv, whi);
            if constexpr (MR >= 2) {
                xv = _mm256_set1_epi32(u1[k4]);
                r1_lo = dpbusd_dispatch<UseVnni>(r1_lo, xv, wlo);
                r1_hi = dpbusd_dispatch<UseVnni>(r1_hi, xv, whi);
            }
            if constexpr (MR >= 3) {
                xv = _mm256_set1_epi32(u2[k4]);
                r2_lo = dpbusd_dispatch<UseVnni>(r2_lo, xv, wlo);
                r2_hi = dpbusd_dispatch<UseVnni>(r2_hi, xv, whi);
            }
            if constexpr (MR >= 4) {
                xv = _mm256_set1_epi32(u3[k4]);
                r3_lo = dpbusd_dispatch<UseVnni>(r3_lo, xv, wlo);
                r3_hi = dpbusd_dispatch<UseVnni>(r3_hi, xv, whi);
            }
            if constexpr (MR >= 5) {
                xv = _mm256_set1_epi32(u4[k4]);
                r4_lo = dpbusd_dispatch<UseVnni>(r4_lo, xv, wlo);
                r4_hi = dpbusd_dispatch<UseVnni>(r4_hi, xv, whi);
            }
            if constexpr (MR >= 6) {
                xv = _mm256_set1_epi32(u5[k4]);
                r5_lo = dpbusd_dispatch<UseVnni>(r5_lo, xv, wlo);
                r5_hi = dpbusd_dispatch<UseVnni>(r5_hi, xv, whi);
            }
        }

        const __m256 sw_lo = _mm256_load_ps(L.scale_w.ptr + m0);
        const __m256 sw_hi = _mm256_load_ps(L.scale_w.ptr + m0 + 8);
        const __m256 b_lo  = _mm256_load_ps(L.bias.ptr + m0);
        const __m256 b_hi  = _mm256_load_ps(L.bias.ptr + m0 + 8);

        auto store_row = [&](int r_idx, __m256i ilo, __m256i ihi) {
            const __m256 sx = _mm256_broadcast_ss(row_scales + r_idx);
            float* dst = B_out + static_cast<size_t>(r_idx) * ldb + m0;
            __m256 flo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ilo), _mm256_mul_ps(sx, sw_lo), b_lo);
            __m256 fhi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ihi), _mm256_mul_ps(sx, sw_hi), b_hi);
            if constexpr (Accum) {
                flo = _mm256_add_ps(flo, _mm256_loadu_ps(dst));
                fhi = _mm256_add_ps(fhi, _mm256_loadu_ps(dst + 8));
            }
            _mm256_storeu_ps(dst,     flo);
            _mm256_storeu_ps(dst + 8, fhi);
        };

        store_row(0, r0_lo, r0_hi);
        if constexpr (MR >= 2) store_row(1, r1_lo, r1_hi);
        if constexpr (MR >= 3) store_row(2, r2_lo, r2_hi);
        if constexpr (MR >= 4) store_row(3, r3_lo, r3_hi);
        if constexpr (MR >= 5) store_row(4, r4_lo, r4_hi);
        if constexpr (MR >= 6) store_row(5, r5_lo, r5_hi);
#elif defined(BGBOT_DCFN_NEON_I8MM)
        const int8_t* pan_base = L.W_vnni.ptr + static_cast<size_t>(p) * static_cast<size_t>(L.K8) * 128u;
        const int32x4_t zero = vdupq_n_s32(0);

        constexpr int NPAIRS = MR / 2;
        constexpr bool HAS_ODD = (MR & 1) != 0;

        int32x4_t p0[8], p1[8], p2[8], odd[8];
        if constexpr (NPAIRS >= 1) { for (int q = 0; q < 8; ++q) p0[q] = zero; }
        if constexpr (NPAIRS >= 2) { for (int q = 0; q < 8; ++q) p1[q] = zero; }
        if constexpr (NPAIRS >= 3) { for (int q = 0; q < 8; ++q) p2[q] = zero; }
        if constexpr (HAS_ODD)     { for (int q = 0; q < 8; ++q) odd[q] = zero; }

        const uint8_t* ur0 = U_q;
        const uint8_t* ur1 = (MR >= 2) ? (U_q + 1 * ldu) : nullptr;
        const uint8_t* ur2 = (MR >= 3) ? (U_q + 2 * ldu) : nullptr;
        const uint8_t* ur3 = (MR >= 4) ? (U_q + 3 * ldu) : nullptr;
        const uint8_t* ur4 = (MR >= 5) ? (U_q + 4 * ldu) : nullptr;
        const uint8_t* ur5 = (MR >= 6) ? (U_q + 5 * ldu) : nullptr;
        const uint8_t* ur_odd = U_q + static_cast<size_t>(NPAIRS * 2) * ldu;

        for (int k8 = 0; k8 < L.K8; ++k8) {
            const int8_t* wp = pan_base + static_cast<size_t>(k8) * 128u;
            const int koff = 8 * k8;

            uint8x16_t u01{}, u23{}, u45{}, uodd{};
            if constexpr (NPAIRS >= 1) u01 = vcombine_u8(vld1_u8(ur0 + koff), vld1_u8(ur1 + koff));
            if constexpr (NPAIRS >= 2) u23 = vcombine_u8(vld1_u8(ur2 + koff), vld1_u8(ur3 + koff));
            if constexpr (NPAIRS >= 3) u45 = vcombine_u8(vld1_u8(ur4 + koff), vld1_u8(ur5 + koff));
            if constexpr (HAS_ODD) {
                const uint8x8_t uo = vld1_u8(ur_odd + koff);
                uodd = vcombine_u8(uo, uo);
            }

            for (int q = 0; q < 8; ++q) {
                const int8x16_t wq = vld1q_s8(wp + q * 16);
                if constexpr (NPAIRS >= 1) p0[q] = vusmmlaq_s32(p0[q], u01, wq);
                if constexpr (NPAIRS >= 2) p1[q] = vusmmlaq_s32(p1[q], u23, wq);
                if constexpr (NPAIRS >= 3) p2[q] = vusmmlaq_s32(p2[q], u45, wq);
                if constexpr (HAS_ODD)     odd[q] = vusdotq_s32(odd[q], uodd, wq);
            }
        }

        const int32x4_t nc0 = vld1q_s32(L.neg_col_sum128.ptr + m0 +  0);
        const int32x4_t nc1 = vld1q_s32(L.neg_col_sum128.ptr + m0 +  4);
        const int32x4_t nc2 = vld1q_s32(L.neg_col_sum128.ptr + m0 +  8);
        const int32x4_t nc3 = vld1q_s32(L.neg_col_sum128.ptr + m0 + 12);

        const float32x4_t sw0 = vld1q_f32(L.scale_w.ptr + m0 +  0);
        const float32x4_t sw1 = vld1q_f32(L.scale_w.ptr + m0 +  4);
        const float32x4_t sw2 = vld1q_f32(L.scale_w.ptr + m0 +  8);
        const float32x4_t sw3 = vld1q_f32(L.scale_w.ptr + m0 + 12);

        const float32x4_t b0  = vld1q_f32(L.bias.ptr + m0 +  0);
        const float32x4_t b1  = vld1q_f32(L.bias.ptr + m0 +  4);
        const float32x4_t b2  = vld1q_f32(L.bias.ptr + m0 +  8);
        const float32x4_t b3  = vld1q_f32(L.bias.ptr + m0 + 12);

        auto store_one_row = [&](int r_idx, int32x4_t i0, int32x4_t i1, int32x4_t i2, int32x4_t i3) {
            const float32x4_t sx = vdupq_n_f32(row_scales[r_idx]);
            float* dst = B_out + static_cast<size_t>(r_idx) * ldb + m0;
            float32x4_t f0 = vfmaq_f32(b0, vcvtq_f32_s32(vaddq_s32(i0, nc0)), vmulq_f32(sx, sw0));
            float32x4_t f1 = vfmaq_f32(b1, vcvtq_f32_s32(vaddq_s32(i1, nc1)), vmulq_f32(sx, sw1));
            float32x4_t f2 = vfmaq_f32(b2, vcvtq_f32_s32(vaddq_s32(i2, nc2)), vmulq_f32(sx, sw2));
            float32x4_t f3 = vfmaq_f32(b3, vcvtq_f32_s32(vaddq_s32(i3, nc3)), vmulq_f32(sx, sw3));
            if constexpr (Accum) {
                f0 = vaddq_f32(f0, vld1q_f32(dst +  0));
                f1 = vaddq_f32(f1, vld1q_f32(dst +  4));
                f2 = vaddq_f32(f2, vld1q_f32(dst +  8));
                f3 = vaddq_f32(f3, vld1q_f32(dst + 12));
            }
            vst1q_f32(dst +  0, f0);
            vst1q_f32(dst +  4, f1);
            vst1q_f32(dst +  8, f2);
            vst1q_f32(dst + 12, f3);
        };

        auto store_pair = [&](int r_base, const int32x4_t a[8]) {
            store_one_row(
                r_base,
                vcombine_s32(vget_low_s32(a[0]), vget_low_s32(a[1])),
                vcombine_s32(vget_low_s32(a[2]), vget_low_s32(a[3])),
                vcombine_s32(vget_low_s32(a[4]), vget_low_s32(a[5])),
                vcombine_s32(vget_low_s32(a[6]), vget_low_s32(a[7])));
            store_one_row(
                r_base + 1,
                vcombine_s32(vget_high_s32(a[0]), vget_high_s32(a[1])),
                vcombine_s32(vget_high_s32(a[2]), vget_high_s32(a[3])),
                vcombine_s32(vget_high_s32(a[4]), vget_high_s32(a[5])),
                vcombine_s32(vget_high_s32(a[6]), vget_high_s32(a[7])));
        };

        if constexpr (NPAIRS >= 1) store_pair(0, p0);
        if constexpr (NPAIRS >= 2) store_pair(2, p1);
        if constexpr (NPAIRS >= 3) store_pair(4, p2);
        if constexpr (HAS_ODD) {
            store_one_row(
                NPAIRS * 2,
                vpaddq_s32(odd[0], odd[1]),
                vpaddq_s32(odd[2], odd[3]),
                vpaddq_s32(odd[4], odd[5]),
                vpaddq_s32(odd[6], odd[7]));
        }
#else
        const int8_t* pan_base = L.W_vnni.ptr + static_cast<size_t>(p) * static_cast<size_t>(L.K4) * 64u;
        for (int r = 0; r < MR; ++r) {
            const uint8_t* ur = U_q + static_cast<size_t>(r) * ldu;
            const float sx = row_scales[r];
            float* dst = B_out + static_cast<size_t>(r) * ldb + m0;
            int32_t acc[PW];
            std::memcpy(acc, L.neg_col_sum128.ptr + m0, PW * sizeof(int32_t));
            for (int k4 = 0; k4 < L.K4; ++k4) {
                const int8_t* wp = pan_base + static_cast<size_t>(k4) * 64u;
                for (int u = 0; u < 8; ++u) {
                    int32_t s_lo = 0, s_hi = 0;
                    for (int j = 0; j < 4; ++j) {
                        const int32_t a = static_cast<int32_t>(ur[4 * k4 + j]);
                        s_lo += a * static_cast<int32_t>(wp[u * 4 + j]);
                        s_hi += a * static_cast<int32_t>(wp[32 + u * 4 + j]);
                    }
                    acc[u]     += s_lo;
                    acc[8 + u] += s_hi;
                }
            }
            for (int u = 0; u < PW; ++u) {
                const float val = static_cast<float>(acc[u]) * (sx * L.scale_w.ptr[m0 + u]) + L.bias.ptr[m0 + u];
                if constexpr (Accum) dst[u] += val;
                else dst[u] = val;
            }
        }
#endif
    }

    template <bool Accum, bool UseVnni>
    static inline void matvec_int8_1row(const PackedLinearInt8& L,
                                        const float* __restrict x,
                                        uint8_t* __restrict u_tmp,
                                        float* __restrict y)
    {
        const float sx = quantize_row_u8_scalar(x, L.K, u_tmp);
#if defined(BGBOT_DCFN_AVX2)
        const int32_t* u4_ptr = reinterpret_cast<const int32_t*>(u_tmp);
        const __m256 vsx = _mm256_set1_ps(sx);
        const size_t pan_stride = static_cast<size_t>(L.K4) * 64u;
        int p = 0;
        for (; p + 4 <= L.npan; p += 4) {
            const int8_t* pan0 = L.W_vnni.ptr + static_cast<size_t>(p) * pan_stride;
            const int8_t* pan1 = pan0 + pan_stride;
            const int8_t* pan2 = pan1 + pan_stride;
            const int8_t* pan3 = pan2 + pan_stride;
            const int m0 = p * PW;

            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 +  0));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 +  8));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 16));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 24));
            __m256i a4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 32));
            __m256i a5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 40));
            __m256i a6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 48));
            __m256i a7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 56));

            for (int k4 = 0; k4 < L.K4; ++k4) {
                const __m256i xv = _mm256_set1_epi32(u4_ptr[k4]);
                const size_t off = static_cast<size_t>(k4) * 64u;
                a0 = dpbusd_dispatch<UseVnni>(a0, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off)));
                a1 = dpbusd_dispatch<UseVnni>(a1, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off + 32)));
                a2 = dpbusd_dispatch<UseVnni>(a2, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off)));
                a3 = dpbusd_dispatch<UseVnni>(a3, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off + 32)));
                a4 = dpbusd_dispatch<UseVnni>(a4, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan2 + off)));
                a5 = dpbusd_dispatch<UseVnni>(a5, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan2 + off + 32)));
                a6 = dpbusd_dispatch<UseVnni>(a6, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan3 + off)));
                a7 = dpbusd_dispatch<UseVnni>(a7, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan3 + off + 32)));
            }

            auto finish8 = [&](int off8, __m256i acc) {
                __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + off8)), _mm256_load_ps(L.bias.ptr + m0 + off8));
                if constexpr (Accum) f = _mm256_add_ps(f, _mm256_loadu_ps(y + m0 + off8));
                _mm256_storeu_ps(y + m0 + off8, f);
            };
            finish8( 0, a0); finish8( 8, a1); finish8(16, a2); finish8(24, a3);
            finish8(32, a4); finish8(40, a5); finish8(48, a6); finish8(56, a7);
        }
        for (; p + 2 <= L.npan; p += 2) {
            const int8_t* pan0 = L.W_vnni.ptr + static_cast<size_t>(p) * pan_stride;
            const int8_t* pan1 = pan0 + pan_stride;
            const int m0 = p * PW;

            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 8));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 16));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(L.neg_col_sum128.ptr + m0 + 24));

            for (int k4 = 0; k4 < L.K4; ++k4) {
                const __m256i xv = _mm256_set1_epi32(u4_ptr[k4]);
                const size_t off = static_cast<size_t>(k4) * 64u;
                a0 = dpbusd_dispatch<UseVnni>(a0, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off)));
                a1 = dpbusd_dispatch<UseVnni>(a1, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off + 32)));
                a2 = dpbusd_dispatch<UseVnni>(a2, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off)));
                a3 = dpbusd_dispatch<UseVnni>(a3, xv, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off + 32)));
            }

            __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0)),      _mm256_load_ps(L.bias.ptr + m0));
            __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + 8)),  _mm256_load_ps(L.bias.ptr + m0 + 8));
            __m256 f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + 16)), _mm256_load_ps(L.bias.ptr + m0 + 16));
            __m256 f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + 24)), _mm256_load_ps(L.bias.ptr + m0 + 24));
            if constexpr (Accum) {
                f0 = _mm256_add_ps(f0, _mm256_loadu_ps(y + m0));
                f1 = _mm256_add_ps(f1, _mm256_loadu_ps(y + m0 + 8));
                f2 = _mm256_add_ps(f2, _mm256_loadu_ps(y + m0 + 16));
                f3 = _mm256_add_ps(f3, _mm256_loadu_ps(y + m0 + 24));
            }
            _mm256_storeu_ps(y + m0,      f0);
            _mm256_storeu_ps(y + m0 + 8,  f1);
            _mm256_storeu_ps(y + m0 + 16, f2);
            _mm256_storeu_ps(y + m0 + 24, f3);
        }
        if (p < L.npan) {
            run_1panel_int8<1, Accum, UseVnni>(L, p, u_tmp, L.K, &sx, y, L.M);
        }
#elif defined(BGBOT_DCFN_NEON_I8MM)
        const float32x4_t vsx = vdupq_n_f32(sx);
        const int32x4_t zero = vdupq_n_s32(0);
        const size_t pan_stride = static_cast<size_t>(L.K8) * 128u;
        int p = 0;
        for (; p + 2 <= L.npan; p += 2) {
            const int8_t* pan0 = L.W_vnni.ptr + static_cast<size_t>(p) * pan_stride;
            const int8_t* pan1 = pan0 + pan_stride;
            const int m0 = p * PW;

            int32x4_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            int32x4_t a4 = zero, a5 = zero, a6 = zero, a7 = zero;
            int32x4_t b0 = zero, b1 = zero, b2 = zero, b3 = zero;
            int32x4_t b4 = zero, b5 = zero, b6 = zero, b7 = zero;

            for (int k8 = 0; k8 < L.K8; ++k8) {
                const uint8x8_t uo = vld1_u8(u_tmp + 8 * k8);
                const uint8x16_t udup = vcombine_u8(uo, uo);
                const size_t off = static_cast<size_t>(k8) * 128u;
                a0 = vusdotq_s32(a0, udup, vld1q_s8(pan0 + off +   0));
                a1 = vusdotq_s32(a1, udup, vld1q_s8(pan0 + off +  16));
                a2 = vusdotq_s32(a2, udup, vld1q_s8(pan0 + off +  32));
                a3 = vusdotq_s32(a3, udup, vld1q_s8(pan0 + off +  48));
                a4 = vusdotq_s32(a4, udup, vld1q_s8(pan0 + off +  64));
                a5 = vusdotq_s32(a5, udup, vld1q_s8(pan0 + off +  80));
                a6 = vusdotq_s32(a6, udup, vld1q_s8(pan0 + off +  96));
                a7 = vusdotq_s32(a7, udup, vld1q_s8(pan0 + off + 112));

                b0 = vusdotq_s32(b0, udup, vld1q_s8(pan1 + off +   0));
                b1 = vusdotq_s32(b1, udup, vld1q_s8(pan1 + off +  16));
                b2 = vusdotq_s32(b2, udup, vld1q_s8(pan1 + off +  32));
                b3 = vusdotq_s32(b3, udup, vld1q_s8(pan1 + off +  48));
                b4 = vusdotq_s32(b4, udup, vld1q_s8(pan1 + off +  64));
                b5 = vusdotq_s32(b5, udup, vld1q_s8(pan1 + off +  80));
                b6 = vusdotq_s32(b6, udup, vld1q_s8(pan1 + off +  96));
                b7 = vusdotq_s32(b7, udup, vld1q_s8(pan1 + off + 112));
            }

            auto finish4 = [&](int off4, int32x4_t lo_pair, int32x4_t hi_pair) {
                const int m = m0 + off4;
                const int32x4_t iv = vaddq_s32(vpaddq_s32(lo_pair, hi_pair), vld1q_s32(L.neg_col_sum128.ptr + m));
                float32x4_t fv = vfmaq_f32(
                    vld1q_f32(L.bias.ptr + m),
                    vcvtq_f32_s32(iv),
                    vmulq_f32(vsx, vld1q_f32(L.scale_w.ptr + m)));
                if constexpr (Accum) fv = vaddq_f32(fv, vld1q_f32(y + m));
                vst1q_f32(y + m, fv);
            };
            finish4( 0, a0, a1); finish4( 4, a2, a3); finish4( 8, a4, a5); finish4(12, a6, a7);
            finish4(16, b0, b1); finish4(20, b2, b3); finish4(24, b4, b5); finish4(28, b6, b7);
        }
        if (p < L.npan) {
            run_1panel_int8<1, Accum, false>(L, p, u_tmp, L.K, &sx, y, L.M);
        }
#else
        for (int p = 0; p < L.npan; ++p) {
            run_1panel_int8<1, Accum, false>(L, p, u_tmp, L.K, &sx, y, L.M);
        }
#endif
    }

    template <bool Accum, bool UseVnni>
    static inline void run_linear_int8_batch(const PackedLinearInt8& L,
                                             const float* __restrict A, int lda,
                                             int n_rows,
                                             uint8_t* __restrict U_q,
                                             float* __restrict row_scales,
                                             float* __restrict B_out, int ldb,
                                             int max_panels = -1)
    {
        for (int r = 0; r < n_rows; ++r) {
            row_scales[r] = quantize_row_u8_scalar(A + static_cast<size_t>(r) * lda, L.K, U_q + static_cast<size_t>(r) * L.K);
        }
        const int n_full6 = n_rows / 6;
        const int rem6 = n_rows - n_full6 * 6;
        const int npan_lim = (max_panels > 0 && max_panels < L.npan) ? max_panels : L.npan;
        for (int p = 0; p < npan_lim; ++p) {
            for (int t = 0; t < n_full6; ++t) {
                const int r = t * 6;
                run_1panel_int8<6, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            }
            const int r = n_full6 * 6;
            if (rem6 == 5) run_1panel_int8<5, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 4) run_1panel_int8<4, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 3) run_1panel_int8<3, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 2) run_1panel_int8<2, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 1) run_1panel_int8<1, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
        }
    }

    struct SpecialistScratchV6 {
        alignas(64) float p0_1row[MAX_S2];
        alignas(64) float h0_1row[MAX_S];
        alignas(64) float g112_1row[MAX_GLOB_DIM];
        alignas(64) float b_buf[CHUNK_V6 * MAX_B];
        alignas(64) float zb_buf[CHUNK_V6 * MAX_M2];
        alignas(64) float gb_buf[CHUNK_V6 * MAX_M];
        alignas(64) float feat_buf[CHUNK_V6 * (MAX_S + MAX_B)];
        alignas(64) uint8_t u8_buf[CHUNK_V6 * (MAX_S + MAX_B)];
        alignas(64) float sc_buf[CHUNK_V6];
    };

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC pop_options
#endif
    static inline SpecialistScratchV6& tls_scratch_v6() {
        static thread_local SpecialistScratchV6 sc;
        return sc;
    }

    template <bool UseVnni>
    inline void forward_specialist_impl(int spec_id,
                                        const float* __restrict h0_rows,
                                        int n_rows,
                                        float* __restrict out_head_rows,
                                        int out_stride,
                                        bool need_cl6 = true) const
    {
        const auto& sp = specs[static_cast<size_t>(spec_id)];
        auto& sc = tls_scratch_v6();
        const int head_panels = need_cl6 ? sp.head_board.npan : ((G2 + E + PW - 1) / PW);

        if (n_rows == 1) {
            matvec_int8_1row<false, UseVnni>(sp.proj_h0, h0_rows, sc.u8_buf, sc.b_buf);
            for (int l = 0; l < sp.L; ++l) {
                matvec_int8_1row<false, UseVnni>(sp.blk_up[l], sc.b_buf, sc.u8_buf, sc.zb_buf);
                apply_reglu_pair(sc.zb_buf, sp.M, sc.gb_buf);
                matvec_int8_1row<true, UseVnni>(sp.blk_dn[l], sc.gb_buf, sc.u8_buf, sc.b_buf);
            }
            std::memcpy(sc.feat_buf, h0_rows, static_cast<size_t>(sp.S) * sizeof(float));
            std::memcpy(sc.feat_buf + sp.S, sc.b_buf, static_cast<size_t>(sp.B) * sizeof(float));
            matvec_int8_1row<false, UseVnni>(sp.head_board, sc.feat_buf, sc.u8_buf, out_head_rows);
            return;
        }

        for (int c0 = 0; c0 < n_rows; c0 += CHUNK_V6) {
            const int cn = std::min(CHUNK_V6, n_rows - c0);
            const float* h0_c = h0_rows + static_cast<size_t>(c0) * sp.S;

            run_linear_int8_batch<false, UseVnni>(sp.proj_h0, h0_c, sp.S, cn, sc.u8_buf, sc.sc_buf, sc.b_buf, sp.B);

            for (int l = 0; l < sp.L; ++l) {
                run_linear_int8_batch<false, UseVnni>(sp.blk_up[l], sc.b_buf, sp.B, cn, sc.u8_buf, sc.sc_buf, sc.zb_buf, 2 * sp.M);
                for (int r = 0; r < cn; ++r) {
                    apply_reglu_pair(
                        sc.zb_buf + static_cast<size_t>(r) * (2 * sp.M),
                        sp.M,
                        sc.gb_buf + static_cast<size_t>(r) * sp.M);
                }
                run_linear_int8_batch<true, UseVnni>(sp.blk_dn[l], sc.gb_buf, sp.M, cn, sc.u8_buf, sc.sc_buf, sc.b_buf, sp.B);
            }

            for (int r = 0; r < cn; ++r) {
                float* f_dst = sc.feat_buf + static_cast<size_t>(r) * sp.F;
                std::memcpy(f_dst, h0_c + static_cast<size_t>(r) * sp.S, static_cast<size_t>(sp.S) * sizeof(float));
                std::memcpy(f_dst + sp.S, sc.b_buf + static_cast<size_t>(r) * sp.B, static_cast<size_t>(sp.B) * sizeof(float));
            }
            run_linear_int8_batch<false, UseVnni>(
                sp.head_board, sc.feat_buf, sp.F, cn, sc.u8_buf, sc.sc_buf,
                out_head_rows + static_cast<size_t>(c0) * out_stride, out_stride, head_panels);
        }
    }

    inline void forward_specialist_h0_to_head(int spec_id,
                                              const float* __restrict h0_rows,
                                              int n_rows,
                                              float* __restrict out_head_rows,
                                              int out_stride,
                                              bool need_cl6 = true) const
    {
        if (use_vnni) {
            forward_specialist_impl<true>(spec_id, h0_rows, n_rows, out_head_rows, out_stride, need_cl6);
        } else {
            forward_specialist_impl<false>(spec_id, h0_rows, n_rows, out_head_rows, out_stride, need_cl6);
        }
    }

    inline void encode_single_board_summary(const Board& roller_b,
                                            const Board& post_b,
                                            BoardSummaryV6& sum,
                                            int pinned_cont_regime20 = -1,
                                            bool use_deep_cube = false) const
    {
        auto& sc = tls_scratch_v6();
        bool contact_free = false;
        sum.spec_id = static_cast<int16_t>(classify_board_v6(
            roller_b, post_b, contact_free, sc.g112_1row, &sum.limits,
            nullptr, nullptr, 0, nullptr, pinned_cont_regime20));
        std::memcpy(sum.phase16, sc.g112_1row, PHASE_DIM * sizeof(float));
        if (contact_free) {
            race_stem_for(sum.spec_id).compute_h0_direct(post_b, sc.g112_1row, sc.h0_1row);
        } else if (use_deep_cube && has_deep_cube_v63 && sum.spec_id >= 29 && sum.spec_id < 35) {
            const int loc = sum.spec_id - 29;
            deep_cube_stems[static_cast<size_t>(loc)].compute_h0_direct(post_b, sc.g112_1row, sc.h0_1row);
            sum.spec_id = static_cast<int16_t>(n_specs + loc);
        } else {
            cont_stem_for(sum.spec_id).compute_h0_direct(post_b, sc.g112_1row, sc.h0_1row);
        }
        forward_specialist_h0_to_head(sum.spec_id, sc.h0_1row, 1, sum.head_buf, head_out);
    }

    inline void readout_cubeless5_from_summary(const BoardSummaryV6& sum,
                                               std::array<float, 5>& out_probs,
                                               float& out_cl_eq) const
    {
        if (!has_cubeless6) {
            out_probs = {0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
            out_cl_eq = 0.0f;
            return;
        }
        const float* logits = sum.head_buf + G2 + E;
        const bool m6[CL_CLASSES] = {
            true, sum.limits.max_win >= 1.5f, sum.limits.max_win >= 2.5f,
            true, sum.limits.max_loss >= 1.5f, sum.limits.max_loss >= 2.5f,
        };
        float max_l = -1e30f;
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c] && logits[c] > max_l) max_l = logits[c];
        }
        float q[CL_CLASSES]{};
        float sum_e = 0.0f;
#if defined(BGBOT_DCFN_AVX2)
        alignas(32) float cl_in[8]{};
        alignas(32) float cl_exp[8];
        for (int c = 0; c < CL_CLASSES; ++c) cl_in[c] = logits[c];
        _mm256_store_ps(cl_exp, fast_exp256_neg(_mm256_sub_ps(_mm256_load_ps(cl_in), _mm256_set1_ps(max_l))));
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) { q[c] = cl_exp[c]; sum_e += cl_exp[c]; }
        }
#elif defined(BGBOT_DCFN_NEON)
        alignas(16) float cl_in[8]{};
        alignas(16) float cl_exp[8];
        for (int c = 0; c < CL_CLASSES; ++c) cl_in[c] = logits[c];
        const float32x4_t vmax = vdupq_n_f32(max_l);
        vst1q_f32(cl_exp + 0, fast_exp128_neg(vsubq_f32(vld1q_f32(cl_in + 0), vmax)));
        vst1q_f32(cl_exp + 4, fast_exp128_neg(vsubq_f32(vld1q_f32(cl_in + 4), vmax)));
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) { q[c] = cl_exp[c]; sum_e += cl_exp[c]; }
        }
#else
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                q[c] = e;
                sum_e += e;
            }
        }
#endif
        if (sum_e > 0.0f) {
            const float inv = 1.0f / sum_e;
            for (int c = 0; c < CL_CLASSES; ++c) q[c] *= inv;
        } else {
            q[0] = 0.5f;
            q[3] = 0.5f;
        }
        const float bw = q[2];
        const float gw = q[1] + q[2];
        const float w  = q[0] + gw;
        const float bl = q[5];
        const float gl = q[4] + q[5];
        out_probs = {w, gw, bw, gl, bl};
        out_cl_eq = 2.0f * w - 1.0f + gw + bw - gl - bl;
    }

    template <typename MaskFn, typename OwnerFn, typename OutStruct>
    inline float eval_summary_for_ctx(const BoardSummaryV6& sum,
                                      CompiledCtxV6& cctx,
                                      const CubeInfo& ci,
                                      MaskFn&& mask_fn,
                                      OwnerFn&& owner_fn,
                                      OutStruct* out_outcomes = nullptr) const
    {
        const int sid = sum.spec_id;
        ensure_spec_ctx(cctx, sid, out_outcomes != nullptr);
        const auto& sp = specs[static_cast<size_t>(sid)];
        const auto& sc = cctx.specs[sid];

        const float* pu = sum.head_buf;
        const float* pv = sum.head_buf + G;
        const float* e_base = sum.head_buf + G2;
        const float* z_cl6 = sum.head_buf + G2 + E;

        alignas(32) float g[MAX_G];
        alignas(32) float escore[MAX_E];
        alignas(32) float rlog[MAX_E];
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        for (int j = 0; j < G; j += 8) {
            const __m256 u = _mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(pu + j), _mm256_loadu_ps(sc.c_uv + j)), zero);
            const __m256 v = _mm256_add_ps(_mm256_loadu_ps(pv + j), _mm256_loadu_ps(sc.c_uv + G + j));
            _mm256_store_ps(g + j, _mm256_mul_ps(u, v));
        }
        if (has_ctx_res2) {
            alignas(32) float z2[MAX_G2];
            std::memcpy(z2, sc.c_uv2, static_cast<size_t>(G2) * sizeof(float));
            for (int j = 0; j < G; ++j) {
                const __m256 gj = _mm256_broadcast_ss(g + j);
                const float* w = sp.W_g2.ptr + static_cast<size_t>(j) * static_cast<size_t>(G2);
                for (int k = 0; k < G2; k += 16) {
                    _mm256_store_ps(z2 + k,     _mm256_fmadd_ps(gj, _mm256_load_ps(w + k),     _mm256_load_ps(z2 + k)));
                    _mm256_store_ps(z2 + k + 8, _mm256_fmadd_ps(gj, _mm256_load_ps(w + k + 8), _mm256_load_ps(z2 + k + 8)));
                }
            }
            for (int j = 0; j < G; j += 8) {
                const __m256 u2 = _mm256_max_ps(_mm256_load_ps(z2 + j), zero);
                const __m256 v2 = _mm256_load_ps(z2 + G + j);
                _mm256_store_ps(g + j, _mm256_fmadd_ps(u2, v2, _mm256_load_ps(g + j)));
            }
        }
        if (E == 32) {
            __m256 e0 = _mm256_loadu_ps(e_base);
            __m256 e1 = _mm256_loadu_ps(e_base + 8);
            __m256 e2 = _mm256_loadu_ps(e_base + 16);
            __m256 e3 = _mm256_loadu_ps(e_base + 24);
            for (int j = 0; j < G; ++j) {
                const __m256 gv = _mm256_broadcast_ss(g + j);
                const float* w = sp.W_egate.ptr + static_cast<size_t>(j) * 32;
                e0 = _mm256_fmadd_ps(gv, _mm256_load_ps(w),      e0);
                e1 = _mm256_fmadd_ps(gv, _mm256_load_ps(w + 8),  e1);
                e2 = _mm256_fmadd_ps(gv, _mm256_load_ps(w + 16), e2);
                e3 = _mm256_fmadd_ps(gv, _mm256_load_ps(w + 24), e3);
            }
            _mm256_store_ps(escore,      e0);
            _mm256_store_ps(escore + 8,  e1);
            _mm256_store_ps(escore + 16, e2);
            _mm256_store_ps(escore + 24, e3);
        } else {
            __m256 e0 = _mm256_loadu_ps(e_base);
            __m256 e1 = _mm256_loadu_ps(e_base + 8);
            for (int j = 0; j < G; ++j) {
                const __m256 gv = _mm256_broadcast_ss(g + j);
                const float* w = sp.W_egate.ptr + static_cast<size_t>(j) * 16;
                e0 = _mm256_fmadd_ps(gv, _mm256_load_ps(w),     e0);
                e1 = _mm256_fmadd_ps(gv, _mm256_load_ps(w + 8), e1);
            }
            _mm256_store_ps(escore,     e0);
            _mm256_store_ps(escore + 8, e1);
        }
        alignas(32) float rh[MAX_RH];
        std::memcpy(rh, sc.r_ctx_b, static_cast<size_t>(Rh) * sizeof(float));
        for (int k = 0; k < PHASE_DIM; ++k) {
            const __m256 xvec = _mm256_broadcast_ss(sum.phase16 + k);
            const float* w = sp.W_r1.ptr + static_cast<size_t>(k) * Rh;
            for (int j = 0; j < Rh; j += 16) {
                _mm256_store_ps(rh + j,     _mm256_fmadd_ps(xvec, _mm256_load_ps(w + j),     _mm256_load_ps(rh + j)));
                _mm256_store_ps(rh + j + 8, _mm256_fmadd_ps(xvec, _mm256_load_ps(w + j + 8), _mm256_load_ps(rh + j + 8)));
            }
        }
        for (int j = 0; j < Rh; j += 8) {
            _mm256_store_ps(rh + j, _mm256_max_ps(_mm256_load_ps(rh + j), zero));
        }
        if (E == 32) {
            __m256 rl0 = _mm256_load_ps(sp.b_r2.ptr);
            __m256 rl1 = _mm256_load_ps(sp.b_r2.ptr + 8);
            __m256 rl2 = _mm256_load_ps(sp.b_r2.ptr + 16);
            __m256 rl3 = _mm256_load_ps(sp.b_r2.ptr + 24);
            for (int j = 0; j < Rh; ++j) {
                const __m256 hvec = _mm256_broadcast_ss(rh + j);
                const float* w = sp.W_r2.ptr + static_cast<size_t>(j) * 32;
                rl0 = _mm256_fmadd_ps(hvec, _mm256_load_ps(w),      rl0);
                rl1 = _mm256_fmadd_ps(hvec, _mm256_load_ps(w + 8),  rl1);
                rl2 = _mm256_fmadd_ps(hvec, _mm256_load_ps(w + 16), rl2);
                rl3 = _mm256_fmadd_ps(hvec, _mm256_load_ps(w + 24), rl3);
            }
            _mm256_store_ps(rlog,      rl0);
            _mm256_store_ps(rlog + 8,  rl1);
            _mm256_store_ps(rlog + 16, rl2);
            _mm256_store_ps(rlog + 24, rl3);
        } else {
            __m256 rl0 = _mm256_load_ps(sp.b_r2.ptr);
            __m256 rl1 = _mm256_load_ps(sp.b_r2.ptr + 8);
            for (int j = 0; j < Rh; ++j) {
                const __m256 hvec = _mm256_broadcast_ss(rh + j);
                const float* w = sp.W_r2.ptr + static_cast<size_t>(j) * 16;
                rl0 = _mm256_fmadd_ps(hvec, _mm256_load_ps(w),     rl0);
                rl1 = _mm256_fmadd_ps(hvec, _mm256_load_ps(w + 8), rl1);
            }
            _mm256_store_ps(rlog,     rl0);
            _mm256_store_ps(rlog + 8, rl1);
        }
#elif defined(BGBOT_DCFN_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int j = 0; j < G; j += 8) {
            const float32x4_t u0 = vmaxq_f32(vaddq_f32(vld1q_f32(pu + j + 0), vld1q_f32(sc.c_uv + j + 0)), zero);
            const float32x4_t u1 = vmaxq_f32(vaddq_f32(vld1q_f32(pu + j + 4), vld1q_f32(sc.c_uv + j + 4)), zero);
            const float32x4_t v0 = vaddq_f32(vld1q_f32(pv + j + 0), vld1q_f32(sc.c_uv + G + j + 0));
            const float32x4_t v1 = vaddq_f32(vld1q_f32(pv + j + 4), vld1q_f32(sc.c_uv + G + j + 4));
            vst1q_f32(g + j + 0, vmulq_f32(u0, v0));
            vst1q_f32(g + j + 4, vmulq_f32(u1, v1));
        }
        if (has_ctx_res2) {
            alignas(32) float z2[MAX_G2];
            std::memcpy(z2, sc.c_uv2, static_cast<size_t>(G2) * sizeof(float));
            for (int j = 0; j < G; ++j) {
                const float32x4_t gj = vdupq_n_f32(g[j]);
                const float* w = sp.W_g2.ptr + static_cast<size_t>(j) * static_cast<size_t>(G2);
                for (int k = 0; k < G2; k += 16) {
                    vst1q_f32(z2 + k +  0, vfmaq_f32(vld1q_f32(z2 + k +  0), gj, vld1q_f32(w + k +  0)));
                    vst1q_f32(z2 + k +  4, vfmaq_f32(vld1q_f32(z2 + k +  4), gj, vld1q_f32(w + k +  4)));
                    vst1q_f32(z2 + k +  8, vfmaq_f32(vld1q_f32(z2 + k +  8), gj, vld1q_f32(w + k +  8)));
                    vst1q_f32(z2 + k + 12, vfmaq_f32(vld1q_f32(z2 + k + 12), gj, vld1q_f32(w + k + 12)));
                }
            }
            for (int j = 0; j < G; j += 8) {
                const float32x4_t u0 = vmaxq_f32(vld1q_f32(z2 + j + 0), zero);
                const float32x4_t u1 = vmaxq_f32(vld1q_f32(z2 + j + 4), zero);
                vst1q_f32(g + j + 0, vfmaq_f32(vld1q_f32(g + j + 0), u0, vld1q_f32(z2 + G + j + 0)));
                vst1q_f32(g + j + 4, vfmaq_f32(vld1q_f32(g + j + 4), u1, vld1q_f32(z2 + G + j + 4)));
            }
        }
        if (E == 32) {
            float32x4_t e0 = vld1q_f32(e_base +  0), e1 = vld1q_f32(e_base +  4);
            float32x4_t e2 = vld1q_f32(e_base +  8), e3 = vld1q_f32(e_base + 12);
            float32x4_t e4 = vld1q_f32(e_base + 16), e5 = vld1q_f32(e_base + 20);
            float32x4_t e6 = vld1q_f32(e_base + 24), e7 = vld1q_f32(e_base + 28);
            for (int j = 0; j < G; ++j) {
                const float32x4_t gv = vdupq_n_f32(g[j]);
                const float* w = sp.W_egate.ptr + static_cast<size_t>(j) * 32;
                e0 = vfmaq_f32(e0, gv, vld1q_f32(w +  0)); e1 = vfmaq_f32(e1, gv, vld1q_f32(w +  4));
                e2 = vfmaq_f32(e2, gv, vld1q_f32(w +  8)); e3 = vfmaq_f32(e3, gv, vld1q_f32(w + 12));
                e4 = vfmaq_f32(e4, gv, vld1q_f32(w + 16)); e5 = vfmaq_f32(e5, gv, vld1q_f32(w + 20));
                e6 = vfmaq_f32(e6, gv, vld1q_f32(w + 24)); e7 = vfmaq_f32(e7, gv, vld1q_f32(w + 28));
            }
            vst1q_f32(escore +  0, e0); vst1q_f32(escore +  4, e1);
            vst1q_f32(escore +  8, e2); vst1q_f32(escore + 12, e3);
            vst1q_f32(escore + 16, e4); vst1q_f32(escore + 20, e5);
            vst1q_f32(escore + 24, e6); vst1q_f32(escore + 28, e7);
        } else {
            float32x4_t e0 = vld1q_f32(e_base +  0), e1 = vld1q_f32(e_base +  4);
            float32x4_t e2 = vld1q_f32(e_base +  8), e3 = vld1q_f32(e_base + 12);
            for (int j = 0; j < G; ++j) {
                const float32x4_t gv = vdupq_n_f32(g[j]);
                const float* w = sp.W_egate.ptr + static_cast<size_t>(j) * 16;
                e0 = vfmaq_f32(e0, gv, vld1q_f32(w +  0)); e1 = vfmaq_f32(e1, gv, vld1q_f32(w +  4));
                e2 = vfmaq_f32(e2, gv, vld1q_f32(w +  8)); e3 = vfmaq_f32(e3, gv, vld1q_f32(w + 12));
            }
            vst1q_f32(escore +  0, e0); vst1q_f32(escore +  4, e1);
            vst1q_f32(escore +  8, e2); vst1q_f32(escore + 12, e3);
        }
        alignas(32) float rh[MAX_RH];
        std::memcpy(rh, sc.r_ctx_b, static_cast<size_t>(Rh) * sizeof(float));
        for (int k = 0; k < PHASE_DIM; ++k) {
            const float32x4_t xvec = vdupq_n_f32(sum.phase16[k]);
            const float* w = sp.W_r1.ptr + static_cast<size_t>(k) * Rh;
            for (int j = 0; j < Rh; j += 16) {
                vst1q_f32(rh + j +  0, vfmaq_f32(vld1q_f32(rh + j +  0), xvec, vld1q_f32(w + j +  0)));
                vst1q_f32(rh + j +  4, vfmaq_f32(vld1q_f32(rh + j +  4), xvec, vld1q_f32(w + j +  4)));
                vst1q_f32(rh + j +  8, vfmaq_f32(vld1q_f32(rh + j +  8), xvec, vld1q_f32(w + j +  8)));
                vst1q_f32(rh + j + 12, vfmaq_f32(vld1q_f32(rh + j + 12), xvec, vld1q_f32(w + j + 12)));
            }
        }
        for (int j = 0; j < Rh; j += 4) {
            vst1q_f32(rh + j, vmaxq_f32(vld1q_f32(rh + j), zero));
        }
        if (E == 32) {
            float32x4_t r0 = vld1q_f32(sp.b_r2.ptr +  0), r1 = vld1q_f32(sp.b_r2.ptr +  4);
            float32x4_t r2 = vld1q_f32(sp.b_r2.ptr +  8), r3 = vld1q_f32(sp.b_r2.ptr + 12);
            float32x4_t r4 = vld1q_f32(sp.b_r2.ptr + 16), r5 = vld1q_f32(sp.b_r2.ptr + 20);
            float32x4_t r6 = vld1q_f32(sp.b_r2.ptr + 24), r7 = vld1q_f32(sp.b_r2.ptr + 28);
            for (int j = 0; j < Rh; ++j) {
                const float32x4_t hv = vdupq_n_f32(rh[j]);
                const float* w = sp.W_r2.ptr + static_cast<size_t>(j) * 32;
                r0 = vfmaq_f32(r0, hv, vld1q_f32(w +  0)); r1 = vfmaq_f32(r1, hv, vld1q_f32(w +  4));
                r2 = vfmaq_f32(r2, hv, vld1q_f32(w +  8)); r3 = vfmaq_f32(r3, hv, vld1q_f32(w + 12));
                r4 = vfmaq_f32(r4, hv, vld1q_f32(w + 16)); r5 = vfmaq_f32(r5, hv, vld1q_f32(w + 20));
                r6 = vfmaq_f32(r6, hv, vld1q_f32(w + 24)); r7 = vfmaq_f32(r7, hv, vld1q_f32(w + 28));
            }
            vst1q_f32(rlog +  0, r0); vst1q_f32(rlog +  4, r1);
            vst1q_f32(rlog +  8, r2); vst1q_f32(rlog + 12, r3);
            vst1q_f32(rlog + 16, r4); vst1q_f32(rlog + 20, r5);
            vst1q_f32(rlog + 24, r6); vst1q_f32(rlog + 28, r7);
        } else {
            float32x4_t r0 = vld1q_f32(sp.b_r2.ptr +  0), r1 = vld1q_f32(sp.b_r2.ptr +  4);
            float32x4_t r2 = vld1q_f32(sp.b_r2.ptr +  8), r3 = vld1q_f32(sp.b_r2.ptr + 12);
            for (int j = 0; j < Rh; ++j) {
                const float32x4_t hv = vdupq_n_f32(rh[j]);
                const float* w = sp.W_r2.ptr + static_cast<size_t>(j) * 16;
                r0 = vfmaq_f32(r0, hv, vld1q_f32(w +  0)); r1 = vfmaq_f32(r1, hv, vld1q_f32(w +  4));
                r2 = vfmaq_f32(r2, hv, vld1q_f32(w +  8)); r3 = vfmaq_f32(r3, hv, vld1q_f32(w + 12));
            }
            vst1q_f32(rlog +  0, r0); vst1q_f32(rlog +  4, r1);
            vst1q_f32(rlog +  8, r2); vst1q_f32(rlog + 12, r3);
        }
#else
        for (int j = 0; j < G; ++j) {
            g[j] = std::max(0.0f, pu[j] + sc.c_uv[j]) * (pv[j] + sc.c_uv[G + j]);
        }
        if (has_ctx_res2) {
            alignas(32) float z2[MAX_G2];
            std::memcpy(z2, sc.c_uv2, static_cast<size_t>(G2) * sizeof(float));
            for (int j = 0; j < G; ++j) {
                const float* w = sp.W_g2.ptr + static_cast<size_t>(j) * static_cast<size_t>(G2);
                for (int k = 0; k < G2; ++k) z2[k] += g[j] * w[k];
            }
            for (int j = 0; j < G; ++j) {
                g[j] += std::max(0.0f, z2[j]) * z2[G + j];
            }
        }
        std::memcpy(escore, e_base, static_cast<size_t>(E) * sizeof(float));
        for (int j = 0; j < G; ++j) {
            const float* w = sp.W_egate.ptr + static_cast<size_t>(j) * static_cast<size_t>(E);
            for (int e = 0; e < E; ++e) escore[e] += g[j] * w[e];
        }
        alignas(32) float rh[MAX_RH];
        std::memcpy(rh, sc.r_ctx_b, static_cast<size_t>(Rh) * sizeof(float));
        for (int k = 0; k < PHASE_DIM; ++k) {
            const float* w = sp.W_r1.ptr + static_cast<size_t>(k) * Rh;
            for (int j = 0; j < Rh; ++j) rh[j] += sum.phase16[k] * w[j];
        }
        std::memcpy(rlog, sp.b_r2.ptr, static_cast<size_t>(E) * sizeof(float));
        for (int j = 0; j < Rh; ++j) {
            if (rh[j] <= 0.0f) continue;
            const float* w = sp.W_r2.ptr + static_cast<size_t>(j) * static_cast<size_t>(E);
            for (int e = 0; e < E; ++e) rlog[e] += rh[j] * w[e];
        }
#endif
        float raw_val = 0.0f;
#if defined(BGBOT_DCFN_AVX2)
        if (E == 32) {
            const __m256 rl0 = _mm256_load_ps(rlog);
            const __m256 rl1 = _mm256_load_ps(rlog + 8);
            const __m256 rl2 = _mm256_load_ps(rlog + 16);
            const __m256 rl3 = _mm256_load_ps(rlog + 24);
            __m256 m256 = _mm256_max_ps(_mm256_max_ps(rl0, rl1), _mm256_max_ps(rl2, rl3));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const __m256 vmax_rl = _mm256_set1_ps(_mm_cvtss_f32(m128));
            const __m256 a0 = fast_exp256_neg(_mm256_sub_ps(rl0, vmax_rl));
            const __m256 a1 = fast_exp256_neg(_mm256_sub_ps(rl1, vmax_rl));
            const __m256 a2 = fast_exp256_neg(_mm256_sub_ps(rl2, vmax_rl));
            const __m256 a3 = fast_exp256_neg(_mm256_sub_ps(rl3, vmax_rl));
            const __m256 vsum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            const __m256 vdot = _mm256_add_ps(
                _mm256_fmadd_ps(a0, _mm256_load_ps(escore),      _mm256_mul_ps(a1, _mm256_load_ps(escore + 8))),
                _mm256_fmadd_ps(a2, _mm256_load_ps(escore + 16), _mm256_mul_ps(a3, _mm256_load_ps(escore + 24)))
            );
            __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
            s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
            const float sum_ra = _mm_cvtss_f32(_mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1)));
            __m128 d128 = _mm_add_ps(_mm256_castps256_ps128(vdot), _mm256_extractf128_ps(vdot, 1));
            d128 = _mm_add_ps(d128, _mm_movehl_ps(d128, d128));
            const float dot_ve = _mm_cvtss_f32(_mm_add_ss(d128, _mm_shuffle_ps(d128, d128, 1)));
            raw_val = (sum_ra > 0.0f) ? (dot_ve / sum_ra) : 0.0f;
        } else {
            const __m256 rl0 = _mm256_load_ps(rlog);
            const __m256 rl1 = _mm256_load_ps(rlog + 8);
            __m256 m256 = _mm256_max_ps(rl0, rl1);
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const __m256 vmax_rl = _mm256_set1_ps(_mm_cvtss_f32(m128));
            const __m256 a0 = fast_exp256_neg(_mm256_sub_ps(rl0, vmax_rl));
            const __m256 a1 = fast_exp256_neg(_mm256_sub_ps(rl1, vmax_rl));
            const __m256 vsum = _mm256_add_ps(a0, a1);
            const __m256 vdot = _mm256_fmadd_ps(a0, _mm256_load_ps(escore), _mm256_mul_ps(a1, _mm256_load_ps(escore + 8)));
            __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
            s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
            const float sum_ra = _mm_cvtss_f32(_mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1)));
            __m128 d128 = _mm_add_ps(_mm256_castps256_ps128(vdot), _mm256_extractf128_ps(vdot, 1));
            d128 = _mm_add_ps(d128, _mm_movehl_ps(d128, d128));
            const float dot_ve = _mm_cvtss_f32(_mm_add_ss(d128, _mm_shuffle_ps(d128, d128, 1)));
            raw_val = (sum_ra > 0.0f) ? (dot_ve / sum_ra) : 0.0f;
        }
#elif defined(BGBOT_DCFN_NEON)
        float32x4_t vmax_v = vmaxq_f32(
            vmaxq_f32(vld1q_f32(rlog + 0), vld1q_f32(rlog + 4)),
            vmaxq_f32(vld1q_f32(rlog + 8), vld1q_f32(rlog + 12)));
        if (E == 32) {
            vmax_v = vmaxq_f32(vmax_v, vmaxq_f32(
                vmaxq_f32(vld1q_f32(rlog + 16), vld1q_f32(rlog + 20)),
                vmaxq_f32(vld1q_f32(rlog + 24), vld1q_f32(rlog + 28))));
        }
        const float32x4_t vmax_rl = vdupq_n_f32(vmaxvq_f32(vmax_v));
        float32x4_t vsum = vdupq_n_f32(0.0f);
        float32x4_t vdot = vdupq_n_f32(0.0f);
        for (int e = 0; e < E; e += 4) {
            const float32x4_t a = fast_exp128_neg(vsubq_f32(vld1q_f32(rlog + e), vmax_rl));
            vsum = vaddq_f32(vsum, a);
            vdot = vfmaq_f32(vdot, a, vld1q_f32(escore + e));
        }
        const float sum_ra = vaddvq_f32(vsum);
        const float dot_ve = vaddvq_f32(vdot);
        raw_val = (sum_ra > 0.0f) ? (dot_ve / sum_ra) : 0.0f;
#else
        float max_rl = rlog[0];
        for (int e = 1; e < E; ++e) if (rlog[e] > max_rl) max_rl = rlog[e];
        float sum_ra = 0.0f;
        float dot_ve = 0.0f;
        for (int e = 0; e < E; ++e) {
            const float a = std::exp(std::clamp(rlog[e] - max_rl, -40.0f, 0.0f));
            sum_ra += a;
            dot_ve += a * escore[e];
        }
        raw_val = (sum_ra > 0.0f) ? (dot_ve / sum_ra) : 0.0f;
#endif

        if (out_outcomes && has_outcomes78) {
            alignas(32) float gec[MAX_G + MAX_E + 8];
            std::memcpy(gec, g, static_cast<size_t>(G) * sizeof(float));
            std::memcpy(gec + G, escore, static_cast<size_t>(E) * sizeof(float));
            std::memcpy(gec + G + E, z_cl6, 6 * sizeof(float));
            const int gec_dim = G + E + 6;

            alignas(32) float logits[OUT_PADDED];
#if defined(BGBOT_DCFN_AVX2)
            __m256 o0 = _mm256_load_ps(sc.out78_ctx_b +  0);
            __m256 o1 = _mm256_load_ps(sc.out78_ctx_b +  8);
            __m256 o2 = _mm256_load_ps(sc.out78_ctx_b + 16);
            __m256 o3 = _mm256_load_ps(sc.out78_ctx_b + 24);
            __m256 o4 = _mm256_load_ps(sc.out78_ctx_b + 32);
            __m256 o5 = _mm256_load_ps(sc.out78_ctx_b + 40);
            __m256 o6 = _mm256_load_ps(sc.out78_ctx_b + 48);
            __m256 o7 = _mm256_load_ps(sc.out78_ctx_b + 56);
            __m256 o8 = _mm256_load_ps(sc.out78_ctx_b + 64);
            __m256 o9 = _mm256_load_ps(sc.out78_ctx_b + 72);
            for (int j = 0; j < gec_dim; ++j) {
                const __m256 x = _mm256_broadcast_ss(gec + j);
                const uint16_t* w = sp.W_out78_gec.ptr + static_cast<size_t>(j) * OUT_PADDED;
                o0 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, load_fp16x8_aligned(w + 72), o9);
            }
            _mm256_store_ps(logits +  0, o0);
            _mm256_store_ps(logits +  8, o1);
            _mm256_store_ps(logits + 16, o2);
            _mm256_store_ps(logits + 24, o3);
            _mm256_store_ps(logits + 32, o4);
            _mm256_store_ps(logits + 40, o5);
            _mm256_store_ps(logits + 48, o6);
            _mm256_store_ps(logits + 56, o7);
            _mm256_store_ps(logits + 64, o8);
            _mm256_store_ps(logits + 72, o9);
#elif defined(BGBOT_DCFN_NEON_I8MM)
            float32x4_t o[20];
            for (int q = 0; q < 20; ++q) o[q] = vld1q_f32(sc.out78_ctx_b + 4 * q);
            for (int j = 0; j < gec_dim; ++j) {
                const float32x4_t x = vdupq_n_f32(gec[j]);
                const uint16_t* w = sp.W_out78_gec.ptr + static_cast<size_t>(j) * OUT_PADDED;
                for (int q = 0; q < 10; ++q) {
                    float32x4_t lo, hi;
                    load_fp16x8_neon(w + 8 * q, lo, hi);
                    o[2 * q + 0] = vfmaq_f32(o[2 * q + 0], x, lo);
                    o[2 * q + 1] = vfmaq_f32(o[2 * q + 1], x, hi);
                }
            }
            for (int q = 0; q < 20; ++q) vst1q_f32(logits + 4 * q, o[q]);
#else
            std::memcpy(logits, sc.out78_ctx_b, OUT_CLASSES * sizeof(float));
            for (int j = 0; j < gec_dim; ++j) {
                const float xv = gec[j];
                if (xv == 0.0f) continue;
                const uint16_t* w = sp.W_out78_gec.ptr + static_cast<size_t>(j) * OUT_PADDED;
                for (int c = 0; c < OUT_CLASSES; ++c) logits[c] += xv * fp16_to_fp32_scalar(w[c]);
            }
#endif
            if (!cctx.has_mask_cache) {
                for (int lw = 1; lw <= 3; ++lw) {
                    for (int ll = 1; ll <= 3; ++ll) {
                        const ridge_detail::OutcomeLimits ltmp{static_cast<float>(lw), static_cast<float>(ll), 0, 0};
                        const auto m = mask_fn(ltmp, ci);
                        uint8_t* dst_m = cctx.mask78_cache[(lw - 1) * 3 + (ll - 1)];
                        for (int c = 0; c < OUT_CLASSES; ++c) dst_m[c] = m[c] ? 1u : 0u;
                    }
                }
                cctx.has_mask_cache = true;
            }
            const int lw_i = std::clamp(static_cast<int>(sum.limits.max_win), 1, 3);
            const int ll_i = std::clamp(static_cast<int>(sum.limits.max_loss), 1, 3);
            const uint8_t* mask = cctx.mask78_cache[(lw_i - 1) * 3 + (ll_i - 1)];
            float max_l = -1e30f;
            for (int c = 0; c < OUT_CLASSES; ++c) {
                if (mask[c] && logits[c] > max_l) max_l = logits[c];
            }
            OutStruct out{};
            out.start_cube = std::max(1, ci.cube_value);
            out.start_owner = owner_fn(ci.owner);
#if defined(BGBOT_DCFN_AVX2)
            const __m256 vmax = _mm256_set1_ps(max_l);
            alignas(32) float exps[OUT_PADDED];
            for (int q = 0; q < OUT_PADDED; q += 8) {
                _mm256_store_ps(exps + q, fast_exp256_neg(_mm256_sub_ps(_mm256_load_ps(logits + q), vmax)));
            }
            float sum_e = 0.0f;
            for (int c = 0; c < OUT_CLASSES; ++c) {
                if (mask[c]) { out.p[c] = exps[c]; sum_e += exps[c]; }
                else out.p[c] = 0.0f;
            }
#elif defined(BGBOT_DCFN_NEON)
            const float32x4_t vmax = vdupq_n_f32(max_l);
            alignas(16) float exps[OUT_PADDED];
            for (int q = 0; q < OUT_PADDED; q += 4) {
                vst1q_f32(exps + q, fast_exp128_neg(vsubq_f32(vld1q_f32(logits + q), vmax)));
            }
            float sum_e = 0.0f;
            for (int c = 0; c < OUT_CLASSES; ++c) {
                if (mask[c]) { out.p[c] = exps[c]; sum_e += exps[c]; }
                else out.p[c] = 0.0f;
            }
#else
            float sum_e = 0.0f;
            for (int c = 0; c < OUT_CLASSES; ++c) {
                if (mask[c]) {
                    const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                    out.p[c] = e;
                    sum_e += e;
                } else out.p[c] = 0.0f;
            }
#endif
            if (sum_e > 0.0f) {
                const float inv = 1.0f / sum_e;
                for (int c = 0; c < OUT_CLASSES; ++c) out.p[c] *= inv;
            } else {
                out.p[1] = 0.5f;
                out.p[5] = 0.5f;
            }
            *out_outcomes = out;
        }
        return raw_val;
    }
};

} // namespace dcfn_v6
} // namespace bgbot
