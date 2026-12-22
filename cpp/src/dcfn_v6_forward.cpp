// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// The INT8 specialist trunks, from first layer to board summary.
#include "bgbot/dcfn_v6_routed.h"
#include "dcfn_v6_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bgbot::dcfn_v6 {

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#endif
template <int MR, bool Accum, bool UseVnni>
static void run_1panel_int8(const PackedLinearInt8& L, int p,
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
static void matvec_int8_1row(const PackedLinearInt8& L,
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
static void run_linear_int8_batch(const PackedLinearInt8& L,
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
static SpecialistScratchV6& tls_scratch_v6() {
    static thread_local SpecialistScratchV6 sc;
    return sc;
}

template <bool UseVnni>
void UnifiedDcfnV6::forward_specialist_impl(
    int spec_id, const float* __restrict h0_rows, int n_rows, float* __restrict out_head_rows,
    int out_stride, bool need_cl6) const {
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

void UnifiedDcfnV6::forward_specialist_h0_to_head(
    int spec_id, const float* __restrict h0_rows, int n_rows, float* __restrict out_head_rows,
    int out_stride, bool need_cl6) const {
    if (use_vnni) {
        forward_specialist_impl<true>(spec_id, h0_rows, n_rows, out_head_rows, out_stride, need_cl6);
    } else {
        forward_specialist_impl<false>(spec_id, h0_rows, n_rows, out_head_rows, out_stride, need_cl6);
    }
}

void UnifiedDcfnV6::encode_board_stem(
    const Board& roller_b, const Board& post_b, BoardSummaryV6& sum, float* __restrict h0,
    bool use_deep_cube) const {
    float* glob = tls_scratch_v6().g112_1row;
    bool contact_free = false;
    sum.spec_id = static_cast<int16_t>(classify_board_v6(
        roller_b, post_b, contact_free, glob, &sum.limits));
    std::memcpy(sum.phase16, glob, PHASE_DIM * sizeof(float));
    if (contact_free) {
        race_stem_for(sum.spec_id).compute_h0_direct(post_b, glob, h0);
    } else if (use_deep_cube && has_deep_cube_v63 && sum.spec_id >= 29 && sum.spec_id < 35) {
        const int loc = sum.spec_id - 29;
        deep_cube_stems[static_cast<size_t>(loc)].compute_h0_direct(post_b, glob, h0);
        sum.spec_id = static_cast<int16_t>(n_specs + loc);
    } else {
        cont_stem_for(sum.spec_id).compute_h0_direct(post_b, glob, h0);
    }
}

void UnifiedDcfnV6::encode_single_board_summary(
    const Board& roller_b, const Board& post_b, BoardSummaryV6& sum, bool use_deep_cube) const {
    float* h0 = tls_scratch_v6().h0_1row;
    encode_board_stem(roller_b, post_b, sum, h0, use_deep_cube);
    forward_specialist_h0_to_head(sum.spec_id, h0, 1, sum.head_buf, head_out);
}

} // namespace bgbot::dcfn_v6
