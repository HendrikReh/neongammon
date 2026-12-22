// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// The first layer: from scratch, or as a difference from another board.
#include "bgbot/dcfn_v6_routed.h"
#include "dcfn_v6_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bgbot::dcfn_v6 {

static void add_fp16_row(float* __restrict dst, const uint16_t* __restrict src, int M) {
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

static void sub_fp16_row(float* __restrict dst, const uint16_t* __restrict src, int M) {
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

int SharedStemFp16::collect_active_emb_ids(const Board& post_b, int emb_ids[28], int out_bo4[4]) const {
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

void SharedStemFp16::compute_preact(
    const Board& post_b, const float* __restrict glob, float* __restrict p0_out, int out_bo4[4]) const {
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

void SharedStemFp16::compute_h0_direct(
    const Board& post_b, const float* __restrict glob, float* __restrict h0_out) const {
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

void SharedStemFp16::apply_emb_delta_only(
    const Board& par_post_b, const int par_bo4[4], const Board& child_post_b,
    float* __restrict z_work) const {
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

void SharedStemFp16::apply_full_delta_to_h0(
    const Board& par_post_b, const int par_bo4[4], const float* __restrict par_glob,
    const Board& child_post_b, const float* __restrict child_glob, const float* __restrict p0_base,
    float* __restrict out_h0) const {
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

} // namespace bgbot::dcfn_v6
