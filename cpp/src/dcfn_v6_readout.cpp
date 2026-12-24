// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Equities and outcome probabilities from a board summary and a cube state.
#include "bgbot/dcfn_v6_routed.h"
#include "bgbot/direct_cubeful_rules.h"
#include "dcfn_v6_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bgbot::dcfn_v6 {

void UnifiedDcfnV6::ensure_spec_ctx(CompiledCtxV6& cctx, int spec_id, bool need_out78) const {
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

std::array<float, 5> UnifiedDcfnV6::readout_cubeless5_from_summary(const BoardSummaryV6& sum) const {
    if (!has_cubeless6) return {0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
    // The settlement head still reads the first six columns, for races too.
    const bool race = sum.spec_id >= n_cont_specs && sum.spec_id < n_specs;
    const float* logits = sum.head_buf + G2 + E + (race && has_race_chances ? CL_CLASSES : 0);
    const bool m6[CL_CLASSES] = {
        true, sum.limits.max_win >= 1.5f, sum.limits.max_win >= 2.5f && !sum.limits.no_backgammon_win,
        true, sum.limits.max_loss >= 1.5f, sum.limits.max_loss >= 2.5f && !sum.limits.no_backgammon_loss,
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
    return {w, gw, bw, gl, bl};
}

float UnifiedDcfnV6::eval_summary_for_ctx(
    const BoardSummaryV6& sum, CompiledCtxV6& cctx, const CubeInfo& ci,
    CubefulOutcomes* out_outcomes) const {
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
                    const auto m = dcfn_detail::outcome_structural_mask78(ltmp, ci);
                    uint8_t* dst_m = cctx.mask78_cache[(lw - 1) * 3 + (ll - 1)];
                    for (int c = 0; c < OUT_CLASSES; ++c) dst_m[c] = m[c] ? 1u : 0u;
                }
            }
            cctx.has_mask_cache = true;
        }
        const int lw_i = std::clamp(static_cast<int>(sum.limits.max_win), 1, sum.limits.no_backgammon_win ? 2 : 3);
        const int ll_i = std::clamp(static_cast<int>(sum.limits.max_loss), 1, sum.limits.no_backgammon_loss ? 2 : 3);
        const uint8_t* mask = cctx.mask78_cache[(lw_i - 1) * 3 + (ll_i - 1)];
        float max_l = -1e30f;
        for (int c = 0; c < OUT_CLASSES; ++c) {
            if (mask[c] && logits[c] > max_l) max_l = logits[c];
        }
        CubefulOutcomes out{};
        out.start_cube = std::max(1, ci.cube_value);
        out.start_owner = dcfn_detail::owner_to_code(ci.owner);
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

} // namespace bgbot::dcfn_v6
