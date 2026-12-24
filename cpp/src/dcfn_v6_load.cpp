// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Reading a .dcfn v6 file and packing its weights for the SIMD kernels.
#include "bgbot/dcfn_v6_routed.h"
#include "dcfn_v6_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <istream>
#include <stdexcept>
#include <vector>

namespace bgbot::dcfn_v6 {

const char* simd_backend_name() {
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

void PackedLinearInt8::pack_from_i8_km(
    int k_in, int m_out, const int8_t* w_km_i8, const float* sw_m, const float* b_m) {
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

void PackedLinearInt8::pack_from_fp16_km(
    int k_in, int m_out, const uint16_t* w_km_f16, const float* b_m_f32) {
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

void UnifiedDcfnV6::load_from_stream(std::istream& in, const DcfnV6Header& h) {
    hdr = h;
    use_vnni = has_avx_vnni_runtime();
    has_outcomes78    = (h.flags & 1u) != 0;
    has_cubeless6     = (h.flags & 2u) != 0;
    has_ctx_res2      = (h.flags & 16u) != 0;
    has_deep_bg_v63   = (h.flags & 32u) != 0;
    has_deep_cube_v63 = has_deep_bg_v63 && ((h.flags & 64u) != 0);
    has_race_chances  = (h.flags & 128u) != 0;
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

} // namespace bgbot::dcfn_v6
