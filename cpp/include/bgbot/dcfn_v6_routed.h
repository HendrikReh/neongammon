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
//
// The method bodies are in cpp/src/dcfn_v6_*.cpp: load, routing (board to
// specialist), stem (first layer), forward (INT8 trunk) and readout.
#pragma once

#include "cubeful_outcomes.h"
#include "dcfn_v6_features.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>

namespace bgbot {

struct DcfnV6Header {
    uint32_t magic = 0x4E464344u; // "DCFN"
    uint32_t version = 6;
    uint32_t flags = 11;          // bit0: has_outcomes78, bit1: has_cubeless6, bit2: fp16_trunks, bit3: int8_vnni_trunks,
                                  // bit4: ctx_res2, bit5: deep_bg, bit6: deep_cube, bit7: race_chances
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
static constexpr int MAX_HEAD_OUT   = 144; // [p_u(G), p_v(G), e_base(E), z_cl6(6), z_race6(6), pad(4)] <= 144
static constexpr int MAX_RH         = 64;
static constexpr int CHUNK_V6       = 24;  // 4 full MR=6 tiles

const char* simd_backend_name();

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

    void pack_from_i8_km(int k_in, int m_out, const int8_t* w_km_i8, const float* sw_m, const float* b_m);

    void pack_from_fp16_km(int k_in, int m_out, const uint16_t* w_km_f16, const float* b_m_f32);
};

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

    int collect_active_emb_ids(const Board& post_b, int emb_ids[28], int out_bo4[4] = nullptr) const;

    void compute_preact(
        const Board& post_b, const float* __restrict glob, float* __restrict p0_out,
        int out_bo4[4] = nullptr) const;

    void compute_h0_direct(const Board& post_b, const float* __restrict glob, float* __restrict h0_out) const;

    void apply_emb_delta_only(
        const Board& par_post_b, const int par_bo4[4], const Board& child_post_b,
        float* __restrict z_work) const;

    void apply_full_delta_to_h0(
        const Board& par_post_b, const int par_bo4[4], const float* __restrict par_glob,
        const Board& child_post_b, const float* __restrict child_glob, const float* __restrict p0_base,
        float* __restrict out_h0) const;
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
    bool has_race_chances = false; // race specialists report chances from columns 6..11 of the last 16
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

    int cont_stem_for_spec(int spec_id) const;

    int race_stem_for_spec(int spec_id) const;

    const SharedStemFp16& cont_stem_for(int spec_id) const {
        return cont_stems[static_cast<size_t>(cont_stem_for_spec(spec_id))];
    }

    const SharedStemFp16& race_stem_for(int spec_id) const {
        return race_stems[static_cast<size_t>(race_stem_for_spec(spec_id))];
    }

    void load_from_stream(std::istream& in, const DcfnV6Header& h);

    int classify_board_v6(
        const Board& roller_b, const Board& post_b, bool& out_contact_free, float* __restrict out112,
        ridge_detail::OutcomeLimits* out_lim = nullptr, const Board* mover_base = nullptr,
        const float* saved_aux80 = nullptr, int base_front = 0, int* out_front = nullptr,
        int pinned_cont_regime20 = -1, int* out_raw_regime20 = nullptr) const;

    void ensure_spec_ctx(CompiledCtxV6& cctx, int spec_id, bool need_out78) const;

    template <bool UseVnni>
    void forward_specialist_impl(
        int spec_id, const float* __restrict h0_rows, int n_rows, float* __restrict out_head_rows,
        int out_stride, bool need_cl6 = true) const;

    void forward_specialist_h0_to_head(
        int spec_id, const float* __restrict h0_rows, int n_rows, float* __restrict out_head_rows,
        int out_stride, bool need_cl6 = true) const;

    // Route a board and compute its summary header and first layer. The
    // trunk (forward_specialist_h0_to_head) still has to run on `h0`.
    void encode_board_stem(
        const Board& roller_b, const Board& post_b, BoardSummaryV6& sum, float* __restrict h0,
        bool use_deep_cube = false) const;

    void encode_single_board_summary(
        const Board& roller_b, const Board& post_b, BoardSummaryV6& sum, bool use_deep_cube = false) const;

    std::array<float, 5> readout_cubeless5_from_summary(const BoardSummaryV6& sum) const;

    float eval_summary_for_ctx(
        const BoardSummaryV6& sum, CompiledCtxV6& cctx, const CubeInfo& ci,
        CubefulOutcomes* out_outcomes = nullptr) const;
};

} // namespace dcfn_v6
} // namespace bgbot
