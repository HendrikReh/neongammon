// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Minimal feature, math, and SIMD helpers required by DCFN v6.3 (Stage 13).
// Extracted from upstream cube_vig_ridge.h, hybrid_nnue.h, dcfn_v4_unified.h,
// and dcfn_v5_funnel.h without pulling in superseded Stage 12 / v4 / v5 nets.
#pragma once

#include "board.h"
#include "cube.h"
#include "encoding.h"
#include "neural_net.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#if !defined(BGBOT_DCFN_FORCE_SCALAR)
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define BGBOT_DCFN_AVX2 1
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define BGBOT_DCFN_NEON 1
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define BGBOT_DCFN_NEON_I8MM 1
#endif
#endif
#endif

namespace bgbot {

// ---------------------------------------------------------------------------
// Structural outcome bounds & next-roll terminal detection (from ridge_detail)
// ---------------------------------------------------------------------------
namespace ridge_detail {

struct OutcomeLimits {
    float max_win = 3.0f;
    float max_loss = 3.0f;
    int player_off = 0;
    int opponent_off = 0;
};

inline OutcomeLimits outcome_limits(const Board& board, bool race) {
    const int off = player_borne_off(board);
    const int opp_off = opponent_borne_off(board);
    const bool opp_in_home = std::any_of(board.begin() + 1, board.begin() + 7, [](int n) { return n < 0; });
    const bool player_in_home = std::any_of(board.begin() + 19, board.begin() + 25, [](int n) { return n > 0; });
    return {
        opp_off ? 1.f : (race && !opp_in_home ? 2.f : 3.f),
        off ? 1.f : (race && !player_in_home ? 2.f : 3.f),
        off,
        opp_off
    };
}

struct EquityBounds {
    float low = -3.0f;
    float high = 3.0f;
    float apply(float value) const { return std::clamp(value, low, high); }
};

// A 2-1 can remove at most two checkers and three pips. Of those positions,
// one on each of points 1 and 2 can legally play 2/1 1/off and leave a man.
// A lone checker on 2 or 3 must also have a clear path home with double ones.
inline int certain_next_award(const Board& board, int off) {
    if (off < 13 || board[25]) return 0;
    if (off == 13 && board[1] != 2) return 0;
    if (off == 14 && board[1] != 1
        && !(board[2] == 1 && board[1] >= -1)
        && !(board[3] == 1 && board[2] >= -1 && board[1] >= -1)) return 0;
    if (off != 13 && off != 14) return 0;
    if (opponent_borne_off(board) > 0) return 1;
    const bool in_home = std::any_of(board.begin() + 1, board.begin() + 7, [](int n) { return n < 0; });
    return (board[0] || in_home) ? 3 : 2;
}

} // namespace ridge_detail

// ---------------------------------------------------------------------------
// Fast contact regime / game-plan / race globals (from hnfl_detail)
// ---------------------------------------------------------------------------
namespace hnfl_detail {

inline int popcnt32(uint32_t x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt(x));
#else
    return __builtin_popcount(x);
#endif
}

inline uint32_t reverse24(uint32_t m) {
    m = ((m & 0x55555555u) << 1) | ((m >> 1) & 0x55555555u);
    m = ((m & 0x33333333u) << 2) | ((m >> 2) & 0x33333333u);
    m = ((m & 0x0F0F0F0Fu) << 4) | ((m >> 4) & 0x0F0F0F0Fu);
    m = ((m & 0x00FF00FFu) << 8) | ((m >> 8) & 0x00FF00FFu);
    m = (m << 16) | (m >> 16);
    return m >> 8;
}

inline void compute_race6_globals(const Board& b, int& p_on_out, int& o_on_out,
                                  float* __restrict g)
{
    const int p_bar = b[25], o_bar = b[0];
    int p_on = p_bar, o_on = o_bar;
    int p_pips = p_bar * 25, o_pips = o_bar * 25;
    int p_pips2 = p_bar * 625, o_pips2 = o_bar * 625;
    for (int p = 1; p <= 24; ++p) {
        const int v = b[p];
        if (v > 0) {
            p_on += v; p_pips += v * p; p_pips2 += v * p * p;
        } else if (v < 0) {
            const int av = -v, op = 25 - p;
            o_on += av; o_pips += av * op; o_pips2 += av * op * op;
        }
    }
    p_on_out = p_on;
    o_on_out = o_on;
    const float p_mom2 = (p_on > 0)
        ? (static_cast<float>(p_pips2) - static_cast<float>(p_pips * p_pips) / static_cast<float>(p_on))
        : 0.0f;
    const float o_mom2 = (o_on > 0)
        ? (static_cast<float>(o_pips2) - static_cast<float>(o_pips * o_pips) / static_cast<float>(o_on))
        : 0.0f;
    g[0] = static_cast<float>(p_pips) * (1.0f / 200.0f);
    g[1] = static_cast<float>(o_pips) * (1.0f / 200.0f);
    g[2] = static_cast<float>(o_pips - p_pips) * (1.0f / 100.0f);
    g[3] = static_cast<float>(o_pips - p_pips) / static_cast<float>(p_pips + o_pips + 10);
    g[4] = p_mom2 * (1.0f / 400.0f);
    g[5] = o_mom2 * (1.0f / 400.0f);
}

inline GamePlan classify_contact_game_plan_fast(
    const Board& board, int p_on, int o_on,
    int player_pips, int opponent_pips,
    uint32_t p_made, uint32_t o_made)
{
    int n_opp_back = board[0];
    for (int i = 1; i <= 6; ++i) {
        if (board[i] < 0) n_opp_back -= board[i];
    }
    if (n_opp_back == 0) {
        if (player_pips < opponent_pips) return GamePlan::RACING;
        int n_player_back = board[25];
        for (int i = 19; i <= 24; ++i) {
            if (board[i] > 0) n_player_back += board[i];
        }
        if (n_player_back > 1) return GamePlan::ANCHORING;
        const int n_player_borne = 15 - p_on;
        const int n_opp_borne = 15 - o_on;
        if (n_opp_borne > n_player_borne) {
            int n_opp_offside = board[0];
            for (int i = 1; i <= 13; ++i) {
                if (board[i] < 0) { n_opp_offside = 1; break; }
            }
            if (n_opp_offside == 0) return GamePlan::ATTACKING;
        }
        return GamePlan::RACING;
    }

    if (player_pips < opponent_pips) {
        int n_home = 0, n_out = 0;
        for (int i = 1; i <= 6; ++i)  if (board[i] > 0) n_home += board[i];
        for (int i = 7; i <= 12; ++i) if (board[i] > 0) n_out  += board[i];
        const int n_zone = n_home + n_out;
        const int n_rest = p_on - n_zone;
        if (n_rest == 0 && n_out < 4) return GamePlan::RACING;
        if (n_zone >= 8) {
            if (popcnt32(o_made & 0x3Fu) >= 2) return GamePlan::RACING;
            if (board[0] > 0) return GamePlan::ATTACKING;
            int opp_blot_pnt = -1;
            for (int i = 1; i <= 6; ++i) {
                if (board[i] == -1) { opp_blot_pnt = i; break; }
            }
            if (opp_blot_pnt >= 0) {
                for (int i = opp_blot_pnt + 1; i <= 6; ++i) {
                    if (board[i] > 0) return GamePlan::ATTACKING;
                }
                return GamePlan::RACING;
            }
            int n_player_back = board[25];
            for (int i = 19; i <= 24; ++i) {
                if (board[i] > 0) n_player_back += board[i];
            }
            if (n_player_back < 2) {
                int opp_max = board[0] > 0 ? 0 : -1;
                for (int i = 1; i <= 5; ++i) {
                    if (board[i] < 0) opp_max = i;
                }
                if (opp_max != -1) {
                    const uint32_t m = (p_made >> opp_max) & ((1u << (11 - opp_max)) - 1u);
                    if ((m & (m >> 1) & (m >> 2)) != 0) return GamePlan::PRIMING;
                }
                return GamePlan::RACING;
            }
            return GamePlan::ATTACKING;
        }
        return GamePlan::RACING;
    }

    const int n_player_borne = 15 - p_on;
    const int n_opp_borne = 15 - o_on;
    if (n_player_borne > n_opp_borne) {
        int n_player_offside = board[25];
        for (int i = 13; i <= 24 && n_player_offside == 0; ++i) {
            if (board[i] > 0) n_player_offside = 1;
        }
        if (n_player_offside == 0) return GamePlan::RACING;
    }

    const int n_home_anchors = popcnt32(p_made & 0x3Fu);
    const bool has_deep_point = (p_made & 0x7u) != 0;
    const bool has_gap = (board[4] <= 0 || board[5] <= 0 || board[6] <= 0);
    if (n_home_anchors < 4 && has_deep_point && has_gap) {
        const double pip_diff_ratio = (player_pips + opponent_pips > 0)
            ? 2.0 * (player_pips - opponent_pips) / (player_pips + opponent_pips) : 0.0;
        if (pip_diff_ratio <= 0.1) return GamePlan::ATTACKING;
        int n_player_back = board[25];
        for (int i = 19; i <= 24; ++i) if (board[i] > 0) n_player_back += board[i];
        return (n_player_back < 2) ? GamePlan::RACING : GamePlan::ANCHORING;
    }

    if ((o_made & 0x38u) != 0) {
        int n_player_back = board[25];
        for (int i = 19; i <= 24; ++i) if (board[i] > 0) n_player_back += board[i];
        if (n_player_back >= 2) return GamePlan::ANCHORING;
        int n_opp_blots = board[0] > 0 ? 1 : 0;
        for (int i = 1; i <= 12 && n_opp_blots == 0; ++i) if (board[i] == -1) n_opp_blots = 1;
        const double pip_diff_ratio = (player_pips + opponent_pips > 0)
            ? 2.0 * (player_pips - opponent_pips) / (player_pips + opponent_pips) : 0.0;
        return (n_opp_blots > 0 && pip_diff_ratio <= 0.1) ? GamePlan::ATTACKING : GamePlan::RACING;
    }

    int n_primers = 0, n_primers_bar = 0;
    for (int i = 4; i <= 12; ++i) {
        if (board[i] >= 1) {
            ++n_primers;
            if (i >= 5 && i <= 8) ++n_primers_bar;
        }
    }
    if (n_primers >= 4 || n_primers_bar >= 3) return GamePlan::PRIMING;

    int n_opp_blots = board[0] > 0 ? 1 : 0;
    for (int i = 1; i <= 12 && n_opp_blots == 0; ++i) if (board[i] == -1) n_opp_blots = 1;
    const double pip_diff_ratio = (player_pips + opponent_pips > 0)
        ? 2.0 * (player_pips - opponent_pips) / (player_pips + opponent_pips) : 0.0;
    if (n_opp_blots > 0 && pip_diff_ratio <= 0.1) return GamePlan::ATTACKING;

    int n_player_back = board[25];
    for (int i = 19; i <= 24; ++i) if (board[i] > 0) n_player_back += board[i];
    return (n_player_back >= 2) ? GamePlan::ANCHORING : GamePlan::PRIMING;
}

inline int classify_contact_regime20_from_masks(
    const Board& b, int p_on, int o_on, int p_pips, int o_pips,
    uint32_t p_made, uint32_t o_made)
{
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && snake_category(b))
        return 18;
    if (((15 - o_on) >= CONTAINMENT_E_OFF_MIN || (15 - p_on) >= CONTAINMENT_E_OFF_MIN) &&
        containment_category(b))
        return 17;

    const int p_opp_anc = popcnt32(p_made >> 18);
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);
    if ((p_opp_anc >= 2 && p_pips > o_pips) || (o_opp_anc >= 2 && o_pips > p_pips)) {
        if (massive_category(b)) return 19;
        const auto cat = backgame_category(b);
        if (cat != BackgameCategory::NONE) return 13 + static_cast<int>(cat);
        if (backgame_phase(b) == BackgamePhase::EARLY_CONTAINMENT) return 16;
    }

    const auto pgp = classify_contact_game_plan_fast(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
    const auto ogp = classify_contact_game_plan_fast(
        flip(b), o_on, p_on, o_pips, p_pips, reverse24(o_made), reverse24(p_made));
    const int p16 = std::clamp(game_plan_pair_index(pgp, ogp), 0, 15);
    static constexpr int k_pair_to_head13[16] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 10,
        11, 12, 10, 10
    };
    return k_pair_to_head13[p16];
}

inline int classify_contact_regime20(const Board& b) {
    int p_on = b[25], o_on = b[0];
    int p_pips = p_on * 25, o_pips = o_on * 25;
    uint32_t p_made = 0, o_made = 0;
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) {
            p_on += v;
            p_pips += v * (i + 1);
            if (v >= 2) p_made |= (1u << i);
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            o_pips += av * (24 - i);
            if (av >= 2) o_made |= (1u << i);
        }
    }
    return classify_contact_regime20_from_masks(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
}

} // namespace hnfl_detail

// ---------------------------------------------------------------------------
// Core DCFN buffer, encoder, and math primitives (shared across v6.3)
// ---------------------------------------------------------------------------
namespace dcfn_v6 {

static constexpr int PW          = 16;
static constexpr int OUT_CLASSES = 78;
static constexpr int OUT_PADDED  = 80;
static constexpr int CL_CLASSES  = 6;
static constexpr int CL_PADDED   = 8;
static constexpr int IN_CTX_DIM  = 23;

template <typename T>
struct AlignedPodBuf {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedPodBuf() = default;
    ~AlignedPodBuf() { reset(); }
    AlignedPodBuf(const AlignedPodBuf&) = delete;
    AlignedPodBuf& operator=(const AlignedPodBuf&) = delete;
    AlignedPodBuf(AlignedPodBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    AlignedPodBuf& operator=(AlignedPodBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void allocate(size_t n) {
        reset();
        if (n == 0) return;
        const size_t bytes = ((n * sizeof(T) + 63u) / 64u) * 64u;
#if defined(_MSC_VER)
        ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
#else
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0) p = nullptr;
        ptr = static_cast<T*>(p);
#endif
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, bytes);
        count = n;
    }

    void reset() {
        if (ptr) {
#if defined(_MSC_VER)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            count = 0;
        }
    }
};

using AlignedBuf    = AlignedPodBuf<float>;
using AlignedBufU16 = AlignedPodBuf<uint16_t>;
using AlignedBufI8  = AlignedPodBuf<int8_t>;
using AlignedBufI32 = AlignedPodBuf<int32_t>;

inline int ctz32(uint32_t mask) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(mask);
#endif
}

inline uint32_t board_diff_mask24(const Board& b, const Board& base) {
#if defined(BGBOT_DCFN_AVX2)
    const __m256i bn0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 1));
    const __m256i bo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 1));
    const __m256i bn1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 9));
    const __m256i bo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 9));
    const __m256i bn2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 17));
    const __m256i bo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 17));
    const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn0, bo0)))) ^ 0xFFu;
    const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn1, bo1)))) ^ 0xFFu;
    const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn2, bo2)))) ^ 0xFFu;
    return m0 | (m1 << 8) | (m2 << 16);
#elif defined(BGBOT_DCFN_NEON)
    static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
    const uint32x4_t bits = vld1q_u32(kBits);
    uint32_t mask = 0;
    for (int i = 0; i < 24; i += 4) {
        const uint32x4_t neq = vmvnq_u32(vceqq_s32(
            vld1q_s32(b.data() + 1 + i),
            vld1q_s32(base.data() + 1 + i)));
        mask |= vaddvq_u32(vandq_u32(neq, bits)) << i;
    }
    return mask;
#else
    uint32_t mask = 0;
    for (int i = 0; i < 24; ++i) {
        if (b[i + 1] != base[i + 1]) mask |= (1u << i);
    }
    return mask;
#endif
}

inline void compute_race_extra8_v4(const Board& post_b, float* __restrict out8) {
    int p_on = post_b[25], o_on = post_b[0];
    int p_max_pt = (p_on > 0) ? 25 : 0;
    int o_max_pt = (o_on > 0) ? 25 : 0;
    int p_out_home = p_on, o_out_home = o_on;
    for (int i = 1; i <= 24; ++i) {
        const int v = post_b[i];
        if (v > 0) {
            p_on += v;
            p_max_pt = i;
            if (i > 6) p_out_home += v;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            const int op = 25 - i;
            if (op > o_max_pt) o_max_pt = op;
            if (op > 6) o_out_home += av;
        }
    }
    const int p_min_rolls = (p_on + 1) / 2;
    const int o_min_rolls = (o_on + 1) / 2;
    out8[0] = static_cast<float>(15 - p_on) * (1.0f / 15.0f);
    out8[1] = static_cast<float>(15 - o_on) * (1.0f / 15.0f);
    out8[2] = static_cast<float>(o_min_rolls - p_min_rolls) * 0.25f;
    out8[3] = (p_on & 1) ? 0.5f : -0.5f;
    out8[4] = (o_on & 1) ? 0.5f : -0.5f;
    out8[5] = static_cast<float>(p_max_pt) * (1.0f / 12.0f);
    out8[6] = static_cast<float>(o_max_pt) * (1.0f / 12.0f);
    out8[7] = static_cast<float>(o_out_home - p_out_home) * (1.0f / 15.0f);
}

template <typename PsiFn>
inline void encode_ctx23(const CubeInfo& roller_ci, bool ica, PsiFn&& psi_fn, float* __restrict out23) {
    bool is_dead = false;
    const auto psi = psi_fn(roller_ci, &is_dead);
    const float eff_ica = (ica && can_double(roller_ci)) ? 1.0f : 0.0f;
    out23[0] = psi[0]; // centered_live
    out23[1] = psi[1]; // mine_live
    out23[2] = psi[2]; // theirs_live
    out23[3] = eff_ica;
    for (int i = 3; i < 20; ++i) {
        out23[1 + i] = psi[i];
    }
    out23[21] = is_dead ? 1.0f : 0.0f;
    float craw_flag = 0.0f;
    if (!roller_ci.is_money() && (roller_ci.match.away1 == 1 || roller_ci.match.away2 == 1)) {
        craw_flag = roller_ci.match.is_crawford ? 1.0f : -1.0f;
    }
    out23[22] = craw_flag;
}

#if defined(BGBOT_DCFN_AVX2)
// Fast Cody-Waite degree-5 AVX2 exp(x) for x in [-40, 0] (< 2e-7 relative error).
static inline __m256 fast_exp256_neg(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-40.0f);
    const __m256 hi = _mm256_setzero_ps();
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 half  = _mm256_set1_ps(0.5f);
    __m256 fx = _mm256_fmadd_ps(x, log2e, half);
    fx = _mm256_floor_ps(fx);

    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);

    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, half);
    y = _mm256_fmadd_ps(y, z, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));

    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}
#elif defined(BGBOT_DCFN_NEON)
// Fast Cody-Waite degree-5 ARM64 NEON exp(x) for x in [-40, 0] (< 2e-7 relative error).
static inline float32x4_t fast_exp128_neg(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-40.0f);
    const float32x4_t hi = vdupq_n_f32(0.0f);
    x = vminq_f32(vmaxq_f32(x, lo), hi);

    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t half  = vdupq_n_f32(0.5f);
    const float32x4_t fx = vrndmq_f32(vfmaq_f32(half, x, log2e));

    const float32x4_t c1 = vdupq_n_f32(0.693359375f);
    const float32x4_t c2 = vdupq_n_f32(-2.12194440e-4f);
    x = vfmsq_f32(x, fx, c1);
    x = vfmsq_f32(x, fx, c2);

    const float32x4_t z = vmulq_f32(x, x);
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, x);
    y = vfmaq_f32(half, y, x);
    y = vfmaq_f32(vaddq_f32(x, vdupq_n_f32(1.0f)), y, z);

    int32x4_t emm0 = vcvtq_s32_f32(fx);
    emm0 = vshlq_n_s32(vaddq_s32(emm0, vdupq_n_s32(0x7f)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(emm0));
}
#endif

static inline void apply_reglu_pair(const float* __restrict z2, int half_dim, float* __restrict out_h) {
#if defined(BGBOT_DCFN_AVX2)
    const __m256 zero = _mm256_setzero_ps();
    int j = 0;
    for (; j + 16 <= half_dim; j += 16) {
        const __m256 u0 = _mm256_max_ps(_mm256_loadu_ps(z2 + j),     zero);
        const __m256 u1 = _mm256_max_ps(_mm256_loadu_ps(z2 + j + 8), zero);
        const __m256 v0 = _mm256_loadu_ps(z2 + half_dim + j);
        const __m256 v1 = _mm256_loadu_ps(z2 + half_dim + j + 8);
        _mm256_storeu_ps(out_h + j,     _mm256_mul_ps(u0, v0));
        _mm256_storeu_ps(out_h + j + 8, _mm256_mul_ps(u1, v1));
    }
    for (; j < half_dim; ++j) out_h[j] = std::max(0.0f, z2[j]) * z2[half_dim + j];
#elif defined(BGBOT_DCFN_NEON)
    const float32x4_t zero = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 16 <= half_dim; j += 16) {
        const float32x4_t u0 = vmaxq_f32(vld1q_f32(z2 + j +  0), zero);
        const float32x4_t u1 = vmaxq_f32(vld1q_f32(z2 + j +  4), zero);
        const float32x4_t u2 = vmaxq_f32(vld1q_f32(z2 + j +  8), zero);
        const float32x4_t u3 = vmaxq_f32(vld1q_f32(z2 + j + 12), zero);
        vst1q_f32(out_h + j +  0, vmulq_f32(u0, vld1q_f32(z2 + half_dim + j +  0)));
        vst1q_f32(out_h + j +  4, vmulq_f32(u1, vld1q_f32(z2 + half_dim + j +  4)));
        vst1q_f32(out_h + j +  8, vmulq_f32(u2, vld1q_f32(z2 + half_dim + j +  8)));
        vst1q_f32(out_h + j + 12, vmulq_f32(u3, vld1q_f32(z2 + half_dim + j + 12)));
    }
    for (; j + 4 <= half_dim; j += 4) {
        const float32x4_t u0 = vmaxq_f32(vld1q_f32(z2 + j), zero);
        vst1q_f32(out_h + j, vmulq_f32(u0, vld1q_f32(z2 + half_dim + j)));
    }
    for (; j < half_dim; ++j) out_h[j] = std::max(0.0f, z2[j]) * z2[half_dim + j];
#else
    for (int j = 0; j < half_dim; ++j) out_h[j] = std::max(0.0f, z2[j]) * z2[half_dim + j];
#endif
}

static inline void matvec_add_rowmajor_t(const float* __restrict x, int K, int M,
                                         const float* __restrict W_km,
                                         const float* __restrict b_init,
                                         float* __restrict y)
{
    if (b_init) std::memcpy(y, b_init, static_cast<size_t>(M) * sizeof(float));
    else std::memset(y, 0, static_cast<size_t>(M) * sizeof(float));
#if defined(BGBOT_DCFN_AVX2)
    for (int k = 0; k < K; ++k) {
        const float xv = x[k];
        if (xv == 0.0f) continue;
        const __m256 xvec = _mm256_set1_ps(xv);
        const float* w = W_km + static_cast<size_t>(k) * M;
        int m = 0;
        for (; m + 32 <= M; m += 32) {
            _mm256_storeu_ps(y + m +  0, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m +  0), _mm256_loadu_ps(y + m +  0)));
            _mm256_storeu_ps(y + m +  8, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m +  8), _mm256_loadu_ps(y + m +  8)));
            _mm256_storeu_ps(y + m + 16, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m + 16), _mm256_loadu_ps(y + m + 16)));
            _mm256_storeu_ps(y + m + 24, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m + 24), _mm256_loadu_ps(y + m + 24)));
        }
        for (; m + 8 <= M; m += 8) {
            _mm256_storeu_ps(y + m, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m), _mm256_loadu_ps(y + m)));
        }
        for (; m < M; ++m) y[m] += xv * w[m];
    }
#elif defined(BGBOT_DCFN_NEON)
    for (int k = 0; k < K; ++k) {
        const float xv = x[k];
        if (xv == 0.0f) continue;
        const float32x4_t xvec = vdupq_n_f32(xv);
        const float* w = W_km + static_cast<size_t>(k) * M;
        int m = 0;
        for (; m + 16 <= M; m += 16) {
            vst1q_f32(y + m +  0, vfmaq_f32(vld1q_f32(y + m +  0), xvec, vld1q_f32(w + m +  0)));
            vst1q_f32(y + m +  4, vfmaq_f32(vld1q_f32(y + m +  4), xvec, vld1q_f32(w + m +  4)));
            vst1q_f32(y + m +  8, vfmaq_f32(vld1q_f32(y + m +  8), xvec, vld1q_f32(w + m +  8)));
            vst1q_f32(y + m + 12, vfmaq_f32(vld1q_f32(y + m + 12), xvec, vld1q_f32(w + m + 12)));
        }
        for (; m + 4 <= M; m += 4) {
            vst1q_f32(y + m, vfmaq_f32(vld1q_f32(y + m), xvec, vld1q_f32(w + m)));
        }
        for (; m < M; ++m) y[m] += xv * w[m];
    }
#else
    for (int k = 0; k < K; ++k) {
        const float xv = x[k];
        if (xv == 0.0f) continue;
        const float* w = W_km + static_cast<size_t>(k) * M;
        for (int m = 0; m < M; ++m) y[m] += xv * w[m];
    }
#endif
}

} // namespace dcfn_v6
} // namespace bgbot
