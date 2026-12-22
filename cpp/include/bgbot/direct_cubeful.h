// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// DirectCubefulEngine (.dcfn v6 / v6.3 — Stage 13): Pure-neural direct cubeful
// backgammon engine with 78-way cubeful game & cube outcome analytics
// (CubefulOutcomes), 5-way read-only cubeless probability readout, and O(1)
// cross-roll post-move board deduplication + fused 21-roll leaf batching.
//
// Models scalar cubeful continuation equity V(board, psi(cube, score, rules))
// directly across all evaluation levels (1P-4P, 1T-3T, Rollout) with ZERO
// Janowski cl2cf formulas and ZERO BearoffDB lookup tables at runtime.
#pragma once

#include "bearoff.h"
#include "board.h"
#include "cube.h"
#include "dcfn_v6_features.h"
#include "dcfn_v6_routed.h"
#include "match_equity.h"
#include "moves.h"
#include "multipy.h"
#include "pubeval.h"
#include "rollout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

namespace bgbot {

// 14-way mutually exclusive & exhaustive cubeful game and cube outcome distribution
// measured relative to the evaluated position's current cube c_here (sum == 1.0f):
//   Wins (0..6):
//     0: win_pass_1x      (mover doubles c_here -> 2*c_here, opponent passes)
//     1: win_pass_mult    (cube turns >= 2*c_here, mover later wins by pass)
//     2: win_single_1x    (cube stays c_here, mover wins 1x single at bear-off, incl. Jacoby)
//     3: win_gammon_1x    (cube stays c_here, mover wins realized 2x gammon at bear-off)
//     4: win_bg_1x        (cube stays c_here, mover wins realized 3x backgammon at bear-off)
//     5: win_single_mult  (cube turns >= 2*c_here, mover wins single at bear-off)
//     6: win_gammon_mult  (cube turns >= 2*c_here, mover wins realized gammon/BG at bear-off)
//   Losses (7..13):
//     7: loss_pass_1x     (opponent doubles c_here -> 2*c_here, mover passes)
//     8: loss_pass_mult   (cube turns >= 2*c_here, opponent later wins by pass)
//     9: loss_single_1x   (cube stays c_here, opponent wins 1x single at bear-off, incl. Jacoby)
//    10: loss_gammon_1x   (cube stays c_here, opponent wins realized 2x gammon at bear-off)
//    11: loss_bg_1x       (cube stays c_here, opponent wins realized 3x backgammon at bear-off)
//    12: loss_single_mult (cube turns >= 2*c_here, opponent wins single at bear-off)
//    13: loss_gammon_mult (cube turns >= 2*c_here, opponent wins realized gammon/BG at bear-off)
// 78-way mutually exclusive & exhaustive cubeful game and cube-state outcome simplex
// covering settled cube tiers out to 32+ (1, 2, 4, 8, 16, 32+), final cube ownership
// (centered, player, opponent), settlement mode (pass vs bearoff), and realized
// game multiplier (single, gammon-only, backgammon) (sum(p) == 1.0f):
//
//   Tier k = 0 (settled at start_cube, 0 further accepted turns; final bearoff owner == start_owner):
//     0: win_pass_0        (player doubles start_cube -> 2*start_cube, opponent passes)
//     1: win_single_0      (bearoff single win at start_cube, incl. Jacoby)
//     2: win_gammon_0      (bearoff realized gammon-only win at start_cube)
//     3: win_bg_0          (bearoff realized backgammon win at start_cube)
//     4: loss_pass_0       (opponent doubles start_cube -> 2*start_cube, player passes)
//     5: loss_single_0     (bearoff single loss at start_cube, incl. Jacoby)
//     6: loss_gammon_0     (bearoff realized gammon-only loss at start_cube)
//     7: loss_bg_0         (bearoff realized backgammon loss at start_cube)
//
//   Escalated Tiers k in {1, 2, 3, 4, 5} (settled at start_cube * 2^k, base = 8 + (k - 1) * 14):
//     base +  0: win_pass[k]          (player owned 2^k*start_cube, redoubled to 2^(k+1), opp passed)
//     base +  1: win_single_pown[k]   (bearoff single win at 2^k*start_cube, player owns final cube)
//     base +  2: win_gammon_pown[k]   (bearoff realized gammon-only win, player owns final cube)
//     base +  3: win_bg_pown[k]       (bearoff realized backgammon win, player owns final cube)
//     base +  4: win_single_oown[k]   (bearoff single win at 2^k*start_cube, opponent owns final cube)
//     base +  5: win_gammon_oown[k]   (bearoff realized gammon-only win, opponent owns final cube)
//     base +  6: win_bg_oown[k]       (bearoff realized backgammon win, opponent owns final cube)
//     base +  7: loss_pass[k]         (opponent owned 2^k*start_cube, redoubled to 2^(k+1), player passed)
//     base +  8: loss_single_pown[k]  (bearoff single loss at 2^k*start_cube, player owns final cube)
//     base +  9: loss_gammon_pown[k]  (bearoff realized gammon-only loss, player owns final cube)
//     base + 10: loss_bg_pown[k]      (bearoff realized backgammon loss, player owns final cube)
//     base + 11: loss_single_oown[k]  (bearoff single loss at 2^k*start_cube, opponent owns final cube)
//     base + 12: loss_gammon_oown[k]  (bearoff realized gammon-only loss, opponent owns final cube)
//     base + 13: loss_bg_oown[k]      (bearoff realized backgammon loss, opponent owns final cube)
struct CubefulOutcomes {
    static constexpr int NUM_OUTCOMES = 78;
    std::array<float, NUM_OUTCOMES> p{};
    int32_t start_cube = 1;
    int8_t start_owner = 0; // 0 = centered, 1 = player, 2 = opponent

    static inline int base_cube_slot(int cv) {
        if (cv <= 1) return 0;
        if (cv <= 2) return 1;
        if (cv <= 4) return 2;
        if (cv <= 8) return 3;
        if (cv <= 16) return 4;
        return 5; // 32+
    }

    inline int abs_slot_for_tier(int k) const {
        return std::min(5, base_cube_slot(start_cube) + std::max(0, k));
    }

    float win() const {
        float s = p[0] + p[1] + p[2] + p[3];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 0; j < 7; ++j) s += p[b + j];
        }
        return s;
    }
    float loss() const {
        float s = p[4] + p[5] + p[6] + p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 7; j < 14; ++j) s += p[b + j];
        }
        return s;
    }
    float win_by_pass() const {
        float s = p[0];
        for (int k = 1; k <= 5; ++k) s += p[8 + (k - 1) * 14];
        return s;
    }
    float loss_by_pass() const {
        float s = p[4];
        for (int k = 1; k <= 5; ++k) s += p[8 + (k - 1) * 14 + 7];
        return s;
    }
    float win_at_bearoff() const { return win() - win_by_pass(); }
    float loss_at_bearoff() const { return loss() - loss_by_pass(); }

    float single_win() const {
        float s = p[1];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 1] + p[b + 4];
        }
        return s;
    }
    float gammon_only_win() const {
        float s = p[2];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 2] + p[b + 5];
        }
        return s;
    }
    float bg_win() const {
        float s = p[3];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 3] + p[b + 6];
        }
        return s;
    }
    float gammon_win() const { return gammon_only_win() + bg_win(); }

    float single_loss() const {
        float s = p[5];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 8] + p[b + 11];
        }
        return s;
    }
    float gammon_only_loss() const {
        float s = p[6];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 9] + p[b + 12];
        }
        return s;
    }
    float bg_loss() const {
        float s = p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 10] + p[b + 13];
        }
        return s;
    }
    float gammon_loss() const { return gammon_only_loss() + bg_loss(); }

    float settled_by_pass() const { return win_by_pass() + loss_by_pass(); }
    float cube_unturned() const { return p[1] + p[2] + p[3] + p[5] + p[6] + p[7]; }
    float cube_escalated() const {
        float s = 0.0f;
        for (int i = 8; i < NUM_OUTCOMES; ++i) s += p[i];
        return s;
    }

    // Relative tier probabilities [1x, 2x, 4x, 8x, 16x, >=32x] from start_cube
    std::array<float, 6> relative_tier_probs() const {
        std::array<float, 6> r{};
        for (int j = 0; j < 8; ++j) r[0] += p[j];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 0; j < 14; ++j) r[k] += p[b + j];
        }
        return r;
    }

    // Exact settled absolute cube distribution across {1, 2, 4, 8, 16, 32+} (sum == 1.0f)
    std::array<float, 6> cube_probs() const {
        std::array<float, 6> c{};
        const auto rt = relative_tier_probs();
        for (int k = 0; k <= 5; ++k) c[abs_slot_for_tier(k)] += rt[k];
        return c;
    }

    // Tail survival probabilities [P(C>=1), P(C>=2), P(C>=4), P(C>=8), P(C>=16), P(C>=32)]
    std::array<float, 6> cube_at_least_probs() const {
        const auto c = cube_probs();
        std::array<float, 6> ge{};
        float run = 0.0f;
        for (int a = 5; a >= 0; --a) {
            run += c[a];
            ge[a] = run;
        }
        return ge;
    }

    // Per-cube-level {1, 2, 4, 8, 16, 32+} win/loss/pass/bearoff/owner breakdowns!
    std::array<float, 6> win_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[0] + p[1] + p[2] + p[3];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            for (int j = 0; j < 7; ++j) c[a] += p[b + j];
        }
        return c;
    }
    std::array<float, 6> loss_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[4] + p[5] + p[6] + p[7];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            for (int j = 7; j < 14; ++j) c[a] += p[b + j];
        }
        return c;
    }
    std::array<float, 6> win_pass_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[0];
        for (int k = 1; k <= 5; ++k) c[abs_slot_for_tier(k)] += p[8 + (k - 1) * 14];
        return c;
    }
    std::array<float, 6> loss_pass_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[4];
        for (int k = 1; k <= 5; ++k) c[abs_slot_for_tier(k)] += p[8 + (k - 1) * 14 + 7];
        return c;
    }
    std::array<float, 6> win_single_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[1];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 1] + p[b + 4];
        }
        return c;
    }
    std::array<float, 6> win_gammon_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[2];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 2] + p[b + 5];
        }
        return c;
    }
    std::array<float, 6> win_bg_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[3];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 3] + p[b + 6];
        }
        return c;
    }
    std::array<float, 6> loss_single_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[5];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 8] + p[b + 11];
        }
        return c;
    }
    std::array<float, 6> loss_gammon_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[6];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 9] + p[b + 12];
        }
        return c;
    }
    std::array<float, 6> loss_bg_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[7];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 10] + p[b + 13];
        }
        return c;
    }

    // Final cube ownership across {1, 2, 4, 8, 16, 32+}
    std::array<float, 6> owner_centered_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 0) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        return c;
    }
    std::array<float, 6> owner_player_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 1) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 0] + p[b + 1] + p[b + 2] + p[b + 3] + p[b + 8] + p[b + 9] + p[b + 10];
        }
        return c;
    }
    std::array<float, 6> owner_opponent_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 2) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 7] + p[b + 4] + p[b + 5] + p[b + 6] + p[b + 11] + p[b + 12] + p[b + 13];
        }
        return c;
    }

    float final_owner_centered() const {
        float s = 0.0f;
        for (float v : owner_centered_by_cube()) s += v;
        return s;
    }
    float final_owner_player() const {
        float s = 0.0f;
        for (float v : owner_player_by_cube()) s += v;
        return s;
    }
    float final_owner_opponent() const {
        float s = 0.0f;
        for (float v : owner_opponent_by_cube()) s += v;
        return s;
    }

    float expected_final_cube() const {
        static constexpr float CUBE_VALS[6] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f};
        const auto c = cube_probs();
        float e = 0.0f;
        for (int a = 0; a < 6; ++a) e += CUBE_VALS[a] * c[a];
        return e;
    }
    float expected_cube_turns() const {
        const auto rt = relative_tier_probs();
        float e = 0.0f;
        for (int k = 1; k <= 5; ++k) e += static_cast<float>(k) * rt[k];
        return e;
    }

    // Backwards-compatible 14-way projection
    std::array<float, 14> to_probs14() const {
        std::array<float, 14> o14{};
        o14[0] = p[0];
        o14[2] = p[1];
        o14[3] = p[2];
        o14[4] = p[3];
        o14[7] = p[4];
        o14[9] = p[5];
        o14[10] = p[6];
        o14[11] = p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            o14[1]  += p[b + 0];
            o14[5]  += p[b + 1] + p[b + 4];
            o14[6]  += p[b + 2] + p[b + 3] + p[b + 5] + p[b + 6];
            o14[8]  += p[b + 7];
            o14[12] += p[b + 8] + p[b + 11];
            o14[13] += p[b + 9] + p[b + 10] + p[b + 12] + p[b + 13];
        }
        return o14;
    }
};

// Optional single-root capture. Values stay in tree units until the
// root's take/beaver choice is known.
struct DirectRollDetails {
    Board board[3][21]{};
    float value[3][21]{};
    std::array<float, 5> probs[3][21]{};
};

struct DirectCubeDecision {
    float equity_nd = 0.0f;
    float equity_dt = 0.0f;
    float equity_dp = 1.0f;
    float optimal_equity = 0.0f;
    bool should_double = false;
    bool should_take = true;
    bool is_beaver = false;
    CubefulOutcomes outcomes_nd{};
    CubefulOutcomes outcomes_dt{};
    CubefulOutcomes outcomes_optimal{};
    float equity_nd_se = 0.0f;
    float equity_dt_se = 0.0f;
    bool has_cubeless = false;
    std::array<float, 5> probs{};
    float cubeless_equity = 0.0f;
    float equity_double_gap_se = 0.0f;
};

struct DirectMoveEval {
    Board board{};
    float equity = 0.0f;
    float equity_diff = 0.0f;
    CubefulOutcomes outcomes{};
    int16_t eval_ply = 1; // 1..4 = ply depth, 0 = Rollout
    float std_error = 0.0f;
    bool has_cubeless = false;
    std::array<float, 5> probs{};
    float cubeless_equity = 0.0f;
};


namespace dcfn_detail {

struct Roll21 { int d1; int d2; int weight; };
static constexpr Roll21 ROLLS_21[21] = {
    {1,1,1},{2,1,2},{2,2,1},{3,1,2},{3,2,2},{3,3,1},
    {4,1,2},{4,2,2},{4,3,2},{4,4,1},{5,1,2},{5,2,2},
    {5,3,2},{5,4,2},{5,5,1},{6,1,2},{6,2,2},{6,3,2},
    {6,4,2},{6,5,2},{6,6,1}
};

static constexpr int PSI_DIM = 20;
static constexpr int OUT_CLASSES = 78;
static constexpr int OUT_PADDED = 80; // 10 AVX2 YMM registers
static constexpr int RACE_EXTRA_GEOM = 8;

static constexpr int CONT_PHI_DIM = 64;
static constexpr int RACE_PHI_DIM = 48;
static constexpr int CONT_KINKS = 24;
static constexpr int RACE_KINKS = 16;

static constexpr int CONT_OUT_FEAT = CONT_PHI_DIM + CONT_KINKS; // 88
static constexpr int RACE_OUT_FEAT = RACE_PHI_DIM + RACE_KINKS; // 64

static constexpr int CONT_EQ_OUT = CONT_PHI_DIM + 1 + CONT_KINKS * CONT_PHI_DIM + CONT_KINKS + CONT_KINKS; // 1649
static constexpr int RACE_EQ_OUT = RACE_PHI_DIM + 1 + RACE_KINKS * RACE_PHI_DIM + RACE_KINKS + RACE_KINKS; // 849

static constexpr int CONT_PROB_OUT = CONT_OUT_FEAT * OUT_CLASSES + OUT_CLASSES; // 88*78 + 78 = 6942
static constexpr int RACE_PROB_OUT = RACE_OUT_FEAT * OUT_CLASSES + OUT_CLASSES; // 64*78 + 78 = 5070

static constexpr int CONT_HEAD_OUT = CONT_EQ_OUT + CONT_PROB_OUT; // 8591
static constexpr int RACE_HEAD_OUT = RACE_EQ_OUT + RACE_PROB_OUT; // 5919

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline uint64_t context_key(uint64_t engine_id, const CubeInfo& ci) {
    uint64_t h = engine_id ^ 0x9E3779B97F4A7C15ULL;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<uint64_t>(ci.cube_value));
    mix(static_cast<uint64_t>(ci.owner));
    mix(static_cast<uint64_t>(ci.match.away1));
    mix(static_cast<uint64_t>(ci.match.away2));
    mix(static_cast<uint64_t>(ci.match.is_crawford ? 1 : 0));
    mix(static_cast<uint64_t>(ci.jacoby ? 1 : 0));
    mix(static_cast<uint64_t>(ci.beaver ? 1 : 0) | (static_cast<uint64_t>(ci.gammonless) << 1));
    mix(static_cast<uint64_t>(ci.max_cube_value));
    return h ? h : 1ULL;
}

// 20-D Universal Payoff-Algebra Context Vector covering all unlimited variations
// (Jacoby on/off, beaver on/off, finite max_cube_value) and all match scores/lengths.
inline std::array<float, PSI_DIM> universal_payoff_psi20(const CubeInfo& ci, bool* out_dead = nullptr) {
    const bool is_match = !ci.is_money();
    const int cv = std::max(1, ci.cube_value);
    const int cap = ci.max_cube_value;
    const bool struct_dead = cube_is_dead(ci);

    float gw0 = 0.f, bw0 = 0.f, gl0 = 0.f, bl0 = 0.f;
    float dWp1 = 0.f, dLp1 = 0.f, dWo1 = 0.f, dLo1 = 0.f;
    float dWp2 = 0.f, dLo2 = 0.f, rem_depth = 0.f;
    float bev_flag = 0.f, jac_jump = 0.f;
    float gw_turn = 1.f, gl_turn = 1.f;
    bool can_p = false, can_o = false, is_dead = false;

    if (!is_match) {
        const bool jac_act = ci.jacoby_active() && !struct_dead;
        can_p = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER);
        can_o = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT);
        is_dead = !can_p && !can_o;

        gw0 = jac_act ? 0.f : 1.f;
        bw0 = jac_act ? 0.f : 2.f;
        gl0 = jac_act ? 0.f : 1.f;
        bl0 = jac_act ? 0.f : 2.f;

        dWp1 = can_p ? 1.f : 0.f;
        dLp1 = can_p ? 1.f : 0.f;
        dWo1 = can_o ? 1.f : 0.f;
        dLo1 = can_o ? 1.f : 0.f;

        dWp2 = (can_o && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        dLo2 = (can_p && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        if (!is_dead && cap == 0) {
            rem_depth = 1.0f;
        } else if (!is_dead) {
            rem_depth = std::min(4.0f, std::log2(std::max(1.0f, static_cast<float>(cap) / static_cast<float>(cv)))) * 0.25f;
        }
        bev_flag = (ci.beaver && can_p && (cap == 0 || cv <= cap / 4)) ? 1.f : 0.f;
        jac_jump = jac_act ? 1.f : 0.f;
        gw_turn = 1.f;
        gl_turn = 1.f;
        if (ci.singles_only()) gw0 = bw0 = gl0 = bl0 = gw_turn = gl_turn = 0.f;
    } else {
        const int a1 = ci.match.away1;
        const int a2 = ci.match.away2;
        const bool craw = ci.match.is_crawford;
        auto phi = [&](int pts, bool win) -> float {
            return mwc2eq(get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw);
        };
        can_p = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER) && (a1 > cv) &&
                (cap == 0 || cv < cap);
        can_o = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT) && (a2 > cv) &&
                (cap == 0 || cv < cap);
        is_dead = !can_p && !can_o;

        gw0 = std::max(0.f, phi(2 * cv, true) - 1.f);
        bw0 = std::max(0.f, phi(3 * cv, true) - 1.f);
        gl0 = std::max(0.f, -1.f - phi(2 * cv, false));
        bl0 = std::max(0.f, -1.f - phi(3 * cv, false));

        dWp1 = can_p ? std::max(0.f, phi(2 * cv, true) - 1.f) : 0.f;
        dLp1 = can_p ? std::max(0.f, -1.f - phi(2 * cv, false)) : 0.f;
        dWo1 = can_o ? std::max(0.f, -1.f - phi(2 * cv, false)) : 0.f;
        dLo1 = can_o ? std::max(0.f, phi(2 * cv, true) - 1.f) : 0.f;
        dLo2 = (can_p && a2 > 2 * cv) ? std::max(0.f, -1.f - phi(4 * cv, false) - dLp1) : 0.f;
        dWp2 = (can_o && a1 > 2 * cv) ? std::max(0.f, phi(4 * cv, true) - 1.f - dLo1) : 0.f;

        const int max_need = std::max(can_p ? a1 : 0, can_o ? a2 : 0);
        rem_depth = is_dead ? 0.f
            : std::min(4.0f, std::ceil(std::log2(std::max(1.0f, static_cast<float>(max_need) / static_cast<float>(cv))))) * 0.25f;

        auto phi2 = [&](int pts, bool win) -> float {
            return mwc2eq(get_met_after(a1, a2, pts, win, craw), a1, a2, 2 * cv, craw);
        };
        gw_turn = (!is_dead && a1 > 2 * cv) ? std::max(0.f, phi2(4 * cv, true) - 1.f) : 0.f;
        gl_turn = (!is_dead && a2 > 2 * cv) ? std::max(0.f, -1.f - phi2(4 * cv, false)) : 0.f;
    }

    if (out_dead) *out_dead = is_dead;
    const float tau_p = can_p ? (dLp1 / std::max(1e-4f, dWp1 + dLp1)) : 0.5f;
    return {
        (ci.owner == CubeOwner::CENTERED && !is_dead) ? 1.f : 0.f,
        (ci.owner == CubeOwner::PLAYER   && !is_dead) ? 1.f : 0.f,
        (ci.owner == CubeOwner::OPPONENT && !is_dead) ? 1.f : 0.f,
        is_match ? 1.f : 0.f,
        gw0, bw0, gl0, bl0,
        dWp1, dLp1, dWo1, dLo1,
        dWp2, dLo2,
        rem_depth, bev_flag, jac_jump,
        tau_p,
        gw_turn, gl_turn
    };
}

// Exact O(1) pure-race / bearoff roll-count & crossover features on post_b (no lookup table!)
inline void compute_race_extra8(const Board& post_b, float* __restrict out8) {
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

// Pure structural game-rule bounds [low, high] using ZERO cubeless probabilities!
inline ridge_detail::EquityBounds structural_bounds(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci)
{
    if (ci.is_money()) {
        if (ci.singles_only() || (ci.jacoby_active() && !cube_is_dead(ci))) return {-1.0f, 1.0f};
        return {-limits.max_loss, limits.max_win};
    }
    const int a1 = ci.match.away1, a2 = ci.match.away2, cv = ci.cube_value;
    const bool craw = ci.match.is_crawford;
    const float l0 = mwc2eq(get_met_after(a1, a2, cv * static_cast<int>(limits.max_loss), false, craw), a1, a2, cv, craw);
    const float h0 = mwc2eq(get_met_after(a1, a2, cv * static_cast<int>(limits.max_win),  true,  craw), a1, a2, cv, craw);
    return {l0, h0};
}

inline int8_t owner_to_code(CubeOwner ow) {
    return ow == CubeOwner::PLAYER ? 1 : (ow == CubeOwner::OPPONENT ? 2 : 0);
}

inline CubeOwner code_to_owner(int ow) {
    return ow == 1 ? CubeOwner::PLAYER : (ow == 2 ? CubeOwner::OPPONENT : CubeOwner::CENTERED);
}

inline int tier_from_cubes(int c_branch, int fc) {
    if (fc <= c_branch) return 0;
    int ratio = std::max(1, fc / std::max(1, c_branch));
    int k = 0;
    while (ratio > 1 && k < 5) {
        ratio >>= 1;
        ++k;
    }
    return std::clamp(k, 1, 5);
}

// Exact finite-state reachability mask over all 78 CubefulOutcomes buckets
inline std::array<bool, OUT_CLASSES> outcome_structural_mask78(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci)
{
    std::array<bool, OUT_CLASSES> m{};
    const bool is_money = ci.is_money();
    const int base_cv = std::max(1, ci.cube_value);
    const int lim_w = std::clamp(static_cast<int>(limits.max_win), 1, 3);
    const int lim_l = std::clamp(static_cast<int>(limits.max_loss), 1, 3);

    bool reach[6][3]{};
    reach[0][owner_to_code(ci.owner)] = true;

    for (int k = 0; k <= 5; ++k) {
        const int tier_cv = (base_cv >= (1 << 20)) ? (1 << 20)
                                                   : std::min(1 << 20, base_cv << k);
        for (int ow = 0; ow < 3; ++ow) {
            if (!reach[k][ow]) continue;
            CubeInfo ci_p{};
            ci_p.cube_value = tier_cv;
            ci_p.owner = code_to_owner(ow);
            ci_p.match = ci.match;
            ci_p.jacoby = (k == 0) ? ci.jacoby : false;
            ci_p.beaver = ci.beaver;
            ci_p.max_cube_value = ci.max_cube_value;
            ci_p.gammonless = ci.gammonless;
            const CubeInfo ci_o = flip_cube_perspective(ci_p);

            const bool can_p = can_double(ci_p);
            const bool can_o = can_double(ci_o);

            if (can_p) {
                if (k == 0) m[0] = true;
                else m[8 + (k - 1) * 14 + 0] = true;
                reach[std::min(5, k + 1)][2] = true;
                if (can_beaver(ci_p)) reach[std::min(5, k + 2)][2] = true;
            }
            if (can_o) {
                if (k == 0) m[4] = true;
                else m[8 + (k - 1) * 14 + 7] = true;
                reach[std::min(5, k + 1)][1] = true;
                if (can_beaver(ci_o)) reach[std::min(5, k + 2)][1] = true;
            }

            // Bearoff multiplier limits at (k, ow)
            const bool dead_here = !can_p && !can_o;
            const bool jac_here = is_money && (k == 0) && ci.jacoby_active() && !dead_here;
            int mw = ci.singles_only() || jac_here ? 1 : lim_w;
            int ml = ci.singles_only() || jac_here ? 1 : lim_l;
            if (!is_money) {
                mw = std::min(mw, (ci.match.away1 <= tier_cv) ? 1 : ((ci.match.away1 <= 2 * tier_cv) ? 2 : 3));
                ml = std::min(ml, (ci.match.away2 <= tier_cv) ? 1 : ((ci.match.away2 <= 2 * tier_cv) ? 2 : 3));
            }
            if (k == 0) {
                m[1] = true;
                if (mw >= 2) m[2] = true;
                if (mw >= 3) m[3] = true;
                m[5] = true;
                if (ml >= 2) m[6] = true;
                if (ml >= 3) m[7] = true;
            } else {
                const int bk = 8 + (k - 1) * 14;
                const int w_off = (ow == 1) ? 1 : 4;
                const int l_off = (ow == 1) ? 8 : 11;
                m[bk + w_off + 0] = true;
                if (mw >= 2) m[bk + w_off + 1] = true;
                if (mw >= 3) m[bk + w_off + 2] = true;
                m[bk + l_off + 0] = true;
                if (ml >= 2) m[bk + l_off + 1] = true;
                if (ml >= 3) m[bk + l_off + 2] = true;
            }
        }
    }
    return m;
}

inline CubefulOutcomes pass_outcomes(const CubeInfo& root_ci) {
    CubefulOutcomes o{};
    o.start_cube = std::max(1, root_ci.cube_value);
    o.start_owner = owner_to_code(root_ci.owner);
    o.p[0] = 1.0f;
    return o;
}

inline CubefulOutcomes flip_outcomes(const CubefulOutcomes& in) {
    CubefulOutcomes out{};
    out.start_cube = in.start_cube;
    out.start_owner = (in.start_owner == 1) ? 2 : ((in.start_owner == 2) ? 1 : 0);
    for (int j = 0; j < 4; ++j) {
        out.p[j] = in.p[4 + j];
        out.p[4 + j] = in.p[j];
    }
    for (int k = 1; k <= 5; ++k) {
        const int b = 8 + (k - 1) * 14;
        out.p[b + 0] = in.p[b + 7];
        out.p[b + 7] = in.p[b + 0];
        for (int j = 0; j < 3; ++j) {
            // in win_pown <-> out loss_oown; in win_oown <-> out loss_pown
            out.p[b + 1 + j]  = in.p[b + 11 + j];
            out.p[b + 11 + j] = in.p[b + 1 + j];
            out.p[b + 4 + j]  = in.p[b + 8 + j];
            out.p[b + 8 + j]  = in.p[b + 4 + j];
        }
    }
    return out;
}

inline CubefulOutcomes shift_outcomes_by_tiers(
    const CubefulOutcomes& sub, int delta_k, const CubeInfo& root_ci)
{
    if (delta_k <= 0) {
        CubefulOutcomes cpy = sub;
        cpy.start_cube = std::max(1, root_ci.cube_value);
        cpy.start_owner = owner_to_code(root_ci.owner);
        return cpy;
    }
    CubefulOutcomes out{};
    out.start_cube = std::max(1, root_ci.cube_value);
    out.start_owner = owner_to_code(root_ci.owner);

    const int k0_dst = std::min(5, delta_k);
    const int bd0 = 8 + (k0_dst - 1) * 14;
    const bool sub_p_owns = (sub.start_owner == 1);
    out.p[bd0 + 0] += sub.p[0];
    out.p[bd0 + 7] += sub.p[4];
    for (int j = 0; j < 3; ++j) {
        out.p[bd0 + (sub_p_owns ? 1 : 4) + j]  += sub.p[1 + j];
        out.p[bd0 + (sub_p_owns ? 8 : 11) + j] += sub.p[5 + j];
    }

    for (int k = 1; k <= 5; ++k) {
        const int bs = 8 + (k - 1) * 14;
        const int kd = std::min(5, k + delta_k);
        const int bd = 8 + (kd - 1) * 14;
        for (int j = 0; j < 14; ++j) {
            out.p[bd + j] += sub.p[bs + j];
        }
    }
    return out;
}

inline CubefulOutcomes escalate_take_outcomes(const CubefulOutcomes& tk, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(tk, 1, root_ci);
}

inline CubefulOutcomes escalate_beaver_outcomes(const CubefulOutcomes& bv, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(bv, 2, root_ci);
}

inline CubefulOutcomes terminal_award_outcomes(int signed_award, const CubeInfo& ci) {
    CubefulOutcomes out{};
    out.start_cube = std::max(1, ci.cube_value);
    out.start_owner = owner_to_code(ci.owner);
    const bool win = (signed_award > 0);
    int m = std::clamp(std::abs(signed_award), 1, 3);
    if (ci.is_money()) {
        if (ci.singles_only() || (ci.jacoby_active() && !cube_is_dead(ci))) m = 1;
    } else {
        const int aw = win ? ci.match.away1 : ci.match.away2;
        const int cv = std::max(1, ci.cube_value);
        const int max_m = (aw <= cv) ? 1 : ((aw <= 2 * cv) ? 2 : 3);
        m = std::min(m, max_m);
    }
    out.p[(win ? 1 : 5) + (m - 1)] = 1.0f;
    return out;
}

inline float award_equity_norm(int signed_award, const CubeInfo& ci) {
    if (ci.is_money()) {
        if (ci.singles_only() || (ci.jacoby_active() && !cube_is_dead(ci)))
            return signed_award > 0 ? 1.0f : -1.0f;
        return static_cast<float>(signed_award);
    }
    const int pts = ci.cube_value * std::abs(signed_award);
    const float mwc = get_met_after(ci.match.away1, ci.match.away2, pts,
                                    signed_award > 0, ci.match.is_crawford);
    return mwc2eq(mwc, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

inline DirectCubeDecision combine_nd_take_direct(
    float nd, float take, const CubeInfo& ci,
    float beaver_capped_eq = std::numeric_limits<float>::infinity(),
    const CubefulOutcomes* out_nd = nullptr,
    const CubefulOutcomes* out_take_branch = nullptr,
    const CubefulOutcomes* out_beaver_branch = nullptr)
{
    DirectCubeDecision cd{};
    cd.equity_nd = nd;
    cd.equity_dp = 1.0f;
    if (out_nd) cd.outcomes_nd = *out_nd;
    const bool legal = can_double(ci);
    if (!legal) {
        cd.equity_dt = nd;
        cd.should_double = false;
        cd.should_take = true;
        cd.optimal_equity = nd;
        if (out_nd) {
            cd.outcomes_dt = *out_nd;
            cd.outcomes_optimal = *out_nd;
        }
        return cd;
    }
    bool dropped_beaver = false;
    if (ci.is_money()) {
        cd.equity_dt = 2.0f * take;
        if (can_beaver(ci)) {
            const float raw_bev = (ci.max_cube_value == 0) ? (4.0f * take) : beaver_capped_eq;
            const float bev_price = std::max(-2.0f, raw_bev);
            if (bev_price < cd.equity_dt) {
                cd.equity_dt = bev_price;
                cd.is_beaver = (bev_price <= 1.0f);
                dropped_beaver = cd.is_beaver && (raw_bev < -2.0f);
            }
        }
    } else {
        const auto& m = ci.match;
        const float mwc = eq2mwc(take, m.away1, m.away2, 2 * ci.cube_value, m.is_crawford);
        cd.equity_dt = mwc2eq(mwc, m.away1, m.away2, ci.cube_value, m.is_crawford);
    }
    const float offer = std::min(1.0f, cd.equity_dt);
    cd.should_double = (offer > nd);
    cd.should_take = (cd.equity_dt <= 1.0f);
    cd.optimal_equity = cd.should_double ? offer : nd;

    if (out_take_branch) {
        if (cd.is_beaver) {
            if (dropped_beaver) {
                // Doubler dropped the opponent's beaver: opponent wins by pass at 2x cube (tier 1).
                CubefulOutcomes o_drop{};
                o_drop.start_cube = std::max(1, ci.cube_value);
                o_drop.start_owner = owner_to_code(ci.owner);
                o_drop.p[8 + 7] = 1.0f; // loss_pass[1]
                cd.outcomes_dt = o_drop;
            } else {
                // A finite cap changes the 4x distribution relative to the 2x take.
                cd.outcomes_dt = escalate_beaver_outcomes(
                    out_beaver_branch ? *out_beaver_branch : *out_take_branch, ci);
            }
        } else {
            cd.outcomes_dt = escalate_take_outcomes(*out_take_branch, ci);
        }
        if (!cd.should_double) {
            if (out_nd) cd.outcomes_optimal = *out_nd;
        } else if (!cd.should_take) {
            cd.outcomes_optimal = pass_outcomes(ci);
        } else {
            cd.outcomes_optimal = cd.outcomes_dt;
        }
    }
    return cd;
}

inline int exact_board_award(const Board& roller_board) {
    const int over = static_cast<int>(check_game_over(roller_board));
    if (over != 0) return over;
    return ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
}

inline std::array<float, 5> flip_cubeless_probs(const std::array<float, 5>& p) {
    return {1.0f - p[0], p[3], p[4], p[1], p[2]};
}

inline std::array<float, 5> terminal_cubeless_probs(int signed_award) {
    const bool win = (signed_award > 0);
    const int m = std::clamp(std::abs(signed_award), 1, 3);
    if (win) {
        return {1.0f, m >= 2 ? 1.0f : 0.0f, m >= 3 ? 1.0f : 0.0f, 0.0f, 0.0f};
    }
    return {0.0f, 0.0f, 0.0f, m >= 2 ? 1.0f : 0.0f, m >= 3 ? 1.0f : 0.0f};
}

inline void clamp_cubeless_probs(std::array<float, 5>& p) {
    p[0] = std::clamp(p[0], 0.0f, 1.0f);
    p[1] = std::clamp(p[1], 0.0f, p[0]);
    p[2] = std::clamp(p[2], 0.0f, p[1]);
    const float loss = 1.0f - p[0];
    p[3] = std::clamp(p[3], 0.0f, loss);
    p[4] = std::clamp(p[4], 0.0f, p[3]);
}

inline float cubeless_equity_from_probs(const std::array<float, 5>& p, const CubeInfo& ci) {
    if (ci.is_money()) {
        if (ci.singles_only()) return 2.0f * p[0] - 1.0f;
        return 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
    }
    const float mwc = cubeless_mwc(p, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
    return mwc2eq(mwc, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

inline uint64_t hash_board26_fast(const Board& b) {
    uint64_t w[13];
    std::memcpy(w, b.data(), sizeof(w));
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 13; ++i) {
        h ^= w[i] * 0xBF58476D1CE4E5B9ULL;
        h = (h << 27) | (h >> 37);
        h *= 0x94D049BB133111EBULL;
    }
    return h ? h : 1ULL;
}


// A nonblocking exclusive claim protects the ordinary payload during reads
// as well as writes. Contention is a cache miss. Writers publish an even
// sequence number and readers put it back after copying the payload.
inline uint64_t claim_read(std::atomic<uint64_t>& seq) {
    uint64_t n = seq.load(std::memory_order_relaxed);
    if (!n || (n & 1) || !seq.compare_exchange_strong(
            n, n + 1, std::memory_order_acquire, std::memory_order_relaxed)) return 0;
    return n;
}

inline std::pair<double, int>* filter_scores(size_t n) {
    static thread_local std::vector<std::pair<double, int>> scores;
    if (scores.size() < n) scores.resize(n);
    return scores.data();
}

struct SharedCacheSlot {
    std::atomic<uint64_t> seq{0};
    uint64_t key = 0;
    uint64_t gen = 0;
    Board board{};
    int16_t plies = 0;
    int16_t cci = 0;
    float vals[16]{};
};

inline constexpr uint32_t DCFN_MAGIC = 0x4E464344u;

inline std::shared_ptr<const dcfn_v6::UnifiedDcfnV6> read_weights(const std::string& dcfn_path) {
    std::ifstream f(dcfn_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);

    uint32_t peek_hdr[2]{};
    f.read(reinterpret_cast<char*>(peek_hdr), sizeof(peek_hdr));
    if (!f || peek_hdr[0] != DCFN_MAGIC) {
        throw std::runtime_error("Invalid DCFN magic in " + dcfn_path);
    }
    if (peek_hdr[1] != 6) {
        throw std::runtime_error("Unsupported DCFN version (expected v6 / Stage 13) in " + dcfn_path);
    }
    f.seekg(0, std::ios::beg);

    DcfnV6Header h6{};
    f.read(reinterpret_cast<char*>(&h6), sizeof(DcfnV6Header));
    if (!f) throw std::runtime_error("Truncated DCFN v6 header in " + dcfn_path);
    auto weights = std::make_shared<dcfn_v6::UnifiedDcfnV6>();
    weights->load_from_stream(f, h6);
    return weights;
}

// The weights in dcfn_path, read once while any engine uses them. A file that
// was replaced or rewritten since is read again.
inline std::shared_ptr<const dcfn_v6::UnifiedDcfnV6> shared_weights(const std::string& dcfn_path) {
    namespace fs = std::filesystem;
    using Key = std::tuple<std::string, std::uintmax_t, fs::file_time_type>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<const dcfn_v6::UnifiedDcfnV6>> loaded;

    std::error_code ec;
    const fs::path path = fs::canonical(dcfn_path, ec);
    if (ec) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);
    const auto size = fs::file_size(path, ec);
    if (ec) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);
    const auto mtime = fs::last_write_time(path, ec);
    if (ec) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);

    // Held while reading, so engines created at the same time read the file once.
    std::lock_guard<std::mutex> guard(mutex);
    for (auto it = loaded.begin(); it != loaded.end();) {
        it = it->second.expired() ? loaded.erase(it) : std::next(it);
    }
    auto& entry = loaded[Key{path.string(), size, mtime}];
    auto weights = entry.lock();
    if (!weights) {
        weights = read_weights(dcfn_path);
        entry = weights;
    }
    return weights;
}

} // namespace dcfn_detail

class DirectCubefulEngine {
public:
    DirectCubefulEngine() = default;
    explicit DirectCubefulEngine(const std::string& dcfn_path) {
        load("", "", dcfn_path);
    }
    DirectCubefulEngine(const std::string& race_hnfl_path,
                        const std::string& cont_hnfl_path,
                        const std::string& dcfn_path) {
        load(race_hnfl_path, cont_hnfl_path, dcfn_path);
    }

    bool is_v4() const { return false; }
    bool is_v5() const { return false; }
    bool is_v6() const { return true; }
    const char* simd_backend() const { return dcfn_v6::simd_backend_name(); }
    bool has_cubeless_head() const { return v6_.has_cubeless6; }
    const dcfn_v6::UnifiedDcfnV6& unified_v6() const { return v6_; }

    // Rollout progress for evaluate_cube_rollout / evaluate_checker_rollout.
    // Trials are counted against `total`; `progress(completed, total)` is called
    // from the trial worker threads about every 1% of the total, with a 0/total
    // tick when the total is known and a final total/total tick.
    struct RolloutHooks {
        std::function<void(int, int)> progress;
        std::atomic<int> done{0};
        std::atomic<int> total{0};
        std::atomic<int> next_report{0};
        std::mutex report_mutex;
        // Set by a caller that adds the whole total up front (checker play:
        // one rollout per candidate), so the cube rollouts it runs add none.
        bool fixed_total = false;

        void add_total(int n) { total.fetch_add(n, std::memory_order_relaxed); }
        void report_start() {
            if (progress) progress(0, total.load(std::memory_order_relaxed));
        }
        void trials_done(int k) {
            const int d = done.fetch_add(k, std::memory_order_relaxed) + k;
            if (!progress) return;
            const int t = total.load(std::memory_order_relaxed);
            if (d < t && d < next_report.load(std::memory_order_relaxed)) return;
            // Threads can reach the Python bridge out of completion order.
            std::lock_guard<std::mutex> guard(report_mutex);
            const int now = done.load(std::memory_order_relaxed);
            const int target = total.load(std::memory_order_relaxed);
            if (now < next_report.load(std::memory_order_relaxed)) return;
            next_report.store(now == target ? now + 1 :
                std::min(target, now + std::max(1, target / 100)), std::memory_order_relaxed);
            progress(now, target);
        }
    };

    // Cancellation of an in-progress rollout (thread-safe). Trial loops stop at
    // their next trial; the rollout then returns a meaningless value, so the
    // caller must check is_cancelled() and discard it (the Python bindings raise
    // RolloutCancelled). The flag stays set until reset_cancel().
    void cancel() const { cancel_flag_.store(true, std::memory_order_relaxed); }
    void reset_cancel() const { cancel_flag_.store(false, std::memory_order_relaxed); }
    bool is_cancelled() const { return cancel_flag_.load(std::memory_order_relaxed); }

    void load(const std::string& /*race_hnfl_path*/,
              const std::string& /*cont_hnfl_path*/,
              const std::string& dcfn_path)
    {
        init_escape_tables();
        weights_ = dcfn_detail::shared_weights(dcfn_path);
        v6_ = *weights_;
        canonical_1ply_ = true;
        engine_id_ = next_id_.fetch_add(1, std::memory_order_relaxed);
        clear_search_cache();
    }

    void set_canonical_1ply(bool enabled) { canonical_1ply_ = enabled; }
    bool canonical_1ply() const { return canonical_1ply_; }

    void set_bifurcation_policy(int policy, float margin = 0.005f) {
        bif_policy_ = std::clamp(policy, 0, 3);
        bif_margin_ = std::max(0.0f, margin);
        clear_search_cache();
    }
    int bifurcation_policy() const { return bif_policy_; }
    float bifurcation_margin() const { return bif_margin_; }

    DirectCubeDecision evaluate_cube_1ply(
        const Board& roller_board, const CubeInfo& roller_ci, bool with_outcomes = true) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            CubeInfo taken = roller_ci;
            taken.cube_value = 2 * roller_ci.cube_value;
            taken.owner = CubeOwner::OPPONENT;
            const float nd = dcfn_detail::award_equity_norm(award, roller_ci);
            const auto o_nd = dcfn_detail::terminal_award_outcomes(award, roller_ci);
            DirectCubeDecision cd{};
            if (over != GameResult::NOT_OVER) {
                cd = {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
            } else {
                const float tk = dcfn_detail::award_equity_norm(award, taken);
                const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                cd = dcfn_detail::combine_nd_take_direct(nd, tk, roller_ci,
                                                         std::numeric_limits<float>::infinity(),
                                                         &o_nd, &o_tk);
            }
            if (with_outcomes && has_cubeless_head()) {
                cd.has_cubeless = true;
                cd.probs = dcfn_detail::terminal_cubeless_probs(award);
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cd.probs, roller_ci);
            }
            return cd;
        }
        return eval_cube_1ply_v6(roller_board, roller_ci, with_outcomes);
    }

    std::vector<DirectMoveEval> evaluate_checker_1ply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        bool with_outcomes = true) const
    {
        return eval_checker_1ply_v6(mover_board, die1, die2, mover_ci, with_outcomes);
    }

    void clear_search_cache() const {
        cache_gen_.fetch_add(1, std::memory_order_relaxed);
    }

    DirectCubeDecision evaluate_cube_nply(
        const Board& roller_board, const CubeInfo& roller_ci, int n_plies,
        bool with_outcomes = true, int n_threads = 1, DirectRollDetails* details = nullptr) const
    {
        if (n_plies <= 1) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);
        const int award = dcfn_detail::exact_board_award(roller_board);
        if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);

        DirectCubeDecision out_cd{};
        const bool specialist_root = n_plies >= 3 &&
            hnfl_detail::classify_contact_regime20(roller_board) >= 13;
        evaluate_cube_nply_multi_roots(&roller_board, 1, roller_ci, n_plies,
                                       with_outcomes, n_threads, &out_cd, details, specialist_root);
        return out_cd;
    }

    std::vector<DirectMoveEval> evaluate_checker_nply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int n_plies, int filter_max_moves = 5, float filter_threshold = 0.08f,
        bool with_outcomes = true,
        const std::vector<Board>* force_boards = nullptr,
        int n_threads = 1) const
    {
        auto moves_1p = evaluate_checker_1ply(mover_board, die1, die2, mover_ci, with_outcomes);
        if (n_plies <= 1 || moves_1p.size() <= 1) return moves_1p;

        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        // Keep the same search budget across all candidate moves, even
        // when a play exits a backgame or breaks a containment prime.
        const bool specialist_root = n_plies >= 3 &&
            hnfl_detail::classify_contact_regime20(mover_board) >= 13;
        const int n = static_cast<int>(moves_1p.size());
        int n_surv = 0;
        for (int i = 0; i < n; ++i) {
            if (i == 0 || (n_surv < filter_max_moves && -moves_1p[i].equity_diff <= filter_threshold)) {
                ++n_surv;
            }
        }
        n_surv = std::max(std::min(2, n), n_surv);

        std::vector<bool> rescored(n, false);
        std::vector<int> init_batch;
        init_batch.reserve(static_cast<size_t>(n_surv + 4));
        for (int i = 0; i < n_surv; ++i) {
            init_batch.push_back(i);
            rescored[i] = true;
        }
        if (force_boards && !force_boards->empty()) {
            for (int i = n_surv; i < n; ++i) {
                for (const auto& fb : *force_boards) {
                    if (moves_1p[i].board == fb) {
                        init_batch.push_back(i);
                        rescored[i] = true;
                        break;
                    }
                }
            }
        }

        auto apply_cd_to_move = [&](int idx, const DirectCubeDecision& cd) {
            moves_1p[idx].eval_ply = static_cast<int16_t>(n_plies);
            moves_1p[idx].equity = -cd.optimal_equity;
            if (with_outcomes) {
                moves_1p[idx].outcomes = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
                if (cd.has_cubeless) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(cd.probs);
                    moves_1p[idx].has_cubeless = true;
                    moves_1p[idx].probs = mv_p;
                    moves_1p[idx].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
            }
        };

        auto rescore_batch = [&](const std::vector<int>& idxs) {
            std::vector<int> live_move_idxs;
            std::vector<Board> live_opp_boards;
            live_move_idxs.reserve(idxs.size());
            live_opp_boards.reserve(idxs.size());
            for (int idx : idxs) {
                const Board opp_b = flip(moves_1p[idx].board);
                const int aw = dcfn_detail::exact_board_award(opp_b);
                if (aw != 0) {
                    const auto cd = evaluate_cube_1ply(opp_b, opp_ci, with_outcomes);
                    apply_cd_to_move(idx, cd);
                } else {
                    live_move_idxs.push_back(idx);
                    live_opp_boards.push_back(opp_b);
                }
            }
            if (live_move_idxs.empty()) return;
            std::vector<DirectCubeDecision> cds(live_opp_boards.size());
            evaluate_cube_nply_multi_roots(
                live_opp_boards.data(), static_cast<int>(live_opp_boards.size()),
                opp_ci, n_plies, with_outcomes, n_threads, cds.data(), nullptr, specialist_root);
            for (size_t k = 0; k < live_move_idxs.size(); ++k) {
                apply_cd_to_move(live_move_idxs[k], cds[k]);
            }
        };

        rescore_batch(init_batch);

        while (true) {
            int best1 = 0, best2 = (n > 1 ? 1 : 0);
            if (n > 1 && moves_1p[1].equity > moves_1p[0].equity) std::swap(best1, best2);
            for (int i = 2; i < n; ++i) {
                if (moves_1p[i].equity > moves_1p[best1].equity) {
                    best2 = best1;
                    best1 = i;
                } else if (moves_1p[i].equity > moves_1p[best2].equity) {
                    best2 = i;
                }
            }
            std::vector<int> promos;
            if (!rescored[best1]) {
                promos.push_back(best1);
                rescored[best1] = true;
            }
            if (n > 1 && !rescored[best2]) {
                promos.push_back(best2);
                rescored[best2] = true;
            }
            if (promos.empty()) break;
            rescore_batch(promos);
        }

        std::sort(moves_1p.begin(), moves_1p.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = moves_1p[0].equity;
        for (auto& m : moves_1p) m.equity_diff = m.equity - best_eq;
        return moves_1p;
    }


    std::vector<DirectMoveEval> analyze_checker_1ply(
        const Board& b, int d1, int d2, const CubeInfo& ci, bool outcomes,
        bool /*choice_only*/ = false) const
    {
        return evaluate_checker_1ply(b, d1, d2, ci, outcomes);
    }

    std::vector<DirectMoveEval> analyze_checker_nply(
        const Board& b, int d1, int d2, const CubeInfo& ci, int ply, int limit,
        float threshold, bool outcomes, const std::vector<Board>* forced, int threads) const
    {
        return evaluate_checker_nply(b, d1, d2, ci, ply, limit, threshold, outcomes, forced, threads);
    }

    DirectCubeDecision analyze_cube_nply(
        const Board& b, const CubeInfo& ci, int ply, bool outcomes,
        int threads, DirectRollDetails* details = nullptr) const
    {
        return evaluate_cube_nply(b, ci, ply, outcomes, threads, details);
    }

    DirectCubeDecision analyze_cube_rollout(
        const Board& b, const CubeInfo& ci, int level, int trials, uint32_t seed,
        int threads, int depth = -1, int decision = -1, int late = -1, int threshold = -1,
        int leaf = -1, int cube = -1, int cube_late = -1, RolloutHooks* hooks = nullptr,
        double target_se = 0.0, int max_batches = 1) const
    {
        return evaluate_cube_rollout(b, ci, level, trials, seed, threads, depth, decision, late,
                                     threshold, leaf, cube, cube_late, hooks, target_se, max_batches);
    }

    // =========================================================================
    // 1T, 2T, 3T & Full Rollouts (Direct Cubeful + VR + Monte-Carlo Outcomes!)
    // =========================================================================
    // With target_se > 0, runs batches of n_trials until both reported standard
    // errors (no double and double/take) are at most target_se, or max_batches
    // have run. Trials continue one numbered sequence, so k batches of a
    // multiple of 36 trials equal one rollout of k * n_trials.
    DirectCubeDecision evaluate_cube_rollout(
        const Board& roller_board,
        const CubeInfo& roller_ci,
        int level_code,
        int n_trials_override = 0,
        uint32_t seed = 42,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1,
        int cube_ply_override = -1,
        int cube_late_ply_override = -1,
        RolloutHooks* hooks = nullptr,
        double target_se = 0.0,
        int max_batches = 1) const
    {
        const int award = dcfn_detail::exact_board_award(roller_board);
        if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, true);

        const int n_trials = rollout_n_trials(level_code, n_trials_override);
        if (hooks && !hooks->fixed_total) {
            hooks->add_total(rollout_trial_units(roller_board, roller_ci, level_code, n_trials_override));
            hooks->report_start();
        }
        int trunc_depth = (level_code == 0) ? 200 : ((level_code >= 2) ? 7 : 5);
        if (trunc_depth_override >= 0) trunc_depth = (trunc_depth_override == 0) ? 200 : trunc_depth_override;

        int dec_ply = (level_code >= 3) ? 3 : ((level_code == 2) ? 2 : 1);
        if (dec_ply_override > 0) dec_ply = dec_ply_override;

        int late_ply = (level_code >= 3) ? 2 : ((level_code == 0) ? dec_ply : 1);
        if (late_ply_override > 0) late_ply = late_ply_override;

        int late_thresh = (level_code >= 3) ? 2 : ((level_code == 0) ? 20 : 1);
        if (late_thresh_override >= 0) late_thresh = late_thresh_override;

        int leaf_ply = (level_code >= 3) ? 3 : ((level_code == 2) ? 2 : dec_ply);
        if (leaf_ply_override > 0) leaf_ply = leaf_ply_override;

        int cube_ply = dec_ply;
        if (cube_ply_override > 0) cube_ply = cube_ply_override;
        int cube_late_ply = (cube_ply_override > 0 || level_code == 2) ? cube_ply : late_ply;
        if (cube_late_ply_override > 0) cube_late_ply = cube_late_ply_override;

        RolloutWalk walk;
        const int batch_limit = target_se > 0.0 ? std::max(1, max_batches) : 1;
        for (int batch = 1;; ++batch) {
            const auto cd = rollout_cube_fused_v6(
                roller_board, roller_ci, n_trials, trunc_depth,
                dec_ply, late_ply, late_thresh, leaf_ply, cube_ply, cube_late_ply,
                seed, n_inner_threads, hooks, &walk);
            // One trial has no error estimate, so it never meets the target.
            const bool converged = walk.trials > 1 &&
                cd.equity_nd_se <= target_se && cd.equity_dt_se <= target_se;
            if (batch >= batch_limit || converged || is_cancelled() ||
                walk.trials > std::numeric_limits<int>::max() - n_trials) return cd;
            if (hooks) hooks->add_total(rollout_trial_units(roller_board, roller_ci, level_code, n_trials_override));
        }
    }

    static int rollout_n_trials(int level_code, int n_trials_override) {
        const int default_trials = (level_code == 0) ? 1296 : ((level_code >= 2) ? 360 : 72);
        return (n_trials_override > 0) ? n_trials_override : default_trials;
    }

    int rollout_trial_units(const Board& roller_board, const CubeInfo& roller_ci,
                            int level_code, int n_trials_override) const {
        if (dcfn_detail::exact_board_award(roller_board) != 0) return 0;
        const int n = rollout_n_trials(level_code, n_trials_override);
        return (roller_ci.max_cube_value > 0 && can_double(roller_ci) &&
                can_beaver(roller_ci)) ? 2 * n : n;
    }

    std::vector<DirectMoveEval> evaluate_checker_rollout(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int level_code, int n_trials_override = 0, uint32_t seed = 42,
        int filter_max_moves = 5, float filter_threshold = 0.08f,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1,
        int cube_ply_override = -1,
        int cube_late_ply_override = -1,
        const std::vector<Board>* force_boards = nullptr,
        RolloutHooks* hooks = nullptr,
        double target_se = 0.0,
        int max_batches = 1) const
    {
        const int screen_ply = (level_code >= 2 || level_code == 0) ? 2 : 1;
        auto moves = evaluate_checker_nply(mover_board, die1, die2, mover_ci, screen_ply, 8, 0.16f, true, nullptr, n_inner_threads);
        if (moves.size() <= 1) return moves;

        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const int n = static_cast<int>(moves.size());
        int n_surv = 0;
        for (int i = 0; i < n; ++i) {
            if (i == 0 || (n_surv < filter_max_moves && -moves[i].equity_diff <= filter_threshold)) {
                ++n_surv;
            }
        }
        n_surv = std::max(std::min(2, n), n_surv);

        std::vector<bool> to_roll(n, false);
        for (int i = 0; i < n_surv; ++i) to_roll[i] = true;
        if (force_boards && !force_boards->empty()) {
            for (int i = n_surv; i < n; ++i) {
                for (const auto& fb : *force_boards) {
                    if (moves[i].board == fb) { to_roll[i] = true; break; }
                }
            }
        }

        // Progress counts the trials of every candidate rolled out, known up front.
        auto candidate_units = [&](int idx) {
            const Board opp_b = flip(moves[idx].board);
            if (check_game_over(opp_b) != GameResult::NOT_OVER) return 0;
            return rollout_trial_units(opp_b, opp_ci, level_code, n_trials_override);
        };
        if (hooks) {
            hooks->fixed_total = true;
            for (int i = 0; i < n; ++i) {
                if (to_roll[i]) hooks->add_total(candidate_units(i));
            }
            hooks->report_start();
        }

        auto rollout_one = [&](int idx) {
            if (is_cancelled()) return;
            const Board opp_b = flip(moves[idx].board);
            const GameResult over = check_game_over(opp_b);
            moves[idx].eval_ply = 0; // Rollout
            if (over != GameResult::NOT_OVER) {
                moves[idx].equity = -dcfn_detail::award_equity_norm(static_cast<int>(over), opp_ci);
                moves[idx].outcomes = dcfn_detail::flip_outcomes(
                    dcfn_detail::terminal_award_outcomes(static_cast<int>(over), opp_ci));
                moves[idx].std_error = 0.0f;
                if (has_cubeless_head()) {
                    moves[idx].has_cubeless = true;
                    moves[idx].probs = dcfn_detail::flip_cubeless_probs(
                        dcfn_detail::terminal_cubeless_probs(static_cast<int>(over)));
                    moves[idx].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(
                        moves[idx].probs, mover_ci);
                }
                return;
            }
            const auto cd = evaluate_cube_rollout(
                opp_b, opp_ci, level_code, n_trials_override, seed, n_inner_threads,
                trunc_depth_override, dec_ply_override, late_ply_override, late_thresh_override, leaf_ply_override,
                cube_ply_override, cube_late_ply_override, hooks, target_se, max_batches);
            moves[idx].equity = -cd.optimal_equity;
            moves[idx].outcomes = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
            moves[idx].std_error = (!cd.should_double) ? cd.equity_nd_se : (cd.should_take ? cd.equity_dt_se : 0.0f);
            if (cd.has_cubeless) {
                const auto mv_p = dcfn_detail::flip_cubeless_probs(cd.probs);
                moves[idx].has_cubeless = true;
                moves[idx].probs = mv_p;
                moves[idx].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
            }
        };

        for (int i = 0; i < n; ++i) {
            if (to_roll[i]) rollout_one(i);
        }

        // A shallow survivor can enter either displayed top slot after
        // re-ranking. Resolve in final sort order, including exact ties.
        while (!is_cancelled()) {
            auto better = [&](int i, int j) {
                return j < 0 || moves[i].equity > moves[j].equity ||
                    (moves[i].equity == moves[j].equity && moves[i].board < moves[j].board);
            };
            int best = -1, second = -1;
            for (int i = 0; i < n; ++i) {
                if (better(i, best)) { second = best; best = i; }
                else if (better(i, second)) second = i;
            }
            const int promote = best >= 0 && !to_roll[best] ? best : second;
            if (promote < 0 || to_roll[promote]) break;
            if (hooks) hooks->add_total(candidate_units(promote));
            rollout_one(promote);
            to_roll[promote] = true;
        }

        std::sort(moves.begin(), moves.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = moves[0].equity;
        for (auto& m : moves) m.equity_diff = m.equity - best_eq;
        return moves;
    }


private:
    static constexpr size_t SHARED_TT_SIZE = (1u << 18);
    static constexpr size_t SHARED_TT_MASK = SHARED_TT_SIZE - 1u;

    inline static std::atomic<uint64_t> next_id_{1};
    mutable std::atomic<uint64_t> cache_gen_{1};
    mutable std::atomic<bool> cancel_flag_{false};

    uint64_t engine_id_ = 0;
    bool canonical_1ply_ = true;
    int bif_policy_ = 1;
    float bif_margin_ = 0.005f;

    std::shared_ptr<const dcfn_v6::UnifiedDcfnV6> weights_;  // Keeps the shared_weights() entry alive.
    dcfn_v6::UnifiedDcfnV6 v6_{};                            // Shares the arrays of *weights_.
    mutable std::vector<dcfn_detail::SharedCacheSlot> shared_tt_;
    mutable std::once_flag tt_once_;
    void ensure_search_cache() const {
        std::call_once(tt_once_, [this] {
            shared_tt_ = std::vector<dcfn_detail::SharedCacheSlot>(SHARED_TT_SIZE);
        });
    }

    static inline float branch_eq_to_tree_val(float eq, const CubeInfo& ci) {
        if (ci.is_money()) return eq;
        return eq2mwc(eq, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
    }

    static inline float award_to_tree_val(int signed_award, const CubeInfo& ci) {
        if (ci.is_money()) {
            if (ci.singles_only() || (ci.jacoby_active() && !cube_is_dead(ci)))
                return signed_award > 0 ? 1.0f : -1.0f;
            return static_cast<float>(signed_award);
        }
        return get_met_after(ci.match.away1, ci.match.away2,
                             ci.cube_value * std::abs(signed_award),
                             signed_award > 0, ci.match.is_crawford);
    }

    inline uint64_t search_cache_key(const Board& b, const CubeInfo* aci, int cci, int plies, bool is_root_fixed,
                                     bool specialist_root = false) const {
        uint64_t h = engine_id_ ^ (static_cast<uint64_t>(plies) * 0x9E3779B97F4A7C15ULL) ^ (is_root_fixed ? 0xF00DULL : 0xCAFEULL);
        h ^= (static_cast<uint64_t>(bif_policy_) << 24);
        if (specialist_root) h ^= 0xC2766AD834F26817ULL;
        for (int i = 0; i < 26; ++i) {
            h ^= static_cast<uint64_t>(b[i] + 32);
            h *= 0x100000001B3ULL;
        }
        for (int s = 0; s < cci; ++s) {
            const auto& c = aci[s];
            uint64_t ck = (c.cube_value <= 0) ? 0xDEADULL : dcfn_detail::context_key(0, c);
            h ^= ck + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return h ? h : 1ULL;
    }

    inline bool probe_shared_tt(uint64_t key, uint64_t gen, const Board& b, int plies, int cci, float* out_vals) const {
        if (cci > 16) return false;
        ensure_search_cache();
        auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
        const auto claim = dcfn_detail::claim_read(slot.seq);
        if (!claim) return false;
        const bool hit = slot.gen == gen && slot.key == key && slot.plies == plies &&
                         slot.cci == cci && slot.board == b;
        if (hit) std::memcpy(out_vals, slot.vals, static_cast<size_t>(cci) * sizeof(float));
        slot.seq.store(claim, std::memory_order_release);
        return hit;
    }

    inline void store_shared_tt(uint64_t key, uint64_t gen, const Board& b, int plies, int cci, const float* vals) const {
        if (cci > 16) return;
        ensure_search_cache();
        auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
        uint64_t cur = slot.seq.load(std::memory_order_relaxed);
        if (cur & 1ULL) return; // another thread currently writing this slot; skip without blocking
        if (!slot.seq.compare_exchange_strong(cur, cur + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
        slot.key = key;
        slot.gen = gen;
        slot.board = b;
        slot.plies = static_cast<int16_t>(plies);
        slot.cci = static_cast<int16_t>(cci);
        for (int i = 0; i < cci; ++i) slot.vals[i] = vals[i];
        slot.seq.store(cur + 2ULL, std::memory_order_release);
    }


    // At most six simultaneous root contexts in the fused search, followed
    // by two expansions (ND, take, capped beaver) at 4P. Reserve a sentinel.
    static constexpr int MAX_BRANCHES = 6 * 3 * 3;
    static constexpr int SLOT_COUNT = MAX_BRANCHES + 1;

    struct V45ChildSubtree {
        Board opp_b{};
        CubeInfo sub_aci[SLOT_COUNT]{};
        int sub_cci = 0;
        uint64_t key = 0;
        float res[SLOT_COUNT]{};
        bool done = false;
    };

    struct V45SlotUidPair { int16_t sl; int32_t uid; };

    struct V45NodeState {
        Board board{};
        CubeInfo aci_in[SLOT_COUNT]{};
        int cci = 0;
        CubeInfo exp_aci[SLOT_COUNT]{};
        int exp_cci = 0;
        CubeInfo slot_ci[SLOT_COUNT]{};
        int canon_sl[SLOT_COUNT]{};
        int prim_sl = 0;
        int plies = 2;
        bool is_root_fixed = false;
        bool is_money = true;
        bool pre_race = false;
        bool specialist_root = false;
        bool allow_bif_node = false;
        bool want_outcomes = false;
        bool want_cl = false;
        bool keep_board_inputs = false;
        bool tt_hit = false;
        bool can_memo = false;
        uint64_t tt_key = 0;
        uint64_t cur_gen = 0;
        float cached_vals[SLOT_COUNT]{};

        int act_sls[SLOT_COUNT]{};
        int n_act_sl = 0;
        int out_sl_idx[SLOT_COUNT]{}; // maps sl -> 0 (ND), 1 (DT), or -1

        int base_front = 0;
        int v6_pinned_regime20 = -1;
        int v6_par_stem_id = 0;
        bool has_base_aux80 = false;
        alignas(64) float par_v6_g51[dcfn_v6::MAX_GLOB_DIM]{};
        int par_bar_off4[4]{};
        alignas(64) float p0_board[dcfn_v6::MAX_S2]{};
        bool v4_slot_ready[SLOT_COUNT]{};

        int roll_off[22]{};
        bool roll_no_moves[21]{};
        bool any_no_moves = false;
        int32_t roll_pick_uid[21][SLOT_COUNT]{};
        int32_t roll_slot_task[21][SLOT_COUNT]{};
        int8_t roll_slot_subidx[21][SLOT_COUNT]{};
        int32_t no_moves_task = -1;

        std::vector<Board> uniq_post;
        std::vector<ridge_detail::OutcomeLimits> uniq_limits;
        std::vector<int> uniq_award;
        std::vector<uint8_t> uniq_over;
        std::vector<uint8_t> uniq_need_1ply;
        std::vector<int32_t> live_uids;
        std::vector<int32_t> roll_uids;

        std::vector<float> uniq_x_board;
        std::vector<float> uniq_p0_board;
        std::vector<float> uniq_phase16;

        std::vector<float> slot_uid_eq;
        std::vector<uint8_t> slot_uid_done;
        std::vector<float> out_uid_feat; // [2 * n_uniq * feat_dim] when want_outcomes
        std::vector<uint8_t> out_uid_feat_ready; // [2 * n_uniq]
        std::vector<dcfn_v6::BoardSummaryV6> v6_summaries;

        std::vector<V45SlotUidPair> batch2_pairs;
    };

    static inline bool same_cube_slot_ci(const CubeInfo& a, const CubeInfo& b) {
        return a.cube_value == b.cube_value &&
               a.owner == b.owner &&
               a.match.away1 == b.match.away1 &&
               a.match.away2 == b.match.away2 &&
               a.match.is_crawford == b.match.is_crawford &&
               a.gammonless == b.gammonless && a.jacoby == b.jacoby &&
               a.beaver == b.beaver &&
               a.max_cube_value == b.max_cube_value;
    }

    void init_v45_node(
        V45NodeState& st,
        const Board& board,
        const CubeInfo* aci_in,
        int cci,
        int plies,
        bool is_root_fixed,
        bool want_outcomes,
        bool want_cl, bool specialist_root) const
    {
        if (cci < 1 || cci > MAX_BRANCHES || (!is_root_fixed && cci > MAX_BRANCHES / 2))
            throw std::length_error("DCFN search exceeds cube branch capacity");
        st.board = board;
        st.cci = cci;
        for (int i = 0; i < cci; ++i) st.aci_in[i] = aci_in[i];
        st.plies = plies;
        st.specialist_root = specialist_root;
        st.is_root_fixed = is_root_fixed;
        st.is_money = aci_in[0].is_money();
        st.want_outcomes = want_outcomes;
        st.want_cl = want_cl;
        st.tt_hit = false;
        st.cur_gen = cache_gen_.load(std::memory_order_relaxed);
        st.can_memo = (cci <= 16);
        st.tt_key = 0;
        if (st.can_memo) {
            st.tt_key = search_cache_key(board, aci_in, cci, plies, is_root_fixed, specialist_root);
            if (!want_outcomes && probe_shared_tt(st.tt_key, st.cur_gen, board, plies, cci, st.cached_vals)) {
                st.tt_hit = true;
                return;
            }
        }

        if (is_root_fixed) {
            st.exp_cci = cci;
            for (int i = 0; i < cci; ++i) {
                if (aci_in[i].cube_value > 0) {
                    st.exp_aci[i] = flip_cube_perspective(aci_in[i]);
                } else {
                    st.exp_aci[i].cube_value = -1;
                }
            }
        } else {
            st.exp_cci = 2 * cci;
            for (int i = 0; i < cci; ++i) {
                if (aci_in[i].cube_value > 0) {
                    st.exp_aci[2 * i] = flip_cube_perspective(aci_in[i]);
                } else {
                    st.exp_aci[2 * i].cube_value = -1;
                }
                if (aci_in[i].cube_value > 0 && can_double(aci_in[i])) {
                    CubeInfo dt = aci_in[i];
                    dt.cube_value = 2 * aci_in[i].cube_value;
                    dt.owner = CubeOwner::OPPONENT;
                    st.exp_aci[2 * i + 1] = flip_cube_perspective(dt);
                    if (dt.is_money() && dt.max_cube_value > 0 && can_beaver(aci_in[i])) {
                        CubeInfo bv = aci_in[i];
                        bv.cube_value = 4 * aci_in[i].cube_value;
                        bv.owner = CubeOwner::OPPONENT;
                        if (st.exp_cci >= MAX_BRANCHES)
                            throw std::length_error("DCFN capped beaver exceeds cube branch capacity");
                        st.exp_aci[st.exp_cci++] = flip_cube_perspective(bv);
                    }
                } else {
                    st.exp_aci[2 * i + 1].cube_value = -1;
                }
            }
        }

        st.pre_race = is_race(board);
        std::memset(st.v4_slot_ready, 0, sizeof(st.v4_slot_ready));
        for (int i = 0; i < SLOT_COUNT; ++i) st.out_sl_idx[i] = -1;

        auto find_exp_slot = [&](const CubeInfo& o_ci) -> int {
            for (int s = 0; s < st.exp_cci; ++s) {
                if (st.exp_aci[s].cube_value == o_ci.cube_value &&
                    st.exp_aci[s].owner == o_ci.owner &&
                    st.exp_aci[s].jacoby_active() == o_ci.jacoby_active())
                {
                    return s;
                }
            }
            return MAX_BRANCHES;
        };

        for (int s = 0; s < st.exp_cci; ++s) {
            st.slot_ci[s] = st.exp_aci[s];
            st.canon_sl[s] = (st.exp_aci[s].cube_value > 0) ? find_exp_slot(st.exp_aci[s]) : -1;
        }
        if (want_outcomes) {
            if (st.canon_sl[0] >= 0) st.out_sl_idx[st.canon_sl[0]] = 0;
            if (cci >= 2 && st.canon_sl[1] >= 0 && st.canon_sl[1] != st.canon_sl[0]) {
                st.out_sl_idx[st.canon_sl[1]] = 1;
            }
        }

        CubeInfo prim_mover_ci = aci_in[0];
        for (int i = 0; i < cci; ++i) {
            if (aci_in[i].cube_value > 0) { prim_mover_ci = aci_in[i]; break; }
        }
        const CubeInfo prim_o_ci = flip_cube_perspective(prim_mover_ci);
        st.prim_sl = find_exp_slot(prim_o_ci);

        const Board par_opp_b = flip(board);
        st.base_front = 0;
        st.has_base_aux80 = false;
        {
            bool par_cf = false;
            st.v6_pinned_regime20 = -1;
            const int par_spec = v6_.classify_board_v6(
                par_opp_b, board, par_cf, st.par_v6_g51, nullptr, nullptr, nullptr, 0,
                &st.base_front, -1, &st.v6_pinned_regime20);
            st.pre_race = par_cf;
            st.has_base_aux80 = !par_cf;
            if (!st.pre_race) {
                st.v6_par_stem_id = v6_.cont_stem_for_spec(par_spec);
                v6_.cont_stems[static_cast<size_t>(st.v6_par_stem_id)].compute_preact(
                    board, st.par_v6_g51, st.p0_board, st.par_bar_off4);
            } else {
                st.v6_par_stem_id = v6_.race_stem_for_spec(par_spec);
                v6_.race_stems[static_cast<size_t>(st.v6_par_stem_id)].compute_preact(
                    board, st.par_v6_g51, st.p0_board, st.par_bar_off4);
            }
            for (int s = 0; s < st.exp_cci; ++s) {
                if (st.exp_aci[s].cube_value > 0) st.v4_slot_ready[s] = true;
            }
            if (st.prim_sl == MAX_BRANCHES) {
                st.slot_ci[MAX_BRANCHES] = prim_o_ci;
                st.v4_slot_ready[MAX_BRANCHES] = true;
            }
        }

        // Preserve the specialist cube branch policy independently of the
        // current board's checker filter. A search can enter or leave a backgame.
        const bool specialist = specialist_root || (st.v6_pinned_regime20 >= 13);
        st.allow_bif_node = (
            bif_policy_ == 2 ||
            bif_policy_ == 3 ||
            // At the last unlimited reply, each branch can choose its
            // own move without expanding another layer of the tree.
            (bif_policy_ == 1 && (is_root_fixed || (!specialist && st.is_money && plies == 2)))
        ) && (st.exp_cci > 1);

        bool need_full_sl[SLOT_COUNT]{};
        need_full_sl[st.prim_sl] = true;
        if (st.allow_bif_node) {
            for (int s = 0; s < st.exp_cci; ++s) {
                if (st.canon_sl[s] >= 0) need_full_sl[st.canon_sl[s]] = true;
            }
        }
        if (want_outcomes) {
            if (st.canon_sl[0] >= 0) need_full_sl[st.canon_sl[0]] = true;
            if (cci >= 2 && st.canon_sl[1] >= 0) need_full_sl[st.canon_sl[1]] = true;
        }
        st.n_act_sl = 0;
        for (int sl = 0; sl < SLOT_COUNT; ++sl) {
            if (need_full_sl[sl]) st.act_sls[st.n_act_sl++] = sl;
        }

        st.keep_board_inputs = false;

        const bool use_pubeval = !is_root_fixed && !st.pre_race &&
            !(st.v6_pinned_regime20 >= 13);
        const int pf_keep = 4;

        static constexpr size_t DEDUP_SZ = 1024;
        uint64_t ht_key[DEDUP_SZ]{};
        int32_t ht_uid[DEDUP_SZ];

        st.uniq_post.clear();
        st.uniq_award.clear();
        st.uniq_over.clear();
        st.uniq_need_1ply.clear();
        st.live_uids.clear();
        st.roll_uids.clear();
        st.any_no_moves = false;

        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<Board> tls_filtered;
        if (tls_cands.capacity() < 32) tls_cands.reserve(32);

        const bool leaf_level = (plies - 1 <= 1);
        for (int r = 0; r < 21; ++r) {
            st.roll_off[r] = static_cast<int>(st.roll_uids.size());
            st.roll_no_moves[r] = false;
            const auto& roll = dcfn_detail::ROLLS_21[r];
            tls_cands.clear();
            possible_boards_unsorted(board, roll.d1, roll.d2, tls_cands);
            const int n_cand = static_cast<int>(tls_cands.size());
            if (n_cand == 0) {
                st.roll_no_moves[r] = true;
                st.any_no_moves = true;
                continue;
            }
            const std::vector<Board>* eval_set = &tls_cands;
            if (use_pubeval && n_cand > 5) {
                const int nc = specialist ? std::min(n_cand, 64) : n_cand;
                auto* sc = dcfn_detail::filter_scores(nc);
                for (int c = 0; c < nc; ++c) {
                    const double eq = PubEval::score_candidate(tls_cands[c], st.pre_race);
                    sc[c] = {-eq, c};
                }
                const int keep = std::min(pf_keep, nc);
                std::partial_sort(sc, sc + keep, sc + nc);
                tls_filtered.clear();
                for (int k = 0; k < keep; ++k) tls_filtered.push_back(tls_cands[sc[k].second]);
                eval_set = &tls_filtered;
            }

            const bool roll_needs_1p = leaf_level || want_outcomes || (eval_set->size() > 1);
            for (const Board& post_b : *eval_set) {
                const uint64_t hk = dcfn_detail::hash_board26_fast(post_b);
                size_t idx = static_cast<size_t>(hk) & (DEDUP_SZ - 1u);
                int32_t uid = -1;
                while (ht_key[idx] != 0ULL) {
                    if (ht_key[idx] == hk && st.uniq_post[static_cast<size_t>(ht_uid[idx])] == post_b) {
                        uid = ht_uid[idx];
                        break;
                    }
                    idx = (idx + 1u) & (DEDUP_SZ - 1u);
                }
                if (uid < 0) {
                    uid = static_cast<int32_t>(st.uniq_post.size());
                    if (uid < 768) {
                        ht_key[idx] = hk;
                        ht_uid[idx] = uid;
                    }
                    st.uniq_post.push_back(post_b);
                    const Board opp_b = flip(post_b);
                    const GameResult over = check_game_over(opp_b);
                    const bool is_over = (over != GameResult::NOT_OVER);
                    int aw = static_cast<int>(over);
                    if (!aw) aw = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
                    st.uniq_award.push_back(aw);
                    st.uniq_over.push_back(is_over ? 1 : 0);
                    st.uniq_need_1ply.push_back(0);
                }
                if (roll_needs_1p && st.uniq_award[static_cast<size_t>(uid)] == 0 && !st.uniq_need_1ply[static_cast<size_t>(uid)]) {
                    st.uniq_need_1ply[static_cast<size_t>(uid)] = 1;
                    st.live_uids.push_back(uid);
                }
                st.roll_uids.push_back(uid);
            }
        }
        st.roll_off[21] = static_cast<int>(st.roll_uids.size());

        const int n_uniq = static_cast<int>(st.uniq_post.size());
        st.uniq_limits.resize(static_cast<size_t>(n_uniq));
        const size_t grid_sz = static_cast<size_t>(std::max(st.exp_cci, st.prim_sl + 1)) * static_cast<size_t>(n_uniq);
        if (st.slot_uid_eq.size() < grid_sz) st.slot_uid_eq.resize(grid_sz);
        st.slot_uid_done.assign(grid_sz, 0);

        // Populate exact terminal / guaranteed-bearoff values upfront
        for (int uid = 0; uid < n_uniq; ++uid) {
            const int aw = st.uniq_award[static_cast<size_t>(uid)];
            if (aw == 0) continue;
            const bool is_ov = st.uniq_over[static_cast<size_t>(uid)] != 0;
            for (int a = 0; a < st.n_act_sl; ++a) {
                const int sl = st.act_sls[a];
                const CubeInfo& o_ci = st.slot_ci[sl];
                float eq = 0.0f;
                if (is_ov) {
                    eq = -dcfn_detail::award_equity_norm(aw, o_ci);
                } else {
                    CubeInfo tk = o_ci;
                    tk.cube_value = 2 * o_ci.cube_value;
                    tk.owner = CubeOwner::OPPONENT;
                    eq = -dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(aw, o_ci),
                        dcfn_detail::award_equity_norm(aw, tk),
                        o_ci).optimal_equity;
                }
                const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                st.slot_uid_eq[gidx] = eq;
                st.slot_uid_done[gidx] = 1;
            }
        }

        if (n_uniq > 0) {
            if (static_cast<int>(st.v6_summaries.size()) < n_uniq) {
                st.v6_summaries.resize(static_cast<size_t>(n_uniq));
            }
        }
    }

    // Disjoint-range parallelizable 1-ply delta encoder + fused BLIS forward pass over st.live_uids[u0..u1)!
    void eval_v45_live_chunk(V45NodeState& st, int u0, int u1) const {
        const int cnt = u1 - u0;
        if (cnt <= 0 || st.n_act_sl <= 0) return;

        const int n_uniq = static_cast<int>(st.uniq_post.size());
            static thread_local std::vector<float> loc_v6_h0;
            if (loc_v6_h0.size() < static_cast<size_t>(cnt) * dcfn_v6::MAX_S) {
                loc_v6_h0.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_S);
            }
            const float* base_aux80 = st.has_base_aux80 ? (st.par_v6_g51 + 7) : nullptr;
            for (int k = 0; k < cnt; ++k) {
                const int uid = st.live_uids[static_cast<size_t>(u0 + k)];
                const Board& post_b = st.uniq_post[static_cast<size_t>(uid)];
                const Board opp_b = flip(post_b);
                auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
                bool contact_free = false;
                alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
                    opp_b, post_b, contact_free, g51, &sum.limits,
                    base_aux80 ? &st.board : nullptr, base_aux80, st.base_front,
                    nullptr, -1));
                std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                float* h0_dst = loc_v6_h0.data() + static_cast<size_t>(k) * dcfn_v6::MAX_S;
                if (contact_free) {
                    const int r_sid = v6_.race_stem_for_spec(sum.spec_id);
                    if (st.pre_race && r_sid == st.v6_par_stem_id) {
                        v6_.race_stems[static_cast<size_t>(r_sid)].apply_full_delta_to_h0(
                            st.board, st.par_bar_off4, st.par_v6_g51, post_b, g51, st.p0_board, h0_dst);
                    } else {
                        v6_.race_stems[static_cast<size_t>(r_sid)].compute_h0_direct(post_b, g51, h0_dst);
                    }
                } else {
                    const int c_sid = v6_.cont_stem_for_spec(sum.spec_id);
                    if (!st.pre_race && c_sid == st.v6_par_stem_id) {
                        v6_.cont_stems[static_cast<size_t>(c_sid)].apply_full_delta_to_h0(
                            st.board, st.par_bar_off4, st.par_v6_g51, post_b, g51, st.p0_board, h0_dst);
                    } else {
                        v6_.cont_stems[static_cast<size_t>(c_sid)].compute_h0_direct(post_b, g51, h0_dst);
                    }
                }
                st.uniq_limits[static_cast<size_t>(uid)] = sum.limits;
            }

            run_v6_grouped_trunks(loc_v6_h0.data(), cnt, st.live_uids.data() + u0, st.v6_summaries.data(), st.want_cl);

            // Consume a context before looking up another. An interior node
            // may have more active cube states than the entire TLS cache.
            for (int a = 0; a < st.n_act_sl; ++a) {
                const int sl = st.act_sls[a];
                auto& ctx = get_compiled_ctx_v6(st.slot_ci[sl], can_double(st.slot_ci[sl]));
                for (int k = 0; k < cnt; ++k) {
                    const int uid = st.live_uids[static_cast<size_t>(u0 + k)];
                    const auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
                    const float raw_v = eval_summary_v6(sum, ctx, st.slot_ci[sl], nullptr);
                    const auto bnds = dcfn_detail::structural_bounds(sum.limits, st.slot_ci[sl]);
                    const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
                    const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                    st.slot_uid_eq[gidx] = -opp_v;
                    st.slot_uid_done[gidx] = 1;
                }
            }
    }

    // Primary-state values within this of the best count as tied for the shared pick.
    static constexpr float V45_PICK_TIE_EPS = 1e-6f;

    // Slot sl's 1-ply value (mover's equity) for candidate uid of a v6 node, read
    // from the summary every live candidate keeps; cached in slot_uid_eq.
    float v6_slot_value_1ply(V45NodeState& st, int sl, int32_t uid) const {
        const int n_uniq = static_cast<int>(st.uniq_post.size());
        const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
        if (st.slot_uid_done[gidx] == 1) return st.slot_uid_eq[gidx];
        const CubeInfo& o_ci = st.slot_ci[sl];
        float v = 0.0f;
        const int aw = st.uniq_award[static_cast<size_t>(uid)];
        if (aw != 0) {
            if (st.uniq_over[static_cast<size_t>(uid)]) {
                v = -dcfn_detail::award_equity_norm(aw, o_ci);
            } else {
                CubeInfo tk = o_ci;
                tk.cube_value = 2 * o_ci.cube_value;
                tk.owner = CubeOwner::OPPONENT;
                v = -dcfn_detail::combine_nd_take_direct(
                    dcfn_detail::award_equity_norm(aw, o_ci),
                    dcfn_detail::award_equity_norm(aw, tk),
                    o_ci).optimal_equity;
            }
        } else {
            const auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
            auto& cctx = get_compiled_ctx_v6(o_ci, can_double(o_ci));
            const float raw_v = eval_summary_v6(sum, cctx, o_ci, nullptr);
            const auto bnds = dcfn_detail::structural_bounds(sum.limits, o_ci);
            v = -((bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v));
        }
        st.slot_uid_eq[gidx] = v;
        st.slot_uid_done[gidx] = 1;
        return v;
    }

    void pick_and_outcomes_v45_node(
        V45NodeState& st,
        CubefulOutcomes* out_outcomes,
        std::array<float, 5>* out_cl, DirectRollDetails* details = nullptr) const
    {
        const int n_uniq = static_cast<int>(st.uniq_post.size());
        const bool leaf_level = (st.plies - 1 <= 1);
        st.batch2_pairs.clear();

        if (n_uniq > 0) {
            for (int r = 0; r < 21; ++r) {
                if (st.roll_no_moves[r]) continue;
                const int c0 = st.roll_off[r];
                const int c1 = st.roll_off[r + 1];
                const int n_eval = c1 - c0;

                int prim_best_c = 0;
                float prim_best_v = -1e30f;
                const size_t base_p = static_cast<size_t>(st.prim_sl) * static_cast<size_t>(n_uniq);
                if (n_eval > 1) {
                    for (int c = 0; c < n_eval; ++c) {
                        const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                        const float v = st.slot_uid_eq[base_p + static_cast<size_t>(uid)];
                        if (v > prim_best_v) { prim_best_v = v; prim_best_c = c; }
                    }
                }
                const int32_t prim_uid = st.roll_uids[static_cast<size_t>(c0 + prim_best_c)];

                // Candidates the primary cube state cannot tell apart. When the next
                // mover has a cash in the primary state, every play is worth exactly
                // the cash there, so the shared pick is the first candidate generated
                // and can be a blunder in the other states (e.g. the DT branch, where
                // the cube is turned and the play matters). Among such ties each other
                // state picks by its own 1-ply value: equally good for the primary
                // state, and right for that state.
                int n_tied = 0;
                if (n_eval > 1 && !st.allow_bif_node) {
                    for (int c = 0; c < n_eval; ++c) {
                        const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                        if (st.slot_uid_eq[base_p + static_cast<size_t>(uid)] >= prim_best_v - V45_PICK_TIE_EPS) ++n_tied;
                    }
                }

                const bool allow_bif = (n_eval > 1) && st.allow_bif_node;
                for (int s = 0; s < st.exp_cci; ++s) {
                    const int sl = st.canon_sl[s];
                    if (sl < 0) { st.roll_pick_uid[r][s] = -1; continue; }
                    int32_t chosen_uid = prim_uid;
                    if (allow_bif && sl != st.prim_sl) {
                        const size_t base_s = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq);
                        int sec_best_c = 0;
                        float best_v = -1e30f;
                        float val_at_prim = -1e30f;
                        for (int c = 0; c < n_eval; ++c) {
                            const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                            const float v = st.slot_uid_eq[base_s + static_cast<size_t>(uid)];
                            if (c == prim_best_c) val_at_prim = v;
                            if (v > best_v) { best_v = v; sec_best_c = c; }
                        }
                        if (bif_policy_ == 3 && sec_best_c != prim_best_c && (best_v - val_at_prim) < bif_margin_) {
                            sec_best_c = prim_best_c;
                        }
                        chosen_uid = st.roll_uids[static_cast<size_t>(c0 + sec_best_c)];
                    } else if (n_tied > 1 && sl != st.prim_sl) {
                        float best_v = -1e30f;
                        for (int c = 0; c < n_eval; ++c) {
                            const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                            if (st.slot_uid_eq[base_p + static_cast<size_t>(uid)] < prim_best_v - V45_PICK_TIE_EPS) continue;
                            const float v = v6_slot_value_1ply(st, sl, uid);
                            if (v > best_v) { best_v = v; chosen_uid = uid; }
                        }
                    }
                    st.roll_pick_uid[r][s] = chosen_uid;

                    if (leaf_level) {
                        const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(chosen_uid);
                        if (st.slot_uid_done[gidx] == 0) {
                            const int aw = st.uniq_award[static_cast<size_t>(chosen_uid)];
                            if (aw != 0) {
                                const CubeInfo& o_ci = st.slot_ci[sl];
                                if (st.uniq_over[static_cast<size_t>(chosen_uid)]) {
                                    st.slot_uid_eq[gidx] = -dcfn_detail::award_equity_norm(aw, o_ci);
                                } else {
                                    CubeInfo tk = o_ci;
                                    tk.cube_value = 2 * o_ci.cube_value;
                                    tk.owner = CubeOwner::OPPONENT;
                                    st.slot_uid_eq[gidx] = -dcfn_detail::combine_nd_take_direct(
                                        dcfn_detail::award_equity_norm(aw, o_ci),
                                        dcfn_detail::award_equity_norm(aw, tk),
                                        o_ci).optimal_equity;
                                }
                                st.slot_uid_done[gidx] = 1;
                            } else {
                                st.slot_uid_done[gidx] = 2;
                                st.batch2_pairs.push_back({static_cast<int16_t>(sl), chosen_uid});
                            }
                        }
                    }
                }
            }

            if (!st.batch2_pairs.empty()) {
                const int nb2 = static_cast<int>(st.batch2_pairs.size());
                    for (int j = 0; j < nb2; ++j) {
                        const int sl = st.batch2_pairs[static_cast<size_t>(j)].sl;
                        const int uid = st.batch2_pairs[static_cast<size_t>(j)].uid;
                        const auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
                        auto& cctx = get_compiled_ctx_v6(st.slot_ci[sl], can_double(st.slot_ci[sl]));
                        const float raw_v = eval_summary_v6(sum, cctx, st.slot_ci[sl], nullptr);
                        const auto bnds = dcfn_detail::structural_bounds(sum.limits, st.slot_ci[sl]);
                        const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
                        const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                        st.slot_uid_eq[gidx] = -opp_v;
                        st.slot_uid_done[gidx] = 1;
                    }
            }
        }

        // Single-walk 78-way CubefulOutcomes & 5-way cubeless readout directly from cached root 1-ply feat (0 extra NN trunk calls!)
        if (st.want_outcomes && out_outcomes) {
            const int n_out_br = std::min(3, st.cci);
            static thread_local std::vector<CubefulOutcomes> uid_memo_out;
            static thread_local std::vector<std::array<float, 5>> uid_memo_cl;
            static thread_local std::vector<uint8_t> uid_memo_done;
            if (static_cast<int>(uid_memo_out.size()) < n_uniq) {
                uid_memo_out.resize(static_cast<size_t>(std::max(64, n_uniq)));
                uid_memo_cl.resize(static_cast<size_t>(std::max(64, n_uniq)));
            }

            for (int s = 0; s < n_out_br; ++s) {
                CubefulOutcomes acc{};
                acc.start_cube = std::max(1, st.aci_in[s].cube_value);
                acc.start_owner = dcfn_detail::owner_to_code(st.aci_in[s].owner);
                std::array<float, 5> acc_cl{};
                const bool do_cl = (s == 0 || details) && st.want_cl && (out_cl != nullptr);

                const int sl = st.canon_sl[s];
                uid_memo_done.assign(static_cast<size_t>(n_uniq), 0);

                bool have_nomove = false;
                CubefulOutcomes nomove_out{};
                std::array<float, 5> nomove_cl{};

                for (int r = 0; r < 21; ++r) {
                    const float w_norm = static_cast<float>(dcfn_detail::ROLLS_21[r].weight) * (1.0f / 36.0f);
                    if (st.roll_no_moves[r]) {
                        if (!have_nomove) {
                            const auto opp_cd = evaluate_cube_1ply(flip(st.board), st.exp_aci[s], true);
                            nomove_out = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
                            if (do_cl && opp_cd.has_cubeless) {
                                nomove_cl = dcfn_detail::flip_cubeless_probs(opp_cd.probs);
                            }
                            have_nomove = true;
                        }
                        for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc.p[k] += w_norm * nomove_out.p[k];
                        if (do_cl) for (int k = 0; k < 5; ++k) acc_cl[k] += w_norm * nomove_cl[k];
                        if (details) {
                            details->board[s][r] = st.board;
                            details->probs[s][r] = nomove_cl;
                        }
                        continue;
                    }
                    const int32_t uid = st.roll_pick_uid[r][s];
                    if (!uid_memo_done[static_cast<size_t>(uid)]) {
                        const int aw = st.uniq_award[static_cast<size_t>(uid)];
                        if (aw != 0) {
                            const CubeInfo& o_ci = st.slot_ci[sl];
                            CubefulOutcomes opp_o{};
                            if (st.uniq_over[static_cast<size_t>(uid)] || !can_double(o_ci)) {
                                opp_o = dcfn_detail::terminal_award_outcomes(aw, o_ci);
                            } else {
                                CubeInfo tk = o_ci;
                                tk.cube_value = 2 * o_ci.cube_value;
                                tk.owner = CubeOwner::OPPONENT;
                                const auto o1 = dcfn_detail::terminal_award_outcomes(aw, o_ci);
                                const auto o2 = dcfn_detail::terminal_award_outcomes(aw, tk);
                                opp_o = dcfn_detail::combine_nd_take_direct(
                                    dcfn_detail::award_equity_norm(aw, o_ci),
                                    dcfn_detail::award_equity_norm(aw, tk),
                                    o_ci, std::numeric_limits<float>::infinity(), &o1, &o2).outcomes_optimal;
                            }
                            uid_memo_out[static_cast<size_t>(uid)] = dcfn_detail::flip_outcomes(opp_o);
                            if (do_cl) {
                                uid_memo_cl[static_cast<size_t>(uid)] = dcfn_detail::flip_cubeless_probs(
                                    dcfn_detail::terminal_cubeless_probs(aw));
                            }
                        } else {
                            std::array<float, 5> opp_cl{};
                            CubefulOutcomes opp_o{};
                            const auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
                            auto& cctx = get_compiled_ctx_v6(st.slot_ci[sl], can_double(st.slot_ci[sl]));
                            eval_summary_v6(sum, cctx, st.slot_ci[sl], &opp_o);
                            if (do_cl) {
                                float dummy_cl_eq = 0.0f;
                                v6_.readout_cubeless5_from_summary(sum, opp_cl, dummy_cl_eq);
                            }
                            uid_memo_out[static_cast<size_t>(uid)] = dcfn_detail::flip_outcomes(opp_o);
                            if (do_cl) {
                                uid_memo_cl[static_cast<size_t>(uid)] = dcfn_detail::flip_cubeless_probs(opp_cl);
                            }
                        }
                        uid_memo_done[static_cast<size_t>(uid)] = 1;
                    }
                    const auto& mv_o = uid_memo_out[static_cast<size_t>(uid)];
                    for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc.p[k] += w_norm * mv_o.p[k];
                    if (do_cl) {
                        const auto& mv_c = uid_memo_cl[static_cast<size_t>(uid)];
                        if (details) details->probs[s][r] = mv_c;
                        for (int k = 0; k < 5; ++k) acc_cl[k] += w_norm * mv_c[k];
                    }
                if (details) details->board[s][r] = st.uniq_post[static_cast<size_t>(uid)];
                }
                out_outcomes[s] = acc;
                if (s == 0 && do_cl) {
                    dcfn_detail::clamp_cubeless_probs(acc_cl);
                    *out_cl = acc_cl;
                }
            }
        }
    }

    void collect_v45_child_subtrees(
        V45NodeState& st,
        std::vector<V45ChildSubtree>& tasks) const
    {
        auto add_or_find_task = [&](const Board& opp_b, const CubeInfo* sub_aci, int sub_n) -> int32_t {
            const uint64_t tkey = search_cache_key(opp_b, sub_aci, sub_n, st.plies - 1, false, st.specialist_root);
            for (size_t ti = 0; ti < tasks.size(); ++ti) {
                if (tasks[ti].key == tkey && tasks[ti].sub_cci == sub_n && tasks[ti].opp_b == opp_b) {
                    bool match = true;
                    for (int k = 0; k < sub_n; ++k) {
                        if (!same_cube_slot_ci(tasks[ti].sub_aci[k], sub_aci[k])) { match = false; break; }
                    }
                    if (match) return static_cast<int32_t>(ti);
                }
            }
            auto& nt = tasks.emplace_back();
            nt.opp_b = opp_b;
            nt.sub_cci = sub_n;
            nt.key = tkey;
            for (int k = 0; k < sub_n; ++k) nt.sub_aci[k] = sub_aci[k];
            if (sub_n <= 16 && probe_shared_tt(tkey, st.cur_gen, opp_b, st.plies - 1, sub_n, nt.res)) {
                nt.done = true;
            }
            return static_cast<int32_t>(tasks.size() - 1);
        };

        st.no_moves_task = -1;
        if (st.any_no_moves) {
            st.no_moves_task = add_or_find_task(flip(st.board), st.exp_aci, st.exp_cci);
        }

        for (int r = 0; r < 21; ++r) {
            if (st.roll_no_moves[r]) continue;
            bool done_s[SLOT_COUNT]{};
            for (int s = 0; s < st.exp_cci; ++s) {
                if (done_s[s] || st.exp_aci[s].cube_value <= 0) {
                    if (st.exp_aci[s].cube_value <= 0) st.roll_slot_task[r][s] = -1;
                    continue;
                }
                const int32_t pk = st.roll_pick_uid[r][s];
                if (pk < 0 || st.uniq_over[static_cast<size_t>(pk)]) {
                    st.roll_slot_task[r][s] = -1;
                    done_s[s] = true;
                    continue;
                }
                CubeInfo sub_aci[SLOT_COUNT];
                int sub_slots[SLOT_COUNT];
                int sub_n = 0;
                for (int t = s; t < st.exp_cci; ++t) {
                    if (!done_s[t] && st.exp_aci[t].cube_value > 0 && st.roll_pick_uid[r][t] == pk) {
                        sub_aci[sub_n] = st.exp_aci[t];
                        sub_slots[sub_n] = t;
                        ++sub_n;
                        done_s[t] = true;
                    }
                }
                const int32_t tid = add_or_find_task(flip(st.uniq_post[static_cast<size_t>(pk)]), sub_aci, sub_n);
                for (int k = 0; k < sub_n; ++k) {
                    st.roll_slot_task[r][sub_slots[k]] = tid;
                    st.roll_slot_subidx[r][sub_slots[k]] = static_cast<int8_t>(k);
                }
            }
        }
    }

    // Rank with the checker network, then resolve the next player's cube
    // options explicitly. Classic backgames (25..28) reuse the same network.
    // Containment and snake (29..32) have dedicated absolute-value heads.
    // Keep the checker values for massive backgames (33/34) where replacing
    // them increased PR. These indices are specific to the v6.3 model.
    bool use_cube_horizon_v6(int spec) const {
        return v6_.has_deep_cube_v63 && spec >= 25 && spec <= 32;
    }

    bool prepare_cube_horizon_v6(const Board& post, dcfn_v6::BoardSummaryV6& sum) const {
        if (sum.spec_id >= v6_.n_specs) return true;  // Already converted for another slot.
        if (!use_cube_horizon_v6(sum.spec_id)) return false;
        if (sum.spec_id >= 29)
            v6_.encode_single_board_summary(flip(post), post, sum, -1, /*use_deep_cube=*/true);
        return true;
    }

    void finish_v45_node(
        V45NodeState& st,
        const V45ChildSubtree* tasks,
        float* out_vals, DirectRollDetails* details = nullptr) const
    {
        if (st.tt_hit) {
            std::memcpy(out_vals, st.cached_vals, static_cast<size_t>(st.cci) * sizeof(float));
            return;
        }

        const int n_uniq = static_cast<int>(st.uniq_post.size());
        const bool leaf_level = (st.plies - 1 <= 1);
        float sum_cf[SLOT_COUNT]{};

        struct DummyStem {
            alignas(32) float cont_stem[1024], cont_inp[160];
            alignas(32) float race_stem[1024], race_inp[160];
            bool has_cont = false, has_race = false;
        };
        float nomove_leaf_cf[SLOT_COUNT]{};
        bool have_nomove_leaf = false;

        for (int r = 0; r < 21; ++r) {
            const float w = static_cast<float>(dcfn_detail::ROLLS_21[r].weight);
            if (st.roll_no_moves[r]) {
                if (leaf_level) {
                    if (!have_nomove_leaf) {
                        DummyStem ds{};
                        eval_leaf_slots(st.board, flip(st.board), st.exp_aci, st.exp_cci, -1, ds, nomove_leaf_cf);
                        have_nomove_leaf = true;
                    }
                    for (int s = 0; s < st.exp_cci; ++s) {
                        if (st.exp_aci[s].cube_value <= 0) continue;
                        sum_cf[s] += w * (st.is_money ? -nomove_leaf_cf[s] : (1.0f - nomove_leaf_cf[s]));
                        if (details) details->value[s][r] = (st.is_money ? -nomove_leaf_cf[s] : (1.0f - nomove_leaf_cf[s]));
                    }
                } else {
                    const auto& tk = tasks[st.no_moves_task];
                    for (int s = 0; s < st.exp_cci; ++s) {
                        if (st.exp_aci[s].cube_value <= 0) continue;
                        sum_cf[s] += w * (st.is_money ? -tk.res[s] : (1.0f - tk.res[s]));
                        if (details) details->value[s][r] = (st.is_money ? -tk.res[s] : (1.0f - tk.res[s]));
                    }
                }
                continue;
            }

            for (int s = 0; s < st.exp_cci; ++s) {
                const int sl = st.canon_sl[s];
                if (sl < 0) continue;
                const int32_t uid = st.roll_pick_uid[r][s];
                float roll_val = 0.0f;
                if (st.uniq_over[static_cast<size_t>(uid)]) {
                    roll_val = award_to_tree_val(st.uniq_award[static_cast<size_t>(uid)], st.exp_aci[s]);
                } else if (leaf_level) {
                    const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                    constexpr uint8_t calibrated = 3;
                    if (!st.uniq_award[uid] && st.slot_uid_done[gidx] != calibrated) {
                        auto& sum = st.v6_summaries[uid];
                        // Picks are final for all rolls and cube slots. Reuse one
                        // cube summary per selected board and one value per slot.
                        if (prepare_cube_horizon_v6(st.uniq_post[uid], sum)) {
                            st.slot_uid_eq[gidx] = -eval_cube_from_summary_v6(
                                sum, st.slot_ci[sl], false).optimal_equity;
                            st.slot_uid_done[gidx] = calibrated;
                        }
                    }
                    roll_val = branch_eq_to_tree_val(-st.slot_uid_eq[gidx], st.exp_aci[s]);
                } else {
                    const int32_t tid = st.roll_slot_task[r][s];
                    const int sub_k = st.roll_slot_subidx[r][s];
                    roll_val = tasks[tid].res[sub_k];
                }
                sum_cf[s] += w * (st.is_money ? -roll_val : (1.0f - roll_val));
                if (details) details->value[s][r] = (st.is_money ? -roll_val : (1.0f - roll_val));
            }
        }

        CubeInfo uninv_aci[SLOT_COUNT];
        for (int s = 0; s < st.exp_cci; ++s) {
            sum_cf[s] *= (1.0f / 36.0f);
            if (st.exp_aci[s].cube_value > 0) uninv_aci[s] = flip_cube_perspective(st.exp_aci[s]);
            else uninv_aci[s].cube_value = -1;
        }

        if (st.is_root_fixed) {
            for (int i = 0; i < st.cci; ++i) out_vals[i] = sum_cf[i];
        } else {
            int next_bev = 2 * st.cci;
            for (int i = 0; i < st.cci; ++i) {
                const int nd_i = 2 * i;
                const int dt_i = 2 * i + 1;
                const float nd = sum_cf[nd_i];
                const CubeInfo& c_here = uninv_aci[nd_i];
                const bool has_bev = (uninv_aci[dt_i].cube_value > 0 && c_here.is_money() && c_here.max_cube_value > 0 && can_beaver(c_here));
                const int bev_i = has_bev ? next_bev++ : -1;
                if (uninv_aci[dt_i].cube_value <= 0) {
                    out_vals[i] = nd;
                    continue;
                }
                float dt = sum_cf[dt_i];
                float dp = 1.0f;
                if (c_here.is_money()) {
                    const float scale = (c_here.max_cube_value == 0 && can_beaver(c_here) && dt < 0.0f) ? 4.0f : 2.0f;
                    dt *= scale;
                    if (bev_i >= 0 && 4.0f * sum_cf[bev_i] < dt) dt = 4.0f * sum_cf[bev_i];
                    dp = 1.0f;
                } else {
                    dp = dp_mwc(c_here.match.away1, c_here.match.away2, c_here.cube_value, c_here.match.is_crawford);
                }
                if (dt >= nd && dp >= nd) {
                    out_vals[i] = (dt > dp) ? dp : dt;
                } else {
                    out_vals[i] = nd;
                }
            }
        }

        if (st.can_memo) {
            store_shared_tt(st.tt_key, st.cur_gen, st.board, st.plies, st.cci, out_vals);
        }
    }

    // Dedicated 2-ply evaluator for DCFN v6. Route each child separately.
    //   - Global LPT shard scheduling via `multipy_parallel_run` across all roots (`for b in 0..bpr: for m in 0..n_roots`)
    //     so heavy doubles start immediately on all P-cores and light non-doubles balance the tail.
    //   - 2048-slot 64-byte (1 cache line) lock-free cross-thread seqlock endpoint memo table deduplicating
    //     the ~42% cross-roll identical post-move boards across all 16 threads with zero memset overhead.
    void eval_cube_2ply_multi_roots_v6(
        const Board* root_boards,
        int n_roots,
        const CubeInfo& roller_ci,
        bool with_outcomes,
        int n_threads,
        DirectCubeDecision* out_cds, DirectRollDetails* details = nullptr) const
    {
        CubeInfo branches[3];
        CubeInfo opp_br[3];
        int cci = 1;
        branches[0] = roller_ci;
        opp_br[0] = flip_cube_perspective(roller_ci);
        const bool legal = can_double(roller_ci);
        bool has_cap_bev = false;
        if (legal) {
            CubeInfo tk = roller_ci;
            tk.cube_value = 2 * roller_ci.cube_value;
            tk.owner = CubeOwner::OPPONENT;
            opp_br[cci] = flip_cube_perspective(tk);
            branches[cci++] = tk;
            if (roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci)) {
                CubeInfo bv = roller_ci;
                bv.cube_value = 4 * roller_ci.cube_value;
                bv.owner = CubeOwner::OPPONENT;
                opp_br[cci] = flip_cube_perspective(bv);
                branches[cci++] = bv;
                has_cap_bev = true;
            }
        }

        const bool is_money = roller_ci.is_money();
        const bool want_cl = with_outcomes && v6_.has_cubeless6;
        const bool allow_bif = (bif_policy_ >= 1) && (cci > 1);
        const int n_out_br = with_outcomes ? cci : 0;

        struct RootBaseV6 {
            Board board{};
            Board par_opp_b{};
            bool pre_race = false;
            int base_front = 0;
            int root_regime20 = -1;
            int par_stem_id = 0;
            int par_bo4[4]{};
            alignas(64) float par_g51[dcfn_v6::MAX_GLOB_DIM]{};
            alignas(64) float p0_base[dcfn_v6::MAX_S2]{};
        };
        static thread_local std::vector<RootBaseV6> tls_rbase;
        if (static_cast<int>(tls_rbase.size()) < n_roots) {
            tls_rbase.resize(static_cast<size_t>(std::max(8, n_roots)));
        }
        RootBaseV6* rbase = tls_rbase.data();
        for (int m = 0; m < n_roots; ++m) {
            auto& rb = rbase[m];
            rb.board = root_boards[m];
            rb.par_opp_b = flip(rb.board);
            rb.base_front = 0;
            rb.root_regime20 = -1;
            const int par_spec = v6_.classify_board_v6(
                rb.par_opp_b, rb.board, rb.pre_race, rb.par_g51,
                nullptr, nullptr, nullptr, 0, &rb.base_front, -1, &rb.root_regime20);
            if (!rb.pre_race) {
                rb.par_stem_id = v6_.cont_stem_for_spec(par_spec);
                v6_.cont_stems[static_cast<size_t>(rb.par_stem_id)].compute_preact(rb.board, rb.par_g51, rb.p0_base, rb.par_bo4);
            } else {
                rb.par_stem_id = v6_.race_stem_for_spec(par_spec);
                v6_.race_stems[static_cast<size_t>(rb.par_stem_id)].compute_preact(rb.board, rb.par_g51, rb.p0_base, rb.par_bo4);
            }
        }

        // LPT roll order: 6 doubles [0..5] followed by 15 non-doubles [6..20]
        static constexpr int LPT_ROLLS_21[21] = {
            0, 2, 5, 9, 14, 20,
            1, 3, 4, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19
        };
        static constexpr int MOVE_PF_THRESH_2P = 16;
        static constexpr int MOVE_PF_KEEP_2P   = 15;

        struct alignas(64) FastEpMemoSlot2P {
            std::atomic<uint64_t> seq{0};
            uint64_t tag = 0;
            float eq_br[3]{};
            int16_t aw = 0;
            uint8_t is_ov = 0;
            bool cube_horizon = false;
            int8_t pb8[26]{};
        };
        static_assert(sizeof(FastEpMemoSlot2P) == 64, "FastEpMemoSlot2P must fit in one 64B cache line");
        static constexpr size_t SHARED_EP_MEMO_SZ = 2048;
        static FastEpMemoSlot2P shared_ep_memo[SHARED_EP_MEMO_SZ];
        static std::atomic<uint64_t> g_2p_call_gen{1};
        const uint64_t call_id = g_2p_call_gen.fetch_add(1, std::memory_order_relaxed);

        const int eff_threads = (n_threads <= 0)
            ? std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
            : n_threads;

        const int bpr = (eff_threads <= 1) ? 1 : ((n_roots == 1) ? 21 : ((n_roots == 2) ? 11 : 7));
        const int n_bundles = n_roots * bpr;

        struct Bundle2PV6 {
            int root_idx = 0;
            int n_rolls = 0;
            int rolls[21]{};
            float sum_cf[3]{};
            CubefulOutcomes acc_out[3]{};
            std::array<float, 5> acc_cl{};
        };
        static thread_local std::vector<Bundle2PV6> tls_bundles;
        if (static_cast<int>(tls_bundles.size()) < n_bundles) {
            tls_bundles.resize(static_cast<size_t>(std::max(16, n_bundles)));
        }
        Bundle2PV6* bundles_ptr = tls_bundles.data();

        // Global LPT shard layout: bundle index `b * n_roots + m` puts heavy double bundles across ALL roots first!
        for (int b = 0; b < bpr; ++b) {
            for (int m = 0; m < n_roots; ++m) {
                auto& bd = bundles_ptr[b * n_roots + m];
                bd.root_idx = m;
                bd.n_rolls = 0;
                bd.sum_cf[0] = bd.sum_cf[1] = bd.sum_cf[2] = 0.0f;
                if (with_outcomes) {
                    bd.acc_out[0] = CubefulOutcomes{};
                    bd.acc_out[1] = CubefulOutcomes{};
                    bd.acc_out[2] = CubefulOutcomes{};
                    bd.acc_cl = {};
                }
                if (bpr == 1) {
                    for (int ord = 0; ord < 21; ++ord) bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[ord];
                } else if (bpr == 21) {
                    bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[b];
                } else if (bpr == 11) {
                    if (b < 6) {
                        bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[b];
                    } else {
                        const int nb = b - 6;
                        bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[6 + nb];
                        bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[11 + nb];
                        bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[16 + nb];
                    }
                } else { // bpr == 7: 3 double-pairs [0..2] + 4 non-double groups [3..6]
                    if (b < 3) {
                        bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[b];
                        bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[5 - b];
                    } else {
                        for (int idx = 6 + (b - 3); idx < 21; idx += 4) {
                            bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[idx];
                        }
                    }
                }
            }
        }

        const bool use_shared_memo = (n_roots > 1) && (bpr > 1);
        auto run_bundle = [&](int bi) {
            Bundle2PV6& bd = bundles_ptr[bi];
            const int root_m = bd.root_idx;
            const RootBaseV6& rb = rbase[root_m];
            const float* rb_aux80 = (!rb.pre_race) ? (rb.par_g51 + 7) : nullptr;
            const uint64_t root_tag = (call_id << 8) | static_cast<uint64_t>(root_m & 255);
            const uint64_t root_salt = static_cast<uint64_t>(root_m) * 0x9E3779B97F4A7C15ULL;

            struct LocUniq {
                Board pb{};
                int16_t aw = 0;
                uint8_t is_ov = 0;
                uint8_t has_sum = 0;
                bool cube_horizon = false;
                int32_t live_k = -1;
                float eq_br[3]{};
            };
            static thread_local std::vector<Board> loc_raw;
            static thread_local std::vector<LocUniq> loc_uniq;
            static thread_local std::vector<int32_t> loc_live_uids;
            static thread_local std::vector<uint64_t> loc_live_hk;
            static thread_local std::vector<float> loc_h0;
            static thread_local std::vector<dcfn_v6::BoardSummaryV6> loc_live_sum;
            static thread_local std::vector<int32_t> roll_uids[21];

            if (loc_raw.capacity() < 64) loc_raw.reserve(64);
            loc_uniq.clear();
            loc_live_uids.clear();
            loc_live_hk.clear();

            static constexpr size_t DEDUP_SZ = 512;
            uint64_t ht_key[DEDUP_SZ]{};
            int32_t ht_uid[DEDUP_SZ];

            for (int ri = 0; ri < bd.n_rolls; ++ri) {
                const int r = bd.rolls[ri];
                const auto& rl = dcfn_detail::ROLLS_21[r];
                auto& ru = roll_uids[ri];
                ru.clear();

                loc_raw.clear();
                possible_boards_unsorted(rb.board, rl.d1, rl.d2, loc_raw);
                const int n_raw = static_cast<int>(loc_raw.size());
                if (n_raw == 0) continue;

                Board pf_buf[MOVE_PF_KEEP_2P];
                const Board* eval_ptr = loc_raw.data();
                int nc = n_raw;
                if (!rb.pre_race && rb.root_regime20 < 13 && n_raw > MOVE_PF_THRESH_2P) {
                    auto* sc_pf = dcfn_detail::filter_scores(n_raw);
                    const int n_sc = n_raw;
                    for (int c = 0; c < n_sc; ++c) {
                        const double peq = PubEval::score_candidate(loc_raw[static_cast<size_t>(c)], false);
                        sc_pf[c] = {-peq, c};
                    }
                    nc = std::min(MOVE_PF_KEEP_2P, n_sc);
                    std::partial_sort(sc_pf, sc_pf + nc, sc_pf + n_sc);
                    for (int k = 0; k < nc; ++k) pf_buf[k] = loc_raw[static_cast<size_t>(sc_pf[k].second)];
                    eval_ptr = pf_buf;
                }

                for (int c = 0; c < nc; ++c) {
                    const Board& pb = eval_ptr[c];
                    const uint64_t hk = dcfn_detail::hash_board26_fast(pb);
                    size_t idx = static_cast<size_t>(hk) & (DEDUP_SZ - 1u);
                    int32_t hit = -1;
                    while (ht_key[idx] != 0ULL) {
                        if (ht_key[idx] == hk && loc_uniq[static_cast<size_t>(ht_uid[idx])].pb == pb) {
                            hit = ht_uid[idx];
                            break;
                        }
                        idx = (idx + 1u) & (DEDUP_SZ - 1u);
                    }
                    if (hit >= 0) {
                        ru.push_back(hit);
                        continue;
                    }

                    const int32_t uid = static_cast<int32_t>(loc_uniq.size());
                    if (uid < 384) {
                        ht_key[idx] = hk;
                        ht_uid[idx] = uid;
                    }
                    loc_uniq.emplace_back();
                    auto& u = loc_uniq.back();
                    u.pb = pb;

                    // Probe cross-thread memo table.
                    if (use_shared_memo) {
                        auto& mslot = shared_ep_memo[static_cast<size_t>(hk ^ root_salt) & (SHARED_EP_MEMO_SZ - 1u)];
                        const uint64_t s1 = dcfn_detail::claim_read(mslot.seq);
                        if (s1) {
                            const uint64_t t_read = mslot.tag;
                            const float e0 = mslot.eq_br[0], e1 = mslot.eq_br[1], e2 = mslot.eq_br[2];
                            const int16_t aw_read = mslot.aw;
                            const uint8_t ov_read = mslot.is_ov;
                            const bool cube_horizon = mslot.cube_horizon;
                            int8_t pb_read[26];
                            std::memcpy(pb_read, mslot.pb8, 26);
                            mslot.seq.store(s1, std::memory_order_release);
                            if (t_read == root_tag) {
                                bool same_b = true;
                                for (int q = 0; q < 26; ++q) {
                                    if (pb_read[q] != static_cast<int8_t>(pb[q])) { same_b = false; break; }
                                }
                                if (same_b) {
                                    u.aw = aw_read;
                                    u.is_ov = ov_read;
                                    u.cube_horizon = !aw_read && cube_horizon;
                                    u.has_sum = 0;
                                    u.live_k = -1;
                                    u.eq_br[0] = e0;
                                    u.eq_br[1] = e1;
                                    u.eq_br[2] = e2;
                                    ru.push_back(uid);
                                    continue;
                                }
                            }
                        }
                    }

                    const Board ob = flip(pb);
                    const GameResult over = check_game_over(ob);
                    const bool is_ov = (over != GameResult::NOT_OVER);
                    int aw = static_cast<int>(over);
                    if (!aw) aw = ridge_detail::certain_next_award(ob, player_borne_off(ob));
                    u.aw = static_cast<int16_t>(aw);
                    u.is_ov = is_ov ? 1u : 0u;
                    if (aw != 0) {
                        for (int b = 0; b < cci; ++b) {
                            const CubeInfo& oci = opp_br[b];
                            if (is_ov || !can_double(oci)) {
                                u.eq_br[b] = -dcfn_detail::award_equity_norm(aw, oci);
                            } else {
                                CubeInfo tk = oci;
                                tk.cube_value = 2 * oci.cube_value;
                                tk.owner = CubeOwner::OPPONENT;
                                u.eq_br[b] = -dcfn_detail::combine_nd_take_direct(
                                    dcfn_detail::award_equity_norm(aw, oci),
                                    dcfn_detail::award_equity_norm(aw, tk),
                                    oci).optimal_equity;
                            }
                        }
                        if (use_shared_memo) {
                            auto& mslot = shared_ep_memo[static_cast<size_t>(hk ^ root_salt) & (SHARED_EP_MEMO_SZ - 1u)];
                            uint64_t cur = mslot.seq.load(std::memory_order_relaxed);
                            if ((cur & 1ULL) == 0ULL &&
                                mslot.seq.compare_exchange_strong(cur, cur + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed))
                            {
                                mslot.tag = root_tag;
                                for (int b = 0; b < cci; ++b) mslot.eq_br[b] = u.eq_br[b];
                                mslot.aw = u.aw;
                                mslot.is_ov = u.is_ov;
                                mslot.cube_horizon = false;
                                for (int q = 0; q < 26; ++q) mslot.pb8[q] = static_cast<int8_t>(pb[q]);
                                mslot.seq.store(cur + 2ULL, std::memory_order_release);
                            }
                        }
                    } else {
                        const size_t k_live = loc_live_uids.size();
                        if (loc_live_sum.size() <= k_live) {
                            const size_t cap = std::max<size_t>(64u, k_live + 64u);
                            loc_live_sum.resize(cap);
                            loc_h0.resize(cap * dcfn_v6::MAX_S);
                        }
                        auto& lsum = loc_live_sum[k_live];
                        bool cf = false;
                        alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                        lsum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
                            ob, pb, cf, g51, &lsum.limits,
                            rb_aux80 ? &rb.board : nullptr, rb_aux80, rb.base_front,
                            nullptr, -1));
                        std::memcpy(lsum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                        float* h0_dst = loc_h0.data() + k_live * dcfn_v6::MAX_S;
                        if (cf) {
                            const int r_sid = v6_.race_stem_for_spec(lsum.spec_id);
                            if (rb.pre_race && r_sid == rb.par_stem_id) {
                                v6_.race_stems[static_cast<size_t>(r_sid)].apply_full_delta_to_h0(rb.board, rb.par_bo4, rb.par_g51, pb, g51, rb.p0_base, h0_dst);
                            } else {
                                v6_.race_stems[static_cast<size_t>(r_sid)].compute_h0_direct(pb, g51, h0_dst);
                            }
                        } else {
                            const int c_sid = v6_.cont_stem_for_spec(lsum.spec_id);
                            if (!rb.pre_race && c_sid == rb.par_stem_id) {
                                v6_.cont_stems[static_cast<size_t>(c_sid)].apply_full_delta_to_h0(rb.board, rb.par_bo4, rb.par_g51, pb, g51, rb.p0_base, h0_dst);
                            } else {
                                v6_.cont_stems[static_cast<size_t>(c_sid)].compute_h0_direct(pb, g51, h0_dst);
                            }
                        }
                        u.has_sum = 1;
                        u.live_k = static_cast<int32_t>(k_live);
                        loc_live_uids.push_back(uid);
                        loc_live_hk.push_back(hk);
                    }
                    ru.push_back(uid);
                }
            }

            dcfn_v6::CompiledCtxV6* cctx_br[3]{};
            for (int b = 0; b < cci; ++b) {
                cctx_br[b] = &get_compiled_ctx_v6(opp_br[b], can_double(opp_br[b]));
            }

            const int n_live = static_cast<int>(loc_live_uids.size());
            if (n_live > 0) {
                // The cubeless logits are read back from these summaries below
                // (readout_cubeless5_from_summary), so compute them whenever
                // probabilities are wanted; skipping them left the readout on an
                // empty buffer (a uniform 50/33/17 spread at 2-ply).
                run_v6_grouped_trunks(loc_h0.data(), n_live, nullptr, loc_live_sum.data(), /*need_cl6=*/want_cl);
                for (int k = 0; k < n_live; ++k) {
                    auto& u = loc_uniq[static_cast<size_t>(loc_live_uids[static_cast<size_t>(k)])];
                    const auto& lsum = loc_live_sum[static_cast<size_t>(k)];
                    u.cube_horizon = use_cube_horizon_v6(lsum.spec_id);
                    for (int b = 0; b < cci; ++b) {
                        const float raw_v = eval_summary_v6(lsum, *cctx_br[b], opp_br[b], nullptr);
                        const auto bnds = dcfn_detail::structural_bounds(lsum.limits, opp_br[b]);
                        u.eq_br[b] = -((bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v));
                    }
                    if (use_shared_memo) {
                        const uint64_t hk = loc_live_hk[static_cast<size_t>(k)];
                        auto& mslot = shared_ep_memo[static_cast<size_t>(hk ^ root_salt) & (SHARED_EP_MEMO_SZ - 1u)];
                        uint64_t cur = mslot.seq.load(std::memory_order_relaxed);
                        if ((cur & 1ULL) == 0ULL &&
                            mslot.seq.compare_exchange_strong(cur, cur + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed))
                        {
                            mslot.tag = root_tag;
                            for (int b = 0; b < cci; ++b) mslot.eq_br[b] = u.eq_br[b];
                            mslot.aw = 0;
                            mslot.is_ov = 0;
                            mslot.cube_horizon = u.cube_horizon;
                            for (int q = 0; q < 26; ++q) mslot.pb8[q] = static_cast<int8_t>(u.pb[q]);
                            mslot.seq.store(cur + 2ULL, std::memory_order_release);
                        }
                    }
                }
            }

            bool have_nomove = false;
            DirectCubeDecision nomove_cd[3]{};
            for (int ri = 0; ri < bd.n_rolls; ++ri) {
                const int r = bd.rolls[ri];
                const float w = static_cast<float>(dcfn_detail::ROLLS_21[r].weight);
                const float w_norm = w * (1.0f / 36.0f);
                const auto& ru = roll_uids[ri];
                const size_t nc = ru.size();

                if (nc == 0) {
                    if (!have_nomove) {
                        for (int b = 0; b < cci; ++b) {
                            nomove_cd[b] = evaluate_cube_1ply(rb.par_opp_b, opp_br[b], with_outcomes && b < n_out_br);
                        }
                        have_nomove = true;
                    }
                    for (int b = 0; b < cci; ++b) {
                        const float rv = branch_eq_to_tree_val(nomove_cd[b].optimal_equity, opp_br[b]);
                        bd.sum_cf[b] += w * (is_money ? -rv : (1.0f - rv));
                        if (details) details->value[b][r] = (is_money ? -rv : (1.0f - rv));
                        if (with_outcomes && b < n_out_br) {
                            if (details) {
                                details->board[b][r] = rb.board;
                                details->probs[b][r] = dcfn_detail::flip_cubeless_probs(nomove_cd[b].probs);
                            }
                            const auto fo = dcfn_detail::flip_outcomes(nomove_cd[b].outcomes_optimal);
                            for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) bd.acc_out[b].p[q] += w_norm * fo.p[q];
                            if (b == 0 && want_cl && nomove_cd[0].has_cubeless) {
                                const auto fc = dcfn_detail::flip_cubeless_probs(nomove_cd[0].probs);
                                for (int q = 0; q < 5; ++q) bd.acc_cl[q] += w_norm * fc[q];
                            }
                        }
                    }
                    continue;
                }

                size_t prim_c = 0;
                if (nc > 1) {
                    float best_v = -1e30f;
                    for (size_t c = 0; c < nc; ++c) {
                        const float v = loc_uniq[static_cast<size_t>(ru[c])].eq_br[0];
                        if (v > best_v) { best_v = v; prim_c = c; }
                    }
                }
                int32_t pick_uid[3]{};
                pick_uid[0] = ru[prim_c];
                for (int b = 1; b < cci; ++b) {
                    if (!allow_bif || nc <= 1) {
                        pick_uid[b] = pick_uid[0];
                    } else {
                        float best_v = -1e30f;
                        float val_at_prim = -1e30f;
                        size_t sec_c = 0;
                        for (size_t c = 0; c < nc; ++c) {
                            const float v = loc_uniq[static_cast<size_t>(ru[c])].eq_br[b];
                            if (c == prim_c) val_at_prim = v;
                            if (v > best_v) { best_v = v; sec_c = c; }
                        }
                        if (bif_policy_ == 3 && sec_c != prim_c && (best_v - val_at_prim) < bif_margin_) {
                            sec_c = prim_c;
                        }
                        pick_uid[b] = ru[sec_c];
                    }
                }

                for (int b = 0; b < cci; ++b) {
                    const auto& u = loc_uniq[static_cast<size_t>(pick_uid[b])];
                    if (u.cube_horizon) {
                        const auto cd = eval_cube_1ply_v6(flip(u.pb), opp_br[b], with_outcomes);
                        const float rv = branch_eq_to_tree_val(cd.optimal_equity, opp_br[b]);
                        const float mv = is_money ? -rv : (1.0f - rv);
                        bd.sum_cf[b] += w * mv;
                        if (details) {
                            details->value[b][r] = mv;
                            details->board[b][r] = u.pb;
                            details->probs[b][r] = dcfn_detail::flip_cubeless_probs(cd.probs);
                        }
                        if (with_outcomes) {
                            const auto fo = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
                            for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) bd.acc_out[b].p[q] += w_norm * fo.p[q];
                            if (b == 0 && want_cl) {
                                const auto fc = dcfn_detail::flip_cubeless_probs(cd.probs);
                                for (int q = 0; q < 5; ++q) bd.acc_cl[q] += w_norm * fc[q];
                            }
                        }
                        continue;
                    }
                    const float rv = u.is_ov
                        ? award_to_tree_val(u.aw, opp_br[b])
                        : branch_eq_to_tree_val(-u.eq_br[b], opp_br[b]);
                    bd.sum_cf[b] += w * (is_money ? -rv : (1.0f - rv));
                    if (details) details->value[b][r] = (is_money ? -rv : (1.0f - rv));
                }

                for (int b = 0; b < n_out_br; ++b) {
                    auto& u = loc_uniq[static_cast<size_t>(pick_uid[b])];
                    if (u.cube_horizon) continue;
                    CubefulOutcomes opp_o{};
                    std::array<float, 5> opp_cl{};
                    if (details) details->board[b][r] = u.pb;
                    const bool do_cl = (b == 0 || details) && want_cl;
                    if (u.aw != 0) {
                        const CubeInfo& oci = opp_br[b];
                        if (u.is_ov || !can_double(oci)) {
                            opp_o = dcfn_detail::terminal_award_outcomes(u.aw, oci);
                        } else {
                            CubeInfo tk = oci;
                            tk.cube_value = 2 * oci.cube_value;
                            tk.owner = CubeOwner::OPPONENT;
                            const auto o1 = dcfn_detail::terminal_award_outcomes(u.aw, oci);
                            const auto o2 = dcfn_detail::terminal_award_outcomes(u.aw, tk);
                            opp_o = dcfn_detail::combine_nd_take_direct(
                                dcfn_detail::award_equity_norm(u.aw, oci),
                                dcfn_detail::award_equity_norm(u.aw, tk),
                                oci, std::numeric_limits<float>::infinity(), &o1, &o2).outcomes_optimal;
                        }
                        if (do_cl) opp_cl = dcfn_detail::terminal_cubeless_probs(u.aw);
                    } else {
                        dcfn_v6::BoardSummaryV6 tmp_sum{};
                        const dcfn_v6::BoardSummaryV6* sum_ptr = nullptr;
                        if (u.has_sum && u.live_k >= 0) {
                            sum_ptr = &loc_live_sum[static_cast<size_t>(u.live_k)];
                        } else {
                            v6_.encode_single_board_summary(flip(u.pb), u.pb, tmp_sum, -1);
                            sum_ptr = &tmp_sum;
                        }
                        eval_summary_v6(*sum_ptr, get_compiled_ctx_v6(opp_br[b], can_double(opp_br[b])),
                                        opp_br[b], &opp_o);
                        if (do_cl) {
                            float dummy_cl = 0.0f;
                            v6_.readout_cubeless5_from_summary(*sum_ptr, opp_cl, dummy_cl);
                        }
                    }
                    const auto mv_o = dcfn_detail::flip_outcomes(opp_o);
                    for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) bd.acc_out[b].p[q] += w_norm * mv_o.p[q];
                    if (do_cl) {
                        const auto mv_c = dcfn_detail::flip_cubeless_probs(opp_cl);
                        if (details) details->probs[b][r] = mv_c;
                        if (b == 0) for (int q = 0; q < 5; ++q) bd.acc_cl[q] += w_norm * mv_c[q];
                    }
                }
            }
        };

        const int max_workers = std::min({eff_threads, n_bundles, 16});
        if (max_workers > 1 && n_bundles > 1) {
            std::atomic<int> next_bi{0};
            multipy_parallel_run(max_workers, [&]() {
                for (int bi = next_bi.fetch_add(1, std::memory_order_relaxed);
                     bi < n_bundles;
                     bi = next_bi.fetch_add(1, std::memory_order_relaxed))
                {
                    run_bundle(bi);
                }
            });
        } else {
            for (int bi = 0; bi < n_bundles; ++bi) run_bundle(bi);
        }

        auto to_branch_eq = [&](float v, const CubeInfo& bc) -> float {
            if (is_money) return v;
            return mwc2eq(v, bc.match.away1, bc.match.away2, bc.cube_value, bc.match.is_crawford);
        };

        for (int m = 0; m < n_roots; ++m) {
            float vals[3]{};
            CubefulOutcomes o_br[3]{};
            for (int b = 0; b < n_out_br; ++b) {
                o_br[b].start_cube = std::max(1, branches[b].cube_value);
                o_br[b].start_owner = dcfn_detail::owner_to_code(branches[b].owner);
            }
            std::array<float, 5> cl_acc{};
            for (int b_idx = 0; b_idx < bpr; ++b_idx) {
                const auto& bd = bundles_ptr[b_idx * n_roots + m];
                for (int b = 0; b < cci; ++b) vals[b] += bd.sum_cf[b];
                for (int b = 0; b < n_out_br; ++b) {
                    for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) o_br[b].p[q] += bd.acc_out[b].p[q];
                }
                if (want_cl) {
                    for (int q = 0; q < 5; ++q) cl_acc[q] += bd.acc_cl[q];
                }
            }
            for (int b = 0; b < cci; ++b) vals[b] *= (1.0f / 36.0f);

            const float nd_eq = to_branch_eq(vals[0], branches[0]);
            if (!legal) {
                DirectCubeDecision cd{nd_eq, nd_eq, 1.0f, nd_eq, false, true, false, o_br[0], o_br[0], o_br[0]};
                if (want_cl) {
                    dcfn_detail::clamp_cubeless_probs(cl_acc);
                    cd.has_cubeless = true;
                    cd.probs = cl_acc;
                    cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_acc, roller_ci);
                }
                out_cds[m] = cd;
                continue;
            }
            const float tk_eq = to_branch_eq(vals[1], branches[1]);
            const float bev_eq = has_cap_bev ? (4.0f * to_branch_eq(vals[2], branches[2]))
                                             : std::numeric_limits<float>::infinity();
            auto cd = dcfn_detail::combine_nd_take_direct(
                nd_eq, tk_eq, roller_ci, bev_eq,
                with_outcomes ? &o_br[0] : nullptr,
                with_outcomes ? &o_br[1] : nullptr,
                with_outcomes && has_cap_bev ? &o_br[2] : nullptr);
            if (want_cl) {
                dcfn_detail::clamp_cubeless_probs(cl_acc);
                cd.has_cubeless = true;
                cd.probs = cl_acc;
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_acc, roller_ci);
            }
            out_cds[m] = cd;
        }
    }

    // Parallel multi-root N-ply evaluator (used by both evaluate_cube_nply (n_roots=1) and evaluate_checker_nply (n_roots=2..5))!
    // Uses persistent MultiPlyThreadPool at top level ONLY (strictly 1 level of parallelism -> 0 nested pool deadlocks!).
    void evaluate_cube_nply_multi_roots(
        const Board* root_boards,
        int n_roots,
        const CubeInfo& roller_ci,
        int n_plies,
        bool with_outcomes,
        int n_threads,
        DirectCubeDecision* out_cds, DirectRollDetails* details = nullptr,
        bool specialist_root = false) const
    {
        if (n_roots <= 0) return;
        if (n_plies == 2) {
            eval_cube_2ply_multi_roots_v6(root_boards, n_roots, roller_ci, with_outcomes, n_threads, out_cds, details);
            return;
        }

        CubeInfo branches[3];
        int cci = 1;
        branches[0] = roller_ci;
        const bool legal = can_double(roller_ci);
        bool has_cap_bev = false;
        if (legal) {
            CubeInfo tk = roller_ci;
            tk.cube_value = 2 * roller_ci.cube_value;
            tk.owner = CubeOwner::OPPONENT;
            branches[cci++] = tk;
            if (roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci)) {
                CubeInfo bv = roller_ci;
                bv.cube_value = 4 * roller_ci.cube_value;
                bv.owner = CubeOwner::OPPONENT;
                branches[cci++] = bv;
                has_cap_bev = true;
            }
        }

        const bool want_cl = with_outcomes && has_cubeless_head();
        const int eff_threads = (n_threads <= 0)
            ? std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
            : n_threads;

        static thread_local std::vector<V45NodeState> tls_multi_roots;
        if (static_cast<int>(tls_multi_roots.size()) < n_roots) {
            tls_multi_roots.resize(static_cast<size_t>(std::max(8, n_roots)));
        }
        V45NodeState* roots = tls_multi_roots.data();
        if (eff_threads > 1 && n_roots > 1) {
            multipy_cooperative_for(n_roots, std::min(eff_threads, n_roots), [&](int m) {
                init_v45_node(roots[static_cast<size_t>(m)], root_boards[m], branches, cci, n_plies,
                              /*is_root_fixed=*/true, with_outcomes, want_cl, specialist_root);
            });
        } else {
            for (int m = 0; m < n_roots; ++m) {
                init_v45_node(roots[static_cast<size_t>(m)], root_boards[m], branches, cci, n_plies,
                              /*is_root_fixed=*/true, with_outcomes, want_cl, specialist_root);
            }
        }

        const int uid_chunk = (n_plies <= 2) ? 16 : 24;

        struct UidChunkTask { int root_idx; int u0; int u1; };
        // Capture the submitting thread's buffers by reference. A worker
        // must not resolve a thread_local name against its own storage.
        static thread_local std::vector<UidChunkTask> tls_chunks;
        auto& chunk_tasks = tls_chunks;
        chunk_tasks.clear();
        chunk_tasks.reserve(static_cast<size_t>(n_roots * 16));
        for (int m = 0; m < n_roots; ++m) {
            if (roots[static_cast<size_t>(m)].tt_hit) continue;
            const int n_live = static_cast<int>(roots[static_cast<size_t>(m)].live_uids.size());
            for (int u0 = 0; u0 < n_live; u0 += uid_chunk) {
                chunk_tasks.push_back({m, u0, std::min(n_live, u0 + uid_chunk)});
            }
        }

        const int n_chunks = static_cast<int>(chunk_tasks.size());
        if (n_chunks > 0) {
            const int chunk_workers = (n_plies <= 2)
                ? std::min({eff_threads, n_chunks, 8})
                : std::min(eff_threads, n_chunks);
            if (chunk_workers > 1 && n_chunks > 1) {
                multipy_cooperative_for(n_chunks, chunk_workers, [&](int c) {
                    const auto& ct = chunk_tasks[static_cast<size_t>(c)];
                    eval_v45_live_chunk(roots[static_cast<size_t>(ct.root_idx)], ct.u0, ct.u1);
                });
            } else {
                for (const auto& ct : chunk_tasks) {
                    eval_v45_live_chunk(roots[static_cast<size_t>(ct.root_idx)], ct.u0, ct.u1);
                }
            }
        }

        std::vector<std::array<CubefulOutcomes, 3>> root_outs(with_outcomes ? n_roots : 0);
        std::vector<std::array<float, 5>> root_cls(want_cl ? n_roots : 0);
        for (int m = 0; m < n_roots; ++m) {
            if (roots[static_cast<size_t>(m)].tt_hit) continue;
            pick_and_outcomes_v45_node(
                roots[static_cast<size_t>(m)],
                with_outcomes ? root_outs[static_cast<size_t>(m)].data() : nullptr,
                want_cl ? &root_cls[static_cast<size_t>(m)] : nullptr, details);
        }

        static thread_local std::vector<V45ChildSubtree> tls_tasks;
        auto& child_tasks = tls_tasks;
        child_tasks.clear();
        if (n_plies >= 3) {
            child_tasks.reserve(static_cast<size_t>(n_roots * 21));
            for (int m = 0; m < n_roots; ++m) {
                if (roots[static_cast<size_t>(m)].tt_hit) continue;
                collect_v45_child_subtrees(roots[static_cast<size_t>(m)], child_tasks);
            }
            static thread_local std::vector<int> tls_pending;
            auto& pending_ids = tls_pending;
            pending_ids.clear();
            pending_ids.reserve(child_tasks.size());
            for (int ti = 0; ti < static_cast<int>(child_tasks.size()); ++ti) {
                if (!child_tasks[static_cast<size_t>(ti)].done) pending_ids.push_back(ti);
            }
            const int n_pend = static_cast<int>(pending_ids.size());
            if (n_pend > 0) {
                if (eff_threads > 1 && n_pend > 1) {
                    multipy_cooperative_for(n_pend, std::min(eff_threads, n_pend), [&](int idx) {
                        auto& tk = child_tasks[static_cast<size_t>(pending_ids[static_cast<size_t>(idx)])];
                        eval_nply_recursive(tk.opp_b, tk.sub_aci, tk.sub_cci, n_plies - 1, false, tk.res, 1, specialist_root);
                        tk.done = true;
                    });
                } else {
                    for (int idx = 0; idx < n_pend; ++idx) {
                        auto& tk = child_tasks[static_cast<size_t>(pending_ids[static_cast<size_t>(idx)])];
                        eval_nply_recursive(tk.opp_b, tk.sub_aci, tk.sub_cci, n_plies - 1, false, tk.res, 1, specialist_root);
                        tk.done = true;
                    }
                }
            }
        }

        const bool is_match = !roller_ci.is_money();
        auto to_branch_eq = [&](float v, const CubeInfo& bc) -> float {
            if (!is_match) return v;
            return mwc2eq(v, bc.match.away1, bc.match.away2, bc.cube_value, bc.match.is_crawford);
        };

        for (int m = 0; m < n_roots; ++m) {
            float vals[3]{};
            finish_v45_node(roots[static_cast<size_t>(m)], child_tasks.data(), vals, details);

            const float nd_eq = to_branch_eq(vals[0], branches[0]);
            static const CubefulOutcomes empty{};
            const auto& o_nd = with_outcomes ? root_outs[static_cast<size_t>(m)][0] : empty;
            if (!legal) {
                DirectCubeDecision cd{nd_eq, nd_eq, 1.0f, nd_eq, false, true, false, o_nd, o_nd, o_nd};
                if (want_cl) {
                    cd.has_cubeless = true;
                    cd.probs = root_cls[static_cast<size_t>(m)];
                    cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cd.probs, roller_ci);
                }
                out_cds[m] = cd;
                continue;
            }
            const float tk_eq = to_branch_eq(vals[1], branches[1]);
            const auto& o_tk = with_outcomes ? root_outs[static_cast<size_t>(m)][1] : empty;
            const float bev_eq = has_cap_bev ? (4.0f * to_branch_eq(vals[2], branches[2]))
                                             : std::numeric_limits<float>::infinity();
            auto cd = dcfn_detail::combine_nd_take_direct(
                nd_eq, tk_eq, roller_ci, bev_eq,
                with_outcomes ? &o_nd : nullptr,
                with_outcomes ? &o_tk : nullptr,
                with_outcomes && has_cap_bev ? &root_outs[static_cast<size_t>(m)][2] : nullptr);
            if (want_cl) {
                cd.has_cubeless = true;
                cd.probs = root_cls[static_cast<size_t>(m)];
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cd.probs, roller_ci);
            }
            out_cds[m] = cd;
        }
    }

    // Pure scalar-cubeful expectiminimax recursion (zero probabilities, lock-free shared TT!)
    void eval_nply_recursive(
        const Board& board,
        const CubeInfo* aci_in,
        int cci,
        int plies,
        bool is_root_fixed,
        float* out_vals,
        int depth_idx, bool specialist_root = false) const
    {
            // Only three active levels for 4P. Allocate scratch when a
            // worker actually visits that depth. Recursive calls must never
            // invalidate the parent's node or its pending task references.
            struct Scratch {
                V45NodeState state;
                std::vector<V45ChildSubtree> children;
            };
            static thread_local std::array<std::unique_ptr<Scratch>, 4> levels;
            std::unique_ptr<Scratch> overflow;
            auto& scratch = depth_idx < 4 ? levels[depth_idx] : overflow;
            if (!scratch) scratch = std::make_unique<Scratch>();
            auto& st = scratch->state;
            auto& ch = scratch->children;

            init_v45_node(st, board, aci_in, cci, plies, is_root_fixed, /*want_outcomes=*/false, /*want_cl=*/false, specialist_root);
            if (st.tt_hit) {
                std::memcpy(out_vals, st.cached_vals, static_cast<size_t>(cci) * sizeof(float));
                return;
            }
            const int n_live = static_cast<int>(st.live_uids.size());
            eval_v45_live_chunk(st, 0, n_live);
            pick_and_outcomes_v45_node(st, nullptr, nullptr);

            ch.clear();
            if (plies - 1 >= 2) {
                collect_v45_child_subtrees(st, ch);
                for (auto& tk : ch) {
                    if (!tk.done) {
                        eval_nply_recursive(tk.opp_b, tk.sub_aci, tk.sub_cci, plies - 1, false, tk.res, depth_idx + 1, specialist_root);
                        tk.done = true;
                    }
                }
            }
            finish_v45_node(st, ch.data(), out_vals);
    }

    template <typename StemBuf>
    void eval_leaf_slots(
        const Board& post_b,
        const Board& opp_b,
        const CubeInfo* exp_aci,
        int exp_cci,
        int /*parent_head*/,
        StemBuf& /*ds*/,
        float* out_cf) const
    {
        const int award = dcfn_detail::exact_board_award(opp_b);
        if (award != 0) {
            const bool over = (check_game_over(opp_b) != GameResult::NOT_OVER);
            for (int k = 0; k < exp_cci; ++k) {
                if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
                if (over) {
                    out_cf[k] = award_to_tree_val(award, exp_aci[k]);
                } else {
                    CubeInfo tk = exp_aci[k];
                    tk.cube_value = 2 * exp_aci[k].cube_value;
                    tk.owner = CubeOwner::OPPONENT;
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, exp_aci[k]),
                        dcfn_detail::award_equity_norm(award, tk),
                        exp_aci[k]);
                    out_cf[k] = branch_eq_to_tree_val(cd.optimal_equity, exp_aci[k]);
                }
            }
            return;
        }
        dcfn_v6::BoardSummaryV6 sum{};
        v6_.encode_single_board_summary(opp_b, post_b, sum);
        const bool cube_horizon = prepare_cube_horizon_v6(post_b, sum);
        for (int k = 0; k < exp_cci; ++k) {
            if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
            if (cube_horizon) {
                const auto cd = eval_cube_from_summary_v6(sum, exp_aci[k], false);
                out_cf[k] = branch_eq_to_tree_val(cd.optimal_equity, exp_aci[k]);
                continue;
            }
            auto& cctx = get_compiled_ctx_v6(exp_aci[k], can_double(exp_aci[k]));
            const float raw_v = eval_summary_v6(sum, cctx, exp_aci[k], nullptr);
            const auto bnds = dcfn_detail::structural_bounds(sum.limits, exp_aci[k]);
            const float opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
            out_cf[k] = branch_eq_to_tree_val(opp_opt, exp_aci[k]);
        }
    }

    bool pick_best_move_rollout(
        const Board& mover_board,
        int die1, int die2,
        const CubeInfo& mover_ci,
        int n_plies,
        Board& out_best_post) const
    {
        auto moves_1p = evaluate_checker_1ply(mover_board, die1, die2, mover_ci, /*with_outcomes=*/false);
        if (moves_1p.empty()) return false;
        if (n_plies <= 1 || moves_1p.size() == 1 || -moves_1p[1].equity_diff > 0.03f) {
            out_best_post = moves_1p[0].board;
            return true;
        }

        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        float eq2[2]{};
        Board live_opp[2];
        int live_slot[2];
        int n_live = 0;
        for (int i = 0; i < 2; ++i) {
            const Board opp_b = flip(moves_1p[static_cast<size_t>(i)].board);
            const int aw = dcfn_detail::exact_board_award(opp_b);
            if (aw != 0) {
                eq2[i] = -evaluate_cube_1ply(opp_b, opp_ci, /*with_outcomes=*/false).optimal_equity;
            } else {
                live_opp[n_live] = opp_b;
                live_slot[n_live] = i;
                ++n_live;
            }
        }
        if (n_live > 0) {
            DirectCubeDecision cds[2]{};
            evaluate_cube_nply_multi_roots(live_opp, n_live, opp_ci, n_plies, /*with_outcomes=*/false, /*n_threads=*/1, cds);
            for (int k = 0; k < n_live; ++k) {
                eq2[live_slot[k]] = -cds[k].optimal_equity;
            }
        }
        if (eq2[1] > eq2[0] || (eq2[1] == eq2[0] && moves_1p[1].board < moves_1p[0].board)) {
            out_best_post = moves_1p[1].board;
        } else {
            out_best_post = moves_1p[0].board;
        }
        return true;
    }

    // Zero-redundancy N-ply move picker when top-2 1P candidates and their equity gap are already known from VR!
    inline Board pick_best_move_from_top2(
        const Board& top0_pb,
        const Board& top1_pb,
        float gap01,
        const CubeInfo& mover_ci,
        int n_plies, float* scores = nullptr) const
    {
        if (n_plies <= 1 || gap01 > 0.03f) return top0_pb;
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        float eq2[2]{};
        Board live_opp[2];
        int live_slot[2];
        int n_live = 0;
        const Board cands[2] = {top0_pb, top1_pb};
        for (int i = 0; i < 2; ++i) {
            const Board opp_b = flip(cands[i]);
            const int aw = dcfn_detail::exact_board_award(opp_b);
            if (aw != 0) {
                eq2[i] = -evaluate_cube_1ply(opp_b, opp_ci, /*with_outcomes=*/false).optimal_equity;
            } else {
                live_opp[n_live] = opp_b;
                live_slot[n_live] = i;
                ++n_live;
            }
        }
        if (n_live > 0) {
            DirectCubeDecision cds[2]{};
            evaluate_cube_nply_multi_roots(live_opp, n_live, opp_ci, n_plies, /*with_outcomes=*/false, /*n_threads=*/1, cds);
            for (int k = 0; k < n_live; ++k) {
                eq2[live_slot[k]] = -cds[k].optimal_equity;
            }
        }
        if (scores) std::copy_n(eq2, 2, scores);
        return (eq2[1] > eq2[0] || (eq2[1] == eq2[0] && top1_pb < top0_pb)) ? top1_pb : top0_pb;
    }

    // A recording captures the selected 1P probabilities for the 21-roll
    // control variate and the alternatives for just the actual roll.
    struct RecordedFan {
        using Candidate = RolloutStrategy::RecordedCandidate;
        int actual;
        int legal = 0;
        std::array<float, 5> best[21]{};
        std::vector<Candidate> candidates;
    };

    // Multi-context DCFN v6 21-roll evaluator: computes the ~240 unique post-board summaries ONCE and reads out
    // up to 4 contexts (e.g. fused ND + DT VR, or fused ND + DT 2P leaf truncation!) + optional top-2 move handoff!
    template<bool Recording = false>
    void eval_v6_21rolls_multi_ctx(
        const Board& roller_b,
        const CubeInfo* cis,
        int n_ctx,
        int sel_ctx,
        float out_roll_eq21[][21],
        float* out_mean_eq,
        Board* out_top0_pb21 = nullptr,
        Board* out_top1_pb21 = nullptr,
        float* out_gap01_21 = nullptr,
        uint8_t* out_has_mv21 = nullptr, RecordedFan* fan = nullptr) const
    {
        if (n_ctx <= 0) return;
        const GameResult over0 = check_game_over(roller_b);
        if (over0 != GameResult::NOT_OVER) {
            for (int c = 0; c < n_ctx; ++c) {
                const float v = dcfn_detail::award_equity_norm(static_cast<int>(over0), cis[c]);
                if (out_roll_eq21) for (int r = 0; r < 21; ++r) out_roll_eq21[c][r] = v;
                if (out_mean_eq) out_mean_eq[c] = v;
            }
            if (out_has_mv21) std::memset(out_has_mv21, 0, 21);
            if (out_gap01_21) for (int r = 0; r < 21; ++r) out_gap01_21[r] = 1e9f;
            return;
        }

        CubeInfo opp_ci[4];
        bool opp_ica[4];
        for (int c = 0; c < n_ctx; ++c) {
            opp_ci[c] = flip_cube_perspective(cis[c]);
            opp_ica[c] = can_double(opp_ci[c]);
        }

        const Board par_opp_b = flip(roller_b);
        bool pre_race = false;
        int base_front = 0;
        int root_regime20 = -1;
        int par_bo4[4]{};
        alignas(64) float p0_base[dcfn_v6::MAX_S2];
        alignas(64) float par_g51[dcfn_v6::MAX_GLOB_DIM];
        const int par_spec = v6_.classify_board_v6(par_opp_b, roller_b, pre_race, par_g51, nullptr, nullptr, nullptr, 0, &base_front, -1, &root_regime20);
        const int par_stem_id = pre_race ? v6_.race_stem_for_spec(par_spec) : v6_.cont_stem_for_spec(par_spec);
        if (!pre_race) {
            v6_.cont_stems[static_cast<size_t>(par_stem_id)].compute_preact(roller_b, par_g51, p0_base, par_bo4);
        } else {
            v6_.race_stems[static_cast<size_t>(par_stem_id)].compute_preact(roller_b, par_g51, p0_base, par_bo4);
        }
        const float* base_aux80 = (!pre_race) ? (par_g51 + 7) : nullptr;

        struct RollUidRef { int8_t roll_idx; int16_t uid; };
        static thread_local std::vector<Board> tls_uniq_pb;
        static thread_local std::vector<std::array<float, 5>> tls_probs;
        static thread_local std::vector<RollUidRef> tls_refs;
        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<float> tls_eq;
        tls_uniq_pb.clear();
        tls_refs.clear();

        static constexpr size_t DEDUP_SZ = 1024;
        uint64_t ht_key[DEDUP_SZ]{};
        int16_t ht_uid[DEDUP_SZ];

        float best0_eq[4][21];
        for (int c = 0; c < n_ctx; ++c) {
            for (int r = 0; r < 21; ++r) best0_eq[c][r] = -1e30f;
        }
        float best1_eq[21];
        Board top0_pb[21]{};
        Board top1_pb[21]{};
        uint8_t has_mv[21]{};
        for (int r = 0; r < 21; ++r) best1_eq[r] = -1e30f;
        bool need_pass_eval = false;

        auto update_sel = [&](int r, float eq_c, const Board& pb) {
            const float b0 = best0_eq[sel_ctx][r];
            if (eq_c > b0 || (eq_c == b0 && pb < top0_pb[r])) {
                best1_eq[r] = b0;
                top1_pb[r] = top0_pb[r];
                best0_eq[sel_ctx][r] = eq_c;
                top0_pb[r] = pb;
            } else {
                const float b1 = best1_eq[r];
                if (eq_c > b1 || (eq_c == b1 && pb < top1_pb[r])) {
                    best1_eq[r] = eq_c;
                    top1_pb[r] = pb;
                }
            }
        };

        // Classic, containment, snake and massive backgames (13..19)
        // need the actual 1P score of every legal move before shortlisting.
        const bool backgame = root_regime20 >= 13;
        static constexpr int MOVE_PF_THRESH_RO = 16;
        static constexpr int MOVE_PF_KEEP_RO   = 15;

        for (int r = 0; r < 21; ++r) {
            const auto& rl = dcfn_detail::ROLLS_21[r];
            tls_cands.clear();
            possible_boards_unsorted(roller_b, rl.d1, rl.d2, tls_cands);
            const int n_raw = static_cast<int>(tls_cands.size());
            if constexpr (Recording) {
                if (r == fan->actual) fan->legal = std::max(1, n_raw);
            }
            if (n_raw == 0) {
                has_mv[r] = 0;
                need_pass_eval = true;
                continue;
            }
            has_mv[r] = 1;
            Board pf_buf[MOVE_PF_KEEP_RO];
            const Board* eval_ptr = tls_cands.data();
            int nc = n_raw;
            if (!backgame && n_raw > MOVE_PF_THRESH_RO) {
                auto* sc_pf = dcfn_detail::filter_scores(n_raw);
                const int n_sc = n_raw;
                for (int c = 0; c < n_sc; ++c) {
                    const double peq = PubEval::score_candidate(tls_cands[static_cast<size_t>(c)], pre_race);
                    sc_pf[c] = {-peq, c};
                }
                nc = std::min(MOVE_PF_KEEP_RO, n_sc);
                std::partial_sort(sc_pf, sc_pf + nc, sc_pf + n_sc);
                for (int k = 0; k < nc; ++k) pf_buf[k] = tls_cands[static_cast<size_t>(sc_pf[k].second)];
                eval_ptr = pf_buf;
            }
            for (int ci_idx = 0; ci_idx < nc; ++ci_idx) {
                const Board& pb = eval_ptr[ci_idx];
                const uint64_t hk = dcfn_detail::hash_board26_fast(pb);
                size_t idx = static_cast<size_t>(hk) & (DEDUP_SZ - 1u);
                int16_t hit_uid = -1;
                while (ht_key[idx] != 0ULL) {
                    if (ht_key[idx] == hk && tls_uniq_pb[static_cast<size_t>(ht_uid[idx])] == pb) {
                        hit_uid = ht_uid[idx];
                        break;
                    }
                    idx = (idx + 1u) & (DEDUP_SZ - 1u);
                }
                if (hit_uid >= 0) {
                    tls_refs.push_back({static_cast<int8_t>(r), hit_uid});
                    continue;
                }

                const Board ob = flip(pb);
                const GameResult gov = check_game_over(ob);
                int aw = static_cast<int>(gov);
                if (!aw) aw = ridge_detail::certain_next_award(ob, player_borne_off(ob));
                if (aw != 0) {
                    for (int c = 0; c < n_ctx; ++c) {
                        float eq_c = 0.0f;
                        if (gov != GameResult::NOT_OVER || !opp_ica[c]) {
                            eq_c = -dcfn_detail::award_equity_norm(aw, opp_ci[c]);
                        } else {
                            CubeInfo tk = opp_ci[c];
                            tk.cube_value = 2 * opp_ci[c].cube_value;
                            tk.owner = CubeOwner::OPPONENT;
                            eq_c = -dcfn_detail::combine_nd_take_direct(
                                dcfn_detail::award_equity_norm(aw, opp_ci[c]),
                                dcfn_detail::award_equity_norm(aw, tk),
                                opp_ci[c]).optimal_equity;
                        }
                        if (c == sel_ctx) {
                            update_sel(r, eq_c, pb);
                        if constexpr (Recording) {
                            const auto p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(aw));
                            if (top0_pb[r] == pb) fan->best[r] = p;
                            if (r == fan->actual) fan->candidates.push_back({pb, eq_c, p, 255});
                        }
                        } else if (eq_c > best0_eq[c][r]) {
                            best0_eq[c][r] = eq_c;
                        }
                    }
                    continue;
                }

                const size_t slot = tls_uniq_pb.size();
                const int16_t uid = static_cast<int16_t>(slot);
                if (slot < 768u) {
                    ht_key[idx] = hk;
                    ht_uid[idx] = uid;
                }
                tls_uniq_pb.push_back(pb);
                tls_refs.push_back({static_cast<int8_t>(r), uid});
            }
        }

        // Zero-copy L1-resident 32-board stack-tiled trunk + multi-context readout!
        // The fan also selects checker plays and can supply a 2P cube search.
        // Breaking an anchor or a prime can change specialists. Use the
        // resulting board's specialist before testing the top-two gap.
        const int n_uniq = static_cast<int>(tls_uniq_pb.size());
        if (n_uniq > 0) {
            if (static_cast<int>(tls_eq.size()) < n_uniq * n_ctx) {
                tls_eq.resize(static_cast<size_t>(std::max(64, n_uniq) * n_ctx));
            }
            if constexpr (Recording) tls_probs.resize(n_uniq);
            dcfn_v6::CompiledCtxV6* cctx_ptrs[4]{};
            for (int c = 0; c < n_ctx; ++c) cctx_ptrs[c] = &get_compiled_ctx_v6(opp_ci[c], opp_ica[c]);

            const int pin_arg = (!pre_race && !backgame) ? (100 + par_spec) : -1;
            alignas(64) float tile_h0[32 * dcfn_v6::MAX_S];
            alignas(64) dcfn_v6::BoardSummaryV6 tile_sum[32];
            for (int ts = 0; ts < n_uniq; ts += 32) {
                const int tc = std::min(32, n_uniq - ts);
                for (int i = 0; i < tc; ++i) {
                    const Board& pb = tls_uniq_pb[static_cast<size_t>(ts + i)];
                    const Board ob = flip(pb);
                    auto& sum = tile_sum[i];
                    bool cf = false;
                    alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
                        ob, pb, cf, g51, &sum.limits,
                        base_aux80 ? &roller_b : nullptr, base_aux80, base_front,
                        nullptr, pin_arg));
                    std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                    float* h0_dst = tile_h0 + static_cast<size_t>(i) * dcfn_v6::MAX_S;
                    if (cf) {
                        const int r_sid = v6_.race_stem_for_spec(sum.spec_id);
                        if (pre_race && r_sid == par_stem_id) {
                            v6_.race_stems[static_cast<size_t>(r_sid)].apply_full_delta_to_h0(roller_b, par_bo4, par_g51, pb, g51, p0_base, h0_dst);
                        } else {
                            v6_.race_stems[static_cast<size_t>(r_sid)].compute_h0_direct(pb, g51, h0_dst);
                        }
                    } else {
                        const int c_sid = v6_.cont_stem_for_spec(sum.spec_id);
                        if (c_sid == par_stem_id) {
                            v6_.cont_stems[static_cast<size_t>(par_stem_id)].apply_full_delta_to_h0(roller_b, par_bo4, par_g51, pb, g51, p0_base, h0_dst);
                        } else {
                            v6_.cont_stems[static_cast<size_t>(c_sid)].compute_h0_direct(pb, g51, h0_dst);
                        }
                    }
                }
                run_v6_grouped_trunks(tile_h0, tc, nullptr, tile_sum, /*need_cl6=*/Recording);
                if constexpr (Recording) {
                    for (int i = 0; i < tc; ++i) {
                        float unused;
                        std::array<float, 5> opp;
                        v6_.readout_cubeless5_from_summary(tile_sum[i], opp, unused);
                        tls_probs[ts + i] = dcfn_detail::flip_cubeless_probs(opp);
                    }
                }
                for (int c = 0; c < n_ctx; ++c) {
                    float* eq_dst = tls_eq.data() + static_cast<size_t>(c * n_uniq + ts);
                    for (int i = 0; i < tc; ++i) {
                        const auto& sum = tile_sum[i];
                        const float raw_v = eval_summary_v6(sum, *cctx_ptrs[c], opp_ci[c], nullptr);
                        const auto bnds = dcfn_detail::structural_bounds(sum.limits, opp_ci[c]);
                        const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
                        eq_dst[i] = -opp_v;
                    }
                }
            }
            for (int c = 0; c < n_ctx; ++c) {
                const float* eq_src = tls_eq.data() + static_cast<size_t>(c * n_uniq);
                if (c == sel_ctx) {
                    for (const auto& rf : tls_refs) {
                        const auto uid = static_cast<size_t>(rf.uid);
                        update_sel(rf.roll_idx, eq_src[uid], tls_uniq_pb[uid]);
                        if constexpr (Recording) {
                            if (top0_pb[rf.roll_idx] == tls_uniq_pb[uid]) fan->best[rf.roll_idx] = tls_probs[uid];
                            if (rf.roll_idx == fan->actual)
                                fan->candidates.push_back({tls_uniq_pb[uid], eq_src[uid], tls_probs[uid], 1});
                        }
                    }
                } else {
                    for (const auto& rf : tls_refs) {
                        const float eq_c = eq_src[static_cast<size_t>(rf.uid)];
                        if (eq_c > best0_eq[c][rf.roll_idx]) best0_eq[c][rf.roll_idx] = eq_c;
                    }
                }
            }
        }

        if (need_pass_eval) {
            dcfn_v6::BoardSummaryV6 pass_sum{};
            v6_.encode_single_board_summary(par_opp_b, roller_b, pass_sum, -1);
            for (int c = 0; c < n_ctx; ++c) {
                auto& cctx = get_compiled_ctx_v6(opp_ci[c], opp_ica[c]);
                const float raw_v = eval_summary_v6(pass_sum, cctx, opp_ci[c], nullptr);
                const auto bnds = dcfn_detail::structural_bounds(pass_sum.limits, opp_ci[c]);
                const float pass_eq = -((bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v));
                for (int r = 0; r < 21; ++r) {
                    if (!has_mv[r]) best0_eq[c][r] = pass_eq;
                    if constexpr (Recording) {
                        if (!has_mv[r]) {
                            float unused;
                            std::array<float, 5> opp;
                            v6_.readout_cubeless5_from_summary(pass_sum, opp, unused);
                            fan->best[r] = dcfn_detail::flip_cubeless_probs(opp);
                            if (r == fan->actual)
                                fan->candidates.push_back({roller_b, pass_eq, fan->best[r], 1});
                        }
                    }
                }
            }
        }

        for (int c = 0; c < n_ctx; ++c) {
            double mean_eq = 0.0;
            for (int r = 0; r < 21; ++r) {
                mean_eq += (static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0) * static_cast<double>(best0_eq[c][r]);
                if (out_roll_eq21) out_roll_eq21[c][r] = best0_eq[c][r];
            }
            if (out_mean_eq) out_mean_eq[c] = static_cast<float>(mean_eq);
        }
        if (sel_ctx >= 0) {
            for (int r = 0; r < 21; ++r) {
                if (out_top0_pb21) out_top0_pb21[r] = top0_pb[r];
                if (out_top1_pb21) out_top1_pb21[r] = top1_pb[r];
                if (out_gap01_21) out_gap01_21[r] = (best1_eq[r] > -1e20f) ? (best0_eq[sel_ctx][r] - best1_eq[r]) : 1e9f;
                if (out_has_mv21) out_has_mv21[r] = has_mv[r];
            }
        } else if (out_has_mv21) {
            std::memcpy(out_has_mv21, has_mv, 21);
        }
    }

    struct Cube2PVrReuse {
        bool valid = false;
        int nd_slot[2]{-1, -1};
        int tk_slot[2]{-1, -1};
        int sel_q = 0;
        float roll_eq[4][21]{};
        Board top0_pb[21]{};
        Board top1_pb[21]{};
        float gap01[21]{};
        uint8_t has_mv[21]{};
    };

    // Multi-branch shared-summary / shared-tree cube decision & leaf truncation evaluator for DCFN v6 rollouts!
    void eval_multi_branch_cube_v6(
        const Board& cur_b,
        const CubeInfo* cis,
        const bool* active,
        int n_b,
        int ply,
        bool is_leaf,
        DirectCubeDecision* out_cd,
        dcfn_v6::BoardSummaryV6* out_sum = nullptr,
        const bool* alive_for_vr = nullptr,
        Cube2PVrReuse* out_vr2p = nullptr, bool* escalated = nullptr) const
    {
        if (out_vr2p) out_vr2p->valid = false;
        const Board post_b = flip(cur_b);
        dcfn_v6::BoardSummaryV6 sum{};
        v6_.encode_single_board_summary(cur_b, post_b, sum, -1, /*use_deep_cube=*/true);
        if (out_sum) *out_sum = sum;

        const int award = dcfn_detail::exact_board_award(cur_b);
        bool need_deep[2] = {false, false};
        bool need_tk[2] = {false, false};
        int n_deep = 0;

        for (int b = 0; b < n_b; ++b) {
            if (!active[b]) continue;
            if (award != 0) {
                out_cd[b] = evaluate_cube_1ply(cur_b, cis[b], false);
                continue;
            }
            out_cd[b] = eval_cube_from_summary_v6(sum, cis[b], false);
            if (ply <= 1) continue;
            const bool legal = can_double(cis[b]);
            const float offer1 = std::min(1.0f, out_cd[b].equity_dt);
            if (is_leaf) {
                need_deep[b] = true;
                need_tk[b] = legal && (out_cd[b].should_double || (offer1 - out_cd[b].equity_nd > -0.04f));
                ++n_deep;
            } else if (legal) {
                // Tight -0.025 safety margin around double boundary: avoids wasting 2P/3P on clear No-Doubles
                // while preserving exact N-ply accuracy on every genuine & borderline double/redouble!
                if (out_cd[b].should_double || (offer1 - out_cd[b].equity_nd > -0.025f)) {
                    need_deep[b] = true;
                    need_tk[b] = true;
                    ++n_deep;
                }
            }
        }
        if (escalated) *escalated = need_deep[0];
        if (n_deep == 0) return;

        CubeInfo q_ci[6];
        int nd_slot[2] = {-1, -1};
        int tk_slot[2] = {-1, -1};
        int bv_slot[2] = {-1, -1};
        int n_q = 0;
        for (int b = 0; b < n_b; ++b) {
            if (!need_deep[b]) continue;
            nd_slot[b] = n_q;
            q_ci[n_q++] = cis[b];
            if (need_tk[b]) {
                CubeInfo tk = cis[b];
                tk.cube_value = 2 * cis[b].cube_value;
                tk.owner = CubeOwner::OPPONENT;
                tk_slot[b] = n_q;
                q_ci[n_q++] = tk;
                if (cis[b].is_money() && cis[b].max_cube_value > 0 && can_beaver(cis[b])) {
                    CubeInfo bv = cis[b];
                    bv.cube_value = 4 * cis[b].cube_value;
                    bv.owner = CubeOwner::OPPONENT;
                    bv_slot[b] = n_q;
                    q_ci[n_q++] = bv;
                }
            }
        }

        // For 2P mid-trial cube escalation, piggyback any non-escalated alive branch so VR reuses this 21-roll pass for FREE!
        if (ply == 2 && !is_leaf && out_vr2p && alive_for_vr) {
            for (int b = 0; b < n_b; ++b) {
                if (alive_for_vr[b] && nd_slot[b] < 0 && n_q < 4) {
                    nd_slot[b] = n_q;
                    q_ci[n_q++] = cis[b];
                }
            }
        }

        float eq_q[6]{};
        // The fast fan returns checker scores for variance reduction.
        // Backgame cube searches need the calibrated leaves of regular 2P.
        const bool backgame = use_cube_horizon_v6(sum.spec_id) || sum.spec_id >= v6_.n_specs;
        if (ply == 2 && n_q <= 4 && !backgame) {
            if (out_vr2p && !is_leaf) {
                const int sel_q = (alive_for_vr && alive_for_vr[0] && nd_slot[0] >= 0) ? nd_slot[0] : 0;
                eval_v6_21rolls_multi_ctx(
                    cur_b, q_ci, n_q, sel_q,
                    out_vr2p->roll_eq, eq_q,
                    out_vr2p->top0_pb, out_vr2p->top1_pb, out_vr2p->gap01, out_vr2p->has_mv);
                out_vr2p->valid = true;
                out_vr2p->nd_slot[0] = nd_slot[0];
                out_vr2p->nd_slot[1] = nd_slot[1];
                out_vr2p->tk_slot[0] = tk_slot[0];
                out_vr2p->tk_slot[1] = tk_slot[1];
                out_vr2p->sel_q = sel_q;
            } else {
                eval_v6_21rolls_multi_ctx(cur_b, q_ci, n_q, /*sel_ctx=*/-1, nullptr, eq_q);
            }
        } else {
            float tree_vals[6]{};
            eval_nply_recursive(cur_b, q_ci, n_q, ply, /*is_root_fixed=*/true, tree_vals, 0);
            for (int k = 0; k < n_q; ++k) {
                if (q_ci[k].is_money()) {
                    eq_q[k] = tree_vals[k];
                } else {
                    eq_q[k] = mwc2eq(tree_vals[k], q_ci[k].match.away1, q_ci[k].match.away2,
                                     q_ci[k].cube_value, q_ci[k].match.is_crawford);
                }
            }
        }

        for (int b = 0; b < n_b; ++b) {
            if (!need_deep[b]) continue;
            const float nd_v = eq_q[nd_slot[b]];
            if (tk_slot[b] < 0) {
                out_cd[b] = {nd_v, nd_v, 1.0f, nd_v, false, true, false};
            } else {
                const float tk_v = eq_q[tk_slot[b]];
                const float bev_v = (bv_slot[b] >= 0) ? (4.0f * eq_q[bv_slot[b]])
                                                      : std::numeric_limits<float>::infinity();
                out_cd[b] = dcfn_detail::combine_nd_take_direct(nd_v, tk_v, cis[b], bev_v);
            }
        }
    }

    // Share the stratified dice stream and checker depth policy with
    // the single-branch recorder. Recording consumes no extra RNG draws.
    struct OpeningDice {
        int ordered_to_r21[36];
        uint8_t perm1[36][36];
        explicit OpeningDice(uint32_t seed) {
            static constexpr int LPT_UNIQ_21[21] = {
                0, 2, 5, 9, 14, 20,
                1, 3, 4, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19
            };
            int k36 = 0;
            for (int i = 0; i < 21; ++i) ordered_to_r21[k36++] = LPT_UNIQ_21[i];
            for (int i = 6; i < 21; ++i) ordered_to_r21[k36++] = LPT_UNIQ_21[i];
            std::mt19937 p_rng(seed ^ 0xA5A55A5Au);
            for (int i = 0; i < 36; ++i) {
                for (int j = 0; j < 36; ++j) perm1[i][j] = static_cast<uint8_t>(j);
                for (int j = 35; j > 0; --j) {
                    const int sw = static_cast<int>(p_rng() % static_cast<uint32_t>(j + 1));
                    std::swap(perm1[i][j], perm1[i][sw]);
                }
            }
        }
        int first(int i) const { return ordered_to_r21[i]; }
        int second(int i, int trial) const { return first(perm1[i][(trial / 36) % 36]); }
    };

    static constexpr int DICE_PAIR_TO_R21[7][7] = {
        {-1, -1, -1, -1, -1, -1, -1},
        {-1,  0,  1,  3,  6, 10, 15},
        {-1,  1,  2,  4,  7, 11, 16},
        {-1,  3,  4,  5,  8, 12, 17},
        {-1,  6,  7,  8,  9, 13, 18},
        {-1, 10, 11, 12, 13, 14, 19},
        {-1, 15, 16, 17, 18, 19, 20},
    };

    static int rollout_move_ply(const Board& b, int ply) {
        if (ply <= 2 || b[25] || b[0]) return ply;
        for (int i = 7; i <= 24; ++i) if (b[i] > 0) return ply;
        for (int i = 1; i <= 18; ++i) if (b[i] < 0) return ply;
        return 2;
    }

    // Build a single simulator step from the same 21-roll search used by
    // the fused rollout. The first roll is stratified, so its luck is for
    // display only. Subsequent luck is always based on the 1P control.
    void record_play(const Board& board, const CubeInfo& ci, int basis, bool sp,
                     int step, int ply, int actual, RolloutStrategy::RecordedStep& row,
                     RolloutStrategy::RecordedTrial* trial) const {
        RecordedFan fan{};
        fan.actual = actual;
        float values[1][21]{};
        eval_v6_21rolls_multi_ctx<true>(board, &ci, 1, 0, values, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, &fan);
        auto unit = [&](float eq) {
            return ci.is_money() ? eq : eq2mwc(eq, ci.match.away1, ci.match.away2,
                                               ci.cube_value, ci.match.is_crawford);
        };
        const double scale = ci.is_money() ? double(ci.cube_value) / basis : 1.0;
        for (int r = 0; r < 21; ++r) {
            const double w = dcfn_detail::ROLLS_21[r].weight / 36.0;
            row.luck += w * (double(unit(values[0][actual])) - unit(values[0][r]));
            for (int k = 0; k < 5; ++k)
                row.luck_cl[k] += w * (double(fan.best[actual][k]) - fan.best[r][k]);
        }
        row.luck *= sp ? scale : -scale;
        if (!sp) {
            row.luck_cl[0] *= -1;
            std::swap(row.luck_cl[1], row.luck_cl[3]);
            std::swap(row.luck_cl[2], row.luck_cl[4]);
        }
        row.luck_valid = step != 0;

        auto& moves = fan.candidates;
        if (step == 0 && ply > 1) {
            // The deeper opening selector screens all legal moves unpinned.
            const auto all = evaluate_checker_1ply(board, row.die1, row.die2, ci, true);
            if (!all.empty()) {
                moves.clear();
                for (const auto& m : all) {
                    const bool exact = dcfn_detail::exact_board_award(flip(m.board)) != 0;
                    moves.push_back({m.board, m.equity, m.probs, uint8_t(exact ? 255 : 1)});
                }
            }
        }
        auto better = [](const auto& a, const auto& b) {
            return a.equity == b.equity ? a.board < b.board : a.equity > b.equity;
        };
        std::sort(moves.begin(), moves.end(), better);
        size_t chosen = 0;
        if (ply > 1 && moves.size() > 1) {
            const float gap = moves[0].equity - moves[1].equity;
            if (gap <= 0.03f) {
                float deep[2];
                const auto best = pick_best_move_from_top2(moves[0].board, moves[1].board, gap, ci, ply, deep);
                chosen = best == moves[1].board ? 1 : 0;
                for (int i = 0; i < 2; ++i) {
                    moves[i].equity = deep[i];
                    if (moves[i].ply != 255) moves[i].ply = static_cast<uint8_t>(ply);
                }
            }
        }
        std::swap(moves[0], moves[chosen]);
        row.board_after = moves[0].board;
        if (!trial) return; // cubeless continuation after a pass
        row.probs_after = moves[0].probs;
        const float after = unit(-evaluate_cube_1ply(flip(row.board_after),
                                                      flip_cube_perspective(ci), false).optimal_equity);
        row.value_after = static_cast<float>(sp ? scale * after : (ci.is_money() ? -scale * after : 1.0 - after));
        row.n_legal = static_cast<uint16_t>(fan.legal);
        row.cand_count = static_cast<uint8_t>(std::min<size_t>(5, moves.size()));
        std::partial_sort(moves.begin() + 1, moves.begin() + row.cand_count, moves.end(), better);
        for (int i = 0; i < row.cand_count; ++i) {
            moves[i].equity = unit(moves[i].equity);
            trial->cands.push_back(moves[i]);
        }
    }

public:
    RolloutStrategy::RecordedPaths record_paths(
        const Board& start, const CubeInfo& initial, int basis, int n, uint32_t seed,
        int threads, int checker, int late, int threshold, int cube, int cube_late,
        int leaf, RolloutHooks& hooks) const {
        if (!has_cubeless_head()) throw std::invalid_argument("record_paths requires DCFN v6 with probabilities");
        if (n <= 0 || n % 36) throw std::invalid_argument("record_paths requires a positive multiple of 36 trials");
        if (basis <= 0 || initial.cube_value <= 0 || cube_is_dead(initial))
            throw std::invalid_argument("record_paths requires a positive basis and a live cube");
        if (check_game_over(start) != GameResult::NOT_OVER)
            throw std::invalid_argument("record_paths: the position is already over");
        for (int p : {checker, late, cube, cube_late, leaf})
            if (p < 1 || p > 4) throw std::invalid_argument("record_paths requires 1-4 ply evaluators");
        if (is_cancelled()) throw RolloutCancelled();
        RolloutStrategy::RecordedPaths out{};
        out.n_trials = n;
        out.seed = seed;
        out.basis_cube = basis;
        out.trials.resize(n);
        hooks.add_total(n);
        hooks.report_start();
        const OpeningDice dice(seed);
        const float missing = std::numeric_limits<float>::quiet_NaN();
        auto parallel = [&](int count, auto body) {
            std::atomic<int> next{0};
            const int nt = std::clamp(threads, 1, std::min(16, count));
            auto work = [&]() {
                while (!is_cancelled()) {
                    int j = next.fetch_add(1, std::memory_order_relaxed);
                    if (j >= count) break;
                    body(j);
                }
            };
            if (nt == 1) work();
            else multipy_parallel_run(nt, work);
        };

        // Publish complete opening rows before workers copy them. The
        // opening can have a costly deep rescore, but only 21 distinct rolls.
        std::array<RolloutStrategy::RecordedTrial, 21> opening;
        parallel(21, [&](int r) {
            auto& row = opening[r].steps.emplace_back();
            row.die1 = dcfn_detail::ROLLS_21[r].d1;
            row.die2 = dcfn_detail::ROLLS_21[r].d2;
            row.cube_value_before = row.cube_value_after = initial.cube_value;
            row.cube_owner_before = row.cube_owner_after = dcfn_detail::owner_to_code(initial.owner);
            row.cd_values.fill(missing);
            row.cd_probs.fill(missing);
            record_play(start, initial, basis, true, 0, checker, r, row, &opening[r]);
        });
        parallel(n, [&](int t) {
            auto& tr = out.trials[t];
            tr = opening[dice.first(t % 36)];
            Board board = start;
            CubeInfo ci = initial;
            std::mt19937 rng(seed + static_cast<uint32_t>(t) * 2654435761u);
            bool continuation = false;
            auto set_cl = [&](std::array<float, 5> p, bool sp) {
                if (!sp) p = dcfn_detail::flip_cubeless_probs(p);
                std::copy(p.begin(), p.end(), tr.cl_raw.begin());
            };
            auto finish = [&](bool sp, int kind, int mult, float eq) {
                tr.end_kind = kind;
                tr.winner = kind == 3 ? 0 : (sp ? 1 : -1);
                tr.multiplier = mult;
                tr.final_cube = ci.cube_value;
                tr.final_owner = ci.owner == CubeOwner::CENTERED ? 0 :
                    ((ci.owner == CubeOwner::PLAYER) == sp ? 1 : -1);
                if (ci.is_money()) {
                    tr.raw = (sp ? 1.0 : -1.0) * eq * ci.cube_value / basis;
                } else {
                    const double mwc = eq2mwc(eq, ci.match.away1, ci.match.away2,
                                               ci.cube_value, ci.match.is_crawford);
                    tr.raw = sp ? mwc : 1 - mwc;
                }
            };
            for (int j = 0; j <= 200 && !is_cancelled(); ++j) {
                const bool sp = j % 2 == 0;
                if (j == 200) {
                    const auto cd = evaluate_cube_nply(board, ci, leaf, true, 1);
                    if (!continuation) finish(sp, 3, 0, cd.optimal_equity);
                    set_cl(cd.probs, sp);
                    break;
                }
                RolloutStrategy::RecordedStep row{};
                if (j == 0) {
                    row = tr.steps.front();
                } else {
                    row.cube_value_before = row.cube_value_after = ci.cube_value;
                    row.cube_owner_before = row.cube_owner_after = dcfn_detail::owner_to_code(ci.owner);
                    row.cd_values.fill(missing);
                    row.cd_probs.fill(missing);
                    if (can_double(ci)) {
                        row.can_double = true;
                        const int ply = j < threshold ? cube : cube_late;
                        const bool active = true;
                        bool deep = false;
                        DirectCubeDecision cd{};
                        dcfn_v6::BoardSummaryV6 sum{};
                        eval_multi_branch_cube_v6(board, &ci, &active, 1, ply, false,
                                                  &cd, &sum, nullptr, nullptr, &deep);
                        row.cd_ply = deep ? ply : 1;
                        float unused;
                        const int award = dcfn_detail::exact_board_award(board);
                        if (award) row.cd_probs = dcfn_detail::terminal_cubeless_probs(award);
                        else v6_.readout_cubeless5_from_summary(sum, row.cd_probs, unused);
                        row.cd_values = {cd.equity_nd, cd.equity_dt, cd.equity_dp};
                        if (!ci.is_money())
                            for (float& v : row.cd_values)
                                v = eq2mwc(v, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
                        row.cube_action = !cd.should_double ? 1 : !cd.should_take ? 4 : cd.is_beaver ? 3 : 2;
                        if (row.cube_action == 4) {
                            if (continuation) {
                                set_cl(row.cd_probs, sp);
                                break;
                            }
                            row.board_after = board;
                            row.value_after = missing;
                            row.probs_after.fill(missing);
                            tr.steps.push_back(row);
                            finish(sp, 2, 1, 1.0f);
                            tr.offered_cube = 2 * ci.cube_value;
                            // Play on as if taken only for cubeless accounting.
                            continuation = true;
                        }
                        if (cd.should_double) {
                            ci.cube_value *= row.cube_action == 3 ? 4 : 2;
                            ci.owner = CubeOwner::OPPONENT;
                        }
                    }
                    row.cube_value_after = ci.cube_value;
                    row.cube_owner_after = dcfn_detail::owner_to_code(ci.owner);
                    int r;
                    if (j == 1) {
                        r = dice.second(t % 36, t);
                        row.die1 = dcfn_detail::ROLLS_21[r].d1;
                        row.die2 = dcfn_detail::ROLLS_21[r].d2;
                    } else {
                        row.die1 = rng() % 6 + 1;
                        row.die2 = rng() % 6 + 1;
                        r = DICE_PAIR_TO_R21[row.die1][row.die2];
                    }
                    const int ply = j == 1 ? 1 : rollout_move_ply(board, j < threshold ? checker : late);
                    record_play(board, ci, basis, sp, j, ply, r, row, continuation ? nullptr : &tr);
                    if (!continuation) tr.steps.push_back(row);
                    else for (int k = 0; k < 5; ++k) tr.cl_cont_luck[k] += row.luck_cl[k];
                }
                const int award = static_cast<int>(check_game_over(row.board_after));
                if (award) {
                    if (!continuation) {
                        tr.jacoby_single = ci.jacoby_active() && award > 1;
                        finish(sp, 1, ci.singles_only() ? 1 : award, dcfn_detail::award_equity_norm(award, ci));
                    }
                    set_cl(dcfn_detail::terminal_cubeless_probs(award), sp);
                    break;
                }
                board = flip(row.board_after);
                ci = flip_cube_perspective(ci);
            }
            hooks.trials_done(1);
        });
        return out;
    }

private:

    // Use the same sampling estimator for the branches and their paired
    // difference. Only v6 stratifies by first roll when estimating errors.
    struct RolloutMoments {
        double sum = 0.0, sq = 0.0;
        double first_sum[21]{}, first_sq[21]{};

        void add(double x, int roll) {
            sum += x;
            sq += x * x;
            first_sum[roll] += x;
            first_sq[roll] += x * x;
        }

        void merge(const RolloutMoments& other) {
            sum += other.sum;
            sq += other.sq;
            for (int r = 0; r < 21; ++r) {
                first_sum[r] += other.first_sum[r];
                first_sq[r] += other.first_sq[r];
            }
        }

        double se(int n, bool complete, int depth) const {
            if (n <= 1 || (complete && depth == 1)) return 0.0;
            const double inv_n = 1.0 / n;
            if (complete && n >= 72) {
                double variance_sum = 0.0;
                for (int r = 0; r < 21; ++r) {
                    const double count = (n / 36) * dcfn_detail::ROLLS_21[r].weight;
                    const double ss = first_sq[r] - first_sum[r] * first_sum[r] / count;
                    variance_sum += std::max(0.0, ss) * count / (count - 1);
                }
                return std::sqrt(variance_sum) * inv_n;
            }
            // Incomplete blocks or singleton strata use the sample variance.
            const double mean = sum * inv_n;
            return std::sqrt(std::max(0.0, (sq - n * mean * mean) / (n - 1)) * inv_n);
        }
    };

    struct Move1Entry {
        std::atomic<uint8_t> state{0}; // 0=empty, 1=filling, 2=ready
        Board b1{};
        GameResult over1 = GameResult::NOT_OVER;
        bool settled_pass[2]{false, false};
        double pass_raw_sp[2]{0.0, 0.0};
        CubefulOutcomes pass_out[2]{};
        std::array<float, 5> pass_cl{};
        CubeInfo ci_after[2]{};
        double mean_unit[2]{0.0, 0.0};
        float roll_eq[2][21]{};
        Board chosen_pb[21]{};
        uint8_t has_mv[21]{};
    };

    // Totals of a rollout that can be continued: each call to
    // rollout_cube_fused_v6 with the same walk adds trials to these totals.
    struct RolloutWalk {
        int trials = 0;
        RolloutMoments branch[2], take_gap, beaver_gap;
        double out78[2][dcfn_detail::OUT_CLASSES]{};
        double cl5[5]{};
        Board first_moves[21]{};
        uint8_t first_has_mv[21]{};
        Move1Entry m1_cache[21]{};
        // Capped beaver only: its own walk and the per-trial values to pair.
        std::unique_ptr<RolloutWalk> beaver;
        std::vector<double> nd_trials, beaver_trials;
    };

    static float gap_se_in_equity(double se, const CubeInfo& ci) {
        if (ci.is_money()) return static_cast<float>(se);
        // Both trial values are MWC. The affine offset cancels in DT - ND.
        const auto& m = ci.match;
        const double span = get_met_after(m.away1, m.away2, ci.cube_value, true, m.is_crawford)
                          - get_met_after(m.away1, m.away2, ci.cube_value, false, m.is_crawford);
        return span < 1e-10 ? 0.0f : static_cast<float>(2.0 * se / span);
    }

    // Unified Fused ND+DT Shared-Board DCFN v6 Rollout Engine (`1T`, `2T`, `3T`, and `Rollout(1296, 3P)`!):
    //   1. Fuses ND and DT into ONE shared-board trial walk (2.0x faster + CRN variance reduction on DT-ND!).
    //   2. Parallel Step-0 + Move1Cache[21] prefill (exact Step-1 1P move cache matching Stage 12!).
    //   3. Zero-redundancy VR -> Top-2 move handoff at Step >= 2 (eliminates redundant 1P calls in 2P/3P play!).
    //   4. Tight -0.025 cube escalation + shared-tree multi-branch 2P/3P cube & leaf truncation!
    //   5. Exact 2-roll stratified dice + persistent MultiPlyThreadPool dynamic work-stealing!
    // Runs n_trials trials after those already in `walk` and returns the
    // decision over all of them.
    DirectCubeDecision rollout_cube_fused_v6(
        const Board& start_board,
        const CubeInfo& roller_ci,
        int n_trials,
        int trunc_depth,
        int dec_ply,
        int late_ply,
        int late_thresh,
        int leaf_ply,
        int cube_ply,
        int cube_late_ply,
        uint32_t seed,
        int n_inner_threads,
        RolloutHooks* hooks,
        RolloutWalk* walk,
        double* fixed_trials = nullptr) const
    {
        const bool is_money = roller_ci.is_money();
        const bool legal_root = can_double(roller_ci);
        // A capped beaver is a separate walk with the same seed. Only this
        // case needs trial-indexed storage to pair the two worker pools.
        const bool capped_beaver = legal_root && roller_ci.max_cube_value > 0 && can_beaver(roller_ci);
        const int first_trial = walk->trials;
        const int end_trial = first_trial + n_trials;
        auto& nd_trials = walk->nd_trials;
        if (capped_beaver) nd_trials.resize(static_cast<size_t>(end_trial));
        const int n_branches = legal_root ? 2 : 1;
        const bool want_cl = has_cubeless_head();
        const uint64_t cur_gen = cache_gen_.load(std::memory_order_relaxed);
        const int eff_threads = (n_inner_threads <= 0)
            ? std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
            : n_inner_threads;

        CubeInfo init_ci[2];
        int basis_cv[2];
        init_ci[0] = roller_ci;
        basis_cv[0] = roller_ci.cube_value;
        if (legal_root) {
            init_ci[1] = roller_ci;
            init_ci[1].cube_value = 2 * roller_ci.cube_value;
            init_ci[1].owner = CubeOwner::OPPONENT;
            basis_cv[1] = init_ci[1].cube_value;
        } else {
            init_ci[1] = roller_ci;
            basis_cv[1] = roller_ci.cube_value;
        }

        auto sp_val_from_eq = [&](int b, float mover_eq, const CubeInfo& ci, bool sp_turn) -> double {
            if (is_money) {
                const double scale = static_cast<double>(ci.cube_value) / static_cast<double>(basis_cv[b]);
                const double v = static_cast<double>(mover_eq) * scale;
                return sp_turn ? v : -v;
            }
            const float mwc = eq2mwc(mover_eq, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
            return sp_turn ? static_cast<double>(mwc) : static_cast<double>(1.0f - mwc);
        };

        auto sp_val_from_mean_unit = [&](int b, double mean_unit, const CubeInfo& ci, bool sp_turn) -> double {
            if (is_money) {
                const double scale = static_cast<double>(ci.cube_value) / static_cast<double>(basis_cv[b]);
                const double v = mean_unit * scale;
                return sp_turn ? v : -v;
            }
            return sp_turn ? mean_unit : (1.0 - mean_unit);
        };

        // Step-0 + Step-1 Move1Cache[21]: on-demand lock-free CAS inside the SINGLE trial dispatch!
        // Eliminates the idle barrier between Step-1 prefill and trials (matches Stage 12!).

        auto& first_moves = walk->first_moves;
        auto& first_has_mv = walk->first_has_mv;
        auto& m1_cache = walk->m1_cache;

        // Step 0 when dec_ply <= 1: one tiny fused 21-roll pass (~0.25ms!)
        if (dec_ply <= 1 && first_trial == 0) {
            float s0_eq[1][21]{};
            float s0_mean[1]{};
            eval_v6_21rolls_multi_ctx(start_board, &init_ci[0], 1, /*sel_ctx=*/0, s0_eq, s0_mean,
                                      first_moves, nullptr, nullptr, first_has_mv);
        }

        auto ensure_move1_entry = [&](int r0) -> const Move1Entry& {
            auto& e = m1_cache[r0];
            if (e.state.load(std::memory_order_acquire) == 2) return e;
            uint8_t expected = 0;
            if (e.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                if (dec_ply > 1) {
                    const auto& rl = dcfn_detail::ROLLS_21[r0];
                    Board pb{};
                    first_has_mv[r0] = pick_best_move_rollout(start_board, rl.d1, rl.d2, init_ci[0], dec_ply, pb) ? 1u : 0u;
                    first_moves[r0] = pb;
                }
                e.b1 = first_has_mv[r0] ? flip(first_moves[r0]) : flip(start_board);
                e.over1 = check_game_over(e.b1);
                if (e.over1 == GameResult::NOT_OVER && trunc_depth > 1) {
                    CubeInfo m1_ci[2];
                    bool m1_act[2] = {false, false};
                    for (int b = 0; b < n_branches; ++b) {
                        m1_ci[b] = flip_cube_perspective(init_ci[b]);
                        m1_act[b] = true;
                    }

                    bool any_can_dbl = false;
                    for (int b = 0; b < n_branches; ++b) {
                        if (can_double(m1_ci[b])) any_can_dbl = true;
                    }
                    if (any_can_dbl) {
                        DirectCubeDecision cds1[2]{};
                        dcfn_v6::BoardSummaryV6 sum1{};
                        // Step 1's cube check (the opponent's first turn), at the step's cube depth.
                        const int m1_cube_ply = (1 < late_thresh) ? cube_ply : cube_late_ply;
                        eval_multi_branch_cube_v6(e.b1, m1_ci, m1_act, n_branches, m1_cube_ply, /*is_leaf=*/false, cds1, &sum1);
                        for (int b = 0; b < n_branches; ++b) {
                            if (!can_double(m1_ci[b]) || !cds1[b].should_double) continue;
                            if (!cds1[b].should_take) {
                                e.settled_pass[b] = true;
                                e.pass_raw_sp[b] = sp_val_from_eq(b, 1.0f, m1_ci[b], /*sp_turn=*/false);
                                const int dk = dcfn_detail::tier_from_cubes(basis_cv[b], m1_ci[b].cube_value);
                                if (dk == 0) e.pass_out[b].p[4] = 1.0f;
                                else         e.pass_out[b].p[8 + (dk - 1) * 14 + 7] = 1.0f;
                                m1_act[b] = false;
                            } else {
                                m1_ci[b].cube_value *= (cds1[b].is_beaver ? 4 : 2);
                                m1_ci[b].owner = CubeOwner::OPPONENT;
                            }
                        }
                        if (want_cl && (e.settled_pass[0] || (n_branches == 2 && e.settled_pass[1]))) {
                            std::array<float, 5> opp_cl{};
                            float dummy_cl = 0.0f;
                            v6_.readout_cubeless5_from_summary(sum1, opp_cl, dummy_cl);
                            e.pass_cl = dcfn_detail::flip_cubeless_probs(opp_cl);
                        }
                    }
                    for (int b = 0; b < n_branches; ++b) e.ci_after[b] = m1_ci[b];

                    CubeInfo vr_cis[2];
                    int vr_map[2];
                    int n_vr = 0;
                    for (int b = 0; b < n_branches; ++b) {
                        if (m1_act[b]) {
                            vr_map[n_vr] = b;
                            vr_cis[n_vr++] = m1_ci[b];
                        }
                    }
                    if (n_vr > 0) {
                        float r_eq[2][21]{};
                        float r_mean[2]{};
                        eval_v6_21rolls_multi_ctx(e.b1, vr_cis, n_vr, /*sel_ctx=*/0, r_eq, r_mean,
                                                  e.chosen_pb, nullptr, nullptr, e.has_mv);
                        for (int k = 0; k < n_vr; ++k) {
                            const int b = vr_map[k];
                            double mu = 0.0;
                            for (int r = 0; r < 21; ++r) {
                                e.roll_eq[b][r] = r_eq[k][r];
                                const double wr = static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0;
                                const double ur = is_money
                                    ? static_cast<double>(r_eq[k][r])
                                    : static_cast<double>(eq2mwc(r_eq[k][r], m1_ci[b].match.away1, m1_ci[b].match.away2,
                                                                 m1_ci[b].cube_value, m1_ci[b].match.is_crawford));
                                mu += wr * ur;
                            }
                            e.mean_unit[b] = mu;
                        }
                    }
                }
                e.state.store(2, std::memory_order_release);
                return e;
            }
            while (e.state.load(std::memory_order_acquire) != 2) {
                std::this_thread::yield();
            }
            return e;
        };

        const OpeningDice dice(seed);
        // Only the incomplete stratum needs randomization. Preserve the
        // existing paired dice streams for all complete blocks.
        const int complete = n_trials - n_trials % 36;
        const bool stratified = complete == n_trials;
        std::array<int, 36> tail{};
        if (complete < n_trials) {
            for (int j = 0; j < 36; ++j) tail[j] = j;
            std::mt19937 tail_rng((seed ^ 0x51ED270Bu) + static_cast<uint32_t>(first_trial));
            std::shuffle(tail.begin(), tail.end(), tail_rng);
        }

        // Lock-free Step-2 fused VR cache (eliminates duplicate Step-2 evaluations across trials!)
        struct FusedVrSlot {
            std::atomic<uint64_t> seq{0};
            uint64_t key = 0;
            int8_t cur_b8[26]{};
            uint8_t n_vr = 0;
            double mean_unit[2]{};
            float roll_eq[2][21]{};
            float gap01[21]{};
            uint8_t has_mv[21]{};
            int8_t top0_pb8[21][26]{};
            int8_t top1_pb8[21][26]{};
        };
        static constexpr size_t FUSED_VR_SZ = 1024;
        static std::vector<FusedVrSlot> g_fused_vr(FUSED_VR_SZ);

        auto hash_fused_vr = [&](const Board& b, const CubeInfo* cis, int n_vr) -> uint64_t {
            uint64_t h = cur_gen * 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(n_vr);
            for (int k = 0; k < n_vr; ++k) {
                h ^= dcfn_detail::context_key(engine_id_, cis[k]) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            }
            for (int i = 0; i < 26; ++i) {
                h ^= static_cast<uint64_t>(b[i] + 32);
                h *= 0x100000001B3ULL;
            }
            return h ? h : 1ULL;
        };

        const int nt = std::max(1, std::min({eff_threads, n_trials, 16}));
        const int chunk_sz = 1;
        std::atomic<int> next_tr{first_trial};
        std::atomic<int> worker_slot_gen{0};

        struct WorkerAcc {
            RolloutMoments branch[2], take_gap, beaver_gap;
            double out78[2][dcfn_detail::OUT_CLASSES]{};
            double cl5[5]{0.0, 0.0, 0.0, 0.0, 0.0};
        };
        std::vector<WorkerAcc> w_acc(static_cast<size_t>(nt));

        auto worker_body = [&]() {
            const int wid = worker_slot_gen.fetch_add(1, std::memory_order_relaxed);
            auto& acc = w_acc[static_cast<size_t>(wid)];

            float vr_eq_loc[2][21];
            float vr_mean_eq_loc[2];
            Board vr_top0_loc[21];
            Board vr_top1_loc[21];
            float vr_gap_loc[21];
            uint8_t vr_has_loc[21];

            for (int tr0 = next_tr.fetch_add(chunk_sz, std::memory_order_relaxed);
                 tr0 < end_trial;
                 tr0 = next_tr.fetch_add(chunk_sz, std::memory_order_relaxed))
            {
                if (is_cancelled()) break;
                const int tr1 = std::min(end_trial, tr0 + chunk_sz);
                for (int tr = tr0; tr < tr1; ++tr) {
                    std::mt19937 rng(seed + static_cast<uint32_t>(tr) * 2654435761u);
                    const int batch_tr = tr - first_trial;
                    const int i36_0 = batch_tr < complete ? batch_tr % 36 : tail[batch_tr - complete];
                    const int r0 = dice.first(i36_0);
                    const int r1 = dice.second(i36_0, tr);
                    const auto& e1 = ensure_move1_entry(r0);

                    CubeInfo cur_ci[2] = {init_ci[0], init_ci[1]};
                    bool settled[2] = {false, (n_branches < 2)};
                    double luck_sp[2] = {0.0, 0.0};
                    double raw_sp[2] = {0.0, 0.0};
                    CubefulOutcomes trial_out[2]{};
                    std::array<float, 5> trial_cl{};
                    bool has_trial_cl = false;

                    // --- Step 0: O(1) lookup from parallel-prefilled first_moves[r0] ---
                    Board cur_b = e1.b1;
                    bool sp_turn = false;
                    if (e1.over1 != GameResult::NOT_OVER) {
                        const int aw = static_cast<int>(e1.over1);
                        for (int b = 0; b < n_branches; ++b) {
                            const CubeInfo nci = flip_cube_perspective(init_ci[b]);
                            raw_sp[b] = sp_val_from_eq(b, dcfn_detail::award_equity_norm(aw, nci), nci, false);
                            auto next_o = dcfn_detail::terminal_award_outcomes(aw, nci);
                            trial_out[b] = dcfn_detail::flip_outcomes(next_o);
                            settled[b] = true;
                        }
                        if (want_cl) {
                            trial_cl = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(aw));
                            has_trial_cl = true;
                        }
                    } else if (trunc_depth > 1) {
                        // --- Step 1: O(1) lookup from Move1Cache[r0] (ZERO NN calls, ZERO movegen!) ---
                        for (int b = 0; b < n_branches; ++b) {
                            if (e1.settled_pass[b]) {
                                settled[b] = true;
                                raw_sp[b] = e1.pass_raw_sp[b];
                                trial_out[b] = e1.pass_out[b];
                                if (want_cl && b == 0) {
                                    trial_cl = e1.pass_cl;
                                    has_trial_cl = true;
                                }
                            } else {
                                cur_ci[b] = e1.ci_after[b];
                                const double mean_sp = sp_val_from_mean_unit(b, e1.mean_unit[b], cur_ci[b], false);
                                const double act_sp = sp_val_from_eq(b, e1.roll_eq[b][r1], cur_ci[b], false);
                                luck_sp[b] += (act_sp - mean_sp);
                            }
                        }

                        if (!settled[0] || !settled[1]) {
                            const Board next_b2 = e1.has_mv[r1] ? flip(e1.chosen_pb[r1]) : flip(cur_b);
                            const GameResult over2 = check_game_over(next_b2);
                            if (over2 != GameResult::NOT_OVER) {
                                const int aw = static_cast<int>(over2);
                                for (int b = 0; b < n_branches; ++b) {
                                    if (settled[b]) continue;
                                    const CubeInfo nci = flip_cube_perspective(cur_ci[b]);
                                    raw_sp[b] = sp_val_from_eq(b, dcfn_detail::award_equity_norm(aw, nci), nci, true);
                                    auto next_o = dcfn_detail::terminal_award_outcomes(aw, nci);
                                    const int dk = dcfn_detail::tier_from_cubes(basis_cv[b], cur_ci[b].cube_value);
                                    trial_out[b] = dcfn_detail::shift_outcomes_by_tiers(next_o, dk, init_ci[b]);
                                    settled[b] = true;
                                }
                                if (want_cl && !has_trial_cl) {
                                    trial_cl = dcfn_detail::terminal_cubeless_probs(aw);
                                    has_trial_cl = true;
                                }
                            } else {
                                cur_b = next_b2;
                                for (int b = 0; b < n_branches; ++b) {
                                    if (!settled[b]) cur_ci[b] = flip_cube_perspective(cur_ci[b]);
                                }
                                sp_turn = true;
                            }
                        }

                        // --- Steps 2..trunc_depth-1 ---
                        for (int step = 2; step < trunc_depth && (!settled[0] || !settled[1]); ++step) {
                            // Phase 1: Fused multi-branch cube check (shared summary + tight -0.025 escalation + 2P VR reuse!)
                            bool act_dbl[2] = {false, false};
                            bool alive_now[2] = {!settled[0], (n_branches == 2 && !settled[1])};
                            bool any_dbl = false;
                            for (int b = 0; b < n_branches; ++b) {
                                if (!settled[b] && can_double(cur_ci[b])) {
                                    act_dbl[b] = true;
                                    any_dbl = true;
                                }
                            }
                            Cube2PVrReuse vr2p{};
                            int post_q_slot[2] = {-1, -1};
                            bool any_beav = false;
                            if (any_dbl) {
                                DirectCubeDecision cds[2]{};
                                dcfn_v6::BoardSummaryV6 sum_c{};
                                const int step_cube_ply = (step < late_thresh) ? cube_ply : cube_late_ply;
                                eval_multi_branch_cube_v6(
                                    cur_b, cur_ci, act_dbl, n_branches, step_cube_ply, /*is_leaf=*/false,
                                    cds, &sum_c, alive_now, (step_cube_ply == 2) ? &vr2p : nullptr);
                                for (int b = 0; b < n_branches; ++b) {
                                    if (settled[b]) continue;
                                    if (!act_dbl[b] || !cds[b].should_double) {
                                        post_q_slot[b] = vr2p.nd_slot[b];
                                        continue;
                                    }
                                    if (!cds[b].should_take) {
                                        raw_sp[b] = sp_val_from_eq(b, 1.0f, cur_ci[b], sp_turn);
                                        const int dk = dcfn_detail::tier_from_cubes(basis_cv[b], cur_ci[b].cube_value);
                                        if (dk == 0) trial_out[b].p[sp_turn ? 0 : 4] = 1.0f;
                                        else         trial_out[b].p[8 + (dk - 1) * 14 + (sp_turn ? 0 : 7)] = 1.0f;
                                        if (want_cl && b == 0 && !has_trial_cl) {
                                            std::array<float, 5> cl_c{};
                                            float dummy_cl = 0.0f;
                                            v6_.readout_cubeless5_from_summary(sum_c, cl_c, dummy_cl);
                                            trial_cl = sp_turn ? cl_c : dcfn_detail::flip_cubeless_probs(cl_c);
                                            has_trial_cl = true;
                                        }
                                        settled[b] = true;
                                    } else {
                                        if (cds[b].is_beaver) any_beav = true;
                                        cur_ci[b].cube_value *= (cds[b].is_beaver ? 4 : 2);
                                        cur_ci[b].owner = CubeOwner::OPPONENT;
                                        post_q_slot[b] = cds[b].is_beaver ? -1 : vr2p.tk_slot[b];
                                    }
                                }
                                if (settled[0] && settled[1]) break;
                            }

                            const int d1 = static_cast<int>(rng() % 6) + 1;
                            const int d2 = static_cast<int>(rng() % 6) + 1;
                            const int r_actual = DICE_PAIR_TO_R21[d1][d2];

                            // Phase 2 & 3: Fused multi-branch 21-roll VR + Top-2 move handoff!
                            CubeInfo vr_cis[2];
                            int vr_map[2];
                            int n_vr = 0;
                            for (int b = 0; b < n_branches; ++b) {
                                if (!settled[b]) {
                                    vr_map[n_vr] = b;
                                    vr_cis[n_vr++] = cur_ci[b];
                                }
                            }

                            double mean_u[2]{0.0, 0.0};
                            float act_eq[2]{0.0f, 0.0f};
                            Board top0_r{}, top1_r{};
                            float gap01_r = 1e9f;
                            uint8_t hm_r = 0;
                            bool vr_hit = false;

                            // Free VR reuse when Phase 1 already ran 2P eval_v6_21rolls_multi_ctx on this exact board!
                            if (vr2p.valid && !any_beav && post_q_slot[vr_map[0]] == vr2p.sel_q) {
                                bool all_have_slot = true;
                                for (int k = 0; k < n_vr; ++k) {
                                    if (post_q_slot[vr_map[k]] < 0) { all_have_slot = false; break; }
                                }
                                if (all_have_slot) {
                                    for (int k = 0; k < n_vr; ++k) {
                                        const int qs = post_q_slot[vr_map[k]];
                                        double mu = 0.0;
                                        for (int r = 0; r < 21; ++r) {
                                            const double wr = static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0;
                                            const double ur = is_money
                                                ? static_cast<double>(vr2p.roll_eq[qs][r])
                                                : static_cast<double>(eq2mwc(vr2p.roll_eq[qs][r], vr_cis[k].match.away1, vr_cis[k].match.away2,
                                                                             vr_cis[k].cube_value, vr_cis[k].match.is_crawford));
                                            mu += wr * ur;
                                        }
                                        mean_u[k] = mu;
                                        act_eq[k] = vr2p.roll_eq[qs][r_actual];
                                    }
                                    top0_r = vr2p.top0_pb[r_actual];
                                    top1_r = vr2p.top1_pb[r_actual];
                                    gap01_r = vr2p.gap01[r_actual];
                                    hm_r = vr2p.has_mv[r_actual];
                                    vr_hit = true;
                                }
                            }

                            const bool use_vr_cache = (!vr_hit && step == 2 && end_trial >= 288);
                            uint64_t vk = 0;
                            FusedVrSlot* vslot = nullptr;
                            if (use_vr_cache) {
                                vk = hash_fused_vr(cur_b, vr_cis, n_vr);
                                vslot = &g_fused_vr[static_cast<size_t>(vk) & (FUSED_VR_SZ - 1u)];
                                const uint64_t s1 = dcfn_detail::claim_read(vslot->seq);
                                if (s1) {
                                    const uint64_t kr = vslot->key;
                                    const uint8_t nvr_r = vslot->n_vr;
                                    double mu_r[2] = {vslot->mean_unit[0], vslot->mean_unit[1]};
                                    float eq_r[2] = {vslot->roll_eq[0][r_actual], vslot->roll_eq[1][r_actual]};
                                    const float gp_r = vslot->gap01[r_actual];
                                    const uint8_t h_r = vslot->has_mv[r_actual];
                                    int8_t cb_r[26], p0_r[26], p1_r[26];
                                    std::memcpy(cb_r, vslot->cur_b8, 26);
                                    std::memcpy(p0_r, vslot->top0_pb8[r_actual], 26);
                                    std::memcpy(p1_r, vslot->top1_pb8[r_actual], 26);
                                    vslot->seq.store(s1, std::memory_order_release);
                                    if (kr == vk && nvr_r == static_cast<uint8_t>(n_vr)) {
                                        bool same_b = true;
                                        for (int q = 0; q < 26; ++q) {
                                            if (cb_r[q] != static_cast<int8_t>(cur_b[q])) { same_b = false; break; }
                                        }
                                        if (same_b) {
                                            for (int k = 0; k < n_vr; ++k) {
                                                mean_u[k] = mu_r[k];
                                                act_eq[k] = eq_r[k];
                                            }
                                            gap01_r = gp_r;
                                            hm_r = h_r;
                                            if (h_r) {
                                                for (int q = 0; q < 26; ++q) {
                                                    top0_r[q] = static_cast<int>(p0_r[q]);
                                                    top1_r[q] = static_cast<int>(p1_r[q]);
                                                }
                                            }
                                            vr_hit = true;
                                        }
                                    }
                                }
                            }

                            if (!vr_hit) {
                                eval_v6_21rolls_multi_ctx(
                                    cur_b, vr_cis, n_vr, /*sel_ctx=*/0,
                                    vr_eq_loc, vr_mean_eq_loc,
                                    vr_top0_loc, vr_top1_loc, vr_gap_loc, vr_has_loc);
                                for (int k = 0; k < n_vr; ++k) {
                                    double mu = 0.0;
                                    for (int r = 0; r < 21; ++r) {
                                        const double wr = static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0;
                                        const double ur = is_money
                                            ? static_cast<double>(vr_eq_loc[k][r])
                                            : static_cast<double>(eq2mwc(vr_eq_loc[k][r], vr_cis[k].match.away1, vr_cis[k].match.away2,
                                                                         vr_cis[k].cube_value, vr_cis[k].match.is_crawford));
                                        mu += wr * ur;
                                    }
                                    mean_u[k] = mu;
                                    act_eq[k] = vr_eq_loc[k][r_actual];
                                }
                                top0_r = vr_top0_loc[r_actual];
                                top1_r = vr_top1_loc[r_actual];
                                gap01_r = vr_gap_loc[r_actual];
                                hm_r = vr_has_loc[r_actual];

                                if (use_vr_cache && vslot) {
                                    uint64_t cur_s = vslot->seq.load(std::memory_order_relaxed);
                                    if ((cur_s & 1ULL) == 0ULL &&
                                        vslot->seq.compare_exchange_strong(cur_s, cur_s + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed))
                                    {
                                        vslot->key = vk;
                                        vslot->n_vr = static_cast<uint8_t>(n_vr);
                                        for (int q = 0; q < 26; ++q) vslot->cur_b8[q] = static_cast<int8_t>(cur_b[q]);
                                        for (int k = 0; k < n_vr; ++k) {
                                            vslot->mean_unit[k] = mean_u[k];
                                            std::memcpy(vslot->roll_eq[k], vr_eq_loc[k], 21 * sizeof(float));
                                        }
                                        std::memcpy(vslot->gap01, vr_gap_loc, 21 * sizeof(float));
                                        std::memcpy(vslot->has_mv, vr_has_loc, 21);
                                        for (int r = 0; r < 21; ++r) {
                                            if (vr_has_loc[r]) {
                                                for (int q = 0; q < 26; ++q) {
                                                    vslot->top0_pb8[r][q] = static_cast<int8_t>(vr_top0_loc[r][q]);
                                                    vslot->top1_pb8[r][q] = static_cast<int8_t>(vr_top1_loc[r][q]);
                                                }
                                            }
                                        }
                                        vslot->seq.store(cur_s + 2ULL, std::memory_order_release);
                                    }
                                }
                            }

                            for (int k = 0; k < n_vr; ++k) {
                                const int b = vr_map[k];
                                const double mean_sp = sp_val_from_mean_unit(b, mean_u[k], cur_ci[b], sp_turn);
                                const double act_sp = sp_val_from_eq(b, act_eq[k], cur_ci[b], sp_turn);
                                luck_sp[b] += (act_sp - mean_sp);
                            }

                            // Phase 4: Zero-redundancy move pick from VR top-2!
                            // In pure 6-pt bearoff (both sides in home board, zero contact), cap move ply at 2P
                            // (~0.02 PR pure-race NN, ~10x faster than 3P on late bearoff half-moves!).
                        const int cur_ply = rollout_move_ply(cur_b, step < late_thresh ? dec_ply : late_ply);
                            Board chosen_post = top0_r;
                            if (hm_r && cur_ply > 1 && gap01_r <= 0.03f) {
                                chosen_post = pick_best_move_from_top2(top0_r, top1_r, gap01_r, vr_cis[0], cur_ply);
                            }

                            const Board next_b = hm_r ? flip(chosen_post) : flip(cur_b);
                            const GameResult over = check_game_over(next_b);
                            if (over != GameResult::NOT_OVER) {
                                const int aw = static_cast<int>(over);
                                for (int b = 0; b < n_branches; ++b) {
                                    if (settled[b]) continue;
                                    const CubeInfo nci = flip_cube_perspective(cur_ci[b]);
                                    raw_sp[b] = sp_val_from_eq(b, dcfn_detail::award_equity_norm(aw, nci), nci, !sp_turn);
                                    auto next_o = dcfn_detail::terminal_award_outcomes(aw, nci);
                                    auto sp_o = (!sp_turn) ? next_o : dcfn_detail::flip_outcomes(next_o);
                                    const int dk = dcfn_detail::tier_from_cubes(basis_cv[b], cur_ci[b].cube_value);
                                    trial_out[b] = dcfn_detail::shift_outcomes_by_tiers(sp_o, dk, init_ci[b]);
                                    settled[b] = true;
                                }
                                if (want_cl && !has_trial_cl) {
                                    const auto next_cl = dcfn_detail::terminal_cubeless_probs(aw);
                                    trial_cl = (!sp_turn) ? next_cl : dcfn_detail::flip_cubeless_probs(next_cl);
                                    has_trial_cl = true;
                                }
                                break;
                            }
                            cur_b = next_b;
                            for (int b = 0; b < n_branches; ++b) {
                                if (!settled[b]) cur_ci[b] = flip_cube_perspective(cur_ci[b]);
                            }
                            sp_turn = !sp_turn;
                        }
                    } else {
                        // trunc_depth == 1: flip cube perspective to Step-1 board before leaf eval
                        for (int b = 0; b < n_branches; ++b) cur_ci[b] = flip_cube_perspective(init_ci[b]);
                    }

                    // --- Fused Leaf Truncation (shared summary & shared 2P/3P tree for surviving branches!) ---
                    if (!settled[0] || !settled[1]) {
                        bool leaf_act[2] = {!settled[0], (n_branches == 2 && !settled[1])};
                        DirectCubeDecision cds_leaf[2]{};
                        dcfn_v6::BoardSummaryV6 sum_leaf{};
                        eval_multi_branch_cube_v6(cur_b, cur_ci, leaf_act, n_branches, leaf_ply, /*is_leaf=*/true, cds_leaf, &sum_leaf);
                        for (int b = 0; b < n_branches; ++b) {
                            if (!leaf_act[b]) continue;
                            raw_sp[b] = sp_val_from_eq(b, cds_leaf[b].optimal_equity, cur_ci[b], sp_turn);
                            CubefulOutcomes opt_o{};
                            if (!cds_leaf[b].should_double) {
                                auto& cctx_o = get_compiled_ctx_v6(cur_ci[b], /*ica=*/false);
                                eval_summary_v6(sum_leaf, cctx_o, cur_ci[b], &opt_o);
                            } else if (!cds_leaf[b].should_take) {
                                opt_o.start_cube = std::max(1, cur_ci[b].cube_value);
                                opt_o.start_owner = dcfn_detail::owner_to_code(cur_ci[b].owner);
                                opt_o.p[0] = 1.0f;
                            } else {
                                CubeInfo tk_o = cur_ci[b];
                                tk_o.cube_value *= (cds_leaf[b].is_beaver ? 4 : 2);
                                tk_o.owner = CubeOwner::OPPONENT;
                                auto& cctx_o = get_compiled_ctx_v6(tk_o, /*ica=*/false);
                                CubefulOutcomes raw_tk_o{};
                                eval_summary_v6(sum_leaf, cctx_o, tk_o, &raw_tk_o);
                                opt_o = dcfn_detail::shift_outcomes_by_tiers(raw_tk_o, cds_leaf[b].is_beaver ? 2 : 1, cur_ci[b]);
                            }
                            auto sp_o = sp_turn ? opt_o : dcfn_detail::flip_outcomes(opt_o);
                            const int dk = dcfn_detail::tier_from_cubes(basis_cv[b], cur_ci[b].cube_value);
                            trial_out[b] = dcfn_detail::shift_outcomes_by_tiers(sp_o, dk, init_ci[b]);
                        }
                        if (want_cl && !has_trial_cl) {
                            std::array<float, 5> cl_l{};
                            float dummy_cl = 0.0f;
                            v6_.readout_cubeless5_from_summary(sum_leaf, cl_l, dummy_cl);
                            trial_cl = sp_turn ? cl_l : dcfn_detail::flip_cubeless_probs(cl_l);
                            has_trial_cl = true;
                        }
                    }

                    const double nd = raw_sp[0] - luck_sp[0];
                    if (fixed_trials) fixed_trials[tr] = nd;
                    if (legal_root) {
                        const double tk = raw_sp[1] - luck_sp[1];
                        acc.take_gap.add((is_money ? 2.0 : 1.0) * tk - nd, r0);
                        if (capped_beaver) nd_trials[tr] = nd;
                        else if (can_beaver(roller_ci)) acc.beaver_gap.add(4.0 * tk - nd, r0);
                    }
                    for (int b = 0; b < n_branches; ++b) {
                        acc.branch[b].add(raw_sp[b] - luck_sp[b], r0);
                        for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) {
                            acc.out78[b][k] += static_cast<double>(trial_out[b].p[k]);
                        }
                    }
                    if (want_cl) {
                        for (int k = 0; k < 5; ++k) acc.cl5[k] += static_cast<double>(trial_cl[k]);
                    }
                }
                if (hooks) hooks->trials_done(tr1 - tr0);
            }
        };

        if (nt <= 1) {
            worker_body();
        } else {
            multipy_parallel_run(nt, worker_body);
        }

        auto& branch = walk->branch;
        auto& take_gap = walk->take_gap;
        auto& beaver_gap = walk->beaver_gap;
        auto& tot_out78 = walk->out78;
        auto& tot_cl5 = walk->cl5;
        walk->trials = end_trial;
        for (int t = 0; t < nt; ++t) {
            const auto& acc = w_acc[static_cast<size_t>(t)];
            take_gap.merge(acc.take_gap);
            beaver_gap.merge(acc.beaver_gap);
            for (int b = 0; b < n_branches; ++b) {
                branch[b].merge(acc.branch[b]);
                for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) {
                    tot_out78[b][k] += w_acc[static_cast<size_t>(t)].out78[b][k];
                }
            }
            for (int k = 0; k < 5; ++k) tot_cl5[k] += w_acc[static_cast<size_t>(t)].cl5[k];
        }

        const double inv_n = 1.0 / static_cast<double>(end_trial);
        CubefulOutcomes outs_b[2]{};
        float eq_b[2]{0.0f, 0.0f};
        float se_b[2]{0.0f, 0.0f};
        for (int b = 0; b < n_branches; ++b) {
            outs_b[b].start_cube = std::max(1, init_ci[b].cube_value);
            outs_b[b].start_owner = dcfn_detail::owner_to_code(init_ci[b].owner);
            for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) {
                outs_b[b].p[k] = static_cast<float>(tot_out78[b][k] * inv_n);
            }
            const double mean_d = branch[b].sum * inv_n;
            const double se_d = branch[b].se(end_trial, stratified, trunc_depth);
            if (is_money) {
                eq_b[b] = static_cast<float>(mean_d);
                se_b[b] = static_cast<float>(se_d);
            } else {
                eq_b[b] = mwc2eq(std::clamp(static_cast<float>(mean_d), 0.0f, 1.0f),
                                 init_ci[b].match.away1, init_ci[b].match.away2,
                                 init_ci[b].cube_value, init_ci[b].match.is_crawford);
                const float eq_hi = mwc2eq(std::clamp(static_cast<float>(mean_d + se_d), 0.0f, 1.0f),
                                           init_ci[b].match.away1, init_ci[b].match.away2,
                                           init_ci[b].cube_value, init_ci[b].match.is_crawford);
                se_b[b] = std::abs(eq_hi - eq_b[b]);
            }
        }

        std::array<float, 5> cl_nd{};
        if (want_cl) {
            for (int k = 0; k < 5; ++k) cl_nd[k] = static_cast<float>(tot_cl5[k] * inv_n);
            dcfn_detail::clamp_cubeless_probs(cl_nd);
        }

        if (!legal_root) {
            DirectCubeDecision cd{eq_b[0], eq_b[0], 1.0f, eq_b[0], false, true, false, outs_b[0], outs_b[0], outs_b[0], se_b[0], 0.0f};
            if (want_cl) {
                cd.has_cubeless = true;
                cd.probs = cl_nd;
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_nd, roller_ci);
            }
            return cd;
        }

        DirectCubeDecision bv{};
        float bv_eq = std::numeric_limits<float>::infinity();
        if (capped_beaver && !is_cancelled()) {
            if (!walk->beaver) walk->beaver = std::make_unique<RolloutWalk>();
            auto& bv_trials = walk->beaver_trials;
            bv_trials.resize(static_cast<size_t>(end_trial));
            CubeInfo bc = init_ci[1];
            bc.cube_value *= 2;
            // A beaver leaves the opponent owning the cube, so this call
            // has one fixed branch and cannot recursively offer a double.
            bv = rollout_cube_fused_v6(start_board, bc, n_trials, trunc_depth,
                dec_ply, late_ply, late_thresh, leaf_ply, cube_ply, cube_late_ply,
                seed, n_inner_threads, hooks, walk->beaver.get(), bv_trials.data());
            bv_eq = 4.0f * bv.equity_nd;
            if (bv_eq < 2.0f * eq_b[1]) {
                // The mean decides whether to beaver, so pair all trials again.
                beaver_gap = {};
                for (int tr = 0; tr < end_trial; ++tr) {
                    // Incomplete blocks use the unstratified estimator.
                    beaver_gap.add(4.0 * bv_trials[tr] - nd_trials[tr], dice.first(tr % 36));
                }
            }
        }
        auto cd = dcfn_detail::combine_nd_take_direct(
            eq_b[0], eq_b[1], roller_ci, bv_eq, &outs_b[0], &outs_b[1],
            roller_ci.max_cube_value > 0 ? &bv.outcomes_nd : nullptr);
        const bool use_beaver = capped_beaver ? bv_eq < 2.0f * eq_b[1] : cd.is_beaver;
        const auto& gap = use_beaver ? beaver_gap : take_gap;
        cd.equity_nd_se = se_b[0];
        if (is_money && cd.is_beaver && cd.equity_dt <= -2.0f) {
            cd.equity_dt_se = 0.0f;
            cd.equity_double_gap_se = cd.equity_nd_se;
        } else {
            cd.equity_double_gap_se = gap_se_in_equity(
                gap.se(end_trial, stratified, trunc_depth), roller_ci);
            if (is_money) {
                const float take_se = (cd.is_beaver && roller_ci.max_cube_value > 0) ? bv.equity_nd_se : se_b[1];
                cd.equity_dt_se = (cd.is_beaver ? 4.0f : 2.0f) * take_se;
            } else {
                const auto& m = roller_ci.match;
                const float mwc_hi = eq2mwc(eq_b[1] + se_b[1], m.away1, m.away2, 2 * roller_ci.cube_value, m.is_crawford);
                const float dt_hi = mwc2eq(mwc_hi, m.away1, m.away2, roller_ci.cube_value, m.is_crawford);
                cd.equity_dt_se = std::abs(dt_hi - cd.equity_dt);
            }
        }
        if (want_cl) {
            cd.has_cubeless = true;
            cd.probs = cl_nd;
            cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_nd, roller_ci);
        }
        return cd;
    }

    // =========================================================================
    // DCFN v6: L2-Resident 22-Specialist Routed FP16 (F16C) Context-Factored Engine
    // =========================================================================
    // Secondary readouts must never evict contexts held by the fused roll evaluator.
    template<bool Secondary = false>
    dcfn_v6::CompiledCtxV6& get_compiled_ctx_v6(const CubeInfo& ci, bool ica) const {
        struct V6CtxSlot {
            uint64_t stamp = 0;
            dcfn_v6::CompiledCtxV6 cctx{};
        };
        // A consecutive batch of up to four contexts must stay resident
        // until all its readouts complete (2P roots and fused VR).
        static constexpr size_t WAYS = 8;
        static thread_local std::vector<V6CtxSlot> tls_cache;
        static thread_local uint64_t keys[WAYS]{};
        static thread_local uint64_t tls_stamp = 0;
        if (tls_cache.size() != WAYS) tls_cache.resize(WAYS);

        const uint64_t key = (dcfn_detail::context_key(engine_id_, ci) << 1) ^ (ica ? 1ULL : 0ULL);

        V6CtxSlot* hit = nullptr;
        size_t lru_w = 0;
        uint64_t min_st = std::numeric_limits<uint64_t>::max();
        for (size_t w = 0; w < WAYS; ++w) {
            auto& sl = tls_cache[w];
            if (sl.stamp && keys[w] == key && sl.cctx.cached_ica == ica && same_cube_slot_ci(sl.cctx.cached_ci, ci)) {
                hit = &sl;
                break;
            }
            if (sl.stamp < min_st) {
                min_st = sl.stamp;
                lru_w = w;
            }
        }
        if (!hit) {
            hit = &tls_cache[lru_w];
            keys[lru_w] = key;
            hit->cctx.cache_key = key;
            hit->cctx.cached_ci = ci;
            hit->cctx.cached_ica = ica;
            hit->cctx.has_mask_cache = false;
            hit->cctx.spec_val_mask = 0;
            hit->cctx.spec_out_mask = 0;
            dcfn_v6::encode_ctx23(ci, ica, dcfn_detail::universal_payoff_psi20, hit->cctx.ctx23);
        }
        hit->stamp = ++tls_stamp;
        return hit->cctx;
    }

    // A gammonless leaf shares the board trunk with the original evaluator.
    // Keep ordinary unlimited evaluation where the scoring rules coincide.
    float gammonless_value(const dcfn_v6::BoardSummaryV6& sum,
                           dcfn_v6::CompiledCtxV6& ctx, const CubeInfo& ci,
                           CubefulOutcomes* outcomes) const {
        const bool ica = ctx.cached_ica;
        auto value = [&](dcfn_v6::CompiledCtxV6& c, const CubeInfo& rules, CubefulOutcomes* out) {
            return v6_.eval_summary_for_ctx(sum, c, rules, dcfn_detail::outcome_structural_mask78,
                                            dcfn_detail::owner_to_code, out);
        };
        if (sum.limits.max_win == 1 && sum.limits.max_loss == 1) {
            CubeInfo normal = ci;
            normal.gammonless = Gammonless::Off;
            normal.jacoby = false;
            return value(get_compiled_ctx_v6<true>(normal, ica), normal, outcomes);
        }
        // The 78-way settlement head follows the live cube, even when the
        // win-only estimate comes from a separate DMP context.
        const bool use_zero = ci.gammonless == Gammonless::ZeroPrice && !cube_is_dead(ci);
        const float zero = outcomes || use_zero ? value(ctx, ci, outcomes) : 0.f;
        if (use_zero) return zero;
        const CubeInfo dmp{1, CubeOwner::CENTERED, {1, 1, true}};
        const float dead = std::clamp(value(get_compiled_ctx_v6<true>(dmp, false), dmp, nullptr), -1.f, 1.f);
        const float nd = gammonless_no_double(dead, ci);
        if (!ica || !can_double(ci) || ci.gammonless != Gammonless::Fitted) return nd;
        // At checker leaves the next roller can offer immediately. Use the
        // same frozen board features for the take and any capped beaver.
        CubeInfo taken = ci;
        taken.owner = CubeOwner::OPPONENT;
        taken.cube_value *= 2;
        const float take = gammonless_no_double(dead, taken);
        float beaver = 4.f * take;
        if (ci.max_cube_value && can_beaver(ci)) {
            taken.cube_value *= 2;
            beaver = 4.f * gammonless_no_double(dead, taken);
        }
        return dcfn_detail::combine_nd_take_direct(nd, take, ci, beaver).optimal_equity;
    }

    inline float eval_summary_v6(const dcfn_v6::BoardSummaryV6& sum,
                                 dcfn_v6::CompiledCtxV6& ctx, const CubeInfo& ci,
                                 CubefulOutcomes* outcomes) const {
        if (ci.singles_only()) return gammonless_value(sum, ctx, ci, outcomes);
        return v6_.eval_summary_for_ctx(sum, ctx, ci, dcfn_detail::outcome_structural_mask78,
                                        dcfn_detail::owner_to_code, outcomes);
    }

    void run_v6_grouped_trunks(const float* __restrict h0_stride_maxS,
                               int cnt,
                               const int32_t* __restrict uids,
                               dcfn_v6::BoardSummaryV6* __restrict summaries,
                               bool need_cl6 = true) const
    {
        if (cnt <= 0) return;
        if (cnt == 1) {
            auto& s0 = summaries[uids ? uids[0] : 0];
            v6_.forward_specialist_h0_to_head(s0.spec_id, h0_stride_maxS, 1, s0.head_buf, v6_.head_out, need_cl6);
            return;
        }

        const int nsp = v6_.total_specs;
        int sp_cnt[dcfn_v6::MAX_SPECS]{};
        int first_sid = -1;
        bool all_same = true;
        for (int k = 0; k < cnt; ++k) {
            const int sid = summaries[uids ? uids[k] : k].spec_id;
            ++sp_cnt[sid];
            if (k == 0) first_sid = sid;
            else if (sid != first_sid) all_same = false;
        }

        static thread_local std::vector<float> tls_grp_h0;
        static thread_local std::vector<float> tls_grp_head;
        static thread_local std::vector<int> tls_grp_orig;
        static thread_local std::vector<int> tls_grp_dst;

        if (all_same) {
            const int S_sp = v6_.specs[static_cast<size_t>(first_sid)].S;
            if (tls_grp_h0.size() < static_cast<size_t>(cnt) * static_cast<size_t>(S_sp)) {
                tls_grp_h0.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_S);
            }
            if (tls_grp_head.size() < static_cast<size_t>(cnt) * static_cast<size_t>(v6_.head_out)) {
                tls_grp_head.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_HEAD_OUT);
            }
            for (int k = 0; k < cnt; ++k) {
                std::memcpy(tls_grp_h0.data() + static_cast<size_t>(k) * static_cast<size_t>(S_sp),
                            h0_stride_maxS + static_cast<size_t>(k) * dcfn_v6::MAX_S,
                            static_cast<size_t>(S_sp) * sizeof(float));
            }
            v6_.forward_specialist_h0_to_head(first_sid, tls_grp_h0.data(), cnt, tls_grp_head.data(), v6_.head_out, need_cl6);
            for (int k = 0; k < cnt; ++k) {
                const int dst_i = uids ? uids[k] : k;
                std::memcpy(summaries[dst_i].head_buf,
                            tls_grp_head.data() + static_cast<size_t>(k) * static_cast<size_t>(v6_.head_out),
                            static_cast<size_t>(v6_.head_out) * sizeof(float));
            }
            return;
        }

        int sp_off[dcfn_v6::MAX_SPECS + 1]{};
        for (int s = 0; s < nsp; ++s) sp_off[s + 1] = sp_off[s] + sp_cnt[s];
        int sp_cur[dcfn_v6::MAX_SPECS]{};
        std::memcpy(sp_cur, sp_off, static_cast<size_t>(nsp) * sizeof(int));

        if (static_cast<int>(tls_grp_orig.size()) < cnt) {
            tls_grp_orig.resize(static_cast<size_t>(std::max(64, cnt)));
            tls_grp_dst.resize(static_cast<size_t>(std::max(64, cnt)));
        }
        if (tls_grp_h0.size() < static_cast<size_t>(cnt) * dcfn_v6::MAX_S) {
            tls_grp_h0.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_S);
        }
        if (tls_grp_head.size() < static_cast<size_t>(cnt) * static_cast<size_t>(v6_.head_out)) {
            tls_grp_head.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_HEAD_OUT);
        }

        for (int k = 0; k < cnt; ++k) {
            const int dst_i = uids ? uids[k] : k;
            const int sid = summaries[dst_i].spec_id;
            const int pos = sp_cur[sid]++;
            tls_grp_orig[static_cast<size_t>(pos)] = k;
            tls_grp_dst[static_cast<size_t>(pos)] = dst_i;
        }

        for (int sid = 0; sid < nsp; ++sid) {
            const int gn = sp_cnt[sid];
            if (gn <= 0) continue;
            const int g0 = sp_off[sid];
            if (gn == 1) {
                const int orig_k = tls_grp_orig[static_cast<size_t>(g0)];
                const int dst_i = tls_grp_dst[static_cast<size_t>(g0)];
                v6_.forward_specialist_h0_to_head(
                    sid, h0_stride_maxS + static_cast<size_t>(orig_k) * dcfn_v6::MAX_S,
                    1, summaries[dst_i].head_buf, v6_.head_out, need_cl6);
                continue;
            }
            const int S_sp = v6_.specs[static_cast<size_t>(sid)].S;
            for (int r = 0; r < gn; ++r) {
                const int orig_k = tls_grp_orig[static_cast<size_t>(g0 + r)];
                std::memcpy(tls_grp_h0.data() + static_cast<size_t>(r) * static_cast<size_t>(S_sp),
                            h0_stride_maxS + static_cast<size_t>(orig_k) * dcfn_v6::MAX_S,
                            static_cast<size_t>(S_sp) * sizeof(float));
            }
            v6_.forward_specialist_h0_to_head(sid, tls_grp_h0.data(), gn, tls_grp_head.data(), v6_.head_out, need_cl6);
            for (int r = 0; r < gn; ++r) {
                const int dst_i = tls_grp_dst[static_cast<size_t>(g0 + r)];
                std::memcpy(summaries[dst_i].head_buf,
                            tls_grp_head.data() + static_cast<size_t>(r) * static_cast<size_t>(v6_.head_out),
                            static_cast<size_t>(v6_.head_out) * sizeof(float));
            }
        }
    }

    float eval_v6_single_val(const Board& roller_board,
                             const CubeInfo& roller_ci,
                             bool ica,
                             CubefulOutcomes* out_outcomes = nullptr) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            if (over != GameResult::NOT_OVER || !ica || !can_double(roller_ci)) {
                if (out_outcomes) *out_outcomes = dcfn_detail::terminal_award_outcomes(award, roller_ci);
                return dcfn_detail::award_equity_norm(award, roller_ci);
            }
            CubeInfo tk = roller_ci;
            tk.cube_value = 2 * roller_ci.cube_value;
            tk.owner = CubeOwner::OPPONENT;
            const auto o_nd = out_outcomes ? dcfn_detail::terminal_award_outcomes(award, roller_ci) : CubefulOutcomes{};
            const auto o_tk = out_outcomes ? dcfn_detail::terminal_award_outcomes(award, tk) : CubefulOutcomes{};
            const auto cd = dcfn_detail::combine_nd_take_direct(
                dcfn_detail::award_equity_norm(award, roller_ci),
                dcfn_detail::award_equity_norm(award, tk),
                roller_ci, std::numeric_limits<float>::infinity(),
                out_outcomes ? &o_nd : nullptr,
                out_outcomes ? &o_tk : nullptr);
            if (out_outcomes) *out_outcomes = cd.outcomes_optimal;
            return cd.optimal_equity;
        }

        const Board post_b = flip(roller_board);
        dcfn_v6::BoardSummaryV6 sum{};
        v6_.encode_single_board_summary(roller_board, post_b, sum);
        auto& cctx = get_compiled_ctx_v6(roller_ci, ica);
        const float raw_v = eval_summary_v6(sum, cctx, roller_ci, out_outcomes);
        const auto bounds = dcfn_detail::structural_bounds(sum.limits, roller_ci);
        return (bounds.high - bounds.low <= 1e-6f) ? bounds.low : bounds.apply(raw_v);
    }

    DirectCubeDecision eval_cube_from_summary_v6(const dcfn_v6::BoardSummaryV6& sum,
                                                 const CubeInfo& roller_ci,
                                                 bool with_outcomes) const
    {
        const bool legal = can_double(roller_ci);
        const bool has_cap_bev = legal && roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci);
        const int n_br = !legal ? 1 : (has_cap_bev ? 3 : 2);

        CubeInfo br_ci[3];
        br_ci[0] = roller_ci;
        if (legal) {
            br_ci[1] = roller_ci;
            br_ci[1].cube_value = 2 * roller_ci.cube_value;
            br_ci[1].owner = CubeOwner::OPPONENT;
            if (has_cap_bev) {
                br_ci[2] = roller_ci;
                br_ci[2].cube_value = 4 * roller_ci.cube_value;
                br_ci[2].owner = CubeOwner::OPPONENT;
            }
        }

        CubefulOutcomes o_nd{}, o_tk{}, o_bv{};
        float eq_br[3]{};
        for (int b = 0; b < n_br; ++b) {
            auto& cctx = get_compiled_ctx_v6(br_ci[b], /*ica=*/false);
            CubefulOutcomes* out_ptr = !with_outcomes ? nullptr : (b == 0 ? &o_nd : (b == 1 ? &o_tk : &o_bv));
            const float raw_v = eval_summary_v6(sum, cctx, br_ci[b], out_ptr);
            const auto bnds = dcfn_detail::structural_bounds(sum.limits, br_ci[b]);
            eq_br[b] = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
        }

        DirectCubeDecision cd{};
        if (!legal) {
            cd = {eq_br[0], eq_br[0], 1.0f, eq_br[0], false, true, false, o_nd, o_nd, o_nd};
        } else {
            const float bev_cap = has_cap_bev ? (4.0f * eq_br[2]) : std::numeric_limits<float>::infinity();
            cd = dcfn_detail::combine_nd_take_direct(
                eq_br[0], eq_br[1], roller_ci, bev_cap,
                with_outcomes ? &o_nd : nullptr,
                with_outcomes ? &o_tk : nullptr,
                with_outcomes && has_cap_bev ? &o_bv : nullptr);
        }
        if (with_outcomes && v6_.has_cubeless6) {
            std::array<float, 5> cl_probs{};
            float dummy_cl = 0.0f;
            v6_.readout_cubeless5_from_summary(sum, cl_probs, dummy_cl);
            cd.has_cubeless = true;
            cd.probs = cl_probs;
            cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_probs, roller_ci);
        }
        return cd;
    }

    DirectCubeDecision eval_cube_1ply_v6(const Board& roller_board,
                                         const CubeInfo& roller_ci,
                                         bool with_outcomes) const
    {
        const Board post_b = flip(roller_board);
        dcfn_v6::BoardSummaryV6 sum{};
        v6_.encode_single_board_summary(roller_board, post_b, sum, -1, /*use_deep_cube=*/true);
        return eval_cube_from_summary_v6(sum, roller_ci, with_outcomes);
    }

    std::vector<DirectMoveEval> eval_checker_1ply_v6(const Board& mover_board,
                                                     int die1, int die2,
                                                     const CubeInfo& mover_ci,
                                                     bool with_outcomes) const
    {
        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<int> tls_nn_idx;
        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<dcfn_v6::BoardSummaryV6> tls_sum;

        tls_cands.clear();
        possible_boards_unsorted(mover_board, die1, die2, tls_cands);
        std::vector<DirectMoveEval> out;
        if (tls_cands.empty()) return out;

        const int n = static_cast<int>(tls_cands.size());
        out.resize(static_cast<size_t>(n));
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const bool opp_ica = can_double(opp_ci);

        tls_nn_idx.clear();
        for (int i = 0; i < n; ++i) {
            const Board& post_b = tls_cands[static_cast<size_t>(i)];
            const Board opp_b = flip(post_b);
            const GameResult over = check_game_over(opp_b);
            int award = static_cast<int>(over);
            if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
            if (award != 0) {
                if (over != GameResult::NOT_OVER || !opp_ica) {
                    const float opp_opt = dcfn_detail::award_equity_norm(award, opp_ci);
                    const auto opp_o = with_outcomes ? dcfn_detail::terminal_award_outcomes(award, opp_ci) : CubefulOutcomes{};
                    out[static_cast<size_t>(i)] = {post_b, -opp_opt, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(opp_o) : CubefulOutcomes{}};
                } else {
                    CubeInfo taken = opp_ci;
                    taken.cube_value = 2 * opp_ci.cube_value;
                    taken.owner = CubeOwner::OPPONENT;
                    const auto o_nd = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                    const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, opp_ci),
                        dcfn_detail::award_equity_norm(award, taken),
                        opp_ci, std::numeric_limits<float>::infinity(),
                        with_outcomes ? &o_nd : nullptr,
                        with_outcomes ? &o_tk : nullptr);
                    out[static_cast<size_t>(i)] = {post_b, -cd.optimal_equity, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(cd.outcomes_optimal) : CubefulOutcomes{}};
                }
                if (with_outcomes && v6_.has_cubeless6) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(award));
                    out[static_cast<size_t>(i)].has_cubeless = true;
                    out[static_cast<size_t>(i)].probs = mv_p;
                    out[static_cast<size_t>(i)].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
                continue;
            }
            tls_nn_idx.push_back(i);
        }

        const int nb = static_cast<int>(tls_nn_idx.size());
        if (nb > 0) {
            if (static_cast<int>(tls_sum.size()) < nb) tls_sum.resize(static_cast<size_t>(std::max(64, nb)));
            if (tls_h0.size() < static_cast<size_t>(nb) * dcfn_v6::MAX_S) {
                tls_h0.resize(static_cast<size_t>(std::max(64, nb)) * dcfn_v6::MAX_S);
            }

            if (nb == 1) {
                const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[0])];
                const Board opp_b = flip(post_b);
                v6_.encode_single_board_summary(opp_b, post_b, tls_sum[0]);
            } else if (nb == 2) {
                for (int slot = 0; slot < 2; ++slot) {
                    const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[static_cast<size_t>(slot)])];
                    const Board opp_b = flip(post_b);
                    auto& sum = tls_sum[static_cast<size_t>(slot)];
                    bool cf = false;
                    alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(opp_b, post_b, cf, g51, &sum.limits));
                    std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                    float* h0_dst = tls_h0.data() + static_cast<size_t>(slot) * dcfn_v6::MAX_S;
                    if (cf) {
                        v6_.race_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
                    } else {
                        v6_.cont_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
                    }
                }
                run_v6_grouped_trunks(tls_h0.data(), 2, nullptr, tls_sum.data());
            } else {
                const Board par_opp_b = flip(mover_board);
                bool pre_race = false;
                int base_front = 0;
                int par_bo4[4]{};
                alignas(64) float p0_base[dcfn_v6::MAX_S2];
                alignas(64) float par_g51[dcfn_v6::MAX_GLOB_DIM];
                const int par_spec = v6_.classify_board_v6(par_opp_b, mover_board, pre_race, par_g51, nullptr, nullptr, nullptr, 0, &base_front);
                const int par_stem_id = pre_race ? v6_.race_stem_for_spec(par_spec) : v6_.cont_stem_for_spec(par_spec);
                if (!pre_race) {
                    v6_.cont_stems[static_cast<size_t>(par_stem_id)].compute_preact(mover_board, par_g51, p0_base, par_bo4);
                } else {
                    v6_.race_stems[static_cast<size_t>(par_stem_id)].compute_preact(mover_board, par_g51, p0_base, par_bo4);
                }
                const float* base_aux80 = (!pre_race) ? (par_g51 + 7) : nullptr;

                for (int slot = 0; slot < nb; ++slot) {
                    const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[static_cast<size_t>(slot)])];
                    const Board opp_b = flip(post_b);
                    auto& sum = tls_sum[static_cast<size_t>(slot)];
                    bool cf = false;
                    alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
                        opp_b, post_b, cf, g51, &sum.limits,
                        base_aux80 ? &mover_board : nullptr, base_aux80, base_front));
                    std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                    float* h0_dst = tls_h0.data() + static_cast<size_t>(slot) * dcfn_v6::MAX_S;
                    if (cf) {
                        const int r_sid = v6_.race_stem_for_spec(sum.spec_id);
                        if (pre_race && r_sid == par_stem_id) {
                            v6_.race_stems[static_cast<size_t>(r_sid)].apply_full_delta_to_h0(mover_board, par_bo4, par_g51, post_b, g51, p0_base, h0_dst);
                        } else {
                            v6_.race_stems[static_cast<size_t>(r_sid)].compute_h0_direct(post_b, g51, h0_dst);
                        }
                    } else {
                        const int c_sid = v6_.cont_stem_for_spec(sum.spec_id);
                        if (!pre_race && c_sid == par_stem_id) {
                            v6_.cont_stems[static_cast<size_t>(c_sid)].apply_full_delta_to_h0(mover_board, par_bo4, par_g51, post_b, g51, p0_base, h0_dst);
                        } else {
                            v6_.cont_stems[static_cast<size_t>(c_sid)].compute_h0_direct(post_b, g51, h0_dst);
                        }
                    }
                }
                run_v6_grouped_trunks(tls_h0.data(), nb, nullptr, tls_sum.data());
            }

            auto& cctx = get_compiled_ctx_v6(opp_ci, opp_ica);
            const bool want_cl = with_outcomes && v6_.has_cubeless6;
            for (int j = 0; j < nb; ++j) {
                const int i = tls_nn_idx[static_cast<size_t>(j)];
                const auto& sum = tls_sum[static_cast<size_t>(j)];
                CubefulOutcomes opp_o{};
                const float raw_v = eval_summary_v6(sum, cctx, opp_ci, with_outcomes ? &opp_o : nullptr);
                const auto bnds = dcfn_detail::structural_bounds(sum.limits, opp_ci);
                const float opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
                out[static_cast<size_t>(i)] = {
                    tls_cands[static_cast<size_t>(i)],
                    -opp_opt,
                    0.0f,
                    with_outcomes ? dcfn_detail::flip_outcomes(opp_o) : CubefulOutcomes{}
                };
                if (want_cl) {
                    std::array<float, 5> opp_cl{};
                    float dummy_cl = 0.0f;
                    v6_.readout_cubeless5_from_summary(sum, opp_cl, dummy_cl);
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cl);
                    out[static_cast<size_t>(i)].has_cubeless = true;
                    out[static_cast<size_t>(i)].probs = mv_p;
                    out[static_cast<size_t>(i)].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
            }
        }

        std::sort(out.begin(), out.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = out[0].equity;
        for (auto& m : out) m.equity_diff = m.equity - best_eq;
        return out;
    }

public:
    struct V6LazyCubePack {
        uint8_t mode = 1;
        uint8_t has_cl = 0;
        uint8_t legal = 0;
        uint8_t pad0 = 0;
        float probs5[5]{};
        CubeInfo roller_ci{};
        float eq_nd = 0.0f;
        float eq_tk = 0.0f;
        float bev_cap = 0.0f;
        dcfn_v6::BoardSummaryV6 sum{};
    };

    struct V6LazyMoveHeader {
        uint8_t mode = 1;
        uint8_t has_cl = 0;
        uint8_t opp_ica = 0;
        uint8_t pad0 = 0;
        uint32_t nm = 0;
        CubeInfo opp_ci{};
    };

    struct V6LazyMoveItem {
        int32_t exact_award = 0;
        uint8_t is_game_over = 0;
        uint8_t pad[3]{};
        float probs5[5]{};
        dcfn_v6::BoardSummaryV6 sum{};
    };

    bool eval_cube_1ply_v6_lazy(const Board& roller_board,
                                const CubeInfo& roller_ci,
                                DirectCubeDecision& out_cd,
                                V6LazyCubePack& out_pack) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) return false;

        out_pack.mode = 1;
        out_pack.roller_ci = roller_ci;
        const Board post_b = flip(roller_board);
        v6_.encode_single_board_summary(roller_board, post_b, out_pack.sum, -1, /*use_deep_cube=*/true);

        const bool legal = can_double(roller_ci);
        const bool has_cap_bev = legal && roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci);
        const int n_br = !legal ? 1 : (has_cap_bev ? 3 : 2);
        out_pack.legal = legal ? 1u : 0u;

        CubeInfo br_ci[3];
        br_ci[0] = roller_ci;
        if (legal) {
            br_ci[1] = roller_ci;
            br_ci[1].cube_value = 2 * roller_ci.cube_value;
            br_ci[1].owner = CubeOwner::OPPONENT;
            if (has_cap_bev) {
                br_ci[2] = roller_ci;
                br_ci[2].cube_value = 4 * roller_ci.cube_value;
                br_ci[2].owner = CubeOwner::OPPONENT;
            }
        }

        float eq_br[3]{};
        for (int b = 0; b < n_br; ++b) {
            auto& cctx = get_compiled_ctx_v6(br_ci[b], /*ica=*/false);
            const float raw_v = eval_summary_v6(out_pack.sum, cctx, br_ci[b], nullptr);
            const auto bnds = dcfn_detail::structural_bounds(out_pack.sum.limits, br_ci[b]);
            eq_br[b] = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
        }
        out_pack.eq_nd = eq_br[0];
        out_pack.eq_tk = eq_br[1];
        out_pack.bev_cap = has_cap_bev ? (4.0f * eq_br[2]) : std::numeric_limits<float>::infinity();

        if (!legal) {
            out_cd = {eq_br[0], eq_br[0], 1.0f, eq_br[0], false, true, false, {}, {}, {}};
        } else {
            out_cd = dcfn_detail::combine_nd_take_direct(
                eq_br[0], eq_br[1], roller_ci, out_pack.bev_cap, nullptr, nullptr);
        }
        if (v6_.has_cubeless6) {
            std::array<float, 5> cl_probs{};
            float dummy_cl = 0.0f;
            v6_.readout_cubeless5_from_summary(out_pack.sum, cl_probs, dummy_cl);
            out_cd.has_cubeless = true;
            out_cd.probs = cl_probs;
            out_cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_probs, roller_ci);
            out_pack.has_cl = 1u;
            for (int k = 0; k < 5; ++k) out_pack.probs5[k] = cl_probs[k];
        } else {
            out_pack.has_cl = 0u;
        }
        return true;
    }

    void materialize_v6_cube_outcomes(const V6LazyCubePack& pack,
                                      CubefulOutcomes& out_nd,
                                      CubefulOutcomes& out_dt,
                                      CubefulOutcomes& out_opt) const
    {
        auto& cctx0 = get_compiled_ctx_v6(pack.roller_ci, /*ica=*/false);
        eval_summary_v6(pack.sum, cctx0, pack.roller_ci, &out_nd);
        if (!pack.legal) {
            out_dt = out_nd;
            out_opt = out_nd;
            return;
        }
        CubeInfo tk_ci = pack.roller_ci;
        const bool capped_beaver = pack.roller_ci.max_cube_value > 0 &&
            pack.bev_cap < 2.0f * pack.eq_tk && pack.bev_cap <= 1.0f;
        tk_ci.cube_value = (capped_beaver ? 4 : 2) * pack.roller_ci.cube_value;
        tk_ci.owner = CubeOwner::OPPONENT;
        CubefulOutcomes o_tk{};
        auto& cctx1 = get_compiled_ctx_v6(tk_ci, /*ica=*/false);
        eval_summary_v6(pack.sum, cctx1, tk_ci, &o_tk);
        const auto cd = dcfn_detail::combine_nd_take_direct(
            pack.eq_nd, pack.eq_tk, pack.roller_ci, pack.bev_cap, &out_nd, &o_tk);
        out_dt = cd.outcomes_dt;
        out_opt = cd.outcomes_optimal;
    }

    void eval_checker_1ply_v6_lazy(const Board& mover_board,
                                   int die1, int die2,
                                   const CubeInfo& mover_ci,
                                   std::vector<DirectMoveEval>& out_mvs,
                                   std::vector<V6LazyMoveItem>& out_lazy_sorted,
                                   V6LazyMoveHeader& out_hdr) const
    {
        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<int> tls_nn_idx;
        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<V6LazyMoveItem> tls_items;
        static thread_local std::vector<DirectMoveEval> tls_mvs;
        static thread_local std::vector<int> tls_ord;

        out_mvs.clear();
        out_lazy_sorted.clear();
        tls_cands.clear();
        possible_boards_unsorted(mover_board, die1, die2, tls_cands);
        const int n = static_cast<int>(tls_cands.size());
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const bool opp_ica = can_double(opp_ci);
        const bool want_cl = v6_.has_cubeless6;

        out_hdr.mode = 1;
        out_hdr.has_cl = want_cl ? 1u : 0u;
        out_hdr.opp_ica = opp_ica ? 1u : 0u;
        out_hdr.nm = static_cast<uint32_t>(n);
        out_hdr.opp_ci = opp_ci;
        if (n == 0) return;

        if (static_cast<int>(tls_items.size()) < n) tls_items.resize(static_cast<size_t>(std::max(64, n)));
        tls_mvs.resize(static_cast<size_t>(n));
        tls_nn_idx.clear();

        for (int i = 0; i < n; ++i) {
            const Board& post_b = tls_cands[static_cast<size_t>(i)];
            const Board opp_b = flip(post_b);
            const GameResult over = check_game_over(opp_b);
            int award = static_cast<int>(over);
            if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
            auto& it = tls_items[static_cast<size_t>(i)];
            it.exact_award = award;
            it.is_game_over = (over != GameResult::NOT_OVER) ? 1u : 0u;
            if (award != 0) {
                float eq_mv = 0.0f;
                if (over != GameResult::NOT_OVER || !opp_ica) {
                    eq_mv = -dcfn_detail::award_equity_norm(award, opp_ci);
                } else {
                    CubeInfo taken = opp_ci;
                    taken.cube_value = 2 * opp_ci.cube_value;
                    taken.owner = CubeOwner::OPPONENT;
                    eq_mv = -dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, opp_ci),
                        dcfn_detail::award_equity_norm(award, taken),
                        opp_ci).optimal_equity;
                }
                auto& mv = tls_mvs[static_cast<size_t>(i)];
                mv.board = post_b;
                mv.equity = eq_mv;
                mv.equity_diff = 0.0f;
                mv.eval_ply = 1;
                mv.has_cubeless = want_cl;
                if (want_cl) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(award));
                    mv.probs = mv_p;
                    mv.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                    for (int k = 0; k < 5; ++k) it.probs5[k] = mv_p[k];
                }
                continue;
            }
            tls_nn_idx.push_back(i);
        }

        const int nb = static_cast<int>(tls_nn_idx.size());
        if (nb > 0) {
            static thread_local std::vector<dcfn_v6::BoardSummaryV6> tls_sum;
            if (static_cast<int>(tls_sum.size()) < nb) tls_sum.resize(static_cast<size_t>(std::max(64, nb)));
            if (tls_h0.size() < static_cast<size_t>(nb) * dcfn_v6::MAX_S) {
                tls_h0.resize(static_cast<size_t>(std::max(64, nb)) * dcfn_v6::MAX_S);
            }
            if (nb == 1) {
                const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[0])];
                v6_.encode_single_board_summary(flip(post_b), post_b, tls_sum[0]);
            } else if (nb == 2) {
                for (int slot = 0; slot < 2; ++slot) {
                    const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[static_cast<size_t>(slot)])];
                    const Board opp_b = flip(post_b);
                    auto& sum = tls_sum[static_cast<size_t>(slot)];
                    bool cf = false;
                    alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(opp_b, post_b, cf, g51, &sum.limits));
                    std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                    float* h0_dst = tls_h0.data() + static_cast<size_t>(slot) * dcfn_v6::MAX_S;
                    if (cf) {
                        v6_.race_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
                    } else {
                        v6_.cont_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
                    }
                }
                run_v6_grouped_trunks(tls_h0.data(), 2, nullptr, tls_sum.data());
            } else {
                const Board par_opp_b = flip(mover_board);
                bool pre_race = false;
                int base_front = 0;
                int par_bo4[4]{};
                alignas(64) float p0_base[dcfn_v6::MAX_S2];
                alignas(64) float par_g51[dcfn_v6::MAX_GLOB_DIM];
                const int par_spec = v6_.classify_board_v6(par_opp_b, mover_board, pre_race, par_g51, nullptr, nullptr, nullptr, 0, &base_front);
                const int par_stem_id = pre_race ? v6_.race_stem_for_spec(par_spec) : v6_.cont_stem_for_spec(par_spec);
                if (!pre_race) v6_.cont_stems[static_cast<size_t>(par_stem_id)].compute_preact(mover_board, par_g51, p0_base, par_bo4);
                else           v6_.race_stems[static_cast<size_t>(par_stem_id)].compute_preact(mover_board, par_g51, p0_base, par_bo4);
                const float* base_aux80 = (!pre_race) ? (par_g51 + 7) : nullptr;

                for (int slot = 0; slot < nb; ++slot) {
                    const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[static_cast<size_t>(slot)])];
                    const Board opp_b = flip(post_b);
                    auto& sum = tls_sum[static_cast<size_t>(slot)];
                    bool cf = false;
                    alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
                        opp_b, post_b, cf, g51, &sum.limits,
                        base_aux80 ? &mover_board : nullptr, base_aux80, base_front));
                    std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                    float* h0_dst = tls_h0.data() + static_cast<size_t>(slot) * dcfn_v6::MAX_S;
                    if (cf) {
                        const int r_sid = v6_.race_stem_for_spec(sum.spec_id);
                        if (pre_race && r_sid == par_stem_id) {
                            v6_.race_stems[static_cast<size_t>(r_sid)].apply_full_delta_to_h0(mover_board, par_bo4, par_g51, post_b, g51, p0_base, h0_dst);
                        } else {
                            v6_.race_stems[static_cast<size_t>(r_sid)].compute_h0_direct(post_b, g51, h0_dst);
                        }
                    } else {
                        const int c_sid = v6_.cont_stem_for_spec(sum.spec_id);
                        if (!pre_race && c_sid == par_stem_id) {
                            v6_.cont_stems[static_cast<size_t>(c_sid)].apply_full_delta_to_h0(mover_board, par_bo4, par_g51, post_b, g51, p0_base, h0_dst);
                        } else {
                            v6_.cont_stems[static_cast<size_t>(c_sid)].compute_h0_direct(post_b, g51, h0_dst);
                        }
                    }
                }
                run_v6_grouped_trunks(tls_h0.data(), nb, nullptr, tls_sum.data());
            }

            auto& cctx = get_compiled_ctx_v6(opp_ci, opp_ica);
            for (int j = 0; j < nb; ++j) {
                const int i = tls_nn_idx[static_cast<size_t>(j)];
                const auto& sum = tls_sum[static_cast<size_t>(j)];
                const float raw_v = eval_summary_v6(sum, cctx, opp_ci, nullptr);
                const auto bnds = dcfn_detail::structural_bounds(sum.limits, opp_ci);
                const float opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);

                auto& mv = tls_mvs[static_cast<size_t>(i)];
                mv.board = tls_cands[static_cast<size_t>(i)];
                mv.equity = -opp_opt;
                mv.equity_diff = 0.0f;
                mv.eval_ply = 1;
                mv.has_cubeless = want_cl;

                auto& it = tls_items[static_cast<size_t>(i)];
                it.sum = sum;
                if (want_cl) {
                    std::array<float, 5> opp_cl{};
                    float dummy_cl = 0.0f;
                    v6_.readout_cubeless5_from_summary(sum, opp_cl, dummy_cl);
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cl);
                    mv.probs = mv_p;
                    mv.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                    for (int k = 0; k < 5; ++k) it.probs5[k] = mv_p[k];
                }
            }
        }

        tls_ord.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) tls_ord[static_cast<size_t>(i)] = i;
        std::sort(tls_ord.begin(), tls_ord.end(), [&](int a, int b) {
            const auto& ma = tls_mvs[static_cast<size_t>(a)];
            const auto& mb = tls_mvs[static_cast<size_t>(b)];
            if (ma.equity != mb.equity) return ma.equity > mb.equity;
            return ma.board < mb.board;
        });

        out_mvs.resize(static_cast<size_t>(n));
        out_lazy_sorted.resize(static_cast<size_t>(n));
        const float best_eq = tls_mvs[static_cast<size_t>(tls_ord[0])].equity;
        for (int k = 0; k < n; ++k) {
            const int src = tls_ord[static_cast<size_t>(k)];
            out_mvs[static_cast<size_t>(k)] = tls_mvs[static_cast<size_t>(src)];
            out_mvs[static_cast<size_t>(k)].equity_diff = out_mvs[static_cast<size_t>(k)].equity - best_eq;
            out_lazy_sorted[static_cast<size_t>(k)] = tls_items[static_cast<size_t>(src)];
        }
    }

    CubefulOutcomes materialize_v6_move_outcome(const V6LazyMoveHeader& hdr,
                                                const V6LazyMoveItem& item) const
    {
        const bool opp_ica = hdr.opp_ica != 0;
        if (item.exact_award != 0) {
            if (item.is_game_over || !opp_ica) {
                return dcfn_detail::flip_outcomes(dcfn_detail::terminal_award_outcomes(item.exact_award, hdr.opp_ci));
            }
            CubeInfo taken = hdr.opp_ci;
            taken.cube_value = 2 * hdr.opp_ci.cube_value;
            taken.owner = CubeOwner::OPPONENT;
            const auto o_nd = dcfn_detail::terminal_award_outcomes(item.exact_award, hdr.opp_ci);
            const auto o_tk = dcfn_detail::terminal_award_outcomes(item.exact_award, taken);
            const auto cd = dcfn_detail::combine_nd_take_direct(
                dcfn_detail::award_equity_norm(item.exact_award, hdr.opp_ci),
                dcfn_detail::award_equity_norm(item.exact_award, taken),
                hdr.opp_ci, std::numeric_limits<float>::infinity(), &o_nd, &o_tk);
            return dcfn_detail::flip_outcomes(cd.outcomes_optimal);
        }
        auto& cctx = get_compiled_ctx_v6(hdr.opp_ci, opp_ica);
        CubefulOutcomes opp_o{};
        eval_summary_v6(item.sum, cctx, hdr.opp_ci, &opp_o);
        return dcfn_detail::flip_outcomes(opp_o);
    }

    template <typename ReqStruct>
    void eval_checker_1ply_chunk_v6(const ReqStruct* reqs,
                                    size_t n_turns,
                                    bool with_outcomes,
                                    std::vector<DirectMoveEval>* outs) const
    {
        struct PendCandV6 {
            size_t turn_idx;
            int cand_idx;
            CubeInfo mover_ci;
            CubeInfo opp_ci;
            bool opp_ica;
        };
        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<int> tls_nn_idx;
        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<dcfn_v6::BoardSummaryV6> tls_sum;
        static thread_local std::vector<PendCandV6> tls_pend;

        tls_pend.clear();
        for (size_t t = 0; t < n_turns; ++t) {
            const Board& mover_board = reqs[t].b;
            const CubeInfo& mover_ci = reqs[t].ci;
            auto& out = outs[t];
            out.clear();

            tls_cands.clear();
            possible_boards_unsorted(mover_board, reqs[t].d1, reqs[t].d2, tls_cands);
            if (tls_cands.empty()) continue;

            const int n = static_cast<int>(tls_cands.size());
            out.resize(static_cast<size_t>(n));
            const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
            const bool opp_ica = can_double(opp_ci);

            tls_nn_idx.clear();
            for (int i = 0; i < n; ++i) {
                const Board& post_b = tls_cands[static_cast<size_t>(i)];
                const Board opp_b = flip(post_b);
                const GameResult over = check_game_over(opp_b);
                int award = static_cast<int>(over);
                if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
                if (award != 0) {
                    if (over != GameResult::NOT_OVER || !opp_ica) {
                        const float opp_opt = dcfn_detail::award_equity_norm(award, opp_ci);
                        const auto opp_o = with_outcomes ? dcfn_detail::terminal_award_outcomes(award, opp_ci) : CubefulOutcomes{};
                        out[static_cast<size_t>(i)] = {post_b, -opp_opt, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(opp_o) : CubefulOutcomes{}};
                    } else {
                        CubeInfo taken = opp_ci;
                        taken.cube_value = 2 * opp_ci.cube_value;
                        taken.owner = CubeOwner::OPPONENT;
                        const auto o_nd = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                        const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                        const auto cd = dcfn_detail::combine_nd_take_direct(
                            dcfn_detail::award_equity_norm(award, opp_ci),
                            dcfn_detail::award_equity_norm(award, taken),
                            opp_ci, std::numeric_limits<float>::infinity(),
                            with_outcomes ? &o_nd : nullptr,
                            with_outcomes ? &o_tk : nullptr);
                        out[static_cast<size_t>(i)] = {post_b, -cd.optimal_equity, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(cd.outcomes_optimal) : CubefulOutcomes{}};
                    }
                    if (with_outcomes && v6_.has_cubeless6) {
                        const auto mv_p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(award));
                        out[static_cast<size_t>(i)].has_cubeless = true;
                        out[static_cast<size_t>(i)].probs = mv_p;
                        out[static_cast<size_t>(i)].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                    }
                    continue;
                }
                out[static_cast<size_t>(i)].board = post_b;
                tls_nn_idx.push_back(i);
            }

            const int nb = static_cast<int>(tls_nn_idx.size());
            if (nb == 0) continue;

            const size_t base_slot = tls_pend.size();
            if (tls_sum.size() < base_slot + static_cast<size_t>(nb)) {
                const size_t cap = std::max<size_t>(256u, base_slot + static_cast<size_t>(nb) + 128u);
                tls_sum.resize(cap);
                tls_h0.resize(cap * dcfn_v6::MAX_S);
            }

            if (nb <= 2) {
                for (int s = 0; s < nb; ++s) {
                    const int ci_idx = tls_nn_idx[static_cast<size_t>(s)];
                    const Board& post_b = tls_cands[static_cast<size_t>(ci_idx)];
                    const Board opp_b = flip(post_b);
                    const size_t gslot = base_slot + static_cast<size_t>(s);
                    auto& sum = tls_sum[gslot];
                    bool cf = false;
                    alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(opp_b, post_b, cf, g51, &sum.limits));
                    std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                    float* h0_dst = tls_h0.data() + gslot * dcfn_v6::MAX_S;
                    if (cf) {
                        v6_.race_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
                    } else {
                        v6_.cont_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
                    }
                    tls_pend.push_back({t, ci_idx, mover_ci, opp_ci, opp_ica});
                }
            } else {
                const Board par_opp_b = flip(mover_board);
                bool pre_race = false;
                int base_front = 0;
                int par_bo4[4]{};
                alignas(64) float p0_base[dcfn_v6::MAX_S2];
                alignas(64) float par_g51[dcfn_v6::MAX_GLOB_DIM];
                const int par_spec = v6_.classify_board_v6(par_opp_b, mover_board, pre_race, par_g51, nullptr, nullptr, nullptr, 0, &base_front);
                const int par_stem_id = pre_race ? v6_.race_stem_for_spec(par_spec) : v6_.cont_stem_for_spec(par_spec);
                if (!pre_race) {
                    v6_.cont_stems[static_cast<size_t>(par_stem_id)].compute_preact(mover_board, par_g51, p0_base, par_bo4);
                } else {
                    v6_.race_stems[static_cast<size_t>(par_stem_id)].compute_preact(mover_board, par_g51, p0_base, par_bo4);
                }
                const float* base_aux80 = (!pre_race) ? (par_g51 + 7) : nullptr;

                for (int s = 0; s < nb; ++s) {
                    const int ci_idx = tls_nn_idx[static_cast<size_t>(s)];
                    const Board& post_b = tls_cands[static_cast<size_t>(ci_idx)];
                    const Board opp_b = flip(post_b);
                    const size_t gslot = base_slot + static_cast<size_t>(s);
                    auto& sum = tls_sum[gslot];
                    bool cf = false;
                    alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
                        opp_b, post_b, cf, g51, &sum.limits,
                        base_aux80 ? &mover_board : nullptr, base_aux80, base_front));
                    std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                    float* h0_dst = tls_h0.data() + gslot * dcfn_v6::MAX_S;
                    if (cf) {
                        const int r_sid = v6_.race_stem_for_spec(sum.spec_id);
                        if (pre_race && r_sid == par_stem_id) {
                            v6_.race_stems[static_cast<size_t>(r_sid)].apply_full_delta_to_h0(mover_board, par_bo4, par_g51, post_b, g51, p0_base, h0_dst);
                        } else {
                            v6_.race_stems[static_cast<size_t>(r_sid)].compute_h0_direct(post_b, g51, h0_dst);
                        }
                    } else {
                        const int c_sid = v6_.cont_stem_for_spec(sum.spec_id);
                        if (!pre_race && c_sid == par_stem_id) {
                            v6_.cont_stems[static_cast<size_t>(c_sid)].apply_full_delta_to_h0(mover_board, par_bo4, par_g51, post_b, g51, p0_base, h0_dst);
                        } else {
                            v6_.cont_stems[static_cast<size_t>(c_sid)].compute_h0_direct(post_b, g51, h0_dst);
                        }
                    }
                    tls_pend.push_back({t, ci_idx, mover_ci, opp_ci, opp_ica});
                }
            }
        }

        const int tot_nn = static_cast<int>(tls_pend.size());
        if (tot_nn > 0) {
            run_v6_grouped_trunks(tls_h0.data(), tot_nn, nullptr, tls_sum.data());
            const bool want_cl = with_outcomes && v6_.has_cubeless6;
            for (int j = 0; j < tot_nn; ++j) {
                const auto& pd = tls_pend[static_cast<size_t>(j)];
                const auto& sum = tls_sum[static_cast<size_t>(j)];
                auto& mv = outs[pd.turn_idx][static_cast<size_t>(pd.cand_idx)];
                auto& cctx = get_compiled_ctx_v6(pd.opp_ci, pd.opp_ica);
                CubefulOutcomes opp_o{};
                const float raw_v = eval_summary_v6(sum, cctx, pd.opp_ci, with_outcomes ? &opp_o : nullptr);
                const auto bnds = dcfn_detail::structural_bounds(sum.limits, pd.opp_ci);
                const float opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
                mv.equity = -opp_opt;
                mv.equity_diff = 0.0f;
                if (with_outcomes) {
                    mv.outcomes = dcfn_detail::flip_outcomes(opp_o);
                    if (want_cl) {
                        std::array<float, 5> opp_cl{};
                        float dummy_cl = 0.0f;
                        v6_.readout_cubeless5_from_summary(sum, opp_cl, dummy_cl);
                        const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cl);
                        mv.has_cubeless = true;
                        mv.probs = mv_p;
                        mv.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, pd.mover_ci);
                    }
                }
            }
        }

        for (size_t t = 0; t < n_turns; ++t) {
            auto& out = outs[t];
            if (out.empty()) continue;
            std::sort(out.begin(), out.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
                if (a.equity != b.equity) return a.equity > b.equity;
                return a.board < b.board;
            });
            const float best_eq = out[0].equity;
            for (auto& m : out) m.equity_diff = m.equity - best_eq;
        }
    }

    template <typename ReqStruct>
    void eval_cube_1ply_chunk_v6(const ReqStruct* reqs,
                                 size_t n_pos,
                                 bool with_outcomes,
                                 DirectCubeDecision* outs) const
    {
        static thread_local std::vector<size_t> tls_live_pos;
        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<dcfn_v6::BoardSummaryV6> tls_sum;

        tls_live_pos.clear();
        if (tls_sum.size() < n_pos) {
            const size_t cap = std::max<size_t>(32u, n_pos + 8u);
            tls_sum.resize(cap);
            tls_h0.resize(cap * dcfn_v6::MAX_S);
        }

        for (size_t i = 0; i < n_pos; ++i) {
            const Board& rb = reqs[i].b;
            const CubeInfo& rci = reqs[i].ci;
            const GameResult over = check_game_over(rb);
            int award = static_cast<int>(over);
            if (!award) award = ridge_detail::certain_next_award(rb, player_borne_off(rb));
            if (award != 0) {
                outs[i] = evaluate_cube_1ply(rb, rci, with_outcomes);
                continue;
            }
            const size_t slot = tls_live_pos.size();
            const Board post_b = flip(rb);
            auto& sum = tls_sum[slot];
            bool cf = false;
            alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
            sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(rb, post_b, cf, g51, &sum.limits));
            std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
            float* h0_dst = tls_h0.data() + slot * dcfn_v6::MAX_S;
            if (cf) {
                v6_.race_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
            } else if (v6_.has_deep_cube_v63 && sum.spec_id >= 29 && sum.spec_id < 35) {
                const int loc = sum.spec_id - 29;
                v6_.deep_cube_stems[static_cast<size_t>(loc)].compute_h0_direct(post_b, g51, h0_dst);
                sum.spec_id = static_cast<int16_t>(v6_.n_specs + loc);
            } else {
                v6_.cont_stem_for(sum.spec_id).compute_h0_direct(post_b, g51, h0_dst);
            }
            tls_live_pos.push_back(i);
        }

        const int tot_live = static_cast<int>(tls_live_pos.size());
        if (tot_live <= 0) return;

        run_v6_grouped_trunks(tls_h0.data(), tot_live, nullptr, tls_sum.data());

        for (int s = 0; s < tot_live; ++s) {
            const size_t pos_idx = tls_live_pos[static_cast<size_t>(s)];
            const CubeInfo& rci = reqs[pos_idx].ci;
            const auto& sum = tls_sum[static_cast<size_t>(s)];

            outs[pos_idx] = eval_cube_from_summary_v6(sum, rci, with_outcomes);
        }
    }

private:
    float eval_v6_21rolls(const Board& roller_b,
                          const CubeInfo& roller_ci,
                          const BearoffDB* train_bdb,
                          float* out_roll_eq21 = nullptr,
                          Board* out_roll_post21 = nullptr,
                          uint8_t* out_roll_has21 = nullptr) const
    {
        const GameResult over0 = check_game_over(roller_b);
        if (over0 != GameResult::NOT_OVER) {
            const float v = dcfn_detail::award_equity_norm(static_cast<int>(over0), roller_ci);
            if (out_roll_eq21) for (int r = 0; r < 21; ++r) out_roll_eq21[r] = v;
            if (out_roll_has21) std::memset(out_roll_has21, 0, 21);
            return v;
        }
        if (train_bdb && train_bdb->is_loaded() && cube_is_dead(roller_ci) && train_bdb->is_bearoff(roller_b) && !out_roll_post21) {
            const auto p = train_bdb->lookup_probs(roller_b, /*post_move=*/false);
            float v = 0.0f;
            if (roller_ci.is_money()) {
                v = 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
            } else {
                const float mwc = cubeless_mwc(p, roller_ci.match.away1, roller_ci.match.away2,
                                               roller_ci.cube_value, roller_ci.match.is_crawford);
                v = mwc2eq(mwc, roller_ci.match.away1, roller_ci.match.away2,
                           roller_ci.cube_value, roller_ci.match.is_crawford);
            }
            if (out_roll_eq21) for (int r = 0; r < 21; ++r) out_roll_eq21[r] = v;
            return v;
        }

        const CubeInfo opp_ci = flip_cube_perspective(roller_ci);
        const bool opp_ica = can_double(opp_ci);
        const bool opp_dead_bdb = (train_bdb && train_bdb->is_loaded() && cube_is_dead(opp_ci));

        const Board par_opp_b = flip(roller_b);
        bool pre_race = false;
        int base_front = 0;
        int root_regime20 = -1;
        int par_bo4[4]{};
        alignas(64) float p0_base[dcfn_v6::MAX_S2];
        alignas(64) float par_g51[dcfn_v6::MAX_GLOB_DIM];
        const int par_spec = v6_.classify_board_v6(par_opp_b, roller_b, pre_race, par_g51, nullptr, nullptr, nullptr, 0, &base_front, -1, &root_regime20);
        const int par_stem_id = pre_race ? v6_.race_stem_for_spec(par_spec) : v6_.cont_stem_for_spec(par_spec);
        if (!pre_race) {
            v6_.cont_stems[static_cast<size_t>(par_stem_id)].compute_preact(roller_b, par_g51, p0_base, par_bo4);
        } else {
            v6_.race_stems[static_cast<size_t>(par_stem_id)].compute_preact(roller_b, par_g51, p0_base, par_bo4);
        }
        const float* base_aux80 = (!pre_race) ? (par_g51 + 7) : nullptr;

        struct RollUidRef { int8_t roll_idx; int16_t uid; };
        static thread_local std::vector<Board> tls_uniq_pb;
        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<dcfn_v6::BoardSummaryV6> tls_sum;
        static thread_local std::vector<RollUidRef> tls_refs;
        static thread_local std::vector<Board> tls_cands;
        tls_uniq_pb.clear();
        tls_refs.clear();
        if (tls_sum.size() < 512u) {
            tls_sum.resize(512u);
            tls_h0.resize(512u * dcfn_v6::MAX_S);
        }

        static constexpr size_t DEDUP_SZ = 1024;
        uint64_t ht_key[DEDUP_SZ]{};
        int16_t ht_uid[DEDUP_SZ];

        float best_eq[21];
        Board best_post[21]{};
        uint8_t has_mv[21]{};
        for (int r = 0; r < 21; ++r) best_eq[r] = -1e30f;
        bool need_pass_eval = false;

        for (int r = 0; r < 21; ++r) {
            const auto& rl = dcfn_detail::ROLLS_21[r];
            tls_cands.clear();
            possible_boards_unsorted(roller_b, rl.d1, rl.d2, tls_cands);
            if (tls_cands.empty()) {
                has_mv[r] = 0;
                need_pass_eval = true;
                continue;
            }
            has_mv[r] = 1;
            for (const Board& pb : tls_cands) {
                const uint64_t hk = dcfn_detail::hash_board26_fast(pb);
                size_t idx = static_cast<size_t>(hk) & (DEDUP_SZ - 1u);
                int16_t hit_uid = -1;
                while (ht_key[idx] != 0ULL) {
                    if (ht_key[idx] == hk && tls_uniq_pb[static_cast<size_t>(ht_uid[idx])] == pb) {
                        hit_uid = ht_uid[idx];
                        break;
                    }
                    idx = (idx + 1u) & (DEDUP_SZ - 1u);
                }
                if (hit_uid >= 0) {
                    tls_refs.push_back({static_cast<int8_t>(r), hit_uid});
                    continue;
                }

                const Board ob = flip(pb);
                const GameResult gov = check_game_over(ob);
                int aw = static_cast<int>(gov);
                if (!aw) aw = ridge_detail::certain_next_award(ob, player_borne_off(ob));
                if (aw != 0) {
                    float eq_c = 0.0f;
                    if (gov != GameResult::NOT_OVER || !opp_ica) {
                        eq_c = -dcfn_detail::award_equity_norm(aw, opp_ci);
                    } else {
                        CubeInfo tk = opp_ci;
                        tk.cube_value = 2 * opp_ci.cube_value;
                        tk.owner = CubeOwner::OPPONENT;
                        eq_c = -dcfn_detail::combine_nd_take_direct(
                            dcfn_detail::award_equity_norm(aw, opp_ci),
                            dcfn_detail::award_equity_norm(aw, tk),
                            opp_ci).optimal_equity;
                    }
                    if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                        best_eq[r] = eq_c;
                        best_post[r] = pb;
                    }
                    continue;
                }
                if (opp_dead_bdb && train_bdb->is_bearoff(ob)) {
                    const auto p = train_bdb->lookup_probs(ob, /*post_move=*/false);
                    float opp_v = 0.0f;
                    if (opp_ci.is_money()) {
                        opp_v = 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
                    } else {
                        const float mwc = cubeless_mwc(p, opp_ci.match.away1, opp_ci.match.away2,
                                                       opp_ci.cube_value, opp_ci.match.is_crawford);
                        opp_v = mwc2eq(mwc, opp_ci.match.away1, opp_ci.match.away2,
                                       opp_ci.cube_value, opp_ci.match.is_crawford);
                    }
                    const float eq_c = -opp_v;
                    if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                        best_eq[r] = eq_c;
                        best_post[r] = pb;
                    }
                    continue;
                }

                const size_t slot = tls_uniq_pb.size();
                if (slot + 2u > tls_sum.size()) {
                    tls_sum.resize(slot + 256u);
                    tls_h0.resize((slot + 256u) * dcfn_v6::MAX_S);
                }
                auto& sum = tls_sum[slot];
                bool cf = false;
                alignas(64) float g51[dcfn_v6::MAX_GLOB_DIM];
                sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
                    ob, pb, cf, g51, &sum.limits,
                    base_aux80 ? &roller_b : nullptr, base_aux80, base_front,
                    nullptr, -1));
                std::memcpy(sum.phase16, g51, dcfn_v6::PHASE_DIM * sizeof(float));
                float* h0_dst = tls_h0.data() + slot * dcfn_v6::MAX_S;
                if (cf) {
                    const int r_sid = v6_.race_stem_for_spec(sum.spec_id);
                    if (pre_race && r_sid == par_stem_id) {
                        v6_.race_stems[static_cast<size_t>(r_sid)].apply_full_delta_to_h0(roller_b, par_bo4, par_g51, pb, g51, p0_base, h0_dst);
                    } else {
                        v6_.race_stems[static_cast<size_t>(r_sid)].compute_h0_direct(pb, g51, h0_dst);
                    }
                } else {
                    const int c_sid = v6_.cont_stem_for_spec(sum.spec_id);
                    if (!pre_race && c_sid == par_stem_id) {
                        v6_.cont_stems[static_cast<size_t>(c_sid)].apply_full_delta_to_h0(roller_b, par_bo4, par_g51, pb, g51, p0_base, h0_dst);
                    } else {
                        v6_.cont_stems[static_cast<size_t>(c_sid)].compute_h0_direct(pb, g51, h0_dst);
                    }
                }

                const int16_t uid = static_cast<int16_t>(slot);
                if (slot < 768u) {
                    ht_key[idx] = hk;
                    ht_uid[idx] = uid;
                }
                tls_uniq_pb.push_back(pb);
                tls_refs.push_back({static_cast<int8_t>(r), uid});
            }
        }

        const int n_uniq = static_cast<int>(tls_uniq_pb.size());
        if (n_uniq > 0) {
            run_v6_grouped_trunks(tls_h0.data(), n_uniq, nullptr, tls_sum.data(), /*need_cl6=*/false);
            static thread_local std::vector<float> tls_eq;
            if (static_cast<int>(tls_eq.size()) < n_uniq) tls_eq.resize(static_cast<size_t>(std::max(64, n_uniq)));
            auto& cctx = get_compiled_ctx_v6(opp_ci, opp_ica);
            for (int j = 0; j < n_uniq; ++j) {
                const auto& sum = tls_sum[static_cast<size_t>(j)];
                const float raw_v = eval_summary_v6(sum, cctx, opp_ci, nullptr);
                const auto bnds = dcfn_detail::structural_bounds(sum.limits, opp_ci);
                const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
                tls_eq[static_cast<size_t>(j)] = -opp_v;
            }
            for (const auto& rf : tls_refs) {
                const int r = rf.roll_idx;
                const auto uid = static_cast<size_t>(rf.uid);
                const float eq_c = tls_eq[uid];
                const Board& pb = tls_uniq_pb[uid];
                if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                    best_eq[r] = eq_c;
                    best_post[r] = pb;
                }
            }
        }
        if (need_pass_eval) {
            const float pass_eq = -eval_v6_single_val(par_opp_b, opp_ci, opp_ica, nullptr);
            for (int r = 0; r < 21; ++r) {
                if (!has_mv[r]) best_eq[r] = pass_eq;
            }
        }

        double mean_eq_v6 = 0.0;
        for (int r = 0; r < 21; ++r) {
            mean_eq_v6 += (static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0) * static_cast<double>(best_eq[r]);
            if (out_roll_eq21) out_roll_eq21[r] = best_eq[r];
            if (out_roll_post21) out_roll_post21[r] = best_post[r];
            if (out_roll_has21) out_roll_has21[r] = has_mv[r];
        }
        return static_cast<float>(mean_eq_v6);
    }

    // Parallel multi-context 21-roll Bellman self-play + seeded-curriculum collector

};

} // namespace bgbot
