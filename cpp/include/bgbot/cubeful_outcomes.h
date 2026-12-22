// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Result types of the Stage 13 engine: CubefulOutcomes (the 78 ways a game can
// end, by score and cube), DirectCubeDecision and DirectMoveEval.
#pragma once

#include "board.h"
#include "cube.h"

#include <algorithm>
#include <array>
#include <cstdint>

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

} // namespace bgbot
