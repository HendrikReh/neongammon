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

namespace outcome_groups {

// Outcomes to add up, as bit masks: 0..7 at tier 0, and base + 0..13 at every
// escalated tier. CubefulOutcomes below lists what each index means.
struct Group { unsigned first; unsigned later; };

template <typename... Index>
constexpr unsigned bits(Index... index) { return (0u | ... | (1u << index)); }

inline constexpr unsigned ALL_FIRST = 0xFF;
inline constexpr unsigned ALL_LATER = 0x3FFF;

inline constexpr Group ALL{ALL_FIRST, ALL_LATER};
inline constexpr Group WIN{bits(0, 1, 2, 3), bits(0, 1, 2, 3, 4, 5, 6)};
inline constexpr Group WIN_PASS{bits(0), bits(0)};
inline constexpr Group WIN_SINGLE{bits(1), bits(1, 4)};
inline constexpr Group WIN_GAMMON{bits(2), bits(2, 5)};
inline constexpr Group WIN_BG{bits(3), bits(3, 6)};
inline constexpr Group LOSS{bits(4, 5, 6, 7), bits(7, 8, 9, 10, 11, 12, 13)};
inline constexpr Group LOSS_PASS{bits(4), bits(7)};
inline constexpr Group LOSS_SINGLE{bits(5), bits(8, 11)};
inline constexpr Group LOSS_GAMMON{bits(6), bits(9, 12)};
inline constexpr Group LOSS_BG{bits(7), bits(10, 13)};
inline constexpr unsigned PLAYER_OWNS = bits(0, 1, 2, 3, 8, 9, 10);
inline constexpr unsigned OPPONENT_OWNS = bits(4, 5, 6, 7, 11, 12, 13);

} // namespace outcome_groups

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
struct [[nodiscard]] CubefulOutcomes {
    static constexpr int NUM_OUTCOMES = 78;
    using Tiers = std::array<float, 6>;

    std::array<float, NUM_OUTCOMES> p{};
    int32_t start_cube = 1;
    int8_t start_owner = 0; // 0 = centered, 1 = player, 2 = opponent

    [[nodiscard]] float win() const { return total(outcome_groups::WIN); }
    [[nodiscard]] float loss() const { return total(outcome_groups::LOSS); }
    [[nodiscard]] float win_by_pass() const { return total(outcome_groups::WIN_PASS); }
    [[nodiscard]] float loss_by_pass() const { return total(outcome_groups::LOSS_PASS); }
    [[nodiscard]] float win_at_bearoff() const { return win() - win_by_pass(); }
    [[nodiscard]] float loss_at_bearoff() const { return loss() - loss_by_pass(); }

    [[nodiscard]] float single_win() const { return total(outcome_groups::WIN_SINGLE); }
    [[nodiscard]] float gammon_only_win() const { return total(outcome_groups::WIN_GAMMON); }
    [[nodiscard]] float bg_win() const { return total(outcome_groups::WIN_BG); }
    [[nodiscard]] float gammon_win() const { return gammon_only_win() + bg_win(); }

    [[nodiscard]] float single_loss() const { return total(outcome_groups::LOSS_SINGLE); }
    [[nodiscard]] float gammon_only_loss() const { return total(outcome_groups::LOSS_GAMMON); }
    [[nodiscard]] float bg_loss() const { return total(outcome_groups::LOSS_BG); }
    [[nodiscard]] float gammon_loss() const { return gammon_only_loss() + bg_loss(); }

    [[nodiscard]] float settled_by_pass() const { return win_by_pass() + loss_by_pass(); }
    [[nodiscard]] float cube_unturned() const { return p[1] + p[2] + p[3] + p[5] + p[6] + p[7]; }
    [[nodiscard]] float cube_escalated() const { return total({0, outcome_groups::ALL_LATER}); }

    // Relative tier probabilities [1x, 2x, 4x, 8x, 16x, >=32x] from start_cube
    [[nodiscard]] Tiers relative_tier_probs() const { return by_tier(outcome_groups::ALL); }

    // Exact settled absolute cube distribution across {1, 2, 4, 8, 16, 32+} (sum == 1.0f)
    [[nodiscard]] Tiers cube_probs() const { return by_cube(outcome_groups::ALL); }

    // Tail survival probabilities [P(C>=1), P(C>=2), P(C>=4), P(C>=8), P(C>=16), P(C>=32)]
    [[nodiscard]] Tiers cube_at_least_probs() const {
        const auto c = cube_probs();
        Tiers ge{};
        float run = 0.0f;
        for (int a = 5; a >= 0; --a) {
            run += c[a];
            ge[a] = run;
        }
        return ge;
    }

    // Per-cube-level {1, 2, 4, 8, 16, 32+} win/loss/pass/bearoff/owner breakdowns!
    [[nodiscard]] Tiers win_by_cube() const { return by_cube(outcome_groups::WIN); }
    [[nodiscard]] Tiers loss_by_cube() const { return by_cube(outcome_groups::LOSS); }
    [[nodiscard]] Tiers win_pass_by_cube() const { return by_cube(outcome_groups::WIN_PASS); }
    [[nodiscard]] Tiers loss_pass_by_cube() const { return by_cube(outcome_groups::LOSS_PASS); }
    [[nodiscard]] Tiers win_single_by_cube() const { return by_cube(outcome_groups::WIN_SINGLE); }
    [[nodiscard]] Tiers win_gammon_by_cube() const { return by_cube(outcome_groups::WIN_GAMMON); }
    [[nodiscard]] Tiers win_bg_by_cube() const { return by_cube(outcome_groups::WIN_BG); }
    [[nodiscard]] Tiers loss_single_by_cube() const { return by_cube(outcome_groups::LOSS_SINGLE); }
    [[nodiscard]] Tiers loss_gammon_by_cube() const { return by_cube(outcome_groups::LOSS_GAMMON); }
    [[nodiscard]] Tiers loss_bg_by_cube() const { return by_cube(outcome_groups::LOSS_BG); }

    // Final cube ownership across {1, 2, 4, 8, 16, 32+}
    [[nodiscard]] Tiers owner_centered_by_cube() const { return by_cube(owned_by(0, 0)); }
    [[nodiscard]] Tiers owner_player_by_cube() const { return by_cube(owned_by(1, outcome_groups::PLAYER_OWNS)); }
    [[nodiscard]] Tiers owner_opponent_by_cube() const { return by_cube(owned_by(2, outcome_groups::OPPONENT_OWNS)); }

    [[nodiscard]] float final_owner_centered() const { return total(owned_by(0, 0)); }
    [[nodiscard]] float final_owner_player() const { return total(owned_by(1, outcome_groups::PLAYER_OWNS)); }
    [[nodiscard]] float final_owner_opponent() const { return total(owned_by(2, outcome_groups::OPPONENT_OWNS)); }

    [[nodiscard]] float expected_final_cube() const {
        static constexpr float CUBE_VALS[6] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f};
        const auto c = cube_probs();
        float e = 0.0f;
        for (int a = 0; a < 6; ++a) e += CUBE_VALS[a] * c[a];
        return e;
    }
    [[nodiscard]] float expected_cube_turns() const {
        const auto rt = relative_tier_probs();
        float e = 0.0f;
        for (int k = 1; k <= 5; ++k) e += static_cast<float>(k) * rt[k];
        return e;
    }

    // Backwards-compatible 14-way projection: cubeful game and cube outcomes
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
    [[nodiscard]] std::array<float, 14> to_probs14() const {
        const auto turned = [this](auto... index) { return total({0, outcome_groups::bits(index...)}); };
        return {p[0], turned(0), p[1], p[2], p[3], turned(1, 4), turned(2, 3, 5, 6),
                p[4], turned(7), p[5], p[6], p[7], turned(8, 11), turned(9, 10, 12, 13)};
    }

private:
    static int base_cube_slot(int cv) {
        if (cv <= 1) return 0;
        if (cv <= 2) return 1;
        if (cv <= 4) return 2;
        if (cv <= 8) return 3;
        if (cv <= 16) return 4;
        return 5; // 32+
    }

    // At tier 0 the cube is still where it started.
    outcome_groups::Group owned_by(int owner, unsigned later) const {
        return {start_owner == owner ? outcome_groups::ALL_FIRST : 0u, later};
    }

    // The group's probability at each cube tier, relative to start_cube.
    Tiers by_tier(outcome_groups::Group group) const {
        Tiers t{};
        for (int j = 0; j < 8; ++j) if ((group.first >> j) & 1u) t[0] += p[j];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 0; j < 14; ++j) if ((group.later >> j) & 1u) t[k] += p[b + j];
        }
        return t;
    }

    // The same at each cube value {1, 2, 4, 8, 16, 32+}.
    Tiers by_cube(outcome_groups::Group group) const {
        const auto t = by_tier(group);
        const int start = base_cube_slot(start_cube);
        Tiers c{};
        for (int k = 0; k <= 5; ++k) c[std::min(5, start + k)] += t[k];
        return c;
    }

    float total(outcome_groups::Group group) const {
        float s = 0.0f;
        for (const float v : by_tier(group)) s += v;
        return s;
    }
};

// Optional single-root capture. Values stay in tree units until the
// root's take/beaver choice is known.
struct DirectRollDetails {
    Board board[3][21]{};
    float value[3][21]{};
    std::array<float, 5> probs[3][21]{};
};

struct [[nodiscard]] DirectCubeDecision {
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

struct [[nodiscard]] DirectMoveEval {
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
