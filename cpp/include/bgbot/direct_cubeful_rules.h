// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Cube and scoring rules on Stage 13 results: payoffs, legal outcomes, awards
// that are already certain, and the double/take decision.
#pragma once

#include "cubeful_outcomes.h"
#include "dcfn_v6_features.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace bgbot {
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
std::array<float, PSI_DIM> universal_payoff_psi20(const CubeInfo& ci, bool* out_dead = nullptr);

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
std::array<bool, OUT_CLASSES> outcome_structural_mask78(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci);

inline CubefulOutcomes pass_outcomes(const CubeInfo& root_ci) {
    CubefulOutcomes o{};
    o.start_cube = std::max(1, root_ci.cube_value);
    o.start_owner = owner_to_code(root_ci.owner);
    o.p[0] = 1.0f;
    return o;
}

CubefulOutcomes flip_outcomes(const CubefulOutcomes& in);

CubefulOutcomes shift_outcomes_by_tiers(const CubefulOutcomes& sub, int delta_k, const CubeInfo& root_ci);

inline CubefulOutcomes escalate_take_outcomes(const CubefulOutcomes& tk, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(tk, 1, root_ci);
}

inline CubefulOutcomes escalate_beaver_outcomes(const CubefulOutcomes& bv, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(bv, 2, root_ci);
}

// The cube for the doubler after a take, or after a beaver with factor 4.
inline CubeInfo taken_cube(CubeInfo ci, int factor = 2) {
    ci.cube_value *= factor;
    ci.owner = CubeOwner::OPPONENT;
    return ci;
}

// The cube states a roller's decision depends on: no double, double/take, and
// the beaver where a cube cap means it is not simply twice the take.
struct CubeBranches {
    CubeInfo ci[3];
    int n = 1;
    bool can_double() const { return n > 1; }
    bool capped_beaver() const { return n > 2; }
};

inline CubeBranches cube_branches(const CubeInfo& roller_ci) {
    CubeBranches br;
    br.ci[0] = roller_ci;
    if (!can_double(roller_ci)) return br;
    br.ci[br.n++] = taken_cube(roller_ci);
    if (roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci)) {
        br.ci[br.n++] = taken_cube(roller_ci, 4);
    }
    return br;
}

CubefulOutcomes terminal_award_outcomes(int signed_award, const CubeInfo& ci);

float award_equity_norm(int signed_award, const CubeInfo& ci);

DirectCubeDecision combine_nd_take_direct(
    float nd, float take, const CubeInfo& ci,
    float beaver_capped_eq = std::numeric_limits<float>::infinity(), const CubefulOutcomes* out_nd = nullptr,
    const CubefulOutcomes* out_take_branch = nullptr, const CubefulOutcomes* out_beaver_branch = nullptr);

// The signed award of a finished game (`over`), or one the next roll is certain
// to settle. Zero while the result is open.
struct ExactAward {
    int award = 0;
    bool over = false;
};

inline ExactAward exact_award(const Board& roller_board) {
    const int over = static_cast<int>(check_game_over(roller_board));
    if (over != 0) return {over, true};
    return {ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board)), false};
}

inline int exact_board_award(const Board& roller_board) {
    return exact_award(roller_board).award;
}

// The roller may still double while the award is only certain, not scored.
inline float exact_award_equity(const ExactAward& exact, const CubeInfo& ci) {
    const float nd = award_equity_norm(exact.award, ci);
    if (exact.over || !can_double(ci)) return nd;
    return combine_nd_take_direct(nd, award_equity_norm(exact.award, taken_cube(ci)), ci).optimal_equity;
}

DirectCubeDecision exact_award_decision(const ExactAward& exact, const CubeInfo& ci);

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

// The money sum is added in the written order. This build lets the compiler
// reorder sums, and the last bit would then depend on where this is inlined.
inline float cubeless_equity_from_probs(const std::array<float, 5>& p, const CubeInfo& ci) {
#ifdef __clang__
#pragma clang fp reassociate(off)
#endif
    if (ci.is_money()) {
        if (ci.singles_only()) return 2.0f * p[0] - 1.0f;
        return ((2.0f * p[0] - 1.0f) + (p[1] + p[2])) - (p[3] + p[4]);
    }
    const float mwc = cubeless_mwc(p, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
    return mwc2eq(mwc, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

// Attach cubeless probabilities to a DirectCubeDecision or DirectMoveEval.
template <typename Result>
inline void set_cubeless(Result& res, const std::array<float, 5>& probs, const CubeInfo& ci) {
    res.has_cubeless = true;
    res.probs = probs;
    res.cubeless_equity = cubeless_equity_from_probs(probs, ci);
}

// Decision from the equity (and outcomes) of each cube branch.
inline DirectCubeDecision decide_cube(const CubeBranches& br, const float* eq,
                                      const CubefulOutcomes* outs = nullptr) {
    const bool capped = br.capped_beaver();
    return combine_nd_take_direct(
        eq[0], eq[1], br.ci[0], capped ? 4.0f * eq[2] : std::numeric_limits<float>::infinity(),
        outs, outs ? outs + 1 : nullptr, outs && capped ? outs + 2 : nullptr);
}

// A network value limited to what the position can still score.
inline float bounded_equity(const ridge_detail::OutcomeLimits& limits, float raw, const CubeInfo& ci) {
    const auto bounds = structural_bounds(limits, ci);
    return (bounds.high - bounds.low <= 1e-6f) ? bounds.low : bounds.apply(raw);
}

} // namespace dcfn_detail
} // namespace bgbot
