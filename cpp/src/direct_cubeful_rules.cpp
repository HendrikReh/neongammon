// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Rules from direct_cubeful_rules.h that are too long to inline.
#include "bgbot/direct_cubeful_rules.h"
#include "bgbot/match_equity.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace bgbot::dcfn_detail {

std::array<float, PSI_DIM> universal_payoff_psi20(const CubeInfo& ci, bool* out_dead) {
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

std::array<bool, OUT_CLASSES> outcome_structural_mask78(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci) {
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

CubefulOutcomes flip_outcomes(const CubefulOutcomes& in) {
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

CubefulOutcomes shift_outcomes_by_tiers(const CubefulOutcomes& sub, int delta_k, const CubeInfo& root_ci) {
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

CubefulOutcomes terminal_award_outcomes(int signed_award, const CubeInfo& ci) {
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

float award_equity_norm(int signed_award, const CubeInfo& ci) {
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

// Choose between no double and a legal offer, both in units of the current cube.
//
// When a loss already ends the match, a take only raises what a win pays, and
// the opponent can't use the cube. No double is then never worth more than
// double/take. The two are separate estimates that don't know this, so cap no
// double at double/take, and make the free offer on a tie. No double can still
// be worth more than a pass (too good to double).
static void choose_double(DirectCubeDecision& cd, const CubeInfo& ci) {
    const bool free_offer = loss_ends_match(ci);
    if (free_offer) cd.equity_nd = std::min(cd.equity_nd, cd.equity_dt);
    const float offer = std::min(1.0f, cd.equity_dt);
    cd.should_double = free_offer ? offer >= cd.equity_nd : offer > cd.equity_nd;
    cd.should_take = cd.equity_dt <= 1.0f;
    cd.optimal_equity = cd.should_double ? offer : cd.equity_nd;
}

DirectCubeDecision combine_nd_take_direct(
    float nd, float take, const CubeInfo& ci, float beaver_capped_eq, const CubefulOutcomes* out_nd,
    const CubefulOutcomes* out_take_branch, const CubefulOutcomes* out_beaver_branch) {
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
    choose_double(cd, ci);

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

DirectCubeDecision exact_award_decision(const ExactAward& exact, const CubeInfo& ci) {
    const float nd = award_equity_norm(exact.award, ci);
    const auto o_nd = terminal_award_outcomes(exact.award, ci);
    if (exact.over) return {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
    const CubeInfo taken = taken_cube(ci);
    const auto o_tk = terminal_award_outcomes(exact.award, taken);
    return combine_nd_take_direct(nd, award_equity_norm(exact.award, taken), ci,
                                  std::numeric_limits<float>::infinity(), &o_nd, &o_tk);
}

} // namespace bgbot::dcfn_detail
