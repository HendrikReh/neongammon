// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Choosing the specialist for a board and encoding its global features.
#include "bgbot/dcfn_v6_routed.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace bgbot::dcfn_v6 {

static constexpr int k_spec32_to_h20[32] = {
    0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 2, 13, 14, 15, 16, 17, 18, 19
};

static constexpr int k_spec35_to_h20[35] = {
    0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 2, 13, 14, 15, 16,
    17, 17, // 29=cont_escaper, 30=cont_container
    18, 18, // 31=snake_trapped, 32=snake_holder
    19, 19  // 33=massive_frontrunner, 34=massive_backgamer
};

static int classify_deep_bg_role_fast(const Board& roller_b,
                                      const Board& post_b,
                                      int h20,
                                      int rp,
                                      int op)
{
    auto p2_escaper = [](const Board& b) -> bool {
        int on_board = b[0];
        for (int i = 1; i <= 24; ++i) if (b[i] < 0) on_board -= b[i];
        if (15 - on_board < CONTAINMENT_E_OFF_MIN) return false;
        int p1_max = -1;
        for (int i = 1; i <= 25; ++i) if (b[i] > 0) p1_max = i;
        int stragglers = (p1_max > 0) ? b[0] : 0;
        for (int i = 1; i <= 18; ++i)
            if (b[i] < 0 && p1_max > i) stragglers -= b[i];
        return stragglers >= 1 && stragglers <= CONTAINMENT_STRAGGLERS_MAX;
    };
    auto p1_snake = [](const Board& b) -> bool {
        int run = 0, best = 0, best_lo = 25;
        for (int i = 13; i <= 24; ++i) {
            run = (b[i] >= 2) ? run + 1 : 0;
            if (run > best) { best = run; best_lo = i - run + 1; }
        }
        if (best < SNAKE_PRIME_MIN_POINTS) return false;
        int straggler = b[0];
        for (int i = 1; i < best_lo; ++i) if (b[i] < 0) straggler -= b[i];
        if (straggler < 1) return false;
        int home = 0;
        for (int i = 19; i <= 24; ++i) if (b[i] < 0) home -= b[i];
        return home >= SNAKE_MIN_HOME;
    };
    auto p1_massive = [](const Board& b) -> bool {
        int anchors = 0, back = b[25];
        for (int i = 19; i <= 24; ++i) {
            if (b[i] >= 2) ++anchors;
            if (b[i] > 0) back += b[i];
        }
        return anchors >= MASSIVE_MIN_ANCHORS && (anchors >= MASSIVE_ALT_ANCHORS || back >= MASSIVE_BACK_MIN);
    };

    if (h20 == 17) {
        const bool roller_esc = p2_escaper(post_b);
        const bool opp_esc = p2_escaper(roller_b);
        if (opp_esc && !roller_esc) return 1;
        if (roller_esc && !opp_esc) return 0;
        return (rp > op) ? 1 : 0;
    }
    if (h20 == 18) {
        const bool roller_snk = p1_snake(roller_b);
        const bool opp_snk = p1_snake(post_b);
        if (roller_snk && !opp_snk) return 1;
        if (opp_snk && !roller_snk) return 0;
        return (rp > op) ? 1 : 0;
    }
    if (h20 == 19) {
        const bool roller_bg = (rp > op) && p1_massive(roller_b);
        const bool opp_bg = (op > rp) && p1_massive(post_b);
        if (roller_bg && !opp_bg) return 1;
        if (opp_bg && !roller_bg) return 0;
        return (rp > op) ? 1 : 0;
    }
    return 0;
}

static void compute_deep_bg_extra32(const Board& rb, int true_h20, float* __restrict out32) {
    int p_outer_pips = 0, o_outer_pips = 0;
    int p_home_spares = 0, o_home_spares = 0;
    int p_outer_spares = 0, o_outer_spares = 0;
    int p_buried = 0, o_buried = 0;
    int p_opp_anc = 0, o_opp_anc = 0;
    int p_deep_back = rb[25], o_deep_back = rb[0];
    int p_on = rb[25], o_on = rb[0];
    int p_home_pts = 0, o_home_pts = 0;

    for (int pt = 1; pt <= 24; ++pt) {
        const int v = rb[pt];
        if (v > 0) {
            p_on += v;
            if (pt <= 2) p_buried += v;
            if (pt >= 3 && pt <= 6 && v > 2) p_home_spares += (v - 2);
            if (pt <= 6 && v >= 2) ++p_home_pts;
            if (pt >= 7 && pt <= 18) {
                p_outer_pips += v * pt;
                p_outer_spares += (v >= 2) ? (v - 2) : v;
            }
            if (pt >= 19) {
                p_deep_back += v;
                if (v >= 2) ++p_opp_anc;
            }
        } else if (v < 0) {
            const int av = -v;
            const int opt = 25 - pt;
            o_on += av;
            if (opt <= 2) o_buried += av;
            if (opt >= 3 && opt <= 6 && av > 2) o_home_spares += (av - 2);
            if (opt <= 6 && av >= 2) ++o_home_pts;
            if (opt >= 7 && opt <= 18) {
                o_outer_pips += av * opt;
                o_outer_spares += (av >= 2) ? (av - 2) : av;
            }
            if (opt >= 19) {
                o_deep_back += av;
                if (av >= 2) ++o_opp_anc;
            }
        }
    }

    int p_far_len = 0, p_far_lo = 25, o_far_len = 0, o_far_hi = 0;
    int p_any_len = 0, o_any_len = 0;
    int r_pf = 0, r_of = 0, r_pa = 0, r_oa = 0;
    for (int pt = 1; pt <= 24; ++pt) {
        const bool pm = (rb[pt] >= 2);
        const bool om = (rb[pt] <= -2);
        r_pa = pm ? (r_pa + 1) : 0;
        if (r_pa > p_any_len) p_any_len = r_pa;
        r_oa = om ? (r_oa + 1) : 0;
        if (r_oa > o_any_len) o_any_len = r_oa;
        if (pt >= 13) {
            r_pf = pm ? (r_pf + 1) : 0;
            if (r_pf > p_far_len) { p_far_len = r_pf; p_far_lo = pt - r_pf + 1; }
        }
        if (pt <= 12) {
            r_of = om ? (r_of + 1) : 0;
            if (r_of > o_far_len) { o_far_len = r_of; o_far_hi = pt; }
        }
    }
    int o_trapped_behind_p = (p_far_len >= 4) ? rb[0] : 0;
    if (p_far_len >= 4) {
        for (int pt = 1; pt < p_far_lo; ++pt) if (rb[pt] < 0) o_trapped_behind_p -= rb[pt];
    }
    int p_trapped_behind_o = (o_far_len >= 4) ? rb[25] : 0;
    if (o_far_len >= 4) {
        for (int pt = o_far_hi + 1; pt <= 24; ++pt) if (rb[pt] > 0) p_trapped_behind_o += rb[pt];
    }

    const float p_runway = std::clamp(static_cast<float>(p_outer_pips + 6 * p_home_spares - 4 * p_buried) / 120.0f, -1.0f, 2.5f);
    const float o_runway = std::clamp(static_cast<float>(o_outer_pips + 6 * o_home_spares - 4 * o_buried) / 120.0f, -1.0f, 2.5f);

    out32[0]  = std::min(2.0f, static_cast<float>(p_outer_pips) / 150.0f);
    out32[1]  = std::min(2.0f, static_cast<float>(o_outer_pips) / 150.0f);
    out32[2]  = static_cast<float>(p_home_spares) / 10.0f;
    out32[3]  = static_cast<float>(o_home_spares) / 10.0f;
    out32[4]  = static_cast<float>(p_outer_spares) / 10.0f;
    out32[5]  = static_cast<float>(o_outer_spares) / 10.0f;
    out32[6]  = static_cast<float>(p_buried) / 10.0f;
    out32[7]  = static_cast<float>(o_buried) / 10.0f;
    out32[8]  = p_runway;
    out32[9]  = o_runway;
    out32[10] = p_runway - o_runway;
    out32[11] = (p_outer_spares == 0 && p_home_spares <= 2) ? 1.0f : 0.0f;
    out32[12] = (o_outer_spares == 0 && o_home_spares <= 2) ? 1.0f : 0.0f;
    out32[13] = static_cast<float>(p_far_len) / 6.0f;
    out32[14] = static_cast<float>(o_far_len) / 6.0f;
    out32[15] = static_cast<float>(p_any_len) / 6.0f;
    out32[16] = static_cast<float>(o_any_len) / 6.0f;
    out32[17] = (p_far_len >= 4) ? (static_cast<float>(p_far_lo) / 24.0f) : 0.0f;
    out32[18] = (o_far_len >= 4) ? (static_cast<float>(25 - o_far_hi) / 24.0f) : 0.0f;
    out32[19] = static_cast<float>(p_trapped_behind_o) / 6.0f;
    out32[20] = static_cast<float>(o_trapped_behind_p) / 6.0f;
    out32[21] = static_cast<float>(p_opp_anc) / 4.0f;
    out32[22] = static_cast<float>(o_opp_anc) / 4.0f;
    out32[23] = static_cast<float>(p_deep_back) / 10.0f;
    out32[24] = static_cast<float>(o_deep_back) / 10.0f;
    out32[25] = static_cast<float>(std::clamp(15 - p_on, 0, 15)) / 15.0f;
    out32[26] = static_cast<float>(std::clamp(15 - o_on, 0, 15)) / 15.0f;
    out32[27] = static_cast<float>(p_home_pts) / 6.0f;
    out32[28] = static_cast<float>(o_home_pts) / 6.0f;
    out32[29] = (true_h20 == 17) ? 1.0f : 0.0f;
    out32[30] = (true_h20 == 18) ? 1.0f : 0.0f;
    out32[31] = (true_h20 == 19) ? 1.0f : 0.0f;
}

static int map_contact20_to_spec(int h20, int n_cont_specs, bool race_lead = false, bool early_stage = false, int deep_role = 0) {
    const int c20 = std::clamp(h20, 0, 19);
    if (n_cont_specs <= 1) return 0;
    if (n_cont_specs == 35) {
        if (c20 >= 17) return 29 + (c20 - 17) * 2 + (deep_role ? 1 : 0);
        static constexpr int k_h20_base35[17] = {
            0, 2, 24, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
            25, 26, 27, 28
        };
        static constexpr int k_h20_split35[17] = {
            1, 1, 0, 2, 1, 1, 2, 2, 2, 2, 1, 2, 2,
            0, 0, 0, 0
        };
        const int mode = k_h20_split35[c20];
        const int off = (mode == 1) ? (race_lead ? 1 : 0) : ((mode == 2) ? (early_stage ? 1 : 0) : 0);
        return k_h20_base35[c20] + off;
    }
    if (n_cont_specs == 32) {
        static constexpr int k_h20_base32[20] = {
            0, 2, 24, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
            25, 26, 27, 28, 29, 30, 31
        };
        static constexpr int k_h20_split32[20] = {
            1, 1, 0, 2, 1, 1, 2, 2, 2, 2, 1, 2, 2,
            0, 0, 0, 0, 0, 0, 0
        };
        const int mode = k_h20_split32[c20];
        const int off = (mode == 1) ? (race_lead ? 1 : 0) : ((mode == 2) ? (early_stage ? 1 : 0) : 0);
        return k_h20_base32[c20] + off;
    }
    if (n_cont_specs >= 20) return std::clamp(c20, 0, n_cont_specs - 1);
    if (n_cont_specs == 16) {
        static constexpr int k_h20_to_macro16[20] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
            13, 13, 13, 13, 14, 15, 15
        };
        return k_h20_to_macro16[c20];
    }
    if (n_cont_specs == 12) {
        static constexpr int k_h20_to_macro12[20] = {
            0, 1, 2, 2, 1, 3, 4, 5, 6, 4, 7, 8, 8,
            9, 9, 9, 9, 10, 11, 11
        };
        return k_h20_to_macro12[c20];
    }
    if (n_cont_specs == 8) {
        static constexpr int k_h20_to_macro8[20] = {
            0, 1, 2, 2, 1, 1, 3, 2, 3, 3, 4, 4, 4,
            5, 5, 5, 5, 6, 7, 7
        };
        return k_h20_to_macro8[c20];
    }
    return std::clamp((c20 * n_cont_specs) / 20, 0, n_cont_specs - 1);
}

static int classify_contact_regime20_from_meta(const Board& post_b,
                                               const Board& roller_b,
                                               const ContactAux56Meta& st)
{
    const uint32_t p_made = st.p_made;
    const uint32_t o_made = st.o_made_in_p_view;
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && snake_category(post_b))
        return 18;
    if (((15 - st.o_on) >= CONTAINMENT_E_OFF_MIN || (15 - st.p_on) >= CONTAINMENT_E_OFF_MIN) &&
        containment_category(post_b))
        return 17;

    const int p_opp_anc = hnfl_detail::popcnt32(p_made >> 18);
    const int o_opp_anc = hnfl_detail::popcnt32(o_made & 0x3Fu);
    if ((p_opp_anc >= 2 && st.p_pips > st.o_pips) || (o_opp_anc >= 2 && st.o_pips > st.p_pips)) {
        if (massive_category(post_b)) return 19;
        const auto cat = backgame_category(post_b);
        if (cat != BackgameCategory::NONE) return 13 + static_cast<int>(cat);
        if (backgame_phase(post_b) == BackgamePhase::EARLY_CONTAINMENT) return 16;
    }

    const auto pgp = hnfl_detail::classify_contact_game_plan_fast(post_b, st.p_on, st.o_on, st.p_pips, st.o_pips, p_made, o_made);
    const auto ogp = hnfl_detail::classify_contact_game_plan_fast(
        roller_b, st.o_on, st.p_on, st.o_pips, st.p_pips, hnfl_detail::reverse24(o_made), hnfl_detail::reverse24(p_made));
    const int p16 = std::clamp(game_plan_pair_index(pgp, ogp), 0, 15);
    static constexpr int k_pair_to_head13[16] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 10,
        11, 12, 10, 10
    };
    return k_pair_to_head13[p16];
}

// With no contact left, true when a side to be backgammoned always gets its
// checkers out of the winner's home board first. Each checker's distance out
// is split into twos and a one. Every roll does at least as much as 2-1, so
// `turns` turns supply that many of each. The winner bears off at most four
// checkers per roll.
static bool always_escapes_backgammon(int twos, int ones, int winner_checkers, bool winner_rolls) {
    const int turns = (winner_checkers + 3) / 4 - (winner_rolls ? 1 : 0);
    if (ones > turns) return twos + ones - turns <= turns; // a two covers a one
    return 2 * (twos - turns) <= turns - ones;             // two ones cover a two
}

static int classify_and_encode_v6(const Board& roller_b,
                                  const Board& post_b,
                                  bool& out_contact_free,
                                  float* __restrict out112,
                                  ridge_detail::OutcomeLimits* out_lim = nullptr,
                                  int n_cont_specs = 8,
                                  int n_race_specs = 2,
                                  const Board* mover_base = nullptr,
                                  const float* saved_aux80 = nullptr,
                                  int base_front = 0,
                                  int* out_front = nullptr,
                                  int pinned_cont_regime20 = -1,
                                  int* out_raw_regime20 = nullptr)
{
    std::memset(out112, 0, CONT_GLOB_DIM * sizeof(float));
    int p_on = roller_b[25];
    int o_on = roller_b[0];
    int rp = p_on * 25;
    int op = o_on * 25;
    int max_p_pt = (p_on > 0) ? 25 : 0;
    int min_o_pt = (o_on > 0) ? 0 : 25;

    for (int pt = 1; pt <= 24; ++pt) {
        const int v = roller_b[pt];
        if (v > 0) {
            p_on += v;
            rp += v * pt;
            if (pt > max_p_pt) max_p_pt = pt;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            op += av * (25 - pt);
            if (pt < min_o_pt) min_o_pt = pt;
        }
    }

    const bool contact_free = (max_p_pt < min_o_pt);
    out_contact_free = contact_free;
    const auto lim = ridge_detail::outcome_limits(roller_b, contact_free);
    if (out_lim) *out_lim = lim;

    out112[0] = contact_free ? 1.0f : 0.0f;
    out112[1] = (p_on & 1) ? 1.0f : 0.0f;
    out112[2] = (o_on & 1) ? 1.0f : 0.0f;
    out112[3] = 0.5f * (lim.max_win - 1.0f);
    out112[4] = 0.5f * (lim.max_loss - 1.0f);
    out112[5] = 0.01f * static_cast<float>(op - rp);
    out112[6] = 0.005f * static_cast<float>(op + rp - 200);

    if (contact_free) {
        // Equities keep the plain limits. Capping them here would only make
        // different plays tie.
        if (out_lim && (lim.max_win > 2.f || lim.max_loss > 2.f)) {
            int their_twos = 0, their_ones = 0, our_twos = 0, our_ones = 0;
            for (int steps = 1; steps <= 6; ++steps) {
                const int theirs = std::max(-roller_b[7 - steps], 0);
                const int ours = std::max(roller_b[18 + steps], 0);
                their_twos += theirs * (steps / 2);
                their_ones += theirs * (steps % 2);
                our_twos += ours * (steps / 2);
                our_ones += ours * (steps % 2);
            }
            out_lim->no_backgammon_win = always_escapes_backgammon(their_twos, their_ones, p_on, true);
            out_lim->no_backgammon_loss = always_escapes_backgammon(our_twos, our_ones, o_on, false);
        }
        if (out_front) *out_front = 0;
        if (out_raw_regime20) *out_raw_regime20 = -1;
        int pon_r = 0, oon_r = 0;
        hnfl_detail::compute_race6_globals(post_b, pon_r, oon_r, out112 + 7);
        compute_race_extra8_v4(post_b, out112 + 13);
        if (n_race_specs <= 1) return n_cont_specs;
        return (std::max(rp, op) <= 70) ? n_cont_specs : (n_cont_specs + 1);
    }

    ContactAux56Meta st{};
    if (mover_base && saved_aux80) {
        const uint32_t dmask = board_diff_mask24(post_b, *mover_base);
        st = compute_contact_aux_bg80_delta(post_b, *mover_base, dmask, saved_aux80, base_front, out112 + 7);
    } else {
        st = compute_contact_aux_bg80(post_b, out112 + 7);
    }
    if (out_front) *out_front = st.front_in_opp_view;

    if (pinned_cont_regime20 >= 100) {
        const int p_spec = std::clamp(pinned_cont_regime20 - 100, 0, n_cont_specs - 1);
        if (n_cont_specs == 35 && p_spec >= 29) {
            const int true_h20 = std::clamp(classify_contact_regime20_from_meta(post_b, roller_b, st), 0, 19);
            if (out_raw_regime20) *out_raw_regime20 = true_h20;
            out112[87 + true_h20] = 1.0f;
            compute_deep_bg_extra32(roller_b, true_h20, out112 + CONT_GLOB_DIM);
            return p_spec;
        }
        const int h20 = (n_cont_specs == 35) ? k_spec35_to_h20[p_spec]
                      : ((n_cont_specs == 32) ? k_spec32_to_h20[p_spec] : std::clamp(p_spec, 0, 19));
        if (out_raw_regime20) *out_raw_regime20 = h20;
        out112[87 + h20] = 1.0f;
        return p_spec;
    }
    const int h20 = (pinned_cont_regime20 >= 0 && pinned_cont_regime20 < 20)
        ? pinned_cont_regime20
        : std::clamp(classify_contact_regime20_from_meta(post_b, roller_b, st), 0, 19);
    if (out_raw_regime20) *out_raw_regime20 = h20;
    out112[87 + h20] = 1.0f;
    const int deep_role = (n_cont_specs == 35 && h20 >= 17)
        ? classify_deep_bg_role_fast(roller_b, post_b, h20, rp, op)
        : 0;
    const int spec_id = map_contact20_to_spec(h20, n_cont_specs, op >= rp, (rp + op) >= 215, deep_role);
    if (n_cont_specs == 35 && spec_id >= 29) {
        compute_deep_bg_extra32(roller_b, h20, out112 + CONT_GLOB_DIM);
    }
    return spec_id;
}

int UnifiedDcfnV6::cont_stem_for_spec(int spec_id) const {
    if (n_cont_stems <= 1) return 0;
    if (n_cont_specs == 35 && n_cont_stems == 20) {
        const int s = std::clamp(spec_id, 0, 34);
        if (s >= 29) return 14 + (s - 29);
        const int h20 = k_spec35_to_h20[s];
        return map_contact20_to_spec(h20, 16);
    }
    if (n_cont_specs == 32) {
        const int h20 = k_spec32_to_h20[std::clamp(spec_id, 0, 31)];
        return map_contact20_to_spec(h20, n_cont_stems);
    }
    if (n_cont_specs == 20) return map_contact20_to_spec(spec_id, n_cont_stems);
    if (n_cont_stems == n_cont_specs) return std::clamp(spec_id, 0, n_cont_stems - 1);
    return std::clamp((spec_id * n_cont_stems) / std::max(1, n_cont_specs), 0, n_cont_stems - 1);
}

int UnifiedDcfnV6::race_stem_for_spec(int spec_id) const {
    if (n_race_stems <= 1) return 0;
    const int r_loc = spec_id - n_cont_specs;
    if (n_race_stems == n_race_specs) return std::clamp(r_loc, 0, n_race_stems - 1);
    return std::clamp((r_loc * n_race_stems) / std::max(1, n_race_specs), 0, n_race_stems - 1);
}

int UnifiedDcfnV6::classify_board_v6(
    const Board& roller_b, const Board& post_b, bool& out_contact_free, float* __restrict out112,
    ridge_detail::OutcomeLimits* out_lim, const Board* mover_base, const float* saved_aux80, int base_front,
    int* out_front, int pinned_cont_regime20, int* out_raw_regime20) const {
    return classify_and_encode_v6(
        roller_b, post_b, out_contact_free, out112, out_lim,
        n_cont_specs, n_race_specs, mover_base, saved_aux80, base_front, out_front,
        pinned_cont_regime20, out_raw_regime20);
}

} // namespace bgbot::dcfn_v6
