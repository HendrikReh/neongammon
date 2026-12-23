// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Evaluating all 21 rolls of a position at once, and recorded games.
#include "direct_cubeful_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace bgbot {

bool DirectCubefulEngine::pick_best_move_rollout(
    const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci, int n_plies,
    Board& out_best_post) const {
    auto moves_1p = evaluate_checker_1ply(mover_board, die1, die2, mover_ci, /*with_outcomes=*/false);
    if (moves_1p.empty()) return false;
    out_best_post = moves_1p.size() == 1 ? moves_1p[0].board : pick_best_move_from_top2(
        moves_1p[0].board, moves_1p[1].board, -moves_1p[1].equity_diff, mover_ci, n_plies);
    return true;
}

Board DirectCubefulEngine::pick_best_move_from_top2(
    const Board& top0_pb, const Board& top1_pb, float gap01, const CubeInfo& mover_ci, int n_plies,
    float* scores) const {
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

template <bool Recording>
void DirectCubefulEngine::eval_v6_21rolls_multi_ctx(
    const Board& roller_b, const CubeInfo* cis, int n_ctx, int sel_ctx, float out_roll_eq21[][21],
    float* out_mean_eq, Board* out_top0_pb21, Board* out_top1_pb21, float* out_gap01_21,
    uint8_t* out_has_mv21, RecordedFan* fan) const {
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

    MoveBaseV6 base;
    init_move_base_v6(roller_b, base);

    struct RollUidRef { int8_t roll_idx; int16_t uid; };
    struct FanPlays {
        std::vector<Board> uniq_pb;
        std::vector<std::array<float, 5>> probs;
        std::vector<RollUidRef> refs;
        std::vector<float> eq;
    };
    static thread_local FanPlays fan_plays;
    auto& uniq_pb = fan_plays.uniq_pb;
    auto& uniq_probs = fan_plays.probs;
    auto& refs = fan_plays.refs;
    auto& uniq_eq = fan_plays.eq;
    const dcfn_detail::PlayBatchLease batch;
    auto& cands = batch->plays;
    uniq_pb.clear();
    refs.clear();

    dcfn_detail::BoardIndex<int16_t, 1024> index;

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
    const bool backgame = base.regime20 >= 13;
    static constexpr int MOVE_PF_THRESH_RO = 16;
    static constexpr int MOVE_PF_KEEP_RO   = 15;

    for (int r = 0; r < 21; ++r) {
        const auto& rl = dcfn_detail::ROLLS_21[r];
        cands.clear();
        possible_boards_unsorted(roller_b, rl.d1, rl.d2, cands);
        const int n_raw = static_cast<int>(cands.size());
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
        const Board* eval_ptr = cands.data();
        int nc = n_raw;
        if (!backgame && n_raw > MOVE_PF_THRESH_RO) {
            nc = MOVE_PF_KEEP_RO;
            dcfn_detail::pubeval_shortlist(eval_ptr, n_raw, nc, base.race, pf_buf);
            eval_ptr = pf_buf;
        }
        for (int ci_idx = 0; ci_idx < nc; ++ci_idx) {
            const Board& pb = eval_ptr[ci_idx];
            const auto probe = index.find(pb, [&](int16_t id) -> const Board& {
                return uniq_pb[static_cast<size_t>(id)];
            });
            if (probe.id >= 0) {
                refs.push_back({static_cast<int8_t>(r), probe.id});
                continue;
            }

            const auto exact = dcfn_detail::exact_award(flip(pb));
            if (exact.award != 0) {
                for (int c = 0; c < n_ctx; ++c) {
                    const float eq_c = -dcfn_detail::exact_award_equity(exact, opp_ci[c]);
                    if (c == sel_ctx) {
                        update_sel(r, eq_c, pb);
                        if constexpr (Recording) {
                            const auto p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(exact.award));
                            if (top0_pb[r] == pb) fan->best[r] = p;
                            if (r == fan->actual) fan->candidates.push_back({pb, eq_c, p, 255});
                        }
                    } else if (eq_c > best0_eq[c][r]) {
                        best0_eq[c][r] = eq_c;
                    }
                }
                continue;
            }

            const int16_t uid = static_cast<int16_t>(uniq_pb.size());
            index.add(probe, uid);
            uniq_pb.push_back(pb);
            refs.push_back({static_cast<int8_t>(r), uid});
        }
    }

    // Zero-copy L1-resident 32-board stack-tiled trunk + multi-context readout!
    // The fan also selects checker plays and can supply a 2P cube search.
    // Breaking an anchor or a prime can change specialists. Use the
    // resulting board's specialist before testing the top-two gap.
    const int n_uniq = static_cast<int>(uniq_pb.size());
    if (n_uniq > 0) {
        if (static_cast<int>(uniq_eq.size()) < n_uniq * n_ctx) {
            uniq_eq.resize(static_cast<size_t>(std::max(64, n_uniq) * n_ctx));
        }
        if constexpr (Recording) uniq_probs.resize(n_uniq);
        dcfn_v6::CompiledCtxV6* cctx_ptrs[4]{};
        for (int c = 0; c < n_ctx; ++c) cctx_ptrs[c] = &get_compiled_ctx_v6(opp_ci[c], opp_ica[c]);

        const int pin_arg = (!base.race && !backgame) ? (100 + base.spec) : -1;
        alignas(64) float tile_h0[32 * dcfn_v6::MAX_S];
        alignas(64) dcfn_v6::BoardSummaryV6 tile_sum[32];
        for (int ts = 0; ts < n_uniq; ts += 32) {
            const int tc = std::min(32, n_uniq - ts);
            for (int i = 0; i < tc; ++i) {
                const Board& pb = uniq_pb[static_cast<size_t>(ts + i)];
                encode_move_v6(base, pb, flip(pb), tile_sum[i],
                               tile_h0 + static_cast<size_t>(i) * dcfn_v6::MAX_S, pin_arg);
            }
            run_v6_grouped_trunks(tile_h0, tc, nullptr, tile_sum, /*need_cl6=*/Recording);
            if constexpr (Recording) {
                for (int i = 0; i < tc; ++i) {
                    uniq_probs[ts + i] = dcfn_detail::flip_cubeless_probs(
                        v6_.readout_cubeless5_from_summary(tile_sum[i]));
                }
            }
            for (int c = 0; c < n_ctx; ++c) {
                float* eq_dst = uniq_eq.data() + static_cast<size_t>(c * n_uniq + ts);
                for (int i = 0; i < tc; ++i) {
                    eq_dst[i] = -roller_equity_v6(tile_sum[i], *cctx_ptrs[c], opp_ci[c]);
                }
            }
        }
        for (int c = 0; c < n_ctx; ++c) {
            const float* eq_src = uniq_eq.data() + static_cast<size_t>(c * n_uniq);
            if (c == sel_ctx) {
                for (const auto& rf : refs) {
                    const auto uid = static_cast<size_t>(rf.uid);
                    update_sel(rf.roll_idx, eq_src[uid], uniq_pb[uid]);
                    if constexpr (Recording) {
                        if (top0_pb[rf.roll_idx] == uniq_pb[uid]) fan->best[rf.roll_idx] = uniq_probs[uid];
                        if (rf.roll_idx == fan->actual)
                            fan->candidates.push_back({uniq_pb[uid], eq_src[uid], uniq_probs[uid], 1});
                    }
                }
            } else {
                for (const auto& rf : refs) {
                    const float eq_c = eq_src[static_cast<size_t>(rf.uid)];
                    if (eq_c > best0_eq[c][rf.roll_idx]) best0_eq[c][rf.roll_idx] = eq_c;
                }
            }
        }
    }

    if (need_pass_eval) {
        dcfn_v6::BoardSummaryV6 pass_sum{};
        v6_.encode_single_board_summary(flip(roller_b), roller_b, pass_sum);
        for (int c = 0; c < n_ctx; ++c) {
            auto& cctx = get_compiled_ctx_v6(opp_ci[c], opp_ica[c]);
            const float pass_eq = -roller_equity_v6(pass_sum, cctx, opp_ci[c]);
            for (int r = 0; r < 21; ++r) {
                if (!has_mv[r]) best0_eq[c][r] = pass_eq;
                if constexpr (Recording) {
                    if (!has_mv[r]) {
                        fan->best[r] = dcfn_detail::flip_cubeless_probs(v6_.readout_cubeless5_from_summary(pass_sum));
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

// The rollout uses this one, the recorder below the other.
template void DirectCubefulEngine::eval_v6_21rolls_multi_ctx<false>(
    const Board&, const CubeInfo*, int, int, float[][21], float*, Board*, Board*, float*, uint8_t*,
    RecordedFan*) const;

void DirectCubefulEngine::eval_multi_branch_cube_v6(
    const Board& cur_b, const CubeInfo* cis, const bool* active, int n_b, int ply, bool is_leaf,
    DirectCubeDecision* out_cd, dcfn_v6::BoardSummaryV6* out_sum, const bool* alive_for_vr,
    Cube2PVrReuse* out_vr2p, bool* escalated) const {
    if (out_vr2p) out_vr2p->valid = false;
    const Board post_b = flip(cur_b);
    dcfn_v6::BoardSummaryV6 sum{};
    v6_.encode_single_board_summary(cur_b, post_b, sum, /*use_deep_cube=*/true);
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
            const auto br = dcfn_detail::cube_branches(cis[b]);
            tk_slot[b] = n_q;
            q_ci[n_q++] = br.ci[1];
            if (br.capped_beaver()) {
                bv_slot[b] = n_q;
                q_ci[n_q++] = br.ci[2];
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
        for (int k = 0; k < n_q; ++k) eq_q[k] = dcfn_detail::tree_val_to_branch_eq(tree_vals[k], q_ci[k]);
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

void DirectCubefulEngine::record_play(
    const Board& board, const CubeInfo& ci, int basis, bool sp, int step, int ply, int actual,
    RolloutStrategy::RecordedStep& row, RolloutStrategy::RecordedTrial* trial) const {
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
    std::sort(moves.begin(), moves.end(), dcfn_detail::BetterMove{});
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
    std::partial_sort(moves.begin() + 1, moves.begin() + row.cand_count, moves.end(), dcfn_detail::BetterMove{});
    for (int i = 0; i < row.cand_count; ++i) {
        moves[i].equity = unit(moves[i].equity);
        trial->cands.push_back(moves[i]);
    }
}

RolloutStrategy::RecordedPaths DirectCubefulEngine::record_paths(
    const Board& start, const CubeInfo& initial, int basis, int n, uint32_t seed, int threads, int checker,
    int late, int threshold, int cube, int cube_late, int leaf, RolloutHooks& hooks) const {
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
    const dcfn_detail::OpeningDice dice(seed);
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
                    const int award = dcfn_detail::exact_board_award(board);
                    if (award) row.cd_probs = dcfn_detail::terminal_cubeless_probs(award);
                    else row.cd_probs = v6_.readout_cubeless5_from_summary(sum);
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
                        ci = dcfn_detail::taken_cube(ci, row.cube_action == 3 ? 4 : 2);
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
                    r = dcfn_detail::DICE_PAIR_TO_R21[row.die1][row.die2];
                }
                const int ply = j == 1 ? 1 : dcfn_detail::rollout_move_ply(board, j < threshold ? checker : late);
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

} // namespace bgbot
