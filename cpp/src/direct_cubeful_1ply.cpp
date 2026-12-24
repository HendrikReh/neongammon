// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Encoding, scoring and batches at 1-ply.
#include "direct_cubeful_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace bgbot {

template <bool Secondary>
dcfn_v6::CompiledCtxV6& DirectCubefulEngine::get_compiled_ctx_v6(const CubeInfo& ci, bool ica) const {
    struct V6CtxSlot {
        uint64_t stamp = 0;
        dcfn_v6::CompiledCtxV6 cctx{};
    };
    // A consecutive batch of up to four contexts must stay resident
    // until all its readouts complete (2P roots and fused VR).
    static constexpr size_t WAYS = 8;
    struct V6CtxCache {
        std::vector<V6CtxSlot> slots = std::vector<V6CtxSlot>(WAYS);
        uint64_t keys[WAYS]{};
        uint64_t stamp = 0;
    };
    static thread_local V6CtxCache cache;
    auto& [slots, keys, stamp] = cache;

    const uint64_t key = (dcfn_detail::context_key(engine_id_, ci) << 1) ^ (ica ? 1ULL : 0ULL);

    V6CtxSlot* hit = nullptr;
    size_t lru_w = 0;
    uint64_t min_st = std::numeric_limits<uint64_t>::max();
    for (size_t w = 0; w < WAYS; ++w) {
        auto& sl = slots[w];
        if (sl.stamp && keys[w] == key && sl.cctx.cached_ica == ica && dcfn_detail::same_cube_slot_ci(sl.cctx.cached_ci, ci)) {
            hit = &sl;
            break;
        }
        if (sl.stamp < min_st) {
            min_st = sl.stamp;
            lru_w = w;
        }
    }
    if (!hit) {
        hit = &slots[lru_w];
        keys[lru_w] = key;
        hit->cctx.cache_key = key;
        hit->cctx.cached_ci = ci;
        hit->cctx.cached_ica = ica;
        hit->cctx.has_mask_cache = false;
        hit->cctx.spec_val_mask = 0;
        hit->cctx.spec_out_mask = 0;
        dcfn_v6::encode_ctx23(ci, ica, dcfn_detail::universal_payoff_psi20, hit->cctx.ctx23);
    }
    hit->stamp = ++stamp;
    return hit->cctx;
}

template dcfn_v6::CompiledCtxV6& DirectCubefulEngine::get_compiled_ctx_v6<false>(const CubeInfo&, bool) const;

void DirectCubefulEngine::init_move_base_v6(const Board& mover_board, MoveBaseV6& base) const {
    base.board = mover_board;
    base.spec = v6_.classify_board_v6(flip(mover_board), mover_board, base.race, base.glob,
                                      nullptr, nullptr, nullptr, 0, &base.front, -1, &base.regime20);
    base.stem_id = base.race ? v6_.race_stem_for_spec(base.spec) : v6_.cont_stem_for_spec(base.spec);
    move_stem_v6(base.race, base.stem_id).compute_preact(mover_board, base.glob, base.preact, base.bar_off);
}

void DirectCubefulEngine::encode_move_v6(
    const MoveBaseV6& base, const Board& post_b, const Board& opp_b, dcfn_v6::BoardSummaryV6& sum, float* h0,
    int pinned_regime20) const {
    bool race = false;
    alignas(64) float glob[dcfn_v6::MAX_GLOB_DIM];
    sum.spec_id = static_cast<int16_t>(v6_.classify_board_v6(
        opp_b, post_b, race, glob, &sum.limits,
        base.race ? nullptr : &base.board, base.race ? nullptr : base.glob + 7, base.front,
        nullptr, pinned_regime20));
    std::memcpy(sum.phase16, glob, dcfn_v6::PHASE_DIM * sizeof(float));
    const int stem_id = race ? v6_.race_stem_for_spec(sum.spec_id) : v6_.cont_stem_for_spec(sum.spec_id);
    const auto& stem = move_stem_v6(race, stem_id);
    if (race == base.race && stem_id == base.stem_id) {
        stem.apply_full_delta_to_h0(base.board, base.bar_off, base.glob, post_b, glob, base.preact, h0);
    } else {
        stem.compute_h0_direct(post_b, glob, h0);
    }
}

float DirectCubefulEngine::gammonless_value(
    const dcfn_v6::BoardSummaryV6& sum, dcfn_v6::CompiledCtxV6& ctx, const CubeInfo& ci,
    CubefulOutcomes* outcomes) const {
    const bool ica = ctx.cached_ica;
    auto value = [&](dcfn_v6::CompiledCtxV6& c, const CubeInfo& rules, CubefulOutcomes* out) {
        return v6_.eval_summary_for_ctx(sum, c, rules, out);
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
    const float take = gammonless_no_double(dead, dcfn_detail::taken_cube(ci));
    float beaver = 4.f * take;
    if (ci.max_cube_value && can_beaver(ci)) {
        beaver = 4.f * gammonless_no_double(dead, dcfn_detail::taken_cube(ci, 4));
    }
    return dcfn_detail::combine_nd_take_direct(nd, take, ci, beaver).optimal_equity;
}

float DirectCubefulEngine::free_double_value(
    const dcfn_v6::BoardSummaryV6& sum, const CubeInfo& ci, CubefulOutcomes* outcomes) const {
    const auto branches = dcfn_detail::cube_branches(ci);
    CubefulOutcomes outs[3]{};
    float eq[3]{};
    for (int b = 0; b < branches.n; ++b) {
        eq[b] = roller_equity_v6(sum, get_compiled_ctx_v6<true>(branches.ci[b], /*ica=*/false),
                                 branches.ci[b], outcomes ? &outs[b] : nullptr);
    }
    const auto cd = dcfn_detail::decide_cube(branches, eq, outcomes ? outs : nullptr);
    if (outcomes) *outcomes = cd.outcomes_optimal;
    // Every play that lets the opponent cash is worth the same, which would leave
    // the choice to the board order. Prefer the one closest to a take. The
    // difference stays within PICK_TIE_EPS, so searches still see a tie.
    if (cd.should_double && !cd.should_take) return 1.0f - dcfn_detail::PICK_TIE_EPS / cd.equity_dt;
    return cd.optimal_equity;
}

float DirectCubefulEngine::play_on_value(
    float value, const dcfn_v6::BoardSummaryV6& sum, const CubeInfo& ci) const {
    const bool roller = value > 0.0f;
    const CubeInfo doubler = roller ? ci : flip_cube_perspective(ci);
    if (!can_double(doubler) || !loss_ends_match(doubler)) return value;
    // The same stake with the cube out of play. With the cube at 1 that is the
    // Crawford game, which leads to the same scores.
    CubeInfo held = ci;
    if (ci.cube_value == 1) held.match.is_crawford = true;
    else held.owner = roller ? CubeOwner::OPPONENT : CubeOwner::PLAYER;
    const float play_on = v6_.eval_summary_for_ctx(
        sum, get_compiled_ctx_v6<true>(held, /*ica=*/false), held, nullptr);
    return roller ? std::max(value, play_on) : std::min(value, play_on);
}

void DirectCubefulEngine::run_v6_grouped_trunks(
    const float* __restrict h0_stride_maxS, int cnt, const int32_t* __restrict uids,
    dcfn_v6::BoardSummaryV6* __restrict summaries, bool need_cl6) const {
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

    // Rows gathered by specialist. The callers' rows are in their PlayBatch.
    struct Groups {
        std::vector<float> h0;
        std::vector<float> head;
        std::vector<int> orig;
        std::vector<int> dst;
    };
    static thread_local Groups groups;
    auto& [grp_h0, grp_head, grp_orig, grp_dst] = groups;

    if (all_same) {
        const int S_sp = v6_.specs[static_cast<size_t>(first_sid)].S;
        if (grp_h0.size() < static_cast<size_t>(cnt) * static_cast<size_t>(S_sp)) {
            grp_h0.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_S);
        }
        if (grp_head.size() < static_cast<size_t>(cnt) * static_cast<size_t>(v6_.head_out)) {
            grp_head.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_HEAD_OUT);
        }
        for (int k = 0; k < cnt; ++k) {
            std::memcpy(grp_h0.data() + static_cast<size_t>(k) * static_cast<size_t>(S_sp),
                        h0_stride_maxS + static_cast<size_t>(k) * dcfn_v6::MAX_S,
                        static_cast<size_t>(S_sp) * sizeof(float));
        }
        v6_.forward_specialist_h0_to_head(first_sid, grp_h0.data(), cnt, grp_head.data(), v6_.head_out, need_cl6);
        for (int k = 0; k < cnt; ++k) {
            const int dst_i = uids ? uids[k] : k;
            std::memcpy(summaries[dst_i].head_buf,
                        grp_head.data() + static_cast<size_t>(k) * static_cast<size_t>(v6_.head_out),
                        static_cast<size_t>(v6_.head_out) * sizeof(float));
        }
        return;
    }

    int sp_off[dcfn_v6::MAX_SPECS + 1]{};
    for (int s = 0; s < nsp; ++s) sp_off[s + 1] = sp_off[s] + sp_cnt[s];
    int sp_cur[dcfn_v6::MAX_SPECS]{};
    std::memcpy(sp_cur, sp_off, static_cast<size_t>(nsp) * sizeof(int));

    // Test the one that grows last, in case an earlier call ran out of memory.
    if (static_cast<int>(grp_dst.size()) < cnt) {
        grp_orig.resize(static_cast<size_t>(std::max(64, cnt)));
        grp_dst.resize(static_cast<size_t>(std::max(64, cnt)));
    }
    if (grp_h0.size() < static_cast<size_t>(cnt) * dcfn_v6::MAX_S) {
        grp_h0.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_S);
    }
    if (grp_head.size() < static_cast<size_t>(cnt) * static_cast<size_t>(v6_.head_out)) {
        grp_head.resize(static_cast<size_t>(std::max(64, cnt)) * dcfn_v6::MAX_HEAD_OUT);
    }

    for (int k = 0; k < cnt; ++k) {
        const int dst_i = uids ? uids[k] : k;
        const int sid = summaries[dst_i].spec_id;
        const int pos = sp_cur[sid]++;
        grp_orig[static_cast<size_t>(pos)] = k;
        grp_dst[static_cast<size_t>(pos)] = dst_i;
    }

    for (int sid = 0; sid < nsp; ++sid) {
        const int gn = sp_cnt[sid];
        if (gn <= 0) continue;
        const int g0 = sp_off[sid];
        if (gn == 1) {
            const int orig_k = grp_orig[static_cast<size_t>(g0)];
            const int dst_i = grp_dst[static_cast<size_t>(g0)];
            v6_.forward_specialist_h0_to_head(
                sid, h0_stride_maxS + static_cast<size_t>(orig_k) * dcfn_v6::MAX_S,
                1, summaries[dst_i].head_buf, v6_.head_out, need_cl6);
            continue;
        }
        const int S_sp = v6_.specs[static_cast<size_t>(sid)].S;
        for (int r = 0; r < gn; ++r) {
            const int orig_k = grp_orig[static_cast<size_t>(g0 + r)];
            std::memcpy(grp_h0.data() + static_cast<size_t>(r) * static_cast<size_t>(S_sp),
                        h0_stride_maxS + static_cast<size_t>(orig_k) * dcfn_v6::MAX_S,
                        static_cast<size_t>(S_sp) * sizeof(float));
        }
        v6_.forward_specialist_h0_to_head(sid, grp_h0.data(), gn, grp_head.data(), v6_.head_out, need_cl6);
        for (int r = 0; r < gn; ++r) {
            const int dst_i = grp_dst[static_cast<size_t>(g0 + r)];
            std::memcpy(summaries[dst_i].head_buf,
                        grp_head.data() + static_cast<size_t>(r) * static_cast<size_t>(v6_.head_out),
                        static_cast<size_t>(v6_.head_out) * sizeof(float));
        }
    }
}

DirectCubeDecision DirectCubefulEngine::eval_cube_from_summary_v6(
    const dcfn_v6::BoardSummaryV6& sum, const CubeInfo& roller_ci, bool with_outcomes,
    float* branch_eq) const {
    const auto branches = dcfn_detail::cube_branches(roller_ci);
    CubefulOutcomes outs[3]{};
    float eq[3]{};
    for (int b = 0; b < branches.n; ++b) {
        eq[b] = roller_equity_v6(sum, get_compiled_ctx_v6(branches.ci[b], /*ica=*/false),
                                 branches.ci[b], with_outcomes ? &outs[b] : nullptr);
    }
    if (branch_eq) std::copy_n(eq, 3, branch_eq);

    auto cd = dcfn_detail::decide_cube(branches, eq, with_outcomes ? outs : nullptr);
    if (with_outcomes && v6_.has_cubeless6) {
        dcfn_detail::set_cubeless(cd, v6_.readout_cubeless5_from_summary(sum), roller_ci);
    }
    return cd;
}

DirectCubeDecision DirectCubefulEngine::eval_cube_1ply_v6(
    const Board& roller_board, const CubeInfo& roller_ci, bool with_outcomes) const {
    const Board post_b = flip(roller_board);
    dcfn_v6::BoardSummaryV6 sum{};
    v6_.encode_single_board_summary(roller_board, post_b, sum, /*use_deep_cube=*/true);
    return eval_cube_from_summary_v6(sum, roller_ci, with_outcomes);
}

void DirectCubefulEngine::encode_candidates_v6(
    const Board& mover_board, const std::vector<Board>& cands, const int* idx, int n,
    dcfn_v6::BoardSummaryV6* sums, float* h0) const {
    if (n <= 2) {
        for (int s = 0; s < n; ++s) {
            const Board& post_b = cands[static_cast<size_t>(idx[s])];
            v6_.encode_board_stem(flip(post_b), post_b, sums[s], h0 + static_cast<size_t>(s) * dcfn_v6::MAX_S);
        }
        return;
    }
    MoveBaseV6 base;
    init_move_base_v6(mover_board, base);
    for (int s = 0; s < n; ++s) {
        const Board& post_b = cands[static_cast<size_t>(idx[s])];
        encode_move_v6(base, post_b, flip(post_b), sums[s], h0 + static_cast<size_t>(s) * dcfn_v6::MAX_S);
    }
}

void DirectCubefulEngine::score_exact_move_v6(
    const dcfn_detail::ExactAward& exact, const CubeInfo& mover_ci, const CubeInfo& opp_ci,
    bool with_outcomes, bool want_cl, DirectMoveEval& mv) const {
    if (with_outcomes) {
        const auto cd = dcfn_detail::exact_award_decision(exact, opp_ci);
        mv.equity = -cd.optimal_equity;
        mv.outcomes = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
    } else {
        mv.equity = -dcfn_detail::exact_award_equity(exact, opp_ci);
    }
    if (want_cl) {
        dcfn_detail::set_cubeless(mv, dcfn_detail::flip_cubeless_probs(
            dcfn_detail::terminal_cubeless_probs(exact.award)), mover_ci);
    }
}

void DirectCubefulEngine::score_move_v6(
    const dcfn_v6::BoardSummaryV6& sum, dcfn_v6::CompiledCtxV6& ctx, const CubeInfo& mover_ci,
    const CubeInfo& opp_ci, bool with_outcomes, bool want_cl, DirectMoveEval& mv) const {
    CubefulOutcomes opp_o{};
    mv.equity = -roller_equity_v6(sum, ctx, opp_ci, with_outcomes ? &opp_o : nullptr);
    if (with_outcomes) mv.outcomes = dcfn_detail::flip_outcomes(opp_o);
    if (want_cl) {
        dcfn_detail::set_cubeless(
            mv, dcfn_detail::flip_cubeless_probs(v6_.readout_cubeless5_from_summary(sum)), mover_ci);
    }
}

std::vector<DirectMoveEval> DirectCubefulEngine::eval_checker_1ply_v6(
    const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci, bool with_outcomes) const {
    const CheckerRequest turn{mover_board, die1, die2, mover_ci};
    std::vector<DirectMoveEval> out;
    eval_checker_1ply_chunk_v6(&turn, 1, with_outcomes, &out);
    return out;
}

void DirectCubefulEngine::eval_checker_1ply_chunk_v6(
    const CheckerRequest* reqs, size_t n_turns, bool with_outcomes, std::vector<DirectMoveEval>* outs) const {
    // The plays of one turn that need the network: [begin, end) in batch->live.
    struct PendingTurn { size_t turn; size_t begin; size_t end; };
    static thread_local std::vector<PendingTurn> pending;
    const dcfn_detail::PlayBatchLease batch;
    auto& cands = batch->plays;
    auto& nn_idx = batch->live;
    const bool want_cl = with_outcomes && v6_.has_cubeless6;

    pending.clear();
    nn_idx.clear();
    for (size_t t = 0; t < n_turns; ++t) {
        const CubeInfo opp_ci = flip_cube_perspective(reqs[t].ci);
        auto& out = outs[t];
        cands.clear();
        possible_boards_unsorted(reqs[t].b, reqs[t].d1, reqs[t].d2, cands);
        out.clear();
        out.resize(cands.size());

        const size_t begin = nn_idx.size();
        for (size_t i = 0; i < out.size(); ++i) {
            out[i].board = cands[i];
            const auto exact = dcfn_detail::exact_award(flip(cands[i]));
            if (exact.award == 0) nn_idx.push_back(static_cast<int>(i));
            else score_exact_move_v6(exact, reqs[t].ci, opp_ci, with_outcomes, want_cl, out[i]);
        }
        const size_t end = nn_idx.size();
        if (end == begin) continue;

        batch->reserve_rows(end);
        encode_candidates_v6(reqs[t].b, cands, &nn_idx[begin], static_cast<int>(end - begin),
                             &batch->sums[begin], batch->h0_row(begin));
        pending.push_back({t, begin, end});
    }

    run_v6_grouped_trunks(batch->h0.data(), static_cast<int>(nn_idx.size()), nullptr, batch->sums.data());
    for (const auto& pd : pending) {
        const CubeInfo& mover_ci = reqs[pd.turn].ci;
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        auto& ctx = get_compiled_ctx_v6(opp_ci, can_double(opp_ci));
        for (size_t s = pd.begin; s < pd.end; ++s) {
            score_move_v6(batch->sums[s], ctx, mover_ci, opp_ci, with_outcomes, want_cl,
                          outs[pd.turn][static_cast<size_t>(nn_idx[s])]);
        }
    }

    for (size_t t = 0; t < n_turns; ++t) {
        if (!outs[t].empty()) dcfn_detail::rank_moves(outs[t]);
    }
}

void DirectCubefulEngine::eval_cube_1ply_chunk_v6(
    const CubeRequest* reqs, size_t n_pos, bool with_outcomes, DirectCubeDecision* outs) const {
    const dcfn_detail::PlayBatchLease batch;
    auto& live_pos = batch->live;
    live_pos.clear();
    batch->reserve_rows(n_pos);

    for (size_t i = 0; i < n_pos; ++i) {
        const Board& rb = reqs[i].b;
        const CubeInfo& rci = reqs[i].ci;
        if (dcfn_detail::exact_board_award(rb) != 0) {
            outs[i] = evaluate_cube_1ply(rb, rci, with_outcomes);
            continue;
        }
        const size_t slot = live_pos.size();
        v6_.encode_board_stem(rb, flip(rb), batch->sums[slot], batch->h0_row(slot),
                              /*use_deep_cube=*/true);
        live_pos.push_back(static_cast<int>(i));
    }

    const int tot_live = static_cast<int>(live_pos.size());
    if (tot_live <= 0) return;

    run_v6_grouped_trunks(batch->h0.data(), tot_live, nullptr, batch->sums.data());

    for (int s = 0; s < tot_live; ++s) {
        const auto pos_idx = static_cast<size_t>(live_pos[static_cast<size_t>(s)]);
        const CubeInfo& rci = reqs[pos_idx].ci;
        const auto& sum = batch->sums[static_cast<size_t>(s)];

        outs[pos_idx] = eval_cube_from_summary_v6(sum, rci, with_outcomes);
    }
}

bool DirectCubefulEngine::eval_cube_1ply_v6_lazy(
    const Board& roller_board, const CubeInfo& roller_ci, DirectCubeDecision& out_cd,
    V6LazyCubePack& out_pack) const {
    if (dcfn_detail::exact_board_award(roller_board) != 0) return false;

    out_pack.mode = 1;
    out_pack.roller_ci = roller_ci;
    const Board post_b = flip(roller_board);
    v6_.encode_single_board_summary(roller_board, post_b, out_pack.sum, /*use_deep_cube=*/true);

    float eq[3];
    out_cd = eval_cube_from_summary_v6(out_pack.sum, roller_ci, /*with_outcomes=*/false, eq);
    const auto branches = dcfn_detail::cube_branches(roller_ci);
    out_pack.legal = branches.can_double() ? 1u : 0u;
    out_pack.eq_nd = eq[0];
    out_pack.eq_tk = eq[1];
    out_pack.bev_cap = branches.capped_beaver() ? 4.0f * eq[2] : std::numeric_limits<float>::infinity();
    out_pack.has_cl = v6_.has_cubeless6 ? 1u : 0u;
    if (v6_.has_cubeless6) {
        dcfn_detail::set_cubeless(out_cd, v6_.readout_cubeless5_from_summary(out_pack.sum), roller_ci);
        std::copy_n(out_cd.probs.data(), 5, out_pack.probs5);
    }
    return true;
}

void DirectCubefulEngine::materialize_v6_cube_outcomes(
    const V6LazyCubePack& pack, CubefulOutcomes& out_nd, CubefulOutcomes& out_dt,
    CubefulOutcomes& out_opt) const {
    auto& cctx0 = get_compiled_ctx_v6(pack.roller_ci, /*ica=*/false);
    eval_summary_v6(pack.sum, cctx0, pack.roller_ci, &out_nd);
    if (!pack.legal) {
        out_dt = out_nd;
        out_opt = out_nd;
        return;
    }
    const bool capped_beaver = pack.roller_ci.max_cube_value > 0 &&
        pack.bev_cap < 2.0f * pack.eq_tk && pack.bev_cap <= 1.0f;
    const CubeInfo tk_ci = dcfn_detail::taken_cube(pack.roller_ci, capped_beaver ? 4 : 2);
    CubefulOutcomes o_tk{};
    auto& cctx1 = get_compiled_ctx_v6(tk_ci, /*ica=*/false);
    eval_summary_v6(pack.sum, cctx1, tk_ci, &o_tk);
    const auto cd = dcfn_detail::combine_nd_take_direct(
        pack.eq_nd, pack.eq_tk, pack.roller_ci, pack.bev_cap, &out_nd, &o_tk);
    out_dt = cd.outcomes_dt;
    out_opt = cd.outcomes_optimal;
}

void DirectCubefulEngine::eval_checker_1ply_v6_lazy(
    const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
    std::vector<DirectMoveEval>& out_mvs, std::vector<V6LazyMoveItem>& out_lazy_sorted,
    V6LazyMoveHeader& out_hdr) const {
    // The plays before sorting.
    struct Unsorted {
        std::vector<V6LazyMoveItem> items;
        std::vector<DirectMoveEval> mvs;
        std::vector<int> ord;
    };
    static thread_local Unsorted unsorted;
    auto& items = unsorted.items;
    auto& mvs = unsorted.mvs;
    auto& ord = unsorted.ord;
    const dcfn_detail::PlayBatchLease batch;
    auto& cands = batch->plays;
    auto& nn_idx = batch->live;

    out_mvs.clear();
    out_lazy_sorted.clear();
    cands.clear();
    possible_boards_unsorted(mover_board, die1, die2, cands);
    const int n = static_cast<int>(cands.size());
    const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
    const bool opp_ica = can_double(opp_ci);
    const bool want_cl = v6_.has_cubeless6;

    out_hdr.mode = 1;
    out_hdr.has_cl = want_cl ? 1u : 0u;
    out_hdr.opp_ica = opp_ica ? 1u : 0u;
    out_hdr.nm = static_cast<uint32_t>(n);
    out_hdr.opp_ci = opp_ci;
    if (n == 0) return;

    if (static_cast<int>(items.size()) < n) items.resize(static_cast<size_t>(std::max(64, n)));
    mvs.resize(static_cast<size_t>(n));
    ord.resize(static_cast<size_t>(n));
    nn_idx.clear();
    for (int i = 0; i < n; ++i) {
        ord[static_cast<size_t>(i)] = i;
        auto& mv = mvs[static_cast<size_t>(i)];
        mv.board = cands[static_cast<size_t>(i)];
        mv.has_cubeless = false;
        const auto exact = dcfn_detail::exact_award(flip(mv.board));
        auto& it = items[static_cast<size_t>(i)];
        it.exact_award = exact.award;
        it.is_game_over = exact.over ? 1u : 0u;
        if (exact.award == 0) nn_idx.push_back(i);
        else score_exact_move_v6(exact, mover_ci, opp_ci, /*with_outcomes=*/false, want_cl, mv);
    }

    const int nb = static_cast<int>(nn_idx.size());
    if (nb > 0) {
        batch->reserve_rows(static_cast<size_t>(nb));
        encode_candidates_v6(mover_board, cands, nn_idx.data(), nb, batch->sums.data(), batch->h0.data());
        run_v6_grouped_trunks(batch->h0.data(), nb, nullptr, batch->sums.data());
        auto& ctx = get_compiled_ctx_v6(opp_ci, opp_ica);
        for (int j = 0; j < nb; ++j) {
            const size_t i = static_cast<size_t>(nn_idx[static_cast<size_t>(j)]);
            const auto& sum = batch->sums[static_cast<size_t>(j)];
            score_move_v6(sum, ctx, mover_ci, opp_ci, /*with_outcomes=*/false, want_cl, mvs[i]);
            items[i].sum = sum;
        }
    }

    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return dcfn_detail::BetterMove{}(mvs[static_cast<size_t>(a)], mvs[static_cast<size_t>(b)]);
    });
    out_mvs.reserve(static_cast<size_t>(n));
    out_lazy_sorted.reserve(static_cast<size_t>(n));
    for (const int src : ord) {
        auto& mv = out_mvs.emplace_back(mvs[static_cast<size_t>(src)]);
        mv.equity_diff = mv.equity - out_mvs[0].equity;
        auto& it = out_lazy_sorted.emplace_back(items[static_cast<size_t>(src)]);
        if (want_cl) std::copy_n(mv.probs.data(), 5, it.probs5);
    }
}

CubefulOutcomes DirectCubefulEngine::materialize_v6_move_outcome(
    const V6LazyMoveHeader& hdr, const V6LazyMoveItem& item) const {
    CubefulOutcomes opp_o{};
    if (item.exact_award != 0) {
        opp_o = dcfn_detail::exact_award_decision(
            {item.exact_award, item.is_game_over != 0}, hdr.opp_ci).outcomes_optimal;
    } else {
        eval_summary_v6(item.sum, get_compiled_ctx_v6(hdr.opp_ci, hdr.opp_ica != 0), hdr.opp_ci, &opp_o);
    }
    return dcfn_detail::flip_outcomes(opp_o);
}

} // namespace bgbot
