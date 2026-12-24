// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Rollouts: one fused walk per trial for no double and double/take.
#include "direct_cubeful_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace bgbot {

namespace {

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
            const int blocks = n / 36;
            double variance_sum = 0.0;
            for (int r = 0; r < 21; ++r) {
                const double count = blocks * dcfn_detail::ROLLS_21[r].weight;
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

float gap_se_in_equity(double se, const CubeInfo& ci) {
    if (ci.is_money()) return static_cast<float>(se);
    // Both trial values are MWC. The affine offset cancels in DT - ND.
    const auto& m = ci.match;
    const double span = get_met_after(m.away1, m.away2, ci.cube_value, true, m.is_crawford)
                      - get_met_after(m.away1, m.away2, ci.cube_value, false, m.is_crawford);
    return span < 1e-10 ? 0.0f : static_cast<float>(2.0 * se / span);
}

} // namespace

struct DirectCubefulEngine::RolloutWalk {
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

DirectCubeDecision DirectCubefulEngine::evaluate_cube_rollout(
    const Board& roller_board, const CubeInfo& roller_ci, int level_code, int n_trials_override,
    uint32_t seed, int n_inner_threads, int trunc_depth_override, int dec_ply_override,
    int late_ply_override, int late_thresh_override, int leaf_ply_override, int cube_ply_override,
    int cube_late_ply_override, RolloutHooks* hooks, double target_se, int max_batches) const {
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

int DirectCubefulEngine::rollout_n_trials(int level_code, int n_trials_override) {
    const int default_trials = (level_code == 0) ? 1296 : ((level_code >= 2) ? 360 : 72);
    return (n_trials_override > 0) ? n_trials_override : default_trials;
}

int DirectCubefulEngine::rollout_trial_units(
    const Board& roller_board, const CubeInfo& roller_ci, int level_code, int n_trials_override) const {
    if (dcfn_detail::exact_board_award(roller_board) != 0) return 0;
    const int n = rollout_n_trials(level_code, n_trials_override);
    return (roller_ci.max_cube_value > 0 && can_double(roller_ci) &&
            can_beaver(roller_ci)) ? 2 * n : n;
}

std::vector<DirectMoveEval> DirectCubefulEngine::evaluate_checker_rollout(
    const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci, int level_code,
    int n_trials_override, uint32_t seed, int filter_max_moves, float filter_threshold, int n_inner_threads,
    int trunc_depth_override, int dec_ply_override, int late_ply_override, int late_thresh_override,
    int leaf_ply_override, int cube_ply_override, int cube_late_ply_override,
    const std::vector<Board>* force_boards, RolloutHooks* hooks, double target_se, int max_batches) const {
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
                dcfn_detail::set_cubeless(moves[idx], dcfn_detail::flip_cubeless_probs(
                    dcfn_detail::terminal_cubeless_probs(static_cast<int>(over))), mover_ci);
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
            dcfn_detail::set_cubeless(moves[idx], dcfn_detail::flip_cubeless_probs(cd.probs), mover_ci);
        }
    };

    for (int i = 0; i < n; ++i) {
        if (to_roll[i]) rollout_one(i);
    }

    // A shallow survivor can enter either displayed top slot after
    // re-ranking. Resolve in final sort order, including exact ties.
    while (!is_cancelled()) {
        auto better = [&](int i, int j) {
            return j < 0 || dcfn_detail::BetterMove{}(moves[i], moves[j]);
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

    dcfn_detail::rank_moves(moves);
    return moves;
}

DirectCubeDecision DirectCubefulEngine::rollout_cube_fused_v6(
    const Board& start_board, const CubeInfo& roller_ci, int n_trials, int trunc_depth, int dec_ply,
    int late_ply, int late_thresh, int leaf_ply, int cube_ply, int cube_late_ply, uint32_t seed,
    int n_inner_threads, RolloutHooks* hooks, RolloutWalk* walk, double* fixed_trials) const {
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
        init_ci[1] = dcfn_detail::taken_cube(roller_ci);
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
                            m1_ci[b] = dcfn_detail::taken_cube(m1_ci[b], (cds1[b].is_beaver ? 4 : 2));
                        }
                    }
                    if (want_cl && (e.settled_pass[0] || (n_branches == 2 && e.settled_pass[1]))) {
                        const auto opp_cl = v6_.readout_cubeless5_from_summary(sum1);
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

    const dcfn_detail::OpeningDice dice(seed);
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
                                        const auto cl_c = v6_.readout_cubeless5_from_summary(sum_c);
                                        trial_cl = sp_turn ? cl_c : dcfn_detail::flip_cubeless_probs(cl_c);
                                        has_trial_cl = true;
                                    }
                                    settled[b] = true;
                                } else {
                                    if (cds[b].is_beaver) any_beav = true;
                                    cur_ci[b] = dcfn_detail::taken_cube(cur_ci[b], (cds[b].is_beaver ? 4 : 2));
                                    post_q_slot[b] = cds[b].is_beaver ? -1 : vr2p.tk_slot[b];
                                }
                            }
                            if (settled[0] && settled[1]) break;
                        }

                        const int d1 = static_cast<int>(rng() % 6) + 1;
                        const int d2 = static_cast<int>(rng() % 6) + 1;
                        const int r_actual = dcfn_detail::DICE_PAIR_TO_R21[d1][d2];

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
                    const int cur_ply = dcfn_detail::rollout_move_ply(cur_b, step < late_thresh ? dec_ply : late_ply);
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
                            const CubeInfo tk_o = dcfn_detail::taken_cube(cur_ci[b], cds_leaf[b].is_beaver ? 4 : 2);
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
                        const auto cl_l = v6_.readout_cubeless5_from_summary(sum_leaf);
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
            dcfn_detail::set_cubeless(cd, cl_nd, roller_ci);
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
        dcfn_detail::set_cubeless(cd, cl_nd, roller_ci);
    }
    return cd;
}

} // namespace bgbot
