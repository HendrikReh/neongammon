// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Rollouts: no double and double/take on the same dice, each on its own board.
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
    // One branch after its first play and the opponent's cube action.
    struct Opening {
        Board board{};  // The opponent is on roll.
        GameResult over = GameResult::NOT_OVER;
        bool passed = false;  // The opponent doubled and the roller passed.
        CubeInfo ci{};
        double reply_mean = 0.0;
    };
    // What all trials with the same first roll share. The first trial fills it.
    struct FirstRoll {
        std::atomic<uint8_t> state{0};  // 0=empty, 1=filling, 2=ready
        Opening branch[2];
        RollFan replies[2];
        std::array<float, 5> pass_cl{};
    };

    int trials = 0;
    RolloutMoments branch[2], take_gap, beaver_gap;
    double out78[2][dcfn_detail::OUT_CLASSES]{};
    double cl5[5]{};
    std::unique_ptr<RollFan[]> first_plays = std::make_unique<RollFan[]>(2);
    std::unique_ptr<FirstRoll[]> first_rolls = std::make_unique<FirstRoll[]>(21);
    // Capped beaver only: its own walk and the per-trial values to pair.
    std::unique_ptr<RolloutWalk> beaver;
    std::vector<double> nd_trials, beaver_trials;
};

DirectCubeDecision DirectCubefulEngine::evaluate_cube_rollout(
    const Board& roller_board, const CubeInfo& roller_ci, int level_code, int n_trials_override,
    uint32_t seed, int n_inner_threads, TrialStops stops, int dec_ply_override,
    int late_ply_override, int late_thresh_override, int leaf_ply_override, int cube_ply_override,
    int cube_late_ply_override, RolloutHooks* hooks, double target_se, int max_batches) const {
    const int award = dcfn_detail::exact_board_award(roller_board);
    if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, true);

    const int n_trials = rollout_n_trials(level_code, n_trials_override);
    if (hooks && !hooks->fixed_total) {
        hooks->add_total(rollout_trial_units(roller_board, roller_ci, level_code, n_trials_override));
        hooks->report_start();
    }
    // Longer trials correct positions that the network misjudges, but are
    // noisier. 3T averages a short and a long one, which share their dice.
    if (stops.last < 0) stops = level_code == 0 ? 200 : level_code >= 3 ? TrialStops(21, 7) : level_code == 2 ? 7 : 5;
    if (stops.last == 0) stops.last = 200;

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
            roller_board, roller_ci, n_trials, stops,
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
    TrialStops stops, int dec_ply_override, int late_ply_override, int late_thresh_override,
    int leaf_ply_override, int cube_ply_override, int cube_late_ply_override,
    const std::vector<Board>* force_boards, RolloutHooks* hooks, double target_se, int max_batches) const {
    // 1T is meant to be quick. Next to any longer rollout a 3-ply screen costs
    // little, and it misses the best play far less often than a 2-ply one.
    const int screen_ply = level_code == 1 ? 1 : 3;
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
            stops, dec_ply_override, late_ply_override, late_thresh_override, leaf_ply_override,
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
    const Board& start_board, const CubeInfo& roller_ci, int n_trials, TrialStops stops, int dec_ply,
    int late_ply, int late_thresh, int leaf_ply, int cube_ply, int cube_late_ply,
    uint32_t seed, int n_inner_threads, RolloutHooks* hooks, RolloutWalk* walk, double* fixed_trials) const {
    const int trunc_depth = stops.last;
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

    using FirstRoll = RolloutWalk::FirstRoll;
    if (dec_ply <= 1 && first_trial == 0) {
        eval_v6_21rolls_multi_ctx(start_board, init_ci, n_branches, walk->first_plays.get(), nullptr);
    }

    auto fill_first_roll = [&](int r0, FirstRoll& e) {
        const auto& roll = dcfn_detail::ROLLS_21[r0];
        bool live[2]{};
        for (int b = 0; b < n_branches; ++b) {
            auto& o = e.branch[b];
            Board post = start_board;  // Kept on a dance.
            if (dec_ply <= 1) post = walk->first_plays[b].best[r0];
            else pick_best_move_rollout(start_board, roll.d1, roll.d2, init_ci[b], dec_ply, post);
            o.board = flip(post);
            o.over = check_game_over(o.board);
            o.ci = flip_cube_perspective(init_ci[b]);
            live[b] = o.over == GameResult::NOT_OVER && trunc_depth > 1;
        }
        const int n = live[0] && live[1] && e.branch[0].board == e.branch[1].board ? 2 : 1;

        const int first_cube_ply = (1 < late_thresh) ? cube_ply : cube_late_ply;
        for (int b0 = 0; b0 < n_branches; b0 += n) {
            const CubeInfo cis[2] = {e.branch[b0].ci, e.branch[1].ci};
            const bool active[2] = {live[b0] && can_double(cis[0]), n == 2 && can_double(cis[1])};
            if (!active[0] && !active[1]) continue;
            DirectCubeDecision cds[2]{};
            dcfn_v6::BoardSummaryV6 sum{};
            eval_multi_branch_cube_v6(e.branch[b0].board, cis, active, n, first_cube_ply, /*is_leaf=*/false, cds, &sum);
            for (int k = 0; k < n; ++k) {
                const int b = b0 + k;
                if (!active[k] || !cds[k].should_double) continue;
                if (cds[k].should_take) {
                    e.branch[b].ci = dcfn_detail::taken_cube(cis[k], cds[k].is_beaver ? 4 : 2);
                    continue;
                }
                e.branch[b].passed = true;
                live[b] = false;
                if (want_cl && b == 0) {
                    e.pass_cl = dcfn_detail::flip_cubeless_probs(v6_.readout_cubeless5_from_summary(sum));
                }
            }
        }

        if (n == 2 && live[0] && live[1]) {
            const CubeInfo cis[2] = {e.branch[0].ci, e.branch[1].ci};
            eval_v6_21rolls_multi_ctx(e.branch[0].board, cis, 2, e.replies, nullptr);
        } else {
            for (int b = 0; b < n_branches; ++b) {
                if (live[b]) eval_v6_21rolls_multi_ctx(e.branch[b].board, &e.branch[b].ci, 1, &e.replies[b], nullptr);
            }
        }
        for (int b = 0; b < n_branches; ++b) {
            if (live[b]) e.branch[b].reply_mean = e.replies[b].mean(e.branch[b].ci);
        }
    };

    auto ensure_first_roll = [&](int r0) -> const FirstRoll& {
        auto& e = walk->first_rolls[r0];
        if (e.state.load(std::memory_order_acquire) == 2) return e;
        uint8_t expected = 0;
        if (e.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            fill_first_roll(r0, e);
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

    // Trials often reach the same board on the third roll. The key covers one
    // cube state, so a branch never reads plays ranked for the other's cube.
    struct FanSlot {
        std::atomic<uint64_t> seq{0};
        uint64_t key = 0;
        Board board{};
        double mean = 0.0;
        RollFan fan{};
    };
    static constexpr size_t FAN_CACHE_SIZE = 1024;
    static std::vector<FanSlot> fan_cache(FAN_CACHE_SIZE);

    auto fan_key = [&](const Board& b, const CubeInfo& ci) -> uint64_t {
        return dcfn_detail::context_key(engine_id_, ci) ^ (cur_gen * 0x9E3779B97F4A7C15ULL) ^
               dcfn_detail::hash_board26_fast(b);
    };
    auto read_fan = [&](const Board& b, const CubeInfo& ci, int r, RollFan::Pick& out) {
        const uint64_t key = fan_key(b, ci);
        auto& slot = fan_cache[static_cast<size_t>(key) & (FAN_CACHE_SIZE - 1u)];
        const uint64_t claim = dcfn_detail::claim_read(slot.seq);
        if (!claim) return false;
        const bool hit = slot.key == key && slot.board == b;
        if (hit) out = slot.fan.pick(r, slot.mean);
        slot.seq.store(claim, std::memory_order_release);
        return hit;
    };
    auto store_fan = [&](const Board& b, const CubeInfo& ci, const RollFan& fan, double mean) {
        const uint64_t key = fan_key(b, ci);
        auto& slot = fan_cache[static_cast<size_t>(key) & (FAN_CACHE_SIZE - 1u)];
        uint64_t seq = slot.seq.load(std::memory_order_relaxed);
        if ((seq & 1ULL) || !slot.seq.compare_exchange_strong(
                seq, seq + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) return;
        slot.key = key;
        slot.board = b;
        slot.mean = mean;
        slot.fan = fan;
        slot.seq.store(seq + 2ULL, std::memory_order_release);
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

        RollFan fresh[2];
        Cube2PVrReuse cube_fans;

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
                const auto& e1 = ensure_first_roll(r0);

                struct Branch {
                    Board board{};
                    CubeInfo ci{};
                    bool live = false;
                    double raw = 0.0, luck = 0.0;
                    CubefulOutcomes out{};
                };
                Branch br[2];
                std::array<float, 5> trial_cl{};  // Of the no-double branch.

                // `sp`: the start player is the one the value belongs to.
                auto settle = [&](int b, float eq, const CubefulOutcomes& out, bool sp) {
                    auto& x = br[b];
                    x.raw = sp_val_from_eq(b, eq, x.ci, sp);
                    x.out = dcfn_detail::shift_outcomes_by_tiers(
                        sp ? out : dcfn_detail::flip_outcomes(out),
                        dcfn_detail::tier_from_cubes(basis_cv[b], x.ci.cube_value), init_ci[b]);
                    x.live = false;
                };
                auto set_cubeless = [&](const std::array<float, 5>& p, bool sp) {
                    trial_cl = sp ? p : dcfn_detail::flip_cubeless_probs(p);
                };
                // The board and cube are already those of the next roller.
                auto finish_game = [&](int b, GameResult over, bool sp) {
                    const int award = static_cast<int>(over);
                    settle(b, dcfn_detail::award_equity_norm(award, br[b].ci),
                           dcfn_detail::terminal_award_outcomes(award, br[b].ci), sp);
                    if (want_cl && b == 0) set_cubeless(dcfn_detail::terminal_cubeless_probs(award), sp);
                };
                auto drop = [&](int b, bool sp) {
                    CubefulOutcomes cash{};
                    cash.p[0] = 1.0f;
                    settle(b, 1.0f, cash, sp);
                };
                auto play = [&](int b, const Board& post, bool sp) {
                    br[b].board = flip(post);
                    br[b].ci = flip_cube_perspective(br[b].ci);
                    const GameResult over = check_game_over(br[b].board);
                    if (over != GameResult::NOT_OVER) finish_game(b, over, !sp);
                };
                auto add_luck = [&](int b, float actual, double mean, bool sp) {
                    br[b].luck += sp_val_from_eq(b, actual, br[b].ci, sp)
                                - sp_val_from_mean_unit(b, mean, br[b].ci, sp);
                };
                auto same_board = [&]() { return br[0].live && br[1].live && br[0].board == br[1].board; };
                auto same_state = [&]() { return same_board() && dcfn_detail::same_cube_slot_ci(br[0].ci, br[1].ci); };

                // --- Steps 0 and 1 come from the first roll's entry ---
                for (int b = 0; b < n_branches; ++b) {
                    const auto& o = e1.branch[b];
                    br[b].board = o.board;
                    br[b].ci = o.ci;
                    br[b].live = true;
                    if (o.over != GameResult::NOT_OVER) {
                        finish_game(b, o.over, false);
                    } else if (o.passed) {
                        drop(b, false);
                        if (b == 0) trial_cl = e1.pass_cl;
                    } else if (trunc_depth > 1) {
                        add_luck(b, e1.replies[b].eq[r1], o.reply_mean, false);
                        play(b, e1.replies[b].best[r1], false);
                    }
                }

                // One half-move of the `n` branches from `b0` on, which share a board.
                auto half_move = [&](int b0, int n, int step, int r) {
                    const bool sp = step % 2 == 0;
                    const Board board = br[b0].board;
                    const int step_cube_ply = (step < late_thresh) ? cube_ply : cube_late_ply;
                    int slot[2] = {-1, -1};

                    const bool active[2] = {can_double(br[b0].ci), n == 2 && can_double(br[1].ci)};
                    if (active[0] || active[1]) {
                        const bool twins = n == 2 && same_state();
                        const CubeInfo cis[2] = {br[b0].ci, br[1].ci};
                        const bool alive[2] = {true, n == 2 && !twins};
                        Cube2PVrReuse* fans = (step_cube_ply == 2) ? &cube_fans : nullptr;
                        DirectCubeDecision cds[2]{};
                        dcfn_v6::BoardSummaryV6 sum{};
                        eval_multi_branch_cube_v6(board, cis, active, twins ? 1 : n, step_cube_ply,
                                                  /*is_leaf=*/false, cds, &sum, alive, fans);
                        for (int k = 0; k < n; ++k) {
                            const int b = b0 + k;
                            const int j = twins ? 0 : k;
                            if (fans) slot[k] = fans->nd_slot[j];
                            if (!active[k] || !cds[j].should_double) continue;
                            if (cds[j].should_take) {
                                br[b].ci = dcfn_detail::taken_cube(br[b].ci, cds[j].is_beaver ? 4 : 2);
                                slot[k] = (fans && !cds[j].is_beaver) ? fans->tk_slot[j] : -1;
                            } else {
                                drop(b, sp);
                                if (want_cl && b == 0) set_cubeless(v6_.readout_cubeless5_from_summary(sum), sp);
                            }
                        }
                    }

                    // The rolls of this board: from the cube decision, the cache or the network.
                    const bool twins = n == 2 && same_state();
                    const bool use_cache = step == 2 && end_trial >= 288;
                    RollFan::Pick picks[2];
                    int todo[2];
                    int n_todo = 0;
                    for (int k = 0; k < (twins ? 1 : n); ++k) {
                        const auto& x = br[b0 + k];
                        if (!x.live) continue;
                        if (slot[k] >= 0) {
                            const auto& fan = cube_fans.fan[slot[k]];
                            picks[k] = fan.pick(r, fan.mean(x.ci));
                        } else if (!use_cache || !read_fan(board, x.ci, r, picks[k])) {
                            todo[n_todo++] = k;
                        }
                    }
                    if (n_todo > 0) {
                        CubeInfo cis[2];
                        for (int j = 0; j < n_todo; ++j) cis[j] = br[b0 + todo[j]].ci;
                        eval_v6_21rolls_multi_ctx(board, cis, n_todo, fresh, nullptr);
                        for (int j = 0; j < n_todo; ++j) {
                            const double mean = fresh[j].mean(cis[j]);
                            picks[todo[j]] = fresh[j].pick(r, mean);
                            if (use_cache) store_fan(board, cis[j], fresh[j], mean);
                        }
                    }

                    // A pure 6-point bearoff needs no more than 2-ply plays.
                    const int ply = dcfn_detail::rollout_move_ply(board, step < late_thresh ? dec_ply : late_ply);
                    Board post{};
                    for (int k = 0; k < n; ++k) {
                        const int b = b0 + k;
                        if (!br[b].live) continue;
                        const auto& pick = picks[twins ? 0 : k];
                        add_luck(b, pick.eq, pick.mean, sp);
                        if (k == 0 || !twins) {
                            post = pick_best_move_from_top2(pick.best, pick.second, pick.gap, br[b].ci, ply);
                        }
                        play(b, post, sp);
                    }
                };

                auto next_roll = [&](int step) {
                    // Both branches get this roll, whatever they played before.
                    const int d1 = static_cast<int>(rng() % 6) + 1;
                    const int d2 = static_cast<int>(rng() % 6) + 1;
                    const int r = dcfn_detail::DICE_PAIR_TO_R21[d1][d2];
                    const int n = same_board() ? 2 : 1;
                    for (int b0 = 0; b0 < n_branches; b0 += n) {
                        if (br[b0].live) half_move(b0, n, step, r);
                    }
                };

                // Truncation: the value of every branch still in play.
                auto stop = [&](int depth) {
                    const bool leaf_sp = depth % 2 == 0;
                    const int n_leaf = same_board() ? 2 : 1;
                    for (int b0 = 0; b0 < n_branches; b0 += n_leaf) {
                        if (!br[b0].live) continue;
                        const bool twins = n_leaf == 2 && same_state();
                        const CubeInfo cis[2] = {br[b0].ci, br[1].ci};
                        const bool active[2] = {true, n_leaf == 2 && !twins};
                        DirectCubeDecision cds[2]{};
                        dcfn_v6::BoardSummaryV6 sum{};
                        eval_multi_branch_cube_v6(br[b0].board, cis, active, twins ? 1 : n_leaf, leaf_ply,
                                                  /*is_leaf=*/true, cds, &sum);
                        for (int k = 0; k < n_leaf; ++k) {
                            const int b = b0 + k;
                            const auto& cd = cds[twins ? 0 : k];
                            CubefulOutcomes out{};
                            if (!cd.should_double) {
                                eval_summary_v6(sum, get_compiled_ctx_v6(cis[k], /*ica=*/false), cis[k], &out);
                            } else if (!cd.should_take) {
                                out.p[0] = 1.0f;
                            } else {
                                const CubeInfo taken = dcfn_detail::taken_cube(cis[k], cd.is_beaver ? 4 : 2);
                                CubefulOutcomes taken_out{};
                                eval_summary_v6(sum, get_compiled_ctx_v6(taken, /*ica=*/false), taken, &taken_out);
                                out = dcfn_detail::shift_outcomes_by_tiers(taken_out, cd.is_beaver ? 2 : 1, cis[k]);
                            }
                            settle(b, cd.optimal_equity, out, leaf_sp);
                            if (want_cl && b == 0) set_cubeless(v6_.readout_cubeless5_from_summary(sum), leaf_sp);
                        }
                    }
                };

                Branch first[2];
                std::array<float, 5> first_cl{};
                for (int step = 2; step < trunc_depth && (br[0].live || br[1].live); ++step) {
                    if (step == stops.first) {
                        // Value the trial here, then play on as if it had not stopped.
                        const Branch open[2] = {br[0], br[1]};
                        stop(step);
                        for (int b = 0; b < 2; ++b) {
                            first[b] = br[b];
                            br[b] = open[b];
                            first[b].live = open[b].live;
                        }
                        first_cl = trial_cl;
                    }
                    next_roll(step);
                }
                stop(trunc_depth);
                for (int b = 0; b < 2; ++b) {
                    if (!first[b].live) continue;
                    br[b].raw = 0.5 * (first[b].raw + br[b].raw);
                    br[b].luck = 0.5 * (first[b].luck + br[b].luck);
                    for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) {
                        br[b].out.p[k] = 0.5f * (first[b].out.p[k] + br[b].out.p[k]);
                    }
                }
                if (first[0].live) {
                    for (int k = 0; k < 5; ++k) trial_cl[k] = 0.5f * (first_cl[k] + trial_cl[k]);
                }

                const double nd = br[0].raw - br[0].luck;
                if (fixed_trials) fixed_trials[tr] = nd;
                if (legal_root) {
                    const double tk = br[1].raw - br[1].luck;
                    acc.take_gap.add((is_money ? 2.0 : 1.0) * tk - nd, r0);
                    if (capped_beaver) nd_trials[tr] = nd;
                    else if (can_beaver(roller_ci)) acc.beaver_gap.add(4.0 * tk - nd, r0);
                }
                for (int b = 0; b < n_branches; ++b) {
                    acc.branch[b].add(br[b].raw - br[b].luck, r0);
                    for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) {
                        acc.out78[b][k] += static_cast<double>(br[b].out.p[k]);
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
        bv = rollout_cube_fused_v6(start_board, bc, n_trials, stops,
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
