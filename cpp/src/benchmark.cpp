// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bgbot/benchmark.h"
#include "bgbot/multipy.h"
#include "bgbot/board.h"
#include "bgbot/moves.h"
#include "bgbot/neural_net.h"
#include <thread>
#include <algorithm>
#include <stdexcept>

namespace bgbot {

// Error of the move `strategy` picks in one scenario. `candidates` is reused
// scratch space.
static double scenario_error(const Strategy& strategy, const BenchmarkScenario& scenario,
                             std::vector<Board>& candidates) {
    possible_boards(scenario.start_board, scenario.die1, scenario.die2, candidates);
    const int idx = candidates.size() == 1
        ? 0 : strategy.best_move_index(candidates, scenario.start_board);

    // .bm files store results from the opponent's perspective.
    const Board chosen = flip(candidates[idx]);
    for (size_t i = 0; i < scenario.ranked_boards.size(); ++i) {
        if (chosen == scenario.ranked_boards[i]) {
            return i == 0 ? 0.0 : scenario.ranked_errors[i];
        }
    }
    // Move not in the ranked list: use the worst error as an estimate.
    return scenario.ranked_errors.size() > 1 ? scenario.ranked_errors.back() : 0.0;
}

// One chunk's result on its own cache line, so workers do not share one.
template <typename Result>
struct alignas(kCacheLineSize) PaddedResult {
    Result value;
};

// Splits items [0, n) evenly over up to `n_threads` threads (<= 0 = all
// cores), each getting at least `min_per_thread` items, and calls
// score(offset, count) for every chunk. Returns the results in chunk order.
template <typename Result, typename Score>
static std::vector<PaddedResult<Result>> score_in_chunks(
    int n, int n_threads, int min_per_thread, const Score& score) {
    if (n_threads <= 0) {
        n_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    }
    n_threads = std::min(n_threads, std::max(1, n / min_per_thread));
    std::vector<PaddedResult<Result>> results(n_threads);
    if (n_threads == 1) {
        results[0].value = score(0, n);
        return results;
    }
    const int base_chunk = n / n_threads;
    const int remainder = n % n_threads;
    multipy_parallel_for(n_threads, n_threads, [&](int t) {
        // Each result is computed on the worker's stack and stored once.
        results[t].value = score(t * base_chunk + std::min(t, remainder),
                                 base_chunk + (t < remainder ? 1 : 0));
    });
    return results;
}

BenchmarkResult score_benchmarks(const Strategy& strategy,
                                 const std::vector<BenchmarkScenario>& scenarios,
                                 int n_threads) {
    const int n = static_cast<int>(scenarios.size());
    if (n == 0) return {};

    // Heavy strategies (rollout / N-ply) benefit from parallelizing much
    // smaller scenario batches than cheap 1-ply evaluation does.
    const auto parts = score_in_chunks<BenchmarkResult>(
        n, n_threads, strategy.benchmark_min_chunk(), [&](int offset, int count) {
            BenchmarkResult part;
            std::vector<Board> candidates;
            candidates.reserve(32);
            for (int s = offset; s < offset + count; ++s) {
                part.total_error += scenario_error(strategy, scenarios[s], candidates);
                part.count++;
            }
            return part;
        });

    BenchmarkResult result;
    for (const auto& part : parts) result.merge(part.value);
    return result;
}

void score_benchmarks_per_scenario(const Strategy& strategy,
                                   const std::vector<BenchmarkScenario>& scenarios,
                                   double* errors_out,
                                   int n_threads) {
    const int n = static_cast<int>(scenarios.size());
    if (n == 0) return;

    struct NoResult {};
    score_in_chunks<NoResult>(
        n, n_threads, strategy.benchmark_min_chunk(), [&](int offset, int count) {
            std::vector<Board> candidates;
            candidates.reserve(32);
            for (int s = offset; s < offset + count; ++s) {
                errors_out[s] = scenario_error(strategy, scenarios[s], candidates);
            }
            return NoResult{};
        });
}

// --- Benchmark PR scoring ---

// Score a slice of PR decisions. Pure function — no shared state.
static PRResult score_pr_slice(const Strategy& strategy,
                               const Strategy* base_strategy,
                               const PRDecision* decisions,
                               int count,
                               const MoveFilter& filter) {
    PRResult result;
    std::vector<Board> all_moves;
    all_moves.reserve(32);

    for (int s = 0; s < count; ++s) {
        const auto& dec = decisions[s];

        // Skip single-candidate decisions
        if (dec.candidates.size() < 2) {
            result.n_skipped++;
            continue;
        }

        // Classify game plan from pre-roll board
        GamePlan gp = classify_game_plan(dec.board);
        int gp_idx = static_cast<int>(gp);

        // Generate all legal moves
        possible_boards(dec.board, dec.die1, dec.die2, all_moves);
        if (all_moves.empty()) {
            result.n_skipped++;
            continue;
        }

        Board best_move;

        if (base_strategy != nullptr) {
            if (filter.max_moves < 1) {
                throw std::invalid_argument(
                    "MoveFilter.max_moves must be >= 1, got " +
                    std::to_string(filter.max_moves));
            }
            // N-ply mode: pre-filter at 1-ply, then score survivors at full depth

            // Score all moves at 1-ply
            struct MoveEq { double eq; int idx; };
            std::vector<MoveEq> move_eqs(all_moves.size());
            for (size_t i = 0; i < all_moves.size(); ++i) {
                move_eqs[i].eq = base_strategy->evaluate(all_moves[i],
                    is_race(dec.board));
                move_eqs[i].idx = static_cast<int>(i);
            }

            // Sort descending by equity
            std::sort(move_eqs.begin(), move_eqs.end(),
                [](const MoveEq& a, const MoveEq& b) { return a.eq > b.eq; });

            // Apply TINY filter
            double best_1ply = move_eqs[0].eq;
            std::vector<int> survivor_indices;
            for (const auto& me : move_eqs) {
                if (static_cast<int>(survivor_indices.size()) >= filter.max_moves)
                    break;
                if (best_1ply - me.eq > filter.threshold)
                    break;
                survivor_indices.push_back(me.idx);
            }
            if (survivor_indices.empty()) {
                survivor_indices.push_back(move_eqs[0].idx);
            }

            // Full-depth eval on survivors
            double best_eq = -1e9;
            int best_idx = survivor_indices[0];
            for (int idx : survivor_indices) {
                double eq;
                auto probs = strategy.evaluate_probs(all_moves[idx], dec.board);
                eq = compute_equity(probs);
                if (eq > best_eq) {
                    best_eq = eq;
                    best_idx = idx;
                }
            }
            best_move = all_moves[best_idx];
        } else {
            // 1-ply mode: evaluate all moves directly
            int best_idx = strategy.best_move_index(all_moves, dec.board);
            best_move = all_moves[best_idx];
        }

        // Find best and worst rollout equity among candidates
        double best_rollout_eq = -1e9;
        double worst_rollout_eq = 1e9;
        for (size_t i = 0; i < dec.candidates.size(); ++i) {
            double eq = dec.rollout_equities[i];
            if (eq > best_rollout_eq) best_rollout_eq = eq;
            if (eq < worst_rollout_eq) worst_rollout_eq = eq;
        }

        // Find strategy's chosen move in the filtered candidate set
        double chosen_rollout_eq = worst_rollout_eq;
        bool found = false;
        for (size_t i = 0; i < dec.candidates.size(); ++i) {
            if (best_move == dec.candidates[i]) {
                chosen_rollout_eq = dec.rollout_equities[i];
                found = true;
                break;
            }
        }
        if (!found) {
            result.n_outside++;
        }

        double error = best_rollout_eq - chosen_rollout_eq;
        result.gp_total_error[gp_idx] += error;
        result.gp_n_decisions[gp_idx]++;
        if (error > 0) {
            result.gp_n_with_error[gp_idx]++;
        }
    }

    return result;
}

PRResult score_benchmark_pr(const Strategy& strategy,
                            const Strategy* base_strategy,
                            const std::vector<PRDecision>& decisions,
                            const MoveFilter& filter,
                            int n_threads) {
    if (filter.max_moves < 1) {
        throw std::invalid_argument(
            "MoveFilter.max_moves must be >= 1, got " +
            std::to_string(filter.max_moves));
    }
    const int n = static_cast<int>(decisions.size());
    if (n == 0) return {};

    const auto parts = score_in_chunks<PRResult>(
        n, n_threads, /*min_per_thread=*/64, [&](int offset, int count) {
            return score_pr_slice(strategy, base_strategy, decisions.data() + offset,
                                  count, filter);
        });

    PRResult result;
    for (const auto& part : parts) result.merge(part.value);
    return result;
}

} // namespace bgbot
