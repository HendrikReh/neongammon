// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bgbot/multipy.h"
#include "bgbot/bearoff.h"
#include "bgbot/board.h"
#include "bgbot/cube.h"       // for cubeful_equity_nply_multi (cubeful BMI)
#include "bgbot/moves.h"
#include "bgbot/encoding.h"
#include <algorithm>
#include <numeric>
#include <limits>
#include <functional>
#include <cmath>
#include <thread>
#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>

namespace bgbot {

namespace {

class MultiPlyThreadPool {
public:
    explicit MultiPlyThreadPool(int n_threads) {
        constexpr int kMinThreads = 1;
        n_threads_ = std::max(kMinThreads, n_threads);
        threads_.reserve(n_threads_);
        for (int i = 0; i < n_threads_; ++i) {
            threads_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~MultiPlyThreadPool() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    template<typename F>
    void parallel_for(int n_items, int n_threads, F&& fn) const {
        if (n_items <= 0) return;
        if (n_items == 1 || n_threads <= 1) {
            for (int i = 0; i < n_items; ++i) {
                fn(i);
            }
            return;
        }
        cooperative_for(n_items, n_threads, std::function<void(int)>(std::forward<F>(fn)));
    }

    // Dispatch up to n_workers concurrent executions of fn() — caller runs one,
    // idle pool threads may run the rest. Unstarted helpers bail out once the
    // caller finishes, so nested calls never deadlock even when all pool
    // workers are saturated. Drains all started workers before releasing
    // caller captures and rethrows the first captured exception.
    void parallel_run(int n_workers, const std::function<void()>& fn) const {
        struct RunJob {
            explicit RunJob(std::function<void()> task) : run(std::move(task)) {}
            std::function<void()> run;
            std::mutex mutex;
            std::condition_variable done;
            bool open = true;
            int active = 0;
            std::exception_ptr error;
        };

        auto job = std::make_shared<RunJob>(fn);
        auto helper = [job] {
            {
                std::lock_guard<std::mutex> lock(job->mutex);
                if (!job->open) return;
                ++job->active;
            }
            std::exception_ptr err;
            try {
                job->run();
            } catch (...) {
                err = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(job->mutex);
            if (err && !job->error) job->error = err;
            if (--job->active == 0) job->done.notify_one();
        };

        std::exception_ptr submission_error;
        try {
            const int helpers = std::min(n_workers - 1, n_threads_);
            for (int t = 0; t < helpers; ++t) enqueue(helper);
        } catch (...) {
            submission_error = std::current_exception();
        }

        std::exception_ptr caller_error;
        if (!submission_error) {
            try {
                job->run();
            } catch (...) {
                caller_error = std::current_exception();
            }
        }

        {
            std::unique_lock<std::mutex> lock(job->mutex);
            job->open = false;
            job->done.wait(lock, [&] { return job->active == 0; });
        }
        // All started helpers have exited job->run(), and late helpers will
        // see open == false without touching job->run(). Release caller
        // captures before the caller's stack frame unwinds.
        job->run = nullptr;

        if (submission_error) std::rethrow_exception(submission_error);
        if (caller_error) std::rethrow_exception(caller_error);
        if (job->error) std::rethrow_exception(job->error);
    }

    // A nested caller must never wait for an idle pool thread. It claims work
    // alongside the helpers and waits only for items another thread has taken.
    void cooperative_for(int n_items, int n_workers, std::function<void(int)> fn) const {
        if (n_items <= 0) return;
        if (n_items == 1 || n_workers <= 1) {
            for (int i = 0; i < n_items; ++i) fn(i);
            return;
        }
        struct Job {
            explicit Job(std::function<void(int)> task) : evaluate(std::move(task)) {}
            std::function<void(int)> evaluate;
            std::atomic<int> next{0};
            std::atomic<bool> failed{false};
            std::mutex mutex;
            std::condition_variable done;
            int completed = 0;
            std::exception_ptr error;
        };
        auto job = std::make_shared<Job>(std::move(fn));
        auto claim = [job, n_items] {
            int completed = 0;
            std::exception_ptr error;
            for (int i = job->next.fetch_add(1, std::memory_order_relaxed); i < n_items;
                 i = job->next.fetch_add(1, std::memory_order_relaxed)) {
                if (!job->failed.load(std::memory_order_relaxed)) {
                    try {
                        job->evaluate(i);
                    } catch (...) {
                        if (!error) error = std::current_exception();
                        job->failed.store(true, std::memory_order_relaxed);
                    }
                }
                ++completed;
            }
            if (!completed) return;
            std::lock_guard<std::mutex> lock(job->mutex);
            if (error && !job->error) job->error = error;
            job->completed += completed;
            if (job->completed == n_items) job->done.notify_one();
        };

        // If submission fails after a helper starts, we still have to drain
        // the job before releasing the evaluation's captured buffers.
        std::exception_ptr submission_error;
        try {
            const int helpers = std::min(std::min(n_workers, n_items) - 1, n_threads_);
            for (int t = 0; t < helpers; ++t) enqueue(claim);
        } catch (...) {
            submission_error = std::current_exception();
            job->failed.store(true, std::memory_order_relaxed);
        }
        claim();
        {
            std::unique_lock<std::mutex> lock(job->mutex);
            job->done.wait(lock, [&] { return job->completed == n_items; });
        }
        // Late helpers own only this drained job. Release the caller's
        // captures now, before its stack and roll-result storage go away.
        job->evaluate = nullptr;
        if (submission_error) std::rethrow_exception(submission_error);
        if (job->error) std::rethrow_exception(job->error);
    }

private:
    struct WorkItem {
        std::function<void()> fn;
    };

    void worker_loop() {
        while (true) {
            WorkItem item;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                queue_cv_.wait(lock, [this]() {
                    return stopping_ || !queue_.empty();
                });
                if (stopping_ && queue_.empty()) {
                    return;
                }
                item = std::move(queue_.front());
                queue_.pop_front();
            }
            try {
                item.fn();
            } catch (...) {
                // Every pool entry point catches inside its job wrapper; guard
                // worker_loop as defense-in-depth against std::terminate().
            }
        }
    }

    void enqueue(std::function<void()> fn) const {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            queue_.push_back(WorkItem{std::move(fn)});
        }
        queue_cv_.notify_one();
    }

    int n_threads_;
    mutable std::vector<std::thread> threads_;
    mutable std::mutex queue_mutex_;
    mutable std::condition_variable queue_cv_;
    mutable std::deque<WorkItem> queue_;
    bool stopping_ = false;
};

MultiPlyThreadPool& get_multipy_executor() {
    static MultiPlyThreadPool executor(
        std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    return executor;
}

} // namespace

// ======================== Public Thread Pool Access ========================

void multipy_parallel_for(int n_items, int n_threads,
                          const std::function<void(int)>& fn) {
    get_multipy_executor().parallel_for(n_items, n_threads, fn);
}

void multipy_parallel_run(int n_workers, const std::function<void()>& fn) {
    if (n_workers <= 1) {
        fn();
        return;
    }
    get_multipy_executor().parallel_run(n_workers, fn);
}

void multipy_cooperative_for(int n_items, int n_workers, std::function<void(int)> fn) {
    get_multipy_executor().cooperative_for(n_items, n_workers, std::move(fn));
}

// ======================== Shared Cache ========================

static thread_local SharedPosCache* tl_shared_cache = nullptr;

void MultiPlyStrategy::set_shared_cache(SharedPosCache* cache) {
    tl_shared_cache = cache;
}

SharedPosCache* MultiPlyStrategy::get_shared_cache() {
    return tl_shared_cache;
}

// ======================== Constructor ========================

MultiPlyStrategy::MultiPlyStrategy(std::shared_ptr<Strategy> base_strategy,
                                   int n_plies,
                                   MoveFilter filter,
                                   bool parallel_evaluate,
                                   int parallel_threads)
    : raw_base_(std::move(base_strategy))
    , base_(raw_base_)
    , n_plies_(std::max(1, n_plies))
    , move_filter_(filter)
    , parallel_evaluate_(parallel_evaluate)
    , parallel_threads_(parallel_threads)
{
    if (move_filter_.max_moves < 1) move_filter_.max_moves = 1;
    if (move_filter_.threshold < 0.0f) move_filter_.threshold = 0.0f;
    filter_chain_ = build_filter_chain(move_filter_, n_plies_);
}

// ======================== Bearoff DB ========================
//
// Setting the bearoff DB wraps raw_base_ in a BearoffStrategy so that any leaf
// evaluation through this strategy short-circuits to the exact DB lookup
// whenever the candidate position is in the bearoff range. Passing nullptr
// restores the unwrapped raw strategy, and swapping DBs re-wraps from
// raw_base_.

void MultiPlyStrategy::set_bearoff_db(const BearoffDB* db) {
    bearoff_db_ = db;
    if (!raw_base_ || !db) {
        base_ = raw_base_;
    } else if (raw_base_->bearoff_layer().db == db) {
        base_ = raw_base_;
    } else {
        base_ = std::make_shared<BearoffStrategy>(raw_base_, db);
    }
}

int MultiPlyStrategy::rollout_cubeless_move(
    const std::vector<Board>& candidates, const Board& pre_move_board) const
{
    // With a dead cube the tree picks by cubeless equity.
    CubeInfo cube;
    cube.max_cube_value = 1;
    int pick = 0;
    best_move_index_cubeful_multi(candidates, pre_move_board, &cube, 1, 0.0f, &pick);
    return pick;
}

void MultiPlyStrategy::clear_cache() const {
    // The cubeful evaluation engine's per-thread cache backs the delegated
    // cubeless N-ply paths — clear it so the documented "call clear_cache()
    // between strategy comparisons" idiom keeps working.
    // (Engine keys also carry a process-unique evaluator id, so this is
    // belt-and-braces for the calling thread; pool threads are protected
    // by the id alone.)
    clear_cubeful_eval_cache();
}

int MultiPlyStrategy::parallel_thread_count(int plies) const {
    if (!parallel_evaluate_) return 1;

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 1;

    int n_threads = parallel_threads_;
    if (n_threads <= 0) {
        n_threads = hw;
    } else if (n_threads < 1) {
        n_threads = 1;
    }
    // Never request more workers than the shared pool has threads: a
    // parallel_for caller blocks waiting for its queued chunks, so
    // oversubscribed nested dispatch (4-ply trees nest a second level of
    // blocking parallel_for) can otherwise fill the pool with waiting
    // chunks and deadlock.
    n_threads = std::min(n_threads, hw);

    if (plies > 1) {
        const int target_cores = 4 * std::max(1, plies - 1);
        n_threads = std::min(n_threads, target_cores);
    }

    return n_threads;
}

// ======================== Core: N-Ply Probability Evaluation ========================
//
// PERSPECTIVE SEMANTICS:
// The NN outputs mean: "probabilities assuming the player just moved to this position,
// and it's about to switch to the other player's turn (before their roll)."
//
// Therefore: evaluate(board) != invert(evaluate(flip(board)))
// These differ by one tempo — who gets to move next.
//
// In evaluate_probs_nply(board, pre_move_board, plies):
//   - `board` is a post-move position from the "current player's" perspective
//   - Returns probabilities for the current player (the one who just moved to `board`)
//   - When recurring after opponent moves, we call evaluate_probs_nply on the
//     opponent's post-move board (from opponent's perspective) and INVERT the result
//   - We do NOT flip the board back — that would change the semantic meaning
//
// GAME PLAN CLASSIFICATION:
//   - The cubeful evaluation engine's candidate kernel classifies each
//     candidate by its own board; `pre_move_board` drives the 1-ply base case
//     and root routing.

std::array<float, NUM_OUTPUTS> MultiPlyStrategy::evaluate_probs_nply(
    const Board& board, const Board& pre_move_board, int plies) const
{
    // Standalone N-ply evaluation: conservative (no deep prune), like
    // the standalone cubeful entry points. BMI rescoring below uses the
    // deep prune (its band-level shifts were validated on the checker
    // benchmark and the benchmark ER).
    int n_threads = (parallel_evaluate_ && plies == n_plies_ && plies >= 2)
        ? parallel_thread_count(plies) : 1;
    return cubeless_tree_probs(board, pre_move_board, plies, n_threads,
                               /*deep_prefilter=*/false);
}


// ======================== Public Interface ========================

double MultiPlyStrategy::evaluate(const Board& board, bool pre_move_is_race) const {
    if (n_plies_ == 1) {
        return base_->evaluate(board, pre_move_is_race);
    }
    // For the bool overload, we don't have a real pre-move board.
    // Use the post-move board itself as a reasonable proxy for game plan classification.
    auto probs = evaluate_probs_nply(board, board, n_plies_);
    return compute_equity(probs);
}

std::array<float, NUM_OUTPUTS> MultiPlyStrategy::evaluate_probs(
    const Board& board, bool pre_move_is_race) const
{
    if (n_plies_ == 1) {
        return base_->evaluate_probs(board, pre_move_is_race);
    }
    // Same proxy as evaluate(): use board itself when no pre-move board available.
    return evaluate_probs_nply(board, board, n_plies_);
}

std::array<float, NUM_OUTPUTS> MultiPlyStrategy::evaluate_probs(
    const Board& board, const Board& pre_move_board) const
{
    if (n_plies_ == 1) {
        return base_->evaluate_probs(board, pre_move_board);
    }
    return evaluate_probs_nply(board, pre_move_board, n_plies_);
}

// ======================== best_move_index with Filtering ========================

int MultiPlyStrategy::best_move_index_impl(
    const std::vector<Board>& candidates, const Board& pre_move_board) const
{
    const int n = static_cast<int>(candidates.size());
    if (n <= 1) return 0;

    // At 1-ply, just delegate to base strategy with proper pre-move board
    if (n_plies_ == 1) {
        return base_->best_move_index(candidates, pre_move_board);
    }

    // Iterative deepening: walk through filter_chain_ steps, progressively
    // narrowing candidates at increasing ply depths before the final evaluation.
    // Each step scores all current survivors at the step's ply level, then
    // filters to the top moves within threshold.

    // Start with all candidate indices
    std::vector<int> survivors(n);
    std::iota(survivors.begin(), survivors.end(), 0);

    std::vector<double> equities(n);

    for (const auto& step : filter_chain_) {
        if (static_cast<int>(survivors.size()) <= 1) break;

        // Score survivors at this step's ply level
        if (step.ply == 1) {
            // Batch 1-ply evaluation via virtual dispatch
            base_->batch_evaluate_candidates_equity(
                candidates, pre_move_board, equities.data());
        } else {
            // N-ply evaluation for each survivor
            for (int idx : survivors) {
                auto probs = cubeless_tree_probs(
                    candidates[idx], pre_move_board, step.ply, 1,
                    /*deep_prefilter=*/true);
                equities[idx] = compute_equity(probs);
            }
        }

        // Sort survivors by equity (descending)
        std::sort(survivors.begin(), survivors.end(),
                  [&](int a, int b) { return equities[a] > equities[b]; });

        // Filter: keep top max_moves within threshold of best
        double best_eq = equities[survivors[0]];
        int keep = 0;
        for (int idx : survivors) {
            if (keep >= step.max_moves) break;
            if (best_eq - equities[idx] > step.threshold) break;
            ++keep;
        }
        if (keep < 1) keep = 1;
        survivors.resize(keep);
    }

    // If only 1 survivor after filtering, return it
    if (survivors.size() == 1) return survivors[0];

    // Final evaluation: score all remaining survivors at full N-ply depth.
    double best_nply = -1e30;
    int best_idx = survivors[0];

    bool use_parallel = parallel_evaluate_ && n_plies_ > 2;
    if (use_parallel) {
        int n_threads = std::min<int>(parallel_thread_count(n_plies_),
                                      static_cast<int>(survivors.size()));
        if (n_threads > 1) {
            std::vector<double> survivor_eq(survivors.size(), -1e30);
            get_multipy_executor().parallel_for(
                static_cast<int>(survivors.size()), n_threads,
                [&](int local_i) {
                    int idx = survivors[local_i];
                    auto probs = cubeless_tree_probs(
                        candidates[idx], pre_move_board, n_plies_, 1,
                        /*deep_prefilter=*/true);
                    survivor_eq[local_i] = compute_equity(probs);
                });

            for (int i = 0; i < static_cast<int>(survivors.size()); ++i) {
                if (survivor_eq[i] > best_nply) {
                    best_nply = survivor_eq[i];
                    best_idx = survivors[i];
                }
            }

            return best_idx;
        }
    }

    for (int idx : survivors) {
        auto probs = cubeless_tree_probs(candidates[idx], pre_move_board,
                                         n_plies_, 1, /*deep_prefilter=*/true);
        double eq = compute_equity(probs);
        if (eq > best_nply) {
            best_nply = eq;
            best_idx = idx;
        }
    }

    return best_idx;
}

// ========================== Cube-aware best_move_index ==========================
//
// Picks the best candidate(s) by CUBEFUL equity at full N-ply depth, against
// one or more cube states. Strategy:
//   1. 1-ply cubeful filter per cube, UNIONED across cubes — each cube's
//      cubeful-1-ply favorites reach the N-ply rescore. (See below for the
//      correctness motivation; the old cubeless filter dropped match-defensive
//      moves before the cubeful tree could see them.)
//   2. Subsequent ply > 1 filter steps (4-ply+) also filter per-cube cubefully
//      via cubeful_equity_nply_multi so match-defensive moves survive.
//   3. Final N-ply cubeful evaluation per survivor via cubeful_equity_nply_multi
//      (one call per survivor; shares its NN tree across all cube states).
//      For each cube state, return the survivor with the highest cubeful equity.
//
// cube_x is used at the 1-ply filter (passed to cl2cf). At N-ply leaves,
// cubeful_equity_nply_multi computes its own per-leaf cube efficiency.

void MultiPlyStrategy::best_move_index_cubeful_multi(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    const CubeInfo* cubes,
    int n_cubes,
    float cube_x,
    int* out_indices) const
{
    const int n = static_cast<int>(candidates.size());
    if (n == 0) return;
    if (n_cubes <= 0) return;
    if (n == 1) {
        for (int c = 0; c < n_cubes; ++c) out_indices[c] = 0;
        return;
    }

    // 1-ply shortcut: delegate to base strategy's cubeful selection (it knows
    // how to batch evaluate + apply cl2cf per cube).
    if (n_plies_ == 1) {
        base_->best_move_index_cubeful_multi(candidates, pre_move_board,
                                              cubes, n_cubes, cube_x, out_indices);
        return;
    }

    // ----- 1-ply cubeful filter (per cube, unioned across cubes) -----
    //
    // Why per-cube: a pure cubeless 1-ply filter drops candidates whose
    // cubeless equity sits more than `threshold` below the cubeless-best —
    // but in extreme match scores (e.g. 1-away with cube=2) the CUBEFUL
    // winner can be a defensive move whose cubeless equity is well below
    // the cubeless-best. Same applies when ND and DT branches have different
    // cube ownership/value: their cubeful preferences can diverge. Without
    // per-cube filtering the cubeful N-ply rescore never sees the defensive
    // move and picks the same aggressive move under all cubes — a real
    // correctness bug at extreme match scores.
    //
    // We compute 1-ply probs once per candidate, then for each cube state
    // apply cl2cf and union the top max_moves within threshold into the
    // survivor set. Each cube's cubeful-1-ply best is guaranteed in the
    // set that reaches the N-ply rescore.
    //
    // First filter step from the chain (always ply=1 in the current default
    // chains). Use its max_moves and threshold for the per-cube cubeful filter.
    const MoveFilterStep& first_step = filter_chain_[0];
    std::vector<int> survivors = filter_candidates_cubeful_1ply(
        *base_, candidates, pre_move_board, cubes, n_cubes, cube_x,
        first_step.max_moves, first_step.threshold);

    if (survivors.size() == 1) {
        for (int c = 0; c < n_cubes; ++c) out_indices[c] = survivors[0];
        return;
    }

    // Pre-flip cube states once: owner toggles, away scores swap (match only),
    // cube_value/jacoby/beaver/etc. unchanged. Shared by intermediate cubeful
    // filter steps and the final N-ply cubeful evaluation.
    std::vector<CubeInfo> opp_cubes(n_cubes);
    for (int c = 0; c < n_cubes; ++c) {
        opp_cubes[c] = cubes[c];
        opp_cubes[c].owner = flip_owner(opp_cubes[c].owner);
        if (!opp_cubes[c].is_money()) {
            std::swap(opp_cubes[c].match.away1, opp_cubes[c].match.away2);
        }
    }

    // ----- Subsequent filter steps (per-cube cubeful union; fires at 4-ply+) -----
    //
    // Score each survivor across all cubes at step.ply via
    // cubeful_equity_nply_multi (opponent POV; lower is better for mover), then
    // union each cube's top `max_moves` within `threshold` so match-defensive
    // moves survive to the final N-ply evaluation.
    for (size_t step_idx = 1; step_idx < filter_chain_.size(); ++step_idx) {
        const int n_step_surv = static_cast<int>(survivors.size());
        if (n_step_surv <= 1) break;
        const auto& step = filter_chain_[step_idx];

        std::vector<std::vector<float>> step_cf(n_step_surv, std::vector<float>(n_cubes));
        auto eval_step = [&](int i) {
            Board opp_board = flip(candidates[survivors[i]]);
            cubeful_equity_nply_multi(
                opp_board, opp_cubes.data(), n_cubes,
                *base_, step.ply,
                step_cf[i].data(),
                MoveFilters::TINY, 1,
                move_prefilter_ ? move_prefilter_.get() : nullptr,
                /*fTop=*/false, nullptr, /*deep_prefilter=*/true, &pre_move_board);
        };

        if (parallel_evaluate_ && step.ply > 2) {
            int n_threads = std::min<int>(parallel_thread_count(step.ply), n_step_surv);
            if (n_threads > 1) {
                multipy_parallel_for(n_step_surv, n_threads, eval_step);
            } else {
                for (int i = 0; i < n_step_surv; ++i) eval_step(i);
            }
        } else {
            for (int i = 0; i < n_step_surv; ++i) eval_step(i);
        }

        std::vector<bool> in_next(n_step_surv, false);
        std::vector<int> next_survivors;
        next_survivors.reserve(std::min(n_step_surv, step.max_moves * n_cubes));
        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(n_step_surv);

        for (int c = 0; c < n_cubes; ++c) {
            ranked.clear();
            for (int i = 0; i < n_step_surv; ++i) {
                ranked.emplace_back(step_cf[i][c], i);
            }
            // Opponent POV: ascending order puts mover's best move first.
            std::sort(ranked.begin(), ranked.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          if (a.first != b.first) return a.first < b.first;
                          return a.second < b.second;
                      });
            const float best_opp_cf = ranked[0].first;
            int keep = 0;
            for (const auto& entry : ranked) {
                if (keep >= step.max_moves) break;
                if (entry.first - best_opp_cf > step.threshold) break;
                if (!in_next[entry.second]) {
                    in_next[entry.second] = true;
                    next_survivors.push_back(survivors[entry.second]);
                }
                ++keep;
            }
        }
        if (next_survivors.empty()) next_survivors.push_back(survivors[0]);
        survivors = std::move(next_survivors);
    }

    if (survivors.size() == 1) {
        for (int c = 0; c < n_cubes; ++c) out_indices[c] = survivors[0];
        return;
    }

    // ----- Final cubeful evaluation per survivor -----
    //
    // cubeful_equity_nply_multi(board, cubes, ...) expects `board` to be a
    // PRE-ROLL position from the perspective of the player about to roll, and
    // returns equity from that player's POV. For our candidates (mover's
    // post-move boards in mover's POV), the player about to roll is the
    // OPPONENT — so we must flip both the board and the cubes to the
    // opponent's perspective before the call. The returned equity is then in
    // the opponent's POV; argmin picks the worst-for-opp = best-for-mover.
    //
    // (Matches the convention in BgBotAnalyzer._cubeful_equity, which flips
    // the post-move board and negates the result.)
    const int n_surv = static_cast<int>(survivors.size());
    // cf_equities[i][c] = cubeful equity (in OPPONENT's POV) of survivor i under cube c
    std::vector<std::vector<float>> cf_equities(n_surv, std::vector<float>(n_cubes));

    auto eval_one = [&](int i) {
        Board opp_board = flip(candidates[survivors[i]]);
        // Serial inside (trial-level parallelism is across trials). The deep
        // pre-filter is appropriate here: cubeful BMI rescoring runs inside
        // rollout trials, where per-call shifts average out over many trials.
        cubeful_equity_nply_multi(
            opp_board, opp_cubes.data(), n_cubes,
            *base_, n_plies_,
            cf_equities[i].data(),
            MoveFilters::TINY, 1,
            move_prefilter_ ? move_prefilter_.get() : nullptr,
            /*fTop=*/false, nullptr, /*deep_prefilter=*/true, &pre_move_board);
    };

    bool use_parallel = parallel_evaluate_ && n_plies_ > 2;
    if (use_parallel) {
        int n_threads = std::min<int>(parallel_thread_count(n_plies_), n_surv);
        if (n_threads > 1) {
            multipy_parallel_for(n_surv, n_threads, eval_one);
        } else {
            for (int i = 0; i < n_surv; ++i) eval_one(i);
        }
    } else {
        for (int i = 0; i < n_surv; ++i) eval_one(i);
    }

    // For each cube state, pick the survivor with the LOWEST cubeful equity.
    //
    // cf_equities was computed by flipping the candidate to the opponent's
    // perspective (since the opp is the next on-roll after our mover's move),
    // so the values are in OPPONENT's POV. The MOVER wants to minimize the
    // opponent's resulting equity → argmin picks the best move for the mover.
    for (int c = 0; c < n_cubes; ++c) {
        float best_cf = std::numeric_limits<float>::infinity();
        int best_surv_i = 0;
        for (int i = 0; i < n_surv; ++i) {
            if (cf_equities[i][c] < best_cf) {
                best_cf = cf_equities[i][c];
                best_surv_i = i;
            }
        }

        // Tie-break, PAID ONLY WHEN A TIE EXISTS. This is the pick the trial
        // actually plays at decision_ply > 1, so a flat score would otherwise
        // send every tie to survivors[0] and undo the tie-break applied deeper
        // in the search.
        //
        // The probs are re-derived at 1-ply here rather than threaded out of
        // cubeful_equity_nply_multi: asking that call for probs makes every
        // survivor miss any cache entry stored without them (see the
        // out_probs note on CubefulEvalCache::get), which measured ~29% slower
        // on the checker benchmark. Ties are rare, so this pays nothing in the
        // common case.
        //
        // Ranked on the MOVER's own post-move probs and MAXIMISED -- unlike
        // cf_equities above, which is opponent-POV and hence argmin'd.
        int n_tied = 0;
        for (int i = 0; i < n_surv; ++i) {
            if (cf_equities[i][c] <= best_cf + MOVE_TIE_EPSILON) ++n_tied;
        }
        if (n_tied > 1) {
            float best_cl = -1e30f;
            for (int i = 0; i < n_surv; ++i) {
                if (cf_equities[i][c] > best_cf + MOVE_TIE_EPSILON) continue;
                const Board& cand = candidates[survivors[i]];
                std::array<float, NUM_OUTPUTS> p;
                GameResult gr = check_game_over(cand);
                if (gr != GameResult::NOT_OVER) {
                    p = terminal_probs(gr);
                } else {
                    p = base_->evaluate_probs(cand, pre_move_board);
                }
                clamp_probs_to_board(p, cand);
                const float cl = cubeless_equity(p);
                if (cl > best_cl) { best_cl = cl; best_surv_i = i; }
            }
        }
        out_indices[c] = survivors[best_surv_i];
    }
}

int MultiPlyStrategy::best_move_index_cubeful(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    const CubeInfo& ci,
    float cube_x) const
{
    int out = 0;
    best_move_index_cubeful_multi(candidates, pre_move_board, &ci, 1, cube_x, &out);
    return out;
}

int MultiPlyStrategy::best_move_index(const std::vector<Board>& candidates,
                                       bool pre_move_is_race) const {
    const int n = static_cast<int>(candidates.size());
    if (n <= 1) return 0;

    if (n_plies_ == 1) {
        return base_->best_move_index(candidates, pre_move_is_race);
    }

    // Bool overload fallback: use the same filter + rescore pattern as the
    // board overload, but with bool-context 1-ply scoring and post-move board
    // proxy for N-ply pre-move context.
    std::vector<double> equities(n);
    std::vector<double> ranked_equities(n);
    double best_1ply = -1e30;
    for (int i = 0; i < n; ++i) {
        equities[i] = base_->evaluate(candidates[i], pre_move_is_race);
        ranked_equities[i] = equities[i];
        if (ranked_equities[i] > best_1ply) best_1ply = ranked_equities[i];
    }

    std::vector<int> sorted_indices(n);
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
    std::sort(sorted_indices.begin(), sorted_indices.end(),
              [&](int a, int b) { return ranked_equities[a] > ranked_equities[b]; });

    std::vector<int> survivors;
    survivors.reserve(std::min(n, move_filter_.max_moves));
    for (int idx : sorted_indices) {
        if (static_cast<int>(survivors.size()) >= move_filter_.max_moves) break;
        if (best_1ply - ranked_equities[idx] > move_filter_.threshold) break;
        survivors.push_back(idx);
    }
    if (survivors.empty()) return sorted_indices[0];
    if (survivors.size() == 1) return survivors[0];

    double best_nply = -1e30;
    int best_idx = survivors[0];
    for (int idx : survivors) {
        auto probs = evaluate_probs_nply(candidates[idx], candidates[idx], n_plies_);
        double eq = compute_equity(probs);
        if (eq > best_nply) {
            best_nply = eq;
            best_idx = idx;
        }
    }
    return best_idx;
}

int MultiPlyStrategy::best_move_index(const std::vector<Board>& candidates,
                                       const Board& pre_move_board) const {
    return best_move_index_impl(candidates, pre_move_board);
}

} // namespace bgbot
