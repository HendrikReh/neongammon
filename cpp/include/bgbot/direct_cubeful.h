// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// DirectCubefulEngine (.dcfn v6 / v6.3 — Stage 13): Pure-neural direct cubeful
// backgammon engine with 78-way cubeful game & cube outcome analytics
// (CubefulOutcomes), 5-way read-only cubeless probability readout, and O(1)
// cross-roll post-move board deduplication + fused 21-roll leaf batching.
//
// Models scalar cubeful continuation equity V(board, psi(cube, score, rules))
// directly across all evaluation levels (1P-4P, 1T-3T, Rollout) with ZERO
// Janowski cl2cf formulas and ZERO BearoffDB lookup tables at runtime.
//
// The method bodies are in cpp/src/direct_cubeful*.cpp:
//   direct_cubeful.cpp          loading, and the entry points for 1-ply and N-ply
//   direct_cubeful_1ply.cpp     encoding, scoring and batches at 1-ply
//   direct_cubeful_2ply.cpp     the 2-ply search
//   direct_cubeful_nply.cpp     the 3-ply and deeper search and its shared cache
//   direct_cubeful_rolls.cpp    evaluating all 21 rolls, and recorded games
//   direct_cubeful_rollout.cpp  rollouts
#pragma once

#include "cubeful_outcomes.h"
#include "dcfn_v6_routed.h"
#include "direct_cubeful_rules.h"
#include "rollout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace bgbot {

namespace dcfn_detail {

struct SharedCacheSlot {
    std::atomic<uint64_t> seq{0};
    uint64_t key = 0;
    uint64_t gen = 0;
    Board board{};
    int16_t plies = 0;
    int16_t cci = 0;
    float vals[16]{};
};

} // namespace dcfn_detail

class DirectCubefulEngine {
public:
    DirectCubefulEngine() = default;
    explicit DirectCubefulEngine(const std::string& dcfn_path) { load(dcfn_path); }

    const char* simd_backend() const { return dcfn_v6::simd_backend_name(); }
    bool has_cubeless_head() const { return v6_.has_cubeless6; }
    const dcfn_v6::UnifiedDcfnV6& unified_v6() const { return v6_; }

    // Rollout progress for evaluate_cube_rollout / evaluate_checker_rollout.
    // Trials are counted against `total`; `progress(completed, total)` is called
    // from the trial worker threads about every 1% of the total, with a 0/total
    // tick when the total is known and a final total/total tick.
    struct RolloutHooks {
        std::function<void(int, int)> progress;
        std::atomic<int> done{0};
        std::atomic<int> total{0};
        std::atomic<int> next_report{0};
        std::mutex report_mutex;
        // Set by a caller that adds the whole total up front (checker play:
        // one rollout per candidate), so the cube rollouts it runs add none.
        bool fixed_total = false;

        void add_total(int n) { total.fetch_add(n, std::memory_order_relaxed); }
        void report_start() {
            if (progress) progress(0, total.load(std::memory_order_relaxed));
        }
        void trials_done(int k) {
            const int d = done.fetch_add(k, std::memory_order_relaxed) + k;
            if (!progress) return;
            const int t = total.load(std::memory_order_relaxed);
            if (d < t && d < next_report.load(std::memory_order_relaxed)) return;
            // Threads can reach the Python bridge out of completion order.
            std::lock_guard<std::mutex> guard(report_mutex);
            const int now = done.load(std::memory_order_relaxed);
            const int target = total.load(std::memory_order_relaxed);
            if (now < next_report.load(std::memory_order_relaxed)) return;
            next_report.store(now == target ? now + 1 :
                std::min(target, now + std::max(1, target / 100)), std::memory_order_relaxed);
            progress(now, target);
        }
    };

    // Cancellation of an in-progress rollout (thread-safe). Trial loops stop at
    // their next trial; the rollout then returns a meaningless value, so the
    // caller must check is_cancelled() and discard it (the Python bindings raise
    // RolloutCancelled). The flag stays set until reset_cancel().
    void cancel() const { cancel_flag_.store(true, std::memory_order_relaxed); }
    void reset_cancel() const { cancel_flag_.store(false, std::memory_order_relaxed); }
    bool is_cancelled() const { return cancel_flag_.load(std::memory_order_relaxed); }

    void load(const std::string& dcfn_path);

    void set_bifurcation_policy(int policy, float margin = 0.005f);
    int bifurcation_policy() const { return bif_policy_; }

    DirectCubeDecision evaluate_cube_1ply(
        const Board& roller_board, const CubeInfo& roller_ci, bool with_outcomes = true) const;

    [[nodiscard]] std::vector<DirectMoveEval> evaluate_checker_1ply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        bool with_outcomes = true) const;

    void clear_search_cache() const {
        cache_gen_.fetch_add(1, std::memory_order_relaxed);
    }

    DirectCubeDecision evaluate_cube_nply(
        const Board& roller_board, const CubeInfo& roller_ci, int n_plies,
        bool with_outcomes = true, int n_threads = 1, DirectRollDetails* details = nullptr) const;

    [[nodiscard]] std::vector<DirectMoveEval> evaluate_checker_nply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int n_plies, int filter_max_moves = 5, float filter_threshold = 0.08f,
        bool with_outcomes = true,
        const std::vector<Board>* force_boards = nullptr,
        int n_threads = 1) const;

    [[nodiscard]] std::vector<DirectMoveEval> analyze_checker_1ply(
        const Board& b, int d1, int d2, const CubeInfo& ci, bool outcomes,
        bool /*choice_only*/ = false) const;

    [[nodiscard]] std::vector<DirectMoveEval> analyze_checker_nply(
        const Board& b, int d1, int d2, const CubeInfo& ci, int ply, int limit,
        float threshold, bool outcomes, const std::vector<Board>* forced, int threads) const;

    DirectCubeDecision analyze_cube_nply(
        const Board& b, const CubeInfo& ci, int ply, bool outcomes,
        int threads, DirectRollDetails* details = nullptr) const;

    DirectCubeDecision analyze_cube_rollout(
        const Board& b, const CubeInfo& ci, int level, int trials, uint32_t seed,
        int threads, int depth = -1, int decision = -1, int late = -1, int threshold = -1,
        int leaf = -1, int cube = -1, int cube_late = -1, RolloutHooks* hooks = nullptr,
        double target_se = 0.0, int max_batches = 1) const;

    // =========================================================================
    // 1T, 2T, 3T & Full Rollouts (Direct Cubeful + VR + Monte-Carlo Outcomes!)
    // =========================================================================
    // With target_se > 0, runs batches of n_trials until both reported standard
    // errors (no double and double/take) are at most target_se, or max_batches
    // have run. Trials continue one numbered sequence, so k batches of a
    // multiple of 36 trials equal one rollout of k * n_trials.
    DirectCubeDecision evaluate_cube_rollout(
        const Board& roller_board,
        const CubeInfo& roller_ci,
        int level_code,
        int n_trials_override = 0,
        uint32_t seed = 42,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1,
        int cube_ply_override = -1,
        int cube_late_ply_override = -1,
        RolloutHooks* hooks = nullptr,
        double target_se = 0.0,
        int max_batches = 1) const;

    static int rollout_n_trials(int level_code, int n_trials_override);

    int rollout_trial_units(const Board& roller_board, const CubeInfo& roller_ci,
                            int level_code, int n_trials_override) const;

    [[nodiscard]] std::vector<DirectMoveEval> evaluate_checker_rollout(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int level_code, int n_trials_override = 0, uint32_t seed = 42,
        int filter_max_moves = 5, float filter_threshold = 0.08f,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1,
        int cube_ply_override = -1,
        int cube_late_ply_override = -1,
        const std::vector<Board>* force_boards = nullptr,
        RolloutHooks* hooks = nullptr,
        double target_se = 0.0,
        int max_batches = 1) const;

    RolloutStrategy::RecordedPaths record_paths(
        const Board& start, const CubeInfo& initial, int basis, int n, uint32_t seed,
        int threads, int checker, int late, int threshold, int cube, int cube_late,
        int leaf, RolloutHooks& hooks) const;

    // What a lazy 1-ply result keeps, so that outcomes can be read out later.
    struct V6LazyCubePack {
        uint8_t mode = 1;
        uint8_t has_cl = 0;
        uint8_t legal = 0;
        uint8_t pad0 = 0;
        float probs5[5]{};
        CubeInfo roller_ci{};
        float eq_nd = 0.0f;
        float eq_tk = 0.0f;
        float bev_cap = 0.0f;
        dcfn_v6::BoardSummaryV6 sum{};
    };

    struct V6LazyMoveHeader {
        uint8_t mode = 1;
        uint8_t has_cl = 0;
        uint8_t opp_ica = 0;
        uint8_t pad0 = 0;
        uint32_t nm = 0;
        CubeInfo opp_ci{};
    };

    struct V6LazyMoveItem {
        int32_t exact_award = 0;
        uint8_t is_game_over = 0;
        uint8_t pad[3]{};
        float probs5[5]{};
        dcfn_v6::BoardSummaryV6 sum{};
    };

    bool eval_cube_1ply_v6_lazy(const Board& roller_board,
                                const CubeInfo& roller_ci,
                                DirectCubeDecision& out_cd,
                                V6LazyCubePack& out_pack) const;

    void materialize_v6_cube_outcomes(const V6LazyCubePack& pack,
                                      CubefulOutcomes& out_nd,
                                      CubefulOutcomes& out_dt,
                                      CubefulOutcomes& out_opt) const;

    void eval_checker_1ply_v6_lazy(const Board& mover_board,
                                   int die1, int die2,
                                   const CubeInfo& mover_ci,
                                   std::vector<DirectMoveEval>& out_mvs,
                                   std::vector<V6LazyMoveItem>& out_lazy_sorted,
                                   V6LazyMoveHeader& out_hdr) const;

    CubefulOutcomes materialize_v6_move_outcome(const V6LazyMoveHeader& hdr,
                                                const V6LazyMoveItem& item) const;

    struct CubeRequest { Board b; CubeInfo ci; };
    struct CheckerRequest { Board b; int d1; int d2; CubeInfo ci; };

    // Every legal play of each turn, best first. All turns share one trunk pass.
    void eval_checker_1ply_chunk_v6(const CheckerRequest* reqs,
                                    size_t n_turns,
                                    bool with_outcomes,
                                    std::vector<DirectMoveEval>* outs) const;

    void eval_cube_1ply_chunk_v6(const CubeRequest* reqs,
                                 size_t n_pos,
                                 bool with_outcomes,
                                 DirectCubeDecision* outs) const;

private:
    static constexpr size_t SHARED_TT_SIZE = (1u << 18);
    static constexpr size_t SHARED_TT_MASK = SHARED_TT_SIZE - 1u;

    inline static std::atomic<uint64_t> next_id_{1};
    mutable std::atomic<uint64_t> cache_gen_{1};
    mutable std::atomic<bool> cancel_flag_{false};

    uint64_t engine_id_ = 0;
    int bif_policy_ = 1;
    float bif_margin_ = 0.005f;

    std::shared_ptr<const dcfn_v6::UnifiedDcfnV6> weights_;  // Keeps the shared_weights() entry alive.
    dcfn_v6::UnifiedDcfnV6 v6_{};                            // Shares the arrays of *weights_.
    mutable std::vector<dcfn_detail::SharedCacheSlot> shared_tt_;
    mutable std::once_flag tt_once_;

    void ensure_search_cache() const;

    uint64_t search_cache_key(
        const Board& b, const CubeInfo* aci, int cci, int plies, bool is_root_fixed,
        bool specialist_root = false) const;

    bool probe_shared_tt(
        uint64_t key, uint64_t gen, const Board& b, int plies, int cci, float* out_vals) const;

    void store_shared_tt(
        uint64_t key, uint64_t gen, const Board& b, int plies, int cci, const float* vals) const;

    struct V45ChildSubtree;

    // The board before a move, encoded once so that each play from it only
    // costs the difference.
    struct MoveBaseV6;

    const dcfn_v6::SharedStemFp16& move_stem_v6(bool race, int stem_id) const {
        return (race ? v6_.race_stems : v6_.cont_stems)[static_cast<size_t>(stem_id)];
    }

    void init_move_base_v6(const Board& mover_board, MoveBaseV6& base) const;

    // Route one play and compute its first layer, as a delta from `base` where
    // both use the same stem.
    void encode_move_v6(const MoveBaseV6& base, const Board& post_b, const Board& opp_b,
                        dcfn_v6::BoardSummaryV6& sum, float* h0, int pinned_regime20 = -1) const;

    struct V45NodeState;

    void init_v45_node(
        V45NodeState& st,
        const Board& board,
        const CubeInfo* aci_in,
        int cci,
        int plies,
        bool is_root_fixed,
        bool want_outcomes,
        bool want_cl, bool specialist_root) const;

    // Disjoint-range parallelizable 1-ply delta encoder + fused BLIS forward pass over st.live_uids[u0..u1)!
    void eval_v45_live_chunk(V45NodeState& st, int u0, int u1) const;

    // Slot sl's 1-ply value (mover's equity) for candidate uid of a v6 node, read
    // from the summary every live candidate keeps; cached in slot_uid_eq.
    float v6_slot_value_1ply(V45NodeState& st, int sl, int32_t uid) const;

    void pick_and_outcomes_v45_node(
        V45NodeState& st,
        CubefulOutcomes* out_outcomes,
        std::array<float, 5>* out_cl, DirectRollDetails* details = nullptr) const;

    void collect_v45_child_subtrees(
        V45NodeState& st,
        std::vector<V45ChildSubtree>& tasks) const;

    // Rank with the checker network, then resolve the next player's cube
    // options explicitly. Classic backgames (25..28) reuse the same network.
    // Containment and snake (29..32) have dedicated absolute-value heads.
    // Keep the checker values for massive backgames (33/34) where replacing
    // them increased PR. These indices are specific to the v6.3 model.
    bool use_cube_horizon_v6(int spec) const;

    bool prepare_cube_horizon_v6(const Board& post, dcfn_v6::BoardSummaryV6& sum) const;

    void finish_v45_node(
        V45NodeState& st,
        const V45ChildSubtree* tasks,
        float* out_vals, DirectRollDetails* details = nullptr) const;

    // Dedicated 2-ply evaluator for DCFN v6. Route each child separately.
    //   - Global LPT shard scheduling via `multipy_parallel_run` across all roots (`for b in 0..bpr: for m in 0..n_roots`)
    //     so heavy doubles start immediately on all P-cores and light non-doubles balance the tail.
    //   - 2048-slot 64-byte (1 cache line) lock-free cross-thread seqlock endpoint memo table deduplicating
    //     the ~42% cross-roll identical post-move boards across all 16 threads with zero memset overhead.
    void eval_cube_2ply_multi_roots_v6(
        const Board* root_boards,
        int n_roots,
        const CubeInfo& roller_ci,
        bool with_outcomes,
        int n_threads,
        DirectCubeDecision* out_cds, DirectRollDetails* details = nullptr) const;

    // Parallel multi-root N-ply evaluator (used by both evaluate_cube_nply (n_roots=1) and evaluate_checker_nply (n_roots=2..5))!
    // Uses persistent MultiPlyThreadPool at top level ONLY (strictly 1 level of parallelism -> 0 nested pool deadlocks!).
    void evaluate_cube_nply_multi_roots(
        const Board* root_boards,
        int n_roots,
        const CubeInfo& roller_ci,
        int n_plies,
        bool with_outcomes,
        int n_threads,
        DirectCubeDecision* out_cds, DirectRollDetails* details = nullptr,
        bool specialist_root = false) const;

    // Pure scalar-cubeful expectiminimax recursion (zero probabilities, lock-free shared TT!)
    void eval_nply_recursive(
        const Board& board,
        const CubeInfo* aci_in,
        int cci,
        int plies,
        bool is_root_fixed,
        float* out_vals,
        int depth_idx, bool specialist_root = false) const;

    void eval_leaf_slots(
        const Board& post_b,
        const Board& opp_b,
        const CubeInfo* exp_aci,
        int exp_cci,
        float* out_cf) const;

    bool pick_best_move_rollout(
        const Board& mover_board,
        int die1, int die2,
        const CubeInfo& mover_ci,
        int n_plies,
        Board& out_best_post) const;

    // Zero-redundancy N-ply move picker when top-2 1P candidates and their equity gap are already known from VR!
    Board pick_best_move_from_top2(
        const Board& top0_pb, const Board& top1_pb, float gap01, const CubeInfo& mover_ci, int n_plies,
        float* scores = nullptr) const;

    // A recording captures the selected 1P probabilities for the 21-roll
    // control variate and the alternatives for just the actual roll.
    struct RecordedFan;

    // Multi-context DCFN v6 21-roll evaluator: computes the ~240 unique post-board summaries ONCE and reads out
    // up to 4 contexts (e.g. fused ND + DT VR, or fused ND + DT 2P leaf truncation!) + optional top-2 move handoff!
    template <bool Recording = false>
    void eval_v6_21rolls_multi_ctx(
        const Board& roller_b,
        const CubeInfo* cis,
        int n_ctx,
        int sel_ctx,
        float out_roll_eq21[][21],
        float* out_mean_eq,
        Board* out_top0_pb21 = nullptr,
        Board* out_top1_pb21 = nullptr,
        float* out_gap01_21 = nullptr,
        uint8_t* out_has_mv21 = nullptr, RecordedFan* fan = nullptr) const;

    struct Cube2PVrReuse;

    // Multi-branch shared-summary / shared-tree cube decision & leaf truncation evaluator for DCFN v6 rollouts!
    void eval_multi_branch_cube_v6(
        const Board& cur_b,
        const CubeInfo* cis,
        const bool* active,
        int n_b,
        int ply,
        bool is_leaf,
        DirectCubeDecision* out_cd,
        dcfn_v6::BoardSummaryV6* out_sum = nullptr,
        const bool* alive_for_vr = nullptr,
        Cube2PVrReuse* out_vr2p = nullptr, bool* escalated = nullptr) const;

    // Build a single simulator step from the same 21-roll search used by
    // the fused rollout. The first roll is stratified, so its luck is for
    // display only. Subsequent luck is always based on the 1P control.
    void record_play(const Board& board, const CubeInfo& ci, int basis, bool sp,
                     int step, int ply, int actual, RolloutStrategy::RecordedStep& row,
                     RolloutStrategy::RecordedTrial* trial) const;

    // Totals of a rollout that can be continued: each call to
    // rollout_cube_fused_v6 with the same walk adds trials to these totals.
    struct RolloutWalk;

    // Unified Fused ND+DT Shared-Board DCFN v6 Rollout Engine (`1T`, `2T`, `3T`, and `Rollout(1296, 3P)`!):
    //   1. Fuses ND and DT into ONE shared-board trial walk (2.0x faster + CRN variance reduction on DT-ND!).
    //   2. Parallel Step-0 + Move1Cache[21] prefill (exact Step-1 1P move cache matching Stage 12!).
    //   3. Zero-redundancy VR -> Top-2 move handoff at Step >= 2 (eliminates redundant 1P calls in 2P/3P play!).
    //   4. Tight -0.025 cube escalation + shared-tree multi-branch 2P/3P cube & leaf truncation!
    //   5. Exact 2-roll stratified dice + persistent MultiPlyThreadPool dynamic work-stealing!
    // Runs n_trials trials after those already in `walk` and returns the
    // decision over all of them.
    DirectCubeDecision rollout_cube_fused_v6(
        const Board& start_board,
        const CubeInfo& roller_ci,
        int n_trials,
        int trunc_depth,
        int dec_ply,
        int late_ply,
        int late_thresh,
        int leaf_ply,
        int cube_ply,
        int cube_late_ply,
        uint32_t seed,
        int n_inner_threads,
        RolloutHooks* hooks,
        RolloutWalk* walk,
        double* fixed_trials = nullptr) const;

    // =========================================================================
    // DCFN v6: L2-Resident 22-Specialist Routed FP16 (F16C) Context-Factored Engine
    // =========================================================================
    // Secondary readouts must never evict contexts held by the fused roll evaluator.
    template <bool Secondary = false>
    dcfn_v6::CompiledCtxV6& get_compiled_ctx_v6(const CubeInfo& ci, bool ica) const;

    // A gammonless leaf shares the board trunk with the original evaluator.
    // Keep ordinary unlimited evaluation where the scoring rules coincide.
    float gammonless_value(const dcfn_v6::BoardSummaryV6& sum,
                           dcfn_v6::CompiledCtxV6& ctx, const CubeInfo& ci,
                           CubefulOutcomes* outcomes) const;

    // The value before the cube decision of a player whose double is free (see
    // loss_ends_match). The network reads one value that includes the decision,
    // and undervalues a free double by 0.07 to 0.10. Compare no double, take and
    // pass instead, on the same board trunk.
    float free_double_value(const dcfn_v6::BoardSummaryV6& sum, const CubeInfo& ci,
                            CubefulOutcomes* outcomes) const;

    // A player with a free double can also play the game out without it, and the
    // opponent can't use the cube. The position is worth at least that. The
    // network misses this when the player is too good to double: it values the
    // position near a pass, whatever the gammons are worth.
    float at_least_play_on(float value, const dcfn_v6::BoardSummaryV6& sum, const CubeInfo& ci) const {
        // Far from a pass, playing on is not the better choice. Skip the readout.
        if (ci.is_money() || std::abs(value) < 0.8f) return value;
        return play_on_value(value, sum, ci);
    }
    float play_on_value(float value, const dcfn_v6::BoardSummaryV6& sum, const CubeInfo& ci) const;

    float eval_summary_v6(const dcfn_v6::BoardSummaryV6& sum,
                          dcfn_v6::CompiledCtxV6& ctx, const CubeInfo& ci,
                          CubefulOutcomes* outcomes) const {
        if (ci.singles_only()) return gammonless_value(sum, ctx, ci, outcomes);
        if (ctx.cached_ica && loss_ends_match(ci) && can_double(ci)) return free_double_value(sum, ci, outcomes);
        return at_least_play_on(v6_.eval_summary_for_ctx(sum, ctx, ci, outcomes), sum, ci);
    }

    // Equity for the side to roll, limited to what the position can still score.
    float roller_equity_v6(const dcfn_v6::BoardSummaryV6& sum, dcfn_v6::CompiledCtxV6& ctx,
                           const CubeInfo& ci, CubefulOutcomes* outcomes = nullptr) const {
        return dcfn_detail::bounded_equity(sum.limits, eval_summary_v6(sum, ctx, ci, outcomes), ci);
    }

    void run_v6_grouped_trunks(const float* __restrict h0_stride_maxS,
                               int cnt,
                               const int32_t* __restrict uids,
                               dcfn_v6::BoardSummaryV6* __restrict summaries,
                               bool need_cl6 = true) const;

    // `branch_eq`, when given, receives the equity of each cube branch.
    DirectCubeDecision eval_cube_from_summary_v6(const dcfn_v6::BoardSummaryV6& sum,
                                                 const CubeInfo& roller_ci,
                                                 bool with_outcomes,
                                                 float* branch_eq = nullptr) const;

    DirectCubeDecision eval_cube_1ply_v6(const Board& roller_board,
                                         const CubeInfo& roller_ci,
                                         bool with_outcomes) const;

    // Summaries (without the trunk) and first layers of n plays. From three
    // plays on, deltas from the board before the move are cheaper.
    void encode_candidates_v6(const Board& mover_board, const std::vector<Board>& cands,
                              const int* idx, int n, dcfn_v6::BoardSummaryV6* sums, float* h0) const;

    // Score a play whose result is already certain.
    void score_exact_move_v6(const dcfn_detail::ExactAward& exact, const CubeInfo& mover_ci,
                             const CubeInfo& opp_ci, bool with_outcomes, bool want_cl, DirectMoveEval& mv) const;

    // Score a play from its finished summary.
    void score_move_v6(const dcfn_v6::BoardSummaryV6& sum, dcfn_v6::CompiledCtxV6& ctx, const CubeInfo& mover_ci,
                       const CubeInfo& opp_ci, bool with_outcomes, bool want_cl, DirectMoveEval& mv) const;

    std::vector<DirectMoveEval> eval_checker_1ply_v6(const Board& mover_board,
                                                     int die1, int die2,
                                                     const CubeInfo& mover_ci,
                                                     bool with_outcomes) const;
};

} // namespace bgbot
