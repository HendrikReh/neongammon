// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once

#include "neural_net.h"
#include "benchmark.h"
#include <vector>
#include <string>
#include <cstdint>

namespace bgbot {

// One row in the training progress log
struct TrainingHistoryEntry {
    int game_number;
    double contact_score;     // benchmark ER in millipips
    double elapsed_seconds;
};

// Results returned by TD trainers
struct TDTrainResult {
    int games_played       = 0;
    double total_seconds   = 0.0;
    std::vector<TrainingHistoryEntry> history;
};

// One (position, target-equity) row of a back-game equity benchmark. The
// target is the cubeless post-move equity from the perspective of the player
// whose checkers are positive (as stored in the *-backgame-*-rollout files).
struct EquityBenchmarkEntry {
    Board board;
    float target_equity;
};

// Configuration for td_train_backgame_truncated(): one 244-input backgame
// category NN (Stage 11) trained by TRUNCATED TD self-play. Games start from
// the provided backgame reference positions (cycled) and are played with
// 1-ply decisions by the training NN, but a game's TD chain ends the moment a
// post-move position leaves every backgame category (backgame_category() ==
// NONE): the final update targets a frozen reference model's ref_plies-ply
// cubeless post-move evaluation of that position, standing in for the game
// outcome exactly as the terminal 0/1 targets do in ordinary TD. A game that
// genuinely ends while still in a backgame (the opponent bears off through
// the anchors) uses the real outcome as usual.
struct BackgameTDTrainConfig {
    int n_games             = 5000;
    float alpha             = 0.1f;
    int n_hidden            = 400;
    float weight_init_eps   = 0.1f;
    uint32_t seed           = 42;
    int benchmark_interval  = 10000;
    std::string model_name  = "td_s11_bg";
    std::string models_dir  = "models";
    std::string resume_from = "";

    // Start positions, positive player to act; game i starts from [i % size].
    // With randomize_first_mover, a coin decides which side acts first (the
    // board is flipped when the other side does).
    std::vector<Board> start_boards;
    bool randomize_first_mover = true;

    // Safety valve: a path this long is force-truncated with the reference
    // target rather than looping (a real game ends far sooner).
    int max_half_moves = 2000;

    // Move selection by the frozen 1-ply reference for the first N games:
    // policy-evaluation warm-up (the net learns the value of the REFERENCE's
    // play before its own greedy choices take over). 0 = the net moves from
    // game 0.
    int ref_move_games = 0;

    // Keep playing this many half-moves BEYOND the first out-of-region
    // position (TD updates continuing, the net still making the moves) before
    // truncating with the reference eval of wherever the path then stands.
    // Counted as consecutive out-of-region post-move positions, so a path
    // that re-enters a backgame category resumes normal play. 0 = truncate at
    // the first exit (the original behaviour). Pushes the terminal grade
    // deeper into territory the reference judges well, and makes the boundary
    // zone itself a set of TRAINED inputs.
    int boundary_extra_plies = 0;

    // Also train the EXIT position itself toward the reference eval (an extra
    // supervised update at each truncation, in the exit position's own frame).
    // Without this, exit positions are only ever READ (by the reference, to
    // supply the predecessor's target) and never appear as training inputs —
    // so the net's own valuation of boundary positions stays at its random
    // initialisation, which the move selection nevertheless consults whenever
    // an exit move is a candidate. Diagnostic/experimental; default off.
    bool anchor_boundary = false;

    // Frozen reference model for truncation targets.
    std::vector<std::string> ref_weight_paths;
    std::vector<int> ref_hidden_sizes;
    RoutingManifest ref_routing;
    int ref_plies    = 3;
    bool ref_parallel = true;   // parallelize the reference eval's interior
    int ref_threads  = 0;       // 0 = auto

    // Equity benchmark (board + target equity rows).
    const std::vector<EquityBenchmarkEntry>* benchmark = nullptr;
};

// Truncated TD(0) self-play for one Stage 11 backgame category NN. Saves
// {model_name}.weights, .weights.best (best benchmark ER) and .history.csv.
TDTrainResult td_train_backgame_truncated(const BackgameTDTrainConfig& config);

// Configuration for 17-network game plan pair TD training.
// Supports NN sharing: canonical_map[i] specifies which NN index to use for
// pair index i. Default is identity (each pair has its own NN). To share NNs,
// set multiple indices to the same canonical value (e.g., canonical_map[11] =
// canonical_map[15] = 12 to share (prim_prim) and (anch_prim) with (prim_anch)).
struct GamePlanPairTDTrainConfig {
    int n_games             = 5000;
    float alpha             = 0.1f;
    std::array<int, NUM_PAIR_NNS> hidden_sizes = {};  // [0]=purerace, [1-16]=contact pairs
    float weight_init_eps   = 0.1f;
    uint32_t seed           = 42;
    int benchmark_interval  = 1000;
    std::string model_name  = "td_s7";
    std::string models_dir  = "models";
    std::array<std::string, NUM_PAIR_NNS> resume_paths = {};
    std::array<const std::vector<BenchmarkScenario>*, NUM_PAIR_NNS> benchmarks = {};

    // Canonical index mapping: canonical_map[i] = physical NN to use for pair i.
    // Default: identity (each pair has its own NN). Shared pairs point to the
    // same canonical index.
    std::array<int, NUM_PAIR_NNS> canonical_map = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
};

// Run TD(0) self-play training with 17 game plan pair networks.
TDTrainResult td_train_gameplan_pair(const GamePlanPairTDTrainConfig& config);

} // namespace bgbot
