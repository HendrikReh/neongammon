// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once

#include "strategy.h"
#include "encoding.h"
#include "board.h"
#include <vector>
#include <string>
#include <cstdint>
#include <memory>
#include <array>
#include <atomic>
#include <mutex>

namespace bgbot {

constexpr int NN_OUTPUTS = NUM_OUTPUTS;     // 5: P(win), P(gw), P(bw), P(gl), P(bl)

class NeuralNetwork {
public:
    // Construct with random weights drawn from normal(0, eps).
    explicit NeuralNetwork(int n_hidden = 120,
                           int n_inputs = TESAURO_INPUTS,
                           float eps = 0.1f,
                           uint32_t seed = 42);

    // ----- Inference (const, thread-safe) -----

    // Forward pass: inputs -> 5 sigmoid outputs.
    // `inputs` must point to at least n_inputs_ floats.
    std::array<float, NN_OUTPUTS> forward(const float* inputs) const;

    // Batch forward pass: evaluate multiple input vectors at once.
    // Each input is n_inputs_ floats, stored contiguously (stride = n_inputs_).
    void forward_batch(const float* inputs_array,
                       std::array<float, NN_OUTPUTS>* outputs_array,
                       int count) const;

    // Incremental (delta) evaluation: saves pre-sigmoid hidden sums and input
    // vector for the first candidate, then for subsequent candidates only applies
    // the input delta. This is much faster when most inputs don't change between
    // candidates (typical in backgammon: a move changes ~4-8 of 196/244 inputs).
    //
    // forward_save_base: full forward pass, but also saves pre-sigmoid hidden sums
    // and input vector into caller-provided buffers.
    //   saved_base: must be at least n_hidden_ floats (pre-sigmoid hidden sums)
    //   saved_inputs: must be at least n_inputs_ floats (input vector copy)
    std::array<float, NN_OUTPUTS> forward_save_base(
        const float* inputs, float* saved_base, float* saved_inputs) const;

    // Prepare the same delta-evaluation state without evaluating its output.
    void save_hidden_base(const float* inputs, float* saved_base, float* saved_inputs) const;

    // forward_from_base: incremental forward using saved base. Computes delta
    // between new inputs and saved_inputs, applies delta to saved_base (copied
    // internally), applies sigmoid, then output layer.
    //   inputs: new input vector (n_inputs_ floats)
    //   saved_base: pre-sigmoid hidden sums from forward_save_base
    //   saved_inputs: input vector from forward_save_base
    // Both saved_base and saved_inputs are NOT modified.
    std::array<float, NN_OUTPUTS> forward_from_base(
        const float* inputs, const float* saved_base, const float* saved_inputs) const;

    // Evaluate a sibling using the dense base board's saved state. Both boards
    // must route to this network, using either Tesauro or extended contact inputs.
    std::array<float, NN_OUTPUTS> forward_board_from_base(
        const Board& board, const Board& base, const float* saved_hidden, const float* saved_inputs) const;

    // Evaluate `count` input vectors stored contiguously (stride n_inputs_),
    // writing outputs[0..count). The batched candidate kernels call this.
    //
    // Portable builds run the delta evaluation those kernels always used —
    // forward_save_base() on row 0, forward_from_base() on the rest — so the
    // results are bit-identical to calling those two directly. Builds with
    // BGBOT_USE_ACCELERATE (Apple arm64) instead run each layer as one dense
    // matrix multiply through Accelerate, which executes on the CPU's matrix
    // unit (SME on M4, AMX on earlier Apple chips) — 1.09 -> 0.59 us per
    // position for a 14-candidate group on an M4 Pro. That path's hidden
    // sigmoid is the exact Cephes one the x86 AVX2 kernels use (not the NEON
    // lookup table), so values differ from the delta path by up to ~1e-4 in
    // probability.
    void forward_group(const float* inputs, int count,
                       std::array<float, NN_OUTPUTS>* outputs) const;

    // Ensure transposed hidden weights are up-to-date for forward().
    // Rebuilt lazily after td_update() invalidates them.
    // Thread-safe: multiple threads may call this concurrently during benchmark
    // scoring; the mutex ensures only one thread rebuilds.
    void ensure_transposed_weights() const {
        if (!transposed_weights_valid_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(transposed_weights_mutex_);
            if (!transposed_weights_valid_.load(std::memory_order_relaxed)) {  // double-check after acquiring lock
                build_transposed_weights();
                transposed_weights_valid_.store(true, std::memory_order_release);
            }
        }
    }

    // Mark transposed weights as stale (call after modifying hidden_weights_).
    void invalidate_transposed_weights() {
        transposed_weights_valid_.store(false, std::memory_order_release);
    }

    // Compute equity from 5 output probabilities.
    // Delegates to the free function compute_equity() in strategy.h.
    static double compute_equity(const std::array<float, NN_OUTPUTS>& outputs) {
        return bgbot::compute_equity(outputs);
    }

    // ----- Training (mutating, NOT thread-safe) -----

    // Forward pass that caches all intermediate values for td_update().
    // `inputs` must point to at least n_inputs_ floats.
    std::array<float, NN_OUTPUTS> forward_with_gradients(const float* inputs);

    // Apply TD weight update using cached gradients from forward_with_gradients().
    void td_update(const std::array<float, NN_OUTPUTS>& targets, float alpha);

    // ----- Persistence -----

    // The versioned header records the encoder as well as the topology.
    // Legacy output is the default for compatibility with older trainers.
    bool save_weights(const std::string& filepath, bool versioned = false) const;

    // Both formats must match the dimensions of this network.
    bool load_weights(const std::string& filepath);

    int n_hidden() const { return n_hidden_; }
    int n_inputs() const { return n_inputs_; }

    // Direct weight access (for weight transfer between networks)
    const std::vector<float>& hidden_weights() const { return hidden_weights_; }
    const std::vector<float>& output_weights() const { return output_weights_; }
    std::vector<float>& hidden_weights() { return hidden_weights_; }
    std::vector<float>& output_weights() { return output_weights_; }

private:
    std::array<float, NN_OUTPUTS> forward_with_deltas(
        const float* saved_base, const int* delta_indices, const float* delta_vals, int n_deltas) const;
    int n_hidden_;
    int n_inputs_;

    // Weight matrices stored as flat vectors (row-major).
    // hidden_weights_: shape [n_hidden, n_inputs_+1]  (last column = bias)
    // output_weights_: shape [NN_OUTPUTS, n_hidden+1]  (last column = bias)
    std::vector<float> hidden_weights_;
    std::vector<float> output_weights_;

    // Transposed hidden weights for fast column access in forward_from_base.
    // hidden_weights_T_: shape [n_inputs_, n_hidden]  (no bias column)
    // Column i of hidden_weights_ (stride n_inputs_+1) becomes row i of this.
    // Built lazily on first forward_from_base call, or after load_weights.
    mutable std::vector<float> hidden_weights_T_;
    // Cached hidden bias vector (contiguous copy for fast memcpy initialization)
    mutable std::vector<float> hidden_biases_;
    mutable std::atomic<bool> transposed_weights_valid_{false};
    mutable std::mutex transposed_weights_mutex_;
    void build_transposed_weights() const;

    // ----- Cached state for training (set by forward_with_gradients) -----
    std::vector<float> cached_inputs_;            // size n_inputs_
    std::vector<float> cached_hiddens_;           // size n_hidden+1 (last = 1.0 bias)
    std::array<float, NN_OUTPUTS> cached_outputs_;
    std::array<float, NN_OUTPUTS> cached_prods_;  // outputs * (1 - outputs)
    std::vector<float> cached_hprods_;            // size n_hidden: hiddens * (1-hiddens)

    // Index helpers for flat weight arrays
    float& hw(int h, int i)       { return hidden_weights_[h * (n_inputs_ + 1) + i]; }
    float  hw(int h, int i) const { return hidden_weights_[h * (n_inputs_ + 1) + i]; }
    float& ow(int o, int h)       { return output_weights_[o * (n_hidden_ + 1) + h]; }
    float  ow(int o, int h) const { return output_weights_[o * (n_hidden_ + 1) + h]; }
};

// Encode boards[idx[j]] for j < n with the encoding `nn` takes (Tesauro inputs
// when `purerace`, extended contact inputs otherwise) and evaluate them all in
// one nn.forward_group() call. outputs[j] receives the probs of boards[idx[j]].
void evaluate_board_group(const NeuralNetwork& nn, bool purerace,
                          const std::vector<Board>& boards, const int* idx, int n,
                          std::array<float, NN_OUTPUTS>* outputs);


// Strategy subclass that uses a NeuralNetwork for position evaluation.
class NNStrategy : public Strategy {
public:
    using Strategy::best_move_index;  // inherit Board overload

    // Construct from a shared NeuralNetwork.
    explicit NNStrategy(std::shared_ptr<NeuralNetwork> nn);

    // Construct by loading weights from a file.
    explicit NNStrategy(const std::string& weights_path, int n_hidden = 120,
                        int n_inputs = TESAURO_INPUTS);

    // Evaluate a post-move board. Returns equity.
    double evaluate(const Board& board, bool pre_move_is_race) const override;

    // Returns the 5 raw NN output probabilities.
    std::array<float, NN_OUTPUTS> evaluate_probs(
        const Board& board, bool pre_move_is_race) const override;

    // Batched best_move_index
    int best_move_index(const std::vector<Board>& candidates,
                        bool pre_move_is_race) const override;

    NeuralNetwork& network() { return *nn_; }
    const NeuralNetwork& network() const { return *nn_; }
    std::shared_ptr<NeuralNetwork> network_ptr() { return nn_; }

private:
    std::shared_ptr<NeuralNetwork> nn_;
};


// ---------------------------------------------------------------------------
// Backgame / containment / snake / massive classifiers and RoutedStrategy
// ---------------------------------------------------------------------------

// Backgame category, named after the anchor pairs of the reference positions
// ("21 backgame" = anchors on the opponent's 1- and 2-points):
//   DEEP          21, 31, 32  — both anchors on the 1/2/3 points
//   MIDDLE        41, 42, 51, 52 — one anchor on the 1/2 point, one higher
//   DOUBLE_ANCHOR 43, 53, 54  — exactly two anchors, none deeper than the 3-pt
// With more than two anchors: DEEP when at least two of them are on the
// 1/2/3 points, MIDDLE otherwise (never DOUBLE_ANCHOR).
enum class BackgameCategory : int {
    NONE = -1,
    DEEP = 0,
    MIDDLE = 1,
    DOUBLE_ANCHOR = 2,
};

// Category of the position's backgame, from EITHER side, or NONE: plan pair
// (anchoring, racing), backgame side behind on pips, >= 2 anchors in the
// opponent's home board (the 6-point counts as an anchor for detection AND
// category purposes), then classifies the backgame side's anchor depths per
// the table above. The result is the same whichever perspective the board is in.
BackgameCategory backgame_category(const Board& board);

// A snake: the holder has a run of >= SNAKE_PRIME_MIN_POINTS consecutive
// points, each held with >= 2 checkers, entirely on the opponent's half of
// the board (indices 13-24 in the holder's frame); the opponent has >= 1
// straggler behind the prime (on the bar, or on a point below the prime's
// lowest point -- not only in the holder's home board) and >= SNAKE_MIN_HOME
// checkers already in its own home board. Either side may be the holder.
// Reference implementation: scripts/snake_rule.py (the benchmark family
// filter in scripts/backgame_benchmark.py is the same rule).
constexpr int SNAKE_PRIME_MIN_POINTS = 4;
constexpr int SNAKE_MIN_HOME = 10;
bool snake_category(const Board& board);

// A containment game: the escaper E has borne off a bunch of checkers and
// has one to three checkers that got hit and must run the whole board home;
// the container keeps hitting them with whatever it has left back — anchors,
// blots, a prime — playing to save the gammon or occasionally to win.
// Nothing about the container's structure is required; the position is a
// containment game because of E's state. Evaluated for either side:
//   E_off >= CONTAINMENT_E_OFF_MIN, and 1..CONTAINMENT_STRAGGLERS_MAX
//   stragglers, where a straggler is an E checker on the bar or outside E's
//   home board that still has a C checker ahead of it (one that is already
//   past every C checker is running free and does not count).
// Reference implementation and the same constants: scripts/containment_rule.py.
constexpr int CONTAINMENT_E_OFF_MIN = 3;
constexpr int CONTAINMENT_STRAGGLERS_MAX = 3;
bool containment_category(const Board& board);

// A massive back game (either side the holder): >= MASSIVE_MIN_ANCHORS
// anchors in the opponent's home board, and either >= MASSIVE_ALT_ANCHORS
// anchors or >= MASSIVE_BACK_MIN checkers back (opponent's home board plus
// the bar), with the holder behind on pips; excludes containment games and
// snakes, which are their own regions. Reference implementation: the
// "massive backgame" family filter in scripts/backgame_benchmark.py.
constexpr int MASSIVE_MIN_ANCHORS = 2;
constexpr int MASSIVE_ALT_ANCHORS = 3;
constexpr int MASSIVE_BACK_MIN = 7;
bool massive_category(const Board& board);

// Phase of a back-game-family position, independent of the plan-pair gate.
// The holder B is the side with >= 2 anchors in the opponent's home board and
// behind on pips (no single-anchor fallback — see the .cpp); R is the other side, and
//   stragglers = R checkers on the bar + R checkers in B's home board.
//   EARLY_CONTAINMENT  stragglers >= 1 and R has <= 2 checkers off
//   LATE_CONTAINMENT   stragglers >= 1 and R has >= 3 off
//   BEAR_IN            no stragglers and R has >= 10 checkers home or >= 1 off
//   WAITING            everything else; NONE when no side qualifies as holder.
enum class BackgamePhase : int {
    NONE = -1,
    WAITING = 0,
    BEAR_IN = 1,
    EARLY_CONTAINMENT = 2,
    LATE_CONTAINMENT = 3,
};
BackgamePhase backgame_phase(const Board& board);

// Network 0 always uses the pure-race encoder; contact slots use the
// extended-contact encoder. A negative specialist slot disables that route.
struct RoutingManifest {
    std::array<int, 16> contact_pairs{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::array<int, 3> backgame_categories{-1, -1, -1};
    int snake = -1;
    int containment = -1;
    int massive = -1;
    int early_containment = -1;
    std::vector<int> root_pins;
};

// Canonical 24-NN Stage 11R2 (`stage11r`) routing manifest.
inline RoutingManifest stage11r_routing() {
    RoutingManifest routing;
    routing.backgame_categories = {17, 18, 19};
    routing.early_containment = 20;
    routing.containment = 21;
    routing.snake = 22;
    routing.massive = 23;
    routing.root_pins = {22};
    return routing;
}

class RoutedStrategy : public Strategy {
public:
    RoutedStrategy(const std::vector<std::string>& weight_paths,
                   const std::vector<int>& hidden_sizes,
                   RoutingManifest routing);

    // Construct from pre-built networks (used by TD training).
    RoutedStrategy(std::vector<std::shared_ptr<NeuralNetwork>> nns,
                   RoutingManifest routing = {});

    double evaluate(const Board& board, bool pre_move_is_race) const override;

    std::array<float, NN_OUTPUTS> evaluate_probs(
        const Board& board, bool pre_move_is_race) const override;
    std::array<float, NN_OUTPUTS> evaluate_probs(
        const Board& board, const Board& pre_move_board) const override;

    int best_move_index(const std::vector<Board>& candidates,
                        bool pre_move_is_race) const override;
    int best_move_index(const std::vector<Board>& candidates,
                        const Board& pre_move_board) const override;

    int evaluate_candidates_equity(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities) const override;

    int batch_evaluate_candidates_equity(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities) const override;

    int batch_evaluate_candidates_equity_probs(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities,
        std::array<float, NUM_OUTPUTS>* probs_out) const override;

    int batch_evaluate_candidates_best_prob(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities,
        std::array<float, NUM_OUTPUTS>* best_probs_out) const override;

    std::shared_ptr<NeuralNetwork> nn(int idx) const { return nns_[idx]; }

    // Public accessor for the per-board NN selection (used by the cubeful
    // evaluation engine's batched candidate kernel to group candidates by NN).
    int nn_index_for(const Board& board) const { return select_nn_idx(board); }

    bool cube_candidate_probs(
        const std::vector<Board>& candidates, const int* indices, int count,
        const CubeSearchNode& node, std::array<float, NUM_OUTPUTS>* out,
        int pinned) const override;

    // Raw-NN probs for a board given an NN index.
    std::array<float, NN_OUTPUTS> probs_with_nn(const Board& board, int nn_idx) const;

    // Root routing. A search tree rooted at a position one of these nets
    // owns is evaluated by that net throughout — every candidate, reply and
    // leaf, races excepted — instead of each node picking its own net.
    // An empty list disables root routing.
    int root_pin_for(const Board& root) const override;
    std::array<float, NUM_OUTPUTS> evaluate_pinned_probs(
        const Board& board, bool race, int pinned) const override;
    RolloutVRNetwork rollout_vr_network(const Board& board) const override;
    void set_root_pinned(std::vector<int> nn_indices) override {
        const int n = static_cast<int>(nns_.size());
        for (int slot : nn_indices) {
            if (slot <= 0 || slot >= n) {
                throw std::invalid_argument(
                    "Root pin slot must refer to an existing non-race network slot");
            }
        }
        routing_.root_pins = std::move(nn_indices);
    }
    const std::vector<int>& root_pinned() const override { return routing_.root_pins; }

private:
    int score_candidate_batch(
        const std::vector<Board>& candidates, const Board& pre_move_board,
        double* equities, std::array<float, NUM_OUTPUTS>* per_move_probs,
        std::array<float, NUM_OUTPUTS>* best_probs) const;

    std::vector<std::shared_ptr<NeuralNetwork>> nns_;
    RoutingManifest routing_;
    bool categorized_backgame_ = false;

    int select_nn_idx(const Board& board) const;

    double evaluate_with_nn(const Board& board, int nn_idx) const;
    bool is_purerace_nn(int nn_idx) const { return nn_idx == 0; }
};

// True when compiled with Apple Accelerate batched BLAS NN evaluation.
bool accelerate_enabled() noexcept;

} // namespace bgbot
