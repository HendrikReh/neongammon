# Multi-Ply Evaluation

Technical specification for the N-ply evaluation algorithms used for doubling cube
decisions and checker play analysis in backgammon. This document describes the
mathematics, data structures, recursion, optimizations, and implementation details
at a level sufficient for a complete reimplementation.

## Table of Contents

1. [Goal](#1-goal)
2. [Background: Cubeless vs Cubeful Equity](#2-background-cubeless-vs-cubeful-equity)
3. [1-Ply Cubeful Evaluation (Janowski Interpolation)](#3-1-ply-cubeful-evaluation-janowski-interpolation)
4. [N-Ply Cubeful Evaluation (Evaluate-All-and-Decide)](#4-n-ply-cubeful-evaluation-evaluate-all-and-decide)
5. [Cube Decision Extraction](#5-cube-decision-extraction)
6. [Move Selection Within the Cubeful Recursion](#6-move-selection-within-the-cubeful-recursion)
7. [N-Ply Checker Play Evaluation](#7-n-ply-checker-play-evaluation)
8. [Best Move Selection (Iterative Deepening)](#8-best-move-selection-iterative-deepening)
9. [Hybrid Evaluator Mode](#9-hybrid-evaluator-mode)
10. [Caching](#10-caching)
11. [Parallelization](#11-parallelization)
12. [Match Play](#12-match-play)
13. [Special Rules: Jacoby and Beaver](#13-special-rules-jacoby-and-beaver)
14. [2-Ply Detail Extraction](#14-2-ply-detail-extraction)
15. [Constants and Presets](#15-constants-and-presets)

---

## 1. Goal

Given a pre-roll board position and the current cube state, determine the optimal
cube action: should the player double, and if doubled, should the opponent take or
pass? At N-ply depth, the algorithm produces three key equity values:

- **E_ND** (No Double): expected equity if the player does not double
- **E_DT** (Double/Take): expected equity if the player doubles and the opponent takes
- **E_DP** (Double/Pass): expected equity if the player doubles and the opponent passes

The optimal decision follows from comparing these three values. Deeper ply levels
produce more accurate estimates by searching the game tree further.

## 2. Background: Cubeless vs Cubeful Equity

### Neural Network Outputs

The engine uses neural networks that output 5 cubeless probabilities from the
perspective of the player who just moved (post-move, pre-opponent-roll):

| Output | Meaning |
|--------|---------|
| P(win) | Probability of winning (includes gammons and backgammons) |
| P(gw) | Probability of winning a gammon (includes backgammons) |
| P(bw) | Probability of winning a backgammon |
| P(gl) | Probability of losing a gammon (includes backgammons) |
| P(bl) | Probability of losing a backgammon |

### Position-Based Probability Clamping

The neural network is approximate, so it can emit small non-zero probabilities
for outcomes that the position itself rules out. Every cubeless probability
produced inside the multi-ply evaluator (NN leaf, bearoff DB lookup, averaged
recursion result, the 21-roll opponent best-prob batch on the 2-ply fast path)
is run through `clamp_probs_to_board(probs, board)` before being returned or
consumed by Janowski. The clamp enforces:

| Invariant | When it fires | Effect |
|-----------|---------------|--------|
| Player has at least 1 checker borne off | `player_borne_off(board) > 0` | `P(gl) = P(bl) = 0` |
| Opponent has at least 1 checker borne off | `opponent_borne_off(board) > 0` | `P(gw) = P(bw) = 0` |
| Contact broken AND player has nothing on points 19-24 or bar (25) | `is_race(board)` AND `sum(c for c in board[19:26] if c > 0) == 0` | `P(bl) = 0` |
| Contact broken AND opponent has nothing on points 1-6 or bar (0) | `is_race(board)` AND `sum(-c for c in board[1:7] if c < 0) + board[0] == 0` | `P(bw) = 0` |

The contact-broken precondition for invariants 3 and 4 ensures the "no checker
in the danger zone" status is stable: under contact a checker can be hit and
sent to the bar (re-entering in the opponent's home), so the property could be
re-violated; once contact breaks, no re-entry is possible.

The clamp is applied at every prob-production point in `evaluate_probs_nply_impl`
(both leaf paths and the final averaged result) and inside the cubeful recursion
at every NN leaf. Janowski input is therefore always clamp-consistent — a
position with a borne-off checker has gammon-loss equity components that are
exactly zero, not "approximately zero."

### Cubeless Equity

Cubeless equity assumes no further cube action is possible:

```
E_cubeless = 2*P(win) - 1 + P(gw) - P(gl) + P(bw) - P(bl)
```

This is normalized to a cube value of 1. Range: [-3, +3] (backgammon loss to
backgammon win).

### Pre-Roll vs Post-Move Probabilities

The NN evaluates a post-move board (the position after a move, before the opponent
rolls). To get pre-roll probabilities for the player about to roll:

1. Flip the board to the opponent's perspective
2. Evaluate the NN (returns post-move probs from the mover's perspective)
3. Invert probabilities: swap win/loss components

```
invert_probs(p) = [1-p[0], p[3], p[4], p[1], p[2]]
```

The difference between `evaluate(board)` and `invert(evaluate(flip(board)))` is one
tempo — being on roll is an advantage.

### Average Win/Loss Values (W and L)

W and L represent the average value of wins and losses respectively, accounting for
gammons and backgammons:

```
W = 1 + (P(gw) + P(bw)) / P(win)        if P(win) > 0, else 1
L = 1 + (P(gl) + P(bl)) / (1 - P(win))   if P(lose) > 0, else 1
```

W ranges from 1 (no gammons) to 3 (all backgammons). L similarly.

## 3. 1-Ply Cubeful Evaluation (Janowski Interpolation)

The 1-ply cubeful evaluation converts cubeless probabilities to cubeful equity using
Janowski's interpolation method. This is the leaf evaluation used at the bottom of the
N-ply search tree.

### Cube Efficiency (x)

The Janowski parameter `x` (cube efficiency) controls how much of the live-cube
premium is realized:

- **Contact/crashed positions (base C++ default):** `x = 0.68`
- **Race positions:** `x = 0.55 + 0.00125 * avg_pips`, clamped to `[0.6, 0.7]`

Where `avg_pips = (player_pips + opponent_pips) / 2`. Using the average (rather than
just the roller's pips) makes the evaluation perspective-independent, eliminating a
systematic bias at odd ply levels.

### Money Contact Cube Life by Depth

`BgBotAnalyzer` and `neongammon.batch` override the contact cube efficiency for
**money analysis at 1-ply and 2-ply** (because 1-ply and 2-ply trees terminate in a
1-ply Janowski leaf before the player's next cube node, where `0.68` under-values
No Double for the side with initiative):

- `MONEY_CONTACT_CUBE_LIFE = {1: 0.7375, 2: 0.7625}` (values at 120 average pips,
  defined by `AnalyzerSession::money_contact_life` and exposed by `python/neongammon/strategies.py`)
- `MONEY_CONTACT_CUBE_LIFE_PIP_SLOPE = {1: 0.00175, 2: 0.00125}`:
  `x = value + slope * (avg_pips - 120)`, clamped to `[0.5, 1.0]`
- Races keep their pip-based formula; match play, 3-ply+, and rollouts keep `0.68`.
- **Where it applies:** `cube_action` (1-ply, N-ply), checker play (1-ply Janowski and
  N-ply cube-aware tree), 1-ply `post_move_analytics`, and `batch_checker_play` at
  matching depths. `batch_evaluate`, `batch_cube_action`, and
  `batch_post_move_evaluate` apply the **1-ply** value at every depth
  (`ROOT_JANOWSKI_CUBE_LIFE_PLY` in `batch.py`) because they run Janowski once at the
  root on N-ply cubeless probabilities rather than building a cube tree.
- **Mechanism:** `CubeInfo.contact_x` (`-1` = default `cube_efficiency()`) and
  `CubeInfo.contact_x_pip_slope` (default `0`), resolved in `resolve_cube_x()` /
  `contact_cube_x()` in `cpp/src/cube.cpp` (bound as `bgbot_cpp.contact_cube_x`). Both
  are included in the cubeful cache key. C++ callers that omit them keep `0.68`.
  In multi-cube leaf evaluation (`leaf_from_post_probs` in `cpp/src/cube_eval.cpp`),
  `default_x` is computed directly from `cube_efficiency(pre_roll_probs, race, leaf_pp, leaf_op)`
  rather than from slot 0's `CubeInfo`, so a `contact_x` or `cube_x_override` on slot 0
  never leaks into subsequent slots in `cubeful_equity_nply_multi`.
- **Tests & tuning history:** `tests/test_contact_cube_life.py` (`tests/test_2ply_details.py`
  pins the table empty to compare interior nodes with standalone shallower calls). Tuning
  and XG validation tables live in [docs/model-history.md](model-history.md#money-contact-cube-life-tuning).

### Money Game: Janowski Formula

```
E_cubeful = E_dead * (1 - x) + E_live * x
```

Where:
- `E_dead` = cubeless equity (full gammon values)
- `E_live` = live-cube equity (piecewise linear function of P(win))
- `x` = cube efficiency

### Live-Cube Equity (Money Game)

The live-cube equity is a piecewise linear function defined by take point (TP) and
cash point (CP):

```
TP = (L - 0.5) / (W + L + 0.5)
CP = (L + 1.0) / (W + L + 0.5)
```

**Cube centered:**
```
p < TP:   E_live = -L + (-1 + L) * p / TP           [too weak to take]
TP ≤ p < CP:  E_live = -1 + 2 * (p - TP) / (CP - TP)  [doubling window]
p ≥ CP:   E_live = +1 + (W - 1) * (p - CP) / (1 - CP) [too good to double]
```

Under Jacoby rule (cube centered), the extreme segments are clamped:
- p < TP: E_live = -1.0 (pass, lose 1 point)
- p ≥ CP: E_live = +1.0 (double/pass, win 1 point)

The middle segment is unchanged because once the cube is turned, gammons count.

**Player owns cube:**
```
p < CP:   E_live = -L + (1 + L) * p / CP
p ≥ CP:   E_live = +1 + (W - 1) * (p - CP) / (1 - CP)
```

**Opponent owns cube:**
```
p < TP:   E_live = -L + (-1 + L) * p / TP
p ≥ TP:   E_live = -1 + (W + 1) * (p - TP) / (1 - TP)
```

### 1-Ply Cube Decision (Money Game)

Given pre-roll cubeless probabilities and cube state:

```
E_DP = +1.0  (opponent passes, player wins 1 cube unit)

E_ND = cl2cf_money(probs, current_owner, x, jacoby_active)

E_DT = 2 * cl2cf_money(probs, OPPONENT, x, false)
```

The DT equity is computed as if the opponent holds the doubled cube. The factor of 2
normalizes back to the original cube value (since `cl2cf_money` returns equity per cube
unit, and the doubled cube is worth 2x).

Decision:
- **Should double:** `min(E_DT, E_DP) > E_ND`
- **Should take:** `E_DT ≤ E_DP`
- **Optimal equity:** `should_double ? min(E_DT, E_DP) : E_ND`

## 4. N-Ply Cubeful Evaluation (Evaluate-All-and-Decide)

### Overview

The N-ply algorithm carries an array of cube states through the entire recursive
search tree. At each level, states are expanded into No-Double and Double/Take
branches, evaluated recursively, then collapsed by making optimal cube decisions
using the full recursive values. This approach (matching GNUbg's
`EvaluatePositionCubeful4`) means cube decisions emerge from actual tree values rather
than from heuristic predictions.

### Cube Count Index (cci)

The algorithm tracks `cci` cube states simultaneously. Two operations expand and
collapse this array:

1. **make_cube_pos** (expand: cci → 2·cci)
2. **get_ecf3** (collapse: 2·cci → cci)

At the top level of a cube decision, cci=2 (one ND state, one DT state). At each
recursion level, states double: cci → 2·cci → 4·cci → etc. The implementation
supports up to MAX_CCI=64 states (sufficient for 6+ ply depth).

### make_cube_pos (State Expansion)

For each input cube state `i`, produces two output states:

```
output[2i]     = ND branch: same cube state (no double)
output[2i + 1] = DT branch: cube_value doubled, opponent owns
```

Parameters:
- **fTop**: If true, skip DT branch creation (the top level already provides separate
  ND and DT states).
- **fInvert**: If true, flip all output states to the opponent's perspective (swap
  PLAYER ↔ OPPONENT ownership, swap match away scores). Used when preparing states
  for recursion into the opponent's half-move.

A DT branch is marked unavailable (sentinel `cube_value = -1`) when the player cannot
legally double (cube not owned, Crawford rule, max cube value reached, etc.).

### get_ecf3 (State Collapse)

For each ND/DT pair, makes the optimal cube decision using full recursive equities:

```
for each pair i:
    if DT branch available:
        rND = expanded_equities[2i]

        if money game:
            rDT = 2 * expanded_equities[2i + 1]   // normalize doubled cube to cube=1
        else (match):
            rDT = expanded_equities[2i + 1]        // MWC space, no scaling

        if can_beaver_after_double(cube):
            beaver_take_eq = beaver_cube_is_dead(cube)
                             ? 4 * cubeless_equity(pre_roll_probs)
                             : 2 * rDT
            beaver_eq = max(-2.0, beaver_take_eq)
            if beaver_eq < rDT:
                rDT = beaver_eq                    // Optimal beaver (with -2.0 drop floor)

        if money:
            rDP = 1.0
        else:
            rDP = dp_mwc(away1, away2, cube_value, is_crawford)

        if rDT >= rND and rDP >= rND:
            result[i] = min(rDT, rDP)    // Double; opponent picks best response
        else:
            result[i] = rND              // Don't double
    else:
        result[i] = expanded_equities[2i]   // No cube available
```

### Core Recursion

The main recursive function evaluates a pre-roll position for all cci cube
states simultaneously. It also accumulates the position's **cubeless
probabilities** through the same traversal, so a single tree walk serves both
the cubeful equities and the cubeless probs (callers that want probs pass a
probs-out buffer — `cubeful_probs_nply`, `cubeful_probs_and_equity_nply`, and
the rollout's truncation evaluation use this).

**Inputs:**
- `board`: pre-roll position from the roller's perspective
- `aciCubePos[]`: array of cci cube states (all from roller's perspective)
- `cci`: count of cube states
- `strategy`: neural network evaluation strategy (1-ply base)
- `plies`: remaining search depth
- `fTop`: true at the top level (suppresses DT expansion in make_cube_pos)

**Outputs:** `arCubeful[]`: array of cci equity values (money) or MWC values
(match); optionally the node's cubeless pre-roll probs.

**Algorithm:**

```
function cubeful_recursive(board, cubeStates, cci, plies, fTop):

    // 1. Cache lookup (per-thread; key includes a fingerprint of the cube
    //    states, so entries stay valid across calls — see Caching below).
    //    Internal nodes only (plies >= 2).
    if cached(board, plies, cci, fTop, fingerprint(cubeStates)):
        return cached values (+ cached cubeless probs)

    // 2. Terminal check
    if game_over(board):
        for each cube state:
            compute terminal equity/MWC
        return

    // 3. LEAF NODE (plies ≤ 1): NN evaluation + Janowski
    if plies ≤ 1:
        probs = invert(strategy.evaluate(flip(board)))    // pre-roll probs
        clamp_probs_to_board(probs, board)                // position invariants
        x = cube_efficiency(board)

        expanded[] = make_cube_pos(cubeStates, cci, fTop, fInvert=false)

        for each expanded state (2·cci total):
            if money:
                expanded_equity[i] = cl2cf_money(probs, state.owner, x, jacoby_active)
            else:
                expanded_equity[i] = cl2cf_match(probs, state, x)

        return get_ecf3(expanded_equities, cci, expanded_states), probs

    // 4. INTERNAL NODE (plies > 1): iterate over 21 dice rolls
    expanded[] = make_cube_pos(cubeStates, cci, fTop, fInvert=true)
    expanded_cci = 2 * cci

    for each of 21 dice rolls (d1, d2, weight):
        candidates = legal_moves(board, d1, d2)   // hash-dedup move generation

        if no legal moves:
            // Standing pat: flip board, recurse
            recurse(flip(board), expanded[], expanded_cci, plies-1)
        else:
            optional cheap pre-filter (PubEval)            // see section 6
            probs[c] = batched 1-ply NN eval of all candidates   // see section 6
            best = argmax_c cl2cf(probs[c], cubeStates[0], x_c)  // cubeful pick

            if plies == 2:
                // Leaf reuse: the leaf evaluation of the picked move is
                // invert(NN(candidates[best])) — already computed by the
                // pick batch. Apply Janowski + get_ecf3 directly; no leaf
                // NN call, no recursive call.
                leaf values from probs[best]
            else:
                recurse(flip(candidates[best]), expanded[], expanded_cci, plies-1)

        accumulate weight * (per-state values, cubeless probs)

    // 5. Average and flip perspective
    for i in 0..expanded_cci:
        if money:
            accum[i] = -accum[i] / 36       // negate for opponent→player
        else:
            accum[i] = 1 - accum[i] / 36    // MWC complement
    probs = invert(probs_accum / 36)

    // 6. Un-invert cube states back to current player's perspective
    for each expanded state:
        flip_cube_perspective(state)

    // 7. Collapse via optimal cube decisions; store in cache
    return get_ecf3(accum, cci, expanded_states), probs
```

**Top-level parallelism:** when the caller passes `n_threads > 1` and
`n_plies >= 2` (standalone analytics calls), the 21 rolls at the top tree
levels are distributed across the shared thread pool (children stay parallel
only while `plies - 1 > 2` and `n_threads > 21`; Linux builds keep 2-ply races
serial via `root_roll_threads`, whereas macOS Apple Silicon benefits from
parallelism on both races and contact). For `4 <= n_threads <= 21`, workers
claim rolls dynamically from an atomic counter starting with the 6 expensive
doubles rolls; nested 4-ply checker calls use `multipy_cooperative_for`
(see [section 11](#11-parallelization)). Each roll writes into its own slot and
accumulation runs in fixed roll order, so results are independent of thread
count. Rollout-internal calls run serial — trial dispatch already saturates
the cores.

### Perspective Semantics

This is the most subtle aspect of the algorithm. At each recursion level:

1. **Board perspective**: The board is always from the roller's perspective. After
   the roller picks their best move, the result is flipped to the opponent's
   perspective before recursing.

2. **Cube state perspective**: When recurring into the opponent's half-move,
   `make_cube_pos` with `fInvert=true` flips all cube states to the opponent's view
   (PLAYER ↔ OPPONENT, match away scores swapped). After the recursive call returns
   values from the opponent's perspective, the perspective flip (negate for money,
   1-complement for MWC) and `flip_cube_perspective()` restore the current player's
   view.

3. **Leaf evaluation**: At the leaf, `make_cube_pos` uses `fInvert=false` because
   the Janowski evaluation is applied directly from the current player's perspective.

4. **Terminal positions**: When a post-move position is terminal (all checkers borne
   off), the terminal probabilities are from the mover's perspective. Since the
   accumulated values are from the opponent-of-the-mover's perspective (matching the
   recursive convention), terminal probabilities are inverted before accumulation.

### Dice Rolls

There are 21 unique dice combinations (6 doubles + 15 non-doubles), with total
probability weight of 36:

- 6 doubles: (1,1), (2,2), (3,3), (4,4), (5,5), (6,6) — weight 1 each
- 15 non-doubles: (1,2), (1,3), ..., (5,6) — weight 2 each

The weighted average over all 21 rolls divided by 36 gives the expected value.

## 5. Cube Decision Extraction

### Top-Level Entry: cube_decision_nply

The top-level function initializes two cube states and calls the recursion:

```
function cube_decision_nply(board, cube, strategy, n_plies):

    if n_plies ≤ 1:
        probs = invert(strategy.evaluate(flip(board)))
        return cube_decision_1ply(probs, cube)

    // Two initial states: ND and DT
    states[0] = cube                              // ND: current cube state
    states[1] = cube with (value=2*cv, owner=OPPONENT)  // DT: doubled cube

    cubeful_recursive(board, states, cci=2, n_plies, fTop=true)
    // fTop=true prevents make_cube_pos from creating additional DT branches
    // at the top level (we already have separate ND and DT states)

    // results[0] = ND value, results[1] = DT value (at doubled cube scale)
```

### Money Game Decision

```
E_ND = results[0]
actual_dt = 2 * results[1]        // scale from doubled-cube to original cube
equity_dt_unbeavered = actual_dt  // plain Double/Take before beaver handling
E_DT = actual_dt
E_DP = 1.0
is_beaver = false

if can_beaver_after_double(cube):
    // When 4 * cv hits max_cube_value, beaver_raw supplies the dead 4*cv branch
    // (4 * cubeless_equity at 1-ply/N-ply, or the rolled-out dead 4*cv branch).
    beaver_take_eq = beaver_raw ? scale_beaver(beaver_raw) : (2 * actual_dt)
    beaver_eq = max(-2.0, beaver_take_eq)   // doubler can drop a beaver for -2.0
    if beaver_eq < actual_dt:               // opponent beavers only if strictly better
        E_DT = beaver_eq
        is_beaver = true

should_double = min(E_DT, E_DP) > E_ND
should_take = E_DT ≤ E_DP
optimal_equity = should_double ? min(E_DT, E_DP) : E_ND
```

### Match Play Decision

```
nd_mwc = results[0]
dt_mwc = results[1]
dp_mwc = MET_after(away1, away2, cv, player_wins=true)

// Convert to equity for display (all at original cube value)
E_ND = mwc2eq(nd_mwc, away1, away2, cv, is_crawford)
E_DT = mwc2eq(dt_mwc, away1, away2, cv, is_crawford)
E_DP = mwc2eq(dp_mwc, away1, away2, cv, is_crawford)

// Decision in MWC space (canonical for match play)
should_double = min(dt_mwc, dp_mwc) > nd_mwc
should_take = dt_mwc ≤ dp_mwc
```

When the post-Crawford trailer faces a 1-away opponent, doubling is preferred
when the two choices have equal match-winning probability within float32
rounding. Playing on takes precedence when it gives a higher match-winning
probability, for example when a gammon wins the match and a pass would give
the trailer only one point.

### Cubeful Equity (Single Value)

The `cubeful_equity_nply` function returns a single cubeful equity value for a
position (not a full cube decision). It initializes cci=1 with the given cube state
and runs the cubeful recursion with fTop=false. The internal expansion/collapse
handles all cube branching automatically.

## 6. Move Selection Within the Cubeful Recursion

At each internal node of the cubeful recursion, the algorithm must pick the
best move for each dice roll. The pick maximizes **1-ply cubeful equity
against the primary cube state** `cubeStates[0]` (`cl2cf` applied to each
candidate's 1-ply probs with the candidate's own cube efficiency). The same
move is used for all cube states simultaneously — per-cube move forking would
double the tree per state for negligible accuracy gain — but because the pick
itself is cubeful, interior play is cube- and match-aware throughout the tree
(e.g. match-defensive moves at extreme away scores are picked where a cubeless
pick would not choose them).

Candidates whose cubeful equity ties within `MOVE_TIE_EPSILON` are separated by
their money cubeless equity, highest first. The cubeful objective can be
genuinely flat across every legal move — at a score where a single, a gammon
and a backgammon all lose the match alike, every candidate scores identically —
and an arbitrary pick there propagates to the leaves, where positions the mover
would never have played into contribute their gammon and backgammon rates to
the reported probabilities. Ranking the flat set on raw cubeless merit costs a
few floating-point operations per candidate (the probability vectors are
already in hand) and leaves every non-tied pick untouched. The maximum is found
before the tie scan, so the result never depends on candidate ordering.

### Batched Candidate Evaluation

The per-candidate 1-ply probabilities that feed the pick are computed by a
batched kernel rather than one full NN forward pass per candidate:

1. **Terminal candidates** get `terminal_probs` without an NN call.
2. **Bearoff candidates** get exact DB probabilities (when the strategy is
   bearoff-wrapped).
3. The rest are **classified per candidate** (game-plan NN selection from the
   candidate board) and **grouped by NN index**. Every worker caches a per-depth
   `DiceNode` base for the pre-roll board across the node's 21 rolls (outer
   bases survive recursive children because depths differ):
   - **Apple Silicon (`BGBOT_USE_ACCELERATE`, default):** caches the pre-roll
     encoded input vector per encoding kind (race / contact), encodes every
     candidate incrementally via `encode_board_from_base`, and runs one dense
     Accelerate `cblas_sgemm` (`NeuralNetwork::forward_group`) per NN group.
   - **Portable / Linux x86-64 Modal (`-DBGBOT_USE_ACCELERATE=OFF`):** saves the
     pre-sigmoid hidden sums and input vector for the pre-roll board once per
     network (`save_hidden_base`) and evaluates every candidate with **sparse
     delta updates** (`forward_board_from_base`) — only input columns that
     differ from the pre-roll board touch the hidden layer (typically 4–12 of
     196/244 inputs).
   - **Sigmoid parity:** on arm64, all hidden-layer forward paths (`forward`,
     `forward_batch`, `forward_save_base`, `forward_with_deltas`, and
     `forward_group`) use exact NEON Cephes sigmoid (`sigmoid_inplace_neon`),
     matching x86-64 AVX2 `sigmoid256_ps` without LUT clamp drift between
     single-board and batched evaluations.

Probabilities are not clamped before the pick; the leaf conversion clamps
(see section 2).

### Cube Analysis Probabilities

At 2-4 ply, `cube_action`'s cubeless probabilities (and its cubeless equity)
come from the cube decision's own tree (`probs_out` of `cube_decision_nply` /
`cube_decision_nply_with_details`), not from a separate cubeless search. That
tree picks every move by 1-ply cubeful equity at the analysed cube and score,
so the probabilities follow the match score (the same position at 1-away/4-away
and in an unlimited game reports different gammon rates) and describe the same
plays as the equities. A details call returns exactly the headline numbers of a
plain call, root routing included. An exact bearoff position reports the
bearoff database's probabilities instead (`tests/test_cube_tree_probs.py`).

### Root Routing (pinned NN selection)

Step 3's per-candidate classification is the default. A strategy may
instead answer `root_pin_for(root)` with an NN index for the tree's ROOT
position (the pre-move board of a checker decision, the position itself for
a cube decision); the callers pass that root through `root_board` /
`pre_move_board`, the engine stores the answer in `EvalCtx.pinned_nn`, and
every contact position in the tree - the batched interior picks in
`eval_groups_pair` and the leaves, dances, forced moves and 1-ply entries
in `Strategy::evaluate_pinned_probs` - is then evaluated with that one net. Race
positions and exact bearoff positions keep their own values. Unwrapping
must go through EVERY `BearoffStrategy` layer (the analyzer wraps once and
the bindings wrap again), and the pin is part of the eval-cache fingerprint,
since pinned and unpinned evaluations of one board are different values.
Today only `BackgameAwarePairStrategy` pins, and only for the snake net on
23+ NN layouts (`root_pinned_`, default `{22}`, including Stage 11's 24-NN layout;
`set_root_pinned([])` disables it on a strategy instance); every other strategy
returns -1 and routes per node exactly as above. Rationale and results:
[docs/model-history.md](model-history.md) ("Stage 11s", round 2).

### Leaf Reuse at 2-Ply Nodes

At a `plies == 2` internal node, the leaf evaluation of the picked move would
be `invert(NN(chosen))` — exactly the NN output the pick batch already
computed for that candidate. The leaf's Janowski conversion and `get_ecf3`
collapse therefore run directly on the pick batch's probs: 2-ply subtrees
perform **no leaf NN evaluations at all** (their entire NN cost is the pick
batches).

### Move Pre-Filtering

A cheap PubEval pre-filter narrows large candidate sets before the batched
NN evaluation (terminal candidates always survive):

- **Entry-ply nodes** (the node at the call's full depth): when the caller
  provides a move-filter strategy, candidates beyond the PubEval-top-15 are
  pruned when more than 16 exist.
- **Deeper nodes** (`plies` strictly below the entry ply): when the caller
  enables `deep_prefilter`, a built-in PubEval prunes to the top 14 when more
  than 16 candidates exist. Rollout-internal evaluations (truncation,
  in-trial cube decisions, cubeful move rescoring) enable this — the slight
  per-call shift averages out over hundreds of trials. Standalone
  deterministic N-ply analytics leave it off. Race nodes skip the deep
  filter (their candidate evaluations hit the bearoff DB / cheap race NN, so
  PubEval scoring would cost more than it saves).

### Move Selection Constants

```
MOVE_TIE_EPSILON = 1e-6        // Selection values within this count as tied
MOVE_FILTER_THRESHOLD = 16     // Entry-ply: pre-filter if > 16 candidates
MOVE_FILTER_KEEP = 15          // Entry-ply: keep top 15
DEEP_FILTER_THRESHOLD = 16     // Deep nodes: pre-filter if > 16 candidates
DEEP_FILTER_KEEP = 14          // Deep nodes: keep top 14
// Pass EvalOptions to the native multi-cube functions or to RolloutConfig.
```

## 7. N-Ply Checker Play Evaluation

The `MultiPlyStrategy` class implements N-ply lookahead for checker play (move
selection and position evaluation) — it evaluates **cubeless probabilities** at
N-ply depth, producing the 5 standard NN outputs.

### Delegation to the Cubeful Evaluation Engine

`evaluate_probs_nply(board, pre_move_board, plies)` delegates to the cubeful
evaluation engine (sections 4-6) with a single **dead cube** (`cube_value=1,
max_cube_value=1`): with the cube dead, `cl2cf` bypasses Janowski everywhere
and interior picks reduce to plain cubeless 1-ply equity, so the engine's tree
is exactly a cubeless N-ply evaluation. The flow (`cubeless_tree_probs`):

1. Bearoff DB short-circuit: exact probs via `lookup_probs(board, post_move=true)`.
2. `plies <= 1`: direct base-strategy evaluation.
3. Terminal check.
4. `cubeful_equity_nply_multi(flip(board), dead_cube, 1, base, plies, …,
   probs_out, deep_prefilter)` — the tree's accumulated probs, inverted and
   clamped, are the post-move probs of `board`'s mover.

The standalone entry uses `deep_prefilter=false` (conservative — no deep
PubEval prune); the best-move rescoring in section 8 uses `deep_prefilter=true`
(its band-level shifts were validated on the checker benchmark and the
benchmark ER, which improved). Top-level 21-roll parallelism is requested via
the engine's `n_threads` when `parallel_evaluate_` is set and `plies >= 2`.

**Classification convention:** the engine's candidate kernel classifies each
candidate by its own board (per-candidate `nn_index_for`), whereas the
recursion below classifies opponent candidates by the pre-move board. On
candidates that cross a game-plan boundary the two conventions select
different NNs, which shifts evaluations at the ~0.01-0.02 level on some
contact positions. The per-candidate convention scores better on the
benchmark ER (contact 2-ply 7.76 vs 7.99 for the recursion, stage9).

**The recursion below (`evaluate_probs_nply_impl`) remains in use only for
the hybrid evaluator** (`filter_strat_` set — a separate filter strategy for
opponent picks, which the engine has no hook for).

### Relationship to the Cubeful Recursion

- **Cubeful recursion** (section 4): Evaluates cube decisions. At leaf nodes
  it evaluates the base 1-ply strategy once (and at 2-ply internal nodes the
  leaf reuses the pick batch's NN output). At internal nodes it uses the
  batched per-candidate evaluation kernel for move selection (section 6). It
  carries cube state arrays and operates in equity/MWC space.

- **Checker play evaluation** (this section): Evaluates cubeless probabilities
  at N-ply depth via the same engine under a dead cube (above), with the
  legacy recursion retained for the hybrid evaluator.

### Perspective Semantics

The most subtle aspect of the checker play evaluation is perspective management.

The neural network evaluates a **post-move board** (the position after a player has
moved, before the opponent rolls). It returns probabilities from the **mover's
perspective** — "how likely is it that the player who just moved to this position
will win?"

`evaluate_probs_nply(board, pre_move_board, plies)`:
- `board` is a post-move position from the current player's perspective
- `pre_move_board` is the board before the current player moved (used for NN plan
  classification only — which of the 5 NNs to select)
- Returns probabilities for the current player

When recursing after the opponent responds:
1. Flip `board` to get the opponent's pre-move board (`opp_board = flip(board)`)
2. Generate the opponent's legal moves from `opp_board`
3. The opponent's post-move positions are already from the opponent's perspective
4. Recurse on the opponent's best post-move position at `plies - 1`
5. **Invert** the returned probabilities to get current player's perspective

**Critical:** `evaluate(board)` ≠ `invert(evaluate(flip(board)))` — these differ by
one tempo (being on roll is an advantage).

### Core Algorithm: evaluate_probs_nply_impl

Evaluates a post-move position at N-ply depth, returning 5 cubeless
probabilities. **Hybrid-evaluator path only** — non-hybrid strategies delegate
to the cubeful evaluation engine (see "Delegation to the Cubeful Evaluation
Engine" above).

```
function evaluate_probs_nply_impl(board, pre_move_board, plies, allow_parallel):

    // 1. Bearoff DB short-circuit (any depth)
    if bearoff_db and is_bearoff(board):
        probs = bearoff_db.lookup(board)
        clamp_probs_to_board(probs, board)
        return probs

    // 2. Base case
    if plies ≤ 1:
        probs = base_strategy.evaluate_probs(board, pre_move_board)
        clamp_probs_to_board(probs, board)
        return probs

    // 3. Terminal check
    if game_over(board):
        return terminal_probs(result)

    // 4. Cache lookup (thread-local)
    key = cache_key_for(board, plies)
    if cache_enabled:
        cached = thread_local_cache.lookup(key)
        if cached: return cached

    // 5. Shared cache lookup (active during parallel rollouts)
    shared_reservation = null
    if cache_enabled and shared_cache_active:
        result = shared_cache.lookup_or_reserve(key)
        if result.probs:
            thread_local_cache.insert(key, result.probs)  // promote
            return result.probs
        shared_reservation = result.reservation

    // 6. Flip to opponent's perspective
    opp_board = flip(board)

    // 7. Iterate over 21 dice rolls
    accum[5] = {0}
    for each of 21 dice rolls (d1, d2, weight):
        p1_probs = evaluate_single_roll(opp_board, d1, d2, plies)
        accum += weight * p1_probs

    // 8. Average and clamp
    avg = accum / 36.0
    clamp_probs_to_board(avg, board)   // enforce position invariants

    // 9. Store in caches
    if cache_enabled:
        thread_local_cache.insert(key, avg)
    if cache_enabled and shared_cache_active:
        if shared_reservation:
            shared_cache.publish(shared_reservation, avg)
        else:
            shared_cache.insert(key, avg)

    return avg
```

The averaged result is clamped against `board` even though each summand is
already clamped — float accumulation can leak tiny non-zero values into
impossible-outcome slots, so the final clamp guarantees the returned probs
satisfy the board-state invariants exactly.

### Opponent Move Selection (Per Roll)

For each of the 21 dice rolls, the algorithm generates the opponent's legal moves and
selects the best one. There are three paths depending on configuration:

**Pre-filtering (all paths):** If more than 20 legal moves exist and a cheap evaluator
(e.g., PubEval) is available, pre-filter to the top 15 candidates before full scoring.
Terminal positions always survive pre-filtering.

```
if move_prefilter and n_candidates > 20:
    score each candidate with cheap evaluator
    keep top 15 by score (terminals always survive)
```

**Path A — Forced move (1 legal move):**

If the opponent has exactly one legal move, evaluate it directly at `plies - 1`
and invert probabilities back to the current player's perspective. Terminal positions
are handled without recursion.

**Path B — Full-depth opponent mode (`full_depth_opponent = true`, plies > 2):**

The opponent evaluates ALL candidates at `(plies - 1)` depth and picks the move that
minimizes the current player's equity. This is the most accurate but slowest mode.

```
for each opponent candidate:
    opp_probs = evaluate_probs_nply_impl(candidate, opp_board, plies-1, false)
    p1_probs = invert(opp_probs)
    p1_equity = cubeless_equity(p1_probs)

// Opponent picks the move with lowest p1_equity (best for opponent)
return p1_probs with lowest p1_equity
```

This path can be parallelized internally: if `full_depth_threads > 1`, the candidates
are distributed across threads.

**Path C — Fast mode (default):**

The opponent picks their best move at 1-ply, then that single move is evaluated at
`(plies - 1)` depth. This is the standard mode used in practice.

```
// Score all candidates at 1-ply (using filter strategy if hybrid mode)
filter_s = filter_strategy ? filter_strategy : base_strategy
best_opp_idx = filter_s.batch_evaluate_candidates_equity(candidates, opp_board)

// Evaluate the best move at (plies - 1) depth
opp_probs = evaluate_probs_nply_impl(candidates[best_opp_idx], opp_board, plies-1, false)
return invert(opp_probs)
```

**2-ply optimization:** When `plies == 2` and no hybrid filter strategy is set, the
base case of the recursion (`plies - 1 = 1`) is a direct NN evaluation. Instead of
scoring candidates separately and then re-evaluating the best, the algorithm uses
`batch_evaluate_candidates_best_prob()` which returns both the best index and its
probabilities in a single pass — avoiding a redundant NN forward pass.

### Public Interface

```
// Evaluate a post-move position at N-ply depth (returns 5 cubeless probabilities)
evaluate_probs(board, pre_move_board) → probs[5]

// Evaluate a post-move position at N-ply depth (returns cubeless equity scalar)
evaluate(board, is_race) → equity

// Select the best move from a list of candidate post-move boards
best_move_index(candidates, pre_move_board) → index
```

All public methods route through `evaluate_probs_nply` at the configured ply
depth — i.e. the dead-cube engine delegation for non-hybrid,
non-full-depth-opponent strategies (see "Delegation to the Cubeful Evaluation
Engine" above), with engine-internal roll parallelism requested only at the
outermost call level; the recursion (`evaluate_probs_nply_impl`) serves the
hybrid and full-depth-opponent modes.

## 8. Best Move Selection (Iterative Deepening)

When selecting the best move among candidates at N-ply, the `best_move_index_impl`
function uses iterative deepening to progressively narrow the candidate set before
the expensive final evaluation.

### Algorithm

```
function best_move_index(candidates, pre_move_board, n_plies):

    if n_candidates ≤ 1: return 0
    if n_plies == 1: return base_strategy.best_move_index(candidates, pre_move_board)

    survivors = [0, 1, ..., n_candidates - 1]    // all indices

    // Phase 1: Iterative deepening filter chain
    for each step in filter_chain:
        if survivors.size() ≤ 1: break

        if step.ply == 1:
            // Batch 1-ply scoring (uses filter strategy if hybrid mode)
            filter_s = filter_strategy ? filter_strategy : base_strategy
            filter_s.batch_evaluate_candidates_equity(candidates, pre_move_board, equities)
        else:
            // N-ply evaluation for each survivor — cubeless_tree_probs
            // (the dead-cube engine, deep_prefilter=true); the recursion
            // only in hybrid mode
            for idx in survivors:
                probs = cubeless_nply(candidates[idx], pre_move_board, step.ply)
                equities[idx] = cubeless_equity(probs)

        // Sort survivors by equity descending
        sort(survivors, by equities descending)

        // Filter: keep top max_moves within threshold of best
        best_eq = equities[survivors[0]]
        keep = count where (best_eq - equities[idx]) ≤ step.threshold
        keep = min(keep, step.max_moves)
        keep = max(keep, 1)
        survivors.resize(keep)

    // Phase 2: Final evaluation at full N-ply depth
    if survivors.size() == 1: return survivors[0]

    // Parallel evaluation of survivors (if enabled)
    for each survivor (parallel or serial):
        probs = cubeless_nply(candidates[idx], pre_move_board, n_plies)
        equity = cubeless_equity(probs)

    return argmax(equity)

// cubeless_nply = cubeless_tree_probs(…, deep_prefilter=true) for
// non-hybrid strategies, evaluate_probs_nply_impl for the hybrid evaluator.
```

### Filter Chain Construction

The filter chain is built once at `MultiPlyStrategy` construction from the base
`MoveFilter` preset:

```
function build_filter_chain(n_plies, base_filter):
    chain = []
    if n_plies < 2: return chain

    // Step 1: Always filter at 1-ply with base preset
    chain.push({ply=1, max_moves=base.max_moves, threshold=base.threshold})

    // Step 2: At 4+ ply, add intermediate filter at (n_plies - 1)
    if n_plies >= 4:
        tight_threshold = max(0.01, base.threshold * 0.25)
        tight_max = max(2, base.max_moves * 2 / 5)
        chain.push({ply=n_plies-1, max_moves=tight_max, threshold=tight_threshold})

    return chain
```

**Default chains with TINY preset (5 moves, 0.08 threshold):**

| Target Ply | Step 1 | Step 2 | Final |
|------------|--------|--------|-------|
| 2-ply | 1-ply: keep 5 @ 0.08 | — | 2-ply |
| 3-ply | 1-ply: keep 5 @ 0.08 | — | 3-ply |
| 4-ply | 1-ply: keep 5 @ 0.08 | 3-ply: keep 2 @ 0.02 | 4-ply |

The intermediate step at 4-ply yields ~1.6x speedup by evaluating 2 instead of 5
candidates at full depth. The intermediate step is not used at 3-ply because 2-ply
rankings don't correlate well enough with 3-ply rankings on hard positions — the
intermediate filter prunes moves that turn out to be the 3-ply best.

### MoveFilter Presets

| Name | max_moves | threshold |
|------|-----------|-----------|
| TINY | 5 | 0.08 |
| NARROW | 8 | 0.12 |
| NORMAL | 8 | 0.16 |
| LARGE | 16 | 0.32 |
| HUGE | 20 | 0.44 |

### Parallelization of Final Evaluation

After the filter chain narrows candidates, the remaining survivors are evaluated at
full N-ply depth. If `parallel_evaluate` is enabled and `n_plies > 2`, survivors are
distributed across threads:

```
n_threads = min(parallel_thread_count(n_plies), n_survivors)
parallel_for(n_survivors, n_threads, evaluate each survivor)
```

Each thread calls `evaluate_probs_nply_impl` with `allow_parallel=false` to avoid
nested parallelism.

## 9. Hybrid Evaluator Mode

The `MultiPlyStrategy` supports an optional separate **filter strategy** for 1-ply
filtering and opponent move selection, while using the **base strategy** (the more
accurate model) for leaf evaluations at the deepest ply level.

### Motivation

If a smaller/faster neural network model is available, it can be used for the
"filtering" steps (1-ply candidate ranking, opponent move selection during recursion)
while the larger/more accurate model handles the final leaf evaluations. The idea is
that the fast model's move ordering is good enough for filtering, while accuracy
matters most at the leaves.

### How It Works

When `filter_strategy` is provided at construction:

- **1-ply candidate scoring** (in `best_move_index_impl` filter chain): Uses
  `filter_strategy.batch_evaluate_candidates_equity()` instead of `base_strategy`
- **Opponent move selection** (in `evaluate_probs_nply_impl` fast mode): Uses
  `filter_strategy.batch_evaluate_candidates_equity()` to pick the opponent's best
  move at 1-ply
- **Leaf evaluation** (at `plies ≤ 1`): Always uses
  `base_strategy.evaluate_probs(board, pre_move_board)`

### Construction

```
// Standard: single strategy for both filtering and evaluation
MultiPlyStrategy(base_strategy, n_plies, filter, ...)

// Hybrid: separate filter + leaf strategies
MultiPlyStrategy(base_strategy, filter_strategy, n_plies, filter, ...)
```

The `cache_salt` is derived from the base strategy pointer, ensuring different
strategy instances don't collide in the shared thread-local cache.

### Practical Note

Experiments with a half-size model (Stage 5 Small, 200h hidden) as filter strategy
and the full model (Stage 5, 400h hidden) as base showed marginal speedup at 4-ply
(~1.04x) because the NN forward pass is a minority of per-node cost — move
generation, input encoding, and cache management dominate. The hybrid mode is retained
for potential future use with faster filter strategies.

## 10. Caching

### Cubeful Recursion Cache

The cubeful recursion memoizes internal nodes in a per-thread open-addressing
hash table.

**Structure:**
- Fixed-size table: 32,768 entries per thread (power of 2)
- Linear probing with max 4 probe steps
- Each entry stores: board, plies, cci, fTop, a fingerprint of the cube-state
  array, up to 16 per-state cubeful values, and the node's cubeless probs

**Key:** a 64-bit hash mixing the board, `plies`, `cci`, `fTop`, and the
cube-state fingerprint. The fingerprint covers every field of every cube
state (cube value, owner, match away scores, Crawford, Jacoby, beaver,
max-cube cap, and exact IEEE-754 bit patterns of `cube_x_override`,
`contact_x`, and `contact_x_pip_slope` via `float_bits`), and its seed folds in
the caller context: the **evaluator identity** (`Strategy::eval_identity()`:
distinct models never collide, even across strategy objects sharing a pool
thread; a `BearoffStrategy` mixes the identity of its database's data, new on
every load or generate, into the wrapped strategy's, so an evaluation with the
database never serves one without it, while nested wrappers over the same
database share entries), the **entry move-filter identity**
(`ctx.move_filter->eval_identity()`), the **root-routing pin** (`pinned_nn`),
and the **deep-prefilter context** (both `deep_prefilter` and `plies < top_plies`,
since a node visited as the root vs an interior node differs under deep
pruning). So two calls that reach the same board under different cube, model,
filter, or prune contexts can never alias.

**Per-thread generation counter (O(1) clear):** because the cube and evaluator
context are part of the key, entries remain valid across top-level calls and
threads never invalidate each other's caches. Each thread's `CubefulEvalCache`
carries a `uint32_t generation` stamp on every slot: `clear_cubeful_eval_cache()`
increments the calling thread's generation in O(1) without touching the ~7 MB
table (wrapping only on 32-bit overflow), and `get()` terminates its linear
probe immediately on the first slot whose `generation != current`. Entries
persist for the lifetime of an evaluation batch; rollout dispatch clears every
worker's table at the start of each rollout, and `clear_internal_caches()`
clears the calling thread's. This per-thread persistence is what lets repeated
in-trial cube decisions on recurring `(board, cube)` nodes hit the cache under
parallel trial dispatch.

**Scope:** only internal nodes (`plies >= 2`, `cci <= 16`) are cached — leaf
evaluations are nearly free (2-ply leaves reuse the pick batch's NN output),
so caching them would cost more in key hashing than it saves.

**Replacement policy:** on collision, replace the first vacant (`generation != current`)
or matching slot within the 4 probe slots; otherwise evict the first slot.

### Checker Play Position Cache (PosCache)

The `MultiPlyStrategy` uses a separate thread-local position cache for the
legacy/hybrid N-ply checker recursion (`evaluate_probs_nply_impl`).

**Structure:**
- 256K entries (262,144, ~36 MB), power of 2 — **lazily allocated** on the
  first `insert()` so standard cubeful-delegated searches and rollout workers
  that never enter the legacy recursion never allocate or zero it (`clear()` is
  a no-op when `count == 0`).
- Open addressing with max 8 probe steps
- Auto-clear at 75% load factor
- Each entry stores: hash, plies, board, probs[5]
- `cache_salt_` is seeded from `base_->eval_identity()` (updated on
  `set_bearoff_db()`) so strategies sharing a base and bearoff DB share entries
  without colliding across different models.

**Hash function:**
```
h = 0
for each board[i]:
    h ^= hash(board[i]) + 0x9e3779b9 + (h << 6) + (h >> 2)

// Incorporate configuration into hash:
h ^= cache_salt + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2)
h ^= plies + 0x9e3779b9 + (h << 6) + (h >> 2)
h ^= (full_depth_opponent ? 0x85ebca6b : 0x27d4eb2f)

key = h | 1    // ensure non-zero (0 is the empty marker)
```

### SharedPosCache (Cross-Thread)

For parallel rollouts, a lock-free shared position cache prevents redundant
evaluations across threads. It is fed both by the legacy recursion's nodes and
by the dead-cube (cubeless) nodes of the cubeful evaluation engine, under
disjoint (salted) keys — see [docs/rollout.md](rollout.md#12-parallelization).

**Structure:**
- 2M entries, **lazily materialized** via `std::call_once` (`ensure_entries()`)
  on first lookup/insert so live-cube or 1-ply parallel rollouts never allocate
  its backing array.
- Lock-free via CAS with `alignas(64)` atomic hit/miss/insert counters (avoiding
  false sharing) and a short yield spin when hitting a `STATE_CLAIMED` writer.
- State machine per entry: EMPTY(0) → CLAIMED(1) → COMPUTING(2) → READY(3)
- Max 8 linear probe steps

### 4-Ply Checker Transposition Table (`CheckerSubtrees`)

During a parallel 4-ply checker-play evaluation (`cubeful_checker_endpoints_nply`),
different candidate moves frequently transpose into identical boards two
half-moves later (`plies == 2, cci == 4`). A call-local `CheckerSubtrees` table
(64 mutex-sharded `unordered_map` shards, capped at 128 entries per shard)
shares those 2-ply subtrees across all concurrent candidate workers and is
discarded when the call returns so concurrent top-level calls stay isolated.

**Protocol:**
```
lookup_or_reserve(hash, plies):
    for probe in 0..8:
        if entry.state == READY and matches: return cached result
        if entry.state == EMPTY:
            CAS(EMPTY → CLAIMED): return reservation
    return miss (no empty slot)

publish(reservation, probs):
    write probs, set state = READY

abandon(reservation):
    set state = EMPTY
```

Threads that hit a COMPUTING entry spin briefly, then fall back to local computation.

## 11. Parallelization

### Thread Pool

A persistent thread pool (`MultiPlyThreadPool`) is created once and reused across
all evaluations.

- **Thread count:** `min(hardware_concurrency, target)` where target depends on ply
  depth

**Thread count heuristic:**
```
if plies > 1:
    target = 4 * max(1, plies - 1)
    effective = (plies >= 4) ? min(8, target) : target
    n_threads = min(configured_threads, effective)
```

### Parallel Dice Roll Evaluation

In the cubeful recursion, the 21 dice rolls at each internal node can be evaluated
in parallel. This is enabled when:

```
allow_parallel = (n_threads > 1) and (plies >= 2)
```

On Linux, `root_roll_threads` keeps 2-ply races serial (`1` thread) to avoid
pool wake-up overhead on shallow races; on macOS Apple Silicon, 2-ply
parallelism speeds up both contact and race positions (2.2–2.9x on M4 Pro).
Child nodes use parallel evaluation only when `plies - 1 > 2` and
`n_threads > 21`. Rollout-internal calls pass `n_threads = 1` (trial dispatch
already saturates the cores).

**Dispatch strategy:**
- **Nested 4-ply checker subtrees (`ctx.checker != nullptr`, `2 <= n_threads <= 21`):**
  uses `multipy_cooperative_for(21, n_threads, fn)`. Because the calling thread
  may already be a pool worker, `cooperative_for` never blocks waiting for an
  idle pool thread to pick up work — the caller claims items alongside queued
  helpers and waits only for items another thread has already claimed, making
  two-level parallelism deadlock-free.
- **Ordinary parallel widths (`4 <= n_threads <= 21`):** uses
  `multipy_parallel_run` with dynamic work-stealing (`atomic<int> next_roll`).
  Because `ALL_ROLLS_21` lists the 6 doubles rolls first (indices 0–5), workers
  start on the heaviest rolls immediately instead of leaving straggler doubles
  on the tail.
- **Other widths (`2–3` or `> 21`):** falls back to chunked
  `multipy_parallel_for(21, min(n_threads, 21), fn)`.

In every mode, each thread writes its weighted contribution into its own roll
slot and accumulation runs in fixed roll order afterward — results are
bit-identical regardless of thread count.

### Parallel Checker Play Evaluation

The checker play system has two parallelization entry points:

**1. `cubeful_checker_endpoints_nply` (native cubeful checker play in
`score_checker_position`):** evaluates a set of candidate post-move endpoints
under one cube state and root board:

- **2-ply / 3-ply (`count >= 2`):** dynamic work-stealing across endpoints
  (`workers = clamp(threads, 1, count)`, `roll_threads = 1`).
- **Single endpoint (`count == 1`, including stale-move promotion):** fans out
  across the 21 rolls (`roll_threads = min(threads, 21)`).
- **4-ply (`count >= 2` and `8 <= threads <= 21`):** two-level cooperative
  parallelism — `workers = min(count, threads / 2)` endpoint workers, each
  given `roll_threads = threads / workers` cooperative lanes via
  `multipy_cooperative_for`, sharing a call-local `CheckerSubtrees` table for
  transposed 2-ply nodes.
- **Batch checker play (`batch_checker_play`):** passes `threads = 1` per
  position and parallelizes across positions instead.

**2. `MultiPlyStrategy` cubeless paths (`evaluate_probs_nply`,
`best_move_index_impl`, and legacy hybrid `evaluate_probs_nply_impl`):**
non-hybrid strategies delegate to `cubeless_tree_probs` (with `plies >= 2`
parallelism at the top level); `best_move_index_impl` distributes surviving
candidates across threads at `n_plies > 2` (with serial `n_threads = 1` inside
each worker), and `full_depth_opponent` parallelizes opponent candidates at
`plies > 2`.

## 12. Match Play

Match play operates in **Match Winning Chance (MWC)** space internally, using the
Kazaross-XG2 Match Equity Table (MET). The table supports current scores up to
25-away for each player, including later games in longer matches once both
players need 25 points or fewer.

### Key MET Functions

```
get_met(away1, away2, is_crawford) → MWC
    Lookup probability of winning the match from given score.

cubeless_mwc(probs, away1, away2, cv, is_crawford) → MWC
    Decompose NN probs into 6 exclusive outcomes (single win, gammon win,
    backgammon win, single loss, gammon loss, backgammon loss).
    Weight each by its MWC (e.g., gammon win = win 2*cv points).

eq2mwc(equity, away1, away2, cv, is_crawford) → MWC
    Linear: MWC = 0.5 * (equity * (MWC_win - MWC_lose) + (MWC_win + MWC_lose))

mwc2eq(mwc, away1, away2, cv, is_crawford) → equity
    Inverse: equity = (2*MWC - (MWC_win + MWC_lose)) / (MWC_win - MWC_lose)

dp_mwc(away1, away2, cv, is_crawford) → MWC
    MWC when opponent passes = MET_after(player wins cv points)
```

### Janowski in MWC Space (Match Play)

Match play uses Janowski interpolation in MWC space instead of equity space:

```
MWC_cubeful = MWC_dead * (1 - x) + MWC_live * x
```

Where `MWC_dead` is the cubeless MWC and `MWC_live` is computed via piecewise linear
interpolation using cash points derived recursively from the MET.

**Cash point computation** (`get_match_points`):
1. Find the dead-cube level: highest cube value where both players can survive a
   recube
2. At dead-cube levels: `CP = (DTL - DP) / (DTL - DTW)` using MET values
3. At live-cube levels: recursive formula using opponent's cash point from the level
   above
4. Auto-redouble detection: if a player would win the match at the new cube level,
   effective cube is 2×cv

Three `cl2cf_match` variants by ownership:
- **Centered:** 3-region piecewise linear (opponent too good | doubling window |
  player too good)
- **Player owns:** 2-region (below CP | above CP)
- **Opponent owns (unavailable):** 2-region (below opponent CP | above)

### Dead Cubes in Match Play

A cube can be turned again only by a player who both may double it and gains
something by doing so. A player whose win at the current cube value already
takes the match gains nothing — doubling only raises what they lose. Ownership
therefore decides which away score matters:

- **Owned cube:** only the owner can turn it, so the cube is dead when the
  owner's away score is at most the cube value.
- **Centered cube:** either player can turn it, so both away scores must be at
  most the cube value.
- **Crawford game:** dead, no doubling allowed.

A dead cube bypasses Janowski entirely and evaluates to the cubeless value.
That value is expressed in the units the surrounding computation carries —
MWC for match play, equity for money — because the recursion works in MWC
space at a match score (see below). The same rule governs `can_double()`, so
the doubling decision and the equity conversion never disagree. Structural cube
caps (`max_cube_value > 0`) are enforced consistently across both 1-ply match-play
Janowski (`cl2cf` / `_janowski_1ply_equity` in scalar and batch paths) and N-ply
recursion.

### Match Play in the N-Ply Recursion

The recursion operates entirely in MWC space for match play:

- Leaf evaluation: `cl2cf_match()` returns MWC
- Perspective flip: `1 - MWC/36` (complement) instead of `-E/36` (negate)
- Terminal positions: `cubeless_mwc(terminal_probs, ...)` instead of
  `cubeless_equity()`
- Dead-cube short-circuits: `cubeless_mwc()` for match, `cubeless_equity()`
  for money — a cubeless value inserted in the wrong units is silently
  rescaled by the final `mwc2eq()` conversion
- get_ecf3: DP value from `dp_mwc()`, DT not scaled (already in MWC space)
- Final result: converted to equity via `mwc2eq()` for display

### Crawford and Post-Crawford Rules

- **Crawford game** (is_crawford=true): No doubling allowed. `can_double()` returns
  false.
- **Post-Crawford** (one player at 1-away, not Crawford): Leader at 1-away cannot
  double (meaningless — they'd already win with a single win). Trailer should always
  double (automatic double logic).
- **Post-Crawford leaf values**: `cl2cf_match()` skips Janowski while the trailer can
  still turn the cube (centered or trailer-owned, trailer's away > cv). The trailer
  doubles at the next opportunity and can only win after it, so the position is worth
  `max(cubeless at cv, min(cubeless at 2cv, cash cv))` to the trailer and the mirror
  `min(cubeless at cv, max(cubeless at 2cv, pass cv))` to the leader. The dead-cube
  anchor at cv used to score a 3-away trailer's gammon as 2 points instead of the
  match, which put 2-ply No Double up to 0.18 below Double/Take.

## 13. Special Rules: Jacoby and Beaver

### Jacoby Rule

When Jacoby is active (money game, cube centered), gammons and backgammons count as
single wins/losses only. `jacoby_active()` returns true when:
`jacoby && is_money() && owner == CENTERED`.

**Effects on evaluation:**
- Terminal equity: `2 * P(win) - 1` (gammons zeroed)
- Live-cube extreme segments clamped to ±1.0
- Dead-cube equity still uses full gammon values (Janowski formulation)

Once the cube is turned (DT branch), `jacoby_active()` automatically becomes false
because `owner ≠ CENTERED`. No explicit deactivation needed.

### Beaver Rule

After being doubled in a money game with `beaver=true`, the opponent can
immediately redouble (beaver) while retaining cube ownership whenever
`can_beaver_after_double(cube)` holds (`max_cube_value == 0` or
`4 * cube_value <= max_cube_value`).

Let `actual_dt` be the plain Double/Take equity in initial-cube units (recorded
as `equity_dt_unbeavered`). Evaluating the opponent's beaver option has two
cases:

- **Live beaver (`max_cube_value == 0` or `8 * cube_value <= max_cube_value`):**
  beavering doubles the stakes while keeping opponent ownership, so
  `beaver_take_eq = 2 * actual_dt` (exact because `cl2cf_money()` returns equity
  per cube unit, independent of absolute cube value).
- **Capped dead beaver (`beaver_cube_is_dead(cube)`, i.e. `max_cube_value > 0`
  and `4 * cube_value == max_cube_value`, such as `cv = 2, max_cube_value = 8`):**
  no further redoubles are legal after the beaver, so the `4 * cv` cube is dead.
  In 1-ply and N-ply evaluation `beaver_take_eq = 4 * cubeless_equity(pre_roll_probs)`;
  in rollouts a dedicated dead `4 * cv` branch is rolled out directly (see
  [docs/rollout.md](rollout.md#7-cube-decision-rollout)).

Because the original doubler can drop an unprofitable beaver for `-2.0`
(in initial-cube units), the effective beaver equity is:

```
beaver_eq = max(-2.0, beaver_take_eq)
```

**Optimal beaver condition:** the opponent beavers **only when**
`beaver_eq < actual_dt` — i.e., when beavering strictly improves the opponent's
equity over plain Double/Take. This prevents two bugs that a naive `actual_dt < 0`
trigger would introduce:

1. **Suboptimal forced beavers on capped dead-beaver cubes:** when `4 * cv` hits
   the cap, a dead `4 * cv` cube can be worse for the opponent than taking a live
   `2 * cv` cube (giving `beaver_take_eq >= actual_dt`), so the opponent declines
   to beaver.
2. **Too-good-to-beaver equity gifts:** when `actual_dt <= -2.0` (e.g. a severe
   gammon-loss position), beavering would cap the opponent's gain at `+2.0` by
   allowing the doubler to drop for `-2.0`; the opponent instead takes without
   beavering.

This rule is applied identically across `decision_from_raw_equities` (1-ply,
N-ply, and rollouts), `get_ecf3_local` (internal N-ply tree collapse), and
`opponent_roll_equities` (2-ply detail extraction).

## 14. 2-Ply Detail Extraction

The `cube_decision_nply_with_details` function captures per-roll cubeful equities for
the first two turns of a cube decision analysis, providing visibility into the
internal structure of the N-ply evaluation. It runs the main cubeful engine
(`cubeful_eval_recursive` in `cube_eval.cpp`) on the same tree as
`cube_decision_nply_multi`, with a per-roll capture (`NodeCapture`) at the root
and, from 3-ply, at each of its 21 children: the board each roll chose, the
child's value and probs, and the node's values before its cube collapse. The
captured nodes skip their cache lookups (a cached node has no per-roll record);
nothing else changes, so the headline decision equals the plain call's exactly.
(Until 2026-11-19 it ran a separate recursion with cubeless picks, whose
headline drifted from the plain call's by up to 0.09.)

### Output Structure

Two sections (ND and DT scenarios), each containing 21 player roll entries:

**PlayerRollDetail:**
- die1, die2: dice values
- post_move_board: board after player's optimal move (player's perspective)
- cubeful_equity: per-initial-cube, from player's perspective, incorporates
  opponent's optimal cube decision
- is_terminal: player's move ended the game
- opponent_dp: opponent has Double/Pass in this scenario (game over)
- opponent_rolls: 21 OpponentRollDetail entries (absent if terminal/DP)

**OpponentRollDetail:**
- die1, die2: dice values
- post_move_board: board after opponent's optimal move (player's perspective)
- cubeful_equity: per-initial-cube, from player's perspective, incorporates
  player's optimal cube decision

### Scaling Conventions

All equities are normalized to per-initial-cube units. The DT section equities
reflect the opponent's optimal cube action at the doubled cube level, scaled back to
per-initial-cube units. When the opponent doubles and the player optimally beavers
in money play (`opponent_roll_equities`), the same optimal beaver rule applies:
dropped beavers (`beaver_take_eq <= -2.0`) set `opponent_dp = true` with empty
`opponent_rolls`, and capped dead `4 * cv` beavers score each opponent roll with
its `cubeless_equity` scaled by `4 * cv / initial_cv`.

Move selection at both levels is the engine's: 1-ply cubeful equity against
the primary cube state (the ND scenario's), so the ND and DT sections share one
board per roll. Equities are evaluated at
(N-1)-ply for player rolls and (N-2)-ply for opponent rolls — so at 3-ply,
player-roll equities are 2-ply accurate and opponent-roll equities use 1-ply
Janowski.

### Verification

The weighted average of `cubeful_equity` across all 21 ND player rolls (doubles
weight 1, non-doubles weight 2, divided by 36) equals `equity_nd`. Similarly for the
DT section.

## 15. Constants and Presets

### Cubeful Recursion

| Constant | Value | Description |
|----------|-------|-------------|
| MAX_CCI | 64 | Maximum simultaneous cube states |
| Cubeful eval cache | 32,768 / thread | Per-thread internal-node cache (generation-stamped O(1) clear; key includes `float_bits`, `move_filter->eval_identity()`, `deep_prefilter`, and cube-state fingerprint) |
| Max probe distance | 4 | Linear probing for cubeful eval cache |
| Cached-state cap | cci ≤ 16 | Nodes carrying more states are recomputed |
| `CheckerSubtrees` | 64 shards × ≤128 entries | Call-local mutex-sharded 4-ply transposition table (up to 8,192 entries) shared across `cubeful_checker_endpoints_nply` workers |

### Move Selection (Cubeful Recursion)

| Constant | Value | Description |
|----------|-------|-------------|
| MOVE_FILTER_THRESHOLD | 16 | Entry-ply nodes: PubEval pre-filter if > 16 candidates (caller-provided filter strategy) |
| MOVE_FILTER_KEEP | 15 | Entry-ply nodes: keep top 15 |
| DEEP_FILTER_THRESHOLD | 16 | Deep nodes (below entry ply, `deep_prefilter` on): built-in PubEval if > 16 candidates |
| DEEP_FILTER_KEEP | 14 | Deep nodes: keep top 14 (env-overridable) |

### Move Selection (Checker Play)

| Constant | Value | Description |
|----------|-------|-------------|
| PREFILTER_THRESHOLD | 20 (default) | Apply PubEval pre-filter if > this many opponent moves |
| PREFILTER_KEEP | 15 (default) | Keep this many after pre-filtering |

These defaults are configurable per `MultiPlyStrategy` instance via
`set_prefilter_params(threshold, keep)`.

### Position Cache (Checker Play)

| Constant | Value | Description |
|----------|-------|-------------|
| CAPACITY | 262,144 (256K) | Entries per thread-local cache |
| MAX_PROBE | 8 | Linear probing distance |
| Load factor threshold | 75% | Auto-clear when reached |
| SharedPosCache CAPACITY | 2M | Cross-thread cache entries |

### Cube Efficiency

| Position Type | x Value |
|---------------|---------|
| Contact/crashed (C++ default, match, 3-ply+, rollouts) | 0.68 |
| Contact/crashed (Python money 1-ply / 2-ply) | `0.7375 + 0.00175*(avg_pips-120)` / `0.7625 + 0.00125*(avg_pips-120)`, clamped `[0.5, 1.0]` (see [§3](#money-contact-cube-life-by-depth)) |
| Race (avg_pips ≤ 40) | 0.60 |
| Race (avg_pips = 80) | 0.65 |
| Race (avg_pips ≥ 120) | 0.70 |
| General race formula | 0.55 + 0.00125 * avg_pips, clamped [0.6, 0.7] |

### Thread Count

**Cubeful recursion** (`cube_decision_nply`, `cubeful_equity_nply`): The `n_threads`
parameter is passed through from the caller with no internal cap (on Linux,
`root_roll_threads` forces `1` thread for 2-ply races to avoid thread-pool wakeup
overhead; on macOS, `threads` passes through unchanged). Parallelism is enabled
when `n_threads > 1 && n_plies >= 2`. At internal nodes, 4-ply `CheckerSubtrees`
searches (`2 <= n_threads <= 21`) use cooperative scheduling
(`multipy_cooperative_for`), ordinary searches with `4 <= n_threads <= 21` use
dynamic `next_roll` work-stealing across the 21 rolls, and other configurations
use `parallel_for`. Child recursion restricts nested parallelism to deeper nodes
with more threads than rolls
(`child_parallel = allow_parallel && (plies - 1 > 2) && ctx.n_threads > 21`).

**Checker play evaluation** (`MultiPlyStrategy::evaluate_probs_nply_impl`,
`best_move_index_impl`): Thread count is determined by `parallel_thread_count()`:

```
target = 4 * max(1, plies - 1)
n_threads = min(configured_threads, target)
```

| Ply Level | target |
|-----------|--------|
| 1-ply | 1 (no parallelism) |
| 2-ply | 4 |
| 3-ply | 8 |
| 4-ply | 12 |
| 5-ply | 16 |

The legacy per-thread `PosCache` (256K entries of 136 bytes, ~36 MB) is allocated
lazily on first insert — the default cubeful evaluation engine bypasses it and uses
only the compact 32K-entry cubeful eval cache per thread.
