// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once

#include "strategy.h"
#include "multipy.h"
#include "match_equity.h"
#include "types.h"
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

namespace bgbot {

constexpr int MAX_CUBE_VALUE = 32768;

// Validate an externally supplied cube_value: must be a power of 2 in [1, MAX_CUBE_VALUE].
void validate_cube_value(int cube_value);

// Validate an internal (possibly doubled/beavered during search or rollout) cube value.
inline void validate_internal_cube_value(int cube_value) {
    if (cube_value < 1 || cube_value > (1 << 28) ||
        (cube_value & (cube_value - 1)) != 0) {
        throw std::invalid_argument(
            "cube_value must be a positive power of 2, got " +
            std::to_string(cube_value));
    }
}

// Who owns the doubling cube.
// CENTERED: either player can double (initial state).
// PLAYER: the player on roll owns the cube.
// OPPONENT: the opponent owns the cube.
enum class CubeOwner { CENTERED, PLAYER, OPPONENT };

// Stage 13 unlimited variants. The last two are experimental comparison policies.
enum class Gammonless : uint8_t { Off, Fitted, Janowski, ZeroPrice };

// Current state of the doubling cube (money game or match play).
struct CubeInfo {
    int cube_value = 1;                      // 1, 2, 4, 8, ...
    CubeOwner owner = CubeOwner::CENTERED;
    MatchInfo match;                         // Default: {0,0,false} = money game
    float cube_x_override = -1.0f;          // If >= 0, override auto-detected cube efficiency
    bool jacoby = false;                     // Jacoby rule (money games only)
    bool beaver = false;                     // Beaver rule (money games only)
    int max_cube_value = 0;                  // 0 = unlimited, >0 = cap (1 = cubeless)
    // If >= 0, replaces the cube efficiency of CONTACT positions (races keep
    // their pip-based value), unlike cube_x_override, which replaces both.
    // The Python analyzer sets it per evaluation depth for money cube
    // analysis (the 1-ply Janowski leaf otherwise over-doubles at 1-ply and
    // 2-ply). Default -1 keeps every C++ caller on cube_efficiency().
    float contact_x = -1.0f;
    // With contact_x set: the contact cube life rises by this much per pip
    // of the AVERAGE pip count above CONTACT_X_PIP_PIVOT (see
    // contact_cube_x()). 0 keeps contact_x flat. The average makes it the
    // same from either side, as the race formula in cube_efficiency() does.
    float contact_x_pip_slope = 0.0f;
    Gammonless gammonless = Gammonless::Off;

    bool singles_only() const { return gammonless != Gammonless::Off; }
    bool is_money() const { return match.is_money(); }

    // Is Jacoby rule currently active? Only when: money game + Jacoby enabled +
    // cube has never been turned (centered). Once the cube is turned, gammons count.
    bool jacoby_active() const {
        return !singles_only() && jacoby && is_money() && owner == CubeOwner::CENTERED;
    }
};

// Flip cube ownership (PLAYER <-> OPPONENT, CENTERED stays).
// Used when flipping the board perspective after a half-move.
inline CubeOwner flip_owner(CubeOwner o) {
    if (o == CubeOwner::PLAYER) return CubeOwner::OPPONENT;
    if (o == CubeOwner::OPPONENT) return CubeOwner::PLAYER;
    return CubeOwner::CENTERED;
}

// Flip a CubeInfo to the opponent's perspective.
// PLAYER ↔ OPPONENT, CENTERED stays. Match away values swapped.
inline CubeInfo flip_cube_perspective(const CubeInfo& cube) {
    CubeInfo opp;
    opp.cube_value = cube.cube_value;
    opp.owner = flip_owner(cube.owner);
    opp.match = cube.match.flip();
    opp.cube_x_override = cube.cube_x_override;
    opp.jacoby = cube.jacoby;
    opp.beaver = cube.beaver;
    opp.max_cube_value = cube.max_cube_value;
    opp.contact_x = cube.contact_x;
    opp.contact_x_pip_slope = cube.contact_x_pip_slope;
    opp.gammonless = cube.gammonless;
    return opp;
}

// Can the player on roll legally double?
inline bool can_double(const CubeInfo& ci) {
    if (ci.cube_value < 1 || ci.cube_value > (1 << 27))
        return false;
    // Doubling would exceed max_cube_value (max_cube_value=1 means cubeless)
    if (ci.max_cube_value > 0 && ci.cube_value > ci.max_cube_value / 2)
        return false;
    if (!ci.is_money()) {
        return can_double_match(ci.match.away1, ci.match.away2,
                                ci.cube_value, ci.owner, ci.match.is_crawford);
    }
    return ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER;
}

// True when losing at the current stake already costs the player on roll the
// match, as for the trailer after the Crawford game. Doubling then risks nothing.
inline bool loss_ends_match(const CubeInfo& ci) {
    return !ci.is_money() && ci.match.away2 <= ci.cube_value;
}

// A beaver would quadruple the cube in force before the offer.
inline bool can_beaver_after_double(const CubeInfo& ci) {
    return ci.is_money() && ci.beaver
        && ci.cube_value >= 1 && ci.cube_value <= (1 << 26)
        && (ci.max_cube_value == 0 || ci.cube_value <= ci.max_cube_value / 4);
}

// Upstream alias used by Stage 13 direct cubeful engine.
inline bool can_beaver(const CubeInfo& ci) {
    return can_beaver_after_double(ci);
}

// True when a beaver is legal (4*cv <= max_cube_value) AND the resulting 4*cv
// beaver cube is structurally dead (cannot be redoubled to 8*cv).
inline bool beaver_cube_is_dead(const CubeInfo& ci) {
    return can_beaver_after_double(ci)
        && ci.max_cube_value > 0
        && 4 * ci.cube_value > ci.max_cube_value / 2;
}

// True when the cube can never be turned again.
// Used to skip all cubeful overhead (Janowski, cubeful VR, cube checks).
// Typical use: max_cube_value=1 makes the entire game cubeless.
inline bool cube_is_dead(const CubeInfo& ci) {
    // STRUCTURAL cap only (max_cube_value=1 makes the whole game cubeless).
    //
    // Deliberately NOT match-aware. Widening this to cover match-dead cubes is
    // correct in principle but flips cube_active off in the rollout trial loop,
    // and is_match is derived from cube_active (rollout.cpp), so a match
    // position starts being treated with money conventions -- and it made a 2T
    // checker play on a match-dead cube 20x slower (0.59s -> 11.9s). The
    // match-aware rule lives in is_dead_cube_for_eval() below, which the
    // Janowski conversion and cube-efficiency skip both consult.
    return ci.max_cube_value > 0 && ci.cube_value > ci.max_cube_value / 2;
}

// True when no useful cube action is possible for either player in the current
// game (structural cap, Crawford, DMP, or any match-dead cube where no side
// with cube access can gain by doubling).
inline bool is_dead_cube_for_eval(const CubeInfo& cube) {
    if (cube_is_dead(cube)) return true;          // structural cap
    if (cube.is_money()) return false;
    if (cube.match.is_crawford) return true;
    // A cube can only be turned again by a player who BOTH may double it
    // (ownership) AND gains by doing so -- a player whose win at the current
    // cube value already takes the match gains nothing. Ownership matters:
    // with an owned cube only the owner can turn it, so the owner's away score
    // alone decides. Requiring BOTH away scores to be covered is correct only
    // for a CENTERED cube, and left e.g. 3-away/2-away with the cube on 2 owned
    // by the trailer looking live.
    const bool player_can_turn =
        (cube.owner == CubeOwner::CENTERED || cube.owner == CubeOwner::PLAYER)
        && cube.match.away1 > cube.cube_value;
    const bool opponent_can_turn =
        (cube.owner == CubeOwner::CENTERED || cube.owner == CubeOwner::OPPONENT)
        && cube.match.away2 > cube.cube_value;
    return !player_can_turn && !opponent_can_turn;
}

// True when post-Crawford automatic-double valuation applies (leader is 1-away,
// trailer is >1-away and may still turn the cube, and doubling fits max_cube_value).
inline bool is_post_crawford_auto_double(const CubeInfo& cube) {
    const MatchInfo& m = cube.match;
    if (cube.is_money() || m.is_crawford) return false;
    const bool player_trails = (m.away2 == 1 && m.away1 > 1);
    const bool opponent_trails = (m.away1 == 1 && m.away2 > 1);
    if (!player_trails && !opponent_trails) return false;

    const int cv = cube.cube_value;
    const int trailer_away = player_trails ? m.away1 : m.away2;
    const CubeOwner trailer_owns =
        player_trails ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
    if (cube.owner != CubeOwner::CENTERED && cube.owner != trailer_owns)
        return false;
    if (trailer_away <= cv) return false;
    if (cube.max_cube_value > 0 && cv > cube.max_cube_value / 2) return false;
    return true;
}

// True when cl2cf_raw() / cl2cf() actually consults its `cube_x` parameter.
// False for structurally dead cubes, match-dead cubes, Crawford, DMP, and
// post-Crawford auto-double cubes (where cl2cf_match short-circuits before
// Janowski interpolation).
inline bool cube_uses_efficiency(const CubeInfo& cube) {
    return !is_dead_cube_for_eval(cube) && !is_post_crawford_auto_double(cube);
}

// Compute W (average win value) and L (average loss value) from cubeless probs.
// W = 1 + (P(gw) + P(bw)) / P(win)
// L = 1 + (P(gl) + P(bl)) / (1 - P(win))
// Edge cases: if P(win)=0, W=1; if P(win)=1, L=1.
void compute_WL(const std::array<float, NUM_OUTPUTS>& probs, float& W, float& L);

// Live cube equity (piecewise linear, depends on cube ownership).
// Returns equity normalized to cube value 1.
[[nodiscard]] float money_live(float W, float L, float p_win, CubeOwner owner,
                               bool jacoby = false);

// Epsilon within which two candidate selection values count as TIED for
// move-selection purposes. See pick_best_with_tiebreak().
inline constexpr float MOVE_TIE_EPSILON = 1e-6f;

// Choose the best candidate index given per-candidate selection `values`
// (higher is better) and their cubeless probability vectors, breaking ties on
// money cubeless equity.
//
// WHY. The selection value can be genuinely flat across every legal move: at
// 3-away/2-away with the cube on 2, a single, a gammon and a backgammon all
// simply lose the match, so all 105 moves of a 5-5 came out at EXACTLY the
// same equity (measured spread 0.000000). Selection was then arbitrary and the
// engine happily left checkers in the opponent's home board, reporting a 3.57%
// backgammon loss for a position whose true value is 0% -- the unlimited game,
// where the same position has a real 0.12 equity spread, gets it right. Where
// the primary value cannot distinguish two moves, prefer the one that is
// better on raw cubeless merit; it costs nothing and it is what a human does.
//
// This does NOT change any reported equity -- only which of several
// equal-equity moves is picked, so attributed error (and therefore PR) is
// unchanged.
//
// Deterministic and order-independent: the maximum is found first, so the
// result never depends on candidate ordering (a running-best comparison with
// an epsilon would).
//
// PERSPECTIVE: this MAXIMISES, so `values` and `probs` must both be in the
// MOVER's perspective. Some rankings (the N-ply cubeful rescore in
// multipy.cpp) hold opponent-POV values and argmin them; applying this
// helper there unchanged would select the WORST move in every flat
// position. Rank the mover's own post-move probs instead.
//
// VR CONTRACT: rollout variance reduction requires the move the trial PLAYS
// and the move the VR MEAN assumes to be selected by an IDENTICAL rule. Any
// site that adopts this tie-break must be reachable from both, or luck stops
// having zero mean and every rolled-out probability is biased.
[[nodiscard]] inline int pick_best_with_tiebreak(const float* values,
                                                 const std::array<float, NUM_OUTPUTS>* probs,
                                                 int n)
{
    if (n <= 0) return 0;
    float best_v = values[0];
    for (int i = 1; i < n; ++i) {
        if (values[i] > best_v) best_v = values[i];
    }
    int best = 0;
    float best_cl = -1e30f;
    for (int i = 0; i < n; ++i) {
        if (values[i] < best_v - MOVE_TIE_EPSILON) continue;
        const float cl = cubeless_equity(probs[i]);
        if (cl > best_cl) { best_cl = cl; best = i; }
    }
    return best;
}

// Cubeless value of a position expressed in the units the cubeful evaluation
// carries: EQUITY for money, MWC for match play. The N-ply cubeful recursion
// works entirely in MWC space for match (cl2cf_match returns MWC), so a dead
// cube that short-circuits the Janowski interpolation must insert a cubeless
// MWC there -- inserting money equity silently corrupts the result once it is
// normalised (observed: a 2-ply match ND of +10.43 where +0.31 was correct).
// Money behaviour is exactly cubeless_equity(), unchanged.
[[nodiscard]] inline float cubeless_value(const std::array<float, NUM_OUTPUTS>& probs,
                                          const CubeInfo& ci) {
    if (ci.is_money()) return cubeless_equity(probs);
    return cubeless_mwc(probs, ci.match.away1, ci.match.away2,
                        ci.cube_value, ci.match.is_crawford);
}

// Value of a finished game in the same units. Gammons do not count while the
// Jacoby rule is active and the cube is live.
[[nodiscard]] inline float terminal_value(const std::array<float, NUM_OUTPUTS>& probs,
                                          const CubeInfo& ci) {
    if (!cube_is_dead(ci) && ci.jacoby_active()) return 2.0f * probs[0] - 1.0f;
    return cubeless_value(probs, ci);
}

// Cubeless-to-cubeful conversion (Janowski interpolation).
// E_cubeful = E_dead * (1 - x) + E_live * x
// Returns cubeful equity normalized to cube value 1.
[[nodiscard]] float cl2cf_money(const std::array<float, NUM_OUTPUTS>& probs,
                                CubeOwner owner, float cube_x);

// Jacoby-aware overload: when jacoby_active, gammons/backgammons are zeroed
// (W=1, L=1, dead-cube equity = 2*P(win)-1).
[[nodiscard]] float cl2cf_money(const std::array<float, NUM_OUTPUTS>& probs,
                                CubeOwner owner, float cube_x, bool jacoby_active);

// Gammonless unlimited cubeful no-double value from dead-cube DMP equity.
[[nodiscard]] float gammonless_no_double(float dead, const CubeInfo& ci);

// Cube efficiency (Janowski cube life index x) for a position.
// Single canonical entry point for all cube life index calculations.
// The 5 cubeless probabilities are passed in as well as is_race and both pip
// counts, so a future ML-based formula can replace the current simple logic
// without needing further call-site changes.
//
// Current implementation:
//   Contact/crashed:  0.68 (probs ignored)
//   Race:             clamp(0.55 + 0.00125 * avg_pips, 0.6, 0.7) (probs ignored)
[[nodiscard]] float cube_efficiency(
    const std::array<float, NUM_OUTPUTS>& probs,
    bool is_race_pos,
    int player_pips,
    int opponent_pips);

// Average pip count at which contact_cube_x() returns contact_x itself.
constexpr float CONTACT_X_PIP_PIVOT = 120.0f;

// Contact cube life under `cube` (contact_x must be set):
// clamp(contact_x + contact_x_pip_slope * (avg_pips - CONTACT_X_PIP_PIVOT),
// 0.5, 1.0). The clamp is a guard; fitted slopes stay well inside it.
[[nodiscard]] float contact_cube_x(const CubeInfo& cube, int player_pips, int opponent_pips);

// Cube efficiency for a position under `cube`: cube_x_override if set, else
// cube_efficiency(), with cube.contact_x replacing it for contact positions.
[[nodiscard]] float resolve_cube_x(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    bool is_race_pos,
    int player_pips,
    int opponent_pips);

// ---------------------------------------------------------------------------
// Match play cubeful evaluation (Janowski in MWC space)
// ---------------------------------------------------------------------------

// Live-cube cash points for match play (GNUbg GetPoints recursion).
// Works from the highest cube level where both players can survive a recube
// (nDead) back down to `cv`, handling dead-cube and live-cube branches and
// automatic redoubles per the MET. Gammon/backgammon ratios are from the
// player's perspective (rG0/rBG0 for player wins, rG1/rBG1 for player losses).
// Returns via out parameters the live-cube cash points in each player's own
// P(win) space:
//   player_cp = above this P(win), opponent would pass the player's double
//   opp_cp    = above opponent's P(win) = 1 - p, opponent would cash by doubling
// Player's live-cube take point (their own P(win) threshold below which they
// pass an opponent's double) = 1 - opp_cp.
void get_match_points(
    int away1, int away2, int cv, bool craw,
    float rG0, float rBG0,        // gammon/bg ratios for player's wins
    float rG1, float rBG1,        // gammon/bg ratios for player's losses
    float& player_cp,             // out: player's cash point
    float& opp_cp,                // out: opponent's cash point
    int max_cube_value = 0);      // 0 = unlimited, >0 = structural cap

// Cubeless-to-cubeful for match play (returns MWC).
// Uses Janowski interpolation in MWC space with MET-based anchor points.
// Three internal variants by ownership (centered/owned/unavailable).
[[nodiscard]] float cl2cf_match(const std::array<float, NUM_OUTPUTS>& probs,
                                const CubeInfo& cube, float cube_x);

// Unified cubeless-to-cubeful in raw engine units, respecting cube_is_dead:
//   - Money game: cubeful equity normalized to cube=1 (cubeless equity if dead)
//   - Match play: cubeful MWC (cubeless MWC if dead)
[[nodiscard]] float cl2cf_raw(const std::array<float, NUM_OUTPUTS>& probs,
                              const CubeInfo& cube, float cube_x);

// Unified cubeless-to-cubeful: dispatches via cl2cf_raw().
// For money game: returns cubeful equity.
// For match play: returns cubeful equity (MWC converted to equity via mwc2eq).
[[nodiscard]] float cl2cf(const std::array<float, NUM_OUTPUTS>& probs,
                          const CubeInfo& cube, float cube_x);

// Result of a cube decision analysis.
struct [[nodiscard]] CubeDecision {
    float equity_nd;      // No Double equity (normalized to cube=1)
    float equity_dt;      // Double/Take equity (or Double/Beaver if is_beaver)
    float equity_dp;      // Double/Pass equity (+1.0 for money, MET-based for match)
    bool should_double;   // True if doubling is correct
    bool should_take;     // True if opponent should take (vs pass/beaver counts as take)
    float optimal_equity; // Cubeful equity after optimal play by both sides
    bool is_beaver = false; // True if opponent would beaver (DT field = DB equity)
    float equity_dt_unbeavered = 0.0f; // Plain Double/Take equity (equals equity_dt when !is_beaver)
};

// ---------------------------------------------------------------------------
// 2-ply detail structures for cube decision analysis
// ---------------------------------------------------------------------------

// Detail for a single opponent roll within the 2-ply detail view.
struct OpponentRollDetail {
    int die1, die2;
    Board post_move_board;    // Player's perspective (original player, not opponent)
    float cubeful_equity;     // Player's perspective, per-initial-cube
    // Cubeless probabilities [W, Gw, Bw, Gl, Bl] in the original player's
    // perspective, averaged over the same N-ply paths as cubeful_equity.
    std::array<float, NUM_OUTPUTS> probs{};
};

// Detail for a single player roll within the 2-ply detail view.
struct PlayerRollDetail {
    int die1, die2;
    Board post_move_board;    // Player's perspective
    float cubeful_equity;     // Player's perspective, per-initial-cube,
                              // incorporates opponent's optimal cube decision
    // Cubeless probabilities [W, Gw, Bw, Gl, Bl] in the player's perspective,
    // averaged along the checker plays used by the cube search.
    std::array<float, NUM_OUTPUTS> probs{};
    bool is_terminal = false; // Player's move ended the game (no opponent rolls)
    bool opponent_dp = false; // Opponent has Double/Pass (game over, no opponent rolls)
    std::vector<OpponentRollDetail> opponent_rolls; // 21 entries (empty if terminal/DP)
};

// Per-roll details for the first two turns of a cube decision analysis.
// Two sections: ND (No Double) and DT (Double/Take) scenarios.
struct TwoPlyDetails {
    std::vector<PlayerRollDetail> nd_player_rolls; // ND scenario: 21 entries
    std::vector<PlayerRollDetail> dt_player_rolls; // DT scenario: 21 entries
};

// Compute a CubeDecision from raw ND and DT values.
//
// Convention for raw inputs:
//   - Money play: nd_raw is cubeful equity per current cube. dt_raw is either
//     cubeful equity per *doubled* cube (dt_is_basis_scaled == false, as
//     produced by cl2cf_money / cubeful_eval_recursive, multiplied by 2 here)
//     or already scaled to current-cube units (dt_is_basis_scaled == true, as
//     produced by cubeful_cube_decision rollouts). When beaver_raw is non-null
//     (capped dead-beaver 4*cv branch), it follows the same convention: per
//     4*cv cube when dt_is_basis_scaled == false (multiplied by 4 here), or
//     already in current-cube units when dt_is_basis_scaled == true.
//   - Match play: nd_raw and dt_raw are both MWC values (dt_is_basis_scaled is
//     ignored). The decision is made in MWC space (including post-Crawford
//     auto-double) and all reported equities are normalized via mwc2eq at
//     cube.cube_value.
CubeDecision decision_from_raw_equities(
    const CubeInfo& cube,
    float nd_raw,
    float dt_raw,
    bool dt_is_basis_scaled = false,
    const float* beaver_raw = nullptr);

// Scale a standard error in MWC space to equity space by the local slope of
// mwc2eq around `mean_mwc`. mwc2eq is piecewise linear, so a small numerical
// derivative is exact within the active segment.
[[nodiscard]] float mwc_se_to_eq_se(float mwc_se, float mean_mwc,
                                    int away1, int away2, int cube_value,
                                    bool is_crawford);

// Per-cube 1-ply cubeful candidate filter, unioned across `cubes`.
// Evaluates 1-ply probabilities for all `candidates` via `filter_strategy`
// (clamped to each candidate board), ranks candidates per cube by `cl2cf`
// (breaking exact ties on `cubeless_equity`), keeps up to `max_moves` within
// `threshold` of each cube's best, and returns the deduplicated survivor
// indices. If `probs_out` is non-null, fills it with the clamped per-candidate
// probabilities.
[[nodiscard]] std::vector<int> filter_candidates_cubeful_1ply(
    const Strategy& filter_strategy,
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    const CubeInfo* cubes,
    int n_cubes,
    float cube_x,
    int max_moves,
    float threshold,
    std::vector<std::array<float, NUM_OUTPUTS>>* probs_out = nullptr);

// Compute cube decision for a pre-roll position (1-ply / raw NN).
// `probs` are cubeless pre-roll probabilities from the player's perspective.
// Uses Janowski interpolation with the given cube efficiency.
CubeDecision cube_decision_1ply(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x);

// Convenience: compute cube decision using auto-detected cube efficiency.
CubeDecision cube_decision_1ply(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    const Board& board,
    bool is_race_pos);

// ---------------------------------------------------------------------------
// N-ply cubeful evaluation
// ---------------------------------------------------------------------------

// Compute cubeful equity for a pre-roll position at N-ply depth (money game).
// The position is from the player-on-roll's perspective (before rolling).
// Cube efficiency x is only used at 1-ply leaves (Janowski).
// At internal nodes, cube decisions emerge naturally from recursion.
//
// `owner` is from the player-on-roll's perspective:
//   PLAYER   = the player on roll owns the cube
//   OPPONENT = the opponent owns the cube
//   CENTERED = cube is in the center
//
// Returns cubeful equity normalized to cube value 1.
//
// Checker play uses cubeless evaluation (negligible impact on move selection).
[[nodiscard]] float cubeful_equity_nply(
    const Board& board,           // pre-roll, player's perspective
    CubeOwner owner,              // cube ownership from player's perspective
    const Strategy& strategy,     // cubeless base strategy
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr);

// Compute cubeful equity for a pre-roll position at N-ply depth (money or match).
// Uses full CubeInfo including match state. For money game, dispatches to
// the CubeOwner overload. For match play, works in MWC space internally
// and returns cubeful equity (MWC converted via mwc2eq).
[[nodiscard]] float cubeful_equity_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr);

// Returns post-roll probabilities from the N-ply CUBE-AWARE tree, in the
// player-on-roll's perspective at `board`. Mirrors `cubeful_equity_nply` (CubeInfo
// overload) but accumulates probs from the same tree — interior move picks use
// 1-ply cubeful equity against `cube` (shared-cube MVP), so the returned probs
// reflect match-aware play throughout, unlike `evaluate_probs_nply` which uses
// cubeless interior picks.
[[nodiscard]] std::array<float, NUM_OUTPUTS> cubeful_probs_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr);

// Returns BOTH post-roll probabilities AND cubeful equity from a single
// traversal of the N-ply CUBE-AWARE tree. Same probs as `cubeful_probs_nply`,
// same equity as `cubeful_equity_nply` (CubeInfo overload). Use this when the
// caller wants both (e.g. per-candidate checker play analytics) to avoid two
// independent tree traversals.
struct [[nodiscard]] CubefulProbsAndEquity {
    std::array<float, NUM_OUTPUTS> probs;
    float equity;
};

CubefulProbsAndEquity cubeful_probs_and_equity_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    const Board* root_board = nullptr,   // root routing: the decision's pre-move board
    const std::function<void()>& check_budget = {});

// Evaluate several post-move checker endpoints under the same cube and root
// position, sharing 2-ply subtrees across concurrent 4-ply endpoints and
// splitting 21 rolls cooperatively when enough threads are available.
[[nodiscard]] std::vector<CubefulProbsAndEquity> cubeful_checker_endpoints_nply(
    const Board& before,
    const std::vector<Board>& endpoints,
    const CubeInfo& cube,
    const Strategy& strategy,
    int plies,
    int threads,
    const std::function<void()>& check_budget = {});

// Tuning for the optional deep-node PubEval shortlist.
struct EvalOptions {
    int deep_prefilter_threshold = 16;
    int deep_prefilter_keep = 14;
};

// Batched version: evaluate cubeful equity for the SAME board at N-ply depth
// against MULTIPLE cube states simultaneously. Returns one equity per cube
// state in `out`, in the same order as `cubes`.
//
// This is the key optimization for rollout truncation with two cube branches
// (ND and DT): the cubeful recursion shares move selection, cubeless NN
// evaluations and recursive tree traversal across cube states -- only the
// Janowski leaf conversions and the cube-decision collapses at internal nodes
// differ per state. Result is numerically equivalent to calling the single-
// cube `cubeful_equity_nply` once per state, but typically ~Nx faster when
// there are N cube states sharing the same tree.
//
// All cubes must be the same flavor (all money OR all match, and if match
// the same away1/away2/is_crawford). In practice the rollout's ND and DT
// branches satisfy this by construction.
//
// The returned values are equities (money game) or equities-via-mwc2eq
// (match play), matching the single-cube overload's return semantics.
// probs_out: when non-null, receives the tree's cubeless pre-roll probs in
// the player-on-roll's perspective (same convention as cubeful_probs_nply),
// accumulated through the same traversal — no extra tree walk.
//
// deep_prefilter: when true, nodes strictly below the entry ply prune
// candidates to the PubEval-top-14 before NN evaluation. Used by
// rollout-internal evaluations (truncation, in-trial cube decisions, cubeful
// move rescoring), where the slight per-call shift averages out over hundreds
// of trials. Standalone deterministic N-ply analytics leave it off.
void cubeful_equity_nply_multi(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    float* out,                              // size n_cubes
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    bool fTop = false,                       // true: caller already built ND+DT pairs
    std::array<float, NUM_OUTPUTS>* probs_out = nullptr,
    bool deep_prefilter = false,
    const Board* root_board = nullptr,   // root routing: the decision's pre-move board
    EvalOptions options = {},
    const std::function<void()>& check_budget = {});

// Batched cube decision: evaluate cube decisions for multiple branches that
// share the same board.  For each input cube in `cubes`, this is exactly
// equivalent to calling `cube_decision_nply` individually.  Internally all
// branches are processed in a single recursion with cci = 2 * n_cubes and
// fTop = true, so move selection and the cubeless NN evaluations are shared
// across all branches.  Writes N CubeDecision results into `out`.
// deep_prefilter: see cubeful_equity_nply_multi.
void cube_decision_nply_multi(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    CubeDecision* out,                       // size n_cubes
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    bool deep_prefilter = false,
    const std::function<void()>& check_budget = {},
    EvalOptions options = {});

// Compute full cube decision at N-ply depth.
// `board` is pre-roll from the player's perspective.
// Returns CubeDecision with ND/DT/DP equities and optimal play decisions.
// move_filter: optional cheap strategy (e.g. PubEval) for pre-filtering candidates
// in move selection before evaluating survivors with the full strategy.
// probs_out: optional pre-roll cubeless probabilities averaged along the
// checker plays of the decision's own tree (the bearoff DB's exact
// probabilities when `strategy` wraps a database that covers the position).
CubeDecision cube_decision_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    const std::function<void()>& check_budget = {},
    std::array<float, NUM_OUTPUTS>* probs_out = nullptr);

// Compute full cube decision at N-ply depth, with per-roll details for the
// first two turns (player + opponent) under the No Double scenario.
// Requires n_plies >= 2. Populates `details` with 21 player-roll entries; at
// 3-ply and above each has 21 opponent-roll entries (unless terminal or
// opponent D/P). Both the details and probs_out come from the decision tree.
// All equities are per-initial-cube, from the player's perspective.
CubeDecision cube_decision_nply_with_details(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter,
    int n_threads,
    TwoPlyDetails& details,
    const Strategy* move_filter = nullptr,
    const std::function<void()>& check_budget = {},
    std::array<float, NUM_OUTPUTS>* probs_out = nullptr);

// Clear this thread's cubeful evaluation cache (the per-thread,
// cube-state-keyed memoization table used by the N-ply cubeful engine).
// Entries persist across calls on a thread; call this before reusing a
// thread for an unrelated evaluation batch (rollout dispatch does this for
// each worker at the start of every rollout).
void clear_cubeful_eval_cache();

// Fingerprint of a cube-state array. Used for the cubeful evaluation cache
// keys and for validating shared cube-decision caches across rollout trials.
uint64_t cube_state_fingerprint(const CubeInfo* cubes, int n);

} // namespace bgbot
