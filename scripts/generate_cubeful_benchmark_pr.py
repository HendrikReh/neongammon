# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""
Generate Cubeful Benchmark PR data: simulate money games with cube decisions,
collect both checker-play and cube decision positions, prepare for rollout.

The Cubeful Benchmark PR measures both:
1. Checker-play decisions (same as existing PR)
2. Cube decisions (double/no-double and take/pass)

Game simulation:
- Both players use the selected model's 1-ply strategy for checker play
- Cube decisions use 1-ply Janowski (evaluate_cube_decision_unified)
- First move: both roll one die, higher die goes first with that roll
- Every subsequent turn: player considers doubling before rolling

Cube decision filtering (XG-style):
- Include if |ND - min(DT, DP)| < 0.200 (non-trivial)
- Exclude obvious no-doubles and too-good-to-double positions

Rollout needs:
- Checker-play: post-move board rollouts (cubeless), same as existing
- Cube decisions: pre-roll board rollouts (cubeless probs), then Janowski conversion

Usage:
  python scripts/generate_cubeful_benchmark_pr.py [--n-games 200] [--seed 42]

The rollouts themselves came from a cloud script that is only in git history.
"""

import argparse
import json
from collections import Counter

import repo_paths  # noqa: F401  (sets sys.path)
import bgbot_cpp
from neongammon import STARTING_BOARD

from benchmark_pr_common import (
    CUBEFUL_BENCHMARK_DIR, FILTER_MAX_MOVES, FILTER_THRESHOLD, LOGS_DIR, TRIVIAL_THRESHOLD,
    add_model_arg, create_base_strategy, cube_owner_for, is_game_over, load_weights, log,
    play_checkers, roll_dice, simulate_games_parallel, tag_game, unique_candidates)

# Cube decisions with |ND - optimal_action| >= this are trivial (excluded)
CUBE_TRIVIAL_THRESHOLD = 0.200


def count_result(board):
    """Return game result from perspective of the player who just won.
    The board is from the loser's perspective (player on roll lost).
    Returns (points, is_gammon, is_backgammon).
    Loser is the player on roll. Check if loser has borne off any,
    and if they have checkers in opponent's home or on bar."""
    # Player on roll is the loser - check their checkers
    loser_borne_off = 15
    loser_on_bar = board[25]
    loser_in_opp_home = 0  # loser's checkers in winner's home (points 1-6 from winner = 19-24 for loser)

    loser_borne_off -= loser_on_bar
    for i in range(1, 25):
        if board[i] > 0:
            loser_borne_off -= board[i]
            if i >= 19:  # loser's checkers in opponent's home board
                loser_in_opp_home += board[i]

    if loser_borne_off == 0:
        # Gammon or backgammon
        if loser_on_bar > 0 or loser_in_opp_home > 0:
            return 3  # backgammon
        else:
            return 2  # gammon
    return 1  # single


def simulate_game(strategy, weights, rng, max_turns=300):
    """
    Simulate one money game with cube decisions.

    Returns (checker_decisions, cube_decisions, total_turns, game_result).
    game_result: dict with 'winner' (0 or 1), 'points' (1/2/3), 'cube_value',
                 'resigned' (bool), 'double_passed' (bool).
    """
    board = list(STARTING_BOARD)
    checker_decisions = []
    cube_decisions = []
    cube_value = 1
    cube_owner = 'centered'  # 'centered', 'player0', 'player1'

    def result(winner, points, double_passed=False):
        return {
            'winner': winner,
            'points': points,
            'cube_value': cube_value,
            'resigned': False,
            'double_passed': double_passed,
        }

    # Opening roll: both roll one die, higher goes first
    d1 = d2 = 0
    while d1 == d2:
        d1 = rng.randint(1, 6)
        d2 = rng.randint(1, 6)
    player = 0 if d1 > d2 else 1
    dice = (max(d1, d2), min(d1, d2))

    for turn in range(max_turns):
        if is_game_over(board):
            # Previous player won
            points = count_result(board) * cube_value
            return checker_decisions, cube_decisions, turn, result(1 - player, points)

        if turn > 0:  # no cube on the opening move
            if cube_owner in ('centered', f'player{player}'):
                cube = bgbot_cpp.evaluate_cube_decision_unified(
                    board, cube_value, cube_owner_for(cube_owner, player),
                    weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
                    strategy=strategy)
                equity_nd, equity_dt, equity_dp = (
                    cube['equity_nd'], cube['equity_dt'], cube['equity_dp'])
                decision = {
                    'board': list(board),
                    'cube_value': cube_value,
                    'cube_owner': cube_owner,
                    'player': player,
                    'turn': turn,
                    'equity_nd': equity_nd,
                    'equity_dt': equity_dt,
                    'equity_dp': equity_dp,
                    'should_double': cube['should_double'],
                    'should_take': cube['should_take'],
                    'probs': list(cube['probs']),
                    'cubeless_equity': cube['cubeless_equity'],
                    'cube_x': cube['cube_x'],
                    'is_race': cube['is_race'],
                    'decision_type': 'double',  # roller's decision
                }
                if abs(equity_nd - min(equity_dt, equity_dp)) < CUBE_TRIVIAL_THRESHOLD:
                    cube_decisions.append(decision)

                if cube['should_double']:
                    if not cube['should_take']:
                        return (checker_decisions, cube_decisions, turn,
                                result(player, cube_value, double_passed=True))
                    if abs(equity_dt - equity_dp) < CUBE_TRIVIAL_THRESHOLD:
                        # The opponent's decision, with the cube as it was before the double
                        cube_decisions.append(
                            {**decision, 'player': 1 - player, 'decision_type': 'take'})
                    cube_value *= 2
                    cube_owner = f'player{1 - player}'

            dice = roll_dice(rng)

        board, decision = play_checkers(strategy, board, dice, 'candidate_equities_1ply')
        if decision is not None:
            checker_decisions.append({
                **decision, 'turn': turn, 'player': player,
                'cube_value': cube_value, 'cube_owner': cube_owner})
        player = 1 - player

    # Max turns reached
    return checker_decisions, cube_decisions, max_turns, result(-1, 0)


def main():
    parser = argparse.ArgumentParser(description='Generate Cubeful Benchmark PR data')
    parser.add_argument('--n-games', type=int, default=200,
                        help='Number of games to simulate (default: 200)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--sim-workers', type=int, default=4,
                        help='Parallel workers for game simulation')
    add_model_arg(parser)
    args = parser.parse_args()

    weights = load_weights(args)

    CUBEFUL_BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)

    log_file = LOGS_DIR / 'cubeful_benchmark_pr_generation.log'
    decisions_file = CUBEFUL_BENCHMARK_DIR / 'decisions.json'

    bgbot_cpp.init_escape_tables()
    strategy = create_base_strategy(weights)

    log(log_file, f"=== Cubeful Benchmark PR Generation ({args.model}) ===")
    log(log_file, f"Games: {args.n_games}, Seed: {args.seed}")

    # Simulate games
    log(log_file, f"Simulating {args.n_games} games with cube decisions "
        f"({args.sim_workers} workers)...")

    games, sim_elapsed = simulate_games_parallel(
        lambda: lambda rng: simulate_game(strategy, weights, rng),
        args.n_games, args.seed, args.sim_workers)
    checker_decisions = []
    cube_decisions = []
    for i, (checker, cube, _, _) in enumerate(games):
        checker_decisions += tag_game(checker, i)
        cube_decisions += tag_game(cube, i)
    n_turns = sum(turns for _, _, turns, _ in games)
    game_results = [game_result for *_, game_result in games]

    # Game statistics
    n_games = args.n_games
    n_double_pass = sum(1 for g in game_results if g['double_passed'])
    n_completed = sum(1 for g in game_results if g['winner'] >= 0)
    avg_cube = sum(g['cube_value'] for g in game_results) / len(game_results)
    cube_dist = Counter(g['cube_value'] for g in game_results)

    # Cube decision type breakdown
    n_by_type = Counter(d['decision_type'] for d in cube_decisions)

    log(log_file, f"Simulation complete: {n_games} games, {n_turns} turns in {sim_elapsed:.0f}s")
    log(log_file, f"  Completed games: {n_completed}/{n_games}")
    log(log_file, f"  Double/Pass endings: {n_double_pass}")
    log(log_file, f"  Avg cube value: {avg_cube:.2f}")
    log(log_file, f"  Cube distribution: {dict(sorted(cube_dist.items()))}")
    log(log_file, f"  Checker-play decisions: {len(checker_decisions)}")
    log(log_file, f"  Cube decisions: {len(cube_decisions)} "
        f"({n_by_type['double']} double, {n_by_type['take']} take)")
    log(log_file, f"  Avg turns/game: {n_turns/n_games:.1f}")

    # Cube decisions need the flipped board: its rollout gives the opponent's
    # post-move probs, and inverting them gives our cubeless pre-roll probs.
    checker_positions = set(unique_candidates(checker_decisions))
    cube_positions = {tuple(bgbot_cpp.flip_board(d['board'])) for d in cube_decisions}

    log(log_file, f"  Unique checker-play positions: {len(checker_positions)}")
    log(log_file, f"  Unique cube positions (flipped pre-roll): {len(cube_positions)}")
    log(log_file, f"  Overlap: {len(checker_positions & cube_positions)}")
    log(log_file, f"  Total unique positions to rollout: "
        f"{len(checker_positions | cube_positions)}")

    # Save decisions
    save_data = {
        'n_games': n_games,
        'n_turns': n_turns,
        'seed': args.seed,
        'filter_max_moves': FILTER_MAX_MOVES,
        'filter_threshold': FILTER_THRESHOLD,
        'trivial_threshold': TRIVIAL_THRESHOLD,
        'cube_trivial_threshold': CUBE_TRIVIAL_THRESHOLD,
        'checker_decisions': checker_decisions,
        'cube_decisions': cube_decisions,
        'game_results': game_results,
    }

    with open(decisions_file, 'w') as f:
        json.dump(save_data, f)

    file_size_mb = decisions_file.stat().st_size / (1024 * 1024)
    log(log_file, f"  Saved decisions to {decisions_file} ({file_size_mb:.1f} MB)")


if __name__ == '__main__':
    main()
