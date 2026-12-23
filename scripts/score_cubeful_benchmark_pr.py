# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""
Score a strategy against the Cubeful Benchmark PR data.

Scores both:
1. Checker-play decisions: strategy picks best move, error = best_rollout_eq - chosen_rollout_eq
2. Cube decisions: strategy's cube action vs rollout-derived cubeful equities

For cube decisions:
- Load rollout probs for the flipped pre-roll board
- Invert probs to get cubeless pre-roll probabilities
- Apply Janowski conversion to get ND/DT/DP cubeful equities
- Score: error based on whether strategy makes correct double/take decision
  and the equity difference from optimal play

Cubeful PR = mean(all_errors) * 500

Usage:
  python scripts/score_cubeful_benchmark_pr.py                # Score production model at 1-ply
  python scripts/score_cubeful_benchmark_pr.py --plies 2      # Score at 2-ply
  python scripts/score_cubeful_benchmark_pr.py --checker-only  # Checker-play only
  python scripts/score_cubeful_benchmark_pr.py --cube-only     # Cube only
"""

import argparse
import time

import repo_paths  # noqa: F401  (sets sys.path)
import bgbot_cpp

from benchmark_common import GAME_PLANS
from benchmark_pr_common import (
    CUBEFUL_BENCHMARK_DIR, FILTER_MAX_MOVES, FILTER_THRESHOLD, add_model_arg, attach_rollouts,
    create_base_strategy, cube_owner_for, format_per_plan, load_decisions, load_rollouts,
    load_weights, print_checker_result, score_checker_decisions)


def score_cube_decisions(cube_decisions, rollout_data, weights, base_strategy, n_plies=1):
    """Score cube decisions using rollout-derived reference equities.

    For each cube decision:
    1. Get rollout probs for the flipped pre-roll board (cubeless post-move probs)
    2. Invert to get cubeless pre-roll probs
    3. Apply Janowski to get reference ND/DT/DP equities
    4. Evaluate strategy's cube decision at the given ply depth
    5. If the action is wrong, compute its cost from the reference equities

    Returns dict with per-plan and overall statistics.
    """
    model = (weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list)
    n_missing = 0
    errors = []

    for dec in cube_decisions:
        board = dec['board']
        rollout_probs = rollout_data.get(tuple(bgbot_cpp.flip_board(board)), {}).get('probs')
        if rollout_probs is None:
            n_missing += 1
            continue

        # rollout gives post-move probs from the "flipped" player's perspective
        # invert_probs converts to current player's pre-roll perspective
        ref_probs = bgbot_cpp.invert_probs_py(rollout_probs)

        # Both decision types are evaluated from the doubler's perspective
        is_take = dec['decision_type'] == 'take'
        doubler = 1 - dec['player'] if is_take else dec['player']
        owner = cube_owner_for(dec['cube_owner'], doubler)
        cube_value = dec['cube_value']
        cube_x = bgbot_cpp.cube_efficiency(
            ref_probs, bgbot_cpp.is_race(board), *bgbot_cpp.pip_counts(board))
        ref = bgbot_cpp.cube_decision_1ply(ref_probs, cube_value, owner, cube_x)

        if n_plies == 1:
            own = bgbot_cpp.evaluate_cube_decision_unified(
                board, cube_value, owner, *model, strategy=base_strategy)
        else:
            own = bgbot_cpp.cube_decision_nply_unified(
                board, cube_value, owner, n_plies=n_plies,
                strategy_type=model[0], weight_paths=model[1], hidden_sizes=model[2],
                strategy=base_strategy)

        # A wrong action costs the difference between the reference equities
        if is_take:
            wrong = own['should_take'] != ref.should_take
            cost = abs(ref.equity_dt - ref.equity_dp)
        else:
            wrong = own['should_double'] != ref.should_double
            cost = abs(ref.equity_nd - min(ref.equity_dt, ref.equity_dp))

        errors.append({
            'error': cost if wrong else 0.0,
            'wrong': wrong,
            'decision_type': dec['decision_type'],
            'game_plan': bgbot_cpp.classify_game_plan(board),
            'cube_value': cube_value,
        })

    def pr_and_count(key=None, value=None):
        selected = [e['error'] for e in errors if key is None or e[key] == value]
        return (sum(selected) / len(selected) * 500 if selected else 0.0), len(selected)

    overall_pr, n_scored = pr_and_count()
    per_plan = {gp: pr_and_count('game_plan', gp) for gp in GAME_PLANS}
    return {
        'overall_pr': overall_pr,
        'n_scored': n_scored,
        'n_missing': n_missing,
        'wrong_decisions': sum(e['wrong'] for e in errors),
        'per_plan_pr': {gp: pr for gp, (pr, _) in per_plan.items()},
        'per_plan_n': {gp: n for gp, (_, n) in per_plan.items()},
        'per_type': {dt: pr_and_count('decision_type', dt) for dt in ('double', 'take')},
        'errors': sorted(errors, key=lambda x: -x['error']),
    }


def print_cube_result(label, result):
    """Print cube PR result."""
    n_scored = result['n_scored']
    if n_scored == 0:
        print(f"  {label}: No cube decisions could be scored!")
        return

    overall = result['overall_pr']
    wrong = result['wrong_decisions']
    n_missing = result['n_missing']

    print(f"  {label}: PR = {overall:.2f} "
          f"({n_scored} decisions, "
          f"{wrong} wrong, "
          f"{n_missing} missing rollout data)")

    # Per-type
    for dt, (pr, n) in result['per_type'].items():
        if n > 0:
            print(f"    {dt}: PR={pr:.2f} ({n} decisions)")

    print(f"    Per plan: {format_per_plan(result['per_plan_pr'], result['per_plan_n'])}")

    # Top 10 worst errors
    errors = result['errors']
    if errors and errors[0]['error'] > 0:
        print("    Top 10 worst cube errors:")
        for i, e in enumerate(errors[:10]):
            if e['error'] > 0:
                print(f"      {i+1}. error={e['error']*500:.2f} "
                      f"type={e['decision_type']} gp={e['game_plan']} "
                      f"cube={e['cube_value']}")


def main():
    parser = argparse.ArgumentParser(description='Score strategies on Cubeful Benchmark PR')
    add_model_arg(parser)
    parser.add_argument('--plies', type=int, default=1,
                        help='Ply depth for cube scoring (default: 1)')
    parser.add_argument('--checker-plies', type=int, default=None,
                        help='Ply depth for checker scoring (default: same as --plies)')
    parser.add_argument('--checker-only', action='store_true',
                        help='Score checker-play only')
    parser.add_argument('--cube-only', action='store_true',
                        help='Score cube decisions only')
    parser.add_argument('--threads', type=int, default=0,
                        help='Number of threads for checker scoring (0 = auto)')
    args = parser.parse_args()

    if args.checker_plies is None:
        args.checker_plies = args.plies

    bgbot_cpp.init_escape_tables()

    print("Loading cubeful benchmark data...")
    saved = load_decisions(CUBEFUL_BENCHMARK_DIR)
    checker_decisions = saved['checker_decisions']
    cube_decisions = saved['cube_decisions']
    rollout_data = load_rollouts(CUBEFUL_BENCHMARK_DIR)
    print(f"  {len(checker_decisions)} checker-play decisions")
    print(f"  {len(cube_decisions)} cube decisions")
    print(f"  {len(rollout_data)} rollout records")
    print(f"  Data from {saved['n_games']} games, {saved['n_turns']} turns")
    print()

    weights = load_weights(args)
    base_strategy = create_base_strategy(weights)

    checker_result = None
    cube_result = None

    # Score checker-play
    if not args.cube_only:
        prepared, n_missing = attach_rollouts(checker_decisions, rollout_data)
        if n_missing:
            print(f"  ({n_missing} checker decisions missing rollout data)")
        print(f"  {len(prepared)} scoreable checker-play decisions")

        if prepared:
            t0 = time.perf_counter()
            mp_strategy = None
            if args.checker_plies != 1:
                mp_strategy = bgbot_cpp.create_multipy_from_base(
                    base_strategy,
                    n_plies=args.checker_plies,
                    filter_max_moves=FILTER_MAX_MOVES,
                    filter_threshold=FILTER_THRESHOLD)
            checker_result = score_checker_decisions(
                prepared, base_strategy, mp_strategy, args.threads)
            print_checker_result(f"Checker-play ({args.checker_plies}-ply)", checker_result,
                                 time.perf_counter() - t0)
        print()

    # Score cube decisions
    if not args.checker_only:
        print(f"Scoring cube decisions at {args.plies}-ply...")
        t0 = time.perf_counter()
        cube_result = score_cube_decisions(
            cube_decisions, rollout_data, weights, base_strategy, n_plies=args.plies)
        elapsed = time.perf_counter() - t0
        print(f"  [{elapsed:.1f}s] ", end='')
        print_cube_result(f"Cube ({args.plies}-ply)", cube_result)
        print()

    # Combined PR
    if checker_result and cube_result:
        checker_n = checker_result['total_decisions']
        cube_n = cube_result['n_scored']
        if checker_n and cube_n:
            checker_total = checker_result['overall_pr']
            cube_total = cube_result['overall_pr']
            combined_n = checker_n + cube_n
            # Weighted by number of decisions
            combined_pr = (checker_total * checker_n + cube_total * cube_n) / combined_n
            print("=" * 60)
            print(f"Combined Cubeful PR: {combined_pr:.2f}")
            print(f"  Checker-play: PR={checker_total:.2f} ({checker_n} decisions)")
            print(f"  Cube:         PR={cube_total:.2f} ({cube_n} decisions)")
            print(f"  Total:        {combined_n} decisions")
            print("=" * 60)


if __name__ == '__main__':
    main()
