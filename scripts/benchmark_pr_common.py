# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Shared parts of the checker and cubeful Benchmark PR scripts.

Used by ``generate_benchmark_pr.py``, ``generate_cubeful_benchmark_pr.py``,
``score_benchmark_pr.py``, ``score_cubeful_benchmark_pr.py`` and
``score_benchmark_pr_gnubg.py``. The adaptive money and match benchmarks share
``benchmark_common.py`` instead.
"""

import concurrent.futures
import datetime
import json
import random
import sys
import time

from repo_paths import PROJECT_ROOT
import bgbot_cpp
from neongammon.weights import WeightConfig

from benchmark_common import GAME_PLANS

BENCHMARK_DIR = PROJECT_ROOT / 'data' / 'benchmark_pr'
CUBEFUL_BENCHMARK_DIR = PROJECT_ROOT / 'data' / 'benchmark_cubeful_pr'
LOGS_DIR = PROJECT_ROOT / 'logs'

# XG decision threshold: positions where best-worst equity < 0.001 are "trivial"
TRIVIAL_THRESHOLD = 0.001

# TINY filter for candidate selection
FILTER_MAX_MOVES = 5
FILTER_THRESHOLD = 0.08


def log(log_file, msg):
    """Print a line with a timestamp and append it to the log file."""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{timestamp}] {msg}"
    print(line, flush=True)
    with open(log_file, 'a') as f:
        f.write(line + '\n')


# --- Models ---


def add_model_arg(parser):
    """Add --model. The native calls in these scripts cannot run Stage 13."""
    WeightConfig.add_model_arg(parser, default="stage11r")


def load_weights(args):
    """Return the weights of --model, or exit if a file is missing."""
    weights = WeightConfig.from_args(args)
    try:
        weights.validate()
    except FileNotFoundError as exc:
        print(f"{exc}. Exiting.")
        sys.exit(1)
    return weights


def create_base_strategy(weights):
    return bgbot_cpp.create_strategy(
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list)


def cube_owner_for(owner, player):
    """Convert 'centered', 'player0' or 'player1' to the given player's view."""
    if owner == 'centered':
        return bgbot_cpp.CubeOwner.CENTERED
    if owner == f'player{player}':
        return bgbot_cpp.CubeOwner.PLAYER
    return bgbot_cpp.CubeOwner.OPPONENT


# --- Game simulation ---


def is_game_over(board):
    """Check if player on roll has borne off all 15 checkers."""
    return not any(n > 0 for n in board[1:])


def roll_dice(rng):
    d1 = rng.randint(1, 6)
    d2 = rng.randint(1, 6)
    return (max(d1, d2), min(d1, d2))


def filter_candidates(candidates, equities, chosen_idx):
    """
    Filter to top FILTER_MAX_MOVES candidates within FILTER_THRESHOLD of best,
    always including the chosen move. Returns (filtered_candidates, filtered_equities,
    new_chosen_idx).
    """
    threshold = max(equities) - FILTER_THRESHOLD
    kept = [i for i, eq in enumerate(equities) if eq >= threshold]
    kept.sort(key=lambda i: -equities[i])
    kept = kept[:FILTER_MAX_MOVES]
    if chosen_idx not in kept:
        kept.append(chosen_idx)
    return [candidates[i] for i in kept], [equities[i] for i in kept], kept.index(chosen_idx)


def play_checkers(strategy, board, dice, equities_key):
    """Play the strategy's best move.

    Returns (next_board, decision). next_board is flipped for the next player;
    decision is None for forced moves, dances and trivial positions.
    """
    candidates = bgbot_cpp.possible_moves(board, *dice)
    if len(candidates) <= 1:
        return bgbot_cpp.flip_board(candidates[0] if candidates else board), None

    equities = [strategy.evaluate_board(cand, board)['equity'] for cand in candidates]
    best_eq = max(equities)
    best_idx = equities.index(best_eq)
    decision = None
    if best_eq - min(equities) >= TRIVIAL_THRESHOLD:
        kept, kept_equities, chosen_idx = filter_candidates(candidates, equities, best_idx)
        decision = {
            'board': list(board),
            'dice': list(dice),
            'candidates': [list(c) for c in kept],
            equities_key: kept_equities,
            'chosen_idx': chosen_idx,
            'n_total_candidates': len(candidates),
        }
    return bgbot_cpp.flip_board(candidates[best_idx]), decision


def simulate_games_parallel(make_player, n_games, seed, n_workers):
    """Play games on several threads; the results are in game order.

    make_player() is called once per batch of games and returns the function
    that plays one game from its random generator.
    """
    master_rng = random.Random(seed)
    game_seeds = [master_rng.randint(0, 2**31) for _ in range(n_games)]

    def play_batch(seeds):
        play_game = make_player()
        return [play_game(random.Random(game_seed)) for game_seed in seeds]

    batch_size = max(1, n_games // n_workers)
    batches = [game_seeds[i:i + batch_size] for i in range(0, n_games, batch_size)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        games = [game for batch in executor.map(play_batch, batches) for game in batch]
    return games, time.perf_counter() - t0


def tag_game(decisions, game_idx):
    """Return the decisions with their game number added."""
    return [{**dec, 'game': game_idx} for dec in decisions]


# --- Saved decisions and rollouts ---


def load_decisions(benchmark_dir):
    """Load decisions.json, or exit if it has not been generated."""
    decisions_file = benchmark_dir / 'decisions.json'
    if not decisions_file.exists():
        print(f"ERROR: {decisions_file} not found. Generate the benchmark data first.")
        sys.exit(1)
    with decisions_file.open() as f:
        return json.load(f)


def load_rollouts(benchmark_dir):
    """Load the rollouts saved so far, keyed by post-move board."""
    rollout_file = benchmark_dir / 'rollouts.jsonl'
    if not rollout_file.exists():
        return {}
    with rollout_file.open() as f:
        records = [json.loads(line) for line in f if line.strip()]
    return {tuple(rec['board']): rec for rec in records}


def unique_candidates(decisions):
    """Return the distinct candidate boards that need rollouts, in order."""
    return list(dict.fromkeys(tuple(c) for dec in decisions for c in dec['candidates']))


def attach_rollouts(decisions, rollouts):
    """Prepare checker decisions for scoring; leave out those without rollouts.

    Returns (prepared_decisions, n_missing).
    """
    prepared = []
    for dec in decisions:
        records = [rollouts.get(tuple(c)) for c in dec['candidates']]
        if None in records:
            continue
        prepared.append({
            'board': dec['board'],
            'dice': dec['dice'],
            'candidates': dec['candidates'],
            'rollout_equities': [rec['equity'] for rec in records],
        })
    return prepared, len(decisions) - len(prepared)


def load_benchmark_pr_data(decision_step=1):
    """Load every Nth decision of the checker Benchmark PR, ready for scoring."""
    print("Loading benchmark data...")
    saved = load_decisions(BENCHMARK_DIR)
    decisions, n_missing = attach_rollouts(
        saved['decisions'][::decision_step], load_rollouts(BENCHMARK_DIR))
    if n_missing:
        print(f"  ({n_missing} decisions missing rollout data, excluded)")
    print(f"  {len(decisions)} scoreable decisions")
    print(f"  Data from {saved['n_games']} games, {saved['n_turns']} turns")
    print()
    return decisions


# --- Scoring and reports ---


def score_checker_decisions(decisions, base, multipy=None, n_threads=0):
    """Score a strategy natively: the base networks, or multipy filtered by them."""
    if multipy is None:
        return bgbot_cpp.score_benchmark_pr_strategy(decisions, base, n_threads=n_threads)
    return bgbot_cpp.score_benchmark_pr_strategy(
        decisions, multipy, base,
        filter_max_moves=FILTER_MAX_MOVES,
        filter_threshold=FILTER_THRESHOLD,
        n_threads=n_threads)


def format_per_plan(pr, n):
    return ', '.join(f"{gp}={pr[gp]:.2f}({n[gp]})" for gp in GAME_PLANS if n[gp] > 0)


def print_checker_result(label, result, elapsed):
    """Print a result in the format of score_benchmark_pr_strategy."""
    total = result['total_decisions']
    print(f"  [{elapsed:.1f}s] ", end='')
    if total == 0:
        print(f"  {label}: No decisions could be scored!")
        return
    print(f"  {label}: PR = {result['overall_pr']:.2f} "
          f"({total} decisions, "
          f"{sum(result['per_plan_n_with_error'].values())}/{total} with error, "
          f"{result['n_outside']} outside filtered set)")
    if result['n_skipped']:
        print(f"    ({result['n_skipped']} decisions skipped)")
    print(f"    Per plan: {format_per_plan(result['per_plan_pr'], result['per_plan_n'])}")


def print_summary(results):
    """Print a table of the results by label, leaving out those without decisions."""
    results = {label: res for label, res in results.items() if res['total_decisions']}
    if not results:
        return
    print()
    print("=" * 60)
    print("Benchmark PR Results (lower is better)")
    print("=" * 60)

    headers = ('PureRace', 'Racing', 'Attacking', 'Priming', 'Anchoring')
    print(f"  {'Strategy':<22} {'Overall':>7}" + "".join(f"  {h:>9}" for h in headers))
    print("  " + "-" * 58)
    for label, res in results.items():
        cells = [f"{res['per_plan_pr'][gp]:.2f}" if res['per_plan_n'][gp] else '---'
                 for gp in GAME_PLANS]
        print(f"  {label:<22} {res['overall_pr']:>7.2f}" + "".join(f"  {c:>9}" for c in cells))

    counts = next(iter(results.values()))['per_plan_n']
    print()
    print(f"  {'(N decisions)':<22} {'':>7}" + "".join(f"  {counts[gp]:>9}" for gp in GAME_PLANS))
