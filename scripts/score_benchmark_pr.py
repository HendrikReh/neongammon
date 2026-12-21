# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""
Score a strategy against the Benchmark PR data.

Takes pre-generated benchmark PR data (decisions + rollout equities) and
scores any strategy by having it choose moves for each decision, then
measuring the equity error against the rollout-determined best move.

Benchmark PR = mean(error) * 500

Usage:
  python scripts/score_benchmark_pr.py                      # production model at 1-ply
  python scripts/score_benchmark_pr.py --plies 2            # production model at 2-ply
  python scripts/score_benchmark_pr.py --model stage3       # specific model
  python scripts/score_benchmark_pr.py --all-models         # all registered models
"""

import os
import sys
import json
import time
import argparse

# Setup import paths
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)  # neongammon repo root
build_dir = os.path.join(project_dir, 'build')

sys.path.insert(0, build_dir)
sys.path.insert(0, os.path.join(project_dir, 'python'))

import bgbot_cpp
from neongammon.weights import MODELS, WeightConfig, bearoff_db_path

sys.path.insert(0, script_dir)
from benchmark_common import load_benchmark_pr_data

DATA_DIR = os.path.join(project_dir, 'data')
BENCHMARK_DIR = os.path.join(DATA_DIR, 'benchmark_pr')

GAME_PLANS = ['purerace', 'racing', 'attacking', 'priming', 'anchoring']

FILTER_MAX_MOVES = 5
FILTER_THRESHOLD = 0.08


def load_benchmark_data(decision_step=1):
    """Load decisions and rollout equities — delegates to benchmark_common."""
    return load_benchmark_pr_data(BENCHMARK_DIR, decision_step)


def print_result(label, result):
    """Print PR scoring result from C++ dict."""
    total = result['total_decisions']
    if total == 0:
        print(f"  {label}: No decisions could be scored!")
        return None

    overall = result['overall_pr']
    n_outside = result['n_outside']
    n_skipped = result['n_skipped']
    gp_pr = result['per_plan_pr']
    gp_n = result['per_plan_n']
    gp_n_err = result['per_plan_n_with_error']

    total_with_error = sum(gp_n_err.values())
    print(f"  {label}: PR = {overall:.2f} "
          f"({total} decisions, "
          f"{total_with_error}/{total} with error, "
          f"{n_outside} outside filtered set)")
    if n_skipped:
        print(f"    ({n_skipped} decisions skipped)")

    parts = []
    for gp in GAME_PLANS:
        if gp_n[gp] > 0:
            parts.append(f"{gp}={gp_pr[gp]:.2f}({gp_n[gp]})")
    print(f"    Per plan: {', '.join(parts)}")

    return {
        'overall': overall,
        'per_plan': {gp: gp_pr[gp] if gp_n[gp] > 0 else None for gp in GAME_PLANS},
        'per_plan_n': dict(gp_n),
    }


def main():
    parser = argparse.ArgumentParser(description='Score strategies on Benchmark PR')
    WeightConfig.add_model_arg(parser)
    parser.add_argument('--plies', type=int, default=1,
                        help='Ply depth (default: 1)')
    parser.add_argument('--all-models', action='store_true',
                        help='Score all registered models at the given ply depth')
    parser.add_argument('--all-plies', action='store_true',
                        help='Score at 1-ply and 2-ply')
    parser.add_argument('--decision-step', type=int, default=1,
                        help='Score every Nth decision only: the sample '
                             'generate_benchmark_pr.py --decision-step N rolled out')
    parser.add_argument('--no-bearoff', action='store_true',
                        help='Score the raw networks: do not use the bearoff '
                             'database (the engine and GNUbg both use one)')
    parser.add_argument('--threads', type=int, default=0,
                        help='Number of threads (0 = auto)')
    args = parser.parse_args()

    bgbot_cpp.init_escape_tables()

    print("Loading benchmark data...")
    decisions, meta = load_benchmark_data(args.decision_step)
    print(f"  {len(decisions)} scoreable decisions")
    print(f"  Data from {meta['n_games']} games, {meta['n_turns']} turns")
    print()

    # Determine which models and plies to score
    if args.all_models:
        model_names = sorted(MODELS.keys())
    else:
        model_names = [args.model]

    if args.all_plies:
        plies_list = [1, 2]
    else:
        plies_list = [args.plies]

    # The engine plays bearoff positions from the bearoff database
    # (BgBotAnalyzer loads it by default), and so does GNUbg; scoring the raw
    # networks there overstates the race error several times over.
    bearoff_db = None
    if not args.no_bearoff:
        path = bearoff_db_path()
        bearoff_db = bgbot_cpp.BearoffDB()
        if path is None or not bearoff_db.load(path):
            print("ERROR: bearoff database not found; generate it with "
                  "scripts/generate_bearoff_db.py or pass --no-bearoff.")
            sys.exit(1)
        print(f"  Bearoff database: {path}")
    else:
        print("  Bearoff database: off (raw networks)")
    print()

    results = {}

    for model_name in model_names:
        try:
            w = WeightConfig.from_model(model_name)
            w.validate()
        except (KeyError, FileNotFoundError) as e:
            print(f"Model {model_name}: {e}, skipping.")
            continue

        # create_strategy / create_multipy build every registered model type
        # (5-NN, pair, backgame-aware), the same way BgBotAnalyzer does.
        base = bgbot_cpp.create_strategy(
            w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
        if bearoff_db is not None:
            base = bgbot_cpp.BearoffStrategy(base, bearoff_db)

        for plies in plies_list:
            label = f"{model_name} ({plies}-ply)"
            t0 = time.perf_counter()

            if plies == 1:
                raw = bgbot_cpp.score_benchmark_pr_strategy(
                    decisions, base, n_threads=args.threads)
            else:
                strat = bgbot_cpp.create_multipy(
                    w.strategy_type, w.weight_paths_list, w.hidden_sizes_list,
                    n_plies=plies,
                    filter_max_moves=FILTER_MAX_MOVES,
                    filter_threshold=FILTER_THRESHOLD)
                if bearoff_db is not None:
                    bgbot_cpp.multipy_set_bearoff_db(strat, bearoff_db)
                raw = bgbot_cpp.score_benchmark_pr_strategy(
                    decisions, strat, base,
                    filter_max_moves=FILTER_MAX_MOVES,
                    filter_threshold=FILTER_THRESHOLD,
                    n_threads=args.threads)

            elapsed = time.perf_counter() - t0
            print(f"  [{elapsed:.1f}s] ", end='')
            result = print_result(label, raw)
            if result is not None:
                results[label] = result

    if results:
        print()
        print("=" * 60)
        print("Benchmark PR Results (lower is better)")
        print("=" * 60)

        # Header
        gp_short = {'purerace': 'PureRace', 'racing': 'Racing',
                     'attacking': 'Attacking', 'priming': 'Priming',
                     'anchoring': 'Anchoring'}
        header = f"  {'Strategy':<22} {'Overall':>7}"
        for gp in GAME_PLANS:
            header += f"  {gp_short[gp]:>9}"
        print(header)
        print("  " + "-" * 58)

        for label, res in results.items():
            row = f"  {label:<22} {res['overall']:>7.2f}"
            for gp in GAME_PLANS:
                pr = res['per_plan'].get(gp)
                if pr is not None:
                    row += f"  {pr:>9.2f}"
                else:
                    row += f"  {'---':>9}"
            print(row)

        # Print decision counts
        print()
        first_res = next(iter(results.values()))
        counts = f"  {'(N decisions)':<22} {'':>7}"
        for gp in GAME_PLANS:
            n = first_res['per_plan_n'].get(gp, 0)
            counts += f"  {n:>9}"
        print(counts)


if __name__ == '__main__':
    main()
