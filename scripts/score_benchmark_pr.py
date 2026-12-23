# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""
Score a strategy against the Benchmark PR data.

Takes pre-generated benchmark PR data (decisions + rollout equities) and
scores any strategy by having it choose moves for each decision, then
measuring the equity error against the rollout-determined best move.

Benchmark PR = mean(error) * 500

Usage:
  python scripts/score_benchmark_pr.py                      # stage11r at 1-ply
  python scripts/score_benchmark_pr.py --plies 2            # stage11r at 2-ply
  python scripts/score_benchmark_pr.py --all-models         # all Stage 11 models
"""

import argparse
import sys
import time

import repo_paths  # noqa: F401  (sets sys.path)
import bgbot_cpp
from neongammon.weights import MODELS, WeightConfig, bearoff_db_path, is_direct_cubeful_model

from benchmark_pr_common import (
    FILTER_MAX_MOVES, FILTER_THRESHOLD, add_model_arg, create_base_strategy,
    load_benchmark_pr_data, print_checker_result, print_summary, score_checker_decisions)


def main():
    parser = argparse.ArgumentParser(description='Score strategies on Benchmark PR')
    add_model_arg(parser)
    parser.add_argument('--plies', type=int, default=1,
                        help='Ply depth (default: 1)')
    parser.add_argument('--all-models', action='store_true',
                        help='Score all Stage 11 models at the given ply depth')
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

    decisions = load_benchmark_pr_data(args.decision_step)

    # Determine which models and plies to score
    if args.all_models:
        model_names = sorted(name for name in MODELS if not is_direct_cubeful_model(name))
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

        # create_strategy / create_multipy build every Stage 11 model
        # the same way BgBotAnalyzer does.
        base = create_base_strategy(w)
        if bearoff_db is not None:
            base = bgbot_cpp.BearoffStrategy(base, bearoff_db)

        for plies in plies_list:
            label = f"{model_name} ({plies}-ply)"
            t0 = time.perf_counter()

            strat = None
            if plies != 1:
                strat = bgbot_cpp.create_multipy(
                    w.strategy_type, w.weight_paths_list, w.hidden_sizes_list,
                    n_plies=plies,
                    filter_max_moves=FILTER_MAX_MOVES,
                    filter_threshold=FILTER_THRESHOLD)
                if bearoff_db is not None:
                    bgbot_cpp.multipy_set_bearoff_db(strat, bearoff_db)
            results[label] = score_checker_decisions(decisions, base, strat, args.threads)
            print_checker_result(label, results[label], time.perf_counter() - t0)

    print_summary(results)


if __name__ == '__main__':
    main()
