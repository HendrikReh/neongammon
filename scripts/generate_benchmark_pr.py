# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""
Generate Benchmark PR data: simulate games, collect decision positions,
rollout all candidates, save incrementally.

The Benchmark PR is the average equity error per decision * 500, analogous
to XG's Performance Rating. Decisions exclude forced moves, dances, and
trivial positions (best-worst equity spread < 0.001).

Only the top candidates (filtered by TINY: top 5 within 0.08 of best) are
rolled out, plus the strategy's chosen move.

Usage:
  python scripts/generate_benchmark_pr.py [--n-games 200] [--seed 42] [--resume]
  python scripts/generate_benchmark_pr.py --estimate-only  # time estimate

  # Roll out only every 20th saved decision's candidates (resumable):
  python scripts/generate_benchmark_pr.py --resume --decision-step 20

Without --resume the games are re-simulated and data/benchmark_pr/decisions.json
is overwritten.
"""

import argparse
import datetime
import json
import time

import repo_paths  # noqa: F401  (sets sys.path)
import bgbot_cpp
from neongammon import STARTING_BOARD, check_game_over, flip_board

from benchmark_pr_common import (
    BENCHMARK_DIR, FILTER_MAX_MOVES, FILTER_THRESHOLD, LOGS_DIR, TRIVIAL_THRESHOLD,
    add_model_arg, create_base_strategy, load_decisions, load_rollouts, load_weights, log,
    play_checkers, roll_dice, simulate_games_parallel, tag_game, unique_candidates)


def simulate_game(strategy, rng, max_turns=300):
    """
    Simulate one game using the given strategy for move selection.
    Returns (decisions, total_turns).
    """
    board = list(STARTING_BOARD)
    decisions = []
    for turn in range(max_turns):
        post, decision = play_checkers(
            strategy, board, roll_dice(rng), 'candidate_equities_2ply')
        if decision is not None:
            decisions.append({**decision, 'turn': turn, 'player': turn % 2})
        if check_game_over(post):
            return decisions, turn + 1
        board = flip_board(post)
    return decisions, max_turns


def create_rollout(base_strategy, args):
    return bgbot_cpp.create_rollout_from_base(
        base_strategy,
        n_trials=args.n_trials, truncation_depth=0,
        decision_ply=2,
        n_threads=args.threads,
        late_ply=1, late_threshold=3,
        ultra_late_threshold=9999)


def run_rollouts(positions, rollout_strategy, rollout_file, log_file, completed):
    """Roll out the positions that are not completed, saving incrementally."""
    remaining = [k for k in positions if k not in completed]
    total = len(positions)
    done = len(completed)

    log(log_file, f"Rollout: {done}/{total} already done, {len(remaining)} remaining")

    results = dict(completed)
    if not remaining:
        return results

    start_time = time.perf_counter()
    batch_start = start_time

    with open(rollout_file, 'a') as f:
        for n_run, key in enumerate(remaining, 1):
            t0 = time.perf_counter()
            result = rollout_strategy.rollout_position(list(key))
            elapsed_pos = time.perf_counter() - t0

            results[key] = result.equity
            rec = {'board': key, 'equity': result.equity, 'se': result.std_error}
            f.write(json.dumps(rec) + '\n')
            f.flush()

            done += 1
            if done % 50 == 0 or (time.perf_counter() - batch_start) > 300:
                rate = n_run / (time.perf_counter() - start_time)
                eta = datetime.timedelta(seconds=int((total - done) / rate))
                log(log_file, f"  Rollout progress: {done}/{total} "
                    f"({done/total*100:.1f}%) | "
                    f"{rate:.2f} pos/s | "
                    f"last: {elapsed_pos:.1f}s | "
                    f"ETA: {eta}")
                batch_start = time.perf_counter()

    total_elapsed = time.perf_counter() - start_time
    log(log_file, f"Rollout complete: {total} positions in "
        f"{datetime.timedelta(seconds=int(total_elapsed))}")
    return results


def compute_benchmark_pr(all_decisions, rollout_equities):
    """
    Compute Benchmark PR from decisions and rollout equities.

    For each decision:
    - Find the candidate with the highest rollout equity (the "correct" move)
    - The strategy chose candidate at chosen_idx
    - Error = correct_equity - chosen_equity

    Benchmark PR = mean(error) * 500
    """
    errors = []

    for dec in all_decisions:
        rollout_eqs = [rollout_equities[tuple(c)] for c in dec['candidates']]
        best_rollout_eq = max(rollout_eqs)
        chosen_eq = rollout_eqs[dec['chosen_idx']]
        errors.append({
            'error': best_rollout_eq - chosen_eq,
            'turn': dec['turn'],
            'player': dec['player'],
            'game': dec.get('game', -1),
            'n_candidates': len(dec['candidates']),
            'n_total_candidates': dec.get('n_total_candidates', len(dec['candidates'])),
            'dice': dec['dice'],
            'chosen_eq': chosen_eq,
            'best_eq': best_rollout_eq,
            'board': dec['board'],
        })

    if not errors:
        return 0.0, errors
    return sum(e['error'] for e in errors) / len(errors) * 500, errors


def parse_args():
    parser = argparse.ArgumentParser(description='Generate Benchmark PR data')
    parser.add_argument('--n-games', type=int, default=200,
                        help='Number of games to simulate (default: 200)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from saved rollout data')
    parser.add_argument('--estimate-only', action='store_true',
                        help='Only estimate time, do not run full rollouts')
    parser.add_argument('--threads', type=int, default=0,
                        help='Rollout threads (0=auto)')
    parser.add_argument('--sim-workers', type=int, default=4,
                        help='Parallel workers for game simulation')
    parser.add_argument('--n-trials', type=int, default=1296,
                        help='Rollout trials per position (default: 1296)')
    parser.add_argument('--skip-rollout', action='store_true',
                        help='Stop after saving decisions (skip local rollout)')
    parser.add_argument('--decision-step', type=int, default=1,
                        help='Roll out only every Nth decision (1 = all). Needs '
                             '--resume, so the saved decisions are sampled rather '
                             'than re-simulated and overwritten.')
    add_model_arg(parser)
    args = parser.parse_args()
    if args.decision_step < 1:
        parser.error('--decision-step must be >= 1')
    if args.decision_step > 1 and not args.resume:
        parser.error('--decision-step > 1 needs --resume (it samples the saved '
                     'decisions; without --resume they would be re-simulated)')
    return args


def simulate_decisions(base_strategy, args, log_file):
    """Simulate the games, save their decisions and return the saved data."""
    log(log_file, f"Simulating {args.n_games} games with "
        f"{args.sim_workers} workers...")

    def make_player():
        strategy = bgbot_cpp.create_multipy_from_base(base_strategy, n_plies=2)
        return lambda rng: simulate_game(strategy, rng)

    games, sim_elapsed = simulate_games_parallel(
        make_player, args.n_games, args.seed, args.sim_workers)
    n_turns = sum(turns for _, turns in games)
    all_decisions = [dec for i, (decisions, _) in enumerate(games)
                     for dec in tag_game(decisions, i)]

    log(log_file, f"Simulation complete: {args.n_games} games, {n_turns} turns, "
        f"{len(all_decisions)} decisions in {sim_elapsed:.0f}s")
    log(log_file, f"  Avg turns/game: {n_turns/args.n_games:.1f}")
    log(log_file, f"  Avg decisions/game: {len(all_decisions)/args.n_games:.1f}")
    log(log_file, f"  Avg candidates/decision: "
        f"{sum(len(d['candidates']) for d in all_decisions)/len(all_decisions):.1f}")

    saved = {
        'n_games': args.n_games,
        'n_turns': n_turns,
        'seed': args.seed,
        'filter_max_moves': FILTER_MAX_MOVES,
        'filter_threshold': FILTER_THRESHOLD,
        'trivial_threshold': TRIVIAL_THRESHOLD,
        'decisions': all_decisions,
    }
    decisions_file = BENCHMARK_DIR / 'decisions.json'
    with open(decisions_file, 'w') as f:
        json.dump(saved, f)
    log(log_file, f"  Saved decisions to {decisions_file}")
    return saved


def log_time_estimate(remaining, rollout_strategy, log_file):
    """Roll out a few of the remaining positions to estimate the total time."""
    log(log_file, "Timing estimate: rolling out 5 sample positions...")
    times = []
    for k in remaining[:5]:
        t0 = time.perf_counter()
        rollout_strategy.rollout_position(list(k))
        times.append(time.perf_counter() - t0)

    avg_time = sum(times) / len(times)
    total_est = avg_time * len(remaining)
    est_str = str(datetime.timedelta(seconds=int(total_est)))
    log(log_file, f"  Avg time per position: {avg_time:.1f}s")
    log(log_file, f"  Estimated total time for {len(remaining)} positions: {est_str}")


def report_results(all_decisions, rollout_equities, n_games, n_turns, model, log_file):
    """Log the Benchmark PR with the worst errors and save results.json."""
    benchmark_pr, errors = compute_benchmark_pr(all_decisions, rollout_equities)
    errors.sort(key=lambda x: -x['error'])

    log(log_file, f"\n{'='*60}")
    log(log_file, f"Benchmark PR (2-ply strategy, {model}): {benchmark_pr:.2f}")
    log(log_file, f"Total decisions: {len(all_decisions)}")
    log(log_file, f"Total unique positions rolled out: {len(rollout_equities)}")
    log(log_file, f"{'='*60}")

    nonzero_errors = [e['error'] for e in errors if e['error'] > 0]
    log(log_file, f"Decisions with error > 0: {len(nonzero_errors)} "
        f"({len(nonzero_errors)/len(errors)*100:.1f}%)")

    log(log_file, "\nTop 20 worst errors:")
    for i, e in enumerate(errors[:20]):
        log(log_file, f"  {i+1}. error={e['error']*500:.2f} "
            f"dice={e['dice']} cands={e['n_candidates']} "
            f"total_cands={e['n_total_candidates']} "
            f"chosen_eq={e['chosen_eq']:.4f} best_eq={e['best_eq']:.4f}")

    results_file = BENCHMARK_DIR / 'results.json'
    with open(results_file, 'w') as f:
        json.dump({
            'benchmark_pr': benchmark_pr,
            'n_games': n_games,
            'n_decisions': len(all_decisions),
            'n_unique_positions': len(rollout_equities),
            'n_turns': n_turns,
            'errors_summary': {
                'mean_error': sum(e['error'] for e in errors) / len(errors),
                'max_error': errors[0]['error'] if errors else 0,
                'median_error': errors[len(errors)//2]['error'] if errors else 0,
                'pct_with_error': len(nonzero_errors) / len(errors) * 100,
            },
            'top_50_errors': errors[:50],
        }, f, indent=2)
    log(log_file, f"Results saved to {results_file}")


def main():
    args = parse_args()
    weights = load_weights(args)

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    log_file = LOGS_DIR / 'benchmark_pr_generation.log'

    bgbot_cpp.init_escape_tables()
    base_strategy = create_base_strategy(weights)

    log(log_file, f"=== Benchmark PR Generation ({args.model}) ===")
    log(log_file, f"Games: {args.n_games}, Seed: {args.seed}")

    # Step 1: Simulate games and collect decisions
    if args.resume and (BENCHMARK_DIR / 'decisions.json').exists():
        log(log_file, "Loading saved decisions...")
        saved = load_decisions(BENCHMARK_DIR)
        log(log_file, f"  Loaded {len(saved['decisions'])} decisions from "
            f"{saved['n_games']} games, {saved['n_turns']} turns")
    else:
        saved = simulate_decisions(base_strategy, args, log_file)

    # Optional sampling: roll out (and score) every Nth decision only.
    all_decisions = saved['decisions'][::args.decision_step]
    if args.decision_step > 1:
        log(log_file, f"Sampling every {args.decision_step}th decision: "
            f"{len(all_decisions)} decisions")

    # Step 2: Collect unique positions needing rollouts
    positions = unique_candidates(all_decisions)
    log(log_file, f"Unique positions to rollout: {len(positions)}")
    log(log_file, f"  Total candidate evaluations: "
        f"{sum(len(d['candidates']) for d in all_decisions)}")

    if args.skip_rollout:
        log(log_file, "--skip-rollout: stopping after decisions. "
            "Run again with --resume to roll out the positions.")
        return

    # Step 3: Load any completed rollouts
    rollouts = load_rollouts(BENCHMARK_DIR) if args.resume else {}
    completed = {k: rollouts[k]['equity'] for k in positions if k in rollouts}
    if completed:
        log(log_file, f"  Resuming: {len(completed)} rollouts already done")

    # Step 4: Estimate time
    remaining = [k for k in positions if k not in completed]
    if remaining:
        log_time_estimate(remaining, create_rollout(base_strategy, args), log_file)
    elif args.estimate_only:
        log(log_file, "All positions already rolled out!")
    if args.estimate_only:
        return

    # Step 5: Run rollouts
    log(log_file, f"Starting rollouts (2-ply, {args.n_trials} trials, VR=1, late=1@3)...")
    rollout_equities = run_rollouts(
        positions, create_rollout(base_strategy, args), BENCHMARK_DIR / 'rollouts.jsonl',
        log_file, completed)

    # Step 6: Compute Benchmark PR
    report_results(all_decisions, rollout_equities, saved['n_games'], saved['n_turns'],
                   args.model, log_file)


if __name__ == '__main__':
    main()
