#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Multi-level PR against the XG full-rollout reference (rollout-tier only).

Scores six evaluation levels -- Neongammon 1T/2T/3T and XG Roller/Roller+/Roller++ --
against XG's full rollout on the rollout-tier positions we have XG rollout data
for. Everything comes from existing caches; nothing is re-computed:

  Neongammon 1T pick  <- recovered from scores/sage_1t_clean72.jsonl (error -> move)
  Neongammon 2T pick  <- recovered from scores/sage_2t_clean.jsonl
  Neongammon 3T pick  <- build/stage2_3t.jsonl (argmax equity)
  XG Roller++   <- xg/seed_<N>_pp.xg     (batch-analyze #1 move / cube action)
  XG Roller+    <- xg/seed_<N>_p.xg
  XG Roller     <- xg/seed_<N>_roller.xg
  reference     <- xg_results/rollout.jsonl (XG full rollout)

Pick recovery: the Neongammon score caches store each level's equity error vs the Neongammon
benchmark reference (best_eq - chosen_eq). The chosen move is the benchmark move
whose equity equals best_eq - error; the cube action is the reference-optimal
action, flipped when the error is non-zero. Ambiguous checker ties (two moves at
the same equity) are left unscored for that level.

Mismatches: a level's pick may not be among the moves XG rolled (the
within-0.02-of-Neongammon's-best set). Such an off-book pick is charged the biggest
error among the rolled moves (best - worst rolled) -- a conservative penalty
that avoids flattering weaker levels by dropping their bad picks. The mismatch
column counts how many picks got this treatment per level.

Usage:
  python scripts/benchmark_pr_xg_levels.py --benchmark money
"""

import argparse
import json
import sys

import benchmark_common as bc
import xg_batch_common as xbc

SAGE_3T = "Neongammon 3T"   # its choices are stored directly; 1T and 2T are recovered from errors
XG_LEVELS = {xbc.XG_LEVEL_NAMES[level]: level for level in ("roller", "rollerplus", "rollerpp")}
PLAYERS = [*xbc.SAGE_SCORE_CACHES, SAGE_3T, *XG_LEVELS]


def _recover_cube_action(decision: dict, scored: list):
    """Recover (should_double, should_take) from the cube errors + Neongammon reference."""
    errs = {s["sub"]: s["error"] for s in scored if s["bucket"] == "cube"}
    opt_double, opt_take = xbc.cube_action(decision)
    sd = (opt_double if errs.get("double", 0.0) == 0.0 else not opt_double)
    st = (opt_take if errs.get("take", 0.0) == 0.0 else not opt_take)
    return sd, st


def score(benchmark: str, match_length: int = 5) -> dict:
    """A pick XG didn't roll (a mismatch) is charged the biggest error among the
    moves XG DID roll (best - worst rolled) rather than dropped, so off-book
    picks are penalised instead of flattering weaker levels. This is a
    conservative lower bound: the pick sat outside Neongammon's within-0.02 candidate
    set, so its true error is probably larger than the worst rolled move's."""
    paths = xbc.paths_for(benchmark, match_length)
    by_key = {d["key"]: d for d in xbc.load_decisions(paths)}
    xg_rollout = xbc.load_cache(paths.cache_file("rollout"))
    rolled = [by_key[k] for k in xg_rollout if k in by_key]

    # rollout-tier decisions we can reference
    decisions = [d for d in rolled if d["tier"] == bc.TIER_ROLLOUT]

    stage2 = xbc.load_cache(paths.stage2_file)
    sage_scores = {label: xbc.load_cache(paths.scores_dir / f"{name}.jsonl")
                   for label, name in xbc.SAGE_SCORE_CACHES.items()}
    xg_picks = {label: {} for label in XG_LEVELS}
    for seed, decs in sorted(xbc.group_by_seed(decisions).items()):
        for label, level in XG_LEVELS.items():
            xg_picks[label].update(xbc.xg_level_picks(paths, level, seed, decs))

    scored = {p: [] for p in PLAYERS}
    mismatch = {p: 0 for p in PLAYERS}
    ambiguous = {p: 0 for p in PLAYERS}

    for d in decisions:
        key, kind = d["key"], d["kind"]
        ref = xg_rollout[key]
        picks = {label: found[key][kind] for label, found in xg_picks.items() if key in found}
        s2 = stage2.get(key)
        errors = {label: scores[key]["scored"] for label, scores in sage_scores.items()
                  if key in scores}

        if kind == "checker":
            equities = xbc.xg_reference_equities(ref)
            if not equities:
                continue
            if s2 and s2.get("moves"):
                picks[SAGE_3T] = xbc.best_move(s2)
            for label, items in errors.items():
                checker_errors = [s["error"] for s in items if s["bucket"] == "checker"]
                if not checker_errors:
                    continue
                pick = xbc.recover_checker_pick(d, checker_errors[0])
                if pick is None:
                    ambiguous[label] += 1
                else:
                    picks[label] = pick
            for p, pick in picks.items():
                mismatch[p] += pick not in equities
                scored[p].append(bc.score_checker_pick(d, equities, pick, charge_off_book=True))
        else:
            if s2:
                picks[SAGE_3T] = xbc.cube_action(s2)
            for label, items in errors.items():
                picks[label] = _recover_cube_action(d, items)
            for p, action in picks.items():
                scored[p] += bc.score_cube_action(d, ref, *action)

    return {
        "processed_seeds": sorted({d["seed"] for d in rolled}),
        "n_decisions": len(decisions),
        "players": PLAYERS,
        "results": {p: {"pr": bc._aggregate([{"scored": scored[p]}]), "mismatch": mismatch[p],
                        "ambiguous": ambiguous[p]}
                    for p in PLAYERS},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    xbc.add_benchmark_args(ap)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    res = score(args.benchmark, args.match_length)
    if args.json:
        print(json.dumps(res, indent=2))
        return
    print_report(res, args.benchmark)


def print_report(res: dict, benchmark: str) -> None:
    """Print the eval-level PR table. Shared by main() and xg_benchmark_report."""
    print(f"PR vs XG full rollout ({benchmark}) -- rollout-tier positions only")
    print(f"  {len(res['processed_seeds'])} processed seeds, {res['n_decisions']} decisions")
    print("  lower PR = closer to the full rollout; a level's own pick is always rolled,")
    print("  and the few unrollable picks are charged the biggest rolled-move error.\n")
    hdr = f"{'level':<13}{'total PR':>9}{'checker':>9}{'cube':>8}{'n':>7}{'mism':>6}"
    print(hdr)
    print("-" * len(hdr))
    for p in res["players"]:
        r = res["results"][p]["pr"]
        print(f"{p:<13}{r['total_pr']:>9.2f}{r['checker_pr']:>9.2f}{r['cube_pr']:>8.2f}"
              f"{r['n_decisions']:>7}{res['results'][p]['mismatch']:>6}")


if __name__ == "__main__":
    sys.exit(main())
