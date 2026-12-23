#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Score every XG batch-analysis level against the money or match benchmark,
and record XG's picks in the same form the Neongammon score caches use.

XG has no API, so its decisions come from the ``.xg`` files its Batch Analyze
wrote for the benchmark transcripts, one set per XG level:

    money   data/money_benchmark/xg/seed_<N>{_3p,,_roller,_p,_pp}.xg
            (3-ply, 4-ply, Roller, Roller+, Roller++ -- the plain file is the
            4-ply batch; XG re-analyses in place, so 3-ply was kept as _3p)
    match   data/match_benchmark/<L>pt/xg_snapshots/{ply3,ply4,roller,roller_p,roller_pp}/match_seed_<N>.xg

For each level and decision XG's #1 ranked move (or its cube action) is scored
against the benchmark's saved reference with the benchmark's own formulas, and
the run writes, per level, the resume cache ``scores/xg_<level>.jsonl``
({key, scored}) plus ``scores/xg_<level>.picks.jsonl`` ({key, kind, pick}) --
the same layout the Neongammon caches use -- so the XG-reference rescoring and the
disputes report read XG's and Neongammon's picks the same way.

    python scripts/benchmark_pr_xg_levels_all.py --benchmark money
    python scripts/benchmark_pr_xg_levels_all.py --benchmark match --match-length 5
    python scripts/benchmark_pr_xg_levels_all.py --benchmark money --level rollerpp ply3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import benchmark_common as bc
import xg_batch_common as xbc


def score_level(paths: xbc.BenchmarkPaths, level: str, decisions: list[dict]) -> tuple[list[dict], dict]:
    """(records, counts) for one XG level over the scoreable decisions."""
    by_seed = xbc.group_by_seed(decisions)
    records, counts = [], {"scored": 0, "no_file": 0, "unmatched": 0, "mismatch": 0}
    for seed, decs in sorted(by_seed.items()):
        if not paths.xg_level_file(level, seed).exists():
            counts["no_file"] += len(decs)
            continue
        picks = xbc.xg_level_picks(paths, level, seed, decs)
        for d in decs:
            p = picks.get(d["key"])
            if p is None:
                counts["unmatched"] += 1
                continue
            if d["kind"] == "checker":
                pick = list(p["checker"])
                s = bc.score_checker_pick(d, bc.reference_equities(d["moves"]), pick)
                if s is None:
                    counts["mismatch"] += 1
                    records.append({"key": d["key"], "kind": "checker", "scored": None, "pick": pick})
                    continue
                scored = [s]
            else:
                pick = dict(zip(("should_double", "should_take"), p["cube"], strict=True))
                scored = bc.score_cube_action(d, d, **pick)
            records.append({"key": d["key"], "kind": d["kind"], "scored": scored, "pick": pick})
            counts["scored"] += 1
    return records, counts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    xbc.add_benchmark_args(ap)
    ap.add_argument("--level", nargs="+", choices=xbc.XG_LEVEL_NAMES, default=list(xbc.XG_LEVEL_NAMES))
    ap.add_argument("--json", type=Path, default=None, help="also write the per-level breakdowns here")
    args = ap.parse_args(argv)

    paths = xbc.paths_for(args.benchmark, args.match_length)
    decisions = [d for d in xbc.load_decisions(paths) if bc._missing_tier(d) is None]
    scores_dir = paths.scores_dir
    scores_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.benchmark}: {len(decisions)} scoreable decisions")
    out = {}
    for level in args.level:
        name = xbc.XG_LEVEL_NAMES[level]
        records, counts = score_level(paths, level, decisions)
        agg = bc._aggregate(r for r in records if r["scored"] is not None)
        agg.update(level=level, name=name, counts=counts)
        out[level] = agg
        (scores_dir / f"xg_{level}.jsonl").write_text(
            "".join(json.dumps({"key": r["key"], "scored": r["scored"]}, separators=(",", ":")) + "\n"
                    for r in records if r["scored"] is not None), encoding="utf-8")
        (scores_dir / f"xg_{level}.picks.jsonl").write_text(
            "".join(json.dumps({"key": r["key"], "kind": r["kind"], "pick": r["pick"]}, separators=(",", ":")) + "\n"
                    for r in records), encoding="utf-8")
        plans = " ".join(f"{p[:4]} {agg['by_game_plan'][p]['pr']:.2f}" for p in bc.GAME_PLANS)
        print(f"  {name:13s} PR {agg['total_pr']:.2f}  checker {agg['checker_pr']:.2f}  "
              f"cube {agg['cube_pr']:.2f}  n {agg['n_decisions']}  | {plans}  | {counts}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
