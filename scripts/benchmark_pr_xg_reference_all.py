#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Every evaluator's PR against XG's OWN tiered reference on the money benchmark.

The benchmark grades against Neongammon's tiered reference (3-ply, 3T or a full
rollout per decision, by closeness). This mirrors it with XG's analysis as the
truth at every tier, so the ranking can be judged by XG's numbers as well:

    3P-tier decision      -> XG 3-ply   (the seed_<N>_3p.xg batch: XG's move list
                                         with equities / its cube equities)
    3T-tier decision      -> XG Roller++ (xg_results/rollerpp.jsonl)
    rollout-tier decision -> XG rollout  (xg_results/rollout.jsonl)

and scores every evaluator over the same decisions -- Neongammon at each level from
its recorded picks (``scores/sage_<level>_<suffix>.picks.jsonl``, written by
the parent repo's distributed scorer or any scorer that records picks) and XG
at each batch level from ``scores/xg_<level>.picks.jsonl``
(``benchmark_pr_xg_levels_all.py``). Error formulas are the benchmark's own, so
the PRs are directly comparable with the Neongammon-referenced table.

A pick outside the moves XG evaluated at that tier (XG rolls / re-evaluates
only the moves within 0.02 of Neongammon's best) is charged the biggest error among
the moves it did evaluate -- a conservative penalty rather than a dropped
decision, so weaker levels are not flattered. The mismatch count is reported.

    python scripts/benchmark_pr_xg_reference_all.py --sage-suffix stage11
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import benchmark_common as bc
import xg_batch_common as xbc
from neongammon import xg_file

SAGE_LEVELS = [("truncated3", "Neongammon 3T"), ("truncated2", "Neongammon 2T"), ("truncated1", "Neongammon 1T"),
               ("4ply", "Neongammon 4P"), ("3ply", "Neongammon 3P"), ("2ply", "Neongammon 2P"), ("1ply", "Neongammon 1P")]
ROW_ORDER = ["Neongammon 3T", "XG Roller++", "Neongammon 2T", "XG Roller+", "Neongammon 1T", "XG Roller",
             "Neongammon 4P", "XG 4-ply", "Neongammon 3P", "XG 3-ply", "Neongammon 2P", "Neongammon 1P"]


def _xg_3ply_reference(paths: xbc.BenchmarkPaths, decisions: list[dict]) -> dict[str, dict]:
    """{key: {'moves': [{board, equity}], ...} | {'equity_nd','equity_dt','equity_dp'}}
    from XG's 3-ply batch files, for the 3P-tier decisions."""
    out: dict[str, dict] = {}
    for seed, decs in sorted(xbc.group_by_seed(decisions).items()):
        path = paths.xg_level_file("ply3", seed)
        if not path.exists():
            continue
        tx = xg_file.XgArchive.load(path).get("temp.xg")
        index = xbc.GameFileIndex(tx)
        for d in decs:
            off = xbc.find_decision_record(index, paths, d)
            if off is None:
                continue
            if d["kind"] == "checker":
                rec = xg_file.parse_move_record(tx, off)
                moves = [{"board": list(m["board"]), "equity": float(m["eval"][6])} for m in rec["moves"]]
                if moves:
                    out[d["key"]] = {"moves": sorted(moves, key=lambda m: -m["equity"])}
            else:
                rec = xg_file.parse_cube_record(tx, off)
                if rec.get("flag_double", -100) != -100 or rec.get("equity_nd"):
                    out[d["key"]] = {"equity_nd": rec["equity_nd"], "equity_dt": rec["equity_dt"],
                                     "equity_dp": rec["equity_dp"]}
    return out


def score(sage_suffix: str, tiers: tuple = ("3P", "3T", "rollout")) -> dict:
    paths = xbc.paths_for("money")
    decisions = [d for d in xbc.load_decisions(paths, set(tiers)) if bc._missing_tier(d) is None]
    refs = {bc.TIER_ROLLOUT: xbc.load_cache(paths.cache_file("rollout")),
            bc.TIER_3T: xbc.load_cache(paths.cache_file("rollerpp")),
            bc.TIER_3P: _xg_3ply_reference(paths, [d for d in decisions if d["tier"] == bc.TIER_3P])}
    pick_files = {name: f"sage_{level}_{sage_suffix}" for level, name in SAGE_LEVELS}
    pick_files.update({name: f"xg_{level}" for level, name in xbc.XG_LEVEL_NAMES.items()})
    picks = {name: xbc.load_cache(paths.scores_dir / f"{pick_files[name]}.picks.jsonl")
             for name in ROW_ORDER}
    evaluators = [n for n in ROW_ORDER if picks[n]]

    records = {n: [] for n in evaluators}
    mismatch = {n: 0 for n in evaluators}
    n_by_tier = defaultdict(int)
    for d in decisions:
        tier, kind = d["tier"], d["kind"]
        ref = refs[tier].get(d["key"])
        if ref is None:
            continue
        equities = {}
        if kind == "checker":
            equities = xbc.xg_reference_equities(ref, prefer_rolled=tier == bc.TIER_ROLLOUT)
            if not equities:
                continue
        n_by_tier[tier] += 1
        for n in evaluators:
            p = picks[n].get(d["key"])
            if not p or p.get("kind") != kind or p.get("pick") is None:
                continue
            if kind == "checker":
                mismatch[n] += tuple(p["pick"]) not in equities
                scored = [bc.score_checker_pick(d, equities, p["pick"], charge_off_book=True)]
            else:
                scored = bc.score_cube_action(d, ref, **p["pick"])
            records[n].append({"scored": scored})
    out = {"n_by_tier": dict(n_by_tier), "rows": {}}
    for n in evaluators:
        agg = bc._aggregate(records[n])
        agg["mismatches"] = mismatch[n]
        out["rows"][n] = agg
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sage-suffix", default="stage11", help="Neongammon picks label suffix (sage_<level>_<suffix>.picks.jsonl)")
    ap.add_argument("--tiers", nargs="+", default=["3P", "3T", "rollout"], help="which reference tiers to include")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    res = score(args.sage_suffix, tiers=tuple(args.tiers))
    print(f"money benchmark scored against XG's tiered reference: {res['n_by_tier']}")
    print(f"{'Bot':13s} {'PR':>6s} {'Chk':>6s} {'Cube':>6s} " + " ".join(f"{p[:5]:>6s}" for p in bc.GAME_PLANS) + "   n   mism")
    for n, a in res["rows"].items():
        plans = " ".join(f"{a['by_game_plan'][p]['pr']:6.2f}" for p in bc.GAME_PLANS)
        print(f"{n:13s} {a['total_pr']:6.2f} {a['checker_pr']:6.2f} {a['cube_pr']:6.2f} {plans} {a['n_decisions']:6d} {a['mismatches']:5d}")
    if args.json:
        args.json.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
