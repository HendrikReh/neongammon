#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Benchmark PR scored against XG references instead of Neongammon references.

The normal benchmark scores a bot against Neongammon's own tiered reference (Neongammon 3T
for 3T-tier decisions, Neongammon full rollout for rollout-tier decisions). This
script swaps the reference to XG's data:

    3T-tier decision      -> XG Roller++ result (xg_results/rollerpp.jsonl)
    rollout-tier decision -> XG full rollout   (xg_results/rollout.jsonl)

and scores two players against it:

    Neongammon 3T      -- Neongammon's truncated-3 pick (argmax equity in build/stage2_3t.jsonl)
    XG Roller++  -- XG's Roller++ pick (argmax equity in xg_results/rollerpp.jsonl)

Only decisions from games that have XG *rollout* data (the seeds present in
rollout.jsonl) are considered; 3P-tier decisions are excluded (no XG reference).

Error formulas are the benchmark's own (benchmark_common), so the PR
numbers are directly comparable to the Neongammon-referenced benchmark PRs.

Caveats surfaced in the report:
  * On 3T-tier decisions XG Roller++ IS the reference, so it scores ~0 there by
    construction. The only head-to-head where neither player is the reference is
    the rollout tier. The report breaks PR down by tier for exactly this reason.
  * For rollout-tier decisions XG only rolled the moves within 0.02 of Neongammon's
    best, so a pick outside that set (a mismatch) is charged the biggest error
    among the rolled moves (best - worst rolled) -- a conservative penalty, not
    dropped, so weaker levels aren't flattered.

Usage:
  python scripts/benchmark_pr_xg_reference.py --benchmark money
"""

import argparse
import json
import sys
from collections import defaultdict

import benchmark_common as bc
import xg_batch_common as xbc

BOTS = ("sage3t", "xgpp")


def score(benchmark: str, match_length: int = 5) -> dict:
    paths = xbc.paths_for(benchmark, match_length)
    decisions = xbc.load_decisions(paths)
    stage2 = xbc.load_cache(paths.stage2_file)
    xg_rollout = xbc.load_cache(paths.cache_file("rollout"))
    xg_rollerpp = xbc.load_cache(paths.cache_file("rollerpp"))

    processed_seeds = {d["seed"] for d in decisions if d["key"] in xg_rollout}

    # per-bot, per-tier, per-decision scored items; plus mismatch counts.
    # keyed by decision so a fair (common-set) comparison can be aggregated.
    scored = {b: {"3T": defaultdict(list), "rollout": defaultdict(list)}
              for b in BOTS}
    mismatch = {b: defaultdict(int) for b in BOTS}
    n_considered = 0

    for d in decisions:
        if d.get("seed") not in processed_seeds:
            continue
        tier = d.get("tier")
        if tier == bc.TIER_ROLLOUT and d["key"] in xg_rollout:
            ref_rec, ref_tier = xg_rollout[d["key"]], "rollout"
        elif tier == bc.TIER_3T and d["key"] in xg_rollerpp:
            ref_rec, ref_tier = xg_rollerpp[d["key"]], "3T"
        else:
            continue  # 3P, or a rollout-tier decision not yet rolled
        n_considered += 1

        s2 = stage2.get(d["key"])
        xgpp_rec = xg_rollerpp.get(d["key"])
        if s2 is None or xgpp_rec is None:
            continue

        if d["kind"] == "checker":
            equities = xbc.xg_reference_equities(ref_rec)
            if not equities:
                continue
            picks = {"sage3t": xbc.best_move(s2), "xgpp": xbc.best_move(xgpp_rec)}
            for bot, pick in picks.items():
                if pick is None:
                    continue  # pick unknown (no stored moves) -> not scoreable
                mismatch[bot][ref_tier] += pick not in equities
                scored[bot][ref_tier][d["key"]].append(
                    bc.score_checker_pick(d, equities, pick, charge_off_book=True))
        else:  # cube
            actions = {
                "sage3t": xbc.cube_action(s2),
                "xgpp": (xgpp_rec["should_double"], xgpp_rec["should_take"]),
            }
            for bot, action in actions.items():
                items = bc.score_cube_action(d, ref_rec, *action)
                if items:
                    scored[bot][ref_tier][d["key"]] += items

    def agg(items):
        return bc._aggregate([{"scored": items}])

    def flat(bot, tiers, keys=None):
        items = []
        for tier in tiers:
            for k, its in scored[bot][tier].items():
                if keys is None or k in keys:
                    items += its
        return items

    # common (both-scoreable) decision set per tier, for a fair head-to-head
    common = {tier: set(scored["sage3t"][tier]) & set(scored["xgpp"][tier])
              for tier in ("3T", "rollout")}

    out = {"processed_seeds": sorted(processed_seeds), "n_considered": n_considered,
           "bots": {}, "common_rollout": {}}
    for bot in BOTS:
        by_tier = {}
        for tier in ("3T", "rollout"):
            by_tier[tier] = {"pr": agg(flat(bot, [tier])),
                             "mismatch": mismatch[bot][tier]}
        out["bots"][bot] = {"combined": agg(flat(bot, ["3T", "rollout"])),
                            "by_tier": by_tier}
        out["common_rollout"][bot] = agg(flat(bot, ["rollout"], common["rollout"]))
    out["common_rollout"]["n_keys"] = len(common["rollout"])
    return out


def _fmt(a: dict) -> str:
    return (f"PR={a['total_pr']:.2f} (checker={a['checker_pr']:.2f} "
            f"cube={a['cube_pr']:.2f}) n={a['n_decisions']} "
            f"[{a['n_checker']}c+{a['n_cube']}q] blunders={a['blunders']['total']}")


NAMES = {"sage3t": "Neongammon 3T", "xgpp": "XG Roller++"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    xbc.add_benchmark_args(ap)
    ap.add_argument("--json", action="store_true", help="dump raw result JSON")
    args = ap.parse_args(argv)

    res = score(args.benchmark, args.match_length)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    seeds = res["processed_seeds"]
    print(f"\nXG-referenced benchmark PR ({args.benchmark})")
    print("  reference: 3T-tier -> XG Roller++, rollout-tier -> XG full rollout")
    print(f"  {len(seeds)} processed seeds: {seeds}")
    print(f"  {res['n_considered']} scoreable decisions (3T + rollout tiers)\n")
    for bot in BOTS:
        b = res["bots"][bot]
        print(f"{NAMES[bot]}:")
        print(f"  combined : {_fmt(b['combined'])}")
        for tier in ("3T", "rollout"):
            t = b["by_tier"][tier]
            note = "  <- XG Roller++ IS the reference here (PR~0 by construction)" \
                if (bot == "xgpp" and tier == "3T") else ""
            print(f"  {tier:>7} : {_fmt(t['pr'])} mismatch={t['mismatch']}{note}")
        print()
    print("Head-to-head on the rollout tier (the only tier where neither player is "
          "the reference),")
    print(f"restricted to the {res['common_rollout']['n_keys']} decisions BOTH players "
          "can be scored on:")
    for bot in BOTS:
        print(f"  {NAMES[bot]:>12}: {_fmt(res['common_rollout'][bot])}")


if __name__ == "__main__":
    sys.exit(main())
