#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Dispute analysis: Neongammon 3T vs XG Roller++ on positions where they disagree.

For every rollout-tier position we have BOTH a Neongammon full rollout (the benchmark
reference) and an XG full rollout (xg_results/rollout.jsonl), find the ones where
Neongammon 3T and XG Roller++ make DIFFERENT decisions, and ask: which bot is closer to
each rollout? Reported separately for the Neongammon rollout and the XG rollout.

Per rollout benchmark, over the disputed positions:
  - fraction where Neongammon 3T's decision matches the rollout's best,
  - fraction where XG Roller++'s decision matches the rollout's best,
  - fraction where neither does (rollout prefers a third option),
  - average equity error of each bot vs that rollout.

Decisions: checker = the chosen move; cube = the action (ND / Double-Take /
Double-Pass). Neongammon 3T pick from build/stage2_3t.jsonl; XG Roller++ pick from the
seed_<N>_pp.xg batch-analyze file. Cube actions from each side's nd/dt/dp.

Coverage: a bot's pick can only be scored against a rollout if that rollout
actually rolled it. The XG rollout rolled both bots' picks (forced via the flag
policy); the Neongammon rollout only rolled Neongammon's own filter survivors, so XG
Roller++'s pick is sometimes absent (Neongammon's filter pruned it). To keep the two
comparisons cleanly comparable, both run on the SAME common set: disputed
positions where both bots' picks were rolled by BOTH rollouts. Disputes failing
that (a pick -- usually XG's -- missing from a rolled set) are excluded from both
and counted.

Usage:
  python scripts/xg_dispute_analysis.py --benchmark money
"""

import argparse
import sys
from pathlib import Path

import benchmark_common as bc
import xg_batch_common as xbc


def _rolled_map(moves, level_tag):
    """{board_tuple: equity} for moves actually rolled (eval_level == level_tag)."""
    return {tuple(m["board"]): m["equity"] for m in moves
            if m.get("eval_level") == level_tag}


def _cube_label(should_double, should_take):
    """Discrete cube action: 'ND', 'D/T', or 'D/P'."""
    return ("D/T" if should_take else "D/P") if should_double else "ND"


def _cube_error(decision, rollout, action):
    """Doubler's plus receiver's equity error of a cube action, by the rollout."""
    return sum(s["error"] for s in bc.score_cube_action(decision, rollout, *action))


class Tally:
    def __init__(self):
        self.n = 0
        self.sage_correct = 0
        self.xg_correct = 0
        self.neither = 0
        self.sage_err = 0.0
        self.xg_err = 0.0

    def add(self, sage_ok, xg_ok, sage_err, xg_err):
        self.n += 1
        self.sage_correct += sage_ok
        self.xg_correct += xg_ok
        self.neither += (not sage_ok and not xg_ok)
        self.sage_err += sage_err
        self.xg_err += xg_err

    def report(self, label):
        if not self.n:
            print(f"  {label}: (no covered disputed positions)")
            return
        n = self.n
        print(f"  {label}: n={n}")
        print(f"    Neongammon 3T correct:  {self.sage_correct/n:5.1%}   "
              f"XG Roller++ correct: {self.xg_correct/n:5.1%}   "
              f"neither: {self.neither/n:5.1%}")
        print(f"    avg error:  Neongammon 3T {self.sage_err/n:.4f}   "
              f"XG Roller++ {self.xg_err/n:.4f}   "
              f"(PR: {self.sage_err/n*500:.2f} vs {self.xg_err/n*500:.2f})")


def score(benchmark: str, match_length: int = 5, sage_picks: str | None = None) -> dict:
    """``sage_picks``: a ``scores/<label>.picks.jsonl`` ({key, kind, pick}) giving
    Neongammon 3T's choices directly (a recorded checker board / double-take pair);
    without it the picks come from the build's stage2_3t.jsonl."""
    paths = xbc.paths_for(benchmark, match_length)
    by_key = {d["key"]: d for d in xbc.load_decisions(paths)}
    xro = xbc.load_cache(paths.cache_file("rollout"))
    stage2 = xbc.load_cache(paths.stage2_file)
    if sage_picks:
        # Shape the recorded picks like stage2 records: a one-move list for
        # checker picks, and nd/dt/dp that encode the recorded cube action.
        stage2 = {}
        for r in xbc.load_cache(Path(sage_picks)).values():
            if r.get("pick") is None:
                continue
            if r["kind"] == "checker":
                stage2[r["key"]] = {"moves": [{"board": r["pick"], "equity": 0.0}]}
            else:
                sd, st = r["pick"]["should_double"], r["pick"]["should_take"]
                # xbc.cube_action: (min(dt, dp) > nd, dt <= dp)
                stage2[r["key"]] = {"equity_nd": 0.0 if sd else 1.0,
                                    "equity_dt": 0.5 if st else 1.5, "equity_dp": 1.0}

    decs = [by_key[k] for k in xro if k in by_key and by_key[k]["tier"] == bc.TIER_ROLLOUT]
    xgpp = {}
    for seed, seed_decs in xbc.group_by_seed(decs).items():
        xgpp.update(xbc.xg_level_picks(paths, "rollerpp", seed, seed_decs))

    chk = {"sage": Tally(), "xg": Tally(), "disputed": 0,
           "excluded": 0, "no_pick": 0}
    cube = {"sage": Tally(), "xg": Tally(), "disputed": 0}

    for d in decs:
        key = d["key"]
        r = xro[key]
        s2 = stage2.get(key)
        xp = xgpp.get(key)
        if not s2 or not xp:
            continue

        if d["kind"] == "checker":
            if not s2.get("moves") or "checker" not in xp:
                chk["no_pick"] += 1
                continue
            sage_pick = xbc.best_move(s2)
            xg_pick = xp["checker"]
            if sage_pick == xg_pick:
                continue  # not disputed
            chk["disputed"] += 1

            # Common set: both bots' picks must be rolled by BOTH rollouts, so the
            # XG-rollout and Neongammon-rollout comparisons run on the identical set of
            # positions (same n) and are directly comparable. The XG rollout rolled
            # both picks by design; the Neongammon rollout only rolled its own filter
            # survivors, so this drops disputes where a pick (usually XG's) wasn't
            # a Neongammon rollout candidate.
            xg_rolled = _rolled_map(r["moves"], "rollout")
            sage_rolled = _rolled_map(d["moves"], "Rollout")
            if not (sage_pick in xg_rolled and xg_pick in xg_rolled
                    and sage_pick in sage_rolled and xg_pick in sage_rolled):
                chk["excluded"] += 1
                continue
            for tag, rolled in (("xg", xg_rolled), ("sage", sage_rolled)):
                best_b = max(rolled, key=rolled.get)
                best = rolled[best_b]
                chk[tag].add(sage_pick == best_b, xg_pick == best_b,
                             best - rolled[sage_pick], best - rolled[xg_pick])

        else:  # cube
            if "cube" not in xp:
                continue
            sage_action, xg_action = xbc.cube_action(s2), xp["cube"]
            s_label, x_label = _cube_label(*sage_action), _cube_label(*xg_action)
            if s_label == x_label:
                continue
            cube["disputed"] += 1
            for tag, rollout in (("xg", r), ("sage", d)):
                opt = _cube_label(*xbc.cube_action(rollout))
                cube[tag].add(s_label == opt, x_label == opt,
                              _cube_error(d, rollout, sage_action),
                              _cube_error(d, rollout, xg_action))

    return {"n_positions": len(decs), "checker": chk, "cube": cube}


def print_report(data: dict, benchmark: str) -> None:
    """Print the dispute report. Shared by main() and xg_benchmark_report."""
    chk, cube = data["checker"], data["cube"]
    print(f"Dispute analysis: Neongammon 3T vs XG Roller++ ({benchmark})")
    print(f"  {data['n_positions']} positions with both a Neongammon and an XG full rollout.")
    print("  On positions where the two bots pick DIFFERENT decisions, which bot is")
    print("  closer to each rollout? (Neongammon rollout vs XG rollout scored separately.)\n")
    scored = chk["xg"].n
    print(f"CHECKER: {chk['disputed']} disputed positions "
          f"({scored} scored on the common set where both picks were rolled by both "
          f"rollouts; {chk['excluded']} excluded)")
    chk["xg"].report("vs XG rollout")
    chk["sage"].report("vs Neongammon rollout")
    print()
    print(f"CUBE: {cube['disputed']} disputed positions (bots pick different cube actions)")
    cube["xg"].report("vs XG rollout")
    cube["sage"].report("vs Neongammon rollout")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    xbc.add_benchmark_args(ap)
    ap.add_argument("--sage-picks", default=None, help="scores/<label>.picks.jsonl with Neongammon 3T's recorded picks")
    args = ap.parse_args(argv)
    print_report(score(args.benchmark, args.match_length, args.sage_picks), args.benchmark)


if __name__ == "__main__":
    sys.exit(main())
