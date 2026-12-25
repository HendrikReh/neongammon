# SPDX-License-Identifier: MPL-2.0
"""Judge unclear cube decisions with full-game Stage 13 rollouts of this build.

    python scripts/experiments/stage13_pr/cube_referee.py --set money --games 1-250 --every 4

Both benchmark files rolled out no double and double/take on one shared board, which
favours doubling. This script rolls them out again with a board each, to the end of the
game, 2-ply checker and cube play throughout. A decision is unclear if the two files or
any scored label disagree on it, or if a file puts it within ``--gap``. Every position gets
two rollouts with independent dice, so ``measure.py report`` can cancel their noise.
Results go to ``logs/stage13_pr/references/<set>/cubes.jsonl``; existing ones are kept.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import measure

bc = measure.bc
SEEDS = (20261224, 20261225)


def action(entry):
    """What the referee behind ``entry`` would do: (double, take), None where it does not count."""
    nd, dt, dp = entry["equity_nd"], entry["equity_dt"], entry["equity_dp"]
    return answer(entry, {"should_double": min(dt, dp) > nd, "should_take": dt <= dp})


def answer(entry, pick):
    return (pick["should_double"] if entry.get("has_double") else None,
            pick["should_take"] if entry.get("has_take") else None)


def unclear(which, keys, gap):
    """The cube decisions among ``keys`` that need a rollout."""
    judges = [measure.reference(which, r) for r in ("stage11", "stage13")]
    labels = [measure.load_picks(which, p.name.removesuffix(".picks.jsonl"))
              for p in (measure.OUT / which).glob("[nchsfg]-*.picks.jsonl")]
    out = []
    for key in keys:
        entry = judges[1][key]
        if entry["kind"] != "cube":
            continue
        actions = {action(j[key]) for j in judges} | {answer(entry, p[key]) for p in labels if key in p}
        if len(actions) > 1 or min(bc._gap_for(j[key]) for j in judges) < gap:
            out.append(entry)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=measure.DATA, required=True)
    parser.add_argument("--games", type=measure.game_range, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--parts", type=int, nargs="+", default=[0])
    parser.add_argument("--gap", type=float, default=0.04)
    parser.add_argument("--build", default=measure.ROOT / "build")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--count", action="store_true", help="Only print how many rollouts are missing")
    args = parser.parse_args()

    path = measure.cube_reference_path(args.set)
    done = {(r["key"], r["seed"]) for r in map(json.loads, path.open())} if path.exists() else set()
    sample = json.loads(measure.subset(args.set, args.games, args.every, parts=args.parts).read_text())["decisions"]
    entries = unclear(args.set, {d["key"]: d for d in sample}, args.gap)
    jobs = [(e, s) for s in SEEDS for e in entries if (e["key"], s) not in done]
    print(f"{args.set}: {len(entries)} unclear cube positions, {len(jobs)} rollouts to run", flush=True)
    if args.count:
        return
    measure.load_engine(args.build)
    from neongammon import BgBotAnalyzer
    from neongammon.weights import WeightConfig

    analyzers = {s: BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="rollout",
                                  n_trials=1296, truncation_depth=0, decision_ply=2, late_ply=2,
                                  parallel_threads=1, seed=s) for s in SEEDS}

    def run(job):
        e, seed = job
        rules = ({k: e[k] for k in ("away1", "away2", "is_crawford")} if args.set == "match"
                 else {"jacoby": True, "beaver": True})
        r = analyzers[seed].cube_action(e["board"], cube_value=e["cube_value"], cube_owner=e["cube_owner"], **rules)
        return dict(key=e["key"], seed=seed, equity_nd=r.equity_nd, equity_dt=r.equity_dt, equity_dp=r.equity_dp,
                    gap_se=r.equity_double_gap_se)

    with ThreadPoolExecutor(args.threads) as pool, path.open("a") as out:
        for row in pool.map(run, jobs):
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
