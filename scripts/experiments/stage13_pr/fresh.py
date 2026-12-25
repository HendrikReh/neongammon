# SPDX-License-Identifier: MPL-2.0
"""PR of one engine setting on freshly played five-point matches.

    python scripts/experiments/stage13_pr/fresh.py play --run final --first 200001 --matches 60 --threads 10
    python scripts/experiments/stage13_pr/fresh.py pick --run final --threads 10
    python scripts/experiments/stage13_pr/fresh.py judge --run final --count
    python scripts/experiments/stage13_pr/fresh.py judge --run final --threads 10
    python scripts/experiments/stage13_pr/fresh.py grade --run final

``play`` lets 3-ply play itself and records its decisions, by the rules of the shipped
benchmark. Each position counts once, and positions of the shipped benchmark are left out.
``pick`` asks the engine setting. ``judge`` rolls out every choice that could be right, to
the end of the game with 2-ply play, twice with independent dice that the engine never
used. ``grade`` averages two estimates of each loss: the best choice by the mean of both
rollouts against the pick, which is too high, and the best choice of each rollout priced
by the other one, which is too low. On the old matches their mean was right to 0.005 PR.

``borrow`` fills a run with old positions instead, to compare ``grade`` with their file.
Everything goes to ``logs/stage13_pr/fresh/<run>/`` and resumes from there.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import measure
import numpy as np

bc = measure.bc
SEEDS = (31337001, 31337002)
TRIALS = 648
# A choice counts as possibly right within these margins of the engine's and of 3-ply's best.
ENGINE_GAP, SEARCH_GAP, CUBE_GAP, MOST_MOVES = 0.03, 0.02, 0.10, 10


def setting(threads=1):
    """The engine under test: ``(checker analyzer, cube analyzer)``."""
    from bgbot_cpp import TrialEvalConfig
    from neongammon import BgBotAnalyzer
    from neongammon.weights import WeightConfig

    weights = WeightConfig.from_model("stage13")
    checker = BgBotAnalyzer(weights=weights, parallel_threads=threads, eval_level="rollout", n_trials=1296,
                            truncation_depth=(7, 21), decision_ply=2, late_ply=1, late_threshold=1,
                            truncation_ply=2, cube=TrialEvalConfig(ply=2), filter_max_moves=10, filter_threshold=0.06)
    return checker, BgBotAnalyzer(weights=weights, parallel_threads=threads, eval_level="truncated3")


def rows_of(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def run_all(work, jobs, threads, path):
    with ThreadPoolExecutor(threads) as pool, path.open("a") as out:
        for row in pool.map(work, jobs):
            out.write(json.dumps(row) + "\n")
            out.flush()


def rules(e):
    return {k: e[k] for k in ("away1", "away2", "is_crawford", "cube_value", "cube_owner")}


def _play_one(seed, build):
    measure.load_engine(build)
    import benchmark_match as bm

    return seed, bm._simulate_match_and_capture(seed, 5, 1)[0]


def play(args, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "positions.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists")
    seen = {d["key"] for d in bc._read_dataset(measure.DATA["match"])["decisions"]}
    tmp = path.with_suffix(".tmp")
    with ProcessPoolExecutor(args.threads) as pool, tmp.open("w") as out:
        seeds = range(args.first, args.first + args.matches)
        for _, decisions in pool.map(_play_one, seeds, [args.build] * len(seeds)):
            for d in decisions:
                if d["key"] not in seen:
                    seen.add(d["key"])
                    out.write(json.dumps(d) + "\n")
    tmp.rename(path)


def borrow(args, folder):
    folder.mkdir(parents=True, exist_ok=True)
    sample = json.loads(measure.subset("match", args.games, args.every, parts=args.parts).read_text())["decisions"]
    with (folder / "positions.jsonl").open("x") as out:
        for d in sample:
            out.write(json.dumps(d) + "\n")


def pick(args, folder):
    measure.load_engine(args.build)
    checker, cube = setting()
    path = folder / "picks.jsonl"
    done = {r["key"] for r in rows_of(path)}

    def ask(e):
        if e["kind"] == "cube":
            c = cube.cube_action(e["board"], **rules(e))
            return dict(key=e["key"], pick=dict(should_double=c.should_double, should_take=c.should_take),
                        equity_nd=c.equity_nd, equity_dt=c.equity_dt, equity_dp=c.equity_dp)
        moves = checker.checker_play(e["board"], *e["dice"], **rules(e)).moves
        return dict(key=e["key"], pick=list(moves[0].board),
                    moves=[[list(m.board), m.equity] for m in moves if m.eval_level == "Rollout"])

    run_all(ask, [e for e in rows_of(folder / "positions.jsonl") if e["key"] not in done], args.threads, path)


def choices(e, row):
    """The moves that could be right, the pick among them, or whether a cube decision is unclear."""
    if e["kind"] == "cube":
        gap = min(bc._gap_for(e), bc._gap_for({**e, **{k: row[k] for k in ("equity_nd", "equity_dt", "equity_dp")}}))
        search = [max(v, key=v.get) for _, v, _ in measure.options(e, row["pick"])]
        return gap < CUBE_GAP or search != [c for _, _, c in measure.options(e, row["pick"])]
    top = tuple(row["pick"])
    engine = [(row["moves"][0][1] - v, tuple(b)) for b, v in row["moves"] if row["moves"][0][1] - v < ENGINE_GAP]
    search = [(e["moves"][0]["equity"] - m["equity"], tuple(m["board"])) for m in e["moves"]
              if e["moves"][0]["equity"] - m["equity"] < SEARCH_GAP]
    order = [top, *(b for _, b in sorted(engine)), *(b for _, b in sorted(search))]
    return list(dict.fromkeys(order))[:MOST_MOVES]


def judge(args, folder):
    entries = {e["key"]: e for e in rows_of(folder / "positions.jsonl")}
    path = folder / "rollouts.jsonl"
    done = {(r["key"], r["seed"], tuple(r["board"] or ())) for r in rows_of(path)}
    jobs = []
    for row in rows_of(folder / "picks.jsonl"):
        e = entries[row["key"]]
        found = choices(e, row)
        boards = [()] * bool(found) if e["kind"] == "cube" else found if len(found) > 1 else []
        jobs += [(e, s, b) for s in SEEDS for b in boards if (e["key"], s, b) not in done]
    moves = sum(bool(b) for _, _, b in jobs)
    print(f"{moves} moves and {len(jobs) - moves} cube positions to roll out, both seeds together", flush=True)
    if args.count:
        return
    measure.load_engine(args.build)
    from neongammon import BgBotAnalyzer
    from neongammon.weights import WeightConfig

    analyzers = {s: BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="rollout", n_trials=TRIALS,
                                  truncation_depth=0, decision_ply=2, late_ply=2, parallel_threads=1, seed=s)
                 for s in SEEDS}

    def roll(job):
        e, seed, board = job
        if board:
            r = analyzers[seed].post_move_analytics(list(board), **rules(e))
            return dict(key=e["key"], seed=seed, board=board, equity=r.cubeful_equity, se=r.cubeful_se)
        c = analyzers[seed].cube_action(e["board"], **rules(e))
        return dict(key=e["key"], seed=seed, board=None, equity_nd=c.equity_nd, equity_dt=c.equity_dt,
                    equity_dp=c.equity_dp, se=c.equity_double_gap_se)

    run_all(roll, jobs, args.threads, path)


def estimates(a, b, chosen):
    """Loss of ``chosen`` by two independent rollouts: ``(too high, too low)``."""
    mean = {c: (a[c] + b[c]) / 2 for c in a}
    crossed = (b[max(a, key=a.get)] - b[chosen] + a[max(b, key=b.get)] - a[chosen]) / 2
    return measure.loss(mean, chosen), crossed


def graded(folder):
    """``{(key, bucket, index): (match, too high, too low)}`` for every decision."""
    entries = {e["key"]: e for e in rows_of(folder / "positions.jsonl")}
    rolled = {}
    for r in rows_of(folder / "rollouts.jsonl"):
        value = r["equity"] if r["board"] else {k: r[k] for k in ("equity_nd", "equity_dt", "equity_dp")}
        rolled.setdefault(r["key"], {}).setdefault(r["seed"], {})[tuple(r["board"] or ())] = value
    out = {}
    for row in rows_of(folder / "picks.jsonl"):
        e = entries.pop(row["key"])
        found = choices(e, row)
        if e["kind"] == "checker":
            views = [("checker", None)]
            if len(found) > 1:
                a, b = ({m: rolled[e["key"]][s][m] for m in found} for s in SEEDS)
                views = [("checker", estimates(a, b, tuple(row["pick"])))]
        else:
            views = [(bucket, None) for bucket, _, _ in measure.options(e, row["pick"])]
            if found:
                a, b = (measure.options({**e, **rolled[e["key"]][s][()]}, row["pick"]) for s in SEEDS)
                views = [(bucket, estimates(va, vb, chosen))
                         for (bucket, va, chosen), (_, vb, _) in zip(a, b, strict=True)]
        for i, (bucket, pair) in enumerate(views):
            out[e["key"], bucket, i] = e["seed"], *(pair or (0.0, 0.0))
    if entries:
        raise SystemExit(f"{len(entries)} positions have no pick")
    return out


def grade(args, folder):
    found = graded(folder)
    rng = np.random.default_rng(20261224)
    for name in ("all", "checker", "cube"):
        rows = np.array([(s, h, lo) for (_, b, _), (s, h, lo) in found.items() if name in ("all", b)])
        if not len(rows):
            continue
        seeds, which = np.unique(rows[:, 0], return_inverse=True)
        table = np.stack([np.bincount(which, w) for w in (None, rows[:, 1], rows[:, 2])], axis=1)
        draws = table[rng.integers(0, len(seeds), (20000, len(seeds)))].sum(1)
        n, high, low = table.sum(0)
        pr = 250 * (draws[:, 1] + draws[:, 2]) / draws[:, 0]
        print(f"{name:8} {int(n):6} decisions, {len(seeds)} matches  PR {250 * (high + low) / n:.3f}  "
              f"[{np.percentile(pr, 2.5):.3f}, {np.percentile(pr, 97.5):.3f}]  "
              f"too high {500 * high / n:.3f}  too low {500 * low / n:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("play", "borrow", "pick", "judge", "grade"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--first", type=int, help="First match seed; the shipped matches are 1 to 130")
    parser.add_argument("--matches", type=int)
    parser.add_argument("--games", type=measure.game_range)
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--parts", type=int, nargs="+", default=[0])
    parser.add_argument("--count", action="store_true", help="Only print how many rollouts are missing")
    parser.add_argument("--build", default=measure.ROOT / "build")
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    globals()[args.command](args, measure.OUT / "fresh" / args.run)


if __name__ == "__main__":
    main()
