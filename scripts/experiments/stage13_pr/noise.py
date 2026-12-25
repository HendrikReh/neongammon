# SPDX-License-Identifier: MPL-2.0
"""Do more trials make the (7, 21) rollouts better? Repeats them with other seeds and pools the results.

    python scripts/experiments/stage13_pr/noise.py score --kind checker --threads 4
    python scripts/experiments/stage13_pr/noise.py report --kind checker

Checker plays: the close plays of matches 66-130 that ``cutoff.py`` scored with "2T, 7 and 21" and that have an
earlier 2T pick (``--old``). Cubes: the unclear ones of ``cutoff.py``, with "3T, 7 and 21". Both have 360 trials.
Pooling n seeds gives n times the trials. Rows go to ``logs/stage13_pr/match/seeds-<kind>.jsonl``.
"""

from __future__ import annotations

import argparse
import itertools

import cutoff
import fresh
import measure
import numpy as np

SEEDS = (43, 44, 45)  # cutoff.py used 42, the default
BASE = {"checker": "2T, 7 and 21", "cube": "3T, 7 and 21"}
OPTIONS = {"checker": cutoff.VARIANTS["2T, 7 and 21"], "cube": cutoff._3T | dict(truncation_depth=(7, 21))}


def rows_path(kind):
    return measure.OUT / "match" / f"seeds-{kind}.jsonl"


def scored(args):
    """``[(pair, first values), ...]`` of the positions that ``cutoff.py`` scored."""
    first = {r["key"]: r["values"] for r in fresh.rows_of(measure.OUT / "match" / f"cutoff-{args.kind}.jsonl")
             if r["variant"] == BASE[args.kind]}
    games = (66, 130) if args.kind == "checker" else (1, 130)
    old = measure.load_picks("match", args.old) if args.kind == "checker" else first
    return [(p, first[p[0]["key"]]) for p in cutoff.positions("match", args.kind, games)
            if p[0]["key"] in first and p[0]["key"] in old]


def score(args):
    measure.load_engine(args.build)
    from bgbot_cpp import TrialEvalConfig
    from neongammon import BgBotAnalyzer

    options = dict(OPTIONS[args.kind])
    if "cube" in options:
        options["cube"] = TrialEvalConfig(ply=options["cube"])
    engines = {s: BgBotAnalyzer(eval_level="rollout", parallel_threads=1, seed=s, **options) for s in SEEDS}
    done = {(r["key"], r["seed"]) for r in fresh.rows_of(rows_path(args.kind))}

    def ask(job):
        e, seed = job
        if args.kind == "cube":
            c = engines[seed].cube_action(e["board"], **fresh.rules(e))
            return dict(key=e["key"], seed=seed, values=[c.equity_nd, c.equity_dt, c.equity_double_gap_se])
        moves = engines[seed].checker_play(e["board"], *e["dice"], **fresh.rules(e)).moves
        return dict(key=e["key"], seed=seed,
                    values=[[list(m.board), m.equity, m.std_error] for m in moves if m.eval_level == "Rollout"])

    jobs = [(p[0], s) for p, _ in scored(args) for s in SEEDS if (p[0]["key"], s) not in done]
    fresh.run_all(ask, jobs, args.threads, rows_path(args.kind))


def pooled(n):
    return [list(q) for q in itertools.combinations(range(len(SEEDS) + 1), n)]


def cube_row(pair, runs):
    """``(noise, squared error of one run, of all runs, losses by number of runs)``."""
    runs = np.array([r[:2] for r in runs])
    gap = runs[:, 1] - runs[:, 0]
    truth = np.mean([x["equity_dt"] - x["equity_nd"] for x in pair])
    losses = [np.mean([cutoff.cube_errors(pair, tuple(runs[q].mean(0)))[1] for q in pooled(n)])
              for n in range(1, len(runs) + 1)]
    return gap.var(ddof=1), np.mean((gap - truth) ** 2), (gap.mean() - truth) ** 2, losses


def checker_row(pair, runs):
    runs = [{tuple(r[0]): r[1] for r in run} for run in runs]
    file = {tuple(m["board"]): m["equity"] for m in pair[0]["moves"]}
    exact = {tuple(m["board"]) for m in pair[0]["moves"] if m["eval_level"] == "Rollout"}
    both = [b for b in runs[0] if b in exact and all(b in r for r in runs)]
    shared = [b for b in runs[0] if b in file and all(b in r for r in runs)]
    if len(both) < 2 or any(max(r, key=r.get) not in file for r in runs):
        return None
    x = np.array([[r[b] for b in both] for r in runs])
    x -= x.mean(1, keepdims=True)
    f = np.array([file[b] for b in both])
    f -= f.mean()
    free = len(both) / (len(both) - 1)
    losses = [np.mean([max(file.values()) - file[max(shared, key=lambda b: sum(runs[i][b] for i in q))]
                       for q in pooled(n)]) for n in range(1, len(runs) + 1)]
    return x.var(0, ddof=1).mean() * free, np.mean((x - f) ** 2) * free, np.mean((x.mean(0) - f) ** 2) * free, losses


def report(args):
    more = {}
    for r in fresh.rows_of(rows_path(args.kind)):
        more.setdefault(r["key"], {})[r["seed"]] = r["values"]
    old = measure.load_picks("match", args.old) if args.kind == "checker" else {}
    judge = cube_row if args.kind == "cube" else checker_row
    rows = []
    for pair, first in scored(args):
        e = pair[0]
        runs = more.get(e["key"], {})
        row = judge(pair, [first, *(runs[s] for s in SEEDS)]) if len(runs) == len(SEEDS) else None
        if row:
            base = []
            if old:
                file = {tuple(m["board"]): m["equity"] for m in e["moves"]}
                base = [max(file.values()) - file[tuple(old[e["key"]])]]
            rows.append((e["seed"], *row[:3], *(500 * x for x in (*base, *row[3]))))
    t = np.array(rows)
    noise, one, every = np.sqrt(t[:, 1:4].mean(0))
    print(f"{len(t)} positions. rms: dice noise at 360 trials {noise:.5f}, against the referee {one:.5f}, all seeds {every:.5f}")
    match = np.unique(t[:, 0], return_inverse=True)[1]
    table = np.stack([np.bincount(match, w) for w in (None, *t[:, 4:].T)], 1)
    draws = table[np.random.default_rng(5).integers(0, len(table), (20000, len(table)))].sum(1)
    names = [*(["earlier 2T"] if old else []), *(f"{360 * n} trials" for n in range(1, len(SEEDS) + 2))]
    for i, name in enumerate(names, 1):
        low, high = np.percentile((draws[:, i] - draws[:, 1]) / draws[:, 0], [2.5, 97.5])
        print(f"  {name:12} loss {t[:, 3 + i].mean():.3f}  against {names[0]} "
              f"{(t[:, 3 + i] - t[:, 4]).mean():+.3f} [{low:+.3f}, {high:+.3f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("score", "report"))
    parser.add_argument("--kind", choices=("cube", "checker"), required=True)
    parser.add_argument("--old", default="f-2t+g-2t")
    parser.add_argument("--build", default=measure.ROOT / "build")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    {"score": score, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
