# SPDX-License-Identifier: MPL-2.0
"""Error of truncated rollouts against full ones, by where they stop.

    python scripts/experiments/stage13_pr/cutoff.py score --kind cube --set match --threads 2
    python scripts/experiments/stage13_pr/cutoff.py report --kind cube --set match

Cubes: the unclear positions that ``cube_referee.py`` rolled out to the end, against the mean
of its two rollouts. Checker plays: ``--limit`` close plays that the Stage 13 file rolled out to
the end, against the file. ``mean of A and B`` averages two scored variants, move by move.
Results go to ``logs/stage13_pr/<set>/cutoff-<kind>.jsonl``; existing ones are kept.
"""

from __future__ import annotations

import argparse
import json

import measure
import numpy as np

_2T = dict(n_trials=360, decision_ply=2, late_ply=1, late_threshold=1, truncation_ply=2, cube=2,
           filter_max_moves=6, filter_threshold=0.10)
_3T = dict(n_trials=360, decision_ply=3, late_ply=2, late_threshold=2, truncation_ply=3,
           filter_max_moves=6, filter_threshold=0.10)
VARIANTS = {
    "2T": "truncated2",
    "2T, depth 15": _2T | dict(truncation_depth=15),
    "2T, depth 21": _2T | dict(truncation_depth=21),
    "2T, 7 and 21": _2T | dict(truncation_depth=(7, 21)),
    "3T": _3T | dict(truncation_depth=7),
    "3T, depth 8": _3T | dict(truncation_depth=8),
    "3T, 7 and 21": "truncated3",
}
MEANS = (("3T", "3T, depth 8"), ("2T", "2T, depth 21"), ("3T", "2T, depth 21"))


def positions(which, kind, games=(1, 500), limit=None):
    """``[(entry, entry), ...]``: the two judgements of each position, in a fixed random order."""
    if kind == "cube":
        pairs = measure.referees(which, "stage13-cubes")
        keys = {json.loads(line)["key"] for line in measure.cube_reference_path(which).open()}
        found = [pairs[k] for k in keys]
    else:
        found = [(e, e) for e in measure.reference(which, "stage13").values()
                 if e["kind"] == "checker" and e["tier"] == "rollout"
                 and sum(m["eval_level"] == "Rollout" for m in e["moves"]) > 1]
    found = [p for p in found if games[0] <= p[0]["seed"] <= games[1]]
    return sorted(found, key=lambda p: p[0]["key"])[:limit]


def path_of(args):
    return measure.OUT / args.set / f"cutoff-{args.kind}.jsonl"


def score(args):
    measure.load_engine(args.build)
    from bgbot_cpp import TrialEvalConfig
    from neongammon import BgBotAnalyzer
    from neongammon.weights import WeightConfig

    path = path_of(args)
    done = {(r["key"], r["variant"]) for r in map(json.loads, path.open())} if path.exists() else set()
    weights = WeightConfig.from_model("stage13")
    analyzers = {}
    for name in args.variants:
        o = VARIANTS[name]
        level = dict(eval_level=o) if isinstance(o, str) else dict(o, eval_level="rollout")
        if "cube" in level:
            level["cube"] = TrialEvalConfig(ply=level["cube"])
        analyzers[name] = BgBotAnalyzer(weights=weights, parallel_threads=args.threads, **level)
    with path.open("a") as out:
        for e, _ in positions(args.set, args.kind, args.games, args.limit):
            rules = ({k: e[k] for k in ("away1", "away2", "is_crawford")} if args.set == "match"
                     else {"jacoby": True, "beaver": True})
            rules |= dict(cube_value=e["cube_value"], cube_owner=e["cube_owner"])
            for name, analyzer in analyzers.items():
                if (e["key"], name) in done:
                    continue
                row = dict(key=e["key"], variant=name)
                if args.kind == "cube":
                    c = analyzer.cube_action(e["board"], **rules)
                    row["values"] = [c.equity_nd, c.equity_dt]
                else:
                    moves = analyzer.checker_play(e["board"], *e["dice"], **rules).moves
                    row["values"] = [[list(m.board), m.equity] for m in moves if m.eval_level == "Rollout"]
                out.write(json.dumps(row) + "\n")
                out.flush()


def mean_of(kind, a, b):
    if kind == "cube":
        return [(x + y) / 2 for x, y in zip(a, b, strict=True)]
    other = {tuple(board): v for board, v in b}
    return [[board, (v + other[tuple(board)]) / 2] for board, v in a if tuple(board) in other]


def cube_errors(pair, values):
    a, b = pair
    nd, dt = values
    pick = {"should_double": bool(min(dt, a["equity_dp"]) > nd), "should_take": bool(dt <= a["equity_dp"])}
    gap = [(x["equity_dt"] - x["equity_nd"]) for x in pair]
    return [(dt - nd) - sum(gap) / 2], sum(e for _, e in measure.errors(pair, pick, True))


def checker_errors(pair, values):
    """Errors of the equity differences between the moves that both sides rolled out."""
    truth = {tuple(m["board"]): m["equity"] for m in pair[0]["moves"] if m["eval_level"] == "Rollout"}
    both = [(v, truth[tuple(board)]) for board, v in values if tuple(board) in truth]
    v, t = np.array(both).T if len(both) > 1 else np.zeros((2, 1))
    pick = max(values, key=lambda x: x[1])[0]
    return list((v - v.mean()) - (t - t.mean())), measure.errors(pair, pick, False)[0][1]


def report(args):
    rows = {}
    for r in map(json.loads, path_of(args).open()):
        rows.setdefault(r["key"], {})[r["variant"]] = r["values"]
    names = [n for n in args.variants if any(n in r for r in rows.values())]
    found = [p for p in positions(args.set, args.kind, args.games, args.limit)
             if set(names) <= set(rows.get(p[0]["key"], ()))]
    table = {n: [rows[p[0]["key"]][n] for p in found] for n in names}
    for a, b in MEANS:
        if a in names and b in names:
            table[f"mean of {a} and {b}"] = [mean_of(args.kind, x, y) for x, y in zip(table[a], table[b], strict=True)]
    judge = cube_errors if args.kind == "cube" else checker_errors
    print(f"\n{args.set} {args.kind}: {len(found)} positions. Error of the equity differences, loss per position x 500")
    draws = np.random.default_rng(20261224).integers(0, len(found), (10000, len(found)))
    base = None
    for name, values in table.items():
        judged = [judge(p, v) for p, v in zip(found, values, strict=True)]
        square = np.array([np.mean(np.square(e)) for e, _ in judged])
        loss = 500 * np.array([x for _, x in judged])
        line = f"  {name:32} rms {square.mean() ** 0.5:.5f}  loss {loss.mean():.3f}"
        if args.kind == "cube":
            line += f"  mean gap error {np.mean([e[0] for e, _ in judged]):+.4f}"
        if base is not None:
            r = square[draws].mean(1) ** 0.5 - base[0][draws].mean(1) ** 0.5
            d = (loss - base[1])[draws].mean(1)
            line += "  against {}: rms {:+.5f} [{:+.5f}, {:+.5f}], loss {:+.3f} [{:+.3f}, {:+.3f}]".format(
                names[0], square.mean() ** 0.5 - base[0].mean() ** 0.5, *np.percentile(r, [2.5, 97.5]),
                (loss - base[1]).mean(), *np.percentile(d, [2.5, 97.5]))
        else:
            base = square, loss
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("score", "report"))
    parser.add_argument("--set", choices=measure.DATA, required=True)
    parser.add_argument("--kind", choices=("cube", "checker"), required=True)
    parser.add_argument("--games", type=measure.game_range, default=(1, 500))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--build", default=measure.ROOT / "build")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    {"score": score, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
