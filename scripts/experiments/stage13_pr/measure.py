# SPDX-License-Identifier: MPL-2.0
"""Score engine settings on the money and match rollout benchmarks, with paired game-level intervals.

    python scripts/experiments/stage13_pr/measure.py score --set money --level 3ply --label s13-3p
    python scripts/experiments/stage13_pr/measure.py report s13-3p s13-3p-wide

``score`` resumes from ``logs/stage13_pr/<set>/<label>.jsonl``. ``report`` prints each
label's PR with a 95% interval and its paired difference from the first label. Whole
games (matches in match play) are resampled, because decisions of one game are not
independent.

The final check of 2026-12-24, for ``--set match --games 66-130`` and ``--set money --games 251-500``::

    measure.py score --label g-2t --level truncated2 --cube-level truncated3 --every 4 --parts 3 --threads 10 ...
    cube_referee.py --every 4 --parts 3 ...
    move_referee.py --labels g-2t ...
    measure.py report g-2t --sets match --games 66-130 --corrected

It needs upstream's Stage 13 benchmark files (commit 456d3bf) in ``logs/stage13_pr/references/<set>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_common as bc

OUT = ROOT / "logs" / "stage13_pr"
DATA = {"money": ROOT / "data/money_benchmark/benchmark.json",
        "match": ROOT / "data/match_benchmark/5pt/benchmark.json"}


class Bot:
    """Benchmark bot with any analyzer options. Checker and cube play may use different levels.

    With ``escalate``, decisions closer than ``gap`` are settled by that level: moves
    within ``gap`` of the best (at most ``max_moves``) and close cube actions.
    """

    def __init__(self, level, cube_level, model, threads, options, escalate=None, gap=0.0, max_moves=3):
        from neongammon import BgBotAnalyzer, TrialEvalConfig
        from neongammon.weights import WeightConfig

        def make(name):
            extra = dict(options) if name == "rollout" else {}
            if "cube" in extra:
                extra["cube"] = TrialEvalConfig(ply=extra["cube"])
            return BgBotAnalyzer(weights=WeightConfig.from_model(model), eval_level=name,
                                 cubeful=True, parallel_threads=threads, **extra)

        self._checker = make(level)
        self._cube = self._checker if cube_level in (None, level) else make(cube_level)
        self._expert = make(escalate) if escalate else None
        self._gap, self._max_moves = gap, max_moves

    @staticmethod
    def _rules(match):
        if not match:
            return {"jacoby": True, "beaver": True}
        away1, away2, crawford = match
        return {"away1": away1, "away2": away2, "is_crawford": crawford}

    def checker_play(self, board, d1, d2, cube_value, cube_owner, *match):
        result = self._checker.checker_play(board, d1, d2, cube_value=cube_value,
                                            cube_owner=cube_owner, **self._rules(match))
        moves = [bc.CheckerCandidate(board=list(m.board), equity=m.equity) for m in result.moves]
        if self._expert is None:
            return moves
        close = [m for m in moves if moves[0].equity - m.equity < self._gap][:self._max_moves]
        if len(close) > 1:
            for m in close:
                m.equity = self._expert.post_move_analytics(
                    m.board, cube_value=cube_value, cube_owner=cube_owner, **self._rules(match)).cubeful_equity
            close.sort(key=lambda m: -m.equity)
            moves[:len(close)] = close
        return moves

    def cube_action(self, board, cube_value, cube_owner, *match):
        c = self._cube.cube_action(board, cube_value=cube_value, cube_owner=cube_owner,
                                   **self._rules(match))
        gaps = abs(c.equity_nd - min(c.equity_dt, c.equity_dp)), abs(c.equity_dt - c.equity_dp)
        if self._expert is not None and min(gaps) < self._gap:
            c = self._expert.cube_action(board, cube_value=cube_value, cube_owner=cube_owner,
                                         **self._rules(match))
        return bc.CubeAssessment(should_double=c.should_double, should_take=c.should_take)


def cache_path(which, label):
    return OUT / which / f"{label}.jsonl"


def subset(which, games, every, close_cubes=0.0, parts=(0,), keys=None):
    """Path of a dataset with the chosen games and every ``every``-th position.

    Positions are picked by their key, a hash, so the choice is random but fixed, and a
    sample with ``every=4`` contains the one with ``every=8``. ``parts`` picks other,
    disjoint samples of the same size: 0 to ``every - 1``. ``keys`` is a file with the
    keys to keep, one per line. With ``close_cubes``, only
    cube decisions that either referee puts within that gap. The wider ones were right at
    every level: none of 183 was missed at a gap of 0.10.
    """
    first, last = games
    data = bc._read_dataset(DATA[which])
    data["decisions"] = [d for d in data["decisions"]
                         if first <= d["seed"] <= last and int(d["key"][:8], 16) % every in parts]
    name = f"games{first}-{last}-every{every}"
    if tuple(parts) != (0,):
        name += "-part" + ".".join(map(str, parts))
    if keys:
        wanted = set(Path(keys).read_text().split())
        data["decisions"] = [d for d in data["decisions"] if d["key"] in wanted]
        name += f"-{Path(keys).stem}"
    if close_cubes:
        judges = [reference(which, referee) for referee in ("stage11", "stage13")]
        data["decisions"] = [d for d in data["decisions"] if d["kind"] == "cube"
                             and min(bc._gap_for(j[d["key"]]) for j in judges) < close_cubes]
        name += f"-cubes{close_cubes:g}"
    path = OUT / which / f"{name}.json"
    if not path.exists():
        # Several runs may create the same sample at once.
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
    return path


def game_range(text):
    first, last = text.split("-")
    return int(first), int(last)


def load_engine(directory):
    """Import ``bgbot_cpp`` from ``directory`` and fail if another copy was loaded."""
    directory = Path(directory).resolve()
    sys.path.insert(0, str(directory))
    import bgbot_cpp

    if Path(bgbot_cpp.__file__).resolve().parent != directory:
        raise SystemExit(f"loaded {bgbot_cpp.__file__}, expected a build in {directory}")
    print(f"engine: {bgbot_cpp.__file__}")


def score(args):
    load_engine(args.build)
    options = json.loads(args.options)
    bot = Bot(args.level, args.cube_level, args.model, args.engine_threads, options,
              args.escalate, args.gap, args.max_moves)
    result = bc.run_benchmark_pr(
        bot, dataset_path=subset(args.set, args.games, args.every, args.close_cubes, args.parts, args.keys),
        scores_dir=OUT / args.set, n_threads=args.threads,
        label=args.label, cache_path=cache_path(args.set, args.label),
        match_mode=args.set == "match", unit_name="games")
    bc._print_report(result)


def load_picks(which, label):
    """``{key: pick}`` of a scored label: the board, or the two cube answers.

    ``a+b`` takes the picks of ``a``, replaced by those of ``b`` where ``b`` has one.
    """
    picks = {}
    for part in label.split("+"):
        rows = bc._load_jsonl_by_key(cache_path(which, part).with_suffix(".picks.jsonl"))
        picks.update((k, r["pick"]) for k, r in rows.items())
    return picks


def options(entry, pick):
    """The choices ``entry`` offers: ``[(bucket, {choice: value}, chosen), ...]``."""
    if entry["kind"] == "checker":
        return [("checker", {tuple(m["board"]): m["equity"] for m in entry["moves"]}, tuple(pick))]
    nd, dt, dp = entry["equity_nd"], entry["equity_dt"], entry["equity_dp"]
    out = []
    if entry.get("has_double"):
        out.append(("cube", {True: min(dt, dp), False: nd}, pick["should_double"]))
    if entry.get("has_take"):
        out.append(("cube", {True: -dt, False: -dp}, pick["should_take"]))
    return out


def loss(values, chosen):
    return max(values.values()) - values[chosen]


def corrected_loss(a, b, chosen):
    """Loss of ``chosen`` with the noise of two independent referees cancelled.

    Their mean overstates the loss, because the best choice is picked by its own noise.
    Letting each price the other's favourite understates it, by twice as much for near ties.
    A single loss may come out negative; only the average over many decisions means something.
    """
    split = (b[max(a, key=a.get)] - b[chosen] + a[max(b, key=b.get)] - a[chosen]) / 2
    return (split + 2 * loss({c: (a[c] + b[c]) / 2 for c in a}, chosen)) / 3


def reference(which, referee):
    """``{key: entry}`` of a benchmark set as judged by Stage 11 or Stage 13 rollouts."""
    path = DATA[which] if referee == "stage11" else OUT / "references" / which / "benchmark.json"
    return bc._unique_by_key(bc._read_dataset(path)["decisions"])


def cube_reference_path(which):
    return OUT / "references" / which / "cubes.jsonl"


def move_reference_path(which):
    return OUT / "references" / which / "moves.jsonl"


def best_move(entry):
    return max(entry["moves"], key=lambda m: m["equity"])


def move_rollouts(which):
    """``{key: ({board: equity}, {board: equity})}`` by ``move_referee.py``, one dict per seed.

    Only boards that both seeds rolled out.
    """
    seeds = {}
    for line in move_reference_path(which).read_text().splitlines():
        row = json.loads(line)
        seeds.setdefault(row["key"], {}).setdefault(row["seed"], {})[tuple(row["board"])] = row["equity"]
    out = {}
    for key, values in seeds.items():
        if len(values) == 2:
            a, b = values.values()
            out[key] = {k: a[k] for k in a if k in b}, {k: b[k] for k in a if k in b}
    return out


def _with_moves(entry, equities):
    return {**entry, "moves": [{**m, "equity": equities[tuple(m["board"])]}
                               for m in entry["moves"] if tuple(m["board"]) in equities]}


def _reprice_unfair(entry, seeds):
    """Reprice the moves that the file priced at another level than its best move."""
    best = best_move(entry)
    judged = []
    for rolled in seeds:
        base = best["equity"] - rolled[tuple(best["board"])]
        judged.append({**entry, "moves": [
            {**m, "equity": base + rolled[tuple(m["board"])]}
            if tuple(m["board"]) in rolled and m["eval_level"] != best["eval_level"] else m
            for m in entry["moves"]]})
    return tuple(judged)


def _only_full_rollouts(entry, seeds):
    """Two judges that both rolled out every move they compare to the end of the game.

    The file and the mean of the two seeds where the file did so, otherwise the two seeds.
    """
    a, b = seeds
    if entry["tier"] == "rollout" and all(m["eval_level"] == "Rollout" for m in entry["moves"] if tuple(m["board"]) in a):
        return (_with_moves(entry, {tuple(m["board"]): m["equity"] for m in entry["moves"] if tuple(m["board"]) in a}),
                _with_moves(entry, {k: (a[k] + b[k]) / 2 for k in a}))
    return _with_moves(entry, a), _with_moves(entry, b)


def _better_rollout(entry, seeds):
    """The file where it rolled out all compared moves to the end, otherwise the two seeds.

    The file's full rollouts play at 3-ply and run until the standard error is about 0.0025.
    Those of ``move_referee.py`` play at 2-ply and have several times that error.
    """
    a, b = seeds
    if entry["tier"] == "rollout" and all(m["eval_level"] == "Rollout" for m in entry["moves"] if tuple(m["board"]) in a):
        return entry, entry
    return _with_moves(entry, a), _with_moves(entry, b)


def referees(which, name):
    """Two judgements per decision, ``{key: (entry, entry)}``.

    ``stage11`` and ``stage13`` are the benchmark files, twice the same. ``stage13-cubes``
    is the Stage 13 file with the unclear cube decisions replaced by the two rollouts of
    ``cube_referee.py``. The others also use the rollouts of ``move_referee.py``:
    ``stage13-rolled`` for the picks that the file priced at another level than its best
    move, ``stage13-full`` for every pick that is not the file's best move, and
    ``stage13-best`` for those that the file did not roll out to the end itself.
    """
    judge = {"stage13-rolled": _reprice_unfair, "stage13-full": _only_full_rollouts,
             "stage13-best": _better_rollout}.get(name)
    base = "stage13-cubes" if judge else name
    entries = reference(which, base.removesuffix("-cubes"))
    pairs = {k: (e, e) for k, e in entries.items()}
    if base.endswith("-cubes"):
        rollouts = {}
        for line in cube_reference_path(which).read_text().splitlines():
            row = json.loads(line)
            rollouts.setdefault(row["key"], []).append(row)
        for key, rows in rollouts.items():
            if len(rows) == 2:
                pairs[key] = tuple({**entries[key], **{f: r[f] for f in ("equity_nd", "equity_dt", "equity_dp")}}
                                   for r in rows)
    if judge:
        pairs.update((key, judge(entries[key], seeds)) for key, seeds in move_rollouts(which).items())
    return pairs


def errors(judges, pick, corrected):
    """``[(bucket, error), ...]`` of one decision."""
    a, b = judges
    out = []
    for (bucket, va, chosen), (_, vb, _) in zip(options(a, pick), options(b, pick), strict=True):
        if corrected:
            out.append((bucket, corrected_loss(va, vb, chosen)))
        else:
            out.append((bucket, loss({c: (va[c] + vb[c]) / 2 for c in va}, chosen)))
    return out


def _table(which, label, common, judges, seeds, bucket, corrected):
    """Per-game error sums and decision counts, in the order of ``seeds``."""
    picks = load_picks(which, label)
    index = {s: i for i, s in enumerate(seeds)}
    total, count = np.zeros(len(seeds)), np.zeros(len(seeds))
    for key in common:
        entry = judges[key][0]
        for b, e in errors(judges[key], picks[key], corrected):
            if bucket in (b, "all", entry["tier"]):
                total[index[entry["seed"]]] += e
                count[index[entry["seed"]]] += 1
    return total, count


def check_rolled_out(which, labels, keys):
    """Fail if a checker pick that is not the file's best move was not rolled out."""
    entries, rolled = reference(which, "stage13"), move_rollouts(which)
    for label in labels:
        picks = load_picks(which, label)
        missing = [k for k in keys if entries[k]["kind"] == "checker"
                   and errors((entries[k], entries[k]), picks[k], False)[0][1] > 0
                   and tuple(picks[k]) not in rolled.get(k, ({},))[0]]
        if missing:
            raise SystemExit(f"{which} {label}: {len(missing)} picks not rolled out, run move_referee.py first")


def report(args):
    for which in args.sets:
        labels = [name for name in args.labels
                  if all(cache_path(which, part).with_suffix(".picks.jsonl").exists() for part in name.split("+"))]
        if not labels:
            continue
        judges = referees(which, args.referee)
        first, last = args.games
        common = {k for k, (e, _) in judges.items() if first <= e["seed"] <= last}
        for name in labels:
            common &= set(load_picks(which, name))
        if args.referee in ("stage13-full", "stage13-best"):
            check_rolled_out(which, labels, common)
        seeds = sorted({judges[k][0]["seed"] for k in common})
        rng = np.random.default_rng(20261223)
        draws = rng.integers(0, len(seeds), (args.resamples, len(seeds)))
        print(f"\n{which}, {args.referee} referee: {len(common)} positions from {len(seeds)} games, common to all labels")
        for bucket in ("all", "checker", "cube", "rollout"):
            base = None
            for name in labels:
                total, count = _table(which, name, common, judges, seeds, bucket, args.corrected)
                boot = 500 * total[draws].sum(1) / count[draws].sum(1)
                pr = 500 * total.sum() / count.sum()
                lo, hi = np.percentile(boot, [2.5, 97.5])
                line = f"  {bucket:8} {name:28} {pr:6.3f} [{lo:.3f}, {hi:.3f}]  n={int(count.sum())}"
                if base is None:
                    base = (pr, boot)
                else:
                    lo, hi = np.percentile(boot - base[1], [2.5, 97.5])
                    line += f"  diff {pr - base[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("--set", choices=DATA, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--level", default="3ply")
    p.add_argument("--build", default=ROOT / "build", help="Directory of the bgbot_cpp build to score")
    p.add_argument("--cube-level")
    p.add_argument("--close-cubes", type=float, default=0.0, metavar="GAP",
                   help="Score only cube decisions that a referee puts within GAP")
    p.add_argument("--escalate", help="Level that settles close decisions")
    p.add_argument("--gap", type=float, default=0.02)
    p.add_argument("--max-moves", type=int, default=3)
    p.add_argument("--model", default="stage13")
    p.add_argument("--options", default="{}", help="JSON options for eval_level='rollout'")
    p.add_argument("--threads", type=int, default=1, help="Positions scored at once")
    p.add_argument("--engine-threads", type=int, default=1, help="Threads inside one evaluation")
    p.add_argument("--games", type=game_range, default=(1, 500), help="First and last game, e.g. 1-250")
    p.add_argument("--every", type=int, default=1, help="Score one position in EVERY")
    p.add_argument("--parts", type=int, nargs="+", default=[0], help="Which of the EVERY samples to score")
    p.add_argument("--keys", help="Score only the positions whose keys this file lists")
    p.set_defaults(run=score)
    p = sub.add_parser("report")
    p.add_argument("labels", nargs="+")
    p.add_argument("--sets", nargs="+", default=list(DATA), choices=DATA)
    p.add_argument("--games", type=game_range, default=(1, 500))
    p.add_argument("--corrected", action="store_true", help="Cancel the noise of a two-rollout referee")
    p.add_argument("--referee", choices=("stage11", "stage13", "stage13-cubes", "stage13-rolled", "stage13-full",
                                         "stage13-best"),
                   default="stage13-best",
                   help="Whose rollouts judge the picks. Stage 13's need upstream's files of 456d3bf "
                        "in logs/stage13_pr/references/<set>/")
    p.add_argument("--resamples", type=int, default=10000)
    p.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
