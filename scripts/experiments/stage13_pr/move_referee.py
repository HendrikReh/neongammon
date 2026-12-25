# SPDX-License-Identifier: MPL-2.0
"""Roll out the checker picks that differ from the best move of the Stage 13 reference file.

    python scripts/experiments/stage13_pr/move_referee.py --set match --labels f-2t --games 66-130
    python scripts/experiments/stage13_pr/move_referee.py --set match --labels f-2t --games 66-130 --compare

The file prices clear plays by a 3-ply search, middling ones by truncated rollouts and only
close ones by full rollouts. Moves its own 2-ply screen dropped keep a shallower equity. This
script rolls out the pick and the file's best move to the end of the game, 2-ply play, twice
with independent dice. Both moves get the same dice. Results go to
``logs/stage13_pr/references/<set>/moves.jsonl``; existing ones are kept.

``--compare`` prints how much of the file's loss the rollouts confirm.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import measure
import numpy as np
from cube_referee import SEEDS


def picks_to_roll(which, pattern, games=(1, 500), unfair=False):
    """``{key: {board, ...}}``: the picks that are not the file's best move, plus that move.

    With ``unfair``, only picks that the file priced at another level than its best move.
    """
    entries = measure.reference(which, "stage13")
    out = {}
    for path in (measure.OUT / which).glob(pattern + ".picks.jsonl"):
        for key, pick in measure.load_picks(which, path.name.removesuffix(".picks.jsonl")).items():
            entry = entries[key]
            if entry["kind"] != "checker" or not games[0] <= entry["seed"] <= games[1]:
                continue
            best = measure.best_move(entry)
            chosen = next(m for m in entry["moves"] if m["board"] == list(pick))
            if best["equity"] > chosen["equity"] and not (unfair and best["eval_level"] == chosen["eval_level"]):
                out.setdefault(key, {tuple(best["board"])}).add(tuple(pick))
    return out


def compare(which, wanted):
    """Loss of the picks by the file and by the rollouts, per price tier of the file."""
    entries, rolled = measure.reference(which, "stage13"), measure.move_rollouts(which)
    groups = {}
    for key, boards in wanted.items():
        equity = {tuple(m["board"]): m["equity"] for m in entries[key]["moves"]}
        top = max(boards, key=equity.get)
        for board in boards - {top}:
            mine = np.mean([seed[top] - seed[board] for seed in rolled[key]])
            row = equity[top] - equity[board], mine
            for name in ("all", f"tier {entries[key]['tier']}", "loss above 0.01" if row[0] > 0.01 else "loss up to 0.01"):
                groups.setdefault(name, []).append(row)
    rng = np.random.default_rng(20261224)
    for name, rows in sorted(groups.items()):
        rows = np.array(rows)
        sums = rows[rng.integers(0, len(rows), (10000, len(rows)))].sum(1)
        lo, hi = np.percentile(sums[:, 1] / sums[:, 0], [2.5, 97.5])
        file, mine = rows.sum(0)
        print(f"{which:6} {name:16} {len(rows):4} picks  file {file:.3f}  rolled out {mine:+.3f}  "
              f"{mine / file:.0%} [{lo:.0%}, {hi:.0%}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=measure.DATA, required=True)
    parser.add_argument("--labels", default="[nhsfg]-*", help="Pattern of the labels whose picks count")
    parser.add_argument("--games", type=measure.game_range, default=(1, 500))
    parser.add_argument("--unfair", action="store_true",
                        help="Only picks that the file priced at another level than its best move")
    parser.add_argument("--build", default=measure.ROOT / "build")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--count", action="store_true", help="Only print how many rollouts are missing")
    parser.add_argument("--compare", action="store_true", help="Compare finished rollouts with the file")
    args = parser.parse_args()

    wanted = picks_to_roll(args.set, args.labels, args.games, args.unfair)
    if args.compare:
        compare(args.set, wanted)
        return
    path = measure.move_reference_path(args.set)
    rows = map(json.loads, path.open()) if path.exists() else ()
    done = {(r["key"], r["seed"], tuple(r["board"])) for r in rows}
    entries = measure.reference(args.set, "stage13")
    jobs = [(k, s, b) for k, boards in wanted.items() for s in SEEDS for b in boards if (k, s, b) not in done]
    print(f"{args.set}: {len(wanted)} positions, {len(jobs)} rollouts to run", flush=True)
    if args.count:
        return
    measure.load_engine(args.build)
    from neongammon import BgBotAnalyzer
    from neongammon.weights import WeightConfig

    analyzers = {s: BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="rollout",
                                  n_trials=1296, truncation_depth=0, decision_ply=2, late_ply=2,
                                  parallel_threads=1, seed=s) for s in SEEDS}

    def run(job):
        key, seed, board = job
        e = entries[key]
        rules = ({k: e[k] for k in ("away1", "away2", "is_crawford")} if args.set == "match"
                 else {"jacoby": True, "beaver": True})
        r = analyzers[seed].post_move_analytics(list(board), cube_value=e["cube_value"],
                                                cube_owner=e["cube_owner"], **rules)
        return dict(key=key, seed=seed, board=board, equity=r.cubeful_equity, se=r.cubeful_se)

    with ThreadPoolExecutor(args.threads) as pool, path.open("a") as out:
        for row in pool.map(run, jobs):
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
