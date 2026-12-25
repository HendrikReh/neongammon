# SPDX-License-Identifier: MPL-2.0
"""Dump rollout cube values of benchmark positions for one build, to compare two builds.

    python scripts/experiments/stage13_pr/compare_branches.py dump DIR OUT.json --level truncated1
    python scripts/experiments/stage13_pr/compare_branches.py diff OLD.json NEW.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import measure
import numpy as np


def dump(args):
    measure.load_engine(args.build)
    from neongammon import BgBotAnalyzer
    from neongammon.weights import WeightConfig

    analyzer = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level=args.level, parallel_threads=8)
    rows = []
    for which in measure.DATA:
        entries = measure.bc._read_dataset(measure.DATA[which])["decisions"]
        cubes = [e for e in entries if e["kind"] != "checker"]
        for e in cubes[:: max(1, len(cubes) // args.count)][: args.count]:
            rules = {k: e[k] for k in ("away1", "away2", "is_crawford") if k in e} if which == "match" else {}
            r = analyzer.cube_action(e["board"], e["cube_value"], e["cube_owner"], **rules)
            rows.append([which, e["key"], r.equity_nd, r.equity_dt, r.equity_nd_se, r.equity_double_gap_se,
                         *dataclasses.astuple(r.probs)[:5], r.should_double, r.should_take])
    Path(args.out).write_text(json.dumps(rows))


def diff(args):
    old, new = (json.loads(Path(p).read_text()) for p in (args.old, args.new))
    assert [r[:2] for r in old] == [r[:2] for r in new]
    for which in measure.DATA:
        a = np.array([r[2:] for r in old if r[0] == which], float)
        b = np.array([r[2:] for r in new if r[0] == which], float)
        d = np.abs(a - b)
        print(f"{which}: {len(a)} cubes  max |ND| {d[:, 0].max():.2e}  max |ND SE| {d[:, 2].max():.2e}  "
              f"max |probs| {d[:, 4:9].max():.2e}  |DT| mean {d[:, 1].mean():.4f} max {d[:, 1].max():.4f}  "
              f"DT shift {(b - a)[:, 1].mean():+.4f}  gap SE {a[:, 3].mean():.4f} -> {b[:, 3].mean():.4f}  "
              f"action changes {int((d[:, 9:].max(1) > 0).sum())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("dump")
    p.add_argument("build")
    p.add_argument("out")
    p.add_argument("--level", default="truncated1")
    p.add_argument("--count", type=int, default=60)
    p.set_defaults(run=dump)
    p = sub.add_parser("diff")
    p.add_argument("old")
    p.add_argument("new")
    p.set_defaults(run=diff)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
