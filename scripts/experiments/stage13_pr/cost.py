# SPDX-License-Identifier: MPL-2.0
"""CPU time per decision of one checkout, to compare with another.

    python scripts/experiments/stage13_pr/cost.py --root . --data data/match_benchmark/5pt/benchmark.json.gz

Same random positions of the shipped match benchmark in both, one thread. ``--root`` is a
checkout with the engine in ``build/``. CPU time still varies with the load of the Mac, so run both
checkouts at once and compare the ratios only.
"""

import argparse
import gzip
import json
import random
import resource
import sys
from pathlib import Path

CALLS = (("3ply", "play", 60), ("3ply", "cube", 60), ("4ply", "play", 12), ("4ply", "cube", 12),
         ("truncated2", "play", 6), ("truncated2", "cube", 12), ("truncated3", "play", 4), ("truncated3", "cube", 8))


def cpu_seconds():
    used = resource.getrusage(resource.RUSAGE_SELF)
    return used.ru_utime + used.ru_stime


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="data/match_benchmark/5pt/benchmark.json.gz")
    args = parser.parse_args()
    sys.path[:0] = [str(args.root / "build"), str(args.root / "python")]
    from neongammon import BgBotAnalyzer

    opener = gzip.open if args.data.suffix == ".gz" else open
    with opener(args.data, "rt") as f:
        rows = [d for d in json.load(f)["decisions"] if d["kind"] == "checker" and len(d["moves"]) > 5]
    random.Random(7).shuffle(rows)
    for level, kind, n in CALLS:
        analyzer = BgBotAnalyzer(eval_level=level, parallel_threads=1)
        analyzer.cube_action(rows[-1]["board"])  # Loads the weights.
        batch, rows = rows[:n], rows[n:]
        start = cpu_seconds()
        for d in batch:
            rules = {k: d[k] for k in ("away1", "away2", "is_crawford", "cube_value", "cube_owner")}
            if kind == "play":
                analyzer.checker_play(d["board"], *d["dice"], **rules)
            else:
                analyzer.cube_action(d["board"], **rules)
        print(f"{level:10} {kind:4} {(cpu_seconds() - start) / n:.4f} s", flush=True)


if __name__ == "__main__":
    main()
