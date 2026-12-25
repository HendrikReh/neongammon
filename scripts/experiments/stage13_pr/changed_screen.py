# SPDX-License-Identifier: MPL-2.0
"""List the checker plays where the new 2T move screen rolls out other moves than the old one.

    python scripts/experiments/stage13_pr/changed_screen.py --set match --label n-2t --out keys.txt

The old screen took 5 moves within 0.08 at 2-ply, the new one takes 6 within 0.10 at
3-ply. Elsewhere 2T rolls out the same moves with the same dice, so its pick stays the
same and ``measure.py report`` can reuse it: ``n-2t+s-2t``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import measure


def survivors(moves, limit, threshold):
    """The moves a rollout starts with: at least the best two."""
    kept = [m for m in moves[:limit] if moves[0].equity - m.equity <= threshold]
    return {tuple(m.board) for m in (kept if len(kept) > 1 else moves[:2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=measure.DATA, required=True)
    parser.add_argument("--label", required=True, help="Scored label whose positions are compared")
    parser.add_argument("--out", required=True)
    parser.add_argument("--build", default=measure.ROOT / "build")
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    measure.load_engine(args.build)
    from neongammon import BgBotAnalyzer

    old, new = (BgBotAnalyzer(eval_level=level, parallel_threads=1, filter_max_moves=8, filter_threshold=0.16)
                for level in ("2ply", "3ply"))
    entries = measure.reference(args.set, "stage13")
    keys = [k for k in measure.load_picks(args.set, args.label) if entries[k]["kind"] == "checker"]

    def changed(key):
        e = entries[key]
        rules = {"cube_value": e["cube_value"], "cube_owner": e["cube_owner"]}
        if args.set == "match":
            rules.update((k, e[k]) for k in ("away1", "away2", "is_crawford"))
        a, b = (x.checker_play(e["board"], *e["dice"], **rules).moves for x in (old, new))
        return len(a) > 1 and survivors(a, 5, 0.08) != survivors(b, 6, 0.10)

    with ThreadPoolExecutor(args.threads) as pool:
        out = [k for k, c in zip(keys, pool.map(changed, keys), strict=True) if c]
    Path(args.out).write_text("\n".join(out) + "\n")
    print(f"{args.set} {args.label}: {len(out)} of {len(keys)} checker plays roll out other moves")


if __name__ == "__main__":
    main()
