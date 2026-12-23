#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Score XG (eXtreme Gammon) against the MATCH benchmark via Batch-Analyze results.

The match-play analog of ``benchmark_pr_xg.py``. Rather than call XG
position-by-position (it has no API), we read the ``.xg`` files XG's *Batch
Analyze* produced for the Neongammon-vs-Neongammon match transcripts in
``data/match_benchmark/{L}pt/xg/``, pick out XG's **best** decision for each
position (its #1 ranked move, or its recommended cube action), and score *that*
decision against the benchmark's SAVED reference analytics -- exactly as
``benchmark_match.benchmark_pr`` scores a bot. XG's own equities/errors are
ignored; only its chosen decision is used.

Workflow: drop the folder of ``match_seed_<N>.txt`` transcripts (written by
``benchmark_match build --stages pass1``) into XG, run Batch Analyze with
"Save Games after analyze", and the resulting ``match_seed_<N>.xg`` files carry
XG's picks for every position. Then run this script.

Matching: each ``.xg`` file is one captured match (multiple games). XG turns are
matched to ``build/stage1/match_seed_<N>.json`` decisions by
``(game_number, kind, board, dice)`` -- a position is unique within a single
game, and game_number disambiguates the same board recurring across games of a
match at different scores. Boards are reconciled to the mover's perspective
(``board_before`` is player-1 perspective; flip on bot turns) and bars are
normalised to neongammon's convention. Decisions whose reference lacks the precision
their closeness requires (e.g. a not-yet-computed rollout) are skipped, same as
``benchmark_pr``.

Usage:
  python scripts/benchmark_pr_xg_match.py --match-length 5
  python scripts/benchmark_pr_xg_match.py --match-length 5 --max-seed 50
"""

import argparse
import logging
from pathlib import Path

import benchmark_match as bmm
from benchmark_pr_xg import report, score_xg_files
from neongammon.xg_compare import parse_xg_match


def _read_games(data: bytes) -> list[tuple[int, list]]:
    return [(game["game_number"], game["turns"]) for game in parse_xg_match(data)["games"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score XG against the match benchmark via .xg files")
    parser.add_argument("--match-length", type=int, required=True, help="Match length in points")
    parser.add_argument("--xg-dir", type=Path, default=None,
                        help="Folder of match_seed_<N>.xg files (default: data/match_benchmark/{L}pt/xg)")
    parser.add_argument("--dataset", type=Path, default=None, help="Benchmark dataset JSON")
    parser.add_argument("--max-seed", type=int, default=None,
                        help="Only score the first N matches (.xg files with seed <= MAX_SEED)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    paths = bmm._Paths(args.match_length)
    result = score_xg_files(args.xg_dir or paths.xg, paths.stage1, args.dataset or paths.dataset,
                            "match_seed", "matches", _read_games, args.max_seed)
    report(result, f"{result['n_files']} matches ({result['n_games']} games), "
                   f"{args.match_length}-point")


if __name__ == "__main__":
    main()
