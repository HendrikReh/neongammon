# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Run Neongammon-vs-Neongammon N-point matches (optionally in parallel) and write each
match as one Backgammon Galaxy / XG-import compatible .txt transcript.

Public entry point: ``run_sage_vs_sage_match(match_length, n_matches, level,
initial_seed=1, workers=6, out_dir=None)``.

Each match is played to ``match_length`` points by Neongammon on both sides at the
specified eval level, with match-aware decisions and no cube in the Crawford
game. It is the match ``benchmark_match.py`` captures its decisions from.
Per-match transcripts go to ``<out_dir>/match_seed_<N>.txt``. Default
``out_dir`` is ``logs/sage_vs_sage_match`` inside the neongammon repo.

Usage:

    python scripts/run_sage_vs_sage_match.py 5 70
    python scripts/run_sage_vs_sage_match.py 7 30 --level 3P --workers 6

Match ``i`` uses RNG seed ``initial_seed + i`` (``i`` in ``0..n_matches-1``).
Levels and workers are as in ``run_sage_vs_sage_games.py``.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from benchmark_common import _PROJECT_ROOT
from benchmark_match import _simulate_match_and_capture
from run_sage_vs_sage_games import add_run_args, positive_int, write_transcripts

_DEFAULT_OUT_DIR = _PROJECT_ROOT / "logs" / "sage_vs_sage_match"


def _play_match(level: str, match_length: int, seed: int, parallel_threads: int) -> tuple[str, dict]:
    _, history = _simulate_match_and_capture(seed, match_length, parallel_threads, eval_level=level)
    games = history["match_game_histories"]
    score1, score2 = (
        sum(g["result_points"] for g in games if g["result"].startswith(player))
        for player in ("player1", "player2")
    )
    return f"level={level} match={match_length}pt: P1 {score1}-{score2} P2 in {len(games)} games", history


def run_sage_vs_sage_match(
    match_length: int,
    n_matches: int,
    level: str,
    initial_seed: int = 1,
    workers: int = 6,
    out_dir: Path | str | None = None,
) -> list[Path]:
    """Play ``n_matches`` Neongammon-vs-Neongammon matches and return the .txt paths.

    Match ``i`` uses RNG seed ``initial_seed + i`` (``i`` in
    ``0..n_matches-1``). With ``workers == 1`` matches run serially in-process
    at ``parallel_threads=0``; with ``workers > 1`` they're distributed
    across worker processes each pinned to one thread.
    """
    if match_length <= 0:
        raise ValueError(f"match_length must be positive (got {match_length})")
    return write_transcripts(partial(_play_match, level, match_length), initial_seed, n_matches, workers,
                             Path(out_dir or _DEFAULT_OUT_DIR), "match_seed_")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_length", type=positive_int, nargs="?", default=5,
                        help="Match length in points (default: 5)")
    parser.add_argument("n_matches", type=positive_int, nargs="?", default=70,
                        help="Number of matches to simulate (default: 70)")
    parser.add_argument("--initial-seed", type=int, default=1,
                        help="RNG seed for the first match (default: 1)")
    add_run_args(parser, _DEFAULT_OUT_DIR)
    args = parser.parse_args()

    run_sage_vs_sage_match(
        args.match_length, args.n_matches, args.level,
        initial_seed=args.initial_seed, workers=args.workers,
        out_dir=args.out_dir,
    )
