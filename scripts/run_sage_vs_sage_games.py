# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Run Neongammon-vs-Neongammon money games (optionally in parallel) and write each game
as a Backgammon Galaxy / XG-import compatible .txt transcript.

Public entry point: ``run_sage_vs_sage_games(initial_seed, n_games, level,
workers=6, out_dir=None)``.

Each game is a money game with Jacoby + Beaver on, both sides played by Neongammon
at the specified eval level. It is the game ``benchmark_money.py`` captures its
decisions from. Per-game transcripts go to ``<out_dir>/seed_<N>.txt`` (one file
per seed). Default ``out_dir`` is ``logs/sage_vs_sage`` inside the neongammon repo.

Usage:

    python scripts/run_sage_vs_sage_games.py 1 30 --level 3P
    python scripts/run_sage_vs_sage_games.py 1 200 --level 3P --workers 6

When ``workers > 1``, games run in parallel via ``ProcessPoolExecutor``. Each
worker's analyzer uses ``parallel_threads=1`` so 6 workers x 1 thread don't
oversubscribe the host CPU.

Levels accepted: ``1P``, ``2P``, ``3P``, ``4P`` (N-ply), and ``1T``, ``2T``,
``3T`` (XG Roller / Roller+ / Roller++ truncated rollouts).

``run_sage_vs_sage_match.py`` plays matches with the same options.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from benchmark_common import _PROJECT_ROOT
from benchmark_money import _simulate_and_capture

_LEVELS = ("1P", "2P", "3P", "4P", "1T", "2T", "3T")
_DEFAULT_OUT_DIR = _PROJECT_ROOT / "logs" / "sage_vs_sage"


# ---------------------------------------------------------------------------
# Shared with run_sage_vs_sage_match.py
# ---------------------------------------------------------------------------


def write_transcripts(
    play: Callable[[int, int], tuple[str, dict]],
    initial_seed: int,
    count: int,
    workers: int,
    out_dir: Path,
    prefix: str,
) -> list[Path]:
    """Write ``<out_dir>/<prefix><seed>.txt`` for ``count`` seeds; return the paths in seed order.

    ``play(seed, parallel_threads)`` returns a one-line summary and the history
    dict that ``text_export`` expects. It runs here on every core with
    ``workers == 1``, otherwise in worker processes on one thread each.
    """
    if count <= 0:
        raise ValueError(f"the number of games or matches must be positive (got {count})")
    if workers <= 0:
        raise ValueError(f"workers must be positive (got {workers})")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: out_dir / f"{prefix}{s}.txt" for s in range(initial_seed, initial_seed + count)}

    if workers == 1:
        for seed, path in paths.items():
            summary = _play_and_write(play, seed, 0, path)
            print(f"[seed {seed}] {summary} -> {path}", flush=True)
        return list(paths.values())

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_play_and_write, play, s, 1, path): s for s, path in paths.items()}
        for done, fut in enumerate(as_completed(futures), start=1):
            seed = futures[fut]
            print(f"[{done}/{count} done] seed={seed} {fut.result()} -> {paths[seed]}", flush=True)
    return list(paths.values())


def _play_and_write(
    play: Callable[[int, int], tuple[str, dict]], seed: int, parallel_threads: int, path: Path,
) -> str:
    from neongammon.text_export import export_history_to_txt

    summary, history = play(seed, parallel_threads)
    path.write_bytes(export_history_to_txt(history))
    return summary


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive (got {value})")
    return value


def add_run_args(parser: argparse.ArgumentParser, default_out_dir: Path) -> None:
    parser.add_argument("--level", default="3P", choices=_LEVELS, help="Eval level (default: 3P)")
    parser.add_argument("--workers", type=positive_int, default=6,
                        help="Number of parallel worker processes (default: 6)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help=f"Output directory (default: {default_out_dir})")


# ---------------------------------------------------------------------------
# Money games
# ---------------------------------------------------------------------------


def _play_game(level: str, seed: int, parallel_threads: int) -> tuple[str, dict]:
    _, history = _simulate_and_capture(seed, parallel_threads, eval_level=level)
    winner, _, win_type = history["result"].split("-")  # e.g. "player1-win-gammon"
    points = history["result_points"]
    if winner == "player2":
        points = -points
    return f"level={level}: P{winner[-1]} {win_type} ({points:+d})", history


def run_sage_vs_sage_games(
    initial_seed: int,
    n_games: int,
    level: str,
    workers: int = 6,
    out_dir: Path | str | None = None,
) -> list[Path]:
    """Play ``n_games`` Neongammon-vs-Neongammon money games at the given eval level.

    Game ``i`` uses RNG seed ``initial_seed + i`` (i in ``0..n_games-1``).
    Returns the written transcript paths in seed order.

    With ``workers == 1`` games run serially in-process at
    ``parallel_threads=0`` (single game uses every core). With ``workers > 1``
    games are distributed across worker processes, each pinned to one thread.
    """
    return write_transcripts(partial(_play_game, level), initial_seed, n_games, workers,
                             Path(out_dir or _DEFAULT_OUT_DIR), "seed_")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial_seed", type=int, help="Seed for the first game")
    parser.add_argument("n_games", type=positive_int, help="Number of games to run")
    add_run_args(parser, _DEFAULT_OUT_DIR)
    args = parser.parse_args()

    run_sage_vs_sage_games(
        args.initial_seed, args.n_games, args.level,
        workers=args.workers, out_dir=args.out_dir,
    )
