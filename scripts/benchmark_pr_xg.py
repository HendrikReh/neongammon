#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Score XG (eXtreme Gammon) against the money benchmark via Batch-Analyze results.

Companion to ``benchmark_money.benchmark_pr``, but the engine being scored is XG.
Rather than call XG position-by-position (it has no API), we read the ``.xg`` files
XG's *Batch Analyze* produced for the Neongammon-vs-Neongammon transcripts in
``data/money_benchmark/xg/``, pick out XG's **best** decision for each position --
its #1 ranked move, or its recommended cube action -- and score *that* decision
against the benchmark's SAVED reference analytics, exactly as ``benchmark_pr`` scores
a bot. XG's own equities/errors are ignored; only its chosen decision is used.

This scores XG using batch results: drop a folder of ``seed_<N>.txt`` transcripts into
XG, run Batch Analyze with "Save Games after analyze", and the resulting ``seed_<N>.xg``
files carry XG's picks for every position in those games.

Matching: each ``.xg`` game is one captured seed game, and within a single game a
position (board + dice) is unique, so we match each XG turn to that seed's
``build/stage1/seed_<N>.json`` decision by ``(kind, board, dice)``, then pull the
refined reference (and its precision tier) from ``benchmark.json`` via that decision's
``key``. Boards are reconciled to the mover's perspective: ``xg_compare`` gives
``board_before`` in player-1 perspective (flip on bot turns) while move-list boards are
already mover's-perspective. Decisions whose reference lacks the precision their
closeness requires (e.g. a not-yet-computed rollout) are skipped, same as benchmark_pr.

Usage:
  python scripts/benchmark_pr_xg.py            # score every game that has a .xg file
"""

import argparse
import json
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import benchmark_common as bc
import benchmark_money as bm
from neongammon.board import flip_board
from neongammon.xg_compare import parse_xg_game

log = logging.getLogger("benchmark_pr_xg")


def _seeds_with_xg_files(xg_dir: Path, prefix: str) -> list[int]:
    """Seeds that have a ``{prefix}_<N>.xg`` file in *xg_dir*."""
    seeds = []
    for p in sorted(xg_dir.glob(f"{prefix}_*.xg")):
        try:
            seeds.append(int(p.stem.split("_")[-1]))
        except (IndexError, ValueError):
            continue
    return sorted(set(seeds))


def _xg_norm_bars(board) -> tuple:
    """Normalise XG's signed-bar convention to neongammon's (bars are non-negative counts).

    XG signs the bars by owner, so the opponent's bar comes out negative; neongammon stores
    both bars (index 0 = opponent, index 25 = mover) as positive counts.
    """
    b = list(board)
    b[0] = abs(b[0])
    b[25] = abs(b[25])
    return tuple(b)


def _xg_to_mover(board_before, player) -> tuple:
    """XG ``board_before`` (player-1 perspective) -> mover's perspective, neongammon bars."""
    b = list(board_before) if player == "user" else list(flip_board(board_before))
    return _xg_norm_bars(b)


def _xg_turn_decisions(turns):
    """Yield ``(kind, mover_board, dice_key, choice)`` for each XG decision in a game.

    ``board_before`` is player-1 perspective -> convert to mover's perspective (flip on
    bot turns) + normalise bars.
    """
    for t in turns:
        bb = t.get("board_before")
        if bb is None:
            continue
        mb = _xg_to_mover(bb, t["player"])

        ca = t.get("cube_analysis")
        if ca is not None:
            yield ("cube", mb, None,
                   {"should_double": ca["should_double"], "should_take": ca["should_take"]})

        cha = t.get("checker_analysis")
        dice = t.get("dice")
        if cha and dice:
            yield ("checker", mb, tuple(sorted(dice)), {"best_board": _xg_norm_bars(cha[0]["board"])})


def _decision_lookup(stage1_path: Path) -> dict:
    """``{(game_number, kind, board_tuple, dice_key): decision}`` for one captured file.

    ``dice_key`` is the sorted dice tuple for checker plays, ``None`` for cube
    decisions. A position is unique within a game; ``game_number`` tells the games
    of a match apart and is ``None`` for money games.
    """
    decisions = json.loads(stage1_path.read_text(encoding="utf-8"))["decisions"]
    return {(d.get("game_number"), d["kind"], tuple(d["board"]),
             tuple(sorted(d["dice"])) if d["kind"] == "checker" else None): d
            for d in decisions}


def score_xg_files(
    xg_dir: Path, stage1_dir: Path, dataset_path: Path, prefix: str, unit: str,
    read_games: Callable[[bytes], Iterable[tuple[int | None, list]]],
    max_seed: int | None = None,
) -> dict:
    """Score XG against the benchmark for every ``<prefix>_<N>.xg`` file in ``xg_dir``.

    ``read_games`` parses a file into ``(game_number, turns)`` pairs. Returns the
    same result dict as ``benchmark_money.benchmark_pr`` (total/checker/cube PR +
    per-game-plan breakdown + blunders), plus ``skipped`` / ``mismatches`` /
    ``unmatched`` / ``n_files`` / ``n_games`` coverage counts.
    """
    refined_by_key = {d["key"]: d for d in bc._read_dataset(dataset_path)["decisions"]}

    seeds = [s for s in _seeds_with_xg_files(xg_dir, prefix) if max_seed is None or s <= max_seed]
    if not seeds:
        raise SystemExit(f"No {prefix}_*.xg files found in {xg_dir}"
                         + (f" with seed <= {max_seed}" if max_seed is not None else ""))
    log.info("Found .xg files for %d %s: seeds %d-%d", len(seeds), unit, seeds[0], seeds[-1])

    seen: set = set()
    records: list = []
    skipped = {"rollout": 0, "3t": 0}
    unmatched = mismatches = n_xg_decisions = n_games = 0

    for seed in seeds:
        stage1_path = stage1_dir / f"{prefix}_{seed}.json"
        if not stage1_path.exists():
            log.warning("seed %d has a .xg file but no stage1 capture -- skipping", seed)
            continue
        lookup = _decision_lookup(stage1_path)
        for game_number, turns in read_games((xg_dir / f"{prefix}_{seed}.xg").read_bytes()):
            n_games += 1
            for kind, mb, dk, choice in _xg_turn_decisions(turns):
                n_xg_decisions += 1
                captured = lookup.get((game_number, kind, mb, dk))
                refined = refined_by_key.get(captured["key"]) if captured else None
                if refined is None:
                    unmatched += 1
                    continue
                if refined["key"] in seen:
                    continue  # already scored (e.g. a shared opening from an earlier seed)
                seen.add(refined["key"])
                miss = bc._missing_tier(refined)
                if miss is not None:
                    skipped[miss] += 1
                    continue
                if kind == "cube":
                    scored = bc.score_cube_action(refined, refined, **choice)
                else:
                    s = bc.score_checker_pick(
                        refined, bc.reference_equities(refined["moves"]), choice["best_board"])
                    if s is None:
                        mismatches += 1
                        continue
                    scored = [s]
                records.append({"scored": scored})

    result = bc._aggregate(records)
    n_skipped = sum(skipped.values())
    result.update(skipped=n_skipped, skipped_missing_rollout=skipped["rollout"],
                  skipped_missing_3t=skipped["3t"], mismatches=mismatches, unmatched=unmatched,
                  n_files=len(seeds), n_games=n_games)
    log.info("XG: %d %s (%d games scored), %d XG decisions parsed, %d unique positions scored, "
             "%d skipped (missing precision), %d unmatched, %d mismatches",
             len(seeds), unit, n_games, n_xg_decisions, result["n_decisions"], n_skipped,
             unmatched, mismatches)
    return result


def report(result: dict, coverage: str) -> None:
    """Print the PR report for the files described by ``coverage``."""
    print(f"\nScored: XG (eXtreme Gammon) over {coverage}")
    bc._print_report(result)
    if result["unmatched"]:
        print(f"Outside benchmark: {result['unmatched']} XG decisions are positions the "
              f"dataset does not capture (forced moves, trivial checker spreads, trivial "
              f"cube actions) -- correctly not scored")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score XG against the money benchmark via .xg files")
    parser.add_argument("--xg-dir", type=Path, default=bm._XG_DIR,
                        help="Folder of seed_<N>.xg files (default: data/money_benchmark/xg)")
    parser.add_argument("--dataset", type=Path, default=bm.DEFAULT_DATASET, help="Benchmark dataset JSON")
    parser.add_argument("--max-seed", type=int, default=None,
                        help="Only score the first N games (.xg files with seed <= MAX_SEED)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    result = score_xg_files(args.xg_dir, bm._STAGE1_DIR, args.dataset, "seed", "games",
                            lambda data: [(None, parse_xg_game(data))], args.max_seed)
    report(result, f"{result['n_files']} games")


if __name__ == "__main__":
    main()
