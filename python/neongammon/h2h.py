# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Run luck-adjusted head-to-head games with the NeonGammon engine."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from hashlib import sha256
from itertools import islice
import json
from math import fsum, isfinite, sqrt
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from statistics import NormalDist, covariance, mean, stdev, variance
from time import perf_counter, process_time
from typing import Any, NamedTuple

from ._native import load_native
from .board import STARTING_BOARD, flip_board
from .facade import BgBotAnalyzer
from .gnubg import GNUBG_PLIES_BY_LEVEL, GnuBgPolicy, gnubg_version, resolve_gnubg_cli
from .runtime import _EVAL_LEVELS, _LEVEL_ALIASES
from .simulation import GameConfig, SimulationLimitExceeded, simulate_game
from .weights import MODELS, PRODUCTION_MODEL, WeightConfig, is_direct_cubeful_model

bgbot_cpp = load_native()


_BOT_NAMES = ("sage", "gnubg", "puretd")
_ROLLS = {(lo, hi) for hi in range(1, 7) for lo in range(1, hi + 1)}
_OPENING_ROLLS = sorted((lo, hi) for lo, hi in _ROLLS if lo != hi)
_NORMAL_95 = NormalDist().inv_cdf(0.975)


def _level_name(level: str) -> str:
    level = level.lower()
    return _LEVEL_ALIASES.get(level, level)


def _game_config(*, match_length=0, jacoby=True, gammonless=False, beaver=False, max_cube_value=1024, max_turns=1000,
                 start_board=None, first_roll=None, start_board_perspective="on_roll"):
    if start_board is not None and not isinstance(start_board, (list, tuple)):
        raise ValueError("start_board must contain 26 integers")
    if start_board_perspective not in ("on_roll", "off_roll"):
        raise ValueError("start_board_perspective must be on_roll or off_roll")
    config = GameConfig(jacoby=False if match_length or gammonless else jacoby,
                        gammonless=gammonless, beaver=beaver, max_cube_value=max_cube_value,
                        max_turns=max_turns, match_length=match_length, is_crawford=bool(match_length),
                        start_board=None if start_board is None else tuple(start_board), first_roll=first_roll)
    if config.start_board is not None and start_board_perspective == "off_roll":
        config = replace(config, start_board=tuple(flip_board(list(config.start_board))))
    return config


class _LuckScorer:
    """Score chance events using the ND roll table of a fixed 2-ply analyzer."""

    def __init__(self, reference, config: GameConfig):
        self.reference = reference
        self.config = config
        self.opening = None

    def _table(self, board, cube_value, cube_owner):
        match_context = (dict(away1=1, away2=1, is_crawford=True)
                         if self.config.match_length == 1 else {})
        if self.config.gammonless:
            match_context["gammonless"] = True
        result = self.reference.cube_action(
            board, cube_value=cube_value, cube_owner=cube_owner,
            jacoby=self.config.jacoby and not self.config.match_length, beaver=self.config.beaver,
            max_cube_value=self.config.max_cube_value, incl_2ply_details=True,
            **match_context,
        )
        rows = (result.details or {}).get("nd", [])
        scores = {
            tuple(sorted((row["die1"], row["die2"]))): row["cubeful_equity"]
            for row in rows
        }
        if (len(rows) != len(_ROLLS) or scores.keys() != _ROLLS
                or not all(isfinite(value) for value in scores.values())):
            raise ValueError("Luck scoring requires a complete, finite 21-roll ND table")
        return scores

    def _opening_table(self):
        a_board = list(STARTING_BOARD)
        b_board = flip_board(a_board)
        a_scores = self._table(a_board, 1, "centered")
        b_scores = a_scores if a_board == b_board else self._table(b_board, 1, "centered")
        # Each of the 15 non-doubles can be rolled by either opener, with
        # equal probability. Convert B's branch to A's perspective first.
        values = {(1, roll): a_scores[roll] for roll in _OPENING_ROLLS}
        values.update({(2, roll): -b_scores[roll] for roll in _OPENING_ROLLS})
        baseline = fsum(values.values()) / len(values)
        return {event: value - baseline for event, value in values.items()}

    def score(self, game: dict) -> float:
        turns = iter(game["turns"])
        deltas = []
        if self.config.first_roll is not None:
            next(turns)  # The first roll is fixed by design and contributes zero luck.
        elif self.config.start_board is None:
            if self.opening is None:
                self.opening = self._opening_table()
            opening_turn = next(turns)
            opening_roll = tuple(sorted(opening_turn["dice"]))
            deltas.append(self.opening[(opening_turn["player"], opening_roll)])
        for turn in turns:
            if turn["dice"] is None:  # A cube pass occurs before the roll.
                break
            cube = turn["checker_cube_value"]
            scores = self._table(turn["board"], cube, turn["checker_cube_owner"])
            baseline = fsum(value * (1 if lo == hi else 2)
                            for (lo, hi), value in scores.items()) / 36
            roll = tuple(sorted(turn["dice"]))
            sign = 1 if turn["player"] == 1 else -1
            deltas.append(sign * cube * (scores[roll] - baseline))
        return fsum(deltas)


class _GammonlessDecisions:
    """Sage policy that decides as if gammons do (False) or don't (True) count.

    The game's own rules, settlement and luck reference are unchanged; only
    this seat's checker and cube decisions see the overridden ``gammonless``.
    """

    def __init__(self, analyzer, gammonless: bool):
        self.analyzer = analyzer
        self.gammonless = gammonless

    def _context(self, kwargs):
        kwargs = dict(kwargs)
        if self.gammonless:
            kwargs["gammonless"] = True
        else:
            kwargs.pop("gammonless", None)
        return kwargs

    def checker_play(self, board, die1, die2, **kwargs):
        return self.analyzer.checker_play(board, die1, die2, **self._context(kwargs))

    def cube_action(self, board, **kwargs):
        return self.analyzer.cube_action(board, **self._context(kwargs))


class _GameRunner:
    def __init__(self, player_a, player_b, config, beta, bot_a="sage", bot_b="sage", gnubg_cli=None,
                 model_a=None, model_b=None, reference_model=None, gnubg_policy_factory=None,
                 gammonless_a=None, gammonless_b=None):
        def create_player(bot, level, model, gammonless_override=None):
            if bot == "gnubg":
                if gnubg_policy_factory is not None:
                    return gnubg_policy_factory(level)
                return GnuBgPolicy(level, gnubg_cli)
            if bot == "puretd":
                from .puretd import h2h_puretd_policy

                return h2h_puretd_policy(level)
            weights = None if model is None else WeightConfig.from_model(model)
            analyzer = BgBotAnalyzer(weights=weights, eval_level=level, parallel_threads=1)
            if gammonless_override is None or gammonless_override == config.gammonless:
                return analyzer
            return _GammonlessDecisions(analyzer, gammonless_override)

        self.players = (create_player(bot_a, player_a, model_a, gammonless_a),
                        create_player(bot_b, player_b, model_b, gammonless_b))
        ref_weights = None if reference_model is None else WeightConfig.from_model(reference_model)
        self.scorer = _LuckScorer(BgBotAnalyzer(weights=ref_weights, eval_level="2ply", parallel_threads=1), config)
        self.config = config
        self.beta = beta
        self.cpu_clock = process_time

    def play(self, seed: int, start_player: int | None = None) -> dict:
        started = self.cpu_clock()
        wall_start = perf_counter()
        config = self.config if start_player is None else replace(self.config, player_on_roll=start_player)
        try:
            game = simulate_game(seed=seed, config=config, players=self.players)
        except SimulationLimitExceeded as exc:
            raise SimulationLimitExceeded(f"Seed {seed}: {exc}") from exc
        wall_played = perf_counter()
        played = self.cpu_clock()
        luck = self.scorer.score(game)
        scored = self.cpu_clock()
        wall_scored = perf_counter()
        points = 1 if config.match_length == 1 else game["points"]
        raw = points if game["winner"] == 1 else -points
        return {
            "seed": seed, "start_player": game["start_player"],
            "winner": game["winner"], "win_type": game["win_type"],
            "termination": game["termination"], "cube_at_end": game["cube_at_end"],
            "rolls": sum(turn["dice"] is not None for turn in game["turns"]),
            **({"first_roll": game["turns"][0]["dice"]} if config.start_board is not None else {}),
            "raw_points": raw, "luck_points": luck, "adjusted_points": raw - self.beta * luck,
            "play_cpu_seconds": played - started, "luck_cpu_seconds": scored - played,
            "play_elapsed_seconds": wall_played - wall_start,
            "luck_elapsed_seconds": wall_scored - wall_played,
        }


_worker: _GameRunner | None = None


def _initialize_worker(*args):
    global _worker
    _worker = _GameRunner(*args)


def _play_in_worker(seed, start_player=None):
    assert _worker is not None
    return _worker.play(seed, start_player)


def _available_cpus() -> int:
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        count = process_cpu_count()
        if count:
            return count
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        return len(sched_getaffinity(0))
    return os.cpu_count() or 1


def _worker_count(workers: int | None, games: int) -> int:
    if workers is None:
        workers = _available_cpus()
    elif type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer or None for automatic selection")
    return min(workers, games)


def _parallel_games(pool, jobs, workers, *, play=_play_in_worker):
    def submit(job):
        return pool.submit(play, *job) if isinstance(job, tuple) else pool.submit(play, job)

    remaining = enumerate(jobs)
    pending = {submit(job): index for index, job in islice(remaining, 2 * workers)}
    results = {}
    while pending:
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in finished:
            results[pending.pop(future)] = future.result()
        for index, job in islice(remaining, len(finished)):
            pending[submit(job)] = index
    return [results[index] for index in range(len(results))]


def _game_seeds(seed: int, games: int):
    # simulate_game currently accepts 31-bit seeds. Avoid collisions within a
    # run and preserve the seed prefix when rerunning at a larger game count.
    rng = Random(seed)
    used = set()
    while len(used) < games:
        game_seed = rng.getrandbits(31)
        if game_seed not in used:
            used.add(game_seed)
            yield game_seed


def _game_schedule(seed: int, games: int, *, alternate_openers: bool = False,
                   start_board_perspective: str = "on_roll"):
    first = 1 if start_board_perspective == "on_roll" else 2
    for index, game_seed in enumerate(_game_seeds(seed, games)):
        opener = first if index % 2 == 0 else 3 - first
        yield game_seed, (opener if alternate_openers else None)


def _estimate(values, groups=None):
    average = mean(values)
    sd = stdev(values)
    se = sd / sqrt(len(values))
    if groups is not None:
        strata = [[values[index] for index in group] for group in groups]
        average = mean(mean(stratum) for stratum in strata)
        se = (sqrt(fsum(variance(stratum) / len(stratum) for stratum in strata)) / 2
              if min(map(len, strata)) >= 2 else None)
    return {"mean_ppg": average, "sd_ppg": sd, "se_ppg": se,
            "ci95_ppg": (None if se is None else
                         [average - _NORMAL_95 * se, average + _NORMAL_95 * se])}


def _summarize(records, *, external_bot=False, alternate_openers=False, one_point=False):
    raw = [game["raw_points"] for game in records]
    luck = [game["luck_points"] for game in records]
    adjusted = [game["adjusted_points"] for game in records]
    groups = None
    if alternate_openers:
        groups = [[], []]
        for index, game in enumerate(records):
            groups[game["start_player"] - 1].append(index)
    raw_stats, luck_stats, adjusted_stats = (_estimate(values, groups) for values in (raw, luck, adjusted))
    raw_se, adj_se = raw_stats["se_ppg"], adjusted_stats["se_ppg"]
    have_se = raw_se is not None and adj_se is not None
    variance_ratio = (raw_se / adj_se) ** 2 if have_se and adj_se > 0 else None
    play_time = fsum(game["play_cpu_seconds"] for game in records)
    score_time = fsum(game["luck_cpu_seconds"] for game in records)
    total_cpu = play_time + score_time
    summary = {
        "raw": raw_stats, "luck": luck_stats, "adjusted": adjusted_stats,
        "raw_luck_sample_covariance": covariance(raw, luck),
        "se_reduction_ppg": raw_se - adj_se if have_se else None,
        "se_reduction_percent": 100 * (1 - adj_se / raw_se) if have_se and raw_se > 0 else None,
        "variance_ratio": variance_ratio,
        "play_cpu_seconds": play_time, "luck_cpu_seconds": score_time,
        "estimated_cpu_speedup_at_equal_se": (
            variance_ratio * play_time / total_cpu
            if not external_bot and variance_ratio is not None and total_cpu > 0 else None
        ),
    }
    if groups is not None:
        summary["opening_counts"] = {"player_a": len(groups[0]), "player_b": len(groups[1])}
    if one_point:
        rates = {}
        for label, stats in (("raw", raw_stats), ("adjusted", adjusted_stats)):
            rate = (1 + stats["mean_ppg"]) / 2
            interval = stats["ci95_ppg"]
            rates[label] = {"player_a": rate, "player_b": 1 - rate,
                            "player_a_ci95": ([(1 + limit) / 2 for limit in interval]
                                              if interval is not None else None)}
        summary["win_rates"] = rates
    if "play_elapsed_seconds" in records[0]:
        play_elapsed = fsum(game["play_elapsed_seconds"] for game in records)
        luck_elapsed = fsum(game["luck_elapsed_seconds"] for game in records)
        total_elapsed = play_elapsed + luck_elapsed
        summary.update(
            play_worker_seconds=play_elapsed, luck_worker_seconds=luck_elapsed,
            estimated_worker_time_speedup_at_equal_se=(
                variance_ratio * play_elapsed / total_elapsed
                if variance_ratio is not None and total_elapsed > 0 else None
            ),
        )
    return summary


class _Seat(NamedTuple):
    """One player as given to :func:`run_head_to_head`."""

    name: str  # "a" or "b"
    bot: str
    level: str
    model: str | None
    gammonless: bool | None  # None: decide under the game's own rules


def _check_gammon_rules(seats: tuple[_Seat, _Seat], *, gammonless: bool, beaver: bool,
                        match_length: int, reference_model: str | None) -> None:
    """Raise ValueError unless both seats can play under the gammon and beaver rules."""
    for seat in seats:
        if seat.gammonless is not None and type(seat.gammonless) is not bool:
            raise ValueError(f"gammonless_{seat.name} must be a bool or None")
    for seat in seats:
        if seat.gammonless is None or seat.gammonless == gammonless:
            continue
        if seat.bot != "sage":
            raise ValueError(f"gammonless_{seat.name} requires a Sage seat")
        if match_length:
            raise ValueError(f"gammonless_{seat.name} requires unlimited play")
        if seat.gammonless and not is_direct_cubeful_model(seat.model or PRODUCTION_MODEL):
            raise ValueError(f"gammonless_{seat.name} requires a Stage 13 player")
    if gammonless or beaver:
        if any(seat.bot != "sage" for seat in seats):
            raise ValueError("gammonless and beaver comparisons require two Sage seats")
        if gammonless and any(not is_direct_cubeful_model(m or PRODUCTION_MODEL)
                              for m in (*(seat.model for seat in seats), reference_model)):
            raise ValueError("gammonless requires Stage 13 players and luck reference")


def _player_info(seat: _Seat, *, gammonless: bool, match_length: int) -> dict[str, Any]:
    """Validate a seat's bot, level and model and describe it for the report."""
    if seat.bot not in _BOT_NAMES:
        raise ValueError(f"Unknown bot {seat.bot!r}. Choose Sage, GNUbg or PureTD.")
    if seat.level not in _EVAL_LEVELS:
        raise ValueError("Choose an evaluation level from 1P–4P, 1T–3T, or R")
    if seat.model is not None:
        if seat.bot != "sage":
            raise ValueError("--model-a/--model-b requires a Sage seat")
        WeightConfig.from_model(seat.model)
    info: dict[str, Any] = {"bot": seat.bot, "eval_level": seat.level}
    if seat.bot == "sage":
        info["model"] = seat.model or PRODUCTION_MODEL
        if seat.gammonless is not None and seat.gammonless != gammonless:
            info["decides_gammonless"] = seat.gammonless
    elif seat.bot == "gnubg":
        if seat.level not in GNUBG_PLIES_BY_LEVEL:
            raise ValueError("GNUbg requires an evaluation level from 1P to 4P")
        info["native_plies"] = GNUBG_PLIES_BY_LEVEL[seat.level]
    else:
        from .puretd import PURETD_PLIES_BY_LEVEL

        if seat.level not in PURETD_PLIES_BY_LEVEL:
            raise ValueError("PureTD requires an evaluation level of 1P or 2P")
        if match_length:
            raise ValueError("PureTD head-to-head supports unlimited games only")
        info["native_plies"] = PURETD_PLIES_BY_LEVEL[seat.level]
    return info


def _gnubg_setup(uses_gnubg: bool, gnubg_cli, policy_factory) -> tuple[Any, dict | None]:
    """The GNUbg executable to use and its description for the report."""
    if policy_factory is not None:
        if not uses_gnubg or not callable(policy_factory):
            raise ValueError("A GNUbg policy factory requires a GNUbg player and a callable")
        if gnubg_cli is not None:
            raise ValueError("--gnubg-cli cannot be combined with a GNUbg policy factory")
        return gnubg_cli, dict(getattr(policy_factory, "info", {}))
    if not uses_gnubg:
        return gnubg_cli, None
    gnubg_cli = resolve_gnubg_cli(gnubg_cli)
    return gnubg_cli, {"executable": gnubg_cli, "version": gnubg_version(gnubg_cli),
                       "executable_sha256": sha256(Path(gnubg_cli).read_bytes()).hexdigest()}


def _play_games(jobs, workers: int, runner_args: tuple) -> list[dict]:
    """Play the scheduled games, in this process for one worker."""
    if workers == 1:
        runner = _GameRunner(*runner_args)
        return [runner.play(*job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_initialize_worker, initargs=runner_args) as pool:
        return _parallel_games(pool, jobs, workers)


def _rules_info(config: GameConfig, start_board, start_board_perspective: str) -> dict[str, Any]:
    """The report's ``rules``; optional ones appear only when used."""
    rules: dict[str, Any] = {"jacoby": config.jacoby, "beaver": config.beaver,
                             "max_cube_value": config.max_cube_value, "max_turns": config.max_turns}
    if config.gammonless:
        rules["gammonless"] = True
    if config.match_length:
        rules.update(match_length=config.match_length, start_scores=[config.score1, config.score2],
                     is_crawford=config.is_crawford)
    if start_board is not None:
        rules.update(start_board=list(start_board), start_board_perspective=start_board_perspective,
                     start_player_policy="alternating")
    if config.first_roll is not None:
        rules["first_roll"] = list(config.first_roll)
    return rules


def run_head_to_head(
    *, player_a: str = "1ply", player_b: str = "2ply", games: int = 100,
    seed: int = 42, workers: int | None = None, beta: float = 1.0, jacoby: bool = True,
    max_cube_value: int = 1024, max_turns: int = 1000, bot_a: str = "sage",
    bot_b: str = "sage", model_a: str | None = None, model_b: str | None = None,
    reference_model: str | None = None, gnubg_cli: str | None = None,
    gnubg_policy_factory=None,
    match_length: int = 0, gammonless: bool = False, beaver: bool = False,
    gammonless_a: bool | None = None, gammonless_b: bool | None = None,
    start_board: tuple[int, ...] | list[int] | None = None,
    first_roll: tuple[int, int] | list[int] | None = None,
    start_board_perspective: str = "on_roll",
) -> dict:
    """Run unlimited games (0) or one-point matches (1) in player A's points.

    ``gammonless`` sets the scoring rules (and the luck reference). By default
    each seat decides under those rules; ``gammonless_a`` / ``gammonless_b``
    override one seat's decisions only, e.g. ``gammonless=True,
    gammonless_b=False`` has B play as if gammons still counted while every
    game is scored gammonless.
    """
    if type(match_length) is not int or match_length not in (0, 1):
        raise ValueError("Head-to-head match length must be 0 (unlimited) or 1")
    player_a, player_b = _level_name(player_a), _level_name(player_b)
    seats = (_Seat("a", bot_a, player_a, model_a, gammonless_a),
             _Seat("b", bot_b, player_b, model_b, gammonless_b))
    _check_gammon_rules(seats, gammonless=gammonless, beaver=beaver, match_length=match_length,
                        reference_model=reference_model)
    players = [_player_info(seat, gammonless=gammonless, match_length=match_length) for seat in seats]
    if reference_model is not None:
        WeightConfig.from_model(reference_model)
    if type(games) is not int or not 2 <= games <= (1 << 31):
        raise ValueError("games must be between 2 and 2**31")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not isfinite(beta):
        raise ValueError("beta must be finite")
    workers = _worker_count(workers, games)
    config = _game_config(jacoby=jacoby, gammonless=gammonless, beaver=beaver,
                          max_cube_value=max_cube_value, max_turns=max_turns,
                          match_length=match_length, start_board=start_board, first_roll=first_roll,
                          start_board_perspective=start_board_perspective)
    alternate_openers = config.start_board is not None
    bots = (bot_a, bot_b)
    gnubg_cli, gnubg = _gnubg_setup("gnubg" in bots, gnubg_cli, gnubg_policy_factory)

    started = perf_counter()
    jobs = _game_schedule(seed, games, alternate_openers=alternate_openers,
                          start_board_perspective=start_board_perspective)
    records = _play_games(jobs, workers, (
        player_a, player_b, config, beta, bot_a, bot_b, gnubg_cli,
        model_a, model_b, reference_model, gnubg_policy_factory, gammonless_a, gammonless_b))

    result = {
        "schema_version": 1, "model": PRODUCTION_MODEL,
        "engine_sha256": sha256(Path(bgbot_cpp.__file__).read_bytes()).hexdigest(),
        "player_a": players[0], "player_b": players[1],
        "reference": "sage_2ply_nd",
        "reference_model": reference_model or PRODUCTION_MODEL,
        "beta": beta, "seed": seed, "workers": workers,
        "rules": _rules_info(config, start_board, start_board_perspective),
        "game_count": games, "games": records,
        "summary": _summarize(records, external_bot=bots != ("sage", "sage"),
                              alternate_openers=alternate_openers, one_point=match_length == 1),
        "wall_seconds": perf_counter() - started,
    }
    if gnubg is not None:
        result["gnubg"] = gnubg
        result["cpu_timing_scope"] = "H2H worker processes only"
    if "puretd" in bots:
        from .puretd import puretd_info

        result["puretd"] = puretd_info()
        result["cpu_timing_scope"] = "H2H worker processes only"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    levels = _EVAL_LEVELS
    parser.add_argument("--a", dest="player_a", type=_level_name, choices=levels, default="1ply",
                        help="evaluation level for A, whose perspective is reported")
    parser.add_argument("--b", dest="player_b", type=_level_name, choices=levels, default="2ply",
                        help="evaluation level for B")
    parser.add_argument("--bot-a", choices=_BOT_NAMES, default="sage", help="engine for A (default: sage)")
    parser.add_argument("--bot-b", choices=_BOT_NAMES, default="sage", help="engine for B (default: sage)")
    parser.add_argument("--model-a", choices=tuple(MODELS), help="Sage model name for A (default: PRODUCTION_MODEL)")
    parser.add_argument("--model-b", choices=tuple(MODELS), help="Sage model name for B (default: PRODUCTION_MODEL)")
    parser.add_argument("--reference-model", choices=tuple(MODELS),
                        help="Sage model name for 2-ply ND luck reference (default: PRODUCTION_MODEL)")
    parser.add_argument("--gnubg-cli", help="GNU Backgammon command-line executable")
    parser.add_argument("--games", type=int, default=100, help="number of games or one-point matches")
    parser.add_argument("--match-length", type=int, choices=(0, 1), default=0,
                        help="0 for unlimited games (default), 1 for one-point matches")
    parser.add_argument("--start-board", type=json.loads, metavar="JSON",
                        help="26 integers in the supplied player's perspective, including both bars")
    parser.add_argument("--start-board-perspective", choices=("on_roll", "off_roll"), default="on_roll",
                        help="whether the supplied player rolls first (default: on_roll)")
    parser.add_argument("--first-roll", type=int, nargs=2, metavar=("DIE1", "DIE2"),
                        help="fixed dice for the custom start's first turn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int,
                        help="concurrent game streams (default: one per available CPU)")
    parser.add_argument("--beta", type=float, default=1.0, help="fixed multiplier on total game luck")
    parser.add_argument("--jacoby", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gammonless", action="store_true", help="Stage 13 unlimited, all wins count once")
    parser.add_argument("--gammonless-a", action=argparse.BooleanOptionalAction, default=None,
                        help="A decides as if gammonless (or not), overriding the game rules for A only")
    parser.add_argument("--gammonless-b", action=argparse.BooleanOptionalAction, default=None,
                        help="B decides as if gammonless (or not), overriding the game rules for B only")
    parser.add_argument("--beaver", action="store_true", help="allow the taker to immediately redouble and retain the cube")
    parser.add_argument("--max-cube-value", type=int, default=1024)
    parser.add_argument("--max-turns", type=int, default=1000)
    args = parser.parse_args()
    try:
        result = run_head_to_head(**vars(args))
    except (ValueError, OSError, RuntimeError, SimulationLimitExceeded) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
